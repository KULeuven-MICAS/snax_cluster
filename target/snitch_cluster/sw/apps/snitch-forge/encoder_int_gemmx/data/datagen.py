#!/usr/bin/env python3
# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# encoder_int_gemmx's data.h: one int8 transformer encoder layer (snax-forge's
# kernels/dl/encoder_int.py, its draw and reference at the same seed: L tokens, D = 4 heads of D /
# 4, F the FFN's width, every W stored (out, in) as PyTorch's Linear) with its int8 products as ten
# GeMMX jobs D = A B^T + C on the 8 x 8 x 8 array:
#
#   Q, K    A x, B W_q or W_k, the rescale at shift 10 into q, k
#   V       transposed as the kernel computes it, V^T = W_v x^T: A W_v, B x, into vt
#   S_h     per head h, A q's and B k's blocks of that head (both along the head's columns), shift
#           8, into s (the scores before the softmax, h by h)
#   Wo      A o (the softmax and E V on the host: E is int16, which GeMMX does not take), B W_o, C =
#           256 x, shift 8: floor((P + 256 x) / 256) = floor(P / 256) + x, the residual
#   W1      A a (Wo's output), B W_1, shift 10, clip 0..127 (relu)
#   W2      A g (W1's output), B W_2, C = 1024 a, shift 10: the second residual, into y
#
# Every matrix is stored in 8 x 8 blocks, block (r, c) of an R x C-block matrix at 64 (r C + c), its
# row i the 8 bytes at 8 i: an A block's rows m and a B block's rows n, both over k, and D8's output
# in the same form, so q, k, a and g feed the next jobs as they are. C is int32 blocks of 256 bytes,
# row-major (the Wo and W2 residuals; the others read one block of zeros). The rescale at shift s,
# multiplier 1, zero points 0 is clip(z >> s), which is the kernel's floor and clamp. The KUL
# cluster's sparse interconnect lets channel r of B, C and D8 reach only the banks r mod 8, so their
# bases and strides sit on 64-byte lines, as the blocks do. Before printing, the jobs run through a
# model of the streamers and snax_utils' GeMMX rescale, and q, k, vt, s, a, g and y must equal the
# reference's. The program checks y, s and vt where the jobs left them in L1, with nothing copied
# out.

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
sys.path.append(os.path.join(HERE, "../../../../../../../util/sim/"))
import snitch_forge_data as sfd  # noqa: E402
from snax_utils import postprocessing_simd_golden_model  # noqa: E402

MESH = 8  # GeMMX's mesh rows, tile and columns
H = 4  # heads
A_LOOPS, LOOPS = 6, 3  # the KUL cluster's temporal loops: reader A, the others
SIZES = ["L", "D", "F"]
MULTIPLES = {"L": MESH, "D": H * MESH, "F": MESH}


def ceil(a, b):
    return -(-a // b)


def draw(rng, tokens, d, f):
    """snax-forge's make_inputs: x and every weight uniform over int8, in its order."""

    def i8(*shape):
        return rng.integers(-128, 127, size=shape, dtype=np.int8, endpoint=True)

    return {"x": i8(tokens, d), "wq": i8(d, d), "wk": i8(d, d), "wv": i8(d, d),
            "wo": i8(d, d), "w1": i8(f, d), "w2": i8(d, f)}


def rq(z, s, lo=-128):
    return np.clip(z >> s, lo, 127)


def forward(a):
    """snax-forge's encoder_int_ref, with its intermediates."""
    x = a["x"].astype(np.int64)
    w = {k: v.astype(np.int64) for k, v in a.items() if k != "x"}
    dh = x.shape[1] // H
    q, k, v = (rq(x @ w[n].T, 10) for n in ("wq", "wk", "wv"))
    o = np.zeros(x.shape, dtype=np.int64)
    s = []
    for h in range(H):
        cols = slice(h * dh, (h + 1) * dh)
        sq = rq(q[:, cols] @ k[:, cols].T, 8)
        s.append(sq)
        m = sq.max(axis=1, keepdims=True)
        z = (m - sq) // 11
        p = sq - m + 11 * z
        e = ((p + 21) * (p + 21) + 245) >> z
        f = 2**23 // e.sum(axis=1, keepdims=True)
        o[:, cols] = rq((e @ v[:, cols]) * f, 23)
    am = np.clip((o @ w["wo"].T) // 256 + x, -128, 127)
    g = rq(am @ w["w1"].T, 10, lo=0)
    y = np.clip((g @ w["w2"].T) // 1024 + am, -128, 127)
    return {"q": q, "k": k, "vt": v.T, "s": np.stack(s), "o": o, "a": am, "g": g, "y": y}


def tiles(m, dtype=np.int8):
    """A matrix as 8 x 8 blocks, block (r, c) row-major inside, the blocks row-major."""
    r, c = m.shape[0] // MESH, m.shape[1] // MESH
    return m.reshape(r, MESH, c, MESH).transpose(0, 2, 1, 3).reshape(-1).astype(dtype)


class Arena:
    """L1's blocks, each on a 64-byte line, by name."""

    def __init__(self):
        self.off, self.size = {}, 0

    def take(self, name, nbytes):
        self.off[name] = self.size
        self.size += ceil(nbytes, 64) * 64
        return self.off[name]


def plan(tokens, d, f):
    """The arena and the ten jobs: each a dict of its streamers' bases (arena offsets) and loops,
    GeMMX's K, N, M, the shift and the clip's low end."""
    lb, db, fb, hb = tokens // MESH, d // MESH, f // MESH, d // MESH // H
    ar = Arena()
    ld = tokens * d
    for name, n in (("x", ld), ("wq", d * d), ("wk", d * d), ("wv", d * d), ("wo", d * d),
                    ("w1", f * d), ("w2", d * f), ("o", ld), ("c_wo", 4 * ld), ("c_w2", 4 * ld),
                    ("zero", 256), ("q", ld), ("k", ld), ("vt", ld), ("s", H * tokens * tokens),
                    ("a", ld), ("g", tokens * f), ("y", ld)):
        ar.take(name, n)
    o = ar.off
    jobs = []

    def job(name, a, a_kb, b, b_kb, k, n, m, d_, shift, lo=-128, c=None):
        """A (m, k) blocks at a, a_kb blocks a row; B (n, k) blocks at b, b_kb a row; D (m, n) at
        d_, n blocks a row."""
        a_tb, a_ts = [k, n, m], [64, 0, 64 * a_kb]
        b_tb, b_ts = [k, n, m], [64, 64 * b_kb, 0]
        d_tb, d_ts = [n, m, 1], [64, 64 * n, 0]
        c_off, c_tb, c_ts = (o["zero"], [1, n, m], [0, 0, 0]) if c is None else (
            c, [1, n, m], [0, 256, 256 * n])
        # NB: the sparse interconnect lets channel r of B, C and D8 reach only the banks r mod 8,
        # so their bases and temporal strides must sit on 64-byte lines (A's may not)
        for base, ts in ((b, b_ts), (c_off, c_ts), (d_, d_ts)):
            if base % 64 or any(s % 64 for s in ts):
                sys.exit(f"encoder_int_gemmx: job {name}: a B, C or D base {base} or stride "
                         f"{ts} is not on a 64-byte line, which the KUL cluster's sparse "
                         "interconnect refuses")
        assert np.prod(a_tb) == np.prod(b_tb) == k * n * m and np.prod(d_tb) == n * m
        jobs.append(dict(name=name, a=a, a_tb=a_tb + [1] * (A_LOOPS - 3),
                         a_ts=a_ts + [0] * (A_LOOPS - 3), b=b, b_tb=b_tb, b_ts=b_ts, c=c_off,
                         c_tb=c_tb, c_ts=c_ts, d=d_, d_tb=d_tb, d_ts=d_ts, k=k, n=n, m=m,
                         shift=shift, lo=lo))

    job("q", o["x"], db, o["wq"], db, db, db, lb, o["q"], 10)
    job("k", o["x"], db, o["wk"], db, db, db, lb, o["k"], 10)
    job("vt", o["wv"], db, o["x"], db, db, lb, db, o["vt"], 10)
    for h in range(H):
        job(f"s{h}", o["q"] + 64 * h * hb, db, o["k"] + 64 * h * hb, db, hb, lb, lb,
            o["s"] + 64 * h * lb * lb, 8)
    job("a", o["o"], db, o["wo"], db, db, db, lb, o["a"], 8, c=o["c_wo"])
    job("g", o["a"], db, o["w1"], db, db, fb, lb, o["g"], 10, lo=0)
    job("y", o["g"], fb, o["w2"], fb, fb, db, lb, o["y"], 10, c=o["c_w2"])
    return ar, jobs


def walk(base, tb, ts):
    """A streamer's temporal addresses in order, loop 0 innermost."""
    idx = np.indices(tb[::-1]).reshape(len(tb), -1)[::-1]  # loop 0 fastest
    return base + (np.array(ts)[:, None] * idx).sum(axis=0)


def block(i8, at):
    """The 8 x 8 int8 block whose row r is the 8 bytes at at + 8 r."""
    rows = at + MESH * np.arange(MESH)
    return np.stack([i8[rows + e] for e in range(MESH)], axis=1).astype(np.int64)


def run(mem, j):
    """One job on the arena ``mem`` (uint8), as the streamers and GeMMX do it: C's 32 channels a
    block, channel s0 + 8 s1 at 8 s0 + 64 s1 (256 bytes, row-major int32)."""
    k, nn, m = j["k"], j["n"], j["m"]
    a_at, b_at = walk(j["a"], j["a_tb"], j["a_ts"]), walk(j["b"], j["b_tb"], j["b_ts"])
    c_at, d_at = walk(j["c"], j["c_tb"], j["c_ts"]), walk(j["d"], j["d_tb"], j["d_ts"])
    i8 = mem.view(np.int8)
    blk = 0
    for mi in range(m):
        for ni in range(nn):
            at = c_at[mi * nn + ni]
            acc = mem[at:at + 256].copy().view(np.int32).reshape(MESH, MESH).astype(np.int64)
            for _ in range(k):
                acc += block(i8, a_at[blk]) @ block(i8, b_at[blk]).T
                blk += 1
            d8 = postprocessing_simd_golden_model(acc.astype(np.int32).reshape(-1), 0, 0,
                                                  j["shift"], 127, j["lo"], 0, 1)
            i8[d_at[mi * nn + ni]:d_at[mi * nn + ni] + 64] = d8.astype(np.int8)


def images(a, r):
    """The arena's inputs: the weights and x, o, the two residuals' C, all in blocks."""
    out = {n: tiles(a[n]) for n in ("x", "wq", "wk", "wv", "wo", "w1", "w2")}
    out["o"] = tiles(r["o"])
    out["c_wo"] = tiles(256 * a["x"].astype(np.int32), np.int32)
    out["c_w2"] = tiles(1024 * r["a"].astype(np.int32), np.int32)
    return out


def simulate(imgs, ar, jobs):
    """The jobs on a model of L1: the images placed, then the jobs in order; the arena."""
    mem = np.zeros(ar.size, dtype=np.uint8)
    for name, arr in imgs.items():
        b = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        mem[ar.off[name]:ar.off[name] + b.size] = b
    for j in jobs:
        run(mem, j)
    return mem


def check(mem, ar, r):
    """Each job's output against the reference: q, k, vt, s, a, g, y; the names that differ."""
    want = {"q": tiles(r["q"]), "k": tiles(r["k"]), "vt": tiles(r["vt"]),
            "s": np.concatenate([tiles(s) for s in r["s"]]), "a": tiles(r["a"]),
            "g": tiles(r["g"]), "y": tiles(r["y"])}
    i8 = mem.view(np.int8)
    return [n for n, w in want.items() if not np.array_equal(i8[ar.off[n]:ar.off[n] + w.size], w)]


def c_jobs(jobs):
    """The job table as C."""
    def arr(v):
        return "{" + ", ".join(str(int(x)) for x in v) + "}"

    lines = ["static const sf_job_t sf_jobs[] = {"]
    for j in jobs:
        lines.append(
            f"    {{{j['a']}, {arr(j['a_tb'])}, {arr(j['a_ts'])}, {j['b']}, {arr(j['b_tb'])}, "
            f"{arr(j['b_ts'])}, {j['c']}, {arr(j['c_tb'])}, {arr(j['c_ts'])}, {j['d']}, "
            f"{arr(j['d_tb'])}, {arr(j['d_ts'])}, {j['k']}, {j['n']}, {j['m']}, {j['shift']}, "
            f"{j['lo']}}},  // {j['name']}")
    lines.append("};")
    return "\n".join(lines)


def main():
    args = sfd.parse("encoder_int_gemmx", SIZES, MULTIPLES)
    if args.type != "i8":
        sys.exit(f"encoder_int_gemmx: TYPE={args.type}: the layer is int8 in and int32 sums, "
                 "give TYPE=i8")
    rng, seed = sfd.generator(args.seed)
    tokens, d, f = args.L, args.D, args.F
    a = draw(rng, tokens, d, f)  # uniform over int8 whatever --range says, as the kernel's
    r = forward(a)
    ar, jobs = plan(tokens, d, f)
    imgs = images(a, r)
    wrong = check(simulate(imgs, ar, jobs), ar, r)
    if wrong:
        sys.exit(f"encoder_int_gemmx: the jobs through the streamers' model and GeMMX's rescale "
                 f"give other {', '.join(wrong)} than the reference")
    inputs = {n: imgs[n] for n in ("x", "wq", "wk", "wv", "wo", "w1", "w2", "o")}
    sfd.write("encoder_int_gemmx", args, seed, inputs=inputs, outputs={})
    for name, arr, t in (("c_wo", imgs["c_wo"], "acc_t"), ("c_w2", imgs["c_w2"], "acc_t"),
                         ("y_golden", tiles(r["y"]), "in_t"),
                         ("s_golden", np.concatenate([tiles(s) for s in r["s"]]), "in_t"),
                         ("vt_golden", tiles(r["vt"]), "in_t")):
        print(sfd.format_vector_definition(f"const {t}", name, arr, alignment=sfd.ALIGNMENT))
        print()
    defs = {"SF_ARENA": ar.size, "SF_H": H, "SF_JOBS": len(jobs)}
    defs.update({f"SF_OFF_{k.upper()}": v for k, v in ar.off.items()})
    for k, v in defs.items():
        print(f"#define {k} {v}")
    print()
    print("typedef struct {\n    int32_t a, a_tb[6], a_ts[6];\n    int32_t b, b_tb[3], b_ts[3];\n"
          "    int32_t c, c_tb[3], c_ts[3];\n    int32_t d, d_tb[3], d_ts[3];\n"
          "    int32_t k, n, m, shift, lo;\n} sf_job_t;\n")
    print(c_jobs(jobs))


if __name__ == "__main__":
    main()
