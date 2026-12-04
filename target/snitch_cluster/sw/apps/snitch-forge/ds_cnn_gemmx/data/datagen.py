#!/usr/bin/env python3
# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# ds_cnn_gemmx's data.h: ds_cnn's arrays (its draw and forward, so every value and the logits are
# ds_cnn's at the same seed) laid out for GeMMX's 8 x 8 x 8 array, which computes a job as
# D = A B^T + C over 8 x 8 blocks (A's rows m, B's rows n, both over k). The whole model runs
# as eleven GeMMX jobs in one L1 arena, each its streamers' loops in a table:
#
#   conv   A's rows 8 output rows of a column, its k the 8 taps of a 2 x 4 window piece: x is
#          stored packed (xp), pixel (r, q) holding x[2r + dh][2q + dw] in channel 4 dh + dw,
#          so the 10 x 4 window at stride 2 is K = 5 blocks. Into pa's interior.
#   dw k   each channel tile a 3 x 3 conv of 8 channels into 8 with block-diagonal weights,
#          K = 9 blocks, A's N loop stepping to the tile's plane. From pa or pb into d.
#   pw k   a 1 x 1 conv, K = C / 8 blocks over d's tiles. Into the other padded buffer's
#          interior, the fourth into act (pa's room, free by then).
#   pool   act through A's transposer (a block's rows its 8 channels, k its 8 pixels) against
#          a block of ones over the real pixels, K = the pixel blocks, the rescale at shift 7.
#   fc     the pooled blocks through A's transposer (every row the pooled vector), B the
#          classifier's weights, the bias in C, D32 out (no rescale): the logits.
#
# Activations are C8 tiles stored column by column (a tile's plane is its columns, a column its
# rows of 8-byte pixels), so GeMMX's 8 mesh rows run down a column: H = 25 rows take 4 blocks
# of 8 (78 % used) where a row of W = 5 pixels would take one of 8 (62 %). The KUL cluster's
# sparse interconnect lets channel r of B, C, D8 and D32 reach only the banks r mod 8, so their
# bases and strides sit on 64-byte lines (A's need not): a padded buffer's column has 7 spare
# rows, the top border, the H interior rows (the first on a line), the bottom border and spare
# rows, RP rows in all. The last block of a column computes 8 T - H rows past the image, which
# land on the bottom border and the spare rows below; after each job that writes a padded
# buffer the GeMMX core copies the bottom border back from its image (bot_pa, bot_pb). The
# pool's ones block is zero on those rows. C is each output tile's bias row twice (64 bytes):
# C reads its first 8 channels and the broadcaster copies the row into all 8 rows (the model
# reads it at C's second spatial stride 0, the same block); the rescale at shift s, multiplier 1,
# zero points 0 and clip 0..127 is min(max(z >> s, 0), 127). Before printing, the jobs run
# through a model of the streamers (the bases, strides and bounds the program writes) and
# snax_utils' GeMMX rescale, and the logits must equal forward's.

import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
sys.path.append(os.path.join(HERE, "../../../../../../../util/sim/"))
import snitch_forge_data as sfd  # noqa: E402
from snax_utils import postprocessing_simd_golden_model  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "ds_cnn_datagen", os.path.join(HERE, "../../ds_cnn/data/datagen.py"))
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)

MESH = 8  # GeMMX's mesh rows, tile and columns
A_LOOPS, LOOPS = 6, 3  # the KUL cluster's temporal loops: reader A, the others
PH, PW = 2, 4  # the conv's window piece packed into a pixel's 8 channels


def ceil(a, b):
    return -(-a // b)


class Arena:
    """L1's blocks, each on a 64-byte line, by name."""

    def __init__(self):
        self.off, self.size = {}, 0

    def take(self, name, nbytes):
        self.off[name] = self.size
        self.size += ceil(nbytes, 64) * 64
        return self.off[name]


def geometry(h, w, c, n):
    """The sizes the layouts share: T row blocks a column, RP a padded column's rows, RD d's
    and act's, RX xp's, CT channel tiles, NT class tiles, the planes in bytes."""
    if (ds.S, ds.KW, ds.KH % PH) != (PH, PW, 0):
        sys.exit(f"ds_cnn_gemmx: the conv's packing takes stride {PH}, KW = {PW} and an even KH")
    t = ceil(h, MESH)
    g = dict(t=t, rp=MESH + MESH * ceil(h + 1, MESH), rd=MESH * t, rx=MESH * t + ds.KH // PH - 1,
             ct=c // MESH, nt=ceil(n, MESH), kc=ds.KH // PH)
    g["plane_p"] = (w + 2) * g["rp"] * MESH
    g["plane_d"] = w * g["rd"] * MESH
    return g


def layouts(a, h, w, c, n, g):
    """The arena's images: xp, pa, pb, the B blocks, the C rows, the pool's ones blocks, the
    bottom borders."""
    ct, nt = g["ct"], g["nt"]
    x = a["x"][:, :, 0].astype(np.int8)  # (S (H - 1) + KH, S (W - 1) + KW)
    xp = np.zeros((w, g["rx"], MESH), dtype=np.int8)  # column q, row r, channel 4 dh + dw
    for r in range(g["rx"]):
        for dh in range(PH):
            if PH * r + dh < x.shape[0]:
                for dw in range(PW):
                    xp[:, r, PW * dh + dw] = x[PH * r + dh, PH * np.arange(w) + dw]

    def padded(p):  # (H + 2, W + 2, C) -> (CT, W + 2 columns, RP rows, 8)
        t = np.zeros((ct, w + 2, g["rp"], MESH), dtype=np.int8)
        t[:, :, MESH - 1:MESH + h + 1, :] = p.reshape(h + 2, w + 2, ct, MESH).transpose(2, 1, 0, 3)
        return t

    pa, pb = padded(a["pa"]), padded(a["pb"])

    w0 = a["w0"][:, :, 0, :]  # (KH, KW, C): block (n, k = window piece), row j the output 8n + j
    bconv = w0.reshape(g["kc"], PH * PW, ct, MESH).transpose(2, 0, 3, 1)  # (n, k, j, tap)
    bdw = np.zeros((4, ct, 9, MESH, MESH), dtype=np.int8)  # diagonal: row j, column j
    wd = a["wd"].reshape(4, 9, ct, MESH).transpose(0, 2, 1, 3)  # (4, n, k = 3 kh + kw, j)
    for j in range(MESH):
        bdw[:, :, :, j, j] = wd[..., j]
    wp_ = a["wp"]  # (4, Cin, Cout): block (n, k), row j output 8n + j, column t input 8k + t
    bpw = wp_.reshape(4, ct, MESH, ct, MESH).transpose(0, 3, 1, 4, 2)
    wf = np.zeros((nt * MESH, c), dtype=np.int8)  # (N, C) padded to whole class tiles
    wf[:n] = a["wf"]
    bfc = wf.reshape(nt, MESH, ct, MESH).transpose(0, 2, 1, 3)  # block (n, k)

    def crow(b, tiles):  # each output tile's 8 biases, twice: 16 int32
        return np.tile(b.reshape(tiles, 1, MESH), (1, 2, 1)).reshape(-1).astype(np.int32)

    bf = np.zeros(nt * MESH, dtype=np.int32)
    bf[:n] = a["bf"]
    cs = [crow(a["b0"], ct)] + [crow(a["bd"][k], ct) for k in range(4)]
    cs += [crow(a["bp"][k], ct) for k in range(4)] + [crow(bf, nt), np.zeros(16, np.int32)]
    ones = np.zeros((g["t"], MESH, MESH), dtype=np.int8)  # block u, row n, column k = pixel
    for u in range(g["t"]):
        ones[u, :, :] = (MESH * u + np.arange(MESH) < h)[None, :]

    def bottom(t):  # the bottom border of columns 1..W: (CT, W, 8)
        return t[:, 1:w + 1, MESH + h, :].copy()

    return {"xp": xp, "pa": pa, "pb": pb, "bconv": bconv, "bdw": bdw, "bpw": bpw, "bfc": bfc,
            "c": np.concatenate(cs), "ones": ones, "bot_pa": bottom(pa), "bot_pb": bottom(pb)}


def plan(h, w, c, n, g):
    """The arena and the eleven jobs: each a dict of its streamers' bases (arena offsets),
    loops, GeMMX's K, N, M and shift, A's transpose, D32 or D8, and the padded buffer whose
    bottom border it overwrites."""
    ct, nt, t, rp, rd, rx = g["ct"], g["nt"], g["t"], g["rp"], g["rd"], g["rx"]
    pp, pd = g["plane_p"], g["plane_d"]
    ar = Arena()
    ar.take("xp", w * rx * MESH)
    ar.take("pa", ct * pp)  # also act, the last pointwise's output
    ar.take("pb", ct * pp)
    ar.take("d", ct * pd)
    ar.take("bconv", ct * g["kc"] * 64)
    ar.take("bdw", 4 * ct * 9 * 64)
    ar.take("bpw", 4 * ct * ct * 64)
    ar.take("bfc", nt * ct * 64)
    ar.take("c", (9 * ct + nt + 1) * 64)
    ar.take("ones", t * 64)
    ar.take("p9", ct * 64)
    ar.take("logits", nt * 256)
    ar.take("bot_pa", ct * w * MESH)
    ar.take("bot_pb", ct * w * MESH)
    o = ar.off
    crow = {"conv": 0, "dw": ct, "pw": 5 * ct, "fc": 9 * ct, "zero": 9 * ct + nt}
    inner = (rp + MESH) * MESH  # a padded buffer's interior: column 1, row 8, a line's first
    jobs = []

    def job(a, a_tb, a_ts, b, b_tb, b_ts, c_off, d, d_tb, d_ts, k, nn, m, shift=0, ta=0,
            byp=0, fix=None):
        assert len(a_tb) <= A_LOOPS and max(len(b_tb), len(d_tb)) <= LOOPS
        assert np.prod(a_tb) == k * nn * m and np.prod(b_tb) == k * nn * m
        assert np.prod(d_tb) == nn * m
        c_tb, c_ts = [1, nn, m], [0, 64, 0]
        # NB: the sparse interconnect lets channel r of B, C, D8 and D32 reach only the banks
        # r mod 8, so their bases and temporal strides must sit on 64-byte lines (A's may not)
        for base, ts in ((b, b_ts), (c_off, c_ts), (d, d_ts)):
            if base % 64 or any(s % 64 for s in ts):
                sys.exit(f"ds_cnn_gemmx: a B, C or D base {base} or stride {ts} is not on a "
                         "64-byte line, which the KUL cluster's sparse interconnect refuses")
        pad = A_LOOPS - len(a_tb)
        jobs.append(dict(a=a, a_tb=list(a_tb) + [1] * pad, a_ts=list(a_ts) + [0] * pad, b=b,
                         b_tb=b_tb, b_ts=b_ts, c=c_off, c_tb=c_tb, c_ts=c_ts, d=d, d_tb=d_tb,
                         d_ts=d_ts, k=k, n=nn, m=m, shift=shift, ta=ta, byp=byp, fix=fix))

    m = t * w  # output blocks a channel tile: T down each of the W columns
    # the conv: k the window piece p (rows 2p, 2p + 1 of the window), then n, then the blocks
    job(o["xp"], [g["kc"], ct, t, w], [MESH, 0, 64, rx * MESH],
        o["bconv"], [g["kc"], ct, m], [64, g["kc"] * 64, 0], o["c"] + crow["conv"] * 64,
        o["pa"] + inner, [ct, t, w], [pp, 64, rp * MESH], g["kc"], ct, m,
        ds.SHIFTS["conv"], fix="pa")
    for k in range(4):
        src, dst = ("pa", "pb") if k % 2 == 0 else ("pb", "pa")
        # A at the padded pixel (row 0, column 0): k = 3 kh + kw
        job(o[src] + (MESH - 1) * MESH, [3, 3, ct, t, w], [rp * MESH, MESH, pp, 64, rp * MESH],
            o["bdw"] + k * ct * 9 * 64, [9, ct, m], [64, 9 * 64, 0],
            o["c"] + (crow["dw"] + k * ct) * 64, o["d"], [ct, t, w], [pd, 64, rd * MESH],
            9, ct, m, ds.SHIFTS["dw"])
        if k < 3:
            d, d_ts, fix = o[dst] + inner, [pp, 64, rp * MESH], dst
        else:
            d, d_ts, fix = o["pa"], [pd, 64, rd * MESH], None  # act
        job(o["d"], [ct, ct, t, w], [pd, 0, 64, rd * MESH],
            o["bpw"] + k * ct * ct * 64, [ct, ct, m], [64, ct * 64, 0],
            o["c"] + (crow["pw"] + k * ct) * 64, d, [ct, t, w], d_ts, ct, ct, m,
            ds.SHIFTS["pw"], fix=fix)
    # the pool: m the channels of a tile (A transposed), k act's pixel blocks, n one tile
    job(o["pa"], [t, w, 1, ct], [64, rd * MESH, 0, pd], o["ones"], [t, w, ct], [64, 0, 0],
        o["c"] + crow["zero"] * 64, o["p9"], [1, ct, 1], [0, 64, 0], t * w, 1, ct,
        ds.SHIFTS["pool"], ta=1)
    # the classifier: every row of A the pooled vector, n the class tiles, D32 the logits
    job(o["p9"], [ct, nt, 1], [64, 0, 0], o["bfc"], [ct, nt, 1], [64, ct * 64, 0],
        o["c"] + crow["fc"] * 64, o["logits"], [1, nt, 1], [0, 256, 0], ct, nt, 1, ta=1,
        byp=1)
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
    """One job on the arena ``mem`` (uint8), as the streamers and GeMMX do it."""
    k, nn, m = j["k"], j["n"], j["m"]
    a_at = walk(j["a"], j["a_tb"], j["a_ts"])
    b_at = walk(j["b"], j["b_tb"], j["b_ts"])
    c_at = walk(j["c"], j["c_tb"], j["c_ts"])
    d_at = walk(j["d"], j["d_tb"], j["d_ts"])
    i8 = mem.view(np.int8)
    blk = 0
    for mi in range(m):
        for ni in range(nn):
            ch = np.arange(32)  # C: channel s0 + 8 s1 at 8 s0 + 0 s1, two int32 each
            caddr = c_at[mi * nn + ni] + (ch % 8) * 8
            cb = np.stack([mem[caddr + e] for e in range(8)], axis=1).copy().view(np.int32)
            acc = cb.reshape(MESH, MESH).astype(np.int64)
            for _ in range(k):
                A = block(i8, a_at[blk])
                if j["ta"]:
                    A = A.T
                acc += A @ block(i8, b_at[blk]).T
                blk += 1
            at = d_at[mi * nn + ni]
            if j["byp"]:  # D32: the block's 64 int32, row-major
                mem[at:at + 256] = acc.astype(np.int32).reshape(-1).view(np.uint8)
            else:
                d8 = postprocessing_simd_golden_model(acc.astype(np.int32).reshape(-1), 0, 0,
                                                      j["shift"], 127, 0, 0, 1)
                i8[at:at + 64] = d8.astype(np.int8)


def restore(mem, buf, bot, g, h, w):
    """The GeMMX core's border copy: the bottom border of columns 1..W of each tile."""
    for t in range(g["ct"]):
        for q in range(w):
            dst = buf + t * g["plane_p"] + ((q + 1) * g["rp"] + MESH + h) * MESH
            src = bot + (t * w + q) * MESH
            mem[dst:dst + MESH] = mem[src:src + MESH]


def simulate(images, ar, jobs, g, h, w, n):
    """The program on a model of L1: the images placed, the jobs, the border copies; the
    logits."""
    mem = np.zeros(ar.size, dtype=np.uint8)
    for name, arr in images.items():
        b = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        mem[ar.off[name]:ar.off[name] + b.size] = b
    for j in jobs:
        run(mem, j)
        if j["fix"]:
            restore(mem, ar.off[j["fix"]], ar.off["bot_" + j["fix"]], g, h, w)
    lg = mem[ar.off["logits"]:ar.off["logits"] + g["nt"] * 256].view(np.int32)
    return lg.reshape(g["nt"], MESH, MESH)[:, 0, :].reshape(-1)[:n]


def c_jobs(jobs, ar):
    """The job table as C."""
    def arr(v):
        return "{" + ", ".join(str(int(x)) for x in v) + "}"

    lines = ["static const sf_job_t sf_jobs[] = {"]
    for j in jobs:
        fix = ar.off[j["fix"]] if j["fix"] else -1
        bot = ar.off["bot_" + j["fix"]] if j["fix"] else -1
        lines.append(
            f"    {{{j['a']}, {arr(j['a_tb'])}, {arr(j['a_ts'])}, {j['b']}, "
            f"{arr(j['b_tb'])}, {arr(j['b_ts'])}, {j['c']}, {arr(j['c_tb'])}, {arr(j['c_ts'])}, "
            f"{j['d']}, {arr(j['d_tb'])}, {arr(j['d_ts'])}, {j['k']}, {j['n']}, {j['m']}, "
            f"{j['shift']}, {j['ta']}, {j['byp']}, {fix}, {bot}}},")
    lines.append("};")
    return "\n".join(lines)


def main():
    args = sfd.parse("ds_cnn_gemmx", ds.SIZES, ds.MULTIPLES)
    if args.type != "i8":
        sys.exit(f"ds_cnn_gemmx: TYPE={args.type}: the model is int8 in and int32 sums, "
                 "give TYPE=i8")
    a, out, seed = ds.arrays(args)
    h, w, c, n = args.H, args.W, args.C, args.N
    g = geometry(h, w, c, n)
    images = layouts(a, h, w, c, n, g)
    ar, jobs = plan(h, w, c, n, g)
    got = simulate(images, ar, jobs, g, h, w, n)
    if not np.array_equal(got, out):
        sys.exit("ds_cnn_gemmx: the jobs through the streamers' model and GeMMX's rescale are "
                 "not ds_cnn's logits")
    inputs = {name: images[name].reshape(-1)
              for name in ("xp", "pa", "pb", "bconv", "bdw", "bpw", "bfc", "ones", "bot_pa",
                           "bot_pb")}
    sfd.write("ds_cnn_gemmx", args, seed, inputs=inputs, outputs={"out": out})
    print(sfd.format_vector_definition("const acc_t", "c_all", images["c"],
                                       alignment=sfd.ALIGNMENT))
    print()
    defs = {"SF_ARENA": ar.size, "SF_CT": g["ct"], "SF_NT": g["nt"], "SF_RP": g["rp"],
            "SF_PLANE_P": g["plane_p"], "SF_JOBS": len(jobs)}
    defs.update({f"SF_OFF_{k.upper()}": v for k, v in ar.off.items()})
    for k, v in defs.items():
        print(f"#define {k} {v}")
    print()
    print("typedef struct {\n    int32_t a, a_tb[6], a_ts[6];\n    int32_t b, b_tb[3], "
          "b_ts[3];\n    int32_t c, c_tb[3], c_ts[3];\n    int32_t d, d_tb[3], d_ts[3];\n"
          "    int32_t k, n, m, shift, ta, byp, fix, bot;\n} sf_job_t;\n")
    print(c_jobs(jobs, ar))


if __name__ == "__main__":
    main()
