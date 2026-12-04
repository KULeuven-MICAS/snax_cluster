#!/usr/bin/env python3
# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# ds_cnn_gemmx's data.h: ds_cnn's arrays (its draw and forward, so every value and the logits are
# ds_cnn's at the same seed) laid out for GeMMX's 8 x 8 x 8 array, which computes a job as
# D = A B + C over 8 x 8 blocks: A's block rows are 8 output pixels of a row, its columns 8
# input channels (NC8HW8, a channel tile's plane of 8-byte pixels); B's block rows 8 output
# channels, its columns 8 input channels; D8 the rescaled int8 output, NC8HW8 again. A row's W
# pixels sit in a grid of G = 8 (W <= 7), the other G - W pixels computed and not used.
#
# The nine jobs, all in one L1 arena (offsets below), each its streamers' loops in a table:
#
#   conv   x in C8 tiles (Cin 1, the other 7 channels zero), its rows widened to S (G - 1) + KW
#          columns; A walks kw, kh, and the 8 pixels at stride S; K = KH KW blocks, the weights
#          one channel of each B block. Into pa's interior.
#   dw k   each channel tile a conv of 8 channels into 8 with block-diagonal weights: A's N loop
#          steps to the tile's plane, K = 9 blocks. From pa or pb into d.
#   pw k   a 1 x 1 conv: K = C / 8 blocks over the input tiles. From d into the other padded
#          buffer's interior, the fourth into act (pa's room, free by then).
#
# A padded buffer's tile is H + 3 lines of 64 bytes (8 pixels of 8 channels): padded pixel
# (row, column) at pixel row * 8 + column + 7, so each interior row starts a line and D8 writes
# it on a 64-byte superbank, as the KUL cluster's sparse interconnect requires of B, C and D8
# (channel r only on the banks r mod 8). A row's left border is the line before's last pixel,
# its right border pixel W of its own line; the grid's write of a row covers both the right
# border and the next row's left border, so after each write the DMA core copies those two
# columns back from the buffer's own image (cols_pa, cols_pb). C is each
# output tile's bias row twice (64 bytes), read at C's second spatial stride 0 into all 8 rows;
# the rescale at shift s, multiplier 1, zero points 0 and clip 0..127 is min(max(z >> s, 0),
# 127). The pool and the classifier run on the GeMMX core. Before printing, the jobs run through
# a model of the streamers (the bases, strides and bounds the program writes) and snax_utils'
# GeMMX goldens, and the logits must equal forward's.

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


class Arena:
    """L1's blocks, each on a 64-byte line, by name."""

    def __init__(self):
        self.off, self.size = {}, 0

    def take(self, name, nbytes):
        self.off[name] = self.size
        self.size += -(-nbytes // 64) * 64
        return self.off[name]


ORG = MESH - 1  # a padded buffer's pixel (0, 0): the last pixel of its first line


def geometry(h, w, c):
    if w > MESH - 1:
        sys.exit(f"ds_cnn_gemmx: W={w}: a row's pixels and its right border must fit one line "
                 f"of {MESH} pixels (W <= {MESH - 1})")
    g = MESH
    ct = c // MESH
    xw = ds.S * (g - 1) + ds.KW  # x's columns as the grid reads them
    wp = MESH  # a padded buffer's pitch in pixels: one 64-byte line a row
    return g, ct, xw, wp


def pixel(row, col):
    """A padded buffer's pixel (row, column), as its index in the tile's pixels."""
    return np.asarray(row) * MESH + np.asarray(col) + ORG


def layouts(a, h, w, c):
    """The arena's images: x, pa and pb in C8 tiles, the B blocks, the C rows, the border
    columns, the classifier's arrays."""
    g, ct, xw, wp = geometry(h, w, c)
    x = a["x"]  # (rows, cols, 1) int32, int8 values
    xg = np.zeros((1, x.shape[0], xw, MESH), dtype=np.int8)
    xg[0, :, :x.shape[1], 0] = x[:, :, 0].astype(np.int8)

    def padded(p):  # (H + 2, W + 2, C) -> (CT, (H + 3) 8 pixels, 8)
        t = np.zeros((ct, (h + 3) * MESH, MESH), dtype=np.int8)
        at = pixel(np.arange(h + 2)[:, None], np.arange(w + 2)[None, :])
        t[:, at, :] = p.reshape(h + 2, w + 2, ct, MESH).transpose(2, 0, 1, 3)
        return t

    pa, pb = padded(a["pa"]), padded(a["pb"])

    w0 = a["w0"]  # (KH, KW, 1, C): block (n, k = kh KW + kw), row j the output 8n + j, column 0
    bconv = np.zeros((ct, ds.KH * ds.KW, MESH, MESH), dtype=np.int8)
    bconv[:, :, :, 0] = w0[:, :, 0, :].reshape(ds.KH * ds.KW, ct, MESH).transpose(1, 0, 2)
    bdw = np.zeros((4, ct, 9, MESH, MESH), dtype=np.int8)  # diagonal: row j, column j
    wd = a["wd"].reshape(4, 9, ct, MESH).transpose(0, 2, 1, 3)  # (4, n, k, j)
    for j in range(MESH):
        bdw[:, :, :, j, j] = wd[..., j]
    wp_ = a["wp"]  # (4, Cin, Cout): block (n, k), row j output 8n + j, column t input 8k + t
    bpw = wp_.reshape(4, ct, MESH, ct, MESH).transpose(0, 3, 1, 4, 2)

    def crow(b):  # each output tile's 8 biases, twice: 16 int32
        return np.tile(b.reshape(ct, 1, MESH), (1, 2, 1)).reshape(-1).astype(np.int32)

    cs = [crow(a["b0"])] + [crow(a["bd"][k]) for k in range(4)]
    cs += [crow(a["bp"][k]) for k in range(4)]

    def col(t):  # per row 1..H its right border and row 2..H + 1's left: (CT, H, 2, 8)
        rows = np.arange(1, h + 1)[:, None]
        return t[:, pixel(rows + [[0, 1]], [[w + 1, 0]]), :].copy()

    return {"x": xg, "pa": pa, "pb": pb, "bconv": bconv, "bdw": bdw, "bpw": bpw, "c": cs,
            "cols_pa": col(pa), "cols_pb": col(pb)}


def plan(h, w, c, n):
    """The arena and the nine jobs: each a dict of its streamers' bases (arena offsets), loops
    and GeMMX's K, N, M and shift, and the buffer whose border column it overwrites."""
    g, ct, xw, wp = geometry(h, w, c)
    ar = Arena()
    plane_p = (h + 3) * MESH * MESH  # a padded buffer's tile
    plane_d = h * g * MESH  # d's and act's tile
    rows_x = ds.S * (h - 1) + ds.KH
    ar.take("xd", max(rows_x * xw * MESH, ct * plane_d))
    ar.take("pa", ct * plane_p)
    ar.take("pb", ct * plane_p)
    ar.take("bconv", ct * ds.KH * ds.KW * 64)
    ar.take("bdw", 4 * ct * 9 * 64)
    ar.take("bpw", 4 * ct * ct * 64)
    ar.take("c", 9 * ct * 64)
    ar.take("cols_pa", ct * h * 2 * MESH)  # two border pixels a row
    ar.take("cols_pb", ct * h * 2 * MESH)
    o = ar.off
    inner = int(pixel(1, 1)) * MESH  # a padded buffer's first interior pixel, a line's first
    jobs = []

    def job(a, a_ss, a_tb, a_ts, b, b_tb, b_ts, c_off, d, d_tb, d_ts, k, shift, fix=None):
        nn, m = ct, h
        assert np.prod(a_tb) == k * nn * m and np.prod(b_tb) == k * nn * m
        assert np.prod(d_tb) == nn * m
        # NB: the sparse interconnect lets channel r of B, C and D8 reach only the banks r mod 8,
        # so their bases and temporal strides must sit on 64-byte lines (A's may not)
        for base, ts in ((b, b_ts), (c_off, [0, 64, 0]), (d, d_ts)):
            if base % 64 or any(t % 64 for t in ts):
                sys.exit(f"ds_cnn_gemmx: a B, C or D8 base {base} or stride {ts} is not on a "
                         "64-byte line, which the KUL cluster's sparse interconnect refuses")
        jobs.append(dict(a=a, a_ss=a_ss, a_tb=a_tb, a_ts=a_ts, b=b, b_tb=b_tb, b_ts=b_ts,
                         c=c_off, c_tb=[1, nn, m], c_ts=[0, 64, 0], d=d, d_tb=d_tb, d_ts=d_ts,
                         k=k, n=nn, m=m, shift=shift, fix=fix))

    kk = ds.KH * ds.KW
    job(o["xd"], ds.S * MESH, [ds.KW, ds.KH, 1, ct, 1, h],
        [MESH, xw * MESH, 0, 0, 0, ds.S * xw * MESH],
        o["bconv"], [kk, ct, h], [64, kk * 64, 0], o["c"],
        o["pa"] + inner, [1, ct, h], [0, plane_p, wp * MESH], kk, ds.SHIFTS["conv"], "pa")
    for k in range(4):
        src = "pa" if k % 2 == 0 else "pb"
        dst = "pb" if k % 2 == 0 else "pa"
        job(o[src] + int(pixel(0, 0)) * MESH, MESH, [3, 3, 1, ct, 1, h],
            [MESH, wp * MESH, 0, plane_p, 0, wp * MESH],
            o["bdw"] + k * ct * 9 * 64, [9, ct, h], [64, 9 * 64, 0], o["c"] + (1 + k) * ct * 64,
            o["xd"], [1, ct, h], [0, plane_d, g * MESH], 9, ds.SHIFTS["dw"])
        if k < 3:
            d, d_ts, fix = o[dst] + inner, [0, plane_p, wp * MESH], dst
        else:
            d, d_ts, fix = o["pa"], [0, plane_d, g * MESH], None  # act
        job(o["xd"], MESH, [1, 1, ct, ct, 1, h], [0, 0, plane_d, 0, 0, g * MESH],
            o["bpw"] + k * ct * ct * 64, [ct, ct, h], [64, ct * 64, 0],
            o["c"] + (5 + k) * ct * 64, d, [1, ct, h], d_ts, ct, ds.SHIFTS["pw"], fix)
    geo = dict(g=g, ct=ct, wp=wp, plane_p=plane_p, plane_d=plane_d)
    return ar, jobs, geo


def walk(base, tb, ts):
    """A streamer's temporal addresses in order, loop 0 innermost."""
    idx = np.indices(tb[::-1]).reshape(len(tb), -1)[::-1]  # loop 0 fastest
    return base + (np.array(ts)[:, None] * idx).sum(axis=0)


def run(mem, j):
    """One job on the arena ``mem`` (uint8), as the streamers and GeMMX do it."""
    k, nn, m = j["k"], j["n"], j["m"]
    a_at = walk(j["a"], j["a_tb"], j["a_ts"])
    b_at = walk(j["b"], j["b_tb"], j["b_ts"])
    c_at = walk(j["c"], j["c_tb"], j["c_ts"])
    d_at = walk(j["d"], j["d_tb"], j["d_ts"])
    i8 = mem.view(np.int8)
    rows = np.arange(MESH)
    blk = 0
    for mi in range(m):
        for ni in range(nn):
            ch = np.arange(32)  # C: channel s0 + 8 s1 at 8 s0 + 0 s1, two int32 each
            caddr = c_at[mi * nn + ni] + (ch % 8) * 8
            cb = np.stack([mem[caddr + t] for t in range(8)], axis=1).copy().view(np.int32)
            acc = cb.reshape(MESH, MESH).astype(np.int64)
            for kk in range(k):
                aa = a_at[blk] + rows * j["a_ss"]
                ab = b_at[blk] + rows * MESH
                A = np.stack([i8[aa + t] for t in range(MESH)], axis=1).astype(np.int64)
                B = np.stack([i8[ab + t] for t in range(MESH)], axis=1).astype(np.int64)
                acc += A @ B.T
                blk += 1
            d8 = postprocessing_simd_golden_model(acc.astype(np.int32).reshape(-1), 0, 0,
                                                  j["shift"], 127, 0, 0, 1).astype(np.int8)
            at = d_at[mi * nn + ni]
            i8[at:at + 64] = d8


def simulate(images, ar, jobs, geo, a, h, w, c, n):
    """The program on a model of L1: the images placed, the jobs, the border copies, the pool
    and the classifier; the logits and act."""
    mem = np.zeros(ar.size, dtype=np.uint8)

    def put(name, arr):
        b = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        mem[ar.off[name]:ar.off[name] + b.size] = b

    for name in ("x", "pa", "pb", "bconv", "bdw", "bpw", "cols_pa", "cols_pb"):
        put("xd" if name == "x" else name, images[name])
    put("c", np.concatenate(images["c"]))
    g, ct = geo["g"], geo["ct"]
    for j in jobs:
        run(mem, j)
        if j["fix"]:
            restore(mem, ar.off[j["fix"]], ar.off["cols_" + j["fix"]], geo, h, w)
    act = mem[ar.off["pa"]:ar.off["pa"] + ct * geo["plane_d"]].view(np.int8)
    act = act.reshape(ct, h, g, MESH)[:, :, :w, :]
    s = act.astype(np.int64).sum(axis=(1, 2)).reshape(-1)
    a9 = ds.requant(s, ds.SHIFTS["pool"])
    return (a["wf"].astype(np.int64) @ a9.astype(np.int64) + a["bf"]).astype(np.int32)


def restore(mem, buf, cols, geo, h, w):
    """The DMA core's border copy: per tile and row 1..H its right border and the next row's
    left border, 8 bytes each, from the buffer's image."""
    for t in range(geo["ct"]):
        for r in range(h):
            for e, (row, col) in enumerate(((r + 1, w + 1), (r + 2, 0))):
                dst = buf + t * geo["plane_p"] + int(pixel(row, col)) * MESH
                src = cols + ((t * h + r) * 2 + e) * MESH
                mem[dst:dst + MESH] = mem[src:src + MESH]


def c_jobs(jobs, ar):
    """The job table as C."""
    def arr(v):
        return "{" + ", ".join(str(int(x)) for x in v) + "}"

    lines = ["static const sf_job_t sf_jobs[] = {"]
    for j in jobs:
        fix = ar.off[j["fix"]] if j["fix"] else -1
        cols = ar.off["cols_" + j["fix"]] if j["fix"] else -1
        lines.append(
            f"    {{{j['a']}, {j['a_ss']}, {arr(j['a_tb'])}, {arr(j['a_ts'])}, {j['b']}, "
            f"{arr(j['b_tb'])}, {arr(j['b_ts'])}, {j['c']}, {arr(j['c_tb'])}, {arr(j['c_ts'])}, "
            f"{j['d']}, {arr(j['d_tb'])}, {arr(j['d_ts'])}, {j['k']}, {j['n']}, {j['m']}, "
            f"{j['shift']}, {fix}, {cols}}},")
    lines.append("};")
    return "\n".join(lines)


def main():
    args = sfd.parse("ds_cnn_gemmx", ds.SIZES, ds.MULTIPLES)
    if args.type != "i8":
        sys.exit(f"ds_cnn_gemmx: TYPE={args.type}: the model is int8 in and int32 sums, "
                 "give TYPE=i8")
    a, out, seed = ds.arrays(args)
    h, w, c, n = args.H, args.W, args.C, args.N
    images = layouts(a, h, w, c)
    ar, jobs, geo = plan(h, w, c, n)
    got = simulate(images, ar, jobs, geo, a, h, w, c, n)
    if not np.array_equal(got, out):
        sys.exit("ds_cnn_gemmx: the jobs through the streamers' model and GeMMX's goldens are not "
                 "ds_cnn's logits")
    inputs = {"x_g": images["x"].reshape(-1), "pa_g": images["pa"].reshape(-1),
              "pb_g": images["pb"].reshape(-1), "b_conv": images["bconv"].reshape(-1),
              "b_dw": images["bdw"].reshape(-1), "b_pw": images["bpw"].reshape(-1),
              "cols_pa": images["cols_pa"].reshape(-1), "cols_pb": images["cols_pb"].reshape(-1),
              "wf": a["wf"].reshape(-1)}
    sfd.write("ds_cnn_gemmx", args, seed, inputs=inputs, outputs={"out": out})
    for name, v in (("c_all", np.concatenate(images["c"])), ("bf", a["bf"])):
        print(sfd.format_vector_definition("const acc_t", name, v, alignment=sfd.ALIGNMENT))
        print()
    g, ct, wp = geo["g"], geo["ct"], geo["wp"]
    defs = {"SF_ARENA": ar.size, "SF_G": g, "SF_CT": ct, "SF_WP": wp,
            "SF_PLANE_P": geo["plane_p"], "SF_PLANE_D": geo["plane_d"], "SF_JOBS": len(jobs)}
    defs.update({f"SF_OFF_{k.upper()}": v for k, v in ar.off.items()})
    for k, v in defs.items():
        print(f"#define {k} {v}")
    print()
    print("typedef struct {\n    int32_t a, a_ss, a_tb[6], a_ts[6];\n    int32_t b, b_tb[3], "
          "b_ts[3];\n    int32_t c, c_tb[3], c_ts[3];\n    int32_t d, d_tb[3], d_ts[3];\n"
          "    int32_t k, n, m, shift, fix, cols;\n} sf_job_t;\n")
    print(c_jobs(jobs, ar))


if __name__ == "__main__":
    main()
