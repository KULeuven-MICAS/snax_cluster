#!/usr/bin/env python3
# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# ds_cnn_versacore's data.h: ds_cnn's arrays (its draw and forward, so every value and the logits
# are ds_cnn's at the same seed) laid out for the VersaCore of the cluster file --cfg names, and
# the whole model as eleven jobs on it. The array has one shape, [16, 8, 8]: a tile is 16 pixels
# by 8 output channels, a beat of A the pixels' words (8 values each), and a job computes
# D = C + sum over a tile's beats of A B^T.
#
# Activations are C8 planes: plane g holds the channels 8g .. 8g + 7 of every pixel as one word,
# column by column, so the pixels down a column are words in a row. Three kinds of buffer:
#
#   xp   the conv's input, packed: column q, row r holds x[2r + dh][2q + dw] in byte 4 dh + dw,
#        so the 10 x 4 window at stride 2 is 5 words down a column
#   p    the depthwise's input, padded: per plane W + 2 slots (the first and the last the left
#        and right border), each the top border, the H rows and the bottom border. One buffer,
#        pa, where the borders are zero (--range forge): a pointwise then writes the buffer the
#        depthwise before it read. Where they are data (--range full) pa and pb take turns, as
#        ds_cnn's.
#   d    the depthwise's output and the pointwise's input, per plane W columns
#
# A layer's tiles go down the columns, two a column for H = 25, a plane's first tiles of every
# column and then its second:
#
#   conv, pw   the rows 0 to 15 and 9 to 24: the rows 9 to 15 are computed twice, to the same
#              values
#   dw         the rows 0 to 12 and 12 to 24: A's last 3 channels are off, and what D writes for
#              them (a tile's rows 13 to 15) the column's second tile writes again, or nobody
#              reads
#
# The layers, a job each:
#
#   conv    A the packed input, B its weights (per plane and beat 8 rows of 8 taps), into pa's
#           interior
#   dw k    A the padded buffer at the tap's offset, B block-diagonal (row j has only channel
#           j's weight), a tap a beat, the tap's columns inside its rows; into d
#   pw k    A d's planes, one a beat, B the weights; into the padded buffer's interior
#   pool    a tile is the 8 planes (A's channels step by a plane), its beats the pixels, B an
#           identity block, the requant at shift 7; into p9
#   fc      A the pooled vector, B the classifier's weights, C its bias, D as it is (int32):
#           a tile's first row is 8 logits, laid one tile after the other
#
# C is a tile's bias row, read once and held for the tile's rows. Every requant is D's two
# rescales (snax-versacore-forge.h).
#
# Where the words lie in the banks decides the speed: a bank takes one request a cycle, and a
# reader that waits for another's word falls behind its own other channels, which then meet
# each other's words (A's 13 or 16 words of a beat are one bank on, each, at the next tap row).
# So a job's movers are laid out to keep off each other's banks. Per plane everything moves 8
# banks on, and with B's block of a plane on the banks 0 to 7:
#
#   depthwise   A's 13 words slide over the banks 8 to 22 with the tap's row, the same banks
#               for every tap column and every column. The second tiles are 12 rows down, so
#               12 banks on, and take their B from a second copy of the blocks that lies 12
#               banks on as well: B's channels reach every fourth bank for it (granularity 4).
#               D's first beat of a tile goes to the banks 24 to 31, which nobody reads, its
#               second to B's.
#   pointwise   d's planes are 8 banks apart and B's blocks follow each other, with d one
#               block past them: A's words move 8 banks a beat as B's do, always just after
#               them, and every bank is free one beat in four for D. A second tile's last
#               word is on B's first bank: it reads a beat late, where B has moved on.
#
# The inputs (the packed input, every B and C block, then the jobs' CSR values) lie in L1
# first, and data.h holds them as one image, sf_in, moved in one transfer; the padded buffers
# come from the zero memory when their borders are zero, as images otherwise. The CSR values
# are in L1 so that configuring a job reads them in a cycle each, and data.h lists the writes by
# CSR name (versacore_forge's csr_program). Before printing, the jobs run through
# versacore_forge's model of the movers, the array and D's rescales, and the logits must equal
# forward's.

import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
import snitch_forge_data as sfd  # noqa: E402
import versacore_forge as vf  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "ds_cnn_datagen", os.path.join(HERE, "../../ds_cnn/data/datagen.py"))
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)

MU = 16  # the array's rows: a tile's pixels
CH = 8  # channels a word: a plane's, and a tile's output channels
PH, PW = 2, 4  # the conv's window piece packed into a word
# A depthwise tile's pixels: with its 2 more tap rows, B's 8 words and a beat of D's 8, they
# leave a bank spare
DW_ROWS = MU - 3
# Where the buffers lie in the banks, in words past the depthwise's first B block: the padded
# buffers (A's first word of a tile), d (D's first beat of a tile), the pointwise's blocks (d
# is a block past them) and the depthwise's bias rows (read where nobody else does)
PHASE_P, PHASE_D, PHASE_PW, PHASE_C = 8, 24, 16, 24


def ceil(a, b):
    return -(-a // b)


def tiling(rows, size):
    """`rows` in tiles of `size` at one step: (tiles, step), or None."""
    count = ceil(rows, size)
    if count == 1:
        return (1, 0) if rows == size else None
    return (count, (rows - size) // (count - 1)) if (rows - size) % (count - 1) == 0 else None


class Geometry:
    """The sizes the layouts and the jobs share."""

    def __init__(self, cluster, h, w, c, n):
        if cluster.shapes != [(MU, CH, CH)]:
            vf.fail(f"ds_cnn_versacore takes the one shape [{MU}, {CH}, {CH}], the cluster has "
                    f"{cluster.shapes}")
        if (ds.S, ds.KW, ds.KH % PH) != (PH, PW, 0):
            vf.fail(f"the conv's packing takes stride {PH}, KW = {PW} and an even KH")
        if cluster.spatial["a"] != [MU] or cluster.granularity["a"] != 1:
            vf.fail("A takes one spatial dimension and every bank (granularity 1)")
        if cluster.granularity["c"] != 1:
            vf.fail("C and D take every bank (granularity 1)")
        if not cluster.masked["a"]:
            vf.fail("the depthwise's tiles and the pool take A's channel enable "
                    "(configurable_channel)")
        if cluster.banks != 32:
            vf.fail(f"{cluster.banks} banks: the layouts are for 32")
        self.h, self.w, self.c, self.n = h, w, c, n
        self.blk = CH * CH  # bytes of a B block
        self.cd = cluster.cd_bits // 8  # bytes of a C or D beat
        if self.cd != CH * CH:
            vf.fail(f"C and D of {cluster.cd_bits} bits: the jobs take 512, 8 pixels a beat of "
                    "D's bytes")
        self.ct, self.nt = c // CH, ceil(n, CH)
        self.round = cluster.banks * vf.WORD
        self.tile_beats = MU * CH // self.cd  # D beats of a tile's requantized pixels
        self.c_beats = MU * CH * 4 // self.cd  # C beats, and D beats of its int32, a tile
        self.b_align = cluster.granularity["b"] * vf.WORD
        if self.blk % self.b_align or (self.ct * self.blk) % self.round:
            vf.fail("B's blocks take a granularity that divides their 8 words, and the planes' "
                    "blocks whole bank rounds")

        # a column's tiles: (tiles, rows from one to the next), the conv's and the pointwise's
        # of all 16 pixels, the depthwise's of DW_ROWS
        self.full, self.dw = tiling(h, MU), tiling(h, DW_ROWS)
        if not self.full or not self.dw:
            vf.fail(f"H = {h}: no tiles of {MU} rows, or none of {DW_ROWS}, at one step cover "
                    "the rows")
        if (self.dw[1] * vf.WORD) % self.b_align:
            vf.fail(f"the depthwise's tiles are {self.dw[1]} rows apart, as are B's copies in "
                    f"the banks: B's granularity {cluster.granularity['b']} does not divide it")
        self.dw_mask = (1 << DW_ROWS) - 1

        self.conv_beats = ds.KH // PH
        self.pool_tiles = ceil(self.ct, MU)
        # the packed input: a column's rows, in words
        self.col_x = (h + self.conv_beats - 1) * vf.WORD
        # the padded buffers: a slot's rows in whole bank rounds, a plane 8 words more
        self.slot_p = ceil((h + 2) * vf.WORD, self.round) * self.round
        self.plane_p = ceil((w + 2) * self.slot_p - CH * 8, self.round) * self.round + CH * 8
        # d: a column's rows, with those a depthwise tile writes past the image, in whole bank
        # rounds, a plane 8 words more
        rows_d = (self.dw[0] - 1) * self.dw[1] + MU
        self.col_d = ceil(rows_d * vf.WORD, self.round) * self.round
        self.plane_d = w * self.col_d + CH * 8
        # the depthwise's blocks: a layer's taps and planes, and from a copy to the next
        self.bdw_layer = 9 * self.ct * self.blk
        self.bdw_copy = 4 * self.bdw_layer + self.dw[1] * vf.WORD


def images(a, g):
    """The arena's images by name: the packed input, pa and pb, every B block and C row."""
    h, w, ct, nt = g.h, g.w, g.ct, g.nt
    x = a["x"][:, :, 0].astype(np.int8)
    rx = g.col_x // 8
    xp = np.zeros((w, rx, 8), dtype=np.int8)  # column q, row r, byte 4 dh + dw
    for r in range(rx):
        for dh in range(PH):
            if PH * r + dh < x.shape[0]:
                for dw in range(PW):
                    xp[:, r, PW * dh + dw] = x[PH * r + dh, PH * np.arange(w) + dw]

    def padded(p):  # (H + 2, W + 2, C) -> (CT planes, W + 2 slots, the slot's words, 8)
        t = np.zeros((ct, g.plane_p // 8, 8), dtype=np.int8)
        src = p.reshape(h + 2, w + 2, ct, CH).transpose(2, 1, 0, 3)  # (plane, slot, row, ch)
        for s in range(w + 2):
            t[:, s * g.slot_p // 8:s * g.slot_p // 8 + h + 2, :] = src[:, s]
        return t

    # the conv: block (n, beat p), row j the output 8n + j, byte the tap 4 dh + dw of window
    # rows 2p + dh
    w0 = a["w0"][:, :, 0, :].reshape(g.conv_beats, PH * PW, ct, CH)  # (p, tap, n, j)
    bconv = w0.transpose(2, 0, 3, 1)
    # the depthwise: block (k, kh, kw, n), row j channel 8n + j alone; a tap's blocks for the
    # planes side by side, so a step to the next plane is one block and a step to the next tap
    # whole bank rounds. One copy for each tile of a column, each as far on in the banks as its
    # tile is down the column.
    wd = a["wd"].reshape(4, 3, 3, ct, CH)  # (k, kh, kw, n, j)
    one = np.zeros((4, 3, 3, ct, CH, CH), dtype=np.int8)
    for j in range(CH):
        one[:, :, :, :, j, j] = wd[..., j]
    bdw = np.zeros((g.dw[0], g.bdw_copy), dtype=np.int8)
    bdw[:, :one.size] = one.reshape(-1)
    # the pointwise: block (k, n, plane b), row j the output 8n + j, byte t the input 8b + t
    wp = a["wp"].reshape(4, ct, CH, ct, CH)  # (k, plane, t, n, j)
    bpw = wp.transpose(0, 3, 1, 4, 2)
    # the classifier: block (n, plane b), row j the class 8n + j
    wf = np.zeros((nt * CH, g.c), dtype=np.int8)
    wf[:g.n] = a["wf"]
    bfc = wf.reshape(nt, CH, ct, CH).transpose(0, 2, 1, 3)
    # the pool: one block, row j channel j of each plane
    bpool = np.eye(CH, dtype=np.int8)

    def crows(b, tiles):  # a tile's 8 biases, as many times as a C beat holds
        b8 = b.astype(np.int32).reshape(tiles, CH)
        return np.tile(b8, (1, g.cd // (CH * 4))).reshape(-1)

    bf = np.zeros(nt * CH, dtype=np.int32)
    bf[:g.n] = a["bf"]
    c_rows = np.concatenate(
        [crows(a["b0"], ct)] + [crows(a["bd"][k], ct) for k in range(4)]
        + [crows(a["bp"][k], ct) for k in range(4)] + [crows(bf, nt)]
        + [np.zeros(g.cd // 4, dtype=np.int32)])
    return {"xp": xp, "bconv": bconv, "bdw": bdw, "bpw": bpw, "bfc": bfc, "bpool": bpool,
            "c": c_rows, "pa": padded(a["pa"]), "pb": padded(a["pb"])}


def plan(cluster, g, img, two_pads):
    """The arena and the jobs. two_pads: the padded buffers pa and pb in turn, as ds_cnn's,
    where one would do."""
    h, w, ct, nt, blk, cd = g.h, g.w, g.ct, g.nt, g.blk, g.cd
    c_at = {"conv": 0, "dw": ct, "pw": 5 * ct, "fc": 9 * ct, "zero": 9 * ct + nt}
    ar = vf.Arena()
    for name in ("xp", "bconv", "bdw"):
        ar.take(name, img[name].nbytes, align=blk)
    first = ar.off["bdw"]  # the bank phases below are from the depthwise's first block

    def past(words, at=0):  # a block's phase for its byte `at` to lie that many words on
        return (g.round, (first + words * vf.WORD - at) % g.round)

    ar.take("bpw", img["bpw"].nbytes, phase=past(PHASE_PW))
    ar.take("bfc", img["bfc"].nbytes, align=blk)
    ar.take("bpool", img["bpool"].nbytes, align=blk)
    ar.take("c", img["c"].nbytes, phase=past(PHASE_C, c_at["dw"] * cd))
    ar.take("jobs", 11 * vf.job_csr_num(cluster) * 4)
    in_bytes = ar.close()
    pads = ("pa", "pb") if two_pads else ("pa",)
    for name in pads:
        ar.take(name, ct * g.plane_p, align=8, phase=past(PHASE_P))
    ar.take("d", ct * g.plane_d, phase=past(PHASE_D))
    ar.take("p9", g.pool_tiles * MU * CH)
    fc_step = ceil(32 * nt, cd) * cd  # between a tile's beats: past every tile's first row
    ar.take("logits", g.c_beats * fc_step + 32 * nt + cd)
    ar.take("tail", 2 * MU * 8 + 64)  # what the last jobs' unused channels read past
    ar.close(align=blk)
    o = ar.off

    def p_at(buf, plane, slot, row):
        return o[buf] + plane * g.plane_p + slot * g.slot_p + row * 8

    jobs = []

    def job(name, beats, tiles, shift, a, b, c, d):
        jobs.append(dict(name=name, shape=0, beats=beats, tiles=tiles, shift=shift,
                         a=a, b=b, c=c, d=d))

    def c_rows(row, tiles):  # a plane's bias row, held for its tiles
        return vf.mover(o["c"] + row * cd, [g.c_beats * tiles, ct], [0, cd])

    def into(base, step, col, plane):  # D's beats of a tile, then the tiles as A's
        tiles, rows = step
        return vf.mover(base, [g.tile_beats, w, tiles, ct], [cd, col, rows * 8, plane])

    ft, fs = g.full
    dt, dstep = g.dw
    # the conv: the window's words down the packed column, into pa's interior
    job("conv", g.conv_beats, ct * w * ft, ds.SHIFTS["conv"],
        vf.mover(o["xp"], [g.conv_beats, w, ft, ct], [8, g.col_x, fs * 8, 0]),
        vf.mover(o["bconv"], [g.conv_beats, ft * w, ct], [blk, 0, g.conv_beats * blk]),
        c_rows(c_at["conv"], ft * w),
        into(p_at("pa", 0, 1, 1), g.full, g.slot_p, g.plane_p))
    for k in range(4):
        src = pads[k % len(pads)]
        dst = pads[(k + 1) % len(pads)] if k < 3 else "pa"  # the fourth into the pool's input
        # the depthwise: the taps kw across the slots, kh down the padded column; a plane's
        # first tiles of every column, then its second, whose B is the copy of their place
        job(f"dw{k + 1}", 9, ct * w * dt, ds.SHIFTS["dw"],
            vf.mover(p_at(src, 0, 0, 0), [3, 3, w, dt, ct],
                     [g.slot_p, 8, g.slot_p, dstep * 8, g.plane_p], enable=g.dw_mask),
            vf.mover(o["bdw"] + k * g.bdw_layer, [9, w, dt, ct], [ct * blk, 0, g.bdw_copy, blk]),
            c_rows(c_at["dw"] + k * ct, dt * w),
            into(o["d"], g.dw, g.col_d, g.plane_d))
        # the pointwise: d's planes, into the interior of the padded buffer
        job(f"pw{k + 1}", ct, ct * w * ft, ds.SHIFTS["pw"],
            vf.mover(o["d"], [ct, w, ft, ct], [g.plane_d, g.col_d, fs * 8, 0]),
            vf.mover(o["bpw"] + k * ct * ct * blk, [ct, ft * w, ct], [blk, 0, ct * blk]),
            c_rows(c_at["pw"] + k * ct, ft * w),
            into(p_at(dst, 0, 1, 1), g.full, g.slot_p, g.plane_p))
    # the pool: a tile the planes, its beats the pixels down each column
    mask = (1 << ct) - 1 if ct < MU else None
    job("pool", h * w, g.pool_tiles, ds.SHIFTS["pool"],
        vf.mover(p_at("pa", 0, 1, 1), [h, w, g.pool_tiles], [8, g.slot_p, MU * g.plane_p],
                 [g.plane_p], enable=mask),
        vf.mover(o["bpool"], [h * w, g.pool_tiles], [0, 0]),
        vf.mover(o["c"] + c_at["zero"] * cd, [g.c_beats * g.pool_tiles], [0]),
        vf.mover(o["p9"], [g.tile_beats * g.pool_tiles], [cd]))
    # the classifier: a tile's first row is its 8 logits, the tiles' first rows in a row
    job("fc", ct, nt, 0,
        vf.mover(o["p9"], [ct, nt], [8, 0], [8], enable=1),
        vf.mover(o["bfc"], [ct, nt], [blk, ct * blk]),
        vf.mover(o["c"] + c_at["fc"] * cd, [g.c_beats, nt], [0, cd]),
        vf.mover(o["logits"], [g.c_beats, nt], [fc_step, 32]))
    return ar, jobs, in_bytes


def main():
    cfg = None
    if "--cfg" in sys.argv:
        i = sys.argv.index("--cfg")
        cfg = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    if not cfg or not os.path.isfile(cfg):
        sys.exit(f"ds_cnn_versacore: --cfg {cfg}: give the cluster file (build with "
                 "CFG_OVERRIDE=cfg/snax_versacore_kws_cluster.hjson)")
    args = sfd.parse("ds_cnn_versacore", ds.SIZES, ds.MULTIPLES)
    if args.type != "i8":
        sys.exit(f"ds_cnn_versacore: TYPE={args.type}: the model is int8 in and int32 sums, "
                 "give TYPE=i8")
    cluster = vf.Cluster(cfg)
    a, out, seed = ds.arrays(args)
    g = Geometry(cluster, args.H, args.W, args.C, args.N)
    img = images(a, g)
    zero_pads = not (img["pa"].any() or img["pb"].any())
    ar, jobs, in_bytes = plan(cluster, g, img, not zero_pads)
    text, values = vf.csr_program(cluster, jobs)
    img["jobs"] = values

    mem = np.zeros(ar.size, dtype=np.uint8)
    for name, arr in img.items():
        if name in ar.off:
            raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
            mem[ar.off[name]:ar.off[name] + raw.size] = raw
    sf_in = mem[:in_bytes].view(np.int8).copy()
    cycles = [vf.run(mem, cluster, j) for j in jobs]
    got = mem[ar.off["logits"]:ar.off["logits"] + 32 * g.nt].view(np.int32)[:args.N]
    if not np.array_equal(got, out):
        sys.exit("ds_cnn_versacore: the jobs through the model of the movers, the array and "
                 "the rescales are not ds_cnn's logits")

    inputs = {"sf_in": sf_in}
    if not zero_pads:
        inputs.update(sf_pa=img["pa"].reshape(-1), sf_pb=img["pb"].reshape(-1))
    sfd.write("ds_cnn_versacore", args, seed, inputs=inputs, outputs={"out": out})
    defs = {"SF_ARENA": ar.size, "SF_ARENA_ALIGN": g.round, "SF_JOBS": len(jobs),
            "SF_IDEAL_CYCLES": sum(cycles), "SF_ZERO_PADS": int(zero_pads),
            "SF_PAD_BYTES": g.ct * g.plane_p}
    defs.update({f"SF_OFF_{k.upper()}": v for k, v in ar.off.items()})
    for k, v in defs.items():
        print(f"#define {k} {v}")
    print(f'#define SF_CLUSTER "{cluster.name}"')
    print()
    print("// The jobs, each with the reads of A and B a beat that share a bank with another:")
    for i, j in enumerate(jobs):
        print(f"//   {i} {j['name']}: {vf.bank_conflicts(cluster, j):.2f}")
    print(text)


if __name__ == "__main__":
    main()
