#!/usr/bin/env python3
# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# ds_cnn's data.h: keyword spotting's DS-CNN (MLPerf Tiny) in integers, as forge's
# kernels/dl/ds_cnn.py draws and computes it. H x W output pixels (25 x 5), C channels (64), N
# classes (12):
#
#   x    the conv's input, (S (H - 1) + KH, S (W - 1) + KW, 1) int32 (58 x 12): KWS's 49 x 10
#        inside TF's "same" padding, int8 values
#   w0   the conv's weights (KH, KW, 1, C) int8, KH x KW = 10 x 4 at stride S = 2; b0 (C) int32
#   wd   the four depthwise layers' weights (4, 3, 3, C) int8; bd (4, C) int32
#   wp   the four pointwise layers' weights (4, C, C) int8, (Cin, Cout); bp (4, C) int32
#   wf   the classifier's weights (N, C) int8; bf (N) int32
#   pa   pb   the two padded buffers (H + 2, W + 2, C) int8, the depthwise's inputs in turn
#   out  the logits (N) int32
#
# The layers: the conv into pa's interior, requant shift 10; four pairs of a 3 x 3 depthwise
# (shift 9) from pa, pb, pa, pb into d, and a pointwise (shift 10) from d into the interior of
# the other buffer, the fourth into act; the pool sums act's H W pixels per channel (shift 7);
# the classifier out = wf a9 + bf. Every requant is min(max(z >> s, 0), 127) as int8 (z >> s is
# the kernel's floor division). With --range forge the inputs are make_inputs' (the border of
# pa and pb and x's padding zero); with --range full every array is drawn again from the seed,
# uniform over its type or its range (x int8 values, the biases over -2^15 to 2^15 - 1), in the
# kernel's argument order, as forge's full_range: the borders then are data too. draw and
# forward are also ds_cnn_gemmx's, so both programs take the same values.

import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
import snitch_forge_data as sfd  # noqa: E402

KH, KW, S = 10, 4, 2
I8 = (-128, 127)
BIAS = (-(2**15), 2**15 - 1)
SHIFTS = {"conv": 10, "dw": 9, "pw": 10, "pool": 7}
SIZES = ["H", "W", "C", "N"]
MULTIPLES = {"H": 1, "W": 1, "C": 8, "N": 1}


def shapes(h, w, c, n):
    """Every array's shape, in the kernel's argument order (full_range draws in it)."""
    return {
        "x": (S * (h - 1) + KH, S * (w - 1) + KW, 1),
        "w0": (KH, KW, 1, c), "b0": (c,),
        "wd": (4, 3, 3, c), "bd": (4, c),
        "wp": (4, c, c), "bp": (4, c),
        "wf": (n, c), "bf": (n,),
        "pa": (h + 2, w + 2, c), "pb": (h + 2, w + 2, c),
        "out": (n,),
    }  # fmt: skip


DTYPES = {"x": np.int32, "b0": np.int32, "bd": np.int32, "bp": np.int32, "bf": np.int32,
          "out": np.int32}  # every other int8
RANGES = {"x": I8, "b0": BIAS, "bd": BIAS, "bp": BIAS, "bf": BIAS}


def draw(rng, h, w, c, n, full):
    """The arrays as forge's ds_cnn has them at seed ``rng``'s: make_inputs, or with ``full``
    each drawn again from the same seed (give a fresh generator), as full_range."""
    sh = shapes(h, w, c, n)
    if full:
        out = {}
        for name, shape in sh.items():
            dt = DTYPES.get(name, np.int8)
            info = np.iinfo(dt)
            lo, hi = RANGES.get(name, (info.min, info.max))
            out[name] = rng.integers(lo, hi, size=shape, dtype=dt, endpoint=True)
        return out
    rows, cols = sh["x"][:2]
    h_in, w_in = 2 * h - 1, 2 * w
    top, left = (rows - h_in) // 2, (cols - w_in) // 2
    x = np.zeros(sh["x"], dtype=np.int32)
    x[top:top + h_in, left:left + w_in, :] = rng.integers(*I8, size=(h_in, w_in, 1),
                                                          dtype=np.int32, endpoint=True)

    def i8(*shape):
        return rng.integers(*I8, size=shape, dtype=np.int8, endpoint=True)

    def bias(*shape):
        return rng.integers(*BIAS, size=shape, dtype=np.int32, endpoint=True)

    out = {"x": x, "w0": i8(*sh["w0"]), "b0": bias(c), "wd": i8(*sh["wd"]), "bd": bias(4, c),
           "wp": i8(*sh["wp"]), "bp": bias(4, c), "wf": i8(n, c), "bf": bias(n)}
    out["pa"] = np.zeros(sh["pa"], dtype=np.int8)
    out["pb"] = np.zeros(sh["pb"], dtype=np.int8)
    out["out"] = np.zeros(n, dtype=np.int32)
    return out


def requant(z, shift):
    return np.minimum(np.maximum(z >> shift, 0), 127).astype(np.int8)


def forward(a):
    """The logits and every layer's activation, as ds_cnn_ref: int64 sums, the requants as
    the kernel's. ``acts``: the conv's, then per pair the depthwise's and the pointwise's, then
    the pool's a9."""
    x, pa, pb = a["x"], a["pa"].copy(), a["pb"].copy()
    h, w, c = pa.shape[0] - 2, pa.shape[1] - 2, pa.shape[2]
    z = np.zeros((h, w, c), dtype=np.int64) + a["b0"]
    for kh in range(KH):
        for kw in range(KW):
            xs = x[kh:kh + S * h:S, kw:kw + S * w:S].astype(np.int64)
            z += xs @ a["w0"][kh, kw].astype(np.int64)
    act = requant(z, SHIFTS["conv"])
    acts = [act]
    for k in range(4):
        pad = pa if k % 2 == 0 else pb
        pad[1:-1, 1:-1] = act
        z = np.zeros((h, w, c), dtype=np.int64) + a["bd"][k]
        for kh in range(3):
            for kw in range(3):
                z += pad[kh:kh + h, kw:kw + w].astype(np.int64) * a["wd"][k, kh, kw]
        d = requant(z, SHIFTS["dw"])
        z = d.reshape(-1, c).astype(np.int64) @ a["wp"][k].astype(np.int64) + a["bp"][k]
        act = requant(z, SHIFTS["pw"]).reshape(h, w, c)
        acts += [d, act]
    s = act.astype(np.int64).sum(axis=(0, 1))
    a9 = requant(s, SHIFTS["pool"])
    acts.append(a9)
    out = (a["wf"].astype(np.int64) @ a9.astype(np.int64) + a["bf"]).astype(np.int32)
    return out, acts


def arrays(args):
    """The command line's arrays, their logits and the seed used."""
    rng, seed = sfd.generator(args.seed)
    a = draw(rng, args.H, args.W, args.C, args.N, args.range == "full")
    out, _ = forward(a)
    return a, out, seed


def main():
    args = sfd.parse("ds_cnn", SIZES, MULTIPLES)
    if args.type != "i8":
        sys.exit(f"ds_cnn: TYPE={args.type}: the model is int8 in and int32 sums, give TYPE=i8")
    a, out, seed = arrays(args)
    inputs = {k: a[k].reshape(-1) for k in ("w0", "wd", "wp", "wf", "pa", "pb")}
    sfd.write("ds_cnn", args, seed, inputs=inputs, outputs={"out": out})
    for k in ("x", "b0", "bd", "bp", "bf"):  # int32, as the sums
        print(sfd.format_vector_definition("const acc_t", k, a[k].reshape(-1),
                                           alignment=sfd.ALIGNMENT))
        print()


if __name__ == "__main__":
    main()
