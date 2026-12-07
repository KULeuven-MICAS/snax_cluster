#!/usr/bin/env python3
# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

"""Draw the encoder inputs and compute the golden Y in logical tensor order."""

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))
import snitch_forge_data as sfd  # noqa: E402


HEADS = 4


def make_inputs(rng, tokens, d, f):
    shapes = [(tokens, d), (d, d), (d, d), (d, d), (d, d), (f, d), (d, f)]
    return [rng.integers(-128, 127, size=shape, dtype=np.int8, endpoint=True)
            for shape in shapes]


def encoder_int_ref(x, wq, wk, wv, wo, w1, w2):
    # Promote before the dot product so full-range int8 inputs accumulate exactly.
    def linear(a, w):
        return a @ w.astype(np.int32).T

    q, k, v = (np.clip(linear(x, w) >> 10, -128, 127) for w in (wq, wk, wv))
    o = np.empty_like(q)
    dh = x.shape[1] // HEADS
    for head in range(HEADS):
        cols = slice(head * dh, (head + 1) * dh)
        scores = np.clip((q[:, cols] @ k[:, cols].T) >> 8, -128, 127)
        delta = scores - scores.max(axis=1, keepdims=True)
        z = (-delta) // 11
        p = delta + 11 * z
        exp = ((p + 21) ** 2 + 245) >> z
        factor = (1 << 23) // exp.sum(axis=1, keepdims=True, dtype=np.int32)
        o[:, cols] = np.clip(((exp @ v[:, cols]) * factor) >> 23, -128, 127)
    a = np.clip((linear(o, wo) >> 8) + x, -128, 127)
    g = np.clip(linear(a, w1) >> 10, 0, 127)
    return np.clip((linear(g, w2) >> 10) + a, -128, 127).astype(np.int8)


def main():
    args = sfd.parse("encoder_int_versacore", ("L", "D", "F"))
    if args.type != "int8":
        sys.exit("encoder_int_versacore requires --type int8")
    if (args.L, args.D, args.F) not in ((8, 32, 64), (32, 64, 256)):
        sys.exit("use L,D,F = 8,32,64 (check) or 32,64,256 (full)")
    args.H = HEADS
    args.sizes.insert(2, "H")
    rng, seed = sfd.generator(args.seed)
    # The workload already draws full-range int8. Keep its exact seeded order
    # for both snitch-forge range options, including NumPy's draw dtype.
    inputs = make_inputs(rng, args.L, args.D, args.F)
    golden = encoder_int_ref(*inputs)
    sfd.write("encoder_int_versacore", args, seed,
              {"sf_in": np.concatenate([a.ravel() for a in inputs])},
              {"out": golden.ravel()})


if __name__ == "__main__":
    main()
