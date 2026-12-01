#!/usr/bin/env python3
# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# gray_blur_threshold's data.h. The inputs as forge's kernels/image/gray_blur_threshold.py draws
# them: R, G and B, ROWS x COLS each, over all of uint8 (make_inputs; --range full draws them
# as every snitch-forge kernel does), then the threshold t, always over 110 to 146 (the kernel's
# ranges), an int16 the program loads at run time. The golden is the kernel's four passes at its
# casts: Y = (77 R + 150 G + 29 B) >> 8, X = (Y[:, j] + 2 Y[:, j + 1] + Y[:, j + 2]) >> 2,
# V = (X[i] + 2 X[i + 1] + X[i + 2]) >> 2, each sum at uint16 and stored as uint8, then
# T = 255 where V >= t (at int16), else 0. T, the interior (ROWS - 2) x (COLS - 2), is the
# output, out, at uint8 as the kernel's. Every array is stored row by row.

import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
import snitch_forge_data as sfd  # noqa: E402

T_RANGE = (110, 146)


def golden(r, g, b, t):
    """The kernel's gray_blur_threshold in NumPy, cast for cast."""
    u16 = np.uint16
    y = ((u16(77) * r.astype(u16) + u16(150) * g.astype(u16) + u16(29) * b.astype(u16))
         // u16(256)).astype(np.uint8)
    x = ((y[:, :-2].astype(u16) + u16(2) * y[:, 1:-1].astype(u16) + y[:, 2:].astype(u16))
         // u16(4)).astype(np.uint8)
    v = ((x[:-2, :].astype(u16) + u16(2) * x[1:-1, :].astype(u16) + x[2:, :].astype(u16))
         // u16(4)).astype(np.uint8)
    d = np.minimum(np.maximum(v.astype(np.int16) - t + np.int16(1), np.int16(0)), np.int16(1))
    return (np.int16(255) * d).astype(np.uint8)


def main():
    args = sfd.parse("gray_blur_threshold", ["ROWS", "COLS"])
    if args.type != "u8":
        sys.exit(f"gray_blur_threshold: TYPE={args.type}: the image is uint8 with uint16 sums, "
                 "give TYPE=u8")
    rng, seed = sfd.generator(args.seed)
    rows, cols = args.ROWS, args.COLS

    def plane():
        if args.range == "full":
            return sfd.draw(rng, rows * cols, np.uint8).reshape(rows, cols)
        return rng.integers(0, 255, size=(rows, cols), dtype=np.uint8, endpoint=True)

    r, g, b = plane(), plane(), plane()
    t = rng.integers(*T_RANGE, dtype=np.int16, endpoint=True)
    out = golden(r, g, b, t)
    assert out.shape == (rows - 2, cols - 2)
    inputs = {"R": r.flatten(), "G": g.flatten(), "B": b.flatten()}
    sfd.write("gray_blur_threshold", args, seed, inputs=inputs, outputs={})
    # t is an int16 and T a uint8, as the kernel's, not acc_t
    print(f"int16_t t = {int(t)};\n")
    flat = out.flatten()
    print(sfd.format_vector_declaration("in_t", "out", flat, alignment=sfd.ALIGNMENT))
    print()
    print(sfd.format_vector_definition("const in_t", "out_golden", flat))
    print()


if __name__ == "__main__":
    main()
