#!/usr/bin/env python3
# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# mlp_int's data.h. The inputs as forge's kernels/dl/mlp_int.py draws them (make_inputs: x, then
# per layer its weights W_l, D_l rows of D_{l-1}, and its bias b_l): x and the weights over all
# of int8 (both ranges give the same distribution), the biases always over -2^15 to 2^15 - 1,
# as the kernel's ranges give them on full-range data too. Per layer the int32 sum z = b + W a;
# after layers 1 and 2, a = min(max(z >> 10, 0), 127) as int8 (z >> 10 is the kernel's floor
# division by 1024); the logits z3 are the output, out. Every matrix is stored row by row.

import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
import snitch_forge_data as sfd  # noqa: E402

BIAS = (-(2**15), 2**15 - 1)


def main():
    args = sfd.parse("mlp_int", ["D0", "D1", "D2", "D3"])
    if args.type != "i8":
        sys.exit(f"mlp_int: TYPE={args.type}: the MLP is int8 in and int32 sums, give TYPE=i8")
    rng, seed = sfd.generator(args.seed)
    d = [args.D0, args.D1, args.D2, args.D3]

    def i8(n):
        if args.range == "full":
            return sfd.draw(rng, n, np.int8)
        return rng.integers(-128, 127, size=n, dtype=np.int8, endpoint=True)

    def bias(n):
        return rng.integers(*BIAS, size=n, dtype=np.int32, endpoint=True)

    x = i8(d[0])
    w, b = [], []
    for k in range(3):
        w.append(i8(d[k + 1] * d[k]))
        b.append(bias(d[k + 1]))
    a = x
    for k in range(3):
        prod = w[k].astype(np.int32).reshape(d[k + 1], d[k]) * a.astype(np.int32)
        z = b[k] + np.sum(prod, axis=1, dtype=np.int32)
        a = np.minimum(np.maximum(z >> 10, 0), 127).astype(np.int8) if k < 2 else z
    inputs = {"x": x, "W1": w[0], "W2": w[1], "W3": w[2]}
    sfd.write("mlp_int", args, seed, inputs=inputs, outputs={"out": a})
    for k in range(3):  # the biases are int32, as the sums
        print(sfd.format_vector_definition("const acc_t", f"b{k + 1}", b[k],
                                           alignment=sfd.ALIGNMENT))
        print()


if __name__ == "__main__":
    main()
