#!/usr/bin/env python3
# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# mlp_int_gemmx's data.h: mlp_int's arrays (its draw and forward, so x, the weights, the biases and
# the logits are mlp_int's at the same seed) laid out for GeMMX's 8 x 8 x 8 array, which computes
# a layer as D = A B + C over 8 x 8 blocks:
#
#   W1..W3  A: W_l cut into 8 x 8 blocks, block (m, k) at 64 (m K + k), its byte 8 r + s holding
#           W_l[8m + r][8k + s] (constants, so the layout costs nothing at run time)
#   xb      B of layer 1, read with the transposer on: block k at 64 k, its byte 8 t + c holding
#           x[8k + t] in column c; column 0 at batch 1, the other 7 zero. Layer l's D8 output has
#           this layout for layer l + 1, so the layers chain through L1 as they are.
#   c1..c3  C: block m at 256 m (int32), its element 8 r + c holding b_l[8m + r] in the columns
#           in use, 0 in the others, so an unused column stays 0 through every layer
#   out     the logits, (D3, batch) row by row: what the DMA takes from layer 3's D32, 4 bytes
#           per column of every 32
#
# --batch B (1 or 8) draws B - 1 more inputs after the biases, so column 0 is mlp_int's x. Before
# printing, the layout is run through snax_utils' GeMMX goldens (block_gemm_golden_model, then
# postprocessing_simd_golden_model at shift 10, multiplier 1, zero points 0, clip 0..127) and the
# logits must equal forward's.

import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
sys.path.append(os.path.join(HERE, "../../../../../../../util/sim/"))
import snitch_forge_data as sfd  # noqa: E402
from snax_utils import block_gemm_golden_model, postprocessing_simd_golden_model  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "mlp_int_datagen", os.path.join(HERE, "../../mlp_int/data/datagen.py"))
mlp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mlp)

MESH = 8  # GeMMX's mesh rows, tile and columns


def tile_a(w):
    """W (D_out, D_in) as 8 x 8 blocks, block (m, k) row-major inside, blocks (m, k)."""
    m, k = w.shape[0] // MESH, w.shape[1] // MESH
    return w.reshape(m, MESH, k, MESH).transpose(0, 2, 1, 3).reshape(-1)


def tile_b(a, batch):
    """An activation (D,) or (D, batch) as B blocks: block k, its row t the input 8k + t, its
    column c the batch column c, zero beyond the batch."""
    p = np.zeros((a.shape[0], MESH), dtype=np.int8)
    p[:, :batch] = a.reshape(a.shape[0], -1)
    return p.reshape(-1)


def tile_c(b, batch):
    """A bias (D,) as C blocks of int32: block m, its row r the output 8m + r, the bias in the
    batch columns, zero beyond."""
    p = np.zeros((b.shape[0], MESH), dtype=np.int32)
    p[:, :batch] = b[:, None]
    return p.reshape(-1)


def gemmx(a_mem, b_mem, c_mem, m, k, requant):
    """One layer as GeMMX computes it on these layouts: B is read through the transposer, so the
    golden takes each B block transposed; D8 (requant) or D32, in memory order."""
    b_t = b_mem.reshape(k, MESH, MESH).transpose(0, 2, 1).reshape(-1)
    d32 = block_gemm_golden_model(m, k, 1, MESH, MESH, MESH, a_mem, b_t, 0, 0, c_mem)
    if not requant:
        return d32.astype(np.int32)
    # NB: shift 10 with multiplier 1 is (z >> 9) >> 1, the MLP's floor division by 1024
    return postprocessing_simd_golden_model(d32, 0, 0, mlp.SHIFT, 127, 0, 0, 1).astype(np.int8)


def check(d, wt, xb, cs, out, batch):
    """The layers through GeMMX's goldens, chained D8 to B; layer 3's D32 columns must be out."""
    b = xb
    for k in range(3):
        b = gemmx(wt[k], b, cs[k], d[k + 1] // MESH, d[k] // MESH, k < 2)
    got = b.reshape(d[3], MESH)[:, :batch]
    if not np.array_equal(got, out.reshape(d[3], batch)):
        sys.exit("mlp_int_gemmx: the tiled layers through GeMMX's goldens are not mlp_int's logits")


def main():
    batch = 1
    if "--batch" in sys.argv:
        i = sys.argv.index("--batch")
        batch = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    if batch not in (1, MESH):
        sys.exit(f"mlp_int_gemmx: BATCH={batch}: give 1 or {MESH}")
    args = sfd.parse("mlp_int_gemmx", ["D0", "D1", "D2", "D3"])
    if args.type != "i8":
        sys.exit(f"mlp_int_gemmx: TYPE={args.type}: the MLP is int8 in and int32 sums, "
                 "give TYPE=i8")
    if batch > 1:  # in data.h's first line and SF_SIZE, as snb's sizes
        args.BATCH = batch
        args.sizes.append("BATCH")
    rng, seed = sfd.generator(args.seed)
    d = [args.D0, args.D1, args.D2, args.D3]
    x, w, b, i8 = mlp.draw(args, rng, d)
    xs = x if batch == 1 else np.stack([x] + [i8(d[0]) for _ in range(batch - 1)], axis=1)
    out, _ = mlp.forward(xs, w, b)
    wt = [tile_a(w[k]) for k in range(3)]
    xb = tile_b(xs, batch)
    cs = [tile_c(b[k], batch) for k in range(3)]
    check(d, wt, xb, cs, out, batch)
    inputs = {"xb": xb, "W1": wt[0], "W2": wt[1], "W3": wt[2]}
    sfd.write("mlp_int_gemmx", args, seed, inputs=inputs, outputs={"out": out.reshape(-1)})
    for k in range(3):  # C, int32 as the sums
        print(sfd.format_vector_definition("const acc_t", f"c{k + 1}", cs[k],
                                           alignment=sfd.ALIGNMENT))
        print()


if __name__ == "__main__":
    main()
