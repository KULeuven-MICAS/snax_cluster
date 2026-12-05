#!/usr/bin/env python3
# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# mlp_int_versacore's data.h: mlp_int's arrays (its draw and forward, so x, the weights, the
# biases and the logits are mlp_int's at the same seed) laid out for the VersaCore of the cluster
# file --cfg names, and the three layers as jobs on it, one a layer.
#
# A layer z = W a + b is a job on the array's shape [Mu, Ku, Nu = 1]: Mu outputs a tile, each
# taking Ku columns of its row a beat. D_in is Ku times the beats a tile, D_out Mu times the
# tiles.
#
#   W1..W3  A: W_l cut into tiles of Mu rows and beats of Ku columns, beat j of tile t at
#           Mu Ku (t J + j), its byte Ku m + k holding W_l[Mu t + m][Ku j + k] (constants, so
#           the layout costs nothing at run time). A beat is as many bytes as A's channels, so
#           channel i reads bank i alone and the beats follow each other in memory.
#   x       B of layer 1, as it is: a beat is Ku bytes of the activation, the beats of a tile
#           are the activation, read again for every tile
#   b1..b3  C: the biases as they are, int32, Mu a tile, in beats of the serial width
#   a1, a2  D of layers 1 and 2 through the requant, int8, as they are: the next layer's B
#   out     D of layer 3, the int32 sums: the logits
#
# The inputs lie in L1 in that order (the weights, x, the biases, then the jobs' CSR values),
# and data.h holds them as one image of that part of L1, sf_in, so the DMA moves them in one
# transfer; a1, a2 and out follow. The CSR values are in L1 so that configuring a job reads
# them in a cycle each, and data.h lists the writes by CSR name (versacore_forge's csr_program).
# Before printing, the jobs run through versacore_forge's model of the movers, the array and D's
# two rescales, and the logits must equal forward's.

import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
import snitch_forge_data as sfd  # noqa: E402
import versacore_forge as vf  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "mlp_int_datagen", os.path.join(HERE, "../../mlp_int/data/datagen.py"))
mlp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mlp)


def ceil_to(n, m):
    return -(-n // m) * m


def tile_a(w, mu, ku):
    """W (D_out, D_in) as beats: beat j of tile t holds rows Mu t .. of columns Ku j ..; the
    rows up to whole tiles are zero."""
    rows = ceil_to(w.shape[0], mu)
    wp = np.zeros((rows, w.shape[1]), dtype=w.dtype)
    wp[:w.shape[0]] = w
    t, j = rows // mu, w.shape[1] // ku
    return wp.reshape(t, mu, j, ku).transpose(0, 2, 1, 3).reshape(-1)


def plan(cluster, d):
    """The arena and the three jobs. A's blocks sit on its beat, so each channel keeps its
    bank; the others on a 64-byte line. The inputs come first, in one run of bytes. A layer's
    outputs go up to whole tiles: the rows past D_out have zero weights, their bias and their
    output the bytes after the layer's own, which nothing reads."""
    if len(cluster.shapes) != 1 or cluster.shapes[0][2] != 1:
        vf.fail(f"mlp_int_versacore takes one shape [Mu, Ku, 1], the cluster has "
                f"{cluster.shapes}")
    mu, ku, _ = cluster.shapes[0]
    beat_a, cd = mu * ku, cluster.cd_bits // 8
    if beat_a != cluster.channels["a"] * vf.WORD:
        vf.fail(f"A's beat of {beat_a} bytes is not its {cluster.channels['a']} channels")
    if (mu * 4) % cd:
        vf.fail(f"a tile's {mu} int32 are not whole beats of C and D ({cd} bytes)")
    cd_beats = mu * 4 // cd  # C's, and D's without the requant, a tile
    rows = [ceil_to(n, mu) for n in d[1:]]  # each layer's outputs, in whole tiles
    for k in range(3):
        if d[k] % ku or (k < 2 and rows[k] % cd):
            vf.fail(f"layer {k + 1} ({d[k]} to {d[k + 1]}) is not whole beats of Ku = {ku} "
                    f"columns and D beats of {cd} bytes")
    ar = vf.Arena()
    for k in range(3):
        ar.take(f"W{k + 1}", rows[k] * d[k], align=beat_a)
    ar.take("x", d[0])
    for k in range(3):
        ar.take(f"b{k + 1}", rows[k] * 4)
    ar.take("jobs", 3 * vf.job_csr_num(cluster) * 4)
    in_bytes = ar.close()
    ar.take("a1", rows[0])
    ar.take("a2", rows[1])
    ar.take("out", rows[2] * 4)
    ar.close(align=beat_a)
    o, acts = ar.off, ["x", "a1", "a2", "out"]
    jobs = []
    for k in range(3):
        beats, tiles = d[k] // ku, rows[k] // mu
        shift = mlp.SHIFT if k < 2 else 0
        d_beats = rows[k] // cd if shift else tiles * cd_beats
        jobs.append(dict(
            shape=0, beats=beats, tiles=tiles, shift=shift,
            a=vf.mover(o[f"W{k + 1}"], [beats * tiles], [beat_a]),
            b=vf.mover(o[acts[k]], [beats, tiles], [ku, 0]),
            c=vf.mover(o[f"b{k + 1}"], [tiles * cd_beats], [cd]),
            d=vf.mover(o[acts[k + 1]], [d_beats], [cd])))
    return ar, jobs, in_bytes


def main():
    cfg = None
    if "--cfg" in sys.argv:
        i = sys.argv.index("--cfg")
        cfg = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    if not cfg or not os.path.isfile(cfg):
        sys.exit(f"mlp_int_versacore: --cfg {cfg}: give the cluster file (build with "
                 "CFG_OVERRIDE=cfg/snax_versacore_mlp_cluster.hjson)")
    args = sfd.parse("mlp_int_versacore", ["D0", "D1", "D2", "D3"])
    if args.type != "i8":
        sys.exit(f"mlp_int_versacore: TYPE={args.type}: the MLP is int8 in and int32 sums, "
                 "give TYPE=i8")
    cluster = vf.Cluster(cfg)
    rng, seed = sfd.generator(args.seed)
    d = [args.D0, args.D1, args.D2, args.D3]
    x, w, b, _ = mlp.draw(args, rng, d)
    out, _ = mlp.forward(x, w, b)
    mu, ku, _ = cluster.shapes[0]
    ar, jobs, in_bytes = plan(cluster, d)
    images = {"x": x, "b1": b[0], "b2": b[1], "b3": b[2]}
    images.update({f"W{k + 1}": tile_a(w[k], mu, ku) for k in range(3)})

    text, values = vf.csr_program(cluster, jobs)
    images["jobs"] = values

    mem = np.zeros(ar.size, dtype=np.uint8)
    for name, arr in images.items():
        raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        mem[ar.off[name]:ar.off[name] + raw.size] = raw
    sf_in = mem[:in_bytes].view(np.int8).copy()
    cycles = [vf.run(mem, cluster, j) for j in jobs]
    got = mem[ar.off["out"]:ar.off["out"] + d[3] * 4].view(np.int32)
    if not np.array_equal(got, out):
        sys.exit("mlp_int_versacore: the jobs through the model of the movers, the array and "
                 "the rescales are not mlp_int's logits")

    sfd.write("mlp_int_versacore", args, seed, inputs={"sf_in": sf_in}, outputs={"out": out})
    defs = {"SF_ARENA": ar.size, "SF_ARENA_ALIGN": mu * ku, "SF_JOBS": len(jobs),
            "SF_IDEAL_CYCLES": sum(cycles)}
    defs.update({f"SF_OFF_{k.upper()}": v for k, v in ar.off.items()})
    for k, v in defs.items():
        print(f"#define {k} {v}")
    print(f'#define SF_CLUSTER "{cluster.name}"')
    print()
    print(text)


if __name__ == "__main__":
    main()
