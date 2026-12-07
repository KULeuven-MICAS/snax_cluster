# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

"""What the *_versacore programs' datagen.py share: the cluster's VersaCore as its cluster file
gives it, and a model of one job on an image of L1.

A datagen lays its arrays out in an arena, lists its jobs as the CSR values the program writes
(each mover's base, loop bounds, strides and channels in use) and runs them through ``run``:
the movers' addresses, the array's sums, D's serializer and the requant, as the hardware does
them. Its logits must be the reference's before data.h is printed, so a layout or a loop that
is off stops the build.

The array computes, per tile of Mu x Nu outputs, ``D = C + sum over the tile's beats of A B^T``:
a beat of A holds Mu rows of Ku int8 (row m at byte m Ku), a beat of B Nu rows of Ku int8, and
C and D hold the tile's int32 as (m, n), row-major. D goes out in beats of the serial width.

The requant on D is two rescales in a row (snax-versacore-forge.h), modelled here bit for bit at
the widths of their Chisel sources; ``requant`` also checks them against the reference's
``min(max(z >> s, 0), 127)`` on the job's own sums.
"""

import sys

import hjson
import numpy as np

WORD = 8  # bytes of an L1 word, a bank's width


def fail(message):
    sys.exit(f"versacore_forge: {message}")


class Cluster:
    """The VersaCore of a cluster file: its shapes [Mu, Ku, Nu], the serial width of C and D
    (bits), the banks, and per mover (A, B, C, D) its channels and the bank granularity of its
    channels (channel i reaches the banks i modulo it)."""

    def __init__(self, path):
        with open(path) as f:
            cfg = hjson.load(f)

        def deref(node):
            if isinstance(node, dict) and "$ref" in node:
                return cfg[node["$ref"].split("/")[-1]]
            return node

        cores = [deref(c) for c in cfg["cluster"]["hives"][0]["cores"]]
        accs = [a for c in cores for a in c.get("snax_acc_cfg", [])
                if a.get("snax_acc_name") == "snax_versacore"]
        if len(accs) != 1:
            fail(f"{path}: {len(accs)} snax_versacore entries, need one")
        acc = accs[0]
        st = deref(acc["snax_streamer_cfg"])
        if acc["snax_versacore_temporal_unrolling"] != ["output_stationary"]:
            fail("the programs take an output-stationary VersaCore")
        if acc["snax_versacore_input_a_element_width"] != [8] or \
                acc["snax_versacore_input_b_element_width"] != [8] or \
                acc["snax_versacore_output_d_element_width"] != [32]:
            fail("the programs take int8 A and B and int32 C and D")
        self.name = cfg["cluster"]["name"]
        self.shapes = [tuple(s) for s in acc["snax_versacore_spatial_unrolling"][0]]
        self.cd_bits = acc["snax_versacore_serial_c_d_width"]
        self.banks = cfg["cluster"]["tcdm"]["banks"]
        self.l1_bytes = cfg["cluster"]["tcdm"]["size"] * 1024
        rd, rw = st["data_reader_params"], st["data_reader_writer_params"]
        self.channels = {"a": rd["num_channel"][0], "b": rd["num_channel"][1],
                         "c": rw["num_channel"][0], "d": rw["num_channel"][1]}
        extensions = rd.get("datapath_extensions", [])
        self.b_transpose = extensions[1].get("HasTransposer") if len(extensions) > 1 else None
        self.spatial = {"a": rd["spatial_bounds"][0], "b": rd["spatial_bounds"][1],
                        "c": rw["spatial_bounds"][0], "d": rw["spatial_bounds"][1]}
        self.loops = {"a": rd["temporal_dim"][0], "b": rd["temporal_dim"][1],
                      "c": rw["temporal_dim"][0], "d": rw["temporal_dim"][1]}
        cc_rd = rd.get("configurable_channel", [0, 0])
        cc_rw = rw.get("configurable_channel", [0, 0])
        self.masked = {"a": bool(cc_rd[0]), "b": bool(cc_rd[1]),
                       "c": bool(cc_rw[0]), "d": bool(cc_rw[1])}
        sparse = acc.get("sparse_interconnect_config", [[acc["snax_tcdm_ports"], 1]])
        gran = [g for _, g in sparse]
        self.granularity = {"a": gran[0], "b": gran[1], "c": gran[2], "d": gran[2]}
        if self.channels["c"] * 64 != self.cd_bits or self.channels["d"] * 64 != self.cd_bits:
            fail("C's and D's channels are not the serial width")


class Arena:
    """L1's blocks by name, each at a multiple of its alignment."""

    def __init__(self):
        self.off, self.size = {}, 0

    def take(self, name, nbytes, align=64, phase=None):
        """The next ``nbytes``, on a multiple of ``align``; with ``phase`` = (modulus,
        remainder), at the next such offset whose remainder by the modulus is that."""
        self.size = -(-self.size // align) * align
        if phase:
            mod, rem = phase
            if mod % align or rem % align:
                fail(f"block {name}: its phase {phase} is not on its alignment {align}")
            self.size += (rem - self.size) % mod
        self.off[name] = self.size
        self.size += nbytes
        return self.off[name]

    def close(self, align=64):
        self.size = -(-self.size // align) * align
        return self.size


def bank_conflicts(cluster, job, movers="ab"):
    """How many of a job's reads share their bank with another read of the same beat, per
    beat, taking the movers' beats as lined up (A's and B's are: one each a cycle): a measure
    of how much the readers wait for each other. The arena starts on bank 0."""
    banks = []
    for which in movers:
        at = channel_addresses(cluster, which, job[which])
        on = enabled(cluster, which, job[which])
        banks.append((at[:, on] // WORD) % cluster.banks)
    n = min(len(b) for b in banks)
    both = np.concatenate([b[:n] for b in banks], axis=1)
    counts = np.zeros((n, cluster.banks), dtype=np.int64)
    np.add.at(counts, (np.arange(n)[:, None], both), 1)
    return float(np.maximum(counts - 1, 0).sum()) / n


def mover(base, bounds, strides, spatial=(WORD,), enable=None):
    """A mover's CSRs for a job: its base (arena offset), its temporal loops (loop 0 innermost),
    its spatial strides, and the channels in use as a mask (None: all; a reader's channel that
    is off gives zeros, a writer's writes nothing)."""
    if len(bounds) != len(strides):
        fail("a mover's bounds and strides differ in number")
    return {"base": int(base), "tb": [int(b) for b in bounds], "ts": [int(s) for s in strides],
            "ss": [int(s) for s in spatial], "en": enable}


def padded(m, loops):
    """A mover's loops up to the hardware's number: the unused ones bound 1, stride 0."""
    if len(m["tb"]) > loops:
        fail(f"a mover uses {len(m['tb'])} loops, the cluster gives it {loops}")
    n = loops - len(m["tb"])
    return m["tb"] + [1] * n, m["ts"] + [0] * n


def walk(m):
    """A mover's beat addresses in order, loop 0 innermost."""
    tb, ts = m["tb"], m["ts"]
    idx = np.indices(tb[::-1]).reshape(len(tb), -1)[::-1]  # loop 0 fastest
    return m["base"] + (np.array(ts, dtype=np.int64)[:, None] * idx).sum(axis=0)


def channel_offsets(bounds, strides):
    """A beat's channels' offsets from its address: channel c's index in spatial dimension j
    is (c / product of the bounds before j) modulo bound j, dimension 0 the fastest."""
    off = np.zeros(int(np.prod(bounds)), dtype=np.int64)
    c, div = np.arange(off.size), 1
    for bound, stride in zip(bounds, strides):
        off += ((c // div) % bound) * stride
        div *= bound
    return off


def channel_addresses(cluster, which, m):
    """Every beat's channels' word addresses: (beats, channels), bytes from the arena."""
    off = channel_offsets(cluster.spatial[which], m["ss"])
    if off.size != cluster.channels[which]:
        fail(f"mover {which.upper()}: its spatial bounds are not its channels")
    at = walk(m)[:, None] + off[None, :]
    if (at % WORD).any():
        fail(f"mover {which.upper()}: an address is not on a word")
    return at


def enabled(cluster, which, m):
    """The mover's channels in use, as booleans."""
    n = cluster.channels[which]
    if m["en"] is not None and not cluster.masked[which]:
        fail(f"mover {which.upper()} has no channel enable in this cluster "
             "(configurable_channel)")
    mask = (1 << n) - 1 if m["en"] is None else m["en"]
    return np.array([(mask >> c) & 1 for c in range(n)], dtype=bool)


def check_banks(cluster, which, at, on):
    """The sparse interconnect lets a mover's channel i reach the banks i modulo its
    granularity only. The arena starts on bank 0 (the program aligns it to the banks)."""
    g = cluster.granularity[which]
    if g == 1:
        return
    c = np.arange(at.shape[1])
    bad = ((at // WORD) % g != (c % g)[None, :]) & on[None, :]
    if bad.any():
        beat, ch = np.argwhere(bad)[0]
        fail(f"mover {which.upper()}: channel {ch} at arena offset {at[beat, ch]} is not on a "
             f"bank it reaches (the banks {ch % g} modulo {g}), which the cluster's sparse "
             "interconnect refuses")


def wrap(v, bits):
    """v as a two's complement integer of ``bits`` bits (int64 in and out)."""
    v = np.asarray(v, dtype=np.int64) & ((1 << bits) - 1)
    return np.where(v >= (1 << (bits - 1)), v - (1 << bits), v)


def rescale_down(x, input_zp, multiplier, output_zp, shift, w_in, w_out):
    """RescaleDownPE (RescaleDown.scala) on an array: w_in-bit in, w_out-bit out."""
    if not (0 < shift <= 31 and 0 < multiplier < (1 << 16)):
        fail("the model of HasRescaleDown takes a shift of 1 to 31 and a multiplier under 2^16")
    zc = wrap(np.asarray(x, dtype=np.int64) - input_zp, w_in)
    v = wrap((zc * multiplier + (1 << (shift - 1))) >> shift, w_in)
    v = wrap(v + output_zp, w_in)
    return np.clip(v, -(1 << (w_out - 1)), (1 << (w_out - 1)) - 1)


def rescale_down_efficient(x, input_zp, multiplier, output_zp, shift, w_in, w_out):
    """RescaleDownEfficientPE and its CSR decoding (RescaleDownEfficient.scala) on an array:
    the pre-shifted input is 16 bits, the product 32."""
    used = int(multiplier).bit_length()
    pre_in = max(0, 9 + shift - used - 16)
    pre_mul = max(0, used - 16)
    post = shift - pre_in - pre_mul
    if not 0 < post <= 31 - pre_in - pre_mul:
        fail("the model of HasRescaleDownEfficient takes no double rounding")
    zc = wrap(np.asarray(x, dtype=np.int64) - input_zp, w_in)
    pre = wrap(zc >> pre_in, 16)
    v = wrap(pre * (multiplier >> pre_mul) + (1 << (post - 1)), 32) >> post
    v = wrap(v + wrap(output_zp, 8), 32)
    return np.clip(v, -(1 << (w_out - 1)), (1 << (w_out - 1)) - 1)


def requant(z, shift):
    """D's two rescales as snax-versacore-forge.h sets them, on the int32 sums z; int8. They
    must be the reference's min(max(z >> shift, 0), 127) on these sums."""
    t = rescale_down(z, 1 << (shift - 1), 1, -32768, shift, 32, 16)
    a = rescale_down_efficient(t, -32768, 2, 0, 1, 16, 8)
    ref = np.clip(np.asarray(z, dtype=np.int64) >> shift, 0, 127)
    if not np.array_equal(a, ref):
        fail(f"the two rescales differ from min(max(z >> {shift}, 0), 127) on "
             f"{int(np.sum(a != ref))} of {ref.size} sums")
    return a.astype(np.int8)


def run(mem, cluster, job):
    """One job on the L1 image ``mem`` (uint8), as the streamer, VersaCore and D's extensions
    do it. ``job``: shape (index), a, b, c, d (movers), beats (A and B beats a tile), tiles,
    shift (0: D is the int32 sums). Returns the cycles the array itself needs."""
    mu, ku, nu = cluster.shapes[job["shape"]]
    beats, tiles, shift = job["beats"], job["tiles"], job["shift"]
    cd_bytes = cluster.cd_bits // 8
    tile_bytes = mu * nu * 4
    if tile_bytes % cd_bytes:
        fail(f"shape {(mu, ku, nu)}: a tile's {mu * nu} int32 are not whole beats of "
             f"{cluster.cd_bits} bits")
    cd_beats = tile_bytes // cd_bytes

    def read(which, nbytes):
        """Every beat of a reader, its channels side by side: (beats, nbytes) uint8."""
        at = channel_addresses(cluster, which, job[which])
        on = enabled(cluster, which, job[which])
        check_banks(cluster, which, at, on)
        if nbytes > at.shape[1] * WORD:
            fail(f"mover {which.upper()}: a beat of {nbytes} bytes is wider than its "
                 f"{at.shape[1]} channels")
        live = at[:, on]
        if live.size and (live.min() < 0 or live.max() + WORD > mem.size):
            fail(f"reader {which.upper()} leaves the arena")
        byte_at = np.where(on[None, :, None], at[:, :, None] + np.arange(WORD), 0)
        data = np.where(on[None, :, None], mem[byte_at], 0).astype(np.uint8)
        return data.reshape(at.shape[0], -1)[:, :nbytes]

    a8, b8, c8 = read("a", mu * ku), read("b", nu * ku), read("c", cd_bytes)
    # In single-transfer mode TransposerUnit transposes the low matrix bytes,
    # then zero-extends the result to the width of the port.
    if job.get("transpose_b"):
        cfg = cluster.b_transpose
        if not cfg or cfg["elementWidth"] != [8] or len(cfg["row"]) != 1 or len(cfg["col"]) != 1:
            fail("B transpose requires a single int8 matrix")
        rows, cols = cfg["row"][0], cfg["col"][0]
        size = rows * cols
        if size > b8.shape[1]:
            fail("B transpose needs more than one beat")
        transposed = b8[:, :size].reshape(-1, rows, cols).transpose(0, 2, 1)
        b8 = np.zeros_like(b8)
        b8[:, :size] = transposed.reshape(-1, size)
    if len(a8) != beats * tiles or len(b8) != beats * tiles:
        fail(f"A's {len(a8)} or B's {len(b8)} beats are not {beats} x {tiles}")
    if len(c8) != cd_beats * tiles:
        fail(f"C's {len(c8)} beats are not {cd_beats} x {tiles}")

    a = a8.view(np.int8).astype(np.int64).reshape(tiles, beats, mu, ku)
    b = b8.view(np.int8).astype(np.int64).reshape(tiles, beats, nu, ku)
    c = np.ascontiguousarray(c8).reshape(tiles, tile_bytes).view(np.int32).astype(np.int64)
    z = c.reshape(tiles, mu, nu) + np.einsum("tjmk,tjnk->tmn", a, b)
    z = wrap(z, 32).reshape(-1)  # the D stream: tile by tile, (m, n) row-major

    out = requant(z, shift).view(np.uint8) if shift else z.astype(np.int32).view(np.uint8)
    if out.size % cd_bytes:
        fail(f"D's {out.size} bytes are not whole beats of {cd_bytes}: the extensions would "
             "wait for the rest")
    at = channel_addresses(cluster, "d", job["d"])
    on = enabled(cluster, "d", job["d"])
    check_banks(cluster, "d", at, on)
    if len(at) != out.size // cd_bytes:
        fail(f"D's {len(at)} beats are not the {out.size // cd_bytes} the job writes")
    live = at[:, on]
    if live.size and (live.min() < 0 or live.max() + WORD > mem.size):
        fail("D leaves the arena")
    out = out.reshape(len(at), -1, WORD)
    for beat in range(len(at)):  # in order: a later beat may write over an earlier one
        for ch in np.flatnonzero(on):
            mem[at[beat, ch]:at[beat, ch] + WORD] = out[beat, ch]
    return beats * tiles


TAGS = {"a": "READER_0", "b": "READER_1", "c": "READER_WRITER_0", "d": "READER_WRITER_1"}


def job_csrs(cluster, job):
    """A job's CSRs in the order they are written: (name, value, arena-relative). The names
    are streamer_csr_addr_map.h's and snax-versacore-forge.h's. A value of None is one the
    job does not use: the base and the strides of a mover none of whose channels is on (its
    addresses are never asked for; its bounds still count its beats), and the first rescale's
    zero point and shift where D is not requantized."""
    out = []
    for which in "abcd":
        m, tag = job[which], TAGS[which]
        tb, ts = padded(m, cluster.loops[which])
        if len(m["ss"]) != len(cluster.spatial[which]):
            fail(f"mover {which.upper()}: {len(m['ss'])} spatial strides, the cluster has "
                 f"{len(cluster.spatial[which])}")
        if m["en"] is not None and not cluster.masked[which]:
            fail(f"mover {which.upper()} has no channel enable in this cluster")
        used = m["en"] != 0
        out.append((f"BASE_PTR_{tag}_LOW", m["base"] if used else None, True))
        out += [(f"S_STRIDE_{tag}_{i}", v if used else None, False)
                for i, v in enumerate(m["ss"])]
        out += [(f"T_BOUND_{tag}_{i}", v, False) for i, v in enumerate(tb)]
        out += [(f"T_STRIDE_{tag}_{i}", v if used else None, False) for i, v in enumerate(ts)]
        if cluster.masked[which]:
            if cluster.channels[which] > 32:
                fail("a channel mask of over 32 channels is not written")
            full = (1 << cluster.channels[which]) - 1
            out.append((f"ENABLED_CHANNEL_{tag}", full if m["en"] is None else m["en"], False))
    if cluster.b_transpose:
        out.append(("READER_EXTENSION_1_CSR_BASE", int(job.get("transpose_b", False)), False))
    shift = job["shift"]
    out += [("VC_RQ1_INPUT_ZP", (1 << (shift - 1)) if shift else None, False),
            ("VC_RQ1_SHIFT", shift or None, False),
            ("VC_RQ_ENABLE", 3 if shift else 0, False),
            ("VC_ACCUM_BOUND", job["beats"], False),
            ("VC_OUTPUT_BOUND", job["tiles"], False),
            ("VC_ARRAY_SHAPE", job["shape"], False)]
    return out


def csr_program(cluster, jobs):
    """The jobs' CSR writes as C.

    Defines SF_INIT_CSRS(arena), the writes of the CSRs that every job using them holds at
    one value; SF_JOB_CSRS(i, arena), job i's writes of the others (i a literal), less those
    it does not use and those already at its value; and SF_FOR_JOBS(F, arena), F(i, arena)
    for every job in turn. A program writes SF_INIT_CSRS and then configures the jobs in
    their order, each once. Every write names its CSR and takes its value as a constant (a
    base as the arena's address plus one), so it is two or three instructions and no load,
    and being laid out job after job, with no loop, none of it is computed ahead of its job."""
    rows = [job_csrs(cluster, j) for j in jobs]
    names = [n for n, _, _ in rows[0]]
    for r in rows:
        if [n for n, _, _ in r] != names:
            fail("the jobs do not write the same CSRs")

    def block(name, writes):
        lines = [f"#define {name}(arena) \\", "    do { \\"]
        lines += [f"        csrw_ss({n}, {f'(arena) + {v}u' if rel else f'{v}u'}); \\"
                  for n, v, rel in writes]
        return lines + ["    } while (0)", ""]

    # a CSR's values over the jobs that use it: one value is written once, before any job
    used = [{r[i][1] for r in rows} - {None} for i in range(len(names))]
    text = block("SF_INIT_CSRS", [c for i, c in enumerate(rows[0]) if len(used[i]) == 1
                                  for c in [(c[0], min(used[i]), c[2])]])
    now = [None] * len(names)  # what the jobs so far have left in each of the others
    for j, r in enumerate(rows):
        writes = [c for i, c in enumerate(r)
                  if len(used[i]) > 1 and c[1] is not None and c[1] != now[i]]
        for i, c in enumerate(r):
            if c[1] is not None:
                now[i] = c[1]
        text += block(f"SF_JOB_CSRS_{j}", writes)
    each = " ".join(f"F({j}, arena)" for j in range(len(rows)))
    text += ["#define SF_JOB_CSRS(i, arena) SF_JOB_CSRS_##i(arena)",
             f"#define SF_FOR_JOBS(F, arena) {each}"]
    return "\n".join(text)
