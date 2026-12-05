// Copyright 2026 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

// What the snitch-forge programs on a VersaCore cluster share
// (cfg/snax_versacore_{mlp,kws}_cluster.hjson): VersaCore's own CSRs, the
// requant on D, the start and the wait. The movers' CSRs are the cluster's,
// from streamer_csr_addr_map.h, which rtl-gen writes beside this file; a
// program writes them itself, each by its name, so every write is one csrw.
//
// The requant: D's writer has two rescales in a row,
//
//   HasRescaleDown, int32 to int16
//       t = clamp(((z - zi) + 2^(s-1) >> s) + zo)
//   HasRescaleDownEfficient, int16 to int8
//       a = clamp(((t - zi) * 2 + 1 >> 1) + zo)
//
// and with the first's zi = 2^(s-1) and zo = -2^15, the second's zi = -2^15
// and zo = 0, they give a = min(max(z >> s, 0), 127): the first's lower clamp
// is the relu, the second's upper clamp the 127. A layer's shift is one CSR
// (and the first's zi); with both off, D is the int32 sums.

#pragma once

#include "snrt.h"

#include "streamer_csr_addr_map.h"

// VersaCore's CSRs follow its streamer's
#define VC_CSR_BASE (STREAMER_PERFORMANCE_COUNTER_CSR + 1)
#define VC_TAKE_IN_NEW_C (VC_CSR_BASE + 0)  // 1: a tile's sums start from C
#define VC_ACCUM_BOUND (VC_CSR_BASE + 1)    // A and B beats a tile
#define VC_OUTPUT_BOUND (VC_CSR_BASE + 2)   // tiles
#define VC_SUBTRACTIONS (VC_CSR_BASE + 3)
#define VC_ARRAY_SHAPE (VC_CSR_BASE + 4)
#define VC_DATA_TYPE (VC_CSR_BASE + 5)
#define VC_START (VC_CSR_BASE + 6)
#define VC_BUSY (VC_CSR_BASE + 7)
#define VC_PERF_COUNTER (VC_CSR_BASE + 8)

// D's extensions: their enables (bit 0 the first), then 4 CSRs each
#define VC_RQ_ENABLE (READER_WRITER_EXTENSION_1_CSR_BASE + 0)
#define VC_RQ1_INPUT_ZP (READER_WRITER_EXTENSION_1_CSR_BASE + 1)
#define VC_RQ1_MULTIPLIER (READER_WRITER_EXTENSION_1_CSR_BASE + 2)
#define VC_RQ1_OUTPUT_ZP (READER_WRITER_EXTENSION_1_CSR_BASE + 3)
#define VC_RQ1_SHIFT (READER_WRITER_EXTENSION_1_CSR_BASE + 4)
#define VC_RQ2_INPUT_ZP (READER_WRITER_EXTENSION_1_CSR_BASE + 5)
#define VC_RQ2_MULTIPLIER (READER_WRITER_EXTENSION_1_CSR_BASE + 6)
#define VC_RQ2_OUTPUT_ZP (READER_WRITER_EXTENSION_1_CSR_BASE + 7)
#define VC_RQ2_SHIFT (READER_WRITER_EXTENSION_1_CSR_BASE + 8)

// A job's CSRs are the movers' (each one's base, spatial strides, temporal
// loops and channel mask) and the ones below; a program's data.h lists the
// writes by name (versacore_forge.py's csr_program), so each is one csrw.

// The CSRs no job changes: a tile's sums start from C, and the requant's
// constants. A job's requant is then three CSRs: VC_RQ1_INPUT_ZP at
// 2^(shift - 1), VC_RQ1_SHIFT, and VC_RQ_ENABLE at 3, or at 0 for D as the
// int32 sums.
static inline void vc_init(void) {
    csrw_ss(VC_TAKE_IN_NEW_C, 1);
    csrw_ss(VC_RQ1_MULTIPLIER, 1);
    csrw_ss(VC_RQ1_OUTPUT_ZP, (uint32_t)-32768);
    csrw_ss(VC_RQ2_INPUT_ZP, (uint32_t)-32768);
    csrw_ss(VC_RQ2_MULTIPLIER, 2);
    csrw_ss(VC_RQ2_OUTPUT_ZP, 0);
    csrw_ss(VC_RQ2_SHIFT, 1);
}

// Start the job the CSRs hold. Each write waits for its unit to be free, so a
// job's CSRs can be written while the job before runs: the streamer and
// VersaCore take a job's CSRs as it starts.
static inline void vc_start(void) {
    csrw_ss(STREAMER_START_CSR, 1);
    csrw_ss(VC_START, 1);
}

// Wait for the job that was started last
static inline void vc_wait(void) {
    // NB: writes that start nothing, so both units are busy by the reads
    csrw_ss(STREAMER_START_CSR, 0);
    csrw_ss(STREAMER_START_CSR, 0);
    csrw_ss(VC_START, 0);
    while (csrr_ss(VC_BUSY)) {
    }
    while (csrr_ss(STREAMER_BUSY_CSR)) {
    }
}
