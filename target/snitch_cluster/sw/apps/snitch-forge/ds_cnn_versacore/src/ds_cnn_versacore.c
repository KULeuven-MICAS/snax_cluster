// Copyright 2026 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

// ds_cnn on a VersaCore cluster (cfg/snax_versacore_kws_cluster.hjson):
// keyword spotting's DS-CNN, the same values as ds_cnn, as jobs
// D = A B^T + C on the array (data.h's datagen.py has the layouts and the jobs,
// and checks them against a model of the hardware):
//
// - the conv (10 x 4, stride 2) on an input stored packed, each word a 2 x 4
//   piece of the window;
// - per pair a depthwise, a 3 x 3 conv of a plane's 8 channels with
//   two packed weight words per tap, then a pointwise over d's C8 planes;
// - the pool, a tile the 8 planes and its beats the pixels against an
//   identity block, and the classifier, whose sums are the logits;
// - every layer but the classifier through D's two rescales at its shift,
//   which together are min(max(z >> s, 0), 127) (snax-versacore-forge.h).
//
// Activations are planes of 8 channels a word, stored column by column; a
// layer's tiles are 16 pixels down a column, two a column.
//
// The DMA moves the inputs to L1 in one transfer, as data.h lays them out.
// The padded buffer's borders are the depthwise's padding. Where they are
// zero and the worker drives the DMA itself, a job with every reader channel
// off clears the buffer: A, B and C are then zeros without a request to L1,
// and D writes the zero sums. The worker starts it from constants before the
// DMA, so the two run side by side; the core could not configure it later,
// as a DMA burst holds up its instructions and its L1 accesses. With another
// core for the DMA, or a cluster whose channels cannot all be switched off,
// the buffer comes from the zero memory, and where the borders are data pa
// and pb come from their images.
//
// The VersaCore core is the one worker. Each job's CSRs are written while the
// job before still runs: a start waits for its unit to be free, and the
// streamer and VersaCore take a job's CSRs as it starts. data.h has the
// writes with their values as constants, a job's less what the job before
// left as it needs. SF_OVERLAP=0 waits for each job before configuring the
// next, and prints each job's VersaCore and streamer performance counters.
//
// The network's CSR writes are all in the run section, as the other
// snitch-forge programs' are; the DMA section has the clear job's and the
// CSRs no job changes.

#include "snitch_forge.h"

#include "snax-versacore-forge.h"

#ifndef SF_OVERLAP
#define SF_OVERLAP 1
#endif

// One job of the network: its CSRs, its start and, after the last job or
// with SF_OVERLAP=0, its end and its counters
#define SF_RUN_JOB(i, arena)                                      \
    if ((i) >= SF_CLEAR_JOBS) {                                   \
        SF_JOB_CSRS(i, arena);                                    \
        vc_start();                                               \
        if (!SF_OVERLAP || (i) == SF_JOBS - 1) {                  \
            vc_wait();                                            \
            busy[i] = csrr_ss(VC_PERF_COUNTER);                   \
            sbusy[i] = csrr_ss(STREAMER_PERFORMANCE_COUNTER_CSR); \
        }                                                         \
    }

int main() {
    sf_t sf = sf_init();
    // The address layout assigns the movers' bank phases relative to bank 0.
    uintptr_t arena = (uintptr_t)sf_l1(&sf, SF_ARENA + SF_ARENA_ALIGN);
    arena = (arena + SF_ARENA_ALIGN - 1) & ~(uintptr_t)(SF_ARENA_ALIGN - 1);

    // the buffers below the cores' stacks, at the top of L1
    uint32_t stacks = snrt_cluster_core_num() * 2 * (1 << SNRT_LOG2_STACK_SIZE);
    if (sf.next + stacks > snrt_l1_end_addr()) {
        if (sf.core == 0)
            printf(
                "ds_cnn_versacore: the buffers end at 0x%x, past L1's 0x%x "
                "less the stacks\n",
                (uint32_t)sf.next, snrt_l1_end_addr() - stacks);
        return 1;
    }

    int worker = sf_is_worker(&sf);
    // the clear job is the worker's to start, before the DMA it drives
    int clears = SF_CLEAR_JOBS && worker && snrt_is_dm_core();

    sf_section(&sf, SF_DMA_IN);
    if (snrt_is_dm_core()) {
        if (clears) {
            vc_init();
            SF_INIT_CSRS(arena);
            SF_JOB_CSRS(0, arena);
            vc_start();
        }
        snrt_dma_start_1d((void *)arena, sf_in, sizeof(sf_in));
#if SF_ZERO_PADS
        if (!clears)
            snrt_dma_start_1d((void *)(arena + SF_OFF_PA),
                              (const void *)snrt_zero_memory_ptr(),
                              SF_PAD_BYTES);
#else
        snrt_dma_start_1d((void *)(arena + SF_OFF_PA), sf_pa, SF_PAD_BYTES);
        snrt_dma_start_1d((void *)(arena + SF_OFF_PB), sf_pb, SF_PAD_BYTES);
#endif
        snrt_dma_wait_all();
        if (clears) vc_wait();
    }

    sf_section(&sf, SF_RUN);
    uint32_t busy[SF_JOBS], sbusy[SF_JOBS];
    if (worker) {
        uint32_t t0 = sf_tic();
        // the clear job is done, or the DMA has cleared the buffer: then its
        // CSRs are still written, as the next job's writes build on them
        if (!clears) {
            vc_init();
            SF_INIT_CSRS(arena);
#if SF_CLEAR_JOBS
            SF_JOB_CSRS(0, arena);
#endif
        }
        SF_FOR_JOBS(SF_RUN_JOB, arena)
        sf_toc(&sf, t0);
    }

    sf_section(&sf, SF_DMA_OUT);
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(out, (void *)(arena + SF_OFF_LOGITS), sizeof(out));
        snrt_dma_wait_all();
    }

    sf_section(&sf, SF_CHECK);
    if (sf.core != 0) return 0;
    int errors = sf_check(out, out_golden, SF_N);
    if (!SF_OVERLAP)
        for (uint32_t i = SF_CLEAR_JOBS; i < SF_JOBS; i++)
            SF_PRINTF("snitch-forge job %u versacore: %u streamer: %u\n", i,
                      busy[i], sbusy[i]);
    SF_PRINTF("snitch-forge ideal cycles: %u\n", SF_IDEAL_CYCLES);
    sf_report(&sf, "ds_cnn_versacore", errors);
    return errors;
}
