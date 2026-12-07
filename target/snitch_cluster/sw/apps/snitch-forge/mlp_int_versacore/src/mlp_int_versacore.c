// Copyright 2026 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

// mlp_int on a VersaCore cluster (cfg/snax_versacore_mlp_cluster.hjson):
// forge's int8 MLP at batch 1, the same arrays as mlp_int, three dense layers,
// each one job D = A B^T + C on the array (data.h's datagen.py has the
// layouts and checks the jobs against a model of the hardware):
//
// - the DMA moves the weights, x and the biases to L1 in one transfer, as
//   data.h lays them out;
// - A the layer's weights, pre-tiled, the beats one after another; B the
//   activation as it lies in L1, read again for every tile; C the bias;
// - layers 1 and 2 write D through its two rescales, which together are
//   a = min(max(z >> 10, 0), 127) as int8 (snax-versacore-forge.h), and that
//   is the next layer's B as it lies in L1;
// - layer 3 writes D as it is (the rescales off), the int32 logits.
//
// The VersaCore core is the one worker. Each job's CSRs are written while the
// job before still runs: a start waits for its unit to be free, and the
// streamer and VersaCore take a job's CSRs as it starts. data.h has the
// writes with their values as constants, a job's less what the job before
// left as it needs. SF_OVERLAP=0 waits for each job before configuring the
// next, and prints each job's VersaCore and streamer performance counters.
//
// Every CSR write is in the run section, as the other snitch-forge programs'
// are. SF_PRECONFIG=1 moves the first job's to the DMA section, where the
// worker only waits for the inputs: the run section then opens on the start.

#include "snitch_forge.h"

#include "snax-versacore-forge.h"

#ifndef SF_OVERLAP
#define SF_OVERLAP 1
#endif

#ifndef SF_PRECONFIG
#define SF_PRECONFIG 0
#endif

// One job: its CSRs, its start and, after the last job or with SF_OVERLAP=0,
// its end and its counters
#define SF_RUN_JOB(i, arena)                                      \
    {                                                             \
        if ((i) || !SF_PRECONFIG) SF_JOB_CSRS(i, arena);          \
        vc_start();                                               \
        if (!SF_OVERLAP || (i) == SF_JOBS - 1) {                  \
            vc_wait();                                            \
            busy[i] = csrr_ss(VC_PERF_COUNTER);                   \
            sbusy[i] = csrr_ss(STREAMER_PERFORMANCE_COUNTER_CSR); \
        }                                                         \
    }

int main() {
    sf_t sf = sf_init();
    // A's channels each read one bank, so the arena starts on A's beat
    uintptr_t arena = (uintptr_t)sf_l1(&sf, SF_ARENA + SF_ARENA_ALIGN);
    arena = (arena + SF_ARENA_ALIGN - 1) & ~(uintptr_t)(SF_ARENA_ALIGN - 1);

    // the buffers below the cores' stacks, at the top of L1
    uint32_t stacks = snrt_cluster_core_num() * 2 * (1 << SNRT_LOG2_STACK_SIZE);
    if (sf.next + stacks > snrt_l1_end_addr()) {
        if (sf.core == 0)
            printf(
                "mlp_int_versacore: the buffers end at 0x%x, past L1's 0x%x "
                "less the stacks\n",
                (uint32_t)sf.next, snrt_l1_end_addr() - stacks);
        return 1;
    }

    sf_section(&sf, SF_DMA_IN);
    // the weights, x and the biases, as they lie in L1
    if (snrt_is_dm_core())
        snrt_dma_start_1d((void *)arena, sf_in, sizeof(sf_in));
#if SF_PRECONFIG
    if (sf_is_worker(&sf)) {
        vc_init();
        SF_INIT_CSRS(arena);
        SF_JOB_CSRS(0, arena);
    }
#endif
    if (snrt_is_dm_core()) snrt_dma_wait_all();

    sf_section(&sf, SF_RUN);
    uint32_t busy[SF_JOBS], sbusy[SF_JOBS];
    if (sf_is_worker(&sf)) {
        uint32_t t0 = sf_tic();
#if !SF_PRECONFIG
        vc_init();
        SF_INIT_CSRS(arena);
#endif
        SF_FOR_JOBS(SF_RUN_JOB, arena)
        sf_toc(&sf, t0);
    }

    sf_section(&sf, SF_DMA_OUT);
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(out, (void *)(arena + SF_OFF_OUT), sizeof(out));
        snrt_dma_wait_all();
    }

    sf_section(&sf, SF_CHECK);
    if (sf.core != 0) return 0;
    int errors = sf_check(out, out_golden, SF_D3);
    if (!SF_OVERLAP)
        for (uint32_t i = 0; i < SF_JOBS; i++)
            SF_PRINTF("snitch-forge job %u versacore: %u streamer: %u\n", i,
                      busy[i], sbusy[i]);
    SF_PRINTF("snitch-forge ideal cycles: %u\n", SF_IDEAL_CYCLES);
    sf_report(&sf, "mlp_int_versacore", errors);
    return errors;
}
