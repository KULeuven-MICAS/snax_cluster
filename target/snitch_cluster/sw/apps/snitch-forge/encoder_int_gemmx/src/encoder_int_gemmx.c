// Copyright 2026 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

// encoder_int_gemmx on the KUL cluster's GeMMX: one int8 transformer encoder
// layer's int8 products (snax-forge's kernels/dl/encoder_int.py at the same
// seed) as ten GeMMX jobs D = A B^T + C on its 8 x 8 x 8 array (data.h's
// datagen.py has the layouts and checks the jobs against a model of the
// streamers):
//
// - Q, K and V^T (= W_v x^T, as the kernel computes it), each rescaled at
//   shift 10;
// - the scores of each of the 4 heads, A q's and B k's blocks of that head,
//   shift 8;
// - Wo on the attention's output o (the softmax and E V, whose E is int16,
//   are the host's), C = 256 x, shift 8: the first residual;
// - W1 at shift 10 with the clip at 0..127 (relu), then W2 with C = 1024 a,
//   shift 10: the second residual, y.
//
// Every matrix is stored in 8 x 8 blocks, so each job's output is the next
// one's operand as it is. Each D8 job's rescale is clip(z >> s) at its shift,
// multiplier 1, zero points 0, the clip -128..127 but W1's 0..127.
//
// The GeMMX core is the one worker. Each job's CSRs are written while the
// job before still runs: the CSR managers take a start without blocking and
// hold it until the unit is free, the next CSR write waits for that, and the
// streamer and GeMMX latch a job's CSRs when it starts. SF_OVERLAP=0 waits
// for each job before configuring the next, and prints each job's GeMMX and
// streamer performance counters. The program checks y, the scores and V^T.

#include "snitch_forge.h"

#include "snax-gemmx-lib.h"

#ifndef SF_OVERLAP
#define SF_OVERLAP 1
#endif

#ifdef ENABLED_CHANNEL_READER_WRITER_0_CSR_NUM
#define C_EN_WORDS ENABLED_CHANNEL_READER_WRITER_0_CSR_NUM
#else
#define C_EN_WORDS 1
#endif

_Static_assert(T_BOUND_NUM_READER_0 >= 3 && T_BOUND_NUM_READER_1 >= 3 &&
                   T_BOUND_NUM_WRITER_0 >= 3 &&
                   T_BOUND_NUM_READER_WRITER_0 >= 3 &&
                   T_BOUND_NUM_READER_WRITER_1 >= 3,
               "encoder_int_gemmx: the jobs need 3 temporal loops a streamer "
               "(the KUL cluster's)");

// The first `used` loops given, the rest bound 1 and stride 0
static void loops(int32_t *bound, uint32_t nb, int32_t *stride, uint32_t ns,
                  const int32_t *b, const int32_t *s, uint32_t used) {
    for (uint32_t i = 0; i < nb; i++) bound[i] = i < used ? b[i] : 1;
    for (uint32_t i = 0; i < ns; i++) stride[i] = i < used ? s[i] : 0;
}

// One job's CSRs, its bases offsets into the arena at `arena`; no start
static void configure(const sf_job_t *j, uintptr_t arena) {
    int32_t at = (int32_t)(arena - (uintptr_t)snrt_l1_next());

    int32_t a_ss[S_STRIDE_NUM_READER_0] = {8};
    int32_t a_tb[T_BOUND_NUM_READER_0], a_ts[T_STRIDE_NUM_READER_0];
    loops(a_tb, T_BOUND_NUM_READER_0, a_ts, T_STRIDE_NUM_READER_0, j->a_tb,
          j->a_ts, 6);
    int32_t b_ss[S_STRIDE_NUM_READER_1] = {8};
    int32_t b_tb[T_BOUND_NUM_READER_1], b_ts[T_STRIDE_NUM_READER_1];
    loops(b_tb, T_BOUND_NUM_READER_1, b_ts, T_STRIDE_NUM_READER_1, j->b_tb,
          j->b_ts, 3);
    int32_t d8_ss[S_STRIDE_NUM_WRITER_0] = {8};
    int32_t d8_tb[T_BOUND_NUM_WRITER_0], d8_ts[T_STRIDE_NUM_WRITER_0];
    loops(d8_tb, T_BOUND_NUM_WRITER_0, d8_ts, T_STRIDE_NUM_WRITER_0, j->d_tb,
          j->d_ts, 3);
    // C: a block's 64 int32 in 256 bytes, all 32 channels, no broadcast
    int32_t c_ss[S_STRIDE_NUM_READER_WRITER_0] = {8, 64};
    int32_t c_tb[T_BOUND_NUM_READER_WRITER_0],
        c_ts[T_STRIDE_NUM_READER_WRITER_0];
    loops(c_tb, T_BOUND_NUM_READER_WRITER_0, c_ts, T_STRIDE_NUM_READER_WRITER_0,
          j->c_tb, j->c_ts, 3);
    // D32 unused: the library zeroes its bounds when the rescale is on
    int32_t d32_ss[S_STRIDE_NUM_READER_WRITER_1] = {8, 64};
    int32_t d32_tb[T_BOUND_NUM_READER_WRITER_1],
        d32_ts[T_STRIDE_NUM_READER_WRITER_1];
    loops(d32_tb, T_BOUND_NUM_READER_WRITER_1, d32_ts,
          T_STRIDE_NUM_READER_WRITER_1, j->d_tb, j->d_ts, 3);

    int32_t c_en[C_EN_WORDS];
    for (uint32_t i = 0; i < C_EN_WORDS; i++) c_en[i] = -1;
    int32_t shift[SIMD_SHARED_BITPACKED_SHIFT_NUM];
    for (uint32_t i = 0; i < SIMD_SHARED_BITPACKED_SHIFT_NUM; i++)
        shift[i] = j->shift * 0x01010101;
    int32_t mult[SIMD_SHARED_MULTIPLIER_NUM];
    for (uint32_t i = 0; i < SIMD_SHARED_MULTIPLIER_NUM; i++) mult[i] = 1;

    set_gemmx_streamer_csr(a_ss, a_tb, a_ts, 0, b_ss, b_tb, b_ts, 0, d8_ss,
                           d8_tb, d8_ts, 0, c_ss, c_tb, c_ts, 0, d32_ss, d32_tb,
                           d32_ts, 0, at + j->a, at + j->b, at + j->d,
                           at + j->c, at + j->d, 0, 0, 0, c_en, 0);
    set_gemmx_csr(j->k, j->n, j->m, gen_subtraction_config(0, 0),
                  gen_csr0_config(0, 0, 127, (uint8_t)j->lo),
                  gen_csr1_config(false), shift, mult, j->m * j->n, 0);
}

// The int8 bytes at `got` against `golden`: the errors, the first printed
static int check_i8(const char *name, uintptr_t got, const in_t *golden,
                    uint32_t n) {
    int errors = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (((volatile const in_t *)got)[i] != golden[i]) {
            if (errors == 0)
                SF_PRINTF("snitch-forge %s first error at %u\n", name, i);
            errors++;
        }
    }
    return errors;
}

int main() {
    sf_t sf = sf_init();
    uintptr_t arena = (uintptr_t)sf_l1(&sf, SF_ARENA);
    acc_t *outl = (acc_t *)sf_l1(&sf, sizeof(out));

    // the buffers below the cores' stacks, at the top of L1
    uint32_t stacks = snrt_cluster_core_num() * 2 * (1 << SNRT_LOG2_STACK_SIZE);
    if (sf.next + stacks > snrt_l1_end_addr()) {
        if (sf.core == 0)
            printf(
                "encoder_int_gemmx: the buffers end at 0x%x, past L1's 0x%x "
                "less the stacks\n",
                (uint32_t)sf.next, snrt_l1_end_addr() - stacks);
        return 1;
    }

    sf_section(&sf, SF_DMA_IN);
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d((void *)(arena + SF_OFF_X), x, sizeof(x));
        snrt_dma_start_1d((void *)(arena + SF_OFF_WQ), wq, sizeof(wq));
        snrt_dma_start_1d((void *)(arena + SF_OFF_WK), wk, sizeof(wk));
        snrt_dma_start_1d((void *)(arena + SF_OFF_WV), wv, sizeof(wv));
        snrt_dma_start_1d((void *)(arena + SF_OFF_WO), wo, sizeof(wo));
        snrt_dma_start_1d((void *)(arena + SF_OFF_W1), w1, sizeof(w1));
        snrt_dma_start_1d((void *)(arena + SF_OFF_W2), w2, sizeof(w2));
        snrt_dma_start_1d((void *)(arena + SF_OFF_O), o, sizeof(o));
        snrt_dma_start_1d((void *)(arena + SF_OFF_C_WO), c_wo, sizeof(c_wo));
        snrt_dma_start_1d((void *)(arena + SF_OFF_C_W2), c_w2, sizeof(c_w2));
        snrt_dma_wait_all();
    }
    if (sf_is_worker(&sf)) {  // C's block of zeros for the jobs without one
        volatile uint32_t *zero = (volatile uint32_t *)(arena + SF_OFF_ZERO);
        for (uint32_t i = 0; i < 64; i++) zero[i] = 0;
    }

    sf_section(&sf, SF_RUN);
    uint32_t busy[SF_JOBS], sbusy[SF_JOBS];
    if (sf_is_worker(&sf)) {
        uint32_t t0 = sf_tic();
        for (uint32_t i = 0; i <= SF_JOBS; i++) {
            if (i && (!SF_OVERLAP || i == SF_JOBS)) {
                wait_gemmx_and_streamer();
                busy[i - 1] = read_gemmx_perf_counter();
                sbusy[i - 1] = read_gemmx_streamer_perf_counter();
            }
            if (i == SF_JOBS) break;
            configure(&sf_jobs[i], arena);
            set_gemmx_streamer_start();
            set_gemmx_start();
        }
        sf_toc(&sf, t0);
        const in_t *y = (const in_t *)(arena + SF_OFF_Y);  // y's blocks
        for (uint32_t i = 0; i < SF_L * SF_D; i++) outl[i] = y[i];
    }

    sf_section(&sf, SF_DMA_OUT);
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(out, outl, sizeof(out));
        snrt_dma_wait_all();
    }

    sf_section(&sf, SF_CHECK);
    if (sf.core != 0) return 0;
    int errors = sf_check(out, out_golden, SF_L * SF_D);
    errors += check_i8("s", arena + SF_OFF_S, s_golden, sizeof(s_golden));
    errors += check_i8("vt", arena + SF_OFF_VT, vt_golden, sizeof(vt_golden));
    if (!SF_OVERLAP)
        for (uint32_t i = 0; i < SF_JOBS; i++)
            SF_PRINTF("snitch-forge job %u gemmx: %u streamer: %u\n", i,
                      busy[i], sbusy[i]);
    sf_report(&sf, "encoder_int_gemmx", errors);
    return errors;
}
