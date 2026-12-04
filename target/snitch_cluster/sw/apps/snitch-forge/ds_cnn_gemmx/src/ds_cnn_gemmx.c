// Copyright 2026 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

// ds_cnn on the KUL cluster's GeMMX: keyword spotting's DS-CNN, the same
// values as ds_cnn, as eleven GeMMX jobs D = A B^T + C on its 8 x 8 x 8 array
// (data.h's datagen.py has the layouts and checks the jobs against a model of
// the streamers):
//
// - the conv (10 x 4, stride 2) on an input stored packed, each pixel's 8
//   channels a 2 x 4 piece of the window, so K = 5 blocks;
// - per pair a depthwise, each channel tile a 3 x 3 conv with block-diagonal
//   weights, then a pointwise, a 1 x 1 conv over the input tiles;
// - the pool (act through A's transposer against a block of ones over the
//   real pixels) and the classifier (the pooled vector through A's transposer,
//   the bias in C, D32 out);
// - each D8 job's rescale at its shift, multiplier 1, zero points 0 and clip
//   0..127, which is min(max(z >> s, 0), 127).
//
// Activations are C8 tiles stored column by column, so the 8 mesh rows run
// down a column of 25 rows. A column's last block of 8 rows writes past the
// image onto a padded buffer's bottom border, which the GeMMX core copies
// back from its image before the next job reads it.
//
// The GeMMX core is the one worker. Each job's CSRs are written while the
// job before still runs: the CSR managers take a start without blocking and
// hold it until the unit is free, the next CSR write waits for that, and the
// streamer and GeMMX latch a job's CSRs when it starts. SF_OVERLAP=0 waits
// for each job before configuring the next, and prints each job's GeMMX and
// streamer performance counters.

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

_Static_assert(T_BOUND_NUM_READER_0 >= 6 && T_BOUND_NUM_READER_1 >= 3 &&
                   T_BOUND_NUM_WRITER_0 >= 3 &&
                   T_BOUND_NUM_READER_WRITER_0 >= 3 &&
                   T_BOUND_NUM_READER_WRITER_1 >= 3,
               "ds_cnn_gemmx: the jobs need A's 6 temporal loops and 3 for "
               "the other streamers (the KUL cluster's)");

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
    // NB: C reads a tile's first 8 channels (its bias row, then the row again)
    // and the broadcaster copies the first 8 int32 into all 8 rows; with all
    // 32 channels on, their reads of the same 8 words queue on the banks
    int32_t c_ss[S_STRIDE_NUM_READER_WRITER_0] = {8, 0};
    int32_t c_tb[T_BOUND_NUM_READER_WRITER_0],
        c_ts[T_STRIDE_NUM_READER_WRITER_0];
    loops(c_tb, T_BOUND_NUM_READER_WRITER_0, c_ts, T_STRIDE_NUM_READER_WRITER_0,
          j->c_tb, j->c_ts, 3);
    // D32 (the classifier's logits): a block's 64 int32 in 256 bytes; the
    // library zeroes D32's bounds when the rescale is on and D8's when off
    int32_t d32_ss[S_STRIDE_NUM_READER_WRITER_1] = {8, 64};
    int32_t d32_tb[T_BOUND_NUM_READER_WRITER_1],
        d32_ts[T_STRIDE_NUM_READER_WRITER_1];
    loops(d32_tb, T_BOUND_NUM_READER_WRITER_1, d32_ts,
          T_STRIDE_NUM_READER_WRITER_1, j->d_tb, j->d_ts, 3);

    int32_t c_en[C_EN_WORDS] = {0xff};  // channels 0..7: 64 bytes
    int32_t shift[SIMD_SHARED_BITPACKED_SHIFT_NUM];
    for (uint32_t i = 0; i < SIMD_SHARED_BITPACKED_SHIFT_NUM; i++)
        shift[i] = j->shift * 0x01010101;
    int32_t mult[SIMD_SHARED_MULTIPLIER_NUM];
    for (uint32_t i = 0; i < SIMD_SHARED_MULTIPLIER_NUM; i++) mult[i] = 1;

    set_gemmx_streamer_csr(a_ss, a_tb, a_ts, 0, b_ss, b_tb, b_ts, 0, d8_ss,
                           d8_tb, d8_ts, 0, c_ss, c_tb, c_ts, 0, d32_ss, d32_tb,
                           d32_ts, 0, at + j->a, at + j->b, at + j->d,
                           at + j->c, at + j->d, j->byp, j->ta, 0, c_en, 1);
    set_gemmx_csr(j->k, j->n, j->m, gen_subtraction_config(0, 0),
                  gen_csr0_config(0, 0, 127, 0), gen_csr1_config(false), shift,
                  mult, j->m * j->n, j->byp);
}

// The bottom border of columns 1..W of each tile of the padded buffer at
// `buf`, from its image at `bot` (8 bytes a pixel, two words each)
static void restore(uintptr_t buf, uintptr_t bot) {
    const uint32_t *from = (const uint32_t *)bot;
    for (uint32_t t = 0; t < SF_CT; t++) {
        uint32_t *to = (uint32_t *)(buf + t * SF_PLANE_P +
                                    (SF_RP + 8 + SF_H) * 8);  // column 1
        for (uint32_t q = 0; q < SF_W; q++, from += 2, to += SF_RP * 2) {
            to[0] = from[0];
            to[1] = from[1];
        }
    }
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
                "ds_cnn_gemmx: the buffers end at 0x%x, past L1's 0x%x "
                "less the stacks\n",
                (uint32_t)sf.next, snrt_l1_end_addr() - stacks);
        return 1;
    }

    sf_section(&sf, SF_DMA_IN);
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d((void *)(arena + SF_OFF_XP), xp, sizeof(xp));
        snrt_dma_start_1d((void *)(arena + SF_OFF_PA), pa, sizeof(pa));
        snrt_dma_start_1d((void *)(arena + SF_OFF_PB), pb, sizeof(pb));
        snrt_dma_start_1d((void *)(arena + SF_OFF_BCONV), bconv, sizeof(bconv));
        snrt_dma_start_1d((void *)(arena + SF_OFF_BDW), bdw, sizeof(bdw));
        snrt_dma_start_1d((void *)(arena + SF_OFF_BPW), bpw, sizeof(bpw));
        snrt_dma_start_1d((void *)(arena + SF_OFF_BFC), bfc, sizeof(bfc));
        snrt_dma_start_1d((void *)(arena + SF_OFF_C), c_all, sizeof(c_all));
        snrt_dma_start_1d((void *)(arena + SF_OFF_ONES), ones, sizeof(ones));
        snrt_dma_start_1d((void *)(arena + SF_OFF_BOT_PA), bot_pa,
                          sizeof(bot_pa));
        snrt_dma_start_1d((void *)(arena + SF_OFF_BOT_PB), bot_pb,
                          sizeof(bot_pb));
        snrt_dma_wait_all();
    }

    sf_section(&sf, SF_RUN);
    uint32_t busy[SF_JOBS], sbusy[SF_JOBS];
    if (sf_is_worker(&sf)) {
        uint32_t t0 = sf_tic();
        for (uint32_t i = 0; i <= SF_JOBS; i++) {
            const sf_job_t *before = i ? &sf_jobs[i - 1] : 0;
            if (before && (!SF_OVERLAP || i == SF_JOBS)) {
                wait_gemmx_and_streamer();
                busy[i - 1] = read_gemmx_perf_counter();
                sbusy[i - 1] = read_gemmx_streamer_perf_counter();
            }
            if (i == SF_JOBS) break;
            configure(&sf_jobs[i], arena);
            if (before && before->fix >= 0) {
                if (SF_OVERLAP) wait_gemmx_and_streamer();
                restore(arena + before->fix, arena + before->bot);
            }
            set_gemmx_streamer_start();
            set_gemmx_start();
        }
        // the logits: row 0 of each class tile's D32 block
        const acc_t *lg = (const acc_t *)(arena + SF_OFF_LOGITS);
        for (uint32_t n = 0; n < SF_N; n++) outl[n] = lg[(n / 8) * 64 + n % 8];
        sf_toc(&sf, t0);
    }

    sf_section(&sf, SF_DMA_OUT);
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(out, outl, sizeof(out));
        snrt_dma_wait_all();
    }

    sf_section(&sf, SF_CHECK);
    if (sf.core != 0) return 0;
    int errors = sf_check(out, out_golden, SF_N);
    if (!SF_OVERLAP)
        for (uint32_t i = 0; i < SF_JOBS; i++)
            SF_PRINTF("snitch-forge job %u gemmx: %u streamer: %u\n", i,
                      busy[i], sbusy[i]);
    sf_report(&sf, "ds_cnn_gemmx", errors);
    return errors;
}
