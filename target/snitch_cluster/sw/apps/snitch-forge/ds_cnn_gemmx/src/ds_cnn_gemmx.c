// Copyright 2026 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

// ds_cnn on the KUL cluster's GeMMX: keyword spotting's DS-CNN, the same
// values as ds_cnn, as nine GeMMX jobs D = A B + C on its 8 x 8 x 8 array and
// the pool and the classifier on the GeMMX core (data.h's datagen.py has the
// layouts and checks the jobs against a model of the streamers):
//
// - the conv (10 x 4, stride 2) with its one input channel in C8 tiles;
// - per pair a depthwise, each channel tile a conv with block-diagonal
//   weights, then a pointwise, a 1 x 1 conv over the input tiles;
// - each job's rescale at its shift, multiplier 1, zero points 0 and clip
//   0..127, which is min(max(z >> s, 0), 127); its D8 lands where the next job
//   reads it, NC8HW8 in one L1 arena;
// - a row's pixels sit in a grid of 8 and a padded buffer's rows in 64-byte
//   lines (each interior row a line's first pixel: B, C and D8 must start on
//   a 64-byte superbank on this cluster's sparse interconnect), so a job that
//   writes a padded buffer also writes its right border and the next row's
//   left border, which the DMA core copies back from that buffer's own image
//   before the next job.
//
// The GeMMX core is the one worker: the run section holds the nine jobs'
// CSRs, starts and waits, the border copies, the pool and the classifier. The
// default build also prints each job's configuration and compute cycles.

#include "snitch_forge.h"

#include "snax-gemmx-lib.h"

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

typedef struct {
    uint32_t config, compute;
} job_cycles_t;

// The first `used` loops given, the rest bound 1 and stride 0
static void loops(int32_t *bound, uint32_t nb, int32_t *stride, uint32_t ns,
                  const int32_t *b, const int32_t *s, uint32_t used) {
    for (uint32_t i = 0; i < nb; i++) bound[i] = i < used ? b[i] : 1;
    for (uint32_t i = 0; i < ns; i++) stride[i] = i < used ? s[i] : 0;
}

// One job, its bases offsets into the arena at `arena`
static void gemmx_job(const sf_job_t *j, uintptr_t arena, job_cycles_t *t) {
    uint32_t t0 = sf_tic();
    int32_t at = (int32_t)(arena - (uintptr_t)snrt_l1_next());

    int32_t a_ss[S_STRIDE_NUM_READER_0] = {j->a_ss};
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
    // NB: C's second spatial stride 0 reads a tile's 64 bytes, its bias row
    // twice, into all 8 rows of the block
    int32_t c_ss[S_STRIDE_NUM_READER_WRITER_0] = {8, 0};
    int32_t c_tb[T_BOUND_NUM_READER_WRITER_0],
        c_ts[T_STRIDE_NUM_READER_WRITER_0];
    loops(c_tb, T_BOUND_NUM_READER_WRITER_0, c_ts, T_STRIDE_NUM_READER_WRITER_0,
          j->c_tb, j->c_ts, 3);
    // D32 is not written (the rescale is on): the library zeroes its bounds
    int32_t d32_ss[S_STRIDE_NUM_READER_WRITER_1] = {8, 64};
    int32_t d32_tb[T_BOUND_NUM_READER_WRITER_1],
        d32_ts[T_STRIDE_NUM_READER_WRITER_1];
    loops(d32_tb, T_BOUND_NUM_READER_WRITER_1, d32_ts,
          T_STRIDE_NUM_READER_WRITER_1, j->c_tb, j->c_ts, 3);

    int32_t c_en[C_EN_WORDS];
    for (uint32_t i = 0; i < C_EN_WORDS; i++) c_en[i] = -1;  // all of C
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
                  gen_csr0_config(0, 0, 127, 0), gen_csr1_config(false), shift,
                  mult, j->m * j->n, 0);
    uint32_t t1 = sf_tic();
    set_gemmx_streamer_start();
    set_gemmx_start();
    wait_gemmx_and_streamer();
    t->config = t1 - t0;
    t->compute = sf_tic() - t1;
}

// The DMA core's border copy: per channel tile of the padded buffer at `buf`
// and row 1..H, its right border (pixel W of the row's line) and the next
// row's left border (the line's last pixel), from its image at `cols`
static void border(uintptr_t buf, uintptr_t cols) {
    for (uint32_t t = 0; t < SF_CT; t++) {
        uintptr_t line = buf + t * SF_PLANE_P + 2 * SF_WP * 8;  // row 1's line
        const uintptr_t from = cols + t * SF_H * 16;
        snrt_dma_start_2d((void *)(line + SF_W * 8), (const void *)from, 8,
                          SF_WP * 8, 16, SF_H);
        snrt_dma_start_2d((void *)(line + (SF_WP - 1) * 8),
                          (const void *)(from + 8), 8, SF_WP * 8, 16, SF_H);
    }
    snrt_dma_wait_all();
}

int main() {
    sf_t sf = sf_init();
    uintptr_t arena = (uintptr_t)sf_l1(&sf, SF_ARENA);
    in_t *wfl = (in_t *)sf_l1(&sf, sizeof(wf));
    acc_t *bfl = (acc_t *)sf_l1(&sf, sizeof(bf));
    in_t *a9 = (in_t *)sf_l1(&sf, SF_C);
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
        snrt_dma_start_1d((void *)(arena + SF_OFF_XD), x_g, sizeof(x_g));
        snrt_dma_start_1d((void *)(arena + SF_OFF_PA), pa_g, sizeof(pa_g));
        snrt_dma_start_1d((void *)(arena + SF_OFF_PB), pb_g, sizeof(pb_g));
        snrt_dma_start_1d((void *)(arena + SF_OFF_BCONV), b_conv,
                          sizeof(b_conv));
        snrt_dma_start_1d((void *)(arena + SF_OFF_BDW), b_dw, sizeof(b_dw));
        snrt_dma_start_1d((void *)(arena + SF_OFF_BPW), b_pw, sizeof(b_pw));
        snrt_dma_start_1d((void *)(arena + SF_OFF_C), c_all, sizeof(c_all));
        snrt_dma_start_1d((void *)(arena + SF_OFF_COLS_PA), cols_pa,
                          sizeof(cols_pa));
        snrt_dma_start_1d((void *)(arena + SF_OFF_COLS_PB), cols_pb,
                          sizeof(cols_pb));
        snrt_dma_start_1d(wfl, wf, sizeof(wf));
        snrt_dma_start_1d(bfl, bf, sizeof(bf));
        snrt_dma_wait_all();
    }

    sf_section(&sf, SF_RUN);
    job_cycles_t jc[SF_JOBS];
    uint32_t t0 = sf_tic();
    for (uint32_t i = 0; i < SF_JOBS; i++) {
        const sf_job_t *j = &sf_jobs[i];
        if (sf_is_worker(&sf)) gemmx_job(j, arena, &jc[i]);
        if (j->fix >= 0) {
            // every core: the border is copied after the job and before the
            // next reads it
            snrt_cluster_hw_barrier();
            if (snrt_is_dm_core()) border(arena + j->fix, arena + j->cols);
            snrt_cluster_hw_barrier();
        }
    }
    if (sf_is_worker(&sf)) {
        // act is the last job's output at pa's room: (C/8, H, G, 8)
        const in_t *act = (const in_t *)(arena + SF_OFF_PA);
        for (uint32_t c = 0; c < SF_C; c++) {
            acc_t s = 0;
            const in_t *tile = act + (c / 8) * SF_PLANE_D + c % 8;
            for (uint32_t r = 0; r < SF_H; r++)
                for (uint32_t p = 0; p < SF_W; p++)
                    s += tile[(r * SF_G + p) * 8];
            // NB: an arithmetic right shift of an int32 is the kernel's
            // floor division by 128
            s >>= 7;
            a9[c] = (in_t)(s < 0 ? 0 : (s > 127 ? 127 : s));
        }
        for (uint32_t n = 0; n < SF_N; n++) {
            acc_t s = bfl[n];
            for (uint32_t c = 0; c < SF_C; c++)
                s += (acc_t)wfl[n * SF_C + c] * (acc_t)a9[c];
            outl[n] = s;
        }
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
    for (uint32_t i = 0; i < SF_JOBS; i++)
        SF_PRINTF("snitch-forge job %u config: %u compute: %u\n", i,
                  jc[i].config, jc[i].compute);
    sf_report(&sf, "ds_cnn_gemmx", errors);
    return errors;
}
