// Copyright 2026 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

// mlp_int on the KUL cluster's GeMMX: forge's int8 MLP, the same arrays as
// mlp_int, three dense layers, each one D = A B + C on GeMMX's 8 x 8 x 8 array
// over 8 x 8 blocks (data.h's datagen.py has the layouts):
//
// - A the layer's weights, pre-tiled; B the activation, read through reader
//   B's transposer; C the bias in the batch columns, 0 in the others;
// - layers 1 and 2 write D8 through the rescale at shift 10, multiplier 1,
//   zero points 0 and clip 0..127, which is a = min(max(z >> 10, 0), 127),
//   and that D8 is the next layer's B as it lies in L1;
// - layer 3 writes D32 (the rescale bypassed), the logits, of which the DMA
//   takes the batch columns.
//
// The GeMMX core is the one worker: the run section holds the three layers'
// CSRs, starts and waits. The default build also prints each layer's
// configuration and compute cycles.

#include "snitch_forge.h"

#include "snax-gemmx-lib.h"

#ifndef SF_BATCH
#define SF_BATCH 1
#endif

#define MESH 8                     // GeMMX's rows, tile and columns
#define BLOCK8 (MESH * MESH)       // bytes of an int8 8 x 8 block
#define BLOCK32 (MESH * MESH * 4)  // bytes of an int32 one

#ifdef ENABLED_CHANNEL_READER_WRITER_0_CSR_NUM
#define C_EN_WORDS ENABLED_CHANNEL_READER_WRITER_0_CSR_NUM
#else
#define C_EN_WORDS 1
#endif

typedef struct {
    uint32_t config, compute;
} layer_cycles_t;

// A buffer's offset from snrt_l1_next(), as the GeMMX library takes it
static inline int32_t l1_delta(const void *p) {
    return (int32_t)((uintptr_t)p - (uintptr_t)snrt_l1_next());
}

// The first `used` loops given, the rest bound 1 and stride 0
static void loops(int32_t *bound, uint32_t nb, int32_t *stride, uint32_t ns,
                  const int32_t *b, const int32_t *s, uint32_t used) {
    for (uint32_t i = 0; i < nb; i++) bound[i] = i < used ? b[i] : 1;
    for (uint32_t i = 0; i < ns; i++) stride[i] = i < used ? s[i] : 0;
}

// One layer: m row blocks of k reduction blocks, one column block. With d8
// the rescaled int8 output (layers 1 and 2), with d32 the int32 sums.
static void gemmx_layer(const in_t *a, const in_t *b, const acc_t *c, in_t *d8,
                        acc_t *d32, int32_t m, int32_t k, layer_cycles_t *t) {
    uint32_t t0 = sf_tic();
    int32_t bypass = d32 != 0;

    // A: block (m, k) at 64 (m K + k); B: block k at 64 k, read again for
    // every row block; D8: block m at 64 m; C and D32: block m at 256 m, its
    // 8 rows of 8 int32 over the 32 channels at once
    int32_t a_ss[S_STRIDE_NUM_READER_0] = {8};
    int32_t a_tb[T_BOUND_NUM_READER_0], a_ts[T_STRIDE_NUM_READER_0];
    loops(a_tb, T_BOUND_NUM_READER_0, a_ts, T_STRIDE_NUM_READER_0,
          (int32_t[]){k, 1, m}, (int32_t[]){BLOCK8, 0, BLOCK8 * k}, 3);
    int32_t b_ss[S_STRIDE_NUM_READER_1] = {8};
    int32_t b_tb[T_BOUND_NUM_READER_1], b_ts[T_STRIDE_NUM_READER_1];
    loops(b_tb, T_BOUND_NUM_READER_1, b_ts, T_STRIDE_NUM_READER_1,
          (int32_t[]){k, 1, m}, (int32_t[]){BLOCK8, BLOCK8 * k, 0}, 3);
    int32_t d8_ss[S_STRIDE_NUM_WRITER_0] = {8};
    int32_t d8_tb[T_BOUND_NUM_WRITER_0], d8_ts[T_STRIDE_NUM_WRITER_0];
    loops(d8_tb, T_BOUND_NUM_WRITER_0, d8_ts, T_STRIDE_NUM_WRITER_0,
          (int32_t[]){1, 1, m}, (int32_t[]){BLOCK8, BLOCK8, BLOCK8}, 3);
    int32_t c_ss[S_STRIDE_NUM_READER_WRITER_0] = {8, 64};
    int32_t c_tb[T_BOUND_NUM_READER_WRITER_0],
        c_ts[T_STRIDE_NUM_READER_WRITER_0];
    loops(c_tb, T_BOUND_NUM_READER_WRITER_0, c_ts, T_STRIDE_NUM_READER_WRITER_0,
          (int32_t[]){1, 1, m}, (int32_t[]){64, BLOCK32, BLOCK32}, 3);
    int32_t d32_ss[S_STRIDE_NUM_READER_WRITER_1] = {8, 64};
    int32_t d32_tb[T_BOUND_NUM_READER_WRITER_1],
        d32_ts[T_STRIDE_NUM_READER_WRITER_1];
    loops(d32_tb, T_BOUND_NUM_READER_WRITER_1, d32_ts,
          T_STRIDE_NUM_READER_WRITER_1, (int32_t[]){1, 1, m},
          (int32_t[]){64, BLOCK32, BLOCK32}, 3);

    int32_t c_en[C_EN_WORDS];
    for (uint32_t i = 0; i < C_EN_WORDS; i++) c_en[i] = -1;  // all of C
    // NB: shift 10 with multiplier 1 in every column is (z >> 9) >> 1, the
    // MLP's floor division by 1024
    int32_t shift[SIMD_SHARED_BITPACKED_SHIFT_NUM];
    for (uint32_t i = 0; i < SIMD_SHARED_BITPACKED_SHIFT_NUM; i++)
        shift[i] = 0x0a0a0a0a;
    int32_t mult[SIMD_SHARED_MULTIPLIER_NUM];
    for (uint32_t i = 0; i < SIMD_SHARED_MULTIPLIER_NUM; i++) mult[i] = 1;

    const void *out = bypass ? (const void *)d32 : (const void *)d8;
    set_gemmx_streamer_csr(a_ss, a_tb, a_ts, 0, b_ss, b_tb, b_ts, 0, d8_ss,
                           d8_tb, d8_ts, 0, c_ss, c_tb, c_ts, 0, d32_ss, d32_tb,
                           d32_ts, 0, l1_delta(a), l1_delta(b), l1_delta(out),
                           l1_delta(c), l1_delta(out), bypass, 0, 1, c_en, 0);
    set_gemmx_csr(k, 1, m, gen_subtraction_config(0, 0),
                  gen_csr0_config(0, 0, 127, 0), gen_csr1_config(false), shift,
                  mult, m, bypass);
    uint32_t t1 = sf_tic();
    set_gemmx_streamer_start();
    set_gemmx_start();
    wait_gemmx_and_streamer();
    t->config = t1 - t0;
    t->compute = sf_tic() - t1;
}

int main() {
    sf_t sf = sf_init();
    in_t *xl = (in_t *)sf_l1(&sf, sizeof(xb));
    in_t *w1 = (in_t *)sf_l1(&sf, sizeof(W1));
    in_t *w2 = (in_t *)sf_l1(&sf, sizeof(W2));
    in_t *w3 = (in_t *)sf_l1(&sf, sizeof(W3));
    acc_t *c1l = (acc_t *)sf_l1(&sf, sizeof(c1));
    acc_t *c2l = (acc_t *)sf_l1(&sf, sizeof(c2));
    acc_t *c3l = (acc_t *)sf_l1(&sf, sizeof(c3));
    in_t *a1 = (in_t *)sf_l1(&sf, SF_D1 * MESH);
    in_t *a2 = (in_t *)sf_l1(&sf, SF_D2 * MESH);
    acc_t *d32 = (acc_t *)sf_l1(&sf, SF_D3 * MESH * sizeof(acc_t));

    // the buffers below the cores' stacks, at the top of L1
    uint32_t stacks = snrt_cluster_core_num() * 2 * (1 << SNRT_LOG2_STACK_SIZE);
    if (sf.next + stacks > snrt_l1_end_addr()) {
        if (sf.core == 0)
            printf(
                "mlp_int_gemmx: the buffers end at 0x%x, past L1's 0x%x "
                "less the stacks\n",
                (uint32_t)sf.next, snrt_l1_end_addr() - stacks);
        return 1;
    }

    sf_section(&sf, SF_DMA_IN);
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(xl, xb, sizeof(xb));
        snrt_dma_start_1d(w1, W1, sizeof(W1));
        snrt_dma_start_1d(w2, W2, sizeof(W2));
        snrt_dma_start_1d(w3, W3, sizeof(W3));
        snrt_dma_start_1d(c1l, c1, sizeof(c1));
        snrt_dma_start_1d(c2l, c2, sizeof(c2));
        snrt_dma_start_1d(c3l, c3, sizeof(c3));
        snrt_dma_wait_all();
    }

    sf_section(&sf, SF_RUN);
    layer_cycles_t lc[3];
    if (sf_is_worker(&sf)) {
        uint32_t t0 = sf_tic();
        gemmx_layer(w1, xl, c1l, a1, 0, SF_D1 / MESH, SF_D0 / MESH, &lc[0]);
        gemmx_layer(w2, a1, c2l, a2, 0, SF_D2 / MESH, SF_D1 / MESH, &lc[1]);
        gemmx_layer(w3, a2, c3l, 0, d32, SF_D3 / MESH, SF_D2 / MESH, &lc[2]);
        sf_toc(&sf, t0);
    }

    sf_section(&sf, SF_DMA_OUT);
    if (snrt_is_dm_core()) {
        // logit i of column c is D32's element 8 i + c: the batch columns of
        // every 32 bytes
        snrt_dma_start_2d(out, d32, SF_BATCH * sizeof(acc_t),
                          SF_BATCH * sizeof(acc_t), MESH * sizeof(acc_t),
                          SF_D3);
        snrt_dma_wait_all();
    }

    sf_section(&sf, SF_CHECK);
    if (sf.core != 0) return 0;
    int errors = sf_check(out, out_golden, SF_D3 * SF_BATCH);
    for (uint32_t l = 0; l < 3; l++)
        SF_PRINTF("snitch-forge layer %u config: %u compute: %u\n", l + 1,
                  lc[l].config, lc[l].compute);
    sf_report(&sf, "mlp_int_gemmx", errors);
    return errors;
}
