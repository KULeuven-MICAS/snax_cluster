// Copyright 2026 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#include <stddef.h>

#include "snitch_forge.h"

#include "snax-versacore-forge.h"
#include "snax-xdma-lib.h"

#if !defined(READER_EXT_ENCODERSOFTMAX) ||                                    \
    !defined(READER_EXT_ENCODERNORMALIZE) ||                                  \
    ENABLED_CHANNEL_READER_0_CSR_NUM != 1 ||                                  \
    ENABLED_CHANNEL_READER_1_CSR_NUM != 1 ||                                  \
    READER_WRITER_EXTENSION_0_CSR_NUM != 2 ||                                 \
    S_STRIDE_NUM_READER_WRITER_0 != 2 || S_STRIDE_NUM_READER_WRITER_1 != 3 || \
    T_BOUND_NUM_READER_0 != 3 || T_BOUND_NUM_READER_1 != 3 ||                 \
    T_BOUND_NUM_READER_WRITER_0 != 2 || T_BOUND_NUM_READER_WRITER_1 != 3
#error "Generate headers for cfg/snax_versacore_encoder_cluster.hjson."
#endif

enum { L = SF_L, D = SF_D, H = SF_H, DH = D / H, F = SF_F, KU = 8 };
_Static_assert(H == 4 && (L == 8 || L == 32) && D % H == 0 && DH % 8 == 0 &&
                   F % 8 == 0,
               "Unsupported encoder dimensions");

enum { PROJ, SCORES, SOFTMAX, EV, NORM, OUTPUT, FF1, FF2, STAGES };
enum array_shape { SHAPE_8X8X8 = 0, SHAPE_4X8X16 = 1 };

// Each set bit selects the 4x8x16 shape for that stage if N contains full
// 16-column tiles. The check workload has only eight columns in V^T and E V.
#ifndef ENCODER_WIDE_STAGES
#define ENCODER_WIDE_STAGES (1u << (DH == 16 ? EV : FF2))
#endif
static inline enum array_shape stage_shape(unsigned stage, unsigned columns) {
    return (ENCODER_WIDE_STAGES & (1u << stage)) && columns % 16 == 0
               ? SHAPE_4X8X16
               : SHAPE_8X8X8;
}

// Padding the two FF2 operands by one bank per row spreads an 8-row gather.
enum { FF2_STRIDE = F + 8 };

typedef struct {
    int8_t x[L * D], wq[D * D], wk[D * D], wv[D * D], wo[D * D];
    int8_t w1[F * D], w2[D * FF2_STRIDE];
} inputs_t;
_Static_assert(offsetof(inputs_t, w2) + D * F == sizeof(sf_in),
               "Input DMA layout mismatch");

// The first two beats come from softmax. The following two receive VersaCore's
// E V sums. The normalization task then gathers the last three beats.
typedef struct {
    int8_t lo[32], hi[32];
    int32_t reciprocal, sum;
    uint8_t reserved[56];
    int32_t u_lo[16], u_hi[16];
    // Advance one extra bank per row so the E reader can gather eight rows.
    uint8_t bank_padding[8];
} softmax_row_t;
_Static_assert(sizeof(softmax_row_t) == 264, "Attention row layout mismatch");

typedef struct {
    inputs_t in;
    int8_t q[L * D], k[L * D], vt[D * L], scores[H * L * L];
    softmax_row_t prob[H * L];
    int8_t o[L * D], a[L * D], g[L * FF2_STRIDE], y[L * D];
} workspace_t;

// Constants shared by every GEMM.
static void init_array(void) {
    vc_init();
    csrw_ss(VC_DATA_TYPE, 0);
    csrw_ss(VC_SUBTRACTIONS, 0);
    csrw_ss(T_STRIDE_READER_0_0, KU);
    csrw_ss(T_STRIDE_READER_0_1, 0);
    csrw_ss(T_STRIDE_READER_1_0, KU);
    csrw_ss(T_STRIDE_READER_1_2, 0);
}

// out[m,n] = A[m,k] B[n,k]^T. The leading dimensions are in elements,
// including any gap between rows of a head view. A and B gather one 64-bit
// word per row; the temporal loops walk K, then the N and M tiles.
// shift=0 returns int32, otherwise D's two rescales return int8.
// Inlining makes the shape, masks and tile strides constants at each call.
static inline __attribute__((always_inline)) void gemm_configure(
    enum array_shape shape, unsigned m, unsigned k, unsigned n, unsigned lda,
    unsigned ldb, unsigned ldo, unsigned shift, int relu, int has_residual) {
    const int wide = shape == SHAPE_4X8X16;
    const unsigned mu = wide ? 4 : 8, nu = wide ? 16 : 8;
    const unsigned mt = m / mu, kt = k / KU, nt = n / nu;
    csrw_ss(VC_ARRAY_SHAPE, shape);
    csrw_ss(ENABLED_CHANNEL_READER_0, wide ? 0x0f : 0xff);
    csrw_ss(ENABLED_CHANNEL_READER_1, wide ? 0xffff : 0xff);
    csrw_ss(S_STRIDE_READER_0_0, lda);
    csrw_ss(T_BOUND_READER_0_0, kt);
    csrw_ss(T_BOUND_READER_0_1, nt);
    csrw_ss(T_BOUND_READER_0_2, mt);
    csrw_ss(T_STRIDE_READER_0_2, mu * lda);

    csrw_ss(S_STRIDE_READER_1_0, ldb);
    csrw_ss(T_BOUND_READER_1_0, kt);
    csrw_ss(T_BOUND_READER_1_1, nt);
    csrw_ss(T_BOUND_READER_1_2, mt);
    csrw_ss(T_STRIDE_READER_1_1, nu * ldb);

    if (has_residual) {
        // C gathers the 64 residual bytes in tile order, then expands them
        // into four raw int32 beats.
        // Starting the accumulator at residual * 2^shift adds before clamp.
        csrw_ss(ENABLED_CHANNEL_READER_WRITER_0, 0xff);
        csrw_ss(S_STRIDE_READER_WRITER_0_0, wide ? 8 : ldo);
        csrw_ss(S_STRIDE_READER_WRITER_0_1, wide ? ldo : 2 * ldo);
        csrw_ss(T_BOUND_READER_WRITER_0_0, nt);
        csrw_ss(T_BOUND_READER_WRITER_0_1, mt);
        csrw_ss(T_STRIDE_READER_WRITER_0_0, nu);
        csrw_ss(T_STRIDE_READER_WRITER_0_1, mu * ldo);
        csrw_ss(READER_WRITER_EXTENSION_0_CSR_BASE + 1, shift == 10);
        csrw_ss(READER_WRITER_EXTENSION_0_CSR_BASE, 1);
    } else {
        csrw_ss(ENABLED_CHANNEL_READER_WRITER_0, 0);
        csrw_ss(T_BOUND_READER_WRITER_0_0, 4);
        csrw_ss(T_BOUND_READER_WRITER_0_1, mt * nt);
        csrw_ss(READER_WRITER_EXTENSION_0_CSR_BASE, 0);
    }
    csrw_ss(T_BOUND_READER_WRITER_1_1, nt);
    csrw_ss(T_BOUND_READER_WRITER_1_2, mt);
    if (shift) {
        // The first input zero-point cancels its round-to-nearest offset.
        // Matching -32768 output/input zero-points clamps negatives to zero
        // between stages for ReLU. Zero at both points retains signed values.
        unsigned zp = relu ? (uint32_t)-32768 : 0;
        csrw_ss(VC_RQ1_INPUT_ZP, 1u << (shift - 1));
        csrw_ss(VC_RQ1_SHIFT, shift);
        csrw_ss(VC_RQ1_OUTPUT_ZP, zp);
        csrw_ss(VC_RQ2_INPUT_ZP, zp);
        csrw_ss(VC_RQ_ENABLE, 3);
        // Each packed beat is 8 rows of 8 bytes or 4 rows of 16 bytes.
        csrw_ss(S_STRIDE_READER_WRITER_1_0, wide ? 8 : ldo);
        csrw_ss(S_STRIDE_READER_WRITER_1_1, wide ? ldo : 2 * ldo);
        csrw_ss(S_STRIDE_READER_WRITER_1_2, wide ? 2 * ldo : 4 * ldo);
        csrw_ss(T_BOUND_READER_WRITER_1_0, 1);
        csrw_ss(T_STRIDE_READER_WRITER_1_0, 0);
        csrw_ss(T_STRIDE_READER_WRITER_1_1, nu);
        csrw_ss(T_STRIDE_READER_WRITER_1_2, mu * ldo);
    } else {
        csrw_ss(VC_RQ_ENABLE, 0);
        // Each raw beat is two rows of eight int32 or one row of sixteen.
        unsigned row_bytes = ldo * sizeof(int32_t);
        csrw_ss(S_STRIDE_READER_WRITER_1_0, 8);
        csrw_ss(S_STRIDE_READER_WRITER_1_1, 16);
        csrw_ss(S_STRIDE_READER_WRITER_1_2, wide ? 32 : row_bytes);
        csrw_ss(T_BOUND_READER_WRITER_1_0, 4);
        csrw_ss(T_STRIDE_READER_WRITER_1_0, wide ? row_bytes : 2 * row_bytes);
        csrw_ss(T_STRIDE_READER_WRITER_1_1, nu * sizeof(int32_t));
        csrw_ss(T_STRIDE_READER_WRITER_1_2, mu * row_bytes);
    }
    csrw_ss(VC_ACCUM_BOUND, kt);
    csrw_ss(VC_OUTPUT_BOUND, mt * nt);
}

// The streamer and array retain the job geometry and rescale CSRs after a
// launch. A batch advances only the tensor pointers between jobs.
static inline __attribute__((always_inline)) void gemm_launch(
    const int8_t *a, const int8_t *b, void *outp, const int8_t *residual) {
    csrw_ss(BASE_PTR_READER_0_LOW, (uintptr_t)a);
    csrw_ss(BASE_PTR_READER_1_LOW, (uintptr_t)b);
    csrw_ss(BASE_PTR_READER_WRITER_1_LOW, (uintptr_t)outp);
    if (residual) csrw_ss(BASE_PTR_READER_WRITER_0_LOW, (uintptr_t)residual);
    asm volatile("fence rw, rw" ::: "memory");
    vc_start();
    vc_wait();
    asm volatile("" ::: "memory");
}

static inline __attribute__((always_inline)) void gemm(
    enum array_shape shape, const int8_t *a, const int8_t *b, void *outp,
    unsigned m, unsigned k, unsigned n, unsigned lda, unsigned ldb,
    unsigned ldo, unsigned shift, int relu, const int8_t *residual) {
    gemm_configure(shape, m, k, n, lda, ldb, ldo, shift, relu,
                   residual != NULL);
    gemm_launch(a, b, outp, residual);
}

// Each of the two xDMA reader extensions has one parameter register.
_Static_assert(XDMA_WIDTH == 64 && XDMA_SPATIAL_CHAN == 8 &&
                   XDMA_SRC_EXT_NUM == 2 && XDMA_SRC_EXT_CSR_NUM == 2 &&
                   XDMA_SRC_TEMP_DIM == 5 && XDMA_DST_TEMP_DIM == 5 &&
                   XDMA_DST_ENABLED_BYTE_CSR_NUM == 2,
               "Unexpected encoder xDMA configuration");

static inline __attribute__((always_inline)) void xdma_shape(
    unsigned bounds, unsigned strides, unsigned n0, unsigned s0, unsigned n1,
    unsigned s1) {
    snax_write_xdma_cfg_reg(bounds, n0);
    snax_write_xdma_cfg_reg(strides, s0);
    snax_write_xdma_cfg_reg(bounds + 1, n1);
    snax_write_xdma_cfg_reg(strides + 1, s1);
}

static inline __attribute__((always_inline)) void xdma_run(
    const void *src, void *dst, unsigned src_words, unsigned dst_words,
    unsigned ext, unsigned width) {
    snax_write_xdma_cfg_reg(XDMA_SRC_ADDR_PTR_LSB, (uintptr_t)src);
    snax_write_xdma_cfg_reg(XDMA_DST_ADDR_PTR_LSB, (uintptr_t)dst);
    snax_write_xdma_cfg_reg(XDMA_SRC_ENABLED_CHAN_PTR, src_words);
    snax_write_xdma_cfg_reg(XDMA_DST_ENABLED_CHAN_PTR, dst_words);
    snax_write_xdma_cfg_reg(XDMA_SRC_EXT_CSR_PTR + ext, width);
    snax_write_xdma_cfg_reg(XDMA_SRC_ENABLE_PTR, 1u << ext);
    snax_xdma_local_wait(snax_xdma_start());
}

static void softmax(workspace_t *w) {
    // Both jobs use local TCDM, one 64-bit word per channel, full byte
    // strobes, and at most two temporal dimensions. Unused multicast
    // destinations keep their reset value of zero throughout this program.
    unsigned hi = snrt_cluster_base_addrh();
    snax_write_xdma_cfg_reg(XDMA_SRC_ADDR_PTR_MSB, hi);
    snax_write_xdma_cfg_reg(XDMA_DST_ADDR_PTR_MSB, hi);
    snax_write_xdma_cfg_reg(XDMA_SRC_SPATIAL_STRIDE_PTR, 8);
    snax_write_xdma_cfg_reg(XDMA_DST_SPATIAL_STRIDE_PTR, 8);
    snax_write_xdma_cfg_reg(XDMA_DST_ENABLED_BYTE_PTR, UINT32_MAX);
    snax_write_xdma_cfg_reg(XDMA_DST_ENABLED_BYTE_PTR + 1, UINT32_MAX);
#pragma clang loop unroll(full)
    for (unsigned i = 2; i < XDMA_SRC_TEMP_DIM; ++i) {
        snax_write_xdma_cfg_reg(XDMA_SRC_TEMP_BOUND_PTR + i, 1);
        snax_write_xdma_cfg_reg(XDMA_DST_TEMP_BOUND_PTR + i, 1);
    }

    xdma_shape(XDMA_SRC_TEMP_BOUND_PTR, XDMA_SRC_TEMP_STRIDE_PTR, H * L, L, 1,
               0);
    xdma_shape(XDMA_DST_TEMP_BOUND_PTR, XDMA_DST_TEMP_STRIDE_PTR, 2, 64, H * L,
               sizeof(softmax_row_t));
    xdma_run(w->scores, w->prob, (1u << (L / 8)) - 1, 0xff,
             READER_EXT_ENCODERSOFTMAX, L);
}

static void normalize(workspace_t *w) {
    // Gather f, U_lo, U_hi for each row and scatter the first DH output
    // bytes to this head's columns of O.
    xdma_shape(XDMA_SRC_TEMP_BOUND_PTR, XDMA_SRC_TEMP_STRIDE_PTR, 3, 64, H * L,
               sizeof(softmax_row_t));
    xdma_shape(XDMA_DST_TEMP_BOUND_PTR, XDMA_DST_TEMP_STRIDE_PTR, L, D, H, DH);
    xdma_run(&w->prob[0].reciprocal, w->o, 0xff, (1u << (DH / 8)) - 1,
             READER_EXT_ENCODERNORMALIZE, DH);
}

static void run_encoder(sf_t *sf, workspace_t *w, uint32_t cycles[STAGES]) {
    uint32_t t, start = sf_tic();
    if (sf->core == 0) {
        init_array();
        gemm_configure(stage_shape(PROJ, D), L, D, D, D, D, D, 10, 0, 0);
        gemm_launch(w->in.x, w->in.wq, w->q, NULL);
        gemm_launch(w->in.x, w->in.wk, w->k, NULL);
        // Wv X^T produces the layout each head's E V GEMMs consume.
        gemm(stage_shape(PROJ, L), w->in.wv, w->in.x, w->vt, D, D, L, D, D, L,
             10, 0, 0);
        cycles[PROJ] = sf_tic() - start;
        t = sf_tic();
        gemm_configure(stage_shape(SCORES, L), L, DH, L, D, D, L, 8, 0, 0);
        for (unsigned h = 0; h < H; ++h)
            gemm_launch(w->q + h * DH, w->k + h * DH, w->scores + h * L * L,
                        NULL);
        cycles[SCORES] = sf_tic() - t;
    }
    t = sf_tic();
    snrt_cluster_hw_barrier();
    if (snrt_is_dm_core()) softmax(w);
    snrt_cluster_hw_barrier();
    if (sf->core == 0) {
        cycles[SOFTMAX] = sf_tic() - t;
        t = sf_tic();
        const unsigned row_bytes = sizeof(softmax_row_t);
        gemm_configure(stage_shape(EV, DH), L, L, DH, row_bytes, L,
                       row_bytes / sizeof(int32_t), 0, 0, 0);
        for (unsigned h = 0; h < H; ++h) {
            softmax_row_t *p = w->prob + h * L;
            const int8_t *vt = w->vt + h * DH * L;
            gemm_launch(p->lo, vt, p->u_lo, NULL);
            gemm_launch(p->hi, vt, p->u_hi, NULL);
        }
        cycles[EV] = sf_tic() - t;
    }
    t = sf_tic();
    snrt_cluster_hw_barrier();
    if (snrt_is_dm_core()) normalize(w);
    snrt_cluster_hw_barrier();
    if (sf->core != 0) return;
    cycles[NORM] = sf_tic() - t;
    t = sf_tic();
    gemm(stage_shape(OUTPUT, D), w->o, w->in.wo, w->a, L, D, D, D, D, D, 8, 0,
         w->in.x);
    cycles[OUTPUT] = sf_tic() - t;
    t = sf_tic();
    gemm(stage_shape(FF1, F), w->a, w->in.w1, w->g, L, D, F, D, D, FF2_STRIDE,
         10, 1, 0);
    cycles[FF1] = sf_tic() - t;
    t = sf_tic();
    gemm(stage_shape(FF2, D), w->g, w->in.w2, w->y, L, F, D, FF2_STRIDE,
         FF2_STRIDE, D, 10, 0, w->a);
    cycles[FF2] = sf_tic() - t;
    sf_toc(sf, start);
}

int main(void) {
    sf_t sf = sf_init();
    workspace_t *w = sf_l1(&sf, sizeof(workspace_t));
    uint32_t stacks =
        snrt_cluster_core_num() * 2 * (1u << SNRT_LOG2_STACK_SIZE);
    if (sf.next + stacks > snrt_l1_end_addr() || snrt_cluster_core_num() != 2) {
        if (sf.core == 0)
            SF_PRINTF("encoder requires two cores and %u L1 workspace bytes\n",
                      (unsigned)sizeof(*w));
        return 1;
    }
    uint32_t cycles[STAGES];
    sf_section(&sf, SF_DMA_IN);
    if (snrt_is_dm_core()) {
        const size_t w2_offset = offsetof(inputs_t, w2);
        snrt_dma_start_1d(&w->in, sf_in, w2_offset);
        snrt_dma_start_2d(w->in.w2, sf_in + w2_offset, F, FF2_STRIDE, F, D);
        snrt_dma_wait_all();
    }
    sf_section(&sf, SF_RUN);
    run_encoder(&sf, w, cycles);
    sf_section(&sf, SF_DMA_OUT);
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(out, w->y, sizeof(out));
        snrt_dma_wait_all();
    }
    sf_section(&sf, SF_CHECK);
    if (sf.core != 0) return 0;
    int errors = sf_check(out, out_golden, L * D);
#ifndef QUIET
    const char *names[] = {"qkv",      "scores",      "softmax",
                           "ev",       "normalize",   "output_residual",
                           "ff1_relu", "ff2_residual"};
    for (unsigned i = 0; i < STAGES; ++i)
        printf("encoder cycles %s: %u\n", names[i], cycles[i]);
    printf("encoder cycles DMA in through DMA out: %u\n",
           sf.stamp[3] - sf.stamp[0]);
#endif
    sf_report(&sf, "encoder_int_versacore", errors);
    return errors != 0;
}
