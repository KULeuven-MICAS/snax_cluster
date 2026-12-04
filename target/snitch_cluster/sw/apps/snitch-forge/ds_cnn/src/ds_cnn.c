// Copyright 2026 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

// ds_cnn on the Snitch cores: keyword spotting's DS-CNN (MLPerf Tiny) in
// integers, as forge's kernels/dl/ds_cnn.py (data.h's datagen.py has the
// arrays). NHWC throughout, int32 sums; every requant is
// min(max(z >> s, 0), 127) as int8. The run section holds ten layers, with a
// barrier of every core between them, as each reads all of the one before:
//
// - the conv (KH x KW = 10 x 4, stride 2, shift 10) from x into pa's interior;
// - four pairs: a 3 x 3 depthwise (shift 9) from pa, pb, pa, pb into d, then a
//   pointwise (shift 10) from d into the other buffer's interior, the fourth
//   into act;
// - the pool: each channel's sum over the H W pixels of act (shift 7) into a9;
// - the classifier: out = wf a9 + bf, the logits.
//
// Worker c takes the output rows c, c + P, ... of the conv, the depthwise and
// the pointwise, the channels c, c + P, ... of the pool and the classes
// c, c + P, ... of the classifier. A worker's compute cycles hold the ten
// layers and its waits at the barriers.

#include "snitch_forge.h"

#define KH 10
#define KW 4
#define STRIDE 2
#define H SF_H
#define W SF_W
#define C SF_C
#define N SF_N
#define XC (STRIDE * (W - 1) + KW)  // x's columns
#define PW_ (W + 2)                 // a padded buffer's columns

static inline in_t requant(acc_t z, uint32_t shift) {
    // NB: an arithmetic right shift of an int32 is the kernel's floor division
    z >>= shift;
    return (in_t)(z < 0 ? 0 : (z > 127 ? 127 : z));
}

// The conv's output rows of this worker, into pa's interior
static void conv(const sf_t *sf, const acc_t *x, const in_t *w0,
                 const acc_t *b0, in_t *pa) {
    acc_t acc[C];
    for (uint32_t oh = sf->core; oh < H; oh += sf->workers) {
        for (uint32_t ow = 0; ow < W; ow++) {
            for (uint32_t co = 0; co < C; co++) acc[co] = b0[co];
            for (uint32_t kh = 0; kh < KH; kh++) {
                const acc_t *xr = x + (STRIDE * oh + kh) * XC + STRIDE * ow;
                for (uint32_t kw = 0; kw < KW; kw++) {
                    acc_t xv = xr[kw];
                    const in_t *wr = w0 + (kh * KW + kw) * C;
                    for (uint32_t co = 0; co < C; co++)
                        acc[co] += xv * (acc_t)wr[co];
                }
            }
            in_t *o = pa + ((oh + 1) * PW_ + ow + 1) * C;
            for (uint32_t co = 0; co < C; co++) o[co] = requant(acc[co], 10);
        }
    }
}

// Layer k's depthwise: this worker's rows of d from the padded buffer pad
static void depthwise(const sf_t *sf, const in_t *pad, const in_t *wd,
                      const acc_t *bd, in_t *d) {
    for (uint32_t oh = sf->core; oh < H; oh += sf->workers) {
        for (uint32_t ow = 0; ow < W; ow++) {
            for (uint32_t c = 0; c < C; c++) {
                acc_t s = bd[c];
                for (uint32_t kh = 0; kh < 3; kh++)
                    for (uint32_t kw = 0; kw < 3; kw++)
                        s += (acc_t)pad[((oh + kh) * PW_ + ow + kw) * C + c] *
                             (acc_t)wd[(kh * 3 + kw) * C + c];
                d[(oh * W + ow) * C + c] = requant(s, 9);
            }
        }
    }
}

// Layer k's pointwise: this worker's rows from d, into the padded buffer's
// interior (pad) or, for the fourth, into act
static void pointwise(const sf_t *sf, const in_t *d, const in_t *wp,
                      const acc_t *bp, in_t *pad, in_t *act) {
    acc_t acc[C];
    for (uint32_t oh = sf->core; oh < H; oh += sf->workers) {
        for (uint32_t ow = 0; ow < W; ow++) {
            const in_t *dp = d + (oh * W + ow) * C;
            for (uint32_t co = 0; co < C; co++) acc[co] = bp[co];
            for (uint32_t ci = 0; ci < C; ci++) {
                acc_t dv = dp[ci];
                const in_t *wr = wp + ci * C;
                for (uint32_t co = 0; co < C; co++)
                    acc[co] += dv * (acc_t)wr[co];
            }
            in_t *o = pad ? pad + ((oh + 1) * PW_ + ow + 1) * C
                          : act + (oh * W + ow) * C;
            for (uint32_t co = 0; co < C; co++) o[co] = requant(acc[co], 10);
        }
    }
}

int main() {
    sf_t sf = sf_init();
    acc_t *xl = (acc_t *)sf_l1(&sf, sizeof(x));
    in_t *w0l = (in_t *)sf_l1(&sf, sizeof(w0));
    acc_t *b0l = (acc_t *)sf_l1(&sf, sizeof(b0));
    in_t *wdl = (in_t *)sf_l1(&sf, sizeof(wd));
    acc_t *bdl = (acc_t *)sf_l1(&sf, sizeof(bd));
    in_t *wpl = (in_t *)sf_l1(&sf, sizeof(wp));
    acc_t *bpl = (acc_t *)sf_l1(&sf, sizeof(bp));
    in_t *wfl = (in_t *)sf_l1(&sf, sizeof(wf));
    acc_t *bfl = (acc_t *)sf_l1(&sf, sizeof(bf));
    in_t *pal = (in_t *)sf_l1(&sf, sizeof(pa));
    in_t *pbl = (in_t *)sf_l1(&sf, sizeof(pb));
    in_t *d = (in_t *)sf_l1(&sf, H * W * C);
    in_t *act = (in_t *)sf_l1(&sf, H * W * C);
    in_t *a9 = (in_t *)sf_l1(&sf, C);
    acc_t *outl = (acc_t *)sf_l1(&sf, sizeof(out));

    sf_section(&sf, SF_DMA_IN);
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(xl, x, sizeof(x));
        snrt_dma_start_1d(w0l, w0, sizeof(w0));
        snrt_dma_start_1d(b0l, b0, sizeof(b0));
        snrt_dma_start_1d(wdl, wd, sizeof(wd));
        snrt_dma_start_1d(bdl, bd, sizeof(bd));
        snrt_dma_start_1d(wpl, wp, sizeof(wp));
        snrt_dma_start_1d(bpl, bp, sizeof(bp));
        snrt_dma_start_1d(wfl, wf, sizeof(wf));
        snrt_dma_start_1d(bfl, bf, sizeof(bf));
        snrt_dma_start_1d(pal, pa, sizeof(pa));
        snrt_dma_start_1d(pbl, pb, sizeof(pb));
        snrt_dma_wait_all();
    }

    sf_section(&sf, SF_RUN);
    uint32_t t0 = sf_tic();
    int worker = sf_is_worker(&sf);
    if (worker) conv(&sf, xl, w0l, b0l, pal);
    for (uint32_t k = 0; k < 4; k++) {
        // every core: each layer reads all of the one before
        snrt_cluster_hw_barrier();
        in_t *in = (k % 2 == 0) ? pal : pbl;
        in_t *next = (k % 2 == 0) ? pbl : pal;
        if (worker) depthwise(&sf, in, wdl + k * 9 * C, bdl + k * C, d);
        snrt_cluster_hw_barrier();
        if (worker)
            pointwise(&sf, d, wpl + k * C * C, bpl + k * C, k < 3 ? next : 0,
                      act);
    }
    snrt_cluster_hw_barrier();
    if (worker) {
        for (uint32_t c = sf.core; c < C; c += sf.workers) {
            acc_t s = 0;
            for (uint32_t p = 0; p < H * W; p++) s += act[p * C + c];
            a9[c] = requant(s, 7);
        }
    }
    snrt_cluster_hw_barrier();
    if (worker) {
        for (uint32_t n = sf.core; n < N; n += sf.workers) {
            acc_t s = bfl[n];
            for (uint32_t c = 0; c < C; c++)
                s += (acc_t)wfl[n * C + c] * (acc_t)a9[c];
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
    int errors = sf_check(out, out_golden, N);
    sf_report(&sf, "ds_cnn", errors);
    return errors;
}
