// Copyright 2026 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

// gray_blur_threshold on the Snitch cores: forge's uint8 image pipeline, an
// RGB image of ROWS x COLS to a black-and-white image of its interior. Four
// passes, every array stored row by row in L1, each sum at uint16 (acc_t):
//
//   y = (77 R + 150 G + 29 B) >> 8                    ROWS x COLS
//   x = (y[i][j] + 2 y[i][j + 1] + y[i][j + 2]) >> 2  ROWS x (COLS-2)
//   v = (x[i][j] + 2 x[i + 1][j] + x[i + 2][j]) >> 2  (ROWS-2) x (COLS-2)
//   T = 255 where v >= t (at int16), else 0           (ROWS-2) x (COLS-2)
//
// y, x and v are uint8, as the kernel stores them. The run section holds the
// four passes, with a barrier of every core between them, as each pass reads
// its neighbours' rows of the one before:
//
// - worker c takes the rows c, c + P, ... of each pass's output, each from
//   sf_stagger's column round to it.
//
// A worker's compute cycles hold the four passes and its waits at the
// barriers.

#include "snitch_forge.h"

#define SF_XCOLS (SF_COLS - 2)
#define SF_VROWS (SF_ROWS - 2)

static inline in_t sf_gray_px(in_t r, in_t g, in_t b) {
    acc_t s = 77 * (acc_t)r + 150 * (acc_t)g + 29 * (acc_t)b;
    return (in_t)(s >> 8);
}

// This worker's rows of y, the grayscale
static inline void sf_gray(const sf_t *sf, const in_t *r, const in_t *g,
                           const in_t *b, in_t *y) {
    uint32_t start = sf_stagger(sf, SF_COLS);
    for (uint32_t i = sf->core; i < SF_ROWS; i += sf->workers) {
        uint32_t row = i * SF_COLS;
        for (uint32_t k = row + start; k < row + SF_COLS; k++)
            y[k] = sf_gray_px(r[k], g[k], b[k]);
        for (uint32_t k = row; k < row + start; k++)
            y[k] = sf_gray_px(r[k], g[k], b[k]);
    }
}

// One blur tap set, (a + 2 b + c) >> 2 at uint16
static inline in_t sf_blur_px(in_t a, in_t b, in_t c) {
    return (in_t)((acc_t)(a + 2 * (acc_t)b + c) >> 2);
}

// This worker's rows of x, the blur along the rows
static inline void sf_blur_rows(const sf_t *sf, const in_t *y, in_t *x) {
    uint32_t start = sf_stagger(sf, SF_XCOLS);
    for (uint32_t i = sf->core; i < SF_ROWS; i += sf->workers) {
        const in_t *yr = y + i * SF_COLS;
        in_t *xr = x + i * SF_XCOLS;
        for (uint32_t j = start; j < SF_XCOLS; j++)
            xr[j] = sf_blur_px(yr[j], yr[j + 1], yr[j + 2]);
        for (uint32_t j = 0; j < start; j++)
            xr[j] = sf_blur_px(yr[j], yr[j + 1], yr[j + 2]);
    }
}

// This worker's rows of v, the blur down the columns
static inline void sf_blur_cols(const sf_t *sf, const in_t *x, in_t *v) {
    uint32_t start = sf_stagger(sf, SF_XCOLS);
    for (uint32_t i = sf->core; i < SF_VROWS; i += sf->workers) {
        const in_t *x0 = x + i * SF_XCOLS;
        const in_t *x1 = x0 + SF_XCOLS;
        const in_t *x2 = x1 + SF_XCOLS;
        in_t *vr = v + i * SF_XCOLS;
        for (uint32_t j = start; j < SF_XCOLS; j++)
            vr[j] = sf_blur_px(x0[j], x1[j], x2[j]);
        for (uint32_t j = 0; j < start; j++)
            vr[j] = sf_blur_px(x0[j], x1[j], x2[j]);
    }
}

// NB: the kernel's compare at int16, 255 * min(max(v - t + 1, 0), 1)
static inline in_t sf_threshold_px(in_t v, int16_t th) {
    int16_t d = (int16_t)((int16_t)v - th + 1);
    d = d < 0 ? 0 : (d > 1 ? 1 : d);
    return (in_t)(255 * d);
}

// This worker's rows of T, the threshold of v at th
static inline void sf_threshold(const sf_t *sf, const in_t *v, int16_t th,
                                in_t *out_l1) {
    uint32_t start = sf_stagger(sf, SF_XCOLS);
    for (uint32_t i = sf->core; i < SF_VROWS; i += sf->workers) {
        const in_t *vr = v + i * SF_XCOLS;
        in_t *tr = out_l1 + i * SF_XCOLS;
        for (uint32_t j = start; j < SF_XCOLS; j++)
            tr[j] = sf_threshold_px(vr[j], th);
        for (uint32_t j = 0; j < start; j++) tr[j] = sf_threshold_px(vr[j], th);
    }
}

// The outputs in L2 (written by the DMA) that differ from their golden: as
// sf_check, at T's uint8
static inline int sf_check_in(const in_t *got, const in_t *golden, uint32_t n) {
    int errors = 0;
    uint32_t first = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (((volatile const in_t *)got)[i] != golden[i]) {
            if (errors == 0) first = i;
            errors++;
        }
    }
    if (errors) SF_PRINTF("snitch-forge first error at %u\n", first);
    return errors;
}

int main() {
    sf_t sf = sf_init();
    in_t *rl = (in_t *)sf_l1(&sf, sizeof(R));
    in_t *gl = (in_t *)sf_l1(&sf, sizeof(G));
    in_t *bl = (in_t *)sf_l1(&sf, sizeof(B));
    in_t *y = (in_t *)sf_l1(&sf, SF_ROWS * SF_COLS * sizeof(in_t));
    in_t *x = (in_t *)sf_l1(&sf, SF_ROWS * SF_XCOLS * sizeof(in_t));
    in_t *v = (in_t *)sf_l1(&sf, SF_VROWS * SF_XCOLS * sizeof(in_t));
    in_t *outl = (in_t *)sf_l1(&sf, sizeof(out));

    sf_section(&sf, SF_DMA_IN);
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(rl, R, sizeof(R));
        snrt_dma_start_1d(gl, G, sizeof(G));
        snrt_dma_start_1d(bl, B, sizeof(B));
        snrt_dma_wait_all();
    }

    sf_section(&sf, SF_RUN);
    uint32_t t0 = sf_tic();
    if (sf_is_worker(&sf)) sf_gray(&sf, rl, gl, bl, y);
    // every core: each blur reads its neighbours' rows of the pass before
    snrt_cluster_hw_barrier();
    if (sf_is_worker(&sf)) sf_blur_rows(&sf, y, x);
    snrt_cluster_hw_barrier();
    if (sf_is_worker(&sf)) sf_blur_cols(&sf, x, v);
    snrt_cluster_hw_barrier();
    if (sf_is_worker(&sf)) {
        sf_threshold(&sf, v, t, outl);
        sf_toc(&sf, t0);
    }

    sf_section(&sf, SF_DMA_OUT);
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(out, outl, sizeof(out));
        snrt_dma_wait_all();
    }

    sf_section(&sf, SF_CHECK);
    if (sf.core != 0) return 0;
    int errors = sf_check_in(out, out_golden, SF_VROWS * SF_XCOLS);
    sf_report(&sf, "gray_blur_threshold", errors);
    return errors;
}
