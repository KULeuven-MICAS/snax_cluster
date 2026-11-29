// Copyright 2026 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

// mlp_int on the Snitch cores: forge's int8 MLP at batch 1, three dense
// layers. Per layer the int32 sum z = b + W a, W stored row by row as
// (D_out, D_in); after layers 1 and 2, a = min(max(z >> 10, 0), 127) as int8,
// and layer 3's sums are the logits, out. The run section holds the three
// layers, with a barrier of every core between them, as every row of a layer
// needs all of the one before:
//
// - worker c takes the rows c, c + P, ... of each layer, each from
//   sf_stagger's column round to it, as matvec.
//
// A worker's compute cycles hold the three layers and its waits at the
// barriers.

#include "snitch_forge.h"

// This worker's rows of one layer: z = b + W a for W's rows c, c + P, ...
// (n_out rows of n_in). With aq, each requantized into it as int8; without,
// each kept as the int32 sum in z.
static inline void sf_layer(const sf_t *sf, const in_t *w, const acc_t *b,
                            const in_t *a, uint32_t n_out, uint32_t n_in,
                            in_t *aq, acc_t *z) {
    uint32_t start = sf_stagger(sf, n_in);
    for (uint32_t r = sf->core; r < n_out; r += sf->workers) {
        const in_t *row = w + r * n_in;
        acc_t s = b[r];
        for (uint32_t j = start; j < n_in; j++)
            s += (acc_t)row[j] * (acc_t)a[j];
        for (uint32_t j = 0; j < start; j++)
            s += (acc_t)row[j] * (acc_t)a[j];
        if (aq) {
            // NB: an arithmetic right shift of an int32 is the kernel's floor
            // division by 1024
            s >>= 10;
            aq[r] = (in_t)(s < 0 ? 0 : (s > 127 ? 127 : s));
        } else {
            z[r] = s;
        }
    }
}

int main() {
    sf_t sf = sf_init();
    in_t *xl = (in_t *)sf_l1(&sf, sizeof(x));
    in_t *w1 = (in_t *)sf_l1(&sf, sizeof(W1));
    in_t *w2 = (in_t *)sf_l1(&sf, sizeof(W2));
    in_t *w3 = (in_t *)sf_l1(&sf, sizeof(W3));
    acc_t *b1l = (acc_t *)sf_l1(&sf, sizeof(b1));
    acc_t *b2l = (acc_t *)sf_l1(&sf, sizeof(b2));
    acc_t *b3l = (acc_t *)sf_l1(&sf, sizeof(b3));
    in_t *a1 = (in_t *)sf_l1(&sf, SF_D1 * sizeof(in_t));
    in_t *a2 = (in_t *)sf_l1(&sf, SF_D2 * sizeof(in_t));
    acc_t *outl = (acc_t *)sf_l1(&sf, sizeof(out));

    sf_section(&sf, SF_DMA_IN);
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(xl, x, sizeof(x));
        snrt_dma_start_1d(w1, W1, sizeof(W1));
        snrt_dma_start_1d(w2, W2, sizeof(W2));
        snrt_dma_start_1d(w3, W3, sizeof(W3));
        snrt_dma_start_1d(b1l, b1, sizeof(b1));
        snrt_dma_start_1d(b2l, b2, sizeof(b2));
        snrt_dma_start_1d(b3l, b3, sizeof(b3));
        snrt_dma_wait_all();
    }

    sf_section(&sf, SF_RUN);
    uint32_t t0 = sf_tic();
    if (sf_is_worker(&sf)) sf_layer(&sf, w1, b1l, xl, SF_D1, SF_D0, a1, 0);
    // every core: each layer reads all of the one before
    snrt_cluster_hw_barrier();
    if (sf_is_worker(&sf)) sf_layer(&sf, w2, b2l, a1, SF_D2, SF_D1, a2, 0);
    snrt_cluster_hw_barrier();
    if (sf_is_worker(&sf)) {
        sf_layer(&sf, w3, b3l, a2, SF_D3, SF_D2, 0, outl);
        sf_toc(&sf, t0);
    }

    sf_section(&sf, SF_DMA_OUT);
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(out, outl, sizeof(out));
        snrt_dma_wait_all();
    }

    sf_section(&sf, SF_CHECK);
    if (sf.core != 0) return 0;
    int errors = sf_check(out, out_golden, SF_D3);
    sf_report(&sf, "mlp_int", errors);
    return errors;
}
