# Copyright 2023 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Luca Colagrande <colluca@iis.ee.ethz.ch>

SUBDIRS  = lto
SUBDIRS += nop
# Tests below don't work with the generic runtime
ifneq ($(filter $(SELECT_RUNTIME),rtl banshee),)
SUBDIRS += blas/axpy
SUBDIRS += blas/gemm
SUBDIRS += dnn/batchnorm
SUBDIRS += dnn/conv2d
SUBDIRS += dnn/fusedconv
SUBDIRS += dnn/gelu
SUBDIRS += dnn/gemm
SUBDIRS += dnn/layernorm
SUBDIRS += dnn/linear
SUBDIRS += dnn/maxpool
SUBDIRS += dnn/softmax
endif
SUBDIRS += montecarlo/pi_estimation
SUBDIRS += snax-mac
SUBDIRS += snax-mac-simple/untiled
SUBDIRS += snax-mac-simple/tiled
ifeq ($(CFG_OVERRIDE), cfg/snax_alu_cluster.hjson)
SUBDIRS += snax-alu
endif
ifeq ($(CFG_OVERRIDE), cfg/snax_alu_cluster_old.hjson)
SUBDIRS += snax-alu
endif
ifeq ($(CFG_OVERRIDE), cfg/snax_KUL_cluster.hjson)
SUBDIRS += snax-xdma-byte-mask
SUBDIRS += snax-xdma-memset
SUBDIRS += snax-xdma-reshape-comparison
SUBDIRS += snax-xdma-transpose
SUBDIRS += snax-xdma-elementwise-add
SUBDIRS += snitch-forge/mlp_int_gemmx
SUBDIRS += snitch-forge/ds_cnn_gemmx
SUBDIRS += snitch-forge/encoder_int_gemmx
SUBDIRS += snax-gemmx-matmul
endif
# The FP16 SIMD apps below need the StreamMap / StreamReduce / StreamElementwise /
# Fp16ToInt8 reader extensions, which only cfg/snax_xdma_cluster.hjson builds --
# they do not compile against the plain KUL cluster above.
ifeq ($(CFG_OVERRIDE), cfg/snax_xdma_cluster.hjson)
SUBDIRS += snax-xdma-byte-mask
SUBDIRS += snax-xdma-memset
SUBDIRS += snax-xdma-reshape-comparison
SUBDIRS += snax-xdma-transpose
SUBDIRS += snax-xdma-elementwise-add
SUBDIRS += snax-xdma-softmax
SUBDIRS += snax-xdma-rmsnorm
SUBDIRS += snax-xdma-silu
SUBDIRS += snax-xdma-swiglu
SUBDIRS += snax-xdma-rope
SUBDIRS += snax-xdma-reduce-multirow
SUBDIRS += snax-xdma-rmsnorm-multirow
SUBDIRS += snax-xdma-rmsnorm-fold
SUBDIRS += snax-xdma-softmax-multirow
SUBDIRS += snax-xdma-softmax-fold
endif
ifeq ($(CFG_OVERRIDE), cfg/snax_compiler_test_cluster.hjson)
SUBDIRS += snax-xdma-memset
SUBDIRS += snax-xdma-maxpool
SUBDIRS += snax-xdma-transpose
SUBDIRS += snax-xdma-reshape-comparison
SUBDIRS += snax-xdma-elementwise-add
SUBDIRS += snax-xdma-rescale-down
SUBDIRS += snax-xdma-rescale-up
SUBDIRS += snax-xdma-avgpool
endif
ifeq ($(CFG_OVERRIDE), cfg/snax_versacore_mlp_cluster.hjson)
SUBDIRS += snitch-forge/mlp_int_versacore
endif
ifeq ($(CFG_OVERRIDE), cfg/snax_versacore_kws_cluster.hjson)
SUBDIRS += snitch-forge/ds_cnn_versacore
endif
ifeq ($(CFG_OVERRIDE), cfg/snax_versacore_encoder_cluster.hjson)
SUBDIRS += snitch-forge/encoder_int_versacore
endif
ifeq ($(CFG_OVERRIDE), cfg/snax_versacore_to_cluster.hjson)
SUBDIRS += snax-versacore-to-matmul
SUBDIRS += snax-versacore-to-matmul-profile
SUBDIRS += snax-xdma-memset
SUBDIRS += snax-xdma-transpose
SUBDIRS += snax-xdma-reshape-comparison
endif
ifeq ($(CFG_OVERRIDE), cfg/snax_versacore_to_simd_cluster.hjson)
SUBDIRS += snax-versacore-to-matmul
SUBDIRS += snax-versacore-to-matmul-profile
SUBDIRS += snax-xdma-memset
SUBDIRS += snax-xdma-transpose
SUBDIRS += snax-xdma-reshape-comparison
SUBDIRS += snax-xdma-elementwise-add
SUBDIRS += snax-xdma-reduce-multirow
SUBDIRS += snax-xdma-rmsnorm-multirow
endif
ifeq ($(CFG_OVERRIDE), cfg/snax_versacore_to_256KB_cluster.hjson)
SUBDIRS += snax-versacore-to-matmul
SUBDIRS += snax-versacore-to-matmul-profile
SUBDIRS += snax-xdma-memset
SUBDIRS += snax-xdma-transpose
SUBDIRS += snax-xdma-reshape-comparison
endif
ifeq ($(CFG_OVERRIDE), cfg/snax_versacore_to_256KB_simd_cluster.hjson)
SUBDIRS += snax-versacore-to-matmul
SUBDIRS += snax-versacore-to-matmul-profile
SUBDIRS += snax-xdma-memset
SUBDIRS += snax-xdma-transpose
SUBDIRS += snax-xdma-reshape-comparison
SUBDIRS += snax-xdma-elementwise-add
SUBDIRS += snax-xdma-reduce-multirow
SUBDIRS += snax-xdma-rmsnorm-multirow
endif
ifeq ($(CFG_OVERRIDE), cfg/snax_versacore_dse_cluster.hjson)
SUBDIRS += snax-versacore-dse-matmul-profile
endif
SUBDIRS += snax-multi-cluster-playground
# A snax-forge fixture carries its program (main.c, data.h, include/)
ifneq ($(filter cfg/snax_forge/%,$(CFG_OVERRIDE)),)
SUBDIRS += snax-forge
endif
# The Snitch-only programs: forge's kernels in plain C on the cores, no accelerator
ifneq ($(filter cfg/snax_snitch_cluster_1.hjson cfg/snax_snitch_cluster_5.hjson cfg/snax_snitch_cluster_9.hjson,$(CFG_OVERRIDE)),)
SUBDIRS += snitch-forge/vecadd
SUBDIRS += snitch-forge/vecmul
SUBDIRS += snitch-forge/vsum
SUBDIRS += snitch-forge/dot
SUBDIRS += snitch-forge/relu
SUBDIRS += snitch-forge/axpy
SUBDIRS += snitch-forge/rowsum
SUBDIRS += snitch-forge/matvec
SUBDIRS += snitch-forge/matadd
SUBDIRS += snitch-forge/mvt
SUBDIRS += snitch-forge/atax
SUBDIRS += snitch-forge/bicg
SUBDIRS += snitch-forge/gesummv
SUBDIRS += snitch-forge/dma_transpose
SUBDIRS += snitch-forge/mlp_int
SUBDIRS += snitch-forge/ds_cnn
SUBDIRS += snitch-forge/gray_blur_threshold
endif
ifeq ($(CFG_OVERRIDE), cfg/snax_hypercorex_cluster.hjson)
SUBDIRS += snax-hypercorex/test-csr
SUBDIRS += snax-hypercorex/char-recog
SUBDIRS += snax-hypercorex/high-dim-bind
SUBDIRS += snax-hypercorex/am-search
SUBDIRS += snax-hypercorex/isolet-recog
SUBDIRS += snax-hypercorex/isolet-recog-long
SUBDIRS += snax-hypercorex/ucihar-recog
SUBDIRS += snax-hypercorex/ucihar-recog-long
SUBDIRS += snax-hypercorex/digit-recog
SUBDIRS += snax-hypercorex/digit-recog-long
SUBDIRS += snax-hypercorex/dna-recog
SUBDIRS += snax-hypercorex/dna-recog-long
SUBDIRS += snax-hypercorex/lang-recog
SUBDIRS += snax-hypercorex/lang-recog-long
SUBDIRS += snax-hypercorex/vec-compress
endif


.PHONY: all clean $(SUBDIRS)

all: $(SUBDIRS)

$(SUBDIRS):
	$(MAKE) -C $@ $(TARGET)
