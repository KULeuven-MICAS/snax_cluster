# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# Builds for the KUL cluster only (cfg/snax_KUL_cluster.hjson): GeMMX's CSR helpers come from
# sw/snax/gemmx, which sw/Makefile builds for that cluster, with the headers rtl-gen writes.

KERNEL = mlp_int_gemmx

include ./data/Makefile
include ../Makefile

# data.h also follows mlp_int's draws
$(DATA_H): $(SF_DIR)/mlp_int/data/datagen.py

GEMMX_DIR := $(realpath $(SF_DIR)/../../snax/gemmx)
INCDIRS += $(GEMMX_DIR)/include
RISCV_LDFLAGS += $(GEMMX_DIR)/build/snax-gemmx-lib.o

include ../../common.mk

$(DEP): $(DATA_H)
