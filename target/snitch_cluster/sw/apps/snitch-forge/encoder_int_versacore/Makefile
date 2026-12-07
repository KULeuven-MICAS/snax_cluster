# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

KERNEL = encoder_int_versacore
include ./data/Makefile
include ../Makefile

SNAX_DIR := $(realpath $(SF_DIR)/../../snax)
INCDIRS += $(SNAX_DIR)/versacore-forge/include $(SNAX_DIR)/xdma/include

include ../../common.mk
$(DEP): $(DATA_H)
