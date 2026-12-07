# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

KERNEL = encoder_int_versacore
include ./data/Makefile
include ../Makefile

# Keep comparison ELFs separate so switching schedules reuses the same RTL.
ARRAY_SHAPE ?= auto
ifneq ($(ARRAY_SHAPE),auto)
ifeq ($(ARRAY_SHAPE),0)
RISCV_CFLAGS += -DENCODER_WIDE_STAGES=0
else ifeq ($(ARRAY_SHAPE),1)
RISCV_CFLAGS += -DENCODER_WIDE_STAGES=255
else
$(error ARRAY_SHAPE must be auto, 0 or 1)
endif
APP := $(APP)_shape$(ARRAY_SHAPE)
endif

SNAX_DIR := $(realpath $(SF_DIR)/../../snax)
INCDIRS += $(SNAX_DIR)/versacore-forge/include $(SNAX_DIR)/xdma/include

include ../../common.mk
$(DEP): $(DATA_H)
