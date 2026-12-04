# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

KERNEL = ds_cnn

include ./data/Makefile
include ../Makefile
include ../../common.mk

# The bias seeds (acc[co] = b[co]) are copy loops, which clang turns into memcpy calls, and the
# runtime has no memcpy
RISCV_CFLAGS += -fno-builtin-memcpy

$(DEP): $(DATA_H)
