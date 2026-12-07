# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# The defaults, each overridable on the command line: snax-forge's encoder_int at full size, L tokens,
# D the width (4 heads of D / 4, a multiple of 32), F the FFN's width, TYPE i8 only, SEED an integer or
# random
L    ?= 32
D    ?= 64
F    ?= 256
TYPE ?= i8
SEED ?= 42

MK_DIR   := $(dir $(realpath $(lastword $(MAKEFILE_LIST))))
DATA_DIR := $(realpath $(MK_DIR))

DATAGEN_PY = $(DATA_DIR)/datagen.py
DATA_H     = $(DATA_DIR)/data.h
DATA_ARGS  = --l $(L) --d $(D) --f $(F) --type $(TYPE) --seed $(SEED)
