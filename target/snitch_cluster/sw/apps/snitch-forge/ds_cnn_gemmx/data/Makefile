# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# The defaults, each overridable on the command line: ds_cnn's, H x W output pixels (W at most
# 7, a row and its right border in one 64-byte line), C channels (a multiple of 8), N classes, TYPE i8 only, SEED an
# integer or random
H    ?= 25
W    ?= 5
C    ?= 64
N    ?= 12
TYPE ?= i8
SEED ?= 42

MK_DIR   := $(dir $(realpath $(lastword $(MAKEFILE_LIST))))
DATA_DIR := $(realpath $(MK_DIR))

DATAGEN_PY = $(DATA_DIR)/datagen.py
DATA_H     = $(DATA_DIR)/data.h
DATA_ARGS  = --h $(H) --w $(W) --c $(C) --n $(N) --type $(TYPE) --seed $(SEED)
