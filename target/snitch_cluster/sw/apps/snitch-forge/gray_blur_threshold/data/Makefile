# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# The defaults, each overridable on the command line; the image's ROWS and COLS, TYPE u8 only,
# SEED an integer or random
ROWS ?= 128
COLS ?= 128
TYPE ?= u8
SEED ?= 42

MK_DIR   := $(dir $(realpath $(lastword $(MAKEFILE_LIST))))
DATA_DIR := $(realpath $(MK_DIR))

DATAGEN_PY = $(DATA_DIR)/datagen.py
DATA_H     = $(DATA_DIR)/data.h
DATA_ARGS  = --rows $(ROWS) --cols $(COLS) --type $(TYPE) --seed $(SEED)
