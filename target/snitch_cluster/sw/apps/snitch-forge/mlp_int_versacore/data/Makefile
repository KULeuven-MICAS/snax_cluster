# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# The defaults, each overridable on the command line; the layers' sizes D0 (the input) to D3
# (the logits), TYPE i8 only, SEED an integer or random. data.h is laid out for the VersaCore
# of the cluster file CFG_OVERRIDE names (its absolute path, CFG, below).
D0   ?= 256
D1   ?= 256
D2   ?= 128
D3   ?= 16
TYPE ?= i8
SEED ?= 42

MK_DIR   := $(dir $(realpath $(lastword $(MAKEFILE_LIST))))
DATA_DIR := $(realpath $(MK_DIR))

CFG ?= $(realpath $(DATA_DIR)/../../../../..)/$(CFG_OVERRIDE)

DATAGEN_PY = $(DATA_DIR)/datagen.py
DATA_H     = $(DATA_DIR)/data.h
DATA_ARGS  = --cfg $(CFG) --d0 $(D0) --d1 $(D1) --d2 $(D2) --d3 $(D3) --type $(TYPE) --seed $(SEED)
