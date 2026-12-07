# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

L ?= 32
D ?= 64
F ?= 256
SEED ?= 42
RANGE ?= full

DATA_DIR := $(dir $(realpath $(lastword $(MAKEFILE_LIST))))
DATAGEN_PY = $(DATA_DIR)/datagen.py
DATA_H = $(DATA_DIR)/data.h
DATA_ARGS = --l $(L) --d $(D) --f $(F) --type int8 --seed $(SEED)
