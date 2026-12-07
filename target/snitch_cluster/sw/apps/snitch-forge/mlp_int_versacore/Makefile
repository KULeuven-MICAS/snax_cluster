# Copyright 2026 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

# Builds for a VersaCore cluster with the requant on D (cfg/snax_versacore_mlp_cluster.hjson):
# the movers' CSR numbers come from the header rtl-gen writes into sw/snax/versacore-forge.

KERNEL = mlp_int_versacore

include ./data/Makefile
include ../Makefile

# data.h also follows mlp_int's draws, the model of a job and the cluster file
$(DATA_H): $(SF_DIR)/mlp_int/data/datagen.py $(SF_DIR)/versacore_forge.py $(CFG)

INCDIRS += $(realpath $(SF_DIR)/../../snax/versacore-forge/include)

include ../../common.mk

$(DEP): $(DATA_H)
