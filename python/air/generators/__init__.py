# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Generators of AIE2P microkernels as assembler functions, scheduled against llvm-aie's AIE2P scheduling model and
checked in a cycle simulator before they are written:

  g2           the bfp16 GEMM microkernel gemm_stripe (python -m air.generators.g2 --help); gemm_config.Config its
               GEMM's schedule
  fa           flash attention's bfp16 GEMMs (fa.gemm_gen) and vector sweeps (fa.sm_gen, laid out by fa.sm_mk)
  assemble     both assembled by Peano into objects (assemble_g2, assemble_fa)
"""
