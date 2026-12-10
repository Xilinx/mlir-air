# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Qwen4-35B-A3B's LM head (Qwen3.6's, the shared one): the Q8_0 vocabulary
# projection. Qwen4 has no final norm: the decode sets the norm weight to rms(x).
import argparse
import sys
import types
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kernel_tests"))
# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[1])
]

import common  # noqa: E402
import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402
from air_examples.llms.shared.decode import lm_head as LH  # noqa: E402

# a check's bound on the relative L2 error
TOL = 0.015

D, VOCAB = W.D, W.VOCAB
NCOL, NROW, RB, BB, KB = LH.NCOL, LH.NROW, LH.RB, LH.BB, D // 256
rounds = LH.rounds
ROUNDS = rounds(VOCAB)


def build_module(rows=1, vocab=VOCAB):
    return LH.build_module(D, vocab, rows)


def pack_weights(w, vocab=VOCAB):
    return LH.pack_weights(w.raw("lm_head.weight"), D, vocab)


def unpack_logits(y, rows=1, vocab=VOCAB):
    return LH.unpack_logits(y, vocab, rows)


def compile_lm_head(rows=1, vocab=VOCAB):
    return LH.compile_lm_head(common.compile_kernel, D, vocab, rows)
