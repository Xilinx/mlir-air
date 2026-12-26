# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Run one of Qwen3.6-35B-A3B's kernel tests on Qwen4's weights: the kernels
# Qwen4 takes unchanged (GDN prep and step, the output gates, router) checked
# on this bundle's tensors, with the test as Qwen3.6 has it. Qwen4's GDN gate is sigmoid(z) (output_gate_type), gate_sigmoid after
# dn_norm: gate.py checks both kernels. Qwen4 keeps gate.cc and gdn_prep.cc,
# built with -DDECODE_F32_ACT: their tests take --cc=-DDECODE_F32_ACT.
#
#   python q36_reuse.py <test> [its args]     e.g. q36_reuse.py router --layer 5
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q36_TESTS = HERE.parents[1] / "qwen36_35b_a3b_q4nx" / "kernel_tests"
# the test's own common.py and the Qwen4 reader in place of Qwen3.6's
sys.path[:0] = [str(Q36_TESTS), str(HERE.parent)]
import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402

W.Qwen36Q4nx = W.Qwen4Q4nx
sys.modules["qwen36_35b_a3b_q4nx_weights"] = W

REUSED = ("gdn_prep", "gdn_decode", "gate", "router")

if __name__ == "__main__":
    test = sys.argv[1]
    if test not in REUSED:
        raise SystemExit(
            f"{test}: not a Qwen3.6 test Qwen4 reuses ({', '.join(REUSED)})"
        )
    sys.argv = [str(Q36_TESTS / f"{test}.py"), *sys.argv[2:]]
    runpy.run_path(sys.argv[0], run_name="__main__")
