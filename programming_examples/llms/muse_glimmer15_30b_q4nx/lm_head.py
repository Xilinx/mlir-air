# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Muse Glimmer's LM head: the final RMS norm (a plain weight) and the Q4_K
# vocabulary projection on 32 cores, the shared head (shared/decode/lm_head.py,
# block=q4k), and a single-run check against the host reference. The device
# gives the projection z; the model's logits are softcap(z), on the host.
import argparse
import os
import sys
import tempfile
import types
from pathlib import Path

import filelock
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
import muse_glimmer15_30b_q4nx_weights as W  # noqa: E402
from air.backend.xrt import XRTBackend  # noqa: E402
from air_examples.llms.shared.decode import lm_head as LH  # noqa: E402
from air_examples.llms.shared.decode import q4k  # noqa: E402

# a check's bound on the relative L2 error (qwen38's)
TOL = 0.015

D, VOCAB = W.D, W.VOCAB
NCOL, NROW, RB = LH.NCOL, LH.NROW, LH.RB
ROUNDS = LH.rounds(VOCAB)


def build_module(vocab=VOCAB):
    return LH.build_module(D, vocab, 1, W.EPS, q4k)


def pack_weights(w, vocab=VOCAB):
    return LH.pack_weights(w.raw("lm_head.weight"), D, vocab, q4k)


def unpack_logits(y, vocab=VOCAB):
    return LH.unpack_logits(y, vocab)


def compile_lm_head(vocab=VOCAB):
    return LH.compile_lm_head(D, vocab, 1, W.EPS, q4k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument("--token", type=int, default=9338)
    a = ap.parse_args()
    if a.print_module_only:
        print(build_module())
        return 0
    w = W.MuseQ4nx()
    art = compile_lm_head()
    # a hidden row: the token's normed embedding
    xf = w.embed([a.token])[0]
    xf = xf / np.sqrt(np.mean(xf * xf) + W.EPS)
    x = xf.astype(bfloat16)
    nw = np.asarray(w.final_norm()).astype(bfloat16)
    y0 = np.zeros((NCOL, ROUNDS, NROW * RB), bfloat16)
    args = [x, nw, pack_weights(w), y0]
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        be = XRTBackend(instance_name="lm_head", output_format="elf")
        run = be.load(art)
        res = run(*args)
        be.unload()
    got = unpack_logits(res[3]).astype(np.float32)
    x32 = x.astype(np.float32)
    xn = x32 / np.sqrt(np.mean(x32 * x32) + W.EPS) * nw.astype(np.float32)
    xnb = xn.astype(bfloat16).astype(np.float32)
    want = np.concatenate(
        [w.lm_head_rows(r, min(r + 8192, VOCAB)) @ xnb for r in range(0, VOCAB, 8192)]
    )
    c, l2, e = common.compare(got, want)
    print(f"logits z: corr {c:.6f} rel L2 {l2:.2e} max rel err {e:.2e}")
    print(
        "top5 dev", np.argsort(-got)[:5].tolist(), "ref", np.argsort(-want)[:5].tolist()
    )
    ok = c > 0.9999 and l2 < TOL and np.argmax(got) == np.argmax(want)
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
