# Copyright (C) 2027, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""A MoE prefill's continuation (MoEPrefill.prefill(ids, past)) against a prefill of the whole prompt, on NPU2:
python3 check_continuation.py MODEL BUILD_DIR, MODEL a model directory of llms/ (qwen3_coder_30b_a3b_q4k,
hy_memory_30b_a3b_q4nx), BUILD_DIR its fused_build.py build. The returned rows past on and every layer's K and V
(kv_rows) must be the whole prompt's bit for bit: past aligned and not to the 128-row chunks, a recomputed tail
shorter than 32 rows (the router's short batches), and successive continuations; and an attn_o prompt continued
from its own K and V. Prints PASS or FAIL.
"""

import sys
import types
from pathlib import Path

import numpy as np

LLMS = Path(__file__).resolve().parents[2]
MODELS = {
    "qwen3_coder_30b_a3b_q4k": ("Q3CPrefill", "Qwen3CoderQ4k"),
    "hy_memory_30b_a3b_q4nx": ("HyPrefill", "HyMemoryQ4nx"),
}


def load(model, build_dir):
    sys.path.insert(0, str(LLMS / model))
    sys.modules.setdefault(
        "air_examples", types.ModuleType("air_examples")
    ).__path__ = [str(LLMS.parent)]
    import prefill as P

    cls, weights = MODELS[model]
    return getattr(P, cls)(Path(build_dir), getattr(P.W, weights)())


def kv(pf):
    return [(np.array(k), np.array(v)) for k, v in pf.kv_rows()]


def same_kv(a, b):
    return len(a) == len(b) and all(
        np.array_equal(ka, kb) and np.array_equal(va, vb)
        for (ka, va), (kb, vb) in zip(a, b)
    )


def main(model, build_dir):
    pf = load(model, build_dir)
    ids = [1000 + 13 * i % 20000 for i in range(2070)]
    ok = True

    def check(name, steps, n):
        """steps: (tokens, past) prefills in turn; the last one's rows against the whole prompt's ids[:n]."""
        nonlocal ok
        x = pf.prefill(ids[:n]).copy()
        want = kv(pf)
        for t, past in steps:
            y = pf.prefill(ids[:t], past)
        past = steps[-1][1]
        good = (
            y.shape[0] == n - past
            and np.array_equal(y, x[past:])
            and same_kv(kv(pf), want)
        )
        ok &= good
        print(f"{model} {name}: {'bit-exact' if good else 'DIFFERS'}", flush=True)

    for past in (1, 128, 129, 999):
        check(f"1000 tokens from past {past}", [(past, 0), (1000, past)], 1000)
    # rows [2048, 2070) recomputed: a 22-row batch for the router
    check("2070 tokens from past 2060", [(2060, 0), (2070, 2060)], 2070)
    check("1000 tokens in three prefills", [(500, 0), (900, 500), (1000, 900)], 1000)
    # an attn_o prompt continued from its own rows: its K and V of the kept chunks as attn_o gave them, the rows past
    # them on the chunks, so against the attn_o whole prompt only close
    assert pf.attn_o.bucket(1400) is not None, "attn_o takes 1025 to 2048 tokens"
    pf.prefill(ids[:1400])
    held = kv(pf)
    y = pf.prefill(ids[:1500], 1400)
    keep = 1400 // 128 * 128
    kept = all(
        np.array_equal(k[:keep], kh[:keep]) and np.array_equal(v[:keep], vh[:keep])
        for (k, v), (kh, vh) in zip(kv(pf), held)
    )
    z = pf.prefill(ids[:1500])[-1]
    cos = float(np.dot(y[-1], z) / np.linalg.norm(y[-1]) / np.linalg.norm(z))
    good = y.shape[0] == 100 and kept and cos > 0.98
    ok &= good
    print(
        f"{model} 1500 tokens from an attn_o prompt of 1400: "
        f"{'ok' if good else 'DIFFERS'} (kept K / V {'equal' if kept else 'differ'}, last row cos {cos:.5f} against "
        "the attn_o whole prompt)",
        flush=True,
    )
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
