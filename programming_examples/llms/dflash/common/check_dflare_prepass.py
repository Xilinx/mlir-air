# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""DFlare BF16/BFP prepass: stage gates, isolation, repeatability and timing."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from ml_dtypes import bfloat16

from common.bfp_reference import bfp_operand
from common.check_prepass import error_metrics
from common.context_reference import rmsnorm, rope
from common.prepass import BF16DFlareReference, BFPDFlarePrepass


def bf16_steps(a, b):
    a = np.asarray(a, np.float32).astype(bfloat16).view(np.int16).astype(np.int32)
    b = np.asarray(b, np.float32).astype(bfloat16).view(np.int16).astype(np.int32)
    return int(np.abs(a - b).max(initial=0))


def main(weights_class):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(status="starting", passed=False, cases=[])

    def save():
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    save()
    reference = BF16DFlareReference(weights_class())
    device = BFPDFlarePrepass(args.artifacts, reference)
    device.warmup()
    kv_bfp = [bfp_operand(w) for w in reference.kv_weights]
    L = reference.layers

    def checked_stages(x, positions):
        actual = device.chunk(x, positions, capture=True)
        raw = device.last_raw["raw_kv"].reshape(len(positions), L, 2048)
        normalized = rmsnorm(
            reference.fused(x), reference.hidden_norm, reference.eps
        ).astype(bfloat16)
        kv_expected = np.stack(
            [bfp_operand(actual[0][l]) @ kv_bfp[l].T for l in range(L)], axis=1
        )
        keys = np.stack(
            [
                rope(
                    rmsnorm(
                        raw[:, l, :1024].reshape(-1, 8, 128),
                        reference.k_norm[l],
                        reference.eps,
                    ),
                    positions,
                    reference.theta,
                ).reshape(-1, 1024)
                for l in range(L)
            ]
        )
        stages = {
            "feature": error_metrics(actual[0], normalized),
            "feature_max_bf16_steps": bf16_steps(actual[0], normalized),
            "kv_bfp": error_metrics(raw, kv_expected),
            "key_norm_rope": error_metrics(actual[1], keys),
        }
        assert stages["feature_max_bf16_steps"] <= 2, stages
        for name in ("kv_bfp", "key_norm_rope"):
            assert (
                stages[name]["relative_l2"] < 2e-5 and stages[name]["scaled_max"] < 2e-5
            ), (name, stages)
        assert np.array_equal(actual[2], raw[:, :, 1024:].transpose(1, 0, 2))
        return actual, stages

    width = device.feature_width
    rng = np.random.default_rng(20261127)
    # Deeper taps are larger, as target residual streams grow with depth.
    depth = np.repeat(np.geomspace(0.5, 20, reference.taps), reference.hidden_size)
    inputs = [
        ("random", (rng.normal(size=(8, width)) * depth).astype(np.float32)),
        (
            "row_scales",
            (rng.normal(size=(8, width)) * np.geomspace(0.01, 100, 8)[:, None]).astype(
                np.float32
            ),
        ),
        ("identical", np.repeat(rng.normal(size=(1, width)) * depth, 8, axis=0)),
        ("zeros", np.zeros((8, width), np.float32)),
    ]
    try:
        for name, x in inputs:
            for n in range(1, 9):
                positions = np.arange(n) + (0 if name == "random" else 2051)
                actual, stages = checked_stages(x[:n], positions)
                expected = reference.run(x[:n], positions)
                errors = {
                    key: error_metrics(a, b)
                    for key, a, b in zip(("features", "k", "v"), actual, expected)
                }
                repeated = device.run(x[:n], positions)
                exact = all(np.array_equal(a, b) for a, b in zip(actual, repeated))
                full = device.run(x, np.arange(8) + int(positions[0]))
                isolated = all(
                    np.array_equal(a, b[:, :n]) for a, b in zip(actual, full)
                )
                row = dict(
                    input=name,
                    rows=n,
                    errors=errors,
                    stages=stages,
                    repeat_exact=exact,
                    padding_exact=isolated,
                )
                result["cases"].append(row)
                save()
                print(
                    name,
                    n,
                    "feature steps",
                    stages["feature_max_bf16_steps"],
                    "kv rel",
                    f"{stages['kv_bfp']['relative_l2']:.1e}",
                    "vs bf16 k/v rel",
                    f"{errors['k']['relative_l2']:.1e}/{errors['v']['relative_l2']:.1e}",
                    flush=True,
                )
                assert exact and isolated, row
        timings = []
        for n in (1, 8):
            x = inputs[0][1][:n]
            ms = []
            for _ in range(args.repeats):
                device.run(x, np.arange(n))
                ms.append(device.last_calls[0]["dispatch_ms"])
            timings.append(dict(rows=n, dispatch_ms_median=float(np.median(ms))))
        result["timings"] = timings
        print("timings", timings)
        result.update(status="passed", passed=True)
    except BaseException as error:
        result.update(status="failed", error=repr(error))
        raise
    finally:
        save()
