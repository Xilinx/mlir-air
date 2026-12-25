# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""B8/B16 full outputs and state gate, one model resident and bounded KV scratch.

Peer runs use separate processes and compare hashes covering every output word.
"""

import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
from common.checks import sha, write
from common.model import DFlashModel


def digest(a):
    h = hashlib.sha256()
    a = np.asarray(a)
    if a.ndim < 2:
        h.update(np.ascontiguousarray(a).view(np.uint8))
    else:
        for row in a:
            h.update(np.ascontiguousarray(row).view(np.uint8))
    return h.hexdigest()


def decoder(model: DFlashModel, target_weights, artifact, role):
    if role == "target":
        return model.target_decoder(artifact, stream_weights=True)
    return model.target_decoder(
        artifact,
        packed_cache=model.default_draft_cache(),
        model_weights=model.draft_weights(
            target_weights(), snapshot=model.default_draft_snapshot()
        ),
        stream_weights=True,
    )


def check(a, model: DFlashModel, target_weights):
    assert not a.output.exists()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    r = dict(
        passed=False,
        status="loading",
        cases=[],
        source_sha256=sha(__file__),
        artifact_sha256=sha(a.artifact / "manifest.json"),
    )

    def save():
        write(a.output, r)

    save()
    try:
        print(json.dumps(dict(phase="load", artifact=str(a.artifact))), flush=True)
        m = decoder(model, target_weights, a.artifact, a.role)
        assert m.batch in (8, 16, 24)
        r["block_size"] = m.batch
        state = np.frombuffer(m.bo["kv"].map(), np.uint16).reshape(m.kv_shape)
        # Seeds and state hashes use the two-group layout (regions of 512),
        # whatever the device layout, so that layouts compare bit for bit.
        _, regions, capacity, width = m.kv_shape
        assert (regions // 2) * width == 1024
        split = 512 // width  # device regions per canonical one

        def canonical(kv):
            if split == 1:
                return kv
            lead = kv.shape[:-3]
            x = kv.reshape(*lead, 2, 2, split, kv.shape[-2], width)
            x = np.moveaxis(x, -3, -2)  # [kv, group, position, part, width]
            return x.reshape(*lead, 4, kv.shape[-2], split * width)

        def native(slab):
            if split == 1:
                return slab
            x = slab.reshape(2, 2, capacity, split, width)
            return np.ascontiguousarray(np.moveaxis(x, 3, 2)).reshape(
                regions, capacity, width
            )

        ids = np.array(
            [
                47,
                2698,
                374,
                279,
                6864,
                315,
                9822,
                30,
                817,
                13,
                123,
                42,
                220,
                147,
                812,
                29,
                576,
                3555,
                11,
                1246,
                279,
                1879,
                2924,
                77,
            ]
        )[: m.batch]
        for p in a.prefixes or [0, 7, 16, 64, 1024, m.capacity - m.batch]:
            if not 0 <= p <= m.capacity - m.batch:
                raise ValueError("Prefix exceeds full-block capacity")
            checks = {}
            row = dict(prefix=p, checks=checks, call_hashes={})
            r["cases"].append(row)

            def seed(future=4):
                rng = np.random.default_rng(941 + p)
                slab = np.empty((4, capacity, 512), np.uint16)
                for layer in range(m.layers):
                    slab.fill(np.asarray(future, bfloat16).view(np.uint16))
                    slab[:, :p] = (
                        rng.normal(0, 0.25, slab[:, :p].shape)
                        .astype(bfloat16)
                        .view(np.uint16)
                    )
                    m.bo["kv"].write(
                        native(slab).reshape(-1).view(np.int16), layer * slab.nbytes
                    )
                m.bo["kv"].sync(m.TO)

            def call(tokens, kind, future=4):
                r.update(status="running", current=dict(prefix=p, kind=kind))
                save()
                seed(future)
                prefix_before = digest(state[:, :, :p])
                tail_before = digest(state[:, :, p + m.batch :])
                for name in ("x", "y"):
                    m.bo[name].write(
                        np.full(m.n[name], 0x7FC1, np.uint16).view(np.int16), 0
                    )
                    m.bo[name].sync(m.TO)
                v = m.verify(tokens, p)
                hidden = m.hidden()
                m.bo["kv"].sync(m.FROM)
                assert (
                    np.isfinite(v.logits).all()
                    and np.isfinite(hidden.view(bfloat16).astype(np.float32)).all()
                )
                checks[kind + "_prefix_unchanged"] = (
                    digest(state[:, :, :p]) == prefix_before
                )
                checks[kind + "_tail_unchanged"] = (
                    digest(state[:, :, p + m.batch :]) == tail_before
                )
                hashes = [digest(v.logits), digest(hidden), digest(canonical(state))]
                row["call_hashes"][kind] = hashes
                return v.logits, hidden, hashes, digest(state[:, :, : p + m.batch])

            ref = call(ids, "first")
            for rep in range(2):
                other = call(ids, f"repeat{rep}")
                checks[f"repeat{rep}_exact"] = ref[2] == other[2]
            other = call(ids, "future", -8)
            checks["future_invisible"] = (
                ref[2][:2] == other[2][:2] and ref[3] == other[3]
            )
            altered = ids.copy()
            altered[-1] = 13
            other = call(altered, "last_row")
            if a.role == "target":
                checks[f"causal_rows0to{m.batch - 2}_exact"] = np.array_equal(
                    other[0][: m.batch - 1], ref[0][: m.batch - 1]
                ) and np.array_equal(
                    other[1][:, : m.batch - 1], ref[1][:, : m.batch - 1]
                )
                if m.batch == 16:
                    changed = ids.copy()
                    changed[8] = 13
                    boundary = call(changed, "wave_boundary")
                    checks["causal_first_wave_exact"] = np.array_equal(
                        boundary[0][:8], ref[0][:8]
                    ) and np.array_equal(boundary[1][:, :8], ref[1][:, :8])
                    checks["second_wave_input_observed"] = not np.array_equal(
                        boundary[1][1, 8], ref[1][1, 8]
                    )
                # B24 attention runs four-row query tiles in turn.
                for edge in range(4, m.batch, 4) if m.batch == 24 else ():
                    changed = ids.copy()
                    changed[edge] = 13
                    boundary = call(changed, f"tile_boundary{edge}")
                    checks[f"causal_rows_before{edge}_exact"] = np.array_equal(
                        boundary[0][:edge], ref[0][:edge]
                    ) and np.array_equal(boundary[1][:, :edge], ref[1][:, :edge])
                    checks[f"row{edge}_input_observed"] = not np.array_equal(
                        boundary[1][1, edge], ref[1][1, edge]
                    )
            else:
                checks[f"row0_sees_row{m.batch - 1}"] = not np.array_equal(
                    other[1][1, 0], ref[1][1, 0]
                )
                rng = np.random.default_rng(20261008 + p)
                keys = (
                    rng.normal(0, 0.2, (m.layers, m.batch, 1024))
                    .astype(bfloat16)
                    .view(np.uint16)
                )
                vals = (
                    rng.normal(0, 0.2, (m.layers, m.batch, 1024))
                    .astype(bfloat16)
                    .view(np.uint16)
                )
                start = max(0, p - m.batch)
                seed()
                before = (
                    digest(state[:, :, :start]),
                    digest(state[:, :, start + m.batch :]),
                )
                m.append_context_kv(keys, vals, start)
                m.bo["kv"].sync(m.FROM)
                checks["injection_other_words_unchanged"] = before == (
                    digest(state[:, :, :start]),
                    digest(state[:, :, start + m.batch :]),
                )
                checks["injected_KV_exact"] = all(
                    np.array_equal(
                        state[:, off : off + 2, start : start + m.batch],
                        x.reshape(m.layers, m.batch, 2, 512).transpose(0, 2, 1, 3),
                    )
                    for off, x in ((0, keys), (2, vals))
                )
            row.update(
                checks={k: bool(v) for k, v in checks.items()},
                logits_elements=ref[0].size,
                hidden_elements=ref[1].size,
                kv_words=state.size,
                output_hashes=ref[2],
            )
            save()
            assert all(checks.values()), row
            print(
                json.dumps(dict(prefix=p, passed=True, checks=len(checks))),
                flush=True,
            )
        r.update(passed=True, status="passed")
        save()
    except BaseException as e:
        r.update(status="failed", error=repr(e))
        save()
        print(repr(e), flush=True)
        os._exit(1)


def main(model: DFlashModel, target_weights):
    """`target_weights` loads the target checkpoint the drafter shares."""
    p = argparse.ArgumentParser()
    for key in ("artifact", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--role", choices=("target", "drafter"), required=True)
    p.add_argument("--prefixes", type=int, nargs="+", default=None)
    check(p.parse_args(), model, target_weights)
