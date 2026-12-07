# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The drafter and its context prepass behind the shared DFlash interface.

The drafter runs on the NPU: its 8 layers as one dispatch
(drafter_npu_fused.py), then the target's vocabulary head as one dispatch on
all 32 cores (drafter_npu_head.py); prepare_draft.py packs its weights and
prepass.py is its context prepass, on the host. This module adapts it to
what common/speculative.DFlash calls; it uses only

  drafter_npu_fused.compile_fused(root, layers)    the body's program in root
  drafter_npu_head.compile_kernel, build_module    the head's program
  drafter_npu_head.pack_head(w)                    the head's packed weights
  prepare_draft.prepare(arch, out)                 the body's packed weights
  drafter_npu_head.Head32(w, dev, root=, cache=)   the head
  drafter_npu.make(IMPL, arch, w, head=, root=, cache=, dev=), the drafter:
      .reset()                           empty the context
      .add_context(taps, positions)      taps [tap][n, hidden] of committed
                                         rows at positions, contiguous from
                                         the context's end: their context K/V
      .forward(ids, P)                   logits [8, vocabulary] of the block
      .taps, .mask_id                    from the checkpoint

DFlash's decoder interface, as NpuDraftDecoder provides it:
  config         role "drafter", causal False, batch 8, capacity 4096, layers
  restore_kv(s)  s = zeros(kv_shape, uint16) empties the context
  append_context_kv(k, v, position)
                 the prepass's output for committed rows at position ..;
                 the context from position on is replaced
  verify(block, position)
                 [last token, 7 x mask] at position ..: .logits (row i
                 proposes token i + 1), or propose_tokens(result)
and the prepass's: run(taps, positions) -> (None, k, v), warmup().
"""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import model_spec

NPU = "npu"
# drafter_npu.make's implementation: the body as one dispatch of 8 waves
IMPL = "fused"
_LOADED = []


def npu_modules():
    """drafter_npu, drafter_npu_fused, drafter_npu_head, prepare_draft."""
    import drafter_npu
    import drafter_npu_fused
    import drafter_npu_head
    import prepare_draft

    return drafter_npu, drafter_npu_fused, drafter_npu_head, prepare_draft


def head_cache(cache):
    """The head's packed weights, beside the drafters' (it is the target's)."""
    return Path(cache).parent


def read_build(artifacts, what="drafter"):
    """The manifest of a drafter or prepass build, checked against this
    example's drafter."""
    artifacts = Path(artifacts).resolve()
    path = artifacts / "manifest.json"
    made = json.loads(path.read_text()) if path.is_file() else {}
    if made.get("status") != "compiled":
        raise RuntimeError(f"No {what} build at {artifacts}; run make compile")
    if made.get("backend") != NPU:
        raise RuntimeError(f"{artifacts} is not an NPU {what} build; run make compile")
    if made.get("arch") != model_spec.DRAFT_ARCH:
        raise RuntimeError(
            f"{artifacts} is a {made.get('arch')} {what}, this example's is "
            f"{model_spec.DRAFT_ARCH}"
        )
    return made


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(output, what="drafter"):
    """Compile the drafter (what="prepass": record its context prepass) into
    output."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        status="compiled",
        backend=NPU,
        arch=model_spec.DRAFT_ARCH,
        drafter=model_spec.DRAFT_ID,
    )
    if what == "drafter":
        import verify_b8

        _, fused, head, _ = npu_modules()
        body = fused.compile_fused(output, model_spec.DRAFT_LAYERS)
        head = verify_b8.compile_program(
            output, "head32", head.compile_kernel, head.build_module, "head32"
        )
        manifest.update(
            impl=IMPL,
            programs=dict(body=_digest(body["elf"]), head=_digest(head["elf"])),
        )
    else:
        manifest["prepass"] = "host (prepass.py), run as the drafter takes the rows"
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{what} ({manifest['backend']}) recorded in {output}")


def prepare_weights(weights, cache):
    _, _, head, prepare_draft = npu_modules()
    prepare_draft.prepare(model_spec.DRAFT_ARCH, Path(cache), snap=weights.snapshot)
    head.packed_head(weights.target_model, head_cache(cache))


class NpuDraftDecoder:
    """drafter_npu's drafter behind DFlash's decoder interface, on the loaded
    target's device."""

    def __init__(self, artifacts, weights, cache):
        drafter_npu, _, head32, _ = npu_modules()
        from target_runtime import loaded_target

        target = loaded_target()
        if target is None:
            raise RuntimeError("Load the target before the NPU drafter")
        fused = target.verify_pass
        w = weights.target_model
        self.npu = drafter_npu.make(
            IMPL,
            model_spec.DRAFT_ARCH,
            w,
            head=head32.Head32(
                w, fused.dev, root=str(artifacts), cache=str(head_cache(cache))
            ),
            root=str(artifacts),
            cache=str(cache),
            snapshot=weights.snapshot,
            dev=fused.dev,
        )
        if (list(self.npu.taps), self.npu.mask_id) != (
            list(model_spec.TAP_LAYERS),
            weights.mask_token_id,
        ):
            raise ValueError("The NPU drafter reads another checkpoint")
        self.batch, self.capacity = model_spec.BLOCK_SIZE, model_spec.CAPACITY
        self.config = SimpleNamespace(
            role="drafter",
            causal=False,
            batch=self.batch,
            capacity=self.capacity,
            layers=model_spec.DRAFT_LAYERS,
            backend=NPU,
        )
        self.kv_shape = (0,)
        _LOADED.append(self)

    def restore_kv(self, state):
        if np.asarray(state).size:
            raise ValueError("The NPU drafter restores only an empty context")
        self.npu.reset()

    def append_context_kv(self, taps, positions, position):
        # NpuContextPrepass passes the rows through: the drafter projects
        # them into its device cache as it takes them.
        if len(positions) and int(positions[0]) != int(position):
            raise ValueError("Context rows out of place")
        if len(positions):
            self.npu.add_context(taps, positions)

    def verify(self, block, position):
        return SimpleNamespace(logits=self.npu.forward(list(block), int(position)))


class NpuContextPrepass:
    """The rows for NpuDraftDecoder.append_context_kv: the NPU drafter runs
    its prepass (prepass.py) as it writes the context, so its time is in the
    loop's kv_upload stage."""

    def run(self, taps, positions):
        taps = np.asarray(taps, np.float32)
        per = taps.reshape(len(taps), len(model_spec.TAP_LAYERS), -1)
        return None, [per[:, i] for i in range(per.shape[1])], np.asarray(positions)

    def warmup(self):
        pass


def load_drafter(artifacts, weights, packed_cache):
    """The drafter of a build (target_runtime.target_decoder's drafter)."""
    read_build(artifacts)
    return NpuDraftDecoder(Path(artifacts).resolve(), weights, packed_cache)


def context_prepass(artifacts, weights, capacity):
    """The context prepass of a build (DFlashModel.context_prepass)."""
    read_build(artifacts, "prepass")
    return NpuContextPrepass()


def backend_identity():
    """What a measurement's drafter ran on."""
    return dict(backend=NPU, arch=model_spec.DRAFT_ARCH, device="NPU")
