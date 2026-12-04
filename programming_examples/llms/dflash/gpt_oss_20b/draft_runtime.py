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

DFlash's decoder interface, as both drafters here provide it:
  config         role "drafter", causal False, batch 8, capacity 4096, layers
  restore_kv(s)  s = zeros(kv_shape, uint16) empties the context
  append_context_kv(k, v, position)
                 the prepass's output for committed rows at position ..;
                 the context from position on is replaced
  verify(block, position)
                 [last token, 7 x mask] at position ..: .logits (row i
                 proposes token i + 1), or propose_tokens(result)
and the prepass's: run(taps, positions) -> (None, k, v), warmup().

The torch drafters (drafter_torch.py) implement the interface on the iGPU as
a development stand-in. A build records its backend; a stand-in build loads
only when GPT_OSS_DRAFTER=torch-igpu selects it, so a missing NPU drafter is
an error, never a silent fallback.
"""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import model_spec

NPU, STANDIN = "npu", "torch-igpu"
# drafter_npu.make's implementation: the body as one dispatch of 8 waves
IMPL = "fused"
SELECT = "GPT_OSS_DRAFTER"
NOT_BUILT = (
    "The NPU drafter (drafter_npu.py, prepare_draft.py) is not in this "
    "checkout, so the drafter cannot be built or run. GPT_OSS_DRAFTER="
    "torch-igpu runs the torch drafter on the iGPU instead, for development only."
)
_LOADED = []


def selected_backend():
    backend = os.environ.get(SELECT, NPU)
    if backend not in (NPU, STANDIN):
        raise ValueError(f"{SELECT}={backend}: expected {NPU} or {STANDIN}")
    return backend


def npu_modules():
    """The NPU drafter's modules (drafter_npu, drafter_npu_fused,
    drafter_npu_head, prepare_draft), or the reason they are not available."""
    names = ("drafter_npu", "drafter_npu_fused", "drafter_npu_head", "prepare_draft")
    try:
        import drafter_npu
        import drafter_npu_fused
        import drafter_npu_head
        import prepare_draft
    except ModuleNotFoundError as error:
        if error.name not in names:
            raise
        raise RuntimeError(NOT_BUILT) from None
    modules = (drafter_npu, drafter_npu_fused, drafter_npu_head, prepare_draft)
    missing = [
        f"{m.__name__}.{name}"
        for m, needs in zip(
            modules,
            (
                ("make",),
                ("compile_fused",),
                ("Head32", "compile_kernel", "build_module", "pack_head"),
                ("prepare",),
            ),
        )
        for name in needs
        if not hasattr(m, name)
    ]
    if missing:
        raise RuntimeError(f"The NPU drafter lacks {missing}; see draft_runtime.py")
    return modules


def head_cache(cache):
    """The head's packed weights, beside the drafters' (it is the target's)."""
    return Path(cache).parent


def read_build(artifacts, what="drafter"):
    """The manifest of a drafter or prepass build, checked against the
    selected backend and this example's drafter."""
    artifacts = Path(artifacts).resolve()
    path = artifacts / "manifest.json"
    made = json.loads(path.read_text()) if path.is_file() else {}
    if made.get("status") != "compiled":
        raise RuntimeError(f"No {what} build at {artifacts}; run make compile")
    backend, want = made.get("backend"), selected_backend()
    if backend != want:
        if backend == STANDIN:
            raise RuntimeError(
                f"{artifacts} holds the iGPU torch stand-in, not the NPU {what}; "
                f"build the NPU {what} (make compile), or set {SELECT}={STANDIN} "
                "to run the stand-in"
            )
        raise RuntimeError(f"{artifacts} is a {backend} build; {SELECT} is {want}")
    if made.get("arch") != model_spec.DRAFT_ARCH:
        raise RuntimeError(
            f"{artifacts} is a {made.get('arch')} {what}, this example's is "
            f"{model_spec.DRAFT_ARCH}"
        )
    return made


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(output, what="drafter"):
    """Compile the drafter (what="prepass": record its context prepass) for
    the selected backend into output."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        status="compiled",
        backend=selected_backend(),
        arch=model_spec.DRAFT_ARCH,
        drafter=model_spec.DRAFT_ID,
    )
    if manifest["backend"] == STANDIN:
        manifest["note"] = "development stand-in: drafter_torch.py on the iGPU"
    elif what == "drafter":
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
        npu_modules()
        manifest["prepass"] = "host (prepass.py), run as the drafter takes the rows"
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{what} ({manifest['backend']}) recorded in {output}")


def prepare_weights(weights, cache):
    if selected_backend() == NPU:
        import numpy as np

        _, _, head, prepare_draft = npu_modules()
        prepare_draft.prepare(model_spec.DRAFT_ARCH, Path(cache))
        f = head_cache(cache) / "head32.npy"
        if not f.is_file():
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f.with_name("head32.tmp.npy"), head.pack_head(weights.target_model))
            f.with_name("head32.tmp.npy").replace(f)
    else:
        print("drafter: the iGPU torch stand-in reads the checkpoint itself")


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
    made = read_build(artifacts)
    if made["backend"] == STANDIN:
        from drafter_torch import TorchDraftDecoder

        return TorchDraftDecoder(weights, capacity=model_spec.CAPACITY)
    return NpuDraftDecoder(Path(artifacts).resolve(), weights, packed_cache)


def context_prepass(artifacts, weights, capacity):
    """The context prepass of a build (DFlashModel.context_prepass)."""
    made = read_build(artifacts, "prepass")
    if made["backend"] == STANDIN:
        from drafter_torch import TorchContextPrepass

        return TorchContextPrepass()
    return NpuContextPrepass()


def backend_identity():
    """What a measurement's drafter ran on."""
    backend = selected_backend()
    return dict(
        backend=backend,
        arch=model_spec.DRAFT_ARCH,
        device="NPU" if backend == NPU else "iGPU (torch stand-in)",
    )
