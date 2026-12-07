# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The pinned drafter checkpoint: its configuration checked against
model_spec, its BF16 tensors, and what it shares with the target (the input
embedding and the LM head; the drafter has neither of its own)."""

import json
from pathlib import Path
import struct

import numpy as np
from ml_dtypes import bfloat16

from model_paths import draft_snapshot
import model_spec


class Safetensors:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
            self.base = n + 8

    def names(self):
        return [k for k in self.header if k != "__metadata__"]

    def tensor(self, name):
        e = self.header[name]
        assert e["dtype"] == "BF16", (name, e["dtype"])
        lo, _ = e["data_offsets"]
        return np.memmap(
            self.path,
            mode="r",
            dtype=bfloat16,
            offset=self.base + lo,
            shape=tuple(e["shape"]),
        )


def geometry(cfg):
    return tuple(
        cfg[k]
        for k in (
            "num_hidden_layers",
            "hidden_size",
            "head_dim",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
        )
    )


class DraftWeights:
    """The checkpoint's metadata (tap_slots, mask_token_id) and tensors;
    target_model and shared_embedding are the loaded target's."""

    arch = model_spec.DRAFT_ARCH

    def __init__(self, target_model=None, snapshot=None, *, shared_embedding=None):
        self.snapshot = draft_snapshot(snapshot)
        self.config = cfg = json.loads((self.snapshot / "config.json").read_text())
        if geometry(cfg) != model_spec.DRAFT_GEOMETRY:
            raise ValueError(
                f"{self.snapshot} is not the {model_spec.DRAFT_ID} drafter: "
                f"geometry {geometry(cfg)}, expected {model_spec.DRAFT_GEOMETRY}"
            )
        taps = tuple(cfg["dflash_config"]["target_layer_ids"])
        if taps != model_spec.TAP_LAYERS:
            raise ValueError(f"drafter taps {taps}, expected {model_spec.TAP_LAYERS}")
        if cfg["block_size"] != model_spec.CHECKPOINT_BLOCK_SIZE:
            raise ValueError(f"drafter block size {cfg['block_size']}")
        self.tap_slots = [layer + 1 for layer in taps]
        self.mask_token_id = cfg["dflash_config"]["mask_token_id"]
        if self.mask_token_id != model_spec.MASK_TOKEN_ID:
            raise ValueError(f"drafter mask token {self.mask_token_id}")
        self.target_model = target_model
        shape = (model_spec.VOCAB_SIZE, model_spec.HIDDEN)
        if shared_embedding is not None and (
            shared_embedding.shape != shape or shared_embedding.dtype != bfloat16
        ):
            raise ValueError(f"Shared embedding must be {list(shape)} BF16")
        self.shared_embedding = shared_embedding
        self._st = None

    @property
    def st(self):
        if self._st is None:
            self._st = Safetensors(self.snapshot / "model.safetensors")
        return self._st

    def tensor(self, name):
        return self.st.tensor(name)
