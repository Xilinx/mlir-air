# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Configuration and buffer ABI for the standalone NPU target.

Importing fused_decode.py is confined to a save/restore environment adapter.
The runtime consumes the saved manifest rather than ambient DECODE_* settings.
"""

from __future__ import annotations
from paths import HERE, COMMON, EXAMPLES, REPO, FUSED
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ABI_VERSION = 1
PROJECTION_SCHEDULES = {8: "groups", 16: "2x2", 24: "3x1"}


@dataclass(frozen=True)
class TargetConfig:
    role: str = "target"
    capacity: int = 4096
    batch: int = 8
    layers: int = 36
    taps: bool = True
    causal: bool = True
    stack_bytes: int = 6080
    l2_pingpong: bool = False
    chain_pingpong: bool = True
    activation_memtile_col: int = 4
    gather_mode: str = "packet"
    token_packets: bool = True
    dynamic_context: bool = True
    projection_weight_pingpong: bool = True
    attention_query_tile: int = 4
    attention_layout: str = "fused-shards"
    normalization_replay: int = 1
    normalization_cache: bool = True
    attention_pair_mode: int = 3
    vector_attention_norm: bool = True
    attention_optimization: str = "pv"
    q4k_unpack_fma: bool = False
    q4k_unpack_unroll: int = 0
    attention_early_key_release: bool = True
    attention_pv_reuse: bool = True
    projection_schedule: str = "groups"

    def __post_init__(self):
        # Mapping choices are recorded in each artifact, but are not tuning
        # options: this example ships explicit B8, B16 and B24 floorplans.
        from dataclasses import fields

        variable = {
            "role",
            "capacity",
            "layers",
            "causal",
            "batch",
            "projection_schedule",
        }
        if self.batch not in (8, 16, 24):
            raise ValueError("Block size must be 8, 16 or 24")
        if self.projection_schedule != PROJECTION_SCHEDULES[self.batch]:
            raise ValueError("Projection schedule must match the selected block size")
        for field in fields(self):
            if (
                field.name not in variable
                and getattr(self, field.name) != field.default
            ):
                raise ValueError(f"Unsupported mapping option: {field.name}")
        if self.role not in ("target", "drafter"):
            raise ValueError("role must be target or drafter")
        if self.causal != (self.role == "target"):
            raise ValueError(
                "Target attention is causal; drafter attention is bidirectional"
            )
        if not 1 <= self.layers <= (36 if self.role == "target" else 7):
            raise ValueError("Layer count exceeds the supported checkpoints")
        if self.capacity < 16 or self.capacity % 16:
            raise ValueError("KV capacity must be a positive multiple of 16")
        # attention counts a block's visible keys in i16 lanes
        if self.capacity > 32752:
            raise ValueError("KV capacity must be at most 32752")
        if self.capacity < self.batch:
            raise ValueError("KV capacity must hold at least one block")

    @property
    def build_length(self):
        """One dynamic template covers every valid position in this capacity."""
        return self.capacity - self.batch + 1


@contextmanager
def builder_environment(config, length):
    saved = dict(os.environ)
    try:
        for name in list(os.environ):
            if name.startswith(("DECODE_", "RMS_", "PROJ_", "Q4K_", "UNI_")):
                del os.environ[name]
        os.environ.update(
            DECODE_MODEL="qwen3-4b",
            VOCAB_CHUNK_I2="30",
            DECODE_GOLDEN="1",
            DECODE_GOLDEN_L=str(length),
            DECODE_UNI_DEC=str(config.layers),
            DECODE_STACK=str(config.stack_bytes),
            DECODE_HIDDEN_TAPS=str(int(config.taps)),
            W_DUAL_CHAN="1",
            NLAYERS="1",
            LM_HEAD="0",
            DECODE_DYNSEQ=str(int(config.dynamic_context)),
        )
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def load_geometry(config, length=None):
    length = config.build_length if length is None else length
    if length != config.build_length:
        raise ValueError("build length must cover the configured KV capacity")
    if str(FUSED) not in sys.path:
        sys.path.insert(0, str(FUSED))
    # The geometry pads the KV cache to whole 16-position blocks of this length.
    # B24's last anchor, capacity - 23, is in the second-to-last block, but its
    # rows reach the last; size the cache for the whole capacity.
    with builder_environment(config, max(length, config.capacity - 15)):
        spec = importlib.util.spec_from_file_location(
            "_dflash_upstream_geometry", FUSED / "fused_decode.py"
        )
        fd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fd)
    assert fd.ATTN_MAXL == config.capacity
    assert (fd.K, fd.M, fd.DK_TOT_A, fd.DH, fd.N_ATTN_CU, fd.PAIR_ROWS) == (
        2560,
        6144,
        1024,
        128,
        4,
        1,
    )
    return fd


def abi(config, fd):
    b = config.batch
    rope_offset = config.layers * fd.RMS_LAYER
    final_offset = rope_offset + config.layers * b * fd.ROPE_W_LEN
    decode_y = (fd.HOST_ROUNDS + fd.LAYER_RNDS) * fd.PAYLOAD * b
    return {
        "version": ABI_VERSION,
        "model": (
            "z-lab/Qwen3-4B-DFlash-b16" if config.role == "drafter" else "Qwen/Qwen3-4B"
        ),
        "config": asdict(config),
        "quantization": "Q4NX packed q4k cascade, dual channel",
        "attention_context": (
            "live blocks" if config.dynamic_context else "compiled capacity"
        ),
        "attention_output": (
            "cascade join then memory-tile gather"
            if config.attention_layout == "fused-shards"
            else "memory-tile gather"
        ),
        "activation": "BF16",
        "projection_compute": "BFP16 mmul<8,8,8>" if b >= 8 else "GEMV",
        "q4k_unpack_arithmetic": (
            (
                "single BF16 rounding after FP32 multiply-add"
                if config.q4k_unpack_fma
                else "BF16 product rounded before offset addition"
            )
            if b >= 8
            else "fused GEMV"
        ),
        "rounding": (
            "nearest-even explicitly set at kernel entry"
            if b >= 8
            else "current-main Qwen default"
        ),
        "geometry": {
            "hidden": fd.K,
            "vocab": fd.VOCAB_SIZE,
            "vocab_chunks": fd.UNI_LM,
            "vocab_chunk_width": fd.VOCAB_SIZE_PADDED,
            "kv_groups": fd.NGRP,
            "kv_region_width": fd.REGION_W,
            "rope_width": fd.ROPE_W_LEN,
        },
        "elements": {
            "x": (config.layers + 1 if config.taps else 1) * b * fd.K,
            "w": config.layers * fd.W_LAYER
            + fd.UNI_LM * fd.VOCAB_W_BLOCKS * fd.BLOCK_BF16,
            "r": final_offset + fd.K,
            "y": decode_y + fd.UNI_LM * b * fd.VOCAB_SIZE_PADDED,
            "kv": config.layers * config.capacity * fd.KVSZ_TOK,
        },
        "offsets": {
            "rope": rope_offset,
            "final_norm": final_offset,
            "logits": decode_y,
        },
        "kv_layout": "[layer, K-groups then V-groups, position, region-width]",
        "logits_layout": "[vocabulary chunk, token, within-chunk vocabulary]",
        "hidden_layout": "[layer boundary, token, hidden]; boundary 0 is the input",
    }


def load_layout(config, length=None):
    fd = load_geometry(config, length)
    b = config.batch

    def outy_tokmajor(row_stride, base=0, rounds=1, tokens=None):
        if config.token_packets:
            return (
                [0, 0, 0, base],
                [rounds, tokens or b, fd.N_PAIRS, fd.PAIR_PAY],
                [fd.PAYLOAD, row_stride, fd.PAIR_PAY, 1],
            )
        return (
            [0, 0, base],
            [fd.N_PAIRS * rounds, b, fd.PAIR_PAY],
            [fd.PAIR_PAY, row_stride, 1],
        )

    # B24 carries projection activations as bfp16ebs8 blocks.
    _xbfp = b == 24
    extra = {
        "BATCH": b,
        "CAUSAL": config.causal,
        "ARM_IDLE_CASES": [0],
        "MULTIBLK": True,
        "DYNSEQ_RB": True,
        "DYNSEQ_MEM": True,
        "DYNSEQ_TRIP": True,
        "PROJECTION_WEIGHT_PINGPONG": config.projection_weight_pingpong,
        "ATTENTION_QUERY_TILE": config.attention_query_tile,
        "PARALLEL_ATTENTION": config.attention_layout == "fused-shards",
        "EARLY_KEY_RELEASE": config.attention_early_key_release,
        "PV_REUSE": config.attention_pv_reuse,
        "KV_QUERY_GROUPS": (
            b // 8
            if config.attention_layout == "fused-shards"
            else b // config.attention_query_tile
        ),
        "NORMALIZATION_REPLAY": config.normalization_replay,
        "NORMALIZATION_CACHE": config.normalization_cache,
        "XMT_PCOL": config.activation_memtile_col,
        "MAIN_PCOL": 2,  # Selected B8 gather owner, independent of B1 placement.
        "CIRCUIT_GATHER": config.gather_mode == "circuit",
        "CIRCUIT_MAIN": config.gather_mode != "packet",
        "TOKEN_PACKETS": config.token_packets,
        "PACKET_BATCH": 1 if config.token_packets else b,
        "GRP_ROWS_B": fd.HDR
        + fd.LEADS_PER_GRP * fd.PAIR_PAY * (1 if config.token_packets else b),
        "MAIN_ROWS_B": fd.HDR + fd.PAYLOAD * (1 if config.token_packets else b),
        "PAYLOAD_B": fd.PAYLOAD * b,
        "L1_VEC_BF16": 32,
        "STG_W": max(2 * fd.COL_BLOCK, fd.PAYLOAD),
        # Rows of a GLU slice per transfer: B24 takes a slice as three groups
        # of eight rows, so the GLU core's buffers stay at B8's size.
        "GLU_TOKENS": 8 if _xbfp else b,
        # bfp16ebs8 projection inputs: a 256-wide chunk is 32 k-steps of b // 8
        # blocks.
        "X_BFP16": _xbfp,
        "B24_FP": dict(
            owners=[(5, 4), (5, 3), (5, 2)],
            relays=[(2, 4), (5, 5)],
            rope_q=(2, 5),
            rope_kv=(2, 2),
            glu=(2, 3),
        ),
        "XCHUNK": (1 if b >= 16 else 2) * fd.COL_BLOCK,
        "XCHUNK_MUL": 1 if b >= 16 else 2,
        "VOCAB_DEST": fd.GLU_DEST,
        "VOC_SLICE_RNDS": fd.GLU_SLICE // fd.PAYLOAD,
        "VOC_ROTATIONS": fd.VOCAB_RNDS // (2 * (fd.GLU_SLICE // fd.PAYLOAD)),
        "_ATTN_COLS": {col for col, _, _ in fd.ATTN_CU_LOC},
        # Producers write blocks group-major; the projection reads them
        # k-step-major, b // 8 blocks per k-step.
        "_XFEED_BD": (
            ([32, b // 8, 72], [72, 32 * 72, 1])
            if _xbfp
            else (
                [fd.COL_BLOCK // 8, b, 8],
                [8, (1 if b >= 16 else 2) * fd.COL_BLOCK, 1],
            )
        ),
        "outy_tokmajor": outy_tokmajor,
        "contextlib": __import__("contextlib"),
    }
    from common.fused_attention_graph import ParallelAttentionGraph

    ns = vars(fd).copy()
    ns.update(extra)
    ns["ParallelAttentionGraph"] = ParallelAttentionGraph
    from air.ir import ArrayAttr, StringAttr, UnitAttr
    from air.dialects.air import ChannelGet, ChannelPut, herd
    from air.dialects.func import FuncOp, CallOp
    from air.dialects.memref import AllocOp, DeallocOp
    from common import decls

    ns.update(
        ArrayAttr=ArrayAttr,
        StringAttr=StringAttr,
        UnitAttr=UnitAttr,
        Channel=decls.channel,
        ChannelGet=ChannelGet,
        ChannelPut=ChannelPut,
        herd=herd,
        channel_decl=decls.channel,
        extern=decls.extern,
        FuncOp=FuncOp,
        CallOp=CallOp,
        AllocOp=AllocOp,
        DeallocOp=DeallocOp,
        HIDDEN_TAPS=config.taps,
        X_SLOTS=config.layers + 1 if config.taps else 1,
    )

    return SimpleNamespace(**ns)


def build_module(config, length):
    import batch_graph

    layout = load_layout(config, length)
    return batch_graph.build_module(layout), abi(config, layout)
