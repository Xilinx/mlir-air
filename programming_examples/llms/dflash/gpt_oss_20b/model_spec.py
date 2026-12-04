# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Checkpoint semantics of the model pair: GPT-OSS-20B and the z-lab DFlash
drafter. The DFlare example (../gpt_oss_20b_dflare) overrides the drafter's
fields only."""

# one verification block, and the positions the target's cache holds
BLOCK_SIZE = 8
CAPACITY = 4096
TARGET_DEPTH = 24
HIDDEN = 2880
VOCAB_SIZE = 201088
# <|return|>, <|endoftext|>, <|call|>: the harmony format's ends of a reply
EOS_IDS = (200002, 199999, 200012)
# The chat template writes the current date into the system message; it is
# pinned so a prompt's tokens do not change from day to day.
CHAT_DATE = "2025-08-05"
CHAT_OPTIONS = {}
# the target has no CPU prompt reference fast enough to stand in for prefill
CPU_PREFILL = False

# the z-lab GPT-OSS-20B DFlash drafter
DRAFT_ID = "z-lab/gpt-oss-20b-DFlash"
DRAFT_ARCH = "dflash"
DRAFT_LAYERS = 8
# the target's layers the drafter reads (their outputs), and its mask token
TAP_LAYERS = (1, 6, 11, 16, 21)
MASK_TOKEN_ID = 200000
CHECKPOINT_BLOCK_SIZE = 8
# (layers, hidden, head_dim, query heads, KV heads, FFN) of the drafter
DRAFT_GEOMETRY = (8, 2880, 64, 64, 8, 7680)
