# Copyright (C) 2027, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The rows a prefill that continues a prompt runs from (RtPrefill, MoEPrefill): host only, so the per-PR host suite
checks it (test_prompt_rows.py)."""


def check_prompt(n, past, max_len):
    """Raises unless a prefill of up to max_len rows can take an n-token
    prompt that continues past rows."""
    if n > max_len:
        raise ValueError(f"prompt of {n} tokens exceeds max_len {max_len}")
    if not 0 <= past < n:
        raise ValueError(f"past {past} of a {n}-token prompt")


def resume_from(kept, valid, ids, past, block):
    """The row a prefill of ids continuing past rows runs from: the first of
    the block-row block that the rows end in which the last prefill left
    (kept, the ids of its prompt, the first valid of them in place) and ids
    still begins with."""
    held, lim = 0, min(past, valid, len(kept), len(ids))
    while held < lim and kept[held] == ids[held]:
        held += 1
    return held // block * block
