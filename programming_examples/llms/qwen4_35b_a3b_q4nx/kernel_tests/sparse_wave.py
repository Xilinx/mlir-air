# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The decode wave's sparse-attention indexer (qwen4_35b_a3b_q4nx_decode.py)
# past its dense range: one wave (layers 0-3, its attention layer 3), the CPU
# reference's prefill of a --prompt-len token prompt (past IDX_DENSE, so each
# token's indexer keeps IDX_TOPK of its pools) handed to the decode, then
# --gen teacher-forced tokens. Per token, the attention layer's output streams
# against the reference with its indexer and against one with dense attention.
# The selection moves the streams little, so the test is relative: the output
# must be closer to the sparse reference than to the dense one at all tokens
# but at most one (a single token's margin is within the bf16 noise). The
# wave's raw indexer key is checked against the reference's. Then the
# control: the same tokens with the host's pools shuffled, which a working
# selection must notice (the output moves off the sparse reference).
import argparse
import os
import sys
import tempfile
from pathlib import Path

import filelock
import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import qwen4_35b_a3b_q4nx_decode as Q  # noqa: E402
import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402
from reference import Reference  # noqa: E402

TEXT = (
    "The river rises in the hills to the north and runs south through farmland, "
    "past three market towns and a cathedral city, before it widens into an "
    "estuary where the tide reaches twenty miles inland. Its valley has been "
    "settled since the Bronze Age; the first bridge was built by the Romans, and "
    "the medieval wool trade made the towns rich enough to build the churches "
    "that still stand. In the nineteenth century a canal joined it to the "
    "industrial cities, and for a few decades barges carried coal and grain in "
    "both directions, until the railway took the trade away. "
)


def cos(a, b):
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


class DenseReference(Reference):
    """The reference with every causal key selected (its raw keys kept)."""

    def selection(self, l, x, pos):
        sel = Reference.selection(self, l, x, pos)
        return torch.arange(sel.shape[1])[None] <= pos[:, None]


def prefilled(w, ids, cls):
    r = cls(w, layers=[0, 1, 2, 3])
    with torch.no_grad():
        r.forward(ids, lm=False)
    return r


def seed(dec, r, n, raw):
    dec.reset()
    dec.seed(
        [(r.kv[3][0].reshape(n, -1).numpy(), r.kv[3][1].reshape(n, -1).numpy())],
        [r.conv[l].numpy() for l in (0, 1, 2)],
        [r.state[l].numpy() for l in (0, 1, 2)],
        r.tokens,
        r.ple_hist.numpy(),
        [raw],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-len", type=int, default=4100)
    ap.add_argument("--gen", type=int, default=8)
    a = ap.parse_args()
    N, G = a.prompt_len, a.gen
    assert N // W.IDX_POOL > W.IDX_TOPK, "the prompt must reach past the dense range"
    maxl = -(-(N + G + 1) // 16) * 16
    w = W.Qwen4Q4nx()
    ids = []
    while len(ids) < N + G:
        ids += w.tokenizer().encode(TEXT).ids
    ids = ids[: N + G]
    arts = Q.compile_all(1, maxl)
    sparse, dense = prefilled(w, ids[:N], Reference), prefilled(
        w, ids[:N], DenseReference
    )
    raw = sparse.idx_raw[3][:N].numpy()
    nv = N // W.IDX_POOL
    perm = np.random.default_rng(1).permutation(nv)
    shuffled = np.concatenate(
        [raw[: 4 * nv].reshape(nv, 4, -1)[perm].reshape(4 * nv, -1), raw[4 * nv :]]
    )
    ok, closer = True, 0
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        dec = Q.Q4Decoder(arts, w, [0, 1, 2, 3], 1, maxl)
        seed(dec, sparse, N, raw)
        outs, refs = [], []
        for i in range(N, N + G):
            dec.step(ids[i], i + 1)
            got = dec._layer_out(0, 3)
            cs, cd = {}, {}
            with torch.no_grad():
                sparse.forward([ids[i]], collect=cs, lm=False)
                dense.forward([ids[i]], collect=cd, lm=False)
            s_, d_ = (c[3]["out"][-1].numpy().reshape(got.shape) for c in (cs, cd))
            raw = dec.ixomap[0, 1, : W.IDX_DH].view(bfloat16).astype(np.float32)
            rk = cos(raw, sparse.idx_raw[3][-1].numpy())
            print(
                f"P {i}: nv {(i + 1) // 4}: layer 3 cos vs sparse {cos(got, s_):.6f}, vs dense "
                f"{cos(got, d_):.6f}; raw key cos {rk:.5f}"
            )
            closer += cos(got, s_) > cos(got, d_)
            ok &= rk > 0.999
            outs.append(got)
            refs.append(s_)
        ok &= closer >= G - 1
        seed(dec, prefilled(w, ids[:N], Reference), N, shuffled)
        worse = 0
        for k, i in enumerate(range(N, N + G)):
            dec.step(ids[i], i + 1)
            e1 = np.linalg.norm(outs[k] - refs[k])
            e2 = np.linalg.norm(dec._layer_out(0, 3) - refs[k])
            print(
                f"P {i}: |npu - sparse| / |sparse| {e1 / np.linalg.norm(refs[k]):.2e}, with the pools"
                f" shuffled {e2 / np.linalg.norm(refs[k]):.2e}"
            )
            worse += e2 > 1.5 * e1
        ok &= worse >= G - 1
        del dec
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
