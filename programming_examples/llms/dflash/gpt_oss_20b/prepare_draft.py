# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Pack a GPT-OSS-20B drafter (z-lab DFlash or AngelSlim DFlare, BF16) for
drafter_npu.py: every projection of the 8 layers quantized to the target
bundle's Q4_1 blocks (32 x 128, per 32-column group a bf16 scale and min),
laid out as the drafter's three programs stream them; the biases and norms
float32. The LM head is the target's (verify_b8's head program and bundle).

Output (directory, one per checkpoint): wa.npy [8][C][2][NBLK][2 BB] (the
attention program: q, k, v, o as attn16 streams them), wgu.npy [8][120][23]
[4][BB] (gate then up, dense16), wdn.npy [8][24][60][4][BB] (down, rows padded
to 3072), small.npz (biases, norms), manifest.json (source and revision).
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kernel_tests"))

import model_b8 as M  # noqa: E402

R, RB, CB, BB = M.R, M.RB, M.CB, M.BB
D, DQ, DK = M.D, M.DQ, M.DK
FFN = 7680
LAYERS = 8
C = 4
NRG_GU, NCB_GU = 2 * FFN // (R * RB), M.NCB  # 120, 23
NRG_DN, NCB_DN = 24, FFN // CB  # 24 (2880 rows padded to 3072), 60
DRAFTERS = {
    "dflare": "AngelSlim/Gpt-oss-20b-dflare",
    "dflash": "z-lab/gpt-oss-20b-DFlash",
}
CACHE = Path(os.environ.get("GPT_OSS_DRAFT_CACHE", str(M.CACHE / "draft"))).expanduser()


# ------------------------------------------------------------------ Q4_1


def _fit(w, q):
    """Least-squares (scale, min) of w ~ q scale + min per group (last axis),
    bf16-rounded, float32."""
    n = q.shape[-1]
    sq, sw = q.sum(-1), w.sum(-1)
    sqq, sqw = (q * q).sum(-1), (q * w).sum(-1)
    det = n * sqq - sq * sq
    ok = det > 0
    sc = np.where(ok, (n * sqw - sq * sw) / np.where(ok, det, 1), 0)
    mn = np.where(ok, (sw - sc * sq) / n, sw / n)
    return (
        sc.astype(np.float32).astype(bfloat16).astype(np.float32),
        mn.astype(np.float32).astype(bfloat16).astype(np.float32),
    )


def _quant(w, sc, mn):
    inv = np.where(sc > 0, 1 / np.where(sc > 0, sc, 1), 0)
    return np.clip(np.rint((w - mn[..., None]) * inv[..., None]), 0, 15)


def q41_quantize(w, iters=2):
    """float32 W [rows, cols] (rows % 32 == 0, cols % 128 == 0) -> (q [rows,
    cols / 32, 32] in 0..15, scale, min [rows, cols / 32] float32 of bf16):
    min-max to start, then least-squares refits kept where they lower the
    group's squared error."""
    rows, cols = w.shape
    g = np.asarray(w, np.float32).reshape(rows, cols // 32, 32)
    lo, hi = g.min(-1), g.max(-1)
    sc = ((hi - lo) / 15).astype(bfloat16).astype(np.float32)
    mn = lo.astype(bfloat16).astype(np.float32)
    q = _quant(g, sc, mn)
    err = ((q * sc[..., None] + mn[..., None] - g) ** 2).sum(-1)
    for _ in range(iters):
        sc2, mn2 = _fit(g, q)
        q2 = _quant(g, sc2, mn2)
        err2 = ((q2 * sc2[..., None] + mn2[..., None] - g) ** 2).sum(-1)
        better = err2 < err
        sc = np.where(better, sc2, sc)
        mn = np.where(better, mn2, mn)
        q = np.where(better[..., None], q2, q)
        err = np.where(better, err2, err)
    return q.astype(np.uint8), sc, mn


def q41_blocks(w):
    """float32 W [rows, cols] -> Q4_1 blocks [rows / 32, cols / 128, BB] in
    the bundle's format (model_b8.q41_fields is the inverse); rows and cols
    are zero-padded to whole blocks first."""
    w = np.asarray(w, np.float32)
    rows, cols = -(-w.shape[0] // RB) * RB, -(-w.shape[1] // CB) * CB
    w = np.pad(w, ((0, rows - w.shape[0]), (0, cols - w.shape[1])))
    q, sc, mn = q41_quantize(w)
    nrb, ncb = rows // RB, cols // CB
    out = np.empty((nrb, ncb, BB), np.uint8)
    # scale, min: [rb, cb, 4 groups, 32 rows] bf16
    t = np.ascontiguousarray(sc.reshape(nrb, RB, ncb, 4).transpose(0, 2, 3, 1)).astype(
        bfloat16
    )
    out[..., 0:256] = t.view(np.uint8).reshape(nrb, ncb, 256)
    t = np.ascontiguousarray(mn.reshape(nrb, RB, ncb, 4).transpose(0, 2, 3, 1)).astype(
        bfloat16
    )
    out[..., 256:512] = t.view(np.uint8).reshape(nrb, ncb, 256)
    # nibbles: row 16 s + 2 k + n of column c -> byte [s][c][k], nibble n
    q = q.reshape(nrb, RB, ncb, CB).transpose(0, 2, 1, 3)  # [rb, cb, 32, 128]
    q = q.reshape(nrb, ncb, 2, 8, 2, CB)  # s, k, n, c
    by = q[..., 0, :] | (q[..., 1, :] << 4)  # [rb, cb, s, k, c]
    out[..., 512:] = by.transpose(0, 1, 2, 4, 3).reshape(nrb, ncb, 2048)
    return out


def dequant(blocks, rows, cols):
    """Q4_1 blocks [nrb, ncb, BB] -> float32 W [rows, cols]."""
    q, sc, mn = M.q41_fields(blocks)  # [nrb, ncb, 32, 128], [.., 32, 4]
    nrb, ncb = q.shape[:2]
    w = q.reshape(nrb, ncb, RB, 4, 32) * sc[..., None] + mn[..., None]
    w = w.reshape(nrb, ncb, RB, CB).transpose(0, 2, 1, 3).reshape(nrb * RB, -1)
    return w[:rows, :cols]


def grouped(blocks):
    """[nrb, ncb, BB] -> row groups of 4 row blocks [nrb / 4, ncb, 4, BB] (the
    bundle's order: row block 4 g + r is core r of group g)."""
    nrb, ncb = blocks.shape[:2]
    assert nrb % R == 0
    return np.ascontiguousarray(
        blocks.reshape(nrb // R, R, ncb, BB).transpose(0, 2, 1, 3)
    )


# ------------------------------------------------------------------ layouts


def pack_wa(q, k, v, o):
    """attn16.pack_wd from grouped Q4_1 q [32, 23], k, v [4, 23], o [24, 32]
    ([rg, cb, 4, BB]): [C][2][NBLK][2 BB]."""
    import attn16 as A

    wd = np.empty((C, 2, A.NBLK, 2, BB), np.uint8)
    for c in range(C):
        a = np.concatenate([q[8 * c : 8 * c + 8], k[c : c + 1], v[c : c + 1]])
        a = a.transpose(1, 0, 2, 3)  # [cb][rg][rb][BB]
        perm = [
            8 * kk + 4 * (1 - hh) + i
            for kk in range(4)
            for hh in range(2)
            for i in range(4)
        ]
        b = o[c::4][:, perm].transpose(1, 0, 2, 3)
        for h in range(2):
            wd[c, h, : A.NB_A] = a[:, :, 2 * h : 2 * h + 2].reshape(A.NB_A, 2, BB)
            wd[c, h, A.NB_A :] = b[:, :, 2 * h : 2 * h + 2].reshape(A.NB_B, 2, BB)
    return wd.reshape(C, 2, A.NBLK, 2 * BB)


def load_bf16(snap):
    """The checkpoint's tensors as float32 numpy."""
    import torch
    from safetensors.torch import load_file

    return {
        k: v.float().numpy()
        for k, v in load_file(str(snap / "model.safetensors")).items()
    }


def snapshot(arch, snap=None):
    """snap, else arch's pinned checkpoint (downloaded if it is not cached)."""
    import drafter_torch as DT

    return Path(snap) if snap is not None else DT.snapshot(DRAFTERS[arch])


def source(arch, snap=None):
    """What a packed drafter is made from: the pinned revision, or for
    another snapshot directory its files."""
    import drafter_torch as DT

    repo = DRAFTERS[arch]
    pinned = dict(repo=repo, revision=DT.REVISIONS[repo], format=2)
    if snap is None:
        return pinned
    snap = Path(snap)
    hub = "models--" + repo.replace("/", "--")
    if snap.name == pinned["revision"] and snap.parent.parent.name == hub:
        return pinned
    files = {}
    for name in ("config.json", "model.safetensors"):
        f = (snap / name).resolve()
        st = f.stat()
        files[name] = f"{f} {st.st_size} {st.st_mtime_ns}"
    return dict(repo=repo, files=files, format=2)


def prepare(arch, out=None, log=print, snap=None):
    """Pack arch's checkpoint (snap, else the pinned one) into out (default
    CACHE / arch) unless it holds that checkpoint; returns the directory."""
    out = Path(out or CACHE / arch)
    src = source(arch, snap)
    man = out / "manifest.json"
    if man.is_file() and json.loads(man.read_text()).get("source") == src:
        return out
    t0 = time.time()
    W = load_bf16(snapshot(arch, snap))
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    import attn16 as A

    wa = np.lib.format.open_memmap(
        tmp / "wa.npy", "w+", np.uint8, (LAYERS, C, 2, A.NBLK, 2 * BB)
    )
    wgu = np.lib.format.open_memmap(
        tmp / "wgu.npy", "w+", np.uint8, (LAYERS, NRG_GU, NCB_GU, R, BB)
    )
    wdn = np.lib.format.open_memmap(
        tmp / "wdn.npy", "w+", np.uint8, (LAYERS, NRG_DN, NCB_DN, R, BB)
    )
    small = {}
    errs = []
    for l in range(LAYERS):
        p = f"layers.{l}."
        s = p + "self_attn."
        blk = {}
        for name, rows in (
            ("q_proj", DQ),
            ("k_proj", DK),
            ("v_proj", DK),
            ("o_proj", 24 * R * RB),
        ):
            wf = W[s + name + ".weight"]
            b = q41_blocks(np.pad(wf, ((0, rows - wf.shape[0]), (0, 0))))
            dq = dequant(b, *wf.shape)
            errs.append(
                (f"{l}.{name}", float(np.linalg.norm(dq - wf) / np.linalg.norm(wf)))
            )
            blk[name] = grouped(b)
        wa[l] = pack_wa(blk["q_proj"], blk["k_proj"], blk["v_proj"], blk["o_proj"])
        gu = []
        for name in ("gate_proj", "up_proj"):
            wf = W[p + "mlp." + name + ".weight"]
            b = q41_blocks(wf)
            errs.append(
                (
                    f"{l}.{name}",
                    float(
                        np.linalg.norm(dequant(b, *wf.shape) - wf) / np.linalg.norm(wf)
                    ),
                )
            )
            gu.append(grouped(b))
        wgu[l] = np.concatenate(gu)
        wf = W[p + "mlp.down_proj.weight"]
        b = q41_blocks(np.pad(wf, ((0, NRG_DN * R * RB - D), (0, 0))))
        errs.append(
            (
                f"{l}.down_proj",
                float(np.linalg.norm(dequant(b, *wf.shape) - wf) / np.linalg.norm(wf)),
            )
        )
        wdn[l] = grouped(b)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            small[f"{l}.b{name[0]}"] = W[s + name + ".bias"]
        for name in ("q_norm", "k_norm"):
            small[f"{l}.{name}"] = W[s + name + ".weight"]
        small[f"{l}.n1"] = W[p + "input_layernorm.weight"]
        small[f"{l}.n2"] = W[p + "post_attention_layernorm.weight"]
        log(f"packed {arch} layer {l + 1}/{LAYERS} ({time.time() - t0:.0f} s)")
    small["norm"] = W["norm.weight"]
    for a in (wa, wgu, wdn):
        a.flush()
    np.savez(tmp / "small.npz", **small)
    worst = max(errs, key=lambda e: e[1])
    (tmp / "manifest.json").write_text(
        json.dumps(
            dict(
                source=src,
                status="prepared",
                q41_rel_err_max=worst,
                q41_rel_err_mean=float(np.mean([e[1] for e in errs])),
            ),
            indent=1,
        )
        + "\n"
    )
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    log(
        f"{arch}: packed in {time.time() - t0:.0f} s, Q4_1 rel error mean "
        f"{np.mean([e[1] for e in errs]):.4f}, worst {worst}"
    )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--arch", choices=tuple(DRAFTERS), nargs="+", default=list(DRAFTERS)
    )
    ap.add_argument("--out", help="output directory (one arch)")
    a = ap.parse_args()
    for arch in a.arch:
        print(prepare(arch, a.out if len(a.arch) == 1 else None))


if __name__ == "__main__":
    main()
