# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Checks of the NPU drafters (drafter_npu.py) against float64 references
and drafter_torch.py.

--unit: each program of one layer on random rows against a float64
reference over the Q4_1 weights the device holds: the attention half (QKV,
q/k norm, RoPE, non-causal attention over a seeded context, O) at several P,
with the new K/V rows read back from the device cache; gate/up; down.

--real: real contexts. The speculative loop of stage_dflare.py (NPU fused
verify for the taps, the torch drafter on the iGPU driving the blocks) on the
benchmark prompts; every round the NPU drafter drafts the same block on the
same context (its own prepass of the same taps): top-1 agreement of rows 1..7,
logits cosine, the torch top-2 gap where they disagree, and the acceptance
the NPU draft would have had; after each prefill, the NPU prepass's device
cache against the torch drafter's context K/V. Needs venv-e2e (ROCm torch).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kernel_tests"))

import model_b8 as M  # noqa: E402

g = M.g
TOK, D = M.TOK, M.D


def unit_refs(arch, l, d):
    """Float64 weights of layer l as the device holds them (Q4_1
    dequantized) and its small tensors."""
    import prepare_draft as PD
    import attn16 as A

    small = dict(np.load(d / "small.npz"))
    W = PD.load_bf16(PD.snapshot(arch))
    s = f"layers.{l}.self_attn."
    out = {}
    for name, rows in (
        ("q_proj", M.DQ),
        ("k_proj", M.DK),
        ("v_proj", M.DK),
        ("o_proj", 3072),
    ):
        wf = W[s + name + ".weight"]
        b = PD.q41_blocks(np.pad(wf, ((0, rows - wf.shape[0]), (0, 0))))
        out[name] = PD.dequant(b, *wf.shape).astype(np.float64)
    for name in ("gate_proj", "up_proj", "down_proj"):
        wf = W[f"layers.{l}.mlp.{name}.weight"]
        out[name] = PD.dequant(PD.q41_blocks(wf), *wf.shape).astype(np.float64)
    return out, small


def attn_reference(Wl, small, l, x1, kc, vc, P, cos, sin):
    """o_proj(attention) without bias of x1 [8, D] at P .. P + 7 over context
    (kc, vc) [P, 8, 64] plus the block, non-causal; and the new (k, v)."""
    x = sum(M.two_limbs(x1)).astype(np.float64)
    q = (x @ Wl["q_proj"].T + small[f"{l}.bq"]).reshape(TOK, 64, 64)
    k = (x @ Wl["k_proj"].T + small[f"{l}.bk"]).reshape(TOK, 8, 64)
    v = (x @ Wl["v_proj"].T + small[f"{l}.bv"]).reshape(TOK, 8, 64)

    def norm(t, w):
        return t / np.sqrt((t * t).mean(-1, keepdims=True) + 1e-5) * w

    def rope(t):
        c, s_ = cos[:, None].astype(np.float64), sin[:, None].astype(np.float64)
        a, b = t[..., :32], t[..., 32:]
        return np.concatenate([a * c - b * s_, b * c + a * s_], -1)

    q = rope(norm(q, small[f"{l}.q_norm"]))
    k = rope(norm(k, small[f"{l}.k_norm"]))
    K = np.concatenate([kc, k]).astype(np.float64)
    Vv = np.concatenate([vc, v]).astype(np.float64)
    Kr, Vr = np.repeat(K, 8, 1), np.repeat(Vv, 8, 1)
    sc = np.einsum("thd,khd->htk", q, Kr) / 8
    p = np.exp(sc - sc.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    o = np.einsum("htk,khd->thd", p, Vr).reshape(TOK, -1)
    return o @ Wl["o_proj"].T, k, v


def unit(arch, positions, l, log=print):
    import drafter_npu as DN
    import prepare_draft as PD

    w = g.GptOssQ4nx()
    dr = DN.DrafterNPU(arch, w, head=False, log=log)
    d = PD.prepare(arch)
    Wl, small = unit_refs(arch, l, d)
    rng = np.random.default_rng(1)
    res, ok = [], True
    for P in positions:
        # a context of P rows: K after norm (unit rms x k_norm) and RoPE, V
        kc = rng.standard_normal((P, 8, 64)).astype(np.float32)
        kc = kc / np.sqrt((kc * kc).mean(-1, keepdims=True)) * small[f"{l}.k_norm"]
        cosc, sinc = dr.rope(np.arange(P))
        import prepass as PP

        kc = PP.rope_ref(PP.bf(kc), cosc, sinc)
        vc = PP.bf(rng.standard_normal((P, 8, 64)) * 0.5)
        m = dr.kvm[l * DN.KV_N : (l + 1) * DN.KV_N]
        m[:] = 0
        DN.write_rows(DN.kv_blocks(m), kc, vc, 0) if P else None
        dr.KV.sync(dr.b.TO, DN.KV_N, l * DN.KV_N)
        x1 = rng.standard_normal((TOK, D)) * rng.uniform(0.5, 2, D)
        # the dispatch alone
        cos, sin = dr.rope(np.arange(P, P + TOK))
        from ml_dtypes import bfloat16

        bl = dr.blm.view(bfloat16).reshape(DN.LAYERS, 4, 2, 2, 1024)
        bl[:, :, :, 0] = DN.pack_rws(cos, sin)
        dr.BL.sync(dr.b.TO)
        xt = DN.V.to_tiles2(x1)
        dr.xam[: xt.nbytes] = xt.view(np.uint8)
        dr.XA.sync(dr.b.TO, xt.nbytes, 0)
        run, pad = dr.att_runs[l]
        dr.att.scalars(pad, dict(enumerate(DN.attn_scalars(P), 5)))
        t0 = time.perf_counter()
        dr.att.go(run, True)
        ms = (time.perf_counter() - t0) * 1e3
        dr.YA.sync(dr.b.FROM)
        o = DN.A.from_device(dr.yam.view(np.float32))
        o_ref, k_ref, v_ref = attn_reference(Wl, small, l, x1, kc, vc, P, cos, sin)
        kd, vd = dr.read_kv(l, P + TOK)
        _, ro = M.compare(o, o_ref)
        _, rk = M.compare(kd[P:], k_ref)
        _, rv = M.compare(vd[P:], v_ref)
        same = bool(np.array_equal(kd[:P], kc) and np.array_equal(vd[:P], vc))
        good = ro < 2e-2 and rk < 1e-2 and rv < 1e-2 and same
        ok &= good
        r = dict(
            P=P, rel_o=ro, rel_k=rk, rel_v=rv, prefix_intact=same, ms=ms, passed=good
        )
        res.append(r)
        log(
            f"attn layer {l} P={P}: o rel {ro:.2e}, new k {rk:.2e} v {rv:.2e}, "
            f"prefix intact {same}, {ms:.2f} ms: {'PASS' if good else 'FAIL'}"
        )
    # gate/up and down
    x2 = rng.standard_normal((TOK, D))
    xt = DN.V.to_tiles2(x2)
    dr.xgm[: xt.nbytes] = xt.view(np.uint8)
    dr.XG.sync(dr.b.TO, xt.nbytes, 0)
    dr.gu.go(dr.gu_runs[l], True)
    dr.YG.sync(dr.b.FROM)
    y = (
        dr.ygm.view(np.float32)
        .reshape(PD.NRG_GU, 4, TOK, 32)
        .transpose(2, 0, 1, 3)
        .reshape(TOK, -1)
    )
    xx = sum(M.two_limbs(x2)).astype(np.float64)
    ref = np.concatenate([xx @ Wl["gate_proj"].T, xx @ Wl["up_proj"].T], 1)
    _, rg = M.compare(y, ref)
    hm = rng.standard_normal((TOK, PD.FFN))
    xt = DN.V.to_tiles2(hm)
    dr.xdm[: xt.nbytes] = xt.view(np.uint8)
    dr.XD.sync(dr.b.TO, xt.nbytes, 0)
    dr.dn.go(dr.dn_runs[l], True)
    dr.YD.sync(dr.b.FROM)
    y = (
        dr.ydm.view(np.float32)
        .reshape(PD.NRG_DN, 4, TOK, 32)
        .transpose(2, 0, 1, 3)
        .reshape(TOK, -1)[:, :D]
    )
    ref = sum(M.two_limbs(hm)).astype(np.float64) @ Wl["down_proj"].T
    _, rd = M.compare(y, ref)
    good = rg < 1e-3 and rd < 1e-3
    ok &= good
    res.append(dict(rel_gate_up=rg, rel_down=rd, passed=good))
    log(f"gate/up rel {rg:.2e}, down rel {rd:.2e}: {'PASS' if good else 'FAIL'}")
    return ok, res


def real(arch, per_dataset, max_new, impl, log=print):
    import torch
    import stage_dflare as S
    import layers24 as L
    import drafter_torch as DT
    import drafter_npu as DN

    w = g.GptOssQ4nx()
    vb = L.Fused24(
        w,
        os.environ.get("GPT_OSS_FUSED_ROOT", str(M.BUILD / "layers24")),
        wcache=os.environ.get("GPT_OSS_FUSED_WCACHE", str(M.CACHE / "layers24")),
        head_root=DN.HEAD_ROOT,
        log=log,
    )
    tdr = DT.Drafter(S.DRAFTERS[arch], arch, "cuda")
    thead = S.Head(w)
    ndr = DN.make(impl, arch, w, dev=vb.dev, log=log)
    taps_ids = tuple(tdr.taps)
    assert tuple(ndr.taps) == taps_ids

    class Cap:
        def __call__(self, h):
            self.lg = thead(h)
            return self.lg

    cap = Cap()

    def context(taps, rows, positions):
        tdr.add_context(
            [
                torch.as_tensor(taps[l][rows], dtype=torch.bfloat16).cuda()
                for l in taps_ids
            ],
            torch.as_tensor(positions).cuda(),
        )
        ndr.add_context([np.asarray(taps[l][rows]) for l in taps_ids], positions)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        "openai/gpt-oss-20b", revision=DT.REVISIONS["openai/gpt-oss-20b"]
    )
    cohort = json.loads(S.PROMPTS.read_text())
    cases = [c for c in cohort["cases"] if c["selection_rank"] < per_dataset]
    rows_all, kvrel, prompts = [], [], []
    for c in cases:
        ids = tok.apply_chat_template(c["messages"], add_generation_prompt=True)
        tdr.reset()
        ndr.reset()
        n = len(ids)
        with torch.inference_mode():
            for P in range(0, n, TOK):
                chunk = list(ids[P : P + TOK])
                real_ = len(chunk)
                chunk += [chunk[-1]] * (TOK - real_)
                logits, taps = vb.forward(chunk, P, taps=taps_ids)
                context(taps, slice(0, real_), np.arange(P, P + real_))
            rel = []
            for l in range(DN.LAYERS):
                kd, vd = ndr.read_kv(l, n)
                kt = tdr.kc[l][0].transpose(0, 1).float().cpu().numpy()
                vt = tdr.vc[l][0].transpose(0, 1).float().cpu().numpy()
                rel.append((M.compare(kd, kt)[1], M.compare(vd, vt)[1]))
            kvrel.append(rel)
            log(
                f"{c['id']}: prompt {n}, prepass K/V rel vs torch: k max "
                f"{max(r[0] for r in rel):.2e}, v max {max(r[1] for r in rel):.2e}"
            )
            tokens = [int(np.argmax(logits[real_ - 1]))]
            start = n
            lengths, nacc = [], []
            while len(tokens) < max_new and tokens[-1] not in S.STOP:
                block = torch.full((1, TOK), tdr.mask_id, device="cuda")
                block[0, 0] = tokens[-1]
                pos = torch.arange(start, start + TOK, device="cuda")
                block[0, 1:] = tdr.draft(thead.embed(block[0])[None], pos, cap)
                tl = cap.lg[0].float().cpu().numpy()  # [7, vocab]
                na, nl_ = ndr.draft(tokens[-1], start)
                ids8 = block[0].tolist()
                logits, taps = vb.forward(ids8, start, taps=taps_ids)
                post = logits.argmax(-1)
                accept = int(np.cumprod(np.array(ids8[1:]) == post[:-1]).sum())
                acc_n = int(np.cumprod(np.asarray(na) == post[:-1]).sum())
                ta = tl.argmax(-1)
                srt = np.sort(tl, -1)
                for r in range(TOK - 1):
                    a_, b_ = tl[r].astype(np.float64), nl_[r].astype(np.float64)
                    rows_all.append(
                        dict(
                            agree=bool(ta[r] == na[r]),
                            cos=float(
                                a_ @ b_ / np.linalg.norm(a_) / np.linalg.norm(b_)
                            ),
                            gap=float(srt[r, -1] - srt[r, -2]),
                            row=r + 1,
                        )
                    )
                context(
                    taps, slice(0, accept + 1), np.arange(start, start + accept + 1)
                )
                new = ids8[1 : accept + 1] + [int(post[accept])]
                start += accept + 1
                lengths.append(accept + 1)
                nacc.append(acc_n + 1)
                for t_ in new:
                    tokens.append(t_)
                    if t_ in S.STOP or len(tokens) >= max_new:
                        break
        tau_t, tau_n = np.mean(lengths), np.mean(nacc)
        prompts.append(
            dict(
                id=c["id"],
                rounds=len(lengths),
                tau_torch=tau_t,
                tau_npu_same_path=tau_n,
            )
        )
        recent = rows_all[-7 * len(lengths) :]
        log(
            f"{c['id']}: {len(lengths)} rounds, top-1 agreement "
            f"{np.mean([r['agree'] for r in recent]):.4f}, cos min "
            f"{min(r['cos'] for r in recent):.5f}, tau torch {tau_t:.2f} / NPU on "
            f"the same path {tau_n:.2f}"
        )
    agree = np.mean([r["agree"] for r in rows_all])
    gaps = sorted(r["gap"] for r in rows_all if not r["agree"])
    summ = dict(
        arch=arch,
        impl=impl,
        blocks=len(rows_all) // 7,
        rows=len(rows_all),
        top1_agreement=float(agree),
        top1_agreement_row1=float(
            np.mean([r["agree"] for r in rows_all if r["row"] == 1])
        ),
        logits_cos_mean=float(np.mean([r["cos"] for r in rows_all])),
        logits_cos_min=float(min(r["cos"] for r in rows_all)),
        disagree_torch_gap_median=float(np.median(gaps)) if gaps else None,
        disagree_torch_gap_max=float(max(gaps)) if gaps else None,
        prepass_rel_k_max=float(max(r[0] for p in kvrel for r in p)),
        prepass_rel_v_max=float(max(r[1] for p in kvrel for r in p)),
        tau_torch=float(np.mean([p["tau_torch"] for p in prompts])),
        tau_npu_same_path=float(np.mean([p["tau_npu_same_path"] for p in prompts])),
        prompts=prompts,
    )
    log("SUMMARY " + json.dumps({k: v for k, v in summ.items() if k != "prompts"}))
    ok = (
        agree > 0.9
        and summ["prepass_rel_k_max"] < 2e-2
        and summ["prepass_rel_v_max"] < 2e-2
    )
    return ok, summ


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", default="dflare")
    ap.add_argument("--unit", action="store_true")
    ap.add_argument("--positions", default="0,20,140,600,1100")
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--impl", default="ops", help="ops (per-layer dispatches) or fused")
    ap.add_argument("--per-dataset", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--output")
    a = ap.parse_args()
    ok, res = True, []
    if a.unit:
        ok, res = unit(a.arch, [int(v) for v in a.positions.split(",")], a.layer)
    if a.real:
        ok, res = real(a.arch, a.per_dataset, a.max_new, a.impl)
    if a.output:
        Path(a.output).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
