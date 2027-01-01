# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""A MoE model's routed experts in prefill, on a device of their own built and run with the fused prefill
machinery (shared/fused_prefill): the row-split GEMM (Config(rs=True), device._gemm_rs) on all 32 cores, each Q4_K
weight block dequantized once per core pair and shared through neighbour memory, an expert block's rows in 16-row
groups (mg). The gate | up GEMM's GLU drain writes the down GEMM's A (device.RS_GLU), so a layer's experts are one
gate | up run and one down run (engine.RSEngine.experts).

The device depends only on the model's width and expert width: build it with build.main("experts:<d_model>:<inter>",
[BUILD_DIR, ...]) (build.load_spec), run it with Experts(BUILD_DIR, d_model, inter). A model next to it keeps its own
fused prefill device for the attention and the dense projections.

The experts are held as hostops.q4k_prefill lays out Q4_K blocks: per expert, the gate | up GEMM's 128-row groups
(up slice s, then gate slice s, as the decode's WE holds them), d_model / 256 column blocks each, then the down's
(d_model / 128 row groups of inter / 256 column blocks); Experts.pack lays the gate | up groups out for the GLU
drain (packing.rs_glu_units) on the way in.
"""

import types
from pathlib import Path

from ..fused_prefill import device as D
from ..fused_prefill import hostops as H
from ..fused_prefill import packing as PK
from ..fused_prefill import rs_slots as RX
from ..fused_prefill.engine import RSEngine, built_max_len, expert_slack

GU, DN = "gu", "down"
GROUP = 4 * D.Q4K_PF_BYTES  # one column block of a 128-row group, laid out


def groups(d_model, inter):
    """(gate | up row groups, their column blocks, down row groups, their column blocks) of an expert."""
    return 2 * inter // 128, d_model // 256, d_model // 128, inter // 256


def spec(d_model, inter, max_len=4096):
    """The device's spec (build.py): its GEMMs, every mg of each."""
    from ..fused_prefill.build import attn_points

    shapes = {GU: (d_model, 2 * inter), DN: (inter, d_model)}
    form = {GU: D.RS_GLU, DN: D.RS_GLU_A}

    def config(max_len):
        return D.Config(attn={}, act="silu", q4k=True, rs=True, gcol0=0, gnc=8)

    def rs_shapes():
        return sorted(
            (k, n, D.FMT_Q4K, mg, form[s])
            for s, (k, n) in shapes.items()
            for mg in range(1, D.RS_MG + 1)
        )

    return types.SimpleNamespace(
        SHAPES=shapes,
        max_len=max_len,
        config=config,
        CFG=config(max_len),
        # the build reads a head count; the device has no attention op
        ATTN_POINTS=attn_points(1),
        rs_shapes=rs_shapes,
    )


def build(spec_name, d_model, inter, argv=None):
    """python3 fused_build.py BUILD_DIR [-j N] [--max-len N] of a MoE model: its fused prefill device (spec_name,
    build.load_spec) into BUILD_DIR, its experts device into BUILD_DIR/experts."""
    from ..fused_prefill.build import main

    a = main(spec_name, argv)
    main(
        f"experts:{d_model}:{inter}",
        [str(Path(a.out) / "experts"), "-j", str(a.j)]
        + (["--max-len", str(a.max_len)] if a.max_len else []),
    )


def elf_modules(d_model, inter, layers, experts):
    """The experts' funcs of a model's prefill ELF (rs_slots.modules), for a weight buffer of `layers` layers of
    `experts` experts (Experts.hold)."""
    sp = spec(d_model, inter)
    rg_gu, ncb_x, rg_dn, ncb_h = groups(d_model, inter)
    rows = (
        layers * experts * (rg_gu * ncb_x + rg_dn * ncb_h) * GROUP
        + expert_slack(sp.SHAPES[DN])
    ) // GROUP
    return RX.modules(sp.CFG, sp.SHAPES[GU], sp.SHAPES[DN], rows)


class Experts(RSEngine):
    """The experts device of BUILD_DIR (build.main("experts:<d_model>:<inter>", ...)) on its own hw_context."""

    def __init__(self, build_dir, d_model, inter, threads=8, elf=None):
        """elf: the model's prefill ELF (elf_ctx.ElfCtx, elf_modules' funcs in it): the experts run there, a part's
        jobs of any mg in one call (rs_slots.SlotExperts)."""
        H.build(build_dir, threads)
        sp = spec(d_model, inter)
        max_len = built_max_len(build_dir, sp.max_len)
        super().__init__(build_dir, sp.config(max_len), max_len, elf=elf)
        self.gu, self.dn = sp.SHAPES[GU], sp.SHAPES[DN]
        self.rg_gu, self.ncb_x, rg_dn, ncb_h = groups(d_model, inter)
        self.dn_off = self.rg_gu * self.ncb_x * GROUP  # the down's bytes into an expert
        self.expert_bytes = self.dn_off + rg_dn * ncb_h * GROUP
        self.slots = RX.SlotExperts(self, elf) if elf is not None else None

    def hold(self, layers, experts):
        """The uint8 map of a buffer of `layers` layers of `experts` experts each (hold_experts); pack them in."""
        return self.hold_experts(layers, experts, self.expert_bytes, self.dn)

    def pack(self, units, out):
        """A layer's experts, units [experts, groups, 4, Q4_K block] as the decode's WE holds them, into out (a
        layer's bytes of hold's map)."""
        H.q4k_prefill(PK.rs_glu_units(units, self.rg_gu, self.ncb_x), out=out)

    def run(self, h, top_i, top_v, j, **kw):
        """The routed experts' weighted sum of h [n, d_model] for held layer j (RSEngine.experts)."""
        run = self.slots.experts if self.slots is not None else self.experts
        return run(h, top_i, top_v, j, self.dn_off, self.gu, self.dn, **kw)


def prefill_elf(build_dir, spec_name, d_model, inter, layers, experts, extra=()):
    """The prefill ELF of a MoE model built into build_dir by build(spec_name, d_model, inter, ...): its fused prefill
    device's funcs, the experts' (elf_modules, for `layers` layers of `experts` experts held) and the modules `extra`
    ((text, object directory, aircc options), as AttnO.module gives), in one full ELF on one hw_context
    (elf_ctx.ElfCtx). Built on first use into build_dir/elf, again when any module or linked object changes.
    """
    import hashlib
    import json

    import pyxrt as xrt

    from ..fused_prefill import build as FB
    from ..fused_prefill.elf_ctx import ElfCtx

    build_dir = Path(build_dir)
    texts = [FB.fused_module(FB.load_spec(spec_name))]
    texts += elf_modules(d_model, inter, layers, experts)
    objs, opts = [build_dir, build_dir / "experts"], {}
    for text, obj_dir, o in extra:
        texts.append(text)
        objs.append(Path(obj_dir))
        opts.update(o)
    h = hashlib.sha256("\n".join(texts + [json.dumps(opts, sort_keys=True)]).encode())
    for d in objs:  # the objects the cores link (build_elf links every *.o there)
        for o in sorted(Path(d).glob("*.o")):
            h.update(o.name.encode() + o.read_bytes())
    digest = h.hexdigest()[:16]
    out = build_dir / "elf"
    stamp = out / "digest"
    if not stamp.exists() or stamp.read_text() != digest:
        FB.build_elf(out, texts, objs, opts)
        stamp.write_text(digest)
    return ElfCtx(xrt.device(0), out)
