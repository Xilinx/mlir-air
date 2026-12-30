#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gemma4_e2b_q4nx full inference -- NPU prefill + fused per-layer-embedding decode.

Reproduces FastFlowLM's Gemma4-E2B (text) end to end on the NPU:

  prefill: the fused prefill in fused_prefill/ (--fused-prefill), or the per-op
    prefill in gemma4_e2b_q4nx_prefill.py. Either returns the per-layer
    roped-K / normed-V KV seed and the greedy first token.
  decode: FusedDecoder on the fused_decode_ple engine, appending each new
    token's K/V in place.

`--numpy-prefill` swaps the NPU prefill for gemma4_e2b_q4nx_weights.forward_prompt,
the CPU oracle the prefill is gated against. Minutes, not seconds; it is a
debugging fallback, not a mode to benchmark.

TWO THINGS ARE SPECIFIC TO THIS MODEL and have no analogue in the sibling drivers:

  Mixed head dims in one uniform cache. Every KV row on device is REGION_W=512
  wide = DH_A, one copy of the single MQA head that both attention CUs read
  (the copy the device appends for the second CU is never read). A sliding
  layer's head is only 256 wide and does NOT sit contiguously in its
  512-wide slot: it is scattered as [real_lo | zeros | real_hi | zeros] so the
  rope kernel's fixed (i, i+256) pairing lands on the real (i, i+128) pairs.
  seed_kv() is the only place that knows this, and getting it wrong does not
  raise -- it seeds plausible garbage.

  The PLE branch. A third sub-layer after the FFN whose input comes from the token
  EMBEDDING, not from the layer's hidden state. It needs two extra BOs (pw, px)
  that the non-PLE engine has no arguments for, and the per-token embedding slice
  is patched into each layer's PLE slab every step.

Run:
  python3 gemma4_e2b_q4nx_inference.py                 # Paris gate (greedy)
  python3 gemma4_e2b_q4nx_inference.py --prompt "The capital of France is" --n-tokens 12
  python3 gemma4_e2b_q4nx_inference.py --numpy-prefill # CPU-oracle prefill instead

Needs a full-depth decode build in this directory: `make compile-decode-elf`,
or with DECODE_ELF=0 `make compile-decode-full`. The per-layer gate's template
is a one-layer build and will not serve a token.
"""

import argparse
import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PE = _HERE.parent.parent  # programming_examples
_DEC = _PE / "fused_decode_ple"  # the PLE fork of the decode engine
_FD = _PE / "fused_decode"  # decode_elf / decode_insts_gen / decode_staircase
sys.path.insert(0, str(_HERE))
import gemma4_e2b_q4nx_weights as _gw  # noqa: E402

# HF repo id of the self-contained model.q4nx bundle, or a local dir/file
# (gemma4_e2b_q4nx_weights.resolve_q4nx_model resolves all three).
MODEL_DEFAULT = _gw.MODEL_DEFAULT
_VARIANT = _gw.VARIANTS[_gw.VARIANT]
# <bos> + "The capital of France is". The Gemma4 tokenizer does not add <bos>, so
# it is prepended by hand -- exactly as gemma4_e2b_q4nx_prefill._main and
# run_reference.py do, or the two paths score different prompts.
PARIS_PROMPT = [2, 818, 5279, 529, 7001, 563]
PARIS_FIRST = 9079  # ' Paris'
# The greedy continuation, CONFIRMED AGAINST THE CPU ORACLE rather than merely
# recorded from a device run: gemma4_e2b_q4nx_weights.forward_prompt, re-run on
# the growing prompt, emits exactly [9079, 236761, 106] -- " Paris." then
# <end_of_turn>.
#
# Two tokens is a short sequence, which is why PARIS_STOP is part of the gate:
# the run must also STOP where the oracle stops, so all three of the model's
# decisions are covered. The failure this exists to catch is a correct first
# token -- which comes from the PREFILL -- followed by plausible garbage from the
# decode. Seeding the KV cache without the padded-head interleave produced
# exactly that: ' Parisнии est le Humदा is a het de'.
PARIS_GREEDY = [9079, 236761]
PARIS_STOP = 106  # <end_of_turn>; the run must also STOP where the oracle stops
EOS_IDS = (1, 106)  # <eos>, <end_of_turn>

# Where the decode builds live: `make compile-decode-elf` and
# `make compile-decode-full` write here, and so does the sweep. With several
# template pairs present the generator picks the smallest calibrated window
# covering the session's reach.
_DECODE_DIR = Path(os.environ.get("Q4NX_GEMMA4_DECODE_DIR", str(_gw.MODEL_DIR)))
# The packed decode weights. Repo-local and keyed on the geometry that shaped
# them, because a cache packed for a different layer count or vocab chunking is
# not detectably wrong at dispatch time -- it just feeds the kernels the wrong
# blocks.
_WCACHE_DIR = Path(
    os.environ.get("Q4NX_GEMMA4_WCACHE_DIR", str(_gw.MODEL_DIR / ".decode_wcache"))
)
VOCAB_CHUNK_I2 = str(_VARIANT["VOCAB_CHUNK_I2"])


_elf = None  # fused_decode/decode_elf.py, loaded on first use


def _load_elf_mod():
    global _elf
    if _elf is None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "decode_elf", str(_FD / "decode_elf.py")
        )
        _elf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_elf)
    return _elf


def _elf_on():
    """Full-ELF decode (`make compile-decode-elf`) unless DECODE_ELF=0, which
    selects the xclbin templates. Same switch as the other fused_decode models."""
    return _load_elf_mod().elf_on()


def _fused_build():
    """$FUSED_PREFILL_DIR (the Makefile sets it) if it holds a fused prefill
    build, else None: the per-op prefill."""
    d = os.environ.get("FUSED_PREFILL_DIR")
    return d if d and os.path.isfile(os.path.join(d, "manifest.json")) else None


def _load_builder(uni_dec, attn_maxl, kv_src):
    """Import fused_decode_ple with this build's geometry in the environment.

    Delegated to validate_layer_npu rather than restated: the layer gate and the
    token driver MUST configure the builder identically or they are scoring and
    running two different designs.
    """
    import validate_layer_npu as vln

    return vln._load_fd(uni_dec, attn_maxl, kv_src=kv_src)


def _wcache_path(uni_dec, fingerprint):
    """Cache path, keyed on the geometry AND the bundle it was packed from.

    The fingerprint is load-bearing, not decoration: without it, pointing
    Q4NX_MODEL_SOURCE at a different bundle -- or FLM re-exporting one at the
    same source -- silently reuses the old packed weights. Nothing downstream
    catches that; the layer-count and LM-head checks below still pass and the
    dispatch completes, running a different model than the caller asked for.
    """
    return (
        _WCACHE_DIR
        / f"decode_uni{uni_dec}_v{VOCAB_CHUNK_I2}_perclass_swa_hm_packed_{fingerprint}.npz"
    )


def _npz_member(z, name):
    """Array `name` of the open npz `z`, unread: (file at its data, shape,
    dtype). The caller closes the file."""
    import numpy as np

    f = z.zip.open(name + ".npy")
    version = np.lib.format.read_magic(f)
    read = (
        np.lib.format.read_array_header_1_0
        if version == (1, 0)
        else np.lib.format.read_array_header_2_0
    )
    shape, fortran, dtype = read(f)
    if fortran:
        f.close()
        raise RuntimeError(f"{name} is Fortran-ordered in the weight cache")
    return f, shape, dtype


def _npz_member_to_bo(z, name, bo, chunk=64 << 20):
    """Copy array `name` of the npz `z` into `bo` from offset 0, `chunk` bytes
    at a time, so the array is never all in host memory besides the BO."""
    import numpy as np

    f, shape, dtype = _npz_member(z, name)
    with f:
        nbytes = int(np.prod(shape)) * dtype.itemsize
        off = 0
        while off < nbytes:
            buf = f.read(min(chunk, nbytes - off))
            if not buf:
                raise RuntimeError(
                    f"{name} in the weight cache is truncated: {off} of {nbytes} "
                    f"bytes. Delete the cache and re-run to repack it."
                )
            bo.write(np.frombuffer(buf, np.uint8), off)
            off += len(buf)


def _ensure_wcache(model, fd, uni_dec, qm, verbose=True):
    """Return the packed decode weight cache, building it once if absent.

    pack_vocab=True is what separates this from the layer gate's cache: the gate
    never reads logits and deliberately fills the vocab region with a nonzero
    pattern, so its cache cannot produce a token.
    """
    import gemma4_e2b_q4nx_requant as rq
    import numpy as np

    path = _wcache_path(uni_dec, qm.fingerprint())
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if verbose:
            print(
                f"[inference] packing decode weights -> {path} "
                f"(one-time, {uni_dec} layers + LM head)",
                flush=True,
            )
        rq.build_requant_cache(
            model, fd, str(path), layers=list(range(uni_dec)), pack_vocab=True
        )
    z = np.load(str(path))
    if not int(z["has_vocab"]):
        raise RuntimeError(
            f"{path} was packed WITHOUT the LM head (pack_vocab=False), so it "
            f"cannot produce a token. Delete it and re-run."
        )
    if list(z["layers"]) != list(range(uni_dec)):
        raise RuntimeError(
            f"{path} holds layers {list(z['layers'])}, not 0..{uni_dec - 1}. "
            f"Delete it and re-run."
        )
    return z


class FusedDecoder:
    """Gemma4-E2B fused decode, every layer plus the LM head per dispatch.

    One build serves every L in [1, ATTN_MAXL]. With the full ELF (the
    elf_mode branch) L reaches the device as scratchpad parameters; with
    DECODE_ELF=0 DecodeInstsGen patches the xclbin's L-dependent instruction
    words per token. Weights, PLE slabs and the KV cache are uploaded once; the
    kernel appends each new token's K/V in place.
    """

    def __init__(self, model=MODEL_DEFAULT, max_L=None, verbose=True):
        import numpy as np
        from ml_dtypes import bfloat16
        import pyxrt as xrt
        import gemma4_e2b_q4nx_weights as gw

        self.np, self.bf16, self.xrt, self.gw = np, bfloat16, xrt, gw

        sys.path.insert(0, str(_FD))
        self.elf_mode = _elf_on()
        if self.elf_mode:
            # ATTN_MAXL comes from the build, not the driver.
            stamp = _DECODE_DIR / "decode_scratchpad.maxl"
            if not stamp.exists():
                raise RuntimeError(
                    f"the full-ELF decode needs decode_scratchpad.maxl in "
                    f"{_DECODE_DIR}; run `make compile-decode-elf`, or set "
                    "DECODE_ELF=0 for the xclbin templates"
                )
            self.ATTN_MAXL = int(stamp.read_text().split()[0])
        else:
            from decode_insts_gen import DecodeInstsGen
            import decode_staircase as stair

            self._stair = stair
            self.gen = DecodeInstsGen(str(_DECODE_DIR), max_L)
            self.windows = stair.resolve_windows(self.gen)
            self.ATTN_MAXL = max(self.windows)
        self.maxL = min(int(max_L), self.ATTN_MAXL) if max_L else self.ATTN_MAXL

        # Every model layer is a decode wave, in order. A KV-shared layer
        # projects no K/V of its own and reads the wave kv_source_layer() names.
        # The cache has slabs only for owning waves plus one scratch slab, so a
        # layer's slab is fd.KV_SLOT_RD[L], not L.
        self.UNI = gw.NUM_LAYERS
        Ls = list(range(self.UNI))
        kv_src = [Ls.index(gw.kv_source_layer(L)) for L in Ls]
        fd = _load_builder(self.UNI, self.ATTN_MAXL, kv_src)
        # The builder is configured from the environment; the xclbin on disk was
        # built from some OTHER invocation of it. If the two disagree the BO
        # layout is wrong and nothing says so -- the dispatch completes.
        if fd.UNI_DEC != self.UNI or fd.ATTN_MAXL != self.ATTN_MAXL:
            raise RuntimeError(
                f"decode template in {_DECODE_DIR} is ATTN_MAXL={self.ATTN_MAXL} "
                f"but the builder reports UNI_DEC={fd.UNI_DEC} "
                f"ATTN_MAXL={fd.ATTN_MAXL} (want UNI_DEC={self.UNI}). The layer "
                "gate builds a one-layer template; run "
                + (
                    "`make compile-decode-elf`."
                    if self.elf_mode
                    else "`make compile-decode-full`."
                )
            )
        if not getattr(fd, "PLE", False):
            raise RuntimeError("builder came back without the PLE branch")

        self.K, self.DH_A = fd.K, fd.DH_A
        self.UNI_LM = fd.UNI_LM
        self.REGION_W, self.NGRP = fd.REGION_W, fd.NGRP
        self.KV_LAYER = fd.KV_LAYER
        self.KV_SLABS, self.KV_SLOT = fd.KV_SLABS, fd.KV_SLOT_RD
        self.KV_OWNERS = [L for L in Ls if fd.KV_SLOT_WR[L] == fd.KV_SLOT_RD[L]]
        self.SWA = {L for L in range(self.UNI) if fd.arm_of_layer(L) & fd.SWA_ARM_BIT}
        self.PLE_LAYER = fd.PLE_LAYER
        self.PLE_EMB_OFF, self.PLE_NORMW_OFF = fd.PLE_EMB_OFF, fd.PLE_NORMW_OFF
        self.VOCAB_SIZE, self.VP = fd.VOCAB_SIZE, fd.VOCAB_SIZE_PADDED
        self.decode_y = (fd.HOST_ROUNDS + fd.LAYER_RNDS) * fd.PAYLOAD
        self.ny = self.decode_y + self.UNI_LM * self.VP
        # the per-layer slabs, then the LM head
        self.n_w = fd.W_DEC + self.UNI_LM * fd.VOCAB_W_BLOCKS * fd.BLOCK_BF16
        # RMS BO: [UNI per-layer 5-norm slabs | UNI per-layer rope_w slabs | final_norm]
        self._rope_base = self.UNI * fd.RMS_LAYER
        self._RMS_SIZE = self._rope_base + self.UNI * fd.ROPE_W_LEN + self.K

        self.qm = gw.Q4nxModel(model)
        self.rope_freqs = self.qm.rope_freqs()
        self.final_norm = np.asarray(self.qm.globals()["final_norm"], bfloat16)

        z = _ensure_wcache(model, fd, self.UNI, self.qm, verbose)
        # Not loaded: `W` is most of the model, and loading it before copying it
        # into its BO held it twice -- 2.7 GB more at the peak on E4B.
        f, w_shape, _ = _npz_member(z, "W")
        f.close()
        if int(np.prod(w_shape)) != self.n_w:
            raise RuntimeError(
                f"weight cache holds {int(np.prod(w_shape))} elements, "
                f"the build wants {self.n_w}"
            )
        self.QNORM = [z["QNORM"][i].view(bfloat16) for i in range(self.UNI)]
        self.KNORM = [z["KNORM"][i].view(bfloat16) for i in range(self.UNI)]
        self.rms_slabs = np.concatenate(
            [
                z[f"RMS_{n}"][i].view(bfloat16)
                for i in range(self.UNI)
                for n in ("in", "post_attn", "pre_ffn", "post_ffn", "post_ple")
            ]
        )
        assert self.rms_slabs.size == self._rope_base, (
            self.rms_slabs.size,
            self._rope_base,
        )
        self.ple = z["PLE"].view(bfloat16).copy().reshape(self.UNI, self.PLE_LAYER)

        kind = "ELF" if self.elf_mode else "xclbin"
        print(
            f"[decode] gemma4-{_gw.VARIANT} ONE {kind}: ATTN_MAXL={self.ATTN_MAXL}, serves "
            f"L in [1,{self.maxL}]; {self.UNI} layers + PLE + lm-head/dispatch",
            flush=True,
        )

        self.dev = xrt.device(0)
        TO = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        from kv_bos import KVBuffers

        # Buffer args other than the KV cache; KVBuffers allocates that, and its
        # first buffer goes in the kvc slot.
        sizes = (
            self.K,
            self.n_w,
            self._RMS_SIZE,
            self.ny,
            None,
            self.UNI * self.PLE_LAYER,
            self.K,
        )
        if self.elf_mode:
            self._elfdec = _load_elf_mod().ElfDecode(
                _DECODE_DIR, self.dev, xrt, self.REGION_W
            )
            # An ELF kernel has no instruction argument to group BOs against.
            mk = lambda n, a: xrt.ext.bo(self.dev, n)
        else:
            self._kern = stair.open_windows(self.dev, xrt, self.gen, self.windows)
            self.kern = self._kern[self.ATTN_MAXL][1]
            g = self.kern.group_id
            HO = xrt.bo.host_only
            mk = lambda n, a: xrt.bo(self.dev, n, HO, g(3 + a))
            self._ist = stair.make_insts_states(
                self.gen, xrt, self.dev, g(1), self.windows
            )
            self._st = self._ist[self.ATTN_MAXL]
            self.ib = self._st["ib"]
        self.kvb = KVBuffers(fd, self.ATTN_MAXL, mk)
        bos = [self.kvb.kvc if n is None else mk(n * 2, i) for i, n in enumerate(sizes)]
        if self.elf_mode:
            self._elfdec.bind(bos + list(self.kvb.extra))
        (
            self.x_bo,
            self.w_bo,
            self.r_bo,
            self.y_bo,
            self.kvc,
            self.pw_bo,
            self.px_bo,
        ) = bos

        _npz_member_to_bo(z, "W", self.w_bo)
        self.w_bo.sync(TO)
        # RMS: norms and final_norm are constants, the rope region is rewritten per
        # token. Written whole once so the per-token patch is only the rope slice.
        rbuf = np.concatenate(
            [
                self.rms_slabs,
                np.zeros(self._RMS_SIZE - self._rope_base - self.K, bfloat16),
                self.final_norm,
            ]
        )
        assert rbuf.size == self._RMS_SIZE, (rbuf.size, self._RMS_SIZE)
        self.r_bo.write(rbuf.view(np.int16), 0)
        self.r_bo.sync(TO)
        self.pw_bo.write(self.ple.reshape(-1).view(np.int16), 0)
        self.pw_bo.sync(TO)
        self.KV = np.zeros((self.KV_SLABS, self.KV_LAYER), dtype=bfloat16)
        self._partial_sync = True

    # ---- host -> device helpers ----

    def _patch(self, bo, arr, elem_off):
        """Write `arr` at `elem_off` and sync just that slice.

        Falls back to a whole-BO sync the first time a ranged sync is refused:
        pyxrt's offset sync is not available on every XRT build, and the PLE and
        rope patches are small slices of an 80 MB and a 500 KB buffer.
        """
        np = self.np
        TO = self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        bo.write(arr.view(np.int16), elem_off * 2)
        if self._partial_sync:
            try:
                bo.sync(TO, arr.size * 2, elem_off * 2)
                return
            except Exception:
                self._partial_sync = False
        bo.sync(TO)

    def seed_kv(self, ks, vs, P):
        """Place the prefill's per-layer K/V into the device cache.

        `ks`/`vs` are PER-LAYER LISTS of (P, n_kv*head_dim), not a stacked array:
        head_dim is 256 on the sliding layers and 512 on the full ones, so they
        do not stack. Each device row is REGION_W wide and holds the CUs' kv
        heads side by side, DH_A each: E4B's two heads, or E2B's single MQA head
        once (both attention CUs are fed from that one copy).

        A 256-wide K head does NOT sit contiguously in its 512-wide slot. Every
        layer is built at the widest layer's geometry and the narrow heads are
        scattered as [real_lo | zeros | real_hi | zeros] so that the rope kernel's
        fixed (i, i+DH_A/2) pairing lands on the real (i, i+128) pairs -- see
        gemma4_e2b_q4nx_requant's module docstring, where that interleave is
        recorded as measured-correct and the contiguous layout as measured-wrong.
        Seeding contiguously does not fail: it produces a correct first token
        (which comes from the prefill) followed by fluent garbage. A sliding
        layer's V head sits at the front of its slot instead.
        """
        np = self.np
        from gemma4_e2b_q4nx_requant import _head_perm

        RW, RS = self.REGION_W, self.ATTN_MAXL * self.REGION_W
        n_kv = RW // self.DH_A
        if P > self.ATTN_MAXL:
            raise ValueError(f"prompt of {P} exceeds ATTN_MAXL={self.ATTN_MAXL}")
        self.KV[:] = 0
        for L in self.KV_OWNERS:
            # _head_perm is the identity at dh == DH_A, so the full layers take
            # the same path rather than a special case.
            dh = self.gw.head_dim(L)
            perm = _head_perm(dh, self.DH_A)
            vperm = np.arange(dh) if L in self.SWA else perm
            for reg, src, p in ((0, ks[L], perm), (1, vs[L], vperm)):
                src = np.asarray(src, np.float32).reshape(P, -1)
                if src.shape[1] != n_kv * dh:
                    raise ValueError(
                        f"layer {L} KV is {src.shape[1]} wide, the device holds "
                        f"{n_kv} heads of {dh}"
                    )
                rows = self.KV[self.KV_SLOT[L], reg * RS : reg * RS + P * RW].reshape(
                    P, RW
                )
                for h in range(n_kv):
                    rows[:, h * self.DH_A + p] = src[:, h * dh : (h + 1) * dh].astype(
                        self.bf16
                    )
        TO = self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        self.kvb.write_layers(np.ascontiguousarray(self.KV).view(np.int16), TO)

    def _rope_slab(self, p):
        """The UNI per-layer rope_w slabs for position p: [cos/sin LUT | q_norm | k_norm].

        Per LAYER, not shared: the sliding layers rotate 256 dims at theta 1e4 and
        the full ones 128 of 512 at theta 1e6 (partial rotary, folded into the
        bundle's rope_freqs divisor). The LUT is DH_A wide with cos in the low half
        and sin in the high half, so a 256-wide layer fills a quarter of each.

        The norms are laid out once. A LUT depends on its layer only through the
        layer class, so per position each class's cos/sin is computed once and
        scattered to its layers.
        """
        np = self.np
        if not hasattr(self, "_rope_tpl"):
            out, cls, off = [], {}, 0
            for L in range(self.UNI):
                seg = [np.zeros(self.DH_A, self.bf16), self.QNORM[L], self.KNORM[L]]
                cls.setdefault(self.gw.is_sliding(L), [L, []])[1].append(off)
                out += seg
                off += sum(a.size for a in seg)
            self._rope_tpl = np.concatenate(out)
            self._rope_cls = []
            for rep, offs in cls.values():
                h = self.gw.head_dim(rep) // 2
                at = np.asarray(offs)[:, None] + np.arange(h)
                self._rope_cls.append((rep, at, at + self.DH_A // 2))
        for rep, at_cos, at_sin in self._rope_cls:
            cos, sin, _dh = self.gw.rope_lut(p, rep, rope_freqs=self.rope_freqs)
            self._rope_tpl[at_cos] = cos.astype(self.bf16)
            self._rope_tpl[at_sin] = sin.astype(self.bf16)
        return self._rope_tpl

    def _ple_embed(self, tok):
        """This token's per-layer embedding slice, [UNI, PLI_D].

        validate_layer_npu.ple_embed for every layer at once -- the bundle's table
        is already scaled (PLE_EMBED_SCALE == 1), and reading it once per token
        rather than once per layer is the only difference.
        """
        np = self.np
        gw = self.gw
        tbl = self.qm.embed_rows("model.per_layer_token_embd.weight", [tok])
        tbl = tbl.reshape(gw.NUM_LAYERS, gw.PLI_D) * gw.PLE_EMBED_SCALE
        return np.asarray(tbl[: self.UNI], self.bf16)

    def dispatch(self, tok, p):
        """One decode step at L=p+1. Returns softcapped logits [VOCAB_SIZE].

        Appends this token's K/V at slot p on-device, and writes the final hidden
        state back into x_bo (which is why x_bo is both an input and an output).
        """
        np, xrt = self.np, self.xrt
        TO = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        FROM = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
        L = p + 1
        if not (1 <= L <= self.maxL):
            raise ValueError(f"position {p} is outside [0,{self.maxL - 1}]")
        if not self.elf_mode:
            insts_size = self._stair.patch_insts(self._st, L, xrt, TO)

        # NO embed re-scale: the q4nx bundle's embed_tokens is already multiplied
        # by sqrt(hidden_size), so EMBED_SCALE is 1.
        x0 = np.asarray(
            self.qm.embed_rows("model.embed_tokens.weight", [tok])[0], self.bf16
        )
        self.x_bo.write(x0.view(np.int16), 0)
        self.x_bo.sync(TO)
        # px is the SAME embedding: the PLE branch's model_proj reads the token
        # embedding, never the running hidden state. Feeding it x would be a
        # plausible-looking model that is not this one.
        self.px_bo.write(x0.view(np.int16), 0)
        self.px_bo.sync(TO)

        emb = self._ple_embed(tok)
        for i in range(self.UNI):
            self._patch(self.pw_bo, emb[i], i * self.PLE_LAYER + self.PLE_EMB_OFF)
        self._patch(self.r_bo, self._rope_slab(p), self._rope_base)

        if self.elf_mode:
            # L goes to the scratchpad; the buffers were bound once.
            st = self._elfdec.dispatch(L, np)
        else:
            # The run's arguments are bound once; they change only with the window.
            key = (id(self.kern), id(self.ib), insts_size)
            if getattr(self, "_run_key", None) != key:
                self._run = xrt.run(self.kern)
                for i, a in enumerate(
                    (3, self.ib, insts_size, self.x_bo, self.w_bo, self.r_bo)
                    + (self.y_bo, self.kvc, self.pw_bo, self.px_bo)
                    + self.kvb.extra
                ):
                    self._run.set_arg(i, a)
                self._run_key = key
            self._run.start()
            st = self._run.wait(60000)
        if not str(st).endswith("COMPLETED"):
            raise RuntimeError(f"decode dispatch pos{p} state={st}")
        _voc_n = self.UNI_LM * self.VP
        self.y_bo.sync(FROM, _voc_n * 2, self.decode_y * 2)
        # Zero-copy view into the BO: bo.read() returns a buffer whose stride
        # metadata is pyxrt-build dependent and .view() on it raises on some runners.
        yv = np.frombuffer(
            self.y_bo.map(), dtype=self.bf16, count=_voc_n, offset=self.decode_y * 2
        ).astype(np.float32)[: self.VOCAB_SIZE]
        cap = self.gw.FINAL_LOGIT_SOFTCAP
        # Monotonic, so it cannot move the argmax -- but it IS the model's output,
        # and anything scoring logits against the CPU reference needs it applied.
        if cap:
            yv /= cap
            np.tanh(yv, out=yv)
            yv *= cap
        return yv

    # Kernels, insts states and BOs are all created against self.dev, but self.dev
    # is assigned first and CPython clears an instance __dict__ in insertion order,
    # so the device would be released before the objects that depend on it. Linux
    # XRT tolerates that; Windows XRT faults with an access violation while the
    # decoder is collected. `ib` and `_st` alias into `_ist`, so they have to be
    # dropped ahead of it or they keep that state (and its cacheable BO) alive past
    # the device.
    _XRT_RELEASE_ORDER = (
        "_run",
        "_elfdec",
        "ib",
        "_st",
        "_ist",
        "px_bo",
        "pw_bo",
        "kvb",
        "kvc",
        "y_bo",
        "r_bo",
        "w_bo",
        "x_bo",
        "kern",
        "_kern",
        "dev",
    )

    def close(self):
        """Release the XRT objects in reverse dependency order."""
        for name in self._XRT_RELEASE_ORDER:
            if name in self.__dict__:
                self.__dict__[name] = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _prefill_npu(prompt, model, seq_len=None):
    """Batched AIR prefill on the NPU -> (ks, vs, first_token, ttft_s).

    ks/vs are the per-layer lists FusedDecoder.seed_kv consumes. The prefill runs
    at a fixed padded seq_len -- every ELF is built for it -- so its cost is
    ~constant in prompt length.

    ttft_s times the prefill dispatch only. Building the engine and load_weights
    (host dequant of the bundle plus the one-time write of every weight into its
    resident BO) are model-load costs paid once per process, reported separately.
    """
    from gemma4_e2b_q4nx_prefill import Gemma4Q4nxPrefill

    seq_len = seq_len or int(os.environ.get("Q4NX_SEQ_LEN", "2048"))
    if len(prompt) > seq_len:
        raise SystemExit(
            f"prompt of {len(prompt)} tokens exceeds the per-op prefill's "
            f"{seq_len} rows; rebuild it with a larger CTX"
        )
    t_load = time.perf_counter()
    pf = Gemma4Q4nxPrefill(
        seq_len=seq_len, cache_dir=os.environ.get("Q4NX_CACHE_DIR") or None
    )
    pf.load_weights(model=model)
    print(
        f"[inference] model load (dequant + resident BOs): "
        f"{time.perf_counter() - t_load:.1f}s",
        flush=True,
    )
    t0 = time.perf_counter()
    logits = pf.prefill(prompt)
    ttft = time.perf_counter() - t0
    ks, vs = pf.kv_stack()
    return ks, vs, int(logits.argmax()), ttft


def _fused_max_len(build_dir):
    """Longest prompt the fused build holds: its manifest's max_len when the
    build fixes one (more than one kv head), else unbounded. Longer prompts take
    the per-op prefill."""
    import json

    m = json.loads((Path(build_dir) / "manifest.json").read_text())
    return m.get("max_len") or float("inf")


def _prefill_fused(prompt, model, build_dir):
    """The one-device chunked prefill (fused_prefill/) -> the same tuple."""
    import types

    sys.modules.setdefault(
        "air_examples", types.ModuleType("air_examples")
    ).__path__ = [str(_PE)]
    from air_examples.llms.gemma4_e2b_q4nx.fused_prefill.runtime import FusedPrefill

    t_load = time.perf_counter()
    pf = FusedPrefill(build_dir, max_len=max(2048, len(prompt)))
    pf.load_weights(model=model)
    print(
        f"[inference] model load (repack + resident BOs): "
        f"{time.perf_counter() - t_load:.1f}s",
        flush=True,
    )
    t0 = time.perf_counter()
    logits = pf.prefill(prompt)
    ttft = time.perf_counter() - t0
    ks, vs = pf.kv_stack()
    pf.suspend()  # release its hw_contexts before the decoder runs
    return ks, vs, int(logits.argmax()), ttft


def _prefill_numpy(prompt, model):
    """The CPU oracle prefill -> the same tuple, for debugging the device path."""
    import numpy as np
    import gemma4_e2b_q4nx_weights as gw

    t0 = time.perf_counter()
    qm = gw.Q4nxModel(model)
    logits, kv = gw.forward_prompt(qm, prompt)
    # forward_prompt keys its cache by SOURCE layer and keeps the kv-head axis;
    # seed_kv wants one (P, n_kv*head_dim) entry per layer.
    ks, vs = [], []
    for L in range(gw.NUM_LAYERS):
        ke, v = kv[gw.kv_source_layer(L)]
        ks.append(np.asarray(ke, np.float32).reshape(len(prompt), -1))
        vs.append(np.asarray(v, np.float32).reshape(len(prompt), -1))
    return ks, vs, int(np.asarray(logits).argmax()), time.perf_counter() - t0


def generate(
    prompt,
    n_tokens,
    model=MODEL_DEFAULT,
    numpy_prefill=False,
    ignore_eos=False,
    fused_prefill=None,
):
    src = (
        "numpy reference" if numpy_prefill else "fused" if fused_prefill else "AIR NPU"
    )
    print(
        f"[inference] {src} prefill (KV seed + first token), "
        f"prompt_len={len(prompt)}...",
        flush=True,
    )
    if numpy_prefill:
        ks, vs, first, ttft = _prefill_numpy(prompt, model)
    elif fused_prefill and len(prompt) <= _fused_max_len(fused_prefill):
        ks, vs, first, ttft = _prefill_fused(prompt, model, fused_prefill)
    else:
        ks, vs, first, ttft = _prefill_npu(prompt, model)
    P = ks[0].shape[0]
    print(
        f"[inference] prefill first token = {first} (Paris={PARIS_FIRST})", flush=True
    )
    # Machine-readable line for bench/extract_perf.py (nightly LLM dashboard).
    print(f"Time to first token (TTFT): {ttft:.3f}s", flush=True)

    dec = FusedDecoder(model=model, max_L=P + n_tokens)
    n_eff = min(n_tokens, dec.maxL - P)
    if n_eff <= 0:
        print(f"[inference] P={P} >= ATTN_MAXL={dec.ATTN_MAXL}; abort", flush=True)
        return [first], None
    dec.seed_kv(ks, vs, P)
    tokens = list(prompt) + [first]
    gen_ids = [first]
    stop = None
    t_dec0 = time.perf_counter()
    for p in range(P, P + n_eff):
        pred = int(dec.dispatch(tokens[p], p).argmax())
        if pred in EOS_IDS and not ignore_eos:
            print(f"[inference] pos{p} L={p + 1} -> EOS ({pred}), stop", flush=True)
            stop = pred
            break
        gen_ids.append(pred)
        if p + 1 >= len(tokens):
            tokens.append(pred)
    t_dec = time.perf_counter() - t_dec0
    n_gen = len(gen_ids) - 1
    if n_gen > 0:
        print(
            f"[inference] decode: {n_gen} tokens in {t_dec:.2f}s "
            f"{n_gen / t_dec:.2f} tok/s ({t_dec / n_gen * 1000:.1f} ms/token)",
            flush=True,
        )
        # Machine-readable lines for bench/extract_perf.py (nightly LLM dashboard).
        print(
            f"[inference] Inference: prompt_len={len(prompt)}, n_tokens={n_gen}",
            flush=True,
        )
        print(f"Tokens/second: {n_gen / t_dec:.2f}", flush=True)
    dec.close()
    return gen_ids, stop


def _first_diff(got, want):
    """Index of the first differing token, or the length of the shorter run."""
    for i, (g, w) in enumerate(zip(got, want)):
        if g != w:
            return i
    return min(len(got), len(want))


def _paris_verdict(gen_ids, stop):
    """(lines, ok) for the Paris gate.

    The misses are kept apart because they point at different halves: the first
    token comes out of the PREFILL, the continuation and the stop out of the
    DECODE loop.
    """
    if not gen_ids or gen_ids[0] != PARIS_FIRST:
        return (
            [f"*** MISS *** first token {gen_ids[:1]}, expected [{PARIS_FIRST}]"],
            False,
        )
    n = min(len(gen_ids), len(PARIS_GREEDY))
    if gen_ids[:n] != PARIS_GREEDY[:n]:
        return (
            [
                f"*** MISS *** decode drifted at token "
                f"{_first_diff(gen_ids, PARIS_GREEDY)}",
                f"    expected {PARIS_GREEDY[:n]}",
                f"    got      {gen_ids[:n]}",
            ],
            False,
        )
    # Only meaningful once the whole recorded run has been generated: a shorter
    # --n-tokens legitimately stops early with stop=None.
    if len(gen_ids) >= len(PARIS_GREEDY) and stop != PARIS_STOP:
        return (
            [
                f"*** MISS *** run ended on {stop}, expected to stop on "
                f"{PARIS_STOP} (<end_of_turn>) after {len(PARIS_GREEDY)} tokens",
            ],
            False,
        )
    return ["*** PARIS ***"], True


def _detok(ids, model=MODEL_DEFAULT):
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model).decode(ids)
    except Exception as e:
        return f"(no detok: {e}) ids={ids}"


def _flat_ids(encoded) -> list:
    """Normalize tokenizer output to a flat list of ints. apply_chat_template may
    return a BatchEncoding (a Mapping, not a dict subclass) and/or batch-nested ids."""
    from collections.abc import Mapping

    import numpy as np

    if hasattr(encoded, "input_ids"):  # BatchEncoding
        encoded = encoded.input_ids
    elif isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    return [int(t) for t in np.asarray(encoded).reshape(-1)]


def format_prompt(tokenizer, prompt: str, model_variant: str) -> list:
    """Instruct variants get the chat template; base variants get raw text."""
    if model_variant == "instruct" and getattr(tokenizer, "chat_template", None):
        return _flat_ids(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
    return _flat_ids(tokenizer(prompt)["input_ids"])


def main():
    ap = argparse.ArgumentParser(description="gemma4_e2b_q4nx full inference")
    ap.add_argument("--prompt", type=str, default=None, help="prompt text")
    ap.add_argument("--prompt-ids", type=str, default=None, help="comma-separated ids")
    ap.add_argument("--n-tokens", type=int, default=9, help="tokens to generate")
    ap.add_argument(
        "--model", type=str, choices=["base", "instruct"], default="instruct"
    )
    ap.add_argument(
        "--model-source",
        dest="model_source",
        type=str,
        default=MODEL_DEFAULT,
        help="model.q4nx dir/path",
    )
    ap.add_argument(
        "--numpy-prefill",
        action="store_true",
        help="seed the KV cache with the CPU reference forward instead of the AIR "
        "NPU prefill (the oracle it is gated against; minutes, not seconds)",
    )
    ap.add_argument(
        "--fused-prefill",
        metavar="BUILD_DIR",
        default=_fused_build(),
        help="prefill on this `make compile-fused-prefill` build (default: "
        "$FUSED_PREFILL_DIR if it holds one; '' selects the per-op prefill)",
    )
    ap.add_argument(
        "--gate",
        action="store_true",
        help="exit non-zero unless the Paris continuation matches",
    )
    ap.add_argument(
        "--ignore-eos",
        action="store_true",
        help="keep generating past <eos>/<end_of_turn>. FOR THROUGHPUT ONLY: this "
        "model answers the Paris prompt in two tokens and then stops, so a tok/s "
        "figure taken from a run that honours EOS is dominated by per-call setup "
        "rather than by decode. The text past the stop is not meaningful.",
    )
    args = ap.parse_args()

    if args.prompt_ids:
        prompt = [int(x) for x in args.prompt_ids.split(",")]
    elif args.prompt:
        from transformers import AutoTokenizer

        # An -IT bundle wants its turn markers: an instruction handed over as
        # raw text is out of distribution and decodes to list scaffolding with
        # no content. The template carries <bos>; the base path prepends it.
        tk = AutoTokenizer.from_pretrained(args.model_source)
        prompt = format_prompt(tk, args.prompt, args.model)
        if args.model != "instruct":
            prompt = [2] + prompt
    else:
        prompt = PARIS_PROMPT
    print(f"[inference] prompt = {len(prompt)} tokens: {prompt}", flush=True)

    gen_ids, stop = generate(
        prompt,
        args.n_tokens,
        model=args.model_source,
        numpy_prefill=args.numpy_prefill,
        ignore_eos=args.ignore_eos,
        fused_prefill=args.fused_prefill,
    )
    print("=" * 60)
    print(f"[inference] gen ids: {gen_ids}")
    print(f"[inference] TEXT: {_detok(gen_ids, args.model_source)!r}")
    ok = True
    # --ignore-eos deliberately runs past the stop, so the recorded continuation
    # no longer describes the run and the verdict would be a false MISS.
    if prompt == PARIS_PROMPT and not args.ignore_eos:
        lines, ok = _paris_verdict(gen_ids, stop)
        for line in lines:
            print(line)
    return 0 if (ok or not args.gate) else 1


if __name__ == "__main__":
    sys.exit(main())
