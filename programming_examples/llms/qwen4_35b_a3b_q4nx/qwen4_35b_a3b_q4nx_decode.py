# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Qwen4-35B-A3B decode on NPU2: Qwen3.6-35B-A3B's wave (qwen36_35b_a3b_q4nx
# _decode.py: one dispatch repeats once per four layers, three Gated DeltaNet
# layers then a full-attention one, every core looping over the four), with
# what Qwen4 changes:
#
#   Hyper-connections. The residual is four float32 streams, and each
#   sublayer's input is their mix (FastFlowLM qwen4_moe_forward.cpp hc_mix,
#   hc_combine). The HC core (2, 2) takes the RMS core's place: it keeps the
#   streams in L1 for the wave, norms them for the mixer's down projection,
#   takes the SiLU between down and up, mixes the up projection's gates round
#   by round into the sublayer's input with the inject sums, and combines the
#   sublayer's output back into the streams (kernels/hcore.cc). Memtile 5
#   stages its float32 records from the host and its side outputs.
#   Q8_0 dense weights. Every dense projection, the mixers' included, is Q8_0,
#   in FastFlowLM's 16-row half-block units (kernels/q8h_mvm.cc), two per 32 x
#   256 block, the routed experts' Q4_K block size: one GEMV array carries
#   both.
#   The MoE output comes to the HC core as the array's down projections'
#   rounds: the GLU core applies each expert's routing weight, and the shared
#   expert's gate sigmoid(x2 . wsg), to its GLU output before the down
#   projection (kernels/glu4.cc), and the HC core sums the rounds into the
#   streams. The HC core takes x2 . wsg (wsg a record) and sends it on.
#   Each core DMA channel carries one buffer, and no memtile channel loops
#   over one buffer among others (the lowering does not keep either one's DMA
#   tasks in step across layers): the HC core sends xn, the SiLU, x and
#   the gate logit in one, the assemble memtile forwards x to the alpha / beta
#   and router core and the logit to the GLU core, memtile 5 sends the HC
#   core its records alone.
#   The n-gram (PLE) block runs on the HC core between a wave's first two
#   layers: the host computes the key and value products of the token's rows
#   (they read only the token ids), the HC core the gates on
#   the streams and the conv and update; it is zero but in wave 0.
#   The GDN output gate is sigmoid(z) (output_gate_type), the gate core's
#   gate_sigmoid after the DeltaNet norm.
#
# The head mixer and the LM head: the host mixes the last layer's streams
# (hc_host.head_mix), and the LM head ELF (lm_head.py) takes that x with its
# norm weight set to rms(x), the identity: Qwen4 has no final norm.
#
# The sparse-attention indexer (FastFlowLM's attn_block; kernels/indexer.cc):
# the attention layer's indexer projections run on the array (RG_IDX rounds
# in its unused q k v rounds) to the indexer core (2, 5), which norms and
# ropes the query heads, scores the layer's pools, selects the top IDX_TOPK
# and sends the selection to both qk cores (attn_qk_blk_sel masks the keys
# of the pools it drops), and sends the token's raw key out. The host keeps
# the pools: when a pool's four raw keys are in, its mean, normed and roped
# at the pool's start, into the indexer blocks
# in front of the K rows (idx_layout), which memtile 3 streams to the
# indexer core before the keys. Until a position has more than IDX_TOPK
# complete pools (P < IDX_DENSE) every pool is selected.
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kernel_tests"))
sys.path.insert(0, str(HERE.parents[1] / "fused_decode"))
# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[1])
]

import common  # noqa: E402
import hc_host as H  # noqa: E402
import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, i32, ui8  # noqa: E402
from air.backend.xrt import XRTBackend  # noqa: E402
from air_examples.llms.shared.decode import layer as DL  # noqa: E402
from air_examples.llms.shared.gdn import decode as GD  # noqa: E402
from air_examples.llms.shared.moe import decode as MD  # noqa: E402
from air_examples.llms.shared.decode.array import MvmArray, Phase  # noqa: E402

# Qwen3.6's RoPE row (its kernel test's rope_weights), on this model's sizes
sys.path.insert(0, str(HERE.parent / "qwen36_35b_a3b_q4nx" / "kernel_tests"))
W.Qwen36Q4nx = W.Qwen4Q4nx
sys.modules.setdefault("qwen36_35b_a3b_q4nx_weights", W)
from rope import rope_weights  # noqa: E402
from rope_core import rope_compute  # noqa: E402

sys.path.pop(0)

# ---- sizes and the tile map (Qwen3.6's, gdn_layer.py / attn_layer.py)
R, RB, CB, BB = 4, 32, 256, W.UNIT
D, HD, HC = W.D, 128, W.HC
NK, NV = W.NK, W.NVH
QKV, DV = W.QKV, NV * HD
NCH = QKV // HD
SLOT = HD + 32
NCOL = 4
COLUMNS, ASM = [0, 1, 6, 7], 2
HC_AT, ROPE_AT, GATE_AT = (2, 2), (2, 3), (2, 4)
CONV_AT, AB_AT, STEP_COL = (5, 2), (5, 3), 4
ROUTER_AT, GLU_AT = (5, 4), (5, 5)
CU_LOC = [(3, 2), (3, 4)]  # each attention unit's qk core; its kv core above
IDX_AT = (2, 5)  # the sparse-attention indexer (attention layers)
CONV, GATE, HCC, GLU, ROPE, ROUTER, IDX = range(7)  # the array's consumers
I, E, TURNS = W.I_EXP, W.N_EXPERTS, W.TOP_K // 4
DH, NQ, NKV = W.DH, W.NQ, W.NKV
DQ, DK = NQ * DH, NKV * DH
NCU, QH = NKV, NQ // NKV
BLK = 16 * DH
S_BLK = ((QH * 16 + 16 + 63) // 64) * 64
PER_WAVE, NG_WAVE = 4, 3
# the first position with more than IDX_TOPK complete pools of IDX_POOL keys
IDX_DENSE = (W.IDX_TOPK + 1) * W.IDX_POOL - 1
assert IDX_DENSE == 2051
# the n-gram block's layer within a wave: the decode sends and runs its records
# there only (memtile 5, the HC core); 1 trip of _j (2 - _j) at _j = 1
PLE_J = W.PLE_LAYER % PER_WAVE
assert PLE_J == 1 and W.PLE_LAYER < PER_WAVE

# rounds of 512 rows: the mixers' down (256 rows, padded) and up, qkv (or an
# attention layer's k, v, q, padded), z (the output gate), ssm_out / o, the
# shared expert's gate/up and down; an expert's (one column's) row groups
RG_HD, RG_HU = 1, HC * D // 512
RG_QKV, RG_Z, RG_O = QKV // 512, DV // 512, D // 512
RG_KV, RG_Q = 2 * DK // 512, DQ // 512
RG_SGU, RG_SDN = 2 * I // 512, D // 512
RG_GU, RG_DN = 2 * I // 128, D // 128
# units per row block: a Q8 block is two units, a Q4_K block one
NU_X, NU_O, NU_HU, NU_SDN = 2 * D // CB, 2 * DQ // CB, 2, 2 * I // CB
NU_HD = 2 * D // CB  # a mixer's down: a column reads one stream (hc_host.mixer_units)
NCB_X, NCB_H = D // CB, I // CB
NRB_R = E // RB
# the router logits on the array: one round, a core's 16 logits over all of
# x, 2 bf16 units per column block (mvm.cc bf16_step16)
RG_RT, NU_RT = 1, 2 * NCB_X
# a column's dense units in phase order, [round x unit][4][UNIT]
PHASES = (
    *((f"hd{s}", RG_HD, NU_HD) for s in range(HC // 2)),
    ("hu", RG_HU, NU_HU),
    ("qkv", RG_QKV, NU_X),
    ("z", RG_Z, NU_X),
    ("o", RG_O, NU_O),
    *((f"hd2{s}", RG_HD, NU_HD) for s in range(HC // 2)),
    ("hu2", RG_HU, NU_HU),
    ("rt", RG_RT, NU_RT),
    ("sgu", RG_SGU, NU_X),
    ("sdn", RG_SDN, NU_SDN),
)
G_DENSE = sum(r * u for _, r, u in PHASES)
# an attention layer's k, v, q take RG_KV + RG_Q of the qkv phase's rounds;
# of the rest, units [U_PAD0, U_PAD1) of a layer (a GDN layer's q k v rows),
# its first U_IDX units carry the attention layer's indexer projections
# (bf16, 8-row quarter units: q [IDX_NH IDX_DH] then k [IDX_DH], RG_IDX
# rounds), the others it neither streams nor reads
RG_PAD = RG_QKV - RG_KV - RG_Q
U_PAD0 = 2 * RG_HD * NU_HD + RG_HU * NU_HU + (RG_KV + RG_Q) * NU_X
U_PAD1 = U_PAD0 + RG_PAD * NU_X
NU_IDX = 4 * NCB_X
RG_IDX = -(-(W.IDX_NH + 1) * W.IDX_DH // 512)
U_IDX1 = U_PAD0 + RG_IDX * NU_IDX
assert RG_IDX == 2 and U_IDX1 <= U_PAD1
assert [n for n, _, _ in PHASES[:4]] == ["hd0", "hd1", "hu", "qkv"]
G_EXP = RG_GU * NCB_X + RG_DN * NCB_H
# the HC core's records a layer: each mixer's norms and rounds
N_HCR = 2 * H.N_MIX
# the misc bf16 tensor: the DeltaNet norm, alpha / beta's A and dt and
# weights
MISC = {}
_at = 0
for _n, _sz in (
    ("dnw", HD),
    ("adt", CB * RB),
    ("ab", 2 * NCB_X * CB * RB),
):
    MISC[_n] = (_at, _at + _sz)
    _at += _sz
MISC_LEN = _at


def idx_layout(maxl):
    """(NPB, NPOOL, NPR): the indexer's pool blocks (16 K rows each, 32
    float32 pools of IDX_DH), its selection's length, the K plane's rows in
    front of the keys (a block of the query's weights, then the pool blocks)."""
    npb = -(-maxl // (4 * 32))
    return npb, 32 * npb, 16 * (npb + 1)


def build_module(waves, maxl):
    """`waves` x (3 GDN layers, then an attention one), for a context of up to
    `maxl` positions."""
    pw, ngw = PER_WAVE, NG_WAVE
    nl, ng = pw * waves, ngw * waves
    assert maxl % 16 == 0
    nb = maxl // 16
    k_ = lambda o, n, s=(): air.extern(  # noqa: E731
        n, link_with=f"{o}.o", scalars=list(s)
    )
    q8 = k_("mvm", "q8h_step", [i32])
    q4 = k_("mvm", "q4k_step", [i32])
    q8s = k_("mvm", "q8h_step_s", [i32, i32])  # on x buffer 1, at an offset
    q8p = k_("mvm", "q8h_step_p", [i32, i32])  # a mixer's down: a stream a column
    q4s = k_("mvm", "q4k_step_s", [i32, i32])
    flush = k_("mvm", "q4k_flush")
    hc_load = k_("hcore", "hc_load", [i32])
    hc_norm = k_("hcore", "hc_norm", [i32])
    hc_dacc = k_("hcore", "hc_down_acc", [i32])
    hc_sgate = k_("hcore", "hc_sgate")
    hc_mix = k_("hcore", "hc_mix", [i32])
    hc_inj = k_("hcore", "hc_inject", [i32])
    hc_comb = k_("hcore", "hc_combine", [i32, i32])
    hc_comb_exp = k_("hcore", "hc_combine_experts", [i32])
    ple_step = k_("hcore", "ple_step", [i32])
    sg_apply = k_("glu4", "shared_gate_apply", [i32])
    glu_s = k_("glu4", "glu_shared_round", [i32])
    glu_e = k_("glu4", "glu_expert_round_sc", [i32, i32])
    conv_k = k_("gdn_prep", "gdn_conv_cache", [i32])
    l2n = k_("gdn_prep", "gdn_l2norm", [i32, i32])
    pack = k_("gdn_prep", "gdn_pack", [i32])
    ab_zero, ab_mvm = k_("ab_router", "ab_zero"), k_("ab_router", "ab_mvm", [i32, i32])
    ab_act = k_("ab_router", "ab_activate")
    r_topk = k_("router", "router_topk_at", [i32, i32])
    r_round = k_("router", "router_logits_round")
    q8rt = k_("mvm", "bf16_step16", [i32])  # the router logits on the array
    # a mixer's up projection, its sigmoid applied (one column block)
    q8sig = k_("mvm", "q8h_step_sig", [i32])
    bf16u = k_("mvm", "bf16_step", [i32])  # the indexer's projections
    i_q = k_("indexer", "idx_q")
    i_score = k_("indexer", "idx_score_blk", [i32, i32])
    i_cur = k_("indexer", "idx_pool_cur", [i32])
    i_sel = k_("indexer", "idx_select_at", [i32, i32])
    assert NU_HU == 2
    r_slot = k_("router", "router_slot", [i32, i32, i32])
    gstep = k_("gdn_decode", "gdn_step_h", [i32, i32])
    z_rd = k_("gate", "z_round", [i32])
    dn = k_("gate", "dn_norm_rhv")
    gsig = k_("gate", "gate_sigmoid", [i32])
    qk = k_("attn_qk", "attn_qk_blk_sel", [i32, i32])
    # the values of the keys no head weights (a dropped pool's) zeroed before
    # BFP16 blocks of 8 keys share an exponent (attn_kv_sel.cc)
    kv = k_("attn_kv_sel", "attn_kv_blk_sel", [i32, i32])
    fin = k_("attn_kv_sel", "attn_kv_fin")
    o_nat = k_("attn_kv_sel", "o_natural")
    # the shared cores' kernels; the GDN output gate is sigmoid(z)
    K = types.SimpleNamespace(
        r_topk=r_topk,
        r_slot=r_slot,
        ab_zero=ab_zero,
        ab_mvm=ab_mvm,
        ab_act=ab_act,
        conv_k=conv_k,
        l2n=l2n,
        pack=pack,
        z_rd=z_rd,
        dn=dn,
        gsilu=gsig,
        gsig=gsig,
    )

    arr = MvmArray(
        row_block=RB,
        block_bytes=BB,
        assemble_col=ASM,
        acc_words=2 * RB,
        columns=COLUMNS,
        shared_x=True,
    )

    WE = air.tensor([nl * E, G_EXP, R, BB], ui8)
    # [wave][layer] streams, as HC core records: a wave takes its input from
    # its predecessor's last layer
    X = air.tensor([waves + 1, pw, HC, H.REC], f32, inout=True)
    WD = air.tensor([nl, NCOL, G_DENSE, R, BB], ui8)
    M = air.tensor([nl, MISC_LEN], bf16)
    HCR = air.tensor([nl, N_HCR, H.REC], f32)
    PLR = air.tensor([waves, pw, H.N_PLE, H.REC], f32)
    CWI = air.tensor([ng, NCH, 7 * HD], bf16)
    SI = air.tensor([ng, NV // 2, 2, R, HD * 32], f32)
    # an attention layer's K plane starts with NPR rows of the indexer's
    # blocks (idx_layout); the V plane's are unused
    NPB, NPOOL, NPR = idx_layout(maxl)
    KV = air.tensor([waves, 2, NPR + maxl, DK], bf16, inout=True)
    RW = air.tensor([waves, 3 * DH], bf16)
    CWO = air.tensor([ng, NCH, 7 * HD], bf16)
    SO = air.tensor([ng, NV // 2, 2, R, HD * 32], f32)
    # the attention layers' raw indexer keys of the token (bf16)
    RAWK = air.tensor([waves, W.IDX_DH], bf16)
    SEQ = air.tensor([], i32, name="L")

    ch = air.channel
    pkt = dict(channel_type="npu_dma_packet")
    m_in, to_hc, xn_ch, xs_ch = ch("MIn"), ch("ToHc"), ch("XN"), ch("XS")
    to_ab, ab_w, out_ch = ch("ToAB"), ch("ABW"), ch("Out")
    to_glu = ch("ToGlu")
    to_asm = ch("ToAsm", **pkt)
    cw_in, cw_out = ch("CWIn"), ch("CWOut")
    kvq_ch = ch("KVQ", size=[1], broadcast_shape=[R])
    s_in, s_out = ch("SIn", size=[R]), ch("SOut", size=[R])
    s_l3, s_l3o = ch("SL3"), ch("SL3Out")
    s_l3b, s_l3ob = ch("SL3B"), ch("SL3OutB")  # odd heads (GD.state_memtile)
    m_dn, o_in = ch("MDn"), ch("OIn")
    og_ch = ch("OG", **pkt)
    rw_in = ch("RwIn")
    q_bc = ch("QBc", size=[1], broadcast_shape=[NCU])
    k_out, v_out = ch("KOut", **pkt), ch("VOut", **pkt)
    k_rd, v_rd = ch("KRd"), ch("VRd")
    idx_in, raw_out = ch("IdxIn"), ch("RawOut")
    sel_ch = ch("Sel", size=[1], broadcast_shape=[NCU])
    k_cu, v_cu = ch("KCu", size=[NCU]), ch("VCu", size=[NCU])
    arr.channels(n_dests=7)

    with air.launch(name="decode", repeat=waves) as launch:

        def body(w):
            ebase = air.rtp(w * (pw * E))
            lbase = air.rtp(w * pw)
            Lp = air.rtp(SEQ.value)
            with air.segment(name="seg", params=[ebase, lbase, Lp]) as seg:

                @seg.body
                def _():
                    def l2(shape, col, dt=bf16):
                        return DL.l2(seg, shape, col, dt)

                    wave_loop, herd = DL.wave_loop, DL.herd

                    def gdn_only(j, body):
                        # body() once for layer j < ngw of the wave, not for the
                        # attention layer: the outer loop runs ngw - j times,
                        # the inner once at a = 0 (loop bounds must be affine in
                        # the loop indices; j // ngw is not)
                        for a in air.sequential(0, ngw - j):
                            for _b in air.sequential(0, 1 - a):
                                body()

                    def att_only(j, body):
                        # body() once for the attention layer (j = ngw)
                        for a in air.sequential(0, j - ngw + 1):
                            for _b in air.sequential(0, 1 - a):
                                body()

                    ab_sh = air.alloc([2 * NV], f32, scope=seg.shared())
                    l1 = MD.moe_l1(seg, E)

                    # ---- memtile 5: the HC core's records, its one input
                    # beside the array's rounds (the wave's input streams, then
                    # per layer each mixer's and the n-gram block's); the
                    # layers' outputs
                    rec5 = l2([H.REC], 5, f32)
                    res5 = l2([HC * D], 5, f32)
                    for _r in air.sequential(0, HC):
                        m_in.get(rec5)
                        to_hc.put(rec5)
                    for _j in wave_loop(pw):
                        # the n-gram records only for the wave's layer
                        # PLE_J (once: _j (2 - _j) trips is 1 at _j = 1, else
                        # zero or negative), then the mixers'
                        for _a in air.sequential(0, _j):
                            for _b in air.sequential(0, 2 - _j):
                                for _r in air.sequential(0, H.N_PLE):
                                    m_in.get(rec5)
                                    to_hc.put(rec5)
                        for _r in air.sequential(0, 2 * H.N_MIX):
                            m_in.get(rec5)
                            to_hc.put(rec5)
                        xs_ch.get(res5)
                        out_ch.put(res5)

                    # ---- memtile 3: the norm weight and the mixer output to
                    # the gate core; the KV cache to the attention units
                    dnw3, og = l2([HD], 3), l2([DQ], 3)
                    for _j in wave_loop(pw):
                        m_dn.get(dnw3)
                        og_ch.get(og)
                        o_in.put(dnw3)
                        o_in.put(og)
                    km, vm = l2([16, DK], 3), l2([16, DK], 3)
                    # the K plane: the indexer's blocks (its weights, then
                    # the pools), then the keys, every block to the indexer
                    # core and to both qk cores, each skipping what it does
                    # not read (a memtile DMA cycles over its buffers: two
                    # consumers taking turns at one buffer would race)
                    for _b in air.sequential(0, NPB + 1 + nb):
                        k_rd.get(km)
                        idx_in.put(km)
                        for u in range(NCU):
                            kh = km.reshape(16, DK // 8, 8)[
                                :, u * DH // 8 : (u + 1) * DH // 8, :
                            ]
                            k_cu.put(kh.transpose(1, 0, 2), indices=[u])
                    for _b in wave_loop(nb):
                        v_rd.get(vm)
                        for u in range(NCU):
                            vh = vm.reshape(2, 8, DK // 8, 8)[
                                :, :, u * DH // 8 : (u + 1) * DH // 8, :
                            ]
                            v_cu.put(vh.transpose(0, 2, 1, 3), indices=[u])

                    # ---- memtile 4: the GDN state, head by head
                    G = types.SimpleNamespace(R=R, HD=HD, NV=NV)
                    GD.state_memtile(
                        seg, ngw, G, (s_l3, s_in, s_out, s_l3o, s_l3b, s_l3ob)
                    )

                    # ---- the assemble memtile, per layer: the mixer's xn
                    # (four streams), its SiLU, the sublayer's input, the
                    # gated output; the same for the MoE's mixer; the shared
                    # expert's and each turn's GLU outputs
                    # As Qwen3.6's assemble memtile: a layer's fills listed,
                    # then its puts, no inner loops (a memtile loop over a
                    # buffer that shares its channel is rewritten into a
                    # rotation of buffers). Per mixer from the HC core, every
                    # one DQ wide: xn of two streams twice, the SiLU, x three
                    # times (the array's, the alpha / beta and router core's,
                    # the shared-gate logit's at [0] for the GLU core); the
                    # first mixer's sublayer output gated; the second's GLU
                    # outputs. 12 buffer descriptors a channel a layer.
                    xnb, sb, xb = l2([DQ], ASM), l2([DQ], ASM), l2([DQ], ASM)
                    xab, gsb = l2([DQ], ASM), l2([DQ], ASM)
                    ob, hsl, hh = l2([DQ], ASM), l2([I], ASM), l2([NCOL, I], ASM)
                    for _j in wave_loop(pw):
                        for m in range(2):
                            for b_ in (xnb, xnb, sb, xb, xab, gsb):
                                xn_ch.get(b_)
                            if m == 0:
                                to_asm.get(ob)
                        to_asm.get(hsl)
                        for _t in range(TURNS):
                            to_asm.get(hh)
                        mix = [xnb, xnb, sb, xb]
                        arr.broadcast(lambda i: mix + [ob] + mix + [hsl] + [hh] * TURNS)
                        for _m in range(2):
                            to_ab.put(xab[0:D])
                            to_glu.put(gsb[0:16])
                    rounds = sum(r for _, r, _u in PHASES) + TURNS * (RG_GU + RG_DN)
                    # pw layers, the attention one RG_PAD rounds short but
                    # for its RG_IDX indexer rounds
                    arr.gather(seg, pw * rounds - RG_PAD + RG_IDX)
                    arr.feed(seg, pw * (G_DENSE + TURNS * G_EXP) - (U_PAD1 - U_IDX1))

                    # ---- the HC core: per layer, the n-gram block (zero
                    # records but in wave 0's PLE layer), then each of the two
                    # mixers and its sublayer's output. It sends everything to
                    # the assemble memtile in ob.
                    with herd("hc", HC_AT) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            res = air.alloc([HC * D], f32, scope=p)
                            rec = air.alloc([H.REC], f32, scope=p)
                            u = air.alloc([arr.round], bf16, scope=p)
                            ob = air.alloc([DQ], bf16, scope=p)
                            lo = air.alloc([256], f32, scope=p)
                            st = air.alloc([16], f32, scope=p)
                            for s in air.sequential(0, HC):
                                to_hc.get(rec)
                                hc_load(res, rec, s)

                            def mixer():
                                for pp in air.sequential(0, HC // 2):
                                    for q in range(2):
                                        to_hc.get(rec)
                                        hc_norm(ob, res, rec, st, pp * 2 + q)
                                    xn_ch.put(ob)
                                for s in air.sequential(0, HC // 2):
                                    arr.out_y.get(u, indices=[0, HCC])
                                    hc_dacc(ob, u, lo, s)
                                xn_ch.put(ob)
                                # a record of norm columns per MIX_PER_REC rounds
                                for r4 in air.sequential(0, H.N_MXR):
                                    to_hc.get(rec)
                                    for q in air.sequential(0, H.MIX_PER_REC):
                                        arr.out_y.get(u, indices=[0, HCC])
                                        hc_mix(
                                            ob, u, res, rec, st, r4 * H.MIX_PER_REC + q
                                        )
                                xn_ch.put(ob)  # to the array
                                xn_ch.put(ob)  # to the alpha / beta, router core
                                to_hc.get(rec)
                                hc_sgate(ob, rec)
                                xn_ch.put(ob)  # the logit, to the GLU core
                                # the inject dots (only the combine needs them)
                                # while the array runs the sublayer
                                for j in air.sequential(0, H.N_INJ):
                                    to_hc.get(rec)
                                    hc_inj(res, rec, st, j)

                            def rounds(n):
                                for r in air.sequential(0, n):
                                    arr.out_y.get(u, indices=[0, HCC])
                                    hc_comb(res, u, st, r, 512)

                            # one copy of the mixer's code (program memory): the
                            # first's output projection and the shared expert's
                            # down are 4 rounds alike; the routed experts' rounds
                            # follow the second, a loop of m times their count
                            assert RG_O == RG_SDN
                            for _j in wave_loop(pw):
                                # the n-gram block first, on the wave's layer
                                # PLE_J only (see memtile 5): the layer's output
                                # is sent last (a put of res is lowered to the
                                # end of the iteration, after every use of res)
                                for _a in air.sequential(0, _j):
                                    for _b in air.sequential(0, 2 - _j):
                                        for i in air.sequential(0, H.N_PLE):
                                            to_hc.get(rec)
                                            ple_step(res, rec, st, i)
                                for m in air.sequential(0, 2):
                                    mixer()
                                    rounds(RG_O)
                                    for rg in air.sequential(0, m * (TURNS * RG_DN)):
                                        arr.out_y.get(u, indices=[0, HCC])
                                        hc_comb_exp(res, u, st, rg)
                                xs_ch.put(res)

                    # ---- alpha / beta (GDN layers) and the router GEMV
                    gconst = types.SimpleNamespace(
                        AB_AT=AB_AT, D=D, NV=NV, CB=CB, RB=RB, NCB_X=NCB_X
                    )

                    # the router logits run on the GEMV array (phase "rt"); the
                    # core still takes the second mixer's x the assemble
                    # memtile sends it, and drops it
                    def router(p):
                        return lambda j, x, blk: to_ab.get(x)

                    GD.ab_core(pw, ngw, gconst, ab_sh, (to_ab, ab_w), K, router)

                    # ---- conv (GDN layers)
                    cconst = types.SimpleNamespace(
                        CONV_AT=CONV_AT,
                        NK=NK,
                        HD=HD,
                        RG_QKV=RG_QKV,
                        QKV=QKV,
                        NV=NV,
                        SLOT=SLOT,
                    )
                    GD.conv_core(
                        arr, ngw, cconst, ab_sh, (cw_in, cw_out, kvq_ch), K, CONV
                    )

                    # ---- gate: DeltaNet norm and sigmoid gate, or the
                    # attention's sigmoid gate
                    gtc = types.SimpleNamespace(GATE_AT=GATE_AT, RG_Z=RG_Z, HD=HD)
                    GD.gate_core(arr, pw, ngw, gtc, DQ, (o_in, to_asm), K, GATE)

                    # ---- RoPE (attention layers)
                    with herd("rope", ROPE_AT, rounding_mode="to_nearest_even") as hr:

                        @hr.body
                        def _(tx):
                            p = hr.private()
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            qkv = air.alloc(
                                [RG_QKV * arr.round], bf16, scope=p, vector=16
                            )
                            rw = air.alloc([3 * DH], bf16, scope=p, vector=16)
                            q = air.alloc([DQ], bf16, scope=p, vector=16)
                            qp = air.alloc([DQ], bf16, scope=p, vector=8)
                            k = air.alloc([DK], bf16, scope=p, vector=16)
                            v = air.alloc([DK], bf16, scope=p, vector=16)
                            rw_in.get(rw)
                            for jj in air.sequential(0, RG_KV):
                                arr.out_y.get(u, indices=[0, ROPE])
                                DL.copy_round(qkv, u, RG_Q + jj)
                            for jj in air.sequential(0, RG_Q):
                                arr.out_y.get(u, indices=[0, ROPE])
                                DL.copy_round(qkv, u, jj)
                            rope_compute(
                                q,
                                k,
                                v,
                                qkv,
                                rw,
                                p,
                                dh=DH,
                                rope_dim=W.ROPE_DIM,
                                kv_heads=NCU,
                                q_per_group=QH,
                                q_pad=0,
                                qk_norm="head",
                                eps=W.EPS,
                            )
                            DL.q_pack(qp, q, NCU, QH, DH)
                            q_bc.put(qp, indices=[0])
                            k_out.put(k)
                            v_out.put(v)

                    # ---- the sparse-attention indexer (attention layers)
                    with herd("idx", IDX_AT, params=[Lp]) as hx:

                        @hx.body
                        def _(tx):
                            p = hx.private()
                            u = air.alloc([arr.round], bf16, scope=p)
                            blk = air.alloc(
                                [16 * DK], bf16, scope=p
                            )  # float32 [32][IDX_DH]
                            q = air.alloc([W.IDX_NH * W.IDX_DH], f32, scope=p)
                            sc = air.alloc([NPOOL], f32, scope=p)
                            sel = air.alloc([NPOOL], ui8, scope=p)
                            rawb = air.alloc([W.IDX_DH], bf16, scope=p)
                            cur = air.alloc([W.IDX_DH], f32, scope=p)
                            # the query's weights [q_norm | cos | sin], then
                            # its projections' rounds: the heads, the key
                            idx_in.get(blk)
                            arr.out_y.get(u, indices=[0, IDX])
                            i_q(q, u, blk)
                            arr.out_y.get(u, indices=[0, IDX])
                            # out from a buffer of its own (a put from u,
                            # which takes two gets, waits on both)
                            rawb[:] = u[0 : W.IDX_DH]
                            raw_out.put(rawb)
                            # the pool this token completes, from the weight
                            # block still in blk
                            i_cur(cur, blk, u, Lp)
                            for pb in air.sequential(0, NPB):
                                idx_in.get(blk)
                                i_score(sc, q, cur, blk, pb, Lp)
                            i_sel(sel, sc, Lp, NPOOL)
                            sel_ch.put(sel, indices=[0])
                            # the keys follow on the same stream: skipped,
                            # each read into junk (a get needs a use in the
                            # loop body to be issued every trip)
                            junk = air.alloc([16], bf16, scope=p)
                            for _b in air.sequential(0, nb):
                                idx_in.get(blk)
                                junk[:] = blk[0:16]

                    # ---- router: each layer's dense weights, then its turns
                    def logit_src(p):
                        u = air.alloc([arr.round], bf16, scope=p)

                        def fill(lg):
                            arr.out_y.get(u, indices=[0, ROUTER])
                            r_round(u, lg)

                        return fill

                    MD.router_core(
                        arr,
                        pw,
                        ROUTER_AT,
                        ebase,
                        lbase,
                        E,
                        NCOL,
                        TURNS,
                        WD,
                        WE,
                        l1,
                        K,
                        logit_src,
                        # the qkv padding only for the GDN layers (j < ngw)
                        # (the indexer's units, or a GDN layer's first, for every layer)
                        [
                            (0, U_IDX1, None),
                            (U_IDX1, U_PAD1, gdn_only),
                            (U_PAD1, G_DENSE, None),
                        ],
                        turn_loop=True,
                    )

                    # ---- GLU: the shared expert's, scaled by its gate, and
                    # the routed experts', each by its routing weight; the down
                    # projections' rounds go to the HC core
                    _, scores, turn_go = l1
                    with herd("glu", GLU_AT) as hg:

                        @hg.body
                        def _(tx):
                            p = hg.private()
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            g = air.alloc([arr.round], bf16, scope=p, vector=16)
                            hs = air.alloc([I], bf16, scope=p)
                            hx = air.alloc([NCOL * I], bf16, scope=p)
                            # the shared-gate logit at gsc[0]
                            gsc = air.alloc([16], bf16, scope=p)
                            sc = air.alloc([16], f32, scope=p)
                            for _j in wave_loop(pw):
                                for jj in air.sequential(0, RG_SGU):
                                    arr.out_y.get(u, indices=[0, GLU])
                                    glu_s(hs, u, jj)
                                to_glu.get(gsc)  # the first mixer's, unused
                                to_glu.get(gsc)
                                sg_apply(gsc, hs, I)
                                to_asm.put(hs)
                                sc[:] = scores[:]
                                for t in range(TURNS):
                                    for s_ in air.sequential(0, RG_GU // 2):
                                        arr.out_y.get(u, indices=[0, GLU])
                                        g[:] = u[:]
                                        arr.out_y.get(u, indices=[0, GLU])
                                        glu_e(hx, g, u, s_, sc, t)
                                    to_asm.put(hx)
                                    if t + 1 < TURNS:
                                        turn_go[:] = sc[:]

                    # ---- the GEMV array
                    def phases(j):
                        is_att = j // ngw
                        # the HC core's inputs come DQ wide; the down projection
                        # two streams at a time, a stream a column (two phases:
                        # an x get inside a runtime loop is not re-issued each
                        # layer)
                        for _h in range(HC // 2):
                            yield Phase(
                                DQ, RG_HD * NU_HD // 2, NU_HD, q8p, HCC, col_x=1
                            )
                        yield Phase(DQ, RG_HU * NU_HU // 2, NU_HU, q8sig, HCC)
                        # an attention layer's k, v, q (or a GDN layer's first
                        # rounds of q k v), then a GDN layer's rest on the same x
                        yield Phase(
                            DQ,
                            (RG_KV + RG_Q) * NU_X // 2,
                            NU_X,
                            q8,
                            CONV + is_att * (ROPE - CONV),
                        )
                        yield Phase(
                            DQ,
                            RG_IDX * NU_IDX // 2,
                            NU_IDX,
                            bf16u,
                            IDX,
                            fresh=False,
                            when=lambda body: att_only(j, body),
                        )
                        yield Phase(
                            DQ,
                            RG_PAD * NU_X // 2,
                            NU_X,
                            q8,
                            CONV,
                            fresh=False,
                            when=lambda body: gdn_only(j, body),
                        )
                        yield Phase(D, RG_Z * NU_X // 2, NU_X, q8, GATE, fresh=False)
                        yield Phase(DQ, RG_O * NU_O // 2, NU_O, q8, HCC)
                        for _h in range(HC // 2):
                            yield Phase(
                                DQ, RG_HD * NU_HD // 2, NU_HD, q8p, HCC, col_x=1
                            )
                        yield Phase(DQ, RG_HU * NU_HU // 2, NU_HU, q8sig, HCC)
                        # the router logits first (the experts wait on them),
                        # then the shared expert on the same x
                        yield Phase(
                            DQ, RG_RT * NU_RT // 2, NU_RT, q8rt, ROUTER
                        )  # x is broadcast DQ wide
                        yield Phase(DQ, RG_SGU * NU_X // 2, NU_X, q8, GLU, fresh=False)
                        # buffer 1 keeps x for the experts' gate/up
                        yield Phase(
                            I, RG_SDN * NU_SDN // 2, NU_SDN, q8s, HCC, xbuf=1, col_x=0
                        )
                        for _t in range(TURNS):
                            yield Phase(
                                D, RG_GU * NCB_X // 2, NCB_X, q4, GLU, fresh=False
                            )
                            yield Phase(
                                NCOL * I,
                                RG_DN * NCB_H // 2,
                                NCB_H,
                                q4s,
                                HCC,
                                xbuf=1,
                                col_x=NCB_H,
                            )

                    arr.herd([DQ, NCOL * I], flush, phases, layers=pw)

                    # ---- the recurrence column (GDN layers)
                    relay = [
                        air.alloc([(R - r) * NV * 32], bf16, scope=seg.shared())
                        for r in range(1, R)
                    ]

                    def step_core(r):
                        with herd(f"step{r}", (STEP_COL, 2 + r)) as hs:

                            @hs.body
                            def _(tx):
                                p = hs.private()
                                kvq = air.alloc([3 * SLOT], bf16, scope=p)
                                si = air.alloc([HD * 32], f32, scope=p)
                                so = air.alloc([HD * 32], f32, scope=p)
                                o = air.alloc([NV * 32], bf16, scope=p)
                                n = NV * 32
                                if r < R - 1:
                                    og2 = air.alloc([(R - r) * n], bf16, scope=p)
                                for _j in wave_loop(ngw):
                                    for hh_ in air.sequential(0, NV):
                                        kvq_ch.get(kvq, indices=[r])
                                        s_in.get(si, indices=[r])
                                        gstep(si, so, kvq, o, r, hh_)
                                        s_out.put(so, indices=[r])
                                    if r == R - 1:
                                        relay[r - 1][:] = o[:]
                                    else:
                                        og2[0:n] = o[:]
                                        og2[n:] = relay[r][:]
                                        if r > 0:
                                            relay[r - 1][:] = og2[:]
                                        else:
                                            og_ch.put(og2)

                    for r in range(R):
                        step_core(r)

                    # ---- the attention units (attention layers)
                    s_blk = [
                        air.alloc([S_BLK], bf16, scope=seg.shared()) for _ in range(NCU)
                    ]
                    qsh = [
                        air.alloc([QH * DH], bf16, scope=seg.shared())
                        for _ in range(NCU)
                    ]
                    o_k1 = air.alloc([QH * DH], bf16, scope=seg.shared())
                    o_q1 = air.alloc([QH * DH], bf16, scope=seg.shared())

                    def unit(c, col, row):
                        with herd(f"qk{c}", (col, row), params=[Lp]) as hq:

                            @hq.body
                            def _(tx):
                                p = hq.private()
                                q = air.alloc([QH * DH], bf16, scope=p)
                                kb = air.alloc([BLK], bf16, scope=p)
                                mm = air.alloc([16], bf16, scope=p)
                                cc = air.alloc([8], f32, scope=p)
                                sel = air.alloc([NPOOL], ui8, scope=p)
                                q[:] = qsh[c][:]
                                # the indexer's blocks come first: skipped,
                                # each read into junk (as the indexer core's
                                # keys are)
                                junk = air.alloc([16], bf16, scope=p)
                                for _b in air.sequential(0, NPB + 1):
                                    k_cu.get(kb, indices=[c])
                                    junk[:] = kb[0:16]
                                sel_ch.get(sel, indices=[c])
                                for b in air.sequential(0, nb):
                                    k_cu.get(kb, indices=[c])
                                    qk(q, kb, mm, cc, sel, s_blk[c], b, Lp)
                                if c == 1:
                                    o_q1[:] = o_k1[:]

                        with herd(f"kv{c}", (col, row + 1), params=[Lp]) as hk:

                            @hk.body
                            def _(tx):
                                p = hk.private()
                                vb = air.alloc([BLK], bf16, scope=p)
                                yy = air.alloc([QH * DH], f32, scope=p)
                                ll = air.alloc([16], f32, scope=p)
                                o = air.alloc([QH * DH], bf16, scope=p)
                                on = air.alloc([QH * DH], bf16, scope=p)
                                qf = air.alloc([DQ], bf16, scope=p)
                                q_bc.get(qf, indices=[c])
                                qsh[c][:] = qf[c * QH * DH : (c + 1) * QH * DH]
                                for b in air.sequential(0, nb):
                                    v_cu.get(vb, indices=[c])
                                    kv(s_blk[c], vb, yy, ll, b, Lp)
                                fin(yy, ll, o)
                                o_nat(on, o)
                                if c == 1:
                                    o_k1[:] = on[:]
                                else:
                                    qf[0 : QH * DH] = on[:]
                                    qf[QH * DH :] = o_q1[:]
                                    og_ch.put(qf)

                    for c, (col, row) in enumerate(CU_LOC):
                        unit(c, col, row)

                    # ---- host side, per wave: the conv caches out, the
                    # wave's input streams and the layers' outputs, the GDN
                    # states; then each layer's transfers in the HC core's
                    # record order
                    g0 = w * ngw
                    cw_out.get(CWO[g0 : g0 + ngw, :, 0 : 3 * HD])
                    m_in.put(X[w, pw - 1, :, :])
                    out_ch.get(X[w + 1, :, :, 0:D])
                    # even heads on one host pair, odd on the other
                    s_l3.put(SI[g0 : g0 + ngw, :, 0, :, :])
                    s_l3b.put(SI[g0 : g0 + ngw, :, 1, :, :])
                    s_l3o.get(SO[g0 : g0 + ngw, :, 0, :, :])
                    s_l3ob.get(SO[g0 : g0 + ngw, :, 1, :, :])
                    for j in range(pw):
                        lay = w * pw + j
                        is_att = j == pw - 1
                        if j < ngw:
                            cw_in.put(CWI[g0 + j, :, :])
                        if j == PLE_J:
                            m_in.put(PLR[w, j, :, :])
                        m_in.put(HCR[lay, :, :])
                        ab_w.put(M[lay, MISC["adt"][0] : MISC["ab"][1]])
                        m_dn.put(M[lay, MISC["dnw"][0] : MISC["dnw"][1]])
                        if is_att:
                            rw_in.put(RW[w, :])
                            pos = Lp.as_index() - 1 + NPR
                            k_out.get(KV[w, 0, pos, :])
                            v_out.get(KV[w, 1, pos, :])
                            # the K plane's NPR rows of indexer blocks, then the keys
                            k_rd.put(KV[w, 0, :, :])
                            v_rd.put(KV[w, 1, NPR:, :])
                            raw_out.get(RAWK[w, :])

        launch.body(body)

    return launch.build(target="npu2")


# ---- the host's weight layouts


def phase_units(u):
    """A projection's units [rows / 32, ncb, units a block, UNIT] (rows a
    multiple of 512; Q8 2 units a block, bf16 4) -> [column, rounds x units,
    R, UNIT]: column i takes row groups i, i + 4, ... of 128 rows, core t the
    group's t-th 32 rows."""
    nb = u.shape[0]
    nu = u.shape[1] * u.shape[2]
    t = u.reshape(nb // R, R, nu, BB).transpose(0, 2, 1, 3)  # [group][unit][core]
    t = t.reshape(-1, NCOL, nu, R, BB).swapaxes(0, 1)
    return np.ascontiguousarray(t).reshape(NCOL, -1, R, BB)


def expert_units(w, layer):
    """The routed experts' Q4_K blocks, [E, G_EXP, R, BB]: up / gate row groups
    interleaved (up slice s, then gate slice s), then down (Qwen3.6's
    moe_block.interleave / down)."""
    m = lambda n: np.asarray(w.raw(w.name(layer, f"mlp.{n}.weight")))  # noqa: E731
    up = m("up_exps_proj").reshape(E, 4, R, NCB_X, BB).transpose(0, 1, 3, 2, 4)
    gate = m("gate_exps_proj").reshape(E, 4, R, NCB_X, BB).transpose(0, 1, 3, 2, 4)
    gu = np.stack([up, gate], 2).reshape(E, RG_GU * NCB_X, R, BB)
    dn = m("down_exps_proj").reshape(E, RG_DN, R, NCB_H, BB).transpose(0, 1, 3, 2, 4)
    return np.concatenate([gu, dn.reshape(E, RG_DN * NCB_H, R, BB)], 1)


def idx_units(w, l):
    """The indexer's projections [q (IDX_NH IDX_DH) | k (IDX_DH)], zero rows
    to RG_IDX rounds, as bf16 units in phase order [NCOL, RG_IDX NU_IDX, R,
    BB] (mvm.cc bf16_step)."""
    iq, ik = (np.asarray(t, np.float32) for t in w.indexer(l)[:2])
    rows = np.zeros((RG_IDX * 512, D), np.float32)
    rows[: iq.shape[0]] = iq
    rows[iq.shape[0] : iq.shape[0] + ik.shape[0]] = ik
    return phase_units(w.bf16_units(rows))


def router_units(w, l):
    """The router [E, D] as the array's phase "rt", [NCOL, NU_RT, R, BB]: core
    t of column c takes logits (4 c + t) 16 .. + 15 over all of x, unit
    2 cb + q their rows 8 q .. at column block cb (mvm.cc bf16_step16)."""
    router = np.asarray(w.router(l)[0], np.float32)  # [E, D]
    out = np.zeros((NCOL, NU_RT, R, BB), np.uint8)
    for c in range(NCOL):
        for t in range(R):
            rows = router[(R * c + t) * 16 : (R * c + t) * 16 + 16]
            u = w.bf16_units(np.concatenate([rows, np.zeros_like(rows)]))[
                0
            ]  # [NCB_X, 4, UNIT]
            out[c, :, t] = u[:, :2].reshape(NU_RT, BB)
    return out


def dense_units(w, l):
    """A layer's dense units in phase order, [NCOL, G_DENSE, R, BB]: an
    attention layer's k, v, q rows padded to a GDN layer's qkv rows, its
    output gate in z's place."""
    name = lambda n: w.name(l, n)  # noqa: E731
    hd, hu = H.mixer_units(w, l, "hc_attn")
    hd2, hu2 = H.mixer_units(w, l, "hc_ffn")
    if W.is_attention(l):
        qg = w.q8_units(name("self_attn.q_proj.weight"))
        nq = DQ // 32
        kvq = np.concatenate(
            [
                w.q8_units(name("self_attn.k_proj.weight")),
                w.q8_units(name("self_attn.v_proj.weight")),
                qg[:nq],
            ]
        )
        first, z, o = kvq, qg[nq:], w.q8_units(name("self_attn.o_proj.weight"))
    else:
        first = w.q8_units(name("linear_attn.qkv_proj.weight"))
        z = w.q8_units(name("self_attn.gate_proj.weight"))
        o = w.q8_units(name("linear_attn.ssm_out_proj.weight"))
    # the shared expert's up / gate, interleaved in 128-row slices as the GLU
    # core takes them (up slice, then gate slice)
    su = w.q8_units(name("mlp.share_up_exps_proj.weight")).reshape(4, 4, NCB_X, 2, BB)
    sg = w.q8_units(name("mlp.share_gate_exps_proj.weight")).reshape(4, 4, NCB_X, 2, BB)
    sgu = np.stack([su, sg], 1).reshape(-1, NCB_X, 2, BB)
    sdn = w.q8_units(name("mlp.share_down_exps_proj.weight"))
    units = [phase_units(p) for p in (*hd, hu, first)]
    if W.is_attention(l):
        # the indexer's rows in the q k v rounds it skips, then zeros
        units += [idx_units(w, l), np.zeros((NCOL, U_PAD1 - U_IDX1, R, BB), np.uint8)]
    units += [phase_units(p) for p in (z, o, *hd2, hu2)]
    units += [router_units(w, l)] + [phase_units(p) for p in (sgu, sdn)]
    out = np.concatenate(units, 1)
    assert out.shape[1] == G_DENSE, out.shape
    return out


def misc_row(w, l):
    """A layer's misc bf16 row: the DeltaNet norm, A and dt, alpha / beta's
    weight blocks (Qwen3.6's gdn_layer.weights)."""
    row = np.zeros(MISC_LEN, bfloat16)
    if not W.is_attention(l):
        _, _, _, al, be, _, norm, a, dt = w.gdn(l)
        abw = np.concatenate([al, be]).reshape(2, RB, NCB_X, CB).transpose(0, 2, 3, 1)
        adt = np.concatenate([a, dt]).astype(np.float32).view(bfloat16)
        row[MISC["dnw"][0] : MISC["dnw"][1]] = norm.astype(bfloat16)
        row[MISC["adt"][0] : MISC["adt"][0] + adt.size] = adt
        row[MISC["ab"][0] : MISC["ab"][1]] = (
            np.ascontiguousarray(abw).astype(bfloat16).ravel()
        )
    return row


def hc_records(w, l):
    """A layer's HC core records: hc_attn's, then hc_ffn's with the shared
    expert's gate weight."""
    out = []
    for m in ("hc_attn", "hc_ffn"):
        norm, _, _, inject = w.mixer(l, m)
        wsg = w.router(l)[1] if m == "hc_ffn" else None
        out.append(H.mixer_records(norm, inject, wsg))
    return np.concatenate(out)


def conv_cache(hist, conv_w):
    """The device conv cache [NCH, 7 * 128]: [x0, x1, x2, w0, w1, w2, w3] per
    chunk, from the last three inputs hist [3, QKV] and the weights [4, QKV]
    (Qwen3.6's gdn_layer.conv_cache)."""
    t = np.concatenate([hist, conv_w]).astype(bfloat16)
    return np.ascontiguousarray(t.reshape(7, NCH, HD).transpose(1, 0, 2)).reshape(
        NCH, 7 * HD
    )


def state_chunks(s):
    """S [NV, 128 keys, 128 values] -> [NV, R, 128 * 32]: core r's values."""
    s = np.asarray(s, np.float32).reshape(NV, HD, R, 32).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(s).reshape(NV, R, HD * 32)


class Q4Decoder(DL.Decoder):
    """The layers' ELF and the LM head's, their buffers, and a run of each.
    Per token the host writes the wave's input streams, the n-gram block's
    records, the attention layers' RoPE rows and L, and swaps the conv caches'
    and the GDN states' in and out buffers; after the layers it mixes the last
    streams into the LM head's input."""

    # buffer indices
    B_WE, B_X, B_WD, B_M, B_HCR, B_PLR, B_CWI, B_SI, B_KV, B_RW, B_CWO, B_SO, B_RAWK = (
        range(13)
    )

    def __init__(self, arts, w, layers, waves, maxl):
        import lm_head as LM
        from decode_elf import param_writers
        from aie.utils.hostruntime.xrtruntime.parameter_scratchpad import (
            ParameterScratchpad,
        )

        pw = PER_WAVE
        super().__init__(waves, pw, D, LM.unpack_logits)
        xrt, nl = self.xrt, len(layers)
        self.w, self.layers, self.maxl = w, layers, maxl
        we_bo = xrt.ext.bo(self.dev, nl * E * G_EXP * R * BB)
        we = np.frombuffer(we_bo.map(), np.uint8).reshape(nl * E, G_EXP, R, BB)
        wd_bo = xrt.ext.bo(self.dev, nl * NCOL * G_DENSE * R * BB)
        wd = np.frombuffer(wd_bo.map(), np.uint8).reshape(nl, NCOL, G_DENSE, R, BB)
        M = np.zeros((nl, MISC_LEN), bfloat16)
        hcr = np.zeros((nl, N_HCR, H.REC), np.float32)
        self.qkn, self.conv_w, self.idx_n = [], [], []
        for i, l in enumerate(layers):
            we[i * E : (i + 1) * E] = expert_units(w, l)
            wd[i] = dense_units(w, l)
            M[i] = misc_row(w, l)
            hcr[i] = hc_records(w, l)
            if W.is_attention(l):
                attn = w.attn(l)
                self.qkn.append((attn[5], attn[6]))
                iqn, ikn = (np.asarray(t, np.float32) for t in w.indexer(l)[2:])
                self.idx_n.append((iqn, ikn))
            else:
                self.conv_w.append(np.asarray(w.gdn(l)[5], np.float32).T)
        for b in (we_bo, wd_bo):
            b.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        ng = len(self.conv_w)
        cw = np.stack(
            [conv_cache(np.zeros((3, QKV), np.float32), c) for c in self.conv_w]
        )
        s = np.zeros((ng, NV, R, HD * 32), np.float32)
        self.npb, self.npool, self.npr = idx_layout(maxl)
        kvc = np.zeros((waves, 2, self.npr + maxl, DK), bfloat16)
        xs = np.zeros((waves + 1, pw, HC, H.REC), np.float32)
        plr = np.zeros((waves, pw, H.N_PLE, H.REC), np.float32)
        rw = np.zeros((waves, 3 * DH), bfloat16)
        rawk = np.zeros((waves, W.IDX_DH), bfloat16)
        args = [xs, None, M, hcr, plr, cw, s, kvc, rw, cw.copy(), s.copy(), rawk]
        self.bos = [we_bo] + [wd_bo if a is None else self.bo(a) for a in args]
        self.ctx, kern = self.kernel(arts[0])
        self.run = self.xrt.run(kern)
        for i, b in enumerate(self.bos):
            self.run.set_arg(i, b)
        params = arts[2]
        self.params = ParameterScratchpad(self.run, str(params))
        self.writers = param_writers(params, {"L": len(self.bos)})
        self.xmap = np.frombuffer(self.bos[self.B_X].map(), np.float32).reshape(
            waves + 1, pw, HC, H.REC
        )
        self.plmap = np.frombuffer(self.bos[self.B_PLR].map(), np.float32).reshape(
            waves, pw, H.N_PLE, H.REC
        )
        self.rwmap = np.frombuffer(self.bos[self.B_RW].map(), bfloat16).reshape(
            waves, 3 * DH
        )
        # the K planes' indexer blocks as float32 rows of IDX_DH: row 0 the
        # query's weights, then pool b at row 32 + b (idx_layout)
        self.kvrow = (self.npr + maxl) * DK * 2  # a plane's bytes
        self.idxmap = [
            np.frombuffer(
                self.bos[self.B_KV].map(),
                np.float32,
                self.npr * DK // 2,
                2 * i * self.kvrow,
            ).reshape(-1, W.IDX_DH)
            for i in range(waves)
        ]
        self.rawmap = np.frombuffer(self.bos[self.B_RAWK].map(), bfloat16).reshape(
            waves, W.IDX_DH
        )
        self.idx_raw = [[] for _ in range(waves)]  # the unfinished pool's raw keys
        self.ple = H.Ple(w)
        self.ple_on = W.PLE_LAYER in layers
        # the LM head: x (bf16), its norm weight, the weights, the logits
        y = np.zeros((LM.NCOL, LM.ROUNDS, LM.NROW * LM.RB), bfloat16)
        self.lbos = [
            self.bo(np.zeros(D, bfloat16)),
            self.bo(np.zeros(D, bfloat16)),
            self.bo(LM.pack_weights(w)),
            self.bo(y),
        ]
        self.lctx, lkern = self.kernel(arts[1])
        self.lrun = self.xrt.run(lkern)
        for i, b in enumerate(self.lbos):
            self.lrun.set_arg(i, b)

    def reset(self):
        """A new sequence: the caches and the states zero, the n-gram block's
        history empty."""
        xrt = self.xrt
        for i in (self.B_KV, self.B_SI, self.B_SO):
            m = np.frombuffer(self.bos[i].map(), np.uint8)
            m[:] = 0
            self.bos[i].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        for i in (self.B_CWI, self.B_CWO):
            cw = np.frombuffer(self.bos[i].map(), bfloat16).reshape(
                len(self.conv_w), NCH, 7 * HD
            )
            for g, c in enumerate(self.conv_w):
                cw[g] = conv_cache(np.zeros((3, QKV), np.float32), c)
            self.bos[i].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        self.ple.reset()
        self.idx_raw = [[] for _ in range(self.waves)]

    def _idx_sync(self, i, row, n=1):
        """Wave i's indexer rows [row, row + n) (float32 IDX_DH each) to the
        device, as whole K rows."""
        rb = DK * 2  # a K row's bytes: 2 indexer rows
        lo, hi = row * W.IDX_DH * 4 // rb, -(-(row + n) * W.IDX_DH * 4 // rb)
        self.bos[self.B_KV].sync(
            self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE,
            (hi - lo) * rb,
            2 * i * self.kvrow + lo * rb,
        )

    def _idx_key(self, i, P, raw):
        """Wave i's attention layer's raw indexer key at position P: at the
        last of a pool's four, the pool into its block."""
        self.idx_raw[i].append(np.asarray(raw, np.float32))
        if len(self.idx_raw[i]) == W.IDX_POOL:
            b = P // W.IDX_POOL
            assert b < self.npool
            self.idxmap[i][32 + b] = H.idx_pool(
                np.stack(self.idx_raw[i]), self.idx_n[i][1], b * W.IDX_POOL
            )
            self._idx_sync(i, 32 + b)
            self.idx_raw[i] = []

    def _set(self, tok, L):
        xrt = self.xrt
        x = self.w.embed([tok])[0]
        self.xmap[0, self.pw - 1, :, :D] = x[None]
        if self.ple_on:
            self.plmap[0, W.PLE_LAYER] = self.ple.records(tok)
        for i, (qn, kn) in enumerate(self.qkn):
            self.rwmap[i] = rope_weights(L - 1, qn, kn).astype(bfloat16)
        cs = H.idx_cs(L - 1)
        # a token that completes a pool past the dense range: the pool's three
        # earlier raw keys and its norm and RoPE, for the indexer core to make
        # its record (indexer.cc idx_pool_cur)
        completes = L % W.IDX_POOL == 0 and L // W.IDX_POOL > W.IDX_TOPK
        for i, (iqn, ikn) in enumerate(self.idx_n):
            self.idxmap[i][0, :] = 0
            self.idxmap[i][0, : W.IDX_DH] = iqn
            self.idxmap[i][1, :64] = cs
            if completes:
                assert len(self.idx_raw[i]) == W.IDX_POOL - 1
                self.idxmap[i][2:5] = np.stack(self.idx_raw[i])
                self.idxmap[i][5] = ikn
                self.idxmap[i][6, :64] = H.idx_cs(L - W.IDX_POOL)
            self._idx_sync(i, 0, 7 if completes else 2)
        for i in (self.B_X, self.B_PLR, self.B_RW):
            self.bos[i].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        for name, fn in self.writers:
            self.params.write(name, np.int32(fn({len(self.bos): L})))
        self.params.sync()

    def _swap(self):
        for a, b in ((self.B_CWI, self.B_CWO), (self.B_SI, self.B_SO)):
            self.bos[a], self.bos[b] = self.bos[b], self.bos[a]
            self.run.set_arg(a, self.bos[a])
            self.run.set_arg(b, self.bos[b])

    def _layer_out(self, wave, j):
        """Layer j of wave `wave`'s output streams [HC, D] (float32)."""
        rec = HC * H.REC * 4
        off = ((wave + 1) * self.pw + j) * rec
        self.bos[self.B_X].sync(
            self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, rec, off
        )
        return self.xmap[wave + 1, j, :, :D].copy()

    def layers_out(self):
        """Every layer's output streams [waves, pw, HC, D] (float32)."""
        self.bos[self.B_X].sync(self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        return self.xmap[1:, :, :, :D].copy()

    def step(self, tok, L):
        """Decode token tok at position L - 1: the layers, the head mixer on
        the host, the LM head; returns the logits."""
        xrt = self.xrt
        self._set(tok, L)
        t0 = time.perf_counter()
        self.run.start()
        st = self.run.wait(120000)
        self.t_layers = time.perf_counter() - t0
        if st != xrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"layers' dispatch at L={L} ended in {st}")
        # only the outputs the host reads: the n-gram layer's input (the first
        # layer's) and the last layer's, not every layer's (layers_out)
        if self.ple_on:
            self.ple.advance(self._layer_out(0, 0))
        # the attention layers' raw indexer keys: the host keeps the pools
        if self.idx_n:
            self.bos[self.B_RAWK].sync(
                xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
            )
            for i in range(len(self.idx_n)):
                self._idx_key(i, L - 1, self.rawmap[i].astype(np.float32))
        logits = self.lm(
            H.head_mix(self.w, self._layer_out(self.waves - 1, self.pw - 1))
        )
        self._swap()
        return logits

    def bench(self, tok, L, n):
        """n decode steps at context length L, each a fresh random token (its
        n-gram rows come cold, as in real decoding), the host's work
        included: the layers' dispatch, the LM head's, and the host (the
        inputs, the n-gram rows, the indexer's pools, the head mixer). The
        caches and states are carried along (their values do not change the
        time)."""
        toks = np.random.default_rng(L).integers(1000, W.VOCAB - 1000, n + 1)
        tl, tm, tt = [], [], []
        for i in range(n + 1):
            # every step is at L: the unfinished pool holds the raw keys
            # of the positions before L - 1 in it
            pend = [np.zeros(W.IDX_DH, np.float32)] * ((L - 1) % W.IDX_POOL)
            self.idx_raw = [list(pend) for _ in self.idx_raw]
            t0 = time.perf_counter()
            self.step(int(toks[i]), L)
            tt.append(time.perf_counter() - t0)
            tl.append(self.t_layers)
            tm.append(self.t_lm)
        tl, tm, tt = (np.array(v[1:]) * 1e3 for v in (tl, tm, tt))
        med = float(np.median(tt))
        print(
            f"L={L}, {n} tokens: layers {np.median(tl):.3f} ms + LM head {np.median(tm):.3f} ms"
            f" + host {med - np.median(tl) - np.median(tm):.3f} ms = {med:.3f} ms median"
        )
        print(
            f"[bench] decode ctx={L} median {med:.2f} ms min {tt.min():.2f} ms ({1e3 / med:.2f} tok/s)"
        )

    def seed(self, kv, conv, state, ple_tokens, ple_hist, idx_raw):
        """A prefill's state as the next token's inputs: per attention layer
        (wave order) its K and V rows [n, DK] (normed, roped) and its raw
        indexer keys [n, IDX_DH], per GDN layer its last three conv inputs
        [3, QKV] and its state [NV, 128, 128]; the n-gram block's tokens and
        history (Qwen3.6's Q36Decoder.seed)."""
        xrt, n = self.xrt, len(ple_tokens)
        kvm = np.frombuffer(self.bos[self.B_KV].map(), bfloat16).reshape(
            self.waves, 2, -1, DK
        )
        cw = np.frombuffer(self.bos[self.B_CWI].map(), bfloat16).reshape(
            len(self.conv_w), NCH, -1
        )
        s = np.frombuffer(self.bos[self.B_SI].map(), np.float32).reshape(
            len(self.conv_w), NV, R, HD * 32
        )
        npr = self.npr
        for i, (k, v) in enumerate(kv):
            kvm[i, 0, npr : npr + n] = np.asarray(k, np.float32).astype(bfloat16)
            kvm[i, 1, npr : npr + n] = np.asarray(v, np.float32).astype(bfloat16)
        for i, raw in enumerate(idx_raw):
            raw = np.asarray(raw, np.float32)
            nv = n // W.IDX_POOL
            for b in range(nv):
                self.idxmap[i][32 + b] = H.idx_pool(
                    raw[4 * b : 4 * b + 4], self.idx_n[i][1], 4 * b
                )
            self.idx_raw[i] = list(raw[4 * nv : n])
        for g, (h, st) in enumerate(zip(conv, state)):
            cw[g] = conv_cache(np.asarray(h, np.float32), self.conv_w[g])
            s[g] = state_chunks(st)
        for i in (self.B_KV, self.B_CWI, self.B_SI):
            self.bos[i].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        self.ple.tokens = list(ple_tokens)
        self.ple.hist = np.asarray(ple_hist, np.float32).copy()

    def lm(self, x):
        """The LM head on the head mixer's output x: its norm weight rms(x)
        undoes the head's RMS norm (Qwen4 has none)."""
        xrt = self.xrt
        xb = np.asarray(x, np.float32).astype(bfloat16)
        x64 = xb.astype(np.float64)
        nw = np.full(D, np.sqrt((x64 * x64).mean() + W.EPS), np.float32).astype(
            bfloat16
        )
        for b, v in ((self.lbos[0], xb), (self.lbos[1], nw)):
            np.frombuffer(b.map(), bfloat16)[:] = v
            b.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        t0 = time.perf_counter()
        self.lrun.start()
        st = self.lrun.wait(120000)
        self.t_lm = time.perf_counter() - t0
        if st != xrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"LM head's dispatch ended in {st}")
        yb = self.lbos[-1]
        yb.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        return self.unpack_logits(np.frombuffer(yb.map(), bfloat16)).astype(np.float32)


def compile_kernels():
    """The wave's kernel objects, here."""
    # Qwen3.6's activations (FLM's tanh sigmoid, bf16 exp2) in float32 math
    # (f32_math.h), the precision of Qwen4's reference. The router core's
    # top-k keeps the bf16 exp2.
    act = lambda k: (
        ["-DDECODE_F32_ACT"] if k in ("glu4", "gate", "gdn_prep", "ab_router") else []
    )  # noqa: E731
    for k in ("mvm", "glu4"):
        common.compile_kernel(k, ["-DDECODE_ROUND_NEAREST", *act(k)])
    # the HC core's object for size: its program memory holds both mixers
    common.compile_kernel("hcore", ["-Os"])
    for k in ("gate", "gdn_prep", "gdn_decode", "ab_router"):
        common.compile_kernel(k, act(k))
    # the router core's object alone (its logits come from the GEMV array)
    common.compile_kernel("router", ["-DROUTER_CORE_ONLY"])
    common.compile_kernel("indexer")
    common.compile_kernel("attn_qk", engine=True)
    common.compile_kernel("attn_kv_sel", ["-DATTN_LAZY_RESCALE=1"], engine=True)


def compile_all(waves, maxl):
    """Kernels, the layers' ELF here and the LM head's in lm/."""
    import lm_head as LM

    compile_kernels()
    art = XRTBackend(instance_name="decode", output_format="elf").compile(
        build_module(waves, maxl)
    )
    art.output_binary = os.path.abspath(art.output_binary)
    here = os.getcwd()
    os.makedirs("lm", exist_ok=True)
    os.chdir("lm")
    lart = LM.compile_lm_head()
    lart.output_binary = os.path.abspath(lart.output_binary)
    os.chdir(here)
    return art, lart, Path(here) / "params.txt"
