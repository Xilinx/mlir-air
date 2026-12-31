# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""AIE2P instruction timing for the generators, from the itineraries of llvm-aie's TableGen files
(llvm/lib/Target/AIE/aie2p/AIE2PGenInstrInfo.td and AIE2PGenSchedule.td, Apache-2.0 WITH LLVM-exception).

itin(defname) -> dict(name, slot, ops, byp, stages, mem) for an instruction def:
  name    its itinerary class;
  slot    its issue slot (lda, ldb, st, alu, mv, lng or vec), from the def's base class;
  ops     {operand: cycle}: an op issued at T reads an operand of cycle u at T + u - 1, and a def of cycle d is
          visible from T + d;
  byp     {operand: bypass class};
  stages  [(unit, offset)]: the functional units the op holds, offset cycles after issue;
  mem     MemoryCycles, or None.

TABLE holds the instructions the generators use. To add one, or to check the table against another llvm-aie:
  python3 -m air.generators.fa.itin <llvm-aie>/llvm/lib/Target/AIE/aie2p DEF... > rows.txt
prints the TABLE rows of the given defs.
"""

import re
import sys

# def: (itinerary, slot, ops, byp, stages, mem)
TABLE = {
    "PADDA_pstm_nrm": (
        "II_PADDA_pstm_nrm",
        "lda",
        {"ptr_out": 1, "ptr": 1, "mod": 1},
        {},
        [
            ("AGUA__AGI_I", 0),
            ("AGUA__AGU_C1", 0),
            ("AGUA__AG_P", 0),
            ("M_RA_PORT", 0),
            ("AGUA__DM_AD_DEAD", 1),
        ],
        None,
    ),
    "VLDA_dmx_lda_bm_pstm_nrm_imm": (
        "II_VLDA_dmx_lda_bm_pstm_nrm_imm",
        "lda",
        {"dst": 7, "ptr_out": 1, "ptr": 1, "imm": 1},
        {},
        [
            ("AGUA__AGI_I", 0),
            ("AGUA__AGU_C1", 0),
            ("AGUA__AGU_M_CG20S", 0),
            ("AGUA__AG_P", 0),
            ("DM_ADA", 1),
            ("DM_WM_L0_PORT", 6),
        ],
        5,
    ),
    "VTANH": (
        "II_VTANH",
        "mv",
        {"dst": 2, "src": 1},
        {"dst": "MV_Bypass", "src": "NoBypass"},
        [("DM_RM_L0_PORT", 0)],
        None,
    ),
    "VCONV_fp32_bf16_mv_ups_xbf": (
        "II_VCONV_fp32_bf16_mv_ups_xbf",
        "mv",
        {"dst": 2, "src": 1},
        {"dst": "NoBypass", "src": "MV_Bypass"},
        [("DM_WM_L0_PORT", 1)],
        None,
    ),
    "VMOV_st_mv_mcd_x": (
        "II_VMOV_st_mv_mcd_x",
        "st",
        {"src": 1, "crMCDEn": 1},
        {},
        [("P_DMV_WRS", 0), ("QEY_RS_L0_PORT", 0)],
        None,
    ),
    "VMOV_lda_mv_scd_x": (
        "II_VMOV_lda_mv_scd_x",
        "lda",
        {"dst": 7, "crSCDEn": 5},
        {},
        [("SCD_CTL", 5), ("QEY_WA_L0_PORT", 6), ("SCD", 6)],
        None,
    ),
    "AND": ("II_AND", "alu", {"d0": 1, "s0": 1, "s1": 1}, {}, [], None),
    "MOVA": (
        "II_MOVA",
        "lda",
        {"dst": 1, "i": 1},
        {},
        [
            ("DC_WM_PORT", 0),
            ("DJ_WM_PORT", 0),
            ("DN_WM_PORT", 0),
            ("M_WM_PORT", 0),
            ("P_WM_PORT", 0),
            ("R_WA_PORT", 0),
        ],
        None,
    ),
    "MOVS": (
        "II_MOVS",
        "st",
        {"dst": 1, "src": 1},
        {},
        [("DJ_WM_PORT", 0), ("DN_WM_PORT", 0), ("M_WM_PORT", 0), ("R_RS_PORT", 0)],
        None,
    ),
    "MOVXM": (
        "II_MOVXM",
        "lng",
        {"dst": 1, "i": 1},
        {},
        [
            ("CRF2BMASK_WM_PORT", 0),
            ("CRF2FMASK_WM_PORT", 0),
            ("CRF2IMASK_WM_PORT", 0),
            ("CRFPMASK_WM_PORT", 0),
            ("CRPACKSIGN_WM_PORT", 0),
            ("CRSRSSIGN_WM_PORT", 0),
            ("CRUNPACKSIGN_WM_PORT", 0),
            ("CRUPSSIGN_WM_PORT", 0),
            ("CRVADDSIGN_WM_PORT", 0),
            ("DC_WM_PORT", 0),
            ("DJ_WM_PORT", 0),
            ("DN_WM_PORT", 0),
            ("L_WM_PORT", 0),
            ("M_WM_PORT", 0),
            ("P_WM_PORT", 0),
        ],
        None,
    ),
    "OR": ("II_OR", "alu", {"d0": 1, "s0": 1, "s1": 1}, {}, [], None),
    "PADDA_pstm_nrm_imm": (
        "II_PADDA_pstm_nrm_imm",
        "lda",
        {"ptr_out": 1, "ptr": 1, "imm": 1},
        {},
        [
            ("AGUA__AGI_I", 0),
            ("AGUA__AGU_C1", 0),
            ("AGUA__AGU_M_CG20S", 0),
            ("AGUA__AG_P", 0),
            ("AGUA__DM_AD_DEAD", 1),
        ],
        None,
    ),
    "ST_dms_sts_idx_imm": (
        "II_ST_dms_sts_idx_imm",
        "st",
        {"src": 1, "ptr": 1, "imm": 1},
        {},
        [
            ("AGU_RM_PORT", 0),
            ("DC_RM_PORT", 0),
            ("DJ_RM_PORT", 0),
            ("DN_RM_PORT", 0),
            ("M_RM_PORT", 0),
            ("P_RM_PORT", 0),
            ("QEY_RS_L0_PORT", 0),
            ("R_RS_PORT", 0),
            ("DM_ADS", 1),
        ],
        5,
    ),
    "VBCST_16": (
        "II_VBCST_16",
        "mv",
        {"dst": 2, "src": 1},
        {"dst": "MV_Bypass", "src": "NoBypass"},
        [("L_RM_PORT", 0)],
        None,
    ),
    "VCONV_bf16_fp32_mv_x_srs_bf": (
        "II_VCONV_bf16_fp32_mv_x_srs_bf",
        "st",
        {"dst": 2, "src": 1, "srF2FFlags": 2, "crF2FMask": 1, "crRnd": 1},
        {},
        [("CRRND_RS", 0), ("QEY_WA_L0_PORT", 1)],
        None,
    ),
    "VCONV_bfp16ebs8_fp32": (
        "II_VCONV_bfp16ebs8_fp32",
        "st",
        {"dst": 4, "src": 1, "srF2BFlags": 3, "crF2BMask": 3, "crRnd": 2},
        {},
        [("CRRND_RS", 1), ("QEY_WA_L0_PORT", 3)],
        None,
    ),
    "VEXP2": (
        "II_VEXP2",
        "mv",
        {"dst": 2, "src": 1},
        {"dst": "MV_Bypass", "src": "NoBypass"},
        [("DM_RM_L0_PORT", 0)],
        None,
    ),
    "VLDA_CONV_fp32_bf16_dmx_lda_ups_bf_pstm_nrm_imm": (
        "II_VLDA_CONV_fp32_bf16_dmx_lda_ups_bf_pstm_nrm_imm",
        "lda",
        {"op": 7, "ptr_out": 1, "ptr": 1, "imm": 1},
        {},
        [
            ("AGUA__AGI_I", 0),
            ("AGUA__AGU_C1", 0),
            ("AGUA__AGU_M_CG20S", 0),
            ("AGUA__AG_P", 0),
            ("DM_ADA", 1),
            ("DM_WM_L0_PORT", 6),
        ],
        5,
    ),
    "VLDA_dmx_lda_x_pstm_nrm_imm": (
        "II_VLDA_dmx_lda_x_pstm_nrm_imm",
        "lda",
        {"dst": 7, "ptr_out": 1, "ptr": 1, "imm": 1},
        {},
        [
            ("AGUA__AGI_I", 0),
            ("AGUA__AGU_C1", 0),
            ("AGUA__AGU_M_CG20S", 0),
            ("AGUA__AG_P", 0),
            ("DM_ADA", 1),
            ("QEY_WA_L0_PORT", 6),
        ],
        5,
    ),
    "VLDB_dmx_ldb_x_idx_imm": (
        "II_VLDB_dmx_ldb_x_idx_imm",
        "ldb",
        {"dst": 7, "ptr": 1, "imm": 1},
        {},
        [("QEY_WB_L0_PORT", 6)],
        5,
    ),
    "VLDB_dmx_ldb_x_pstm_nrm_imm": (
        "II_VLDB_dmx_ldb_x_pstm_nrm_imm",
        "ldb",
        {"dst": 7, "ptr_out": 1, "ptr": 1, "imm": 1},
        {},
        [("QEY_WB_L0_PORT", 6)],
        5,
    ),
    "VLT_bf16": (
        "II_VLT_bf16",
        "mv",
        {"cmp": 2, "s1": 1, "s2": 1},
        {"cmp": "NoBypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [("L_WM_PORT", 1)],
        None,
    ),
    "VMAC_f_vmac_bfp_vmul_bfp_core_EX_EX": (
        "II_VMAC_f_vmac_bfp_vmul_bfp_core_EX_EX",
        "vec",
        {
            "dst": 6,
            "acc1": 4,
            "s1": 1,
            "s2": 1,
            "acc": 1,
            "srFPFlags": 7,
            "crFPMask": 7,
        },
        {
            "dst": "NoBypass",
            "acc1": "VEC_Bypass",
            "s1": "NoBypass",
            "s2": "NoBypass",
            "acc": "NoBypass",
        },
        [],
        None,
    ),
    "VMAC_f_vmac_bf_vmul_bf_core_Y_Y": (
        "II_VMAC_f_vmac_bf_vmul_bf_core_Y_Y",
        "vec",
        {
            "dst": 6,
            "acc1": 4,
            "s1": 1,
            "s2": 1,
            "acc": 1,
            "srFPFlags": 7,
            "crFPMask": 7,
        },
        {
            "dst": "NoBypass",
            "acc1": "VEC_Bypass",
            "s1": "NoBypass",
            "s2": "NoBypass",
            "acc": "NoBypass",
        },
        [],
        None,
    ),
    "VMAX_LT_bf16": (
        "II_VMAX_LT_bf16",
        "mv",
        {"d": 2, "cmp": 2, "s1": 1, "s2": 1},
        {"d": "MV_Bypass", "cmp": "NoBypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [("L_WM_PORT", 1)],
        None,
    ),
    "VMOV_alu_mv_mv_x": (
        "II_VMOV_alu_mv_mv_x",
        "mv",
        {"dst": 2, "src": 1},
        {"dst": "NoBypass", "src": "NoBypass"},
        [
            ("DM_RM_L0_PORT", 0),
            ("FIFO_EXTRA_RD_PORT", 0),
            ("FIFO_HL_RA_PORT", 0),
            ("LD_FIFO_RA_PORT", 0),
            ("ST_FIFO_RD_PORT", 0),
            ("DM_WM_L0_PORT", 1),
            ("FIFO_EXTRA_WR_PORT", 1),
            ("FIFO_HL_WA_PORT", 1),
            ("LD_FIFO_WA_PORT", 1),
            ("ST_FIFO_WR_PORT", 1),
        ],
        None,
    ),
    "VMUL_f_vmul_bfp_vmul_bfp_core_EX_EX": (
        "II_VMUL_f_vmul_bfp_vmul_bfp_core_EX_EX",
        "vec",
        {"dst": 6, "s1": 1, "s2": 1, "acc": 1, "srFPFlags": 7, "crFPMask": 7},
        {},
        [],
        None,
    ),
    "VMUL_f_vmul_bf_vmul_bf_core_Y_Y": (
        "II_VMUL_f_vmul_bf_vmul_bf_core_Y_Y",
        "vec",
        {"dst": 6, "s1": 1, "s2": 1, "acc": 1, "srFPFlags": 7, "crFPMask": 7},
        {},
        [],
        None,
    ),
    "VSEL_16": (
        "II_VSEL_16",
        "mv",
        {"d": 2, "s1": 1, "s2": 1, "sel": 1},
        {"d": "MV_Bypass", "s1": "MV_Bypass", "s2": "MV_Bypass", "sel": "NoBypass"},
        [("L_RM_PORT", 0)],
        None,
    ),
    "VSHUFFLE_vec_shuffle_x": (
        "II_VSHUFFLE_vec_shuffle_x",
        "mv",
        {"dst": 2, "s1": 1, "s2": 1, "mod": 1},
        {"dst": "MV_Bypass", "s1": "MV_Bypass", "s2": "MV_Bypass", "mod": "NoBypass"},
        [("L_RM_PORT", 0)],
        None,
    ),
    "VST_CONV_bf16_fp32_dmx_sts_srs_bf_idx_imm": (
        "II_VST_CONV_bf16_fp32_dmx_sts_srs_bf_idx_imm",
        "st",
        {"src": 1, "ptr": 1, "imm": 1, "srF2FFlags": 2, "crF2FMask": 1, "crRnd": 1},
        {},
        [("CRRND_RS", 0), ("P_DMV_WRS", 0), ("DMX_WRS", 1), ("DM_ADS", 1)],
        5,
    ),
    "VST_CONV_bf16_fp32_dmx_sts_srs_bf_pstm_nrm_imm": (
        "II_VST_CONV_bf16_fp32_dmx_sts_srs_bf_pstm_nrm_imm",
        "st",
        {
            "ptr_out": 1,
            "src": 1,
            "ptr": 1,
            "imm": 1,
            "srF2FFlags": 2,
            "crF2FMask": 1,
            "crRnd": 1,
        },
        {},
        [("CRRND_RS", 0), ("P_DMV_WRS", 0), ("DMX_WRS", 1), ("DM_ADS", 1)],
        5,
    ),
    "VST_dmx_sts_bm_pstm_nrm_imm": (
        "II_VST_dmx_sts_bm_pstm_nrm_imm",
        "st",
        {"ptr_out": 1, "src": 1, "ptr": 1, "imm": 1},
        {},
        [("P_DMV_WRS", 0), ("DMX_WRS", 1), ("DM_ADS", 1)],
        5,
    ),
    "VST_dmx_sts_x_idx_imm": (
        "II_VST_dmx_sts_x_idx_imm",
        "st",
        {"src": 1, "ptr": 1, "imm": 1},
        {},
        [("P_DMV_WRS", 0), ("QEY_RS_L0_PORT", 0), ("DMX_WRS", 1), ("DM_ADS", 1)],
        5,
    ),
    "VST_dmx_sts_x_pstm_nrm_imm": (
        "II_VST_dmx_sts_x_pstm_nrm_imm",
        "st",
        {"ptr_out": 1, "src": 1, "ptr": 1, "imm": 1},
        {},
        [("P_DMV_WRS", 0), ("QEY_RS_L0_PORT", 0), ("DMX_WRS", 1), ("DM_ADS", 1)],
        5,
    ),
    "VST_FLUSH_512_normal_flush": (
        "II_VST_FLUSH_512_normal_flush",
        "st",
        {
            "fifo_reg_out": 2,
            "ptr_out": 1,
            "avail_out": 1,
            "fifo_reg": 2,
            "ptr": 1,
            "avail": 1,
            "srFifo_of": 2,
        },
        {},
        [
            ("L_RM_PORT", 0),
            ("L_WM_PORT", 0),
            ("AGUS__PE2_DM_AD", 1),
            ("FIFO_STS__ADVANCE_FIFO_R", 1),
            ("P_DMV_WRS", 1),
            ("DMX_STS_FIFO", 2),
            ("DMX_WRS", 2),
            ("DM_ADS", 2),
        ],
        6,
    ),
    "VST_PUSH_576": (
        "II_VST_PUSH_576",
        "st",
        {
            "fifo_reg_out": 2,
            "ptr_out": 1,
            "avail_out": 1,
            "fifo_reg": 2,
            "src": 1,
            "ptr": 1,
            "avail": 1,
            "srFifo_of": 2,
        },
        {},
        [
            ("L_RM_PORT", 0),
            ("L_WM_PORT", 0),
            ("QEY_RS_L0_PORT", 0),
            ("AGUS__PE2_DM_AD", 1),
            ("FIFO_STS__ADVANCE_FIFO_R", 1),
            ("P_DMV_WRS", 1),
            ("DMX_STS_FIFO", 2),
            ("DMX_WRS", 2),
            ("DM_ADS", 2),
        ],
        6,
    ),
}


def itin(defname):
    name, slot, ops, byp, stages, mem = TABLE[defname]
    return dict(name=name, slot=slot, ops=ops, byp=byp, stages=stages, mem=mem)


def _stages(txt):
    # LLVM InstrStage lists: SimpleCycle<U> holds U for one cycle and advances one, PrefixCycle<U> holds U without
    # advancing, EmptyCycles<n> advances n; AvoidPartWordStore is a marker, not a unit.
    out, t = [], 0
    for kind, arg, apws in re.findall(
        r"(SimpleCycle|PrefixCycle|EmptyCycles)<(\w+)>|(AvoidPartWordStore)", txt
    ):
        if apws:
            continue
        if kind == "EmptyCycles":
            t += int(arg)
        else:
            out.append((arg, t))
            t += kind == "SimpleCycle"
    return out


def extract(td_dir, defname):
    """The TABLE row of defname, read from AIE2PGenInstrInfo.td (the def's itinerary and slot) and
    AIE2PGenSchedule.td (the itinerary's InstrItinData) in td_dir."""
    ii = open(td_dir + "/AIE2PGenInstrInfo.td").read().split("\n")
    it = slot = None
    cur = None
    for l in ii:
        m = re.match(r"let Itinerary = (II_\w+)\b", l)
        if m:
            cur = m.group(1)
            continue
        m = re.match(r"def (\w+) : AIE2P_inst_(\w+?)_instr\d+", l)
        if m:
            if m.group(1) == defname:
                it, slot = cur, m.group(2)
                break
            cur = None
    assert it, defname
    sc = open(td_dir + "/AIE2PGenSchedule.td").read()
    line = re.search(r"^\s*(?:Mem)?InstrItinData<%s,.*$" % it, sc, re.M).group(0)
    body = line[line.index(",") + 1 :]
    lists = re.findall(r"\[([^\[\]]*)\]", body)
    ops = {n: int(c) for n, c in re.findall(r"/\*(\w+)\*/(\d+)", lists[1])}
    byp = {}
    if len(lists) > 2 and "Bypass" in lists[2]:
        byp = dict(re.findall(r"/\*(\w+)\*/(\w+)", lists[2]))
    mm = re.search(r"MemoryCycles<\[(\d+)\]>", body)
    return (it, slot, ops, byp, _stages(lists[0]), int(mm.group(1)) if mm else None)


if __name__ == "__main__":
    for d in sys.argv[2:]:
        print("    %r: %r," % (d, extract(sys.argv[1], d)))
