# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""plan_gen.py: the GPT-OSS bundle's MoE planner for 8 token rows, as generated AIE2P assembler functions.

  rt_b8_init(bias, lg)         lg = the router bias, for every row
  rt_b8_blk(step, lg)          lg += step j's x piece . its router block
  pl_tiles(x, xt, j)           step j's x piece as bfp16 tiles at tile 8 j of xt
  pl_pad(xt, from, to)         zero tiles from .. to of xt
  pl_plan(lg, plan, ebase, n)  each of the first n rows' top 4 experts, their softmax, and the plan of the union

A step is bf16: the x piece [8 column tiles][8 rows][8], then the router block [8 column tiles][4 expert tiles]
[8 columns][8 experts]; lg is f32 [4 expert tiles][8 rows][8 experts].

rt_b8_blk is the C++ kernel's bf16 8x8x8 products as Peano compiles them: per column k, a row tile's column of x
broadcast along the experts (vextbcstshfl) times the router block's row broadcast along the rows (vextbcst), into
f32, k after k. It takes two expert tiles a pass, their four accumulators (rows 0-3 and 4-7 of each) resident over
the column tiles, so the x broadcasts serve both tiles.

usage: python3 plan_gen.py [--sim] [--object DIR]
"""

import argparse
import os
import sys

import numpy as np

from air.generators.fa import itin, sm_gen
from air.generators.fa.sm_gen import (
    Op,
    bf16_bytes,
    bfp16_blocks,
    bytes_bf16,
    movxm,
    movxm_lbl,
    schedule,
    vbcst16,
    vshuffle,
)

import q41_gen as Q

# a mv-slot move's LLVM prefix cycles: every register file's write port (and the scalar read port) at issue, so
# nothing else writes a register in that cycle
MV_PORTS = (
    "CRF2BMASK_WM_PORT",
    "CRF2FMASK_WM_PORT",
    "CRF2IMASK_WM_PORT",
    "CRFPMASK_WM_PORT",
    "CRPACKSIGN_WM_PORT",
    "CRSRSSIGN_WM_PORT",
    "CRUNPACKSIGN_WM_PORT",
    "CRUPSSIGN_WM_PORT",
    "CRVADDSIGN_WM_PORT",
    "DC_WM_PORT",
    "DJ_WM_PORT",
    "DN_WM_PORT",
    "L_RM_PORT",
    "L_WM_PORT",
    "M_WM_PORT",
    "P_WM_PORT",
    "RSRC_EXECUTION_TRACE",
)

for _k, _v in {
    "VEXTBCSTSHFL_64": (
        "II_VEXTBCSTSHFL_64",
        "mv",
        {"dst": 2, "s1": 1, "idx": 1, "mod": 1},
        {"dst": "MV_Bypass", "s1": "NoBypass", "idx": "NoBypass", "mod": "NoBypass"},
        [("L_RM_PORT", 0)],
        None,
    ),
    "VEXTBCST_128_vec_extract_broadcast_imm": (
        "II_VEXTBCST_128_vec_extract_broadcast_imm",
        "mv",
        {"dst": 2, "s1": 1, "idx": 1},
        {"dst": "MV_Bypass", "s1": "MV_Bypass", "idx": "NoBypass"},
        [],
        None,
    ),
    "VMAC_f_vmac_bf_vmul_bf_core_X_X": (
        "II_VMAC_f_vmac_bf_vmul_bf_core_X_X",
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
    "VST_PUSH_576_CONV_bfp16ebs8_fp32": (
        "II_VST_PUSH_576_CONV_bfp16ebs8_fp32",
        "st",
        {
            "fifo_reg_out": 4,
            "ptr_out": 1,
            "avail_out": 1,
            "fifo_reg": 4,
            "src": 1,
            "ptr": 1,
            "avail": 1,
            "srF2BFlags": 3,
            "srFifo_of": 2,
            "crF2BMask": 3,
            "crRnd": 2,
        },
        {},
        [
            ("L_RM_PORT", 0),
            ("L_WM_PORT", 0),
            ("CRRND_RS", 1),
            ("FIFO_STS__ADVANCE_FIFO_R", 3),
            ("DMX_STS_FIFO", 4),
            ("DMX_WRS", 4),
            ("DM_ADS", 4),
        ],
        8,
    ),
    "VST_FLUSH_512_CONV_normal_flush": (
        "II_VST_FLUSH_512_CONV_normal_flush",
        "st",
        {
            "fifo_reg_out": 4,
            "ptr_out": 1,
            "avail_out": 1,
            "fifo_reg": 4,
            "ptr": 1,
            "avail": 1,
            "srFifo_of": 2,
        },
        {},
        [
            ("L_RM_PORT", 0),
            ("L_WM_PORT", 0),
            ("FIFO_STS__ADVANCE_FIFO_R", 3),
            ("DMX_STS_FIFO", 4),
            ("DMX_WRS", 4),
            ("DM_ADS", 4),
        ],
        8,
    ),
    "ST_dms_sts_pstm_nrm_imm": (
        "II_ST_dms_sts_pstm_nrm_imm",
        "st",
        {"ptr_out": 1, "src": 1, "ptr": 1, "imm": 1},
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
    "VLDB_dmx_ldb_x_pstm_nrm_imm": (
        "II_VLDB_dmx_ldb_x_pstm_nrm_imm",
        "ldb",
        {"dst": 7, "ptr_out": 1, "ptr": 1, "imm": 1},
        {},
        [("QEY_WB_L0_PORT", 6)],
        5,
    ),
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
    "MOVS": (
        "II_MOVS",
        "st",
        {"dst": 1, "src": 1},
        {},
        [("DJ_WM_PORT", 0), ("DN_WM_PORT", 0), ("M_WM_PORT", 0), ("R_RS_PORT", 0)],
        None,
    ),
    "MOV_alu_mv_mv_mv_scl": (
        "II_MOV_alu_mv_mv_mv_scl",
        "mv",
        {"dst": 1, "src": 1},
        {},
        [
            (p, 0)
            for p in MV_PORTS
            + ("AGU_RM_PORT", "COL", "DC_RM_PORT", "DJ_RM_PORT", "DN_RM_PORT")
            + ("M_RM_PORT", "P_RM_PORT")
        ],
        None,
    ),
    "MUL": ("II_MUL", "alu", {"d0": 2, "s0": 1, "s1": 1}, {}, [("R_WA_PORT", 1)], None),
    "SUB": ("II_SUB", "alu", {"d0": 1, "s0": 1, "s1": 1, "srCarry": 1}, {}, [], None),
    "ADD_NC_mv_add_ri": (
        "II_ADD_NC_mv_add_ri",
        "mv",
        {"dst": 1, "s0": 1, "imm": 1},
        {},
        [(p, 0) for p in MV_PORTS],
        None,
    ),
    "ADD_alu_r_rr": (
        "II_ADD_alu_r_rr",
        "alu",
        {"d0": 1, "s0": 1, "s1": 1, "srCarry": 1},
        {},
        [],
        None,
    ),
    "ADD_add_r_ri": (
        "II_ADD_add_r_ri",
        "alu",
        {"d0": 1, "s0": 1, "imm": 1, "srCarry": 1},
        {},
        [],
        None,
    ),
    "XOR": ("II_XOR", "alu", {"d0": 1, "s0": 1, "s1": 1}, {}, [], None),
    "LSHL": ("II_LSHL", "alu", {"d0": 1, "s0": 1, "s1": 1}, {}, [], None),
    "ASHL": ("II_ASHL", "alu", {"d0": 1, "s0": 1, "s1": 1}, {}, [], None),
    "LT": ("II_LT", "alu", {"d0": 1, "s0": 1, "s1": 1}, {}, [], None),
    "LTU": ("II_LTU", "alu", {"d0": 1, "s0": 1, "s1": 1}, {}, [], None),
    "GEU": ("II_GEU", "alu", {"d0": 1, "s0": 1, "s1": 1}, {}, [], None),
    "EQ": ("II_EQ", "alu", {"d0": 1, "s0": 1, "s1": 1}, {}, [], None),
    "NE": ("II_NE", "alu", {"d0": 1, "s0": 1, "s1": 1}, {}, [], None),
    "EQZ": ("II_EQZ", "alu", {"d0": 1, "s0": 1}, {}, [], None),
    "NEZ": ("II_NEZ", "alu", {"d0": 1, "s0": 1}, {}, [], None),
    "CLZ": ("II_CLZ", "alu", {"d0": 1, "s0": 1}, {}, [], None),
    "SEL_NEZ": (
        "II_SEL_NEZ",
        "alu",
        {"d0": 1, "s0": 1, "s1": 1, "s2": 1},
        {},
        [("L_RM_PORT", 0)],
        None,
    ),
    "SEL_EQZ": (
        "II_SEL_EQZ",
        "alu",
        {"d0": 1, "s0": 1, "s1": 1, "s2": 1},
        {},
        [("L_RM_PORT", 0)],
        None,
    ),
    "MAC": (
        "II_MAC",
        "alu",
        {"d0": 2, "a0": 2, "s0": 1, "s1": 1},
        {},
        [("R_WA_PORT", 1)],
        None,
    ),
    "LDA_dms_lda_idx_imm": (
        "II_LDA_dms_lda_idx_imm",
        "lda",
        {"dst": 7, "ptr": 1, "imm": 1},
        {},
        [
            ("AGUA__AGI_I", 0),
            ("DM_ADA", 1),
            ("DC_WM_PORT", 6),
            ("DJ_WM_PORT", 6),
            ("DN_WM_PORT", 6),
            ("M_WM_PORT", 6),
            ("P_WM_PORT", 6),
            ("QEY_WA_L0_PORT", 6),
            ("R_WA_PORT", 6),
        ],
        5,
    ),
    "LDA_dms_lda_idx": (
        "II_LDA_dms_lda_idx",
        "lda",
        {"dst": 7, "ptr": 1, "dj": 1},
        {},
        [
            ("AGUA__AGI_I", 0),
            ("DM_ADA", 1),
            ("DC_WM_PORT", 6),
            ("DJ_WM_PORT", 6),
            ("DN_WM_PORT", 6),
            ("M_WM_PORT", 6),
            ("P_WM_PORT", 6),
            ("QEY_WA_L0_PORT", 6),
            ("R_WA_PORT", 6),
        ],
        5,
    ),
    "LDA_dms_lda_pstm_nrm_imm": (
        "II_LDA_dms_lda_pstm_nrm_imm",
        "lda",
        {"dst": 7, "ptr_out": 1, "ptr": 1, "imm": 1},
        {},
        [
            ("AGUA__AGI_I", 0),
            ("AGUA__AGU_C1", 0),
            ("AGUA__AGU_M_CG20S", 0),
            ("AGUA__AG_P", 0),
            ("DM_ADA", 1),
            ("DC_WM_PORT", 6),
            ("DJ_WM_PORT", 6),
            ("DN_WM_PORT", 6),
            ("M_WM_PORT", 6),
            ("P_WM_PORT", 6),
            ("QEY_WA_L0_PORT", 6),
            ("R_WA_PORT", 6),
        ],
        5,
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
    "ST_dms_sts_idx": (
        "II_ST_dms_sts_idx",
        "st",
        {"src": 1, "ptr": 1, "dj": 1},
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
    "VBNEG_LTZ_s32": (
        "II_VBNEG_LTZ_s32",
        "mv",
        {"d": 2, "cmp": 2, "s2": 1},
        {"d": "MV_Bypass", "cmp": "NoBypass", "s2": "MV_Bypass"},
        [("L_WM_PORT", 1)],
        None,
    ),
    "VMAX_LT_32_vaddSign1": (
        "II_VMAX_LT_32_vaddSign1",
        "mv",
        {"d": 2, "cmp": 2, "s1": 1, "s2": 1, "vaddSign1": 1},
        {"d": "MV_Bypass", "cmp": "NoBypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [("L_WM_PORT", 1)],
        None,
    ),
    "VSEL_32": (
        "II_VSEL_32",
        "mv",
        {"d": 2, "s1": 1, "s2": 1, "sel": 1},
        {"d": "MV_Bypass", "s1": "MV_Bypass", "s2": "MV_Bypass", "sel": "NoBypass"},
        [("L_RM_PORT", 0)],
        None,
    ),
    "VEQZ_32": (
        "II_VEQZ_32",
        "mv",
        {"cmp": 2, "s2": 1},
        {"cmp": "NoBypass", "s2": "MV_Bypass"},
        [("L_WM_PORT", 1)],
        None,
    ),
    "VSUB_32": (
        "II_VSUB_32",
        "mv",
        {"d": 2, "s1": 1, "s2": 1},
        {"d": "MV_Bypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [],
        None,
    ),
    "VADD_32": (
        "II_VADD_32",
        "mv",
        {"d": 2, "s1": 1, "s2": 1},
        {"d": "MV_Bypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [],
        None,
    ),
    "VBOR": (
        "II_VBOR",
        "mv",
        {"d": 2, "s1": 1, "s2": 1},
        {"d": "MV_Bypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [],
        None,
    ),
    "VBAND": (
        "II_VBAND",
        "mv",
        {"d": 2, "s1": 1, "s2": 1},
        {"d": "MV_Bypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [],
        None,
    ),
    "VMIN_GE_32_vaddSign1": (
        "II_VMIN_GE_32_vaddSign1",
        "mv",
        {"d": 2, "cmp": 2, "s1": 1, "s2": 1, "vaddSign1": 1},
        {"d": "MV_Bypass", "cmp": "NoBypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [("L_WM_PORT", 1)],
        None,
    ),
    "VSHIFT": (
        "II_VSHIFT",
        "mv",
        {"d": 2, "s1": 1, "s2": 1, "shift": 1},
        {"d": "MV_Bypass", "s1": "MV_Bypass", "s2": "MV_Bypass", "shift": "NoBypass"},
        [("L_RM_PORT", 0)],
        None,
    ),
    "VEXTBCST_32_vec_extract_broadcast_imm": (
        "II_VEXTBCST_32_vec_extract_broadcast_imm",
        "mv",
        {"dst": 2, "s1": 1, "idx": 1},
        {"dst": "MV_Bypass", "s1": "MV_Bypass", "idx": "NoBypass"},
        [],
        None,
    ),
    "VBCST_32": (
        "II_VBCST_32",
        "mv",
        {"dst": 2, "src": 1},
        {"dst": "MV_Bypass", "src": "NoBypass"},
        [("L_RM_PORT", 0)],
        None,
    ),
    "VLT_32_vaddSign1": (
        "II_VLT_32_vaddSign1",
        "mv",
        {"cmp": 2, "s1": 1, "s2": 1, "vaddSign1": 1},
        {"cmp": "NoBypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [("L_WM_PORT", 1)],
        None,
    ),
    "VSUB_f_vmac_cm2_add_reg": (
        "II_VSUB_f_vmac_cm2_add_reg",
        "vec",
        {"dst": 6, "acc1": 4, "acc2": 4, "acc": 1, "srFPFlags": 7, "crFPMask": 7},
        {
            "dst": "NoBypass",
            "acc1": "VEC_Bypass",
            "acc2": "VEC_Bypass",
            "acc": "NoBypass",
        },
        [("DM_RM_L0_PORT", 3)],
        None,
    ),
    "VADD_f_vmac_cm2_add_reg": (
        "II_VADD_f_vmac_cm2_add_reg",
        "vec",
        {"dst": 6, "acc1": 4, "acc2": 4, "acc": 1, "srFPFlags": 7, "crFPMask": 7},
        {
            "dst": "NoBypass",
            "acc1": "VEC_Bypass",
            "acc2": "VEC_Bypass",
            "acc": "NoBypass",
        },
        [("DM_RM_L0_PORT", 3)],
        None,
    ),
    "VLDA_dmw_lda_w_pstm_nrm": (
        "II_VLDA_dmw_lda_w_pstm_nrm",
        "lda",
        {"dst": 7, "ptr_out": 1, "ptr": 1, "mod": 1},
        {},
        [
            ("AGUA__AGI_I", 0),
            ("AGUA__AGU_C1", 0),
            ("AGUA__AG_P", 0),
            ("M_RA_PORT", 0),
            ("DM_ADA", 1),
            ("QEY_WA_L0_PORT", 6),
        ],
        5,
    ),
    "VST_dmw_sts_w_idx_imm": (
        "II_VST_dmw_sts_w_idx_imm",
        "st",
        {"src": 1, "ptr": 1, "imm": 1},
        {},
        [("QEY_RS_L0_PORT", 0), ("DMW_WRS", 1), ("DM_ADS", 1)],
        5,
    ),
    "VLDA_dmx_lda_bm_spill": (
        "II_VLDA_dmx_lda_bm_spill",
        "lda",
        {"dst": 7, "imm": 1, "sp": 1},
        {},
        [("AGUA__AGI_I", 0), ("DM_ADA", 1), ("DM_WM_L0_PORT", 6)],
        5,
    ),
    "VST_dmx_sts_bm_spill": (
        "II_VST_dmx_sts_bm_spill",
        "st",
        {"src": 1, "imm": 1, "sp": 1},
        {},
        [("DMX_WRS", 1), ("DM_ADS", 1)],
        5,
    ),
    "VLDA_dmx_lda_x_spill": (
        "II_VLDA_dmx_lda_x_spill",
        "lda",
        {"dst": 7, "imm": 1, "sp": 1},
        {},
        [("AGUA__AGI_I", 0), ("DM_ADA", 1), ("QEY_WA_L0_PORT", 6)],
        5,
    ),
    "VST_dmx_sts_x_spill": (
        "II_VST_dmx_sts_x_spill",
        "st",
        {"src": 1, "imm": 1, "sp": 1},
        {},
        [("QEY_RS_L0_PORT", 0), ("DMX_WRS", 1), ("DM_ADS", 1)],
        5,
    ),
    "VST_dmx_sts_x_pstm_nrm_imm": (
        "II_VST_dmx_sts_x_pstm_nrm_imm",
        "st",
        {"ptr_out": 1, "src": 1, "ptr": 1, "imm": 1},
        {},
        [("QEY_RS_L0_PORT", 0), ("DMX_WRS", 1), ("DM_ADS", 1)],
        5,
    ),
    "VLDA_dmx_lda_x_idx_imm": (
        "II_VLDA_dmx_lda_x_idx_imm",
        "lda",
        {"dst": 7, "ptr": 1, "imm": 1},
        {},
        [("AGUA__AGI_I", 0), ("DM_ADA", 1), ("QEY_WA_L0_PORT", 6)],
        5,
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
    "GE": ("II_GE", "alu", {"d0": 1, "s0": 1, "s1": 1}, {}, [], None),
}.items():
    itin.TABLE.setdefault(_k, _v)

KEY = "pl"
CFG_X = "r0"  # 60: 32 bf16 x bf16 elementwise into f32
T4X8, BSHF = "r1", "r29"  # vshuffle 29 (T16_4x8); vextbcstshfl's shuffle, 28 (T16_8x4)
KIDX = ["r%d" % (16 + k) for k in range(8)]
STEP_X = 1024  # bytes: the router block after the x piece
BLK = 72


def sop(defn, text, reads, writes, sem):
    return Op(defn, text, reads, writes, sem)


def vextbcstshfl64(d, s1, idx):
    return Op(
        "VEXTBCSTSHFL_64",
        f"vextbcstshfl.64 {d}, {s1}, {idx}, {BSHF}",
        [(s1, "s1"), (idx, "idx"), (BSHF, "mod")],
        [(d, "dst")],
        ("ebs64", d, s1),
    )


def vextbcst128(d, s1, i):
    return Op(
        "VEXTBCST_128_vec_extract_broadcast_imm",
        f"vextbcst.128 {d}, {s1}, #{i}",
        [(s1, "s1")],
        [(d, "dst")],
        ("eb128", d, s1, i),
    )


def vmac_xx(d, acc, s1, s2):
    return Op(
        "VMAC_f_vmac_bf_vmul_bf_core_X_X",
        f"vmac.f {d}, {acc}, {s1}, {s2}, {CFG_X}",
        [(acc, "acc1"), (s1, "s1"), (s2, "s2"), (CFG_X, "acc")],
        [(d, "dst")],
        ("macxx", d, acc, s1, s2),
    )


def vldb_x(x, p, imm=64):
    return Op(
        "VLDB_dmx_ldb_x_pstm_nrm_imm",
        f"vldb {x}, [{p}], #{imm}",
        [(p, "ptr")],
        [(x, "dst"), (p, "ptr_out")],
        ("ldx", x, p, imm),
    )


def padda(p, imm):
    return Op(
        "PADDA_pstm_nrm_imm",
        f"padda [{p}], #{imm}",
        [(p, "ptr")],
        [(p, "ptr_out")],
        ("padd", p, imm),
    )


def Loop(body, tag):
    return Q.Loop(body, tag, compact=True)


def lg_at(g):
    """lg's expert tile g: (pointer, offset); p1 = lg, p2 = lg + 512"""
    return ("p1", 256 * g) if g < 2 else ("p2", 256 * (g - 2))


# ---------------------------------------------------------------- rt_b8_init


def init_ops():
    """p0 = bias, p1 / p2 = lg: lg[g][r][e] = bias[8 g + e], the bf16 widened by a multiply by 1"""
    ops = [
        movxm("r2", 828),
        movxm("r3", 12, True),
        movxm("r4", 13, True),
        movxm("r5", 0x3F80),
        sm_gen.vlda_x("x0", "p0"),
        vbcst16("x2", "r5"),
        vbcst16("x3", "r5"),
        # bias as [b0 b0 b1 b1] / [b2 b2 b3 b3] in 128-bit pieces, b g its g-th 8
        vshuffle("x10", "x0", "x0", "r3"),
        vshuffle("x11", "x0", "x0", "r4"),
    ]
    for g, y in enumerate(("y2", "y3", "y4", "y2")):
        src, mode = ("x10" if g < 2 else "x11"), ("r3" if g % 2 == 0 else "r4")
        a, b = sm_gen.yx(y)
        ops += [vshuffle(a, src, src, mode), vshuffle(b, src, src, mode)]
        ops += [sm_gen.vmul_yy("dm%d" % g, y, "y1", "r2")]
        p, at = lg_at(g)
        ops += [Q.st_bm(bm, p, at + 64 * q) for q, bm in enumerate(Q.bm4("dm%d" % g))]
    return ops


def init_model(bias):
    """bias [32] bf16 bits -> lg [256] f32"""
    b = bytes_bf16(np.asarray(bias, np.uint16).view(np.uint8))
    return np.repeat(b.reshape(4, 1, 8), 8, axis=1).reshape(-1).astype(np.float32)


# ---------------------------------------------------------------- rt_b8_blk


PASS_PTRS = (("p3", "p4"), ("p5", "p6"))  # per pass: the x piece, the router block


def blk_pass_ops(gp):
    """one column tile for expert tiles 2 gp, 2 gp + 1"""
    px, pw = PASS_PTRS[gp]
    ops = [sm_gen.vlda_x("x0", px), sm_gen.vlda_x("x1", px)]
    ops += [vldb_x(x, pw) for x in ("x2", "x3", "x4", "x5")]
    ops += [padda(pw, 256)]
    # x's column k: [k][row] pieces of four rows, then broadcast along the experts
    ops += [vshuffle("x0", "x0", "x0", T4X8), vshuffle("x1", "x1", "x1", T4X8)]
    for k in range(8):
        ops += [
            vextbcstshfl64("x6", "x0", KIDX[k]),
            vextbcstshfl64("x7", "x1", KIDX[k]),
            vextbcst128("x8", "x2" if k < 4 else "x3", k % 4),
            vextbcst128("x9", "x4" if k < 4 else "x5", k % 4),
        ]
        for dm, a, b in (
            ("dm1", "x6", "x8"),
            ("dm2", "x7", "x8"),
            ("dm3", "x6", "x9"),
            ("dm4", "x7", "x9"),
        ):
            ops += [vmac_xx(dm, dm, a, b)]
    return ops


def blk_acc(gp, store):
    """the pass's four accumulators: rows 0-3 / 4-7 of expert tile 2 gp (dm1 / dm2) and 2 gp + 1 (dm3 / dm4)"""
    ops = []
    for t in range(2):
        p, at = lg_at(2 * gp + t)
        for h in range(2):
            for q, bm in enumerate(Q.bm4("dm%d" % (1 + 2 * t + h))[:2]):
                ops += [(Q.st_bm if store else Q.ld_bm)(bm, p, at + 128 * h + 64 * q)]
    return ops


def loop_setup(tag, trips, key=KEY):
    return [
        movxm_lbl("ls", ".L%s_ls_%s" % (key, tag)),
        movxm_lbl("le", ".L%s_le_%s" % (key, tag)),
        movxm("lc", trips),
    ]


def blk_items():
    """function() items: two passes, each a zero-overhead loop over the 8 column tiles"""
    consts = [movxm(CFG_X, 60, True), movxm(T4X8, 29, True), movxm(BSHF, 28, True)]
    consts += [movxm(r, k, True) for k, r in enumerate(KIDX)]
    body0, late0 = Q.trim_loop(schedule(blk_pass_ops(0)))
    body1, late1 = Q.trim_loop(schedule(blk_pass_ops(1)))
    return [
        *schedule(consts + blk_acc(0, False) + loop_setup(0, 8)),
        Loop(body0, 0),
        *[[]] * late0,
        *schedule(blk_acc(0, True) + blk_acc(1, False) + loop_setup(1, 8)),
        Loop(body1, 1),
        *[[]] * late1,
        *schedule(blk_acc(1, True)),
    ]


def blk_bundles():
    """the bundles a call runs, for the simulator"""
    items = blk_items()
    out = []
    for it in items:
        out += it.body * 8 if isinstance(it, Q.Loop) else [it]
    return out


def blk_model(step, lg):
    """step [2560] bf16 bits, lg [256] f32 -> lg"""
    v = bytes_bf16(np.asarray(step, np.uint16).view(np.uint8))
    x = v[:512].reshape(8, 8, 8)  # [c][row][k]
    w = v[512:].reshape(8, 4, 8, 8)  # [c][g][k][e]
    lg = lg.reshape(4, 8, 8).copy()
    for g in range(4):
        for c in range(8):
            for k in range(8):
                lg[g] = (lg[g] + np.outer(x[c][:, k], w[c, g, k])).astype(np.float32)
    return lg.reshape(-1)


# ---------------------------------------------------------------- pl_tiles


def push_conv(dm):
    return Op(
        "VST_PUSH_576_CONV_bfp16ebs8_fp32",
        f"vst.push.576.conv.bfp16ebs8.fp32 {dm}, [p2, sf, r26]",
        [("sf", "fifo_reg"), (dm, "src"), ("p2", "ptr"), ("r26", "avail")],
        [("sf", "fifo_reg_out"), ("p2", "ptr_out"), ("r26", "avail_out")],
        ("pushconv", dm),
    )


def flush_conv():
    return Op(
        "VST_FLUSH_512_CONV_normal_flush",
        "vst.flush.512.conv [p2, sf, r26]",
        [("sf", "fifo_reg"), ("p2", "ptr"), ("r26", "avail")],
        [("sf", "fifo_reg_out"), ("p2", "ptr_out"), ("r26", "avail_out")],
        ("flush",),
    )


def tiles_ops():
    """p0 = x piece, p1 = xt, r0 = j: each 8x8 tile widened to f32 and pushed out as bfp16 from tile 8 j"""
    ops = [
        movxm("r26", 0, True),
        movxm("r1", 8 * BLK, True),
        Op(
            "MUL",
            "mul r2, r0, r1",
            [("r0", "s0"), ("r1", "s1")],
            [("r2", "d0")],
            ("mul", "r2"),
        ),
        Op("MOVS", "movs m0, r2", [("r2", "src")], [("m0", "dst")], ("movp", "m0")),
        Op(
            "MOV_alu_mv_mv_mv_scl",
            "mov p2, p1",
            [("p1", "src")],
            [("p2", "dst")],
            ("movp", "p2"),
        ),
        Op(
            "PADDA_pstm_nrm",
            "padda [p2], m0",
            [("p2", "ptr"), ("m0", "mod")],
            [("p2", "ptr_out")],
            ("paddm", "p2"),
        ),
    ]
    for c in range(8):
        dm = "dm%d" % (c % 4)
        ops += [
            sm_gen.vlda_conv("cml" + dm[2:], "p0"),
            sm_gen.vlda_conv("cmh" + dm[2:], "p0"),
        ]
        ops += [push_conv(dm), flush_conv()]
    return ops


def tiles_model(x):
    """x [512] bf16 bits -> 8 tiles of 72 bytes"""
    f = bytes_bf16(np.asarray(x, np.uint16).view(np.uint8)).reshape(8, 64)
    out = []
    for t in f:
        e, m = bfp16_blocks(t.astype(np.float32))
        out += [
            np.concatenate([e[i : i + 1], m[8 * i : 8 * i + 8].view(np.uint8)])
            for i in range(8)
        ]
    return np.concatenate(out)


# ---------------------------------------------------------------- pl_pad


def pad_items():
    """xt[from * 72 .. to * 72) = 0, eight bytes a trip; nothing when from >= to. r0 = from, r1 = to."""
    alu = lambda d, t, a, b, sem: Op(
        d, f"{t} {sem[1]}, {a}, {b}", [(a, "s0"), (b, "s1")], [(sem[1], "d0")], sem
    )  # noqa: E731
    ops = [
        alu("SUB", "sub", "r1", "r0", ("sub", "r3")),
        movxm("r4", 9, True),
        movxm("r5", BLK, True),
        movxm("r7", 0, True),
    ]
    ops2 = [
        alu("MUL", "mul", "r3", "r4", ("mul", "r3")),
        alu("MUL", "mul", "r0", "r5", ("mul", "r6")),
    ]
    tail = [
        Op("MOVS", "movs m0, r6", [("r6", "src")], [("m0", "dst")], ("movp", "m0")),
        Op(
            "PADDA_pstm_nrm",
            "padda [p0], m0",
            [("p0", "ptr"), ("m0", "mod")],
            [("p0", "ptr_out")],
            ("paddm", "p0"),
        ),
        movxm_lbl("ls", ".L%s_ls_pad" % KEY),
        movxm_lbl("le", ".L%s_le_pad" % KEY),
        Op(
            "ADD_NC_mv_add_ri",
            "add.nc lc, r3, #0",
            [("r3", "s0")],
            [("lc", "dst")],
            ("movp", "lc"),
        ),
    ]
    st = lambda: Op(
        "ST_dms_sts_pstm_nrm_imm",
        "st r7, [p0], #4",
        [("r7", "src"), ("p0", "ptr")],
        [("p0", "ptr_out")],
        ("stw4", "r7", "p0"),
    )  # noqa: E731
    full_nop = "nopa ; nopb ; nops ; nopx ; nopm ; nopv"
    return (
        [
            "ge r2, r0, r1",
            "jnz r2, #.L%s_pad_end" % KEY,
        ]
        + ["nop"] * 5
        + schedule(ops + ops2 + tail)
        + [full_nop] * 6
        + [
            Loop([[st()], [st()]], "pad"),
            ".p2align 4",
            ".L%s_pad_end:" % KEY,
        ]
    )


# ---------------------------------------------------------------- pl_plan: scalar float steps
#
# The planner's float arithmetic on the scalar unit, as integer code that rounds as IEEE single precision does
# (round to nearest, ties to even), for the operands it sees: positive normal numbers or +0.

ALU = {
    "add": "ADD_alu_r_rr",
    "sub": "SUB",
    "and": "AND",
    "or": "OR",
    "xor": "XOR",
    "lshl": "LSHL",
    "ashl": "ASHL",
    "mul": "MUL",
    "lt": "LT",
    "ltu": "LTU",
    "ge": "GE",
    "geu": "GEU",
    "eq": "EQ",
    "ne": "NE",
}
SEL = "r27"  # sel.nez's condition register


class Pool:
    """a phase's constants, each in a register of its own (set by setup())"""

    def __init__(self, regs):
        self.free, self.reg = list(regs), {}

    def __call__(self, v):
        if v not in self.reg:
            self.reg[v] = self.free.pop(0)
        return self.reg[v]

    def setup(self):
        return [movxm(r, v, True) for v, r in self.reg.items()]


def a2(op, d, x, y):
    return Op(
        ALU[op],
        f"{op} {d}, {x}, {y}",
        [(x, "s0"), (y, "s1")],
        [(d, "d0")],
        ("alu", op, d),
    )


def a1(op, d, x):
    return Op(op.upper(), f"{op} {d}, {x}", [(x, "s0")], [(d, "d0")], ("alu1", op, d))


def sel(d, x, y):
    """d = r27 ? x : y"""
    return Op(
        "SEL_NEZ",
        f"sel.nez {d}, {x}, {y}, {SEL}",
        [(x, "s0"), (y, "s1"), (SEL, "s2")],
        [(d, "d0")],
        ("sel", d),
    )


def split_ops(K, x, e, m1, m0):
    """x's exponent field e and 24-bit mantissa as 12-bit halves m1, m0 (x a positive normal number)"""
    return [
        a2("lshl", e, x, K(-23)),
        a2("and", m0, x, K(0x7FFFFF)),
        a2("or", m0, m0, K(0x800000)),
        a2("lshl", m1, m0, K(-12)),
        a2("and", m0, m0, K(4095)),
    ]


def fmul_ops(K, out, ea, a1_, a0, eb, b1, b0, t):
    """out = the rounded product of the numbers split as (e, m1, m0); +0 when either exponent is 0. t: 5 temps."""
    mid, lo, hi, u, w = t
    return [
        a2("mul", mid, a1_, b0),
        a2("mul", u, a0, b1),
        a2("add", mid, mid, u),
        a2("mul", lo, a0, b0),
        a2("and", u, mid, K(4095)),
        a2("lshl", u, u, K(12)),
        a2("add", lo, lo, u),
        a2("mul", hi, a1_, b1),
        a2("lshl", u, mid, K(-12)),
        a2("add", hi, hi, u),
        a2("lshl", u, lo, K(-24)),
        a2("add", hi, hi, u),
        a2("and", lo, lo, K(0xFFFFFF)),
        # hi:lo = the 48-bit product; r27 = it has 48 bits (the mantissa is hi, else hi:lo >> 23)
        a2("lshl", SEL, hi, K(-23)),
        a2("lshl", u, hi, K(1)),
        a2("lshl", w, lo, K(-23)),
        a2("or", u, u, w),
        sel(mid, hi, u),
        a2("and", w, lo, K(0x7FFFFF)),
        sel(w, lo, w),
        sel(u, K(0x800000), K(0x400000)),
        # round half to even: up = rem > half or (rem == half and the mantissa is odd)
        a2("ltu", hi, u, w),
        a2("eq", u, w, u),
        a2("and", w, mid, K(1)),
        a2("and", u, u, w),
        a2("or", hi, hi, u),
        a2("add", mid, mid, hi),
        a2("add", out, ea, eb),
        a2("sub", out, out, K(127)),
        a2("add", out, out, SEL),
        a2("lshl", u, mid, K(-24)),
        a2("add", out, out, u),
        a2("sub", u, K(0), u),
        a2("lshl", mid, mid, u),
        a2("lshl", out, out, K(23)),
        a2("and", mid, mid, K(0x7FFFFF)),
        a2("or", out, out, mid),
        a2("mul", u, ea, eb),
        a1("eqz", SEL, u),
        sel(out, K(0), out),
    ]


def addi(d, x, imm):
    # a 7-bit signed immediate; the assembler wraps a larger one without a word
    assert -64 <= imm < 64, "add #%d: out of range" % imm
    return Op(
        "ADD_add_r_ri",
        f"add {d}, {x}, #{imm}",
        [(x, "s0")],
        [(d, "d0")],
        ("addi", d, imm),
    )


def i2f_ops(K, out, n, t):
    """out = the rounded float of n, 0 <= n < 2^31. t: 4 temps."""
    lz, sh, m, u = t
    return [
        a1("clz", lz, n),
        a2("sub", sh, K(8), lz),
        a2("sub", u, lz, K(8)),
        a2("lshl", m, n, u),
        # the bits shifted out against half the mantissa's last place, when sh > 0
        a2("lshl", u, K(1), sh),
        a2("sub", u, u, K(1)),
        a2("and", u, n, u),
        addi(out, sh, -1),
        a2("lshl", out, K(1), out),
        a2("ltu", SEL, out, u),
        a2("eq", u, u, out),
        a2("and", out, m, K(1)),
        a2("and", u, u, out),
        a2("or", u, u, SEL),
        a2("lt", SEL, K(0), sh),
        a2("and", u, u, SEL),
        a2("add", m, m, u),
        a2("lshl", u, m, K(-24)),
        a2("sub", sh, K(0), u),
        a2("lshl", m, m, sh),
        a2("sub", out, K(158), lz),
        a2("add", out, out, u),
        a2("lshl", out, out, K(23)),
        a2("and", m, m, K(0x7FFFFF)),
        a2("or", out, out, m),
        a1("eqz", SEL, n),
        sel(out, K(0), out),
    ]


def f2i_ops(K, out, x, t):
    """out = the integer part of x, a positive float below 2^31. t: 2 temps."""
    e, m = t
    return [
        a2("lshl", e, x, K(-23)),
        a2("and", m, x, K(0x7FFFFF)),
        a2("or", m, m, K(0x800000)),
        a2("sub", out, e, K(150)),
        a2("lshl", out, m, out),
        a2("lt", SEL, e, K(127)),
        sel(out, K(0), out),
    ]


def fdiv1_ops(K, out, x, t):
    """out = the rounded 1 / x, x a positive normal float: long division of the mantissas. t: 4 temps."""
    m, r, q, u = t
    ops = [
        a2("and", m, x, K(0x7FFFFF)),
        a2("or", m, m, K(0x800000)),
        a2("or", r, K(0x800000), K(0x800000)),
        a2("and", q, K(0), K(0)),
    ]
    for _ in range(24):
        ops += [
            a2("add", r, r, r),
            a2("geu", SEL, r, m),
            a2("sub", u, r, m),
            sel(r, u, r),
            a2("add", q, q, q),
            a2("add", q, q, SEL),
        ]
    ops += [
        a2("add", r, r, r),
        a2("ltu", SEL, m, r),
        a2("eq", r, r, m),
        a2("and", u, q, K(1)),
        a2("and", r, r, u),
        a2("or", r, r, SEL),
        a2("add", q, q, r),
        a2("lshl", u, q, K(-24)),
        a2("sub", r, K(0), u),
        a2("lshl", q, q, r),
        a2("lshl", m, x, K(-23)),
        a2("sub", out, K(253), m),
        a2("add", out, out, u),
        a2("sub", m, K(254), m),
        a2("lshl", out, out, K(23)),
        a2("and", q, q, K(0x7FFFFF)),
        a2("or", out, out, q),
        a2("lshl", m, m, K(23)),
        a2("and", u, x, K(0x7FFFFF)),
        a1("eqz", SEL, u),
        sel(out, m, out),
    ]
    return ops


# ---------------------------------------------------------------- pl_plan
#
# pl_plan(lg, plan, ebase, nlive): each live row's top 4 of the 32 experts (ties to the lower expert), scored by a
# softmax over them, and the plan of the union in first-use order. Plan words: 0 turns, 1 experts in the union,
# 8 .. 39 the slots' expert ids (+ ebase, -1 for an empty slot), from word 40 the scores f32 [slot][8 rows].
#
# The C++ kernel's arithmetic: the selection compares order-preserving int keys of the logits; l0 - l and
# d * 65536 + 0.5 go through the accumulators' fp32 adder (vsub.f / vadd.f), the other float steps round as IEEE
# single precision does (here in integer code on the scalar unit), and 2^-d comes from a Q27 table of 2^(-j / 256)
# by linear interpolation. Phases, each over the live rows or their picks, keep their values on the stack.

NE, TOPK, ROWS = 32, 4, 8
IDS, SCORES, PLAN_WORDS = 8, 40, 40 + 32 * 8
EXP2_Q27 = [round(2**27 * 2 ** (-j / 256)) for j in range(257)]
LOG2E = 0x3FB8AA3B
# stack arrays of 32 words (sp offsets)
ARR = {
    k: -128 * (i + 1)
    for i, k in enumerate(
        (
            "al",
            "bl",
            "d",
            "y",
            "yh",
            "e",
            "s",
            "slot",
            "ex",
            "top",
            "inv",
            "inv1",
            "inv2",
        )
    )
}
FRAME = 128 * (len(ARR) + 1) + 64
SIM_SYM = {".Lpl_exp2": 0xE000, ".Lpl_idx": 0xE800}


def model_fmul(a, b):
    """numpy model of fmul_ops: a, b uint32 bits of positive normal floats or +0"""
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    ea, eb = (a >> 23) & 255, (b >> 23) & 255
    ma, mb = (a & 0x7FFFFF) | (1 << 23), (b & 0x7FFFFF) | (1 << 23)
    p = ma * mb  # 48 bits
    big = p >> 47
    mant, rem = p >> (23 + big), p & ((1 << (23 + big)) - 1)
    half = 1 << (22 + big)
    mant = mant + ((rem > half) | ((rem == half) & ((mant & 1) == 1)))
    carry = mant >> 24
    e = ea + eb - 127 + big + carry
    out = (e << 23) | ((mant >> carry) & 0x7FFFFF)
    return np.where((ea == 0) | (eb == 0), 0, out).astype(np.uint32)


def model_i2f(n):
    """numpy model of i2f_ops: 0 <= n < 2^31"""
    n = np.asarray(n, np.int64)
    msb = np.array([int(v).bit_length() - 1 for v in n.reshape(-1)], np.int64).reshape(
        n.shape
    )
    sh = msb - 23
    mant = np.where(sh <= 0, n << np.maximum(-sh, 0), n >> np.maximum(sh, 0))
    rem = n & ((1 << np.maximum(sh, 0)) - 1)
    half = np.where(sh > 0, 1 << np.maximum(sh - 1, 0), 0)
    mant = mant + ((sh > 0) & ((rem > half) | ((rem == half) & ((mant & 1) == 1))))
    carry = mant >> 24
    out = ((msb + carry + 127) << 23) | ((mant >> carry) & 0x7FFFFF)
    return np.where(n == 0, 0, out).astype(np.uint32)


def model_f2i(x):
    """numpy model of f2i_ops: bits of a positive float below 2^31"""
    x = np.asarray(x, np.int64)
    e = ((x >> 23) & 255) - 127
    m = (x & 0x7FFFFF) | (1 << 23)
    v = np.where(e >= 23, m << np.maximum(e - 23, 0), m >> np.clip(23 - e, 0, 63))
    return np.where(e < 0, 0, v)


def model_fdiv1(x):
    """numpy model of fdiv1_ops: bits of a positive normal float"""
    x = np.asarray(x, np.int64)
    ex, m = (x >> 23) & 255, (x & 0x7FFFFF) | (1 << 23)
    q, r = (1 << 47) // m, (1 << 47) % m
    q = q + ((2 * r > m) | ((2 * r == m) & ((q & 1) == 1)))
    carry = q >> 24
    exact = (x & 0x7FFFFF) == 0
    e = np.where(exact, 254 - ex, 253 - ex + carry)
    return ((e << 23) | np.where(exact, 0, (q >> carry) & 0x7FFFFF)).astype(np.uint32)


def plan_model(lg, ebase, nlive):
    """numpy, the kernel's arithmetic: lg [256] f32 -> the plan, [PLAN_WORDS] int32"""
    lg = np.asarray(lg, np.float32)
    pi = np.zeros(PLAN_WORDS, np.int32)
    slot, ex, u = [-1] * NE, [0] * NE, 0
    for r in range(nlive):
        vals = np.array(
            [lg[(e >> 3) * 64 + r * 8 + (e & 7)] for e in range(NE)], np.float32
        )
        v = vals.view(np.int32).astype(np.int64)
        key = list(np.where(v < 0, v ^ 0x7FFFFFFF, v))
        top = []
        for _ in range(TOPK):
            bi = int(np.argmax(key))
            top.append(bi)
            key[bi] = -(2**31)
        l0 = vals[top[0]]
        es = []
        for t in top:
            d = Q.hw_add(l0, -vals[t]).view(np.uint32)
            y = model_fmul(np.array([d]), np.array([LOG2E], np.uint32))[0]
            z = 0 if y == 0 else int(y) + (16 << 23)
            if z > 0x49F00000:
                q = 30 << 16
            else:
                yh = Q.hw_add(np.array([z], np.uint32).view(np.float32), 0.5).view(
                    np.uint32
                )
                q = int(model_f2i(yh)[0])
            n, j, f = q >> 16, (q >> 8) & 255, q & 255
            a, b = EXP2_Q27[j], EXP2_Q27[j + 1]
            es.append((a + (((b - a) * f) >> 8)) >> n)
        inv = model_fdiv1(model_i2f(np.array([sum(es)], np.int64)))
        for i, t in enumerate(top):
            if slot[t] < 0:
                slot[t] = u
                ex[u] = t
                u += 1
            sc = model_fmul(model_i2f(np.array([es[i]], np.int64)), inv)[0]
            pi[SCORES + ROWS * slot[t] + r] = np.uint32(sc).view(np.int32)
    pi[0] = (u + 3) // 4 if u else 1
    pi[1] = u
    for s_ in range(NE):
        pi[IDS + s_] = ebase + ex[s_] if s_ < u else -1
    return pi


def vop(defn, text, reads, writes, sem):
    return Op(defn, text, reads, writes, sem)


def v2(name, d, x, y):
    defn = {"sub": "VSUB_32", "add": "VADD_32", "bor": "VBOR", "band": "VBAND"}[name]
    t = "v" + name if name in ("bor", "band") else f"v{name}.32"
    return Op(
        defn, f"{t} {d}, {x}, {y}", [(x, "s1"), (y, "s2")], [(d, "d")], ("v32", name, d)
    )


def vmax32(d, x, y):
    return Op(
        "VMAX_LT_32_vaddSign1",
        f"vmax_lt.32 {d}, r16, {x}, {y}, vaddsign1",
        [(x, "s1"), (y, "s2")],
        [(d, "d"), ("r16", "cmp")],
        ("v32", "max", d),
    )


def vmin32(d, x, y):
    return Op(
        "VMIN_GE_32_vaddSign1",
        f"vmin_ge.32 {d}, r16, {x}, {y}, vaddsign1",
        [(x, "s1"), (y, "s2")],
        [(d, "d"), ("r16", "cmp")],
        ("v32", "min", d),
    )


def vshift(d, x, y, r):
    """d = bytes r .. r + 63 of x : y"""
    return Op(
        "VSHIFT",
        f"vshift {d}, {x}, {y}, {r}",
        [(x, "s1"), (y, "s2"), (r, "shift")],
        [(d, "d")],
        ("vshift", d),
    )


def vextbcst32(d, x, i):
    """d = 16 copies of x's 32-bit lane i"""
    return Op(
        "VEXTBCST_32_vec_extract_broadcast_imm",
        f"vextbcst.32 {d}, {x}, #{i}",
        [(x, "s1")],
        [(d, "dst")],
        ("eb32", d, i),
    )


def vups64(cm, x, s):
    """cm = x's 16 int32 lanes as 64-bit lanes, shifted up by s (crUPSMode = 1)"""
    return Op(
        "VUPS_2x_mv_ups_x2c_upsSign1",
        f"vups.2x {cm}, {x}, {s}, upssign1",
        [(x, "src"), (s, "su")],
        [(cm, "dst")],
        ("ups64", cm),
    )


def vsrs64(x, cm, s):
    """x = cm's 16 64-bit lanes shifted down by s, saturated to int32 (crSRSMode = 1; crRnd 0 floors)"""
    return Op(
        "VSRS_2x_mv_x_srs_cm_srsSign1",
        f"vsrs.2x {x}, {cm}, {s}, srssign1",
        [(cm, "src"), (s, "su")],
        [(x, "dst")],
        ("srs64", x),
    )


def vbneg(d, x):
    return Op(
        "VBNEG_LTZ_s32",
        f"vbneg_ltz.s32 {d}, r16, {x}",
        [(x, "s2")],
        [(d, "d"), ("r16", "cmp")],
        ("bneg32", d),
    )


def vsel32(d, x, y, m):
    """d = mask bit ? y : x"""
    return Op(
        "VSEL_32",
        f"vsel.32 {d}, {x}, {y}, {m}",
        [(x, "s1"), (y, "s2"), (m, "sel")],
        [(d, "d")],
        ("sel32", d),
    )


def veqz32(m, x):
    return Op("VEQZ_32", f"veqz.32 {m}, {x}", [(x, "s2")], [(m, "cmp")], ("eqz32", m))


def vlt32(m, x, y):
    return Op(
        "VLT_32_vaddSign1",
        f"vlt.32 {m}, {x}, {y}, vaddsign1",
        [(x, "s1"), (y, "s2")],
        [(m, "cmp")],
        ("lt32", m),
    )


def vbcst32(x, r):
    return Op(
        "VBCST_32", f"vbcst.32 {x}, {r}", [(r, "src")], [(x, "dst")], ("bcst32", x)
    )


def vfadd(name, d, a, b, cfg):
    defn = "VSUB_f_vmac_cm2_add_reg" if name == "sub" else "VADD_f_vmac_cm2_add_reg"
    return Op(
        defn,
        f"v{name}.f {d}, {a}, {b}, {cfg}",
        [(a, "acc1"), (b, "acc2"), (cfg, "acc")],
        [(d, "dst")],
        ("fadd", name, d),
    )


def ld_bm_sp(bm, at):
    return Op(
        "VLDA_dmx_lda_bm_spill",
        f"vlda {bm}, [sp, #{at}]",
        [("sp", "sp")],
        [(bm, "dst")],
        ("ldxi", bm, "sp", at),
        "stk",
    )


def st_bm_sp(bm, at):
    return Op(
        "VST_dmx_sts_bm_spill",
        f"vst {bm}, [sp, #{at}]",
        [(bm, "src"), ("sp", "sp")],
        [],
        ("stxi", bm, "sp", at),
        "stk",
    )


def ld_w_m(w, p, m):
    return Op(
        "VLDA_dmw_lda_w_pstm_nrm",
        f"vlda {w}, [{p}], {m}",
        [(p, "ptr"), (m, "mod")],
        [(w, "dst"), (p, "ptr_out")],
        ("ldw32m", w, p),
    )


def st_w_i(w, p, imm):
    return Op(
        "VST_dmw_sts_w_idx_imm",
        f"vst {w}, [{p}, #{imm}]",
        [(w, "src"), (p, "ptr")],
        [],
        ("stw32i", w, p, imm),
    )


def lda_p(r, p, imm=4):
    return Op(
        "LDA_dms_lda_pstm_nrm_imm",
        f"lda {r}, [{p}], #{imm}",
        [(p, "ptr")],
        [(r, "dst"), (p, "ptr_out")],
        ("ldw", r, p),
    )


def lda_j(r, p, dj):
    return Op(
        "LDA_dms_lda_idx",
        f"lda {r}, [{p}, {dj}]",
        [(p, "ptr"), (dj, "dj")],
        [(r, "dst")],
        ("ldwj", r),
    )


def st_p(r, p, imm=4):
    return Op(
        "ST_dms_sts_pstm_nrm_imm",
        f"st {r}, [{p}], #{imm}",
        [(r, "src"), (p, "ptr")],
        [(p, "ptr_out")],
        ("stw4", r, p),
    )


def st_i(r, p, imm):
    return Op(
        "ST_dms_sts_idx_imm",
        f"st {r}, [{p}, #{imm}]",
        [(r, "src"), (p, "ptr")],
        [],
        ("stwi", r, p, imm),
    )


def st_j(r, p, dj):
    return Op(
        "ST_dms_sts_idx",
        f"st {r}, [{p}, {dj}]",
        [(r, "src"), (p, "ptr"), (dj, "dj")],
        [],
        ("stwj", r),
    )


def movs(d, r):
    return Op("MOVS", f"movs {d}, {r}", [(r, "src")], [(d, "dst")], ("movp", d))


def mov_p(d, r):
    return Op(
        "MOV_alu_mv_mv_mv_scl", f"mov {d}, {r}", [(r, "src")], [(d, "dst")], ("movp", d)
    )


def padd_m(p, m):
    return Op(
        "PADDA_pstm_nrm",
        f"padda [{p}], {m}",
        [(p, "ptr"), (m, "mod")],
        [(p, "ptr_out")],
        ("paddm", p),
    )


def ptr_ops(p, at, m="m0"):
    """p = sp + at"""
    return [movxm(m, at), mov_p(p, "sp"), padd_m(p, m)]


def sym(r, label):
    return Op(
        "MOVXM", f"movxm {r}, #{label}", [], [(r, "dst")], ("movi", r, SIM_SYM[label])
    )


# shuffles that bring the top half of a 32-lane x onto the bottom: 256, 128, 64 and 32 bits
HALVES = ((10, 11), (8, 9), (6, 7), (4, 5))


def plan_zero_ops():
    """the plan's words 0, the slot table -1"""
    return [
        movxm("r2", 0, True),
        movxm("r3", -1, True),
        vbcst32("x0", "r2"),
        vbcst32("x1", "r3"),
        mov_p("p2", "p1"),
        *[sm_gen.vst_x("x0", "p2") for _ in range(PLAN_WORDS // 16)],
        st_w_i("wl0", "p2", 0),
        Q.st_sp("x1", ARR["slot"]),
        Q.st_sp("x1", ARR["slot"] + 64),
    ]


def plan_a_setup():
    K = Pool(["r%d" % i for i in range(2, 16)])
    for v in (0, 31, 47, -3, 8, 7, 2, -(2**31)):
        K(v)
    modes = [K(m) for pair in HALVES for m in pair]
    ops = K.setup() + [vbcst32("x10", K(-(2**31)))]
    ops += [
        mov_p("p3", "p0"),
        mov_p("p4", "p0"),
        movxm("m1", 256),
        movxm("m2", -736),
        movxm("m3", 32),
    ]
    ops += (
        ptr_ops("p5", ARR["al"]) + ptr_ops("p6", ARR["bl"]) + ptr_ops("p7", ARR["top"])
    )
    return K, ops


def plan_a_row(K):
    """one row: keys, its top 4 (index to top, logits to al / bl). p3 walks lg for the row's 32 logits, p4 = its row."""
    ops = [
        ld_w_m("wl0", "p3", "m1"),
        ld_w_m("wh0", "p3", "m1"),
        ld_w_m("wl1", "p3", "m1"),
        ld_w_m("wh1", "p3", "m2"),
    ]
    # order-preserving int keys: v, or ~v | INT_MIN for negative v
    for x, k in (("x0", "x2"), ("x1", "x3")):
        ops += [vbneg(k, x), v2("bor", k, k, "x10"), vsel32(k, x, k, "r16")]
    for i in range(TOPK):
        ops += [vmax32("x4", "x2", "x3")]
        for lo, hi in HALVES:
            ops += [
                vshuffle("x5", "x4", "x4", K(lo)),
                vshuffle("x6", "x4", "x4", K(hi)),
                vmax32("x4", "x5", "x6"),
            ]
        ops += [v2("sub", "x5", "x2", "x4"), v2("sub", "x6", "x3", "x4")]
        ops += [veqz32("r18", "x5"), veqz32("r19", "x6")]
        ops += [
            a2("sub", "r20", K(0), "r18"),
            a2("and", "r20", "r20", "r18"),
            a2("sub", "r21", K(0), "r19"),
            a2("and", "r21", "r21", "r19"),
            a1("eqz", SEL, "r18"),
            sel("r22", "r21", K(0)),
            a1("clz", "r23", "r20"),
            a2("sub", "r23", K(31), "r23"),
            a1("clz", "r28", "r21"),
            a2("sub", "r28", K(47), "r28"),
            sel("r29", "r28", "r23"),
            vsel32("x2", "x2", "x10", "r20"),
            vsel32("x3", "x3", "x10", "r22"),
            st_p("r29", "p7"),
            # its logit at row + (e >> 3) * 256 + (e & 7) * 4
            a2("lshl", "r30", "r29", K(-3)),
            a2("lshl", "r30", "r30", K(8)),
            a2("and", "r31", "r29", K(7)),
            a2("lshl", "r31", "r31", K(2)),
            a2("add", "r30", "r30", "r31"),
            movs("dj%d" % i, "r30"),
            lda_j("r25" if i else "r26", "p4", "dj%d" % i),
            st_p("r26", "p5"),
            st_p("r25" if i else "r26", "p6"),
        ]
    ops += [padd_m("p4", "m3")]
    return ops


def plan_b_ops(sub, arr=None, n=32):
    """d = al - bl (sub), or yh = y + 0.5, through the accumulators' fp32 adder; n words (32 or 64)"""
    arr = arr or ARR
    a, b, out = ("al", "bl", "d") if sub else ("y", None, "yh")
    q = n // 16
    ops = [movxm("r2", 60, True)]
    ops += [ld_bm_sp(bm, arr[a] + 64 * i) for i, bm in enumerate(Q.bm4("dm1")[:q])]
    if sub:
        ops += [ld_bm_sp(bm, arr[b] + 64 * i) for i, bm in enumerate(Q.bm4("dm2")[:q])]
    else:
        ops += [movxm("r3", 0x3F000000), vbcst32("x0", "r3")]
        ops += [sm_gen.vmov_bm(bm, "x0") for bm in Q.bm4("dm2")[:q]]
    ops += [vfadd("sub" if sub else "add", "dm3", "dm1", "dm2", "r2")]
    ops += [st_bm_sp(bm, arr[out] + 64 * i) for i, bm in enumerate(Q.bm4("dm3")[:q])]
    return ops


def plan_c(K=None, arr=None):
    """y = d log2(e), then y 65536 (+0 stays +0): (setup, one pick)"""
    arr = arr or ARR
    K = Pool(["r%d" % i for i in range(2, 16)] + ["r17", "r18", "r19"])
    body = [lda_p("r20", "p2")]
    body += split_ops(K, "r20", "r21", "r22", "r23")
    mb = LOG2E & 0x7FFFFF | 0x800000
    body += fmul_ops(
        K,
        "r24",
        "r21",
        "r22",
        "r23",
        K(127),
        K(mb >> 12),
        K(mb & 4095),
        ["r25", "r26", "r28", "r29", "r30"],
    )
    body += [
        a2("add", "r25", "r24", K(16 << 23)),
        a1("eqz", SEL, "r24"),
        sel("r25", K(0), "r25"),
        st_p("r25", "p3"),
    ]
    setup = ptr_ops("p2", arr["d"]) + ptr_ops("p3", arr["y"])
    return K.setup() + setup, body


def plan_e(arr=None):
    """q = 30 << 16 past d > 30, else (int)(y 65536 + 0.5); e = 2^(-q / 65536) in Q27 by the table"""
    arr = arr or ARR
    K = Pool(["r%d" % i for i in range(2, 16)] + ["r17", "r18", "r19"])
    body = [lda_p("r20", "p2"), lda_p("r21", "p3")]
    body += f2i_ops(K, "r22", "r20", ["r23", "r24"])
    body += [
        a2("lt", SEL, K(0x49F00000), "r21"),
        sel("r22", K(30 << 16), "r22"),
        a2("lshl", "r23", "r22", K(-16)),
        a2("lshl", "r24", "r22", K(-8)),
        a2("and", "r24", "r24", K(255)),
        a2("and", "r25", "r22", K(255)),
        a2("lshl", "r24", "r24", K(2)),
        movs("dj0", "r24"),
        lda_j("r26", "p5", "dj0"),
        lda_j("r28", "p6", "dj0"),
        a2("sub", "r28", "r28", "r26"),
        a2("mul", "r28", "r28", "r25"),
        a2("ashl", "r28", "r28", K(-8)),
        a2("add", "r28", "r26", "r28"),
        a2("sub", "r23", K(0), "r23"),
        a2("ashl", "r28", "r28", "r23"),
        st_p("r28", "p4"),
    ]
    setup = ptr_ops("p2", arr["yh"]) + ptr_ops("p3", arr["y"]) + ptr_ops("p4", arr["e"])
    setup += [
        sym("p5", ".Lpl_exp2"),
        sym("p6", ".Lpl_exp2"),
        movxm("m3", 4),
        padd_m("p6", "m3"),
    ]
    return K.setup() + setup, body


def plan_f1(arr=None, topk=TOPK):
    """per row: 1 / (float) of the picks' sum, split for the products, once for each pick"""
    arr = arr or ARR
    K = Pool(["r%d" % i for i in range(2, 16)] + ["r17", "r18", "r19"])
    es = ["r20", "r21", "r22", "r23", "r24", "r25", "r26", "r28"][:topk]
    body = [lda_p(r, "p2") for r in es]
    while len(es) > 1:  # pairwise, as a tree
        body += [a2("add", x, x, y) for x, y in zip(es[::2], es[1::2])]
        es = es[::2]
    body += i2f_ops(K, "r21", "r20", ["r22", "r23", "r24", "r25"])
    body += fdiv1_ops(K, "r22", "r21", ["r23", "r24", "r25", "r26"])
    body += split_ops(K, "r22", "r23", "r24", "r25")
    for _ in range(topk):
        body += [st_p("r23", "p3"), st_p("r24", "p3"), st_p("r25", "p3")]
    setup = ptr_ops("p2", arr["e"]) + ptr_ops("p3", arr["inv2"], "m1")
    return K.setup() + setup, body


def plan_f2(arr=None):
    """per pick: the score, (float) e times the row's reciprocal"""
    arr = arr or ARR
    K = Pool(["r%d" % i for i in range(2, 16)] + ["r17", "r18", "r19"])
    body = [
        lda_p("r20", "p2"),
        lda_p("r28", "p3"),
        lda_p("r29", "p3"),
        lda_p("r30", "p3"),
    ]
    body += i2f_ops(K, "r21", "r20", ["r22", "r23", "r24", "r25"])
    body += split_ops(K, "r21", "r22", "r23", "r24")
    body += fmul_ops(
        K,
        "r25",
        "r22",
        "r23",
        "r24",
        "r28",
        "r29",
        "r30",
        ["r26", "r31", "r20", "r21", "r16"],
    )
    body += [st_p("r25", "p4")]
    setup = (
        ptr_ops("p2", arr["e"])
        + ptr_ops("p3", arr["inv2"], "m1")
        + ptr_ops("p4", arr["s"], "m2")
    )
    return K.setup() + setup, body


def plan_g(arr=None, topk=TOPK, scores=SCORES):
    """rows < nlive: each pick's slot (a new one, in order, for an expert not yet in the union), its score into
    the plan; u (r26) counts the union. (setup, one row)"""
    arr = arr or ARR
    K = Pool(["r%d" % i for i in range(2, 16)])
    body = []
    for i in range(topk):
        dj_s, dj_e, dj_p = "dj%d" % i, "dj%d" % (4 + i % 2), "dj%d" % (6 + i % 2)
        body += [
            lda_p("r20", "p2"),
            a2("lshl", "r21", "r20", K(2)),
            movs(dj_s, "r21"),
            lda_j("r22", "p4", dj_s),
            a2("lt", SEL, "r22", K(0)),
            sel("r22", "r26", "r22"),
            a2("add", "r26", "r26", SEL),
            st_j("r22", "p4", dj_s),
            a2("lshl", "r23", "r22", K(2)),
            movs(dj_e, "r23"),
            st_j("r20", "p5", dj_e),
            lda_p("r24", "p3"),
            a2("lshl", "r25", "r22", K(5)),
            a2("add", "r25", "r25", "r28"),
            movs(dj_p, "r25"),
            st_j("r24", "p1", dj_p),
        ]
    body += [addi("r28", "r28", 4)]
    setup = ptr_ops("p2", arr["top"]) + ptr_ops("p3", arr["s"], "m1")
    setup += ptr_ops("p4", arr["slot"], "m2") + ptr_ops("p5", arr["ex"], "m3")
    setup += [movxm("r26", 0, True), movxm("r28", 4 * scores, True)]
    return K.setup() + setup, body


def plan_h_ops():
    """the plan's header and its slots' expert ids; r0 = ebase, r26 = u"""
    return [
        movxm("r2", 1, True),
        movxm("r3", -2, True),
        movxm("r4", -1, True),
        addi("r20", "r26", 3),
        a2("lshl", "r20", "r20", "r3"),
        a1("eqz", SEL, "r26"),
        sel("r20", "r2", "r20"),
        st_i("r20", "p1", 0),
        st_i("r26", "p1", 4),
        Q.ld_sp("x0", ARR["ex"]),
        Q.ld_sp("x1", ARR["ex"] + 64),
        vbcst32("x2", "r0"),
        v2("add", "x0", "x0", "x2"),
        v2("add", "x1", "x1", "x2"),
        vbcst32("x3", "r26"),
        sym("p2", ".Lpl_idx"),
        sm_gen.vlda_x("x4", "p2"),
        sm_gen.vlda_x("x5", "p2"),
        vlt32("r18", "x4", "x3"),
        vlt32("r19", "x5", "x3"),
        vbcst32("x6", "r4"),
        vsel32("x0", "x6", "x0", "r18"),
        vsel32("x1", "x6", "x1", "r19"),
        st_w_i("wl0", "p1", 4 * IDS),
        st_w_i("wh0", "p1", 4 * IDS + 32),
        st_w_i("wl1", "p1", 4 * IDS + 64),
        st_w_i("wh1", "p1", 4 * IDS + 96),
    ]


def live_loop(tag, per_row):
    """ls / le / lc for a loop over the live rows (per_row trips a row); r1 = nlive"""
    lc = [
        Op(
            "ADD_NC_mv_add_ri",
            "add.nc lc, r1, #0",
            [("r1", "s0")],
            [("lc", "dst")],
            ("movp", "lc"),
        )
    ]
    if per_row > 1:
        lc = [
            movxm("r31", 2, True),
            a2("lshl", "r31", "r1", "r31"),
            Op(
                "ADD_NC_mv_add_ri",
                "add.nc lc, r31, #0",
                [("r31", "s0")],
                [("lc", "dst")],
                ("movp", "lc"),
            ),
        ]
    return [
        movxm_lbl("ls", ".L%s_ls_%s" % (KEY, tag)),
        movxm_lbl("le", ".L%s_le_%s" % (KEY, tag)),
    ] + lc


# the row phases: tag, picks a trip (1: a row a trip, 4: a pick a trip)
PHASES = (("pa", 1), ("pc", 4), ("pe", 4), ("pf", 1), ("pg", 4), ("ph", 1))


def plan_items(entry=()):
    """function() items for pl_plan(lg, plan, ebase, nlive): the phases over the live rows, skipped when nlive is 0.
    entry: ops first"""
    ka, a_setup = plan_a_setup()
    c_setup, c = plan_c()
    e_setup, e = plan_e()
    f1_setup, f1 = plan_f1()
    f2_setup, f2 = plan_f2()
    g_setup, g = plan_g()
    per = dict(PHASES)
    items = [
        *schedule(list(entry) + plan_zero_ops() + [movxm("r26", 0, True)]),
        "jz r1, #.L%s_h" % KEY,
    ]
    items += ["nop"] * 5
    items += [
        *schedule(a_setup + live_loop("pa", per["pa"])),
        Loop(schedule(plan_a_row(ka)), "pa"),
    ]
    items += [
        *schedule(plan_b_ops(True) + c_setup + live_loop("pc", per["pc"])),
        Loop(schedule(c), "pc"),
    ]
    items += [
        *schedule(plan_b_ops(False) + e_setup + live_loop("pe", per["pe"])),
        Loop(schedule(e), "pe"),
    ]
    items += [
        *schedule(f1_setup + live_loop("pf", per["pf"])),
        Loop(schedule(f1), "pf"),
    ]
    items += [
        *schedule(f2_setup + live_loop("pg", per["pg"])),
        Loop(schedule(f2), "pg"),
    ]
    items += [*schedule(g_setup + live_loop("ph", per["ph"])), Loop(schedule(g), "ph")]
    items += [".p2align 4", ".L%s_h:" % KEY, *schedule(plan_h_ops())]
    return items


def plan_bundles(nlive):
    """the bundles a call runs, for the simulator"""
    trips = {tag: per * nlive for tag, per in PHASES}
    out, skip = [], False
    items = plan_items()
    for it in items:
        if isinstance(it, str):
            if it.startswith("jz r1"):
                skip = nlive == 0
            if it.startswith(".Lpl_h"):
                skip = False
            continue
        if skip:
            continue
        out += it.body * trips[it.tag] if isinstance(it, Q.Loop) else [it]
    return out


def sim_plan(seed=0, nlive=8, ebase=64, lg=None):
    rng = np.random.default_rng(seed)
    if lg is None:
        lg = (rng.standard_normal(256) * 2).astype(np.float32)
    mem = np.zeros(65536, np.uint8)
    L, PL, SP = 0x1000, 0x2000, 0x8000
    mem[L : L + 1024] = lg.view(np.uint8)
    mem[SIM_SYM[".Lpl_exp2"] :][: 4 * 257] = np.array(EXP2_Q27, np.uint32).view(
        np.uint8
    )
    mem[SIM_SYM[".Lpl_idx"] :][:128] = np.arange(32, dtype=np.uint32).view(np.uint8)
    s = PlanSim(mem, dict(p0=L, p1=PL, r0=ebase, r1=nlive, sp=SP))
    s.run2(plan_bundles(nlive))
    got = mem[PL : PL + 4 * PLAN_WORDS].view(np.int32)
    return np.flatnonzero(got != plan_model(lg, ebase, nlive)), got


# ---------------------------------------------------------------- simulation


class PlanSim(Q.Q41Sim):
    EARLY = Q.Q41Sim.EARLY + ("pushconv",)

    def compute(self, op, v):
        k = op.sem[0]
        d = lambda n: op.it["ops"][n]  # noqa: E731
        f32 = lambda b: np.frombuffer(
            np.ascontiguousarray(b).tobytes(), np.float32
        )  # noqa: E731
        from air.generators.fa.shuffle import shuffle_bytes

        if k == "ebs64":
            i = int(v["idx"])
            b = np.tile(np.asarray(v["s1"][8 * i : 8 * i + 8], np.uint8), 8)
            return [(op.sem[1], shuffle_bytes(b, b, int(v["mod"])), d("dst"))]
        if k == "eb128":
            i = op.sem[3]
            return [
                (
                    op.sem[1],
                    np.tile(np.asarray(v["s1"][16 * i : 16 * i + 16], np.uint8), 4),
                    d("dst"),
                )
            ]
        if k == "macxx":
            acc = np.array(v["acc1"], np.uint8)
            r = f32(acc[:128]) + bytes_bf16(v["s1"][:64]) * bytes_bf16(v["s2"][:64])
            acc[:128] = np.asarray(r, np.float32).view(np.uint8)
            return [(op.sem[1], acc, d("dst"))]
        if k == "pushconv":
            e, m = bfp16_blocks(f32(v["src"]))
            for i in range(8):
                self.fifo += bytes(
                    np.concatenate([e[i : i + 1], m[8 * i : 8 * i + 8].view(np.uint8)])
                )
            return [("sf", 0, d("fifo_reg_out"))]
        if k == "alu":
            a, b = int(v["s0"]) & 0xFFFFFFFF, int(v["s1"]) & 0xFFFFFFFF
            sa, sb = a - (a >> 31 << 32), b - (b >> 31 << 32)
            name = op.sem[1]
            if name in ("lshl", "ashl"):
                sh = sb
                if sh >= 0:
                    r = (a << sh) if sh < 32 else 0
                elif name == "lshl":
                    r = (a >> -sh) if -sh < 32 else 0
                else:
                    r = sa >> min(-sh, 31)
            else:
                r = {
                    "add": lambda: a + b,
                    "sub": lambda: a - b,
                    "and": lambda: a & b,
                    "or": lambda: a | b,
                    "xor": lambda: a ^ b,
                    "mul": lambda: a * b,
                    "lt": lambda: int(sa < sb),
                    "ltu": lambda: int(a < b),
                    "ge": lambda: int(sa >= sb),
                    "geu": lambda: int(a >= b),
                    "eq": lambda: int(a == b),
                    "ne": lambda: int(a != b),
                }[name]()
            return [(op.sem[2], r & 0xFFFFFFFF, d("d0"))]
        if k == "alu1":
            a = int(v["s0"]) & 0xFFFFFFFF
            r = {"eqz": int(a == 0), "nez": int(a != 0), "clz": 32 - a.bit_length()}[
                op.sem[1]
            ]
            return [(op.sem[2], r, d("d0"))]
        if k == "sel":
            return [
                (op.sem[1], int(v["s0"]) if int(v["s2"]) else int(v["s1"]), d("d0"))
            ]
        if k == "alu":
            a, b = int(v["s0"]) & 0xFFFFFFFF, int(v["s1"]) & 0xFFFFFFFF
            sa, sb = a - (a >> 31 << 32), b - (b >> 31 << 32)
            name = op.sem[1]
            if name in ("lshl", "ashl"):
                if sb >= 0:
                    r = a << sb if sb < 32 else 0
                elif name == "lshl":
                    r = a >> -sb if -sb < 32 else 0
                else:
                    r = sa >> min(-sb, 31)
            else:
                r = {
                    "add": a + b,
                    "sub": a - b,
                    "and": a & b,
                    "or": a | b,
                    "xor": a ^ b,
                    "mul": a * b,
                    "lt": int(sa < sb),
                    "ltu": int(a < b),
                    "ge": int(sa >= sb),
                    "geu": int(a >= b),
                    "eq": int(a == b),
                    "ne": int(a != b),
                }[name]
            return [(op.sem[2], r & 0xFFFFFFFF, d("d0"))]
        if k == "alu1":
            a = int(v["s0"]) & 0xFFFFFFFF
            r = {"eqz": int(a == 0), "nez": int(a != 0), "clz": 32 - a.bit_length()}[
                op.sem[1]
            ]
            return [(op.sem[2], r, d("d0"))]
        if k == "addi":
            return [(op.sem[1], (int(v["s0"]) + op.sem[2]) & 0xFFFFFFFF, d("d0"))]
        if k == "sel":
            return [
                (op.sem[1], int(v["s0"]) if int(v["s2"]) else int(v["s1"]), d("d0"))
            ]
        i32 = (
            lambda b: np.asarray(b[:64], np.uint8).view(np.int32).astype(np.int64)
        )  # noqa: E731
        o32 = (
            lambda a: (np.asarray(a, np.int64) & 0xFFFFFFFF)
            .astype(np.uint32)
            .view(np.uint8)
        )  # noqa: E731
        mask16 = lambda b: int(sum(1 << i for i in range(16) if b[i]))  # noqa: E731
        if k == "v32":
            a, b = i32(v["s1"]), i32(v["s2"])
            r = {
                "sub": a - b,
                "add": a + b,
                "bor": a | b,
                "band": a & b,
                "max": np.maximum(a, b),
                "min": np.minimum(a, b),
            }[op.sem[1]]
            return [(op.sem[2], o32(r), d("d"))]
        if k == "ups64":
            a = i32(v["src"]).astype(np.int64) << int(v["su"])
            return [(op.sem[1], a.view(np.uint8), d("dst"))]
        if k == "srs64":
            a = np.asarray(v["src"][:128], np.uint8).view(np.int64) >> int(v["su"])
            return [(op.sem[1], o32(np.clip(a, -(2**31), 2**31 - 1)), d("dst"))]
        if k == "vshift":
            cat = np.concatenate(
                [np.asarray(v["s1"][:64], np.uint8), np.asarray(v["s2"][:64], np.uint8)]
            )
            sh = int(v["shift"]) & 127
            return [(op.sem[1], np.concatenate([cat, cat])[sh : sh + 64], d("d"))]
        if k == "eb32":
            lane = i32(v["s1"])[op.sem[2]]
            return [(op.sem[1], o32(np.full(16, lane)), d("dst"))]
        if k == "bneg32":
            a = i32(v["s2"])
            return [(op.sem[1], o32(~a), d("d")), ("r16", mask16(a < 0), d("cmp"))]
        if k == "sel32":
            m = np.array([(int(v["sel"]) >> i) & 1 for i in range(16)], bool)
            return [(op.sem[1], o32(np.where(m, i32(v["s2"]), i32(v["s1"]))), d("d"))]
        if k == "eqz32":
            return [(op.sem[1], mask16(i32(v["s2"]) == 0), d("cmp"))]
        if k == "lt32":
            return [(op.sem[1], mask16(i32(v["s1"]) < i32(v["s2"])), d("cmp"))]
        if k == "bcst32":
            return [(op.sem[1], o32(np.full(16, int(v["src"]) & 0xFFFFFFFF)), d("dst"))]
        if k == "fadd":
            a, b = f32(v["acc1"]), f32(v["acc2"])
            r = Q.hw_add(a, -b if op.sem[1] == "sub" else b)
            return [(op.sem[2], r.view(np.uint8), d("dst"))]
        if k == "ldw32m":
            p = int(v["ptr"])
            return [
                (op.sem[1], self.mem[p : p + 32].copy(), d("dst")),
                (op.sem[2], p + int(v["mod"]), d("ptr_out")),
            ]
        if k == "divs":
            a, r, b = int(v["sd"]), int(v["s0"]), int(v["s1"])
            r = (r << 1) | (a >> 31)
            a = (a << 1) & 0xFFFFFFFF
            if r >= b:
                r, a = r - b, a | 1
            return [(op.sem[1], r & 0xFFFFFFFF, d("d0")), ("r31", a, d("sd_out"))]
        if k == "ldw32i":
            p = int(v["ptr"]) + op.sem[3]
            return [(op.sem[1], self.mem[p : p + 32].copy(), d("dst"))]
        if k == "stw32i":
            p = int(v["ptr"]) + op.sem[3]
            self.mem[p : p + 32] = np.asarray(v["src"][:32], np.uint8)
            return []
        if k == "ldw":
            p = int(v["ptr"])
            w = int(self.mem[p : p + 4].view(np.uint32)[0])
            return [(op.sem[1], w, d("dst")), (op.sem[2], p + 4, d("ptr_out"))]
        if k == "ldwj":
            p = int(v["ptr"]) + int(v["dj"])
            return [(op.sem[1], int(self.mem[p : p + 4].view(np.uint32)[0]), d("dst"))]
        if k in ("stwi", "stwj"):
            p = int(v["ptr"]) + (op.sem[3] if k == "stwi" else int(v["dj"]))
            self.mem[p : p + 4] = np.array(
                [int(v["src"]) & 0xFFFFFFFF], np.uint32
            ).view(np.uint8)
            return []
        if k in ("sub", "mul"):
            a, b = int(v["s0"]), int(v["s1"])
            return [(op.sem[1], (a - b if k == "sub" else a * b) & 0xFFFFFFFF, d("d0"))]
        if k == "movp":
            return [(op.sem[1], int(v[op.reads[0][1]]), d(op.writes[0][1]))]
        if k == "paddm":
            return [(op.sem[1], int(v["ptr"]) + int(v["mod"]), d("ptr_out"))]
        if k == "stw4":
            p = int(v["ptr"])
            self.mem[p : p + 4] = np.array(
                [int(v["src"]) & 0xFFFFFFFF], np.uint32
            ).view(np.uint8)
            return [(op.sem[2], p + 4, d("ptr_out"))]
        return super().compute(op, v)


def sim_init(seed=0):
    rng = np.random.default_rng(seed)
    bias = bf16_bytes(rng.standard_normal(32).astype(np.float32)).view(np.uint16)
    mem = np.zeros(65536, np.uint8)
    B, L = 0x1000, 0x2000
    mem[B : B + 64] = bias.view(np.uint8)
    PlanSim(mem, dict(p0=B, p1=L, p2=L + 512)).run2(schedule(init_ops()))
    got = mem[L : L + 1024].view(np.float32)
    return np.flatnonzero(got.view(np.uint32) != init_model(bias).view(np.uint32))


def sim_blk(seed=0):
    rng = np.random.default_rng(seed)
    step = bf16_bytes((rng.standard_normal(2560) * 0.5).astype(np.float32)).view(
        np.uint16
    )
    lg = rng.standard_normal(256).astype(np.float32)
    mem = np.zeros(65536, np.uint8)
    S, L = 0x1000, 0x3000
    mem[S : S + 5120] = step.view(np.uint8)
    mem[L : L + 1024] = lg.view(np.uint8)
    regs = run_entry(ARGS["rt_b8_blk"][1], dict(p0=S, p1=L))
    PlanSim(mem, regs).run2(blk_bundles())
    got = mem[L : L + 1024].view(np.float32)
    return np.flatnonzero(got.view(np.uint32) != blk_model(step, lg).view(np.uint32))


def sim_tiles(seed=0):
    rng = np.random.default_rng(seed)
    x = bf16_bytes(rng.standard_normal(512).astype(np.float32)).view(np.uint16)
    mem = np.zeros(65536, np.uint8)
    X, T = 0x1000, 0x2000
    mem[X : X + 1024] = x.view(np.uint8)
    PlanSim(mem, dict(p0=X, p1=T - 3 * 8 * BLK, r0=3)).run2(schedule(tiles_ops()))
    return np.flatnonzero(mem[T : T + 576] != tiles_model(x))


def sim_pad(frm=3, to=7):
    items = pad_items()
    bundles = []
    for it in items[7:]:
        if isinstance(it, Q.Loop):
            bundles += it.body * ((to - frm) * 9)
        elif not isinstance(it, str):
            bundles.append(it)
    mem = np.full(65536, 0xAB, np.uint8)
    PlanSim(mem, dict(p0=0x1000, r0=frm, r1=to)).run2(bundles)
    want = np.full(65536, 0xAB, np.uint8)
    want[0x1000 + BLK * frm : 0x1000 + BLK * to] = 0
    return np.flatnonzero(mem != want)


def run_entry(lines, regs):
    """an entry's mov / movxm / padda lines on a register dict"""
    import re

    for line in lines:
        op, *a = re.split(r"[ ,]+", line.replace("[", "").replace("]", ""))
        if op == "mov" and a[1] in regs:
            regs[a[0]] = regs[a[1]]
        elif op in ("movxm", "mova") and a[1].startswith("#"):
            regs[a[0]] = int(a[1].lstrip("#"))
        elif op == "padda":
            regs[a[0]] += int(a[1].lstrip("#")) if a[1][0] == "#" else regs[a[1]]
    return regs


# ---------------------------------------------------------------- functions

ARGS = {
    # rt_b8_init(bias, lg)
    "rt_b8_init": (2, ["mov p2, p1", "movxm m0, #512", "padda [p2], m0"], 0),
    # rt_b8_blk(step, lg)
    "rt_b8_blk": (
        2,
        [
            "mov p3, p0",
            "mov p5, p0",
            "mov p4, p0",
            "movxm m0, #%d" % STEP_X,
            "padda [p4], m0",
            "mov p6, p4",
            "padda [p6], #256",
            "mov p2, p1",
            "movxm m0, #512",
            "padda [p2], m0",
        ],
        0,
    ),
    # pl_tiles(x, xt, j)
    "pl_tiles": (2, [], 0),
    # pl_pad(xt, from, to)
    "pl_pad": (1, [], 0),
    # pl_plan(lg, plan, ebase, nlive)
    "pl_plan": (2, [], FRAME),
}

RODATA = (
    '\t.section .rodata.plan_b8,"a",@progbits\n\t.p2align 6\n'
    + ".Lpl_exp2:\n"
    + "".join("\t.long %d\n" % v for v in EXP2_Q27)
    + "\t.p2align 6\n.Lpl_idx:\n"
    + "".join("\t.long %d\n" % i for i in range(32))
)


def kernel_object(directory, name="plan_b8"):
    """Writes directory/<name>.o (needs Peano) and returns its path."""
    items = {
        "rt_b8_init": lambda: schedule(init_ops()),
        "rt_b8_blk": blk_items,
        "pl_tiles": lambda: schedule(tiles_ops()),
        "pl_pad": pad_items,
        "pl_plan": plan_items,
    }

    def emit(grow, probe):
        text = "".join(
            Q.function(
                f, it(), args=ARGS, key=KEY, grow=grow.get(f, set()), probe=probe
            )
            for f, it in items.items()
        )
        return text + RODATA

    return Q.assemble(directory, name, emit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--object", default=None, help="write DIR/plan_b8.o")
    a = ap.parse_args()
    loops = [it for it in blk_items() if isinstance(it, Q.Loop)]
    print(
        f"rt_b8_init: {len(schedule(init_ops()))} cycles; rt_b8_blk: 2 x {[len(l.body) for l in loops]} x 8;"
        f" pl_tiles: {len(schedule(tiles_ops()))}"
    )
    if a.sim:
        for name, bad in (
            ("init", sim_init()),
            ("blk", sim_blk()),
            ("tiles", sim_tiles()),
            ("pad", sim_pad()),
            ("plan", sim_plan()[0]),
            ("plan nlive 5", sim_plan(1, 5)[0]),
            ("plan nlive 0", sim_plan(2, 0)[0]),
        ):
            print(
                "sim",
                name,
                "OK" if not len(bad) else f"{len(bad)} differ, first {bad[:8]}",
            )
            if len(bad):
                sys.exit(1)
    if a.object:
        print(kernel_object(a.object))


if __name__ == "__main__":
    main()
