//===- air_herd_rtp_scratchpad.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s --split-input-file -air-to-aie="output-elf=true" | FileCheck %s --check-prefix=ELF
// RUN: air-opt %s --split-input-file -air-to-aie | FileCheck %s --check-prefix=RTP

// A herd's runtime scalar reaches the core through the RTP buffer, which
// AIRRtToNpu writes with a control-plane write32. A static TXN binary (the
// full-ELF output) cannot encode a write32 whose value is not known at compile
// time, so on that target the operand goes through an mlir-aie scratchpad
// parameter instead: declared at module scope, read by the core, written by
// the host per dispatch.
//
// This is gated because the two have different host contracts. An unwritten
// scratchpad parameter reads as zero rather than failing, so turning it on
// everywhere would leave existing designs running with a silently wrong value.

// -----

// The operand is the function's own argument: unknowable at compile time, so
// under output-elf it becomes a parameter and the core reads it directly. The
// core also opts out of the lowering's own sync preamble -- AIR's herd lock
// already orders the cores against the parameter write, and a second protocol
// would only give the two a way to disagree.

// ELF: aiex.scratchpad_parameter @__air_param_argrtp_0 : i32
// ELF-LABEL: aie.device
// ELF: aie.core
// ELF: aiex.read_scratchpad_parameter @__air_param_argrtp_0 : i32
// ELF-NOT: memref.load %{{.*}}[%c0] : memref<1xi32>
// ELF: emit_parameter_sync_preamble = false

// RTP-NOT: aiex.scratchpad_parameter
// RTP-LABEL: aie.device
// RTP: %[[BUF:.*]] = aie.buffer(%{{.*}}) {{{.*}}sym_name = "__air_herd_rtp_
// RTP: aie.core
// RTP: memref.load %[[BUF]][%c0] : memref<1xi32>
func.func @runtime_scalar(%L: i32) {
  %c1 = arith.constant 1 : index
  air.herd @rtherd tile(%tx, %ty) in (%sx = %c1, %sy = %c1) args(%a = %L) : i32 {
    %buf = memref.alloc() : memref<1xi32, 2>
    %zero = arith.constant 0 : index
    %0 = memref.load %buf[%zero] : memref<1xi32, 2>
    %1 = arith.addi %0, %a : i32
    memref.store %1, %buf[%zero] : memref<1xi32, 2>
    air.herd_terminator
  }
  return
}

// -----

// A constant operand keeps the RTP path even under output-elf. "Not an
// arith.constant" would be too weak a test to rely on -- this pass runs long
// before the canonicalization that folds an index_cast of a constant -- so the
// classifier requires the operand to trace to a block argument. Getting this
// wrong moves a value to the scratchpad with nobody to write it.

// ELF-NOT: aiex.scratchpad_parameter
// ELF-LABEL: aie.device
// ELF: %[[BUF:.*]] = aie.buffer(%{{.*}}) {{{.*}}sym_name = "__air_herd_rtp_
// ELF: aie.core
// ELF: memref.load %[[BUF]][%c0] : memref<1xi32>
func.func @constant_scalar() {
  %c1 = arith.constant 1 : index
  %c42 = arith.constant 42 : i32
  air.herd @cherd tile(%tx, %ty) in (%sx = %c1, %sy = %c1) args(%a = %c42) : i32 {
    %buf = memref.alloc() : memref<1xi32, 2>
    %zero = arith.constant 0 : index
    %0 = memref.load %buf[%zero] : memref<1xi32, 2>
    %1 = arith.addi %0, %a : i32
    memref.store %1, %buf[%zero] : memref<1xi32, 2>
    air.herd_terminator
  }
  return
}

// -----

// An induction variable is a block argument too, but it varies WITHIN a
// dispatch while the scratchpad holds one value per dispatch. Routing it there
// would freeze it at whatever the host last wrote. It stays on the RTP path,
// which is rewritten per iteration.

// ELF-NOT: aiex.scratchpad_parameter
// ELF-LABEL: aie.device
// ELF: %[[BUF:.*]] = aie.buffer(%{{.*}}) {{{.*}}sym_name = "__air_herd_rtp_
// ELF: aie.core
// ELF: memref.load %[[BUF]][%c0] : memref<1xi32>
func.func @loop_varying_scalar() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %iv = %c0 to %c4 step %c1 {
    %ivi = arith.index_cast %iv : index to i32
    air.herd @lherd tile(%tx, %ty) in (%sx = %c1, %sy = %c1) args(%a = %ivi) : i32 {
      %buf = memref.alloc() : memref<1xi32, 2>
      %zero = arith.constant 0 : index
      %0 = memref.load %buf[%zero] : memref<1xi32, 2>
      %1 = arith.addi %0, %a : i32
      memref.store %1, %buf[%zero] : memref<1xi32, 2>
      air.herd_terminator
    }
  }
  return
}

// -----

// Mixed operands: the runtime one moves to the scratchpad, the constant one
// stays. The slot numbering is deliberately NOT compacted -- a runtime operand
// still consumes its RTP word, it just goes unread -- so that this pass and
// AIRRtToNpu cannot drift on which slot is which. Here that shows as the
// constant keeping slot 1 in a 2-element buffer.

// ELF: aiex.scratchpad_parameter @__air_param_argrtp_0 : i32
// ELF-LABEL: aie.device
// ELF: %[[BUF:.*]] = aie.buffer(%{{.*}}) {{{.*}}sym_name = "__air_herd_rtp_{{.*}}} : memref<2xi32>
// ELF: aie.core
// ELF-DAG: aiex.read_scratchpad_parameter @__air_param_argrtp_0 : i32
// ELF-DAG: memref.load %[[BUF]][%c1] : memref<2xi32>
func.func @mixed_scalars(%L: i32) {
  %c1 = arith.constant 1 : index
  %c42 = arith.constant 42 : i32
  air.herd @mherd tile(%tx, %ty) in (%sx = %c1, %sy = %c1) args(%a = %L, %b = %c42) : i32, i32 {
    %buf = memref.alloc() : memref<1xi32, 2>
    %zero = arith.constant 0 : index
    %0 = memref.load %buf[%zero] : memref<1xi32, 2>
    %1 = arith.addi %0, %a : i32
    %2 = arith.addi %1, %b : i32
    memref.store %2, %buf[%zero] : memref<1xi32, 2>
    air.herd_terminator
  }
  return
}

// -----

// Two herds of one launch take the same argument: under output-elf both read
// the one parameter named by the argument, so it costs one state-table entry
// however many herds (or cores) it reaches. Each herd records the parameter of
// its slot (air.herd_params) for AIRRtToNpu, which then writes no RTP word for
// it.

// ELF: aiex.scratchpad_parameter @__air_param_argrtp_1 : i32
// ELF-NOT: aiex.scratchpad_parameter
// ELF-LABEL: aie.device
// ELF-COUNT-2: aiex.read_scratchpad_parameter @__air_param_argrtp_1 : i32
// ELF-DAG: air.herd @sh0 {{.*}}air.herd_params = ["__air_param_argrtp_1"]
// ELF-DAG: air.herd @sh1 {{.*}}air.herd_params = ["__air_param_argrtp_1"]

// RTP-NOT: air.herd_params
func.func @shared_scalar(%buf: memref<16xi32>, %n: i32) {
  %c1 = arith.constant 1 : index
  air.launch (%lx) in (%ls = %c1) args(%ln = %n) : i32 {
    air.segment @shseg args(%sn = %ln) : i32 {
      %c1_0 = arith.constant 1 : index
      air.herd @sh0 tile(%tx, %ty) in (%sx = %c1_0, %sy = %c1_0) args(%a = %sn) : i32 attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
        %b = memref.alloc() : memref<1xi32, 2>
        %zero = arith.constant 0 : index
        memref.store %a, %b[%zero] : memref<1xi32, 2>
      }
      air.herd @sh1 tile(%tx, %ty) in (%sx = %c1_0, %sy = %c1_0) args(%a = %sn) : i32 attributes {x_loc = 1 : i64, y_loc = 2 : i64} {
        %b = memref.alloc() : memref<1xi32, 2>
        %zero = arith.constant 0 : index
        memref.store %a, %b[%zero] : memref<1xi32, 2>
      }
    }
  }
  return
}

// -----

// An operand computed from the argument alone (here half of it, through a
// launch and a segment) is still a runtime scalar: the parameter holds the
// argument, as for any herd it reaches, and the core recomputes the operand
// from what it reads.

// ELF: aiex.scratchpad_parameter @__air_param_argrtp_1 : i32
// ELF-LABEL: aie.device
// ELF: aie.core
// ELF: %[[P:.*]] = aiex.read_scratchpad_parameter @__air_param_argrtp_1 : i32
// ELF-NEXT: %[[H:.*]] = arith.shrui %[[P]], %{{.*}} : i32
// ELF: memref.store %[[H]]
// ELF: air.herd @hh {{.*}}air.herd_params = ["__air_param_argrtp_1"]

// RTP-NOT: aiex.scratchpad_parameter
func.func @derived_scalar(%buf: memref<16xi32>, %n: i32) {
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i32
  %half = arith.shrui %n, %one : i32
  air.launch (%lx) in (%ls = %c1) args(%ln = %half) : i32 {
    air.segment @hseg args(%sn = %ln) : i32 {
      %c1_0 = arith.constant 1 : index
      air.herd @hh tile(%tx, %ty) in (%sx = %c1_0, %sy = %c1_0) args(%a = %sn) : i32 attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
        %b = memref.alloc() : memref<1xi32, 2>
        %zero = arith.constant 0 : index
        memref.store %a, %b[%zero] : memref<1xi32, 2>
      }
    }
  }
  return
}

// -----

// The derivation can change type on the way: the argument, an index after a
// cast, divided as an index, cast back to i32. The core recomputes it with the
// same types.

// ELF: aiex.scratchpad_parameter @__air_param_argrtp_0 : i32
// ELF-LABEL: aie.device
// ELF: aie.core
// ELF: %[[P:.*]] = aiex.read_scratchpad_parameter @__air_param_argrtp_0 : i32
// ELF-NEXT: %[[I:.*]] = arith.index_cast %[[P]] : i32 to index
// ELF-NEXT: %[[Q:.*]] = arith.divui %[[I]], %{{.*}} : index
// ELF-NEXT: %[[R:.*]] = arith.index_cast %[[Q]] : index to i32
// ELF: memref.store %[[R]]
func.func @derived_index_scalar(%n: i32) {
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %ni = arith.index_cast %n : i32 to index
  %q = arith.divui %ni, %c4 : index
  %qi = arith.index_cast %q : index to i32
  air.herd @dh tile(%tx, %ty) in (%sx = %c1, %sy = %c1) args(%a = %qi) : i32 attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
    %b = memref.alloc() : memref<1xi32, 2>
    %zero = arith.constant 0 : index
    memref.store %a, %b[%zero] : memref<1xi32, 2>
  }
  return
}

// -----

// A value of two arguments is not one the core can recompute from one
// parameter: it keeps the RTP path.

// ELF-NOT: aiex.scratchpad_parameter
// ELF-LABEL: aie.device
// ELF: aie.core
// ELF-NOT: aiex.read_scratchpad_parameter
func.func @two_argument_scalar(%m: i32, %n: i32) {
  %c1 = arith.constant 1 : index
  %s = arith.addi %m, %n : i32
  air.herd @th tile(%tx, %ty) in (%sx = %c1, %sy = %c1) args(%a = %s) : i32 attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
    %b = memref.alloc() : memref<1xi32, 2>
    %zero = arith.constant 0 : index
    memref.store %a, %b[%zero] : memref<1xi32, 2>
  }
  return
}

// -----

// Casts on the way take part as the arithmetic does: a truncation and a zero
// extension change the value (257 -> 1 here), so the core replays them.

// ELF-LABEL: aie.device
// ELF: aie.core
// ELF: %[[P:.*]] = aiex.read_scratchpad_parameter @__air_param_argrtp_0 : i32
// ELF-NEXT: %[[T:.*]] = arith.trunci %[[P]] : i32 to i8
// ELF-NEXT: %[[E:.*]] = arith.extui %[[T]] : i8 to i32
// ELF-NEXT: %[[M:.*]] = arith.muli %[[E]], %{{.*}} : i32
// ELF: memref.store %[[M]]
func.func @trunc_ext_scalar(%n: i32) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : i32
  %t = arith.trunci %n : i32 to i8
  %e = arith.extui %t : i8 to i32
  %m = arith.muli %e, %c2 : i32
  air.herd @teh tile(%tx, %ty) in (%sx = %c1, %sy = %c1) args(%a = %m) : i32 attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
    %b = memref.alloc() : memref<1xi32, 2>
    %zero = arith.constant 0 : index
    memref.store %a, %b[%zero] : memref<1xi32, 2>
  }
  return
}
