//===- host_chain_elf.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -airrt-to-npu="output-elf=true" -split-input-file -verify-diagnostics | FileCheck %s

// A full ELF holds no BD word computed at dispatch: a host chain's run-time
// length and offset are scratchpad parameters the host writes. The length,
// (floor(x / 2) + 1) units of 1024 elements, is a BD of one static unit
// lengthened by a parameter holding floor(x / 2) (its rule, for the host, in
// air.source: argument, scale, addend, pre, divisor). The offset, 1024 i8
// elements per y, counts the memtile's 4-byte address words: a parameter of
// 256 y in units of 4 elements.

// CHECK-DAG: aiex.scratchpad_parameter @__air_param_arglen_0_d2_p0 : i32 {air.source = array<i64: 0, 1, 0, 0, 2>}
// CHECK-DAG: aiex.scratchpad_parameter @__air_param_argoff_1_x256_p0 : i32
// CHECK: aie.runtime_sequence
// CHECK: %[[T:.*]] = aiex.dma_configure_task(%{{.*}}, S2MM, 0) {
// CHECK: aie.dma_bd(%{{.*}} : memref<8192xi8, 1 : i32> offset = 0 len = 1024) {length_parameter = @__air_param_arglen_0_d2_p0, length_unit = 1024 : i32, offset_parameter = @__air_param_argoff_1_x256_p0, offset_unit = 4 : i32, task_id = 0 : i32}
// CHECK: aiex.dma_start_task(%[[T]])
// CHECK-NOT: air.host_chain
// CHECK-NOT: air.channel.issue
#floor = affine_map<()[s0] -> (s0 floordiv 2 + 1)>
module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    %lock_0_1 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf2 = aie.buffer(%mem_tile_0_1) {air.counted_lock, sym_name = "buf2"} : memref<8192xi8, 1 : i32>
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1_i32 = arith.constant 1 : i32
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf2 : memref<8192xi8, 1 : i32> offset = 0 len = 8192) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, issue_token = true, repeat_count = 1 : i32}
    }
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "seg"} {
    }
  }
  func.func @host_chain_elf(%arg0: i32, %arg1: i32) {
    %c1024 = arith.constant 1024 : index
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %0 = arith.index_cast %arg0 : i32 to index
      %1 = affine.apply #floor()[%0]
      %2 = arith.index_cast %arg1 : i32 to index
      %3 = arith.muli %2, %c1024 : index
      affine.for %arg4 = 0 to 1 {
        %6 = airrt.wait_all : !airrt.event
        air.channel.issue @KvIn[] offset(%3 : index) length(%1) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        airrt.wait_all %6 {air.segment_end}
      }
    }
    return
  }
}

// -----

// A length affine in its argument needs no rule: the parameter holds the
// argument, and the BD moves that many units of 1024 elements from 0.
// CHECK: aiex.scratchpad_parameter @__air_param_arglen_0 : i32
// CHECK-NOT: air.source
// CHECK: aie.dma_bd(%{{.*}} : memref<8192xi8, 1 : i32> offset = 0 len = 0) {length_parameter = @__air_param_arglen_0, length_unit = 1024 : i32, task_id = 0 : i32}
module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %lock_0_1 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf2 = aie.buffer(%mem_tile_0_1) {air.counted_lock, sym_name = "buf2"} : memref<8192xi8, 1 : i32>
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1_i32 = arith.constant 1 : i32
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf2 : memref<8192xi8, 1 : i32> offset = 0 len = 8192) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, issue_token = true, repeat_count = 1 : i32}
    }
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "seg"} {
    }
  }
  func.func @plain(%arg0: i32, %arg1: i32) {
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %0 = arith.index_cast %arg0 : i32 to index
      %b = arith.index_cast %arg1 : i32 to index
      %c1 = arith.constant 1 : index
      %1 = arith.muli %0, %c1 : index
      affine.for %arg4 = 0 to 1 {
        %6 = airrt.wait_all : !airrt.event
        air.channel.issue @KvIn[] length(%1) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        airrt.wait_all %6 {air.segment_end}
      }
    }
    return
  }
}

// -----

// floor((x + 3) / 2) + 1 = floor((x + 1) / 2) + 2: the rule keeps its
// addend below the divisor, so (x + 3) and (x + 1) share a parameter.
// CHECK: aiex.scratchpad_parameter @__air_param_arglen_0_d2_p1 : i32 {air.source = array<i64: 0, 1, 0, 1, 2>}
// CHECK: aie.dma_bd(%{{.*}} : memref<8192xi8, 1 : i32> offset = 0 len = 2048) {length_parameter = @__air_param_arglen_0_d2_p1, length_unit = 1024 : i32, task_id = 0 : i32}
#pre = affine_map<()[s0] -> ((s0 + 3) floordiv 2 + 1)>
module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %lock_0_1 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf2 = aie.buffer(%mem_tile_0_1) {air.counted_lock, sym_name = "buf2"} : memref<8192xi8, 1 : i32>
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1_i32 = arith.constant 1 : i32
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf2 : memref<8192xi8, 1 : i32> offset = 0 len = 8192) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, issue_token = true, repeat_count = 1 : i32}
    }
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "seg"} {
    }
  }
  func.func @normalized(%arg0: i32, %arg1: i32) {
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %0 = arith.index_cast %arg0 : i32 to index
      %b = arith.index_cast %arg1 : i32 to index
      %1 = affine.apply #pre()[%0]
      affine.for %arg4 = 0 to 1 {
        %6 = airrt.wait_all : !airrt.event
        air.channel.issue @KvIn[] length(%1) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        airrt.wait_all %6 {air.segment_end}
      }
    }
    return
  }
}

// -----

// A length of two arguments is no single parameter.

module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %lock_0_1 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf2 = aie.buffer(%mem_tile_0_1) {air.counted_lock, sym_name = "buf2"} : memref<8192xi8, 1 : i32>
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1_i32 = arith.constant 1 : i32
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf2 : memref<8192xi8, 1 : i32> offset = 0 len = 8192) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, issue_token = true, repeat_count = 1 : i32}
    }
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "seg"} {
    }
  }
  func.func @two_args(%arg0: i32, %arg1: i32) {
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %0 = arith.index_cast %arg0 : i32 to index
      %b = arith.index_cast %arg1 : i32 to index
      %1 = arith.addi %0, %b : index
      affine.for %arg4 = 0 to 1 {
        %6 = airrt.wait_all : !airrt.event
        // expected-error @+1 {{has a host chain's length that a full ELF cannot hold}}
        air.channel.issue @KvIn[] length(%1) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        airrt.wait_all %6 {air.segment_end}
      }
    }
    return
  }
}

// -----

// x + 1 before the map is more of the rule's pre: floor((x + 1) / 2) + 1.
// CHECK: aiex.scratchpad_parameter @__air_param_arglen_0_d2_p1 : i32 {air.source = array<i64: 0, 1, 0, 1, 2>}
// CHECK: aie.dma_bd(%{{.*}} : memref<8192xi8, 1 : i32> offset = 0 len = 1024) {length_parameter = @__air_param_arglen_0_d2_p1, length_unit = 1024 : i32, task_id = 0 : i32}
#half = affine_map<()[s0] -> (s0 floordiv 2 + 1)>
module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %lock_0_1 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf2 = aie.buffer(%mem_tile_0_1) {air.counted_lock, sym_name = "buf2"} : memref<8192xi8, 1 : i32>
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1_i32 = arith.constant 1 : i32
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf2 : memref<8192xi8, 1 : i32> offset = 0 len = 8192) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, issue_token = true, repeat_count = 1 : i32}
    }
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "seg"} {
    }
  }
  func.func @add_under_floor(%arg0: i32, %arg1: i32) {
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %0 = arith.index_cast %arg0 : i32 to index
      %b = arith.index_cast %arg1 : i32 to index
      %c1 = arith.constant 1 : index
      %x1 = arith.addi %0, %c1 : index
      %1 = affine.apply #half()[%x1]
      affine.for %arg4 = 0 to 1 {
        %6 = airrt.wait_all : !airrt.event
        air.channel.issue @KvIn[] length(%1) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        airrt.wait_all %6 {air.segment_end}
      }
    }
    return
  }
}

// -----

// A chain with only a run-time offset has a constant length: 8 units of 1024
// elements, static.
// CHECK: aiex.scratchpad_parameter @__air_param_argoff_1_x256_p0 : i32
// CHECK: aie.dma_bd(%{{.*}} : memref<8192xi8, 1 : i32> offset = 0 len = 8192) {offset_parameter = @__air_param_argoff_1_x256_p0, offset_unit = 4 : i32, task_id = 0 : i32}
module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %lock_0_1 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf2 = aie.buffer(%mem_tile_0_1) {air.counted_lock, sym_name = "buf2"} : memref<8192xi8, 1 : i32>
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1_i32 = arith.constant 1 : i32
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf2 : memref<8192xi8, 1 : i32> offset = 0 len = 8192) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, issue_token = true, repeat_count = 1 : i32}
    }
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "seg"} {
    }
  }
  func.func @constant_length(%arg0: i32, %arg1: i32) {
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %0 = arith.index_cast %arg0 : i32 to index
      %b = arith.index_cast %arg1 : i32 to index
      %c8 = arith.constant 8 : index
      %c1024 = arith.constant 1024 : index
      %ob = arith.muli %b, %c1024 : index
      affine.for %arg4 = 0 to 1 {
        %6 = airrt.wait_all : !airrt.event
        air.channel.issue @KvIn[] offset(%ob : index) length(%c8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        airrt.wait_all %6 {air.segment_end}
      }
    }
    return
  }
}

// -----

// A narrowing cast changes the value: the host cannot compute it from x.
module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %lock_0_1 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf2 = aie.buffer(%mem_tile_0_1) {air.counted_lock, sym_name = "buf2"} : memref<8192xi8, 1 : i32>
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1_i32 = arith.constant 1 : i32
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf2 : memref<8192xi8, 1 : i32> offset = 0 len = 8192) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, issue_token = true, repeat_count = 1 : i32}
    }
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "seg"} {
    }
  }
  func.func @narrowing(%arg0: i32, %arg1: i32) {
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %0 = arith.index_cast %arg0 : i32 to index
      %b = arith.index_cast %arg1 : i32 to index
      %n8 = arith.trunci %arg0 : i32 to i8
      %1 = arith.index_cast %n8 : i8 to index
      affine.for %arg4 = 0 to 1 {
        %6 = airrt.wait_all : !airrt.event
        // expected-error @+1 {{has a host chain's length that a full ELF cannot hold}}
        air.channel.issue @KvIn[] length(%1) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        airrt.wait_all %6 {air.segment_end}
      }
    }
    return
  }
}

// -----

// A host chain's run-time run count (2 fixed runs and y of its transfer's)
// is the task queue's repeat field, y + 1, which the host writes to a
// scratchpad parameter: the task itself allows the queue's most, 256 runs.
// CHECK-DAG: aiex.scratchpad_parameter @__air_param_argrep_1_x1_p1 : i32
// CHECK: %[[T:.*]] = aiex.dma_configure_task(%{{.*}}, S2MM, 0) {
// CHECK: } {issue_token = true, repeat_count = 255 : i32}
// CHECK: aiex.dma_start_task(%[[T]]) {repeat_parameter = @__air_param_argrep_1_x1_p1}
// CHECK-NOT: air.host_chain
module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %lock_0_1 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf2 = aie.buffer(%mem_tile_0_1) {sym_name = "buf2"} : memref<8x256xi32, 1 : i32>
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1_i32 = arith.constant 1 : i32
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf2 : memref<8x256xi32, 1 : i32> offset = 0 len = 2048) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, air.host_chain_runs_div = 1 : i32, air.host_chain_runs_from = array<i64: 3>, air.host_chain_runs_static = 2 : i32, issue_token = true, repeat_count = 0 : i32}
    }
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "seg"} {
    }
  }
  func.func @runs(%arg0: i32, %arg1: i32) {
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %1 = arith.index_cast %arg0 : i32 to index
      %2 = arith.index_cast %arg1 : i32 to index
      affine.for %arg4 = 0 to 1 {
        %6 = airrt.wait_all : !airrt.event
        air.channel.issue @KvIn[] length(%1) count(%2) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        airrt.wait_all %6 {air.segment_end}
      }
    }
    return
  }
}

// -----

// A BD standing for two runs of its transfer: floor(y / 2) runs, repeat field
// floor(y / 2) - 1, a rule with a floor division for the host (air.source).
// CHECK-DAG: aiex.scratchpad_parameter @__air_param_argrep_1_x1_m1_d2_p0 : i32 {air.source = array<i64: 1, 1, -1, 0, 2>}
// CHECK: aiex.dma_start_task(%{{.*}}) {repeat_parameter = @__air_param_argrep_1_x1_m1_d2_p0}
module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %lock_0_1 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf2 = aie.buffer(%mem_tile_0_1) {sym_name = "buf2"} : memref<8x256xi32, 1 : i32>
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1_i32 = arith.constant 1 : i32
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf2 : memref<8x256xi32, 1 : i32> offset = 0 len = 2048) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, air.host_chain_runs_div = 2 : i32, air.host_chain_runs_from = array<i64: 3>, issue_token = true, repeat_count = 0 : i32}
    }
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "seg"} {
    }
  }
  func.func @runs_halved(%arg0: i32, %arg1: i32) {
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %1 = arith.index_cast %arg0 : i32 to index
      %2 = arith.index_cast %arg1 : i32 to index
      affine.for %arg4 = 0 to 1 {
        %6 = airrt.wait_all : !airrt.event
        air.channel.issue @KvIn[] length(%1) count(%2) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        airrt.wait_all %6 {air.segment_end}
      }
    }
    return
  }
}

// -----

// A run count from two arguments is no rule of one: an error.
// expected-error@+13 {{of a host chain has a run-time repeat count that a full ELF cannot hold}}

module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %lock_0_1 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf2 = aie.buffer(%mem_tile_0_1) {sym_name = "buf2"} : memref<8x256xi32, 1 : i32>
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1_i32 = arith.constant 1 : i32
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf2 : memref<8x256xi32, 1 : i32> offset = 0 len = 2048) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, air.host_chain_runs_div = 1 : i32, air.host_chain_runs_from = array<i64: 3>, issue_token = true, repeat_count = 0 : i32}
    }
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "seg"} {
    }
  }
  func.func @runs_two_args(%arg0: i32, %arg1: i32) {
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %1 = arith.index_cast %arg0 : i32 to index
      %2 = arith.index_cast %arg1 : i32 to index
      %3 = arith.addi %1, %2 : index
      affine.for %arg4 = 0 to 1 {
        %6 = airrt.wait_all : !airrt.event
        air.channel.issue @KvIn[] length(%1) count(%3) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        airrt.wait_all %6 {air.segment_end}
      }
    }
    return
  }
}
