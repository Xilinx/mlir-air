//===- air_herd_rtp.mlir ---------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-std | FileCheck %s
// CHECK-LABEL: func.func @herd1
// CHECK: %{{.*}} = airrt.herd_load "herd" (%{{.*}}, %{{.*}}) : (i32, i32) -> i64
func.func @herd1(%arg0: i32, %arg1: i32) {
  %cst1 = arith.constant 1 : index
  %cst2 = arith.constant 2 : index
  air.herd @herd tile(%tx, %ty) in (%size_x = %cst1, %size_y = %cst2) args(%a = %arg0, %b = %arg1) : i32, i32 {
    %src0 = memref.alloc() : memref<1xi32, 2>
    %src1 = memref.alloc() : memref<1xi32, 2>
    %zero = arith.constant 0 : index
    %0 = memref.load %src0[%zero] : memref<1xi32, 2>
    %1 = memref.load %src1[%zero] : memref<1xi32, 2>
    %2 = arith.addi %0, %a : i32
    %3 = arith.addi %1, %b : i32
    %4 = arith.addi %2, %3 : i32
    %dst0 = memref.alloc() : memref<1xi32, 2>
    memref.store %4, %dst0[%zero] : memref<1xi32, 2>
    air.herd_terminator
  }
  return
}


// A segment in a loop of its launch: each iteration loads the herd once. The
// launch and the segment both become scf.parallel and then affine.for, and the
// segment's has to be gone before the launch's body is cloned, or the herd is
// loaded again from the copy.
// CHECK-LABEL: func.func @herd_in_launch_loop
// CHECK: scf.for
// CHECK: airrt.herd_load "herd"
// CHECK-NOT: airrt.herd_load
// CHECK-NOT: scf.parallel
// CHECK: return
func.func @herd_in_launch_loop(%arg0: memref<4xi32>) {
  air.launch () in () args(%m=%arg0) : memref<4xi32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      %v = arith.index_cast %i : index to i32
      air.segment @seg args(%sv=%v) : i32 {
        %c1_0 = arith.constant 1 : index
        air.herd @herd tile(%tx, %ty) in (%sx = %c1_0, %sy = %c1_0) args(%a = %sv) : i32 {
          %zero = arith.constant 0 : index
          %dst = memref.alloc() : memref<1xi32, 2>
          memref.store %a, %dst[%zero] : memref<1xi32, 2>
          air.herd_terminator
        }
        air.segment_terminator
      }
    }
    air.launch_terminator
  }
  return
}


// Two funcs drive segments of one name, so one device: AIRToAIE lowered the
// first func's herd to the cores and recorded the scratchpad parameter each of
// its slots reads (air.herd_params). The second func's herd of the same name
// runs on those cores, so its herd_load takes the same record, and each
// herd_load carries its herd's record for airrt-to-npu.
// CHECK-LABEL: func.func @shared_first
// CHECK: airrt.herd_load "shh" {{.*}}air.herd_params = ["__air_param_argrtp_0"]
// CHECK-LABEL: func.func @shared_second
// CHECK: airrt.herd_load "shh" {{.*}}air.herd_params = ["__air_param_argrtp_0"]
func.func @shared_first(%arg0: i32) {
  air.launch () in () args(%l=%arg0) : i32 {
    air.segment @shseg args(%s=%l) : i32 {
      %c1 = arith.constant 1 : index
      air.herd @shh tile(%tx, %ty) in (%sx = %c1, %sy = %c1) args(%a = %s) : i32 attributes {air.herd_params = ["__air_param_argrtp_0"]} {
        %zero = arith.constant 0 : index
        %dst = memref.alloc() : memref<1xi32, 2>
        memref.store %a, %dst[%zero] : memref<1xi32, 2>
        air.herd_terminator
      }
      air.segment_terminator
    }
    air.launch_terminator
  }
  return
}
func.func @shared_second(%arg0: i32) {
  air.launch () in () args(%l=%arg0) : i32 {
    air.segment @shseg args(%s=%l) : i32 {
      %c1 = arith.constant 1 : index
      air.herd @shh tile(%tx, %ty) in (%sx = %c1, %sy = %c1) args(%a = %s) : i32 {
        %zero = arith.constant 0 : index
        %dst = memref.alloc() : memref<1xi32, 2>
        memref.store %a, %dst[%zero] : memref<1xi32, 2>
        air.herd_terminator
      }
      air.segment_terminator
    }
    air.launch_terminator
  }
  return
}

// A herd of the same name in a segment of another name is another device's:
// it takes no record.
// CHECK-LABEL: func.func @other_segment
// CHECK: airrt.herd_load "shh"
// CHECK-NOT: air.herd_params
// CHECK: return
func.func @other_segment(%arg0: i32) {
  air.launch () in () args(%l=%arg0) : i32 {
    air.segment @otherseg args(%s=%l) : i32 {
      %c1 = arith.constant 1 : index
      air.herd @shh tile(%tx, %ty) in (%sx = %c1, %sy = %c1) args(%a = %s) : i32 {
        %zero = arith.constant 0 : index
        %dst = memref.alloc() : memref<1xi32, 2>
        memref.store %a, %dst[%zero] : memref<1xi32, 2>
        air.herd_terminator
      }
      air.segment_terminator
    }
    air.launch_terminator
  }
  return
}
