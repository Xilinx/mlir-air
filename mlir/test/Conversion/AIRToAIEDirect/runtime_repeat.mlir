// RUN: air-opt %s -split-input-file -air-to-aie-direct='device=npu2' | FileCheck %s
// RUN: air-opt %s -split-input-file -air-to-aie-direct='device=npu2 output-elf=true' | FileCheck %s --check-prefix=ELF

// Host transfers with a run-time count of a dim that is not contiguous with
// the dims inside it: the dim is the BD's iteration, its count a run-time
// repeat (the outermost dim) or the run-time length of a run inside it. The
// host keeps each count within the buffer (air.ctrl_bounds).

// The outermost dim's count: computed by the sequence as the task's repeat,
// up to the dim's extent; in a full ELF, a parameter the host writes.
// CHECK: module attributes {air.ctrl_bounds = array<i64: 2, 1, 0, 8>}
// CHECK: %[[R:.*]] = arith.subi %{{.*}}, %{{.*}} : i32
// CHECK: aiex.dma_configure_task_for @air_XIn repeat %[[R]] : i32 {
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<8x1x128xi32> offset = 0 len = 64 sizes = [8, 1, 1, 64] strides = [128, 0, 0, 1])
// ELF: module attributes {air.ctrl_bounds = array<i64: 2, 1, 0, 8>}
// ELF: aiex.scratchpad_parameter @__air_param_argrep_2_x1_m1 : i32
// ELF: aie.dma_bd(%{{.*}} : memref<8x1x128xi32> offset = 0 len = 64 sizes = [8, 1, 1, 64] strides = [128, 0, 0, 1])
// ELF: } {repeat_count = 7 : i32}
// ELF-NEXT: aiex.dma_start_task(%{{.*}}) {repeat_parameter = @__air_param_argrep_2_x1_m1}

// -----

// A run of run-time length inside a dim of four: the dim is the BD's
// iteration, run four times; in a full ELF the length is one unit plus a
// parameter.
// CHECK: module attributes {air.ctrl_bounds = array<i64: 2, 64, 0, 512>}
// CHECK: aiex.dma_configure_task_for @air_XIn {
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<4x8x64xi32> offset = %{{.*}} len = %{{.*}}) {iteration = #aie.bd_iteration<size = 4, stride = 512, current = 0>}
// CHECK: } {repeat_count = 3 : i32}
// ELF: module attributes {air.ctrl_bounds = array<i64: 2, 64, 0, 512>}
// ELF: aie.dma_bd(%{{.*}} : memref<4x8x64xi32> offset = 0 len = 64) {iteration = #aie.bd_iteration<size = 4, stride = 512, current = 0>, length_parameter = @__air_param_arglen_2_x1_m1, length_unit = 64 : i32, offset_parameter = @__air_param_argoff_3_x64_p0}
// ELF: } {repeat_count = 3 : i32}

module {
  air.channel @XIn []
  air.channel @YOut []
  func.func @rep(%arg0: memref<8x1x128xi32>, %arg1: memref<64xi32>, %arg2: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1, %n=%arg2) : memref<8x1x128xi32>, memref<64xi32>, i32 attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %cn = arith.index_cast %n : i32 to index
      %1 = air.channel.put async @XIn[] (%x[%c0, %c0, %c0] [%cn, %c1_1, %c64] [%c128, %c128, %c1_1]) {id = 1 : i32} : (memref<8x1x128xi32>)
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %t0, %b = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %5 = air.channel.get async [%t0] @XIn[] (%b[] [] []) {id = 2 : i32} : (memref<64xi32, 2 : i32>)
          %6 = air.channel.put async [%5] @YOut[] (%b[] [] []) {id = 3 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
      %3 = air.channel.get async @YOut[] (%y[] [] []) {id = 4 : i32} : (memref<64xi32>)
    }
    return
  }
}

// -----

module {
  air.channel @XIn []
  air.channel @YOut []
  func.func @slice(%arg0: memref<4x8x64xi32>, %arg1: memref<64xi32>, %arg2: i32, %arg3: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1, %n=%arg2, %f=%arg3) : memref<4x8x64xi32>, memref<64xi32>, i32, i32 attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c512 = arith.constant 512 : index
      %cn = arith.index_cast %n : i32 to index
      %cf = arith.index_cast %f : i32 to index
      %1 = air.channel.put async @XIn[] (%x[%c0, %cf, %c0] [%c4, %cn, %c64] [%c512, %c64, %c1_1]) {id = 1 : i32} : (memref<4x8x64xi32>)
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %t0, %b = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %5 = air.channel.get async [%t0] @XIn[] (%b[] [] []) {id = 2 : i32} : (memref<64xi32, 2 : i32>)
          %6 = air.channel.put async [%5] @YOut[] (%b[] [] []) {id = 3 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
      %3 = air.channel.get async @YOut[] (%y[] [] []) {id = 4 : i32} : (memref<64xi32>)
    }
    return
  }
}
