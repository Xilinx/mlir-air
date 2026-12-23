// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s
// RUN: air-opt %s -air-to-aie-direct='device=npu2 output-elf=true' | FileCheck %s --check-prefix=ELF

// A herd operand known only at run time: the core reads it from a buffer
// after a lock the runtime sequence sets, once per run; the sequence writes
// it before any transfer.

// A full ELF has no run-time values to write: the core reads the operand
// from a scratchpad parameter the host writes from sequence argument 2, still
// after the lock.
// ELF: aiex.scratchpad_parameter @__air_param_h_0 : i32 {air.source = array<i64: 2, 1, 0>}
// ELF: aie.core
// ELF: aie.use_lock(%{{.*}}, AcquireGreaterEqual
// ELF: aiex.read_scratchpad_parameter @__air_param_h_0 : i32
// ELF: emit_parameter_sync_preamble = false
// ELF-NOT: aiex.npu.rtp_write
// ELF: aiex.set_lock

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[RTP:.*]] = aie.buffer(%{{.*}}) {sym_name = "__air_herd_rtp_0_2"} : memref<1xi32>
// CHECK-DAG: %[[LOCK:.*]] = aie.lock(%{{.*}}, {{[0-9]+}}) {init = 0 : i32, sym_name = "__air_herd_lock_0_2"}
// CHECK: aie.core
// CHECK: aie.use_lock(%[[LOCK]], AcquireGreaterEqual
// CHECK: %[[V:.*]] = memref.load %[[RTP]][%{{.*}}] : memref<1xi32>
// CHECK: func.call @kernel(%{{.*}}, %{{.*}}, %[[V]])
// CHECK: aie.runtime_sequence @f(%{{.*}}: memref<64xi32>, %{{.*}}: memref<64xi32>, %[[N:.*]]: i32)
// CHECK: aiex.npu.rtp_write(@__air_herd_rtp_0_2, 0, %[[N]]) : i32
// CHECK: aiex.set_lock(%[[LOCK]], %{{.*}})
// CHECK: aiex.dma_configure_task_for

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, i32) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %n: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1, %ln=%n) : memref<64xi32>, memref<64xi32>, i32 attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.put async @In[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %2 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %3 = air.segment @seg async args(%sn=%ln) : i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t1, %b = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %4 = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
        %5 = air.channel.put async [%4] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %6 = air.channel.get async [%t1] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %7 = air.channel.put async [%6] @Out[%c0_0] (%b[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
        %8 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%hn=%sn) : i32 attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %9 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
          %u2 = air.execute [%9, %u1] {
            func.call @kernel(%p, %q, %hn) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, i32) -> ()
          }
          %10 = air.channel.put async [%u2] @FromCore[%tx, %ty] (%q[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
