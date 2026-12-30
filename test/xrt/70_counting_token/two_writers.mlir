// (c) Copyright 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Input of run.py two_writers (see run.py).

module {
  air.channel @yout []
  func.func @tok4(%y: memref<2x16xi32>) {
    air.launch () in () args(%y0=%y) : memref<2x16xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      air.segment @seg {
        %s1 = arith.constant 1 : index
        %s2 = arith.constant 2 : index
        %buf = memref.alloc() : memref<16xi32, 2 : i32>
        %fa = air.token.alloc %buf : memref<16xi32, 2 : i32>
        %ea = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        %fb = air.token.alloc %buf : memref<16xi32, 2 : i32>
        %eb = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%s1, %sy=%s2) args(%b=%buf, %f1=%fa, %e1=%ea, %f2=%fb, %e2=%eb) : memref<16xi32, 2 : i32>, !air.token, !air.token, !air.token, !air.token {
          %z = arith.constant 0 : index
          %one = arith.constant 1 : index
          %two = arith.constant 2 : index
          %eight = arith.constant 8 : index
          %n = arith.constant 16 : index
          %c100 = arith.constant 100 : i32
          %c1000 = arith.constant 1000 : i32
          %is_a = arith.cmpi eq, %ty, %z : index
          scf.if %is_a {
            scf.for %k = %z to %two step %one {
              %ki = arith.index_cast %k : index to i32
              %base = arith.muli %ki, %c1000 : i32
              air.token.acquire %e1
              scf.for %i = %z to %eight step %one {
                %ii = arith.index_cast %i : index to i32
                %v = arith.addi %base, %ii : i32
                memref.store %v, %b[%i] : memref<16xi32, 2 : i32>
              }
              air.token.release %f1
              air.token.acquire %f1
              air.channel.put @yout[] (%b[%z] [%eight] [%one]) : (memref<16xi32, 2 : i32>)
              air.token.release %e1
              air.token.acquire %f2
              air.channel.put @yout[] (%b[%eight] [%eight] [%one]) : (memref<16xi32, 2 : i32>)
              air.token.release %e2
            }
          } else {
            scf.for %k = %z to %two step %one {
              %ki = arith.index_cast %k : index to i32
              %base = arith.muli %ki, %c1000 : i32
              %base2 = arith.addi %base, %c100 : i32
              air.token.acquire %e2
              scf.for %i = %eight to %n step %one {
                %ii = arith.index_cast %i : index to i32
                %v = arith.addi %base2, %ii : i32
                memref.store %v, %b[%i] : memref<16xi32, 2 : i32>
              }
              air.token.release %f2
            }
          }
        }
        memref.dealloc %buf : memref<16xi32, 2 : i32>
      }
      air.channel.get @yout[] (%y0[%c0, %c0] [%c1, %c16] [%c16, %c1]) : (memref<2x16xi32>)
      air.channel.get @yout[] (%y0[%c1, %c0] [%c1, %c16] [%c16, %c1]) : (memref<2x16xi32>)
    }
    return
  }
}
