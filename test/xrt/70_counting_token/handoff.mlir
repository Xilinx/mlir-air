// (c) Copyright 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Input of run.py handoff (see run.py).

module {
  air.channel @xin []
  air.channel @yout []
  func.func @tok(%x: memref<2x16xi32>, %y: memref<2x16xi32>) {
    air.launch () in () args(%x0=%x, %y0=%y) : memref<2x16xi32>, memref<2x16xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      air.channel.put @xin[] (%x0[%c0, %c0] [%c1, %c16] [%c16, %c1]) : (memref<2x16xi32>)
      air.channel.put @xin[] (%x0[%c1, %c0] [%c1, %c16] [%c16, %c1]) : (memref<2x16xi32>)
      air.segment @seg {
        %s1 = arith.constant 1 : index
        %s2 = arith.constant 2 : index
        %buf = memref.alloc() : memref<16xi32, 2 : i32>
        %full = air.token.alloc %buf : memref<16xi32, 2 : i32>
        %empty = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%s1, %sy=%s2) args(%b=%buf, %f=%full, %e=%empty) : memref<16xi32, 2 : i32>, !air.token, !air.token {
          %z = arith.constant 0 : index
          %one = arith.constant 1 : index
          %two = arith.constant 2 : index
          %n = arith.constant 16 : index
          %i1 = arith.constant 1 : i32
          %i2 = arith.constant 2 : i32
          %is_p = arith.cmpi eq, %ty, %z : index
          scf.if %is_p {
            %in = memref.alloc() : memref<16xi32, 2 : i32>
            scf.for %k = %z to %two step %one {
              air.channel.get @xin[] (%in[] [] []) : (memref<16xi32, 2 : i32>)
              air.token.acquire %e
              scf.for %i = %z to %n step %one {
                %v = memref.load %in[%i] : memref<16xi32, 2 : i32>
                %w = arith.addi %v, %i1 : i32
                memref.store %w, %b[%i] : memref<16xi32, 2 : i32>
              }
              air.token.release %f
            }
            memref.dealloc %in : memref<16xi32, 2 : i32>
          } else {
            %out = memref.alloc() : memref<16xi32, 2 : i32>
            scf.for %k = %z to %two step %one {
              air.token.acquire %f
              scf.for %i = %z to %n step %one {
                %v = memref.load %b[%i] : memref<16xi32, 2 : i32>
                %w = arith.muli %v, %i2 : i32
                memref.store %w, %out[%i] : memref<16xi32, 2 : i32>
              }
              air.token.release %e
              air.channel.put @yout[] (%out[] [] []) : (memref<16xi32, 2 : i32>)
            }
            memref.dealloc %out : memref<16xi32, 2 : i32>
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
