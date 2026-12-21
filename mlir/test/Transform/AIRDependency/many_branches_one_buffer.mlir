//===- many_branches_one_buffer.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// REQUIRES: system-linux
// RUN: timeout 60 air-opt %s -air-dependency | FileCheck %s

// 250 branches in a row, each holding a get into the same buffer, as an
// attention herd's per-head selection writes them. Each get conflicts with all
// the branches before it, and none of those dependencies implies another (a
// branch not taken waits for nothing), so each get keeps them all. Dropping
// implied dependencies must not compare them pair by pair: that took minutes
// here.

// CHECK-LABEL: func.func @f
// CHECK-COUNT-250: air.channel.get async
// CHECK: memref.dealloc
module {
  air.channel @c [4]
  func.func @f(%x: index) {
    %c1 = arith.constant 1 : index
    air.herd @h tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%k=%x) : index {
      %buf = memref.alloc() : memref<32xi32, 2>
      %p0 = arith.constant 0 : index
      %b0 = arith.cmpi eq, %k, %p0 : index
      scf.if %b0 {
        air.channel.get @c[%p0] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p1 = arith.constant 1 : index
      %b1 = arith.cmpi eq, %k, %p1 : index
      scf.if %b1 {
        air.channel.get @c[%p1] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p2 = arith.constant 2 : index
      %b2 = arith.cmpi eq, %k, %p2 : index
      scf.if %b2 {
        air.channel.get @c[%p2] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p3 = arith.constant 3 : index
      %b3 = arith.cmpi eq, %k, %p3 : index
      scf.if %b3 {
        air.channel.get @c[%p3] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p4 = arith.constant 0 : index
      %b4 = arith.cmpi eq, %k, %p4 : index
      scf.if %b4 {
        air.channel.get @c[%p4] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p5 = arith.constant 1 : index
      %b5 = arith.cmpi eq, %k, %p5 : index
      scf.if %b5 {
        air.channel.get @c[%p5] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p6 = arith.constant 2 : index
      %b6 = arith.cmpi eq, %k, %p6 : index
      scf.if %b6 {
        air.channel.get @c[%p6] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p7 = arith.constant 3 : index
      %b7 = arith.cmpi eq, %k, %p7 : index
      scf.if %b7 {
        air.channel.get @c[%p7] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p8 = arith.constant 0 : index
      %b8 = arith.cmpi eq, %k, %p8 : index
      scf.if %b8 {
        air.channel.get @c[%p8] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p9 = arith.constant 1 : index
      %b9 = arith.cmpi eq, %k, %p9 : index
      scf.if %b9 {
        air.channel.get @c[%p9] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p10 = arith.constant 2 : index
      %b10 = arith.cmpi eq, %k, %p10 : index
      scf.if %b10 {
        air.channel.get @c[%p10] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p11 = arith.constant 3 : index
      %b11 = arith.cmpi eq, %k, %p11 : index
      scf.if %b11 {
        air.channel.get @c[%p11] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p12 = arith.constant 0 : index
      %b12 = arith.cmpi eq, %k, %p12 : index
      scf.if %b12 {
        air.channel.get @c[%p12] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p13 = arith.constant 1 : index
      %b13 = arith.cmpi eq, %k, %p13 : index
      scf.if %b13 {
        air.channel.get @c[%p13] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p14 = arith.constant 2 : index
      %b14 = arith.cmpi eq, %k, %p14 : index
      scf.if %b14 {
        air.channel.get @c[%p14] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p15 = arith.constant 3 : index
      %b15 = arith.cmpi eq, %k, %p15 : index
      scf.if %b15 {
        air.channel.get @c[%p15] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p16 = arith.constant 0 : index
      %b16 = arith.cmpi eq, %k, %p16 : index
      scf.if %b16 {
        air.channel.get @c[%p16] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p17 = arith.constant 1 : index
      %b17 = arith.cmpi eq, %k, %p17 : index
      scf.if %b17 {
        air.channel.get @c[%p17] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p18 = arith.constant 2 : index
      %b18 = arith.cmpi eq, %k, %p18 : index
      scf.if %b18 {
        air.channel.get @c[%p18] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p19 = arith.constant 3 : index
      %b19 = arith.cmpi eq, %k, %p19 : index
      scf.if %b19 {
        air.channel.get @c[%p19] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p20 = arith.constant 0 : index
      %b20 = arith.cmpi eq, %k, %p20 : index
      scf.if %b20 {
        air.channel.get @c[%p20] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p21 = arith.constant 1 : index
      %b21 = arith.cmpi eq, %k, %p21 : index
      scf.if %b21 {
        air.channel.get @c[%p21] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p22 = arith.constant 2 : index
      %b22 = arith.cmpi eq, %k, %p22 : index
      scf.if %b22 {
        air.channel.get @c[%p22] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p23 = arith.constant 3 : index
      %b23 = arith.cmpi eq, %k, %p23 : index
      scf.if %b23 {
        air.channel.get @c[%p23] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p24 = arith.constant 0 : index
      %b24 = arith.cmpi eq, %k, %p24 : index
      scf.if %b24 {
        air.channel.get @c[%p24] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p25 = arith.constant 1 : index
      %b25 = arith.cmpi eq, %k, %p25 : index
      scf.if %b25 {
        air.channel.get @c[%p25] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p26 = arith.constant 2 : index
      %b26 = arith.cmpi eq, %k, %p26 : index
      scf.if %b26 {
        air.channel.get @c[%p26] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p27 = arith.constant 3 : index
      %b27 = arith.cmpi eq, %k, %p27 : index
      scf.if %b27 {
        air.channel.get @c[%p27] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p28 = arith.constant 0 : index
      %b28 = arith.cmpi eq, %k, %p28 : index
      scf.if %b28 {
        air.channel.get @c[%p28] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p29 = arith.constant 1 : index
      %b29 = arith.cmpi eq, %k, %p29 : index
      scf.if %b29 {
        air.channel.get @c[%p29] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p30 = arith.constant 2 : index
      %b30 = arith.cmpi eq, %k, %p30 : index
      scf.if %b30 {
        air.channel.get @c[%p30] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p31 = arith.constant 3 : index
      %b31 = arith.cmpi eq, %k, %p31 : index
      scf.if %b31 {
        air.channel.get @c[%p31] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p32 = arith.constant 0 : index
      %b32 = arith.cmpi eq, %k, %p32 : index
      scf.if %b32 {
        air.channel.get @c[%p32] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p33 = arith.constant 1 : index
      %b33 = arith.cmpi eq, %k, %p33 : index
      scf.if %b33 {
        air.channel.get @c[%p33] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p34 = arith.constant 2 : index
      %b34 = arith.cmpi eq, %k, %p34 : index
      scf.if %b34 {
        air.channel.get @c[%p34] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p35 = arith.constant 3 : index
      %b35 = arith.cmpi eq, %k, %p35 : index
      scf.if %b35 {
        air.channel.get @c[%p35] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p36 = arith.constant 0 : index
      %b36 = arith.cmpi eq, %k, %p36 : index
      scf.if %b36 {
        air.channel.get @c[%p36] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p37 = arith.constant 1 : index
      %b37 = arith.cmpi eq, %k, %p37 : index
      scf.if %b37 {
        air.channel.get @c[%p37] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p38 = arith.constant 2 : index
      %b38 = arith.cmpi eq, %k, %p38 : index
      scf.if %b38 {
        air.channel.get @c[%p38] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p39 = arith.constant 3 : index
      %b39 = arith.cmpi eq, %k, %p39 : index
      scf.if %b39 {
        air.channel.get @c[%p39] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p40 = arith.constant 0 : index
      %b40 = arith.cmpi eq, %k, %p40 : index
      scf.if %b40 {
        air.channel.get @c[%p40] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p41 = arith.constant 1 : index
      %b41 = arith.cmpi eq, %k, %p41 : index
      scf.if %b41 {
        air.channel.get @c[%p41] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p42 = arith.constant 2 : index
      %b42 = arith.cmpi eq, %k, %p42 : index
      scf.if %b42 {
        air.channel.get @c[%p42] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p43 = arith.constant 3 : index
      %b43 = arith.cmpi eq, %k, %p43 : index
      scf.if %b43 {
        air.channel.get @c[%p43] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p44 = arith.constant 0 : index
      %b44 = arith.cmpi eq, %k, %p44 : index
      scf.if %b44 {
        air.channel.get @c[%p44] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p45 = arith.constant 1 : index
      %b45 = arith.cmpi eq, %k, %p45 : index
      scf.if %b45 {
        air.channel.get @c[%p45] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p46 = arith.constant 2 : index
      %b46 = arith.cmpi eq, %k, %p46 : index
      scf.if %b46 {
        air.channel.get @c[%p46] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p47 = arith.constant 3 : index
      %b47 = arith.cmpi eq, %k, %p47 : index
      scf.if %b47 {
        air.channel.get @c[%p47] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p48 = arith.constant 0 : index
      %b48 = arith.cmpi eq, %k, %p48 : index
      scf.if %b48 {
        air.channel.get @c[%p48] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p49 = arith.constant 1 : index
      %b49 = arith.cmpi eq, %k, %p49 : index
      scf.if %b49 {
        air.channel.get @c[%p49] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p50 = arith.constant 2 : index
      %b50 = arith.cmpi eq, %k, %p50 : index
      scf.if %b50 {
        air.channel.get @c[%p50] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p51 = arith.constant 3 : index
      %b51 = arith.cmpi eq, %k, %p51 : index
      scf.if %b51 {
        air.channel.get @c[%p51] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p52 = arith.constant 0 : index
      %b52 = arith.cmpi eq, %k, %p52 : index
      scf.if %b52 {
        air.channel.get @c[%p52] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p53 = arith.constant 1 : index
      %b53 = arith.cmpi eq, %k, %p53 : index
      scf.if %b53 {
        air.channel.get @c[%p53] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p54 = arith.constant 2 : index
      %b54 = arith.cmpi eq, %k, %p54 : index
      scf.if %b54 {
        air.channel.get @c[%p54] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p55 = arith.constant 3 : index
      %b55 = arith.cmpi eq, %k, %p55 : index
      scf.if %b55 {
        air.channel.get @c[%p55] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p56 = arith.constant 0 : index
      %b56 = arith.cmpi eq, %k, %p56 : index
      scf.if %b56 {
        air.channel.get @c[%p56] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p57 = arith.constant 1 : index
      %b57 = arith.cmpi eq, %k, %p57 : index
      scf.if %b57 {
        air.channel.get @c[%p57] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p58 = arith.constant 2 : index
      %b58 = arith.cmpi eq, %k, %p58 : index
      scf.if %b58 {
        air.channel.get @c[%p58] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p59 = arith.constant 3 : index
      %b59 = arith.cmpi eq, %k, %p59 : index
      scf.if %b59 {
        air.channel.get @c[%p59] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p60 = arith.constant 0 : index
      %b60 = arith.cmpi eq, %k, %p60 : index
      scf.if %b60 {
        air.channel.get @c[%p60] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p61 = arith.constant 1 : index
      %b61 = arith.cmpi eq, %k, %p61 : index
      scf.if %b61 {
        air.channel.get @c[%p61] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p62 = arith.constant 2 : index
      %b62 = arith.cmpi eq, %k, %p62 : index
      scf.if %b62 {
        air.channel.get @c[%p62] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p63 = arith.constant 3 : index
      %b63 = arith.cmpi eq, %k, %p63 : index
      scf.if %b63 {
        air.channel.get @c[%p63] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p64 = arith.constant 0 : index
      %b64 = arith.cmpi eq, %k, %p64 : index
      scf.if %b64 {
        air.channel.get @c[%p64] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p65 = arith.constant 1 : index
      %b65 = arith.cmpi eq, %k, %p65 : index
      scf.if %b65 {
        air.channel.get @c[%p65] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p66 = arith.constant 2 : index
      %b66 = arith.cmpi eq, %k, %p66 : index
      scf.if %b66 {
        air.channel.get @c[%p66] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p67 = arith.constant 3 : index
      %b67 = arith.cmpi eq, %k, %p67 : index
      scf.if %b67 {
        air.channel.get @c[%p67] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p68 = arith.constant 0 : index
      %b68 = arith.cmpi eq, %k, %p68 : index
      scf.if %b68 {
        air.channel.get @c[%p68] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p69 = arith.constant 1 : index
      %b69 = arith.cmpi eq, %k, %p69 : index
      scf.if %b69 {
        air.channel.get @c[%p69] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p70 = arith.constant 2 : index
      %b70 = arith.cmpi eq, %k, %p70 : index
      scf.if %b70 {
        air.channel.get @c[%p70] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p71 = arith.constant 3 : index
      %b71 = arith.cmpi eq, %k, %p71 : index
      scf.if %b71 {
        air.channel.get @c[%p71] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p72 = arith.constant 0 : index
      %b72 = arith.cmpi eq, %k, %p72 : index
      scf.if %b72 {
        air.channel.get @c[%p72] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p73 = arith.constant 1 : index
      %b73 = arith.cmpi eq, %k, %p73 : index
      scf.if %b73 {
        air.channel.get @c[%p73] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p74 = arith.constant 2 : index
      %b74 = arith.cmpi eq, %k, %p74 : index
      scf.if %b74 {
        air.channel.get @c[%p74] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p75 = arith.constant 3 : index
      %b75 = arith.cmpi eq, %k, %p75 : index
      scf.if %b75 {
        air.channel.get @c[%p75] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p76 = arith.constant 0 : index
      %b76 = arith.cmpi eq, %k, %p76 : index
      scf.if %b76 {
        air.channel.get @c[%p76] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p77 = arith.constant 1 : index
      %b77 = arith.cmpi eq, %k, %p77 : index
      scf.if %b77 {
        air.channel.get @c[%p77] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p78 = arith.constant 2 : index
      %b78 = arith.cmpi eq, %k, %p78 : index
      scf.if %b78 {
        air.channel.get @c[%p78] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p79 = arith.constant 3 : index
      %b79 = arith.cmpi eq, %k, %p79 : index
      scf.if %b79 {
        air.channel.get @c[%p79] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p80 = arith.constant 0 : index
      %b80 = arith.cmpi eq, %k, %p80 : index
      scf.if %b80 {
        air.channel.get @c[%p80] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p81 = arith.constant 1 : index
      %b81 = arith.cmpi eq, %k, %p81 : index
      scf.if %b81 {
        air.channel.get @c[%p81] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p82 = arith.constant 2 : index
      %b82 = arith.cmpi eq, %k, %p82 : index
      scf.if %b82 {
        air.channel.get @c[%p82] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p83 = arith.constant 3 : index
      %b83 = arith.cmpi eq, %k, %p83 : index
      scf.if %b83 {
        air.channel.get @c[%p83] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p84 = arith.constant 0 : index
      %b84 = arith.cmpi eq, %k, %p84 : index
      scf.if %b84 {
        air.channel.get @c[%p84] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p85 = arith.constant 1 : index
      %b85 = arith.cmpi eq, %k, %p85 : index
      scf.if %b85 {
        air.channel.get @c[%p85] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p86 = arith.constant 2 : index
      %b86 = arith.cmpi eq, %k, %p86 : index
      scf.if %b86 {
        air.channel.get @c[%p86] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p87 = arith.constant 3 : index
      %b87 = arith.cmpi eq, %k, %p87 : index
      scf.if %b87 {
        air.channel.get @c[%p87] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p88 = arith.constant 0 : index
      %b88 = arith.cmpi eq, %k, %p88 : index
      scf.if %b88 {
        air.channel.get @c[%p88] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p89 = arith.constant 1 : index
      %b89 = arith.cmpi eq, %k, %p89 : index
      scf.if %b89 {
        air.channel.get @c[%p89] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p90 = arith.constant 2 : index
      %b90 = arith.cmpi eq, %k, %p90 : index
      scf.if %b90 {
        air.channel.get @c[%p90] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p91 = arith.constant 3 : index
      %b91 = arith.cmpi eq, %k, %p91 : index
      scf.if %b91 {
        air.channel.get @c[%p91] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p92 = arith.constant 0 : index
      %b92 = arith.cmpi eq, %k, %p92 : index
      scf.if %b92 {
        air.channel.get @c[%p92] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p93 = arith.constant 1 : index
      %b93 = arith.cmpi eq, %k, %p93 : index
      scf.if %b93 {
        air.channel.get @c[%p93] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p94 = arith.constant 2 : index
      %b94 = arith.cmpi eq, %k, %p94 : index
      scf.if %b94 {
        air.channel.get @c[%p94] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p95 = arith.constant 3 : index
      %b95 = arith.cmpi eq, %k, %p95 : index
      scf.if %b95 {
        air.channel.get @c[%p95] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p96 = arith.constant 0 : index
      %b96 = arith.cmpi eq, %k, %p96 : index
      scf.if %b96 {
        air.channel.get @c[%p96] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p97 = arith.constant 1 : index
      %b97 = arith.cmpi eq, %k, %p97 : index
      scf.if %b97 {
        air.channel.get @c[%p97] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p98 = arith.constant 2 : index
      %b98 = arith.cmpi eq, %k, %p98 : index
      scf.if %b98 {
        air.channel.get @c[%p98] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p99 = arith.constant 3 : index
      %b99 = arith.cmpi eq, %k, %p99 : index
      scf.if %b99 {
        air.channel.get @c[%p99] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p100 = arith.constant 0 : index
      %b100 = arith.cmpi eq, %k, %p100 : index
      scf.if %b100 {
        air.channel.get @c[%p100] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p101 = arith.constant 1 : index
      %b101 = arith.cmpi eq, %k, %p101 : index
      scf.if %b101 {
        air.channel.get @c[%p101] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p102 = arith.constant 2 : index
      %b102 = arith.cmpi eq, %k, %p102 : index
      scf.if %b102 {
        air.channel.get @c[%p102] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p103 = arith.constant 3 : index
      %b103 = arith.cmpi eq, %k, %p103 : index
      scf.if %b103 {
        air.channel.get @c[%p103] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p104 = arith.constant 0 : index
      %b104 = arith.cmpi eq, %k, %p104 : index
      scf.if %b104 {
        air.channel.get @c[%p104] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p105 = arith.constant 1 : index
      %b105 = arith.cmpi eq, %k, %p105 : index
      scf.if %b105 {
        air.channel.get @c[%p105] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p106 = arith.constant 2 : index
      %b106 = arith.cmpi eq, %k, %p106 : index
      scf.if %b106 {
        air.channel.get @c[%p106] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p107 = arith.constant 3 : index
      %b107 = arith.cmpi eq, %k, %p107 : index
      scf.if %b107 {
        air.channel.get @c[%p107] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p108 = arith.constant 0 : index
      %b108 = arith.cmpi eq, %k, %p108 : index
      scf.if %b108 {
        air.channel.get @c[%p108] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p109 = arith.constant 1 : index
      %b109 = arith.cmpi eq, %k, %p109 : index
      scf.if %b109 {
        air.channel.get @c[%p109] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p110 = arith.constant 2 : index
      %b110 = arith.cmpi eq, %k, %p110 : index
      scf.if %b110 {
        air.channel.get @c[%p110] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p111 = arith.constant 3 : index
      %b111 = arith.cmpi eq, %k, %p111 : index
      scf.if %b111 {
        air.channel.get @c[%p111] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p112 = arith.constant 0 : index
      %b112 = arith.cmpi eq, %k, %p112 : index
      scf.if %b112 {
        air.channel.get @c[%p112] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p113 = arith.constant 1 : index
      %b113 = arith.cmpi eq, %k, %p113 : index
      scf.if %b113 {
        air.channel.get @c[%p113] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p114 = arith.constant 2 : index
      %b114 = arith.cmpi eq, %k, %p114 : index
      scf.if %b114 {
        air.channel.get @c[%p114] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p115 = arith.constant 3 : index
      %b115 = arith.cmpi eq, %k, %p115 : index
      scf.if %b115 {
        air.channel.get @c[%p115] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p116 = arith.constant 0 : index
      %b116 = arith.cmpi eq, %k, %p116 : index
      scf.if %b116 {
        air.channel.get @c[%p116] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p117 = arith.constant 1 : index
      %b117 = arith.cmpi eq, %k, %p117 : index
      scf.if %b117 {
        air.channel.get @c[%p117] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p118 = arith.constant 2 : index
      %b118 = arith.cmpi eq, %k, %p118 : index
      scf.if %b118 {
        air.channel.get @c[%p118] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p119 = arith.constant 3 : index
      %b119 = arith.cmpi eq, %k, %p119 : index
      scf.if %b119 {
        air.channel.get @c[%p119] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p120 = arith.constant 0 : index
      %b120 = arith.cmpi eq, %k, %p120 : index
      scf.if %b120 {
        air.channel.get @c[%p120] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p121 = arith.constant 1 : index
      %b121 = arith.cmpi eq, %k, %p121 : index
      scf.if %b121 {
        air.channel.get @c[%p121] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p122 = arith.constant 2 : index
      %b122 = arith.cmpi eq, %k, %p122 : index
      scf.if %b122 {
        air.channel.get @c[%p122] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p123 = arith.constant 3 : index
      %b123 = arith.cmpi eq, %k, %p123 : index
      scf.if %b123 {
        air.channel.get @c[%p123] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p124 = arith.constant 0 : index
      %b124 = arith.cmpi eq, %k, %p124 : index
      scf.if %b124 {
        air.channel.get @c[%p124] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p125 = arith.constant 1 : index
      %b125 = arith.cmpi eq, %k, %p125 : index
      scf.if %b125 {
        air.channel.get @c[%p125] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p126 = arith.constant 2 : index
      %b126 = arith.cmpi eq, %k, %p126 : index
      scf.if %b126 {
        air.channel.get @c[%p126] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p127 = arith.constant 3 : index
      %b127 = arith.cmpi eq, %k, %p127 : index
      scf.if %b127 {
        air.channel.get @c[%p127] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p128 = arith.constant 0 : index
      %b128 = arith.cmpi eq, %k, %p128 : index
      scf.if %b128 {
        air.channel.get @c[%p128] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p129 = arith.constant 1 : index
      %b129 = arith.cmpi eq, %k, %p129 : index
      scf.if %b129 {
        air.channel.get @c[%p129] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p130 = arith.constant 2 : index
      %b130 = arith.cmpi eq, %k, %p130 : index
      scf.if %b130 {
        air.channel.get @c[%p130] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p131 = arith.constant 3 : index
      %b131 = arith.cmpi eq, %k, %p131 : index
      scf.if %b131 {
        air.channel.get @c[%p131] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p132 = arith.constant 0 : index
      %b132 = arith.cmpi eq, %k, %p132 : index
      scf.if %b132 {
        air.channel.get @c[%p132] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p133 = arith.constant 1 : index
      %b133 = arith.cmpi eq, %k, %p133 : index
      scf.if %b133 {
        air.channel.get @c[%p133] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p134 = arith.constant 2 : index
      %b134 = arith.cmpi eq, %k, %p134 : index
      scf.if %b134 {
        air.channel.get @c[%p134] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p135 = arith.constant 3 : index
      %b135 = arith.cmpi eq, %k, %p135 : index
      scf.if %b135 {
        air.channel.get @c[%p135] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p136 = arith.constant 0 : index
      %b136 = arith.cmpi eq, %k, %p136 : index
      scf.if %b136 {
        air.channel.get @c[%p136] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p137 = arith.constant 1 : index
      %b137 = arith.cmpi eq, %k, %p137 : index
      scf.if %b137 {
        air.channel.get @c[%p137] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p138 = arith.constant 2 : index
      %b138 = arith.cmpi eq, %k, %p138 : index
      scf.if %b138 {
        air.channel.get @c[%p138] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p139 = arith.constant 3 : index
      %b139 = arith.cmpi eq, %k, %p139 : index
      scf.if %b139 {
        air.channel.get @c[%p139] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p140 = arith.constant 0 : index
      %b140 = arith.cmpi eq, %k, %p140 : index
      scf.if %b140 {
        air.channel.get @c[%p140] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p141 = arith.constant 1 : index
      %b141 = arith.cmpi eq, %k, %p141 : index
      scf.if %b141 {
        air.channel.get @c[%p141] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p142 = arith.constant 2 : index
      %b142 = arith.cmpi eq, %k, %p142 : index
      scf.if %b142 {
        air.channel.get @c[%p142] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p143 = arith.constant 3 : index
      %b143 = arith.cmpi eq, %k, %p143 : index
      scf.if %b143 {
        air.channel.get @c[%p143] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p144 = arith.constant 0 : index
      %b144 = arith.cmpi eq, %k, %p144 : index
      scf.if %b144 {
        air.channel.get @c[%p144] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p145 = arith.constant 1 : index
      %b145 = arith.cmpi eq, %k, %p145 : index
      scf.if %b145 {
        air.channel.get @c[%p145] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p146 = arith.constant 2 : index
      %b146 = arith.cmpi eq, %k, %p146 : index
      scf.if %b146 {
        air.channel.get @c[%p146] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p147 = arith.constant 3 : index
      %b147 = arith.cmpi eq, %k, %p147 : index
      scf.if %b147 {
        air.channel.get @c[%p147] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p148 = arith.constant 0 : index
      %b148 = arith.cmpi eq, %k, %p148 : index
      scf.if %b148 {
        air.channel.get @c[%p148] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p149 = arith.constant 1 : index
      %b149 = arith.cmpi eq, %k, %p149 : index
      scf.if %b149 {
        air.channel.get @c[%p149] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p150 = arith.constant 2 : index
      %b150 = arith.cmpi eq, %k, %p150 : index
      scf.if %b150 {
        air.channel.get @c[%p150] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p151 = arith.constant 3 : index
      %b151 = arith.cmpi eq, %k, %p151 : index
      scf.if %b151 {
        air.channel.get @c[%p151] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p152 = arith.constant 0 : index
      %b152 = arith.cmpi eq, %k, %p152 : index
      scf.if %b152 {
        air.channel.get @c[%p152] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p153 = arith.constant 1 : index
      %b153 = arith.cmpi eq, %k, %p153 : index
      scf.if %b153 {
        air.channel.get @c[%p153] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p154 = arith.constant 2 : index
      %b154 = arith.cmpi eq, %k, %p154 : index
      scf.if %b154 {
        air.channel.get @c[%p154] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p155 = arith.constant 3 : index
      %b155 = arith.cmpi eq, %k, %p155 : index
      scf.if %b155 {
        air.channel.get @c[%p155] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p156 = arith.constant 0 : index
      %b156 = arith.cmpi eq, %k, %p156 : index
      scf.if %b156 {
        air.channel.get @c[%p156] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p157 = arith.constant 1 : index
      %b157 = arith.cmpi eq, %k, %p157 : index
      scf.if %b157 {
        air.channel.get @c[%p157] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p158 = arith.constant 2 : index
      %b158 = arith.cmpi eq, %k, %p158 : index
      scf.if %b158 {
        air.channel.get @c[%p158] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p159 = arith.constant 3 : index
      %b159 = arith.cmpi eq, %k, %p159 : index
      scf.if %b159 {
        air.channel.get @c[%p159] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p160 = arith.constant 0 : index
      %b160 = arith.cmpi eq, %k, %p160 : index
      scf.if %b160 {
        air.channel.get @c[%p160] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p161 = arith.constant 1 : index
      %b161 = arith.cmpi eq, %k, %p161 : index
      scf.if %b161 {
        air.channel.get @c[%p161] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p162 = arith.constant 2 : index
      %b162 = arith.cmpi eq, %k, %p162 : index
      scf.if %b162 {
        air.channel.get @c[%p162] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p163 = arith.constant 3 : index
      %b163 = arith.cmpi eq, %k, %p163 : index
      scf.if %b163 {
        air.channel.get @c[%p163] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p164 = arith.constant 0 : index
      %b164 = arith.cmpi eq, %k, %p164 : index
      scf.if %b164 {
        air.channel.get @c[%p164] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p165 = arith.constant 1 : index
      %b165 = arith.cmpi eq, %k, %p165 : index
      scf.if %b165 {
        air.channel.get @c[%p165] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p166 = arith.constant 2 : index
      %b166 = arith.cmpi eq, %k, %p166 : index
      scf.if %b166 {
        air.channel.get @c[%p166] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p167 = arith.constant 3 : index
      %b167 = arith.cmpi eq, %k, %p167 : index
      scf.if %b167 {
        air.channel.get @c[%p167] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p168 = arith.constant 0 : index
      %b168 = arith.cmpi eq, %k, %p168 : index
      scf.if %b168 {
        air.channel.get @c[%p168] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p169 = arith.constant 1 : index
      %b169 = arith.cmpi eq, %k, %p169 : index
      scf.if %b169 {
        air.channel.get @c[%p169] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p170 = arith.constant 2 : index
      %b170 = arith.cmpi eq, %k, %p170 : index
      scf.if %b170 {
        air.channel.get @c[%p170] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p171 = arith.constant 3 : index
      %b171 = arith.cmpi eq, %k, %p171 : index
      scf.if %b171 {
        air.channel.get @c[%p171] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p172 = arith.constant 0 : index
      %b172 = arith.cmpi eq, %k, %p172 : index
      scf.if %b172 {
        air.channel.get @c[%p172] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p173 = arith.constant 1 : index
      %b173 = arith.cmpi eq, %k, %p173 : index
      scf.if %b173 {
        air.channel.get @c[%p173] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p174 = arith.constant 2 : index
      %b174 = arith.cmpi eq, %k, %p174 : index
      scf.if %b174 {
        air.channel.get @c[%p174] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p175 = arith.constant 3 : index
      %b175 = arith.cmpi eq, %k, %p175 : index
      scf.if %b175 {
        air.channel.get @c[%p175] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p176 = arith.constant 0 : index
      %b176 = arith.cmpi eq, %k, %p176 : index
      scf.if %b176 {
        air.channel.get @c[%p176] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p177 = arith.constant 1 : index
      %b177 = arith.cmpi eq, %k, %p177 : index
      scf.if %b177 {
        air.channel.get @c[%p177] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p178 = arith.constant 2 : index
      %b178 = arith.cmpi eq, %k, %p178 : index
      scf.if %b178 {
        air.channel.get @c[%p178] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p179 = arith.constant 3 : index
      %b179 = arith.cmpi eq, %k, %p179 : index
      scf.if %b179 {
        air.channel.get @c[%p179] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p180 = arith.constant 0 : index
      %b180 = arith.cmpi eq, %k, %p180 : index
      scf.if %b180 {
        air.channel.get @c[%p180] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p181 = arith.constant 1 : index
      %b181 = arith.cmpi eq, %k, %p181 : index
      scf.if %b181 {
        air.channel.get @c[%p181] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p182 = arith.constant 2 : index
      %b182 = arith.cmpi eq, %k, %p182 : index
      scf.if %b182 {
        air.channel.get @c[%p182] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p183 = arith.constant 3 : index
      %b183 = arith.cmpi eq, %k, %p183 : index
      scf.if %b183 {
        air.channel.get @c[%p183] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p184 = arith.constant 0 : index
      %b184 = arith.cmpi eq, %k, %p184 : index
      scf.if %b184 {
        air.channel.get @c[%p184] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p185 = arith.constant 1 : index
      %b185 = arith.cmpi eq, %k, %p185 : index
      scf.if %b185 {
        air.channel.get @c[%p185] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p186 = arith.constant 2 : index
      %b186 = arith.cmpi eq, %k, %p186 : index
      scf.if %b186 {
        air.channel.get @c[%p186] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p187 = arith.constant 3 : index
      %b187 = arith.cmpi eq, %k, %p187 : index
      scf.if %b187 {
        air.channel.get @c[%p187] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p188 = arith.constant 0 : index
      %b188 = arith.cmpi eq, %k, %p188 : index
      scf.if %b188 {
        air.channel.get @c[%p188] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p189 = arith.constant 1 : index
      %b189 = arith.cmpi eq, %k, %p189 : index
      scf.if %b189 {
        air.channel.get @c[%p189] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p190 = arith.constant 2 : index
      %b190 = arith.cmpi eq, %k, %p190 : index
      scf.if %b190 {
        air.channel.get @c[%p190] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p191 = arith.constant 3 : index
      %b191 = arith.cmpi eq, %k, %p191 : index
      scf.if %b191 {
        air.channel.get @c[%p191] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p192 = arith.constant 0 : index
      %b192 = arith.cmpi eq, %k, %p192 : index
      scf.if %b192 {
        air.channel.get @c[%p192] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p193 = arith.constant 1 : index
      %b193 = arith.cmpi eq, %k, %p193 : index
      scf.if %b193 {
        air.channel.get @c[%p193] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p194 = arith.constant 2 : index
      %b194 = arith.cmpi eq, %k, %p194 : index
      scf.if %b194 {
        air.channel.get @c[%p194] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p195 = arith.constant 3 : index
      %b195 = arith.cmpi eq, %k, %p195 : index
      scf.if %b195 {
        air.channel.get @c[%p195] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p196 = arith.constant 0 : index
      %b196 = arith.cmpi eq, %k, %p196 : index
      scf.if %b196 {
        air.channel.get @c[%p196] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p197 = arith.constant 1 : index
      %b197 = arith.cmpi eq, %k, %p197 : index
      scf.if %b197 {
        air.channel.get @c[%p197] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p198 = arith.constant 2 : index
      %b198 = arith.cmpi eq, %k, %p198 : index
      scf.if %b198 {
        air.channel.get @c[%p198] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p199 = arith.constant 3 : index
      %b199 = arith.cmpi eq, %k, %p199 : index
      scf.if %b199 {
        air.channel.get @c[%p199] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p200 = arith.constant 0 : index
      %b200 = arith.cmpi eq, %k, %p200 : index
      scf.if %b200 {
        air.channel.get @c[%p200] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p201 = arith.constant 1 : index
      %b201 = arith.cmpi eq, %k, %p201 : index
      scf.if %b201 {
        air.channel.get @c[%p201] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p202 = arith.constant 2 : index
      %b202 = arith.cmpi eq, %k, %p202 : index
      scf.if %b202 {
        air.channel.get @c[%p202] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p203 = arith.constant 3 : index
      %b203 = arith.cmpi eq, %k, %p203 : index
      scf.if %b203 {
        air.channel.get @c[%p203] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p204 = arith.constant 0 : index
      %b204 = arith.cmpi eq, %k, %p204 : index
      scf.if %b204 {
        air.channel.get @c[%p204] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p205 = arith.constant 1 : index
      %b205 = arith.cmpi eq, %k, %p205 : index
      scf.if %b205 {
        air.channel.get @c[%p205] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p206 = arith.constant 2 : index
      %b206 = arith.cmpi eq, %k, %p206 : index
      scf.if %b206 {
        air.channel.get @c[%p206] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p207 = arith.constant 3 : index
      %b207 = arith.cmpi eq, %k, %p207 : index
      scf.if %b207 {
        air.channel.get @c[%p207] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p208 = arith.constant 0 : index
      %b208 = arith.cmpi eq, %k, %p208 : index
      scf.if %b208 {
        air.channel.get @c[%p208] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p209 = arith.constant 1 : index
      %b209 = arith.cmpi eq, %k, %p209 : index
      scf.if %b209 {
        air.channel.get @c[%p209] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p210 = arith.constant 2 : index
      %b210 = arith.cmpi eq, %k, %p210 : index
      scf.if %b210 {
        air.channel.get @c[%p210] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p211 = arith.constant 3 : index
      %b211 = arith.cmpi eq, %k, %p211 : index
      scf.if %b211 {
        air.channel.get @c[%p211] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p212 = arith.constant 0 : index
      %b212 = arith.cmpi eq, %k, %p212 : index
      scf.if %b212 {
        air.channel.get @c[%p212] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p213 = arith.constant 1 : index
      %b213 = arith.cmpi eq, %k, %p213 : index
      scf.if %b213 {
        air.channel.get @c[%p213] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p214 = arith.constant 2 : index
      %b214 = arith.cmpi eq, %k, %p214 : index
      scf.if %b214 {
        air.channel.get @c[%p214] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p215 = arith.constant 3 : index
      %b215 = arith.cmpi eq, %k, %p215 : index
      scf.if %b215 {
        air.channel.get @c[%p215] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p216 = arith.constant 0 : index
      %b216 = arith.cmpi eq, %k, %p216 : index
      scf.if %b216 {
        air.channel.get @c[%p216] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p217 = arith.constant 1 : index
      %b217 = arith.cmpi eq, %k, %p217 : index
      scf.if %b217 {
        air.channel.get @c[%p217] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p218 = arith.constant 2 : index
      %b218 = arith.cmpi eq, %k, %p218 : index
      scf.if %b218 {
        air.channel.get @c[%p218] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p219 = arith.constant 3 : index
      %b219 = arith.cmpi eq, %k, %p219 : index
      scf.if %b219 {
        air.channel.get @c[%p219] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p220 = arith.constant 0 : index
      %b220 = arith.cmpi eq, %k, %p220 : index
      scf.if %b220 {
        air.channel.get @c[%p220] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p221 = arith.constant 1 : index
      %b221 = arith.cmpi eq, %k, %p221 : index
      scf.if %b221 {
        air.channel.get @c[%p221] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p222 = arith.constant 2 : index
      %b222 = arith.cmpi eq, %k, %p222 : index
      scf.if %b222 {
        air.channel.get @c[%p222] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p223 = arith.constant 3 : index
      %b223 = arith.cmpi eq, %k, %p223 : index
      scf.if %b223 {
        air.channel.get @c[%p223] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p224 = arith.constant 0 : index
      %b224 = arith.cmpi eq, %k, %p224 : index
      scf.if %b224 {
        air.channel.get @c[%p224] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p225 = arith.constant 1 : index
      %b225 = arith.cmpi eq, %k, %p225 : index
      scf.if %b225 {
        air.channel.get @c[%p225] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p226 = arith.constant 2 : index
      %b226 = arith.cmpi eq, %k, %p226 : index
      scf.if %b226 {
        air.channel.get @c[%p226] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p227 = arith.constant 3 : index
      %b227 = arith.cmpi eq, %k, %p227 : index
      scf.if %b227 {
        air.channel.get @c[%p227] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p228 = arith.constant 0 : index
      %b228 = arith.cmpi eq, %k, %p228 : index
      scf.if %b228 {
        air.channel.get @c[%p228] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p229 = arith.constant 1 : index
      %b229 = arith.cmpi eq, %k, %p229 : index
      scf.if %b229 {
        air.channel.get @c[%p229] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p230 = arith.constant 2 : index
      %b230 = arith.cmpi eq, %k, %p230 : index
      scf.if %b230 {
        air.channel.get @c[%p230] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p231 = arith.constant 3 : index
      %b231 = arith.cmpi eq, %k, %p231 : index
      scf.if %b231 {
        air.channel.get @c[%p231] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p232 = arith.constant 0 : index
      %b232 = arith.cmpi eq, %k, %p232 : index
      scf.if %b232 {
        air.channel.get @c[%p232] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p233 = arith.constant 1 : index
      %b233 = arith.cmpi eq, %k, %p233 : index
      scf.if %b233 {
        air.channel.get @c[%p233] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p234 = arith.constant 2 : index
      %b234 = arith.cmpi eq, %k, %p234 : index
      scf.if %b234 {
        air.channel.get @c[%p234] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p235 = arith.constant 3 : index
      %b235 = arith.cmpi eq, %k, %p235 : index
      scf.if %b235 {
        air.channel.get @c[%p235] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p236 = arith.constant 0 : index
      %b236 = arith.cmpi eq, %k, %p236 : index
      scf.if %b236 {
        air.channel.get @c[%p236] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p237 = arith.constant 1 : index
      %b237 = arith.cmpi eq, %k, %p237 : index
      scf.if %b237 {
        air.channel.get @c[%p237] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p238 = arith.constant 2 : index
      %b238 = arith.cmpi eq, %k, %p238 : index
      scf.if %b238 {
        air.channel.get @c[%p238] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p239 = arith.constant 3 : index
      %b239 = arith.cmpi eq, %k, %p239 : index
      scf.if %b239 {
        air.channel.get @c[%p239] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p240 = arith.constant 0 : index
      %b240 = arith.cmpi eq, %k, %p240 : index
      scf.if %b240 {
        air.channel.get @c[%p240] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p241 = arith.constant 1 : index
      %b241 = arith.cmpi eq, %k, %p241 : index
      scf.if %b241 {
        air.channel.get @c[%p241] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p242 = arith.constant 2 : index
      %b242 = arith.cmpi eq, %k, %p242 : index
      scf.if %b242 {
        air.channel.get @c[%p242] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p243 = arith.constant 3 : index
      %b243 = arith.cmpi eq, %k, %p243 : index
      scf.if %b243 {
        air.channel.get @c[%p243] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p244 = arith.constant 0 : index
      %b244 = arith.cmpi eq, %k, %p244 : index
      scf.if %b244 {
        air.channel.get @c[%p244] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p245 = arith.constant 1 : index
      %b245 = arith.cmpi eq, %k, %p245 : index
      scf.if %b245 {
        air.channel.get @c[%p245] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p246 = arith.constant 2 : index
      %b246 = arith.cmpi eq, %k, %p246 : index
      scf.if %b246 {
        air.channel.get @c[%p246] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p247 = arith.constant 3 : index
      %b247 = arith.cmpi eq, %k, %p247 : index
      scf.if %b247 {
        air.channel.get @c[%p247] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p248 = arith.constant 0 : index
      %b248 = arith.cmpi eq, %k, %p248 : index
      scf.if %b248 {
        air.channel.get @c[%p248] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      %p249 = arith.constant 1 : index
      %b249 = arith.cmpi eq, %k, %p249 : index
      scf.if %b249 {
        air.channel.get @c[%p249] (%buf[] [] []) : (memref<32xi32, 2>)
      }
      memref.dealloc %buf : memref<32xi32, 2>
    }
    return
  }
}
