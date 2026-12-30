//===- positive.mlir -------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-verify-hierarchy-locality -split-input-file -verify-diagnostics

// Cases the verifier must accept silently.

// -----
// (R1) L1 alloc inside the herd body — implicit per-PE replication.
module {
  func.func @r1_inside_body() {
    %c4 = arith.constant 4 : index
    air.herd tile (%x, %y) in (%sx = %c4, %sy = %c4) {
      %a = memref.alloc() : memref<8x8xi8, 2 : i32>
      memref.dealloc %a : memref<8x8xi8, 2 : i32>
      air.herd_terminator
    }
    return
  }
}

// -----
// (R2) Outside-herd L1 alloc whose leading dims match the herd shape and
// access is indexed by (%x, %y). Each PE owns slice [%x, %y, ...].
module {
  func.func @r2_shape_match_leading() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    %c2048 = arith.constant 2048 : index
    %c8192 = arith.constant 8192 : index
    %src = memref.alloc() : memref<32768xi16, 1 : i32>
    %a = memref.alloc() : memref<4x4x8x32x4x8xi16, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c4, %sy = %c4)
        args(%arg = %a, %s = %src) :
        memref<4x4x8x32x4x8xi16, 2 : i32>, memref<32768xi16, 1 : i32> {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c4_0 = arith.constant 4 : index
      %c8_0 = arith.constant 8 : index
      %c32_0 = arith.constant 32 : index
      %c8192_0 = arith.constant 8192 : index
      %c2048_0 = arith.constant 2048 : index
      %c256_0 = arith.constant 256 : index
      %c1024_0 = arith.constant 1024 : index
      %c32768_0 = arith.constant 32768 : index
      air.dma_memcpy_nd
          (%arg[%x, %y, %c0_0, %c0_0, %c0_0, %c0_0]
                [%c1_0, %c1_0, %c8_0, %c32_0, %c4_0, %c8_0]
                [%c32768_0, %c8192_0, %c1024_0, %c32_0, %c8_0, %c1_0],
           %s[%c0_0] [%c8192_0] [%c1_0])
          : (memref<4x4x8x32x4x8xi16, 2 : i32>, memref<32768xi16, 1 : i32>)
      air.herd_terminator
    }
    return
  }
}

// -----
// (R2) Same as above but herd-indexed dims are not leading.
// Memref is <8x4x32x4x...>, access is [c, %x, c, %y, ...] with size 1 in
// dims 1 and 3.
module {
  func.func @r2_interleaved_dims() {
    %c4 = arith.constant 4 : index
    %src = memref.alloc() : memref<8192xi16, 1 : i32>
    %a = memref.alloc() : memref<8x4x32x4x16xi16, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c4, %sy = %c4)
        args(%arg = %a, %s = %src) :
        memref<8x4x32x4x16xi16, 2 : i32>, memref<8192xi16, 1 : i32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c16 = arith.constant 16 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %c2048 = arith.constant 2048 : index
      %c8192 = arith.constant 8192 : index
      // Sizes: [8, 1, 32, 1, 16] — IVs are in dims 1 and 3, both size 1.
      air.dma_memcpy_nd
          (%arg[%c0, %x, %c0, %y, %c0]
                [%c8, %c1, %c32, %c1, %c16]
                [%c8192, %c2048, %c64, %c16, %c1],
           %s[0] [4096] [1])
          : (memref<8x4x32x4x16xi16, 2 : i32>, memref<8192xi16, 1 : i32>)
      air.herd_terminator
    }
    return
  }
}

// -----
// (R2) Outside-herd L1 alloc, accessed through affine.apply on herd IVs.
// %x is multiplied by 16, and the access size in that dim is 16, so
// distinct %x values yield disjoint ranges.
#map = affine_map<()[s0] -> (s0 * 16)>
#map1 = affine_map<()[s0] -> (s0 * 16)>
module {
  func.func @r2_through_affine_apply() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    %src = memref.alloc() : memref<4096xi16, 1 : i32>
    %a = memref.alloc() : memref<64x64xi16, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c4, %sy = %c4)
        args(%arg = %a, %s = %src) :
        memref<64x64xi16, 2 : i32>, memref<4096xi16, 1 : i32> {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c16_0 = arith.constant 16 : index
      %c64_0 = arith.constant 64 : index
      %c4096_0 = arith.constant 4096 : index
      %ox = affine.apply #map()[%x]
      %oy = affine.apply #map1()[%y]
      air.dma_memcpy_nd
          (%arg[%ox, %oy] [%c16_0, %c16_0] [%c64_0, %c1_0],
           %s[0] [256] [1])
          : (memref<64x64xi16, 2 : i32>, memref<4096xi16, 1 : i32>)
      air.herd_terminator
    }
    return
  }
}

// -----
// Cross-level passthrough: an L2 buffer (segment-shared) passed into a herd
// as a DMA source. Memory level (L2) does NOT match the herd's matching
// level (L1), so the rule does not apply — verifier silent even with a
// whole-buffer DMA from every PE.
module {
  func.func @cross_level_passthrough() {
    %c4 = arith.constant 4 : index
    %l2 = memref.alloc() : memref<32x32xi16, 1 : i32>
    %l1 = memref.alloc() : memref<32x32xi16, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c4, %sy = %c4)
        args(%dst = %l1, %src = %l2) :
        memref<32x32xi16, 2 : i32>, memref<32x32xi16, 1 : i32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      // The L1 dst happens to be referenced as a whole — but `%dst` is
      // disjoint by being defined inside the herd in real flows; here it
      // would fail R1/R2. Sink it inside to satisfy R1.
      %dst_inside = memref.alloc() : memref<32x32xi16, 2 : i32>
      // L2 source: rule does not apply — verifier silent regardless of
      // whether all PEs read the whole buffer.
      air.dma_memcpy_nd
          (%dst_inside[%c0, %c0] [%c32, %c32] [%c32, %c1],
           %src[%c0, %c0] [%c32, %c32] [%c32, %c1])
          : (memref<32x32xi16, 2 : i32>, memref<32x32xi16, 1 : i32>)
      memref.dealloc %dst_inside : memref<32x32xi16, 2 : i32>
      air.herd_terminator
    }
    return
  }
}

// -----
// Trivial iteration space (size 1): the IV exists but with only one
// iteration value, every access is vacuously disjoint across iterations.
// This is the relu/mul-style pattern where torch_mlir produces a 1×1
// air.launch wrapping a unary kernel; the launch arg is consumed by a
// channel.put with no IV in offsets, which is correct for a single
// iteration.
module {
  air.channel @ch [1]
  func.func @trivial_launch_size_one(%arg0: memref<10240xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%i) in (%si = %c1) args(%a = %arg0) : memref<10240xi32> {
      %c0 = arith.constant 0 : index
      %c10240 = arith.constant 10240 : index
      %c1_0 = arith.constant 1 : index
      air.channel.put @ch[%c0] (%a[%c0] [%c10240] [%c1_0])
          : (memref<10240xi32>)
      air.launch_terminator
    }
    return
  }
}

// -----
// memref.store with iv-indexed offsets — each PE writes its own slot.
module {
  func.func @memref_store_iv_indexed() {
    %c4 = arith.constant 4 : index
    %a = memref.alloc() : memref<4x4xi8, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c4, %sy = %c4)
        args(%arg = %a) : memref<4x4xi8, 2 : i32> {
      %v = arith.constant 7 : i8
      memref.store %v, %arg[%x, %y] : memref<4x4xi8, 2 : i32>
      air.herd_terminator
    }
    return
  }
}

// -----
// memref.load is read-only — every PE may read the same slot, accepted
// regardless of iv-indexing.
module {
  func.func @memref_load_readonly() {
    %c4 = arith.constant 4 : index
    %a = memref.alloc() : memref<16xi8, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c4, %sy = %c4)
        args(%arg = %a) : memref<16xi8, 2 : i32> {
      %c0 = arith.constant 0 : index
      %0 = memref.load %arg[%c0] : memref<16xi8, 2 : i32>
      air.herd_terminator
    }
    return
  }
}

// -----
// vector.transfer_write with iv-indexed offset — accepted.
module {
  func.func @vector_transfer_write_iv_indexed() {
    %c4 = arith.constant 4 : index
    %a = memref.alloc() : memref<128x128xf32, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c4, %sy = %c4)
        args(%arg = %a) : memref<128x128xf32, 2 : i32> {
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %ox = arith.muli %x, %c16 : index
      %oy = arith.muli %y, %c16 : index
      %v = arith.constant dense<1.0> : vector<16x16xf32>
      vector.transfer_write %v, %arg[%ox, %oy] {in_bounds = [true, true]}
        : vector<16x16xf32>, memref<128x128xf32, 2 : i32>
      air.herd_terminator
    }
    return
  }
}

// -----
// Multi-IV joint partition where both launch IVs co-occur in one offset
// dimension; lex-packing condition holds.
//   lvx ext=2, coeff=64.  lvy ext=4, coeff=128.  static size=16.
//   sorted (64, 128): 64 >= 16 ✓; 128 >= 16 + 64*1 = 80 ✓.
module {
  func.func @multi_iv_joint_partition(%arg0: memref<2048xf32>) {
    %c4 = arith.constant 4 : index
    %c2 = arith.constant 2 : index
    air.launch (%lvx, %lvy) in (%lsx=%c2, %lsy=%c4) args(%la=%arg0) : memref<2048xf32> {
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %0 = arith.muli %lvx, %c64 : index
      %1 = arith.muli %lvy, %c128 : index
      %2 = arith.addi %0, %1 : index
      air.segment @seg args(%la_s=%la, %off_s=%2) : memref<2048xf32>, index {
        %c1_s = arith.constant 1 : index
        air.herd @herd0 tile(%tx, %ty) in (%hsx=%c1_s, %hsy=%c1_s)
            args(%la_h=%la_s, %off_h=%off_s) : memref<2048xf32>, index {
          %c1_h = arith.constant 1 : index
          %c16_h = arith.constant 16 : index
          %tile_out = memref.alloc() : memref<16xf32, 2>
          air.dma_memcpy_nd (%la_h[%off_h] [%c16_h] [%c1_h], %tile_out[] [] [])
            : (memref<2048xf32>, memref<16xf32, 2>)
          memref.dealloc %tile_out : memref<16xf32, 2>
          air.herd_terminator
        }
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----
// Inner-hierarchy IV span: launch operand whose terminal access is inside a
// nested herd, with offset = launch_iv*(tile*herd_extent) + herd_iv*tile.
// Both contribute and the launch_iv coefficient covers the herd_iv span.
//   launch ext=4, coeff=64. herd ext=4, herd_iv coeff=16. static size=16.
//   effective span = 16 + (4-1)*16 = 64. 64 >= 64 ✓.
module {
  func.func @inner_hierarchy_iv_span(%arg0: memref<512x512xf32>) {
    %c4 = arith.constant 4 : index
    air.launch (%lvx, %lvy) in (%lsx=%c4, %lsy=%c4) args(%la=%arg0) : memref<512x512xf32> {
      %c4_l = arith.constant 4 : index
      air.segment @seg args(%lvx_s=%lvx, %lvy_s=%lvy, %la_s=%la)
          : index, index, memref<512x512xf32> {
        %c4_s = arith.constant 4 : index
        %c64 = arith.constant 64 : index
        %loff_m = arith.muli %lvx_s, %c64 : index
        %loff_n = arith.muli %lvy_s, %c64 : index
        air.herd @herd0 tile(%tx, %ty) in (%hsx=%c4_s, %hsy=%c4_s)
            args(%loff_m_h=%loff_m, %loff_n_h=%loff_n, %la_h=%la_s)
            : index, index, memref<512x512xf32> {
          %c1_h = arith.constant 1 : index
          %c16_h = arith.constant 16 : index
          %c512_h = arith.constant 512 : index
          %tx_m = arith.muli %tx, %c16_h : index
          %ty_n = arith.muli %ty, %c16_h : index
          %off_m = arith.addi %loff_m_h, %tx_m : index
          %off_n = arith.addi %loff_n_h, %ty_n : index
          %tile_out = memref.alloc() : memref<16x16xf32, 2>
          air.dma_memcpy_nd
              (%la_h[%off_m, %off_n] [%c16_h, %c16_h] [%c512_h, %c1_h],
               %tile_out[] [] [])
              : (memref<512x512xf32>, memref<16x16xf32, 2>)
          memref.dealloc %tile_out : memref<16x16xf32, 2>
          air.herd_terminator
        }
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----
// scf.parallel inner-iv span: launch operand written inside an scf.parallel
// loop nested in the launch body, with offset = launch_iv*128 + scf_iv*32.
//   launch ext=4, coeff=128. scf_iv ext=4, coeff=32. static size=32.
//   effective span = 32 + (4-1)*32 = 128. 128 >= 128 ✓.
#map = affine_map<()[s0, s1] -> (s0 + s1 * 32)>
module {
  air.channel @ch_scf [1, 4]
  func.func @scf_parallel_inner_iv_span(%arg0: memref<512x512xf32>) {
    %c4 = arith.constant 4 : index
    air.launch (%lvx, %lvy) in (%lsx=%c4, %lsy=%c4) args(%la=%arg0) : memref<512x512xf32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4_l = arith.constant 4 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c512 = arith.constant 512 : index
      %1 = arith.muli %lvx, %c64 : index
      %2 = arith.muli %lvy, %c128 : index
      scf.parallel (%arg8) = (%c0) to (%c4_l) step (%c1) {
        %3 = affine.apply #map()[%2, %arg8]
        air.channel.get @ch_scf[%c0, %arg8]
            (%la[%1, %3] [%c64, %c32] [%c512, %c1])
            : (memref<512x512xf32>)
        scf.reduce
      }
      air.launch_terminator
    }
    return
  }
}

// -----
// air.shrinkage marker on memref.alloc — verifier trusts the shrink pass's
// per-PE replication promise even when the access pattern is opaque.
module {
  func.func private @opaque(memref<32x32xbf16, 2 : i32>)
  func.func @shrinkage_on_alloc() {
    %c2 = arith.constant 2 : index
    %a = memref.alloc() {air.shrinkage = true} : memref<32x32xbf16, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c2, %sy = %c2)
        args(%arg = %a) : memref<32x32xbf16, 2 : i32> {
      func.call @opaque(%arg) : (memref<32x32xbf16, 2 : i32>) -> ()
      air.herd_terminator
    }
    return
  }
}

// -----
// air.shrinkage on the wrapping air.execute (more durable across folding).
module {
  func.func private @opaque2(memref<32x32xbf16, 2 : i32>)
  func.func @shrinkage_on_execute() {
    %c2 = arith.constant 2 : index
    %tok, %a = air.execute -> (memref<32x32xbf16, 2 : i32>) {
      %0 = memref.alloc() {air.shrinkage = true} : memref<32x32xbf16, 2 : i32>
      air.execute_terminator %0 : memref<32x32xbf16, 2 : i32>
    }
    %h = air.herd @h0 async [%tok] tile (%x, %y) in (%sx = %c2, %sy = %c2)
        args(%arg = %a) : memref<32x32xbf16, 2 : i32> {
      func.call @opaque2(%arg) : (memref<32x32xbf16, 2 : i32>) -> ()
      air.herd_terminator
    }
    return
  }
}

// -----
// (R2) A GEMM output tile per launch instance, received as four column blocks
// of 64: rows 256 * %x + [0, 32), columns 256 * %y + [0, 256). Neither the
// dims (the block dim's stride 64 is inside the column dim's reach) nor the
// spans of addresses (32 rows long) are apart, but the elements are.
#map = affine_map<()[s0] -> (s0 * 256)>
module {
  air.channel @channel_0 [1, 1]
  func.func @r2_tile_in_column_blocks(%arg0: memref<2560x2304xbf16>) {
    %c10 = arith.constant 10 : index
    %c9 = arith.constant 9 : index
    air.launch (%x, %y) in (%sx = %c10, %sy = %c9) args(%out = %arg0) : memref<2560x2304xbf16> {
      %row = affine.apply #map()[%x]
      %col = affine.apply #map()[%y]
      air.channel.get @channel_0[] (%out[0, %row, 0, %col] [1, 32, 4, 64] [73728, 2304, 64, 1]) : (memref<2560x2304xbf16>)
    }
    return
  }
}

// -----
// A shared L1 buffer handed from one core to another through external
// kernels, in a loop whose trip count is only known at run time: core (0, 0)
// may write the scores (the kernel's last memref operand) and core (0, 1) may
// read them without writing them, so the cores may communicate through it.
module {
  func.func private @produce_scores(memref<512xbf16, 2 : i32>, memref<192xbf16, 2 : i32>, i32)
  func.func private @consume_scores(memref<192xbf16, 2 : i32>, memref<512xbf16, 2 : i32>, i32)
  func.func @opaque_handoff_runtime_trips(%len: i32) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %scores = memref.alloc() : memref<192xbf16, 2 : i32>
    air.herd @h tile (%x, %y) in (%sx = %c1, %sy = %c2) args(%s = %scores, %n = %len) : memref<192xbf16, 2 : i32>, i32 {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %trips = arith.index_cast %n : i32 to index
      %buf = memref.alloc() : memref<512xbf16, 2 : i32>
      %first = arith.cmpi eq, %y, %c0 : index
      scf.if %first {
        scf.for %i = %c0 to %trips step %c1_0 {
          func.call @produce_scores(%buf, %s, %n) : (memref<512xbf16, 2 : i32>, memref<192xbf16, 2 : i32>, i32) -> ()
        }
      } else {
        scf.for %i = %c0 to %trips step %c1_0 {
          func.call @consume_scores(%s, %buf, %n) : (memref<192xbf16, 2 : i32>, memref<512xbf16, 2 : i32>, i32) -> ()
        }
      }
      memref.dealloc %buf : memref<512xbf16, 2 : i32>
    }
    return
  }
}

// -----
// A packet assembled by two cores and sent by one: each core's kernel writes
// its row of the shared buffer, then core (0, 0) streams the packet out,
// reading the row core (0, 1) wrote. Core (0, 0)'s kernel may write every
// element but is not known to, so the read may see core (0, 1)'s row.
module {
  air.channel @out [1]
  func.func private @flush_row(memref<32xf32, 2 : i32>, memref<80xbf16, 2 : i32>, i32)
  func.func @opaque_rows_one_sender() {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %packet = memref.alloc() : memref<80xbf16, 2 : i32>
    air.herd @h tile (%x, %y) in (%sx = %c1, %sy = %c2) args(%p = %packet) : memref<80xbf16, 2 : i32> {
      %c0 = arith.constant 0 : index
      %acc = memref.alloc() : memref<32xf32, 2 : i32>
      %y_i32 = arith.index_cast %y : index to i32
      func.call @flush_row(%acc, %p, %y_i32) : (memref<32xf32, 2 : i32>, memref<80xbf16, 2 : i32>, i32) -> ()
      %lead = arith.cmpi eq, %y, %c0 : index
      scf.if %lead {
        air.channel.put @out[%c0] (%p[14] [66] [1]) : (memref<80xbf16, 2 : i32>)
      }
      memref.dealloc %acc : memref<32xf32, 2 : i32>
    }
    return
  }
}


// -----
// Scratch hoisted out of the herd: every core fills the whole buffer before
// reading it, so each core reads only what it wrote itself, and the buffer
// lowers to a copy per core.
module {
  func.func private @consume(memref<64xbf16, 2 : i32>, memref<64xbf16, 2 : i32>)
  func.func @scratch_filled_then_read() {
    %c2 = arith.constant 2 : index
    %a = memref.alloc() : memref<64xbf16, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c2, %sy = %c2)
        args(%arg = %a) : memref<64xbf16, 2 : i32> {
      %cst = arith.constant 0.000000e+00 : bf16
      %out = memref.alloc() : memref<64xbf16, 2 : i32>
      linalg.fill ins(%cst : bf16) outs(%arg : memref<64xbf16, 2 : i32>)
      func.call @consume(%arg, %out) : (memref<64xbf16, 2 : i32>, memref<64xbf16, 2 : i32>) -> ()
      memref.dealloc %out : memref<64xbf16, 2 : i32>
      air.herd_terminator
    }
    return
  }
}

// -----
// Scratch filled on every path: the first column of cores gets its tile from
// one channel and the others from another, each writing the whole buffer, then
// every core reads it.
#first_col = affine_set<()[s0] : (s0 == 0)>
module {
  air.channel @from_l2 [1, 2]
  air.channel @from_west [1, 2]
  func.func private @consume(memref<64xbf16, 2 : i32>, memref<64xbf16, 2 : i32>)
  func.func @scratch_filled_on_both_branches() {
    %c2 = arith.constant 2 : index
    %a = memref.alloc() : memref<64xbf16, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c2, %sy = %c2)
        args(%arg = %a) : memref<64xbf16, 2 : i32> {
      %out = memref.alloc() : memref<64xbf16, 2 : i32>
      affine.if #first_col()[%x] {
        air.channel.get @from_l2[%x, %y] (%arg[] [] []) : (memref<64xbf16, 2 : i32>)
      } else {
        air.channel.get @from_west[%x, %y] (%arg[] [] []) : (memref<64xbf16, 2 : i32>)
      }
      func.call @consume(%arg, %out) : (memref<64xbf16, 2 : i32>, memref<64xbf16, 2 : i32>) -> ()
      memref.dealloc %out : memref<64xbf16, 2 : i32>
      air.herd_terminator
    }
    return
  }
}

// -----
// The same packet, sent from loops whose trip counts are only known at run
// time, with a channel index derived from the outer loop. Neither changes
// which elements are read: the channel index is not part of the footprint,
// and the outer loop only decides how often the inner one runs.
module {
  air.channel @out [4]
  func.func private @flush_row(memref<32xf32, 2 : i32>, memref<80xbf16, 2 : i32>, i32)
  func.func @opaque_rows_one_sender_in_runtime_loops(%mode: i32) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %packet = memref.alloc() : memref<80xbf16, 2 : i32>
    air.herd @h tile (%x, %y) in (%sx = %c1, %sy = %c2) args(%p = %packet, %m = %mode) : memref<80xbf16, 2 : i32>, i32 {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      %c4 = arith.constant 4 : index
      %sel = arith.index_cast %m : i32 to index
      %outer = scf.index_switch %sel -> index
      case 0 {
        scf.yield %c1_0 : index
      }
      default {
        scf.yield %c4 : index
      }
      %acc = memref.alloc() : memref<32xf32, 2 : i32>
      scf.for %i = %c0 to %outer step %c1_0 {
        %inner = scf.index_switch %i -> index
        case 0 {
          scf.yield %c3 : index
        }
        default {
          scf.yield %c1_0 : index
        }
        scf.for %j = %c0 to %inner step %c1_0 {
          %y_i32 = arith.index_cast %y : index to i32
          func.call @flush_row(%acc, %p, %y_i32) : (memref<32xf32, 2 : i32>, memref<80xbf16, 2 : i32>, i32) -> ()
          %lead = arith.cmpi eq, %y, %c0 : index
          scf.if %lead {
            %k = arith.subi %inner, %c1_0 : index
            air.channel.put @out[%k] (%p[14] [66] [1]) : (memref<80xbf16, 2 : i32>)
          }
        }
      }
      memref.dealloc %acc : memref<32xf32, 2 : i32>
    }
    return
  }
}

// -----
// Scratch filled by an asynchronous receive that the read waits on.
module {
  air.channel @tile [2, 2]
  func.func private @consume(memref<64xbf16, 2 : i32>, memref<64xbf16, 2 : i32>)
  func.func @scratch_read_waits() {
    %c2 = arith.constant 2 : index
    %a = memref.alloc() : memref<64xbf16, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c2, %sy = %c2)
        args(%arg = %a) : memref<64xbf16, 2 : i32> {
      %out = memref.alloc() : memref<64xbf16, 2 : i32>
      %t = air.channel.get async @tile[%x, %y] (%arg[] [] []) : (memref<64xbf16, 2 : i32>)
      %e = air.execute [%t] {
        func.call @consume(%arg, %out) : (memref<64xbf16, 2 : i32>, memref<64xbf16, 2 : i32>) -> ()
      }
      memref.dealloc %out : memref<64xbf16, 2 : i32>
      air.herd_terminator
    }
    return
  }
}

// -----
// Scratch filled tile by tile: a loop nest with known bounds writes every
// element before the buffer is read.
module {
  func.func private @consume(memref<4x16xbf16, 2 : i32>, memref<64xbf16, 2 : i32>)
  func.func @scratch_filled_by_loop_nest() {
    %c2 = arith.constant 2 : index
    %a = memref.alloc() : memref<4x16xbf16, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c2, %sy = %c2)
        args(%arg = %a) : memref<4x16xbf16, 2 : i32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      %cst = arith.constant 1.000000e+00 : bf16
      %v = vector.broadcast %cst : bf16 to vector<1x4xbf16>
      %out = memref.alloc() : memref<64xbf16, 2 : i32>
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %j = %c0 to %c16 step %c4 {
          vector.transfer_write %v, %arg[%i, %j] {in_bounds = [true, true]} : vector<1x4xbf16>, memref<4x16xbf16, 2 : i32>
        }
      }
      func.call @consume(%arg, %out) : (memref<4x16xbf16, 2 : i32>, memref<64xbf16, 2 : i32>) -> ()
      memref.dealloc %out : memref<64xbf16, 2 : i32>
      air.herd_terminator
    }
    return
  }
}

// -----
// Scratch filled tile by tile from another buffer each core receives, read
// through transfers that transpose and broadcast it: each lane of such a
// transfer is one element of the buffer, so the reads are known as well.
module {
  air.channel @in [2, 2]
  func.func private @consume(memref<4x16xbf16, 2 : i32>, memref<64xbf16, 2 : i32>)
  func.func @scratch_filled_through_permuted_reads() {
    %c2 = arith.constant 2 : index
    %a = memref.alloc() : memref<4x16xbf16, 2 : i32>
    %b = memref.alloc() : memref<16x4xbf16, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c2, %sy = %c2)
        args(%arg = %a, %in = %b) : memref<4x16xbf16, 2 : i32>, memref<16x4xbf16, 2 : i32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      %pad = arith.constant 0.000000e+00 : bf16
      %out = memref.alloc() : memref<64xbf16, 2 : i32>
      air.channel.get @in[%x, %y] (%in[] [] []) : (memref<16x4xbf16, 2 : i32>)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %j = %c0 to %c16 step %c4 {
          %t = vector.transfer_read %in[%j, %i], %pad {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>} : memref<16x4xbf16, 2 : i32>, vector<1x4xbf16>
          %s = vector.transfer_read %in[%j, %i], %pad {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (0, d0)>} : memref<16x4xbf16, 2 : i32>, vector<1x4xbf16>
          %v = arith.addf %t, %s : vector<1x4xbf16>
          vector.transfer_write %v, %arg[%i, %j] {in_bounds = [true, true]} : vector<1x4xbf16>, memref<4x16xbf16, 2 : i32>
        }
      }
      func.call @consume(%arg, %out) : (memref<4x16xbf16, 2 : i32>, memref<64xbf16, 2 : i32>) -> ()
      memref.dealloc %out : memref<64xbf16, 2 : i32>
      air.herd_terminator
    }
    return
  }
}

// -----
// Scratch filled tile by tile at indices linearized from a loop's: the
// elements each tile writes are known.
module {
  func.func private @consume(memref<4x16xbf16, 2 : i32>, memref<64xbf16, 2 : i32>)
  func.func @scratch_filled_at_linearized_indices() {
    %c2 = arith.constant 2 : index
    %a = memref.alloc() : memref<4x16xbf16, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c2, %sy = %c2)
        args(%arg = %a) : memref<4x16xbf16, 2 : i32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %cst = arith.constant 1.000000e+00 : bf16
      %v = vector.broadcast %cst : bf16 to vector<1x4xbf16>
      %out = memref.alloc() : memref<64xbf16, 2 : i32>
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %j = %c0 to %c4 step %c1 {
          %col = affine.linearize_index disjoint [%j, %c0] by (4, 4) : index
          vector.transfer_write %v, %arg[%i, %col] {in_bounds = [true, true]} : vector<1x4xbf16>, memref<4x16xbf16, 2 : i32>
        }
      }
      func.call @consume(%arg, %out) : (memref<4x16xbf16, 2 : i32>, memref<64xbf16, 2 : i32>) -> ()
      memref.dealloc %out : memref<64xbf16, 2 : i32>
      air.herd_terminator
    }
    return
  }
}

// -----
// The same with the basis leaving out the outer bound, and a transposed write
// whose lanes run down a column filling the rest of the rows.
module {
  func.func private @consume(memref<8x16xbf16, 2 : i32>, memref<128xbf16, 2 : i32>)
  func.func @scratch_filled_at_linearized_indices_no_outer_bound() {
    %c2 = arith.constant 2 : index
    %a = memref.alloc() : memref<8x16xbf16, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c2, %sy = %c2)
        args(%arg = %a) : memref<8x16xbf16, 2 : i32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      %cst = arith.constant 1.000000e+00 : bf16
      %v = vector.broadcast %cst : bf16 to vector<1x4xbf16>
      %out = memref.alloc() : memref<128xbf16, 2 : i32>
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %j = %c0 to %c4 step %c1 {
          %col = affine.linearize_index [%j, %c0] by (4) : index
          vector.transfer_write %v, %arg[%i, %col] {in_bounds = [true, true]} : vector<1x4xbf16>, memref<8x16xbf16, 2 : i32>
        }
      }
      scf.for %j = %c0 to %c16 step %c1 {
        vector.transfer_write %v, %arg[%c4, %j] {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>} : vector<1x4xbf16>, memref<8x16xbf16, 2 : i32>
      }
      func.call @consume(%arg, %out) : (memref<8x16xbf16, 2 : i32>, memref<128xbf16, 2 : i32>) -> ()
      memref.dealloc %out : memref<128xbf16, 2 : i32>
      air.herd_terminator
    }
    return
  }
}

// -----
// The same with the received buffer read through a broadcast that adds a
// dim: each lane is still one element of it.
module {
  air.channel @in [2, 2]
  func.func private @consume(memref<4x16xbf16, 2 : i32>, memref<64xbf16, 2 : i32>)
  func.func @scratch_filled_through_rank_broadcast() {
    %c2 = arith.constant 2 : index
    %a = memref.alloc() : memref<4x16xbf16, 2 : i32>
    %b = memref.alloc() : memref<16xbf16, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c2, %sy = %c2)
        args(%arg = %a, %in = %b) : memref<4x16xbf16, 2 : i32>, memref<16xbf16, 2 : i32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      %pad = arith.constant 0.000000e+00 : bf16
      %out = memref.alloc() : memref<64xbf16, 2 : i32>
      air.channel.get @in[%x, %y] (%in[] [] []) : (memref<16xbf16, 2 : i32>)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %j = %c0 to %c16 step %c4 {
          %t = vector.transfer_read %in[%j], %pad {in_bounds = [true, true], permutation_map = affine_map<(d0) -> (0, d0)>} : memref<16xbf16, 2 : i32>, vector<1x4xbf16>
          vector.transfer_write %t, %arg[%i, %j] {in_bounds = [true, true]} : vector<1x4xbf16>, memref<4x16xbf16, 2 : i32>
        }
      }
      func.call @consume(%arg, %out) : (memref<4x16xbf16, 2 : i32>, memref<64xbf16, 2 : i32>) -> ()
      memref.dealloc %out : memref<64xbf16, 2 : i32>
      air.herd_terminator
    }
    return
  }
}

// -----
// Each core uses only the first quarter of the buffer: it receives into that
// region and sends the same region out, so it reads only what it wrote.
module {
  air.channel @in [2, 2]
  air.channel @out [2, 2]
  func.func @scratch_region_written_then_read() {
    %c2 = arith.constant 2 : index
    %a = memref.alloc() : memref<16x16xi32, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %c2, %sy = %c2)
        args(%arg = %a) : memref<16x16xi32, 2 : i32> {
      air.channel.get @in[%x, %y] (%arg[0, 0] [8, 8] [16, 1]) : (memref<16x16xi32, 2 : i32>)
      air.channel.put @out[%x, %y] (%arg[0, 0] [8, 8] [16, 1]) : (memref<16x16xi32, 2 : i32>)
      air.herd_terminator
    }
    return
  }
}

// -----
// Two herds take the same L1 buffer: the cores of the first write it through
// a kernel, and the second herd reads it. It is one buffer the herds share.
module {
  func.func private @produce(memref<2048xi8, 2 : i32>, i32)
  func.func private @consume(memref<2048xi8, 2 : i32>)
  func.func @buffer_shared_by_two_herds() {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %a = memref.alloc() : memref<2048xi8, 2 : i32>
    air.herd @producer tile (%x, %y) in (%sx = %c1, %sy = %c2) args(%arg = %a) : memref<2048xi8, 2 : i32> {
      %y_i32 = arith.index_cast %y : index to i32
      func.call @produce(%arg, %y_i32) : (memref<2048xi8, 2 : i32>, i32) -> ()
    }
    air.herd @consumer tile (%x, %y) in (%sx = %c1, %sy = %c1) args(%arg = %a) : memref<2048xi8, 2 : i32> {
      func.call @consume(%arg) : (memref<2048xi8, 2 : i32>) -> ()
    }
    return
  }
}

// -----
// Scratch whose stretches would cross those of x, as in negative.mlir's
// @scratch_crossing_windows, but x is marked air.shrinkage and already a copy
// per core: y is scratch each core owns.
module {
  air.channel @c0 [1, 1]
  air.channel @c1 [1, 1]
  func.func @scratch_crossing_shrunk_partner() {
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %x = memref.alloc() {air.shrinkage = true} : memref<8xi32, 2 : i32>
    %y = memref.alloc() : memref<4xi32, 2 : i32>
    air.herd tile (%tx, %ty) in (%sx = %c2, %sy = %c1)
        args(%bx = %x, %by = %y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
      %k0 = arith.constant 0 : index
      %k1 = arith.constant 1 : index
      %t = memref.alloc() : memref<1xi32, 2 : i32>
      %o = memref.alloc() : memref<2xi32, 2 : i32>
      %v = arith.index_cast %tx : index to i32
      %first = arith.cmpi eq, %tx, %k0 : index
      scf.if %first {
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        air.channel.put @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
        air.channel.get @c1[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
        memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
        memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
      } else {
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        air.channel.put @c1[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        %a = memref.load %by[%k0] : memref<4xi32, 2 : i32>
        air.channel.get @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %b = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
        memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
        memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
      }
    }
    return
  }
}

// -----
// Each instance writes elements 0, 5 and 10 past its start, and the next
// instance starts 7 later, between them: the spans overlap, the elements do not.
module {
  air.channel @channel_0 [1, 1]
  func.func @strided_footprints_interleave(%arg0: memref<64xbf16>) {
    %c2 = arith.constant 2 : index
    air.launch (%x) in (%sx = %c2) args(%out = %arg0) : memref<64xbf16> {
      air.channel.get @channel_0[] (%out[%x, 0] [1, 3] [7, 5]) : (memref<64xbf16>)
    }
    return
  }
}
