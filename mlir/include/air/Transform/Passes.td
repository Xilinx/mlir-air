//===- Passes.td -------------------------------------------*- tablegen -*-===//
//
// Copyright (C) 2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef AIR_TRANSFORM_PASSES
#define AIR_TRANSFORM_PASSES

include "mlir/Pass/PassBase.td"

def AffineLoopOptPass : Pass<"affine-loop-opt", "func::FuncOp"> {
  let summary = "Affine loop transformations";
  let constructor = "xilinx::air::createAffineLoopOptPass()";
  let options = [
    ListOption<"clTileSizes", "affine-opt-tile-sizes", "unsigned",
               "Affine loop tiling sizes",
               "llvm::cl::ZeroOrMore">,
    ListOption<"clCopyDepths", "affine-opt-copy-depths", "unsigned",
               "Affine loop data copy loop depths",
               "llvm::cl::ZeroOrMore">,
    Option<"clFastSpace", "affine-opt-copy-fast-space", "unsigned", /*default=*/"1",
           "Fast memory space to use for affine data copy">,
    Option<"clSlowSpace", "affine-opt-copy-slow-space", "unsigned", 
            /*default=*/"0",
            "slow memory space to use for affine data copy">,
    Option<"clSeparate", "affine-opt-tile-separate", "bool", /*default=*/"false",
            "Affine loop tiling separates full and partial tiles">,
    Option<"clAffineOptLabel", "aaffine-opt-label", "std::string", /*default=*/"",
            "Transform loops with the given label">,
    Option<"clAffineOptPostLabel", "affine-opt-post-label", "std::string", /*default=*/"",
            "Label to apply to transformed loop nest">,
  ];
}

def AIRHerdPlacementPass : Pass<"air-place-herds", "ModuleOp"> {
  let summary = "Places herds onto a segment.";
  let constructor = "xilinx::air::createAIRHerdPlacementPass()";

  let options = [
    Option<"clNumRows", "num-rows", "int", /*default=*/"8",
           "Number of rows of AIE tiles in a segment">,
    Option<"clNumCols", "num-cols", "int", /*default=*/"10",
           "Number of columns of AIE tiles in a segment">,
    Option<"clAnchorPointRow", "row-anchor", "int", /*default=*/"0",
           "Anchoring row number of segments">,
    Option<"clAnchorPointCol", "col-anchor", "int", /*default=*/"0",
           "Anchoring column number of segments">
  ];

  let description = [{
    This pass performs placement of air herds onto a segment with a 
    specific number of rows and columns. Assumes segment
    size (provided with an anchor point) will fit on physical board 
    dimensions. The placement starts at the bottom left of the segment 
    and tries to place the largest herd as it moves to the right side of 
    the row. If it can't place the largest herd remaining in a given tile, 
    it will try again with smaller and smaller herds. 

    Example with grid size set to 8 rows and 10 columns:

    `-air-place-herds"num-rows=8 num-cols=10 row-anchor=0 col-anchor=0"`

  Input: 
    ```mlir 
    #map0 = affine_map<()[s0] -> (s0 * 64)>
    #map1 = affine_map<()[s0] -> (s0 * 512)>
    #map2 = affine_map<()[s0] -> (s0 * 32)>
    module attributes {torch.debug_module_name = "mmult"} {
      func.func @forward(%arg0: memref<24576x1024xbf16>, %arg1: memref<1024x1024xbf16>) -> memref<24576x1024xbf16> {
        %c16 = arith.constant 16 : index
        %c48 = arith.constant 48 : index
        %cst = arith.constant 0.000000e+00 : bf16
        %0 = memref.alloc() {alignment = 128 : i64} : memref<24576x1024xbf16>
        linalg.fill ins(%cst : bf16) outs(%0 : memref<24576x1024xbf16>)
        %1 = memref.alloc() {alignment = 128 : i64} : memref<24576x1024xbf16>
        memref.copy %0, %1 : memref<24576x1024xbf16> to memref<24576x1024xbf16>
        %2 = memref.alloc() {alignment = 128 : i64} : memref<24576x1024xbf16>
        air.launch @launch_0 (%arg2, %arg3) in (%arg4=%c48, %arg5=%c16) args(%arg6=%arg0, %arg7=%arg1, %arg8=%1, %arg9=%2) : memref<24576x1024xbf16>, memref<1024x1024xbf16>, memref<24576x1024xbf16>, memref<24576x1024xbf16> attributes {resource_type = "vckxyz", size_x = 6 : i64, size_y = 2 : i64} {
          air.segment @segment_0  args(%arg10=%arg2, %arg11=%arg3, %arg12=%arg4, %arg13=%arg5, %arg14=%arg6, %arg15=%arg7, %arg16=%arg8, %arg17=%arg9) : index, index, index, index, memref<24576x1024xbf16>, memref<1024x1024xbf16>, memref<24576x1024xbf16>, memref<24576x1024xbf16> attributes {resource_type = "vckxyz", size_x = 3 : i64, size_y = 2 : i64} {
            %c1 = arith.constant 1 : index
            %c2 = arith.constant 2 : index
            %c0 = arith.constant 0 : index
            %c1024 = arith.constant 1024 : index
            %c64 = arith.constant 64 : index
            %3 = affine.apply #map0()[%arg11]
            %4 = affine.apply #map1()[%arg10]
            scf.for %arg18 = %c0 to %c1024 step %c64 {
              %12 = memref.alloc() : memref<64x64xbf16, 1>
              %13 = memref.alloc() : memref<64x64xbf16, 1>
              %14 = memref.alloc() : memref<64x64xbf16, 1>
              air.dma_memcpy_nd (%12[] [] [], %arg14[%4, %arg18] [%c64, %c64] [%c1024, %c1]) {id = 1 : i32} : (memref<64x64xbf16, 1>, memref<24576x1024xbf16>)
              air.dma_memcpy_nd (%13[] [] [], %arg15[%arg18, %3] [%c64, %c64] [%c1024, %c1]) {id = 2 : i32} : (memref<64x64xbf16, 1>, memref<1024x1024xbf16>)
              air.dma_memcpy_nd (%14[] [] [], %arg16[%4, %3] [%c64, %c64] [%c1024, %c1]) {id = 3 : i32} : (memref<64x64xbf16, 1>, memref<24576x1024xbf16>)
              air.herd @matmul_herd_0  tile (%arg19, %arg20) in (%arg21=%c2, %arg22=%c2) args(%arg23=%12, %arg24=%13, %arg25=%14) : memref<64x64xbf16, 1>, memref<64x64xbf16, 1>, memref<64x64xbf16, 1> {
                %c1_0 = arith.constant 1 : index
                %c0_1 = arith.constant 0 : index
                %c64_2 = arith.constant 64 : index
                %c32 = arith.constant 32 : index
                %15 = affine.apply #map2()[%arg19]
                %16 = affine.apply #map2()[%arg20]
                scf.for %arg26 = %c0_1 to %c64_2 step %c32 {
                  %17 = memref.alloc() : memref<32x32xbf16, 2>
                  %18 = memref.alloc() : memref<32x32xbf16, 2>
                  %19 = memref.alloc() : memref<32x32xbf16, 2>
                  air.dma_memcpy_nd (%17[] [] [], %arg23[%15, %arg26] [%c32, %c32] [%c64_2, %c1_0]) {id = 4 : i32} : (memref<32x32xbf16, 2>, memref<64x64xbf16, 1>)
                  air.dma_memcpy_nd (%18[] [] [], %arg24[%arg26, %16] [%c32, %c32] [%c64_2, %c1_0]) {id = 5 : i32} : (memref<32x32xbf16, 2>, memref<64x64xbf16, 1>)
                  air.dma_memcpy_nd (%19[] [] [], %arg25[%15, %16] [%c32, %c32] [%c64_2, %c1_0]) {id = 6 : i32} : (memref<32x32xbf16, 2>, memref<64x64xbf16, 1>)
                  linalg.matmul ins(%17, %18 : memref<32x32xbf16, 2>, memref<32x32xbf16, 2>) outs(%19 : memref<32x32xbf16, 2>)
                  air.dma_memcpy_nd (%arg25[%15, %16] [%c32, %c32] [%c64_2, %c1_0], %19[] [] []) {id = 7 : i32} : (memref<64x64xbf16, 1>, memref<32x32xbf16, 2>)
                  memref.dealloc %17 : memref<32x32xbf16, 2>
                  memref.dealloc %18 : memref<32x32xbf16, 2>
                  memref.dealloc %19 : memref<32x32xbf16, 2>
                }
                air.herd_terminator
              }
              air.dma_memcpy_nd (%arg16[%4, %3] [%c64, %c64] [%c1024, %c1], %14[] [] []) {id = 8 : i32} : (memref<24576x1024xbf16>, memref<64x64xbf16, 1>)
              memref.dealloc %12 : memref<64x64xbf16, 1>
              memref.dealloc %13 : memref<64x64xbf16, 1>
              memref.dealloc %14 : memref<64x64xbf16, 1>
            }
            air.segment_terminator
          }
          air.launch_terminator
        }
        return %2 : memref<24576x1024xbf16>
      }
    }
    ```
  output:
    ```mlir
    ....
    air.herd @matmul_herd_0  tile (%arg19, %arg20) in (%arg21=%c2, %arg22=%c2) args(%arg23=%12, %arg24=%13, %arg25=%14) : memref<64x64xbf16, 1>, memref<64x64xbf16, 1>, memref<64x64xbf16, 1> attributes {x_loc = 0 : i64, y_loc = 7: i64} {
    ...
    ```
  }];
}

def AIRTransformInterpreterPass : Pass<"air-transform", "ModuleOp"> {
  let summary = "Transform IR with transform dialect";
  let constructor = "xilinx::air::createAIRTransformInterpreterPass()";
  let options = [
    Option<"clTransformFileName", "filename", "std::string",
            /*default=*/"", "Transform Dialect filename">
  ];
}

def AIRresolveTensorOpOperandConflictsWithNewTensors : Pass<"air-resolve-tensor-opoperand-conflicts", "ModuleOp"> {
  let summary = "Resolve tensor OpOperands leading to explicit reuse of a buffer for both reading and writing data";
  let constructor = "xilinx::air::createAIRresolveTensorOpOperandConflictsWithNewTensors()";
  let description = [{
    This pass resolves tensor OpOperands which use the same Value for both reads 
    and writes, leading to explicit reuse of a buffer for both reading and 
    writing data. This buffer reuse could lead to L2 data movement deadlock 
    arising from shared use of an L2 buffer by multiple dataflows.

    This pass calls the bufferization::AnalysisState for buffer read-write 
    analysis. It also calls bufferization::allocateTensorForShapedValue to
    allocate new buffers.
  }];
}

def AIRLinalgCodegen : Pass<"air-linalg-codegen", "ModuleOp"> {
  let summary = "AIR codegen strategies for linalg";
  let constructor = "xilinx::air::createAIRLinalgCodegenPass()";
  let description = [{
    This pass implements some tiling strategies for linalg ops targeting AIR
    dialect.
  }];
  let options = [
    ListOption<"clHerdSize", "herd-size", "unsigned",
               "Herd size to target", "llvm::cl::ZeroOrMore">,
    ListOption<"clL1TileSize", "l1-tile-size", "unsigned",
               "Tile factors to pass to L1 tiling",
               "llvm::cl::ZeroOrMore">,
    ListOption<"clL2TileSize", "l2-tile-size", "unsigned",
               "Tile factors to pass to L2 tiling",
               "llvm::cl::ZeroOrMore">,
    ListOption<"clL1TileInterchange", "l1-tile-permute", "unsigned",
               "Tile permute vector to pass to L1 tiling",
               "llvm::cl::ZeroOrMore">,
    ListOption<"clL2TileInterchange", "l2-tile-permute", "unsigned",
               "Tile permute vector to pass to L2 tiling",
               "llvm::cl::ZeroOrMore">,
    ListOption<"clL1OperandsToPromote", "l1-promote-operands", "unsigned",
               "Indices of subviews to promote",
               "llvm::cl::ZeroOrMore">,
    ListOption<"clL2OperandsToPromote", "l2-promote-operands", "unsigned",
               "Indices of subviews to promote",
               "llvm::cl::ZeroOrMore">,
    Option<"clL1Promote", "l1-promote", "bool", "true",
           "Promote tiles to L1 memory">,
    Option<"clL2Promote", "l2-promote", "bool", "true",
           "Promote tiles to L2 memory">,
    Option<"clL1MaxSize", "l1-size", "unsigned", "32768",
           "L1 allocation limit in bytes">,
    Option<"clL2MaxSize", "l2-size", "unsigned", "0",
           "L2 allocation limit in bytes">,
    Option<"clInputFilter", "input-filter", "std::string",
            /*default=*/"",
            "Input filter for linalg transformations">,
    Option<"clLinalgCodegenTestPatterns", "test-patterns", "bool",
            "false", "test patterns">

  ];
}

def AIRLinalgOpStats : Pass<"air-linalg-op-stats", "ModuleOp"> {
  let summary = "AIR linalg operation statistics";
  let constructor = "xilinx::air::createAIRLinalgOpStatsPass()";
  let description = [{
  }];
}

def AIRDependency : Pass<"air-dependency", "ModuleOp"> {
  let summary = "AIR dependency analysis";
  let constructor = "xilinx::air::createAIRDependencyPass()";
  let description = [{
    Makes line-by-line AIR code async. Each transfer (`air.dma_memcpy_nd`,
    `air.channel.put`, `air.channel.get`) and hierarchy op becomes async, and
    each other op that accesses memory (`memref.alloc`, a linalg op, a
    `func.call`, ...) is wrapped in an `air.execute`. Each of them depends on:

    - the earlier ops it conflicts with: two accesses conflict if they may
      touch a common element and one of them writes it. Accesses come from
      the ops' memory effects; whether two accesses overlap is decided with
      alias analysis and the bounds of their access patterns;
    - the `air.execute` ops whose results it uses;
    - for a channel endpoint, the earlier endpoints in the same direction that
      may be on the same sub-channel.

    A put and a get that are the two ends of one transfer are not ordered by
    a memory conflict between them. A put and a get on one buffer are
    rejected when the pass cannot place their transfer, or when the transfer
    writes an element before the put reads it: that needs a copy of the put's
    source.

    Loops and branches (`scf.for`, `scf.parallel`, `scf.if`, `affine.if`,
    `scf.index_switch`) are processed op by op, so a dependency is placed on
    the conflicting op inside them. An `scf.for` carries a token across its
    iterations; an op in it that conflicts with an access of an earlier
    iteration depends on that token. The dependencies of a loop body on ops
    before the loop go through the loop's initial token. The body of a
    hierarchy op is ordered on its own.

    An op already async in the input keeps its dependencies. It is ordered
    against the ops the pass makes async, but not against other ops async in
    the input: those are ordered only by the tokens the input gives them. An op that is not async and uses an `air.execute`'s
    result waits for that execute with a blocking `air.wait_all`.

    The pass assumes that the memref arguments of a function do not alias,
    that a `func.call` accesses only its memref operands, and that an op
    without known memory effects accesses only its memref operands and
    results.

    Example:

    Input:

    ```mlir
    air.channel @in [1, 1]
    func.func private @add(memref<64xi32, 2>, memref<64xi32, 2>)
    func.func @f() {
      %c1 = arith.constant 1 : index
      air.herd @h tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
        %c0 = arith.constant 0 : index
        %c4 = arith.constant 4 : index
        %c1_0 = arith.constant 1 : index
        %acc = memref.alloc() : memref<64xi32, 2>
        scf.for %i = %c0 to %c4 step %c1_0 {
          %buf = memref.alloc() : memref<64xi32, 2>
          air.channel.get @in[%tx, %ty] (%buf[] [] []) : (memref<64xi32, 2>)
          func.call @add(%buf, %acc) : (memref<64xi32, 2>, memref<64xi32, 2>) -> ()
          memref.dealloc %buf : memref<64xi32, 2>
        }
        memref.dealloc %acc : memref<64xi32, 2>
      }
      return
    }
    ```

    Output:

    ```mlir
    func.func @f() {
      %c1 = arith.constant 1 : index
      %0 = air.herd @h async tile (%arg0, %arg1) in (%arg2=%c1, %arg3=%c1) attributes {id = 1 : i32} {
        %c0 = arith.constant 0 : index
        %c4 = arith.constant 4 : index
        %c1_0 = arith.constant 1 : index
        %async_token, %results = air.execute -> (memref<64xi32, 2>) {
          %alloc = memref.alloc() : memref<64xi32, 2>
          air.execute_terminator %alloc : memref<64xi32, 2>
        } {id = 1 : i32}
        %1 = air.wait_all async [%async_token] {id = 1 : i32}
        %2 = scf.for %arg4 = %c0 to %c4 step %c1_0 iter_args(%arg5 = %1) -> (!air.async.token) {
          %async_token_2, %results_3 = air.execute -> (memref<64xi32, 2>) {
            %alloc = memref.alloc() : memref<64xi32, 2>
            air.execute_terminator %alloc : memref<64xi32, 2>
          } {id = 2 : i32}
          %3 = air.channel.get async [%arg5, %async_token_2] @in[%arg0, %arg1] (%results_3[] [] []) {id = 1 : i32} : (memref<64xi32, 2>)
          %async_token_4 = air.execute [%3] {
            func.call @add(%results_3, %results) : (memref<64xi32, 2>, memref<64xi32, 2>) -> ()
          } {id = 3 : i32}
          %async_token_5 = air.execute [%async_token_4] {
            memref.dealloc %results_3 : memref<64xi32, 2>
          } {id = 4 : i32}
          %4 = air.wait_all async [%async_token_4] {id = 2 : i32}
          scf.yield %4 : !air.async.token
        }
        %async_token_1 = air.execute [%2] {
          memref.dealloc %results : memref<64xi32, 2>
        } {id = 5 : i32}
      }
      return
    }
    ```
  }];
}

def AIRHoistDmaInAccumPattern: Pass<"air-hoist-dma-in-accum-pattern", "ModuleOp"> {
  let summary = "Hoist pairs of DMA ops out of for loop based on dependency graph";
  let constructor = "xilinx::air::createAIRHoistDmaInAccumPattern()";
  let description = [{
    This pass detects redundant DMA operations in scf.for loops based on AIR event
    dependency generated by -air-dependency pass, and optimize the for loop's
    performance by hoisting them out of for loop's body.
  }];
}

def AIRBroadcastDetection: Pass<"air-broadcast-detection", "ModuleOp"> {
  let summary = "Detect DMA broadcast opportunities";
  let constructor = "xilinx::air::createAIRBroadcastDetection()";
  let description = [{
    For each DMA inside an `air.herd` that reads or writes L1, traces which
    loop induction variables its source and destination offsets, sizes and
    strides, and any enclosing `scf.if` or `affine.if` conditions, depend on.
    A DMA that does not vary along some dimensions of the herd moves the same
    data to every core along them, and is annotated with a `broadcast_pattern`
    affine set describing its recipients.
  }];
}

def AIRAnnotateFrontAndBackOpsInForPattern: Pass<"air-annotate-front-and-back-ops-in-for-pattern", "ModuleOp"> {
  let summary = "Annotates ops in for loop body which are at the front and back of the body's dependency graph";
  let constructor = "xilinx::air::createAIRAnnotateFrontAndBackOpsInForPattern()";
  let description = [{
    This pass analyzes the loop body of an asynchronous for loop and annotates the 
    asynchronous operations which are located at the front and back of the loop
    body's dependency tree. This pass is used in the ping-pong pattern transformation 
    to detect the insertion and exit points in data producer and consumer sub-trees.
  }];
}

def AIRHoistMemallocInForPattern: Pass<"air-hoist-alloc-in-for-pattern", "ModuleOp"> {
  let summary = "Hoist pairs of alloc and dealloc ops out of for loop";
  let constructor = "xilinx::air::createAIRHoistMemallocInForPattern()";
  let description = [{
    This pass hoists pairs of `alloc` and `dealloc` ops out of a for loop body, to 
    represent the static allocation of memories. This pass is used in the ping-pong
    pattern transformation to identify and isolate the statically allocated ping and 
    pong buffers.
  }];
}

def AIRUnrollLoopForPipeliningPattern: Pass<"air-unroll-loop-for-pipelining-pattern", "ModuleOp"> {
  let summary = "Unroll loop by an integer factor";
  let constructor = "xilinx::air::createAIRUnrollLoopForPipeliningPattern()";
  let description = [{
    This pass unrolls a loop by an integer factor. This pass is used in the ping-pong
    pattern transformation to unroll a scf.for loop by 2 to ensure explicit
    representation of ping and pong processes, respectively.
  }];
}

def AIRConstructPingPongDependencyPattern: Pass<"air-construct-ping-pong-dependency-pattern", "ModuleOp"> {
  let summary = "Transform an scf.for loop into ping-pong pattern";
  let constructor = "xilinx::air::createAIRConstructPingPongDependencyPattern()";
  let description = [{
    This pass transform an `scf.for` loop into ping-pong pattern, by constructing 
    dependency edges to connect explicitly unrolled and annotated data producer and 
    consumer processes for ping and pong buffers, respectively. The dependency edges,
    being yielded across loop iterations, directly represent a compute scheduling 
    scheme which leads to concurrency between communication and compute in the form of 
    ping-pong buffering.
  }];
}

def AIRHoistOpsNotUsingPingPongPattern: Pass<"air-hoist-ops-not-using-ping-pong", "ModuleOp"> {
  let summary = "Hoists ops which are not direct users of the target memref";
  let constructor = "xilinx::air::createAIRHoistOpsNotUsingPingPongPattern()";
  let description = [{
    This pass isolates an `scf.for` loop in preparation for ping-pong transformation,
    by identifying child operations which are not direct consumers or producers of the 
    memref targetted for ping-pong buffering, and hoisting said operations out of the
    scf.for loop.
  }];
}

def AIRPingPongTransformationPattern: Pass<"air-ping-pong-transform", "ModuleOp"> {
  let summary = "Lower to pipelining pattern";
  let constructor = "xilinx::air::createAIRPingPongTransformationPattern()";
  let description = [{
    This pass lowers to pipelining pattern. This pass looks for the target ping and 
    pong buffers, and a surrounding scf.for loop, to construct explicit dependency 
    edges which represent a ping-pong buffering scheduling.
  }];
  let options = [
    Option<"clOmitMemorySpace", "omit-memory-space", "std::string", /*default=*/"\"\"",
            "Omit ping-pong transformation for the specified memory space. Supported values: '', 'L1', 'L2'. Empty string means apply ping-pong to all memory levels (default).">
  ];
}

def AIRLabelScfForLoopForPingPongPattern: Pass<"air-label-scf-for-to-ping-pong", "ModuleOp"> {
  let summary = "Label all candidate scf.for loops for ping-pong transformation";
  let constructor = "xilinx::air::createAIRLabelScfForLoopForPingPongPattern()";
  let description = [{
    This pass labels all scf.for loops which contain air.execute event of memref.alloc,
    which is a direct child op of said scf.for, as candidate loop for ping-pong
    transformation. The label includes an attribute added to the child memref.alloc ops
    for subsequent hoisting, and an attribute added to the scf.for with an unroll factor.
  }];
  let options = [
    Option<"clOmitMemorySpace", "omit-memory-space", "std::string", /*default=*/"\"\"",
            "Omit ping-pong labeling for the specified memory space. Supported values: '', 'L1', 'L2'. Empty string means label all loops (default).">,
    Option<"clDevice", "device", "std::string", /*default=*/"\"\"",
            "Target AIE device. When given, a candidate whose duplicated L1 buffers would exceed the tile's local memory is declined. Empty string skips the check.">
  ];
}

def AIRSpecializeChannelWrapAndStridePattern: Pass<"air-specialize-channel-wrap-and-stride", "ModuleOp"> {
  let summary = "Specialize air.channel op in perfect loop nest with wraps and strides";
  let constructor = "xilinx::air::createAIRSpecializeChannelWrapAndStridePattern()";
  let description = [{
    This pass specialize air.channel op in perfect loop nest with wraps and strides, for
    efficient mapping to hardware buffer descriptors.
  }];
  let options = [
    Option<"clScope", "scope", "std::string",
            /*default=*/"\"segment\"",
            "AIR hierarchy scope to perform loop specialization under. Must be one of [all, segment, func].">
  ];
}

def AIRFuseChannels: Pass<"air-fuse-channels", "ModuleOp"> {
  let summary = "Fuse multiple air.channel ops into one";
  let constructor = "xilinx::air::createAIRFuseChannels()";
  let description = [{
    This pass fuses multiple air.channel ops into one. The condition for fusing channels 
    is such that the puts and gets of all candidate channels mush share the same control 
    loop hierarchy, where every parent loops must have matching loop bounds. The 
    'aggressive-mode' option, when enabled, will attempt to use as few air.channels as 
    possible by time-multiplexing air.channel.puts and air.channel.gets to share the same
    air.channel symbol.

    A func.func may name memory spaces of its own in an `air.channel_multiplexing`
    array attribute (e.g. `["L2"]`): its channels are multiplexed in those spaces
    too, on top of the ones 'aggressive-mode' names for every function. This lets
    one module hold a function that needs its channels multiplexed in L2 and
    others whose channels must not be.
  }];
  let options = [
    ListOption<"clAggressiveMode", "aggressive-mode", "std::string",
            "List of memory spaces to enable aggressive channel fusion with. Available options include ['L1', 'L2', 'L3'].",
            "llvm::cl::ZeroOrMore">,
    Option<"clSequentialLoops", "sequential-loops", "bool", /*default=*/"false",
           "Only merge channels that two loops, run one after the other, "
           "drive with equal transfers between the same places. The merge "
           "renames channels and moves no ops. Meant to run after "
           "air-split-l2-memref, which splits each loop's buffers on its own.">
  ];
}

def AIRAnnotatePacketIDsPass: Pass<"air-annotate-packet-ids", "ModuleOp"> {
  let summary = "Derive packet routing ids from a demux's shape, and check them "
                "against the ids its kernel stamps";
  let dependentDialects = [
    "arith::ArithDialect",
    "vector::VectorDialect"
  ];
  let constructor = "xilinx::air::createAIRAnnotatePacketIDsPass()";
  let description = [{
    A packet air.channel gets one auto-assigned id per symbol in air-to-aie, so
    a channel whose destinations are selected PER PACKET (a demux) could only be
    expressed by hand, via `packet_ids`. This derives that instead, from what is
    already in the IR.

    The discriminator is volume. A broadcast REPLICATES -- every destination
    receives the whole stream, so each destination's volume equals the put
    volume. A demux PARTITIONS -- the destinations' volumes sum to it. Only the
    broadcast dimension counts as a fan-out: `air.channel @c [4]` is four
    parallel flows, not a 4-way demux.

    Volume is gated on header ownership (`keep_pkt_header` /
    `air.src_writes_pkt_header`): a DMA-stamped channel is one BD with one id
    and cannot route on payload content, so a partition without source stamping
    is reported unclassifiable rather than turned into a demux. Anything not
    statically resolvable is `unknown`; the pass never guesses a cardinality.

    A single-destination hop that FORWARDS packets a downstream demux will route
    must admit every id that demux keys on, or they are filtered out mid-route.
    Those chains are plain SSA -- a get lands a memref, a put on the next
    channel sends it onward -- so the id-set demand propagates backwards over
    them to a fixpoint.

    It also WRITES the routing header, for any put that names its destination:

    ```mlir
    air.channel.put @outA[%c0, %c0] (%buf[%c14] [%c66] [%c1]) dest(%d)
    ```

    `dest` is the index, along the broadcast dimension, of the consumer this
    packet is for -- the same index the matching get sits at. The pass maps it
    through the ids it allocated and stores the result at `offsets[0]`, which is
    where the header has to be: the switchbox reads the first word of what
    arrives, and the DMA sends from `offsets[0]`.

    That replaces a hand-written kernel call taking the id as an argument, with
    the same ids also spelled on the channel -- two spellings, nothing linking
    them, and a silent routing hang when they disagreed.

    Runs in the same early slot as air-annotate-refeed, and for the same
    reason: read the shape the front end wrote, before another pass rewrites
    the channel ops. Header
    emission is the exception and runs in a second slot -- see `emit-headers`.
  }];
  let options = [
    Option<"report", "report", "bool", /*default=*/"false",
           "Emit a remark per packet channel describing its classification.">,
    Option<"strict", "strict", "bool", /*default=*/"false",
           "Fail when the inference disagrees with a channel's existing "
           "packet_ids (default: warn).">,
    Option<"assign", "assign", "bool", /*default=*/"false",
           "Write derived packet_ids onto channels that have none.">,
    Option<"emitHeaders", "emit-headers", "bool", /*default=*/"true",
           "Write the routing header into the payload of every put that names "
           "a `dest`, and drop the operand. Turn this off in the early slot "
           "when a later slot will do it: the store has to share a lock "
           "section with the payload write, so it must be emitted once the "
           "air.execute regions exist (after air-dependency).">
  ];
}

def AIRDeferHostLoopWaitsPass: Pass<"air-defer-host-loop-waits", "ModuleOp"> {
  let summary = "Order a host loop's transfers per queue, not per trip";
  let constructor = "xilinx::air::createAIRDeferHostLoopWaitsPass()";
  let description = [{
    A loop of a launch body (the host's side: L3 transfers) carries one async
    token from trip to trip, and each trip's transfers depend on it: the next
    trip starts only once the previous one's transfers, its outputs included,
    are done. While the last outputs of a trip drain, the next trip's inputs
    are not yet issued, and the cores idle.

    When the trips do not touch each other's data, the loop instead carries
    one token per queue (a subchannel and direction): a trip's transfers on a
    queue wait for the previous trip's on that queue only, which keeps the
    queue's order (D33) without making a trip's feeds wait for the previous
    trip's drains. Within a trip, transfers on different queues that touch no
    common element stop waiting for each other. What waited on the loop waits
    on every queue's last transfer. airrt-to-npu lowers such a chain without
    waiting at the trip's end: a shim channel runs its tasks in order, so the
    trip issues at once and releases the previous trip's tasks before its first
    wait on its own transfers.

    "The trips do not touch each other's data" is checked exactly: every
    access's elements are an affine set of the trip and loop-invariant values
    (constant strides), the buffers are traced to the function's arguments (two
    launch operands bound to one argument are one buffer), and no two
    different trips may touch a common element one of them writes (an integer
    emptiness test). Anything else leaves the loop as it is.

    ```mlir
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %t0) -> (!air.async.token) {
      %a = air.channel.put async [%t] @In[] (%A[%i, ...] ...)
      %c = air.channel.get async [%t] @Out[] (%C[%i, ...] ...)
      %j = air.wait_all async [%a, %c]
      scf.yield %j : !air.async.token
    }
    ```
    becomes
    ```mlir
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%tp = %t0, %tg = %t0) -> (!air.async.token, !air.async.token) {
      %a = air.channel.put async [%tp] @In[] (%A[%i, ...] ...)
      %c = air.channel.get async [%tg] @Out[] (%C[%i, ...] ...)
      scf.yield %a, %c : !air.async.token, !air.async.token
    }
    %d = air.wait_all async [%r#0, %r#1]
    ```
  }];
}

def AIRAnnotateRefeedPass: Pass<"air-annotate-refeed", "ModuleOp"> {
  let summary = "Derive air.refeed_count from a re-feed loop's trip count";
  let constructor = "xilinx::air::createAIRAnnotateRefeedPass()";
  let description = [{
    Producer for the single-buffer count-free re-broadcast primitive. A
    producer that re-sends ONE resident buffer N times per production is
    written as an N-trip scf.for / affine.for around a single air.channel.put:

    ```mlir
    scf.for %i = %c0 to %c6 step %c1 {
      air.channel.put @xnorm[] (%buf[] [] [])
    }
    ```

    The body does nothing but the put, so nothing rewrites the source between
    sends, and no data operand depends on the induction variable, so every send
    reads the same bytes. That is a re-broadcast, not N productions, and the two
    lower differently: N productions get a ping-pong twin buffer whose pong slot
    is never filled (the fill sits outside the loop), and a one-deep credit
    handshake that lets the producer overwrite the source while the last send is
    still in flight.

    This pass recognizes the shape, erases the loop, and records the trip count
    as air.refeed_count on the carrier air-to-aie reads for that producer: the
    source memref.alloc for a memtile (L2) producer, whose count primes the
    fill/drain rendezvous on the buffer, and the put itself for a core (L1) one,
    whose count scales the core-side release. Counts landing on one carrier add,
    since the count is drains-enabled-per-fill.

    Loops that do not match -- dynamic trip count, more than one put, a body op
    with side effects, an induction-variable-dependent operand, or an async put
    with a dependency other than the carried token -- are left unchanged, which
    is their pre-existing N-productions meaning. An L2 source whose alloc is not
    recoverable is an error rather than a silent miscompile: the count would
    have no carrier the memtile lock allocator reads.

    Runs at the head of the pipeline, before any other AIR pass. That placement
    is load-bearing: air-opt-memtile-dma-bds folds such a loop into its single
    BD and drops the trip count, which silently loses the re-sends.
  }];
}


def AIREnforceChannelFifoOrder: Pass<"air-enforce-channel-fifo-order", "ModuleOp"> {
  let summary = "Serialize same-channel async ops to preserve FIFO order";
  let constructor = "xilinx::air::createAIREnforceChannelFifoOrder()";
  let description = [{
    A channel is an ordered FIFO, so ops addressing the same slot (same channel
    + same indices + same direction) must be totally ordered even when they
    touch different buffers. See "Endpoint ordering requirement" in
    docs/AIRComputeModel.md.

    Earlier passes order the endpoints they can see. Rewrites that replace
    channel ops leave the replacements ordered only transitively, and a
    transitive path through other channels is made of false dependencies that
    canonicalization is free to delete. This pass restores direct edges.

    Shares air::enforceChannelFifoOrder with the earlier emitters, so the
    definition of "same slot" cannot drift. Idempotent.

    A conditional arm is not a scope boundary: an affine.if / scf.if /
    scf.index_switch arm is guarded straight-line code in the enclosing scope,
    so endpoints in sibling conditionals are ordered through the conditional's
    token result. A loop body is a scope boundary, so endpoints in distinct
    loops are left unordered.

    Endpoints reached through conditional arms pair only under the same guard.
    On the arm that does not run, a conditional's token result carries whatever
    the other arm yields, so an edge through it would order nothing -- and would
    keep that other arm's token live for no reason.
  }];
}

def AIRInterleaveHostTrips: Pass<"air-interleave-host-trips", "ModuleOp"> {
  let summary = "Run a launch's host loop nests over the same trips trip by trip";
  let constructor = "xilinx::air::createAIRInterleaveHostTrips()";
  let description = [{
    In a launch marked air.preserve_shim_dma_order, the host issues its
    transfers in program order. Hoisted out of a herd whose cores loop over
    trips (a persistent kernel's tiles), each transfer becomes a loop nest of
    its own: an scf.parallel over the herd's tiles around an scf.for over the
    trips. Nests that feed the cores (puts) come before nests that drain them
    (gets), so a core waiting to drain its first trip holds up the feeds of
    its next trip, which the host only gets past once that core takes them.

    This pass rewrites such nests, when they run the same cores over the same
    trips and at least one drains, into one scf.for over the trips whose body
    runs each nest's trip in turn, its cores still an scf.parallel. Each
    nest's transfers stay in their order; only the order across nests
    changes, to the order the cores need them in.
  }];
}

def AIRVerifyChannelFifoOrder: Pass<"air-verify-channel-fifo-order", "ModuleOp"> {
  let summary = "Verify that same-slot channel ops are totally ordered";
  let constructor = "xilinx::air::createAIRVerifyChannelFifoOrder()";
  let description = [{
    For every group of ops addressing one channel slot within a sequential
    scope, each op must transitively depend on its nearest preceding sibling.
    See "Endpoint ordering requirement" in docs/AIRComputeModel.md.

    Does not modify the IR.

    A missing ordering edge produces neither a diagnostic nor a wrong answer:
    the NPU backend lowers same-slot endpoints onto one DMA channel as a static
    BD chain, so an under-constrained program still yields correct hardware.
    The defect only surfaces once some pass reorders the two endpoints, which
    is why the ordering needs a checker and not just an emitter.

    To be folded into AIRVerifyProgram as property P5; see
    docs/AIRCorrectnessChecker.md.
  }];
}

def AIRIsolateAsyncDmaLoopNests: Pass<"air-isolate-async-dma-loop-nests", "ModuleOp"> {
  let summary = "Hoist dma ops into perfectly nested loop";
  let constructor = "xilinx::air::createAIRIsolateAsyncDmaLoopNests()";
  let description = [{
    This pass isolates loops containing dma memcpy ops into perfectly nested loops, by 
    hoisting them out of their previous parent loop.

    The ops of a loop body are partitioned into groups, and each group gets a
    loop of its own. The new loops are not ordered against each other, so two
    ops are kept in the same group when:

    - they access the same channel slot;
    - a dependency token orders them, unless the source is a loop, both ops
      only move data through channels without accessing L3 memory, and one
      reads an L1 or L2 buffer that the other writes. The buffer's locks then
      keep their order across loops;
    - one of them is not a data mover (for example a herd, or an execute that
      computes) and both access a buffer that at least one writes.

    When a dependency is dropped this way, the op that waited on it keeps the
    other tokens it depended on, including the loop's iteration token. Loops
    that read back L3 memory they write are not split.
  }];
  let options = [
    Option<"clScope", "scope", "std::string",
            /*default=*/"\"segment\"",
            "AIR hierarchy scope to perform loop splitting under. Must be one of [func, segment, launch].">
  ];
}

def AIRSplitLaunchForPadding: Pass<"air-split-launch-for-padding", "ModuleOp"> {
  let summary = "Split air.launch into partitions for device-side DMA padding";
  let constructor = "xilinx::air::createAIRSplitLaunchForPadding()";
  let description = [{
    For non-tile-aligned dimensions, partitions the air.launch to apply
    DMA padding on boundary tiles.

    Reads the `air.actual_sizes` attribute from air.launch to determine
    actual data dimensions. If absent, the launch is left unchanged.
    Tile sizes are read from the `air.tile_sizes` attribute when present,
    and otherwise inferred from arith.muli offset computations in the
    launch body.

    Three orthogonal axes control behavior:

    **Split mode** (`split-mode` option):

    - `multi-launch` (default): Create up to 4 separate launches (interior,
      M-boundary, N-boundary, corner), each with a specialized grid size.
      Each partition gets unique channel/segment names.
    - `single-launch`: Keep a single launch with the original grid size and
      use scf.if on block indices to dispatch between interior and boundary
      partition bodies. Suitable for GPU targets where multiple launches
      don't map to a single kernel dispatch.

    **Padding location** (`pad-location` option):

    - `memtile` (default): Apply padding at L2 MM2S DMAs in a 3-level
      memory hierarchy (L3->L2->L1). Only available with
      split-mode=multi-launch.
    - `source`: Apply padding directly on the op reading from L3.
      Source sizes reduced, pad_after set on the source-level op.

    **IR representation** (auto-detected):
    The pass detects whether the launch contains air.channel.put/get or
    air.dma_memcpy_nd ops and handles each correctly in multi-launch mode.
    Single-launch mode currently only supports air.dma_memcpy_nd; using
    it with channel-based IR will produce an error.

    Must run AFTER air-fuse-channels/air-place-herds and BEFORE air-to-aie.
  }];
  let options = [
    Option<"clSplitMode", "split-mode", "std::string",
           /*default=*/"\"multi-launch\"",
           "How to partition the launch grid: 'multi-launch' (separate launches "
           "per partition) or 'single-launch' (single launch with scf.if on "
           "block indices).">,
    Option<"clPadLocation", "pad-location", "std::string",
           /*default=*/"\"memtile\"",
           "Where to apply DMA padding: 'memtile' (L2 MM2S, 3-level hierarchy) "
           "or 'source' (pad at L3 read, direct source-level padding).">,
    Option<"clUseDmaMemcpy", "use-dma-memcpy", "bool", /*default=*/"false",
           "DEPRECATED: Use pad-location='source' instead.">
  ];
}

def AIRLoopFusion: Pass<"air-loop-fusion", "ModuleOp"> {
  let summary = "Hoist dma ops into perfectly nested loop";
  let constructor = "xilinx::air::createAIRLoopFusion()";
  let description = [{
    Optimizes the data movement around L2 memories by rearranging and potentially 
    fusing perfect `scf.for` loop nests of `air.channel.put` and `air.channel.get`, 
    which access the same L2 memref, into `scf.for` loop nest patterns mappable to a 
    complex finite-state machine consisting of a multiple of AIE DMA Block Descriptors.
  }];
  let options = [
    Option<"clFusionScope", "fusion-scope", "std::string", 
            /*default=*/"\"segment\"",
            "AIR hierarchy scope to perform loop fusion under. Must be one of [all, segment, launch].">
  ];
}

def AIROptimizeShimDMABDs: Pass<"air-opt-shim-dma-bds", "ModuleOp"> {
  let summary = "Optimize logical air.channel.put/get op into efficient AIE shim dma block descriptor (BD)";
  let constructor = "xilinx::air::createAIROptimizeShimDMABDs()";
  let description = [{
    Optimize the logical data movement by transforming them, represented as air.channel.put/get operations, into explicit representation of physical data movement block descriptors (BDs), also represented as air.channel.put/get operations.
  }];
  let options = [
    Option<"clDevice", "device", "std::string",
          /*default=*/"\"xcvc1902\"",
           "AIE device to target.">,
    ListOption<"clTileSizes", "shim-dma-tile-sizes", "unsigned",
               "Shim dma tiling sizes (global override). Wins over per-launch "
               "attribute when non-empty. A single value of 0 (sentinel) "
               "disables tiling for all launches. When empty, each "
               "`air.launch` op may carry an "
               "`air.shim_dma_tile_sizes = array<i64: ...>` attribute to "
               "opt in to tiling for that launch only "
               "(single value 0 = skip this launch, single value N = "
               "auto-expand to perfectly-nested depth, multi-value = use "
               "literally). Default when neither global nor per-launch is "
               "set: skip tiling (wrap-stride fold collapses loops into "
               "multi-D BD descriptors).",
               "llvm::cl::ZeroOrMore">,
    Option<"clKeepTileLoopsRolled", "keep-tile-loops-rolled", "bool",
           /*default=*/"true",
           "Keep the inter-tile loops created by shim DMA tiling as loops "
           "and fold the L3 DMAs of one tile body. Each tile folds into the "
           "same BDs as when the loops are unrolled. Nests that cannot be "
           "kept rolled are unrolled.">,
  ];
}

def AIROptimizeMemtileDMABDs: Pass<"air-opt-memtile-dma-bds", "ModuleOp"> {
  let summary = "Optimize logical air.channel.put/get op into efficient AIE memtile dma block descriptor (BD)";
  let constructor = "xilinx::air::createAIROptimizeMemtileDMABDs()";
  let description = [{
    Optimize the logical data movement by transforming them, represented as air.channel.put/get operations, into explicit representation of physical data movement block descriptors (BDs), also represented as air.channel.put/get operations.

    Before that, the pass folds chains of puts that read one L2 buffer into
    single puts. The puts in a chain are consecutive on the same channel and
    indices, have the same static sizes and strides, and depend on nothing
    the first put does not. If their start offsets form a 1-D or 2-D lattice
    with positive steps, the lattice becomes the outer dims of one put, which
    sends the same data in the same order with one BD. Buffers that are
    filled slot by slot are not folded, so that each slot can be refilled as
    soon as it is drained, nor are re-fed buffers and puts
    (`air.refeed_count`), whose count is tied to their drain ops.

    Example: puts of 5120 elements at offsets 0, 40960, 81920, 20480, 61440
    and 102400 become one put with sizes [2, 3, 5120] and strides
    [20480, 40960, 1].
  }];
  let options = [
    Option<"clDevice", "device", "std::string",
          /*default=*/"\"xcvc1902\"",
           "AIE device to target.">,
  ];
}

def AIRFuseAllocDealloc: Pass<"air-fuse-alloc-dealloc", "func::FuncOp"> {
  let summary = "Fuse pairs of memref.alloc/dealloc ops into the inner-most region containing all uses of the memref.";
  let constructor = "xilinx::air::createAIRFuseAllocDealloc()";
  let description = [{
    Fuse pairs of memref.alloc/dealloc into the inner-most region, which contains all uses of the memref.

    An alloc tagged `air.disable_alloc_sink` (on the alloc, or on an alloc
    inside its enclosing `air.execute`) is not sunk into an `scf.for` or
    `scf.parallel`; it stays allocated across the loop.
  }];
}

def AIRShrinkMemrefSizesByAccess: Pass<"air-shrink-memref-sizes-by-access", "ModuleOp"> {
  let summary = "Shrink the size of each memref based on the actual access pattern.";
  let constructor = "xilinx::air::createAIRShrinkMemrefSizesByAccess()";
  let description = [{
    Shrink the size of each memref based on the actual access pattern. This avoids allocating buffers which are too large.
  }];
}

def AIRVerifyHierarchyLocality :
    Pass<"air-verify-hierarchy-locality", "ModuleOp"> {
  let summary = "Verify locality of kernel operands at the hierarchy's "
                "matching memory level.";
  let constructor =
      "xilinx::air::createAIRVerifyHierarchyLocalityPass()";
  let description = [{
    Statically detect data races on memrefs that an air.launch /
    air.segment / air.herd passes to itself as kernel operands.

    Each hierarchy op iterates over an N-dimensional grid (its IVs) and
    has a "natural" memory level: air.herd corresponds to L1 (per-PE
    scratchpad), air.segment to L2 (segment-shared), air.launch to L3
    (host/system). When an operand's memref memory space matches the
    hierarchy's natural level, every distinct iteration instance must
    use a *different* memory region — otherwise iterations race on the
    same buffer.

    For each such operand the pass requires one of:

      (R1) The defining op is inside the hierarchy body. Region cloning
           during outlining gives each iteration instance its own copy.

      (R2) The operand is defined outside, but its access regions over
           the iteration space are statically provable as pairwise
           disjoint (i.e., distinct iv tuples touch disjoint memory).

      (R3) For an air.herd L1 operand: the cores may communicate through
           it -- some core may read an element that another core may
           write and that the reading core does not certainly write
           itself. The buffer is then one buffer the cores share.

      (R4) For an air.herd L1 operand: each core writes the whole buffer
           before every read of it, without both sending and receiving on
           channels in between; nothing reads it after the herd; and the
           cores share no other buffer they communicate through. It is
           scratch each core can own, and lowers to a copy per core.

      (R5) For an air.herd L1 operand: another air.herd also takes it. It
           is one buffer the herds share.

    Operands at a memory level *different* from the hierarchy's natural
    level (e.g., an L3 buffer passed into a herd as a fetch source) are
    not subject to this rule and the pass stays silent on them.

    The pass is read-only: on a violation it emits an op-level
    diagnostic and signals pass failure; it never mutates IR.

    `strict` controls behavior when the analysis can't decide
    (e.g., dynamic sizes, opaque func.call): true reports an error,
    false reports a warning and continues. Definitive races are always
    reported as errors regardless of `strict`.
  }];
  let options = [
    Option<"strict", "strict", "bool", /*default=*/"true",
           "When access analysis is inconclusive, fail (true) "
           "or warn-and-continue (false).">
  ];
}

def AIRDependencyCanonicalize: Pass<"air-dependency-canonicalize", "ModuleOp"> {
  let summary = "Canonicalize the dependency graph";
  let constructor = "xilinx::air::createAIRDependencyCanonicalizePass()";
  let description = [{
    This pass optimizes the dependency graph in air by removing non-dominant
    dependency edges via performing a transitive reduction on the input graph.
  }];
  let options = [
    Option<"clDumpGraph", "dump-graph", "bool", /*default=*/"false",
            "Dump post-canonicalization dot graphs.">,
    Option<"clDumpDir", "output-dir", "std::string", 
            /*default=*/"\"\"",
            "Target directory to dump dot graphs.">
  ];
}

def AIRDependencyParseGraph: Pass<"air-dependency-parse-graph", "ModuleOp"> {
  let summary = "Parse the dependency graph and dump dot files";
  let constructor = "xilinx::air::createAIRDependencyParseGraphPass()";
  let description = [{
    This pass parses the dependency graph into an internal format, and dump
    dot files for graph visualization.
  }];
  let options = [
    Option<"clDumpDir", "output-dir", "std::string", 
            /*default=*/"\"\"",
            "Target directory to dump dot graphs.">,
    Option<"clShowCores", "show-cores", "bool", /*default=*/"false",
            "Show the graph of each AIE core.">
  ];
}

def AIRSpecializeDmaBroadcast : Pass<"air-specialize-dma-broadcast", "ModuleOp"> {
  let summary = "Specialize dma operations for broadcast pattern";
  let constructor = "xilinx::air::createAIRSpecializeDmaBroadcast()";
  let description = [{
    Specializes `air.dma_memcpy_nd` operations for broadcast patterns within a
    computation. This specialization involves transforming data movement operations
    into more optimized versions that are aware of the broadcast semantics.
  }];
  let dependentDialects = [
    "affine::AffineDialect",
    "arith::ArithDialect",
    "scf::SCFDialect"
  ];
}

def AIREraseUnusedChannels : Pass<"air-erase-unused-channels", "ModuleOp"> {
  let summary = "Erase air.channel declarations that no put or get uses";
  let description = [{
    Erases every air.channel declaration that the air.channel canonicalization
    pattern (FoldUnusedChannel) would erase, by the same rule: in the nearest
    enclosing symbol table that resolves the channel's name, no
    air.channel.put or air.channel.get names it. The pattern scans the whole
    symbol table once per channel; this pass scans it once in total. Run it in
    place of that pattern with
    `canonicalize{disable-patterns=FoldUnusedChannel}`.
  }];
  let constructor = "xilinx::air::createAIREraseUnusedChannelsPass()";
}

def AIRRenumberDmaIdPass : Pass<"air-renumber-dma", "func::FuncOp"> {
  let summary = "Renumber air dma op ids";
  let constructor = "xilinx::air::createAIRRenumberDmaIdPass()";
  let options = [
    Option<"clMode", "mode", "std::string", /*default=*/"\"global\"",
           "In which hierarchy level to renumber the dma ops">,
  ];
}

def AIRLowerHerdParallelPass : Pass<"air-lower-herd-parallel", "func::FuncOp"> {
  let summary = "Remove scf.parallel from inside herds by transforming them to "
                "scf.for.";
  let constructor = "xilinx::air::createAIRLowerHerdParallelPass()";
}

def AIRFuseNestedHerdPass : Pass<"air-fuse-nested-herd", "func::FuncOp"> {
  let summary = "Fuse a perfectly nested pair of air.herd loops into a single air.herd.";
  let constructor = "xilinx::air::createAIRFuseNestedHerdPass()";
  let options = [
    Option<"clOrder", "order", "std::string", /*default=*/"\"outer-inner\"",
           "The order of tile sizes, must be one of outer-inner (default) or inner-outer.">
  ];
  let description = [{
    Fuse a perfectly nested pair of air.herd loops into a single air.herd, 
    preserving iteration space and semantics. The new herd's 2D tile shape is 
    formed from the chosen ordering of the outer and inner herd dimensions 
    (e.g., outer x inner -> 2x4, or inner x outer -> 4x2).
  }];
}

def AIRUnrollOuterPerfectlyNestedLoopsPass : Pass<"air-unroll-outer-affine-loops", "func::FuncOp"> {
  let summary = "Unroll loops in a perfectly nested affine for loop nest, outer to inner.";
  let constructor = "xilinx::air::createAIRUnrollOuterPerfectlyNestedLoopsPass()";
  let options = [
    Option<"clDepth", "depth", "int", /*default=*/"1",
           "The number of outermost loops in the loop nest to unroll">,
  ];
  let description = [{
    The pass attempts to unroll the outermost dimensions in affine loop nests.

    Example:

    Input:
    ```mlir
    func.func @matmul_512x512_1024xi32__dispatch_0_matmul_512x512x1024_i32() {
      ...
      affine.for %arg0 = 0 to 4 step 4 {
        affine.for %arg1 = 0 to 4 step 4 {
          affine.for %arg2 = affine_map<(d0) -> (d0)>(%arg0) to affine_map<(d0) -> (d0 + 4)>(%arg0) {
            affine.for %arg3 = affine_map<(d0) -> (d0)>(%arg1) to affine_map<(d0) -> (d0 + 4)>(%arg1) {
              ...
              %25 = airrt.dma_memcpy_nd(%c17_i32, %15, %16, %0[%c0_i64, %17, %18, %19], [%c1_i64, %22, %23, %24], [%c0_i64, %20, %21]) {metadata = @airMemcpyId19} : (i32, i64, i64, memref<512x1024xi32>, [i64, i64, i64, i64], [i64, i64, i64, i64], [i64, i64, i64]) : !airrt.event
              ...
              %74 = airrt.dma_memcpy_nd(%c13_i32, %67, %68, %3[%c0_i64_13, %c0_i64_13, %69, %70], [%c1_i64_14, %c1_i64_14, %72, %73], [%c0_i64_13, %c0_i64_13, %71]) {metadata = @airMemcpyId15} : (i32, i64, i64, memref<1024x512xi32>, [i64, i64, i64, i64], [i64, i64, i64, i64], [i64, i64, i64]) : !airrt.event
              ...
              %111 = airrt.dma_memcpy_nd(%c78_i32, %104, %105, %6[%c0_i64_24, %c0_i64_24, %106, %107], [%c1_i64_25, %c1_i64_25, %109, %110], [%c0_i64_24, %c0_i64_24, %108]) {metadata = @airMemcpyId78} : (i32, i64, i64, memref<512x512xi32>, [i64, i64, i64, i64], [i64, i64, i64, i64], [i64, i64, i64]) : !airrt.event
              ...
            }
          }
        }
      } {affine_opt_label = ""}
      return
    }
    ```
    Output:
    ```mlir
    func.func @matmul_512x512_1024xi32__dispatch_0_matmul_512x512x1024_i32() {
      ...
      affine.for %arg0 = affine_map<(d0) -> (d0)>(%c0) to affine_map<(d0) -> (d0 + 4)>(%c0) {
        affine.for %arg1 = affine_map<(d0) -> (d0)>(%c0_0) to affine_map<(d0) -> (d0 + 4)>(%c0_0) {
          ...
          %25 = airrt.dma_memcpy_nd(%c17_i32, %15, %16, %0[%c0_i64, %17, %18, %19], [%c1_i64, %22, %23, %24], [%c0_i64, %20, %21]) {metadata = @airMemcpyId19} : (i32, i64, i64, memref<512x1024xi32>, [i64, i64, i64, i64], [i64, i64, i64, i64], [i64, i64, i64]) : !airrt.event
          ...
          %74 = airrt.dma_memcpy_nd(%c13_i32, %67, %68, %3[%c0_i64_15, %c0_i64_15, %69, %70], [%c1_i64_16, %c1_i64_16, %72, %73], [%c0_i64_15, %c0_i64_15, %71]) {metadata = @airMemcpyId15} : (i32, i64, i64, memref<1024x512xi32>, [i64, i64, i64, i64], [i64, i64, i64, i64], [i64, i64, i64]) : !airrt.event
          ...
          %111 = airrt.dma_memcpy_nd(%c78_i32, %104, %105, %6[%c0_i64_26, %c0_i64_26, %106, %107], [%c1_i64_27, %c1_i64_27, %109, %110], [%c0_i64_26, %c0_i64_26, %108]) {metadata = @airMemcpyId78} : (i32, i64, i64, memref<512x512xi32>, [i64, i64, i64, i64], [i64, i64, i64, i64], [i64, i64, i64]) : !airrt.event
          ...
        }
      }
      return
    }
    ```
  }];
}

def AIRSplitL2MemrefForBufferConstraintPass : Pass<"air-split-l2-memref", "ModuleOp"> {
  let summary = "Split L2 memref into smaller buffers to better fit with the data movement harware constraints";
  let constructor = "xilinx::air::createAIRSplitL2MemrefForBufferConstraintPass()";
  let description = [{
    Checks if any of the `air.segment` op is implicitly allocated to more than one physical L2 memory tiles.
    If true, then transforms them by splitting their L2 memory references (`memrefs`) into multiple allocations of same or smaller size, such that they can be distributed across those physical memory tiles.
    Such transformation can optimize the IR's hardware mapping, given that the L2 memory tile has a finite number of DMA channels available to move data to and from compute tiles.

    To check if any `air.segment` op can be allocated to more than one physical L2 memory tiles, the option `tiles-per-l2-tile` is used to specify in the target architecture how many compute tiles are in close affinity to each L2 memory tile, i.e. how many compute tiles can efficiently communicate to one L2 memory tile.
    If any `air.segment` op must be allocated to more compute tiles than this number, then that means the `air.segment` op can allocate L2 `memrefs` to multiple L2 memory tiles.

    Example:

    Input:
    ```mlir
    %1 = scf.for %arg7 = %c0_7 to %c1024 step %c256 iter_args(%arg8 = %async_token_8) -> (!air.async.token) {
      %5 = air.channel.put async [%arg8]  @channel_8[] (%arg5[%results_9, %arg7] [%c128, %c256] [%c1024, %c1]) {id = 1 : i32} : (memref<512x1024xi32>)
      scf.yield %5 : !air.async.token
    }
    ...
    %4 = air.segment @segment_0 async  attributes {id = 2 : i32} {
      ...
      %async_token_22, %results_23 = air.execute -> (memref<128x1024xi32, 1 : i32>) {
        %alloc = memref.alloc() : memref<128x1024xi32, 1 : i32>
        air.execute_terminator %alloc : memref<128x1024xi32, 1 : i32>
      }
      %7 = scf.for %arg7 = %c0_19 to %c1024_20 step %c256_21 iter_args(%arg8 = %async_token_22) -> (!air.async.token) {
        %20 = air.channel.get async [%arg8]  @channel_8[] (%results_23[%c0_19, %arg7] [%c128_17, %c256_21] [%c1024_20, %c1_16]) {id = 4 : i32} : (memref<128x1024xi32, 1 : i32>)
        scf.yield %20 : !air.async.token
      }
      ...
      %9 = scf.for %arg7 = %c0_19 to %c128_17 step %c4_18 iter_args(%arg8 = %async_token_22) -> (!air.async.token) {
        %async_token_31, %results_32 = air.execute [%arg8] -> (index) {
          %21 = affine.apply affine_map<()[s0] -> (s0 * 8)>()[%arg7]
          air.execute_terminator %21 : index
        }
        %20 = air.channel.put async [%async_token_31]  @channel_0[] (%results_23[%c0_19, %c0_19, %results_32] [%c4_18, %c32, %c8] [%c8, %c1024_20, %c1_16]) {id = 6 : i32} : (memref<128x1024xi32, 1 : i32>)
        scf.yield %20 : !air.async.token
      }
      %10 = scf.for %arg7 = %c0_19 to %c128_17 step %c4_18 iter_args(%arg8 = %async_token_22) -> (!air.async.token) {
        %async_token_31, %results_32 = air.execute [%arg8] -> (index) {
          %21 = affine.apply affine_map<()[s0] -> (s0 * 8)>()[%arg7]
          air.execute_terminator %21 : index
        }
        %20 = air.channel.put async [%async_token_31]  @channel_1[] (%results_23[%c0_19, %c32, %results_32] [%c4_18, %c32, %c8] [%c8, %c1024_20, %c1_16]) {id = 7 : i32} : (memref<128x1024xi32, 1 : i32>)
        scf.yield %20 : !air.async.token
      }
      %11 = scf.for %arg7 = %c0_19 to %c128_17 step %c4_18 iter_args(%arg8 = %async_token_22) -> (!air.async.token) {
        %async_token_31, %results_32 = air.execute [%arg8] -> (index) {
          %21 = affine.apply affine_map<()[s0] -> (s0 * 8)>()[%arg7]
          air.execute_terminator %21 : index
        }
        %20 = air.channel.put async [%async_token_31]  @channel_2[] (%results_23[%c0_19, %c64, %results_32] [%c4_18, %c32, %c8] [%c8, %c1024_20, %c1_16]) {id = 8 : i32} : (memref<128x1024xi32, 1 : i32>)
        scf.yield %20 : !air.async.token
      }
      %12 = scf.for %arg7 = %c0_19 to %c128_17 step %c4_18 iter_args(%arg8 = %async_token_22) -> (!air.async.token) {
        %async_token_31, %results_32 = air.execute [%arg8] -> (index) {
          %21 = affine.apply affine_map<()[s0] -> (s0 * 8)>()[%arg7]
          air.execute_terminator %21 : index
        }
        %20 = air.channel.put async [%async_token_31]  @channel_3[] (%results_23[%c0_19, %c96, %results_32] [%c4_18, %c32, %c8] [%c8, %c1024_20, %c1_16]) {id = 9 : i32} : (memref<128x1024xi32, 1 : i32>)
        scf.yield %20 : !air.async.token
      }
      ...
      air.segment_terminator
    }
    air.launch_terminator
  }
    ```
    Output:
    ```mlir
    %0 = air.launch async [%async_token_0, %async_token_3, %async_token_6] (%arg0, %arg1) in (%arg2=%c4, %arg3=%c4) args(%arg4=%results_5, %arg5=%results, %arg6=%results_2) : memref<512x512xi32>, memref<512x1024xi32>, memref<1024x512xi32> attributes {id = 1 : i32} {
      ...
      %5 = scf.for %arg7 = %c0_7 to %c1024 step %c256 iter_args(%arg8 = %async_token_8) -> (!air.async.token) {
        %21 = air.channel.put async [%arg8]  @channel_12[%c0_7, %c0_7] (%arg5[%1, %arg7] [%c32, %c256] [%c1024, %c1]) {id = 1 : i32} : (memref<512x1024xi32>)
        %22 = air.channel.put async [%arg8]  @channel_12[%c1, %c0_7] (%arg5[%2, %arg7] [%c32, %c256] [%c1024, %c1]) {id = 2 : i32} : (memref<512x1024xi32>)
        %23 = air.channel.put async [%arg8]  @channel_12[%c2, %c0_7] (%arg5[%3, %arg7] [%c32, %c256] [%c1024, %c1]) {id = 3 : i32} : (memref<512x1024xi32>)
        %24 = air.channel.put async [%arg8]  @channel_12[%c3, %c0_7] (%arg5[%4, %arg7] [%c32, %c256] [%c1024, %c1]) {id = 4 : i32} : (memref<512x1024xi32>)
        %25 = air.wait_all async [%21, %22, %23, %24] 
        scf.yield %25 : !air.async.token
      }
      ...
      %20 = air.segment @segment_0 async  attributes {id = 2 : i32} {
        ...
        %async_token_53, %results_54 = air.execute -> (memref<32x1024xi32, 1>) {
          %alloc = memref.alloc() : memref<32x1024xi32, 1>
          air.execute_terminator %alloc : memref<32x1024xi32, 1>
        }
        %async_token_55, %results_56 = air.execute -> (memref<32x1024xi32, 1>) {
          %alloc = memref.alloc() : memref<32x1024xi32, 1>
          air.execute_terminator %alloc : memref<32x1024xi32, 1>
        }
        %async_token_57, %results_58 = air.execute -> (memref<32x1024xi32, 1>) {
          %alloc = memref.alloc() : memref<32x1024xi32, 1>
          air.execute_terminator %alloc : memref<32x1024xi32, 1>
        }
        %async_token_59, %results_60 = air.execute -> (memref<32x1024xi32, 1>) {
          %alloc = memref.alloc() : memref<32x1024xi32, 1>
          air.execute_terminator %alloc : memref<32x1024xi32, 1>
        }
        ...
        %25 = scf.for %arg7 = %c0_22 to %c1024_23 step %c256_24 iter_args(%arg8 = %24) -> (!air.async.token) {
          %68 = air.channel.get async [%arg8]  @channel_12[%c0_22, %c0_22] (%results_54[%c0_50, %arg7] [%c32_18, %c256_24] [%c1024_51, %c1_52]) {id = 13 : i32} : (memref<32x1024xi32, 1>)
          %69 = air.channel.get async [%arg8]  @channel_12[%c1_19, %c0_22] (%results_56[%c0_43, %arg7] [%c32_18, %c256_24] [%c1024_44, %c1_45]) {id = 14 : i32} : (memref<32x1024xi32, 1>)
          %70 = air.channel.get async [%arg8]  @channel_12[%c2_17, %c0_22] (%results_58[%c0_36, %arg7] [%c32_18, %c256_24] [%c1024_37, %c1_38]) {id = 15 : i32} : (memref<32x1024xi32, 1>)
          %71 = air.channel.get async [%arg8]  @channel_12[%c3_16, %c0_22] (%results_60[%c0_29, %arg7] [%c32_18, %c256_24] [%c1024_30, %c1_31]) {id = 16 : i32} : (memref<32x1024xi32, 1>)
          %72 = air.wait_all async [%68, %69, %70, %71] 
          scf.yield %72 : !air.async.token
        }
        ...
        %31 = scf.for %arg7 = %c0_22 to %c128_20 step %c4_21 iter_args(%arg8 = %30) -> (!air.async.token) {
          %async_token_177, %results_178 = air.execute [%arg8] -> (index) {
            %69 = affine.apply affine_map<()[s0] -> (s0 * 8)>()[%arg7]
            air.execute_terminator %69 : index
          }
          %68 = air.channel.put async [%async_token_177]  @channel_0[] (%results_54[%c0_22, %c0_46, %results_178] [%c4_21, %c32_18, %c8] [%c8_47, %c1024_48, %c1_49]) {id = 21 : i32} : (memref<32x1024xi32, 1>)
          scf.yield %68 : !air.async.token
        }
        %32 = air.wait_all async [%async_token_55] 
        %33 = scf.for %arg7 = %c0_22 to %c128_20 step %c4_21 iter_args(%arg8 = %32) -> (!air.async.token) {
          %async_token_177, %results_178 = air.execute [%arg8] -> (index) {
            %69 = affine.apply affine_map<()[s0] -> (s0 * 8)>()[%arg7]
            air.execute_terminator %69 : index
          }
          %68 = air.channel.put async [%async_token_177]  @channel_1[] (%results_56[%c0_22, %c0_39, %results_178] [%c4_21, %c32_18, %c8] [%c8_40, %c1024_41, %c1_42]) {id = 22 : i32} : (memref<32x1024xi32, 1>)
          scf.yield %68 : !air.async.token
        }
        %34 = air.wait_all async [%async_token_57] 
        %35 = scf.for %arg7 = %c0_22 to %c128_20 step %c4_21 iter_args(%arg8 = %34) -> (!air.async.token) {
          %async_token_177, %results_178 = air.execute [%arg8] -> (index) {
            %69 = affine.apply affine_map<()[s0] -> (s0 * 8)>()[%arg7]
            air.execute_terminator %69 : index
          }
          %68 = air.channel.put async [%async_token_177]  @channel_2[] (%results_58[%c0_22, %c0_32, %results_178] [%c4_21, %c32_18, %c8] [%c8_33, %c1024_34, %c1_35]) {id = 23 : i32} : (memref<32x1024xi32, 1>)
          scf.yield %68 : !air.async.token
        }
        %36 = air.wait_all async [%async_token_59] 
        %37 = scf.for %arg7 = %c0_22 to %c128_20 step %c4_21 iter_args(%arg8 = %36) -> (!air.async.token) {
          %async_token_177, %results_178 = air.execute [%arg8] -> (index) {
            %69 = affine.apply affine_map<()[s0] -> (s0 * 8)>()[%arg7]
            air.execute_terminator %69 : index
          }
          %68 = air.channel.put async [%async_token_177]  @channel_3[] (%results_60[%c0_22, %c0_25, %results_178] [%c4_21, %c32_18, %c8] [%c8_26, %c1024_27, %c1_28]) {id = 24 : i32} : (memref<32x1024xi32, 1>)
          scf.yield %68 : !air.async.token
        }
        ...
        air.segment_terminator
      }
      air.launch_terminator
    }
    ```
  }];
  let options = [
    Option<"clNumTilesPerL2Tile", "tiles-per-l2-tile", "unsigned", /*default=*/"4",
           "Number of compute tiles per L2 memory tile. Used to estimate if an air.segment shall allocate to multiple L2 memory tiles, and therefore requires L2 memref splitting.">,
    Option<"clMaxLaunchChannelsMM2S", "max-launch-channels-mm2s", "unsigned", /*default=*/"0",
           "Per-launch cap on the number of distinct launch-scope channel endpoints in the MM2S direction (air.channel.put ops directly under air.launch, i.e. not nested in any air.segment). Splits are skipped when they would push the count past this cap. 0 = no cap (legacy behavior).">,
    Option<"clMaxLaunchChannelsS2MM", "max-launch-channels-s2mm", "unsigned", /*default=*/"0",
           "Per-launch cap on the number of distinct launch-scope channel endpoints in the S2MM direction (air.channel.get ops directly under air.launch, i.e. not nested in any air.segment). Splits are skipped when they would push the count past this cap. 0 = no cap (legacy behavior).">,
  ];
}

def DmaToChannel : Pass<"air-dma-to-channel", "ModuleOp"> {
  let summary = "Convert air.dma_memcpy_nd to air.channel";
  let constructor = "xilinx::air::createDmaToChannelPass()";
  let description =  [{
    Transforms direct memory access (DMA) operations into channel-based 
    communications, consisting of a series of channel put and get operations 
    via shared channel constructs.

    Example:

    Input:
    ```mlir
    %0 = air.launch async [%async_token_0, %async_token_3, %async_token_6] (%arg0, %arg1) in (%arg2=%c4, %arg3=%c4) args(%arg4=%results_5, %arg5=%results, %arg6=%results_2) : memref<512x512xi32>, memref<512x1024xi32>, memref<1024x512xi32> attributes {id = 3 : i32} {
      %1 = air.segment @segment_0 async  args(%arg7=%arg0, %arg8=%arg1, %arg9=%arg4, %arg10=%arg5, %arg11=%arg6) : index, index, memref<512x512xi32>, memref<512x1024xi32>, memref<1024x512xi32> attributes {id = 2 : i32} {
        ...
        %3 = scf.for %arg12 = %c0_8 to %c1024 step %c256 iter_args(%arg13 = %2) -> (!air.async.token) {
          %8 = air.dma_memcpy_nd async [%arg13, %arg13] (%results_14[%c0_8, %arg12] [%c128, %c256] [%c1024, %c1], %arg10[%results_10, %arg12] [%c128, %c256] [%c1024, %c1]) {id = 1 : i32} : (memref<128x1024xi32, 1 : i32>, memref<512x1024xi32>)
          ...
        }
        %6 = air.herd @herd_0 async [%async_token_13, %async_token_15, %async_token_17]  tile (%arg12, %arg13) in (%arg14=%c4_7, %arg15=%c4_7) args(%arg16=%results_14, %arg17=%results_16, %arg18=%results_18) : memref<128x1024xi32, 1 : i32>, memref<1024x128xi32, 1 : i32>, memref<128x128xi32, 1 : i32> attributes {id = 1 : i32} {
          ...
          %9 = scf.for %arg19 = %c0_23 to %c128_26 step %c4_24 iter_args(%arg20 = %8) -> (!air.async.token) {
            ...
            %16 = air.dma_memcpy_nd async [%async_token_37, %async_token_35, %arg20] (%results_38[%c0_23] [%c1024_22] [%c1_25], %arg16[%c0_44, %c0_43, %results_36] [%c4_24, %c32, %c8] [%c8, %c1024_22, %c1_25]) {broadcast_set = affine_set<()[s0, s1] : (s0 == 0, s1 >= 0, -s1 + 3 >= 0)>, id = 3 : i32} : (memref<4x8x4x8xi32, 2 : i32>, memref<128x1024xi32, 1 : i32>)
            ...
          }
          ...
          air.herd_terminator
        }
        ...
        air.segment_terminator
      }
      air.launch_terminator
    }
    ```

    Output:
    ```mlir
    ...
    air.channel @channel_8 [1, 1]
    ...
    air.channel @channel_0 [1, 1] {broadcast_shape = [1, 4]}
    ...
    %0 = air.launch async [%async_token_0, %async_token_3, %async_token_6] (%arg0, %arg1) in (%arg2=%c4, %arg3=%c4) args(%arg4=%results_5, %arg5=%results, %arg6=%results_2) : memref<512x512xi32>, memref<512x1024xi32>, memref<1024x512xi32> attributes {id = 3 : i32} {
      ...
      %2 = scf.for %arg7 = %c0_7 to %c1024 step %c256 iter_args(%arg8 = %1) -> (!air.async.token) {
        ...
        %17 = air.channel.put async [%async_token_8, %arg8]  @channel_8[] (%arg5[%results_9, %arg7] [%c128, %c256] [%c1024, %c1]) : (memref<512x1024xi32>)
        ...
      }
      ...
      %16 = air.segment @segment_0 async  args(%arg7=%arg0, %arg8=%arg1, %arg9=%arg4, %arg10=%arg5, %arg11=%arg6) : index, index, memref<512x512xi32>, memref<512x1024xi32>, memref<1024x512xi32> attributes {id = 2 : i32} {
        ...
        %18 = scf.for %arg12 = %c0_32 to %c1024_33 step %c256_34 iter_args(%arg13 = %17) -> (!air.async.token) {
          %49 = air.channel.get async [%arg13, %arg13]  @channel_8[] (%results_40[%c0_32, %arg12] [%c128_30, %c256_34] [%c1024_33, %c1_29]) : (memref<128x1024xi32, 1 : i32>)
          ...
        }
        ...
        %23 = scf.for %arg12 = %c0_47 to %c128_50 step %c4_48 iter_args(%arg13 = %22) -> (!air.async.token) {
          ...
          %49 = air.channel.put async [%async_token_160, %async_token_39, %arg13]  @channel_0[] (%results_40[%c0_163, %c0_162, %results_161] [%c4_48, %c32, %c8] [%c8, %c1024_46, %c1_49]) : (memref<128x1024xi32, 1 : i32>)
          ...
        }
        ...
        %47 = air.herd @herd_0 async [%async_token_39, %async_token_41, %async_token_43]  tile (%arg12, %arg13) in (%arg14=%c4_31, %arg15=%c4_31) args(%arg16=%results_40, %arg17=%results_42, %arg18=%results_44) : memref<128x1024xi32, 1 : i32>, memref<1024x128xi32, 1 : i32>, memref<128x128xi32, 1 : i32> attributes {id = 1 : i32} {
          ...
          %50 = scf.for %arg19 = %c0_155 to %c128_159 step %c4_156 iter_args(%arg20 = %49) -> (!air.async.token) {
            ...
            %57 = air.channel.get async [%async_token_170, %async_token_168, %arg20]  @channel_0[%arg12, %arg13] (%results_171[%c0_155] [%c1024_154] [%c1_158]) : (memref<4x8x4x8xi32, 2 : i32>)
            ...
          }
          ...
          air.herd_terminator
        }
        air.segment_terminator
      }
      air.launch_terminator
    }
    ```
  }];
  let options = [
    Option<"clShimDmaChannelsPerCol", "shim-dma-channels-per-col", "int",
           /*default=*/"2",
           "Number of physical DMA channels per direction per shim tile "
           "column. Used by auto-packet-switching detection to determine "
           "when channel count exceeds physical capacity.">
  ];
}

def AIROverrideMemRefMemorySpace : Pass<"air-override-memref-memory-space", "ModuleOp"> {
  let summary = "Force all memrefs allocated within code region to have the specified memory space.";
  let constructor = "xilinx::air::createAIROverrideMemRefMemorySpacePass()";
  let description = [{
    Experimental pass. Force all memrefs allocated within a specified code region
    to have the specified memory space. Allocs that already have an explicitly set
    non-default memory space (i.e., not L3/0) are preserved and not overridden.
  }];
  let options = [
    Option<"clMemorySpace", "memory-space", "unsigned", /*default=*/"0",
           "Memory space to override to.">,
    Option<"clScope", "scope", "std::string",
            /*default=*/"\"launch\"",
            "AIR hierarchy scope to perform the transform under. Must be one of [herd, segment, launch, func].">
  ];
}

def AIRMergeUnrolledDevices : Pass<"air-merge-unrolled-devices", "ModuleOp"> {
  let summary = "Merge unrolled segment devices back into a single device";
  let constructor = "xilinx::air::createAIRMergeUnrolledDevicesPass()";
  let description = [{
    This pass merges multiple aie.device operations that were created from
    segment unrolling back into a single aie.device. The tiles from each
    source device are offset horizontally based on their unroll index.
    
    The pass identifies related devices using the naming convention
    `{segment_name}_{unroll_x}_{unroll_y}` and the `segment_unroll_x/y`
    attributes, then:
    
    1. Computes the bounding box width of each source device based on device type
    2. Creates a merged device with the computed full device type
    3. Clones all ops, offsetting tile columns by (unroll_x * width)
    4. Merges the airrt.segment_metadata entries
    5. Removes the original unrolled device ops
    
    Example:
    
    Input:
    ```mlir
    aie.device(npu2_4col) @segment_with_unroll_0_0 { ... tile(0,2) ... }
    aie.device(npu2_4col) @segment_with_unroll_1_0 { ... tile(0,2) ... }
    ```
    
    Output:
    ```mlir
    aie.device(npu2) @segment_with_unroll {
      // From segment_with_unroll_0_0 (no offset)
      %tile_0_2 = aie.tile(0, 2)  
      // From segment_with_unroll_1_0 (offset by 4 columns)
      %tile_4_2 = aie.tile(4, 2)
      ...
    }
    ```
  }];
}


#endif // AIR_CONVERSION_PASSES
