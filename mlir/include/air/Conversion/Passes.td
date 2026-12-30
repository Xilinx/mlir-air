//===- Passes.td -------------------------------------------*- tablegen -*-===//
//
// Copyright (C) 2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef AIR_CONVERSION_PASSES
#define AIR_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def ParallelToHerd : Pass<"air-par-to-herd", "ModuleOp"> {
  let summary = "Convert parallel loops to air.herd";
  let constructor = "xilinx::air::createParallelToHerdPass()";
  let description =  [{
    This pass converts parallel loop operations to air `herd` operations. The
    parallel loops can be `scf.parallel` or `affine.parallel` operations with 1
    or 2 dimensional iteration spaces. The iteration space of the parallel loop
    will be normalized and will become the spacial iteration space of the new
    `herd`. If nested parallel loops are present then the `depth` option can
    to used to specify which loop depth to convert.
  }];
  let options = [
    Option<"clAssignDepth", "depth", "int",
          /*default=*/"-2",
          "Given a nest of parallel for loops, which depth to map to air.herd. "
          "-1 means converting the innermost parallel loop; any other negative "
          "value means converting all parallel loops">,
    Option<"clFirstDim", "first-dim", "int",
          /*default=*/"0",
          "Which herd dimension to map to first. Can be zero or one. If set to "
          "zero, the 0th dimension of the scf.parallel will be mapped to the x "
          "dimension of the herd. If set to one, the 0th dimension of the "
          "scf.parallel will be mapped to the y dimension of the herd.">
  ];
}

def ParallelToLaunch : Pass<"air-par-to-launch", "ModuleOp"> {
  let summary = "Convert parallel loops to air.launch";
  let constructor = "xilinx::air::createParallelToLaunchPass()";
  let description =  [{
    This pass converts parallel loop operations to air `launch` operations. The
    parallel loops can be `scf.parallel` or `affine.parallel` operations. The
    iteration space of the parallel loops will be normalized and will become the
    iteration space of the new `launch`. If nested parallel loops are present
    then the `depth` option can to used to specify which loop depth to convert.
    An air `segment` operation can optionally be inserted at the top level of
    the generated `launch` operations with the `has-air-segment` option.
  }];
  let options = [
    Option<"clAssignDepth", "depth", "int",
          /*default=*/"-2",
          "Given a nest of parallel for loops, which depth to map to air.launch"
          "-1 means converting the innermost parallel loop; any other negative "
          "value means converting all parallel loops">,
    Option<"clHasSegment", "has-air-segment", "bool", /*default=*/"false",
           "Whether to create an air.segment op in generated air.launch "
           "regions">,
  ];
}

def CopyToDma : Pass<"air-copy-to-dma", "ModuleOp"> {
  let summary = "Convert memcpy to air.dma_memcpy_nd";
  let constructor = "xilinx::air::createCopyToDmaPass()";
  let description =  [{
    Converts memory operations to optimize data transfer through Direct Memory 
    Access (DMA) operations.
  }];
}

def AIRToAsync : Pass<"air-to-async", "ModuleOp"> {
  let summary = "AIR dialect lowering";
  let constructor = "xilinx::air::createAIRToAsyncPass()";
  let description = [{
  }];
}

def AIRLowering : Pass<"air-to-std", "ModuleOp"> {
  let summary = "AIR dialect lowering";
  let constructor = "xilinx::air::createAIRLoweringPass()";
  let description = [{
    This pass converts AIR dialect herd launch operations into loop nests
    representing the host-side control program for the herd. It also converts
    AIR dialect memcpy operations into AIRRt memcpy operations.

    **Example: A 1x1 herd copying a 1024xi32 vector from L3 memory into an L1 buffer**

    **Input**

    ```mlir
      module {
        func.func @f(%arg0: memref<1024xi32>, %arg1: memref<1024xi32>) {
          %c1 = arith.constant 1 : index
          air.herd @herd_0  tile (%arg2, %arg3) in (%arg4=%c1, %arg5=%c1) args(%arg6=%arg0, %arg7=%arg1) : memref<1024xi32>, memref<1024xi32> attributes {x_loc = 1 : i32, y_loc = 1 : i32} {
            %alloc = memref.alloc() : memref<1024xi32, 2>
            air.dma_memcpy_nd (%alloc[] [] [], %arg6[] [] []) {id = 1 : i32} : (memref<1024xi32, 2>, memref<1024xi32>)
            memref.dealloc %alloc : memref<1024xi32, 2>
            air.herd_terminator
          }
          return
        }
      }
    ```

    **Output**

    ```mlir
      func.func @f(%arg0: memref<1024xi32>, %arg1: memref<1024xi32>) {
        %c1 = arith.constant 1 : index
        %h = airrt.herd_load "herd_0" : i64
        affine.for %arg2 = 0 to 1 {
          affine.for %arg3 = 0 to 1 {
            %alloc = memref.alloc() : memref<1024xi32, 2>
            %c1_i32 = arith.constant 1 : i32
            %0 = arith.index_cast %arg3 : index to i64
            %1 = arith.index_cast %arg2 : index to i64
            %c0_i64 = arith.constant 0 : i64
            %c1_i64 = arith.constant 1 : i64
            airrt.dma_memcpy_nd(%c1_i32, %0, %1, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c1_i64], [%c0_i64, %c0_i64, %c0_i64]) : (i32, i64, i64, memref<1024xi32>, [i64, i64, i64, i64], [i64, i64, i64, i64], [i64, i64, i64])
            memref.dealloc %alloc : memref<1024xi32, 2>
          } {air.herd = "inner"}
        } {air.herd = "outer"}
        return
      }
    ```
  }];
}

//===----------------------------------------------------------------------===//
// Custom version of upstream LinalgToFunc
//===----------------------------------------------------------------------===//

def AIRLinalgToFunc : Pass<"air-linalg-to-func", "ModuleOp"> {
  let summary = "Convert the operations from the linalg dialect into the "
                "function calls";
  let constructor = "xilinx::air::createAIRLinalgToFuncPass()";
  let dependentDialects = ["func::FuncDialect", "memref::MemRefDialect"];
  let options = [
    Option<"clLinkWith", "link-with", "std::string",
          /*default=*/"\"\"",
           "Path to the object file containing the functions that will be "
           "called in place of the linalg operations.">,
    Option<"clDeriveLibraryCall", "derive-library-call", "bool",
          /*default=*/"false",
           "Derive a callee name from the operation and its operand types when "
           "the op does not carry one, instead of emitting MLIR's "
           "\"op_has_no_registered_library_name\" placeholder. Only ops with no "
           "library_call attribute are affected. Off by default: the placeholder "
           "is the symbol every hand-written kernel in this tree currently "
           "exports, so turning this on requires renaming them to match.">
  ];
}

def AIRToAIE : Pass<"air-to-aie", "ModuleOp"> {
  let summary = "Lower air.segment and air.herd to the AIE dialect";
  let constructor = "xilinx::air::createAIRToAIEPass()";
  let options = [
    Option<"clRowOffset", "row-offset", "unsigned", /*default=*/"1",
           "The default start row for any herds without 'y_loc' attribute.">,
    Option<"clColOffset", "col-offset", "unsigned", /*default=*/"1",
           "The default start column for any herds without 'x_loc' attribute.">,
    Option<"clEmitWhileLoop", "emit-while-loop", "bool",
           /*default=*/"false",
           "Emit a while(1) around the herd code in generated AIR.core ops.">,
    Option<"clEmitHerdLock", "emit-herd-lock", "bool",
           /*default=*/"false",
           "Acquire and release a lock at the start and end of herd execution. "
           "The default is to acquire lock 0 with value zero and release it "
           "with value 0. "
           "There is currently no way to override the default behavior.">,
    Option<"clTestPatterns", "test-patterns", "std::string",
          /*default=*/"\"\"",
           "Test the given patterns.">,
    Option<"clDevice", "device", "std::string",
          /*default=*/"\"xcvc1902\"",
           "AIE device to target.">,
    Option<"clUseObjFifo", "use-objectfifo", "bool",
           /*default=*/"false",
           "Choose whether to lower data movement ops to aie.objectFifo, or "
           "directly to aie.locks.">,
    Option<"clOutputElf", "output-elf", "bool",
           /*default=*/"false",
           "Target a static TXN binary (full ELF). A herd's runtime scalar "
           "operands then go through mlir-aie scratchpad parameters rather "
           "than a control-plane RTP write, which a static TXN cannot encode. "
           "Off by default: the RTP path is correct everywhere else, and the "
           "host contract differs -- an unwritten scratchpad parameter reads "
           "as zero instead of failing.">,
    Option<"clGenerateShimDMA", "generate-shim-dma", "bool",
           /*default=*/"false",
           "Choose whether to schedule shim data movement via generating AIE "
           "shim DMA program, or AIR runtime.">,
    Option<"clInsertTracePacketFlow", "insert-trace-packet-flow", "bool",
          /*default=*/"false",
          "Create packet routed traces for cores and memtiles">,
    ListOption<"clTraceTiles", "trace-tiles", "std::string",
          "With insert-trace-packet-flow, trace only these core tiles, each "
          "given as col:row, the column that of the merged device when a "
          "segment is unrolled. A tile listed is traced even where the south "
          "channels below it look taken by data flows.">,
    Option<"clUseLockRaceConditionFix", "use-lock-race-condition-fix", "bool",
          /*default=*/"false",
          "Switch to enable a fix for lock race condition, which protects "
          "against the risk of race condition, at the cost of inserting extra "
          "dummy DMA BDs">,
    Option<"clUseLockRaceConditionFixV2", "use-lock-race-condition-fix-v2",
          "bool", /*default=*/"false",
          "Enable daisy-chained lock emission for shared L2 buffers "
          "with multi-writer + single-reader (fan-in) or single-writer + "
          "multi-reader (fan-out) sub-region access patterns. Emits 1 capacity "
          "lock + N init=0 signal locks per buffer chain, serializing writers "
          "(or readers) via the chain to prevent concurrent-access races on "
          "the memtile DMA. Mutually exclusive with use-lock-race-condition-fix. "
          "Requires upstream to preserve the shared L2 buffer (typically via "
          "`air.no_split` on the alloc).">,
    Option<"clUseLockRaceConditionFixAuto", "use-lock-race-condition-fix-auto",
          "bool", /*default=*/"false",
          "Pick a lock race fix per shared L2 buffer: "
          "use-lock-race-condition-fix when each transfer on its many side has "
          "a channel of its own, the plain counted lock when a channel moves "
          "several of them, and the chain locks of "
          "use-lock-race-condition-fix-v2 only for a buffer whose extra BDs do "
          "not fit the memtile's BD pool. Mutually exclusive with the other "
          "two.">,
    Option<"clStackSize", "stack-size", "unsigned", /*default=*/"2048",
          "Stack size in bytes to allocate per AIE core. Must be large enough "
          "to hold the full call chain stack depth including callee frames. "
          "Default is 2048 bytes.">,
  ];
  let description = [{
    This pass converts AIR dialect `herd` and `segment` operations into AIE
    dialect modules and AIRRt dialect metadata.

    One AIE dialect module is generated for each `segment` in the input
    module. Any `herd` without a parent `segment` will will also generate
    an AIE dialect module as if the `herd` has an implicit segment.

    For each `herd` in a segment a 2d array of `aie.tile` operations is
    generated. The physical placement of the tiles is specified using the
    `herd` operation placement attributes or with `row-offset` and `col-offset`
    options to the pass. `aie.core` operations are generated for each `aie.tile`
    and the `herd` body is cloned into each core. 

    After generating `aie.core` operations, several other conversions are run:

    * `memref.alloc` operations returning L1 memory are converted into static
    allocations using `aie.buffer` operations.

    * `dma_memcpy_nd` operations in each core are lowered to `aie.mem`
    operations to perform the transfers and `aie.locks` are allocated to
    synchronize between the cores and the tile DMAs. As part of this 
    conversion tile DMA schedules and channel allocations are generated
    for the `aie.mem` bodies. L3 or L2 DMA channels are allocated for
    sending or receiving data to the tile DMAs. `aie.flow` operations
    are allocated to connect the DMAs.

    * `affine.if` operations with tile id operands are specialized, as these
    are now constants. This allows an upstream user or transformation to
    specialize parts of each `aie.core` according to its location in the herd.

    * `air.execute` and `air.wait_all` operations are optimized away or
    transformed into sequential code.
 
    The pass will insert AIRRt metadata into the original module to describe the
    segments, herds and DMA allocations that were generated in the AIE dialect
    output modules. Runtime code for configuration and control of segments is
    generated from the AIRRt metadata by the `air-to-std` pass.

    **Example: A 1x1 herd copying a 1024xi32 vector from L3 memory into an L1 buffer**

    **Input**

    ```mlir
      func.func @f(%arg0: memref<1024xi32>, %arg1: memref<1024xi32>) {
        %c1 = arith.constant 1 : index
        air.herd @herd_0  tile (%arg2, %arg3) in (%arg4=%c1, %arg5=%c1) args(%arg6=%arg0, %arg7=%arg1) : memref<1024xi32>, memref<1024xi32> {
          %alloc = memref.alloc() : memref<1024xi32, 2>
          air.dma_memcpy_nd (%alloc[] [] [], %arg6[] [] []) {id = 1 : i32} : (memref<1024xi32, 2>, memref<1024xi32>)
          memref.dealloc %alloc : memref<1024xi32, 2>
          air.herd_terminator
        }
        return
      }
    ```

    **Output**

    The AIE resource allocation,
    ```mlir
    module @aie.segment_0 {
      %0 = aie.tile(1, 1)
      %1 = aie.tile(2, 0)
      %2 = aie.lock(%0, 0)
      %3 = aie.buffer(%0) {sym_name = "buf0"} : memref<1024xi32, 2>
      aie.flow(%1, DMA : 0, %0, DMA : 0)
    ```
    the AIE DMA program,
    ```mlir
    %4 = aie.mem(%0) {
      %6 = aie.dma_start(S2MM, 0, ^bb1, ^bb2)
    ^bb1:  // 2 preds: ^bb0, ^bb1
      aie.use_lock(%2, Acquire, 0)
      aie.dma_bd(%3 : memref<1024xi32, 2>, 0, 1)
      aie.use_lock(%2, Release, 1)
      cf.br ^bb1
    ^bb2:  // pred: ^bb0
      aie.end
    }
    ```
    the AIE Core program,
    ```mlir
    %5 = aie.core(%0) {
      cf.br ^bb1
    ^bb1:  // pred: ^bb0
      cf.br ^bb2
    ^bb2:  // pred: ^bb1
      aie.use_lock(%2, Acquire, 1)
      aie.use_lock(%2, Release, 0)
      aie.end
    }
    ```
    and the AIRRt metadata,
    ```mlir
    airrt.module_metadata{
      airrt.segment_metadata attributes {sym_name = "segment_0"}{
        airrt.herd_metadata {dma_allocations = [{channel = 2 : i64, col = 0 : i64, id = 1 : i64, location = 2 : i64, row = 0 : i64} ], sym_name = "herd_0"}
      }
    }
    ```
  }];
}

def AIRToAIEDirect : Pass<"air-to-aie-direct", "ModuleOp"> {
  let summary = "Lower a placed AIR module straight to an aie.device with its runtime sequence";
  let constructor = "xilinx::air::createAIRToAIEDirectPass()";
  let description = [{
    Builds a model of the program and emits the aie.device and runtime
    sequence the air-to-aie and NPU stages would give. A module with a
    construct the pass does not lower is left unchanged and tagged with
    `air.direct_unsupported`, naming the construct.
  }];
  let options = [
    Option<"clDevice", "device", "std::string", /*default=*/"\"npu2\"",
           "AIE device to target.">,
    Option<"clOutputElf", "output-elf", "bool", /*default=*/"false",
           "Target a full ELF: the runtime sequence is renamed "
           "<device>_sequence and a device named main runs it.">,
    Option<"clStackSize", "stack-size", "unsigned", /*default=*/"2048",
           "Stack size of each core, unless its herd asks for one "
           "(stack_size).">,
    Option<"clEmitWhileLoop", "emit-while-loop", "bool", /*default=*/"true",
           "Run each core's herd body in an endless loop; otherwise once.">,
    Option<"clCoalesceShimDma", "coalesce-shim-dma", "bool",
           /*default=*/"false",
           "Merge consecutive contiguous host transfers of a launch that "
           "keeps its shim DMA order (air.preserve_shim_dma_order) on one "
           "subchannel into one.">,
    Option<"clTraceSize", "trace-size", "unsigned", /*default=*/"0",
           "Trace the cores and memtiles into a buffer of this many bytes; "
           "0 traces nothing.">,
    Option<"clTraceOffset", "trace-offset", "unsigned", /*default=*/"0",
           "Byte offset of the trace buffer.">,
    ListOption<"clTraceTiles", "trace-tiles", "std::string",
          "With trace-size, trace only these core tiles, each col:row.">,
  ];
}

def AIRL1BankPlacement : Pass<"air-l1-bank-placement", "ModuleOp"> {
  let summary = "Keep the buffers a kernel accesses together in different L1 banks";
  let constructor = "xilinx::airrt::createAIRL1BankPlacementPass()";
  let description = [{
    A core memory is split into banks (4 x 16 KB on AIE2P); two accesses to one
    bank in one cycle stall. A kernel declared with
    `air.spread_operands_across_banks` reads and writes the buffers it is
    passed together, so this pass places the L1 buffers of every core calling
    one: the buffers passed together by each such call share as few bank bytes
    as possible, then the layout ends as low as possible. Buffers may straddle
    a bank boundary, which aiecc's own bank-aware allocation does not do, and
    the other buffers of the tile are packed after them. Spreading can leave
    gaps the default packing would not, which a kernel whose accesses do not
    collide pays for and does not win back: it is the kernel's declaration that
    asks for it. The pass sets `address` on every buffer of those tiles and
    leaves tiles with fewer than two such buffers, more than seven, or a buffer
    already placed, alone.
  }];
}

def AIRCtrlPktShimSharing : Pass<"air-ctrl-pkt-shim-sharing", "ModuleOp"> {
  let summary = "Let control packets share the shim input channels of a design";
  let constructor = "xilinx::airrt::createAIRCtrlPktShimSharingPass()";
  let description = [{
    Prepares a lowered design (devices with runtime sequences, as airrt-to-npu
    leaves them) to be configured by control packets (aiecc
    --load-pdi-to-ctrl-pkt). The control overlay needs a shim MM2S channel in
    every column it configures; a design that feeds its memtiles through both
    MM2S channels of a column leaves it none. The packets of the overlay can
    share a channel with packet-switched application data, since they flow
    only while a configuration loads or is torn down:

    - every shim input -- a circuit-switched flow or the packet flows out of
      a shim MM2S channel -- becomes packet routes between named endpoints
      (`aie.route_endpoint`, `aie.route`), each pinned to the channel it used:
      a circuit takes a packet id free in its device, a packet flow keeps its
      id unless a tile controller owns it, in which case its tasks and the
      receiving BDs that filter on it move to a free one. The receiving
      `aie.dma_start` names its endpoint (one per channel, which merged packet
      routes share), and the runtime tasks on the channel carry the header.
      An input stays as it is where it cannot be rewritten whole: a core or
      host issues on it by channel and BD id, a packet flow keeps its header,
      a broadcast branch ends at a core's stream port, or a receiving channel
      also takes a stream that stays. The pass fails if no packet id is left;
    - the column control overlay is generated
      (aie-generate-column-control-overlay, with its configuration transport);
    - each overlay shim channel lists the application shim inputs of its
      column as allowed to share it (`aie.shareable_with`).
  }];
  let options = [
    Option<"clMulticastSpan", "multicast-span", "unsigned", /*default=*/"1",
           "Columns of each control multicast of the overlay (as "
           "aie-generate-column-control-overlay)">
  ];
}

def AIRRtToNpu : Pass<"airrt-to-npu", "ModuleOp"> {
  let summary = "Lower AIRRt dialect to AIEX.npu dialect";
  let constructor = "xilinx::airrt::createAIRRtToNpuPass()";
  let description =  [{
    Converts the runtime program, described in AIRRt dialect, into 
    instruction sequence specific to the SHIM DMA controllers on Ryzen AI 
    platform.

    Example:

    Input:
    ```mlir
    module {
      aie.device(npu1_1col) {
        ...
        aie.shim_dma_allocation @airMemcpyId78(S2MM, 0, 0)
        memref.global "public" @airMemcpyId78 : memref<32x128xi32, 1>
        ...
        aie.shim_dma_allocation @airMemcpyId19(MM2S, 0, 0)
        memref.global "public" @airMemcpyId19 : memref<32x256xi32, 1>
        ...
        aie.shim_dma_allocation @airMemcpyId15(MM2S, 0, 2)
        memref.global "public" @airMemcpyId15 : memref<256x32xi32, 1>
        ...
      } {sym_name = "segment_0"}
      ...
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
    }
    ```

    Output:
    ```mlir
    module {
      aie.device(npu1_1col) {
        ...
        aie.shim_dma_allocation @airMemcpyId78(S2MM, 0, 0)
        memref.global "public" @airMemcpyId78 : memref<32x128xi32, 1>
        ...
        aie.shim_dma_allocation @airMemcpyId19(MM2S, 0, 0)
        memref.global "public" @airMemcpyId19 : memref<32x256xi32, 1>
        ...
        aie.shim_dma_allocation @airMemcpyId15(MM2S, 0, 2)
        memref.global "public" @airMemcpyId15 : memref<256x32xi32, 1>
        ...
        func.func @matmul_512x512_1024xi32__dispatch_0_matmul_512x512x1024_i32() {
          ...
          aiex.npu.dma_memcpy_nd(0, 0, %arg0[0, 0, 0, 0][4, 4, 32, 256][0, 256, 1024]) {id = 0 : i64, metadata = @airMemcpyId19} : memref<512x1024xi32>
          aiex.npu.dma_memcpy_nd(0, 0, %arg0[0, 0, 128, 0][4, 4, 32, 256][0, 256, 1024]) {id = 1 : i64, metadata = @airMemcpyId19} : memref<512x1024xi32>
          aiex.npu.dma_memcpy_nd(0, 0, %arg0[0, 0, 256, 0][4, 4, 32, 256][0, 256, 1024]) {id = 2 : i64, metadata = @airMemcpyId19} : memref<512x1024xi32>
          aiex.npu.dma_memcpy_nd(0, 0, %arg0[0, 0, 384, 0][4, 4, 32, 256][0, 256, 1024]) {id = 3 : i64, metadata = @airMemcpyId19} : memref<512x1024xi32>
          ...
          aiex.npu.dma_memcpy_nd(0, 0, %arg1[0, 0, 0, 0][4, 2, 512, 32][128, 262144, 512]) {id = 0 : i64, metadata = @airMemcpyId15} : memref<1024x512xi32>
          aiex.npu.dma_memcpy_nd(0, 0, %arg1[0, 0, 0, 0][4, 2, 512, 32][128, 262144, 512]) {id = 1 : i64, metadata = @airMemcpyId15} : memref<1024x512xi32>
          aiex.npu.dma_memcpy_nd(0, 0, %arg1[0, 0, 0, 0][4, 2, 512, 32][128, 262144, 512]) {id = 2 : i64, metadata = @airMemcpyId15} : memref<1024x512xi32>
          aiex.npu.dma_memcpy_nd(0, 0, %arg1[0, 0, 0, 0][4, 2, 512, 32][128, 262144, 512]) {id = 3 : i64, metadata = @airMemcpyId15} : memref<1024x512xi32>
          ...
          aiex.npu.dma_memcpy_nd(0, 0, %arg2[0, 0, 0, 0][4, 4, 32, 128][65536, 128, 512]) {id = 8 : i64, metadata = @airMemcpyId78} : memref<512x512xi32>
          ...
          return
        }
      } {sym_name = "segment_0"}
    }
    ```

  }];
  let options =
      [Option<"clTraceSize", "trace-size", "unsigned",
              /*default=*/"0",
              "Trace buffer size for cores and memtiles (in bytes)">,
       Option<"clTraceOffset", "trace-offset", "unsigned",
              /*default=*/"0", "Trace buffer offset appended to ddr_id=2">,
       Option<"clOutputElf", "output-elf", "bool",
              /*default=*/"false",
              "Enable ELF output mode. When set, generates a main aie.device "
              "wrapper with configure/run ops.">,
       Option<
           "clUnrollFeedLoops", "unroll-feed-loops", "bool",
           /*default=*/"false",
           "Unroll the host loops with a constant trip count (up to 256) "
           "that free feeds without awaiting them, and free those feeds at "
           "the end of their trip; in a loop that stays, await a feed before "
           "its free. A free in a loop body otherwise hands its descriptor to "
           "the next iteration's configure while the feed may still be "
           "queued.">,
       Option<"clMergeContiguousFeeds", "merge-contiguous-feeds", "bool",
              /*default=*/"false",
              "After constant host loops are unrolled, merge a channel's "
              "unawaited linear feeds that continue one another in host memory "
              "into one task (a phase-by-phase weight stream, say, which would "
              "otherwise fill the shim task queue).">,
       Option<
           "clCoalesceShimDma", "coalesce-shim-dma", "bool",
           /*default=*/"false",
           "Coalesce consecutive contiguous shim DMA transfers on the same "
           "channel (marked air.preserve_shim_dma_order) into a single wide "
           "transfer, reducing the number of host-issued DMA task "
           "configure/start/await triplets. Opt-in: this reorders a channel's "
           "paced feeds ahead of the sibling-channel interleave, so enable it "
           "only for feeds verified numerically equivalent when coalesced.">];
  let dependentDialects = ["xilinx::AIEX::AIEXDialect",
                           "mlir::affine::AffineDialect"];
}

def InsertEmptyLaunchOverHerd : Pass<"air-insert-launch-around-herd", "ModuleOp"> {
  let summary = "Insert launch op (and optionally segment op) around herd op";
  let constructor = "xilinx::air::createInsertEmptyLaunchOverHerdPass()";
  let description =  [{
    This pass inserts an air.launch over air.herd, where an air.launch 
    is always inserted, and an air.segment is inserted only if 
    insertSegment is set to true.
  }];
  let options = [
    Option<"clInsertSegment", "insert-segment", "bool",
          /*default=*/"false",
           "Option to insert an air.segment around the herd. ">,
  ];
}

def AIRRankToLaunch : Pass<"air-rank-to-launch", "ModuleOp"> {
  let summary = "Serialize air.rank into scf.for loops";
  let constructor = "xilinx::air::createAIRRankToLaunchPass()";
  let description = [{
    This pass lowers `air.rank` operations by serializing them into
    `scf.for` loops. Each iteration of the loop corresponds to one
    rank (device) executing the body sequentially. The rank index
    is threaded into the enclosed operations as loop induction variables.

    After this pass, no `air.rank` operations remain in the IR.
  }];
}

def AIRWrapFuncWithParallelPass : Pass<"air-wrap-func-with-parallel", "ModuleOp"> {
  let summary = "Wraps the body of a given func.func operation inside an scf.parallel loop.";
  let constructor = "xilinx::air::createAIRWrapFuncWithParallelPass()";
  let description = [{
    Wraps the body of a given func.func operation inside an scf.parallel loop.
    The function's last 2N arguments are the N grid sizes followed by the N
    grid indices, as triton-shared appends them; memref and scalar arguments
    before them are left alone. The loop's upper bounds come from
    `loop-bounds`, its induction variables replace the N index arguments, and
    it wraps all existing operations.

    Only an entry point is wrapped: a function the module calls is left as it
    is. The pass runs on the module because deciding that reads every function.
  }];
  let options = [
    ListOption<"clLoopBounds", "loop-bounds", "unsigned",
               "Specify upper bounds for scf.parallel loops",
               "llvm::cl::ZeroOrMore">,
    ListOption<"clActualSizes", "actual-sizes", "unsigned",
               "Actual data sizes per launch dimension (for DMA padding). "
               "Attached as 'air.actual_sizes' on the created loop.",
               "llvm::cl::ZeroOrMore">,
    ListOption<"clTileSizes", "tile-sizes", "unsigned",
               "Tile size per launch dimension: how far one step of the "
               "dimension moves the data (for DMA padding, when the offsets "
               "do not show it). Attached as 'air.tile_sizes' on the created "
               "loop.",
               "llvm::cl::ZeroOrMore">,
  ];
}

#endif
