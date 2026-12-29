//===- AIR.td ----------------------------------------------*- tablegen -*-===//
//
// Copyright (C) 2020-2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef AIR_OPS
#define AIR_OPS

include "mlir/IR/OpBase.td"
include "air/Dialect/AIR/AIROpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/TilingInterface.td"

class air_Op<string mnemonic, list<Trait> traits = []> :
    Op<air_Dialect, mnemonic, traits>;

def air_UniverseAllocOp : air_Op<"universe.alloc", [Pure]>,
    Arguments<(ins Index:$capacity)>,
    Results<(outs air_Universe:$universe)> {
  let summary = "Allocate a universe of devices";
  let description = [{
    Creates an `!air.universe` value representing a bounded pool of
    `capacity` devices or hosts. The universe value is consumed by
    `air.rank` to constrain the physical pool from which rank instances
    are scheduled.
  }];
  let assemblyFormat = "`(` $capacity `)` attr-dict";
}

def air_RankOp : air_Op<"rank", [air_AsyncOpInterface,
                                  air_HierarchyInterface,
                                  AttrSizedOperandSegments,
                                  IsolatedFromAbove,
                                  AffineScope,
                                  DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getEntrySuccessorOperands", "getSuccessorInputs", "getRegionInvocationBounds"]>,
                                  SingleBlockImplicitTerminator<"RankTerminatorOp">]>,
                         Arguments<(ins OptionalAttr<SymbolNameAttr>:$sym_name,
                                        Variadic<air_AsyncToken>:$async_dependencies,
                                        Optional<air_Universe>:$universe,
                                        Variadic<Index>:$sizes,
                                        Variadic<AnyType>:$rank_operands)>,
                         Results<(outs Optional<air_AsyncToken>:$async_token)> {
  let summary = "Multi-device rank";
  let description = [{
    Represents a communicating world of rank instances, where each instance
    corresponds to a complete GPU device or a CPU host process. `air.rank`
    is the outermost hierarchy level, sitting above `air.launch`.

    The operation defines an N-dimensional iteration space. Each point is a
    rank instance. The body is `IsolatedFromAbove`; values are passed via
    explicit kernel operands.

    An optional `universe` operand of type `!air.universe` constrains the
    physical pool from which rank instances are scheduled.
  }];

  let regions = (region SizedRegion<1>:$body);

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "ValueRange":$sizes,"ValueRange":$rankOperands)>,
    OpBuilder<(ins "ValueRange":$async_dependencies,
      "ValueRange":$sizes,"ValueRange":$rankOperands,
      CArg<"bool", "false">:$is_async,
      CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs)>,
    OpBuilder<(ins "ValueRange":$async_dependencies,
      "Value":$universe,
      "ValueRange":$sizes,"ValueRange":$rankOperands,
      CArg<"bool", "false">:$is_async,
      CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs)>
  ];
  let hasCustomAssemblyFormat = 1;
  let extraClassDeclaration = [{
    ArrayRef<BlockArgument> getIds();
    ArrayRef<BlockArgument> getSize();
    OperandRange getSizeOperands();
    unsigned getNumKernelOperands();
    OperandRange getKernelOperands();
    Value getKernelOperand(unsigned i);
    ArrayRef<BlockArgument> getKernelArguments();
    BlockArgument getKernelArgument(unsigned i);
    unsigned getNumDims();
    int32_t getId() {
      if (auto id_attr = (*this)->getAttrOfType<IntegerAttr>("id")) {
        return id_attr.getInt();
      }
      return -1;
    }

    /// Return the kernel argument that corresponds to the given operand.
    /// Return an "empty" block argument if the given value is not a kernel
    /// operand.
    BlockArgument getTiedKernelArgument(Value Oper) {
      auto kernelOperands = getKernelOperands();
      auto it = llvm::find(kernelOperands, Oper);
      if (it == kernelOperands.end())
        return {};
      return getKernelArgument(std::distance(kernelOperands.begin(), it));
    }
    /// Return the operand that corresponds to the given kernel argument.
    /// Return "nullptr" if the given block argument is not a kernel argument
    /// of this op.
    Value getTiedKernelOperand(BlockArgument bbArg) {
      auto args = getKernelArguments();
      auto it = llvm::find(args, bbArg);
      if (it == args.end())
        return {};
      return getKernelOperand(std::distance(args.begin(), it));
    }

    /// Append the given values to kernel operands.
    void appendKernelOperands(ValueRange operands){
      getRankOperandsMutable().append(operands);
      for (auto oper : operands){
        getBody().addArgument(oper.getType(), getLoc());
      }
    }
  }];
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def air_RankTerminatorOp : air_Op<"rank_terminator", [HasParent<"RankOp">,
                                                       Pure,
                                                       Terminator]>,
                                   Arguments<(ins)>, Results<(outs)> {
  let summary = "Terminator for `air.rank`.";
  let description = [{
    A terminator operation for the body of `air.rank` operations.
    `air.rank` operations are not expected to return any value so the
    terminator takes no operands.
  }];
  let assemblyFormat = "attr-dict";
}

def air_LaunchOp : air_Op<"launch", [air_AsyncOpInterface,
                                     air_HierarchyInterface,
                                     AttrSizedOperandSegments,
                                     IsolatedFromAbove,
                                     AffineScope,
                                     DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getEntrySuccessorOperands", "getSuccessorInputs", "getRegionInvocationBounds"]>,
                                     SingleBlockImplicitTerminator<"LaunchTerminatorOp">]>,
                          Arguments<(ins OptionalAttr<SymbolNameAttr>:$sym_name,
                                         Variadic<air_AsyncToken>:$async_dependencies,
                                         Variadic<Index>:$sizes,
                                         Variadic<AnyType>:$launch_operands)>,
                          Results<(outs Optional<air_AsyncToken>:$async_token)> {
  let summary = "Launch";
  let description = [{
    Launch
  }];

  let regions = (region SizedRegion<1>:$body);

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "ValueRange":$sizes,"ValueRange":$launch_operands)>,
    OpBuilder<(ins "ValueRange":$async_dependencies,
      "ValueRange":$sizes,"ValueRange":$launch_operands,
      CArg<"bool", "false">:$is_async,
      CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs)>
  ];
  let hasCustomAssemblyFormat = 1;
  let extraClassDeclaration = [{
    ArrayRef<BlockArgument> getIds();
    ArrayRef<BlockArgument> getSize();
    OperandRange getSizeOperands();
    unsigned getNumKernelOperands();
    OperandRange getKernelOperands();
    Value getKernelOperand(unsigned i);
    ArrayRef<BlockArgument> getKernelArguments();
    BlockArgument getKernelArgument(unsigned i);
    unsigned getNumDims();
    int32_t getId() {
      if (auto id_attr = (*this)->getAttrOfType<IntegerAttr>("id")) {
        return id_attr.getInt();
      }
      return -1;
    }
    
    /// Return the kernel argument that corresponds to the given operand.
    /// Return an "empty" block argument if the given value is not a kernel
    /// operand.
    BlockArgument getTiedKernelArgument(Value Oper) {
      auto kernelOperands = getKernelOperands();
      auto it = llvm::find(kernelOperands, Oper);
      if (it == kernelOperands.end())
        return {};
      return getKernelArgument(std::distance(kernelOperands.begin(), it));
    }
    /// Return the operand that corresponds to the given kernel argument.
    /// Return "nullptr" if the given block argument is not a kernel argument
    /// of this op.
    Value getTiedKernelOperand(BlockArgument bbArg) {
      auto args = getKernelArguments();
      auto it = llvm::find(args, bbArg);
      if (it == args.end())
        return {};
      return getKernelOperand(std::distance(args.begin(), it));
    }

    /// Append the given values to kernel operands.
    void appendKernelOperands(ValueRange operands){
      getLaunchOperandsMutable().append(operands);
      for (auto oper : operands){
        getBody().addArgument(oper.getType(), getLoc());
      }
    }
  }];
  let hasCanonicalizer = 1;
}

def air_LaunchTerminatorOp : air_Op<"launch_terminator", [HasParent<"LaunchOp">,
                                                          Pure,
                                                          Terminator]>,
                                    Arguments<(ins)>, Results<(outs)> {
  let summary = "Terminator for `air.launch`.";
  let description = [{
    A terminator operation for the body of `air.launch` operations.
    `air.launch` operations are not expected to return any value so the
    terminator takes no operands.
  }];
  let assemblyFormat = "attr-dict";
}

def air_SegmentOp : air_Op<"segment", [air_AsyncOpInterface,
                                           air_HierarchyInterface,
                                           AttrSizedOperandSegments,
                                           IsolatedFromAbove,
                                           AffineScope,
                                           DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getEntrySuccessorOperands", "getSuccessorInputs", "getRegionInvocationBounds"]>,
                                           SingleBlockImplicitTerminator<"SegmentTerminatorOp">]>,
                        Arguments<(ins OptionalAttr<SymbolNameAttr>:$sym_name,
                                       Variadic<air_AsyncToken>:$async_dependencies,
                                       Variadic<Index>:$sizes,
                                       Variadic<AnyType>:$segment_operands)>,
                        Results<(outs Optional<air_AsyncToken>:$async_token)> {
  let summary = "Segment";
  let description = [{
    Segment
  }];

  let regions = (region SizedRegion<1>:$body);

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "ValueRange":$sizes,"ValueRange":$segment_operands)>,
    OpBuilder<(ins "ValueRange":$async_dependencies,
      "ValueRange":$sizes,"ValueRange":$segment_operands,
      CArg<"bool", "false">:$is_async,
      CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs)>
  ];
  let hasCustomAssemblyFormat = 1;
  let extraClassDeclaration = [{
    ArrayRef<BlockArgument> getIds();
    ArrayRef<BlockArgument> getSize();
    OperandRange getSizeOperands();
    unsigned getNumKernelOperands();
    OperandRange getKernelOperands();
    Value getKernelOperand(unsigned i);
    ArrayRef<BlockArgument> getKernelArguments();
    BlockArgument getKernelArgument(unsigned i);
    unsigned getNumDims();
    int32_t getId() {
      if (auto id_attr = (*this)->getAttrOfType<IntegerAttr>("id")) {
        return id_attr.getInt();
      }
      return -1;
    }
    static StringRef getColOffsetAttrName() { return "x_loc"; }
    static StringRef getRowOffsetAttrName() { return "y_loc"; }
    std::optional<uint64_t> getColOffset() {
      auto name = getColOffsetAttrName();
      if (auto a = (*this)->getAttrOfType<IntegerAttr>(name)) {
        return a.getInt();
      }
      return std::optional<uint64_t>();
    }
    std::optional<uint64_t> getRowOffset() {
      auto name = getRowOffsetAttrName();
      if (auto a = (*this)->getAttrOfType<IntegerAttr>(name)) {
        return a.getInt();
      }
      return std::optional<uint64_t>();
    }
    static StringRef getNumColsAttrName() { return "x_size"; }
    static StringRef getNumRowsAttrName() { return "y_size"; }
    std::optional<uint64_t> getNumCols() {
      auto name = getNumColsAttrName();
      if (auto a = (*this)->getAttrOfType<IntegerAttr>(name)) {
        return a.getInt();
      }
      return std::optional<uint64_t>();
    }
    std::optional<uint64_t> getNumRows() {
      auto name = getNumRowsAttrName();
      if (auto a = (*this)->getAttrOfType<IntegerAttr>(name)) {
        return a.getInt();
      }
      return std::optional<uint64_t>();
    }
    /// Return the kernel argument that corresponds to the given operand.
    /// Return an "empty" block argument if the given value is not a kernel
    /// operand.
    BlockArgument getTiedKernelArgument(Value Oper) {
      auto kernelOperands = getKernelOperands();
      auto it = llvm::find(kernelOperands, Oper);
      if (it == kernelOperands.end())
        return {};
      return getKernelArgument(std::distance(kernelOperands.begin(), it));
    }
    /// Return the operand that corresponds to the given kernel argument.
    /// Return "nullptr" if the given block argument is not a kernel argument
    /// of this op.
    Value getTiedKernelOperand(BlockArgument bbArg) {
      auto args = getKernelArguments();
      auto it = llvm::find(args, bbArg);
      if (it == args.end())
        return {};
      return getKernelOperand(std::distance(args.begin(), it));
    }

    /// Append the given values to kernel operands.
    void appendKernelOperands(ValueRange operands){
      getSegmentOperandsMutable().append(operands);
      for (auto oper : operands){
        getBody().addArgument(oper.getType(), getLoc());
      }
    }
  }];
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def air_SegmentTerminatorOp : air_Op<"segment_terminator", [HasParent<"SegmentOp">,
                                                      Pure, Terminator]>,
    Arguments<(ins)>, Results<(outs)> {
  let summary = "Terminator for air segment regions.";
  let description = [{
    A terminator operation for the body of `air.segment` operations.
    `air.segment` operations are not expected to return any value so the
    terminator takes no operands.
  }];
  let assemblyFormat = "attr-dict";
}

def air_HerdOp : air_Op<"herd", [air_AsyncOpInterface,
                                 air_HierarchyInterface,
                                 AttrSizedOperandSegments,
                                 IsolatedFromAbove,
                                 AffineScope,
                                 DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getEntrySuccessorOperands", "getSuccessorInputs", "getRegionInvocationBounds"]>,
                                 SingleBlockImplicitTerminator<"HerdTerminatorOp">]>,
                        Arguments<(ins OptionalAttr<SymbolNameAttr>:$sym_name,
                                       OptionalAttr<StrAttr>:$link_with,
                                       Variadic<air_AsyncToken>:$async_dependencies,
                                       Variadic<Index>:$sizes,
                                       Variadic<AnyType>:$herd_operands)>,
                        Results<(outs Optional<air_AsyncToken>:$async_token)> {
  let summary = "Herd";
  let description = [{
    Define and run a 1D or 2D array of tiles as an AIR Herd.
  }];

  let regions = (region SizedRegion<1>:$body);

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "ValueRange":$sizes,"ValueRange":$herd_operands)>,
    OpBuilder<(ins "ValueRange":$async_dependencies,
      "ValueRange":$sizes,
      "ValueRange":$herd_operands,
      CArg<"bool", "false">:$is_async,
      CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs)>
  ];
  let hasCustomAssemblyFormat = 1;
  let extraClassDeclaration = [{
    ArrayRef<BlockArgument> getIds();
    ArrayRef<BlockArgument> getSize();
    OperandRange getSizeOperands();
    unsigned getNumKernelOperands();
    OperandRange getKernelOperands();
    Value getKernelOperand(unsigned i);
    ArrayRef<BlockArgument> getKernelArguments();
    BlockArgument getKernelArgument(unsigned i);
    unsigned getNumDims();
    int32_t getId() {
      if (auto id_attr = (*this)->getAttrOfType<IntegerAttr>("id")) {
        return id_attr.getInt();
      }
      return -1;
    }
    static StringRef getColOffsetAttrName() { return "x_loc"; }
    static StringRef getRowOffsetAttrName() { return "y_loc"; }
    std::optional<uint64_t> getColOffset() {
      auto name = getColOffsetAttrName();
      if (auto a = (*this)->getAttrOfType<IntegerAttr>(name)) {
        return a.getInt();
      }
      return std::optional<uint64_t>();
    }
    std::optional<uint64_t> getRowOffset() {
      auto name = getRowOffsetAttrName();
      if (auto a = (*this)->getAttrOfType<IntegerAttr>(name)) {
        return a.getInt();
      }
      return std::optional<uint64_t>();
    }
    uint64_t getNumCols();
    uint64_t getNumRows();

    /// Return the kernel argument that corresponds to the given operand.
    /// Return an "empty" block argument if the given value is not a kernel
    /// operand.
    BlockArgument getTiedKernelArgument(Value Oper) {
      auto kernelOperands = getKernelOperands();
      auto it = llvm::find(kernelOperands, Oper);
      if (it == kernelOperands.end())
        return {};
      return getKernelArgument(std::distance(kernelOperands.begin(), it));
    }
    /// Return the operand that corresponds to the given kernel argument.
    /// Return "nullptr" if the given block argument is not a kernel argument
    /// of this op.
    Value getTiedKernelOperand(BlockArgument bbArg) {
      auto args = getKernelArguments();
      auto it = llvm::find(args, bbArg);
      if (it == args.end())
        return {};
      return getKernelOperand(std::distance(args.begin(), it));
    }

    /// Append the given values to kernel operands.
    void appendKernelOperands(ValueRange operands){
      getHerdOperandsMutable().append(operands);
      for (auto oper : operands){
        getBody().addArgument(oper.getType(), getLoc());
      }
    }
  }];
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def air_HerdTerminatorOp : air_Op<"herd_terminator", [HasParent<"HerdOp">,
                                                      Pure, Terminator]>,
                                   Arguments<(ins)>, Results<(outs)> {
  let summary = "Terminator for air herd regions.";
  let description = [{
    A terminator operation for the body of `air.herd` operations.
    `air.herd` operations are not expected to return any value so the
    terminator takes no operands.
  }];
  let assemblyFormat = "attr-dict";
}

def air_DmaMemcpyNdOp: air_Op<"dma_memcpy_nd",
                        [air_AsyncOpInterface,
                         air_MemcpyInterface,
                         AttrSizedOperandSegments]> {
  let summary = "dma operator";
  let arguments = (
    ins Variadic<air_AsyncToken>:$async_dependencies,
        Arg<AnyRankedOrUnrankedMemRef, "destination memref",
            [MemWriteAt<0, FullEffect>]>:$dst,
        Variadic<Index>:$dynamic_dst_offsets,
        Variadic<Index>:$dynamic_dst_sizes,
        Variadic<Index>:$dynamic_dst_strides,
        Arg<AnyRankedOrUnrankedMemRef, "source memref",
            [MemReadAt<0, FullEffect>]>:$src,
        Variadic<Index>:$dynamic_src_offsets,
        Variadic<Index>:$dynamic_src_sizes,
        Variadic<Index>:$dynamic_src_strides,
        DenseI64ArrayAttr:$static_dst_offsets,
        DenseI64ArrayAttr:$static_dst_sizes,
        DenseI64ArrayAttr:$static_dst_strides,
        DenseI64ArrayAttr:$static_src_offsets,
        DenseI64ArrayAttr:$static_src_sizes,
        DenseI64ArrayAttr:$static_src_strides,
        OptionalAttr<DenseI32ArrayAttr>:$pad_before,
        OptionalAttr<DenseI32ArrayAttr>:$pad_after,
        OptionalAttr<I64Attr>:$src_rank,
        OptionalAttr<I64Attr>:$dst_rank
  );
  let results = (outs Optional<air_AsyncToken>:$async_token);
  let assemblyFormat = [{
    custom<AsyncDependencies>(type($async_token), $async_dependencies)
    `(` $dst ``
        custom<DynamicIndexList>($dynamic_dst_offsets, $static_dst_offsets)
        custom<DynamicIndexList>($dynamic_dst_sizes, $static_dst_sizes)
        custom<DynamicIndexList>($dynamic_dst_strides, $static_dst_strides) `,`
        $src ``
        custom<DynamicIndexList>($dynamic_src_offsets, $static_src_offsets)
        custom<DynamicIndexList>($dynamic_src_sizes, $static_src_sizes)
        custom<DynamicIndexList>($dynamic_src_strides, $static_src_strides) `)`
    attr-dict `:` `(` type($dst) `,` type($src) `)`
  }];
  let description = [{
    N-dimensional strided bulk copy between two memrefs.

    Optional `src_rank` / `dst_rank` integer attributes name a peer rank in the
    enclosing `air.rank` scope. When present, the corresponding memref is
    interpreted as living on rank R's symmetric heap rather than on the local
    process. These attributes are only valid for `air.symmetric`-tagged memref
    allocations and require an enclosing `air.rank`. Lowering for these
    attributes will be added by a future GPU pass (planned: `air-cross-rank-
    dma-to-mgpu`); this PR introduces only the IR surface and verifier rules.
  }];
  let extraClassDeclaration = [{
    Value getSrcMemref() { return getSrc(); }
    Value getDstMemref() { return getDst(); }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedSrcOffsets() {
      return ::mlir::getMixedValues(getStaticSrcOffsets(),
                                    getDynamicSrcOffsets(), getContext());
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedSrcSizes() {
      return ::mlir::getMixedValues(getStaticSrcSizes(),
                                    getDynamicSrcSizes(), getContext());
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedSrcStrides() {
      return ::mlir::getMixedValues(getStaticSrcStrides(),
                                    getDynamicSrcStrides(), getContext());
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedDstOffsets() {
      return ::mlir::getMixedValues(getStaticDstOffsets(),
                                    getDynamicDstOffsets(), getContext());
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedDstSizes() {
      return ::mlir::getMixedValues(getStaticDstSizes(),
                                    getDynamicDstSizes(), getContext());
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedDstStrides() {
      return ::mlir::getMixedValues(getStaticDstStrides(),
                                    getDynamicDstStrides(), getContext());
    }
    /// Replace one of the access-pattern lists wholesale, updating both the
    /// static array and the matching variadic operand group.
    void setMixedSrcOffsets(::llvm::ArrayRef<::mlir::OpFoldResult> values);
    void setMixedSrcSizes(::llvm::ArrayRef<::mlir::OpFoldResult> values);
    void setMixedSrcStrides(::llvm::ArrayRef<::mlir::OpFoldResult> values);
    void setMixedDstOffsets(::llvm::ArrayRef<::mlir::OpFoldResult> values);
    void setMixedDstSizes(::llvm::ArrayRef<::mlir::OpFoldResult> values);
    void setMixedDstStrides(::llvm::ArrayRef<::mlir::OpFoldResult> values);
    int32_t getId() {
      if (auto id_attr = (*this)->getAttrOfType<IntegerAttr>("id")) {
        return id_attr.getInt();
      }
      return -1;
    }
    bool hasPadding() {
      return getPadBefore().has_value();
    }
    bool hasCrossRank() {
      return getSrcRank().has_value() || getDstRank().has_value();
    }
  }];
  let builders = [
    // Mixed static/dynamic builder; the preferred way to construct this op.
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes,
                   "::mlir::ValueRange":$async_dependencies,
                   "::mlir::Value":$dst,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$dst_offsets,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$dst_sizes,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$dst_strides,
                   "::mlir::Value":$src,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$src_offsets,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$src_sizes,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$src_strides,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_before,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_after)>,
    // All-dynamic builder, for callers that already hold index Values.
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes,
                   "::mlir::ValueRange":$async_dependencies,
                   "::mlir::Value":$dst,
                   "::mlir::ValueRange":$dst_offsets,
                   "::mlir::ValueRange":$dst_sizes,
                   "::mlir::ValueRange":$dst_strides,
                   "::mlir::Value":$src,
                   "::mlir::ValueRange":$src_offsets,
                   "::mlir::ValueRange":$src_sizes,
                   "::mlir::ValueRange":$src_strides,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_before,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_after)>
  ];
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def air_WaitAllOp: air_Op<"wait_all", [air_AsyncOpInterface]> {
  let arguments = (ins Variadic<air_AsyncToken>:$async_dependencies);
  let results = (
    outs Optional<air_AsyncToken>:$async_token
  );

  let summary = "wait for all operator";
  let description = [{
    Wait for all async tokens before preceding.
  }];
  let assemblyFormat = [{
    custom<AsyncDependencies>(type($async_token), $async_dependencies) attr-dict
  }];
  let extraClassDeclaration = [{
    int32_t getId() {
      if (auto id_attr = (*this)->getAttrOfType<IntegerAttr>("id")) {
        return id_attr.getInt();
      }
      return -1;
    }
  }];
  let hasCanonicalizer = 1;
}

// AIR counting tokens (formal/docs/SEMANTICS.md, D90)

def air_TokenAllocOp : air_Op<"token.alloc", [MemoryEffects<[MemAlloc<DefaultResource>]>]> {
  let summary = "Create a counting token bound to a buffer";
  let description = [{
    A counter bound to the buffer `memref`, starting at `init`. Cores that
    hand that buffer to each other in turn acquire and release the token
    (`air.token.acquire`, `air.token.release`). It is created outside the
    herds that use it and passed to them through `args`, so every core uses
    the same counter. On the NPU it is a lock of the buffer's tile, and every
    core and DMA using it must be next to that tile.

    ```mlir
    %full  = air.token.alloc %buf : memref<192xbf16, 2 : i32>
    %empty = air.token.alloc %buf init(1) : memref<192xbf16, 2 : i32>
    ```
  }];
  let arguments = (ins AnyMemRef:$memref,
                   DefaultValuedAttr<I64Attr, "0">:$init);
  let results = (outs air_Token:$token);
  let assemblyFormat = [{
    $memref (`init` `(` $init^ `)`)? attr-dict `:` type($memref)
  }];
  let hasVerifier = 1;
}

def air_TokenAcquireOp : air_Op<"token.acquire", [air_AsyncOpInterface]> {
  let summary = "Wait until a counting token holds an amount, and take it";
  let description = [{
    Waits until the count of `token` is at least `amount` (default 1), then
    subtracts it. Everything ordered before the release that lets it through
    is ordered before everything ordered after it. Without a result it
    blocks; with one, the result fires once the amount is taken.

    ```mlir
    air.token.acquire %empty
    %t = air.token.acquire async [%dep] %full amount(2)
    ```
  }];
  let arguments = (ins Variadic<air_AsyncToken>:$async_dependencies,
                   air_Token:$token,
                   DefaultValuedAttr<I64Attr, "1">:$amount);
  let results = (outs Optional<air_AsyncToken>:$async_token);
  let assemblyFormat = [{
    custom<AsyncDependencies>(type($async_token), $async_dependencies)
    $token (`amount` `(` $amount^ `)`)? attr-dict
  }];
  let hasVerifier = 1;
}

def air_TokenReleaseOp : air_Op<"token.release", [air_AsyncOpInterface]> {
  let summary = "Add an amount to a counting token";
  let description = [{
    Adds `amount` (default 1) to the count of `token`, which may let a
    waiting `air.token.acquire` through. Without a result it blocks until its
    dependencies are done; with one, the result fires once the amount is
    added.

    ```mlir
    air.token.release %full
    %t = air.token.release async [%dep] %empty amount(2)
    ```
  }];
  let arguments = (ins Variadic<air_AsyncToken>:$async_dependencies,
                   air_Token:$token,
                   DefaultValuedAttr<I64Attr, "1">:$amount);
  let results = (outs Optional<air_AsyncToken>:$async_token);
  let assemblyFormat = [{
    custom<AsyncDependencies>(type($async_token), $async_dependencies)
    $token (`amount` `(` $amount^ `)`)? attr-dict
  }];
  let hasVerifier = 1;
}

// AIR channel

def air_ChannelOp : air_Op<"channel",
                           [Symbol, SymbolName, air_AttrBasedSymbolVisibility]>,
    Arguments<(ins SymbolNameAttr:$sym_name,
                   DefaultValuedAttr<I64ArrayAttr, "{}">:$size,
                   DefaultValuedAttr<StrAttr, "\"npu_dma_stream\"">:$channel_type)> {
  let assemblyFormat = [{
    $sym_name $size attr-dict
  }];
  let summary = "Channel for data movement.";
  let description = [{
    Operation to represent a communication channel as a point-to-point connection between two memrefs.
    The array following the channel name symbol represents the channel's dimensional sizes. Default
    size, with empty size array, is 1. The data movement mechanism that the channel uses is controlled
    by the `channel_type` attribute.

    ### Channel Types
    The `channel_type` attribute is a string that determines the mechanism used for data movement.
    Values are namespaced by backend: NPU (AIE) channels use the `npu_` prefix; GPU channels use
    the `gpu_` prefix.

    NPU (AIE) channel types:

    - **"npu_dma_stream"** (default):
      Use DMA engines to send and receive data, with routing performed over a streaming interconnect.
    - **"npu_dma_packet"**:
      Use DMA engines to send and receive data, with routing performed over a packet-switched network.
    - **"npu_cascade"**:
      Use processor cores to send and receive data via cascade connections between adjacent tiles.
    - **"npu_core_stream"**:
      The herd-side end is a core's stream port, named by `air.channel.stream_get` or
      `air.channel.stream_put` and read or written by the kernel itself. The other end is a
      DMA put or get on L2 or L3. The core gets no buffer descriptor and no lock for it.
      A `core_port` integer attribute pins the port; otherwise ports are handed out in order.
    - **"npu_mmio"**:
      Use host-side MMIO writes (e.g. `aiex.npu.blockwrite`) issued from the runtime
      sequence to deliver a constant payload directly into a tile-local L1 buffer.
      No DMA channel, no shim allocation, no flow is reserved.
      Verifier-enforced constraints on the put/get sites:
        * the `put` source memref must live in L3 (`memory_space=0`);
        * the `get` destination memref must live in L1 (`memory_space=2`).
      The lowering further requires the put source to be a constant
      `memref.get_global`. The consumer-side `get` lowers to a no-op
      because the L1 buffer is already populated when the core begins executing.

    GPU channel types:

    - **"gpu_symmetric_heap"**:
      Cross-GPU messaging through the symmetric heap runtime
      (`runtime_lib/airgpu/symmetric_heap.{h,cpp}`). The channel must be enclosed
      by an `air.rank` op; the put/get sites use rank indices to address peer
      heaps. Lowering will be added by a future GPU pass (planned:
      `air-gpu-channel-to-mgpu`) which expands put/get to peer-mapped
      `mgpuMemcpy` calls plus a barrier; this PR introduces only the IR
      surface and verifier rules.

    ### Broadcasting
    If a channel broadcasts to multiple destinations, the optional `broadcast_shape` attribute
    annotates the output sizes after broadcasting. Broadcasting follows NumPy's broadcasting rules.

    ### Packet ids
    A packet-switched channel (`channel_type = "npu_dma_packet"`) may pin explicit routing ids
    via the optional `packet_ids` array attribute (each id in `[0, 31]`, unique). One
    `aie.packet_flow` is emitted per id:

    - **N ids to one destination:** all ids route to the same buffer; a later demux hop keys off
      the header carried by the payload.
    - **N ids to N destinations:** destination `i` is routed with `packet_ids[i]`, an indexed
      fan-out landing each slice on a distinct, statically-known id.

    The compute core writes the routing id into the packet header word of the payload, so the DMA
    engine does not stamp/filter these ids; the flows only install switchbox routing entries.
    Without `packet_ids` a packet channel gets a single auto-assigned id.

    Example:

    ```mlir
    // An array of 4 x 4 streaming DMA channels (NPU)
    air.channel @channel_0 [4, 4] {channel_type = "npu_dma_stream"}

    // A streaming DMA channel broadcasting to 4 destinations (NPU)
    air.channel @channel_1 [1, 1] {broadcast_shape = [1, 4], channel_type = "npu_dma_stream"}

    // An array of 1 x 4 streaming DMA channels broadcasting to 4 x 4 destinations (NPU).
    // Broadcasting follows NumPy's rules.
    air.channel @channel_2 [1, 4] {broadcast_shape = [4, 4], channel_type = "npu_dma_stream"}

    // A packet-switched DMA channel (NPU)
    air.channel @channel_3 [] {channel_type = "npu_dma_packet"}

    // A cascade channel using core-to-core cascade connections (NPU)
    air.channel @channel_4 [] {channel_type = "npu_cascade"}

    // An MMIO channel: the put writes a constant from host into L1 of each
    // get's destination tile via runtime-sequence blockwrites (NPU)
    air.channel @channel_5 [] {channel_type = "npu_mmio"}

    // A cross-GPU channel through the symmetric heap (GPU). Must appear inside
    // an air.rank scope; the indices on put/get encode the peer rank.
    air.channel @channel_6 [] {channel_type = "gpu_symmetric_heap"}

    // A packet-switched channel pinning two routing ids (NPU)
    air.channel @channel_7 [] {channel_type = "npu_dma_packet", packet_ids = [1, 4]}
    ```
  }];
  let extraClassDeclaration = [{
    bool isBroadcast() {
      if(auto attr = getOperation()->getAttrOfType<ArrayAttr>("broadcast_shape"))
        return true;
      else
        return false;
    }
    int getBroadcastDimension();
    ArrayAttr getBroadcastShape() {
      return getOperation()->getAttrOfType<ArrayAttr>("broadcast_shape");
    }
    ArrayAttr getPacketIDs() {
      return getOperation()->getAttrOfType<ArrayAttr>("packet_ids");
    }
    int getBroadcastNum() {
      int broadcastNum = 1;
      if (isBroadcast())
        for (auto bShape : getOperation()->getAttrOfType<ArrayAttr>("broadcast_shape")) {
          auto attr = llvm::dyn_cast<IntegerAttr>(bShape).getInt();
          broadcastNum *= attr;
        }
      return broadcastNum;
    }
    int getBufferResources() {
      if(auto attr = getOperation()->getAttrOfType<IntegerAttr>("buffer_resources"))
        return llvm::dyn_cast<IntegerAttr>(attr).getInt();
      else
        return 1;
    }
    int getBundleSize() {
      int size = 1;
      for (auto i : getSize())
        size *= llvm::dyn_cast<IntegerAttr>(i).getInt();
      return size;
    }
  }];
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def air_ChannelPutOp : air_Op<"channel.put", [air_AsyncOpInterface, air_ChannelEndInterface,
                                              air_MemcpyInterface, 
                                              air_ChannelInterface, 
                                              AttrSizedOperandSegments,
                                              // The channel's own state.
                                              MemoryEffects<[MemRead, MemWrite]>,
                                              DeclareOpInterfaceMethods<TilingInterface,
                                                ["getIterationDomain",
                                                "getLoopIteratorTypes",
                                                "getResultTilePosition",
                                                "getTiledImplementation"
                                                ]>]>,
    Arguments<(ins Variadic<air_AsyncToken>:$async_dependencies,
        FlatSymbolRefAttr:$chan_name,
        Variadic<Index>:$indices,
        Arg<AnyRankedOrUnrankedMemRef, "source memref", [MemRead]>:$src,
        Variadic<Index>:$dynamic_src_offsets,
        Variadic<Index>:$dynamic_src_sizes,
        Variadic<Index>:$dynamic_src_strides,
        // Runtime destination select for a packet demux: the index, along the
        // channel's broadcast dimension, of the consumer this packet is for --
        // the same index the matching get is at. Present only on a put that
        // ORIGINATES a routing header; a forwarding hop leaves it unset. The
        // compiler allocates the packet id for that destination and emits the
        // header store, so the design never names a wire id.
        Optional<Index>:$dest,
        DenseI64ArrayAttr:$static_src_offsets,
        DenseI64ArrayAttr:$static_src_sizes,
        DenseI64ArrayAttr:$static_src_strides,
        OptionalAttr<DenseI32ArrayAttr>:$pad_before,
        OptionalAttr<DenseI32ArrayAttr>:$pad_after)>,
    Results<(outs Optional<air_AsyncToken>:$async_token)> {
  let summary = "Push for air channels.";
  let description = [{
    The `air.channel.put` operation represents a **push** (send) operation that copies data from a
    source memref into a specified channel.

    This operation models one-way data movement into a channel endpoint, enabling asynchronous
    communication between producer and consumer operations. It is typically paired with
    `air.channel.get` operations on the receiving side.

    ### Semantics
    - The source data is specified by the `src` memref, along with its associated
      `src_offsets`, `src_sizes`, and `src_strides` which describe the subview being transferred.
    - The channel being targeted is identified by the symbol referenced by `chan_name`.
    - The channel must have been declared earlier via an `air.channel` operation.
    - The operation may be asynchronous: if an async token is produced, it can be used to
      synchronize with subsequent dependent operations.
    - The specific channel it operates on, when `chan_name` references an array of channels, is
      identified by `indices`.
    - Optionally, `pad_before` and `pad_after` specify constant zero-padding to apply per
      dimension during the DMA transfer. This maps to hardware DMA buffer descriptor padding
      on AIE memtile DMAs.

    ### Interfaces
    - Implements `air_AsyncOpInterface`, allowing it to participate in async dependency chains.
    - Implements `air_MemcpyInterface`, enabling it to behave like a DMA/memcpy operation.
    - Implements `air_ChannelInterface`, allowing inspection of channel properties.

    ### Example

    ```mlir
    // Send a 4x4 tile from %src into channel @chan_0
    air.channel.put @chan_0(%src[%c0, %c0][%c4, %c4][%c1, %c1]) : (memref<16x16xf32>)

    // Asynchronous put with dependency on %t0
    %t1 = air.channel.put async [%t0] @chan_1(%src[%c8, %c0][%c4, %c4][%c1, %c1]) : (memref<16x16xf32>)

    // Put with padding: read 13 elements, pad 2 before and 1 after
    air.channel.put @chan_2(%src[%c0] [13] [%c1])
        {pad_before = array<i32: 2>, pad_after = array<i32: 1>} : (memref<16xi32>)
    ```
  }];
  let assemblyFormat = [{
    custom<AsyncDependencies>(type($async_token), $async_dependencies)
    $chan_name `[` ($indices^)? `]`
    `(` $src ``
        custom<DynamicIndexList>($dynamic_src_offsets, $static_src_offsets)
        custom<DynamicIndexList>($dynamic_src_sizes, $static_src_sizes)
        custom<DynamicIndexList>($dynamic_src_strides, $static_src_strides) `)`
    (`dest` `(` $dest^ `)`)?
    attr-dict `:` `(` type($src) `)`
  }];
  let extraClassDeclaration = [{
    Value getMemref() { return getSrc(); }
    Value getSrcMemref() { return getSrc(); }
    Value getDstMemref() { return nullptr; }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedSrcOffsets() {
      return ::mlir::getMixedValues(getStaticSrcOffsets(),
                                    getDynamicSrcOffsets(), getContext());
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedSrcSizes() {
      return ::mlir::getMixedValues(getStaticSrcSizes(),
                                    getDynamicSrcSizes(), getContext());
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedSrcStrides() {
      return ::mlir::getMixedValues(getStaticSrcStrides(),
                                    getDynamicSrcStrides(), getContext());
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedOffsets() {
      return getMixedSrcOffsets();
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedSizes() {
      return getMixedSrcSizes();
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedStrides() {
      return getMixedSrcStrides();
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedDstOffsets() {
      emitOpError("does not have DstOffsets"); llvm_unreachable("unreachable");
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedDstSizes() {
      emitOpError("does not have DstSizes"); llvm_unreachable("unreachable");
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedDstStrides() {
      emitOpError("does not have DstStrides"); llvm_unreachable("unreachable");
    }
    /// Replace one of the access-pattern lists wholesale, updating both the
    /// static array and the matching variadic operand group.
    void setMixedSrcOffsets(::llvm::ArrayRef<::mlir::OpFoldResult> values);
    void setMixedSrcSizes(::llvm::ArrayRef<::mlir::OpFoldResult> values);
    void setMixedSrcStrides(::llvm::ArrayRef<::mlir::OpFoldResult> values);
    void setMixedOffsets(::llvm::ArrayRef<::mlir::OpFoldResult> v) {
      setMixedSrcOffsets(v);
    }
    void setMixedSizes(::llvm::ArrayRef<::mlir::OpFoldResult> v) {
      setMixedSrcSizes(v);
    }
    void setMixedStrides(::llvm::ArrayRef<::mlir::OpFoldResult> v) {
      setMixedSrcStrides(v);
    }
    int32_t getId() {
      if (auto id_attr = (*this)->getAttrOfType<IntegerAttr>("id")) {
        return id_attr.getInt();
      }
      return -1;
    }
    bool hasPadding() {
      return getPadBefore().has_value() || getPadAfter().has_value();
    }
  }];
  let builders = [
    // Mixed static/dynamic builders; the preferred way to build.
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes,
                   "::mlir::ValueRange":$async_dependencies,
                   "::mlir::FlatSymbolRefAttr":$chan_name,
                   "::mlir::ValueRange":$indices,
                   "::mlir::Value":$src,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$src_offsets,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$src_sizes,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$src_strides,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_before,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_after)>,
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes,
                   "::mlir::ValueRange":$async_dependencies,
                   "::llvm::StringRef":$chan_name,
                   "::mlir::ValueRange":$indices,
                   "::mlir::Value":$src,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$src_offsets,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$src_sizes,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$src_strides,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_before,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_after), [{
      build($_builder, $_state, resultTypes, async_dependencies,
            ::mlir::SymbolRefAttr::get($_builder.getContext(), chan_name),
            indices, src, src_offsets, src_sizes, src_strides,
            pad_before, pad_after);
    }]>,
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes,
                   "::mlir::ValueRange":$async_dependencies,
                   "::mlir::FlatSymbolRefAttr":$chan_name,
                   "::mlir::ValueRange":$indices,
                   "::mlir::Value":$src,
                   "::mlir::ValueRange":$src_offsets,
                   "::mlir::ValueRange":$src_sizes,
                   "::mlir::ValueRange":$src_strides,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_before,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_after)>,
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes,
                   "::mlir::ValueRange":$async_dependencies,
                   "::llvm::StringRef":$chan_name,
                   "::mlir::ValueRange":$indices,
                   "::mlir::Value":$src,
                   "::mlir::ValueRange":$src_offsets,
                   "::mlir::ValueRange":$src_sizes,
                   "::mlir::ValueRange":$src_strides,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_before,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_after), [{
      build($_builder, $_state, resultTypes, async_dependencies,
            ::mlir::SymbolRefAttr::get($_builder.getContext(), chan_name),
            indices, src, src_offsets, src_sizes, src_strides,
            pad_before, pad_after);
    }]>
  ];
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def air_ChannelGetOp : air_Op<"channel.get", [air_AsyncOpInterface, air_ChannelEndInterface,
                                              air_MemcpyInterface, 
                                              air_ChannelInterface, 
                                              AttrSizedOperandSegments,
                                              // The channel's own state.
                                              MemoryEffects<[MemRead, MemWrite]>,
                                              DeclareOpInterfaceMethods<TilingInterface,
                                                ["getIterationDomain",
                                                "getLoopIteratorTypes",
                                                "getResultTilePosition",
                                                "getTiledImplementation"
                                                ]>]>,
    Arguments<(ins Variadic<air_AsyncToken>:$async_dependencies,
        FlatSymbolRefAttr:$chan_name,
        Variadic<Index>:$indices,
        Arg<AnyRankedOrUnrankedMemRef, "destination memref", [MemWrite]>:$dst,
        Variadic<Index>:$dynamic_dst_offsets,
        Variadic<Index>:$dynamic_dst_sizes,
        Variadic<Index>:$dynamic_dst_strides,
        DenseI64ArrayAttr:$static_dst_offsets,
        DenseI64ArrayAttr:$static_dst_sizes,
        DenseI64ArrayAttr:$static_dst_strides,
        OptionalAttr<DenseI32ArrayAttr>:$pad_before,
        OptionalAttr<DenseI32ArrayAttr>:$pad_after)>,
    Results<(outs Optional<air_AsyncToken>:$async_token)> {
  let summary = "Get for air channels.";
  let description = [{
    The `air.channel.get` operation represents a **pull** (receive) operation that copies data from a
    specified channel into a destination memref.

    This operation models one-way data movement from a channel endpoint into memory, enabling
    asynchronous communication where data previously sent by a corresponding
    `air.channel.put` becomes available to the consumer.

    ### Semantics
    - The destination buffer is specified by the `dst` memref, along with its associated
      `dst_offsets`, `dst_sizes`, and `dst_strides` which describe the subview being written to.
    - The channel being read is identified by the symbol referenced by `chan_name`.
    - The channel must have been declared earlier via an `air.channel` operation.
    - The operation may be asynchronous: if an async token is produced, it can be used to
      synchronize with subsequent dependent operations.
    - The specific channel it operates on, when `chan_name` references an array of channels, is
      identified by `indices`.
    - Optionally, `pad_before` and `pad_after` specify constant zero-padding to apply per
      dimension during the DMA transfer. This maps to hardware DMA buffer descriptor padding
      on AIE memtile DMAs.

    ### Interfaces
    - Implements `air_AsyncOpInterface`, enabling participation in async dependency chains.
    - Implements `air_MemcpyInterface`, allowing it to behave like a DMA/memcpy operation.
    - Implements `air_ChannelInterface`, allowing inspection of channel properties.

    ### Example

    ```mlir
    // Receive a 4x4 tile into %dst from channel @chan_0
    air.channel.get @chan_0(%dst[%c0, %c0][%c4, %c4][%c1, %c1]) : (memref<16x16xf32>)

    // Asynchronous get with dependency on %t1
    %t2 = air.channel.get async [%t1] @chan_1(%dst[%c8, %c0][%c4, %c4][%c1, %c1]) : (memref<16x16xf32>)
    ```
  }];
  let assemblyFormat = [{
    custom<AsyncDependencies>(type($async_token), $async_dependencies)
    $chan_name `[` ($indices^)? `]`
    `(` $dst ``
        custom<DynamicIndexList>($dynamic_dst_offsets, $static_dst_offsets)
        custom<DynamicIndexList>($dynamic_dst_sizes, $static_dst_sizes)
        custom<DynamicIndexList>($dynamic_dst_strides, $static_dst_strides) `)`
    attr-dict `:` `(` type($dst) `)`
  }];
  let extraClassDeclaration = [{
    Value getMemref() { return getDst(); }
    Value getDstMemref() { return getDst(); }
    Value getSrcMemref() { return nullptr; }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedDstOffsets() {
      return ::mlir::getMixedValues(getStaticDstOffsets(),
                                    getDynamicDstOffsets(), getContext());
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedDstSizes() {
      return ::mlir::getMixedValues(getStaticDstSizes(),
                                    getDynamicDstSizes(), getContext());
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedDstStrides() {
      return ::mlir::getMixedValues(getStaticDstStrides(),
                                    getDynamicDstStrides(), getContext());
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedOffsets() {
      return getMixedDstOffsets();
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedSizes() {
      return getMixedDstSizes();
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedStrides() {
      return getMixedDstStrides();
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedSrcOffsets() {
      emitOpError("does not have SrcOffsets"); llvm_unreachable("unreachable");
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedSrcSizes() {
      emitOpError("does not have SrcSizes"); llvm_unreachable("unreachable");
    }
    ::llvm::SmallVector<::mlir::OpFoldResult> getMixedSrcStrides() {
      emitOpError("does not have SrcStrides"); llvm_unreachable("unreachable");
    }
    /// Replace one of the access-pattern lists wholesale, updating both the
    /// static array and the matching variadic operand group.
    void setMixedDstOffsets(::llvm::ArrayRef<::mlir::OpFoldResult> values);
    void setMixedDstSizes(::llvm::ArrayRef<::mlir::OpFoldResult> values);
    void setMixedDstStrides(::llvm::ArrayRef<::mlir::OpFoldResult> values);
    void setMixedOffsets(::llvm::ArrayRef<::mlir::OpFoldResult> v) {
      setMixedDstOffsets(v);
    }
    void setMixedSizes(::llvm::ArrayRef<::mlir::OpFoldResult> v) {
      setMixedDstSizes(v);
    }
    void setMixedStrides(::llvm::ArrayRef<::mlir::OpFoldResult> v) {
      setMixedDstStrides(v);
    }
    int32_t getId() {
      if (auto id_attr = (*this)->getAttrOfType<IntegerAttr>("id")) {
        return id_attr.getInt();
      }
      return -1;
    }
    bool hasPadding() {
      return getPadBefore().has_value() || getPadAfter().has_value();
    }
  }];
  let builders = [
    // Mixed static/dynamic builders; the preferred way to build.
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes,
                   "::mlir::ValueRange":$async_dependencies,
                   "::mlir::FlatSymbolRefAttr":$chan_name,
                   "::mlir::ValueRange":$indices,
                   "::mlir::Value":$dst,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$dst_offsets,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$dst_sizes,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$dst_strides,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_before,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_after)>,
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes,
                   "::mlir::ValueRange":$async_dependencies,
                   "::llvm::StringRef":$chan_name,
                   "::mlir::ValueRange":$indices,
                   "::mlir::Value":$dst,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$dst_offsets,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$dst_sizes,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$dst_strides,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_before,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_after), [{
      build($_builder, $_state, resultTypes, async_dependencies,
            ::mlir::SymbolRefAttr::get($_builder.getContext(), chan_name),
            indices, dst, dst_offsets, dst_sizes, dst_strides,
            pad_before, pad_after);
    }]>,
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes,
                   "::mlir::ValueRange":$async_dependencies,
                   "::mlir::FlatSymbolRefAttr":$chan_name,
                   "::mlir::ValueRange":$indices,
                   "::mlir::Value":$dst,
                   "::mlir::ValueRange":$dst_offsets,
                   "::mlir::ValueRange":$dst_sizes,
                   "::mlir::ValueRange":$dst_strides,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_before,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_after)>,
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes,
                   "::mlir::ValueRange":$async_dependencies,
                   "::llvm::StringRef":$chan_name,
                   "::mlir::ValueRange":$indices,
                   "::mlir::Value":$dst,
                   "::mlir::ValueRange":$dst_offsets,
                   "::mlir::ValueRange":$dst_sizes,
                   "::mlir::ValueRange":$dst_strides,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_before,
                   CArg<"::mlir::DenseI32ArrayAttr", "nullptr">:$pad_after), [{
      build($_builder, $_state, resultTypes, async_dependencies,
            ::mlir::SymbolRefAttr::get($_builder.getContext(), chan_name),
            indices, dst, dst_offsets, dst_sizes, dst_strides,
            pad_before, pad_after);
    }]>
  ];
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def air_ChannelStreamGetOp : air_Op<"channel.stream_get", [air_ChannelEndInterface]>,
    Arguments<(ins FlatSymbolRefAttr:$chan_name, Variadic<Index>:$indices)>,
    Results<(outs air_Stream:$stream)> {
  let summary = "A core's input stream port, the receiving end of a channel.";
  let description = [{
    Inside an `air.herd`, names this core's end of an `npu_core_stream`
    channel: one of the core's input stream ports. It moves no data. The
    result is passed to a kernel, which reads the port itself; lowering
    replaces it with the port number as an `i32`.

    The sending end is an ordinary `air.channel.put` on an L2 or L3 memref.
    There is no lock on the core's side: the stream's backpressure is the
    only synchronization, so the kernel must read exactly what the put sends.

    ```mlir
    %w = air.channel.stream_get @weights[%tx, %ty] : !air.stream
    func.call @kernel(%a, %w) : (memref<32x256xi8, 2>, !air.stream) -> ()
    ```
  }];
  let assemblyFormat = [{
    $chan_name `[` $indices `]` attr-dict `:` type($stream)
  }];
  let extraClassDeclaration = [{
    int32_t getId() {
      if (auto id_attr = (*this)->getAttrOfType<IntegerAttr>("id"))
        return id_attr.getInt();
      return -1;
    }
  }];
  let hasVerifier = 1;
}

def air_ChannelStreamPutOp : air_Op<"channel.stream_put", [air_ChannelEndInterface]>,
    Arguments<(ins FlatSymbolRefAttr:$chan_name, Variadic<Index>:$indices)>,
    Results<(outs air_Stream:$stream)> {
  let summary = "A core's output stream port, the sending end of a channel.";
  let description = [{
    Inside an `air.herd`, names this core's output stream port as the sending
    end of an `npu_core_stream` channel. The kernel writes the port; the
    receiving end is an ordinary `air.channel.get` on an L2 or L3 memref. See
    `air.channel.stream_get`.
  }];
  let assemblyFormat = [{
    $chan_name `[` $indices `]` attr-dict `:` type($stream)
  }];
  let extraClassDeclaration = [{
    int32_t getId() {
      if (auto id_attr = (*this)->getAttrOfType<IntegerAttr>("id"))
        return id_attr.getInt();
      return -1;
    }
  }];
  let hasVerifier = 1;
}

// AIR asynchronous region for dynamic event dispatching.

def air_ExecuteOp : air_Op<"execute", [SingleBlockImplicitTerminator<"ExecuteTerminatorOp">,
                                       air_AsyncOpInterface,
                                       DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (
    ins Variadic<air_AsyncToken>:$async_dependencies
  );
  let results = (
    outs air_AsyncToken:$async_token,
         Variadic<AnyType>:$results
  );
  let summary = "Asynchronous code region";
  let regions = (region SizedRegion<1>:$region);
  let description = [{
    Defines a code region to be dispatched asynchronously at runtime. All operations in
    the region must be executed sequentially.
  }];

  // Note: async_dependencies are printed in sorted order for ops which have
  // custom assembly formats. We can consider giving ExecuteOp custom
  // printer/parser too.
  let assemblyFormat = [{
    (` ``[` $async_dependencies^ `]`)?
    (`->` `(` type($results)^ `)`)? regions attr-dict
  }];

  let extraClassDeclaration = [{
    Block &getBody() { return getRegion().front(); }
    llvm::iplist<Operation> &getChildOps() { return getBody().getOperations(); }
    SmallVector<Operation *> getYieldedChildOps() {
      SmallVector<Operation *> ops;
      for (auto oper : getBody().getTerminator()->getOperands())
        if (oper.getDefiningOp() && getRegion().isAncestor(oper.getDefiningOp()->getParentRegion()))
          ops.push_back(oper.getDefiningOp());
      return ops;
    }
    int32_t getId() {
      if (auto id_attr = (*this)->getAttrOfType<IntegerAttr>("id")) {
        return id_attr.getInt();
      }
      return -1;
    }
  }];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def air_ExecuteTerminatorOp : air_Op<"execute_terminator", [HasParent<"ExecuteOp">,
                                                      Pure, ReturnLike, Terminator]>{
  let summary = "Terminator for air execute.";
  let description = [{
    A terminator operation for code regions that appear in the body of
    `air.execute` operation. The operation takes variable number of
    operands and produces no results. The operand number and types must
    match the signature of the `air.execute` that contains the operation.
  }];

  let arguments = (ins Variadic<AnyType>:$results);
  let builders = [OpBuilder<(ins), [{ /* nothing to do */ }]>];

  let assemblyFormat =
      [{  attr-dict ($results^ `:` type($results))? }];
}

def air_TranslateOp : air_Op<"translate",
                              [Pure, AllTypesMatch<["source", "result"]>]>,
                       Arguments<(ins AnyMemRef:$source,
                                      Index:$from_rank,
                                      Index:$to_rank,
                                      MemRefRankOf<[Index], [1]>:$heap_bases)>,
                       Results<(outs AnyMemRef:$result)> {
  let summary = "Re-express a symmetric-heap memref in another rank's address space";
  let description = [{
    Produces a memref of the same type as `$source` whose underlying
    pointer references the corresponding allocation on `$to_rank`. The
    `$source` memref is assumed to live on `$from_rank`'s symmetric heap.
    The translation is the pointer rebase

        peer_va = bases[to_rank] + (source_ptr - bases[from_rank])

    where `$heap_bases` is a 1-D memref of `index`-typed pointer values
    (per-rank symmetric-heap base addresses) obtained from the
    `mgpuGetHeapBases()` runtime hook. The host typically wraps the raw
    runtime pointer as a `memref<?xindex>` once and threads it through
    `gpu.launch_func` as a kernel argument. No data is moved; this op
    produces a value-level "view" of peer memory.

    Folds to `$source` when `$from_rank` and `$to_rank` are statically
    equal.

    Both ranks must address the same collective allocation on the
    symmetric heap (i.e. `$source` must trace back to a
    `memref.alloc {air.symmetric}`). Using this op outside that contract
    is undefined.
  }];
  let assemblyFormat =
      [{ $source `,` $from_rank `,` $to_rank `,` $heap_bases
         attr-dict `:` type($source) `,` type($heap_bases) }];
  let hasFolder = 1;
  let hasVerifier = 1;
}

def air_ChannelIssueOp
    : air_Op<"channel.issue", [air_AsyncOpInterface, AttrSizedOperandSegments,
                               MemoryEffects<[MemWrite]>]>,
      Arguments<(ins Variadic<air_AsyncToken>:$async_dependencies,
          FlatSymbolRefAttr:$chan_name, Variadic<Index>:$indices,
          Optional<AnySignlessIntegerOrIndex>:$offset, Optional<Index>:$length,
          Optional<Index>:$count, I64Attr:$issue_id)>,
      Results<(outs Optional<air_AsyncToken>:$async_token)> {
  let summary = "Start a transfer whose parameters are known only at run time";
  let description = [{
    The run-time half of a channel transfer whose offset or length is a value
    the compiler cannot place on its buffer descriptor: one a core computes,
    or a run-time scalar of the launch. The static half is the channel op
    tagged `air.device_issue = issue_id`; it moves the data. This op patches
    that transfer's buffer descriptor and starts it, through control packets.

    Where the op sits says who issues it: inside an `air.herd`, that herd's
    core; anywhere else, the host.

    - `offset`: elements to add to the static offset of the paired op.
    - `length`: the run-time extent of the paired op's outermost dimension.
    - `count`: how many times per dispatch the paired op runs, where loops
      with run-time trip counts decide it (a host chain, `air.host_chain`).

    ```mlir
    // The core starts the paired put on @wexp, `%elems` elements further in.
    air.channel.issue @wexp[] offset(%elems : i64) {issue_id = 1 : i64}
    ```
  }];
  let assemblyFormat = [{
    custom<AsyncDependencies>(type($async_token), $async_dependencies)
    $chan_name `[` ($indices^)? `]`
    (`offset` `(` $offset^ `:` type($offset) `)`)?
    (`length` `(` $length^ `)`)?
    (`count` `(` $count^ `)`)?
    attr-dict
  }];
  let hasVerifier = 1;
}

// AIR custom op, as a handle for a user-provided AIE kernel

def air_CustomOp : air_Op<"custom", [air_AsyncOpInterface,
                                 AttrSizedOperandSegments]>,
                        Arguments<(ins OptionalAttr<SymbolRefAttr>:$symbol,
                                       Variadic<air_AsyncToken>:$async_dependencies,
                                       Variadic<AnyType>:$custom_operands)>,
                        Results<(outs Optional<air_AsyncToken>:$async_token)> {
  let summary = "A handle to a user-customized op";
  let description = [{
    A placeholder operation for a user-customized op. With user-specified 
    latency value, AIR Runner is able to simulate the system-level
    performance with this op in place.
  }];

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "ValueRange":$custom_operands)>,
    OpBuilder<(ins "ValueRange":$async_dependencies,
      "ValueRange":$custom_operands,
      CArg<"bool", "false">:$is_async,
      CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs)>
  ];
  let hasCustomAssemblyFormat = 1;
}

#endif
