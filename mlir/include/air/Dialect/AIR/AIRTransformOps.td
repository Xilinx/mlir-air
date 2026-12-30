//===- AIRTransformOps.td ----------------------------------*- tablegen -*-===//
//
// Copyright (C) 2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef AIR_TRANSFORM_OPS
#define AIR_TRANSFORM_OPS

include "mlir/Dialect/Transform/IR/TransformDialect.td"
include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.td"
include "mlir/Dialect/Transform/IR/TransformTypes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/OpBase.td"

def LinalgToLibraryCallOp : Op<Transform_Dialect, "air.linalg_to_library_call",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     TransformOpInterface, TransformEachOpTrait]> {
  let summary = "Convert a linalg op to a function call (library call)";
  let description = [{
    Replaces a linalg op with a call to a function. If the `function_name`
    attribute is provided, it is used as the function name. Otherwise, the
    linalg op's `library_call` attribute is used. The function is created if
    it does not exist. If the `link_with` attribute is provided, it is used
    to link the function call to a prebuilt object that contains the 
    implementation of the function. If the linalg op is inside a herd, the 
    `link_with` attribute is propagated to the herd.

    Example:
    ```
    %matmul = transform.structured.match ops{["linalg.matmul"]} in %f : (!transform.any_op) -> !transform.any_op
    %call = transform.air.linalg_to_library_call %matmul { function_name = "my_matmul", link_with = "extern_func.o" } : (!transform.any_op) -> !transform.any_op
    ```
  }];
  let arguments = (ins TransformHandleTypeInterface:$target,
                   OptionalAttr<StrAttr>:$function_name,
                   OptionalAttr<StrAttr>:$link_with);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat =
      "$target prop-dict attr-dict `:` functional-type(operands, results)";

  let extraClassDeclaration = [{
    ::mlir::DiagnosedSilenceableFailure applyToOne(
        ::mlir::transform::TransformRewriter &rewriter,
        ::mlir::Operation *target,
        ::mlir::transform::ApplyToEachResultList &results,
        ::mlir::transform::TransformState &state);
  }];
}

// Ops implemented in mlir/lib/Conversion/ConvertToAIRPass.cpp
//

def ParToHerdOp : Op<Transform_Dialect, "air.par_to_herd",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
    TransformOpInterface, TransformEachOpTrait]> {
  let description = [{
    Transform a `scf.parallel` operation into a `air.herd` operation.
    If the `scf.parallel` operation has more than two dimensions, then only
    the last two are used and a new `scf.parallel` is created outside of the
    herd. Returns the new `air.herd` operation.
  }];
  let arguments =
    (ins TransformHandleTypeInterface:$target,
     DefaultValuedAttr<I64Attr, "0">:$first_dim);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat =
      "$target prop-dict attr-dict `:` functional-type(operands, results)";

  let extraClassDeclaration = [{
    ::mlir::DiagnosedSilenceableFailure applyToOne(
        ::mlir::transform::TransformRewriter &rewriter,
        ::mlir::scf::ParallelOp target,
        ::mlir::transform::ApplyToEachResultList &results,
        ::mlir::transform::TransformState &state);
  }];
}

def ParToLaunchOp : Op<Transform_Dialect, "air.par_to_launch",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
    TransformOpInterface, TransformEachOpTrait]> {
  let description = [{
    Transform a `scf.parallel` operation into a `air.launch` operation.
    Returns the new `air.launch` operation.
  }];
  let arguments =
    (ins TransformHandleTypeInterface:$target,
     DefaultValuedAttr<BoolAttr, "false">:$has_air_segment);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat =
      "$target prop-dict attr-dict `:` functional-type(operands, results)";

  let extraClassDeclaration = [{
    ::mlir::DiagnosedSilenceableFailure applyToOne(
        ::mlir::transform::TransformRewriter &rewriter,
        ::mlir::scf::ParallelOp target,
        ::mlir::transform::ApplyToEachResultList &results,
        ::mlir::transform::TransformState &state);
  }];
}

def ParToSegmentOp : Op<Transform_Dialect, "air.par_to_segment",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
    TransformOpInterface, TransformEachOpTrait]> {
  let description = [{
    Transform a `scf.parallel` operation into a `air.segment` operation.
    Returns the new `air.segment` operation.
  }];
  let arguments =
    (ins TransformHandleTypeInterface:$target,
     DefaultValuedAttr<BoolAttr, "false">:$has_air_segment);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat =
      "$target prop-dict attr-dict `:` functional-type(operands, results)";

  let extraClassDeclaration = [{
    ::mlir::DiagnosedSilenceableFailure applyToOne(
        ::mlir::transform::TransformRewriter &rewriter,
        ::mlir::scf::ParallelOp target,
        ::mlir::transform::ApplyToEachResultList &results,
        ::mlir::transform::TransformState &state);
  }];
}

def CopyToDmaOp : Op<Transform_Dialect, "air.copy_to_dma",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
    TransformOpInterface, TransformEachOpTrait]> {
  let description = [{
    Transform a `memref.copy` operation into a `air.dma_memcpy_nd` operation.
    Returns the new `air.dma_memcpy_nd` operation.
  }];
  let arguments =
    (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";

  let extraClassDeclaration = [{
    ::mlir::DiagnosedSilenceableFailure applyToOne(
        ::mlir::transform::TransformRewriter &rewriter,
        ::mlir::memref::CopyOp target,
        ::mlir::transform::ApplyToEachResultList &results,
        ::mlir::transform::TransformState &state);
  }];
}

def ForallWithReduceToParallelOp : Op<Transform_Dialect, "air.forall_with_reduce_to_parallel",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Converts a pattern of scf.forall and linalg.reduce to scf.parallel";
  let description = [{
    Converts an `scf.forall` whose results feed a `linalg.reduce` into an
    `scf.parallel` with an `scf.reduce`. The init tensors of the
    `linalg.reduce` become the loop's init values, as L1 memrefs, and the
    `scf.reduce` region combines partial results with an element-wise
    `linalg` add or multiply, matching the reduction's combiner; other
    combiners are rejected. Uses of the `linalg.reduce` result are replaced
    by the loop result, and the `mapping` attribute of the `scf.forall` is
    preserved.

    The target handle must map to exactly one `scf.forall`. Returns a handle
    to the new `scf.parallel`.
  }];
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs Variadic<TransformHandleTypeInterface>:$transformed);

  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

// Ops implemented in mlir/lib/Transform/AIRLinalgCodegen.cpp
//

def LinalgPromoteOp : Op<Transform_Dialect, "air.linalg_promote",
        [DeclareOpInterfaceMethods<TransformOpInterface>,
         DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let description = [{
    Promotes the specified operands of the target into a separate memory buffer
    using the `mlir::linalg::promoteSubViews` utility.

    This operation applies to Linalg ops that satisfy the
    `mlir::linalg::promoteSubviewsPrecondition`, otherwise it fails.

    When successful, several optimization passes are run on the resulting IR.
    The return handle points to the `target` operation that was modified
    inplace.

    The operation accepts as attributes the fields in
    `mlir::linalg::LinalgPromotionOptions`. In addition the memory space in
    allocated buffers can be specified with with the memory_space attribute as
    "L1", "L2" or "L3". The default memory space is L1.

    example:
    ```mlir
    %0 = transform.structured.match ops{["linalg.matmul"]} in %code  : (!transform.any_op) -> !transform.any_op
    %1 = transform.air.linalg_promote %0 {memory_space="L2", operands_to_promote=[0]}
    ```

    The `group_size` attribute is used to apply promotion to multiple
    linalg ops. When `group_size=N`, the `operands_to_promote` attribute refers to
    `N` payload operations at a time and the operand indices apply to the
    operands of the `N` operations in the order they appear in the target handle.

    For example,
    ```mlir
    %m = transform.structured.match ops{["linalg.matmul"]} in %f : (!transform.any_op) -> !transform.any_op
    %f = transform.structured.match ops{["linalg.fill"]} in %f : (!transform.any_op) -> !transform.any_op
    %h = transform.merge_handles %f, %m : !transform.any_op
    // promote the input of the fill operation and the output of the matmul operation to L1 memory
    transform.air.linalg_promote %h {"group_size"=2, "operands_to_promote"=[1,4], "memory_space"="L1"}
    ```
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                   DefaultValuedAttr<I64ArrayAttr, "{}">:$operands_to_promote,
                   DefaultValuedAttr<I64Attr, "1">:$group_size,
                   DefaultValuedAttr<BoolArrayAttr, "{}">:$use_full_tile_buffers,
                   UnitAttr:$use_full_tiles_by_default,
                   UnitAttr:$use_alloca,
                   OptionalAttr<I64Attr>:$alignment,
                   DefaultValuedAttr<StrAttr, "\"L1\"">:$memory_space);
  let results = (outs TransformHandleTypeInterface:$transformed);

  let assemblyFormat =
      "$target prop-dict attr-dict `:` functional-type(operands, results)";

}

def LinalgTileOp : Op<Transform_Dialect, "air.linalg_tile",
       [DeclareOpInterfaceMethods<TransformOpInterface>,
        DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let description = [{
    Tile a linalg operation with the given sizes. The new linalg 
    operantion and the generated loop are returned. Tiling is 
    performed with the `transform::tileToForallOpImpl` so that an
    `scf.forall` loop is generated whenever possible.

    This is a variant of `transform.structured.tile_using_forall`.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                   Variadic<TransformHandleTypeInterface>:$dynamic_sizes,
                   DefaultValuedOptionalAttr<DenseI64ArrayAttr, "{}">:$static_sizes
                   );
  let results = (outs TransformHandleTypeInterface:$tiled_linalg_op,
                      TransformHandleTypeInterface:$loops);
  let builders = [
    OpBuilder<(ins "Value":$target,
                   "ArrayRef<int64_t>":$staticTileSizes)>,
    OpBuilder<(ins "Value":$target,
                   "ArrayRef<OpFoldResult>":$mixedTileSizes)>
  ];

  let hasCustomAssemblyFormat = 1;

  let extraClassDeclaration = [{
    /// Returns the list of tile sizes, which may be static (Attribute) or
    /// dynamic (Value).
    SmallVector<OpFoldResult> getMixedSizes();
  }];
}

def FuseIntoContainingMemrefOp :
    Op<Transform_Dialect, "air.fuse_into_containing_op",
      [DeclareOpInterfaceMethods<TransformOpInterface>,
       DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Fuse a producer into a containing operation.";

  let description = [{
    Fuses the `producer_op` into the `containing_op`.
    Returns a handle to the fused ops.

    The producer is a subview slice of a tiled op. This transform computes the
    accessed producer slice inside of the containing op ("tile and fuse").

    The containing op handle must be associated with exactly one payload op. The
    producer op handle may be associated with multiple payload ops. This
    transform fuses exactly one producer.

    #### Return modes

    If the producer could not be fused, this operation fails silently.
    This is the case when tiling fails or when the producer op has zero uses
    within the containing op. I.e., "producers" that are not consumed within the containing
    op are rejected by this operation.

    This operation reads and frees the producer handle.
    This operation reads the containing op handle.
  }];

  let arguments = (ins TransformHandleTypeInterface:$producer_op,
                       TransformHandleTypeInterface:$containing_op);
  let results = (outs TransformHandleTypeInterface:$fused_op);
  let assemblyFormat = "$producer_op `into` $containing_op attr-dict `:` functional-type(operands, results)";

  let builders = [
    OpBuilder<(ins "Value":$producerOp, "Value":$containingOp)>
  ];
}

def RemoveUninitializedCopyOp : Op<Transform_Dialect, "air.remove_uninitialized_copy",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Remove copy operations that copy from uninitialized memrefs";
  let description = [{
    This transform walks through a func.func operation and identifies memref.copy 
    and linalg.copy operations where the source is an uninitialized memref 
    (allocated but not written to). Such copy operations are erased as they copy 
    undefined data.
    
    The transform detects the pattern where:

    1. A memref is allocated with memref.alloc
    2. A subview of that memref is created (optional)
    3. The memref/subview is used as source in memref.copy or linalg.copy before any write operations
    
    Returns a handle to the modified function.
    
    Examples:
    ```mlir
    // memref.copy case
    %alloc = memref.alloc() : memref<2x16x8xi32, 1>
    %subview = memref.subview %alloc[0, 0, 0] [1, 16, 8] [1, 1, 1] : ...
    %target = memref.alloc() : memref<1x16x8xi32, 2>
    memref.copy %subview, %target  // <- This copy will be erased
    
    // linalg.copy case
    %alloc2 = memref.alloc() : memref<16x8xi32, 1>
    %target2 = memref.alloc() : memref<16x8xi32, 2>
    linalg.copy ins(%alloc2 : memref<16x8xi32, 1>) outs(%target2 : memref<16x8xi32, 2>)  // <- This copy will be erased
    ```
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def RaiseLoadBufferToTensorOp : Op<Transform_Dialect, "air.raise_load_buffer_to_tensor",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Rewrite a buffer built by a fill and box copies as tensor ops";
  let description = [{
    Looks for `memref.alloc` ops in the target that are written only by an
    optional `linalg.fill` of the whole buffer (possibly alone in an `scf.if`)
    and by `memref.copy` ops into boxes of the buffer, and are then read once,
    by a `bufferization.to_tensor` with `restrict`. The tensor read is
    rewritten as the fill value (or a `tensor.empty` when there is no fill)
    with each copied box inserted by `tensor.insert_slice`, in copy order.
    Each box is copied into a buffer of its own size and read through
    `bufferization.to_tensor`.

    A masked Triton load lowers to such a buffer: the `other` value is filled
    in when the mask cuts the tile, and the in-mask box is copied over it.
    As tensor values, a box read back out of the result folds to the copied
    data, and a fill nothing reads becomes dead.

    A fill under a condition is raised as if it always ran. Where it does not
    run, the elements no copy writes are uninitialized, and the fill value is
    one of the values they may hold.

    A buffer with any other use, a write after the read, or a box with
    non-unit strides is left unchanged.

    Returns the target.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def ForwardCopyIntoDestinationOp : Op<Transform_Dialect, "air.forward_copy_into_destination",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Copy a buffer's source straight into the destination its tensor is materialized in";
  let description = [{
    Looks in the target for a buffer that only carries data from one place
    to another: a `memref.alloc` filled by one `memref.copy` and read once,
    by a `bufferization.to_tensor` whose only use is a
    `bufferization.materialize_in_destination` into a memref. The copy, the
    read and the materialization are rewritten as one `memref.copy` from the
    first copy's source to the destination, at the materialization, and the
    buffer goes.

    A Triton load whose block is stored unchanged lowers to such a buffer
    (after `air.raise_load_buffer_to_tensor` for a masked one). Lowered as
    written, it takes two copies, the second through a core; forwarded, one
    DMA writes the destination.

    The copy, the read and the materialization must be in one block, in that
    order, with nothing between the copy and the materialization that may
    write memory, so that the source still holds the copied data.

    With `read_in_place`, a read that is not so forwarded is also looked at:
    when it is `restrict` and the copy's source is a view of another
    `memref.alloc` of the function, or of an argument of the function marked
    `llvm.noalias`, the read becomes a `bufferization.to_tensor` (`restrict`,
    not `writable`) of the source, and the copy and the buffer go: the
    tensor's readers read the source where it is. A Triton kernel that loads
    from a buffer it allocates, such as a core's L1 buffer a channel fills,
    or from an L1 buffer it is passed, then reads that buffer rather than a
    copy of it. That is the same value when nothing writes the source from
    the copy to the last reader: the readers, found through the values that
    alias the read's result, must be in the copy's block (or nested in an op
    there), none a terminator or inside an asynchronous op; no op from the
    copy to the last reader may write the source's buffer, nor may any
    `writable` tensor of it exist, as tensor ops write it with no memref
    effect.

    Also with `read_in_place`, a read that is `restrict` and `writable` and
    is not read in place so is updated in place when the tensors made from
    it, through ops that may write its buffer in place, end in one
    `bufferization.materialize_in_destination` back into the copy's source:
    the read becomes a `bufferization.to_tensor` (`restrict`, `writable`) of
    the source, and the copy and the buffer go. A Triton kernel that loads a
    block of a buffer, computes on it and stores it back, such as an
    accumulator a core keeps in L1, then updates the block in place. A read
    already in place (`restrict`, not `writable`) whose tensors are so stored
    back becomes `writable`. Nothing
    else may read or write the source's buffer between the copy and the
    store, and the same conditions on the source and the readers as above
    hold.

    With `arguments` as well, the source may also be a view of a function
    argument, i.e. memory outside the function such as DDR. A schedule that
    tiles the tensor then copies each tile from that memory, instead of
    first copying the whole tensor into a local buffer. In addition to the
    conditions above, there must be no `writable` tensor of another function
    argument that may alias the source. Two arguments are assumed to alias
    unless one of them is marked `llvm.noalias`.

    Anything else is left unchanged.

    Returns the target.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                   UnitAttr:$read_in_place, UnitAttr:$arguments);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat =
      "$target (`read_in_place` $read_in_place^)? (`arguments` $arguments^)? "
      "attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def RestrictStoresOp : Op<Transform_Dialect, "air.restrict_stores",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Set `restrict` on stores to memory nothing else accesses";
  let description = [{
    Sets `restrict` on each `bufferization.materialize_in_destination` in the
    target whose destination is a memref that no other op in the enclosing
    function accesses. Accesses are traced through view-like ops back to the
    root buffer, a function argument or a `memref.alloc`. Two function
    arguments are assumed to alias unless one of them is marked
    `llvm.noalias`.

    A `restrict` store allows `transform.bufferization.eliminate_empty_tensors`
    to replace the `tensor.empty` that the stored value is computed into
    with the destination itself. The computation then writes the destination
    directly, and a schedule that tiles it writes each tile there, rather
    than into a temporary buffer that is copied out afterwards.

    If `min_elements` is set, stores of fewer elements are left unchanged.
    This keeps small results that a schedule does not tile in a local buffer:
    with the destination as their init, that buffer would first be filled
    from the destination.

    Returns the target.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                   OptionalAttr<I64Attr>:$min_elements);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target (`min_elements` `=` $min_elements^)? attr-dict "
                       "`:` functional-type(operands, results)";
}

def CopyLoadedStoresOp : Op<Transform_Dialect, "air.copy_loaded_stores",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Store a value loaded from memory through a linalg.copy";
  let description = [{
    Rewrites each `bufferization.materialize_in_destination` in the target
    whose source is a statically shaped `bufferization.to_tensor`, i.e. a
    value loaded from memory and stored unchanged, to store a `linalg.copy`
    of that value into a new `tensor.empty` instead. `restrict` is cleared
    on the rewritten store, so that empty tensor elimination keeps the
    copy's own init.

    Left as it is, such a store bufferizes to a copy from memory to memory,
    which an AIE core cannot perform when both buffers are in external
    memory. As a `linalg.copy` it can be tiled by a schedule like any other
    result and moved through local memory.

    Returns the target.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def RefillTensorCopiesOp : Op<Transform_Dialect, "air.refill_tensor_copies",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Replace copies of a filled empty tensor with fills of their own";
  let description = [{
    Inside the target, every `bufferization.alloc_tensor() copy(%f)` without
    a memory space or a size hint, where `%f` is a `linalg.fill` of a
    `tensor.empty`, is replaced by a `linalg.fill` of the same value into a
    copy of that `tensor.empty`. The result holds the same values but no longer
    depends on `%f`. The original fill is left for canonicalization to
    remove once it has no other users.

    Several loop-carried accumulators that start from one zero tensor are
    each given such a copy. After the rewrite, a `linalg.pack` of each
    accumulator can fold into its own fill.

    Returns a handle to the target.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def NarrowBufferOp : Op<Transform_Dialect, "air.narrow_buffer",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Store a float buffer in a narrower float type";
  let description = [{
    Each target must be a `memref.alloc` whose element type is a float type
    wider than `elem_type`. The alloc is replaced by an alloc of `elem_type`
    with the same shape, layout and memory space. Its users are rewritten as
    follows, also when they use the buffer through `memref.collapse_shape`,
    `memref.expand_shape`, `memref.subview`, `memref.reinterpret_cast` or
    `memref.cast` views, which are recreated on the new buffer:

    * `vector.transfer_read` reads `elem_type` and extends the result to the
      original vector type with `arith.extf`. A read that may go out of
      bounds keeps its padding value, which must then be a constant that
      `elem_type` represents exactly.
    * `vector.transfer_write` truncates the stored vector to `elem_type` with
      `arith.truncf`.
    * `memref.dealloc` deallocates the new buffer.

    Values are rounded to `elem_type` when written; the rest of the
    computation keeps the wider type. For example, a matmul accumulator kept
    in local memory between calls can be stored as bf16 while the
    multiply-accumulate runs in f32.

    Masked transfers (with a mask operand or inside `vector.mask`) and any
    other user are not supported: the op then fails and leaves the IR
    unchanged.

    Returns handles to the new allocs.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                   TypeAttr:$elem_type);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target `elem_type` `=` $elem_type attr-dict `:` functional-type(operands, results)";
}

def FoldExtractSliceOfInsertSliceOp : Op<Transform_Dialect, "air.fold_extract_slice_of_insert_slice",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Read slices of an assembled tensor from the parts it was built from";
  let description = [{
    Applies, within the target, patterns that read a `tensor.extract_slice`
    of a `tensor.insert_slice` from the operand that holds the extracted box.
    The boxes need static sizes and unit strides; the extract's offsets may be
    values with known bounds, such as an induction variable.

    - Disjoint boxes: the extract reads the insert's destination.
    - The inserted box contains the extracted one, at constant offsets: the
      extract reads the insert's source. A rank-reducing insert is undone by
      a `tensor.expand_shape` of that read.
    - `insert(x at S, insert(y at T, insert(w at S, z)))` with S and T
      disjoint becomes `insert(y at T, insert(x at S, z))`.
    - A slice of a `tensor.expand_shape` that only adds unit dims reads the
      expand's source.
    - In an `scf.forall`, a slice of a shared output's init that is the tile
      the iteration writes to that output (the same offsets, sizes and
      strides as the output's only `tensor.parallel_insert_slice`) reads the
      shared output's block argument. No other iteration writes that tile,
      so the value is the same, and bufferization need not keep a copy of
      the whole init for the read.

    The same box read back with the inserted value's type is left to the
    `tensor.extract_slice` folder. A value assembled from parts then reads
    each part where it was made, and a part no one reads becomes dead.

    Returns the target.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def SwapTransposeWithCollapseOp : Op<Transform_Dialect, "air.swap_transpose_with_collapse",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Move transposes above the collapse_shape ops they read";
  let description = [{
    Applies, within the target, a pattern that rewrites a `linalg.transpose`
    of a `tensor.collapse_shape` as a `tensor.collapse_shape` of a transpose
    of the uncollapsed tensor, when every dim the transpose moves is a whole
    reassociation group. The new transpose moves each group's dims together.
    A transpose that the collapse separated from another one then reads it
    directly, and the two can compose.

    Returns the target.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def BubbleSliceThroughCollapseOp : Op<Transform_Dialect, "air.bubble_slice_through_collapse",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Move extract_slice ops above their producers, including through collapse_shape at non-constant offsets";
  let description = [{
    Applies, within the target, the patterns of
    `transform.apply_patterns.tensor.bubble_up_extract_slice` together with
    one for a `tensor.extract_slice` of a `tensor.collapse_shape` whose
    offsets are not all constants. The upstream patterns handle constant
    offsets only. The added pattern moves the slice above the collapse when,
    in each collapsed dim, there is a dim `at` of the group such that the
    slice covers whole rows of the group's dims after `at`. If `at` is the
    group's first dim, the offset must provably be a multiple of the row
    size. Otherwise the number of indices the slice takes in dim `at` (its
    size divided by the row size) must divide the extent of dim `at`, and
    the offset must provably be a multiple of the slice size, so the slice
    never crosses into the next index of the dims before `at`. An offset is
    provably a multiple if it is a constant, an `scf.for` induction variable
    whose lower bound and step are, or sums and products of such. The new
    slice takes one index of each dim before `at`, a range of `at`, and all
    of each dim after it.

    A loop over the packets of a collapsed dim then slices the tensor before
    the collapse, so the slice can be fused into the loop with its producer.

    Returns the target.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def UnswitchLoopOp : Op<Transform_Dialect, "air.unswitch_loop",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Hoist a loop-invariant select condition out of a loop";
  let description = [{
    Each target is an `scf.for`. When an `arith.select` in the loop is decided
    by an `i1` defined outside it (directly, or through a `vector.broadcast`
    of it), the loop is replaced by an `scf.if` on that condition with a copy
    of the loop in each branch. In the first copy every select on the
    condition is replaced by its true operand, in the second by its false
    operand. The operand a copy no longer uses then becomes dead, so work
    done for only one value of a run-time flag (an optional activation, say)
    costs nothing when the flag has the other value.

    Loops without such a condition are left unchanged.

    Returns the new `scf.if` ops and the unchanged loops.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def ReuseHerdAllocsOp : Op<Transform_Dialect, "air.reuse_herd_allocs",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Share one L1 buffer among herd allocations that are never live together";
  let description = [{
    In each target `air.herd`, every statically shaped `memref.alloc` in L1
    memory becomes a separate buffer on the core, so the temporaries of a
    kernel with several phases can exhaust L1. This op merges allocations of
    the same type whose lifetimes do not overlap. Lifetimes are compared in
    the innermost block that contains all uses of both allocations (uses
    through views included, deallocations excluded): two allocations are
    disjoint if every use of one comes before every use of the other.

    The allocations of a group are moved to the start of the herd body, so
    that the shared buffer dominates every use, and merged as by
    `transform.air.share_alloc`, which keeps the largest alignment asked
    for. The buffer is freed once at the end of the body if any of the
    merged allocations was freed.

    Order in the body shows when a buffer is live only if all its uses are
    seen and run in that order. An allocation is not changed if an op
    yields it or returns a value other than a view that may alias it, if it
    is used in or by an asynchronous op (one that returns an async token),
    or if it is allocated in an `scf.parallel` or `scf.forall`, where each
    iteration has its own buffer.

    DMAs restrict the grouping further. A buffer that a DMA copies out of is
    only shared with other such buffers, because the core writes it while
    holding that DMA's lock, which a temporary's writes would not acquire. A
    buffer that DMAs copy into is only shared with buffers filled from the
    same source buffers, since a buffer filled through two channels could be
    overwritten by one channel while data from the other is still in use.
    Allocations used by channel ops are not changed.

    With `across_sources`, buffers filled from different sources are
    grouped too, when each is the same fill of the op of the herd body it is
    filled in (in program order: the first buffer a loop fills with a DMA,
    say, with the first another loop fills). This is for a caller that has
    those fills go through one channel in program order, as aircc's channel
    fusion does for loops one after another, each filling its own buffer
    from its own source (a grouped GEMM's groups): one channel cannot
    overwrite what another filled. Buffers two DMAs of one loop fill (A's
    block and B's) stay apart.

    Allocations that carry the attribute named by `keep` are not changed.
    This is for buffers whose contents persist from one execution of the
    herd body to the next, which the uses within one execution do not show.

    Returns the targets.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                   OptionalAttr<StrAttr>:$keep,
                   UnitAttr:$across_sources);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target (`keep` `=` $keep^)? "
                       "(`across_sources` $across_sources^)? attr-dict `:` "
                       "functional-type(operands, results)";
}

def ShareAllocOp : Op<Transform_Dialect, "air.share_alloc",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Use one buffer for several allocations that are never live together";
  let description = [{
    The targets are `memref.alloc` ops in one block, with static identity
    layouts, one memory space and one element type, each with an element
    count that divides the largest's. The first of the largest targets is
    kept, moved ahead of the others in the block, and the others are replaced
    by it: an alloc of the same type directly, one of a different shape
    through reshapes of the kept buffer. Where both shapes merge consecutive
    dimensions of a common finer shape, a `memref.expand_shape` of the kept
    buffer to that shape and a `memref.collapse_shape` from it to the
    target's (each left out where it would change nothing), so that loads and
    stores through them fold into the kept buffer; otherwise a
    `memref.collapse_shape` to one dimension and a `memref.expand_shape` to
    the target's shape. A target with fewer elements takes the kept buffer's
    first elements: a `memref.collapse_shape` of it to one dimension, a
    `memref.expand_shape` to pieces of the target's shape, and a
    `memref.subview` of the first piece. Their `memref.dealloc` ops are
    erased.

    The transform does not check lifetimes. The caller asserts that no two of
    the buffers hold live values at the same time, as for the buffers of two
    loops that run one after the other.

    Returns the kept alloc.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def EliminateCascadeMemcpyOp : Op<Transform_Dialect, "air.eliminate_cascade_memcpy",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Eliminate intermediate memref buffers in cascaded DMA operations";
  let description = [{
    This transform identifies and eliminates intermediate memref buffers in cascaded 
    air.dma_memcpy_nd operations. It looks for the pattern where an intermediate buffer
    is used exactly twice: once as the destination of a DMA operation and once as the
    source of another DMA operation, with both operations using default access patterns
    (empty offsets, sizes, and strides).
    
    The transformation replaces:
    ```mlir
    air.dma_memcpy_nd (%intermediate[] [] [], %source[] [] []) : (memref<...>, memref<...>)
    air.dma_memcpy_nd (%dest[] [] [], %intermediate[] [] []) : (memref<...>, memref<...>)
    ```
    
    With:
    ```mlir
    air.dma_memcpy_nd (%dest[] [] [], %source[] [] []) : (memref<...>, memref<...>)
    ```
    
    This optimization eliminates unnecessary intermediate memory allocations and reduces
    memory traffic, which is particularly beneficial for cascade patterns in AIR programs.
    
    Returns a handle to the modified operation.
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def ConvertMemrefCopyToLinalgCopyOp : Op<Transform_Dialect, "air.convert_memref_copy_to_linalg_copy",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Convert memref.copy operations to linalg.copy operations";
  let description = [{
    This transform converts `memref.copy` operations to `linalg.copy` operations.
    This can be useful for enabling further linalg-based optimizations and transformations.
    
    The transformation replaces:
    ```mlir
    memref.copy %source, %dest : memref<...> to memref<...>
    ```
    
    With:
    ```mlir
    linalg.copy ins(%source : memref<...>) outs(%dest : memref<...>)
    ```
    
    Returns a handle to the modified operation containing the transformed copies.
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def TransposeReduceOp : Op<Transform_Dialect, "air.transpose_reduce",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Transpose inputs of linalg.reduce ops to make reduction dimensions innermost";
  let description = [{
    This transform takes a handle to linalg.reduce operations and checks if the 
    reduction dimensions are at the innermost (last/lowest) dimensions. If any 
    reduction dimension has non-reduction dimensions to the right, it transposes 
    the corresponding inputs to ensure all reduction dimensions are innermost.
    
    For example, if a linalg.reduce operation reduces along dimension 1 in a 3D tensor
    (shape [M, N, K] reducing along N), this transform will transpose the input to 
    [M, K, N] so that the reduction dimension N becomes innermost.
    
    This optimization is beneficial for hardware accelerators that perform more 
    efficient reductions when the reduction dimensions are contiguous and innermost.
    
    The transformation:

    1. Analyzes each linalg.reduce operation's reduction dimensions
    2. Determines if any reduction dimension has non-reduction dimensions to its right
    3. If so, creates a transpose operation to move reduction dimensions to the end
    4. Updates the linalg.reduce operation to work with the transposed input
    5. Optionally transposes the output back to the original layout if needed
    
    Returns a handle to the transformed linalg.reduce operations.
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def FuseMultiOpLinalgOp : Op<Transform_Dialect, "air.fuse_multi_op_linalg",
    [FunctionalStyleTransformOpTrait, DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Fuse a linalg operation containing multiple element-wise ops with its consumer";
  let description = [{
    This transform fuses two linalg operations where:

    1. The first operation contains one or more element-wise pure operations in its body
    2. The first operation has only parallel iterator types (no reduction dimensions)
    3. The second operation directly consumes the result of the first operation
    
    The second operation may have any iterator types (parallel or reduction).
    
    This is a generalization of FuseExtfLinalgOp that supports multiple operations.
    The fusion is performed by:

    1. Validating that the first op contains only element-wise pure operations
    2. Validating that the first op has no reduction dimensions
    3. Cloning the entire body of the first op into the second op at the consumption point
    4. Updating block argument mappings to maintain SSA form
    5. Erasing the first operation
    
    All operations in the first op's body must be:

    - Pure (no side effects)
    - Element-wise (operate independently on each element)
    
    Example with reduction in second op:
    ```mlir
    // Before fusion:
    %0 = linalg.generic {
      indexing_maps = [#map0, #map1],
      iterator_types = ["parallel", "parallel"]
    } ins(%input : tensor<16x8xf16>) outs(%temp : tensor<16x8xf32>) {
      ^bb0(%arg0: f16):
        %1 = arith.extf %arg0 : f16 to f32
        %2 = arith.mulf %1, %cst : f32
        linalg.yield %2 : f32
    } -> tensor<16x8xf32>
    
    %result = linalg.generic {
      indexing_maps = [#map2, #map3],
      iterator_types = ["parallel", "reduction"]
    } ins(%0 : tensor<16x8xf32>) outs(%output : tensor<16xf32>) {
      ^bb0(%arg0: f32, %arg1: f32):
        %3 = arith.addf %arg0, %arg1 : f32
        linalg.yield %3 : f32
    } -> tensor<16xf32>
    
    // After fusion:
    %result = linalg.generic {
      indexing_maps = [#map4, #map3],
      iterator_types = ["parallel", "reduction"]
    } ins(%input : tensor<16x8xf16>) outs(%output : tensor<16xf32>) {
      ^bb0(%arg0: f16, %arg1: f32):
        %1 = arith.extf %arg0 : f16 to f32
        %2 = arith.mulf %1, %cst : f32
        %3 = arith.addf %2, %arg1 : f32
        linalg.yield %3 : f32
    } -> tensor<16xf32>
    ```
    
    Returns a handle to the fused operation (the second operation after modification).
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$first_op,
                       TransformHandleTypeInterface:$second_op);
  let results = (outs TransformHandleTypeInterface:$fused_op);
  let assemblyFormat = "$first_op `,` $second_op attr-dict `:` functional-type(operands, results)";
}

def FuseTruncfLinalgOp : Op<Transform_Dialect, "air.fuse_truncf_linalg",
    [FunctionalStyleTransformOpTrait, DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Fuse a linalg operation containing only arith.truncf into its producer";
  let description = [{
    This transform fuses two linalg operations where:

    1. The truncf operation contains only an arith.truncf operation in its body (apart from terminator)
    2. The producer operation produces a result that is consumed by the truncf operation
    
    The fusion is performed by:

    1. Taking the producer operation's body
    2. Adding arith.truncf operation before the terminator
    3. Updating the output type to use the truncated (narrower) type
    4. Erasing both the original truncf operation and producer operation
    
    This optimization folds the arithmetic truncations into the producer linalg ops, enabling
    the use of native intrinsics on narrower datatypes, such as AMD AIEs, and reducing
    intermediate memory storage requirements.
    
    Example:
    ```mlir
    // Before fusion:
    %0 = linalg.generic {
      ^bb0(%arg0: f32, %arg1: f32):
        %1 = arith.addf %arg0, %arg1 : f32
        linalg.yield %1 : f32
    } ins(%input1, %input2 : tensor<16xf32>, tensor<16xf32>) outs(%temp : tensor<16xf32>)
    
    %result = linalg.generic {
      ^bb0(%arg0: f32):
        %2 = arith.truncf %arg0 : f32 to f16
        linalg.yield %2 : f16
    } ins(%0 : tensor<16xf32>) outs(%output : tensor<16xf16>)
    
    // After fusion:
    %result = linalg.generic {
      ^bb0(%arg0: f32, %arg1: f32):
        %1 = arith.addf %arg0, %arg1 : f32
        %2 = arith.truncf %1 : f32 to f16
        linalg.yield %2 : f16
    } ins(%input1, %input2 : tensor<16xf32>, tensor<16xf32>) outs(%output : tensor<16xf16>)
    ```
    
    Returns a handle to the fused operation (the producer operation after modification).
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$truncf_op,
                       TransformHandleTypeInterface:$producer_op);
  let results = (outs TransformHandleTypeInterface:$fused_op);
  let assemblyFormat = "$truncf_op `,` $producer_op attr-dict `:` functional-type(operands, results)";
}

def ReuseInputAsInitOp
    : Op<Transform_Dialect, "air.reuse_input_as_init",
         [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
          TransformOpInterface, TransformEachOpTrait]> {
  let summary =
      "Make an elementwise linalg op write its result over one of its inputs";
  let description = [{
    Sets the init of the target's output to one of its inputs, so that
    bufferization writes the result into that input's buffer, and makes the
    body read that value through the output block argument instead of the
    input's, so that after tiling the read and the write are the same slice.
    The input is left in place, unused; the patterns of
    `transform.apply_patterns.linalg.erase_unnecessary_inputs` drop it. The
    target must have one output, which its body does not read, and only
    parallel iterators. The input is operand `input` of the op's inputs if
    given, otherwise the first input with the output's type and indexing
    map; either way it must have both.

    A value updated in a loop, such as a running maximum, is computed from its
    previous value into a new tensor:

    ```mlir
    %m_new = linalg.generic {...}
        ins(%m_old, %rowmax : tensor<64x1xbf16>, tensor<64x1xbf16>)
        outs(%empty : tensor<64x1xbf16>)
    ```

    and bufferizes to a buffer of its own in every iteration. With the
    previous value as the init, read through the output, it is updated in
    place:

    ```mlir
    %m_new = linalg.generic {...}
        ins(%m_old, %rowmax : tensor<64x1xbf16>, tensor<64x1xbf16>)
        outs(%m_old : tensor<64x1xbf16>) {
    ^bb0(%unused: bf16, %r: bf16, %m: bf16):
      ...
    }
    ```

    With `carried`, only an input that is a region iter_arg of the `scf.for`
    directly enclosing the target, and that has no other users, is used. No
    other op can then observe the in-place update, as for an accumulator
    (`acc = acc + x`). Targets without such an input are left unchanged and
    do not cause a failure, so the op can be applied to all elementwise ops
    of a schedule.

    Returns a handle to the updated op. Fails silenceably if the target does
    not qualify.
  }];
  let arguments = (ins TransformHandleTypeInterface:$target,
      OptionalAttr<I64Attr>:$input, UnitAttr:$carried);
  let results = (outs TransformHandleTypeInterface:$transformed);
  let assemblyFormat = "$target (`input` `=` $input^)? (`carried` $carried^)? "
                       "attr-dict `:` functional-type(operands, results)";

  let extraClassDeclaration = [{
    ::mlir::DiagnosedSilenceableFailure applyToOne(
        ::mlir::transform::TransformRewriter &rewriter,
        ::mlir::linalg::LinalgOp target,
        ::mlir::transform::ApplyToEachResultList &results,
        ::mlir::transform::TransformState &state);
  }];
}

def VectorTypeCastOp : Op<Transform_Dialect, "air.vector_type_cast",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Cast vector operands and results of vector operations to a user-provided datatype";
  let description = [{
    This transform takes a handle to vector dialect operations and casts input operands
    and/or results of vector type to a user-provided datatype. By default, if none of 
    input_indices or output_indices are specified, all vector operands and results are cast.
    A reduction's scalar accumulator and result are cast with its vector; other scalar
    operands (a select's condition) keep their type.

    The transformation works by:

    1. Finding vector dialect operations within the target
    2. For each vector operation, examining its operands and results
    3. Skipping the operation entirely if ALL vector operands and results contain exactly one element (e.g., vector<1xf32>, vector<1x1xf16>)
    4. Creating cast operations to convert selected vector operands to the target element type
    5. Updating the operation to work with the new vector types
    6. Creating cast operations to convert selected results back to the original types

    This optimization is useful for hardware accelerators that can perform vector operations
    natively on specific data types (e.g., bf16, f16) while maintaining compatibility with
    the original precision through selective casting.
    
    Special handling for single-element vectors:
    Operations where ALL vector operands and results have exactly one element are skipped
    to avoid unnecessary type conversions that provide no performance benefit. Note that
    operations with mixed vector sizes (e.g., vector.multi_reduction with a multi-element
    input and single-element accumulator) are still transformed, as they contain at least 
    one multi-element vector.

    Example 1 - Cast all inputs and outputs (default behavior):
    ```mlir
    // Before:
    %result = vector.fma %a, %b, %c : vector<8xf32>

    // After (with target_element_type = f16):
    %a_cast = arith.truncf %a : vector<8xf32> to vector<8xf16>
    %b_cast = arith.truncf %b : vector<8xf32> to vector<8xf16>
    %c_cast = arith.truncf %c : vector<8xf32> to vector<8xf16>
    %result_f16 = vector.fma %a_cast, %b_cast, %c_cast : vector<8xf16>
    %result = arith.extf %result_f16 : vector<8xf16> to vector<8xf32>
    ```

    Example 2 - Cast only specific inputs:
    ```mlir
    // Before:
    %result = vector.fma %a, %b, %c : vector<8xf32>

    // After (with target_element_type = f16, input_indices = [0, 1]):
    %a_cast = arith.truncf %a : vector<8xf32> to vector<8xf16>
    %b_cast = arith.truncf %b : vector<8xf32> to vector<8xf16>
    %result_f16 = vector.fma %a_cast, %b_cast, %c : vector<8xf16, f32, f32>
    %result = arith.extf %result_f16 : vector<8xf16> to vector<8xf32>
    ```

    Example 3 - Cast only outputs:
    ```mlir
    // Transform only the output
    transform.air.vector_type_cast %op {
      target_element_type = f16,
      output_indices = [0]
    }
    ```

    Attributes:

    - target_element_type: The element type to cast to (required). Supported types 
      include f16, bf16, f32, f64, i8, i16, i32, i64.
    - input_indices: Optional array of input operand indices to cast. If empty, all 
      vector inputs are cast.
    - output_indices: Optional array of output result indices to cast. If empty, all 
      vector results are cast.

    Returns a handle to the modified operations containing the transformed vector operations.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                       TypeAttr:$target_element_type,
                       DefaultValuedAttr<I64ArrayAttr, "{}">:$input_indices,
                       DefaultValuedAttr<I64ArrayAttr, "{}">:$output_indices);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat =
      "$target prop-dict attr-dict `:` functional-type(operands, results)";
}

// Ops implemented in mlir/lib/Transform/AIRLinalgBufferize.cpp
//

def FuseElementwiseLinalgOp : Op<Transform_Dialect, "air.fuse_elementwise_linalg",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Apply linalg elementwise fusion patterns to a func.func operation";
  let description = [{
    This transform walks the body of a func.func operation and applies the 
    linalg elementwise fusion patterns, which include:

    - FuseElementwiseOps: Fuses producer elementwise operations into consumer operations
    - FoldFillWithGenericOp: Folds fill operations into generic operations
    - FoldScalarOrSplatConstant: Folds scalar or splat constants
    - RemoveOutsDependency: Removes unnecessary output dependencies
    - EraseUnusedOperandsAndResults: Cleans up dead operands and results
    
    These are the fusion patterns of the `-linalg-fuse-elementwise-ops` pass,
    but the op is not that pass: by default it fuses a producer into every
    consumer, where the pass fuses only a producer with one use; it folds
    reshapes only with `fold_reshapes`, and then only between elementwise
    generics; and it adds none of the pass's canonicalization or constant
    folding patterns.
    
    Example:
    ```mlir
    // Before fusion:
    %0 = linalg.generic {
      indexing_maps = [#map0, #map1],
      iterator_types = ["parallel"]
    } ins(%input : tensor<16xf32>) outs(%temp1 : tensor<16xf32>) {
      ^bb0(%arg0: f32, %arg1: f32):
        %1 = arith.mulf %arg0, %cst : f32
        linalg.yield %1 : f32
    } -> tensor<16xf32>
    
    %result = linalg.generic {
      indexing_maps = [#map0, #map2, #map1],
      iterator_types = ["parallel"]
    } ins(%0, %input2 : tensor<16xf32>, tensor<16xf32>) outs(%temp2 : tensor<16xf32>) {
      ^bb0(%arg0: f32, %arg1: f32, %arg2: f32):
        %2 = arith.addf %arg0, %arg1 : f32
        linalg.yield %2 : f32
    } -> tensor<16xf32>
    
    // After fusion:
    %result = linalg.generic {
      indexing_maps = [#map0, #map2, #map1],
      iterator_types = ["parallel"]
    } ins(%input, %input2 : tensor<16xf32>, tensor<16xf32>) outs(%temp2 : tensor<16xf32>) {
      ^bb0(%arg0: f32, %arg1: f32, %arg2: f32):
        %1 = arith.mulf %arg0, %cst : f32
        %2 = arith.addf %1, %arg1 : f32
        linalg.yield %2 : f32
    } -> tensor<16xf32>
    ```
    
    With `fold_reshapes`, also folds `tensor.expand_shape` and
    `tensor.collapse_shape` ops between two all-parallel linalg.generic ops
    into them by expanding the iteration space (upstream
    fold-reshape-by-expansion), so that elementwise chains split by reshapes
    fuse too. Reshapes next to any other op, a contraction included, are
    left alone.

    With `no_recompute`, a producer is fused only where each of its elements
    is still computed once: into its only user, which reads it through a
    permutation map. Like the pass, it leaves a producer with other users
    alone; it also does not fuse through a broadcast, which would compute a
    producer's element again for every element it is broadcast to. A
    producer without inputs (a function of the index alone, such as a lane
    number scaled) is fused anyway: computed again it costs nothing once
    vectorized, while kept it becomes a buffer.

    Returns a handle to the modified function.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
      UnitAttr:$fold_reshapes, UnitAttr:$no_recompute);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat =
      "$target (`fold_reshapes` $fold_reshapes^)? (`no_recompute` "
      "$no_recompute^)? attr-dict `:` functional-type(operands, results)";
}

def AIRHoistStaticAllocOp :  Op<Transform_Dialect, "air.hoist_static_alloc",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
     TransformEachOpTrait,
     TransformOpInterface,
     ReportTrackingListenerFailuresOpTrait]> {
  let summary = [{Hoist static allocations.}];
  let description = [{
    Moves certain statically-sized `memref.alloc` operations from inner blocks
    to the entry block of the target function. This shortens and unifies buffer
    lifetimes, which can unlock reuse and downstream optimizations.

    **Notes / limitations**

    * Currently targets `memref.alloc` buffers with static shapes.
    * Uses that require exact type equality across region boundaries (e.g.,
      `scf.yield`, `func.return`) are **not** rewritten; such allocations are skipped.
    * Hoisting increases the buffer's lifetime; apply with care on large buffers.
    * With `memory_space`, only allocations in that memory space are hoisted;
      allocations of other spaces, or of none yet, stay where they are.

    **Example**

    Before:
    ```mlir
    func.func @foo(%arg0: memref<64xi32>) {
      scf.for %i = %c0 to %c4 step %c1 {
        %tmp = memref.alloc() : memref<64xi32>
        linalg.fill ins(%cst : i32) outs(%tmp : memref<64xi32>)
        memref.dealloc %tmp : memref<64xi32>
      }
      return
    }
    ```

    After:
    ```mlir
    func.func @foo(%arg0: memref<64xi32>) {
      %tmp.hoisted = memref.alloc() : memref<64xi32>
      scf.for %i = %c0 to %c4 step %c1 {
        linalg.fill ins(%cst : i32) outs(%tmp.hoisted : memref<64xi32>)
      }
      memref.dealloc %tmp.hoisted : memref<64xi32>
      return
    }
    ```

    **Usage (Transform dialect)**

    ```mlir
    transform.sequence %arg0 : !transform.any_op failures(propagate) {
    ^bb0(%f: !transform.any_op):
      transform.air.hoist_static_alloc %f
        : (!transform.any_op) -> ()
    }
    ```
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                   OptionalAttr<I32Attr>:$memory_space);
  let results = (outs);

  let assemblyFormat =
      "$target prop-dict attr-dict `:` functional-type(operands, results)";

  let extraClassDeclaration = [{
    ::mlir::DiagnosedSilenceableFailure applyToOne(
        ::mlir::transform::TransformRewriter &rewriter,
        ::mlir::FunctionOpInterface funcOp,
        ::mlir::transform::ApplyToEachResultList &results,
        ::mlir::transform::TransformState &state);
  }];
}

def EliminateRedundantVectorTransfersOp : Op<Transform_Dialect, "air.eliminate_redundant_vector_transfers",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Eliminate redundant vector.transfer_read operations";
  let description = [{
    This transform identifies and eliminates redundant vector.transfer_read operations
    within the target operation. Two vector.transfer_read operations are considered
    redundant when:

    1. They read from the same memref source
    2. They use identical indices for the read
    3. They have the same result type
    4. No write operations to the source memref occur between them
    
    The transformation walks through all vector.transfer_read operations in the target,
    compares each pair, and when a redundant read is found, replaces all uses of the
    second read with the result of the first read, then erases the redundant operation.
    
    This optimization is particularly useful after loop unrolling or other transformations
    that may duplicate read operations unnecessarily, reducing memory traffic and register
    pressure.

    Then a read of a contiguous run of an allocation's elements (through
    subviews and reshapes of static layout) that a `vector.transfer_write`
    before it wrote whole, with nothing between that may write the
    allocation, takes the written vector, reshaped to the read's type. The
    write is looked for in the read's block, and before each `scf.for` or
    `scf.if` around the read that writes the allocation nowhere (a value
    written before a loop and read in it). The writes to an allocation
    nothing reads any more are erased. A value passed from one op to the next
    through a buffer of its own then stays in registers. Only the function's
    own allocations are forwarded: unlike upstream's store-to-load
    forwarding, no write through a function argument, which may alias
    another, is taken past.
    
    Example:
    ```mlir
    // Before:
    %0 = vector.transfer_read %memref[%i, %j], %pad : memref<8x8xi32>, vector<4xi32>
    %1 = vector.add %0, %cst : vector<4xi32>
    %2 = vector.transfer_read %memref[%i, %j], %pad : memref<8x8xi32>, vector<4xi32>  // Redundant!
    %3 = vector.mul %2, %other : vector<4xi32>
    
    // After:
    %0 = vector.transfer_read %memref[%i, %j], %pad : memref<8x8xi32>, vector<4xi32>
    %1 = vector.add %0, %cst : vector<4xi32>
    %3 = vector.mul %0, %other : vector<4xi32>  // Uses %0 instead of redundant %2
    ```
    
    Returns a handle to the transformed operation.
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def HoistLoopInvariantTransfersOp : Op<Transform_Dialect, "air.hoist_loop_invariant_transfers",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Discover and hoist all loop-invariant vector transfer read/write pairs";
  let description = [{
    This transform takes handles to a scope operation and an scf.for loop inside it.
    It automatically discovers all vector.transfer_read/write pairs in the loop that:

    1. Have loop-invariant indices (don't depend on the loop induction variable)
    2. Access the same memref with equivalent indices (forming a load-modify-store pair)

    Each discovered pair is hoisted out of the loop: the read is moved before the
    loop (with an iter_arg), and the write is moved after the loop, keeping the
    order the writes had in the loop body.

    Identical affine.apply ops in the loop body are merged first so that a
    read and write computing the same index separately match, and
    loop-invariant ops are moved out of the loop. A pair is skipped unless
    every other access to the memref in the loop is provably disjoint from
    it. A memref that is a view of an allocation (subviews, reshapes, casts),
    or that has views, takes the pair only when the read and the write are
    one contiguous run of the allocation and every other access to the
    allocation in the loop, through any view, is a vector transfer of a
    contiguous run that does not overlap it. Only the given loop is
    rewritten.

    This eliminates the need for fragile split_handle patterns that depend on the
    exact number and ordering of transfer operations, which can change with
    different unroll factors, tile sizes, or data types.

    The op works across all matmul variants (BF16, I8, I16) and any unroll factor.

    Example usage:
    ```mlir
    %herd = transform.structured.match ops{["air.herd"]} attributes{compute_herd}
      in %arg0 : (!transform.any_op) -> !transform.any_op
    %loop = ...  // innermost scf.for loop
    %updated_loop = transform.air.hoist_loop_invariant_transfers %herd, %loop
      : (!transform.any_op, !transform.any_op) -> !transform.any_op
    ```

    Requirements:

    - The loop must be inside the scope operation
    - Transfer operations to be hoisted must have loop-invariant indices

    Returns a handle to the transformed loop.
  }];

  let arguments = (ins TransformHandleTypeInterface:$scope_op,
                       TransformHandleTypeInterface:$loop_op);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$scope_op `,` $loop_op attr-dict `:` functional-type(operands, results)";
}

def FlattenForIterArgsOp : Op<Transform_Dialect, "air.flatten_for_iter_args",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Flatten vector-typed iter_args of an scf.for loop using vector.shape_cast";
  let description = [{
    This transform takes a handle to an scf.for loop and flattens all vector-typed
    iter_args by inserting vector.shape_cast operations. The transformation:

    1. Identifies all iter_args with multi-dimensional vector types
    2. For each vector iter_arg, inserts a vector.shape_cast before the loop to flatten it
    3. Updates the iter_arg type to the flattened vector type
    4. Inserts vector.shape_cast operations inside the loop body to convert back to the original shape
    5. Updates the scf.yield to flatten yielded values with vector.shape_cast
    
    This is useful for ensuring that loop-carried dependencies use flattened vector types,
    which can be required by certain backend lowerings or optimization passes.
    
    Example:
    ```mlir
    // Before:
    %result:4 = scf.for %i = %c0 to %c4 step %c1 
        iter_args(%arg0 = %v0, %arg1 = %v1, %arg2 = %v2, %arg3 = %v3) 
        -> (vector<1x1x8x8xi16>, vector<1x1x8x8xi16>, vector<1x1x8x8xi16>, vector<1x1x8x8xi16>) {
      // ... computation ...
      scf.yield %r0, %r1, %r2, %r3 : vector<1x1x8x8xi16>, vector<1x1x8x8xi16>, vector<1x1x8x8xi16>, vector<1x1x8x8xi16>
    }
    
    // After:
    %v0_flat = vector.shape_cast %v0 : vector<1x1x8x8xi16> to vector<64xi16>
    %v1_flat = vector.shape_cast %v1 : vector<1x1x8x8xi16> to vector<64xi16>
    %v2_flat = vector.shape_cast %v2 : vector<1x1x8x8xi16> to vector<64xi16>
    %v3_flat = vector.shape_cast %v3 : vector<1x1x8x8xi16> to vector<64xi16>
    %result:4 = scf.for %i = %c0 to %c4 step %c1 
        iter_args(%arg0 = %v0_flat, %arg1 = %v1_flat, %arg2 = %v2_flat, %arg3 = %v3_flat) 
        -> (vector<64xi16>, vector<64xi16>, vector<64xi16>, vector<64xi16>) {
      %arg0_shaped = vector.shape_cast %arg0 : vector<64xi16> to vector<1x1x8x8xi16>
      %arg1_shaped = vector.shape_cast %arg1 : vector<64xi16> to vector<1x1x8x8xi16>
      %arg2_shaped = vector.shape_cast %arg2 : vector<64xi16> to vector<1x1x8x8xi16>
      %arg3_shaped = vector.shape_cast %arg3 : vector<64xi16> to vector<1x1x8x8xi16>
      // ... computation using %arg0_shaped, %arg1_shaped, etc. ...
      %r0_flat = vector.shape_cast %r0 : vector<1x1x8x8xi16> to vector<64xi16>
      %r1_flat = vector.shape_cast %r1 : vector<1x1x8x8xi16> to vector<64xi16>
      %r2_flat = vector.shape_cast %r2 : vector<1x1x8x8xi16> to vector<64xi16>
      %r3_flat = vector.shape_cast %r3 : vector<1x1x8x8xi16> to vector<64xi16>
      scf.yield %r0_flat, %r1_flat, %r2_flat, %r3_flat : vector<64xi16>, vector<64xi16>, vector<64xi16>, vector<64xi16>
    }
    ```
    
    Returns a handle to the transformed loop.
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def HoistCastPairOp : Op<Transform_Dialect, "air.hoist_cast_pair",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Hoist extension/truncation operation pairs out of a loop";
  let description = [{
    This transform takes handles to an extension operation (arith.extsi, arith.extui, or arith.extf),
    a truncation operation (arith.trunci or arith.truncf), and their parent scf.for loop.
    It hoists the extension/truncation pair out of the loop by:

    1. Moving the extension operation before the loop to extend the initial iter_arg value
    2. Changing the loop's iter_arg type from the narrow type to the wide type
    3. Removing the extension from inside the loop (now using the iter_arg directly)
    4. Removing the truncation from inside the loop
    5. Adding a truncation after the loop to convert the result back to the narrow type
    
    Supports the following extension/truncation pairs:

    - Integer signed extension: arith.extsi + arith.trunci
    - Integer unsigned extension: arith.extui + arith.trunci
    - Floating-point extension: arith.extf + arith.truncf
    
    This optimization is beneficial when accumulator values are repeatedly extended to
    a wider type for computation and then truncated back to a narrow type at each iteration.
    By keeping the accumulator in the wide type throughout all loop iterations, we eliminate
    redundant extend/truncate operations.
    
    Example (Integer):
    ```mlir
    // Before:
    %init = ... : vector<64xi16>
    %result = scf.for %i = %c0 to %c4 step %c1 iter_args(%arg = %init) -> (vector<64xi16>) {
      %arg_shaped = vector.shape_cast %arg : vector<64xi16> to vector<1x1x8x8xi16>
      %arg_ext = arith.extsi %arg_shaped : vector<1x1x8x8xi16> to vector<1x1x8x8xi32>
      // ... computation using %arg_ext ...
      %result_i32 = vector.contract ... : ... into vector<1x1x8x8xi32>
      %result_i16 = arith.trunci %result_i32 : vector<1x1x8x8xi32> to vector<1x1x8x8xi16>
      %result_flat = vector.shape_cast %result_i16 : vector<1x1x8x8xi16> to vector<64xi16>
      scf.yield %result_flat : vector<64xi16>
    }
    
    // After:
    %init = ... : vector<64xi16>
    %init_shaped = vector.shape_cast %init : vector<64xi16> to vector<1x1x8x8xi16>
    %init_ext = arith.extsi %init_shaped : vector<1x1x8x8xi16> to vector<1x1x8x8xi32>
    %init_flat = vector.shape_cast %init_ext : vector<1x1x8x8xi32> to vector<64xi32>
    %result_i32 = scf.for %i = %c0 to %c4 step %c1 iter_args(%arg = %init_flat) -> (vector<64xi32>) {
      %arg_shaped = vector.shape_cast %arg : vector<64xi32> to vector<1x1x8x8xi32>
      // ... computation using %arg_shaped directly (no extsi needed) ...
      %result_i32 = vector.contract ... : ... into vector<1x1x8x8xi32>
      %result_flat = vector.shape_cast %result_i32 : vector<1x1x8x8xi32> to vector<64xi32>
      scf.yield %result_flat : vector<64xi32>
    }
    %result_shaped = vector.shape_cast %result_i32 : vector<64xi32> to vector<1x1x8x8xi32>
    %result_i16 = arith.trunci %result_shaped : vector<1x1x8x8xi32> to vector<1x1x8x8xi16>
    %result = vector.shape_cast %result_i16 : vector<1x1x8x8xi16> to vector<64xi16>
    ```
    
    Example (Floating-point):
    ```mlir
    // Before:
    %init = ... : vector<64xbf16>
    %result = scf.for %i = %c0 to %c4 step %c1 iter_args(%arg = %init) -> (vector<64xbf16>) {
      %arg_ext = arith.extf %arg : vector<64xbf16> to vector<64xf32>
      // ... computation using %arg_ext ...
      %result_f32 = vector.fma ... : vector<64xf32>
      %result_bf16 = arith.truncf %result_f32 : vector<64xf32> to vector<64xbf16>
      scf.yield %result_bf16 : vector<64xbf16>
    }
    
    // After:
    %init = ... : vector<64xbf16>
    %init_ext = arith.extf %init : vector<64xbf16> to vector<64xf32>
    %result_f32 = scf.for %i = %c0 to %c4 step %c1 iter_args(%arg = %init_ext) -> (vector<64xf32>) {
      // ... computation using %arg directly (no extf needed) ...
      %result_f32 = vector.fma ... : vector<64xf32>
      scf.yield %result_f32 : vector<64xf32>
    }
    %result = arith.truncf %result_f32 : vector<64xf32> to vector<64xbf16>
    ```
    
    Requirements:

    - Extension and truncation operations must be in the same scf.for loop
    - Extension must extend an iter_arg (or value derived from iter_arg via shape_cast)
    - Truncation result must be yielded (directly or indirectly via shape_cast)
    - Extension and truncation operations must form a valid pair (matching types)
    
    Returns a handle to the transformed loop.
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$extension_op,
                       TransformHandleTypeInterface:$truncation_op,
                       TransformHandleTypeInterface:$loop_op);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$extension_op `,` $truncation_op `,` $loop_op attr-dict `:` functional-type(operands, results)";
}

def HoistVectorTransferPointersOp : Op<Transform_Dialect, "air.hoist_vector_transfer_pointers",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Optimize vector transfers by hoisting pointer computations out of loops";
  let description = [{
    This transform takes a handle to an scf.for loop and optimizes vector transfer operations
    (vector.transfer_read and vector.transfer_write) inside the loop by:

    1. Flattening the vector types to 1D using vector.shape_cast before and after the transfer
    2. Flattening multi-dimensional memrefs to 1D using memref.collapse_shape
    3. Computing a linearized base pointer from the operation's indices using affine.apply
    4. Hoisting the base pointer computation out of the loop
    5. For IV-dependent indices:
       - Passing base pointers as iter_args to the loop
       - Using the pointer iter_arg directly in the loop body
       - Incrementing the pointer by a constant stride at each iteration
       - Yielding the updated pointer for the next iteration
    
    This optimization converts expensive multi-dimensional address calculations inside loops
    into simple "pointer + constant" arithmetic with iter_args, which is particularly beneficial 
    for hardware accelerators with limited address computation capabilities.
    
    Example with IV-dependent indices:
    ```mlir
    // Before:
    scf.for %i = %c0 to %c8 step %c1 {
      %val = vector.transfer_read %mem[%c0, %i], %pad 
        : memref<32x32xi16>, vector<8x8xi16>
      // ... computation ...
      vector.transfer_write %result, %mem[%c0, %i] 
        : vector<8x8xi16>, memref<32x32xi16>
    }
    
    // After:
    %flat_mem = memref.collapse_shape %mem [[0, 1]] : memref<32x32xi16> into memref<1024xi16>
    %base_ptr = affine.apply affine_map<(d0, d1) -> (d0 * 32 + d1)>(%c0, %c0)
    %stride = arith.constant 1 : index
    scf.for %i = %c0 to %c8 step %c1 iter_args(%ptr = %base_ptr) -> (index) {
      %val_1d = vector.transfer_read %flat_mem[%ptr], %pad : memref<1024xi16>, vector<64xi16>
      %val = vector.shape_cast %val_1d : vector<64xi16> to vector<8x8xi16>
      // ... computation ...
      %result_1d = vector.shape_cast %result : vector<8x8xi16> to vector<64xi16>
      vector.transfer_write %result_1d, %flat_mem[%ptr] : vector<64xi16>, memref<1024xi16>
      %next_ptr = arith.addi %ptr, %stride : index
      scf.yield %next_ptr : index
    }
    ```
    
    Requirements:

    - Target must be an scf.for operation
    - Vector transfer operations must have concrete vector types (no dynamic dimensions)
    - The memref must have static shapes for proper stride calculation
    
    Returns a handle to the transformed loop.
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def ConvertDivfSqrtToRsqrtOp : Op<Transform_Dialect, "air.convert_divf_sqrt_to_rsqrt",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Convert arith.divf(1.0, math.sqrt(x)) pattern to math.rsqrt(x)";
  let description = [{
    This transform walks through operations with the IsolatedFromAbove trait
    (such as func.func, air.herd, air.segment, etc.) and identifies the pattern 
    of dividing a constant 1.0 by the result of math.sqrt, converting it to a 
    single math.rsqrt operation.
    
    The transformation looks for:
    ```mlir
    %sqrt = math.sqrt %x : vector<NxT>
    %rsqrt = arith.divf %cst_1.0, %sqrt : vector<NxT>
    ```
    
    And replaces it with:
    ```mlir
    %rsqrt = math.rsqrt %x : vector<NxT>
    ```
    
    Safety conditions checked:

    1. The numerator must be exactly 1.0 (constant or constant splat for vectors)
    2. The sqrt result should have exactly one use (the divf)
    3. Both operations must work on the same floating-point type
    
    This optimization is beneficial for hardware accelerators that have native
    rsqrt instructions, as it's typically faster and more accurate than
    separate sqrt + division operations. This is a common pattern in layer
    normalization and other neural network operations.
    
    Example usage:
    ```mlir
    %herd = transform.structured.match ops{["air.herd"]} in %arg0 
      : (!transform.any_op) -> !transform.any_op
    transform.air.convert_divf_sqrt_to_rsqrt %herd
    ```
    
    Returns a handle to the transformed operation.
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def BroadcastBeforeUnaryOp : Op<Transform_Dialect, "air.broadcast_before_unary",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Move vector.broadcast before element-wise unary operations to enable vector execution";
  let description = [{
    This transform identifies patterns where an element-wise unary operation operates on a
    single-element vector or scalar and its result is immediately broadcast to a larger vector.
    It rearranges the operations to broadcast first, then apply the unary operation,
    allowing the operation to execute on the full vector which can be more efficient on
    vector engines.

    Pattern matched (vector<1xT>):
    ```mlir
    %unary_result = unary_op %x : vector<1xT>
    %result = vector.broadcast %unary_result : vector<1xT> to vector<NxT>
    ```

    Pattern matched (scalar):
    ```mlir
    %unary_result = unary_op %x : T
    %result = vector.broadcast %unary_result : T to vector<NxT>
    ```

    Transformed to:
    ```mlir
    %broadcast = vector.broadcast %x : vector<1xT> (or T) to vector<NxT>
    %result = unary_op %broadcast : vector<NxT>
    ```

    This is mathematically valid for element-wise operations where op(broadcast(x)) == broadcast(op(x)).

    By default (when op_name is not specified), the transform uses trait-based checking to
    automatically support all Pure, single-operand, single-result, element-wise operations
    in math/arith dialects. If op_name is specified, only operations with that exact name
    are transformed.

    Safety conditions checked:

    1. The unary op must operate on a single-element vector (e.g., vector<1xf32>) or a scalar (e.g., f32)
    2. The unary op result must have exactly one use (the broadcast)
    3. The unary op must have exactly one operand and one result
    4. Both operations must work on the same element type
    5. If op_name is specified, the operation name must match
    6. If op_name is empty, the operation must pass trait-based validation

    This optimization is particularly beneficial for hardware accelerators like AMD AIEs
    that can only execute certain operations on vector engines, not on scalar units.
    Common in layer normalization and other neural network operations.

    Example usage (all qualifying unary ops):
    ```mlir
    %func = transform.structured.match ops{["func.func"]} in %arg0
      : (!transform.any_op) -> !transform.any_op
    transform.air.broadcast_before_unary %func
    ```

    Example usage (specific operation only):
    ```mlir
    %func = transform.structured.match ops{["func.func"]} in %arg0
      : (!transform.any_op) -> !transform.any_op
    transform.air.broadcast_before_unary %func {op_name = "math.rsqrt"}
    ```

    Returns a handle to the transformed operation.
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$target,
                       OptionalAttr<StrAttr>:$op_name);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat =
      "$target prop-dict attr-dict `:` functional-type(operands, results)";
}

def NormalizeForBoundsOp : Op<Transform_Dialect, "air.normalize_for_bounds",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Normalize scf.for loop bounds by folding affine.apply on induction variable";
  let description = [{
    This transform normalizes an scf.for loop by folding affine.apply operations
    that multiply the induction variable by a constant factor into the loop bounds.
    
    The transformation looks for patterns where the induction variable is multiplied
    by a constant via affine.apply, and folds this multiplication into the loop bounds
    to eliminate the affine.apply operation.
    
    For example, if a loop iterates with bounds (0, 64, step=8) and has an affine.apply
    that scales the induction variable by 8 (i.e., affine_map<(d0) -> (d0 * 8)>), 
    the transformation will:

    1. Scale the loop bounds to (0, 512, step=64)
    2. Replace all uses of the affine.apply result with the induction variable directly
    3. Erase the affine.apply operation
    
    Example:
    ```mlir
    // Before:
    scf.for %i = %c0 to %c64 step %c8 {
      %scaled = affine.apply affine_map<(d0) -> (d0 * 8)>(%i)
      // ... uses of %scaled ...
    }
    
    // After:
    scf.for %i = %c0 to %c512 step %c64 {
      // ... uses of %i directly (scaled bounds) ...
    }
    ```
    
    The transform supports:

    - Affine maps of the form `(d0) -> (d0 * constant)`
    - Both positive and negative scaling constants
    - Multiple affine.apply operations on the same induction variable (applies the first found)
    
    Returns a handle to the transformed loop.
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def NormalizeLoopToUnitStepOp : Op<Transform_Dialect, "air.normalize_loop_to_unit_step",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Rewrite scf.for to count from 0 by 1, the IV's value an affine.apply";
  let description = [{
    Rewrites each target `scf.for %i = %lb to %ub step %s` in place as
    `scf.for %j = 0 to ceildiv(%ub - %lb, %s) step 1`, replacing the uses of
    `%i` with `affine.apply (%j * %s + %lb)`. The inverse of
    `air.normalize_for_bounds`.

    Offsets computed from the induction variable then show their stride, so
    that `tensor.bubble_up_extract_slice` can prove a slice of a collapsed
    dim aligned to the inner dims: a slice at `%j * 8` of a dim collapsed
    from 64x4 is, one at `%i` (step 8) cannot be shown to be.

    The targets must be signed loops over `index`; otherwise this is a
    silenceable failure and no loop is rewritten.

    Returns the rewritten loops.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def MergeSiblingCopiesOp : Op<Transform_Dialect, "air.merge_sibling_copies",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Copy several views of one buffer as one copy of their bounding region";
  let description = [{
    Finds the `memref.copy` ops under `target` that copy a
    `memref.reinterpret_cast` of a common base into a fresh `memref.alloc`
    read only through `bufferization.to_tensor`, and merges those whose
    views differ only by a constant offset: same base, element type, strides
    and destination memory space, in the same block, with no write between
    them. Each group becomes one alloc and one copy of the views' bounding
    region, and each original buffer's `bufferization.to_tensor` a
    `tensor.extract_slice` of the merged buffer's tensor. Several fields of
    one packed buffer then move as one DMA stream.

    The offsets must differ by a provable constant, which must decompose
    along the strides into a position on the common view's grid. The region
    may not hold more elements than the copies it replaces, nor end past
    the last element any of them reads. Copies that do not qualify are left
    alone.

    Returns the merged copies.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def CoalesceSlicesOp : Op<Transform_Dialect, "air.coalesce_slices",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Read sibling slices of one tensor through a single copy";
  let description = [{
    Groups the `tensor.extract_slice` ops that produce the inputs of the
    `target` ops, directly or through `tensor.expand_shape` and
    `tensor.collapse_shape` ops, by source. A
    group of two or more unit-stride slices in one block, whose offsets in
    each dimension are either the same value or constants, is rewritten as
    one `linalg.copy` of the slices' bounding region into a `tensor.empty`,
    with each slice taken from that copy. An offset counts as a constant
    when it simplifies to one through `affine.apply`,
    `affine.delinearize_index` and `arith.addi` / `arith.muli` by constants.
    The region may not hold more elements than the slices it replaces.

    In each dimension listed in `full_dims`, the region instead spans the
    whole source, which must have a static size there, and the slices'
    offsets must be constants. A group may then be a single slice. This is
    for data whose transfer must cover the whole extent even though only
    part of it is read, such as a packet with an unused tail.

    Promoting the returned copies (with
    `transform.structured.bufferize_to_allocation`) then moves the region
    with one DMA instead of one per slice.

    Returns the new `linalg.copy` ops.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                   DefaultValuedAttr<DenseI64ArrayAttr, "{}">:$full_dims);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target (`full_dims` `=` $full_dims^)? attr-dict `:` functional-type(operands, results)";
}

def MergeAdjacentReadsOp : Op<Transform_Dialect, "air.merge_adjacent_reads",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Read two adjacent pieces of memory as one wider vector";
  let description = [{
    Merges two `vector.transfer_read` ops in one block of `target` into one
    read of both, whose halves (`vector.extract_strided_slice` of it
    flattened, cast back to the reads' type) replace them. The reads take
    the same type from the same memref with a minor identity map, the same
    padding, no mask and all dims in bounds, at indices that differ only in
    one dim d, where the second's is one more. The memref holds scalars of
    the vector's element type. In d and every dim before it in the vector, the
    vectors have extent 1; every vector dim after d covers its memref dim,
    and the memref is contiguous from d on: the reads are adjacent pieces.
    The merged vector, the reads' type with extent 2 in d, holds at most
    `max_bits` bits, and nothing between the reads may write what the
    second one reads. The merged read takes the place of the first.

    With `max_bits` set to a vector register's width, two reads of half a
    register each become one read of the whole register.

    Returns a handle to the target.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                   I64Attr:$max_bits);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target `max_bits` `=` $max_bits attr-dict `:` functional-type(operands, results)";
}

def SinkOperandProducersOp : Op<Transform_Dialect, "air.sink_operand_producers",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Move the ops that compute some operands of an op right before it";
  let description = [{
    For each `target`, finds the ops of its block that compute the operands
    at `operand_indices`, directly or through each other (including values
    their regions use), and moves them, in their order, to right before the
    target.

    An op stays where it is if it is not known to be free of memory effects
    (ops without an effects interface included), or if one of its results is
    used other than by the target and those ops (uses nested in their
    regions count as theirs; uses in other blocks count as other uses). The
    ops it depends on then stay too, before it.

    After bufferization the producers become the core's transfers into its
    buffers, so this sets the program order of those transfers.

    Returns no handle. An index the target has no operand for is a
    silenceable error, reported before anything moves.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                   DenseI64ArrayAttr:$operand_indices);
  let assemblyFormat = "$target `operand_indices` `=` $operand_indices attr-dict `:` type($target)";
}

def SinkViewsIntoOp : Op<Transform_Dialect, "air.sink_views_into",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Make the memref views an op's regions use inside them";
  let description = [{
    For each `target`, an op with one region of one block (such as an
    `scf.for`), each memref view that the region uses, made outside it by a
    `memref.reinterpret_cast`, `memref.subview`, `memref.cast`,
    `memref.expand_shape` or `memref.collapse_shape` outside the region
    moves to the start of the
    region, or, if something outside the region uses it too, a copy of it
    does; so do the views they are made of.

    The region then uses the buffers the views are of and the values that
    give their offsets and sizes, rather than the views. (A memory-space
    cast stays: it is the buffer, in another memory space.) Outlined
    (`transform.loop.outline`), it is a function that takes a core's buffer
    and an offset, not a view at a run-time offset, which a core calls
    through a bare pointer that carries no offset.

    Returns no handle.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let assemblyFormat = "$target attr-dict `:` type($target)";
}

def FoldIterArgsIntoInductionVarOp : Op<Transform_Dialect, "air.fold_iter_args_into_induction_var",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Compute values advanced by a fixed step from the induction variable";
  let description = [{
    Each target is an `scf.for`. An integer or index iteration argument whose
    yielded value is itself plus a value defined outside the loop is a linear
    function of the iteration count. Its uses in the body read
    `init + i * delta` instead, where `i` is the iteration number
    `(iv - lb) / step`, the loop's result reads `init + n * delta` for the
    trip count `n`, and the argument is then passed through unchanged, which
    canonicalization removes.

    Loops written with pointer increments carry their offsets this way. An
    offset computed from the induction variable can be folded into a DMA's
    strides; one carried by the loop cannot.

    Returns the loops.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def HoistLoopCarriedPackOp : Op<Transform_Dialect, "air.hoist_loop_carried_pack",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Carry a packed value through an scf.for instead of packing it every iteration";
  let description = [{
    Each target is an `scf.for`. An iteration argument qualifies when it is
    read in the body by one `linalg.pack` and the value yielded back to it is
    a `linalg.unpack` with the same layout, used only by the yield; the pack
    has no padding. A `tensor.expand_shape` and a `tensor.collapse_shape`
    with the same reassociation qualify the same way. That is the shape
    packing a loop-carried accumulator leaves:

    ```mlir
    %r = scf.for ... iter_args(%acc = %init) {
      %p = linalg.pack %acc ... into %empty
      %x = <compute on %p>
      %u = linalg.unpack %x ... into %acc
      scf.yield %u
    }
    ```

    The loop then carries the packed value instead. The pack moves before
    the loop, applied to the initial value, and the unpack after it:

    ```mlir
    %p0 = linalg.pack %init ... into %empty
    %r:2 = scf.for ... iter_args(%acc = %init, %pa = %p0) {
      %x = <compute on %pa>
      scf.yield %acc, %x
    }
    %u = linalg.unpack %r#1 ... into %r#0
    ```

    The pack's destination, and the unpack's unless it is the iteration
    argument itself, must be defined outside the loop, or be a
    `tensor.empty` or `bufferization.alloc_tensor` (without a copy) of
    sizes defined there, which is built again outside the loop. Iteration
    arguments that do not qualify are left alone; a target with none is a
    silenceable failure.

    Returns the new loops and the hoisted packs.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$loops,
                      TransformHandleTypeInterface:$packs);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def LinearizeVectorsOp : Op<Transform_Dialect, "air.linearize_vectors",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Rewrite n-D elementwise vector computation as rank-1 vectors";
  let description = [{
    Rewrites the elementwise vector computation nested in `target` so every
    value it produces is a rank-1 vector, the form the AIE vector lowerings
    handle. A rank-2+ elementwise op would otherwise be unrolled along its
    leading dims during LLVM lowering into one narrow op per innermost row.
    `target` need not be isolated from above.

    The rewrite runs in phases, each on the ops the previous ones leave:

    1. Transfer reads the AIE core lowering cannot take become ones it can:
       - a read broadcasting along a memref dim of extent 1 (a map like
         `(d0, d1, d2) -> (d0, 0, d2)`) becomes an identity-map read and a
         `vector.broadcast`;
       - a read whose vector is not one contiguous run of its memref (a 4x8
         block of rows 64 wide) becomes one read per innermost row and
         `vector.insert`s; the rows must be in bounds;
       - a rank-1 read whose map selects one dim followed only by unit dims
         reads the collapsed memref with a minor identity map;
       - a read of the dims just above the innermost one, with the
         innermost index a constant `k` and that dim's extent `s` between 2
         and 8, becomes a read that includes the innermost dim and a
         `vector.shuffle` taking every `s`-th lane from `k`.
    2. Upstream vector linearization of the elementwise ops, constants,
       `vector.bitcast`, `vector.insert` and `vector.broadcast` (the last
       as a `vector.shuffle`). Values crossing into ops left alone are
       reshaped with `vector.shape_cast`; transfers, contractions and loops
       keep their n-D types.
    3. Rank-1 rewrites:
       - `(x >> [0, 4, 8, ...]) & 15` on 16- or 32-bit lanes, where lane l
         of `x` is word `l / k` of one vector (`k` fields per word), the
         words its lanes or narrower ones extended to them (bytes, two
         fields each), is unpacked as `vector.bitcast` to i4 and
         `arith.extui`, or with `aievec.unpack` on AIE2P when it is exactly
         64 or 128 fields; another mask of at most 4 bits of the same shift
         takes those bits of the fields;
       - an f32 `addf(mulf(a, b), c)` with `a` and `b` widened from bf16
         becomes `vector.fma`, when both ops carry the `contract` fast-math
         flag or `contract` is set here: contraction drops the product's
         rounding;
       - elementwise float ops wider than the native width are halved until
         they fit: 32 lanes for bf16, `f32_lanes` for ops on f32;
       - an f32 add, sub or mul on fewer than 16 lanes, or an elementwise
         op on integers (comparisons, choices and conversions from or to
         them included) on fewer than 512 bits, whose result is only
         replicated (a value per row, broadcast across the row) is done on
         replicated operands instead;
       - a strided rank-1 read that is in bounds is read element by element.
    4. On AIE2P, with `f32_lanes` 32: a 32-lane bf16 x bf16 + f32
       `vector.fma` becomes `aievec.mac_elem` and a 32-lane f32 to bf16
       `arith.truncf` (default rounding) `aievec.srs`. With `f32_lanes` 64:
       the 64-lane fma becomes the `llvm.aie2p.I1024.I1024.ACC2048.bf.mac.conf`
       intrinsic, `subf(c, mulf(a, b))` (with `a` widened from bf16 and `b`
       widened from bf16 or a splat that bf16 represents exactly) the
       matching `bf.msc.conf` under the same condition as the fma, the 64-lane truncf two `aievec.srs` (stored as
       two halves
       when its only use is a shape_cast to an in-bounds memref write), and
       `bf16(0x4300 | zext(q))` for unpacked 4-bit `q` two
       `llvm.aie2p.vshuffle` byte interleaves of `q` with 0x43. Intrinsics
       are called through private `func.func` declarations of their names.

    `arch` is `"aie2"` (default) or `"aie2p"`. `f32_lanes` is 16 (default),
    or 32 or 64 on AIE2P.

    Run it after vectorization, then canonicalize so that adjacent
    `vector.shape_cast` pairs fold.

    Example:
    ```mlir
    %s = vector.transfer_read %scale[%c0, %c0, %c0], %pad
        {in_bounds = [true, true, true],
         permutation_map = affine_map<(d0, d1, d2) -> (d0, 0, d2)>}
        : memref<1x1x8xbf16>, vector<1x4x8xbf16>
    %w = arith.mulf %q, %s : vector<1x4x8xbf16>
    ```
    becomes
    ```mlir
    %r = vector.transfer_read %scale[%c0, %c0, %c0], %pad
        {in_bounds = [true, true, true]} : memref<1x1x8xbf16>, vector<1x1x8xbf16>
    %r1 = vector.shape_cast %r : vector<1x1x8xbf16> to vector<8xbf16>
    %s1 = vector.shuffle %r1, %r1 [0, 1, ..., 7, 0, 1, ..., 7, ...]
        : vector<8xbf16>, vector<8xbf16>
    %q1 = vector.shape_cast %q : vector<1x4x8xbf16> to vector<32xbf16>
    %w1 = arith.mulf %q1, %s1 : vector<32xbf16>
    ```

    Returns a handle to `target`.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                   DefaultValuedStrAttr<StrAttr, "aie2">:$arch,
                   DefaultValuedAttr<I64Attr, "16">:$f32_lanes,
                   UnitAttr:$contract);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target (`arch` `=` $arch^)? (`f32_lanes` `=` $f32_lanes^)? (`contract` $contract^)? attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def PushUnpackThroughSlicesOp : Op<Transform_Dialect, "air.push_unpack_through_slices",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Move a linalg.unpack below an expand_shape and the single-index slices of it";
  let description = [{
    Each target is a `linalg.unpack` whose only user is a
    `tensor.expand_shape` splitting exactly one packed dim `d` into `[n, s]`,
    whose users are all rank-reducing `tensor.extract_slice`s taking one
    index `k` of the `s` dim and all of every other dim, and whose inner
    tile `t` on `d` is a multiple of `s`. Each slice is rewritten as an
    unpack, with inner tile `t / s` on `d`, of the packed source's tile dim
    split into `[t / s, s]` and sliced at `k`.

    Then an all-parallel `linalg.generic` with identity maps whose inputs
    are all such unpacks, of one layout, that does not use `linalg.index`
    and does not read its output, runs on the packed values with one unpack
    after it.

    Every target is matched before any is rewritten; a target that does not
    match is a silenceable failure.

    Returns the new unpacks.
  }];
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def ConvertSize1VectorToScalarOp : Op<Transform_Dialect, "air.convert_size1_vector_to_scalar",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Convert size-1 vector operations to scalar operations following LLVM's approach";
  let description = [{
    This transform converts operations on size-1 vectors (e.g., vector<1xf32>, vector<1x1xi32>) 
    to use scalar operations instead. Following LLVM's VectorDropLeadUnitDim pattern, it uses
    rewrite patterns (NOT a TypeConverter) and inserts extract/broadcast operations at boundaries.
    
    **Key transformations:**

    1. **vector.transfer_read** with vector<1xT> → **memref.load** (scalar) + **vector.broadcast**
    2. **vector.transfer_write** with vector<1xT> → **vector.extract** + **memref.store** (scalar)

    Transfers 1 and 2 are converted only when unmasked and in bounds: a masked-off
    or out-of-bounds element reads as the padding value and is not written, which
    a load and a store would not respect. Other transfers are left as they are.
    3. **vector.load** with vector<1xT> → **memref.load** (scalar) + **vector.broadcast**
    4. **vector.store** with vector<1xT> → **vector.extract** + **memref.store** (scalar)
    5. **Elementwise operations** on vector<1xT> → **vector.extract** + scalar op + **vector.broadcast**
    
    **Important:** Function signatures and block argument types remain as vector<1xT>. 
    Only the operations inside are converted to scalars, with extract/broadcast at boundaries.
    Canonicalization then folds redundant extract(broadcast(x)) → x pairs.
    
    Example with memory operations:
    ```mlir
    // Before:
    %v = vector.transfer_read %mem[%i, %j], %pad {in_bounds = [true]} : memref<8x8xf32>, vector<1xf32>
    %result = arith.mulf %v, %v : vector<1xf32>
    vector.transfer_write %result, %mem[%i, %j] {in_bounds = [true]} : vector<1xf32>, memref<8x8xf32>
    
    // After:
    %scalar = memref.load %mem[%i, %j] : memref<8x8xf32>
    %result = arith.mulf %scalar, %scalar : f32
    memref.store %result, %mem[%i, %j] : memref<8x8xf32>
    ```
    
    Example with function arguments (extract/broadcast at boundaries):
    ```mlir
    // Before:
    func.func @foo(%a: vector<1xf32>, %b: vector<1xf32>) -> vector<1xf32> {
      %add = arith.addf %a, %b : vector<1xf32>
      %mul = arith.mulf %add, %a : vector<1xf32>
      return %mul : vector<1xf32>
    }
    
    // After:
    func.func @foo(%a: vector<1xf32>, %b: vector<1xf32>) -> vector<1xf32> {
      %0 = vector.extract %a[0] : f32 from vector<1xf32>
      %1 = vector.extract %b[0] : f32 from vector<1xf32>
      %2 = arith.addf %0, %1 : f32
      %3 = vector.extract %a[0] : f32 from vector<1xf32>
      %4 = arith.mulf %2, %3 : f32
      %5 = vector.broadcast %4 : f32 to vector<1xf32>
      return %5 : vector<1xf32>
    }
    ```
    
    Example with loops (boundaries preserved):
    ```mlir
    // Before:
    %result = scf.for %i = %c0 to %c4 step %c1 iter_args(%arg = %init) -> (vector<1xf32>) {
      %add = arith.addf %arg, %cst : vector<1xf32>
      scf.yield %add : vector<1xf32>
    }
    
    // After:
    %result = scf.for %i = %c0 to %c4 step %c1 iter_args(%arg = %init) -> (vector<1xf32>) {
      %0 = vector.extract %arg[0] : f32 from vector<1xf32>
      %1 = arith.addf %0, %cst_scalar : f32
      %2 = vector.broadcast %1 : f32 to vector<1xf32>
      scf.yield %2 : vector<1xf32>
    }
    ```
    
    **Result:** Clean scalar operations on memref.load/store with extract/broadcast only 
    at region boundaries. Canonicalization folds adjacent extract/broadcast pairs automatically.
    
    Usage:
    ```mlir
    %func = transform.structured.match ops{["func.func"]} in %arg0 
      : (!transform.any_op) -> !transform.any_op
    transform.air.convert_size1_vector_to_scalar %func
    ```
    
    Returns a handle to the transformed operation.
  }];
  
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def FoldUnitExtentDimsOp : Op<Transform_Dialect, "air.fold_unit_extent_dims",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Fold unit-extent dimensions with bounded greedy iterations";
  let description = [{
    Applies linalg fold_unit_extent_dims_via_reshapes patterns to the target
    function with a bounded number of greedy rewrite iterations. This is needed
    because LLVM 23's populateFoldUnitExtentDimsPatterns doesn't converge in
    the greedy driver on IR with air.herd ops containing unit-extent memref
    dimensions. This op runs the patterns with a limited iteration count and
    ignores non-convergence, preserving the partial results.

    Also applies canonicalization, tiling canonicalization, and scf.for loop
    canonicalization patterns alongside fold_unit_extent to ensure proper
    pattern interactions.

    Returns a handle to the modified function.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def OverrideMemRefMemorySpaceOp : Op<Transform_Dialect, "air.override_memref_memory_space",
    [FunctionalStyleTransformOpTrait, MemoryEffectsOpInterface,
     DeclareOpInterfaceMethods<TransformOpInterface>]> {
  let summary = "Override memref memory spaces within a target operation scope";
  let description = [{
    Overrides the memory space of all `memref.alloc` operations within the target
    operation to the specified `memory_space` value. The scope is inferred from
    the target operation type:

    - `air.herd` -> overrides allocs inside the herd (L1)
    - `air.segment` -> overrides allocs inside the segment but NOT inside herds (L2)
    - `air.launch` -> overrides allocs inside the launch but NOT inside segments/herds
    - `func.func` -> overrides allocs inside the function but NOT inside launch/segment/herds

    This exclusive scoping allows assigning different memory spaces at different
    hierarchy levels by invoking the op multiple times with different targets.

    After overriding alloc types, the op also:

    1. Propagates updated types through AIR hierarchy block arguments
    2. Corrects memory spaces of view-like operations (subview, reinterpret_cast, etc.)

    This is the transform dialect equivalent of the `air-override-memref-memory-space` pass.

    Example:
    ```mlir
    // Override herd allocs to L1 (memory_space 2)
    %herd = transform.structured.match ops{["air.herd"]} in %arg1
      : (!transform.any_op) -> !transform.any_op
    transform.air.override_memref_memory_space %herd {memory_space = 2}
      : (!transform.any_op) -> !transform.any_op

    // Override func-level allocs to L2 (memory_space 1), excluding herds
    %func = transform.structured.match ops{["func.func"]} in %arg1
      : (!transform.any_op) -> !transform.any_op
    transform.air.override_memref_memory_space %func {memory_space = 1}
      : (!transform.any_op) -> !transform.any_op
    ```
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                   I32Attr:$memory_space);
  let results = (outs TransformHandleTypeInterface:$result);
  let assemblyFormat =
      "$target prop-dict attr-dict `:` functional-type(operands, results)";
}

#endif // AIR_TRANSFORM_OPS
