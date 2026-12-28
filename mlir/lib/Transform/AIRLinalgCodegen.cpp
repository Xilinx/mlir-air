//===- AIRLinalgCodegen.cpp -------------------------------------*- C++ -*-===//
//
// Copyright (C) 2021-2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "air/Transform/AIRLinalgCodegen.h"
#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Dialect/AIR/AIRTransformOps.h"
#if AIR_ENABLE_AIE
#include "air/Transform/AIRDependencyScheduleOpt.h"
#endif
#include "air/Util/CostModel.h"
#include "air/Util/Outliner.h"
#include "air/Util/Util.h"

#include "mlir/Analysis/AliasAnalysis/LocalAliasAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Utils/VectorUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Inliner.h"
#include "mlir/Transforms/InliningUtils.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetVector.h"

#include <numeric>
#include <optional>

#define DEBUG_TYPE "air-linalg-codegen"

using namespace mlir;

namespace xilinx {
namespace air {

struct FoldSubViewOpsPattern : public OpRewritePattern<memref::SubViewOp> {
  using OpRewritePattern<memref::SubViewOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::SubViewOp op,
                                PatternRewriter &rewriter) const override {
    if (!dyn_cast_or_null<memref::SubViewOp>(op.getSource().getDefiningOp()))
      return failure();

    auto source_subview =
        cast<memref::SubViewOp>(op.getSource().getDefiningOp());

    // Offsets only add, and op's strides carry over, when the source is a
    // non-rank-reducing, unit-stride subview.
    if (source_subview.getSourceType().getRank() !=
        source_subview.getType().getRank())
      return failure();
    if (!llvm::all_of(source_subview.getStaticStrides(),
                      [](int64_t s) { return s == 1; }))
      return failure();

    auto offsets = op.getOffsets().begin();
    auto source_offsets = source_subview.getOffsets().begin();
    SmallVector<Value, 4> result_offsets;

    auto static_offsets = op.getStaticOffsets();
    auto source_static_offsets = source_subview.getStaticOffsets();
    SmallVector<int64_t, 4> result_static_offsets;

    for (auto p : llvm::zip(static_offsets, source_static_offsets)) {
      auto op_offset = std::get<0>(p);
      auto source_offset = std::get<1>(p);
      if (op_offset >= 0 && source_offset >= 0) {
        result_static_offsets.push_back(op_offset + source_offset);
      } else if (op_offset < 0 && source_offset >= 0) {
        result_static_offsets.push_back(op_offset);
        if (source_offset == 0) {
          result_offsets.push_back(*offsets++);
        } else {
          Value a = *offsets++;
          Value b = arith::ConstantIndexOp::create(rewriter, op.getLoc(),
                                                   source_offset);
          result_offsets.push_back(
              arith::AddIOp::create(rewriter, op.getLoc(), a.getType(), a, b));
        }
      } else if (op_offset >= 0 && source_offset < 0) {
        result_static_offsets.push_back(source_offset);
        if (op_offset == 0) {
          result_offsets.push_back(*source_offsets++);
        } else {
          Value a = *source_offsets++;
          Value b =
              arith::ConstantIndexOp::create(rewriter, op.getLoc(), op_offset);
          result_offsets.push_back(
              arith::AddIOp::create(rewriter, op.getLoc(), a.getType(), a, b));
        }
      } else if (op_offset < 0 && source_offset < 0) {
        Value a = *source_offsets++;
        Value b = *offsets++;
        result_offsets.push_back(
            arith::AddIOp::create(rewriter, op.getLoc(), a.getType(), a, b));
        result_static_offsets.push_back(source_offset);
      }
    }

    rewriter.replaceOpWithNewOp<memref::SubViewOp>(
        op.getOperation(), op.getType(), source_subview.getSource(),
        result_offsets, op.getSizes(), op.getStrides(),
        rewriter.getDenseI64ArrayAttr(result_static_offsets),
        op.getStaticSizes(), op.getStaticStrides());

    return success();
  }
};

struct MemrefsPattern : public OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern<memref::AllocOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::AllocOp op,
                                PatternRewriter &rewriter) const override {
    auto ty = op.getType();
    if (ty.hasStaticShape())
      return failure();

    std::vector<int64_t> shape = ty.getShape();
    if (op.getNumOperands() != shape.size())
      return failure();

    int dim = 0;
    for (auto oper : op.getOperands()) {
      if (auto c = oper.getDefiningOp<arith::ConstantIndexOp>())
        shape[dim] = c.value();
      else
        return failure();
      dim++;
    }
    Value newOp = rewriter.replaceOpWithNewOp<memref::AllocOp>(
        op, MemRefType::get(shape, ty.getElementType(), nullptr,
                            ty.getMemorySpace()));
    for (auto use : newOp.getUsers()) {
      if (auto launch = dyn_cast_if_present<air::HerdOp>(use)) {
        for (unsigned int i = 0; i < launch.getNumKernelOperands(); i++) {
          auto arg = launch.getKernelArguments()[i];
          auto oper = launch.getKernelOperand(i);
          if (oper == newOp) {
            Block *b = arg.getOwner();
            auto new_arg = b->insertArgument(arg.getArgNumber(),
                                             newOp.getType(), newOp.getLoc());
            rewriter.setInsertionPointToStart(&*launch.getRegion().begin());
            arg.replaceAllUsesWith(memref::CastOp::create(
                rewriter, op.getLoc(), arg.getType(), new_arg));
            b->eraseArgument(arg.getArgNumber());
          }
        }
      }
    }
    return success();
  }
};

// struct DimPattern
//     : public OpRewritePattern<memref::DimOp> {
//   using OpRewritePattern<memref::DimOp>::OpRewritePattern;

//   LogicalResult matchAndRewrite(memref::DimOp op,
//                                 PatternRewriter &rewriter) const override {
//     auto operTy =
//     llvm::dyn_cast_if_present<ShapedType>(op.memrefOrTensor().getType()); if
//     (!operTy.hasStaticShape())
//       return failure();

//     auto indexOp = op.index().getDefiningOp<arith::ConstantIndexOp>();
//     if (!indexOp)
//       return failure();

//     rewriter.replaceOp(op, indexOp.getResult());
//     return success();
//   }
// };

// Replace a pattern like this:
// %7 = memref.alloc() : memref<20736xi8>
// %8 = memref.view %7[%c0][] : memref<20736xi8> to
// memref<1x16x18x18xf32> With this %7 = memref.alloc() : memref<
// 1x16x18x18xf32, 2>
struct RemoveSubViewOpsPattern : public OpRewritePattern<memref::SubViewOp> {
  using OpRewritePattern<memref::SubViewOp>::OpRewritePattern;

  RemoveSubViewOpsPattern(MLIRContext *ctx, unsigned int fast_memory_space = 1);

  LogicalResult matchAndRewrite(memref::SubViewOp op,
                                PatternRewriter &rewriter) const override {
    auto view = op.getSource().getDefiningOp<memref::ViewOp>();
    if (!view)
      return failure();
    auto alloc = view.getSource().getDefiningOp<memref::AllocOp>();
    if (!alloc)
      return failure();

    // Resolve static shapes from constant size operands to avoid creating
    // dynamic allocs that later canonicalize into static alloc + memref.cast.
    // Note: getSizes() returns only dynamic size operands (one per `?` in the
    // shape), so we iterate over the full shape and consume from getSizes()
    // only for dynamic dimensions.
    SmallVector<int64_t> staticShape;
    SmallVector<Value> dynamicSizes;
    unsigned dynamicIdx = 0;
    for (int64_t dim : op.getType().getShape()) {
      if (ShapedType::isStatic(dim)) {
        staticShape.push_back(dim);
      } else {
        Value size = op.getSizes()[dynamicIdx++];
        APInt constVal;
        if (matchPattern(size, m_ConstantInt(&constVal))) {
          staticShape.push_back(constVal.getSExtValue());
        } else {
          staticShape.push_back(ShapedType::kDynamic);
          dynamicSizes.push_back(size);
        }
      }
    }

    /* Force memory space */
    Value newOp = rewriter.replaceOpWithNewOp<memref::AllocOp>(
        op,
        MemRefType::get(staticShape, op.getType().getElementType(), AffineMap(),
                        rewriter.getI32IntegerAttr(fast_space)),
        dynamicSizes);
    alloc.replaceAllUsesWith(newOp);
    return success();
  }

private:
  unsigned int fast_space;
};

struct RemoveViewOpsPattern : public OpRewritePattern<memref::ViewOp> {
  using OpRewritePattern<memref::ViewOp>::OpRewritePattern;

  RemoveViewOpsPattern(MLIRContext *ctx, unsigned int fast_memory_space = 1);

  LogicalResult matchAndRewrite(memref::ViewOp op,
                                PatternRewriter &rewriter) const override {
    auto alloc = op.getSource().getDefiningOp<memref::AllocOp>();
    if (!alloc)
      return failure();

    // Resolve static shapes from constant size operands to avoid creating
    // dynamic allocs that later canonicalize into static alloc + memref.cast.
    // Note: getSizes() returns only dynamic size operands (one per `?` in the
    // shape), so we iterate over the full shape and consume from getSizes()
    // only for dynamic dimensions.
    SmallVector<int64_t> staticShape;
    SmallVector<Value> dynamicSizes;
    unsigned dynamicIdx = 0;
    for (int64_t dim : op.getType().getShape()) {
      if (ShapedType::isStatic(dim)) {
        staticShape.push_back(dim);
      } else {
        Value size = op.getSizes()[dynamicIdx++];
        APInt constVal;
        if (matchPattern(size, m_ConstantInt(&constVal))) {
          staticShape.push_back(constVal.getSExtValue());
        } else {
          staticShape.push_back(ShapedType::kDynamic);
          dynamicSizes.push_back(size);
        }
      }
    }

    /* Force memory space */
    Value newOp = rewriter.replaceOpWithNewOp<memref::AllocOp>(
        op,
        MemRefType::get(staticShape, op.getType().getElementType(), AffineMap(),
                        rewriter.getI32IntegerAttr(fast_space)),
        dynamicSizes);
    alloc.replaceAllUsesWith(newOp);
    return success();
  }

private:
  unsigned int fast_space;
};

// Replace a pattern like this:
//  linalg.fill %a
//  ...
//  %b = alloc
//  copy %a -> %b
//  linalg.op with init tensor %b
//  ...
//  %c = alloc
//  copy %a -> %c
//  linalg.op with init tensor %c
//  ...
// with this:
//  %b = alloc
//  linalg.fill %b
//  linalg.op with init tensor %b
//  ...
//  %c = alloc
//  linalg.fill %c
//  linalg.op with init tensor %c
struct RemoveFillCopyLinalgPattern : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {

    auto iter = copyOp->getIterator();
    auto linalgOp = dyn_cast_if_present<linalg::LinalgOp>(++iter);
    if (!linalgOp)
      return failure();

    Value copyOper0 = copyOp->getOperand(0);
    Value copyOper1 = copyOp->getOperand(1);

    auto allocOp =
        dyn_cast_if_present<memref::AllocOp>(copyOper0.getDefiningOp());
    if (!allocOp)
      return failure();

    iter = allocOp->getIterator();
    Operation *fillOp = dyn_cast_if_present<linalg::FillOp>(++iter);
    if (!fillOp)
      return failure();

    auto num_uses = 0;
    for (auto &u : copyOper0.getUses()) {
      (void)u;
      num_uses++;
    }

    IRMapping map;
    map.map(copyOper0, copyOper1);
    rewriter.clone(*fillOp, map);
    rewriter.eraseOp(copyOp);
    if (num_uses <= 2)
      rewriter.eraseOp(fillOp);

    return success();
  }
};

// Replace a pattern like this:
//  memref.copy %1, %2 : memref<?xi32> to memref<?xi32>
//  linalg op with write to %1, no use of %2
//  memref.copy %1, %2 : memref<?xi32> to memref<?xi32>
// with this:
//  linalg op with write to %1, no use of %2
//  memref.copy %1, %2 : memref<?xi32> to memref<?xi32>
struct RemoveDeadCopyPattern : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp op,
                                PatternRewriter &rewriter) const override {

    auto iter = op->getIterator();
    auto linalgOp = dyn_cast_if_present<linalg::LinalgOp>(++iter);
    if (!linalgOp)
      return failure();
    auto copyOp = dyn_cast_if_present<memref::CopyOp>(++iter);
    if (!copyOp)
      return failure();

    auto oper0 = copyOp->getOperand(0);
    auto oper1 = copyOp->getOperand(1);
    if (op.getOperand(0) != oper0)
      return failure();
    if (op.getOperand(1) != oper1)
      return failure();

    // no use of %2
    auto lopers = linalgOp->getOperands();
    if (std::find(lopers.begin(), lopers.end(), oper1) != lopers.end())
      return failure();

    rewriter.eraseOp(op);
    return success();
  }
};

// Replace a pattern like this:
//  %alloc_1 = memref.alloc() : memref<?x?xi32, 2>
//  ...
//  memref.copy %alloc_1, %m : memref<?x?xi32, 2> to memref<?x?xi32, 2>
//  memref.dealloc %alloc_1 : memref<?x?xi32, 2>
//  %alloc_2 = memref.alloc() : memref<?x?xi32, 2>
//  memref.copy %m, %alloc_2 : memref<?x?xi32, 2> to memref<?x?xi32, 2>
// with this:
//  %alloc_1 = memref.alloc() : memref<?x?xi32, 2>
//  ...
//  memref.copy %alloc_1, %m : memref<?x?xi32, 2> to memref<?x?xi32, 2>
//  [ and replace uses of %alloc_2 with %alloc_1 ]
struct RemoveExtraAllocPattern : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp op,
                                PatternRewriter &rewriter) const override {

    auto existingAlloc =
        dyn_cast_if_present<memref::AllocOp>(op.getOperand(0).getDefiningOp());
    if (!existingAlloc)
      return failure();

    auto iter = op->getIterator();
    auto deallocOp = dyn_cast_if_present<memref::DeallocOp>(++iter);
    if (!deallocOp)
      return failure();

    auto allocOp = dyn_cast_if_present<memref::AllocOp>(++iter);
    if (!allocOp)
      return failure();
    if (allocOp.getType() != existingAlloc.getType())
      return failure();

    auto copyOp = dyn_cast_if_present<memref::CopyOp>(++iter);
    if (!copyOp)
      return failure();

    if (op.getOperand(0) != deallocOp.getOperand())
      return failure();

    if (op.getOperand(1) != copyOp.getOperand(0))
      return failure();

    if (allocOp.getResult() != copyOp.getOperand(1))
      return failure();

    rewriter.replaceAllUsesWith(allocOp.getResult(), {op.getOperand(0)});
    rewriter.eraseOp(copyOp);
    rewriter.eraseOp(allocOp);
    rewriter.eraseOp(deallocOp);

    return success();
  }
};

// Replace a pattern like this:
//  %0 = memref.alloc() : memref<4096xi32>
//  linalg.generic with outs(%0 : memref<4096xi32>), does not read %0
//  %1 = memref.cast %0 : memref<4096xi32> to memref<?xi32>
//  memref.copy %1, %2 : memref<?xi32> to memref<?xi32>
// with this:
//  %1 = memref.cast %2 : memref<?xi32> to memref<4096xi32>
//  linalg.generic with outs(%1 : memref<4096xi32>)
struct RemoveAllocLinalgOpCopyPattern
    : public OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern<memref::AllocOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::AllocOp op,
                                PatternRewriter &rewriter) const override {

    if (op->use_empty()) {
      rewriter.eraseOp(op);
      return success();
    }
    Operation *castOp = nullptr;
    Operation *linalgOp = nullptr;
    Operation *copyOp = nullptr;
    for (auto &u : op->getUses())
      if (auto c = dyn_cast_if_present<memref::CastOp>(u.getOwner()))
        castOp = c;
      else if (auto c = dyn_cast_if_present<memref::CopyOp>(u.getOwner())) {
        if (u.getOperandNumber() == 0)
          copyOp = c;
        else {
          if (auto l = dyn_cast_if_present<linalg::LinalgOp>(u.getOwner())) {
            linalgOp = l;
            if (l.isInitTensor(&u))
              return failure();
          }
        }
      }
    if (castOp && copyOp)
      return failure();

    if (!(castOp || copyOp) || !linalgOp)
      return failure();

    if (!copyOp) {
      if (!castOp->hasOneUse())
        return failure();
      copyOp = dyn_cast_if_present<memref::CopyOp>(*castOp->user_begin());
      if (!copyOp)
        return failure();
    }
    auto copyOperand = copyOp->getOperand(1);
    rewriter.setInsertionPointAfter(copyOperand.getDefiningOp());
    auto newOp = memref::CastOp::create(rewriter, op->getLoc(), op.getType(),
                                        copyOperand);
    rewriter.replaceOp(op, newOp->getResults());
    rewriter.eraseOp(copyOp);

    return success();
  }
};

// Replace a pattern like this:
//  %sv = memref.subview ...
//  %alloc = memref.alloc() : memref<...>
//  memref.copy %sv, %alloc
//  linalg.generic with outs(%alloc : memref<...>), does not read %alloc
// with this:
//  %sv = memref.subview ...
//  %alloc = memref.alloc() : memref<...>
//  linalg.generic with outs(%alloc : memref<...>), does not read %alloc
// that is, remove the no-op copy.
struct RemoveAllocCopyLinalgOpCopyPattern
    : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp op,
                                PatternRewriter &rewriter) const override {

    // the target of the copy is an alloc
    Operation *allocOp =
        dyn_cast_if_present<memref::AllocOp>(op.getTarget().getDefiningOp());
    if (!allocOp)
      return failure();

    // find the next linalg use in this block
    linalg::LinalgOp linalgOp = nullptr;
    for (auto &u : allocOp->getResult(0).getUses()) {
      if (auto l = dyn_cast_if_present<linalg::LinalgOp>(u.getOwner())) {
        // bail without trying to resolve the ordering
        // if there's a linalg use in a different block
        if (l->getBlock() != op->getBlock())
          return failure();
        if (l.payloadUsesValueFromOperand(&u))
          continue;
        // take the earliest use
        if (linalgOp && linalgOp->isBeforeInBlock(l))
          continue;
        linalgOp = l;
      }
    }
    if (!linalgOp)
      return failure();

    for (auto &u : allocOp->getResult(0).getUses()) {
      auto use = u.getOwner();
      if (use == op)
        continue;
      // if there's a use between the copy and the linalg op
      if (!isa<linalg::LinalgOp>(use)) {
        if (use->getBlock() != op->getBlock())
          continue;
        if (use->isBeforeInBlock(linalgOp))
          return failure();
      }
    }

    rewriter.eraseOp(op);
    return success();
  }
};

// Loop invarient code motion pass doesn't move kernel op partial result
// (linalg.copy) memcpy outside loop this patternMatch transform perform kernel
// op partial result accumulation modeling. This transformation model mllib
// kernel library.
//
// Replace a pattern like this:
// scf.for %arg6 = %c0 to %c64 step %c16 {
//  %6 = memref.subview %arg1[0, %4, %arg6, %5] [1, 32, 16, 16] [1, 1, 1, 1] :
//  memref<1x128x64x64xf32> to memref<1x32x16x16xf32, #map1> scf.for %ag7 = %c0
//  to %c64 step %c16 {
//    %7 = memref.subview %2[0, %arg7, %arg6, %5] [1, 16, 18, 18] [1, 1, 1, 1] :
//    memref<1x64x66x66xf32> to memref<1x16x18x18xf32, #map2> %8 =
//    memref.subview %0[%4, %arg7, 0, 0] [32, 16, 3, 3] [1, 1, 1, 1] :
//    memref<128x64x3x3xf32> to memref<32x16x3x3xf32, #map3> %9 = memref.alloc()
//    : memref<1x16x18x18xf32, 2> %10 = memref.alloc() : memref<32x16x3x3xf32,
//    2> %11 = memref.alloc() : memref<1x32x16x16xf32, 2> linalg.copy(%7, %9) :
//    memref<1x16x18x18xf32, #map2>, memref<1x16x18x18xf32, 2> linalg.copy(%8,
//    %10) : memref<32x16x3x3xf32, #map3>, memref<32x16x3x3xf32, 2>
//    linalg.copy(%6, %11) : memref<1x32x16x16xf32, #map1>,
//    memref<1x32x16x16xf32, 2> linalg.conv_2d_nchw_fchw {dilations = dense<1> :
//    vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%9, %10 :
//    memref<1x16x18x18xf32, 2>, memref<32x16x3x3xf32, 2>) outs(%11 :
//    memref<1x32x16x16xf32, 2>) linalg.copy(%11, %6) : memref<1x32x16x16xf32,
//    2>, memref<1x32x16x16xf32, #map1> memref.dealloc %9 :
//    memref<1x16x18x18xf32, 2> memref.dealloc %10 : memref<32x16x3x3xf32, 2>
//    memref.dealloc %11 : memref<1x32x16x16xf32, 2>
//  }
//}
// with this:
// scf.for %arg6 = %c0 to %c64 step %c16 {
//  %6 = memref.subview %arg1[0, %4, %arg6, %5] [1, 32, 16, 16] [1, 1, 1, 1] :
//  memref<1x128x64x64xf32> to memref<1x32x16x16xf32, #map1> %11 =
//  memref.alloc() : memref<1x32x16x16xf32, 2> linalg.copy(%6, %11) :
//  memref<1x32x16x16xf32, #map1>, memref<1x32x16x16xf32, 2> scf.for %ag7 = %c0
//  to %c64 step %c16 {
//    %7 = memref.subview %2[0, %arg7, %arg6, %5] [1, 16, 18, 18] [1, 1, 1, 1] :
//    memref<1x64x66x66xf32> to memref<1x16x18x18xf32, #map2> %8 =
//    memref.subview %0[%4, %arg7, 0, 0] [32, 16, 3, 3] [1, 1, 1, 1] :
//    memref<128x64x3x3xf32> to memref<32x16x3x3xf32, #map3> %9 = memref.alloc()
//    : memref<1x16x18x18xf32, 2> %10 = memref.alloc() : memref<32x16x3x3xf32,
//    2> linalg.copy(%7, %9) : memref<1x16x18x18xf32, #map2>,
//    memref<1x16x18x18xf32, 2> linalg.copy(%8, %10) : memref<32x16x3x3xf32,
//    #map3>, memref<32x16x3x3xf32, 2> linalg.conv_2d_nchw_fchw {dilations =
//    dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%9, %10
//    : memref<1x16x18x18xf32, 2>, memref<32x16x3x3xf32, 2>) outs(%11 :
//    memref<1x32x16x16xf32, 2>) memref.dealloc %9 : memref<1x16x18x18xf32, 2>
//    memref.dealloc %10 : memref<32x16x3x3xf32, 2>
//  }
//  linalg.copy(%11, %6) : memref<1x32x16x16xf32, 2>, memref<1x32x16x16xf32,
//  #map1> memref.dealloc %11 : memref<1x32x16x16xf32, 2>
//}

struct ConvertMemrefCopyToLinalgCopyPattern
    : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    Value source = copyOp.getSource();
    Value target = copyOp.getTarget();

    // Create linalg.copy operation
    rewriter.replaceOpWithNewOp<linalg::CopyOp>(copyOp, source, target);

    return success();
  }
};

// Eliminate intermediate memref in cascaded DMA operations
// Replace a pattern like this:
//  air.dma_memcpy_nd (%intermediate[] [] [], %source[] [] []) : (memref<...>,
//  memref<...>) air.dma_memcpy_nd (%dest[] [] [], %intermediate[] [] []) :
//  (memref<...>, memref<...>)
// where %intermediate is only used by these two operations and has default
// access patterns with this:
//  air.dma_memcpy_nd (%dest[] [] [], %source[] [] []) : (memref<...>,
//  memref<...>)
struct EliminateIntermediateMemrefPattern
    : public OpRewritePattern<air::DmaMemcpyNdOp> {
  using OpRewritePattern<air::DmaMemcpyNdOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(air::DmaMemcpyNdOp firstMemcpy,
                                PatternRewriter &rewriter) const override {

    // Get the destination of the first memcpy (potential intermediate buffer)
    Value intermediate = firstMemcpy.getDstMemref();

    // Check if the intermediate buffer has exactly two uses
    if (std::distance(intermediate.use_begin(), intermediate.use_end()) != 2)
      return failure();

    // Find the second memcpy that uses the intermediate buffer as source
    air::DmaMemcpyNdOp secondMemcpy = nullptr;
    for (auto user : intermediate.getUsers()) {
      auto memcpyOp = dyn_cast_if_present<air::DmaMemcpyNdOp>(user);
      if (!memcpyOp)
        continue;
      if (memcpyOp.getSrcMemref() != intermediate)
        continue;
      if (air::opOrAncestorIsDominantOver(memcpyOp, firstMemcpy))
        continue;
      secondMemcpy = memcpyOp;
      break;
    }

    if (!secondMemcpy)
      return failure();

    // Check that both operations have default access patterns using existing
    // utility
    auto isDefaultAccess = [](ArrayRef<OpFoldResult> offsets,
                              ArrayRef<OpFoldResult> sizes,
                              ArrayRef<OpFoldResult> strides) {
      return offsets.empty() && sizes.empty() && strides.empty();
    };
    if (!isDefaultAccess(firstMemcpy.getMixedDstOffsets(),
                         firstMemcpy.getMixedDstSizes(),
                         firstMemcpy.getMixedDstStrides()) ||
        !isDefaultAccess(secondMemcpy.getMixedSrcOffsets(),
                         secondMemcpy.getMixedSrcSizes(),
                         secondMemcpy.getMixedSrcStrides()))
      return failure();
    if (firstMemcpy.getDstMemref() != secondMemcpy.getSrcMemref())
      return failure();
    // The second copy's padding would come after the first copy's data in a
    // stream the new copy cannot express.
    if (secondMemcpy.getPadBefore() || secondMemcpy.getPadAfter())
      return failure();
    // The new copy takes the second copy's destination pattern where the first
    // copy is, so its values must be available there.
    DominanceInfo dom(firstMemcpy->getParentOfType<FunctionOpInterface>());
    for (OpFoldResult ofr : llvm::concat<const OpFoldResult>(
             secondMemcpy.getMixedDstOffsets(), secondMemcpy.getMixedDstSizes(),
             secondMemcpy.getMixedDstStrides()))
      if (auto v = dyn_cast<Value>(ofr);
          v && !dom.properlyDominates(v, firstMemcpy))
        return failure();

    // Create a new memcpy that directly copies from the source of the first
    // memcpy to the destination of the second memcpy. The intermediate buffer
    // is written and read whole, so the new copy keeps the first's source
    // pattern and the second's destination pattern.
    rewriter.setInsertionPoint(firstMemcpy);

    SmallVector<Type> resultTypes;
    if (!firstMemcpy.getAsyncDependencies().empty()) {
      resultTypes.push_back(air::AsyncTokenType::get(rewriter.getContext()));
    }

    auto newMemcpy = air::DmaMemcpyNdOp::create(
        rewriter, firstMemcpy.getLoc(), resultTypes,
        firstMemcpy.getAsyncDependencies(), secondMemcpy.getDstMemref(),
        secondMemcpy.getMixedDstOffsets(), secondMemcpy.getMixedDstSizes(),
        secondMemcpy.getMixedDstStrides(), firstMemcpy.getSrcMemref(),
        firstMemcpy.getMixedSrcOffsets(), firstMemcpy.getMixedSrcSizes(),
        firstMemcpy.getMixedSrcStrides(), firstMemcpy.getPadBeforeAttr(),
        firstMemcpy.getPadAfterAttr());

    // Replace the async token of the second memcpy with the new one if needed
    if (secondMemcpy.getAsyncToken() && newMemcpy.getAsyncToken()) {
      if (!secondMemcpy.getAsyncToken().use_empty()) {
        secondMemcpy.getAsyncToken().replaceAllUsesWith(
            newMemcpy.getAsyncToken());
      }
    }

    // Erase both original memcpy operations
    rewriter.eraseOp(secondMemcpy);
    rewriter.eraseOp(firstMemcpy);

    return success();
  }
};

struct HoistReduceBufferPattern : public OpRewritePattern<linalg::CopyOp> {
  using OpRewritePattern<linalg::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::CopyOp op,
                                PatternRewriter &rewriter) const override {

    Operation *DeallocOp = nullptr;
    Operation *kernelOp = nullptr;
    Operation *subviewOp = nullptr;
    Operation *memrefAllocaOp = nullptr;
    Operation *scfForOp = nullptr;
    Operation *otherCpy = nullptr;

    // Find linalg.copy input uses that has following pattern
    //  a. Uses in kernel op (conv2d, fused_ops etc)
    //  b. Uses in linalg.copy. 1_linalg.copy.input == 2_linalg.copy.output &&
    //  1_linalg.copy.output == 2_linalg.copy.input
    //     and 1_linalg.copy & 2_linalg.copy & kernel op are in same region
    //  c. Uses in Dealloc op && defining op is memref.alloc()
    //  d. 2_linalg.copy input defining op is memref.subview & memref.subview
    //  and kernel op are not in same region.
    //     loop invarient code motion move this subview op outside loop.
    //  e. kernel parent op is a scf.for op
    //  After matching those pattern, memref.alloc() & 2_linalg.copy move before
    //  inner scf.for loop and 1_linalg.copy & memref.dealloc() move after inner
    //  scf.for loop.
    for (Operation *userOp : op.getInputs()[0].getUsers()) {
      if (isa<linalg::CopyOp>(userOp))
        otherCpy = userOp;
      else if (isa<linalg::LinalgOp>(userOp))
        kernelOp = userOp;
      else if (isa<memref::DeallocOp>(userOp))
        DeallocOp = userOp;
      else
        ; // return failure();
    }

    // a. Uses in kernel op (conv2d, fused_ops etc)
    // b. Uses in linalg.copy
    // c. Uses in Dealloc op
    if (!kernelOp || !DeallocOp || !otherCpy)
      return failure();

    auto linalgCpy = dyn_cast_if_present<linalg::CopyOp>(otherCpy);

    // d. 2_linalg.copy input defining op is memref.subview
    if (isa<memref::SubViewOp>(linalgCpy.getInputs()[0].getDefiningOp()))
      subviewOp = linalgCpy.getInputs()[0].getDefiningOp();
    else
      return failure();

    // 1_linalg.copy.input == 2_linalg.copy.output && 1_linalg.copy.output ==
    // 2_linalg.copy.input
    if (op.getInputs()[0] != linalgCpy.getOutputs()[0] ||
        op.getOutputs()[0] != linalgCpy.getInputs()[0])
      return failure();

    // 1_linalg.copy & 2_linalg.copy & kernel op are in same region
    if (kernelOp->getParentRegion() != linalgCpy->getParentRegion() ||
        kernelOp->getParentRegion() != op->getParentRegion())
      return failure();

    // c. defining op is memref.alloc()
    if (isa<memref::AllocOp>(linalgCpy.getOutputs()[0].getDefiningOp()))
      memrefAllocaOp = linalgCpy.getOutputs()[0].getDefiningOp();
    else
      return failure();

    // e. kernel parent op is a scf.for op
    if (isa<scf::ForOp>(kernelOp->getParentOp()))
      scfForOp = kernelOp->getParentOp();
    else
      return failure();

    // memref.subview and kernel op are not in same region.
    // loop invarient code motion move this subview op outside loop.
    if (scfForOp->getParentRegion() != subviewOp->getParentRegion())
      return failure();

    // hoist alloc and copy in
    memrefAllocaOp->moveBefore(scfForOp);
    linalgCpy->moveBefore(scfForOp);

    // hoist copy out and dealloc
    DeallocOp->moveAfter(scfForOp);
    op->moveAfter(scfForOp);

    return success();
  }
};

struct LinalgTransformationFilter {
  using FilterFunction = std::function<LogicalResult(Operation *)>;

  explicit LinalgTransformationFilter(
      ArrayRef<StringAttr> matchDisjunction = {},
      std::optional<StringAttr> replacement = std::nullopt);

  LinalgTransformationFilter(LinalgTransformationFilter &&) = default;
  LinalgTransformationFilter(const LinalgTransformationFilter &) = default;
  LogicalResult checkAndNotify(PatternRewriter &rewriter, Operation *op) const;
  void replaceLinalgTransformationFilter(PatternRewriter &rewriter,
                                         Operation *op) const;

  LinalgTransformationFilter &addFilter(const FilterFunction &f) {
    if (f)
      filters.push_back(f);
    return *this;
  }

  template <typename... OpTypes>
  LinalgTransformationFilter &addOpFilter() {
    return addFilter(
        [](Operation *op) { return success(isa<OpTypes...>(op)); });
  }

  LinalgTransformationFilter &addOpNameFilter(StringRef opName) {
    return addFilter([opName](Operation *op) {
      return success(op->getName().getStringRef() == opName);
    });
  }

  LinalgTransformationFilter &setMatchByDefault() {
    matchByDefault = true;
    return *this;
  }

private:
  SmallVector<FilterFunction> filters;
  SmallVector<StringAttr> matchDisjunction;
  std::optional<StringAttr> replacement;
  /// When set to true, if the attribute is not set, it will be treated as
  /// a match. Default is false.
  bool matchByDefault;
};

LinalgTransformationFilter::LinalgTransformationFilter(
    ArrayRef<StringAttr> matchDisjunction,
    std::optional<StringAttr> replacement)
    : matchDisjunction(matchDisjunction.begin(), matchDisjunction.end()),
      replacement(replacement), matchByDefault(false) {}

LogicalResult
LinalgTransformationFilter::checkAndNotify(PatternRewriter &rewriter,
                                           Operation *op) const {
  if (llvm::any_of(filters,
                   [&](const FilterFunction &f) { return failed(f(op)); }))
    return failure();

  auto attr = op->template getAttrOfType<StringAttr>(
      air::LinalgTransforms::kLinalgTransformMarker);

  if (!attr) {
    // 1. Has no filter case and matchDisjunction is empty.
    if (matchDisjunction.empty() || matchByDefault)
      return success();

    // 2. Has no filter but was expecting a filter.
    return rewriter.notifyMatchFailure(op, [&](Diagnostic &diag) {
      diag << " does not have any filter from list: ";
      interleaveComma(matchDisjunction, diag);
    });
  }

  // 4. Match explicit filter.
  for (auto filter : matchDisjunction)
    if (attr.getValue() == filter)
      return success();

  // 5. Fail to match.
  return rewriter.notifyMatchFailure(op, [&](Diagnostic &diag) {
    diag << " does not have any filter from list: ";
    interleaveComma(matchDisjunction, diag);
  });
}

void LinalgTransformationFilter::replaceLinalgTransformationFilter(
    PatternRewriter &rewriter, Operation *op) const {
  if (replacement)
    op->setAttr(air::LinalgTransforms::kLinalgTransformMarker, *replacement);
  else
    op->removeAttr(
        rewriter.getStringAttr(air::LinalgTransforms::kLinalgTransformMarker));
}

RemoveSubViewOpsPattern::RemoveSubViewOpsPattern(MLIRContext *ctx,
                                                 unsigned int fast_memory_space)
    : OpRewritePattern(ctx), fast_space(fast_memory_space) {}

RemoveViewOpsPattern::RemoveViewOpsPattern(MLIRContext *ctx,
                                           unsigned int fast_memory_space)
    : OpRewritePattern(ctx), fast_space(fast_memory_space) {}

// Custom LinalgOp tiling pattern
struct TileLinalgOpPattern : public RewritePattern {
  TileLinalgOpPattern(
      StringLiteral operation_name, MLIRContext *context,
      linalg::LinalgTilingOptions options,
      LinalgTransformationFilter filter = LinalgTransformationFilter(),
      PatternBenefit benefit = 1)
      : RewritePattern(operation_name, benefit, context), filter(filter),
        options(options) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {

    linalg::LinalgOp linalgOp = dyn_cast_if_present<linalg::LinalgOp>(op);
    if (!linalgOp)
      return failure();
    if (failed(filter.checkAndNotify(rewriter, linalgOp)))
      return failure();

    std::optional<linalg::TiledLinalgOp> tiledLinalgOp =
        tileLinalgOp(rewriter, linalgOp, options);
    if (!tiledLinalgOp)
      return failure();

    filter.replaceLinalgTransformationFilter(rewriter, tiledLinalgOp->op);

    if (tiledLinalgOp->tensorResults.empty())
      rewriter.eraseOp(op);
    else
      rewriter.replaceOp(op, tiledLinalgOp->tensorResults);

    return success();
  }

private:
  /// LinalgTransformMarker handles special attribute manipulations.
  LinalgTransformationFilter filter;
  /// Options to control tiling;
  linalg::LinalgTilingOptions options;
};

// Temporary custom LinalgOp promotion pattern,
// copied from mlir before 5a001136
//
struct PromoteLinalgOpPattern : public RewritePattern {
  PromoteLinalgOpPattern(
      MLIRContext *context, linalg::LinalgPromotionOptions options,
      LinalgTransformationFilter filter = LinalgTransformationFilter(),
      PatternBenefit benefit = 1)
      : RewritePattern(MatchAnyOpTypeTag(), benefit, context), filter(filter),
        options(std::move(options)) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {

    if (failed(filter.checkAndNotify(rewriter, op)))
      return failure();
    if (failed(promoteSubviewsPrecondition(op, options)))
      return failure();

    // TODO: We cannot use root update here. This pattern is creating other ops,
    // so if the promotion fails, those need to be cleaned up, which doesnt seem
    // to be happening here. So to fail properly, we should be cloning the op
    // and deleting the previous op. This needs more investigation.
    rewriter.startOpModification(op);
    std::optional<linalg::LinalgOp> promotedOp =
        promoteSubViews(rewriter, cast<linalg::LinalgOp>(op), options);
    if (!promotedOp) {
      rewriter.cancelOpModification(op);
      return op->emitError("subview promotion failed");
    }
    rewriter.finalizeOpModification(op);
    filter.replaceLinalgTransformationFilter(rewriter, op);
    return success();
  }

private:
  /// LinalgTransformMarker handles special attribute manipulations.
  LinalgTransformationFilter filter;
  /// Options to control promotion
  linalg::LinalgPromotionOptions options;
};

class AIRLinalgCodegen
    : public air::impl::AIRLinalgCodegenBase<AIRLinalgCodegen> {

public:
  AIRLinalgCodegen() = default;
  AIRLinalgCodegen(const AIRLinalgCodegen &pass) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, memref::MemRefDialect,
                    linalg::LinalgDialect, scf::SCFDialect, air::airDialect,
                    func::FuncDialect>();
  }

  void runTestPatterns(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();
    RewritePatternSet patterns(ctx);
    patterns.insert<RemoveSubViewOpsPattern, FoldSubViewOpsPattern,
                    RemoveViewOpsPattern, HoistReduceBufferPattern,
                    RemoveAllocLinalgOpCopyPattern, RemoveExtraAllocPattern,
                    RemoveAllocCopyLinalgOpCopyPattern, RemoveDeadCopyPattern,
                    RemoveFillCopyLinalgPattern,
                    EliminateIntermediateMemrefPattern>(ctx);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  static SmallVector<int64_t> getTripCounts(linalg::LinalgOp op) {

    SmallVector<int64_t, 4> tripCounts;
    OpBuilder b(op);
    auto loc = op.getLoc();

    auto allShapeSizes = op.createFlatListOfOperandDims(b, loc);
    AffineMap shapeSizesToLoopsMap = op.getShapesToLoopsMap();
    if (!shapeSizesToLoopsMap)
      return {};

    SmallVector<OpFoldResult> shapeSizes =
        affine::makeComposedFoldedMultiResultAffineApply(
            b, loc, shapeSizesToLoopsMap, allShapeSizes);
    for (auto size : shapeSizes) {
      if (auto v = llvm::dyn_cast_if_present<Value>(size)) {
        auto c = dyn_cast_if_present<arith::ConstantIndexOp>(v.getDefiningOp());
        if (!c) {
          LLVM_DEBUG(llvm::dbgs() << "Found non-constant dim!\n");
          return {};
        }
        tripCounts.push_back(c.value());
      } else {
        auto a = llvm::dyn_cast_if_present<Attribute>(size);
        auto c = llvm::dyn_cast_if_present<IntegerAttr>(a);
        if (!c) {
          LLVM_DEBUG(llvm::dbgs() << "unhandled addr!\n");
          return {};
        }
        tripCounts.push_back(c.getInt());
      }
    }
    return std::move(tripCounts);
  }

  static void
  adjustToDivisorsOfTripCounts(linalg::LinalgOp op,
                               SmallVectorImpl<int64_t> *tileSizes,
                               SmallVectorImpl<int64_t> &tripCounts) {

    if (op.getNumLoops() != tileSizes->size()) {
      op->emitOpError("invalid tile size count");
      return;
    }
    for (unsigned i = 0, e = op.getNumLoops(); i < e; i++) {
      auto &tFactorAdjusted = (*tileSizes)[i];
      tFactorAdjusted = std::max((int64_t)1, tripCounts[i] / tFactorAdjusted);
      // Adjust the tile size to largest factor of the trip count less than
      // tSize.
      auto constTripCount = tripCounts[i];
      LLVM_DEBUG(llvm::dbgs() << "adj: " << tFactorAdjusted
                              << " iters: " << constTripCount << "\n");
      if (constTripCount > 1 && tFactorAdjusted > constTripCount / 2)
        tFactorAdjusted = constTripCount / 2;
      while (constTripCount % tFactorAdjusted != 0)
        tFactorAdjusted--;
      LLVM_DEBUG(llvm::dbgs() << "final adj: " << tFactorAdjusted << "\n");
    }
  }

  // use the algorithm from affine loop tiling pass
  static void getTileSizes(linalg::LinalgOp op, size_t cacheSizeBytes,
                           SmallVectorImpl<int64_t> &tripCounts,
                           SmallVectorImpl<int64_t> *tileSizes) {
    if (!cacheSizeBytes)
      return;

    auto nLoops = op.getNumLoops();
    tileSizes->resize(nLoops);

    uint64_t fp = air::CostModel().getOpCounts(op)["footprint"];
    LLVM_DEBUG(llvm::dbgs() << "Footprint: " << fp << "\n");
    LLVM_DEBUG(llvm::dbgs() << "Cache size: " << cacheSizeBytes << "\n");
    uint64_t excessFactor = llvm::divideCeil(fp, cacheSizeBytes);
    if (excessFactor <= 1) {
      *tileSizes = tripCounts;
      return;
    }
    // For an n-d tileable band, compute the n^th root of the excess.
    int64_t tSize =
        static_cast<int64_t>(floorl(std::pow(excessFactor, 1.0 / nLoops)));

    // We'll keep a running product to determine the last tile size better.
    unsigned cumulProductOfTileSizes = 1;
    for (unsigned i = 0, e = nLoops; i < e; i++) {
      if (i < e - 1)
        (*tileSizes)[i] = std::min(tSize, tripCounts[i]);
      else
        // Set last tile size to cover the balance.
        (*tileSizes)[i] = std::max(
            1U, static_cast<unsigned>(excessFactor / cumulProductOfTileSizes));
      cumulProductOfTileSizes *= (*tileSizes)[i];
    }

    adjustToDivisorsOfTripCounts(op, tileSizes, tripCounts);
  }

  static LogicalResult copyCallBack(OpBuilder &b, Value src, Value dst) {
    memref::CopyOp::create(b, b.getUnknownLoc(), src, dst);
    return success();
  }

  void runGenericPatterns(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();

    SmallVector<linalg::GenericOp, 4> genericOps;
    funcOp.walk([&](linalg::GenericOp op) { genericOps.push_back(op); });

    // GenericOp
    for (auto genericOp : genericOps) {

      auto attr = genericOp->getAttrOfType<StringAttr>(
          air::LinalgTransforms::kLinalgTransformMarker);
      if (!attr) {
        if (clInputFilter != "")
          continue;
        genericOp->setAttr(air::LinalgTransforms::kLinalgTransformMarker,
                           StringAttr::get(ctx, ""));
        attr = genericOp->getAttrOfType<StringAttr>(
            air::LinalgTransforms::kLinalgTransformMarker);
      } else if (clInputFilter != attr.str())
        continue;
      StringAttr next_match = attr;

      size_t nLoops = genericOp.getNumLoops();
      SmallVector<int64_t, 2> herd_size{2, 2};
      SmallVector<int64_t, 4> l1_tile_size(nLoops, 1);
      SmallVector<unsigned, 4> l1_tile_interchange(nLoops, 0);
      SmallVector<int64_t> l1_promote_operands;
      SmallVector<int64_t, 4> l2_tile_size(nLoops, 1);
      SmallVector<unsigned, 4> l2_tile_interchange(nLoops, 0);
      SmallVector<int64_t> l2_promote_operands;

      for (int i = 0, e = clL1OperandsToPromote.size(); i < e; i++)
        l1_promote_operands.push_back(clL1OperandsToPromote[i]);

      for (int i = 0, e = clL2OperandsToPromote.size(); i < e; i++)
        l2_promote_operands.push_back(clL2OperandsToPromote[i]);

      auto tripCounts = getTripCounts(genericOp);

      bool tileForL2 = true;
      if (clL2TileSize.size())
        for (int i = 0, e = std::min(nLoops, clL2TileSize.size()); i < e; i++)
          l2_tile_size[i] = clL2TileSize[i];
      else if (clL2MaxSize > 0)
        getTileSizes(genericOp, clL2MaxSize, tripCounts, &l2_tile_size);
      else
        tileForL2 = false;

      std::iota(l2_tile_interchange.begin(), l2_tile_interchange.end(), 0);
      for (int i = 0, e = std::min(nLoops, clL2TileInterchange.size()); i < e;
           i++)
        l2_tile_interchange[i] = clL2TileInterchange[i];

      for (int i = 0, e = std::min(2, (int)clHerdSize.size()); i < e; i++)
        herd_size[i] = clHerdSize[i];

      // outline the operation for convenience
      air::AIROutliner olnr;
      func::CallOp call =
          olnr.outline(std::vector<Operation *>{genericOp}, "call_generic_op");
      func::FuncOp called =
          funcOp->getParentOfType<ModuleOp>().lookupSymbol<func::FuncOp>(
              call.getCallee());

      // L2 tiling
      if (tileForL2) {
        RewritePatternSet stageL2Patterns(ctx);
        stageL2Patterns.insert<TileLinalgOpPattern>(
            linalg::GenericOp::getOperationName(), ctx,
            linalg::LinalgTilingOptions()
                .setTileSizes(l2_tile_size)
                .setInterchange(l2_tile_interchange)
                .setLoopType(linalg::LinalgTilingLoopType::ParallelLoops),
            LinalgTransformationFilter(
                next_match,
                StringAttr::get(ctx, clL2Promote ? "L2" : "L2_promoted")));

        linalg::LinalgPromotionOptions l2PromoteOptions;
        if (l2_promote_operands.size())
          l2PromoteOptions.setOperandsToPromote(l2_promote_operands);
        l2PromoteOptions.setCopyInOutFns(copyCallBack, copyCallBack);
        stageL2Patterns.insert<PromoteLinalgOpPattern>(
            ctx, l2PromoteOptions,
            LinalgTransformationFilter(StringAttr::get(ctx, "L2"),
                                       StringAttr::get(ctx, "L2_promoted")));
        stageL2Patterns.insert<RemoveSubViewOpsPattern>(ctx, 1);
        stageL2Patterns.insert<FoldSubViewOpsPattern>(ctx);
        stageL2Patterns.insert<MemrefsPattern>(ctx);
        scf::populateSCFForLoopCanonicalizationPatterns(stageL2Patterns);
        (void)applyPatternsGreedily(called, std::move(stageL2Patterns));

        LLVM_DEBUG(llvm::dbgs() << "After L2 Tiling\n");
        LLVM_DEBUG(called.print(llvm::dbgs()));
        for (int i = 0, e = tripCounts.size(); i < e; i++)
          tripCounts[i] = l2_tile_size[i];
        next_match = StringAttr::get(ctx, "L2_promoted");
      }

      // compute L1 tile size

      called.walk([&](linalg::GenericOp l1_op) {
        if (clL1TileSize.size())
          for (int i = 0, e = std::min(nLoops, clL1TileSize.size()); i < e; i++)
            l1_tile_size[i] = clL1TileSize[i];
        else if (clL1MaxSize > 0) {
          getTileSizes(l1_op, clL1MaxSize, tripCounts, &l1_tile_size);
        }
      });

      std::iota(l1_tile_interchange.begin(), l1_tile_interchange.end(), 0);
      for (int i = 0, e = std::min(nLoops, clL1TileInterchange.size()); i < e;
           i++)
        l1_tile_interchange[i] = clL1TileInterchange[i];

      // tile to the herd size

      SmallVector<int64_t, 4> herd_tile_size(tripCounts.size(), -1);
      for (int i = 0, e = std::min(2, (int)l1_tile_size.size()); i < e; i++) {
        if (herd_size[i] > tripCounts[i])
          herd_tile_size[i] = tripCounts[i];
        else if (herd_size[i] < tripCounts[i] / l1_tile_size[i])
          herd_tile_size[i] = tripCounts[i] / herd_size[i];
        else {
          herd_tile_size[i] = l1_tile_size[i];
          l1_tile_size[i] = 0;
        }
        LLVM_DEBUG(llvm::dbgs() << "herd tile size [" << i
                                << "] = " << herd_tile_size[i] << "\n");
        LLVM_DEBUG(llvm::dbgs() << "L1 tile size [" << i
                                << "] = " << l1_tile_size[i] << "\n");
      }

      for (auto &s : herd_tile_size)
        if (s == -1)
          s = 0;

      RewritePatternSet patterns(ctx);
      patterns.insert<TileLinalgOpPattern>(
          linalg::GenericOp::getOperationName(), ctx,
          linalg::LinalgTilingOptions()
              .setTileSizes(herd_tile_size)
              .setLoopType(linalg::LinalgTilingLoopType::ParallelLoops),
          LinalgTransformationFilter(next_match,
                                     StringAttr::get(ctx, "herd_tiling")));
      (void)applyPatternsGreedily(called, std::move(patterns));
      next_match = StringAttr::get(ctx, "herd_tiling");

      LLVM_DEBUG(llvm::dbgs() << "After Herd Tiling\n");
      LLVM_DEBUG(called.print(llvm::dbgs()));

      bool needL1Tiling = !std::all_of(l1_tile_size.begin(), l1_tile_size.end(),
                                       [](int i) { return i == 0; });
      RewritePatternSet stageL1Patterns(ctx);
      if (needL1Tiling) {
        stageL1Patterns.insert<TileLinalgOpPattern>(
            linalg::GenericOp::getOperationName(), ctx,
            linalg::LinalgTilingOptions()
                .setTileSizes(l1_tile_size)
                .setInterchange(l1_tile_interchange)
                .setLoopType(linalg::LinalgTilingLoopType::Loops),
            LinalgTransformationFilter(
                next_match,
                StringAttr::get(ctx, clL1Promote ? "L1" : "L1_promoted")));
      }

      linalg::LinalgPromotionOptions l1PromoteOptions;
      if (l1_promote_operands.size())
        l1PromoteOptions.setOperandsToPromote(l1_promote_operands);
      l1PromoteOptions.setCopyInOutFns(copyCallBack, copyCallBack);
      stageL1Patterns.insert<PromoteLinalgOpPattern>(
          ctx, l1PromoteOptions,
          LinalgTransformationFilter(needL1Tiling ? StringAttr::get(ctx, "L1")
                                                  : next_match,
                                     StringAttr::get(ctx, "L1_promoted")));
      stageL1Patterns.insert<RemoveSubViewOpsPattern>(ctx, 2);
      stageL1Patterns.insert<FoldSubViewOpsPattern>(ctx);
      scf::populateSCFForLoopCanonicalizationPatterns(stageL1Patterns);
      (void)applyPatternsGreedily(called, std::move(stageL1Patterns));

      RewritePatternSet stage3Patterns(&getContext());
      stage3Patterns.insert<MemrefsPattern>(ctx);
      stage3Patterns.insert<RemoveAllocCopyLinalgOpCopyPattern>(ctx);
      (void)applyPatternsGreedily(called, std::move(stage3Patterns));

      LLVM_DEBUG(llvm::dbgs() << "After L1 Tiling\n");
      LLVM_DEBUG(called.print(llvm::dbgs()));

      called.walk([](linalg::LinalgOp op) {
        op->removeAttr(air::LinalgTransforms::kLinalgTransformMarker);
      });

      InlinerInterface interface(&getContext());
      InlinerConfig config;
      (void)inlineCall(interface, config.getCloneCallback(), call, called,
                       &called.getRegion(), true);
      call.erase();
      called.erase();
    }
  }

  void runMatmulPatterns(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();

    SmallVector<linalg::MatmulOp, 4> matmulOps;
    funcOp.walk([&](linalg::MatmulOp op) { matmulOps.push_back(op); });

    // MatmulOp
    for (auto matmulOp : matmulOps) {

      auto attr = matmulOp->getAttrOfType<StringAttr>(
          air::LinalgTransforms::kLinalgTransformMarker);
      if (!attr) {
        if (clInputFilter != "")
          continue;
        matmulOp->setAttr(air::LinalgTransforms::kLinalgTransformMarker,
                          StringAttr::get(ctx, ""));
        attr = matmulOp->getAttrOfType<StringAttr>(
            air::LinalgTransforms::kLinalgTransformMarker);
      } else if (clInputFilter != attr.str())
        continue;

      StringAttr next_match = attr;

      air::AIROutliner olnr;
      func::CallOp call =
          olnr.outline(std::vector<Operation *>{matmulOp}, "call_mmult");
      func::FuncOp called =
          funcOp->getParentOfType<ModuleOp>().lookupSymbol<func::FuncOp>(
              call.getCallee());

      SmallVector<int64_t, 3> herd_size{2, 2, 2};
      SmallVector<int64_t, 3> l1_tile_size{32, 32, 32};
      SmallVector<unsigned, 3> l1_tile_interchange{0, 1, 2};
      SmallVector<int64_t, 3> l1_promote_operands;
      SmallVector<int64_t, 3> l2_tile_size{64, 64, 64};
      SmallVector<unsigned, 3> l2_tile_interchange{0, 1, 2};
      SmallVector<int64_t, 3> l2_promote_operands;

      for (int i = 0, e = clL1TileSize.size(); i < e; i++)
        l1_tile_size[i] = clL1TileSize[i];

      for (int i = 0, e = clL1TileInterchange.size(); i < e; i++)
        l1_tile_interchange[i] = clL1TileInterchange[i];

      for (int i = 0, e = clL2TileInterchange.size(); i < e; i++)
        l2_tile_interchange[i] = clL2TileInterchange[i];

      for (int i = 0, e = clL1OperandsToPromote.size(); i < e; i++)
        l1_promote_operands.push_back(clL1OperandsToPromote[i]);

      for (int i = 0, e = clL2OperandsToPromote.size(); i < e; i++)
        l2_promote_operands.push_back(clL2OperandsToPromote[i]);

      bool tileForL2 = false;
      if (clL2TileSize.size()) {
        for (int i = 0, e = clL2TileSize.size(); i < e; i++)
          l2_tile_size[i] = clL2TileSize[i];
        tileForL2 = true;
      }

      if (tileForL2) {
        RewritePatternSet stageL2Patterns(ctx);
        stageL2Patterns.insert<TileLinalgOpPattern>(
            linalg::MatmulOp::getOperationName(), ctx,
            linalg::LinalgTilingOptions()
                .setTileSizes(l2_tile_size)
                .setInterchange(l2_tile_interchange)
                .setLoopType(linalg::LinalgTilingLoopType::ParallelLoops),
            LinalgTransformationFilter(
                next_match,
                StringAttr::get(ctx, clL2Promote ? "L2" : "L2_promoted")));

        linalg::LinalgPromotionOptions l2PromoteOptions;
        if (l2_promote_operands.size())
          l2PromoteOptions.setOperandsToPromote(l2_promote_operands);
        l2PromoteOptions.setCopyInOutFns(copyCallBack, copyCallBack);
        stageL2Patterns.insert<PromoteLinalgOpPattern>(
            ctx, l2PromoteOptions,
            LinalgTransformationFilter(StringAttr::get(ctx, "L2"),
                                       StringAttr::get(ctx, "L2_promoted")));
        stageL2Patterns.insert<RemoveSubViewOpsPattern>(ctx, 1);
        stageL2Patterns.insert<FoldSubViewOpsPattern>(ctx);
        stageL2Patterns.insert<MemrefsPattern>(ctx);
        scf::populateSCFForLoopCanonicalizationPatterns(stageL2Patterns);
        (void)applyPatternsGreedily(called, std::move(stageL2Patterns));
        next_match = StringAttr::get(ctx, "L2_promoted");
      }

      RewritePatternSet stageL1Patterns(ctx);

      stageL1Patterns.insert<TileLinalgOpPattern>(
          linalg::MatmulOp::getOperationName(), ctx,
          linalg::LinalgTilingOptions()
              .setTileSizes(l1_tile_size)
              .setInterchange(l1_tile_interchange)
              .setLoopType(linalg::LinalgTilingLoopType::ParallelLoops),
          LinalgTransformationFilter(
              next_match,
              StringAttr::get(ctx, clL1Promote ? "L1" : "L1_promoted")));

      linalg::LinalgPromotionOptions l1PromoteOptions;
      if (l1_promote_operands.size())
        l1PromoteOptions.setOperandsToPromote(l1_promote_operands);
      l1PromoteOptions.setCopyInOutFns(copyCallBack, copyCallBack);
      stageL1Patterns.insert<PromoteLinalgOpPattern>(
          ctx, l1PromoteOptions,
          LinalgTransformationFilter(StringAttr::get(ctx, "L1"),
                                     StringAttr::get(ctx, "L1_promoted")));

      RewritePatternSet stage3Patterns(&getContext());
      stage3Patterns.insert<RemoveSubViewOpsPattern>(ctx, 2);
      stage3Patterns.insert<FoldSubViewOpsPattern>(ctx);
      stage3Patterns.insert<MemrefsPattern>(ctx);
      scf::populateSCFForLoopCanonicalizationPatterns(stage3Patterns);

      (void)applyPatternsGreedily(called, std::move(stageL1Patterns));
      (void)applyPatternsGreedily(called, std::move(stage3Patterns));
      called.walk([](linalg::LinalgOp op) {
        op->removeAttr(air::LinalgTransforms::kLinalgTransformMarker);
      });

      InlinerInterface interface(&getContext());
      InlinerConfig config;
      (void)inlineCall(interface, config.getCloneCallback(), call, called,
                       &called.getRegion(), true);
      call.erase();
      called.erase();
    }
  }

  void runConv2dPatterns(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();

    SmallVector<linalg::Conv2DNchwFchwOp, 4> conv2dOps;
    funcOp.walk([&](linalg::Conv2DNchwFchwOp op) { conv2dOps.push_back(op); });

    // Conv2dOp
    for (auto conv2dOp : conv2dOps) {
      air::AIROutliner olnr;
      func::CallOp call =
          olnr.outline(std::vector<Operation *>{conv2dOp}, "call_conv_2d_nchw");
      func::FuncOp called =
          funcOp->getParentOfType<ModuleOp>().lookupSymbol<func::FuncOp>(
              call.getCallee());

      SmallVector<int64_t, 7> l1_tile_size{1, 32, 32, 32, 32, 3, 3};
      SmallVector<unsigned, 7> l1_tile_interchange{0, 1, 2, 3, 4, 5, 6};

      for (int i = 0, e = clL1TileSize.size(); i < e; i++)
        l1_tile_size[i] = clL1TileSize[i];

      for (int i = 0, e = clL1TileInterchange.size(); i < e; i++)
        l1_tile_interchange[i] = clL1TileInterchange[i];

      RewritePatternSet stage1Patterns(&getContext());

      stage1Patterns.insert<TileLinalgOpPattern>(
          linalg::Conv2DNchwFchwOp::getOperationName(), ctx,
          linalg::LinalgTilingOptions()
              .setTileSizes(l1_tile_size)
              .setInterchange(l1_tile_interchange)
              .setLoopType(linalg::LinalgTilingLoopType::Loops),
          LinalgTransformationFilter(ArrayRef<StringAttr>{},
                                     StringAttr::get(ctx, "promote_HERD")));

      stage1Patterns.insert<PromoteLinalgOpPattern>(
          ctx,
          linalg::LinalgPromotionOptions().setOperandsToPromote(
              std::vector<int64_t>{0, 1, 2}),
          LinalgTransformationFilter(StringAttr::get(ctx, "promote_HERD"),
                                     StringAttr::get(ctx, "HERD")));

      RewritePatternSet stage2Patterns(ctx);
      linalg::populateLinalgTilingCanonicalizationPatterns(stage2Patterns);
      scf::populateSCFForLoopCanonicalizationPatterns(stage2Patterns);

      RewritePatternSet stage3Patterns(&getContext());
      stage3Patterns.insert<RemoveSubViewOpsPattern>(ctx, 2);
      stage3Patterns.insert<FoldSubViewOpsPattern>(ctx);
      stage3Patterns.insert<MemrefsPattern>(ctx);
      stage3Patterns.insert<RemoveViewOpsPattern>(ctx, 2);

      (void)applyPatternsGreedily(called, std::move(stage1Patterns));
      (void)applyPatternsGreedily(called, std::move(stage2Patterns));
      (void)applyPatternsGreedily(called, std::move(stage3Patterns));

      /// scf.parallel transform from herd dimension
      /// Step-1: Capture the perfectly nested scf.for loops
      /// Step-2: Create scf.parallel loop based on herd dimension
      /// Step-3: Replace the scf.for loops IV with scf.parallel loops IV

      /// Capture the perfectly nested loops
      SmallVector<scf::ForOp, 6> loops;
      called.walk([&](Operation *op) {
        if (auto scfForOp = dyn_cast_if_present<scf::ForOp>(op))
          if (!op->getParentOfType<scf::ForOp>())
            getPerfectlyNestedLoops(loops, scfForOp);
      });

      if (clHerdSize.size() == 0) {
        funcOp->emitOpError("AIE tile dimension can't be zero");
        return;
      }
      if (clHerdSize.size() > loops.size()) {
        funcOp->emitOpError(
            "AIE tile dimension must be equal or less than Tiled loops number");
        return;
      }

      scf::ForOp outermost = loops[0];
      OpBuilder builder(outermost);
      Location loc = outermost.getLoc();

      // Create parallel loops for spatial iteration.
      SmallVector<Value, 2> lowerBounds, upperBounds, steps;
      for (unsigned i = 0, e = clHerdSize.size(); i < e; ++i) {
        lowerBounds.push_back(loops[i].getLowerBound());
        upperBounds.push_back(loops[i].getUpperBound());
        steps.push_back(loops[i].getStep());
      }

      auto parallelLoop = scf::ParallelOp::create(builder, loc, lowerBounds,
                                                  upperBounds, steps);

      builder.setInsertionPointToStart(parallelLoop.getBody());

      // Replace the scf.for IV with scf.parallel IV
      auto pLoopIV = parallelLoop.getInductionVars();
      for (unsigned i = 0, e = pLoopIV.size(); i < e; ++i)
        replaceAllUsesInRegionWith(loops[i].getInductionVar(), pLoopIV[i],
                                   loops[loops.size() - 1].getRegion());

      // Move the remaining inner scf.for loops and delete extra
      // terminator and perfectly nested loops.
      loops[clHerdSize.size() - 1].getBody()->back().erase();
      parallelLoop.getBody()->getOperations().splice(
          Block::iterator(parallelLoop.getBody()->back()),
          loops[clHerdSize.size() - 1].getBody()->getOperations());

      outermost.erase();

      // Drop the marker.
      called.walk([](linalg::LinalgOp op) {
        op->removeAttr(air::LinalgTransforms::kLinalgTransformMarker);
      });

      InlinerInterface interface(&getContext());
      InlinerConfig config;
      (void)inlineCall(interface, config.getCloneCallback(), call, called,
                       &called.getRegion(), true);
      call.erase();
      called.erase();
    }
  }

  void runOnFunction(func::FuncOp f) {

    // RewritePatternSet prePatterns(&getContext());
    // prePatterns.insert<RemoveAllocLinalgOpCopyPattern>(&getContext());
    //(void)applyPatternsGreedily(f, std::move(prePatterns));
    if (!clLinalgCodegenTestPatterns) {
      runMatmulPatterns(f);
      runConv2dPatterns(f);
      runGenericPatterns(f);
    } else {
      runTestPatterns(f);
    }
  }

  void runOnOperation() override {
    auto module = getOperation();
    SmallVector<func::FuncOp, 4> funcOps;
    module.walk([&](func::FuncOp op) { funcOps.push_back(op); });
    for (auto f : funcOps)
      runOnFunction(f);
  }

private:
};

} // namespace air
} // namespace xilinx

//===----------------------------------------------------------------------===//
// LinalgTileOp
//===----------------------------------------------------------------------===//

void transform::LinalgTileOp::build(OpBuilder &builder, OperationState &result,
                                    Value target,
                                    ArrayRef<int64_t> staticTileSizes) {
  return build(builder, result,
               /*target=*/target,
               /*mixedTileSizes=*/
               getAsOpFoldResult(builder.getI64ArrayAttr(staticTileSizes)));
}

void transform::LinalgTileOp::build(OpBuilder &builder, OperationState &result,
                                    Value target,
                                    ArrayRef<OpFoldResult> mixedTileSizes) {
  SmallVector<int64_t> staticTileSizes;
  SmallVector<Value> dynamicTileSizes;
  dispatchIndexOpFoldResults(mixedTileSizes, dynamicTileSizes, staticTileSizes);
  // Call the default builder which sets up the proper operands segment sizes
  // attributes for multiple variadic operands. In the absence of this, horrible
  // bugs ensue.
  MLIRContext *ctx = builder.getContext();
  auto operationType = transform::AnyOpType::get(ctx);
  auto staticTileSizesAttr = builder.getDenseI64ArrayAttr(staticTileSizes);
  build(builder, result,
        /*resultTypes=*/TypeRange{operationType, operationType},
        /*target=*/target,
        /*dynamic_sizes=*/dynamicTileSizes,
        /*static_sizes=*/staticTileSizesAttr);
}

// Return true if all dimensions are integer divisible by the respective tiles.
static bool validateTilableByInteger(linalg::LinalgOp linalgOp,
                                     SmallVector<OpFoldResult> &tiles) {
  if (tiles.empty())
    return false;

  auto tileOp = cast<TilingInterface>(linalgOp.getOperation());
  OpBuilder builder(tileOp);
  OpBuilder::InsertionGuard guard(builder);
  SmallVector<Range> iterationDomain = tileOp.getIterationDomain(builder);

  auto getConstantRange = [](const Range &range) {
    std::optional<int64_t> output = std::nullopt;
    std::optional<int64_t> stride = getConstantIntValue(range.stride);
    if (!stride || *stride != 1)
      return output;
    std::optional<int64_t> offset = getConstantIntValue(range.offset);
    if (!offset)
      return output;
    std::optional<int64_t> size = getConstantIntValue(range.size);
    if (!size)
      return output;
    output = (*size - *offset);
    return output;
  };

  for (unsigned i = 0; i < tiles.size(); i++) {
    std::optional<int64_t> tileSize = getConstantIntValue(tiles[i]);
    std::optional<int64_t> rangeOnDim = getConstantRange(iterationDomain[i]);

    // If the tile factor or the range are non-constant, the tile size is
    // considered to be invalid.
    if (!tileSize || !rangeOnDim)
      return false;

    // Skip dimension with zero tile size.
    if (*tileSize == 0)
      continue;

    // If tile size is bigger than the range, then set tile size to be equal to
    // range.
    if (*tileSize > *rangeOnDim) {
      tiles[i] = builder.getI64IntegerAttr(*rangeOnDim);
      continue;
    }

    // The dimension must be fully divisible by the tile.
    if (*rangeOnDim % *tileSize != 0)
      return false;
  }

  return true;
}

DiagnosedSilenceableFailure
transform::LinalgTileOp::apply(transform::TransformRewriter &rewriter,
                               transform::TransformResults &transformResults,
                               transform::TransformState &state) {
  auto transformOp = cast<TransformOpInterface>(getOperation());

  // Result payload ops.
  SmallVector<Operation *> tileOps;
  SmallVector<Operation *> tiledOps;

  SmallVector<OpFoldResult> mixedTileSizes = getMixedSizes();

  for (Operation *target : state.getPayloadOps(getTarget())) {
    // Check if tiling sizes lead to integer tiling factors; enfore tiling
    // factor = 1 when tile size is bigger than the problem size.
    linalg::LinalgOp linalgOp = dyn_cast_if_present<linalg::LinalgOp>(target);
    if (!linalgOp) {
      DiagnosedSilenceableFailure diag = transformOp.emitSilenceableError()
                                         << "only Linalg ops are supported";
      diag.attachNote(target->getLoc()) << "target op";
      return diag;
    }
    if (!validateTilableByInteger(linalgOp, mixedTileSizes)) {
      DiagnosedSilenceableFailure diag =
          transformOp.emitSilenceableError()
          << "only support tiling in integer factors";
      diag.attachNote(target->getLoc()) << "target op";
      return diag;
    }

    scf::SCFTilingResult tilingResult;
    DiagnosedSilenceableFailure diag = transform::tileToForallOpImpl(
        rewriter, state, transformOp, target,
        /*mixedNumThreads*/ SmallVector<OpFoldResult>{}, mixedTileSizes,
        /*getMapping()*/ std::nullopt, tilingResult);
    if (!diag.succeeded())
      return diag;
    tileOps.push_back(tilingResult.loops.front());
    tiledOps.append(tilingResult.tiledOps);
  }

  transformResults.set(cast<OpResult>(getTiledLinalgOp()), tiledOps);
  transformResults.set(cast<OpResult>(getLoops()), tileOps);

  return DiagnosedSilenceableFailure::success();
}

SmallVector<OpFoldResult> transform::LinalgTileOp::getMixedSizes() {
  return getMixedValues(getStaticSizes(), getDynamicSizes(), getContext());
}

ParseResult transform::LinalgTileOp::parse(OpAsmParser &parser,
                                           OperationState &result) {
  OpAsmParser::UnresolvedOperand target;
  SmallVector<OpAsmParser::UnresolvedOperand> dynamicSizes;
  DenseI64ArrayAttr staticSizes;
  auto operationType = transform::AnyOpType::get(parser.getContext());
  if (parser.parseOperand(target) ||
      parser.resolveOperand(target, operationType, result.operands) ||
      parseDynamicIndexList(parser, dynamicSizes, staticSizes) ||
      parser.resolveOperands(dynamicSizes, operationType, result.operands))
    return ParseResult::failure();

  result.addAttribute(getStaticSizesAttrName(result.name), staticSizes);
  result.addTypes(SmallVector<Type>(2, operationType));
  return success();
}

void transform::LinalgTileOp::print(OpAsmPrinter &p) {
  p << ' ' << getTarget();
  printDynamicIndexList(p, getOperation(), getDynamicSizes(), getStaticSizes());
}

void transform::LinalgTileOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  consumesHandle(getTargetMutable(), effects);
  onlyReadsHandle(getDynamicSizesMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

//===----------------------------------------------------------------------===//
// LinalgPromoteOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::LinalgPromoteOp::apply(transform::TransformRewriter &rewriter,
                                  transform::TransformResults &results,
                                  transform::TransformState &state) {

  SmallVector<Operation *> payloadOps =
      llvm::to_vector(state.getPayloadOps(getTarget()));
  if (!payloadOps.size()) {
    results.set(llvm::cast<OpResult>(getResult()),
                ArrayRef(payloadOps.begin(), payloadOps.end()));
    return DiagnosedSilenceableFailure::success();
  }

  linalg::LinalgPromotionOptions promotionOptions;
  auto operandsToPromote =
      extractFromIntegerArrayAttr<int64_t>(getOperandsToPromote());

  if (getUseFullTilesByDefault())
    promotionOptions = promotionOptions.setUseFullTileBuffersByDefault(
        getUseFullTilesByDefault());
  if (getUseAlloca())
    promotionOptions = promotionOptions.setUseAlloca(getUseAlloca());
  if (!getUseFullTileBuffers().empty())
    promotionOptions = promotionOptions.setUseFullTileBuffers(
        llvm::to_vector(getUseFullTileBuffers().getAsValueRange<BoolAttr>()));
  if (getAlignment().has_value())
    promotionOptions = promotionOptions.setAlignment(*getAlignment());

  auto copyCallBack = [](OpBuilder &b, Value src, Value dst) -> LogicalResult {
    memref::CopyOp::create(b, b.getUnknownLoc(), src, dst);
    return success();
  };
  promotionOptions.setCopyInOutFns(copyCallBack, copyCallBack);

  auto memorySpace = xilinx::air::symbolizeMemorySpace(getMemorySpace())
                         .value_or(xilinx::air::MemorySpace::L1);

  SetVector<Operation *> transformed;
  int64_t operandOffset = 0;
  // Shared across ops so that the same Value promoted for one op is reused
  // by another op, avoiding duplicate DMAs.
  DenseMap<Value, Value> promotedValueMap;
  DominanceInfo dominance(payloadOps[0]->getParentOfType<func::FuncOp>());

  uint32_t group_size = getGroupSize();
  uint32_t group = 0;
  for (Operation *target : state.getPayloadOps(getTarget())) {
    auto linalgOp = dyn_cast_if_present<linalg::LinalgOp>(target);
    if (!linalgOp)
      continue;

    int64_t numOperands = linalgOp->getNumOperands();
    SmallVector<int64_t, 4> opersToPromote;
    if (!operandsToPromote.size()) {
      opersToPromote.resize_for_overwrite(numOperands);
      std::iota(opersToPromote.begin(), opersToPromote.end(), 0);
    } else {
      for (auto &o : operandsToPromote) {
        int64_t operand = o - operandOffset;
        if (operand < 0)
          continue;
        if (operand >= numOperands)
          continue;
        opersToPromote.push_back(operand);
      }
    }
    operandOffset += numOperands;
    if (++group == group_size) {
      group = 0;
      operandOffset = 0;
    }
    if (opersToPromote.empty())
      continue;

    // Partition operands into subview (handled by upstream promoteSubViews)
    // and non-subview (handled manually below). Non-subview operands arise
    // from broadcast indexing maps where tiling doesn't produce a subview.
    SmallVector<int64_t, 4> subviewOperands;
    SmallVector<int64_t, 4> nonSubviewOperands;
    for (int64_t idx : opersToPromote) {
      Value operand = linalgOp->getOperand(idx);
      if (isa_and_nonnull<memref::SubViewOp>(operand.getDefiningOp()))
        subviewOperands.push_back(idx);
      else
        nonSubviewOperands.push_back(idx);
    }

    // For subview input operands already promoted by a previous op,
    // replace the operand directly and remove from the promotion list.
    // This enables cross-op buffer sharing (e.g., weighted_rms_norm where
    // sq and out generics both read from the same X subview).
    SmallVector<int64_t, 4> subviewsNeedingPromotion;
    for (int64_t idx : subviewOperands) {
      Value operand = linalgOp->getOperand(idx);
      bool isInput = (idx < static_cast<int64_t>(linalgOp.getNumDpsInputs()));
      if (isInput) {
        auto it = promotedValueMap.find(operand);
        if (it != promotedValueMap.end()) {
          Value promoted = it->second;
          if (dominance.properlyDominates(promoted, linalgOp)) {
            rewriter.modifyOpInPlace(
                linalgOp, [&]() { linalgOp->setOperand(idx, promoted); });
            // Remove deallocs of the promoted buffer since it's now
            // shared across multiple ops and must stay live.
            // Walk up through view/subview chains to find the alloc.
            Value allocRoot = promoted;
            while (auto *def = allocRoot.getDefiningOp()) {
              if (auto sv = dyn_cast<memref::SubViewOp>(def))
                allocRoot = sv.getSource();
              else if (auto vw = dyn_cast<memref::ViewOp>(def))
                allocRoot = vw.getSource();
              else
                break;
            }
            SmallVector<memref::DeallocOp> toErase;
            for (auto *user : allocRoot.getUsers())
              if (auto dealloc = dyn_cast<memref::DeallocOp>(user))
                toErase.push_back(dealloc);
            for (auto d : toErase)
              rewriter.eraseOp(d);
            continue;
          }
        }
      }
      subviewsNeedingPromotion.push_back(idx);
    }

    // Promote subview operands using upstream LLVM infrastructure.
    if (!subviewsNeedingPromotion.empty()) {
      // Save original operand values before promoteSubViews replaces them.
      DenseMap<int64_t, Value> originalOperands;
      for (int64_t idx : subviewsNeedingPromotion)
        originalOperands[idx] = linalgOp->getOperand(idx);

      promotionOptions.setOperandsToPromote(subviewsNeedingPromotion);

      if (failed(promoteSubviewsPrecondition(target, promotionOptions)))
        return emitDefaultDefiniteFailure(target);

      rewriter.setInsertionPoint(target);
      FailureOr<linalg::LinalgOp> res =
          promoteSubViews(rewriter, linalgOp, promotionOptions);
      if (failed(res))
        return emitDefaultDefiniteFailure(target);

      // Record promoted values for cross-op sharing.
      // Map original subview → new promoted operand so subsequent ops
      // sharing the same subview input can reuse the promoted buffer.
      for (int64_t idx : subviewsNeedingPromotion) {
        Value newOperand = linalgOp->getOperand(idx);
        Value origOperand = originalOperands[idx];
        if (newOperand != origOperand)
          promotedValueMap[origOperand] = newOperand;
      }
    }

    // Manually promote non-subview operands (e.g., broadcast-indexed memrefs).
    // Deduplicate by Value so that if the same memref appears in multiple
    // operand positions, only one promoted buffer and copy is created.
    auto targetMemSpaceAttr =
        rewriter.getI32IntegerAttr(static_cast<int>(memorySpace));
    SmallVector<std::pair<Value, Value>> outputWritebacks;
    for (int64_t operandIdx : nonSubviewOperands) {
      Value operand = linalgOp->getOperand(operandIdx);
      auto operandType = dyn_cast<MemRefType>(operand.getType());
      if (!operandType)
        continue;

      // Skip if already in the target memory space. Compare integer
      // values to handle format mismatch (2 vs 2:i32).
      if (operandType.getMemorySpaceAsInt() ==
          static_cast<unsigned>(memorySpace))
        continue;

      // Reuse an existing promoted buffer if the same Value was already
      // promoted.
      bool isInput =
          (operandIdx < static_cast<int64_t>(linalgOp.getNumDpsInputs()));
      if (isInput) {
        auto it = promotedValueMap.find(operand);
        if (it != promotedValueMap.end()) {
          Value promoted = it->second;
          if (dominance.properlyDominates(promoted, linalgOp)) {
            rewriter.modifyOpInPlace(linalgOp, [&]() {
              linalgOp->setOperand(operandIdx, promoted);
            });
            continue;
          }
        }
      }

      rewriter.setInsertionPoint(linalgOp);

      // Build promoted memref type with target memory space.
      auto promotedType =
          MemRefType::get(operandType.getShape(), operandType.getElementType(),
                          AffineMap(), targetMemSpaceAttr);

      // Handle dynamic dimensions.
      SmallVector<Value> dynamicSizes;
      for (unsigned i = 0; i < operandType.getRank(); ++i) {
        if (operandType.isDynamicDim(i))
          dynamicSizes.push_back(
              memref::DimOp::create(rewriter, linalgOp.getLoc(), operand, i));
      }

      // Choose allocation strategy based on promotion options.
      Value promotedAlloc;
      if (getUseAlloca()) {
        promotedAlloc = memref::AllocaOp::create(rewriter, linalgOp.getLoc(),
                                                 promotedType, dynamicSizes);
      } else {
        promotedAlloc = memref::AllocOp::create(rewriter, linalgOp.getLoc(),
                                                promotedType, dynamicSizes);
      }

      // Copy data into the promoted buffer for input operands, or for
      // init operands whose values are read by the linalg payload.
      OpOperand *opOperand = &linalgOp->getOpOperand(operandIdx);
      bool needsCopyIn =
          isInput || linalgOp.payloadUsesValueFromOperand(opOperand);
      if (needsCopyIn)
        memref::CopyOp::create(rewriter, linalgOp.getLoc(), operand,
                               promotedAlloc);

      // Replace operand on the linalg op.
      rewriter.modifyOpInPlace(
          linalgOp, [&]() { linalgOp->setOperand(operandIdx, promotedAlloc); });

      promotedValueMap[operand] = promotedAlloc;

      // For output (init) operands, record for copy-back after the linalg op.
      if (!isInput)
        outputWritebacks.emplace_back(promotedAlloc, operand);
    }

    // Emit copy-backs for promoted output operands.
    if (!outputWritebacks.empty()) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointAfter(linalgOp);
      for (auto &[promoted, original] : outputWritebacks)
        memref::CopyOp::create(rewriter, linalgOp.getLoc(), promoted, original);
    }

    transformed.insert(linalgOp);
  }

  auto ctx = payloadOps[0]->getContext();
  RewritePatternSet patterns(ctx);
  // promoteSubViews generates extra copies and subviews, these patterns try to
  // simplify them.
  patterns.insert<xilinx::air::RemoveSubViewOpsPattern>(ctx, (int)memorySpace);
  patterns.insert<xilinx::air::FoldSubViewOpsPattern,
                  xilinx::air::RemoveViewOpsPattern>(ctx);
  patterns.insert<xilinx::air::RemoveExtraAllocPattern,
                  xilinx::air::RemoveDeadCopyPattern,
                  xilinx::air::RemoveAllocCopyLinalgOpCopyPattern>(ctx);
  // canonicalize allocs like:
  //  memref.alloc(%c32, %c32) : memref<?x?xi32, 2>
  // to:
  //  memref.alloc() : memref<32x32xi32, 2>
  memref::AllocOp::getCanonicalizationPatterns(patterns, ctx);
  (void)applyPatternsGreedily(payloadOps[0]->getParentOfType<func::FuncOp>(),
                              std::move(patterns));

  if (!transformed.size())
    return emitDefaultDefiniteFailure(payloadOps[0]);

  results.set(llvm::cast<OpResult>(getResult()), transformed.getArrayRef());
  return DiagnosedSilenceableFailure::success();
}

void transform::LinalgPromoteOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getTargetMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

//===----------------------------------------------------------------------===//
// FuseIntoContainingMemrefOp
//===----------------------------------------------------------------------===//

void transform::FuseIntoContainingMemrefOp::build(OpBuilder &builder,
                                                  OperationState &result,
                                                  Value producerOp,
                                                  Value containingOp) {
  result.addOperands({producerOp, containingOp});
  result.addTypes(transform::AnyOpType::get(builder.getContext()));
}

void transform::FuseIntoContainingMemrefOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  consumesHandle(getProducerOpMutable(), effects);
  onlyReadsHandle(getContainingOpMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

/// Find the first subview user of `producerOp` and tile it right before its
/// use. The tiled op is fused under the `containingOp`.
/// Return this fused op on success or nullptr if anything fails.
static Operation *tileAndFuseFirstExtractUse(RewriterBase &rewriter,
                                             Diagnostic &diag,
                                             Operation *producerOp,
                                             Operation *containingOp) {
  LLVM_DEBUG(llvm::dbgs() << "Try to fuse a direct extract use\n");
  auto tileableProducer = dyn_cast_if_present<TilingInterface>(producerOp);
  if (!tileableProducer) {
    diag.attachNote(producerOp->getLoc())
        << "producer is not a TileableInterface: " << *producerOp;
    return nullptr;
  }

  linalg::LinalgOp producerLinalgOp = cast<linalg::LinalgOp>(producerOp);
  auto users = producerLinalgOp.getDpsInits()[0].getUsers();
  auto it = llvm::find_if(users, [&](Operation *user) {
    auto sliceOp = dyn_cast_if_present<memref::SubViewOp>(user);
    return sliceOp && containingOp->isProperAncestor(sliceOp);
  });

  // Find a fusion opportunity.
  if (it == users.end()) {
    diag.attachNote(tileableProducer->getLoc())
        << "could not find fusion opportunity for: " << *tileableProducer;
    return nullptr;
  }
  auto sliceOpToTile = cast<memref::SubViewOp>(*it);

  // Try to fuse the producer in-place.
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(sliceOpToTile);

  // Tile the producer.
  SmallVector<OpFoldResult> offsets = sliceOpToTile.getMixedOffsets();
  SmallVector<OpFoldResult> sizes = sliceOpToTile.getMixedSizes();

  FailureOr<TilingResult> tileAndFuseResult =
      tileableProducer.getTiledImplementation(rewriter, offsets, sizes);

  if (failed(tileAndFuseResult)) {
    diag.attachNote(tileableProducer->getLoc())
        << "failed to tile producer op: " << *tileableProducer;
    return {};
  }
  if (tileAndFuseResult->tiledOps.size() != 1) {
    diag.attachNote(tileableProducer->getLoc())
        << "producer op should tile to generate only one op, but got: "
        << tileAndFuseResult->tiledOps.size();
    return {};
  }
  LLVM_DEBUG(llvm::dbgs() << "tiled producer: "
                          << tileAndFuseResult->tiledOps.front() << "\n");

  // Replace the subview op.
  rewriter.replaceOp(sliceOpToTile,
                     cast<linalg::LinalgOp>(tileAndFuseResult->tiledOps[0])
                         .getDpsInitOperand(0)
                         ->get());
  return tileAndFuseResult->tiledOps.front();
}

DiagnosedSilenceableFailure transform::FuseIntoContainingMemrefOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {
  SmallVector<Operation *> fusedOps;
  SmallVector<Operation *> producerOps =
      llvm::to_vector(state.getPayloadOps(getProducerOp()));
  // If nothing to fuse, propagate success.
  if (producerOps.empty()) {
    results.set(llvm::cast<OpResult>(getFusedOp()),
                SmallVector<mlir::Operation *>{});
    return DiagnosedSilenceableFailure::success();
  }
  if (producerOps.size() != 1) {
    return emitDefiniteFailure()
           << "requires exactly one producer_op handle (got "
           << producerOps.size() << ")";
  }
  Operation *producerOp = producerOps.front();

  SmallVector<Operation *> containingOps =
      llvm::to_vector(state.getPayloadOps(getContainingOp()));
  if (containingOps.size() != 1) {
    return emitDefiniteFailure()
           << "requires exactly one containing_op handle (got "
           << containingOps.size() << ")";
  }
  Operation *containingOp = containingOps.front();

  linalg::LinalgOp producerLinalgOp =
      dyn_cast_if_present<linalg::LinalgOp>(producerOp);
  if (!producerLinalgOp) {
    return emitDefiniteFailure() << "requires producer_op to be LinalgOp";
  }
  if (producerLinalgOp.getNumDpsInits() != 1) {
    return emitDefiniteFailure()
           << "requires producer_op to have exactly one init operand (got "
           << producerLinalgOp.getNumDpsInits() << ")";
  }

  auto initOperand = producerLinalgOp.getDpsInits()[0];
  // The containing op may be a user of producerOp: use isAncestor.
  int64_t numUsesInContainingOp =
      llvm::count_if(initOperand.getUsers(), [&](Operation *op) {
        return containingOp->isAncestor(op);
      });
  if (numUsesInContainingOp == 0) {
    results.set(llvm::cast<OpResult>(getFusedOp()), ArrayRef<Operation *>());
    Diagnostic diag(containingOp->getLoc(), DiagnosticSeverity::Remark);
    diag << "producer_op does not have uses in the container";
    return DiagnosedSilenceableFailure::silenceableFailure(std::move(diag));
  }

  // Default diagnostic, to be complemented with more failure information.
  Diagnostic diag(producerOp->getLoc(), DiagnosticSeverity::Remark);
  diag << "could not fuse " << *producerOp << " into " << *containingOp;

  Operation *tiled =
      tileAndFuseFirstExtractUse(rewriter, diag, producerOp, containingOp);
  if (tiled) {
    LLVM_DEBUG(llvm::dbgs() << "\nFused a direct extract use\n"
                            << *containingOp);
    fusedOps.push_back(tiled);
    rewriter.eraseOp(producerOp);

    results.set(llvm::cast<OpResult>(getFusedOp()), fusedOps);
    return DiagnosedSilenceableFailure::success();
  }

  results.set(llvm::cast<OpResult>(getFusedOp()), ArrayRef<Operation *>());
  return DiagnosedSilenceableFailure::silenceableFailure(std::move(diag));
}

//===----------------------------------------------------------------------===//
// HoistLoopInvariantTransfersOp / HoistAllAccumulatorTransfersOp
//===----------------------------------------------------------------------===//

/// Check if a value depends on the given loop induction variable
static bool dependsOnLoopIV(Value val, Value loopIV) {
  if (val == loopIV)
    return true;

  // Check if the value is defined by an affine.apply that uses the loop IV
  if (auto affineOp = val.getDefiningOp<affine::AffineApplyOp>()) {
    for (Value operand : affineOp.getMapOperands()) {
      if (dependsOnLoopIV(operand, loopIV))
        return true;
    }
  }

  // Check for arithmetic operations
  if (auto defOp = val.getDefiningOp()) {
    for (Value operand : defOp->getOperands()) {
      if (dependsOnLoopIV(operand, loopIV))
        return true;
    }
  }

  return false;
}

/// Recursively clone an operation and its operands, using current insertion
/// point. Only clones operations that are inside the loop being hoisted from.
static Value cloneOpAndOperands(Operation *op, Value loopIV, scf::ForOp loopOp,
                                RewriterBase &rewriter, IRMapping &mapping) {
  // If already mapped, return the mapped value
  if (!op->getResults().empty())
    if (mapping.contains(op->getResult(0)))
      return mapping.lookup(op->getResult(0));

  // Clone operand-producing operations first
  for (Value operand : op->getOperands()) {
    if (operand == loopIV)
      continue; // Can't clone loop IV

    if (mapping.contains(operand))
      continue; // Already cloned

    // BlockArguments from enclosing loops are still in scope after hoisting -
    // use directly
    if (isa<BlockArgument>(operand) && operand != loopIV)
      continue; // BlockArguments from outer loops are still accessible

    Operation *defOp = operand.getDefiningOp();
    if (!defOp)
      continue;

    // If the defining operation is outside the loop we're hoisting from,
    // it's already in scope - use directly without cloning
    if (!loopOp->isAncestor(defOp))
      continue;

    if (!dependsOnLoopIV(operand, loopIV)) {
      Value clonedOperand =
          cloneOpAndOperands(defOp, loopIV, loopOp, rewriter, mapping);
      mapping.map(operand, clonedOperand);
    }
  }

  // Clone this operation at the current insertion point (don't reset it!)
  Operation *cloned = rewriter.clone(*op, mapping);
  if (cloned->getResults().empty())
    return nullptr;
  else
    return cloned->getResult(0);
}

namespace {
// The elements a vector transfer reads or writes, when they are one
// contiguous run of the allocation under its source's views: the
// allocation, the run's first element (as an offset into the allocation)
// and its length.
struct ContiguousAccess {
  Value base;
  int64_t offset;
  int64_t length;
};
} // namespace

/// Whether `xfer` accesses one contiguous run of scalars of its memref,
/// wherever the memref starts: static strides, row-major over the dims the
/// vector covers.
static bool contiguousRun(VectorTransferOpInterface xfer) {
  if (xfer.hasOutOfBoundsDim() || xfer.getMask() ||
      !xfer.getPermutationMap().isMinorIdentity())
    return false;
  auto mt = dyn_cast<MemRefType>(xfer.getShapedType());
  VectorType vt = xfer.getVectorType();
  if (!mt || !mt.hasStaticShape() || vt.isScalable() ||
      mt.getElementType() != vt.getElementType() || vt.getRank() > mt.getRank())
    return false;
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(mt.getStridesAndOffset(strides, offset)) ||
      llvm::any_of(strides, ShapedType::isDynamic))
    return false;
  // (the vector's leading unit dims select one place, as indices do)
  return vector::isContiguousSlice(mt, vt);
}

static std::optional<ContiguousAccess>
getContiguousAccess(VectorTransferOpInterface xfer) {
  if (!contiguousRun(xfer))
    return std::nullopt;
  auto mt = cast<MemRefType>(xfer.getShapedType());
  VectorType vt = xfer.getVectorType();
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(mt.getStridesAndOffset(strides, offset)) ||
      ShapedType::isDynamic(offset))
    return std::nullopt;
  int64_t off = offset;
  for (auto [i, idx] : llvm::enumerate(xfer.getIndices())) {
    std::optional<int64_t> c = getConstantIntValue(idx);
    if (!c)
      return std::nullopt;
    off += *c * strides[i];
  }
  // The allocation, under views that keep the elements where they are
  // (the type's offset already counts a subview's).
  Value base = xfer.getBase();
  while (Operation *def = base.getDefiningOp()) {
    if (isa<memref::AllocOp, memref::AllocaOp>(def))
      return ContiguousAccess{base, off, vt.getNumElements()};
    if (!isa<memref::SubViewOp, memref::CollapseShapeOp, memref::ExpandShapeOp,
             memref::CastOp>(def))
      return std::nullopt;
    base = def->getOperand(0);
  }
  return std::nullopt;
}

/// Whether `ok` holds for every use in `loop` of the allocation `root`,
/// through its views (the views themselves aside).
static bool loopUsesSatisfy(scf::ForOp loop, Value root,
                            llvm::function_ref<bool(Operation *)> ok) {
  llvm::SmallDenseSet<Value> aliases;
  xilinx::air::collectBufferAliases(root, aliases);
  for (Value v : aliases)
    for (Operation *user : v.getUsers())
      if (!isa<ViewLikeOpInterface>(user) && loop->isAncestor(user) &&
          !ok(user))
        return false;
  return true;
}

/// The read/write pair `write` forms through views: a read before it in the
/// loop body of the same view and indices, both one contiguous run of an
/// allocation (see getContiguousAccess) and defined from outside the loop,
/// with every other access in the loop to that allocation, through any view,
/// a vector transfer of a contiguous run that does not overlap it.
static std::optional<std::pair<vector::TransferReadOp, vector::TransferWriteOp>>
findHoistablePairThroughViews(scf::ForOp loop, vector::TransferWriteOp write) {
  auto loopLike = cast<LoopLikeOpInterface>(loop.getOperation());
  auto wa = getContiguousAccess(write);
  if (!wa || !loopLike.isDefinedOutsideOfLoop(write.getBase()))
    return std::nullopt;
  vector::TransferReadOp read;
  for (auto r : loop.getBody()->getOps<vector::TransferReadOp>())
    if (r.getBase() == write.getBase() && !r.getMask() &&
        r.getIndices() == write.getIndices() &&
        r.getVectorType() == write.getVectorType() &&
        r.getPermutationMap() == write.getPermutationMap() &&
        r->isBeforeInBlock(write) &&
        loopLike.isDefinedOutsideOfLoop(r.getPadding()))
      read = r;
  if (!read)
    return std::nullopt;
  bool disjoint = loopUsesSatisfy(loop, wa->base, [&](Operation *user) {
    if (user == read || user == write)
      return true;
    auto other = dyn_cast<VectorTransferOpInterface>(user);
    auto oa = other ? getContiguousAccess(other) : std::nullopt;
    return oa && (oa->offset >= wa->offset + wa->length ||
                  wa->offset >= oa->offset + oa->length);
  });
  if (!disjoint)
    return std::nullopt;
  return std::make_pair(read, write);
}

/// Whether the loop reaches the allocation that `base` views (defined
/// outside the loop) only through vector transfers of `base` itself.
static bool accessedOnlyThrough(scf::ForOp loop, Value base) {
  auto loopLike = cast<LoopLikeOpInterface>(loop.getOperation());
  if (!loopLike.isDefinedOutsideOfLoop(base))
    return false;
  Value root = memref::skipViewLikeOps(cast<MemrefValue>(base));
  if (!root.getDefiningOp<memref::AllocOp>())
    return false;
  return loopUsesSatisfy(loop, root, [&](Operation *user) {
    auto x = dyn_cast<VectorTransferOpInterface>(user);
    return x && x.getBase() == base;
  });
}

/// Find a read/write pair in the loop body that can become an iter_arg: same
/// memref, indices and type, all operands defined outside the loop, and every
/// other access to the memref in the loop provably disjoint from it.
static std::optional<std::pair<vector::TransferReadOp, vector::TransferWriteOp>>
findHoistableTransferPair(scf::ForOp loop) {
  auto loopLike = cast<LoopLikeOpInterface>(loop.getOperation());
  for (auto write : loop.getBody()->getOps<vector::TransferWriteOp>()) {
    Value base = write.getBase();
    if (!isa<MemRefType>(base.getType()) || write.getMask())
      continue;
    if (isa_and_present<ViewLikeOpInterface>(base.getDefiningOp()) ||
        llvm::any_of(base.getUsers(), llvm::IsaPred<ViewLikeOpInterface>)) {
      if (auto pair = findHoistablePairThroughViews(loop, write))
        return pair;
      // A view at a run-time offset (a group of an accumulator): when the
      // loop reaches the allocation only through this one view, the view's
      // accesses are compared as those of a buffer of its own.
      if (!accessedOnlyThrough(loop, base) || !contiguousRun(write))
        continue;
    }
    if (!llvm::all_of(write.getIndices(), [&](Value v) {
          return loopLike.isDefinedOutsideOfLoop(v);
        }))
      continue;
    for (auto read : loop.getBody()->getOps<vector::TransferReadOp>()) {
      if (read.getBase() != base || read.getMask() ||
          read.getIndices() != write.getIndices() ||
          read.getVectorType() != write.getVectorType() ||
          read.getPermutationMap() != write.getPermutationMap() ||
          !read->isBeforeInBlock(write) ||
          !loopLike.isDefinedOutsideOfLoop(read.getPadding()))
        continue;
      bool disjoint = llvm::all_of(base.getUsers(), [&](Operation *user) {
        if (user == read || user == write || !loop->isAncestor(user))
          return true;
        auto other = dyn_cast<VectorTransferOpInterface>(user);
        return other && vector::isDisjointTransferSet(
                            cast<VectorTransferOpInterface>(*write), other,
                            /*testDynamicValueUsingBounds=*/true);
      });
      if (disjoint)
        return std::make_pair(read, write);
    }
  }
  return std::nullopt;
}

DiagnosedSilenceableFailure transform::HoistLoopInvariantTransfersOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {

  SmallVector<Operation *> scopeOps =
      llvm::to_vector(state.getPayloadOps(getScopeOp()));
  SmallVector<Operation *> loopOps =
      llvm::to_vector(state.getPayloadOps(getLoopOp()));

  if (scopeOps.size() != 1 || loopOps.size() != 1) {
    return emitDefiniteFailure()
           << "requires exactly one scope_op and one loop_op handle";
  }

  auto scopeOp = scopeOps[0];
  auto loopOp = dyn_cast_if_present<scf::ForOp>(loopOps[0]);
  if (!loopOp) {
    return emitDefiniteFailure() << "loop_op must be an scf.for";
  }

  if (!scopeOp->isProperAncestor(loopOp)) {
    return emitDefiniteFailure() << "loop must be inside the scope operation";
  }

  // Matching pairs must share index values. Only index ops are merged: later
  // transform steps match the remaining body ops by count.
  SmallVector<affine::AffineApplyOp> applies;
  for (auto apply : llvm::make_early_inc_range(
           loopOp.getBody()->getOps<affine::AffineApplyOp>())) {
    auto it = llvm::find_if(applies, [&](affine::AffineApplyOp prev) {
      return OperationEquivalence::isEquivalentTo(
          prev, apply, OperationEquivalence::IgnoreLocations);
    });
    if (it == applies.end()) {
      applies.push_back(apply);
      continue;
    }
    rewriter.replaceOp(apply, it->getResult());
  }

  moveLoopInvariantCode(cast<LoopLikeOpInterface>(loopOp.getOperation()));

  scf::ForOp newLoop = loopOp;
  Operation *lastWrite = nullptr;
  while (auto pair = findHoistableTransferPair(newLoop)) {
    vector::TransferReadOp read = pair->first;
    vector::TransferWriteOp write = pair->second;
    rewriter.moveOpBefore(read, newLoop);
    // Keep the hoisted writes in loop-body order.
    if (lastWrite)
      rewriter.moveOpAfter(write, lastWrite);
    else
      rewriter.moveOpAfter(write, newLoop);
    lastWrite = write;

    NewYieldValuesFn yieldFn = [&](OpBuilder &, Location,
                                   ArrayRef<BlockArgument>) {
      return SmallVector<Value>{write.getVector()};
    };
    FailureOr<LoopLikeOpInterface> replaced =
        cast<LoopLikeOpInterface>(newLoop.getOperation())
            .replaceWithAdditionalYields(rewriter, read.getVector(),
                                         /*replaceInitOperandUsesInLoop=*/true,
                                         yieldFn);
    if (failed(replaced))
      return emitDefiniteFailure() << "failed to hoist transfer pair";
    newLoop = cast<scf::ForOp>(replaced->getOperation());
    rewriter.modifyOpInPlace(write, [&] {
      write.getValueToStoreMutable().assign(newLoop.getResults().back());
    });
  }

  results.set(llvm::cast<OpResult>(getResult()), {newLoop.getOperation()});
  return DiagnosedSilenceableFailure::success();
}

void transform::HoistLoopInvariantTransfersOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getScopeOpMutable(), effects);
  onlyReadsHandle(getLoopOpMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

//===----------------------------------------------------------------------===//
// RemoveUninitializedMemrefCopyOp
//===----------------------------------------------------------------------===//

/// Trace a value back through subview operations to find the original
/// allocation
static memref::AllocOp traceToAlloc(Value value) {
  Value current = value;
  while (current) {
    if (auto allocOp = current.getDefiningOp<memref::AllocOp>()) {
      return allocOp;
    }
    if (auto subviewOp = current.getDefiningOp<memref::SubViewOp>()) {
      current = subviewOp.getSource();
      continue;
    }
    // Handle other view-like operations if needed
    break;
  }
  return nullptr;
}

/// Check if an operation has a write effect on the given value or any value
/// derived from it
static bool hasWriteEffectOn(Operation *op, Value allocResult) {
  SmallVector<MemoryEffects::EffectInstance> effects;
  auto memInterface = dyn_cast_if_present<MemoryEffectOpInterface>(op);
  if (!memInterface) {
    // If the operation doesn't implement the memory effect interface,
    // conservatively assume it might have side effects unless it's pure
    return !op->hasTrait<OpTrait::IsIsolatedFromAbove>() &&
           !op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
  }

  memInterface.getEffects(effects);

  for (auto &effect : effects) {
    // Check if this is a write effect
    if (!isa<MemoryEffects::Write>(effect.getEffect())) {
      continue;
    }

    // Check if the effect is on the value we're interested in
    Value effectValue = effect.getValue();
    if (!effectValue) {
      // Effect on unknown memory - conservatively assume it could affect our
      // value
      return true;
    }

    // Check if the effect is on our allocation or a derived value
    if (effectValue == allocResult ||
        traceToAlloc(effectValue) == traceToAlloc(allocResult)) {
      return true;
    }
  }

  return false;
}

/// Helper functions to extract source and target from different copy operation
/// types
static Value getCopySource(memref::CopyOp copyOp) { return copyOp.getSource(); }

static Value getCopySource(linalg::CopyOp copyOp) {
  return copyOp.getInputs()[0];
}

/// Get the target/destination of a copy operation
static Value getCopyTarget(memref::CopyOp copyOp) { return copyOp.getTarget(); }

static Value getCopyTarget(linalg::CopyOp copyOp) {
  return copyOp.getOutputs()[0];
}

/// Enum to represent different write patterns for copy optimization
enum class WritePattern {
  NoWrites,      // Uninitialized - can remove copy
  SingleFill,    // Single fill - can replace copy with fill
  MultipleWrites // Multiple writes - cannot optimize
};

/// Structure to hold the result of write analysis
struct WriteAnalysis {
  WritePattern pattern;
  linalg::FillOp fillOp; // Only valid if pattern == SingleFill
};

/// Unified analysis function that examines writes between allocation and copy
/// This replaces the redundant logic in hasWritesBetween() and
/// findSingleFillBetween()
// Whether `view` is a slice of its own for each trip of `loop`: a subview
// made in the loop of a buffer made outside it, at the induction variable in
// one dimension with a unit stride and a size no larger than the step, and
// the same elsewhere in every trip. Trips then touch disjoint elements.
static bool isPerTripSlice(Value view, scf::ForOp loop) {
  auto subview = view.getDefiningOp<memref::SubViewOp>();
  if (!subview || !loop->isAncestor(subview) ||
      loop->isAncestor(subview.getSource().getParentBlock()->getParentOp()))
    return false;
  std::optional<int64_t> step = getConstantIntValue(loop.getStep());
  if (!step)
    return false;
  bool sliced = false;
  for (auto [offset, size, stride] :
       llvm::zip(subview.getMixedOffsets(), subview.getMixedSizes(),
                 subview.getMixedStrides())) {
    std::optional<int64_t> staticSize = getConstantIntValue(size);
    if (!staticSize || getConstantIntValue(stride) != 1)
      return false;
    if (auto v = dyn_cast<Value>(offset)) {
      if (v == loop.getInductionVar() && *staticSize <= *step) {
        sliced = true;
        continue;
      }
      if (loop->isAncestor(v.getParentBlock()->getParentOp()))
        return false;
    }
  }
  return sliced;
}

static WriteAnalysis analyzeWritesBetween(memref::AllocOp allocOp,
                                          Operation *beforeOp, Value copied) {
  Value allocResult = allocOp.getResult();

  // Get the function containing both operations
  auto funcOp = allocOp->getParentOfType<func::FuncOp>();
  if (!funcOp || funcOp != beforeOp->getParentOfType<func::FuncOp>()) {
    // If they're in different functions, conservatively assume multiple writes
    return {WritePattern::MultipleWrites, nullptr};
  }

  linalg::FillOp foundFill = nullptr;
  int writeCount = 0;

  // Whether `op` writes to the allocation.
  auto writesToAlloc = [&](Operation *op) {
    if (!hasWriteEffectOn(op, allocResult))
      return false;
    if (auto fillOp = dyn_cast<linalg::FillOp>(op))
      return traceToAlloc(fillOp.getOutputs()[0]) == allocOp;
    return llvm::any_of(op->getOperands(), [&](Value operand) {
      return traceToAlloc(operand) == allocOp;
    });
  };

  // Single walk through all operations to analyze write pattern
  funcOp.walk([&](Operation *op) {
    // Skip if we've already found multiple writes
    if (writeCount > 1)
      return;

    // Skip the allocation itself
    if (op == allocOp)
      return;

    // Only consider operations that are dominated by the allocation
    // and that dominate the beforeOp
    if (!xilinx::air::opOrAncestorIsDominantOver(allocOp.getOperation(), op))
      return;
    if (!xilinx::air::opOrAncestorIsDominantOver(op, beforeOp))
      return;

    if (writesToAlloc(op)) {
      // If this is the first write, record the fill
      if (writeCount == 0)
        foundFill = dyn_cast<linalg::FillOp>(op);
      writeCount++;
    }
  });

  // A write after the copy in a sequential loop around both, with the
  // allocation outside the loop, reaches the copy in the next trip: a value
  // carried in the buffer from one trip to the next. The iterations of a
  // parallel loop (scf.forall, scf.parallel) do not pass values to each other
  // through memory. Nor does a write to only the copied slice when each trip
  // copies a slice of its own (see isPerTripSlice).
  for (Operation *loop = beforeOp->getParentOp();
       writeCount <= 1 && loop && !loop->isAncestor(allocOp);
       loop = loop->getParentOp()) {
    if (!isa<scf::ForOp, scf::WhileOp, affine::AffineForOp>(loop))
      continue;
    // (only for a copy in the loop's body itself, so that a write after it
    // in the body can reach only later trips)
    auto forOp = dyn_cast<scf::ForOp>(loop);
    bool perTrip = forOp && beforeOp->getParentOp() == loop &&
                   isPerTripSlice(copied, forOp);
    // Whether `op` writes only to the copied slice, after the copy in the
    // trip: ops whose writes stay in the operand they are given.
    auto writesSliceAfterCopy = [&](Operation *op) {
      if (!isa<memref::CopyOp, linalg::LinalgOp, vector::TransferWriteOp,
               memref::StoreOp>(op))
        return false;
      Operation *inBody = forOp.getBody()->findAncestorOpInBlock(*op);
      return inBody && beforeOp->isBeforeInBlock(inBody) &&
             llvm::all_of(op->getOperands(), [&](Value operand) {
               return operand == copied || traceToAlloc(operand) != allocOp;
             });
    };
    loop->walk([&](Operation *op) {
      if (op == loop || !writesToAlloc(op) ||
          xilinx::air::opOrAncestorIsDominantOver(op, beforeOp))
        return;
      if (perTrip && writesSliceAfterCopy(op))
        return;
      writeCount = 2;
    });
  }

  // Determine the pattern based on analysis
  if (writeCount == 0) {
    return {WritePattern::NoWrites, nullptr};
  } else if (writeCount == 1 && foundFill) {
    return {WritePattern::SingleFill, foundFill};
  } else {
    return {WritePattern::MultipleWrites, nullptr};
  }
}

/// Unified pattern to optimize copy operations based on write analysis
/// This replaces RemoveUninitializedCopyOpPattern and
/// ReplaceCopyWithFillPattern
template <typename CopyOpType>
struct OptimizeCopyOpPattern : public OpRewritePattern<CopyOpType> {
  using OpRewritePattern<CopyOpType>::OpRewritePattern;

  LogicalResult matchAndRewrite(CopyOpType copyOp,
                                PatternRewriter &rewriter) const override {
    Value source = getCopySource(copyOp);
    Value target = getCopyTarget(copyOp);

    // Trace the source back to its allocation
    memref::AllocOp allocOp = traceToAlloc(source);
    if (!allocOp) {
      return failure();
    }

    // Perform unified write analysis
    WriteAnalysis analysis = analyzeWritesBetween(allocOp, copyOp, source);

    switch (analysis.pattern) {
    case WritePattern::NoWrites:
      // Source is uninitialized - remove the copy
      rewriter.eraseOp(copyOp);
      return success();

    case WritePattern::SingleFill:
      // Source is only written by a single fill - replace copy with fill
      {
        Value fillValue = analysis.fillOp.getInputs()[0];
        rewriter.setInsertionPoint(copyOp);
        linalg::FillOp::create(rewriter, copyOp.getLoc(), fillValue, target);
        rewriter.eraseOp(copyOp);
        return success();
      }

    case WritePattern::MultipleWrites:
      // Cannot optimize - multiple writes to source
      return failure();
    }

    return failure();
  }
};

//===----------------------------------------------------------------------===//
// RaiseLoadBufferToTensorOp
//===----------------------------------------------------------------------===//

// Returns the op that fills all of `alloc` if `op` is one: a linalg.fill of
// the whole buffer, or an scf.if that holds only such a fill. Returns null
// otherwise.
static linalg::FillOp asWholeFill(Operation *op, Value alloc) {
  if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
    if (ifOp.getNumResults() || !ifOp.getElseRegion().empty())
      return nullptr;
    Block &then = ifOp.getThenRegion().front();
    if (then.getOperations().size() != 2)
      return nullptr;
    op = &then.front();
  }
  auto fill = dyn_cast<linalg::FillOp>(op);
  if (!fill || !fill.hasPureBufferSemantics() || fill.getDpsInits()[0] != alloc)
    return nullptr;
  return fill;
}

static bool raiseLoadBuffer(RewriterBase &rewriter, memref::AllocOp alloc) {
  MemRefType ty = alloc.getType();
  if (!ty.hasStaticShape() || !ty.getLayout().isIdentity())
    return false;
  Block *block = alloc->getBlock();

  struct Box {
    memref::CopyOp copy;
    memref::SubViewOp view; // null when the copy writes the whole buffer
  };
  linalg::FillOp fill;
  Operation *fillRoot = nullptr; // the fill, or the scf.if around it
  SmallVector<Box> boxes;
  bufferization::ToTensorOp read;
  SmallVector<memref::DeallocOp> deallocs;

  for (OpOperand &use : alloc->getUses()) {
    Operation *user = use.getOwner();
    if (auto f = dyn_cast<linalg::FillOp>(user)) {
      Operation *root = f->getParentOp() != alloc->getParentOp() &&
                                isa<scf::IfOp>(f->getParentOp())
                            ? f->getParentOp()
                            : f.getOperation();
      if (fill || !asWholeFill(root, alloc))
        return false;
      fill = f;
      fillRoot = root;
    } else if (auto copy = dyn_cast<memref::CopyOp>(user)) {
      if (copy.getTarget() != alloc.getResult() ||
          copy.getSource() == alloc.getResult())
        return false;
      boxes.push_back({copy, nullptr});
    } else if (auto view = dyn_cast<memref::SubViewOp>(user)) {
      if (!view->hasOneUse())
        return false;
      auto copy = dyn_cast<memref::CopyOp>(*view->user_begin());
      if (!copy || copy.getTarget() != view.getResult() ||
          view.getType().getRank() != ty.getRank() ||
          llvm::any_of(view.getMixedStrides(), [](OpFoldResult s) {
            return getConstantIntValue(s) != 1;
          }))
        return false;
      boxes.push_back({copy, view});
    } else if (auto toTensor = dyn_cast<bufferization::ToTensorOp>(user)) {
      if (read || !toTensor.getRestrict())
        return false;
      read = toTensor;
    } else if (auto dealloc = dyn_cast<memref::DeallocOp>(user)) {
      deallocs.push_back(dealloc);
    } else {
      return false;
    }
  }
  if (!read || boxes.empty() || read->getBlock() != block)
    return false;
  // Every write runs once, in the buffer's block, before the read; the fill
  // (or the scf.if around it) comes before every copy.
  auto before = [&](Operation *op) {
    return op->getBlock() == block && op->isBeforeInBlock(read);
  };
  if ((fillRoot && !before(fillRoot)) ||
      llvm::any_of(boxes,
                   [&](const Box &b) {
                     return !before(b.copy) ||
                            (b.view && b.view->getBlock() != block) ||
                            (fillRoot && b.copy->isBeforeInBlock(fillRoot));
                   }) ||
      llvm::any_of(deallocs, [&](memref::DeallocOp d) {
        Operation *a = block->findAncestorOpInBlock(*d);
        return !a || a->isBeforeInBlock(read);
      }))
    return false;
  // Insert the boxes in program order, so a later box overwrites an earlier
  // one.
  llvm::sort(boxes, [&](const Box &a, const Box &b) {
    return a.copy->isBeforeInBlock(b.copy);
  });

  OpBuilder::InsertionGuard guard(rewriter);
  Location loc = read.getLoc();
  // Each box's source is copied where the original copy was, so it is read
  // at the same point; the parts are assembled at the read.
  SmallVector<Value> bufs;
  for (Box &b : boxes) {
    rewriter.setInsertionPoint(b.copy);
    auto viewTy = cast<MemRefType>(b.copy.getTarget().getType());
    SmallVector<Value> dynSizes;
    if (b.view)
      for (OpFoldResult sz : b.view.getMixedSizes())
        if (auto v = dyn_cast<Value>(sz))
          dynSizes.push_back(v);
    auto boxTy =
        MemRefType::get(viewTy.getShape(), ty.getElementType(),
                        MemRefLayoutAttrInterface(), ty.getMemorySpace());
    Value buf = memref::AllocOp::create(rewriter, b.copy.getLoc(), boxTy,
                                        dynSizes, alloc.getAlignmentAttr());
    memref::CopyOp::create(rewriter, b.copy.getLoc(), b.copy.getSource(), buf);
    bufs.push_back(buf);
  }
  rewriter.setInsertionPoint(read);
  Value result = tensor::EmptyOp::create(rewriter, loc, ty.getShape(),
                                         ty.getElementType());
  if (fill)
    result =
        linalg::FillOp::create(rewriter, loc, ValueRange{fill.getInputs()[0]},
                               ValueRange{result})
            .getResult(0);
  for (auto [b, buf] : llvm::zip_equal(boxes, bufs)) {
    SmallVector<OpFoldResult> offsets, sizes, strides;
    if (b.view) {
      offsets = b.view.getMixedOffsets();
      sizes = b.view.getMixedSizes();
      strides = b.view.getMixedStrides();
    } else {
      for (int64_t d : ty.getShape()) {
        offsets.push_back(rewriter.getIndexAttr(0));
        sizes.push_back(rewriter.getIndexAttr(d));
        strides.push_back(rewriter.getIndexAttr(1));
      }
    }
    auto shape = cast<MemRefType>(buf.getType()).getShape();
    Value part = bufferization::ToTensorOp::create(
        rewriter, loc, RankedTensorType::get(shape, ty.getElementType()), buf,
        /*restrict=*/true, /*writable=*/true);
    result = tensor::InsertSliceOp::create(rewriter, loc, part, result, offsets,
                                           sizes, strides);
  }
  rewriter.replaceAllUsesWith(read.getResult(), result);

  rewriter.eraseOp(read);
  for (Box &b : boxes) {
    rewriter.eraseOp(b.copy);
    if (b.view)
      rewriter.eraseOp(b.view);
  }
  if (fillRoot)
    rewriter.eraseOp(fillRoot);
  for (memref::DeallocOp d : deallocs)
    rewriter.eraseOp(d);
  rewriter.eraseOp(alloc);
  return true;
}

DiagnosedSilenceableFailure transform::RaiseLoadBufferToTensorOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {
  SmallVector<Operation *> targets;
  for (Operation *target : state.getPayloadOps(getTarget())) {
    // The target itself stays: the result handle holds it.
    SmallVector<memref::AllocOp> allocs;
    target->walk([&](memref::AllocOp alloc) {
      if (alloc.getOperation() != target)
        allocs.push_back(alloc);
    });
    for (memref::AllocOp alloc : allocs)
      raiseLoadBuffer(rewriter, alloc);
    targets.push_back(target);
  }
  results.set(llvm::cast<OpResult>(getResult()), targets);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// ForwardCopyIntoDestinationOp
//===----------------------------------------------------------------------===//

// Whether an op strictly between `from` and `to`, in their block, or an op
// nested in one, may write memory. Nested ops count even when their parent
// declares no write: a tensor-form linalg.generic can hold a memref.store.
static bool mayWriteBetween(Operation *from, Operation *to) {
  for (Operation *op = from->getNextNode(); op != to; op = op->getNextNode()) {
    bool may = false;
    op->walk([&](Operation *o) {
      if (may)
        return WalkResult::interrupt();
      auto effects = dyn_cast<MemoryEffectOpInterface>(o);
      if (!effects) {
        may = !o->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
        return WalkResult::advance();
      }
      may = effects.hasEffect<MemoryEffects::Write>() ||
            effects.hasEffect<MemoryEffects::Free>();
      return WalkResult::advance();
    });
    if (may)
      return true;
  }
  return false;
}

// The elements [begin, end) of its buffer that `v` covers, when its type, or
// the type of what a memref.cast made it from, gives them statically.
static std::optional<std::pair<int64_t, int64_t>> staticExtent(Value v) {
  while (auto cast = v.getDefiningOp<memref::CastOp>())
    v = cast.getSource();
  auto type = dyn_cast<MemRefType>(v.getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  if (!type || !type.hasStaticShape() ||
      failed(type.getStridesAndOffset(strides, offset)) ||
      ShapedType::isDynamic(offset))
    return std::nullopt;
  int64_t last = offset;
  for (auto [size, stride] : llvm::zip_equal(type.getShape(), strides)) {
    if (ShapedType::isDynamic(stride) || stride < 0 || size == 0)
      return std::nullopt;
    last += (size - 1) * stride;
  }
  return std::make_pair(offset, last + 1);
}

// Whether `op` is a view whose type keeps the offset from its source's start.
static bool isLayoutView(Operation *op) {
  return isa<memref::SubViewOp, memref::ReinterpretCastOp, memref::CastOp,
             memref::ExpandShapeOp, memref::CollapseShapeOp>(op);
}

// The buffer `v` is a view of, through views whose type keeps the offset
// from that buffer's start.
static Value viewedBuffer(Value v) {
  while (Operation *op = v.getDefiningOp()) {
    if (!isLayoutView(op))
      break;
    v = op->getOperand(0);
  }
  return v;
}

// Whether `v` is an argument of a function.
static bool isFuncArg(Value v) {
  auto arg = dyn_cast<BlockArgument>(v);
  return arg && arg.getOwner()->isEntryBlock() &&
         isa<FunctionOpInterface>(arg.getOwner()->getParentOp());
}

// Whether `v` is an argument of a function that marks it `llvm.noalias`.
static bool isNoAliasFuncArg(Value v) {
  if (!isFuncArg(v))
    return false;
  auto arg = cast<BlockArgument>(v);
  return static_cast<bool>(
      cast<FunctionOpInterface>(arg.getOwner()->getParentOp())
          .getArgAttr(arg.getArgNumber(),
                      LLVM::LLVMDialect::getNoAliasAttrName()));
}

// Whether the buffer `root` is one no other buffer may alias: one the function
// allocates (with `alloca`, on its stack too) or an argument it marks
// `llvm.noalias`.
static bool isIdentifiedBufferRoot(Value root, bool alloca = false) {
  Operation *def = root.getDefiningOp();
  return isa_and_present<memref::AllocOp>(def) ||
         (alloca && isa_and_present<memref::AllocaOp>(def)) ||
         isNoAliasFuncArg(root);
}

// Whether `a` and `b` provably do not overlap: different buffers, one of them
// a fresh allocation or a function argument marked `llvm.noalias`; or views
// of one buffer whose elements, as their types give them, do not meet.
static bool provablyDisjoint(Value a, Value b) {
  if (viewedBuffer(a) == viewedBuffer(b)) {
    auto ea = staticExtent(a), eb = staticExtent(b);
    return ea && eb && (ea->second <= eb->first || eb->second <= ea->first);
  }
  auto distinct = [](Value v) {
    return isIdentifiedBufferRoot(xilinx::air::resolveBufferRoot(v),
                                  /*alloca=*/true);
  };
  return xilinx::air::resolveBufferRoot(a) !=
             xilinx::air::resolveBufferRoot(b) &&
         (distinct(a) || distinct(b));
}

namespace {
// A buffer that carries a copy: a `memref.alloc` filled by one `memref.copy`
// and read by one `bufferization.to_tensor` after it in its block, and
// otherwise only deallocated.
struct CopiedBuffer {
  memref::AllocOp alloc;
  memref::CopyOp fill;
  bufferization::ToTensorOp read;
  SmallVector<Operation *> deallocs;
};

static bool mayWriteBetween(Operation *from, Operation *to, Value root,
                            vector::TransferReadOp rd = nullptr);
static bool mayAccessBetween(Operation *from, Operation *to, Value root,
                             vector::TransferReadOp rd, bool reads);
static Value memrefRoot(Value v);
static bool mayAlias(Value a, Value b);
} // namespace

static std::optional<CopiedBuffer> matchCopiedBuffer(memref::AllocOp alloc) {
  CopiedBuffer b{alloc, nullptr, nullptr, {}};
  for (Operation *user : alloc->getUsers()) {
    auto copy = dyn_cast<memref::CopyOp>(user);
    auto read = dyn_cast<bufferization::ToTensorOp>(user);
    if (isa<memref::DeallocOp>(user))
      b.deallocs.push_back(user);
    else if (copy && copy.getTarget() == alloc.getResult() && !b.fill)
      b.fill = copy;
    else if (read && !b.read)
      b.read = read;
    else
      return std::nullopt;
  }
  if (!b.fill || !b.read || b.fill->getBlock() != b.read->getBlock() ||
      !b.fill->isBeforeInBlock(b.read))
    return std::nullopt;
  return b;
}

static void eraseCopiedBuffer(RewriterBase &rewriter, CopiedBuffer &b) {
  rewriter.eraseOp(b.fill);
  for (Operation *dealloc : b.deallocs)
    rewriter.eraseOp(dealloc);
  rewriter.eraseOp(b.alloc);
}

// Rewrites `memref.copy %src, %buf`, `%t = bufferization.to_tensor %buf` and
// `bufferization.materialize_in_destination %t in %dest` as
// `memref.copy %src, %dest`; see ForwardCopyIntoDestinationOp.
static bool forwardCopyIntoDestination(RewriterBase &rewriter,
                                       CopiedBuffer &b) {
  if (!b.read->hasOneUse())
    return false;
  auto store = dyn_cast<bufferization::MaterializeInDestinationOp>(
      *b.read->user_begin());
  if (!store || !isa<MemRefType>(store.getDest().getType()) ||
      store->getBlock() != b.read->getBlock() ||
      !b.read->isBeforeInBlock(store))
    return false;
  if (mayWriteBetween(b.fill, store))
    return false;
  // The buffer kept the source as it was; a copy between overlapping memory
  // is undefined.
  if (!provablyDisjoint(b.fill.getSource(), store.getDest()))
    return false;

  rewriter.setInsertionPoint(store);
  memref::CopyOp::create(rewriter, store.getLoc(), b.fill.getSource(),
                         store.getDest());
  rewriter.eraseOp(store);
  rewriter.eraseOp(b.read);
  eraseCopiedBuffer(rewriter, b);
  return true;
}

namespace {
static Value memrefRoot(Value v);
static bool mayAlias(Value a, Value b);
} // namespace

// Each use of the tensor `t`, and of the tensors made from it through the
// ops that may alias it, with its ancestor in `block`: `fn(use, ancestor)`.
// False where a use is outside `block`, in an asynchronous op or a
// terminator, or makes a tensor or memref the walk cannot follow, or where
// `fn` returns false.
static bool
forEachTensorUse(Value t, Block *block,
                 llvm::function_ref<bool(OpOperand &, Operation *)> fn) {
  bufferization::BufferizationOptions options;
  bufferization::AnalysisState state(options);
  SmallVector<Value> work{t};
  DenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (user->hasTrait<OpTrait::IsTerminator>())
        return false;
      Operation *at = block->findAncestorOpInBlock(*user);
      if (!at || isa<xilinx::air::AsyncOpInterface>(at) || !fn(use, at))
        return false;
      if (auto op = dyn_cast<bufferization::BufferizableOpInterface>(user)) {
        for (bufferization::AliasingValue a : op.getAliasingValues(use, state))
          work.push_back(a.value);
      } else if (llvm::any_of(user->getResultTypes(),
                              llvm::IsaPred<TensorType, BaseMemRefType>)) {
        return false;
      }
    }
  }
  return true;
}

// The `bufferization.to_tensor` ops of the buffer `root` or of a view of it.
static SmallVector<bufferization::ToTensorOp> tensorsOf(Value root) {
  llvm::SmallDenseSet<Value> aliases;
  xilinx::air::collectBufferAliases(root, aliases);
  SmallVector<bufferization::ToTensorOp> tensors;
  for (Value v : aliases)
    for (Operation *user : v.getUsers())
      if (auto t = dyn_cast<bufferization::ToTensorOp>(user))
        tensors.push_back(t);
  return tensors;
}

// Rewrites `memref.copy %src, %buf` and `bufferization.to_tensor %buf
// restrict` as `bufferization.to_tensor %src restrict`, where `%src` is a
// view of a buffer allocated in the function or of a `llvm.noalias` argument
// of the function, or, with `arguments`, of any function argument; see
// ForwardCopyIntoDestinationOp.
static bool readInPlace(RewriterBase &rewriter, CopiedBuffer &b,
                        bool arguments) {
  if (!b.read.getRestrict())
    return false;
  Value source = b.fill.getSource();
  Value root = memref::skipViewLikeOps(cast<MemrefValue>(source));
  auto arg = dyn_cast<BlockArgument>(root);
  bool isArg = isFuncArg(root);
  if (!isIdentifiedBufferRoot(root) && !(arguments && isArg))
    return false;
  // A writable tensor of the source buffer, or of a view of it, may be
  // written by tensor ops, which show no memref effect: then the buffer may
  // change after the copy.
  if (llvm::any_of(tensorsOf(root),
                   [](bufferization::ToTensorOp t) { return t.getWritable(); }))
    return false;
  // The same holds for a writable tensor of another argument that may alias
  // the source. Two arguments are assumed to alias unless one of them is
  // marked `llvm.noalias`.
  if (isArg) {
    WalkResult w =
        arg.getOwner()->getParentOp()->walk([&](bufferization::ToTensorOp t) {
          if (t.getWritable() && mayAlias(memrefRoot(t.getBuffer()), root))
            return WalkResult::interrupt();
          return WalkResult::advance();
        });
    if (w.wasInterrupted())
      return false;
  }
  // The readers, through the values that alias the tensor, and the last of
  // them. A reader inside an asynchronous op may still read after the op.
  Operation *last = b.read;
  if (!forEachTensorUse(b.read.getResult(), b.fill->getBlock(),
                        [&](OpOperand &, Operation *at) {
                          if (last->isBeforeInBlock(at))
                            last = at;
                          return true;
                        }))
    return false;
  if (mayWriteBetween(b.fill->getNextNode(), last->getNextNode(), root))
    return false;
  rewriter.setInsertionPoint(b.read);
  rewriter.replaceOpWithNewOp<bufferization::ToTensorOp>(
      b.read, b.read.getType(), source, /*restrict=*/true, /*writable=*/false);
  eraseCopiedBuffer(rewriter, b);
  return true;
}

// Whether a `writable` tensor of the buffer `root` (or of a view of it)
// other than `except`, not `restrict` and not provably disjoint from `source`,
// may be
// written by tensor ops, which show no memref effect, between `from` and
// `to`, ops of one block: one made before `to` whose tensors are used after
// `from`, or one not seen in that block.
static bool writableTensorBetween(Value root, Value source, Operation *from,
                                  Operation *to, Operation *except) {
  Block *block = from->getBlock();
  for (bufferization::ToTensorOp t : tensorsOf(root)) {
    // (a `restrict` one promises no other tensor aliases its buffer; one of
    // elements `source` does not have cannot interfere either)
    if (!t.getWritable() || t.getRestrict() || t == except ||
        provablyDisjoint(t.getBuffer(), source))
      continue;
    Operation *at = block->findAncestorOpInBlock(*t);
    if (!at)
      return true;
    // made before `to`, and in use after `from` (or where it cannot be told)
    bool usedAfter =
        !forEachTensorUse(t.getResult(), block, [&](OpOperand &, Operation *u) {
          return u->isBeforeInBlock(from);
        });
    if (!to->isBeforeInBlock(at) && usedAfter)
      return true;
  }
  return false;
}

// Whether the tensors made from `read`, a tensor of `source`'s data, through
// the ops that may write its buffer in place, end in one
// `bufferization.materialize_in_destination` back into `source`, which may be
// updated in place: `source` is a view of a buffer the function allocates or
// of a `llvm.noalias` argument, and from `from` to that store nothing else
// reads or writes the buffer (in place, the tensor ops' writes would show
// early).
static bool storedBackInPlace(bufferization::ToTensorOp read, Value source,
                              Operation *from) {
  Value root = memref::skipViewLikeOps(cast<MemrefValue>(source));
  if (!isIdentifiedBufferRoot(root))
    return false;
  Block *block = from->getBlock();
  bufferization::MaterializeInDestinationOp store;
  bool ok = forEachTensorUse(
      read.getResult(), block, [&](OpOperand &use, Operation *) {
        auto m =
            dyn_cast<bufferization::MaterializeInDestinationOp>(use.getOwner());
        if (!m)
          return true;
        // (the same memref, maybe through a memref.cast)
        if (store || &use != &m.getSourceMutable() ||
            !memref::isSameViewOrTrivialAlias(cast<MemrefValue>(m.getDest()),
                                              cast<MemrefValue>(source)))
          return false;
        store = m;
        return true;
      });
  if (!ok || !store || store->getBlock() != block ||
      !from->isBeforeInBlock(store))
    return false;
  return !mayAccessBetween(from->getNextNode(), store, root, nullptr,
                           /*reads=*/true) &&
         !writableTensorBetween(root, source, from, store, read);
}

// Rewrites `memref.copy %src, %buf` and `%t = bufferization.to_tensor %buf
// restrict writable`, when a tensor made from %t is stored back into %src
// (storedBackInPlace), as `%t = bufferization.to_tensor %src restrict
// writable`; see ForwardCopyIntoDestinationOp.
static bool updateInPlace(RewriterBase &rewriter, CopiedBuffer &b) {
  if (!b.read.getRestrict() || !b.read.getWritable() ||
      !storedBackInPlace(b.read, b.fill.getSource(), b.fill))
    return false;
  rewriter.setInsertionPoint(b.read);
  rewriter.replaceOpWithNewOp<bufferization::ToTensorOp>(
      b.read, b.read.getType(), b.fill.getSource(), /*restrict=*/true,
      /*writable=*/true);
  eraseCopiedBuffer(rewriter, b);
  return true;
}

// Makes `%t = bufferization.to_tensor %src restrict`, a read in place, also
// `writable` when a tensor made from %t is stored back into %src
// (storedBackInPlace); see ForwardCopyIntoDestinationOp.
static bool updateReadInPlace(RewriterBase &rewriter,
                              bufferization::ToTensorOp read) {
  if (!read.getRestrict() || read.getWritable() ||
      !isa<BaseMemRefType>(read.getBuffer().getType()) ||
      !storedBackInPlace(read, read.getBuffer(), read))
    return false;
  rewriter.modifyOpInPlace(read, [&] { read.setWritable(true); });
  return true;
}

LogicalResult transform::ForwardCopyIntoDestinationOp::verify() {
  if (getArguments() && !getReadInPlace())
    return emitOpError("`arguments` needs `read_in_place`");
  return success();
}

DiagnosedSilenceableFailure transform::ForwardCopyIntoDestinationOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {
  SmallVector<Operation *> targets;
  for (Operation *target : state.getPayloadOps(getTarget())) {
    // The target itself stays: the result handle holds it.
    SmallVector<memref::AllocOp> allocs;
    target->walk([&](memref::AllocOp alloc) {
      if (alloc.getOperation() != target)
        allocs.push_back(alloc);
    });
    for (memref::AllocOp alloc : allocs)
      if (std::optional<CopiedBuffer> b = matchCopiedBuffer(alloc))
        if (!forwardCopyIntoDestination(rewriter, *b) && getReadInPlace() &&
            !readInPlace(rewriter, *b, getArguments()))
          updateInPlace(rewriter, *b);
    if (getReadInPlace()) {
      SmallVector<bufferization::ToTensorOp> reads;
      target->walk([&](bufferization::ToTensorOp r) { reads.push_back(r); });
      for (bufferization::ToTensorOp r : reads)
        updateReadInPlace(rewriter, r);
    }
    targets.push_back(target);
  }
  results.set(llvm::cast<OpResult>(getResult()), targets);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// RestrictStoresOp
//===----------------------------------------------------------------------===//

// Returns true if no op in the function of `store`, other than `store` and
// view-like ops, uses a memref that may alias the destination of `store`.
static bool storeIsSoleAccess(bufferization::MaterializeInDestinationOp store) {
  Value root = memrefRoot(store.getDest());
  bool isArg = isFuncArg(root);
  if (!isArg && !root.getDefiningOp<memref::AllocOp>())
    return false;
  auto fn = store->getParentOfType<FunctionOpInterface>();
  if (!fn)
    return false;
  WalkResult w = fn->walk([&](Operation *op) {
    if (op == store.getOperation() || isa<ViewLikeOpInterface>(op))
      return WalkResult::advance();
    for (Value v : op->getOperands())
      if (isa<BaseMemRefType>(v.getType()) && mayAlias(memrefRoot(v), root))
        return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return !w.wasInterrupted();
}

DiagnosedSilenceableFailure
transform::RestrictStoresOp::apply(transform::TransformRewriter &rewriter,
                                   transform::TransformResults &results,
                                   transform::TransformState &state) {
  SmallVector<Operation *> targets;
  for (Operation *target : state.getPayloadOps(getTarget())) {
    target->walk([&](bufferization::MaterializeInDestinationOp store) {
      auto type = dyn_cast<ShapedType>(store.getSource().getType());
      if (getMinElements() &&
          (!type || !type.hasStaticShape() ||
           type.getNumElements() < (int64_t)*getMinElements()))
        return;
      if (!store.getRestrict() &&
          isa<BaseMemRefType>(store.getDest().getType()) &&
          storeIsSoleAccess(store))
        rewriter.modifyOpInPlace(store, [&] { store.setRestrict(true); });
    });
    targets.push_back(target);
  }
  results.set(llvm::cast<OpResult>(getResult()), targets);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// CopyLoadedStoresOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::CopyLoadedStoresOp::apply(transform::TransformRewriter &rewriter,
                                     transform::TransformResults &results,
                                     transform::TransformState &state) {
  SmallVector<Operation *> targets;
  for (Operation *target : state.getPayloadOps(getTarget())) {
    SmallVector<bufferization::MaterializeInDestinationOp> stores;
    target->walk([&](bufferization::MaterializeInDestinationOp store) {
      // The copy's init is a tensor.empty, which needs a static shape.
      if (store.getSource().getDefiningOp<bufferization::ToTensorOp>() &&
          cast<RankedTensorType>(store.getSource().getType()).hasStaticShape())
        stores.push_back(store);
    });
    for (auto store : stores) {
      Value src = store.getSource();
      auto type = cast<RankedTensorType>(src.getType());
      rewriter.setInsertionPoint(store);
      Value empty = tensor::EmptyOp::create(
          rewriter, store.getLoc(), type.getShape(), type.getElementType());
      Value copy = linalg::CopyOp::create(rewriter, store.getLoc(), src, empty)
                       .getResult(0);
      // Clear `restrict`: otherwise empty tensor elimination would replace
      // the copy's init with the destination, which turns the copy back into
      // a memory-to-memory copy.
      rewriter.modifyOpInPlace(store, [&] {
        store.getSourceMutable().assign(copy);
        store.setRestrict(false);
      });
    }
    targets.push_back(target);
  }
  results.set(llvm::cast<OpResult>(getResult()), targets);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// RefillTensorCopiesOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::RefillTensorCopiesOp::apply(transform::TransformRewriter &rewriter,
                                       transform::TransformResults &results,
                                       transform::TransformState &state) {
  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));
  for (Operation *target : targets) {
    SmallVector<bufferization::AllocTensorOp> copies;
    target->walk([&](bufferization::AllocTensorOp a) {
      // The target itself stays, so that the returned handle remains valid.
      if (a.getOperation() == target || !a.getCopy() || a.getMemorySpace() ||
          a.getSizeHint())
        return;
      auto fill = a.getCopy().getDefiningOp<linalg::FillOp>();
      if (!fill || !fill.hasPureTensorSemantics() ||
          !fill.getOutputs()[0].getDefiningOp<tensor::EmptyOp>())
        return;
      copies.push_back(a);
    });
    for (bufferization::AllocTensorOp a : copies) {
      auto fill = a.getCopy().getDefiningOp<linalg::FillOp>();
      auto empty = fill.getOutputs()[0].getDefiningOp<tensor::EmptyOp>();
      rewriter.setInsertionPoint(a);
      // A clone keeps the dynamic sizes and the encoding of the original.
      Operation *e = rewriter.clone(*empty);
      auto nf = linalg::FillOp::create(rewriter, a.getLoc(), fill.getInputs(),
                                       e->getResults());
      rewriter.replaceOp(a, nf.getResults());
    }
  }
  results.set(llvm::cast<OpResult>(getResult()), targets);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// NarrowBufferOp
//===----------------------------------------------------------------------===//

static bool isNarrowableView(Operation *op) {
  return isa<memref::CollapseShapeOp, memref::ExpandShapeOp, memref::SubViewOp,
             memref::ReinterpretCastOp, memref::CastOp>(op);
}

/// Returns the padding for the narrowed copy of `rd`. An in-bounds read never
/// uses its padding, so any value of `narrow` will do: zero, or one if
/// `narrow` has no zero. Otherwise it is the constant padding of `rd`
/// converted to `narrow`, or std::nullopt if that padding is not a constant or
/// `narrow` cannot represent it exactly.
static std::optional<APFloat> getNarrowPadding(vector::TransferReadOp rd,
                                               FloatType narrow) {
  const llvm::fltSemantics &sem = narrow.getFloatSemantics();
  if (llvm::all_of(rd.getInBoundsValues(), [](bool b) { return b; })) {
    if (APFloat::semanticsHasZero(sem))
      return APFloat::getZero(sem);
    APFloat one(1.0);
    bool losesInfo = false;
    one.convert(sem, APFloat::rmNearestTiesToEven, &losesInfo);
    return one;
  }
  APFloat pad(0.0);
  if (!matchPattern(rd.getPadding(), m_ConstantFloat(&pad)))
    return std::nullopt;
  bool losesInfo = false;
  pad.convert(sem, APFloat::rmNearestTiesToEven, &losesInfo);
  if (losesInfo)
    return std::nullopt;
  return pad;
}

/// Returns true if `op` has a mask operand or is nested in a vector.mask.
static bool isMaskedTransfer(VectorTransferOpInterface op) {
  return op.getMask() || isa<vector::MaskingOpInterface>(op->getParentOp());
}

/// Returns the first user of `v`, directly or through views, that
/// NarrowBufferOp cannot rewrite, or nullptr if there is none.
static Operation *findUnnarrowableUser(Value v, FloatType narrow) {
  for (OpOperand &use : v.getUses()) {
    Operation *u = use.getOwner();
    if (isa<memref::DeallocOp>(u))
      continue;
    if (auto rd = dyn_cast<vector::TransferReadOp>(u)) {
      if (rd.getBase() == v && !isMaskedTransfer(rd) &&
          getNarrowPadding(rd, narrow))
        continue;
      return u;
    }
    if (auto wr = dyn_cast<vector::TransferWriteOp>(u)) {
      if (wr.getBase() == v && wr.getValueToStore() != v &&
          !isMaskedTransfer(wr))
        continue;
      return u;
    }
    if (isNarrowableView(u) && u->getOperand(0) == v) {
      if (Operation *bad = findUnnarrowableUser(u->getResult(0), narrow))
        return bad;
      continue;
    }
    return u;
  }
  return nullptr;
}

/// Rewrites the users of `oldV` to use `newV`, whose element type is `narrow`.
static void narrowUsers(RewriterBase &rewriter, Value oldV, Value newV,
                        FloatType narrow) {
  for (OpOperand &use : llvm::make_early_inc_range(oldV.getUses())) {
    Operation *u = use.getOwner();
    Location loc = u->getLoc();
    rewriter.setInsertionPoint(u);
    if (isa<memref::DeallocOp>(u)) {
      rewriter.modifyOpInPlace(u, [&] { use.set(newV); });
    } else if (auto rd = dyn_cast<vector::TransferReadOp>(u)) {
      VectorType vt = rd.getVectorType();
      Value pad = arith::ConstantOp::create(
          rewriter, loc, narrow,
          FloatAttr::get(narrow, *getNarrowPadding(rd, narrow)));
      auto nrd = cast<vector::TransferReadOp>(rewriter.clone(*rd));
      rewriter.modifyOpInPlace(nrd, [&] {
        nrd.getBaseMutable().assign(newV);
        nrd.getPaddingMutable().assign(pad);
        nrd.getResult().setType(vt.clone(narrow));
      });
      rewriter.replaceOpWithNewOp<arith::ExtFOp>(rd, vt, nrd.getResult());
    } else if (auto wr = dyn_cast<vector::TransferWriteOp>(u)) {
      VectorType vt = cast<VectorType>(wr.getValueToStore().getType());
      Value t = arith::TruncFOp::create(rewriter, loc, vt.clone(narrow),
                                        wr.getValueToStore());
      rewriter.modifyOpInPlace(wr, [&] {
        wr.getBaseMutable().assign(newV);
        wr.getValueToStoreMutable().assign(t);
      });
    } else {
      // A view, as checked by findUnnarrowableUser: recreate it on the narrow
      // buffer and rewrite its users.
      IRMapping map;
      map.map(oldV, newV);
      Operation *nv = rewriter.clone(*u, map);
      auto rt = cast<MemRefType>(u->getResult(0).getType());
      nv->getResult(0).setType(rt.clone(narrow));
      narrowUsers(rewriter, u->getResult(0), nv->getResult(0), narrow);
      rewriter.eraseOp(u);
    }
  }
}

DiagnosedSilenceableFailure
transform::NarrowBufferOp::apply(transform::TransformRewriter &rewriter,
                                 transform::TransformResults &results,
                                 transform::TransformState &state) {
  auto narrow = dyn_cast<FloatType>(getElemType());
  if (!narrow)
    return emitDefiniteFailure() << "elem_type must be a float type";
  SmallVector<memref::AllocOp> allocs;
  for (Operation *op : state.getPayloadOps(getTarget())) {
    auto a = dyn_cast<memref::AllocOp>(op);
    if (!a)
      return emitDefiniteFailure() << "expects memref.alloc targets";
    auto ft = dyn_cast<FloatType>(a.getType().getElementType());
    if (!ft || ft.getWidth() <= narrow.getWidth())
      return emitDefiniteFailure()
             << "target is not a float buffer wider than " << narrow;
    if (Operation *bad = findUnnarrowableUser(a.getResult(), narrow)) {
      DiagnosedDefiniteFailure d = emitDefiniteFailure()
                                   << "cannot narrow a user of the buffer";
      d.attachNote(bad->getLoc()) << "this user: " << *bad;
      return d;
    }
    allocs.push_back(a);
  }
  SmallVector<Operation *> out;
  for (memref::AllocOp a : allocs) {
    rewriter.setInsertionPoint(a);
    auto na = cast<memref::AllocOp>(rewriter.clone(*a));
    na.getResult().setType(cast<MemRefType>(a.getType().clone(narrow)));
    narrowUsers(rewriter, a.getResult(), na.getResult(), narrow);
    rewriter.eraseOp(a);
    out.push_back(na);
  }
  results.set(llvm::cast<OpResult>(getResult()), out);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// FoldExtractSliceOfInsertSliceOp
//===----------------------------------------------------------------------===//

namespace {
struct FoldExtractSliceOfInsertSlice
    : public OpRewritePattern<tensor::ExtractSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ExtractSliceOp extract,
                                PatternRewriter &rewriter) const override {
    auto insert = extract.getSource().getDefiningOp<tensor::InsertSliceOp>();
    if (!insert)
      return failure();
    // The same box read back with the source's type is folded by
    // tensor.extract_slice's own folder.
    if (extract.getType() == insert.getSourceType() &&
        extract.isSameAs(insert,
                         [](OpFoldResult a, OpFoldResult b) { return a == b; }))
      return failure();
    // Disjoint boxes, possibly at offsets that are only bounded: the extract
    // reads the insert's destination.
    FailureOr<bool> overlap = ValueBoundsConstraintSet::areOverlappingSlices(
        extract.getContext(), HyperrectangularSlice(extract),
        HyperrectangularSlice(insert));
    if (succeeded(overlap) && !*overlap) {
      rewriter.modifyOpInPlace(extract, [&] {
        extract.getSourceMutable().assign(insert.getDest());
      });
      return success();
    }
    // Per dim, the range [lo, hi) the slice can cover. A non-constant offset
    // must be bounded (a forall induction variable, say); the range is then
    // the union of the positions the slice can take.
    auto box = [](ArrayRef<OpFoldResult> offs, ArrayRef<OpFoldResult> sizes,
                  ArrayRef<OpFoldResult> strides)
        -> std::optional<SmallVector<std::pair<int64_t, int64_t>>> {
      SmallVector<std::pair<int64_t, int64_t>> b;
      for (auto [o, sz, st] : llvm::zip(offs, sizes, strides)) {
        auto sc = getConstantIntValue(sz), tc = getConstantIntValue(st);
        if (!sc || !tc || *tc != 1)
          return std::nullopt;
        int64_t lo, hi;
        if (auto c = getConstantIntValue(o)) {
          lo = hi = *c;
        } else {
          FailureOr<int64_t> l = ValueBoundsConstraintSet::computeConstantBound(
              presburger::BoundType::LB, {o, std::nullopt});
          FailureOr<int64_t> u = ValueBoundsConstraintSet::computeConstantBound(
              presburger::BoundType::UB, {o, std::nullopt},
              /*stopCondition=*/nullptr, ValueBoundsOptions{/*closedUB=*/true});
          if (failed(l) || failed(u))
            return std::nullopt;
          lo = *l;
          hi = *u;
        }
        b.push_back({lo, hi + *sc});
      }
      return b;
    };
    auto e = box(extract.getMixedOffsets(), extract.getMixedSizes(),
                 extract.getMixedStrides());
    auto i = box(insert.getMixedOffsets(), insert.getMixedSizes(),
                 insert.getMixedStrides());
    if (!e || !i || e->size() != i->size())
      return failure();
    bool inside = true;
    for (auto [eb, ib] : llvm::zip(*e, *i))
      if (eb.first < ib.first || eb.second > ib.second)
        inside = false;
    if (!inside)
      return failure();
    // The insert's offsets must be constants: with a bounded offset the range
    // is a union of positions, not where the source is.
    if (!llvm::all_of(insert.getMixedOffsets(), [](OpFoldResult o) {
          return getConstantIntValue(o).has_value();
        }))
      return failure();
    // A rank-reducing insert drops unit dims that the extract keeps at size
    // 1, so the slice of the source is expanded back to the extract's rank.
    // An extract that drops dims as well is left alone.
    llvm::SmallBitVector dropped = insert.getDroppedDims();
    auto rt = extract.getType();
    if (dropped.any() &&
        (rt.getRank() != extract.getSourceType().getRank() || dropped.all()))
      return failure();
    SmallVector<OpFoldResult> offs, sizes, strides;
    for (auto [d, eo, ib] : llvm::enumerate(extract.getMixedOffsets(), *i)) {
      if (dropped.test(d))
        continue;
      AffineExpr d0 = rewriter.getAffineDimExpr(0);
      offs.push_back(affine::makeComposedFoldedAffineApply(
          rewriter, extract.getLoc(), d0 - ib.first, {eo}));
      sizes.push_back(extract.getMixedSizes()[d]);
      strides.push_back(extract.getMixedStrides()[d]);
    }
    if (dropped.none()) {
      rewriter.replaceOpWithNewOp<tensor::ExtractSliceOp>(
          extract, extract.getType(), insert.getSource(), offs, sizes, strides);
      return success();
    }
    // Each kept dim is grouped with the dropped unit dims before it; trailing
    // dropped dims join the last group.
    SmallVector<ReassociationIndices> groups;
    ReassociationIndices cur;
    for (int64_t d = 0; d < rt.getRank(); ++d) {
      cur.push_back(d);
      if (!dropped.test(d)) {
        groups.push_back(cur);
        cur.clear();
      }
    }
    groups.back().append(cur.begin(), cur.end());
    SmallVector<int64_t> shape;
    for (int64_t d = 0; d < rt.getRank(); ++d)
      if (!dropped.test(d))
        shape.push_back(rt.getDimSize(d));
    auto part = tensor::ExtractSliceOp::create(
        rewriter, extract.getLoc(),
        RankedTensorType::get(shape, rt.getElementType()), insert.getSource(),
        offs, sizes, strides);
    rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(extract, rt, part,
                                                       groups);
    return success();
  }
};

// insert(x at S, insert(y at T, insert(w at S, z))) with S and T disjoint
// boxes overwrites w, so it is insert(y at T, insert(x at S, z)). A value
// assembled from disjoint parts that are each written more than once then
// writes each part once.
struct DropInsertOverwrittenPastDisjointInsert
    : public OpRewritePattern<tensor::InsertSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::InsertSliceOp outer,
                                PatternRewriter &rewriter) const override {
    auto mid = outer.getDest().getDefiningOp<tensor::InsertSliceOp>();
    if (!mid || !mid->hasOneUse())
      return failure();
    auto inner = mid.getDest().getDefiningOp<tensor::InsertSliceOp>();
    if (!inner || !inner->hasOneUse())
      return failure();
    MLIRContext *ctx = outer.getContext();
    HyperrectangularSlice s(outer), t(mid), w(inner);
    FailureOr<bool> same =
        ValueBoundsConstraintSet::areEquivalentSlices(ctx, s, w);
    FailureOr<bool> overlap =
        ValueBoundsConstraintSet::areOverlappingSlices(ctx, s, t);
    if (failed(same) || !*same || failed(overlap) || *overlap)
      return failure();
    auto x = tensor::InsertSliceOp::create(
        rewriter, outer.getLoc(), outer.getSource(), inner.getDest(),
        outer.getMixedOffsets(), outer.getMixedSizes(),
        outer.getMixedStrides());
    rewriter.replaceOpWithNewOp<tensor::InsertSliceOp>(
        outer, mid.getSource(), x.getResult(), mid.getMixedOffsets(),
        mid.getMixedSizes(), mid.getMixedStrides());
    return success();
  }
};

// A slice of a tensor.expand_shape that only adds unit dims (each group is
// one source dim plus unit dims the slice keeps at offset 0 or drops) reads
// the source directly.
struct FoldExtractSliceOfUnitExpand
    : public OpRewritePattern<tensor::ExtractSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ExtractSliceOp extract,
                                PatternRewriter &rewriter) const override {
    auto expand = extract.getSource().getDefiningOp<tensor::ExpandShapeOp>();
    if (!expand || !extract.hasUnitStride())
      return failure();
    auto outType = expand.getResultType();
    auto srcType = expand.getSrcType();
    SmallVector<OpFoldResult> offs, sizes, strides;
    for (auto [g, group] : llvm::enumerate(expand.getReassociationIndices())) {
      std::optional<int64_t> kept;
      for (int64_t d : group) {
        if (outType.getDimSize(d) != 1) {
          if (kept)
            return failure();
          kept = d;
          continue;
        }
        if (!isConstantIntValue(extract.getMixedOffsets()[d], 0))
          return failure();
      }
      if (!kept) {
        // A group of only unit dims: the source dim has size 1.
        if (srcType.getDimSize(g) != 1)
          return failure();
        offs.push_back(rewriter.getIndexAttr(0));
        sizes.push_back(rewriter.getIndexAttr(1));
      } else {
        offs.push_back(extract.getMixedOffsets()[*kept]);
        sizes.push_back(extract.getMixedSizes()[*kept]);
      }
      strides.push_back(rewriter.getIndexAttr(1));
    }
    SmallVector<int64_t> staticSizes;
    for (OpFoldResult sz : sizes) {
      auto c = getConstantIntValue(sz);
      staticSizes.push_back(c ? *c : ShapedType::kDynamic);
    }
    // The new slice drops the source dims of size 1 that the old one drops,
    // including those of all-unit groups; its type must be the old result
    // type.
    auto full = RankedTensorType::get(staticSizes, srcType.getElementType());
    if (!full.hasStaticShape() || !extract.getType().hasStaticShape() ||
        full.getNumElements() != extract.getType().getNumElements())
      return failure();
    SmallVector<int64_t> nonUnitFull, nonUnitRes;
    for (int64_t v : full.getShape())
      if (v != 1)
        nonUnitFull.push_back(v);
    for (int64_t v : extract.getType().getShape())
      if (v != 1)
        nonUnitRes.push_back(v);
    if (nonUnitFull != nonUnitRes ||
        extract.getType().getRank() > full.getRank())
      return failure();
    // Reshape back to the old result's unit dims.
    std::optional<SmallVector<ReassociationIndices>> reassoc;
    if (full != extract.getType()) {
      reassoc = getReassociationIndicesForReshape(full, extract.getType());
      if (!reassoc)
        return failure();
    }
    auto direct =
        tensor::ExtractSliceOp::create(rewriter, extract.getLoc(), full,
                                       expand.getSrc(), offs, sizes, strides);
    if (!reassoc) {
      rewriter.replaceOp(extract, direct.getResult());
      return success();
    }
    if (full.getRank() > extract.getType().getRank())
      rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(
          extract, extract.getType(), direct.getResult(), *reassoc);
    else
      rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
          extract, extract.getType(), direct.getResult(), *reassoc);
    return success();
  }
};

// In an scf.forall, a slice of a shared output's init that is the tile the
// iteration inserts into that output (its only tensor.parallel_insert_slice
// there) reads the shared output's block argument instead. No other
// iteration writes that tile, so the value is the same; read from the block
// argument, bufferization need not keep a copy of the whole init for it.
struct FoldExtractSliceOfForallInit
    : public OpRewritePattern<tensor::ExtractSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ExtractSliceOp extract,
                                PatternRewriter &rewriter) const override {
    for (auto forall = extract->getParentOfType<scf::ForallOp>(); forall;
         forall = forall->getParentOfType<scf::ForallOp>()) {
      for (auto [init, arg] :
           llvm::zip(forall.getOutputs(), forall.getRegionIterArgs())) {
        if (init != extract.getSource())
          continue;
        SmallVector<Operation *> inserts = forall.getCombiningOps(arg);
        if (inserts.size() != 1)
          continue;
        auto insert = dyn_cast<tensor::ParallelInsertSliceOp>(inserts.front());
        if (!insert ||
            !isEqualConstantIntOrValueArray(extract.getMixedOffsets(),
                                            insert.getMixedOffsets()) ||
            !isEqualConstantIntOrValueArray(extract.getMixedSizes(),
                                            insert.getMixedSizes()) ||
            !isEqualConstantIntOrValueArray(extract.getMixedStrides(),
                                            insert.getMixedStrides()))
          continue;
        Value blockArg = arg;
        rewriter.modifyOpInPlace(
            extract, [&] { extract.getSourceMutable().assign(blockArg); });
        return success();
      }
    }
    return failure();
  }
};
} // namespace

// Applies `patterns` greedily within each payload op of `target`; the result
// handle is the payload ops. The driver over a whole region takes only an op
// isolated from above; within any other op, such as a loop, the patterns are
// applied to the ops it contains, as transform.apply_patterns does.
static DiagnosedSilenceableFailure
applyPatternsToTargets(transform::TransformOpInterface op, Value target,
                       Value result, transform::TransformResults &results,
                       transform::TransformState &state,
                       function_ref<void(RewritePatternSet &)> populate) {
  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(target));
  for (Operation *payload : targets) {
    RewritePatternSet patterns(op->getContext());
    populate(patterns);
    LogicalResult converged = failure();
    if (payload->hasTrait<OpTrait::IsIsolatedFromAbove>()) {
      converged = applyPatternsGreedily(payload, std::move(patterns));
    } else {
      SmallVector<Operation *> nested;
      payload->walk([&](Operation *o) {
        if (o != payload)
          nested.push_back(o);
      });
      // The driver's scope is the closest region holding all of `nested`,
      // which for an op with several regions is the region around it. Keep
      // the rewrite to the ops inside, so an op before the target whose last
      // use was folded away is not erased.
      converged = applyOpPatternsGreedily(
          nested, std::move(patterns),
          GreedyRewriteConfig().setStrictness(
              GreedyRewriteStrictness::ExistingAndNewOps));
    }
    if (failed(converged))
      return emitDefiniteFailure(op) << "patterns did not converge";
  }
  results.set(llvm::cast<OpResult>(result), targets);
  return DiagnosedSilenceableFailure::success();
}

DiagnosedSilenceableFailure transform::FoldExtractSliceOfInsertSliceOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {
  return applyPatternsToTargets(
      *this, getTarget(), getResult(), results, state,
      [](RewritePatternSet &patterns) {
        patterns
            .add<FoldExtractSliceOfInsertSlice,
                 DropInsertOverwrittenPastDisjointInsert,
                 FoldExtractSliceOfUnitExpand, FoldExtractSliceOfForallInit>(
                patterns.getContext());
      });
}

//===----------------------------------------------------------------------===//
// ShareAllocOp
//===----------------------------------------------------------------------===//

// The coarsest shape `fine` that both `a` and `b` are merges of consecutive
// dimensions of, if there is one: each dimension of either must split into
// whole dimensions of the other or of what is left of them. `aGroups` and
// `bGroups` take the dimensions of `fine` that make up each dimension of `a`
// and of `b`.
static bool commonRefinement(ArrayRef<int64_t> a, ArrayRef<int64_t> b,
                             SmallVector<int64_t> &fine,
                             SmallVector<ReassociationIndices> &aGroups,
                             SmallVector<ReassociationIndices> &bGroups) {
  aGroups.assign(a.size(), {});
  bGroups.assign(b.size(), {});
  size_t i = 0, j = 0;
  int64_t x = a.empty() ? 1 : a[0], y = b.empty() ? 1 : b[0];
  auto push = [&](int64_t d, size_t ai, size_t bj) {
    aGroups[ai].push_back(fine.size());
    bGroups[bj].push_back(fine.size());
    fine.push_back(d);
  };
  while (i < a.size() && j < b.size()) {
    if (x == y) {
      push(x, i, j);
      if (++i < a.size())
        x = a[i];
      if (++j < b.size())
        y = b[j];
    } else if (y > 0 && x % y == 0) {
      push(y, i, j);
      x /= y;
      if (++j < b.size())
        y = b[j];
    } else if (x > 0 && y % x == 0) {
      push(x, i, j);
      y /= x;
      if (++i < a.size())
        x = a[i];
    } else {
      return false;
    }
  }
  // Unit dimensions left on one side join the other's last dimension.
  for (; i < a.size(); i++) {
    if (a[i] != 1 || b.empty())
      return false;
    push(1, i, b.size() - 1);
  }
  for (; j < b.size(); j++) {
    if (b[j] != 1 || a.empty())
      return false;
    push(1, a.size() - 1, j);
  }
  return true;
}

//===----------------------------------------------------------------------===//
// ReuseHerdAllocsOp
//===----------------------------------------------------------------------===//

namespace {
// For one use of a buffer: the op containing the use in each block between
// the use and the herd body, innermost block first.
using UseChain = SmallVector<std::pair<Block *, Operation *>>;

// An L1 allocation in a herd, with the use chains of all its uses, the
// buffers that DMAs copy into it from, and whether a DMA copies out of it.
struct HerdAlloc {
  memref::AllocOp alloc;
  SmallVector<UseChain> uses;
  SmallVector<Value> sources;
  bool sent = false;
  // Where, among the L1 buffers DMAs fill in the op of the herd body that
  // holds its first fill, this buffer's first fill comes (in program order);
  // -1 when no DMA fills it.
  int fillOrdinal = -1;
};

// A buffer shared by one or more allocations: the allocations, the use
// chains of each, and the DMA properties that every member has in common.
struct SharedSlot {
  Type type;
  SmallVector<memref::AllocOp> allocs;
  SmallVector<SmallVector<UseChain>> members;
  SmallVector<Value> sources;
  bool sent;
  int fillOrdinal;
};
} // namespace

static FailureOr<memref::AllocOp> shareAllocs(RewriterBase &rewriter,
                                              ArrayRef<memref::AllocOp> allocs,
                                              std::string &why);

static UseChain useChain(Operation *op, Operation *herd) {
  UseChain chain;
  for (Operation *cur = op; cur && cur != herd; cur = cur->getParentOp())
    chain.push_back({cur->getBlock(), cur});
  return chain;
}

// Returns the innermost block that all chains pass through.
static Block *commonBlock(ArrayRef<UseChain> chains) {
  for (auto &entry : chains.front()) {
    Block *block = entry.first;
    if (llvm::all_of(chains.drop_front(), [&](const UseChain &c) {
          return llvm::any_of(c, [&](auto &p) { return p.first == block; });
        }))
      return block;
  }
  return nullptr;
}

// Returns the first and the last op in `block` that contains one of the uses.
static std::pair<Operation *, Operation *> useSpan(ArrayRef<UseChain> chains,
                                                   Block *block) {
  Operation *first = nullptr, *last = nullptr;
  for (const UseChain &c : chains)
    for (auto &[b, op] : c)
      if (b == block) {
        if (!first || op->isBeforeInBlock(first))
          first = op;
        if (!last || last->isBeforeInBlock(op))
          last = op;
        break;
      }
  return {first, last};
}

// Returns the buffer outside `herd` that a DMA reads `v` from. Views are
// looked through, and a herd argument is replaced by the operand it is bound
// to. The resolution stops there: two buffers outside the herd are two
// sources even if they hold parts of the same tensor.
static Value herdDmaSource(Value v, Operation *herd) {
  while (auto view = v.getDefiningOp<ViewLikeOpInterface>())
    v = view.getViewSource();
  if (auto arg = dyn_cast<BlockArgument>(v))
    if (arg.getOwner()->getParentOp() == herd)
      if (Value outer =
              cast<xilinx::air::HerdOp>(herd).getTiedKernelOperand(arg))
        v = outer;
  return v;
}

// Whether `op` runs asynchronously: it returns an async token, so the ops
// after it may run before it completes.
static bool isAsync(Operation *op) {
  auto async = dyn_cast<xilinx::air::AsyncOpInterface>(op);
  return async && async.getAsyncToken();
}

// Collects the uses of `alloc`, including uses through views. Returns
// nullopt if the allocation cannot be shared:
// - it has no uses, or a channel op uses it;
// - it is deallocated through a view;
// and, where the order of the ops in the herd body does not show when it is
// live:
// - an op yields it, or returns a value other than a view that may alias
//   it, so that its uses through that value are not seen;
// - one of its uses is in an asynchronous op, or is one;
// - it is allocated in a parallel loop, where each iteration has its own.
static std::optional<HerdAlloc> herdAlloc(memref::AllocOp alloc,
                                          Operation *herd) {
  for (Operation *p = alloc->getParentOp(); p != herd; p = p->getParentOp())
    if (isa<scf::ParallelOp, scf::ForallOp>(p))
      return std::nullopt;
  HerdAlloc h{alloc, {}, {}, false, -1};
  SmallVector<Value> views{alloc.getResult()};
  DenseSet<Value> viewSet{alloc.getResult()};
  for (size_t i = 0; i < views.size(); i++) {
    for (Operation *user : views[i].getUsers()) {
      if (isa<memref::DeallocOp>(user)) {
        if (i != 0)
          return std::nullopt;
        continue;
      }
      if (isa<xilinx::air::ChannelInterface>(user) ||
          user->hasTrait<OpTrait::IsTerminator>())
        return std::nullopt;
      auto view = dyn_cast<ViewLikeOpInterface>(user);
      if (view && view.getViewSource() == views[i]) {
        for (Value r : user->getResults())
          if (viewSet.insert(r).second)
            views.push_back(r);
      } else if (llvm::any_of(user->getResultTypes(),
                              llvm::IsaPred<BaseMemRefType>)) {
        return std::nullopt;
      }
      UseChain chain = useChain(user, herd);
      if (llvm::any_of(chain, [](auto &p) { return isAsync(p.second); }))
        return std::nullopt;
      h.uses.push_back(std::move(chain));
    }
  }
  for (Value v : views)
    for (Operation *user : v.getUsers()) {
      auto copy = dyn_cast<xilinx::air::MemcpyInterface>(user);
      if (!copy)
        continue;
      Value src = copy.getSrcMemref(), dst = copy.getDstMemref();
      if (src && viewSet.contains(src)) {
        h.sent = true;
      } else if (src && dst && viewSet.contains(dst)) {
        Value root = herdDmaSource(src, herd);
        if (!llvm::is_contained(h.sources, root))
          h.sources.push_back(root);
      }
    }
  if (h.uses.empty())
    return std::nullopt;
  return h;
}

static bool eraseDeallocs(RewriterBase &rewriter, memref::AllocOp alloc) {
  bool any = false;
  for (Operation *user : llvm::make_early_inc_range(alloc->getUsers()))
    if (isa<memref::DeallocOp>(user)) {
      rewriter.eraseOp(user);
      any = true;
    }
  return any;
}

static LogicalResult reuseHerdAllocs(RewriterBase &rewriter,
                                     xilinx::air::HerdOp herd,
                                     std::optional<StringRef> keep,
                                     bool acrossSources, std::string &why) {
  SmallVector<HerdAlloc> allocs;
  herd.walk([&](memref::AllocOp alloc) {
    MemRefType t = alloc.getType();
    if (t.getMemorySpaceAsInt() != (int)xilinx::air::MemorySpace::L1 ||
        !t.hasStaticShape() || !t.getLayout().isIdentity() ||
        t.getRank() == 0 || t.getNumElements() == 0 ||
        !alloc->getOperands().empty() || (keep && alloc->hasAttr(*keep)))
      return;
    if (std::optional<HerdAlloc> h = herdAlloc(alloc, herd))
      allocs.push_back(*h);
  });
  // The order of each buffer's first DMA fill among the fills of L1
  // buffers in the op of the herd body holding it (a loop the herd runs, say).
  {
    DenseMap<Operation *, int> next;
    DenseMap<Operation *, int> ordinalOf;
    Block &top = herd.getBody().front();
    herd.walk<WalkOrder::PreOrder>([&](xilinx::air::MemcpyInterface copy) {
      Value dst = copy.getDstMemref();
      if (!dst)
        return;
      while (auto view = dst.getDefiningOp<ViewLikeOpInterface>())
        dst = view.getViewSource();
      auto alloc = dst.getDefiningOp<memref::AllocOp>();
      if (!alloc || ordinalOf.count(alloc))
        return;
      Operation *phase = top.findAncestorOpInBlock(*copy.getOperation());
      ordinalOf[alloc] = next[phase]++;
    });
    for (HerdAlloc &h : allocs)
      if (auto it = ordinalOf.find(h.alloc); it != ordinalOf.end())
        h.fillOrdinal = it->second;
  }
  auto sameSources = [&](ArrayRef<Value> a, ArrayRef<Value> b) {
    return a.size() == b.size() &&
           llvm::all_of(a, [&](Value v) { return llvm::is_contained(b, v); });
  };
  // With acrossSources, buffers filled from different sources too, when each
  // is the same fill of its own loop (the first, A's block; the second, B's):
  // the caller has those fills, one loop after another, go through one
  // channel in program order. Two fills of one loop (A's and B's) are on two
  // channels, which would each write the buffer when their own locks let
  // them.
  auto shareable = [&](const SharedSlot &s, const HerdAlloc &h) {
    if (sameSources(s.sources, h.sources))
      return true;
    return acrossSources && !s.sources.empty() && !h.sources.empty() &&
           s.fillOrdinal == h.fillOrdinal;
  };
  SmallVector<SharedSlot> slots;
  for (HerdAlloc &h : allocs) {
    SharedSlot *slot = nullptr;
    for (SharedSlot &s : slots) {
      if (s.type != h.alloc.getType() || s.sent != h.sent || !shareable(s, h))
        continue;
      bool apart = llvm::all_of(s.members, [&](ArrayRef<UseChain> member) {
        SmallVector<UseChain> both(member);
        llvm::append_range(both, h.uses);
        Block *block = commonBlock(both);
        if (!block)
          return false;
        auto [f1, l1] = useSpan(member, block);
        auto [f2, l2] = useSpan(h.uses, block);
        return f1 && f2 && (l1->isBeforeInBlock(f2) || l2->isBeforeInBlock(f1));
      });
      if (apart) {
        slot = &s;
        break;
      }
    }
    if (!slot) {
      slots.push_back({h.alloc.getType(),
                       {h.alloc},
                       {h.uses},
                       h.sources,
                       h.sent,
                       h.fillOrdinal});
      continue;
    }
    slot->allocs.push_back(h.alloc);
    slot->members.push_back(h.uses);
  }
  // The members of a shared buffer are allocated at the start of the herd
  // body, so that the buffer dominates every use, and merged there; it is
  // freed once at the end of the body if any member was freed.
  Block &body = herd.getBody().front();
  for (SharedSlot &s : llvm::reverse(slots)) {
    if (s.allocs.size() < 2)
      continue;
    bool freed = false;
    for (memref::AllocOp a : llvm::reverse(s.allocs)) {
      freed |= eraseDeallocs(rewriter, a);
      rewriter.moveOpBefore(a, &body, body.begin());
    }
    FailureOr<memref::AllocOp> kept = shareAllocs(rewriter, s.allocs, why);
    if (failed(kept))
      return failure();
    if (freed) {
      rewriter.setInsertionPoint(body.getTerminator());
      memref::DeallocOp::create(rewriter, kept->getLoc(), kept->getResult());
    }
  }
  return success();
}

DiagnosedSilenceableFailure
transform::ReuseHerdAllocsOp::apply(transform::TransformRewriter &rewriter,
                                    transform::TransformResults &results,
                                    transform::TransformState &state) {
  SmallVector<Operation *> targets;
  std::optional<StringRef> keep;
  if (getKeep())
    keep = *getKeep();
  for (Operation *op : state.getPayloadOps(getTarget())) {
    auto herd = dyn_cast<xilinx::air::HerdOp>(op);
    if (!herd)
      return emitDefiniteFailure() << "target must be an air.herd";
    std::string why;
    if (failed(reuseHerdAllocs(rewriter, herd, keep, getAcrossSources(), why)))
      return emitDefiniteFailure() << why;
    targets.push_back(op);
  }
  results.set(llvm::cast<OpResult>(getResult()), targets);
  return DiagnosedSilenceableFailure::success();
}

// Replaces `allocs`, which are in one block, by one buffer; see ShareAllocOp.
// Returns the kept alloc, or sets `why` and fails without changing the IR if
// the allocations cannot be merged.
static FailureOr<memref::AllocOp> shareAllocs(RewriterBase &rewriter,
                                              ArrayRef<memref::AllocOp> allocs,
                                              std::string &why) {
  auto fail = [&](StringRef msg) {
    why = msg.str();
    return failure();
  };
  Block *block = allocs.front()->getBlock();
  for (auto a : allocs)
    if (a->getBlock() != block)
      return fail("targets must be in one block");
  // The shared buffer is freed once, after the last free of a target, which
  // needs every target freed directly, or none.
  int freed = 0;
  for (auto a : allocs) {
    bool direct = llvm::any_of(
        a->getUsers(), [](Operation *u) { return isa<memref::DeallocOp>(u); });
    freed += direct;
    SmallVector<Value> aliases;
    for (Operation *u : a->getUsers())
      if (isa<ViewLikeOpInterface, CastOpInterface>(u))
        llvm::append_range(aliases, u->getResults());
    while (!aliases.empty()) {
      Value v = aliases.pop_back_val();
      for (Operation *u : v.getUsers()) {
        if (isa<memref::DeallocOp>(u))
          return fail("targets must not be freed through a view or cast");
        if (isa<ViewLikeOpInterface, CastOpInterface>(u))
          llvm::append_range(aliases, u->getResults());
      }
    }
  }
  if (freed != 0 && freed != (int)allocs.size())
    return fail("either every target or none must be freed");
  auto plain = [](MemRefType t) {
    return t.hasStaticShape() && t.getLayout().isIdentity() &&
           t.getRank() > 0 && t.getNumElements() > 0;
  };
  MemRefType firstTy = memref::AllocOp(allocs.front()).getType();
  for (memref::AllocOp a : allocs) {
    MemRefType t = a.getType();
    if (!plain(t))
      return fail("targets must have static, non-empty shapes and identity "
                  "layouts");
    if (t.getElementType() != firstTy.getElementType() ||
        t.getMemorySpace() != firstTy.getMemorySpace())
      return fail("targets must have one element type and memory space");
  }
  // The first of the largest targets is kept; a smaller target takes the
  // start of it.
  memref::AllocOp kept = allocs.front();
  for (auto a : allocs)
    if (a.getType().getNumElements() > kept.getType().getNumElements())
      kept = a;
  MemRefType keptTy = kept.getType();
  for (auto a : allocs)
    if (keptTy.getNumElements() % a.getType().getNumElements())
      return fail("a target's element count must divide the largest's");
  SmallVector<memref::DeallocOp> deallocs;
  for (auto a : allocs)
    for (Operation *user : a->getUsers())
      if (auto d = dyn_cast<memref::DeallocOp>(user))
        deallocs.push_back(d);
  Operation *lastFree = nullptr;
  for (memref::DeallocOp d : deallocs) {
    if (d->getBlock() != block)
      return fail("targets must be freed in their block");
    if (!lastFree || lastFree->isBeforeInBlock(d))
      lastFree = d;
  }
  // The kept buffer goes ahead of the others in the block, takes the
  // largest alignment asked for, and is freed where the last of the buffers
  // was.
  for (auto a : allocs)
    if (a->isBeforeInBlock(kept))
      rewriter.moveOpBefore(kept, a);
  std::optional<uint64_t> align;
  for (auto a : allocs)
    if (auto al = a.getAlignment())
      align = std::max(align.value_or(0), *al);
  if (align)
    rewriter.modifyOpInPlace(kept, [&] { kept.setAlignment(*align); });
  if (lastFree) {
    rewriter.setInsertionPointAfter(lastFree);
    memref::DeallocOp::create(rewriter, lastFree->getLoc(), kept.getResult());
    for (memref::DeallocOp d : deallocs)
      rewriter.eraseOp(d);
  }
  for (auto a : allocs) {
    if (a == kept)
      continue;
    MemRefType t = a.getType();
    Value v = kept.getResult();
    rewriter.setInsertionPoint(a);
    if (t.getNumElements() != keptTy.getNumElements()) {
      // The start of the kept buffer: through one dimension, split into
      // pieces of the target's size, the first piece in the target's shape.
      Location loc = a.getLoc();
      int64_t n = t.getNumElements();
      if (keptTy.getRank() > 1) {
        SmallVector<ReassociationIndices> toFlat(1);
        for (int64_t i = 0; i < keptTy.getRank(); i++)
          toFlat[0].push_back(i);
        v = memref::CollapseShapeOp::create(rewriter, loc, v, toFlat);
      }
      SmallVector<int64_t> pieces = {keptTy.getNumElements() / n};
      llvm::append_range(pieces, t.getShape());
      SmallVector<ReassociationIndices> fromFlat(1);
      for (size_t i = 0; i < pieces.size(); i++)
        fromFlat[0].push_back(i);
      v = memref::ExpandShapeOp::create(rewriter, loc, pieces, v, fromFlat);
      SmallVector<OpFoldResult> offsets(pieces.size(),
                                        rewriter.getIndexAttr(0));
      SmallVector<OpFoldResult> sizes = {rewriter.getIndexAttr(1)};
      for (int64_t d : t.getShape())
        sizes.push_back(rewriter.getIndexAttr(d));
      SmallVector<OpFoldResult> strides(pieces.size(),
                                        rewriter.getIndexAttr(1));
      v = memref::SubViewOp::create(rewriter, loc, t, v, offsets, sizes,
                                    strides);
    } else if (t != keptTy) {
      SmallVector<int64_t> fine;
      SmallVector<ReassociationIndices> fromKept, toTarget;
      if (commonRefinement(keptTy.getShape(), t.getShape(), fine, fromKept,
                           toTarget)) {
        // Split the kept buffer's dimensions into the finer shape, then
        // merge them into the target's: reshapes that accesses through them
        // can fold into.
        if (fine.size() != (size_t)keptTy.getRank())
          v = memref::ExpandShapeOp::create(rewriter, a.getLoc(), fine, v,
                                            fromKept);
        if (fine.size() != (size_t)t.getRank())
          v = memref::CollapseShapeOp::create(rewriter, a.getLoc(), v,
                                              toTarget);
      } else {
        // Go through one dimension: any two shapes with the same number of
        // elements are reshapes of it.
        if (keptTy.getRank() > 1) {
          SmallVector<ReassociationIndices> toFlat(1);
          for (int64_t i = 0; i < keptTy.getRank(); i++)
            toFlat[0].push_back(i);
          v = memref::CollapseShapeOp::create(rewriter, a.getLoc(), v, toFlat);
        }
        if (t.getRank() > 1) {
          SmallVector<ReassociationIndices> fromFlat(1);
          for (int64_t i = 0; i < t.getRank(); i++)
            fromFlat[0].push_back(i);
          v = memref::ExpandShapeOp::create(rewriter, a.getLoc(), t.getShape(),
                                            v, fromFlat);
        }
      }
    }
    rewriter.replaceOp(a, v);
  }
  return kept;
}

DiagnosedSilenceableFailure
transform::ShareAllocOp::apply(transform::TransformRewriter &rewriter,
                               transform::TransformResults &results,
                               transform::TransformState &state) {
  SmallVector<memref::AllocOp> allocs;
  for (Operation *op : state.getPayloadOps(getTarget())) {
    auto alloc = dyn_cast<memref::AllocOp>(op);
    if (!alloc)
      return emitDefiniteFailure() << "target must be a memref.alloc";
    allocs.push_back(alloc);
  }
  if (allocs.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), {});
    return DiagnosedSilenceableFailure::success();
  }
  std::string why;
  FailureOr<memref::AllocOp> kept = shareAllocs(rewriter, allocs, why);
  if (failed(kept))
    return emitDefiniteFailure() << why;
  results.set(llvm::cast<OpResult>(getResult()), {kept->getOperation()});
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// UnswitchLoopOp
//===----------------------------------------------------------------------===//

// Returns the scalar i1 condition of `sel` if it is defined outside `loop`,
// directly or broadcast to a vector; null otherwise.
static Value loopInvariantSelectCondition(arith::SelectOp sel,
                                          scf::ForOp loop) {
  Value c = sel.getCondition();
  if (auto b = c.getDefiningOp<vector::BroadcastOp>())
    c = b.getSource();
  if (!c.getType().isInteger(1) || !loop.isDefinedOutsideOfLoop(c))
    return Value();
  return c;
}

DiagnosedSilenceableFailure
transform::UnswitchLoopOp::apply(transform::TransformRewriter &rewriter,
                                 transform::TransformResults &results,
                                 transform::TransformState &state) {
  // Unswitching a loop clones the loops inside it, so targets must not nest.
  auto targets = llvm::to_vector(state.getPayloadOps(getTarget()));
  for (Operation *a : targets)
    for (Operation *b : targets)
      if (a != b && a->isAncestor(b))
        return emitDefiniteFailure() << "targets must not be nested";
  SmallVector<Operation *> transformed;
  for (Operation *target : targets) {
    auto loop = dyn_cast<scf::ForOp>(target);
    if (!loop)
      return emitDefiniteFailure() << "target must be an scf.for";
    Value cond;
    loop.walk([&](arith::SelectOp sel) {
      if (!cond)
        cond = loopInvariantSelectCondition(sel, loop);
    });
    if (!cond) {
      transformed.push_back(loop);
      continue;
    }
    Location loc = loop.getLoc();
    rewriter.setInsertionPoint(loop);
    auto ifOp = scf::IfOp::create(rewriter, loc, loop.getResultTypes(), cond,
                                  /*withElseRegion=*/true);
    for (bool branch : {true, false}) {
      Block *block = branch ? ifOp.thenBlock() : ifOp.elseBlock();
      if (block->mightHaveTerminator())
        rewriter.setInsertionPoint(block->getTerminator());
      else
        rewriter.setInsertionPointToEnd(block);
      auto copy = cast<scf::ForOp>(rewriter.clone(*loop));
      SmallVector<arith::SelectOp> sels;
      copy.walk([&](arith::SelectOp sel) {
        if (loopInvariantSelectCondition(sel, copy) == cond)
          sels.push_back(sel);
      });
      for (arith::SelectOp sel : sels)
        rewriter.replaceOp(sel,
                           branch ? sel.getTrueValue() : sel.getFalseValue());
      if (!block->mightHaveTerminator())
        scf::YieldOp::create(rewriter, loc, copy.getResults());
    }
    rewriter.replaceOp(loop, ifOp.getResults());
    transformed.push_back(ifOp);
  }
  results.set(llvm::cast<OpResult>(getResult()), transformed);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// SwapTransposeWithCollapseOp
//===----------------------------------------------------------------------===//

namespace {
// transpose(collapse_shape(x)) -> collapse_shape(transpose'(x)), where
// transpose' moves each reassociation group of x the way the transpose moves
// the group's collapsed dim.
struct SwapTransposeWithCollapse
    : public OpRewritePattern<linalg::TransposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::TransposeOp transpose,
                                PatternRewriter &rewriter) const override {
    if (!transpose.hasPureTensorSemantics())
      return failure();
    auto collapse =
        transpose.getInput().getDefiningOp<tensor::CollapseShapeOp>();
    if (!collapse)
      return failure();
    auto srcType = collapse.getSrcType();
    if (!srcType.hasStaticShape())
      return failure();
    SmallVector<ReassociationIndices> groups =
        collapse.getReassociationIndices();
    ArrayRef<int64_t> perm = transpose.getPermutation();
    SmallVector<int64_t> srcPerm, shape;
    SmallVector<ReassociationIndices> newGroups;
    for (int64_t d : perm) {
      ReassociationIndices g;
      for (int64_t s : groups[d]) {
        g.push_back(srcPerm.size());
        srcPerm.push_back(s);
        shape.push_back(srcType.getDimSize(s));
      }
      newGroups.push_back(g);
    }
    Location loc = transpose.getLoc();
    Value init =
        tensor::EmptyOp::create(rewriter, loc, shape, srcType.getElementType());
    auto moved = linalg::TransposeOp::create(rewriter, loc, collapse.getSrc(),
                                             init, srcPerm);
    moved->setDiscardableAttrs(transpose->getDiscardableAttrDictionary());
    rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(
        transpose, transpose.getResult()[0].getType(), moved.getResult()[0],
        newGroups);
    return success();
  }
};
} // namespace

DiagnosedSilenceableFailure transform::SwapTransposeWithCollapseOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {
  return applyPatternsToTargets(*this, getTarget(), getResult(), results, state,
                                [](RewritePatternSet &patterns) {
                                  patterns.add<SwapTransposeWithCollapse>(
                                      patterns.getContext());
                                });
}

//===----------------------------------------------------------------------===//
// BubbleSliceThroughCollapseOp
//===----------------------------------------------------------------------===//

namespace {
// Whether `v` is provably a multiple of `m`.
static bool isMultipleOf(Value v, int64_t m) {
  if (m == 1)
    return true;
  if (auto c = getConstantIntValue(v))
    return *c % m == 0;
  // Integer arithmetic wraps, which keeps divisibility only by a power of two.
  // For other divisors, `v` must provably stay far inside the index range.
  if (!llvm::isPowerOf2_64(m)) {
    auto bound = [&](presburger::BoundType t) {
      return ValueBoundsConstraintSet::computeConstantBound(
          t, {v, std::nullopt}, /*stopCondition=*/nullptr,
          ValueBoundsOptions{/*closedUB=*/true});
    };
    FailureOr<int64_t> lo = bound(presburger::BoundType::LB);
    FailureOr<int64_t> hi = bound(presburger::BoundType::UB);
    constexpr int64_t kSafe = int64_t(1) << 31;
    if (failed(lo) || failed(hi) || *lo < -kSafe || *hi > kSafe)
      return false;
  }
  if (auto arg = dyn_cast<BlockArgument>(v))
    if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()))
      if (arg == loop.getInductionVar())
        return isMultipleOf(loop.getLowerBound(), m) &&
               isMultipleOf(loop.getStep(), m);
  if (auto add = v.getDefiningOp<arith::AddIOp>())
    return isMultipleOf(add.getLhs(), m) && isMultipleOf(add.getRhs(), m);
  if (auto mul = v.getDefiningOp<arith::MulIOp>())
    return isMultipleOf(mul.getLhs(), m) || isMultipleOf(mul.getRhs(), m);
  return false;
}

// extract_slice(collapse_shape(x)) -> collapse_shape(extract_slice'(x)) when,
// for each collapsed dim, the slice covers whole rows of the group's dims after
// some dim `at` and does not cross an index boundary of the dims before `at`.
// The new slice takes one index of each dim before `at`, a range of `at`, and
// all of each dim after it.
struct BubbleSliceThroughCollapse
    : public OpRewritePattern<tensor::ExtractSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ExtractSliceOp slice,
                                PatternRewriter &rewriter) const override {
    auto collapse = slice.getSource().getDefiningOp<tensor::CollapseShapeOp>();
    if (!collapse)
      return failure();
    RankedTensorType srcType = collapse.getSrcType();
    if (!srcType.hasStaticShape() ||
        slice.getType().getRank() != collapse.getType().getRank())
      return failure();
    // Constant offsets are handled by the upstream bubble-up patterns.
    if (llvm::all_of(slice.getMixedOffsets(), [](OpFoldResult o) {
          return getConstantIntValue(o).has_value();
        }))
      return failure();
    if (srcType.getNumElements() == 0)
      return failure();
    // For each group: the position of dim `at` and the number of elements in
    // the dims after it. All groups are checked before any IR is created.
    SmallVector<std::pair<size_t, int64_t>> splits;
    for (auto [i, group] :
         llvm::enumerate(collapse.getReassociationIndices())) {
      OpFoldResult off = slice.getMixedOffsets()[i];
      if (!isConstantIntValue(slice.getMixedStrides()[i], 1))
        return failure();
      auto s = getConstantIntValue(slice.getMixedSizes()[i]);
      if (!s)
        return failure();
      // Find the outermost dim `at` such that the slice covers whole rows of
      // the dims after it. For `at` > 0 the number of indices the slice takes
      // in dim `at` must also divide its extent, so that an offset aligned to
      // the slice size never crosses into the next index of the dims before
      // it.
      std::optional<std::pair<size_t, int64_t>> split;
      for (size_t at = 0; at < group.size() && !split; ++at) {
        int64_t inner = 1;
        for (int64_t d : ArrayRef(group).drop_front(at + 1))
          inner *= srcType.getDimSize(d);
        int64_t dim = srcType.getDimSize(group[at]);
        if (*s % inner != 0 || *s / inner > dim)
          continue;
        if (at > 0 && dim % (*s / inner) != 0)
          continue;
        split = {at, inner};
      }
      if (!split)
        return failure();
      int64_t step = split->first > 0 ? *s : split->second;
      if (auto c = getConstantIntValue(off)) {
        if (*c % step != 0)
          return failure();
      } else if (!isMultipleOf(cast<Value>(off), step)) {
        return failure();
      }
      splits.push_back(*split);
    }
    Location loc = slice.getLoc();
    SmallVector<OpFoldResult> offsets, sizes, strides;
    for (auto [i, group] :
         llvm::enumerate(collapse.getReassociationIndices())) {
      OpFoldResult off = slice.getMixedOffsets()[i];
      auto [at, inner] = splits[i];
      int64_t s = *getConstantIntValue(slice.getMixedSizes()[i]);
      // Offset of dim k: the slice offset divided by the number of elements
      // after dim k, modulo the size of dim k for all but the first dim.
      for (size_t k = 0; k < group.size(); ++k) {
        int64_t after = 1;
        for (int64_t d : ArrayRef(group).drop_front(k + 1))
          after *= srcType.getDimSize(d);
        int64_t dim = srcType.getDimSize(group[k]);
        if (k > at) {
          offsets.push_back(rewriter.getIndexAttr(0));
          sizes.push_back(rewriter.getIndexAttr(dim));
        } else {
          if (auto c = getConstantIntValue(off)) {
            int64_t idx = *c / after;
            offsets.push_back(rewriter.getIndexAttr(k ? idx % dim : idx));
          } else {
            AffineExpr d0 = rewriter.getAffineDimExpr(0);
            AffineExpr e = d0.floorDiv(after);
            if (k)
              e = e % dim;
            offsets.push_back(
                affine::makeComposedFoldedAffineApply(rewriter, loc, e, {off}));
          }
          sizes.push_back(rewriter.getIndexAttr(k == at ? s / inner : 1));
        }
        strides.push_back(rewriter.getIndexAttr(1));
      }
    }
    auto moved = tensor::ExtractSliceOp::create(
        rewriter, loc, collapse.getSrc(), offsets, sizes, strides);
    rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(
        slice, slice.getType(), moved.getResult(),
        collapse.getReassociationIndices());
    return success();
  }
};
} // namespace

DiagnosedSilenceableFailure transform::BubbleSliceThroughCollapseOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {
  return applyPatternsToTargets(
      *this, getTarget(), getResult(), results, state,
      [](RewritePatternSet &patterns) {
        tensor::populateBubbleUpExtractSliceOpPatterns(patterns);
        patterns.add<BubbleSliceThroughCollapse>(patterns.getContext());
      });
}

DiagnosedSilenceableFailure transform::RemoveUninitializedCopyOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  SmallVector<Operation *> transformedOps;

  for (Operation *target : targets) {
    auto funcOp = dyn_cast_if_present<func::FuncOp>(target);
    if (!funcOp) {
      return emitDefiniteFailure() << "target must be a func.func operation";
    }

    MLIRContext *ctx = funcOp.getContext();
    RewritePatternSet patterns(ctx);

    // Apply unified copy optimization pattern that:
    // 1. Removes copy operations with uninitialized sources
    // 2. Replaces copy operations with fill when source is only filled
    patterns.insert<OptimizeCopyOpPattern<memref::CopyOp>,
                    OptimizeCopyOpPattern<linalg::CopyOp>>(ctx);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));

    transformedOps.push_back(funcOp);
  }

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// EliminateCascadeMemcpyOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure transform::EliminateCascadeMemcpyOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  SmallVector<Operation *> transformedOps;

  for (Operation *target : targets) {
    MLIRContext *ctx = target->getContext();
    RewritePatternSet patterns(ctx);

    // Use the existing EliminateIntermediateMemrefPattern
    patterns.insert<xilinx::air::EliminateIntermediateMemrefPattern>(ctx);

    // Apply the pattern to eliminate cascade memcpy operations
    (void)applyPatternsGreedily(target, std::move(patterns));

    transformedOps.push_back(target);
  }

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// ConvertMemrefCopyToLinalgCopyOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure transform::ConvertMemrefCopyToLinalgCopyOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  SmallVector<Operation *> transformedOps;

  for (Operation *target : targets) {
    MLIRContext *ctx = target->getContext();
    RewritePatternSet patterns(ctx);

    // Use the ConvertMemrefCopyToLinalgCopyPattern
    patterns.insert<xilinx::air::ConvertMemrefCopyToLinalgCopyPattern>(ctx);

    // Apply the pattern to convert memref.copy to linalg.copy operations
    (void)applyPatternsGreedily(target, std::move(patterns));

    transformedOps.push_back(target);
  }

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// ConvertDivfSqrtToRsqrtOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure transform::ConvertDivfSqrtToRsqrtOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  SmallVector<Operation *> transformedOps;
  [[maybe_unused]] int numTransformations = 0;

  for (Operation *target : targets) {
    // Verify target has IsolatedFromAbove trait
    if (!target->hasTrait<OpTrait::IsIsolatedFromAbove>()) {
      return emitDefiniteFailure()
             << "target operation must have IsolatedFromAbove trait";
    }

    // Collect divf operations to transform
    SmallVector<arith::DivFOp> divfOpsToTransform;

    target->walk([&](arith::DivFOp divfOp) {
      // Check if LHS is constant 1.0
      if (!matchPattern(divfOp.getLhs(), m_OneFloat()))
        return;

      // Check if RHS is a math.sqrt operation
      auto sqrtOp = divfOp.getRhs().getDefiningOp<math::SqrtOp>();
      if (!sqrtOp)
        return;

      // Check if sqrt result has exactly one use (this divf)
      if (!sqrtOp.getResult().hasOneUse())
        return;

      // Check type consistency - both must be floating-point
      Type divfType = divfOp.getType();
      Type sqrtType = sqrtOp.getType();
      if (divfType != sqrtType)
        return;

      Type elementType = getElementTypeOrSelf(divfType);
      if (!isa<FloatType>(elementType))
        return;

      // This divf op matches the pattern
      divfOpsToTransform.push_back(divfOp);
    });

    // Apply transformations
    for (arith::DivFOp divfOp : divfOpsToTransform) {
      auto sqrtOp = divfOp.getRhs().getDefiningOp<math::SqrtOp>();

      // Create math.rsqrt operation
      rewriter.setInsertionPoint(divfOp);
      auto rsqrtOp =
          math::RsqrtOp::create(rewriter, divfOp.getLoc(), sqrtOp.getOperand());

      // Replace the divf operation with the rsqrt result
      rewriter.replaceOp(divfOp, rsqrtOp.getResult());

      // Erase the sqrt operation (it has no other uses)
      rewriter.eraseOp(sqrtOp);

      numTransformations++;
    }

    transformedOps.push_back(target);
  }

  LLVM_DEBUG(llvm::dbgs() << "Converted " << numTransformations
                          << " divf(1.0, sqrt(x)) patterns to rsqrt(x)\n");

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// BroadcastBeforeUnaryOp
//===----------------------------------------------------------------------===//

/// Check if an operation is a supported element-wise unary operation
/// Uses trait-based checking to automatically support all qualifying operations
static bool isSupportedBroadcastableUnaryOp(Operation *op) {
  // Must be Pure (no side effects) - required for safe broadcast reordering
  if (!isPure(op))
    return false;

  // Must have exactly one operand and one result
  if (op->getNumOperands() != 1 || op->getNumResults() != 1)
    return false;

  // Must have same input and output types (element-wise property)
  // This ensures op(broadcast(x)) == broadcast(op(x))
  if (op->getOperand(0).getType() != op->getResult(0).getType())
    return false;

  // Restrict to math and arith dialects for safety
  // These dialects contain well-defined element-wise operations
  StringRef dialectName = op->getDialect()->getNamespace();
  if (dialectName != "math" && dialectName != "arith")
    return false;

  return true;
}

DiagnosedSilenceableFailure
transform::BroadcastBeforeUnaryOp::apply(transform::TransformRewriter &rewriter,
                                         transform::TransformResults &results,
                                         transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  SmallVector<Operation *> transformedOps;
  [[maybe_unused]] int numTransformations = 0;

  // Get the optional op_name filter
  std::optional<StringRef> opNameFilter = std::nullopt;
  if (getOpName())
    opNameFilter = getOpName().value();

  for (Operation *target : targets) {
    // Verify target has IsolatedFromAbove trait
    if (!target->hasTrait<OpTrait::IsIsolatedFromAbove>()) {
      return emitDefiniteFailure()
             << "target operation must have IsolatedFromAbove trait";
    }

    // Collect broadcast operations to transform
    SmallVector<vector::BroadcastOp> broadcastOpsToTransform;

    target->walk([&](vector::BroadcastOp broadcastOp) {
      // Check if the source is a supported unary operation
      Operation *unaryOp = broadcastOp.getSource().getDefiningOp();
      if (!unaryOp)
        return;

      // If op_name is specified, check if it matches
      if (opNameFilter.has_value()) {
        if (unaryOp->getName().getStringRef() != opNameFilter.value())
          return;
      } else {
        // Otherwise use trait-based checking
        if (!isSupportedBroadcastableUnaryOp(unaryOp))
          return;
      }

      // Check that operation has exactly one operand and one result
      if (unaryOp->getNumOperands() != 1 || unaryOp->getNumResults() != 1)
        return;

      // Get the unary op's operand type - can be scalar or vector<1xT>
      Type unaryOperandType = unaryOp->getOperand(0).getType();
      Type unaryElementType;

      if (auto unaryVecType = dyn_cast<VectorType>(unaryOperandType)) {
        // Vector case: must be single-element vector (e.g., vector<1xf32>)
        int64_t numElements = 1;
        for (int64_t dim : unaryVecType.getShape()) {
          numElements *= dim;
        }
        if (numElements != 1)
          return;
        unaryElementType = unaryVecType.getElementType();
      } else {
        // Scalar case (e.g., f32) - inherently single-element
        unaryElementType = unaryOperandType;
      }

      // Check if unary op result has exactly one use (this broadcast)
      if (!unaryOp->getResult(0).hasOneUse())
        return;

      // Check type consistency: element type must match broadcast element type
      auto broadcastType =
          dyn_cast_if_present<VectorType>(broadcastOp.getType());
      if (!broadcastType)
        return;

      if (unaryElementType != broadcastType.getElementType())
        return;

      // This broadcast op matches the pattern
      broadcastOpsToTransform.push_back(broadcastOp);
    });

    // Apply transformations
    for (vector::BroadcastOp broadcastOp : broadcastOpsToTransform) {
      Operation *unaryOp = broadcastOp.getSource().getDefiningOp();
      Value unaryInput = unaryOp->getOperand(0);

      // Clone the original broadcast operation to preserve its exact semantics
      rewriter.setInsertionPoint(unaryOp);
      IRMapping mapping;
      mapping.map(unaryOp->getResult(0), unaryInput);
      auto *clonedBroadcastOp =
          rewriter.clone(*broadcastOp.getOperation(), mapping);
      Value newBroadcastResult = clonedBroadcastOp->getResult(0);

      // Create a new unary operation with the broadcast result as input
      // The result type will match the broadcast result type (larger vector)
      OperationState newState(unaryOp->getLoc(), unaryOp->getName());
      newState.addOperands(newBroadcastResult);
      newState.addTypes(newBroadcastResult.getType());
      newState.addAttributes(unaryOp->getAttrs());
      auto *newUnaryOp = rewriter.create(newState);

      // Replace the broadcast operation with the new unary op result
      rewriter.replaceOp(broadcastOp, newUnaryOp->getResult(0));

      // Erase the old unary operation (it has no other uses)
      rewriter.eraseOp(unaryOp);

      numTransformations++;
    }

    transformedOps.push_back(target);
  }

  LLVM_DEBUG(llvm::dbgs() << "Moved " << numTransformations
                          << " vector.broadcast operations before unary ops\n");

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// FuseMultiOpLinalgOp
//===----------------------------------------------------------------------===//

/// Check if an operation is element-wise and pure
static bool isElementwisePureOp(Operation *op) {
  // Must be pure (no side effects)
  if (!isPure(op))
    return false;

  // Skip linalg.yield (terminator) - it's always valid
  if (isa<linalg::YieldOp>(op))
    return true;

  // Allow operations from arith and math dialects (typically element-wise)
  StringRef dialectName = op->getDialect()->getNamespace();
  if (dialectName != "arith" && dialectName != "math")
    return false;

  return true;
}

/// Check if a linalg op contains only element-wise pure operations
static bool containsOnlyElementwisePureOps(linalg::LinalgOp linalgOp) {
  Block *body = linalgOp.getBlock();
  if (!body)
    return false;

  // Check all operations in the body
  for (Operation &op : body->getOperations()) {
    if (!isElementwisePureOp(&op))
      return false;
  }

  return true;
}

/// Check if a linalg op has only parallel iterators (no reductions)
static bool hasOnlyParallelIterators(linalg::LinalgOp linalgOp) {
  auto iteratorTypes = linalgOp.getIteratorTypesArray();

  // Check that all iterator types are parallel
  for (auto iterType : iteratorTypes) {
    if (!linalg::isParallelIterator(iterType)) {
      return false;
    }
  }

  return true;
}

/// Check if the second op directly consumes the result of the first op
static bool directlyConsumesResultMultiOp(linalg::LinalgOp firstOp,
                                          linalg::LinalgOp secondOp) {
  // Get the result of the first op (assuming it has one DPS init)
  if (firstOp.getNumDpsInits() != 1)
    return false;

  Value firstOpResult = firstOp.getTiedOpResult(firstOp.getDpsInitOperand(0));

  // Check if the second op uses this result as an input
  return llvm::is_contained(secondOp.getDpsInputs(), firstOpResult);
}

/// Fuse the first op into the second with linalg::fuseElementwiseOps. The
/// first op is left in place for its other users and never becomes an extra
/// result of the fused op.
static FailureOr<linalg::GenericOp>
fuseMultiOpLinalgOps(RewriterBase &rewriter, linalg::LinalgOp firstOp,
                     linalg::LinalgOp secondOp) {
  auto firstOpResult =
      cast<OpResult>(firstOp.getTiedOpResult(firstOp.getDpsInitOperand(0)));
  OpOperand *fusedOperand = nullptr;
  for (OpOperand *operand : secondOp.getDpsInputOperands()) {
    if (operand->get() == firstOpResult) {
      fusedOperand = operand;
      break;
    }
  }
  if (!fusedOperand)
    return failure();
  // The first op's body is inlined as is, so the second op must read its
  // result the way the first op writes it, and the first op must not read
  // its output.
  if (secondOp.getMatchingIndexingMap(fusedOperand) !=
          firstOp.getIndexingMapMatchingResult(firstOpResult) ||
      !firstOp.getMatchingBlockArgument(firstOp.getDpsInitOperand(0))
           .use_empty())
    return failure();

  auto consumer = dyn_cast<linalg::GenericOp>(secondOp.getOperation());
  if (!consumer) {
    // Generalizing erases the named op, and the operand with it.
    unsigned operandNumber = fusedOperand->getOperandNumber();
    rewriter.setInsertionPoint(secondOp);
    FailureOr<linalg::GenericOp> generic =
        linalg::generalizeNamedOp(rewriter, secondOp);
    if (failed(generic))
      return failure();
    consumer = *generic;
    fusedOperand = &consumer->getOpOperand(operandNumber);
  }

  // Fuse a private generic copy of the first op when it is a named op or has
  // other users, so that fuseElementwiseOps neither keeps its result alive
  // nor changes the original.
  Operation *privateProducer = nullptr;
  if (!isa<linalg::GenericOp>(firstOp) ||
      llvm::any_of(firstOpResult.getUses(),
                   [&](OpOperand &use) { return &use != fusedOperand; })) {
    rewriter.setInsertionPoint(firstOp);
    privateProducer = rewriter.clone(*firstOp);
    if (auto named = dyn_cast<linalg::LinalgOp>(privateProducer);
        !isa<linalg::GenericOp>(privateProducer)) {
      FailureOr<linalg::GenericOp> generic =
          linalg::generalizeNamedOp(rewriter, named);
      if (failed(generic))
        return failure();
      privateProducer = *generic;
    }
    rewriter.modifyOpInPlace(consumer, [&] {
      fusedOperand->set(
          privateProducer->getResult(firstOpResult.getResultNumber()));
    });
  }

  if (!linalg::areElementwiseOpsFusable(fusedOperand))
    return failure();
  rewriter.setInsertionPoint(consumer);
  FailureOr<linalg::ElementwiseOpFusionResult> fused =
      linalg::fuseElementwiseOps(rewriter, fusedOperand);
  if (failed(fused))
    return failure();
  auto fusedOp = cast<linalg::GenericOp>(fused->fusedOp);

  // Keep the locations the hand-written fusion gave: block arguments at the
  // fused op, the yield at the second op's yield.
  for (BlockArgument arg : fusedOp.getBlock()->getArguments())
    arg.setLoc(fusedOp.getLoc());
  fusedOp.getBlock()->getTerminator()->setLoc(
      consumer.getBlock()->getTerminator()->getLoc());

  SmallVector<Value> replacements;
  for (OpResult result : consumer->getResults())
    replacements.push_back(fused->replacements.lookup(result));
  rewriter.replaceOp(consumer, replacements);
  if (privateProducer)
    rewriter.eraseOp(privateProducer);
  return fusedOp;
}

DiagnosedSilenceableFailure
transform::FuseMultiOpLinalgOp::apply(transform::TransformRewriter &rewriter,
                                      transform::TransformResults &results,
                                      transform::TransformState &state) {

  SmallVector<Operation *> firstOps =
      llvm::to_vector(state.getPayloadOps(getFirstOp()));
  SmallVector<Operation *> secondOps =
      llvm::to_vector(state.getPayloadOps(getSecondOp()));

  if (firstOps.size() != 1 || secondOps.size() != 1) {
    return emitDefiniteFailure()
           << "requires exactly one first_op and one second_op handle";
  }

  auto firstLinalgOp = dyn_cast_if_present<linalg::LinalgOp>(firstOps[0]);
  auto secondLinalgOp = dyn_cast_if_present<linalg::LinalgOp>(secondOps[0]);

  if (!firstLinalgOp || !secondLinalgOp) {
    return emitDefiniteFailure() << "both operations must be linalg operations";
  }

  // Check condition 1: first op contains only element-wise pure operations
  if (!containsOnlyElementwisePureOps(firstLinalgOp)) {
    return emitDefiniteFailure() << "first operation must contain only "
                                    "element-wise pure operations in its body";
  }

  // Check condition 2: first op has only parallel iterators (no reductions)
  if (!hasOnlyParallelIterators(firstLinalgOp)) {
    return emitDefiniteFailure() << "first operation must have only parallel "
                                    "iterator types (no reduction dimensions)";
  }

  // Check condition 3: second op directly consumes result of first op
  if (!directlyConsumesResultMultiOp(firstLinalgOp, secondLinalgOp)) {
    return emitDefiniteFailure() << "second operation must directly consume "
                                    "the result of the first operation";
  }

  // Perform the fusion
  FailureOr<linalg::GenericOp> fusedOp =
      fuseMultiOpLinalgOps(rewriter, firstLinalgOp, secondLinalgOp);
  if (failed(fusedOp)) {
    return emitDefiniteFailure() << "failed to fuse the operations";
  }

  SmallVector<Operation *> resultOps = {*fusedOp};
  results.set(llvm::cast<OpResult>(getFusedOp()), resultOps);
  return DiagnosedSilenceableFailure::success();
}

void transform::FuseMultiOpLinalgOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  consumesHandle(getFirstOpMutable(), effects);
  onlyReadsHandle(getSecondOpMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

//===----------------------------------------------------------------------===//
// TransposeReduceOp
//===----------------------------------------------------------------------===//

/// Check if reduction dimensions are innermost in the given linalg.reduce op
static bool areReductionDimensionsInnermost(linalg::ReduceOp reduceOp) {
  ArrayRef<int64_t> reductionDims = reduceOp.getDimensions();
  if (reductionDims.empty())
    return true;

  // Get the input tensor rank
  auto inputType = llvm::cast<ShapedType>(reduceOp.getInputs()[0].getType());
  int64_t rank = inputType.getRank();

  // Check if all reduction dimensions are at the end (innermost)
  SmallVector<int64_t> sortedReductionDims(reductionDims.begin(),
                                           reductionDims.end());
  llvm::sort(sortedReductionDims);

  // The reduction dimensions should be consecutive and end at rank-1
  for (size_t i = 0; i < sortedReductionDims.size(); ++i) {
    if (sortedReductionDims[i] !=
        (int64_t)(rank - sortedReductionDims.size() + i)) {
      return false;
    }
  }
  return true;
}

/// Create a transpose operation to move reduction dimensions to the end
static Value
createTransposeToMakeReductionInnermost(OpBuilder &builder, Location loc,
                                        Value input,
                                        ArrayRef<int64_t> reductionDims) {

  auto inputType = llvm::cast<ShapedType>(input.getType());
  int64_t rank = inputType.getRank();

  // Create permutation: non-reduction dims first, then reduction dims
  SmallVector<int64_t> permutation;
  SmallVector<bool> isReductionDim(rank, false);

  // Mark reduction dimensions
  for (int64_t dim : reductionDims) {
    isReductionDim[dim] = true;
  }

  // Add non-reduction dimensions first
  for (int64_t i = 0; i < rank; ++i) {
    if (!isReductionDim[i]) {
      permutation.push_back(i);
    }
  }

  // Add reduction dimensions at the end
  for (int64_t dim : reductionDims) {
    permutation.push_back(dim);
  }

  // Create the transpose operation
  SmallVector<int64_t> transposedShape;
  for (int64_t dim : permutation) {
    transposedShape.push_back(inputType.getDimSize(dim));
  }

  // Create linalg.transpose operation
  auto transposeOp = linalg::TransposeOp::create(
      builder, loc, input,
      tensor::EmptyOp::create(builder, loc, transposedShape,
                              inputType.getElementType()),
      builder.getDenseI64ArrayAttr(permutation));

  return transposeOp.getResult()[0];
}

/// Update reduction dimensions after transpose
static SmallVector<int64_t>
updateReductionDimsAfterTranspose(ArrayRef<int64_t> originalReductionDims,
                                  int64_t rank) {

  SmallVector<int64_t> newReductionDims;
  int64_t numReductionDims = originalReductionDims.size();

  // After transpose, reduction dimensions are at the end
  for (int64_t i = 0; i < numReductionDims; ++i) {
    newReductionDims.push_back(rank - numReductionDims + i);
  }

  return newReductionDims;
}

DiagnosedSilenceableFailure
transform::TransposeReduceOp::apply(transform::TransformRewriter &rewriter,
                                    transform::TransformResults &results,
                                    transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  SmallVector<Operation *> transformedOps;

  for (Operation *target : targets) {
    auto reduceOp = dyn_cast_if_present<linalg::ReduceOp>(target);
    if (!reduceOp) {
      return emitDefiniteFailure()
             << "target must be a linalg.reduce operation";
    }

    // Check if reduction dimensions are already innermost
    if (areReductionDimensionsInnermost(reduceOp)) {
      // No transformation needed
      transformedOps.push_back(target);
      continue;
    }

    // Get reduction dimensions and input
    ArrayRef<int64_t> reductionDims = reduceOp.getDimensions();
    Value input = reduceOp.getInputs()[0];
    auto inputType = llvm::cast<ShapedType>(input.getType());
    int64_t rank = inputType.getRank();

    // Create transpose operation to move reduction dimensions to the end
    rewriter.setInsertionPoint(reduceOp);
    Value transposedInput = createTransposeToMakeReductionInnermost(
        rewriter, reduceOp.getLoc(), input, reductionDims);

    // Update reduction dimensions for the new layout
    SmallVector<int64_t> newReductionDims =
        updateReductionDimsAfterTranspose(reductionDims, rank);

    // Create new reduce operation with transposed input and updated dimensions
    auto newReduceOp = linalg::ReduceOp::create(
        rewriter, reduceOp.getLoc(), reduceOp.getResultTypes(),
        ValueRange{transposedInput}, reduceOp.getInits(),
        rewriter.getDenseI64ArrayAttr(newReductionDims));

    // Copy the reduction body from the original operation
    rewriter.cloneRegionBefore(reduceOp.getCombiner(),
                               newReduceOp.getCombiner(),
                               newReduceOp.getCombiner().begin());

    // Replace the original operation
    rewriter.replaceOp(reduceOp, newReduceOp.getResults());
    transformedOps.push_back(newReduceOp);
  }

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// FuseElementwiseLinalgOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure transform::FuseElementwiseLinalgOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  SmallVector<Operation *> transformedOps;

  for (Operation *target : targets) {
    auto funcOp = dyn_cast_if_present<func::FuncOp>(target);
    if (!funcOp) {
      return emitDefiniteFailure() << "target must be a func.func operation";
    }

    MLIRContext *ctx = funcOp.getContext();
    RewritePatternSet patterns(ctx);

    // By default every fusion is allowed. With no_recompute, a producer is
    // fused only where it is computed once per element: not into a consumer
    // that reads it through a broadcast, and not when it has other users,
    // which would keep it as well. A producer without inputs whose elements
    // are functions of their index is the exception: fused, they cost
    // nothing again (they fold to constants once vectorized), and left alone
    // become a buffer read back. One whose elements are a constant stays: a
    // consumer may multiply by it on purpose (a sum as a matmul with ones),
    // and fused it would no longer be a contraction.
    bool noRecompute = getNoRecompute();
    linalg::ControlFusionFn controlFn = [noRecompute](OpOperand *fusedOperand) {
      if (!noRecompute)
        return true;
      auto producer = fusedOperand->get().getDefiningOp<linalg::GenericOp>();
      if (producer && producer.getNumDpsInputs() == 0 &&
          !producer.getBody()->getOps<linalg::IndexOp>().empty())
        return true;
      auto consumer = cast<linalg::LinalgOp>(fusedOperand->getOwner());
      return fusedOperand->get().hasOneUse() &&
             consumer.getMatchingIndexingMap(fusedOperand).isPermutation();
    };

    linalg::populateElementwiseOpsFusionPatterns(patterns, controlFn);
    if (getFoldReshapes()) {
      // Only reshapes between two elementwise (all-parallel) generics: a
      // contraction's operands, packed or not, are left alone.
      linalg::ControlFusionFn reshapeControl = [](OpOperand *fusedOperand) {
        Operation *producer = fusedOperand->get().getDefiningOp();
        Operation *consumer = fusedOperand->getOwner();
        auto isParallelGeneric = [](Operation *op) {
          auto generic = dyn_cast_if_present<linalg::GenericOp>(op);
          return generic &&
                 generic.getNumLoops() == generic.getNumParallelLoops();
        };
        auto isGenericOrReshape = [&](Operation *op) {
          return isParallelGeneric(op) ||
                 isa_and_present<tensor::ExpandShapeOp,
                                 tensor::CollapseShapeOp>(op);
        };
        if (!isGenericOrReshape(producer) || !isGenericOrReshape(consumer))
          return false;
        auto otherSide = [&](Operation *reshape, bool up) -> Operation * {
          if (up)
            return reshape->getOperand(0).getDefiningOp();
          if (!reshape->hasOneUse())
            return nullptr;
          return *reshape->getUsers().begin();
        };
        if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(producer))
          return isParallelGeneric(otherSide(producer, true));
        if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(consumer))
          return isParallelGeneric(otherSide(consumer, false));
        return false;
      };
      linalg::populateFoldReshapeOpsByExpansionPatterns(patterns,
                                                        reshapeControl);
    }

    // Apply the patterns greedily
    (void)applyPatternsGreedily(funcOp, std::move(patterns));

    transformedOps.push_back(funcOp);
  }

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// FuseTruncfLinalgOp
//===----------------------------------------------------------------------===//

/// Check if a linalg op contains only arith.truncf as its body operation
/// (apart from terminator)
static bool containsOnlyTruncfOp(linalg::LinalgOp linalgOp) {
  Block *body = linalgOp.getBlock();
  if (!body)
    return false;

  // Should have exactly one non-terminator operation, and it should be truncf
  if (llvm::range_size(body->without_terminator()) != 1)
    return false;
  return llvm::any_of(body->without_terminator(),
                      [](Operation &o) { return isa<arith::TruncFOp>(o); });
}

/// Check if the first op (producer) produces a result that is consumed by the
/// second op (truncf consumer)
static bool producesResultForOp(linalg::LinalgOp producerOp,
                                linalg::LinalgOp truncfOp) {
  // Get the result of the producer op (assuming it has one DPS init)
  if (producerOp.getNumDpsInits() != 1)
    return false;

  Value producerResult =
      producerOp.getTiedOpResult(producerOp.getDpsInitOperand(0));

  // Check if the truncf op uses this result as an input
  return llvm::is_contained(truncfOp.getDpsInputs(), producerResult);
}

/// Get the output type of the truncf op (after arith.truncf type change)
static Type getOutputTypeAfterTruncf(linalg::LinalgOp linalgOp) {
  Block *body = linalgOp.getBlock();
  if (!body)
    return nullptr;

  for (Operation &op : body->getOperations()) {
    if (auto truncfOp = dyn_cast_if_present<arith::TruncFOp>(op)) {
      return truncfOp.getOut().getType();
    }
  }

  return nullptr;
}

/// Fuse truncf linalg op into its producer by creating a new fused operation
static FailureOr<linalg::GenericOp>
fuseTruncfIntoProducer(RewriterBase &rewriter, linalg::LinalgOp producerOp,
                       linalg::LinalgOp truncfOp) {
  // Get the output type after truncf conversion
  Type truncatedType = getOutputTypeAfterTruncf(truncfOp);
  if (!truncatedType)
    return failure();

  // Get the output of the truncf op
  Value truncfOutput = truncfOp.getTiedOpResult(truncfOp.getDpsInitOperand(0));

  // Create new output for the fused operation (with truncated type)
  // Use the producer's init, type-converted to the truncated element type
  rewriter.setInsertionPoint(truncfOp);

  // Get the producer's init and create a new one with the truncated type
  Value producerInit = producerOp.getDpsInits()[0];
  auto producerInitType = cast<RankedTensorType>(producerInit.getType());
  auto fusedInitType =
      RankedTensorType::get(producerInitType.getShape(), truncatedType);

  // Create a type cast for the producer's init to the truncated type
  // If producer init is a linalg.fill, create a new fill with truncated type
  // Otherwise, create a tensor.empty with the truncated type
  Value fusedInit;
  if (auto fillOp = producerInit.getDefiningOp<linalg::FillOp>()) {
    // Create new empty tensor with truncated element type
    auto newEmptyOp =
        tensor::EmptyOp::create(rewriter, truncfOp.getLoc(),
                                producerInitType.getShape(), truncatedType);
    // Truncate the fill value to the new type
    Value fillValue = fillOp.getInputs()[0];
    Value truncatedFillValue = arith::TruncFOp::create(
        rewriter, truncfOp.getLoc(), truncatedType, fillValue);
    // Create a new fill with the truncated fill value
    auto newFillOp = linalg::FillOp::create(rewriter, truncfOp.getLoc(),
                                            ValueRange{truncatedFillValue},
                                            ValueRange{newEmptyOp.getResult()});
    fusedInit = newFillOp.getResult(0);
  } else {
    // For other cases (e.g., tensor.empty), create a new empty tensor
    fusedInit =
        tensor::EmptyOp::create(rewriter, truncfOp.getLoc(),
                                producerInitType.getShape(), truncatedType);
  }

  auto fusedOp = linalg::GenericOp::create(
      rewriter, producerOp.getLoc(), TypeRange{fusedInitType},
      producerOp.getDpsInputs(), ValueRange{fusedInit},
      producerOp.getIndexingMapsArray(), producerOp.getIteratorTypesArray());

  // Clone the producer region directly - this preserves all types and
  // operations
  rewriter.cloneRegionBefore(producerOp->getRegion(0), fusedOp.getRegion(),
                             fusedOp.getRegion().begin());

  Block *clonedBody = &fusedOp.getRegion().front();

  // Get the original type of the output argument before we change it
  size_t numInputs = producerOp.getDpsInputs().size();
  BlockArgument outputArg = clonedBody->getArgument(numInputs);
  Type originalOutputType = outputArg.getType();

  // Change the output block argument type to match the truncated output
  outputArg.setType(truncatedType);

  // If the producer uses its output argument (e.g., for accumulation in
  // matmul), we need to insert extf operations where the argument is used
  if (producerOp.payloadUsesValueFromOperand(producerOp.getDpsInitOperand(0))) {
    // Collect all uses of the output argument before we modify them
    SmallVector<OpOperand *> outputArgUses;
    for (OpOperand &use : outputArg.getUses()) {
      outputArgUses.push_back(&use);
    }

    // For each use of the output argument, insert an extf to cast it back to
    // original type
    for (OpOperand *use : outputArgUses) {
      Operation *user = use->getOwner();
      // Skip if the user is the yield operation we're about to modify
      if (isa<linalg::YieldOp>(user))
        continue;

      rewriter.setInsertionPoint(user);
      auto extfOp = arith::ExtFOp::create(rewriter, fusedOp.getLoc(),
                                          originalOutputType, outputArg);
      use->set(extfOp.getResult());
    }
  }

  // Now add the truncf before the terminator and update the yield
  auto yieldOp = cast<linalg::YieldOp>(clonedBody->getTerminator());
  Value yieldValue = yieldOp.getValues()[0];

  rewriter.setInsertionPoint(yieldOp);
  auto truncfOpInBody = arith::TruncFOp::create(rewriter, fusedOp.getLoc(),
                                                truncatedType, yieldValue);

  // Update the yield to use the truncated value
  yieldOp.getValuesMutable().assign(truncfOpInBody.getResult());

  // Replace uses of truncf op's output with the fused op's output
  rewriter.replaceAllUsesWith(truncfOutput, fusedOp.getResult(0));

  // Erase both original operations
  rewriter.eraseOp(truncfOp);
  rewriter.eraseOp(producerOp);

  return fusedOp;
}

DiagnosedSilenceableFailure
transform::FuseTruncfLinalgOp::apply(transform::TransformRewriter &rewriter,
                                     transform::TransformResults &results,
                                     transform::TransformState &state) {

  SmallVector<Operation *> truncfOps =
      llvm::to_vector(state.getPayloadOps(getTruncfOp()));
  SmallVector<Operation *> producerOps =
      llvm::to_vector(state.getPayloadOps(getProducerOp()));

  if (truncfOps.size() != 1 || producerOps.size() != 1) {
    return emitDefiniteFailure()
           << "requires exactly one truncf_op and one producer_op handle";
  }

  auto truncfLinalgOp = dyn_cast_if_present<linalg::LinalgOp>(truncfOps[0]);
  auto producerLinalgOp = dyn_cast_if_present<linalg::LinalgOp>(producerOps[0]);

  if (!truncfLinalgOp || !producerLinalgOp) {
    return emitDefiniteFailure() << "both operations must be linalg operations";
  }

  // Check condition 1: truncf op contains only arith.truncf
  if (!containsOnlyTruncfOp(truncfLinalgOp)) {
    return emitDefiniteFailure()
           << "truncf_op must contain only arith.truncf in its body";
  }

  // Check condition 2: producer op produces result consumed by truncf op
  if (!producesResultForOp(producerLinalgOp, truncfLinalgOp)) {
    return emitDefiniteFailure() << "producer_op must produce a result that "
                                    "is consumed by truncf_op";
  }

  // Perform the fusion: create a fused generic, then replace it with a
  // linalg.matmul that has the fused output type (bf16). LLVM 23's
  // specialize rejects generics with output casts, so we bypass it by
  // directly creating the matmul with the fused type.
  FailureOr<linalg::GenericOp> fusedOp =
      fuseTruncfIntoProducer(rewriter, producerLinalgOp, truncfLinalgOp);
  if (failed(fusedOp)) {
    return emitDefiniteFailure() << "failed to fuse the operations";
  }

  // Specialization does not take a generic whose output is cast (truncf before
  // the yield). If the fused op is a matmul, build the linalg.matmul here; its
  // body is in the output element type, and f32 accumulation is left to
  // vectorization. Any other fused op stays a generic.
  auto isMatmul = [&](linalg::GenericOp op) {
    return linalg::isaContractionOpInterface(op) &&
           op.getIndexingMapsArray() ==
               linalg::MatmulOp::getDefaultIndexingMaps(op.getContext());
  };
  if (isMatmul(*fusedOp)) {
    rewriter.setInsertionPoint(*fusedOp);
    auto matmulOp = linalg::MatmulOp::create(
        rewriter, fusedOp->getLoc(), fusedOp->getResultTypes(),
        ValueRange{fusedOp->getDpsInputs()[0], fusedOp->getDpsInputs()[1]},
        ValueRange{fusedOp->getDpsInits()[0]});
    rewriter.replaceOp(*fusedOp, matmulOp->getResults());

    SmallVector<Operation *> resultOps = {matmulOp.getOperation()};
    results.set(llvm::cast<OpResult>(getFusedOp()), resultOps);
    return DiagnosedSilenceableFailure::success();
  }

  // For non-matmul cases (1D, etc.), return the generic as-is.
  SmallVector<Operation *> resultOps = {*fusedOp};
  results.set(llvm::cast<OpResult>(getFusedOp()), resultOps);
  return DiagnosedSilenceableFailure::success();
}

void transform::FuseTruncfLinalgOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  consumesHandle(getTruncfOpMutable(), effects);
  consumesHandle(getProducerOpMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

//===----------------------------------------------------------------------===//
// ReuseInputAsInitOp
//===----------------------------------------------------------------------===//

// Returns true if `v` is a region iter_arg of the scf.for that directly
// contains `op`, and `op` is its only user.
static bool carriedOnlyInto(Value v, Operation *op) {
  auto arg = dyn_cast<BlockArgument>(v);
  auto loop = dyn_cast_if_present<scf::ForOp>(op->getParentOp());
  if (!arg || !loop || arg.getOwner() != loop.getBody() ||
      !llvm::is_contained(loop.getRegionIterArgs(), arg))
    return false;
  return llvm::all_of(arg.getUsers(),
                      [&](Operation *user) { return user == op; });
}

DiagnosedSilenceableFailure transform::ReuseInputAsInitOp::applyToOne(
    transform::TransformRewriter &rewriter, linalg::LinalgOp target,
    transform::ApplyToEachResultList &results,
    transform::TransformState &state) {
  if (getCarried()) {
    // A target without a carried input is left unchanged.
    bool any = target.hasPureTensorSemantics() &&
               target.getNumDpsInits() == 1 &&
               target.getNumParallelLoops() == target.getNumLoops() &&
               !target.payloadUsesValueFromOperand(target.getDpsInitOperand(0));
    if (any) {
      OpOperand *out = target.getDpsInitOperand(0);
      any = llvm::any_of(target.getDpsInputOperands(), [&](OpOperand *in) {
        return in->get().getType() == out->get().getType() &&
               target.getMatchingIndexingMap(in) ==
                   target.getMatchingIndexingMap(out) &&
               carriedOnlyInto(in->get(), target);
      });
    }
    if (!any) {
      results.push_back(target);
      return DiagnosedSilenceableFailure::success();
    }
  }
  if (!target.hasPureTensorSemantics() || target.getNumDpsInits() != 1)
    return emitDefaultSilenceableFailure(target)
           << "expected a linalg op on tensors with one output";
  if (target.getNumParallelLoops() != target.getNumLoops())
    return emitDefaultSilenceableFailure(target)
           << "expected only parallel iterators";
  OpOperand *out = target.getDpsInitOperand(0);
  if (target.payloadUsesValueFromOperand(out))
    return emitDefaultSilenceableFailure(target) << "the output is read";

  auto fits = [&](OpOperand *in) {
    return in->get().getType() == out->get().getType() &&
           target.getMatchingIndexingMap(in) ==
               target.getMatchingIndexingMap(out) &&
           (!getCarried() || carriedOnlyInto(in->get(), target));
  };
  OpOperand *in = nullptr;
  if (std::optional<uint64_t> i = getInput()) {
    if (*i >= static_cast<uint64_t>(target.getNumDpsInputs()))
      return emitDefaultSilenceableFailure(target)
             << "input " << *i << " is out of range";
    in = target.getDpsInputOperand(*i);
    if (!fits(in))
      return emitDefaultSilenceableFailure(target)
             << "input " << *i
             << " differs from the output in type or indexing map";
  } else {
    auto inputs = target.getDpsInputOperands();
    auto it = llvm::find_if(inputs, fits);
    if (it == inputs.end())
      return emitDefaultSilenceableFailure(target)
             << "no input has the output's type and indexing map";
    in = *it;
  }
  // The body reads the value through the output, so that after tiling the
  // read and the write are the same slice. The input stays: dropping it is
  // left to the erase_unnecessary_inputs patterns, as it changes the op's
  // operand list.
  rewriter.modifyOpInPlace(target, [&] {
    out->set(in->get());
    rewriter.replaceAllUsesWith(target.getMatchingBlockArgument(in),
                                target.getMatchingBlockArgument(out));
  });
  results.push_back(target);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// VectorTypeCastOp
//===----------------------------------------------------------------------===//

/// Helper function to create cast operations for both scalar and vector types
static Value createTypeCast(OpBuilder &builder, Location loc, Value input,
                            Type targetElementType, bool isExtension) {
  Type inputType = input.getType();

  // Determine the source element type and target type
  Type sourceElementType;
  Type targetType;

  if (auto inputVectorType = dyn_cast_if_present<VectorType>(inputType)) {
    // Handle vector types
    sourceElementType = inputVectorType.getElementType();
    targetType = VectorType::get(inputVectorType.getShape(), targetElementType);
  } else {
    // Handle scalar types
    sourceElementType = inputType;
    targetType = targetElementType;
  }

  // Create the appropriate cast operation based on element types and operation
  if (isExtension) {
    // Extension: narrow to wide type
    if (isa<FloatType>(sourceElementType) &&
        isa<FloatType>(targetElementType)) {
      return arith::ExtFOp::create(builder, loc, targetType, input);
    } else if (isa<IntegerType>(sourceElementType) &&
               isa<IntegerType>(targetElementType)) {
      // For integer types, use sign extension
      return arith::ExtSIOp::create(builder, loc, targetType, input);
    }
  } else {
    // Truncation: wide to narrow type
    if (isa<FloatType>(sourceElementType) &&
        isa<FloatType>(targetElementType)) {
      return arith::TruncFOp::create(builder, loc, targetType, input);
    } else if (isa<IntegerType>(sourceElementType) &&
               isa<IntegerType>(targetElementType)) {
      return arith::TruncIOp::create(builder, loc, targetType, input);
    }
  }

  // If no cast is needed or supported, return the original value
  return input;
}

/// Helper function to determine if a cast is an extension (narrow to wide)
static bool isExtensionCast(Type fromType, Type toType) {
  // Use getIntOrFloatBitWidth for both integer and float types
  unsigned fromWidth = fromType.getIntOrFloatBitWidth();
  unsigned toWidth = toType.getIntOrFloatBitWidth();

  // Extension is when we go from smaller to larger bit width
  return fromWidth < toWidth;
}

/// Helper function to apply vector type casting to a single operation
static FailureOr<Operation *> applyVectorTypeCastToOp(
    Operation *op, Type targetElementType, ArrayRef<int64_t> inputIndicesToCast,
    ArrayRef<int64_t> outputIndicesToCast, RewriterBase &rewriter) {

  // Skip if operation doesn't have vector operands or results
  bool hasVectorOperands = false;
  bool hasVectorResults = false;
  bool needsTransformation = false;

  // Determine if we should cast all inputs/outputs (default behavior)
  bool castAllInsAndOuts =
      inputIndicesToCast.empty() && outputIndicesToCast.empty();

  // Create sets for quick lookup of indices to cast
  llvm::SmallDenseSet<int64_t> inputIndicesToCastSet(inputIndicesToCast.begin(),
                                                     inputIndicesToCast.end());
  llvm::SmallDenseSet<int64_t> outputIndicesToCastSet(
      outputIndicesToCast.begin(), outputIndicesToCast.end());

  // Check if ALL vector operands and results have exactly one element
  // If so, skip casting this operation entirely
  bool allVectorsAreSingleElement = true;
  bool hasAnyVectors = false;

  for (auto [idx, operand] : llvm::enumerate(op->getOperands())) {
    if (auto vectorType = dyn_cast_if_present<VectorType>(operand.getType())) {
      hasAnyVectors = true;
      if (vectorType.getNumElements() != 1) {
        allVectorsAreSingleElement = false;
      }
    }
  }

  for (auto [idx, result] : llvm::enumerate(op->getResults())) {
    if (auto vectorType = dyn_cast_if_present<VectorType>(result.getType())) {
      hasAnyVectors = true;
      if (vectorType.getNumElements() != 1) {
        allVectorsAreSingleElement = false;
      }
    }
  }

  // Skip the entire operation if all vectors are single-element
  if (hasAnyVectors && allVectorsAreSingleElement) {
    return failure();
  }

  for (auto [idx, operand] : llvm::enumerate(op->getOperands())) {
    if (auto vectorType = dyn_cast_if_present<VectorType>(operand.getType())) {
      hasVectorOperands = true;
      bool shouldCast =
          castAllInsAndOuts || inputIndicesToCastSet.contains((int64_t)idx);
      if (shouldCast && vectorType.getElementType() != targetElementType) {
        needsTransformation = true;
      }
    }
  }

  for (auto [idx, result] : llvm::enumerate(op->getResults())) {
    if (auto vectorType = dyn_cast_if_present<VectorType>(result.getType())) {
      hasVectorResults = true;
      bool shouldCast =
          castAllInsAndOuts || outputIndicesToCastSet.contains((int64_t)idx);
      if (shouldCast && vectorType.getElementType() != targetElementType) {
        needsTransformation = true;
      }
    }
  }

  if (!hasVectorOperands && !hasVectorResults) {
    return failure();
  }

  if (!needsTransformation) {
    return failure();
  }

  auto loc = op->getLoc();
  rewriter.setInsertionPoint(op);

  // A reduction's scalar accumulator is cast with its vector, as its scalar
  // result is below: the op requires the three to agree. (Other scalars, as
  // a select's condition, keep their type.)
  Type vectorElementType;
  if (isa<vector::MultiDimReductionOp, vector::ReductionOp>(op))
    for (Value operand : op->getOperands())
      if (auto vectorType = dyn_cast<VectorType>(operand.getType())) {
        vectorElementType = vectorType.getElementType();
        break;
      }

  // Cast input operands to target type (selectively)
  SmallVector<Value> newOperands;
  SmallVector<Type> originalOperandTypes;

  for (auto [idx, operand] : llvm::enumerate(op->getOperands())) {
    originalOperandTypes.push_back(operand.getType());

    if (operand.getType() == vectorElementType &&
        vectorElementType != targetElementType &&
        (castAllInsAndOuts || inputIndicesToCastSet.contains((int64_t)idx))) {
      bool isExt = isExtensionCast(vectorElementType, targetElementType);
      newOperands.push_back(
          createTypeCast(rewriter, loc, operand, targetElementType, isExt));
    } else if (auto vectorType =
                   dyn_cast_if_present<VectorType>(operand.getType())) {
      Type currentElementType = vectorType.getElementType();
      bool shouldCast =
          castAllInsAndOuts || inputIndicesToCastSet.contains((int64_t)idx);

      if (shouldCast && currentElementType != targetElementType) {
        bool isExt = isExtensionCast(currentElementType, targetElementType);
        Value castOperand =
            createTypeCast(rewriter, loc, operand, targetElementType, isExt);
        newOperands.push_back(castOperand);
      } else {
        newOperands.push_back(operand);
      }
    } else {
      newOperands.push_back(operand);
    }
  }

  // Determine new result types using target element type (selectively)
  SmallVector<Type> newResultTypes;
  SmallVector<Type> originalResultTypes;

  for (auto [idx, resultType] : llvm::enumerate(op->getResultTypes())) {
    originalResultTypes.push_back(resultType);

    if (auto vectorType = dyn_cast_if_present<VectorType>(resultType)) {
      bool shouldCast =
          castAllInsAndOuts || outputIndicesToCastSet.contains((int64_t)idx);

      // Note: We DO change the result type even for single-element vectors
      // to maintain type consistency with the operation's inputs
      if (shouldCast) {
        auto newVectorType =
            VectorType::get(vectorType.getShape(), targetElementType);
        newResultTypes.push_back(newVectorType);
      } else {
        newResultTypes.push_back(resultType);
      }
    } else {
      // Handle scalar result types (e.g., for vector.reduction)
      // For operations like vector.reduction, the scalar result type must match
      // the input vector's element type
      bool shouldCast =
          castAllInsAndOuts || outputIndicesToCastSet.contains((int64_t)idx);

      if (shouldCast &&
          (isa<FloatType>(resultType) || isa<IntegerType>(resultType))) {
        // Change scalar result type to match target element type
        newResultTypes.push_back(targetElementType);
      } else {
        newResultTypes.push_back(resultType);
      }
    }
  }

  // Clone the operation with new operands and result types
  OperationState newState(loc, op->getName());
  newState.addOperands(newOperands);
  newState.addTypes(newResultTypes);
  newState.addAttributes(op->getAttrs());

  // Clone regions if any
  for (Region &region : op->getRegions()) {
    Region *newRegion = newState.addRegion();
    rewriter.cloneRegionBefore(region, *newRegion, newRegion->begin());
  }

  Operation *newOp = rewriter.create(newState);

  // Cast results back to original types (selectively)
  SmallVector<Value> finalResults;
  for (auto [idx, pair] :
       llvm::enumerate(llvm::zip(originalResultTypes, newOp->getResults()))) {
    auto [originalType, newResult] = pair;

    Type originalElementType = originalType;

    if (auto originalVectorType =
            dyn_cast_if_present<VectorType>(originalType)) {
      originalElementType = originalVectorType.getElementType();
    }

    bool shouldCast =
        castAllInsAndOuts || outputIndicesToCastSet.contains((int64_t)idx);

    if (shouldCast && originalElementType != targetElementType) {
      bool isExt = isExtensionCast(targetElementType, originalElementType);
      Value castResult =
          createTypeCast(rewriter, loc, newResult, originalElementType, isExt);
      finalResults.push_back(castResult);
    } else {
      finalResults.push_back(newResult);
    }
  }

  // Replace the original operation
  rewriter.replaceOp(op, finalResults);
  return newOp;
}

DiagnosedSilenceableFailure
transform::VectorTypeCastOp::apply(transform::TransformRewriter &rewriter,
                                   transform::TransformResults &results,
                                   transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  Type targetElementType = getTargetElementType();

  // Extract input and output indices from attributes
  SmallVector<int64_t> inputIndicesToCast =
      extractFromIntegerArrayAttr<int64_t>(getInputIndices());
  SmallVector<int64_t> outputIndicesToCast =
      extractFromIntegerArrayAttr<int64_t>(getOutputIndices());

  SmallVector<Operation *> transformedOps;

  for (Operation *target : targets) {
    // Check if this operation has vector operands or results
    bool hasVectorTypes = false;
    for (Value operand : target->getOperands()) {
      if (isa<VectorType>(operand.getType())) {
        hasVectorTypes = true;
        break;
      }
    }
    if (!hasVectorTypes) {
      for (Value result : target->getResults()) {
        if (isa<VectorType>(result.getType())) {
          hasVectorTypes = true;
          break;
        }
      }
    }

    if (!hasVectorTypes) {
      return emitDefiniteFailure()
             << "target operation must have vector operands or results, but "
                "operation '"
             << target->getName()
             << "' operates on scalar types. Vector type casting "
             << "can only be applied to operations that work with vector "
                "types.";
    }

    // Check if this operation has vector types that need casting
    bool needsTransformation = false;
    for (Value operand : target->getOperands()) {
      if (auto vectorType =
              dyn_cast_if_present<VectorType>(operand.getType())) {
        if (vectorType.getElementType() != targetElementType) {
          needsTransformation = true;
          break;
        }
      }
    }
    if (!needsTransformation) {
      for (Value result : target->getResults()) {
        if (auto vectorType =
                dyn_cast_if_present<VectorType>(result.getType())) {
          if (vectorType.getElementType() != targetElementType) {
            needsTransformation = true;
            break;
          }
        }
      }
    }

    if (needsTransformation) {
      // Apply transformation directly to the target operation with selective
      // casting
      FailureOr<Operation *> castedOpOnVector =
          applyVectorTypeCastToOp(target, targetElementType, inputIndicesToCast,
                                  outputIndicesToCast, rewriter);
      if (failed(castedOpOnVector)) {
        // Operation was skipped (e.g., all vectors are single-element)
        // This is not an error, just add the original operation unchanged
        transformedOps.push_back(target);
      } else {
        transformedOps.push_back(*castedOpOnVector);
      }
    } else {
      transformedOps.push_back(target);
    }
  }

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// EliminateRedundantVectorTransfersOp
//===----------------------------------------------------------------------===//

/// Check if two vector.transfer_read operations read the same data. Operands
/// match if they are the same value or come from identical pure ops, such as
/// two affine.apply ops with the same map and operands.
static bool areIdenticalReads(vector::TransferReadOp read1,
                              vector::TransferReadOp read2) {
  auto sameValue = [](Value a, Value b) {
    if (a == b)
      return success();
    auto resA = dyn_cast<OpResult>(a);
    auto resB = dyn_cast<OpResult>(b);
    if (!resA || !resB || resA.getResultNumber() != resB.getResultNumber())
      return failure();
    Operation *defA = resA.getOwner();
    Operation *defB = resB.getOwner();
    return success(isPure(defA) && isPure(defB) &&
                   OperationEquivalence::isEquivalentTo(
                       defA, defB, OperationEquivalence::exactValueMatch,
                       /*markEquivalent=*/nullptr,
                       OperationEquivalence::IgnoreLocations));
  };
  return OperationEquivalence::isEquivalentTo(
      read1, read2, sameValue, /*markEquivalent=*/nullptr,
      OperationEquivalence::IgnoreLocations);
}

/// Check if there are any writes to the memref between two operations
static bool hasWritesBetweenReads(vector::TransferReadOp firstRead,
                                  vector::TransferReadOp secondRead,
                                  LocalAliasAnalysis &aliasAnalysis) {
  Value sourceMemref = firstRead.getBase();

  // Get the block containing both reads
  Block *block = firstRead->getBlock();
  if (block != secondRead->getBlock())
    return true; // Conservative: assume writes if in different blocks

  // Find the operations between the two reads
  auto firstIt = firstRead->getIterator();
  auto secondIt = secondRead->getIterator();

  // Iterate from first read to second read
  for (auto it = ++firstIt; it != secondIt; ++it) {
    Operation *op = &(*it);

    // Ops without declared effects (calls, ops with regions) may write.
    auto memInterface = dyn_cast_if_present<MemoryEffectOpInterface>(op);
    if (!memInterface)
      return true;

    SmallVector<MemoryEffects::EffectInstance> effects;
    memInterface.getEffects(effects);

    for (auto &effect : effects) {
      if (!isa<MemoryEffects::Write>(effect.getEffect()))
        continue;

      Value effectValue = effect.getValue();
      if (!effectValue)
        return true; // Unknown write target, be conservative

      if (!aliasAnalysis.alias(effectValue, sourceMemref).isNo())
        return true;
    }
  }

  return false;
}

namespace {
static bool mayWriteBetween(Operation *from, Operation *to, Value root,
                            vector::TransferReadOp rd);
} // namespace

// Forwards a contiguous vector write to a later read of the same elements of
// the same allocation (through any reshaping views), with nothing between
// that may write the allocation: in the read's block, or before an scf.for
// or scf.if around it that writes the allocation nowhere. Then erases the
// writes to allocations nothing reads any more.
//
// (Upstream's store-to-load forwarding, vector::transferOpflowOpt, follows
// the same view only, and sees the writes through that value only: on
// function arguments, which may alias, it would forward past a write through
// another argument. This keeps to the function's own allocations.)
static void forwardThroughViews(RewriterBase &rewriter, Operation *root) {
  SmallVector<vector::TransferReadOp> reads;
  root->walk([&](vector::TransferReadOp r) { reads.push_back(r); });
  for (vector::TransferReadOp r : reads) {
    auto ra = getContiguousAccess(r);
    if (!ra)
      continue;
    Operation *first = r; // the earliest op looked at so far
    while (true) {
      Operation *op = first->getPrevNode();
      if (!op) {
        // The start of a loop's or branch's body: on before the loop or
        // branch if nothing in it may write the allocation (what its body's
        // first op sees, every iteration sees).
        Operation *parent = first->getParentOp();
        if (parent == root || !isa<scf::ForOp, scf::IfOp>(parent) ||
            mayWriteBetween(parent, parent->getNextNode(), ra->base, nullptr))
          break;
        first = parent;
        continue;
      }
      first = op;
      if (auto w = dyn_cast<vector::TransferWriteOp>(op)) {
        auto wa = getContiguousAccess(w);
        if (wa && wa->base == ra->base && wa->offset == ra->offset &&
            wa->length == ra->length) {
          rewriter.setInsertionPoint(r);
          Value v = w.getVector();
          if (v.getType() != r.getVectorType())
            v = vector::ShapeCastOp::create(rewriter, r.getLoc(),
                                            r.getVectorType(), v);
          rewriter.replaceOp(r, v);
          break;
        }
      }
      if (mayWriteBetween(op, op->getNextNode(), ra->base, nullptr))
        break;
    }
  }
  // the writes to allocations that are no longer read
  SmallVector<Value> bases;
  root->walk([&](Operation *op) {
    if (isa<memref::AllocOp, memref::AllocaOp>(op))
      bases.push_back(op->getResult(0));
  });
  for (Value base : bases) {
    SmallVector<Operation *> writes;
    SmallVector<Value> work{base};
    bool read = false;
    while (!work.empty() && !read) {
      Value v = work.pop_back_val();
      for (Operation *user : v.getUsers()) {
        if (auto w = dyn_cast<vector::TransferWriteOp>(user);
            w && w.getBase() == v) {
          writes.push_back(user);
        } else if (isa<memref::DeallocOp>(user)) {
        } else if (auto view = dyn_cast<ViewLikeOpInterface>(user);
                   view && view.getViewSource() == v) {
          work.push_back(user->getResult(0));
        } else {
          read = true;
          break;
        }
      }
    }
    if (!read)
      for (Operation *w : writes)
        rewriter.eraseOp(w);
  }
}

DiagnosedSilenceableFailure
transform::EliminateRedundantVectorTransfersOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  SmallVector<Operation *> transformedOps;
  int eliminatedCount = 0;
  LocalAliasAnalysis aliasAnalysis;

  for (Operation *target : targets) {
    // Collect all vector.transfer_read operations in this target
    SmallVector<vector::TransferReadOp> transferReads;
    target->walk([&](vector::TransferReadOp readOp) {
      transferReads.push_back(readOp);
    });

    // Track which reads have been eliminated
    llvm::SmallDenseSet<Operation *> eliminated;

    // Compare each pair of reads
    for (size_t i = 0; i < transferReads.size(); ++i) {
      if (eliminated.contains(transferReads[i]))
        continue;

      for (size_t j = i + 1; j < transferReads.size(); ++j) {
        if (eliminated.contains(transferReads[j]))
          continue;

        vector::TransferReadOp firstRead = transferReads[i];
        vector::TransferReadOp secondRead = transferReads[j];

        // Check if the reads are identical
        if (!areIdenticalReads(firstRead, secondRead))
          continue;

        // Check if there are writes between them
        if (hasWritesBetweenReads(firstRead, secondRead, aliasAnalysis))
          continue;

        // Replace the second read with the result of the first read
        rewriter.replaceAllUsesWith(secondRead.getResult(),
                                    firstRead.getResult());
        rewriter.eraseOp(secondRead);
        eliminated.insert(secondRead);
        eliminatedCount++;
      }
    }
    forwardThroughViews(rewriter, target);

    transformedOps.push_back(target);
  }

  if (eliminatedCount > 0) {
    LLVM_DEBUG(llvm::dbgs() << "Eliminated " << eliminatedCount
                            << " redundant vector.transfer_read operations\n");
  }

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// FlattenForIterArgsOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::FlattenForIterArgsOp::apply(transform::TransformRewriter &rewriter,
                                       transform::TransformResults &results,
                                       transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  SmallVector<Operation *> transformedOps;

  for (Operation *target : targets) {
    auto forOp = dyn_cast_if_present<scf::ForOp>(target);
    if (!forOp) {
      return emitDefiniteFailure() << "target must be an scf.for operation";
    }

    auto shapeCast = [](OpBuilder &b, Location loc, Type type, Value v) {
      return vector::ShapeCastOp::create(b, loc, type, v).getResult();
    };
    SmallVector<Value> flatInits;
    rewriter.setInsertionPoint(forOp);
    for (Value init : forOp.getInitArgs()) {
      auto vecType = dyn_cast<VectorType>(init.getType());
      if (!vecType || vecType.getRank() <= 1) {
        flatInits.push_back(nullptr);
        continue;
      }
      auto flatType =
          VectorType::get({vecType.getNumElements()}, vecType.getElementType());
      flatInits.push_back(shapeCast(rewriter, forOp.getLoc(), flatType, init));
    }
    // Last to first, so the casts each call adds inside the loop and after it
    // come out in iter_arg order.
    for (int i = flatInits.size() - 1; i >= 0; --i) {
      if (!flatInits[i])
        continue;
      rewriter.setInsertionPoint(forOp);
      SmallVector<Value> newResults = scf::replaceAndCastForOpIterArg(
          rewriter, forOp, forOp.getInitArgsMutable()[i], flatInits[i],
          shapeCast);
      auto newForOp = newResults[i]
                          .getDefiningOp<vector::ShapeCastOp>()
                          .getSource()
                          .getDefiningOp<scf::ForOp>();
      rewriter.replaceOp(forOp, newResults);
      forOp = newForOp;
    }

    transformedOps.push_back(forOp.getOperation());
  }

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// HoistVectorTransferPointersOp
//===----------------------------------------------------------------------===//

namespace {
/// Check if a value depends on the given loop induction variable
bool dependsOnLoopIVForHoist(Value val, Value loopIV);

// The coefficient of `forOp`'s induction variable in `v`, when `v` is that
// variable times a constant plus values defined outside the loop;
// std::nullopt otherwise.
std::optional<int64_t> linearIVCoefficient(Value v, scf::ForOp forOp) {
  Value iv = forOp.getInductionVar();
  if (!v.getType().isIndex())
    return std::nullopt;
  AffineMap map;
  ValueDimList operands;
  auto stop = [&](Value x, std::optional<int64_t>, ValueBoundsConstraintSet &) {
    return x == iv || forOp.isDefinedOutsideOfLoop(x);
  };
  if (failed(ValueBoundsConstraintSet::computeBound(
          map, operands, presburger::BoundType::EQ,
          ValueBoundsConstraintSet::Variable(v), stop)))
    return std::nullopt;
  // Linear: one column per operand and the constant, no mod or div columns.
  std::vector<SmallVector<int64_t, 8>> flat;
  if (map.getNumResults() != 1 || failed(getFlattenedAffineExprs(map, &flat)) ||
      flat[0].size() != map.getNumInputs() + 1)
    return std::nullopt;
  int64_t coefficient = 0;
  for (auto [pos, operand] : llvm::enumerate(operands))
    if (operand.first == iv)
      coefficient += flat[0][pos];
  return coefficient;
}

// Whether `v` can be computed before `forOp` for its first iteration: every
// value it is computed from inside the loop is the induction variable or
// produced by ops (not loop-carried block arguments).
bool isComputableAtLowerBound(Value v, scf::ForOp forOp) {
  if (v == forOp.getInductionVar())
    return true;
  Operation *def = v.getDefiningOp();
  if (!def)
    return !forOp->isAncestor(cast<BlockArgument>(v).getOwner()->getParentOp());
  if (!forOp->isAncestor(def))
    return true;
  // Cloned before the loop, it runs even when the loop does not: only pure
  // ops.
  if (def->getNumRegions() != 0 || !isPure(def))
    return false;
  return llvm::all_of(def->getOperands(), [&](Value operand) {
    return isComputableAtLowerBound(operand, forOp);
  });
}

// `v` as of the first iteration of `forOp`: its computation cloned before the
// loop (at the rewriter's insertion point) with the induction variable
// replaced by the lower bound. Requires isComputableAtLowerBound.
Value cloneAtLowerBound(Value v, scf::ForOp forOp, RewriterBase &rewriter,
                        IRMapping &mapping) {
  if (v == forOp.getInductionVar())
    return forOp.getLowerBound();
  if (Value mapped = mapping.lookupOrNull(v))
    return mapped;
  Operation *def = v.getDefiningOp();
  if (!def || !forOp->isAncestor(def))
    return v;
  for (Value operand : def->getOperands())
    mapping.map(operand, cloneAtLowerBound(operand, forOp, rewriter, mapping));
  Operation *clone = rewriter.clone(*def, mapping);
  return clone->getResult(cast<OpResult>(v).getResultNumber());
}

// `base`, a contiguous row-major memref, collapsed to rank 1.
Value collapseToRank1(RewriterBase &rewriter, Location loc, Value base) {
  auto type = cast<MemRefType>(base.getType());
  if (type.getRank() <= 1)
    return base;
  ReassociationIndices all =
      llvm::to_vector(llvm::seq<int64_t>(0, type.getRank()));
  return memref::CollapseShapeOp::create(rewriter, loc, base,
                                         ArrayRef<ReassociationIndices>{all});
}

// Indices of `type` to the element offset they address, from its strides.
AffineMap linearIndexMap(MemRefType type) {
  MLIRContext *ctx = type.getContext();
  AffineExpr e = getAffineConstantExpr(0, ctx);
  for (auto [i, stride] : llvm::enumerate(type.getStridesAndOffset().first))
    e = e + getAffineDimExpr(i, ctx) * stride;
  return AffineMap::get(type.getRank(), 0, e);
}

// The distance, in elements of `type`, from the address of `b` to that of
// `a` on the first trip of `forOp`, if it is a constant.
std::optional<int64_t> constantOffsetBetween(MemRefType type, ArrayRef<Value> a,
                                             ArrayRef<Value> b,
                                             scf::ForOp forOp) {
  auto lb = getConstantIntValue(forOp.getLowerBound());
  if (!lb)
    return std::nullopt;
  AffineMap lin = linearIndexMap(type);
  unsigned n = lin.getNumDims();
  MLIRContext *ctx = forOp.getContext();
  AffineExpr ea = lin.getResult(0);
  AffineExpr eb = lin.getResult(0).shiftDims(n, n);
  AffineMap map = AffineMap::get(2 * n, 0, ea - eb, ctx);
  SmallVector<Value> operands(a.begin(), a.end());
  operands.append(b.begin(), b.end());
  affine::fullyComposeAffineMapAndOperands(&map, &operands);
  affine::canonicalizeMapAndOperands(&map, &operands);
  Value iv = forOp.getInductionVar();
  SmallVector<AffineExpr> dims, syms;
  for (unsigned d = 0; d < map.getNumDims(); ++d)
    dims.push_back(operands[d] == iv ? getAffineConstantExpr(*lb, ctx)
                                     : getAffineDimExpr(d, ctx));
  for (unsigned k = 0; k < map.getNumSymbols(); ++k)
    syms.push_back(operands[map.getNumDims() + k] == iv
                       ? getAffineConstantExpr(*lb, ctx)
                       : getAffineSymbolExpr(k, ctx));
  auto c = dyn_cast<AffineConstantExpr>(
      simplifyAffineExpr(map.getResult(0).replaceDimsAndSymbols(dims, syms),
                         map.getNumDims(), map.getNumSymbols()));
  if (!c)
    return std::nullopt;
  return c.getValue();
}

// How many elements of `type` the address of `indices` moves per trip of
// `forOp`, if that is the same constant on every trip even though no single
// index is linear in the induction variable (as with a delinearized induction
// variable); std::nullopt otherwise. Needs constant loop bounds.
std::optional<int64_t> constantOffsetPerTrip(MemRefType type,
                                             ArrayRef<Value> indices,
                                             scf::ForOp forOp) {
  auto lb = getConstantIntValue(forOp.getLowerBound());
  auto ub = getConstantIntValue(forOp.getUpperBound());
  auto step = getConstantIntValue(forOp.getStep());
  if (!lb || !ub || !step || *step <= 0 || *ub <= *lb ||
      (*ub - *lb) / *step > 4096)
    return std::nullopt;
  AffineMap map = linearIndexMap(type);
  SmallVector<Value> operands(indices.begin(), indices.end());
  affine::fullyComposeAffineMapAndOperands(&map, &operands);
  affine::canonicalizeMapAndOperands(&map, &operands);
  Value iv = forOp.getInductionVar();
  for (Value o : operands)
    if (o != iv && !forOp.isDefinedOutsideOfLoop(o))
      return std::nullopt;
  MLIRContext *ctx = forOp.getContext();
  unsigned nd = map.getNumDims(), ns = map.getNumSymbols();
  auto at = [&](int64_t v) {
    SmallVector<AffineExpr> dims, syms;
    for (unsigned d = 0; d < nd; ++d)
      dims.push_back(operands[d] == iv ? getAffineConstantExpr(v, ctx)
                                       : getAffineDimExpr(d, ctx));
    for (unsigned k = 0; k < ns; ++k)
      syms.push_back(operands[nd + k] == iv ? getAffineConstantExpr(v, ctx)
                                            : getAffineSymbolExpr(k, ctx));
    return map.getResult(0).replaceDimsAndSymbols(dims, syms);
  };
  AffineExpr first = at(*lb);
  std::optional<int64_t> perTrip;
  int64_t trip = 1;
  for (int64_t v = *lb + *step; v < *ub; v += *step, ++trip) {
    auto delta =
        dyn_cast<AffineConstantExpr>(simplifyAffineExpr(at(v) - first, nd, ns));
    if (!delta)
      return std::nullopt;
    if (!perTrip)
      perTrip = delta.getValue();
    if (delta.getValue() != trip * *perTrip)
      return std::nullopt;
  }
  return perTrip.value_or(0);
}

bool dependsOnLoopIVForHoist(Value val, Value loopIV) {
  if (val == loopIV)
    return true;

  // Check if the value is defined by an affine.apply that uses the loop IV
  if (auto affineOp = val.getDefiningOp<affine::AffineApplyOp>()) {
    for (Value operand : affineOp.getMapOperands()) {
      if (dependsOnLoopIVForHoist(operand, loopIV))
        return true;
    }
  }

  // Check for arithmetic operations
  if (auto defOp = val.getDefiningOp()) {
    for (Value operand : defOp->getOperands()) {
      if (dependsOnLoopIVForHoist(operand, loopIV))
        return true;
    }
  }

  return false;
}
} // namespace

DiagnosedSilenceableFailure transform::HoistVectorTransferPointersOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  SmallVector<Operation *> transformedOps;

  for (Operation *target : targets) {
    auto forOp = dyn_cast_if_present<scf::ForOp>(target);
    if (!forOp) {
      return emitDefiniteFailure() << "target must be an scf.for operation";
    }

    Value loopIV = forOp.getInductionVar();
    Location loc = forOp.getLoc();
    OpBuilder::InsertionGuard guard(rewriter);

    // Collect all vector transfer operations with IV-dependent indices
    struct TransferOpInfo {
      Operation *op;
      Value base;
      MemRefType memrefType;
      VectorType vectorType;
      SmallVector<Value> indices;
      int64_t constantStride; // Total constant stride per iteration
      bool hasIVDependentIndices;
      bool flattenable;
    };

    SmallVector<TransferOpInfo> transferOps;
    std::optional<int64_t> loopStep = getConstantIntValue(forOp.getStep());
    bool unsupported = false;

    for (Operation &op : forOp.getBody()->without_terminator()) {
      auto transferOp = dyn_cast_if_present<VectorTransferOpInterface>(&op);
      if (!transferOp)
        continue;

      Value base = transferOp.getBase();
      auto memrefType = dyn_cast_if_present<MemRefType>(base.getType());
      if (!memrefType)
        continue;

      VectorType vectorType;
      if (auto readOp = dyn_cast_if_present<vector::TransferReadOp>(&op)) {
        vectorType = readOp.getVectorType();
      } else if (auto writeOp =
                     dyn_cast_if_present<vector::TransferWriteOp>(&op)) {
        vectorType = writeOp.getVectorType();
      } else {
        continue;
      }

      SmallVector<Value> indices(transferOp.getIndices().begin(),
                                 transferOp.getIndices().end());

      // The pointer walk, and the flattening of a transfer the loop does not
      // move, address the collapsed memref directly and mark the access in
      // bounds. That only reproduces an unmasked, in-bounds transfer with a
      // minor identity map whose vector is one contiguous run of a contiguous
      // row-major memref.
      bool flattenable =
          !transferOp.getMask() &&
          transferOp.getPermutationMap().isMinorIdentity() &&
          !transferOp.hasOutOfBoundsDim() && memrefType.getRank() >= 1 &&
          vectorType.getRank() <= memrefType.getRank() &&
          memref::isStaticShapeAndContiguousRowMajor(memrefType) &&
          vector::isContiguousSlice(memrefType, vectorType);

      // Whether any index depends on the IV, and how far the transfer moves
      // per iteration.
      bool hasIVDependentIndices = false;
      int64_t constantStride = 0;
      SmallVector<int64_t> strides;
      if (flattenable)
        strides = memrefType.getStridesAndOffset().first;
      bool perIndexLinear = true;
      for (size_t dimIdx = 0; dimIdx < indices.size(); ++dimIdx) {
        Value idx = indices[dimIdx];
        if (!dependsOnLoopIVForHoist(idx, loopIV))
          continue;
        hasIVDependentIndices = true;
        // The index advances by (its coefficient on the IV) * (the loop
        // step) per iteration. An index not linear in the IV cannot be
        // walked by a constant increment.
        std::optional<int64_t> coefficient = linearIVCoefficient(idx, forOp);
        if (!flattenable || !coefficient || !loopStep ||
            !isComputableAtLowerBound(idx, forOp)) {
          perIndexLinear = false;
          break;
        }
        constantStride += strides[dimIdx] * *coefficient * *loopStep;
      }
      if (!perIndexLinear) {
        if (!flattenable || !llvm::all_of(indices, [&](Value idx) {
              return isComputableAtLowerBound(idx, forOp);
            })) {
          unsupported = true;
          break;
        }
        // The indices together may still move the access by a constant on
        // every trip; if they do not, the access is left as it is.
        std::optional<int64_t> perTrip =
            constantOffsetPerTrip(memrefType, indices, forOp);
        if (!perTrip)
          continue;
        constantStride = *perTrip;
      }
      if (unsupported)
        break;

      transferOps.push_back({&op, base, memrefType, vectorType, indices,
                             constantStride, hasIVDependentIndices,
                             flattenable});
    }
    // Leave the loop as it is rather than walk a pointer that is wrong.
    if (unsupported) {
      transformedOps.push_back(forOp);
      continue;
    }

    // Accesses to one memref that move by the same stride and lie a constant
    // apart share one pointer: a follower addresses its leader's pointer plus
    // that constant. One pointer per stream, rather than per access, keeps
    // the loop within the core's pointer registers.
    SmallVector<int64_t> leaderOf(transferOps.size(), -1);
    SmallVector<int64_t> offsetFromLeader(transferOps.size(), 0);
    for (size_t i = 0; i < transferOps.size(); ++i) {
      const auto &info = transferOps[i];
      if (!info.hasIVDependentIndices)
        continue;
      for (size_t j = 0; j < i; ++j) {
        const auto &lead = transferOps[j];
        if (!lead.hasIVDependentIndices || leaderOf[j] != -1 ||
            lead.base != info.base ||
            lead.constantStride != info.constantStride)
          continue;
        if (auto delta = constantOffsetBetween(info.memrefType, info.indices,
                                               lead.indices, forOp)) {
          leaderOf[i] = j;
          offsetFromLeader[i] = *delta;
          break;
        }
      }
    }
    // The index of the iter_arg holding each leader's pointer.
    SmallVector<int64_t> iterArgOf(transferOps.size(), -1);

    // Prepare to add iter_args for each transfer operation with IV-dependent
    // indices
    SmallVector<Value> newInitArgs;
    SmallVector<Value> flatMemrefs;

    for (const auto &[infoIdx, info] : llvm::enumerate(transferOps)) {
      if (!info.hasIVDependentIndices || leaderOf[infoIdx] != -1)
        continue;
      iterArgOf[infoIdx] = newInitArgs.size();

      rewriter.setInsertionPoint(forOp);
      flatMemrefs.push_back(collapseToRank1(rewriter, loc, info.base));

      // The base pointer: the offset on the first iteration.
      AffineMap linearMap = linearIndexMap(info.memrefType);
      SmallVector<Value> baseIndices;
      IRMapping indexMapping;
      for (Value idx : info.indices) {
        if (!dependsOnLoopIVForHoist(idx, loopIV)) {
          if (auto defOp = idx.getDefiningOp()) {
            Value clonedIdx = cloneOpAndOperands(defOp, loopIV, forOp, rewriter,
                                                 indexMapping);
            if (clonedIdx)
              baseIndices.push_back(clonedIdx);
            else
              baseIndices.push_back(idx);
          } else {
            baseIndices.push_back(idx);
          }
        } else {
          // The index's value on the first iteration.
          baseIndices.push_back(
              cloneAtLowerBound(idx, forOp, rewriter, indexMapping));
        }
      }

      Value basePointer =
          affine::AffineApplyOp::create(rewriter, loc, linearMap, baseIndices);

      newInitArgs.push_back(basePointer);
    }

    // If there are no IV-dependent transfers, just process them normally
    if (newInitArgs.empty()) {
      // Process all transfers without using iter_args
      for (const auto &info : transferOps) {
        if (!info.flattenable)
          continue;
        rewriter.setInsertionPoint(info.op);

        // Flatten vector type
        int64_t numElements = info.vectorType.getNumElements();
        VectorType flatVectorType =
            VectorType::get({numElements}, info.vectorType.getElementType());

        rewriter.setInsertionPoint(forOp);
        Value flatMemref = collapseToRank1(rewriter, loc, info.base);
        AffineMap linearMap = linearIndexMap(info.memrefType);

        rewriter.setInsertionPoint(info.op);
        Value currentPointer = affine::AffineApplyOp::create(
            rewriter, loc, linearMap, info.indices);

        // Transform the transfer operation
        AffineMap identityMap1D = AffineMap::get(
            1, 0, rewriter.getAffineDimExpr(0), rewriter.getContext());
        auto inBoundsAttr = rewriter.getBoolArrayAttr({true});

        if (auto readOp =
                dyn_cast_if_present<vector::TransferReadOp>(info.op)) {
          Value flatRead = vector::TransferReadOp::create(
              rewriter, loc, flatVectorType, flatMemref,
              ValueRange{currentPointer}, AffineMapAttr::get(identityMap1D),
              readOp.getPadding(),
              /*mask=*/Value(), inBoundsAttr);
          Value shapedRead = vector::ShapeCastOp::create(
              rewriter, loc, info.vectorType, flatRead);
          rewriter.replaceOp(readOp, shapedRead);
        } else if (auto writeOp =
                       dyn_cast_if_present<vector::TransferWriteOp>(info.op)) {
          Value flatValue = vector::ShapeCastOp::create(
              rewriter, loc, flatVectorType, writeOp.getVector());
          rewriter.replaceOpWithNewOp<vector::TransferWriteOp>(
              writeOp, flatValue, flatMemref, ValueRange{currentPointer},
              AffineMapAttr::get(identityMap1D), /*mask=*/Value(),
              inBoundsAttr);
        }
      }
      transformedOps.push_back(forOp);
      continue;
    }

    // Use replaceWithAdditionalYields to add pointer iter_args
    auto yieldValuesFn =
        [&](OpBuilder &b, Location yieldLoc,
            ArrayRef<BlockArgument> newBbArgs) -> SmallVector<Value> {
      SmallVector<Value> yieldValues;
      // The pointer updates go at the end of the body, after the last access
      // (the builder is positioned there when this is called). Updating a
      // pointer right after its first access would make the later accesses
      // address back from the updated value.
      OpBuilder::InsertPoint atYield = b.saveInsertionPoint();

      // Process each transfer operation with IV-dependent indices
      for (size_t i = 0; i < transferOps.size(); ++i) {
        const auto &info = transferOps[i];
        if (!info.hasIVDependentIndices)
          continue;

        bool follower = leaderOf[i] != -1;
        int64_t iterArgIdx = follower ? iterArgOf[leaderOf[i]] : iterArgOf[i];
        BlockArgument leaderPtr =
            newBbArgs[newBbArgs.size() - newInitArgs.size() + iterArgIdx];
        Value flatMemref = flatMemrefs[iterArgIdx];
        Value ptrIterArg = leaderPtr;
        if (follower && offsetFromLeader[i] != 0) {
          b.setInsertionPoint(info.op);
          ptrIterArg = arith::AddIOp::create(
              b, loc, leaderPtr,
              arith::ConstantIndexOp::create(b, loc, offsetFromLeader[i]));
        }

        // Flatten vector type
        int64_t numElements = info.vectorType.getNumElements();
        VectorType flatVectorType =
            VectorType::get({numElements}, info.vectorType.getElementType());

        // Transform the transfer operation to use the iter_arg pointer
        b.setInsertionPoint(info.op);

        AffineMap identityMap1D =
            AffineMap::get(1, 0, b.getAffineDimExpr(0), b.getContext());
        auto inBoundsAttr = b.getBoolArrayAttr({true});

        if (auto readOp =
                dyn_cast_if_present<vector::TransferReadOp>(info.op)) {
          Value flatRead = vector::TransferReadOp::create(
              b, loc, flatVectorType, flatMemref, ValueRange{ptrIterArg},
              AffineMapAttr::get(identityMap1D), readOp.getPadding(),
              /*mask=*/Value(), inBoundsAttr);
          Value shapedRead =
              vector::ShapeCastOp::create(b, loc, info.vectorType, flatRead);
          rewriter.replaceOp(readOp, shapedRead);
        } else if (auto writeOp =
                       dyn_cast_if_present<vector::TransferWriteOp>(info.op)) {
          Value flatValue = vector::ShapeCastOp::create(b, loc, flatVectorType,
                                                        writeOp.getVector());
          rewriter.replaceOpWithNewOp<vector::TransferWriteOp>(
              writeOp, flatValue, flatMemref, ValueRange{ptrIterArg},
              AffineMapAttr::get(identityMap1D), /*mask=*/Value(),
              inBoundsAttr);
        }

        if (follower)
          continue;
        // Compute next pointer value: current_ptr + constant_stride
        OpBuilder::InsertionGuard atYieldGuard(b);
        b.restoreInsertionPoint(atYield);
        Value strideConst =
            arith::ConstantIndexOp::create(b, yieldLoc, info.constantStride);
        Value nextPtr =
            arith::AddIOp::create(b, yieldLoc, leaderPtr, strideConst);
        yieldValues.push_back(nextPtr);
      }

      return yieldValues;
    };

    // Create new loop with additional iter_args for pointers
    FailureOr<LoopLikeOpInterface> newLoopResult =
        cast<LoopLikeOpInterface>(forOp.getOperation())
            .replaceWithAdditionalYields(
                rewriter, newInitArgs, // new init operands (base pointers)
                true,                  // replace uses in loop
                yieldValuesFn);

    if (failed(newLoopResult)) {
      return emitDefiniteFailure() << "failed to add pointer iter_args to loop";
    }

    transformedOps.push_back(newLoopResult->getOperation());
  }

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// HoistCastPairOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::HoistCastPairOp::apply(transform::TransformRewriter &rewriter,
                                  transform::TransformResults &results,
                                  transform::TransformState &state) {

  SmallVector<Operation *> extensionOps =
      llvm::to_vector(state.getPayloadOps(getExtensionOp()));
  SmallVector<Operation *> truncationOps =
      llvm::to_vector(state.getPayloadOps(getTruncationOp()));
  SmallVector<Operation *> loopOps =
      llvm::to_vector(state.getPayloadOps(getLoopOp()));

  if (extensionOps.size() != 1 || truncationOps.size() != 1 ||
      loopOps.size() != 1) {
    return emitDefiniteFailure() << "requires exactly one extension_op, "
                                    "truncation_op, and loop_op handle";
  }

  Operation *extensionOp = extensionOps[0];
  Operation *truncationOp = truncationOps[0];
  auto loopOp = dyn_cast_if_present<scf::ForOp>(loopOps[0]);

  if (!loopOp) {
    return emitDefiniteFailure() << "loop_op handle must be scf.for";
  }

  // Determine extension/truncation operation types and get input/output values
  Value extensionInput, extensionOutput;
  Value truncationInput, truncationOutput;
  bool isFloatingPoint = false;

  if (auto extsiOp = dyn_cast_if_present<arith::ExtSIOp>(extensionOp)) {
    extensionInput = extsiOp.getIn();
    extensionOutput = extsiOp.getOut();
    auto trunciOp = dyn_cast_if_present<arith::TruncIOp>(truncationOp);
    if (!trunciOp) {
      return emitDefiniteFailure()
             << "arith.extsi must be paired with arith.trunci";
    }
    truncationInput = trunciOp.getIn();
    truncationOutput = trunciOp.getOut();
  } else if (auto extuiOp = dyn_cast_if_present<arith::ExtUIOp>(extensionOp)) {
    extensionInput = extuiOp.getIn();
    extensionOutput = extuiOp.getOut();
    auto trunciOp = dyn_cast_if_present<arith::TruncIOp>(truncationOp);
    if (!trunciOp) {
      return emitDefiniteFailure()
             << "arith.extui must be paired with arith.trunci";
    }
    truncationInput = trunciOp.getIn();
    truncationOutput = trunciOp.getOut();
  } else if (auto extfOp = dyn_cast_if_present<arith::ExtFOp>(extensionOp)) {
    extensionInput = extfOp.getIn();
    extensionOutput = extfOp.getOut();
    auto truncfOp = dyn_cast_if_present<arith::TruncFOp>(truncationOp);
    if (!truncfOp) {
      return emitDefiniteFailure()
             << "arith.extf must be paired with arith.truncf";
    }
    truncationInput = truncfOp.getIn();
    truncationOutput = truncfOp.getOut();
    isFloatingPoint = true;
  } else {
    return emitDefiniteFailure() << "extension operation must be arith.extsi, "
                                    "arith.extui, or arith.extf";
  }

  // Verify extension and truncation are in the loop
  if (!loopOp->isProperAncestor(extensionOp) ||
      !loopOp->isProperAncestor(truncationOp)) {
    return emitDefiniteFailure()
           << "extension and truncation operations must be inside the loop";
  }

  // Find which iter_arg the extension operates on
  BlockArgument iterArg = nullptr;
  int64_t iterArgIndex = -1;
  vector::ShapeCastOp shapeCastBeforeExtension = nullptr;

  // The extension input might be the iter_arg directly, or derived from it
  // through shape_cast
  if (auto blockArg = dyn_cast_if_present<BlockArgument>(extensionInput)) {
    if (blockArg.getOwner() == loopOp.getBody() &&
        blockArg.getArgNumber() > 0) {
      iterArg = blockArg;
      iterArgIndex = blockArg.getArgNumber() - 1;
    }
  } else if (auto shapeCastOp =
                 extensionInput.getDefiningOp<vector::ShapeCastOp>()) {
    Value shapeCastSource = shapeCastOp.getSource();
    if (auto blockArg = dyn_cast_if_present<BlockArgument>(shapeCastSource)) {
      if (blockArg.getOwner() == loopOp.getBody() &&
          blockArg.getArgNumber() > 0) {
        iterArg = blockArg;
        iterArgIndex = blockArg.getArgNumber() - 1;
        shapeCastBeforeExtension = shapeCastOp;
      }
    }
  }

  if (!iterArg) {
    return emitDefiniteFailure() << "extension must operate on a loop iter_arg "
                                    "(directly or through shape_cast)";
  }

  // Find the value that gets yielded (should come from truncation, possibly
  // through shape_cast)
  vector::ShapeCastOp shapeCastAfterTruncation = nullptr;

  auto yieldOp = cast<scf::YieldOp>(loopOp.getBody()->getTerminator());
  bool truncationIsYielded = false;
  int64_t yieldIndex = -1;

  for (auto [idx, yieldValue] : llvm::enumerate(yieldOp.getOperands())) {
    if (yieldValue == truncationOutput) {
      truncationIsYielded = true;
      yieldIndex = idx;
      break;
    } else if (auto shapeCast =
                   yieldValue.getDefiningOp<vector::ShapeCastOp>()) {
      if (shapeCast.getSource() == truncationOutput) {
        truncationIsYielded = true;
        yieldIndex = idx;
        shapeCastAfterTruncation = shapeCast;
        break;
      }
    }
  }

  if (!truncationIsYielded || yieldIndex != iterArgIndex) {
    return emitDefiniteFailure() << "truncation result must be yielded at the "
                                    "same position as the extension iter_arg";
  }

  Location loc = loopOp.getLoc();
  Type wideElemType =
      cast<VectorType>(extensionOutput.getType()).getElementType();
  auto castFn = [&](OpBuilder &b, Location l, Type type, Value v) -> Value {
    if (getElementTypeOrSelf(type).getIntOrFloatBitWidth() <
        getElementTypeOrSelf(v.getType()).getIntOrFloatBitWidth()) {
      if (isFloatingPoint)
        return arith::TruncFOp::create(b, l, type, v);
      return arith::TruncIOp::create(b, l, type, v);
    }
    if (isFloatingPoint)
      return arith::ExtFOp::create(b, l, type, v);
    if (isa<arith::ExtSIOp>(extensionOp))
      return arith::ExtSIOp::create(b, l, type, v);
    return arith::ExtUIOp::create(b, l, type, v);
  };

  // Carry the wide value through the loop; the helper casts it back to the
  // narrow type at the start of the body, before the yield and after the loop.
  rewriter.setInsertionPoint(loopOp);
  OpOperand &initOperand = loopOp.getInitArgsMutable()[iterArgIndex];
  Value initValue = initOperand.get();
  Value extendedInit =
      castFn(rewriter, loc,
             VectorType::get(cast<VectorType>(initValue.getType()).getShape(),
                             wideElemType),
             initValue);
  SmallVector<Value> newResults = scf::replaceAndCastForOpIterArg(
      rewriter, loopOp, initOperand, extendedInit, castFn);
  auto newLoopOp = cast<scf::ForOp>(
      newResults[iterArgIndex].getDefiningOp()->getOperand(0).getDefiningOp());
  Block *body = newLoopOp.getBody();
  Operation *castIn = &body->front();
  Operation *castOut =
      body->getTerminator()->getOperand(iterArgIndex).getDefiningOp();
  Value wideIterArg = newLoopOp.getRegionIterArgs()[iterArgIndex];

  // Drop the narrow round trips the helper leaves in the body: the extension
  // reads the wide iter_arg, and the yield takes the value before truncation.
  // A cast is kept while something else in the body still uses it.
  Value wideIn = wideIterArg;
  if (shapeCastBeforeExtension) {
    rewriter.setInsertionPoint(shapeCastBeforeExtension);
    wideIn = vector::ShapeCastOp::create(
        rewriter, loc,
        VectorType::get(shapeCastBeforeExtension.getType().getShape(),
                        wideElemType),
        wideIterArg);
  }
  rewriter.replaceOp(extensionOp, wideIn);
  if (shapeCastBeforeExtension && shapeCastBeforeExtension->use_empty())
    rewriter.eraseOp(shapeCastBeforeExtension);
  if (castIn->use_empty())
    rewriter.eraseOp(castIn);

  // Read the operand again: when the truncation consumes the extension
  // directly, it now reads the wide iter_arg.
  Value wideOut = truncationOp->getOperand(0);
  rewriter.setInsertionPoint(castOut);
  if (shapeCastAfterTruncation)
    wideOut = vector::ShapeCastOp::create(
        rewriter, loc,
        VectorType::get(shapeCastAfterTruncation.getType().getShape(),
                        wideElemType),
        wideOut);
  rewriter.replaceOp(castOut, wideOut);
  if (shapeCastAfterTruncation && shapeCastAfterTruncation->use_empty())
    rewriter.eraseOp(shapeCastAfterTruncation);
  if (truncationOp->use_empty())
    rewriter.eraseOp(truncationOp);

  rewriter.replaceOp(loopOp, newResults);

  SmallVector<Operation *> resultOps = {newLoopOp.getOperation()};
  results.set(llvm::cast<OpResult>(getResult()), resultOps);
  return DiagnosedSilenceableFailure::success();
}

void transform::HoistCastPairOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  consumesHandle(getExtensionOpMutable(), effects);
  consumesHandle(getTruncationOpMutable(), effects);
  onlyReadsHandle(getLoopOpMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

//===----------------------------------------------------------------------===//
// FoldUnitExtentDimsOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::FoldUnitExtentDimsOp::apply(transform::TransformRewriter &rewriter,
                                       transform::TransformResults &results,
                                       transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  SmallVector<Operation *> transformedOps;
  for (Operation *target : targets) {
    auto funcOp = dyn_cast_if_present<func::FuncOp>(target);
    if (!funcOp)
      return emitDefiniteFailure() << "target must be a func.func operation";

    MLIRContext *ctx = funcOp.getContext();

    // LLVM 23's collapseValue rejects memrefs with non-identity layouts
    // (strided memrefs from subview ops). Override collapseFn to use
    // rank-reducing subviews for strided memrefs, allowing the fold to
    // handle linalg ops with subview outputs inside air.herd regions.
    RewritePatternSet foldPatterns(ctx);
    linalg::ControlDropUnitDims options;
    options.collapseFn =
        [](RewriterBase &rewriter, Location loc, Value operand,
           ArrayRef<int64_t> targetShape,
           ArrayRef<ReassociationIndices> reassociation,
           const linalg::ControlDropUnitDims &control) -> FailureOr<Value> {
      if (auto memrefType = dyn_cast<MemRefType>(operand.getType())) {
        if (!memrefType.getLayout().isIdentity()) {
          return memref::SubViewOp::rankReduceIfNeeded(rewriter, loc, operand,
                                                       targetShape);
        }
        MemRefLayoutAttrInterface layout;
        auto targetType =
            MemRefType::get(targetShape, memrefType.getElementType(), layout,
                            memrefType.getMemorySpace());
        return memref::CollapseShapeOp::create(rewriter, loc, targetType,
                                               operand, reassociation)
            .getResult();
      }
      return failure();
    };
    linalg::populateFoldUnitExtentDimsPatterns(foldPatterns, options);
    (void)applyPatternsGreedily(funcOp, std::move(foldPatterns));

    transformedOps.push_back(funcOp);
  }

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// ConvertSize1VectorToScalarOp
//===----------------------------------------------------------------------===//

/// Check if a type is a size-1 vector type
static bool isSize1VectorType(Type type) {
  auto vecType = dyn_cast_if_present<VectorType>(type);
  if (!vecType)
    return false;

  return vecType.getNumElements() == 1;
}

/// Convert vector.transfer_read of vector<1xT> to memref.load + broadcast
/// Following LLVM's pattern: Load scalar → Broadcast to vector<1xT>
struct ConvertSize1TransferReadToLoad
    : public OpRewritePattern<vector::TransferReadOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransferReadOp readOp,
                                PatternRewriter &rewriter) const override {
    VectorType vecType = readOp.getVectorType();
    if (!isSize1VectorType(vecType))
      return failure();
    // A masked-off or out-of-bounds element reads as the padding value, which
    // a load would not.
    if (readOp.getMask() || readOp.hasOutOfBoundsDim())
      return failure();

    // Create memref.load returning scalar
    Value scalarLoad = memref::LoadOp::create(
        rewriter, readOp.getLoc(), readOp.getBase(), readOp.getIndices());

    // Broadcast scalar to vector<1xT>
    Value vectorResult = vector::BroadcastOp::create(rewriter, readOp.getLoc(),
                                                     vecType, scalarLoad);

    rewriter.replaceOp(readOp, vectorResult);
    return success();
  }
};

/// Convert vector.transfer_write of vector<1xT> to extract + memref.store
/// Following LLVM's pattern: Extract to scalar → Store scalar
struct ConvertSize1TransferWriteToStore
    : public OpRewritePattern<vector::TransferWriteOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransferWriteOp writeOp,
                                PatternRewriter &rewriter) const override {
    VectorType vecType = writeOp.getVectorType();
    if (!isSize1VectorType(vecType))
      return failure();
    // A masked-off or out-of-bounds element is not written, which a store
    // would do.
    if (writeOp.getMask() || writeOp.hasOutOfBoundsDim())
      return failure();

    // Extract scalar from vector<1xT>
    SmallVector<int64_t> indices(vecType.getRank(), 0);
    Value scalarValue = vector::ExtractOp::create(rewriter, writeOp.getLoc(),
                                                  writeOp.getVector(), indices);

    // Create memref.store with scalar
    rewriter.replaceOpWithNewOp<memref::StoreOp>(
        writeOp, scalarValue, writeOp.getBase(), writeOp.getIndices());

    return success();
  }
};

/// Convert vector.load of vector<1xT> to memref.load + broadcast
struct ConvertSize1VectorLoadToLoad : public OpRewritePattern<vector::LoadOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::LoadOp loadOp,
                                PatternRewriter &rewriter) const override {
    VectorType vecType = loadOp.getVectorType();
    if (!isSize1VectorType(vecType))
      return failure();

    // Create memref.load returning scalar
    Value scalarLoad = memref::LoadOp::create(
        rewriter, loadOp.getLoc(), loadOp.getBase(), loadOp.getIndices());

    // Broadcast scalar to vector<1xT>
    Value vectorResult = vector::BroadcastOp::create(rewriter, loadOp.getLoc(),
                                                     vecType, scalarLoad);

    rewriter.replaceOp(loadOp, vectorResult);
    return success();
  }
};

/// Convert vector.store of vector<1xT> to extract + memref.store
struct ConvertSize1VectorStoreToStore
    : public OpRewritePattern<vector::StoreOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::StoreOp storeOp,
                                PatternRewriter &rewriter) const override {
    VectorType vecType = storeOp.getVectorType();
    if (!isSize1VectorType(vecType))
      return failure();

    // Extract scalar from vector<1xT>
    SmallVector<int64_t> indices(vecType.getRank(), 0);
    Value scalarValue = vector::ExtractOp::create(
        rewriter, storeOp.getLoc(), storeOp.getValueToStore(), indices);

    // Create memref.store with scalar
    rewriter.replaceOpWithNewOp<memref::StoreOp>(
        storeOp, scalarValue, storeOp.getBase(), storeOp.getIndices());

    return success();
  }
};

/// Convert elementwise operations on vector<1xT> to scalar operations
/// Following LLVM's CastAwayElementwiseLeadingOneDim pattern
struct ConvertSize1VectorOpsToScalar : public RewritePattern {
  ConvertSize1VectorOpsToScalar(MLIRContext *context)
      : RewritePattern(MatchAnyOpTypeTag(), 1, context) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    // Skip memory ops (handled by specific patterns)
    if (isa<vector::TransferReadOp, vector::TransferWriteOp, vector::LoadOp,
            vector::StoreOp, vector::BroadcastOp, vector::ExtractOp>(op))
      return failure();

    // Check if this is an elementwise operation with size-1 vector result
    if (!op->hasTrait<OpTrait::Elementwise>())
      return failure();

    // Check if any result is a size-1 vector
    bool hasSize1VectorResult = false;
    for (Type resultType : op->getResultTypes()) {
      if (isSize1VectorType(resultType)) {
        hasSize1VectorResult = true;
        break;
      }
    }

    if (!hasSize1VectorResult)
      return failure();

    Location loc = op->getLoc();

    // Extract all vector<1xT> operands to scalars
    SmallVector<Value> scalarOperands;
    for (Value operand : op->getOperands()) {
      if (isSize1VectorType(operand.getType())) {
        auto vecType = cast<VectorType>(operand.getType());
        SmallVector<int64_t> indices(vecType.getRank(), 0);
        Value scalarOperand =
            vector::ExtractOp::create(rewriter, loc, operand, indices);
        scalarOperands.push_back(scalarOperand);
      } else {
        scalarOperands.push_back(operand);
      }
    }

    // Determine scalar result types
    SmallVector<Type> scalarResultTypes;
    for (Type resultType : op->getResultTypes()) {
      if (auto vecType = dyn_cast_if_present<VectorType>(resultType)) {
        if (isSize1VectorType(vecType)) {
          scalarResultTypes.push_back(vecType.getElementType());
        } else {
          scalarResultTypes.push_back(resultType);
        }
      } else {
        scalarResultTypes.push_back(resultType);
      }
    }

    // Create scalar operation
    OperationState newState(loc, op->getName());
    newState.addOperands(scalarOperands);
    newState.addTypes(scalarResultTypes);
    newState.addAttributes(op->getAttrs());

    Operation *scalarOp = rewriter.create(newState);

    // Broadcast scalar results back to vector<1xT>
    SmallVector<Value> finalResults;
    for (auto [idx, resultType] : llvm::enumerate(op->getResultTypes())) {
      if (isSize1VectorType(resultType)) {
        Value broadcastResult = vector::BroadcastOp::create(
            rewriter, loc, cast<VectorType>(resultType),
            scalarOp->getResult(idx));
        finalResults.push_back(broadcastResult);
      } else {
        finalResults.push_back(scalarOp->getResult(idx));
      }
    }

    rewriter.replaceOp(op, finalResults);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// NormalizeLoopToUnitStepOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure transform::NormalizeLoopToUnitStepOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {
  SmallVector<Operation *> loops;
  // Check every target before rewriting any.
  for (Operation *target : state.getPayloadOps(getTarget())) {
    auto forOp = dyn_cast<scf::ForOp>(target);
    if (!forOp)
      return emitSilenceableError() << "expects scf.for targets";
    // The normalized bounds are built as affine maps over index values,
    // with signed division.
    if (!forOp.getInductionVar().getType().isIndex() || forOp.getUnsignedCmp())
      return emitSilenceableError()
             << "expects a signed scf.for over index values";
  }
  for (Operation *target : state.getPayloadOps(getTarget())) {
    auto forOp = cast<scf::ForOp>(target);
    OpFoldResult lb = forOp.getLowerBound(), ub = forOp.getUpperBound(),
                 step = forOp.getStep();
    if (!isZeroInteger(lb) || !isOneInteger(step)) {
      Location loc = forOp.getLoc();
      rewriter.setInsertionPoint(forOp);
      Range range = emitNormalizedLoopBounds(rewriter, loc, lb, ub, step);
      rewriter.modifyOpInPlace(forOp, [&] {
        forOp.setLowerBound(
            getValueOrCreateConstantIndexOp(rewriter, loc, range.offset));
        forOp.setUpperBound(
            getValueOrCreateConstantIndexOp(rewriter, loc, range.size));
        forOp.setStep(
            getValueOrCreateConstantIndexOp(rewriter, loc, range.stride));
      });
      rewriter.setInsertionPointToStart(forOp.getBody());
      denormalizeInductionVariable(rewriter, loc, forOp.getInductionVar(), lb,
                                   step);
    }
    loops.push_back(forOp);
  }
  results.set(llvm::cast<OpResult>(getResult()), loops);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// MergeSiblingCopiesOp
//===----------------------------------------------------------------------===//

namespace {

// b - a, when it is provably a constant.
static std::optional<int64_t> constantDelta(OpFoldResult a, OpFoldResult b) {
  using Variable = ValueBoundsConstraintSet::Variable;
  MLIRContext *ctx = isa<Value>(a) ? cast<Value>(a).getContext()
                                   : cast<Attribute>(a).getContext();
  AffineMap diff =
      AffineMap::get(2, 0, getAffineDimExpr(1, ctx) - getAffineDimExpr(0, ctx));
  FailureOr<int64_t> d = ValueBoundsConstraintSet::computeConstantBound(
      presburger::BoundType::EQ, Variable(diff, {Variable(a), Variable(b)}));
  if (failed(d))
    return std::nullopt;
  return *d;
}

// A memref.copy of a reinterpret_cast view into a fresh buffer that is only
// read back through bufferization.to_tensor.
struct SiblingCopy {
  memref::CopyOp copy;
  memref::ReinterpretCastOp view;
  memref::AllocOp alloc;
  SmallVector<bufferization::ToTensorOp> reads;
  SmallVector<int64_t> sizes, strides;
};

static std::optional<SiblingCopy> matchSiblingCopy(memref::CopyOp copy) {
  auto view = copy.getSource().getDefiningOp<memref::ReinterpretCastOp>();
  auto alloc = copy.getTarget().getDefiningOp<memref::AllocOp>();
  if (!view || !alloc || !alloc.getType().getLayout().isIdentity() ||
      !alloc.getType().hasStaticShape())
    return std::nullopt;
  SiblingCopy c{copy, view, alloc, {}, {}, {}};
  for (OpFoldResult ofr : view.getMixedSizes()) {
    auto v = getConstantIntValue(ofr);
    if (!v)
      return std::nullopt;
    c.sizes.push_back(*v);
  }
  for (OpFoldResult ofr : view.getMixedStrides()) {
    auto v = getConstantIntValue(ofr);
    if (!v || *v <= 0)
      return std::nullopt;
    c.strides.push_back(*v);
  }
  if (ArrayRef<int64_t>(c.sizes) != alloc.getType().getShape())
    return std::nullopt;
  for (Operation *user : alloc->getUsers()) {
    if (user == copy)
      continue;
    auto read = dyn_cast<bufferization::ToTensorOp>(user);
    // The reads are rewritten to use a copy made where this copy is.
    if (!read || read->getBlock() != copy->getBlock() ||
        !copy->isBeforeInBlock(read))
      return std::nullopt;
    c.reads.push_back(read);
  }
  return c;
}

// The position, per dimension of a view with `strides`, of an element
// `delta` elements past the view's origin; std::nullopt if it is not on the
// view's grid.
static std::optional<SmallVector<int64_t>>
decomposeAlongStrides(int64_t delta, ArrayRef<int64_t> strides) {
  if (delta < 0)
    return std::nullopt;
  SmallVector<int64_t> idx;
  for (int64_t stride : strides) {
    idx.push_back(delta / stride);
    delta %= stride;
  }
  if (delta != 0)
    return std::nullopt;
  return idx;
}

} // namespace

DiagnosedSilenceableFailure
transform::MergeSiblingCopiesOp::apply(transform::TransformRewriter &rewriter,
                                       transform::TransformResults &results,
                                       transform::TransformState &state) {
  SmallVector<Operation *> merged;
  for (Operation *target : state.getPayloadOps(getTarget())) {
    // Group by base, rank, element type and destination memory space,
    // within one block. Strides are reconciled per group below: a dimension
    // of extent 1 may carry any stride.
    llvm::MapVector<std::tuple<Block *, Value, int64_t, Type, Attribute>,
                    SmallVector<SiblingCopy>>
        groups;
    target->walk([&](memref::CopyOp copy) {
      auto c = matchSiblingCopy(copy);
      if (!c)
        return;
      MemRefType allocTy = c->alloc.getType();
      groups[{copy->getBlock(), c->view.getSource(),
              static_cast<int64_t>(c->strides.size()), allocTy.getElementType(),
              allocTy.getMemorySpace()}]
          .push_back(*c);
    });

    for (auto &[key, members] : groups) {
      if (members.size() < 2)
        continue;
      // In program order; the region starts at the lowest offset.
      llvm::sort(members, [](const SiblingCopy &a, const SiblingCopy &b) {
        return a.copy->isBeforeInBlock(b.copy);
      });
      OpFoldResult firstOffset = members.front().view.getMixedOffsets()[0];
      SmallVector<int64_t> deltas;
      for (SiblingCopy &m : members) {
        auto d = constantDelta(firstOffset, m.view.getMixedOffsets()[0]);
        if (!d)
          break;
        deltas.push_back(*d);
      }
      if (deltas.size() != members.size())
        continue;
      int64_t minDelta = *llvm::min_element(deltas);
      // The common view's strides: a dimension's stride is set by the members
      // that span more than one element of it, which must agree.
      size_t rank = members.front().strides.size();
      SmallVector<int64_t> strides(members.front().strides);
      bool stridesAgree = true;
      for (size_t i = 0; i < rank; ++i) {
        std::optional<int64_t> set;
        for (SiblingCopy &m : members) {
          if (m.sizes[i] == 1)
            continue;
          if (set && *set != m.strides[i])
            stridesAgree = false;
          set = m.strides[i];
        }
        if (set)
          strides[i] = *set;
      }
      if (!stridesAgree)
        continue;
      SmallVector<SmallVector<int64_t>> positions;
      SmallVector<int64_t> bound(rank, 0);
      bool ok = true;
      for (auto [m, d] : llvm::zip_equal(members, deltas)) {
        auto idx = decomposeAlongStrides(d - minDelta, strides);
        if (!idx) {
          ok = false;
          break;
        }
        for (size_t i = 0; i < rank; ++i)
          bound[i] = std::max(bound[i], (*idx)[i] + m.sizes[i]);
        positions.push_back(*idx);
      }
      // The bounding region must stay a view of the same grid: in each inner
      // dimension it may not run past the next outer stride.
      for (size_t i = 1; ok && i < rank; ++i)
        if (strides[i - 1] % strides[i] == 0 &&
            bound[i] > strides[i - 1] / strides[i])
          ok = false;
      // It may not be larger than the copies it replaces, nor end past the
      // last element any of them reads, which could be past the source.
      if (ok) {
        int64_t boxElems = 1, memberElems = 0, boxLast = 0, memberLast = 0;
        for (size_t i = 0; i < rank; ++i) {
          boxElems *= bound[i];
          boxLast += (bound[i] - 1) * strides[i];
        }
        for (auto [m, pos] : llvm::zip_equal(members, positions)) {
          int64_t elems = 1, last = 0;
          for (size_t i = 0; i < rank; ++i) {
            elems *= m.sizes[i];
            last += (pos[i] + m.sizes[i] - 1) * strides[i];
          }
          memberElems += elems;
          memberLast = std::max(memberLast, last);
        }
        ok = boxElems <= memberElems && boxLast <= memberLast;
      }
      // The merged copy runs where the first one did, so nothing between the
      // first and the last may write memory: a later copy would otherwise
      // read a stale snapshot of the source.
      llvm::SmallPtrSet<Operation *, 8> memberOps;
      for (SiblingCopy &m : members)
        memberOps.insert(m.copy);
      for (Operation *op = members.front().copy->getNextNode();
           ok && op != members.back().copy.getOperation();
           op = op->getNextNode()) {
        if (memberOps.contains(op))
          continue;
        std::optional<SmallVector<MemoryEffects::EffectInstance>> effects =
            getEffectsRecursively(op);
        if (!effects ||
            llvm::any_of(*effects, [](const MemoryEffects::EffectInstance &e) {
              return isa<MemoryEffects::Write>(e.getEffect());
            }))
          ok = false;
      }
      if (!ok)
        continue;

      SiblingCopy &first = members.front();
      Location loc = first.copy.getLoc();
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(first.copy);
      OpFoldResult offset = firstOffset;
      if (minDelta != 0) {
        if (auto c = getConstantIntValue(firstOffset))
          offset = rewriter.getIndexAttr(*c + minDelta);
        else
          offset = arith::AddIOp::create(
                       rewriter, loc, cast<Value>(firstOffset),
                       arith::ConstantIndexOp::create(rewriter, loc, minDelta))
                       .getResult();
      }
      Type elemTy = first.alloc.getType().getElementType();
      auto viewTy = MemRefType::get(
          bound, elemTy,
          StridedLayoutAttr::get(rewriter.getContext(),
                                 getConstantIntValue(offset)
                                     ? *getConstantIntValue(offset)
                                     : ShapedType::kDynamic,
                                 strides),
          first.view.getType().getMemorySpace());
      auto view = memref::ReinterpretCastOp::create(
          rewriter, loc, viewTy, first.view.getSource(), offset,
          getAsIndexOpFoldResult(rewriter.getContext(), bound),
          getAsIndexOpFoldResult(rewriter.getContext(), strides));
      auto allocTy = MemRefType::get(bound, elemTy, MemRefLayoutAttrInterface{},
                                     first.alloc.getType().getMemorySpace());
      auto alloc = memref::AllocOp::create(rewriter, loc, allocTy);
      auto copy = memref::CopyOp::create(rewriter, loc, view, alloc);
      auto whole = bufferization::ToTensorOp::create(
          rewriter, loc, memref::getTensorTypeFromMemRefType(allocTy), alloc,
          rewriter.getUnitAttr(), rewriter.getUnitAttr());
      merged.push_back(copy);

      for (auto [m, pos] : llvm::zip_equal(members, positions)) {
        for (bufferization::ToTensorOp read : m.reads) {
          rewriter.setInsertionPoint(read);
          SmallVector<OpFoldResult> ones(rank, rewriter.getIndexAttr(1));
          rewriter.replaceOpWithNewOp<tensor::ExtractSliceOp>(
              read, cast<RankedTensorType>(read.getType()), whole,
              getAsIndexOpFoldResult(rewriter.getContext(), pos),
              getAsIndexOpFoldResult(rewriter.getContext(), m.sizes), ones);
        }
        rewriter.eraseOp(m.copy);
        rewriter.eraseOp(m.alloc);
        if (m.view->use_empty())
          rewriter.eraseOp(m.view);
      }
    }
  }
  results.set(llvm::cast<OpResult>(getResult()), merged);
  return DiagnosedSilenceableFailure::success();
}

void transform::MergeSiblingCopiesOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getTargetMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

//===----------------------------------------------------------------------===//
// CoalesceSlicesOp
//===----------------------------------------------------------------------===//

namespace {
// `v` as a simplified affine expression of the leaf values it is computed
// from through affine.apply, affine.delinearize_index and arith add/mul by
// constants. Leaves become dims. ValueBoundsConstraintSet has no model for
// affine.delinearize_index, through which these offsets are computed.
struct AffineOfValue {
  SmallVector<Value> leaves;
  std::optional<AffineExpr> build(Value v, MLIRContext *ctx, int depth = 0) {
    if (auto c = getConstantIntValue(v))
      return getAffineConstantExpr(*c, ctx);
    Operation *def = v.getDefiningOp();
    if (depth < 16 && def) {
      if (auto apply = dyn_cast<affine::AffineApplyOp>(def)) {
        AffineMap map = apply.getAffineMap();
        SmallVector<AffineExpr> dims, syms;
        for (unsigned i = 0; i < map.getNumDims(); ++i) {
          auto e = build(apply.getMapOperands()[i], ctx, depth + 1);
          if (!e)
            return std::nullopt;
          dims.push_back(*e);
        }
        for (unsigned i = 0; i < map.getNumSymbols(); ++i) {
          auto e = build(apply.getMapOperands()[map.getNumDims() + i], ctx,
                         depth + 1);
          if (!e)
            return std::nullopt;
          syms.push_back(*e);
        }
        return map.getResult(0).replaceDimsAndSymbols(dims, syms);
      }
      if (auto delin = dyn_cast<affine::AffineDelinearizeIndexOp>(def)) {
        auto in = build(delin.getLinearIndex(), ctx, depth + 1);
        SmallVector<int64_t> basis(delin.getStaticBasis());
        if (!in || llvm::any_of(basis, ShapedType::isDynamic))
          return std::nullopt;
        unsigned i = cast<OpResult>(v).getResultNumber();
        // With an outer bound the basis has one entry per result.
        bool hasOuter = basis.size() == delin.getNumResults();
        int64_t inner = 1;
        for (size_t k = (hasOuter ? i + 1 : i); k < basis.size(); ++k)
          inner *= basis[k];
        AffineExpr e = in->floorDiv(inner);
        if (i != 0 || hasOuter)
          e = e % basis[hasOuter ? i : i - 1];
        return e;
      }
      if (auto add = dyn_cast<arith::AddIOp>(def)) {
        auto a = build(add.getLhs(), ctx, depth + 1);
        auto b = build(add.getRhs(), ctx, depth + 1);
        if (a && b)
          return *a + *b;
        return std::nullopt;
      }
      if (auto mul = dyn_cast<arith::MulIOp>(def)) {
        auto a = build(mul.getLhs(), ctx, depth + 1);
        auto b = build(mul.getRhs(), ctx, depth + 1);
        if (a && b &&
            (isa<AffineConstantExpr>(*a) || isa<AffineConstantExpr>(*b)))
          return *a * *b;
        return std::nullopt;
      }
    }
    auto it = llvm::find(leaves, v);
    unsigned pos = it - leaves.begin();
    if (it == leaves.end())
      leaves.push_back(v);
    return getAffineDimExpr(pos, ctx);
  }
};

// The value of an offset that simplifies to a constant, such as
// `8 * ((8 * j) mod 4)`.
static std::optional<int64_t> provenConstant(OpFoldResult ofr,
                                             MLIRContext *ctx) {
  if (auto c = getConstantIntValue(ofr))
    return c;
  AffineOfValue builder;
  auto e = builder.build(cast<Value>(ofr), ctx);
  if (!e)
    return std::nullopt;
  AffineExpr simplified =
      simplifyAffineExpr(*e, builder.leaves.size(), /*numSymbols=*/0);
  if (auto c = dyn_cast<AffineConstantExpr>(simplified))
    return c.getValue();
  return std::nullopt;
}
} // namespace

DiagnosedSilenceableFailure
transform::CoalesceSlicesOp::apply(transform::TransformRewriter &rewriter,
                                   transform::TransformResults &results,
                                   transform::TransformState &state) {
  SmallVector<Operation *> copies;
  // The slices feeding the targets' inputs, grouped by source.
  llvm::MapVector<Value, SmallVector<tensor::ExtractSliceOp>> groups;
  for (Operation *target : state.getPayloadOps(getTarget())) {
    auto dps = dyn_cast<DestinationStyleOpInterface>(target);
    if (!dps)
      return emitSilenceableError() << "expects destination-style targets";
    for (OpOperand *operand : dps.getDpsInputOperands()) {
      // A slice may reach the input through tensor.expand_shape and
      // tensor.collapse_shape ops, which are kept.
      Value in = operand->get();
      while (true) {
        if (auto expand = in.getDefiningOp<tensor::ExpandShapeOp>())
          in = expand.getSrc();
        else if (auto collapse = in.getDefiningOp<tensor::CollapseShapeOp>())
          in = collapse.getSrc();
        else
          break;
      }
      if (auto slice = in.getDefiningOp<tensor::ExtractSliceOp>())
        if (!llvm::is_contained(groups[slice.getSource()], slice))
          groups[slice.getSource()].push_back(slice);
    }
  }

  ArrayRef<int64_t> fullDims = getFullDims();
  for (auto &[source, slices] : groups) {
    if (slices.size() < 2 && fullDims.empty())
      continue;
    auto srcType = slices.front().getSourceType();
    int64_t rank = srcType.getRank();
    Block *block = slices.front()->getBlock();
    bool ok = llvm::all_of(slices, [&](tensor::ExtractSliceOp s) {
      return s.hasUnitStride() && s->getBlock() == block;
    });
    // Per dimension, the slices need either the same offset (the region
    // starts there and is as large as the largest slice) or static offsets
    // and sizes. In a dim listed in `full_dims` the region is the whole
    // source.
    SmallVector<OpFoldResult> lo(rank), size(rank);
    SmallVector<bool> common(rank, false);
    for (int64_t d = 0; ok && d < rank; ++d) {
      if (llvm::is_contained(fullDims, d)) {
        ok = !srcType.isDynamicDim(d) &&
             llvm::all_of(slices, [&](tensor::ExtractSliceOp s) {
               return provenConstant(s.getMixedOffsets()[d],
                                     rewriter.getContext())
                   .has_value();
             });
        lo[d] = rewriter.getIndexAttr(0);
        size[d] = rewriter.getIndexAttr(srcType.getDimSize(d));
        continue;
      }
      OpFoldResult off0 = slices.front().getMixedOffsets()[d];
      bool same = llvm::all_of(slices, [&](tensor::ExtractSliceOp s) {
        return isEqualConstantIntOrValue(s.getMixedOffsets()[d], off0);
      });
      if (same) {
        common[d] = true;
        lo[d] = off0;
        int64_t maxSize = 0;
        for (tensor::ExtractSliceOp s : slices) {
          auto sz = getConstantIntValue(s.getMixedSizes()[d]);
          if (!sz) {
            ok = false;
            break;
          }
          maxSize = std::max(maxSize, *sz);
        }
        size[d] = rewriter.getIndexAttr(maxSize);
        continue;
      }
      int64_t l = std::numeric_limits<int64_t>::max(), h = 0;
      for (tensor::ExtractSliceOp s : slices) {
        auto o = provenConstant(s.getMixedOffsets()[d], rewriter.getContext());
        auto sz = getConstantIntValue(s.getMixedSizes()[d]);
        if (!o || !sz) {
          ok = false;
          break;
        }
        l = std::min(l, *o);
        h = std::max(h, *o + *sz);
      }
      lo[d] = rewriter.getIndexAttr(l);
      size[d] = rewriter.getIndexAttr(h - l);
    }
    // Unless `full_dims` asks for whole dims, the region may not be larger
    // than the slices it replaces.
    if (ok && fullDims.empty()) {
      int64_t regionElems = 1, sliceElems = 0;
      for (OpFoldResult sz : size)
        regionElems *= *getConstantIntValue(sz);
      for (tensor::ExtractSliceOp s : slices)
        sliceElems += s.getType().getNumElements();
      ok = regionElems <= sliceElems;
    }
    if (!ok)
      continue;

    tensor::ExtractSliceOp earliest = slices.front();
    for (tensor::ExtractSliceOp s : slices)
      if (s->isBeforeInBlock(earliest))
        earliest = s;
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(earliest);
    Location loc = earliest.getLoc();
    SmallVector<OpFoldResult> ones(rank, rewriter.getIndexAttr(1));
    auto region =
        tensor::ExtractSliceOp::create(rewriter, loc, source, lo, size, ones);
    auto empty =
        tensor::EmptyOp::create(rewriter, loc, region.getType().getShape(),
                                region.getType().getElementType());
    auto copy = linalg::CopyOp::create(rewriter, loc, region.getResult(),
                                       empty.getResult());
    copies.push_back(copy);
    for (tensor::ExtractSliceOp s : slices) {
      SmallVector<OpFoldResult> offsets;
      for (int64_t d = 0; d < rank; ++d)
        offsets.push_back(
            common[d]
                ? rewriter.getIndexAttr(0)
                : rewriter.getIndexAttr(*provenConstant(s.getMixedOffsets()[d],
                                                        rewriter.getContext()) -
                                        *getConstantIntValue(lo[d])));
      rewriter.setInsertionPoint(s);
      rewriter.replaceOpWithNewOp<tensor::ExtractSliceOp>(
          s, s.getType(), copy.getResult(0), offsets, s.getMixedSizes(), ones);
    }
  }
  results.set(llvm::cast<OpResult>(getResult()), copies);
  return DiagnosedSilenceableFailure::success();
}

void transform::CoalesceSlicesOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getTargetMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

//===----------------------------------------------------------------------===//
// MergeAdjacentReadsOp
//===----------------------------------------------------------------------===//

namespace {
// The allocation or block argument `v` views, through view-like ops and
// the kernel arguments of air hierarchies (which are their operands).
static Value memrefRoot(Value v) {
  while (true) {
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto h = dyn_cast_if_present<xilinx::air::HierarchyInterface>(
          arg.getOwner()->getParentOp());
      Value outer = h ? h.getTiedKernelOperand(arg) : Value();
      if (!outer)
        break;
      v = outer;
      continue;
    }
    Operation *def = v.getDefiningOp();
    if (auto view = dyn_cast<ViewLikeOpInterface>(def))
      v = view.getViewSource();
    else if (auto c = dyn_cast<memref::CollapseShapeOp>(def))
      v = c.getSrc();
    else if (auto e = dyn_cast<memref::ExpandShapeOp>(def))
      v = e.getSrc();
    else
      break;
  }
  return v;
}

// Whether the memrefs viewing the roots `a` and `b` may overlap: unless they
// are two allocations, an allocation and a function's argument, or two
// arguments of a function one of which it marks `llvm.noalias`.
static bool mayAlias(Value a, Value b) {
  if (a == b)
    return true;
  auto isAlloc = [](Value v) {
    return static_cast<bool>(v.getDefiningOp<memref::AllocOp>());
  };
  if (isAlloc(a) && (isAlloc(b) || isFuncArg(b)))
    return false;
  if (isAlloc(b) && isFuncArg(a))
    return false;
  if (isFuncArg(a) && isFuncArg(b) &&
      (isNoAliasFuncArg(a) || isNoAliasFuncArg(b)))
    return false;
  return true;
}

// `v` as a value plus a constant (a null value for a constant).
static std::pair<Value, int64_t> splitIndexConstant(Value v) {
  if (auto c = getConstantIntValue(v))
    return {Value(), *c};
  if (auto add = v.getDefiningOp<arith::AddIOp>()) {
    if (auto c = getConstantIntValue(add.getRhs()))
      return {add.getLhs(), *c};
    if (auto c = getConstantIntValue(add.getLhs()))
      return {add.getRhs(), *c};
  }
  if (auto ap = v.getDefiningOp<affine::AffineApplyOp>()) {
    AffineMap m = ap.getAffineMap();
    if (m.getNumResults() == 1 && ap.getMapOperands().size() == 1) {
      AffineExpr x = m.getNumDims() ? getAffineDimExpr(0, ap.getContext())
                                    : getAffineSymbolExpr(0, ap.getContext());
      if (auto c = dyn_cast<AffineConstantExpr>(simplifyAffineExpr(
              m.getResult(0) - x, m.getNumDims(), m.getNumSymbols())))
        return {ap.getMapOperands()[0], c.getValue()};
    }
  }
  return {v, 0};
}

// Whether the transfers `w` and `r` of one memref provably touch different
// elements: in some dim their indices are one value plus constants further
// apart than either's extent there.
static bool disjointTransfers(VectorTransferOpInterface w,
                              VectorTransferOpInterface r) {
  if (w.getBase() != r.getBase() ||
      w.getIndices().size() != r.getIndices().size() ||
      !w.getPermutationMap().isMinorIdentity() ||
      !r.getPermutationMap().isMinorIdentity() ||
      w.getVectorType().isScalable() || r.getVectorType().isScalable())
    return false;
  int64_t rank = w.getIndices().size();
  auto extent = [&](VectorTransferOpInterface t, int64_t d) -> int64_t {
    auto vt = t.getVectorType();
    int64_t off = rank - vt.getRank();
    return d < off ? 1 : vt.getDimSize(d - off);
  };
  for (int64_t d = 0; d < rank; ++d) {
    auto [bw, cw] = splitIndexConstant(w.getIndices()[d]);
    auto [br, cr] = splitIndexConstant(r.getIndices()[d]);
    if (bw != br)
      continue;
    if (cw + extent(w, d) <= cr || cr + extent(r, d) <= cw)
      return true;
  }
  return false;
}

// Whether an op in [from, to) of one block may write `root`'s memory where
// `rd` (if given) reads it; with `reads`, read it or write it anywhere.
static bool mayAccessBetween(Operation *from, Operation *to, Value root,
                             vector::TransferReadOp rd, bool reads) {
  for (Operation *op = from; op && op != to; op = op->getNextNode()) {
    bool may = false;
    op->walk([&](Operation *o) {
      if (may || isPure(o))
        return;
      if (auto w = dyn_cast<vector::TransferWriteOp>(o))
        if (rd && disjointTransfers(cast<VectorTransferOpInterface>(*w),
                                    cast<VectorTransferOpInterface>(*rd)))
          return;
      auto eff = dyn_cast<MemoryEffectOpInterface>(o);
      if (!eff) {
        // (bufferization.alloc_tensor makes a tensor and declares no effects)
        may = !o->hasTrait<OpTrait::HasRecursiveMemoryEffects>() &&
              !isa<bufferization::AllocTensorOp>(o);
        return;
      }
      SmallVector<MemoryEffects::EffectInstance> effects;
      eff.getEffects(effects);
      for (auto &e : effects)
        if ((reads ? !isa<MemoryEffects::Allocate>(e.getEffect())
                   : isa<MemoryEffects::Write, MemoryEffects::Free>(
                         e.getEffect())) &&
            (!e.getValue() || mayAlias(memrefRoot(e.getValue()), root)))
          may = true;
    });
    if (may)
      return true;
  }
  return false;
}

static bool mayWriteBetween(Operation *from, Operation *to, Value root,
                            vector::TransferReadOp rd) {
  return mayAccessBetween(from, to, root, rd, /*reads=*/false);
}
} // namespace

// The dim in which `b` reads the piece of memory after the one `a` reads,
// if the reads are adjacent pieces as merge_adjacent_reads describes.
static std::optional<int64_t> adjacentReadDim(vector::TransferReadOp a,
                                              vector::TransferReadOp b) {
  if (a.getBase() != b.getBase() || a.getType() != b.getType() ||
      a.getPermutationMap() != b.getPermutationMap() ||
      !a.getPermutationMap().isMinorIdentity() ||
      a.getPadding() != b.getPadding() || a.getMask() || b.getMask() ||
      llvm::any_of(a.getInBoundsValues(), [](bool x) { return !x; }) ||
      llvm::any_of(b.getInBoundsValues(), [](bool x) { return !x; }))
    return std::nullopt;
  // The memref must hold scalars of the vector's element type; a memref of
  // vectors does not map its dims onto the vector's this way.
  auto memTy = dyn_cast<MemRefType>(a.getBase().getType());
  VectorType vt = a.getVectorType();
  if (!memTy || !memTy.hasStaticShape() || vt.isScalable() ||
      memTy.getElementType() != vt.getElementType() ||
      !vt.getElementType().isIntOrFloat())
    return std::nullopt;
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(memTy.getStridesAndOffset(strides, offset)))
    return std::nullopt;
  int64_t m = memTy.getRank(), r = a.getVectorType().getRank();
  std::optional<int64_t> dim;
  for (int64_t i = 0; i < m; ++i) {
    Value x = a.getIndices()[i], y = b.getIndices()[i];
    if (x == y)
      continue;
    std::optional<int64_t> cx = getConstantIntValue(x),
                           cy = getConstantIntValue(y);
    if (dim || !cx || !cy || *cy != *cx + 1)
      return std::nullopt;
    dim = i;
  }
  if (!dim || *dim < m - r)
    return std::nullopt;
  // Extent 1 up to d in the vector, whole memref dims after it, contiguous.
  ArrayRef<int64_t> vs = a.getVectorType().getShape();
  int64_t piece = 1;
  for (int64_t i = m - 1; i > *dim; --i) {
    if (vs[i - (m - r)] != memTy.getDimSize(i) || strides[i] != piece)
      return std::nullopt;
    piece *= memTy.getDimSize(i);
  }
  for (int64_t i = m - r; i <= *dim; ++i)
    if (vs[i - (m - r)] != 1)
      return std::nullopt;
  if (strides[*dim] != piece)
    return std::nullopt;
  return *dim - (m - r);
}

DiagnosedSilenceableFailure
transform::MergeAdjacentReadsOp::apply(transform::TransformRewriter &rewriter,
                                       transform::TransformResults &results,
                                       transform::TransformState &state) {
  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));
  // A read may be erased by a merge, so it cannot be a target itself.
  for (Operation *target : targets)
    if (isa<vector::TransferReadOp>(target))
      return emitSilenceableError()
             << "expected targets that contain reads, not a read";
  for (Operation *target : targets) {
    SmallVector<vector::TransferReadOp> reads;
    target->walk([&](vector::TransferReadOp rd) { reads.push_back(rd); });
    llvm::SmallPtrSet<Operation *, 16> merged;
    for (vector::TransferReadOp a : reads) {
      if (merged.contains(a))
        continue;
      VectorType vt = a.getVectorType();
      for (Operation *op = a->getNextNode(); op; op = op->getNextNode()) {
        auto b = dyn_cast<vector::TransferReadOp>(op);
        if (!b || merged.contains(b))
          continue;
        std::optional<int64_t> d = adjacentReadDim(a, b);
        if (!d || 2 * vt.getNumElements() * vt.getElementTypeBitWidth() >
                      (int64_t)getMaxBits())
          continue;
        if (mayWriteBetween(a->getNextNode(), b, memrefRoot(b.getBase()), b))
          break;
        SmallVector<int64_t> shape(vt.getShape());
        shape[*d] = 2;
        rewriter.setInsertionPoint(a);
        Location loc = a.getLoc();
        auto wide = vector::TransferReadOp::create(
            rewriter, loc, VectorType::get(shape, vt.getElementType()),
            a.getBase(), a.getIndices(), a.getPermutationMapAttr(),
            a.getPadding(), /*mask=*/Value(), a.getInBoundsAttr());
        // Each half as a 1-D slice of the flattened read.
        int64_t n = vt.getNumElements();
        auto flatTy = VectorType::get({2 * n}, vt.getElementType());
        Value flat = vector::ShapeCastOp::create(rewriter, loc, flatTy, wide);
        auto half = [&](int64_t at) -> Value {
          Value h = vector::ExtractStridedSliceOp::create(
              rewriter, loc, flat, ArrayRef<int64_t>{at}, ArrayRef<int64_t>{n},
              ArrayRef<int64_t>{1});
          return vector::ShapeCastOp::create(rewriter, loc, vt, h);
        };
        Value lo = half(0), hi = half(n);
        merged.insert(a);
        merged.insert(b);
        rewriter.replaceOp(a, lo);
        rewriter.replaceOp(b, hi);
        break;
      }
    }
  }
  results.set(llvm::cast<OpResult>(getResult()), targets);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// SinkOperandProducersOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::SinkOperandProducersOp::apply(transform::TransformRewriter &rewriter,
                                         transform::TransformResults &results,
                                         transform::TransformState &state) {
  for (Operation *target : state.getPayloadOps(getTarget()))
    for (int64_t i : getOperandIndices())
      if (i < 0 || i >= target->getNumOperands())
        return emitSilenceableError()
               << "operand " << i << " out of range for " << target->getName();
  for (Operation *target : state.getPayloadOps(getTarget())) {
    Block *block = target->getBlock();
    // The ops of the block that the listed operands depend on.
    llvm::SetVector<Operation *> deps;
    SmallVector<Value> work;
    for (int64_t i : getOperandIndices())
      work.push_back(target->getOperand(i));
    while (!work.empty()) {
      Operation *def = work.pop_back_val().getDefiningOp();
      if (!def || def->getBlock() != block || !deps.insert(def))
        continue;
      llvm::append_range(work, def->getOperands());
      SetVector<Value> captured;
      getUsedValuesDefinedAbove(def->getRegions(), captured);
      llvm::append_range(work, captured);
    }
    // Keep in place the ops that may not move, and the ops they use, which
    // must stay before them.
    llvm::SetVector<Operation *> kept;
    auto keep = [&](Operation *op) {
      SmallVector<Operation *> stack = {op};
      while (!stack.empty()) {
        Operation *o = stack.pop_back_val();
        if (!kept.insert(o))
          continue;
        for (Operation *d : deps)
          if (!kept.contains(d) &&
              llvm::any_of(d->getUsers(), [&](Operation *u) {
                return block->findAncestorOpInBlock(*u) == o;
              }))
            stack.push_back(d);
      }
    };
    for (Operation *op : deps) {
      bool otherUse = llvm::any_of(op->getUsers(), [&](Operation *u) {
        Operation *a = block->findAncestorOpInBlock(*u);
        return a != target && !deps.contains(a);
      });
      if (otherUse || !isMemoryEffectFree(op))
        keep(op);
    }
    // The rest are used only by each other and the target, and use only
    // values defined before them, so they may move in order.
    SmallVector<Operation *> moved;
    for (Operation *op : deps)
      if (!kept.contains(op))
        moved.push_back(op);
    llvm::sort(moved, [](Operation *a, Operation *b) {
      return a->isBeforeInBlock(b);
    });
    for (Operation *op : moved)
      rewriter.moveOpBefore(op, target);
  }
  return DiagnosedSilenceableFailure::success();
}

void transform::SinkOperandProducersOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getTargetMutable(), effects);
  modifiesPayload(effects);
}

//===----------------------------------------------------------------------===//
// SinkViewsIntoOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::SinkViewsIntoOp::apply(transform::TransformRewriter &rewriter,
                                  transform::TransformResults &results,
                                  transform::TransformState &state) {
  for (Operation *target : state.getPayloadOps(getTarget())) {
    if (target->getNumRegions() != 1 ||
        !llvm::hasSingleElement(target->getRegion(0)))
      return emitSilenceableError()
             << "expected an op with one region of one block";
    xilinx::air::sinkIntoRegion(
        rewriter, target->getRegion(0), [](Operation *def) {
          return isLayoutView(def) && isMemoryEffectFree(def);
        });
  }
  return DiagnosedSilenceableFailure::success();
}

void transform::SinkViewsIntoOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getTargetMutable(), effects);
  modifiesPayload(effects);
}

//===----------------------------------------------------------------------===//
// FoldIterArgsIntoInductionVarOp
//===----------------------------------------------------------------------===//

static bool foldIterArgsIntoInductionVar(RewriterBase &rewriter,
                                         scf::ForOp forOp) {
  OpBuilder::InsertionGuard guard(rewriter);
  Location loc = forOp.getLoc();
  Operation *yield = forOp.getBody()->getTerminator();
  bool changed = false;
  for (auto [i, arg] : llvm::enumerate(forOp.getRegionIterArgs())) {
    Type type = arg.getType();
    if (!type.isIntOrIndex())
      continue;
    auto add = yield->getOperand(i).getDefiningOp<arith::AddIOp>();
    if (!add)
      continue;
    Value delta = add.getLhs() == arg   ? add.getRhs()
                  : add.getRhs() == arg ? add.getLhs()
                                        : Value();
    if (!delta || !forOp.isDefinedOutsideOfLoop(delta))
      continue;
    Value init = forOp.getInitArgs()[i];
    Value lb = forOp.getLowerBound(), ub = forOp.getUpperBound(),
          step = forOp.getStep();

    // In the body: init + ((iv - lb) / step) * delta.
    rewriter.setInsertionPointToStart(forOp.getBody());
    Value iters = arith::DivUIOp::create(
        rewriter, loc,
        arith::SubIOp::create(rewriter, loc, forOp.getInductionVar(), lb),
        step);
    Value inBody = arith::AddIOp::create(
        rewriter, loc, init,
        arith::MulIOp::create(
            rewriter, loc,
            getValueOrCreateCastToIndexLike(rewriter, loc, type, iters),
            delta));
    // The add's use too, so the advanced value is right where the body reads
    // it.
    rewriter.replaceAllUsesWith(arg, inBody);

    // After the loop: init + ceil((ub - lb) / step) * delta, or init when
    // the loop runs no iteration.
    rewriter.setInsertionPointAfter(forOp);
    Value span = arith::SubIOp::create(rewriter, loc, ub, lb);
    Value zero = arith::ConstantOp::create(
        rewriter, loc, rewriter.getZeroAttr(span.getType()));
    Value trips = arith::MaxSIOp::create(
        rewriter, loc, zero,
        arith::CeilDivSIOp::create(rewriter, loc, span, step));
    Value after = arith::AddIOp::create(
        rewriter, loc, init,
        arith::MulIOp::create(
            rewriter, loc,
            getValueOrCreateCastToIndexLike(rewriter, loc, type, trips),
            delta));
    rewriter.replaceAllUsesWith(forOp.getResult(i), after);

    // Pass the argument through; canonicalization drops it.
    rewriter.modifyOpInPlace(
        yield, [&, i = i, arg = arg] { yield->setOperand(i, arg); });
    changed = true;
  }
  return changed;
}

DiagnosedSilenceableFailure transform::FoldIterArgsIntoInductionVarOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {
  SmallVector<Operation *> loops;
  for (Operation *target : state.getPayloadOps(getTarget())) {
    auto forOp = dyn_cast<scf::ForOp>(target);
    if (!forOp)
      return emitDefiniteFailure() << "target must be an scf.for";
    foldIterArgsIntoInductionVar(rewriter, forOp);
    loops.push_back(forOp);
  }
  results.set(llvm::cast<OpResult>(getResult()), loops);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// HoistLoopCarriedPackOp
//===----------------------------------------------------------------------===//

namespace {
// An iteration argument packed once and unpacked back into itself per
// iteration: by linalg.pack and linalg.unpack, or by tensor.expand_shape and
// tensor.collapse_shape.
struct LoopCarriedPack {
  unsigned index;
  Operation *pack;
  Operation *unpack;
};
} // namespace

// Whether `v` is a fresh tensor (tensor.empty or bufferization.alloc_tensor)
// built from values available before `forOp`, so it can be built again
// outside the loop.
static bool isRecreatableEmptyTensor(Value v, scf::ForOp forOp) {
  Operation *def = v.getDefiningOp();
  if (!isa_and_present<tensor::EmptyOp>(def)) {
    auto alloc = dyn_cast_if_present<bufferization::AllocTensorOp>(def);
    if (!alloc || alloc.getCopy())
      return false;
  }
  return llvm::all_of(def->getOperands(), [&](Value operand) {
    return forOp.isDefinedOutsideOfLoop(operand);
  });
}

// The value a pack-like op reads, and the tensor it writes into (none for a
// reshape).
static OpOperand *packSourceOperand(Operation *op) {
  if (auto p = dyn_cast<linalg::PackOp>(op))
    return &p.getSourceMutable();
  if (auto e = dyn_cast<tensor::ExpandShapeOp>(op))
    return &e.getSrcMutable();
  return nullptr;
}
static Value packDest(Operation *op) {
  if (auto p = dyn_cast<linalg::PackOp>(op))
    return p.getDest();
  return {};
}
static Value unpackSource(Operation *op) {
  if (auto u = dyn_cast<linalg::UnPackOp>(op))
    return u.getSource();
  return cast<tensor::CollapseShapeOp>(op).getSrc();
}
static Value unpackDest(Operation *op) {
  if (auto u = dyn_cast<linalg::UnPackOp>(op))
    return u.getDest();
  return {};
}

// Whether `unpack` undoes `pack`.
static bool areInverseLayouts(Operation *pack, Operation *unpack) {
  if (pack->getResult(0).getType() != unpackSource(unpack).getType())
    return false;
  if (auto p = dyn_cast<linalg::PackOp>(pack)) {
    auto u = dyn_cast<linalg::UnPackOp>(unpack);
    return u && !p.getPaddingValue() &&
           p.getInnerDimsPos() == u.getInnerDimsPos() &&
           p.getOuterDimsPerm() == u.getOuterDimsPerm() &&
           p.getStaticInnerTiles() == u.getStaticInnerTiles() &&
           p.getInnerTiles().empty() && u.getInnerTiles().empty();
  }
  auto e = cast<tensor::ExpandShapeOp>(pack);
  auto c = dyn_cast<tensor::CollapseShapeOp>(unpack);
  return c && e.getReassociationIndices() == c.getReassociationIndices();
}

static std::optional<LoopCarriedPack> matchLoopCarriedPack(scf::ForOp forOp,
                                                           unsigned index) {
  BlockArgument arg = forOp.getRegionIterArgs()[index];
  // Static shapes only: with them, equal types are equal shapes, so the value
  // packed before the loop has the shape the loop packs each trip, and a
  // destination made outside the loop has the carried value's shape.
  auto isStatic = [](Value v) {
    auto t = dyn_cast<RankedTensorType>(v.getType());
    return t && t.hasStaticShape();
  };
  if (!isStatic(arg))
    return std::nullopt;
  // The unpacked value goes straight back round the loop. An unpack writes
  // all of its destination, so the destination may be the carried value, any
  // tensor available before the loop, or a fresh tensor that can be built
  // again after it.
  Operation *yield = forOp.getBody()->getTerminator();
  Operation *unpack = yield->getOperand(index).getDefiningOp();
  if (!isa_and_present<linalg::UnPackOp, tensor::CollapseShapeOp>(unpack) ||
      !unpack->getResult(0).hasOneUse() || unpack->getParentOp() != forOp)
    return std::nullopt;
  Value uDest = unpackDest(unpack);
  if (uDest && uDest != arg && !forOp.isDefinedOutsideOfLoop(uDest) &&
      !isRecreatableEmptyTensor(uDest, forOp))
    return std::nullopt;
  // The carried value may be the unpack's destination, which it overwrites,
  // but not what it unpacks.
  Operation *pack = nullptr;
  for (OpOperand &use : arg.getUses()) {
    Operation *user = use.getOwner();
    if (user == unpack) {
      auto u = dyn_cast<linalg::UnPackOp>(unpack);
      if (!u || &use != &u.getDestMutable())
        return std::nullopt;
      continue;
    }
    OpOperand *src = packSourceOperand(user);
    if (!src || user->getParentOp() != forOp || &use != src || pack)
      return std::nullopt;
    pack = user;
  }
  if (!pack || !areInverseLayouts(pack, unpack) ||
      !isStatic(pack->getResult(0)) ||
      (unpackDest(unpack) && !isStatic(unpackDest(unpack))))
    return std::nullopt;
  Value dest = packDest(pack);
  if (dest && !forOp.isDefinedOutsideOfLoop(dest) &&
      !isRecreatableEmptyTensor(dest, forOp))
    return std::nullopt;
  return LoopCarriedPack{index, pack, unpack};
}

static FailureOr<std::pair<scf::ForOp, Operation *>>
hoistLoopCarriedPack(RewriterBase &rewriter, scf::ForOp forOp,
                     LoopCarriedPack m) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(forOp);
  IRMapping before;
  before.map(forOp.getRegionIterArgs()[m.index], forOp.getInitArgs()[m.index]);
  Value pDest = packDest(m.pack);
  if (pDest && !forOp.isDefinedOutsideOfLoop(pDest))
    before.map(pDest, rewriter.clone(*pDest.getDefiningOp())->getResult(0));
  Operation *packed = rewriter.clone(*m.pack, before);

  Value computed = unpackSource(m.unpack);
  FailureOr<LoopLikeOpInterface> replaced = forOp.replaceWithAdditionalYields(
      rewriter, packed->getResult(0), /*replaceInitOperandUsesInLoop=*/false,
      [&](OpBuilder &, Location, ArrayRef<BlockArgument>) {
        return SmallVector<Value>{computed};
      });
  if (failed(replaced))
    return failure();
  auto newFor = cast<scf::ForOp>(replaced->getOperation());
  BlockArgument carried = newFor.getRegionIterArgs().back();
  BlockArgument original = newFor.getRegionIterArgs()[m.index];

  // After the loop: unpack the carried value into what the loop returns at
  // the original position, which is now its initial value.
  rewriter.setInsertionPointAfter(newFor);
  IRMapping after;
  after.map(computed, newFor.getResults().back());
  after.map(original, newFor.getResult(m.index));
  Value uDest = unpackDest(m.unpack);
  if (uDest && uDest != original && !newFor.isDefinedOutsideOfLoop(uDest))
    after.map(uDest, rewriter.clone(*uDest.getDefiningOp())->getResult(0));
  Operation *unpacked = rewriter.clone(*m.unpack, after);
  rewriter.replaceAllUsesExcept(newFor.getResult(m.index),
                                unpacked->getResult(0), unpacked);

  // Inside: read the carried value, and pass the original through.
  rewriter.replaceAllUsesWith(m.pack->getResult(0), carried);
  Operation *yield = newFor.getBody()->getTerminator();
  rewriter.modifyOpInPlace(yield,
                           [&] { yield->setOperand(m.index, original); });
  rewriter.eraseOp(m.unpack);
  rewriter.eraseOp(m.pack);
  return std::make_pair(newFor, packed);
}

DiagnosedSilenceableFailure
transform::HoistLoopCarriedPackOp::apply(transform::TransformRewriter &rewriter,
                                         transform::TransformResults &results,
                                         transform::TransformState &state) {
  SmallVector<Operation *> loops, packs;
  for (Operation *target : state.getPayloadOps(getTarget())) {
    auto forOp = dyn_cast<scf::ForOp>(target);
    if (!forOp)
      return emitDefiniteFailure() << "target must be an scf.for";
    bool hoisted = false;
    for (unsigned i = 0; i < forOp.getNumRegionIterArgs(); ++i) {
      std::optional<LoopCarriedPack> m = matchLoopCarriedPack(forOp, i);
      if (!m)
        continue;
      auto result = hoistLoopCarriedPack(rewriter, forOp, *m);
      if (failed(result))
        return emitDefiniteFailure() << "failed to rebuild the loop";
      forOp = result->first;
      packs.push_back(result->second);
      hoisted = true;
    }
    if (!hoisted)
      return emitSilenceableError()
             << "no iteration argument is packed and unpacked in the loop";
    loops.push_back(forOp);
  }
  results.set(llvm::cast<OpResult>(getLoops()), loops);
  results.set(llvm::cast<OpResult>(getPacks()), packs);
  return DiagnosedSilenceableFailure::success();
}

void transform::HoistLoopCarriedPackOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  consumesHandle(getTargetMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

//===----------------------------------------------------------------------===//
// PushUnpackThroughSlicesOp
//===----------------------------------------------------------------------===//

namespace {
// An unpack matched by push_unpack_through_slices: its expand_shape splits
// dim `d` (result dim `b`, extent `s`); `ti` indexes `d`'s inner tile.
struct UnpackSplit {
  linalg::UnPackOp unpack;
  tensor::ExpandShapeOp expand;
  int64_t d, b, s, ti;
  SmallVector<tensor::ExtractSliceOp> slices;
};

static FailureOr<UnpackSplit> matchUnpackSplit(Operation *op,
                                               std::string &why) {
  auto unpack = dyn_cast<linalg::UnPackOp>(op);
  if (!unpack || !unpack->hasOneUse()) {
    why = "expected a linalg.unpack with one user";
    return failure();
  }
  auto expand = dyn_cast<tensor::ExpandShapeOp>(*unpack->user_begin());
  if (!expand) {
    why = "the unpack's user is not an expand_shape";
    return failure();
  }
  // The one source dim the expand splits, into [n, s].
  int64_t d = -1, b = -1;
  for (auto [i, group] : llvm::enumerate(expand.getReassociationIndices())) {
    if (group.size() == 1)
      continue;
    if (group.size() != 2 || d >= 0) {
      why = "expand_shape must split one dim in two";
      return failure();
    }
    d = i;
    b = group[1];
  }
  ArrayRef<int64_t> outShape = expand.getResultType().getShape();
  ArrayRef<int64_t> innerPos = unpack.getInnerDimsPos();
  SmallVector<int64_t> tiles(unpack.getStaticInnerTiles());
  auto it = llvm::find(innerPos, d);
  if (d < 0 || it == innerPos.end() || ShapedType::isDynamic(outShape[b])) {
    why = "the split dim is not a packed dim";
    return failure();
  }
  int64_t s = outShape[b];
  int64_t ti = it - innerPos.begin();
  if (ShapedType::isDynamic(tiles[ti]) || s <= 0 || tiles[ti] % s) {
    why = "the inner tile is not a multiple of the split extent";
    return failure();
  }
  UnpackSplit m{unpack, expand, d, b, s, ti, {}};
  for (Operation *u : expand->getUsers()) {
    auto x = dyn_cast<tensor::ExtractSliceOp>(u);
    if (!x || !x.hasUnitStride() ||
        x.getType().getRank() != expand.getResultType().getRank() - 1) {
      why = "expected rank-reducing slices";
      return failure();
    }
    for (int64_t i = 0; i < (int64_t)outShape.size(); ++i) {
      std::optional<int64_t> off = getConstantIntValue(x.getMixedOffsets()[i]);
      std::optional<int64_t> sz = getConstantIntValue(x.getMixedSizes()[i]);
      bool ok = i == b ? (off && sz == 1) : (off == 0 && sz == outShape[i]);
      if (!ok) {
        why = "a slice must take one index of the split dim, all else";
        return failure();
      }
    }
    m.slices.push_back(x);
  }
  return m;
}
} // namespace

DiagnosedSilenceableFailure transform::PushUnpackThroughSlicesOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {
  // Match every target before rewriting any.
  SmallVector<UnpackSplit> matches;
  for (Operation *op : state.getPayloadOps(getTarget())) {
    std::string why;
    FailureOr<UnpackSplit> m = matchUnpackSplit(op, why);
    if (failed(m))
      return emitSilenceableError() << why;
    matches.push_back(*m);
  }

  SmallVector<Operation *> created;
  for (UnpackSplit &m : matches) {
    linalg::UnPackOp unpack = m.unpack;
    tensor::ExpandShapeOp expand = m.expand;
    int64_t b = m.b, s = m.s, ti = m.ti;
    ArrayRef<int64_t> innerPos = unpack.getInnerDimsPos();
    SmallVector<int64_t> tiles(unpack.getStaticInnerTiles());

    // The packed source with d's tile dim split into [t / s, s].
    Value src = unpack.getSource();
    auto srcTy = cast<RankedTensorType>(src.getType());
    int64_t pos = unpack.getDestType().getRank() + ti;
    SmallVector<int64_t> expShape;
    SmallVector<ReassociationIndices> reassoc;
    for (int64_t i = 0, j = 0; i < srcTy.getRank(); ++i) {
      if (i == pos) {
        expShape.append({tiles[ti] / s, s});
        reassoc.push_back({j, j + 1});
        j += 2;
      } else {
        expShape.push_back(srcTy.getDimSize(i));
        reassoc.push_back({j++});
      }
    }
    rewriter.setInsertionPoint(expand);
    Location loc = unpack.getLoc();
    Value srcExp = tensor::ExpandShapeOp::create(
        rewriter, loc, RankedTensorType::get(expShape, srcTy.getElementType()),
        src, reassoc);
    SmallVector<int64_t> newTiles = tiles;
    newTiles[ti] = tiles[ti] / s;
    SmallVector<OpFoldResult> newTileOfr;
    for (int64_t t : newTiles)
      newTileOfr.push_back(rewriter.getIndexAttr(t));
    for (tensor::ExtractSliceOp x : m.slices) {
      int64_t k = *getConstantIntValue(x.getMixedOffsets()[b]);
      SmallVector<OpFoldResult> offs, sizes, strides;
      SmallVector<int64_t> sliceShape;
      for (int64_t i = 0; i < (int64_t)expShape.size(); ++i) {
        bool pair = i == pos + 1;
        offs.push_back(rewriter.getIndexAttr(pair ? k : 0));
        sizes.push_back(rewriter.getIndexAttr(pair ? 1 : expShape[i]));
        strides.push_back(rewriter.getIndexAttr(1));
        if (!pair)
          sliceShape.push_back(expShape[i]);
      }
      rewriter.setInsertionPoint(x);
      Value part = tensor::ExtractSliceOp::create(
          rewriter, loc,
          RankedTensorType::get(sliceShape, srcTy.getElementType()), srcExp,
          offs, sizes, strides);
      Value dest = tensor::EmptyOp::create(
          rewriter, loc, x.getType().getShape(), x.getType().getElementType());
      auto newUnpack =
          linalg::UnPackOp::create(rewriter, loc, part, dest, innerPos,
                                   newTileOfr, unpack.getOuterDimsPerm());
      rewriter.replaceOp(x, newUnpack.getResult());
      created.push_back(newUnpack);
    }
    rewriter.eraseOp(expand);
    rewriter.eraseOp(unpack);
  }

  // An elementwise generic all of whose inputs are such unpacks, of one layout,
  // runs on the packed values instead, with one unpack after it.
  SmallVector<Operation *> result;
  llvm::SmallPtrSet<Operation *, 8> done;
  for (Operation *u : created) {
    auto up = cast<linalg::UnPackOp>(u);
    if (!up->hasOneUse()) {
      result.push_back(u);
      continue;
    }
    auto gen = dyn_cast<linalg::GenericOp>(*up->user_begin());
    if (!gen || done.contains(gen))
      continue;
    auto sameLayout = [&](linalg::UnPackOp o) {
      return o && o.getInnerDimsPos() == up.getInnerDimsPos() &&
             o.getStaticInnerTiles() == up.getStaticInnerTiles() &&
             o.getOuterDimsPerm() == up.getOuterDimsPerm() &&
             o.getSourceType().getShape() == up.getSourceType().getShape();
    };
    bool ok =
        gen.getNumDpsInits() == 1 && !gen.hasIndexSemantics() &&
        llvm::all_of(gen.getIteratorTypesArray(), linalg::isParallelIterator) &&
        llvm::all_of(gen.getIndexingMapsArray(),
                     [](AffineMap m) { return m.isIdentity(); }) &&
        llvm::all_of(gen.getDpsInputs(),
                     [&](Value v) {
                       return sameLayout(v.getDefiningOp<linalg::UnPackOp>());
                     }) &&
        gen.getRegionOutputArgs()[0].use_empty();
    if (!ok) {
      result.push_back(u);
      continue;
    }
    done.insert(gen);
    rewriter.setInsertionPoint(gen);
    Location loc = gen.getLoc();
    SmallVector<Value> ins;
    for (Value v : gen.getDpsInputs())
      ins.push_back(v.getDefiningOp<linalg::UnPackOp>().getSource());
    auto outTy = cast<RankedTensorType>(gen.getResult(0).getType());
    ArrayRef<int64_t> pshape = up.getSourceType().getShape();
    Value pout =
        tensor::EmptyOp::create(rewriter, loc, pshape, outTy.getElementType());
    int64_t rank = pshape.size();
    SmallVector<AffineMap> maps(ins.size() + 1,
                                rewriter.getMultiDimIdentityMap(rank));
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);
    auto pgen =
        linalg::GenericOp::create(rewriter, loc, TypeRange{pout.getType()}, ins,
                                  ValueRange{pout}, maps, iters);
    pgen->setDiscardableAttrs(gen->getDiscardableAttrDictionary());
    rewriter.cloneRegionBefore(gen.getRegion(), pgen.getRegion(),
                               pgen.getRegion().begin());
    Value dest = tensor::EmptyOp::create(rewriter, loc, outTy.getShape(),
                                         outTy.getElementType());
    SmallVector<OpFoldResult> tilesOfr;
    for (int64_t t : up.getStaticInnerTiles())
      tilesOfr.push_back(rewriter.getIndexAttr(t));
    auto out = linalg::UnPackOp::create(rewriter, loc, pgen.getResult(0), dest,
                                        up.getInnerDimsPos(), tilesOfr,
                                        up.getOuterDimsPerm());
    // The result is an unpack, not a generic: erase `gen` rather than have
    // its handles track a different kind of op.
    rewriter.replaceAllUsesWith(gen.getResult(0), out.getResult());
    rewriter.eraseOp(gen);
    result.push_back(out);
  }
  results.set(llvm::cast<OpResult>(getResult()), result);
  return DiagnosedSilenceableFailure::success();
}

DiagnosedSilenceableFailure transform::ConvertSize1VectorToScalarOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  SmallVector<Operation *> transformedOps;

  for (Operation *target : targets) {
    // Verify target has IsolatedFromAbove trait
    if (!target->hasTrait<OpTrait::IsIsolatedFromAbove>()) {
      return emitDefiniteFailure()
             << "target operation must have IsolatedFromAbove trait";
    }

    MLIRContext *ctx = target->getContext();

    // Apply rewrite patterns using applyPatternsGreedily (not conversion)
    RewritePatternSet patterns(ctx);

    // Add patterns for memory operations and elementwise ops
    patterns.add<ConvertSize1TransferReadToLoad,
                 ConvertSize1TransferWriteToStore, ConvertSize1VectorLoadToLoad,
                 ConvertSize1VectorStoreToStore, ConvertSize1VectorOpsToScalar>(
        ctx);

    if (failed(applyPatternsGreedily(target, std::move(patterns)))) {
      return emitDefiniteFailure()
             << "failed to apply size-1 vector-to-scalar rewrite patterns";
    }

    // Run canonicalization to fold extract(broadcast(x)) -> x
    RewritePatternSet canonPatterns(ctx);
    vector::ExtractOp::getCanonicalizationPatterns(canonPatterns, ctx);
    vector::BroadcastOp::getCanonicalizationPatterns(canonPatterns, ctx);
    if (failed(applyPatternsGreedily(target, std::move(canonPatterns)))) {
      return emitDefiniteFailure()
             << "failed to apply canonicalization patterns "
                "after size-1 vector-to-scalar conversion";
    }

    transformedOps.push_back(target);
  }

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// NormalizeForBoundsOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::NormalizeForBoundsOp::apply(transform::TransformRewriter &rewriter,
                                       transform::TransformResults &results,
                                       transform::TransformState &state) {
#if AIR_ENABLE_AIE
  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  SmallVector<Operation *> transformedOps;

  for (Operation *target : targets) {
    auto forOp = dyn_cast_if_present<scf::ForOp>(target);
    if (!forOp) {
      return emitDefiniteFailure() << "target must be an scf.for operation";
    }

    // Use the utility function from AIRDependencyScheduleOpt to fold
    // affine.apply into loop bounds
    auto newForOp = xilinx::air::foldAffineApplyIntoLoopBounds(forOp, rewriter);
    if (succeeded(newForOp)) {
      // Use the returned ForOp (which may be a new operation)
      transformedOps.push_back(*newForOp);
    } else {
      // No transformation was applied, return the original op
      transformedOps.push_back(forOp);
    }
  }

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
#else
  return emitSilenceableError() << "NormalizeForBoundsOp requires AIE support "
                                   "which is not enabled in this build";
#endif
}

//===----------------------------------------------------------------------===//

namespace xilinx {
namespace air {

std::unique_ptr<Pass> createAIRLinalgCodegenPass() {
  return std::make_unique<AIRLinalgCodegen>();
}

} // namespace air
} // namespace xilinx
