//===- ConvertToAIRPass.cpp -------------------------------------*- C++ -*-===//
//
// Copyright (C) 2019-2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "air/Conversion/ConvertToAIRPass.h"
#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Dialect/AIR/AIRTransformOps.h"
#include "air/Transform/AIRDependencyScheduleOpt.h"
#include "air/Util/Dependency.h"
#include "air/Util/Util.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/ComposeSubView.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallSet.h"

#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

#define DEBUG_TYPE "convert-to-air"

namespace xilinx {
namespace air {

static std::atomic<uint64_t> DmaMemcpyOpID;

static LogicalResult
extractOperandsFromSubview(memref::SubViewOp subview, OpBuilder &builder,
                           SmallVector<Value, 4> &offsets,
                           SmallVector<Value, 4> &sizes,
                           SmallVector<Value, 4> &strides) {
  auto loc = subview.getLoc();

  // Strides: the DMA needs the result type's memory layout strides
  // (= source_stride * subview_stride), not the subview's own strides.
  auto static_offsets = subview.getStaticOffsets();
  auto static_sizes = subview.getStaticSizes();
  auto static_strides = subview.getStaticStrides();
  auto inferredType = llvm::cast<MemRefType>(memref::SubViewOp::inferResultType(
      subview.getSourceType(), static_offsets, static_sizes, static_strides));
  int64_t offset;
  SmallVector<int64_t, 4> layout_strides;
  if (failed(inferredType.getStridesAndOffset(layout_strides, offset)))
    return failure();

  for (auto ls : layout_strides) {
    if (ShapedType::isDynamic(ls))
      return failure();
    strides.push_back(arith::ConstantIndexOp::create(builder, loc, ls));
  }

  // Offsets: the subview's are in the source's coordinates, but the DMA counts
  // an offset in units of its stride, the layout stride above (the source's
  // times the subview's step). In a dim of step s, a constant offset o becomes
  // o / s, with (o mod s) times the source stride carried into the dim of
  // stride 1. An offset that cannot be placed so (dynamic, or no dim of
  // stride 1) becomes a leading unit dim with the source stride.
  auto mixedOffsets = subview.getMixedOffsets();
  int64_t carry = 0;
  SmallVector<OpFoldResult> scaled(mixedOffsets);
  SmallVector<std::pair<OpFoldResult, int64_t>> lead;
  for (unsigned i = 0; i < mixedOffsets.size(); ++i) {
    int64_t step = static_strides[i];
    if (step == 1 || isConstantIntValue(mixedOffsets[i], 0))
      continue;
    if (ShapedType::isDynamic(step) || step <= 0 || layout_strides[i] % step)
      return failure();
    int64_t srcStride = layout_strides[i] / step;
    if (auto off = getConstantIntValue(mixedOffsets[i])) {
      scaled[i] = builder.getIndexAttr(*off / step);
      carry += (*off % step) * srcStride;
      continue;
    }
    lead.push_back({mixedOffsets[i], srcStride});
    scaled[i] = builder.getIndexAttr(0);
  }
  if (carry) {
    auto unit = llvm::find(layout_strides, 1);
    std::optional<int64_t> off;
    if (unit != layout_strides.end())
      off = getConstantIntValue(scaled[unit - layout_strides.begin()]);
    if (off)
      scaled[unit - layout_strides.begin()] =
          builder.getIndexAttr(*off + carry);
    else
      lead.push_back({builder.getIndexAttr(carry), 1});
  }
  for (auto [o, st] : llvm::reverse(lead)) {
    offsets.insert(offsets.begin(),
                   getValueOrCreateConstantIndexOp(builder, loc, o));
    sizes.insert(sizes.begin(),
                 arith::ConstantIndexOp::create(builder, loc, 1));
    strides.insert(strides.begin(),
                   arith::ConstantIndexOp::create(builder, loc, st));
  }
  for (auto ofr : scaled)
    offsets.push_back(getValueOrCreateConstantIndexOp(builder, loc, ofr));
  for (auto ofr : subview.getMixedSizes())
    sizes.push_back(getValueOrCreateConstantIndexOp(builder, loc, ofr));

  return success();
}

static void extractOperandsFromReinterpretCast(
    memref::ReinterpretCastOp reinterpretCast, OpBuilder &builder,
    SmallVector<Value, 4> &offsets, SmallVector<Value, 4> &sizes,
    SmallVector<Value, 4> &strides) {
  auto loc = reinterpretCast.getLoc();

  // Use getMixed* APIs to handle static/dynamic values uniformly.
  for (auto ofr : reinterpretCast.getMixedOffsets())
    offsets.push_back(getValueOrCreateConstantIndexOp(builder, loc, ofr));
  for (auto ofr : reinterpretCast.getMixedSizes())
    sizes.push_back(getValueOrCreateConstantIndexOp(builder, loc, ofr));
  for (auto ofr : reinterpretCast.getMixedStrides())
    strides.push_back(getValueOrCreateConstantIndexOp(builder, loc, ofr));
  // When the reinterpret_cast has fewer offset dimensions than the memref
  // rank (e.g., a single flat offset for a 2D memref), we need to place
  // the flat offset in the correct dimension. For transposed memrefs
  // (stride-1 in the first dimension), the flat offset corresponds to the
  // stride-1 dimension, not the last dimension. Find the stride-1
  // dimension and place the offset there; pad others with zero.
  // Search backward so that ambiguous cases (e.g., strides=[1,1]) default
  // to the last dimension, matching the original prepend-zeros behavior.
  if (offsets.size() < sizes.size()) {
    int strideOneIdx = static_cast<int>(strides.size()) - 1;
    for (int i = static_cast<int>(strides.size()) - 1; i >= 0; --i) {
      if (auto cst =
              getConstantIntValue(reinterpretCast.getMixedStrides()[i])) {
        if (*cst == 1) {
          strideOneIdx = i;
          break;
        }
      }
    }
    // Save existing offsets (typically just one flat offset).
    SmallVector<Value, 4> existingOffsets(offsets);
    offsets.clear();
    for (size_t i = 0; i < sizes.size(); ++i) {
      if (static_cast<int>(i) == strideOneIdx && !existingOffsets.empty()) {
        offsets.push_back(existingOffsets[0]);
      } else {
        offsets.push_back(arith::ConstantIndexOp::create(builder, loc, 0));
      }
    }
  }
}

// Detect self-copies that would produce invalid self-DMAs. After unwrapping
// subview ops, check if src and dst resolve to the same base buffer with
// identical offsets/sizes/strides (including dynamic operands). This can happen
// when structured.pad with copy_back_op creates a redundant copy-back.
static bool isSelfCopy(memref::CopyOp op) {
  Value src = op.getSource();
  Value dst = op.getTarget();

  // Quick check: same SSA value means trivially a self-copy.
  if (src == dst)
    return true;

  // Unwrap subviews to find base buffers and access parameters.
  // Uses getMixedOffsets/Sizes/Strides to correctly handle both static and
  // dynamic operands (avoids false positives from dynamic sentinel values).
  SmallVector<OpFoldResult> srcOffsets, srcSizes, srcStrides;
  SmallVector<OpFoldResult> dstOffsets, dstSizes, dstStrides;

  if (auto subview = src.getDefiningOp<memref::SubViewOp>()) {
    srcOffsets = subview.getMixedOffsets();
    srcSizes = subview.getMixedSizes();
    srcStrides = subview.getMixedStrides();
    src = subview.getSource();
  }

  if (auto subview = dst.getDefiningOp<memref::SubViewOp>()) {
    dstOffsets = subview.getMixedOffsets();
    dstSizes = subview.getMixedSizes();
    dstStrides = subview.getMixedStrides();
    dst = subview.getSource();
  }

  // Different base buffers means not a self-copy.
  if (src != dst)
    return false;

  // Same base buffer: self-copy if no subviews or identical parameters.
  return srcOffsets == dstOffsets && srcSizes == dstSizes &&
         srcStrides == dstStrides;
}

static FailureOr<air::DmaMemcpyNdOp>
matchAndRewriteCopyOp(memref::CopyOp op, RewriterBase &rewriter) {
  auto loc = op.getLoc();
  Value src = op.getSource();
  Value dst = op.getTarget();

  rewriter.setInsertionPoint(op);

  // It must already be a memref
  auto src_type = llvm::dyn_cast_if_present<MemRefType>(src.getType());
  auto dst_type = llvm::dyn_cast_if_present<MemRefType>(dst.getType());
  if (!src_type)
    return failure();

  if (air::isL3(src_type) && air::isL3(dst_type))
    return failure();

  SmallVector<Value, 4> src_offsets, dst_offsets;
  SmallVector<Value, 4> src_strides, dst_strides;
  SmallVector<Value, 4> src_sizes, dst_sizes;

  if (auto subview = src.getDefiningOp<memref::SubViewOp>()) {
    if (failed(extractOperandsFromSubview(subview, rewriter, src_offsets,
                                          src_sizes, src_strides)))
      return failure();
    src = subview.getSource();
    // Also peel a reinterpret_cast if the subview's source is one.
    // For transposed memrefs (stride-1 in the first dimension, i.e. the
    // outer stride is > 1), the reinterpret_cast has a flat offset into
    // the buffer corresponding to the launch's induction variable offset
    // in that dimension. We find the dimension with stride 1 and add the
    // reinterpret_cast offset there; all other offset slots retain the
    // subview offsets which are expressed relative to the cast's base.
    if (auto reinterpretCast = src.getDefiningOp<memref::ReinterpretCastOp>()) {
      // getMixedOffsets: a static offset is an offset too.
      auto rcOffsets = reinterpretCast.getMixedOffsets();
      if (!rcOffsets.empty() && !src_offsets.empty()) {
        // Determine which subview dimension has stride == 1 (innermost).
        // The reinterpret_cast flat offset belongs to that dimension.
        int strideOneIdx = static_cast<int>(src_strides.size()) - 1;
        for (int i = 0; i < static_cast<int>(src_strides.size()); ++i) {
          if (auto cst = getConstantIntValue(src_strides[i])) {
            if (*cst == 1) {
              strideOneIdx = i;
              break;
            }
          }
        }
        // Add the reinterpret_cast flat offset to the stride-1 dimension's
        // subview offset. This is the only dimension where the flat offset
        // adds without a stride multiplier.
        Value rcOff = getValueOrCreateConstantIndexOp(
            rewriter, reinterpretCast.getLoc(), rcOffsets[0]);
        Value combined =
            arith::AddIOp::create(rewriter, reinterpretCast.getLoc(),
                                  src_offsets[strideOneIdx], rcOff);
        src_offsets[strideOneIdx] = combined;
      }
      src = reinterpretCast.getSource();
    }
  } else if (auto reinterpretCast =
                 src.getDefiningOp<memref::ReinterpretCastOp>()) {
    extractOperandsFromReinterpretCast(reinterpretCast, rewriter, src_offsets,
                                       src_sizes, src_strides);
    src = reinterpretCast.getSource();
  }

  if (auto subview = dst.getDefiningOp<memref::SubViewOp>()) {
    if (failed(extractOperandsFromSubview(subview, rewriter, dst_offsets,
                                          dst_sizes, dst_strides)))
      return failure();
    dst = subview.getSource();
    if (auto reinterpretCast = dst.getDefiningOp<memref::ReinterpretCastOp>()) {
      // getMixedOffsets: a static offset is an offset too.
      auto rcOffsets = reinterpretCast.getMixedOffsets();
      if (!rcOffsets.empty() && !dst_offsets.empty()) {
        int strideOneIdx = static_cast<int>(dst_strides.size()) - 1;
        for (int i = 0; i < static_cast<int>(dst_strides.size()); ++i) {
          if (auto cst = getConstantIntValue(dst_strides[i])) {
            if (*cst == 1) {
              strideOneIdx = i;
              break;
            }
          }
        }
        Value rcOff = getValueOrCreateConstantIndexOp(
            rewriter, reinterpretCast.getLoc(), rcOffsets[0]);
        Value combined =
            arith::AddIOp::create(rewriter, reinterpretCast.getLoc(),
                                  dst_offsets[strideOneIdx], rcOff);
        dst_offsets[strideOneIdx] = combined;
      }
      dst = reinterpretCast.getSource();
    }
  } else if (auto reinterpretCast =
                 dst.getDefiningOp<memref::ReinterpretCastOp>()) {
    extractOperandsFromReinterpretCast(reinterpretCast, rewriter, dst_offsets,
                                       dst_sizes, dst_strides);
    dst = reinterpretCast.getSource();
  }

  SmallVector<Value, 4> deps;
  SmallVector<Type, 4> tys;
  auto dma = air::DmaMemcpyNdOp::create(
      rewriter, loc, tys, deps, dst, dst_offsets, dst_sizes, dst_strides, src,
      src_offsets, src_sizes, src_strides, /*pad_before=*/nullptr,
      /*pad_after=*/nullptr);
  dma->setAttr(
      "id", mlir::IntegerAttr::get(mlir::IntegerType::get(op->getContext(), 32),
                                   ++DmaMemcpyOpID));

  rewriter.eraseOp(op);
  return dma;
}

void getUsedConstsAndArgsDefinedAbove(MutableArrayRef<Region> region,
                                      SmallVector<Value, 4> &constants,
                                      SmallVector<Value, 4> &args) {
  getUsedConstsDefinedAbove(region, constants);
  getUsedArgsDefinedAbove(region, args);
}

class MemrefCopyToAIRDmaConversion : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern<memref::CopyOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(memref::CopyOp op,
                                PatternRewriter &rewriter) const override {
    if (isSelfCopy(op)) {
      rewriter.eraseOp(op);
      return success();
    }
    if (failed(matchAndRewriteCopyOp(op, rewriter)))
      return failure();
    return success();
  }
};

// Whether a linalg.copy converts element types (its `cast` attribute), which
// neither a DMA nor memref.copy can do.
static bool convertsElementType(linalg::CopyOp copyOp) {
  auto srcTy = dyn_cast<ShapedType>(copyOp.getInputs().front().getType());
  auto dstTy = dyn_cast<ShapedType>(copyOp.getDpsInits().front().getType());
  return srcTy && dstTy && srcTy.getElementType() != dstTy.getElementType();
}

// Pattern to rewrite `linalg.copy` to `memref.copy`.
class LinalgCopyToMemRefCopy : public OpRewritePattern<linalg::CopyOp> {
  using OpRewritePattern<linalg::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    if (copyOp.hasIndexSemantics() || convertsElementType(copyOp)) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<memref::CopyOp>(
        copyOp, copyOp.getInputs().front(), copyOp.getDpsInits().front());
    return success();
  }
};

// The vector form of mlir::convertScalarToDtype: `v` converted elementwise to
// the element type of `toType`.
static Value convertVectorToDtype(OpBuilder &b, Location loc, Value v,
                                  VectorType toType, bool isUnsigned) {
  Type from = cast<VectorType>(v.getType()).getElementType();
  Type to = toType.getElementType();
  if (isa<FloatType>(from) && isa<IntegerType>(to))
    return isUnsigned ? arith::FPToUIOp::create(b, loc, toType, v).getResult()
                      : arith::FPToSIOp::create(b, loc, toType, v).getResult();
  if (isa<IntegerType>(from) && isa<FloatType>(to))
    return isUnsigned ? arith::UIToFPOp::create(b, loc, toType, v).getResult()
                      : arith::SIToFPOp::create(b, loc, toType, v).getResult();
  unsigned fromBits = from.getIntOrFloatBitWidth();
  unsigned toBits = to.getIntOrFloatBitWidth();
  bool widens = toBits > fromBits;
  if (isa<IntegerType>(from) && widens && isUnsigned && toBits >= 32) {
    // Zero extension to 32 bits, as a sign extension masked to the source
    // width.
    Value ext = arith::ExtSIOp::create(b, loc, toType, v);
    APInt mask = APInt::getLowBitsSet(toBits, fromBits);
    Value m = arith::ConstantOp::create(b, loc, toType,
                                        DenseElementsAttr::get(toType, mask));
    return arith::AndIOp::create(b, loc, ext, m);
  }
  if (isa<IntegerType>(from))
    return widens
               ? (isUnsigned
                      ? arith::ExtUIOp::create(b, loc, toType, v).getResult()
                      : arith::ExtSIOp::create(b, loc, toType, v).getResult())
               : arith::TruncIOp::create(b, loc, toType, v).getResult();
  return widens ? arith::ExtFOp::create(b, loc, toType, v).getResult()
                : arith::TruncFOp::create(b, loc, toType, v).getResult();
}

// Converts `from` into `to`, both in L1, as `copyOp`'s cast does: in vectors
// along the innermost dim, 32 lanes for integer to integer and 16 otherwise,
// or one element at a time when that dim is not contiguous or not a multiple
// of the lanes, or for a conversion convertVectorToDtype does not cover
// (index, floats of equal width).
static void convertInL1(PatternRewriter &rewriter, linalg::CopyOp copyOp,
                        Value from, Value to) {
  Location loc = copyOp.getLoc();
  auto fromTy = cast<MemRefType>(from.getType());
  auto toTy = cast<MemRefType>(to.getType());
  Type fromElt = fromTy.getElementType(), toElt = toTy.getElementType();
  bool isUnsigned = copyOp.getCast() == linalg::TypeFn::cast_unsigned;
  ArrayRef<int64_t> shape = fromTy.getShape();
  int64_t lanes =
      isa<IntegerType>(fromElt) && isa<IntegerType>(toElt) ? 32 : 16;
  auto intOrFloat = [](Type t) { return isa<IntegerType, FloatType>(t); };
  bool equalWidthFloats =
      isa<FloatType>(fromElt) && isa<FloatType>(toElt) &&
      fromElt.getIntOrFloatBitWidth() == toElt.getIntOrFloatBitWidth();
  bool vectorize =
      intOrFloat(fromElt) && intOrFloat(toElt) && !equalWidthFloats &&
      !shape.empty() && shape.back() % lanes == 0 &&
      fromTy.areTrailingDimsContiguous(1) && toTy.areTrailingDimsContiguous(1);
  if (!vectorize)
    lanes = 1;
  auto zero = arith::ConstantIndexOp::create(rewriter, loc, 0).getResult();
  SmallVector<Value> lbs(shape.size(), zero), ubs, steps;
  for (auto [i, size] : llvm::enumerate(shape)) {
    ubs.push_back(arith::ConstantIndexOp::create(rewriter, loc, size));
    steps.push_back(arith::ConstantIndexOp::create(
        rewriter, loc, i + 1 == shape.size() ? lanes : 1));
  }
  Value pad;
  if (vectorize)
    pad = arith::ConstantOp::create(rewriter, loc, fromElt,
                                    rewriter.getZeroAttr(fromElt));
  scf::buildLoopNest(
      rewriter, loc, lbs, ubs, steps,
      [&](OpBuilder &b, Location l, ValueRange ivs) {
        if (!vectorize) {
          Value v = memref::LoadOp::create(b, l, from, ivs);
          Value c = convertScalarToDtype(b, l, v, toElt, isUnsigned);
          memref::StoreOp::create(b, l, c, to, ivs);
          return;
        }
        SmallVector<bool> inBounds{true};
        Value v = vector::TransferReadOp::create(
            b, l, VectorType::get({lanes}, fromElt), from, ivs, pad, inBounds);
        Value c = convertVectorToDtype(b, l, v, VectorType::get({lanes}, toElt),
                                       isUnsigned);
        vector::TransferWriteOp::create(b, l, c, to, ivs, inBounds);
      });
}

// A linalg.copy in a herd that converts element types between L1 and another
// memory space: a DMA of the unconverted elements through an L1 staging
// buffer, and the conversion on the core. Other converting copies are left
// alone: outside a herd no core can convert, and an L1-to-L1 copy is already
// core code.
class LinalgCastCopyToDmaAndL1Conversion
    : public OpRewritePattern<linalg::CopyOp> {
  using OpRewritePattern<linalg::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    if (copyOp.hasIndexSemantics() || !convertsElementType(copyOp))
      return failure();
    Value src = copyOp.getInputs().front();
    Value dst = copyOp.getDpsInits().front();
    auto srcTy = dyn_cast<MemRefType>(src.getType());
    auto dstTy = dyn_cast<MemRefType>(dst.getType());
    if (!srcTy || !dstTy || !srcTy.hasStaticShape() ||
        !copyOp->getParentOfType<air::HerdOp>())
      return failure();
    bool srcL1 = air::isL1(srcTy), dstL1 = air::isL1(dstTy);
    if (srcL1 == dstL1)
      return failure();
    // Contiguous, in L1, with the other side's element type.
    MemRefType l1Ty = srcL1 ? srcTy : dstTy;
    MemRefType otherTy = srcL1 ? dstTy : srcTy;
    auto stageTy =
        MemRefType::get(srcTy.getShape(), otherTy.getElementType(),
                        MemRefLayoutAttrInterface(), l1Ty.getMemorySpace());
    Location loc = copyOp.getLoc();
    rewriter.setInsertionPoint(copyOp);
    Value stage = memref::AllocOp::create(rewriter, loc, stageTy);
    if (dstL1) {
      memref::CopyOp::create(rewriter, loc, src, stage);
      convertInL1(rewriter, copyOp, stage, dst);
    } else {
      convertInL1(rewriter, copyOp, src, stage);
      memref::CopyOp::create(rewriter, loc, stage, dst);
    }
    memref::DeallocOp::create(rewriter, loc, stage);
    rewriter.eraseOp(copyOp);
    return success();
  }
};

// Transpose for a pack/unpack with one outer tile per tiled dim: the dims not
// in `perm` in order, then `perm`; identity when `perm` covers every dim.
static SmallVector<int64_t>
getPackUnpackNormalizedPerm(int rank, ArrayRef<int64_t> perm) {
  if (rank == (int)perm.size()) {
    SmallVector<int64_t> vec;
    for (auto [index, value] : llvm::enumerate(perm))
      vec.push_back(index);
    return vec;
  }
  SmallVector<int64_t> vec;
  for (auto i : llvm::seq<unsigned>(0, rank)) {
    if (llvm::any_of(perm, [i](int64_t elem) { return elem == i; }))
      continue;
    vec.push_back(i);
  }
  vec.insert(vec.end(), perm.begin(), perm.end());
  return vec;
}

// Pattern to lower `linalg.pack` on memrefs into expand_shape + transpose +
// dma_memcpy_nd. LLVM 23 no longer decomposes linalg.pack during
// one-shot-bufferize, so we handle it explicitly in the copy-to-dma pass.
class LinalgPackToAIRDma : public OpRewritePattern<linalg::PackOp> {
  using OpRewritePattern<linalg::PackOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::PackOp op,
                                PatternRewriter &rewriter) const override {
    auto srcType = dyn_cast_if_present<MemRefType>(op.getSource().getType());
    auto dstType = dyn_cast_if_present<MemRefType>(op.getDest().getType());
    if (!srcType || !dstType)
      return failure();
    if (llvm::any_of(op.getStaticInnerTiles(),
                     [](int64_t s) { return ShapedType::isDynamic(s); }))
      return failure();

    // A padding value fills the source up to whole tiles. The DMA moves the
    // source and pads the rest with zero bits, so only a padding value of
    // zero bits can be lowered (not -0.0).
    Value paddingValue = op.getPaddingValue();
    if (paddingValue && !matchPattern(paddingValue, m_PosZeroFloat()) &&
        !matchPattern(paddingValue, m_Zero()))
      return failure();
    // The most a DMA pads a dimension by.
    constexpr int64_t kMaxPad = 65535;

    Location loc = op->getLoc();
    auto innerDimsPos = op.getInnerDimsPos();
    auto innerTiles = op.getStaticInnerTiles();
    auto destShape = dstType.getShape();
    SmallVector<int64_t> transpPerm;
    Value tile = nullptr;
    // Padding per dimension of `tile`, before the transpose.
    SmallVector<int32_t> padAfter;

    // The pack is a plain transpose when every tiled dim has one outer tile
    // and the outer dims keep their order. destShape is indexed by outer
    // position, which outer_dims_perm moves away from the source dim.
    auto outerPerm = op.getOuterDimsPerm();
    auto outerSize = [&](int64_t srcDim) {
      if (outerPerm.empty())
        return destShape[srcDim];
      return destShape[llvm::find(outerPerm, srcDim) - outerPerm.begin()];
    };
    bool identityOuter =
        outerPerm.empty() ||
        llvm::equal(outerPerm, llvm::seq<int64_t>(0, outerPerm.size()));
    if (!identityOuter || llvm::any_of(innerDimsPos, [&](int64_t i) {
          return outerSize(i) != 1;
        })) {
      PackingMetadata packMeta;
      auto perm = linalg::getPackInverseDestPerm(op, packMeta);
      SmallVector<int64_t> stripMinedShape(destShape);
      applyPermutationToVector(stripMinedShape, perm);
      // A pack pads less than one tile, so a padded dim ends inside its last
      // tile. When that is its only tile, the padding is the part of the
      // inner dim past the source. With whole tiles before it, the padding
      // would span two dims, which one DMA cannot express.
      if (paddingValue) {
        padAfter.assign(stripMinedShape.size(), 0);
        for (auto [i, pos] : llvm::enumerate(innerDimsPos)) {
          int64_t size = srcType.getDimSize(pos);
          int64_t tileSize = innerTiles[i];
          if (ShapedType::isDynamic(size))
            return failure();
          int64_t inner = packMeta.insertPositions[i];
          ArrayRef<int64_t> group = packMeta.reassociations[pos];
          int64_t outer = group[0] == inner ? group[1] : group[0];
          int64_t tiles = stripMinedShape[outer];
          if (size == tiles * tileSize)
            continue;
          if (tiles != 1 || tileSize - size > kMaxPad)
            return failure();
          stripMinedShape[inner] = size;
          padAfter[inner] = tileSize - size;
        }
      }
      tile = memref::ExpandShapeOp::create(rewriter, loc, stripMinedShape,
                                           op.getSource(),
                                           packMeta.reassociations);
      transpPerm = invertPermutationVector(perm);
    } else {
      tile = op.getSource();
      transpPerm = getPackUnpackNormalizedPerm(srcType.getRank(), innerDimsPos);
      // Every tiled dim is a single tile here, so its padding is the part
      // past the source. The padding is placed by source dim, which holds
      // only when the inner tiles keep the source's dim order.
      if (paddingValue) {
        padAfter.assign(srcType.getRank(), 0);
        for (auto [i, pos] : llvm::enumerate(innerDimsPos)) {
          int64_t size = srcType.getDimSize(pos);
          if (ShapedType::isDynamic(size) || innerTiles[i] - size > kMaxPad)
            return failure();
          padAfter[pos] = innerTiles[i] - size;
        }
        if (llvm::any_of(padAfter, [](int32_t p) { return p != 0; }) &&
            !llvm::is_sorted(innerDimsPos))
          return failure();
      }
    }
    DenseI32ArrayAttr padBeforeAttr, padAfterAttr;
    if (llvm::any_of(padAfter, [](int32_t p) { return p != 0; })) {
      SmallVector<int32_t> transposed;
      for (int64_t d : transpPerm)
        transposed.push_back(padAfter[d]);
      padBeforeAttr = rewriter.getDenseI32ArrayAttr(
          SmallVector<int32_t>(transposed.size(), 0));
      padAfterAttr = rewriter.getDenseI32ArrayAttr(transposed);
    }

    auto transposeOp = memref::TransposeOp::create(
        rewriter, loc, tile,
        AffineMapAttr::get(
            AffineMap::getPermutationMap(transpPerm, op->getContext())));
    SmallVector<Value, 2> empty;
    xilinx::air::DmaMemcpyNdOp::create(
        rewriter, loc, SmallVector<Type, 1>{}, empty, op.getDest(), empty,
        empty, empty, transposeOp.getResult(), empty, empty, empty,
        /*pad_before=*/padBeforeAttr, /*pad_after=*/padAfterAttr);
    rewriter.eraseOp(op);
    return success();
  }
};

// Pattern to lower `linalg.unpack` on memrefs into transpose +
// dma_memcpy_nd. Mirrors LinalgPackToAIRDma for the inverse direction.
class LinalgUnPackToAIRDma : public OpRewritePattern<linalg::UnPackOp> {
  using OpRewritePattern<linalg::UnPackOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::UnPackOp op,
                                PatternRewriter &rewriter) const override {
    auto srcType = dyn_cast_if_present<MemRefType>(op.getSource().getType());
    auto dstType = dyn_cast_if_present<MemRefType>(op.getDest().getType());
    if (!srcType || !dstType)
      return failure();
    if (llvm::any_of(op.getStaticInnerTiles(),
                     [](int64_t s) { return ShapedType::isDynamic(s); }))
      return failure();

    Location loc = op->getLoc();
    auto innerDimsPos = op.getInnerDimsPos();
    auto srcShape = srcType.getShape();
    SmallVector<int64_t> transpPerm;
    Value tile = nullptr;

    // As for pack: a plain transpose only with one outer tile per tiled dim
    // and the outer dims in order.
    auto outerPerm = op.getOuterDimsPerm();
    auto outerSize = [&](int64_t dstDim) {
      if (outerPerm.empty())
        return srcShape[dstDim];
      return srcShape[llvm::find(outerPerm, dstDim) - outerPerm.begin()];
    };
    bool identityOuter =
        outerPerm.empty() ||
        llvm::equal(outerPerm, llvm::seq<int64_t>(0, outerPerm.size()));
    if (!identityOuter || llvm::any_of(innerDimsPos, [&](int64_t i) {
          return outerSize(i) != 1;
        })) {
      // Non-degenerate case: transpose from packed layout to strip-mined.
      PackingMetadata packMeta;
      auto perm = linalg::getUnPackInverseSrcPerm(op, packMeta);
      tile = op.getSource();
      transpPerm = perm;
    } else {
      // Degenerate inner dims: use normalized permutation (inverted).
      tile = op.getSource();
      transpPerm = getPackUnpackNormalizedPerm(srcType.getRank(), innerDimsPos);
      transpPerm = invertPermutationVector(transpPerm);
    }

    auto transposeOp = memref::TransposeOp::create(
        rewriter, loc, tile,
        AffineMapAttr::get(
            AffineMap::getPermutationMap(transpPerm, op->getContext())));
    SmallVector<Value, 2> empty;
    xilinx::air::DmaMemcpyNdOp::create(
        rewriter, loc, SmallVector<Type, 1>{}, empty, op.getDest(), empty,
        empty, empty, transposeOp.getResult(), empty, empty, empty,
        /*pad_before=*/nullptr, /*pad_after=*/nullptr);
    rewriter.eraseOp(op);
    return success();
  }
};

class AffineParToHerdConversion
    : public OpRewritePattern<affine::AffineParallelOp> {
public:
  using OpRewritePattern<affine::AffineParallelOp>::OpRewritePattern;

  AffineParToHerdConversion(MLIRContext *ctx,
                            SmallPtrSet<Operation *, 8> &filteredOps)
      : OpRewritePattern(ctx), filteredOps(filteredOps){};

  LogicalResult matchAndRewrite(affine::AffineParallelOp op,
                                PatternRewriter &rewriter) const override {

    if (op.getNumDims() != 2) {
      return op->emitOpError(
          "failed conversion to 'air.herd': only 2d loops are supported");
    }

    normalizeAffineParallel(op);

    auto loc = op.getLoc();
    auto ub0 = dyn_cast_if_present<AffineConstantExpr>(
        op.getUpperBoundsMap().getResult(0));
    auto ub1 = dyn_cast_if_present<AffineConstantExpr>(
        op.getUpperBoundsMap().getResult(1));

    if (!ub0 || !ub1) {
      return op->emitOpError("failed conversion to 'air.herd': only constant "
                             "loop bounds are supported");
    }

    SmallVector<Value, 4> args;
    SmallVector<Value, 4> constants;
    getUsedConstsAndArgsDefinedAbove(op.getRegion(), constants, args);
    SmallVector<Value, 2> dims{
        arith::ConstantIndexOp::create(rewriter, loc, ub0.getValue()),
        arith::ConstantIndexOp::create(rewriter, loc, ub1.getValue())};
    auto launch = air::HerdOp::create(rewriter, op.getLoc(), dims, args);

    if (auto attr =
            op->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
      launch->setAttr(SymbolTable::getSymbolAttrName(), attr);

    auto &bb = launch.getBody().front();
    auto ivs = op.getIVs();
    ivs[0].replaceAllUsesWith(launch.getIds()[0]);
    ivs[1].replaceAllUsesWith(launch.getIds()[1]);
    auto &body = op.getBody()->getOperations();
    bb.getOperations().splice(bb.begin(), body, body.begin(), --body.end());
    rewriter.setInsertionPointToStart(&launch.getRegion().front());
    replaceAllUsesOfConstsInRegionWithNew(constants, rewriter,
                                          launch.getRegion());

    int i = 0;
    auto kernel_args = launch.getKernelArguments();
    for (Value v : args)
      replaceAllUsesInRegionWith(v, kernel_args[i++], launch.getRegion());

    rewriter.eraseOp(op);

    return success();
  }

private:
  llvm::SmallPtrSet<Operation *, 8> filteredOps;
};

LogicalResult normalizeScfParallel(scf::ParallelOp parOp,
                                   PatternRewriter &rewriter) {

  // everything must be a constant
  for (auto step : parOp.getStep())
    if (!step.getDefiningOp<arith::ConstantIndexOp>())
      return parOp->emitOpError("failed to normalize: step is not a constant");
  for (auto lowerBound : parOp.getLowerBound())
    if (!lowerBound.getDefiningOp<arith::ConstantIndexOp>())
      return parOp->emitOpError(
          "failed to normalize: lower bound is not a constant");
  for (auto upperBound : parOp.getUpperBound())
    if (!upperBound.getDefiningOp<arith::ConstantIndexOp>())
      return parOp->emitOpError(
          "failed to normalize: upper bound is not a constant");

  SmallVector<Value> new_step;
  SmallVector<Value> new_ub;
  SmallVector<Value> new_lb;

  for (unsigned i = 0; i < parOp.getNumLoops(); i++) {
    Value iv = parOp.getInductionVars()[i];
    Value sv = parOp.getStep()[i];
    Value lbv = parOp.getLowerBound()[i];
    Value ubv = parOp.getUpperBound()[i];
    auto s = sv.getDefiningOp<arith::ConstantIndexOp>().value();
    auto lb = lbv.getDefiningOp<arith::ConstantIndexOp>().value();
    auto ub = ubv.getDefiningOp<arith::ConstantIndexOp>().value();

    auto new_ub_int = (ub - lb) / s;
    if ((new_ub_int * s) != (ub - lb))
      return parOp->emitOpError()
             << "failed to normalize: step '" << s
             << "' does not evenly divide range '" << (ub - lb) << "'";

    auto loc = parOp.getLoc();
    new_ub.push_back(arith::ConstantIndexOp::create(rewriter, loc, new_ub_int));
    new_lb.push_back(arith::ConstantIndexOp::create(rewriter, loc, 0));
    new_step.push_back(arith::ConstantIndexOp::create(rewriter, loc, 1));
    AffineExpr d0 = rewriter.getAffineDimExpr(0);
    AffineExpr mul = d0 * s;
    AffineExpr add = mul + lb;
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(parOp.getBody());
      auto map = AffineMap::get(1, 0, add);
      auto new_iv = affine::AffineApplyOp::create(rewriter, loc, map, iv);
      SmallPtrSet<Operation *, 1> keep{new_iv};
      iv.replaceAllUsesExcept(new_iv.getResult(), keep);
    }
  }

  parOp.getLowerBoundMutable().assign(new_lb);
  parOp.getUpperBoundMutable().assign(new_ub);
  parOp.getStepMutable().assign(new_step);

  return success();
}

void InsertEmptyLaunchOverHerd(air::HerdOp op, bool insertSegment = true) {
  OpBuilder builder(op);
  if (op->getParentOfType<air::SegmentOp>() ||
      op->getParentOfType<air::LaunchOp>())
    return;

  auto loc = op.getLoc();

  // Collect kernel operands
  SmallVector<Value, 4> args(op.getKernelOperands());

  // Launch of size 1 in each dimension
  SmallVector<Value, 4> launchSizes;
  for (unsigned i = 0; i < op.getNumDims(); ++i)
    launchSizes.push_back(arith::ConstantIndexOp::create(builder, loc, 1));

  // Create LaunchOp
  air::LaunchOp launch;
  if (op.getAsyncToken())
    launch = air::LaunchOp::create(builder, loc, op.getAsyncDependencies(),
                                   launchSizes, args, true);
  else
    launch = air::LaunchOp::create(builder, loc, launchSizes, args);

  builder.setInsertionPointToStart(&launch.getRegion().front());

  // Create optional SegmentOp
  air::SegmentOp segment;

  if (insertSegment) {
    SmallVector<Value, 4> segmentOpers(launch.getIds());
    llvm::append_range(segmentOpers, launch.getSize());
    llvm::append_range(segmentOpers, launch.getKernelArguments());
    SmallVector<Value> segmentSizes; // TODO: Currently we generate
                                     // single-iteration segments only.
    if (op.getAsyncToken())
      segment = air::SegmentOp::create(builder, loc, ValueRange{}, segmentSizes,
                                       segmentOpers, true);
    else
      segment =
          air::SegmentOp::create(builder, loc, segmentSizes, segmentOpers);
    builder.setInsertionPointToStart(&segment.getRegion().front());
  }

  // Construct new HerdOp in the correct region
  SmallVector<Value, 2> herdSizes;
  for (auto v : op.getSizeOperands())
    herdSizes.push_back(builder.clone(*v.getDefiningOp())->getResult(0));

  air::HerdOp newHerd;
  SmallVector<Value, 4> herdOpers;
  if (insertSegment) {
    llvm::append_range(herdOpers, segment.getIds());
    llvm::append_range(herdOpers, segment.getSize());
    llvm::append_range(herdOpers, segment.getKernelArguments());
  } else {
    llvm::append_range(herdOpers, launch.getIds());
    llvm::append_range(herdOpers, launch.getSize());
    llvm::append_range(herdOpers, launch.getKernelArguments());
  }
  if (op.getAsyncToken())
    newHerd = air::HerdOp::create(builder, loc, ValueRange{}, herdSizes,
                                  herdOpers, true);
  else
    newHerd = air::HerdOp::create(builder, loc, herdSizes, herdOpers);

  // Map values from old Herd to new Herd
  IRMapping remap;
  for (unsigned i = 0; i < op.getNumDims(); ++i) {
    remap.map(op.getIds()[i], newHerd.getIds()[i]);
    remap.map(op.getSize()[i], newHerd.getSize()[i]);
  }
  for (unsigned i = 0; i < op.getNumKernelOperands(); i++) {
    int blockArgOffset = launch.getNumDims() *
                         2; // Each dim has an induction variable and a size.
    if (segment)
      blockArgOffset += segment.getNumDims() * 2;
    remap.map(op.getKernelArgument(i),
              newHerd.getKernelArgument(blockArgOffset + i));
  }

  builder.setInsertionPointToStart(&newHerd.getRegion().front());
  for (Operation &o : op.getBody().front().without_terminator())
    builder.clone(o, remap);

  // Copy symbol and attributes
  if (auto attr =
          op->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
    newHerd->setAttr(SymbolTable::getSymbolAttrName(), attr);
  if (op.getLinkWith())
    newHerd.setLinkWith(op.getLinkWith());

  if (auto token = op.getAsyncToken())
    replaceAllUsesInRegionWith(token, launch.getAsyncToken(),
                               *op->getParentRegion());

  op->erase();
}

// func.call itself has a `link_with` which we can absorb into air.herd.
// Walk through all the func.call operations (immediate/nested children)
// within parallel loop. Currently we only assume and enforce that we relay
// `link_with` information from just one func.call op. A call of a function
// the module defines (not a declaration) links nothing.
static void propagateLinkWith(Operation *op, air::HerdOp herdOp) {
  auto moduleOp = op->getParentOfType<ModuleOp>();
  op->walk([&](func::CallOp callOp) {
    // Fetch name.
    StringRef fnName = callOp.getCallee();
    auto fnDecl = dyn_cast_or_null<func::FuncOp>(
        SymbolTable::lookupSymbolIn(moduleOp, fnName));
    if (!fnDecl) {
      callOp->emitOpError("expected function declaration");
      return WalkResult::interrupt();
    }
    if (!fnDecl.isExternal())
      return WalkResult::advance();
    if (!fnDecl->hasAttr("link_with")) {
      callOp->emitOpError(
          "expected 'link_with' construct for the function declaration.");
      return WalkResult::interrupt();
    }
    herdOp->setAttr("link_with", fnDecl->getAttr("link_with"));
    return WalkResult::interrupt();
  });
}

// Given an scf.parallel loop with N dimensions, return a pair of outer- and
// inner-scf.parallel loops, such that the inner loop has `innerNumLoops` loops,
// and the outer loop has `N - innerNumLoops` loops.
FailureOr<std::pair<scf::ParallelOp, scf::ParallelOp>>
separateScfParallel(scf::ParallelOp op, unsigned innerNumLoops,
                    OpBuilder &builder) {
  if (innerNumLoops >= op.getNumLoops())
    return failure();
  auto loc = op->getLoc();

  unsigned outerNumLoops = op.getNumLoops() - innerNumLoops;
  SmallVector<Value, 2> outerLowerBounds, outerUpperBounds, outerSteps;
  SmallVector<Value, 2> innerLowerBounds, innerUpperBounds, innerSteps;

  for (unsigned i = 0, e = outerNumLoops; i < e; ++i) {
    outerLowerBounds.push_back(op.getLowerBound()[i]);
    outerUpperBounds.push_back(op.getUpperBound()[i]);
    outerSteps.push_back(op.getStep()[i]);
  }
  scf::ParallelOp outerLoop = scf::ParallelOp::create(
      builder, loc, outerLowerBounds, outerUpperBounds, outerSteps);
  for (unsigned i = 0, e = outerNumLoops; i < e; ++i)
    op.getInductionVars()[i].replaceAllUsesWith(
        outerLoop.getInductionVars()[i]);
  for (unsigned i = outerNumLoops, e = op.getNumLoops(); i < e; ++i) {
    innerLowerBounds.push_back(op.getLowerBound()[i]);
    innerUpperBounds.push_back(op.getUpperBound()[i]);
    innerSteps.push_back(op.getStep()[i]);
  }
  builder.setInsertionPointToStart(outerLoop.getBody());
  scf::ParallelOp innerLoop = scf::ParallelOp::create(
      builder, loc, innerLowerBounds, innerUpperBounds, innerSteps);
  for (unsigned i = outerNumLoops, e = op.getNumLoops(); i < e; ++i)
    op.getInductionVars()[i].replaceAllUsesWith(
        innerLoop.getInductionVars()[i - outerNumLoops]);
  auto &body = op.getBody()->getOperations();
  innerLoop.getBody()->getOperations().splice(innerLoop.getBody()->begin(),
                                              body, body.begin(), --body.end());
  return std::make_pair(outerLoop, innerLoop);
}

// Create a new air.channel symbol in the module for the cascade pipeline.
// The symbol name is unique in the module, and the channel is tagged with
// the "npu_cascade" attribute.
air::ChannelOp
createCascadeChannelOp(OpBuilder &builder, ModuleOp module, Location loc,
                       SmallVector<int64_t> channel_bundle_sizes) {

  // Generate a unique channel symbol name within the module.
  std::string cname = air::createChannelName(module);

  // Insert the channel op at the top of the module body, but *after* any
  // existing channel ops (so channels are grouped together).
  OpBuilder::InsertionGuard guard(builder);
  Operation *o = &module.getBody()->front();
  while (dyn_cast_or_null<air::ChannelOp>(o))
    o = o->getNextNode();
  builder.setInsertionPoint(o);

  // Create the channel op with the given bundle sizes and "npu_cascade" tag.
  auto channel_op = air::ChannelOp::create(
      builder, loc, cname, builder.getI64ArrayAttr(channel_bundle_sizes),
      builder.getStringAttr("npu_cascade"));

  return channel_op;
}

// Transform an scf.reduce inside an scf.parallel into an affine.if pipeline
// split into prologue, steady-state (pipeline body), and epilogue, connected
// by cascade channels. Clones necessary producers/consumers into each stage.
LogicalResult ScfReduceToAffineIf(scf::ReduceOp reduceOp,
                                  air::HierarchyInterface hierOp,
                                  PatternRewriter &rewriter) {
  Location loc = hierOp.getLoc();

  // Ensure the reduce is under an scf.parallel and collect initial values.
  auto parallelOp = reduceOp->getParentOfType<scf::ParallelOp>();
  auto parInitValues = parallelOp.getInitVals();
  if (!parallelOp)
    return rewriter.notifyMatchFailure(reduceOp,
                                       "reduce not under scf.parallel");
  if (parallelOp.getNumLoops() != static_cast<int64_t>(parInitValues.size()))
    return rewriter.notifyMatchFailure(reduceOp, "init vals size mismatch");

  // Get constant upper bounds for each parallel dimension (must be > 0).
  // Subtract one so that bounds represent the last iteration index.
  SmallVector<int64_t> ubCsts;
  for (Value ub : parallelOp.getUpperBound()) {
    auto c = getConstantIntValue(ub);
    if (!c)
      return rewriter.notifyMatchFailure(parallelOp,
                                         "non-constant upper bound");
    if (*c <= 0)
      return rewriter.notifyMatchFailure(parallelOp, "upper bound <= 0");
    ubCsts.push_back(*c - 1);
  }

  // Create a cascade channel op sized according to the upper bounds.
  air::ChannelOp newCascadeChannel =
      createCascadeChannelOp(rewriter, hierOp->getParentOfType<ModuleOp>(), loc,
                             /*channel_bundle_sizes*/ ubCsts);

  // === Identify ops to clone into each pipeline stage ===

  SmallVector<SetVector<Operation *>> VecOfProducer, VecOfConsumers;

  // For each init value, record its defining op (if any) and any other
  // user ops except the parallel op itself -- these are "producers" to clone.
  for (auto val : parInitValues) {
    SetVector<Operation *> producers;
    if (auto defOp = val.getDefiningOp())
      producers.insert(defOp);
    for (auto user : val.getUsers()) {
      if (user == parallelOp)
        continue;
      producers.insert(user);
    }
    VecOfProducer.push_back(producers);
  }

  // For each parallel result, record all of its users -- these are "consumers".
  for (auto res : parallelOp->getResults()) {
    auto resUsers = res.getUsers();
    SetVector<Operation *> consumers(resUsers.begin(), resUsers.end());
    VecOfConsumers.push_back(consumers);
  }

  // === Small helper lambdas for code reuse ===

  // Compute "decremented" index values (iv - 1) for channel index operands.
  auto decIndices = [&](ValueRange ifOpers) {
    SmallVector<Value> idx;
    idx.reserve(ifOpers.size());
    Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
    for (Value v : ifOpers)
      idx.push_back(arith::SubIOp::create(rewriter, loc, v, c1));
    return idx;
  };

  // Emit a ChannelPutOp with given channel name, indices, and value.
  auto emitChannelPut = [&](StringRef ch, ValueRange idx, Value val) {
    air::ChannelPutOp::create(rewriter, loc, /*types*/ TypeRange{},
                              /*async_deps*/ ValueRange{}, ch, idx, val,
                              /*offsets*/ ValueRange{},
                              /*sizes*/ ValueRange{},
                              /*strides*/ ValueRange{},
                              /*pad_before=*/nullptr, /*pad_after=*/nullptr);
  };

  // Emit a ChannelGetOp with given channel name, indices, and value.
  auto emitChannelGet = [&](StringRef ch, ValueRange idx, Value val) {
    air::ChannelGetOp::create(rewriter, loc, /*types*/ TypeRange{},
                              /*async_deps*/ ValueRange{}, ch, idx, val,
                              /*offsets*/ ValueRange{},
                              /*sizes*/ ValueRange{},
                              /*strides*/ ValueRange{},
                              /*pad_before=*/nullptr, /*pad_after=*/nullptr);
  };

  // Clone a list of ops into the current insertion point using a remap.
  auto cloneOps = [&](const auto &ops, IRMapping &map) {
    for (Operation *o : ops)
      rewriter.clone(*o, map);
  };

  // Clone the body of the reduction for the given dim, remapping lhs/rhs.
  auto cloneReductionBody = [&](int64_t dim, IRMapping &map) {
    Block &blk = reduceOp.getReductions()[dim].front();
    BlockArgument lhs = blk.getArgument(0);
    BlockArgument rhs = blk.getArgument(1);
    map.map(lhs, reduceOp.getOperands()[dim]);
    map.map(rhs, map.lookupOrDefault(parInitValues[dim]));
    for (Operation &o : blk.without_terminator())
      rewriter.clone(o, map);
  };

  // === Prologue stage ===
  // Builds an IntegerSet that selects the last iteration of the parallel loop.
  auto makePrologueSet = [](scf::ParallelOp parallelOp) {
    auto ctx = parallelOp->getContext();
    SmallVector<AffineExpr> constraints;
    SmallVector<bool> eqFlags;
    for (auto dim : llvm::seq<int64_t>(0, parallelOp.getNumLoops())) {
      auto ubCst = getConstantIntValue(parallelOp.getUpperBound()[dim]);
      constraints.push_back(getAffineSymbolExpr(dim, ctx) -
                            getAffineConstantExpr(*ubCst - 1, ctx));
      eqFlags.push_back(true);
    }
    return IntegerSet::get(0, parallelOp.getNumLoops(), constraints, eqFlags);
  };
  IntegerSet prologIS = makePrologueSet(parallelOp);

  // Condition operands for the if-ops: hierarchy IDs for each parallel IV.
  SmallVector<Value> ifOpers(hierOp.getIds().begin(),
                             hierOp.getIds().begin() +
                                 parallelOp.getNumLoops());

  // Outer if: prologue vs everything else.
  auto ifTop = affine::AffineIfOp::create(rewriter, loc, prologIS, ifOpers,
                                          /*has_else*/ true);
  rewriter.setInsertionPointToStart(ifTop.getThenBlock());

  // Prologue execution: clone producers and first reduction step, then put into
  // channel.
  auto runProlog = [&] {
    IRMapping prologRemap;
    for (auto dim : llvm::seq<int64_t>(0, parallelOp.getNumLoops())) {
      prologRemap.map(parallelOp.getInductionVars()[dim], hierOp.getIds()[dim]);
    }
    for (int64_t dim = 0, N = VecOfProducer.size(); dim < N; ++dim) {
      cloneOps(VecOfProducer[dim], prologRemap);
      cloneReductionBody(dim, prologRemap);
      emitChannelPut(newCascadeChannel.getSymName(), decIndices(ifOpers),
                     reduceOp.getOperands()[dim]);
    }
  };
  runProlog();

  // === Pipeline body (steady state) ===
  // IntegerSet selects iterations that are neither first nor last.
  auto makePplBodySet = [](scf::ParallelOp parallelOp) {
    auto ctx = parallelOp->getContext();
    SmallVector<AffineExpr> constraints;
    SmallVector<bool> eqFlags;
    for (auto dim : llvm::seq<int64_t>(0, parallelOp.getNumLoops())) {
      auto ubCst = getConstantIntValue(parallelOp.getUpperBound()[dim]);
      auto symbolExpr = getAffineSymbolExpr(dim, ctx);
      constraints.push_back(symbolExpr - getAffineConstantExpr(1, ctx));
      eqFlags.push_back(false);
      constraints.push_back(getAffineConstantExpr(*ubCst - 2, ctx) -
                            symbolExpr);
      eqFlags.push_back(false);
    }

    return IntegerSet::get(0, parallelOp.getNumLoops(), constraints, eqFlags);
  };
  IntegerSet pplBodyIS = makePplBodySet(parallelOp);

  // Else branch of prologue: steady state vs epilogue.
  rewriter.setInsertionPointToStart(ifTop.getElseBlock());
  auto elIfTop = affine::AffineIfOp::create(rewriter, loc, pplBodyIS, ifOpers,
                                            /*has_else*/ true);
  rewriter.setInsertionPointToStart(elIfTop.getThenBlock());

  // Steady-state: clone producers, get from channel, do reduction, put back.
  auto runPipelineBody = [&] {
    IRMapping pplBodyRemap;
    for (auto dim : llvm::seq<int64_t>(0, parallelOp.getNumLoops())) {
      pplBodyRemap.map(parallelOp.getInductionVars()[dim],
                       hierOp.getIds()[dim]);
    }
    for (int64_t dim = 0, N = VecOfProducer.size(); dim < N; ++dim) {
      cloneOps(VecOfProducer[dim], pplBodyRemap);
      emitChannelGet(newCascadeChannel.getSymName(), ifOpers,
                     pplBodyRemap.lookupOrDefault(parInitValues[dim]));
      cloneReductionBody(dim, pplBodyRemap);
      emitChannelPut(newCascadeChannel.getSymName(), decIndices(ifOpers),
                     reduceOp.getOperands()[dim]);
    }
  };
  runPipelineBody();

  // === Epilogue ===
  // Else branch of steady-state: final iteration of pipeline.
  rewriter.setInsertionPointToStart(elIfTop.getElseBlock());

  auto runEpilog = [&] {
    IRMapping epilogRemap;
    for (auto dim : llvm::seq<int64_t>(0, parallelOp.getNumLoops())) {
      epilogRemap.map(parallelOp.getInductionVars()[dim], hierOp.getIds()[dim]);
    }
    for (int64_t dim = 0, N = VecOfProducer.size(); dim < N; ++dim) {
      cloneOps(VecOfProducer[dim], epilogRemap);
      emitChannelGet(newCascadeChannel.getSymName(), ifOpers,
                     epilogRemap.lookupOrDefault(parInitValues[dim]));
      cloneReductionBody(dim, epilogRemap);

      // Map final reduction results to parallel loop results for consumer
      // cloning.
      epilogRemap.map(parallelOp->getResult(dim), reduceOp.getOperands()[dim]);
      for (auto *o : VecOfConsumers[dim]) {
        air::cloneOpAndOperands(rewriter, epilogRemap, o);
      }
    }
  };
  runEpilog();

  // === Cleanup ===
  // Remove original producer and consumer ops that have been cloned into
  // stages.
  llvm::SetVector<Operation *> toErase;
  for (auto &sv : VecOfProducer)
    toErase.insert(sv.begin(), sv.end());
  for (auto &sv : VecOfConsumers)
    toErase.insert(sv.begin(), sv.end());
  for (Operation *op : toErase)
    rewriter.eraseOp(op);

  return success();
}

// Clones into `region` each view of an L1 buffer that it uses from above,
// when the view's other operands are constants: the herd then takes the
// buffer itself as an operand, which core outlining needs, and herds sharing
// the buffer get one name.
static void sinkL1ViewsIntoRegion(Region &region, PatternRewriter &rewriter) {
  Operation *parent = region.getParentOp();
  // a view whose chain of views down to an L1 buffer takes only constants
  // besides its source
  auto l1View = [](Operation *def) {
    if (!isa<ViewLikeOpInterface>(def))
      return false;
    Value root;
    for (Operation *d = def; d; d = root.getDefiningOp()) {
      auto view = dyn_cast<ViewLikeOpInterface>(d);
      if (!view)
        break;
      if (!llvm::all_of(d->getOperands(), [&](Value x) {
            return x == view.getViewSource() || matchPattern(x, m_Constant());
          }))
        return false;
      root = view.getViewSource();
    }
    auto rootTy = dyn_cast<MemRefType>(root.getType());
    return rootTy && air::isL1(rootTy);
  };
  air::sinkIntoRegion(rewriter, region, [&](Operation *def) {
    // (a constant only the sunk views use goes in with them)
    if (def->hasTrait<OpTrait::ConstantLike>())
      return llvm::all_of(def->getUsers(), [&](Operation *u) {
        return !parent->isProperAncestor(u) || isa<ViewLikeOpInterface>(u);
      });
    return l1View(def);
  });
}

template <typename hierTy>
FailureOr<hierTy> ScfParToAIRHierarchyConversionImpl(
    scf::ParallelOp parOp, SmallPtrSet<Operation *, 8> &filteredOps,
    int firstDim, int fixedNumLoops, PatternRewriter &rewriter) {
  scf::ParallelOp op = parOp;

  if (fixedNumLoops > 0 && firstDim > fixedNumLoops) {
    parOp->emitOpError("firstDim exceeds fixedNumLoops.");
    return failure();
  }

  if (!filteredOps.contains(op))
    return failure();

  if (failed(normalizeScfParallel(op, rewriter)))
    return failure();

  auto loc = op.getLoc();

  // If given a positive `fixedNumLoops`, separate the scf.parallel by
  // `fixedNumLoops`.
  if (fixedNumLoops > 0 && op.getNumLoops() > (unsigned)fixedNumLoops) {
    auto parPair = separateScfParallel(op, (unsigned)fixedNumLoops, rewriter);
    if (failed(parPair))
      return failure();
    op = parPair->second; // Assign op to be the inner scf.parallel.
  }

  int newHierNumLoops = fixedNumLoops > 0 ? fixedNumLoops : op.getNumLoops();
  SmallVector<int, 2> bounds(newHierNumLoops, 1);
  for (unsigned int i = 0; i < op.getNumLoops(); i++) {
    // these are arith.constant after normalizeScfParallel
    auto to_int = [](Value v) {
      return cast<arith::ConstantIndexOp>(v.getDefiningOp()).value();
    };
    auto ub_int = to_int(op.getUpperBound()[i]);
    auto step_int = to_int(op.getStep()[i]);
    bounds[i] = ub_int / step_int;
  }
  if constexpr (std::is_same_v<hierTy, air::HerdOp>)
    sinkL1ViewsIntoRegion(op.getRegion(), rewriter);
  SmallVector<Value, 4> args;
  SmallVector<Value, 4> constants;
  getUsedArgsDefinedAbove(op.getRegion(), args);
  SmallVector<int> ids;
  for (int i = 0; i < newHierNumLoops; i++) {
    ids.push_back((firstDim + i) % newHierNumLoops);
  }
  SmallVector<Value, 2> dims;
  for (auto id : ids)
    dims.push_back(arith::ConstantIndexOp::create(rewriter, loc, bounds[id]));
  auto hierOp = hierTy::create(rewriter, op.getLoc(), dims, args);
  // Transfer the padding attributes from scf.parallel to air hierarchy op.
  for (StringRef name : {"air.actual_sizes", "air.tile_sizes"})
    if (auto sizes = op->getAttrOfType<DenseI64ArrayAttr>(name))
      hierOp->setAttr(name, sizes);
  auto &body = op.getBody()->getOperations();
  if (auto herdOp = dyn_cast_if_present<air::HerdOp>(hierOp.getOperation()))
    propagateLinkWith(op, herdOp);
  auto &bb = hierOp.getBody().front();
  auto ivs = op.getInductionVars();
  for (unsigned i = 0; i < op.getNumLoops(); i++) {
    ivs[i].replaceAllUsesWith(hierOp.getIds()[ids[i]]);
  }
  bb.getOperations().splice(bb.begin(), body, body.begin(), --body.end());

  // If scf.parallel has scf.reduce with non-empty region, then convert to
  // affine.if.
  auto reduceOp =
      dyn_cast_if_present<scf::ReduceOp>(op.getBody()->getTerminator());
  if (!reduceOp.getReductions().empty()) {
    rewriter.setInsertionPoint(bb.getTerminator());
    if (failed(ScfReduceToAffineIf(reduceOp, hierOp, rewriter)))
      return failure();
  }

  rewriter.setInsertionPointToStart(&hierOp.getRegion().front());
  getUsedConstsDefinedAbove(hierOp.getRegion(), constants);
  replaceAllUsesOfConstsInRegionWithNew(constants, rewriter,
                                        hierOp.getRegion());
  int arg_idx = 0;
  auto kernel_args = hierOp.getKernelArguments();
  for (Value v : args)
    replaceAllUsesInRegionWith(v, kernel_args[arg_idx++], hierOp.getRegion());
  if (op != parOp)
    rewriter.eraseOp(op);

  // Final step: Ensure IsolatedFromAbove trait compliance by checking for any
  // remaining external dependencies that may have been introduced during
  // region transformations (e.g., by ScfReduceToAffineIf)
  SmallVector<Value, 4> remainingExternalDeps;
  getUsedArgsDefinedAbove(hierOp.getRegion(), remainingExternalDeps);

  // Add any newly discovered external dependencies as kernel operands
  hierOp.appendKernelOperands(remainingExternalDeps);

  // Remap the external dependencies to their corresponding kernel arguments
  // to satisfy the IsolatedFromAbove trait requirement
  for (auto externalDep : remainingExternalDeps) {
    replaceAllUsesInRegionWith(externalDep,
                               hierOp.getTiedKernelArgument(externalDep),
                               hierOp.getBody());
  }

  return hierOp;
}

class ScfParToHerdConversion : public OpRewritePattern<scf::ParallelOp> {
public:
  using OpRewritePattern<scf::ParallelOp>::OpRewritePattern;

  ScfParToHerdConversion(MLIRContext *ctx,
                         SmallPtrSet<Operation *, 8> &filteredOps,
                         llvm::SmallSet<air::HerdOp, 2> &replacementOps,
                         int firstDim)
      : OpRewritePattern(ctx), filteredOps(filteredOps),
        replacementOps(replacementOps), firstDim(firstDim){};

  LogicalResult matchAndRewrite(scf::ParallelOp parOp,
                                PatternRewriter &rewriter) const override {
    auto res = ScfParToAIRHierarchyConversionImpl<air::HerdOp>(
        parOp, filteredOps, firstDim, /*fixedNumLoops*/ 2, rewriter);
    if (failed(res)) {
      return failure();
    }
    air::HerdOp herdOp = *res;
    rewriter.eraseOp(parOp);
    replacementOps.insert(herdOp);
    return success();
  }

private:
  llvm::SmallPtrSet<Operation *, 8> &filteredOps;
  llvm::SmallSet<air::HerdOp, 2> &replacementOps;
  int firstDim;
};

LogicalResult
getMemrefBackwardSlices(Value &memref, Operation *&memrefAlloc,
                        SmallVector<Operation *> &backwardSlices) {
  if (!memrefAlloc)
    return failure();
  while (!isa<memref::AllocOp>(memrefAlloc)) {
    backwardSlices.push_back(memrefAlloc);
    memrefAlloc = memrefAlloc->getOperand(0).getDefiningOp();
    if (!memrefAlloc)
      return failure();
  }
  memref = dyn_cast_if_present<memref::AllocOp>(memrefAlloc).getMemref();
  return success();
}

// Attempt to tile an L2-L1 air.dma_memcpy_nd op using an scf.parallel op.
LogicalResult TileL1L2AIRMemcpyUsingScfParallel(air::DmaMemcpyNdOp op,
                                                bool SrcIsL1) {
  OpBuilder builder(op);
  auto loc = op->getLoc();
  auto L1Memref = SrcIsL1 ? op.getSrcMemref() : op.getDstMemref();
  auto L2Memref = SrcIsL1 ? op.getDstMemref() : op.getSrcMemref();
  auto L1MemrefShape = air::getTensorShape(L1Memref.getType());
  auto L2MemrefShape = air::getTensorShape(L2Memref.getType());

  Operation *L1MemrefAlloc = L1Memref.getDefiningOp();
  SmallVector<Operation *> L1MemrefOpLog;
  if (getMemrefBackwardSlices(L1Memref, L1MemrefAlloc, L1MemrefOpLog).failed())
    return failure();

  Operation *L2MemrefAlloc = L2Memref.getDefiningOp();
  SmallVector<Operation *> L2MemrefOpLog;
  if (getMemrefBackwardSlices(L2Memref, L2MemrefAlloc, L2MemrefOpLog).failed())
    return failure();

  memref::SubViewOp tilingHintSubview = nullptr;
  scf::ParallelOp previousTilingScfPar = nullptr;
  for (auto user : L1Memref.getUsers()) {
    if (auto subViewUser = dyn_cast_if_present<memref::SubViewOp>(user))
      tilingHintSubview = subViewUser;
    else
      continue;
    if (auto subViewParentPar =
            tilingHintSubview->getParentOfType<scf::ParallelOp>())
      previousTilingScfPar = subViewParentPar;
    else
      continue;
  }
  if (!tilingHintSubview || !previousTilingScfPar)
    return failure();
  if (L1MemrefShape.size() < previousTilingScfPar.getStep().size())
    return failure();
  if (L2MemrefShape.size() < previousTilingScfPar.getStep().size())
    return failure();
  builder.setInsertionPointAfter(op);
  auto newTilingPar = scf::ParallelOp::create(
      builder, loc, previousTilingScfPar.getLowerBound(),
      previousTilingScfPar.getUpperBound(), previousTilingScfPar.getStep());
  IRMapping remap;
  for (unsigned i = 0; i < previousTilingScfPar.getInductionVars().size(); i++)
    remap.map(previousTilingScfPar.getInductionVars()[i],
              newTilingPar.getInductionVars()[i]);
  // Generate memref subview op leading the tiling of the L1 memref
  builder.setInsertionPointToStart(newTilingPar.getBody());
  auto newL1Subview = dyn_cast_if_present<memref::SubViewOp>(
      builder.clone(*tilingHintSubview, remap));
  remap.map(L1Memref, newL1Subview.getResult());
  for (auto o : L1MemrefOpLog) {
    if (auto tr = dyn_cast_if_present<memref::TransposeOp>(o)) {
      memref::TransposeOp transposeOp =
          memref::TransposeOp::create(builder, loc, newL1Subview.getResult(),
                                      AffineMapAttr::get(tr.getPermutation()));
      remap.map(tr.getResult(), transposeOp.getResult());
    } else {
      o->emitOpError("memref operation type unsupported on L1 memref.");
      return failure();
    }
  }
  // Generate memref subview op leading the tiling of the L2 memref
  SmallVector<int64_t> tilingFactors;
  for (unsigned i = 0; i < newTilingPar.getStep().size(); i++) {
    auto factor = llvm::divideCeilSigned(
        *getConstantIntValue(newTilingPar.getUpperBound()[i]) -
            *getConstantIntValue(newTilingPar.getLowerBound()[i]),
        *getConstantIntValue(newTilingPar.getStep()[i]));
    tilingFactors.push_back(factor);
  }
  Attribute zeroIdxAttr = builder.getIndexAttr(0);
  Attribute oneIdxAttr = builder.getIndexAttr(1);
  SmallVector<OpFoldResult> L2Offsets(L2MemrefShape.size(), zeroIdxAttr);
  SmallVector<int> L2TiledShape = L2MemrefShape;
  // Tiling the L2 memref with the first two tilable dimensions. TODO:
  // generalize/replace this logic.
  int dimIndex = 0;
  for (unsigned i = 0; i < L2MemrefShape.size(); i++) {
    int stepSizeInInt = *getConstantIntValue(newTilingPar.getStep()[dimIndex]);
    if (L2MemrefShape[i] >= tilingFactors[dimIndex] * stepSizeInInt) {
      int applyFactor = llvm::divideCeilSigned(
          L2MemrefShape[i], tilingFactors[dimIndex] * stepSizeInInt);
      AffineExpr d0 = builder.getAffineDimExpr(0);
      AffineExpr mul = d0 * applyFactor;
      auto map = AffineMap::get(1, 0, mul);
      Value new_iv = affine::AffineApplyOp::create(
          builder, loc, map, newTilingPar.getInductionVars()[dimIndex]);
      L2Offsets[i] = new_iv;
      L2TiledShape[i] =
          llvm::divideCeilSigned(L2MemrefShape[i], tilingFactors[dimIndex]);
      dimIndex++;
    }
    if (dimIndex >= 2)
      break;
  }
  SmallVector<OpFoldResult> L2Strides(L2MemrefShape.size(), oneIdxAttr);
  SmallVector<OpFoldResult> L2Sizes;
  for (unsigned i = 0; i < L2MemrefShape.size(); i++)
    L2Sizes.push_back(builder.getIndexAttr(L2TiledShape[i]));
  auto subviewOutputType =
      llvm::cast<MemRefType>(memref::SubViewOp::inferResultType(
          llvm::cast<MemRefType>(L2Memref.getType()), L2Offsets, L2Sizes,
          L2Strides));
  auto newL2Subview = memref::SubViewOp::create(
      builder, loc, subviewOutputType, L2Memref, L2Offsets, L2Sizes, L2Strides);
  remap.map(L2Memref, newL2Subview.getResult());
  for (auto o : L2MemrefOpLog) {
    if (auto tr = dyn_cast_if_present<memref::TransposeOp>(o)) {
      memref::TransposeOp transposeOp =
          memref::TransposeOp::create(builder, loc, newL2Subview.getResult(),
                                      AffineMapAttr::get(tr.getPermutation()));
      remap.map(tr.getResult(), transposeOp.getResult());
    } else {
      o->emitOpError("memref operation type unsupported on L1 memref.");
      return failure();
    }
  }
  builder.clone(*op, remap);
  op->erase();
  return success();
}

FailureOr<air::SegmentOp> insertAIRSegmentOpAroundRegion(OpBuilder &rewriter,
                                                         Region *region) {
  if (!region->hasOneBlock())
    return failure();
  SmallVector<Value, 1> segmentSizes = {};
  SmallVector<Value, 4> segmentOpers;
  for (Value v : region->getArguments())
    segmentOpers.push_back(v);
  rewriter.setInsertionPointToStart(&region->front());
  auto segment = air::SegmentOp::create(rewriter, rewriter.getUnknownLoc(),
                                        segmentSizes, segmentOpers);
  auto &bb = segment.getBody().front();
  auto &body = region->front().getOperations();
  bb.getOperations().splice(bb.begin(), body, ++body.begin(), --body.end());
  for (int i = 0, e = segmentOpers.size(); i < e; i++)
    replaceAllUsesInRegionWith(segmentOpers[i], segment.getKernelArgument(i),
                               segment.getBody());
  return segment;
}

class ScfParToLaunchConversion : public OpRewritePattern<scf::ParallelOp> {
public:
  using OpRewritePattern<scf::ParallelOp>::OpRewritePattern;

  ScfParToLaunchConversion(MLIRContext *ctx,
                           llvm::SmallSet<Operation *, 8> &filteredOps,
                           llvm::SmallSet<air::LaunchOp, 2> &replacementOps,
                           bool generateSegment)
      : OpRewritePattern(ctx), filteredOps(filteredOps),
        replacementOps(replacementOps), generateSegment(generateSegment){};

  LogicalResult matchAndRewrite(scf::ParallelOp parOp,
                                PatternRewriter &rewriter) const override {

    auto res = ScfParToAIRHierarchyConversionImpl<air::LaunchOp>(
        parOp, filteredOps, /*firstDim*/ 0, /*fixedNumLoops*/ -1, rewriter);
    if (failed(res)) {
      return failure();
    }
    air::LaunchOp launchOp = *res;
    if (generateSegment) {
      auto segment =
          insertAIRSegmentOpAroundRegion(rewriter, &launchOp.getBody());
      if (failed(segment))
        return failure();
    }
    rewriter.eraseOp(parOp);
    replacementOps.insert(launchOp);
    return success();
  }

private:
  llvm::SmallSet<Operation *, 8> &filteredOps;
  llvm::SmallSet<air::LaunchOp, 2> &replacementOps;
  bool generateSegment;
};

class ScfParToSegmentConversion : public OpRewritePattern<scf::ParallelOp> {
public:
  using OpRewritePattern<scf::ParallelOp>::OpRewritePattern;

  ScfParToSegmentConversion(MLIRContext *ctx,
                            llvm::SmallSet<Operation *, 8> &filteredOps,
                            llvm::SmallSet<air::SegmentOp, 2> &replacementOps)
      : OpRewritePattern(ctx), filteredOps(filteredOps),
        replacementOps(replacementOps){};

  LogicalResult matchAndRewrite(scf::ParallelOp parOp,
                                PatternRewriter &rewriter) const override {

    auto res = ScfParToAIRHierarchyConversionImpl<air::SegmentOp>(
        parOp, filteredOps, /*firstDim*/ 0, /*fixedNumLoops*/ -1, rewriter);
    if (failed(res)) {
      return failure();
    }
    air::SegmentOp segmentOp = *res;
    rewriter.eraseOp(parOp);
    replacementOps.insert(segmentOp);
    return success();
  }

private:
  llvm::SmallSet<Operation *, 8> &filteredOps;
  llvm::SmallSet<air::SegmentOp, 2> &replacementOps;
};

struct CopyToDmaPass : public air::impl::CopyToDmaBase<CopyToDmaPass> {

  CopyToDmaPass() = default;
  CopyToDmaPass(const CopyToDmaPass &pass) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<air::airDialect>();
    registry.insert<linalg::LinalgDialect>();
    registry
        .insert<arith::ArithDialect, scf::SCFDialect, vector::VectorDialect>();
  }

  void runOnOperation() override {
    auto module = getOperation();
    auto context = module.getContext();

    LLVM_DEBUG(llvm::dbgs() << "input\n");
    LLVM_DEBUG(module.print(llvm::dbgs()));

    ConversionTarget target(*context);

    // vector: converting copies are lowered to vector ops in L1.
    target.addLegalDialect<
        LLVM::LLVMDialect, func::FuncDialect, scf::SCFDialect, air::airDialect,
        arith::ArithDialect, memref::MemRefDialect, vector::VectorDialect>();

    target.addLegalOp<affine::AffineApplyOp, affine::AffineForOp,
                      affine::AffineLoadOp, affine::AffineStoreOp,
                      affine::AffineYieldOp>();

    target.addDynamicallyLegalOp<memref::CopyOp>([](memref::CopyOp co) {
      auto src_type =
          llvm::dyn_cast_if_present<MemRefType>(co.getSource().getType());
      auto dst_type =
          llvm::dyn_cast_if_present<MemRefType>(co.getTarget().getType());
      return air::getMemorySpace(src_type) == air::getMemorySpace(dst_type);
    });

    DmaMemcpyOpID = 0;

    // Simplify all the subviews so we can rewrite them easily.
    // Mostly this is propagating constant sizes into dimensioned memref types.
    RewritePatternSet stage1Patterns(context);
    linalg::populateLinalgTilingCanonicalizationPatterns(stage1Patterns);
    memref::AllocOp::getCanonicalizationPatterns(stage1Patterns, context);
    memref::populateComposeSubViewPatterns(stage1Patterns, context);
    (void)applyPatternsGreedily(module, std::move(stage1Patterns));

    RewritePatternSet stage2Patterns(context);
    stage2Patterns.insert<LinalgCastCopyToDmaAndL1Conversion,
                          LinalgCopyToMemRefCopy, MemrefCopyToAIRDmaConversion,
                          LinalgPackToAIRDma, LinalgUnPackToAIRDma>(context);
    if (failed(applyPartialConversion(module, target,
                                      std::move(stage2Patterns)))) {
      emitError(UnknownLoc::get(context), "error\n");
      signalPassFailure();
      module->print(llvm::errs(), OpPrintingFlags().useLocalScope());
      llvm::errs() << "\n";
    }

    std::vector<Operation *> waits;
    for (auto f : module.getOps<func::FuncOp>()) {
      f.walk([&](Operation *op) {
        if (auto wo = dyn_cast_if_present<affine::AffineDmaWaitOp>(op)) {
          auto memref = wo.getTagMemRef();
          for (auto u : memref.getUsers()) {
            waits.push_back(u);
          }
        }
      });
    }
    for (auto o : waits)
      o->erase();

    LLVM_DEBUG(llvm::dbgs() << "output\n");
    LLVM_DEBUG(module.print(llvm::dbgs()));

    RewritePatternSet pattern(context);
    air::DmaMemcpyNdOp::getCanonicalizationPatterns(pattern, context);
    (void)applyPatternsGreedily(module, std::move(pattern));
  }
};

// Returns `prefix_N` for the smallest N that is not in `taken`.
static std::string getUniqueName(StringRef prefix,
                                 ArrayRef<std::string> taken) {
  unsigned counter = 0;
  return SymbolTable::generateSymbolName<32>(
             prefix,
             [&](StringRef name) { return llvm::is_contained(taken, name); },
             counter)
      .str()
      .str();
}

static void getHerdNames(ModuleOp module) {
  std::vector<std::string> herd_syms;
  for (auto f : module.getOps<func::FuncOp>()) {
    // record existing symbol names
    SmallVector<air::HerdOp> herds;
    f.walk([&](air::HerdOp op) {
      if (auto attr =
              op->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName())) {
        std::string name = attr.getValue().str();
        if (std::find(herd_syms.begin(), herd_syms.end(), name) ==
            herd_syms.end())
          herd_syms.push_back(name);
      }
      herds.push_back(op);
    });
    // generate shared symbol name across herds using shared L1 memref as
    // argument; herds sharing the same symbolic name represent different time
    // phases of the same physical herd.
    if (herds.size() > 1)
      for (unsigned i = 0; i < herds.size() - 1; i++) {
        for (unsigned j = i + 1; j < herds.size(); j++) {
          auto herdI = herds[i];
          auto herdJ = herds[j];
          for (auto operI : herdI->getOperands()) {
            for (auto operJ : herdJ->getOperands()) {
              if (!isa<MemRefType>(operI.getType()))
                continue;
              if (!isa<MemRefType>(operJ.getType()))
                continue;
              if (!air::isL1(llvm::cast<MemRefType>(operI.getType())))
                continue;
              if (!air::isL1(llvm::cast<MemRefType>(operJ.getType())))
                continue;
              if (operI != operJ)
                continue;

              std::string name;
              if (auto attr = herdI->getAttrOfType<StringAttr>(
                      SymbolTable::getSymbolAttrName()))
                name = attr.getValue().str();
              else if (auto attr = herdJ->getAttrOfType<StringAttr>(
                           SymbolTable::getSymbolAttrName()))
                name = attr.getValue().str();
              else
                name = getUniqueName("herd", herd_syms);
              herdI->setAttr(SymbolTable::getSymbolAttrName(),
                             StringAttr::get(herdI->getContext(), name));
              herdJ->setAttr(SymbolTable::getSymbolAttrName(),
                             StringAttr::get(herdJ->getContext(), name));
              herd_syms.push_back(name);
            }
          }
        }
      }
    // generate missing symbol names
    f.walk([&](air::HerdOp op) {
      if (!op->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName())) {
        std::string name = getUniqueName("herd", herd_syms);
        herd_syms.push_back(name);
        op->setAttr(SymbolTable::getSymbolAttrName(),
                    StringAttr::get(op->getContext(), name));
      }
    });
  }
}

static void getSegmentNames(ModuleOp module) {
  std::vector<std::string> seg_syms;
  // record existing symbol names, in every func before any is generated;
  // segments sharing a name are one device
  module.walk([&](air::SegmentOp op) {
    if (auto attr =
            op->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
      seg_syms.push_back(attr.getValue().str());
  });
  for (auto f : module.getOps<func::FuncOp>()) {
    // generate missing symbol names
    f.walk([&](air::SegmentOp op) {
      if (!op->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName())) {
        auto funcName =
            f->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
        if (!funcName) {
          op->emitOpError("enclosing function of air.sgement op expected to "
                          "have a symbol name.");
          return;
        }
        std::string name = getUniqueName(funcName.getValue(), seg_syms);
        seg_syms.push_back(name);
        op->setAttr(SymbolTable::getSymbolAttrName(),
                    StringAttr::get(op->getContext(), name));
      }
    });
  }
}

// Convert forall to parallel in filtered ops
LogicalResult
ConvertForallToParallelInFilteredOps(SmallPtrSet<Operation *, 8> &filteredOps,
                                     mlir::MLIRContext *context) {
  IRRewriter rewriter(context);
  SmallVector<Operation *> fErased, fAdded;
  for (auto op : filteredOps) {
    auto forall = dyn_cast_if_present<scf::ForallOp>(op);
    if (!forall)
      continue;
    scf::ParallelOp newPar;
    fErased.push_back(op);
    if (failed(forallToParallelLoop(rewriter, forall, &newPar)))
      return failure();
    fAdded.push_back(newPar);
  }
  for (auto e : fErased)
    if (!filteredOps.erase(e))
      return failure();
  filteredOps.insert(fAdded.begin(), fAdded.end());
  return success();
}

struct ParallelToHerdPass
    : public air::impl::ParallelToHerdBase<ParallelToHerdPass> {

  ParallelToHerdPass() = default;
  ParallelToHerdPass(const ParallelToHerdPass &pass) {}
  ParallelToHerdPass(const ::xilinx::air::ParallelToHerdOptions &options)
      : ParallelToHerdBase(options) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<air::airDialect>();
    registry.insert<linalg::LinalgDialect>();
  }

  void runOnOperation() override {
    auto module = getOperation();
    auto context = module.getContext();

    LLVM_DEBUG(llvm::dbgs() << "input\n");
    LLVM_DEBUG(module.print(llvm::dbgs()));

    // Ensure that air.dma_memcpy_nd ops between L1 and L2 are within at least
    // two parent scf.parallel loops.
    module.walk([&](air::DmaMemcpyNdOp op) {
      auto srcMemrefTy = llvm::cast<MemRefType>(op.getSrcMemref().getType());
      auto dstMemrefTy = llvm::cast<MemRefType>(op.getDstMemref().getType());
      Value L1Memref = nullptr;
      Value L2Memref = nullptr;
      bool SrcIsL1 = false;
      if (air::isL1(srcMemrefTy) && air::isL2(dstMemrefTy)) {
        L1Memref = op.getSrcMemref();
        L2Memref = op.getDstMemref();
        SrcIsL1 = true;
      } else if (air::isL2(srcMemrefTy) && air::isL1(dstMemrefTy)) {
        L1Memref = op.getDstMemref();
        L2Memref = op.getSrcMemref();
        SrcIsL1 = false;
      } else
        return;
      // L2-side dma data access pattern needs to be the default. Otherwise,
      // NYI.
      if (SrcIsL1 && (!op.getMixedDstOffsets().empty()))
        return;
      if ((!SrcIsL1) && (!op.getMixedSrcOffsets().empty()))
        return;
      // Check if the memcpy op has at least two parent scf.parallel loops.
      int parentParOpCount = 0;
      Operation *parentParOp = op;
      while (parentParOp->getParentOfType<scf::ParallelOp>()) {
        parentParOp = parentParOp->getParentOfType<scf::ParallelOp>();
        parentParOpCount++;
      }
      parentParOp = op;
      while (parentParOp->getParentOfType<scf::ForallOp>()) {
        parentParOp = parentParOp->getParentOfType<scf::ForallOp>();
        parentParOpCount++;
      }
      if (parentParOpCount > 1)
        return;
      if (!parentParOpCount)
        return;
      if (TileL1L2AIRMemcpyUsingScfParallel(op, SrcIsL1).failed())
        return;
    });

    llvm::SmallVector<Operation *> hierOps;
    module.walk([&](air::HierarchyInterface op) { hierOps.push_back(op); });

    SmallPtrSet<Operation *, 8> filteredOps;
    llvm::SmallSet<air::HerdOp, 2> replacementOps;
    module.walk([&](Operation *op) {
      if (!isa<scf::ForallOp, scf::ParallelOp, affine::AffineParallelOp>(op))
        return;
      // skip parallel op already inside herd
      if (op->getParentOfType<air::HerdOp>())
        return;
      // Depth = -1 means converting the innermost parallel ops
      if (clAssignDepth == -1) {
        SmallVector<Operation *> parOpsInOp;
        op->walk([&parOpsInOp](Operation *o) {
          if (isa<scf::ForallOp, scf::ParallelOp, affine::AffineParallelOp>(o))
            parOpsInOp.push_back(o);
        });
        if (parOpsInOp.size() > 1)
          return;
        filteredOps.insert(op);
        return;
      }
      // Assigning depth to other negative values means converting all
      // parallel ops
      if (clAssignDepth < 0) {
        filteredOps.insert(op);
        return;
      }
      // the number of nested parallel above this one
      int parallel_depth = 0;
      Operation *par = op;
      while ((par = par->getParentOp()))
        if (isa<scf::ForallOp, scf::ParallelOp, affine::AffineParallelOp>(par))
          parallel_depth++;
      if (parallel_depth != clAssignDepth)
        return;
      filteredOps.insert(op);
    });

    // Convert forall to parallel in filtered ops
    if (failed(ConvertForallToParallelInFilteredOps(filteredOps, context)))
      signalPassFailure();

    RewritePatternSet patterns(context);
    patterns.add<AffineParToHerdConversion>(context);
    patterns.add<ScfParToHerdConversion>(context, filteredOps, replacementOps,
                                         clFirstDim);

    ConversionTarget target(*context);

    target.addLegalDialect<LLVM::LLVMDialect, func::FuncDialect,
                           air::airDialect, arith::ArithDialect, ub::UBDialect,
                           affine::AffineDialect, memref::MemRefDialect,
                           scf::SCFDialect, linalg::LinalgDialect>();

    target.addDynamicallyLegalOp<scf::ParallelOp>(
        [&](scf::ParallelOp p) { return !filteredOps.contains(p); });
    target.addDynamicallyLegalOp<affine::AffineParallelOp>(
        [&](affine::AffineParallelOp p) { return !filteredOps.contains(p); });

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }
    getHerdNames(module);

    LLVM_DEBUG(llvm::dbgs() << "output\n");
    LLVM_DEBUG(module.print(llvm::dbgs()));
  }
};

struct ParallelToLaunchPass
    : public air::impl::ParallelToLaunchBase<ParallelToLaunchPass> {

  ParallelToLaunchPass() = default;
  ParallelToLaunchPass(const ParallelToLaunchPass &pass) {}
  ParallelToLaunchPass(const xilinx::air::ParallelToLaunchOptions &options)
      : ParallelToLaunchBase(options) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<air::airDialect>();
    registry.insert<linalg::LinalgDialect>();
  }

  void runOnOperation() override {
    auto module = getOperation();
    auto context = module.getContext();

    LLVM_DEBUG(llvm::dbgs() << "input\n");
    LLVM_DEBUG(module.print(llvm::dbgs()));

    llvm::SmallVector<air::LaunchOp> launchOps;
    module.walk([&](air::LaunchOp op) { launchOps.push_back(op); });

    llvm::SmallSet<Operation *, 8> filteredOps;
    llvm::SmallSet<air::LaunchOp, 2> replacementOps;
    module.walk([&](Operation *op) {
      if (!isa<scf::ForallOp, scf::ParallelOp>(op))
        return;
      if (op->getParentOfType<air::HerdOp>())
        return;
      if (op->getParentOfType<air::LaunchOp>())
        return;
      if (llvm::any_of(launchOps, [op](air::LaunchOp l) {
            return op->isProperAncestor(l);
          }))
        return;
      // Depth = -1 means converting the innermost parallel ops
      if (clAssignDepth == -1) {
        SmallVector<Operation *> parOpsInOp;
        op->walk([&parOpsInOp](Operation *o) {
          if (isa<scf::ParallelOp>(o))
            parOpsInOp.push_back(o);
        });
        if (parOpsInOp.size() > 1)
          return;
        filteredOps.insert(op);
        return;
      }
      // Assigning depth to other negative values means converting all
      // parallel ops
      if (clAssignDepth < 0) {
        filteredOps.insert(op);
        return;
      }
      // the number of nested parallel above this one
      int parallel_depth = 0;
      Operation *par = op;
      while ((par = par->getParentOp()))
        if (isa<scf::ForallOp, scf::ParallelOp>(par))
          parallel_depth++;
      if (parallel_depth != clAssignDepth)
        return;
      filteredOps.insert(op);
    });

    // Convert forall to parallel in filtered ops
    if (failed(ConvertForallToParallelInFilteredOps(filteredOps, context)))
      signalPassFailure();

    RewritePatternSet patterns(context);
    patterns.add<ScfParToLaunchConversion>(context, filteredOps, replacementOps,
                                           clHasSegment);

    ConversionTarget target(*context);

    target.addLegalDialect<LLVM::LLVMDialect, func::FuncDialect,
                           air::airDialect, arith::ArithDialect, ub::UBDialect,
                           affine::AffineDialect, memref::MemRefDialect,
                           scf::SCFDialect, linalg::LinalgDialect>();

    target.addDynamicallyLegalOp<scf::ParallelOp>(
        [&](scf::ParallelOp p) { return !filteredOps.contains(p); });

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      emitError(UnknownLoc::get(context), "error\n");
      signalPassFailure();
    }
    getSegmentNames(module);

    LLVM_DEBUG(llvm::dbgs() << "output\n");
    LLVM_DEBUG(module.print(llvm::dbgs()));
  }
};

// Inserts an empty launch over air.herd, where an air.launch is always
// inserted, and an air.segment is inserted only if insertSegment is set to
// true.
struct InsertEmptyLaunchOverHerdPass
    : public air::impl::InsertEmptyLaunchOverHerdBase<
          InsertEmptyLaunchOverHerdPass> {

  InsertEmptyLaunchOverHerdPass() = default;
  InsertEmptyLaunchOverHerdPass(const InsertEmptyLaunchOverHerdPass &pass) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<air::airDialect>();
    registry.insert<linalg::LinalgDialect>();
  }

  void runOnOperation() override {
    auto module = getOperation();
    module.getContext();

    module.walk([&](air::HerdOp op) {
      if (!op->getParentOfType<air::LaunchOp>())
        InsertEmptyLaunchOverHerd(op, /*insertSegment=*/clInsertSegment);
      else if (!op->getParentOfType<air::SegmentOp>())
        InsertEmptyLaunchOverHerd(op, /*insertSegment=*/clInsertSegment);
    });
    getSegmentNames(module);
  }
};

struct AIRRankToLaunchPass
    : public air::impl::AIRRankToLaunchBase<AIRRankToLaunchPass> {

  AIRRankToLaunchPass() = default;
  AIRRankToLaunchPass(const AIRRankToLaunchPass &pass) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<air::airDialect>();
    registry.insert<scf::SCFDialect>();
    registry.insert<arith::ArithDialect>();
  }

  void runOnOperation() override {
    auto module = getOperation();

    SmallVector<air::RankOp> rankOps;
    module.walk([&](air::RankOp op) { rankOps.push_back(op); });

    for (auto rankOp : rankOps) {
      OpBuilder builder(rankOp);
      auto loc = rankOp.getLoc();

      // If the rank has async dependencies, insert a blocking wait before
      // the serialized loops so that execution respects the dependency order.
      if (!rankOp.getAsyncDependencies().empty()) {
        air::WaitAllOp::create(builder, loc, Type{},
                               rankOp.getAsyncDependencies());
      }

      auto c0 = arith::ConstantIndexOp::create(builder, loc, 0);
      auto c1 = arith::ConstantIndexOp::create(builder, loc, 1);

      // Build nested scf.for loops for each rank dimension.
      auto sizeOpers = rankOp.getSizeOperands();
      SmallVector<scf::ForOp> loops =
          scf::buildLoopNest(
              builder, loc, SmallVector<Value>(rankOp.getNumDims(), c0),
              sizeOpers, SmallVector<Value>(rankOp.getNumDims(), c1))
              .loops;
      // A rank with no dimensions has no loops; its body goes before it.
      if (!loops.empty())
        builder.setInsertionPointToStart(loops.back().getBody());

      // Clone the body of rank into the innermost loop.
      IRMapping remap;
      for (unsigned d = 0; d < rankOp.getNumDims(); ++d) {
        remap.map(rankOp.getIds()[d], loops[d].getInductionVar());
        remap.map(rankOp.getSize()[d], sizeOpers[d]);
      }
      for (unsigned i = 0; i < rankOp.getNumKernelOperands(); ++i)
        remap.map(rankOp.getKernelArgument(i), rankOp.getKernelOperand(i));

      auto &ops = rankOp.getBody().front().getOperations();
      for (auto oi = ops.begin(), oe = --ops.end(); oi != oe; ++oi)
        builder.clone(*oi, remap);

      // Handle async token replacement. The scf.for loops are synchronous,
      // so all iterations complete before execution proceeds past the
      // outermost loop. The wait_all simply produces a completion token.
      if (rankOp.getAsyncToken()) {
        builder.setInsertionPointAfter(loops.front());
        auto waitAll = air::WaitAllOp::create(
            builder, loc, air::AsyncTokenType::get(builder.getContext()),
            ValueRange{});
        rankOp.getAsyncToken().replaceAllUsesWith(waitAll.getAsyncToken());
      }

      rankOp.erase();
    }
  }
};

// Identifies arith operations where all operands are either constants, or
// produced by IndexCastOp casting from IndexType. If detected, canonicalize
// IndexCast ops by changing the arith op's input/output types to IndexType.
template <typename T>
LogicalResult canonicalizeArithBinaryOpToIndexType(T arithOp,
                                                   RewriterBase &rewriter) {
  Value lhs = arithOp.getLhs();
  Value rhs = arithOp.getRhs();

  SmallVector<Value> inVals = {lhs, rhs};
  if (llvm::all_of(inVals, [](Value v) { return isa<IndexType>(v.getType()); }))
    return failure();
  if (llvm::any_of(inVals, [](Value v) {
        if (!v.getDefiningOp())
          return true;
        if (getConstantIntValue(v))
          return false;
        else if (auto castOp = dyn_cast_if_present<arith::IndexCastOp>(
                     v.getDefiningOp())) {
          if (llvm::all_of(castOp->getOperands(), [](Value oper) {
                return isa<IndexType>(oper.getType());
              }))
            return false;
          else
            return true;
        }
        return true;
      }))
    return failure();

  auto loc = arithOp.getLoc();
  if (!isa<IndexType>(lhs.getType())) {
    lhs =
        arith::IndexCastOp::create(rewriter, loc, rewriter.getIndexType(), lhs);
  }
  if (!isa<IndexType>(rhs.getType())) {
    rhs =
        arith::IndexCastOp::create(rewriter, loc, rewriter.getIndexType(), rhs);
  }
  auto newArithOp = T::create(rewriter, loc, rewriter.getIndexType(), lhs, rhs);
  rewriter.replaceOpWithNewOp<arith::IndexCastOp>(
      arithOp, arithOp.getResult().getType(), newArithOp);

  return success();
}

struct CanonicalizeArithAddIOpToIndexTypePattern
    : public OpRewritePattern<arith::AddIOp> {
  using OpRewritePattern<arith::AddIOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::AddIOp arithOp,
                                PatternRewriter &rewriter) const override {
    return canonicalizeArithBinaryOpToIndexType<arith::AddIOp>(arithOp,
                                                               rewriter);
  }
};
struct CanonicalizeArithMulIOpToIndexTypePattern
    : public OpRewritePattern<arith::MulIOp> {
  using OpRewritePattern<arith::MulIOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::MulIOp arithOp,
                                PatternRewriter &rewriter) const override {
    return canonicalizeArithBinaryOpToIndexType<arith::MulIOp>(arithOp,
                                                               rewriter);
  }
};

// Wraps the body of a given func.func operation inside an scf.parallel loop.
// The function's last 2N arguments are the N grid sizes followed by the N
// grid indices, as triton-shared appends them; any arguments before those
// (memrefs, then kernel scalars) are left alone. The loop's upper bounds come
// from the `loop-bounds` option and its induction variables replace the N
// index arguments. The loop wraps all existing operations.

struct WrapFuncWithParallelPattern : public OpRewritePattern<func::FuncOp> {
  using OpRewritePattern<func::FuncOp>::OpRewritePattern;

  WrapFuncWithParallelPattern(MLIRContext *context,
                              SmallVector<int64_t> &bounds)
      : OpRewritePattern(context), loopBounds(bounds) {}

  LogicalResult matchAndRewrite(func::FuncOp funcOp,
                                PatternRewriter &rewriter) const override {
    if (funcOp.isExternal())
      return failure(); // Ignore external functions
    // Only an entry point carries the launch grid; a function the module
    // calls does not.
    if (!SymbolTable::symbolKnownUseEmpty(funcOp, funcOp->getParentOp()))
      return failure();

    if (loopBounds.empty()) {
      funcOp.emitError("Pass option 'loop-bounds' must be specified.");
      return failure();
    }

    unsigned N = loopBounds.size(); // Number of loop dimensions

    // Get function arguments
    auto args = funcOp.getArguments();
    unsigned numArgs = args.size();

    if (numArgs < 2) {
      funcOp.emitError(
          "Expected at least 2 arguments: memrefs and loop bounds.");
      return failure();
    }

    // Determine M (memrefs count)
    unsigned M = 0;
    for (Type argType : funcOp.getFunctionType().getInputs()) {
      if (isa<UnrankedMemRefType, MemRefType>(argType))
        M++;
      else
        break;
    }
    if (M + N * 2 > numArgs) {
      funcOp.emitError("Expected func op arguments contain at least M memrefs "
                       "and N x 2 loop bounds.");
      return failure();
    }

    // The grid indices are the last N arguments. Kernel scalars, if any, sit
    // between the memrefs and the grid arguments.
    ValueRange inductionVars = args.slice(numArgs - N, N);

    // A body that reads no grid index is wrapped only on a one-point grid,
    // where a single iteration changes nothing about what runs. Once
    // wrapped, the body is that loop and the pattern stops.
    if (llvm::all_of(inductionVars, [](Value iv) { return iv.use_empty(); })) {
      bool onePoint =
          llvm::all_of(loopBounds, [](int64_t bound) { return bound == 1; });
      // Wrapped: apart from the loop's own bound constants, the body is the
      // loop and the return.
      bool wrapped = false;
      for (Operation &op : funcOp.getBody().front().without_terminator()) {
        if (isa<arith::ConstantOp>(op))
          continue;
        wrapped = isa<scf::ParallelOp>(op) && !wrapped;
        if (!wrapped)
          break;
      }
      if (!onePoint || wrapped)
        return failure();
    }

    // Store original function body operations
    SmallVector<Operation *> originalFuncBodyOps;
    for (auto &op : funcOp.getBody().front().without_terminator())
      originalFuncBodyOps.push_back(&op);

    // Create scf.parallel loop
    Location loc = funcOp.getLoc();
    rewriter.setInsertionPointToStart(&funcOp.getBody().front());
    SmallVector<Value, 4> lowerBounds(
        N, arith::ConstantIndexOp::create(rewriter, loc, 0));
    SmallVector<Value, 4> steps(
        N, arith::ConstantIndexOp::create(rewriter, loc, 1));
    SmallVector<Value, 4> upperBoundsVals;
    for (int64_t bound : loopBounds) {
      upperBoundsVals.push_back(
          arith::ConstantIndexOp::create(rewriter, loc, bound));
    }

    auto parallelOp = scf::ParallelOp::create(rewriter, loc, lowerBounds,
                                              upperBoundsVals, steps);

    // Create index_cast ops for induction variable type remapping.
    Block &loopBlock = parallelOp.getRegion().front();
    rewriter.setInsertionPointToStart(&loopBlock);
    SmallVector<Value> remappedIVs;
    for (unsigned i = 0; i < N; i++) {
      Value loopBlockArg = loopBlock.getArgument(i);
      if (inductionVars[i].getType() != loopBlockArg.getType())
        loopBlockArg = arith::IndexCastOp::create(
            rewriter, loc, inductionVars[i].getType(), loopBlockArg);
      remappedIVs.push_back(loopBlockArg);
    }

    // Move function body ops into the loop body instead of clone+erase.
    // This preserves all SSA use-def chains and avoids issues with
    // IRMapping not fully remapping scalar SSA chains between linalg ops
    // (see https://github.com/Xilinx/mlir-air/issues/1367).
    Operation *yield = loopBlock.getTerminator();
    for (auto op : originalFuncBodyOps) {
      rewriter.moveOpBefore(op, yield);
    }

    // Replace induction variable uses with parallel block arguments.
    for (unsigned i = 0; i < N; i++) {
      rewriter.replaceAllUsesWith(inductionVars[i], remappedIVs[i]);
    }

    return success();
  }

private:
  SmallVector<int64_t> &loopBounds; // External loop bounds
};

class AIRWrapFuncWithParallelPass
    : public air::impl::AIRWrapFuncWithParallelPassBase<
          AIRWrapFuncWithParallelPass> {

public:
  AIRWrapFuncWithParallelPass() = default;
  AIRWrapFuncWithParallelPass(const AIRWrapFuncWithParallelPass &pass){};
  AIRWrapFuncWithParallelPass(
      const ::xilinx::air::AIRWrapFuncWithParallelPassOptions &options)
      : AIRWrapFuncWithParallelPassBase(options) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect>();
    registry.insert<arith::ArithDialect>();
  }

  void runOnOperation() override;

private:
};

void AIRWrapFuncWithParallelPass::runOnOperation() {
  MLIRContext *context = &getContext();
  SmallVector<int64_t> loopBoundsVec;
  for (auto i : clLoopBounds)
    loopBoundsVec.push_back(i);
  FrozenRewritePatternSet wrapParPatterns = [&] {
    RewritePatternSet patterns(context);
    patterns.add<WrapFuncWithParallelPattern>(context, loopBoundsVec);
    return FrozenRewritePatternSet(std::move(patterns));
  }();
  FrozenRewritePatternSet indexPatterns = [&] {
    RewritePatternSet patterns(context);
    patterns.add<CanonicalizeArithAddIOpToIndexTypePattern,
                 CanonicalizeArithMulIOpToIndexTypePattern>(context);
    return FrozenRewritePatternSet(std::move(patterns));
  }();

  for (func::FuncOp funcOp :
       llvm::make_early_inc_range(getOperation().getOps<func::FuncOp>())) {
    (void)applyOpPatternsGreedily(
        SmallVector<Operation *>{funcOp.getOperation()}, wrapParPatterns);

    // Attach the actual-sizes and tile-sizes attributes on the created
    // scf.parallel if specified.
    for (const auto &entry :
         {std::make_pair("air.actual_sizes", &clActualSizes),
          std::make_pair("air.tile_sizes", &clTileSizes)}) {
      StringRef name = entry.first;
      if (entry.second->empty())
        continue;
      SmallVector<int64_t> sizes(entry.second->begin(), entry.second->end());
      funcOp.walk([&](scf::ParallelOp parOp) {
        parOp->setAttr(name, DenseI64ArrayAttr::get(context, sizes));
      });
    }

    (void)applyPatternsGreedily(funcOp, indexPatterns);
  }
}

} // namespace air
} // namespace xilinx

//===----------------------------------------------------------------------===//
// ParToHerdOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::ParToHerdOp::applyToOne(transform::TransformRewriter &rewriter,
                                   scf::ParallelOp target,
                                   transform::ApplyToEachResultList &results,
                                   transform::TransformState &state) {
  auto ctx = target->getContext();
  RewritePatternSet patterns(ctx);
  llvm::SmallSet<xilinx::air::HerdOp, 2> herdOps;
  llvm::SmallSet<Operation *, 8> filteredOps;
  filteredOps.insert(target);
  patterns.add<xilinx::air::ScfParToHerdConversion>(ctx, filteredOps, herdOps,
                                                    getFirstDim());
  (void)applyPatternsGreedily(
      target->getParentWithTrait<OpTrait::IsIsolatedFromAbove>(),
      std::move(patterns));
  for (auto h : herdOps) {
    xilinx::air::getHerdNames(h->getParentOfType<ModuleOp>());
    results.push_back(h);
  }
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// ParToLaunchOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::ParToLaunchOp::applyToOne(transform::TransformRewriter &rewriter,
                                     scf::ParallelOp target,
                                     transform::ApplyToEachResultList &results,
                                     transform::TransformState &state) {
  auto ctx = target->getContext();
  RewritePatternSet patterns(ctx);
  llvm::SmallSet<xilinx::air::LaunchOp, 2> launchOps;
  llvm::SmallSet<Operation *, 8> filteredOps;
  filteredOps.insert(target);
  patterns.add<xilinx::air::ScfParToLaunchConversion>(
      ctx, filteredOps, launchOps, getHasAirSegment());
  (void)applyPatternsGreedily(
      target->getParentWithTrait<OpTrait::IsIsolatedFromAbove>(),
      std::move(patterns));
  for (auto l : launchOps)
    results.push_back(l);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// ParToSegmentOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::ParToSegmentOp::applyToOne(transform::TransformRewriter &rewriter,
                                      scf::ParallelOp target,
                                      transform::ApplyToEachResultList &results,
                                      transform::TransformState &state) {
  auto ctx = target->getContext();
  RewritePatternSet patterns(ctx);
  llvm::SmallSet<xilinx::air::SegmentOp, 2> segmentOps;
  llvm::SmallSet<Operation *, 8> filteredOps;
  filteredOps.insert(target);
  patterns.add<xilinx::air::ScfParToSegmentConversion>(ctx, filteredOps,
                                                       segmentOps);
  (void)applyPatternsGreedily(
      target->getParentWithTrait<OpTrait::IsIsolatedFromAbove>(),
      std::move(patterns));
  for (auto s : segmentOps)
    results.push_back(s);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// CopyToDmaOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::CopyToDmaOp::applyToOne(transform::TransformRewriter &rewriter,
                                   memref::CopyOp op,
                                   transform::ApplyToEachResultList &results,
                                   transform::TransformState &state) {
  if (xilinx::air::isSelfCopy(op)) {
    rewriter.eraseOp(op);
    return DiagnosedSilenceableFailure::success();
  }
  // A copy within a core's L1 is the core's own code, not a DMA.
  auto inL1 = [](Value v) {
    auto ty = dyn_cast<MemRefType>(v.getType());
    if (!ty)
      return false; // unranked: left to the conversion below to reject
    auto ms = xilinx::air::getMemorySpace(ty);
    return ms && *ms == xilinx::air::MemorySpace::L1;
  };
  if (inL1(op.getSource()) && inL1(op.getTarget())) {
    rewriter.setInsertionPoint(op);
    auto copy = linalg::CopyOp::create(rewriter, op.getLoc(), op.getSource(),
                                       op.getTarget());
    rewriter.eraseOp(op);
    results.push_back(copy);
    return DiagnosedSilenceableFailure::success();
  }
  auto res = xilinx::air::matchAndRewriteCopyOp(op, rewriter);
  if (failed(res))
    return emitDefaultDefiniteFailure(op);
  results.push_back(*res);
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// ForallWithReduceToParallel
//===----------------------------------------------------------------------===//

LogicalResult forallWithReduceToParallelLoop(RewriterBase &rewriter,
                                             scf::ForallOp forallOp,
                                             scf::ParallelOp *result) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(forallOp);

  Location loc = forallOp.getLoc();

  // Convert mixed bounds and steps to SSA values.
  SmallVector<Value> lbs = forallOp.getLowerBound(rewriter);
  SmallVector<Value> ubs = forallOp.getUpperBound(rewriter);
  SmallVector<Value> steps = forallOp.getStep(rewriter);

  // Get shared_outs to use as init_vals for scf.parallel
  ValueRange sharedOuts = forallOp.getOutputs();

  // Find the linalg.reduce operation that uses the forall result
  linalg::ReduceOp linalgReduceOp = nullptr;
  for (auto user : forallOp->getUsers()) {
    auto reduceOp = dyn_cast_if_present<linalg::ReduceOp>(user);
    if (!reduceOp)
      continue;
    // Check if this reduce uses the forall result as input
    if (llvm::any_of(reduceOp.getInputs(), [&](Value input) {
          return llvm::any_of(forallOp->getResults(), [&](Value forallRes) {
            return input == forallRes;
          });
        })) {
      linalgReduceOp = reduceOp;
      break;
    }
  }

  // Check if we need to modify shared_outs shape to match reduction
  // requirements
  SmallVector<Value> modifiedInitVals;
  if (linalgReduceOp && !sharedOuts.empty()) {
    for (unsigned i = 0; i < forallOp.getRank(); i++) {
      Type expectedOutputType = linalgReduceOp.getDpsInits()[i].getType();
      if (auto tensorType =
              dyn_cast_if_present<RankedTensorType>(expectedOutputType)) {
        auto newInitMemrefTy = MemRefType::get(
            tensorType.getShape(), tensorType.getElementType(), AffineMap(),
            static_cast<unsigned>(xilinx::air::MemorySpace::L1));
        Value bufferInitVal = bufferization::ToBufferOp::create(
            rewriter, loc, newInitMemrefTy, linalgReduceOp.getDpsInits()[i]);
        modifiedInitVals.push_back(bufferInitVal);
      } else {
        modifiedInitVals.push_back(linalgReduceOp.getDpsInits()[i]);
      }
    }
  }

  // Create scf.parallel op with modified init_vals
  auto parallelOp =
      scf::ParallelOp::create(rewriter, loc, lbs, ubs, steps, modifiedInitVals);

  // Clone the forall body into the parallel body, but skip the terminator
  Block &forallBody = forallOp.getRegion().front();
  Block &parallelBody = parallelOp.getRegion().front();
  rewriter.setInsertionPointToStart(&parallelBody);

  // Create mapping from forall block args to parallel block args
  IRMapping mapping;
  // Map induction variables
  for (auto [forallIV, parallelIV] :
       llvm::zip(forallOp.getInductionVars(), parallelOp.getInductionVars())) {
    mapping.map(forallIV, parallelIV);
  }
  // Map shared_outs block arguments to parallel init_vals
  auto forallSharedOutArgs = forallOp.getRegionOutArgs();
  for (auto forallSharedOutArg : forallSharedOutArgs)
    mapping.map(forallSharedOutArg,
                forallOp.getTiedOpOperand(forallSharedOutArg)->get());

  // Clone operations from forall body to parallel body (except terminator)
  for (auto &op : forallBody.without_terminator()) {
    rewriter.clone(op, mapping);
  }

  // Process the forall terminator to create scf.reduce operations
  auto forallTerminator = cast<scf::InParallelOp>(forallBody.getTerminator());

  // Collect all the values to be reduced
  SmallVector<Value> reduceValues;
  for (const auto &[i, yieldingOp] :
       llvm::enumerate(forallTerminator.getYieldingOps())) {
    if (auto insertOp =
            dyn_cast_if_present<tensor::ParallelInsertSliceOp>(yieldingOp)) {
      Value sourceValue = mapping.lookupOrDefault(insertOp.getSource());
      Value sourceBufferValue = bufferization::ToBufferOp::create(
          rewriter, insertOp.getLoc(), modifiedInitVals[i].getType(),
          sourceValue, /*read_only=*/true);
      reduceValues.push_back(sourceBufferValue);
    }
  }

  // Create a single scf.reduce operation with all values
  if (!reduceValues.empty()) {
    auto reduceOp = scf::ReduceOp::create(rewriter, loc, reduceValues);

    // For each reduction value, populate the corresponding reduction region
    for (auto [i, reduceValue] : llvm::enumerate(reduceValues)) {
      Region &reduceRegion = reduceOp.getReductions()[i];
      Block &reduceBlock = reduceRegion.front(); // Use the existing empty block

      // The scf.reduce operation automatically creates the block arguments
      // We should not add them manually - they are already there

      rewriter.setInsertionPointToStart(&reduceBlock);

      // If we found a linalg.reduce, create appropriate tensor-level reduction
      if (linalgReduceOp) {
        // Check what kind of reduction operation this is
        Block &linalgReduceBody = linalgReduceOp.getCombiner().front();

        // Look for the reduction operation in the linalg.reduce body
        Operation *reductionOp = nullptr;
        for (auto &op : linalgReduceBody.without_terminator()) {
          if (isa<arith::AddIOp, arith::MulIOp, arith::MaxSIOp, arith::MinSIOp,
                  arith::AddFOp, arith::MulFOp>(&op)) {
            reductionOp = &op;
            break;
          }
        }

        if (reductionOp && isa<arith::AddIOp, arith::AddFOp>(reductionOp)) {
          // For addition reduction
          linalg::ElementwiseOp::create(rewriter, loc,
                                        ValueRange{reduceBlock.getArgument(0),
                                                   reduceBlock.getArgument(1)},
                                        ValueRange{reduceBlock.getArgument(0)},
                                        linalg::ElementwiseKind::add);
          scf::ReduceReturnOp::create(rewriter, loc,
                                      reduceBlock.getArgument(0));
        } else if (reductionOp &&
                   isa<arith::MulIOp, arith::MulFOp>(reductionOp)) {
          // For multiplication reduction
          linalg::ElementwiseOp::create(rewriter, loc,
                                        ValueRange{reduceBlock.getArgument(0),
                                                   reduceBlock.getArgument(1)},
                                        ValueRange{reduceBlock.getArgument(0)},
                                        linalg::ElementwiseKind::mul);
          scf::ReduceReturnOp::create(rewriter, loc,
                                      reduceBlock.getArgument(0));
        } else {
          return rewriter.notifyMatchFailure(
              linalgReduceOp,
              "unsupported reduction type. Currently supports add and mul.");
        }
      } else {
        // Default reduction: just return the first argument (no actual
        // reduction)
        scf::ReduceReturnOp::create(rewriter, loc, reduceBlock.getArgument(0));
      }
    }
  }

  // If the mapping attribute is present, propagate to the new parallelOp.
  if (forallOp.getMapping())
    parallelOp->setAttr("mapping", *forallOp.getMapping());

  // Replace users of linalg.reduce with scf.parallel result
  if (linalgReduceOp) {
    rewriter.setInsertionPointAfter(parallelOp);
    // The scf.parallel should have the same number of results as the
    // linalg.reduce
    for (auto [linalgResult, parallelResult] :
         llvm::zip(linalgReduceOp->getResults(), parallelOp->getResults())) {
      Value parallelResultTensor = bufferization::ToTensorOp::create(
          rewriter, loc, linalgResult.getType(), parallelResult,
          /*restrict=*/true, /*writable=*/true);
      linalgResult.replaceAllUsesWith(parallelResultTensor);
    }
    // Erase the linalg.reduce operation
    rewriter.eraseOp(linalgReduceOp);
  }

  // Erase the scf.forall op.
  rewriter.eraseOp(forallOp);

  if (result)
    *result = parallelOp;

  return success();
}

DiagnosedSilenceableFailure transform::ForallWithReduceToParallelOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {
  auto payload = state.getPayloadOps(getTarget());
  if (!llvm::hasSingleElement(payload))
    return emitSilenceableError() << "expected a single payload op";

  auto target = dyn_cast_if_present<scf::ForallOp>(*payload.begin());
  if (!target) {
    DiagnosedSilenceableFailure diag =
        emitSilenceableError() << "expected the payload to be scf.forall";
    diag.attachNote((*payload.begin())->getLoc()) << "payload op";
    return diag;
  }

  if (getNumResults() != 1) {
    DiagnosedSilenceableFailure diag = emitSilenceableError()
                                       << "op expects one result, given "
                                       << getNumResults();
    diag.attachNote(target.getLoc()) << "payload op";
    return diag;
  }

  scf::ParallelOp opResult;
  if (failed(forallWithReduceToParallelLoop(rewriter, target, &opResult))) {
    DiagnosedSilenceableFailure diag =
        emitSilenceableError() << "failed to convert forall into parallel";
    return diag;
  }

  results.set(cast<OpResult>(getTransformed()[0]), {opResult});
  return DiagnosedSilenceableFailure::success();
}

//===----------------------------------------------------------------------===//
// LinalgToLibraryCallOp
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure transform::LinalgToLibraryCallOp::applyToOne(
    transform::TransformRewriter &rewriter, Operation *target,
    transform::ApplyToEachResultList &results,
    transform::TransformState &state) {
  using namespace mlir;
  using namespace mlir::linalg;

  auto linalgOp = dyn_cast_if_present<LinalgOp>(target);
  if (!linalgOp)
    return emitSilenceableError() << "expected linalg op as target";

  // Get function name: from transform op attribute or linalg op attribute.
  std::string fnName;
  if (auto attr = getOperation()->getAttrOfType<StringAttr>("function_name")) {
    fnName = attr.getValue().str();
  } else {
    fnName = linalgOp.getLibraryCallName();
  }
  if (fnName.empty())
    return emitSilenceableError() << "no function name provided and linalg op "
                                     "has no library_call attribute";

  // Collect operands, handling reshape/expand/collapse.
  auto getLibFnOperands = [](LinalgOp op) {
    SmallVector<Value> operands;
    for (auto operand : op->getOperands()) {
      auto operation = operand.getDefiningOp();
      if (operation &&
          (isa_and_present<memref::ReshapeOp, memref::ExpandShapeOp,
                           memref::CollapseShapeOp>(operation))) {
        operands.push_back(operation->getOperand(0));
        continue;
      }
      operands.push_back(operand);
    }
    return operands;
  };
  auto libFnOperands = getLibFnOperands(linalgOp);

  // Create function if needed.
  auto module = linalgOp->getParentOfType<ModuleOp>();
  FlatSymbolRefAttr fnNameAttr =
      SymbolRefAttr::get(rewriter.getContext(), fnName);
  auto sym = module.lookupSymbol(fnNameAttr.getAttr());
  if (!sym) {
    auto libFnType = rewriter.getFunctionType(
        ValueRange(ArrayRef<Value>(libFnOperands)).getTypes(), {});
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(module.getBody(),
                               std::prev(module.getBody()->end()));
    func::FuncOp funcOp = func::FuncOp::create(
        rewriter, linalgOp->getLoc(), fnNameAttr.getValue(), libFnType);
    funcOp->setAttr(LLVM::LLVMDialect::getEmitCWrapperAttrName(),
                    UnitAttr::get(linalgOp->getContext()));
    if (auto linkWithAttr =
            getOperation()->getAttrOfType<StringAttr>("link_with")) {
      funcOp->setAttr("link_with", linkWithAttr);
    } else if (auto herd = linalgOp->getParentOfType<xilinx::air::HerdOp>()) {
      if (auto herdLinkWith = herd->getAttrOfType<StringAttr>("link_with"))
        funcOp->setAttr("link_with", herdLinkWith);
    }
    funcOp.setPrivate();
  }

  // Replace linalg op with call.
  auto callOp = rewriter.replaceOpWithNewOp<func::CallOp>(
      linalgOp, fnNameAttr.getValue(), TypeRange(),
      ValueRange(ArrayRef<Value>(libFnOperands)));

  // If inside herd, propagate link_with.
  if (auto herd = linalgOp->getParentOfType<xilinx::air::HerdOp>()) {
    if (auto linkWithAttr =
            getOperation()->getAttrOfType<StringAttr>("link_with")) {
      rewriter.modifyOpInPlace(
          herd, [&]() { herd->setAttr("link_with", linkWithAttr); });
    }
  }

  results.push_back(callOp);
  return DiagnosedSilenceableFailure::success();
}

namespace xilinx {
namespace air {

std::unique_ptr<mlir::Pass> createParallelToHerdPass() {
  return std::make_unique<ParallelToHerdPass>();
}
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createParallelToHerdPass(const ParallelToHerdOptions &options) {
  return std::make_unique<ParallelToHerdPass>(options);
}

std::unique_ptr<mlir::Pass> createParallelToLaunchPass() {
  return std::make_unique<ParallelToLaunchPass>();
}
std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createParallelToLaunchPass(const ParallelToLaunchOptions &options) {
  return std::make_unique<ParallelToLaunchPass>(options);
}

std::unique_ptr<mlir::Pass> createCopyToDmaPass() {
  return std::make_unique<CopyToDmaPass>();
}

std::unique_ptr<mlir::Pass> createInsertEmptyLaunchOverHerdPass() {
  return std::make_unique<InsertEmptyLaunchOverHerdPass>();
}

std::unique_ptr<mlir::Pass> createAIRRankToLaunchPass() {
  return std::make_unique<AIRRankToLaunchPass>();
}

std::unique_ptr<Pass> createAIRWrapFuncWithParallelPass() {
  return std::make_unique<AIRWrapFuncWithParallelPass>();
}
std::unique_ptr<Pass>
createAIRWrapFuncWithParallelPass(AIRWrapFuncWithParallelPassOptions options) {
  return std::make_unique<AIRWrapFuncWithParallelPass>(options);
}

} // namespace air
} // namespace xilinx
