//===- AIRMiscPasses.cpp ----------------------------------------*- C++ -*-===//
//
// Copyright (C) 2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// ===- AIRMiscPasses.cpp -------------------------------------------------===//
//
// Miscellaneous useful and/or experimental passes
//
// ===---------------------------------------------------------------------===//

#include "air/Transform/AIRMiscPasses.h"
#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Dialect/AIR/AIRTransformOps.h"
#include "air/Dialect/AIRRt/AIRRtDialect.h"
#include "air/Dialect/AIRRt/AIRRtOps.h"
#include "air/Transform/AIRTilingUtils.h"
#include "air/Util/Dependency.h"
#include "air/Util/PacketRoutingDomain.h"
#include "air/Util/Util.h"

#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/Debug.h"

#include <set>

#include <list>
#include <numeric>

#define DEBUG_TYPE "air-misc-passes"

using namespace mlir;

namespace xilinx {

// AIRSpecializeDmaBroadcast
namespace {

/**
 * Pattern to specialize air.channel ops with broadcast_shape into multiple
 * specialized channels, and rewrite all channel.put/channel.get users
 * accordingly. (Stub for implementation)
 */
class SpecializeChannelBroadcastPattern
    : public OpRewritePattern<air::ChannelOp> {
public:
  // `invalid` is set when a channel's users cannot be specialized.
  SpecializeChannelBroadcastPattern(MLIRContext *ctx, bool &invalid)
      : OpRewritePattern(ctx), invalid(invalid) {}

  // Helper: Check if all elements of an ArrayAttr are IntegerAttr and fill
  // vector
  static bool getIntArrayAttr(ArrayAttr arr, SmallVectorImpl<int64_t> &out) {
    for (Attribute a : arr) {
      if (auto intAttr = dyn_cast_if_present<IntegerAttr>(a))
        out.push_back(intAttr.getInt());
      else
        return false;
    }
    return true;
  }

  // Helper: Check if all elements of an ArrayAttr are IntegerAttr and fill
  // vector<Attribute>
  static bool getAttrArrayAttr(ArrayAttr arr, SmallVectorImpl<Attribute> &out) {
    for (Attribute a : arr) {
      if (auto intAttr = dyn_cast_if_present<IntegerAttr>(a))
        out.push_back(intAttr);
      else
        return false;
    }
    return true;
  }

  // Helper: Find first dimension with size > 1, with type check
  static std::optional<std::pair<size_t, int64_t>>
  findSpecializeDim(ArrayAttr sizeAttr,
                    const SmallVector<int64_t, 4> &bcastShape) {
    for (size_t d = 0; d < sizeAttr.size(); ++d) {
      if (auto chanSizeAttr = dyn_cast_if_present<IntegerAttr>(sizeAttr[d])) {
        int64_t chanSize = chanSizeAttr.getInt();
        if (chanSize > 1) {
          return std::make_pair(d, bcastShape[d]);
        }
      }
    }
    return std::nullopt;
  }

  // Helper: Rewrite all channel.put users
  static void
  rewriteChannelPutUsers(air::ChannelOp channelOp, ModuleOp moduleOp,
                         int64_t specializeDim,
                         MutableArrayRef<air::ChannelOp> specializedChannels,
                         PatternRewriter &rewriter, Location loc) {
    for (auto put : air::getChannelPutOpThroughSymbol(channelOp, moduleOp)) {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPoint(put);
      if (put.getIndices().size() <= (size_t)specializeDim)
        continue;
      auto idxVal = put.getIndices()[specializeDim];
      auto idxOpt = getConstantIntValue(idxVal);
      if (idxOpt && *idxOpt >= 0 &&
          *idxOpt < (int64_t)specializedChannels.size()) {
        // Static index: directly rewrite to specialized channel
        int64_t idx = *idxOpt;
        put.setChanName(specializedChannels[idx].getSymName());
        if ((int64_t)put.getIndices().size() > specializeDim)
          put->setOperand(put.getAsyncDependencies().size() + specializeDim,
                          getValueOrCreateConstantIndexOp(
                              rewriter, loc, rewriter.getIndexAttr(0)));
      } else if (!idxOpt) {
        // Dynamic index: generate scf.if dispatch to specialized channels.
        // matchAndRewrite has checked that the put is async.
        auto numSegments = (int64_t)specializedChannels.size();
        auto zeroIdx = arith::ConstantIndexOp::create(rewriter, loc, 0);
        Value result;
        for (int64_t i = numSegments - 1; i >= 0; --i) {
          SmallVector<Value> newIndices(put.getIndices().begin(),
                                        put.getIndices().end());
          newIndices[specializeDim] = zeroIdx;
          if (i == numSegments - 1) {
            // Default case (last segment)
            auto newPut = air::ChannelPutOp::create(
                rewriter, loc, put.getResultTypes(), put.getAsyncDependencies(),
                specializedChannels[i].getSymName(), newIndices,
                put.getMemref(), air::getOffsetsAsValues(put),
                air::getSizesAsValues(put), air::getStridesAsValues(put),
                /*pad_before=*/nullptr, /*pad_after=*/nullptr);
            newPut->setAttrs(put->getDiscardableAttrDictionary());
            result = newPut.getAsyncToken();
          } else {
            auto cmpVal = arith::ConstantIndexOp::create(rewriter, loc, i);
            auto cond = arith::CmpIOp::create(
                rewriter, loc, arith::CmpIPredicate::eq, idxVal, cmpVal);
            auto ifOp = scf::IfOp::create(rewriter, loc, put.getResultTypes(),
                                          cond, /*withElse=*/true);
            rewriter.setInsertionPointToStart(ifOp.thenBlock());
            auto newPut = air::ChannelPutOp::create(
                rewriter, loc, put.getResultTypes(), put.getAsyncDependencies(),
                specializedChannels[i].getSymName(), newIndices,
                put.getMemref(), air::getOffsetsAsValues(put),
                air::getSizesAsValues(put), air::getStridesAsValues(put),
                /*pad_before=*/nullptr, /*pad_after=*/nullptr);
            newPut->setAttrs(put->getDiscardableAttrDictionary());
            scf::YieldOp::create(rewriter, loc, newPut->getResults());
            rewriter.setInsertionPointToStart(ifOp.elseBlock());
            if (!result.getDefiningOp())
              llvm::reportFatalInternalError(
                  "broadcast put dispatch: the else value has no defining op");
            result.getDefiningOp()->moveBefore(ifOp.elseBlock(),
                                               ifOp.elseBlock()->begin());
            scf::YieldOp::create(rewriter, loc, ValueRange{result});
            rewriter.setInsertionPoint(put);
            result = ifOp.getResult(0);
          }
        }
        rewriter.replaceOp(put, result);
      }
    }
  }

  // Helper: Build broadcast affine set constraints (extracted from lambda)
  // extents[d] is the herd's size along dimension d.
  static void makeBroadcastAffineSetConstraints(
      ArrayRef<int64_t> dimSizes, int64_t specializeDim, int64_t specializeIdx,
      MLIRContext *ctx, SmallVectorImpl<AffineExpr> &exprs,
      SmallVectorImpl<bool> &eqFlags) {
    for (size_t d = 0; d < dimSizes.size(); ++d) {
      if ((int64_t)d == specializeDim) {
        exprs.push_back(getAffineSymbolExpr(d, ctx) -
                        getAffineConstantExpr(specializeIdx, ctx));
        eqFlags.push_back(true);
        continue;
      }
      // Add unconstrained range for other symbols (TODO: remove this
      // requirement)
      exprs.push_back(getAffineSymbolExpr(d, ctx));
      eqFlags.push_back(false);
      exprs.push_back(dimSizes[d] - 1 - getAffineSymbolExpr(d, ctx));
      eqFlags.push_back(false);
    }
  }

  // Helper: Rewrite all channel.get users
  static LogicalResult rewriteChannelGetUsers(
      air::ChannelOp channelOp, ModuleOp moduleOp, int64_t specializeDim,
      int64_t numSegments, MutableArrayRef<air::ChannelOp> specializedChannels,
      PatternRewriter &rewriter, Location loc, MLIRContext *ctx) {
    for (auto get : air::getChannelGetOpThroughSymbol(channelOp, moduleOp)) {
      auto herd = get->getParentOfType<air::HerdOp>();
      if (!herd) {
        return get->emitOpError(
            "air.channel.get with broadcast_shape must be inside air.herd");
      }
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPoint(get);

      // Check if the get has enough indices for the specialized dimension.
      if (get.getIndices().size() <= (size_t)specializeDim)
        return get->emitOpError(
            "air.channel.get has fewer indices than the specialized "
            "dimension requires");
      auto idxVal = get.getIndices()[specializeDim];
      auto idxOpt = getConstantIntValue(idxVal);

      // Case 1: Static index — directly rewrite to the specialized channel.
      if (idxOpt && *idxOpt >= 0 && *idxOpt < numSegments) {
        int64_t idx = *idxOpt;
        get.setChanName(specializedChannels[idx].getSymName());
        get->setOperand(get.getAsyncDependencies().size() + specializeDim,
                        getValueOrCreateConstantIndexOp(
                            rewriter, loc, rewriter.getIndexAttr(0)));
        continue;
      }

      // Collect herd IDs and the extent of each.
      SmallVector<Value, 4> herdIds;
      for (BlockArgument arg : herd.getIds())
        herdIds.push_back(Value(arg));
      SmallVector<int64_t, 4> herdSizes;
      for (size_t d = 0; d < herdIds.size(); ++d)
        herdSizes.push_back(d ? herd.getNumRows() : herd.getNumCols());

      // Find which herd dimension (if any) this channel index corresponds to.
      int64_t herdDimIdx = -1;
      for (size_t d = 0; d < herdIds.size(); ++d) {
        if (idxVal == herdIds[d]) {
          herdDimIdx = d;
          break;
        }
      }

      bool isAsync = !get.getResultTypes().empty();

      if (herdDimIdx >= 0) {
        // Case 2: Herd ID dimension — use affine.if dispatch.
        // Build specialized indices with the specialized dim set to 0.
        SmallVector<Value, 4> specializedIndices(get.getIndices().begin(),
                                                 get.getIndices().end());
        specializedIndices[specializeDim] = getValueOrCreateConstantIndexOp(
            rewriter, loc, rewriter.getIndexAttr(0));
        auto createChannelGet = [&](int idx) {
          auto newGet = air::ChannelGetOp::create(
              rewriter, loc, get.getResultTypes(), get.getAsyncDependencies(),
              rewriter.getStringAttr(specializedChannels[idx].getSymName()),
              specializedIndices, get.getMemref(), air::getOffsetsAsValues(get),
              air::getSizesAsValues(get), air::getStridesAsValues(get),
              /*pad_before=*/nullptr, /*pad_after=*/nullptr);
          air::copyPaddingAttributes(get, newGet);
          if (isAsync)
            affine::AffineYieldOp::create(rewriter, loc,
                                          newGet.getAsyncToken());
          return newGet;
        };

        for (int64_t i = 0; i < numSegments; ++i) {
          SmallVector<AffineExpr, 4> exprs;
          SmallVector<bool, 4> eqFlags;
          makeBroadcastAffineSetConstraints(herdSizes, herdDimIdx, i, ctx,
                                            exprs, eqFlags);
          auto intSet = IntegerSet::get(0, herdIds.size(), exprs, eqFlags);
          SmallVector<Value, 4> setArgs = herdIds;
          if (i == 0) {
            auto aif = affine::AffineIfOp::create(
                rewriter, loc, get.getResultTypes(), intSet, setArgs, true);
            rewriter.setInsertionPointToStart(aif.getThenBlock());
            createChannelGet(i);
            if (isAsync)
              rewriter.replaceAllUsesWith(get.getAsyncToken(),
                                          aif.getResult(0));
            rewriter.setInsertionPointToStart(aif.getElseBlock());
          } else if (i < numSegments - 1) {
            auto aif = affine::AffineIfOp::create(
                rewriter, loc, get.getResultTypes(), intSet, setArgs, true);
            rewriter.setInsertionPointToStart(aif.getThenBlock());
            createChannelGet(i);
            if (isAsync) {
              rewriter.setInsertionPointAfter(aif);
              SmallVector<Value, 1> parentBlockYieldToken{aif.getResult(0)};
              affine::AffineYieldOp::create(rewriter, loc,
                                            parentBlockYieldToken);
            }
            rewriter.setInsertionPointToStart(aif.getElseBlock());
          } else {
            createChannelGet(i);
          }
        }
        rewriter.eraseOp(get);
      } else {
        // Case 3: Non-herd dimension (e.g. segment unroll index) — use scf.if
        // dispatch, mirroring the put-side logic.
        auto zeroIdx = arith::ConstantIndexOp::create(rewriter, loc, 0);
        Value result;
        for (int64_t i = numSegments - 1; i >= 0; --i) {
          SmallVector<Value> newIndices(get.getIndices().begin(),
                                        get.getIndices().end());
          newIndices[specializeDim] = zeroIdx;
          if (i == numSegments - 1) {
            // Default case (last segment).
            auto newGet = air::ChannelGetOp::create(
                rewriter, loc, get.getResultTypes(), get.getAsyncDependencies(),
                rewriter.getStringAttr(specializedChannels[i].getSymName()),
                newIndices, get.getMemref(), air::getOffsetsAsValues(get),
                air::getSizesAsValues(get), air::getStridesAsValues(get),
                /*pad_before=*/nullptr, /*pad_after=*/nullptr);
            air::copyPaddingAttributes(get, newGet);
            newGet->setAttrs(get->getDiscardableAttrDictionary());
            if (isAsync) {
              result = newGet.getAsyncToken();
            } else {
              // Synchronous: no result to thread through.
              result = nullptr;
            }
          } else {
            auto cmpVal = arith::ConstantIndexOp::create(rewriter, loc, i);
            auto cond = arith::CmpIOp::create(
                rewriter, loc, arith::CmpIPredicate::eq, idxVal, cmpVal);
            auto ifOp = scf::IfOp::create(rewriter, loc, get.getResultTypes(),
                                          cond, /*withElse=*/true);
            rewriter.setInsertionPointToStart(ifOp.thenBlock());
            auto newGet = air::ChannelGetOp::create(
                rewriter, loc, get.getResultTypes(), get.getAsyncDependencies(),
                rewriter.getStringAttr(specializedChannels[i].getSymName()),
                newIndices, get.getMemref(), air::getOffsetsAsValues(get),
                air::getSizesAsValues(get), air::getStridesAsValues(get),
                /*pad_before=*/nullptr, /*pad_after=*/nullptr);
            air::copyPaddingAttributes(get, newGet);
            newGet->setAttrs(get->getDiscardableAttrDictionary());
            if (isAsync)
              scf::YieldOp::create(rewriter, loc, newGet->getResults());
            else
              scf::YieldOp::create(rewriter, loc);
            rewriter.setInsertionPointToStart(ifOp.elseBlock());
            if (isAsync) {
              result.getDefiningOp()->moveBefore(ifOp.elseBlock(),
                                                 ifOp.elseBlock()->begin());
              scf::YieldOp::create(rewriter, loc, ValueRange{result});
            } else {
              // Move the previous default get into the else block.
              if (auto *defOp = result.getDefiningOp())
                defOp->moveBefore(ifOp.elseBlock(), ifOp.elseBlock()->begin());
              scf::YieldOp::create(rewriter, loc);
            }
            rewriter.setInsertionPoint(get);
            if (isAsync)
              result = ifOp.getResult(0);
          }
        }
        if (isAsync)
          rewriter.replaceOp(get, result);
        else
          rewriter.eraseOp(get);
      }
    }
    return success();
  }

  // Rewrites the core stream ends (air.channel.stream_get/put) of an
  // npu_core_stream channel with the same dispatch as its gets. An end hands
  // its port to a kernel, so each branch yields the new end's stream handle in
  // place of the old one.
  static LogicalResult rewriteCoreStreamEnds(
      air::ChannelOp channelOp, ModuleOp moduleOp, int64_t specializeDim,
      int64_t numSegments, MutableArrayRef<air::ChannelOp> specializedChannels,
      PatternRewriter &rewriter, Location loc, MLIRContext *ctx) {
    std::vector<Operation *> ends;
    for (bool puts : {true, false})
      for (Operation *op : air::getChannelEnds(channelOp, puts, moduleOp))
        if (air::isCoreStreamEnd(op))
          ends.push_back(op);
    for (Operation *op : ends) {
      auto end = cast<air::ChannelEndInterface>(op);
      auto herd = op->getParentOfType<air::HerdOp>();
      if (!herd)
        return op->emitOpError("a core stream end must be inside air.herd");
      if (end.getIndices().size() <= (size_t)specializeDim)
        return op->emitOpError("has fewer indices than the specialized "
                               "dimension requires");
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPoint(op);
      Value idxVal = end.getIndices()[specializeDim];
      SmallVector<Value, 4> indices(end.getIndices().begin(),
                                    end.getIndices().end());
      indices[specializeDim] = getValueOrCreateConstantIndexOp(
          rewriter, loc, rewriter.getIndexAttr(0));
      Type streamTy = op->getResult(0).getType();
      auto makeEnd = [&](int64_t i) -> Value {
        OperationState st(op->getLoc(), op->getName());
        st.addOperands(indices);
        st.addAttribute(
            "chan_name",
            FlatSymbolRefAttr::get(ctx, specializedChannels[i].getSymName()));
        st.addAttributes(op->getDiscardableAttrDictionary().getValue());
        st.addTypes(streamTy);
        return rewriter.create(st)->getResult(0);
      };

      // Static index: the specialized channel directly.
      if (auto idxOpt = getConstantIntValue(idxVal)) {
        if (*idxOpt < 0 || *idxOpt >= numSegments)
          return op->emitOpError("channel index out of range");
        rewriter.replaceOp(op, makeEnd(*idxOpt));
        continue;
      }

      SmallVector<Value, 4> herdIds;
      for (BlockArgument arg : herd.getIds())
        herdIds.push_back(Value(arg));
      int64_t herdDimIdx = -1;
      for (size_t d = 0; d < herdIds.size(); ++d)
        if (idxVal == herdIds[d])
          herdDimIdx = d;
      SmallVector<int64_t, 2> extents;
      for (Value sz : herd.getSizeOperands())
        extents.push_back(*getConstantIntValue(sz));

      // Segment i, else the dispatch over the segments after it.
      std::function<Value(int64_t)> dispatch = [&](int64_t i) -> Value {
        if (i == numSegments - 1)
          return makeEnd(i);
        if (herdDimIdx >= 0) {
          SmallVector<AffineExpr, 4> exprs;
          SmallVector<bool, 4> eqFlags;
          makeBroadcastAffineSetConstraints(extents, herdDimIdx, i, ctx, exprs,
                                            eqFlags);
          auto intSet = IntegerSet::get(0, herdIds.size(), exprs, eqFlags);
          auto aif = affine::AffineIfOp::create(rewriter, loc, streamTy, intSet,
                                                herdIds, true);
          rewriter.setInsertionPointToStart(aif.getThenBlock());
          affine::AffineYieldOp::create(rewriter, loc, makeEnd(i));
          rewriter.setInsertionPointToStart(aif.getElseBlock());
          affine::AffineYieldOp::create(rewriter, loc, dispatch(i + 1));
          rewriter.setInsertionPointAfter(aif);
          return aif.getResult(0);
        }
        auto cond = arith::CmpIOp::create(
            rewriter, loc, arith::CmpIPredicate::eq, idxVal,
            arith::ConstantIndexOp::create(rewriter, loc, i));
        auto ifOp =
            scf::IfOp::create(rewriter, loc, streamTy, cond, /*withElse=*/true);
        rewriter.setInsertionPointToStart(ifOp.thenBlock());
        scf::YieldOp::create(rewriter, loc, makeEnd(i));
        rewriter.setInsertionPointToStart(ifOp.elseBlock());
        scf::YieldOp::create(rewriter, loc, dispatch(i + 1));
        rewriter.setInsertionPointAfter(ifOp);
        return ifOp.getResult(0);
      };
      rewriter.replaceOp(op, dispatch(0));
    }
    return success();
  }

  LogicalResult matchAndRewrite(air::ChannelOp channelOp,
                                PatternRewriter &rewriter) const override {
    auto loc = rewriter.getUnknownLoc();
    auto ctx = rewriter.getContext();

    // Only match channels with a nontrivial broadcast_shape
    auto bcastShapeAttr =
        channelOp->getAttrOfType<ArrayAttr>("broadcast_shape");
    if (!bcastShapeAttr)
      return failure();
    SmallVector<int64_t, 4> bcastShape;
    if (!getIntArrayAttr(bcastShapeAttr, bcastShape))
      return failure();

    // Only specialize if shape is not empty and not all ones
    if (bcastShape.empty() ||
        llvm::all_of(bcastShape, [](int64_t d) { return d == 1; }))
      return failure();

    // Require broadcast_shape rank to match channel indices rank (empty indices
    // means rank 1)
    ArrayAttr sizeAttr = channelOp.getSize();
    unsigned channelRank = sizeAttr.empty() ? 1 : sizeAttr.size();
    if (bcastShape.size() != channelRank)
      return failure();

    // Find the first dimension with size >1 (with type check)
    auto specializeDimOpt = findSpecializeDim(sizeAttr, bcastShape);
    if (!specializeDimOpt)
      return failure();
    int64_t specializeDim = specializeDimOpt->first;
    int64_t numSegments = specializeDimOpt->second;
    if (specializeDim < 0 || numSegments <= 1)
      return failure();

    // A put with a run-time index along the specialized dimension is
    // dispatched through an scf.if chain that forwards its token.
    for (auto put : air::getChannelPutOpThroughSymbol(
             channelOp, channelOp->getParentOfType<ModuleOp>())) {
      if (put.getIndices().size() > (size_t)specializeDim &&
          !getConstantIntValue(put.getIndices()[specializeDim]) &&
          put.getResultTypes().empty()) {
        put.emitOpError("puts to broadcast channel @")
            << channelOp.getSymName()
            << " with a run-time index, so it must be async";
        invalid = true;
        return failure();
      }
    }

    // Create specialized channels
    SmallVector<air::ChannelOp, 4> specializedChannels;
    auto moduleOp = channelOp->getParentOfType<ModuleOp>();
    auto baseName = channelOp.getSymName().str();

    // Copy the original channel's size attribute and set the specialized dim to
    // 1
    SmallVector<Attribute> newSize(sizeAttr.begin(), sizeAttr.end());
    if ((int64_t)newSize.size() > specializeDim)
      newSize[specializeDim] = rewriter.getI64IntegerAttr(1);

    // Prepare new broadcast_shape: original broadcast_shape with specialized
    // dim set to 1
    SmallVector<Attribute> newBcastShapeAttrs;
    if (!getAttrArrayAttr(bcastShapeAttr, newBcastShapeAttrs))
      return failure();
    if ((int64_t)newBcastShapeAttrs.size() > specializeDim)
      newBcastShapeAttrs[specializeDim] = rewriter.getI64IntegerAttr(1);

    for (int64_t i = 0; i < numSegments; ++i) {
      std::string newName = baseName + "_" + std::to_string(i);
      auto newChan = air::ChannelOp::create(
          rewriter, loc, rewriter.getStringAttr(newName),
          rewriter.getArrayAttr(newSize), channelOp.getChannelType());
      newChan->setAttr("broadcast_shape", ArrayAttr::get(rewriter.getContext(),
                                                         newBcastShapeAttrs));
      // An npu_core_stream channel keeps its core stream port.
      if (auto port = channelOp->getAttr("core_port"))
        newChan->setAttr("core_port", port);
      specializedChannels.push_back(newChan);
    }

    // Rewrite all channel.put users to use the specialized channels
    rewriteChannelPutUsers(channelOp, moduleOp, specializeDim,
                           specializedChannels, rewriter, loc);

    // Rewrite all channel.get users to use the specialized channels
    if (failed(rewriteChannelGetUsers(channelOp, moduleOp, specializeDim,
                                      numSegments, specializedChannels,
                                      rewriter, loc, ctx)))
      return failure();

    if (failed(rewriteCoreStreamEnds(channelOp, moduleOp, specializeDim,
                                     numSegments, specializedChannels, rewriter,
                                     loc, ctx)))
      return failure();

    // Remove the original channel op
    rewriter.eraseOp(channelOp);
    return success();
  }

private:
  bool &invalid;
};

/**
 * Pattern to simplify DMA indices for air::DmaMemcpyNdOp with a broadcast_set
 * attribute.
 * - Propagates constant affine expressions through dependency chains.
 * - Replaces operands with constants when possible.
 * - Removes async dependencies as needed.
 */
class SimplifyDmaIndicesWithAffineSetPattern
    : public OpRewritePattern<air::DmaMemcpyNdOp> {
public:
  using OpRewritePattern<air::DmaMemcpyNdOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(air::DmaMemcpyNdOp memcpyOp,
                                PatternRewriter &rewriter) const override {
    auto *ctx = memcpyOp->getContext();
    if (!memcpyOp->hasAttr("broadcast_set"))
      return failure();
    auto broadcastSet =
        memcpyOp->getAttrOfType<mlir::IntegerSetAttr>("broadcast_set");
    if (!broadcastSet)
      return failure();

    // Gather dependency history and broadcast pattern constraints
    std::vector<Operation *> depOpHistory;
    auto depTuples = traceDependentHerdId(memcpyOp);
    const auto is = broadcastSet.getValue();
    const auto &constraints = is.getConstraints();
    const auto &eqFlags = is.getEqFlags();

    // Map from herd dimension to constant affine expr and corresponding DMA
    // operand
    SmallVector<AffineExpr, 2> herdDimConstExpr = {nullptr, nullptr};
    SmallVector<Value, 2> herdDimToDmaOperand = {nullptr, nullptr};

    // The destination offsets that pick the receiving core's own slice of a
    // buffer partitioned by tile index stay as they are. The buffer is
    // narrowed to that slice in each core only while they are herd ids; with
    // constants in their place every core keeps the whole buffer.
    llvm::SmallDenseSet<Value, 4> ownSlice;
    {
      auto memcpy = cast<air::MemcpyInterface>(memcpyOp.getOperation());
      auto offsets = memcpy.getMixedDstOffsets();
      for (unsigned d = 0, e = air::dmaDstOwnSliceDims(memcpyOp); d < e; ++d)
        if (auto v = dyn_cast_if_present<Value>(offsets[d]))
          if (!llvm::is_contained(memcpyOp.getDynamicSrcOffsets(), v) &&
              !llvm::is_contained(memcpyOp.getDynamicSrcSizes(), v) &&
              !llvm::is_contained(memcpyOp.getDynamicSrcStrides(), v))
            ownSlice.insert(v);
    }

    // Analyze dependency tuples to extract constant expressions for herd dims
    for (const auto &depTuple : depTuples) {
      if (ownSlice.contains(std::get<0>(depTuple)))
        continue;
      for (Value v : std::get<1>(depTuple)) {
        auto herdArgOwner = air::getHerdArgOwner(v);
        if (!herdArgOwner)
          continue;
        for (unsigned j = 0; j < herdDimConstExpr.size(); ++j) {
          if (v != herdArgOwner.getIds()[j])
            continue;
          for (unsigned i = 0; i < constraints.size(); ++i) {
            const auto &c = constraints[i];
            if (!c.isFunctionOfSymbol(j) || !eqFlags[i])
              continue;
            int eval = air::evaluateSymbolEqualityInSet(c, ctx);
            herdDimConstExpr[j] = getAffineConstantExpr(eval, ctx);
            herdDimToDmaOperand[j] = std::get<0>(depTuple);
            depOpHistory.insert(depOpHistory.end(),
                                std::get<2>(depTuple).begin(),
                                std::get<2>(depTuple).end());
          }
        }
      }
    }

    // Helper lambdas for arith ops
    auto propagateAdd = [&](arith::AddIOp arithOp, unsigned j) {
      arith::ConstantIndexOp addOperand = nullptr;
      if (arithOp.getLhs().getDefiningOp() &&
          dyn_cast_if_present<arith::ConstantIndexOp>(
              arithOp.getLhs().getDefiningOp())) {
        addOperand = dyn_cast_if_present<arith::ConstantIndexOp>(
            arithOp.getLhs().getDefiningOp());
      } else if (arithOp.getRhs().getDefiningOp() &&
                 dyn_cast_if_present<arith::ConstantIndexOp>(
                     arithOp.getRhs().getDefiningOp())) {
        addOperand = dyn_cast_if_present<arith::ConstantIndexOp>(
            arithOp.getRhs().getDefiningOp());
      } else {
        herdDimConstExpr[j] = nullptr;
        return;
      }
      int64_t acc = addOperand.value();
      if (!isa<AffineConstantExpr>(herdDimConstExpr[j])) {
        arithOp->emitOpError("non-constant affine expression.");
        herdDimConstExpr[j] = nullptr;
        return;
      }
      acc += dyn_cast_if_present<AffineConstantExpr>(herdDimConstExpr[j])
                 .getValue();
      herdDimConstExpr[j] = getAffineConstantExpr(acc, ctx);
    };
    auto propagateMul = [&](arith::MulIOp arithOp, unsigned j) {
      arith::ConstantIndexOp mulOperand = nullptr;
      if (arithOp.getLhs().getDefiningOp() &&
          dyn_cast_if_present<arith::ConstantIndexOp>(
              arithOp.getLhs().getDefiningOp())) {
        mulOperand = dyn_cast_if_present<arith::ConstantIndexOp>(
            arithOp.getLhs().getDefiningOp());
      } else if (arithOp.getRhs().getDefiningOp() &&
                 dyn_cast_if_present<arith::ConstantIndexOp>(
                     arithOp.getRhs().getDefiningOp())) {
        mulOperand = dyn_cast_if_present<arith::ConstantIndexOp>(
            arithOp.getRhs().getDefiningOp());
      } else {
        herdDimConstExpr[j] = nullptr;
        return;
      }
      int64_t mul = mulOperand.value();
      if (!isa<AffineConstantExpr>(herdDimConstExpr[j])) {
        arithOp->emitOpError("non-constant affine expression.");
        herdDimConstExpr[j] = nullptr;
        return;
      }
      mul *= dyn_cast_if_present<AffineConstantExpr>(herdDimConstExpr[j])
                 .getValue();
      herdDimConstExpr[j] = getAffineConstantExpr(mul, ctx);
    };

    // Propagate constants through dependency op history (reverse order)
    for (auto it = depOpHistory.rbegin(); it != depOpHistory.rend(); ++it) {
      if (auto execOp = dyn_cast_if_present<air::ExecuteOp>(*it)) {
        Operation *op = &execOp.getChildOps().front();
        if (auto applyOp = dyn_cast_if_present<affine::AffineApplyOp>(op)) {
          if (applyOp.getNumOperands() != 1)
            return failure();
          auto map = applyOp.getAffineMap();
          for (unsigned j = 0; j < herdDimConstExpr.size(); ++j) {
            if (herdDimConstExpr[j]) {
              auto newMap = map.replace(getAffineSymbolExpr(0, ctx),
                                        herdDimConstExpr[j], 0, 1);
              int constInt =
                  simplifyAffineMap(newMap).getSingleConstantResult();
              herdDimConstExpr[j] = getAffineConstantExpr(constInt, ctx);
              auto asyncMemcpyOp = dyn_cast_if_present<air::AsyncOpInterface>(
                  memcpyOp.getOperation());
              eraseAsyncDependencyFromAsyncOp(asyncMemcpyOp,
                                              execOp.getAsyncToken());
            }
          }
        } else if (auto addOp = dyn_cast_if_present<arith::AddIOp>(op)) {
          for (unsigned j = 0; j < herdDimConstExpr.size(); ++j) {
            if (herdDimConstExpr[j]) {
              propagateAdd(addOp, j);
              auto asyncMemcpyOp = dyn_cast_if_present<air::AsyncOpInterface>(
                  memcpyOp.getOperation());
              eraseAsyncDependencyFromAsyncOp(asyncMemcpyOp,
                                              execOp.getAsyncToken());
            }
          }
        } else if (auto mulOp = dyn_cast_if_present<arith::MulIOp>(op)) {
          for (unsigned j = 0; j < herdDimConstExpr.size(); ++j) {
            if (herdDimConstExpr[j]) {
              propagateMul(mulOp, j);
              auto asyncMemcpyOp = dyn_cast_if_present<air::AsyncOpInterface>(
                  memcpyOp.getOperation());
              eraseAsyncDependencyFromAsyncOp(asyncMemcpyOp,
                                              execOp.getAsyncToken());
            }
          }
        }
      }
    }

    // Mutate memcpy op: replace operands with constants if possible
    OpBuilder builder(memcpyOp);
    const Location loc = memcpyOp->getLoc();
    bool opIsUpdated = false;
    for (unsigned i = 0; i < herdDimConstExpr.size(); ++i) {
      if (!herdDimConstExpr[i] || !herdDimToDmaOperand[i])
        continue;
      int opOperandId = -1;
      for (unsigned j = 0; j < memcpyOp->getNumOperands(); ++j)
        if (memcpyOp->getOperand(j) == herdDimToDmaOperand[i])
          opOperandId = j;
      if (opOperandId < 0)
        continue;
      auto val = dyn_cast_if_present<AffineConstantExpr>(herdDimConstExpr[i])
                     .getValue();
      auto cop = arith::ConstantIndexOp::create(builder, loc, val);
      memcpyOp->getOpOperand(opOperandId).assign(cop);
      opIsUpdated = true;
    }
    // If any update was made, signal success so the pattern infra will re-run
    return opIsUpdated ? success() : failure();
  }
};

class SpecializeDmaBroadcastPattern
    : public OpRewritePattern<air::DmaMemcpyNdOp> {
public:
  using OpRewritePattern<air::DmaMemcpyNdOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(air::DmaMemcpyNdOp memcpyOp,
                                PatternRewriter &rewriter) const override {
    // Check for required context: inside a herd, has broadcast_pattern
    auto *ctx = memcpyOp->getContext();
    auto herdOp = memcpyOp->getParentOfType<air::HerdOp>();
    if (!herdOp)
      return rewriter.notifyMatchFailure(memcpyOp, "not inside air.herd");
    auto broadcastPatternAttr =
        memcpyOp->getAttrOfType<mlir::IntegerSetAttr>("broadcast_pattern");
    if (!broadcastPatternAttr)
      return rewriter.notifyMatchFailure(memcpyOp, "missing broadcast_pattern");
    const auto herdIds = herdOp.getIds();
    const Location loc = memcpyOp->getLoc();
    const IntegerSet is = broadcastPatternAttr.getValue();
    const auto &constraints = is.getConstraints();
    const auto &eqFlags = is.getEqFlags();

    // Compute number of segments
    unsigned numSegments = 1;
    const SmallVector<AffineExpr, 1> zeroSyms{getAffineConstantExpr(0, ctx)};
    for (const AffineExpr &c : constraints) {
      if (c.isSymbolicOrConstant()) {
        auto newC = c.replaceSymbols(zeroSyms);
        if (auto expr = dyn_cast_if_present<AffineConstantExpr>(
                simplifyAffineExpr(newC, 0, 1))) {
          if (expr.getValue() != 0)
            numSegments = expr.getValue() + 1;
        }
      }
    }

    // Helper to clone and yield a DMA op with updated attributes
    auto cloneAndYield = [&](PatternRewriter &rewriter, Operation *origOp,
                             IntegerSet intSet) -> Value {
      auto cloned = rewriter.clone(*origOp);
      cloned->removeAttr("broadcast_pattern");
      cloned->setAttr("broadcast_set", mlir::IntegerSetAttr::get(intSet));
      auto asyncIface = dyn_cast_if_present<air::AsyncOpInterface>(cloned);
      SmallVector<Value, 1> yieldToken{asyncIface.getAsyncToken()};
      affine::AffineYieldOp::create(rewriter, cloned->getLoc(), yieldToken);
      return asyncIface.getAsyncToken();
    };

    // If only one segment, avoid unnecessary loop
    if (numSegments == 1) {
      // Build constraints for the single segment
      SmallVector<AffineExpr, 2> newConstraints;
      SmallVector<bool, 2> newEqFlags;
      const SmallVector<AffineExpr, 1> iSyms{getAffineConstantExpr(0, ctx)};
      const SmallVector<AffineExpr, 2> syms{getAffineSymbolExpr(0, ctx),
                                            getAffineSymbolExpr(1, ctx)};
      int cIter = 0;
      for (const AffineExpr &c : constraints) {
        if (!c.isSymbolicOrConstant()) {
          auto newC = c.replaceSymbols(iSyms).replaceDims(syms);
          newConstraints.push_back(newC);
          newEqFlags.push_back(eqFlags[cIter]);
        }
        ++cIter;
      }
      auto intSet = IntegerSet::get(0, 2, newConstraints, newEqFlags);
      SmallVector<Value, 2> intSetArgs{herdIds[0], herdIds[1]};
      auto aif = affine::AffineIfOp::create(rewriter, loc,
                                            air::AsyncTokenType::get(ctx),
                                            intSet, intSetArgs, true);
      rewriter.setInsertionPointToStart(aif.getThenBlock());
      cloneAndYield(rewriter, memcpyOp.getOperation(), intSet);
      // Reconnect dependency graph
      auto asyncMemcpyOp =
          dyn_cast_if_present<air::AsyncOpInterface>(memcpyOp.getOperation());
      asyncMemcpyOp.getAsyncToken().replaceAllUsesWith(aif.getResult(0));
      rewriter.setInsertionPointToStart(aif.getElseBlock());
      auto waitAllOp =
          air::WaitAllOp::create(rewriter, loc, air::AsyncTokenType::get(ctx),
                                 memcpyOp.getAsyncDependencies());
      affine::AffineYieldOp::create(
          rewriter, loc, SmallVector<Value>{waitAllOp.getAsyncToken()});
      rewriter.eraseOp(memcpyOp);
      return success();
    }

    // Multi-segment case
    for (unsigned i = 0; i < numSegments; ++i) {
      SmallVector<AffineExpr, 2> newConstraints;
      SmallVector<bool, 2> newEqFlags;
      const SmallVector<AffineExpr, 1> iSyms{getAffineConstantExpr(i, ctx)};
      const SmallVector<AffineExpr, 2> syms{getAffineSymbolExpr(0, ctx),
                                            getAffineSymbolExpr(1, ctx)};
      int cIter = 0;
      for (const AffineExpr &c : constraints) {
        if (!c.isSymbolicOrConstant()) {
          auto newC = c.replaceSymbols(iSyms).replaceDims(syms);
          newConstraints.push_back(newC);
          newEqFlags.push_back(eqFlags[cIter]);
        }
        ++cIter;
      }
      auto intSet = IntegerSet::get(0, 2, newConstraints, newEqFlags);
      SmallVector<Value, 2> intSetArgs{herdIds[0], herdIds[1]};
      if (i == 0) {
        auto aif = affine::AffineIfOp::create(rewriter, loc,
                                              air::AsyncTokenType::get(ctx),
                                              intSet, intSetArgs, true);
        rewriter.setInsertionPointToStart(aif.getThenBlock());
        cloneAndYield(rewriter, memcpyOp.getOperation(), intSet);
        auto asyncMemcpyOp =
            dyn_cast_if_present<air::AsyncOpInterface>(memcpyOp.getOperation());
        asyncMemcpyOp.getAsyncToken().replaceAllUsesWith(aif.getResult(0));
        rewriter.setInsertionPointToStart(aif.getElseBlock());
      } else if (i < numSegments - 1) {
        auto aif = affine::AffineIfOp::create(rewriter, loc,
                                              air::AsyncTokenType::get(ctx),
                                              intSet, intSetArgs, true);
        rewriter.setInsertionPointToStart(aif.getThenBlock());
        cloneAndYield(rewriter, memcpyOp.getOperation(), intSet);
        rewriter.setInsertionPointAfter(aif);
        SmallVector<Value, 1> parentBlockYieldToken{aif.getResult(0)};
        affine::AffineYieldOp::create(rewriter, loc, parentBlockYieldToken);
        rewriter.setInsertionPointToStart(aif.getElseBlock());
      } else {
        cloneAndYield(rewriter, memcpyOp.getOperation(), intSet);
      }
    }
    rewriter.eraseOp(memcpyOp);
    return success();
  }
};
} // end anonymous namespace

class AIRSpecializeDmaBroadcast
    : public air::impl::AIRSpecializeDmaBroadcastBase<
          AIRSpecializeDmaBroadcast> {

public:
  AIRSpecializeDmaBroadcast() = default;
  AIRSpecializeDmaBroadcast(const AIRSpecializeDmaBroadcast &pass){};

  void runOnOperation() override {
    auto module = getOperation();
    SmallVector<func::FuncOp, 4> funcOps;
    module.walk([&](func::FuncOp op) { funcOps.push_back(op); });
    for (auto f : funcOps) {
      runOnFunction(f);
      // Renumber the air dma op ids
      air::renumberMemcpyIfOps(&f.getRegion());
    }
    {
      RewritePatternSet patterns(module.getContext());
      bool invalid = false;
      patterns.add<SpecializeChannelBroadcastPattern>(module.getContext(),
                                                      invalid);
      (void)applyPatternsGreedily(module, std::move(patterns));
      if (invalid)
        signalPassFailure();
    }
  }

  void runOnFunction(func::FuncOp f) {
    // Phase 1: Specialize broadcastable air.dma_memcpy_nd and air.channel
    {
      RewritePatternSet patterns(f.getContext());
      patterns.add<SpecializeDmaBroadcastPattern>(f.getContext());
      (void)applyPatternsGreedily(f, std::move(patterns));
    }
    // Phase 2: Simplify DMA indices with affine set
    {
      RewritePatternSet patterns(f.getContext());
      patterns.add<SimplifyDmaIndicesWithAffineSetPattern>(f.getContext());
      (void)applyPatternsGreedily(f, std::move(patterns));
    }
  }

private:
};

class AIREraseUnusedChannels
    : public air::impl::AIREraseUnusedChannelsBase<AIREraseUnusedChannels> {

public:
  AIREraseUnusedChannels() = default;
  AIREraseUnusedChannels(const AIREraseUnusedChannels &pass){};

  void runOnOperation() override {
    // Channel names that some put or get under each symbol table uses, filled
    // by one walk of the table the first time it is asked about.
    llvm::DenseMap<Operation *, llvm::DenseSet<StringRef>> usedIn;
    auto isUsedIn = [&](Operation *symbolTable, StringRef name) {
      auto [it, fresh] = usedIn.try_emplace(symbolTable);
      if (fresh) {
        llvm::DenseSet<StringRef> &names = it->second;
        symbolTable->walk([&](Operation *o) {
          if (auto put = dyn_cast<air::ChannelPutOp>(o))
            names.insert(put.getChanName());
          else if (auto get = dyn_cast<air::ChannelGetOp>(o))
            names.insert(get.getChanName());
        });
      }
      return it->second.contains(name);
    };
    SmallVector<air::ChannelOp> unused;
    getOperation().walk([&](air::ChannelOp channel) {
      StringRef name = channel.getSymName();
      for (Operation *parent = channel->getParentOp(); parent;
           parent = parent->getParentOp()) {
        if (!parent->hasTrait<OpTrait::SymbolTable>())
          continue;
        // A channel resolves in its own symbol table, so only outer tables
        // need the lookup.
        if (parent != channel->getParentOp() &&
            !SymbolTable::lookupSymbolIn(parent, name))
          continue;
        if (!isUsedIn(parent, name)) {
          unused.push_back(channel);
          return;
        }
      }
    });
    for (air::ChannelOp channel : unused)
      channel->erase();
  }
};

class AIRRenumberDmaIdPass
    : public air::impl::AIRRenumberDmaIdPassBase<AIRRenumberDmaIdPass> {

public:
  AIRRenumberDmaIdPass() = default;
  AIRRenumberDmaIdPass(const AIRRenumberDmaIdPass &pass){};

  void runOnOperation() override;

private:
};

void AIRRenumberDmaIdPass::runOnOperation() {
  auto func = getOperation();
  if (clMode == "global") {
    // Renumber DMA ops in func op.
    air::renumberMemcpyIfOps(&func.getRegion());
  } else if (clMode == "herd") {
    // Renumber DMA ops in herd op.
    func.walk(
        [](air::HerdOp herd) { air::renumberMemcpyIfOps(&herd.getBody()); });
  } else if (clMode == "segment") {
    // Renumber DMA ops in segment op.
    func.walk([](air::SegmentOp segment) {
      air::renumberMemcpyIfOps(&segment.getBody());
    });
  } else if (clMode == "launch") {
    // Renumber DMA ops in launch op.
    func.walk([](air::LaunchOp launch) {
      air::renumberMemcpyIfOps(&launch.getBody());
    });
  } else
    func->emitError("Unknown dma renumber mode. Supported modes: global, herd, "
                    "segment, launch");
}

class ParallelToForConversion : public OpRewritePattern<scf::ParallelOp> {
public:
  using OpRewritePattern<scf::ParallelOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ParallelOp op,
                                PatternRewriter &rewriter) const override {
    if (!op->getParentOfType<air::HerdOp>())
      return failure();

    if (failed(scf::parallelForToNestedFors(rewriter, op)))
      return failure();
    return success();
  }
};

class AIRLowerHerdParallelPass
    : public air::impl::AIRLowerHerdParallelPassBase<AIRLowerHerdParallelPass> {

public:
  AIRLowerHerdParallelPass() = default;
  AIRLowerHerdParallelPass(const AIRLowerHerdParallelPass &pass){};

  void runOnOperation() override;

private:
};

void AIRLowerHerdParallelPass::runOnOperation() {
  auto op = getOperation();
  auto context = op->getContext();
  RewritePatternSet patterns(context);
  patterns.add<ParallelToForConversion>(context);
  (void)applyPatternsGreedily(op, std::move(patterns));
}

// Controls the dimension ordering for the fused herd:
// - OuterInner: outer herd's non-unit dimension first, then inner's
// - InnerOuter: inner herd's non-unit dimension first, then outer's
enum class DimOrder { OuterInner, InnerOuter };

class AIRFuseNestedHerdPass
    : public air::impl::AIRFuseNestedHerdPassBase<AIRFuseNestedHerdPass> {

public:
  AIRFuseNestedHerdPass() = default;
  AIRFuseNestedHerdPass(const AIRFuseNestedHerdPass &pass){};
  AIRFuseNestedHerdPass(
      const ::xilinx::air::AIRFuseNestedHerdPassOptions &options)
      : AIRFuseNestedHerdPassBase(options) {}

  void runOnOperation() override;

private:
};

// Pattern that matches an outer air.herd directly containing a single inner
// air.herd, with no intervening side-effecting ops, and collapses them into
// a single fused herd with a 2D tile space.
//
// Preconditions:
//  - The outer and inner herds must each have exactly one non-unit dimension
//    (either rows > 1, cols == 1 OR rows == 1, cols > 1).
//  - No other herds or non-pure ops between outer herd start and inner herd.
//  - The fusion order is determined by the DimOrder enum.
struct NestedHerdCollapsePattern : public OpRewritePattern<air::HerdOp> {
  NestedHerdCollapsePattern(MLIRContext *ctx, DimOrder &order)
      : OpRewritePattern<air::HerdOp>(ctx), order(order) {}

  LogicalResult matchAndRewrite(air::HerdOp outer,
                                PatternRewriter &rewriter) const override {
    Location loc = outer.getLoc();
    //===------------------------------------------------------------------===//
    // Step 1: Identify inner herd and check for "perfect nesting".
    // Perfect nesting here means: exactly one inner herd, and no side-effecting
    // ops between the outer herd entry and that inner herd.
    //===------------------------------------------------------------------===//
    auto &outerBody = outer.getBody().front();
    air::HerdOp inner = nullptr;
    for (Operation &op : outerBody.without_terminator()) {
      if (auto h = dyn_cast_if_present<air::HerdOp>(&op)) {
        if (inner)
          return rewriter.notifyMatchFailure(
              outer, "multiple inner herds, not perfect");
        inner = h;
      } else if (!mlir::isMemoryEffectFree(&op))
        return rewriter.notifyMatchFailure(
            outer, "side effects in between outer and inner herds");
    }
    if (!inner)
      return failure();

    //===------------------------------------------------------------------===//
    // Step 2: Validate shapes. Each herd must have exactly one non-unit dim.
    // This constraint ensures that the fused herd is still 2D.
    //===------------------------------------------------------------------===//
    auto nonUnitDims = [&](air::HerdOp h) {
      int n = (h.getNumRows() > 1) + (h.getNumCols() > 1);
      return n;
    };
    if (nonUnitDims(outer) != 1 || nonUnitDims(inner) != 1) {
      return rewriter.notifyMatchFailure(
          outer, "one of the herds to be fused has more than one non-unit "
                 "dimensions, so that they cannot fuse into one 2D herd");
    }

    // Determine extents (number of tiles) for each herd’s non-unit dimension.
    uint64_t oTx =
        outer.getNumCols() > 1 ? outer.getNumCols() : outer.getNumRows();
    uint64_t iTx =
        inner.getNumCols() > 1 ? inner.getNumCols() : inner.getNumRows();

    // Determine which tile-id in each herd is the “target” (non-unit) dimension
    // and which is the dummy (unit) dimension.
    std::pair<Value, Value> outerTargetIVAndDummyIVPair =
        outer.getNumCols() > 1
            ? std::make_pair(outer.getIds()[0], outer.getIds()[1])
            : std::make_pair(outer.getIds()[1], outer.getIds()[0]);
    std::pair<Value, Value> innerTargetIVAndDummyIVPair =
        inner.getNumCols() > 1
            ? std::make_pair(inner.getIds()[0], inner.getIds()[1])
            : std::make_pair(inner.getIds()[1], inner.getIds()[0]);

    // Compute fused herd dimensions based on DimOrder.
    uint64_t newTy = (order == DimOrder::OuterInner) ? oTx : iTx;
    uint64_t newTx = (order == DimOrder::OuterInner) ? iTx : oTx;
    Value newTyVal = getValueOrCreateConstantIndexOp(
        rewriter, loc, rewriter.getIndexAttr(newTy));
    Value newTxVal = getValueOrCreateConstantIndexOp(
        rewriter, loc, rewriter.getIndexAttr(newTx));

    //===------------------------------------------------------------------===//
    // Step 3: Create fused herd op. Inherit operands from outer herd, as herd
    // has `IsolatedFromAbove` trait.
    //===------------------------------------------------------------------===//
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPoint(outer);

    SetVector<Value> fusedOpers;
    fusedOpers.insert(outer.getKernelOperands().begin(),
                      outer.getKernelOperands().end());

    auto fused = air::HerdOp::create(rewriter, loc,
                                     /*grid*/ ValueRange{newTyVal, newTxVal},
                                     /*args*/ fusedOpers.takeVector());

    //===------------------------------------------------------------------===//
    // Step 4: Map tile IDs and tied kernel arguments.
    // Map the "target" IV of each herd to the correct fused herd IV based on
    // DimOrder, and map the "dummy" IVs to constant 0.
    //===------------------------------------------------------------------===//
    Value t0 = fused.getIds()[0];
    Value t1 = fused.getIds()[1];
    Value c0 = getValueOrCreateConstantIndexOp(rewriter, loc,
                                               rewriter.getIndexAttr(0));
    auto [to0, to1] = outerTargetIVAndDummyIVPair;
    auto [ti0, ti1] = innerTargetIVAndDummyIVPair;

    IRMapping map;
    if (order == DimOrder::OuterInner) {
      map.map(to0, t0);
      map.map(to1, c0);
      BlockArgument tiTied0 = inner.getTiedKernelArgument(to0);
      if (tiTied0)
        map.map(tiTied0, t0);
      BlockArgument tiTied1 = inner.getTiedKernelArgument(to1);
      if (tiTied1)
        map.map(tiTied1, c0);

      map.map(ti0, t1);
      map.map(ti1, c0);
    } else { // InnerOuter
      map.map(ti0, t0);
      map.map(ti1, c0);

      map.map(to0, t1);
      map.map(to1, c0);
      BlockArgument tiTied0 = inner.getTiedKernelArgument(to0);
      if (tiTied0)
        map.map(tiTied0, t1);
      BlockArgument tiTied1 = inner.getTiedKernelArgument(to1);
      if (tiTied1)
        map.map(tiTied1, c0);
    }

    //===------------------------------------------------------------------===//
    // Step 5: Map kernel arguments from outer/inner to fused.
    // This loop maps outer herd kernel arguments that were tied to outer's
    // kernel arguments to the corresponding fused arguments.
    //===------------------------------------------------------------------===//
    for (auto bbarg : inner.getKernelArguments()) {
      bbarg.replaceAllUsesWith(inner.getTiedKernelOperand(bbarg));
    }

    auto fusedArgsIt = fused.getKernelArguments().begin();

    for (auto old : outer.getKernelArguments()) {
      map.map(old, *fusedArgsIt++);
    }

    //===------------------------------------------------------------------===//
    // Step 6: Inline bodies into fused herd.
    // Clone outer body ops (except inner herd) and then all inner body ops,
    // applying the mapping from old operands to new fused operands.
    //===------------------------------------------------------------------===//
    rewriter.setInsertionPointToStart(&fused.getBody().front());
    for (Operation &op :
         llvm::make_early_inc_range(outerBody.without_terminator())) {
      if (&op == inner)
        continue;
      rewriter.clone(op, map);
    }
    Block &innerBody = inner.getBody().front();
    for (Operation &op : innerBody.without_terminator())
      rewriter.clone(op, map);

    //===------------------------------------------------------------------===//
    // Step 7: Replace outer herd with fused herd.
    // Copy over discardable attributes and symbol name.
    //===------------------------------------------------------------------===//
    fused->setDiscardableAttrs(outer->getDiscardableAttrDictionary());
    fused->setDiscardableAttrs(inner->getDiscardableAttrDictionary());
    fused.setSymName(outer.getSymName());
    rewriter.replaceOp(outer, fused);

    return success();
  }

private:
  DimOrder &order;
};

/// Lift a 1-symbol, 0-dim IntegerSet to a 2-symbol, 0-dim set:
/// - Original constraints E(s0) are remapped to E(s[newIdx])
/// - The "other" symbol gets full-range constraints [0, extent-1]
static IntegerSet lift1DTo2D(IntegerSet orig, unsigned newIdx,
                             int64_t otherExtent, MLIRContext *ctx) {
  if (orig.getNumDims() != 0)
    llvm::report_fatal_error("lift1DTo2D: expected 0 dims");
  if (orig.getNumSymbols() != 1)
    llvm::report_fatal_error("lift1DTo2D: expected 1 symbol");
  if (otherExtent <= 0)
    llvm::report_fatal_error("lift1DTo2D: otherExtent must be > 0");

  SmallVector<AffineExpr> cons;
  SmallVector<bool> eqs;

  // Remap the single original symbol s0 to s[newIdx], and increase the symbol
  // count from 1 to 2. All original constraints are updated accordingly.
  for (auto [e, isEq] : llvm::zip(orig.getConstraints(), orig.getEqFlags())) {
    AffineExpr mapped = e.replaceSymbols(getAffineSymbolExpr(newIdx, ctx));
    cons.push_back(mapped);
    eqs.push_back(isEq);
  }

  // Add an unconstrained range for the "other" symbol: s_other ∈ [0,
  // otherExtent-1]. This ensures the new symbol is valid for all iterations of
  // its loop.
  unsigned otherIdx = 1u - newIdx;
  int64_t ub = otherExtent - 1;
  cons.push_back(getAffineSymbolExpr(otherIdx, ctx) -
                 getAffineConstantExpr(0, ctx)); // s_other - 0 >= 0
  eqs.push_back(false);
  cons.push_back(getAffineConstantExpr(ub, ctx) -
                 getAffineSymbolExpr(otherIdx, ctx)); // ub - s_other >= 0
  eqs.push_back(false);

  return IntegerSet::get(/*dims=*/0, /*syms=*/2, cons, eqs);
}

/// Pattern to complete herd IV usage in affine.if conditions.
///
/// Matches `affine.if` ops inside a static `air.herd` whose condition depends
/// on exactly one of the herd's induction variables (IVs). Rewrites them to
/// depend on *both* herd IVs by:
///  1. Adding the unused IV as an extra symbol operand.
///  2. Lifting the condition's IntegerSet from 1 symbol to 2 symbols, using
///     `lift1DTo2D` so the new symbol has a full-range constraint.
struct CompleteIfHerdIVsPattern : OpRewritePattern<affine::AffineIfOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(affine::AffineIfOp ifOp,
                                PatternRewriter &rewriter) const override {
    auto herd = ifOp->getParentOfType<xilinx::air::HerdOp>();
    if (!herd)
      return rewriter.notifyMatchFailure(ifOp, "not inside air.herd");

    // Require static grid sizes so we can encode full-range constraints.
    int64_t rows = herd.getNumRows();
    int64_t cols = herd.getNumCols();
    if (rows <= 0 || cols <= 0)
      return rewriter.notifyMatchFailure(
          ifOp, "dynamic or non-positive herd extents");

    Value id0 = herd.getIds()[0];
    Value id1 = herd.getIds()[1];

    IntegerSet is = ifOp.getIntegerSet();
    // Only handle simple form: set<()[s0]: ...>
    if (is.getNumDims() != 0 || is.getNumSymbols() != 1)
      return rewriter.notifyMatchFailure(
          ifOp, "expects set<()[s0]:...> (0 dims, 1 sym)");

    // Operand list must contain exactly one symbol operand, which must be one
    // of the herd IVs.
    if (ifOp.getOperands().size() != 1)
      return rewriter.notifyMatchFailure(ifOp,
                                         "expects exactly one symbol operand");
    Value only = ifOp.getOperands().front();

    bool usesId0 = (only == id0);
    bool usesId1 = (only == id1);
    if (!(usesId0 ^ usesId1))
      return rewriter.notifyMatchFailure(
          ifOp, "operand must be exactly one of herd IVs");

    // Build lifted 2D set:
    //   if uses id0 -> original constraints on s0, s1 full range [0, cols-1]
    //   if uses id1 -> original constraints on s1, s0 full range [0, rows-1]
    MLIRContext *ctx = ifOp.getContext();
    IntegerSet newIS = lift1DTo2D(is,
                                  /*newIdxForOrig=*/usesId0 ? 0u : 1u,
                                  /*otherExtent=*/usesId0 ? rows : cols, ctx);

    // New operands map directly to [s0, s1] = [id0, id1].
    SmallVector<Value> newOperands{id0, id1};

    // Create new affine.if op with lifted set and both IVs as operands.
    auto newIf = affine::AffineIfOp::create(
        rewriter, ifOp.getLoc(), ifOp.getResultTypes(), newIS, newOperands,
        /*withElseRegion=*/ifOp.hasElse());

    // Move (not clone) regions to preserve body contents and attributes.
    newIf.getThenRegion().takeBody(ifOp.getThenRegion());
    if (ifOp.hasElse())
      newIf.getElseRegion().takeBody(ifOp.getElseRegion());

    // Replace the old op with the new one, preserving results if any.
    rewriter.replaceOp(ifOp, newIf);

    return success();
  }
};

void AIRFuseNestedHerdPass::runOnOperation() {
  func::FuncOp func = getOperation();

  DimOrder dimOrder = DimOrder::OuterInner;
  if (clOrder == "inner-outer")
    dimOrder = DimOrder::InnerOuter;
  else if (clOrder == "outer-inner")
    dimOrder = DimOrder::OuterInner;
  else {
    func->emitOpError("-air-fuse-nested-herd pass's 'order' option only "
                      "accepts one of 'inner-outer' and 'outer-inner'.");
    return signalPassFailure();
  }

  MLIRContext *ctx = func.getContext();

  RewritePatternSet patterns(ctx);
  patterns.add<NestedHerdCollapsePattern>(ctx, dimOrder);
  (void)applyPatternsGreedily(func, std::move(patterns));

  RewritePatternSet postProcPatterns(ctx);
  postProcPatterns.add<CompleteIfHerdIVsPattern>(ctx);
  (void)applyPatternsGreedily(func, std::move(postProcPatterns));
}

class AIRUnrollOuterPerfectlyNestedLoopsPass
    : public air::impl::AIRUnrollOuterPerfectlyNestedLoopsPassBase<
          AIRUnrollOuterPerfectlyNestedLoopsPass> {

public:
  AIRUnrollOuterPerfectlyNestedLoopsPass() = default;
  AIRUnrollOuterPerfectlyNestedLoopsPass(
      const AIRUnrollOuterPerfectlyNestedLoopsPass &pass){};
  AIRUnrollOuterPerfectlyNestedLoopsPass(
      const ::xilinx::air::AIRUnrollOuterPerfectlyNestedLoopsPassOptions
          &options)
      : AIRUnrollOuterPerfectlyNestedLoopsPassBase(options) {}

  void runOnOperation() override;

private:
};

void AIRUnrollOuterPerfectlyNestedLoopsPass::runOnOperation() {
  SmallVector<air::HerdOp> herds;
  auto func = getOperation();
  SmallVector<affine::AffineForOp> roots;
  func.walk([&](affine::AffineForOp afo) {
    if (!isa<affine::AffineForOp>(afo->getParentOp())) {
      roots.push_back(afo);
    }
  });
  for (auto root : roots) {
    SmallVector<affine::AffineForOp> perfectly_nested_loops;
    affine::getPerfectlyNestedLoops(perfectly_nested_loops, root);
    if (perfectly_nested_loops.empty()) {
      continue;
    }

    int depth = std::min((int)clDepth, (int)perfectly_nested_loops.size());
    // Unroll from inner to outer, otherwise gathered inner loops are lost when
    // outer loop is unrolled.
    for (int i = depth - 1; i >= 0; i--) {
      (void)loopUnrollFull(perfectly_nested_loops[i]);
    }
  }
}

// <split_dim_on_offsets, split_affine_map, split_offset, split_size,
// split_stride>
typedef std::tuple<int, AffineMap, std::optional<int>, std::optional<int>,
                   std::optional<int>>
    infoEntryTy;
// <split_type, split_factor, map<split_dim, vector<info_entry>>>
typedef std::tuple<std::string, int,
                   llvm::MapVector<int, SmallVector<infoEntryTy>>>
    memrefSplitInfoTy;

class AIRSplitL2MemrefForBufferConstraintPass
    : public air::impl::AIRSplitL2MemrefForBufferConstraintPassBase<
          AIRSplitL2MemrefForBufferConstraintPass> {

public:
  AIRSplitL2MemrefForBufferConstraintPass() = default;
  AIRSplitL2MemrefForBufferConstraintPass(
      const AIRSplitL2MemrefForBufferConstraintPass &pass){};

  void runOnOperation() override;

private:
  void runOnFunction(func::FuncOp func);
  void partitionMemref(
      SmallVector<air::ChannelPutOp> &puts,
      SmallVector<air::ChannelGetOp> &gets, int memrefDim, Operation *allocOp,
      llvm::MapVector<air::ChannelInterface, infoEntryTy> &opToSplitInfoMap);
  FailureOr<llvm::MapVector<memref::AllocOp, memrefSplitInfoTy>>
  getTargetMemrefAllocs(
      func::FuncOp func,
      llvm::MapVector<air::ChannelInterface, infoEntryTy> &opToSplitInfoMap);
  std::optional<int> getMemrefSplitDim(SetVector<air::ChannelInterface> putgets,
                                       SmallVector<int> memrefShape);
};

// Whether two channel ops are known to be on the same channel instance, or
// known to be on different ones. Indices that are neither the same value nor
// constants leave both unknown.
static bool sameChannelInstance(air::ChannelInterface x,
                                air::ChannelInterface y) {
  return llvm::equal(x.getIndices(), y.getIndices(), [](Value a, Value b) {
    return isEqualConstantIntOrValue(a, b);
  });
}
static bool otherChannelInstance(air::ChannelInterface x,
                                 air::ChannelInterface y) {
  if (x.getIndices().size() != y.getIndices().size())
    return false;
  return llvm::any_of(llvm::zip_equal(x.getIndices(), y.getIndices()),
                      [](auto pair) {
                        auto ca = getConstantIntValue(std::get<0>(pair));
                        auto cb = getConstantIntValue(std::get<1>(pair));
                        return ca && cb && *ca != *cb;
                      });
}

// Returns the ops in `others` (the other side of `op`'s channel) that carry
// the data `op` moves, ignoring ops in `erased`. Normally that is all of
// them. When, on `op`'s channel instance, this side has one transfer per
// buffer and as many transfers as the other side, the instance is
// time-multiplexed: the k-th transfer on one side pairs with the k-th on the
// other, so only `op`'s counterpart is returned.
static std::vector<air::ChannelInterface>
multiplexedCounterpart(air::ChannelInterface op,
                       std::vector<air::ChannelInterface> others,
                       const llvm::SetVector<Operation *> &erased) {
  // Ops replaced by tiled ones are erased only at the end of the pass.
  llvm::erase_if(others, [&](air::ChannelInterface c) {
    return erased.contains(c.getOperation());
  });
  auto decl = air::getChannelDeclarationThroughSymbol(op);
  if (!decl)
    return others;
  std::vector<air::ChannelInterface> sameSide;
  if (isa<air::ChannelPutOp>(op.getOperation())) {
    for (auto put : air::getChannelPutOpThroughSymbol(decl))
      if (!erased.contains(put.getOperation()))
        sameSide.push_back(put);
  } else {
    for (auto get : air::getChannelGetOpThroughSymbol(decl))
      if (!erased.contains(get.getOperation()))
        sameSide.push_back(get);
  }
  if (sameSide.size() < 2)
    return others;
  // Keep the ops on op's instance; give up if any op's instance is unknown.
  std::vector<air::ChannelInterface> mine, theirs;
  auto onOpInstance = [&](air::ChannelInterface c,
                          std::vector<air::ChannelInterface> &out) {
    if (sameChannelInstance(op, c))
      out.push_back(c);
    else if (!otherChannelInstance(op, c))
      return false;
    return true;
  };
  for (auto c : sameSide)
    if (!onOpInstance(c, mine))
      return others;
  for (auto c : others)
    if (!onOpInstance(c, theirs))
      return others;
  if (mine.size() != theirs.size())
    return others;
  llvm::SmallPtrSet<Value, 4> memrefs;
  for (auto c : mine)
    memrefs.insert(c.getMemref());
  if (memrefs.size() != mine.size())
    return others;
  auto it = llvm::find(mine, op);
  if (it == mine.end())
    return others;
  return {theirs[std::distance(mine.begin(), it)]};
}

// Tile air.channel put/get wrt a memref.
FailureOr<Value> tileChannelOpByFactor(
    air::ChannelInterface originalChanOp, int factor, int originalMemrefSize,
    SmallVector<infoEntryTy> &splitInfoVec,
    llvm::MapVector<air::ChannelInterface, infoEntryTy> &opToSplitInfoMap,
    air::ChannelOp newChanOp, Location loc, MLIRContext *ctx) {
  IRRewriter rewriter(ctx);
  rewriter.setInsertionPoint(originalChanOp);
  Value zeroIdx = arith::ConstantIndexOp::create(rewriter, loc, 0);
  // Create and apply affine map onto the split channel ops.
  SmallVector<Value> tokens;
  auto memorySpace = air::getMemorySpace(dyn_cast_if_present<BaseMemRefType>(
      originalChanOp.getMemref().getType()));
  for (int i = 0; i < factor; i++) {
    // Get affine map and split size from splitInfo.
    auto &[splitInfoDimOnOffsets, splitInfoAffineMap, splitInfoSplitOffset,
           splitInfoSplitSize, splitInfoSplitStrideFactor] = splitInfoVec[i];

    int splitDimOnOffsets = splitInfoDimOnOffsets;

    Operation *affineApplyOp = nullptr;
    // Get any existing affine map operating on the target split dimension.
    if (!air::getOffsetsAsValues(originalChanOp).empty()) {
      auto offsetDefOp =
          air::getOffsetsAsValues(originalChanOp)[splitDimOnOffsets]
              .getDefiningOp();
      if (isa_and_present<affine::AffineApplyOp, air::ExecuteOp>(offsetDefOp))
        affineApplyOp = offsetDefOp;
    }

    auto getOriginalApplyOperands =
        [zeroIdx, splitDimOnOffsets](Operation *affineApplyOp,
                                     air::ChannelInterface originalChanOp,
                                     std::optional<int> splitInfoSplitOffset) {
          SmallVector<Value> originalApplyOperands;
          if (auto applyOp =
                  dyn_cast_if_present<affine::AffineApplyOp>(affineApplyOp)) {
            originalApplyOperands = applyOp->getOperands();
          } else if (auto execOp =
                         dyn_cast_if_present<air::ExecuteOp>(affineApplyOp)) {
            SetVector<Value> opers;
            getUsedValuesDefinedAbove(execOp.getRegion(), opers);
            originalApplyOperands = llvm::to_vector(opers);
          } else {
            // Why: the base offset is independent of the access pattern;
            // propagate any non-zero base on the split dim instead of zeroing
            // it just because the access happens to be contiguous.
            Value baseOffset =
                (size_t)splitDimOnOffsets <
                        air::getOffsetsAsValues(originalChanOp).size()
                    ? air::getOffsetsAsValues(originalChanOp)[splitDimOnOffsets]
                    : Value();
            std::optional<int64_t> baseConst =
                baseOffset ? getConstantIntValue(baseOffset) : std::nullopt;
            if (baseOffset && (!baseConst || *baseConst != 0))
              originalApplyOperands.push_back(baseOffset);
            else
              originalApplyOperands.push_back(zeroIdx);
          }
          return originalApplyOperands;
        };

    auto getOriginalExpr = [&rewriter](Operation *affineApplyOp,
                                       AffineMap splitInfoAffineMap) {
      AffineExpr originalExpr = nullptr;
      if (auto applyOp =
              dyn_cast_if_present<affine::AffineApplyOp>(affineApplyOp)) {
        originalExpr = applyOp.getAffineMap().getResult(0);
      } else if (auto execOp =
                     dyn_cast_if_present<air::ExecuteOp>(affineApplyOp)) {
        originalExpr = dyn_cast_if_present<affine::AffineApplyOp>(
                           execOp.getChildOps().front())
                           .getAffineMap()
                           .getResult(0);
      } else {
        originalExpr = rewriter.getAffineSymbolExpr(0);
      }
      return originalExpr;
    };

    SmallVector<Value> originalApplyOperands = getOriginalApplyOperands(
        affineApplyOp, originalChanOp, splitInfoSplitOffset);
    AffineExpr originalExpr =
        getOriginalExpr(affineApplyOp, splitInfoAffineMap);

    // Preserve original channel indices and prepend the split index
    SmallVector<Value> newIndices;
    newIndices.push_back(
        arith::ConstantIndexOp::create(rewriter, loc, i)); // Split dimension
    for (Value origIdx : originalChanOp.getIndices()) {
      newIndices.push_back(origIdx); // Original indices (e.g., %arg13)
    }
    // If original had no indices, add a zero
    if (originalChanOp.getIndices().empty()) {
      newIndices.push_back(zeroIdx);
    }
    // Create affine.apply on induction variable.
    auto checkpoint = rewriter.saveInsertionPoint();
    if (affineApplyOp)
      rewriter.setInsertionPoint(affineApplyOp);
    // If allocOp has "affine_map" attribute set, then use that map instead
    // (potentially overlapping access pattern).
    affine::AffineApplyOp newApplyOp = nullptr;

    // The composed expression inherits the ORIGINAL offset apply's symbols, and
    // that is not always exactly one: a launch offset built from two induction
    // variables (e.g. row = iv * tile + batch * rows_per_batch) carries two.
    // Size the map from the expression rather than assuming a single symbol,
    // or AffineMap::get asserts on an invalid map.
    // AffineMap::get takes its context from the expression, so no ctx here.
    auto mapForExpr = [](AffineExpr e) {
      unsigned numSyms = 0;
      e.walk([&](AffineExpr sub) {
        if (auto sym = dyn_cast<AffineSymbolExpr>(sub))
          numSyms = std::max(numSyms, sym.getPosition() + 1);
      });
      return AffineMap::get(0, std::max(numSyms, 1u), e);
    };

    // Methods to compose affine expression for offset at each split.
    auto composeAffineExprWithOffsetAndAffineMap =
        [mapForExpr](AffineExpr originalExpr, AffineMap affineMap,
                     std::optional<int> offset, MLIRContext *ctx) {
          int const_in = offset ? *offset : 0;
          if (affineMap) {
            auto original_map = affineMap;
            if (original_map.getNumSymbols() > 0) {
              original_map = original_map.replace(
                  getAffineSymbolExpr(0, ctx),
                  getAffineConstantExpr(const_in, ctx), 0, 1);
            } else if (original_map.getNumDims() > 0) {
              original_map = original_map.replace(
                  getAffineDimExpr(0, ctx),
                  getAffineConstantExpr(const_in, ctx), 1, 0);
            }
            AffineExpr add = originalExpr + original_map.getResult(0);
            return mapForExpr(add);
          }
          AffineExpr add = originalExpr + getAffineConstantExpr(const_in, ctx);
          return mapForExpr(add);
        };
    auto composeAffineExprFromSizes = [mapForExpr](AffineExpr originalExpr,
                                                   int originalMemrefSize,
                                                   int factor, int i) {
      AffineExpr add =
          originalExpr + i * llvm::divideCeilSigned(originalMemrefSize, factor);
      return mapForExpr(add);
    };

    AffineMap map;
    if (splitInfoAffineMap || splitInfoSplitSize ||
        splitInfoSplitStrideFactor) {
      // If any overriding offset affine mapping, size or stride factor is
      // logged, it must be respected throughout the splitting process.
      map = composeAffineExprWithOffsetAndAffineMap(
          originalExpr, splitInfoAffineMap, splitInfoSplitOffset, ctx);
    } else
      map = composeAffineExprFromSizes(originalExpr, originalMemrefSize, factor,
                                       i);
    newApplyOp = affine::AffineApplyOp::create(rewriter, loc, map,
                                               originalApplyOperands);
    if (affineApplyOp)
      rewriter.restoreInsertionPoint(checkpoint);
    SmallVector<Value> newOffsets = air::getOffsetsAsValues(originalChanOp);
    SmallVector<Value> newWraps = air::getSizesAsValues(originalChanOp);
    SmallVector<Value> newStrides = air::getStridesAsValues(originalChanOp);
    if (newOffsets.empty() && newWraps.empty())
      air::populateDefaultWrapsAndStrides(rewriter, originalChanOp.getMemref(),
                                          newOffsets, newWraps, newStrides);
    newOffsets[splitDimOnOffsets] = newApplyOp.getResult();
    if (splitInfoSplitSize)
      newWraps[splitDimOnOffsets] =
          arith::ConstantIndexOp::create(rewriter, loc, *splitInfoSplitSize);
    else
      newWraps[splitDimOnOffsets] = arith::ConstantIndexOp::create(
          rewriter, loc, llvm::divideCeilSigned(originalMemrefSize, factor));
    // Stride manipulation is only allowed for L3 memory: we are not splitting
    // the L3 memref; we are only splitting its access pattern.
    // Strategy: add one dimension to wrap-and-stride list. Rationale: (1) the
    // stride factor should apply on existing size, (2) original offset must
    // continue with the original stride.
    if (splitInfoSplitStrideFactor && memorySpace == air::MemorySpace::L3) {
      newStrides.insert(newStrides.begin() + splitDimOnOffsets,
                        newStrides[splitDimOnOffsets]);
      newStrides[splitDimOnOffsets + 1] = arith::ConstantIndexOp::create(
          rewriter, loc,
          *getConstantIntValue(newStrides[splitDimOnOffsets]) *
              (*splitInfoSplitStrideFactor));
      newWraps.insert(newWraps.begin() + splitDimOnOffsets,
                      arith::ConstantIndexOp::create(rewriter, loc, 1));
      newOffsets.insert(newOffsets.begin() + splitDimOnOffsets,
                        newOffsets[splitDimOnOffsets]);
      newOffsets[splitDimOnOffsets + 1] =
          arith::ConstantIndexOp::create(rewriter, loc, 0);
    }
    auto deps = dyn_cast_if_present<air::AsyncOpInterface>(
                    originalChanOp.getOperation())
                    .getAsyncDependencies();
    SmallVector<Type, 4> tys = {air::AsyncTokenType::get(ctx)};
    if (isa<air::ChannelGetOp>(originalChanOp)) {
      auto newGetOp = air::ChannelGetOp::create(
          rewriter, loc, tys, deps, newChanOp.getSymName(), newIndices,
          originalChanOp.getMemref(), newOffsets, newWraps, newStrides,
          /*pad_before=*/nullptr, /*pad_after=*/nullptr);
      newGetOp->setAttrs(originalChanOp->getDiscardableAttrDictionary());
      air::copyPaddingAttributes(originalChanOp, newGetOp);
      tokens.push_back(newGetOp.getAsyncToken());
      opToSplitInfoMap[newGetOp] = splitInfoVec[i];
    } else {
      auto newPutOp = air::ChannelPutOp::create(
          rewriter, loc, tys, deps, newChanOp.getSymName(), newIndices,
          originalChanOp.getMemref(), newOffsets, newWraps, newStrides,
          /*pad_before=*/nullptr, /*pad_after=*/nullptr);
      newPutOp->setAttrs(originalChanOp->getDiscardableAttrDictionary());
      air::copyPaddingAttributes(originalChanOp, newPutOp);
      tokens.push_back(newPutOp.getAsyncToken());
      opToSplitInfoMap[newPutOp] = splitInfoVec[i];
    }
  }
  auto newWaitAll = air::WaitAllOp::create(
      rewriter, loc, air::AsyncTokenType::get(ctx), tokens);
  return newWaitAll.getAsyncToken();
}

// Get scf.for op whose iv (indirectly) produces the val.
scf::ForOp getScfForFromVal(Value val) {
  if (!val)
    return scf::ForOp();
  if (auto res = scf::getForInductionVarOwner(val))
    return res;
  auto defOp = val.getDefiningOp();
  if (!defOp)
    return scf::ForOp();
  SetVector<Value> opers;
  if (auto exec = dyn_cast_if_present<air::ExecuteOp>(defOp)) {
    getUsedValuesDefinedAbove(exec.getRegion(), opers);
  } else {
    opers.insert(defOp->getOperands().begin(), defOp->getOperands().end());
  }
  for (auto oper : opers) {
    if (auto res = scf::getForInductionVarOwner(oper))
      return res;
  }
  return scf::ForOp();
}

// Partition L2 memref.
void AIRSplitL2MemrefForBufferConstraintPass::partitionMemref(
    SmallVector<air::ChannelPutOp> &puts, SmallVector<air::ChannelGetOp> &gets,
    int memrefDim, Operation *allocOp,
    llvm::MapVector<air::ChannelInterface, infoEntryTy> &opToSplitInfoMap) {
  auto memref = puts.front().getMemref();
  MemRefType ty = llvm::cast<MemRefType>(memref.getType());
  if (isa<air::ExecuteOp>(allocOp->getParentOp()))
    allocOp = allocOp->getParentOp();
  auto loc = allocOp->getLoc();
  auto ctx = allocOp->getContext();
  Operation *deallocOp = nullptr;
  for (auto user : memref.getUsers()) {
    if (auto execOp =
            dyn_cast_if_present<air::ExecuteOp>(user->getParentOp())) {
      if (llvm::any_of(execOp.getChildOps(), [](Operation &child_op) {
            return isa<memref::DeallocOp>(child_op);
          })) {
        deallocOp = execOp;
        break;
      }
    } else if (isa<memref::DeallocOp>(user)) {
      deallocOp = user;
      break;
    }
  }

  std::map<int, SmallVector<air::ChannelInterface>> chanOpPartitions;
  SmallVector<int> keys;

  // Get map of channel ops
  auto getChanOpPartitionsMap =
      [ctx](std::map<int, SmallVector<air::ChannelInterface>> &chanOpPartitions,
            SmallVector<int> &keys, int offsetDim, air::ChannelInterface op) {
        auto offset =
            getConstantIntValue(air::getOffsetsAsValues(op)[offsetDim]);
        int offset_key = -1;
        if (offset)
          offset_key = *offset; // Const offset.
        else { // Variadic offset (induction variable to an scf.for).
          auto forOp = getScfForFromVal(air::getOffsetsAsValues(op)[offsetDim]);
          if (!forOp)
            return;
          auto lb = getConstantIntValue(forOp.getLowerBound());
          if (!lb)
            return;
          // Get any existing affine map operating on the target split
          // dimension.
          auto offsetDefOp =
              air::getOffsetsAsValues(op)[offsetDim].getDefiningOp();
          affine::AffineApplyOp apply;
          if (auto applyOp =
                  dyn_cast_if_present<affine::AffineApplyOp>(offsetDefOp)) {
            apply = applyOp;
          } else if (auto execOp =
                         dyn_cast_if_present<air::ExecuteOp>(offsetDefOp)) {
            apply = dyn_cast_if_present<affine::AffineApplyOp>(
                execOp.getChildOps().front());
          }
          if (apply) {
            SmallVector<std::optional<int64_t>> sym_ints;
            SmallVector<std::optional<int64_t>> dim_ints;
            for (auto oper : apply.getSymbolOperands()) {
              if (auto constVal = getConstantIntValue(oper))
                sym_ints.push_back(constVal);
              else
                sym_ints.push_back(lb);
            }
            for (auto oper : apply.getDimOperands()) {
              if (auto constVal = getConstantIntValue(oper))
                dim_ints.push_back(constVal);
              else
                dim_ints.push_back(lb);
            }
            auto key_opt = air::evaluateConstantsInMap(apply.getAffineMap(),
                                                       sym_ints, dim_ints, ctx);
            if (!key_opt)
              return;
            offset_key = *key_opt;
          } else {
            offset_key = *lb;
          }
        }
        if (offset_key < 0)
          return;
        air::push_back_if_unique<int>(keys, offset_key);
        chanOpPartitions[offset_key].push_back(op);
      };

  for (auto op : puts) {
    if (!opToSplitInfoMap.count(op))
      continue;
    auto &[splitInfoDimOnOffsets, splitAffineMap, splitOffset, splitSize,
           splitStride] = opToSplitInfoMap[op];
    getChanOpPartitionsMap(chanOpPartitions, keys, splitInfoDimOnOffsets, op);
  }
  for (auto op : gets) {
    if (!opToSplitInfoMap.count(op))
      continue;
    auto &[splitInfoDimOnOffsets, splitAffineMap, splitOffset, splitSize,
           splitStride] = opToSplitInfoMap[op];
    getChanOpPartitionsMap(chanOpPartitions, keys, splitInfoDimOnOffsets, op);
  }

  OpBuilder builder(allocOp);
  SmallVector<scf::ForOp> mutatedScfForOps;
  for (auto key : keys) {
    SmallVector<int64_t> newMemrefShape;
    for (unsigned i = 0; i < air::getTensorShape(ty).size(); i++) {
      newMemrefShape.push_back(air::getTensorShape(ty)[i]);
    }
    for (auto op : chanOpPartitions[key]) {
      auto &[splitInfoDimOnOffsets, splitAffineMap, splitOffset, splitSize,
             splitStride] = opToSplitInfoMap[op];
      int offsetDim = splitInfoDimOnOffsets;
      if (air::getSizesAsValues(op).size() != newMemrefShape.size())
        continue;

      // Get post-splitting size at split_dim from allocOp attributes.
      if (splitSize)
        newMemrefShape[memrefDim] = *splitSize;
      else {
        auto offset =
            getConstantIntValue(air::getOffsetsAsValues(op)[offsetDim]);
        if (offset)
          newMemrefShape[memrefDim] =
              *getConstantIntValue(air::getSizesAsValues(op)[offsetDim]);
        else {
          auto forOp = getScfForFromVal(air::getOffsetsAsValues(op)[offsetDim]);
          if (!forOp)
            continue;
          auto trip_count = air::getStaticScfForTripCountAsInt(forOp);
          if (!trip_count)
            continue;
          newMemrefShape[memrefDim] =
              *getConstantIntValue(air::getSizesAsValues(op)[offsetDim]) *
              (*trip_count);
        }
      }
      break;
    }

    auto newMemrefType =
        MemRefType::get(newMemrefShape, ty.getElementType(),
                        ty.getLayout().getAffineMap(), ty.getMemorySpace());
    Value newMemref = nullptr;
    // Create new alloc ops.
    if (isa<air::ExecuteOp>(allocOp)) {
      auto execOp =
          air::ExecuteOp::create(builder, loc, air::AsyncTokenType::get(ctx),
                                 newMemrefType, SmallVector<Value>{});
      Block *async_bb = builder.createBlock(&execOp.getRegion());
      builder.setInsertionPointToStart(async_bb);
      auto childMemAlloc = memref::AllocOp::create(builder, loc, newMemrefType);
      xilinx::air::ExecuteTerminatorOp::create(builder, loc,
                                               childMemAlloc->getResults());
      newMemref = execOp->getResult(1);
      builder.setInsertionPoint(execOp);
    } else
      newMemref = memref::AllocOp::create(builder, loc, newMemrefType);
    // The parts keep the whole buffer's lock template.
    {
      Operation *orig = allocOp;
      if (auto exec = dyn_cast<air::ExecuteOp>(allocOp))
        for (auto a : exec.getOps<memref::AllocOp>())
          orig = a.getOperation();
      Operation *part = newMemref.getDefiningOp();
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(part))
        for (auto a : exec.getOps<memref::AllocOp>())
          part = a.getOperation();
      for (StringRef name : {air::attrs::ChainLock, air::attrs::NoChainLock,
                             air::attrs::CountedLock})
        if (Attribute a = orig->getAttr(name))
          part->setAttr(name, a);
      // A buffer split along its leading dim over a herd's columns
      // (air.memtile_col_base = the herd's first column): each part in its
      // own column's memtile.
      if (auto base = orig->getAttrOfType<IntegerAttr>("air.memtile_col_base"))
        if (memrefDim == 0 && newMemrefShape[0] > 0)
          part->setAttr(
              air::attrs::MemtileCol,
              IntegerAttr::get(IntegerType::get(ctx, 32),
                               base.getInt() + key / newMemrefShape[0]));
    }
    // Create new dealloc ops.
    if (deallocOp) {
      builder.setInsertionPoint(deallocOp);
      if (auto execDeallocOp = dyn_cast_if_present<air::ExecuteOp>(deallocOp)) {
        auto execOp =
            air::ExecuteOp::create(builder, loc, air::AsyncTokenType::get(ctx),
                                   execDeallocOp.getAsyncDependencies());
        Block *async_bb = builder.createBlock(&execOp.getRegion());
        builder.setInsertionPointToStart(async_bb);
        memref::DeallocOp::create(builder, loc, newMemref);
        xilinx::air::ExecuteTerminatorOp::create(builder, loc);
      } else
        memref::DeallocOp::create(builder, loc, newMemref);
      builder.setInsertionPoint(newMemref.getDefiningOp());
    }
    // Mutate air.channel.put/get memref and async token usage.
    for (auto op : chanOpPartitions[key]) {
      auto &[splitInfoDimOnOffsets, splitAffineMap, splitOffset, splitSize,
             splitStride] = opToSplitInfoMap[op];
      int offsetDim = splitInfoDimOnOffsets;
      int memrefOperandOffset =
          dyn_cast_if_present<air::AsyncOpInterface>(op.getOperation())
              .getAsyncDependencies()
              .size() +
          op.getIndices().size();
      auto &memrefOpOper = op->getOpOperand(memrefOperandOffset);
      memrefOpOper.assign(newMemref);
      if (air::getAsyncTokenFromOp(allocOp) &&
          air::getAsyncTokenFromOp(newMemref.getDefiningOp()))
        op->replaceUsesOfWith(
            air::getAsyncTokenFromOp(allocOp),
            air::getAsyncTokenFromOp(newMemref.getDefiningOp()));
      auto mixedOffsets = op.getMixedOffsets();
      auto offsetEntry = mixedOffsets[offsetDim];
      auto offsetVal = dyn_cast_if_present<Value>(offsetEntry);
      Operation *defOp = offsetVal ? offsetVal.getDefiningOp() : nullptr;
      if (getConstantIntValue(offsetEntry)) {
        // Const offset. Reset offset to 0.
        mixedOffsets[offsetDim] = builder.getIndexAttr(0);
        op.setMixedOffsets(mixedOffsets);
      } else if (defOp) {
        // Variadic offset. Reset const operands of apply to 0.
        affine::AffineApplyOp apply =
            dyn_cast_if_present<affine::AffineApplyOp>(defOp);
        air::ExecuteOp exec = dyn_cast_if_present<air::ExecuteOp>(defOp);
        if (exec)
          for (auto &child_op : exec.getChildOps())
            if (auto apply_child_op =
                    dyn_cast_if_present<affine::AffineApplyOp>(child_op))
              apply = apply_child_op;
        if (!apply) {
          defOp->emitOpError("Apply op not found. NYI.");
          return;
        }
        // Any const operands to affine map should have been canonicalized
        // away.
        if (llvm::any_of(apply->getOperands(), [](Value oper) {
              return getConstantIntValue(oper);
            })) {
          defOp->emitOpError("found constant operands to affine map, which "
                             "aren't canonicalized away.");
          return;
        }
        // Set map's expressions to cancel out each key's offset
        auto applyExpr = apply.getMap().getResult(0);
        applyExpr = applyExpr - key;
        apply.setMap(AffineMap::get(apply.getDimOperands().size(),
                                    apply.getSymbolOperands().size(),
                                    applyExpr));
      }

      // Update strides (contiguous, row-major) after memref tiling.
      SmallVector<int> newStrides;
      // One dimensional default stride value.
      if (air::getSizesAsValues(op).size() == 1)
        newStrides.push_back(1);
      else
        newStrides = air::getUpdatedStridesAfterShrinkage(
            air::getTensorShape(memref.getType()), newMemrefShape,
            air::getStridesAsValues(op));
      auto mixedStrides = op.getMixedStrides();
      for (unsigned i = 0; i < mixedStrides.size(); i++)
        mixedStrides[i] = builder.getIndexAttr(newStrides[i]);
      op.setMixedStrides(mixedStrides);

      // Reconnect async dependency of parent scf.for op, if any.
      if (!isAsyncOp(op))
        continue;
      if (!isa<scf::ForOp>(op->getParentOp()))
        continue;
      auto parentForOp = dyn_cast_if_present<scf::ForOp>(op->getParentOp());
      air::push_back_if_unique<scf::ForOp>(mutatedScfForOps, parentForOp);
    }
  }
  // Reconnect async dependency of parent scf.for op, if any.
  air::dependencyTracer depTracer;
  for (auto mutatedScfForOp : mutatedScfForOps) {
    if (failed(depTracer.traceDependencyFromScfForOp(mutatedScfForOp)))
      signalPassFailure();
  }
  if (deallocOp)
    deallocOp->erase();
}

// Infer the dimension to which the join / distribute pattern happens, as basis
// for memref splitting.
std::optional<int> AIRSplitL2MemrefForBufferConstraintPass::getMemrefSplitDim(
    SetVector<air::ChannelInterface> putgets, SmallVector<int> memrefShape) {
  std::optional<int> memrefDim = std::nullopt;
  // The transfer whose offsets memrefDim indexes.
  air::ChannelInterface dimSource;
  if (putgets.size() < 2)
    return std::nullopt;
  for (unsigned i = 0; i < putgets.size() - 1; i++) {
    for (unsigned j = i + 1; j < putgets.size(); j++) {
      air::ChannelInterface ci = putgets[i];
      air::ChannelInterface cj = putgets[j];
      if (air::getOffsetsAsValues(ci).size() !=
          air::getOffsetsAsValues(cj).size())
        continue;
      // Two transfers on the same channel instance go to the same consumer,
      // so the parts of the buffer they read do not mark a split; only
      // transfers on different instances do.
      if (ci.getChanName() == cj.getChanName() && sameChannelInstance(ci, cj))
        continue;
      auto offsetZip = llvm::zip_equal(air::getOffsetsAsValues(ci),
                                       air::getOffsetsAsValues(cj));
      // Operands only count as different when both are constants.
      auto sameUnlessDistinctConsts = [](Value a, Value b) {
        auto ca = getConstantIntValue(a), cb = getConstantIntValue(b);
        return failure(ca && cb && *ca != *cb);
      };
      auto d =
          llvm::find_if(offsetZip, [&](std::tuple<Value, Value> offsetPair) {
            auto [o1, o2] = offsetPair;
            Operation *defO1 = o1.getDefiningOp();
            Operation *defO2 = o2.getDefiningOp();
            return defO1 && defO2 &&
                   !OperationEquivalence::isEquivalentTo(
                       defO1, defO2, sameUnlessDistinctConsts,
                       /*markEquivalent=*/nullptr,
                       OperationEquivalence::IgnoreLocations);
          });
      if (d != offsetZip.end()) {
        memrefDim = std::distance(offsetZip.begin(), d);
        dimSource = ci;
      }
    }
  }
  // No two transfers differ by a constant offset. One op can still cover
  // several channel instances when a loop induction variable is both a
  // channel index and an offset; that offset's dimension is the split one.
  if (!memrefDim) {
    for (air::ChannelInterface c : putgets) {
      SmallVector<Value> indices(c.getIndices());
      for (auto [dim, offset] : llvm::enumerate(air::getOffsetsAsValues(c))) {
        bool isIV = scf::getForInductionVarOwner(offset) ||
                    scf::getParallelForInductionVarOwner(offset);
        if (isIV && llvm::is_contained(indices, offset)) {
          memrefDim = dim;
          dimSource = c;
          break;
        }
      }
      if (memrefDim)
        break;
    }
  }
  // Match offset dims with memref dims.
  if (!memrefDim)
    return std::nullopt;
  return air::getMemrefDimFromOffsetDim(
      *memrefDim, air::getOffsetsAsValues(dimSource),
      air::getStridesAsValues(dimSource), memrefShape);
}

// Get a vector of allocs whose memrefs require splitting; label the single
// split dimension with split factor, split_type and affine_map (if any).
FailureOr<llvm::MapVector<memref::AllocOp, memrefSplitInfoTy>>
AIRSplitL2MemrefForBufferConstraintPass::getTargetMemrefAllocs(
    func::FuncOp func,
    llvm::MapVector<air::ChannelInterface, infoEntryTy> &opToSplitInfoMap) {
  auto ctx = func.getContext();
  SmallVector<memref::AllocOp> allocOps;
  func.walk([&](memref::AllocOp allocOp) {
    if (allocOp->getParentOfType<air::SegmentOp>() &&
        air::isL2(llvm::cast<MemRefType>(allocOp.getMemref().getType()))) {
      allocOps.push_back(allocOp);
    }
  });

  // Condition to split a memref: detected multiple-in-single-out or
  // single-in-multiple-out channel patterns. Such pattern is represented via
  // the memref being accessed by multiple unique channel puts/gets.
  // MapVector, not DenseMap: STEP 3 iterates this and mints a fresh channel
  // name per entry, so a pointer-hashed order would rename channels
  // differently run to run and change the physical shim assignment.
  llvm::MapVector<memref::AllocOp, memrefSplitInfoTy> targetMemrefsToInfoMap;

  // Launch-level endpoint cap state. Each approved split multiplies the
  // post-split endpoint count on the single-channel-side symbol. Track those
  // multipliers across iterations so the cap check sees the cumulative effect
  // (otherwise N allocs sharing one symbol can each pass an isolated check yet
  // collectively overflow the cap).
  // rawLaunchEndpoints[launch][{symRef, isPut}] = distinct launch-level
  //   (sym, indices) endpoint count in the IR before any splits.
  // committedFactor[{launch, symRef}] = cumulative multiplier from approved
  //   splits affecting `symRef` in this launch (defaults to 1).
  llvm::DenseMap<air::LaunchOp,
                 llvm::DenseMap<std::pair<StringRef, unsigned>, unsigned>>
      rawLaunchEndpoints;
  llvm::DenseMap<std::pair<air::LaunchOp, StringRef>, unsigned> committedFactor;
  auto getRawLaunchEndpoints = [&rawLaunchEndpoints](air::LaunchOp launch)
      -> const llvm::DenseMap<std::pair<StringRef, unsigned>, unsigned> & {
    auto cached = rawLaunchEndpoints.find(launch);
    if (cached != rawLaunchEndpoints.end())
      return cached->second;
    // Per (sym, isPut) bucket: collected SmallVector<Value> indices, deduped
    // by SSA identity. Same pattern as `push_back_if_unique` used elsewhere
    // in this file.
    llvm::DenseMap<std::pair<StringRef, unsigned>,
                   SmallVector<SmallVector<Value, 4>, 4>>
        seenIndices;
    launch.walk([&](air::ChannelInterface ci) {
      // Launch-level = not nested in any segment within this launch.
      if (ci->getParentOfType<air::SegmentOp>())
        return WalkResult::advance();
      unsigned isPut = isa<air::ChannelPutOp>(ci.getOperation()) ? 1u : 0u;
      auto key = std::make_pair(ci.getChanName(), isPut);
      SmallVector<Value, 4> idx(ci.getIndices().begin(), ci.getIndices().end());
      auto &bucket = seenIndices[key];
      if (!llvm::is_contained(bucket, idx))
        bucket.push_back(std::move(idx));
      return WalkResult::advance();
    });
    auto &out = rawLaunchEndpoints[launch];
    for (auto &kv : seenIndices)
      out[kv.first] = kv.second.size();
    return out;
  };
  auto effectiveFactor = [&committedFactor](air::LaunchOp launch,
                                            StringRef sym) -> unsigned {
    auto it = committedFactor.find({launch, sym});
    return it == committedFactor.end() ? 1u : it->second;
  };

  // If there is an affine.apply operating on offsets[offsetDim], then
  // log the affine.map.
  auto getAffineMapOnMemrefSplitDim = [](air::ChannelInterface chanOp,
                                         int offsetDim) {
    auto offsetDefOp =
        air::getOffsetsAsValues(chanOp)[offsetDim].getDefiningOp();
    affine::AffineApplyOp apply =
        dyn_cast_if_present<affine::AffineApplyOp>(offsetDefOp);
    if (auto exec = dyn_cast_if_present<air::ExecuteOp>(offsetDefOp))
      for (auto &child_op : exec.getChildOps())
        if (auto apply_child_op =
                dyn_cast_if_present<affine::AffineApplyOp>(child_op))
          apply = apply_child_op;
    return apply;
  };

  auto startedByCores = air::getChannelsStartedByCores(func);
  for (auto allocOp : allocOps) {
    // Opt-out: a `air.no_split` attribute on the alloc (or its enclosing
    // air.execute wrapper) tells the pass to leave this L2 buffer intact. Used
    // by hand-written aggregator patterns (e.g. a per-column output assembler)
    // where splitting would multiply the launch-level shim endpoint count and
    // defeat the aggregation, overflowing the memtile BD limit.
    bool optOut = allocOp->hasAttr(air::attrs::NoSplit);
    if (!optOut)
      if (auto exec = allocOp->getParentOfType<air::ExecuteOp>())
        optOut = exec->hasAttr(air::attrs::NoSplit);
    if (optOut)
      continue;
    // Already placed: this pass exists to distribute buffers that are
    // *implicitly* spread over several memtiles (see the pass description). A
    // buffer carrying an explicit air.memtile_col is assigned to one named
    // memtile, so there is nothing to distribute -- every sub-buffer would
    // belong to the same column, multiplying that memtile's DMA blocks for no
    // gain. Worse, the sub-allocs are created fresh below and do not inherit
    // the attribute, so partitioning silently drops the placement.
    //
    // Test exactly what AIRToAIE honours -- an IntegerAttr on the alloc itself
    // (see allocPinCol) -- so the split decision and the placement decision
    // cannot disagree. A pin that AIRToAIE would ignore must not suppress the
    // split either, or the buffer ends up neither distributed nor placed.
    if (allocOp->getAttrOfType<IntegerAttr>(air::attrs::MemtileCol))
      continue;
    Value memref = allocOp.getMemref();
    if (auto exec = dyn_cast_if_present<air::ExecuteOp>(allocOp->getParentOp()))
      memref = exec->getResult(1);
    // Precondition: partitioning is only defined for a buffer whose entire
    // liveness is channel-mediated. `partitionMemref` rewrites the memref
    // operand of each channel put/get onto a sub-buffer and moves the dealloc;
    // it cannot redistribute any other use (e.g. the buffer captured as an
    // air.herd operand), which has no single owning sub-buffer. Splitting such
    // a buffer would leave that use dangling on the original alloc, which is
    // then erased. Leave the buffer intact if any use escapes the
    // {channel put/get, dealloc} set. air.execute is not IsolatedFromAbove, so
    // an async dealloc is a memref.dealloc directly using the memref (matched
    // below); the wrapping air.execute is never itself a user.
    auto isPartitionableUser = [](Operation *user) {
      return isa<air::ChannelPutOp, air::ChannelGetOp, memref::DeallocOp>(user);
    };
    if (llvm::any_of(memref.getUsers(), [&](Operation *user) {
          return !isPartitionableUser(user);
        }))
      continue;
    // A core adds a run-time offset to a descriptor over the whole buffer.
    if (llvm::any_of(memref.getUsers(), [&](Operation *user) {
          auto chan = dyn_cast<air::ChannelInterface>(user);
          return chan && startedByCores.contains(chan.getChanName());
        }))
      continue;
    // Maps of MM2S and S2MM channels and their sub-channels.
    llvm::MapVector<air::ChannelOp, SmallVector<SmallVector<Value>>>
        MM2SChannels, S2MMChannels;
    for (auto user : memref.getUsers()) {
      if (auto put = dyn_cast_if_present<air::ChannelPutOp>(user)) {
        // Condition 2: accessed by multiple puts with unique names.
        air::push_back_if_unique<SmallVector<Value>>(
            MM2SChannels[air::getChannelDeclarationThroughSymbol(put)],
            put.getIndices());
      } else if (auto get = dyn_cast_if_present<air::ChannelGetOp>(user)) {
        // Condition 3: accessed by multiple gets with unique names.
        air::push_back_if_unique<SmallVector<Value>>(
            S2MMChannels[air::getChannelDeclarationThroughSymbol(get)],
            get.getIndices());
      }
    }
    auto getChanCount =
        [](llvm::MapVector<air::ChannelOp, SmallVector<SmallVector<Value>>>
               Channels) {
          int count = 0;
          for (auto &[chanOp, indicesVec] : Channels) {
            count += indicesVec.size();
          }
          return count;
        };
    // Single-in-single-out. Skip.
    if (getChanCount(MM2SChannels) <= 1 && getChanCount(S2MMChannels) <= 1)
      continue;
    // Multiple-in-multiple-out (MIMO).
    if (getChanCount(MM2SChannels) > 1 && getChanCount(S2MMChannels) > 1) {
      // MIMO with different number of actors on each side. Skip.
      if (getChanCount(MM2SChannels) != getChanCount(S2MMChannels))
        continue;
    }

    // A channel ending at a core's stream port names that port; its far end
    // is not split away from it.
    auto hasCoreStreamChannel = [](auto &channels) {
      return llvm::any_of(channels, [](auto &entry) {
        return entry.first.getChannelType() == "npu_core_stream";
      });
    };
    if (hasCoreStreamChannel(MM2SChannels) ||
        hasCoreStreamChannel(S2MMChannels))
      continue;

    // Get tiling factor.
    int tilingFactor =
        std::max(getChanCount(MM2SChannels), getChanCount(S2MMChannels));

    // Single-channel side: check if all endpoints of this channel are
    // splittable. An endpoint is not splittable if operating on an air.herd.
    auto isSplittingChannelGetsOnHerd = [&MM2SChannels]() {
      return llvm::any_of(
          MM2SChannels,
          [](std::pair<air::ChannelOp, SmallVector<SmallVector<Value>>>
                 mapEntry) {
            return llvm::any_of(
                air::getChannelEnds(mapEntry.first, /*puts=*/false),
                [](Operation *ci) {
                  return ci->getParentOfType<air::HerdOp>();
                });
          });
    };
    auto isSplittingChannelPutsOnHerd = [&S2MMChannels]() {
      return llvm::any_of(
          S2MMChannels,
          [](std::pair<air::ChannelOp, SmallVector<SmallVector<Value>>>
                 mapEntry) {
            return llvm::any_of(
                air::getChannelEnds(mapEntry.first, /*puts=*/true),
                [](Operation *ci) {
                  return ci->getParentOfType<air::HerdOp>();
                });
          });
    };
    if (getChanCount(MM2SChannels) == 1)
      if (isSplittingChannelGetsOnHerd())
        continue;
    if (getChanCount(S2MMChannels) == 1)
      if (isSplittingChannelPutsOnHerd())
        continue;

    // Launch-level endpoint cap. Splitting tiles the single-channel side from
    // 1 → tilingFactor instances per memref. When that channel has any
    // launch-level put/get ops (here: ChannelInterface ops directly under
    // air.launch, i.e. not nested in any air.segment — the structural proxy
    // used in `getRawLaunchEndpoints`), tiling multiplies the per-launch
    // endpoint count for that direction. Skip the split when doing so would
    // push the total past the user-supplied cap. The cap expresses the
    // AIR-level budget for launch-scope channels in one launch; backends map
    // it to their own resource (e.g. shim DMAs for AIE).
    // Track commit (a few lines below) so cumulative splits across allocs
    // sharing one channel symbol are accounted for.
    StringRef pendingCommitSym;
    air::LaunchOp pendingCommitLaunch;
    unsigned pendingCommitFactor = 1;
    if (clMaxLaunchChannelsMM2S != 0 || clMaxLaunchChannelsS2MM != 0) {
      auto launch = allocOp->getParentOfType<air::LaunchOp>();
      air::ChannelOp singleChan = nullptr;
      // Single side of the memref → opposite side is what appears on the
      // channel's launch-level endpoints:
      //   memref S2MM (gets-into-memref) single → channel puts at launch
      //                                            → launch MM2S direction
      //   memref MM2S (puts-from-memref) single → channel gets at launch
      //                                            → launch S2MM direction
      bool launchDirIsMM2S = false;
      if (getChanCount(MM2SChannels) > 1 && getChanCount(S2MMChannels) == 1) {
        singleChan = S2MMChannels.begin()->first;
        launchDirIsMM2S = true;
      } else if (getChanCount(S2MMChannels) > 1 &&
                 getChanCount(MM2SChannels) == 1) {
        singleChan = MM2SChannels.begin()->first;
        launchDirIsMM2S = false;
      }
      unsigned cap =
          launchDirIsMM2S ? clMaxLaunchChannelsMM2S : clMaxLaunchChannelsS2MM;
      if (launch && singleChan && cap != 0) {
        StringRef singleSym = singleChan.getSymName();
        unsigned launchDirKey = launchDirIsMM2S ? 1u : 0u;
        const auto &rawEndpoints = getRawLaunchEndpoints(launch);
        auto thisRawIt = rawEndpoints.find({singleSym, launchDirKey});
        unsigned thisRaw =
            thisRawIt == rawEndpoints.end() ? 0u : thisRawIt->second;
        // If the single-channel side has no launch-level ops, splitting it
        // is free at the launch level (e.g. memtile↔compute only). Allow.
        if (thisRaw > 0) {
          unsigned currentTotal = 0;
          for (auto &kv : rawEndpoints)
            if (kv.first.second == launchDirKey)
              currentTotal +=
                  kv.second * effectiveFactor(launch, kv.first.first);
          unsigned currFactor = effectiveFactor(launch, singleSym);
          // Splitting a memref reshapes its single-side channel symbol once;
          // multiple allocs sharing that symbol are tiled in lockstep, so the
          // symbol's effective multiplier is max(currFactor, tilingFactor),
          // not a product. Only the delta over what's already committed adds
          // to the launch-level endpoint count.
          unsigned newFactor = std::max(currFactor, (unsigned)tilingFactor);
          unsigned hypTotal = currentTotal + thisRaw * (newFactor - currFactor);
          if (hypTotal > cap) {
            allocOp->emitRemark("air-split-l2-memref: skipping split (factor=")
                << tilingFactor << ") on L2 alloc via channel @" << singleSym
                << " to avoid pushing launch "
                << (launchDirIsMM2S ? "MM2S" : "S2MM")
                << " endpoint count from " << currentTotal << " to " << hypTotal
                << " (cap=" << cap << ")";
            continue;
          }
          // Plan commit; finalize once the alloc is recorded in the split
          // plan below.
          pendingCommitLaunch = launch;
          pendingCommitSym = singleSym;
          pendingCommitFactor = newFactor;
        }
      }
    }

    llvm::MapVector<int, SmallVector<infoEntryTy>> infoEntryMap;
    std::optional<int> splitDimOffset = std::nullopt;
    std::optional<int> splitDimSize = std::nullopt;
    std::optional<int> splitDimStrideFactor = std::nullopt;
    std::optional<int> splitDim = std::nullopt;

    // Get all puts and/or gets, whichever direction has multiple operators.
    SetVector<air::ChannelInterface> putgets;
    if (getChanCount(MM2SChannels) > 1) {
      for (auto &[chanOp, __] : MM2SChannels)
        for (auto put : air::getChannelPutOpThroughSymbol(chanOp))
          putgets.insert(put);
    }
    if (getChanCount(S2MMChannels) > 1) {
      for (auto &[chanOp, __] : S2MMChannels)
        for (auto get : air::getChannelGetOpThroughSymbol(chanOp))
          putgets.insert(get);
    }
    // A time-multiplexed channel also carries other buffers' transfers.
    // Their offsets and strides refer to those buffers, so only this
    // buffer's transfers are used to choose its split.
    putgets.remove_if(
        [&](air::ChannelInterface ci) { return ci.getMemref() != memref; });

    splitDim =
        getMemrefSplitDim(putgets, air::getTensorShape(memref.getType()));
    if (!splitDim) {
      allocOp->emitWarning(
          "memref splitting analysis failed to get the split dimension.");
      continue;
    }

    // Methods to get root offset/size/stride from air.channel's operands, where
    // root is either a constant, or a loop's induction variable.
    auto getRootOffset = [&](Value offsetVal) {
      std::optional<int> rootOffset = std::nullopt;
      if (auto constOffset = getConstantIntValue(offsetVal))
        rootOffset = *constOffset;
      else if (auto forOp = getScfForFromVal(offsetVal))
        rootOffset = *getConstantIntValue(forOp.getLowerBound());
      return rootOffset;
    };
    auto getRootSize = [&](Value offsetVal, Value sizeVal) {
      std::optional<int> rootSize = std::nullopt;
      if (auto forOp = getScfForFromVal(offsetVal)) {
        if (auto trip_count = air::getStaticScfForTripCountAsInt(forOp))
          rootSize = *getConstantIntValue(sizeVal) * (*trip_count);
        else
          forOp->emitOpError("has dynamic loop bound. NYI.");
      }
      return rootSize;
    };
    auto getRootStrideFactor = [&](Value offsetVal, Value strideVal) {
      std::optional<int> rootStrideFactor = std::nullopt;
      if (auto forOp = getScfForFromVal(offsetVal))
        rootStrideFactor = *getConstantIntValue(forOp.getStep());
      return rootStrideFactor;
    };
    // How many slices of the split dimension one trip of the enclosing
    // scf.for advances the offset by. The loop's step is not that number: the
    // offset is usually an affine.apply, either scaling the induction
    // variable (`s0 * 4` over a unit-step loop) or folding it in beside a herd
    // coordinate (`s0 * 8 + s1` over a loop that steps by the tile height).
    // How far the split-dim offset moves per trip of its scf.for: the trip's
    // coefficient in the offset's affine map, the IV written as
    // lb + step * trip. std::nullopt when the IV does not reach the map
    // directly or the map is not linear in the trip, and the walk is then not
    // treated as contiguous.
    auto getSplitDimAdvancePerTrip =
        [&](air::ChannelInterface ci, int offsetDim) -> std::optional<int64_t> {
      auto forOp = getScfForFromVal(air::getOffsetsAsValues(ci)[offsetDim]);
      if (!forOp)
        return std::nullopt;
      auto step = getConstantIntValue(forOp.getStep());
      if (!step)
        return std::nullopt;
      auto apply = getAffineMapOnMemrefSplitDim(ci, offsetDim);
      if (!apply)
        return *step; // The offset is the induction variable itself.
      Value iv = forOp.getInductionVar();
      if (!llvm::is_contained(apply.getMapOperands(), iv))
        return std::nullopt;
      if (auto coefficient = air::getAffineApplyCoefficient(apply, iv))
        return *coefficient * *step;
      // Not linear in the IV, but maybe in the trip: `iv floordiv 4` over a
      // step-4 loop advances one slice a trip. Write the IV as lb + step * trip
      // and read the trip's coefficient.
      auto lb = getConstantIntValue(forOp.getLowerBound());
      if (!lb)
        return std::nullopt;
      AffineMap map = apply.getAffineMap();
      MLIRContext *mapCtx = map.getContext();
      unsigned numDims = map.getNumDims();
      SmallVector<AffineExpr> dims, syms;
      for (auto [pos, operand] : llvm::enumerate(apply.getMapOperands())) {
        AffineExpr e = pos < numDims
                           ? getAffineDimExpr(pos, mapCtx)
                           : getAffineSymbolExpr(pos - numDims, mapCtx);
        if (operand == iv)
          e = e * *step + *lb;
        (pos < numDims ? dims : syms).push_back(e);
      }
      map = simplifyAffineMap(
          map.replaceDimsAndSymbols(dims, syms, numDims, map.getNumSymbols()));
      std::vector<SmallVector<int64_t, 8>> flat;
      if (map.getNumResults() != 1 ||
          failed(getFlattenedAffineExprs(map, &flat)) ||
          flat[0].size() != map.getNumInputs() + 1)
        return std::nullopt;
      int64_t perTrip = 0;
      for (auto [pos, operand] : llvm::enumerate(apply.getMapOperands()))
        if (operand == iv)
          perTrip += flat[0][pos];
      return perTrip;
    };

    for (unsigned i = 0; i < putgets.size(); i++) {
      // Infer the size at splitDim for both overlapping and non-overlapping
      // access pattern.
      air::ChannelInterface ci = putgets[i];
      auto offsetDimOpt =
          air::getOffsetDimFromMemrefDim(*splitDim, air::getStridesAsValues(ci),
                                         air::getTensorShape(memref.getType()));
      // A transfer with no dimension for the split one, such as one on another
      // buffer multiplexed onto this channel, says nothing about how this
      // buffer splits.
      if (!offsetDimOpt)
        continue;
      // Infer offset at splitDim.
      if (auto rootOffset =
              getRootOffset(air::getOffsetsAsValues(ci)[*offsetDimOpt]))
        splitDimOffset = *rootOffset;
      // Infer size at splitDim.
      if (auto rootSize =
              getRootSize(air::getOffsetsAsValues(ci)[*offsetDimOpt],
                          air::getSizesAsValues(ci)[*offsetDimOpt]))
        splitDimSize = *rootSize;
      // Infer stride (factor) at splitDim. If the root comes from an scf.for
      // loop, and if the loop has non-unit step size, then that multiplier
      // should be applied to other split channe put/get ops.
      // Note: 1d access pattern is disabled (leads to inserting stride!=1
      // dimension at inner-most dimension).
      auto rootStrideFactor =
          getRootStrideFactor(air::getOffsetsAsValues(ci)[*offsetDimOpt],
                              air::getStridesAsValues(ci)[*offsetDimOpt]);
      // ... unless the loop is strip-mining a contiguous run rather than
      // distributing: when each trip advances by exactly the slices it takes,
      // the trips abut and the split dimension is already contiguous. Spread
      // it anyway and the L3 side gathers every step-th slice while the loop
      // bound is rewritten as if a trip took one slice, so the partition ends
      // up holding the wrong rows -- the bf16 GEMV at herd_m=8, m_input=4 got
      // 3 of every 4 outputs wrong that way. Only the step, not the advance,
      // distinguishes the two, and a strip-mining loop written as
      // `for j in range(0, tile_m, m_input)` carries the tile height in its
      // step while one written as `for jj in range(tile_m / m_input)` carries
      // it in an affine.apply -- the same access pattern, so neither may
      // decide this on its own.
      auto advance = getSplitDimAdvancePerTrip(ci, *offsetDimOpt);
      auto accessSize =
          getConstantIntValue(air::getSizesAsValues(ci)[*offsetDimOpt]);
      bool contiguousWalk = advance && accessSize && *advance == *accessSize;
      if (rootStrideFactor && air::getOffsetsAsValues(ci).size() > 1 &&
          !contiguousWalk) {
        splitDimStrideFactor = *rootStrideFactor;
        // Cancel out the non-unit step size on the for loop, to get contiguous
        // access pattern on memrefs after split.
        if (auto forOp =
                getScfForFromVal(air::getOffsetsAsValues(ci)[*offsetDimOpt])) {
          forOp->setAttr("mutate_step_size_to",
                         IntegerAttr::get(IntegerType::get(ctx, 32), 1));
        }
      }
      AffineMap applyMap;
      auto apply = getAffineMapOnMemrefSplitDim(ci, *offsetDimOpt);
      if (apply)
        applyMap = apply.getAffineMap();

      infoEntryTy newEntry = {*offsetDimOpt, applyMap, splitDimOffset,
                              splitDimSize, splitDimStrideFactor};
      infoEntryMap[*splitDim].push_back(newEntry);
      opToSplitInfoMap[putgets[i]] = newEntry;
    }

    // Get output map.
    if (getChanCount(MM2SChannels) > 1 && getChanCount(S2MMChannels) > 1) {
      targetMemrefsToInfoMap[allocOp] = {"MM2SAndS2MMChannels", tilingFactor,
                                         infoEntryMap};
    } else {
      if (getChanCount(MM2SChannels) > 1) {
        targetMemrefsToInfoMap[allocOp] = {"MM2SChannels", tilingFactor,
                                           infoEntryMap};
      } else {
        targetMemrefsToInfoMap[allocOp] = {"S2MMChannels", tilingFactor,
                                           infoEntryMap};
      }
    }
    // Commit the planned cap multiplier now that this alloc is recorded.
    if (pendingCommitLaunch)
      committedFactor[{pendingCommitLaunch, pendingCommitSym}] =
          pendingCommitFactor;
  }
  return targetMemrefsToInfoMap;
}

// Check if each L2 memref shall violate buffer hardware constraint, and if so,
// attempt to split it (in columns, per NPU device layout).
// A module pass, though it splits one function at a time: splitting adds
// air.channel symbols to the module, which a pass run on several functions at
// once would do concurrently.
void AIRSplitL2MemrefForBufferConstraintPass::runOnOperation() {
  SmallVector<func::FuncOp> funcs(getOperation().getOps<func::FuncOp>());
  for (func::FuncOp func : funcs)
    runOnFunction(func);
}

void AIRSplitL2MemrefForBufferConstraintPass::runOnFunction(func::FuncOp func) {
  SmallVector<air::HerdOp> herds;
  auto ctx = &getContext();

  // Helper lambda to compute tile count in a segment.
  auto getTileCountInSegment = [](air::SegmentOp seg) {
    DenseMap<StringRef, uint64_t>
        herdNumTiles; // Herds with the same name are assumed to be different
                      // time phases of the same physical herd.
    unsigned tileCount = 0;
    seg.walk([&](air::HerdOp h) {
      if (!h.getSymName()) {
        tileCount += h.getNumCols() * h.getNumRows();
        return;
      }
      StringRef herdSym = *h.getSymName();
      herdNumTiles[herdSym] =
          herdNumTiles.count(herdSym)
              ? std::max(herdNumTiles[herdSym], h.getNumCols() * h.getNumRows())
              : h.getNumCols() * h.getNumRows();
    });
    for (const auto &[herdSym, count] : herdNumTiles)
      tileCount += count;
    return tileCount;
  };

  // First, identify which segments actually need splitting based on tile count.
  // Only process allocOps from segments that exceed the tile threshold.
  // This ensures each launch/segment is processed independently.
  llvm::DenseSet<air::SegmentOp> segmentsNeedingSplit;
  func.walk([&](air::SegmentOp seg) {
    if (getTileCountInSegment(seg) > clNumTilesPerL2Tile) {
      segmentsNeedingSplit.insert(seg);
    }
  });

  // If no segment needs splitting, exit early.
  if (segmentsNeedingSplit.empty())
    return;

  // Collect only allocOps from segments that need splitting.
  SmallVector<memref::AllocOp> allocOps;
  func.walk([&](memref::AllocOp allocOp) {
    auto parentSeg = allocOp->getParentOfType<air::SegmentOp>();
    if (parentSeg && segmentsNeedingSplit.contains(parentSeg) &&
        air::isL2(llvm::cast<MemRefType>(allocOp.getMemref().getType()))) {
      allocOps.push_back(allocOp);
    }
  });

  // If no target allocOps found, exit early.
  if (allocOps.empty())
    return;

  // STEP 1: Unroll scf.parallels only in segments that need splitting
  SmallVector<scf::ParallelOp> parOps;
  func.walk([&](scf::ParallelOp parOp) {
    auto parentSeg = parOp->getParentOfType<air::SegmentOp>();
    if (parentSeg && segmentsNeedingSplit.contains(parentSeg)) {
      parOps.push_back(parOp);
    }
  });

  llvm::SetVector<Operation *> erased;
  llvm::DenseMap<Operation *, SmallVector<Operation *>> partialUnrollMap;
  for (auto par : parOps) {
    IRRewriter rewriter(ctx);
    IRMapping remap, waitAllRemap;
    rewriter.setInsertionPoint(par);
    if (par.getNumLoops() > 1) {
      // NOTE: Splitting along the first dimension of scf.parallel only.
      if (failed(air::unrollScfParallelOnDims(rewriter, par, remap, {0},
                                              partialUnrollMap)))
        signalPassFailure();
    } else {
      if (failed(
              air::unrollScfParallel(rewriter, par, remap, partialUnrollMap)))
        signalPassFailure();
      if (air::isAsyncOp(par)) {
        rewriter.setInsertionPoint(par);
        auto waitAll =
            air::replaceAsyncOpWithWaitAll(rewriter, waitAllRemap, par, false);
        air::getAsyncTokenFromOp(par).replaceAllUsesWith(
            waitAll.getAsyncToken());
        rewriter.eraseOp(par);
      }
    }
  }

  // Fold affine maps and constants after loop unrolling.
  RewritePatternSet cano_affine_map_patterns(ctx);
  mlir::affine::AffineApplyOp::getCanonicalizationPatterns(
      cano_affine_map_patterns, ctx);
  air::ExecuteOp::getCanonicalizationPatterns(cano_affine_map_patterns, ctx);
  (void)applyPatternsGreedily(func, std::move(cano_affine_map_patterns));

  // STEP 2: Map between the target memref alloc ops and all column-wise tiling
  // factors per alloc.
  llvm::MapVector<air::ChannelInterface, infoEntryTy> opToSplitInfoMap;
  auto targetMemrefsToInfoMap = getTargetMemrefAllocs(func, opToSplitInfoMap);
  if (failed(targetMemrefsToInfoMap))
    return;

  // Look up or create a new air.channel name.
  std::map<std::string, std::string> chanNameMap;
  auto lookUpOrCreateChanName = [&](std::string chanName, ModuleOp module) {
    if (chanNameMap.count(chanName))
      return chanNameMap[chanName];
    else {
      auto newChanName = air::createChannelName(module);
      chanNameMap[chanName] = newChanName;
      return newChanName;
    }
  };

  // STEP 3: Tile the side accessed by a single air.channel.
  IRRewriter rewriter(ctx);
  for (auto &[allocOp, splitInfo] : *targetMemrefsToInfoMap) {
    auto &[splitType, splitFactor, infoEntryMap] = splitInfo;
    auto &[splitDim, infoEntryVec] =
        infoEntryMap.front(); // TODO: assuming only one dimension is subject to
                              // splitting for now.
    int targetColTilingFactor = splitFactor;
    allocOp->setAttr("split",
                     mlir::IntegerAttr::get(mlir::IntegerType::get(ctx, 32),
                                            targetColTilingFactor));
    Value memref = isa<air::ExecuteOp>(allocOp->getParentOp())
                       ? allocOp->getParentOp()->getResult(1)
                       : dyn_cast_if_present<Value>(allocOp.getMemref());
    for (auto user : memref.getUsers()) {
      if (!isa<air::ChannelInterface>(user))
        continue;
      // Multiple-channel side. Skip.
      if (isa<air::ChannelPutOp>(user) &&
          (splitType == "MM2SChannels" || splitType == "MM2SAndS2MMChannels"))
        continue;
      if (isa<air::ChannelGetOp>(user) &&
          (splitType == "S2MMChannels" || splitType == "MM2SAndS2MMChannels"))
        continue;

      // Single-channel side found. Perform tiling on put/get ops operating on
      // the channel.
      auto chanUserOp = dyn_cast_if_present<air::ChannelInterface>(user);
      auto loc = chanUserOp->getLoc();
      auto ctx = chanUserOp->getContext();

      // Creating a new unique channel for tiling.
      Operation *o =
          &chanUserOp->getParentOfType<ModuleOp>().getBody()->front();
      while (dyn_cast_or_null<air::ChannelOp>(o))
        o = o->getNextNode();
      rewriter.setInsertionPoint(o);
      auto cname =
          lookUpOrCreateChanName(chanUserOp.getChanName().str(),
                                 chanUserOp->getParentOfType<ModuleOp>());
      air::ChannelOp new_chan;
      auto new_chan_op = mlir::SymbolTable::lookupSymbolIn(
          chanUserOp->getParentOfType<ModuleOp>(), cname);
      if (new_chan_op) {
        new_chan = dyn_cast_if_present<air::ChannelOp>(new_chan_op);
      } else {
        // Get original channel shape and prepend split dimension
        auto origChanOp = air::getChannelDeclarationThroughSymbol(chanUserOp);
        SmallVector<int64_t> channel_sizes;
        channel_sizes.push_back(targetColTilingFactor); // New split dimension

        // Check if original had indices (non-scalar usage)
        if (!chanUserOp.getIndices().empty()) {
          // Preserve original index dimensions
          ArrayAttr origSizeAttr = origChanOp.getSize();
          for (auto sizeAttr : origSizeAttr) {
            channel_sizes.push_back(cast<IntegerAttr>(sizeAttr).getInt());
          }
          // If somehow no size attr but had indices, add 1s
          if (origSizeAttr.empty()) {
            for (unsigned i = 0; i < chanUserOp.getIndices().size(); i++)
              channel_sizes.push_back(1);
          }
        } else {
          // Scalar channel (no indices used), just add one more dimension
          channel_sizes.push_back(1);
        }
        new_chan = air::ChannelOp::create(
            rewriter, loc, cname, rewriter.getI64ArrayAttr(channel_sizes),
            origChanOp.getChannelType());
      }

      // Perform tiling on these channel put/get ops which are using the memref.
      auto memrefShape = air::getTensorShape(memref.getType());
      int dim = splitDim;
      auto offsetDimOpt = air::getOffsetDimFromMemrefDim(
          dim, air::getStridesAsValues(chanUserOp), memrefShape);
      int offsetDim = offsetDimOpt ? *offsetDimOpt : dim;
      // Update split dimension index on offsets
      for (auto &[splitInfoDimOnOffsets, splitAffineMap, splitOffset, splitSize,
                  splitStride] : infoEntryVec)
        splitInfoDimOnOffsets = offsetDim;
      auto newWaitAll = tileChannelOpByFactor(
          chanUserOp, targetColTilingFactor, memrefShape[dim], infoEntryVec,
          opToSplitInfoMap, new_chan, loc, ctx);
      if (failed(newWaitAll))
        return;
      rewriter.replaceAllUsesWith(air::getAsyncTokenFromOp(chanUserOp),
                                  *newWaitAll);

      // Now that one side of those channels are tiled, perform tiling on the
      // other side, too. On a time-multiplexed channel, only the op paired
      // with this one is tiled.
      auto theOtherChanOps = multiplexedCounterpart(
          chanUserOp, air::getTheOtherChannelOpThroughSymbol(chanUserOp),
          erased);

      // Process each channel op on the other side
      for (auto &theOtherChanOp : theOtherChanOps) {
        // Account for cases where rank reduction results from at least
        // of the dimensions being equal to one.
        SmallVector<Value> wraps = air::getSizesAsValues(theOtherChanOp);
        SmallVector<Value> offsets = air::getOffsetsAsValues(theOtherChanOp);
        SmallVector<Value> strides = air::getStridesAsValues(theOtherChanOp);
        if (wraps.empty()) {
          // Populate default wraps, if wraps is an empty vector.
          rewriter.setInsertionPoint(theOtherChanOp);
          air::populateDefaultWrapsAndStrides(
              rewriter, theOtherChanOp.getMemref(), offsets, wraps, strides);
        }

        // Bump up the offset, wrap and stride list to match both sides.
        SmallVector<Value> refSizes = air::getSizesAsValues(chanUserOp);
        SmallVector<Value> refOffsets = air::getOffsetsAsValues(chanUserOp);
        SmallVector<Value> refStrides = air::getStridesAsValues(chanUserOp);
        if (refSizes.empty())
          air::populateDefaultWrapsAndStrides(rewriter, chanUserOp.getMemref(),
                                              refOffsets, refSizes, refStrides);
        SmallVector<int> newSizes, newStrides;
        rewriter.setInsertionPoint(theOtherChanOp);
        auto zeroIdx = arith::ConstantIndexOp::create(rewriter, loc, 0);
        auto oneIdx = arith::ConstantIndexOp::create(rewriter, loc, 1);
        if (wraps.size() < refSizes.size()) {
          int currIdx = offsets.size() - 1;
          for (int i = refSizes.size() - 1; i >= 0; i--) {
            // Ref size one. Insert a size-one dimension.
            if (*getConstantIntValue(refSizes[i]) == 1) {
              offsets.insert(offsets.begin() + currIdx, zeroIdx);
              wraps.insert(wraps.begin() + currIdx, oneIdx);
              auto currStride = *getConstantIntValue(strides[currIdx]);
              strides.insert(
                  strides.begin() + currIdx,
                  arith::ConstantIndexOp::create(rewriter, loc, currStride));
              continue;
            }
            // Ref size equals curr size. Continue.
            if (*getConstantIntValue(wraps[currIdx]) ==
                *getConstantIntValue(refSizes[i])) {
              currIdx = currIdx == 0 ? 0 : currIdx - 1;
              continue;
            }
            if (*getConstantIntValue(wraps[currIdx]) %
                *getConstantIntValue(refSizes[i]))
              break; // encountered size not divisible
            // Ref size neq curr size. Tile curr dimension.
            int factor = *getConstantIntValue(wraps[currIdx]) /
                         *getConstantIntValue(refSizes[i]);
            offsets.insert(offsets.begin() + currIdx, zeroIdx);
            auto newWrapVal =
                arith::ConstantIndexOp::create(rewriter, loc, factor);
            wraps.insert(wraps.begin() + currIdx, newWrapVal);
            auto newStrideVal = arith::ConstantIndexOp::create(
                rewriter, loc,
                *getConstantIntValue(refSizes[i]) *
                    *getConstantIntValue(strides[currIdx]));
            strides.insert(strides.begin() + currIdx, newStrideVal);
            wraps[currIdx + 1] = arith::ConstantIndexOp::create(
                rewriter, loc, *getConstantIntValue(refSizes[i]));
          }
        }
        air::ChannelInterface updatedChanOp = theOtherChanOp;
        if (auto put = dyn_cast_if_present<air::ChannelPutOp>(
                theOtherChanOp.getOperation())) {
          auto attrs = put->getDiscardableAttrDictionary();
          erased.insert(put);
          auto newPut = air::ChannelPutOp::create(
              rewriter, loc, put.getResultTypes(), put.getAsyncDependencies(),
              put.getChanName(), put.getIndices(), put.getMemref(), offsets,
              wraps, strides,
              /*pad_before=*/nullptr, /*pad_after=*/nullptr);
          newPut->setAttrs(attrs);
          air::copyPaddingAttributes(put, newPut);
          rewriter.replaceAllUsesWith(put->getResults(), newPut->getResults());
          updatedChanOp = newPut;
        } else if (auto get = dyn_cast_if_present<air::ChannelGetOp>(
                       theOtherChanOp.getOperation())) {
          auto attrs = get->getDiscardableAttrDictionary();
          erased.insert(get);
          auto newGet = air::ChannelGetOp::create(
              rewriter, loc, get.getResultTypes(), get.getAsyncDependencies(),
              get.getChanName(), get.getIndices(), get.getMemref(), offsets,
              wraps, strides,
              /*pad_before=*/nullptr, /*pad_after=*/nullptr);
          newGet->setAttrs(attrs);
          air::copyPaddingAttributes(get, newGet);
          rewriter.replaceAllUsesWith(get->getResults(), newGet->getResults());
          updatedChanOp = newGet;
        }

        auto newWaitAll1 = tileChannelOpByFactor(
            updatedChanOp, targetColTilingFactor,
            *getConstantIntValue(wraps[offsetDim]), infoEntryVec,
            opToSplitInfoMap, new_chan, loc, ctx);

        if (failed(newWaitAll1))
          return;

        // Update dependency.
        rewriter.replaceAllUsesWith(air::getAsyncTokenFromOp(updatedChanOp),
                                    *newWaitAll1);
        erased.insert(updatedChanOp);
      }
      erased.insert(chanUserOp);
    }
  }

  // STEP 4: Unroll all remaining scf.parallels only in segments that need
  // splitting.
  parOps.clear();
  func.walk([&](scf::ParallelOp parOp) {
    auto parentSeg = parOp->getParentOfType<air::SegmentOp>();
    if (parentSeg && segmentsNeedingSplit.contains(parentSeg)) {
      parOps.push_back(parOp);
    }
  });
  llvm::DenseMap<Operation *, SmallVector<Operation *>> parUnrollMap;
  for (auto par : parOps) {
    IRRewriter rewriter(ctx);
    IRMapping remap;
    rewriter.setInsertionPoint(par);
    if (failed(air::unrollScfParallel(rewriter, par, remap, parUnrollMap)))
      signalPassFailure();
    erased.insert(par);
  }
  // Update map after loop unrolling. (The unrolled copies' entries are added
  // after the loop: adding them while iterating would grow the map under its
  // own iterator.)
  SmallVector<std::pair<air::ChannelInterface, infoEntryTy>> unrolledEntries;
  for (auto &[oldOp, splitInfo] : opToSplitInfoMap) {
    Operation *o = oldOp;
    infoEntryTy info = splitInfo;
    auto unrollMapEntry =
        llvm::find_if(parUnrollMap, [o](const auto &mapEntry) {
          return mapEntry.first->isAncestor(o);
        });
    if (unrollMapEntry == parUnrollMap.end())
      continue;
    for (auto newOpAncestor : unrollMapEntry->second)
      newOpAncestor->walk(
          [&unrolledEntries, info](air::ChannelInterface newOp) {
            unrolledEntries.push_back({newOp, info});
          });
  }
  for (auto &[newOp, info] : unrolledEntries)
    opToSplitInfoMap[newOp] = info;

  auto context = &getContext();
  RewritePatternSet canoPatterns(context);
  // Fold constants.
  mlir::arith::ConstantIndexOp::getCanonicalizationPatterns(canoPatterns,
                                                            context);
  air::ExecuteOp::getCanonicalizationPatterns(canoPatterns, context);
  (void)applyPatternsGreedily(func, std::move(canoPatterns));

  // STEP 5: Split memrefs; mutate all uses of the original memref into the
  // split ones.
  allocOps.clear();
  func.walk([&](memref::AllocOp allocOp) {
    if (allocOp->hasAttr("split")) {
      allocOps.push_back(allocOp);
    }
  });
  for (auto allocOp : allocOps) {
    auto splitInfo = (*targetMemrefsToInfoMap)[allocOp];
    auto &[splitType, splitFactor, infoEntryMap] = splitInfo;
    auto &[splitDim, infoEntryVec] =
        infoEntryMap.front(); // TODO: assuming only one dimension is subject to
                              // splitting for now.
    Value memref = isa<air::ExecuteOp>(allocOp->getParentOp())
                       ? allocOp->getParentOp()->getResult(1)
                       : dyn_cast_if_present<Value>(allocOp.getMemref());
    SmallVector<air::ChannelPutOp> puts;
    SmallVector<air::ChannelGetOp> gets;
    for (auto user : memref.getUsers()) {
      if (auto put = dyn_cast_if_present<air::ChannelPutOp>(user))
        puts.push_back(put);
      else if (auto get = dyn_cast_if_present<air::ChannelGetOp>(user))
        gets.push_back(get);
    }
    int dim = splitDim;
    partitionMemref(puts, gets, dim, allocOp, opToSplitInfoMap);
  }
  for (auto allocOp : allocOps) {
    if (auto execOp =
            dyn_cast_if_present<air::ExecuteOp>(allocOp->getParentOp())) {
      erased.insert(execOp);
    } else {
      erased.insert(allocOp);
    }
  }

  IRMapping waitAllRemap;
  for (auto e : erased) {
    // Replace all remaining uses of erased op's token with a new wait_all.
    if (air::isAsyncOp(e)) {
      rewriter.setInsertionPoint(e);
      auto waitAll =
          air::replaceAsyncOpWithWaitAll(rewriter, waitAllRemap, e, false);
      rewriter.replaceAllUsesWith(air::getAsyncTokenFromOp(e),
                                  waitAll.getAsyncToken());
    }
  }
  for (auto e : erased)
    rewriter.eraseOp(e);
  // Mutate the for loops to get contiguous access pattern on memrefs.
  func.walk([&](scf::ForOp forOp) {
    if (forOp->hasAttr("mutate_step_size_to")) {
      rewriter.setInsertionPoint(forOp);
      int newStep =
          forOp->getAttrOfType<IntegerAttr>("mutate_step_size_to").getInt();
      int oldStep = *getConstantIntValue(forOp.getStep());
      forOp.setStep(
          arith::ConstantIndexOp::create(rewriter, forOp->getLoc(), newStep));
      forOp.setUpperBound(arith::ConstantIndexOp::create(
          rewriter, forOp->getLoc(),
          *getConstantIntValue(forOp.getUpperBound()) / oldStep));
      forOp->removeAttr("mutate_step_size_to");
    }
  });

  air::renumberMemcpyIfOps(&func.getBody());
}

// Experimental pattern to override the memory space of `memref.alloc`
// operations when they appear inside a specified parent scope (e.g. herd,
// segment).
struct OverrideMemorySpacePattern : public OpRewritePattern<memref::AllocOp> {
  OverrideMemorySpacePattern(MLIRContext *ctx, StringRef scope, int memSpace)
      : OpRewritePattern<memref::AllocOp>(ctx), clScope(scope),
        clMemorySpace(memSpace) {}

  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &rewriter) const override {
    Operation *parent = nullptr;

    // Scope matching is exclusive: each scope only matches allocs at that
    // level of the AIR hierarchy, not allocs nested in deeper scopes.
    // This allows assigning different memory spaces at different levels
    // (e.g., L1 for herd, L2 for segment) via sequential pass invocations.
    if (clScope == "herd") {
      parent = alloc->getParentOfType<air::HerdOp>();
    } else if (clScope == "segment") {
      parent = alloc->getParentOfType<air::SegmentOp>();
      if (alloc->getParentOfType<air::HerdOp>())
        return failure();
    } else if (clScope == "launch") {
      parent = alloc->getParentOfType<air::LaunchOp>();
      if (alloc->getParentOfType<air::SegmentOp>() ||
          alloc->getParentOfType<air::HerdOp>())
        return failure();
    } else if (clScope == "func") {
      parent = alloc->getParentOfType<func::FuncOp>();
      if (alloc->getParentOfType<air::LaunchOp>() ||
          alloc->getParentOfType<air::SegmentOp>() ||
          alloc->getParentOfType<air::HerdOp>())
        return failure();
    } else
      return alloc->emitOpError(
          "Invalid clScope value: expected one of herd/segment/launch/func");

    if (!parent)
      return failure();

    auto memrefTy =
        dyn_cast_if_present<MemRefType>(alloc.getMemref().getType());
    if (!memrefTy)
      return failure();
    auto targetMS =
        air::symbolizeMemorySpace(static_cast<uint32_t>(clMemorySpace));
    if (!targetMS)
      return failure();
    if (air::getMemorySpace(memrefTy) == *targetMS)
      return failure();
    // Skip allocs that already have a recognized non-default memory space
    // (e.g., L1=2 when target is L2=1). Only override allocs with default
    // memory space (L3=0) or unrecognized raw integer memory spaces -- and
    // L2 ones moved to L1 in a herd, which cannot hold them, or in a function
    // made L1 (a core's code, called from its herd).
    auto currentMS = air::getMemorySpace(memrefTy);
    bool l2ToL1 = (clScope == "herd" ||
                   (clScope == "func" && *targetMS == air::MemorySpace::L1)) &&
                  currentMS && *currentMS == air::MemorySpace::L2;
    if (currentMS && *currentMS != air::MemorySpace::L3 && !l2ToL1)
      return failure();

    auto newMemrefType = MemRefType::get(
        memrefTy.getShape(), memrefTy.getElementType(),
        memrefTy.getLayout().getAffineMap(),
        air::MemorySpaceAttr::get(rewriter.getContext(), *targetMS));

    // In place: the alloc keeps its dynamic sizes, alignment and attributes.
    rewriter.modifyOpInPlace(alloc,
                             [&] { alloc.getMemref().setType(newMemrefType); });

    return success();
  }

private:
  StringRef clScope; // Parent operation type to match
  int clMemorySpace; // Target memory space value to assign
};

// Pattern to correct memory spaces of view-like operations within a given
// scope, following the application of OverrideMemorySpacePattern.
template <typename OpTy>
struct correctViewLikeOpIOMemorySpacesInScope : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy IFAOp,
                                PatternRewriter &rewriter) const override {

    if (!IFAOp->template hasTrait<OpTrait::IsIsolatedFromAbove>())
      return failure();
    llvm::DenseMap<ViewLikeOpInterface, SmallVector<OpResult>> viewLikeOpsToRes;
    IFAOp->walk([&](ViewLikeOpInterface viewLike) {
      auto srcTy =
          dyn_cast_if_present<MemRefType>(viewLike.getViewSource().getType());
      if (!srcTy)
        return;
      for (auto res : viewLike->getResults()) {
        auto destTy = dyn_cast_if_present<MemRefType>(res.getType());
        if (!destTy)
          return;
        if (air::getMemorySpace(srcTy) == air::getMemorySpace(destTy))
          continue;
        viewLikeOpsToRes[viewLike].push_back(res);
      }
    });
    for (auto [viewLike, results] : viewLikeOpsToRes) {
      for (OpResult res : results) {
        auto srcTy =
            dyn_cast_if_present<MemRefType>(viewLike.getViewSource().getType());
        auto destTy = dyn_cast_if_present<MemRefType>(res.getType());
        MemRefType::Builder builder(destTy);
        builder.setMemorySpace(srcTy.getMemorySpace());
        rewriter.modifyOpInPlace(viewLike, [&]() { res.setType(builder); });
      }
    }
    if (viewLikeOpsToRes.empty())
      return failure();
    return success();
  }
};

// A cast to an unranked memref keeps its type (it is what an op it feeds,
// such as a call, takes): when its source moved to another memory space, the
// source's space is cast to the unranked type's first.
static void castToUnrankedSpaces(Operation *root) {
  root->walk([](memref::CastOp cast) {
    auto src = dyn_cast<MemRefType>(cast.getSource().getType());
    auto dst = dyn_cast<UnrankedMemRefType>(cast.getType());
    if (!src || !dst || src.getMemorySpace() == dst.getMemorySpace())
      return;
    OpBuilder b(cast);
    MemRefType::Builder space(src);
    space.setMemorySpace(dst.getMemorySpace());
    auto moved = memref::MemorySpaceCastOp::create(
        b, cast.getLoc(), MemRefType(space), cast.getSource());
    cast.getSourceMutable().assign(moved.getResult());
  });
}

// An experimental pass forcing all memrefs allocated within a specified air
// code region to have the specified memory space.
class AIROverrideMemRefMemorySpacePass
    : public air::impl::AIROverrideMemRefMemorySpaceBase<
          AIROverrideMemRefMemorySpacePass> {

public:
  AIROverrideMemRefMemorySpacePass() = default;
  AIROverrideMemRefMemorySpacePass(
      const AIROverrideMemRefMemorySpacePass &pass){};
  AIROverrideMemRefMemorySpacePass(
      const ::xilinx::air::AIROverrideMemRefMemorySpaceOptions &options)
      : AIROverrideMemRefMemorySpaceBase(options) {}

  void runOnOperation() override;

private:
};

void AIROverrideMemRefMemorySpacePass::runOnOperation() {
  auto moduleOp = getOperation();
  MLIRContext *context = &getContext();

  RewritePatternSet patterns(context);
  patterns.add<OverrideMemorySpacePattern>(context, clScope, clMemorySpace);
  (void)applyPatternsGreedily(moduleOp, std::move(patterns));

  // After alloc types change, propagate types through AIR hierarchy block
  // arguments. When an alloc outside a herd/segment/launch changes type,
  // the hierarchy op's operand updates but the body block argument retains
  // the old type (issue #1384).
  auto updateBlockArgTypes = [](auto hierarchyOp) {
    auto kernelOperands = hierarchyOp.getKernelOperands();
    auto kernelArgs = hierarchyOp.getKernelArguments();
    for (unsigned i = 0; i < kernelArgs.size(); i++) {
      if (kernelArgs[i].getType() != kernelOperands[i].getType()) {
        // Get a mutable reference via the block directly.
        auto &block = hierarchyOp.getBody().front();
        block.getArgument(kernelArgs[i].getArgNumber())
            .setType(kernelOperands[i].getType());
      }
    }
  };
  // Propagate types from outermost to innermost hierarchy ops so that
  // updated alloc types are visible when updating inner block arguments.
  moduleOp.walk([&](air::LaunchOp op) { updateBlockArgTypes(op); });
  moduleOp.walk([&](air::SegmentOp op) { updateBlockArgTypes(op); });
  moduleOp.walk([&](air::HerdOp op) { updateBlockArgTypes(op); });

  RewritePatternSet fixResTypePatterns(context);
  if (clScope == "herd") {
    fixResTypePatterns.add<correctViewLikeOpIOMemorySpacesInScope<air::HerdOp>>(
        context);
  } else if (clScope == "segment") {
    fixResTypePatterns
        .add<correctViewLikeOpIOMemorySpacesInScope<air::SegmentOp>>(context);
  } else if (clScope == "launch") {
    fixResTypePatterns
        .add<correctViewLikeOpIOMemorySpacesInScope<air::LaunchOp>>(context);
  } else if (clScope == "func") {
    fixResTypePatterns
        .add<correctViewLikeOpIOMemorySpacesInScope<func::FuncOp>>(context);
  }
  (void)applyPatternsGreedily(moduleOp, std::move(fixResTypePatterns));
  castToUnrankedSpaces(moduleOp);
}

} // namespace xilinx

//===----------------------------------------------------------------------===//
// OverrideMemRefMemorySpaceOp (transform dialect op)
//===----------------------------------------------------------------------===//

DiagnosedSilenceableFailure transform::OverrideMemRefMemorySpaceOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &results, transform::TransformState &state) {

  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));

  if (targets.empty()) {
    results.set(llvm::cast<OpResult>(getResult()), ArrayRef<Operation *>());
    return DiagnosedSilenceableFailure::success();
  }

  int memSpace = getMemorySpace();
  SmallVector<Operation *> transformedOps;

  for (Operation *target : targets) {
    // Infer scope from target op type.
    StringRef scope;
    if (isa<xilinx::air::HerdOp>(target))
      scope = "herd";
    else if (isa<xilinx::air::SegmentOp>(target))
      scope = "segment";
    else if (isa<xilinx::air::LaunchOp>(target))
      scope = "launch";
    else if (isa<func::FuncOp>(target))
      scope = "func";
    else
      return emitDefiniteFailure()
             << "target must be one of: air.herd, air.segment, air.launch, "
                "func.func; got "
             << target->getName();

    MLIRContext *ctx = target->getContext();

    // Step 1: Override alloc memory spaces within the target scope.
    RewritePatternSet patterns(ctx);
    patterns.add<xilinx::OverrideMemorySpacePattern>(ctx, scope, memSpace);
    (void)applyPatternsGreedily(target, std::move(patterns));

    // Step 2: Propagate updated types through AIR hierarchy block arguments.
    // Use rewriter.modifyOpInPlace so transform state tracking is notified.
    auto updateBlockArgTypes = [&rewriter](auto hierarchyOp) {
      auto kernelOperands = hierarchyOp.getKernelOperands();
      auto kernelArgs = hierarchyOp.getKernelArguments();
      bool needsUpdate = false;
      for (unsigned i = 0; i < kernelArgs.size(); i++) {
        if (kernelArgs[i].getType() != kernelOperands[i].getType()) {
          needsUpdate = true;
          break;
        }
      }
      if (!needsUpdate)
        return;
      rewriter.modifyOpInPlace(hierarchyOp, [&]() {
        for (unsigned i = 0; i < kernelArgs.size(); i++) {
          if (kernelArgs[i].getType() != kernelOperands[i].getType()) {
            auto &block = hierarchyOp.getBody().front();
            block.getArgument(kernelArgs[i].getArgNumber())
                .setType(kernelOperands[i].getType());
          }
        }
      });
    };
    target->walk([&](xilinx::air::LaunchOp op) { updateBlockArgTypes(op); });
    target->walk([&](xilinx::air::SegmentOp op) { updateBlockArgTypes(op); });
    target->walk([&](xilinx::air::HerdOp op) { updateBlockArgTypes(op); });

    // Step 3: Fix view-like op result types to match source memory spaces.
    // Walk the target directly rather than using the pattern-based approach,
    // since applyPatternsGreedily on a target doesn't match the target itself.
    // Use rewriter.modifyOpInPlace for proper transform state notification.
    target->walk([&](ViewLikeOpInterface viewLike) {
      auto srcTy =
          dyn_cast_if_present<MemRefType>(viewLike.getViewSource().getType());
      if (!srcTy)
        return;
      bool needsUpdate = false;
      for (auto res : viewLike->getResults()) {
        auto destTy = dyn_cast_if_present<MemRefType>(res.getType());
        if (!destTy)
          continue;
        if (xilinx::air::getMemorySpace(srcTy) !=
            xilinx::air::getMemorySpace(destTy)) {
          needsUpdate = true;
          break;
        }
      }
      if (!needsUpdate)
        return;
      rewriter.modifyOpInPlace(viewLike, [&]() {
        for (auto res : viewLike->getResults()) {
          auto destTy = dyn_cast_if_present<MemRefType>(res.getType());
          if (!destTy)
            continue;
          if (xilinx::air::getMemorySpace(srcTy) ==
              xilinx::air::getMemorySpace(destTy))
            continue;
          MemRefType::Builder builder(destTy);
          builder.setMemorySpace(srcTy.getMemorySpace());
          res.setType(MemRefType(builder));
        }
      });
    });
    xilinx::castToUnrankedSpaces(target);

    transformedOps.push_back(target);
  }

  results.set(llvm::cast<OpResult>(getResult()), transformedOps);
  return DiagnosedSilenceableFailure::success();
}

namespace xilinx {
namespace air {

std::unique_ptr<Pass> createAIRSpecializeDmaBroadcast() {
  return std::make_unique<AIRSpecializeDmaBroadcast>();
}

std::unique_ptr<Pass> createAIRRenumberDmaIdPass() {
  return std::make_unique<AIRRenumberDmaIdPass>();
}

std::unique_ptr<Pass> createAIREraseUnusedChannelsPass() {
  return std::make_unique<AIREraseUnusedChannels>();
}

std::unique_ptr<Pass> createAIRLowerHerdParallelPass() {
  return std::make_unique<AIRLowerHerdParallelPass>();
}

std::unique_ptr<Pass> createAIRFuseNestedHerdPass() {
  return std::make_unique<AIRFuseNestedHerdPass>();
}

std::unique_ptr<Pass>
createAIRFuseNestedHerdPass(AIRFuseNestedHerdPassOptions options) {
  return std::make_unique<AIRFuseNestedHerdPass>(options);
}

std::unique_ptr<Pass> createAIRUnrollOuterPerfectlyNestedLoopsPass() {
  return std::make_unique<AIRUnrollOuterPerfectlyNestedLoopsPass>();
}

std::unique_ptr<Pass> createAIRUnrollOuterPerfectlyNestedLoopsPass(
    AIRUnrollOuterPerfectlyNestedLoopsPassOptions options) {
  return std::make_unique<AIRUnrollOuterPerfectlyNestedLoopsPass>(options);
}

std::unique_ptr<Pass> createAIRSplitL2MemrefForBufferConstraintPass() {
  return std::make_unique<AIRSplitL2MemrefForBufferConstraintPass>();
}

std::unique_ptr<Pass> createAIROverrideMemRefMemorySpacePass() {
  return std::make_unique<AIROverrideMemRefMemorySpacePass>();
}
std::unique_ptr<Pass> createAIROverrideMemRefMemorySpacePass(
    AIROverrideMemRefMemorySpaceOptions options) {
  return std::make_unique<AIROverrideMemRefMemorySpacePass>(options);
}

// Producer for air.refeed_count. See the pass description in Passes.td.
namespace {

// The memref.alloc backing `v`, looking through the air.execute a bufferized
// alloc is wrapped in after air-dependency.
static memref::AllocOp getBackingAlloc(Value v) {
  if (auto a = v.getDefiningOp<memref::AllocOp>())
    return a;
  auto exec = dyn_cast_if_present<air::ExecuteOp>(v.getDefiningOp());
  if (!exec)
    return nullptr;
  // air.execute yields region results through air.execute_terminator; result 0
  // is the async token, so memref result i is terminator operand i-1.
  auto idx = cast<OpResult>(v).getResultNumber();
  if (idx == 0)
    return nullptr;
  auto *term = exec.getRegion().front().getTerminator();
  if (idx - 1 >= term->getNumOperands())
    return nullptr;
  return term->getOperand(idx - 1).getDefiningOp<memref::AllocOp>();
}

// A refeed loop re-sends ONE resident buffer N times. Its body does nothing but
// the put, so nothing rewrites the source between sends, and no data operand
// depends on the induction variable, so every send reads the same bytes.
// Returns the put, or null if `loopOp` is not that shape.
static air::ChannelPutOp matchRefeedLoop(Operation *loopOp, Block *body,
                                         Value iv) {
  // Pure ops are tolerated and hoisted with the put: a front end materializes
  // the put's index constants at its own insertion point, i.e. inside the loop,
  // and no canonicalizer need have run before this pass.
  air::ChannelPutOp put = nullptr;
  for (auto &op : body->without_terminator()) {
    if (auto p = dyn_cast<air::ChannelPutOp>(&op)) {
      if (put)
        return nullptr; // more than one put: not a single re-broadcast
      put = p;
      continue;
    }
    if (!isMemoryEffectFree(&op))
      return nullptr;
    for (auto operand : op.getOperands())
      if (operand.getParentBlock() == body)
        return nullptr;
  }
  if (!put)
    return nullptr;
  // The async dependency is exempt from the invariance check: it is the carried
  // token, a block argument by construction, re-spliced when the loop is
  // erased.
  llvm::SmallPtrSet<Value, 2> deps;
  deps.insert(put.getAsyncDependencies().begin(),
              put.getAsyncDependencies().end());
  for (auto operand : put->getOperands()) {
    if (deps.contains(operand))
      continue;
    if (operand == iv)
      return nullptr;
    // A block argument of the body varies per trip (the induction variable or
    // an iter arg). A value DEFINED in the body is one of the pure ops cleared
    // above, which is hoisted along with the put, so it is fine.
    if (operand.getParentBlock() == body && isa<BlockArgument>(operand))
      return nullptr;
  }
  auto forOp = dyn_cast<scf::ForOp>(loopOp);
  if (put.getAsyncToken()) {
    // Async form: the loop must carry exactly the put's token and yield it,
    // and the put must depend on nothing else, or hoisting drops an edge.
    if (!forOp || forOp.getNumRegionIterArgs() != 1)
      return nullptr;
    auto yield = dyn_cast<scf::YieldOp>(body->getTerminator());
    if (!yield || yield->getNumOperands() != 1 ||
        yield->getOperand(0) != put.getResult(0))
      return nullptr;
    if (put.getAsyncDependencies().size() != 1 ||
        put.getAsyncDependencies()[0] != forOp.getRegionIterArg(0))
      return nullptr;
  } else if (loopOp->getNumResults())
    return nullptr; // loop-carried values with a non-async put
  return put;
}

// The carrier air-to-aie reads for this producer, or failure if there is none.
// The two lock mechanisms take it from different ops and must NOT be unified:
// a memtile (L2) producer's count primes the fill/drain rendezvous on the
// buffer, which AllocL2BuffersPattern propagates from the alloc, while a core
// (L1) producer's count scales the core-side release, which
// allocateCoreLocksPerMemcpyOp reads off the put.
static FailureOr<Operation *> getRefeedCarrier(air::ChannelPutOp put) {
  auto memrefTy = dyn_cast<MemRefType>(put.getSrcMemref().getType());
  if (!memrefTy || !air::isL2(memrefTy))
    return put.getOperation();
  auto alloc = getBackingAlloc(put.getSrcMemref());
  if (!alloc)
    // Writing the count on the put would be silently ineffective here: the
    // memtile mechanism only reads the buffer, so the fill lock would keep its
    // default init and the array would deadlock on device. Refuse.
    return put->emitOpError(
        "re-feed loop over an L2 source whose memref.alloc is not "
        "recoverable; air.refeed_count has no carrier the memtile lock "
        "allocator reads");
  return alloc.getOperation();
}

// Add this producer's re-send count to `carrier`, given what this run has
// already attributed to `put`.
//
// Sibling loops over one resident buffer ADD: air-to-aie makes the fill release
// the count once per fill, so draining it N1 then N2 times needs N1 + N2 drains
// enabled. NESTED loops MULTIPLY: the walk is post-order, so folding the inner
// loop hoists the put into the outer body, where it matches again -- the same
// put re-folded means the two trip counts compose, M x N sends, not M + N.
// Which case this is cannot be read off the carrier, only off whether this run
// has folded a loop around THIS put before.
static void accumulateRefeed(Operation *carrier, air::ChannelPutOp put,
                             int64_t n,
                             llvm::DenseMap<Operation *, int64_t> &perPut) {
  auto it = perPut.find(put.getOperation());
  int64_t prev = (it == perPut.end()) ? 0 : it->second;
  int64_t updated = prev ? prev * n : n;
  perPut[put.getOperation()] = updated;

  int64_t onCarrier = 0;
  if (auto a = carrier->getAttrOfType<IntegerAttr>(air::attrs::RefeedCount))
    onCarrier = a.getInt();
  // Replace this put's earlier contribution rather than adding to it.
  int64_t total = std::max<int64_t>(onCarrier - prev, 0) + updated;
  carrier->setAttr(
      air::attrs::RefeedCount,
      IntegerAttr::get(IntegerType::get(carrier->getContext(), 32), total));
}

} // namespace

class AIRAnnotateRefeedPass
    : public air::impl::AIRAnnotateRefeedPassBase<AIRAnnotateRefeedPass> {
public:
  AIRAnnotateRefeedPass() = default;
  AIRAnnotateRefeedPass(const AIRAnnotateRefeedPass &pass) {}
  void runOnOperation() override;

private:
  void annotateResidentReads(ModuleOp module);
};

// Every channel transfer of a memtile buffer: the gets into it (fills) and
// the puts from it (sends), through views of it and air.execute results that
// yield it. Fails on any other use of the buffer (a call, a hierarchy
// operand, ...): a transfer this cannot see would make a count wrong.
static LogicalResult
collectTransfers(memref::AllocOp alloc,
                 SmallVectorImpl<air::ChannelGetOp> &fills,
                 SmallVectorImpl<air::ChannelPutOp> &sends) {
  llvm::SmallDenseSet<Value> seen;
  SmallVector<Value> worklist{alloc.getResult()};
  seen.insert(alloc.getResult());
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      auto follow = [&](Value r) {
        if (seen.insert(r).second)
          worklist.push_back(r);
      };
      if (auto get = dyn_cast<air::ChannelGetOp>(user)) {
        if (get.getDstMemref() != v)
          return failure();
        fills.push_back(get);
      } else if (auto put = dyn_cast<air::ChannelPutOp>(user)) {
        if (put.getSrcMemref() != v)
          return failure();
        sends.push_back(put);
      } else if (auto view = dyn_cast<ViewLikeOpInterface>(user)) {
        if (view.getViewSource() != v)
          return failure();
        follow(view->getResult(0));
      } else if (isa<air::ExecuteTerminatorOp>(user)) {
        // air.execute yields (token, results...): operand i is result i + 1
        follow(user->getParentOp()->getResult(use.getOperandNumber() + 1));
      } else if (!isa<memref::DeallocOp>(user)) {
        return failure();
      }
    }
  }
  return success();
}

// Warn, and return true, when the buffer is filled in more than one transfer:
// air-to-aie's counted lock releases the count on each, so the sends start on
// a partial fill (on one channel or several: AIR bug repro r6, r7).
static bool warnPiecedFill(memref::AllocOp alloc,
                           ArrayRef<air::ChannelGetOp> fills, int64_t sends) {
  if (fills.size() <= 1)
    return false;
  alloc.emitWarning("this memtile buffer is filled in ")
      << fills.size() << " transfers and sent " << sends
      << " times a fill; air-to-aie cannot count that (fill it in one "
         "transfer, or every send but the first reads a partial fill)";
  return true;
}

void AIRAnnotateRefeedPass::runOnOperation() {
  ModuleOp module = getOperation();
  // Counts this run has attributed to each put, so a re-fold of the same put
  // (a nest) composes rather than adds. See accumulateRefeed.
  llvm::DenseMap<Operation *, int64_t> perPut;
  SmallVector<Operation *> loops;
  module.walk([&](Operation *op) {
    if (isa<scf::ForOp, affine::AffineForOp>(op))
      loops.push_back(op);
  });

  for (Operation *loopOp : loops) {
    Block *body = nullptr;
    Value iv;
    std::optional<int64_t> tripCount;
    if (auto sfo = dyn_cast<scf::ForOp>(loopOp)) {
      body = sfo.getBody();
      iv = sfo.getInductionVar();
      tripCount = air::getStaticScfForTripCountAsInt(sfo);
    } else {
      auto afo = cast<affine::AffineForOp>(loopOp);
      body = afo.getBody();
      iv = afo.getInductionVar();
      tripCount = air::getStaticAffineForTripCountAsInt(afo);
    }
    // A dynamic trip count cannot become a lock init; leave the loop alone.
    if (!tripCount || *tripCount < 1)
      continue;
    auto put = matchRefeedLoop(loopOp, body, iv);
    if (!put)
      continue;
    // Resolve the carrier BEFORE touching the IR, so a producer with no usable
    // carrier fails with the loop still intact rather than half-transformed.
    Operation *carrier = nullptr;
    if (*tripCount > 1) {
      auto resolved = getRefeedCarrier(put);
      if (failed(resolved))
        return signalPassFailure();
      carrier = *resolved;
    }

    // Hoist the body out and splice the loop's incoming token into the put, so
    // the one remaining put keeps the loop's place in the dependency graph. The
    // pure ops move with it -- they are its operands.
    SmallVector<Operation *> bodyOps;
    for (auto &op : body->without_terminator())
      bodyOps.push_back(&op);
    for (auto *op : bodyOps)
      op->moveBefore(loopOp);
    if (put.getAsyncToken()) {
      auto forOp = cast<scf::ForOp>(loopOp);
      put.getAsyncDependenciesMutable().assign(forOp.getInitArgs()[0]);
      forOp.getResult(0).replaceAllUsesWith(put.getResult(0));
    }
    loopOp->erase();

    if (carrier)
      accumulateRefeed(carrier, put, *tripCount, perPut);
  }

  annotateResidentReads(module);

  // A re-fed memtile buffer filled in several transfers is counted wrong by
  // air-to-aie: every transfer of the fill releases the count, so the sends
  // start before the buffer is whole. Say so rather than miscompile quietly.
  module.walk([&](memref::AllocOp alloc) {
    if (!air::isL2(alloc.getType()) ||
        air::getRefeedCount(alloc.getOperation()) <= 1)
      return;
    SmallVector<air::ChannelGetOp> fills;
    SmallVector<air::ChannelPutOp> sends;
    if (succeeded(collectTransfers(alloc, fills, sends)))
      warnPiecedFill(alloc, fills, air::getRefeedCount(alloc.getOperation()));
  });
}

// A memtile (L2) buffer filled outside a loop and sent inside it is sent
// several times a fill, though no loop around a lone put shows it (the loop
// also moves other data, so it stays). Record the sends a fill as
// air.refeed_count on the alloc, as for a folded re-feed loop: air-to-aie makes
// the fill release that many credits and each send take one. Without it each
// send consumes a fill and the second waits for a fill that never comes.
// Only the plain shape: every transfer of the buffer found (collectTransfers),
// one fill (several are warned about), every send on one channel endpoint,
// only static scf.for / affine.for loops between a send and the fill's block,
// and no count on the alloc already.
// Whether `put` sends the same data every trip of `loop`: each operand but
// its tokens is defined outside the loop, or computed inside it from such
// values by ops without regions. A block argument of the loop (its induction
// variable, a loop-carried value) or an op with a region (an air.execute
// yielding a value) counts as varying.
static bool sameEveryTrip(air::ChannelPutOp put, Operation *loop) {
  SmallVector<Value> work;
  for (Value v : put->getOperands())
    if (!isa<air::AsyncTokenType>(v.getType()))
      work.push_back(v);
  llvm::DenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    Region *r = v.getParentRegion();
    if (!loop->isAncestor(r->getParentOp()))
      continue; // defined outside the loop
    Operation *d = v.getDefiningOp();
    if (!d || d->getNumRegions())
      return false;
    for (Value o : d->getOperands())
      if (!isa<air::AsyncTokenType>(o.getType()))
        work.push_back(o);
  }
  return true;
}

void AIRAnnotateRefeedPass::annotateResidentReads(ModuleOp module) {
  module.walk([&](memref::AllocOp alloc) {
    if (!air::isL2(alloc.getType()) || alloc->hasAttr(air::attrs::RefeedCount))
      return;
    SmallVector<air::ChannelGetOp> fills;
    SmallVector<air::ChannelPutOp> sends;
    if (failed(collectTransfers(alloc, fills, sends)) || fills.empty() ||
        sends.empty())
      return;
    Block *fillBlock = fills.front()->getBlock();
    if (llvm::any_of(fills, [&](air::ChannelGetOp g) {
          return g->getBlock() != fillBlock;
        }))
      return;
    Operation *fillParent = fillBlock->getParentOp();
    auto endpoint = air::getChannelEndpointKey(
        cast<air::ChannelInterface>(sends.front().getOperation()));
    int64_t total = 0;
    bool repeated = false;
    for (air::ChannelPutOp put : sends) {
      if (!air::sameChannelEndpoint(
              endpoint, air::getChannelEndpointKey(
                            cast<air::ChannelInterface>(put.getOperation()))))
        return;
      // The send must be under the fills' block (in it or nested in it).
      if (!fillParent->isAncestor(put))
        return;
      // The trip counts of the loops between the send and the fills' block.
      // Any other op between them (an scf.if, an scf.while, ...) runs its
      // region a number of times this does not model: no count.
      int64_t sendsPerFill = 1;
      for (Operation *op = put->getParentOp(); op != fillParent;
           op = op->getParentOp()) {
        std::optional<int64_t> trips;
        if (auto f = dyn_cast<scf::ForOp>(op))
          trips = air::getStaticScfForTripCountAsInt(f);
        else if (auto f = dyn_cast<affine::AffineForOp>(op))
          trips = air::getStaticAffineForTripCountAsInt(f);
        else
          return;
        // A send whose offsets, sizes or strides may change from trip to
        // trip sends a different part each time: the trips split the fill,
        // they do not send it again.
        if (!sameEveryTrip(put, op))
          return;
        if (!trips || *trips < 1)
          return;
        std::optional<int64_t> product = llvm::checkedMul(sendsPerFill, *trips);
        if (!product || *product > std::numeric_limits<int32_t>::max())
          return;
        sendsPerFill = *product;
      }
      repeated |= sendsPerFill > 1;
      std::optional<int64_t> sum = llvm::checkedAdd(total, sendsPerFill);
      if (!sum || *sum > std::numeric_limits<int32_t>::max())
        return;
      total = *sum;
    }
    if (!repeated)
      return;
    if (warnPiecedFill(alloc, fills, total))
      return;
    alloc->setAttr(
        air::attrs::RefeedCount,
        IntegerAttr::get(IntegerType::get(alloc.getContext(), 32), total));
  });
}

namespace {
//===--------------------------------------------------------------------===//
// air-annotate-packet-ids helpers
//===--------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Id allocation and header emission (assign mode)
//===----------------------------------------------------------------------===//

static std::optional<std::set<int64_t>> pinnedIDsOf(air::ChannelOp chanOp) {
  auto attr = chanOp.getPacketIDs();
  if (!attr)
    return std::nullopt;
  std::set<int64_t> ids;
  for (Attribute a : attr) {
    auto i = dyn_cast<IntegerAttr>(a);
    if (!i)
      return std::nullopt;
    ids.insert(i.getInt());
  }
  return ids;
}

class AIRAnnotatePacketIDsPass
    : public air::impl::AIRAnnotatePacketIDsPassBase<AIRAnnotatePacketIDsPass> {
public:
  AIRAnnotatePacketIDsPass() = default;
  AIRAnnotatePacketIDsPass(const AIRAnnotatePacketIDsPass &pass) {}
  void runOnOperation() override;
};

void AIRAnnotatePacketIDsPass::runOnOperation() {

  ModuleOp mod = getOperation();

  // Which packet channels share a routing header, and what ids that header can
  // take. Everything below reads this rather than re-deriving the relation:
  // four copies of "walk the hops" is how the pinned ids and the ids the kernel
  // stamped drifted apart in the first place.
  air::PacketRoutingDomainAnalysis domains(mod);

  if (this->report)
    domains.emitReportRemarks();

  // A structural fault means the switchboxes will not agree on which ids exist,
  // which on device is a timeout rather than a wrong answer. Say so at compile
  // time -- but only when actually assigning. Without `assign` this pass is a
  // pure reporter, and a reduced module that stops short of the demux's
  // upstream is describing a classification, not proposing a design.
  bool structurallyValid = true;
  if (this->assign) {
    structurallyValid = succeeded(domains.verify());
    if (!structurallyValid)
      signalPassFailure();
  }

  // Cross-check against what a working design already pins: a disagreement
  // means the model is wrong, so surface it loudly rather than quietly
  // preferring one answer.
  bool anyMismatch = false;
  for (air::ChannelOp chanOp : domains.getPacketChannels()) {
    auto pinned = pinnedIDsOf(chanOp);
    unsigned inferredIDs = domains.getInferredIdCount(chanOp);
    if (!pinned || !inferredIDs || pinned->size() == inferredIDs)
      continue;
    const air::PacketChannelFacts &f = domains.getFacts(chanOp);
    chanOp->emitWarning()
        << "air-annotate-packet-ids disagrees with the packet_ids on @"
        << chanOp.getSymName() << ": inferred " << inferredIDs
        << " id(s) from a " << air::getPacketFanoutName(f.fanout) << " over "
        << f.numDests << " destination(s), but the channel pins "
        << pinned->size();
    anyMismatch = true;
  }

  if (anyMismatch && this->strict)
    signalPassFailure();

  // Assignment is opt-in; the checks above are not, so this is a scope rather
  // than an early return.
  if (this->assign && structurallyValid) {

    OpBuilder builder(mod.getContext());

    // Write each domain's id list onto every channel in it.
    //
    // The list belongs to the DOMAIN: the id a core stamps at the originating
    // hop is the id every hop in between must admit and the demux must route
    // on. Handing each channel its own fresh triple would compile, and then
    // hang -- every hop would filter out ids it had never heard of.
    //
    // A demux's list is ORDERED (air-to-aie routes destination i with
    // packet_ids[i]) and that order is not derivable, so a design may declare
    // it; those are left exactly as written. The hops that feed it are a
    // different matter: each is single-destination, and air-to-aie returns the
    // whole list for the one buffer, so their order carries no meaning and
    // their SET is just the demux's. Those are derivable, which is what lets
    // them be dropped from the front end.
    for (const air::PacketRoutingDomain &domRef : domains.getDomains()) {
      air::PacketRoutingDomain dom = domRef;
      if (dom.ids.empty())
        continue;
      SmallVector<Attribute> attrs;
      for (int64_t id : dom.ids)
        attrs.push_back(builder.getI32IntegerAttr(id));
      ArrayAttr idsAttr = builder.getArrayAttr(attrs);
      for (air::ChannelOp member : dom.hops) {
        if (!member.getPacketIDs())
          member->setAttr(air::attrs::PacketIDs, idsAttr);
        // A hop MUST preserve the header. It is carrying a routing decision
        // made upstream to a switchbox further downstream; strip it here and
        // the demux has nothing left to route on. That is forced by the
        // topology, not a design choice, so derive it rather than requiring
        // every design to restate it. (At the demux itself keep is a real
        // choice -- its consumers generally want pure payload -- so it is left
        // alone.)
        if (!member->hasAttr(air::attrs::KeepPktHeader))
          member->setAttr(air::attrs::KeepPktHeader, builder.getUnitAttr());
      }
      if (!dom.idsDeclared)
        dom.demux->setAttr(air::attrs::PacketIDs, idsAttr);
      LLVM_DEBUG(llvm::dbgs() << "air-annotate-packet-ids: domain on @"
                              << dom.demux.getSymName() << " -> "
                              << dom.ids.size() << " id(s) across "
                              << (dom.hops.size() + 1) << " channel(s)\n");
    }

    // Emit the routing header ourselves, from the put.
    //
    // A put that names a destination is originating a packet: the switchbox
    // will route it on a header word the payload has to already contain, and a
    // demux channel is precisely one the DMA must NOT stamp. Where that word
    // goes is not a choice -- the switchbox reads the first word of what
    // arrives, and the DMA sends the window starting at offsets[0], so the
    // header IS offsets[0]. The only thing that was ever design input is WHICH
    // consumer, and that is the dest operand.
    //
    // Previously a hand-written kernel call did this store, with the id passed
    // in and the same ids also written on the channel -- two spellings, no
    // link, and a silent hang if they disagreed. The put already has the
    // compiler inject its locks; the routing header is the same kind of
    // plumbing.
    auto emitHeaderStore = [&](air::ChannelPutOp put,
                               ArrayRef<int64_t> ids) -> LogicalResult {
      Value dst = put.getDest();
      auto memTy = dyn_cast<MemRefType>(put.getSrc().getType());
      if (!memTy)
        return put.emitOpError("dest requires a ranked memref source");
      unsigned eltBits = memTy.getElementType().getIntOrFloatBitWidth();
      if (!eltBits || 32 % eltBits || eltBits > 32)
        return put.emitOpError()
               << "cannot place a 32-bit routing header in a memref of "
               << eltBits << "-bit elements";
      unsigned nElts = 32 / eltBits;

      // Put the store in the SAME critical section as the payload write.
      //
      // The buffer is lock-protected: producer acquires, writes, releases to
      // the consumer. A write that lands outside that section gets a section of
      // its own -- which releases the buffer to the DMA once with no header,
      // then signals the consumer lock a second time. The DMA reads a stale
      // header and the lock counts drift; on device that is a hang, not
      // corruption.
      //
      // The lock placer brackets each buffer-touching op ON ITS OWN -- that is
      // deliberate, it is what lets several buffers ping-pong in one loop body
      // -- so being merely adjacent to the payload write buys nothing. The
      // store has to go INSIDE it. By the time this runs (after
      // air-dependency; see the emit-headers option) the payload write is an
      // air.execute, so the store is emitted into that region and the two
      // become one op with one section.
      //
      // Only the store goes there. The arithmetic selecting the id is emitted
      // ahead of the write, where it costs nothing: it touches no buffer.
      //
      // Everything the store reads must still dominate the anchor. Two kinds of
      // operand are at stake: the destination selector, and the offsets saying
      // where in the buffer the header goes. A CONSTANT offset is no constraint
      // -- we re-materialize it below rather than reuse the put's copy, which
      // is typically created between the payload write and the put and so would
      // land after the anchor. Anything else pins us: stop the walk at its
      // definition and accept a separate section rather than emit invalid IR.
      SmallVector<OpFoldResult> offsets = put.getMixedOffsets();
      llvm::SmallPtrSet<Operation *, 4> barriers;
      if (Operation *d = dst.getDefiningOp())
        barriers.insert(d);
      for (OpFoldResult ofr : offsets)
        if (!getConstantIntValue(ofr))
          if (auto v = dyn_cast<Value>(ofr))
            if (Operation *d = v.getDefiningOp())
              barriers.insert(d);

      // The payload write is normally wrapped in an air.execute, so the buffer
      // is used inside a region rather than passed as an operand. Look through
      // regions -- otherwise nothing is ever found and the store falls back to
      // sitting beside the put, in a section of its own.
      auto touchesSrc = [&](Operation *o) {
        if (llvm::is_contained(o->getOperands(), put.getSrc()))
          return true;
        bool found = false;
        o->walk([&](Operation *n) {
          if (llvm::is_contained(n->getOperands(), put.getSrc())) {
            found = true;
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });
        return found;
      };
      Operation *writer = nullptr;
      for (Operation *o = put->getPrevNode(); o; o = o->getPrevNode()) {
        if (barriers.contains(o))
          break; // a value the store needs is defined here; cannot go earlier
        if (touchesSrc(o)) {
          writer = o;
          break;
        }
      }
      // A loop writes the buffer in an air.execute inside it; the store has
      // to join that execute, since the loop body is outside every section.
      // Only an execute directly in the body runs on every trip.
      if (writer && isa<LoopLikeOpInterface>(writer)) {
        air::ExecuteOp last;
        for (Region &r : writer->getRegions())
          for (Block &blk : r)
            for (Operation &o : blk)
              if (auto e = dyn_cast<air::ExecuteOp>(o); e && touchesSrc(e))
                last = e;
        if (last)
          writer = last;
      }
      OpBuilder b(writer ? writer : put.getOperation());
      Location loc = put.getLoc();
      auto i32Ty = b.getI32Type();

      // id = ids[dest]. dest is a runtime value, so this is a lookup.
      //
      // The ids this pass allocates are a descending run from kMaxPacketID, so
      // the lookup is affine and collapses to one multiply-add -- worth
      // detecting, because the general form is a compare-and-select per
      // destination and it runs on every packet the core produces. An explicit
      // pin need not be affine, hence the fallback.
      int64_t step = ids.size() > 1 ? ids[1] - ids[0] : 0;
      bool affine =
          llvm::all_of(llvm::seq<size_t>(1, ids.size()),
                       [&](size_t k) { return ids[k] - ids[k - 1] == step; });
      Value id;
      if (affine) {
        Value v = dst;
        if (step != 1)
          v = arith::MulIOp::create(
              b, loc, v, arith::ConstantIndexOp::create(b, loc, step));
        v = arith::AddIOp::create(
            b, loc, v, arith::ConstantIndexOp::create(b, loc, ids[0]));
        id = arith::IndexCastOp::create(b, loc, i32Ty, v);
      } else {
        id = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(ids.back()));
        for (int k = (int)ids.size() - 2; k >= 0; --k) {
          Value kv = arith::ConstantIndexOp::create(b, loc, k);
          Value eq =
              arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, dst, kv);
          Value kid =
              arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(ids[k]));
          id = arith::SelectOp::create(b, loc, eq, kid, id);
        }
      }

      // Reinterpret the 32-bit id as nElts elements of the buffer's own type,
      // so the memref never has to claim a type it does not have. On AIE this
      // lowers to the single 32-bit store the kernel used to do by hand.
      Value v1 =
          vector::BroadcastOp::create(b, loc, VectorType::get({1}, i32Ty), id);
      Value v2 = vector::BitCastOp::create(
          b, loc, VectorType::get({(int64_t)nElts}, memTy.getElementType()),
          v1);

      // Re-materialize constant offsets at the anchor instead of reusing the
      // put's own Values -- see the dominance note above.
      SmallVector<Value> idx;
      for (OpFoldResult ofr : offsets) {
        if (auto c = getConstantIntValue(ofr))
          idx.push_back(arith::ConstantIndexOp::create(b, loc, *c));
        else
          idx.push_back(getValueOrCreateConstantIndexOp(b, loc, ofr));
      }
      if (idx.empty())
        idx.push_back(arith::ConstantIndexOp::create(b, loc, 0));
      if (idx.size() != (size_t)memTy.getRank())
        return put.emitOpError()
               << "offset rank " << idx.size() << " does not match source rank "
               << memTy.getRank() << ", cannot place the routing header";

      // The store goes INSIDE the payload write, not beside it.
      //
      // Being merely adjacent is not enough. The payload write is an
      // air.execute, the store would become one too, and the lock placer
      // brackets each such op on its own: the buffer would reach the DMA after
      // the payload with no header, and the consumer lock would be signalled
      // twice per production. Writing the header in the same region makes it
      // one op with one section -- the same shape the hand-written kernel had
      // when it stamped the header itself.
      if (writer) {
        b.setInsertionPointAfter(writer);
        for (Region &r : writer->getRegions())
          for (Block &blk : r)
            if (blk.mightHaveTerminator()) {
              b.setInsertionPoint(blk.getTerminator());
              break;
            }
      }
      vector::StoreOp::create(b, loc, v2, put.getSrc(), idx,
                              /*nontemporal=*/false, b.getI64IntegerAttr(4));

      // Drop the operand now that the header exists.
      //
      // `dest` is front-end input to THIS pass, not a property of the transfer:
      // once the routing word is in the payload the put is an ordinary put, and
      // every later stage should see it as one. Leaving it attached made
      // air-to-aie treat puts that differ only in destination as distinct
      // transfers, so they stopped sharing an MM2S allocation and the demux
      // sprouted a flow per producer -- 73 packet flows instead of 43, and the
      // device timed out.
      put.getDestMutable().clear();
      return success();
    };

    // The store must share a lock section with the payload write, so it goes
    // inside that write's air.execute -- which does not exist yet in the early
    // slot where the ids are allocated. A caller that runs this pass twice
    // turns emission off the first time and on the second, after
    // air-dependency; allocation is idempotent (the second run reads back the
    // ids it wrote and treats them as a pin).
    // Every originator was already checked by domains.verify(), which is what
    // guarantees the lookup below finds a demux with a usable id list. That
    // check used to live here, and could only name the put's own channel --
    // reporting "@outA is not a demux" when @outA is a hop and the real fault
    // was a severed link two channels downstream.
    bool emitFailed = false;
    if (emitHeaders) {
      for (const air::PacketRoutingDomain &domRef : domains.getDomains()) {
        air::PacketRoutingDomain dom = domRef;
        for (air::ChannelPutOp put : dom.originators)
          if (failed(emitHeaderStore(put, dom.ids)))
            emitFailed = true;
      }
    }
    if (emitFailed)
      signalPassFailure();

  } // if (assign)
}

} // namespace

namespace {

// AIRDeferHostLoopWaitsPass: see Passes.td.

// An affine function of the loop's trip number and of loop-invariant values
// (symbols), over the integers: coefficient of the trip, of each symbol, and a
// constant.
struct TripAffine {
  int64_t trip = 0;
  llvm::SmallDenseMap<unsigned, int64_t> sym;
  int64_t cst = 0;
  TripAffine scaled(int64_t k) const {
    TripAffine r;
    r.trip = trip * k;
    r.cst = cst * k;
    for (auto [s, c] : sym)
      r.sym[s] = c * k;
    return r;
  }
  TripAffine plus(const TripAffine &o, int64_t k = 1) const {
    TripAffine r = *this;
    r.trip += o.trip * k;
    r.cst += o.cst * k;
    for (auto [s, c] : o.sym)
      r.sym[s] += c * k;
    return r;
  }
  bool isConst() const {
    return !trip && llvm::all_of(sym, [](auto p) { return p.second == 0; });
  }
};

// The accesses of one host loop trip to L3 buffers, as affine sets of element
// addresses, for an exact test (Presburger) of whether two trips touch a
// common element.
class TripAccesses {
public:
  TripAccesses(scf::ForOp loop) : loop(loop) {}

  // Records op's access; false if it is not affine in the trip and
  // loop-invariant values (with constant strides) or its buffer is unknown.
  bool add(air::ChannelInterface ch, bool writes) {
    Value root = rootOf(ch.getMemref());
    if (!root)
      return false;
    Access a;
    a.op = ch.getOperation();
    a.root = root;
    a.writes = writes;
    auto memTy = cast<BaseMemRefType>(ch.getMemref().getType());
    SmallVector<OpFoldResult> offs = ch.getMixedOffsets(),
                              sizes = ch.getMixedSizes(),
                              strides = ch.getMixedStrides();
    if (offs.empty()) {
      // the whole buffer, row major
      if (!memTy.hasStaticShape())
        return false;
      int64_t step = 1;
      Builder b(loop.getContext());
      for (int64_t d : llvm::reverse(memTy.getShape())) {
        offs.insert(offs.begin(), b.getIndexAttr(0));
        sizes.insert(sizes.begin(), b.getIndexAttr(d));
        strides.insert(strides.begin(), b.getIndexAttr(step));
        step *= d;
      }
    }
    if (offs.size() != sizes.size() || offs.size() != strides.size())
      return false;
    for (auto [o, sz, st] : llvm::zip(offs, sizes, strides)) {
      auto stride = getConstantIntValue(st);
      auto off = affineOf(o);
      auto size = affineOf(sz);
      if (!stride || !off || !size || size->trip)
        return false;
      a.dims.push_back({*off, *size, *stride});
    }
    accesses.push_back(std::move(a));
    return true;
  }

  // Whether x and y, in one trip, may touch a common element one of them
  // writes (both must have been added).
  bool mayConflictInTrip(Operation *x, Operation *y) const {
    const Access *a = nullptr, *b = nullptr;
    for (const Access &acc : accesses) {
      if (acc.op == x)
        a = &acc;
      if (acc.op == y)
        b = &acc;
    }
    if (!a || !b)
      return true;
    if (a->root != b->root || (!a->writes && !b->writes))
      return false;
    return mayMeet(*a, *b, /*aFirst=*/true, /*sameTrip=*/true);
  }

  // Whether two different trips touch a common element that one of them
  // writes.
  bool tripsOverlap() const {
    for (auto [x, a] : llvm::enumerate(accesses))
      for (const Access &b : ArrayRef(accesses).drop_front(x))
        if (a.root == b.root && (a.writes || b.writes) &&
            (mayMeet(a, b, /*aFirst=*/true) || mayMeet(a, b, false)))
          return true;
    return false;
  }

private:
  struct Dim {
    TripAffine off, size;
    int64_t stride;
  };
  struct Access {
    Operation *op;
    Value root;
    bool writes;
    SmallVector<Dim> dims;
  };

  // The buffer `m` is: a launch body argument stands for the operand the
  // launch binds to it, back to the function's argument.
  // Only a function's argument is known to be its own buffer: a view, cast or
  // other op's result may share one with another operand, and is refused.
  static Value rootOf(Value m) {
    while (auto arg = dyn_cast<BlockArgument>(m)) {
      Operation *parent = arg.getOwner()->getParentOp();
      if (isa<func::FuncOp>(parent))
        return m;
      auto h = dyn_cast<air::HierarchyInterface>(parent);
      if (!h)
        return nullptr;
      Value outer = h.getTiedKernelOperand(arg);
      if (!outer)
        return nullptr;
      m = outer;
    }
    return nullptr;
  }

  std::optional<TripAffine> affineOf(OpFoldResult ofr) {
    if (auto c = getConstantIntValue(ofr)) {
      TripAffine t;
      t.cst = *c;
      return t;
    }
    return affineOf(cast<Value>(ofr), 0);
  }

  // `v` as an affine function: the trip (the induction variable is lb + step
  // * trip), invariant values as symbols.
  std::optional<TripAffine> affineOf(Value v, int depth) {
    if (depth > 16)
      return std::nullopt;
    if (auto c = getConstantIntValue(v)) {
      TripAffine t;
      t.cst = *c;
      return t;
    }
    if (v == loop.getInductionVar()) {
      // lb + step * trip
      auto step = getConstantIntValue(loop.getStep());
      auto lb = affineOf(loop.getLowerBound(), depth + 1);
      if (!step || !lb)
        return std::nullopt;
      TripAffine t = *lb;
      t.trip += *step;
      return t;
    }
    // Through the arithmetic of values, linear parts stay linear (so that two
    // offsets computed from one argument compare); what is not linear is a
    // symbol of its own if the trip does not reach it.
    Operation *d = v.getDefiningOp();
    std::optional<TripAffine> lin;
    if (d && !d->getNumRegions() && isMemoryEffectFree(d))
      lin = linearOf(d, depth);
    if (lin)
      return lin;
    if (!dependsOnTrip(v, depth + 1))
      return symbol(v);
    return std::nullopt;
  }

  std::optional<TripAffine> linearOf(Operation *d, int depth) {
    // Integer arithmetic narrower than index may wrap: only index values are
    // taken apart (a narrow value that the trip does not reach stays one
    // symbol, a consistent opaque value).
    auto narrow = [](Type t) {
      auto i = dyn_cast<IntegerType>(t);
      return i && i.getWidth() < 64;
    };
    if (llvm::any_of(d->getOperandTypes(), narrow) ||
        llvm::any_of(d->getResultTypes(), narrow))
      return std::nullopt;
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
            arith::ExtUIOp>(d))
      return affineOf(d->getOperand(0), depth + 1);
    if (isa<arith::AddIOp, arith::SubIOp>(d)) {
      auto x = affineOf(d->getOperand(0), depth + 1);
      auto y = affineOf(d->getOperand(1), depth + 1);
      if (!x || !y)
        return std::nullopt;
      return x->plus(*y, isa<arith::AddIOp>(d) ? 1 : -1);
    }
    if (isa<arith::MulIOp>(d)) {
      auto x = affineOf(d->getOperand(0), depth + 1);
      auto y = affineOf(d->getOperand(1), depth + 1);
      if (!x || !y)
        return std::nullopt;
      if (y->isConst())
        return x->scaled(y->cst);
      if (x->isConst())
        return y->scaled(x->cst);
      return std::nullopt;
    }
    if (auto apply = dyn_cast<affine::AffineApplyOp>(d)) {
      AffineMap map = apply.getAffineMap();
      SmallVector<TripAffine> ops;
      for (Value o : apply.getMapOperands()) {
        auto t = affineOf(o, depth + 1);
        if (!t)
          return std::nullopt;
        ops.push_back(*t);
      }
      return exprOf(map.getResult(0), ops, map.getNumDims());
    }
    return std::nullopt;
  }

  std::optional<TripAffine> exprOf(AffineExpr e, ArrayRef<TripAffine> ops,
                                   unsigned numDims) {
    if (auto c = dyn_cast<AffineConstantExpr>(e)) {
      TripAffine t;
      t.cst = c.getValue();
      return t;
    }
    if (auto d = dyn_cast<AffineDimExpr>(e))
      return ops[d.getPosition()];
    if (auto s = dyn_cast<AffineSymbolExpr>(e))
      return ops[numDims + s.getPosition()];
    auto bin = dyn_cast<AffineBinaryOpExpr>(e);
    if (!bin)
      return std::nullopt;
    auto x = exprOf(bin.getLHS(), ops, numDims);
    auto y = exprOf(bin.getRHS(), ops, numDims);
    if (!x || !y)
      return std::nullopt;
    switch (e.getKind()) {
    case AffineExprKind::Add:
      return x->plus(*y);
    case AffineExprKind::Mul:
      if (y->isConst())
        return x->scaled(y->cst);
      if (x->isConst())
        return y->scaled(x->cst);
      return std::nullopt;
    default:
      // floordiv / ceildiv / mod of the trip: not affine
      return std::nullopt;
    }
  }

  bool dependsOnTrip(Value v, int depth) {
    if (v == loop.getInductionVar())
      return true;
    if (depth > 16)
      return true;
    if (!loop.getRegion().isAncestor(v.getParentRegion()))
      return false;
    Operation *d = v.getDefiningOp();
    if (!d)
      return true;
    return llvm::any_of(d->getOperands(),
                        [&](Value o) { return dependsOnTrip(o, depth + 1); });
  }

  std::optional<TripAffine> symbol(Value v) {
    auto it = llvm::find(symbols, v);
    unsigned idx = it - symbols.begin();
    if (it == symbols.end())
      symbols.push_back(v);
    TripAffine t;
    t.sym[idx] = 1;
    return t;
  }

  // Whether trip t1 of a and a later (aFirst) or earlier trip t2 of b touch
  // one element: the address sum((off + k) * stride) of each, k in [0, size).
  bool mayMeet(const Access &a, const Access &b, bool aFirst,
               bool sameTrip = false) const {
    // variables: t1, t2, symbols, the k's of a, the k's of b
    unsigned ns = symbols.size();
    unsigned n = 2 + ns + a.dims.size() + b.dims.size();
    presburger::IntegerPolyhedron poly(
        presburger::PresburgerSpace::getSetSpace(n));
    auto row = [&] { return SmallVector<int64_t>(n + 1, 0); };
    auto put = [&](SmallVector<int64_t> &r, const TripAffine &t, unsigned tv,
                   int64_t k) {
      r[tv] += t.trip * k;
      for (auto [s, c] : t.sym)
        r[2 + s] += c * k;
      r[n] += t.cst * k;
    };
    // trips: 0 <= t, and t1 < t2 (aFirst) or t2 < t1
    for (unsigned tv : {0u, 1u}) {
      auto r = row();
      r[tv] = 1;
      poly.addInequality(r);
    }
    {
      auto r = row();
      r[aFirst ? 1 : 0] = 1;
      r[aFirst ? 0 : 1] = -1;
      if (sameTrip) {
        poly.addEquality(r);
      } else {
        r[n] = -1;
        poly.addInequality(r);
      }
    }
    // 0 <= k <= size - 1
    unsigned kv = 2 + ns;
    auto bound = [&](const Access &x, unsigned tv) {
      for (const Dim &d : x.dims) {
        auto lo = row();
        lo[kv] = 1;
        poly.addInequality(lo);
        auto hi = row();
        put(hi, d.size, tv, 1);
        hi[kv] = -1;
        hi[n] -= 1;
        poly.addInequality(hi);
        ++kv;
      }
    };
    unsigned ka = kv;
    bound(a, 0);
    unsigned kb = kv;
    bound(b, 1);
    // address of a == address of b
    auto eq = row();
    for (auto [i, d] : llvm::enumerate(a.dims)) {
      put(eq, d.off, 0, d.stride);
      eq[ka + i] += d.stride;
    }
    for (auto [i, d] : llvm::enumerate(b.dims)) {
      put(eq, d.off, 1, -d.stride);
      eq[kb + i] -= d.stride;
    }
    poly.addEquality(eq);
    // over the integers: the rational relaxation lets trips be fractional
    return !poly.isIntegerEmpty();
  }

  scf::ForOp loop;
  SmallVector<Value> symbols;
  SmallVector<Access> accesses;
};

class AIRDeferHostLoopWaitsPass
    : public air::impl::AIRDeferHostLoopWaitsPassBase<
          AIRDeferHostLoopWaitsPass> {
public:
  void runOnOperation() override {
    SmallVector<scf::ForOp> loops;
    getOperation().walk([&](air::LaunchOp launch) {
      launch.getBody().walk([&](Operation *op) {
        if (isa<air::SegmentOp, air::HerdOp>(op))
          return WalkResult::skip();
        if (auto loop = dyn_cast<scf::ForOp>(op))
          loops.push_back(loop);
        return WalkResult::advance();
      });
    });
    for (scf::ForOp loop : loops)
      chain(loop);
  }

private:
  // A subchannel and direction: the endpoints whose order a token path must
  // give (D33).
  using Queue = std::tuple<StringRef, SmallVector<int64_t>, bool>;

  // The loop's L3 transfers by queue, in body order; false if the body is not
  // only L3 transfers, waits and pure ops, a subchannel index is not constant,
  // or two trips may touch one element one of them writes.
  static bool
  queues(scf::ForOp loop, TripAccesses &acc,
         SmallVector<std::pair<Queue, SmallVector<Operation *>>> &byQueue) {
    for (Operation &o : loop.getBody()->without_terminator()) {
      if (auto ch = dyn_cast<air::ChannelInterface>(&o)) {
        if (!air::isL3(cast<BaseMemRefType>(ch.getMemref().getType())) ||
            !o.getNumResults())
          return false;
        bool writes = isa<air::ChannelGetOp>(&o);
        if (!acc.add(ch, writes))
          return false;
        SmallVector<int64_t> idx;
        for (Value v : ch.getIndices()) {
          auto c = getConstantIntValue(v);
          if (!c)
            return false;
          idx.push_back(*c);
        }
        Queue q{ch.getChanName(), idx, writes};
        auto it = llvm::find_if(byQueue, [&](auto &p) { return p.first == q; });
        if (it == byQueue.end())
          byQueue.push_back({q, {&o}});
        else
          it->second.push_back(&o);
        continue;
      }
      if (isa<air::WaitAllOp>(&o))
        continue;
      if (o.getNumRegions() || !isMemoryEffectFree(&o))
        return false;
    }
    return !byQueue.empty() && !acc.tripsOverlap();
  }

  void chain(scf::ForOp loop) {
    if (loop.getNumRegionIterArgs() != 1 || loop.getNumResults() != 1)
      return;
    Value prev = loop.getRegionIterArgs()[0];
    if (!isa<air::AsyncTokenType>(prev.getType()))
      return;
    Block *body = loop.getBody();
    auto yield = cast<scf::YieldOp>(body->getTerminator());
    if (yield.getOperand(0) == prev)
      return;
    for (Operation *u : prev.getUsers())
      if (u->getBlock() != body || !isa<air::AsyncOpInterface>(u))
        return;
    SmallVector<std::pair<Queue, SmallVector<Operation *>>> byQueue;
    TripAccesses acc(loop);
    if (!queues(loop, acc, byQueue))
      return;
    // The yielded token must stand for every transfer of the trip and depend
    // on nothing from outside the trip but the previous trip's token: the
    // queues' tails replace it.
    llvm::SmallPtrSet<Operation *, 32> closure;
    SmallVector<Value> work{yield.getOperand(0)};
    while (!work.empty()) {
      Value v = work.pop_back_val();
      if (v == prev)
        continue;
      Operation *d = v.getDefiningOp();
      if (!d || d->getBlock() != body)
        return;
      if (!closure.insert(d).second)
        continue;
      auto async = dyn_cast<air::AsyncOpInterface>(d);
      if (!async)
        return;
      llvm::append_range(work, async.getAsyncDependencies());
    }
    for (auto &q : byQueue)
      for (Operation *o : q.second)
        if (!closure.contains(o))
          return;

    // One token per queue: its last transfer of the trip.
    OpBuilder b(loop);
    Location loc = loop.getLoc();
    Value init = loop.getInitArgs()[0];
    SmallVector<Value> inits(byQueue.size(), init);
    auto chained =
        scf::ForOp::create(b, loc, loop.getLowerBound(), loop.getUpperBound(),
                           loop.getStep(), inits);
    chained->setAttrs(loop->getAttrs());
    Block *nb = chained.getBody();
    if (!nb->empty())
      nb->getTerminator()->erase();
    nb->getOperations().splice(nb->end(), body->getOperations());
    loop.getInductionVar().replaceAllUsesWith(chained.getInductionVar());
    // the trip's transfers wait for the previous trip's on their queue only
    for (Operation *u : llvm::make_early_inc_range(prev.getUsers())) {
      auto async = cast<air::AsyncOpInterface>(u);
      for (int i = async.getAsyncDependencies().size() - 1; i >= 0; --i)
        if (async.getAsyncDependencies()[i] == prev)
          async.eraseAsyncDependency(i);
    }
    // Within the trip, a transfer need not wait for one on another queue that
    // touches none of its elements: that order was only ever the dependency
    // analysis serializing accesses to one buffer, and it would keep a
    // trip's transfers on one queue waiting for another queue's.
    llvm::SmallDenseMap<Operation *, unsigned> queueOf;
    for (auto [q, ops] : llvm::enumerate(byQueue))
      for (Operation *o : ops.second)
        queueOf[o] = q;
    for (auto &[o, q] : queueOf) {
      auto async = cast<air::AsyncOpInterface>(o);
      for (int i = async.getAsyncDependencies().size() - 1; i >= 0; --i) {
        Operation *d = async.getAsyncDependencies()[i].getDefiningOp();
        auto it = d ? queueOf.find(d) : queueOf.end();
        if (it != queueOf.end() && it->second != q &&
            !acc.mayConflictInTrip(o, d))
          async.eraseAsyncDependency(i);
      }
    }
    SmallVector<Value> last;
    for (auto [q, ops] : llvm::enumerate(byQueue)) {
      Value before = chained.getRegionIterArgs()[q];
      for (Operation *o : ops.second) {
        auto async = cast<air::AsyncOpInterface>(o);
        if (!llvm::is_contained(async.getAsyncDependencies(), before))
          async.addAsyncDependency(before);
        before = o->getResult(0);
      }
      last.push_back(before);
    }
    yield->setOperands(last);
    // what waited on the loop waits on every queue's last transfer
    b.setInsertionPointAfter(chained);
    Value done =
        air::WaitAllOp::create(b, loc, air::AsyncTokenType::get(b.getContext()),
                               chained.getResults())
            .getAsyncToken();
    loop.getResult(0).replaceAllUsesWith(done);
    loop.erase();
  }
};

} // namespace

std::unique_ptr<Pass> createAIRDeferHostLoopWaitsPass() {
  return std::make_unique<AIRDeferHostLoopWaitsPass>();
}

std::unique_ptr<Pass> createAIRAnnotateRefeedPass() {
  return std::make_unique<AIRAnnotateRefeedPass>();
}

std::unique_ptr<Pass> createAIRAnnotatePacketIDsPass() {
  return std::make_unique<AIRAnnotatePacketIDsPass>();
}

} // namespace air
} // namespace xilinx
