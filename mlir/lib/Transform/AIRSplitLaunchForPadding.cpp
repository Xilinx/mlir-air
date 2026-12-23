//===- AIRSplitLaunchForPadding.cpp ----------------------------*- C++ -*-===//
//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "air/Transform/AIRSplitLaunchForPadding.h"
#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Util/Util.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/MapVector.h"

#include <limits>

using namespace mlir;
using namespace xilinx::air;

namespace xilinx {
namespace air {

namespace {

// ===----------------------------------------------------------------------===//
// Shared helpers
// ===----------------------------------------------------------------------===//

// Trace a memref Value through block args of air.HierarchyInterface ops to
// its function argument index.
static unsigned traceFuncArgIdx(Value memref) {
  Value traced = memref;
  while (auto ba = dyn_cast<BlockArgument>(traced)) {
    auto *parentOp = ba.getOwner()->getParentOp();
    if (auto hier = dyn_cast<HierarchyInterface>(parentOp)) {
      auto bodyArgs = hier.getKernelArguments();
      auto operands = hier.getKernelOperands();
      bool found = false;
      for (unsigned i = 0; i < bodyArgs.size(); i++) {
        if (bodyArgs[i] == ba) {
          traced = operands[i];
          found = true;
          break;
        }
      }
      if (!found)
        return UINT_MAX;
    } else if (isa<func::FuncOp>(parentOp)) {
      return ba.getArgNumber();
    } else {
      return UINT_MAX;
    }
  }
  return UINT_MAX;
}

// Collect tile-size candidates from the multipliers applied to blockIdx: an
// arith.muli by a constant, or blockIdx's coefficient in an affine.apply, which
// is where the multiplier lives once the offset computation is folded into one
// map. Traces through arith.index_cast chains, which the canonicalizer no
// longer folds away after llvm/llvm-project#189042 (it used to incorrectly drop
// index → iN → index round-trips even when iN is narrower than index).
// A map that is not linear in blockIdx has no multiplier and gives none.
static void collectTileSizeCandidates(Value blockIdx,
                                      SmallVectorImpl<int64_t> &candidates) {
  SmallVector<Value> worklist{blockIdx};
  SmallPtrSet<Value, 8> visited{blockIdx};
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    for (auto &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (auto mulOp = dyn_cast<arith::MulIOp>(user)) {
        Value other = (mulOp.getLhs() == v) ? mulOp.getRhs() : mulOp.getLhs();
        if (auto constVal = getConstantIntValue(other))
          if (*constVal > 0)
            candidates.push_back(*constVal);
      } else if (auto applyOp = dyn_cast<affine::AffineApplyOp>(user)) {
        if (auto coefficient = air::getAffineApplyCoefficient(applyOp, v))
          if (*coefficient > 0)
            candidates.push_back(*coefficient);
      } else if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(user)) {
        Value result = user->getResult(0);
        if (visited.insert(result).second)
          worklist.push_back(result);
      }
    }
  }
}

// Infer tile size from a launch block index's multiplier. Also follows the ID
// down the air hierarchy. When multiple multipliers exist, picks the smallest
// (tile offset, not output stride).
static void collectThroughHierarchy(Value id,
                                    SmallVectorImpl<int64_t> &candidates) {
  collectTileSizeCandidates(id, candidates);
  // Recursive, not one level: air.launch, air.segment and air.herd are each
  // IsolatedFromAbove, so a kernel that stages through L2 threads the block
  // index down two hops before it is ever multiplied, and stopping at the
  // segment finds nothing at all.
  for (auto &use : id.getUses()) {
    auto hier = dyn_cast<HierarchyInterface>(use.getOwner());
    if (!hier)
      continue;
    auto operands = hier.getKernelOperands();
    auto bodyArgs = hier.getKernelArguments();
    for (unsigned i = 0; i < operands.size(); ++i)
      if (operands[i] == id) {
        collectThroughHierarchy(bodyArgs[i], candidates);
        break;
      }
  }
}

static int64_t inferTileSize(LaunchOp launchOp, unsigned dimIdx) {
  auto ids = launchOp.getIds();
  if (dimIdx >= ids.size())
    return 0;

  // A tile size given on the launch takes precedence. A launch dimension of
  // size 1 has no offset computation to infer the tile size from.
  if (auto given = launchOp->getAttrOfType<DenseI64ArrayAttr>("air.tile_sizes"))
    if (dimIdx < given.size() && given[dimIdx] > 0)
      return given[dimIdx];

  SmallVector<int64_t> candidates;
  collectThroughHierarchy(ids[dimIdx], candidates);

  if (candidates.empty())
    return 0;
  return *llvm::min_element(candidates);
}

// Whether `v`, computed inside `scope`, depends on `id`.
static bool dependsOn(Value v, Value id, Operation *scope) {
  SmallVector<Value> worklist{v};
  DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value x = worklist.pop_back_val();
    if (x == id)
      return true;
    if (!visited.insert(x).second)
      continue;
    Operation *def = x.getDefiningOp();
    if (!def || !scope->isAncestor(def))
      continue;
    llvm::append_range(worklist, def->getOperands());
    SetVector<Value> captured;
    getUsedValuesDefinedAbove(def->getRegions(), captured);
    llvm::append_range(worklist, captured);
  }
  return false;
}

} // anonymous namespace

// ===----------------------------------------------------------------------===//
// AIRSplitLaunchForPadding
// ===----------------------------------------------------------------------===//

class AIRSplitLaunchForPadding
    : public xilinx::air::impl::AIRSplitLaunchForPaddingBase<
          AIRSplitLaunchForPadding> {
public:
  // Padding location: memtile (L2 MM2S, 3-level hierarchy) or source.
  enum class PadLocation { Memtile, Source };
  // IR representation: channel ops or dma_memcpy_nd ops.
  enum class OpKind { Channel, Dma };

  AIRSplitLaunchForPadding() = default;
  AIRSplitLaunchForPadding(const AIRSplitLaunchForPadding &pass)
      : AIRSplitLaunchForPaddingBase(pass) {}
  AIRSplitLaunchForPadding(const AIRSplitLaunchForPaddingOptions &options)
      : AIRSplitLaunchForPaddingBase(options) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect, air::airDialect, arith::ArithDialect>();
  }

  // Resolve effective pad location from options (handles deprecated flag).
  PadLocation getEffectivePadLocation() const {
    if (clUseDmaMemcpy)
      return PadLocation::Source;
    if (clPadLocation == "source")
      return PadLocation::Source;
    return PadLocation::Memtile;
  }

  // Auto-detect whether the launch uses channel ops or DMA ops.
  static OpKind detectOpKind(air::LaunchOp launch) {
    bool hasChannels = false;
    launch.walk([&](Operation *op) {
      if (isa<air::ChannelPutOp, air::ChannelGetOp>(op))
        hasChannels = true;
    });
    return hasChannels ? OpKind::Channel : OpKind::Dma;
  }

  // Per-shim padding info for a channel.put/get op.
  struct ShimPadInfo {
    int64_t shimIdx;
    int64_t chunkSize;
    int64_t actualForShim;
    int64_t padForShim;
    int64_t padDimIdx; // dimension index of the padded dim in sizes
  };

  // Pre-computed info for an L3->L2 channel.get that needs explicit
  // sizes/strides added (Step 5 of addMemtilePaddingForChannels).
  struct S2MMReplaceInfo {
    air::ChannelGetOp getOp;
    int64_t padDimInMemref;
    int64_t shimIdx;
    int64_t actualForShim;
  };

  // How an input of the launch is padded at a boundary: along M (the
  // launch's dimension 0) or N (its dimension 1), and which dimension of its
  // L3 access pattern that is, or -1 if not known.
  struct InputRole {
    bool alongM;
    int64_t l3PadDim;
  };
  // By function argument index. Inferred on the original launch, before the
  // boundary partitions replace its block indices with constants.
  DenseMap<unsigned, InputRole> inputRoles;

  // An input follows the launch dimension its L3 offsets depend on: a matmul's
  // A follows M and its B follows N, both inputs of an elementwise op follow
  // the same dimension. Where the offsets tell nothing (or both), argument 0
  // goes along M and argument 1 along N, as for a matmul, and the other
  // arguments are not padded.
  void inferInputRoles(air::LaunchOp launchOp) {
    inputRoles.clear();
    auto ids = launchOp.getIds();
    if (ids.size() >= 2) {
      // The offset a matmul's tile starts at (the first arith.muli of each
      // block index) marks its padded dimension even where another offset
      // also depends on the index.
      auto firstMul = [](Value id) -> Value {
        for (auto &use : id.getUses())
          if (auto mulOp = dyn_cast<arith::MulIOp>(use.getOwner()))
            return mulOp.getResult();
        return nullptr;
      };
      Value tileOffset[2] = {firstMul(ids[0]), firstMul(ids[1])};
      DenseMap<unsigned, std::optional<InputRole>> found;
      auto record = [&](Value memref, ArrayRef<OpFoldResult> offsets) {
        unsigned argIdx = traceFuncArgIdx(memref);
        if (argIdx == UINT_MAX)
          return;
        // Which launch dimension the offsets follow decides the role; the
        // padded dimension of the pattern is only known where an offset is
        // the tile's own (an offset can fold the tile's into a linear one).
        bool follows[2] = {false, false};
        int64_t dim[2] = {-1, -1};
        for (unsigned d = 0; d < 2; ++d) {
          for (unsigned i = 0; i < offsets.size(); ++i) {
            auto v = dyn_cast<Value>(offsets[i]);
            if (v && dependsOn(v, ids[d], launchOp))
              follows[d] = true;
            if (tileOffset[d] && offsets[i] == tileOffset[d])
              dim[d] = i;
          }
        }
        if (follows[0] == follows[1])
          return;
        InputRole role{follows[0], follows[0] ? dim[0] : dim[1]};
        // Transfers of one input agree on its role; the padded dimension
        // is taken from whichever of them shows it.
        auto [it, inserted] = found.try_emplace(argIdx, role);
        if (inserted || !it->second)
          return;
        if (it->second->alongM != role.alongM)
          it->second = std::nullopt;
        else if (it->second->l3PadDim < 0)
          it->second->l3PadDim = role.l3PadDim;
      };
      launchOp.walk([&](Operation *op) {
        if (op->getParentOfType<air::SegmentOp>())
          return;
        auto inL3 = [](Value memref) {
          auto ty = dyn_cast<BaseMemRefType>(memref.getType());
          return ty && getMemorySpace(ty) == air::MemorySpace::L3;
        };
        if (auto put = dyn_cast<air::ChannelPutOp>(op)) {
          if (inL3(put.getMemref()))
            record(put.getMemref(), put.getMixedOffsets());
        } else if (auto dma = dyn_cast<air::DmaMemcpyNdOp>(op)) {
          if (inL3(dma.getSrcMemref()))
            record(dma.getSrcMemref(), dma.getMixedSrcOffsets());
        }
      });
      for (auto &[argIdx, role] : found)
        if (role)
          inputRoles[argIdx] = *role;
    }
    inputRoles.try_emplace(0, InputRole{true, -1});
    inputRoles.try_emplace(1, InputRole{false, -1});
  }

  std::optional<InputRole> roleOf(unsigned argIdx) const {
    auto it = inputRoles.find(argIdx);
    if (it == inputRoles.end())
      return std::nullopt;
    return it->second;
  }

  // Whether input `argIdx` is left alone in a partition padded along M
  // (`padM`) and/or N (`padN`).
  bool skipInput(unsigned argIdx, bool padM, bool padN) const {
    auto role = roleOf(argIdx);
    return !role || !(role->alongM ? padM : padN);
  }

  // The dimension of input `argIdx`'s L3 access pattern (of `rank`
  // dimensions) that is padded. Without one inferred: the first for an input
  // along M, the last for one along N.
  int64_t l3PadDimOf(unsigned argIdx, int64_t rank) const {
    auto role = roleOf(argIdx);
    if (role && role->l3PadDim >= 0)
      return role->l3PadDim;
    return role && !role->alongM ? rank - 1 : 0;
  }

  // Compute per-shim padding info for an L3 channel op reading input
  // `argIdx`.
  std::optional<ShimPadInfo>
  computeShimPadInfo(air::ChannelInterface chOp, unsigned argIdx,
                     int64_t mActualLast, int64_t nActualLast,
                     std::optional<int64_t> shim = std::nullopt) {
    auto sizes = chOp.getMixedSizes();
    if (sizes.empty())
      return std::nullopt;

    bool isA = roleOf(argIdx)->alongM;
    int64_t padDimIdx = l3PadDimOf(argIdx, sizes.size());
    if (padDimIdx < 0 || padDimIdx >= (int64_t)sizes.size())
      return std::nullopt;
    auto chunkSizeOpt = getConstantIntValue(sizes[padDimIdx]);
    if (!chunkSizeOpt)
      return std::nullopt;
    int64_t chunkSize = *chunkSizeOpt;

    auto indices = chOp.getIndices();
    int64_t shimIdx = 0;
    if (!indices.empty()) {
      auto shimIdxOpt = getConstantIntValue(indices[0]);
      if (shimIdxOpt)
        shimIdx = *shimIdxOpt;
    }
    if (shim)
      shimIdx = *shim;

    int64_t dimActualLast = isA ? mActualLast : nActualLast;
    int64_t shimOffset = shimIdx * chunkSize;
    int64_t actualForShim =
        std::max(int64_t(0), std::min(chunkSize, dimActualLast - shimOffset));
    int64_t padForShim = chunkSize - actualForShim;

    return ShimPadInfo{shimIdx, chunkSize, actualForShim, padForShim,
                       padDimIdx};
  }

  // DMA counterpart to computeShimPadInfo. No channel indices, so
  // shimIdx is always 0 (no multiplexing).
  std::optional<ShimPadInfo> computeShimPadInfoForDma(air::DmaMemcpyNdOp dmaOp,
                                                      unsigned argIdx,
                                                      int64_t mActualLast,
                                                      int64_t nActualLast) {
    auto sizes = dmaOp.getMixedSrcSizes();
    if (sizes.empty())
      return std::nullopt;

    bool isA = roleOf(argIdx)->alongM;
    int64_t padDimIdx = l3PadDimOf(argIdx, sizes.size());
    if (padDimIdx < 0 || padDimIdx >= (int64_t)sizes.size())
      return std::nullopt;
    auto chunkSizeOpt = getConstantIntValue(sizes[padDimIdx]);
    if (!chunkSizeOpt)
      return std::nullopt;
    int64_t chunkSize = *chunkSizeOpt;

    int64_t shimIdx = 0; // DMA: no channel multiplexing
    int64_t dimActualLast = isA ? mActualLast : nActualLast;
    int64_t shimOffset = shimIdx * chunkSize;
    int64_t actualForShim =
        std::max(int64_t(0), std::min(chunkSize, dimActualLast - shimOffset));
    int64_t padForShim = chunkSize - actualForShim;

    return ShimPadInfo{shimIdx, chunkSize, actualForShim, padForShim,
                       padDimIdx};
  }

  // Find the dimension in a memref shape where shimIdx * shape[d] partially
  // overlaps dimActualLast, indicating that dimension needs padding.
  static int64_t findPadDimInMemrefShape(ArrayRef<int64_t> shape,
                                         int64_t shimIdx, int64_t dimActualLast,
                                         bool searchForward) {
    auto check = [&](int64_t d) -> bool {
      if (shape[d] <= 1)
        return false;
      int64_t shimOffset = shimIdx * shape[d];
      int64_t actual =
          std::max(int64_t(0), std::min(shape[d], dimActualLast - shimOffset));
      return actual > 0 && actual < shape[d];
    };
    if (searchForward) {
      for (int64_t d = 0; d < (int64_t)shape.size(); ++d)
        if (check(d))
          return d;
    } else {
      for (int64_t d = (int64_t)shape.size() - 1; d >= 0; --d)
        if (check(d))
          return d;
    }
    return -1;
  }

  // Returns [lo, hi), the strides an access pattern dimension can have when
  // it walks dimension `dim` of `type`: at least the stride of `dim` and less
  // than the stride of the next outer dimension. None unless `type` is
  // statically shaped with an identity layout.
  static std::optional<std::pair<int64_t, int64_t>>
  strideRangeOfMemrefDim(MemRefType type, int64_t dim) {
    if (!type || !type.hasStaticShape() || !type.getLayout().isIdentity() ||
        dim < 0 || dim >= type.getRank())
      return std::nullopt;
    auto shape = type.getShape();
    int64_t lo = 1;
    for (int64_t d = type.getRank() - 1; d > dim; --d)
      lo *= shape[d];
    int64_t hi =
        dim == 0 ? std::numeric_limits<int64_t>::max() : lo * shape[dim];
    return std::make_pair(lo, hi);
  }

  // Padding of an L2 buffer, derived from an L3->L2 put that fills it: `dim`
  // is the padded buffer dimension and `actual` the number of its `extent`
  // rows that lie inside the matrix. With leading unit dimensions dropped
  // from both, the put's padded dimension (`padDimIdx`) and the buffer
  // dimension at the same position must have the same extent.
  struct L2PadInfo {
    int64_t dim;
    int64_t actual;
    int64_t extent;
  };
  static std::optional<L2PadInfo> l2PadInfo(air::ChannelPutOp l3Put,
                                            MemRefType buf, int64_t padDimIdx,
                                            int64_t shimIdx,
                                            int64_t dimActualLast) {
    auto sizes = l3Put.getMixedSizes();
    if (!buf || !buf.hasStaticShape() || padDimIdx < 0 ||
        padDimIdx >= (int64_t)sizes.size())
      return std::nullopt;
    SmallVector<int64_t> putShape;
    for (OpFoldResult size : sizes) {
      auto s = getConstantIntValue(size);
      if (!s)
        return std::nullopt;
      putShape.push_back(*s);
    }
    // Only leading unit dimensions are dropped: a unit size further in (a K
    // step of one element) still lines up with its buffer dimension.
    auto leadingUnits = [](ArrayRef<int64_t> shape) {
      return llvm::find_if(shape, [](int64_t e) { return e != 1; }) -
             shape.begin();
    };
    int64_t putLead = leadingUnits(putShape);
    int64_t bufLead = leadingUnits(buf.getShape());
    ArrayRef<int64_t> put = ArrayRef(putShape).drop_front(putLead);
    ArrayRef<int64_t> bufShape = buf.getShape().drop_front(bufLead);
    // The put may cover only part of the buffer in other dimensions (the
    // partial last step of a K loop), but must cover the padded one fully.
    if (padDimIdx < putLead || put.size() != bufShape.size())
      return std::nullopt;
    for (auto [p, b] : llvm::zip(put, bufShape))
      if (p > b)
        return std::nullopt;
    int64_t at = padDimIdx - putLead;
    if (put[at] != bufShape[at])
      return std::nullopt;
    int64_t dim = bufLead + at;
    int64_t extent = buf.getShape()[dim];
    int64_t actual = std::max(
        int64_t(0), std::min(extent, dimActualLast - shimIdx * extent));
    return L2PadInfo{dim, actual, extent};
  }

  // Find the padded dimension in L2->L1 channel sizes/strides. With
  // `strideRange`, only dimensions whose stride lies in it are considered:
  // those that walk the padded dimension of the L2 buffer.
  static int64_t findPadDimInChannelSizes(
      ArrayRef<OpFoldResult> sizes, ArrayRef<OpFoldResult> strides,
      int64_t shimIdx, int64_t dimActualLast, int64_t defaultDim = 1,
      std::optional<std::pair<int64_t, int64_t>> strideRange = std::nullopt) {
    auto checkDim = [&](int64_t d) -> bool {
      if (d < 0 || d >= (int64_t)sizes.size())
        return false;
      if (strideRange) {
        auto strideOpt = getConstantIntValue(strides[d]);
        if (!strideOpt || *strideOpt < strideRange->first ||
            *strideOpt >= strideRange->second)
          return false;
      }
      auto sizeOpt = getConstantIntValue(sizes[d]);
      if (!sizeOpt || *sizeOpt <= 1)
        return false;
      auto strideAtDimOpt = getConstantIntValue(strides[d]);
      auto lastSizeOpt = getConstantIntValue(sizes[sizes.size() - 1]);
      int64_t innerBlock = 1;
      if (strideAtDimOpt && lastSizeOpt && *strideAtDimOpt == *lastSizeOpt)
        innerBlock = *lastSizeOpt;
      int64_t chunkSz = *sizeOpt * innerBlock;
      int64_t shimOff = shimIdx * chunkSz;
      int64_t actual =
          std::max(int64_t(0), std::min(chunkSz, dimActualLast - shimOff));
      return actual > 0 && actual < chunkSz;
    };

    if (checkDim(defaultDim))
      return defaultDim;
    for (int64_t d = 0; d < (int64_t)sizes.size(); ++d) {
      if (d == defaultDim)
        continue;
      if (checkDim(d))
        return d;
    }
    return -1;
  }

  // Modify sizes on a channel op for a boundary partition.
  void reduceChannelSizes(air::ChannelInterface chOp, ShimPadInfo &info) {
    OpBuilder builder(chOp);
    auto sizes = chOp.getMixedSizes();
    if (sizes.empty() || info.padDimIdx >= (int64_t)sizes.size())
      return;

    SmallVector<OpFoldResult> newSizes(sizes);
    newSizes[info.padDimIdx] = builder.getIndexAttr(info.actualForShim);
    chOp.setMixedSizes(newSizes);
  }

  // Add pad_after on an L2->L1 channel.put (segment level, memtile MM2S).
  void addMemtilePadding(air::ChannelPutOp putOp, int64_t padDimIdx,
                         int64_t padAmount) {
    auto sizes = putOp.getMixedSizes();
    int numDims = sizes.size();
    SmallVector<int32_t> padBefore(numDims, 0);
    SmallVector<int32_t> padAfter(numDims, 0);
    padAfter[padDimIdx] = padAmount;
    putOp->setAttr("pad_before",
                   DenseI32ArrayAttr::get(putOp.getContext(), padBefore));
    putOp->setAttr("pad_after",
                   DenseI32ArrayAttr::get(putOp.getContext(), padAfter));
  }

  // Erase an op that may wait on async dependencies. A wait_all in its
  // place waits on them instead: asynchronously, standing in for the op's
  // token, or, for an op without one, blocking as the op did.
  static void eraseAsyncOp(Operation *op) {
    auto asyncOp = cast<air::AsyncOpInterface>(op);
    Value token = asyncOp.getAsyncToken();
    auto deps = asyncOp.getAsyncDependencies();
    if (token || !deps.empty()) {
      OpBuilder builder(op);
      auto waitAll = air::WaitAllOp::create(
          builder, op->getLoc(),
          token ? air::AsyncTokenType::get(op->getContext()) : Type(), deps);
      if (token)
        token.replaceAllUsesWith(waitAll.getAsyncToken());
    }
    op->erase();
  }

  // An offset as `base + constant`: base is null for a constant offset.
  static std::pair<Value, int64_t> splitOffset(OpFoldResult offset) {
    if (auto c = getConstantIntValue(offset))
      return {Value(), *c};
    Value v = cast<Value>(offset);
    // The base is split in turn, so that a constant base folds into the
    // constant: 0 and 0 + 16 then have the same (null) base.
    auto plus = [](OpFoldResult base, int64_t c) {
      auto [b, k] = splitOffset(base);
      return std::make_pair(b, k + c);
    };
    if (auto add = v.getDefiningOp<arith::AddIOp>()) {
      if (auto c = getConstantIntValue(add.getRhs()))
        return plus(add.getLhs(), *c);
      if (auto c = getConstantIntValue(add.getLhs()))
        return plus(add.getRhs(), *c);
    }
    // affine.apply of x + c, as air-split-l2-memref offsets its parts.
    if (auto apply = v.getDefiningOp<affine::AffineApplyOp>()) {
      auto bin =
          dyn_cast<AffineBinaryOpExpr>(apply.getAffineMap().getResult(0));
      if (apply->getNumOperands() == 1 && bin &&
          bin.getKind() == AffineExprKind::Add &&
          isa<AffineDimExpr, AffineSymbolExpr>(bin.getLHS()))
        if (auto c = dyn_cast<AffineConstantExpr>(bin.getRHS()))
          return plus(apply->getOperand(0), c.getValue());
    }
    return {v, 0};
  }

  // The segment's channel.put feeding `getOp`: same channel, same constant
  // indices. Null unless there is exactly one.
  static air::ChannelPutOp findSegmentPut(air::LaunchOp launch,
                                          air::ChannelGetOp getOp) {
    auto indexValues = [](OperandRange indices) {
      SmallVector<std::optional<int64_t>> v;
      for (Value i : indices)
        v.push_back(getConstantIntValue(i));
      return v;
    };
    auto want = indexValues(getOp.getIndices());
    if (llvm::any_of(want, [](auto v) { return !v; }))
      return nullptr;
    air::ChannelPutOp found;
    int count = 0;
    launch.walk([&](air::ChannelPutOp putOp) {
      if (!putOp->getParentOfType<air::SegmentOp>() ||
          putOp.getChanName() != getOp.getChanName() ||
          indexValues(putOp.getIndices()) != want)
        return;
      found = putOp;
      ++count;
    });
    return count == 1 ? found : nullptr;
  }

  // A boundary tile computes a whole tile, but only the rows and columns
  // inside the actual sizes belong to the output. Shrink the output's L2->L3
  // transfers to those; a whole tile would write into the next row and past
  // the end of the buffer. A shim whose part of the tile lies entirely
  // outside the output transfers nothing and is removed.
  //
  // The output is what the launch's L3 channel.gets write, C[M][N] in row-major
  // order, or C[M] when the N tile is 1. Each get moves a block of it: the
  // whole tile, or one of `parts` equal slices of it along M or N. A slice's
  // place in the tile is read from its L3 offset along the sliced dimension:
  // the gets' offsets there must be one base plus 0, size, 2 * size, and so on.
  // M and N are told apart by the block's sizes; a square block needs exactly
  // one dimension of unit stride in L3, which is N.
  void clipOutputForChannels(air::LaunchOp launch, bool padM, bool padN,
                             int64_t mActualLast, int64_t nActualLast,
                             int64_t tileM, int64_t tileN) {
    llvm::MapVector<StringRef, SmallVector<air::ChannelGetOp>> outGets;
    launch.walk([&](air::ChannelGetOp getOp) {
      if (getOp->getParentOfType<air::SegmentOp>())
        return;
      auto memrefType = dyn_cast<BaseMemRefType>(getOp.getMemref().getType());
      if (memrefType && getMemorySpace(memrefType) == air::MemorySpace::L3)
        outGets[getOp.getChanName()].push_back(getOp);
    });

    for (auto &[chanName, gets] : outGets) {
      int64_t parts = gets.size();
      // Erased after the loop: each get's place in the tile is read from the
      // offsets of all of them.
      SmallVector<Operation *> outside;
      for (air::ChannelGetOp getOp : gets) {
        auto sizes = getOp.getMixedSizes();
        auto strides = getOp.getMixedStrides();
        std::optional<int64_t> s0, s1;
        bool flat = sizes.size() == 1 && tileN == 1;
        if (sizes.size() == 2) {
          s0 = getConstantIntValue(sizes[0]);
          s1 = getConstantIntValue(sizes[1]);
        } else if (flat) {
          s0 = getConstantIntValue(sizes[0]);
          s1 = 1;
        }
        if (!s0 || !s1) {
          getOp.emitWarning("air-split-launch-for-padding: output transfer "
                            "is not a constant 2-D block; not clipped");
          continue;
        }
        auto fits = [&](int64_t size, int64_t tile) {
          return size == tile || size * parts == tile;
        };
        bool mFirst = fits(*s0, tileM) && fits(*s1, tileN);
        bool mSecond = fits(*s1, tileM) && fits(*s0, tileN);
        int64_t dimM;
        if (flat && mFirst) {
          dimM = 0;
        } else if (mFirst && mSecond) {
          auto unit = [&](unsigned d) {
            auto stride = getConstantIntValue(strides[d]);
            return stride && *stride == 1;
          };
          if (unit(0) == unit(1)) {
            getOp.emitWarning("air-split-launch-for-padding: square output "
                              "block without exactly one unit-stride "
                              "dimension; not clipped");
            continue;
          }
          dimM = unit(1) ? 0 : 1;
        } else if (mFirst || mSecond) {
          dimM = mFirst ? 0 : 1;
        } else {
          getOp.emitWarning("air-split-launch-for-padding: output block ")
              << *s0 << "x" << *s1 << " matches neither " << tileM << "x"
              << tileN << " nor a shim's part of it; not clipped";
          continue;
        }
        int64_t dimN = 1 - dimM;
        int64_t sizeM = dimM == 0 ? *s0 : *s1;
        int64_t sizeN = dimN == 0 ? *s0 : *s1;

        // Where the slice starts in the tile, from the offsets of all the
        // channel's gets along the sliced dimension.
        int64_t startM = 0, startN = 0;
        if (sizeM < tileM || sizeN < tileN) {
          std::optional<int64_t> start;
          if (sizeM == tileM || sizeN == tileN) {
            unsigned d = sizeM < tileM ? dimM : dimN;
            int64_t size = sizeM < tileM ? sizeM : sizeN;
            auto [base, step] = splitOffset(getOp.getMixedOffsets()[d]);
            SmallVector<int64_t> steps;
            bool sameBase = true;
            for (air::ChannelGetOp other : gets) {
              auto offsets = other.getMixedOffsets();
              if (offsets.size() != sizes.size()) {
                sameBase = false;
                break;
              }
              auto [b, c] = splitOffset(offsets[d]);
              sameBase &= b == base;
              steps.push_back(c);
            }
            int64_t first = *llvm::min_element(steps);
            llvm::sort(steps);
            bool evenSlices = llvm::all_of(llvm::enumerate(steps), [&](auto e) {
              return e.value() == first + int64_t(e.index()) * size;
            });
            if (sameBase && evenSlices)
              start = step - first;
          }
          if (!start) {
            getOp.emitWarning("air-split-launch-for-padding: cannot tell "
                              "which slice of the tile this output transfer "
                              "moves; not clipped");
            continue;
          }
          (sizeM < tileM ? startM : startN) = *start;
        }
        auto inside = [](int64_t actual, int64_t start, int64_t size) {
          return std::max(int64_t(0), std::min(size, actual - start));
        };
        int64_t rows = padM ? inside(mActualLast, startM, sizeM) : sizeM;
        int64_t cols = padN ? inside(nActualLast, startN, sizeN) : sizeN;
        if (rows == sizeM && cols == sizeN)
          continue;

        air::ChannelPutOp putOp = findSegmentPut(launch, getOp);
        auto l2Type = putOp ? dyn_cast<MemRefType>(putOp.getMemref().getType())
                            : MemRefType();
        auto putSizes =
            putOp ? putOp.getMixedSizes() : SmallVector<OpFoldResult>();
        bool wholeBuffer = putSizes.empty() && l2Type &&
                           l2Type.getLayout().isIdentity() &&
                           l2Type.getRank() == (int64_t)sizes.size() &&
                           l2Type.getDimSize(0) == *s0 &&
                           (flat || l2Type.getDimSize(1) == *s1);
        bool sameBlock = putSizes.size() == sizes.size() &&
                         getConstantIntValue(putSizes[0]) == s0 &&
                         (flat || getConstantIntValue(putSizes[1]) == s1);
        if (!wholeBuffer && !sameBlock) {
          getOp.emitWarning("air-split-launch-for-padding: no L2 put that "
                            "sends this output block whole; not clipped");
          continue;
        }

        if (rows == 0 || cols == 0) {
          outside.push_back(getOp);
          outside.push_back(putOp);
          continue;
        }

        OpBuilder builder(getOp);
        SmallVector<OpFoldResult> clipped(2);
        clipped[dimM] = builder.getIndexAttr(rows);
        clipped[dimN] = builder.getIndexAttr(cols);
        if (flat)
          clipped.resize(1);
        getOp.setMixedSizes(clipped);
        if (wholeBuffer) {
          SmallVector<OpFoldResult> zeros(clipped.size(),
                                          builder.getIndexAttr(0));
          SmallVector<OpFoldResult> unit = {builder.getIndexAttr(*s1),
                                            builder.getIndexAttr(1)};
          if (flat)
            unit.erase(unit.begin());
          putOp.setMixedOffsets(zeros);
          putOp.setMixedStrides(unit);
        }
        putOp.setMixedSizes(clipped);
      }
      for (Operation *op : outside)
        eraseAsyncOp(op);
    }
  }

  // Clone an air.launch and specialize it for a boundary partition.
  air::LaunchOp cloneAndSpecializeLaunch(air::LaunchOp origLaunch,
                                         OpBuilder &builder, Location loc,
                                         int64_t fixedDimM, int64_t fixedDimN,
                                         int64_t interiorM, int64_t interiorN,
                                         StringRef suffix) {
    unsigned numDims = origLaunch.getSizeOperands().size();
    SmallVector<int64_t> newSizes(numDims);
    for (unsigned i = 0; i < numDims; i++) {
      if (i == 0)
        newSizes[i] = fixedDimM >= 0 ? 1 : interiorM;
      else if (i == 1)
        newSizes[i] = fixedDimN >= 0 ? 1 : interiorN;
      else {
        auto origSzOpt = getConstantIntValue(origLaunch.getSizeOperands()[i]);
        if (!origSzOpt)
          return origLaunch;
        newSizes[i] = *origSzOpt;
      }
    }

    SmallVector<Value> newSizeVals;
    for (unsigned i = 0; i < numDims; i++)
      newSizeVals.push_back(
          arith::ConstantIndexOp::create(builder, loc, newSizes[i]));

    auto clonedOp = cast<air::LaunchOp>(builder.clone(*origLaunch));

    {
      auto sizeRange = clonedOp.getSizeOperands();
      unsigned sizeBegin = sizeRange.getBeginOperandIndex();
      for (unsigned i = 0; i < numDims; i++)
        clonedOp->setOperand(sizeBegin + i, newSizeVals[i]);
    }

    auto &bodyBlock = clonedOp.getBody().front();
    unsigned numIds = numDims;
    OpBuilder bodyBuilder = OpBuilder::atBlockBegin(&bodyBlock);
    if (fixedDimM >= 0 && numIds > 0) {
      Value mConst =
          arith::ConstantIndexOp::create(bodyBuilder, loc, fixedDimM);
      bodyBlock.getArgument(0).replaceAllUsesWith(mConst);
    }
    if (fixedDimN >= 0 && numIds > 1) {
      Value nConst =
          arith::ConstantIndexOp::create(bodyBuilder, loc, fixedDimN);
      bodyBlock.getArgument(1).replaceAllUsesWith(nConst);
    }

    for (unsigned i = 0; i < numDims; i++) {
      Value szConst =
          arith::ConstantIndexOp::create(bodyBuilder, loc, newSizes[i]);
      bodyBlock.getArgument(numIds + i).replaceAllUsesWith(szConst);
    }

    clonedOp.walk([&](air::SegmentOp segOp) {
      if (auto name = segOp.getSymName()) {
        segOp.setSymName((*name + suffix).str());
      }
    });

    // Clone channel declarations and rename references.
    auto module = clonedOp->getParentOfType<ModuleOp>();
    DenseMap<StringRef, std::string> chanRenameMap;

    clonedOp.walk([&](air::ChannelEndInterface chOp) {
      auto chanName = chOp.getChanName();
      if (chanRenameMap.count(chanName))
        return;
      std::string newName = (chanName + suffix).str();
      chanRenameMap[chanName] = newName;
    });

    OpBuilder moduleBuilder = OpBuilder::atBlockEnd(module.getBody());
    for (auto &[origName, newName] : chanRenameMap) {
      auto origChanOp = module.lookupSymbol<air::ChannelOp>(origName);
      if (!origChanOp)
        continue;
      if (module.lookupSymbol<air::ChannelOp>(newName))
        continue;
      moduleBuilder.setInsertionPointAfter(origChanOp);
      auto clonedChan = cast<air::ChannelOp>(moduleBuilder.clone(*origChanOp));
      clonedChan.setSymName(newName);
    }

    clonedOp.walk([&](air::ChannelEndInterface chOp) {
      auto it = chanRenameMap.find(chOp.getChanName());
      if (it != chanRenameMap.end()) {
        chOp->setAttr("chan_name",
                      FlatSymbolRefAttr::get(chOp->getContext(), it->second));
      }
    });

    return clonedOp;
  }

  // ===--------------------------------------------------------------------===//
  // Multi-launch mode (existing AIE-path behavior)
  // ===--------------------------------------------------------------------===//

  void runMultiLaunchMode() {
    auto module = getOperation();

    SmallVector<air::LaunchOp> launchOps;
    module.walk([&](air::LaunchOp op) { launchOps.push_back(op); });

    for (auto launchOp : launchOps) {
      auto actualSizesAttr =
          launchOp->getAttrOfType<DenseI64ArrayAttr>("air.actual_sizes");
      if (!actualSizesAttr)
        continue;
      auto actualSizes = actualSizesAttr.asArrayRef();

      auto launchIds = launchOp.getIds();
      if (launchIds.size() < 2 || actualSizes.size() < 2)
        continue;

      int64_t actualM = actualSizes[0];
      int64_t actualN = actualSizes[1];
      if (actualM == 0 && actualN == 0)
        continue;

      int64_t tileM = inferTileSize(launchOp, 0);
      int64_t tileN = inferTileSize(launchOp, 1);

      if ((actualM > 0 && tileM <= 0) || (actualN > 0 && tileN <= 0)) {
        launchOp.emitError("air-split-launch-for-padding: could not infer tile "
                           "sizes from launch body offset computations");
        return signalPassFailure();
      }

      int64_t mRem = actualM > 0 ? (actualM % tileM) : 0;
      int64_t nRem = actualN > 0 ? (actualN % tileN) : 0;
      if (!mRem && !nRem)
        continue;

      auto sizeOperands = launchOp.getSizeOperands();
      auto launchMOpt = getConstantIntValue(sizeOperands[0]);
      auto launchNOpt = getConstantIntValue(sizeOperands[1]);
      if (!launchMOpt || !launchNOpt)
        continue;
      int64_t launchM = *launchMOpt;
      int64_t launchN = *launchNOpt;

      [[maybe_unused]] int64_t mActualLast =
          mRem ? (actualM - (launchM - 1) * tileM) : tileM;
      [[maybe_unused]] int64_t nActualLast =
          nRem ? (actualN - (launchN - 1) * tileN) : tileN;

      OpBuilder builder(launchOp);
      Location loc = launchOp.getLoc();

      auto padLoc = getEffectivePadLocation();
      auto opKind = detectOpKind(launchOp);

      inferInputRoles(launchOp);

      auto applyPadding = [&](air::LaunchOp boundary, bool padM, bool padN) {
        if (opKind == OpKind::Channel)
          clipOutputForChannels(boundary, padM, padN, mActualLast, nActualLast,
                                tileM, tileN);
        if (padLoc == PadLocation::Source) {
          if (opKind == OpKind::Channel)
            addSourcePaddingForChannels(boundary, padM, padN, mActualLast,
                                        nActualLast, tileM, tileN);
          else
            addSourcePaddingForDma(boundary, padM, padN, mActualLast,
                                   nActualLast, tileM, tileN);
        } else {
          if (opKind == OpKind::Channel)
            addMemtilePaddingForChannels(boundary, padM, padN, mActualLast,
                                         nActualLast);
          else
            addMemtilePaddingForDma(boundary, padM, padN, mActualLast,
                                    nActualLast);
        }
      };

      int64_t interiorM = mRem ? (launchM - 1) : launchM;
      int64_t interiorN = nRem ? (launchN - 1) : launchN;

      if (interiorM > 0 && interiorN > 0) {
        auto interior = cloneAndSpecializeLaunch(
            launchOp, builder, loc, /*fixedDimM=*/-1, /*fixedDimN=*/-1,
            interiorM, interiorN, "_interior");
        (void)interior;
      }
      if (mRem && interiorN > 0) {
        auto mBound = cloneAndSpecializeLaunch(
            launchOp, builder, loc, /*fixedDimM=*/launchM - 1,
            /*fixedDimN=*/-1, 1, interiorN, "_m_boundary");
        applyPadding(mBound, /*padM=*/true, /*padN=*/false);
      }
      if (nRem && interiorM > 0) {
        auto nBound = cloneAndSpecializeLaunch(
            launchOp, builder, loc, /*fixedDimM=*/-1,
            /*fixedDimN=*/launchN - 1, interiorM, 1, "_n_boundary");
        applyPadding(nBound, /*padM=*/false, /*padN=*/true);
      }
      if (mRem && nRem) {
        auto corner = cloneAndSpecializeLaunch(
            launchOp, builder, loc, /*fixedDimM=*/launchM - 1,
            /*fixedDimN=*/launchN - 1, 1, 1, "_corner");
        applyPadding(corner, /*padM=*/true, /*padN=*/true);
      }

      launchOp.erase();
    }
  }

  // ===--------------------------------------------------------------------===//
  // Single-launch mode (GPU-path: scf.if on block indices)
  // ===--------------------------------------------------------------------===//

  void runSingleLaunchMode() {
    auto module = getOperation();

    SmallVector<LaunchOp> launchOps;
    module.walk([&](LaunchOp op) { launchOps.push_back(op); });

    for (auto launchOp : launchOps) {
      auto actualSizesAttr =
          launchOp->getAttrOfType<DenseI64ArrayAttr>("air.actual_sizes");
      if (!actualSizesAttr)
        continue;
      auto actualSizes = SmallVector<int64_t>(actualSizesAttr.asArrayRef());

      // Single-launch mode only supports dma_memcpy_nd ops.
      if (detectOpKind(launchOp) == OpKind::Channel) {
        launchOp.emitError(
            "air-split-launch-for-padding: single-launch mode does not "
            "support air.channel.put/get ops; use split-mode=multi-launch");
        return signalPassFailure();
      }

      auto launchIds = launchOp.getIds();
      if (launchIds.empty() || actualSizes.empty())
        continue;

      int64_t actualM = actualSizes[0];
      int64_t actualN = (actualSizes.size() >= 2) ? actualSizes[1] : 0;
      if (actualM == 0 && actualN == 0)
        continue;

      bool has2D = (launchIds.size() >= 2 && actualSizes.size() >= 2);

      int64_t tileM = inferTileSize(launchOp, 0);
      int64_t tileN = has2D ? inferTileSize(launchOp, 1) : 1;

      if (actualM > 0 && tileM <= 0) {
        launchOp.emitError("air-split-launch-for-padding: could not infer M "
                           "tile size from launch body");
        return signalPassFailure();
      }
      if (actualN > 0 && tileN <= 0) {
        launchOp.emitError("air-split-launch-for-padding: could not infer N "
                           "tile size from launch body");
        return signalPassFailure();
      }

      int64_t mRem = actualM > 0 ? (actualM % tileM) : 0;
      int64_t nRem = (has2D && actualN > 0) ? (actualN % tileN) : 0;
      if (!mRem && !nRem)
        continue;

      auto sizeOperands = launchOp.getSizeOperands();
      auto launchMOpt = getConstantIntValue(sizeOperands[0]);
      if (!launchMOpt)
        continue;
      int64_t launchM = *launchMOpt;
      int64_t launchN = 1;
      if (has2D) {
        auto launchNOpt = getConstantIntValue(sizeOperands[1]);
        if (!launchNOpt)
          continue;
        launchN = *launchNOpt;
      }

      int64_t mActualLast = mRem ? (actualM - (launchM - 1) * tileM) : tileM;
      int64_t nActualLast = nRem ? (actualN - (launchN - 1) * tileN) : tileN;

      int64_t interiorM = mRem ? (launchM - 1) : launchM;
      int64_t interiorN = nRem ? (launchN - 1) : launchN;

      OpBuilder builder(launchOp);
      Location loc = launchOp.getLoc();

      Block &origBody = launchOp.getBody().front();
      auto ids = launchOp.getIds();

      auto *terminator = origBody.getTerminator();

      // Before cloning replaces the block indices with constants.
      inferInputRoles(launchOp);

      // Partition body ops into branch-invariant (hoistable) and
      // branch-varying (cloneable). An op is branch-varying if any of its
      // operands transitively depend on a block index that differs across
      // partitions. Hoistable ops are emitted once before the scf.if tree;
      // only cloneable ops are duplicated into each branch.
      DenseSet<Value> branchVarying;
      branchVarying.insert(ids[0]); // blockM
      if (has2D)
        branchVarying.insert(ids[1]); // blockN

      SmallVector<Operation *> hoistableOps, cloneableOps;
      for (auto &op : origBody) {
        if (&op == terminator)
          continue;
        bool dependsOnBranch = llvm::any_of(op.getOperands(), [&](Value v) {
          return branchVarying.contains(v);
        });
        if (dependsOnBranch) {
          cloneableOps.push_back(&op);
          for (Value r : op.getResults())
            branchVarying.insert(r);
        } else {
          hoistableOps.push_back(&op);
        }
      }

      builder.setInsertionPoint(terminator);

      Value blockM = ids[0];
      Value blockN = has2D ? Value(ids[1]) : Value();

      Value interiorMConst =
          arith::ConstantIndexOp::create(builder, loc, interiorM);
      Value isMInterior = arith::CmpIOp::create(
          builder, loc, arith::CmpIPredicate::ult, blockM, interiorMConst);

      auto createNInteriorCond = [&](OpBuilder &b) -> Value {
        Value nc = arith::ConstantIndexOp::create(b, loc, interiorN);
        return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, blockN,
                                     nc);
      };

      // Clone only branch-varying ops into a partition, optionally replacing
      // block IDs with constants and adding pad_after to boundary DMAs.
      // Hoistable ops remain before the scf.if tree and are visible to all
      // branches without cloning.
      auto cloneAndPad = [&](OpBuilder &ifBuilder, int64_t fixedM,
                             int64_t fixedN, bool padM, bool padN) {
        IRMapping mapping;
        if (fixedM >= 0) {
          Value cst = arith::ConstantIndexOp::create(ifBuilder, loc, fixedM);
          mapping.map(ids[0], cst);
        }
        if (has2D && fixedN >= 0) {
          Value cst = arith::ConstantIndexOp::create(ifBuilder, loc, fixedN);
          mapping.map(ids[1], cst);
        }

        for (auto *op : cloneableOps) {
          if (auto *blockTerm = ifBuilder.getInsertionBlock()->getTerminator())
            ifBuilder.setInsertionPoint(blockTerm);
          ifBuilder.clone(*op, mapping);
        }

        if (padM || padN) {
          Block *currentBlock = ifBuilder.getInsertionBlock();
          SmallVector<DmaMemcpyNdOp> dmas;
          currentBlock->walk([&](DmaMemcpyNdOp dma) { dmas.push_back(dma); });
          for (auto dmaOp : dmas) {
            unsigned argIdx = traceFuncArgIdx(dmaOp.getSrcMemref());
            if (skipInput(argIdx, padM, padN))
              continue;

            bool isA = roleOf(argIdx)->alongM;
            int64_t tileSize = isA ? tileM : tileN;
            int64_t actualLast = isA ? mActualLast : nActualLast;

            auto srcSizes = dmaOp.getMixedSrcSizes();
            if (srcSizes.empty())
              continue;

            // The pad dimension traced from the offsets, else dim 0.
            int64_t padDimIdx = std::max<int64_t>(roleOf(argIdx)->l3PadDim, 0);
            if (padDimIdx >= (int64_t)srcSizes.size())
              continue;

            int64_t padAmount = tileSize - actualLast;
            if (padAmount <= 0)
              continue;

            OpBuilder dmaBuilder(dmaOp);
            auto actualAttr = dmaBuilder.getIndexAttr(actualLast);
            SmallVector<OpFoldResult> newSrcSizes(srcSizes);
            newSrcSizes[padDimIdx] = actualAttr;
            dmaOp.setMixedSrcSizes(newSrcSizes);
            // The padding is sent with the data: the destination keeps the
            // whole tile and receives both.

            int64_t numDims = srcSizes.size();
            SmallVector<int32_t> padBefore(numDims, 0);
            SmallVector<int32_t> padAfter(numDims, 0);
            padAfter[padDimIdx] = padAmount;
            dmaOp->setAttr("pad_before", DenseI32ArrayAttr::get(
                                             dmaOp.getContext(), padBefore));
            dmaOp->setAttr("pad_after", DenseI32ArrayAttr::get(
                                            dmaOp.getContext(), padAfter));
          }
        }
      };

      // Build the scf.if tree.
      if (mRem && nRem) {
        auto outerIf = scf::IfOp::create(builder, loc, /*types=*/TypeRange{},
                                         isMInterior, /*withElse=*/true);

        {
          OpBuilder thenBuilder =
              OpBuilder::atBlockTerminator(&outerIf.getThenRegion().front());
          Value isNInt1 = createNInteriorCond(thenBuilder);
          auto innerIf = scf::IfOp::create(thenBuilder, loc, TypeRange{},
                                           isNInt1, /*withElse=*/true);
          {
            OpBuilder ib =
                OpBuilder::atBlockTerminator(&innerIf.getThenRegion().front());
            cloneAndPad(ib, -1, -1, false, false);
          }
          {
            OpBuilder ib =
                OpBuilder::atBlockTerminator(&innerIf.getElseRegion().front());
            cloneAndPad(ib, -1, launchN - 1, false, true);
          }
        }

        {
          OpBuilder elseBuilder =
              OpBuilder::atBlockTerminator(&outerIf.getElseRegion().front());
          Value isNInt2 = createNInteriorCond(elseBuilder);
          auto innerIf = scf::IfOp::create(elseBuilder, loc, TypeRange{},
                                           isNInt2, /*withElse=*/true);
          {
            OpBuilder ib =
                OpBuilder::atBlockTerminator(&innerIf.getThenRegion().front());
            cloneAndPad(ib, launchM - 1, -1, true, false);
          }
          {
            OpBuilder ib =
                OpBuilder::atBlockTerminator(&innerIf.getElseRegion().front());
            cloneAndPad(ib, launchM - 1, launchN - 1, true, true);
          }
        }
      } else if (mRem) {
        auto ifOp = scf::IfOp::create(builder, loc, TypeRange{}, isMInterior,
                                      /*withElse=*/true);
        {
          OpBuilder ib =
              OpBuilder::atBlockTerminator(&ifOp.getThenRegion().front());
          cloneAndPad(ib, -1, -1, false, false);
        }
        {
          OpBuilder ib =
              OpBuilder::atBlockTerminator(&ifOp.getElseRegion().front());
          cloneAndPad(ib, launchM - 1, -1, true, false);
        }
      } else if (nRem) {
        Value isNInt = createNInteriorCond(builder);
        auto ifOp = scf::IfOp::create(builder, loc, TypeRange{}, isNInt,
                                      /*withElse=*/true);
        {
          OpBuilder ib =
              OpBuilder::atBlockTerminator(&ifOp.getThenRegion().front());
          cloneAndPad(ib, -1, -1, false, false);
        }
        {
          OpBuilder ib =
              OpBuilder::atBlockTerminator(&ifOp.getElseRegion().front());
          cloneAndPad(ib, -1, launchN - 1, false, true);
        }
      }

      // Erase the original branch-varying ops (now duplicated inside scf.if).
      // Hoistable ops remain in the launch body, before the scf.if tree.
      for (auto *op : llvm::reverse(cloneableOps))
        op->erase();
    }
  }

  // ===--------------------------------------------------------------------===//
  // Source-level padding helpers
  // ===--------------------------------------------------------------------===//

  void addSourcePaddingForDma(air::LaunchOp launch, bool padM, bool padN,
                              int64_t mActualLast, int64_t nActualLast,
                              int64_t tileM, int64_t tileN) {
    launch.walk([&](air::DmaMemcpyNdOp dmaOp) {
      unsigned argIdx = traceFuncArgIdx(dmaOp.getSrcMemref());
      if (skipInput(argIdx, padM, padN))
        return;

      bool isA = roleOf(argIdx)->alongM;
      int64_t tileSize = isA ? tileM : tileN;
      int64_t actualLast = isA ? mActualLast : nActualLast;

      auto srcSizes = dmaOp.getMixedSrcSizes();
      if (srcSizes.empty())
        return;

      int64_t padDimIdx = -1;
      for (unsigned i = 0; i < srcSizes.size(); ++i) {
        auto sizeOpt = getConstantIntValue(srcSizes[i]);
        if (sizeOpt && *sizeOpt == tileSize) {
          padDimIdx = i;
          break;
        }
      }
      if (padDimIdx < 0)
        return;

      int64_t padAmount = tileSize - actualLast;
      if (padAmount <= 0)
        return;

      OpBuilder builder(dmaOp);
      SmallVector<OpFoldResult> newSrcSizes(srcSizes);
      newSrcSizes[padDimIdx] = builder.getIndexAttr(actualLast);
      dmaOp.setMixedSrcSizes(newSrcSizes);

      int64_t numDims = srcSizes.size();
      SmallVector<int32_t> padBefore(numDims, 0);
      SmallVector<int32_t> padAfter(numDims, 0);
      padAfter[padDimIdx] = padAmount;
      dmaOp->setAttr("pad_before",
                     DenseI32ArrayAttr::get(dmaOp.getContext(), padBefore));
      dmaOp->setAttr("pad_after",
                     DenseI32ArrayAttr::get(dmaOp.getContext(), padAfter));
    });
  }

  void addSourcePaddingForChannels(air::LaunchOp launch, bool padM, bool padN,
                                   int64_t mActualLast, int64_t nActualLast,
                                   int64_t tileM, int64_t tileN) {
    launch.walk([&](air::ChannelPutOp putOp) {
      unsigned argIdx = traceFuncArgIdx(putOp.getMemref());
      if (skipInput(argIdx, padM, padN))
        return;

      bool isA = roleOf(argIdx)->alongM;
      int64_t tileSize = isA ? tileM : tileN;
      int64_t actualLast = isA ? mActualLast : nActualLast;

      auto sizes = putOp.getMixedSizes();
      if (sizes.empty())
        return;

      int64_t padDimIdx = -1;
      for (unsigned i = 0; i < sizes.size(); ++i) {
        auto sizeOpt = getConstantIntValue(sizes[i]);
        if (sizeOpt && *sizeOpt == tileSize) {
          padDimIdx = i;
          break;
        }
      }
      if (padDimIdx < 0)
        return;

      int64_t padAmount = tileSize - actualLast;
      if (padAmount <= 0)
        return;

      OpBuilder builder(putOp);
      SmallVector<OpFoldResult> newSizes(sizes);
      newSizes[padDimIdx] = builder.getIndexAttr(actualLast);
      putOp.setMixedSizes(newSizes);

      int64_t numDims = sizes.size();
      SmallVector<int32_t> padBefore(numDims, 0);
      SmallVector<int32_t> padAfter(numDims, 0);
      padAfter[padDimIdx] = padAmount;
      putOp->setAttr("pad_before",
                     DenseI32ArrayAttr::get(putOp.getContext(), padBefore));
      putOp->setAttr("pad_after",
                     DenseI32ArrayAttr::get(putOp.getContext(), padAfter));
    });
  }

  // ===--------------------------------------------------------------------===//
  // Memtile padding helpers
  // ===--------------------------------------------------------------------===//

  // Finds the access pattern dimension that steps along dimension `dim` of
  // `bufType`. If several do, the one with the largest stride is taken and
  // the others must stay within one of its steps. Returns that pattern
  // dimension, the buffer rows one of its steps covers, and the first row the
  // pattern touches. None if no dimension walks `dim` or a value is not
  // constant.
  static std::optional<std::tuple<int64_t, int64_t, int64_t>>
  walkOfDim(MemRefType bufType, int64_t dim, ArrayRef<OpFoldResult> offsets,
            ArrayRef<OpFoldResult> sizes, ArrayRef<OpFoldResult> strides) {
    auto range = strideRangeOfMemrefDim(bufType, dim);
    if (!range)
      return std::nullopt;
    int64_t padDim = -1, start = 0, outer = 0;
    SmallVector<std::pair<int64_t, int64_t>> walking; // stride, size
    for (auto [d, size] : llvm::enumerate(sizes)) {
      auto stride = getConstantIntValue(strides[d]);
      auto sz = getConstantIntValue(size);
      if (!stride || !sz)
        return std::nullopt;
      if (d < offsets.size()) {
        auto off = getConstantIntValue(offsets[d]);
        if (!off)
          return std::nullopt;
        start += *off * *stride;
      }
      if (*sz > 1 && *stride >= range->first && *stride < range->second) {
        // This dimension also walks the next outer one; not supported.
        if (*stride * *sz > range->second)
          return std::nullopt;
        walking.push_back({*stride, *sz});
        if (padDim < 0 || *stride > outer) {
          padDim = d;
          outer = *stride;
        }
      }
    }
    if (padDim < 0)
      return std::nullopt;
    for (auto [stride, sz] : walking)
      if (stride != outer && stride * sz > outer)
        return std::nullopt;
    int64_t extent = bufType.getShape()[dim];
    return std::make_tuple(padDim, outer / range->first,
                           (start / range->first) % extent);
  }

  // Shrinks `getOp`, an L3->L2 get that fills part of an L2 buffer, to the
  // rows along pad.dim that lie inside the matrix. This matches Step 4, which
  // shrinks the put on the other end.
  void cutGetOfL2Buffer(air::ChannelGetOp getOp, const L2PadInfo &pad) {
    if (pad.actual >= pad.extent || pad.actual <= 0)
      return;
    auto bufType = dyn_cast<MemRefType>(getOp.getMemref().getType());
    SmallVector<OpFoldResult> offsets = getOp.getMixedOffsets();
    SmallVector<OpFoldResult> sizes = getOp.getMixedSizes();
    SmallVector<OpFoldResult> strides = getOp.getMixedStrides();
    if (!bufType || !bufType.hasStaticShape())
      return;
    OpBuilder attrs(getOp);
    // Empty offsets mean all zeros.
    if (offsets.empty())
      offsets.assign(sizes.size(), attrs.getIndexAttr(0));
    // The canonicalizer may have folded a contiguous run of whole rows into
    // a single dimension (size n, stride 1, offset o). Expand it back to the
    // buffer's shape, leading unit dimensions left out, so that the padded
    // dimension can be found.
    ArrayRef<int64_t> shape = bufType.getShape();
    while (!shape.empty() && shape.front() == 1)
      shape = shape.drop_front();
    if (sizes.size() == 1 && shape.size() > 1 &&
        getConstantIntValue(strides[0]) == 1) {
      auto o = getConstantIntValue(offsets[0]);
      auto n = getConstantIntValue(sizes[0]);
      int64_t row = 1;
      for (int64_t e : shape.drop_front())
        row *= e;
      if (o && n && *o % row == 0 && *n % row == 0) {
        offsets = {attrs.getIndexAttr(*o / row)};
        sizes = {attrs.getIndexAttr(*n / row)};
        strides = {attrs.getIndexAttr(row)};
        int64_t inner = row;
        for (int64_t e : shape.drop_front()) {
          inner /= e;
          offsets.push_back(attrs.getIndexAttr(0));
          sizes.push_back(attrs.getIndexAttr(e));
          strides.push_back(attrs.getIndexAttr(inner));
        }
      }
    }
    // Merge neighbouring pattern dimensions that both walk pad.dim and
    // together cover one contiguous run of its rows (blocks of rows, then the
    // rows of a block), so that the cut can end inside a block.
    auto range = strideRangeOfMemrefDim(bufType, pad.dim);
    if (!range)
      return;
    for (size_t i = 0; i + 1 < sizes.size();) {
      auto so = getConstantIntValue(strides[i]);
      auto si = getConstantIntValue(strides[i + 1]);
      auto no = getConstantIntValue(sizes[i]);
      auto ni = getConstantIntValue(sizes[i + 1]);
      auto oo = getConstantIntValue(offsets[i]);
      auto oi = getConstantIntValue(offsets[i + 1]);
      auto walks = [&](int64_t s) {
        return s >= range->first && s < range->second;
      };
      if (!so || !si || !no || !ni || !oo || !oi || !walks(*so) ||
          !walks(*si) || *so != *si * *ni) {
        ++i;
        continue;
      }
      offsets[i] = attrs.getIndexAttr(*oo * *ni + *oi);
      sizes[i] = attrs.getIndexAttr(*no * *ni);
      strides[i] = attrs.getIndexAttr(*si);
      offsets.erase(offsets.begin() + i + 1);
      sizes.erase(sizes.begin() + i + 1);
      strides.erase(strides.begin() + i + 1);
    }
    auto walk = walkOfDim(bufType, pad.dim, offsets, sizes, strides);
    if (!walk)
      return;
    auto [d, step, row] = *walk;
    int64_t full = *getConstantIntValue(sizes[d]);
    int64_t rows =
        std::max(int64_t(0), std::min(full * step, pad.actual - row));
    int64_t cut = llvm::divideCeilSigned(rows, step);
    if (cut == full || cut <= 0)
      return;
    // The put sends exactly `rows` rows; a get of whole steps would wait for
    // more.
    if (cut * step != rows) {
      getOp.emitOpError("cannot receive ")
          << rows << " rows of the padded dimension in steps of " << step;
      signalPassFailure();
      return;
    }
    OpBuilder builder(getOp);
    Location loc = getOp.getLoc();
    auto values = [&](ArrayRef<OpFoldResult> fs) {
      SmallVector<Value> out;
      for (OpFoldResult f : fs)
        out.push_back(getValueOrCreateConstantIndexOp(builder, loc, f));
      return out;
    };
    sizes[d] = builder.getIndexAttr(cut);
    auto newGet = air::ChannelGetOp::create(
        builder, loc,
        getOp.getAsyncToken() ? getOp.getAsyncToken().getType() : Type(),
        getOp.getAsyncDependencies(), getOp.getChanName(), getOp.getIndices(),
        getOp.getMemref(), values(offsets), values(sizes), values(strides),
        getOp.getPadBeforeAttr(), getOp.getPadAfterAttr());
    newGet->setAttrs(getOp->getDiscardableAttrDictionary());
    if (getOp.getAsyncToken())
      getOp.getAsyncToken().replaceAllUsesWith(newGet.getAsyncToken());
    getOp.erase();
  }

  // Give `op`, which moves the whole of a rank-1 buffer without an access
  // pattern, the pattern that says so (offset 0, the buffer's length, stride
  // 1), for the padding to shrink. A rank-2 buffer has its own path (Step 5).
  template <typename ChannelOp>
  static void spellOutWholeBuffer(ChannelOp op) {
    auto type = dyn_cast<MemRefType>(op.getMemref().getType());
    if (!op.getMixedSizes().empty() || !type || type.getRank() != 1 ||
        !type.hasStaticShape())
      return;
    OpBuilder builder(op);
    op.setMixedOffsets({builder.getIndexAttr(0)});
    op.setMixedSizes({builder.getIndexAttr(type.getDimSize(0))});
    op.setMixedStrides({builder.getIndexAttr(1)});
  }

  // Pads `putOp`, an L2->L1 put from an L2 buffer with known padding `pad`.
  // The pattern dimension that walks pad.dim is cut to the rows inside the
  // matrix, counted from where the put starts, and the rest is zero padded.
  void padPutOfL2Buffer(air::ChannelPutOp putOp, const L2PadInfo &pad,
                        int64_t shimIdx) {
    if (pad.actual >= pad.extent || pad.actual <= 0)
      return;
    // A put that is already padded (the last block of a K loop) is left
    // alone: its rows past the matrix only feed outputs that are not stored.
    if (putOp.getPadAfterAttr() || putOp.getPadBeforeAttr())
      return;
    auto bufType = dyn_cast<MemRefType>(putOp.getMemref().getType());
    auto sizes = putOp.getMixedSizes();
    auto walk = walkOfDim(bufType, pad.dim, putOp.getMixedOffsets(), sizes,
                          putOp.getMixedStrides());
    if (!walk)
      return;
    auto [padDim, step, row] = *walk;
    int64_t fullBlocks = *getConstantIntValue(sizes[padDim]);
    int64_t actualRows =
        std::max(int64_t(0), std::min(fullBlocks * step, pad.actual - row));
    int64_t actualBlocks = llvm::divideCeilSigned(actualRows, step);
    int64_t padBlocks = fullBlocks - actualBlocks;
    if (padBlocks <= 0 || actualBlocks <= 0)
      return;
    if (padBlocks > 31) {
      putOp.emitRemark("memtile padding of ")
          << padBlocks << " blocks exceeds hardware limit of 31; "
          << "host-side zero-padded buffers required for this shim";
      return;
    }
    ShimPadInfo info{shimIdx, fullBlocks, actualBlocks, padBlocks, padDim};
    reduceChannelSizes(cast<air::ChannelInterface>(putOp.getOperation()), info);
    addMemtilePadding(putOp, padDim, padBlocks);
  }

  void addMemtilePaddingForChannels(air::LaunchOp launch, bool padM, bool padN,
                                    int64_t mActualLast, int64_t nActualLast) {
    // Step 1: Build mapping from L3 channel names to the inputs they read.
    DenseMap<StringRef, unsigned> chanToArgIdx;
    launch.walk([&](air::ChannelPutOp putOp) {
      if (putOp->getParentOfType<air::SegmentOp>())
        return;
      auto memrefType = dyn_cast<BaseMemRefType>(putOp.getMemref().getType());
      if (memrefType && getMemorySpace(memrefType) == air::MemorySpace::L3) {
        unsigned argIdx = traceFuncArgIdx(putOp.getMemref());
        chanToArgIdx[putOp.getChanName()] = argIdx;
      }
    });

    // The L3->L2 puts, by channel and shim index.
    DenseMap<std::pair<StringRef, int64_t>, SmallVector<air::ChannelPutOp>>
        l3Puts;
    launch.walk([&](air::ChannelPutOp putOp) {
      if (putOp->getParentOfType<air::SegmentOp>() ||
          !chanToArgIdx.count(putOp.getChanName()))
        return;
      int64_t shimIdx = 0;
      if (!putOp.getIndices().empty()) {
        auto idx = getConstantIntValue(putOp.getIndices()[0]);
        if (!idx)
          return;
        shimIdx = *idx;
      }
      l3Puts[{putOp.getChanName(), shimIdx}].push_back(putOp);
    });

    // Where each L3->L2 put starts along its padded dimension, relative to
    // the first of its channel: from the constant parts of their offsets
    // there, when they share the rest. A channel can split its tile along
    // another dimension (K), and then its shims all start at 0.
    DenseMap<Operation *, int64_t> startInTile;
    DenseMap<Operation *, OpFoldResult> firstOffset;
    {
      llvm::MapVector<StringRef,
                      SmallVector<std::tuple<Operation *, Value, int64_t>>>
          byChannel;
      launch.walk([&](air::ChannelPutOp putOp) {
        if (putOp->getParentOfType<air::SegmentOp>() ||
            !chanToArgIdx.count(putOp.getChanName()))
          return;
        unsigned argIdx = chanToArgIdx.lookup(putOp.getChanName());
        if (!roleOf(argIdx))
          return;
        auto offsets = putOp.getMixedOffsets();
        auto strides = putOp.getMixedStrides();
        int64_t d = l3PadDimOf(argIdx, offsets.size());
        if (d < 0 || d >= (int64_t)offsets.size() ||
            d >= (int64_t)strides.size())
          return;
        // A put that repeats along the dimension (stride 0) does not move
        // along it.
        auto stride = getConstantIntValue(strides[d]);
        if (!stride || *stride == 0)
          return;
        auto [base, c] = splitOffset(offsets[d]);
        byChannel[putOp.getChanName()].push_back({putOp, base, c});
      });
      for (auto &[name, puts] : byChannel) {
        Value base = std::get<1>(puts.front());
        if (llvm::any_of(puts, [&](auto &p) { return std::get<1>(p) != base; }))
          continue;
        auto &firstPut = *llvm::min_element(puts, [](auto &a, auto &b) {
          return std::get<2>(a) < std::get<2>(b);
        });
        int64_t first = std::get<2>(firstPut);
        auto firstOp = cast<air::ChannelPutOp>(std::get<0>(firstPut));
        unsigned argIdx = chanToArgIdx.lookup(name);
        int64_t d = l3PadDimOf(argIdx, firstOp.getMixedOffsets().size());
        for (auto &[op, b, c] : puts) {
          startInTile[op] = c - first;
          firstOffset[op] = firstOp.getMixedOffsets()[d];
        }
      }
    }

    // A shim whose part of the tile lies entirely outside the matrix reads
    // the tile's first part instead, as the first shim does (cut as that one
    // is): it moves data inside the matrix, and its DMAs and locks stay as
    // they are. Its cores compute outputs that are not stored.
    DenseSet<std::pair<StringRef, int64_t>> outsideShims;
    DominanceInfo dominance(launch);
    for (auto &[key, puts] : l3Puts) {
      unsigned argIdx = chanToArgIdx.lookup(key.first);
      if (skipInput(argIdx, padM, padN))
        continue;
      int64_t actualLast = roleOf(argIdx)->alongM ? mActualLast : nActualLast;
      auto outside = [&](air::ChannelPutOp put) {
        auto start = startInTile.find(put);
        if (start == startInTile.end() || start->second < actualLast)
          return false;
        // The first part's offset must be in scope at the put.
        auto v = dyn_cast<Value>(firstOffset.lookup(put));
        return !v || dominance.properlyDominates(v, put);
      };
      if (puts.empty() || !llvm::all_of(puts, outside))
        continue;
      for (air::ChannelPutOp put : puts) {
        SmallVector<OpFoldResult> offsets = put.getMixedOffsets();
        offsets[l3PadDimOf(argIdx, offsets.size())] = firstOffset.lookup(put);
        put.setMixedOffsets(offsets);
      }
      outsideShims.insert(key);
    }
    auto effectiveShim = [&](air::ChannelInterface op) -> int64_t {
      int64_t shim = 0;
      if (!op.getIndices().empty())
        if (auto idx = getConstantIntValue(op.getIndices()[0]))
          shim = *idx;
      return outsideShims.contains({op.getChanName(), shim}) ? 0 : shim;
    };

    // Step 2: Map L2 buffers to their source input via segment-level gets,
    // and, where an L3->L2 put shows it, to their padding.
    DenseMap<Value, unsigned> l2BufToArgIdx;
    DenseMap<Value, int64_t> l2BufToShimIdx;
    DenseMap<Value, L2PadInfo> l2BufToPad;
    // L2 buffers some get writes out of order (a transpose): the put's
    // dimensions then do not line up with the buffer's.
    DenseSet<Value> reordered;
    auto inOrder = [](air::ChannelGetOp getOp) {
      std::optional<int64_t> prev;
      for (OpFoldResult stride : getOp.getMixedStrides()) {
        auto s = getConstantIntValue(stride);
        if (!s || (prev && *s > *prev))
          return false;
        prev = s;
      }
      return true;
    };
    launch.walk([&](air::ChannelGetOp getOp) {
      if (!getOp->getParentOfType<air::SegmentOp>())
        return;
      if (!chanToArgIdx.count(getOp.getChanName()))
        return;
      unsigned argIdx = chanToArgIdx.lookup(getOp.getChanName());
      l2BufToArgIdx[getOp.getMemref()] = argIdx;
      auto indices = getOp.getIndices();
      if (!indices.empty()) {
        auto shimIdxOpt = getConstantIntValue(indices[0]);
        if (shimIdxOpt)
          l2BufToShimIdx[getOp.getMemref()] =
              effectiveShim(cast<air::ChannelInterface>(getOp.getOperation()));
      }
      int64_t shimIdx = l2BufToShimIdx.lookup(getOp.getMemref());
      if (!roleOf(argIdx))
        return;
      // Padding a buffer filled out of order would need the padded dimension
      // traced through the get's pattern, which is not done: such a buffer
      // is rejected rather than cut along the wrong dimension.
      auto reject = [&](const L2PadInfo &info) {
        if (info.actual <= 0 || info.actual >= info.extent)
          return;
        getOp.emitOpError("fills an L2 buffer that needs padding out of order");
        signalPassFailure();
      };
      if (!inOrder(getOp))
        reordered.insert(getOp.getMemref());
      if (auto it = l2BufToPad.find(getOp.getMemref());
          it != l2BufToPad.end()) {
        if (reordered.contains(getOp.getMemref()))
          reject(it->second);
        return;
      }
      bool isA = roleOf(argIdx)->alongM;
      // A channel can carry several transfers into the buffer (the steps of
      // a K loop, then its partial last step). The first one that covers the
      // whole padded dimension is used.
      int64_t ownShim = 0;
      if (!indices.empty())
        if (auto idx = getConstantIntValue(indices[0]))
          ownShim = *idx;
      for (air::ChannelPutOp put :
           l3Puts.lookup({getOp.getChanName(), ownShim})) {
        int64_t padDimIdx = l3PadDimOf(argIdx, put.getMixedSizes().size());
        if (auto info = l2PadInfo(
                put, dyn_cast<MemRefType>(getOp.getMemref().getType()),
                padDimIdx, shimIdx, isA ? mActualLast : nActualLast)) {
          if (reordered.contains(getOp.getMemref()))
            reject(*info);
          else
            l2BufToPad[getOp.getMemref()] = *info;
          break;
        }
      }
    });

    // Step 3: Add padding on L2->L1 channel.put ops.
    launch.walk([&](air::ChannelPutOp putOp) {
      if (!putOp->getParentOfType<air::SegmentOp>())
        return;
      Value srcBuf = putOp.getMemref();
      auto it = l2BufToArgIdx.find(srcBuf);
      if (it == l2BufToArgIdx.end())
        return;

      unsigned argIdx = it->second;
      if (skipInput(argIdx, padM, padN))
        return;
      bool isA = roleOf(argIdx)->alongM;

      auto shimIt = l2BufToShimIdx.find(srcBuf);
      if (shimIt == l2BufToShimIdx.end())
        return;
      int64_t shimIdx = shimIt->second;

      if (l2BufToPad.count(srcBuf))
        spellOutWholeBuffer(putOp);
      auto sizes = putOp.getMixedSizes();
      auto strides = putOp.getMixedStrides();
      if (sizes.empty() || strides.empty())
        return;

      if (auto padIt = l2BufToPad.find(srcBuf); padIt != l2BufToPad.end()) {
        padPutOfL2Buffer(putOp, padIt->second, shimIdx);
        return;
      }

      int64_t dimActualLast = isA ? mActualLast : nActualLast;
      // Pad the pattern dimension that walks the padded buffer dimension
      // (the one Step 5 clips on the L3->L2 get). Sizes alone are ambiguous
      // when another pattern dimension has the same extent, so match strides
      // as well.
      std::optional<std::pair<int64_t, int64_t>> strideRange;
      if (auto bufType = dyn_cast<MemRefType>(srcBuf.getType())) {
        if (bufType.hasStaticShape() && bufType.getRank() >= 2) {
          int64_t padDimInMemref = findPadDimInMemrefShape(
              bufType.getShape(), shimIdx, dimActualLast,
              /*searchForward=*/isA);
          strideRange = strideRangeOfMemrefDim(bufType, padDimInMemref);
        }
      }
      int64_t l2l1PadDimIdx =
          findPadDimInChannelSizes(sizes, strides, shimIdx, dimActualLast,
                                   /*defaultDim=*/1, strideRange);
      if (l2l1PadDimIdx < 0 || l2l1PadDimIdx >= (int64_t)sizes.size())
        return;

      auto fullBlocksOpt = getConstantIntValue(sizes[l2l1PadDimIdx]);
      if (!fullBlocksOpt)
        return;
      int64_t fullBlocks = *fullBlocksOpt;

      auto strideAtPadDimOpt = getConstantIntValue(strides[l2l1PadDimIdx]);
      auto lastSizeOpt = getConstantIntValue(sizes[sizes.size() - 1]);
      int64_t innerBlockSize = 1;
      if (strideAtPadDimOpt && lastSizeOpt &&
          *strideAtPadDimOpt == *lastSizeOpt)
        innerBlockSize = *lastSizeOpt;

      int64_t l3ChunkSize = fullBlocks * innerBlockSize;
      int64_t shimOffset = shimIdx * l3ChunkSize;
      int64_t actualForShim = std::max(
          int64_t(0), std::min(l3ChunkSize, dimActualLast - shimOffset));

      if (actualForShim >= l3ChunkSize || actualForShim <= 0)
        return;

      int64_t actualBlocks =
          llvm::divideCeilSigned(actualForShim, innerBlockSize);
      int64_t padBlocks = fullBlocks - actualBlocks;
      if (padBlocks <= 0)
        return;
      if (padBlocks > 31) {
        putOp.emitRemark("memtile padding of ")
            << padBlocks << " blocks exceeds hardware limit of 31; "
            << "host-side zero-padded buffers required for this shim";
        return;
      }

      ShimPadInfo info{shimIdx, fullBlocks, actualBlocks, padBlocks,
                       l2l1PadDimIdx};
      reduceChannelSizes(cast<air::ChannelInterface>(putOp.getOperation()),
                         info);
      addMemtilePadding(putOp, l2l1PadDimIdx, padBlocks);
    });

    // Step 4: Reduce L3->L2 channel.put sizes.
    launch.walk([&](air::ChannelPutOp putOp) {
      if (putOp->getParentOfType<air::SegmentOp>())
        return;
      if (!chanToArgIdx.count(putOp.getChanName()))
        return;
      unsigned argIdx = chanToArgIdx.lookup(putOp.getChanName());
      if (skipInput(argIdx, padM, padN))
        return;

      auto info = computeShimPadInfo(
          cast<air::ChannelInterface>(putOp.getOperation()), argIdx,
          mActualLast, nActualLast,
          effectiveShim(cast<air::ChannelInterface>(putOp.getOperation())));
      if (!info || info->actualForShim >= info->chunkSize ||
          info->actualForShim <= 0)
        return;

      reduceChannelSizes(cast<air::ChannelInterface>(putOp.getOperation()),
                         *info);
    });

    // Step 5: Add explicit sizes/strides to L3->L2 channel.get.
    SmallVector<S2MMReplaceInfo> getsToReplace;
    SmallVector<std::pair<air::ChannelGetOp, L2PadInfo>> getsToCut;
    launch.walk([&](air::ChannelGetOp getOp) {
      if (!getOp->getParentOfType<air::SegmentOp>())
        return;
      if (!chanToArgIdx.count(getOp.getChanName()))
        return;
      unsigned argIdx = chanToArgIdx.lookup(getOp.getChanName());
      if (skipInput(argIdx, padM, padN))
        return;
      if (l2BufToPad.count(getOp.getMemref()))
        spellOutWholeBuffer(getOp);
      if (!getOp.getMixedSizes().empty()) {
        // A get that fills part of the buffer (the partial last step of a K
        // loop). Its rows past the matrix, which the put no longer sends,
        // are cut.
        if (auto padIt = l2BufToPad.find(getOp.getMemref());
            padIt != l2BufToPad.end())
          getsToCut.push_back({getOp, padIt->second});
        return;
      }
      bool isA = roleOf(argIdx)->alongM;
      auto memrefType = dyn_cast<MemRefType>(getOp.getMemref().getType());
      if (!memrefType || memrefType.getRank() < 2)
        return;

      auto shape = memrefType.getShape();
      int64_t dimActualLast = isA ? mActualLast : nActualLast;

      auto shimIt = l2BufToShimIdx.find(getOp.getMemref());
      int64_t shimIdx = 0;
      if (shimIt != l2BufToShimIdx.end())
        shimIdx = shimIt->second;

      int64_t padDimInMemref, actualForShim, chunkSize;
      if (auto padIt = l2BufToPad.find(getOp.getMemref());
          padIt != l2BufToPad.end()) {
        padDimInMemref = padIt->second.dim;
        actualForShim = padIt->second.actual;
        chunkSize = padIt->second.extent;
      } else {
        padDimInMemref = findPadDimInMemrefShape(shape, shimIdx, dimActualLast,
                                                 /*searchForward=*/isA);
        if (padDimInMemref < 0)
          return;
        chunkSize = shape[padDimInMemref];
        int64_t shimOffset = shimIdx * chunkSize;
        actualForShim = std::max(
            int64_t(0), std::min(chunkSize, dimActualLast - shimOffset));
      }
      if (actualForShim >= chunkSize || actualForShim <= 0)
        return;

      getsToReplace.push_back({getOp, padDimInMemref, shimIdx, actualForShim});
    });
    for (auto [getOp, pad] : getsToCut)
      cutGetOfL2Buffer(getOp, pad);
    for (auto &replaceInfo : getsToReplace) {
      auto getOp = replaceInfo.getOp;
      auto memrefType = cast<MemRefType>(getOp.getMemref().getType());
      auto shape = memrefType.getShape();
      int64_t rank = memrefType.getRank();

      OpBuilder builder(getOp);
      Location loc = getOp.getLoc();

      SmallVector<Value> offsets, sizes, strides;
      for (int64_t d = 0; d < rank; ++d) {
        offsets.push_back(arith::ConstantIndexOp::create(builder, loc, 0));
        int64_t dimSize = (d == replaceInfo.padDimInMemref)
                              ? replaceInfo.actualForShim
                              : shape[d];
        sizes.push_back(arith::ConstantIndexOp::create(builder, loc, dimSize));
        int64_t stride = 1;
        for (int64_t j = d + 1; j < rank; ++j)
          stride *= shape[j];
        strides.push_back(arith::ConstantIndexOp::create(builder, loc, stride));
      }

      auto newGet = air::ChannelGetOp::create(
          builder, loc,
          getOp.getAsyncToken() ? getOp.getAsyncToken().getType() : Type(),
          getOp.getAsyncDependencies(), getOp.getChanName(), getOp.getIndices(),
          getOp.getMemref(), offsets, sizes, strides,
          /*pad_before=*/DenseI32ArrayAttr(),
          /*pad_after=*/DenseI32ArrayAttr());
      // Only discardable attrs carry over: the inherent ones (the static
      // offset/size/stride arrays and operandSegmentSizes) describe the access
      // pattern just built above and must not be overwritten by the old op's.
      newGet->setAttrs(getOp->getDiscardableAttrDictionary());
      if (getOp.getAsyncToken())
        getOp.getAsyncToken().replaceAllUsesWith(newGet.getAsyncToken());
      getOp.erase();
    }
  }

  void addMemtilePaddingForDma(air::LaunchOp launch, bool padM, bool padN,
                               int64_t mActualLast, int64_t nActualLast) {
    // Step 1: Map L3->L2 DMAs to arg indices.
    DenseMap<Value, unsigned> l2BufToArgIdx;
    launch.walk([&](air::DmaMemcpyNdOp dmaOp) {
      if (dmaOp->getParentOfType<air::SegmentOp>())
        return;
      auto srcType = dyn_cast<BaseMemRefType>(dmaOp.getSrcMemref().getType());
      if (!srcType || getMemorySpace(srcType) != air::MemorySpace::L3)
        return;
      unsigned argIdx = traceFuncArgIdx(dmaOp.getSrcMemref());
      l2BufToArgIdx[dmaOp.getDstMemref()] = argIdx;
    });

    // Step 2: Trace L2 buffers through segment hierarchy.
    DenseMap<Value, Value> segArgToLaunchL2;
    launch.walk([&](air::SegmentOp segOp) {
      auto kernelOperands = segOp.getKernelOperands();
      auto kernelBodyArgs = segOp.getKernelArguments();
      for (unsigned i = 0; i < kernelOperands.size(); ++i) {
        if (l2BufToArgIdx.count(kernelOperands[i]))
          segArgToLaunchL2[kernelBodyArgs[i]] = kernelOperands[i];
      }
    });

    // Step 3: Add padding on L2->L1 DMA ops.
    launch.walk([&](air::DmaMemcpyNdOp dmaOp) {
      if (!dmaOp->getParentOfType<air::SegmentOp>())
        return;
      auto srcType = dyn_cast<BaseMemRefType>(dmaOp.getSrcMemref().getType());
      auto dstType = dyn_cast<BaseMemRefType>(dmaOp.getDstMemref().getType());
      if (!srcType || !dstType)
        return;
      if (getMemorySpace(srcType) != air::MemorySpace::L2 ||
          getMemorySpace(dstType) != air::MemorySpace::L1)
        return;

      Value srcBuf = dmaOp.getSrcMemref();
      auto segIt = segArgToLaunchL2.find(srcBuf);
      if (segIt != segArgToLaunchL2.end())
        srcBuf = segIt->second;
      auto argIt = l2BufToArgIdx.find(srcBuf);
      if (argIt == l2BufToArgIdx.end())
        return;

      unsigned argIdx = argIt->second;
      if (skipInput(argIdx, padM, padN))
        return;
      bool isA = roleOf(argIdx)->alongM;

      int64_t dimActualLast = isA ? mActualLast : nActualLast;

      auto sizes = dmaOp.getMixedSrcSizes();
      auto strides = dmaOp.getMixedSrcStrides();
      if (sizes.empty() || strides.empty())
        return;

      int64_t l2l1PadDimIdx = l3PadDimOf(argIdx, sizes.size());
      if (l2l1PadDimIdx < 0 || l2l1PadDimIdx >= (int64_t)sizes.size())
        return;

      auto fullBlocksOpt = getConstantIntValue(sizes[l2l1PadDimIdx]);
      if (!fullBlocksOpt)
        return;
      int64_t fullBlocks = *fullBlocksOpt;

      int64_t actualBlocks = dimActualLast;
      if (actualBlocks >= fullBlocks || actualBlocks <= 0)
        return;

      int64_t padBlocks = fullBlocks - actualBlocks;
      if (padBlocks <= 0)
        return;
      if (padBlocks > 31) {
        dmaOp.emitRemark("memtile padding of ")
            << padBlocks << " blocks exceeds hardware limit of 31; "
            << "host-side zero-padded buffers required for this shim";
        return;
      }

      OpBuilder builder(dmaOp);
      SmallVector<OpFoldResult> newSizes(sizes);
      newSizes[l2l1PadDimIdx] = builder.getIndexAttr(actualBlocks);
      dmaOp.setMixedSrcSizes(newSizes);

      int64_t numDims = sizes.size();
      SmallVector<int32_t> padBefore(numDims, 0);
      SmallVector<int32_t> padAfter(numDims, 0);
      padAfter[l2l1PadDimIdx] = padBlocks;
      dmaOp->setAttr("pad_before",
                     DenseI32ArrayAttr::get(dmaOp.getContext(), padBefore));
      dmaOp->setAttr("pad_after",
                     DenseI32ArrayAttr::get(dmaOp.getContext(), padAfter));
    });

    // Step 4: Reduce L3->L2 DMA src_sizes.
    launch.walk([&](air::DmaMemcpyNdOp dmaOp) {
      if (dmaOp->getParentOfType<air::SegmentOp>())
        return;
      auto srcType = dyn_cast<BaseMemRefType>(dmaOp.getSrcMemref().getType());
      if (!srcType || getMemorySpace(srcType) != air::MemorySpace::L3)
        return;
      unsigned argIdx = traceFuncArgIdx(dmaOp.getSrcMemref());
      if (skipInput(argIdx, padM, padN))
        return;

      auto info =
          computeShimPadInfoForDma(dmaOp, argIdx, mActualLast, nActualLast);
      if (!info || info->actualForShim >= info->chunkSize ||
          info->actualForShim <= 0)
        return;

      OpBuilder builder(dmaOp);
      SmallVector<OpFoldResult> newSizes = dmaOp.getMixedSrcSizes();
      newSizes[info->padDimIdx] = builder.getIndexAttr(info->actualForShim);
      dmaOp.setMixedSrcSizes(newSizes);
    });

    // Step 5: Add explicit dst sizes/strides to L3->L2 DMAs, at segment or
    // launch level: Step 4 shrank their source, and the destination takes
    // the same elements, the padding coming later from the L2->L1 side.
    struct DmaS2MMInfo {
      air::DmaMemcpyNdOp dmaOp;
      int64_t padDimInMemref;
      int64_t actualForShim;
    };
    SmallVector<DmaS2MMInfo> dmasToFixup;

    launch.walk([&](air::DmaMemcpyNdOp dmaOp) {
      auto dstType = dyn_cast<BaseMemRefType>(dmaOp.getDstMemref().getType());
      auto srcType = dyn_cast<BaseMemRefType>(dmaOp.getSrcMemref().getType());
      if (!dstType || !srcType)
        return;
      if (getMemorySpace(dstType) != air::MemorySpace::L2 ||
          getMemorySpace(srcType) != air::MemorySpace::L3)
        return;
      if (!dmaOp.getMixedDstSizes().empty())
        return;

      Value dstBuf = dmaOp.getDstMemref();
      auto segIt = segArgToLaunchL2.find(dstBuf);
      Value launchBuf =
          (segIt != segArgToLaunchL2.end()) ? segIt->second : dstBuf;
      auto argIt = l2BufToArgIdx.find(launchBuf);
      if (argIt == l2BufToArgIdx.end())
        return;
      unsigned argIdx = argIt->second;
      if (skipInput(argIdx, padM, padN))
        return;
      bool isA = roleOf(argIdx)->alongM;

      auto memrefType = dyn_cast<MemRefType>(dmaOp.getDstMemref().getType());
      if (!memrefType || memrefType.getRank() < 2)
        return;
      auto shape = memrefType.getShape();
      int64_t dimActualLast = isA ? mActualLast : nActualLast;
      int64_t shimIdx = 0;

      int64_t padDimInMemref = findPadDimInMemrefShape(
          shape, shimIdx, dimActualLast, /*searchForward=*/isA);
      if (padDimInMemref < 0)
        return;

      int64_t chunkSize = shape[padDimInMemref];
      int64_t shimOffset = shimIdx * chunkSize;
      int64_t actualForShim =
          std::max(int64_t(0), std::min(chunkSize, dimActualLast - shimOffset));
      if (actualForShim >= chunkSize || actualForShim <= 0)
        return;

      dmasToFixup.push_back({dmaOp, padDimInMemref, actualForShim});
    });

    for (auto &info : dmasToFixup) {
      auto dmaOp = info.dmaOp;
      auto memrefType = cast<MemRefType>(dmaOp.getDstMemref().getType());
      auto shape = memrefType.getShape();
      int64_t rank = memrefType.getRank();

      OpBuilder builder(dmaOp);
      Location loc = dmaOp.getLoc();

      SmallVector<OpFoldResult> offsets, sizes, strides;
      for (int64_t d = 0; d < rank; ++d) {
        offsets.push_back(builder.getIndexAttr(0));
        int64_t dimSize =
            (d == info.padDimInMemref) ? info.actualForShim : shape[d];
        sizes.push_back(builder.getIndexAttr(dimSize));
        int64_t stride = 1;
        for (int64_t j = d + 1; j < rank; ++j)
          stride *= shape[j];
        strides.push_back(builder.getIndexAttr(stride));
      }

      SmallVector<Type, 1> resultTypes;
      if (dmaOp.getAsyncToken())
        resultTypes.push_back(dmaOp.getAsyncToken().getType());
      auto newDma = air::DmaMemcpyNdOp::create(
          builder, loc, resultTypes, dmaOp.getAsyncDependencies(),
          dmaOp.getDstMemref(), offsets, sizes, strides, dmaOp.getSrcMemref(),
          dmaOp.getMixedSrcOffsets(), dmaOp.getMixedSrcSizes(),
          dmaOp.getMixedSrcStrides(),
          /*pad_before=*/DenseI32ArrayAttr(),
          /*pad_after=*/DenseI32ArrayAttr());
      // Only discardable attrs carry over: the inherent ones (the static
      // offset/size/stride arrays and operandSegmentSizes) describe the access
      // pattern just built above and must not be overwritten by the old op's.
      newDma->setAttrs(dmaOp->getDiscardableAttrDictionary());
      if (dmaOp.getAsyncToken())
        dmaOp.getAsyncToken().replaceAllUsesWith(newDma.getAsyncToken());
      dmaOp.erase();
    }
  }

  // ===--------------------------------------------------------------------===//
  // Entry point
  // ===--------------------------------------------------------------------===//

  void runOnOperation() override {
    if (clSplitMode == "multi-launch") {
      runMultiLaunchMode();
    } else if (clSplitMode == "single-launch") {
      if (clPadLocation == "memtile" && !clUseDmaMemcpy) {
        getOperation().emitError(
            "air-split-launch-for-padding: split-mode=single-launch does not "
            "support pad-location=memtile; use pad-location=source");
        return signalPassFailure();
      }
      runSingleLaunchMode();
    } else {
      getOperation().emitError(
          "air-split-launch-for-padding: invalid split-mode '")
          << clSplitMode << "'; expected 'multi-launch' or 'single-launch'";
      return signalPassFailure();
    }
  }
};

std::unique_ptr<mlir::Pass> createAIRSplitLaunchForPadding() {
  return std::make_unique<AIRSplitLaunchForPadding>();
}
std::unique_ptr<OperationPass<ModuleOp>>
createAIRSplitLaunchForPadding(const AIRSplitLaunchForPaddingOptions &options) {
  return std::make_unique<AIRSplitLaunchForPadding>(options);
}

} // namespace air
} // namespace xilinx
