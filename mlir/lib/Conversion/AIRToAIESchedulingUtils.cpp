//===- AIRToAIESchedulingUtils.cpp ------------------------------*- C++ -*-===//
//
// Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "air/Conversion/AIRToAIESchedulingUtils.h"
#include "air/Util/Dependency.h"
#include "air/Util/Util.h"

#include "aie/Dialect/AIE/Transforms/AIEPlacer.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/LoopLikeInterface.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallSet.h"

#include <limits>
#include <mutex>
#include <numeric>
#include <set>

#define DEBUG_TYPE "air-to-aie-scheduling-utils"

using namespace mlir;

namespace xilinx {

FailureOr<bool> air::isTileInbound(air::MemcpyInterface memcpyOp,
                                   air::MemorySpace tileMemSpace) {
  if (memcpyOp.getSrcMemref() && memcpyOp.getDstMemref()) {
    auto src_memory_space = air::getMemorySpace(
        llvm::cast<BaseMemRefType>(memcpyOp.getSrcMemref().getType()));
    auto dst_memory_space = air::getMemorySpace(
        llvm::cast<BaseMemRefType>(memcpyOp.getDstMemref().getType()));
    if (src_memory_space && *src_memory_space == tileMemSpace)
      return false;
    else if (dst_memory_space && *dst_memory_space == tileMemSpace)
      return true;
    memcpyOp->emitOpError(
        "neither src nor dst use the tile's memory space, indicating a "
        "potential error in the compilation workflow.");
    return failure();
  } else if (!memcpyOp.getSrcMemref() && memcpyOp.getDstMemref()) {
    return true;
  } else
    return false;
}
FailureOr<bool> air::isTileOutbound(air::MemcpyInterface memcpyOp,
                                    air::MemorySpace tileMemSpace) {
  auto isTileInbRes = isTileInbound(memcpyOp, tileMemSpace);
  if (failed(isTileInbRes))
    return failure();
  return !(*isTileInbRes);
}

AIE::TileOp air::getPhysTileOpOrNull(AIE::DeviceOp aie_device, int col,
                                     int row) {
  for (auto t : aie_device.getOps<AIE::TileOp>()) {
    if (t.colIndex() == col && t.rowIndex() == row)
      return t;
  }
  return nullptr;
}

// get tileop using physical coordinates
AIE::TileOp air::getPhysTileOp(AIE::DeviceOp aie_device, int col, int row) {
  auto t = getPhysTileOpOrNull(aie_device, col, row);
  if (t)
    return t;

  OpBuilder builder(aie_device);

  builder.setInsertionPointToStart(aie_device.getBody());
  for (auto &o : aie_device.getBody()->getOperations()) {
    // Skip past both physical and logical tile ops so the new TileOp lands
    // after them (preserves stable ordering for downstream consumers like
    // getMemtilesFromDeviceOp that index by IR position).
    if (isa<AIE::TileOp, AIE::LogicalTileOp>(o))
      builder.setInsertionPointAfter(&o);
    else
      break;
  }
  return AIE::TileOp::create(builder, UnknownLoc::get(aie_device.getContext()),
                             col, row);
}

AIE::LockOp air::allocateLockOp(AIE::DeviceOp aie_device, AIE::TileLike tile,
                                int init, int id, StringAttr name) {
  AIE::LockOp lock = nullptr;
  std::set<int> ids;
  Operation *tileOp = tile.getOperation();
  // Each (logical or physical) tile owns its own lock-ID space. The
  // aie-place-tiles pass is invoked with merge-ltos=false from aircc, so
  // distinct LTOs never collapse onto a shared physical tile — no need
  // to reserve IDs across other LTOs.
  // The tile's locks are among its users. Of several locks with `id`, the
  // last in the IR is kept.
  for (Operation *user : tileOp->getResult(0).getUsers()) {
    auto l = dyn_cast<AIE::LockOp>(user);
    if (!l || l.getTile().getDefiningOp() != tileOp ||
        !l.getLockID().has_value())
      continue;
    auto i = l.getLockIDValue();
    if (i == id && (!lock || (lock->getBlock() == l->getBlock() &&
                              lock->isBeforeInBlock(l))))
      lock = l;
    ids.insert(i);
  }

  if (lock)
    return lock;

  int new_id = 0;
  if (id > 0)
    new_id = id;
  else {
    while (ids.count(new_id))
      new_id++;
  }

  OpBuilder b(aie_device);
  Operation *t = tileOp;
  // Walk past contiguous tile defining ops (TileOp or LogicalTileOp) so the
  // new lock lands after them.
  while (t->getNextNode() &&
         isa<AIE::TileOp, AIE::LogicalTileOp>(t->getNextNode()))
    t = t->getNextNode();
  b.setInsertionPointAfter(t);
  auto lockOp = AIE::LockOp::create(b, tileOp->getLoc(), tileOp->getResult(0),
                                    new_id, init);
  if (name)
    lockOp->setAttr(SymbolTable::getSymbolAttrName(), name);
  return lockOp;
}

std::stringstream air::generateBufferNameInStringStream(StringRef prefix,
                                                        uint64_t &BufferId,
                                                        mlir::StringAttr attr,
                                                        int x, int y) {

  // if a symbol name was passed in, use it to make
  // the buffer symbol name as "sym_name_x_y",
  // otherwise we'll make a generic symbol name "bufN"
  std::stringstream ss;
  if (attr) {
    if (x >= 0 && y >= 0)
      ss << attr.getValue().str() << "_" << x << "_" << y;
    else
      ss << attr.getValue().str() << BufferId++;
  } else {
    ss << prefix.str() << BufferId++;
  }
  return ss;
}

AIE::ExternalBufferOp air::allocateExternalBufferOp(uint64_t &BufferId,
                                                    MemRefType memrefTy,
                                                    AIE::DeviceOp device,
                                                    mlir::StringAttr attr,
                                                    int x, int y) {

  auto builder = OpBuilder::atBlockBegin(device.getBody());
  AIE::ExternalBufferOp bufferOp = AIE::ExternalBufferOp::create(
      builder, builder.getUnknownLoc(), memrefTy, nullptr, nullptr);

  std::stringstream ss =
      generateBufferNameInStringStream("extBuf", BufferId, attr, x, y);
  bufferOp->setAttr(SymbolTable::getSymbolAttrName(),
                    StringAttr::get(device->getContext(), ss.str()));

  return bufferOp;
}

int64_t air::get1DOffset(ArrayRef<OpFoldResult> memcpy_offsets,
                         ArrayRef<OpFoldResult> memcpy_strides) {
  if (memcpy_offsets.empty())
    return 0;
  SmallVector<int64_t> offsets, strides;
  for (auto [o, s] : llvm::zip_equal(memcpy_offsets, memcpy_strides)) {
    offsets.push_back(*mlir::getConstantIntValue(o));
    strides.push_back(*mlir::getConstantIntValue(s));
  }
  return air::getLinearOffset(offsets, strides);
}

// Fast path: if all memcpy_ops map to an equivalent BD (same memref and
// matching offsets/sizes/strides), collapse them into a single BD task
// (one repeat-count entry).
static bool chansMappedToEquivalentBDs(air::ChannelInterface chanA,
                                       air::ChannelInterface chanB) {
  // Two transfers on different channels are different FLOWS: they carry
  // different packet ids and land on different destinations, so their BDs are
  // not interchangeable however alike the access patterns look. Folding them
  // would keep one BD and silently drop the other flow's routing -- every
  // packet would then go wherever the surviving BD points, and the other
  // consumers would wait forever. (chansPartOfSameRotation below already keys
  // on the declaration for the same reason.)
  if (air::getChannelDeclarationThroughSymbol(chanA) !=
      air::getChannelDeclarationThroughSymbol(chanB))
    return false;
  if (chanA.getMemref() != chanB.getMemref())
    return false;
  auto offsetsA = chanA.getMixedOffsets(), offsetsB = chanB.getMixedOffsets();
  auto sizesA = chanA.getMixedSizes(), sizesB = chanB.getMixedSizes();
  auto stridesA = chanA.getMixedStrides(), stridesB = chanB.getMixedStrides();
  if (offsetsA.size() != offsetsB.size() || sizesA.size() != sizesB.size() ||
      stridesA.size() != stridesB.size())
    return false;
  auto zipped_operands =
      llvm::zip_equal(llvm::concat<OpFoldResult>(offsetsA, sizesA, stridesA),
                      llvm::concat<OpFoldResult>(offsetsB, sizesB, stridesB));
  bool wrapsAndStridesAllEquivalent = llvm::all_of(
      zipped_operands, [](std::tuple<OpFoldResult, OpFoldResult> pair) {
        return isEqualConstantIntOrValue(std::get<0>(pair), std::get<1>(pair));
      });
  return wrapsAndStridesAllEquivalent;
}

// Check if two channel operations are part of an N-buffer rotation pattern.
// They are part of the same rotation if:
// 1. They belong to the same air.channel declaration
// 2. Their memrefs have the same type (shape, element type, memory space)
// 3. Their sizes and strides are equivalent (access pattern match)
// Note: Unlike chansMappedToEquivalentBDs, this allows different buffer
// values as long as they have the same type and access pattern.
bool air::chansPartOfSameRotation(air::ChannelInterface chanA,
                                  air::ChannelInterface chanB) {
  // Must use same channel declaration
  auto chanDeclA = air::getChannelDeclarationThroughSymbol(chanA);
  auto chanDeclB = air::getChannelDeclarationThroughSymbol(chanB);
  if (chanDeclA != chanDeclB)
    return false;

  // Memrefs must have same type (but can be different buffer values)
  auto memrefTypeA = llvm::cast<MemRefType>(chanA.getMemref().getType());
  auto memrefTypeB = llvm::cast<MemRefType>(chanB.getMemref().getType());
  if (memrefTypeA != memrefTypeB)
    return false;

  // Sizes and strides must match (ignoring offsets which vary per buffer)
  auto sizesA = chanA.getMixedSizes(), sizesB = chanB.getMixedSizes();
  auto stridesA = chanA.getMixedStrides(), stridesB = chanB.getMixedStrides();
  if (sizesA.size() != sizesB.size() || stridesA.size() != stridesB.size())
    return false;

  auto zipped = llvm::zip_equal(llvm::concat<OpFoldResult>(sizesA, stridesA),
                                llvm::concat<OpFoldResult>(sizesB, stridesB));
  return llvm::all_of(zipped, [](std::tuple<OpFoldResult, OpFoldResult> pair) {
    return isEqualConstantIntOrValue(std::get<0>(pair), std::get<1>(pair));
  });
}

static bool dmasMappedToEquivalentBDs(air::DmaMemcpyNdOp dmaA,
                                      air::DmaMemcpyNdOp dmaB) {
  return OperationEquivalence::isEquivalentTo(
      dmaA, dmaB, OperationEquivalence::IgnoreLocations);
}

// The (previous, own) read counts of a transfer that fills a buffer whose
// fills are read different numbers of times (getFillLockCounts), or nullopt.
static std::optional<std::pair<int64_t, int64_t>> fillCountsOf(Operation *op) {
  auto mc = dyn_cast_if_present<air::MemcpyInterface>(op);
  if (!mc || !mc.getDstMemref())
    return std::nullopt;
  auto counts = air::getFillLockCounts(mc.getDstMemref());
  if (!counts)
    return std::nullopt;
  auto it = counts->prevOwn.find(op);
  if (it == counts->prevOwn.end())
    return std::nullopt;
  return it->second;
}

bool air::memcpyIMappedToEquivalentBDs(Operation *opA, Operation *opB) {
  // Two fills read different numbers of times take different lock counts, so
  // they cannot share a BD.
  if (opA != opB && fillCountsOf(opA) != fillCountsOf(opB))
    return false;
  if (auto chanA = dyn_cast_if_present<air::ChannelInterface>(opA))
    if (auto chanB = dyn_cast_if_present<air::ChannelInterface>(opB))
      return chansMappedToEquivalentBDs(chanA, chanB);
  if (auto dmaA = dyn_cast_if_present<air::DmaMemcpyNdOp>(opA))
    if (auto dmaB = dyn_cast_if_present<air::DmaMemcpyNdOp>(opB))
      return dmasMappedToEquivalentBDs(dmaA, dmaB);
  return false; // Unknown or different air::MemcpyInterface op types.
}

// The shortest unit a chain of memcpy ops is two or more whole copies of, or
// an empty vector. The unit may move one buffer more than once, as [k, v, v]
// does, and may hold one op more than once (an unrolled rerun chain's task
// repeated in a row): it is kept in order, repeats and all.
static SmallVector<Operation *> wholeCopiesUnit(ArrayRef<Operation *> ops) {
  for (size_t p = 1; 2 * p <= ops.size(); p++)
    if (ops.size() % p == 0 &&
        llvm::all_of(llvm::seq(p, ops.size()), [&](size_t i) {
          return air::memcpyIMappedToEquivalentBDs(ops[i], ops[i % p]);
        }))
      return SmallVector<Operation *>(ops.begin(), ops.begin() + p);
  return {};
}

// (the ops of getUniqueBDPattern's input are distinct, so are its unit's)
static llvm::SetVector<Operation *> toSetVector(ArrayRef<Operation *> ops) {
  return llvm::SetVector<Operation *>(ops.begin(), ops.end());
}

// Canonicalize a chain of memcpy ops as candidates to map to dma bds, by
// removing repetitive patterns. Returns the unique repeating unit, the unit
// the chain is whole copies of when that unit repeats an op, or an empty
// vector when the chain does not repeat.
llvm::SetVector<Operation *>
air::getUniqueBDPattern(llvm::SetVector<Operation *> memcpyIOps) {
  // Get a vector of unique BDs.
  llvm::SetVector<Operation *> uniqueBDPattern;
  auto opIt = memcpyIOps.begin();
  while (opIt != memcpyIOps.end() &&
         llvm::none_of(uniqueBDPattern, [opIt](Operation *op1) {
           return memcpyIMappedToEquivalentBDs(*opIt, op1);
         })) {
    uniqueBDPattern.insert(*opIt);
    opIt++;
  }

  unsigned idx = 0;
  while (opIt != memcpyIOps.end()) {
    // BD repetition found. Check if repeating pattern.
    if (!memcpyIMappedToEquivalentBDs(*opIt, uniqueBDPattern[idx]))
      return toSetVector(wholeCopiesUnit(memcpyIOps.getArrayRef()));
    opIt++;
    idx++;
    idx %= uniqueBDPattern.size();
  }
  // A chain that stops inside a copy of the unit is not copies of it.
  if (idx != 0)
    return toSetVector(wholeCopiesUnit(memcpyIOps.getArrayRef()));

  // Repeating BD chain successfully detected.
  return uniqueBDPattern;
}

SmallVector<Operation *> air::getRerunChain(
    ArrayRef<std::pair<int, llvm::SetVector<Operation *>>> repeatCounts) {
  // One task: its copies fold to the task's own unit, however many there
  // are, so they are not unrolled.
  if (repeatCounts.size() == 1)
    return getCircularChainUnit(repeatCounts.front().second.getArrayRef());
  SmallVector<Operation *> chain;
  for (auto &[rep, task_ops] : repeatCounts)
    for (int k = 0; k <= rep; k++)
      for (Operation *op : task_ops)
        chain.push_back(op);
  return getCircularChainUnit(chain);
}

SmallVector<Operation *>
air::getCircularChainUnit(ArrayRef<Operation *> chain) {
  SmallVector<Operation *> unit = wholeCopiesUnit(chain);
  if (!unit.empty())
    return unit;
  return SmallVector<Operation *>(chain.begin(), chain.end());
}

// The slot of `unit` each transfer of `ops` folds to, or -1. When the chain
// repeats the unit (getUniqueBDPattern), the transfers take its slots by
// position: a unit the chain is whole copies of may move one buffer in more
// than one slot, which equivalence cannot tell apart. Otherwise (a prefix and
// repeated suffix) a transfer takes the first slot it is equivalent to.
static SmallVector<int64_t> getUnitSlots(ArrayRef<Operation *> ops,
                                         ArrayRef<Operation *> unit) {
  SmallVector<int64_t> slots;
  if (unit.empty())
    return SmallVector<int64_t>(ops.size(), -1);
  auto inSlot = [&](size_t i, size_t slot) {
    return ops[i] == unit[slot] ||
           air::memcpyIMappedToEquivalentBDs(ops[i], unit[slot]);
  };
  if (llvm::all_of(llvm::seq(ops.size()),
                   [&](size_t i) { return inSlot(i, i % unit.size()); })) {
    for (size_t i = 0; i < ops.size(); i++)
      slots.push_back(i % unit.size());
    return slots;
  }
  for (size_t i = 0; i < ops.size(); i++) {
    const auto *it = llvm::find(unit, ops[i]);
    if (it == unit.end())
      it = llvm::find_if(unit, [&](Operation *u) {
        return air::memcpyIMappedToEquivalentBDs(ops[i], u);
      });
    slots.push_back(it == unit.end() ? -1 : it - unit.begin());
  }
  return slots;
}

// Returns true if the transfers in `ops`, unrolled in program order (each loop
// with a constant trip count repeated that many times), fill `numBuffers`
// distinct buffers in the same cyclic order throughout. One circular BD chain
// then serves all of them, even when the loops that hold them start the cycle
// at different buffers, e.g. a single transfer into r0 followed by a loop over
// r1, r0. Returns false if a loop around the transfers has no constant
// positive trip count, if an op around them has more than one region (a
// branch) or a region with several blocks, or if the unrolled sequence exceeds
// a size cap. On success, `turn` holds the first `numBuffers` transfers in
// execution order.
static bool takenInTurn(ArrayRef<Operation *> ops, unsigned numBuffers,
                        SmallVectorImpl<Operation *> &turn) {
  constexpr size_t kMaxTransfers = 1 << 16;
  Region *region = air::findCommonRegionContainingAllAncestors(
      SmallVector<Operation *>(ops.begin(), ops.end()));
  if (!region || numBuffers < 2)
    return false;
  llvm::SmallPtrSet<Operation *, 16> transfers(ops.begin(), ops.end());
  // Ops inside `region` that contain one of the transfers.
  llvm::SmallPtrSet<Operation *, 16> holders;
  for (Operation *op : ops)
    for (Operation *p = op->getParentOp();
         p && region->isAncestor(p->getParentRegion()); p = p->getParentOp())
      holders.insert(p);
  SmallVector<Operation *> order;
  auto bufferOf = [](Operation *op) {
    return air::resolveBufferRoot(cast<air::ChannelInterface>(op).getMemref());
  };
  std::function<bool(Block &)> walk = [&](Block &block) {
    // Blocks of one region are not run in layout order.
    if (!block.getParent()->hasOneBlock())
      return false;
    for (Operation &op : block) {
      if (order.size() > kMaxTransfers)
        return false;
      if (transfers.contains(&op)) {
        order.push_back(&op);
        continue;
      }
      if (!holders.contains(&op))
        continue;
      std::optional<int64_t> trips = 1;
      if (auto f = dyn_cast<scf::ForOp>(op))
        trips = air::getStaticScfForTripCountAsInt(f);
      else if (auto f = dyn_cast<affine::AffineForOp>(op))
        trips = f.hasConstantBounds() ? air::getStaticAffineForTripCountAsInt(f)
                                      : std::nullopt;
      else if (isa<LoopLikeOpInterface>(op) || op.getNumRegions() != 1)
        trips = std::nullopt;
      if (!trips || *trips < 1)
        return false;
      size_t start = order.size();
      for (Region &r : op.getRegions())
        for (Block &b : r)
          if (!walk(b))
            return false;
      size_t len = order.size() - start;
      for (int64_t t = 1; t < *trips; t++) {
        if (order.size() + len > kMaxTransfers)
          return false;
        for (size_t i = 0; i < len; i++)
          order.push_back(order[start + i]);
      }
    }
    return true;
  };
  for (Block &b : *region)
    if (!walk(b))
      return false;
  if (order.size() % numBuffers)
    return false;
  llvm::SmallDenseSet<Value> buffers;
  for (Operation *op : ArrayRef(order).take_front(numBuffers))
    buffers.insert(bufferOf(op));
  if (buffers.size() != numBuffers)
    return false;
  for (size_t i = numBuffers; i < order.size(); i++)
    if (bufferOf(order[i]) != bufferOf(order[i % numBuffers]) ||
        !air::memcpyIMappedToEquivalentBDs(order[i], order[i % numBuffers]))
      return false;
  turn.assign(order.begin(), order.begin() + numBuffers);
  return true;
}

// Given a vector of memcpy operations, split them into BD tasks paired with the
// repeat count each task runs at, relative to a common ancestor region. See the
// header for why adjacency in program order gates the merge.
SmallVector<std::pair<int, llvm::SetVector<Operation *>>>
air::getRepeatCounts(std::vector<Operation *> memcpy_ops,
                     llvm::DenseMap<Operation *, int64_t> *timesPerTrip,
                     unsigned maxTasks, bool *tooManyTasks) {
  SmallVector<std::pair<int, llvm::SetVector<Operation *>>> repeatCounts;
  // Every transfer, before repeats are folded away below.
  const std::vector<Operation *> allOps = memcpy_ops;
  llvm::SetVector<Operation *> memcpyIOps;
  for (auto o : memcpy_ops) {
    memcpyIOps.insert(o);
  }

  // Whether `o`'s loops run one after the other: on a core, or feeding (or
  // fed by) a core that takes the channel's transfers in loops one after the
  // other -- a channel concatenated from two (air-fuse-channels), whose ends
  // outside the core must keep the core's order.
  auto onCore = [](Operation *x) {
    return x->getParentOfType<air::HerdOp>() ||
           x->getParentOfType<AIE::CoreOp>();
  };
  auto isSequential = [&](Operation *x) {
    if (onCore(x))
      return true;
    auto ci = dyn_cast<air::ChannelInterface>(x);
    if (!ci)
      return false;
    auto chan = air::getChannelDeclarationThroughSymbol(ci);
    if (!chan)
      return false;
    // A core reads an npu_core_stream channel at its stream port in program
    // order, so the sends must go out loop by loop as written. The walk below
    // cannot tell: a stream end is not a get inside the core's loops.
    if (chan.getChannelType() == "npu_core_stream")
      return true;
    // the outermost loops of the channel's transfers, per core (or herd: a
    // herd's body may still be there beside the cores made from it)
    llvm::DenseMap<Operation *, llvm::SmallPtrSet<Operation *, 4>> loops;
    auto visit = [&](Operation *end) {
      if (!onCore(end))
        return;
      Operation *outer = nullptr, *p = end->getParentOp();
      for (; p && !isa<AIE::CoreOp, air::HerdOp>(p); p = p->getParentOp())
        if (isa<scf::ForOp, affine::AffineForOp>(p))
          outer = p;
      loops[p].insert(outer);
    };
    for (auto g : air::getChannelGetOpThroughSymbol(chan))
      visit(g);
    for (auto p : air::getChannelPutOpThroughSymbol(chan))
      visit(p);
    return llvm::any_of(loops, [](auto &e) { return e.second.size() > 1; });
  };
  auto uniqueMemcpyIPattern = getUniqueBDPattern(memcpyIOps);
  // A core runs its loops one after the other, and so must the other end of a
  // channel it takes loop by loop (isSequential): a transfer of one loop folds
  // onto a BD of another only if the BD's task repeats it, so transfers in
  // fixed loops fold only onto BDs of the same outermost fixed loop (below
  // all the transfers' common region; run-time loops chain as below). (A
  // unit of one transfer sends the same in any order: every loop's transfers
  // fold onto it.)
  if (uniqueMemcpyIPattern.size() > 1) {
    SmallVector<Operation *> all(allOps.begin(), allOps.end());
    Region *region = air::findCommonRegionContainingAllAncestors(all);
    // The outermost fixed loop of `o` below `region`, or null when a run-time
    // loop holds it (or no loop does) or its loops need not run in order.
    auto fixedLoop = [&](Operation *o) -> Operation * {
      if (!region || !isSequential(o))
        return nullptr;
      Operation *outer = nullptr;
      for (Operation *p = o->getParentOp();
           p && region->isAncestor(p->getParentRegion());
           p = p->getParentOp()) {
        auto scfFor = dyn_cast<scf::ForOp>(p);
        auto affineFor = dyn_cast<affine::AffineForOp>(p);
        if (scfFor && !air::getStaticScfForTripCountAsInt(scfFor))
          return nullptr;
        if ((affineFor && affineFor.hasConstantBounds()) || scfFor)
          outer = p;
        else if (affineFor)
          return nullptr;
      }
      return outer;
    };
    auto slots = getUnitSlots(allOps, uniqueMemcpyIPattern.getArrayRef());
    for (auto [o, slot] : llvm::zip_equal(allOps, slots)) {
      if (slot < 0)
        continue;
      Operation *a = fixedLoop(o), *b = fixedLoop(uniqueMemcpyIPattern[slot]);
      if (a && b && a != b) {
        uniqueMemcpyIPattern.clear();
        break;
      }
    }
  }
  if (!uniqueMemcpyIPattern.empty())
    memcpyIOps = uniqueMemcpyIPattern;

  // Handle "prefix + repeating suffix" pattern (e.g., [Q, K, K, K...K]).
  // Collapse to [Q, K] circular chain (2 BDs instead of N+1), avoiding
  // memtile BD exhaustion for large chunks_per_stage.
  // Minimum number of repeated suffix ops before collapsing. Small counts
  // (e.g., 3 ops from lock race condition fix) are intentional and must not
  // be collapsed. The prefix+suffix pattern targets flash attention with
  // chunks_per_stage >> 4, where BD exhaustion is a real risk.
  constexpr unsigned kMinSuffixOpsForCollapse = 3;
  if (uniqueMemcpyIPattern.empty() &&
      memcpyIOps.size() > kMinSuffixOpsForCollapse + 1) {
    llvm::SetVector<Operation *> suffix;
    auto it = memcpyIOps.begin();
    ++it;
    while (it != memcpyIOps.end()) {
      suffix.insert(*it);
      ++it;
    }
    auto suffixPattern = getUniqueBDPattern(suffix);
    if (!suffixPattern.empty() && suffixPattern.size() == 1) {
      llvm::SetVector<Operation *> prefixPlusSuffix;
      prefixPlusSuffix.insert(*memcpyIOps.begin());
      prefixPlusSuffix.insert(*suffixPattern.begin());
      memcpyIOps = prefixPlusSuffix;
    }
  }

  // Set by takenInTurn when the rotation is only visible after unrolling the
  // loops; it then gives the BD order of the circular chain.
  SmallVector<Operation *> turn;
  // Detect if all operations form an N-buffer rotation pattern.
  // For N-buffer rotation (e.g., 4-buffer sliding window), we need to generate
  // a single circular BD chain even if operations have different loop contexts.
  auto detectNBufferRotation =
      [&](const llvm::SetVector<Operation *> &ops) -> bool {
    if (ops.size() < 2)
      return false;

    // Check all ops are channel operations sharing same rotation pattern
    auto *firstOp = *ops.begin();
    auto firstChan = dyn_cast_if_present<air::ChannelInterface>(firstOp);
    if (!firstChan)
      return false;

    // Count unique buffers
    llvm::DenseSet<Value> uniqueBuffers;
    for (auto *op : ops) {
      auto chanOp = dyn_cast_if_present<air::ChannelInterface>(op);
      if (!chanOp || !chansPartOfSameRotation(firstChan, chanOp))
        return false;
      uniqueBuffers.insert(chanOp.getMemref());
    }

    // A genuine rotation interleaves buffers inside a shared loop (a peeled
    // steady-state loop unrolled across the buffer pool), so at least two sites
    // share one enclosing loop. Sites that each sit alone in their own loop are
    // time-multiplexed block consumers, NOT a rotation -- a single circular BD
    // chain would mis-deliver (each block would see only every Nth buffer). Let
    // those fall through to per-op sequential BDs.
    // Note: this is coarse -- any two sites sharing a loop marks the whole set
    // as a rotation; a channel/tile mixing a rotation with block consumers on
    // one DMA channel (not observed in practice) would be over-collapsed.
    llvm::DenseMap<Operation *, unsigned> loopSiteCount;
    bool anySharedLoop = false;
    for (auto *op : ops)
      if (auto loop = op->getParentOfType<LoopLikeOpInterface>())
        if (++loopSiteCount[loop.getOperation()] >= 2)
          anySharedLoop = true;
    if (!anySharedLoop)
      return false;
    // A buffer moved only outside the loops that hold the rotation is not in
    // it when it stays as it is through them: they read it (a core's weights
    // before its loop, of the same shape as the loop's buffers), or nothing in
    // them fills it and it is sent from them (a memtile's copy of those
    // weights, received and sent once). A circular chain through it would wait
    // for, or write, that buffer again after each turn. (A peeled first fill
    // that the loops neither read nor send stays in the rotation.) Every
    // transfer counts here, not only those left after folding repeats: a
    // buffer moved again inside the loops is rotated.
    llvm::DenseMap<Operation *, unsigned> allSites;
    for (auto *op : allOps)
      if (auto loop = op->getParentOfType<LoopLikeOpInterface>())
        ++allSites[loop.getOperation()];
    llvm::SmallVector<Operation *> sharedLoops;
    llvm::DenseSet<Value> rotated;
    for (auto *op : allOps)
      if (auto loop = op->getParentOfType<LoopLikeOpInterface>())
        if (allSites[loop.getOperation()] >= 2) {
          if (auto ci = dyn_cast<air::ChannelInterface>(op))
            rotated.insert(air::resolveBufferRoot(ci.getMemref()));
          if (!llvm::is_contained(sharedLoops, loop.getOperation()))
            sharedLoops.push_back(loop.getOperation());
        }
    auto inSharedLoop = [&](Operation *op) {
      return llvm::any_of(sharedLoops,
                          [&](Operation *l) { return l->isAncestor(op); });
    };
    // The users of the buffer `root`, through any view of it.
    auto usersOf = [&](Value root) {
      llvm::SmallDenseSet<Value> views;
      air::collectBufferAliases(root, views);
      SmallVector<Operation *> users;
      for (Value v : views)
        llvm::append_range(users, v.getUsers());
      return users;
    };
    bool sends = isa<air::ChannelPutOp>(firstOp);
    auto resident = [&](Value b) {
      Value root = air::resolveBufferRoot(b);
      if (rotated.contains(root))
        return false;
      bool read = false, filled = false, sent = false;
      for (Operation *user : usersOf(root)) {
        bool in = inSharedLoop(user);
        if (isa<air::ChannelGetOp>(user))
          filled |= in;
        else if (isa<air::ChannelPutOp>(user))
          sent |= !in;
        else
          read |= in;
      }
      return read || (!filled && (sends || sent));
    };
    if (llvm::any_of(uniqueBuffers, resident))
      return false;
    // Loops that run one after the other (isSequential): buffers rotated in
    // two of them (each loop's ping-pong pair) are two rotations taken in turn,
    // not one rotation over all four -- unless each loop takes every buffer
    // once per trip, in the same order, which is one rotation either way.
    unsigned numBuffers = uniqueBuffers.size();
    if (isSequential(firstOp) && loopSiteCount.size() > 1) {
      llvm::MapVector<Operation *, SmallVector<Value>> perLoop;
      for (auto *op : ops) {
        auto loop = op->getParentOfType<LoopLikeOpInterface>();
        if (!loop)
          return false;
        perLoop[loop.getOperation()].push_back(
            cast<air::ChannelInterface>(op).getMemref());
      }
      ArrayRef<Value> first = perLoop.front().second;
      if ((first.size() != numBuffers ||
           llvm::any_of(
               perLoop,
               [&](auto &e) { return ArrayRef<Value>(e.second) != first; })) &&
          !takenInTurn(allOps, numBuffers, turn))
        return false;
    }

    // Valid rotation: multiple unique buffers, total ops divisible by buffer
    // count
    return numBuffers >= 2 && ops.size() % numBuffers == 0;
  };

  // If N-buffer rotation pattern detected, return all ops with same repeat
  // count. This ensures generateDmaBdProgram() creates a single circular BD
  // chain (infiniteBDLoopMode = true) instead of separate terminated tasks.
  if (detectNBufferRotation(memcpyIOps)) {
    SmallVector<Operation *> opVec =
        turn.empty() ? memcpyIOps.takeVector() : turn;
    repeatCounts.emplace_back(0, llvm::SetVector<Operation *>());
    for (auto *op : opVec)
      repeatCounts.back().second.insert(op);
    return repeatCounts;
  }

  // Get the deepest region which is ancestor to all memcpyIOps.
  SmallVector<Operation *> memcpyIOpVec = memcpyIOps.takeVector();
  Region *commonRegion =
      air::findCommonRegionContainingAllAncestors(memcpyIOpVec);
  if (!commonRegion)
    return repeatCounts;

  // Get each memcpy op's repeat count, relative to the common region, and open
  // a new task whenever the count changes. memcpyIOpVec is in program order, so
  // a maximal run of equal counts is exactly the set of transfers that may
  // share one task without any of them jumping over another.
  //
  // Two separate loops with the same trip count are NOT one task. Under the old
  // grouping-by-count they became one, which spliced the later loop's BDs into
  // the earlier loop's chain and ran them before every task in between -- so a
  // three-phase egress [A x4, B x32, C x4] emitted A and C interleaved up front
  // and B afterwards. Counts stayed right, order did not.
  // A circular BD chain repeats the whole chain once per trip, and takes no
  // count. So every transfer in a run-time loop must run once per trip of
  // loops with the same bounds as the first one's, unless it is alone in fixed
  // loops inside its run-time one (see `alone` below); the chain takes the
  // transfers of such loops in turn, as when one loop's transfers were split
  // over several loops that run side by side.
  // Each transfer's loops within the common region: the fixed trip counts
  // inside and outside its run-time loop, if it has one.
  struct Nest {
    int inner = 1;
    int outer = 1;
    SmallVector<Value> bounds;
    scf::ForOp runTime;
    // The outermost fixed loop below the run-time one.
    Operation *fixedBelow = nullptr;
  };
  auto getNest = [](Operation *o, Region *region) {
    Nest n;
    Region *currRegion = o->getParentRegion();
    while (region->isAncestor(currRegion)) {
      Operation *parent = currRegion->getParentOp();
      currRegion = currRegion->getParentRegion();
      auto affineFor = dyn_cast_if_present<affine::AffineForOp>(parent);
      auto scfFor = dyn_cast_if_present<scf::ForOp>(parent);
      std::optional<int64_t> trips;
      if (affineFor && affineFor.hasConstantBounds())
        trips = air::getStaticAffineForTripCountAsInt(affineFor);
      else if (scfFor)
        trips = air::getStaticScfForTripCountAsInt(scfFor);
      if (trips && n.runTime) {
        n.outer *= *trips;
      } else if (trips) {
        n.inner *= *trips;
        n.fixedBelow = parent;
      } else if (scfFor) {
        n.bounds.append(
            {scfFor.getLowerBound(), scfFor.getUpperBound(), scfFor.getStep()});
        n.runTime = scfFor;
      }
    }
    return n;
  };
  // A transfer alone in its fixed loops is sent that many times in a row
  // each trip. A re-fed buffer is not: its locks count the sends of one fill,
  // and the copies would be sends past them.
  auto refed = [](Operation *x) {
    auto ci = dyn_cast<air::ChannelInterface>(x);
    if (!ci)
      return false;
    Operation *buf = air::resolveBufferRoot(ci.getMemref()).getDefiningOp();
    return air::getRefeedCount(ci) > 1 || (buf && air::getRefeedCount(buf) > 1);
  };
  auto alone = [&](Operation *o, const Nest &n) {
    Operation *fixedBelow = n.fixedBelow;
    return fixedBelow && !refed(o) && llvm::none_of(allOps, [&](Operation *x) {
             return x != o && fixedBelow->isAncestor(x);
           });
  };
  SmallVector<Nest> nests;
  for (auto o : memcpyIOpVec)
    nests.push_back(getNest(o, commonRegion));

  // A BD stands for every transfer folded onto it, so those must run as
  // many times in a row per trip as the one that was kept. Compare all of
  // them, before folding: 0 outside run-time loops, the times in a row inside
  // one, or -1 for repeats in fixed loops shared with other transfers.
  // A unit of one BD needs no such match: its chain sends that BD once per
  // transfer, however the transfers are spread over loops.
  SmallVector<bool> foldsAlike(memcpyIOpVec.size(), true);
  Region *allRegion =
      memcpyIOpVec.size() > 1
          ? air::findCommonRegionContainingAllAncestors(
                SmallVector<Operation *>(allOps.begin(), allOps.end()))
          : nullptr;
  if (allRegion) {
    auto perTrip = [&](Operation *o) -> int64_t {
      Nest n = getNest(o, allRegion);
      if (!n.runTime)
        return 0;
      return n.inner == 1 || alone(o, n) ? n.inner : -1;
    };
    SmallVector<SmallVector<int64_t>> slotTimes(memcpyIOpVec.size());
    for (auto [o, slot] :
         llvm::zip_equal(allOps, getUnitSlots(allOps, memcpyIOpVec))) {
      int64_t t = perTrip(o);
      if (slot >= 0 && !llvm::is_contained(slotTimes[slot], t))
        slotTimes[slot].push_back(t);
    }
    // Transfers that run at most once a trip fold as before.
    for (auto [same, times] : llvm::zip_equal(foldsAlike, slotTimes))
      same = times.size() < 2 ||
             llvm::all_of(times, [](int64_t t) { return t == 0 || t == 1; });
  }

  // Fixed loops around the run-time ones that repeat every transfer of the
  // chain alike only repeat the whole chain, which a circular chain does
  // anyway. Otherwise they count, and the chain cannot express it.
  std::optional<int> outerFactor;
  bool sameOuter = true;
  for (auto &n : nests)
    if (n.runTime) {
      if (outerFactor && *outerFactor != n.outer)
        sameOuter = false;
      outerFactor = n.outer;
    }

  std::optional<SmallVector<Value>> chainBounds;
  // The fixed loops the last task's transfers repeat in.
  Operation *taskLoop = nullptr;
  for (auto [o, n, same] : llvm::zip_equal(memcpyIOpVec, nests, foldsAlike)) {
    int tripCount = n.inner * (n.runTime && sameOuter ? 1 : n.outer);
    // In English, repeat count is trip count minus one.
    int rep = tripCount - 1;
    if (n.runTime) {
      if (!chainBounds)
        chainBounds = n.bounds;
      bool sameBounds =
          llvm::equal(n.bounds, *chainBounds, [](Value a, Value b) {
            auto ca = getConstantIntValue(a);
            return a == b || (ca && ca == getConstantIntValue(b));
          });
      bool once = tripCount == 1;
      bool inRow = n.inner == tripCount && alone(o, n) && timesPerTrip;
      if (sameBounds && !once && inRow)
        (*timesPerTrip)[o] = tripCount;
      rep = sameBounds && (once || inRow) ? air::kRunTimeRepeatCount
                                          : air::kUnsupportedRunTimeRepeatCount;
    }
    if (!same)
      rep = air::kUnsupportedRunTimeRepeatCount;
    // A core runs its loops one after the other, so there transfers repeated
    // by fixed loops share a task only within one loop: two loops with equal
    // trip counts run their transfers loop by loop, not interleaved trip by
    // trip. So do the loops resending a re-fed buffer, whose count takes its
    // sends in program order. (Other loops of a segment are asynchronous: the
    // chain takes sibling loops' transfers in turn, as below.)
    bool otherLoop = rep > 0 && !n.runTime && n.fixedBelow != taskLoop &&
                     (isSequential(o) || refed(o));
    if (repeatCounts.empty() || repeatCounts.back().first != rep || otherLoop)
      repeatCounts.emplace_back(rep, llvm::SetVector<Operation *>());
    taskLoop = n.runTime ? nullptr : n.fixedBelow;
    repeatCounts.back().second.insert(o);
  }

  // The fixed loop whose body is the common region runs the transfers' tasks
  // once a trip, in order. Each transfer's count above includes its trips; with
  // one task that is the task's count, but several tasks of one trip are not
  // one run of each: [A x4, B] x3 is not A x12, B x3. Take the loop out of the
  // counts and repeat the trip's tasks.
  Operation *owner = commonRegion->getParentOp();
  std::optional<int64_t> trips;
  if (auto f = dyn_cast_if_present<scf::ForOp>(owner))
    trips = air::getStaticScfForTripCountAsInt(f);
  else if (auto f = dyn_cast_if_present<affine::AffineForOp>(owner))
    trips = air::getStaticAffineForTripCountAsInt(f);
  if (repeatCounts.size() > 1 && trips && *trips > 1 &&
      llvm::all_of(repeatCounts, [&](auto &t) {
        return t.first >= 0 && (t.first + 1) % *trips == 0;
      })) {
    if (maxTasks && *trips * repeatCounts.size() > maxTasks) {
      if (tooManyTasks)
        *tooManyTasks = true;
      return repeatCounts;
    }
    SmallVector<std::pair<int, llvm::SetVector<Operation *>>> trip;
    for (auto &[rep, ops] : repeatCounts)
      trip.emplace_back((rep + 1) / *trips - 1, ops);
    repeatCounts.clear();
    for (int64_t k = 0; k < *trips; k++)
      repeatCounts.append(trip.begin(), trip.end());
  }
  return repeatCounts;
}

std::vector<AIE::BDDimLayoutAttr>
air::getWrapsAndStrides(ArrayRef<OpFoldResult> memcpy_sizes,
                        ArrayRef<OpFoldResult> memcpy_strides,
                        MLIRContext *ctx) {
  if (memcpy_sizes.empty() || memcpy_strides.empty())
    return std::vector<AIE::BDDimLayoutAttr>();
  std::vector<AIE::BDDimLayoutAttr> output;
  for (auto [wrapVal, stepsizeVal] :
       llvm::zip_equal(memcpy_sizes, memcpy_strides)) {
    auto stepsize = mlir::getConstantIntValue(stepsizeVal);
    auto wrap = mlir::getConstantIntValue(wrapVal);
    auto tuple = AIE::BDDimLayoutAttr::get(ctx, *wrap, *stepsize);
    output.push_back(tuple);
  }
  return output;
}

// How many of `ops` run on one control path: ops in different regions of an
// scf.if or scf.index_switch never run together, so a branching op counts as
// the most any one of its regions does -- when its regions' transfers are the
// same transfers on one channel, in the same order (sameChannelTransfer). A
// DMA's descriptors do not follow the branch: a buffer's transfers on other
// channels, or of other views, all run whichever arm the cores take, and
// count once each. `scope` bounds the walk up.
static int countOnOnePath(ArrayRef<Operation *> ops, Operation *scope) {
  int plain = 0;
  llvm::MapVector<Operation *, SmallVector<Operation *>> byBranch;
  for (Operation *op : ops) {
    Operation *outer = nullptr;
    for (Operation *p = op->getParentOp(); p && p != scope;
         p = p->getParentOp())
      if (isa<scf::IfOp, scf::IndexSwitchOp>(p))
        outer = p;
    if (outer)
      byBranch[outer].push_back(op);
    else
      plain++;
  }
  for (auto &[branch, inside] : byBranch) {
    int most = 0, all = 0;
    SmallVector<Operation *> firstTransfers;
    bool alike = true, seen = false;
    for (Region &r : branch->getRegions()) {
      SmallVector<Operation *> here, transfers;
      for (Operation *op : inside)
        if (r.findAncestorOpInRegion(*op)) {
          here.push_back(op);
          if (isa<air::ChannelInterface>(op))
            transfers.push_back(op);
        }
      if (here.empty())
        continue;
      if (!seen) {
        firstTransfers = transfers;
        seen = true;
      } else {
        alike &=
            transfers.size() == firstTransfers.size() &&
            llvm::all_of(llvm::zip(transfers, firstTransfers), [](auto p) {
              return air::sameChannelTransfer(std::get<0>(p), std::get<1>(p),
                                              /*sameChannel=*/true);
            });
      }
      int n = countOnOnePath(here, branch);
      most = std::max(most, n);
      all += n;
    }
    plain += alike ? most : all;
  }
  return plain;
}

// The transfers on `buf` in program order, each with the number of times it
// runs per run of the outermost region that holds them all. A loop without a
// fill in it contributes its reads times its trip count; a loop with one is
// unrolled. Fails on anything else that repeats or branches around them.
namespace {
struct FillItem {
  Operation *op;
  int64_t times;
};
} // namespace
// A loop of a run-time trip count that fills the buffer is taken as two trips
// when `runTime` (a host chain, see getFillLockCounts): enough to see its
// fills in steady state. One that only reads it has as many reads as it has
// trips, which no fixed count can express: it fails.
static LogicalResult linearizeFills(Block &block,
                                    const llvm::DenseSet<Operation *> &writers,
                                    const llvm::DenseSet<Operation *> &readers,
                                    SmallVector<FillItem> &out,
                                    bool runTime = false) {
  for (Operation &op : block) {
    if (writers.contains(&op) || readers.contains(&op)) {
      out.push_back({&op, 1});
      continue;
    }
    if (op.getNumRegions() == 0)
      continue;
    bool holds = false;
    op.walk([&](Operation *o) {
      holds |= writers.contains(o) || readers.contains(o);
    });
    if (!holds)
      continue;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      auto lb = getConstantIntValue(loop.getLowerBound());
      auto ub = getConstantIntValue(loop.getUpperBound());
      auto st = getConstantIntValue(loop.getStep());
      int64_t trips;
      if (lb && ub && st && *st > 0)
        trips = *ub > *lb ? (*ub - *lb + *st - 1) / *st : 0;
      else if (runTime && loop->walk([&](Operation *o) {
                                return writers.contains(o)
                                           ? WalkResult::interrupt()
                                           : WalkResult::advance();
                              })
                              .wasInterrupted())
        trips = 2;
      else
        return failure();
      SmallVector<FillItem> body;
      if (failed(
              linearizeFills(*loop.getBody(), writers, readers, body, runTime)))
        return failure();
      bool fills = llvm::any_of(
          body, [&](const FillItem &i) { return writers.contains(i.op); });
      if (!fills) {
        for (FillItem i : body)
          out.push_back({i.op, i.times * trips});
      } else {
        if (trips * static_cast<int64_t>(body.size()) > 65536)
          return failure();
        for (int64_t t = 0; t < trips; t++)
          out.append(body.begin(), body.end());
      }
      continue;
    }
    // A plain nesting (one region, one block, run once): look through it. Any
    // other loop (affine.for, say) repeats its body a number of times this
    // walk does not know, so it is not one.
    if (isa<scf::IfOp, scf::IndexSwitchOp, LoopLikeOpInterface>(op) ||
        op.getNumRegions() != 1 || !op.getRegion(0).hasOneBlock())
      return failure();
    if (failed(linearizeFills(op.getRegion(0).front(), writers, readers, out,
                              runTime)))
      return failure();
  }
  return success();
}

std::optional<air::FillLockCounts> air::getFillLockCounts(Value buffer_memref) {
  auto ty = dyn_cast<MemRefType>(buffer_memref.getType());
  if (!ty || !air::isL2(ty))
    return std::nullopt;
  llvm::DenseSet<Operation *> writers, readers;
  for (Operation *user : buffer_memref.getUsers()) {
    auto mc = dyn_cast<air::MemcpyInterface>(user);
    if (!mc)
      continue;
    if (mc.getDstMemref() == buffer_memref)
      writers.insert(user);
    else if (mc.getSrcMemref() == buffer_memref)
      readers.insert(user);
  }
  if (writers.size() < 2 || readers.empty())
    return std::nullopt;
  // The innermost op holding every transfer on the buffer.
  Operation *any = *writers.begin();
  Operation *scope = any->getParentOp();
  auto holdsAll = [&](Operation *s) {
    for (auto *set : {&writers, &readers})
      for (Operation *o : *set)
        if (!s->isProperAncestor(o))
          return false;
    return true;
  };
  while (scope && !holdsAll(scope))
    scope = scope->getParentOp();
  if (!scope || scope->getNumRegions() != 1 ||
      !scope->getRegion(0).hasOneBlock())
    return std::nullopt;
  // A host chain (air.host_chain) runs once per dispatch, every task of it
  // awaited before the next dispatch: its loops may have run-time trip counts.
  bool hostChain = llvm::any_of(
      writers, [](Operation *w) { return w->hasAttr("air.host_chain"); });
  SmallVector<FillItem> seq;
  if (failed(linearizeFills(scope->getRegion(0).front(), writers, readers, seq,
                            hostChain)))
    return std::nullopt;
  // Reads of each fill: the reads after it, up to the next fill; the reads
  // before the first fill belong to the last (the chain is circular).
  SmallVector<std::pair<Operation *, int64_t>> fills;
  int64_t lead = 0;
  for (FillItem i : seq) {
    if (writers.contains(i.op))
      fills.push_back({i.op, 0});
    else if (fills.empty())
      lead += i.times;
    else
      fills.back().second += i.times;
  }
  if (fills.size() < 2)
    return std::nullopt;
  fills.back().second += lead;
  if (llvm::all_of(fills,
                   [&](auto &f) { return f.second == fills.front().second; }))
    return std::nullopt;
  if (llvm::any_of(fills, [](auto &f) { return f.second <= 0; }))
    return std::nullopt;
  FillLockCounts out;
  // (a host chain: a fill repeated by a run-time loop waits, in steady state,
  // for the reads of its own previous fill; on its first trip the fill before
  // the loop has fewer. The dispatch's first fill makes up the difference: it
  // waits for that many fewer reads, which is safe as the previous dispatch is
  // done with the buffer before this one starts.)
  int64_t deficit = 0;
  for (size_t k = 0; k < fills.size(); k++) {
    int64_t prev = fills[(k + fills.size() - 1) % fills.size()].second;
    auto counts = std::make_pair(prev, fills[k].second);
    auto [it, inserted] = out.prevOwn.try_emplace(fills[k].first, counts);
    if (inserted || it->second == counts)
      continue;
    // One transfer, one BD: it must fill with the same counts every time.
    if (!hostChain || it->second.second != counts.second ||
        counts.first < it->second.first)
      return std::nullopt;
    deficit += counts.first - it->second.first;
    it->second = counts;
  }
  if (deficit) {
    auto &first = out.prevOwn[fills.front().first];
    if (first.first < deficit)
      return std::nullopt;
    first.first -= deficit;
  }
  out.writeLockInit = fills.back().second;
  return out;
}

// The memtile-side (offset, length) in elements a transfer moves of its
// buffer, or nullopt if not constant.
static std::optional<std::pair<int64_t, int64_t>>
transferExtent(air::MemcpyInterface mc, Value buffer_memref) {
  bool isSrc = mc.getSrcMemref() == buffer_memref;
  SmallVector<OpFoldResult> offsets =
      isSrc ? mc.getMixedSrcOffsets() : mc.getMixedDstOffsets();
  SmallVector<OpFoldResult> sizes =
      isSrc ? mc.getMixedSrcSizes() : mc.getMixedDstSizes();
  SmallVector<OpFoldResult> strides =
      isSrc ? mc.getMixedSrcStrides() : mc.getMixedDstStrides();
  auto ty = cast<MemRefType>(buffer_memref.getType());
  if (sizes.empty())
    return std::make_pair(int64_t(0), ty.getNumElements());
  // one contiguous run: row-major strides over the sizes, innermost 1
  if (sizes.size() != strides.size())
    return std::nullopt;
  int64_t len = 1;
  for (int64_t d = sizes.size() - 1; d >= 0; d--) {
    auto sz = getConstantIntValue(sizes[d]);
    auto st = getConstantIntValue(strides[d]);
    if (!sz || !st || (*st != len && *sz != 1))
      return std::nullopt;
    len *= *sz;
  }
  for (OpFoldResult o : offsets)
    if (!getConstantIntValue(o))
      return std::nullopt;
  return std::make_pair(air::get1DOffset(offsets, strides), len);
}

std::optional<air::PhasedTransfers>
air::getPhasedTransfers(Value buffer_memref) {
  auto ty = dyn_cast<MemRefType>(buffer_memref.getType());
  if (!ty || !air::isL2(ty) || !ty.hasStaticShape())
    return std::nullopt;
  llvm::DenseSet<Operation *> writers, readers;
  for (Operation *user : buffer_memref.getUsers()) {
    auto mc = dyn_cast<air::MemcpyInterface>(user);
    if (!mc)
      continue;
    if (mc.getDstMemref() == buffer_memref)
      writers.insert(user);
    else if (mc.getSrcMemref() == buffer_memref)
      readers.insert(user);
  }
  if (writers.size() < 2 || readers.size() < 2)
    return std::nullopt;
  // Transfers through a view of the buffer are not among its users here, and
  // a re-fed buffer counts its re-sends on its locks: neither is phased.
  for (Operation *user : buffer_memref.getUsers())
    if (isa<ViewLikeOpInterface, CastOpInterface>(user))
      return std::nullopt;
  Operation *def = buffer_memref.getDefiningOp();
  if (auto exec = dyn_cast_if_present<air::ExecuteOp>(def))
    for (auto alloc : exec.getOps<memref::AllocOp>())
      def = alloc.getOperation();
  if (def && air::getRefeedCount(def) > 1)
    return std::nullopt;
  // Each transfer on an endpoint of its own: transfers on one channel fold
  // into one BD repeated, which a ring cannot give phases of their own.
  SmallVector<air::ChannelInterface> chans;
  for (auto *set : {&writers, &readers})
    for (Operation *o : *set) {
      auto ch = dyn_cast<air::ChannelInterface>(o);
      if (!ch || air::getRefeedCount(ch) > 1)
        return std::nullopt;
      chans.push_back(ch);
    }
  auto differ = [](air::ChannelInterface x, air::ChannelInterface y) {
    auto a = air::getChannelEndpointKey(x), b = air::getChannelEndpointKey(y);
    if (a.name != b.name)
      return true;
    if (a.constIndices.size() != b.constIndices.size())
      return false;
    for (auto [i, j] : llvm::zip(a.constIndices, b.constIndices))
      if (i && j && *i != *j)
        return true;
    return false;
  };
  for (unsigned i = 0; i < chans.size(); i++)
    for (unsigned j = i + 1; j < chans.size(); j++)
      if (isa<air::ChannelGetOp>(chans[i]) ==
              isa<air::ChannelGetOp>(chans[j]) &&
          !differ(chans[i], chans[j]))
        return std::nullopt;
  Operation *scope = (*writers.begin())->getParentOp();
  auto holdsAll = [&](Operation *s) {
    for (auto *set : {&writers, &readers})
      for (Operation *o : *set)
        if (!s->isProperAncestor(o))
          return false;
    return true;
  };
  while (scope && !holdsAll(scope))
    scope = scope->getParentOp();
  if (!scope || scope->getNumRegions() != 1 ||
      !scope->getRegion(0).hasOneBlock())
    return std::nullopt;
  SmallVector<FillItem> seq;
  if (failed(
          linearizeFills(scope->getRegion(0).front(), writers, readers, seq)))
    return std::nullopt;
  if (seq.size() != writers.size() + readers.size() ||
      llvm::any_of(seq, [](const FillItem &i) { return i.times != 1; }))
    return std::nullopt;
  // Runs of one direction, each transfer with its extent.
  SmallVector<SmallVector<std::pair<Operation *, std::pair<int64_t, int64_t>>>>
      phases;
  bool lastWrites = false;
  for (FillItem i : seq) {
    auto ext = transferExtent(cast<air::MemcpyInterface>(i.op), buffer_memref);
    if (!ext)
      return std::nullopt;
    bool w = writers.contains(i.op);
    if (phases.empty() || w != lastWrites)
      phases.emplace_back();
    phases.back().push_back({i.op, *ext});
    lastWrites = w;
  }
  // The first and the last phase are one if they move in one direction (the
  // pass is a ring).
  if (phases.size() > 1 &&
      writers.contains(phases.front().front().first) == lastWrites) {
    phases.front().append(phases.back().begin(), phases.back().end());
    phases.pop_back();
  }
  if (phases.size() < 3)
    return std::nullopt;
  // The slots: the extents of each phase of several transfers, all the same.
  SmallVector<std::pair<int64_t, int64_t>> slots;
  for (auto &phase : phases) {
    if (phase.size() == 1)
      continue;
    SmallVector<std::pair<int64_t, int64_t>> exts;
    for (auto &t : phase)
      exts.push_back(t.second);
    llvm::sort(exts);
    // the slots apart: none overlaps the next
    for (unsigned i = 1; i < exts.size(); i++)
      if (exts[i - 1].first + exts[i - 1].second > exts[i].first)
        return std::nullopt;
    if (slots.empty())
      slots = exts;
    else if (slots != exts)
      return std::nullopt;
  }
  PhasedTransfers out;
  out.numPhases = phases.size();
  out.numSlots = slots.empty() ? 1 : slots.size();
  for (auto [p, phase] : llvm::enumerate(phases)) {
    for (auto &[op, ext] : phase) {
      int64_t slot = -1;
      if (phase.size() > 1)
        slot = llvm::find(slots, ext) - slots.begin();
      else if (ext != std::make_pair(int64_t(0), ty.getNumElements()))
        return std::nullopt; // one transfer of part of the buffer
      out.phaseSlot[op] = {static_cast<int64_t>(p), slot};
    }
  }
  return out;
}

std::pair<int64_t, int64_t>
air::getLockValuePair(const AIE::AIETargetModel &targetModel,
                      Value buffer_memref) {
  if (!targetModel.hasProperty(AIE::AIETargetModel::UsesSemaphoreLocks))
    return std::make_pair(0, 0);

  // Infer semaphore lock values using buffer op
  // TODO: What if a buffer memref is read or written by multiple channels?
  if (!llvm::isa<BaseMemRefType>(buffer_memref.getType()))
    return std::make_pair(-1, -1);
  // The DMA transfers that read and write the buffer, on one control path:
  // those in other arms of a branch on, say, the class of a wave are not there
  // when these run. A core's own accesses do not count: the core takes and
  // gives one token around them, whatever it does with the buffer.
  SmallVector<Operation *> readers, writers;
  for (auto user : buffer_memref.getUsers()) {
    if (auto memcpyOp = dyn_cast_if_present<air::MemcpyInterface>(user)) {
      if (buffer_memref == memcpyOp.getSrcMemref())
        readers.push_back(user);
      else if (buffer_memref == memcpyOp.getDstMemref())
        writers.push_back(user);
    }
  }
  int read_counter = countOnOnePath(readers, nullptr);
  int write_counter = countOnOnePath(writers, nullptr);
  if (!read_counter || !write_counter)
    return std::make_pair(1, 1);
  if (read_counter >= write_counter)
    return std::make_pair(llvm::divideCeilSigned(read_counter, write_counter),
                          1);
  else
    return std::make_pair(1,
                          llvm::divideCeilSigned(write_counter, read_counter));
}

// ----------------------------------------------------------------------
// v2 chain-lock helpers (use_lock_race_condition_fix_v2). See the header
// for the semantic description.
// ----------------------------------------------------------------------

// Stage identity, ordering and counting live in air/Util, on a plain memref
// Value, so the ping-pong labeller predicts the chain from exactly the code
// that builds it. The buffer-typed entry points below just unwrap getResult().

// Eligibility guard shared by the memtile-specific lock predicates: only a
// non-null L2 (memtile) buffer qualifies.
static bool isL2MemtileBuffer(AIE::BufferOp buf) {
  if (!buf)
    return false;
  auto memrefTy = dyn_cast<MemRefType>(buf.getResult().getType());
  return memrefTy && air::isL2(memrefTy);
}

bool air::isChainLockCandidate(AIE::BufferOp buf) {
  // Predicate is shape-based on the buffer's user list. Only L2 memtile
  // buffers are eligible (this is a memtile-specific lock pattern).
  if (!isL2MemtileBuffer(buf))
    return false;
  int nW = 0, nR = 0;
  air::classifyChainBuffer(buf.getResult(), nW, nR);
  if (!air::chainStagesMoveOncePerFill(buf.getResult()))
    return false;
  // Fan-in: N writers (N>1) + 1 reader. The chain-lock is required here to
  // prevent write-side corruption, so the opt-out below is NOT honored.
  if (nW > 1 && nR == 1)
    return true;
  // Fan-out: 1 writer + N readers (N>1).
  if (nW == 1 && nR > 1) {
    // Opt-out: a buffer explicitly pinned with `air.no_chain_lock` keeps the
    // legacy counted-lock template. Used for fan-out broadcast buffers whose N
    // readers are independent compute cores (e.g. a per-column weight fan):
    // concurrent reads never conflict, so the daisy-chain only over-serializes
    // them and can deadlock against a competing fan-in chain under multi-block
    // streaming. Scoped to fan-out: reverting fan-in to the counted lock would
    // reintroduce the very race the chain-lock fixes.
    if (buf->hasAttr(air::attrs::NoChainLock))
      return false;
    return true;
  }
  // Single-writer/single-reader (legacy 1:1) or MIMO (M writers + N
  // readers) are NOT chain-lock candidates; legacy lock template
  // applies.
  return false;
}

bool air::usesChainLock(AIE::BufferOp buf, bool lockRaceConditionFixV2) {
  if (!buf || !isChainLockCandidate(buf))
    return false;
  return lockRaceConditionFixV2 || buf->hasAttr(air::attrs::ChainLock);
}

// True iff `buf` is an L2 memtile buffer that is FILLED by DMA (>=1 writer
// endpoint) but NEVER READ (0 reader endpoints) within the segment -- a "pure
// drain" (e.g. a readback whose data is discarded). Such a buffer's receiving
// BD must SELF-RECYCLE on a single lock: there is no consumer to release a
// separate producer lock or acquire a separate handoff lock, so the legacy
// producer/consumer pair (acquire wlock / release rlock) fires exactly once
// then DEADLOCKS on the next dispatch re-acquiring wlock.
static bool isConsumerlessMemtileDrain(AIE::BufferOp buf) {
  if (!isL2MemtileBuffer(buf))
    return false;
  int nW = 0, nR = 0;
  air::classifyChainBuffer(buf, nW, nR);
  return nW >= 1 && nR == 0;
}

void air::classifyChainBuffer(AIE::BufferOp buf, int &numWriters,
                              int &numReaders) {
  classifyChainBuffer(buf.getResult(), numWriters, numReaders);
}

int air::computeStageIndexForMemcpyOp(Operation *memcpyOp, AIE::BufferOp buf) {
  auto mc = dyn_cast<air::MemcpyInterface>(memcpyOp);
  if (!mc || !buf)
    return -1;
  bool isWriter = (buf.getResult() == mc.getDstMemref());
  auto stages =
      air::getOrderedChainEndpoints(buf.getResult(), /*writers=*/isWriter);
  for (auto [i, rep] : llvm::enumerate(stages)) {
    // Identically-keyed ops (scf.for unroll / ping-pong duplication) share a
    // stage, so match on the endpoint key first; an unkeyed endpoint (non-
    // channel, or a channel with a dynamic index) is its own stage and matches
    // only itself.
    if (air::chainEndpointsShareStage(rep, memcpyOp) || rep == memcpyOp)
      return static_cast<int>(i);
  }
  return -1;
}

air::DMAAllocator::LockCheckpoint air::DMAAllocator::checkpointLocks() {
  LockCheckpoint checkpoint;
  checkpoint.numAllocations = lock_allocation_list.size();
  checkpoint.passiveSideBufferUseCounters = passiveSideBufferUseCounters;
  for (auto &entry : chain_lock_sets)
    checkpoint.chainLockBuffers.insert(entry.first);
  device.walk([&](AIE::LockOp lock) { checkpoint.locks.insert(lock); });
  return checkpoint;
}

void air::DMAAllocator::rollbackLocks(const LockCheckpoint &checkpoint) {
  lock_allocation_list.erase(lock_allocation_list.begin() +
                                 checkpoint.numAllocations,
                             lock_allocation_list.end());
  passiveSideBufferUseCounters = checkpoint.passiveSideBufferUseCounters;
  SmallVector<Operation *> newSets;
  for (auto &entry : chain_lock_sets)
    if (!checkpoint.chainLockBuffers.contains(entry.first))
      newSets.push_back(entry.first);
  for (Operation *buf : newSets)
    chain_lock_sets.erase(buf);
  SmallVector<AIE::LockOp> newLocks;
  device.walk([&](AIE::LockOp lock) {
    if (!checkpoint.locks.contains(lock))
      newLocks.push_back(lock);
  });
  for (AIE::LockOp lock : newLocks)
    if (lock->use_empty())
      lock->erase();
}

FailureOr<air::ChainLockSet *>
air::DMAAllocator::getOrCreateChainLockSet(AIE::BufferOp buf,
                                           AIE::TileLike tile) {
  if (!buf || !isChainLockCandidate(buf))
    return failure();
  auto it = chain_lock_sets.find(buf.getOperation());
  if (it != chain_lock_sets.end())
    return &it->second;

  int nW = 0, nR = 0;
  classifyChainBuffer(buf, nW, nR);
  int nStages = (nW > 1) ? nW : nR; // fan-in or fan-out

  ChainLockSet cls;
  cls.n_writers = nW;
  cls.n_readers = nR;
  cls.primary_buf = buf;

  // Start single-slot (cap init = 1), which is safe for any chain shape. If
  // generateDmaBdProgram later allocates a twin buffer it calls
  // activateChainPingPong, which bumps the cap and pp_slots together so the
  // slot count and buffer count never diverge.
  cls.pp_slots = 1;
  // A refeed buffer (air.refeed_count=N, single-buffer count-free re-broadcast)
  // needs the cap_lock primed to N: the first writer acquires cap >= N, and the
  // single reader releases cap by 1 per re-send (N sends drain sig[last]=N and
  // restore cap=N). Default init=1 would deadlock the first writer's acq>=N.
  int capInit = static_cast<int>(
      std::max<int64_t>(1, air::getRefeedCount(buf.getOperation())));
  cls.cap_lock = allocateLockOp(device, tile, /*init=*/capInit);

  // N init=0 signal locks for the writer→writer (or reader→reader)
  // transitions plus the producer→consumer (or last-reader→producer)
  // handoff. Shared across both ping/pong instances.
  cls.sig_locks.reserve(nStages);
  for (int i = 0; i < nStages; i++)
    cls.sig_locks.push_back(allocateLockOp(device, tile, 0));

  auto inserted = chain_lock_sets.insert({buf.getOperation(), std::move(cls)});
  return &inserted.first->second;
}

void air::DMAAllocator::activateChainPingPong(ChainLockSet &cls,
                                              AIE::BufferOp twin) {
  // Bump the twin buffer, slot count, and cap-lock init together: the cap
  // (slot count) must always equal the number of buffer instances, so these
  // updates are one atomic operation rather than three scattered writes.
  cls.twin_buf = twin;
  cls.pp_slots = 2;
  cls.cap_lock->setAttr(
      "init",
      IntegerAttr::get(IntegerType::get(cls.cap_lock->getContext(), 32), 2));
}

std::pair<AIE::LockOp, AIE::LockOp>
air::DMAAllocator::pickChainBdLocks(const ChainLockSet &cls,
                                    AIE::DMAChannelDir dir, int stage) {
  // generateDmaBd interprets the returned pair as (rlock, wlock) — the
  // legacy producer-consumer convention — and direction-dependently
  // chooses which is acquired vs released:
  //   S2MM (writer): acquireLock = pair.second (wlock),
  //                  releaseLock = pair.first  (rlock)
  //   MM2S (reader): acquireLock = pair.first  (rlock),
  //                  releaseLock = pair.second (wlock)
  // We map our chain-lock semantics onto this convention by populating
  // `first` / `second` so that the direction-dependent acquire/release
  // gives the correct chain semantics.
  AIE::LockOp toAcquire, toRelease;

  if (cls.isFanIn()) {
    // Writers serialized W0 → W1 → ... → W{N-1} → Reader → Cap → W0
    if (dir == AIE::DMAChannelDir::S2MM) {
      // Writer stage `stage` (0..N-1)
      toAcquire = (stage == 0) ? cls.cap_lock : cls.sig_locks[stage - 1];
      toRelease = cls.sig_locks[stage];
    } else {
      // The single reader: acquire last signal lock, release cap lock.
      toAcquire = cls.sig_locks[cls.n_writers - 1];
      toRelease = cls.cap_lock;
    }
  } else {
    // Fan-out: writer → Reader0 → Reader1 → ... → Reader{N-1} → Cap → writer
    if (dir == AIE::DMAChannelDir::MM2S) {
      // Reader stage `stage` (0..N-1)
      toAcquire = cls.sig_locks[stage];
      toRelease = (stage == cls.n_readers - 1) ? cls.cap_lock
                                               : cls.sig_locks[stage + 1];
    } else {
      // The single writer: acquire cap lock, release first signal lock.
      toAcquire = cls.cap_lock;
      toRelease = cls.sig_locks[0];
    }
  }

  // Map (toAcquire, toRelease) to (pair.first, pair.second) consistent
  // with generateDmaBd's direction-dependent mapping:
  //   S2MM: acquire = pair.second, release = pair.first
  //   MM2S: acquire = pair.first,  release = pair.second
  if (dir == AIE::DMAChannelDir::S2MM)
    return std::make_pair(toRelease, toAcquire);
  return std::make_pair(toAcquire, toRelease);
}

// Whether `op` moves its buffer several times in a row: it sits in fixed
// loops, up to the first one that holds another transfer of its channel in
// the same direction.
static bool movesBufferInRow(air::ChannelInterface op) {
  bool isGet = isa<air::ChannelGetOp>(op);
  auto holdsOther = [&](Operation *scope) {
    bool found = false;
    scope->walk([&](air::ChannelInterface o) {
      if (o != op && o.getChanName() == op.getChanName() &&
          isa<air::ChannelGetOp>(o) == isGet)
        found = true;
    });
    return found;
  };
  int64_t times = 1;
  for (Operation *parent = op->getParentOp();
       parent && !parent->hasTrait<OpTrait::IsIsolatedFromAbove>();
       parent = parent->getParentOp()) {
    if (!isa<scf::ForOp, affine::AffineForOp>(parent))
      continue;
    std::optional<int64_t> trips;
    if (auto scfFor = dyn_cast<scf::ForOp>(parent))
      trips = air::getStaticScfForTripCountAsInt(scfFor);
    else if (auto affineFor = cast<affine::AffineForOp>(parent);
             affineFor.hasConstantBounds())
      trips = air::getStaticAffineForTripCountAsInt(affineFor);
    if (!trips || holdsOther(parent))
      break;
    times *= *trips;
  }
  return times > 1;
}

bool air::buffersShareRotation(air::ChannelOp chan, Value a, Value b) {
  if (a == b)
    return true;
  air::ChannelInterface first;
  bool onA = false, onB = false, rotate = true;
  // The loops holding the two's transfers, and the transfers of each buffer
  // (the arms of a branch in a loop, taking the buffers in turn, are that
  // loop's: not a pass over one).
  llvm::SetVector<Operation *> loops;
  SmallVector<Operation *> movesA, movesB;
  auto visit = [&](air::ChannelInterface op) {
    Value root = air::resolveBufferRoot(op.getMemref());
    if (root != a && root != b)
      return;
    (root == a ? onA : onB) = true;
    if (Operation *loop = op->getParentOfType<LoopLikeOpInterface>())
      loops.insert(loop);
    (root == a ? movesA : movesB).push_back(op);
    if (!first)
      first = op;
    else if (!air::chansPartOfSameRotation(first, op))
      rotate = false;
    // a buffer moved twice in a row could take two of the shared credits,
    // and be refilled before its first fill is read
    if (movesBufferInRow(op))
      rotate = false;
  };
  for (auto get : getChannelGetOpThroughSymbol(chan))
    visit(get);
  for (auto put : getChannelPutOpThroughSymbol(chan))
    visit(put);
  // A loop that moves one of the buffers and not the other, counting the
  // loops nested in it (a core's pass over one of them, as its loops one
  // after the other do), could take every shared credit for that one, and
  // refill it before its first fill is read. Transfers in a loop around a
  // loop that moves both (the prologue of a peeled sliding window) are that
  // rotation's.
  auto movedIn = [](Operation *loop, ArrayRef<Operation *> ops) {
    return llvm::any_of(ops, [&](Operation *o) { return loop->isAncestor(o); });
  };
  if (llvm::any_of(loops, [&](Operation *loop) {
        return movedIn(loop, movesA) != movedIn(loop, movesB);
      }))
    rotate = false;
  return onA && onB && rotate;
}

std::pair<int64_t, int64_t>
air::getLockValuePair(const AIE::AIETargetModel &targetModel,
                      Value buffer_memref, air::ChannelOp air_chan) {
  if (!targetModel.hasProperty(AIE::AIETargetModel::UsesSemaphoreLocks))
    return std::make_pair(0, 0);

  if (!llvm::isa<BaseMemRefType>(buffer_memref.getType()))
    return std::make_pair(-1, -1);

  if (!air_chan)
    return getLockValuePair(targetModel, buffer_memref);

  // Infer semaphore lock values using air.channel. This method enables
  // ping-pong compute-communication overlap. A tile's buffers share a lock
  // pair only with the other slots of their rotation (see getLockForDMA), so
  // only those count.
  auto inRotation = [&](air::ChannelInterface op) {
    return buffersShareRotation(air_chan, buffer_memref,
                                air::resolveBufferRoot(op.getMemref()));
  };
  llvm::SmallSet<Operation *, 2> unique_write_buffers;
  llvm::SmallSet<Operation *, 2> unique_read_buffers;
  for (auto get : getChannelGetOpThroughSymbol(air_chan)) {
    if (isa<AIE::ExternalBufferOp>(buffer_memref.getDefiningOp())) {
      // Shim DMA locks
      unique_write_buffers.clear();
      unique_write_buffers.insert(buffer_memref.getDefiningOp());
      break;
    } else if (auto core_op = get->getParentOfType<AIE::CoreOp>()) {
      if (core_op.getTileOp().getResult() ==
              buffer_memref.getDefiningOp()->getOperand(0) &&
          inRotation(get)) {
        unique_write_buffers.insert(get.getMemref().getDefiningOp());
      }
    }
  }
  for (auto put : getChannelPutOpThroughSymbol(air_chan)) {
    if (isa<AIE::ExternalBufferOp>(buffer_memref.getDefiningOp())) {
      // Shim DMA locks
      unique_read_buffers.clear();
      unique_read_buffers.insert(buffer_memref.getDefiningOp());
      break;
    } else if (auto core_op = put->getParentOfType<AIE::CoreOp>()) {
      if (core_op.getTileOp().getResult() ==
              buffer_memref.getDefiningOp()->getOperand(0) &&
          inRotation(put)) {
        unique_read_buffers.insert(put.getMemref().getDefiningOp());
      }
    }
  }
  return std::make_pair(unique_read_buffers.size(),
                        unique_write_buffers.size());
}

// Helper function that tries to retrieve the underlying AIE::BufferOp by
// unwrapping common memref wrappers (cast or subview)
AIE::BufferOp getUnderlyingBufferOp(Value buffer) {
  // Case 1: Directly defined by an AIE::BufferOp
  if (auto bufferOp = buffer.getDefiningOp<AIE::BufferOp>())
    return bufferOp;

  // Case 2: Defined by a cast (e.g., memref.cast)
  if (auto castOp = buffer.getDefiningOp<CastOpInterface>())
    return getUnderlyingBufferOp(castOp->getOperand(0));

  // Case 3: Defined by a view-like op (e.g., memref.subview), or a chain of
  // them (a subview behind a reshape).
  if (auto viewLikeOp = buffer.getDefiningOp<ViewLikeOpInterface>())
    return getUnderlyingBufferOp(viewLikeOp->getOperand(0));

  // No underlying BufferOp found
  return nullptr;
}

// allocation_info_t impl.

bool xilinx::air::allocation_info_t::valid() {
  return dma_tile.getOperation() != nullptr;
}

AIE::TileLike xilinx::air::allocation_info_t::getDmaTile() { return dma_tile; }

bool xilinx::air::allocation_info_t::foundAlloc(air::ChannelOp channel_op) {
  if (!channel_op)
    return false;
  // Resolving a channel declaration scans the enclosing symbol tables (the
  // aie.device holds every lowered op), and memcpyOps grows with the program.
  // Ops on a different channel cannot resolve to this declaration, so compare
  // the symbol names first and resolve only the ops that could match.
  StringRef name = channel_op.getSymName();
  for (auto o : memcpyOps) {
    auto chan_op = dyn_cast_if_present<air::ChannelInterface>(o);
    if (chan_op && chan_op.getChanName() == name &&
        getChannelDeclarationThroughSymbol(chan_op) == channel_op)
      return true;
  }
  return false;
}

bool xilinx::air::allocation_info_t::foundAllocInColumn(int32_t col) {
  if (!getDmaTile())
    return false;
  auto tileCol = getDmaTile().tryGetCol();
  return tileCol && *tileCol == col;
}

bool xilinx::air::allocation_info_t::foundAlloc(AIE::DMAChannel channel) {
  if (channel.direction == dma_channel.direction &&
      channel.channel == dma_channel.channel)
    return true;
  else
    return false;
}

bool xilinx::air::allocation_info_t::foundAllocInColumn(
    int32_t col, AIE::DMAChannel channel) {
  return foundAllocInColumn(col) && foundAlloc(channel);
}

bool xilinx::air::allocation_info_t::foundAlloc(AIE::TileLike tile,
                                                AIE::DMAChannel channel) {
  if (tile.getOperation() == getDmaTile().getOperation() && foundAlloc(channel))
    return true;
  else
    return false;
}

// TileLike-keyed overloads (RFC #1567). Pointer-equality on the underlying
// Operation* of dma_tile replaces (col, row) integer comparison; same answer,
// no dependence on physical placement coordinates. Works for both AIE::TileOp
// and AIE::LogicalTileOp.
bool xilinx::air::allocation_info_t::foundAlloc(AIE::TileLike tile) {
  return tile && tile.getOperation() == getDmaTile().getOperation();
}

bool xilinx::air::allocation_info_t::foundAlloc(AIE::TileLike tile,
                                                air::MemcpyInterface memcpyOp) {
  if (!foundAlloc(tile))
    return false;
  for (auto o : memcpyOps)
    if (memcpyOp.getOperation() == o)
      return true;
  return false;
}

bool xilinx::air::allocation_info_t::foundAlloc(AIE::TileLike tile,
                                                air::ChannelOp channel_op) {
  return foundAlloc(tile) && foundAlloc(channel_op);
}

bool xilinx::air::allocation_info_t::foundPacketFlowAllocInTile(
    AIE::TileLike tile) {
  if (!foundAlloc(tile))
    return false;
  for (auto o : memcpyOps) {
    auto memcpy_op = dyn_cast_if_present<air::MemcpyInterface>(o);
    if (!memcpy_op)
      continue;
    auto chanTypeRes = air::getChannelType(memcpy_op);
    if (succeeded(chanTypeRes))
      return chanTypeRes.value() == "npu_dma_packet";
  }
  return false;
}

// Same-logical-flow test: same channel declaration and same constant bundle
// indices. A non-constant index cannot be proven equal, so it is distinct.
static bool isSameLogicalFlowEndpoint(air::MemcpyInterface a,
                                      air::MemcpyInterface b) {
  auto chanA = dyn_cast_if_present<air::ChannelInterface>(a.getOperation());
  auto chanB = dyn_cast_if_present<air::ChannelInterface>(b.getOperation());
  if (!chanA || !chanB)
    return false;
  if (air::getChannelDeclarationThroughSymbol(chanA) !=
      air::getChannelDeclarationThroughSymbol(chanB))
    return false;
  auto idxA = chanA.getIndices();
  auto idxB = chanB.getIndices();
  if (idxA.size() != idxB.size())
    return false;
  for (auto [va, vb] : llvm::zip_equal(idxA, idxB)) {
    auto ca = getConstantIntValue(va);
    auto cb = getConstantIntValue(vb);
    if (!ca || !cb || *ca != *cb)
      return false;
  }
  return true;
}

bool xilinx::air::allocation_info_t::foundSameLogicalFlowInTile(
    AIE::TileLike tile, air::MemcpyInterface memcpyOp) {
  if (!foundAlloc(tile))
    return false;
  for (auto o : memcpyOps) {
    auto existingMc = dyn_cast_if_present<air::MemcpyInterface>(o);
    if (existingMc && isSameLogicalFlowEndpoint(existingMc, memcpyOp))
      return true;
  }
  return false;
}

// Do two endpoints feed one FIFO? Beyond isSameLogicalFlowEndpoint, a channel
// declared with a single slot has one FIFO however its ops spell the index:
// `@c[]` and `@c[0]` address the same slot.
static bool isSameChannelFifo(air::MemcpyInterface a, air::MemcpyInterface b) {
  if (isSameLogicalFlowEndpoint(a, b))
    return true;
  auto chanA = dyn_cast<air::ChannelInterface>(a.getOperation());
  auto chanB = dyn_cast<air::ChannelInterface>(b.getOperation());
  if (!chanA || !chanB)
    return false;
  auto decl = air::getChannelDeclarationThroughSymbol(chanA);
  if (!decl || decl != air::getChannelDeclarationThroughSymbol(chanB))
    return false;
  return llvm::all_of(decl.getSize(), [](Attribute s) {
    auto n = dyn_cast<IntegerAttr>(s);
    return n && n.getInt() == 1;
  });
}

// Whether `send`, a send of a re-fed memtile buffer counted `n` sends a fill,
// is made once on each trip of the static loops between it and the buffer's
// fill: the fill is in a block around the send, and those loops' trips
// multiply to n.
static bool isSentOnceATrip(Operation *send, int64_t n) {
  auto memcpy = dyn_cast<air::MemcpyInterface>(send);
  if (!memcpy || !memcpy.getSrcMemref())
    return false;
  auto ty = dyn_cast<BaseMemRefType>(memcpy.getSrcMemref().getType());
  if (!ty || !air::isL2(ty))
    return false;
  llvm::SmallDenseSet<Value> views;
  air::collectBufferAliases(air::resolveBufferRoot(memcpy.getSrcMemref()),
                            views);
  Operation *fill = nullptr;
  for (Value v : views)
    for (Operation *user : v.getUsers())
      if (auto get = dyn_cast<air::ChannelGetOp>(user))
        if (views.contains(get.getDstMemref()) &&
            get->getBlock()->findAncestorOpInBlock(*send))
          fill = user;
  if (!fill)
    return false;
  int64_t trips = 1;
  for (Operation *op = send->getParentOp(); op && !op->isAncestor(fill);
       op = op->getParentOp()) {
    std::optional<int64_t> t;
    if (auto f = dyn_cast<scf::ForOp>(op))
      t = air::getStaticScfForTripCountAsInt(f);
    else if (auto f = dyn_cast<affine::AffineForOp>(op))
      t = air::getStaticAffineForTripCountAsInt(f);
    else
      continue;
    if (!t)
      return false;
    trips *= *t;
  }
  return trips == n;
}

SmallVector<Operation *> air::getCircularChainBDs(
    ArrayRef<Operation *> ops, ArrayRef<Operation *> unit,
    llvm::function_ref<std::optional<int64_t>(Operation *)> sendsPerFill,
    const llvm::DenseMap<Operation *, int64_t> &timesPerTrip) {
  SmallVector<Operation *> bds(unit.begin(), unit.end());
  SmallVector<int64_t> times;
  for (auto *o : unit)
    times.push_back(std::max<int64_t>(timesPerTrip.lookup(o), 1));
  SmallVector<int64_t> sends;
  for (auto *o : unit) {
    auto n = sendsPerFill(o);
    if (!n) {
      bds.clear();
      for (auto [u, t] : llvm::zip_equal(unit, times))
        bds.append(t, u);
      return bds;
    }
    sends.push_back(*n);
  }
  // A send of a re-fed memtile buffer made once on every trip of the loops
  // between it and the buffer's fill (air-annotate-refeed counts those trips)
  // goes out once a trip, in program order with the trip's other transfers:
  // one BD, the chain's passes being the trips. Only a send whose count is not
  // its loops' trips (a folded re-send loop) is several sends back to back.
  for (size_t i = 0; i < unit.size(); i++)
    if (sends[i] > 1 && isSentOnceATrip(unit[i], sends[i]))
      sends[i] = 1;
  bool refed = llvm::any_of(sends, [](int64_t n) { return n != 1; });
  if (!refed && llvm::all_of(times, [](int64_t n) { return n == 1; }))
    return bds;

  // A BD of the unit stands for every transfer in `ops` it is equivalent to.
  // Folding a repeated unit keeps these counts in proportion, but folding a
  // prefix and repeated suffix does not: [x, y, y, y, y] becomes [x, y], with
  // y standing for four transfers. Scale each transfer's sends by its copies,
  // relative to the copies a whole repetition of the unit accounts for.
  if (refed) {
    SmallVector<int64_t> copies(unit.size(), 0);
    for (int64_t slot : getUnitSlots(ops, unit))
      if (slot >= 0)
        copies[slot]++;
    int64_t repetitions = 0;
    for (int64_t c : copies)
      repetitions = std::gcd(repetitions, c);
    if (repetitions == 0)
      return bds;
    for (size_t i = 0; i < unit.size(); i++)
      sends[i] = sends[i] * copies[i] / repetitions;
  }
  // A transfer run several times in a row per trip fills its buffer anew each
  // time, and the other side takes those fills in program order.
  for (size_t i = 0; i < unit.size(); i++)
    sends[i] *= times[i];

  // Each logical flow is a FIFO, and per fill it must see each of its
  // transfers sent as many times as that transfer is re-fed, back to back in
  // program order. A flow with one transfer x re-fed n times wants x^n, which
  // any number of passes dividing n can deliver. A flow with transfers x, y
  // wants x^n y^m, which only a single pass can deliver. Every flow on the
  // chain advances once per pass, so the number of passes per fill is the gcd
  // of what each flow allows.
  // Fills of one transfer in a row are taken in program order between the
  // other transfers' fills, which again only a single pass delivers.
  int64_t passes = 0;
  for (size_t i = 0; i < unit.size(); i++) {
    auto mc = cast<air::MemcpyInterface>(unit[i]);
    bool sharesFlow = times[i] > 1 && unit.size() > 1;
    for (size_t j = 0; j < unit.size() && !sharesFlow; j++)
      sharesFlow =
          j != i && isSameChannelFifo(mc, cast<air::MemcpyInterface>(unit[j]));
    passes = std::gcd(passes, sharesFlow ? int64_t(1) : sends[i]);
  }

  bds.clear();
  for (auto [o, n] : llvm::zip_equal(unit, sends))
    bds.append(n / passes, o);
  return bds;
}

// DMAAllocator impl.

// Sort memcpy ops by id.
static void selection(std::vector<Operation *> &a) {
  llvm::stable_sort(a, [](Operation *x, Operation *y) {
    return cast<air::MemcpyInterface>(x).getId() <
           cast<air::MemcpyInterface>(y).getId();
  });
}

} // namespace xilinx

namespace xilinx {

FailureOr<air::allocation_info_t>
air::DMAAllocator::lookupDMAAllocation(AIE::TileLike tile,
                                       air::MemcpyInterface &memcpyOp) {

  auto isMM2S = isTileOutbound(memcpyOp, dmaMemorySpace);
  if (failed(isMM2S))
    return failure();
  auto allocs = isMM2S.value() ? &mm2s_allocs : &s2mm_allocs;
  for (auto &t : *allocs) {
    if (t.foundAlloc(tile, memcpyOp))
      return t;
  }
  return memcpyOp.emitOpError(
      "failed to look up a DMA allocation. This potentially "
      "indicates a failure in the compilation flow.");
}

// Allocate a reader/writer lock pair. These may be the same or different
// locks depending on the target device.
// For a memtile buffer filled by several writes into disjoint static slots
// and drained slot by slot, k reads per slot, every slot can be filled before
// the first read. The write lock then starts at the number of reads: each
// write acquires k, and each read releases one. A slot is refilled only once
// all k of its reads have released, which holds when every read lies in one
// slot and the reads take the slots in the order they were written, on one
// channel (reads on several channels run independently). The transfers may
// sit in different loops when all their loops have the same bounds and each
// side's transfers form one BD task of their DMA channel: the BD chains then
// take them in program order on every trip. `channelOps` gives the transfers
// on the DMA channel that carries a transfer, in the order its BDs are built.
// Returns 0 for any other buffer.
static int64_t slotBufferWriteLockInit(
    Value buffer,
    function_ref<std::optional<std::vector<Operation *>>(Operation *)>
        channelOps) {
  using Span = std::pair<int64_t, int64_t>;
  auto spanOf = [](air::ChannelInterface chan) -> std::optional<Span> {
    if (chan.getMixedOffsets().empty())
      return std::nullopt;
    int64_t lo = 0, hi = 0;
    for (auto [o, sz, st] :
         llvm::zip(chan.getMixedOffsets(), chan.getMixedSizes(),
                   chan.getMixedStrides())) {
      auto oc = getConstantIntValue(o), sc = getConstantIntValue(sz),
           tc = getConstantIntValue(st);
      if (!oc || !sc || !tc)
        return std::nullopt;
      lo += *oc * *tc;
      hi += (*oc + *sc - 1) * *tc;
    }
    return Span{lo, hi};
  };
  SmallVector<std::pair<Operation *, Span>> writes, reads;
  for (Operation *user : buffer.getUsers()) {
    // Only the air transfers count; the DMA BDs built so far use the
    // buffer too.
    auto memcpyOp = dyn_cast<air::MemcpyInterface>(user);
    if (!memcpyOp)
      continue;
    auto chan = dyn_cast<air::ChannelInterface>(user);
    std::optional<Span> span = chan ? spanOf(chan) : std::nullopt;
    if (!span)
      return 0;
    (buffer == memcpyOp.getSrcMemref() ? reads : writes)
        .push_back({user, *span});
  }
  int64_t nw = writes.size(), nr = reads.size();
  if (nw < 2 || nr < nw || nr % nw)
    return 0;
  // All writes on one channel instance, and all reads on one.
  auto oneChannel = [](auto &ops) {
    auto first = cast<air::ChannelInterface>(ops.front().first);
    return llvm::all_of(ops, [&](auto &p) {
      auto c = cast<air::ChannelInterface>(p.first);
      return c.getChanName() == first.getChanName() &&
             llvm::equal(c.getIndices(), first.getIndices());
    });
  };
  if (!oneChannel(writes) || !oneChannel(reads))
    return 0;
  // The loops from a transfer out to the buffer's region, innermost first;
  // nothing else may lie between.
  Region *top = buffer.getParentRegion();
  auto loopsAround =
      [&](Operation *op) -> std::optional<SmallVector<scf::ForOp>> {
    SmallVector<scf::ForOp> loops;
    for (Region *r = op->getParentRegion(); r != top;) {
      auto loop = dyn_cast_if_present<scf::ForOp>(r->getParentOp());
      if (!loop)
        return std::nullopt;
      loops.push_back(loop);
      r = loop->getParentRegion();
    }
    return loops;
  };
  auto sameBounds = [](scf::ForOp a, scf::ForOp b) {
    return isEqualConstantIntOrValue(a.getLowerBound(), b.getLowerBound()) &&
           isEqualConstantIntOrValue(a.getUpperBound(), b.getUpperBound()) &&
           isEqualConstantIntOrValue(a.getStep(), b.getStep());
  };
  auto first = loopsAround(writes.front().first);
  if (!first)
    return 0;
  for (auto &p : llvm::concat<std::pair<Operation *, Span>>(writes, reads)) {
    auto loops = loopsAround(p.first);
    if (!loops || loops->size() != first->size() ||
        !llvm::all_of(llvm::zip(*loops, *first), [&](auto ab) {
          return sameBounds(std::get<0>(ab), std::get<1>(ab));
        }))
      return 0;
  }
  // On each side, one BD task: a task boundary between two slots would run
  // one slot's transfers for all of its repeats before the next slot's.
  auto oneTask = [&](auto &ops) {
    auto onChannel = channelOps(ops.front().first);
    if (!onChannel)
      return false;
    for (auto &task : air::getRepeatCounts(*onChannel))
      if (task.second.contains(ops.front().first))
        return llvm::all_of(
            ops, [&](auto &p) { return task.second.contains(p.first); });
    return false;
  };
  if (!oneTask(writes) || !oneTask(reads))
    return 0;
  // Program order of the transfers.
  DenseMap<Operation *, int64_t> order;
  int64_t next = 0;
  top->walk<WalkOrder::PreOrder>([&](Operation *op) { order[op] = next++; });
  auto before = [&](auto &a, auto &b) {
    return order.lookup(a.first) < order.lookup(b.first);
  };
  llvm::sort(writes, before);
  llvm::sort(reads, before);
  SmallVector<Span> slots;
  for (auto &w : writes)
    slots.push_back(w.second);
  SmallVector<Span> sorted = slots;
  llvm::sort(sorted);
  for (size_t i = 1; i < sorted.size(); i++)
    if (sorted[i].first <= sorted[i - 1].second)
      return 0;
  int64_t k = nr / nw;
  for (auto [i, r] : llvm::enumerate(reads)) {
    const Span &slot = slots[i / k];
    if (r.second.first < slot.first || r.second.second > slot.second)
      return 0;
  }
  return nr;
}

// The transfers on the DMA channel of `tile` that carries `op`, in the order
// their BDs are chained.
std::optional<std::vector<Operation *>>
air::DMAAllocator::channelOpsOn(AIE::TileLike tile, Operation *op) {
  for (auto *allocs : {&s2mm_allocs, &mm2s_allocs})
    for (auto &a : *allocs) {
      if (!a.foundAlloc(tile) || !llvm::is_contained(a.memcpyOps, op))
        continue;
      std::vector<Operation *> ops;
      for (auto &b : *allocs)
        if (b.foundAlloc(tile, a.dma_channel))
          llvm::append_range(ops, b.memcpyOps);
      return ops;
    }
  return std::nullopt;
}

FailureOr<std::pair<AIE::LockOp, AIE::LockOp>> air::DMAAllocator::getLockForDMA(
    air::MemcpyInterface &memcpyOp, AIE::TileLike tile, Operation *bufferOp,
    bool lockRaceConditionFix, bool lockRaceConditionFixV2) {
  auto alloc = lookupDMAAllocation(tile, memcpyOp);
  if (failed(alloc))
    return memcpyOp->emitOpError("failed to look up dma allocation.");
  AIE::DMAChannel channel = alloc.value().dma_channel;
  // Tile-type predicates derived from TileLike (works for placed and unplaced
  // tiles alike). Avoids depending on physical (col, row) coordinates.
  bool tileIsMemTile = tile.isMemTile();
  air::ChannelOp air_chan = nullptr;
  if (auto air_chan_op =
          dyn_cast_if_present<air::ChannelInterface>(memcpyOp.getOperation())) {
    air_chan = getChannelDeclarationThroughSymbol(air_chan_op);
  }
  const auto &target_model = device.getTargetModel();
  bool UsesSemaphoreLocks =
      target_model.hasProperty(AIE::AIETargetModel::UsesSemaphoreLocks);

  // 3-way shared L1 branch (compute tile only). allocateSharedL1BufferLocks
  // stamped this channel put/get op with prod/cons lock symbol-refs because
  // its buffer is shared across N writer cores AND this DMA participant.
  // Resolve and reuse that exact pair so all participants synchronize on the
  // same locks, instead of allocating a private channel-put pair (which would
  // silently break the 3-way share). Keyed on the op's attribute (only present
  // on genuine 3-way ops), so it takes precedence for those ops and leaves all
  // other callers unaffected.
  if (!tileIsMemTile && UsesSemaphoreLocks) {
    Operation *op = memcpyOp.getOperation();
    auto prodRef = op->getAttrOfType<FlatSymbolRefAttr>("air.shared_prod_lock");
    auto consRef = op->getAttrOfType<FlatSymbolRefAttr>("air.shared_cons_lock");
    if (prodRef && consRef) {
      auto prodLock =
          air::lookupBySymName<AIE::LockOp>(device, prodRef.getValue());
      auto consLock =
          air::lookupBySymName<AIE::LockOp>(device, consRef.getValue());
      if (prodLock && consLock) {
        // Return (cons, prod). generateDmaBd selects
        // acq = isMM2S ? first : second, rel = isMM2S ? second : first.
        // So MM2S reader acquires cons / releases prod; S2MM writer
        // acquires prod / releases cons. Both directions are correct with
        // this single ordering.
        std::pair<AIE::LockOp, AIE::LockOp> pair = {consLock, prodLock};
        lock_allocation_list.push_back(
            {bufferOp, air_chan, channel, pair.first, pair.second});
        return pair;
      }
    }
  }

  // v2: chain-lock branch. Memtile-only; requires the buffer to be a
  // shared L2 with fan-in or fan-out shape (predicate is shape-based), and
  // either v2 on for the design or air.chain_lock on the buffer.
  // Takes precedence over the legacy / v1 paths when it applies.
  if (tileIsMemTile && UsesSemaphoreLocks) {
    auto buf = dyn_cast_or_null<AIE::BufferOp>(bufferOp);
    if (usesChainLock(buf, lockRaceConditionFixV2)) {
      auto clsOrFail = getOrCreateChainLockSet(buf, tile);
      if (failed(clsOrFail))
        return memcpyOp->emitOpError(
            "v2 chain-lock: failed to allocate chain lock set");
      ChainLockSet *cls = clsOrFail.value();
      int stage = computeStageIndexForMemcpyOp(memcpyOp.getOperation(), buf);
      if (stage < 0)
        return memcpyOp->emitOpError(
            "v2 chain-lock: failed to determine BD stage index");
      auto pair = pickChainBdLocks(*cls, channel.direction, stage);
      // Register a lock_allocation_list entry so subsequent reuse-lookup
      // queries on the same (buffer, channel) find the same pair —
      // matches the legacy reuse model for the rare same-channel multi-BD
      // case. Note: the chain-lock branch returns DIFFERENT pairs for
      // different memcpy ops on the same buffer (one per stage), so the
      // legacy "same buffer → same lock" reuse logic in the loop below
      // does NOT apply for v2; we just record this BD's pair.
      lock_allocation_list.push_back(
          {bufferOp, air_chan, channel, pair.first, pair.second});
      return pair;
    }
    // Fall through to the legacy path for non-candidate buffers (e.g.
    // 1:1 single-writer single-reader L2 buffers, or MIMO buffers).
  }

  if (UsesSemaphoreLocks) {
    if (air_chan) {
      // AIE2's semaphore locks may share by air.channels
      for (size_t i = 0; i < lock_allocation_list.size(); i++) {
        if (tileIsMemTile) {
          if (!lockRaceConditionFix ||
              (bufferOp && (bufferOp->hasAttr(air::attrs::CountedLock) ||
                            countedLockBuffers.contains(bufferOp)))) {
            // If memtile, and multiple bds reference the same buffer op, but
            // different DMA channels, then we assume the scenario of having two
            // bds, one S2MM and the other MM2S. This scenario is almost always
            // true due to memtile having no core to communicate data with.
            if (std::get<0>(lock_allocation_list[i]) == bufferOp) {
              return std::make_pair(std::get<3>(lock_allocation_list[i]),
                                    std::get<4>(lock_allocation_list[i]));
            }
          } else {
            // Determine the opposite direction of the given DMA channel.
            // MM2S (Memory-to-Stream) ↔ S2MM (Stream-to-Memory)
            AIE::DMAChannelDir oppo_channel_dir =
                channel.direction == AIE::DMAChannelDir::MM2S
                    ? AIE::DMAChannelDir::S2MM
                    : AIE::DMAChannelDir::MM2S;
            // Case 1: Exact match on (buffer, channel symbol, physical channel
            // number). A channel that moves two buffers needs a lock pair per
            // buffer: each buffer has its own writers, and a shared pair would
            // let one buffer's writer signal a read of the other.
            if (air_chan &&
                (std::get<0>(lock_allocation_list[i]) == bufferOp) &&
                (std::get<1>(lock_allocation_list[i]) == air_chan) &&
                (std::get<2>(lock_allocation_list[i]) == channel)) {
              // Reuse the existing lock entry by appending a new BD with the
              // same locks.
              auto entry =
                  std::make_tuple(bufferOp, air_chan, channel,
                                  std::get<3>(lock_allocation_list[i]),
                                  std::get<4>(lock_allocation_list[i]));
              lock_allocation_list.push_back(entry);
              // Return the (acquire, release) lock pair for this op.
              return std::make_pair(std::get<3>(lock_allocation_list[i]),
                                    std::get<4>(lock_allocation_list[i]));
            }
            // Case 2: Passive-direction DMA op on same buffer (i.e. the
            // direction that may come with dummy channels).
            else if ((std::get<0>(lock_allocation_list[i]) == bufferOp) &&
                     (std::get<2>(lock_allocation_list[i]).direction ==
                      oppo_channel_dir)) {
              // First time we see this on the passive side
              if (!passiveSideBufferUseCounters.count(bufferOp->getResult(0))) {
                passiveSideBufferUseCounters[bufferOp->getResult(0)] =
                    std::make_pair(1, 0); // (activeCount, passiveCount)
                return std::make_pair(std::get<3>(lock_allocation_list[i]),
                                      std::get<4>(lock_allocation_list[i]));
              }
              // All previous passive users have matched active counts (balanced
              // so far)
              else if (passiveSideBufferUseCounters[bufferOp->getResult(0)]
                           .first ==
                       passiveSideBufferUseCounters[bufferOp->getResult(0)]
                           .second) {
                passiveSideBufferUseCounters[bufferOp->getResult(0)].first++;
                passiveSideBufferUseCounters[bufferOp->getResult(0)].second = 0;
                return std::make_pair(std::get<3>(lock_allocation_list[i]),
                                      std::get<4>(lock_allocation_list[i]));
              } else {
                // Still have unmatched passive users — increment passive side
                // count
                passiveSideBufferUseCounters[bufferOp->getResult(0)].second++;
                continue; // Try next entry in lock_allocation_list
              }
            }
          }
        } else if ((std::get<1>(lock_allocation_list[i]) == air_chan) &&
                   (std::get<0>(lock_allocation_list[i])->getOperand(0) ==
                    bufferOp->getOperand(0)) &&
                   (std::get<2>(lock_allocation_list[i]) == channel) &&
                   buffersShareRotation(
                       air_chan, bufferOp->getResult(0),
                       std::get<0>(lock_allocation_list[i])->getResult(0))) {
          // A tile's buffers on one channel that take turns in a rotation
          // share a counting lock pair, and a buffer keeps one pair for all
          // its transfers. Other buffers keep a pair each, as on a memtile
          // (Case 1 above): a shared pair would hold one buffer's next fill
          // until another buffer's last use.
          return std::make_pair(std::get<3>(lock_allocation_list[i]),
                                std::get<4>(lock_allocation_list[i]));
        } else if ((std::get<0>(lock_allocation_list[i]) == bufferOp) &&
                   (std::get<2>(lock_allocation_list[i]) == channel)) {
          // Same physical buffer and same DMA channel but different
          // air.channel symbols. This handles multiple outbound puts sharing
          // a staging buffer (e.g., K and V writeback through the same L1
          // buffer).
          return std::make_pair(std::get<3>(lock_allocation_list[i]),
                                std::get<4>(lock_allocation_list[i]));
        }
      }
    } else {
      for (size_t i = 0; i < lock_allocation_list.size(); i++) {
        if ((std::get<0>(lock_allocation_list[i]) == bufferOp) &&
            (std::get<2>(lock_allocation_list[i]) == channel)) {
          return std::make_pair(std::get<3>(lock_allocation_list[i]),
                                std::get<4>(lock_allocation_list[i]));
        }
        // Else if memtile, and multiple bds reference the same buffer, but
        // different DMA channels, then we assume the scenario of having two
        // bds, one S2MM and the other MM2S. This scenario is almost always true
        // due to memtile having no core to communicate data with.
        else if (tileIsMemTile &&
                 std::get<0>(lock_allocation_list[i]) == bufferOp) {
          return std::make_pair(std::get<3>(lock_allocation_list[i]),
                                std::get<4>(lock_allocation_list[i]));
        }
      }
    }
  } else {
    for (size_t i = 0; i < lock_allocation_list.size(); i++) {
      // If multiple bds reference the same buffer and DMA channel
      if ((std::get<0>(lock_allocation_list[i]) == bufferOp) &&
          (std::get<2>(lock_allocation_list[i]) == channel)) {
        return std::make_pair(std::get<3>(lock_allocation_list[i]),
                              std::get<4>(lock_allocation_list[i]));
      }
    }
  }
  if (!bufferOp) {
    return memcpyOp->emitOpError(
        "failed to materialize src/dst memref into AIE.BufferOp.");
  }
  std::pair<int64_t, int64_t> init_pair;
  if (tileIsMemTile)
    init_pair = lockRaceConditionFix && heldLockBuffers.contains(bufferOp)
                    ? std::make_pair<int64_t, int64_t>(1, 1)
                    : getLockValuePair(target_model, bufferOp->getResult(0));
  else
    init_pair =
        getLockValuePair(target_model, bufferOp->getResult(0), air_chan);
  auto init = std::max(init_pair.first, init_pair.second);
  if (tileIsMemTile && UsesSemaphoreLocks)
    init = std::max(
        init,
        slotBufferWriteLockInit(
            bufferOp->getResult(0),
            [&](Operation *op) -> std::optional<std::vector<Operation *>> {
              return channelOpsOn(tile, op);
            }));

  // Consumerless memtile drain: emit ONE self-recycling lock (returned as both
  // pair elements) so the receiving BD acquires AND releases the same lock and
  // re-arms every dispatch. A distinct producer/consumer pair would deadlock on
  // the 2nd dispatch (no consumer to release the producer lock). generateDmaBd
  // emits acquire(self,1)/release(self,1) automatically when both pair elements
  // are the same lock. Scoped by nR==0 -> mutually exclusive with the
  // chain-lock / shared-L1 / producer->consumer paths above.
  if (UsesSemaphoreLocks && tileIsMemTile &&
      isConsumerlessMemtileDrain(dyn_cast_or_null<AIE::BufferOp>(bufferOp))) {
    auto selfLock = allocateLockOp(
        device, tile, static_cast<int>(std::max<int64_t>(init, 1)));
    lock_allocation_list.push_back(
        {bufferOp, air_chan, channel, selfLock, selfLock});
    return std::make_pair(selfLock, selfLock);
  }

  OpBuilder builder(bufferOp);
  auto rlock = allocateLockOp(device, tile, 0);
  // air.refeed_count=N (single-buffer count-free re-broadcast): the fill (S2MM)
  // does AcquireGreaterEqual N on the empty/write lock so that ONE fill enables
  // N count-free MM2S re-broadcasts (generateDmaBd sets acq/rel = N for the
  // fill BD when the buffer carries air.refeed_count). The write lock must
  // therefore INIT to N -- with the default slot-count init the first
  // AcquireGreaterEqual N can never fire and the producer feeding the buffer
  // deadlocks.
  // getRefeedCount guarantees 1 <= count <= INT32_MAX, so this init fits the
  // 32-bit lock without truncation.
  int64_t wlockInit = init;
  if (UsesSemaphoreLocks)
    wlockInit = std::max(wlockInit, air::getRefeedCount(bufferOp));
  auto wlock = UsesSemaphoreLocks
                   ? allocateLockOp(device, tile, static_cast<int>(wlockInit))
                   : rlock;
  lock_allocation_list.push_back({bufferOp, air_chan, channel, rlock, wlock});
  return std::make_pair(rlock, wlock);
}

// Allocate a new DMA channel
FailureOr<air::allocation_info_t> air::DMAAllocator::allocNewDmaChannel(
    air::MemcpyInterface &memcpyOp, AIE::TileLike tile, int chan, int col = -1,
    int row = -1, std::vector<int> dma_id = {}) {
  if (!tile) {
    return memcpyOp.emitOpError("failed to get the AIE tile. This indicates a "
                                "potential error in the compilation flow.");
  }
  auto isMM2S = isTileOutbound(memcpyOp, dmaMemorySpace);
  if (failed(isMM2S))
    return failure();
  auto allocs = isMM2S.value() ? &mm2s_allocs : &s2mm_allocs;
  AIE::DMAChannel aie_chan;
  aie_chan.direction =
      isMM2S.value() ? AIE::DMAChannelDir::MM2S : AIE::DMAChannelDir::S2MM;
  aie_chan.channel = chan;
  for (auto &t : *allocs) {
    if (t.foundAlloc(tile)) {
      if (t.dma_channel.direction == aie_chan.direction &&
          t.dma_channel.channel == aie_chan.channel) {
        t.memcpyOps.push_back(memcpyOp.getOperation());
        return t;
      }
    }
    if (t.foundAlloc(tile, getChannelDeclarationThroughSymbol(
                               dyn_cast_if_present<air::ChannelInterface>(
                                   memcpyOp.getOperation())))) {
      t.memcpyOps.push_back(memcpyOp.getOperation());
      return t;
    }
  }
  air::allocation_info_t output = {tile,
                                   col,
                                   row,
                                   aie_chan,
                                   chan,
                                   /*packet_flow_id=*/-1,
                                   /*otherSideLTO=*/nullptr,
                                   dma_id,
                                   {memcpyOp.getOperation()}};
  allocs->push_back(output);
  return output;
}

// Sort all ops being allocated to each DMA channel (based on id which indicates
// op sequence), to avoid ping-pong deadlock.
void air::DMAAllocator::sortMemcpyOps(std::vector<Operation *> dma_memcpy_ops) {
  for (auto &alloc : mm2s_allocs) {
    selection(alloc.memcpyOps);
  }
  for (auto &alloc : s2mm_allocs) {
    selection(alloc.memcpyOps);
  }
}

// TileDMAAllocator impl.

// A very simple scheme to allocate channels for dma operations:
//  <description>

static Operation *channelDeclOf(Operation *o) {
  auto c = dyn_cast_if_present<air::ChannelInterface>(o);
  if (!c)
    return nullptr;
  auto d = air::getChannelDeclarationThroughSymbol(c);
  return d ? d.getOperation() : nullptr;
}

// Whether `a` and `b` sit in different regions of one scf.if or
// scf.index_switch, so that at most one of them runs.
static bool onExclusivePaths(Operation *a, Operation *b) {
  for (Region *r = a->getParentRegion(); r;
       r = r->getParentOp()->getParentRegion()) {
    Operation *p = r->getParentOp();
    if (!p->isProperAncestor(b))
      continue;
    return isa<scf::IfOp, scf::IndexSwitchOp>(p) &&
           !r->isAncestor(b->getParentRegion());
  }
  return false;
}

// Whether the flow `op` belongs to delivers more than once per dispatch of
// `scope`: `op` sits in a loop below `scope`, or `scope` holds another
// transfer of the same kind on the same channel that can run with it.
static bool flowRepeats(Operation *op, Operation *scope) {
  for (Operation *p = op->getParentOp(); p && p != scope; p = p->getParentOp())
    if (isa<scf::ForOp, scf::WhileOp, affine::AffineForOp>(p))
      return true;
  Operation *decl = channelDeclOf(op);
  if (!decl || !scope)
    return false;
  bool other = false;
  scope->walk([&](air::ChannelInterface c) {
    Operation *o = c.getOperation();
    if (o != op && o->getName() == op->getName() && channelDeclOf(o) == decl &&
        !onExclusivePaths(o, op))
      other = true;
  });
  return other;
}

int air::getNumTileDMAChannels(AIE::TileLike tile, bool isMM2S) {
  return isMM2S ? tile.getNumDestConnections(AIE::WireBundle::DMA)
                : tile.getNumSourceConnections(AIE::WireBundle::DMA);
}

FailureOr<air::allocation_info_t>
air::TileDMAAllocator::simpleDmaChannelAlloc(air::MemcpyInterface &memcpyOp,
                                             AIE::TileOp tile, int chan) {
  if (!tile) {
    return memcpyOp.emitOpError(
        "failed to get a tile. This indicates a potential compilation "
        "failure.");
  }
  auto isMM2S = isTileOutbound(memcpyOp, dmaMemorySpace);
  if (failed(isMM2S))
    return failure();
  auto allocs = isMM2S.value() ? &mm2s_allocs : &s2mm_allocs;

  // Check if allocating for a packet flow (packet flow supports channel time
  // multiplexing)
  bool isPacketFlowOp = false;
  auto chanTypeRes = getChannelType(memcpyOp);
  if (succeeded(chanTypeRes)) {
    isPacketFlowOp = chanTypeRes.value() == "npu_dma_packet";
  }

  // Compute-tile DMA channel pin: a channel decl carrying an
  // `air.tile_dma_channel` IntegerAttr forces this flow onto that physical DMA
  // channel index. Used when two flows on the same tile
  // must keep fixed, distinct physical channels because their routes would
  // otherwise collide. The pin is an explicit override: apply it even when a
  // channel index was already chosen by the flow-level allocation phase
  // (callers may pass a pre-set `chan`), otherwise convergent channels whose
  // channel is fixed before this call would ignore the pin.
  bool chanPinned = false;
  if (auto chanIf =
          dyn_cast_if_present<air::ChannelInterface>(memcpyOp.getOperation()))
    if (auto chanDecl = getChannelDeclarationThroughSymbol(chanIf))
      if (auto a = chanDecl->getAttrOfType<mlir::IntegerAttr>(
              air::attrs::TileDmaChannel)) {
        int pinned = (int)a.getInt();
        // Validate against the tile's available DMA channels for this
        // direction; an out-of-range pin would otherwise create an invalid
        // allocation.
        int numChans = getNumTileDMAChannels(tile, isMM2S.value());
        if (pinned < 0 || pinned >= numChans)
          return memcpyOp.emitOpError("air.tile_dma_channel = ")
                 << pinned << " is out of range [0, " << numChans
                 << ") for the " << (isMM2S.value() ? "MM2S" : "S2MM")
                 << " DMA channels of tile (" << tile.getCol() << ", "
                 << tile.getRow() << ")";
        chan = pinned;
        chanPinned = true;
      }

  // Search for existing dma channel allocation
  unsigned num_allocs = 0;
  for (auto &t : *allocs) {
    if (t.foundAlloc(tile))
      num_allocs++;
    if (t.foundAlloc(tile, memcpyOp))
      return t;
    if (t.foundAlloc(tile,
                     AIE::DMAChannel{isMM2S.value() ? AIE::DMAChannelDir::MM2S
                                                    : AIE::DMAChannelDir::S2MM,
                                     chan})) {
      t.memcpyOps.push_back(memcpyOp.getOperation());
      return t;
    }
    // Search for existing packet-flow allocations on this tile, and try to
    // reuse the channel allocation. Skipped when this flow is channel-pinned:
    // the pin dictates the physical channel, and same-channel reuse is already
    // handled above -- cross-channel packet reuse would silently override the
    // pin.
    //
    // An S2MM BD ring takes arrivals in ring order, whichever flow they come
    // from: the packet header routes to the tile, not to a BD. Two distinct
    // inbound flows that both repeat come from independent producers whose
    // arrivals interleave in no fixed order, so on one ring they land in each
    // other's buffers. Such a pair gets channels of its own. Transfers of one
    // flow, flows where at most one side repeats, and outbound rings, which
    // the core drives in program order, still share.
    if (isPacketFlowOp && !chanPinned && t.foundPacketFlowAllocInTile(tile)) {
      Operation *newOp = memcpyOp.getOperation();
      // The core this tile runs; the herd if the body is not outlined yet.
      Operation *scope = newOp->getParentOfType<AIE::CoreOp>();
      if (!scope)
        scope = newOp->getParentOfType<air::HerdOp>();
      Operation *newDecl = channelDeclOf(newOp);
      bool sameFlow = newDecl && llvm::all_of(t.memcpyOps, [&](Operation *o) {
                        return channelDeclOf(o) == newDecl;
                      });
      bool bothRepeat =
          flowRepeats(newOp, scope) &&
          llvm::any_of(t.memcpyOps, [&](Operation *o) {
            return channelDeclOf(o) != newDecl && flowRepeats(o, scope);
          });
      if (isMM2S.value() || sameFlow || !bothRepeat) {
        t.memcpyOps.push_back(newOp);
        return t;
      }
    }
  }
  // Need to allocate a new one
  int tile_dma_channels = getNumTileDMAChannels(tile, isMM2S.value());
  // An inbound packet flow gets here when the tile has no packet ring it can
  // share (see above), so it needs an S2MM channel nothing uses yet. The
  // round-robin's pick is used when free; it is not always free once some
  // flows are pinned.
  if (isPacketFlowOp && !isMM2S.value() && chan == -1) {
    llvm::SmallBitVector taken(tile_dma_channels);
    for (auto &t : *allocs)
      if (t.foundAlloc(tile) && t.dma_channel.channel >= 0 &&
          t.dma_channel.channel < tile_dma_channels)
        taken.set(t.dma_channel.channel);
    int free = num_allocs % tile_dma_channels;
    if (taken.test(free))
      free = taken.find_first_unset();
    if (free < 0) {
      memcpyOp->emitError()
          << "no S2MM channel left for this inbound packet flow: the tile's "
          << tile_dma_channels
          << " are taken by flows it cannot share a BD ring with. Merge "
             "transfers into fewer, wider ones or spread the consumer over "
             "more tiles";
      return failure();
    }
    chan = free;
  }
  if (chan == -1)
    chan = num_allocs % tile_dma_channels;
  return air::DMAAllocator::allocNewDmaChannel(memcpyOp, tile, chan);
}

// Two transfers occupy the same slot of the emitted ring if the emitter would
// fold them onto one BD. That is either strict BD equivalence, or -- because
// getRepeatCounts also folds N-buffer rotations -- two slots of one rotation.
static bool sameBDSlot(Operation *a, Operation *b) {
  if (air::memcpyIMappedToEquivalentBDs(a, b))
    return true;
  auto ca = dyn_cast_if_present<air::ChannelInterface>(a);
  auto cb = dyn_cast_if_present<air::ChannelInterface>(b);
  return ca && cb && air::chansPartOfSameRotation(ca, cb);
}

// The conditional-arm path a chain op sits on, as the list of enclosing
// branching ops paired with the region index taken to reach the op. Two ops
// are on mutually exclusive paths iff their keys agree on some branching op
// but disagree on its region index.
static SmallVector<std::pair<Operation *, unsigned>>
getCondPathKey(Operation *op, Operation *stopAt) {
  SmallVector<std::pair<Operation *, unsigned>> key;
  Region *r = op->getParentRegion();
  while (r && r->getParentOp() && r->getParentOp() != stopAt) {
    Operation *parent = r->getParentOp();
    if (isa<scf::IfOp, scf::IndexSwitchOp>(parent))
      key.push_back({parent, r->getRegionNumber()});
    r = parent->getParentRegion();
  }
  std::reverse(key.begin(), key.end());
  return key;
}

// A BD ring is walked strictly in order; a packet header routes a transfer to
// the tile but does not select which BD receives it. So every feasible control
// path through the consumer must present the SAME sequence of BDs -- otherwise
// one path delivers a different number (or a different order) of transfers
// than the ring was built for, the BD pointer slips, and a transfer eventually
// meets a BD belonging to another flow.
//
// Checked per branching op: for each region of that op, project the chain onto
// the transfers reachable through it. Regions contributing no transfer give an
// empty word, which is the "hole" case (one arm forgets to consume a flow the
// other arm does).
//
// `emptyPathsOk` drops the hole case, which is the difference between the two
// directions. A CONSUMER that skips an arrival still receives it -- the packet
// arrives, lands on whatever BD the pointer sits on, and the ring is out of
// step from then on. A PRODUCER that takes an arm issuing nothing simply does
// not advance the ring: it is where it was, still aligned, provided the arms
// that do issue each cover a whole cycle -- which the equivalence check on the
// remaining non-empty words is what establishes.
static bool allPathWordsEquivalent(ArrayRef<Operation *> ops, Operation *stopAt,
                                   bool emptyPathsOk = false) {
  llvm::SetVector<Operation *> branchOps;
  llvm::DenseMap<Operation *, SmallVector<std::pair<Operation *, unsigned>>>
      keys;
  for (auto *o : ops) {
    keys[o] = getCondPathKey(o, stopAt);
    for (auto &[brOp, regionIdx] : keys[o])
      branchOps.insert(brOp);
  }

  for (auto *brOp : branchOps) {
    // Word per region of this branching op, in chain order.
    SmallVector<SmallVector<Operation *>> words(brOp->getNumRegions());
    for (auto *o : ops)
      for (auto &[k, regionIdx] : keys[o])
        if (k == brOp)
          words[regionIdx].push_back(o);

    // Every region of an scf.if / scf.index_switch is reachable, so all of
    // them must match -- including an absent else, whose empty word is the
    // hole case (one path forgets to consume a flow the other one does).
    SmallVector<Operation *> *ref = nullptr;
    for (auto [i, w] : llvm::enumerate(words)) {
      if (emptyPathsOk && w.empty())
        continue;
      if (!ref) {
        ref = &words[i];
        continue;
      }
      if (w.size() != ref->size())
        return false;
      for (auto [a, b] : llvm::zip_equal(w, *ref))
        if (!sameBDSlot(a, b))
          return false;
    }
  }
  return true;
}

// Why a chain's BD ring cannot stay in step with the transfers crossing it, or
// an empty string when it can. Direction-neutral: the ring walks in order and
// the header does not select a BD, so the same reasoning bounds both the S2MM
// arrivals and the MM2S departures.
static std::string diagnoseBDChain(ArrayRef<Operation *> ops, Operation *stopAt,
                                   bool emptyPathsOk = false) {
  if (ops.size() <= 1)
    return "";

  llvm::SetVector<Operation *> opSet;
  for (auto *o : ops)
    opSet.insert(o);

  // Homogeneous ring: every BD is interchangeable, so no arrival can land on a
  // BD meant for something else no matter where the pointer is.
  if (air::getUniqueBDPattern(opSet).size() == 1)
    return "";

  // Note the emitter's BD-task count is deliberately NOT a criterion: several
  // repeat-count buckets lower to a sequence of finite tasks that is re-armed
  // per dispatch, so the chain still covers exactly one round of arrivals.
  // Drift comes only from paths that deliver different rounds.
  if (!allPathWordsEquivalent(ops, stopAt, emptyPathsOk))
    return "control-flow paths deliver different BD sequences: the ring was "
           "built for one path's transfers and will slip on the others";

  // Not checked: that independent producers cannot reorder the arrivals
  // relative to the consumer's program order. That needs cross-herd ordering
  // the pass does not have, so convergent flows are trusted to be time-
  // disjoint.
  return "";
}

void air::TileDMAAllocator::repairS2MMChains(
    std::vector<MemcpyBundleAsFlow> &memcpy_flows) {
  // One BD chain is built per (tile, channel) from the concatenation of every
  // allocation mapped to it, in s2mm_allocs order -- mirror that grouping
  // exactly (see the tile_dma_memcpys construction in AIRToAIEPass.cpp), since
  // allocations that each fold in isolation can still concatenate into a chain
  // that does not.
  llvm::MapVector<std::pair<Operation *, int>, SmallVector<size_t>> chains;
  llvm::DenseMap<Operation *, llvm::SmallDenseSet<int>> usedChansPerTile;
  for (auto [i, alloc] : llvm::enumerate(s2mm_allocs))
    if (alloc.dma_tile) {
      Operation *t = alloc.dma_tile.getOperation();
      chains[{t, alloc.dma_channel.channel}].push_back(i);
      usedChansPerTile[t].insert(alloc.dma_channel.channel);
    }

  auto declOf = [](Operation *o) -> Operation * {
    auto chan = dyn_cast_if_present<air::ChannelInterface>(o);
    if (!chan)
      return nullptr;
    auto decl = air::getChannelDeclarationThroughSymbol(chan);
    return decl ? decl.getOperation() : nullptr;
  };

  for (auto &[key, allocIdxs] : chains) {
    auto tile = s2mm_allocs[allocIdxs.front()].dma_tile;
    std::vector<Operation *> ops;
    for (size_t i : allocIdxs)
      llvm::append_range(ops, s2mm_allocs[i].memcpyOps);
    if (ops.size() <= 1)
      continue;

    // Only a chain hosting more than one logical flow can mis-deliver ACROSS
    // flows, which is the deadlock at issue. A single-flow chain that slips
    // writes its own slices out of order -- a different matter, and where it
    // happens today, deliberate.
    llvm::SetVector<Operation *> decls;
    for (auto *o : ops) {
      auto *d = declOf(o);
      if (!d) {
        decls.clear(); // Unkeyed transfer: not attributable to a flow.
        break;
      }
      decls.insert(d);
    }
    if (decls.size() < 2)
      continue;

    // Bound the control-flow walk at the core body: transfers in different
    // herds are different consumers and share no BD ring.
    Operation *stopAt = ops.front()->getParentOfType<air::HerdOp>();
    std::string why = diagnoseBDChain(ops, stopAt);
    if (why.empty())
      continue;

    // Peel the one flow whose removal leaves BOTH halves in step. A flow that
    // was pinned or marked dedicated already states where it belongs, so it is
    // not ours to move.
    Operation *peelDecl = nullptr;
    std::vector<Operation *> moved, rest;
    for (auto *d : decls) {
      if (d->hasAttr(air::attrs::TileDmaChannel))
        continue;
      std::vector<Operation *> m, r;
      for (auto *o : ops)
        (declOf(o) == d ? m : r).push_back(o);
      if (m.empty() || r.empty())
        continue;
      // A half carrying one flow is out of scope for the same reason the whole
      // chain would be: it has no other flow's BD to land on.
      auto halfInStep = [&](ArrayRef<Operation *> half) {
        llvm::SetVector<Operation *> hd;
        for (auto *o : half)
          hd.insert(declOf(o));
        return hd.size() < 2 || diagnoseBDChain(half, stopAt).empty();
      };
      if (!halfInStep(m) || !halfInStep(r))
        continue;
      peelDecl = d;
      moved = m;
      rest = r;
      break;
    }

    auto &used = usedChansPerTile[key.first];
    int numChans = getNumTileDMAChannels(tile, /*isMM2S=*/false);
    int freeChan = -1;
    for (int c = 0; c < numChans; c++)
      if (!used.count(c)) {
        freeChan = c;
        break;
      }

    if (!peelDecl || freeChan < 0) {
      // Nothing to move, or nowhere to move it. Emitting a design that is
      // expected to hang is worth saying out loud.
      auto diag = ops.front()->emitWarning()
                  << "compute-tile S2MM channel " << key.second
                  << " multiplexes " << decls.size() << " flows over "
                  << ops.size() << " transfers, but " << why
                  << ". The receiver is expected to deadlock after the first "
                     "dispatch";
      if (!peelDecl)
        diag << ", and no single flow can be peeled off to fix it. Equalize "
                "the paths so each delivers the same transfers";
      else
        diag << ", and the tile has no spare S2MM channel to move @"
             << cast<air::ChannelOp>(peelDecl).getSymName()
             << " onto. Equalize the paths so each delivers the same "
                "transfers";
      for (auto *d : decls)
        diag.attachNote(d->getLoc()) << "flow on this chain";
      continue;
    }

    // Retarget an allocation whose transfers all move; split the rest.
    SmallVector<allocation_info_t> splits;
    for (size_t i : allocIdxs) {
      std::vector<Operation *> keepOps, moveOps;
      for (auto *o : s2mm_allocs[i].memcpyOps)
        (declOf(o) == peelDecl ? moveOps : keepOps).push_back(o);
      if (moveOps.empty())
        continue;
      s2mm_allocs[i].packet_flow_id = -1; // reassigned on flow connection
      if (keepOps.empty()) {
        s2mm_allocs[i].dma_channel = {AIE::DMAChannelDir::S2MM, freeChan};
        s2mm_allocs[i].tile_channel = freeChan;
        continue;
      }
      allocation_info_t split = s2mm_allocs[i];
      split.dma_channel = {AIE::DMAChannelDir::S2MM, freeChan};
      split.tile_channel = freeChan;
      split.memcpyOps = moveOps;
      s2mm_allocs[i].memcpyOps = keepOps;
      splits.push_back(split);
    }
    llvm::append_range(s2mm_allocs, splits);
    used.insert(freeChan);

    // The flows are connected from the bundle's own copy of the allocation, so
    // leaving it behind would route the packet to the channel the BDs just
    // left.
    for (auto &f : memcpy_flows) {
      if (f.air_flow_op != peelDecl)
        continue;
      for (auto &fa : f.S2MM_alloc) {
        if (!fa.dma_tile || fa.dma_tile.getOperation() != key.first)
          continue;
        if (fa.dma_channel.direction != AIE::DMAChannelDir::S2MM ||
            fa.dma_channel.channel != key.second)
          continue;
        fa.dma_channel.channel = freeChan;
        fa.tile_channel = freeChan;
      }
    }
    LLVM_DEBUG(llvm::dbgs()
               << "repaired S2MM chain on tile " << tile.getOperation()
               << ": moved " << moved.size() << " of " << ops.size()
               << " transfers to channel " << freeChan << "\n");
  }
}

void air::TileDMAAllocator::spreadCollapsedPacketChannels(
    std::vector<MemcpyBundleAsFlow> &memcpy_flows) {
  auto declOf = [](Operation *o) -> Operation * {
    auto chan = dyn_cast_if_present<air::ChannelInterface>(o);
    if (!chan)
      return nullptr;
    auto decl = air::getChannelDeclarationThroughSymbol(chan);
    return decl ? decl.getOperation() : nullptr;
  };
  // A decl the front end has already placed on this tile. Unlike at the shim,
  // `air.tile_dma_channel` IS about this tile's channel, so it is honoured here
  // as the explicit override it is documented to be. `broadcast_shape` is not
  // consulted: a broadcast constrains the SOURCE port it fans out from, which
  // says nothing about which channel each receiving core takes it in on.
  auto isImmovable = [](Operation *decl) {
    return decl->hasAttr(air::attrs::TileDmaChannel);
  };
  // Whether the flow this transfer belongs to travels as packets. Read from the
  // memcpy op, the same way simpleDmaChannelAlloc decides whether to multiplex,
  // so the two agree on what a packet flow is even after the pass has converted
  // a circuit channel into one.
  auto isPacket = [](Operation *o) {
    auto mc = dyn_cast_if_present<air::MemcpyInterface>(o);
    if (!mc)
      return false;
    auto ct = air::getChannelType(mc);
    return succeeded(ct) && *ct == "npu_dma_packet";
  };

  // The tiles a flow is produced by. Taken from the bundle: an allocation only
  // knows its own side of the flow.
  auto sourceTilesOf = [&memcpy_flows](Operation *decl) {
    llvm::SmallPtrSet<Operation *, 4> tiles;
    for (auto &f : memcpy_flows) {
      if (f.air_flow_op != decl)
        continue;
      for (auto &fa : f.MM2S_alloc)
        if (fa.dma_tile)
          tiles.insert(fa.dma_tile.getOperation());
    }
    return tiles;
  };

  // What KIND of thing produces a flow: the shim, or somewhere on the array.
  // Used only when a ring has more producers than the tile has channels and
  // some must share: the on-array producers share, and the shim, whose
  // DDR-backed traffic nothing on the array paces, keeps its own channel.
  auto producedOffArray = [&](Operation *decl) {
    for (auto *t : sourceTilesOf(decl)) {
      if (auto lt = dyn_cast<AIE::LogicalTileOp>(t))
        return lt.getTileType() == AIE::AIETileType::ShimNOCTile;
      if (auto pt = dyn_cast<AIE::TileOp>(t))
        return pt.getRow() == 0;
    }
    return false;
  };

  // One chain as the emitter sees it: every allocation mapped to a
  // (tile, channel), the flows on it in a deterministic order, and which of
  // those flows are packet flows.
  struct Chain {
    SmallVector<size_t> allocIdxs;
    SmallVector<Operation *> order;
    llvm::SmallPtrSet<Operation *, 4> packetDecls;
    std::vector<Operation *> ops;
    bool unkeyed = false;
  };

  for (auto *allocs : {&mm2s_allocs, &s2mm_allocs}) {
    if (allocs->empty())
      continue;
    AIE::DMAChannelDir dir = allocs->front().dma_channel.direction;
    bool isMM2S = dir == AIE::DMAChannelDir::MM2S;

    // Where each allocation sat before the pass ran. A split has to be APPENDED
    // when it is made -- inserting into the vector mid-pass would invalidate
    // the chain indices still to be visited -- but appending also reorders the
    // allocations, and this vector is the order flows are later created in.
    // The pathfinder is greedy, so that order decides routes: llama-3.2-1b
    // routes under one order of the rope tile's two packet appends and fails to
    // route under the other, on identical channels. Changing which channel a
    // flow uses is this pass's business; changing the order they are emitted in
    // is not. So a split remembers the position of the allocation it came from,
    // and the vector is put back in that order at the end, each split sitting
    // immediately after its parent.
    SmallVector<size_t> origPos(allocs->size());
    std::iota(origPos.begin(), origPos.end(), 0);

    // Chains are keyed exactly as the emitter groups them: one per
    // (tile, channel), over every allocation mapped to it. Rebuilt between
    // phases, since moving a flow changes the grouping.
    auto buildChains = [&]() {
      llvm::MapVector<std::pair<Operation *, int>, Chain> chains;
      for (auto [i, alloc] : llvm::enumerate(*allocs)) {
        if (!alloc.dma_tile)
          continue;
        auto &c =
            chains[{alloc.dma_tile.getOperation(), alloc.dma_channel.channel}];
        c.allocIdxs.push_back(i);
        for (auto *o : alloc.memcpyOps) {
          c.ops.push_back(o);
          auto *d = declOf(o);
          if (!d) {
            c.unkeyed = true; // not attributable to a flow: leave it alone
            continue;
          }
          if (!llvm::is_contained(c.order, d))
            c.order.push_back(d);
          if (isPacket(o))
            c.packetDecls.insert(d);
        }
      }
      return chains;
    };
    auto channelsInUse = [&](Operation *tileOp) {
      llvm::SmallDenseSet<int> used;
      for (auto &alloc : *allocs)
        if (alloc.dma_tile && alloc.dma_tile.getOperation() == tileOp)
          used.insert(alloc.dma_channel.channel);
      return used;
    };

    // (tile, channel) pairs this pass has written to, so program order can be
    // restored on exactly those and nothing else.
    llvm::SetVector<std::pair<Operation *, int>> touched;

    // Move every transfer of `moveDecl` currently on (tileOp, fromChan) to
    // `toChan`: retarget an allocation whose transfers all move, split the
    // rest, and follow with the bundle's own copy -- the flows are connected
    // from that copy, so leaving it behind would route the packet to the
    // channel the BDs just left.
    auto moveFlow = [&](ArrayRef<size_t> allocIdxs, Operation *moveDecl,
                        Operation *tileOp, int fromChan, int toChan) {
      touched.insert({tileOp, fromChan});
      touched.insert({tileOp, toChan});
      SmallVector<std::pair<size_t, allocation_info_t>> splits;
      for (size_t i : allocIdxs) {
        std::vector<Operation *> keepOps, moveOps;
        for (auto *o : (*allocs)[i].memcpyOps)
          (declOf(o) == moveDecl ? moveOps : keepOps).push_back(o);
        if (moveOps.empty())
          continue;
        (*allocs)[i].packet_flow_id = -1; // reassigned on flow connection
        if (keepOps.empty()) {
          (*allocs)[i].dma_channel = {dir, toChan};
          (*allocs)[i].tile_channel = toChan;
          continue;
        }
        allocation_info_t split = (*allocs)[i];
        split.dma_channel = {dir, toChan};
        split.tile_channel = toChan;
        split.memcpyOps = moveOps;
        (*allocs)[i].memcpyOps = keepOps;
        splits.push_back({origPos[i], split});
      }
      for (auto &[parentPos, split] : splits) {
        allocs->push_back(split);
        origPos.push_back(parentPos);
      }

      for (auto &f : memcpy_flows) {
        if (f.air_flow_op != moveDecl)
          continue;
        for (auto *side : {&f.MM2S_alloc, &f.S2MM_alloc})
          for (auto &fa : *side) {
            if (!fa.dma_tile || fa.dma_tile.getOperation() != tileOp)
              continue;
            if (fa.dma_channel.direction != dir ||
                fa.dma_channel.channel != fromChan)
              continue;
            fa.dma_channel.channel = toChan;
            fa.tile_channel = toChan;
            fa.packet_flow_id = -1;
          }
      }
      LLVM_DEBUG(llvm::dbgs()
                 << "TileDMAAllocator::spreadCollapsedPacketChannels: moved @"
                 << cast<air::ChannelOp>(moveDecl).getSymName() << " to "
                 << (isMM2S ? "MM2S" : "S2MM") << " " << toChan << "\n");
    };

    // Is sharing this ring a hazard, or merely a choice? Collapse is not free
    // to undo -- several flows on one channel is how the emitter folds a
    // repeating chain into a single BD with a repeat count -- so it is only
    // worth breaking where the sharing is unsound.
    auto isHazard = [&](const Chain &chain) {
      // 1. A switchbox port is either statically connected or
      // packet-arbitrated,
      //    never both, and a DMA channel is one port. Mixing the kinds asks the
      //    same port for a static connection AND an arbiter.
      if (!chain.packetDecls.empty() &&
          chain.packetDecls.size() != chain.order.size())
        return true;
      // 2. Flows from more than one producer. An in-order ring hands each
      //    arriving packet to its next BD whatever flow the packet belongs to,
      //    and packets from different producers arrive in either order, so
      //    one producer's transfer can land in the buffer of a BD bound to
      //    another's. That holds whatever the ring's shape, one BD per flow
      //    included. A single producer is safe on a ring whose BDs follow its
      //    own send order.
      //
      //    This is the case diagnoseBDChain explicitly declines to judge
      //    ("convergent flows are trusted to be time-disjoint").
      llvm::SmallPtrSet<Operation *, 4> srcs;
      for (auto *d : chain.order)
        for (auto *t : sourceTilesOf(d))
          srcs.insert(t);
      if (srcs.size() >= 2)
        return true;
      // 2b. The ring cannot serve its flows at the rates they DEMAND. Unlike 2,
      //     this bites with a SINGLE producer, so the argument above -- "one
      //     producer's own BD order fixes the arrival order" -- does not cover
      //     it: that is right about ORDER and silent about RATE.
      //
      //     Two rates per flow, and the hazard is the mismatch BETWEEN them:
      //
      //       demand(d) = firings the flow needs to complete one design step
      //       service(d) = firings one pass of the ring gives it
      //                  = BDs of the repeating unit it owns
      //
      //     The ring stays in step exactly when demand/service is equal across
      //     its flows: a flow needs demand/service passes to finish a step, so
      //     if those counts differ the flow needing fewer runs out of credit
      //     first and blocks. Because the ring is in-order, nothing behind it
      //     proceeds either, and the design deadlocks having written nothing.
      //
      //     Now evaluate that ratio. A flow owning k BDs of the unit is emitted
      //     k times per step and re-fed air.refeed_count times per emission, so
      //
      //       demand(d)  = refeed_count(d) * k(d)
      //       service(d) = k(d)
      //       ratio      = refeed_count(d)
      //
      //     The BD count CANCELS, and comparing bare re-feed counts is not a
      //     proxy for the rate condition -- it IS the rate condition, exactly.
      //     Carrying k explicitly is not more general, it is wrong: it double
      //     counts, and scoring a flow with two BDs as "served twice as fast"
      //     splits rings that are perfectly in step (mm2s_flows_program_order
      //     and tile_s2mm_chain_arrival_order are two such, and both fail if
      //     the ratio is formed that way).
      //
      //     k cancels whether it is 1 or not, so 2b needs no condition on the
      //     ring's shape; and it answers a different question from 2 (RATE
      //     under one producer, not ORDER under several).
      //
      //     The rate is air.refeed_count and NOT the op count or the trip
      //     count: air-annotate-refeed has already collapsed the re-feed loop
      //     by the time this runs, so both of those read 1 and miss it.
      //
      //     Measured on the LFM2 ShortConv mixer, whose o-proj X is a re-feed
      //     and whose carried state goes out once, both packet flows on one
      //     tile that simpleDmaChannelAlloc multiplexes onto one MM2S.
      {
        llvm::MapVector<Operation *, int> rateOf;
        for (auto *o : chain.ops) {
          auto *d = declOf(o);
          if (!d)
            continue;
          // Read through the ChannelInterface overload, which honours a
          // per-emission override AND falls back to the channel declaration.
          // The bare Operation* overload reads only an attribute sitting on
          // this op, so a count declared once on the air.channel -- the usual
          // way to spell it -- would read as 1 here and the mismatch would be
          // invisible.
          //
          // max, not first: the re-feed count is a property of the flow, so if
          // two emissions of it disagree the largest is the one whose credits
          // must be satisfied for the design to make progress.
          int rate = 1;
          if (auto ci = dyn_cast<air::ChannelInterface>(o))
            rate = (int)air::getRefeedCount(ci);
          else
            rate = (int)air::getRefeedCount(o);
          auto it = rateOf.find(d);
          if (it == rateOf.end())
            rateOf[d] = rate;
          else
            it->second = std::max(it->second, rate);
        }
        if (rateOf.size() >= 2) {
          int first = rateOf.front().second;
          for (auto &kv : rateOf)
            if (kv.second != first)
              return true;
        }
      }
      // 4. A core running its herd's body several times in one dispatch
      //    (air.reruns) chains each ring in one circular BD chain: a BD for
      //    each transfer of the period its sequence repeats in. Flows taking
      //    turns in no common period break that up (a core's passes, each
      //    sending from its own buffer): alone each folds to a few BDs,
      //    together the chain unrolls past the tile's BDs.
      if (chain.order.size() >= 2) {
        auto tileOp = dyn_cast_if_present<AIE::TileOp>(
            (*allocs)[chain.allocIdxs.front()].dma_tile.getOperation());
        AIE::CoreOp core = tileOp ? tileOp.getCoreOp() : AIE::CoreOp();
        if (core && core->hasAttr("air.reruns")) {
          auto bds = [](const std::vector<Operation *> &ops) -> size_t {
            auto counts = air::getRepeatCounts(ops);
            if (counts.size() > 1)
              return air::getRerunChain(counts).size();
            size_t n = 0;
            for (auto &[rep, taskOps] : counts)
              n += taskOps.size();
            return n;
          };
          size_t apart = 0;
          for (auto *d : chain.order) {
            std::vector<Operation *> mine;
            for (auto *o : chain.ops)
              if (declOf(o) == d)
                mine.push_back(o);
            apart += bds(mine);
          }
          if (bds(chain.ops) > apart)
            return true;
        }
      }
      // 3. The ring cannot stay in step with the transfers crossing it, by the
      //    emitter's own foldability oracle. repairS2MMChains already acts on
      //    this; verifyMM2SChains only refuses, and being refused is what made
      //    a front end name a channel by hand.
      Operation *stopAt = chain.ops.front()->getParentOfType<air::HerdOp>();
      return !diagnoseBDChain(chain.ops, stopAt, /*emptyPathsOk=*/isMM2S)
                  .empty();
    };

    // Every channel of a tile that is homogeneous in one switching kind, so an
    // evicted group has somewhere legal to land.
    auto homogeneousChans = [&](Operation *tileOp, bool wantPkt, int notChan) {
      SmallVector<int> out;
      for (auto &[k, c] : buildChains()) {
        if (k.first != tileOp || k.second == notChan || c.unkeyed ||
            c.order.empty())
          continue;
        if ((c.packetDecls.size() == c.order.size()) == wantPkt)
          out.push_back(k.second);
      }
      llvm::sort(out);
      return out;
    };

    // What has to leave a mixed chain, and where it goes. The channel must end
    // up homogeneous, and there are exactly two ways to get there: move the
    // packet flows off, or move the circuit flows off. Which one is not a
    // preference -- it is whichever the tile can actually accommodate, on a
    // free channel or one already homogeneous in that kind. Both feasible, the
    // smaller group moves, because disturbing fewer flows is the weaker change.
    //
    // Getting this backwards is not harmless: the qwen2.5-3b rms core ends up
    // with @rmsIn(circuit) sharing with @orms/@outY(packet) while
    // @rmsW(circuit) sits alone on the other channel. Evicting the two packets
    // has nowhere to go and leaves the mix; moving the ONE circuit flow next to
    // @rmsW makes both channels homogeneous, and is what the hand-written pins
    // encoded.
    struct Plan {
      SmallVector<Operation *> movers;
      int dest;
    };
    auto planFor = [&](const Chain &chain, Operation *tileOp, int chan,
                       const llvm::SmallDenseSet<int> &used, int numChans) {
      SmallVector<Operation *> pkt, circ;
      for (auto *d : chain.order)
        (chain.packetDecls.contains(d) ? pkt : circ).push_back(d);
      bool pktFirst = pkt.size() <= circ.size();
      SmallVector<Plan> out;
      for (bool wantPkt : {pktFirst, !pktFirst}) {
        auto &group = wantPkt ? pkt : circ;
        if (group.empty() || llvm::any_of(group, isImmovable))
          continue;
        int dest = -1;
        for (int c = 0; c < numChans && dest < 0; c++)
          if (!used.count(c))
            dest = c; // a channel nobody is using takes the group whole
        if (dest < 0) {
          auto same = homogeneousChans(tileOp, wantPkt, chan);
          if (!same.empty())
            dest = same.front();
        }
        if (dest >= 0)
          out.push_back({group, dest});
      }
      return out;
    };

    for (auto &[key, chain] : buildChains()) {
      if (chain.unkeyed || chain.order.size() < 2 || !isHazard(chain))
        continue;
      Operation *tileOp = key.first;
      auto tile = (*allocs)[chain.allocIdxs.front()].dma_tile;
      auto used = channelsInUse(tileOp);
      int numChans = getNumTileDMAChannels(tile, isMM2S);

      bool mixed = !chain.packetDecls.empty() &&
                   chain.packetDecls.size() != chain.order.size();
      if (mixed) {
        auto plans = planFor(chain, tileOp, key.second, used, numChans);
        if (plans.empty())
          continue; // no legal home; the router will have the last word
        for (auto *d : plans.front().movers)
          moveFlow(chain.allocIdxs, d, tileOp, key.second, plans.front().dest);
        continue;
      }

      // Flows from more than one producer. The repair is not a peel but a
      // PARTITION BY PRODUCER: give each producer
      // its own channel, and the arrival order on each ring is then fixed by
      // that producer's own BD order, which is the property the ring needs.
      // Peeling one flow instead leaves the rest of the group sharing with a
      // stranger -- on the qwen2.5-3b rms core that leaves three flows and two
      // producers on one channel, having spent the only spare.
      llvm::SmallPtrSet<Operation *, 4> srcs;
      for (auto *d : chain.order)
        for (auto *t : sourceTilesOf(d))
          srcs.insert(t);
      if (srcs.size() >= 2) {
        SmallVector<
            std::pair<SmallVector<Operation *>, SmallVector<Operation *>>>
            groups; // (producer signature, flows produced there)
        for (auto *d : chain.order) {
          auto st = sourceTilesOf(d);
          SmallVector<Operation *> sig(st.begin(), st.end());
          llvm::sort(sig);
          bool placed = false;
          for (auto &g : groups)
            if (g.first == sig) {
              g.second.push_back(d);
              placed = true;
              break;
            }
          if (!placed)
            groups.push_back({sig, {d}});
        }

        int spare = 0;
        for (int c = 0; c < numChans; c++)
          if (!used.count(c))
            spare++;
        // More producers than channels: some must still share a ring, and
        // their arrival order is then not established by the ring. Coalesce
        // the ON-ARRAY producers and keep the shim apart (producedOffArray).
        if ((int)groups.size() > spare + 1) {
          SmallVector<Operation *> onArray;
          SmallVector<
              std::pair<SmallVector<Operation *>, SmallVector<Operation *>>>
              merged;
          for (auto &g : groups) {
            if (g.second.empty())
              continue;
            if (producedOffArray(g.second.front()))
              merged.push_back(g);
            else
              llvm::append_range(onArray, g.second);
          }
          if (!onArray.empty())
            merged.push_back({{}, onArray});
          // Keep the group holding the first-allocated flow in front, so it is
          // the one that keeps the channel it already has.
          for (size_t i = 0; i < merged.size(); i++)
            if (llvm::is_contained(merged[i].second, chain.order.front())) {
              std::swap(merged[0], merged[i]);
              break;
            }
          groups = merged;
        }

        // Which group KEEPS the channel it is on? Not simply the one that got
        // here first. A group whose flows are each fed by ONE producer already
        // has its arrival order fixed by that producer's BD order -- it is the
        // well-behaved party. A CONVERGENT flow, one channel fed by several
        // producers, is the party nothing orders, so that is what gets moved to
        // the fresh channel and what the well-behaved group is protected from.
        //
        // This is also the choice the hand-written pins made. On the llama rms
        // core @xnorm is convergent (rms core L1 + down_buffer L2) and
        // @layerOut is not, and the pin moved @xnorm. Moving @layerOut instead
        // leaves the same partition on swapped indices, which routes on some
        // designs and not on others -- llama-3.2-1b, llama-3.1-8b and phi4-mini
        // all fail to route (2,2) DMA0 -> (1,1) DMA2 that way.
        llvm::stable_sort(groups, [](const auto &a, const auto &b) {
          return a.first.size() < b.first.size();
        });
        // A group holding a pinned flow cannot move, so it keeps the channel
        // and the others move instead.
        auto pinned = llvm::find_if(groups, [&](const auto &g) {
          return llvm::any_of(g.second, isImmovable);
        });
        if (pinned != groups.end())
          std::rotate(groups.begin(), pinned, pinned + 1);

        // The keeper is now groups[0]; the others take the channels the tile
        // was not using, one group each while they last.
        for (size_t gi = 1; gi < groups.size(); gi++) {
          if (llvm::any_of(groups[gi].second, isImmovable))
            continue;
          int dest = -1;
          for (int c = 0; c < numChans && dest < 0; c++)
            if (!used.count(c))
              dest = c;
          if (dest < 0)
            break;
          for (auto *d : groups[gi].second)
            moveFlow(chain.allocIdxs, d, tileOp, key.second, dest);
          used.insert(dest);
        }
        continue;
      }

      // Out of step by the emitter's oracle: peel the one flow whose removal
      // leaves BOTH halves in step, exactly as repairS2MMChains chooses, onto a
      // channel the tile was not using. A half carrying a single flow is out of
      // scope for the same reason the whole chain would be -- it has no other
      // flow's BD to land on.
      Operation *stopAt = chain.ops.front()->getParentOfType<air::HerdOp>();
      auto halfInStep = [&](ArrayRef<Operation *> half) {
        llvm::SetVector<Operation *> hd;
        for (auto *o : half)
          hd.insert(declOf(o));
        return hd.size() < 2 ||
               diagnoseBDChain(half, stopAt, /*emptyPathsOk=*/isMM2S).empty();
      };
      int freeChan = -1;
      for (int c = 0; c < numChans && freeChan < 0; c++)
        if (!used.count(c))
          freeChan = c;
      if (freeChan < 0)
        continue;
      for (auto *d : chain.order) {
        if (isImmovable(d))
          continue;
        std::vector<Operation *> m, r;
        for (auto *o : chain.ops)
          (declOf(o) == d ? m : r).push_back(o);
        if (m.empty() || r.empty() || !halfInStep(m) || !halfInStep(r))
          continue;
        moveFlow(chain.allocIdxs, d, tileOp, key.second, freeChan);
        break;
      }
    }

    // A ring is walked strictly in order, and the emitter builds it by
    // concatenating the allocations on a channel in the order they appear here.
    // Splitting a flow off a shared allocation appends the remainder, so a flow
    // that the core issues FIRST can end up emitted last -- the transfer then
    // waits on a BD bound to the other flow's buffer and lock, which serializes
    // the two and hangs outright when the consumer is blocking. Restore the
    // order the core issues in, keyed on the same memcpy id `selection` sorts
    // by within an allocation.
    //
    // Each touched group is permuted among ITS OWN slots, so allocations this
    // pass never looked at keep their positions exactly, and a design where
    // nothing moved is emitted byte for byte as before.
    auto minId = [](const allocation_info_t &a) {
      int64_t m = std::numeric_limits<int64_t>::max();
      for (auto *o : a.memcpyOps)
        if (auto mc = dyn_cast_if_present<air::MemcpyInterface>(o))
          m = std::min(m, (int64_t)mc.getId());
      return m;
    };
    for (auto &key : touched) {
      SmallVector<size_t> slots;
      for (auto [i, alloc] : llvm::enumerate(*allocs))
        if (alloc.dma_tile && alloc.dma_tile.getOperation() == key.first &&
            alloc.dma_channel.channel == key.second)
          slots.push_back(i);
      if (slots.size() < 2)
        continue;
      SmallVector<allocation_info_t> group;
      for (size_t i : slots)
        group.push_back((*allocs)[i]);
      llvm::stable_sort(
          group, [&](const allocation_info_t &a, const allocation_info_t &b) {
            return minId(a) < minId(b);
          });
      for (auto [j, i] : llvm::enumerate(slots))
        (*allocs)[i] = group[j];
    }
  }
}
LogicalResult air::TileDMAAllocator::verifyMM2SChains() {
  // Group exactly as the emitter does: one BD chain per (tile, channel), from
  // the concatenation of every allocation mapped to it in mm2s_allocs order.
  llvm::MapVector<std::pair<Operation *, int>, SmallVector<size_t>> chains;
  for (auto [i, alloc] : llvm::enumerate(mm2s_allocs))
    if (alloc.dma_tile)
      chains[{alloc.dma_tile.getOperation(), alloc.dma_channel.channel}]
          .push_back(i);

  auto declOf = [](Operation *o) -> Operation * {
    auto chan = dyn_cast_if_present<air::ChannelInterface>(o);
    if (!chan)
      return nullptr;
    auto decl = air::getChannelDeclarationThroughSymbol(chan);
    return decl ? decl.getOperation() : nullptr;
  };

  LogicalResult result = success();
  for (auto &[key, allocIdxs] : chains) {
    std::vector<Operation *> ops;
    for (size_t i : allocIdxs)
      llvm::append_range(ops, mm2s_allocs[i].memcpyOps);
    if (ops.size() <= 1)
      continue;

    // Only a chain carrying more than one flow can mis-route. A single-flow
    // chain that slips sends its own slices out of order -- a different
    // matter, and not one this check owns.
    llvm::SetVector<Operation *> decls;
    for (auto *o : ops) {
      auto *d = declOf(o);
      if (!d) {
        decls.clear(); // Unkeyed transfer: not attributable to a flow.
        break;
      }
      decls.insert(d);
    }
    if (decls.size() < 2)
      continue;

    Operation *stopAt = ops.front()->getParentOfType<air::HerdOp>();
    // On the producer side an arm that issues nothing is not a hole: the ring
    // only moves when a transfer goes out, so skipping an arm leaves it
    // aligned.
    std::string why = diagnoseBDChain(ops, stopAt, /*emptyPathsOk=*/true);
    if (why.empty())
      continue;

    // The ring advances one BD per transfer no matter which branch the core
    // took, so keeping it in step needs the branch sequence to cycle in
    // lockstep with the ring. Nothing in the IR states that, and guessing
    // wrong routes a packet to another flow's destination -- a silent hang.
    // Emitting such a design is worse than refusing it.
    std::string names;
    for (auto *d : decls) {
      if (!names.empty())
        names += ", ";
      names += ("@" + cast<air::ChannelOp>(d).getSymName()).str();
    }
    auto diag = ops.front()->emitOpError()
                << "compute-tile MM2S channel " << key.second << " multiplexes "
                << decls.size() << " flows (" << names << ") over "
                << ops.size() << " transfers, but " << why
                << ". Put each flow's transfers in its own unconditional loop, "
                   "so the BD ring follows program order";
    for (auto *d : decls)
      diag.attachNote(d->getLoc())
          << "flow @" << cast<air::ChannelOp>(d).getSymName()
          << " on this chain";
    result = failure();
  }
  return result;
}

FailureOr<AIE::BufferOp>
air::TileDMAAllocator::getBuffer(uint64_t, AIE::TileOp tile,
                                 air::MemcpyInterface &memcpyOp) {
  auto isInbound = isTileInbound(memcpyOp, dmaMemorySpace);
  if (failed(isInbound))
    return failure();
  Value buffer =
      isInbound.value() ? (memcpyOp.getDstMemref()) : (memcpyOp.getSrcMemref());
  auto bufferOp = getUnderlyingBufferOp(buffer);
  if (!bufferOp)
    return failure();
  return bufferOp;
}

// ShimDMAAllocator impl.

// Collect the integer "id" attribute from each dma op (or -1 if missing).
// Used to populate allocation_info_t::dma_id when recording a new shim
// alloc entry. Returned as std::vector<int> to match the downstream
// allocation_info_t::dma_id field type.
static std::vector<int> collectDmaIds(ArrayRef<Operation *> dma_ops) {
  auto idOrSentinel = llvm::map_range(dma_ops, [](Operation *op) -> int {
    auto idAttr = op->getAttrOfType<IntegerAttr>("id");
    return idAttr ? (int)idAttr.getInt() : -1;
  });
  return {idOrSentinel.begin(), idOrSentinel.end()};
}

// Derive the eventual physical column for an unhinted MemTile LTO by walking
// to its downstream cores via the L2 buffer use-chain. The memtile carries
// AIE::BufferOp(s); each buffer is used by air.channel puts/gets whose
// symbol-peers live in aie.core ops with an already-placed column. Returns
// -1 if no peer core can be resolved.
//
// Rationale: under Path B, AIRToAIE emits memtile LTOs with col=row=? and
// defers col selection to aie-place-tiles. ShimDMAAllocator runs earlier
// though and needs *some* col-equivalent key to bucket shim allocations that
// will eventually share a column. Pre-Path B that key was the memtile's
// physical col; today the memtile is column-less but the cores it serves
// are not, so derive the col from them. Single source of truth: the cores
// authoritatively dictate which column a memtile-anchored flow lives in.
static int effectiveColForMemTileLTO(AIE::LogicalTileOp mtLTO) {
  if (!mtLTO || mtLTO.getTileType() != AIE::AIETileType::MemTile)
    return -1;
  std::set<int> cols;
  for (Operation *user : mtLTO.getResult().getUsers()) {
    auto buf = dyn_cast<AIE::BufferOp>(user);
    if (!buf)
      continue;
    for (Operation *bufUser : buf.getResult().getUsers()) {
      auto chan = dyn_cast<air::ChannelInterface>(bufUser);
      if (!chan)
        continue;
      for (Operation *peer : air::getTheOtherChannelEnds(
               cast<air::ChannelEndInterface>(chan.getOperation()))) {
        auto core = peer->getParentOfType<AIE::CoreOp>();
        if (!core)
          continue;
        auto t = dyn_cast_or_null<AIE::TileOp>(core.getTile().getDefiningOp());
        if (t)
          cols.insert(t.getCol());
      }
    }
  }
  // Only return a col when the memtile unambiguously serves ONE column.
  // A fan-out memtile (e.g. after aggressive-mode L1/L2/L3 channel fusion
  // that broadcasts L3 data to multiple compute columns through a single
  // memtile) has no single "right" bucket col; collapsing two such
  // memtiles by an arbitrary tiebreaker would erase the Op*-bucket
  // anti-collapse guard the caller still needs for the fan-out case. Fall
  // through to -1 and let `sameBucket` re-fall-back to Op* identity.
  if (cols.size() != 1)
    return -1;
  return *cols.begin();
}

air::ShimDMAAllocator::ShimDMAAllocator(AIE::DeviceOp device)
    : air::DMAAllocator(device, air::MemorySpace::L3) {
  // Find a representative ShimNOC tile because shim capacities may differ
  // from those of other tile types.
  const auto &targetModel = device.getTargetModel();
  for (int col = 0; col < targetModel.columns(); ++col) {
    for (int row = 0; row < targetModel.rows(); ++row) {
      if (!targetModel.isShimNOCTile(col, row))
        continue;
      // getNumDMAChannels asks the shim mux where the device has one, and the
      // stream switch where the shim DMA attaches to it directly.
      shim_mm2s_channels =
          targetModel.getNumDMAChannels(col, row, AIE::DMAChannelDir::MM2S);
      shim_s2mm_channels =
          targetModel.getNumDMAChannels(col, row, AIE::DMAChannelDir::S2MM);
      return;
    }
  }
  llvm_unreachable("target device has no ShimNOC tile");
}

// The air.shim_dma_channel pin of a transfer: its channel's, or for a bundle
// pinned per index, the entry at the transfer's (constant) bundle index;
// nullopt if unpinned. The value is as written, not yet range-checked.
static std::optional<int64_t> shimPinOf(Operation *op) {
  auto chan = dyn_cast_if_present<air::ChannelInterface>(op);
  if (!chan)
    return std::nullopt;
  auto decl = air::getChannelDeclarationThroughSymbol(chan);
  if (!decl)
    return std::nullopt;
  Attribute a = decl->getAttr(air::attrs::ShimDmaChannel);
  if (auto i = dyn_cast_if_present<IntegerAttr>(a))
    return i.getInt();
  auto pins = dyn_cast_if_present<ArrayAttr>(a);
  if (!pins)
    return std::nullopt;
  auto sizes = extractFromIntegerArrayAttr<int64_t>(decl.getSize());
  int64_t flat = 0;
  for (auto [k, v] : llvm::enumerate(chan.getIndices())) {
    auto c = getConstantIntValue(v);
    if (!c || k >= sizes.size())
      return std::nullopt;
    flat = flat * sizes[k] + *c;
  }
  if (flat >= (int64_t)pins.size())
    return std::nullopt;
  auto i = dyn_cast<IntegerAttr>(pins[flat]);
  if (!i)
    return std::nullopt;
  return i.getInt();
}

FailureOr<air::allocation_info_t> air::ShimDMAAllocator::allocNewDmaChannel(
    air::MemcpyInterface &memcpyOp, AIE::TileLike otherSide, int col, int row,
    std::vector<Operation *> &dma_ops) {
  auto isMM2S = isTileOutbound(memcpyOp, dmaMemorySpace);
  if (failed(isMM2S))
    return failure();
  auto allocs = isMM2S.value() ? &mm2s_allocs : &s2mm_allocs;
  AIE::DMAChannelDir dir =
      isMM2S.value() ? AIE::DMAChannelDir::MM2S : AIE::DMAChannelDir::S2MM;
  int shimDmaChannels =
      isMM2S.value() ? shim_mm2s_channels : shim_s2mm_channels;

  // The shim receiving (S2MM) means this flow ends off-chip: a readback to host
  // DDR. `otherSide`/`col` then describe the PRODUCER core, not a destination.
  bool isHostReadback = !isMM2S.value();

  // Check if allocating for a packet flow (packet flow supports channel time
  // multiplexing at the shim DMA level)
  bool isPacketFlowOp = false;
  auto chanTypeRes = getChannelType(memcpyOp);
  if (succeeded(chanTypeRes)) {
    isPacketFlowOp = chanTypeRes.value() == "npu_dma_packet";
  }

  // Search for existing dma channel allocation by air.channel symbol.
  auto memcpyDecl = getChannelDeclarationThroughSymbol(
      dyn_cast_if_present<air::ChannelInterface>(memcpyOp.getOperation()));
  auto pinAttr = shimPinOf(memcpyOp.getOperation());
  if (pinAttr && (*pinAttr < 0 || *pinAttr >= shimDmaChannels))
    return memcpyOp.emitOpError("air.shim_dma_channel = ")
           << *pinAttr << " is out of range [0, " << shimDmaChannels << ")";
  int shimPin = pinAttr ? (int)*pinAttr : -1;
  for (auto &t : *allocs) {
    if (t.foundAlloc(memcpyDecl) &&
        (shimPin < 0 || (int)t.dma_channel.channel == shimPin)) {
      t.memcpyOps.push_back(memcpyOp.getOperation());
      return t;
    }
  }

  std::vector<int> dma_ops_get_id = collectDmaIds(dma_ops);

  // `broadcast_shape`: L3-direct broadcasts bucket by their first-dest's
  // incidental col/Op, giving each broadcast its own shim LTO and overflowing
  // the ShimNOC col count; spread them across existing shim LTOs instead (see
  // fallback below).
  bool isBroadcastL3Put = false;
  if (auto chanIf =
          dyn_cast_if_present<air::ChannelInterface>(memcpyOp.getOperation()))
    if (auto chanDecl = getChannelDeclarationThroughSymbol(chanIf))
      isBroadcastL3Put = chanDecl->hasAttr("broadcast_shape");

  // Bucket key: the far-side col when known, else derive it from a memtile
  // LTO's downstream cores (Path B: memtiles are emitted column-less but
  // their consumer cores are placed). Distinct memtile LTOs that resolve
  // to the same col land in the same bucket and may share one shim; that
  // is the exact merge the packet-multiplex branch below depends on. Falls
  // through to Operation* identity only when no col can be recovered, so
  // truly-unhinted LTOs still each get their own shim — preserving the
  // anti-collapse property the pre-derivation key gave for L3->memtile
  // flows (cross-column routing failure when many memtile flows piled
  // onto one col=-1 bucket and produced too few shim LTOs).
  Operation *otherSideOp = otherSide ? otherSide.getOperation() : nullptr;
  auto bucketColFor = [](int knownCol, Operation *otherOp) -> int {
    if (knownCol >= 0)
      return knownCol;
    if (auto lt = dyn_cast_or_null<AIE::LogicalTileOp>(otherOp))
      return effectiveColForMemTileLTO(lt);
    return -1;
  };
  int bucketCol = bucketColFor(col, otherSideOp);
  // Channel declaration behind a memcpy, or null. Sub-channels of one bundled
  // decl (e.g. @outD [2,2]) share it; independent channels do not.
  auto declOf = [](Operation *op) -> Operation * {
    auto chanIf = dyn_cast_if_present<air::ChannelInterface>(op);
    if (!chanIf)
      return nullptr;
    auto decl = getChannelDeclarationThroughSymbol(chanIf);
    return decl ? decl.getOperation() : nullptr;
  };
  Operation *thisDecl = declOf(memcpyOp.getOperation());

  auto sameBucket = [&](const allocation_info_t &t) {
    int tCol = bucketColFor(t.col, t.otherSideLTO);
    if (bucketCol >= 0 && tCol >= 0)
      return tCol == bucketCol;
    return t.otherSideLTO == otherSideOp;
  };
  auto walkBucketLTOs = [&](auto fn) {
    llvm::SmallPtrSet<Operation *, 8> seen;
    for (auto &t : llvm::concat<allocation_info_t>(mm2s_allocs, s2mm_allocs)) {
      if (!sameBucket(t))
        continue;
      auto lt = dyn_cast<AIE::LogicalTileOp>(t.dma_tile.getOperation());
      if (!lt || lt.getTileType() != AIE::AIETileType::ShimNOCTile)
        continue;
      if (!seen.insert(lt.getOperation()).second)
        continue;
      if (fn(lt))
        return;
    }
  };

  auto channelsUsedOn = [&](AIE::LogicalTileOp lt) {
    std::set<int> used;
    for (auto &t : llvm::concat<allocation_info_t>(mm2s_allocs, s2mm_allocs))
      if (t.dma_tile.getOperation() == lt.getOperation() &&
          t.dma_channel.direction == dir)
        used.insert((int)t.dma_channel.channel);
    return used;
  };

  auto pinnedAlloc = [&](const allocation_info_t &t) {
    return !t.memcpyOps.empty() && shimPinOf(t.memcpyOps.front()).has_value();
  };
  auto packetAlloc = [](const allocation_info_t &t) {
    return llvm::any_of(t.memcpyOps, [](Operation *o) {
      auto mc = dyn_cast_if_present<air::MemcpyInterface>(o);
      if (!mc)
        return false;
      auto ct = air::getChannelType(mc);
      return succeeded(ct) && ct.value() == "npu_dma_packet";
    });
  };

  // A pinned flow joins the bucket's allocation of its channel if one exists;
  // both sides have to be pinned packet flows to share it.
  if (shimPin >= 0) {
    for (auto &t : *allocs) {
      if (!sameBucket(t) || (int)t.dma_channel.channel != shimPin)
        continue;
      auto lt = dyn_cast<AIE::LogicalTileOp>(t.dma_tile.getOperation());
      if (!lt || lt.getTileType() != AIE::AIETileType::ShimNOCTile)
        continue;
      if (!isPacketFlowOp || !pinnedAlloc(t) || !packetAlloc(t))
        return memcpyOp.emitOpError("air.shim_dma_channel = ")
               << shimPin
               << " is already used by a flow it cannot share with (both "
                  "must be pinned packet flows)";
      // Independent readbacks would share one receive queue, and the order
      // they arrive in need not match the order of the host's BDs (see the
      // packet reuse below). Sub-channels of one bundled decl may share.
      if (isHostReadback && t.isHostReadback &&
          declOf(t.memcpyOps.empty() ? nullptr : t.memcpyOps.front()) !=
              thisDecl)
        return memcpyOp.emitOpError("air.shim_dma_channel = ")
               << shimPin
               << " is already used by a readback of another channel; "
                  "independent readbacks cannot share a shim channel";
      AIE::DMAChannel aie_chan = {dir, shimPin};
      allocs->push_back({lt,
                         col,
                         row,
                         aie_chan,
                         shimPin,
                         /*packet_flow_id=*/-1,
                         /*otherSideLTO=*/otherSideOp,
                         dma_ops_get_id,
                         {memcpyOp.getOperation()}});
      allocs->back().isHostReadback = isHostReadback;
      return allocs->back();
    }
  }

  // For packet flows: reuse the bucket's existing packet channel if any.
  if (isPacketFlowOp && shimPin < 0) {
    AIE::LogicalTileOp packetLT = nullptr;
    int packetCh = -1;
    walkBucketLTOs([&](AIE::LogicalTileOp lt) {
      for (auto &t :
           llvm::concat<allocation_info_t>(mm2s_allocs, s2mm_allocs)) {
        if (t.dma_tile.getOperation() != lt.getOperation())
          continue;
        if (t.dma_channel.direction != dir || pinnedAlloc(t))
          continue;
        bool tPacket = false;
        for (auto o : t.memcpyOps) {
          auto mc = dyn_cast_if_present<air::MemcpyInterface>(o);
          if (!mc)
            continue;
          auto ct = air::getChannelType(mc);
          if (succeeded(ct) && ct.value() == "npu_dma_packet") {
            tPacket = true;
            break;
          }
        }
        // Never collapse two INDEPENDENT readbacks onto one shim packet
        // channel. A readback ends off-chip, so its bucket key is the producer
        // core's column -- which says nothing about where the transfer should
        // leave the array, and lands every readback out of a herd in the same
        // bucket. Packet reuse then puts them on one channel: llama-1b's
        // appendK, appendV and layerOut all became (2,0) S2MM 0, which the
        // pathfinder cannot route. Sub-channels of ONE bundled decl still
        // multiplex -- that is a
        // single logical transfer and is what the packing exists for.
        if (isHostReadback && t.isHostReadback &&
            declOf(t.memcpyOps.empty() ? nullptr : t.memcpyOps.front()) !=
                thisDecl)
          continue;
        if (tPacket) {
          packetLT = lt;
          packetCh = (int)t.dma_channel.channel;
          return true;
        }
      }
      return false;
    });
    if (packetLT) {
      AIE::DMAChannel aie_chan = {dir, packetCh};
      allocs->push_back({packetLT,
                         col,
                         row,
                         aie_chan,
                         packetCh,
                         /*packet_flow_id=*/-1,
                         /*otherSideLTO=*/otherSideOp,
                         dma_ops_get_id,
                         {memcpyOp.getOperation()}});
      return allocs->back();
    }
  }

  // Find a bucket LTO with a free channel in this direction; else open
  // a new unhinted shim LTO. When shim-col-pinned, only reuse an LTO already
  // on the pinned column -- otherwise a col-less (or off-column) bucket LTO
  // would capture this flow on the non-packet/dedicated paths and silently
  // drop the pin.
  // Does `lt` already carry a PACKET readback from a DIFFERENT channel decl?
  // Packet matters: only packet flows time-multiplex a shim channel, so only
  // they can collapse onto one. A circuit readback holds a channel of its own
  // and sharing a tile with it is ordinary packing. Same decl is excluded too
  // -- its sub-channels are one logical transfer and are meant to multiplex.
  auto hostsOtherPacketReadback = [&](AIE::LogicalTileOp lt) {
    for (auto &t : llvm::concat<allocation_info_t>(mm2s_allocs, s2mm_allocs)) {
      if (t.dma_tile.getOperation() != lt.getOperation() || !t.isHostReadback)
        continue;
      if (declOf(t.memcpyOps.empty() ? nullptr : t.memcpyOps.front()) ==
          thisDecl)
        continue;
      for (auto o : t.memcpyOps) {
        auto mc = dyn_cast_if_present<air::MemcpyInterface>(o);
        if (!mc)
          continue;
        auto ct = air::getChannelType(mc);
        if (succeeded(ct) && ct.value() == "npu_dma_packet")
          return true;
      }
    }
    return false;
  };

  // A readback ends off-chip, so it has no column affinity at all: its bucket
  // key is the PRODUCER's column, which only says where the data came from.
  // Restricting it to that bucket puts every readback out of a herd on one
  // shim tile -- llama-1b's appendK/appendV/layerOut -- which does not route.
  // Give it the SPARSEST
  // existing shim LTO with a free channel instead, so readbacks spread over
  // tiles the design already owns.
  //
  // Spreading this way rather than by opening a fresh LTO per readback is
  // deliberate: the AIR pipeline runs aie-place-tiles with
  // merge-logical-tiles=false, so every LTO costs a whole shim tile and NPU2
  // only has 8. One-LTO-per-readback needs 9 for this design and fails to
  // place.
  // Bucket column of an LTO, from any allocation that owns it, or -1.
  auto ltoBucketCol = [&](AIE::LogicalTileOp lt) {
    for (auto &t : llvm::concat<allocation_info_t>(mm2s_allocs, s2mm_allocs))
      if (t.dma_tile.getOperation() == lt.getOperation()) {
        int c = bucketColFor(t.col, t.otherSideLTO);
        if (c >= 0)
          return c;
      }
    return -1;
  };
  // Nearest LTO to the producer that has a free channel and, for a packet
  // request, carries no packet readback from another decl (same-decl
  // sub-channels may still share it).
  // Distance still matters -- picking purely the emptiest tile scatters
  // readbacks away from their producers and cost ~1.8% decode throughput on
  // llama-1b. Rank by (distance from the producer column, channels used).
  // Whether `lt` already uses the channel this flow is pinned to: the
  // fallbacks below must not pick it, or the flow would get another channel.
  auto pinTaken = [&](AIE::LogicalTileOp lt) {
    return shimPin >= 0 && channelsUsedOn(lt).count(shimPin);
  };
  // fewestFirst ranks by (channels used, distance) instead. A tile whose next
  // free channel is in `keepFree` is skipped.
  auto spreadShimLTO =
      [&](int fromCol, bool forPacket, bool fewestFirst = false,
          const std::set<int> *keepFree = nullptr) -> AIE::LogicalTileOp {
    AIE::LogicalTileOp best = nullptr;
    std::pair<int, int> bestKey = {std::numeric_limits<int>::max(),
                                   std::numeric_limits<int>::max()};
    llvm::SmallPtrSet<Operation *, 8> seen;
    for (auto &t : llvm::concat<allocation_info_t>(mm2s_allocs, s2mm_allocs)) {
      auto lt = dyn_cast<AIE::LogicalTileOp>(t.dma_tile.getOperation());
      if (!lt || lt.getTileType() != AIE::AIETileType::ShimNOCTile)
        continue;
      if (!seen.insert(lt.getOperation()).second)
        continue;
      if (forPacket && hostsOtherPacketReadback(lt))
        continue;
      if (pinTaken(lt))
        continue;
      std::set<int> usedChans = channelsUsedOn(lt);
      int used = (int)usedChans.size();
      if (used >= shimDmaChannels)
        continue;
      if (keepFree) {
        int next = 0;
        while (usedChans.count(next))
          next++;
        if (keepFree->count(next))
          continue;
      }
      int ltCol = ltoBucketCol(lt);
      int dist = (ltCol < 0 || fromCol < 0) ? shimDmaChannels
                                            : std::abs(ltCol - fromCol);
      std::pair<int, int> key =
          fewestFirst ? std::make_pair(used, dist) : std::make_pair(dist, used);
      if (key < bestKey) {
        best = lt;
        bestKey = key;
      }
    }
    return best;
  };

  AIE::LogicalTileOp tileLT = nullptr;
  if (isPacketFlowOp && isHostReadback && shimPin < 0)
    tileLT = spreadShimLTO(col, /*forPacket=*/true);
  // A broadcast out of DDR to memtiles, one a column, has no column of its own
  // either: its bucket column is only its first destination's. Taking that
  // bucket stacks every such broadcast on one shim tile next to the column's
  // own flows, and they then share its bandwidth while the other shim tiles
  // idle. Take the existing shim LTO with the fewest channels in use instead,
  // the nearest on a tie. (A broadcast to cores may stay in one column, and
  // keeps that column's shim.)
  bool toMemTiles = false;
  if (auto lt = dyn_cast_or_null<AIE::LogicalTileOp>(otherSideOp))
    toMemTiles = lt.getTileType() == AIE::AIETileType::MemTile;
  else if (auto t = dyn_cast_or_null<AIE::TileOp>(otherSideOp))
    toMemTiles = t.isMemTile();
  if (!tileLT && isBroadcastL3Put && toMemTiles && isMM2S.value() &&
      !isPacketFlowOp && shimPin < 0) {
    // A pinned flow takes its channel on whichever shim tile it goes to:
    // leave the channels flows are pinned to free for them.
    std::set<int> pinned;
    if (auto module = memcpyOp->getParentOfType<ModuleOp>())
      module.walk([&](air::ChannelOp decl) {
        Attribute a = decl->getAttr(air::attrs::ShimDmaChannel);
        if (auto i = dyn_cast_if_present<IntegerAttr>(a))
          pinned.insert(i.getInt());
        else if (auto pins = dyn_cast_if_present<ArrayAttr>(a))
          for (Attribute e : pins)
            if (auto i = dyn_cast<IntegerAttr>(e))
              pinned.insert(i.getInt());
      });
    tileLT = spreadShimLTO(bucketCol, /*forPacket=*/false,
                           /*fewestFirst=*/true, &pinned);
  }
  if (!tileLT)
    walkBucketLTOs([&](AIE::LogicalTileOp lt) {
      auto used = channelsUsedOn(lt);
      if (shimPin >= 0 ? !used.count(shimPin)
                       : (int)used.size() < shimDmaChannels) {
        tileLT = lt;
        return true;
      }
      return false;
    });
  // Broadcast fallback: reuse the sparsest existing shim LTO across all
  // buckets before opening a new one.
  if (!tileLT && isBroadcastL3Put && !isPacketFlowOp) {
    AIE::LogicalTileOp best = nullptr;
    int bestUsed = std::numeric_limits<int>::max();
    llvm::SmallPtrSet<Operation *, 8> seen;
    for (auto &t : llvm::concat<allocation_info_t>(mm2s_allocs, s2mm_allocs)) {
      auto lt = dyn_cast<AIE::LogicalTileOp>(t.dma_tile.getOperation());
      if (!lt || lt.getTileType() != AIE::AIETileType::ShimNOCTile)
        continue;
      if (!seen.insert(lt.getOperation()).second)
        continue;
      if (pinTaken(lt))
        continue;
      int used = (int)channelsUsedOn(lt).size();
      if (used >= shimDmaChannels)
        continue;
      if (used < bestUsed) {
        best = lt;
        bestUsed = used;
      }
    }
    if (best)
      tileLT = best;
  }
  // Every shim column already has an LTO, so another one cannot be placed:
  // share the nearest one with a free channel.
  if (!tileLT && !isPacketFlowOp) {
    int shimCols = 0;
    for (int c = 0; c < device.getTargetModel().columns(); c++)
      if (device.getTargetModel().isShimNOCTile(c, 0))
        shimCols++;
    int shimLTOs = llvm::count_if(
        device.getBody()->getOps<AIE::LogicalTileOp>(),
        [](AIE::LogicalTileOp lt) {
          return lt.getTileType() == AIE::AIETileType::ShimNOCTile;
        });
    if (shimLTOs >= shimCols)
      tileLT = spreadShimLTO(bucketCol, /*forPacket=*/false);
  }
  if (!tileLT) {
    OpBuilder b(device);
    b.setInsertionPointToStart(device.getBody());
    for (auto &op : device.getBody()->getOperations()) {
      if (isa<AIE::TileOp, AIE::LogicalTileOp>(op))
        b.setInsertionPointAfter(&op);
      else
        break;
    }
    // Order shim LTOs to mirror the IR order of their target memtile LTO.
    // SequentialPlacer packs both pools in IR order from col 0, so without
    // this the k-th shim ends up at col k but its connected memtile may be
    // at a different col, producing cross-column flows that overload the
    // switchbox on narrow devices (NPU1, 4 cols). Insertion point is moved
    // to just before the first existing shim LTO whose target memtile has
    // a strictly larger IR index than this flow's target memtile.
    auto otherSideMem = dyn_cast_or_null<AIE::LogicalTileOp>(otherSideOp);
    if (otherSideMem &&
        otherSideMem.getTileType() == AIE::AIETileType::MemTile) {
      SmallVector<AIE::LogicalTileOp> memtileLTOs;
      for (auto lt : device.getBody()->getOps<AIE::LogicalTileOp>())
        if (lt.getTileType() == AIE::AIETileType::MemTile)
          memtileLTOs.push_back(lt);
      int targetJ = -1;
      for (int i = 0; i < (int)memtileLTOs.size(); i++) {
        if (memtileLTOs[i].getOperation() == otherSideOp) {
          targetJ = i;
          break;
        }
      }
      auto shimTargetJ = [&](AIE::LogicalTileOp shim) -> int {
        for (auto &t :
             llvm::concat<allocation_info_t>(mm2s_allocs, s2mm_allocs)) {
          if (t.dma_tile.getOperation() != shim.getOperation())
            continue;
          if (!t.otherSideLTO)
            continue;
          for (int i = 0; i < (int)memtileLTOs.size(); i++)
            if (memtileLTOs[i].getOperation() == t.otherSideLTO)
              return i;
        }
        return std::numeric_limits<int>::max();
      };
      if (targetJ >= 0) {
        for (auto lt : device.getBody()->getOps<AIE::LogicalTileOp>()) {
          if (lt.getTileType() != AIE::AIETileType::ShimNOCTile)
            continue;
          if (shimTargetJ(lt) > targetJ) {
            b.setInsertionPoint(lt);
            break;
          }
        }
      }
    }
    // A shim feeding a memtile placed on a column takes that column when its
    // shim is free: the shortest route, where the placer would otherwise
    // pack shims from column 0.
    IntegerAttr shimCol;
    auto otherMem = dyn_cast_or_null<AIE::LogicalTileOp>(otherSideOp);
    if (otherMem && otherMem.getTileType() == AIE::AIETileType::MemTile &&
        otherMem.getCol()) {
      int c = *otherMem.getCol();
      bool taken = llvm::any_of(device.getBody()->getOps<AIE::LogicalTileOp>(),
                                [&](AIE::LogicalTileOp lt) {
                                  return lt.getTileType() ==
                                             AIE::AIETileType::ShimNOCTile &&
                                         lt.getCol() == c;
                                });
      if (!taken && device.getTargetModel().isShimNOCTile(c, 0))
        shimCol = b.getI32IntegerAttr(c);
    }
    tileLT = AIE::LogicalTileOp::create(b, device.getLoc(),
                                        AIE::AIETileType::ShimNOCTile,
                                        /*col=*/shimCol,
                                        /*row=*/IntegerAttr());
  }

  auto usedChans = channelsUsedOn(tileLT);
  int dma_channel = -1;
  if (shimPin >= 0) {
    if (usedChans.count(shimPin))
      return memcpyOp.emitOpError("air.shim_dma_channel = ")
             << shimPin << " is already used on every shim tile it can go to";
    dma_channel = shimPin;
  }
  for (int ch = 0; ch < shimDmaChannels && dma_channel < 0; ch++) {
    if (!usedChans.count(ch)) {
      dma_channel = ch;
      break;
    }
  }
  if (dma_channel < 0)
    return memcpyOp.emitOpError("out of shim DMA channels");

  auto baseRes = air::DMAAllocator::allocNewDmaChannel(
      memcpyOp, tileLT, dma_channel, col, row, dma_ops_get_id);
  if (failed(baseRes))
    return baseRes;
  // Stamp the bucket key on the record the base allocator just pushed.
  // The base allocator returns either the matched reused entry or
  // `allocs->back()`; in both cases the matching record lives in
  // mm2s_allocs/s2mm_allocs and we update both copies (returned + stored)
  // to keep walkBucketLTOs's view consistent.
  // getOperation() isn't const-qualified on the op interface; cast away
  // const for the pointer-equality compare.
  Operation *baseOp =
      const_cast<allocation_info_t &>(*baseRes).dma_tile.getOperation();
  auto matchesReturned = [&](allocation_info_t &t) {
    return t.dma_tile.getOperation() == baseOp &&
           t.dma_channel == baseRes->dma_channel;
  };
  for (auto &t : llvm::concat<allocation_info_t>(mm2s_allocs, s2mm_allocs)) {
    if (matchesReturned(t)) {
      t.otherSideLTO = otherSideOp;
      t.isHostReadback = isHostReadback;
    }
  }
  baseRes->otherSideLTO = otherSideOp;
  baseRes->isHostReadback = isHostReadback;
  return baseRes;
}

FailureOr<air::allocation_info_t>
air::ShimDMAAllocator::allocNewDmaChannel(air::MemcpyInterface &memcpyOp,
                                          air::allocation_info_t existing_alloc,
                                          std::vector<Operation *> &dma_ops) {
  auto isMM2S = isTileOutbound(memcpyOp, dmaMemorySpace);
  if (failed(isMM2S))
    return failure();
  auto allocs = isMM2S.value() ? &mm2s_allocs : &s2mm_allocs;

  std::vector<int> dma_ops_get_id = collectDmaIds(dma_ops);

  for (auto &t : *allocs) {
    if (t.foundAlloc(existing_alloc.getDmaTile(), existing_alloc.dma_channel)) {
      t.memcpyOps.push_back(memcpyOp.getOperation());
      for (auto id : dma_ops_get_id)
        t.dma_id.push_back(id);
      return t;
    }
  }
  // Code shouldn't have proceeded to this stage.
  return air::DMAAllocator::allocNewDmaChannel(
      memcpyOp, existing_alloc.getDmaTile(),
      existing_alloc.dma_channel.channel);
}

FailureOr<AIE::ExternalBufferOp>
air::ShimDMAAllocator::getBuffer(uint64_t &BufferId, AIE::TileOp tile,
                                 air::MemcpyInterface &memcpyOp) {
  auto isMM2S = isTileOutbound(memcpyOp, dmaMemorySpace);
  if (failed(isMM2S))
    return failure();
  // Allocate external buffers
  auto memref =
      (isMM2S.value()) ? (memcpyOp.getSrcMemref()) : (memcpyOp.getDstMemref());
  MemRefType memrefTy = llvm::cast<MemRefType>(memref.getType());
  // External buffers have memory space L3
  mlir::Attribute memSpaceAttr =
      air::MemorySpaceAttr::get(memcpyOp->getContext(), dmaMemorySpace);
  memrefTy = MemRefType::get(memrefTy.getShape(), memrefTy.getElementType(),
                             AffineMap(), memSpaceAttr);
  // Names use shim coords when known: tile is the shim NOC tile that owns the
  // external buffer's DMA program (the L3 buffer itself has no tile, but its
  // name ties it to the shim that drives it). For unplaced shim tiles
  // (LogicalTileOp(?, ?)) the col/row are -1 in the printed name; the symbol
  // suffix in generateBufferNameInStringStream still keeps it unique.
  AIE::TileLike tileLike =
      dyn_cast_if_present<AIE::TileLike>(tile.getOperation());
  int shimCol = tileLike ? tileLike.tryGetCol().value_or(-1) : -1;
  int shimRow = tileLike ? tileLike.tryGetRow().value_or(-1) : -1;
  AIE::ExternalBufferOp bufferOp = allocateExternalBufferOp(
      BufferId, memrefTy, device,
      memcpyOp->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()),
      shimCol, shimRow);
  return bufferOp;
}

// Search for opportunities where air channels can reuse flow op via time
// multiplexing
FailureOr<air::allocation_info_t>
air::ShimDMAAllocator::foundFlowReuseOpportunity(
    std::vector<air::MemcpyBundleAsFlow> memcpy_flows,
    air::allocation_info_t alloc, bool isMM2S) {
  for (auto &f : memcpy_flows) {
    if (isMM2S) {
      for (unsigned i = 0; i < f.S2MM_alloc.size(); i++) {
        if (f.S2MM_alloc[i].getDmaTile() == alloc.getDmaTile() &&
            f.S2MM_alloc[i].dma_channel.direction ==
                alloc.dma_channel.direction &&
            f.S2MM_alloc[i].dma_channel.channel == alloc.dma_channel.channel) {
          for (auto &mm2s : f.MM2S_alloc) {
            if (mm2s.getDmaTile() && mm2s.getDmaTile().isShimTile()) {
              return mm2s;
            }
          }
        }
      }
    } else {
      for (auto &mm2s : f.MM2S_alloc) {
        if (mm2s.getDmaTile() == alloc.getDmaTile() &&
            mm2s.dma_channel.direction == alloc.dma_channel.direction &&
            mm2s.dma_channel.channel == alloc.dma_channel.channel) {
          for (unsigned i = 0; i < f.S2MM_alloc.size(); i++) {
            if (f.S2MM_alloc[i].getDmaTile() &&
                f.S2MM_alloc[i].getDmaTile().isShimTile()) {
              return f.S2MM_alloc[i];
            }
          }
        }
      }
    }
  }
  return failure();
}

bool air::TileDMAAllocator::hasFreeS2MMChannel(Operation *tileOp) {
  llvm::SmallDenseSet<int> used;
  AIE::TileLike tile = nullptr;
  for (auto &a : s2mm_allocs)
    if (a.dma_tile && a.dma_tile.getOperation() == tileOp) {
      used.insert(a.dma_channel.channel);
      tile = a.dma_tile;
    }
  if (!tile)
    return false;
  return (int)used.size() < getNumTileDMAChannels(tile, /*isMM2S=*/false);
}

bool air::TileDMAAllocator::moveS2MMFlowToFreeChannel(
    Operation *decl, Operation *tileOp, int chan,
    std::vector<MemcpyBundleAsFlow> &memcpy_flows) {
  auto declOf = [](Operation *o) -> Operation * {
    auto c = dyn_cast_if_present<air::ChannelInterface>(o);
    if (!c)
      return nullptr;
    auto d = air::getChannelDeclarationThroughSymbol(c);
    return d ? d.getOperation() : nullptr;
  };
  llvm::SmallDenseSet<int> used;
  AIE::TileLike tile = nullptr;
  for (auto &a : s2mm_allocs)
    if (a.dma_tile && a.dma_tile.getOperation() == tileOp) {
      used.insert(a.dma_channel.channel);
      tile = a.dma_tile;
    }
  if (!tile)
    return false;
  int freeChan = -1;
  for (int c = 0, e = getNumTileDMAChannels(tile, /*isMM2S=*/false);
       c < e && freeChan < 0; c++)
    if (!used.count(c))
      freeChan = c;
  if (freeChan < 0)
    return false;

  // A split is inserted right after its parent: the order of this vector is
  // the order flows are created in, and the pathfinder is greedy.
  for (size_t i = 0; i < s2mm_allocs.size(); i++) {
    auto &a = s2mm_allocs[i];
    if (!a.dma_tile || a.dma_tile.getOperation() != tileOp ||
        a.dma_channel.channel != chan)
      continue;
    std::vector<Operation *> keepOps, moveOps;
    for (auto *o : a.memcpyOps)
      (declOf(o) == decl ? moveOps : keepOps).push_back(o);
    if (moveOps.empty())
      continue;
    a.packet_flow_id = -1; // reassigned on flow connection
    if (keepOps.empty()) {
      a.dma_channel = {AIE::DMAChannelDir::S2MM, freeChan};
      a.tile_channel = freeChan;
      continue;
    }
    allocation_info_t split = a;
    split.dma_channel = {AIE::DMAChannelDir::S2MM, freeChan};
    split.tile_channel = freeChan;
    split.memcpyOps = moveOps;
    a.memcpyOps = keepOps;
    s2mm_allocs.insert(s2mm_allocs.begin() + i + 1, split);
    i++;
  }
  for (auto &f : memcpy_flows) {
    if (f.air_flow_op != decl)
      continue;
    for (auto &fa : f.S2MM_alloc) {
      if (!fa.dma_tile || fa.dma_tile.getOperation() != tileOp ||
          fa.dma_channel.channel != chan)
        continue;
      fa.dma_channel.channel = freeChan;
      fa.tile_channel = freeChan;
      fa.packet_flow_id = -1;
    }
  }
  LLVM_DEBUG(llvm::dbgs() << "TileDMAAllocator::moveS2MMFlowToFreeChannel: @"
                          << cast<air::ChannelOp>(decl).getSymName()
                          << " to S2MM " << freeChan << "\n");
  return true;
}

void air::ShimDMAAllocator::spreadCollapsedPacketChannels(
    std::vector<MemcpyBundleAsFlow> &memcpy_flows,
    TileDMAAllocator &tileAlloc) {
  auto declOf = [](Operation *o) -> Operation * {
    auto chan = dyn_cast_if_present<air::ChannelInterface>(o);
    if (!chan)
      return nullptr;
    auto decl = air::getChannelDeclarationThroughSymbol(chan);
    return decl ? decl.getOperation() : nullptr;
  };
  // A decl whose collapse is load-bearing, or whose channel the front end has
  // already chosen. Broadcasts fan out from ONE port by construction, and a
  // pinned or dedicated flow states where it belongs; neither is ours to move.
  // `air.tile_dma_channel` is deliberately NOT consulted: it pins a COMPUTE
  // TILE's DMA channel and says nothing about which shim port the flow leaves
  // from. Treating it as immovable here is what made this pass pick the wrong
  // flow on llama-1b and phi4-mini -- air-annotate-packet-ids derives that pin
  // on @rmsW for those two, so the peel fell through to the rope LUT, the one
  // flow on the chain whose destination differs from the rest, and the column
  // lost the port diversity an unrelated convergent group needed.
  auto isImmovable = [](Operation *decl) {
    return decl->hasAttr("broadcast_shape") ||
           decl->hasAttr(air::attrs::ShimDmaChannel);
  };

  for (auto *allocs : {&mm2s_allocs, &s2mm_allocs}) {
    if (allocs->empty())
      continue;
    AIE::DMAChannelDir dir = allocs->front().dma_channel.direction;
    // Shim MM2S and S2MM channel counts can differ. Bound the free-channel
    // search by the count for the direction these allocations belong to.
    int shimDmaChannels = dir == AIE::DMAChannelDir::MM2S ? shim_mm2s_channels
                                                          : shim_s2mm_channels;

    // Chains are keyed exactly as the emitter groups them: one per
    // (tile, channel), over every allocation mapped to it.
    llvm::MapVector<std::pair<Operation *, int>, SmallVector<size_t>> chains;
    llvm::DenseMap<Operation *, llvm::SmallDenseSet<int>> usedChansPerTile;
    for (auto [i, alloc] : llvm::enumerate(*allocs)) {
      if (!alloc.dma_tile)
        continue;
      // Shim only: a LogicalTileOp that is not a ShimNOC tile, or a physical
      // tile of another kind, belongs to a different allocator.
      auto lt = dyn_cast<AIE::LogicalTileOp>(alloc.dma_tile.getOperation());
      if (lt && lt.getTileType() != AIE::AIETileType::ShimNOCTile)
        continue;
      Operation *t = alloc.dma_tile.getOperation();
      chains[{t, alloc.dma_channel.channel}].push_back(i);
      usedChansPerTile[t].insert(alloc.dma_channel.channel);
    }

    for (auto &[key, allocIdxs] : chains) {
      Operation *tileOp = key.first;
      auto &used = usedChansPerTile[tileOp];

      // Decls on this chain, in a deterministic order.
      SmallVector<Operation *> order;
      llvm::SmallPtrSet<Operation *, 8> seen;
      bool unkeyed = false;
      for (size_t i : allocIdxs) {
        for (auto *o : (*allocs)[i].memcpyOps) {
          auto *d = declOf(o);
          if (!d) {
            unkeyed = true; // not attributable to a flow: leave the chain alone
            break;
          }
          if (seen.insert(d).second)
            order.push_back(d);
        }
        if (unkeyed)
          break;
      }
      if (unkeyed || order.size() < 2)
        continue;

      // Which decl KEEPS the channel? An immovable one has to, so if the chain
      // carries any, the first of them is the keeper and every other decl --
      // including those allocated BEFORE it -- becomes a candidate. Keeping
      // order[0] unconditionally instead would strand the chain whenever every
      // decl after the first is immovable: nothing would be eligible to move
      // and the collapse would survive with a free channel sitting idle.
      // Otherwise the decl that got here first keeps the channel, so a chain of
      // N flows spreads to min(N, free+1) channels without shuffling the flow
      // that was already placed.
      size_t keepIdx = 0;
      for (size_t i = 0; i < order.size(); i++)
        if (isImmovable(order[i])) {
          keepIdx = i;
          break;
        }

      // On AIE4, flows on this chain that land on the same tile S2MM channel
      // must arrive in the order this chain sends them: AIR builds that
      // channel's BD ring in order. Spread over separate shim channels they
      // run in parallel and their packets land in the wrong buffers, so keep
      // such flows on one channel.
      llvm::SmallPtrSet<Operation *, 8> orderBound;
      if (dir == AIE::DMAChannelDir::MM2S &&
          isa<AIE::AIE4TargetModel>(device.getTargetModel())) {
        llvm::DenseMap<std::pair<Operation *, int>, SmallVector<Operation *>>
            receivers;
        for (auto &f : memcpy_flows) {
          if (!llvm::is_contained(order, f.air_flow_op))
            continue;
          for (auto &fa : f.S2MM_alloc) {
            if (!fa.getDmaTile() || fa.getDmaTile().isShimTile())
              continue;
            auto &decls =
                receivers[{fa.dma_tile.getOperation(), fa.dma_channel.channel}];
            if (!llvm::is_contained(decls, f.air_flow_op))
              decls.push_back(f.air_flow_op);
          }
        }
        for (auto &[recv, decls] : receivers)
          if (decls.size() > 1)
            orderBound.insert(decls.begin(), decls.end());
      }

      for (size_t oi = 0; oi < order.size(); oi++) {
        if (oi == keepIdx)
          continue;
        Operation *moveDecl = order[oi];
        if (isImmovable(moveDecl) || orderBound.contains(moveDecl))
          continue;
        // Lowest free channel in this direction on this tile.
        int freeChan = -1;
        for (int c = 0; c < shimDmaChannels; c++)
          if (!used.count(c)) {
            freeChan = c;
            break;
          }
        if (freeChan < 0)
          break; // fully subscribed: the remaining flows keep multiplexing

        // The rings `moveDecl` arrives on that also take another flow of
        // this chain. Moved alone, it would be a second producer for them.
        SmallVector<std::pair<Operation *, int>> sharedRings;
        bool unsplittable = false;
        if (dir == AIE::DMAChannelDir::MM2S)
          for (auto &f : memcpy_flows) {
            if (f.air_flow_op != moveDecl)
              continue;
            for (auto &fa : f.S2MM_alloc) {
              if (!fa.dma_tile)
                continue;
              Operation *rt = fa.dma_tile.getOperation();
              int rc = fa.dma_channel.channel;
              bool shared = false;
              for (auto &g : memcpy_flows) {
                if (g.air_flow_op == moveDecl ||
                    !llvm::is_contained(order, g.air_flow_op))
                  continue;
                for (auto &ga : g.S2MM_alloc)
                  shared |= ga.dma_tile && ga.dma_tile.getOperation() == rt &&
                            ga.dma_channel.channel == rc;
              }
              if (!shared)
                continue;
              // Only a compute tile's ring is split here, and not for a flow
              // pinned to its tile DMA channel: the pin states the receiver's
              // port.
              auto tl = dyn_cast<AIE::TileLike>(rt);
              if (!tl || !tl.isCoreTile() ||
                  moveDecl->hasAttr(air::attrs::TileDmaChannel) ||
                  !tileAlloc.hasFreeS2MMChannel(rt))
                unsplittable = true;
              sharedRings.push_back({rt, rc});
            }
          }
        // Two rings on one tile need two free channels; leave such a flow
        // where it is rather than reason about it.
        llvm::SmallPtrSet<Operation *, 4> ringTiles;
        for (auto &[rt, rc] : sharedRings)
          unsplittable |= !ringTiles.insert(rt).second;
        if (unsplittable)
          continue;
        for (auto &[rt, rc] : sharedRings)
          tileAlloc.moveS2MMFlowToFreeChannel(moveDecl, rt, rc, memcpy_flows);

        // Retarget an allocation whose transfers all move; split the rest.
        SmallVector<allocation_info_t> splits;
        for (size_t i : allocIdxs) {
          std::vector<Operation *> keepOps, moveOps;
          for (auto *o : (*allocs)[i].memcpyOps)
            (declOf(o) == moveDecl ? moveOps : keepOps).push_back(o);
          if (moveOps.empty())
            continue;
          (*allocs)[i].packet_flow_id = -1; // reassigned on flow connection
          if (keepOps.empty()) {
            (*allocs)[i].dma_channel = {dir, freeChan};
            (*allocs)[i].tile_channel = freeChan;
            continue;
          }
          allocation_info_t split = (*allocs)[i];
          split.dma_channel = {dir, freeChan};
          split.tile_channel = freeChan;
          split.memcpyOps = moveOps;
          (*allocs)[i].memcpyOps = keepOps;
          splits.push_back(split);
        }
        llvm::append_range(*allocs, splits);
        used.insert(freeChan);

        // The bundles hold their own copy of the allocation and the flows are
        // connected from that copy.
        for (auto &f : memcpy_flows) {
          if (f.air_flow_op != moveDecl)
            continue;
          for (auto *side : {&f.MM2S_alloc, &f.S2MM_alloc})
            for (auto &fa : *side) {
              if (!fa.dma_tile || fa.dma_tile.getOperation() != tileOp)
                continue;
              if (fa.dma_channel.direction != dir ||
                  fa.dma_channel.channel != key.second)
                continue;
              fa.dma_channel.channel = freeChan;
              fa.tile_channel = freeChan;
              fa.packet_flow_id = -1;
            }
        }
        LLVM_DEBUG(llvm::dbgs()
                   << "spreadCollapsedPacketChannels: moved @"
                   << cast<air::ChannelOp>(moveDecl).getSymName() << " to "
                   << (dir == AIE::DMAChannelDir::MM2S ? "MM2S" : "S2MM") << " "
                   << freeChan << "\n");
      }
    }
  }
}

} // namespace xilinx

// MemTileDMAAllocator impl.

namespace xilinx {

air::MemTileDMAAllocator::MemTileDMAAllocator(AIE::DeviceOp device)
    : air::DMAAllocator(device, air::MemorySpace::L2) {
  const auto &aie_target = device.getTargetModel();
  for (int i = 0, e = aie_target.columns(); i < e; i++) {
    memtile_dma_columns.push_back(i);
  }
}

FailureOr<air::allocation_info_t>
air::MemTileDMAAllocator::simpleDmaChannelAlloc(air::MemcpyInterface &memcpyOp,
                                                int chan, bool fromShim) {
  auto isMM2S = isTileOutbound(memcpyOp, dmaMemorySpace);
  if (failed(isMM2S))
    return failure();
  auto allocs = isMM2S.value() ? &mm2s_allocs : &s2mm_allocs;

  const int dummy{0};
  auto buffer = getBuffer(dummy, /*tile=*/nullptr, memcpyOp);
  if (failed(buffer)) {
    return memcpyOp->emitOpError("failed to get buffer.");
  }
  // TileLike instead of TileOp: the underlying tile may be a logical tile
  // before aie-place-tiles runs.
  auto tile = dyn_cast_if_present<AIE::TileLike>(
      buffer.value().getTile().getDefiningOp());
  if (!tile) {
    return buffer.value()->emitOpError("failed to get an AIE tile.");
  }

  // Check if allocating for a packet flow (packet flow supports channel time
  // multiplexing)
  bool isPacketFlowOp = false;
  auto chanTypeRes = getChannelType(memcpyOp);
  if (succeeded(chanTypeRes)) {
    isPacketFlowOp = chanTypeRes.value() == "npu_dma_packet";
  }

  // Search for existing dma channel allocation
  unsigned num_allocs = 0;
  for (auto &t : *allocs) {
    if (t.foundAlloc(tile))
      num_allocs++;
    if (t.foundAlloc(tile, memcpyOp)) {
      t.memcpyOps.push_back(memcpyOp.getOperation());
      return t;
    }
    // Reuse an existing DMA channel on this tile instead of allocating a new
    // one.
    //   - MM2S (source) side collapses promiscuously onto a packet-flow
    //     channel (broadcast fan-out / pkt_id multiplexing rely on it), and
    //     otherwise onto a proven-identical endpoint, same as S2MM: repeated
    //     drains of one L2 buffer must time-multiplex ONE channel. Without
    //     this they round-robin, so a memtile holding two output endpoints
    //     interleaves their BDs on a shared channel and the switchbox
    //     multicasts each endpoint's data to both destinations.
    //   - S2MM (receiver) side collapses only flows proven identical (same
    //     channel decl + constant bundle indices), for BOTH packet and circuit
    //     flows: distinct sources fanning into one L2 buffer each need their
    //     own physical S2MM channel, but repeated invocations of one flow
    //     (e.g. an L2 buffer re-filled at one endpoint across loop iterations)
    //     time-multiplex a single channel as sequential BD tasks. Collapsing
    //     circuit flows too keeps a memtile that also carries a wide broadcast
    //     from exhausting its S2MM channels on same-flow refills.
    {
      // AIE4: a packet MM2S ring replays its BDs in a fixed cycle, which
      // matches program order only when every put on it runs in the same
      // loop. Puts from different loops (e.g. a per-round egress and a
      // one-off re-feed) would alternate on the ring instead of running each
      // loop to completion, so they get their own channel.
      auto sameLoopAsRing = [&]() {
        if (!isa<AIE::AIE4TargetModel>(device.getTargetModel()))
          return true;
        Operation *loop =
            memcpyOp->getParentOfType<LoopLikeOpInterface>().getOperation();
        return llvm::all_of(t.memcpyOps, [&](Operation *o) {
          return o->getParentOfType<LoopLikeOpInterface>().getOperation() ==
                 loop;
        });
      };
      bool canCollapse =
          isMM2S.value()
              ? ((isPacketFlowOp && t.foundPacketFlowAllocInTile(tile) &&
                  sameLoopAsRing()) ||
                 t.foundSameLogicalFlowInTile(tile, memcpyOp))
              : t.foundSameLogicalFlowInTile(tile, memcpyOp);
      if (canCollapse) {
        t.memcpyOps.push_back(memcpyOp.getOperation());
        return t;
      }
    }
  }
  // Need to allocate a new one. TileLike.getNumSourceConnections /
  // getNumDestConnections is interface-defined and works for both physical
  // TileOp and LogicalTileOp (LogicalTileOp consults the targetModel via
  // its tile_type).
  int memtile_dma_channels = getNumTileDMAChannels(tile, isMM2S.value());
  if (chan == -1) {
    // The lowest channel of the tile no allocation holds yet; past them all,
    // one holding flows of this one's switching kind (a switchbox port is
    // packet- or circuit-switched, not both), and only then any.
    // (on this tile, or on a logical tile already bound to its column: the
    // two meet on one switchbox once placed)
    std::map<int, bool> held; // channel -> carries a packet flow
    auto col = tile.tryGetCol();
    auto sameTile = [&](air::allocation_info_t &t) {
      if (t.foundAlloc(tile))
        return true;
      if (!col || !t.dma_tile)
        return false;
      auto other = t.dma_tile.tryGetCol();
      return other && *other == *col;
    };
    for (auto &t : *allocs)
      if (sameTile(t))
        held[t.dma_channel.channel] |= t.foundPacketFlowAllocInTile(t.dma_tile);
    for (int c = 0; c < memtile_dma_channels && chan == -1; c++)
      if (!held.count(c))
        chan = c;
    for (int c = 0; c < memtile_dma_channels && chan == -1; c++)
      if (held[c] == isPacketFlowOp)
        chan = c;
    if (chan == -1)
      chan = num_allocs % memtile_dma_channels;
    // The j-th shim-fed flow into a memtile comes in on its South port j.
    // Where the target model does not connect that port to every S2MM
    // channel, take the lowest free channel it does connect: on another one
    // the router would detour the flow over a narrower lane.
    if (!isMM2S.value() && fromShim) {
      const auto &tm = device.getTargetModel();
      int c0 = tile.tryGetCol().value_or(0), r0 = -1;
      for (int r = 0; r < tm.rows() && r0 < 0; r++)
        if (tm.isMemTile(c0, r))
          r0 = r;
      int j = shimFedS2MM[tile.getOperation()]++;
      auto reaches = [&](int c) {
        return tm.isLegalTileConnection(c0, r0, AIE::WireBundle::South, j,
                                        AIE::WireBundle::DMA, c);
      };
      if (r0 >= 0 &&
          j < int(tm.getNumSourceSwitchboxConnections(
                  c0, r0, AIE::WireBundle::South)) &&
          !reaches(chan))
        for (int c = 0; c < memtile_dma_channels; c++)
          if (!held.count(c) && reaches(c)) {
            chan = c;
            break;
          }
    }
  }
  return air::DMAAllocator::allocNewDmaChannel(memcpyOp, tile, chan);
}

FailureOr<air::allocation_info_t>
air::MemTileDMAAllocator::simpleDmaChannelAlloc(
    air::MemcpyInterface &memcpyOp, air::allocation_info_t &existing_alloc) {
  auto isMM2S = isTileOutbound(memcpyOp, dmaMemorySpace);
  if (failed(isMM2S))
    return failure();
  auto allocs = isMM2S.value() ? &mm2s_allocs : &s2mm_allocs;

  const int dummy{0};
  auto buffer = getBuffer(dummy, /*tile=*/nullptr, memcpyOp);
  if (failed(buffer)) {
    return memcpyOp->emitOpError("failed to get buffer.");
  }
  auto tile = dyn_cast_if_present<AIE::TileLike>(
      buffer.value().getTile().getDefiningOp());
  if (!tile) {
    return buffer.value()->emitOpError("failed to get AIE tile.");
  }

  for (auto &t : *allocs) {
    if (t.foundAlloc(existing_alloc.getDmaTile(), existing_alloc.dma_channel)) {
      t.memcpyOps.push_back(memcpyOp.getOperation());
      return t;
    }
  }
  // Code shouldn't have proceeded to this stage.
  int chan = -1;
  return air::DMAAllocator::allocNewDmaChannel(memcpyOp, tile, chan);
}

// Search for opportunities where air channels can reuse flow op via time
// multiplexing
FailureOr<air::allocation_info_t>
air::MemTileDMAAllocator::foundFlowReuseOpportunity(
    std::vector<air::MemcpyBundleAsFlow> memcpy_flows,
    air::allocation_info_t alloc, bool isMM2S) {
  for (auto &f : memcpy_flows) {
    if (!isMM2S) {
      for (unsigned i = 0; i < f.S2MM_alloc.size(); i++) {
        if (f.S2MM_alloc[i].getDmaTile() == alloc.getDmaTile() &&
            f.S2MM_alloc[i].dma_channel.direction ==
                alloc.dma_channel.direction &&
            f.S2MM_alloc[i].dma_channel.channel == alloc.dma_channel.channel) {
          for (auto &mm2s : f.MM2S_alloc) {
            if (mm2s.getDmaTile() && mm2s.getDmaTile().isMemTile()) {
              return mm2s;
            }
          }
        }
      }
    } else {
      for (auto &mm2s : f.MM2S_alloc) {
        if (mm2s.getDmaTile() == alloc.getDmaTile() &&
            mm2s.dma_channel.direction == alloc.dma_channel.direction &&
            mm2s.dma_channel.channel == alloc.dma_channel.channel) {
          for (unsigned i = 0; i < f.S2MM_alloc.size(); i++) {
            if (f.S2MM_alloc[i].getDmaTile() &&
                f.S2MM_alloc[i].getDmaTile().isMemTile()) {
              return f.S2MM_alloc[i];
            }
          }
        }
      }
    }
  }
  return failure();
}

FailureOr<AIE::BufferOp>
air::MemTileDMAAllocator::getBuffer(uint64_t, AIE::TileOp,
                                    air::MemcpyInterface &memcpyOp) {
  auto isInbound = isTileInbound(memcpyOp, dmaMemorySpace);
  if (failed(isInbound))
    return failure();
  Value buffer =
      isInbound.value() ? (memcpyOp.getDstMemref()) : (memcpyOp.getSrcMemref());
  auto bufferOp = getUnderlyingBufferOp(buffer);
  if (!bufferOp)
    return failure();
  return bufferOp;
}

// CascadeAllocator impl.

// Attempts to allocate (or reuse) a cascade flow for the given memcpyOp.
FailureOr<air::allocation_info_t>
air::CascadeAllocator::coreCascadeAlloc(air::MemcpyInterface &memcpyOp) {
  // Determine if the operation is a cascade put (outbound)
  auto isCascadePut = isTileOutbound(memcpyOp, dmaMemorySpace);
  if (failed(isCascadePut))
    return failure();

  // Select allocation list based on direction
  auto allocs =
      isCascadePut.value() ? &cascade_put_allocs : &cascade_get_allocs;

  // Retrieve the buffer and the tile where this memcpyOp operates
  const int dummy{0};
  auto buffer = getBuffer(dummy, /*tile=*/nullptr, memcpyOp);
  if (failed(buffer)) {
    return memcpyOp->emitOpError("failed to get buffer.");
  }
  auto tile = buffer.value().getTileOp();
  if (!tile) {
    return buffer.value()->emitOpError("failed to get AIE tile.");
  }

  // Search for an existing allocation for this tile and memcpyOp
  for (auto &t : *allocs) {
    if (t.foundAlloc(tile, memcpyOp))
      return t;
  }

  // No existing allocation found, create a new one
  return air::CascadeAllocator::allocNewCascade(memcpyOp, tile);
}

// Creates a new cascade allocation entry when no matching allocation exists.
FailureOr<air::allocation_info_t>
air::CascadeAllocator::allocNewCascade(air::MemcpyInterface &memcpyOp,
                                       AIE::TileOp tile) {
  if (!tile) {
    return memcpyOp.emitOpError("failed to get the AIE tile. This indicates a "
                                "potential error in the compilation flow.");
  }

  // Determine if this is a cascade put or get
  auto isCascadePut = isTileOutbound(memcpyOp, dmaMemorySpace);
  if (failed(isCascadePut))
    return failure();
  auto allocs =
      isCascadePut.value() ? &cascade_put_allocs : &cascade_get_allocs;

  // Check if allocation already exists for this tile
  for (auto &t : *allocs) {
    if (t.foundAlloc(tile)) {
      t.memcpyOps.push_back(memcpyOp.getOperation());
      return t;
    }
    // Also check for an allocation tied to the channel declaration
    if (t.foundAlloc(tile, getChannelDeclarationThroughSymbol(
                               dyn_cast_if_present<air::ChannelInterface>(
                                   memcpyOp.getOperation())))) {
      t.memcpyOps.push_back(memcpyOp.getOperation());
      return t;
    }
  }

  // Create a new allocation_info_t entry for this tile
  air::allocation_info_t output = {tile,
                                   /*col*/ -1,
                                   /*row*/ -1,
                                   /*aie_chan*/ AIE::DMAChannel(),
                                   /*chan*/ -1,
                                   /*packet_flow_id=*/-1,
                                   /*otherSideLTO=*/nullptr,
                                   /*dma_id*/ std::vector<int>{},
                                   {memcpyOp.getOperation()}};
  allocs->push_back(output);
  return output;
}

// Retrieves the underlying AIE::BufferOp associated with the given memcpyOp.
FailureOr<AIE::BufferOp>
air::CascadeAllocator::getBuffer(uint64_t, AIE::TileOp,
                                 air::MemcpyInterface &memcpyOp) {
  auto isInbound = isTileInbound(memcpyOp, dmaMemorySpace);
  if (failed(isInbound))
    return failure();

  // Select source or destination buffer depending on inbound/outbound
  Value buffer =
      isInbound.value() ? (memcpyOp.getDstMemref()) : (memcpyOp.getSrcMemref());

  // Resolve the actual underlying buffer op
  auto bufferOp = getUnderlyingBufferOp(buffer);
  if (!bufferOp)
    return failure();
  return bufferOp;
}

// CoreStreamAllocator impl.

FailureOr<air::allocation_info_t>
air::CoreStreamAllocator::alloc(Operation *op) {
  bool isInput = isa<air::ChannelStreamGetOp>(op);
  auto core = op->getParentOfType<AIE::CoreOp>();
  if (!core)
    return op->emitOpError("core stream end not outlined in an aie.core op.");
  AIE::TileOp tile = core.getTileOp();
  auto chan = getChannelDeclarationOfEnd(cast<air::ChannelEndInterface>(op));
  if (!chan)
    return op->emitOpError("channel declaration not found.");
  auto &allocs = isInput ? get_allocs : put_allocs;

  // A channel keeps its port on a tile however many ends it has there.
  auto ofChannel = [&](Operation *other) {
    auto end = dyn_cast<air::ChannelEndInterface>(other);
    return end && getChannelDeclarationOfEnd(end) == chan;
  };
  for (auto &t : allocs)
    if (t.foundAlloc(tile) && llvm::any_of(t.memcpyOps, ofChannel)) {
      t.memcpyOps.push_back(op);
      return t;
    }

  const auto &tm = device.getTargetModel();
  int col = tile.getCol(), row = tile.getRow();
  int numPorts =
      isInput
          ? tm.getNumDestSwitchboxConnections(col, row, AIE::WireBundle::Core)
          : tm.getNumSourceSwitchboxConnections(col, row,
                                                AIE::WireBundle::Core);
  llvm::SmallSet<int, 4> used;
  for (auto &t : allocs)
    if (t.foundAlloc(tile))
      used.insert(t.dma_channel.channel);
  int port = -1;
  if (auto pin = chan->getAttrOfType<IntegerAttr>("core_port")) {
    port = pin.getInt();
    if (port >= numPorts)
      return op->emitOpError("core_port ")
             << port << " is not a core " << (isInput ? "input" : "output")
             << " stream port of tile (" << col << ", " << row
             << "), whose ports are 0 to " << numPorts - 1;
    if (used.contains(port))
      return op->emitOpError("core_port ")
             << port << " of tile (" << col << ", " << row
             << ") is taken by another channel";
  } else {
    // Leave the ports other channels on this core are pinned to for them,
    // whichever end is allocated first.
    core.walk([&](Operation *other) {
      if (!(isInput ? isa<air::ChannelStreamGetOp>(other)
                    : isa<air::ChannelStreamPutOp>(other)))
        return;
      auto otherChan =
          getChannelDeclarationOfEnd(cast<air::ChannelEndInterface>(other));
      if (auto pin = otherChan
                         ? otherChan->getAttrOfType<IntegerAttr>("core_port")
                         : IntegerAttr())
        used.insert(pin.getInt());
    });
    for (int p = 0; p < numPorts && port < 0; p++)
      if (!used.contains(p))
        port = p;
  }
  if (port < 0 || port >= numPorts)
    return op->emitOpError("no free core ")
           << (isInput ? "input" : "output") << " stream port on tile (" << col
           << ", " << row << "), which has " << numPorts;

  air::allocation_info_t output = {
      tile,
      col,
      row,
      AIE::DMAChannel{
          isInput ? AIE::DMAChannelDir::S2MM : AIE::DMAChannelDir::MM2S, port},
      /*tile_channel*/ port,
      /*packet_flow_id=*/-1,
      /*otherSideLTO=*/nullptr,
      /*dma_id*/ std::vector<int>{},
      {op}};
  allocs.push_back(output);
  return output;
}

// MemcpyBundleAsFlow impl.

LogicalResult
air::MemcpyBundleAsFlow::pushBackMemcpyOpToBundle(air::DmaMemcpyNdOp memcpyOp) {
  // air::DmaMemcpyNdOp is a complete memcpy with both src and dst
  S2MM[0].push_back(memcpyOp.getOperation());
  auto dstMS = air::getMemorySpace(
      llvm::cast<BaseMemRefType>(memcpyOp.getDstMemref().getType()));
  auto srcMS = air::getMemorySpace(
      llvm::cast<BaseMemRefType>(memcpyOp.getSrcMemref().getType()));
  if (!dstMS || !srcMS)
    return memcpyOp->emitOpError("unrecognized memory space on memref");
  S2MM_memspace = *dstMS;
  MM2S.push_back(memcpyOp.getOperation());
  memcpyResourceType = "npu_dma_stream";
  return success();
}

LogicalResult
air::MemcpyBundleAsFlow::pushBackMemcpyOpToBundle(air::ChannelGetOp memcpyOp) {
  auto chan = air::getChannelDeclarationThroughSymbol(memcpyOp);
  int alloc_id = 0;
  // mmio channels reserve no DMA allocations and don't need the
  // broadcast/index-matching logic below, which assumes hardware fanout.
  // Record the resource type (so downstream code can skip mmio bundles)
  // and return — the dedicated mmio lowering pass handles the rest.
  if (chan.getChannelType() == "npu_mmio") {
    air_flow_op = chan.getOperation();
    S2MM[alloc_id].push_back(memcpyOp.getOperation());
    auto getMS = air::getMemorySpace(
        llvm::cast<BaseMemRefType>(memcpyOp.getMemref().getType()));
    if (!getMS)
      return memcpyOp->emitOpError("unrecognized memory space on memref");
    S2MM_memspace = *getMS;
    memcpyResourceType = "npu_mmio";
    return success();
  }
  if (chan->hasAttr("broadcast_shape")) {
    // Walk through each element in broadcast_shape
    auto bcast_sizes = extractFromIntegerArrayAttr<int64_t>(
        chan->getAttrOfType<mlir::ArrayAttr>("broadcast_shape"));
    auto bcast_sizes_stdvec =
        std::vector<unsigned>(bcast_sizes.begin(), bcast_sizes.end());
    for (int iter = 0; iter < numS2MMAllocs; iter++) {
      std::vector<unsigned> position =
          getMDVectorFromIterator(bcast_sizes_stdvec, iter);
      auto indices_uint =
          convertVecOfConstIndexToVecOfUInt(memcpyOp.getIndices());
      // Remove position coord offset
      for (unsigned dim = 0; dim < indices_uint.size(); dim++) {
        if (bcast_sizes_stdvec[dim] == 1) {
          // Offset dimension
          indices_uint[dim] = 0;
        }
      }
      if (indices_uint == position) {
        alloc_id = iter;
      }
    }
  }
  air_flow_op = chan.getOperation();
  S2MM[alloc_id].push_back(memcpyOp.getOperation());
  auto getMS = air::getMemorySpace(
      llvm::cast<BaseMemRefType>(memcpyOp.getMemref().getType()));
  if (!getMS)
    return memcpyOp->emitOpError("unrecognized memory space on memref");
  S2MM_memspace = *getMS;
  memcpyResourceType = chan.getChannelType().str();
  return success();
}

LogicalResult
air::MemcpyBundleAsFlow::pushBackMemcpyOpToBundle(air::ChannelPutOp memcpyOp) {
  auto chan = air::getChannelDeclarationThroughSymbol(memcpyOp);
  air_flow_op = chan.getOperation();
  MM2S.push_back(memcpyOp.getOperation());
  if (!air::getMemorySpace(
          llvm::cast<BaseMemRefType>(memcpyOp.getMemref().getType())))
    return memcpyOp->emitOpError("unrecognized memory space on memref");
  memcpyResourceType = chan.getChannelType().str();
  // numMM2SAllocs (number of DISTINCT producer tiles) is computed during DMA
  // channel allocation, where each put's tile is resolved -- a single producer
  // doing multiple puts (loop / ping-pong) stays ONE producer, while distinct
  // producer tiles (packet fan-in convergence) become N. See
  // simpleDMAChannelAllocation.
  return success();
}

LogicalResult air::MemcpyBundleAsFlow::pushBackCoreStreamEnd(Operation *end) {
  auto endIf = cast<air::ChannelEndInterface>(end);
  auto chan = air::getChannelDeclarationOfEnd(endIf);
  if (!chan)
    return end->emitOpError("channel declaration not found");
  air_flow_op = chan.getOperation();
  memcpyResourceType = chan.getChannelType().str();
  if (isa<air::ChannelStreamPutOp>(end)) {
    MM2S.push_back(end);
    return success();
  }
  // A receiving end takes its broadcast destination slot as a get does.
  int alloc_id = 0;
  if (chan->hasAttr("broadcast_shape")) {
    auto bcast_sizes = extractFromIntegerArrayAttr<int64_t>(
        chan->getAttrOfType<mlir::ArrayAttr>("broadcast_shape"));
    auto bcast_sizes_stdvec =
        std::vector<unsigned>(bcast_sizes.begin(), bcast_sizes.end());
    for (int iter = 0; iter < numS2MMAllocs; iter++) {
      std::vector<unsigned> position =
          getMDVectorFromIterator(bcast_sizes_stdvec, iter);
      auto indices_uint = convertVecOfConstIndexToVecOfUInt(endIf.getIndices());
      for (unsigned dim = 0; dim < indices_uint.size(); dim++)
        if (bcast_sizes_stdvec[dim] == 1)
          indices_uint[dim] = 0;
      if (indices_uint == position)
        alloc_id = iter;
    }
  }
  S2MM[alloc_id].push_back(end);
  S2MM_memspace = air::MemorySpace::L1;
  return success();
}

LogicalResult air::MemcpyBundleAsFlow::pushBackMemcpyOpToBundle(
    air::ChannelInterface memcpyOp) {
  if (auto get =
          dyn_cast_if_present<air::ChannelGetOp>(memcpyOp.getOperation()))
    return pushBackMemcpyOpToBundle(get);
  else if (auto put =
               dyn_cast_if_present<air::ChannelPutOp>(memcpyOp.getOperation()))
    return pushBackMemcpyOpToBundle(put);
  else
    return memcpyOp->emitOpError("unknown op type in air::ChannelInterface");
  return success();
}

air::MemcpyBundleAsFlow::MemcpyBundleAsFlow(air::DmaMemcpyNdOp dmaMemcpyOp) {
  air_flow_op = dmaMemcpyOp.getOperation();
  numS2MMAllocs = 1;
  numMM2SAllocs = 1;
  std::vector<std::vector<Operation *>> v1(numS2MMAllocs,
                                           std::vector<Operation *>());
  S2MM = v1;
  S2MM_alloc = std::vector<air::allocation_info_t>(numS2MMAllocs);
  MM2S_alloc = std::vector<air::allocation_info_t>(numMM2SAllocs);
  memcpyResourceType = "npu_dma_stream";
}

air::MemcpyBundleAsFlow::MemcpyBundleAsFlow(air::ChannelOp chan) {
  air_flow_op = chan.getOperation();
  int num_bcast_dests = 1;
  if (chan->hasAttr("broadcast_shape")) {
    auto bsize = extractFromIntegerArrayAttr<int64_t>(
        chan->getAttrOfType<mlir::ArrayAttr>("broadcast_shape"));
    for (auto &s : bsize) {
      num_bcast_dests *= s;
    }
  }
  numS2MMAllocs = num_bcast_dests;
  numMM2SAllocs = 1;
  std::vector<std::vector<Operation *>> v1(numS2MMAllocs,
                                           std::vector<Operation *>());
  S2MM = v1;
  S2MM_alloc = std::vector<air::allocation_info_t>(numS2MMAllocs);
  MM2S_alloc = std::vector<air::allocation_info_t>(numMM2SAllocs);
  memcpyResourceType = chan.getChannelType().str();
  keep_pkt_header = chan->hasAttr(air::attrs::KeepPktHeader);
}

} // namespace xilinx

namespace xilinx {

// Identify the unique parent core (== receiver tile) of a flow's S2MM
// receivers. Returns null if there isn't exactly one. Reordering across
// flows that target distinct receiver tiles is unsafe -- the bug we fix
// only manifests when N flows demux into a single tile's S2MM port.
static AIE::CoreOp uniqueReceiverCore(const air::MemcpyBundleAsFlow &f) {
  AIE::CoreOp uniq = nullptr;
  for (int i = 0; i < f.numS2MMAllocs && i < (int)f.S2MM.size(); ++i)
    for (auto *recvOp : f.S2MM[i]) {
      auto c = recvOp->getParentOfType<AIE::CoreOp>();
      if (!c)
        return nullptr;
      if (!uniq)
        uniq = c;
      else if (uniq != c)
        return nullptr;
    }
  return uniq;
}

void air::sortPacketShimFlowsByReceiverOrder(
    std::vector<air::MemcpyBundleAsFlow> &memcpy_flows,
    AIE::DeviceOp aie_device) {
  // Group eligible flows by receiver core. Only reorder within groups of
  // >=2 flows that share a single core -- that's the bug pattern (N flows
  // demuxing into one tile S2MM port). Reordering across cores would
  // disturb routing for unrelated flows (dual-herd, multi-column, etc.).
  llvm::MapVector<AIE::CoreOp, SmallVector<size_t>> groupByCore;
  for (size_t i = 0; i < memcpy_flows.size(); ++i) {
    if (!isPacketShimFlow(memcpy_flows[i]))
      continue;
    if (auto core = uniqueReceiverCore(memcpy_flows[i]))
      groupByCore[core].push_back(i);
  }
  bool anyGroup = false;
  for (auto &kv : groupByCore)
    if (kv.second.size() >= 2) {
      anyGroup = true;
      break;
    }
  if (!anyGroup)
    return;

  DenseMap<Operation *, unsigned> walkPos;
  unsigned pos = 0;
  Operation *root = aie_device->getParentOfType<ModuleOp>();
  if (!root)
    root = aie_device;
  root->walk([&](Operation *op) { walkPos[op] = pos++; });

  auto firstUsePos = [&](const air::MemcpyBundleAsFlow &f) {
    unsigned minPos = std::numeric_limits<unsigned>::max();
    for (int i = 0; i < f.numS2MMAllocs && i < (int)f.S2MM.size(); ++i)
      for (auto *recvOp : f.S2MM[i]) {
        auto it = walkPos.find(recvOp);
        if (it != walkPos.end() && it->second < minPos)
          minPos = it->second;
      }
    return minPos;
  };

  // Sort each group's subset in place (stable_sort on the subset keeps
  // the comparator strict-weak).
  for (auto &kv : groupByCore) {
    auto &idx = kv.second;
    if (idx.size() < 2)
      continue;
    SmallVector<air::MemcpyBundleAsFlow> group;
    group.reserve(idx.size());
    for (auto i : idx)
      group.push_back(std::move(memcpy_flows[i]));
    llvm::stable_sort(group, [&](const air::MemcpyBundleAsFlow &a,
                                 const air::MemcpyBundleAsFlow &b) {
      return firstUsePos(a) < firstUsePos(b);
    });
    for (size_t k = 0; k < idx.size(); ++k)
      memcpy_flows[idx[k]] = std::move(group[k]);
  }
}

void air::reorderL3PacketPutsByFlowOrder(
    AIE::DeviceOp aie_device,
    const std::vector<air::MemcpyBundleAsFlow> &memcpy_flows) {
  // L3 puts live in the launch's func.func outside aie.device, reached via
  // the parent module. AIRRtToNpuPass emits dma_start_task in IR walk order
  // of these puts, so IR order must match flow order.
  auto parentModule = aie_device->getParentOfType<ModuleOp>();
  if (!parentModule)
    return;

  DenseMap<StringAttr, SmallVector<air::ChannelPutOp>> putsByChan;
  parentModule.walk([&](air::ChannelPutOp put) {
    auto memrefTy = dyn_cast<BaseMemRefType>(put.getMemref().getType());
    if (!memrefTy || !air::isL3(memrefTy))
      return;
    auto chan = air::getChannelDeclarationThroughSymbol(put);
    if (!chan || chan.getChannelType().str() != "npu_dma_packet")
      return;
    // Flows pinned to a shim channel share it in program order, which is the
    // order the design relies on; flow order would batch each flow's puts.
    if (chan->hasAttr(air::attrs::ShimDmaChannel))
      return;
    putsByChan[chan.getSymNameAttr()].push_back(put);
  });

  // Only flows that share a receiver core with another were reordered by
  // sortPacketShimFlowsByReceiverOrder. The rest keep their program order,
  // which is what orders them against each other.
  llvm::DenseMap<AIE::CoreOp, unsigned> flowsPerCore;
  for (auto &f : memcpy_flows)
    if (isPacketShimFlow(f))
      if (auto core = uniqueReceiverCore(f))
        flowsPerCore[core]++;

  SmallVector<std::pair<air::ChannelPutOp, AIE::CoreOp>> sortedPuts;
  for (auto &f : memcpy_flows) {
    if (!isPacketShimFlow(f))
      continue;
    auto core = uniqueReceiverCore(f);
    if (!core || flowsPerCore[core] < 2)
      continue;
    auto chan = dyn_cast_if_present<air::ChannelOp>(f.air_flow_op);
    if (!chan)
      continue;
    auto it = putsByChan.find(chan.getSymNameAttr());
    if (it == putsByChan.end())
      continue;
    for (auto put : it->second)
      sortedPuts.push_back({put, core});
  }

  // One moveAfter chain per block and receiver: launch clones (e.g. main +
  // lightweight reset device for load_pdi) each get their own, and so does
  // every core's group of flows.
  DenseMap<std::pair<Block *, Operation *>, Operation *> prevByBlock;
  for (auto &entry : sortedPuts) {
    air::ChannelPutOp put = entry.first;
    std::pair<Block *, Operation *> blk = {put->getBlock(), entry.second};
    auto it = prevByBlock.find(blk);
    if (it == prevByBlock.end()) {
      prevByBlock[blk] = put;
      continue;
    }
    Operation *prev = it->second;
    prevByBlock[blk] = put;
    // already after its flow-order predecessor: other receivers' puts
    // between them keep their places
    if (prev->isBeforeInBlock(put))
      continue;
    // an op between the two that uses the put's token would precede it
    if (llvm::any_of(put->getUsers(), [&](Operation *user) {
          Operation *u = put->getBlock()->findAncestorOpInBlock(*user);
          return u && !prev->isBeforeInBlock(u);
        })) {
      put->emitWarning("packet put kept before ")
          << *prev << ": an op before that uses its token";
      continue;
    }
    // Move the put after its flow-order predecessor, carrying its wrap-and-
    // stride operand slice (e.g. an arith.addi computing a per-iteration DDR
    // offset) so SSA dominance holds. A put whose slice contains a side-
    // effecting op is left in place rather than reordered unsafely.
    (void)air::moveWithPureBackwardSlice(put.getOperation(), prev,
                                         /*after=*/true);
  }
}

// Resolve the memory space of one endpoint (source when isSource, else
// destination) of a memcpy op via the air::MemcpyInterface, which already
// abstracts the src/dst memref across channel puts/gets and dma_memcpy_nd. This
// keeps the per-endpoint dispatch working uniformly for any MemcpyInterface op.
static std::optional<air::MemorySpace>
getMemcpyEndpointMemorySpace(Operation *o, bool isSource) {
  // A core stream end is the core's own stream port.
  if (air::isCoreStreamEnd(o))
    return air::MemorySpace::L1;
  auto memcpyOpIf = dyn_cast_if_present<air::MemcpyInterface>(o);
  if (!memcpyOpIf)
    return std::nullopt;
  Value ref = isSource ? memcpyOpIf.getSrcMemref() : memcpyOpIf.getDstMemref();
  if (!ref)
    return std::nullopt;
  return air::getMemorySpace(llvm::cast<BaseMemRefType>(ref.getType()));
}

// Resolve the memory space of a single S2MM receiver op (the destination of
// the data movement). A broadcast/demux flow may fan out to receivers in
// DIFFERENT memory spaces (e.g. one dest is an L1 compute tile, others are L2
// memtile relays), so allocation must dispatch per-receiver rather than on the
// flow's aggregate S2MM_memspace (which only records the last receiver seen).
static std::optional<air::MemorySpace>
getS2MMReceiverMemorySpace(Operation *o) {
  return getMemcpyEndpointMemorySpace(o, /*isSource=*/false);
}

// Resolve the memory space of a single MM2S producer op (the source of the data
// movement). A convergent flow may have producers in DIFFERENT memory spaces
// (e.g. an L3 host buffer, an L2 memtile and an L1 compute core all feeding
// one S2MM), so MM2S allocation dispatches per producer.
static std::optional<air::MemorySpace>
getMM2SProducerMemorySpace(Operation *o) {
  return getMemcpyEndpointMemorySpace(o, /*isSource=*/true);
}

static bool hasMM2SProducerIn(const air::MemcpyBundleAsFlow &f,
                              ArrayRef<air::MemorySpace> spaces) {
  return llvm::any_of(f.MM2S, [&](Operation *o) {
    auto ms = getMM2SProducerMemorySpace(o);
    return ms && llvm::is_contained(spaces, *ms);
  });
}

bool air::isPacketShimFlow(const air::MemcpyBundleAsFlow &f) {
  return f.memcpyResourceType == "npu_dma_packet" &&
         hasMM2SProducerIn(f, air::MemorySpace::L3);
}

// The producer tile of an MM2S op, used as the grouping key that collapses
// multiple puts from ONE producer tile (loop / ping-pong) onto a single MM2S
// allocation while keeping DISTINCT producer tiles apart. Key identity:
//   - L1 producer: the parent aie.core's tile op.
//   - L2 producer: the owning tile of the source buffer -- a physical
//     AIE::TileOp once placed, or the logical-tile op pre-placement.
// The returned op is used only for pointer-identity comparison within one
// flow's producer list, so a physical or logical tile op is equally valid as
// long as one producer tile yields one stable key. Returns null when the tile
// cannot be resolved (caller treats a null key as "ungroupable").
static Operation *getMM2SProducerTileKey(Operation *o) {
  if (auto ms = getMM2SProducerMemorySpace(o)) {
    if (*ms == air::MemorySpace::L1) {
      if (auto core = o->getParentOfType<AIE::CoreOp>())
        return core.getTileOp().getOperation();
    } else if (*ms == air::MemorySpace::L2) {
      auto memcpyOpIf = cast<air::MemcpyInterface>(o);
      if (auto buf = getUnderlyingBufferOp(memcpyOpIf.getSrcMemref()))
        return buf.getTile().getDefiningOp();
    }
  }
  return nullptr;
}

// AIR channel to AIE flow scheduling strategy 1: round robin
// Problem: no awareness wrt channel put and get pattern, leading to deadlocks
LogicalResult air::simpleDMAChannelAllocation(
    std::vector<air::MemcpyBundleAsFlow> &memcpy_flows,
    air::ShimDMAAllocator &shim_dma_alloc,
    air::MemTileDMAAllocator &memtile_dma_alloc,
    TileDMAAllocator &tile_dma_alloc, air::CascadeAllocator &core_cascade_alloc,
    air::CoreStreamAllocator &core_stream_alloc) {
  for (auto &f : memcpy_flows) {
    // MMIO channels carry data via host-side runtime-sequence blockwrites,
    // not DMA. They consume no DMA channel, BD, or routing resource and
    // bypass allocation entirely. Their put/get pairs are converted by a
    // dedicated late pass (see lowerAIRMMIOChannelOps).
    if (f.memcpyResourceType == "npu_mmio")
      continue;
    {
      // Allocate MM2S producers. Dispatch PER-PRODUCER by memory space so a
      // convergent packet flow with mixed-memspace producers (e.g. an L1
      // compute core + an L2 memtile both feeding one S2MM) gets each its right
      // DMA resource: L1 -> tile
      // DMA channel (requires an aie.core parent), L2 -> memtile DMA channel.
      // PACKET channels group producers by DISTINCT tile (L1 or L2), so each
      // producer tile gets one packet_flow / MM2S alloc index. A single
      // producer doing multiple puts (loop / ping-pong) stays ONE alloc.
      // Non-packet (circuit/cascade) keeps single-alloc behavior (idx==0). L3
      // (shim) producers are handled in the dedicated shim passes below.
      bool isPacket = f.memcpyResourceType == "npu_dma_packet";
      SmallVector<Operation *> producerTiles;
      for (auto o : f.MM2S) {
        auto pms = getMM2SProducerMemorySpace(o);
        if (pms != air::MemorySpace::L1 && pms != air::MemorySpace::L2)
          continue;
        if (air::isCoreStreamEnd(o)) {
          auto alloc_res = core_stream_alloc.alloc(o);
          if (failed(alloc_res))
            return failure();
          f.MM2S_alloc[0] = alloc_res.value();
          continue;
        }
        auto memcpyOpIf = cast<air::MemcpyInterface>(o);
        AIE::TileOp coreTile; // valid for L1 producers
        if (pms == air::MemorySpace::L1) {
          auto core = memcpyOpIf->getParentOfType<AIE::CoreOp>();
          if (!core)
            return memcpyOpIf->emitOpError(
                "memcpy op not outlined in an aie.core op.");
          coreTile = core.getTileOp();
        }
        int idx = 0;
        // Only PACKET flows group producers per distinct tile (each grouped
        // producer gets its own packet_flow / MM2S alloc, all converging on the
        // shared dest S2MM via a common pkt id). Non-packet (circuit / cascade)
        // flows keep idx==0: their multiple MM2S ops are per-index / broadcast
        // endpoints resolved elsewhere, not fan-in convergence onto one alloc.
        if (isPacket) {
          Operation *tileKey = getMM2SProducerTileKey(o);
          idx = -1;
          for (int k = 0; k < (int)producerTiles.size(); k++)
            if (producerTiles[k] == tileKey) {
              idx = k;
              break;
            }
          if (idx < 0) {
            idx = (int)producerTiles.size();
            producerTiles.push_back(tileKey);
          }
        }
        if ((int)f.MM2S_alloc.size() <= idx)
          f.MM2S_alloc.resize(idx + 1);

        FailureOr<air::allocation_info_t> alloc_res;
        if (pms == air::MemorySpace::L1) {
          if (f.memcpyResourceType == "npu_dma_stream" ||
              f.memcpyResourceType == "npu_dma_packet") {
            alloc_res = tile_dma_alloc.simpleDmaChannelAlloc(
                memcpyOpIf, coreTile, f.MM2S_alloc[idx].dma_channel.channel);
          } else if (f.memcpyResourceType == "npu_cascade") {
            alloc_res = core_cascade_alloc.coreCascadeAlloc(memcpyOpIf);
          }
        } else { // L2 (memtile) producer
          if (f.memcpyResourceType != "npu_dma_stream" &&
              f.memcpyResourceType != "npu_dma_packet" &&
              f.memcpyResourceType != "npu_core_stream")
            return memcpyOpIf->emitOpError(
                "only supports npu_dma_stream or npu_dma_packet "
                "connections at L2 memory");
          alloc_res = memtile_dma_alloc.simpleDmaChannelAlloc(memcpyOpIf);
        }
        if (failed(alloc_res))
          return failure();
        f.MM2S_alloc[idx] = alloc_res.value();
        if (!f.MM2S_alloc[idx].valid())
          return failure();
      }
      if (isPacket && !producerTiles.empty())
        f.numMM2SAllocs = (int)producerTiles.size();
    }
    // Allocate tile DMA channels for L1 receivers. Dispatch per-receiver (not
    // on f.S2MM_memspace) so a broadcast/demux flow with mixed-memspace dests
    // gets each L1 dest a tile DMA channel here; its L2 dests are allocated a
    // memtile channel in the second pass below.
    for (size_t i = 0; i < f.S2MM.size(); i++) {
      for (auto o : f.S2MM[i]) {
        if (getS2MMReceiverMemorySpace(o) != air::MemorySpace::L1)
          continue;
        if (air::isCoreStreamEnd(o)) {
          auto alloc_res = core_stream_alloc.alloc(o);
          if (failed(alloc_res))
            return failure();
          f.S2MM_alloc[i] = alloc_res.value();
          continue;
        }
        auto memcpyOpIf = cast<air::MemcpyInterface>(o);
        auto core = memcpyOpIf->getParentOfType<AIE::CoreOp>();
        if (!core) {
          return memcpyOpIf->emitOpError(
              "memcpy op not outlined in an aie.core op.");
        }
        auto tile = core.getTileOp();

        FailureOr<air::allocation_info_t> alloc_res;
        if (f.memcpyResourceType == "npu_dma_stream" ||
            f.memcpyResourceType == "npu_dma_packet") {
          alloc_res = tile_dma_alloc.simpleDmaChannelAlloc(
              memcpyOpIf, tile, f.S2MM_alloc[i].dma_channel.channel);
          if (failed(alloc_res))
            return failure();
        } else if (f.memcpyResourceType == "npu_cascade") {
          alloc_res = core_cascade_alloc.coreCascadeAlloc(memcpyOpIf);
          if (failed(alloc_res))
            return failure();
        }

        f.S2MM_alloc[i] = alloc_res.value();
        if (!f.S2MM_alloc[i].valid())
          return failure();
      }
    }
  }
  for (auto &f : memcpy_flows) {
    // MMIO channels are not allocated to any DMA resource at L2 either.
    if (f.memcpyResourceType == "npu_mmio")
      continue;
    // (L2 (memtile) MM2S producers are allocated in the unified per-producer
    // MM2S pass above, which dispatches L1 -> tile DMA and L2 -> memtile DMA
    // and groups packet producers across both memory spaces.) Allocate memtile
    // DMA channels for L2 receivers. Dispatch per-receiver so a broadcast/demux
    // flow with mixed-memspace dests gets each L2 dest a memtile channel here
    // (its L1 dests were allocated a tile channel above).
    // Ordering invariant: moving L2 MM2S allocation into the first loop is safe
    // because MM2S and S2MM draw from independent per-tile channel pools (a
    // memtile has separate MM2S and S2MM DMA channel sets), so allocating all
    // MM2S before all S2MM does not perturb S2MM channel assignments relative
    // to the old interleaved order.
    for (size_t i = 0; i < f.S2MM.size(); i++) {
      for (auto o : f.S2MM[i]) {
        if (getS2MMReceiverMemorySpace(o) != air::MemorySpace::L2)
          continue;
        auto memcpyOpIf = cast<air::MemcpyInterface>(o);
        // Report error if the data movement lowers to neither dma stream
        // (aie.flow) nor dma packet flow (aie.packet_flow).
        if (f.memcpyResourceType != "npu_dma_stream" &&
            f.memcpyResourceType != "npu_dma_packet" &&
            f.memcpyResourceType != "npu_core_stream")
          return memcpyOpIf->emitOpError(
              "only supports npu_dma_stream or npu_dma_packet "
              "connections at L2 memory");
        auto alloc_res = memtile_dma_alloc.simpleDmaChannelAlloc(
            memcpyOpIf, -1, hasMM2SProducerIn(f, air::MemorySpace::L3));
        if (failed(alloc_res) || !alloc_res->valid())
          return failure();
        f.S2MM_alloc[i] = alloc_res.value();
      }
    }
  }
  // Detect L3 MM2S puts whose air.channel decl carries `broadcast_shape`.
  // These are column-flexible — their far side is a fan-out to many cores,
  // so they can land on any shim col with free MM2S. Other L3 flows are
  // column-rigid (paired to a specific memtile LTO or a placed core).
  auto isBroadcastL3MM2S = [](const MemcpyBundleAsFlow &f) {
    if (!hasMM2SProducerIn(f, air::MemorySpace::L3))
      return false;
    for (auto o : f.MM2S) {
      auto chanIf = dyn_cast_if_present<air::ChannelInterface>(o);
      if (!chanIf)
        continue;
      auto decl = getChannelDeclarationThroughSymbol(chanIf);
      if (decl && decl->hasAttr("broadcast_shape"))
        return true;
    }
    return false;
  };

  // L3 shim allocation is bin-packing onto a fixed set of ShimNOC cols
  // (hard cap = device.getNumShimNOCCols(), per-bin cap = 2 MM2S + 2 S2MM).
  // Process flows in rigidity-decreasing order so that rigid flows establish
  // the bins and flexible flows pack into the gaps:
  //   pass 1 — rigid (non-broadcast L3 MM2S + all L3 S2MM)
  //   pass 2 — flexible (broadcast L3 MM2S), reusing existing bins via the
  //            broadcast cross-bucket fallback in ShimDMAAllocator
  // This avoids the order-of-allocation pitfall where a flexible flow opens
  // its own bin before the complementary-direction rigid bin has been
  // created, exceeding the device's ShimNOC col count.
  auto allocateL3 = [&](MemcpyBundleAsFlow &f) -> LogicalResult {
    if (f.memcpyResourceType == "npu_mmio")
      return success();
    if (hasMM2SProducerIn(f, air::MemorySpace::L3)) {
      // L3 (shim/host) puts share one shim MM2S allocation. A packet flow may
      // also converge on-device producers onto the same destination; those
      // already hold the first numMM2SAllocs allocations, so the shim one is
      // appended after them.
      int shimIdx = 0;
      if (hasMM2SProducerIn(f, {air::MemorySpace::L1, air::MemorySpace::L2})) {
        if (f.memcpyResourceType != "npu_dma_packet")
          return f.air_flow_op->emitOpError(
              "only a packet channel can mix L3 and on-device producers");
        shimIdx = f.numMM2SAllocs++;
        f.MM2S_alloc.resize(f.numMM2SAllocs);
      }
      for (size_t i = 0; i < f.S2MM.size(); i++) {
        for (auto o : f.MM2S) {
          if (getMM2SProducerMemorySpace(o) != air::MemorySpace::L3)
            continue;
          auto memcpyOpIf = cast<air::MemcpyInterface>(o);
          if (f.memcpyResourceType != "npu_dma_stream" &&
              f.memcpyResourceType != "npu_dma_packet" &&
              f.memcpyResourceType != "npu_core_stream")
            return memcpyOpIf->emitOpError(
                "only supports npu_dma_stream or npu_dma_packet "
                "connections at L3 memory");
          if (!f.S2MM_alloc[i].getDmaTile())
            return memcpyOpIf->emitOpError(
                "failed to get S2MM tile for L3 allocation.");
          auto s2mmTile = f.S2MM_alloc[i].getDmaTile();
          auto alloc_res = shim_dma_alloc.allocNewDmaChannel(
              memcpyOpIf, s2mmTile, s2mmTile.tryGetCol().value_or(-1),
              s2mmTile.tryGetRow().value_or(-1), f.S2MM[i]);
          if (failed(alloc_res) || !alloc_res->valid())
            return failure();
          f.MM2S_alloc[shimIdx] = alloc_res.value();
        }
      }
    }
    if (f.S2MM_memspace == air::MemorySpace::L3) {
      if (f.S2MM.size() > 1) {
        return f.S2MM.front().front()->emitOpError(
            "found multiple inputs for an aie.flow. Fan-in for aie.flow isn't "
            "supported in current architecture.");
      }
      for (auto o : f.S2MM.front()) {
        auto memcpyOpIf = cast<air::MemcpyInterface>(o);
        if (f.memcpyResourceType != "npu_dma_stream" &&
            f.memcpyResourceType != "npu_dma_packet" &&
            f.memcpyResourceType != "npu_core_stream")
          return memcpyOpIf->emitOpError(
              "only supports npu_dma_stream or npu_dma_packet "
              "connections at L3 memory");
        if (f.MM2S_alloc.empty() || !f.MM2S_alloc[0].getDmaTile())
          return memcpyOpIf->emitOpError(
              "failed to get MM2S tile for L3 allocation.");
        // L3 (shim) S2MM consumer is single-producer (fan-in to a shim dest is
        // unsupported); use the sole producer alloc.
        auto mm2sTile = f.MM2S_alloc[0].getDmaTile();
        auto alloc_res = shim_dma_alloc.allocNewDmaChannel(
            memcpyOpIf, mm2sTile, mm2sTile.tryGetCol().value_or(-1),
            mm2sTile.tryGetRow().value_or(-1), f.MM2S);
        if (failed(alloc_res) || !alloc_res->valid())
          return failure();
        f.S2MM_alloc.front() = alloc_res.value();
      }
    }
    return success();
  };
  // Pass 1: rigid flows.
  for (auto &f : memcpy_flows)
    if (!isBroadcastL3MM2S(f))
      if (failed(allocateL3(f)))
        return failure();
  // Pass 2: flexible (broadcast) flows.
  for (auto &f : memcpy_flows)
    if (isBroadcastL3MM2S(f))
      if (failed(allocateL3(f)))
        return failure();
  return success();
}

LogicalResult
air::verifyDmaPortSharing(std::vector<MemcpyBundleAsFlow> &memcpy_flows) {
  // (tile, direction, channel, whether the port is a core stream port rather
  // than a DMA channel)
  using Port = std::tuple<Operation *, AIE::DMAChannelDir, int, int>;
  struct Route {
    MemcpyBundleAsFlow *flow;
    bool packet;
    Port src, dst;
  };
  // The routes flow creation emits: every producer of a flow to every one of
  // its receivers.
  SmallVector<Route> routes;
  for (auto &f : memcpy_flows) {
    bool packet = f.memcpyResourceType == "npu_dma_packet";
    if (!packet && f.memcpyResourceType != "npu_dma_stream" &&
        f.memcpyResourceType != "npu_core_stream")
      continue;
    auto isCore = [](allocation_info_t &a) -> int {
      return !a.memcpyOps.empty() && air::isCoreStreamEnd(a.memcpyOps.front());
    };
    for (int j = 0; j < f.numMM2SAllocs; j++)
      for (int i = 0; i < f.numS2MMAllocs; i++) {
        auto &mm2s = f.MM2S_alloc[j];
        auto &s2mm = f.S2MM_alloc[i];
        if (!mm2s.getDmaTile() || !s2mm.getDmaTile())
          continue;
        routes.push_back(
            {&f, packet,
             Port{mm2s.getDmaTile().getOperation(), mm2s.dma_channel.direction,
                  mm2s.dma_channel.channel, isCore(mm2s)},
             Port{s2mm.getDmaTile().getOperation(), s2mm.dma_channel.direction,
                  s2mm.dma_channel.channel, isCore(s2mm)}});
      }
  }

  auto describe = [](const Port &port) {
    auto [op, dir, chan, core] = port;
    std::string str;
    llvm::raw_string_ostream os(str);
    auto tile = cast<AIE::TileLike>(op);
    os << "tile (";
    if (auto col = tile.tryGetCol())
      os << *col;
    else
      os << "?";
    os << ", ";
    if (auto row = tile.tryGetRow())
      os << *row;
    else
      os << "?";
    if (core)
      os << ") core " << (dir == AIE::DMAChannelDir::MM2S ? "output" : "input")
         << " stream port " << chan;
    else
      os << ") " << (dir == AIE::DMAChannelDir::MM2S ? "MM2S" : "S2MM")
         << " channel " << chan;
    return str;
  };
  // air.tile_dma_channel is the explicit override, but only where the result
  // can still be routed: two pinned flows may broadcast from one circuit
  // source, while a port of mixed switching kinds or a circuit destination
  // with two sources is rejected by aie.device's verifier whatever pinned it.
  auto pinned = [](MemcpyBundleAsFlow *flow) {
    return flow->air_flow_op &&
           flow->air_flow_op->hasAttr(air::attrs::TileDmaChannel);
  };
  auto conflict = [&](MemcpyBundleAsFlow *flow, MemcpyBundleAsFlow *other,
                      const Port &port, const Twine &problem,
                      bool pinsOverride = false) -> LogicalResult {
    if (pinsOverride && pinned(flow) && pinned(other))
      return success();
    auto diag = flow->air_flow_op->emitOpError()
                << describe(port) << " " << problem;
    diag.attachNote(other->air_flow_op->getLoc()) << "the other flow";
    return diag;
  };

  // A port is one switching kind.
  std::map<Port, const Route *> kindOf;
  for (auto &r : routes)
    for (const Port &port : {r.src, r.dst}) {
      auto [it, inserted] = kindOf.try_emplace(port, &r);
      if (!inserted && it->second->packet != r.packet &&
          failed(
              conflict(r.flow, it->second->flow, port,
                       "carries both a packet-switched and a circuit-switched "
                       "flow; a switchbox port is one or the other")))
        return failure();
    }

  // Whether two ports are certainly different physical ports. Two distinct
  // logical tiles not yet placed may still be placed on the same tile, so only
  // placed tiles at different coordinates count.
  auto provablyDifferent = [](const Port &a, const Port &b) {
    auto [opA, dirA, chanA, coreA] = a;
    auto [opB, dirB, chanB, coreB] = b;
    if (dirA != dirB || chanA != chanB || coreA != coreB)
      return true;
    if (opA == opB)
      return false;
    auto tileA = cast<AIE::TileLike>(opA), tileB = cast<AIE::TileLike>(opB);
    auto colA = tileA.tryGetCol(), rowA = tileA.tryGetRow();
    auto colB = tileB.tryGetCol(), rowB = tileB.tryGetRow();
    return colA && rowA && colB && rowB && (*colA != *colB || *rowA != *rowB);
  };
  // Whether every port in `a` may be the same physical port as one in `b`.
  auto mayCover = [&](const std::set<Port> &a, const std::set<Port> &b) {
    return llvm::all_of(a, [&](const Port &pa) {
      return llvm::any_of(
          b, [&](const Port &pb) { return !provablyDifferent(pa, pb); });
    });
  };

  // A circuit-switched source port broadcasts: every flow on it must go to
  // the same destinations. A circuit-switched destination has one source.
  // MapVectors, so that which conflict is reported does not depend on
  // pointer order.
  llvm::MapVector<Port, llvm::MapVector<MemcpyBundleAsFlow *, std::set<Port>>>
      destsOf;
  std::map<Port, std::pair<Port, MemcpyBundleAsFlow *>> sourceOf;
  for (auto &r : routes) {
    if (r.packet)
      continue;
    destsOf[r.src][r.flow].insert(r.dst);
    auto [it, inserted] = sourceOf.try_emplace(r.dst, r.src, r.flow);
    if (!inserted && provablyDifferent(it->second.first, r.src) &&
        failed(conflict(r.flow, it->second.second, r.dst,
                        "is fed by two circuit-switched sources, " +
                            describe(r.src) + " and " +
                            describe(it->second.first))))
      return failure();
  }
  for (auto &[src, flows] : destsOf) {
    auto &[first, firstDests] = *flows.begin();
    for (auto &[flow, dests] : flows)
      if ((!mayCover(dests, firstDests) || !mayCover(firstDests, dests)) &&
          failed(conflict(flow, first, src,
                          "streams to different destinations for two "
                          "circuit-switched flows, so each would receive the "
                          "other's data",
                          /*pinsOverride=*/true)))
        return failure();
  }
  return success();
}

} // namespace xilinx
