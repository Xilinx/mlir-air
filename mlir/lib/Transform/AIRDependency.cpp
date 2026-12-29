//===- AIRDependency.cpp ----------------------------------------*- C++ -*-===//
//
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// Makes line-by-line MLIR-AIR code async. Each transfer, hierarchy op and
// computation (wrapped in an air.execute) gets a token, and depends on:
// - the earlier ops it conflicts with: two accesses conflict if they may touch
//   a common element and one of them writes it. Accesses come from the ops'
//   memory effects; whether two of them overlap is decided with alias analysis
//   and the bounds of their access patterns;
// - the air.execute ops whose results it uses;
// - for an endpoint, the earlier endpoints in the same direction that may be on
//   the same sub-channel.
// A put and a get that are the two ends of one transfer are not ordered by a
// memory conflict between them (see ChannelTransfers).
//
// Loops and branches are processed op by op, so a dependency is placed on the
// conflicting op inside them, not on the loop or branch. An scf.for carries a
// token across its iterations; an op in it that conflicts with an access of an
// earlier iteration depends on that token. The body of a hierarchy op is
// ordered on its own.
//
// An op already async in the input keeps its dependencies. It is ordered
// against the ops the pass makes async as they are against each other, but not
// against other ops async in the input: those are ordered only by the tokens
// the input gives them. An op that is not async and uses an air.execute's
// result waits for that execute with a blocking air.wait_all.
//
// Assumptions: the memref arguments of a function do not alias, a func.call
// accesses only its memref operands, and an op without known memory effects
// accesses only its memref operands and results.
//
//===----------------------------------------------------------------------===//
#include "air/Transform/AIRDependency.h"
#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Util/Dependency.h"
#include "air/Util/Util.h"

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/InliningUtils.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <string>
#include <vector>

using namespace mlir;
#define DEBUG_TYPE "air-dependency"

namespace xilinx {
namespace air {

// Remove an op if it has no users, else return failure.
// This is a temporary measure, while the issue
// https://github.com/Xilinx/mlir-air/issues/372
// is open. Once the root cause is found, there should be no ops erased here
// whose results have users.
LogicalResult eraseOpWithCheck(RewriterBase &rewriter, Operation *op,
                               std::string_view context = "") {
  for (auto opResult : op->getResults()) {
    for (auto &&user : opResult.getUsers()) {
      auto result =
          op->emitOpError("is being erased, but it has at least one user.");
      result.attachNote(user->getLoc()) << "erased op has user:\n" << *user;
      result.attachNote(op->getLoc())
          << "additional context:'" << context << "'\n";
      return result;
    }
  }

  rewriter.eraseOp(op);
  return success();
}

// A channel put and get that move data to each other share a transfer. When
// one reads a buffer the other writes, a token edge between them deadlocks
// once both are async: the get waits for the put to finish, and the put for
// the get to take its data. Whether they need one is decided by the stream
// steps at which the buffer's elements are read and written: an element read
// at step i and written at step j is read before it is written iff i <= j, so
// the transfer orders the two itself when that is the program's order. If a
// put must read an element before a get overwrites it but the stream writes it
// first, the transfer cannot run without a copy of the put's source, and the
// program is rejected.
//
// This holds for a put and get on one slot whether or not they move data to
// each other: through the slot's FIFO order, an edge between any two of them
// can close a cycle.
//
// The steps are known only when every endpoint of the slot sits in one block,
// runs once, in program order, with constant patterns on whole buffers. Other
// slots are ordered by the memory conflicts of their endpoints.
struct ChannelTransfers {
  // Put and get pairs that need no memory edge.
  llvm::DenseSet<std::pair<Operation *, Operation *>> unordered;
  // A put and a get, one pair per slot, where the get overwrites an element
  // before the put reads it.
  SmallVector<std::pair<Operation *, Operation *>> needCopy;
  // Endpoints of the slots whose stream steps are known.
  llvm::SmallPtrSet<Operation *, 16> analysed;
};

// Maps an element position of `m`, in its row-major order, to the position in
// the buffer `m` is a view of; std::nullopt if `m`'s layout is not static.
static std::optional<std::function<int64_t(int64_t)>> rootPositionOf(Value m) {
  auto type = dyn_cast<MemRefType>(m.getType());
  if (!type || !type.hasStaticShape())
    return std::nullopt;
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset)) ||
      ShapedType::isDynamic(offset) ||
      llvm::any_of(strides, ShapedType::isDynamic))
    return std::nullopt;
  SmallVector<int64_t> shape(type.getShape());
  return std::function<int64_t(int64_t)>([=](int64_t lin) {
    int64_t pos = offset;
    for (int d = shape.size() - 1; d >= 0; --d) {
      pos += (lin % shape[d]) * strides[d];
      lin /= shape[d];
    }
    return pos;
  });
}

// The buffer elements a channel op moves, in stream order, if its pattern is
// constant (an empty pattern is the whole static buffer). Padding takes stream
// steps that no element occupies, and is not modelled.
static std::optional<SmallVector<int64_t>>
streamElements(air::ChannelInterface chan) {
  auto type = dyn_cast<MemRefType>(chan.getMemref().getType());
  if (!type || !type.hasStaticShape() || chan->hasAttr("pad_before") ||
      chan->hasAttr("pad_after"))
    return std::nullopt;
  constexpr int64_t limit = 1 << 16;
  auto offsets = chan.getMixedOffsets();
  auto sizes = chan.getMixedSizes();
  auto strides = chan.getMixedStrides();
  SmallVector<int64_t> elems;
  if (sizes.empty()) {
    if (type.getNumElements() > limit)
      return std::nullopt;
    return llvm::to_vector(llvm::seq<int64_t>(0, type.getNumElements()));
  }
  if (offsets.size() != sizes.size() || strides.size() != sizes.size())
    return std::nullopt;
  SmallVector<int64_t> o, n, st;
  int64_t count = 1;
  for (auto [off, sz, str] : llvm::zip(offsets, sizes, strides)) {
    auto oc = getConstantIntValue(off), nc = getConstantIntValue(sz),
         sc = getConstantIntValue(str);
    if (!oc || !nc || !sc || *nc <= 0)
      return std::nullopt;
    o.push_back(*oc);
    n.push_back(*nc);
    st.push_back(*sc);
    count *= *nc;
    if (count > limit)
      return std::nullopt;
  }
  SmallVector<int64_t> idx(n.size(), 0);
  for (int64_t k = 0; k < count; k++) {
    int64_t pos = 0;
    for (unsigned d = 0; d < n.size(); d++)
      pos += (o[d] + idx[d]) * st[d];
    elems.push_back(pos);
    for (int d = n.size() - 1; d >= 0; d--) {
      if (++idx[d] < n[d])
        break;
      idx[d] = 0;
    }
  }
  return elems;
}

static ChannelTransfers analyzeChannelTransfers(ModuleOp module) {
  ChannelTransfers result;
  // Endpoints per function and channel, in program order. Each function is a
  // program of its own, with streams of its own.
  llvm::MapVector<std::pair<Operation *, StringRef>,
                  SmallVector<air::ChannelInterface>>
      byChannel;
  module.walk([&](air::ChannelInterface chan) {
    byChannel[{chan->getParentOfType<func::FuncOp>(), chan.getChanName()}]
        .push_back(chan);
  });
  // Runs once, in its block's program order: no loop, branch or execute
  // around it, and every hierarchy op around it of one instance.
  auto runsOnce = [](Operation *op) {
    for (Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
      if (isa<func::FuncOp>(p))
        return true;
      if (auto hier = dyn_cast<air::HierarchyInterface>(p)) {
        if (!llvm::all_of(hier.getSizeOperands(),
                          [](Value v) { return getConstantIntValue(v) == 1; }))
          return false;
        continue;
      }
      return false;
    }
    return false;
  };
  for (auto &[key, endpoints] : byChannel) {
    auto decl = air::getChannelDeclarationThroughSymbol(endpoints.front());
    if (!decl || decl->hasAttr("broadcast_shape"))
      continue;
    // Slots by constant indices; a non-constant index or a routed put leaves
    // the whole channel alone.
    std::map<SmallVector<int64_t>, SmallVector<air::ChannelInterface>> slots;
    bool known = true;
    for (air::ChannelInterface chan : endpoints) {
      SmallVector<int64_t> key;
      for (Value i : chan.getIndices()) {
        auto c = getConstantIntValue(i);
        if (!c) {
          known = false;
          break;
        }
        key.push_back(*c);
      }
      if (auto put = dyn_cast<air::ChannelPutOp>(chan.getOperation()))
        known &= !put.getDest();
      if (!known)
        break;
      slots[key].push_back(chan);
    }
    if (!known)
      continue;
    // A buffer, or a view of one whose elements sit at static positions in
    // it: the root buffer has the identity layout, and the view a static one.
    auto knownPositions = [](Value m) {
      Value root = air::resolveBufferRoot(m);
      auto rootType = dyn_cast<MemRefType>(root.getType());
      return rootType && rootType.getLayout().isIdentity() &&
             rootPositionOf(m).has_value();
    };
    for (auto &[indices, slot] : slots) {
      Block *block = slot.front()->getBlock();
      if (!llvm::all_of(slot, [&](air::ChannelInterface c) {
            return c->getBlock() == block && runsOnce(c) &&
                   knownPositions(c.getMemref());
          }))
        continue;
      // Stream step of each endpoint's first element, per direction.
      struct Side {
        air::ChannelInterface op;
        int64_t first;
        SmallVector<int64_t> elems;
      };
      SmallVector<Side> puts, gets;
      int64_t putStep = 0, getStep = 0;
      bool ok = true;
      for (air::ChannelInterface c : slot) {
        auto elems = streamElements(c);
        if (!elems) {
          ok = false;
          break;
        }
        // Positions in the buffer, for an endpoint on a view of it.
        auto toRoot = *rootPositionOf(c.getMemref());
        for (int64_t &e : *elems)
          e = toRoot(e);
        bool isPut = isa<air::ChannelPutOp>(c.getOperation());
        int64_t &step = isPut ? putStep : getStep;
        (isPut ? puts : gets).push_back({c, step, *elems});
        step += elems->size();
      }
      if (!ok)
        continue;
      for (air::ChannelInterface c : slot)
        result.analysed.insert(c.getOperation());
      // Each conflict: the put reads an element at step i that the get
      // writes at step j. The stream orders the two as the program does when
      // the put comes first and i <= j, or the get comes first and j < i.
      // A put first with i > j reads, in the program, what is there before a
      // write the stream has already made.
      bool needsCopy = false;
      SmallVector<std::pair<Operation *, Operation *>> ordered;
      for (Side &g : gets) {
        if (needsCopy)
          break;
        llvm::DenseMap<int64_t, int64_t> writeStep;
        for (auto [k, e] : llvm::enumerate(g.elems))
          writeStep.try_emplace(e, g.first + k);
        for (Side &pt : puts) {
          if (air::resolveBufferRoot(pt.op.getMemref()) !=
              air::resolveBufferRoot(g.op.getMemref()))
            continue;
          bool putFirst = pt.op->isBeforeInBlock(g.op);
          bool conflict = false, consistent = true;
          for (auto [k, e] : llvm::enumerate(pt.elems)) {
            auto it = writeStep.find(e);
            if (it == writeStep.end())
              continue;
            conflict = true;
            int64_t i = pt.first + k, j = it->second;
            if (putFirst && i > j)
              needsCopy = true;
            if (putFirst ? i > j : j >= i)
              consistent = false;
          }
          if (needsCopy) {
            result.needCopy.push_back({pt.op, g.op});
            break;
          }
          if (conflict && consistent)
            ordered.push_back({pt.op, g.op});
        }
      }
      if (needsCopy)
        continue;
      for (auto pair : ordered)
        result.unordered.insert(pair);
    }
  }
  return result;
}

// Whether `value` takes the same value in every iteration of `loop`: it is
// defined outside the loop, or computed inside it by pure ops from such
// values.
static bool isLoopInvariant(Value value, Operation *loop, unsigned depth = 0) {
  Operation *def = value.getDefiningOp();
  Operation *owner = def ? def : value.getParentBlock()->getParentOp();
  if (!loop->isAncestor(owner))
    return true;
  if (!def || depth > 8 || !mlir::isPure(def) || def->getNumRegions() != 0)
    return false;
  return llvm::all_of(def->getOperands(), [&](Value operand) {
    return isLoopInvariant(operand, loop, depth + 1);
  });
}

// Whether `a` and `b` are proven to differ. With `loop`, the two may be taken
// in different iterations of it, so only values that do not change from one
// iteration to the next are compared.
static bool provenDifferent(Value a, Value b, Operation *loop = nullptr) {
  std::optional<int64_t> ca = getConstantIntValue(a);
  std::optional<int64_t> cb = getConstantIntValue(b);
  if (ca && cb)
    return *ca != *cb;
  if (loop && (!isLoopInvariant(a, loop) || !isLoopInvariant(b, loop)))
    return false;
  if (!a.getType().isIndex() || !b.getType().isIndex())
    return false;
  FailureOr<bool> equal = ValueBoundsConstraintSet::areEqual(a, b);
  return succeeded(equal) && !*equal;
}

// Whether the endpoints `a` and `b` are proven to be on different
// sub-channels, as for provenDifferent.
static bool provenDifferentSubChannels(air::ChannelInterface a,
                                       air::ChannelInterface b,
                                       Operation *loop = nullptr) {
  auto ia = a.getIndices(), ib = b.getIndices();
  if (ia.size() != ib.size())
    return false;
  return llvm::any_of(llvm::zip(ia, ib), [&](auto p) {
    return provenDifferent(std::get<0>(p), std::get<1>(p), loop);
  });
}

// Whether `put` and `get`, endpoints of one channel, provably belong to
// different transfers: they are on different sub-channels, of a channel
// without broadcast, and the put is not routed to another sub-channel.
static bool differentSlots(air::ChannelInterface put,
                           air::ChannelInterface get) {
  auto decl = air::getChannelDeclarationThroughSymbol(put);
  if (!decl || decl->hasAttr("broadcast_shape"))
    return false;
  if (auto p = dyn_cast<air::ChannelPutOp>(put.getOperation());
      p && p.getDest())
    return false;
  return provenDifferentSubChannels(put, get);
}

// Reports each put and get of one channel that access one buffer (through
// views and hierarchy arguments alike) and that the transfer analysis could
// not place: a token edge between them can deadlock with their transfer, and
// no edge can race. False if any was reported.
static bool checkUnplacedTransfers(ModuleOp module,
                                   const ChannelTransfers &transfers) {
  llvm::MapVector<std::pair<Operation *, StringRef>,
                  SmallVector<air::ChannelInterface>>
      byChannel;
  module.walk([&](air::ChannelInterface chan) {
    byChannel[{chan->getParentOfType<func::FuncOp>(), chan.getChanName()}]
        .push_back(chan);
  });
  bool ok = true;
  for (auto &[key, endpoints] : byChannel) {
    for (air::ChannelInterface put : endpoints) {
      if (!isa<air::ChannelPutOp>(put.getOperation()))
        continue;
      Value putRoot = air::resolveBufferRoot(put.getMemref());
      for (air::ChannelInterface get : endpoints) {
        if (!isa<air::ChannelGetOp>(get.getOperation()) ||
            air::resolveBufferRoot(get.getMemref()) != putRoot ||
            (transfers.analysed.contains(put) &&
             transfers.analysed.contains(get)) ||
            differentSlots(put, get))
          continue;
        auto diag =
            get->emitOpError()
            << "and a channel put on the same channel access one buffer, and "
               "the stream steps of their transfer are not known (a padded "
               "endpoint, an endpoint in a loop or branch, or a non-constant "
               "pattern or index), so they cannot be ordered: a token edge "
               "can deadlock, and none can race. Use separate buffers for "
               "the two endpoints";
        diag.attachNote(put->getLoc()) << "the put";
        ok = false;
      }
    }
  }
  for (auto [put, get] : transfers.needCopy) {
    auto diag = put->emitOpError()
                << "reads an element that a later channel get on the same "
                   "channel overwrites, but their transfer writes that element "
                   "before the put reads it. Copy the put's source into a "
                   "separate buffer before the put";
    diag.attachNote(get->getLoc()) << "the get";
    ok = false;
  }
  return ok;
}

//===----------------------------------------------------------------------===//
// Accesses
//===----------------------------------------------------------------------===//

namespace {
// One memory access of an op. A null `value` stands for unknown memory.
// `offsets`, `sizes` and `strides` are the access pattern on `value`, empty
// for the whole memref. A channel endpoint records itself in `endpoint`; its
// access to its sub-channel has `onChannel` set and no value.
struct Access {
  Value value;
  bool writes = false; // Writes or frees.
  SmallVector<OpFoldResult> offsets, sizes, strides;
  Operation *endpoint = nullptr;
  bool onChannel = false;
  // Made by an op that is async in the input.
  bool fromAsyncOp = false;
};

// An async op, loop or branch after the rewrite, with the accesses that later
// ops are ordered against.
struct Node {
  Value token;
  SmallVector<Access> accesses;
};

// The nodes before an op, in program order: those before the block holding
// it (`outer`), then those of the block before it.
struct EarlierNodes {
  const EarlierNodes *outer = nullptr;
  ArrayRef<Node> nodes;

  void forEach(function_ref<void(const Node &)> fn) const {
    if (outer)
      outer->forEach(fn);
    for (const Node &node : nodes)
      fn(node);
  }
};

// An scf.for around the block being processed, with the token carried across
// its iterations and the accesses of its body.
struct Carried {
  Operation *loop;
  Value token;
  SmallVector<Access> accesses;
};
} // namespace

static void appendMemrefValues(ValueRange values, bool writes,
                               SmallVectorImpl<Access> &out) {
  for (Value v : values)
    if (isa<BaseMemRefType>(v.getType()))
      out.push_back(Access{v, writes});
}

// The accesses of an op that is not an AIR async op, through its memory
// effects. Two exceptions are MLIR-AIR's assumptions: a func.call accesses
// only its memref operands, and an op with unknown effects accesses only its
// memref operands and results.
static void appendOpAccesses(Operation *op, SmallVectorImpl<Access> &out) {
  if (isa<func::CallOp>(op)) {
    appendMemrefValues(op->getOperands(), /*writes=*/true, out);
    return;
  }
  bool recursive = op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
  if (auto iface = dyn_cast<MemoryEffectOpInterface>(op)) {
    SmallVector<MemoryEffects::EffectInstance> effects;
    iface.getEffects(effects);
    for (const MemoryEffects::EffectInstance &effect : effects) {
      // The users of an allocation are ordered after it by their use of its
      // result.
      if (isa<MemoryEffects::Allocate>(effect.getEffect()))
        continue;
      Value v = effect.getValue();
      if (v && !isa<BaseMemRefType>(v.getType()))
        continue;
      bool writes =
          isa<MemoryEffects::Write, MemoryEffects::Free>(effect.getEffect());
      out.push_back(Access{v, writes});
    }
  } else if (!recursive) {
    appendMemrefValues(op->getOperands(), /*writes=*/true, out);
    appendMemrefValues(op->getResults(), /*writes=*/true, out);
    return;
  }
  if (recursive)
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (Operation &inner : block)
          appendOpAccesses(&inner, out);
}

static void appendPatternAccess(Value memref, bool writes,
                                ArrayRef<OpFoldResult> offsets,
                                ArrayRef<OpFoldResult> sizes,
                                ArrayRef<OpFoldResult> strides,
                                Operation *endpoint,
                                SmallVectorImpl<Access> &out) {
  Access access{memref, writes};
  access.offsets.assign(offsets.begin(), offsets.end());
  access.sizes.assign(sizes.begin(), sizes.end());
  access.strides.assign(strides.begin(), strides.end());
  access.endpoint = endpoint;
  out.push_back(access);
}

// Returns the value that `value` is a view of, through view-like ops.
static Value getRoot(Value value) {
  while (auto view = value.getDefiningOp<ViewLikeOpInterface>()) {
    if (view.getViewDest() != value)
      break;
    value = view.getViewSource();
  }
  return value;
}

namespace {
// An access pattern: one offset, size and stride per dimension.
struct Pattern {
  SmallVector<OpFoldResult> offsets, sizes, strides;
};
} // namespace

// The pattern of `access` on its root buffer `root`: its own pattern when it
// accesses `root` itself (all of a static `root` when it has none), or the
// static layout of the view it accesses, when that view is a chain of
// memref.subview ops of `root` and `root` has the identity layout. Other views
// (memref.view, which shifts by bytes, a reshape) do not carry their position
// in `root` in their layout.
static std::optional<Pattern> getPatternOnRoot(const Access &access, Value root,
                                               Builder &b) {
  if (access.value == root) {
    if (!access.offsets.empty())
      return Pattern{access.offsets, access.sizes, access.strides};
    auto type = dyn_cast<MemRefType>(root.getType());
    if (!type || !type.hasStaticShape() || !type.getLayout().isIdentity())
      return std::nullopt;
    return Pattern{{b.getIndexAttr(0)},
                   {b.getIndexAttr(type.getNumElements())},
                   {b.getIndexAttr(1)}};
  }
  if (!access.offsets.empty())
    return std::nullopt;
  for (Value v = access.value; v != root;) {
    auto subview = v.getDefiningOp<memref::SubViewOp>();
    if (!subview)
      return std::nullopt;
    v = subview.getSource();
  }
  auto rootType = dyn_cast<MemRefType>(root.getType());
  auto type = dyn_cast<MemRefType>(access.value.getType());
  if (!rootType || !rootType.getLayout().isIdentity() || !type ||
      !type.hasStaticShape())
    return std::nullopt;
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset)) ||
      ShapedType::isDynamic(offset) ||
      llvm::any_of(strides, ShapedType::isDynamic))
    return std::nullopt;
  Pattern p;
  p.offsets.push_back(b.getIndexAttr(offset));
  p.sizes.push_back(b.getIndexAttr(1));
  p.strides.push_back(b.getIndexAttr(1));
  for (auto [size, stride] : llvm::zip(type.getShape(), strides)) {
    p.offsets.push_back(b.getIndexAttr(0));
    p.sizes.push_back(b.getIndexAttr(size));
    p.strides.push_back(b.getIndexAttr(stride));
  }
  return p;
}

// Whether `op` is a branch the pass makes async: the token goes after its
// results.
static bool isBranch(Operation *op) {
  return isa<scf::IfOp, affine::AffineIfOp, scf::IndexSwitchOp>(op);
}

// Whether `op` is an air.execute holding a memref.alloc.
static bool isAllocExecute(Operation *op) {
  auto exec = dyn_cast_if_present<air::ExecuteOp>(op);
  return exec && !exec.getRegion().front().empty() &&
         isa<memref::AllocOp>(exec.getRegion().front().front());
}
// The memref.dealloc that the air.execute `op` holds, if any.
static memref::DeallocOp getDeallocInExecute(Operation *op) {
  auto exec = dyn_cast_if_present<air::ExecuteOp>(op);
  if (!exec || exec.getRegion().front().empty())
    return {};
  return dyn_cast<memref::DeallocOp>(exec.getRegion().front().front());
}

class AIRDependency : public air::impl::AIRDependencyBase<AIRDependency> {

public:
  AIRDependency() = default;
  AIRDependency(const AIRDependency &pass) = default;

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect, air::airDialect>();
  }

  void runOnOperation() override {

    auto module = getOperation();

    // Preprocessing: renumber the air dma op ids
    for (auto f : module.getOps<func::FuncOp>()) {
      air::renumberMemcpyIfOps(&f.getRegion());
    }

    IRRewriter rewriter(module.getContext());
    rewriter.setInsertionPoint(module);

    ExecuteOpID = 0;
    HierarchyOpID = 0;
    WaitAllOpID = 0;
    ChannelOpID = 0;
    DmaOpID = 0;
    created.clear();

    // An air.execute nested in another one would have to wait for the
    // execute that holds it.
    bool nested = false;
    module.walk([&](air::ExecuteOp exec) {
      if (exec->getParentOfType<air::ExecuteOp>()) {
        exec->emitOpError("inside an air.execute is not supported");
        nested = true;
      }
    });
    if (nested) {
      signalPassFailure();
      return;
    }

    transfers = analyzeChannelTransfers(module);
    if (!checkUnplacedTransfers(module, transfers)) {
      signalPassFailure();
      return;
    }

    // 1st traversal: put the ops in their async form, with no dependencies.
    // The ops made async here are in `created`; an op already async in the
    // input is not.
    for (auto f : module.getOps<func::FuncOp>()) {
      f.walk([&](Operation *op) {
        if (air::isAsyncOp(op) || isa<air::WaitAllOp>(op)) {
          assignOpId(op);
          return; // Skip if is already async.
        }
        if (op->getParentOfType<linalg::LinalgOp>())
          return; // Skip if is inside a linalg.generic.
        if (op->getParentOfType<air::ExecuteOp>()) {
          // Already inside an async region. A transfer there would finish
          // after the execute that holds it.
          if (isa<air::DmaMemcpyNdOp, air::ChannelInterface>(op)) {
            op->emitOpError("inside an air.execute is not supported");
            signalPassFailure();
          }
          return;
        }

        if (isa<air::TokenAllocOp>(op))
          return; // Binds a buffer, takes no time: not an event.
        if (isa<air::TokenAcquireOp, air::TokenReleaseOp>(op))
          createAsyncTokenOp(rewriter, op);
        else if (isa<air::DmaMemcpyNdOp>(op))
          createAsyncDMA(rewriter, op);
        else if (isa<air::ChannelInterface>(op))
          createAsyncChannel(rewriter, op);
        else if (isa<linalg::LinalgOp, func::CallOp>(op)) {
          if (op->getNumResults())
            createAsyncExecute(rewriter, op,
                               op->getResults().front().getType());
          else
            createAsyncExecute(rewriter, op);
        } else if (auto hierarchy_op =
                       dyn_cast_if_present<air::HierarchyInterface>(op))
          createAsyncHierarchyImpls(rewriter, hierarchy_op);
        // Create async execute region for memref.alloc
        else if (auto memalloc_op = dyn_cast_if_present<memref::AllocOp>(op)) {
          // Alloc can be used to specify shapes for operations such
          // as reshape ops. If this alloc is used to specify shape of
          // a reshap op, ignore this operation.
          if (!alloc_for_reshape(memalloc_op->getOpResult(0)))
            createAsyncExecute(rewriter, op, memalloc_op.getMemref().getType());
        }

        // Create async execute region for an unknown op which has memref or
        // index-type operands
        else {
          bool isCandidateExecute = false;
          for (auto operand : op->getOperands()) {
            if (llvm::isa<BaseMemRefType>(operand.getType())) {
              isCandidateExecute = true;
            }
          }
          // If a memref store is storing to an alloca for shape,
          // it must not be executed.
          if (auto storeOp = dyn_cast_if_present<memref::StoreOp>(op))
            if (alloc_for_reshape(storeOp.getMemRef()))
              isCandidateExecute = false;
          // No air execute for expand, collapse and reshape ops
          if (isa_and_present<memref::ReshapeOp, memref::ExpandShapeOp,
                              memref::CollapseShapeOp>(op)) {
            isCandidateExecute = false;
          }
          // No air execute for loop ops
          if (isa<mlir::LoopLikeOpInterface>(op))
            isCandidateExecute = false;
          // No air execute for subview ops
          if (isa<mlir::OffsetSizeAndStrideOpInterface>(op))
            isCandidateExecute = false;
          // No air execute for memref.extract_strided_metadata and
          // memref.AssumeAlignmentOp ops.
          if (isa<memref::ExtractStridedMetadataOp, memref::AssumeAlignmentOp>(
                  op))
            isCandidateExecute = false;
          // No air execute for terminators
          if (op->mightHaveTrait<OpTrait::IsTerminator>()) {
            isCandidateExecute = false;
          }
          if (isCandidateExecute) {
            if (op->getNumResults())
              createAsyncExecute(rewriter, op,
                                 op->getResults().front().getType());
            else
              createAsyncExecute(rewriter, op);
          }
        }
      });
    }

    // The async endpoints are new ops: pair them again.
    {
      ChannelTransfers again = analyzeChannelTransfers(module);
      transfers.unordered = std::move(again.unordered);
      transfers.analysed = std::move(again.analysed);
    }

    // 2nd traversal: dependencies, in program order.
    AliasAnalysis &aliasAnalysis = getAnalysis<AliasAnalysis>();
    this->aliasAnalysis = &aliasAnalysis;
    bool failedAny = false;
    for (auto f : module.getOps<func::FuncOp>()) {
      if (f.isExternal())
        continue;
      if (!f.getBody().hasOneBlock()) {
        f.emitOpError("expects a single block");
        failedAny = true;
        continue;
      }
      rebuiltLoops.clear();
      tokenIds.clear();
      ancestors.clear();
      placeholders.clear();
      noAlias.clear();
      SmallVector<Node> nodes;
      if (failed(prepareLoopsAndBranches(f)) ||
          failed(processBlock(f.getBody().front(), EarlierNodes(), nodes))) {
        failedAny = true;
        continue;
      }
      hoistLoopDependencies();
      // Hoisting changed dependency lists.
      tokenIds.clear();
      ancestors.clear();
      pruneDependencies(f);
    }
    if (failedAny) {
      signalPassFailure();
      return;
    }

    // 3rd traversal: an op other than an air async op (index arithmetic, a
    // view, a loop's bound, a branch's condition, a yield) reading an
    // air.execute's result runs when the host reaches it, so it has to wait
    // for the execute: a blocking wait_all before the first such op in each
    // block, per execute.
    for (auto f : module.getOps<func::FuncOp>())
      waitForExecuteResultsInBareOps(f);
  }

private:
  void waitForExecuteResultsInBareOps(func::FuncOp f) {
    llvm::DenseMap<Block *, llvm::SmallPtrSet<Operation *, 4>> waited;
    SmallVector<std::pair<Operation *, air::ExecuteOp>> toWait;
    f.walk([&](Operation *op) {
      // An scf.for or scf.if with a token of its own still reads its bounds
      // or condition right away, and a yield its operands; only the air ops
      // wait on their dependencies first.
      if (isa<air::AsyncOpInterface>(op) ||
          op->getParentOfType<air::ExecuteOp>())
        return;
      // A counting token binds the buffer an execute allocates; it reads
      // none of it (D90).
      if (isa<air::TokenAllocOp>(op))
        return;
      for (Value v : op->getOperands()) {
        auto exec = v.getDefiningOp<air::ExecuteOp>();
        if (!exec || v == exec.getAsyncToken())
          continue;
        if (waited[op->getBlock()].insert(exec).second)
          toWait.push_back({op, exec});
      }
    });
    IRRewriter rewriter(f.getContext());
    for (auto [op, exec] : toWait) {
      rewriter.setInsertionPoint(op);
      air::WaitAllOp::create(rewriter, op->getLoc(), /*asyncToken=*/Type(),
                             ValueRange{exec.getAsyncToken()});
    }
  }

  ChannelTransfers transfers;
  uint64_t ExecuteOpID;
  uint64_t HierarchyOpID;
  uint64_t WaitAllOpID;
  uint64_t ChannelOpID;
  uint64_t DmaOpID;

  //===----------------------------------------------------------------------===//
  // Handling lingering reshape-related ops
  //===----------------------------------------------------------------------===//

  bool alloc_for_reshape(mlir::Value val) {
    for (auto user : val.getUsers()) {
      // If one of the user is a herd, segment or a launch op,
      // explore the hierarchy further.
      if (auto hier_op = dyn_cast_if_present<air::HierarchyInterface>(user)) {
        for (int i = 0, e = hier_op.getNumKernelOperands(); i < e; i++) {
          if (hier_op.getKernelOperand(i) == val) {
            if (alloc_for_reshape(hier_op.getKernelArgument(i)))
              return true;
          }
        }
      } else if (auto reshape = dyn_cast_if_present<memref::ReshapeOp>(user)) {
        if (reshape.getShape() == val)
          return true;
      }
    }
    return false;
  }

  //===----------------------------------------------------------------------===//
  // Creating async events
  //===----------------------------------------------------------------------===//

  // Create air execute op with async interface (no ssa result returned)
  air::ExecuteOp createAsyncExecute(RewriterBase &rewriter, Operation *op) {
    rewriter.setInsertionPoint(op);
    auto loc = op->getLoc();
    SmallVector<Value, 1> deps;
    air::ExecuteOp async_region;
    async_region = air::ExecuteOp::create(
        rewriter, loc, air::AsyncTokenType::get(op->getContext()), deps);
    assignOpId(async_region);

    // Insert op to the new async execute region's body.
    Block *async_region_bb = rewriter.createBlock(&async_region.getRegion());
    rewriter.setInsertionPointToStart(async_region_bb);

    // Handle cases when the operand(s) of the given op that is
    // reshape/expand/collapse ops.
    for (unsigned idx = 0; idx < op->getNumOperands(); idx++) {
      auto operand = op->getOperand(idx);
      auto alt_shape_op = operand.getDefiningOp();
      if (isa_and_present<memref::ReshapeOp, memref::ExpandShapeOp,
                          memref::CollapseShapeOp>(alt_shape_op)) {
        auto *cloned_op = rewriter.insert(alt_shape_op->clone());
        op->setOperand(idx, cloned_op->getResult(0));
        auto new_shape_val = alt_shape_op->getResult(0);
        if (new_shape_val.use_empty()) {
          // Erase this shape altering op
          alt_shape_op->erase();
        }
      }
    }

    rewriter.clone(*op);
    air::ExecuteTerminatorOp::create(rewriter, rewriter.getUnknownLoc());

    created.insert(async_region.getOperation());

    // Erase op
    if (eraseOpWithCheck(rewriter, op, "createAsyncExecute (no SSA return)")
            .failed()) {
      signalPassFailure();
    }

    return async_region;
  }

  // Create air execute op with async interface (with one ssa result returned)
  air::ExecuteOp createAsyncExecute(RewriterBase &rewriter, Operation *op,
                                    mlir::Type valueType) {
    rewriter.setInsertionPoint(op);
    auto loc = op->getLoc();
    SmallVector<Value, 1> deps;
    air::ExecuteOp async_region;
    async_region = air::ExecuteOp::create(
        rewriter, loc, air::AsyncTokenType::get(op->getContext()),
        op->getResults().getType(), deps);
    assignOpId(async_region);

    // Insert op to the new async execute region's body.
    Block *async_region_bb = rewriter.createBlock(&async_region.getRegion());
    rewriter.setInsertionPointToStart(async_region_bb);
    auto op_cloned = rewriter.clone(*op);
    air::ExecuteTerminatorOp::create(rewriter, rewriter.getUnknownLoc(),
                                     op_cloned->getResults());
    SmallVector<Value, 1> returnVals;
    for (auto val : async_region.getResults()) {
      returnVals.push_back(val);
    }
    op->replaceAllUsesWith(returnVals);

    created.insert(async_region.getOperation());

    // Erase op
    if (eraseOpWithCheck(rewriter, op, "createAsyncExecute (one SSA return)")
            .failed()) {
      signalPassFailure();
    }
    return async_region;
  }

  // Re-instantiate the dmamemcpy2d op with async interface
  void createAsyncDMA(RewriterBase &rewriter, Operation *op) {
    rewriter.setInsertionPoint(op);
    auto loc = op->getLoc();
    SmallVector<Value, 1> deps;
    auto dma_op = mlir::dyn_cast_if_present<air::DmaMemcpyNdOp>(op);
    air::DmaMemcpyNdOp new_dmaNd_op = air::DmaMemcpyNdOp::create(
        rewriter, loc, air::AsyncTokenType::get(dma_op->getContext()), deps,
        dma_op.getDstMemref(), dma_op.getMixedDstOffsets(),
        dma_op.getMixedDstSizes(), dma_op.getMixedDstStrides(),
        dma_op.getSrcMemref(), dma_op.getMixedSrcOffsets(),
        dma_op.getMixedSrcSizes(), dma_op.getMixedSrcStrides(),
        dma_op.getPadBeforeAttr(), dma_op.getPadAfterAttr());
    assignOpId(new_dmaNd_op);

    created.insert(new_dmaNd_op.getOperation());

    // Erase op
    if (eraseOpWithCheck(rewriter, op, "createAsyncDMA").failed()) {
      signalPassFailure();
    }
  }

  // An air.token.acquire or air.token.release, async (D90).
  void createAsyncTokenOp(RewriterBase &rewriter, Operation *op) {
    rewriter.setInsertionPoint(op);
    Type tokenType = air::AsyncTokenType::get(op->getContext());
    Operation *async;
    if (auto acquire = dyn_cast<air::TokenAcquireOp>(op))
      async = air::TokenAcquireOp::create(rewriter, op->getLoc(), tokenType,
                                          ValueRange{}, acquire.getToken(),
                                          acquire.getAmountAttr());
    else {
      auto release = cast<air::TokenReleaseOp>(op);
      async = air::TokenReleaseOp::create(rewriter, op->getLoc(), tokenType,
                                          ValueRange{}, release.getToken(),
                                          release.getAmountAttr());
    }
    created.insert(async);
    if (eraseOpWithCheck(rewriter, op, "createAsyncTokenOp").failed())
      signalPassFailure();
  }

  // Re-instantiate the channel op with async interface
  void createAsyncChannel(RewriterBase &rewriter, Operation *op) {
    rewriter.setInsertionPoint(op);
    auto loc = op->getLoc();
    SmallVector<Value, 1> deps;
    std::string event_name = "";
    if (auto channel_put_op = dyn_cast_if_present<air::ChannelPutOp>(op)) {
      air::ChannelPutOp new_channel_put_op = air::ChannelPutOp::create(
          rewriter, loc, air::AsyncTokenType::get(channel_put_op->getContext()),
          deps, channel_put_op.getChanName(), channel_put_op.getIndices(),
          channel_put_op.getSrc(), channel_put_op.getMixedSrcOffsets(),
          channel_put_op.getMixedSrcSizes(),
          channel_put_op.getMixedSrcStrides(),
          /*pad_before=*/nullptr, /*pad_after=*/nullptr);
      air::copyPaddingAttributes(channel_put_op, new_channel_put_op);
      // The optional `dest` operand is not part of the builder above, so it
      // has to be carried over by hand -- dropping it silently discards the
      // put's routing destination, and the packet header never gets written.
      if (Value dest = channel_put_op.getDest())
        new_channel_put_op.getDestMutable().assign(dest);
      assignOpId(new_channel_put_op);
      event_name = "Put";
      created.insert(new_channel_put_op.getOperation());
    } else if (auto channel_get_op =
                   dyn_cast_if_present<air::ChannelGetOp>(op)) {
      air::ChannelGetOp new_channel_get_op = air::ChannelGetOp::create(
          rewriter, loc, air::AsyncTokenType::get(channel_get_op->getContext()),
          deps, channel_get_op.getChanName(), channel_get_op.getIndices(),
          channel_get_op.getDst(), channel_get_op.getMixedDstOffsets(),
          channel_get_op.getMixedDstSizes(),
          channel_get_op.getMixedDstStrides(),
          /*pad_before=*/nullptr, /*pad_after=*/nullptr);
      air::copyPaddingAttributes(channel_get_op, new_channel_get_op);
      assignOpId(new_channel_get_op);
      event_name = "Get";
      created.insert(new_channel_get_op.getOperation());
    } else
      op->emitOpError("unknown air channel op");

    // Erase op
    if (eraseOpWithCheck(rewriter, op, "createAsyncChannel").failed()) {
      signalPassFailure();
    }
  }

  // Re-instantiate the hierarchy op with async interface
  air::HierarchyInterface
  createAsyncHierarchyImpls(RewriterBase &rewriter,
                            air::HierarchyInterface op) {
    rewriter.setInsertionPoint(op);
    SmallVector<Value, 1> deps;
    SmallVector<Value, 4> args;
    SmallVector<Value, 4> constants;
    for (unsigned i = 0; i < op.getNumKernelOperands(); i++) {
      auto v = op.getKernelOperand(i);
      if (isa_and_present<arith::ConstantOp>(v.getDefiningOp())) {
        constants.push_back(v);
        args.push_back(v);
      } else
        args.push_back(v);
    }
    Operation *new_op = nullptr;
    if (auto rank = dyn_cast_if_present<air::RankOp>(op.getOperation())) {
      auto new_rank =
          createAsyncHierarchyRank(rewriter, rank, deps, args, constants);
      new_op = new_rank.getOperation();
      created.insert(new_rank.getOperation());
    } else if (auto launch =
                   dyn_cast_if_present<air::LaunchOp>(op.getOperation())) {
      auto new_launch = createAsyncHierarchy<air::LaunchOp>(
          rewriter, launch, deps, args, constants);
      new_op = new_launch.getOperation();
      created.insert(new_launch.getOperation());
    } else if (auto segment =
                   dyn_cast_if_present<air::SegmentOp>(op.getOperation())) {
      auto new_segment = createAsyncHierarchy<air::SegmentOp>(
          rewriter, segment, deps, args, constants);
      new_op = new_segment.getOperation();
      created.insert(new_segment.getOperation());
    } else if (auto herd =
                   dyn_cast_if_present<air::HerdOp>(op.getOperation())) {
      auto new_herd = createAsyncHierarchy<air::HerdOp>(rewriter, herd, deps,
                                                        args, constants);
      new_op = new_herd.getOperation();
      created.insert(new_herd.getOperation());
    } else {
      op->emitOpError("unknown hierarchy operation");
    }
    auto new_hier = dyn_cast_if_present<air::HierarchyInterface>(new_op);

    // Erase op
    if (eraseOpWithCheck(rewriter, op, "createAsyncHierarchyImpls").failed()) {
      signalPassFailure();
    }
    return new_hier;
  }

  template <typename T>
  T createAsyncHierarchy(RewriterBase &rewriter, T op,
                         SmallVector<Value, 1> deps, SmallVector<Value, 4> args,
                         SmallVector<Value, 4> constants) {
    auto loc = op->getLoc();
    T new_op = T::create(rewriter, loc, deps, op.getSizeOperands(), args, true,
                         op->getAttrs());
    assignOpId(new_op);

    auto &bb = new_op.getBody().front();
    for (unsigned i = 0; i < op.getIds().size(); i++) {
      auto ivs = op.getIds()[i];
      ivs.replaceAllUsesWith(new_op.getIds()[i]);
    }
    for (unsigned i = 0; i < op.getSize().size(); i++) {
      auto s = op.getSize()[i];
      s.replaceAllUsesWith(new_op.getSize()[i]);
    }
    auto &body = op.getBody().front().getOperations();
    bb.getOperations().splice(bb.begin(), body, body.begin(), --body.end());
    rewriter.setInsertionPointToStart(&new_op.getRegion().front());
    for (auto c : constants) {
      replaceAllUsesInRegionWith(
          c, rewriter.clone(*c.getDefiningOp())->getResult(0),
          new_op.getRegion());
    }

    int i = 0;
    auto old_kernel_args = op.getKernelArguments();
    auto new_kernel_args = new_op.getKernelArguments();
    for (Value v : old_kernel_args)
      replaceAllUsesInRegionWith(v, new_kernel_args[i++], new_op.getRegion());

    return new_op;
  }

  // Specialized version for RankOp that threads the universe operand.
  air::RankOp createAsyncHierarchyRank(RewriterBase &rewriter, air::RankOp op,
                                       SmallVector<Value, 1> deps,
                                       SmallVector<Value, 4> args,
                                       SmallVector<Value, 4> constants) {
    auto loc = op->getLoc();
    air::RankOp new_op;
    if (op.getUniverse()) {
      new_op =
          air::RankOp::create(rewriter, loc, deps, op.getUniverse(),
                              op.getSizeOperands(), args, true, op->getAttrs());
    } else {
      new_op = air::RankOp::create(rewriter, loc, deps, op.getSizeOperands(),
                                   args, true, op->getAttrs());
    }
    assignOpId(new_op);

    auto &bb = new_op.getBody().front();
    for (unsigned i = 0; i < op.getIds().size(); i++) {
      auto ivs = op.getIds()[i];
      ivs.replaceAllUsesWith(new_op.getIds()[i]);
    }
    for (unsigned i = 0; i < op.getSize().size(); i++) {
      auto s = op.getSize()[i];
      s.replaceAllUsesWith(new_op.getSize()[i]);
    }
    auto &body = op.getBody().front().getOperations();
    bb.getOperations().splice(bb.begin(), body, body.begin(), --body.end());
    rewriter.setInsertionPointToStart(&new_op.getRegion().front());
    for (auto c : constants) {
      replaceAllUsesInRegionWith(
          c, rewriter.clone(*c.getDefiningOp())->getResult(0),
          new_op.getRegion());
    }

    int i = 0;
    auto old_kernel_args = op.getKernelArguments();
    auto new_kernel_args = new_op.getKernelArguments();
    for (Value v : old_kernel_args)
      replaceAllUsesInRegionWith(v, new_kernel_args[i++], new_op.getRegion());

    return new_op;
  }

  void assignOpId(Operation *op) {
    if (isa<air::ExecuteOp>(op))
      op->setAttr("id", mlir::IntegerAttr::get(
                            mlir::IntegerType::get(op->getContext(), 32),
                            ++ExecuteOpID));
    else if (isa<air::ChannelInterface>(op))
      op->setAttr("id", mlir::IntegerAttr::get(
                            mlir::IntegerType::get(op->getContext(), 32),
                            ++ChannelOpID));
    else if (isa<air::HierarchyInterface>(op))
      op->setAttr("id", mlir::IntegerAttr::get(
                            mlir::IntegerType::get(op->getContext(), 32),
                            ++HierarchyOpID));
    else if (isa<air::WaitAllOp>(op))
      op->setAttr("id", mlir::IntegerAttr::get(
                            mlir::IntegerType::get(op->getContext(), 32),
                            ++WaitAllOpID));
    else if (isa<air::DmaMemcpyNdOp>(op))
      op->setAttr("id",
                  mlir::IntegerAttr::get(
                      mlir::IntegerType::get(op->getContext(), 32), ++DmaOpID));
  }

  //===--------------------------------------------------------------------===//
  // Dependencies
  //===--------------------------------------------------------------------===//

  AliasAnalysis *aliasAnalysis = nullptr;
  // provenNoAlias for pairs of values asked about in the function being
  // processed, one pair per slot, chosen by hash: a pair replaces the one in
  // its slot. Adding dependencies does not change which memrefs may alias.
  struct NoAliasSlot {
    Value a, b;
    bool result = false;
  };
  SmallVector<NoAliasSlot> noAlias;
  // The ops this pass created, including the ones it rebuilt in their async
  // form.
  llvm::SmallPtrSet<Operation *, 32> created;
  // The loops rebuilt with a token, in the order they were rebuilt.
  SmallVector<Operation *> rebuiltLoops;
  // The scf.for loops around the block being processed, innermost last, up
  // to the hierarchy op or function holding it.
  SmallVector<Carried> carriedLoops;
  // The scf.for whose earlier iterations are compared, while comparing
  // across iterations.
  Operation *carriedLoop = nullptr;

  // An op that is async in the input.
  bool isInputAsync(Operation *op) {
    return air::isAsyncOp(op) && !created.contains(op);
  }

  air::WaitAllOp createWaitAll(OpBuilder &builder, Location loc,
                               ValueRange deps) {
    auto wa = air::WaitAllOp::create(
        builder, loc, air::AsyncTokenType::get(builder.getContext()), deps);
    wa->setAttr("id", builder.getI32IntegerAttr(++WaitAllOpID));
    created.insert(wa);
    return wa;
  }

  // Collects the accesses of `op` and of the ops nested in it.
  void collectAccesses(Operation *op, SmallVectorImpl<Access> &out) {
    size_t first = out.size();
    collectOwnAndNestedAccesses(op, out);
    if (isInputAsync(op))
      for (Access &access : llvm::drop_begin(out, first))
        access.fromAsyncOp = true;
  }
  void collectOwnAndNestedAccesses(Operation *op,
                                   SmallVectorImpl<Access> &out) {
    if (auto chan = dyn_cast<air::ChannelInterface>(op)) {
      bool isGet = isa<air::ChannelGetOp>(op);
      appendPatternAccess(chan.getMemref(), /*writes=*/isGet,
                          chan.getMixedOffsets(), chan.getMixedSizes(),
                          chan.getMixedStrides(), op, out);
      Access subChannel;
      subChannel.writes = true;
      subChannel.endpoint = op;
      subChannel.onChannel = true;
      out.push_back(subChannel);
      return;
    }
    if (auto memcpy = dyn_cast<air::MemcpyInterface>(op)) {
      if (memcpy.getSrcMemref())
        appendPatternAccess(memcpy.getSrcMemref(), /*writes=*/false,
                            memcpy.getMixedSrcOffsets(),
                            memcpy.getMixedSrcSizes(),
                            memcpy.getMixedSrcStrides(), nullptr, out);
      if (memcpy.getDstMemref())
        appendPatternAccess(memcpy.getDstMemref(), /*writes=*/true,
                            memcpy.getMixedDstOffsets(),
                            memcpy.getMixedDstSizes(),
                            memcpy.getMixedDstStrides(), nullptr, out);
      return;
    }
    // A hierarchy op accesses its memref operands as its body does; its
    // body is ordered on its own.
    if (auto hier = dyn_cast<air::HierarchyInterface>(op)) {
      for (unsigned i = 0; i < hier.getNumKernelOperands(); i++) {
        Value operand = hier.getKernelOperand(i);
        if (!isa<BaseMemRefType>(operand.getType()))
          continue;
        air::HierarchyArgAccess access =
            air::getHierarchyArgAccess(hier.getKernelArgument(i));
        if (access == air::HierarchyArgAccess::None)
          continue;
        out.push_back(
            Access{operand, access == air::HierarchyArgAccess::Write});
      }
      return;
    }
    if (auto exec = dyn_cast<air::ExecuteOp>(op)) {
      for (Operation &inner : exec.getRegion().front().without_terminator())
        appendOpAccesses(&inner, out);
      return;
    }
    if (isa<air::WaitAllOp>(op))
      return;
    // An acquire or release of a counting token orders everything before it
    // against everything after it (D90): it conflicts with every access.
    if (isa<air::TokenAcquireOp, air::TokenReleaseOp>(op)) {
      out.push_back(Access{Value(), /*writes=*/true});
      return;
    }
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (Operation &inner : block)
          collectAccesses(&inner, out);
  }
  SmallVector<Access> getAccesses(Operation *op) {
    SmallVector<Access> out;
    collectAccesses(op, out);
    return out;
  }

  // `y - x`, if it is a known constant. Across iterations, only for values
  // that do not change from one iteration of `carriedLoop` to the next.
  std::optional<int64_t> constantDelta(OpFoldResult x, OpFoldResult y,
                                       bool sameIteration) {
    std::optional<int64_t> cx = getConstantIntValue(x);
    std::optional<int64_t> cy = getConstantIntValue(y);
    if (cx && cy)
      return *cy - *cx;
    auto vx = dyn_cast<Value>(x), vy = dyn_cast<Value>(y);
    if (!vx || !vy || !vx.getType().isIndex() || !vy.getType().isIndex())
      return std::nullopt;
    if (!sameIteration && carriedLoop &&
        (!isLoopInvariant(vx, carriedLoop) ||
         !isLoopInvariant(vy, carriedLoop)))
      return std::nullopt;
    FailureOr<int64_t> delta =
        ValueBoundsConstraintSet::computeConstantDelta(vy, vx);
    if (failed(delta))
      return std::nullopt;
    return *delta;
  }

  // Whether two access patterns on one buffer may touch a common element.
  bool patternsMayOverlap(const Pattern &a, const Pattern &b,
                          bool sameIteration) {
    if (a.offsets.empty() || b.offsets.empty())
      return true;
    // Patterns with the same constant strides and constant sizes, whose
    // offsets differ by constants: compare one with the other moved by the
    // differences.
    unsigned rank = a.offsets.size();
    if (b.offsets.size() == rank && a.sizes.size() == rank &&
        b.sizes.size() == rank && a.strides.size() == rank &&
        b.strides.size() == rank) {
      Builder b0(&getContext());
      SmallVector<OpFoldResult> zeros, deltas;
      bool translated = true;
      for (unsigned d = 0; d < rank && translated; ++d) {
        std::optional<int64_t> sa = getConstantIntValue(a.strides[d]);
        std::optional<int64_t> sb = getConstantIntValue(b.strides[d]);
        std::optional<int64_t> delta =
            constantDelta(a.offsets[d], b.offsets[d], sameIteration);
        if (!sa || !sb || *sa != *sb || !getConstantIntValue(a.sizes[d]) ||
            !getConstantIntValue(b.sizes[d]) || !delta) {
          translated = false;
          break;
        }
        zeros.push_back(b0.getIndexAttr(0));
        deltas.push_back(b0.getIndexAttr(*delta));
      }
      if (translated)
        return air::accessesIntersect(zeros, a.sizes, a.strides, deltas,
                                      b.sizes, b.strides)
            .value_or(true);
    }
    // Ranges over all the values the offsets take.
    return air::accessesIntersect(a.offsets, a.sizes, a.strides, b.offsets,
                                  b.sizes, b.strides)
        .value_or(true);
  }

  // Whether `a` and `b` are proven not to alias: by alias analysis, or as two
  // different arguments of a function (MLIR-AIR's assumption).
  bool provenNoAlias(Value a, Value b) {
    if (noAlias.empty())
      noAlias.resize(1u << 16);
    NoAliasSlot &slot = noAlias[llvm::hash_combine(a.getAsOpaquePointer(),
                                                   b.getAsOpaquePointer()) &
                                (noAlias.size() - 1)];
    if (slot.a == a && slot.b == b)
      return slot.result;
    bool result = [&] {
      if (aliasAnalysis->alias(a, b).isNo())
        return true;
      Value ra = air::resolveBufferRoot(a), rb = air::resolveBufferRoot(b);
      auto isFuncArg = [](Value v) {
        auto arg = dyn_cast<BlockArgument>(v);
        return arg && isa<func::FuncOp>(arg.getOwner()->getParentOp());
      };
      return ra != rb && isFuncArg(ra) && isFuncArg(rb);
    }();
    slot = NoAliasSlot{a, b, result};
    return result;
  }

  bool mayOverlap(const Access &a, const Access &b, bool sameIteration) {
    if (a.value == b.value)
      return patternsMayOverlap(Pattern{a.offsets, a.sizes, a.strides},
                                Pattern{b.offsets, b.sizes, b.strides},
                                sameIteration);
    if (provenNoAlias(a.value, b.value))
      return false;
    Value root = getRoot(a.value);
    if (root != getRoot(b.value))
      return true;
    Builder builder(&getContext());
    std::optional<Pattern> pa = getPatternOnRoot(a, root, builder);
    std::optional<Pattern> pb = getPatternOnRoot(b, root, builder);
    if (pa && pb)
      return patternsMayOverlap(*pa, *pb, sameIteration);
    // Two subviews of the same source in the same iteration: compare their
    // slices symbolically.
    auto subviewA = a.value.getDefiningOp<memref::SubViewOp>();
    auto subviewB = b.value.getDefiningOp<memref::SubViewOp>();
    if (sameIteration && a.offsets.empty() && b.offsets.empty() && subviewA &&
        subviewB && subviewA.getSource() == subviewB.getSource()) {
      FailureOr<bool> overlapping =
          ValueBoundsConstraintSet::areOverlappingSlices(
              &getContext(), HyperrectangularSlice(subviewA),
              HyperrectangularSlice(subviewB));
      if (succeeded(overlapping) && !*overlapping)
        return false;
    }
    return true;
  }

  bool conflict(const Access &a, const Access &b, bool sameIteration) {
    // Two endpoints in the same direction that may be on the same
    // sub-channel. The sub-channel access conflicts with nothing else.
    if (a.onChannel || b.onChannel) {
      if (!a.onChannel || !b.onChannel)
        return false;
      auto ca = cast<air::ChannelInterface>(a.endpoint);
      auto cb = cast<air::ChannelInterface>(b.endpoint);
      if (ca.getChanName() != cb.getChanName() ||
          isa<air::ChannelPutOp>(a.endpoint) !=
              isa<air::ChannelPutOp>(b.endpoint))
        return false;
      return !provenDifferentSubChannels(ca, cb,
                                         sameIteration ? nullptr : carriedLoop);
    }
    if (!a.writes && !b.writes)
      return false;
    if (!a.value || !b.value)
      return true;
    if (!mayOverlap(a, b, sameIteration))
      return false;
    // A put and a get that are the two ends of one transfer: the transfer
    // orders their accesses element by element (ChannelTransfers).
    if (a.endpoint && b.endpoint &&
        (transfers.unordered.contains({a.endpoint, b.endpoint}) ||
         transfers.unordered.contains({b.endpoint, a.endpoint})))
      return false;
    return true;
  }

  bool conflict(ArrayRef<Access> a, ArrayRef<Access> b, bool sameIteration) {
    for (const Access &x : a)
      for (const Access &y : b)
        if (conflict(x, y, sameIteration))
          return true;
    return false;
  }

  // The tokens of the nodes in `earlier`, and of the earlier iterations of the
  // enclosing loops, that `accesses` conflict with. For an op async in the
  // input (`async`), the accesses of other ops async in the input do not
  // count: two async ops are ordered only by the tokens the input gives them.
  void collectConflictDeps(const EarlierNodes &earlier,
                           ArrayRef<Access> accesses, SetVector<Value> &deps,
                           bool async) {
    if (accesses.empty())
      return;
    auto conflicts = [&](ArrayRef<Access> others, bool sameIteration) {
      return llvm::any_of(others, [&](const Access &other) {
        if (async && other.fromAsyncOp)
          return false;
        return llvm::any_of(accesses, [&](const Access &access) {
          return conflict(other, access, sameIteration);
        });
      });
    };
    earlier.forEach([&](const Node &node) {
      if (node.token && conflicts(node.accesses, /*sameIteration=*/true))
        deps.insert(node.token);
    });
    for (const Carried &c : carriedLoops) {
      carriedLoop = c.loop;
      if (conflicts(c.accesses, /*sameIteration=*/false))
        deps.insert(c.token);
      carriedLoop = nullptr;
    }
  }

  // An air.execute's results have one location for all the iterations of the
  // loops around it: it waits for the earlier iterations, which may still read
  // them.
  void addResultLifetimeDeps(Operation *op, SetVector<Value> &deps) {
    if (!isa<air::ExecuteOp>(op) || op->getNumResults() < 2 ||
        isAllocExecute(op))
      return;
    for (const Carried &c : carriedLoops)
      deps.insert(c.token);
  }

  // The tokens of the air.execute ops whose results `op` uses, directly or
  // through ops that are not async (index arithmetic, views). For an op async
  // in the input (`async`), not those of air.execute ops async in the input.
  void collectDataDeps(Operation *op, SetVector<Value> &deps, bool async) {
    llvm::SetVector<Value> used;
    if (auto exec = dyn_cast<air::ExecuteOp>(op))
      getUsedValuesDefinedAbove(exec.getRegion(), used);
    else
      used.insert(op->operand_begin(), op->operand_end());
    llvm::SmallPtrSet<Value, 8> seen;
    SmallVector<Value> work(used.begin(), used.end());
    while (!work.empty()) {
      Value v = work.pop_back_val();
      if (isa<air::AsyncTokenType>(v.getType()) || !seen.insert(v).second)
        continue;
      Operation *def = v.getDefiningOp();
      if (!def)
        continue;
      if (auto exec = dyn_cast<air::ExecuteOp>(def)) {
        if (!async || !isInputAsync(exec))
          deps.insert(exec.getAsyncToken());
        continue;
      }
      if (air::isAsyncOp(def) || def->getNumRegions())
        continue;
      llvm::append_range(work, def->getOperands());
    }
  }

  // For each token looked up, the tokens it waits for through the dependencies
  // of the ops producing it, as bits indexed by `tokenIds`. An entry stays
  // valid as long as no dependency list it was computed from changes: the
  // dependencies of an op are set before its token is first looked up, and
  // the maps are cleared after the loop dependencies are moved.
  llvm::DenseMap<Value, unsigned> tokenIds;
  llvm::DenseMap<Value, llvm::BitVector> ancestors;

  unsigned getTokenId(Value v) {
    return tokenIds.try_emplace(v, tokenIds.size()).first->second;
  }

  // The tokens `v` waits for directly. For a token of an async op or a loop,
  // `v` waits for each of them (`intersect` false); for a branch result, one
  // per region, and `v` waits only for what all of them wait for.
  void getWaitedOperands(Value v, SmallVectorImpl<Value> &operands,
                         bool &intersect) {
    intersect = false;
    Operation *def = v.getDefiningOp();
    if (auto async = dyn_cast_if_present<air::AsyncOpInterface>(def)) {
      llvm::append_range(operands, async.getAsyncDependencies());
    } else if (auto forOp = dyn_cast_if_present<scf::ForOp>(def);
               forOp && created.contains(forOp)) {
      // A loop this pass rebuilt yields a token that waits for its carried
      // token, so for its initial one. A loop from the input may not.
      operands.push_back(
          forOp.getInitArgs()[cast<OpResult>(v).getResultNumber()]);
    } else if (auto par = dyn_cast_if_present<scf::ParallelOp>(def)) {
      operands.push_back(
          par.getInitVals()[cast<OpResult>(v).getResultNumber()]);
    } else if (def && isBranch(def)) {
      intersect = true;
      unsigned k = cast<OpResult>(v).getResultNumber();
      for (Region &r : def->getRegions()) {
        if (r.empty()) {
          operands.clear();
          return;
        }
        operands.push_back(r.front().getTerminator()->getOperand(k));
      }
    }
  }

  // The tokens `v` waits for, not including itself.
  const llvm::BitVector &getAncestors(Value v) {
    if (auto it = ancestors.find(v); it != ancestors.end())
      return it->second;
    // Post-order over the operands, without recursion: chains of dependencies
    // can be long.
    SmallVector<Value> stack = {v};
    while (!stack.empty()) {
      Value top = stack.back();
      if (ancestors.contains(top)) {
        stack.pop_back();
        continue;
      }
      SmallVector<Value> operands;
      bool intersect;
      getWaitedOperands(top, operands, intersect);
      bool ready = true;
      for (Value operand : operands)
        if (!ancestors.contains(operand)) {
          stack.push_back(operand);
          ready = false;
        }
      if (!ready)
        continue;
      stack.pop_back();
      llvm::BitVector result;
      for (auto [i, operand] : llvm::enumerate(operands)) {
        unsigned id = getTokenId(operand);
        if (i == 0 || !intersect) {
          result |= ancestors.find(operand)->second;
          if (result.size() <= id)
            result.resize(id + 1);
          result.set(id);
          continue;
        }
        llvm::BitVector closure = ancestors.find(operand)->second;
        if (closure.size() <= id)
          closure.resize(id + 1);
        closure.set(id);
        if (result.size() < closure.size())
          result.resize(closure.size());
        else if (closure.size() < result.size())
          closure.resize(result.size());
        result &= closure;
      }
      ancestors[top] = std::move(result);
    }
    return ancestors.find(v)->second;
  }

  // Drops the tokens another one of `tokens` waits for. No token waits for
  // itself, so these are the tokens any of `tokens` waits for.
  SmallVector<Value> pruneTokens(ArrayRef<Value> tokens) {
    SetVector<Value> unique(tokens.begin(), tokens.end());
    if (unique.size() < 2)
      return SmallVector<Value>(unique.getArrayRef());
    llvm::BitVector waited;
    for (Value t : unique)
      waited |= getAncestors(t);
    SmallVector<Value> kept;
    for (Value t : unique) {
      auto it = tokenIds.find(t);
      if (it == tokenIds.end() || it->second >= waited.size() ||
          !waited.test(it->second))
        kept.push_back(t);
    }
    return kept;
  }

  void addDeps(Operation *op, const SetVector<Value> &deps) {
    auto async = cast<air::AsyncOpInterface>(op);
    SmallVector<Value> all(async.getAsyncDependencies());
    llvm::append_range(all, deps);
    // The new dependencies go first, the carried tokens before the others,
    // each group in the order found.
    SmallVector<Value> added;
    for (Value dep : pruneTokens(all))
      if (!llvm::is_contained(async.getAsyncDependencies(), dep))
        added.push_back(dep);
    std::stable_partition(added.begin(), added.end(),
                          [](Value v) { return isa<BlockArgument>(v); });
    // Each token goes first, so the last one is added first.
    std::reverse(added.begin(), added.end());
    air::addAsyncDependencies(op, added);
  }

  // An air.wait_all that fires once all `tokens` have, for a loop or branch to
  // yield. Later passes expect a loop to yield an air.wait_all, even of one
  // token.
  Value join(OpBuilder &builder, Location loc, ArrayRef<Value> tokens) {
    return createWaitAll(builder, loc, pruneTokens(tokens)).getAsyncToken();
  }

  // The tokens of `nodes` that the token of the loop or branch holding them
  // covers: not the allocations, and in an scf.for not the frees of buffers
  // allocated in its body (no later iteration and nothing after the loop
  // accesses them), which are replaced by what they wait for.
  SmallVector<Value> getCoveredTokens(ArrayRef<Node> nodes,
                                      scf::ForOp loop = nullptr) {
    SmallVector<Value> tokens;
    for (const Node &node : nodes) {
      if (!node.token)
        continue;
      Operation *def = node.token.getDefiningOp();
      if (isAllocExecute(def))
        continue;
      if (auto dealloc = getDeallocInExecute(def); dealloc && loop) {
        Operation *buffer = dealloc.getMemref().getDefiningOp();
        if (buffer && loop->isProperAncestor(buffer)) {
          llvm::append_range(tokens,
                             cast<air::ExecuteOp>(def).getAsyncDependencies());
          continue;
        }
      }
      tokens.push_back(node.token);
    }
    return tokens;
  }

  // Whether `op` holds an op that this pass made async.
  bool holdsCreated(Operation *op) {
    return op
        ->walk([&](Operation *inner) {
          return inner != op && created.contains(inner)
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        })
        .wasInterrupted();
  }
  // Whether `op` holds an async op that the token of a loop or branch around
  // it has to cover: not only allocations.
  bool holdsCoveredOp(Operation *op) {
    return op
        ->walk([&](Operation *inner) {
          return inner != op && air::isAsyncOp(inner) && !isAllocExecute(inner)
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        })
        .wasInterrupted();
  }

  // Processes the ops of `block` in program order. `visible` holds the nodes
  // before the block whose tokens can be used in it; the nodes of the block
  // are appended to `local`.
  LogicalResult processBlock(Block &block, const EarlierNodes &visible,
                             SmallVectorImpl<Node> &local) {
    SmallVector<Operation *> ops;
    for (Operation &op : block.without_terminator())
      ops.push_back(&op);

    for (Operation *op : ops) {
      EarlierNodes earlier{&visible, local};

      if (auto hier = dyn_cast<air::HierarchyInterface>(op)) {
        if (failed(processHierarchy(hier, earlier, local)))
          return failure();
        continue;
      }
      if (isInputAsync(op)) {
        if (failed(processInputAsync(op, earlier, local)))
          return failure();
        continue;
      }
      if (placeholders.contains(op))
        continue;
      if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        if (failed(created.contains(op) ? processFor(forOp, earlier, local)
                                        : processUncovered(op, earlier)))
          return failure();
        continue;
      }
      if (auto par = dyn_cast<scf::ParallelOp>(op)) {
        if (failed(created.contains(op) ? processParallel(par, earlier, local)
                                        : processUncovered(op, earlier)))
          return failure();
        continue;
      }
      if (isBranch(op)) {
        if (failed(created.contains(op) ? processBranch(op, earlier, local)
                                        : processUncovered(op, earlier)))
          return failure();
        continue;
      }
      if (created.contains(op)) {
        SmallVector<Access> accesses = getAccesses(op);
        SetVector<Value> deps;
        collectConflictDeps(earlier, accesses, deps, /*async=*/false);
        collectDataDeps(op, deps, /*async=*/false);
        addResultLifetimeDeps(op, deps);
        addDeps(op, deps);
        local.push_back(Node{air::getAsyncTokenFromOp(op), accesses});
        continue;
      }
      if (op->getNumRegions() && holdsCreated(op))
        return emitUnsupported(op);
    }
    return success();
  }

  LogicalResult emitUnsupported(Operation *op) {
    if (isa<RegionBranchOpInterface>(op))
      return op->emitOpError("unknown RegionBranchOpInterface op type. "
                             "Currently supports scf.if / affine.if / "
                             "scf.index_switch.");
    return op->emitOpError(
        "holds async operations, and is not supported by air-dependency");
  }

  // A loop or branch whose body holds only allocations: it stays synchronous,
  // and its body is ordered against the ops before it.
  LogicalResult processUncovered(Operation *op, const EarlierNodes &earlier) {
    for (Region &region : op->getRegions())
      for (Block &block : region) {
        SmallVector<Node> nodes;
        if (failed(processBlock(block, earlier, nodes)))
          return failure();
      }
    return success();
  }

  // An op async in the input keeps its dependencies, and is ordered against
  // the ops the pass makes async: it depends on the earlier ones it conflicts
  // with, and the later ones that conflict with it depend on it. A loop or
  // branch async in the input must cover the work inside it.
  LogicalResult processInputAsync(Operation *op, const EarlierNodes &earlier,
                                  SmallVectorImpl<Node> &local) {
    Value token = air::getAsyncTokenFromOp(op);
    if (isa<scf::ForOp, scf::ParallelOp>(op) || isBranch(op)) {
      if (failed(adoptAsyncOp(op, isBranch(op)
                                      ? "already yields an async token"
                                      : "already carries an async token")))
        return failure();
      for (Region &region : op->getRegions())
        for (Block &block : region) {
          SmallVector<Node> nodes;
          if (failed(processBlock(block, earlier, nodes)))
            return failure();
        }
      local.push_back(Node{token, getAccesses(op)});
      return success();
    }
    if (isa<air::AsyncOpInterface>(op)) {
      SmallVector<Access> accesses = getAccesses(op);
      SetVector<Value> deps;
      collectConflictDeps(earlier, accesses, deps, /*async=*/true);
      collectDataDeps(op, deps, /*async=*/true);
      addResultLifetimeDeps(op, deps);
      addDeps(op, deps);
      local.push_back(Node{token, accesses});
      return success();
    }
    if (op->getNumRegions() && holdsCreated(op))
      return emitUnsupported(op);
    return success();
  }

  LogicalResult processHierarchy(air::HierarchyInterface hier,
                                 const EarlierNodes &earlier,
                                 SmallVectorImpl<Node> &local) {
    Operation *op = hier.getOperation();
    SmallVector<Access> accesses = getAccesses(op);
    if (air::getAsyncTokenFromOp(op)) {
      SetVector<Value> deps;
      collectConflictDeps(earlier, accesses, deps, isInputAsync(op));
      collectDataDeps(op, deps, isInputAsync(op));
      addDeps(op, deps);
    }
    // The body is isolated from above: it is ordered on its own.
    SmallVector<Carried> outer = std::move(carriedLoops);
    carriedLoops.clear();
    SmallVector<Node> nodes;
    LogicalResult result =
        processBlock(hier.getBody().front(), EarlierNodes(), nodes);
    carriedLoops = std::move(outer);
    if (failed(result))
      return failure();
    if (Value token = air::getAsyncTokenFromOp(op))
      local.push_back(Node{token, accesses});
    return success();
  }

  //===--------------------------------------------------------------------===//
  // Loops and branches in the async form
  //===--------------------------------------------------------------------===//

  // The air.wait_all ops processBlock does not order: the initial tokens of
  // the loops put in the async form, and the tokens standing in a branch
  // region's terminator until the region is processed (one that is left is a
  // token that has fired).
  llvm::SmallPtrSet<Operation *, 8> placeholders;

  // Puts the loops and branches of `f` that hold async ops into their async
  // form, innermost first, with tokens processBlock fills in: an scf.for
  // carries a token through a new iter_arg (yielded as it is), an
  // scf.parallel reduces one (its initial token), a branch yields one (a
  // placeholder). Done before any access is collected, so the accesses name
  // the values of the final loops.
  LogicalResult prepareLoopsAndBranches(func::FuncOp f) {
    SmallVector<Operation *> ops;
    f.walk([&](Operation *op) {
      if ((isa<scf::ForOp, scf::ParallelOp>(op) || isBranch(op)) &&
          !op->getParentOfType<air::ExecuteOp>())
        ops.push_back(op);
    });
    for (Operation *op : ops) {
      if (isInputAsync(op) || !holdsCoveredOp(op))
        continue;
      if (auto forOp = dyn_cast<scf::ForOp>(op))
        prepareFor(forOp);
      else if (auto par = dyn_cast<scf::ParallelOp>(op)) {
        if (par.getNumReductions() != 0)
          return par->emitOpError("currently only supporting input "
                                  "scf::ParallelOp with no reductions");
        prepareParallel(par);
      } else
        prepareBranch(op);
    }
    return success();
  }

  void prepareFor(scf::ForOp loop_op) {
    OpBuilder builder(loop_op);
    air::WaitAllOp initOp = createWaitAll(builder, loop_op.getLoc(), {});
    placeholders.insert(initOp);
    Value init = initOp.getAsyncToken();
    SmallVector<Value> all_init_args(loop_op.getInitArgs());
    all_init_args.push_back(init);
    scf::ForOp new_loop_op = scf::ForOp::create(
        builder, loop_op.getLoc(), loop_op.getLowerBound(),
        loop_op.getUpperBound(), loop_op.getStep(), all_init_args,
        /*bodyBuilder=*/nullptr, loop_op.getUnsignedCmp());
    new_loop_op->setDiscardableAttrs(loop_op->getDiscardableAttrDictionary());

    // Splice the operations inside loop op INCLUDING the terminator
    auto &bb = new_loop_op.getBody()->getOperations();
    auto &body = loop_op.getBody()->getOperations();
    bb.splice(bb.begin(), body, body.begin(), body.end());

    loop_op.getInductionVar().replaceAllUsesWith(new_loop_op.getInductionVar());
    for (unsigned i = 0; i < loop_op.getRegionIterArgs().size(); i++)
      loop_op.getRegionIterArgs()[i].replaceAllUsesWith(
          new_loop_op.getRegionIterArgs()[i]);
    for (unsigned i = 0; i < loop_op.getNumResults(); i++)
      loop_op.getResult(i).replaceAllUsesWith(new_loop_op.getResult(i));
    loop_op.erase();

    Operation *yield = new_loop_op.getBody()->getTerminator();
    yield->insertOperands(yield->getNumOperands(),
                          new_loop_op.getRegionIterArgs().back());
    created.insert(new_loop_op);
  }

  void prepareParallel(scf::ParallelOp par) {
    Location loc = par.getLoc();
    OpBuilder builder(par);
    air::WaitAllOp initOp = createWaitAll(builder, loc, {});
    placeholders.insert(initOp);
    Value init = initOp.getAsyncToken();
    scf::ParallelOp newPar =
        scf::ParallelOp::create(builder, loc, par.getLowerBound(),
                                par.getUpperBound(), par.getStep(), init);
    for (StringRef name :
         {SymbolTable::getSymbolAttrName(), StringRef("loop_annotation"),
          StringRef("air.disable_ping_pong")})
      if (Attribute attr = par->getAttr(name))
        newPar->setAttr(name, attr);
    Block *body = newPar.getBody();
    while (!body->empty())
      body->back().erase();
    body->getOperations().splice(body->end(), par.getBody()->getOperations());
    for (auto [from, to] :
         llvm::zip(par.getInductionVars(), newPar.getInductionVars()))
      from.replaceAllUsesWith(to);
    par.erase();
    body->getTerminator()->erase();
    builder.setInsertionPointToEnd(body);
    air::createSCFReduceForAsyncSCFParallel(builder, loc, init,
                                            builder.getContext());
    created.insert(newPar);
  }

  void prepareBranch(Operation *op) {
    Location loc = op->getLoc();
    Operation *someTerminator = nullptr;
    for (Region &region : op->getRegions())
      if (!region.empty())
        someTerminator = region.front().getTerminator();

    // Rebuild the op with an additional token result; an empty region gets a
    // block of its own.
    OpBuilder builder(op);
    SmallVector<Type> types(op->getResultTypes());
    types.push_back(air::AsyncTokenType::get(op->getContext()));
    OperationState state(loc, op->getName());
    state.addOperands(op->getOperands());
    state.addTypes(types);
    state.addAttributes(op->getDiscardableAttrDictionary().getValue());
    state.propertiesAttr = op->getPropertiesAsAttribute();
    for (unsigned i = 0, e = op->getNumRegions(); i < e; ++i)
      state.addRegion();
    Operation *newOp = builder.create(state);
    for (auto [from, to] : llvm::zip(op->getRegions(), newOp->getRegions())) {
      to.takeBody(from);
      if (to.empty()) {
        Block *block = new Block();
        to.push_back(block);
        OpBuilder b = OpBuilder::atBlockEnd(block);
        OperationState yield(loc, someTerminator->getName());
        b.create(yield);
      }
      Operation *terminator = to.front().getTerminator();
      builder.setInsertionPoint(terminator);
      air::WaitAllOp placeholder = createWaitAll(builder, loc, {});
      placeholders.insert(placeholder);
      terminator->insertOperands(terminator->getNumOperands(),
                                 placeholder.getAsyncToken());
    }
    for (auto [from, to] : llvm::zip(op->getResults(), newOp->getResults()))
      from.replaceAllUsesWith(to);
    op->erase();
    created.insert(newOp);
  }

  LogicalResult processFor(scf::ForOp newFor, const EarlierNodes &earlier,
                           SmallVectorImpl<Node> &local) {
    Location loc = newFor.getLoc();
    SmallVector<Access> bodyAccesses = getAccesses(newFor);
    rebuiltLoops.push_back(newFor);
    Value carried = newFor.getRegionIterArgs().back();

    // The iter_arg carries a token that covers the earlier iterations.
    SmallVector<Node> bodyNodes;
    carriedLoops.push_back(Carried{newFor, carried, bodyAccesses});
    LogicalResult result = processBlock(*newFor.getBody(), earlier, bodyNodes);
    carriedLoops.pop_back();
    if (failed(result))
      return failure();

    // Yield a token covering this and the earlier iterations.
    SmallVector<Value> tokens = {carried};
    llvm::append_range(tokens, getCoveredTokens(bodyNodes, newFor));
    Operation *yield = newFor.getBody()->getTerminator();
    OpBuilder builder(yield);
    yield->setOperand(yield->getNumOperands() - 1, join(builder, loc, tokens));

    local.push_back(Node{newFor.getResults().back(), bodyAccesses});
    return success();
  }

  LogicalResult processParallel(scf::ParallelOp newPar,
                                const EarlierNodes &earlier,
                                SmallVectorImpl<Node> &local) {
    Location loc = newPar.getLoc();
    SmallVector<Access> bodyAccesses = getAccesses(newPar);
    rebuiltLoops.push_back(newPar);

    // Iterations are not ordered with each other: no loop-carried
    // dependencies.
    SmallVector<Node> bodyNodes;
    if (failed(processBlock(*newPar.getBody(), earlier, bodyNodes)))
      return failure();

    Operation *reduce = newPar.getBody()->getTerminator();
    OpBuilder builder(reduce);
    SmallVector<Value> tokens = getCoveredTokens(bodyNodes);
    reduce->setOperand(0, join(builder, loc, tokens));

    local.push_back(Node{newPar.getResult(0), bodyAccesses});
    return success();
  }

  LogicalResult processBranch(Operation *newOp, const EarlierNodes &earlier,
                              SmallVectorImpl<Node> &local) {
    Location loc = newOp->getLoc();
    SmallVector<Access> accesses = getAccesses(newOp);

    // Each region: its ops depend directly on the ops before the branch they
    // conflict with, and it yields a token covering them.
    for (Region &region : newOp->getRegions()) {
      Block &block = region.front();
      SmallVector<Node> nodes;
      if (failed(processBlock(block, earlier, nodes)))
        return failure();
      Operation *terminator = block.getTerminator();
      SmallVector<Value> tokens = getCoveredTokens(nodes);
      if (tokens.empty())
        continue; // The placeholder stays: a token that has fired.
      OpOperand &yielded =
          terminator->getOpOperand(terminator->getNumOperands() - 1);
      Operation *placeholder = yielded.get().getDefiningOp();
      OpBuilder builder(terminator);
      yielded.set(join(builder, loc, tokens));
      placeholders.erase(placeholder);
      placeholder->erase();
    }
    local.push_back(Node{newOp->getResults().back(), accesses});
    return success();
  }

  // In each loop rebuilt with a token, the dependencies of its body on
  // tokens from outside the loop go through the loop's initial token
  // instead: the ops depend on the carried token (scf.for) or the initial
  // token (scf.parallel), which waits for them. Later loop transformations
  // expect this form. Innermost loops first.
  void hoistLoopDependencies() {
    for (Operation *loop : llvm::reverse(rebuiltLoops)) {
      Value carried, init;
      if (auto forOp = dyn_cast<scf::ForOp>(loop)) {
        carried = forOp.getRegionIterArgs().back();
        init = forOp.getInitArgs().back();
      } else {
        auto par = cast<scf::ParallelOp>(loop);
        carried = init = par.getInitVals().front();
      }
      auto initOp = init.getDefiningOp<air::WaitAllOp>();
      SetVector<Value> outside;
      loop->walk([&](Operation *op) {
        if (op == loop)
          return;
        auto async = dyn_cast<air::AsyncOpInterface>(op);
        unsigned numDeps = async ? async.getAsyncDependencies().size() : 0;
        for (OpOperand &use : op->getOpOperands()) {
          Value v = use.get();
          if (!isa<air::AsyncTokenType>(v.getType()) || v == carried)
            continue;
          if (loop->getRegion(0).isAncestor(v.getParentRegion()))
            continue;
          bool isDep = async && use.getOperandNumber() < numDeps;
          bool isInit = (isa<scf::ForOp>(op) && use.getOperandNumber() >= 3) ||
                        isa<scf::ParallelOp>(op);
          if (!isDep && !isInit)
            continue;
          outside.insert(v);
          use.set(carried);
        }
      });
      if (outside.empty() || !initOp)
        continue;
      for (Value v : outside)
        if (!llvm::is_contained(initOp.getAsyncDependencies(), v))
          initOp.addAsyncDependency(v);
    }
  }

  // Drops from the dependencies of the ops this pass made async those that
  // another of their dependencies waits for, now that the loops' initial
  // tokens are final.
  void pruneDependencies(func::FuncOp f) {
    f.walk([&](air::AsyncOpInterface async) {
      if (!created.contains(async))
        return;
      SmallVector<Value> deps(async.getAsyncDependencies());
      SmallVector<Value> kept = pruneTokens(deps);
      if (kept.size() == deps.size())
        return;
      // Of a token listed twice, the last one stays.
      llvm::DenseSet<Value> toKeep(kept.begin(), kept.end());
      SmallVector<Value> result;
      for (Value dep : llvm::reverse(deps))
        if (toKeep.erase(dep))
          result.push_back(dep);
      air::eraseAsyncDependencies(async, 0, deps.size());
      // Each token goes first: `result` is in reverse order.
      air::addAsyncDependencies(async, result);
    });
  }
  // The tokens certain to have completed once `v` has: `v`, what it depends
  // on, and for a token a loop or branch returns, what every way through it
  // yields in that position (a loop may also run zero times).
  llvm::SmallPtrSet<Value, 8>
  completedWith(Value v,
                llvm::DenseMap<Value, llvm::SmallPtrSet<Value, 8>> &memo) {
    if (auto it = memo.find(v); it != memo.end())
      return it->second;
    llvm::SmallPtrSet<Value, 8> out;
    out.insert(v);
    Operation *def = v.getDefiningOp();
    if (auto async = dyn_cast_if_present<air::AsyncOpInterface>(def)) {
      for (Value dep : async.getAsyncDependencies())
        for (Value c : completedWith(dep, memo))
          out.insert(c);
    } else if (isa_and_present<scf::IfOp, affine::AffineIfOp,
                               scf::IndexSwitchOp, scf::ForOp, scf::ParallelOp>(
                   def)) {
      unsigned k = cast<OpResult>(v).getResultNumber();
      SmallVector<Value> ways;
      bool known = true;
      for (Region &r : def->getRegions()) {
        if (r.empty() || !r.front().mightHaveTerminator() ||
            r.front().getTerminator()->getNumOperands() <= k) {
          known = false;
          break;
        }
        ways.push_back(r.front().getTerminator()->getOperand(k));
      }
      if (auto forOp = dyn_cast<scf::ForOp>(def))
        ways.push_back(forOp.getInitArgs()[k]);
      if (auto parOp = dyn_cast<scf::ParallelOp>(def))
        ways.push_back(parOp.getInitVals()[k]);
      if (known && !ways.empty()) {
        llvm::SmallPtrSet<Value, 8> all = completedWith(ways.front(), memo);
        for (Value w : llvm::drop_begin(ways)) {
          llvm::SmallPtrSet<Value, 8> these = completedWith(w, memo);
          llvm::SmallVector<Value> gone;
          for (Value c : all)
            if (!these.contains(c))
              gone.push_back(c);
          for (Value c : gone)
            all.erase(c);
        }
        for (Value c : all)
          out.insert(c);
      }
    }
    memo[v] = out;
    return out;
  }

  // A loop or branch in the input that already returns a token is left as it
  // is when that token covers the work inside it: every token made directly
  // in its regions has completed once what the region yields in the token's
  // position has. Otherwise it is rejected with `error`.
  LogicalResult adoptAsyncOp(Operation *op, StringRef error) {
    Value token = air::getAsyncTokenFromOp(op);
    unsigned k = cast<OpResult>(token).getResultNumber();
    llvm::DenseMap<Value, llvm::SmallPtrSet<Value, 8>> memo;
    for (Region &r : op->getRegions()) {
      if (r.empty())
        continue;
      Block &b = r.front();
      llvm::SmallPtrSet<Value, 8> done;
      if (b.mightHaveTerminator() && b.getTerminator()->getNumOperands() > k)
        done = completedWith(b.getTerminator()->getOperand(k), memo);
      for (Operation &inner : b)
        for (Value res : inner.getResults())
          if (isa<air::AsyncTokenType>(res.getType()) && !done.contains(res))
            return op->emitOpError(error);
    }
    return success();
  }
};

} // namespace air
} // namespace xilinx

namespace xilinx {
namespace air {

std::unique_ptr<mlir::Pass> createAIRDependencyPass() {
  return std::make_unique<AIRDependency>();
}

} // namespace air
} // namespace xilinx
