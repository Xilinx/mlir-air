//===- Util.cpp -------------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2021-2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "air/Util/Util.h"
#include "air/Dialect/AIR/AIRDialect.h"

#if AIR_ENABLE_AIE
#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/IR/AIETargetModel.h"
#endif

#include "mlir/Analysis/FlatLinearValueConstraints.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/LoopAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Interfaces/VectorInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetOperations.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/ScopedPrinter.h"
#include "llvm/Support/raw_ostream.h"
#include <map>
#include <set>
#include <tuple>

#include "iostream"
#include <limits>

#define DEBUG_TYPE "air-util"

using namespace mlir;

namespace xilinx {

// ===----------------------------------------------------------------------===//
// Memory space helpers
// ===----------------------------------------------------------------------===//

std::optional<air::MemorySpace> air::getMemorySpace(BaseMemRefType memrefTy) {
  return symbolizeMemorySpace(memrefTy.getMemorySpaceAsInt());
}

bool air::isL1(BaseMemRefType memrefTy) {
  return memrefTy.getMemorySpaceAsInt() ==
         static_cast<unsigned>(MemorySpace::L1);
}

bool air::isL2(BaseMemRefType memrefTy) {
  return memrefTy.getMemorySpaceAsInt() ==
         static_cast<unsigned>(MemorySpace::L2);
}

// Control-packet stream words carry odd parity in bit 31.
static uint32_t withOddParity(uint32_t word) {
  return llvm::popcount(word) % 2 == 0 ? word | (1u << 31) : word;
}

uint32_t air::ctrlPacketHeader(int col, int row, uint32_t pktId) {
  return withOddParity((static_cast<uint32_t>(col) << 21) |
                       (static_cast<uint32_t>(row) << 16) | pktId);
}

uint32_t air::ctrlPacketWord(uint32_t replyId, bool read, uint32_t words,
                             uint32_t addr) {
  return withOddParity(replyId << 24 | (read ? 1u : 0u) << 22 |
                       (words - 1) << 20 | addr);
}

bool air::isL3(BaseMemRefType memrefTy) {
  return memrefTy.getMemorySpaceAsInt() ==
         static_cast<unsigned>(MemorySpace::L3);
}

bool air::isMoreLocal(air::MemorySpace a, air::MemorySpace b) {
  return static_cast<uint32_t>(a) > static_cast<uint32_t>(b);
}

air::MemorySpace air::moreLocal(air::MemorySpace a, air::MemorySpace b) {
  return static_cast<uint32_t>(a) > static_cast<uint32_t>(b) ? a : b;
}

// ===----------------------------------------------------------------------===//

const StringLiteral air::LinalgTransforms::kLinalgTransformMarker =
    "__internal_linalg_transform__";

// The type's spelling in a runtime function name, or nothing for a type with
// none.
static std::optional<std::string> getMangledType(const Type ty) {
  std::stringstream ret;

  if (const MemRefType mrt = llvm::dyn_cast_if_present<const MemRefType>(ty)) {
    ret << "M";
    ret << mrt.getMemorySpaceAsInt();
    if (mrt.hasStaticShape()) {
      auto shape = mrt.getShape();
      for (auto s : shape)
        ret << s << "x";
    } else if (mrt.hasRank()) {
      ret << "D" << mrt.getRank();
    }
    std::optional<std::string> elem = getMangledType(mrt.getElementType());
    if (!elem)
      return std::nullopt;
    ret << *elem;
  } else if (FloatType ft = llvm::dyn_cast_if_present<FloatType>(ty)) {
    ret << "F" << ft.getWidth();
  } else if (const IntegerType it =
                 llvm::dyn_cast_if_present<const IntegerType>(ty)) {
    ret << "I" << it.getWidth();
  } else if (const IndexType it =
                 llvm::dyn_cast_if_present<const IndexType>(ty)) {
    ret << "I64";
  } else if (llvm::dyn_cast_if_present<air::AsyncTokenType>(ty)) {
    ret << "E";
  } else {
    return std::nullopt;
  }
  return ret.str();
}

static std::optional<std::string>
getMangledFuncName(ModuleOp module, std::string prefix, FunctionType fnTy) {
  std::string sep = "_";

  auto resultTy = fnTy.getResults();
  auto operTy = fnTy.getInputs();

  std::string ret = prefix;
  for (const Type t : resultTy) {
    std::optional<std::string> name = getMangledType(t);
    if (!name)
      return std::nullopt;
    ret = ret + sep + "r" + *name;
  }
  for (const Type t : operTy) {
    std::optional<std::string> name = getMangledType(t);
    if (!name)
      return std::nullopt;
    ret = ret + sep + *name;
  }

  return ret;
}

bool air::hasMangledName(Type type) { return getMangledType(type).has_value(); }

func::FuncOp air::getMangledFunction(ModuleOp module, std::string prefix,
                                     ArrayRef<Value> operands,
                                     ArrayRef<Type> retTys) {
  Builder builder(module);

  SmallVector<Type, 16> tys;
  for (auto o : operands)
    tys.push_back(o.getType());

  auto fnTy = builder.getFunctionType(tys, retTys);

  std::optional<std::string> fnName = getMangledFuncName(module, prefix, fnTy);
  if (!fnName)
    return {};
  auto fn = module.lookupSymbol<func::FuncOp>(*fnName);

  if (!fn) {
    fn = func::FuncOp::create(builder.getUnknownLoc(), *fnName, fnTy);
    fn.setPrivate();
    module.push_back(fn);
  }

  return fn;
}

uint64_t air::getTensorVolume(const ShapedType ty) {

  if (!ty.hasRank())
    return 1;

  uint64_t volume = 1;
  for (auto &d : ty.getShape())
    volume *= d;
  return volume;
}

uint64_t air::getTensorVolume(const Type ty) {
  if (auto t = llvm::dyn_cast_if_present<ShapedType>(ty)) {
    return getTensorVolume(t);
  } else {
    return 1;
  }
}

SmallVector<int> air::getTensorShape(const ShapedType ty) {
  if (!ty.hasRank())
    return SmallVector<int>(1);
  SmallVector<int> shape = {};
  for (auto &d : ty.getShape())
    shape.push_back(d);
  return shape;
}

SmallVector<int> air::getTensorShape(const Type ty) {
  if (auto t = llvm::dyn_cast_if_present<ShapedType>(ty)) {
    return getTensorShape(t);
  } else {
    return SmallVector<int>(1);
  }
}

std::string air::getElementTypeAsString(const mlir::Type ty) {
  if (auto st = llvm::dyn_cast_if_present<mlir::ShapedType>(ty)) {
    return to_string(st.getElementType());
  } else {
    return to_string(ty);
  }
}

// Get the parent scf.for op of an iter_arg
scf::ForOp air::getForRegionIterArgsOwner(Value val) {
  if (!val)
    return scf::ForOp();
  return scf::getForInductionVarOwner(val);
}

// Get the parent scf.parallel op of an init_val
scf::ParallelOp air::getParallelRegionInitValsOwner(Operation *op, Value val) {
  if (auto parent_parallel_op = op->getParentOfType<scf::ParallelOp>()) {
    for (auto init_val : parent_parallel_op.getInitVals()) {
      if (init_val == val)
        return parent_parallel_op;
    }
  }
  return scf::ParallelOp();
}

scf::IndexSwitchOp
air::rebuildIndexSwitchWithTrailingAsyncToken(OpBuilder &b,
                                              scf::IndexSwitchOp sw) {
  SmallVector<Type> resTys(sw.getResultTypes());
  resTys.push_back(air::AsyncTokenType::get(sw.getContext()));
  b.setInsertionPoint(sw);
  auto newSw = scf::IndexSwitchOp::create(b, sw.getLoc(), resTys, sw.getArg(),
                                          sw.getCases(), sw.getCases().size());
  if (auto attr =
          sw->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
    newSw->setAttr(SymbolTable::getSymbolAttrName(), attr);
  // Move ops (excluding the old terminator) into the new regions.
  for (auto [oR, nR] : llvm::zip_equal(sw->getRegions(), newSw->getRegions())) {
    if (oR.empty())
      continue;
    if (nR.empty())
      b.createBlock(&nR);
    auto &nbb = nR.front().getOperations();
    auto &obb = oR.front().getOperations();
    nbb.splice(nbb.begin(), obb, obb.begin(), --obb.end());
  }
  for (auto [o, n] : llvm::zip(sw.getResults(), newSw.getResults()))
    o.replaceAllUsesWith(n);
  return newSw;
}

// Get the parent air.launch_herd op of a tile id
air::HerdOp air::getHerdArgOwner(Value val) {
  auto ivArg = llvm::dyn_cast_if_present<BlockArgument>(val);
  if (!ivArg)
    return air::HerdOp();
  if (!ivArg.getOwner()) {
    val.getDefiningOp()->emitOpError("unlinked block argument");
    return air::HerdOp();
  }
  auto *containingOp = ivArg.getOwner()->getParentOp();
  return dyn_cast_if_present<air::HerdOp>(containingOp);
}

// Element-level view of how the cores of a herd use one of its L1 buffers.
//
// For each core (its tile ids fixed), every access to the buffer is evaluated
// element by element: loops with computable bounds are enumerated, index
// arithmetic and tile-id guards are folded with the ids and induction variables
// substituted. An access the analysis cannot follow at all (an unknown op, an
// index it cannot fold, a loop it cannot bound) makes the buffer unanalysable.
// Some footprints are only bounded from above (an external call, an op known
// only by its memory effects, a masked transfer, a guard it cannot fold, a
// loop that may not run), so the per-element core sets are the cores that may
// read / write each element. A write whose footprint is exact and which
// certainly runs also marks its elements as ones the core must write.
namespace {
class HerdElementAccesses {
public:
  HerdElementAccesses(air::HerdOp herd, Value karg, ArrayRef<int64_t> sizes)
      : herd(herd), karg(karg), sizes(sizes) {}

  // Whether some core may read an element that another core may write and
  // that the reading core does not itself certainly write; std::nullopt if
  // the accesses cannot be analysed.
  std::optional<bool> coresMayCommunicate() {
    if (!run())
      return std::nullopt;
    for (size_t e = 0; e < writers.size(); ++e) {
      uint64_t r = readers[e] & ~mustWriters[e], w = writers[e];
      // A writer other than the reader: one outside the readers, or any
      // writer when there are two readers.
      if (r && w && ((w & ~r) || (r & (r - 1))))
        return true;
    }
    return false;
  }

  // Whether no core touches an element another core writes; std::nullopt if
  // the accesses cannot be analysed.
  std::optional<bool> coresDisjoint() {
    if (!run())
      return std::nullopt;
    for (size_t e = 0; e < writers.size(); ++e) {
      uint64_t w = writers[e];
      if (w && ((w & (w - 1)) || (readers[e] & ~w)))
        return false;
    }
    return true;
  }

  // A stretch of a core's program from the ops that write the buffer to a
  // read of it. `at` is the op holding the read `read`, and `from` the first
  // of the writes in `at`'s block, or `at` itself if they are inside it.
  struct Window {
    Operation *from, *at, *read;
  };

  // Whether every core writes each element it reads before reading it: some
  // access reads the buffer, and every element an access reads is certainly
  // written by ops before it, on every path through the herd body. Each core
  // then reads only what it wrote itself. std::nullopt if an access cannot be
  // classified. With `windows`, adds for every read it proves, even when it
  // cannot prove them all, the stretch over which the proof needs no other
  // core to touch the buffer.
  std::optional<bool>
  coresWriteBeforeReading(SmallVectorImpl<Window> *windows = nullptr) {
    AccessList accesses;
    if (!collectAccesses(accesses))
      return std::nullopt;
    if (llvm::none_of(accesses, [](const auto &a) { return a.first.rd; }))
      return false;
    // Ops that certainly write all of the buffer.
    llvm::SmallPtrSet<Operation *, 8> wholeWrites;
    for (const auto &[w, loops] : accesses)
      if (w.must && w.wr && w.whole && w.leaf == karg)
        wholeWrites.insert(w.user);
    // Per core, the elements each op certainly writes (writtenBy).
    llvm::DenseMap<Operation *, llvm::BitVector> written;
    // Whether running `op` on the core with tile ids `vals` certainly writes
    // all of the buffer: it is such a write, an air.execute holding one, or a
    // branch op each branch of which, unless the core does not take it, holds
    // one. This needs no element enumeration, so it also holds where guards
    // do not fold.
    std::function<bool(Operation *, const IvMap &)> kills =
        [&](Operation *op, const IvMap &vals) {
          if (wholeWrites.contains(op))
            return true;
          auto anyKills = [&](Region &region) {
            return llvm::any_of(region.front(),
                                [&](Operation &o) { return kills(&o, vals); });
          };
          if (isa<air::ExecuteOp>(op) && anyKills(op->getRegion(0)))
            return true;
          if (!isa<scf::IfOp, affine::AffineIfOp, scf::IndexSwitchOp>(op))
            return false;
          // Whether the core takes `region`, as far as the guards fold.
          auto taken = [&](Region &region) {
            return reached(region.front().getTerminator(), vals);
          };
          return llvm::all_of(op->getRegions(), [&](Region &region) {
            // An if without an else runs nothing unless the core takes the
            // then branch.
            if (region.empty())
              return taken(op->getRegion(0)) == std::optional<bool>(true);
            return taken(region) == std::optional<bool>(false) ||
                   anyKills(region);
          });
        };
    bool proven = true;
    int64_t numCores = computeProduct(sizes);
    ArrayRef<BlockArgument> ids = herd.getIds();
    for (int64_t core = 0; core < numCores; ++core) {
      IvMap vals;
      for (int64_t d = 0, rem = core; d < (int64_t)sizes.size(); ++d) {
        vals[ids[d]] = rem % sizes[d];
        rem /= sizes[d];
      }
      written.clear();
      for (const auto &entry : accesses) {
        const Access &r = entry.first;
        if (!r.rd || reached(r.user, vals) == std::optional<bool>(false))
          continue;
        // Climbing from the read through its enclosing ops in the herd, the
        // elements written by ops before each, which complete before the read
        // with no other core able to write in between; until they hold every
        // element the read touches inside that enclosing op.
        llvm::BitVector covered(numElements());
        bool wholeCovered = false, ok = false;
        // the earliest op scanned that writes the buffer
        Operation *from = nullptr;
        for (Operation *a = r.user; !ok && a != herd.getOperation();
             a = a->getParentOp()) {
          for (Operation *x = a->getPrevNode(); x; x = x->getPrevNode()) {
            if (!completesBefore(x, a, r.user) ||
                mayHearFromOtherCores(x, a, r.user))
              continue;
            if (kills(x, vals)) {
              wholeCovered = true;
              from = x;
              break;
            }
            auto [it, fresh] = written.try_emplace(x);
            if (fresh)
              it->second = writtenBy(x, accesses, vals);
            covered |= it->second;
            if (it->second.any())
              from = x;
          }
          if (wholeCovered || (!covered.empty() && covered.all())) {
            ok = true;
          } else {
            std::optional<llvm::BitVector> reads =
                readBy(r, entry.second, a, vals);
            ok = reads && !reads->test(covered);
          }
          // writes found while climbing through ops below `a` are inside it
          if (ok && windows && from) {
            Window w{a->getBlock()->findAncestorOpInBlock(*from), a, r.user};
            if (llvm::none_of(*windows, [&](const Window &v) {
                  return v.from == w.from && v.at == w.at && v.read == w.read;
                }))
              windows->push_back(w);
          }
        }
        if (!ok && !windows)
          return false;
        proven &= ok;
      }
    }
    return proven;
  }

private:
  // Whether `x`, an op before `a` in its block, completes before `r`, which
  // is `a` or nested in it. Without async tokens, ops complete in order; an
  // op that yields a token completes before `r` only if `r`, or an op
  // enclosing it inside `a`, waits on that token, possibly through others.
  static bool completesBefore(Operation *x, Operation *a, Operation *r) {
    auto isToken = [](Value v) {
      return isa<air::AsyncTokenType>(v.getType());
    };
    bool async = false;
    x->walk([&](Operation *op) {
      async |= llvm::any_of(op->getResults(), isToken);
    });
    if (!async)
      return true;
    if (llvm::none_of(x->getResults(), isToken))
      return false;
    SmallVector<Value> worklist;
    for (Operation *op = r;; op = op->getParentOp()) {
      llvm::append_range(worklist,
                         llvm::make_filter_range(op->getOperands(), isToken));
      if (op == a)
        break;
    }
    llvm::SmallPtrSet<Value, 16> seen;
    while (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      if (auto arg = dyn_cast<BlockArgument>(v)) {
        if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()))
          if (OpOperand *init = loop.getTiedLoopInit(arg))
            worklist.push_back(init->get());
        continue;
      }
      Operation *def = v.getDefiningOp();
      if (def == x)
        return true;
      llvm::append_range(worklist,
                         llvm::make_filter_range(def->getOperands(), isToken));
      for (Region &region : def->getRegions())
        for (Block &block : region)
          llvm::append_range(
              worklist, llvm::make_filter_range(
                            block.getTerminator()->getOperands(), isToken));
    }
    return false;
  }

  // Whether, between `x` (an op before `a` in its block) and `r` (`a` or
  // nested in it), the core both sends and receives on channels. Another
  // core's write can only land between this core's write and read if this
  // core signals after its write and waits before its read.
  static bool mayHearFromOtherCores(Operation *x, Operation *a, Operation *r) {
    bool put = false, get = false;
    channelsBetween(x, a, r, put, get);
    return put && get;
  }

public:
  // Marks in `put` and `get` whether the core may send or receive on channels
  // between `x` (an op before `a` in its block, or `a`) and `r` (`a` or nested
  // in it): in the ops after `x` up to `a`, and in `a` before `r`. A loop
  // around `r` inside `a` repeats all of its body in between.
  static void channelsBetween(Operation *x, Operation *a, Operation *r,
                              bool &put, bool &get) {
    auto scan = [&](Operation *op) {
      op->walk([&](Operation *o) {
        put |= isa<air::ChannelPutOp>(o);
        get |= isa<air::ChannelGetOp>(o);
      });
    };
    if (x != a)
      for (Operation *op = x->getNextNode(); op != a; op = op->getNextNode())
        scan(op);
    for (Operation *op = r; op != a; op = op->getParentOp()) {
      Operation *parent = op->getParentOp();
      if (isa<LoopLikeOpInterface>(parent)) {
        for (Region &region : parent->getRegions())
          for (Operation &o : region.getOps())
            scan(&o);
        continue;
      }
      for (Operation *o = op->getPrevNode(); o; o = o->getPrevNode())
        scan(o);
    }
  }

private:
  using IvMap = llvm::DenseMap<Value, int64_t>;
  using Tuple = SmallVector<int64_t>;
  // Called with each index tuple; returns false to stop the enumeration.
  using TupleFn = function_ref<bool(Tuple &)>;
  // Enumerates the index tuples (in the leaf memref) an access touches under
  // the given values; false if an index cannot be evaluated or the callback
  // stopped it.
  using TupleGen = std::function<bool(const IvMap &, TupleFn)>;
  // Like a TupleGen, but each element is given as its row-major position in
  // the leaf instead of as a tuple.
  using LinearGen =
      std::function<bool(const IvMap &, function_ref<bool(int64_t)>)>;

  struct Access {
    Operation *user;
    Value leaf;
    bool rd = false, wr = false;
    // A write of exactly its footprint: every element of it is written.
    bool must = false;
    // The footprint is the whole of `leaf`.
    bool whole = false;
    TupleGen gen;
    // For a pattern access, the elements `gen` gives as row-major positions
    // in `leaf`.
    LinearGen linear;
    // For a vector transfer: its indices, the vector's shape, the dim of
    // `leaf` each vector dim runs along (-1 for a broadcast), and the shape
    // of `leaf` if lanes outside it are to be dropped.
    struct Transfer {
      SmallVector<Value> indices;
      SmallVector<int64_t> shape, dims, leafShape;
    };
    std::optional<Transfer> transfer;
    // The access's own operands `gen` reads: its indices, or its offsets,
    // sizes and strides.
    SmallVector<Value> operands;
    // The integers the footprint is computed from: the access's own and the
    // offsets of the views between it and the buffer.
    SmallVector<Value> footprintInputs;
    // A pattern access (a channel or DMA side): its offsets, sizes and strides,
    // the constant ones by value. With the values of `footprintInputs`, they
    // give its footprint, whichever op it is.
    std::optional<SmallVector<int64_t>> pattern;
  };

  // Enough for a 64 KB buffer touched a few dozen times over.
  static constexpr int64_t kBudget = 1 << 22;

  air::HerdOp herd;
  Value karg;
  ArrayRef<int64_t> sizes;
  MemRefType rootTy;
  // Per element of the buffer: a bit per core that may write / may read /
  // must write it.
  std::vector<uint64_t> writers, readers, mustWriters;
  // Whether the access being enumerated certainly runs, as far as the loops
  // around it go.
  bool certain = true;
  int64_t budget = kBudget;
  std::optional<bool> analysed;

  // Integers are held as their signed value in their own width; an index is
  // 64 bits wide.
  static std::optional<unsigned> bitWidth(Type t) {
    if (isa<IndexType>(t))
      return 64;
    if (auto i = dyn_cast<IntegerType>(t))
      if (i.getWidth() <= 64)
        return i.getWidth();
    return std::nullopt;
  }
  static int64_t signExtend(int64_t x, unsigned w) {
    if (w >= 64)
      return x;
    return llvm::SignExtend64(static_cast<uint64_t>(x), w);
  }
  static int64_t zeroExtend(int64_t x, unsigned w) {
    if (w >= 64)
      return x;
    return static_cast<int64_t>(static_cast<uint64_t>(x) &
                                ((uint64_t(1) << w) - 1));
  }

  std::optional<int64_t> eval(Value v, const IvMap &vals, int depth = 0) {
    if (depth > 32)
      return std::nullopt;
    if (auto it = vals.find(v); it != vals.end())
      return it->second;
    if (auto c = getConstantIntValue(v))
      return c;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      if (arg.getOwner()->getParentOp() == herd.getOperation()) {
        // A scalar the herd receives as an operand.
        for (unsigned i = 0; i < herd.getNumKernelOperands(); ++i)
          if (herd.getKernelArgument(i) == v)
            return eval(herd.getKernelOperand(i), vals, depth + 1);
        // The herd's size along one of its dimensions.
        for (auto [size, operand] :
             llvm::zip(herd.getSize(), herd.getSizeOperands()))
          if (size == v)
            return eval(operand, vals, depth + 1);
      }
      return std::nullopt;
    }
    Operation *def = v.getDefiningOp();
    if (auto exec = dyn_cast<air::ExecuteOp>(def)) {
      unsigned k = cast<OpResult>(v).getResultNumber();
      if (k == 0)
        return std::nullopt;
      return eval(exec.getRegion().front().getTerminator()->getOperand(k - 1),
                  vals, depth + 1);
    }
    // Integer casts change the value: narrowing truncates, and widening
    // extends with the sign or with zeros.
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
            arith::ExtUIOp, arith::TruncIOp>(def)) {
      auto x = eval(def->getOperand(0), vals, depth + 1);
      auto from = bitWidth(def->getOperand(0).getType());
      auto to = bitWidth(v.getType());
      if (!x || !from || !to)
        return std::nullopt;
      if (*to < *from)
        return signExtend(*x, *to);
      if (isa<arith::IndexCastUIOp, arith::ExtUIOp>(def))
        return zeroExtend(*x, *from);
      return *x;
    }
    if (auto cmp = dyn_cast<arith::CmpIOp>(def)) {
      auto a = eval(cmp.getLhs(), vals, depth + 1);
      auto b = eval(cmp.getRhs(), vals, depth + 1);
      auto w = bitWidth(cmp.getLhs().getType());
      if (!a || !b || !w)
        return std::nullopt;
      // An i1 true is -1 as a signed value.
      return arith::applyCmpPredicate(cmp.getPredicate(),
                                      APInt(*w, *a, /*isSigned=*/true),
                                      APInt(*w, *b, /*isSigned=*/true))
                 ? -1
                 : 0;
    }
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
            arith::FloorDivSIOp, arith::CeilDivSIOp, arith::RemSIOp,
            arith::MinSIOp, arith::MaxSIOp, arith::AndIOp, arith::OrIOp,
            arith::XOrIOp>(def)) {
      auto a = eval(def->getOperand(0), vals, depth + 1);
      auto b = eval(def->getOperand(1), vals, depth + 1);
      auto w = bitWidth(v.getType());
      if (!a || !b || !w)
        return std::nullopt;
      std::optional<int64_t> r;
      if (isa<arith::AddIOp>(def))
        r = *a + *b;
      else if (isa<arith::SubIOp>(def))
        r = *a - *b;
      else if (isa<arith::MulIOp>(def))
        r = *a * *b;
      else if (isa<arith::MinSIOp>(def))
        r = std::min(*a, *b);
      else if (isa<arith::MaxSIOp>(def))
        r = std::max(*a, *b);
      else if (isa<arith::AndIOp>(def))
        r = *a & *b;
      else if (isa<arith::OrIOp>(def))
        r = *a | *b;
      else if (isa<arith::XOrIOp>(def))
        r = *a ^ *b;
      else if (*b == 0)
        return std::nullopt;
      else if (isa<arith::DivSIOp>(def))
        r = *a / *b;
      else if (isa<arith::FloorDivSIOp>(def))
        r = llvm::divideFloorSigned(*a, *b);
      else if (isa<arith::CeilDivSIOp>(def))
        r = llvm::divideCeilSigned(*a, *b);
      else
        r = *a % *b;
      return signExtend(*r, *w);
    }
    auto evalMap =
        [&](AffineMap map,
            ValueRange operands) -> std::optional<SmallVector<int64_t>> {
      SmallVector<Attribute> in;
      for (Value o : operands) {
        auto x = eval(o, vals, depth + 1);
        if (!x)
          return std::nullopt;
        in.push_back(IntegerAttr::get(IndexType::get(v.getContext()), *x));
      }
      SmallVector<Attribute> out;
      if (failed(map.constantFold(in, out)))
        return std::nullopt;
      SmallVector<int64_t> res;
      for (Attribute a : out)
        res.push_back(cast<IntegerAttr>(a).getInt());
      return res;
    };
    // Result k is the linear index divided by the product of the basis
    // elements after k, wrapped to basis element k; result 0 is not wrapped.
    if (auto op = dyn_cast<affine::AffineDelinearizeIndexOp>(def)) {
      auto linear = eval(op.getLinearIndex(), vals, depth + 1);
      if (!linear)
        return std::nullopt;
      SmallVector<OpFoldResult> basis = op.getMixedBasis();
      unsigned n = op.getNumResults();
      unsigned k = cast<OpResult>(v).getResultNumber();
      // The basis lists every result's bound, or every one but the first's.
      auto bound = [&](unsigned i) -> std::optional<int64_t> {
        unsigned j = i + basis.size() - n;
        if (auto c = getConstantIntValue(basis[j]))
          return c;
        return eval(cast<Value>(basis[j]), vals, depth + 1);
      };
      int64_t stride = 1;
      for (unsigned i = k + 1; i < n; ++i) {
        auto b = bound(i);
        if (!b || *b <= 0)
          return std::nullopt;
        stride *= *b;
      }
      int64_t q = llvm::divideFloorSigned(*linear, stride);
      if (k == 0)
        return q;
      auto b = bound(k);
      if (!b || *b <= 0)
        return std::nullopt;
      return q - llvm::divideFloorSigned(q, *b) * *b;
    }
    if (auto op = dyn_cast<affine::AffineLinearizeIndexOp>(def)) {
      // The indices in row-major order over the basis, which lists every
      // index's bound, or every one but the first's.
      SmallVector<OpFoldResult> basis = op.getMixedBasis();
      OperandRange indices = op.getMultiIndex();
      unsigned n = indices.size();
      int64_t linear = 0;
      for (unsigned i = 0; i < n; ++i) {
        auto x = eval(indices[i], vals, depth + 1);
        if (!x)
          return std::nullopt;
        if (i > 0) {
          OpFoldResult b = basis[i + basis.size() - n];
          std::optional<int64_t> bound = getConstantIntValue(b);
          if (!bound)
            bound = eval(cast<Value>(b), vals, depth + 1);
          if (!bound)
            return std::nullopt;
          linear *= *bound;
        }
        linear += *x;
      }
      return linear;
    }
    std::optional<SmallVector<int64_t>> r;
    if (auto op = dyn_cast<affine::AffineApplyOp>(def))
      r = evalMap(op.getAffineMap(), op.getMapOperands());
    else if (auto op = dyn_cast<affine::AffineMinOp>(def))
      r = evalMap(op.getAffineMap(), op.getMapOperands());
    else if (auto op = dyn_cast<affine::AffineMaxOp>(def))
      r = evalMap(op.getAffineMap(), op.getMapOperands());
    if (!r || r->empty())
      return std::nullopt;
    if (isa<affine::AffineMinOp>(def))
      return *llvm::min_element(*r);
    if (isa<affine::AffineMaxOp>(def))
      return *llvm::max_element(*r);
    return (*r)[0];
  }

  // Whether `op` runs under `vals`: the scf.if / scf.index_switch / affine.if
  // guards between it and the herd body, folded. std::nullopt if a guard
  // cannot be folded.
  std::optional<bool> reached(Operation *op, const IvMap &vals) {
    bool known = true;
    Operation *child = op;
    for (Operation *p = op->getParentOp(); p != herd.getOperation();
         child = p, p = p->getParentOp()) {
      Region *region = child->getParentRegion();
      if (auto ifOp = dyn_cast<scf::IfOp>(p)) {
        auto c = eval(ifOp.getCondition(), vals);
        if (!c)
          known = false;
        else if ((*c != 0) != (region == &ifOp.getThenRegion()))
          return false;
      } else if (auto sw = dyn_cast<scf::IndexSwitchOp>(p)) {
        auto arg = eval(sw.getArg(), vals);
        if (!arg) {
          known = false;
          continue;
        }
        Region *selected = &sw.getDefaultRegion();
        for (auto [c, caseRegion] :
             llvm::zip(sw.getCases(), sw.getCaseRegions()))
          if (c == *arg) {
            selected = &caseRegion;
            break;
          }
        if (selected != region)
          return false;
      } else if (auto aif = dyn_cast<affine::AffineIfOp>(p)) {
        IntegerSet set = aif.getIntegerSet();
        SmallVector<int64_t> operands;
        for (Value o : aif.getOperands()) {
          auto x = eval(o, vals);
          if (!x)
            break;
          operands.push_back(*x);
        }
        if (operands.size() != aif.getNumOperands()) {
          known = false;
          continue;
        }
        bool holds = true;
        for (unsigned i = 0; i < set.getNumConstraints(); ++i) {
          int64_t x =
              evalAffine(set.getConstraint(i), operands, set.getNumDims());
          holds &= set.isEq(i) ? x == 0 : x >= 0;
        }
        if (holds != (region == &aif.getThenRegion()))
          return false;
      }
    }
    if (!known)
      return std::nullopt;
    return true;
  }

  static int64_t evalAffine(AffineExpr e, ArrayRef<int64_t> operands,
                            unsigned numDims) {
    if (auto c = dyn_cast<AffineConstantExpr>(e))
      return c.getValue();
    if (auto d = dyn_cast<AffineDimExpr>(e))
      return operands[d.getPosition()];
    if (auto s = dyn_cast<AffineSymbolExpr>(e))
      return operands[numDims + s.getPosition()];
    auto bin = cast<AffineBinaryOpExpr>(e);
    int64_t l = evalAffine(bin.getLHS(), operands, numDims);
    int64_t r = evalAffine(bin.getRHS(), operands, numDims);
    switch (e.getKind()) {
    case AffineExprKind::Add:
      return l + r;
    case AffineExprKind::Mul:
      return l * r;
    case AffineExprKind::Mod:
      return r ? llvm::mod(l, r) : 0;
    case AffineExprKind::FloorDiv:
      return r ? llvm::divideFloorSigned(l, r) : 0;
    case AffineExprKind::CeilDiv:
      return r ? llvm::divideCeilSigned(l, r) : 0;
    default:
      return 0;
    }
  }

  // Maps an index tuple of `v`, a view of the buffer, to the buffer's own
  // indices.
  bool mapToRoot(Value v, Tuple &idx, const IvMap &vals) {
    while (v != karg) {
      Operation *def = v.getDefiningOp();
      if (auto sv = dyn_cast_if_present<memref::SubViewOp>(def)) {
        llvm::SmallBitVector dropped = sv.getDroppedDims();
        SmallVector<OpFoldResult> offsets = sv.getMixedOffsets();
        SmallVector<OpFoldResult> strides = sv.getMixedStrides();
        Tuple out;
        unsigned j = 0;
        for (unsigned d = 0; d < offsets.size(); ++d) {
          std::optional<int64_t> o = getConstantIntValue(offsets[d]);
          if (!o)
            o = eval(cast<Value>(offsets[d]), vals);
          auto s = getConstantIntValue(strides[d]);
          if (!o || !s)
            return false;
          if (dropped.test(d)) {
            out.push_back(*o);
            continue;
          }
          if (j >= idx.size())
            return false;
          out.push_back(*o + idx[j++] * *s);
        }
        idx = std::move(out);
        v = sv.getSource();
      } else if (auto cs = dyn_cast_if_present<memref::CollapseShapeOp>(def)) {
        MemRefType srcTy = cs.getSrcType();
        if (!srcTy.hasStaticShape())
          return false;
        Tuple out(srcTy.getRank());
        for (auto [j, group] : llvm::enumerate(cs.getReassociationIndices())) {
          int64_t lin = idx[j];
          for (int64_t d : llvm::reverse(group)) {
            out[d] = lin % srcTy.getDimSize(d);
            lin /= srcTy.getDimSize(d);
          }
        }
        idx = std::move(out);
        v = cs.getSrc();
      } else if (auto es = dyn_cast_if_present<memref::ExpandShapeOp>(def)) {
        MemRefType resTy = es.getResultType();
        if (!resTy.hasStaticShape())
          return false;
        Tuple out;
        for (auto &group : es.getReassociationIndices()) {
          int64_t lin = 0;
          for (int64_t d : group)
            lin = lin * resTy.getDimSize(d) + idx[d];
          out.push_back(lin);
        }
        idx = std::move(out);
        v = es.getSrc();
      } else if (auto c = dyn_cast_if_present<memref::CastOp>(def)) {
        v = c.getSource();
      } else {
        return false;
      }
    }
    return true;
  }

  // The row-major position in the buffer of index tuple `idx` of `v`.
  bool rootPosition(Value v, Tuple idx, const IvMap &vals, int64_t &pos) {
    if (!mapToRoot(v, idx, vals))
      return false;
    pos = 0;
    for (int64_t d = 0; d < rootTy.getRank(); ++d)
      pos = pos * rootTy.getDimSize(d) + idx[d];
    return true;
  }

  // The shape of `leaf`: its static shape, or the sizes of the subview that
  // makes it, folded under `vals`.
  std::optional<SmallVector<int64_t>> leafShape(Value leaf, const IvMap &vals) {
    auto type = cast<MemRefType>(leaf.getType());
    if (type.hasStaticShape())
      return SmallVector<int64_t>(type.getShape());
    auto sv = leaf.getDefiningOp<memref::SubViewOp>();
    if (!sv)
      return std::nullopt;
    llvm::SmallBitVector dropped = sv.getDroppedDims();
    SmallVector<int64_t> shape;
    for (auto [d, size] : llvm::enumerate(sv.getMixedSizes())) {
      if (dropped.test(d))
        continue;
      std::optional<int64_t> n = getConstantIntValue(size);
      if (!n)
        n = eval(cast<Value>(size), vals);
      if (!n || *n < 0)
        return std::nullopt;
      shape.push_back(*n);
    }
    return shape;
  }

  // Index tuples of `leaf` covered by an access pattern on it, in row-major
  // element order of `leaf`. Three empty lists mean the whole memref; fewer
  // offsets than sizes are leading zeros.
  // The elements a pattern access touches, as row-major positions in `leaf`.
  LinearGen patternLinear(Value leaf, SmallVector<OpFoldResult> offsets,
                          SmallVector<OpFoldResult> sizes,
                          SmallVector<OpFoldResult> strides) {
    return [offsets, sizes, strides, leaf,
            this](const IvMap &vals, function_ref<bool(int64_t)> f) {
      std::optional<SmallVector<int64_t>> shape = leafShape(leaf, vals);
      if (!shape)
        return false;
      SmallVector<int64_t> o, s, st;
      if (sizes.empty()) {
        if (!offsets.empty() || !strides.empty())
          return false;
        o.push_back(0);
        s.push_back(computeProduct(*shape));
        st.push_back(1);
      } else {
        if (strides.size() != sizes.size() || offsets.size() > sizes.size())
          return false;
        auto ev = [&](OpFoldResult r) -> std::optional<int64_t> {
          if (auto c = getConstantIntValue(r))
            return c;
          return eval(cast<Value>(r), vals);
        };
        size_t pad = sizes.size() - offsets.size();
        for (unsigned d = 0; d < sizes.size(); ++d) {
          std::optional<int64_t> a = 0;
          if (d >= pad)
            a = ev(offsets[d - pad]);
          auto b = ev(sizes[d]), c = ev(strides[d]);
          if (!a || !b || !c)
            return false;
          o.push_back(*a), s.push_back(*b), st.push_back(*c);
        }
      }
      SmallVector<int64_t> i(s.size(), 0);
      for (int64_t k = 0, n = computeProduct(s); k < n; ++k) {
        int64_t lin = 0;
        for (unsigned d = 0; d < s.size(); ++d)
          lin += (o[d] + i[d]) * st[d];
        if (!f(lin))
          return false;
        for (int d = s.size() - 1; d >= 0; --d) {
          if (++i[d] < s[d])
            break;
          i[d] = 0;
        }
      }
      return true;
    };
  }

  TupleGen patternTuples(LinearGen linear, Value leaf) {
    return [linear, leaf, this](const IvMap &vals, TupleFn f) {
      std::optional<SmallVector<int64_t>> shape = leafShape(leaf, vals);
      if (!shape)
        return false;
      return linear(vals, [&](int64_t lin) {
        Tuple t(shape->size());
        for (int d = shape->size() - 1; d >= 0; --d) {
          t[d] = lin % (*shape)[d];
          lin /= (*shape)[d];
        }
        return f(t);
      });
    };
  }

  // How `user` accesses `leaf`; std::nullopt if the analysis cannot tell.
  std::optional<Access> classify(Operation *user, Value leaf) {
    auto leafTy = cast<MemRefType>(leaf.getType());
    Access a{user, leaf};
    auto pattern = [&](SmallVector<OpFoldResult> offsets,
                       SmallVector<OpFoldResult> sizes,
                       SmallVector<OpFoldResult> strides) {
      SmallVector<int64_t> key;
      bool known = true;
      for (ArrayRef<OpFoldResult> list : {offsets, sizes, strides}) {
        key.push_back(list.size());
        for (OpFoldResult r : list) {
          if (auto v = dyn_cast<Value>(r)) {
            a.operands.push_back(v);
            // Its value is among the footprint's inputs.
            key.push_back(std::numeric_limits<int64_t>::min());
          } else if (std::optional<int64_t> c = getConstantIntValue(r)) {
            key.push_back(*c);
          } else {
            known = false;
          }
        }
      }
      if (known)
        a.pattern = std::move(key);
      a.linear = patternLinear(leaf, offsets, sizes, strides);
      a.gen = patternTuples(a.linear, leaf);
    };
    auto indexTuple = [this](ValueRange indices) -> TupleGen {
      SmallVector<Value> idx(indices);
      return [this, idx](const IvMap &vals, TupleFn f) {
        Tuple t;
        for (Value i : idx) {
          auto x = eval(i, vals);
          if (!x)
            return false;
          t.push_back(*x);
        }
        return f(t);
      };
    };
    if (auto ld = dyn_cast<memref::LoadOp>(user)) {
      a.rd = true;
      a.operands.assign(ld.getIndices().begin(), ld.getIndices().end());
      a.gen = indexTuple(ld.getIndices());
      return a;
    }
    if (auto st = dyn_cast<memref::StoreOp>(user)) {
      a.wr = a.must = true;
      a.operands.assign(st.getIndices().begin(), st.getIndices().end());
      a.gen = indexTuple(st.getIndices());
      return a;
    }
    if (auto xfer = dyn_cast<VectorTransferOpInterface>(user)) {
      // Each lane is one element of the memref: a vector dim runs along the
      // memref dim its permutation map names, or is a broadcast (a 0 in the
      // map, which may add dims the memref does not have). A scalable
      // vector's lanes are not known until it runs.
      if (isa<VectorType>(leafTy.getElementType()) ||
          xfer.getVectorType().isScalable())
        return std::nullopt;
      // the memref dim of each vector dim, or -1 for a broadcast
      SmallVector<int64_t> dimOf;
      llvm::SmallDenseSet<int64_t> named;
      for (AffineExpr e : xfer.getPermutationMap().getResults()) {
        if (auto d = dyn_cast<AffineDimExpr>(e)) {
          if (!named.insert(d.getPosition()).second)
            return std::nullopt;
          dimOf.push_back(d.getPosition());
        } else if (auto c = dyn_cast<AffineConstantExpr>(e);
                   c && c.getValue() == 0) {
          dimOf.push_back(-1);
        } else {
          return std::nullopt;
        }
      }
      a.rd = mlir::hasEffect<MemoryEffects::Read>(user, leaf);
      a.wr = mlir::hasEffect<MemoryEffects::Write>(user, leaf);
      // A masked transfer skips the lanes it masks off.
      a.must = a.wr && !xfer.getMask();
      SmallVector<Value> idx(xfer.getIndices());
      a.operands = idx;
      SmallVector<int64_t> shape(xfer.getVectorType().getShape());
      // The memref's shape is needed only to drop lanes outside it, which a
      // transfer marked in bounds in every dimension has none of.
      bool allInBounds =
          llvm::all_of(llvm::seq<unsigned>(0, xfer.getVectorType().getRank()),
                       [&](unsigned d) { return xfer.isDimInBounds(d); });
      if (!allInBounds && !leafTy.hasStaticShape())
        return std::nullopt;
      SmallVector<int64_t> leafShape;
      if (leafTy.hasStaticShape())
        llvm::append_range(leafShape, leafTy.getShape());
      a.transfer = Access::Transfer{idx, shape, dimOf, leafShape};
      a.gen = [this, idx, shape, dimOf, leafShape](const IvMap &vals,
                                                   TupleFn f) {
        Tuple base;
        for (Value i : idx) {
          auto x = eval(i, vals);
          if (!x)
            return false;
          base.push_back(*x);
        }
        unsigned k = shape.size();
        SmallVector<int64_t> vi(k, 0);
        for (int64_t c = 0, n = computeProduct(shape); c < n; ++c) {
          Tuple t(base);
          bool inBounds = true;
          for (unsigned j = 0; j < k; ++j) {
            int64_t d = dimOf[j];
            if (d < 0)
              continue;
            t[d] += vi[j];
            // A lane outside the memref is neither read nor written.
            if (!leafShape.empty())
              inBounds &= t[d] >= 0 && t[d] < leafShape[d];
          }
          if (inBounds && !f(t))
            return false;
          for (int j = k - 1; j >= 0; --j) {
            if (++vi[j] < shape[j])
              break;
            vi[j] = 0;
          }
        }
        return true;
      };
      return a;
    }
    if (auto chan = dyn_cast<air::ChannelInterface>(user)) {
      (isa<air::ChannelGetOp>(user) ? a.wr : a.rd) = true;
      a.must = a.wr;
      a.whole = chan.getMixedSizes().empty() && chan.getMixedOffsets().empty();
      pattern(chan.getMixedOffsets(), chan.getMixedSizes(),
              chan.getMixedStrides());
      return a;
    }
    if (auto dma = dyn_cast<air::DmaMemcpyNdOp>(user)) {
      if (dma.getSrcMemref() == leaf) {
        a.rd = true;
        pattern(dma.getMixedSrcOffsets(), dma.getMixedSrcSizes(),
                dma.getMixedSrcStrides());
      } else {
        a.wr = a.must = true;
        pattern(dma.getMixedDstOffsets(), dma.getMixedDstSizes(),
                dma.getMixedDstStrides());
      }
      a.whole = a.rd ? dma.getMixedSrcOffsets().empty() &&
                           dma.getMixedSrcSizes().empty()
                     : dma.getMixedDstOffsets().empty() &&
                           dma.getMixedDstSizes().empty();
      return a;
    }
    // A call, as the lock allocator takes it (getCallOperandAccess): its
    // callee's body, or for an external kernel the convention that the last
    // memref operand is written and the others read. Which elements is not
    // known, so the whole operand is a bound.
    if (auto call = dyn_cast<CallOpInterface>(user);
        call && !isa<MemoryEffectOpInterface>(user)) {
      for (OpOperand &o : user->getOpOperands())
        if (o.get() == leaf)
          air::getCallOperandAccess(call, o.getOperandNumber(), a.rd, a.wr);
      a.whole = true;
      a.linear = patternLinear(leaf, {}, {}, {});
      a.gen = patternTuples(a.linear, leaf);
      return a;
    }
    // An op known by its memory effects: the whole operand is a bound. A
    // linalg op writes every element of an output it indexes by a projected
    // permutation.
    if (isa<MemoryEffectOpInterface>(user)) {
      a.rd = mlir::hasEffect<MemoryEffects::Read>(user, leaf);
      a.wr = mlir::hasEffect<MemoryEffects::Write>(user, leaf);
      if (auto linalgOp = dyn_cast<linalg::LinalgOp>(user))
        for (OpOperand &init : linalgOp.getDpsInitsMutable())
          if (init.get() == leaf &&
              linalgOp.getMatchingIndexingMap(&init).isProjectedPermutation())
            a.must = a.wr;
      a.whole = true;
      a.linear = patternLinear(leaf, {}, {}, {});
      a.gen = patternTuples(a.linear, leaf);
      return a;
    }
    return std::nullopt;
  }

  struct Loop {
    Value iv;
    OpFoldResult lb, ub, step;
    // For an scf.for, its integer iter_args are followed across iterations.
    scf::ForOp forOp = nullptr;
    // Whether the access depends on this loop's induction variable. A loop it
    // does not depend on touches the same elements every iteration, so one
    // iteration stands for all.
    bool matters = true;
    // Whether the elements touched depend on it, rather than only whether the
    // access runs (a guard, or the trip count of an inner loop).
    bool footprint = true;
  };

  // Whether `v` is computed from `iv`. A value from an op with regions may
  // carry anything its regions compute, so it counts as dependent.
  static bool dependsOn(Value v, Value iv, llvm::SmallPtrSetImpl<Value> &seen) {
    if (v == iv)
      return true;
    // A value the loop carries from one iteration to the next.
    if (auto arg = dyn_cast<BlockArgument>(v))
      if (auto ivArg = dyn_cast<BlockArgument>(iv))
        if (arg.getOwner() == ivArg.getOwner())
          return true;
    if (!seen.insert(v).second)
      return false;
    // A value an scf.for carries: what it starts from, and what each
    // iteration yields.
    if (auto arg = dyn_cast<BlockArgument>(v))
      if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()))
        if (OpOperand *init = loop.getTiedLoopInit(arg))
          return dependsOn(init->get(), iv, seen) ||
                 dependsOn(loop.getTiedLoopYieldedValue(arg)->get(), iv, seen);
    Operation *def = v.getDefiningOp();
    if (!def)
      return false;
    if (auto exec = dyn_cast<air::ExecuteOp>(def)) {
      unsigned k = cast<OpResult>(v).getResultNumber();
      if (k == 0)
        return false;
      Operation *term = exec.getRegion().front().getTerminator();
      return dependsOn(term->getOperand(k - 1), iv, seen);
    }
    if (def->getNumRegions())
      return true;
    return llvm::any_of(def->getOperands(),
                        [&](Value o) { return dependsOn(o, iv, seen); });
  }

  // Marks the loops `a` does not depend on: its operands, the views between
  // it and the buffer, the guards around it and the bounds of the loops
  // around it are all it reads.
  void markLoopsThatMatter(const Access &a, SmallVector<Loop> &loops) {
    auto integers = [](SmallVector<Value> &vs) {
      llvm::erase_if(vs, [](Value v) {
        return !isa<IndexType, IntegerType>(v.getType());
      });
    };
    auto dependsOnLoop = [&](ArrayRef<Value> vs, Loop &l) {
      llvm::SmallPtrSet<Value, 16> seen;
      return llvm::any_of(vs,
                          [&](Value v) { return dependsOn(v, l.iv, seen); });
    };
    // The footprint depends on the access's indices or offsets, sizes and
    // strides, and on its views. A channel's indices and an external kernel's
    // scalar arguments do not change it.
    SmallVector<Value> read(a.operands);
    for (Value v = a.leaf; v != karg;) {
      Operation *def = v.getDefiningOp();
      if (!def || def->getNumOperands() == 0)
        break;
      llvm::append_range(read, def->getOperands());
      v = def->getOperand(0);
    }
    // The elements touched: those inputs, and the bounds of the loops they
    // depend on, which decide the induction variables' values.
    SmallVector<Value> fp(read);
    integers(fp);
    for (Loop &l : loops)
      l.footprint = false;
    for (bool grew = true; grew;) {
      grew = false;
      for (Loop &l : loops) {
        if (l.footprint || !dependsOnLoop(fp, l))
          continue;
        l.footprint = grew = true;
        for (OpFoldResult b : {l.lb, l.ub, l.step})
          if (auto v = dyn_cast<Value>(b))
            fp.push_back(v);
        integers(fp);
      }
    }
    for (Operation *p = a.user->getParentOp(); p != herd.getOperation();
         p = p->getParentOp()) {
      if (auto ifOp = dyn_cast<scf::IfOp>(p))
        read.push_back(ifOp.getCondition());
      else if (auto sw = dyn_cast<scf::IndexSwitchOp>(p))
        read.push_back(sw.getArg());
      else if (auto aif = dyn_cast<affine::AffineIfOp>(p))
        llvm::append_range(read, aif.getOperands());
    }
    for (Loop &l : loops)
      for (OpFoldResult b : {l.lb, l.ub, l.step})
        if (auto v = dyn_cast<Value>(b))
          read.push_back(v);
    // Only integers decide which elements are touched: not the async tokens
    // an access waits for, nor the data it moves.
    integers(read);
    for (Loop &l : loops)
      l.matters = dependsOnLoop(read, l);
  }

  // The loops between `op` and the herd body, outermost first.
  bool enclosingLoops(Operation *op, SmallVector<Loop> &loops) {
    for (Operation *p = op->getParentOp(); p != herd.getOperation();
         p = p->getParentOp()) {
      if (auto f = dyn_cast<scf::ForOp>(p)) {
        Loop l{f.getInductionVar(), f.getLowerBound(), f.getUpperBound(),
               f.getStep()};
        l.forOp = f;
        loops.push_back(l);
      } else if (auto par = dyn_cast<scf::ParallelOp>(p)) {
        for (unsigned i = 0; i < par.getNumLoops(); ++i)
          loops.push_back({par.getInductionVars()[i], par.getLowerBound()[i],
                           par.getUpperBound()[i], par.getStep()[i]});
      } else if (auto af = dyn_cast<affine::AffineForOp>(p)) {
        if (!af.hasConstantBounds())
          return false;
        Builder b(af.getContext());
        loops.push_back({af.getInductionVar(),
                         b.getIndexAttr(af.getConstantLowerBound()),
                         b.getIndexAttr(af.getConstantUpperBound()),
                         b.getIndexAttr(af.getStepAsInt())});
      } else if (!isa<scf::IfOp, scf::IndexSwitchOp, affine::AffineIfOp,
                      air::ExecuteOp>(p)) {
        return false;
      }
    }
    std::reverse(loops.begin(), loops.end());
    return true;
  }

  using AccessList = SmallVector<std::pair<Access, SmallVector<Loop>>, 4>;

  // Every access to the buffer, through its views, with the loops around it.
  // False if some access cannot be classified.
  bool collectAccesses(AccessList &accesses) {
    rootTy = dyn_cast<MemRefType>(karg.getType());
    SmallVector<Value> worklist{karg};
    while (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      for (Operation *user : v.getUsers()) {
        if (isa<memref::SubViewOp, memref::CollapseShapeOp,
                memref::ExpandShapeOp, memref::CastOp>(user)) {
          worklist.push_back(user->getResult(0));
          continue;
        }
        if (isa<memref::DeallocOp>(user))
          continue;
        std::optional<Access> a = classify(user, v);
        SmallVector<Loop> loops;
        if (!a || !enclosingLoops(user, loops))
          return false;
        if (a->rd || a->wr) {
          for (Value o : a->operands)
            if (isa<IndexType, IntegerType>(o.getType()))
              a->footprintInputs.push_back(o);
          for (Value w = a->leaf; w != karg;) {
            Operation *def = w.getDefiningOp();
            if (!def || def->getNumOperands() == 0)
              break;
            for (Value o : def->getOperands())
              if (isa<IndexType, IntegerType>(o.getType()))
                a->footprintInputs.push_back(o);
            w = def->getOperand(0);
          }
          markLoopsThatMatter(*a, loops);
          accesses.push_back({std::move(*a), std::move(loops)});
        }
      }
    }
    return true;
  }

  // forEachElement's shortcut for the accesses whose elements it can compute
  // without tuples; `visit` gets each element's position in the buffer.
  std::optional<bool> forEachElementDirect(const Access &acc, const IvMap &iv,
                                           int64_t base, ArrayRef<int64_t> step,
                                           function_ref<bool(int64_t)> visit) {
    int64_t leafRank = step.size();
    // A pattern over a leaf laid out row-major in the buffer: the tuple `gen`
    // builds from a row-major position `lin` maps back to base + lin modulo
    // the leaf's size.
    if (acc.linear) {
      std::optional<SmallVector<int64_t>> shape = leafShape(acc.leaf, iv);
      if (shape && (int64_t)shape->size() == leafRank) {
        int64_t total = computeProduct(*shape);
        bool rowMajor = total > 0;
        for (int64_t k = leafRank - 1, s = 1; rowMajor && k >= 0; --k) {
          rowMajor = step[k] == s;
          s *= (*shape)[k];
        }
        if (rowMajor)
          return acc.linear(
              iv, [&](int64_t lin) { return visit(base + lin % total); });
      }
    }
    // A vector transfer: its lanes are its indices plus the lane's position
    // along the dimensions its vector dims run along.
    if (acc.transfer) {
      const Access::Transfer &x = *acc.transfer;
      SmallVector<int64_t> at;
      for (Value i : x.indices) {
        std::optional<int64_t> v = eval(i, iv);
        if (!v)
          return false;
        at.push_back(*v);
      }
      int64_t r = at.size(), k = x.shape.size();
      if (r == leafRank) {
        SmallVector<int64_t> lane(k, 0);
        for (int64_t c = 0, n = computeProduct(x.shape); c < n; ++c) {
          SmallVector<int64_t> pos(at);
          bool inBounds = true;
          for (int64_t j = 0; j < k; ++j) {
            int64_t d = x.dims[j];
            if (d < 0)
              continue;
            pos[d] += lane[j];
            if (!x.leafShape.empty())
              inBounds &= pos[d] >= 0 && pos[d] < x.leafShape[d];
          }
          // A lane outside the leaf has no position to compute.
          if (inBounds) {
            int64_t e = base;
            for (int64_t d = 0; d < r; ++d)
              e += pos[d] * step[d];
            if (!visit(e))
              return false;
          }
          for (int64_t j = k - 1; j >= 0; --j) {
            if (++lane[j] < x.shape[j])
              break;
            lane[j] = 0;
          }
        }
        return true;
      }
    }
    return std::nullopt;
  }

  // Calls `f` with each element of the buffer `acc` touches under `iv`. False
  // if the elements cannot be computed or the budget runs out.
  bool forEachElement(const Access &acc, const IvMap &iv,
                      function_ref<void(int64_t)> f) {
    int64_t numElements = rootTy.getNumElements();
    // The whole buffer itself: no index to map.
    if (acc.whole && acc.leaf == karg) {
      budget -= numElements;
      if (budget < 0)
        return false;
      for (int64_t e = 0; e < numElements; ++e)
        f(e);
      return true;
    }
    // Every view between the access and the buffer is affine in the element's
    // position, so the buffer element of a leaf index tuple is
    // base + sum(t[k] * step[k]).
    int64_t leafRank = cast<MemRefType>(acc.leaf.getType()).getRank();
    int64_t base;
    SmallVector<int64_t> step(leafRank);
    Tuple probe(leafRank, 0);
    if (!rootPosition(acc.leaf, probe, iv, base))
      return false;
    for (int64_t k = 0; k < leafRank; ++k) {
      Tuple unit(leafRank, 0);
      unit[k] = 1;
      if (!rootPosition(acc.leaf, unit, iv, step[k]))
        return false;
      step[k] -= base;
    }
    // Each element as `gen` would give it, without building its tuple: the
    // same elements in the same order, with the same budget and bounds
    // checks. std::nullopt where the access has no such shortcut.
    auto visit = [&](int64_t e) {
      if (--budget < 0)
        return false;
      if (e < 0 || e >= numElements)
        return false;
      f(e);
      return true;
    };
    if (std::optional<bool> done =
            forEachElementDirect(acc, iv, base, step, visit))
      return *done;
    return acc.gen(iv, [&](Tuple &t) {
      int64_t e = base;
      for (int64_t k = 0; k < leafRank; ++k)
        e += t[k] * step[k];
      return visit(e);
    });
  }

  // Records, for every core, the elements each access touches. False if the
  // accesses cannot be analysed.
  bool run() {
    if (analysed)
      return *analysed;
    analysed = false;
    AccessList accesses;
    if (!collectAccesses(accesses))
      return false;
    int64_t numCores = computeProduct(sizes);
    if (!rootTy || !rootTy.hasStaticShape() || numCores > 64)
      return false;
    int64_t numElements = rootTy.getNumElements();
    if (numElements > kBudget)
      return false;
    writers.assign(numElements, 0);
    readers.assign(numElements, 0);
    mustWriters.assign(numElements, 0);

    ArrayRef<BlockArgument> ids = herd.getIds();
    for (int64_t core = 0; core < numCores; ++core) {
      IvMap vals;
      for (int64_t d = 0, rem = core; d < (int64_t)sizes.size(); ++d) {
        vals[ids[d]] = rem % sizes[d];
        rem /= sizes[d];
      }
      // The footprints recorded so far, and whether each was recorded as
      // certainly run. The same inputs touch the same elements, so a footprint
      // is keyed by its inputs' values. Accesses to a whole view or through a
      // pattern touch what their view and pattern say, whichever op they are:
      // they share the records of this core, keyed also by the view and the
      // pattern, so that many transfers of one view through one pattern are
      // enumerated once. Any other access keeps records of its own.
      using Key = std::tuple<const void *, bool, bool, SmallVector<int64_t>,
                             SmallVector<int64_t>>;
      std::map<Key, bool> shared;
      for (auto &[a, loops] : accesses) {
        Access &acc = a;
        bool byView = acc.whole || acc.pattern;
        std::map<Key, bool> own;
        std::map<Key, bool> &recorded = byView ? shared : own;
        const void *what = byView ? acc.leaf.getAsOpaquePointer() : nullptr;
        SmallVector<int64_t> shape =
            acc.pattern.value_or(SmallVector<int64_t>{});
        auto record = [&](const IvMap &iv) {
          // An access under a guard that does not fold is counted, but not as
          // certain.
          std::optional<bool> r = reached(acc.user, iv);
          if (r && !*r)
            return true;
          bool must = acc.must && certain && r.has_value();
          SmallVector<int64_t> key;
          for (Value in : acc.footprintInputs) {
            std::optional<int64_t> x = eval(in, iv);
            if (!x) {
              key.clear();
              break;
            }
            key.push_back(*x);
          }
          if (key.size() == acc.footprintInputs.size()) {
            auto [it, fresh] = recorded.try_emplace(
                Key{what, acc.rd, acc.wr, shape, std::move(key)}, must);
            if (!fresh && (it->second || !must))
              return true;
            it->second = must;
          }
          uint64_t bit = uint64_t(1) << core;
          return forEachElement(acc, iv, [&](int64_t e) {
            if (acc.wr)
              writers[e] |= bit;
            if (acc.rd)
              readers[e] |= bit;
            if (must)
              mustWriters[e] |= bit;
          });
        };
        if (!enumerate(loops, 0, vals, record))
          return false;
      }
    }
    analysed = true;
    return true;
  }

  // The number of elements of the buffer, if its shape is static and small
  // enough to enumerate; otherwise 0.
  int64_t numElements() const {
    if (!rootTy || !rootTy.hasStaticShape() ||
        rootTy.getNumElements() > kBudget)
      return 0;
    return rootTy.getNumElements();
  }

  // The elements of the buffer that running `x` certainly writes on the core
  // with tile ids `coreVals`: those of the exact writes nested in `x`, through
  // loops inside `x` with known bounds and guards that fold. Writes whose
  // elements depend on loops around `x` do not count.
  llvm::BitVector writtenBy(Operation *x, const AccessList &accesses,
                            const IvMap &coreVals) {
    llvm::BitVector hit(numElements());
    if (hit.empty())
      return hit;
    for (const auto &entry : accesses) {
      const Access &a = entry.first;
      if (!a.must || !a.wr || !x->isProperAncestor(a.user))
        continue;
      std::optional<SmallVector<Loop>> inner = loopsInside(x, entry.second);
      if (!inner)
        continue;
      IvMap vals = coreVals;
      llvm::BitVector mine(hit.size());
      bool complete = enumerate(*inner, 0, vals, [&](const IvMap &iv) {
        if (reached(a.user, iv) != std::optional<bool>(true))
          return true;
        return forEachElement(a, iv, [&](int64_t e) { mine.set(e); });
      });
      if (complete)
        hit |= mine;
    }
    return hit;
  }

  // The elements of the buffer `r` reads on the core with tile ids
  // `coreVals`, over every iteration of the loops around it inside `a`; or
  // std::nullopt if they depend on loops around `a` or cannot be enumerated.
  std::optional<llvm::BitVector> readBy(const Access &r, ArrayRef<Loop> loops,
                                        Operation *a, const IvMap &coreVals) {
    llvm::BitVector hit(numElements());
    if (hit.empty())
      return std::nullopt;
    std::optional<SmallVector<Loop>> inner = loopsInside(a, loops);
    if (!inner)
      return std::nullopt;
    IvMap vals = coreVals;
    bool complete = enumerate(*inner, 0, vals, [&](const IvMap &iv) {
      if (reached(r.user, iv) == std::optional<bool>(false))
        return true;
      return forEachElement(r, iv, [&](int64_t e) { hit.set(e); });
    });
    if (!complete)
      return std::nullopt;
    return hit;
  }

  // Of `loops`, those inside `op`, each to be run through every iteration;
  // std::nullopt if the access depends on one of the others.
  static std::optional<SmallVector<Loop>> loopsInside(Operation *op,
                                                      ArrayRef<Loop> loops) {
    SmallVector<Loop> inner;
    for (const Loop &l : loops) {
      Value iv = l.iv;
      if (op->isAncestor(iv.getParentBlock()->getParentOp())) {
        Loop each = l;
        each.matters = each.footprint = true;
        inner.push_back(each);
      } else if (l.matters) {
        return std::nullopt;
      }
    }
    return inner;
  }

  bool enumerate(ArrayRef<Loop> loops, unsigned li, IvMap &vals,
                 function_ref<bool(const IvMap &)> body) {
    if (li == loops.size())
      return --budget >= 0 && body(vals);
    const Loop &l = loops[li];
    auto ev = [&](OpFoldResult r) -> std::optional<int64_t> {
      if (auto c = getConstantIntValue(r))
        return c;
      return eval(cast<Value>(r), vals);
    };
    auto lb = ev(l.lb), ub = ev(l.ub), step = ev(l.step);
    bool known = lb && ub && step && *step > 0;
    // A loop the elements do not depend on runs the access zero or more
    // times; unless it is known to run, the access may not happen.
    if (!l.matters || (!l.footprint && !known)) {
      if (lb && ub && *lb >= *ub)
        return true;
      if (--budget < 0)
        return false;
      bool outer = certain;
      certain &= lb && ub;
      bool ok = enumerate(loops, li + 1, vals, body);
      certain = outer;
      return ok;
    }
    if (!known)
      return false;
    // Integer values the loop carries: the initial ones, then each
    // iteration's yield.
    SmallVector<std::pair<Value, Value>> carried;
    scf::ForOp forOp = l.forOp;
    if (forOp)
      for (auto [arg, init] :
           llvm::zip(forOp.getRegionIterArgs(), forOp.getInitArgs()))
        if (isa<IndexType, IntegerType>(arg.getType()))
          carried.push_back({arg, init});
    auto bind = [&](Value arg, std::optional<int64_t> x) {
      if (x)
        vals[arg] = *x;
      else
        vals.erase(arg);
    };
    for (auto [arg, init] : carried)
      bind(arg, eval(init, vals));
    for (int64_t x = *lb; x < *ub; x += *step) {
      if (--budget < 0)
        return false;
      vals[l.iv] = x;
      if (!enumerate(loops, li + 1, vals, body))
        return false;
      if (carried.empty())
        continue;
      Operation *yield = forOp.getBody()->getTerminator();
      SmallVector<std::optional<int64_t>> next;
      for (auto [arg, init] : carried)
        next.push_back(
            eval(yield->getOperand(cast<BlockArgument>(arg).getArgNumber() - 1),
                 vals));
      for (auto [c, x] : llvm::zip(carried, next))
        bind(c.first, x);
    }
    vals.erase(l.iv);
    for (auto [arg, init] : carried)
      vals.erase(arg);
    return true;
  }
};

// The kernel argument `memrefOperand` is passed as, if it is passed once: the
// analysis follows one argument, and a buffer passed twice is accessed
// through both.
Value singleTiedArgument(air::HerdOp herd, Value memrefOperand) {
  Value karg;
  for (unsigned i = 0; i < herd.getNumKernelOperands(); ++i) {
    if (herd.getKernelOperand(i) != memrefOperand)
      continue;
    if (karg)
      return nullptr;
    karg = herd.getKernelArgument(i);
  }
  return karg;
}

// The tile-id sizes of `herd`, if constant.
std::optional<SmallVector<int64_t>> constantHerdSizes(air::HerdOp herd) {
  SmallVector<int64_t> sizes;
  for (Value sz : herd.getSizeOperands()) {
    auto c = getConstantIntValue(sz);
    if (!c || *c <= 0)
      return std::nullopt;
    sizes.push_back(*c);
  }
  return sizes;
}
} // namespace

std::optional<bool> air::herdCoresUseDisjointElements(air::HerdOp herd,
                                                      Value memrefOperand) {
  Value karg = singleTiedArgument(herd, memrefOperand);
  auto sizes = constantHerdSizes(herd);
  if (!karg || !sizes)
    return std::nullopt;
  return HerdElementAccesses(herd, karg, *sizes).coresDisjoint();
}

std::optional<bool>
air::herdCoresMayCommunicateThroughBuffer(air::HerdOp herd,
                                          Value memrefOperand) {
  Value karg = singleTiedArgument(herd, memrefOperand);
  auto sizes = constantHerdSizes(herd);
  if (!karg || !sizes)
    return std::nullopt;
  return HerdElementAccesses(herd, karg, *sizes).coresMayCommunicate();
}

namespace {
// Whether `memref` is already a copy per core: its alloc, or the air.execute
// around it, carries air.shrinkage = true.
bool shrunkPerCore(Value memref) {
  auto marked = [](Operation *op) {
    auto attr = op->getAttrOfType<BoolAttr>("air.shrinkage");
    return attr && attr.getValue();
  };
  Operation *def = memref.getDefiningOp();
  if (!def)
    return false;
  if (marked(def))
    return true;
  auto exec = dyn_cast<air::ExecuteOp>(def);
  return exec && llvm::any_of(exec.getChildOps(),
                              [&](Operation &child) { return marked(&child); });
}

// Whether the cores of `herd` may communicate through an L1 operand other
// than `memrefOperand` that is not already a copy per core.
bool herdCoresShareAnotherBuffer(air::HerdOp herd, Value memrefOperand) {
  for (Value operand : herd.getKernelOperands()) {
    auto ty = dyn_cast<MemRefType>(operand.getType());
    if (operand == memrefOperand || !ty || !air::isL1(ty) ||
        shrunkPerCore(operand))
      continue;
    if (air::herdCoresMayCommunicateThroughBuffer(herd, operand).value_or(true))
      return true;
  }
  return false;
}
} // namespace

std::optional<bool> air::herdCoresWriteBeforeReading(air::HerdOp herd,
                                                     Value memrefOperand) {
  Value karg = singleTiedArgument(herd, memrefOperand);
  auto sizes = constantHerdSizes(herd);
  if (!karg || !sizes)
    return std::nullopt;
  return HerdElementAccesses(herd, karg, *sizes).coresWriteBeforeReading();
}

namespace {
using Window = HerdElementAccesses::Window;

// Adds to `windows` those of the reads of the L1 buffer passed to `herd` as
// `memrefOperand` that each core writes before (see coresWriteBeforeReading).
void readWindows(air::HerdOp herd, Value memrefOperand,
                 SmallVectorImpl<Window> &windows) {
  Value karg = singleTiedArgument(herd, memrefOperand);
  auto sizes = constantHerdSizes(herd);
  if (karg && sizes)
    (void)HerdElementAccesses(herd, karg, *sizes)
        .coresWriteBeforeReading(&windows);
}

// Whether `w` runs `choice`, an op holding its read, at most once.
bool runsOnce(Window w, Operation *choice) {
  if (choice->isProperAncestor(w.at))
    return true;
  for (Operation *op = choice; op != w.at;) {
    op = op->getParentOp();
    if (isa<LoopLikeOpInterface>(op))
      return false;
  }
  return true;
}

// Whether the reads of `a` and `b` are in different branches of a choice
// that each window runs at most once: no core runs both windows.
bool inOtherBranches(Window a, Window b) {
  Operation *choice = a.read->getParentOp();
  while (choice && !choice->isAncestor(b.read))
    choice = choice->getParentOp();
  if (!choice ||
      !isa<scf::IfOp, scf::IndexSwitchOp, affine::AffineIfOp>(choice))
    return false;
  auto branch = [&](Operation *op) {
    while (op->getParentOp() != choice)
      op = op->getParentOp();
    return op->getParentRegion();
  };
  return branch(a.read) != branch(b.read) && runsOnce(a, choice) &&
         runsOnce(b, choice);
}

// Whether two windows may overlap when the core runs: in the deepest block
// holding both, a window nested in an op stands for the whole op, and a loop
// around both repeats them in the same order every iteration.
bool windowsOverlap(Window a, Window b) {
  if (inOtherBranches(a, b))
    return false;
  Block *block = a.at->getBlock();
  while (block && !block->findAncestorOpInBlock(*b.at)) {
    Operation *parent = block->getParentOp();
    block = parent ? parent->getBlock() : nullptr;
  }
  if (!block)
    return true;
  auto span = [&](Window w) -> std::pair<Operation *, Operation *> {
    if (w.at->getBlock() == block)
      return {w.from, w.at};
    Operation *op = block->findAncestorOpInBlock(*w.at);
    return {op, op};
  };
  auto [a0, a1] = span(a);
  auto [b0, b1] = span(b);
  return !(a1->isBeforeInBlock(b0) || b1->isBeforeInBlock(a0));
}

// Whether one of `memrefOperand`'s windows, with the windows that overlap it
// directly or through each other, makes a stretch where the core both sends
// and receives. The windows are those of the reads of `memrefOperand`, and of
// the herd's other L1 buffers except those already a copy per core
// (air.shrinkage), that each core writes before. Copies per core behave as the
// shared buffers do only if each core runs every such stretch without hearing
// from another core in between.
bool crossingWindowsHearOtherCores(air::HerdOp herd, Value memrefOperand) {
  SmallVector<Window, 8> all;
  readWindows(herd, memrefOperand, all);
  size_t ours = all.size();
  for (Value operand : herd.getKernelOperands()) {
    auto ty = dyn_cast<MemRefType>(operand.getType());
    if (operand != memrefOperand && ty && air::isL1(ty) &&
        !shrunkPerCore(operand))
      readWindows(herd, operand, all);
  }
  // each set of windows overlapping one another, once
  SmallVector<bool> seen(all.size(), false);
  for (size_t i = 0; i < ours; ++i) {
    if (seen[i])
      continue;
    SmallVector<size_t> set = {i};
    seen[i] = true;
    for (size_t k = 0; k < set.size(); ++k)
      for (size_t j = 0; j < all.size(); ++j)
        if (!seen[j] && windowsOverlap(all[set[k]], all[j])) {
          seen[j] = true;
          set.push_back(j);
        }
    bool put = false, get = false;
    for (size_t j : set)
      HerdElementAccesses::channelsBetween(all[j].from, all[j].at, all[j].read,
                                           put, get);
    if (put && get)
      return true;
  }
  return false;
}
} // namespace

bool air::herdBufferIsPerCoreScratch(air::HerdOp herd, Value memrefOperand) {
  if (!air::herdCoresWriteBeforeReading(herd, memrefOperand).value_or(false))
    return false;
  // A copy per core loses what the cores leave in the buffer, so nothing in
  // the herd's function may read it after the herd, unless it too writes it
  // first. Users outside that function are not program order after the herd.
  auto func = herd->getParentOfType<FunctionOpInterface>();
  for (Operation *user : memrefOperand.getUsers()) {
    if (user == herd.getOperation() || isa<memref::DeallocOp>(user) ||
        (func && !func->isAncestor(user)))
      continue;
    auto other = dyn_cast<air::HerdOp>(user);
    if (!other ||
        !air::herdCoresWriteBeforeReading(other, memrefOperand).value_or(false))
      return false;
  }
  return !herdCoresShareAnotherBuffer(herd, memrefOperand) &&
         !crossingWindowsHearOtherCores(herd, memrefOperand);
}

unsigned air::dmaDstOwnSliceDims(air::DmaMemcpyNdOp dma) {
  auto herd = dma->getParentOfType<air::HerdOp>();
  auto arg = dyn_cast_if_present<BlockArgument>(dma.getDstMemref());
  if (!herd || !arg || !herd.getTiedKernelOperand(arg) ||
      !air::isL1(cast<BaseMemRefType>(arg.getType())))
    return 0;
  // Whether `v` is computed from the herd ids alone, by pure ops in the herd,
  // air.execute included.
  auto fromHerdIds = [&](Value v) {
    SmallVector<Value> worklist{v};
    llvm::SmallPtrSet<Value, 8> seen;
    bool anyId = false;
    while (!worklist.empty()) {
      Value w = worklist.pop_back_val();
      if (!seen.insert(w).second)
        continue;
      if (llvm::is_contained(herd.getIds(), w)) {
        anyId = true;
        continue;
      }
      Operation *def = w.getDefiningOp();
      if (!def || !herd->isProperAncestor(def))
        return false;
      if (auto exec = dyn_cast<air::ExecuteOp>(def)) {
        auto result = dyn_cast<OpResult>(w);
        if (!result || result.getResultNumber() == 0)
          return false;
        for (Operation &op : exec.getChildOps())
          if (!isa<air::ExecuteTerminatorOp>(op) && !mlir::isPure(&op))
            return false;
        worklist.push_back(exec.getRegion().front().getTerminator()->getOperand(
            result.getResultNumber() - 1));
        continue;
      }
      if (def->getNumRegions() || !mlir::isPure(def))
        return false;
      worklist.append(def->operand_begin(), def->operand_end());
    }
    return anyId;
  };
  auto memcpy = cast<air::MemcpyInterface>(dma.getOperation());
  unsigned dims = 0;
  for (auto [offset, size] :
       llvm::zip(memcpy.getMixedDstOffsets(), memcpy.getMixedDstSizes())) {
    auto v = dyn_cast_if_present<Value>(offset);
    if (getConstantIntValue(size) != 1 || !v || !fromHerdIds(v))
      break;
    dims++;
  }
  return dims;
}

bool air::herdBufferHasCrossCoreDependence(air::HerdOp herd,
                                           Value memrefOperand) {
  auto memrefTy = dyn_cast<MemRefType>(memrefOperand.getType());
  if (!memrefTy || !air::isL1(memrefTy) ||
      !herd.getTiedKernelArgument(memrefOperand))
    return false;
  // With one core, one buffer is that core's own; and a buffer marked
  // air.shrinkage is already a copy per core.
  auto sizes = constantHerdSizes(herd);
  if ((sizes && computeProduct(*sizes) <= 1) || shrunkPerCore(memrefOperand))
    return false;
  // An L1 buffer allocated outside the herd is one buffer the cores share. It
  // is a copy per core only when that cannot be told apart from sharing it:
  // no core touches an element another core writes, or each core writes all
  // of it before reading it and reads it only in between (a scratch buffer
  // hoisted out of the herd). Otherwise it stays shared.
  return !air::herdCoresUseDisjointElements(herd, memrefOperand)
              .value_or(false) &&
         !air::herdBufferIsPerCoreScratch(herd, memrefOperand);
}

// Get the parent air.hierarchy op of a tile id
air::HierarchyInterface air::getHierarchyArgOwner(Value val) {
  auto ivArg = llvm::dyn_cast_if_present<BlockArgument>(val);
  if (!ivArg)
    return air::HierarchyInterface();
  if (!ivArg.getOwner()) {
    val.getDefiningOp()->emitOpError("unlinked block argument");
    return air::HierarchyInterface();
  }
  auto *containingOp = ivArg.getOwner()->getParentOp();
  return dyn_cast_if_present<air::HierarchyInterface>(containingOp);
}

std::optional<int64_t>
air::getAffineApplyCoefficient(affine::AffineApplyOp applyOp, Value v) {
  AffineMap map = applyOp.getAffineMap();
  if (map.getNumResults() != 1)
    return std::nullopt;
  // Flattened as [dims..., symbols..., locals..., constant]. A mod or div adds
  // a local column, so a linear map has exactly one entry per input plus one.
  std::vector<SmallVector<int64_t, 8>> flat;
  if (failed(getFlattenedAffineExprs(map, &flat)) ||
      flat[0].size() != map.getNumInputs() + 1)
    return std::nullopt;
  int64_t coefficient = 0;
  for (auto [pos, operand] : llvm::enumerate(applyOp.getMapOperands()))
    if (operand == v)
      coefficient += flat[0][pos];
  return coefficient;
}

// Get a static scf.for trip count as int
std::optional<int64_t> air::getStaticScfForTripCountAsInt(scf::ForOp for_op) {
  std::optional<APInt> tripCount = for_op.getStaticTripCount();
  if (!tripCount)
    return std::nullopt;
  return tripCount->getZExtValue();
}

// Get a static affine.for trip count as int
std::optional<int64_t>
air::getStaticAffineForTripCountAsInt(affine::AffineForOp for_op) {
  return affine::getConstantTripCount(for_op);
}

// Whether `x` is a value of the integer or index type `t`, read as signed
// (an index as 64 bits).
static bool fitsSigned(int64_t x, Type t) {
  unsigned w = t.isIndex() ? 64 : t.getIntOrFloatBitWidth();
  return w >= 64 ||
         (x >= -(int64_t(1) << (w - 1)) && x <= (int64_t(1) << (w - 1)) - 1);
}

// The value of the integer or index `v` given the values `env` of some
// induction variables: a constant, one of them, or arith / affine.apply
// arithmetic on those, all read as signed. None if anything else feeds it,
// or where the IR's own finite-width semantics would give another value: a
// result that does not fit its type (it would wrap), a narrowing cast that
// changes the value, a zero extension of a negative value.
static std::optional<int64_t>
evalIntInEnv(Value v, const llvm::DenseMap<Value, int64_t> &env,
             int depth = 0) {
  if (auto it = env.find(v); it != env.end())
    return it->second;
  if (auto c = getConstantIntValue(v))
    return *c;
  Operation *def = v.getDefiningOp();
  if (!def || depth > 16)
    return std::nullopt;
  auto ev = [&](Value x) { return evalIntInEnv(x, env, depth + 1); };
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
          arith::ExtUIOp>(def)) {
    auto x = ev(def->getOperand(0));
    if (!x || !fitsSigned(*x, v.getType()) ||
        (isa<arith::IndexCastUIOp, arith::ExtUIOp>(def) && *x < 0))
      return std::nullopt;
    return x;
  }
  if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::MinSIOp,
          arith::MaxSIOp>(def)) {
    auto a = ev(def->getOperand(0)), b = ev(def->getOperand(1));
    if (!a || !b)
      return std::nullopt;
    int64_t r;
    if (isa<arith::AddIOp>(def)   ? llvm::AddOverflow(*a, *b, r)
        : isa<arith::SubIOp>(def) ? llvm::SubOverflow(*a, *b, r)
        : isa<arith::MulIOp>(def) ? llvm::MulOverflow(*a, *b, r)
                                  : false)
      return std::nullopt;
    if (isa<arith::MinSIOp>(def))
      r = std::min(*a, *b);
    else if (isa<arith::MaxSIOp>(def))
      r = std::max(*a, *b);
    if (!fitsSigned(r, v.getType()))
      return std::nullopt;
    return r;
  }
  if (auto ap = dyn_cast<affine::AffineApplyOp>(def)) {
    SmallVector<Attribute> operands, results;
    auto indexTy = IndexType::get(def->getContext());
    for (Value o : ap.getMapOperands()) {
      auto x = ev(o);
      if (!x)
        return std::nullopt;
      operands.push_back(IntegerAttr::get(indexTy, *x));
    }
    if (failed(ap.getAffineMap().constantFold(operands, results)) ||
        results.size() != 1)
      return std::nullopt;
    return cast<IntegerAttr>(results[0]).getInt();
  }
  return std::nullopt;
}

// The iterations of `loop` (scf.for or affine.for) given the values `env` of
// induction variables its bounds may use: (lower bound, upper bound, step).
static std::optional<std::tuple<int64_t, int64_t, int64_t>>
loopRangeInEnv(Operation *loop, const llvm::DenseMap<Value, int64_t> &env) {
  if (auto sfo = dyn_cast<scf::ForOp>(loop)) {
    // (an unsigned loop compares its bounds as unsigned: not modelled)
    if (sfo.getUnsignedCmp())
      return std::nullopt;
    auto lb = evalIntInEnv(sfo.getLowerBound(), env);
    auto ub = evalIntInEnv(sfo.getUpperBound(), env);
    auto st = evalIntInEnv(sfo.getStep(), env);
    if (!lb || !ub || !st || *st <= 0)
      return std::nullopt;
    return std::make_tuple(*lb, *ub, *st);
  }
  auto afo = cast<affine::AffineForOp>(loop);
  // a bound map's results under its operands' values: the lower bound is
  // their max, the upper their min
  auto bound = [&](AffineMap map, ValueRange ops,
                   bool lower) -> std::optional<int64_t> {
    SmallVector<Attribute> operands, results;
    auto indexTy = IndexType::get(loop->getContext());
    for (Value o : ops) {
      auto x = evalIntInEnv(o, env);
      if (!x)
        return std::nullopt;
      operands.push_back(IntegerAttr::get(indexTy, *x));
    }
    if (failed(map.constantFold(operands, results)) || results.empty())
      return std::nullopt;
    int64_t b = cast<IntegerAttr>(results[0]).getInt();
    for (Attribute r : results)
      b = lower ? std::max(b, cast<IntegerAttr>(r).getInt())
                : std::min(b, cast<IntegerAttr>(r).getInt());
    return b;
  };
  auto lb = bound(afo.getLowerBoundMap(), afo.getLowerBoundOperands(), true);
  auto ub = bound(afo.getUpperBoundMap(), afo.getUpperBoundOperands(), false);
  if (!lb || !ub)
    return std::nullopt;
  return std::make_tuple(*lb, *ub, afo.getStepAsInt());
}

// How many times the body of loops[i] (innermost last) runs over every
// iteration of loops[i .. end), each loop's bounds evaluated under the
// induction variables of the loops around it (env). Visits each iteration
// of each loop, at most `budget` in all; none past that.
static std::optional<int64_t> countLoopRuns(ArrayRef<Operation *> loops,
                                            size_t i,
                                            llvm::DenseMap<Value, int64_t> &env,
                                            int64_t &budget) {
  if (i == loops.size())
    return 1;
  auto range = loopRangeInEnv(loops[i], env);
  if (!range)
    return std::nullopt;
  auto [lb, ub, step] = *range;
  Value iv = isa<scf::ForOp>(loops[i])
                 ? cast<scf::ForOp>(loops[i]).getInductionVar()
                 : cast<affine::AffineForOp>(loops[i]).getInductionVar();
  int64_t total = 0;
  for (int64_t v = lb; v < ub; v += step) {
    if (--budget < 0)
      return std::nullopt;
    env[iv] = v;
    auto n = countLoopRuns(loops, i + 1, env, budget);
    if (!n || llvm::AddOverflow(total, *n, total))
      return std::nullopt;
  }
  env.erase(iv);
  return total;
}

std::optional<int64_t> air::getStaticTripCountInRange(Operation *inner,
                                                      Operation *outer,
                                                      bool strict) {
  int64_t trip = 1;
  bool constantBounds = true;
  // Use llvm::MulOverflow instead of __builtin_mul_overflow so the code
  // builds on MSVC (the Windows CI does not provide the GCC/Clang builtin).
  auto checkedMul = [&](int64_t factor) -> bool {
    int64_t product;
    if (llvm::MulOverflow(trip, factor, product))
      return false;
    trip = product;
    return true;
  };
  SmallVector<Operation *> loops; // innermost first
  for (Operation *p = inner ? inner->getParentOp() : nullptr; p && p != outer;
       p = p->getParentOp()) {
    if (auto sfo = dyn_cast<scf::ForOp>(p)) {
      loops.push_back(p);
      auto tc = getStaticScfForTripCountAsInt(sfo);
      if (!tc || !checkedMul(*tc))
        constantBounds = false;
    } else if (auto afo = dyn_cast<affine::AffineForOp>(p)) {
      loops.push_back(p);
      auto tc = getStaticAffineForTripCountAsInt(afo);
      if (!tc || !checkedMul(*tc))
        constantBounds = false;
    } else if (strict && !isa<air::ExecuteOp, scf::IfOp>(p)) {
      return std::nullopt;
    }
  }
  if (constantBounds)
    return trip;
  // A loop's bounds are not constants, but may follow from the induction
  // variables of the loops around it in the range (a triangular nest, `for j
  // in 0..i`): the count is then still static, the sum over those loops'
  // iterations. Bounds from anything else (a run-time value, a loop outside
  // the range) leave it unknown.
  std::reverse(loops.begin(), loops.end());
  llvm::DenseMap<Value, int64_t> env;
  int64_t budget = 1 << 16;
  return countLoopRuns(loops, 0, env, budget);
}

// Get operation's "id" attribute
int air::getIdAttr(Operation *op) {
  auto idAttr = op->getAttrOfType<IntegerAttr>("id");
  if (idAttr)
    return idAttr.getInt();
  else
    return -1;
}

// Ops renumbered with the memcpy ops: core stream ends carry an id too, which
// links them to their far ends as it does for a put or get.
static bool hasMemcpyId(Operation *op) {
  return isa<air::MemcpyInterface>(op) || air::isCoreStreamEnd(op);
}

// Re-assign operation ids for air::MemcpyInterface ops and core stream ends.
void air::renumberMemcpyIfOps(Region *region) {
  unsigned id = 0;
  region->walk([&](Operation *op) {
    if (!hasMemcpyId(op))
      return;
    op->setAttr("id", mlir::IntegerAttr::get(
                          mlir::IntegerType::get(op->getContext(), 32), ++id));
  });
}
// Re-assign operation ids for air::MemcpyInterface ops and core stream ends,
// and keep a reverse_map which recovers the original op ids.
void air::renumberMemcpyIfOps(Region *region, std::map<int, int> &reverse_map) {
  unsigned id = 0;
  region->walk([&](Operation *op) {
    if (!hasMemcpyId(op))
      return;
    // Update a reverse map for op ids
    if (auto old = op->getAttrOfType<IntegerAttr>("id"))
      reverse_map[id + 1] = old.getInt();
    op->setAttr("id", mlir::IntegerAttr::get(
                          mlir::IntegerType::get(op->getContext(), 32), ++id));
  });
}

// Return op name as string
std::string air::to_string(Operation *op) {
  return op->getName().getStringRef().str();
}

// Return mlir type name as string
std::string air::to_string(mlir::Type t) { return llvm::to_string(t); }

// Create channel name as string
std::string air::createChannelName(Operation *scope) {
  if (!scope->hasTrait<OpTrait::SymbolTable>()) {
    scope->emitOpError("has no symbol table trait");
  }
  // One scan of the symbols rather than a lookup, itself a scan, per
  // candidate name.
  llvm::StringSet<> taken;
  if (scope->getNumRegions() && !scope->getRegion(0).empty())
    for (Operation &op : scope->getRegion(0).front())
      if (auto name =
              op.getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
        taken.insert(name.getValue());
  unsigned counter = 0;
  return SymbolTable::generateSymbolName<16>(
             "channel", [&](StringRef name) { return taken.contains(name); },
             counter)
      .str()
      .str();
}

// Return memory space as string
std::string air::getMemorySpaceAsString(Value memref) {
  if (!llvm::isa<BaseMemRefType>(memref.getType())) {
    memref.getDefiningOp()->emitOpError("value returned is not a memref");
    return "";
  }
  auto ms = getMemorySpace(llvm::cast<BaseMemRefType>(memref.getType()));
  if (!ms) {
    memref.getDefiningOp()->emitOpError(
        "value returned has an unexpected memory space");
    return "";
  }
  return std::string(stringifyMemorySpace(*ms));
}

// Returns the first affine if op in block; nullptr otherwise
affine::AffineIfOp air::getAffineIfInBlock(mlir::Block *block) {
  for (auto op : block->getOps<affine::AffineIfOp>()) {
    return op;
  }
  return affine::AffineIfOp();
}

void air::collectBufferAliases(Value buffer,
                               llvm::SmallDenseSet<Value> &aliases) {
  if (!buffer)
    return;
  aliases.insert(buffer);
  SmallVector<Value> worklist{buffer};
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    for (OpOperand &use : current.getUses()) {
      Operation *user = use.getOwner();
      // A view made in an air.execute and yielded by it: the execute's
      // result is the view (result 0 is the token).
      if (auto term = dyn_cast<air::ExecuteTerminatorOp>(user)) {
        Value result =
            term->getParentOp()->getResult(use.getOperandNumber() + 1);
        if (aliases.insert(result).second)
          worklist.push_back(result);
        continue;
      }
      auto viewOp = dyn_cast_if_present<ViewLikeOpInterface>(user);
      if (!viewOp)
        continue;
      Value result = viewOp->getResult(0);
      if (aliases.insert(result).second)
        worklist.push_back(result);
    }
  }
}

// The value `v` stands for one level up: an air.execute result's yielded
// value, or the operand a hierarchy argument is tied to. Null when `v` is
// neither, or is an execute's token or an argument with no tied operand.
static Value throughExecuteOrHierarchy(Value v) {
  if (auto exec = dyn_cast_if_present<air::ExecuteOp>(v.getDefiningOp())) {
    // air.execute yields (token, results...); result i of the op is operand i
    // of the terminator, which has no token.
    unsigned idx = cast<OpResult>(v).getResultNumber();
    Operation *term = exec.getRegion().front().getTerminator();
    if (idx == 0 || idx - 1 >= term->getNumOperands())
      return {};
    return term->getOperand(idx - 1);
  }
  if (auto bbArg = dyn_cast<BlockArgument>(v))
    if (auto hier = dyn_cast_if_present<air::HierarchyInterface>(
            bbArg.getOwner()->getParentOp()))
      return hier.getTiedKernelOperand(bbArg);
  return {};
}

Value air::resolveBufferRoot(Value v) {
  // Bounded rather than while(true): the walk is up an SSA def chain, which is
  // acyclic, but a malformed hierarchy arg mapping could still cycle. Prefer a
  // slightly-too-shallow answer to hanging the compiler.
  for (unsigned step = 0; v && step < 64; ++step) {
    if (auto view =
            dyn_cast_if_present<ViewLikeOpInterface>(v.getDefiningOp())) {
      v = view.getViewSource();
      continue;
    }
    Value up = throughExecuteOrHierarchy(v);
    if (!up)
      return v;
    v = up;
  }
  return v;
}

BlockArgument air::getScalarSourceArg(Value v,
                                      SmallVectorImpl<Operation *> *chain) {
  SmallVector<Operation *> ops;
  // Bounded for the same reason as resolveBufferRoot.
  for (unsigned step = 0; v && step < 64; ++step) {
    if (Value up = throughExecuteOrHierarchy(v)) {
      v = up;
      continue;
    }
    Operation *def = v.getDefiningOp();
    if (!def) {
      auto arg = cast<BlockArgument>(v);
      Operation *owner = arg.getOwner()->getParentOp();
      bool sequence = isa<func::FuncOp>(owner);
#ifdef AIR_ENABLE_AIE
      // (a runtime sequence holds the function's body after airrt-to-npu)
      sequence |= isa<AIE::RuntimeSequenceOp>(owner);
#endif
      if (!sequence) // an induction variable, or a region we cannot see through
        return {};
      if (chain)
        chain->append(ops.rbegin(), ops.rend());
      return arg;
    }
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::TruncIOp,
            arith::ExtUIOp, arith::ExtSIOp, arith::BitcastOp>(def)) {
      ops.push_back(def);
      v = def->getOperand(0);
      continue;
    }
    if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivUIOp,
             arith::DivSIOp, arith::ShRUIOp, arith::ShRSIOp, arith::ShLIOp,
             arith::AndIOp>(def))
      return {};
    Value lhs = def->getOperand(0), rhs = def->getOperand(1);
    bool lhsConst = matchPattern(lhs, m_Constant());
    bool rhsConst = matchPattern(rhs, m_Constant());
    if (lhsConst == rhsConst)
      return {};
    ops.push_back(def);
    v = lhsConst ? rhs : lhs;
  }
  return {};
}

static bool opAccess(Operation *op, const llvm::SmallDenseSet<Value> &aliases,
                     bool &reads, bool &writes, int depth);

static void funcArgAccess(func::FuncOp callee, unsigned idx, bool &reads,
                          bool &writes, int depth);

// What `call` does with its operand `idx` (getCallOperandAccess), `depth`
// calls deep.
static void callOperandAccess(CallOpInterface call, unsigned idx, bool &reads,
                              bool &writes, int depth) {
  auto callee = dyn_cast_if_present<func::FuncOp>(call.resolveCallable());
  if (!callee || callee.isExternal() || depth > 8) {
    int last = -1;
    for (int i = call->getNumOperands() - 1; i >= 0; --i)
      if (isa<MemRefType>(call->getOperand(i).getType())) {
        last = i;
        break;
      }
    (static_cast<int>(idx) == last ? writes : reads) = true;
    return;
  }
  funcArgAccess(callee, idx, reads, writes, depth);
}

// What the body of `callee` does with its argument `idx`
// (getFuncArgAccess), `depth` calls deep.
static void funcArgAccess(func::FuncOp callee, unsigned idx, bool &reads,
                          bool &writes, int depth) {
  // The buffer's aliases in the callee: its views, and where a loop or a
  // branch passes it on (an scf.for's iter_arg and result, an scf.if's
  // result, a select). Passed on anywhere else (a return, another region
  // op), what is done with it is not known: it may be read and written.
  llvm::SmallDenseSet<Value> aliases;
  SmallVector<Value> seeds{callee.getArgument(idx)};
  bool unknown = false;
  while (!seeds.empty() && !unknown) {
    Value seed = seeds.pop_back_val();
    if (aliases.contains(seed))
      continue;
    llvm::SmallDenseSet<Value> views;
    air::collectBufferAliases(seed, views);
    for (Value v : views) {
      aliases.insert(v);
      for (OpOperand &use : v.getUses()) {
        Operation *user = use.getOwner();
        unsigned n = use.getOperandNumber();
        if (isa<ViewLikeOpInterface, CallOpInterface, air::ExecuteTerminatorOp>(
                user))
          continue;
        if (auto loop = dyn_cast<scf::ForOp>(user)) {
          if (n < loop.getNumControlOperands()) {
            unknown = true;
            continue;
          }
          unsigned i = n - loop.getNumControlOperands();
          seeds.push_back(loop.getRegionIterArgs()[i]);
          seeds.push_back(loop.getResult(i));
        } else if (auto yield = dyn_cast<scf::YieldOp>(user)) {
          Operation *parent = yield->getParentOp();
          if (auto loop = dyn_cast<scf::ForOp>(parent)) {
            seeds.push_back(loop.getRegionIterArgs()[n]);
            seeds.push_back(loop.getResult(n));
          } else if (isa<scf::IfOp>(parent)) {
            seeds.push_back(parent->getResult(n));
          } else {
            unknown = true;
          }
        } else if (isa<arith::SelectOp>(user)) {
          seeds.push_back(user->getResult(0));
        } else if (user->hasTrait<OpTrait::ReturnLike>() ||
                   isa<RegionBranchTerminatorOpInterface,
                       RegionBranchOpInterface>(user) ||
                   llvm::any_of(user->getResultTypes(),
                                llvm::IsaPred<BaseMemRefType>)) {
          unknown = true;
        }
      }
    }
  }
  if (unknown) {
    reads = writes = true;
    return;
  }
  callee.walk(
      [&](Operation *op) { opAccess(op, aliases, reads, writes, depth + 1); });
}

// Whether `op` accesses one of `aliases`, adding how to `reads` and `writes`
// (getOpAccess), the calls it makes `depth` calls deep.
static bool opAccess(Operation *op, const llvm::SmallDenseSet<Value> &aliases,
                     bool &reads, bool &writes, int depth) {
  bool accesses = false;
  for (Value alias : aliases) {
    if (mlir::hasEffect<MemoryEffects::Write>(op, alias))
      accesses = writes = true;
    if (mlir::hasEffect<MemoryEffects::Read>(op, alias))
      accesses = reads = true;
  }
  if (auto call = dyn_cast<CallOpInterface>(op))
    for (auto [i, v] : llvm::enumerate(call->getOperands()))
      if (aliases.contains(v)) {
        bool r = false, w = false;
        callOperandAccess(call, i, r, w, depth);
        accesses |= r || w;
        reads |= r;
        writes |= w;
      }
  return accesses;
}

void air::getCallOperandAccess(CallOpInterface call, unsigned idx, bool &reads,
                               bool &writes) {
  callOperandAccess(call, idx, reads, writes, 0);
}

void air::getFuncArgAccess(func::FuncOp fn, unsigned idx, bool &reads,
                           bool &writes) {
  funcArgAccess(fn, idx, reads, writes, 0);
}

bool air::getOpAccess(Operation *op, const llvm::SmallDenseSet<Value> &aliases,
                      bool &reads, bool &writes) {
  return opAccess(op, aliases, reads, writes, 0);
}

bool air::sinkIntoRegion(RewriterBase &rewriter, Region &region,
                         llvm::function_ref<bool(Operation *)> sink) {
  Operation *parent = region.getParentOp();
  Block *body = &region.front();
  auto inside = [&](OpOperand &u) {
    return parent->isProperAncestor(u.getOwner());
  };
  bool any = false;
  for (bool again = true; again;) {
    again = false;
    llvm::SetVector<Value> used;
    getUsedValuesDefinedAbove(region, used);
    for (Value v : used) {
      Operation *def = v.getDefiningOp();
      if (!def || def->getNumResults() != 1 || !sink(def))
        continue;
      // (each sunk op goes first, so the ops it uses, sunk after it, go
      // before it)
      if (llvm::all_of(def->getUses(), inside)) {
        rewriter.moveOpBefore(def, body, body->begin());
      } else {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(body);
        Value copy = rewriter.clone(*def)->getResult(0);
        // (each use in place: a dialect conversion's rewriter replaces only
        // all of a value's uses)
        for (OpOperand &u : llvm::make_early_inc_range(v.getUses()))
          if (inside(u))
            rewriter.modifyOpInPlace(u.getOwner(), [&] { u.set(copy); });
      }
      any = again = true;
      break;
    }
  }
  return any;
}

bool air::isCoreStreamEnd(Operation *op) {
  return isa_and_present<air::ChannelStreamGetOp, air::ChannelStreamPutOp>(op);
}

air::ChannelOp air::getChannelDeclarationOfEnd(air::ChannelEndInterface end) {
  if (!end)
    return air::ChannelOp();
  if (auto *cache = ChannelLookupCacheScope::active()) {
    for (Operation *parent = end->getParentOp(); parent;
         parent = parent->getParentOp())
      if (parent->hasTrait<OpTrait::SymbolTable>())
        if (auto chanOp = cache->lookupDeclaration(parent, end.getChanName()))
          return chanOp;
    return air::ChannelOp();
  }
  return SymbolTable::lookupNearestSymbolFrom<air::ChannelOp>(
      end.getOperation(),
      StringAttr::get(end->getContext(), end.getChanName()));
}

std::vector<Operation *> air::getChannelEnds(air::ChannelOp channel, bool puts,
                                             Operation *scope) {
  if (!channel)
    return {};
  if (!scope)
    scope = channel->getParentOfType<ModuleOp>();
  auto name =
      channel->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
  if (auto *cache = ChannelLookupCacheScope::active()) {
    auto ends = cache->indexFor(scope).getEnds(name.getValue(), puts);
    return std::vector<Operation *>(ends.begin(), ends.end());
  }
  std::vector<Operation *> ends;
  scope->walk<WalkOrder::PreOrder>([&](air::ChannelEndInterface end) {
    bool isPut = isa<air::ChannelPutOp, air::ChannelStreamPutOp>(end);
    if (isPut == puts && end.getChanName() == name.getValue())
      ends.push_back(end.getOperation());
  });
  return ends;
}

std::vector<Operation *>
air::getTheOtherChannelEnds(air::ChannelEndInterface end) {
  bool isPut = isa<air::ChannelPutOp, air::ChannelStreamPutOp>(end);
  return getChannelEnds(getChannelDeclarationOfEnd(end), !isPut);
}

// Get channel declaration through channel symbol
air::ChannelOp
air::getChannelDeclarationThroughSymbol(air::ChannelInterface op) {
  if (!op)
    return air::ChannelOp();
  Operation *parent = op;
  while ((parent = parent->getParentOp())) {
    if (parent->hasTrait<OpTrait::SymbolTable>()) {
      if (auto *cache = ChannelLookupCacheScope::active()) {
        if (auto chanOp = cache->lookupDeclaration(parent, op.getChanName()))
          return chanOp;
        continue;
      }
      auto st = mlir::SymbolTable::lookupSymbolIn(parent, op.getChanName());
      if (auto chanOp = dyn_cast_if_present<air::ChannelOp>(st))
        return chanOp;
    }
  }
  return air::ChannelOp();
}

llvm::DenseSet<StringRef> air::getChannelsStartedByCores(Operation *root) {
  llvm::DenseSet<StringRef> names;
  root->walk([&](air::ChannelIssueOp issue) {
    if (issue->getParentOfType<air::HerdOp>())
      names.insert(issue.getChanName());
  });
  return names;
}

int64_t air::getLinearOffset(ArrayRef<int64_t> offsets,
                             ArrayRef<int64_t> strides) {
  if (offsets.size() != strides.size())
    llvm::reportFatalInternalError(
        "getLinearOffset: offsets and strides differ in length");
  int64_t offset = 0;
  for (auto [o, s] : llvm::zip_equal(offsets, strides))
    offset += o * s;
  return offset;
}

int64_t air::getRefeedCount(Operation *op) {
  if (!op)
    return 1;
  auto rc = op->getAttrOfType<IntegerAttr>(air::attrs::RefeedCount);
  if (!rc)
    return 1;
  int64_t n = rc.getInt();
  if (n <= 1)
    return 1;
  // The count sizes/initializes 32-bit AIE semaphore locks (allocateLockOp
  // init, UseLockOp acquire/release). A value that does not fit int32 is
  // malformed IR; narrowing it would silently mis-synchronize or deadlock the
  // DMA. Guard here
  // -- the single reader -- so every caller's narrowing cast is safe. Falling
  // back to 1 (no re-feed) is the safe default; warn so it is not missed.
  if (n > std::numeric_limits<int32_t>::max()) {
    op->emitWarning("air.refeed_count ")
        << n << " exceeds the 32-bit lock range; ignoring (treating as 1)";
    return 1;
  }
  return n;
}

int64_t air::getRefeedCount(air::ChannelInterface op) {
  if (!op)
    return 1;
  // A get's own count is the rounds it receives into one place
  // (foldForLoopNestAsExtendedSizesAndStrides), not a re-feed: a memtile's
  // descriptor repeats for them with no count of its own. A get reads its
  // channel's count.
  if (isa<air::ChannelGetOp>(op.getOperation()))
    return getRefeedCount(
        getChannelDeclarationThroughSymbol(op).getOperation());
  // Per-emission override on the put takes precedence over the
  // channel-level declaration. An EXPLICIT per-emission integer attribute wins
  // for ANY value (including 1), so a shared channel's re-feed default can be
  // locally disabled on a specific emission (e.g. a value-1 re-broadcast that
  // must not inherit the channel's count). Require an IntegerAttr (not just
  // hasAttr) so a malformed/wrong-typed attribute falls through to the channel
  // declaration rather than silently disabling the re-feed.
  if (op.getOperation()->getAttrOfType<IntegerAttr>(air::attrs::RefeedCount))
    return getRefeedCount(op.getOperation());
  return getRefeedCount(getChannelDeclarationThroughSymbol(op).getOperation());
}

// --- air::ChannelIndex --------------------------------------------------
// One walk of `scope`, bucketing every channel put/get by its symbol name.
// Same traversal order as getChannel{Put,Get}OpThroughSymbol so puts[0]/gets[0]
// agree between the two.
void air::ChannelIndex::rebuild(Operation *scope) {
  clear();
  if (!scope)
    return;
  scope->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto put = dyn_cast<air::ChannelPutOp>(op))
      puts[put.getChanName()].push_back(put);
    else if (auto get = dyn_cast<air::ChannelGetOp>(op))
      gets[get.getChanName()].push_back(get);
    if (auto end = dyn_cast<air::ChannelEndInterface>(op)) {
      bool sends = isa<air::ChannelPutOp, air::ChannelStreamPutOp>(op);
      (sends ? sendEnds : receiveEnds)[end.getChanName()].push_back(op);
    }
  });
  builtScope = scope;
}

void air::ChannelIndex::clear() {
  puts.clear();
  gets.clear();
  sendEnds.clear();
  receiveEnds.clear();
  builtScope = nullptr;
}

ArrayRef<Operation *> air::ChannelIndex::getEnds(StringRef channelName,
                                                 bool puts) const {
  auto &ends = puts ? sendEnds : receiveEnds;
  auto it = ends.find(channelName);
  if (it == ends.end())
    return {};
  return it->second;
}

ArrayRef<air::ChannelPutOp>
air::ChannelIndex::getPuts(StringRef channelName) const {
  auto it = puts.find(channelName);
  if (it == puts.end())
    return {};
  return it->second;
}

ArrayRef<air::ChannelGetOp>
air::ChannelIndex::getGets(StringRef channelName) const {
  auto it = gets.find(channelName);
  if (it == gets.end())
    return {};
  return it->second;
}

ArrayRef<air::ChannelPutOp>
air::ChannelIndex::getPuts(air::ChannelOp channel) const {
  if (!channel)
    return {};
  return getPuts(
      channel->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName())
          .getValue());
}

ArrayRef<air::ChannelGetOp>
air::ChannelIndex::getGets(air::ChannelOp channel) const {
  if (!channel)
    return {};
  return getGets(
      channel->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName())
          .getValue());
}

static thread_local air::ChannelLookupCacheScope *activeChannelLookupCache =
    nullptr;

air::ChannelLookupCacheScope::ChannelLookupCacheScope() {
  if (activeChannelLookupCache)
    llvm::reportFatalInternalError("ChannelLookupCacheScope does not nest");
  activeChannelLookupCache = this;
}

air::ChannelLookupCacheScope::~ChannelLookupCacheScope() {
  activeChannelLookupCache = nullptr;
}

air::ChannelLookupCacheScope *air::ChannelLookupCacheScope::active() {
  return activeChannelLookupCache;
}

air::ChannelOp
air::ChannelLookupCacheScope::lookupDeclaration(Operation *symbolTable,
                                                StringRef name) {
  auto [it, inserted] = decls.try_emplace({symbolTable, name}, nullptr);
  if (inserted)
    it->second = mlir::SymbolTable::lookupSymbolIn(symbolTable, name);
  return dyn_cast_if_present<air::ChannelOp>(it->second);
}

const air::ChannelIndex &
air::ChannelLookupCacheScope::indexFor(Operation *scope) {
  auto &index = indexes[scope];
  if (!index)
    index = std::make_unique<ChannelIndex>(scope);
  return *index;
}

// Get ChannelPutOp through ChannelOp
std::vector<air::ChannelPutOp>
air::getChannelPutOpThroughSymbol(air::ChannelOp channel, Operation *scope) {

  if (!channel)
    return {};
  if (!scope)
    scope = channel->getParentOfType<ModuleOp>();

  if (auto *cache = ChannelLookupCacheScope::active()) {
    auto puts = cache->indexFor(scope).getPuts(channel);
    return std::vector<ChannelPutOp>(puts.begin(), puts.end());
  }
  auto attr =
      channel->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
  std::vector<ChannelPutOp> channelPuts;
  // Plain pre-order walk: collecting puts by symbol name does not depend on
  // dominance order, and ForwardDominanceIterator makes each walk cost orders
  // of magnitude more than the traversal itself. For structured control flow
  // (single-block regions) the visit order is unchanged; callers that index
  // puts[0] therefore see the same op.
  scope->walk<WalkOrder::PreOrder>([&](air::ChannelPutOp put) {
    if (put.getChanName() == attr)
      channelPuts.push_back(put);
  });

  return channelPuts;
}

// Get ChannelGetOps through ChannelOp
std::vector<air::ChannelGetOp>
air::getChannelGetOpThroughSymbol(air::ChannelOp channel, Operation *scope) {

  if (!channel)
    return {};
  if (!scope)
    scope = channel->getParentOfType<ModuleOp>();

  if (auto *cache = ChannelLookupCacheScope::active()) {
    auto gets = cache->indexFor(scope).getGets(channel);
    return std::vector<ChannelGetOp>(gets.begin(), gets.end());
  }
  auto attr =
      channel->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
  std::vector<ChannelGetOp> channelGets;
  // See getChannelPutOpThroughSymbol: dominance ordering is not needed here.
  scope->walk<WalkOrder::PreOrder>([&](air::ChannelGetOp get) {
    if (get.getChanName() == attr)
      channelGets.push_back(get);
  });

  return channelGets;
}

// Get the other channel op through channel symbol
std::vector<air::ChannelGetOp>
air::getTheOtherChannelOpThroughSymbol(air::ChannelPutOp put) {
  auto channel_op = getChannelDeclarationThroughSymbol(
      dyn_cast_if_present<air::ChannelInterface>(put.getOperation()));
  return getChannelGetOpThroughSymbol(channel_op);
}

// Get channel type from air.channel_interface ops.
// Endpoint identity for a chain-buffer memcpy: (channel symbol, constant
// indices). Returns nullopt if the op is not a channel endpoint, or if any
// bundle index is non-constant -- such endpoints cannot be proven equal to any
// other, so they must NOT be deduped. Collapsing distinct endpoints would
// undercount writers/readers and mis-size the chain.
using ChainEndpointKey = std::pair<StringRef, SmallVector<int64_t, 4>>;
static std::optional<ChainEndpointKey>
getChainEndpointKey(Operation *memcpyOp) {
  auto chan = dyn_cast_if_present<air::ChannelInterface>(memcpyOp);
  if (!chan)
    return std::nullopt;
  SmallVector<int64_t, 4> idx;
  for (auto v : chan.getIndices()) {
    auto c = getConstantIntValue(v);
    if (!c)
      return std::nullopt;
    idx.push_back(*c);
  }
  return ChainEndpointKey{chan.getChanName(), idx};
}

SmallVector<Operation *> air::getOrderedChainEndpoints(Value memref,
                                                       bool writers) {
  SmallVector<Operation *> stages;
  llvm::SetVector<ChainEndpointKey> seenKeys;
  if (!memref)
    return stages;
  for (auto user : memref.getUsers()) {
    auto memcpyOp = dyn_cast<air::MemcpyInterface>(user);
    if (!memcpyOp)
      continue;
    bool isWriter = (memref == memcpyOp.getDstMemref());
    bool isReader = (memref == memcpyOp.getSrcMemref());
    if ((writers && !isWriter) || (!writers && !isReader))
      continue;
    auto key = getChainEndpointKey(user);
    // Dedupe only provably-equal keyed endpoints; everything else is its own
    // stage. Dedup absorbs the scf.for unroll / ping-pong duplication that
    // would otherwise inflate the fan-in/out counts.
    if (!key || seenKeys.insert(*key))
      stages.push_back(user);
  }
  return stages;
}

void air::classifyChainBuffer(Value memref, int &numWriters, int &numReaders) {
  numWriters = getOrderedChainEndpoints(memref, /*writers=*/true).size();
  numReaders = getOrderedChainEndpoints(memref, /*writers=*/false).size();
}

bool air::chainStagesMoveOncePerFill(Value memref) {
  SmallVector<Operation *> users;
  for (auto user : memref.getUsers())
    if (isa<air::MemcpyInterface>(user))
      users.push_back(user);
  if (users.empty())
    return true;
  // Transfers per fill count each op by the trips of the loops around it that
  // are not around them all: the loops they share run fills and stages
  // alike. A loop of unknown trip count there leaves it undecided.
  llvm::SmallPtrSet<Operation *, 8> shared;
  for (Operation *p = users.front()->getParentOp(); p; p = p->getParentOp())
    shared.insert(p);
  for (Operation *u : llvm::drop_begin(users)) {
    llvm::SmallPtrSet<Operation *, 8> mine;
    for (Operation *p = u->getParentOp(); p; p = p->getParentOp())
      mine.insert(p);
    llvm::set_intersect(shared, mine);
  }
  llvm::DenseMap<Operation *, int64_t> times;
  for (Operation *u : users) {
    int64_t n = 1;
    for (Operation *p = u->getParentOp(); p && !shared.contains(p);
         p = p->getParentOp()) {
      if (auto f = dyn_cast<scf::ForOp>(p)) {
        auto trips = f.getStaticTripCount();
        if (!trips)
          return true;
        n *= trips->getSExtValue();
      } else if (isa<LoopLikeOpInterface>(p)) {
        return true;
      }
    }
    times[u] = n;
  }
  // Transfers per stage key on each side; an unkeyed endpoint is a stage of
  // its own.
  auto perStage = [&](bool writers) {
    SmallVector<int64_t> counts;
    SmallVector<ChainEndpointKey> keys;
    for (Operation *user : users) {
      auto memcpyOp = cast<air::MemcpyInterface>(user);
      bool isWriter = (memref == memcpyOp.getDstMemref());
      bool isReader = (memref == memcpyOp.getSrcMemref());
      if ((writers && !isWriter) || (!writers && !isReader))
        continue;
      auto key = getChainEndpointKey(user);
      auto it = key ? llvm::find(keys, *key) : keys.end();
      if (key && it != keys.end()) {
        counts[it - keys.begin()] += times[user];
        continue;
      }
      keys.push_back(key ? *key : ChainEndpointKey{});
      counts.push_back(times[user]);
    }
    return counts;
  };
  SmallVector<int64_t> w = perStage(true), r = perStage(false);
  // The single side's transfers are the fills (or drains); each stage of the
  // many side must move the buffer once for each.
  auto matches = [](ArrayRef<int64_t> one, ArrayRef<int64_t> many) {
    int64_t fills = one.empty() ? 0 : one.front();
    return llvm::all_of(many, [&](int64_t n) { return n == fills; });
  };
  if (w.size() == 1)
    return matches(w, r);
  if (r.size() == 1)
    return matches(r, w);
  return true;
}

bool air::sameChannelTransfer(Operation *a, Operation *b, bool sameChannel) {
  auto ca = dyn_cast<air::ChannelInterface>(a);
  auto cb = dyn_cast<air::ChannelInterface>(b);
  if (!ca || !cb || isa<air::ChannelPutOp>(a) != isa<air::ChannelPutOp>(b))
    return false;
  if (sameChannel && ca.getChanName() != cb.getChanName())
    return false;
  if (ca.getMemref() != cb.getMemref())
    return false;
  auto same = [](ArrayRef<OpFoldResult> x, ArrayRef<OpFoldResult> y) {
    return x.size() == y.size() && llvm::all_of(llvm::zip(x, y), [](auto p) {
             return isEqualConstantIntOrValue(std::get<0>(p), std::get<1>(p));
           });
  };
  SmallVector<OpFoldResult> ia = getAsOpFoldResult(ca.getIndices());
  SmallVector<OpFoldResult> ib = getAsOpFoldResult(cb.getIndices());
  return same(ia, ib) && same(ca.getMixedOffsets(), cb.getMixedOffsets()) &&
         same(ca.getMixedSizes(), cb.getMixedSizes()) &&
         same(ca.getMixedStrides(), cb.getMixedStrides());
}

bool air::chainEndpointsShareStage(Operation *a, Operation *b) {
  auto ka = getChainEndpointKey(a);
  auto kb = getChainEndpointKey(b);
  return ka && kb && *ka == *kb;
}

FailureOr<StringRef> air::getChannelType(air::MemcpyInterface memcpyIfOp) {
  if (!memcpyIfOp)
    return failure();
  auto chanIfOp =
      dyn_cast_if_present<air::ChannelInterface>(memcpyIfOp.getOperation());
  if (!chanIfOp)
    return StringRef("npu_dma_stream");
  auto chanOp = getChannelDeclarationThroughSymbol(chanIfOp);
  if (chanOp) {
    return chanOp.getChannelType();
  }
  return failure();
}

// Get the other channel op through channel symbol
std::vector<air::ChannelPutOp>
air::getTheOtherChannelOpThroughSymbol(air::ChannelGetOp get) {
  auto channel_op = getChannelDeclarationThroughSymbol(
      dyn_cast_if_present<air::ChannelInterface>(get.getOperation()));
  return getChannelPutOpThroughSymbol(channel_op);
}

std::vector<air::ChannelInterface>
air::getTheOtherChannelOpThroughSymbol(air::ChannelInterface op) {
  if (auto put = dyn_cast_if_present<air::ChannelPutOp>(op.getOperation())) {
    auto vec = getTheOtherChannelOpThroughSymbol(put);
    std::vector<air::ChannelInterface> output;
    for (auto v : vec)
      output.push_back(
          dyn_cast_if_present<air::ChannelInterface>(v.getOperation()));
    return output;
  } else if (auto get =
                 dyn_cast_if_present<air::ChannelGetOp>(op.getOperation())) {
    auto vec = getTheOtherChannelOpThroughSymbol(get);
    std::vector<air::ChannelInterface> output;
    for (auto v : vec)
      output.push_back(
          dyn_cast_if_present<air::ChannelInterface>(v.getOperation()));
    return output;
  } else
    return std::vector<air::ChannelInterface>();
}

// Get integer index to metadataArray, from channel bundle indices.
std::optional<int>
air::getIndexToMetadataArrayFromChannelIndices(air::ChannelEndInterface op) {
  std::optional<int> res = std::nullopt;
  std::vector<unsigned> indicesUint =
      air::convertVecOfConstIndexToVecOfUInt(op.getIndices());
  auto channelBundleSize = air::getChannelDeclarationOfEnd(op).getSize();

  auto arrayAttrToUIntVector =
      [](mlir::ArrayAttr attr) -> std::vector<unsigned int> {
    std::vector<unsigned int> vec;
    for (mlir::Attribute a : attr) {
      if (auto intAttr = dyn_cast_if_present<mlir::IntegerAttr>(a))
        vec.push_back(static_cast<unsigned int>(intAttr.getInt()));
      else
        llvm::errs() << "Warning: Non-integer attribute in ArrayAttr\n";
    }
    return vec;
  };

  std::vector<unsigned int> uIntVec = arrayAttrToUIntVector(channelBundleSize);
  res = air::getIteratorFromMDVector(uIntVec, indicesUint);
  return res;
}

// Get sizes from integerset
void air::getSizesFromIntegerSet(MLIRContext *ctx, IntegerSet int_set,
                                 SmallVector<int, 2> &lbs_int,
                                 SmallVector<int, 2> &ubs_int) {

  auto constraints = int_set.getConstraints();
  auto eqFlags = int_set.getEqFlags();

  // Get an affine expression set made of zeros
  SmallVector<AffineExpr, 2> zero_syms;
  for (unsigned i = 0; i < int_set.getNumSymbols(); i++) {
    zero_syms.push_back(getAffineConstantExpr(0, ctx));
  }

  // Fill in lbs and ubs vectors by evaluating affine set
  for (unsigned i = 0; i < int_set.getNumSymbols(); i++) {
    int c_iter = 0;
    for (auto c : constraints) {
      if (c.isSymbolicOrConstant()) {
        auto newC = c.replaceSymbols(zero_syms);
        auto expr = dyn_cast_if_present<AffineConstantExpr>(
            simplifyAffineExpr(newC, 0, 1));
        int v = expr.getValue();
        if (c.isFunctionOfSymbol(i)) {
          if (eqFlags[c_iter]) {
            v = abs(v);
            lbs_int[i] = v;
            ubs_int[i] = v;
          } else {
            if (v > 0)
              ubs_int[i] = v;
            else if (v < 0)
              lbs_int[i] = -v;
            else
              lbs_int[i] = v;
          }
        }
      }
      c_iter++;
    }
  }
}

// Get spatial sizes from spatial loop
void air::getSizesFromSpatialLoop(Operation *spatial_loop,
                                  SmallVector<int, 2> &lbs_spatial,
                                  SmallVector<int, 2> &ubs_spatial) {
  if (auto scf_par = dyn_cast_if_present<scf::ParallelOp>(spatial_loop)) {
    for (unsigned i = 0; i < scf_par.getLowerBound().size(); i++) {
      auto lbCstOp =
          scf_par.getLowerBound()[i].getDefiningOp<arith::ConstantIndexOp>();
      auto ubCstOp =
          scf_par.getUpperBound()[i].getDefiningOp<arith::ConstantIndexOp>();
      auto stepCstOp =
          scf_par.getStep()[i].getDefiningOp<arith::ConstantIndexOp>();
      lbs_spatial.push_back(
          llvm::divideCeilSigned(lbCstOp.value(), stepCstOp.value()));
      ubs_spatial.push_back(
          llvm::divideCeilSigned(ubCstOp.value(), stepCstOp.value()) - 1);
    }
  } else if (auto hier =
                 dyn_cast_if_present<air::HierarchyInterface>(spatial_loop)) {
    for (unsigned i = 0; i < hier.getSizeOperands().size(); i++) {
      lbs_spatial.push_back(0);
      ubs_spatial.push_back(hier.getSizeOperands()[i]
                                .getDefiningOp<arith::ConstantIndexOp>()
                                .value() -
                            1);
    }
  }
}

// Get else sizes from affine.if. Assumption: rectangular input, then and else
// sizes only
void air::getElseSizesFromAffineIf(SmallVector<int, 2> &lbs_in,
                                   SmallVector<int, 2> &ubs_in,
                                   SmallVector<int, 2> &lbs_then,
                                   SmallVector<int, 2> &ubs_then) {
  for (unsigned i = 0; i < lbs_in.size(); i++) {
    if ((lbs_in[i] != lbs_then[i])) {
      ubs_in[i] = lbs_then[i] - 1;
      lbs_in[i] = lbs_in[i];
      return;
    } else if ((ubs_in[i] != ubs_then[i])) {
      lbs_in[i] = ubs_then[i] + 1;
      ubs_in[i] = ubs_in[i];
      return;
    }
  }
}

// Check if op hits affine.if condition
bool air::positionHitsAffineIfCondition(Operation *op,
                                        std::vector<unsigned> position) {
  std::vector<Operation *> affine_if_nest;
  Operation *spatial_loop = nullptr;
  getAffineIfNestAndSpatialLoopFromOp(op, affine_if_nest, spatial_loop);
  return positionHitsAffineIfCondition(op, spatial_loop, affine_if_nest,
                                       position);
}

// Walk affine.if then and else blocks and check if current core lies in
// condition
bool air::positionHitsAffineIfCondition(Operation *op, Operation *spatial_loop,
                                        std::vector<Operation *> affine_if_nest,
                                        std::vector<unsigned> position) {
  SmallVector<int, 2> lbs_spatial;
  SmallVector<int, 2> ubs_spatial;
  getSizesFromSpatialLoop(spatial_loop, lbs_spatial, ubs_spatial);

  // Walk through affine.if nest (in reverse order through vector)
  for (auto it = affine_if_nest.rbegin(); it != affine_if_nest.rend(); ++it) {
    auto affine_if = dyn_cast_if_present<affine::AffineIfOp>(*it);
    // Get then integerset sizes
    SmallVector<int, 2> lbs_int = {0, 0};
    SmallVector<int, 2> ubs_int = {0, 0};
    IntegerSet int_set = affine_if.getIntegerSet();
    getSizesFromIntegerSet(affine_if->getContext(), int_set, lbs_int, ubs_int);
    // If found then block containing op
    if (affine_if.getThenBlock()->findAncestorOpInBlock(*op)) {
      bool hit = true;
      for (unsigned i = 0; i < lbs_int.size(); i++) {
        if ((position[i] < (unsigned)lbs_int[i]) ||
            (position[i] > (unsigned)ubs_int[i])) {
          hit = false;
        }
      }
      return hit;
    }
    // Else keep going, while updating the spatial sizes wrt else condition
    else {
      getElseSizesFromAffineIf(lbs_spatial, ubs_spatial, lbs_int, ubs_int);
    }
  }
  // If op isn't in any then blocks in affine.if nest
  bool hit = true;
  for (unsigned i = 0; i < lbs_spatial.size(); i++) {
    if ((position[i] < (unsigned)lbs_spatial[i]) ||
        (position[i] > (unsigned)ubs_spatial[i])) {
      hit = false;
    }
  }
  return hit;
}

// Get parent affine.if nest and ancestor spatial loop from op
Operation *air::getAffineIfNestAndSpatialLoopFromOp(
    Operation *op, std::vector<Operation *> &affine_if_nest,
    Operation *&spatial_loop) {
  Operation *parent = op;
  while ((!isa<scf::ParallelOp>(parent)) &&
         (!isa<air::HierarchyInterface>(parent))) {
    if (isa<affine::AffineIfOp>(parent)) {
      affine_if_nest.push_back(parent);
    }
    parent = parent->getParentOp();
    if (isa<func::FuncOp>(parent)) {
      // Found affine.if not filtering on a spatial loop (air.hierarchy or
      // scf.parallel)
      return nullptr;
    }
  }
  // Skip over the first parent hierarchy or parallel loop
  spatial_loop = parent;
  parent = parent->getParentOp();
  return parent;
}

// Evaluate the condition lower and upper boundaries that the specified op is
// hitting, from an affine if nest. Assumes a rectangular condition bound
// region.
SmallVector<std::pair<int, int>>
air::getRectangularConditionBoundsThroughAffineIfs(
    Operation *op, Operation *spatial_loop,
    std::vector<Operation *> affine_if_nest) {
  SmallVector<int, 2> lbs_spatial;
  SmallVector<int, 2> ubs_spatial;
  air::getSizesFromSpatialLoop(spatial_loop, lbs_spatial, ubs_spatial);

  // Walk through affine.if nest (in reverse order through vector)
  for (auto it = affine_if_nest.rbegin(); it != affine_if_nest.rend(); ++it) {
    auto affine_if = dyn_cast_if_present<affine::AffineIfOp>(*it);
    // Get then integerset sizes
    SmallVector<int, 2> lbs_int = {0, 0};
    SmallVector<int, 2> ubs_int = {0, 0};
    IntegerSet int_set = affine_if.getIntegerSet();
    air::getSizesFromIntegerSet(affine_if->getContext(), int_set, lbs_int,
                                ubs_int);
    // If found then block containing op
    SmallVector<std::pair<int, int>> conditionBounds; // <LB, UB>
    if (affine_if.getThenBlock()->findAncestorOpInBlock(*op)) {
      for (unsigned i = 0; i < lbs_int.size(); i++)
        conditionBounds.push_back(std::make_pair(lbs_int[i], ubs_int[i]));
      return conditionBounds;
    }
    // Else keep going, while updating the spatial sizes wrt else condition
    else {
      air::getElseSizesFromAffineIf(lbs_spatial, ubs_spatial, lbs_int, ubs_int);
    }
  }

  // If op isn't in any then blocks in affine.if nest
  SmallVector<std::pair<int, int>> conditionBounds; // <LB, UB>
  for (unsigned i = 0; i < lbs_spatial.size(); i++)
    conditionBounds.push_back(std::make_pair(lbs_spatial[i], ubs_spatial[i]));
  return conditionBounds;
}

// Evaluate the integer value of affine set expression if the only symbolic
// identifier is replaced with zero
int air::evaluateSymbolEqualityInSet(AffineExpr c, MLIRContext *ctx) {
  if (!c.isSymbolicOrConstant())
    return 0; // Constraint has dimension identifier.
  SmallVector<AffineExpr, 2> zero_syms{
      getAffineConstantExpr(0, ctx),
      getAffineConstantExpr(0, ctx),
  };
  auto newC = c.replaceSymbols(zero_syms);
  auto expr =
      dyn_cast_if_present<AffineConstantExpr>(simplifyAffineExpr(newC, 0, 1));
  if (!expr)
    return 0;
  int result = expr.getValue();
  // Both + and - constant eval are legal for AffineExpr
  return (result >= 0) ? (result) : (-result);
}

// Check if an operand of an operation is read or write access
char air::checkOpOperandReadOrWrite(Value v, Operation *owner) {
  for (auto &op_operand : owner->getOpOperands()) {
    if (op_operand.is(v)) {
      return checkOpOperandReadOrWrite(op_operand);
    }
  }
  // Value is not an opoperand of the operation
  return 'e';
}
char air::checkOpOperandReadOrWrite(mlir::OpOperand &op_operand) {
  auto owner = op_operand.getOwner();
  // Ops that declare their memory effects, such as air.dma_memcpy_nd and
  // air.channel.put/get, answer here.
  if (mlir::hasEffect<mlir::MemoryEffects::Write>(owner, op_operand.get()))
    return 'w';
  if (mlir::hasEffect<mlir::MemoryEffects::Read>(owner, op_operand.get()))
    return 'r';
  // If used in a linalg op
  if (auto linalgop = mlir::dyn_cast_if_present<linalg::LinalgOp>(owner)) {
    if (op_operand.getOperandNumber() <
        linalgop.getNumDpsInputs() + linalgop.getNumDpsInits()) {
      return 'r';
    } else if (op_operand.getOperandNumber() >= linalgop.getNumDpsInputs() &&
               op_operand.getOperandNumber() - linalgop.getNumDpsInputs() <
                   linalgop.getNumDpsInits()) {
      return 'w';
    } else {
      return 'u';
    }
  }
  // If unknown op
  else
    return 'u';
}

// Convert a vector of SSA returned from arith::ConstantIndexOp into a vector of
// uints
std::vector<unsigned>
air::convertVecOfConstIndexToVecOfUInt(SmallVector<Value> svec) {
  std::vector<unsigned> output;
  for (auto v : svec) {
    auto constOp = getConstantIntValue(v);
    if (!constOp)
      return std::vector<unsigned>();
    output.push_back(*constOp);
  }
  return output;
}

// Get iterator corresponding to a position in a multi-dimensional vector.
// Row-major linearization: position[0] is slowest-varying, position[N-1] is
// fastest-varying.
//
// Note: If dims.size() != position.size(), returns 0 as a sentinel value.
// Callers must not treat the return value as a valid linearized index in that
// case.
unsigned air::getIteratorFromMDVector(std::vector<unsigned> dims,
                                      std::vector<unsigned> position) {
  if (dims.size() != position.size())
    return 0;
  SmallVector<int64_t> sizes(dims.begin(), dims.end());
  SmallVector<int64_t> offsets(position.begin(), position.end());
  return mlir::linearize(offsets, mlir::computeStrides(sizes));
}

// Get coordinates corresponding to a position in a multi-dimensional vector
// from an iterator. Row-major delinearization: output[0] is slowest-varying,
// output[N-1] is fastest-varying. This is the inverse of
// getIteratorFromMDVector when all dims[i] > 0 and
// 0 <= iter < product(dims).
std::vector<unsigned> air::getMDVectorFromIterator(std::vector<unsigned> dims,
                                                   unsigned iter) {
  if (dims.empty())
    return {};
  SmallVector<int64_t> sizes(dims.begin(), dims.end());
  SmallVector<int64_t> strides = mlir::computeStrides(sizes);
  SmallVector<int64_t> output =
      mlir::delinearize(iter % (strides.front() * sizes.front()), strides);
  return {output.begin(), output.end()};
}

// Erase dims; recalculate offsets if needed.
LogicalResult eraseWrapNStrideDim(OpBuilder builder,
                                  SmallVector<int> erase_dims,
                                  SmallVector<Value> &offsets,
                                  SmallVector<Value> &sizes,
                                  SmallVector<Value> &strides) {
  auto original_insert_point = builder.saveInsertionPoint();
  bool erased = false;
  // Multiply adjacent wraps.
  auto multiplyAdjWraps = [](OpBuilder builder, int erase_dim,
                             SmallVector<Value> &sizes) {
    auto const_size = getConstantIntValue(sizes[erase_dim]);
    if (!const_size)
      return false; // non-static wrap, NYI.
    if ((int)sizes.size() - 1 == erase_dim)
      return false; // Already the last wrap dimension.
    auto const_size_next = getConstantIntValue(sizes[erase_dim + 1]);
    if (!const_size_next)
      return false; // non-static wrap, NYI.
    sizes[erase_dim + 1] = arith::ConstantIndexOp::create(
        builder, builder.getUnknownLoc(), (*const_size) * (*const_size_next));
    return true;
  };
  // For a given offset[i], find the first offset[j] such that stride[j] is
  // divisible by stride[i], so that offset[i] can be composed onto offset[j].
  auto findFirstComposableOffsetIdx = [](int i, SmallVector<Value> offsets,
                                         SmallVector<Value> strides) {
    auto constStrideI = getConstantIntValue(strides[i]);
    std::optional<int> output = std::nullopt;
    for (int j = i + 1; j < (int)strides.size(); j++) {
      if (!getConstantIntValue(offsets[j]))
        continue; // Currently unable to compose offset[i] expr onto another
                  // offset[j] expr.
      auto constStrideJ = getConstantIntValue(strides[j]);
      if ((*constStrideI) % (*constStrideJ) == 0) {
        output = j;
        return output;
      }
    }
    return output;
  };
  for (auto i : erase_dims) {
    auto const_offset = getConstantIntValue(offsets[i]);
    if (const_offset && *const_offset == 0) {
      erased |= multiplyAdjWraps(builder, i, sizes);
      offsets.erase(offsets.begin() + i);
      sizes.erase(sizes.begin() + i);
      strides.erase(strides.begin() + i);
      erased = true;
      continue;
    }
    // Propagate any non-zero offset and non-unit wrap to the next dimension
    if (offsets.begin() + i + 1 == offsets.end())
      continue;
    auto const_stride = getConstantIntValue(strides[i]);
    if (!const_stride) {
      emitError(builder.getUnknownLoc(), "non-static stride, NYI.");
      return failure();
    }
    auto j = findFirstComposableOffsetIdx(i, offsets, strides);
    if (!j)
      continue;
    auto const_offset_next = getConstantIntValue(offsets[*j]);
    auto const_stride_next = getConstantIntValue(strides[*j]);
    // Attempting to compose i-th offset onto another offset.
    if (const_offset) {
      offsets[*j] = arith::ConstantIndexOp::create(
          builder, builder.getUnknownLoc(),
          (*const_stride) * (*const_offset) / (*const_stride_next) +
              (*const_offset_next));
    } else {
      // Get affine.apply which produces the offset ssa
      Operation *offset_producer = offsets[i].getDefiningOp();
      if (auto castOp =
              dyn_cast_if_present<arith::IndexCastOp>(offset_producer)) {
        // affine.apply takes an index, not the cast's integer input.
        builder.setInsertionPointAfter(castOp);
        offset_producer = affine::AffineApplyOp::create(
            builder, builder.getUnknownLoc(),
            AffineMap::get(1, 0, getAffineDimExpr(0, builder.getContext())),
            castOp.getResult());
      } else if (auto addOp =
                     dyn_cast_if_present<arith::AddIOp>(offset_producer)) {
        auto newAffineApply =
            air::consructComposedAffineApplyOpFromArithAddI(builder, addOp);
        if (!newAffineApply) {
          addOp->emitOpError("failed to convert to affine_apply");
          return failure();
        }
        offsets[i] = newAffineApply.getResult();
        offset_producer = newAffineApply;
      } else if (auto mulOp =
                     dyn_cast_if_present<arith::MulIOp>(offset_producer)) {
        auto newAffineApply =
            air::consructComposedAffineApplyOpFromArithMulI(builder, mulOp);
        if (!newAffineApply) {
          mulOp->emitOpError("failed to convert to affine_apply");
          return failure();
        }
        offsets[i] = newAffineApply.getResult();
        offset_producer = newAffineApply;
      }
      if (!offset_producer) {
        if (auto afo = affine::getForInductionVarOwner(offsets[i])) {
          builder.setInsertionPointToStart(afo.getBody());
        } else if (auto sfo = scf::getForInductionVarOwner(offsets[i])) {
          builder.setInsertionPointToStart(sfo.getBody());
        } else if (auto aho = air::getHierarchyArgOwner(offsets[i])) {

        } else
          continue;
        // Create a new affine.apply on affine.for ind. vars, as handle for
        // subsequent offset composition.
        auto dim0_expr = getAffineDimExpr(0, builder.getContext());
        auto iv_map = AffineMap::get(1, 0, dim0_expr);
        offset_producer = affine::AffineApplyOp::create(
            builder, builder.getUnknownLoc(), iv_map, offsets[i]);
      }
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(offset_producer))
        offset_producer = &exec.getChildOps().front();
      auto affine_apply =
          dyn_cast_if_present<affine::AffineApplyOp>(offset_producer);
      if (!affine_apply) {
        offset_producer->emitOpError("unknown ssa offset producer, NYI.");
        return failure();
      }
      // Compose affine map: new_expr = original_expr * stride / next_stride +
      // next_offset. This handles both single-operand and multi-operand
      // affine.apply ops (e.g., head_idx * lq + tile_offset).
      AffineMap originalMap = affine_apply.getAffineMap();
      if (originalMap.getNumResults() != 1)
        continue;
      AffineExpr originalExpr = originalMap.getResult(0);
      auto stride_expr = builder.getAffineConstantExpr(*const_stride);
      auto next_stride_expr = builder.getAffineConstantExpr(*const_stride_next);
      AffineExpr composedExpr = originalExpr * stride_expr;
      composedExpr = composedExpr.ceilDiv(next_stride_expr);
      composedExpr =
          composedExpr + builder.getAffineConstantExpr(*const_offset_next);
      AffineMap composedMap = AffineMap::get(
          originalMap.getNumDims(), originalMap.getNumSymbols(), composedExpr);
      // Apply composed affine map
      builder.setInsertionPoint(affine_apply);
      if (auto exec =
              dyn_cast_if_present<air::ExecuteOp>(affine_apply->getParentOp()))
        builder.setInsertionPoint(exec);
      auto newAffineApply = affine::AffineApplyOp::create(
          builder, affine_apply.getLoc(), composedMap,
          affine_apply.getOperands());
      offsets[i] = newAffineApply->getResult(0);
      offsets[*j] = offsets[i];
    }
    erased |= multiplyAdjWraps(builder, i, sizes);
    offsets.erase(offsets.begin() + i);
    sizes.erase(sizes.begin() + i);
    strides.erase(strides.begin() + i);
    erased = true;
  }
  builder.restoreInsertionPoint(original_insert_point);
  if (erased)
    return success();
  return failure();
};

// Find the largest factor of 'num' which is not larger than 'max'. Ref:
// https://github.com/nod-ai/iree-amd-aie/blob/main/compiler/plugins/target/AMD-AIE/iree-amd-aie/Transforms/AMDAIEUtils.cpp#L334
int air::findLargestFactor(int num, int max) {
  if (max <= 0)
    llvm::reportFatalInternalError("findLargestFactor: max must be positive");

  // Do O(1) instead of O(sqrt(num)) computation for this common case.
  if (num <= max) {
    return num;
  }

  int largestLowFactor = 1;
  for (int lowFactor = 2; lowFactor <= max; ++lowFactor) {
    const int highFactor = num / lowFactor;

    // This early exit is what makes this O(sqrt(num)) instead of O(num).
    if (highFactor < lowFactor)
      return largestLowFactor;

    const bool areActuallyFactors = num % lowFactor == 0;
    if (areActuallyFactors) {
      // We're certain that here lowFactor <= highFactor, and highFactor is
      // descending in this loop. So we can return immediately if highFactor is
      // good.
      if (highFactor <= max)
        return highFactor;
      largestLowFactor = lowFactor;
    }
  }
  return largestLowFactor;
}

// Fallback shim address-gen granularity when we can't reach an AIE::DeviceOp
// to query the target model. Matches AIETargetModel::getAddressGenGranularity
// for AIE2 and AIE2P. The dynamic lookup below is preferred when available so
// future devices with a different value just work.
static constexpr unsigned kAIEShimAddrGenBitsFallback = 32;

int air::getDmaInnerElementAlignment(BaseMemRefType memrefTy, Operation *op) {
  if (!memrefTy || !op)
    return 1;
  DataLayout dl = DataLayout::closest(op);
  unsigned elemBits = dl.getTypeSizeInBits(memrefTy.getElementType());
  if (elemBits == 0)
    return 1;
  unsigned addrGenBits = kAIEShimAddrGenBitsFallback;
#if AIR_ENABLE_AIE
  if (auto dev = op->getParentOfType<AIE::DeviceOp>())
    addrGenBits = dev.getTargetModel().getAddressGenGranularity();
#endif
  if (elemBits >= addrGenBits)
    return 1;
  return addrGenBits / elemBits;
}

air::DmaBdLimits air::getDmaBdLimits(const AIE::AIETargetModel &tm,
                                     air::MemorySpace space) {
  air::DmaBdLimits limits;
#if AIR_ENABLE_AIE
  AIE::AIETileType tile = space == MemorySpace::L1 ? AIE::AIETileType::CoreTile
                          : space == MemorySpace::L2
                              ? AIE::AIETileType::MemTile
                              : AIE::AIETileType::ShimNOCTile;
  limits.granuleBits = tm.getAddressGenGranularity();
  limits.numBDs = tm.getNumBDs(tile);
  limits.maxLen = tm.getDmaBdMaxLen(tile);
  limits.maxStride = int64_t(1) << tm.getDmaBdStepBits(tile);
  // Without multi-dimensional BDs a transfer is one contiguous run.
  if (!tm.hasProperty(AIE::AIETargetModel::UsesMultiDimensionalBDs)) {
    limits.dims = 1;
    return limits;
  }
  limits.dims = tm.getBDMaxDims(tile);
  // A host transfer reaches the shim through airrt.dma_memcpy_nd, which carries
  // four wrap/stride entries, one of them the repeat. An AIE4 shim BD has a
  // fourth address dimension that path cannot carry.
  if (space == MemorySpace::L3)
    limits.dims = std::min(limits.dims, 3);
  limits.maxWrap = (int64_t(1) << tm.getDmaBdWrapBits(tile)) - 1;
  limits.coreMaxWrap =
      (int64_t(1) << tm.getDmaBdWrapBits(AIE::AIETileType::CoreTile)) - 1;
  if (tm.hasProperty(AIE::AIETargetModel::UsesBDIteration))
    limits.maxIterWrap = (int64_t(1) << tm.getDmaBdIterBits(tile)) - 1;
#endif
  return limits;
}

air::DmaBdLimits air::DmaBdLimits::on(BaseMemRefType type) const {
  DmaBdLimits limits = *this;
  // (a wrap limit of -1 is none, left so)
  if (type && isL1(type) && coreMaxWrap > 0 && maxWrap > coreMaxWrap)
    limits.maxWrap = coreMaxWrap;
  return limits;
}

air::DmaBdLimits air::getDmaBdLimits(Operation *op, air::MemorySpace space) {
#if AIR_ENABLE_AIE
  auto dev = dyn_cast<AIE::DeviceOp>(op);
  if (!dev)
    dev = op->getParentOfType<AIE::DeviceOp>();
  auto module = dyn_cast<ModuleOp>(op);
  if (!module)
    module = op->getParentOfType<ModuleOp>();
  if (!dev && module)
    for (auto d : module.getOps<AIE::DeviceOp>()) {
      dev = d;
      break;
    }
  if (dev)
    return getDmaBdLimits(dev.getTargetModel(), space);
  return getDmaBdLimits(AIE::getTargetModel(AIE::AIEDevice::npu1), space);
#else
  return air::DmaBdLimits();
#endif
}

// See header for the resolution rules.
bool air::isDeviceToHostShimDMA(Operation *op) {
#if AIR_ENABLE_AIE
  auto md = op->getAttrOfType<FlatSymbolRefAttr>("metadata");
  if (!md)
    return false;
  auto isS2MM = [&](AIE::DeviceOp d) -> std::optional<bool> {
    if (auto alloc = AIE::ShimDMAAllocationOp::getForSymbol(d, md.getValue()))
      return alloc.getChannelDir() == AIE::DMAChannelDir::S2MM;
    return std::nullopt;
  };
  if (auto d = op->getParentOfType<AIE::DeviceOp>())
    if (auto dir = isS2MM(d))
      return *dir;
  bool result = false;
  if (auto mod = op->getParentOfType<ModuleOp>())
    mod.walk<WalkOrder::PreOrder>([&](Operation *o) {
      auto d = dyn_cast<AIE::DeviceOp>(o);
      if (!d)
        return WalkResult::advance();
      if (auto dir = isS2MM(d)) {
        result = *dir;
        return WalkResult::interrupt();
      }
      return WalkResult::skip();
    });
  return result;
#else
  return false;
#endif
}

// The closed range [lo, hi] `v` takes, as far as its backward slice bounds it
// (scf.for bounds, affine.apply, arith).
static std::optional<std::pair<int64_t, int64_t>>
getValueRange(OpFoldResult v) {
  if (auto c = getConstantIntValue(v))
    return std::make_pair(*c, *c);
  auto val = dyn_cast_if_present<Value>(v);
  if (!val || !val.getType().isIndex())
    return std::nullopt;
  using VB = ValueBoundsConstraintSet;
  ValueBoundsOptions closed;
  closed.closedUB = true;
  FailureOr<int64_t> lo =
      VB::computeConstantBound(presburger::BoundType::LB, VB::Variable(val));
  FailureOr<int64_t> hi = VB::computeConstantBound(
      presburger::BoundType::UB, VB::Variable(val), nullptr, closed);
  if (failed(lo) || failed(hi))
    return std::nullopt;
  return std::make_pair(*lo, *hi);
}

std::optional<std::pair<int64_t, int64_t>>
air::getLinearAccessRange(ArrayRef<OpFoldResult> offsets,
                          ArrayRef<OpFoldResult> sizes,
                          ArrayRef<OpFoldResult> strides, bool overLoops) {
  if (offsets.size() != sizes.size() || offsets.size() != strides.size())
    return std::nullopt;
  int64_t start = 0, last = 0;
  for (auto [o, sz, st] : llvm::zip(offsets, sizes, strides)) {
    auto offset = getValueRange(o);
    if (!overLoops && !getConstantIntValue(o))
      offset = std::nullopt;
    auto size = getConstantIntValue(sz);
    auto stride = getConstantIntValue(st);
    if (!offset || !size || !stride)
      return std::nullopt;
    int64_t a = offset->first * *stride;
    int64_t b = (offset->second + *size - 1) * *stride;
    start += std::min(a, b); // a negative stride walks down
    last += std::max(a, b);
  }
  return std::make_pair(start, last + 1);
}

bool air::mayOverlap(std::optional<std::pair<int64_t, int64_t>> a,
                     std::optional<std::pair<int64_t, int64_t>> b) {
  if (!a || !b)
    return true;
  return a->first < b->second && b->first < a->second;
}

// The contiguous element runs [start, end) of a constant access pattern,
// sorted by start; std::nullopt if any offset, size or stride is not a
// constant, a stride is negative, or there are more than `maxRuns` runs.
static std::optional<SmallVector<std::pair<int64_t, int64_t>>>
getAccessRuns(ArrayRef<OpFoldResult> offsets, ArrayRef<OpFoldResult> sizes,
              ArrayRef<OpFoldResult> strides, int64_t maxRuns) {
  if (offsets.size() != sizes.size() || sizes.size() != strides.size())
    return std::nullopt;
  int64_t base = 0;
  SmallVector<std::pair<int64_t, int64_t>> dims; // (size, stride)
  for (auto [o, sz, st] : llvm::zip(offsets, sizes, strides)) {
    auto co = getConstantIntValue(o), csz = getConstantIntValue(sz),
         cst = getConstantIntValue(st);
    if (!co || !csz || !cst || *cst < 0)
      return std::nullopt;
    if (*csz == 0)
      return SmallVector<std::pair<int64_t, int64_t>>{};
    base += *co * *cst;
    if (*csz > 1 && *cst > 0)
      dims.push_back({*csz, *cst});
  }
  // Fold the innermost dimensions that lay their elements end to end into
  // one run; a pattern with no dimension left reads a single element.
  int64_t runLen = 1;
  while (!dims.empty() && dims.back().second == runLen) {
    runLen *= dims.back().first;
    dims.pop_back();
  }
  int64_t count = 1;
  for (auto [sz, st] : dims) {
    count *= sz;
    if (count > maxRuns)
      return std::nullopt;
  }
  SmallVector<std::pair<int64_t, int64_t>> runs;
  runs.reserve(count);
  for (int64_t i = 0; i < count; i++) {
    int64_t start = base, rest = i;
    for (auto [sz, st] : llvm::reverse(dims)) {
      start += (rest % sz) * st;
      rest /= sz;
    }
    runs.push_back({start, start + runLen});
  }
  llvm::sort(runs);
  return runs;
}

std::optional<bool> air::accessesIntersect(ArrayRef<OpFoldResult> offsets0,
                                           ArrayRef<OpFoldResult> sizes0,
                                           ArrayRef<OpFoldResult> strides0,
                                           ArrayRef<OpFoldResult> offsets1,
                                           ArrayRef<OpFoldResult> sizes1,
                                           ArrayRef<OpFoldResult> strides1) {
  // Patterns of different shapes (one canonicalized, one flattened) would
  // otherwise fall back to linear ranges, and an interleaved pattern's range
  // covers elements it never touches.
  constexpr int64_t maxRuns = 4096;
  auto runs0 = getAccessRuns(offsets0, sizes0, strides0, maxRuns);
  auto runs1 = getAccessRuns(offsets1, sizes1, strides1, maxRuns);
  if (runs0 && runs1) {
    for (size_t i = 0, j = 0; i < runs0->size() && j < runs1->size();) {
      auto [s0, e0] = (*runs0)[i];
      auto [s1, e1] = (*runs1)[j];
      if (e0 <= s1)
        i++;
      else if (e1 <= s0)
        j++;
      else
        return true;
    }
    return false;
  }
  auto sameStrides = [&]() {
    if (strides0.size() != strides1.size())
      return false;
    for (auto [a, b] : llvm::zip(strides0, strides1)) {
      auto ca = getConstantIntValue(a), cb = getConstantIntValue(b);
      if (!ca || !cb || *ca != *cb)
        return false;
    }
    return true;
  };
  // With equal strides, two patterns that are disjoint in one dimension are
  // disjoint in memory if each stride is larger than the furthest element the
  // smaller-stride dimensions reach; otherwise index i of one dimension can
  // land where index i + 1 does.
  if (sameStrides() && offsets0.size() == strides0.size() &&
      offsets1.size() == strides1.size()) {
    unsigned rank = offsets0.size();
    SmallVector<std::pair<int64_t, int64_t>> dims0, dims1;
    SmallVector<int64_t> strides;
    for (unsigned i = 0; i < rank; i++) {
      auto r0 = getLinearAccessRange({offsets0[i]}, {sizes0[i]}, {strides0[i]},
                                     /*overLoops=*/true);
      auto r1 = getLinearAccessRange({offsets1[i]}, {sizes1[i]}, {strides1[i]},
                                     /*overLoops=*/true);
      if (!r0 || !r1)
        break;
      dims0.push_back(*r0);
      dims1.push_back(*r1);
      strides.push_back(*getConstantIntValue(strides0[i]));
    }
    auto nested = [&]() {
      for (unsigned i = 0; i < rank; i++) {
        if (strides[i] < 0 || dims0[i].first < 0 || dims1[i].first < 0)
          return false;
        int64_t reach = 0;
        for (unsigned j = 0; j < rank; j++) {
          if (j == i || strides[j] > strides[i])
            continue;
          if (strides[j] == strides[i] && strides[i] > 0)
            return false;
          reach += std::max(dims0[j].second, dims1[j].second) - 1;
        }
        if (strides[i] > 0 && reach >= strides[i])
          return false;
      }
      return true;
    };
    if (dims0.size() == rank && nested()) {
      for (unsigned i = 0; i < rank; i++)
        if (!mayOverlap(dims0[i], dims1[i]))
          return false;
      return true;
    }
  }
  auto r0 = getLinearAccessRange(offsets0, sizes0, strides0,
                                 /*overLoops=*/true);
  auto r1 = getLinearAccessRange(offsets1, sizes1, strides1,
                                 /*overLoops=*/true);
  if (!r0 || !r1)
    return std::nullopt;
  return mayOverlap(r0, r1);
}

// Largest factor of 'num' that is <= 'max' and a multiple of 'alignment'.
// See header for rationale.
int air::findLargestAlignedFactor(int num, int max, int alignment) {
  if (alignment <= 1)
    return findLargestFactor(num, max);
  if (max < alignment)
    return 0;
  int alignedMax = (max / alignment) * alignment;
  for (int candidate = alignedMax; candidate >= alignment;
       candidate -= alignment) {
    if (num % candidate == 0)
      return candidate;
  }
  return 0;
}

// Whether `extent` steps of `stride` elements, as one dimension, come out of
// the maxWrap split in canonicalizeWrapAndStrideList with every stride within
// limits.maxStride. Mirrors that split for a strided (stride > 1) dimension;
// anything it does not cover counts as not legal.
static bool splitsWithinStrideLimit(int64_t extent, int64_t stride,
                                    const air::DmaBdLimits &limits,
                                    int64_t memrefVolume) {
  auto reduce = [&](int64_t v) {
    return memrefVolume != 1 ? v % memrefVolume : v;
  };
  int64_t maxWrap = limits.maxWrap;
  if (!limits.strideFits(stride))
    return false;
  if (maxWrap <= 0 || extent <= maxWrap)
    return true;
  if (stride == 1 || extent > std::numeric_limits<int>::max())
    return false;
  int64_t a = air::findLargestFactor(extent, maxWrap);
  if (extent % a)
    return false;
  int64_t b = extent / a;
  bool swap = !limits.strideFits(reduce(stride * a));
  int64_t inner = swap ? b : a, outer = swap ? a : b;
  return outer <= maxWrap && limits.strideFits(reduce(stride * inner));
}

LogicalResult air::canonicalizeWrapAndStrideList(
    OpBuilder &builder, SmallVector<Value> &offsets, SmallVector<Value> &sizes,
    SmallVector<Value> &strides, int memref_volume,
    const air::DmaBdLimits &limits, int innerAlignment) {
  int maxSize = limits.maxWrap;
  bool listsHaveChanged = false;
  OpBuilder::InsertionGuard guard(builder);
  // Match offsets size with sizes and strides
  auto max_dim_size =
      std::max(std::max(offsets.size(), sizes.size()), strides.size());
  if (max_dim_size && offsets.size() < max_dim_size) {
    for (auto i = offsets.size(); i < max_dim_size; i++) {
      offsets.insert(offsets.begin(), arith::ConstantIndexOp::create(
                                          builder, builder.getUnknownLoc(), 0));
    }
    listsHaveChanged = true;
  }

  // Every constant-folding optimization below (maxSize tiling, size-1 erasure,
  // adjacent-dim merging, default-pattern collapse) assumes constant wrap and
  // stride values and dereferences getConstantIntValue unconditionally. If any
  // dimension is dynamic (e.g. an IV-dependent transfer size like a causal
  // triangle), those steps are both unsafe (null-optional deref) and pointless
  // (a variant-shape access can't fold into one descriptor — it is resolved by
  // loop unrolling instead). Return after the length normalization above rather
  // than crashing on otherwise-valid IR.
  {
    auto isNonConst = [](Value v) { return !getConstantIntValue(v); };
    if (llvm::any_of(sizes, isNonConst) || llvm::any_of(strides, isNonConst))
      return listsHaveChanged ? success() : failure();
  }

  // A dimension whose stride no descriptor can hold, and which continues the
  // dimension inside it, is one walk with that dimension. Merge the two here
  // when the maxSize split below then factors the walk with legal strides;
  // otherwise leave both for the lowering to unroll.
  for (int i = sizes.size() - 1; i >= 1; i--) {
    auto outerSize = *getConstantIntValue(sizes[i - 1]);
    auto outerStride = *getConstantIntValue(strides[i - 1]);
    auto innerSize = *getConstantIntValue(sizes[i]);
    auto innerStride = *getConstantIntValue(strides[i]);
    if (!limits.strideFits(outerStride) &&
        outerStride == innerSize * innerStride &&
        splitsWithinStrideLimit(outerSize * innerSize, innerStride, limits,
                                memref_volume)) {
      listsHaveChanged |= eraseWrapNStrideDim(builder, SmallVector<int>{i - 1},
                                              offsets, sizes, strides)
                              .succeeded();
    }
  }

  // If maxSize is given, check whether any size value goes beyond maxSize.
  for (int i = sizes.size() - 1; i >= 0; i--) {
    if (isDefaultDataAccessPattern(getAsOpFoldResult(sizes),
                                   getAsOpFoldResult(strides)))
      // Default access pattern, despite being multi-dimensional, can get
      // collapsed into a one-dimensional data stream and not subject to maxSize
      // limitation.
      break;
    if (maxSize <= 0)
      break;
    auto const_wrap = *getConstantIntValue(sizes[i]);
    auto const_stride = *getConstantIntValue(strides[i]);
    if (const_wrap <= maxSize)
      continue;
    // Found dimension with illegal wrap. Tiling. (Prefers smaller outer wrap
    // values, as long as stride fits.) For the contiguous innermost dim
    // (stride==1), require the new inner wrap to be a multiple of
    // innerAlignment elements so the resulting d0 byte size stays aligned to
    // the shim address granularity (e.g. 4 B for bf16 / i8). Falls back to
    // findLargestFactor when innerAlignment <= 1 or stride != 1.
    int a_wrap =
        (const_stride == 1)
            ? findLargestAlignedFactor(const_wrap, maxSize, innerAlignment)
            : findLargestFactor(const_wrap, maxSize);
    // No aligned factor exists, or none but 1 (a prime extent): leave the
    // dim oversized and let the downstream lowering emit the diagnostic with
    // full op context. (A factor of 1 would split the extent into itself and
    // 1, and the dim would be visited again, forever.)
    if (a_wrap <= 1)
      continue;
    int b_wrap = llvm::divideCeilSigned(const_wrap, a_wrap);
    int new_a_stride = const_stride * a_wrap;
    if (memref_volume != 1)
      new_a_stride %= memref_volume; // Avoids striding out of memory size, if
                                     // memref is ranked
    int inner_wrap = !limits.strideFits(new_a_stride) ? (b_wrap) : (a_wrap);
    int outer_wrap = !limits.strideFits(new_a_stride) ? (a_wrap) : (b_wrap);
    sizes[i] = arith::ConstantIndexOp::create(builder, builder.getUnknownLoc(),
                                              inner_wrap);
    sizes.insert(sizes.begin() + i,
                 arith::ConstantIndexOp::create(
                     builder, builder.getUnknownLoc(), outer_wrap));
    auto new_const_stride = const_stride * inner_wrap;
    if (memref_volume != 1)
      new_const_stride %= memref_volume; // Avoids striding out of memory size,
                                         // if memref is ranked
    strides.insert(strides.begin() + i,
                   arith::ConstantIndexOp::create(
                       builder, builder.getUnknownLoc(), new_const_stride));
    offsets.insert(
        offsets.begin() + i,
        arith::ConstantIndexOp::create(builder, builder.getUnknownLoc(), 0));
    i++;
    listsHaveChanged = true;
  }

  // Canonicalize dimensions with size = 1
  SmallVector<int64_t> constSizes;
  for (Value s : sizes)
    constSizes.push_back(*getConstantIntValue(s));
  SmallVector<int> erase_dims = getDroppableUnitDims(constSizes, memref_volume);

  listsHaveChanged |=
      eraseWrapNStrideDim(builder, erase_dims, offsets, sizes, strides)
          .succeeded();
  erase_dims.clear();

  // Canonicalize adjacent dimensions
  if (!sizes.empty()) {
    for (int i = sizes.size() - 1; i >= 1; i--) {
      auto const_size = getConstantIntValue(sizes[i]);
      auto const_stride = getConstantIntValue(strides[i]);
      auto const_size_prev = getConstantIntValue(sizes[i - 1]);
      // Check for max size constraint, and skip if the final size exceeds it
      // after composition. The exception is when the access pattern is in
      // default access pattern, meaning that the data access pattern is a
      // single stream without multi-dimensional wrapping and striding.
      if (maxSize > 0 && *const_size_prev * (*const_size) > maxSize)
        if (!isDefaultDataAccessPattern(getAsOpFoldResult(sizes),
                                        getAsOpFoldResult(strides)))
          continue;
      auto const_stride_prev = getConstantIntValue(strides[i - 1]);
      if (continuesInnerDim(*const_stride_prev, *const_size, *const_stride))
        listsHaveChanged |=
            eraseWrapNStrideDim(builder, SmallVector<int>{i - 1}, offsets,
                                sizes, strides)
                .succeeded();
    }
  }

  // If default data access pattern, then clear the offsets, sizes and strides.
  // An unranked memref has volume 1 here: a one-element transfer from it at an
  // offset moves that element, not the first one, and keeps its pattern.
  if (offsets.size() == 1 && sizes.size() == 1 && strides.size() == 1) {
    if (getConstantIntValue(offsets[0]) && getConstantIntValue(sizes[0]) &&
        getConstantIntValue(strides[0])) {
      if ((memref_volume != 1 || *getConstantIntValue(offsets[0]) == 0) &&
          *getConstantIntValue(strides[0]) == 1 &&
          *getConstantIntValue(sizes[0]) == memref_volume) {
        offsets.erase(offsets.begin());
        sizes.erase(sizes.begin());
        strides.erase(strides.begin());
        listsHaveChanged = true;
      }
    }
  }

  if (listsHaveChanged)
    return success();
  else
    return failure();
}

// Fold perfectly nested for loops as extra entries in wraps and strides. This
// method does not directly mutate the for op nor the data movement operation.
// It only generates the offsets, wraps and strides list after loop folding.
// The coefficient c such that `v` = c * `iv` + (terms independent of `iv`),
// or nullopt if `v` depends on `iv` in any other way, for example through a
// division by a constant.
static std::optional<int64_t> ivCoefficient(Value v, Value iv,
                                            unsigned depth = 0) {
  if (v == iv)
    return 1;
  if (depth > 32)
    return std::nullopt;
  // Another argument of the loop's own block, such as an iter_arg, can
  // change every iteration; other block arguments are fixed across it.
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    auto ivArg = dyn_cast<BlockArgument>(iv);
    if (ivArg && arg.getOwner() == ivArg.getOwner())
      return std::nullopt;
    return 0;
  }
  Operation *op = v.getDefiningOp();
  // An air.execute returns its token first, then what its region yields.
  if (auto exec = dyn_cast<air::ExecuteOp>(op)) {
    unsigned idx = cast<OpResult>(v).getResultNumber();
    if (idx == 0)
      return std::nullopt;
    return ivCoefficient(exec.getBody().getTerminator()->getOperand(idx - 1),
                         iv, depth + 1);
  }
  if (getConstantIntValue(v))
    return 0;
  SmallVector<std::optional<int64_t>> c;
  for (Value operand : op->getOperands())
    c.push_back(ivCoefficient(operand, iv, depth + 1));
  bool independent =
      llvm::all_of(c, [](std::optional<int64_t> x) { return x && *x == 0; });
  if (independent)
    return 0;
  if (isa<CastOpInterface>(op) && op->getNumOperands() == 1) {
    // An integer narrower than 32 bits may wrap within a transfer's range of
    // offsets.
    auto narrow = [](Type t) {
      return t.isInteger() && t.getIntOrFloatBitWidth() < 32;
    };
    if (narrow(op->getOperand(0).getType()) || narrow(v.getType()))
      return std::nullopt;
    return c[0];
  }
  if (isa<arith::AddIOp, arith::SubIOp>(op)) {
    if (!c[0] || !c[1])
      return std::nullopt;
    return isa<arith::AddIOp>(op) ? *c[0] + *c[1] : *c[0] - *c[1];
  }
  if (isa<arith::MulIOp>(op)) {
    auto lhs = getConstantIntValue(op->getOperand(0));
    auto rhs = getConstantIntValue(op->getOperand(1));
    if (rhs && c[0])
      return *c[0] * *rhs;
    if (lhs && c[1])
      return *c[1] * *lhs;
    return std::nullopt;
  }
  if (auto apply = dyn_cast<affine::AffineApplyOp>(op)) {
    // A linear map of operands that are each linear in the IV: sum, over the
    // distinct operands, the map's coefficient times the operand's.
    int64_t total = 0;
    llvm::SmallPtrSet<Value, 4> seen;
    for (auto [operand, coef] : llvm::zip(apply.getOperands(), c)) {
      if (!coef)
        return std::nullopt;
      if (*coef == 0 || !seen.insert(operand).second)
        continue;
      auto mapCoef = air::getAffineApplyCoefficient(apply, operand);
      int64_t term;
      if (!mapCoef || llvm::MulOverflow(*mapCoef, *coef, term) ||
          llvm::AddOverflow(total, term, total))
        return std::nullopt;
    }
    return total;
  }
  return std::nullopt;
}

std::optional<int64_t> air::getInductionVarCoefficient(Value v, Value iv) {
  return ivCoefficient(v, iv);
}

// Whether another get in `get`'s segment (or function) receives from its
// channel at indices that may be equal (two constant indices that differ name
// distinct slots of a bundle).
static bool hasOtherGetOnFifo(air::ChannelGetOp get) {
  Operation *scope = get->getParentOfType<air::SegmentOp>();
  if (!scope)
    scope = get->getParentOfType<FunctionOpInterface>();
  if (!scope)
    return true;
  bool found = false;
  scope->walk([&](air::ChannelGetOp other) {
    if (other == get || other.getChanName() != get.getChanName())
      return WalkResult::advance();
    for (auto [x, y] : llvm::zip(other.getIndices(), get.getIndices())) {
      std::optional<int64_t> cx = getConstantIntValue(x);
      std::optional<int64_t> cy = getConstantIntValue(y);
      if (cx && cy && *cx != *cy)
        return WalkResult::advance();
    }
    found = true;
    return WalkResult::interrupt();
  });
  return found;
}

LogicalResult air::foldForLoopNestAsExtendedSizesAndStrides(
    OpBuilder builder, Operation *for_op, Operation *channel_op,
    SmallVector<Value> &offsets, SmallVector<Value> &wraps,
    SmallVector<Value> &strides, Value memref, const air::DmaBdLimits &limits,
    bool skipZeroStride) {
  auto loc = for_op->getLoc();

  // Fold for loops into channel op's wrap and stride fields
  SmallVector<Operation *> for_loops;
  Operation *parent = channel_op;
  while (parent != for_op) {
    parent = parent->getParentOp();
    if (auto sfo = dyn_cast_if_present<scf::ForOp>(parent)) {
      for_loops.push_back(parent);
    } else if (auto afo = dyn_cast_if_present<affine::AffineForOp>(parent)) {
      for_loops.push_back(parent);
    }
  }

  // Whether each loop moves the address (any offset depends on its induction
  // variable); unknown counts as moving. A get keeps the rounds of a loop that
  // does not, below, only when no loop around it does: folded, an outer
  // moving loop becomes a dimension inside the repeat, and the order of the
  // receives would change (A,A,B,B would become A,B,A,B).
  SmallVector<bool> movesAddress;
  for (auto o : for_loops) {
    Value iv;
    if (auto afo = dyn_cast<affine::AffineForOp>(o))
      iv = afo.getInductionVar();
    else
      iv = cast<scf::ForOp>(o).getInductionVar();
    movesAddress.push_back(llvm::any_of(offsets, [&](Value off) {
      std::optional<int64_t> c = ivCoefficient(off, iv);
      return !c || *c != 0;
    }));
  }
  bool countsRounds = false;
  if (auto get = dyn_cast<air::ChannelGetOp>(channel_op))
    countsRounds = air::isL2(cast<BaseMemRefType>(get.getMemref().getType()));
  auto tripCount = [](Operation *o) -> std::optional<int64_t> {
    if (auto afo = dyn_cast<affine::AffineForOp>(o))
      return getStaticAffineForTripCountAsInt(afo);
    return getStaticScfForTripCountAsInt(cast<scf::ForOp>(o));
  };
  // A loop that does not move the address leaves no dimension (with
  // skipZeroStride), and an L2 get keeps its rounds as its count (D87), when
  // no loop around it moves the address (the repeat would reorder the rounds:
  // A,A,B,B would become A,B,A,B), the count fits, and no other get receives
  // from the channel: the memtile repeats the get's one descriptor for its
  // rounds, and another get's descriptor in the chain would come between
  // them. An L2 get whose rounds cannot be kept so is not folded: the caller
  // unrolls the loop instead, and no receive is lost. A count an inner fold
  // kept goes the same way once a loop moving the address is folded around
  // it. (Other ops' repeats are dropped below, with a warning.)
  if (skipZeroStride && countsRounds) {
    // Whether each loop leaves no dimension: the address advance per trip,
    // as the fold below computes it, is zero. One the fold cannot compute
    // fails there too; fail before anything has changed.
    SmallVector<bool> leavesNoDim;
    for (auto o : for_loops) {
      Value iv;
      std::optional<int64_t> step;
      if (auto afo = dyn_cast<affine::AffineForOp>(o)) {
        iv = afo.getInductionVar();
        step = afo.getStepAsInt();
      } else {
        auto sfo = cast<scf::ForOp>(o);
        iv = sfo.getInductionVar();
        step = getConstantIntValue(sfo.getStep());
      }
      if (!step)
        return failure();
      int64_t factor = 0;
      for (auto [off, stride] : llvm::zip(offsets, strides)) {
        std::optional<int64_t> c = ivCoefficient(off, iv);
        if (!c)
          return failure();
        if (*c == 0)
          continue;
        std::optional<int64_t> st = getConstantIntValue(stride);
        if (!st)
          return failure();
        factor += *st * *c * *step;
      }
      leavesNoDim.push_back(factor == 0);
    }
    int64_t rounds = 1;
    if (auto rc =
            channel_op->getAttrOfType<IntegerAttr>(air::attrs::RefeedCount)) {
      rounds = rc.getInt();
      if (rounds > 1 && llvm::is_contained(movesAddress, true))
        return failure();
    }
    for (auto [loopIdx, o] : llvm::enumerate(for_loops)) {
      if (!leavesNoDim[loopIdx])
        continue;
      std::optional<int64_t> trips = tripCount(o);
      if (trips && *trips <= 1)
        continue;
      bool outerMoves = llvm::is_contained(
          ArrayRef<bool>(movesAddress).drop_front(loopIdx + 1), true);
      if (!trips || outerMoves || llvm::MulOverflow(rounds, *trips, rounds) ||
          rounds > std::numeric_limits<int32_t>::max())
        return failure();
    }
    if (rounds > 1) {
      if (hasOtherGetOnFifo(cast<air::ChannelGetOp>(channel_op)))
        return failure();
      // A loop around the nest that moves the address will be folded as a
      // dimension or unrolled into several gets later: the count would be
      // repeated per address in the first case and copied to each get in the
      // second, neither of which keeps the rounds in order.
      for (Operation *p = for_op->getParentOp();
           p && !isa<air::HierarchyInterface>(p); p = p->getParentOp()) {
        Value outerIv;
        if (auto afo = dyn_cast<affine::AffineForOp>(p))
          outerIv = afo.getInductionVar();
        else if (auto sfo = dyn_cast<scf::ForOp>(p))
          outerIv = sfo.getInductionVar();
        else
          continue;
        if (llvm::any_of(offsets, [&](Value off) {
              std::optional<int64_t> c = ivCoefficient(off, outerIv);
              return !c || *c != 0;
            }))
          return failure();
      }
    }
  }

  for (auto [loopIdx, o] : llvm::enumerate(for_loops)) {
    int64_t stepSize = -1;
    int loop_lower_bound = 0;
    Value iv = nullptr;
    if (auto afo = dyn_cast_if_present<affine::AffineForOp>(o)) {
      iv = afo.getInductionVar();
      loop_lower_bound = afo.getConstantLowerBound();
      stepSize = afo.getStepAsInt();
    } else if (auto sfo = dyn_cast_if_present<scf::ForOp>(o)) {
      iv = sfo.getInductionVar();
      if (auto cst_lower_bound = mlir::getConstantIntValue(sfo.getLowerBound()))
        loop_lower_bound = *cst_lower_bound;
      stepSize = *mlir::getConstantIntValue(sfo.getStep());
    }
    // The loop advances the address by the sum, over the offsets, of each
    // offset's coefficient in the IV times its stride. An offset that is not
    // linear in the IV has no single stride to fold.
    int64_t ind_var_factor = 0;
    for (int i = offsets.size() - 1; i >= 0; i--) {
      if (!iv)
        break;
      std::optional<int64_t> coefficient = ivCoefficient(offsets[i], iv);
      if (!coefficient)
        return failure();
      if (*coefficient == 0)
        continue;
      auto stride = getConstantIntValue(strides[i]);
      if (!stride)
        return failure();
      ind_var_factor += *stride * *coefficient * stepSize;
      Value offsetVal = offsets[i];
      if (auto cast = offsetVal.getDefiningOp<CastOpInterface>())
        if (cast->getNumOperands() == 1)
          offsetVal = cast->getOperand(0);
      if (offsetVal == iv)
        offsets[i] =
            arith::ConstantIndexOp::create(builder, loc, loop_lower_bound);
    }
    // Skip loops that don't affect the channel offset (stride=0).
    // LLVM 23's canonicalize no longer hoists loop-invariant channel ops,
    // so we skip them here when requested to avoid stride=0 DMA dimensions.
    if (skipZeroStride && ind_var_factor == 0) {
      // Dropping the dimension drops the repeat with it: an N-trip loop whose
      // channel op does not use the induction variable performs N transfers,
      // and the folded op performs one. An L2 get, checked above, keeps N as
      // its air.refeed_count: it receives that many rounds into the same
      // place, which the memtile's descriptor does by repeating.
      // getRefeedCount does not read a get's own count, so the lowering is
      // the same with it or without it. Another op's repeat is warned about.
      // A producer re-sending one resident buffer N times should reach here
      // already collapsed by air-annotate-refeed, which records N as
      // air.refeed_count instead of losing it.
      std::optional<int64_t> trips = tripCount(o);
      if (countsRounds && *trips > 1) {
        int64_t rounds = *trips;
        if (auto rc =
                channel_op->getAttrOfType<IntegerAttr>(air::attrs::RefeedCount))
          rounds *= rc.getInt();
        channel_op->setAttr(air::attrs::RefeedCount,
                            builder.getI32IntegerAttr(rounds));
      } else if (!countsRounds && trips && *trips > 1) {
        o->emitWarning("folding this loop into the DMA drops a repeat of ")
            << *trips
            << ": the enclosed transfer does not use the induction variable, "
               "so the fold keeps one transfer where the loop performed "
            << *trips;
      }
      continue;
    }
    std::optional<int64_t> trip_count;
    if (auto afo = dyn_cast_if_present<affine::AffineForOp>(o))
      trip_count = getStaticAffineForTripCountAsInt(afo);
    else if (auto sfo = dyn_cast_if_present<scf::ForOp>(o))
      trip_count = getStaticScfForTripCountAsInt(sfo);
    Value new_wrap;
    if (trip_count) {
      new_wrap = arith::ConstantIndexOp::create(builder, loc, *trip_count);
    } else {
      // A trip count known only at run time becomes a dim of run-time size,
      // which only a shim descriptor takes.
      auto sfo = dyn_cast<scf::ForOp>(o);
      if (skipZeroStride || !sfo)
        return failure();
      auto toIndex = [&](Value v) -> Value {
        if (v.getType().isIndex())
          return v;
        return arith::IndexCastOp::create(builder, loc, builder.getIndexType(),
                                          v);
      };
      Value span =
          arith::SubIOp::create(builder, loc, toIndex(sfo.getUpperBound()),
                                toIndex(sfo.getLowerBound()));
      new_wrap = arith::CeilDivSIOp::create(builder, loc, span,
                                            toIndex(sfo.getStep()));
    }
    // Skip stride modulo if memref is unranked.
    int64_t new_stride_value =
        getTensorVolume(memref.getType()) == 1
            ? ind_var_factor
            : ind_var_factor % getTensorVolume(memref.getType());
    Value new_stride =
        arith::ConstantIndexOp::create(builder, loc, new_stride_value);

    // Check for compliance with the BD stride limit. The exception is a loop
    // that continues the outermost dimension, stepping by its whole extent: the
    // two are one contiguous walk, which canonicalizeWrapAndStrideList
    // re-splits, so the fold is admitted when that split comes out legal.
    if (!limits.strideFits(limits.bytesToGranules(
            new_stride_value *
            (cast<BaseMemRefType>(memref.getType()).getElementTypeBitWidth() /
             8)))) {
      auto outerWrap =
          wraps.empty() ? std::nullopt : getConstantIntValue(wraps[0]);
      auto outerStride =
          strides.empty() ? std::nullopt : getConstantIntValue(strides[0]);
      int trips = 0;
      if (auto afo = dyn_cast_if_present<affine::AffineForOp>(o))
        trips = getStaticAffineForTripCountAsInt(afo).value_or(0);
      else if (auto sfo = dyn_cast_if_present<scf::ForOp>(o))
        trips = getStaticScfForTripCountAsInt(sfo).value_or(0);
      bool continuesOuterDim =
          outerWrap && outerStride && trips > 0 &&
          new_stride_value == *outerWrap * *outerStride &&
          splitsWithinStrideLimit(trips * *outerWrap, *outerStride, limits,
                                  getTensorVolume(memref.getType()));
      if (!continuesOuterDim && (!outerWrap || stepSize != *outerWrap))
        return failure();
    }

    // Insert new dimension into the wraps and strides list.
    // Validate that the new dimension doesn't cause out-of-bounds access.
    // This check is only for skipZeroStride mode (memtile/tile DMAs that
    // don't support wrap-around addressing).
    if (skipZeroStride) {
      int64_t bufferVolume = getTensorVolume(memref.getType());
      if (bufferVolume > 1) {
        int64_t maxIndex = 0;
        for (unsigned i = 0; i < wraps.size(); ++i) {
          auto w = getConstantIntValue(wraps[i]);
          auto s = getConstantIntValue(strides[i]);
          if (w && s)
            maxIndex += (*w - 1) * (*s);
        }
        maxIndex += (*trip_count - 1) * new_stride_value;
        if (maxIndex >= bufferVolume)
          continue;
      }
    }

    offsets.insert(offsets.begin(),
                   arith::ConstantIndexOp::create(builder, loc, 0));
    wraps.insert(wraps.begin(), new_wrap);
    strides.insert(strides.begin(), new_stride);
  }
  return success();
}

SmallVector<int> air::getDroppableUnitDims(ArrayRef<int64_t> sizes,
                                           int64_t memrefVolume) {
  SmallVector<int> dims;
  for (int i = sizes.size() - 1; i >= 0; i--)
    if (sizes[i] == 1)
      dims.push_back(i);
  // Empty lists stand for the whole memref. If every dimension would go but
  // the access is partial, keep the innermost one.
  int64_t volume = 1;
  for (int64_t s : sizes)
    volume *= s;
  if (!dims.empty() && dims.size() == sizes.size() && volume != memrefVolume)
    dims.erase(dims.begin());
  return dims;
}

std::optional<air::LinearAccessPattern> air::getLinearAccessPattern(
    ArrayRef<OpFoldResult> offsets, ArrayRef<OpFoldResult> sizes,
    ArrayRef<OpFoldResult> strides, int64_t memrefVolume) {
  LinearAccessPattern p;
  if (offsets.empty() && sizes.empty() && strides.empty())
    return p;
  if (sizes.size() != strides.size() || offsets.size() > strides.size())
    return std::nullopt;
  // Offsets left out in front are 0, as canonicalizeWrapAndStrideList reads
  // them.
  size_t omitted = strides.size() - offsets.size();
  for (auto [i, size, stride] : llvm::enumerate(sizes, strides)) {
    auto sz = getConstantIntValue(size), st = getConstantIntValue(stride);
    if (!sz || !st)
      return std::nullopt;
    p.sizes.push_back(*sz);
    p.strides.push_back(*st);
    if (i < omitted)
      continue;
    OpFoldResult off = offsets[i - omitted];
    if (auto c = getConstantIntValue(off))
      p.offset += *c * *st;
    else if (*st)
      p.offsetTerms.push_back({cast<Value>(off), *st});
  }
  for (int i : getDroppableUnitDims(p.sizes, memrefVolume)) {
    p.sizes.erase(p.sizes.begin() + i);
    p.strides.erase(p.strides.begin() + i);
  }
  for (int i = p.sizes.size() - 1; i >= 1; i--) {
    if (!continuesInnerDim(p.strides[i - 1], p.sizes[i], p.strides[i]))
      continue;
    p.sizes[i] *= p.sizes[i - 1];
    p.sizes.erase(p.sizes.begin() + i - 1);
    p.strides.erase(p.strides.begin() + i - 1);
  }
  if (p.sizes.size() == 1 && p.strides[0] == 1 && p.sizes[0] == memrefVolume &&
      p.offset == 0 && p.offsetTerms.empty()) {
    p.sizes.clear();
    p.strides.clear();
  }
  return p;
}

// If wrap-and-stride lists are empty, populate them with default data access
// layout (contiguous, row-major).
void air::populateDefaultWrapsAndStrides(OpBuilder builder, Value memref,
                                         SmallVector<Value> &offsets,
                                         SmallVector<Value> &wraps,
                                         SmallVector<Value> &strides) {
  auto loc = builder.getUnknownLoc();
  if (offsets.empty() && wraps.empty() && strides.empty()) {
    auto memref_shape = getTensorShape(memref.getType());
    int current_stride = getTensorVolume(memref.getType());
    for (unsigned i = 0; i < memref_shape.size(); i++) {
      offsets.push_back(arith::ConstantIndexOp::create(builder, loc, 0));
      wraps.push_back(
          arith::ConstantIndexOp::create(builder, loc, memref_shape[i]));
      current_stride /= memref_shape[i];
      strides.push_back(
          arith::ConstantIndexOp::create(builder, loc, current_stride));
    }
  }
}

// Copy padding attributes (pad_before, pad_after) from one operation to
// another.
void air::copyPaddingAttributes(Operation *src, Operation *dst) {
  if (auto padBefore = src->getAttrOfType<DenseI32ArrayAttr>("pad_before"))
    dst->setAttr("pad_before", padBefore);
  if (auto padAfter = src->getAttrOfType<DenseI32ArrayAttr>("pad_after"))
    dst->setAttr("pad_after", padAfter);
  copyChannelSteeringAttrs(src, dst);
}

// Check if the wraps and strides imply the default (contiguous, row-major) data
// access pattern.
SmallVector<Value> air::getOffsetsAsValues(air::ChannelInterface op) {
  OpBuilder b(op);
  return getValueOrCreateConstantIndexOp(b, op.getLoc(), op.getMixedOffsets());
}
SmallVector<Value> air::getSizesAsValues(air::ChannelInterface op) {
  OpBuilder b(op);
  return getValueOrCreateConstantIndexOp(b, op.getLoc(), op.getMixedSizes());
}
SmallVector<Value> air::getStridesAsValues(air::ChannelInterface op) {
  OpBuilder b(op);
  return getValueOrCreateConstantIndexOp(b, op.getLoc(), op.getMixedStrides());
}

bool air::isDefaultDataAccessPattern(ArrayRef<OpFoldResult> memcpy_sizes,
                                     ArrayRef<OpFoldResult> memcpy_strides) {
  if (memcpy_sizes.size() != memcpy_strides.size())
    return false;
  // If the sizes and strides were already accessing the memref in default
  // order, then wraps and strides are not needed
  if (memcpy_sizes.empty() || memcpy_strides.empty())
    return true;
  if (memcpy_sizes.size() == 1 && memcpy_strides.size() == 1) {
    auto stepsize = mlir::getConstantIntValue(memcpy_strides[0]);
    if (stepsize && *stepsize == 1)
      return true;
  }
  uint64_t stride_factor = 1;
  for (int i = memcpy_sizes.size() - 1; i >= 0; i--) {
    auto stepsize = mlir::getConstantIntValue(memcpy_strides[i]);
    auto wrap = mlir::getConstantIntValue(memcpy_sizes[i]);
    // Conservative: a non-constant wrap or stride can't be proven default.
    if (!stepsize || !wrap)
      return false;
    if (*wrap == 1 && *stepsize == 0)
      continue; // dummy dimension.
    if (static_cast<uint64_t>(*stepsize) != stride_factor)
      return false;
    stride_factor *= static_cast<uint64_t>(*wrap);
  }
  return true;
}

// True when the wraps/strides lower to a single linear shim BD: a contiguous
// row-major body, optionally preceded by outer size==1 dummies or outer
// stride==0 dims (the latter fold into the BD repeat_count). Inner stride==0
// with size>1 is rejected -- it cannot fold into one linear BD.
bool air::isContiguousRowMajorOrRepeated(ArrayRef<OpFoldResult> sizes,
                                         ArrayRef<OpFoldResult> strides) {
  if (sizes.size() != strides.size())
    return false;
  if (sizes.empty())
    return true;
  int firstBodyDim = 0;
  for (; firstBodyDim < static_cast<int>(sizes.size()); ++firstBodyDim) {
    auto sz = mlir::getConstantIntValue(sizes[firstBodyDim]);
    auto st = mlir::getConstantIntValue(strides[firstBodyDim]);
    if (!st)
      return false;
    // A stride-0 dim repeats the run, whether its size is known or not.
    if ((sz && *sz == 1) || *st == 0)
      continue;
    break;
  }
  uint64_t stride_factor = 1;
  for (int i = static_cast<int>(sizes.size()) - 1; i >= firstBodyDim; --i) {
    auto sz = mlir::getConstantIntValue(sizes[i]);
    auto st = mlir::getConstantIntValue(strides[i]);
    if (!st)
      return false;
    // A run-time size that continues the run, as its outermost dim, makes
    // the run's length known only at run time.
    if (!sz)
      return i == firstBodyDim && static_cast<uint64_t>(*st) == stride_factor;
    if (*sz == 1)
      continue;
    if (static_cast<uint64_t>(*st) != stride_factor)
      return false;
    stride_factor *= static_cast<uint64_t>(*sz);
  }
  return true;
}

// Check if the volume of sizes equals the volume of the memref.
// Return true if equal, and return false if any size value is not constant,
// or memref shape isn't static.
bool air::isVolumeEqualToMemrefVolume(SmallVector<Value> memcpy_sizes,
                                      BaseMemRefType memref) {
  if (!memref.hasStaticShape())
    return false;
  std::optional<SmallVector<int64_t>> sizes =
      getConstantIntValues(getAsOpFoldResult(memcpy_sizes));
  return sizes && llvm::product_of(*sizes) == memref.getNumElements();
}

// Get the memref size along a given dimension, that the access pattern actually
// covers.
SmallVector<int64_t>
air::getEffectiveMemrefSizeFromAccessPattern(SmallVector<int> memref_shape,
                                             SmallVector<Value> sizes,
                                             SmallVector<Value> strides) {
  return getEffectiveMemrefSizeFromAccessPattern(
      memref_shape, getAsOpFoldResult(sizes), getAsOpFoldResult(strides));
}

SmallVector<int64_t>
air::getEffectiveMemrefSizeFromAccessPattern(ArrayRef<int> memref_shape,
                                             ArrayRef<OpFoldResult> sizes,
                                             ArrayRef<OpFoldResult> strides) {
  SmallVector<int64_t> access_bounds(memref_shape.size(), 1);
  // A runtime-valued size or stride has no constant to divide by, so there is
  // no access bound to compute: keep the memref at its declared shape instead
  // of dereferencing an empty optional.
  for (auto vals : {sizes, strides})
    for (OpFoldResult v : vals)
      if (!getConstantIntValue(v))
        return SmallVector<int64_t>(memref_shape.begin(), memref_shape.end());
  for (int i = sizes.size() - 1; i >= 0; i--) {
    int current_memref_volume = 1;
    for (int j = memref_shape.size() - 1; j >= 0; j--) {
      current_memref_volume *= memref_shape[j];
      if (llvm::divideFloorSigned(*getConstantIntValue(strides[i]),
                                  current_memref_volume))
        continue;
      int64_t bound =
          llvm::divideFloorSigned(*getConstantIntValue(strides[i]),
                                  current_memref_volume / memref_shape[j]) *
          *getConstantIntValue(sizes[i]);
      access_bounds[j] = std::max(access_bounds[j], bound);
    }
  }
  // When an inner extent is larger than an outer stride, consecutive slots
  // overlap: the per-dimension bounds above do not hold, since the last slot
  // ends past stride * size, possibly inside an inner dimension. Keep the
  // inner dimensions whole and bound dim 0 by the last element touched.
  if (!memref_shape.empty() && llvm::all_of(sizes, [](OpFoldResult s) {
        return *getConstantIntValue(s) > 0;
      })) {
    SmallVector<std::pair<int64_t, int64_t>> dims; // (stride, size)
    int64_t last = 0;
    for (auto [size, stride] : llvm::zip(sizes, strides)) {
      int64_t sz = *getConstantIntValue(size),
              st = *getConstantIntValue(stride);
      last += (sz - 1) * st;
      if (sz > 1 && st > 0)
        dims.push_back({st, sz});
    }
    llvm::sort(dims);
    bool overlap = false;
    for (unsigned k = 0; k + 1 < dims.size(); k++)
      overlap |= dims[k + 1].first < dims[k].first * dims[k].second;
    if (overlap) {
      int64_t inner = 1;
      for (unsigned j = 1; j < memref_shape.size(); j++) {
        access_bounds[j] = memref_shape[j];
        inner *= memref_shape[j];
      }
      access_bounds[0] =
          std::max(access_bounds[0], llvm::divideCeilSigned(last + 1, inner));
    }
  }
  return access_bounds;
}

// Get the overall data access pattern from air.channel ops which access the
// memref.
SmallVector<int64_t>
air::getDataAccessShapeFromMemcpyOp(Value memref,
                                    ArrayRef<AccessPattern> patterns) {
  auto memref_shape = getTensorShape(memref.getType());
  SmallVector<int64_t> overall_access_bounds(memref_shape.size(), 1);
  for (auto pattern : patterns) {
    SmallVector<int64_t> access_bounds(memref_shape.size(), 1);
    // Empty offsets list means default data access pattern spaning the entire
    // memref
    if (std::get<0>(pattern).empty())
      for (unsigned i = 0; i < memref_shape.size(); i++)
        access_bounds[i] = memref_shape[i];
    else
      access_bounds = getEffectiveMemrefSizeFromAccessPattern(
          memref_shape, std::get<1>(pattern), std::get<2>(pattern));
    // Update overall access bounds.
    for (unsigned i = 0; i < memref_shape.size(); i++)
      overall_access_bounds[i] =
          std::max(overall_access_bounds[i], access_bounds[i]);
  }
  return overall_access_bounds;
}

air::AccessPattern air::writeAccessPattern(air::ChannelInterface chanOp) {
  return {chanOp.getMixedOffsets(), chanOp.getMixedSizes(),
          chanOp.getMixedStrides()};
}

namespace {
// How the shrink's offset rewrite (getUpdatedOffsetAfterShrinkage) treats the
// herd tile indices a value reaches. It zeroes one that is the offset itself
// or an operand of the offset's defining op, and, when that op is an
// air.execute, every one its body uses. A tile index reached any deeper keeps
// its range over the herd.
enum class OffsetDepth {
  Offset,       // The offset value itself.
  Operand,      // Read directly by the offset's op: tile indices zeroed.
  InOffsetBody, // Defined inside the offset's air.execute body.
  Deeper,       // Anything further away: tile indices keep their range.
};
} // namespace

// The [min, max] that `v` takes in the herd body once the shrink has rewritten
// the offset it feeds, or std::nullopt if `v` is computed by an op not modelled
// here. Ranges combine by interval arithmetic, so they may be wider than the
// values actually taken, never narrower.
static std::optional<std::pair<int64_t, int64_t>>
getOffsetRangeAfterShrinkage(Value v, OffsetDepth depth,
                             air::ExecuteOp offsetExec = nullptr) {
  using Range = std::pair<int64_t, int64_t>;
  if (auto c = getConstantIntValue(v))
    return Range{*c, *c};
  if (auto herd = air::getHerdArgOwner(v)) {
    if (depth == OffsetDepth::Offset || depth == OffsetDepth::Operand)
      return Range{0, 0};
    for (auto [id, size] : llvm::zip(herd.getIds(), herd.getSizeOperands()))
      if (v == id)
        if (auto n = getConstantIntValue(size))
          return Range{0, *n - 1};
    for (auto [arg, size] : llvm::zip(herd.getSize(), herd.getSizeOperands()))
      if (v == arg)
        if (auto n = getConstantIntValue(size))
          return Range{*n, *n};
    return std::nullopt;
  }
  if (auto forOp = scf::getForInductionVarOwner(v)) {
    auto lb = getConstantIntValue(forOp.getLowerBound());
    auto step = getConstantIntValue(forOp.getStep());
    auto trips = air::getStaticScfForTripCountAsInt(forOp);
    if (!lb || !step || !trips || *step <= 0 || *trips <= 0)
      return std::nullopt;
    return Range{*lb, *lb + (*trips - 1) * *step};
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return std::nullopt;

  if (auto exec = dyn_cast<air::ExecuteOp>(def)) {
    unsigned idx = llvm::find(exec.getResults(), v) - exec.getResults().begin();
    Value yielded = exec.getBody().getTerminator()->getOperand(idx);
    if (depth == OffsetDepth::Offset)
      return getOffsetRangeAfterShrinkage(yielded, OffsetDepth::InOffsetBody,
                                          exec);
    return getOffsetRangeAfterShrinkage(yielded, OffsetDepth::Deeper);
  }
  auto nextDepth = [&](Value operand) {
    if (depth == OffsetDepth::Offset)
      return OffsetDepth::Operand;
    if (depth == OffsetDepth::InOffsetBody)
      return offsetExec.getRegion().isAncestor(operand.getParentRegion())
                 ? OffsetDepth::InOffsetBody
                 : OffsetDepth::Operand;
    return OffsetDepth::Deeper;
  };
  auto operandRange = [&](Value operand) {
    return getOffsetRangeAfterShrinkage(operand, nextDepth(operand),
                                        offsetExec);
  };
  // Whether a tile index read as `operand` is one the rewrite zeroes.
  auto zeroedAsOperand = [&](Value operand) {
    return nextDepth(operand) == OffsetDepth::Operand;
  };

  if (auto apply = dyn_cast<affine::AffineApplyOp>(def)) {
    // The map's value with every input at 0, plus each distinct operand's
    // coefficient times that operand's range.
    AffineMap map = apply.getAffineMap();
    auto constant = air::evaluateConstantsInMap(
        map, SmallVector<std::optional<int64_t>>(map.getNumSymbols(), 0),
        SmallVector<std::optional<int64_t>>(map.getNumDims(), 0),
        apply.getContext());
    SetVector<Value> operands(llvm::from_range, apply.getMapOperands());
    bool linear = constant && llvm::all_of(operands, [&](Value operand) {
                    return air::getAffineApplyCoefficient(apply, operand);
                  });
    if (!linear) {
      // Bounded as a whole by value-bounds analysis instead, with the tile
      // indices the rewrite removes at 0. Inside an offset's air.execute the
      // rewrite also zeroes tile indices that the map's operands are computed
      // from, which value-bounds would see unchanged, so such a map is not
      // bounded.
      if (depth == OffsetDepth::InOffsetBody)
        return std::nullopt;
      SmallVector<AffineExpr> dims, syms;
      unsigned nd = map.getNumDims();
      for (auto [i, operand] : llvm::enumerate(apply.getMapOperands())) {
        AffineExpr e = i < nd ? getAffineDimExpr(i, apply.getContext())
                              : getAffineSymbolExpr(i - nd, apply.getContext());
        if (air::getHerdArgOwner(operand) && zeroedAsOperand(operand))
          e = getAffineConstantExpr(0, apply.getContext());
        (i < nd ? dims : syms).push_back(e);
      }
      AffineMap zeroed =
          map.replaceDimsAndSymbols(dims, syms, nd, map.getNumSymbols());
      using VB = ValueBoundsConstraintSet;
      VB::Variable var(zeroed, apply.getMapOperands());
      ValueBoundsOptions closed;
      closed.closedUB = true;
      FailureOr<int64_t> lo =
          VB::computeConstantBound(presburger::BoundType::LB, var);
      FailureOr<int64_t> hi = VB::computeConstantBound(
          presburger::BoundType::UB, var, nullptr, closed);
      if (failed(lo) || failed(hi))
        return std::nullopt;
      return Range{*lo, *hi};
    }
    Range range{*constant, *constant};
    for (Value operand : operands) {
      auto c = air::getAffineApplyCoefficient(apply, operand);
      if (*c == 0)
        continue;
      auto r = operandRange(operand);
      if (!r)
        return std::nullopt;
      range.first += *c > 0 ? *c * r->first : *c * r->second;
      range.second += *c > 0 ? *c * r->second : *c * r->first;
    }
    return range;
  }
  if (auto delinearize = dyn_cast<affine::AffineDelinearizeIndexOp>(def)) {
    auto linear = operandRange(delinearize.getLinearIndex());
    if (!linear || linear->first < 0)
      return std::nullopt;
    // The basis has one entry per result when it names the outer bound, and
    // one fewer when it does not.
    SmallVector<OpFoldResult> basis = delinearize.getMixedBasis();
    unsigned numResults = delinearize.getNumResults();
    unsigned shift = numResults - basis.size();
    unsigned r = cast<OpResult>(v).getResultNumber();
    int64_t inner = 1;
    for (unsigned j = r + 1; j < numResults; j++) {
      auto b = getConstantIntValue(basis[j - shift]);
      if (!b || *b <= 0)
        return std::nullopt;
      inner *= *b;
    }
    Range range{0, linear->second / inner};
    if (r >= shift) {
      auto b = getConstantIntValue(basis[r - shift]);
      if (!b || *b <= 0)
        return std::nullopt;
      range.second = std::min(range.second, *b - 1);
    }
    return range;
  }
  if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def)) {
    auto lhs = operandRange(def->getOperand(0));
    auto rhs = operandRange(def->getOperand(1));
    if (!lhs || !rhs)
      return std::nullopt;
    if (isa<arith::AddIOp>(def))
      return Range{lhs->first + rhs->first, lhs->second + rhs->second};
    if (isa<arith::SubIOp>(def))
      return Range{lhs->first - rhs->second, lhs->second - rhs->first};
    int64_t products[] = {lhs->first * rhs->first, lhs->first * rhs->second,
                          lhs->second * rhs->first, lhs->second * rhs->second};
    return Range{*llvm::min_element(products), *llvm::max_element(products)};
  }
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(def)) {
    // A cast keeps the value only if it fits the narrower of the two types
    // and, for the unsigned cast, is not negative: index_castui of an i8 -1 is
    // 255.
    auto r = operandRange(def->getOperand(0));
    auto width = [](Type t) {
      return t.isIndex() ? IndexType::kInternalStorageBitWidth
                         : t.getIntOrFloatBitWidth();
    };
    unsigned bits = std::min(width(def->getOperand(0).getType()),
                             width(def->getResult(0).getType()));
    if (!r || !llvm::isIntN(bits, r->first) || !llvm::isIntN(bits, r->second) ||
        (isa<arith::IndexCastUIOp>(def) && r->first < 0))
      return std::nullopt;
    return r;
  }
  return std::nullopt;
}

std::optional<std::pair<int64_t, int64_t>>
air::getShrunkOffsetRange(Value offset) {
  return getOffsetRangeAfterShrinkage(offset, OffsetDepth::Offset);
}

bool air::dependsOnHerdId(Value v) {
  llvm::SmallPtrSet<Value, 8> seen;
  SmallVector<Value> work{v};
  while (!work.empty()) {
    Value x = work.pop_back_val();
    if (!seen.insert(x).second)
      continue;
    if (auto herd = getHerdArgOwner(x)) {
      if (llvm::is_contained(herd.getIds(), x))
        return true;
      continue;
    }
    Operation *def = x.getDefiningOp();
    if (!def)
      continue;
    // The op's operands, and those of the ops in its regions (an air.execute's
    // body, the arms of a branch yielding the value).
    def->walk(
        [&](Operation *op) { llvm::append_range(work, op->getOperands()); });
  }
  return false;
}

// The access pattern of an access starting at `offsets` and covering
// `accessExtents[d]` elements along each dimension d. Each dimension's size is
// the highest offset it takes after the shrink rewrites it plus its access
// extent, paired with that dimension's own stride. An unknown offset or extent,
// or an offset that can go negative, gives the full dimension; an empty pattern
// means the whole memref.
static air::AccessPattern
writeExtentPattern(Operation *op, Value base, ArrayRef<OpFoldResult> offsets,
                   ArrayRef<std::optional<int64_t>> accessExtents) {
  auto memrefTy = llvm::dyn_cast<MemRefType>(base.getType());
  SmallVector<int64_t> memrefStrides;
  int64_t memrefOffset;
  if (!memrefTy ||
      failed(memrefTy.getStridesAndOffset(memrefStrides, memrefOffset)))
    return {};

  Builder builder(op->getContext());
  SmallVector<OpFoldResult> offsetVals, sizes, strides;
  for (auto [dim, offset, accessExtent] :
       llvm::enumerate(offsets, accessExtents)) {
    int64_t dimSize = memrefTy.getDimSize(dim);
    if (ShapedType::isDynamic(dimSize) ||
        ShapedType::isDynamic(memrefStrides[dim]))
      return {};
    std::optional<std::pair<int64_t, int64_t>> range;
    if (auto c = getConstantIntValue(offset))
      range = {*c, *c};
    else
      range = getOffsetRangeAfterShrinkage(cast<Value>(offset),
                                           OffsetDepth::Offset);
    std::optional<int64_t> maxOffset;
    if (range && range->first >= 0)
      maxOffset = range->second;
    int64_t extent = dimSize;
    if (maxOffset && accessExtent)
      extent = std::min(dimSize, *maxOffset + *accessExtent);
    offsetVals.push_back(offset);
    sizes.push_back(builder.getIndexAttr(extent));
    strides.push_back(builder.getIndexAttr(memrefStrides[dim]));
  }
  return {offsetVals, sizes, strides};
}

// A memref.subview covers (size - 1) * stride + 1 elements from its offset.
air::AccessPattern air::writeAccessPattern(memref::SubViewOp subview) {
  SmallVector<std::optional<int64_t>> accessExtents;
  for (auto [size, stride] :
       llvm::zip_equal(subview.getMixedSizes(), subview.getMixedStrides())) {
    auto constSize = getConstantIntValue(size);
    auto constStride = getConstantIntValue(stride);
    if (constSize && constStride && *constSize > 0)
      accessExtents.push_back((*constSize - 1) * *constStride + 1);
    else
      accessExtents.push_back(std::nullopt);
  }
  return writeExtentPattern(subview, subview.getSource(),
                            subview.getMixedOffsets(), accessExtents);
}

// A vector transfer covers the slice getTransferChunkAccessed gives: the
// vector's size along each memref dimension its permutation map names, one
// element along the others, and nothing extra for a broadcast dimension.
air::AccessPattern air::writeAccessPattern(VectorTransferOpInterface transfer) {
  if (transfer.getVectorType().isScalable())
    return {};
  auto accessExtents = llvm::to_vector_of<std::optional<int64_t>>(
      transfer.getTransferChunkAccessed());
  return writeExtentPattern(transfer, transfer.getBase(),
                            getAsOpFoldResult(transfer.getIndices()),
                            accessExtents);
}

SmallVector<int64_t>
air::getDataAccessShapeFromMemcpyOp(Value memref,
                                    SmallVector<Operation *> users) {
  if (users.empty())
    return SmallVector<int64_t>();
  SmallVector<AccessPattern> accessPatterns;
  for (auto user : users) {
    if (auto chanUser = dyn_cast_if_present<air::ChannelInterface>(user))
      accessPatterns.push_back(writeAccessPattern(chanUser));
    else if (auto svUser = dyn_cast_if_present<memref::SubViewOp>(user))
      accessPatterns.push_back(writeAccessPattern(svUser));
    else if (auto transfer =
                 dyn_cast_if_present<VectorTransferOpInterface>(user))
      accessPatterns.push_back(writeAccessPattern(transfer));
  }
  return getDataAccessShapeFromMemcpyOp(memref, accessPatterns);
}

// Update strides after memref shrinkage. Assuming there is only one dimension
// being shrunk.
SmallVector<int>
air::getUpdatedStridesAfterShrinkage(SmallVector<int> old_memref_shape,
                                     SmallVector<int64_t> new_memref_shape,
                                     SmallVector<Value> strides) {
  SmallVector<int> new_strides(strides.size(), -1);
  int shrinkage_volume = 1;
  int shrinkage_factor = 1;
  for (int j = old_memref_shape.size() - 1; j >= 0; j--) {
    shrinkage_volume *= old_memref_shape[j];
    if (old_memref_shape[j] != new_memref_shape[j]) {
      shrinkage_factor =
          llvm::divideCeilSigned(old_memref_shape[j], new_memref_shape[j]);
      break;
    }
  }
  for (int i = strides.size() - 1; i >= 0; i--) {
    if (llvm::divideFloorSigned(*getConstantIntValue(strides[i]),
                                shrinkage_volume))
      new_strides[i] = llvm::divideCeilSigned(*getConstantIntValue(strides[i]),
                                              shrinkage_factor);
    else
      new_strides[i] = *getConstantIntValue(strides[i]);
  }
  return new_strides;
}

// Update offsets after memref shrinkage.
SmallVector<int>
air::getUpdatedOffsetsAfterShrinkage(SmallVector<int> old_memref_shape,
                                     SmallVector<int64_t> new_memref_shape,
                                     SmallVector<Value> offsets) {
  SmallVector<int> new_offsets(offsets.size(), -1);
  for (int i = 0; i < (int)offsets.size(); i++) {
    int memref_idx = i + old_memref_shape.size() - offsets.size();
    if (memref_idx >= 0) {
      // Reset offset to zero, if the user air.channel put/get has offset being
      // variant wrt a parent spatial iteration space (e.g. air.herd,
      // scf.parallel).
      if (offsets[i].getDefiningOp()) {
        if (auto exec = dyn_cast_if_present<air::ExecuteOp>(
                offsets[i].getDefiningOp())) {
          for (auto &childOp : exec.getChildOps())
            for (auto oper : childOp.getOperands())
              if (getHerdArgOwner(oper))
                new_offsets[i] = 0;
        } else {
          // Generic case: check if any operand of the defining op (e.g.
          // affine.apply, arith.muli) depends on a herd induction variable.
          Operation *defOp = offsets[i].getDefiningOp();
          for (auto oper : defOp->getOperands())
            if (getHerdArgOwner(oper))
              new_offsets[i] = 0;
        }
      } else {
        // If offset is some block argument
        if (getHerdArgOwner(offsets[i]))
          new_offsets[i] = 0;
        else if (scf::getParallelForInductionVarOwner(offsets[i]))
          new_offsets[i] = 0;
        else if (scf::getForInductionVarOwner(offsets[i]))
          continue;
        else
          return SmallVector<int>(); // Offset is block argument to an unknown
                                     // iteration space.
      }
    }
  }
  return new_offsets;
}

// Given a dimension on wrap-and-stride list, infer the dimension on memref that
// this pattern spans completely on.
std::optional<int>
air::getMemrefDimFromOffsetDim(int dimOnOffset, SmallVector<Value> offsets,
                               SmallVector<Value> strides,
                               SmallVector<int> memrefShape) {
  std::optional<int> output = std::nullopt;
  if (memrefShape.empty())
    return std::nullopt;
  if (offsets.empty())
    return std::nullopt;
  if (dimOnOffset >= (int)offsets.size()) {
    return std::nullopt; // Dimension exceeds offsets rank.
  }

  // Get stride value which corresponds to accessing each memref dimension,
  // highest dimension first.
  int memrefRank = memrefShape.size();
  SmallVector<int> memrefDimStrides(memrefRank, 1);
  int currentStride = 1;
  for (int i = memrefRank - 1; i >= 0; i--) {
    memrefDimStrides[i] = currentStride;
    currentStride *= memrefShape[i];
  }

  // Find the dimension on memref shape with given stride value.
  auto strideVal = getConstantIntValue(strides[dimOnOffset]);
  if (!strideVal) {
    return std::nullopt; // Non-static stride value in data access pattern, NYI.
  }
  for (unsigned i = 0; i < memrefDimStrides.size(); i++)
    if (*strideVal == memrefDimStrides[i]) {
      output = i;
      return output;
    }
  return std::nullopt;
}

// Given a dimension on memref shape, infer the dimension on wrap-and-stride
// list that spans on this memref dimension.
std::optional<int>
air::getOffsetDimFromMemrefDim(int dimOnMemref, SmallVector<Value> strides,
                               SmallVector<int> memrefShape) {
  std::optional<int> output = std::nullopt;
  if (memrefShape.empty())
    return std::nullopt;
  if (strides.empty())
    return std::nullopt;
  if (dimOnMemref >= (int)memrefShape.size()) {
    return std::nullopt; // Dimension exceeds memref rank.
  }

  // Get stride value which corresponds to accessing the current memref
  // dimension.
  int memrefRank = memrefShape.size();
  int memrefStride = 1;
  for (int i = memrefRank - 1; i > dimOnMemref; i--)
    memrefStride *= memrefShape[i];

  // Find the dimension on wrap-and-stride list with given stride value.
  for (unsigned i = 0; i < strides.size(); i++) {
    auto strideVal = getConstantIntValue(strides[i]);
    if (!strideVal) {
      return std::nullopt; // Non-static stride value in data access pattern,
                           // NYI.
    }
    if (*strideVal == memrefStride) {
      output = i;
      return output;
    }
  }
  return std::nullopt;
}

// Evaluate the affine expression of affine map on a sparse vector of constant
// ints.
std::optional<int64_t>
air::evaluateConstantsInMap(AffineMap map,
                            SmallVector<std::optional<int64_t>> symAndDimInputs,
                            MLIRContext *ctx) {
  std::optional<int64_t> output = std::nullopt;
  if (map.getNumSymbols() == symAndDimInputs.size()) {
    return evaluateConstantsInMap(map, symAndDimInputs,
                                  SmallVector<std::optional<int64_t>>{}, ctx);
  } else if (map.getNumDims() == symAndDimInputs.size()) {
    return evaluateConstantsInMap(map, SmallVector<std::optional<int64_t>>{},
                                  symAndDimInputs, ctx);
  } else
    return output;
}
std::optional<int64_t> air::evaluateConstantsInMap(
    AffineMap map, SmallVector<std::optional<int64_t>> symbolInputs,
    SmallVector<std::optional<int64_t>> dimInputs, MLIRContext *ctx) {
  if (map.getNumSymbols() != symbolInputs.size())
    return std::nullopt;
  if (map.getNumDims() != dimInputs.size())
    return std::nullopt;
  Builder b(ctx);
  SmallVector<Attribute> operands;
  for (std::optional<int64_t> v :
       llvm::concat<std::optional<int64_t>>(dimInputs, symbolInputs))
    operands.push_back(v ? b.getIndexAttr(*v) : Attribute());
  SmallVector<int64_t> results;
  map.partialConstantFold(operands, &results);
  if (results.size() != 1)
    return std::nullopt;
  return results.front();
}

// Extend the lookupOrDefault method to operate on a vector of values.
Value air::lookupOrDefaultRange(Value v, IRMapping &remap) {
  return remap.lookupOrDefault(v);
}
SmallVector<Value> air::lookupOrDefaultRange(SmallVectorImpl<Value> &vec,
                                             IRMapping &remap) {
  SmallVector<Value> output;
  for (auto v : vec) {
    output.push_back(remap.lookupOrDefault(v));
  }
  return output;
}
SmallVector<Value> air::lookupOrDefaultRange(OperandRange vec,
                                             IRMapping &remap) {
  SmallVector<Value> output;
  for (auto v : vec) {
    output.push_back(remap.lookupOrDefault(v));
  }
  return output;
}

// Extend isPure method to operate on air.execute.
bool air::isPure(Operation *op) {
  bool result = mlir::isPure(op);
  if (auto execOp = dyn_cast_if_present<air::ExecuteOp>(op))
    result = llvm::all_of(execOp.getChildOps(), [](Operation &childOp) {
      return mlir::isPure(&childOp);
    });
  return result;
}

bool air::isEffectFree(Operation *op) {
  return air::isPure(op) || mlir::isMemoryEffectFree(op);
}

void air::getUsedConstsDefinedAbove(MutableArrayRef<Region> region,
                                    SmallVector<Value, 4> &constants) {
  llvm::SetVector<Value> region_args;
  getUsedValuesDefinedAbove(region, region_args);
  for (Value v : region_args) {
    if (isa_and_present<arith::ConstantOp, ub::PoisonOp>(v.getDefiningOp()))
      constants.push_back(v);
  }
}

void air::getUsedArgsDefinedAbove(MutableArrayRef<Region> region,
                                  SmallVector<Value, 4> &args) {
  llvm::SetVector<Value> region_args;
  getUsedValuesDefinedAbove(region, region_args);
  for (Value v : region_args) {
    if (!isa_and_present<arith::ConstantOp, ub::PoisonOp>(v.getDefiningOp()))
      args.push_back(v);
  }
}

void air::replaceAllUsesOfConstsInRegionWithNew(SmallVector<Value, 4> constants,
                                                OpBuilder builder,
                                                Region &region) {
  for (auto c : constants) {
    replaceAllUsesInRegionWith(
        c, builder.clone(*c.getDefiningOp())->getResult(0), region);
  }
}

// Return if the given block contains N ops which are impure and aren't async
// wait ops (such as air.wait_all).
bool air::hasNImpureOps(Block *block, unsigned N) {
  unsigned counter = 0;
  for (auto &o : block->without_terminator()) {
    if (air::isPure(&o))
      continue;
    if (isa<air::WaitAllOp>(o))
      continue;
    counter++;
  }
  return counter == N;
}

// Get backward slice to a vector of values, within a specified region.
void air::getBackwardSliceInRegion(OpBuilder builder, Region *region,
                                   SmallVectorImpl<Value> &vals,
                                   SetVector<Operation *> &backwardSlices) {
  BackwardSliceOptions bsOptions{
      [&](Operation *o) { return region->isAncestor(o->getParentRegion()); }};
  if (!region)
    return;
  for (auto val : vals) {
    auto valDefOp = val.getDefiningOp();
    if (!valDefOp)
      continue;
    if (!region->isAncestor(valDefOp->getParentRegion()))
      continue;
    // Get backward slices
    SetVector<Operation *> valBS;
    (void)getBackwardSlice(valDefOp, &valBS, bsOptions);
    for (auto b : valBS) {
      backwardSlices.insert(b);
    }
    backwardSlices.insert(valDefOp);
  }
}

// Buffer all allocations of L3 memref directly within the func op's body into
// the func op's arguments.
struct BufferMemrefToFuncArgsPattern : public OpRewritePattern<func::FuncOp> {
  using OpRewritePattern<func::FuncOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(func::FuncOp funcOp,
                                PatternRewriter &rewriter) const override {

    if (funcOp.isExternal())
      return failure();

    SmallVector<Type, 6> memrefTypes;
    llvm::SetVector<Value> memrefs;
    for (auto &op : funcOp.getFunctionBody().getOps()) {
      if (!isa<memref::AllocOp, memref::AssumeAlignmentOp>(op))
        continue;
      for (auto res : op.getResults()) {
        BaseMemRefType resType =
            dyn_cast_if_present<BaseMemRefType>(res.getType());
        if (!resType)
          continue;
        if (air::isL3(resType))
          memrefs.insert(res);
      }
    }
    for (auto memref : memrefs)
      memrefTypes.push_back(memref.getType());
    if (memrefs.empty())
      return failure();

    // Append memref to function's arguments.
    auto functionType = funcOp.getFunctionType();
    auto newArgTypes = llvm::to_vector<6>(
        llvm::concat<const Type>(functionType.getInputs(), memrefTypes));
    auto newFunctionType = FunctionType::get(funcOp.getContext(), newArgTypes,
                                             functionType.getResults());
    funcOp.setType(newFunctionType);

    // Add the new arguments to the entry block if the function is not external.
    Location loc = funcOp.getLoc();
    for (Value v : memrefs) {
      auto newArg = funcOp.front().addArgument(v.getType(), loc);
      v.replaceAllUsesWith(newArg);
    }
    return success();
  }

private:
};

void air::populateBufferMemrefToFuncArgsPattern(RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns.insert<BufferMemrefToFuncArgsPattern>(ctx);
}

// Find a common region that contains all ops, or ancestors of ops, until it
// reaches a specified parent op.
Region *
air::findCommonRegionContainingAllAncestors(SmallVector<Operation *> ops,
                                            Operation *until) {
  Region *region = ops.front()->getParentRegion();
  while (llvm::any_of(ops, [region](Operation *op) {
    return !region->isAncestor(op->getParentRegion());
  })) {
    // Failed to find any shared region within the parent IsolatedFromAbove op
    // body.
    if (until && region->getParentOp() == until)
      return nullptr;
    region = region->getParentRegion();
    if (!region)
      return nullptr;
  }
  return region;
}

// Generate composed affine apply op from arith addi op operating on Index
// values.
affine::AffineApplyOp
air::consructComposedAffineApplyOpFromArithAddI(OpBuilder &builder,
                                                arith::AddIOp addOp) {
  if (!addOp)
    return affine::AffineApplyOp();
  if (llvm::any_of(addOp->getOperands(),
                   [](Value operand) { return !operand.getType().isIndex(); }))
    return affine::AffineApplyOp();
  builder.setInsertionPoint(addOp);
  auto map = AffineMap::get(
      0, 2, builder.getAffineSymbolExpr(0) + builder.getAffineSymbolExpr(1));
  return affine::makeComposedAffineApply(
      builder, addOp.getLoc(), map,
      getAsOpFoldResult({addOp.getLhs(), addOp.getRhs()}));
}

// Generate composed affine apply op from arith muli op operating on Index
// values.
affine::AffineApplyOp
air::consructComposedAffineApplyOpFromArithMulI(OpBuilder &builder,
                                                arith::MulIOp mulOp) {
  if (!mulOp)
    return affine::AffineApplyOp();
  if (llvm::any_of(mulOp->getOperands(),
                   [](Value operand) { return !operand.getType().isIndex(); }))
    return affine::AffineApplyOp();
  builder.setInsertionPoint(mulOp);
  auto map = AffineMap::get(
      0, 2, builder.getAffineSymbolExpr(0) * builder.getAffineSymbolExpr(1));
  return affine::makeComposedAffineApply(
      builder, mulOp.getLoc(), map,
      getAsOpFoldResult({mulOp.getLhs(), mulOp.getRhs()}));
}

/// Get bands of loops that are valid to tile from the top-level of `f`.
/// Ref: mlir/lib/Dialect/Affine/Transforms/LoopTiling.cpp
void air::getTopLevelTileableBands(
    func::FuncOp f, std::vector<SmallVector<affine::AffineForOp, 6>> &bands) {
  // Get maximal perfect nest of 'affine.for' ops starting from root
  // (inclusive).
  for (affine::AffineForOp forOp : f.getOps<affine::AffineForOp>()) {
    SmallVector<affine::AffineForOp, 6> band;
    getPerfectlyNestedLoops(band, forOp);
    if (isTilingValid(band))
      bands.push_back(band);
  }
}

Operation *air::cloneOpAndOperands(RewriterBase &rewriter, IRMapping &remap,
                                   Operation *op,
                                   function_ref<bool(Operation *)> canClone) {
  // 1) Collect backward slice of 'op' (producers).
  SetVector<Operation *> backwardSlice;
  BackwardSliceOptions bsOptions{/*filter=*/canClone};
  (void)getBackwardSlice(op, &backwardSlice, bsOptions);
  // 2) Clone producers if not already mapped.
  for (auto b : backwardSlice)
    if (air::isEffectFree(b))
      rewriter.clone(*b, remap);
  // 3) Finally clone the target op itself.
  auto new_op = rewriter.clone(*op, remap);
  return new_op;
}

bool air::moveWithPureBackwardSlice(Operation *op, Operation *dest,
                                    bool after) {
  Block *blk = op->getBlock();
  BackwardSliceOptions bsOpts;
  bsOpts.omitBlockArguments = true;
  bsOpts.filter = [&](Operation *o) { return o->getBlock() == blk; };
  llvm::SetVector<Operation *> slice;
  (void)getBackwardSlice(op, &slice, bsOpts);
  // Relocating a side-effecting op could cross a hazard; bail and let the
  // caller skip the reorder rather than risk changing semantics.
  if (llvm::any_of(slice, [](Operation *o) { return !isMemoryEffectFree(o); }))
    return false;
  // Nor may op land after a user of its results (e.g. the next put waiting on
  // its token): a caller moving a chain one op at a time would otherwise leave
  // the user behind once the user's own move bails above.
  for (Operation *user : op->getUsers()) {
    Operation *a = blk->findAncestorOpInBlock(*user);
    if (a && (a->isBeforeInBlock(dest) || (after && a == dest)))
      return false;
  }
  // The slice ops `op` lands ahead of, found before anything moves: each move
  // may cost a renumbering of the block at the next order query.
  SmallVector<Operation *> trailing;
  for (Operation *s : slice)
    if ((!after && s == dest) || dest->isBeforeInBlock(s))
      trailing.push_back(s);
  if (after)
    op->moveAfter(dest);
  else
    op->moveBefore(dest);
  // getBackwardSlice yields deps-first order; pulling each trailing slice op to
  // just before `op` in that order keeps the operands' mutual order valid.
  for (Operation *s : trailing)
    s->moveBefore(op);
  return true;
}

bool air::opOrAncestorIsDominantOver(Operation *a, Operation *b) {
  Region *commonRegion = air::findCommonRegionContainingAllAncestors(
      SmallVector<Operation *>{a, b}, nullptr);
  auto aAncestor = commonRegion->findAncestorOpInRegion(*a);
  auto bAncestor = commonRegion->findAncestorOpInRegion(*b);
  if (!aAncestor || !bAncestor)
    return false;
  DominanceInfo domInfo(aAncestor);
  return domInfo.properlyDominates(aAncestor, bAncestor);
}

LogicalResult air::linearizeBufferTransfers(
    Block &block, const llvm::DenseSet<Operation *> &writers,
    const llvm::DenseSet<Operation *> &readers,
    SmallVectorImpl<BufferTransferRun> &out, bool runTime) {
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
      SmallVector<BufferTransferRun> body;
      if (failed(linearizeBufferTransfers(*loop.getBody(), writers, readers,
                                          body, runTime)))
        return failure();
      bool fills = llvm::any_of(body, [&](const BufferTransferRun &i) {
        return writers.contains(i.op);
      });
      if (!fills) {
        for (BufferTransferRun i : body)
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
    if (failed(linearizeBufferTransfers(op.getRegion(0).front(), writers,
                                        readers, out, runTime)))
      return failure();
  }
  return success();
}

std::optional<SmallVector<std::pair<Operation *, int64_t>>>
air::getFillReadCounts(Value buffer_memref, bool *hostChainOut) {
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
  if (hostChainOut)
    *hostChainOut = hostChain;
  SmallVector<BufferTransferRun> seq;
  if (failed(linearizeBufferTransfers(scope->getRegion(0).front(), writers,
                                      readers, seq, hostChain)))
    return std::nullopt;
  // Reads of each fill: the reads after it, up to the next fill; the reads
  // before the first fill belong to the last (the chain is circular).
  SmallVector<std::pair<Operation *, int64_t>> fills;
  int64_t lead = 0;
  for (BufferTransferRun i : seq) {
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
  return fills;
}

} // namespace xilinx
