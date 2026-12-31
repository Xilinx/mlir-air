//===- AIRDmaToChannel.cpp --------------------------------------*- C++ -*-===//
//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "air/Transform/AIRDmaToChannel.h"
#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Util/Dependency.h"
#include "air/Util/Util.h"

#include "mlir/Analysis/FlatLinearValueConstraints.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/IR/Iterators.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"

#include <map>
#include <numeric>

using namespace mlir;

#define DEBUG_TYPE "dma-to-channel"

namespace xilinx {

static void generateYieldAndOrReduceToScfLoop(OpBuilder builder,
                                              MLIRContext *ctx,
                                              scf::ParallelOp scf_par) {

  // Check if scf::YieldOp already exists in scf parallel
  SmallVector<scf::YieldOp, 2> y_ops(scf_par.getOps<scf::YieldOp>());
  if (y_ops.size()) {
    if (y_ops.size() != 1) {
      scf_par->emitOpError("number of yield op isn't one.");
      return;
    }
    builder.setInsertionPoint(y_ops[0]);
  } else {
    builder.setInsertionPointToEnd(scf_par.getBody());
  }

  auto wait_all_op_yielded = air::WaitAllOp::create(
      builder, scf_par.getLoc(), air::AsyncTokenType::get(ctx),
      SmallVector<Value, 1>{});
  auto reduce_op = air::createSCFReduceForAsyncSCFParallel(
      builder, scf_par.getLoc(), wait_all_op_yielded.getAsyncToken(), ctx);
  builder.setInsertionPointToEnd(scf_par.getBody());

  wait_all_op_yielded->setAttr("hoist", StringAttr::get(ctx, "dep"));
  reduce_op->setAttr("hoist", StringAttr::get(ctx, "dep"));
  reduce_op.walk([&](mlir::Operation *o) {
    if (!isa<scf::YieldOp>(o)) {
      o->setAttr("hoist", StringAttr::get(ctx, "dep"));
    }
  });
}

static void getLeavesInDepGraph(Operation *op, SetVector<Value> &leaves_list) {
  // A token yielded out of a branch leaves through the branch's results.
  if (isa<scf::YieldOp>(op) &&
      isa<scf::IfOp, scf::IndexSwitchOp>(op->getParentOp()))
    op = op->getParentOp();
  SmallVector<Value> tokens;
  for (auto res : op->getResults())
    if (isa<air::AsyncTokenType>(res.getType()))
      tokens.push_back(res);
  for (auto token : tokens) {
    if (token.use_empty()) {
      leaves_list.insert(token);
    } else {
      for (auto u : token.getUsers())
        getLeavesInDepGraph(u, leaves_list);
    }
  }
}

static void getLeavesInDepGraph(Value v, SetVector<Value> &leaves_list) {
  for (auto u : v.getUsers())
    getLeavesInDepGraph(u, leaves_list);
}

static air::WaitAllOp
generateWaitAllToDanglingTokens(OpBuilder &builder, MLIRContext *ctx,
                                SmallVector<Value> inputTokens) {
  OpBuilder::InsertionGuard guard(builder);
  SmallVector<Value, 1> yield_token;
  // Collect dangling leaves into yield
  SetVector<Value> dep_list;
  for (auto token : inputTokens) {
    getLeavesInDepGraph(token, dep_list);
  }
  return air::WaitAllOp::create(builder, builder.getUnknownLoc(),
                                air::AsyncTokenType::get(ctx),
                                dep_list.takeVector());
}

// Yields, for each token the loop carries, a wait on the dangling tokens in
// the loop body, and `values` in order for the other iter_args. A token that
// no op in the body waits on is waited on itself, so that the loop passes it
// on.
static scf::YieldOp generateYieldAndOrReduceToScfLoop(OpBuilder &builder,
                                                      MLIRContext *ctx,
                                                      scf::ForOp scf_loop,
                                                      ValueRange values = {}) {
  OpBuilder::InsertionGuard guard(builder);
  // Collect dangling leaves into yield
  SmallVector<Value> inputTokens;
  for (Value arg : scf_loop.getRegionIterArgs())
    if (isa<air::AsyncTokenType>(arg.getType()))
      inputTokens.push_back(arg);
  Value token;
  if (!inputTokens.empty()) {
    auto wa_op = generateWaitAllToDanglingTokens(builder, ctx, inputTokens);
    for (Value t : inputTokens) {
      SetVector<Value> leaves;
      getLeavesInDepGraph(t, leaves);
      if (leaves.empty())
        wa_op.getAsyncDependenciesMutable().append(t);
    }
    // Whether an op waiting on `t`, directly or through ops in the body, sits
    // in a branch op's regions: it may not run in a trip.
    auto waitedOnInRegion = [&](Value t) {
      llvm::DenseSet<Value> seen;
      SmallVector<Value> work{t};
      while (!work.empty()) {
        Value v = work.pop_back_val();
        if (!seen.insert(v).second)
          continue;
        for (Operation *user : v.getUsers()) {
          if (user == wa_op)
            continue;
          if (user->getBlock() != scf_loop.getBody())
            return true;
          for (Value r : user->getResults())
            if (isa<air::AsyncTokenType>(r.getType()))
              work.push_back(r);
        }
      }
      return false;
    };
    // Such a token is waited on itself, so that every trip passes it on.
    for (Value t : inputTokens)
      if (!llvm::is_contained(wa_op.getAsyncDependencies(), t) &&
          waitedOnInRegion(t)) {
        SmallVector<Value> deps{t};
        llvm::append_range(deps, wa_op.getAsyncDependencies());
        wa_op.getAsyncDependenciesMutable().assign(deps);
      }
    // A region op with no async operands (an scf.index_switch) is not reached
    // from the loop's tokens; its dangling results are waited on too.
    for (Operation &op : scf_loop.getBody()->without_terminator())
      if (&op != wa_op && op.getNumRegions())
        for (Value r : op.getResults())
          if (isa<air::AsyncTokenType>(r.getType()) && r.use_empty() &&
              !llvm::is_contained(wa_op.getAsyncDependencies(), r))
            wa_op.getAsyncDependenciesMutable().append(r);
    wa_op->setAttr("hoist", StringAttr::get(ctx, "dep"));
    token = wa_op.getAsyncToken();
  }
  SmallVector<Value> yielded;
  auto value = values.begin();
  for (Value arg : scf_loop.getRegionIterArgs())
    yielded.push_back(isa<air::AsyncTokenType>(arg.getType()) ? token
                                                              : *value++);
  return scf::YieldOp::create(builder, builder.getUnknownLoc(), yielded);
}

// The scf.for loop that carries `v`, as iter_arg or result `index`, unless
// `v` is an async token.
static scf::ForOp getLoopCarryingValue(Value v, unsigned &index) {
  if (isa<air::AsyncTokenType>(v.getType()))
    return nullptr;
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || arg.getArgNumber() < loop.getNumInductionVars())
      return nullptr;
    index = arg.getArgNumber() - loop.getNumInductionVars();
    return loop;
  }
  auto loop = v.getDefiningOp<scf::ForOp>();
  if (loop)
    index = cast<OpResult>(v).getResultNumber();
  return loop;
}

// The values the branches of an scf.if or affine.if yield for its non-token
// result `v`: a clone keeping the if, or a flattened one, takes them from
// there.
static SmallVector<Value> getYieldedValues(OpResult v) {
  SmallVector<Value> yielded;
  Operation *ifOp = v.getOwner();
  if (!isa<scf::IfOp, affine::AffineIfOp>(ifOp) ||
      isa<air::AsyncTokenType>(v.getType()))
    return yielded;
  for (Region &r : ifOp->getRegions())
    if (!r.empty())
      yielded.push_back(
          r.front().getTerminator()->getOperand(v.getResultNumber()));
  return yielded;
}

// Whether cloneOpsInBlock clones `op`, marked "hoist", with its operands. A
// DMA not being hoisted, or a channel op that stays (the internal half of a
// DMA, or one the user wrote), becomes a wait on its tokens instead: the
// values it reads are not needed where it is hoisted to.
static bool isClonedWithOperands(Operation *op) {
  auto dep = op->getAttrOfType<StringAttr>("loop-carried-dep");
  if (isa<air::DmaMemcpyNdOp>(op))
    return dep != nullptr;
  if (isa<air::ChannelInterface>(op))
    return dep && dep.getValue() != "internalGetPut";
  return true;
}

// Whether hoisting `loop` carries its iter_arg `index`: an op marked "hoist"
// and cloned with its operands reads the iter_arg or the loop's result, or
// passes it on to such an op as a loop's yielded or initial value, or as a
// value an if yields. An op in an air.execute counts if the execute is marked
// and cloned whole, being pure.
static bool isCarriedForHoistedOps(scf::ForOp loop, unsigned index) {
  SmallVector<Value> work{loop.getRegionIterArgs()[index],
                          loop.getResult(index)};
  DenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      unsigned i = use.getOperandNumber();
      if (isa<scf::YieldOp, affine::AffineYieldOp>(user)) {
        Operation *parent = user->getParentOp();
        if (auto next = dyn_cast<scf::ForOp>(parent)) {
          work.push_back(next.getRegionIterArgs()[i]);
          work.push_back(next.getResult(i));
        } else if (isa<scf::IfOp, affine::AffineIfOp>(parent) &&
                   user->getBlock() == &parent->getRegion(0).front()) {
          work.push_back(parent->getResult(i));
        }
      } else if (auto next = dyn_cast<scf::ForOp>(user);
                 next && i >= next.getNumControlOperands()) {
        i -= next.getNumControlOperands();
        work.push_back(next.getRegionIterArgs()[i]);
        work.push_back(next.getResult(i));
      } else if (auto exec = user->getParentOfType<air::ExecuteOp>()) {
        if (exec->hasAttr("hoist") && air::isPure(exec))
          return true;
      } else if (user->hasAttr("hoist") && isClonedWithOperands(user)) {
        return true;
      }
    }
  }
  return false;
}

// Keeps in `slice` the pure ops whose values the hoisted code uses, and adds
// what computes the values that scf.for loops carry for it, with the loops and
// the bodies of the air.execute ops it adds. The other ops in the slice are
// cloned, or become waits, with their operands, and so is a pure op whose
// result such an op reads. A loop carries a value one of them reads, as
// iter_arg or result, so its yielded and initial values are needed too. Pure
// ops nothing cloned reads are dropped: their clones would be dead, and could
// read a value no clone defines.
static void keepUsedOpsAndCarriedValues(SetVector<Operation *> &slice,
                                        const BackwardSliceOptions &options) {
  // Ops in an air.execute are cloned with it, keeping their marks.
  auto droppable = [](Operation *op) {
    return air::isPure(op) &&
           (op->getNumRegions() == 0 || isa<air::ExecuteOp>(op)) &&
           !op->getParentOfType<air::ExecuteOp>();
  };
  DenseSet<Operation *> used;
  DenseSet<Value> carried;
  SmallVector<Operation *> ops;
  SmallVector<Value> values;
  auto useValue = [&](Value v) {
    unsigned i = 0;
    if (scf::ForOp loop = getLoopCarryingValue(v, i)) {
      slice.insert(loop);
      if (used.insert(loop).second)
        ops.push_back(loop);
      if (carried.insert(loop.getRegionIterArgs()[i]).second) {
        values.push_back(loop.getBody()->getTerminator()->getOperand(i));
        values.push_back(loop.getInitArgs()[i]);
      }
      return;
    }
    Operation *def = v.getDefiningOp();
    if (!def)
      return;
    if (!slice.contains(def)) {
      if (options.filter && !options.filter(def))
        return;
      (void)getBackwardSlice(def, &slice, options);
      slice.insert(def);
    }
    if (used.insert(def).second)
      ops.push_back(def);
    llvm::append_range(values, getYieldedValues(cast<OpResult>(v)));
  };
  auto useOperands = [&](Operation *op) {
    // An effect-free region op is cloned whole, so what its regions use from
    // above is used too.
    bool whole = isa<air::ExecuteOp>(op)
                     ? air::isPure(op)
                     : op->getNumRegions() && !isa<LoopLikeOpInterface>(op) &&
                           air::isEffectFree(op);
    if (whole)
      visitUsedValuesDefinedAbove(op->getRegions(), [&](OpOperand *use) {
        values.push_back(use->get());
      });
    auto loop = dyn_cast<scf::ForOp>(op);
    for (OpOperand &use : op->getOpOperands())
      if (!loop || use.getOperandNumber() < loop.getNumControlOperands() ||
          isa<air::AsyncTokenType>(use.get().getType()))
        values.push_back(use.get());
  };
  // The slice grows while it is walked; indexing reaches the added ops too.
  for (unsigned n = 0;;) {
    if (!values.empty()) {
      useValue(values.pop_back_val());
    } else if (!ops.empty()) {
      useOperands(ops.pop_back_val());
    } else if (n < slice.size()) {
      Operation *op = slice[n++];
      if (auto exec = dyn_cast<air::ExecuteOp>(op))
        exec.getRegion().walk([&](Operation *child) {
          if (!child->hasTrait<OpTrait::IsTerminator>())
            slice.insert(child);
        });
      if (!droppable(op) && !op->getParentOfType<air::ExecuteOp>() &&
          used.insert(op).second)
        ops.push_back(op);
    } else {
      break;
    }
  }
  slice.remove_if(
      [&](Operation *op) { return droppable(op) && !used.contains(op); });
}

// Greater than zero while cloning the branches of a flattened conditional: the
// clones run whether or not the condition held.
static thread_local unsigned unguardedCloneDepth = 0;
namespace {
struct UnguardedCloneScope {
  UnguardedCloneScope() { ++unguardedCloneDepth; }
  ~UnguardedCloneScope() { --unguardedCloneDepth; }
};
// Within it, an affine.if is cloned with its guard, not flattened: ops hoisted
// together over the hierarchy's whole domain, some of them under a guard.
static thread_local unsigned keepGuardsDepth = 0;
struct KeepGuardsScope {
  KeepGuardsScope() { ++keepGuardsDepth; }
  ~KeepGuardsScope() { --keepGuardsDepth; }
};
} // namespace

static SmallVector<Operation *>
cloneScfIndexSwitchUsingRemap(OpBuilder &builder, IRMapping &remap,
                              scf::IndexSwitchOp sw);

namespace air {
static bool isHostComputable(Value v, Operation *herd);
} // namespace air

// Set when a switch cannot be cloned; the pass then fails.
static thread_local bool switchCloneRejected = false;

// The async tokens `ops` define in `blk`. A cloned region op also returns the
// ops of its regions, whose tokens do not dominate a join in `blk`.
static SmallVector<Value> visibleTokens(ArrayRef<Operation *> ops, Block *blk) {
  SmallVector<Value> tokens;
  for (Operation *op : ops)
    if (op->getBlock() == blk)
      for (Value r : op->getResults())
        if (isa<air::AsyncTokenType>(r.getType()))
          tokens.push_back(r);
  return tokens;
}

// Whether `op` reads a non-token value defined in its air hierarchy that
// `remap` has no clone of, as an operand or in its regions.
static bool readsUnclonedValue(Operation *op, IRMapping &remap) {
  auto hier = op->getParentOfType<air::HierarchyInterface>();
  if (!hier)
    return false;
  auto uncloned = [&](Value v) {
    if (isa<air::AsyncTokenType>(v.getType()) || remap.contains(v))
      return false;
    Operation *owner = v.getParentRegion()->getParentOp();
    return owner == hier.getOperation() || hier->isProperAncestor(owner);
  };
  if (llvm::any_of(op->getOperands(), uncloned))
    return true;
  bool found = false;
  visitUsedValuesDefinedAbove(
      op->getRegions(), [&](OpOperand *use) { found |= uncloned(use->get()); });
  return found;
}

// Clone ops in a block.
SmallVector<Operation *> air::cloneOpsInBlock(Block *blk, OpBuilder &builder,
                                              IRMapping &remap) {
  SmallVector<Operation *> clonedOps;
  for (Operation &o : blk->without_terminator()) {
    if (!o.hasAttr("hoist")) {
      if (air::isAsyncOp(&o)) {
        auto wa_op = air::replaceAsyncOpWithWaitAll(builder, remap, &o, false);
        wa_op->setAttr("hoist", StringAttr::get(o.getContext(), "dep"));
        clonedOps.push_back(wa_op);
      }
      continue;
    }
    if (auto child_for_op = dyn_cast_if_present<LoopLikeOpInterface>(o)) {
      auto clonedScfLoopOps =
          air::cloneScfLoopUsingRemap(builder, remap, child_for_op);
      clonedOps.insert(clonedOps.end(), clonedScfLoopOps.begin(),
                       clonedScfLoopOps.end());
    } else if (auto channel_op =
                   dyn_cast_if_present<air::ChannelInterface>(o)) {
      auto depAttr = o.getAttrOfType<StringAttr>("loop-carried-dep");
      bool isInternalGetPut =
          depAttr && depAttr.getValue().str() == "internalGetPut";
      // A user-written channel op pulled into the backward slice as a
      // transitive dependency of a DMA being hoisted. It has "hoist"
      // (guaranteed true here — line 119 filters non-hoist ops) but no
      // "loop-carried-dep" (only DMA-derived channel ops receive that
      // attribute; see labelBackwardSlice below). Must not be cloned to
      // segment level — replace with wait_all to preserve async token chain.
      bool isUserWrittenChannel = !depAttr;
      if (isInternalGetPut || isUserWrittenChannel) {
        if (air::isAsyncOp(&o)) {
          auto wa_op =
              air::replaceAsyncOpWithWaitAll(builder, remap, &o, false);
          wa_op->setAttr("hoist", StringAttr::get(o.getContext(), "dep"));
          clonedOps.push_back(wa_op);
        }
      } else {
        clonedOps.push_back(builder.clone(o, remap));
      }
    } else if (auto aif_op = dyn_cast_if_present<affine::AffineIfOp>(o)) {
      auto clonedAifOps = air::cloneAffineIfUsingRemap(builder, remap, aif_op);
      clonedOps.insert(clonedOps.end(), clonedAifOps.begin(),
                       clonedAifOps.end());
    } else if (auto scf_if_op = dyn_cast_if_present<scf::IfOp>(o)) {
      auto clonedScfIfOps =
          air::cloneScfIfUsingRemap(builder, remap, scf_if_op);
      clonedOps.insert(clonedOps.end(), clonedScfIfOps.begin(),
                       clonedScfIfOps.end());
    } else if (auto sw = dyn_cast<scf::IndexSwitchOp>(o);
               sw && !air::isEffectFree(&o)) {
      auto clonedSwitchOps = cloneScfIndexSwitchUsingRemap(builder, remap, sw);
      clonedOps.insert(clonedOps.end(), clonedSwitchOps.begin(),
                       clonedSwitchOps.end());
    } else if (auto dma_op = dyn_cast_if_present<air::DmaMemcpyNdOp>(o)) {
      if (o.hasAttr("loop-carried-dep"))
        clonedOps.push_back(builder.clone(o, remap));
      else {
        auto wa_op = air::replaceAsyncOpWithWaitAll(builder, remap, &o, false);
        wa_op->setAttr("hoist", StringAttr::get(o.getContext(), "dep"));
        clonedOps.push_back(wa_op);
      }
    } else if (!air::isPure(&o) && air::isEffectFree(&o) &&
               unguardedCloneDepth > 0) {
      // A clone here runs without the condition that guarded the original,
      // which may be what keeps it defined (a division by a value the
      // condition checks for zero).
      o.emitOpError("cannot be hoisted out of the condition that guards it: "
                    "it is not speculatable");
    } else if ((!air::isEffectFree(&o) && !isa<air::WaitAllOp>(o)) ||
               (isa<air::ExecuteOp>(o) && readsUnclonedValue(&o, remap))) {
      // Ops with memory effects are not repeated in the hoisted code.
      // Effect-free ops are cloned even when they are not speculatable (e.g.
      // arith.divsi), since the hoisted ops may use their results. A pure
      // air.execute that reads a value the hoisted code has no clone of (a
      // memref.view of a buffer the hierarchy allocates) keeps only its
      // dependencies.
      if (air::isAsyncOp(&o)) {
        auto wa_op = air::replaceAsyncOpWithWaitAll(builder, remap, &o, false);
        wa_op->setAttr("hoist", StringAttr::get(o.getContext(), "dep"));
        clonedOps.push_back(wa_op);
      }
    } else {
      clonedOps.push_back(builder.clone(o, remap));
    }
  }
  return clonedOps;
}

SmallVector<Operation *>
air::cloneAffineIfUsingRemap(OpBuilder builder, IRMapping &remap,
                             affine::AffineIfOp aif_op) {
  SmallVector<Operation *> clonedOps;
  // Ops hoisted together over the hierarchy's whole domain keep their guard:
  // an scf.if testing the affine.if's set on the cloned induction variables
  // (no affine symbols in an scf.parallel), each branch yielding the tokens of
  // what it cloned, and the values it yields. A guard without results yields
  // one token, for the ops after it to wait for. An affine.if choosing values
  // (an offset), and moving no data, is kept as an scf.if everywhere:
  // flattened, it would take its then-branch's values at every point.
  bool choosesValues = air::isEffectFree(aif_op) &&
                       llvm::any_of(aif_op.getResultTypes(), [](Type t) {
                         return !isa<air::AsyncTokenType>(t);
                       });
  if (keepGuardsDepth > 0 || choosesValues) {
    Location loc = aif_op.getLoc();
    SmallVector<Value> operands =
        llvm::map_to_vector(aif_op.getOperands(),
                            [&](Value v) { return remap.lookupOrDefault(v); });
    IntegerSet set = aif_op.getIntegerSet();
    // The ops computing the condition are kept by the cleanup of the hoisted
    // loop, as the scf.if is.
    Block *blk = builder.getInsertionBlock();
    Block::iterator ip = builder.getInsertionPoint();
    Operation *before = ip == blk->begin() ? nullptr : &*std::prev(ip);
    auto markCondOps = [&]() {
      for (Operation *o = before ? before->getNextNode() : &blk->front();
           o && (ip == blk->end() || o != &*ip); o = o->getNextNode())
        o->setAttr("hoist", StringAttr::get(builder.getContext(), "dep"));
    };
    ValueRange dims = ValueRange(operands).take_front(set.getNumDims());
    ValueRange syms = ValueRange(operands).drop_front(set.getNumDims());
    Value cond = arith::ConstantIntOp::create(builder, loc, 1, 1);
    for (unsigned i = 0; i < set.getNumConstraints(); i++) {
      Value e = affine::expandAffineExpr(builder, loc, set.getConstraint(i),
                                         dims, syms);
      Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
      Value c = arith::CmpIOp::create(builder, loc,
                                      set.isEq(i) ? arith::CmpIPredicate::eq
                                                  : arith::CmpIPredicate::sge,
                                      e, zero);
      cond = arith::AndIOp::create(builder, loc, cond, c);
    }
    markCondOps();
    SmallVector<Type> resultTypes(aif_op.getResultTypes());
    if (resultTypes.empty())
      resultTypes.push_back(air::AsyncTokenType::get(builder.getContext()));
    auto newIf = scf::IfOp::create(builder, loc, resultTypes, cond,
                                   /*withElseRegion=*/true);
    newIf->setAttr("hoist", StringAttr::get(builder.getContext(), "dep"));
    clonedOps.push_back(newIf);
    auto cloneBranch = [&](Block *from, Block *to) {
      OpBuilder::InsertionGuard guard(builder);
      if (to->mightHaveTerminator())
        builder.setInsertionPoint(to->getTerminator());
      else
        builder.setInsertionPointToEnd(to);
      SmallVector<Operation *> cloned;
      if (from)
        cloned = cloneOpsInBlock(from, builder, remap);
      for (auto *op : cloned)
        if (isa<air::ChannelInterface>(op))
          clonedOps.push_back(op);
      SmallVector<Value> tokens = visibleTokens(cloned, to);
      SmallVector<Value> yielded;
      for (unsigned i = 0; i < newIf.getNumResults(); i++) {
        if (!isa<air::AsyncTokenType>(newIf.getResult(i).getType())) {
          yielded.push_back(
              remap.lookupOrDefault(from->getTerminator()->getOperand(i)));
          continue;
        }
        SmallVector<Value> deps(tokens);
        if (from && i < aif_op.getNumResults()) {
          Value v = from->getTerminator()->getOperand(i);
          if (remap.contains(v) && !llvm::is_contained(deps, remap.lookup(v)))
            deps.push_back(remap.lookup(v));
        }
        auto wa = air::WaitAllOp::create(
            builder, aif_op.getLoc(),
            air::AsyncTokenType::get(builder.getContext()), deps);
        wa->setAttr("hoist", StringAttr::get(builder.getContext(), "dep"));
        yielded.push_back(wa.getAsyncToken());
      }
      scf::YieldOp::create(builder, aif_op.getLoc(), yielded);
    };
    cloneBranch(aif_op.getThenBlock(), newIf.thenBlock());
    cloneBranch(aif_op.hasElse() ? aif_op.getElseBlock() : nullptr,
                newIf.elseBlock());
    for (auto [oldRes, newRes] :
         llvm::zip(aif_op.getResults(), newIf.getResults()))
      remap.map(oldRes, newRes);
    return clonedOps;
  }
  // Otherwise clone the affine if op body instead of the if op, flattening
  // both then/else blocks into the parent scope.
  UnguardedCloneScope unguarded;
  auto clonedThenOps = cloneOpsInBlock(aif_op.getThenBlock(), builder, remap);
  clonedOps.insert(clonedOps.end(), clonedThenOps.begin(), clonedThenOps.end());
  if (aif_op.hasElse()) {
    auto clonedElseOps = cloneOpsInBlock(aif_op.getElseBlock(), builder, remap);
    clonedOps.insert(clonedOps.end(), clonedElseOps.begin(),
                     clonedElseOps.end());
  }

  // When the affine.if has results (e.g., async tokens from
  // air-specialize-dma-broadcast), map them to replacement values so
  // downstream uses don't become orphaned (SSA dominance fix for #1484).
  if (aif_op.getNumResults() > 0) {
    // Check whether any results are async tokens.
    bool hasAsyncTokenResult = false;
    for (Value res : aif_op.getResults()) {
      if (isa<air::AsyncTokenType>(res.getType())) {
        hasAsyncTokenResult = true;
        break;
      }
    }

    // Fallback mapping source for all non-token results (and for token
    // results if we fail to build a wait_all): the then-block's yielded
    // values, remapped through the IRMapping.
    auto thenYield = aif_op.getThenBlock()->getTerminator();

    air::WaitAllOp waitAllOp;
    if (hasAsyncTokenResult) {
      // Collect async tokens produced by cloned ops to create a wait_all.
      SmallVector<Value> asyncDeps =
          visibleTokens(clonedOps, builder.getInsertionBlock());
      // Create a wait_all that merges all cloned ops' async tokens, which
      // can be used to replace async-token results of the affine.if.
      if (!asyncDeps.empty()) {
        waitAllOp = air::WaitAllOp::create(
            builder, aif_op.getLoc(),
            air::AsyncTokenType::get(aif_op->getContext()), asyncDeps);
        waitAllOp->setAttr("hoist",
                           StringAttr::get(aif_op->getContext(), "dep"));
        clonedOps.push_back(waitAllOp);
      }
    }

    // Map each affine.if result:
    //  - async-token results: to the wait_all token if it exists, otherwise
    //    to the corresponding remapped yielded value;
    //  - non-token results: always to the corresponding remapped yielded
    //    value.
    for (unsigned i = 0; i < aif_op.getNumResults(); i++) {
      Value ifResult = aif_op.getResult(i);
      Value mappedValue;
      if (isa<air::AsyncTokenType>(ifResult.getType()) && waitAllOp) {
        mappedValue = waitAllOp.getAsyncToken();
      } else {
        Value yieldedVal = thenYield->getOperand(i);
        mappedValue = remap.lookupOrDefault(yieldedVal);
      }
      remap.map(ifResult, mappedValue);
    }
  }

  return clonedOps;
}

SmallVector<Operation *> air::cloneScfIfUsingRemap(OpBuilder builder,
                                                   IRMapping &remap,
                                                   scf::IfOp scf_if_op) {
  // Clone scf.if preserving the if structure with remapped condition. An
  // scf.if with results keeps its structure too, each branch yielding the
  // tokens of what it cloned and the values it yields, as long as its
  // condition and those values were cloned along with it (or are defined
  // outside its hierarchy). Otherwise the branches are flattened.
  SmallVector<Operation *> clonedOps;
  auto hier = scf_if_op->getParentOfType<air::HierarchyInterface>();
  auto available = [&](Value v) {
    if (remap.contains(v))
      return true;
    Operation *owner = v.getParentRegion()->getParentOp();
    // Defined in a branch: cloned with it.
    if (scf_if_op->isAncestor(owner))
      return true;
    return !hier ||
           (owner != hier.getOperation() && !hier->isProperAncestor(owner));
  };
  bool valuesAvailable =
      scf_if_op.getNumResults() == 0 ||
      (remap.contains(scf_if_op.getCondition()) &&
       llvm::all_of(llvm::concat<Value>(scf_if_op.thenYield().getOperands(),
                                        scf_if_op.elseYield().getOperands()),
                    [&](Value v) {
                      return isa<air::AsyncTokenType>(v.getType()) ||
                             available(v);
                    }));
  if (!valuesAvailable) {
    // Flatten: clone body ops without the scf.if wrapper.
    UnguardedCloneScope unguarded;
    auto clonedThenOps = cloneOpsInBlock(scf_if_op.thenBlock(), builder, remap);
    clonedOps.insert(clonedOps.end(), clonedThenOps.begin(),
                     clonedThenOps.end());
    if (scf_if_op.elseBlock()) {
      auto clonedElseOps =
          cloneOpsInBlock(scf_if_op.elseBlock(), builder, remap);
      clonedOps.insert(clonedOps.end(), clonedElseOps.begin(),
                       clonedElseOps.end());
    }

    // Map scf.if results to replacement values so downstream uses don't
    // become orphaned (same pattern as cloneAffineIfUsingRemap).
    bool hasAsyncTokenResult = false;
    for (Value res : scf_if_op.getResults()) {
      if (isa<air::AsyncTokenType>(res.getType())) {
        hasAsyncTokenResult = true;
        break;
      }
    }

    auto thenYield = scf_if_op.thenBlock()->getTerminator();

    air::WaitAllOp waitAllOp;
    if (hasAsyncTokenResult) {
      SmallVector<Value> asyncDeps =
          visibleTokens(clonedOps, builder.getInsertionBlock());
      if (!asyncDeps.empty()) {
        waitAllOp = air::WaitAllOp::create(
            builder, scf_if_op.getLoc(),
            air::AsyncTokenType::get(scf_if_op->getContext()), asyncDeps);
        waitAllOp->setAttr("hoist",
                           StringAttr::get(scf_if_op->getContext(), "dep"));
        clonedOps.push_back(waitAllOp);
      }
    }

    for (unsigned i = 0; i < scf_if_op.getNumResults(); i++) {
      Value ifResult = scf_if_op.getResult(i);
      Value mappedValue;
      if (isa<air::AsyncTokenType>(ifResult.getType()) && waitAllOp) {
        mappedValue = waitAllOp.getAsyncToken();
      } else {
        Value yieldedVal = thenYield->getOperand(i);
        mappedValue = remap.lookupOrDefault(yieldedVal);
      }
      remap.map(ifResult, mappedValue);
    }

    return clonedOps;
  }

  // Remap the condition value.
  Value cond = remap.lookupOrDefault(scf_if_op.getCondition());

  bool hasElse = (scf_if_op.elseBlock() != nullptr);
  auto newIfOp = scf::IfOp::create(builder, scf_if_op.getLoc(),
                                   scf_if_op.getResultTypes(), cond,
                                   /*withElseRegion=*/hasElse);
  // Mark the new scf.if with "hoist" to prevent it from being erased during
  // the cleanup step that removes non-hoisted ops from the hoisted
  // scf.parallel.
  newIfOp->setAttr("hoist", StringAttr::get(builder.getContext(), "dep"));
  // Returned so that an enclosing join sees its token.
  clonedOps.push_back(newIfOp);

  auto cloneBranch = [&](Block *from, Block *to) {
    OpBuilder::InsertionGuard guard(builder);
    if (to->mightHaveTerminator())
      builder.setInsertionPoint(to->getTerminator());
    else
      builder.setInsertionPointToEnd(to);
    auto cloned = cloneOpsInBlock(from, builder, remap);
    for (auto *op : cloned)
      if (isa<air::ChannelInterface>(op))
        clonedOps.push_back(op);
    SmallVector<Value> tokens = visibleTokens(cloned, to);
    if (newIfOp.getNumResults() == 0)
      return;
    // Each result also waits on what the branch yielded for it, where that
    // was carried over.
    SmallVector<Value> yielded;
    for (Value v : from->getTerminator()->getOperands()) {
      if (!isa<air::AsyncTokenType>(v.getType())) {
        yielded.push_back(remap.lookupOrDefault(v));
        continue;
      }
      SmallVector<Value> deps(tokens);
      if (remap.contains(v) && !llvm::is_contained(deps, remap.lookup(v)))
        deps.push_back(remap.lookup(v));
      auto wa = air::WaitAllOp::create(
          builder, scf_if_op.getLoc(),
          air::AsyncTokenType::get(builder.getContext()), deps);
      wa->setAttr("hoist", StringAttr::get(builder.getContext(), "dep"));
      yielded.push_back(wa.getAsyncToken());
    }
    scf::YieldOp::create(builder, scf_if_op.getLoc(), yielded);
  };
  cloneBranch(scf_if_op.thenBlock(), newIfOp.thenBlock());
  if (hasElse)
    cloneBranch(scf_if_op.elseBlock(), newIfOp.elseBlock());

  for (auto [oldRes, newRes] :
       llvm::zip(scf_if_op.getResults(), newIfOp.getResults()))
    remap.map(oldRes, newRes);

  return clonedOps;
}

// Clone an scf.index_switch keeping its cases, each yielding the tokens of what
// it cloned. Unlike an scf.if it is never flattened: the cases are
// alternatives.
static SmallVector<Operation *>
cloneScfIndexSwitchUsingRemap(OpBuilder &builder, IRMapping &remap,
                              scf::IndexSwitchOp sw) {
  SmallVector<Operation *> clonedOps;
  bool onlyTokens = llvm::all_of(
      sw.getResultTypes(), [](Type t) { return isa<air::AsyncTokenType>(t); });
  auto hier = sw->getParentOfType<air::HierarchyInterface>();
  if (!onlyTokens || !remap.contains(sw.getArg()) ||
      (hier && !air::isHostComputable(sw.getArg(), hier))) {
    sw.emitOpError("cannot be hoisted with the transfers it holds: its "
                   "results must be async tokens and its selector computable "
                   "outside the hierarchy");
    switchCloneRejected = true;
    return clonedOps;
  }
  // A switch with no results gets a token, so that what encloses it can wait
  // for the transfers in its cases.
  SmallVector<Type> resultTypes(sw.getResultTypes());
  bool summary = resultTypes.empty();
  if (summary)
    resultTypes.push_back(air::AsyncTokenType::get(builder.getContext()));
  auto newSw = scf::IndexSwitchOp::create(builder, sw.getLoc(), resultTypes,
                                          remap.lookup(sw.getArg()),
                                          sw.getCases(), sw.getCases().size());
  newSw->setAttr("hoist", StringAttr::get(builder.getContext(), "dep"));
  clonedOps.push_back(newSw);
  for (auto [from, to] :
       llvm::zip_equal(sw->getRegions(), newSw->getRegions())) {
    OpBuilder::InsertionGuard guard(builder);
    builder.createBlock(&to);
    auto cloned = air::cloneOpsInBlock(&from.front(), builder, remap);
    clonedOps.append(cloned.begin(), cloned.end());
    SmallVector<Value> tokens = visibleTokens(cloned, &to.front());
    SmallVector<Value> yielded;
    auto join = [&](Value v) {
      SmallVector<Value> deps(tokens);
      if (v && remap.contains(v) && !llvm::is_contained(deps, remap.lookup(v)))
        deps.push_back(remap.lookup(v));
      auto wa = air::WaitAllOp::create(
          builder, sw.getLoc(), air::AsyncTokenType::get(builder.getContext()),
          deps);
      wa->setAttr("hoist", StringAttr::get(builder.getContext(), "dep"));
      yielded.push_back(wa.getAsyncToken());
    };
    for (Value v : from.front().getTerminator()->getOperands())
      join(v);
    if (summary)
      join(nullptr);
    scf::YieldOp::create(builder, sw.getLoc(), yielded);
  }
  for (auto [oldRes, newRes] : llvm::zip(sw.getResults(), newSw.getResults()))
    remap.map(oldRes, newRes);
  return clonedOps;
}

template <typename T>
SmallVector<Operation *>
air::cloneScfLoopUsingRemap(OpBuilder builder, IRMapping &remap, T loop_op,
                            air::ChannelInterface externalGetPut) {
  // An scf.for's hoisted copy carries the loop's tokens, and the values that
  // the ops hoisted with it use. The other values stay with the ops computing
  // them.
  SmallVector<unsigned> carried;
  SmallVector<Value> loop_init_args;
  for (auto [i, v] :
       llvm::enumerate(air::getAsyncDependenciesFromOp(loop_op))) {
    if constexpr (std::is_same_v<T, scf::ForOp>)
      if (!isa<air::AsyncTokenType>(v.getType()) &&
          !isCarriedForHoistedOps(loop_op, i))
        continue;
    carried.push_back(i);
    loop_init_args.push_back(v);
  }
  T new_loop_op =
      T::create(builder, builder.getUnknownLoc(),
                air::lookupOrDefaultRange(loop_op.getLowerBound(), remap),
                air::lookupOrDefaultRange(loop_op.getUpperBound(), remap),
                air::lookupOrDefaultRange(loop_op.getStep(), remap),
                air::lookupOrDefaultRange(loop_init_args, remap));

  OpBuilder::InsertionGuard guard(builder);

  // Remap newly created loop op
  for (auto [j, i] : llvm::enumerate(carried))
    remap.map(loop_op->getResult(i), new_loop_op->getResult(j));

  auto remapVals = [&](std::optional<SmallVector<OpFoldResult>> oldValues,
                       std::optional<SmallVector<OpFoldResult>> newValues) {
    if (!oldValues || !newValues)
      return;
    SmallVector<OpFoldResult> o = *oldValues;
    SmallVector<OpFoldResult> n = *newValues;
    for (auto p : llvm::zip(o, n))
      remap.map(cast<Value>(std::get<0>(p)), cast<Value>(std::get<1>(p)));
  };
  remapVals(loop_op.getLoopLowerBounds(), new_loop_op.getLoopLowerBounds());
  remapVals(loop_op.getLoopUpperBounds(), new_loop_op.getLoopUpperBounds());
  remapVals(loop_op.getLoopSteps(), new_loop_op.getLoopSteps());

  // scf.parallel has no iter_args; it carries its tokens in reductions.
  if (!loop_op.getRegionIterArgs().empty())
    for (auto [j, i] : llvm::enumerate(carried))
      remap.map(loop_op.getRegionIterArgs()[i],
                new_loop_op.getRegionIterArgs()[j]);

  for (auto p : llvm::zip(*loop_op.getLoopInductionVars(),
                          *new_loop_op.getLoopInductionVars()))
    remap.map(std::get<0>(p), std::get<1>(p));

  builder.setInsertionPointToStart(new_loop_op.getBody());
  auto clonedOps = cloneOpsInBlock(loop_op.getBody(), builder, remap);

  new_loop_op->setAttr("hoist",
                       StringAttr::get(loop_op->getContext(), "hoistedLoop"));
  new_loop_op->setAttr("loop-carried-dep",
                       StringAttr::get(loop_op->getContext(), "hoistedLoop"));

  // Generate yield op and/or reduce op if async
  if (!loop_init_args.empty()) {
    if constexpr (std::is_same_v<T, scf::ForOp>) {
      SmallVector<Value> values;
      Operation *yield = loop_op.getBody()->getTerminator();
      for (unsigned i : carried)
        if (!isa<air::AsyncTokenType>(yield->getOperand(i).getType()))
          values.push_back(remap.lookupOrDefault(yield->getOperand(i)));
      generateYieldAndOrReduceToScfLoop(builder, loop_op->getContext(),
                                        new_loop_op, values);
    } else {
      generateYieldAndOrReduceToScfLoop(builder, loop_op->getContext(),
                                        new_loop_op);
    }
  }

  clonedOps.push_back(new_loop_op);

  return clonedOps;
}

template <>
SmallVector<Operation *> air::cloneScfLoopUsingRemap<LoopLikeOpInterface>(
    OpBuilder builder, IRMapping &remap, LoopLikeOpInterface loop_op,
    air::ChannelInterface externalGetPut) {
  Operation *op = loop_op.getOperation();
  if (scf::ForOp fop = dyn_cast_if_present<scf::ForOp>(op)) {
    return cloneScfLoopUsingRemap(builder, remap, fop, externalGetPut);
  } else if (scf::ParallelOp pop = dyn_cast_if_present<scf::ParallelOp>(op)) {
    return cloneScfLoopUsingRemap(builder, remap, pop, externalGetPut);
  }
  loop_op.emitOpError("unsupported loop type");
  return SmallVector<Operation *>();
}

static scf::ParallelOp
hoistAIRHierToScfParallel(OpBuilder builder, Location loc, MLIRContext *ctx,
                          air::HierarchyInterface hierOp,
                          SmallVector<Operation *> targetOpsToHoist) {

  auto step = arith::ConstantIndexOp::create(builder, loc, 1);
  SmallVector<Value, 2> steps;
  SmallVector<Value, 2> lbs;
  SmallVector<Value, 2> ubs;

  // Infer the scf.parallel shape through any affine.if nest around the target
  // ops, until it reaches a parent spatial loop (e.g. scf.parallel or
  // air.hierarchy). Ops hoisted together with their guards kept take the
  // hierarchy's whole domain.
  SmallVector<std::pair<int, int>> conditionBounds;
  if (keepGuardsDepth > 0) {
    for (Value size : hierOp.getSizeOperands())
      conditionBounds.push_back(
          {0, static_cast<int>(*getConstantIntValue(size)) - 1});
  } else {
    std::vector<Operation *> affine_if_nest;
    Operation *spatial_loop = nullptr;
    (void)air::getAffineIfNestAndSpatialLoopFromOp(
        targetOpsToHoist.front(), affine_if_nest, spatial_loop);
    conditionBounds = air::getRectangularConditionBoundsThroughAffineIfs(
        targetOpsToHoist.front(), spatial_loop, affine_if_nest);
  }
  for (auto [lbs_int, ubs_int] : conditionBounds) {
    lbs.push_back(arith::ConstantIndexOp::create(builder, loc, lbs_int));
    ubs.push_back(arith::ConstantIndexOp::create(builder, loc, ubs_int + 1));
    steps.push_back(step);
  }

  auto hierAsyncIfOp =
      dyn_cast_if_present<air::AsyncOpInterface>(hierOp.getOperation());

  auto wa_op =
      air::WaitAllOp::create(builder, loc, air::AsyncTokenType::get(ctx),
                             hierAsyncIfOp.getAsyncDependencies());
  SmallVector<Value, 1> deps_in{wa_op.getAsyncToken()};
  scf::ParallelOp scf_par = nullptr;
  if (isAsyncOp(hierAsyncIfOp)) {
    scf_par = scf::ParallelOp::create(builder, loc, lbs, ubs, steps, deps_in);
    generateYieldAndOrReduceToScfLoop(builder, ctx, scf_par);
    // Users of the hierarchy wait on the hoisted loop and on the hierarchy
    // itself: the hierarchy's own work (e.g. a herd writing an L1 buffer a
    // later herd reads) stays ordered before them.
    Value hierToken = hierAsyncIfOp.getAsyncToken();
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointAfter(hierOp);
    auto joinOp = air::WaitAllOp::create(
        builder, loc, air::AsyncTokenType::get(ctx),
        SmallVector<Value>{air::getAsyncTokenFromOp(scf_par), hierToken});
    hierToken.replaceAllUsesExcept(joinOp.getAsyncToken(), joinOp);
  } else
    scf_par = scf::ParallelOp::create(builder, loc, lbs, ubs, steps);

  scf_par->setAttr("hoist", StringAttr::get(ctx, "hoistedLoop"));
  scf_par->setAttr("loop-carried-dep", StringAttr::get(ctx, "hoistedLoop"));

  return scf_par;
}

// Create channel symbol
static air::ChannelOp
createChannelOp(OpBuilder builder, ModuleOp module, std::string cname,
                Location loc, SmallVector<int64_t, 2> channel_bundle_sizes) {
  auto insertionCheckpoint = builder.saveInsertionPoint();
  Operation *o = &module.getBody()->front();
  while (dyn_cast_or_null<air::ChannelOp>(o))
    o = o->getNextNode();
  builder.setInsertionPoint(o);

  auto channel_op = air::ChannelOp::create(
      builder, loc, cname, builder.getI64ArrayAttr(channel_bundle_sizes),
      builder.getStringAttr("npu_dma_stream"));

  builder.restoreInsertionPoint(insertionCheckpoint);

  return channel_op;
}

// The part of `buf` a copy's offsets, sizes and strides (in elements, as a
// DMA takes them) select, or `buf` itself when all three are empty. Omitted
// leading offsets are 0.
static FailureOr<Value> copiedView(OpBuilder &b, Location loc, Value buf,
                                   ArrayRef<OpFoldResult> offsets,
                                   ArrayRef<OpFoldResult> sizes,
                                   ArrayRef<OpFoldResult> strides) {
  if (offsets.empty() && sizes.empty() && strides.empty())
    return buf;
  auto type = dyn_cast<MemRefType>(buf.getType());
  if (!type || !type.getLayout().isIdentity() ||
      sizes.size() != strides.size() || offsets.size() > sizes.size())
    return failure();
  SmallVector<OpFoldResult> allOffsets(sizes.size() - offsets.size(),
                                       b.getIndexAttr(0));
  llvm::append_range(allOffsets, offsets);
  Value offset = arith::ConstantIndexOp::create(b, loc, 0);
  SmallVector<int64_t> shape, steps;
  for (auto [o, n, st] : llvm::zip_equal(allOffsets, sizes, strides)) {
    Value term = arith::MulIOp::create(
        b, loc, getValueOrCreateConstantIndexOp(b, loc, o),
        getValueOrCreateConstantIndexOp(b, loc, st));
    offset = arith::AddIOp::create(b, loc, offset, term);
    shape.push_back(getConstantIntValue(n).value_or(ShapedType::kDynamic));
    steps.push_back(getConstantIntValue(st).value_or(ShapedType::kDynamic));
  }
  auto viewType = MemRefType::get(
      shape, type.getElementType(),
      StridedLayoutAttr::get(b.getContext(), ShapedType::kDynamic, steps),
      type.getMemorySpace());
  // Constant sizes and strides as attributes, as the view's type has them.
  auto folded = [&](ArrayRef<OpFoldResult> values) {
    return llvm::map_to_vector(values, [&](OpFoldResult v) -> OpFoldResult {
      if (auto c = getConstantIntValue(v))
        return b.getIndexAttr(*c);
      return v;
    });
  };
  return memref::ReinterpretCastOp::create(b, loc, viewType, buf, offset,
                                           folded(sizes), folded(strides))
      .getResult();
}

// A core's DMA cannot copy between two of its L1 buffers: such a copy in a
// herd becomes the core's own copy, in an air.execute when it is async.
static LogicalResult lowerL1Copies(ModuleOp module) {
  SmallVector<air::DmaMemcpyNdOp> copies;
  module.walk([&](air::DmaMemcpyNdOp op) {
    auto src = dyn_cast<BaseMemRefType>(op.getSrcMemref().getType());
    auto dst = dyn_cast<BaseMemRefType>(op.getDstMemref().getType());
    if (src && dst && air::isL1(src) && air::isL1(dst))
      copies.push_back(op);
  });
  for (air::DmaMemcpyNdOp op : copies) {
    if (!op->getParentOfType<air::HerdOp>())
      return op->emitOpError("copies between two L1 buffers outside a herd, "
                             "where no core can copy them");
    OpBuilder b(op);
    Location loc = op.getLoc();
    auto async = cast<air::AsyncOpInterface>(op.getOperation());
    air::ExecuteOp exec;
    if (op.getAsyncToken()) {
      exec = air::ExecuteOp::create(b, loc,
                                    air::AsyncTokenType::get(b.getContext()),
                                    async.getAsyncDependencies());
      b.setInsertionPointToStart(b.createBlock(&exec.getRegion()));
    } else if (!async.getAsyncDependencies().empty()) {
      // A synchronous copy still waits for its dependencies.
      air::WaitAllOp::create(b, loc, Type(), async.getAsyncDependencies());
    }
    auto src = copiedView(b, loc, op.getSrcMemref(), op.getMixedSrcOffsets(),
                          op.getMixedSrcSizes(), op.getMixedSrcStrides());
    auto dst = copiedView(b, loc, op.getDstMemref(), op.getMixedDstOffsets(),
                          op.getMixedDstSizes(), op.getMixedDstStrides());
    auto srcType =
        succeeded(src) ? dyn_cast<MemRefType>(src->getType()) : MemRefType();
    auto dstType =
        succeeded(dst) ? dyn_cast<MemRefType>(dst->getType()) : MemRefType();
    if (!srcType || !dstType || !srcType.hasStaticShape() ||
        srcType.getShape() != dstType.getShape())
      return op->emitOpError(
          "copies between two L1 buffers parts of different or unknown "
          "shapes, which a core's copy does not take");
    linalg::CopyOp::create(b, loc, *src, *dst);
    if (exec) {
      air::ExecuteTerminatorOp::create(b, loc);
      op.getAsyncToken().replaceAllUsesWith(exec.getAsyncToken());
    }
    op->erase();
  }
  return success();
}

static void replaceAIRDmaWithAIRChannelPairs(
    OpBuilder &builder, air::MemorySpace innerMemorySpace,
    air::DmaMemcpyNdOp op,
    SmallVector<air::ChannelInterface, 1> &internalGetPutVector,
    SmallVector<air::ChannelInterface, 1> &externalGetPutVector) {
  auto loc = op->getLoc();
  auto src = op.getSrcMemref();
  auto dst = op.getDstMemref();
  auto ctx = op->getContext();

  auto src_type = llvm::dyn_cast_if_present<BaseMemRefType>(src.getType());
  auto dst_type = llvm::dyn_cast_if_present<BaseMemRefType>(dst.getType());
  SmallVector<OpFoldResult> src_offsets = op.getMixedSrcOffsets();
  SmallVector<OpFoldResult> dst_offsets = op.getMixedDstOffsets();
  SmallVector<OpFoldResult> src_sizes = op.getMixedSrcSizes();
  SmallVector<OpFoldResult> dst_sizes = op.getMixedDstSizes();
  SmallVector<OpFoldResult> src_strides = op.getMixedSrcStrides();
  SmallVector<OpFoldResult> dst_strides = op.getMixedDstStrides();

  // The internal channel op shall inherit the dma op's dep list
  SmallVector<Value, 4> internalDeps = op.getAsyncDependencies();
  // The external channel op shall inherit the loop-carried token only
  SmallVector<Value, 4> externalDeps;
  for (auto token : internalDeps) {
    if (air::getForRegionIterArgsOwner(token)) {
      externalDeps.push_back(token);
    }
  }

  air::ChannelInterface externalGetPut = nullptr;
  air::ChannelInterface internalGetPut = nullptr;

  // Create channel symbol
  auto module = op->getParentOfType<ModuleOp>();
  std::string cname = air::createChannelName(module);

  // A broadcast has one source outside and many receivers inside. A copy out
  // of the tiles under a broadcast_set is not one: each tile in the set sends
  // its own transfer, as without the set.
  bool isBroadcast = op->hasAttr("broadcast_set") &&
                     air::getMemorySpace(dst_type) == innerMemorySpace;
  if (op->hasAttr("broadcast_set") && !isBroadcast)
    op->emitWarning("Attribute broadcast_set is set on a copy out of the "
                    "inner memory space, which is not a broadcast. Therefore, "
                    "the broadcast set is ignored.");
  // The broadcast set's lower bounds: a receiver's index is its tile's
  // position in the set.
  SmallVector<int, 2> bcastLbs;
  if (isBroadcast) {
    // If the data movement is subject to a broadcasting pattern, then
    // specialize each broadcast source in a bundle into a separate channel.
    // Infer broadcast shape from integer set, if broadcast_set attribute is
    // set.
    auto int_set =
        op->getAttrOfType<mlir::IntegerSetAttr>("broadcast_set").getValue();
    SmallVector<int, 2> lbs_int = {-1, -1};
    SmallVector<int, 2> ubs_int = {-1, -1};
    SmallVector<int64_t, 2> channel_sizes = {1, 1};
    air::getSizesFromIntegerSet(ctx, int_set, lbs_int, ubs_int);
    SmallVector<int64_t, 2> bcast_sizes = {ubs_int[0] - lbs_int[0] + 1,
                                           ubs_int[1] - lbs_int[1] + 1};
    bcastLbs = lbs_int;
    auto channel_op =
        createChannelOp(builder, module, cname, loc, channel_sizes);
    channel_op->setAttr("broadcast_shape",
                        builder.getI64ArrayAttr(bcast_sizes));
  } else {
    // Else, infer channel's input shape from parent spatial loop, i.e. herd if
    // within a herd, or scf.parallel if within an scf.parallel.
    SmallVector<int64_t, 2> channel_sizes;
    if (auto parent_herd_op = op->getParentOfType<air::HerdOp>()) {
      auto herd_size = parent_herd_op.getSizeOperands();
      for (unsigned i = 0; i < herd_size.size(); i++) {
        channel_sizes.push_back(
            herd_size[i].getDefiningOp<arith::ConstantIndexOp>().value());
      }
    } else if (auto parent_par_op = op->getParentOfType<scf::ParallelOp>()) {
      SmallVector<int, 2> lbs_spatial, ubs_spatial;
      air::getSizesFromSpatialLoop(parent_par_op, lbs_spatial, ubs_spatial);
      for (unsigned i = 0; i < ubs_spatial.size(); i++)
        channel_sizes.push_back(ubs_spatial[i] - lbs_spatial[i] + 1);
    }
    createChannelOp(builder, module, cname, loc, channel_sizes);

    // Issue warnings.
    if (op->hasAttr("broadcast_pattern"))
      op->emitWarning("Attribute broadcast_pattern is set, but data movement "
                      "isn't specialized via affine if guards. Therefore, the "
                      "broadcast pattern is ignored.");
  }

  SmallVector<Value, 1> channel_idx_internal{};
  SmallVector<Value, 1> channel_idx_external{};
  if (isBroadcast) {
    // If broadcasting, the internal channel is indexed by the affine.if's
    // operands, less the set's lower bounds: a position in the broadcast
    // shape.
    auto parent_affine_if_op = op->getParentOfType<affine::AffineIfOp>();
    for (auto [i, operand] :
         llvm::enumerate(parent_affine_if_op->getOperands())) {
      int lb = i < bcastLbs.size() ? bcastLbs[i] : 0;
      if (lb > 0)
        operand = arith::SubIOp::create(
            builder, loc, operand,
            arith::ConstantIndexOp::create(builder, loc, lb));
      channel_idx_internal.push_back(operand);
    }
  } else if (auto parent_herd_op = op->getParentOfType<air::HerdOp>()) {
    // Let both channel ops inherit herd's induction variables
    for (auto iv : parent_herd_op.getIds()) {
      channel_idx_internal.push_back(iv);
      channel_idx_external.push_back(iv);
    }
  } else if (auto parent_par_op = op->getParentOfType<scf::ParallelOp>()) {
    // Likewise, inherit scf.paralel op's induction variables
    for (auto iv : parent_par_op.getInductionVars()) {
      channel_idx_internal.push_back(iv);
      channel_idx_external.push_back(iv);
    }
  }

  // Extract padding attributes from the DMA op (applies to source/put side).
  DenseI32ArrayAttr padBefore = op.getPadBeforeAttr();
  DenseI32ArrayAttr padAfter = op.getPadAfterAttr();

  // Create channel put-get pair
  SmallVector<Type, 4> tys;
  if (auto op_token = op.getAsyncToken()) {
    tys.push_back(air::AsyncTokenType::get(ctx));
  }
  if (air::getMemorySpace(dst_type) == innerMemorySpace) {
    auto internal = air::ChannelGetOp::create(
        builder, loc, tys, internalDeps, FlatSymbolRefAttr::get(ctx, cname),
        channel_idx_internal, dst, dst_offsets, dst_sizes, dst_strides,
        /*pad_before=*/nullptr, /*pad_after=*/nullptr);
    internalGetPut =
        dyn_cast_if_present<air::ChannelInterface>(internal.getOperation());
  } else {
    auto external = air::ChannelGetOp::create(
        builder, loc, tys, externalDeps, FlatSymbolRefAttr::get(ctx, cname),
        channel_idx_external, dst, dst_offsets, dst_sizes, dst_strides,
        /*pad_before=*/nullptr, /*pad_after=*/nullptr);
    externalGetPut =
        dyn_cast_if_present<air::ChannelInterface>(external.getOperation());
  }

  if (air::getMemorySpace(src_type) == innerMemorySpace) {
    auto internal = air::ChannelPutOp::create(
        builder, loc, tys, internalDeps, FlatSymbolRefAttr::get(ctx, cname),
        channel_idx_internal, src, src_offsets, src_sizes, src_strides,
        padBefore, padAfter);
    if (internalGetPut) {
      // Both ends are this level's buffers (L2 to L2 in a segment): the put
      // and the get stay where the copy was, and its users wait for both.
      auto internalPut =
          dyn_cast<air::ChannelInterface>(internal.getOperation());
      if (auto op_token = op.getAsyncToken()) {
        auto both = air::WaitAllOp::create(
            builder, loc, air::AsyncTokenType::get(ctx),
            SmallVector<Value>{
                cast<air::AsyncOpInterface>(internalGetPut.getOperation())
                    .getAsyncToken(),
                internal.getAsyncToken()});
        op_token.replaceAllUsesWith(both.getAsyncToken());
      }
      for (air::ChannelInterface getput : {internalGetPut, internalPut}) {
        getput->setAttr("loop-carried-dep",
                        StringAttr::get(ctx, "internalGetPut"));
        internalGetPutVector.push_back(getput);
      }
      return;
    }
    internalGetPut =
        dyn_cast_if_present<air::ChannelInterface>(internal.getOperation());
  } else {
    auto external = air::ChannelPutOp::create(
        builder, loc, tys, externalDeps, FlatSymbolRefAttr::get(ctx, cname),
        channel_idx_external, src, src_offsets, src_sizes, src_strides,
        padBefore, padAfter);
    externalGetPut =
        dyn_cast_if_present<air::ChannelInterface>(external.getOperation());
  }

  if (!internalGetPut) {
    op->emitOpError("has unexpected memref memory space at internal-side");
    return;
  }
  if (!externalGetPut) {
    op->emitOpError("has unexpected memref memory space at external-side");
    return;
  }

  // Replace all uses to dma token with internal put/get token
  if (auto op_token = op.getAsyncToken()) {
    auto asyncInternalGetPut = dyn_cast_if_present<air::AsyncOpInterface>(
        internalGetPut.getOperation());
    op_token.replaceAllUsesWith(asyncInternalGetPut.getAsyncToken());
  }

  // Add attributes to label internal/external channel ops
  externalGetPut->setAttr("hoist", StringAttr::get(op->getContext(), "dep"));
  internalGetPut->setAttr("loop-carried-dep",
                          StringAttr::get(op->getContext(), "internalGetPut"));
  externalGetPut->setAttr("loop-carried-dep",
                          StringAttr::get(op->getContext(), "external"));
  if (isBroadcast)
    externalGetPut->setAttr("broadcast_set", op->getAttr("broadcast_set"));

  externalGetPutVector.push_back(externalGetPut);
  internalGetPutVector.push_back(internalGetPut);
}

// Check whether an channel op is within a matching air hierarchy (launch for
// any of [L1, L2, L3] memref, segment for [L1, L2] memref, and herd for L1
// memref).
bool isInMatchingHierarchy(air::ChannelInterface getput) {
  auto memref = getput.getMemref();
  auto memrefType = llvm::dyn_cast_if_present<BaseMemRefType>(memref.getType());
  if (!memrefType)
    return false;
  // Skip if channel op is already at its correct memory hierarchy.
  auto parentHier = getput->getParentOfType<air::HierarchyInterface>();
  if (!parentHier)
    return true;
  if (isa<air::HerdOp>(parentHier) && air::isL1(memrefType))
    return true;
  else if (isa<air::SegmentOp>(parentHier) &&
           (air::isL2(memrefType) || air::isL1(memrefType)))
    return true;
  else if (isa<air::LaunchOp>(parentHier)) {
    // Already at the launch level. Nowhere to hoist.
    return true;
  } else if (isa<air::RankOp>(parentHier)) {
    // RankOp is outermost only if it has no parent hierarchy op.
    if (!parentHier->getParentOfType<air::HierarchyInterface>())
      return true;
  }
  return false;
}

// Check whether a channel op is an "external" side channel op.
bool isValidExternalChannelOp(air::ChannelInterface getput) {
  // It must be the "external" half of the data movement.
  StringAttr dmaToChanAttr =
      getput->getAttrOfType<StringAttr>("loop-carried-dep");
  if (!dmaToChanAttr)
    return false;
  if (dmaToChanAttr.str() != "external")
    return false;

  // It must operate on a memref with static shape.
  auto memref = getput.getMemref();
  auto memrefType = llvm::dyn_cast_if_present<BaseMemRefType>(memref.getType());
  if (!memrefType)
    return false;

  // Skip if channel op is already at its correct memory hierarchy.
  if (isInMatchingHierarchy(getput))
    return false;
  return true;
}

} // namespace xilinx

namespace xilinx {
namespace air {

class AIRDmaToAIRChannelConversion
    : public OpRewritePattern<air::DmaMemcpyNdOp> {
  using OpRewritePattern<air::DmaMemcpyNdOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(air::DmaMemcpyNdOp op,
                                PatternRewriter &rewriter) const override {

    auto src = op.getSrcMemref();
    auto dst = op.getDstMemref();

    // It must already be a memref
    auto src_type = llvm::dyn_cast_if_present<BaseMemRefType>(src.getType());
    auto dst_type = llvm::dyn_cast_if_present<BaseMemRefType>(dst.getType());
    if (!src_type)
      return failure();

    if (air::isL3(src_type) && air::isL3(dst_type))
      return failure();

    if (!(src_type.hasStaticShape() || dst_type.hasStaticShape()))
      return failure();

    air::HierarchyInterface hier_op = nullptr;
    air::MemorySpace innerMemorySpace = air::MemorySpace::L3;
    auto herd = op->getParentOfType<air::HerdOp>();
    auto segment = op->getParentOfType<air::SegmentOp>();
    if (herd) {
      hier_op =
          dyn_cast_if_present<air::HierarchyInterface>(herd.getOperation());
      innerMemorySpace = air::MemorySpace::L1;
    } else if (segment) {
      hier_op =
          dyn_cast_if_present<air::HierarchyInterface>(segment.getOperation());
      innerMemorySpace = air::MemorySpace::L2;
    } else
      return failure();

    SmallVector<air::ChannelInterface, 1> externalGetPut;
    SmallVector<air::ChannelInterface, 1> internalGetPut;

    replaceAIRDmaWithAIRChannelPairs(rewriter, innerMemorySpace, op,
                                     internalGetPut, externalGetPut);

    rewriter.eraseOp(op);

    return success();
  }
};

// Hoist the "external" half of the data movement out by one level of air
// hierarchy, based on the memory space that it is operating on.
template <typename AIRHierOpTy>
class AIRHoistExternalAIRChannelPattern : public OpRewritePattern<AIRHierOpTy> {
  using OpRewritePattern<AIRHierOpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(AIRHierOpTy hier_op,
                                PatternRewriter &rewriter) const override {

    auto loc = hier_op->getLoc();
    auto ctx = hier_op->getContext();

    // Collect the "external" side channel operations, as targets for hoisting.
    // Do not dive into any child air hierarchy ops.
    SmallVector<air::ChannelInterface> externalGetPuts;
    hier_op.template walk<WalkOrder::PreOrder, ForwardDominanceIterator<>>(
        [&externalGetPuts, hier_op](Operation *o) {
          if (isa<air::HierarchyInterface>(o) && o != hier_op)
            return WalkResult::skip();
          auto getput = dyn_cast_if_present<air::ChannelInterface>(o);
          if (!getput)
            return WalkResult::advance();
          // It must be the "external" half of the data movement.
          if (!isValidExternalChannelOp(getput))
            return WalkResult::advance();
          externalGetPuts.push_back(getput);
          return WalkResult::advance();
        });
    if (externalGetPuts.empty())
      return failure();
    // Ops hoisted together, some of them under an affine.if guard, are hoisted
    // over the hierarchy's whole domain, each keeping its guard.
    std::optional<KeepGuardsScope> keepGuards;
    if (externalGetPuts.size() > 1 &&
        llvm::any_of(externalGetPuts, [&](air::ChannelInterface getput) {
          for (Operation *p = getput->getParentOp();
               p && p != hier_op.getOperation(); p = p->getParentOp())
            if (isa<affine::AffineIfOp>(p))
              return true;
          return false;
        }))
      keepGuards.emplace();

    // Get backward slices to the target "external" side channel ops, to be
    // hoisted together.
    SetVector<Operation *> backwardSlice;
    BackwardSliceOptions bsOptions{[&](Operation *o) { return o != hier_op; }};
    for (auto op : externalGetPuts) {
      (void)getBackwardSlice(op.getOperation(), &backwardSlice, bsOptions);

      for (auto parent = op->getParentOp();
           !isa<air::HierarchyInterface>(parent);
           parent = parent->getParentOp()) {
        (void)getBackwardSlice(parent, &backwardSlice, bsOptions);
        backwardSlice.insert(parent);
      }
    }
    // Get constant values used by backward slices, and add to backward
    // slices. Collect into a temporary first: inserting into backwardSlice
    // from within this loop can reallocate the SetVector's backing storage and
    // invalidate the range-for iterator (a SIGSEGV reproducible when the
    // hoisted op nests under enough affine.if/scf.if regions, e.g. a cascade
    // GEMV). Newly added ops are always constants (no regions), so deferring
    // their insertion does not change the result.
    SmallVector<Operation *> constantsToAdd;
    for (auto o : backwardSlice) {
      for (auto &region : o->getRegions()) {
        visitUsedValuesDefinedAbove(region, [&constantsToAdd](OpOperand *use) {
          if (getConstantIntValue(use->get())) {
            constantsToAdd.push_back(use->get().getDefiningOp());
          }
        });
      }
    }
    backwardSlice.insert(constantsToAdd.begin(), constantsToAdd.end());

    // Don't miss out the backward slices of air.execute op's child ops.
    auto backwardSliceCopy = backwardSlice;
    for (auto b : backwardSliceCopy) {
      if (auto execOp = dyn_cast_if_present<air::ExecuteOp>(b)) {
        for (auto &exec_child_op : execOp.getChildOps()) {
          (void)getBackwardSlice(&exec_child_op, &backwardSlice, bsOptions);
          backwardSlice.insert(&exec_child_op);
        }
      }
    }

    // Label backward slices with attribute; ops not labelled with "hoist" flag
    // shall either not get hoisted, if IR is not async, or become air.wait_all
    // (null op) after being hoisted.
    //
    // Note: user-written channel ops may end up in backwardSlice as transitive
    // dependencies (e.g., a broadcast ChannelGet whose token feeds a wait_all
    // gating the DMA's loop). These ops receive "hoist" here but intentionally
    // do NOT receive "loop-carried-dep" — cloneOpsInBlock uses the absence of
    // "loop-carried-dep" to distinguish them from DMA-derived channel ops and
    // replaces them with wait_all instead of cloning to segment level.
    backwardSlice.insert(externalGetPuts.begin(), externalGetPuts.end());
    keepUsedOpsAndCarriedValues(backwardSlice, bsOptions);
    for (auto b : backwardSlice) {
      b->setAttr("hoist", StringAttr::get(ctx, "dep"));
    }

    // Hoist hierarchy op into scf op
    Operation *scf_loop = nullptr;
    mlir::OpBuilder::InsertPoint
        insertionPointAtHierOp; // To keep a record of the insertion point as
                                // destination for hoisting

    rewriter.setInsertionPoint(hier_op);
    insertionPointAtHierOp = rewriter.saveInsertionPoint();

    // Check if broadcasting happens for any "external" side channel ops. If so,
    // the hoisted scf parallel should respect the broadcast shape instead. If
    // broadcasting is detected, then hoist and specialize each data movement
    // (i.e. do not hoist the air.hierarchy iteration space.)
    if (llvm::any_of(externalGetPuts, [](air::ChannelInterface getput) {
          return air::getChannelDeclarationThroughSymbol(getput)->hasAttr(
              "broadcast_shape");
        }))
      insertionPointAtHierOp = rewriter.saveInsertionPoint();
    else {
      if (hier_op.getNumDims()) {
        // Hoist air.hierarchy as scf.parallel; scf.parallel shape is equal to
        // air.hierarchy shape.
        SmallVector<Operation *> targetOpsToHoist(externalGetPuts.begin(),
                                                  externalGetPuts.end());
        scf::ParallelOp scf_par = hoistAIRHierToScfParallel(
            rewriter, loc, ctx, hier_op, targetOpsToHoist);
        scf_loop = scf_par.getOperation();
      } else {
        // Air.hierarchy op has no dimensions. No need to hoist into any
        // scf.parallel loop.
        insertionPointAtHierOp = rewriter.saveInsertionPoint();
      }
    }

    // Hoist ops to "external" side code region, by cloning with remap.
    SmallVector<Operation *> clonedOps;
    IRMapping remap;
    if (auto scf_par = dyn_cast_or_null<scf::ParallelOp>(scf_loop)) {
      // If air.hierarchy is hoisted into an scf.parallel loop.

      // Remap the air.hierarchy to the hoisted scf.parallel.
      auto hier_size = hier_op.getSizeOperands();
      for (unsigned i = 0; i < hier_op.getNumDims(); i++) {
        remap.map(hier_op.getSize()[i], hier_size[i]);
        remap.map(hier_op.getIds()[i], scf_par.getInductionVars()[i]);
      }
      int arg_idx = 0;
      for (auto arg : hier_op.getKernelArguments())
        remap.map(arg, hier_op.getKernelOperand(arg_idx++));
      // Clone ops into hoisted scf.parallel
      rewriter.setInsertionPointToStart(scf_par.getBody());
      clonedOps =
          air::cloneOpsInBlock(&hier_op.getBody().front(), rewriter, remap);
      if (clonedOps.empty())
        return failure();
    } else {
      rewriter.restoreInsertionPoint(insertionPointAtHierOp);
      // Remap isolated-from-above air hierarchy op arguments.
      int arg_idx = 0;
      for (auto arg : hier_op.getKernelArguments())
        remap.map(arg, hier_op.getKernelOperand(arg_idx++));

      // Remap ssa values used by the hoisted ops
      for (auto externalGetPut : externalGetPuts) {
        if (!externalGetPut->hasAttr("broadcast_set"))
          continue;
        // If the "external" side channel op is subject to a broadcasting
        // pattern, then specailze the original induction variables by applying
        // the affine.if's integer set.
        auto is = externalGetPut->getAttrOfType<IntegerSetAttr>("broadcast_set")
                      .getValue();
        for (size_t hierDim = 0; hierDim < hier_op.getNumDims(); hierDim++) {
          remap.map(hier_op.getIds()[hierDim],
                    arith::ConstantIndexOp::create(
                        rewriter, rewriter.getUnknownLoc(), 0));
          for (unsigned i = 0; i < is.getNumConstraints(); i++) {
            if (!is.isEq(i))
              continue;
            auto c = is.getConstraint(i);
            if (!c.isFunctionOfSymbol(hierDim))
              continue;
            auto constIV = arith::ConstantIndexOp::create(
                rewriter, rewriter.getUnknownLoc(),
                air::evaluateSymbolEqualityInSet(c, ctx));
            remap.map(hier_op.getIds()[hierDim], constIV);
          }
        }
      }

      // Hoist ops
      clonedOps =
          air::cloneOpsInBlock(&hier_op.getBody().front(), rewriter, remap);
      if (clonedOps.empty())
        return failure();
    }

    // Check if hoisted channel ops are now under a matching air.hierarchy.
    // Update compiler flags accordingly.
    for (auto cloned : clonedOps) {
      auto clonedExternalGetPut =
          dyn_cast_if_present<air::ChannelInterface>(cloned);
      if (!clonedExternalGetPut)
        continue;
      if (!clonedExternalGetPut->hasAttr("loop-carried-dep"))
        continue;
      auto compilerFlagAttr =
          clonedExternalGetPut->getAttrOfType<StringAttr>("loop-carried-dep");
      if (compilerFlagAttr.str() == "external" &&
          isInMatchingHierarchy(clonedExternalGetPut)) {
        clonedExternalGetPut->setAttr("loop-carried-dep",
                                      rewriter.getStringAttr("internalGetPut"));
      }
    }

    std::set<Operation *> erased;
    // Remove "hoist" flags to avoid conflict with the next greedily applied
    // pattern rewrite.
    if (scf_loop) {
      scf_loop->walk([&](mlir::Operation *o) {
        if (o == o->getBlock()->getTerminator())
          return;
        if (!o->hasAttr("hoist"))
          erased.insert(o);
        else
          o->removeAttr("hoist");
      });
    }
    hier_op.walk([&](mlir::Operation *o) {
      if (o->hasAttr("hoist"))
        o->removeAttr("hoist");
    });
    for (auto cloned : clonedOps) {
      if (cloned->hasAttr("hoist"))
        cloned->removeAttr("hoist");
    }

    // Remove the original "external" side puts and gets.
    for (auto getput : externalGetPuts) {
      if (air::isAsyncOp(getput)) {
        IRMapping remap;
        rewriter.setInsertionPoint(getput);
        auto waOp =
            air::replaceAsyncOpWithWaitAll(rewriter, remap, getput, false);
        rewriter.replaceOp(getput, waOp);
      } else
        rewriter.eraseOp(getput);
    }
    // A wait_all standing in for an op that stayed (see cloneOpsInBlock) is
    // there for the clones that wait for that op; one no clone uses waits for
    // nothing. Hoisting a group at a time, these would pile up by the
    // hierarchy's size per group, millions for a large unrolled segment.
    // (Before the erasures below, which may take ops nested in clones.)
    for (Operation *o : llvm::reverse(clonedOps))
      if (isa<air::WaitAllOp>(o) && !erased.count(o) && o->use_empty())
        rewriter.eraseOp(o);
    for (auto e : erased) {
      rewriter.eraseOp(e);
    }

    return success();
  }
};

template <class T>
static Value insertArgToHierOpImpl(OpBuilder &builder, T op,
                                   SmallVector<Value> vec) {
  // make a list of new hierarchy operands
  SmallVector<Value> newOperands;
  SmallVector<int> newOperandsIdx;
  for (int i = 0, e = op.getNumKernelOperands(); i < e; i++) {
    newOperands.push_back(op.getKernelOperand(i));
    newOperandsIdx.push_back(i);
  }
  newOperands.insert(newOperands.end(), vec.begin(), vec.end());

  // make a list of new async token operands
  SmallVector<Value> newAsyncDeps = op.getAsyncDependencies();

  // replace hier op
  builder.setInsertionPoint(op);
  IRMapping remap;
  auto newOp =
      T::create(builder, op.getLoc(), newAsyncDeps, op.getSizeOperands(),
                newOperands, op->getNumResults() > 0, op->getAttrs());

  builder.setInsertionPointToStart(&newOp.getBody().front());
  for (auto p : llvm::zip(op.getSize(), newOp.getSize()))
    remap.map(std::get<0>(p), std::get<1>(p));
  for (auto p : llvm::zip(op.getIds(), newOp.getIds()))
    remap.map(std::get<0>(p), std::get<1>(p));

  int newIdx = 0;
  for (int i : newOperandsIdx)
    remap.map(op.getKernelArgument(i), newOp.getKernelArgument(newIdx++));
  for (uint64_t i = 0; i < vec.size(); i++)
    remap.map(vec[i], newOp.getKernelArgument(op.getNumKernelOperands() + i));

  for (Operation &o : op.getRegion().front().getOperations())
    if (!isa<air::HerdTerminatorOp>(o))
      builder.clone(o, remap);

  int res_idx = 0;
  for (auto r : op.getResults())
    r.replaceAllUsesWith(newOp->getResult(res_idx++));
  op->erase();

  return newOp.getKernelOperand(newOp.getNumKernelOperands() - 1);
}

// Specialized version for RankOp that threads the optional universe operand.
static Value insertArgToRankOp(OpBuilder &builder, air::RankOp op,
                               SmallVector<Value> vec) {
  SmallVector<Value> newOperands;
  SmallVector<int> newOperandsIdx;
  for (int i = 0, e = op.getNumKernelOperands(); i < e; i++) {
    newOperands.push_back(op.getKernelOperand(i));
    newOperandsIdx.push_back(i);
  }
  newOperands.insert(newOperands.end(), vec.begin(), vec.end());

  SmallVector<Value> newAsyncDeps = op.getAsyncDependencies();

  builder.setInsertionPoint(op);
  IRMapping remap;
  auto newOp =
      air::RankOp::create(builder, op.getLoc(), newAsyncDeps, op.getUniverse(),
                          op.getSizeOperands(), newOperands,
                          op->getNumResults() > 0, op->getAttrs());

  builder.setInsertionPointToStart(&newOp.getBody().front());
  for (auto p : llvm::zip(op.getSize(), newOp.getSize()))
    remap.map(std::get<0>(p), std::get<1>(p));
  for (auto p : llvm::zip(op.getIds(), newOp.getIds()))
    remap.map(std::get<0>(p), std::get<1>(p));

  int newIdx = 0;
  for (int i : newOperandsIdx)
    remap.map(op.getKernelArgument(i), newOp.getKernelArgument(newIdx++));
  for (uint64_t i = 0; i < vec.size(); i++)
    remap.map(vec[i], newOp.getKernelArgument(op.getNumKernelOperands() + i));

  for (Operation &o : op.getRegion().front().getOperations())
    if (!isa<air::RankTerminatorOp>(o))
      builder.clone(o, remap);

  int res_idx = 0;
  for (auto r : op.getResults())
    r.replaceAllUsesWith(newOp->getResult(res_idx++));
  op->erase();

  return newOp.getKernelOperand(newOp.getNumKernelOperands() - 1);
}

static Value insertArgToHierOp(OpBuilder &builder, Operation *op,
                               SmallVector<Value> vec) {
  if (!isa<air::HierarchyInterface>(op))
    return nullptr;
  else if (auto herd = dyn_cast_if_present<air::HerdOp>(op))
    return insertArgToHierOpImpl<air::HerdOp>(builder, herd, vec);
  else if (auto segment = dyn_cast_if_present<air::SegmentOp>(op))
    return insertArgToHierOpImpl<air::SegmentOp>(builder, segment, vec);
  else if (auto launch = dyn_cast_if_present<air::LaunchOp>(op))
    return insertArgToHierOpImpl<air::LaunchOp>(builder, launch, vec);
  else if (auto rank = dyn_cast_if_present<air::RankOp>(op))
    return insertArgToRankOp(builder, rank, vec);
  else
    return nullptr;
}

static LogicalResult AIRDemoteMemrefToAIRHierarchy(
    std::pair<air::HierarchyInterface, std::vector<Operation *>> pair,
    OpBuilder &builder) {

  air::HierarchyInterface hier_op = pair.first;
  air::MemorySpace hierMemorySpace = air::MemorySpace::L3;
  if (isa<air::HerdOp>(hier_op.getOperation())) {
    hierMemorySpace = air::MemorySpace::L1;
  } else if (isa<air::SegmentOp>(hier_op.getOperation())) {
    hierMemorySpace = air::MemorySpace::L2;
  } else
    return failure();

  {
    OpBuilder::InsertionGuard guard(builder);

    SmallVector<Value> new_memrefs;
    for (auto op : pair.second) {
      auto loc = op->getLoc();
      auto memref =
          isa<air::ExecuteOp>(op) ? op->getResult(1) : op->getResult(0);
      auto token = isa<air::ExecuteOp>(op) ? op->getResult(0) : nullptr;
      auto memref_type =
          llvm::dyn_cast_if_present<BaseMemRefType>(memref.getType());

      auto allocMemSpace = air::getMemorySpace(memref_type);
      if (!allocMemSpace)
        continue; // Unrecognized memory space, skip
      if (*allocMemSpace == hierMemorySpace)
        continue; // Alloc op is already under correct hierarchy
      else if (air::isMoreLocal(*allocMemSpace, hierMemorySpace))
        continue; // This pass is currently not able to promote in memory tier

      // Get dealloc
      Operation *dealloc = nullptr;
      for (auto u : memref.getUsers()) {
        if (isa<memref::DeallocOp>(u)) {
          // If async
          if (auto exec = u->getParentOfType<air::ExecuteOp>()) {
            dealloc = exec.getOperation();
          } else
            dealloc = u;
        }
      }

      // Hierarchy ops are isolated from above. Inserting arguments.
      builder.setInsertionPoint(hier_op);
      auto new_op = builder.clone(*op);
      if (auto new_alloc = dyn_cast_if_present<memref::AllocOp>(new_op)) {
        memref.replaceAllUsesWith(new_alloc.getMemref());
        new_memrefs.push_back(new_alloc.getMemref());
      } else if (auto new_exec = dyn_cast_if_present<air::ExecuteOp>(new_op)) {
        memref.replaceAllUsesWith(new_exec->getResult(1));
        new_memrefs.push_back(new_exec->getResult(1));
        // token.replaceAllUsesWith(new_exec->getResult(0));
        builder.setInsertionPoint(op);
        token.replaceAllUsesWith(
            air::WaitAllOp::create(builder, loc,
                                   air::AsyncTokenType::get(op->getContext()),
                                   new_exec.getAsyncDependencies())
                .getAsyncToken());
        // Update async deps
        clearAsyncDependenciesOfAsyncOp(new_exec);
        auto async_hier_op =
            dyn_cast_if_present<air::AsyncOpInterface>(hier_op.getOperation());
        for (auto dep : async_hier_op.getAsyncDependencies()) {
          new_exec.addAsyncDependency(dep);
        }
        async_hier_op.addAsyncDependency(new_exec.getAsyncToken());
      } else
        return failure();
      op->erase();

      if (dealloc) {
        builder.setInsertionPointAfter(hier_op);
        auto new_dealloc = builder.clone(*dealloc);
        if (auto new_exec = dyn_cast_if_present<air::ExecuteOp>(new_dealloc)) {
          builder.setInsertionPoint(dealloc);
          dealloc->getResult(0).replaceAllUsesWith(
              air::WaitAllOp::create(builder, loc,
                                     air::AsyncTokenType::get(op->getContext()),
                                     new_exec.getAsyncDependencies())
                  .getAsyncToken());
          clearAsyncDependenciesOfAsyncOp(new_exec);
          new_exec.addAsyncDependency(hier_op->getResult(0));
        }
        dealloc->erase();
      }
    }

    insertArgToHierOp(builder, hier_op.getOperation(), new_memrefs);
  }

  return success();
}

class AIRDemoteDmaToAIRHierarchyConversion
    : public OpRewritePattern<air::DmaMemcpyNdOp> {
  using OpRewritePattern<air::DmaMemcpyNdOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(air::DmaMemcpyNdOp op,
                                PatternRewriter &rewriter) const override {

    auto loc = op->getLoc();
    auto src = op.getSrcMemref();
    auto dst = op.getDstMemref();
    auto ctx = op->getContext();

    // It must already be a memref
    auto src_type = llvm::dyn_cast_if_present<BaseMemRefType>(src.getType());
    auto dst_type = llvm::dyn_cast_if_present<BaseMemRefType>(dst.getType());
    if (!src_type)
      return failure();

    if (!(src_type.hasStaticShape() || dst_type.hasStaticShape()))
      return failure();

    auto herd = op->getParentOfType<air::HerdOp>();
    auto segment = op->getParentOfType<air::SegmentOp>();

    if (air::getMemorySpace(src_type) == air::getMemorySpace(dst_type))
      return failure(); // Src and dst under same memory space

    air::HierarchyInterface hier_op = nullptr;
    air::MemorySpace innerMemorySpace = air::MemorySpace::L3;
    if (herd) {
      hier_op =
          dyn_cast_if_present<air::HierarchyInterface>(herd.getOperation());
      innerMemorySpace = air::MemorySpace::L1;
    } else if (segment) {
      hier_op =
          dyn_cast_if_present<air::HierarchyInterface>(segment.getOperation());
      innerMemorySpace = air::MemorySpace::L2;
    } else
      return failure();

    auto srcMS = air::getMemorySpace(src_type);
    auto dstMS = air::getMemorySpace(dst_type);
    if (!srcMS || !dstMS)
      return failure();
    auto memcpyInnerMemorySpace = air::moreLocal(*srcMS, *dstMS);
    if (memcpyInnerMemorySpace == innerMemorySpace)
      return failure(); // Dma op is already under correct hierarchy
    else if (air::isMoreLocal(memcpyInnerMemorySpace, innerMemorySpace))
      return failure(); // This pass is currently not able to promote in memory
                        // tier

    std::set<Operation *> erased;

    {
      OpBuilder::InsertionGuard guard(rewriter);

      bool hoist_herd = false;
      for (auto &elem : traceDependentHerdId(op)) {
        for (auto v : std::get<1>(elem)) {
          if (air::getHerdArgOwner(v)) {
            hoist_herd = true;
          }
        }
      }

      SetVector<Operation *> backwardSlice;
      // Transitive defs up to scf.for.
      BackwardSliceOptions bsOptions{
          [&](Operation *o) { return o != hier_op && !isa<scf::ForOp>(o); }};
      (void)getBackwardSlice(op.getOperation(), &backwardSlice, bsOptions);

      if (hoist_herd) {
        // Transitive defs up to air.herd.
        BackwardSliceOptions bsOptionsHoistHerd{
            [&](Operation *o) { return o != hier_op; }};
        for (auto parent = op->getParentOp();
             !isa<air::HierarchyInterface>(parent);
             parent = parent->getParentOp()) {
          (void)getBackwardSlice(parent, &backwardSlice, bsOptionsHoistHerd);
          backwardSlice.insert(parent);
        }
      } else {
        // Add scf.for op, and any associate constant operands, to transitive
        // defs.
        if (auto parent_for =
                dyn_cast_if_present<scf::ForOp>(op->getParentOp())) {
          backwardSlice.insert(parent_for);
          for (auto oper : parent_for->getOperands())
            if (getConstantIntValue(oper))
              backwardSlice.insert(oper.getDefiningOp());
        }
      }

      for (auto b : backwardSlice) {
        auto execOp = dyn_cast_if_present<air::ExecuteOp>(b);
        if (!execOp)
          continue;
        for (auto &childOp : execOp.getChildOps()) {
          (void)getBackwardSlice(&childOp, &backwardSlice, bsOptions);
          backwardSlice.insert(&childOp);
        }
      }
      backwardSlice.insert(op.getOperation());
      keepUsedOpsAndCarriedValues(backwardSlice, bsOptions);
      // Get constant values used by backward slices, and add to backward
      // slices.
      for (auto o : backwardSlice) {
        for (auto &region : o->getRegions()) {
          visitUsedValuesDefinedAbove(region, [&backwardSlice](OpOperand *use) {
            if (getConstantIntValue(use->get())) {
              backwardSlice.insert(use->get().getDefiningOp());
            }
          });
        }
      }

      for (auto b : backwardSlice) {
        b->setAttr("hoist", StringAttr::get(ctx, "dep"));
      }
      op->setAttr("hoist", StringAttr::get(op->getContext(), "dep"));
      op->setAttr("loop-carried-dep",
                  StringAttr::get(op->getContext(), "external"));

      // Hoist hierarchy op into scf op
      scf::ParallelOp scf_par = nullptr;
      rewriter.setInsertionPoint(hier_op);
      if (herd && hoist_herd) {
        scf_par = hoistAIRHierToScfParallel(
            rewriter, loc, ctx, herd,
            SmallVector<Operation *>{op.getOperation()});
      } else if (segment) {
        // Since segment doesn't have iteration space, it doesn't hoist a loop
      }

      if (herd) {
        // Get mapping for remapped ssa values entering the hoisted scf.parallel
        IRMapping remap;
        auto herd_size = herd.getSizeOperands();
        remap.map(herd.getSize()[0], herd_size[0]);
        remap.map(herd.getSize()[1], herd_size[1]);
        if (scf_par) {
          remap.map(herd.getIds()[0], scf_par.getInductionVars()[0]);
          remap.map(herd.getIds()[1], scf_par.getInductionVars()[1]);
        }
        if (isa<scf::ForOp>(op->getParentOp()) && !hoist_herd) {
          // Dangling incoming dependency edge to hoisted scf.for.
          auto for_op = dyn_cast_if_present<scf::ForOp>(op->getParentOp());
          for (auto init_arg : for_op.getInitArgs())
            remap.map(init_arg, air::WaitAllOp::create(
                                    rewriter, loc,
                                    air::AsyncTokenType::get(op->getContext()),
                                    SmallVector<Value>{})
                                    .getAsyncToken());
        }
        int arg_idx = 0;
        for (auto arg : herd.getKernelArguments())
          remap.map(arg, herd.getKernelOperand(arg_idx++));

        // Clone ops into hoisted scf.parallel
        if (scf_par)
          rewriter.setInsertionPointToStart(scf_par.getBody());
        (void)air::cloneOpsInBlock(&herd.getBody().front(), rewriter, remap);
      } else if (segment) {
        // This shouldn't ever need to happen, because there's no where to
        // demote dma to
      } else
        return failure();

      if (scf_par) {
        scf_par->walk([&](mlir::Operation *o) {
          if (o == o->getBlock()->getTerminator()) {
            return;
          }
          if (!o->hasAttr("hoist"))
            erased.insert(o);
          else
            o->removeAttr("hoist");
        });
      }
      hier_op.walk([&](mlir::Operation *o) {
        if (o->hasAttr("hoist"))
          o->removeAttr("hoist");
      });
    }
    erased.insert(op);
    if (isAsyncOp(op)) {
      rewriter.setInsertionPoint(op);
      op.getAsyncToken().replaceAllUsesWith(
          air::WaitAllOp::create(rewriter, loc,
                                 air::AsyncTokenType::get(op->getContext()),
                                 op.getAsyncDependencies())
              .getAsyncToken());
    }

    for (auto e : erased) {
      rewriter.eraseOp(e);
    }

    return success();
  }
};
// Reorders the dims of a copy between L3 and L2 so that the L3 side walks
// memory in order, if that makes it one contiguous run, so a shim descriptor
// can move it as one linear run. The reordering goes to the L2 side, whose
// descriptors take several dims. Copying the elements in another order puts
// each in the same place.
// Whether the host can evaluate `v` when it arms a hoisted L3 transfer: `v`
// is built only from hierarchy arguments, loop ivs and iter_args over such
// values, and pure index arithmetic. `seen` breaks the cycle an iter_arg
// closes through its loop's yield.
static bool isHostComputable(Value v, Operation *herd,
                             llvm::SmallPtrSetImpl<Value> &seen) {
  if (!seen.insert(v).second)
    return true;
  auto all = [&](auto values) {
    return llvm::all_of(
        values, [&](Value x) { return isHostComputable(x, herd, seen); });
  };
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    Operation *owner = arg.getOwner()->getParentOp();
    if (isa<air::HierarchyInterface>(owner))
      return true;
    auto loop = dyn_cast<LoopLikeOpInterface>(owner);
    if (!loop)
      return false;
    // An iv: its bounds and step have to be computable too.
    if (llvm::is_contained(
            loop.getLoopInductionVars().value_or(SmallVector<Value>{}), v)) {
      SmallVector<Value> control;
      for (auto range : {loop.getLoopLowerBounds(), loop.getLoopUpperBounds(),
                         loop.getLoopSteps()})
        for (OpFoldResult r : range.value_or(SmallVector<OpFoldResult>{}))
          if (auto x = dyn_cast<Value>(r))
            control.push_back(x);
      return all(control);
    }
    // An iter_arg: its initial value and what the body yields for it.
    auto forOp = dyn_cast<scf::ForOp>(owner);
    if (!forOp)
      return false;
    unsigned i = arg.getArgNumber() - forOp.getNumInductionVars();
    return isHostComputable(forOp.getInitArgs()[i], herd, seen) &&
           isHostComputable(forOp.getBody()->getTerminator()->getOperand(i),
                            herd, seen);
  }
  Operation *def = v.getDefiningOp();
  if (!herd->isProperAncestor(def))
    return true;
  // Async IR wraps index arithmetic in air.execute: judge what it yields.
  if (auto exec = dyn_cast<air::ExecuteOp>(def)) {
    auto result = cast<OpResult>(v);
    if (result.getResultNumber() == 0)
      return false;
    Value yielded = exec.getRegion().front().getTerminator()->getOperand(
        result.getResultNumber() - 1);
    return isHostComputable(yielded, herd, seen);
  }
  // A region op without effects (a switch picking an index): what it reads
  // from above, and its operands.
  if (def->getNumRegions()) {
    if (!air::isEffectFree(def))
      return false;
    SmallVector<Value> above;
    visitUsedValuesDefinedAbove(def->getRegions(), [&](OpOperand *use) {
      above.push_back(use->get());
    });
    return all(def->getOperands()) && all(above);
  }
  if (!mlir::isPure(def))
    return false;
  return all(def->getOperands());
}

static bool isHostComputable(Value v, Operation *herd) {
  llvm::SmallPtrSet<Value, 16> seen;
  return isHostComputable(v, herd, seen);
}

// Whether `v` depends on data the core reads from memory, which the host
// cannot know. Index arithmetic the host can replay, loop-carried or wrapped
// in air.execute, does not count. Any other op that is not pure counts too,
// unless `onlyLoads`: then only loads, and ops with memory effects, do.
static bool readsCoreData(Value v, Operation *herd,
                          llvm::SmallPtrSetImpl<Value> &seen,
                          bool onlyLoads = false) {
  if (!seen.insert(v).second)
    return false;
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || arg.getArgNumber() == 0)
      return false;
    unsigned i = arg.getArgNumber() - 1;
    return readsCoreData(loop.getInitArgs()[i], herd, seen, onlyLoads) ||
           readsCoreData(loop.getYieldedValues()[i], herd, seen, onlyLoads);
  }
  Operation *def = v.getDefiningOp();
  if (!herd->isProperAncestor(def))
    return false;
  if (auto exec = dyn_cast<air::ExecuteOp>(def)) {
    auto result = cast<OpResult>(v);
    if (result.getResultNumber() == 0)
      return false;
    return readsCoreData(exec.getRegion().front().getTerminator()->getOperand(
                             result.getResultNumber() - 1),
                         herd, seen, onlyLoads);
  }
  unsigned n = isa<OpResult>(v) ? cast<OpResult>(v).getResultNumber() : 0;
  if (auto loop = dyn_cast<scf::ForOp>(def))
    return readsCoreData(loop.getInitArgs()[n], herd, seen, onlyLoads) ||
           readsCoreData(loop.getYieldedValues()[n], herd, seen, onlyLoads);
  if (auto ifOp = dyn_cast<scf::IfOp>(def))
    return readsCoreData(ifOp.getCondition(), herd, seen, onlyLoads) ||
           readsCoreData(ifOp.thenYield().getOperand(n), herd, seen,
                         onlyLoads) ||
           readsCoreData(ifOp.elseYield().getOperand(n), herd, seen, onlyLoads);
  if (auto aif = dyn_cast<affine::AffineIfOp>(def))
    return llvm::any_of(aif.getOperands(),
                        [&](Value o) {
                          return readsCoreData(o, herd, seen, onlyLoads);
                        }) ||
           llvm::any_of(getYieldedValues(cast<OpResult>(v)), [&](Value y) {
             return readsCoreData(y, herd, seen, onlyLoads);
           });
  if (isa<memref::LoadOp, affine::AffineLoadOp>(def) ||
      (onlyLoads ? !air::isEffectFree(def) : !mlir::isPure(def)))
    return true;
  // An effect-free region op (a switch choosing a value): what it yields too.
  if (onlyLoads && isa<OpResult>(v))
    for (Region &r : def->getRegions())
      if (!r.empty() && r.front().mightHaveTerminator() &&
          n < r.front().getTerminator()->getNumOperands() &&
          readsCoreData(r.front().getTerminator()->getOperand(n), herd, seen,
                        onlyLoads))
        return true;
  return llvm::any_of(def->getOperands(), [&](Value operand) {
    return readsCoreData(operand, herd, seen, onlyLoads);
  });
}

// Split offset `v` as host + device, where device is linear in the values
// only the core can compute. `device` is null when `v` is host-computable.
// The device part is i64: a core's index is 32 bits, an offset into a large
// L3 tensor may not be.
static LogicalResult splitOffset(OpBuilder &b, Location loc, Value v,
                                 Operation *herd, Value &host, Value &device) {
  device = nullptr;
  if (isHostComputable(v, herd)) {
    host = v;
    return success();
  }
  Type i64 = b.getI64Type();
  auto apply = v.getDefiningOp<affine::AffineApplyOp>();
  if (!apply) {
    host = arith::ConstantIndexOp::create(b, loc, 0);
    device = arith::IndexCastOp::create(b, loc, i64, v);
    return success();
  }
  AffineMap map = apply.getAffineMap();
  bool linear = true;
  map.getResult(0).walk([&](AffineExpr e) {
    if (e.getKind() == AffineExprKind::Mod ||
        e.getKind() == AffineExprKind::FloorDiv ||
        e.getKind() == AffineExprKind::CeilDiv)
      linear = false;
    if (e.getKind() == AffineExprKind::Mul) {
      auto mul = cast<AffineBinaryOpExpr>(e);
      if (!isa<AffineConstantExpr>(mul.getLHS()) &&
          !isa<AffineConstantExpr>(mul.getRHS()))
        linear = false;
    }
  });
  if (!linear)
    return failure();
  // Zero the other side's dims and symbols in the expression; the constant
  // term goes with the host part.
  unsigned nDims = map.getNumDims();
  AffineExpr zero = b.getAffineConstantExpr(0);
  SmallVector<AffineExpr> hostDims, hostSyms, allZeroDims, allZeroSyms;
  for (auto [i, operand] : llvm::enumerate(apply.getMapOperands())) {
    bool onHost = isHostComputable(operand, herd);
    AffineExpr self =
        i < nDims ? b.getAffineDimExpr(i) : b.getAffineSymbolExpr(i - nDims);
    (i < nDims ? hostDims : hostSyms).push_back(onHost ? self : zero);
    (i < nDims ? allZeroDims : allZeroSyms).push_back(zero);
  }
  AffineExpr expr = map.getResult(0);
  AffineExpr constTerm = simplifyAffineExpr(
      expr.replaceDimsAndSymbols(allZeroDims, allZeroSyms), 0, 0);
  AffineExpr hostExpr =
      simplifyAffineExpr(expr.replaceDimsAndSymbols(hostDims, hostSyms), nDims,
                         map.getNumSymbols());
  auto operands = apply.getMapOperands();
  host = affine::makeComposedAffineApply(
             b, loc, AffineMap::get(nDims, map.getNumSymbols(), hostExpr),
             SmallVector<OpFoldResult>(operands.begin(), operands.end()))
             .getResult();
  // The device part, sum(coefficient * operand), evaluated in i64.
  for (auto [i, operand] : llvm::enumerate(operands)) {
    if (isHostComputable(operand, herd))
      continue;
    SmallVector<AffineExpr> unitDims(allZeroDims), unitSyms(allZeroSyms);
    AffineExpr one = b.getAffineConstantExpr(1);
    (i < nDims ? unitDims[i] : unitSyms[i - nDims]) = one;
    auto coeff = dyn_cast<AffineConstantExpr>(simplifyAffineExpr(
        expr.replaceDimsAndSymbols(unitDims, unitSyms) - constTerm, 0, 0));
    if (!coeff)
      return failure();
    if (!coeff.getValue())
      continue;
    Value term = arith::MulIOp::create(
        b, loc, arith::IndexCastOp::create(b, loc, i64, operand),
        arith::ConstantOp::create(b, loc,
                                  b.getI64IntegerAttr(coeff.getValue())));
    device = device ? arith::AddIOp::create(b, loc, device, term) : term;
  }
  if (!device)
    device = arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(0));
  return success();
}

// Makes v available before outerLoop: the pure ops in the loop that compute
// it are cloned at the builder (recorded in map). Fails if v depends on a
// loop's induction variable or on an op with effects in the loop.
static LogicalResult cloneLoopInvariant(Value v, Operation *outerLoop,
                                        OpBuilder &pre, IRMapping &map) {
  if (map.contains(v))
    return success();
  Operation *def = v.getDefiningOp();
  if (!def)
    return outerLoop->isAncestor(
               cast<BlockArgument>(v).getOwner()->getParentOp())
               ? failure()
               : success();
  if (!outerLoop->isAncestor(def))
    return success();
  if (!mlir::isPure(def) || def->getNumRegions())
    return failure();
  for (Value o : def->getOperands())
    if (failed(cloneLoopInvariant(o, outerLoop, pre, map)))
      return failure();
  pre.clone(*def, map);
  return success();
}

// A transfer in a herd whose offset depends on a value the core computes
// cannot be placed on a static buffer descriptor. Keep the host part on the
// channel op, whose descriptor the core then patches and starts, and put an
// air.channel.issue in the herd carrying the device part as an element offset.
// The descriptor is the shim's for an L3 put, the memtile's for an L2 put,
// and the core's own for an L1 get; on the last two only a constant can stay.
static LogicalResult splitDeviceIssued(air::ChannelInterface op,
                                       int64_t issueId) {
  auto herd = op->getParentOfType<air::HerdOp>();
  if (!herd)
    return success();
  auto put = dyn_cast<air::ChannelPutOp>(op.getOperation());
  auto get = dyn_cast<air::ChannelGetOp>(op.getOperation());
  auto memrefType = dyn_cast<MemRefType>(op.getMemref().getType());
  if (!memrefType)
    return success();
  bool l3 = air::isL3(memrefType), l2 = air::isL2(memrefType);
  if (!(put && (l3 || l2)) && !(get && air::isL1(memrefType)))
    return success();
  ValueRange dynOffsets =
      put ? put.getDynamicSrcOffsets() : get.getDynamicDstOffsets();
  llvm::SmallPtrSet<Value, 16> seen;
  if (llvm::none_of(dynOffsets,
                    [&](Value v) { return readsCoreData(v, herd, seen); }))
    return success();
  ValueRange dynSizes =
      put ? put.getDynamicSrcSizes() : get.getDynamicDstSizes();
  ValueRange dynStrides =
      put ? put.getDynamicSrcStrides() : get.getDynamicDstStrides();
  for (Value v : llvm::concat<Value>(dynSizes, dynStrides))
    if (!isHostComputable(v, herd))
      return op->emitOpError(
          "sizes and strides of a transfer cannot depend on a value computed "
          "in the herd; only its offset can");
  // An L3 put a core starts in a loop keeps one descriptor: the host arms it
  // once per run of the herd, and the core patches and starts it on every
  // iteration. The host waits for each start it can count. Starts it cannot
  // count (a run-time trip count, or a condition around a start in a loop)
  // get count 0 and no completion token: the host learns of them only through
  // the data they carry, so no host transfer may share their shim channel.
  scf::ForOp outerLoop;
  int64_t issueCount = 1;
  bool counted = true;
  Operation *guard = nullptr;
  if (put && l3)
    for (Operation *p = op->getParentOp(); p != herd; p = p->getParentOp()) {
      if (isa<scf::IfOp, affine::AffineIfOp, scf::IndexSwitchOp>(p))
        guard = p;
      auto loop = dyn_cast<scf::ForOp>(p);
      if (!loop)
        continue;
      outerLoop = loop;
      auto trips = air::getStaticScfForTripCountAsInt(loop);
      if (!trips) {
        counted = false;
        continue;
      }
      issueCount *= *trips;
    }
  if (outerLoop && guard)
    counted = false;
  if (!counted)
    issueCount = 0;
  // Every start patches the one descriptor, so a start must not land while
  // the previous one is queued: the core receives each transfer, in the same
  // block, before it can start the next.
  if (put && l2) {
    bool received = false;
    for (Operation *o = op->getNextNode(); o && !received;
         o = o->getNextNode()) {
      auto get = dyn_cast<air::ChannelGetOp>(o);
      if (get && get.getChanName() == put.getChanName()) {
        received = true;
        break;
      }
      bool again = false;
      o->walk([&](air::ChannelInterface c) {
        again |= c.getChanName() == put.getChanName();
      });
      if (again)
        break;
    }
    if (!received)
      return op->emitOpError(
          "an L2 transfer whose offset a core computes must be received by "
          "that core, in the same block, before it starts another");
  }

  OpBuilder b(op);
  Location loc = op->getLoc();
  SmallVector<OpFoldResult> strides =
      put ? put.getMixedSrcStrides() : get.getMixedDstStrides();
  if (strides.empty()) {
    SmallVector<int64_t> layout;
    int64_t unusedOffset;
    if (failed(memrefType.getStridesAndOffset(layout, unusedOffset)))
      return op->emitOpError("has a memref with a non-strided layout");
    for (int64_t s : layout)
      strides.push_back(b.getIndexAttr(s));
  }

  Value deviceElems = nullptr;
  auto offsets = put ? put.getDynamicSrcOffsetsMutable()
                     : get.getDynamicDstOffsetsMutable();
  unsigned dynIdx = 0;
  SmallVector<OpFoldResult> mixed =
      put ? put.getMixedSrcOffsets() : get.getMixedDstOffsets();
  for (auto [dim, offset] : llvm::enumerate(mixed)) {
    auto v = dyn_cast<Value>(offset);
    if (!v)
      continue;
    Value host, device;
    if (failed(splitOffset(b, loc, v, herd, host, device)))
      return op->emitOpError(
          "offset depends on a value computed in the herd, but is not a host "
          "part plus a linear function of the core's values");
    // A memtile or core descriptor takes no run-time value from the host.
    if (!l3 && device && !getConstantIntValue(host)) {
      auto apply = host.getDefiningOp<affine::AffineApplyOp>();
      if (!apply || !apply.getAffineMap().isSingleConstant())
        return op->emitOpError(
            "offset adds a core-computed value to one that is not a "
            "constant; only an L3 transfer can take both");
      host = arith::ConstantIndexOp::create(
          b, loc, apply.getAffineMap().getSingleConstantResult());
    }
    offsets[dynIdx++].set(host);
    if (!device)
      continue;
    Value stride = getValueOrCreateConstantIndexOp(b, loc, strides[dim]);
    if (!isHostComputable(stride, herd))
      return op->emitOpError(
          "a device-computed offset needs host-computable strides");
    Value term = arith::MulIOp::create(
        b, loc, device,
        arith::IndexCastOp::create(b, loc, b.getI64Type(), stride));
    deviceElems =
        deviceElems ? arith::AddIOp::create(b, loc, deviceElems, term) : term;
  }

  op->setAttr("air.device_issue", b.getI64IntegerAttr(issueId));
  auto issue = [&]() {
    air::ChannelIssueOp::create(
        b, loc, /*async_token=*/Type(), ValueRange{},
        FlatSymbolRefAttr::get(b.getContext(), op.getChanName()),
        op.getIndices(), deviceElems,
        /*length=*/Value(), /*count=*/Value(), b.getI64IntegerAttr(issueId));
  };
  // Wrapped in air.execute so the dependency passes order it.
  auto async = cast<air::AsyncOpInterface>(op.getOperation());
  air::ExecuteOp exec;
  if (async.getAsyncToken()) {
    exec =
        air::ExecuteOp::create(b, loc, air::AsyncTokenType::get(b.getContext()),
                               async.getAsyncDependencies());
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(b.createBlock(&exec.getRegion()));
      issue();
      air::ExecuteTerminatorOp::create(b, loc);
    }
    // A get the core issues itself starts only once its descriptor is set.
    if (get)
      async.addAsyncDependency(exec.getAsyncToken());
  } else {
    issue();
  }
  if (!outerLoop)
    return success();

  // One descriptor for every iteration: the put leaves the loops, and what
  // in them waited on it waits on the issue instead.
  op->setAttr("air.device_issue_count", b.getI64IntegerAttr(issueCount));
  if (exec) {
    async.getAsyncToken().replaceAllUsesWith(exec.getAsyncToken());
    air::clearAsyncDependenciesOfAsyncOp(op.getOperation());
  }
  IRMapping map;
  OpBuilder pre(outerLoop);
  auto pull = [&](Value v) {
    return cloneLoopInvariant(v, outerLoop, pre, map);
  };
  for (OpOperand &o : op->getOpOperands()) {
    if (failed(pull(o.get())))
      return op->emitOpError("the host part of the transfer is computed in "
                             "the loop around it");
    o.set(map.lookupOrDefault(o.get()));
  }
  op->moveBefore(outerLoop);
  return success();
}

// A segment's L2 transfer whose outermost size is a run-time value of the
// launch cannot be placed on a memtile descriptor either. Keep the largest
// size on the channel op, whose descriptor the host then sets and starts
// through control packets, with an air.channel.issue carrying the size.
static LogicalResult splitHostIssued(air::ChannelInterface op,
                                     int64_t issueId) {
  auto seg = op->getParentOfType<air::SegmentOp>();
  if (!seg || op->getParentOfType<air::HerdOp>())
    return success();
  auto memrefType = dyn_cast<MemRefType>(op.getMemref().getType());
  if (!memrefType)
    return success();
  // An L3 length normally goes on the shim descriptor through the scratchpad;
  // a launch asks for control packets instead with air.host_issue_lengths.
  auto launch = seg->getParentOfType<air::LaunchOp>();
  bool l3 = air::isL3(memrefType) && launch &&
            launch->hasAttr("air.host_issue_lengths");
  if (!air::isL2(memrefType) && !l3)
    return success();
  auto put = dyn_cast<air::ChannelPutOp>(op.getOperation());
  auto get = dyn_cast<air::ChannelGetOp>(op.getOperation());
  SmallVector<OpFoldResult> sizes =
      put ? put.getMixedSrcSizes() : get.getMixedDstSizes();
  int dyn = -1;
  for (auto [i, size] : llvm::enumerate(sizes)) {
    if (getConstantIntValue(size))
      continue;
    if (dyn >= 0 || i != 0)
      return op->emitOpError(
          "only the outermost size of a transfer can be a run-time value");
    dyn = i;
  }
  // A run-time offset of an L2 transfer moves to its issue, in elements. An
  // offset that depends on a loop inside the segment is not a run-time value
  // and is left as it is. (An L3 offset goes on the shim BD instead.)
  SmallVector<OpFoldResult> offsets =
      put ? put.getMixedSrcOffsets() : get.getMixedDstOffsets();
  auto runTime = [&](OpFoldResult o) {
    if (getConstantIntValue(o))
      return false;
    SmallVector<Value> work{cast<Value>(o)};
    llvm::SmallPtrSet<Value, 8> seen;
    while (!work.empty()) {
      Value v = work.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      if (auto arg = dyn_cast<BlockArgument>(v)) {
        Operation *owner = arg.getOwner()->getParentOp();
        if (isa<scf::ForOp, affine::AffineForOp, scf::ParallelOp>(owner) &&
            seg->isAncestor(owner))
          return false;
        continue;
      }
      if (Operation *def = v.getDefiningOp())
        llvm::append_range(work, def->getOperands());
    }
    return true;
  };
  bool dynOffset = !l3 && llvm::any_of(offsets, runTime);
  if (dyn < 0 && !dynOffset)
    return success();
  if (static_cast<int64_t>(sizes.size()) != memrefType.getRank())
    return op->emitOpError("a run-time size or offset needs one size per "
                           "dimension of the buffer, the largest being the "
                           "buffer's");
  if (l3 && !put)
    return op->emitOpError("the host sets the length of an L3 put, not a get");

  OpBuilder lb(op);
  Value elems;
  if (dynOffset) {
    SmallVector<OpFoldResult> strides =
        put ? put.getMixedSrcStrides() : get.getMixedDstStrides();
    SmallVector<int64_t> staticOffsets(put ? put.getStaticSrcOffsets()
                                           : get.getStaticDstOffsets());
    for (auto [i, off] : llvm::enumerate(offsets)) {
      if (!runTime(off))
        continue;
      std::optional<int64_t> stride = getConstantIntValue(strides[i]);
      if (!stride)
        return op->emitOpError("a run-time offset needs static strides");
      Value term = arith::MulIOp::create(
          lb, op->getLoc(), cast<Value>(off),
          arith::ConstantIndexOp::create(lb, op->getLoc(), *stride));
      elems =
          elems
              ? arith::AddIOp::create(lb, op->getLoc(), elems, term).getResult()
              : term;
      staticOffsets[i] = 0;
    }
    // The transfer keeps the rest of its offset.
    SmallVector<Value> kept;
    for (OpFoldResult off : offsets)
      if (!getConstantIntValue(off) && !runTime(off))
        kept.push_back(cast<Value>(off));
    auto offAttr = DenseI64ArrayAttr::get(op->getContext(), staticOffsets);
    if (put) {
      put.getDynamicSrcOffsetsMutable().assign(kept);
      put.setStaticSrcOffsetsAttr(offAttr);
    } else {
      get.getDynamicDstOffsetsMutable().assign(kept);
      get.setStaticDstOffsetsAttr(offAttr);
    }
  }
  // With only the offset run-time, the static outermost size becomes the
  // issue's length too.
  Value length =
      dyn >= 0 ? cast<Value>(sizes[0])
               : arith::ConstantIndexOp::create(lb, op->getLoc(),
                                                *getConstantIntValue(sizes[0]))
                     .getResult();
  if (dyn < 0) {
    auto dynSizes =
        put ? put.getDynamicSrcSizesMutable() : get.getDynamicDstSizesMutable();
    dynSizes.append(length);
    SmallVector<int64_t> statics(put ? put.getStaticSrcSizes()
                                     : get.getStaticDstSizes());
    statics[0] = ShapedType::kDynamic;
    auto staticAttr = DenseI64ArrayAttr::get(op->getContext(), statics);
    if (put)
      put.setStaticSrcSizesAttr(staticAttr);
    else
      get.setStaticDstSizesAttr(staticAttr);
  }
  // The op keeps the largest size; the host sets the one it runs with.
  auto dynSizes =
      put ? put.getDynamicSrcSizesMutable() : get.getDynamicDstSizesMutable();
  dynSizes.erase(0);
  SmallVector<int64_t> statics(put ? put.getStaticSrcSizes()
                                   : get.getStaticDstSizes());
  statics[0] = memrefType.getDimSize(0);
  auto staticAttr = DenseI64ArrayAttr::get(op->getContext(), statics);
  if (put)
    put.setStaticSrcSizesAttr(staticAttr);
  else
    get.setStaticDstSizesAttr(staticAttr);
  // An L2 transfer in a loop of its segment is one fill or drain of a chain
  // the memtile's channel repeats in every dispatch: the host writes the whole
  // chain, the length of each of its BDs from its transfer's issue, and starts
  // it at the start of the dispatch (a host chain). The issue leaves the loops:
  // its length is the dispatch's, the same in every trip.
  // So is one that shares its channel side with other transfers of the
  // segment: the channel runs them all as one chain.
  Operation *outerLoop = nullptr;
  bool sharesChannel = false;
  if (!l3) {
    for (Operation *p = op->getParentOp(); p && p != seg.getOperation();
         p = p->getParentOp())
      if (isa<scf::ForOp, affine::AffineForOp, scf::ParallelOp>(p))
        outerLoop = p;
    seg.walk([&](air::ChannelInterface other) {
      if (other != op && other.getChanName() == op.getChanName() &&
          isa<air::ChannelPutOp>(other.getOperation()) == bool(put) &&
          !other->getParentOfType<air::HerdOp>())
        sharesChannel = true;
    });
  }
  if (outerLoop || sharesChannel) {
    op->setAttr("air.host_chain", lb.getI64IntegerAttr(issueId));
    IRMapping map;
    // (before the loops around the op, or right before it)
    OpBuilder pre(outerLoop ? outerLoop : op.getOperation());
    auto pull = [&](Value v) {
      return outerLoop ? cloneLoopInvariant(v, outerLoop, pre, map) : success();
    };
    SmallVector<Value> indices;
    for (Value v : op.getIndices()) {
      if (failed(pull(v)))
        return op->emitOpError("a transfer with a run-time size in a loop of "
                               "its segment needs channel indices that are "
                               "the same in every trip");
      indices.push_back(map.lookupOrDefault(v));
    }
    if (failed(pull(length)))
      return op->emitOpError("a run-time size of a transfer in a loop of its "
                             "segment must be the same in every trip: it is "
                             "computed in the loop");
    if (elems && failed(pull(elems)))
      return op->emitOpError("a run-time offset of a transfer in a loop of "
                             "its segment must be the same in every trip: it "
                             "is computed in the loop");
    // Times the transfer runs per dispatch, if loops with run-time trip
    // counts decide it: the product of the trip counts of the loops around
    // it, computed before them (their bounds must not change from trip to
    // trip).
    Value count;
    bool dynamicTrips = false;
    for (Operation *p = op->getParentOp(); p != seg.getOperation();
         p = p->getParentOp())
      if (auto f = dyn_cast<scf::ForOp>(p))
        dynamicTrips |= !air::getStaticScfForTripCountAsInt(f).has_value();
    if (dynamicTrips) {
      Location loc = op->getLoc();
      for (Operation *p = op->getParentOp(); p != seg.getOperation();
           p = p->getParentOp()) {
        auto f = dyn_cast<scf::ForOp>(p);
        if (!f) {
          if (isa<affine::AffineForOp, scf::ParallelOp>(p))
            return op->emitOpError("a transfer with a run-time size in a "
                                   "loop with a run-time trip count must be "
                                   "in scf.for loops only");
          continue;
        }
        for (Value v : {f.getLowerBound(), f.getUpperBound(), f.getStep()})
          if (failed(pull(v)))
            return op->emitOpError(
                "a transfer with a run-time size is in a loop whose bounds "
                "change from trip to trip");
        Value lbv = map.lookupOrDefault(f.getLowerBound());
        Value ubv = map.lookupOrDefault(f.getUpperBound());
        Value stv = map.lookupOrDefault(f.getStep());
        Value trips = arith::CeilDivSIOp::create(
            pre, loc, arith::SubIOp::create(pre, loc, ubv, lbv), stv);
        count = count
                    ? arith::MulIOp::create(pre, loc, count, trips).getResult()
                    : trips;
      }
    }
    auto issue = air::ChannelIssueOp::create(
        pre, op->getLoc(), /*async_token=*/Type(), ValueRange{},
        FlatSymbolRefAttr::get(op->getContext(), op.getChanName()), indices,
        elems ? map.lookupOrDefault(elems) : Value(),
        map.lookupOrDefault(length), count, pre.getI64IntegerAttr(issueId));
    issue->setAttr("air.host_chain", pre.getUnitAttr());
    // Keeps air-to-aie from folding this transfer's BD into another's.
    if (elems)
      op->setAttr("air.host_chain_offset", pre.getUnitAttr());
    issue->setAttr("air.length_bound",
                   pre.getI64IntegerAttr(memrefType.getDimSize(0)));
    return success();
  }
  if (elems)
    return op->emitOpError("a run-time offset of an L2 transfer is set by "
                           "the host only in a host chain (a transfer in a "
                           "loop of its segment, or sharing its channel)");
  op->setAttr("air.device_issue", lb.getI64IntegerAttr(issueId));
  auto issue = air::ChannelIssueOp::create(
      lb, op->getLoc(), /*async_token=*/Type(), ValueRange{},
      FlatSymbolRefAttr::get(op->getContext(), op.getChanName()),
      op.getIndices(), /*offset=*/Value(), length, /*count=*/Value(),
      lb.getI64IntegerAttr(issueId));
  // The most the length can be: the host keeps a control packet per value.
  issue->setAttr("air.length_bound",
                 lb.getI64IntegerAttr(memrefType.getDimSize(0)));
  return success();
}

static void putL3SideInMemoryOrder(air::DmaMemcpyNdOp dma) {
  auto srcTy = dyn_cast<BaseMemRefType>(dma.getSrcMemref().getType());
  auto dstTy = dyn_cast<BaseMemRefType>(dma.getDstMemref().getType());
  if (!srcTy || !dstTy)
    return;
  bool srcIsL3 = air::isL3(srcTy) && air::isL2(dstTy);
  if (!srcIsL3 && !(air::isL3(dstTy) && air::isL2(srcTy)))
    return;
  auto constants =
      [](ArrayRef<OpFoldResult> ofrs) -> std::optional<SmallVector<int64_t>> {
    std::optional<SmallVector<int64_t>> vals = getConstantIntValues(ofrs);
    if (!vals || llvm::any_of(*vals, [](int64_t v) { return v <= 0; }))
      return std::nullopt;
    return vals;
  };
  SmallVector<OpFoldResult> l3Offsets =
      srcIsL3 ? dma.getMixedSrcOffsets() : dma.getMixedDstOffsets();
  auto l3Sizes =
      constants(srcIsL3 ? dma.getMixedSrcSizes() : dma.getMixedDstSizes());
  auto l3Strides =
      constants(srcIsL3 ? dma.getMixedSrcStrides() : dma.getMixedDstStrides());
  if (!l3Sizes || !l3Strides || l3Sizes->size() < 2 ||
      l3Strides->size() != l3Sizes->size() ||
      l3Offsets.size() != l3Sizes->size())
    return;
  unsigned rank = l3Sizes->size();

  // The L2 side, as explicit dims of the same sizes.
  Builder b(dma.getContext());
  auto l2Ty = dyn_cast<MemRefType>(srcIsL3 ? dstTy : srcTy);
  SmallVector<OpFoldResult> l2Offsets =
      srcIsL3 ? dma.getMixedDstOffsets() : dma.getMixedSrcOffsets();
  SmallVector<OpFoldResult> l2Sizes =
      srcIsL3 ? dma.getMixedDstSizes() : dma.getMixedSrcSizes();
  SmallVector<int64_t> l2Strides;
  if (l2Sizes.empty()) {
    if (!l2Ty || !l2Ty.hasStaticShape() || !l2Ty.getLayout().isIdentity() ||
        !llvm::equal(l2Ty.getShape(), *l3Sizes))
      return;
    l2Offsets.assign(rank, b.getIndexAttr(0));
    l2Strides = computeSuffixProduct(*l3Sizes);
  } else {
    auto sizes = constants(l2Sizes);
    auto strides = constants(srcIsL3 ? dma.getMixedDstStrides()
                                     : dma.getMixedSrcStrides());
    if (!sizes || *sizes != *l3Sizes || !strides || l2Offsets.size() != rank)
      return;
    l2Strides = *strides;
  }
  // The reordered L2 side has to fit one memtile descriptor.
  air::DmaBdLimits limits = air::getDmaBdLimits(dma, air::MemorySpace::L2);
  if ((limits.dims >= 0 && rank > (unsigned)limits.dims) ||
      (limits.maxWrap >= 0 &&
       llvm::any_of(*l3Sizes, [&](int64_t s) { return s > limits.maxWrap; })) ||
      !llvm::all_of(l2Strides, [&](int64_t s) { return limits.strideFits(s); }))
    return;
  // An L2 offset that is not a constant is walked by a loop around the copy.
  // air-shrink-memref-sizes-by-access may then shrink the buffer to what one
  // trip copies, and the walked offset is dropped only when the L2 side reads
  // in row-major order. Reordered, the offset would stay and point past the
  // shrunk buffer.
  if (!llvm::all_of(l2Offsets, [](OpFoldResult ofr) {
        return getConstantIntValue(ofr).has_value();
      }))
    return;

  SmallVector<unsigned> perm(rank);
  std::iota(perm.begin(), perm.end(), 0);
  llvm::stable_sort(perm, [&](unsigned x, unsigned y) {
    return (*l3Strides)[x] > (*l3Strides)[y];
  });
  if (llvm::is_sorted(perm))
    return;
  int64_t run = 1;
  for (unsigned d : llvm::reverse(perm)) {
    if ((*l3Strides)[d] != run)
      return;
    run *= (*l3Sizes)[d];
  }

  SmallVector<OpFoldResult> l3o, l3s, l3t, l2o, l2s, l2t;
  for (unsigned d : perm) {
    l3o.push_back(l3Offsets[d]);
    l3s.push_back(b.getIndexAttr((*l3Sizes)[d]));
    l3t.push_back(b.getIndexAttr((*l3Strides)[d]));
    l2o.push_back(l2Offsets[d]);
    l2s.push_back(b.getIndexAttr((*l3Sizes)[d]));
    l2t.push_back(b.getIndexAttr(l2Strides[d]));
  }
  // Sets one of the op's index lists from `ofrs`.
  auto set = [&](ArrayRef<OpFoldResult> ofrs, MutableOperandRange dynamic,
                 auto setStatic) {
    SmallVector<Value> dyn;
    SmallVector<int64_t> stat;
    dispatchIndexOpFoldResults(ofrs, dyn, stat);
    dynamic.assign(dyn);
    setStatic(stat);
  };
  set(srcIsL3 ? l3o : l2o, dma.getDynamicSrcOffsetsMutable(),
      [&](ArrayRef<int64_t> v) { dma.setStaticSrcOffsets(v); });
  set(srcIsL3 ? l3s : l2s, dma.getDynamicSrcSizesMutable(),
      [&](ArrayRef<int64_t> v) { dma.setStaticSrcSizes(v); });
  set(srcIsL3 ? l3t : l2t, dma.getDynamicSrcStridesMutable(),
      [&](ArrayRef<int64_t> v) { dma.setStaticSrcStrides(v); });
  set(srcIsL3 ? l2o : l3o, dma.getDynamicDstOffsetsMutable(),
      [&](ArrayRef<int64_t> v) { dma.setStaticDstOffsets(v); });
  set(srcIsL3 ? l2s : l3s, dma.getDynamicDstSizesMutable(),
      [&](ArrayRef<int64_t> v) { dma.setStaticDstSizes(v); });
  set(srcIsL3 ? l2t : l3t, dma.getDynamicDstStridesMutable(),
      [&](ArrayRef<int64_t> v) { dma.setStaticDstStrides(v); });
}

static LogicalResult traceExternalDependencies(func::FuncOp f) {
  bool ok = true;
  // Each transfer below looks at the scf.ifs (and, in an scf.if around it,
  // the transfers) before it in its block. A block of the launch holds
  // thousands of ops, and scanning it for each of its transfers took minutes:
  // each block's scf.ifs and transfers are listed once, in order. (The
  // tracing adds edges, loop yields and wait_alls, not scf.ifs or transfers.)
  DenseMap<Block *,
           std::pair<SmallVector<Operation *>, SmallVector<Operation *>>>
      candidates;
  auto candidatesIn = [&](Block *b, bool ifsOnly) -> ArrayRef<Operation *> {
    auto [it, isNew] = candidates.try_emplace(b);
    if (isNew)
      for (Operation &o : *b) {
        if (isa<scf::IfOp>(o))
          it->second.first.push_back(&o);
        if (isa<scf::IfOp, air::ChannelInterface>(o))
          it->second.second.push_back(&o);
      }
    auto &lists = candidates.find(b)->second;
    return ifsOnly ? lists.first : lists.second;
  };
  air::dependencyTracer depTracer;
  f.walk<WalkOrder::PreOrder,
         ForwardDominanceIterator<>>([&](air::MemcpyInterface memcpy_op) {
    if (!memcpy_op->hasAttr("loop-carried-dep"))
      return WalkResult::advance();
    auto LoopCarriedDepAttr =
        memcpy_op->getAttrOfType<StringAttr>("loop-carried-dep");
    if (LoopCarriedDepAttr.str() != "external" &&
        LoopCarriedDepAttr.str() != "internalGetPut")
      return WalkResult::advance();

    // Start tracing dependency only if this put/get op is async
    auto async_op =
        dyn_cast_if_present<air::AsyncOpInterface>(memcpy_op.getOperation());
    if (!async_op)
      return WalkResult::advance();

    // Connect async dependency of external put/get scf parallel
    SmallVector<air::partialMemref, 1> sink_op_memref_reads;
    SmallVector<air::partialMemref, 1> sink_op_memref_writes;
    SmallVector<Value, 1> sink_op_scalar_ins;
    SmallVector<Value, 1> sink_op_scalar_outs;

    air::WaitAllOp sink_wait_all_op = nullptr;
    for (auto parent = memcpy_op->getParentOp(); !isa<func::FuncOp>(parent);
         parent = parent->getParentOp()) {
      if (parent->getAttrOfType<StringAttr>("loop-carried-dep") &&
          parent->getAttrOfType<StringAttr>("loop-carried-dep")
                  .getValue()
                  .str() == "hoistedLoop") {
        if (auto scf_par = dyn_cast_if_present<scf::ParallelOp>(parent)) {
          if (scf_par.getInitVals().size() &&
              scf_par.getInitVals()[0].getDefiningOp()) {
            sink_wait_all_op = dyn_cast_if_present<air::WaitAllOp>(
                scf_par.getInitVals()[0].getDefiningOp());
          }
        } else if (auto scf_for = dyn_cast_if_present<scf::ForOp>(parent)) {
          if (scf_for.getInitArgs().size() &&
              scf_for.getInitArgs()[0].getDefiningOp()) {
            sink_wait_all_op = dyn_cast_if_present<air::WaitAllOp>(
                scf_for.getInitArgs()[0].getDefiningOp());
          }
        }
      }
    }

    depTracer.getPartialMemrefFromOp(
        memcpy_op.getOperation(), sink_op_memref_reads, sink_op_memref_writes,
        sink_op_scalar_ins, sink_op_scalar_outs);

    if (sink_op_memref_reads.empty() && sink_op_memref_writes.empty()) {
      memcpy_op->emitOpError("cannot read memref from channel op.");
      return WalkResult::skip();
    }

    if (sink_wait_all_op) {
      // Detect RAW deps
      if (failed(depTracer.template traceDependencyFromOp<air::WaitAllOp>(
              sink_op_memref_reads, sink_wait_all_op, "RAW")))
        ok = false;
      // Detect WAW and WAR deps
      if (failed(depTracer.template traceDependencyFromOp<air::WaitAllOp>(
              sink_op_memref_writes, sink_wait_all_op, "WAW/WAR")))
        ok = false;

      // Rebuild loop-carried dependency in scf loop nest
      air::clearAsyncDependenciesOfAsyncOp(memcpy_op);
      depTracer.reconnectLoopCarriedDependencyFromOp(memcpy_op.getOperation());
    }

    // Trace dependency of external put/get within scf loop
    if (failed(depTracer.template traceDependencyFromOp<air::AsyncOpInterface>(
            sink_op_memref_reads,
            dyn_cast_if_present<air::AsyncOpInterface>(
                memcpy_op.getOperation()),
            "RAW")))
      ok = false;
    if (failed(depTracer.template traceDependencyFromOp<air::AsyncOpInterface>(
            sink_op_memref_writes,
            dyn_cast_if_present<air::AsyncOpInterface>(
                memcpy_op.getOperation()),
            "WAW/WAR")))
      ok = false;
    // Detect tile index deps
    depTracer.traceTileIndices(
        sink_op_memref_reads, sink_op_memref_writes, sink_op_scalar_ins,
        sink_op_scalar_outs,
        dyn_cast_if_present<air::AsyncOpInterface>(memcpy_op.getOperation()));
    // The tracing does not look into an scf.if before the op in its block (a
    // guard kept by the hoist), nor out of an scf.if the op is in: an
    // scf.if or a transfer before the op, in its block or in that of an
    // scf.if around it, holding a transfer on the op's buffer, one of the two
    // writing it, is waited for as well.
    if (auto chan = dyn_cast<air::ChannelInterface>(memcpy_op.getOperation())) {
      Value buf = air::resolveBufferRoot(chan.getMemref());
      bool writes = isa<air::ChannelGetOp>(chan.getOperation());
      auto conflicts = [&](air::ChannelInterface other) {
        return air::resolveBufferRoot(other.getMemref()) == buf &&
               (writes || isa<air::ChannelGetOp>(other.getOperation()));
      };
      for (Operation *at = memcpy_op.getOperation(); at;
           at = dyn_cast_if_present<scf::IfOp>(at->getParentOp())) {
        // In the op's own block only scf.ifs count; in that of an scf.if
        // around it, transfers too.
        bool own = at == memcpy_op.getOperation();
        for (Operation *o : candidatesIn(at->getBlock(), own)) {
          if (o == at || (own && !o->isBeforeInBlock(at)))
            break;
          auto other = dyn_cast<air::ChannelInterface>(o);
          bool waited =
              other ? conflicts(other)
                    : isa<scf::IfOp>(o) &&
                          o->walk([&](air::ChannelInterface t) {
                             return conflicts(t) ? WalkResult::interrupt()
                                                 : WalkResult::advance();
                           }).wasInterrupted();
          if (!waited)
            continue;
          for (Value r : o->getResults())
            if (isa<air::AsyncTokenType>(r.getType()))
              air::addAsyncDependencyIfNew(memcpy_op, r);
        }
      }
    }
    return WalkResult::advance();
  });
  return success(ok);
}

// An scf.parallel in a herd's body around DMAs becomes a nest of scf.fors,
// its iterations in order. As channels, the DMAs of its iterations would be
// transfers on one channel with no order between them, paired first come
// first served (D33); in a fixed order both sides pair them alike. Any order
// of the iterations is one the parallel loop allows, and a core runs its body
// in order anyway. An async loop carries its token through the fors: each
// iteration's first ops wait for the iteration before. The iterations of the
// parallel loop wait for nothing through it (its initial value only seeds the
// reduction), so the fors start from a wait_all of their own, and the loop's
// token is its initial value's and the last iteration's.
static LogicalResult serializeParallelAroundDmas(scf::ParallelOp par) {
  IRRewriter rewriter(par.getContext());
  rewriter.setInsertionPoint(par);
  bool async = par.getNumResults() != 0 ||
               par.getBody()
                   ->walk([](air::AsyncOpInterface op) {
                     return air::isAsyncOp(op) ? WalkResult::interrupt()
                                               : WalkResult::advance();
                   })
                   .wasInterrupted();
  if (!async)
    return failure(failed(scf::parallelForToNestedFors(rewriter, par)));
  if (par.getNumResults() > 1 ||
      (par.getNumResults() == 1 &&
       !isa<air::AsyncTokenType>(par.getResult(0).getType())))
    return failure();
  auto reduce = cast<scf::ReduceOp>(par.getBody()->getTerminator());
  // The reduction must join the two tokens and nothing else: the fors keep
  // that join, not the reducer.
  if (par.getNumResults() == 1) {
    if (reduce.getOperands().size() != 1)
      return failure();
    Block &red = reduce.getReductions()[0].front();
    auto join = dyn_cast<air::WaitAllOp>(&red.front());
    if (!join || join.getAsyncDependencies().size() != 2 ||
        !llvm::all_of(join.getAsyncDependencies(),
                      [&](Value v) { return v.getParentBlock() == &red; }))
      return failure();
  }
  Location loc = par.getLoc();
  auto tokenTy = air::AsyncTokenType::get(par.getContext());
  Value carried = air::WaitAllOp::create(rewriter, loc, tokenTy, ValueRange{})
                      .getAsyncToken();
  SmallVector<scf::ForOp> fors;
  for (auto [lb, ub, step] : llvm::zip_equal(
           par.getLowerBound(), par.getUpperBound(), par.getStep())) {
    auto f =
        scf::ForOp::create(rewriter, loc, lb, ub, step, ValueRange{carried});
    if (!fors.empty())
      scf::YieldOp::create(rewriter, loc, f.getResults());
    fors.push_back(f);
    rewriter.setInsertionPointToStart(f.getBody());
    // Each loop's initial token is an op's (a wait_all on the enclosing
    // loop's), as the dependency tracing that later connects a hoisted
    // transfer to the loops around it needs.
    carried = air::WaitAllOp::create(rewriter, loc, tokenTy,
                                     ValueRange{f.getRegionIterArgs()[0]})
                  .getAsyncToken();
  }
  scf::ForOp inner = fors.back();
  Block *body = inner.getBody();
  Value iterToken =
      par.getNumResults() == 1 ? reduce.getOperands()[0] : Value();
  rewriter.eraseOp(reduce);
  SmallVector<Value> ivs;
  for (auto f : fors)
    ivs.push_back(f.getInductionVar());
  rewriter.inlineBlockBefore(par.getBody(), body, body->end(), ivs);
  // The iteration starts after the one before it: every op of it, at any
  // depth, that waits for nothing the iteration made waits for the token the
  // iteration before passed on, and so does the initial token of every loop
  // in it that comes from outside.
  Operation *carriedOp = carried.getDefiningOp();
  auto madeOutside = [&](Value v) {
    return !inner->isAncestor(v.getParentBlock()->getParentOp());
  };
  body->walk([&](Operation *op) {
    if (op == carriedOp)
      return;
    if (auto a = dyn_cast<air::AsyncOpInterface>(op)) {
      if (llvm::all_of(a.getAsyncDependencies(), madeOutside))
        air::addAsyncDependencyIfNew(op, carried);
    } else if (auto f = dyn_cast<scf::ForOp>(op)) {
      for (OpOperand &init : f.getInitArgsMutable())
        if (isa<air::AsyncTokenType>(init.get().getType()) &&
            madeOutside(init.get())) {
          OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPoint(f);
          init.set(air::WaitAllOp::create(rewriter, loc, tokenTy,
                                          ValueRange{init.get(), carried})
                       .getAsyncToken());
        }
    }
  });
  // Without a result, the iteration is done when every token it makes that
  // nothing waits for is.
  SmallVector<Value> done{carried};
  if (iterToken)
    done.push_back(iterToken);
  else
    for (Operation &op : *body)
      for (Value r : op.getResults())
        if (isa<air::AsyncTokenType>(r.getType()) && r.use_empty())
          done.push_back(r);
  rewriter.setInsertionPointToEnd(body);
  auto doneOp = air::WaitAllOp::create(rewriter, loc, tokenTy, done);
  scf::YieldOp::create(rewriter, loc, doneOp.getAsyncToken());
  rewriter.setInsertionPointAfter(fors.front());
  if (par.getNumResults() == 1) {
    auto result = air::WaitAllOp::create(
        rewriter, loc, tokenTy,
        ValueRange{par.getInitVals()[0], fors.front().getResult(0)});
    rewriter.replaceOp(par, result.getAsyncToken());
  } else {
    rewriter.eraseOp(par);
  }
  return success();
}

struct DmaToChannelPass : public air::impl::DmaToChannelBase<DmaToChannelPass> {

  DmaToChannelPass() = default;
  DmaToChannelPass(const DmaToChannelPass &pass) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<air::airDialect>();
    registry.insert<arith::ArithDialect>();
    registry.insert<linalg::LinalgDialect>();
    registry.insert<memref::MemRefDialect>();
    registry.insert<scf::SCFDialect>();
  }

  void runOnOperation() override {
    auto module = getOperation();
    auto context = module.getContext();

    SmallVector<func::FuncOp, 4> funcOps;
    module.walk([&](func::FuncOp op) { funcOps.push_back(op); });

    if (failed(lowerL1Copies(module))) {
      signalPassFailure();
      return;
    }

    // Parallel loops in herds around DMAs run in order (innermost first).
    SmallVector<scf::ParallelOp> parsAroundDmas;
    module.walk([&](scf::ParallelOp par) {
      if (par->getParentOfType<air::HerdOp>() &&
          par->walk([](air::DmaMemcpyNdOp) { return WalkResult::interrupt(); })
              .wasInterrupted())
        parsAroundDmas.push_back(par);
    });
    for (auto par : parsAroundDmas)
      if (failed(serializeParallelAroundDmas(par))) {
        par->emitOpError("cannot run this parallel loop around DMAs in order "
                         "to convert the DMAs to channels");
        signalPassFailure();
        return;
      }

    // Demote memref alloc pattern
    std::map<air::HierarchyInterface, std::vector<Operation *>> hier_to_allocs;
    for (auto f : funcOps) {
      f.walk([&](memref::AllocOp alloc) {
        auto memref_type =
            dyn_cast_if_present<BaseMemRefType>(alloc.getMemref().getType());
        air::MemorySpace hierMemorySpace = air::MemorySpace::L3;
        air::HierarchyInterface hier_op =
            alloc->getParentOfType<air::HierarchyInterface>();
        if (hier_op && isa<air::HerdOp>(hier_op.getOperation()))
          hierMemorySpace = air::MemorySpace::L1;
        else if (hier_op && isa<air::SegmentOp>(hier_op.getOperation()))
          hierMemorySpace = air::MemorySpace::L2;
        else
          return;
        // If async, then log the execute op around alloc
        Operation *alloc_op =
            alloc->getParentOfType<air::ExecuteOp>()
                ? alloc->getParentOfType<air::ExecuteOp>().getOperation()
                : alloc.getOperation();
        auto allocMemSpace = air::getMemorySpace(memref_type);
        if (allocMemSpace &&
            air::isMoreLocal(hierMemorySpace, *allocMemSpace)) {
          hier_to_allocs[hier_op].push_back(alloc_op);
        }
      });
    }
    for (auto pair : hier_to_allocs) {
      OpBuilder builder(pair.first);
      (void)AIRDemoteMemrefToAIRHierarchy(pair, builder);
    }

    for (auto f : funcOps)
      f.walk([](air::DmaMemcpyNdOp dma) { putL3SideInMemoryOrder(dma); });

    // First pattern to demote dma ops to corresponding air hierarchy
    ConversionTarget target_0(*context);

    target_0.addLegalDialect<LLVM::LLVMDialect, func::FuncDialect,
                             scf::SCFDialect, affine::AffineDialect,
                             air::airDialect, arith::ArithDialect,
                             memref::MemRefDialect, linalg::LinalgDialect>();

    target_0.addDynamicallyLegalOp<air::DmaMemcpyNdOp>(
        [&](air::DmaMemcpyNdOp dma) {
          auto src_type = llvm::dyn_cast_if_present<BaseMemRefType>(
              dma.getSrcMemref().getType());
          auto dst_type = llvm::dyn_cast_if_present<BaseMemRefType>(
              dma.getDstMemref().getType());
          if (dma->getParentOfType<air::HerdOp>()) {
            if (!air::isL1(src_type) && !air::isL1(dst_type))
              return false;
          }
          return true;
        });

    switchCloneRejected = false;
    RewritePatternSet air_dma_demotion(context);
    air_dma_demotion.add<AIRDemoteDmaToAIRHierarchyConversion>(context);
    if (failed(applyPartialConversion(module, target_0,
                                      std::move(air_dma_demotion)))) {
      emitError(UnknownLoc::get(context), "error\n");
      signalPassFailure();
    }
    if (switchCloneRejected) {
      signalPassFailure();
      return;
    }

    // Dep tracing
    for (auto f : funcOps) {
      updateDependencyOnFunction(f);
    }

    // Clear dma attributes
    for (auto f : funcOps) {
      f.walk([&](Operation *op) {
        op->removeAttr("loop-carried-dep");
        op->removeAttr("hoist");
      });
    }

    // Second pattern to convert dma into channels
    ConversionTarget target_1(*context);

    target_1.addLegalDialect<LLVM::LLVMDialect, func::FuncDialect,
                             scf::SCFDialect, affine::AffineDialect,
                             air::airDialect, arith::ArithDialect,
                             memref::MemRefDialect, linalg::LinalgDialect>();

    target_1.addIllegalOp<air::DmaMemcpyNdOp>();

    RewritePatternSet air_dma_conversion(context);
    air_dma_conversion.add<AIRDmaToAIRChannelConversion>(context);
    if (failed(applyPartialConversion(module, target_1,
                                      std::move(air_dma_conversion)))) {
      emitError(UnknownLoc::get(context), "error\n");
      signalPassFailure();
    }

    // Hoist every "external" side channel to their respective air hierarchy.
    // For each channel op, hoist greedily until it reaches its corresponding
    // memory hierarchy.
    SetVector<air::ChannelInterface> externalChannelOps;
    for (auto f : funcOps) {
      f.walk([&externalChannelOps](air::ChannelInterface getput) {
        if (!isInMatchingHierarchy(getput))
          externalChannelOps.insert(getput);
      });
    }

    for (auto getput : externalChannelOps) {
      getput->setAttr("loop-carried-dep",
                      StringAttr::get(context, "internalGetPut"));
    }

    // A core-received L1 get stays in its herd; the other transfers a core
    // starts are external.
    SmallVector<air::ChannelInterface> issued(externalChannelOps.begin(),
                                              externalChannelOps.end());
    for (auto f : funcOps)
      f.walk([&](air::ChannelGetOp get) {
        if (isInMatchingHierarchy(get) && get->getParentOfType<air::HerdOp>())
          issued.push_back(get);
      });
    int64_t nextIssueId = 0;
    for (auto getput : issued) {
      if (failed(splitDeviceIssued(getput, nextIssueId++))) {
        signalPassFailure();
        return;
      }
    }
    // Segment L2 transfers the host sizes at run time.
    SmallVector<air::ChannelInterface> segmentOps;
    for (auto f : funcOps)
      f.walk([&](air::ChannelInterface op) {
        if (op->getParentOfType<air::SegmentOp>() &&
            !op->getParentOfType<air::HerdOp>())
          segmentOps.push_back(op);
      });
    for (auto op : segmentOps) {
      if (failed(splitHostIssued(op, nextIssueId++))) {
        signalPassFailure();
        return;
      }
    }

    // External ops of one hierarchy on one buffer, one of which writes it,
    // are hoisted together, into one loop nest: each is ordered against the
    // others by the loop they share in the hierarchy. Hoisted one by one,
    // each would get a loop nest of its own, and those can only wait for
    // each other whole: a buffer read and written back in every trip of the
    // hierarchy's loop would deadlock or race.
    // A transfer the host starts once hoisted, under a guard on data the core
    // reads from memory, or addressed by such data: the host cannot tell
    // whether to start it, or where. (A descriptor the core starts itself,
    // air.device_issue, takes such an offset.)
    for (auto getput : externalChannelOps) {
      if (getput->hasAttr("air.device_issue"))
        continue;
      Operation *hier = getput->getParentOfType<air::HierarchyInterface>();
      llvm::SmallPtrSet<Value, 16> seen;
      auto coreData = [&](Value v) {
        return readsCoreData(v, hier, seen, /*onlyLoads=*/true);
      };
      for (Operation *p = getput->getParentOp(); p && p != hier;
           p = p->getParentOp()) {
        bool guarded = false;
        if (auto aif = dyn_cast<affine::AffineIfOp>(p))
          guarded = llvm::any_of(aif.getOperands(), coreData);
        else if (auto ifOp = dyn_cast<scf::IfOp>(p))
          guarded = coreData(ifOp.getCondition());
        if (!guarded)
          continue;
        getput->emitOpError(
            "is under a condition on data the core reads from memory; the "
            "host, which starts the transfer, cannot evaluate it");
        signalPassFailure();
        return;
      }
      if (llvm::any_of(llvm::concat<Value>(air::getOffsetsAsValues(getput),
                                           air::getSizesAsValues(getput),
                                           air::getStridesAsValues(getput)),
                       coreData)) {
        getput->emitOpError(
            "is addressed by data the core reads from memory; the host, "
            "which starts the transfer, cannot compute it");
        signalPassFailure();
        return;
      }
    }
    SmallVector<SmallVector<air::ChannelInterface>> hoistGroups;
    {
      // Only ops in one loop of the hierarchy need it: elsewhere, hoisted one
      // by one they keep their order. So the ops are grouped by the outermost
      // loop around them in the hierarchy too, and those in none are not
      // grouped.
      auto outermostLoop = [](Operation *op) -> Operation * {
        Operation *loop = nullptr;
        for (Operation *p = op->getParentOp();
             p && !isa<air::HierarchyInterface>(p); p = p->getParentOp())
          if (isa<LoopLikeOpInterface>(p))
            loop = p;
        return loop;
      };
      DenseMap<std::tuple<Operation *, Value, Operation *>, unsigned> groupOf;
      DenseSet<unsigned> written;
      for (auto getput : externalChannelOps) {
        // Through views and hierarchy arguments: the buffer, however the
        // hierarchy is given it.
        Value buf = air::resolveBufferRoot(getput.getMemref());
        Operation *hier = getput->getParentOfType<air::HierarchyInterface>();
        Operation *loop = outermostLoop(getput);
        if (!loop) {
          hoistGroups.push_back({getput});
          continue;
        }
        // A loop of a run-time trip count stays a loop in the control
        // program: hoisted op by op, each op would get a loop of its own,
        // issued whole before the next one's first trip, while the cores
        // need every op's data of a trip together. The ops of an outermost
        // loop that is or holds one, whatever their buffers, are hoisted
        // together.
        // (not looking into a nested hierarchy: its loops are its own)
        bool runTime = loop->walk<WalkOrder::PreOrder>([](Operation *o) {
                             if (isa<air::HierarchyInterface>(o))
                               return WalkResult::skip();
                             auto f = dyn_cast<scf::ForOp>(o);
                             return f && !air::getStaticScfForTripCountAsInt(f)
                                        ? WalkResult::interrupt()
                                        : WalkResult::advance();
                           })
                           .wasInterrupted();
        auto [it, isNew] = groupOf.try_emplace(
            {hier, runTime ? Value() : buf, loop}, hoistGroups.size());
        if (isNew)
          hoistGroups.emplace_back();
        hoistGroups[it->second].push_back(getput);
        if (runTime || isa<air::ChannelGetOp>(getput.getOperation()))
          written.insert(it->second);
      }
      // Hoisted together, the ops share one iteration domain: that of the
      // hierarchy, or of the first op when it is a broadcast. An op under an
      // affine.if guard keeps the guard (on the hierarchy's induction
      // variables, as cloned), when the hierarchy's sizes are constants. An
      // op in a broadcast, or under another guard, has a domain of its own,
      // so a group holding one is hoisted op by op, as is a group on a buffer
      // no op writes.
      auto ownDomain = [](air::ChannelInterface getput) {
        if (getput->hasAttr("broadcast_set") ||
            air::getChannelDeclarationThroughSymbol(getput)->hasAttr(
                "broadcast_shape"))
          return true;
        for (Operation *p = getput->getParentOp();
             p && !isa<air::HierarchyInterface>(p); p = p->getParentOp()) {
          if (isa<scf::IfOp, scf::IndexSwitchOp>(p))
            return true;
          if (isa<affine::AffineIfOp>(p) &&
              !llvm::all_of(
                  getput->getParentOfType<air::HierarchyInterface>()
                      .getSizeOperands(),
                  [](Value v) { return getConstantIntValue(v).has_value(); }))
            return true;
        }
        return false;
      };
      // A group with an op under an affine.if is hoisted with every affine.if
      // of its hierarchy cloned as an scf.if, its condition computed outside
      // the hierarchy and each branch yielding the tokens of what it holds and
      // the values it yields. So each affine.if must read only values the host
      // can compute, and yield tokens or values the host can compute.
      auto guardsKeepable = [](ArrayRef<air::ChannelInterface> group) {
        Operation *hier =
            group.front()->getParentOfType<air::HierarchyInterface>();
        if (llvm::none_of(group, [](air::ChannelInterface getput) {
              return getput->getParentOfType<affine::AffineIfOp>() != nullptr;
            }))
          return true;
        return !hier->walk<WalkOrder::PreOrder>([&](Operation *o) {
                      if (o != hier && isa<air::HierarchyInterface>(o))
                        return WalkResult::skip();
                      auto aif = dyn_cast<affine::AffineIfOp>(o);
                      if (!aif)
                        return WalkResult::advance();
                      if (!llvm::all_of(
                              aif.getResults(),
                              [&](Value r) {
                                return llvm::all_of(
                                    getYieldedValues(cast<OpResult>(r)),
                                    [&](Value y) {
                                      return air::isHostComputable(y, hier);
                                    });
                              }) ||
                          !llvm::all_of(aif.getOperands(), [&](Value v) {
                            return air::isHostComputable(v, hier);
                          }))
                        return WalkResult::interrupt();
                      return WalkResult::advance();
                    })
                    .wasInterrupted();
      };
      // A group is hoisted when its first op's turn comes, so its other ops
      // move ahead of the external ops between them and the first. One on a
      // channel such an op uses would then come before it on the channel,
      // and the channel pairs its transfers in order: the data would go to
      // the wrong side. Such a group is hoisted op by op too.
      DenseMap<Operation *, unsigned> position;
      for (auto [k, getput] : llvm::enumerate(externalChannelOps))
        position[getput] = k;
      // Two ops are ordered on one FIFO when both put, or both get, on one
      // channel at indices that may be equal (two constant indices that
      // differ name distinct slots of a bundle).
      auto sameFifo = [](air::ChannelInterface a, air::ChannelInterface b) {
        if (a.getChanName() != b.getChanName() ||
            isa<air::ChannelPutOp>(a.getOperation()) !=
                isa<air::ChannelPutOp>(b.getOperation()))
          return false;
        for (auto [x, y] : llvm::zip(a.getIndices(), b.getIndices())) {
          std::optional<int64_t> cx = getConstantIntValue(x);
          std::optional<int64_t> cy = getConstantIntValue(y);
          if (cx && cy && *cx != *cy)
            return false;
        }
        return true;
      };
      auto passesChannelOp = [&](ArrayRef<air::ChannelInterface> group) {
        DenseSet<Operation *> members;
        for (auto getput : group)
          members.insert(getput);
        unsigned first = position[group.front()];
        for (auto getput : group)
          for (unsigned k = first + 1; k < position[getput]; k++) {
            air::ChannelInterface other = externalChannelOps[k];
            if (!members.contains(other) && sameFifo(other, getput))
              return true;
          }
        return false;
      };
      SmallVector<SmallVector<air::ChannelInterface>> split;
      for (auto [i, group] : llvm::enumerate(hoistGroups)) {
        if (written.contains(i) && group.size() > 1 &&
            llvm::none_of(group, ownDomain) && guardsKeepable(group) &&
            !passesChannelOp(group)) {
          split.push_back(group);
          continue;
        }
        for (auto getput : group)
          split.push_back({getput});
      }
      // In program order, by each group's first op: the order each op is
      // hoisted in is its order on its channel.
      llvm::stable_sort(split, [&](const auto &a, const auto &b) {
        return position[a.front()] < position[b.front()];
      });
      hoistGroups = std::move(split);
    }

    for (auto &group : hoistGroups) {
      for (auto getput : group)
        getput->setAttr("loop-carried-dep",
                        StringAttr::get(context, "external"));
      air::ChannelInterface getput = group.front();
      RewritePatternSet hoistChannelPatterns(context);
      hoistChannelPatterns
          .add<AIRHoistExternalAIRChannelPattern<air::HerdOp>,
               AIRHoistExternalAIRChannelPattern<air::SegmentOp>>(context);
      // The patterns only touch the herd and segment around `getput`; a
      // driver over the whole module would sweep every other op once per
      // channel op.
      SmallVector<Operation *> hiers;
      for (Operation *p = getput->getParentOp(); p; p = p->getParentOp())
        if (isa<air::HerdOp, air::SegmentOp>(p))
          hiers.push_back(p);
      (void)applyOpPatternsGreedily(
          hiers, std::move(hoistChannelPatterns),
          GreedyRewriteConfig()
              .setScope(&module.getRegion())
              .setStrictness(GreedyRewriteStrictness::AnyOp));
    }
    if (!externalChannelOps.empty()) {
      // One sweep of the whole module, folding what the hoists left foldable
      // in the bodies they moved ops out of.
      RewritePatternSet hoistChannelPatterns(context);
      hoistChannelPatterns
          .add<AIRHoistExternalAIRChannelPattern<air::HerdOp>,
               AIRHoistExternalAIRChannelPattern<air::SegmentOp>>(context);
      (void)applyPatternsGreedily(module, std::move(hoistChannelPatterns));
    }
    if (switchCloneRejected) {
      signalPassFailure();
      return;
    }

    // Dep tracing
    for (auto f : funcOps) {
      updateDependencyOnFunction(f);
    }

    // A launch-level read of a host buffer after a loop whose gets write that
    // buffer (a segment's output drained to host memory, read back by a later
    // herd of the launch) depends on the loop. The tracing above does not look
    // into a sibling loop's body, and with no edge the read may be moved ahead
    // of the writes it reads.
    for (auto f : funcOps)
      f.walk([&](air::LaunchOp launch) {
        auto external = [](Operation *op) {
          return !op->getParentOfType<air::SegmentOp>() &&
                 !op->getParentOfType<air::HerdOp>();
        };
        SmallVector<std::pair<Operation *, Value>> writers;
        for (Operation &op : launch.getBody().front()) {
          // The external puts of this op (itself, or nested in the loops it
          // was hoisted in), after the earlier ops whose gets write its
          // buffer. The earlier op's token dominates the nest.
          op.walk([&](air::ChannelPutOp put) {
            if (!external(put))
              return;
            // (a loop's token among its results, wherever it is)
            SmallVector<Value> mine;
            for (auto &[w, wm] : writers)
              if (wm == put.getMemref())
                for (Value r : w->getResults())
                  if (isa<air::AsyncTokenType>(r.getType()) &&
                      !llvm::is_contained(mine, r))
                    mine.push_back(r);
            if (mine.empty())
              return;
            bool onlyParallel = true;
            for (Operation *p = put; p != &op; p = p->getParentOp())
              onlyParallel &= p == put || isa<scf::ParallelOp>(p);
            // Under one-trip parallel nests only, which fold away, the put
            // takes the edge itself. (A put in a loop nest keeps its place
            // through the nest's token chain, and air-to-std orders it after
            // the drains before it; an edge on the nest would tie a loop the
            // device side clones to the launch.)
            if (onlyParallel)
              for (Value v : mine)
                if (!llvm::is_contained(put.getAsyncDependencies(), v))
                  put.addAsyncDependency(v);
          });
          op.walk([&](air::ChannelGetOp get) {
            if (external(get))
              writers.push_back({&op, get.getMemref()});
          });
        }
      });

    // Channel endpoint ordering. The channels were just created here, so no
    // earlier pass had endpoints to order; establish it now rather than leave
    // the IR under-constrained downstream.
    //
    // Endpoints on one channel slot share a FIFO and must be ordered even when
    // they write unrelated buffers, which the dep tracing above cannot see.
    air::enforceChannelFifoOrder(module);

    // Clear channel attributes
    for (auto f : funcOps) {
      f.walk([&](Operation *op) {
        op->removeAttr("loop-carried-dep");
        op->removeAttr("hoist");
      });
    }

    // Auto-detect channels that need packet switching. For each segment,
    // estimate per-column shim DMA pressure from L3-bound channels with
    // herd-side endpoints.
    //
    // The downstream shim DMA allocator deduplicates by channel declaration,
    // so each distinct channel consumes exactly ONE shim DMA slot. The
    // question is how many channels compete for the same shim column.
    //
    // Non-broadcast channels: all initially target the same column (via the
    // same_column allocation constraint). Per-column pressure equals their
    // count.
    //
    // Broadcast channels (those with broadcast_shape): each consumes one
    // shim DMA slot, but the allocator distributes them across available
    // columns within their broadcast column span (broadcast_shape[0]).
    // For K broadcast channels sharing column span C, worst-case per-column
    // pressure is ceil(K / C). Channels with different column spans are
    // grouped separately since they can only distribute within their own
    // span.
    //
    // A broadcast channel whose puts' broadcast_set fixes the herd column
    // feeds only that column, so it counts against that column alone. The
    // column is local to the herd, and herds are not placed yet, so the
    // columns of different herds may coincide: the most any column of a herd
    // carries is summed over herds.
    //
    // Total per-column pressure:
    //   numNonBroadcast + sum_over_herds(max_over_columns(pinned_h,c))
    //     + sum_over_spans(ceil(count_i / span_i))
    //
    // Channels with only segment-level endpoints (L3<->L2) are globally
    // allocated across columns and do NOT create per-column pressure.
    //
    // Pre-existing dma_packet channels count toward pressure but are
    // not upgraded (already packet flow).

    // The herd column a broadcast channel feeds alone, by channel name; -1
    // where its puts do not all fix the same column.
    llvm::StringMap<int64_t> pinnedColumn;
    auto fixedColumn = [](air::ChannelPutOp put) -> int64_t {
      auto set = put->getAttrOfType<IntegerSetAttr>("broadcast_set");
      if (!set)
        return -1;
      IntegerSet s = set.getValue();
      for (unsigned i = 0; i < s.getNumConstraints(); i++) {
        if (!s.isEq(i))
          continue;
        SmallVector<int64_t> flat;
        if (failed(getFlattenedAffineExpr(s.getConstraint(i), s.getNumDims(),
                                          s.getNumSymbols(), &flat)))
          continue;
        // Only the column symbol, with coefficient 1 or -1: c * s0 + k == 0.
        unsigned col = s.getNumDims();
        int64_t c = flat[col];
        bool onlyColumn = c == 1 || c == -1;
        for (unsigned j = 0; j + 1 < flat.size(); j++)
          if (j != col && flat[j] != 0)
            onlyColumn = false;
        if (onlyColumn)
          return -flat.back() / c;
      }
      return -1;
    };
    module.walk([&](air::ChannelPutOp put) {
      int64_t column = fixedColumn(put);
      auto [it, inserted] = pinnedColumn.try_emplace(put.getChanName(), column);
      if (!inserted && it->second != column)
        it->second = -1;
    });

    module.walk([&](air::SegmentOp seg) {
      SmallVector<air::ChannelOp> inputChannels, outputChannels;
      int64_t preExistingInputPackets = 0, preExistingOutputPackets = 0;
      // The herd each channel's herd-side endpoint is in.
      llvm::StringMap<Operation *> channelHerd;
      for (auto &op : module.getBody()->getOperations()) {
        auto chanOp = dyn_cast<air::ChannelOp>(op);
        if (!chanOp)
          continue;

        // mmio channels are runtime-sequence MMIO writes, not shim DMA, so
        // they neither contribute to per-column shim pressure nor are
        // eligible for dma_packet upgrade.
        if (chanOp.getChannelType() == "npu_mmio")
          continue;

        // A channel already packet-switched, or one ending at a core's stream
        // port (npu_core_stream), still loads the shim but cannot be upgraded.
        bool isAlreadyPacket = chanOp.getChannelType() == "npu_dma_packet" ||
                               chanOp.getChannelType() == "npu_core_stream";
        auto channelName = chanOp.getSymName();

        // Check if this channel has a herd-side endpoint in this segment.
        bool hasHerdSideGet = false;
        bool hasHerdSidePut = false;
        seg.walk([&](air::ChannelEndInterface ci) -> WalkResult {
          if (hasHerdSideGet || hasHerdSidePut)
            return WalkResult::interrupt();
          if (ci.getChanName() != channelName)
            return WalkResult::advance();
          if (auto herd = ci->getParentOfType<air::HerdOp>()) {
            channelHerd[channelName] = herd;
            if (isa<air::ChannelGetOp, air::ChannelStreamGetOp>(
                    ci.getOperation()))
              hasHerdSideGet = true;
            else
              hasHerdSidePut = true;
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });

        if (!hasHerdSideGet && !hasHerdSidePut)
          continue;

        // Verify the launch-side endpoint operates on an L3 memref.
        bool hasLaunchSideL3Put = false;
        bool hasLaunchSideL3Get = false;
        module.walk([&](air::ChannelInterface ci) -> WalkResult {
          if (hasLaunchSideL3Put || hasLaunchSideL3Get)
            return WalkResult::interrupt();
          if (ci.getChanName() != channelName)
            return WalkResult::advance();
          // Must be at launch level, not inside herd or segment.
          if (ci->getParentOfType<air::HerdOp>() ||
              ci->getParentOfType<air::SegmentOp>())
            return WalkResult::advance();
          auto memrefTy =
              dyn_cast_if_present<BaseMemRefType>(ci.getMemref().getType());
          if (!memrefTy || !air::isL3(memrefTy))
            return WalkResult::advance();
          if (isa<air::ChannelPutOp>(ci.getOperation()))
            hasLaunchSideL3Put = true;
          else
            hasLaunchSideL3Get = true;
          return WalkResult::interrupt();
        });

        // Input (L3->L1): herd-side get + launch-side L3 put.
        // Output (L1->L3): herd-side put + launch-side L3 get.
        if (hasHerdSideGet && hasLaunchSideL3Put) {
          if (isAlreadyPacket)
            preExistingInputPackets++;
          else
            inputChannels.push_back(chanOp);
        } else if (hasHerdSidePut && hasLaunchSideL3Get) {
          if (isAlreadyPacket)
            preExistingOutputPackets++;
          else
            outputChannels.push_back(chanOp);
        }
      }

      // Estimate per-column shim DMA pressure for a set of channels.
      // Broadcast channels can spread across their column span (first
      // dimension of broadcast_shape); non-broadcast channels all compete
      // for the same column. Broadcast channels are grouped by column span
      // since channels with different spans distribute independently.
      auto computePerColumnPressure =
          [&](const SmallVector<air::ChannelOp> &channels,
              int64_t preExistingPackets) -> int64_t {
        int64_t numNonBroadcast = 0;

        // Group broadcast channels by their column span.
        llvm::SmallDenseMap<int64_t, int64_t> broadcastCountBySpan;
        // Broadcast channels feeding one herd column, per herd and column.
        std::map<std::pair<Operation *, int64_t>, int64_t> pinnedCount;

        for (auto chanOp : channels) {
          auto pinned = pinnedColumn.find(chanOp.getSymName());
          if (chanOp.isBroadcast() && pinned != pinnedColumn.end() &&
              pinned->second >= 0) {
            pinnedCount[{channelHerd.lookup(chanOp.getSymName()),
                         pinned->second}]++;
          } else if (chanOp.isBroadcast()) {
            int64_t colSpan = 1;
            auto bcastShape = chanOp.getBroadcastShape();
            if (bcastShape && bcastShape.size() > 0) {
              if (auto colSpanAttr =
                      llvm::dyn_cast_if_present<IntegerAttr>(bcastShape[0]))
                colSpan = std::max((int64_t)1, colSpanAttr.getInt());
            }
            broadcastCountBySpan[colSpan]++;
          } else {
            numNonBroadcast++;
          }
        }

        // Per group: K channels spanning C columns have worst-case
        // per-column pressure ceil(K / C).
        int64_t broadcastPressure = 0;
        for (auto &[span, count] : broadcastCountBySpan)
          broadcastPressure += llvm::divideCeilSigned(count, span);
        llvm::SmallDenseMap<Operation *, int64_t> pinnedPressure;
        for (auto &[herdColumn, count] : pinnedCount) {
          int64_t &herdMax = pinnedPressure[herdColumn.first];
          herdMax = std::max(herdMax, count);
        }
        for (auto &[herd, herdMax] : pinnedPressure)
          broadcastPressure += herdMax;

        return numNonBroadcast + broadcastPressure + preExistingPackets;
      };

      int64_t shimChannelsPerCol = clShimDmaChannelsPerCol;
      int64_t inputPressure =
          computePerColumnPressure(inputChannels, preExistingInputPackets);
      int64_t outputPressure =
          computePerColumnPressure(outputChannels, preExistingOutputPackets);

      auto upgradeToPacket = [&](SmallVector<air::ChannelOp> &channels,
                                 StringRef direction, int64_t pressure) {
        seg->emitWarning() << "auto-upgrading " << channels.size() << " "
                           << direction
                           << " channels to dma_packet (per-column pressure "
                           << pressure << " exceeds shim DMA limit of "
                           << shimChannelsPerCol << ")";
        for (auto chanOp : channels) {
          chanOp.setChannelType(StringAttr::get(context, "npu_dma_packet"));
        }
      };

      if (inputPressure > shimChannelsPerCol)
        upgradeToPacket(inputChannels, "input", inputPressure);
      if (outputPressure > shimChannelsPerCol)
        upgradeToPacket(outputChannels, "output", outputPressure);
    });
  }

  void updateDependencyOnFunction(func::FuncOp f) {
    if (failed(traceExternalDependencies(f)))
      signalPassFailure();
  }
};

} // namespace air
} // namespace xilinx

namespace xilinx {
namespace air {

std::unique_ptr<mlir::Pass> createDmaToChannelPass() {
  return std::make_unique<DmaToChannelPass>();
}

} // namespace air
} // namespace xilinx
