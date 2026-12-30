//===- AIRToAIEDirect.cpp ---------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Lowers a placed AIR module straight to an aie.device with its runtime
// sequence: what air-to-aie followed by the NPU stage gives, built in one
// pass over a model of the program instead of by rewriting the IR.
//
// The pass first builds the model and checks that every construct is one it
// lowers. If one is not, the module is left unchanged and tagged with
// `air.direct_unsupported`, naming the construct, so that the driver can take
// the general path.
//
// A stream is one subchannel: a channel and an index into its bundle. A
// broadcast channel's sender subchannel feeds every receiver subchannel that
// maps onto it. Each end of a stream is one DMA channel on one tile.
//
// Lowering schemes:
// - Memtile end: the ops on one subchannel, in program order, are a cycle of
//   BDs on the memtile. A buffer filled F times and drained D times (F or D
//   being 1) has a lock pair: the producer lock starts at F*D, a fill takes D
//   and gives D to the consumer lock, a drain takes F and gives F back.
// - Core end: the buffers a core fills from one subchannel, in program order,
//   form a ring with a counting lock pair. The core acquires a filled slot at
//   its get and releases it after the slot's last use in the get's block. A
//   drained buffer is acquired where it is allocated and released at its put.
// - Host end: one or more shim tasks, the launch iterations and enclosing
//   loops folded into BD dimensions, iterations and repeats.
//
// Each core runs the herd body specialised to its tile: tile ids become
// constants, and an affine.if on them keeps the branch the tile takes.
//
//===----------------------------------------------------------------------===//

#include "air/Conversion/AIRToAIEDirect.h"
#include "air/Conversion/AIRToAIECalls.h"
#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Util/Util.h"

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/IR/AIETargetModel.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <deque>
#include <functional>
#include <numeric>
#include <optional>
#include <set>

using namespace mlir;
using namespace xilinx;

namespace xilinx {
namespace air {
#define GEN_PASS_DECL_AIRTOAIEDIRECT
#define GEN_PASS_DEF_AIRTOAIEDIRECT
#include "air/Conversion/Passes.h.inc"
} // namespace air
} // namespace xilinx

// A put in a core that sends what a get received, both under a branch on
// data (a scf.index_switch on a run-time herd operand), sends a copy from a
// buffer of its own instead, as air-to-aie's breakIndexSwitchGetPutRelays
// does: each channel's buffers in the blocks of the branch can then be one,
// which the DMA needs, as it does not know which block runs.
static void breakBranchRelays(ModuleOp module) {
  module.walk([&](air::HerdOp herd) {
    llvm::DenseSet<Value> operands;
    for (BlockArgument a : herd.getKernelArguments())
      operands.insert(a);
    auto onData = [&](Value v) {
      SmallVector<Value> work{v};
      llvm::DenseSet<Value> seen;
      while (!work.empty()) {
        Value x = work.pop_back_val();
        if (!seen.insert(x).second)
          continue;
        if (operands.contains(x))
          return true;
        if (Operation *d = x.getDefiningOp())
          if (herd->isAncestor(d))
            llvm::append_range(work, d->getOperands());
      }
      return false;
    };
    SmallVector<scf::IndexSwitchOp> sws;
    herd.walk([&](scf::IndexSwitchOp sw) { sws.push_back(sw); });
    for (scf::IndexSwitchOp sw : sws) {
      if (!onData(sw.getArg()))
        continue;
      SmallVector<Region *> regions;
      for (Region &r : sw.getCaseRegions())
        regions.push_back(&r);
      regions.push_back(&sw.getDefaultRegion());
      // (the channels each block sends on)
      SmallVector<llvm::StringSet<>> sendsOn(regions.size());
      for (unsigned i = 0; i < regions.size(); ++i)
        regions[i]->walk(
            [&](air::ChannelPutOp p) { sendsOn[i].insert(p.getChanName()); });
      for (unsigned ri = 0; ri < regions.size(); ++ri) {
        Region *r = regions[ri];
        if (r->empty())
          continue;
        llvm::DenseSet<Value> got;
        r->walk([&](air::ChannelGetOp g) { got.insert(g.getMemref()); });
        SmallVector<air::ChannelPutOp> puts;
        r->walk([&](air::ChannelPutOp p) {
          auto ty = dyn_cast<MemRefType>(p.getMemref().getType());
          // (only a channel another block sends on too needs one buffer
          // for both)
          bool elsewhere = false;
          for (unsigned j = 0; j < sendsOn.size(); ++j)
            elsewhere |= j != ri && sendsOn[j].contains(p.getChanName());
          if (got.contains(p.getMemref()) && ty && ty.hasStaticShape() &&
              ty.getLayout().isIdentity() && elsewhere)
            puts.push_back(p);
        });
        // (a buffer per channel and type: the block's sends on a channel
        // take turns on it)
        std::map<std::pair<std::string, const void *>, std::pair<Value, Value>>
            copyOf; // buf, token
        Block &blk = r->front();
        for (air::ChannelPutOp p : puts) {
          Location loc = p.getLoc();
          MLIRContext *ctx = p.getContext();
          Value src = p.getMemref();
          auto ty = cast<MemRefType>(src.getType());
          auto &[dst, ready] =
              copyOf[{p.getChanName().str(), ty.getAsOpaquePointer()}];
          if (!dst) {
            OpBuilder ab = OpBuilder::atBlockBegin(&blk);
            auto ex =
                air::ExecuteOp::create(ab, loc, air::AsyncTokenType::get(ctx),
                                       TypeRange{ty}, ValueRange{});
            Block *eb = ab.createBlock(&ex.getRegion());
            ab.setInsertionPointToStart(eb);
            Value a = memref::AllocOp::create(ab, loc, ty);
            air::ExecuteTerminatorOp::create(ab, loc, a);
            dst = ex.getResult(1);
            ready = ex.getAsyncToken();
            OpBuilder db(blk.getTerminator());
            auto de = air::ExecuteOp::create(
                db, loc, air::AsyncTokenType::get(ctx), ValueRange{});
            Block *deb = db.createBlock(&de.getRegion());
            db.setInsertionPointToStart(deb);
            memref::DeallocOp::create(db, loc, dst);
            air::ExecuteTerminatorOp::create(db, loc, ValueRange{});
          }
          OpBuilder cb(p);
          SmallVector<Value> deps(p.getAsyncDependencies());
          deps.push_back(ready);
          auto cp = air::ExecuteOp::create(cb, loc,
                                           air::AsyncTokenType::get(ctx), deps);
          Block *cpb = cb.createBlock(&cp.getRegion());
          cb.setInsertionPointToStart(cpb);
          SmallVector<Value> ivs;
          for (int64_t n : ty.getShape()) {
            Value lb = arith::ConstantIndexOp::create(cb, loc, 0);
            Value ub = arith::ConstantIndexOp::create(cb, loc, n);
            Value st = arith::ConstantIndexOp::create(cb, loc, 1);
            auto f = scf::ForOp::create(cb, loc, lb, ub, st);
            ivs.push_back(f.getInductionVar());
            cb.setInsertionPointToStart(f.getBody());
          }
          Value v = memref::LoadOp::create(cb, loc, src, ivs);
          memref::StoreOp::create(cb, loc, v, dst, ivs);
          cb.setInsertionPointToEnd(cpb);
          air::ExecuteTerminatorOp::create(cb, loc, ValueRange{});
          p.getAsyncDependenciesMutable().assign(
              ValueRange{cp.getAsyncToken()});
          for (OpOperand &o : p->getOpOperands())
            if (o.get() == src)
              o.set(dst);
        }
      }
    }
  });
}

namespace {

constexpr StringLiteral kUnsupported = "air.direct_unsupported";

/// An affine function of loop induction variables: `base + sum coef[v] * v`.
struct Lin {
  int64_t base = 0;
  llvm::SmallDenseMap<Value, int64_t, 4> coef;
};

/// One dimension of an access, outermost first: `size` steps of `stride`
/// elements.
struct Dim {
  int64_t size;
  int64_t stride;
};

enum class Level { L3, L2, L1 };

using Env = llvm::DenseMap<Value, int64_t>;

std::optional<int64_t> constIndex(Value v) {
  if (auto c = v.getDefiningOp<arith::ConstantIndexOp>())
    return c.value();
  if (auto c = v.getDefiningOp<arith::ConstantOp>())
    if (auto i = dyn_cast<IntegerAttr>(c.getValue()))
      return i.getInt();
  return std::nullopt;
}

std::optional<int64_t> evalExpr(AffineExpr e, ArrayRef<int64_t> dims,
                                ArrayRef<int64_t> syms) {
  SmallVector<AffineExpr> d, s;
  MLIRContext *ctx = e.getContext();
  for (int64_t x : dims)
    d.push_back(getAffineConstantExpr(x, ctx));
  for (int64_t x : syms)
    s.push_back(getAffineConstantExpr(x, ctx));
  AffineExpr r = simplifyAffineExpr(e.replaceDimsAndSymbols(d, s), 0, 0);
  if (auto c = dyn_cast<AffineConstantExpr>(r))
    return c.getValue();
  return std::nullopt;
}

/// The value of `v` given the values in `env` (tile ids); constants and
/// arithmetic on them are folded.
std::optional<int64_t> evalIndex(Value v, const Env &env) {
  if (auto it = env.find(v); it != env.end())
    return it->second;
  if (auto c = constIndex(v))
    return c;
  Operation *d = v.getDefiningOp();
  if (!d)
    return std::nullopt;
  if (auto a = dyn_cast<affine::AffineApplyOp>(d)) {
    SmallVector<int64_t> ops;
    for (Value o : a.getMapOperands()) {
      auto x = evalIndex(o, env);
      if (!x)
        return std::nullopt;
      ops.push_back(*x);
    }
    AffineMap m = a.getAffineMap();
    return evalExpr(m.getResult(0), ArrayRef(ops).take_front(m.getNumDims()),
                    ArrayRef(ops).drop_front(m.getNumDims()));
  }
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtUIOp,
          arith::ExtSIOp, arith::TruncIOp>(d)) {
    auto x = evalIndex(d->getOperand(0), env);
    if (!x)
      return std::nullopt;
    // Values that keep their meaning through the cast only.
    if (isa<arith::IndexCastUIOp, arith::ExtUIOp>(d) && *x < 0)
      return std::nullopt;
    Type rt = d->getResult(0).getType();
    if (isa<arith::TruncIOp>(d) || !rt.isIndex()) {
      unsigned w = rt.isIndex() ? 64 : rt.getIntOrFloatBitWidth();
      if (w == 1 ? (*x != 0 && *x != 1)
                 : (w < 64 && (*x < -(int64_t(1) << (w - 1)) ||
                               *x >= (int64_t(1) << (w - 1)))))
        return std::nullopt;
    }
    return x;
  }
  if (auto c = dyn_cast<arith::CmpIOp>(d)) {
    auto a = evalIndex(c.getLhs(), env), b = evalIndex(c.getRhs(), env);
    if (!a || !b)
      return std::nullopt;
    uint64_t ua = *a, ub = *b;
    switch (c.getPredicate()) {
    case arith::CmpIPredicate::eq:
      return *a == *b;
    case arith::CmpIPredicate::ne:
      return *a != *b;
    case arith::CmpIPredicate::slt:
      return *a < *b;
    case arith::CmpIPredicate::sle:
      return *a <= *b;
    case arith::CmpIPredicate::sgt:
      return *a > *b;
    case arith::CmpIPredicate::sge:
      return *a >= *b;
    case arith::CmpIPredicate::ult:
      return ua < ub;
    case arith::CmpIPredicate::ule:
      return ua <= ub;
    case arith::CmpIPredicate::ugt:
      return ua > ub;
    case arith::CmpIPredicate::uge:
      return ua >= ub;
    }
    return std::nullopt;
  }
  if (auto sel = dyn_cast<arith::SelectOp>(d)) {
    auto c = evalIndex(sel.getCondition(), env);
    if (!c)
      return std::nullopt;
    return evalIndex(*c ? sel.getTrueValue() : sel.getFalseValue(), env);
  }
  // A branch's result: what the block it takes yields.
  if (isa<scf::IfOp, scf::IndexSwitchOp>(d)) {
    Block *blk = nullptr;
    if (auto i = dyn_cast<scf::IfOp>(d)) {
      auto c = evalIndex(i.getCondition(), env);
      if (!c)
        return std::nullopt;
      blk = *c ? &i.getThenRegion().front() : &i.getElseRegion().front();
    } else {
      auto sw = cast<scf::IndexSwitchOp>(d);
      auto x = evalIndex(sw.getArg(), env);
      if (!x)
        return std::nullopt;
      blk = &sw.getDefaultRegion().front();
      for (auto [c, r] : llvm::zip(sw.getCases(), sw.getCaseRegions()))
        if (c == *x)
          blk = &r.front();
    }
    return evalIndex(
        blk->getTerminator()->getOperand(cast<OpResult>(v).getResultNumber()),
        env);
  }
  if (isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(d)) {
    auto a = evalIndex(d->getOperand(0), env);
    auto b = evalIndex(d->getOperand(1), env);
    if (!a || !b)
      return std::nullopt;
    if (isa<arith::AndIOp>(d))
      return *a & *b;
    if (isa<arith::OrIOp>(d))
      return *a | *b;
    return *a ^ *b;
  }
  if (d->getNumOperands() == 2 &&
      isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
          arith::RemSIOp, arith::DivUIOp, arith::RemUIOp>(d)) {
    auto a = evalIndex(d->getOperand(0), env);
    auto b = evalIndex(d->getOperand(1), env);
    if (!a || !b)
      return std::nullopt;
    if (isa<arith::AddIOp>(d))
      return *a + *b;
    if (isa<arith::SubIOp>(d))
      return *a - *b;
    if (isa<arith::MulIOp>(d))
      return *a * *b;
    if (*b == 0)
      return std::nullopt;
    if (isa<arith::DivSIOp, arith::DivUIOp>(d))
      return *a / *b;
    return *a % *b;
  }
  if (isa<arith::MinSIOp, arith::MaxSIOp, arith::MinUIOp, arith::MaxUIOp>(d)) {
    auto a = evalIndex(d->getOperand(0), env);
    auto b = evalIndex(d->getOperand(1), env);
    if (!a || !b)
      return std::nullopt;
    // (unsigned: both taken as unsigned)
    if (isa<arith::MinUIOp, arith::MaxUIOp>(d) && (*a < 0 || *b < 0))
      return std::nullopt;
    return isa<arith::MinSIOp, arith::MinUIOp>(d) ? std::min(*a, *b)
                                                  : std::max(*a, *b);
  }
  return std::nullopt;
}

/// Whether a tile takes the then-branch of an affine.if on its ids.
std::optional<bool> takesThen(affine::AffineIfOp op, const Env &env) {
  IntegerSet set = op.getIntegerSet();
  SmallVector<int64_t> vals;
  for (Value o : op.getOperands()) {
    auto x = evalIndex(o, env);
    if (!x)
      return std::nullopt;
    vals.push_back(*x);
  }
  ArrayRef<int64_t> dims = ArrayRef(vals).take_front(set.getNumDims());
  ArrayRef<int64_t> syms = ArrayRef(vals).drop_front(set.getNumDims());
  for (unsigned i = 0; i < set.getNumConstraints(); ++i) {
    auto x = evalExpr(set.getConstraint(i), dims, syms);
    if (!x)
      return std::nullopt;
    if (set.isEq(i) ? *x != 0 : *x < 0)
      return false;
  }
  return true;
}

/// `v` as an affine function of the given induction variables.
std::optional<Lin> linearize(Value v, const llvm::SmallPtrSetImpl<Value> &ivs,
                             const Env *env = nullptr) {
  Lin r;
  if (env)
    if (auto it = env->find(v); it != env->end()) {
      r.base = it->second;
      return r;
    }
  if (auto c = constIndex(v)) {
    r.base = *c;
    return r;
  }
  if (ivs.contains(v)) {
    r.coef[v] = 1;
    return r;
  }
  if (Operation *d = v.getDefiningOp()) {
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(d))
      return linearize(d->getOperand(0), ivs, env);
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(d)) {
      auto a = linearize(d->getOperand(0), ivs, env);
      auto b = linearize(d->getOperand(1), ivs, env);
      if (!a || !b)
        return std::nullopt;
      if (isa<arith::MulIOp>(d)) {
        // Affine only if one side is a constant.
        if (!b->coef.empty())
          std::swap(a, b);
        if (!b->coef.empty())
          return std::nullopt;
        a->base *= b->base;
        for (auto &[iv, c] : a->coef)
          c *= b->base;
        return a;
      }
      int64_t sign = isa<arith::SubIOp>(d) ? -1 : 1;
      a->base += sign * b->base;
      for (auto &[iv, c] : b->coef)
        a->coef[iv] += sign * c;
      return a;
    }
  }
  auto apply = v.getDefiningOp<affine::AffineApplyOp>();
  if (!apply || apply.getAffineMap().getNumResults() != 1)
    return std::nullopt;
  AffineMap map = apply.getAffineMap();
  SmallVector<Lin> ins;
  for (Value o : apply.getMapOperands()) {
    auto l = linearize(o, ivs, env);
    if (!l)
      return std::nullopt;
    ins.push_back(*l);
  }
  unsigned n = ins.size(), nd = map.getNumDims();
  // Division and remainder of a varying operand are not linear.
  bool divMod = false;
  map.getResult(0).walk([&](AffineExpr e) {
    if (e.getKind() == AffineExprKind::Mod ||
        e.getKind() == AffineExprKind::FloorDiv ||
        e.getKind() == AffineExprKind::CeilDiv)
      divMod = true;
  });
  auto eval = [&](ArrayRef<int64_t> pt) {
    return evalExpr(map.getResult(0), pt.take_front(nd), pt.drop_front(nd));
  };
  if (divMod &&
      llvm::any_of(ins, [](const Lin &l) { return !l.coef.empty(); })) {
    // Over the values the loops' ivs take, it may still be linear: checked
    // at every point of their (small) iteration space.
    SmallVector<Value> vars;
    SmallVector<std::array<int64_t, 3>> dom; // lb, step, trips
    int64_t points = 1;
    for (const Lin &l : ins)
      for (auto &[iv, c] : l.coef) {
        if (llvm::is_contained(vars, iv))
          continue;
        auto arg = dyn_cast<BlockArgument>(iv);
        auto f = arg ? dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp())
                     : scf::ForOp();
        if (!f || f.getInductionVar() != iv)
          return std::nullopt;
        auto lb = constIndex(f.getLowerBound()),
             ub = constIndex(f.getUpperBound()), st = constIndex(f.getStep());
        if (!lb || !ub || !st || *st <= 0 || *ub <= *lb)
          return std::nullopt;
        int64_t trips = (*ub - *lb + *st - 1) / *st;
        points *= trips;
        if (points > (1 << 16))
          return std::nullopt;
        vars.push_back(iv);
        dom.push_back({*lb, *st, trips});
      }
    // The map at the ivs' values `at`.
    auto evalAt = [&](ArrayRef<int64_t> at) -> std::optional<int64_t> {
      SmallVector<int64_t> pt;
      for (const Lin &l : ins) {
        int64_t x = l.base;
        for (auto &[iv, c] : l.coef)
          x += c * at[llvm::find(vars, iv) - vars.begin()];
        pt.push_back(x);
      }
      return eval(pt);
    };
    SmallVector<int64_t> at;
    for (auto &d : dom)
      at.push_back(d[0]);
    auto f0 = evalAt(at);
    if (!f0)
      return std::nullopt;
    SmallVector<int64_t> coef(vars.size());
    for (unsigned i = 0; i < vars.size(); ++i) {
      if (dom[i][2] < 2)
        continue;
      SmallVector<int64_t> p(at);
      p[i] += dom[i][1];
      auto f = evalAt(p);
      if (!f || (*f - *f0) % dom[i][1])
        return std::nullopt;
      coef[i] = (*f - *f0) / dom[i][1];
    }
    SmallVector<int64_t> k(vars.size(), 0);
    while (true) {
      SmallVector<int64_t> p;
      int64_t expect = *f0;
      for (unsigned i = 0; i < vars.size(); ++i) {
        p.push_back(dom[i][0] + k[i] * dom[i][1]);
        expect += coef[i] * k[i] * dom[i][1];
      }
      auto f = evalAt(p);
      if (!f || *f != expect)
        return std::nullopt;
      int i = (int)vars.size() - 1;
      while (i >= 0 && ++k[i] == dom[i][2])
        k[i--] = 0;
      if (i < 0)
        break;
    }
    r.base = *f0;
    for (unsigned i = 0; i < vars.size(); ++i) {
      r.base -= coef[i] * dom[i][0];
      if (coef[i])
        r.coef[vars[i]] = coef[i];
    }
    return r;
  }
  SmallVector<int64_t> pt(n, 0);
  auto f0 = eval(pt);
  if (!f0)
    return std::nullopt;
  SmallVector<int64_t> a(n);
  for (unsigned i = 0; i < n; ++i) {
    pt.assign(n, 0);
    pt[i] = 1;
    auto f = eval(pt);
    if (!f)
      return std::nullopt;
    a[i] = *f - *f0;
  }
  // Linear in its operands: check at points off the axes.
  for (int64_t probe : {3, 7}) {
    pt.assign(n, probe);
    auto f = eval(pt);
    int64_t expect = *f0;
    for (unsigned i = 0; i < n; ++i)
      expect += a[i] * probe;
    if (!f || *f != expect)
      return std::nullopt;
  }
  r.base = *f0;
  for (unsigned i = 0; i < n; ++i) {
    r.base += a[i] * ins[i].base;
    for (auto &[iv, c] : ins[i].coef)
      r.coef[iv] += a[i] * c;
  }
  return r;
}

/// Row-major strides of a static memref, in elements.
std::optional<SmallVector<int64_t>> rowMajorStrides(MemRefType t) {
  if (!t.hasStaticShape())
    return std::nullopt;
  SmallVector<int64_t> s(t.getRank(), 1);
  for (int i = t.getRank() - 2; i >= 0; --i)
    s[i] = s[i + 1] * t.getDimSize(i + 1);
  return s;
}

/// Drop size-1 dimensions and merge a dimension into the one inside it where
/// they form one contiguous run.
SmallVector<Dim> simplify(ArrayRef<Dim> dims) {
  SmallVector<Dim> out;
  for (Dim d : dims)
    if (d.size != 1)
      out.push_back(d);
  bool changed = true;
  while (changed) {
    changed = false;
    for (unsigned i = 0; i + 1 < out.size(); ++i) {
      if (out[i].stride == out[i + 1].stride * out[i + 1].size) {
        out[i + 1].size *= out[i].size;
        out.erase(out.begin() + i);
        changed = true;
        break;
      }
    }
  }
  return out;
}

/// An access pattern over a buffer as a BD: offset, length and dims (empty
/// for the whole buffer, contiguous). Offsets may depend on tile ids in `env`.
struct Pattern {
  int64_t offset = 0;
  int64_t len = 0;
  SmallVector<Dim> dims;
  /// Per dim, elements of padding before and after (memtile sends only);
  /// empty for none.
  SmallVector<std::pair<int64_t, int64_t>> pads;
  bool operator==(const Pattern &o) const {
    return offset == o.offset && len == o.len && pads == o.pads &&
           llvm::equal(dims, o.dims, [](const Dim &x, const Dim &y) {
             return x.size == y.size && x.stride == y.stride;
           });
  }
};

std::optional<Pattern> bdPattern(air::ChannelInterface op, const Env &env) {
  auto mt = cast<MemRefType>(op.getMemref().getType());
  Pattern p;
  if (op.getMixedSizes().empty()) {
    p.len = mt.getNumElements();
    return p;
  }
  p.len = 1;
  SmallVector<Dim> dims;
  // Offsets align with the innermost dims (missing outer ones are 0).
  SmallVector<OpFoldResult> offs = op.getMixedOffsets();
  auto sizes = op.getMixedSizes();
  if (offs.size() > sizes.size() || sizes.size() != op.getMixedStrides().size())
    return std::nullopt;
  offs.insert(offs.begin(), sizes.size() - offs.size(),
              OpFoldResult(Builder(op.getContext()).getIndexAttr(0)));
  // A stride-0 outermost dim (a repeat) is dropped, as air-to-aie does.
  auto strides = op.getMixedStrides();
  unsigned first = 0;
  if (sizes.size() > 1 && getConstantIntValue(strides[0]) == 0)
    first = 1;
  for (auto [o, s, st] : llvm::zip(ArrayRef(offs).drop_front(first),
                                   ArrayRef(sizes).drop_front(first),
                                   ArrayRef(strides).drop_front(first))) {
    auto cs = getConstantIntValue(s), cst = getConstantIntValue(st);
    if (!cs || !cst)
      return std::nullopt;
    std::optional<int64_t> ov = getConstantIntValue(o);
    if (!ov)
      ov = evalIndex(cast<Value>(o), env);
    if (!ov)
      return std::nullopt;
    p.offset += *ov * *cst;
    p.len *= *cs;
    dims.push_back({*cs, *cst});
  }
  // Padding: the dims stay as written, each sent with its padding.
  auto before = op->getAttrOfType<DenseI32ArrayAttr>("pad_before");
  auto after = op->getAttrOfType<DenseI32ArrayAttr>("pad_after");
  if (before || after) {
    if (!before || !after || before.size() != (int64_t)sizes.size() ||
        after.size() != (int64_t)sizes.size())
      return std::nullopt;
    p.len = 1;
    for (auto [i, d] : llvm::enumerate(dims)) {
      int64_t pb = before[first + i], pa = after[first + i];
      // A dim of one element and no padding changes nothing.
      if (d.size == 1 && pb == 0 && pa == 0)
        continue;
      p.dims.push_back(d);
      p.pads.push_back({pb, pa});
      p.len *= d.size + pb + pa;
    }
    return p;
  }
  p.dims = simplify(dims);
  // A single contiguous run needs no dims.
  if (p.dims.size() == 1 && p.dims[0].stride == 1) {
    p.dims.clear();
    return p;
  }
  // A dim's size fits the BD's wrap field: a larger one splits into two.
  constexpr int64_t lim = 1023;
  for (int i = (int)p.dims.size() - 1; i >= 0; --i) {
    if (p.dims[i].size <= lim)
      continue;
    int64_t f = lim;
    while (f > 1 && p.dims[i].size % f)
      --f;
    if (f <= 1)
      return std::nullopt;
    Dim o{p.dims[i].size / f, p.dims[i].stride * f};
    p.dims[i].size = f;
    p.dims.insert(p.dims.begin() + i, o);
    ++i;
  }
  return p;
}

/// Whether `p` touches only elements [0, n).
bool within(const Pattern &p, int64_t n) {
  int64_t lo = p.offset, hi = p.offset;
  if (p.dims.empty())
    hi += p.len - 1;
  for (Dim d : p.dims)
    (d.stride < 0 ? lo : hi) += (d.size - 1) * d.stride;
  return lo >= 0 && hi < n;
}

/// A tile BD dim of stride 0 repeats data; air-to-aie drops such a dim, so
/// these patterns stay on that path until their meaning is settled.
bool hasZeroStride(const Pattern &p) {
  return llvm::any_of(p.dims,
                      [](Dim d) { return d.size > 1 && d.stride == 0; });
}

/// A subchannel: a channel and an index into its bundle.
struct Sub {
  StringRef ch;
  SmallVector<int64_t, 2> idx;
  /// The segment instance, for a channel private to each instance.
  int inst = -1;
  /// A sender of a packet channel that several places send on: which.
  std::string from;
  std::string key() const {
    std::string k = ch.str();
    for (int64_t i : idx)
      k += "_" + std::to_string(i);
    if (inst >= 0)
      k += "#" + std::to_string(inst);
    if (!from.empty())
      k += "." + from;
    return k;
  }
};

/// A function the module defines for cores to call: one with a body that
/// launches nothing and moves no data, called from a herd or from another
/// such function, which a core's call clones into the device.
bool isCoreFunc(func::FuncOp f, llvm::SmallPtrSetImpl<Operation *> &seen) {
  if (f.isExternal() || !seen.insert(f).second)
    return false;
  if (f.walk([](Operation *op) {
         return isa<air::HierarchyInterface, air::ChannelInterface,
                    air::DmaMemcpyNdOp>(op)
                    ? WalkResult::interrupt()
                    : WalkResult::advance();
       }).wasInterrupted())
    return false;
  auto module = f->getParentOfType<ModuleOp>();
  auto uses = SymbolTable::getSymbolUses(f, module);
  return uses && llvm::any_of(*uses, [&](const SymbolTable::SymbolUse &u) {
           Operation *user = u.getUser();
           if (user->getParentOfType<air::HerdOp>())
             return true;
           auto caller = user->getParentOfType<func::FuncOp>();
           return caller && caller != f && isCoreFunc(caller, seen);
         });
}
bool isCoreFunc(func::FuncOp f) {
  llvm::SmallPtrSet<Operation *, 4> seen;
  return isCoreFunc(f, seen);
}

/// The constructs a module uses, for reporting coverage.
std::string census(ModuleOp module) {
  std::set<std::string> f;
  unsigned funcs = 0, launches = 0;
  for (auto fn : module.getOps<func::FuncOp>())
    if (!fn.isExternal() && !isCoreFunc(fn))
      ++funcs;
  if (funcs > 1)
    f.insert("multi-func");
  for (auto ch : module.getOps<air::ChannelOp>())
    if (ch->hasAttr("broadcast_shape"))
      f.insert("broadcast");
  module.walk([&](Operation *op) {
    if (isa<air::LaunchOp>(op))
      ++launches;
    if (auto s = dyn_cast<air::SegmentOp>(op)) {
      for (Operation &o : s.getBody().front())
        if (isa<scf::ForOp>(o))
          f.insert("segment-loop");
      if (!s.getSizeOperands().empty())
        f.insert("segment-unroll");
    }
    if (auto h = dyn_cast<air::HerdOp>(op)) {
      auto sz = h.getSizeOperands();
      if (constIndex(sz[0]) != 1 || constIndex(sz[1]) != 1)
        f.insert("multi-tile-herd");
      if (h->hasAttr("link_with"))
        f.insert("kernel-object");
      if (!h.getKernelOperands().empty())
        f.insert("herd-operands");
    }
    if (isa<scf::ParallelOp>(op) && op->getParentOfType<air::LaunchOp>() &&
        !op->getParentOfType<air::SegmentOp>())
      f.insert("launch-parallel");
    if (isa<affine::AffineIfOp>(op) && op->getParentOfType<air::HerdOp>())
      f.insert("herd-affine-if");
    if (isa<scf::IfOp, scf::IndexSwitchOp>(op))
      f.insert("scf-if/switch");
    if (isa<air::ChannelInterface>(op)) {
      if (op->hasAttr("packet_id") || op->hasAttr("packet_ids"))
        f.insert("packet");
      if (op->hasAttr("pad_before") || op->hasAttr("pad_after"))
        f.insert("padding");
    }
    if (op->hasAttr("air.refeed") || op->hasAttr("air.refeed_count") ||
        op->getName().getStringRef().contains("issue"))
      f.insert("refeed/issue");
    if (isa<arith::IndexCastOp, arith::MulIOp, arith::CmpIOp>(op) &&
        op->getParentOfType<air::LaunchOp>() &&
        !op->getParentOfType<air::SegmentOp>())
      f.insert("launch-arith");
  });
  if (launches > 1)
    f.insert("multi-launch");
  std::string r;
  for (auto &x : f)
    r += (r.empty() ? "" : ",") + x;
  return r;
}

// ---------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------

/// A shim task: a BD over host memory and how many times it runs.
/// The element runs [begin, end) a pattern of `dims` from `offset` touches,
/// sorted and merged; false when they number more than `cap`.
static bool elementRuns(int64_t offset, ArrayRef<Dim> dims, int64_t cap,
                        SmallVectorImpl<std::pair<int64_t, int64_t>> &out) {
  SmallVector<Dim> ds(dims);
  // The largest unit-stride dim is the run; the others give its starts.
  int64_t len = 1;
  auto unit = llvm::find_if(ds, [](Dim d) { return d.stride == 1; });
  for (auto it = unit; it != ds.end(); ++it)
    if (it->stride == 1 && it->size > unit->size)
      unit = it;
  if (unit != ds.end()) {
    len = unit->size;
    ds.erase(unit);
  }
  int64_t n = 1;
  for (Dim d : ds)
    if (d.size > 1 && (n *= d.size) > cap)
      return false;
  out.clear();
  out.push_back({offset, offset + len});
  for (Dim d : ds) {
    size_t m = out.size();
    for (int64_t i = 1; i < d.size; ++i)
      for (size_t j = 0; j < m; ++j)
        out.push_back(
            {out[j].first + i * d.stride, out[j].second + i * d.stride});
  }
  llvm::sort(out);
  size_t k = 0;
  for (auto r : out) {
    if (k && r.first <= out[k - 1].second)
      out[k - 1].second = std::max(out[k - 1].second, r.second);
    else
      out[k++] = r;
  }
  out.resize(k);
  return true;
}

/// Whether two sorted, merged lists of runs share an element.
static bool runsMeet(ArrayRef<std::pair<int64_t, int64_t>> a,
                     ArrayRef<std::pair<int64_t, int64_t>> b) {
  for (size_t i = 0, j = 0; i < a.size() && j < b.size();) {
    if (a[i].first < b[j].second && b[j].first < a[i].second)
      return true;
    (a[i].second <= b[j].second ? i : j)++;
  }
  return false;
}

struct ShimTask {
  std::string sub;
  bool isPut; // the host sends (MM2S)
  unsigned argIndex;
  int64_t offset;
  SmallVector<Dim> bdDims;      // at most 3, outermost first
  std::optional<Dim> iteration; // T17
  int64_t repeat = 0;           // runs - 1
  int64_t firstIteration = 0;   // launch iteration it starts at
  Operation *op = nullptr;      // the host channel op
  /// A run length known only at run time (elements): the BD is that one
  /// contiguous run. The value, with the ids `dynEnv` fixes.
  Value dynLen;
  Env dynEnv;
  /// Run-time terms of the offset (with `dynEnv`), each times its stride; in
  /// ELF output instead a scratchpad parameter the host sets to
  /// `offScale` times argument `offArg`.
  SmallVector<std::pair<Value, int64_t>> dynOff;
  int64_t offArg = -1, offScale = 0;
  /// `dynLen` counts blocks of this many elements; in ELF output the length
  /// is `lenBase` plus `lenUnit` times argument `lenArg`.
  int64_t dynUnit = 1, lenArg = -1, lenUnit = 0, lenBase = 0;
  /// A run-time count of the outermost dim, which is not contiguous with the
  /// rest: the task's iteration, run `dynRep` times (at most its size); in
  /// ELF output a parameter the host sets to `repScale` times argument
  /// `repArg` plus `repAddend`, less one.
  Value dynRep;
  int64_t repArg = -1, repScale = 0, repAddend = 0;
  /// A run-time length's outer dim, the BD's iteration; and the bound the
  /// host keeps the length within (argument, scale, addend, most).
  std::optional<Dim> runIter;
  SmallVector<int64_t> lenBound;
  /// Drains (by task index) to wait for before this task starts: they write
  /// host memory it reads.
  SmallVector<unsigned> after;
  /// A transfer a core starts (air.channel.issue): the issue id. The host
  /// writes its BD, pinned to `bdId`, and arms the core; the core patches the
  /// address and queues it `starts` times a run (none: once; 0: a number
  /// the host does not know).
  int64_t issueId = -1;
  int bdId = -1;
  std::optional<int64_t> starts;
  /// Started by the host with a length it knows at run time (see
  /// Model::HostIssue).
  bool hostIssued = false;
  /// A stand-in for a transfer of a run that does not make it: its shim
  /// channel is allocated, but it moves nothing.
  bool phantom = false;
  /// In the launch's loop of a run-time number of trips (Model::hostLoop):
  /// one trip's task, which the sequence's loop starts every trip.
  bool inHostLoop = false;
  /// The lowest and highest element offsets the task touches.
  std::pair<int64_t, int64_t> extent(bool lessDyn = false) const {
    int64_t lo = offset, hi = offset;
    SmallVector<Dim> ds(bdDims);
    if (iteration)
      ds.push_back(*iteration);
    for (Dim d : ds)
      (d.stride < 0 ? lo : hi) += (d.size - 1) * d.stride;
    if (dynLen || dynRep)
      hi = std::numeric_limits<int64_t>::max();
    if ((!dynOff.empty() && !lessDyn) || offArg >= 0)
      return {std::numeric_limits<int64_t>::min(),
              std::numeric_limits<int64_t>::max()};
    return {lo, hi};
  }
  /// Whether the two tasks' run-time offset terms are the same (each value
  /// times its stride, in any order): that part of their offsets cancels.
  bool sameDynOff(const ShimTask &o) const {
    if (dynOff.empty() || dynOff.size() != o.dynOff.size())
      return false;
    auto key = [](const std::pair<Value, int64_t> &x) {
      return std::make_pair(x.first.getAsOpaquePointer(), x.second);
    };
    SmallVector<std::pair<const void *, int64_t>> a, b;
    for (auto &x : dynOff)
      a.push_back(key(x));
    for (auto &x : o.dynOff)
      b.push_back(key(x));
    llvm::sort(a);
    llvm::sort(b);
    return a == b;
  }
  /// The element runs [begin, end) the task touches, sorted and merged; false
  /// when they are not known at compile time or number more than `cap`. With
  /// `lessOffArg`, the runs less the run-time offset the host sets.
  bool runs(SmallVectorImpl<std::pair<int64_t, int64_t>> &out, int64_t cap,
            bool lessOffArg = false, bool lessDyn = false) const {
    if (dynLen || dynRep || (!dynOff.empty() && !lessDyn) ||
        (offArg >= 0 && !lessOffArg))
      return false;
    SmallVector<Dim> ds(bdDims);
    if (iteration)
      ds.push_back(*iteration);
    return elementRuns(offset, ds, cap, out);
  }
  /// Whether the two tasks may touch a common element.
  bool mayOverlap(const ShimTask &o) const {
    // Both offset by the same run-time parameter (the K and the V row of one
    // position, say): that part cancels.
    bool sameOffArg =
        offArg >= 0 && offArg == o.offArg && offScale == o.offScale;
    // (likewise the same run-time terms the sequence adds)
    bool sameDyn = sameDynOff(o);
    if (!sameOffArg) {
      auto [lo, hi] = extent(sameDyn);
      auto [olo, ohi] = o.extent(sameDyn);
      if (hi < olo || ohi < lo)
        return false;
    }
    // Interleaved patterns (rows of one matrix each, say) share an extent
    // without sharing an element.
    constexpr int64_t cap = 1 << 16;
    SmallVector<std::pair<int64_t, int64_t>> a, b;
    if (!runs(a, cap, sameOffArg, sameDyn) ||
        !o.runs(b, cap, sameOffArg, sameDyn))
      return true;
    return runsMeet(a, b);
  }
};

/// A memtile buffer and the ops on it, in program order.
struct L2Buf {
  memref::AllocOp alloc;
  /// Per round of use: fills, then drains.
  int fills = 0, drains = 0;
  /// Several fills (drains) on more than one channel: each gets its own lock
  /// pair, as a counting lock would let one channel take another's turn.
  bool fillPairs = false, drainPairs = false;
  /// With pairs: the subchannels of that side, and the transfers each makes
  /// a round. Each has a counting pair: its transfers run in order on its
  /// channel.
  SmallVector<std::pair<std::string, int>> pairs;
  unsigned pairOf(StringRef sub) const {
    for (auto [i, p] : llvm::enumerate(pairs))
      if (p.first == sub)
        return i;
    return 0;
  }
  /// Several fills and several sends (or one send repeated by
  /// air.refeed_count): a chain of locks, fill k passing the buffer on to
  /// fill k + 1 and the last to the sends.
  bool chain = false;
  /// One fill and one send on each of several channels: a chain of locks,
  /// the fill passing the buffer to send 0, send k to send k + 1 and the
  /// last back to the fill. One BD each, the sends in turn.
  bool drainChain = false;
  /// A fill and a send a round, the rounds taking turns on several channels
  /// over parts of the buffer no other round of a turn touches: per place in
  /// the turn, a lock pair of its own (as air-to-aie's). Their number.
  unsigned turns = 0;
  /// Filled and never sent (a sink): each filling subchannel runs on a lock
  /// of its own that its BD takes and gives back; their number.
  bool sink = false;
  unsigned sinkSubs = 0;
  /// Used in phases that do not repeat within a run (fills, then drains,
  /// then fills again ...): per phase, its transfers. Each phase waits on a
  /// lock the one before it releases; the last releases the first's.
  SmallVector<int> phases;
  /// Filled once a round and sent a different number of times each round,
  /// on one channel each way (as air-to-aie's air::getFillLockCounts): the
  /// (previous fill's sends, own sends) of each fill, distinct pairs once;
  /// a fill's op has its pair's index (fillPairOf, per fill in program
  /// order). A fill takes the previous fill's sends from the producer lock
  /// and gives its own to the consumer lock; a send takes one and gives one
  /// back.
  std::vector<std::pair<int, int>> fillReads;
  std::vector<int> fillPairOf;
  int mem = -1; // memtile column
};

/// The memtile end of a stream: its ops in program order.
/// One BD of a memtile end: its buffer, access pattern, and which fill (or
/// drain) of the buffer's round it is.
struct L2Op {
  unsigned first;
  Pattern second;
  int k = 0;
  /// Its place in the buffer's fills and drains of a run.
  int pos = 0;
  /// In a segment loop of a run-time trip count (expanded to two trips):
  /// that loop and the trip; and the host chain issue of its transfer.
  Operation *dyn = nullptr;
  int trip = -1;
  int64_t hostChain = -1;
  /// A host chain's first fill of a buffer that holds back what the run-time
  /// loop's first trip takes beyond the trips after it (see L2End::hostChain).
  bool eqAcquire = false;
};

struct L2End {
  std::string sub;
  bool fill;
  Operation *first = nullptr; // its first op
  /// One period of its BDs.
  SmallVector<L2Op> ops;
  int mem = -1, ch = -1;
  /// A send a core starts (air.channel.issue): its issue id. Its BD is a
  /// descriptor the runtime sequence writes and the core patches and queues.
  int64_t issued = -1;
  /// A run of BDs with no short period, as runs of repeated units: `ops`
  /// is the units one after another, and per unit its length and repeats.
  /// The channel runs them as finite tasks, once per load of the device; a
  /// full ELF reloads it after each run (see Lowering::reset).
  SmallVector<std::pair<unsigned, int64_t>> tasks;
  /// A host chain (air.host_chain): the sequence starts its tasks every
  /// dispatch; per task, the segment loop whose run-time trip count repeats
  /// it (null: `tasks`' count).
  bool hostChain = false;
  SmallVector<Operation *> taskLoops;
};

/// A core and what its body does on each subchannel.
struct Core {
  unsigned herd; // index into Model::herds
  int64_t tx, ty, col, row;
  Env env;
  /// Rings by subchannel key.
  llvm::MapVector<StringRef, unsigned> ringIdx;
  /// Buffers of blocks of a branch on data that share another block's
  /// buffer (only one block runs): buffer to the one it shares.
  llvm::DenseMap<Operation *, Operation *> l1Alias;
  /// The allocs of the herd's own L1 operands its rings use: the operand.
  llvm::DenseMap<Operation *, Value> argOf;
};

struct Ring {
  unsigned core;
  std::string sub;
  bool fill;
  SmallVector<air::ChannelInterface> ops;
  /// Per op, its buffer. The buffers repeat with period `slots`: op i uses
  /// slot i % slots.
  SmallVector<memref::AllocOp> bufs;
  unsigned slots = 0;
  SmallVector<Pattern> pats; // drains: the put's pattern
  /// The ops (indices) whose transfers the DMA makes in turn: all of them,
  /// but for one block of each branch on data.
  SmallVector<unsigned> bdOps;
  /// The first `period` of them are the DMA's BDs, repeated.
  unsigned period = 0;
  /// A lock pair per slot instead of one counting pair: the core takes the
  /// slots in another order than the DMA frees them.
  bool perSlot = false;
  /// Set when the slots have a lock pair each only because the core frees
  /// them in another order than it takes them: per op, the position in its
  /// block where the core frees (fill) or takes (drain) its slot.
  bool outOfOrder = false;
  SmallVector<int> edges;
  /// A fill ring whose gets a loop picks by its index (a line buffer: each
  /// slot refilled in turn, read over several turns): the DMA takes the
  /// slots in turn, one fill ahead of the core at most, and the core frees
  /// a slot's credit as it takes the next fill.
  bool lineBuffer = false;
  /// A drain's slot written before the loop its sends are in: per such
  /// loop, the first op before it that uses the slot. The core takes the
  /// slot there and gives it back at the loop, whose sends each take it.
  llvm::MapVector<Operation *, Operation *> preLoop;
  /// The ops the DMA follows all in one block, and which.
  bool oneBlock = true;
  Block *bdBlock = nullptr;
  /// A packet drain ring sharing the DMA channel of another (index): the
  /// channel sends both rings' BDs in program order.
  int mergedInto = -1;
  /// The slot op i uses.
  unsigned slotOf(unsigned i) const {
    return llvm::find(slotBufs, bufs[i]) - slotBufs.begin();
  }
  /// The slots' buffers, in order of first use.
  SmallVector<memref::AllocOp> slotBufs;
  /// Drains: per op, the times its put sends the slot (air.refeed_count).
  SmallVector<int> times;
  int maxTimes = 1;
  /// Per op, where the core's other lock operation goes: for a fill, the op
  /// after which the slot is released; for a drain, the op before which it
  /// is acquired. Ops of the flattened block the ring runs in.
  SmallVector<Operation *> anchors;
  int ch = -1;
  /// A relay: the fill ring whose slots this drain ring sends on, the core
  /// using them for nothing else. The core hands each slot over (taking the
  /// fill's lock, giving the drain's); the drain frees it for the fill.
  int relayOf = -1;
  /// Fill rings taking turns on one buffer (one fills, the core uses it,
  /// the other fills, ...): the other ring. The core frees the buffer to the
  /// other ring's DMA; the ring that fills first starts with it free.
  int chainNext = -1;
  bool chainFirst = false;
  /// A fill ring some of whose slots a drain ring relays (the rest the core
  /// frees): those slots.
  SmallVector<memref::AllocOp> relayedBufs;
  bool relayed = false; // a fill ring a drain ring relays
};

/// Where a stream end is: a tile and a DMA channel on it.
struct Port {
  int col = -1, row = -1, ch = -1;
  /// A core's stream port rather than a DMA channel.
  bool core = false;
  bool valid() const { return ch >= 0; }
};

struct Model {
  func::FuncOp func;
  air::LaunchOp launch;
  air::SegmentOp segment;
  /// Or, with no segment, the one herd of the launch.
  air::HerdOp loneHerd;
  /// Per instance of an unrolled segment, its ids and sizes. Instance i
  /// runs in its own window of columns, starting at column i * instCols.
  SmallVector<Env> segEnvs;
  int64_t instCols = 0;
  struct Herd {
    air::HerdOp op;
    unsigned inst = 0;
    /// Runs per launch run: the trips of a segment loop it is in.
    int64_t reps = 1;
    int64_t cols = 1, rows = 1, col = 0, row = 0;
    /// Index-typed herd arguments, with their values.
    SmallVector<std::pair<Value, int64_t>> args;
    /// Herd arguments passed at run time instead: each core reads them from
    /// a buffer the runtime sequence writes, after a lock it sets.
    SmallVector<Value> rtp;
    /// Per run-time argument, the scratchpad parameter it is read from
    /// instead, and the function argument the host writes it from; or no
    /// name.
    SmallVector<std::pair<std::string, int64_t>> param;
    /// L1 buffers from outside the herd: argument and operand.
    SmallVector<std::pair<Value, Value>> l1;
  };
  std::vector<Herd> herds;
  SmallVector<int64_t> launchSizes;
  /// A loop of the launch body whose trip count is known only at run time:
  /// the sequence keeps it, and the transfers in it go in every trip.
  scf::ForOp hostLoop;
  SmallVector<L2Buf> l2bufs;
  /// By direction and subchannel ("r:" or "s:" and its key; stable).
  llvm::MapVector<StringRef, L2End> l2ends;
  std::deque<std::string> keys; // storage for keys
  SmallVector<Core> cores;
  std::vector<Ring> rings;
  std::vector<ShimTask> tasks;
  /// Ends of packet streams whose BDs carry a packet id: the id.
  llvm::StringMap<int> pktId;
  /// Both ends of every packet stream.
  llvm::StringSet<> packetEnds;
  /// Per receiver of a packet stream: the ids of the flows to it, and
  /// whether they keep the packet header in the data.
  llvm::StringMap<SmallVector<int>> flowIds;
  llvm::StringSet<> keepHeader;
  /// Streams: sender subchannel to its receivers.
  llvm::MapVector<StringRef, SmallVector<StringRef>> streams;
  /// A sender one of several on a packet channel: the key they share.
  llvm::StringMap<StringRef> baseOf;
  llvm::StringMap<Port> src, dst; // the DMA port of each end
  /// A core's end of an npu_core_stream channel: its stream port, per core
  /// and stream op.
  llvm::DenseMap<std::pair<unsigned, Operation *>, int> streamPort;
  llvm::StringMap<std::string> shimAlloc;
  /// Cascade streams, core to core: sender and receiver core per subchannel,
  /// and each cascade op's run over its buffer (per core).
  /// A cascade subchannel: the cores that put on it and get from it, and the
  /// links paired from them (each sender to the receiver next to it).
  struct Cascade {
    SmallVector<int> srcs, dsts;
    SmallVector<std::pair<int, int>> links;
  };
  llvm::MapVector<StringRef, Cascade> cascades;
  llvm::DenseMap<std::pair<unsigned, Operation *>, Pattern> cascadeRun;
  /// The level of each subchannel's sending and receiving ends.
  llvm::MapVector<StringRef, Level> sendLevel, recvLevel;
  /// npu_mmio channels: the constant each sends.
  llvm::StringMap<DenseElementsAttr> mmioData;
  /// Core buffers that start with a constant: the constant.
  llvm::DenseMap<Operation *, DenseElementsAttr> initOf;
  /// Transfers cores start, by issue id: the issues.
  llvm::MapVector<int64_t, SmallVector<air::ChannelIssueOp>> coreIssues;
  /// A core's receive that the core itself starts (air.channel.issue in its
  /// herd): a descriptor of its own on a channel of its own, which the
  /// runtime sequence writes once and the core patches and queues.
  struct L1Issue {
    unsigned core;
    std::string sub;
    int64_t id;
    SmallVector<air::ChannelInterface> ops;
    memref::AllocOp buf;
    Pattern pat;
    /// Per op, the op after which the core frees the buffer: the last of
    /// its block.
    SmallVector<Operation *> anchors;
    int ch = -1;
  };
  std::vector<L1Issue> l1Issues;
  /// Transfers the host starts with a length it knows at run time (an
  /// air.channel.issue in the segment): `scale * arg + addend` units of at
  /// most `bound`. Their descriptors wait unstarted; a shim MM2S streams
  /// control packets from a table, one entry per length, that set the
  /// length and queue it.
  struct HostIssue {
    air::ChannelIssueOp op;
    int64_t bound;
    unsigned arg;
    int64_t scale, addend;
    Port ctl; // the shim channel streaming its control packets
  };
  llvm::MapVector<int64_t, HostIssue> hostIssues;
  /// Issues of host chains (air.host_chain), by issue id.
  llvm::MapVector<int64_t, air::ChannelIssueOp> hostChainIssues;
  /// L1 buffers cores share that a core's DMA moves: that core.
  llvm::DenseMap<Value, unsigned> sharedDma;
};

// ---------------------------------------------------------------------------
// Analysis
// ---------------------------------------------------------------------------

Level levelOf(Operation *op) {
  if (op->getParentOfType<air::HerdOp>())
    return Level::L1;
  if (op->getParentOfType<air::SegmentOp>())
    return Level::L2;
  return Level::L3;
}

memref::AllocOp allocOf(Value v) {
  if (auto res = dyn_cast<OpResult>(v))
    if (auto e = dyn_cast<air::ExecuteOp>(res.getOwner())) {
      // (an execute may yield several buffers: the one this result is)
      if (res.getResultNumber() > 0)
        return e.getBody()
            .getTerminator()
            ->getOperand(res.getResultNumber() - 1)
            .getDefiningOp<memref::AllocOp>();
      for (Operation &in : e.getBody())
        if (auto a = dyn_cast<memref::AllocOp>(in))
          return a;
    }
  return v.getDefiningOp<memref::AllocOp>();
}

/// The values that are buffer `a`: the alloc's, and the result of the
/// air.execute that yields it, if any -- not the execute's token, which ops
/// wait on without touching the buffer, nor the other buffers it yields.
SmallVector<Value> valuesOf(memref::AllocOp a) {
  SmallVector<Value> vs{a.getResult()};
  if (auto e = dyn_cast<air::ExecuteOp>(a->getParentOp()))
    for (auto [i, y] :
         llvm::enumerate(e.getBody().getTerminator()->getOperands()))
      if (y == a.getResult())
        vs.push_back(e->getResult(i + 1));
  return vs;
}

/// Adds to `vs` the values that view one of its buffers: the results of
/// view-like ops on them, and an air.execute's result for a view its body
/// yields (as air-dependency wraps a memref.view), transitively.
void addViews(SmallVectorImpl<Value> &vs) {
  auto add = [&](Value v) {
    if (!llvm::is_contained(vs, v))
      vs.push_back(v);
  };
  for (unsigned i = 0; i < vs.size(); ++i)
    for (OpOperand &use : vs[i].getUses()) {
      Operation *u = use.getOwner();
      if (isa<ViewLikeOpInterface>(u))
        for (Value v : u->getResults())
          add(v);
      else if (isa<air::ExecuteTerminatorOp>(u) &&
               isa_and_nonnull<ViewLikeOpInterface>(vs[i].getDefiningOp()))
        add(u->getParentOp()->getResult(use.getOperandNumber() + 1));
    }
}

/// The ops of `blk` as tile `env` runs them: an affine.if is replaced by the
/// ops of the branch it takes, followed by the affine.if itself (which then
/// stands for binding its results). Terminators are dropped.
/// The block a branch op runs for tile `env`, when the tile decides it: an
/// affine.if or scf.if on tile ids, or an scf.index_switch. Null when the
/// branch takes a region-less path (an if without else, not taken).
std::optional<Block *> takenBlock(Operation *op, const Env &env) {
  if (auto i = dyn_cast<affine::AffineIfOp>(op)) {
    auto t = takesThen(i, env);
    if (!t)
      return std::nullopt;
    return *t ? i.getThenBlock() : (i.hasElse() ? i.getElseBlock() : nullptr);
  }
  if (auto i = dyn_cast<scf::IfOp>(op)) {
    auto c = evalIndex(i.getCondition(), env);
    if (!c)
      return std::nullopt;
    if (*c)
      return &i.getThenRegion().front();
    return i.getElseRegion().empty() ? nullptr : &i.getElseRegion().front();
  }
  if (auto sw = dyn_cast<scf::IndexSwitchOp>(op)) {
    auto v = evalIndex(sw.getArg(), env);
    if (!v)
      return std::nullopt;
    for (auto [c, r] : llvm::zip(sw.getCases(), sw.getCaseRegions()))
      if (c == *v)
        return &r.front();
    return &sw.getDefaultRegion().front();
  }
  return std::nullopt;
}

/// The ops of `blk` as tile `env` runs them: a branch the tile decides is
/// replaced by the ops of the block it takes, followed by the branch op itself
/// (which then stands for binding its results). A branch on data (scf.if or
/// scf.index_switch) stays. Terminators are dropped.
LogicalResult flatten(Block &blk, const Env &env,
                      SmallVectorImpl<Operation *> &out) {
  for (Operation &op : blk) {
    if (op.hasTrait<OpTrait::IsTerminator>())
      continue;
    if (isa<affine::AffineIfOp, scf::IfOp, scf::IndexSwitchOp>(op)) {
      auto t = takenBlock(&op, env);
      if (!t) {
        if (isa<scf::IfOp, scf::IndexSwitchOp>(op)) {
          out.push_back(&op);
          continue;
        }
        return failure();
      }
      if (*t && failed(flatten(**t, env, out)))
        return failure();
      out.push_back(&op);
      continue;
    }
    out.push_back(&op);
  }
  return success();
}

/// The function argument `v` is, through the hierarchy operands it is tied
/// to and casts of its width: a value fixed for a run and known only then.
/// Null if it is anything else (a loop's induction variable, a computed
/// value).
BlockArgument funcArgOf(Value v) {
  while (true) {
    while (Operation *d = v.getDefiningOp()) {
      if (!isa<arith::IndexCastOp, arith::TruncIOp, arith::ExtUIOp,
               arith::ExtSIOp, arith::BitcastOp>(d))
        return nullptr;
      v = d->getOperand(0);
    }
    auto a = cast<BlockArgument>(v);
    Operation *owner = a.getOwner()->getParentOp();
    if (isa<func::FuncOp>(owner))
      return a;
    auto hier = dyn_cast<air::HierarchyInterface>(owner);
    if (!hier)
      return nullptr;
    v = hier.getTiedKernelOperand(a);
    if (!v)
      return nullptr;
  }
}

/// `v` as `scale * a + addend` of a function argument `a`, through casts,
/// adds and multiplies by values known here, selects on conditions known here
/// and the hierarchy operands it is tied to; null if it is not of that form.
BlockArgument affineInFuncArg(Value v, int64_t &scale, int64_t &addend,
                              const Env &env = Env()) {
  scale = 1;
  addend = 0;
  while (true) {
    if (auto a = dyn_cast<BlockArgument>(v)) {
      Operation *owner = a.getOwner()->getParentOp();
      if (isa<func::FuncOp>(owner))
        return a;
      auto hier = dyn_cast<air::HierarchyInterface>(owner);
      if (!hier || !(v = hier.getTiedKernelOperand(a)))
        return nullptr;
      continue;
    }
    Operation *d = v.getDefiningOp();
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
            arith::ExtUIOp, arith::TruncIOp>(d)) {
      v = d->getOperand(0);
      continue;
    }
    // (a select on a loop's iteration, say: the arm this one takes, as
    // air-to-aie's sequence takes it once its loops unroll)
    if (auto sel = dyn_cast<arith::SelectOp>(d)) {
      auto c = evalIndex(sel.getCondition(), env);
      if (!c)
        return nullptr;
      v = *c ? sel.getTrueValue() : sel.getFalseValue();
      continue;
    }
    if (auto ap = dyn_cast<affine::AffineApplyOp>(d)) {
      // Linear in its one operand not known here.
      Value x;
      for (Value o : ap.getMapOperands())
        if (!evalIndex(o, env)) {
          if (x)
            return nullptr;
          x = o;
        }
      if (!x)
        return nullptr;
      auto at = [&](int64_t k) {
        Env e;
        e[x] = k;
        return evalIndex(ap.getResult(), e);
      };
      auto f0 = at(0), f1 = at(1), f2 = at(2);
      if (!f0 || !f1 || !f2 || *f2 - *f1 != *f1 - *f0)
        return nullptr;
      addend += scale * *f0;
      scale *= *f1 - *f0;
      v = x;
      continue;
    }
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(d)) {
      auto l = evalIndex(d->getOperand(0), env);
      auto r = evalIndex(d->getOperand(1), env);
      if (l.has_value() == r.has_value())
        return nullptr;
      int64_t k = l ? *l : *r;
      Value x = l ? d->getOperand(1) : d->getOperand(0);
      // v is scale * (this op's result) + addend, with x the operand not
      // known here.
      if (isa<arith::MulIOp>(d)) {
        // scale * (x * k) + addend: the addend stays.
        scale *= k;
      } else if (isa<arith::AddIOp>(d) || r) {
        // (x + k) or (x - k)
        addend += isa<arith::AddIOp>(d) ? scale * k : -scale * k;
      } else {
        // (k - x)
        addend += scale * k;
        scale = -scale;
      }
      v = x;
      continue;
    }
    return nullptr;
  }
}

/// The buffers a function allocates and returns (not its arguments, nor
/// views of them), in the order it returns them.
SmallVector<Value> returnedAllocs(func::FuncOp f) {
  SmallVector<Value> rs;
  for (Value v : f.getBody().front().getTerminator()->getOperands()) {
    Value w = v;
    while (auto r = dyn_cast<OpResult>(w)) {
      if (auto e = dyn_cast<air::ExecuteOp>(r.getOwner())) {
        if (r.getResultNumber() == 0)
          break;
        w = e.getBody().getTerminator()->getOperand(r.getResultNumber() - 1);
        continue;
      }
      if (isa<ViewLikeOpInterface>(r.getOwner())) {
        w = r.getOwner()->getOperand(0);
        continue;
      }
      break;
    }
    if (w.getDefiningOp<memref::AllocOp>() && !llvm::is_contained(rs, v))
      rs.push_back(v);
  }
  return rs;
}

/// The runtime sequence's arguments: the function's, then the buffers it
/// allocates and returns.
SmallVector<Type> hostArgTypes(func::FuncOp f) {
  SmallVector<Type> ts(f.getArgumentTypes());
  for (Value v : returnedAllocs(f))
    ts.push_back(v.getType());
  // The table of control packets for host-issued lengths, last.
  if (auto n = f->getAttrOfType<IntegerAttr>("air.ctrl_table_words"))
    ts.push_back(
        MemRefType::get({n.getInt()}, IntegerType::get(f.getContext(), 32)));
  return ts;
}

/// A host buffer: which runtime sequence argument (a function argument, or a
/// buffer the function allocates and returns, after the arguments) and an
/// element offset into it.
struct HostRef {
  unsigned index;
  Type type;
  int64_t offset;
};

/// The host buffer `v` is: an argument, a returned allocation, or a
/// contiguous view of one (casts, static subviews, reinterpret casts and
/// reshapes, maybe through air.execute).
std::optional<HostRef> hostBase(Value v, func::FuncOp f) {
  int64_t off = 0;
  bool absolute = false; // a reinterpret cast fixed the offset from the base
  SmallVector<Value> allocs = returnedAllocs(f);
  while (true) {
    for (auto [i, r] : llvm::enumerate(allocs))
      if (r == v)
        return HostRef{(unsigned)(f.getNumArguments() + i), v.getType(), off};
    if (auto a = dyn_cast<BlockArgument>(v)) {
      if (a.getOwner() != &f.getBody().front())
        return std::nullopt;
      return HostRef{a.getArgNumber(), a.getType(), off};
    }
    Operation *d = v.getDefiningOp();
    if (!d)
      return std::nullopt;
    if (auto e = dyn_cast<air::ExecuteOp>(d)) {
      auto r = cast<OpResult>(v);
      if (r.getResultNumber() == 0)
        return std::nullopt; // the token
      v = e.getBody().getTerminator()->getOperand(r.getResultNumber() - 1);
      continue;
    }
    auto contiguous = [](Type t) {
      auto mt = dyn_cast<MemRefType>(t);
      return mt && memref::isStaticShapeAndContiguousRowMajor(mt);
    };
    if (isa<memref::CastOp, memref::CollapseShapeOp, memref::ExpandShapeOp>(
            d)) {
      if (!contiguous(d->getOperand(0).getType()) || !contiguous(v.getType()))
        return std::nullopt;
      v = d->getOperand(0);
      continue;
    }
    if (auto sv = dyn_cast<memref::SubViewOp>(d)) {
      auto st = dyn_cast<MemRefType>(sv.getSource().getType());
      if (!st || !contiguous(sv.getType()))
        return std::nullopt;
      auto rs = rowMajorStrides(st);
      if (!rs || !memref::isStaticShapeAndContiguousRowMajor(st))
        return std::nullopt;
      for (auto [o, stride] : llvm::zip(sv.getStaticOffsets(), *rs)) {
        if (ShapedType::isDynamic(o))
          return std::nullopt;
        if (!absolute)
          off += o * stride;
      }
      v = sv.getSource();
      continue;
    }
    if (auto rc = dyn_cast<memref::ReinterpretCastOp>(d)) {
      if (!contiguous(rc.getType()) || rc.getStaticOffsets().size() != 1 ||
          ShapedType::isDynamic(rc.getStaticOffsets()[0]))
        return std::nullopt;
      // Its offset counts from the start of the source's allocation.
      if (!absolute)
        off += rc.getStaticOffsets()[0];
      absolute = true;
      v = rc.getSource();
      continue;
    }
    return std::nullopt;
  }
}

/// An op of the function body that only makes a view of a host buffer (or
/// an air.execute of such ops).
bool isHostView(Operation *op) {
  if (isa<memref::SubViewOp, memref::CastOp, memref::ReinterpretCastOp,
          memref::CollapseShapeOp, memref::ExpandShapeOp, memref::AllocOp,
          memref::DeallocOp>(op))
    return true;
  if (auto e = dyn_cast<air::ExecuteOp>(op))
    return llvm::all_of(e.getBody().without_terminator(),
                        [](Operation &in) { return isHostView(&in); });
  return false;
}

/// What a memtile holds.
struct MemUse {
  int64_t bytes = 0;
  unsigned s2mm = 0, mm2s = 0; // channels in use, as bit masks
  unsigned locks = 0;
  llvm::DenseMap<uint32_t, unsigned> bds; // pool -> BDs
};

/// Resources other launches of a shared device already hold.
struct Reserve {
  SmallVector<MemUse> mem;                       // per memtile column
  llvm::DenseMap<std::pair<int, int>, int> shim; // (col, dir) -> channels
  std::map<std::pair<int, int>, int> locks;      // tile -> next lock id
  std::string prefix;                            // for buffer names
  int nextPktId = 0;
  /// Shim MM2S channels packet streams send on, per column.
  std::map<int, SmallVector<int>> packetShim;
};

class Lowering {
public:
  Lowering(ModuleOp module, air::LaunchOp launch, AIE::AIEDevice device,
           bool outputElf, unsigned stackSize, bool emitWhileLoop,
           bool shared = false)
      : module(module), device(device), tm(AIE::getTargetModel(device)),
        outputElf(outputElf), stackSize(stackSize),
        emitWhileLoop(emitWhileLoop), shared(shared) {
    m.launch = launch;
    m.func = launch->getParentOfType<func::FuncOp>();
  }

  /// Build the model; on failure, the reason.
  std::optional<std::string> analyze();
  /// Emit the launch's device; returns its name.
  std::string emit();

private:
  std::optional<std::string> analyzeStructure();
  std::optional<std::string> analyzeL2();
  std::optional<std::string> analyzeCores();
  std::optional<std::string> analyzeShim();
  std::optional<std::string> analyzeStreams();
  std::optional<std::string> place();

  StringRef intern(const std::string &s) {
    m.keys.push_back(s);
    return m.keys.back();
  }
  /// A cascade put (get): the run of the buffer sent (received) in chunks of
  /// the cascade's width, read from (written to) the buffer as vectors.
  void emitCascade(OpBuilder &b, Location loc, air::ChannelInterface op,
                   const Pattern &run, IRMapping &map) {
    Value buf = map.lookupOrDefault(op.getMemref());
    auto mt = cast<MemRefType>(buf.getType());
    Type et = mt.getElementType();
    int64_t chunk = llvm::divideCeil(tm.getAccumulatorCascadeSize(),
                                     mt.getElementTypeBitWidth());
    int64_t n = run.len <= chunk ? run.len : chunk;
    int64_t count = run.len <= chunk ? 1 : run.len / chunk;
    Value flat = buf;
    if (mt.getRank() != 1) {
      ReassociationIndices all;
      for (int64_t i = 0; i < mt.getRank(); ++i)
        all.push_back(i);
      flat = memref::CollapseShapeOp::create(
          b, loc, buf, SmallVector<ReassociationIndices>{all});
    }
    auto vt = VectorType::get({n}, et);
    auto body = [&](OpBuilder &bb, Value at) {
      if (isa<air::ChannelGetOp>(op.getOperation())) {
        Value v = AIE::GetCascadeOp::create(bb, loc, vt);
        vector::TransferWriteOp::create(bb, loc, v, flat, ValueRange{at},
                                        SmallVector<bool>{true});
      } else {
        Value pad = arith::ConstantOp::create(bb, loc, bb.getZeroAttr(et));
        Value v = vector::TransferReadOp::create(
            bb, loc, vt, flat, ValueRange{at}, pad, SmallVector<bool>{true});
        AIE::PutCascadeOp::create(bb, loc, v);
      }
    };
    Value start = arith::ConstantIndexOp::create(b, loc, run.offset);
    if (count == 1) {
      body(b, start);
      return;
    }
    Value c0 = arith::ConstantIndexOp::create(b, loc, 0);
    Value cn = arith::ConstantIndexOp::create(b, loc, count * n);
    Value step = arith::ConstantIndexOp::create(b, loc, n);
    auto f = scf::ForOp::create(b, loc, c0, cn, step);
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(f.getBody());
    Value at = arith::AddIOp::create(b, loc, start, f.getInductionVar());
    body(b, at);
  }
  /// `v` as the runtime sequence computes it: constants, the function's
  /// arguments (mapped in `map`) and integer arithmetic on them, through the
  /// operands of the launch, segment and herd; segment ids from `env`. With
  /// `b` null, only whether it can.
  FailureOr<Value> seqValue(Value v, const Env &env, OpBuilder *b,
                            IRMapping &map) {
    if (Value r = map.lookupOrNull(v))
      return r;
    auto done = [&](Value r) -> Value {
      if (b)
        map.map(v, r);
      return r;
    };
    // (a value known here, whatever computes it)
    if (v.getType().isIntOrIndex())
      if (auto x = evalIndex(v, env)) {
        if (!b)
          return Value();
        return done(arith::ConstantOp::create(
            *b, v.getLoc(), b->getIntegerAttr(v.getType(), *x)));
      }
    if (auto a = dyn_cast<BlockArgument>(v)) {
      Operation *o = a.getOwner()->getParentOp();
      if (o == m.func)
        return b ? FailureOr<Value>(failure()) : FailureOr<Value>(Value());
      // (the host loop's trip index: the sequence loop's, mapped when it is
      // made)
      if (m.hostLoop && a == m.hostLoop.getInductionVar())
        return b ? FailureOr<Value>(failure()) : FailureOr<Value>(Value());
      auto tied = [&](auto op) -> std::optional<Value> {
        for (auto [ka, ko] :
             llvm::zip(op.getKernelArguments(), op.getKernelOperands()))
          if (ka == a)
            return ko;
        return std::nullopt;
      };
      std::optional<Value> outer;
      if (auto h = dyn_cast<air::HerdOp>(o))
        outer = tied(h);
      else if (auto sg = dyn_cast<air::SegmentOp>(o))
        outer = tied(sg);
      else if (auto l = dyn_cast<air::LaunchOp>(o)) {
        outer = tied(l);
        // Launch ids and sizes of a launch of one iteration.
        if (!outer &&
            llvm::all_of(m.launchSizes, [](int64_t n) { return n == 1; })) {
          bool isId = llvm::is_contained(l.getIds(), a);
          if (!b)
            return Value();
          return done(arith::ConstantOp::create(
              *b, v.getLoc(), b->getIntegerAttr(v.getType(), isId ? 0 : 1)));
        }
      }
      if (!outer)
        return failure();
      auto r = seqValue(*outer, env, b, map);
      if (failed(r) || !b)
        return r;
      return done(*r);
    }
    Operation *d = v.getDefiningOp();
    // (an affine.apply: its map in arith ops, as the sequence holds no affine)
    if (auto ap = dyn_cast_or_null<affine::AffineApplyOp>(d)) {
      SmallVector<Value> ops;
      for (Value o : ap.getMapOperands()) {
        auto r = seqValue(o, env, b, map);
        if (failed(r))
          return failure();
        ops.push_back(*r);
      }
      if (!b)
        return Value();
      auto r = affine::expandAffineMap(*b, v.getLoc(), ap.getAffineMap(), ops);
      if (!r || r->size() != 1)
        return failure();
      return done((*r)[0]);
    }
    if (!d || d->getNumResults() != 1 ||
        !isa<arith::ArithDialect>(d->getDialect()))
      return failure();
    for (Value o : d->getOperands())
      if (failed(seqValue(o, env, b, map)))
        return failure();
    if (!b)
      return Value();
    return done(b->clone(*d, map)->getResult(0));
  }
  bool isCascade(air::ChannelInterface op) {
    auto d = chanDecl.lookup(op.getChanName());
    return d && d.getChannelType() == "npu_cascade";
  }
  StringRef internSub(const Sub &s) {
    StringRef k = intern(s.key());
    subs.try_emplace(k, s);
    return k;
  }
  std::optional<Sub> subOf(air::ChannelInterface op, const Env &env,
                           int inst = -1) {
    Sub s{op.getChanName(), {}, -1, ""};
    for (Value i : op.getIndices()) {
      auto x = evalIndex(i, env);
      if (!x)
        return std::nullopt;
      s.idx.push_back(*x);
    }
    // Instances of an unrolled segment each have their own copy of a channel
    // the host does not use.
    if (inst >= 0 && m.segEnvs.size() > 1 &&
        !hostChans.contains(op.getChanName()))
      s.inst = inst;
    // Senders of a packet channel several places send on are told apart:
    // the host, the memtiles, or a core.
    if (isa<air::ChannelPutOp>(op.getOperation()) &&
        converging.contains(op.getChanName())) {
      if (auto h = op->getParentOfType<air::HerdOp>()) {
        auto ids = h.getIds();
        auto tx = env.find(ids[0]), ty = env.find(ids[1]);
        s.from = (h.getSymName() ? h.getSymName()->str() : "herd") + "_" +
                 (tx != env.end() ? std::to_string(tx->second) : "?") + "_" +
                 (ty != env.end() ? std::to_string(ty->second) : "?");
      } else if (op->getParentOfType<air::SegmentOp>()) {
        s.from = "mem" + memSenderTag(allocOf(op.getMemref()));
      } else {
        s.from = "host";
      }
    }
    return s;
  }
  /// Packet channels several places send on (the host, memtile buffers,
  /// cores).
  llvm::StringSet<> converging;
  /// A memtile buffer sending on such a channel: the column the program
  /// pins it to (buffers there send on one channel, in turn, as with
  /// air-to-aie), or the buffer.
  llvm::DenseMap<Operation *, unsigned> memSender;
  std::string memSenderTag(memref::AllocOp a) {
    if (!a)
      return "";
    if (auto pin = a->getAttrOfType<IntegerAttr>(air::attrs::MemtileCol))
      return "c" + std::to_string(pin.getInt());
    auto [it, fresh] = memSender.try_emplace(a, memSender.size());
    return "b" + std::to_string(it->second);
  }

  ModuleOp module;
  AIE::AIEDevice device;
  const AIE::AIETargetModel &tm;
  bool outputElf;
  unsigned stackSize;
  bool emitWhileLoop;
  bool shared;
  Model m;

public:
  /// Resources held before this launch (in) and after it (out).
  Reserve res;
  /// The device's name when the segment has none.
  std::string defaultSegName = "segment_0";
  /// Whether a herd's L1 operand (by herd name and operand index) passes
  /// data between the herd's cores, decided once for every run of a loop
  /// around the launch; else decided here.
  llvm::StringMap<bool> crossCoreHint;
  bool crossCore(air::HerdOp h, Value opnd) {
    if (!crossCoreHint.empty() && h.getSymName())
      for (auto [i, o] : llvm::enumerate(h.getKernelOperands()))
        if (o == opnd)
          if (auto it = crossCoreHint.find(h.getSymName()->str() + "#" +
                                           std::to_string(i));
              it != crossCoreHint.end())
            return it->second;
    // (decided once per herd and buffer: every core asks)
    auto [it, fresh] = crossCoreMemo.try_emplace({h.getOperation(), opnd});
    if (fresh)
      it->second = air::herdBufferHasCrossCoreDependence(h, opnd);
    return it->second;
  }
  llvm::DenseMap<std::pair<Operation *, Value>, bool> crossCoreMemo;
  /// The function runs several launches: a device runs each in turn, so the
  /// sequence is named after the device.
  bool ranByMain = false;
  /// Merge consecutive contiguous host transfers of a launch that keeps its
  /// shim DMA order (as air-to-aie's coalesce-shim-dma does).
  bool coalesce = false;
  // Shim DMA S2MM 1 drains each column's trace.
  bool trace = false;
  /// A memtile channel runs finite tasks: the sequence reloads the device
  /// (a copy without code, <name>_reset) after each run, as with
  /// airrt-to-npu.
  bool reset = false;
  /// Set when emit() made a device that cannot be used, with the reason.
  std::optional<std::string> emitFailure;
  /// The sequence runs the launch more than once: a core reports when it
  /// has read its run-time arguments, and the sequence waits for that before
  /// writing the next ones.
  bool reruns = false;
  /// Whether to leave out warnings of what is lowered.
  bool quiet = false;

private:
  llvm::StringMap<air::ChannelOp> chanDecl;
  llvm::StringMap<Sub> subs;
  llvm::StringSet<> hostChans; // channels with an op outside the segment
};

std::optional<std::string> Lowering::analyze() {
  if (auto r = analyzeStructure())
    return r;
  if (auto r = analyzeL2())
    return r;
  if (auto r = analyzeCores())
    return r;
  if (auto r = analyzeShim())
    return r;
  if (auto r = analyzeStreams())
    return r;
  if (auto r = place())
    return r;
  return std::nullopt;
}

std::optional<std::string> Lowering::analyzeStructure() {
  // Returned buffers follow the arguments of the runtime sequence.
  for (Type t : m.func.getResultTypes())
    if (!isa<MemRefType>(t))
      return std::string("function returns a non-buffer");
  // A send repeated air.refeed_count times: lowered at a core (the put
  // counts its sends) and at a memtile (the buffer counts its sends a fill),
  // not from the host.
  WalkResult rf = m.launch.walk([&](air::ChannelPutOp op) {
    if (air::getRefeedCount(cast<air::ChannelInterface>(op.getOperation())) <=
        1)
      return WalkResult::advance();
    auto ty = dyn_cast<MemRefType>(op.getSrcMemref().getType());
    if (!ty || !air::isL1(ty))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (rf.wasInterrupted())
    return std::string("air.refeed_count on a host or memtile send");
  for (auto ch : module.getOps<air::ChannelOp>()) {
    if (ch.getChannelType() != "npu_dma_stream" &&
        ch.getChannelType() != "dma_stream" &&
        ch.getChannelType() != "npu_dma_packet" &&
        ch.getChannelType() != "npu_cascade" &&
        ch.getChannelType() != "npu_core_stream" &&
        ch.getChannelType() != "npu_mmio")
      return "channel type " + ch.getChannelType().str();
    chanDecl[ch.getSymName()] = ch;
  }
  // An npu_mmio channel: the host sends a constant, which the core's
  // buffer starts with; nothing moves at run time.
  {
    bool bad = false;
    m.launch.walk([&](air::ChannelInterface op) {
      auto d = chanDecl.lookup(op.getChanName());
      if (!d || d.getChannelType() != "npu_mmio")
        return;
      if (isa<air::ChannelGetOp>(op.getOperation())) {
        bad |= levelOf(op) != Level::L1;
        return;
      }
      auto gg = op.getMemref().getDefiningOp<memref::GetGlobalOp>();
      auto g = gg ? module.lookupSymbol<memref::GlobalOp>(gg.getNameAttr())
                  : memref::GlobalOp();
      auto init =
          g ? dyn_cast_if_present<DenseElementsAttr>(g.getInitialValueAttr())
            : DenseElementsAttr();
      if (levelOf(op) != Level::L3 || !init || !op.getMixedOffsets().empty())
        bad = true;
      else
        m.mmioData[op.getChanName()] = init;
    });
    if (bad)
      return std::string("npu_mmio channel not a host constant to a core");
  }
  {
    // Places: the host, a memtile (a column the program pins buffers to,
    // or a buffer), a herd.
    llvm::StringMap<llvm::StringSet<>> places;
    m.launch.walk([&](air::ChannelPutOp op) {
      std::string place;
      if (auto h = op->getParentOfType<air::HerdOp>())
        place = "herd" + std::to_string((uintptr_t)h.getOperation());
      else if (op->getParentOfType<air::SegmentOp>())
        place = "mem" + memSenderTag(allocOf(op.getMemref()));
      else
        place = "host";
      places[op.getChanName()].insert(place);
    });
    for (auto &[name, ps] : places)
      if (ps.size() > 1 && chanDecl.count(name) &&
          chanDecl[name].getChannelType() == "npu_dma_packet")
        converging.insert(name);
  }
  for (Value s : m.launch.getSizeOperands()) {
    auto c = constIndex(s);
    if (!c)
      return std::string("launch size not constant");
    m.launchSizes.push_back(*c);
  }
  SmallVector<air::SegmentOp> segs;
  SmallVector<air::HerdOp> loneHerds; // herds with no segment around them
  for (Operation &op : m.launch.getBody().front()) {
    if (auto s = dyn_cast<air::SegmentOp>(op)) {
      segs.push_back(s);
      continue;
    }
    if (auto h = dyn_cast<air::HerdOp>(op)) {
      loneHerds.push_back(h);
      continue;
    }
    if (isa<air::ChannelPutOp, air::ChannelGetOp, air::WaitAllOp,
            affine::AffineApplyOp, scf::ForOp, scf::ParallelOp,
            air::LaunchTerminatorOp, memref::GetGlobalOp>(op) ||
        isa<arith::ArithDialect>(op.getDialect()))
      continue;
    // A branch computing values only (read where they are used).
    if (isa<scf::IfOp, scf::IndexSwitchOp>(op) && op.getNumResults() &&
        !op.walk([](Operation *o) {
             return isa<arith::ArithDialect>(o->getDialect()) ||
                            isa<scf::YieldOp, scf::IfOp, scf::IndexSwitchOp,
                                affine::AffineApplyOp>(o)
                        ? WalkResult::advance()
                        : WalkResult::interrupt();
           }).wasInterrupted())
      continue;
    return "launch body op " + op.getName().getStringRef().str();
  }
  // A herd alone in the launch is a segment of that herd only.
  if (segs.empty() && loneHerds.size() == 1) {
    m.loneHerd = loneHerds.front();
  } else if (segs.size() != 1 || !loneHerds.empty()) {
    return std::string("not exactly one segment");
  } else {
    m.segment = segs.front();
  }
  Operation *segOp =
      m.segment ? m.segment.getOperation() : m.loneHerd.getOperation();
  m.launch.getBody().walk([&](air::ChannelInterface op) {
    if (!segOp->isAncestor(op))
      hostChans.insert(op.getChanName());
  });
  // An unrolled segment: one instance per point of its iteration space,
  // side by side in columns (the first id varies fastest).
  SmallVector<int64_t> segSizes;
  int64_t nInst = 1;
  for (Value v : m.segment ? m.segment.getSizeOperands() : ValueRange()) {
    auto c = constIndex(v);
    if (!c || *c < 1)
      return std::string("segment unroll size not constant");
    segSizes.push_back(*c);
    nInst *= *c;
  }
  for (unsigned d = 1; d < segSizes.size(); ++d)
    if (segSizes[d] != 1)
      return std::string("segment unrolled in rows");
  m.instCols = tm.columns() / nInst;
  if (m.instCols < 1)
    return std::string("segment unrolled beyond the columns");
  for (int64_t i = 0; i < nInst && !m.segment; ++i)
    m.segEnvs.push_back(Env());
  for (int64_t i = 0; i < nInst && m.segment; ++i) {
    Env e;
    for (auto [d, id, sz] :
         llvm::enumerate(m.segment.getIds(), m.segment.getSize())) {
      e[id] = d == 0 ? i : 0;
      e[sz] = segSizes[d];
    }
    // Integer operands with values known here.
    for (auto [arg, opnd] : llvm::zip(m.segment.getKernelArguments(),
                                      m.segment.getKernelOperands())) {
      if (!arg.getType().isIntOrIndex())
        return std::string("segment with operands");
      if (auto v = evalIndex(opnd, Env()))
        e[arg] = *v;
    }
    m.segEnvs.push_back(e);
  }
  WalkResult w = m.launch.getBody().walk([&](LoopLikeOpInterface l) {
    if (l->getParentOfType<air::SegmentOp>() || isa<air::SegmentOp>(l) ||
        l->getParentOfType<air::HerdOp>() || isa<air::HerdOp>(l))
      return WalkResult::skip();
    if (auto f = dyn_cast<scf::ForOp>(l.getOperation())) {
      // One loop of the launch body may run a number of trips known at run
      // time, which the sequence computes: the sequence keeps that loop.
      IRMapping none;
      if (!constIndex(f.getUpperBound()) && !m.hostLoop &&
          f->getParentOp() == m.launch.getOperation() &&
          constIndex(f.getLowerBound()) && constIndex(f.getStep()) &&
          *constIndex(f.getStep()) > 0 &&
          succeeded(seqValue(f.getUpperBound(), Env(), nullptr, none)))
        m.hostLoop = f;
      else if (!constIndex(f.getLowerBound()) ||
               !constIndex(f.getUpperBound()) || !constIndex(f.getStep()))
        return WalkResult::interrupt();
    } else if (auto p = dyn_cast<scf::ParallelOp>(l.getOperation())) {
      for (Value v : llvm::concat<Value>(p.getLowerBound(), p.getUpperBound(),
                                         p.getStep()))
        if (!constIndex(v))
          return WalkResult::interrupt();
    } else {
      return WalkResult::interrupt();
    }
    for (Region &r : l->getRegions())
      for (Operation &op : r.front())
        if (!isa<air::ChannelPutOp, air::ChannelGetOp, air::WaitAllOp,
                 affine::AffineApplyOp, scf::ForOp, scf::ParallelOp,
                 scf::YieldOp, scf::ReduceOp>(op) &&
            !isa<arith::ArithDialect>(op.getDialect()))
          return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (w.wasInterrupted())
    return std::string("launch-level loop not supported");

  SmallVector<air::HerdOp> herds;
  if (m.loneHerd)
    herds.push_back(m.loneHerd);
  llvm::DenseMap<Operation *, int64_t> herdReps;
  for (Operation &op : m.segment ? m.segment.getBody().front().getOperations()
                                 : m.launch.getBody().front().getOperations()) {
    if (!m.segment)
      break;
    if (auto h = dyn_cast<air::HerdOp>(op)) {
      herds.push_back(h);
      continue;
    }
    // A herd in a segment loop runs once a trip; the loop's index means
    // nothing to it.
    if (auto f = dyn_cast<scf::ForOp>(op)) {
      for (auto h : f.getBody()->getOps<air::HerdOp>()) {
        auto trips = air::getStaticScfForTripCountAsInt(f);
        if (!trips || *trips < 1 ||
            llvm::any_of(f.getInductionVar().getUsers(), [&](Operation *u) {
              return h->isAncestor(u) || u == h.getOperation();
            }))
          return std::string("herd in a segment loop");
        herds.push_back(h);
        herdReps[h] = *trips;
      }
    }
    if (auto e = dyn_cast<air::ExecuteOp>(op)) {
      for (Operation &in : e.getBody().without_terminator())
        if (!isa<memref::AllocOp, memref::DeallocOp>(in))
          return "segment execute body op " + in.getName().getStringRef().str();
      continue;
    }
    if (isa<air::ChannelPutOp, air::ChannelGetOp, air::WaitAllOp,
            air::SegmentTerminatorOp, scf::ForOp, scf::IfOp,
            affine::AffineApplyOp>(op) ||
        isa<arith::ArithDialect>(op.getDialect()))
      continue;
    if (auto issue = dyn_cast<air::ChannelIssueOp>(op)) {
      auto bound = issue->getAttrOfType<IntegerAttr>("air.length_bound");
      if (!issue.getLength() || issue.getOffset() || !bound ||
          (issue.getAsyncToken() && !issue.getAsyncToken().use_empty()))
        return std::string("host issue not a bounded length");
      // A host chain's transfer (air.host_chain): the sequence starts its
      // channel's chain every dispatch, each BD's length the issue's, and
      // repeats it as many times as the issues' counts say.
      if (issue->hasAttr("air.host_chain")) {
        if (outputElf)
          return std::string("host chain in ELF output");
        IRMapping none;
        if (failed(seqValue(issue.getLength(), Env(), nullptr, none)) ||
            (issue.getCount() &&
             failed(seqValue(issue.getCount(), Env(), nullptr, none))))
          return std::string("host chain length or count not computable");
        m.hostChainIssues[issue.getIssueId()] = issue;
        continue;
      }
      int64_t sc, ad;
      BlockArgument a = affineInFuncArg(issue.getLength(), sc, ad);
      if (!a || sc <= 0)
        return std::string("host-issued length not affine in an argument");
      m.hostIssues[issue.getIssueId()] = {
          issue, bound.getInt(), a.getArgNumber(), sc, ad, Port{}};
      continue;
    }
    return "segment body op " + op.getName().getStringRef().str();
  }
  if (herds.empty())
    return std::string("segment without a herd");
  WalkResult nested = segOp->walk([&](air::HerdOp h) {
    return h->getParentOp() == segOp || h == m.loneHerd || herdReps.count(h)
               ? WalkResult::advance()
               : WalkResult::interrupt();
  });
  if (nested.wasInterrupted())
    return std::string("herd under control flow in the segment");
  std::set<std::pair<int64_t, int64_t>> taken;
  for (air::HerdOp h : herds) {
    Model::Herd mh;
    mh.op = h;
    mh.reps = herdReps.lookup(h) ? herdReps.lookup(h) : 1;
    auto sizes = h.getSizeOperands();
    auto c = constIndex(sizes[0]), r = constIndex(sizes[1]);
    if (!c || !r)
      return std::string("herd size not constant");
    mh.cols = *c;
    mh.rows = *r;
    auto x = h->getAttrOfType<IntegerAttr>("x_loc");
    auto y = h->getAttrOfType<IntegerAttr>("y_loc");
    if (!x || !y)
      return std::string("herd not placed");
    if (m.segEnvs.size() > 1 && x.getInt() + mh.cols > m.instCols)
      return std::string("herd outside its segment instance's columns");
    for (auto [inst, env] : llvm::enumerate(m.segEnvs)) {
      Model::Herd hi = mh;
      hi.inst = inst;
      hi.col = x.getInt() + inst * m.instCols;
      hi.row = y.getInt();
      for (int64_t i = 0; i < hi.cols; ++i)
        for (int64_t j = 0; j < hi.rows; ++j)
          if (!taken.insert({hi.col + i, hi.row + j}).second)
            return std::string("herds share a tile");
      // Operands known here become constants; otherwise (or when devices
      // are shared, as each function passes its own) all are passed at run
      // time.
      // An L1 buffer from outside the herd is the cores' own, or one they
      // share (see lowerSharedL1Buffer).
      bool runtime = shared, known = true;
      unsigned nInt = 0;
      for (auto [arg, opnd] :
           llvm::zip(h.getKernelArguments(), h.getKernelOperands())) {
        if (auto ty = dyn_cast<MemRefType>(arg.getType())) {
          if (!air::isL1(ty) || !ty.hasStaticShape() || m.segEnvs.size() > 1)
            return std::string("herd with operands");
          hi.l1.push_back({arg, opnd});
          continue;
        }
        if (!arg.getType().isIntOrIndex())
          return std::string("herd with operands");
        ++nInt;
        if (!evalIndex(opnd, env))
          runtime = true, known = false;
      }
      // The sequence writes them before its transfers, once per run of the
      // core: values known here, or ones a static TXN computes from its
      // arguments (ELF output has no such arguments).
      // In ELF output, a run's own value (a function argument) is read from
      // the scratchpad the host writes per run, as air-to-aie does.
      bool params = outputElf && !known;
      if (params && !h.getSymNameAttr())
        return std::string("run-time operands of an unnamed herd in ELF");
      if (runtime && nInt) {
        if (llvm::any_of(m.launchSizes, [](int64_t n) { return n != 1; }))
          return std::string("run-time herd operands in a launch loop");
      }
      for (auto [arg, opnd] :
           llvm::zip(h.getKernelArguments(), h.getKernelOperands())) {
        if (isa<MemRefType>(arg.getType()))
          continue;
        if (runtime) {
          std::string param;
          int64_t argNo = -1;
          if (params && !evalIndex(opnd, env)) {
            BlockArgument fa = funcArgOf(opnd);
            if (!fa)
              return std::string("run-time herd operands in ELF output");
            param = "__air_param_" + h.getSymName()->str() + "_" +
                    std::to_string(hi.rtp.size());
            argNo = fa.getArgNumber();
          } else {
            IRMapping none;
            if (failed(seqValue(opnd, env, nullptr, none)))
              return std::string("herd operand not computable at run time");
          }
          hi.rtp.push_back(arg);
          hi.param.push_back({param, argNo});
          continue;
        }
        hi.args.push_back({arg, *evalIndex(opnd, env)});
      }
      m.herds.push_back(hi);
    }
  }
  WalkResult hw = WalkResult::advance();
  std::string badOp;
  for (air::HerdOp h : herds) {
    hw = h.getBody().walk([&](Operation *op) {
      badOp = op->getName().getStringRef().str();
      if (isa<scf::ParallelOp, scf::WhileOp, air::HerdOp, air::SegmentOp>(op))
        return WalkResult::interrupt();
      // AIR ops the core lowering knows; any other one stays unlowered.
      if (auto issue = dyn_cast<air::ChannelIssueOp>(op)) {
        // A core starts an L3 put, `offset` elements further in.
        if (issue.getLength() || !issue.getOffset())
          return WalkResult::interrupt();
        m.coreIssues[issue.getIssueId()].push_back(issue);
        return WalkResult::advance();
      }
      if (op->getDialect() && op->getDialect()->getNamespace() == "air" &&
          !isa<air::ExecuteOp, air::ExecuteTerminatorOp, air::WaitAllOp,
               air::ChannelGetOp, air::ChannelPutOp, air::HerdTerminatorOp,
               air::ChannelStreamGetOp, air::ChannelStreamPutOp>(op))
        return WalkResult::interrupt();
      if (auto call = dyn_cast<func::CallOp>(op)) {
        auto callee =
            module.lookupSymbol<func::FuncOp>(call.getCalleeAttr().getAttr());
        if (!callee || !(callee.isExternal() || isCoreFunc(callee)))
          return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (hw.wasInterrupted())
      break;
  }
  if (hw.wasInterrupted())
    return "herd body op " + badOp + " not supported";
  // Only channel ops between levels the schemes cover.
  WalkResult cw = m.func.walk([&](air::ChannelInterface op) {
    if (!chanDecl.count(op.getChanName()))
      return WalkResult::interrupt();
    // Padding is a memtile send's (the memtile DMA pads).
    bool padded = op->hasAttr("pad_before") || op->hasAttr("pad_after");
    if (padded && (levelOf(op) != Level::L2 ||
                   !isa<air::ChannelPutOp>(op.getOperation())))
      return WalkResult::interrupt();
    if (op->hasAttr("packet_id") || op->hasAttr("packet_ids"))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (cw.wasInterrupted())
    return std::string("channel op with padding, packets or no declaration");
  return std::nullopt;
}

std::optional<std::string> Lowering::analyzeL2() {
  // Ends with ops in a segment loop folded to two trips (its trips alike).
  unsigned foldDepth = 0;
  llvm::DenseSet<StringRef> foldedEnds;
  // The segment's channel ops as one execution runs them: loops with
  // constant bounds unrolled, each op with its loop ids.
  struct Inst {
    air::ChannelInterface op;
    Env env;
    unsigned seg; // segment instance
    bool folded;  // in a segment loop folded to two trips
    // (in a loop of a run-time trip count holding host chain transfers,
    // expanded to two trips: the loop and the trip)
    Operation *dyn = nullptr;
    int trip = -1;
  };
  SmallVector<Inst> insts;
  Operation *curDyn = nullptr;
  int curTrip = -1;
  constexpr size_t maxInsts = 1 << 20;
  std::optional<std::string> err;
  Env env;
  unsigned seg = 0;
  // A segment loop whose trips are alike (its induction variable and any
  // carried value unused but tokens) and whose channels and buffers only its
  // own ops use.
  llvm::DenseMap<std::pair<Operation *, unsigned>, bool> aloneMemo;
  auto alone = [&](scf::ForOp f) {
    auto [it, fresh] = aloneMemo.try_emplace({f, seg}, false);
    if (!fresh)
      return it->second;
    if (!f.getInductionVar().use_empty())
      return false;
    for (BlockArgument a : f.getRegionIterArgs())
      if (!isa<air::AsyncTokenType>(a.getType()) && !a.use_empty())
        return false;
    // Subchannels, or whole channels where an index is not known here.
    auto keyOf = [&](air::ChannelInterface op) -> std::string {
      if (auto s = subOf(op, m.segEnvs[seg], seg))
        return internSub(*s).str();
      return op.getChanName().str();
    };
    llvm::StringSet<> keys, chans;
    llvm::SmallPtrSet<Operation *, 8> bufs;
    bool ok = true;
    f.walk([&](air::ChannelInterface op) {
      std::string k = keyOf(op);
      keys.insert(k);
      chans.insert(op.getChanName());
      if (k == op.getChanName())
        keys.insert(op.getChanName().str() + "*");
      if (auto a = allocOf(op.getMemref()))
        bufs.insert(a);
      else
        ok = false;
    });
    m.segment.walk<WalkOrder::PreOrder>([&](Operation *o) {
      if (isa<air::HerdOp>(o))
        return WalkResult::skip();
      auto op = dyn_cast<air::ChannelInterface>(o);
      if (!op || f->isAncestor(o))
        return WalkResult::advance();
      std::string k = keyOf(op);
      bool whole = k == op.getChanName();
      if (keys.contains(k) || (whole && chans.contains(k)) ||
          keys.contains(op.getChanName().str() + "*"))
        ok = false;
      auto a = allocOf(op.getMemref());
      if (!a || bufs.contains(a))
        ok = false;
      return WalkResult::advance();
    });
    return it->second = ok;
  };
  std::function<void(Block &)> run = [&](Block &blk) {
    for (Operation &op : blk) {
      if (err)
        return;
      if (auto ci = dyn_cast<air::ChannelInterface>(op)) {
        if (isCascade(ci)) {
          err = "cascade channel at a memtile";
          return;
        }
        insts.push_back({ci, env, seg, foldDepth > 0, curDyn, curTrip});
        if (insts.size() > maxInsts)
          err = "segment program too long to unroll";
        continue;
      }
      if (auto f = dyn_cast<scf::ForOp>(op)) {
        auto lb = evalIndex(f.getLowerBound(), env);
        auto ub = evalIndex(f.getUpperBound(), env);
        auto st = evalIndex(f.getStep(), env);
        // A run-time count of trips holding host chain transfers: two trips,
        // each op tagged with them; the sequence repeats the first's BDs.
        bool holdsChain = false;
        f.walk([&](air::ChannelInterface c) {
          holdsChain |= c->hasAttr("air.host_chain");
        });
        if (lb && !ub && st && *st > 0 && holdsChain) {
          if (curDyn) {
            err = "nested run-time loops of host chain transfers";
            return;
          }
          curDyn = f;
          for (curTrip = 0; curTrip < 2; ++curTrip)
            run(*f.getBody());
          curDyn = nullptr;
          curTrip = -1;
          continue;
        }
        // Otherwise, a run-time count of trips alike, on ends no other segment
        // op uses: a ring, as below for a loop of more than two, run as long as
        // the host feeds and drains it.
        if (lb && !ub && st && *st > 0 && alone(f)) {
          ++foldDepth;
          for (int64_t i = 0; i < 2; ++i)
            run(*f.getBody());
          --foldDepth;
          continue;
        }
        if (!lb || !ub || !st || *st <= 0) {
          err = "segment loop bounds not constant";
          return;
        }
        // Every trip alike, on channels and buffers no other segment op
        // uses: two trips show all its ends do, as each repeats its BDs.
        int64_t trips = 0;
        for (int64_t i = *lb; i < *ub && trips < 3; i += *st)
          ++trips;
        if (trips > 2 && alone(f)) {
          ++foldDepth;
          for (int64_t i = 0; i < 2; ++i)
            run(*f.getBody());
          --foldDepth;
          continue;
        }
        for (int64_t i = *lb; i < *ub; i += *st) {
          env[f.getInductionVar()] = i;
          run(*f.getBody());
        }
        env.erase(f.getInductionVar());
        continue;
      }
      if (isa<affine::AffineIfOp, scf::IfOp, scf::IndexSwitchOp>(op)) {
        auto tb = takenBlock(&op, env);
        if (!tb) {
          err = "segment branch not constant";
          return;
        }
        if (*tb)
          run(**tb);
        continue;
      }
      if (isa<air::HerdOp, air::ExecuteOp, air::WaitAllOp,
              affine::AffineApplyOp, scf::YieldOp, affine::AffineYieldOp,
              air::SegmentTerminatorOp, air::ChannelIssueOp>(op) ||
          isa<arith::ArithDialect>(op.getDialect()))
        continue;
      err = "segment body op " + op.getName().getStringRef().str();
      return;
    }
  };
  for (seg = 0; seg < m.segEnvs.size() && !err; ++seg) {
    env = m.segEnvs[seg];
    if (m.segment)
      run(m.segment.getBody().front());
  }
  if (err)
    return err;
  // Per buffer, the sequence of fills and drains; per subchannel, its BDs.
  // Each segment instance has its own buffers and subchannels.
  llvm::DenseMap<std::pair<Operation *, unsigned>, unsigned> bufIdx;
  llvm::StringMap<unsigned> segOf;
  SmallVector<std::string> useSeq;           // per buffer: 'f'/'d'
  SmallVector<std::pair<int, int>> roundPos; // per buffer: fills, drains seen
  SmallVector<std::pair<llvm::StringSet<>, llvm::StringSet<>>> subsOf;
  llvm::DenseMap<StringRef, std::set<int64_t>> issueIdsOf;
  llvm::MapVector<StringRef, SmallVector<L2Op>> seqs;
  for (Inst &in : insts) {
    auto a = allocOf(in.op.getMemref());
    if (!a)
      return std::string("memtile channel op not on an allocated buffer");
    auto [it, fresh] =
        bufIdx.try_emplace({a.getOperation(), in.seg}, m.l2bufs.size());
    if (fresh) {
      if (!cast<MemRefType>(a.getType()).hasStaticShape())
        return std::string("memtile buffer of dynamic shape");
      m.l2bufs.push_back({a});
      useSeq.push_back("");
      roundPos.push_back({0, 0});
      subsOf.emplace_back();
    }
    bool fill = isa<air::ChannelGetOp>(in.op.getOperation());
    useSeq[it->second] += fill ? 'f' : 'd';
    // Position within the buffer's round: a fill after a drain starts one.
    auto &rp = roundPos[it->second];
    if (fill && rp.second > 0)
      rp = {0, 0};
    int kk = fill ? rp.first++ : rp.second++;
    auto p = bdPattern(in.op, in.env);
    if (!p)
      return std::string("memtile access pattern not constant");
    if (hasZeroStride(*p))
      return std::string("memtile BD with a stride-0 dim");
    // A buffer an earlier pass shrank to one tile (air.shrinkage) keeps the
    // offsets of the buffer it was cut from where a loop sets them: past
    // its end, the pattern stands at its start, as with air-to-aie.
    if (auto sh = a->getAttrOfType<BoolAttr>("air.shrinkage");
        sh && sh.getValue()) {
      int64_t n = cast<MemRefType>(a.getType()).getNumElements();
      Pattern at0 = *p;
      at0.offset = 0;
      if (!within(*p, n) && within(at0, n))
        p = at0;
    }
    auto s = subOf(in.op, in.env, in.seg);
    if (!s)
      return std::string("memtile subchannel index not constant");
    StringRef k = internSub(*s);
    if (segOf.try_emplace(k, in.seg).first->second != in.seg)
      return "@" + k.str() + " shared by segment instances";
    // A memtile end per subchannel and direction: a stream may run from
    // one memtile to another.
    StringRef ek = intern((fill ? "r:" : "s:") + k.str());
    L2End &e = m.l2ends[ek];
    if (e.sub.empty()) {
      e.sub = k.str();
      e.fill = fill;
      e.first = in.op;
    }
    seqs[ek].push_back(
        {it->second, *p, kk, (int)useSeq[it->second].size() - 1, in.dyn,
         in.trip,
         in.op->hasAttr("air.host_chain")
             ? in.op->getAttrOfType<IntegerAttr>("air.host_chain").getInt()
             : -1});
    if (in.op->hasAttr("air.host_chain"))
      e.hostChain = true;
    if (in.folded)
      foldedEnds.insert(ek);
    {
      auto id = in.op->getAttrOfType<IntegerAttr>("air.device_issue");
      issueIdsOf[ek].insert(id ? id.getInt() : -1);
    }
    (fill ? subsOf[it->second].first : subsOf[it->second].second).insert(k);
    auto &lv = fill ? m.recvLevel : m.sendLevel;
    if (auto l = lv.find(k); l != lv.end() && l->second != Level::L2)
      return "@" + k.str() + " one end at two levels";
    lv[k] = Level::L2;
  }
  // n fills of the whole of one pattern, then n drains, a round: each fill
  // but the last would be overwritten unread, so, as air-to-aie pairs them,
  // the i-th drain sends the i-th fill. The buffer goes round n times, a
  // fill and a drain each.
  for (auto [b, seq] : llvm::enumerate(useSeq)) {
    size_t n = seq.find('d');
    if (n == std::string::npos || n < 2 || seq.size() % (2 * n) ||
        air::getRefeedCount(m.l2bufs[b].alloc.getOperation()) > 1)
      continue;
    std::string block = std::string(n, 'f') + std::string(n, 'd');
    bool paired = true;
    for (size_t i = 0; paired && i < seq.size(); ++i)
      paired = seq[i] == block[i % block.size()];
    // The fills of a round, by their place in it: one pattern each round.
    SmallVector<std::optional<Pattern>> fillPat(seq.size() / block.size());
    for (auto &[ek, ops] : seqs)
      for (L2Op &o : ops) {
        if (!paired || o.first != b || seq[o.pos] != 'f')
          continue;
        auto &p = fillPat[o.pos / block.size()];
        if (p && !(*p == o.second))
          paired = false;
        p = o.second;
      }
    if (!paired)
      continue;
    for (auto &[ek, ops] : seqs)
      for (L2Op &o : ops) {
        if (o.first != b)
          continue;
        int64_t at = o.pos / block.size() * block.size(),
                r = o.pos % block.size();
        o.pos = at + (r < (int64_t)n ? 2 * r : 2 * (r - n) + 1);
        o.k = 0;
      }
    std::string fd;
    for (size_t i = 0; i < seq.size() / 2; ++i)
      fd += "fd";
    useSeq[b] = fd;
  }
  // A fill and a drain a round, where the rounds take turns on n channels
  // of one side (rows of one buffer, each filled and sent to its own core):
  // one counting lock pair would let one channel take another's turn. When
  // the n rounds of a turn touch parts of the buffer no other round of the
  // turn does, each place in the turn gets a lock pair of its own, as
  // air-to-aie's: the k-th fill hands its part to the k-th drain only.
  for (auto [b, seq] : llvm::enumerate(useSeq)) {
    size_t rounds = seq.size() / 2;
    if (rounds < 2 || seq.size() % 2 ||
        air::getRefeedCount(m.l2bufs[b].alloc.getOperation()) > 1)
      continue;
    bool alternate = true;
    for (size_t i = 0; alternate && i < seq.size(); ++i)
      alternate = seq[i] == (i % 2 ? 'd' : 'f');
    if (!alternate)
      continue;
    // Each use by its place: the op and its subchannel.
    SmallVector<std::pair<L2Op *, StringRef>> at(seq.size());
    for (auto &[ek, ops] : seqs)
      for (L2Op &o : ops)
        if (o.first == b)
          at[o.pos] = {&o, m.l2ends[ek].sub};
    if (llvm::any_of(at, [](auto &x) { return !x.first; }))
      continue;
    // The turn: the shortest period of the rounds' subchannels.
    auto subs = [&](size_t r) {
      return std::make_pair(at[2 * r].second, at[2 * r + 1].second);
    };
    size_t n = 1;
    while (n < rounds) {
      bool period = rounds % n == 0;
      for (size_t r = n; period && r < rounds; ++r)
        period = subs(r) == subs(r % n);
      if (period)
        break;
      ++n;
    }
    if (n < 2 || n > (size_t)tm.getMaxLockValue())
      continue;
    // Each round of a turn touches what no other round of it does.
    constexpr int64_t cap = 1 << 16;
    auto runsOf = [&](const Pattern &p,
                      SmallVectorImpl<std::pair<int64_t, int64_t>> &out) {
      SmallVector<Dim> ds(p.dims);
      if (ds.empty())
        ds.push_back(Dim{p.len, 1});
      return elementRuns(p.offset, ds, cap, out);
    };
    bool apart = true;
    for (size_t t = 0; apart && t < rounds; t += n) {
      SmallVector<SmallVector<std::pair<int64_t, int64_t>>> fill(n), drain(n);
      for (size_t i = 0; apart && i < n; ++i)
        apart = runsOf(at[2 * (t + i)].first->second, fill[i]) &&
                runsOf(at[2 * (t + i) + 1].first->second, drain[i]);
      for (size_t i = 0; apart && i < n; ++i)
        for (size_t j = 0; apart && j < n; ++j)
          if (i != j)
            apart = !runsMeet(fill[i], fill[j]) && !runsMeet(drain[i], fill[j]);
    }
    if (!apart)
      continue;
    m.l2bufs[b].turns = n;
    for (size_t r = 0; r < rounds; ++r)
      at[2 * r].first->k = at[2 * r + 1].first->k = r % n;
  }
  // A buffer is used in rounds: f fills, then d drains, repeated.
  for (auto [b, seq] : llvm::enumerate(useSeq)) {
    if (m.l2bufs[b].turns) {
      m.l2bufs[b].fills = m.l2bufs[b].drains = 1;
      continue;
    }
    size_t f = seq.find('d');
    // Only filled: the data goes nowhere, as with air-to-aie.
    if (f == std::string::npos) {
      L2Buf &lb = m.l2bufs[b];
      lb.sink = true;
      lb.fills = seq.size();
      lb.sinkSubs = subsOf[b].first.size();
      continue;
    }
    if (f == 0) {
      std::string subs;
      for (auto &k : subsOf[b].first)
        subs += " <@" + k.getKey().str();
      for (auto &k : subsOf[b].second)
        subs += " >@" + k.getKey().str();
      return "memtile buffer without both a fill and a drain (" + seq + subs +
             ")";
    }
    size_t round = seq.find('f', f);
    if (round == std::string::npos)
      round = seq.size();
    bool even = seq.size() % round == 0;
    for (size_t i = 0; even && i < seq.size(); ++i)
      even = seq[i] == seq[i % round];
    L2Buf &lb = m.l2bufs[b];
    if (!even) {
      // One fill a round, sent a different number of times: the fills carry
      // the counts, and the sends run as one ring.
      SmallVector<int> reads;
      bool oneFill = seq.back() == 'd' && subsOf[b].first.size() == 1 &&
                     subsOf[b].second.size() == 1 &&
                     air::getRefeedCount(lb.alloc.getOperation()) <= 1;
      for (size_t i = 0; oneFill && i < seq.size(); ++i) {
        if (seq[i] == 'f') {
          oneFill = i + 1 < seq.size() && seq[i + 1] == 'd';
          reads.push_back(0);
        } else {
          ++reads.back();
          oneFill = reads.back() <= (int)tm.getMaxLockValue();
        }
      }
      if (oneFill) {
        llvm::DenseMap<std::pair<int, int>, int> pairIdx;
        for (size_t i = 0; i < reads.size(); ++i) {
          std::pair<int, int> pr{reads[(i + reads.size() - 1) % reads.size()],
                                 reads[i]};
          auto [it, fresh] = pairIdx.try_emplace(pr, lb.fillReads.size());
          if (fresh)
            lb.fillReads.push_back(pr);
          lb.fillPairOf.push_back(it->second);
        }
        continue;
      }
      // Phases: the runs of fills and of drains, a run ending in drains.
      if (seq.back() != 'd' || air::getRefeedCount(lb.alloc.getOperation()) > 1)
        return std::string("memtile buffer used in uneven rounds");
      for (size_t i = 0; i < seq.size(); ++i)
        if (!i || seq[i] != seq[i - 1])
          lb.phases.push_back(1);
        else
          ++lb.phases.back();
      // (what passes between two phases fits a lock)
      for (size_t i = 0; i < lb.phases.size(); ++i) {
        int x = lb.phases[i], y = lb.phases[(i + 1) % lb.phases.size()];
        if (x / std::gcd(x, y) * y > (int)tm.getMaxLockValue())
          return std::string("memtile buffer used in uneven rounds");
      }
      continue;
    }
    lb.fills = f;
    lb.drains = round - f;
    // Several fills and several drains: the fills in turn, then the drains,
    // along a chain of locks.
    if (lb.fills > 1 && lb.drains > 1) {
      if (lb.drains > (int)tm.getMaxLockValue())
        return "memtile buffer filled and drained several times (" +
               std::to_string(lb.fills) + " and " + std::to_string(lb.drains) +
               ", @" + subsOf[b].first.begin()->getKey().str() + ")";
      lb.chain = true;
      continue;
    }
    // Filled once and sent more times than a lock counts, on one channel
    // each way, with no re-feed count: as air-to-aie's circular BDs do, a
    // fill per send, the stream bringing each.
    if (lb.fills == 1 && lb.drains > (int)tm.getMaxLockValue() &&
        subsOf[b].first.size() == 1 && subsOf[b].second.size() == 1 &&
        air::getRefeedCount(lb.alloc.getOperation()) <= 1)
      lb.drains = 1;
    lb.fillPairs = lb.fills > 1 && (subsOf[b].first.size() > 1 ||
                                    lb.fills > (int)tm.getMaxLockValue());
    lb.drainPairs = lb.drains > 1 && (subsOf[b].second.size() > 1 ||
                                      lb.drains > (int)tm.getMaxLockValue());
  }
  // Lock pairs, one per subchannel of the side that has several.
  for (auto [b, lb] : llvm::enumerate(m.l2bufs)) {
    if (!lb.fillPairs && !lb.drainPairs)
      continue;
    int rounds = useSeq[b].size() / (lb.fills + lb.drains);
    for (auto &[ek, seq] : seqs) {
      L2End &e = m.l2ends[ek];
      if (e.fill != lb.fillPairs)
        continue;
      unsigned bi = b;
      int n = llvm::count_if(seq, [&](const L2Op &o) { return o.first == bi; });
      if (n)
        lb.pairs.push_back({e.sub, n / std::max(rounds, 1)});
    }
  }
  // A phased buffer's op: its phase. A fill of a buffer sent a different
  // number of times each round: its counts.
  for (auto &[ek, seq] : seqs)
    for (L2Op &o : seq) {
      L2Buf &lb = m.l2bufs[o.first];
      if (!lb.fillReads.empty()) {
        // (the sends all alike)
        o.k = m.l2ends[ek].fill
                  ? lb.fillPairOf[llvm::count(
                        StringRef(useSeq[o.first]).take_front(o.pos), 'f')]
                  : 0;
        continue;
      }
      if (lb.phases.empty())
        continue;
      int at = 0, ph = 0;
      while (at + lb.phases[ph] <= o.pos)
        at += lb.phases[ph++];
      o.k = ph;
    }
  // A buffer whose alloc counts its sends a fill (air.refeed_count): the
  // sends the program shows, or one send standing for that many.
  for (auto [b, lb] : llvm::enumerate(m.l2bufs)) {
    int64_t n = air::getRefeedCount(lb.alloc.getOperation());
    if (n <= 1 || n == lb.drains)
      continue;
    if (lb.drains != 1 || n > (int64_t)tm.getMaxLockValue())
      return std::string("memtile buffer re-fed in a way not lowered here");
    lb.drains = n;
    if (lb.fills > 1) {
      lb.chain = true;
      lb.fillPairs = lb.drainPairs = false;
    }
    for (auto &[k, seq] : seqs) {
      if (m.l2ends[k].fill)
        continue;
      SmallVector<L2Op> out;
      for (L2Op &o : seq)
        out.append(o.first == b ? n : 1, o);
      seq = std::move(out);
    }
  }
  // Each end's BDs: the shortest period of its sequence.
  // (which fill or send of its round a BD is only matters to a buffer
  // whose fills pass it along a chain of locks; a counting pair takes
  // them alike)
  auto same = [&](const L2Op &x, const L2Op &y) {
    if (x.first != y.first ||
        (x.k != y.k && (m.l2bufs[x.first].chain || m.l2bufs[x.first].turns ||
                        !m.l2bufs[x.first].phases.empty() ||
                        !m.l2bufs[x.first].fillReads.empty())) ||
        x.second.offset != y.second.offset || x.second.len != y.second.len ||
        x.second.dims.size() != y.second.dims.size())
      return false;
    for (auto [a, b] : llvm::zip(x.second.dims, y.second.dims))
      if (a.size != b.size || a.stride != b.stride)
        return false;
    return true;
  };
  for (auto &[k, seq] : seqs) {
    // A host chain: its fills or sends of a dispatch as finite tasks, a run
    // of ops outside run-time loops once, a run-time loop's first trip
    // repeated as often as the loop runs (its second trip, expanded for the
    // locks, is the same BDs again).
    if (L2End &e = m.l2ends[k]; e.hostChain) {
      // The trips after the first take what the trip before them sent; the
      // first takes what came before the loop, which may be less: the
      // buffer's first fill then takes nothing (an equal acquire of the
      // lock's initial value, as air-to-aie's host chains), leaving the
      // difference, if that is what it would have taken.
      if (e.fill) {
        SmallVector<const L2Op *> t0, t1;
        for (const L2Op &o : seq)
          if (o.trip >= 0)
            (o.trip == 0 ? t0 : t1).push_back(&o);
        for (auto [a, c] : llvm::zip(t0, t1)) {
          L2Buf &lb = m.l2bufs[a->first];
          if (a->trip != 0 || c->trip != 1 || lb.fillReads.empty() ||
              a->k == c->k)
            continue;
          auto [p0, o0] = lb.fillReads[a->k];
          auto [p1, o1] = lb.fillReads[c->k];
          L2Op *first = nullptr;
          for (L2Op &o : seq)
            if (o.first == a->first) {
              first = &o;
              break;
            }
          if (o0 != o1 || !first || first->dyn || first->eqAcquire ||
              lb.fillReads[first->k].first != p1 - p0)
            return "@" + e.sub +
                   " host chain fills of the first trip unlike "
                   "the rest";
          first->eqAcquire = true;
        }
        if (t0.size() != t1.size())
          return "@" + e.sub + " host chain trips unlike";
      }
      SmallVector<L2Op> flat;
      for (const L2Op &o : seq) {
        if (o.trip == 0)
          continue;
        bool cont = !flat.empty() && e.taskLoops.back() == o.dyn &&
                    (o.dyn || e.tasks.back().second == 1);
        if (!cont) {
          e.tasks.push_back({0, 1});
          e.taskLoops.push_back(o.dyn);
        }
        ++e.tasks.back().first;
        flat.push_back(o);
      }
      // A unit that is a shorter run of BDs over and over (a buffer refed
      // several times a trip): that run, repeated.
      SmallVector<L2Op> ops;
      size_t at = 0;
      for (auto &[len, reps] : e.tasks) {
        size_t period = len;
        for (size_t p = 1; p < len; ++p) {
          if (len % p)
            continue;
          bool ok = true;
          for (size_t i = p; i < len && ok; ++i)
            ok = same(flat[at + i], flat[at + i % p]) &&
                 flat[at + i].hostChain == flat[at + i % p].hostChain &&
                 flat[at + i].eqAcquire == flat[at + i % p].eqAcquire;
          if (ok) {
            period = p;
            break;
          }
        }
        ops.append(flat.begin() + at, flat.begin() + at + period);
        reps *= len / period;
        at += len;
        len = period;
      }
      e.ops = std::move(ops);
      continue;
    }
    size_t n = seq.size(), period = n;
    for (size_t p = 1; p < n; ++p) {
      if (n % p)
        continue;
      bool ok = true;
      for (size_t i = p; i < n && ok; ++i)
        ok = same(seq[i], seq[i % p]);
      if (ok) {
        period = p;
        break;
      }
    }
    L2End &e = m.l2ends[k];
    e.ops.assign(seq.begin(), seq.begin() + period);
    // More BDs than a channel's pool holds: as runs of repeated units, if
    // they take far fewer; in a full ELF the device's reload re-arms them.
    unsigned poolBds = tm.getNumBDs(AIE::AIETileType::MemTile) / 2;
    // (a launch of one iteration: the tasks run once a load)
    int64_t launchIters = 1;
    for (int64_t x : m.launchSizes)
      launchIters *= x;
    // (nor with a loop folded to two trips: a ring repeats them, a task
    // would not)
    if (period <= poolBds || !outputElf || reruns || shared ||
        launchIters != 1 || foldedEnds.contains(k))
      continue;
    SmallVector<std::pair<unsigned, int64_t>> units;
    SmallVector<L2Op> flat;
    for (size_t i = 0; i < n;) {
      size_t bestP = 1;
      int64_t bestR = 1;
      for (size_t p = 1; p <= 8 && i + p <= n; ++p) {
        int64_t r = 1;
        while (i + (r + 1) * p <= n) {
          bool ok = true;
          for (size_t j = 0; j < p && ok; ++j)
            ok = same(seq[i + r * p + j], seq[i + j]);
          if (!ok)
            break;
          ++r;
        }
        if (r > 1 && r * (int64_t)p > bestR * (int64_t)bestP) {
          bestP = p;
          bestR = r;
        }
      }
      // (single BDs in a row: one unit run once)
      if (bestR == 1 && !units.empty() && units.back().second == 1) {
        units.back().first += 1;
      } else {
        units.push_back({(unsigned)bestP, bestR});
      }
      flat.append(seq.begin() + i, seq.begin() + i + bestP);
      i += bestP * bestR;
    }
    if (flat.size() * 2 > period)
      continue;
    e.ops = std::move(flat);
    e.tasks = std::move(units);
    reset = true;
  }
  // Sends a core starts: one descriptor, started as often as the core issues
  // it.
  for (auto &[k, ids] : issueIdsOf) {
    if (ids.size() == 1 && *ids.begin() < 0)
      continue;
    int64_t id = *ids.rbegin();
    if (m.coreIssues.lookup(id).empty() && !m.hostIssues.count(id))
      continue;
    L2End &e = m.l2ends[k];
    // (its sends in a round, the same transfer: one descriptor)
    if (llvm::all_of(e.ops, [&](const L2Op &o) {
          L2Op a = o, f = e.ops.front();
          a.k = f.k = 0;
          return same(a, f);
        }))
      e.ops.resize(1);
    if (ids.size() != 1 || e.fill || e.ops.size() != 1)
      return "@" + e.sub + " core-started memtile transfer not one BD";
    if (!e.ops.front().second.pads.empty())
      return "@" + e.sub + " core-started memtile transfer padded";
    e.issued = id;
  }
  return std::nullopt;
}

std::optional<std::string> Lowering::analyzeCores() {
  for (unsigned hi = 0; hi < m.herds.size(); ++hi) {
    Model::Herd &H = m.herds[hi];
    air::HerdOp herd = H.op;
    Block &hb = herd.getBody().front();
    auto ids = herd.getIds();
    auto szs = herd.getSize();
    for (int64_t tx = 0; tx < H.cols; ++tx) {
      for (int64_t ty = 0; ty < H.rows; ++ty) {
        Core c;
        c.herd = hi;
        c.tx = tx;
        c.ty = ty;
        c.col = H.col + tx;
        c.row = H.row + ty;
        c.env[ids[0]] = tx;
        c.env[ids[1]] = ty;
        c.env[szs[0]] = H.cols;
        c.env[szs[1]] = H.rows;
        for (auto [arg, v] : H.args)
          c.env[arg] = v;
        unsigned coreIdx = m.cores.size();
        // The block each channel op runs in, once affine.ifs are resolved.
        llvm::DenseMap<Operation *, Block *> blockOf;
        llvm::DenseMap<Block *, SmallVector<Operation *>> flats;
        // Channel ops under a branch on data.
        llvm::SmallPtrSet<Operation *, 8> underData;
        std::function<LogicalResult(Block &)> visit = [&](Block &b) {
          SmallVector<Operation *> &flat = flats[&b];
          if (failed(flatten(b, c.env, flat)))
            return failure();
          for (Operation *op : flat) {
            if (isa<air::ChannelInterface>(op))
              blockOf[op] = &b;
            // A branch on data runs one of its blocks: each is visited.
            bool decided = isa<affine::AffineIfOp>(op) ||
                           (isa<scf::IfOp, scf::IndexSwitchOp>(op) &&
                            takenBlock(op, c.env));
            if (isa<scf::IfOp, scf::IndexSwitchOp>(op) && !decided)
              op->walk([&](air::ChannelInterface ch) { underData.insert(ch); });
            for (Region &r : op->getRegions())
              if (!decided && !isa<air::ExecuteOp>(op))
                for (Block &nb : r)
                  if (failed(visit(nb)))
                    return failure();
          }
          return success();
        };
        if (failed(visit(hb)))
          return std::string("herd branch not decidable per tile, or channel "
                             "op under a data-dependent branch");
        // Rings in program order of their first op.
        SmallVector<Operation *> chOps;
        herd.getBody().walk([&](air::ChannelInterface op) {
          if (blockOf.count(op))
            chOps.push_back(op);
        });
        // npu_core_stream ends: a stream port of the core, the one the
        // channel names or the next free one; no DMA, buffer or lock.
        {
          std::string bad;
          std::map<std::pair<bool, int>, bool> portTaken;
          SmallVector<std::pair<Operation *, StringRef>> ends;
          herd.getBody().walk([&](air::ChannelEndInterface e) {
            Operation *op = e.getOperation();
            if (!isa<air::ChannelStreamGetOp, air::ChannelStreamPutOp>(op))
              return;
            for (Operation *q = op; q && q != herd; q = q->getParentOp()) {
              Operation *br = q->getParentOp();
              if (br &&
                  isa<affine::AffineIfOp, scf::IfOp, scf::IndexSwitchOp>(br)) {
                auto tb = takenBlock(br, c.env);
                if (!tb) {
                  bad = "core stream end under a branch on data";
                  return;
                }
                if (*tb != q->getBlock())
                  return;
              }
            }
            Sub s{e.getChanName(), {}, -1, ""};
            for (Value i : e.getIndices()) {
              auto x = evalIndex(i, c.env);
              if (!x) {
                bad = "core stream index not constant";
                return;
              }
              s.idx.push_back(*x);
            }
            if (H.inst >= 0 && m.segEnvs.size() > 1 &&
                !hostChans.contains(e.getChanName()))
              s.inst = H.inst;
            StringRef k = internSub(s);
            bool in = isa<air::ChannelStreamGetOp>(op);
            if (auto d = chanDecl.lookup(e.getChanName()))
              if (auto cp = d->getAttrOfType<IntegerAttr>("core_port"))
                portTaken[{in, (int)cp.getInt()}] = true;
            ends.push_back({op, k});
          });
          if (!bad.empty())
            return bad;
          llvm::StringMap<int> portOf; // (one end, taken more than once)
          for (auto [op, k] : ends) {
            bool in = isa<air::ChannelStreamGetOp>(op);
            if (auto it = portOf.find(k); it != portOf.end()) {
              m.streamPort[{coreIdx, op}] = it->second;
              continue;
            }
            auto &lv = in ? m.recvLevel : m.sendLevel;
            if (lv.count(k))
              return "@" + k.str() + " one end in two places";
            lv[k] = Level::L1;
            if (m.packetEnds.contains(k))
              return "@" + k.str() + " core stream as packets";
            int port = -1;
            auto d = chanDecl.lookup(
                cast<air::ChannelEndInterface>(op).getChanName());
            if (auto cp = d ? d->getAttrOfType<IntegerAttr>("core_port")
                            : IntegerAttr())
              port = cp.getInt();
            else
              for (int p = 0; port < 0; ++p)
                if (!portTaken[{in, p}])
                  port = p;
            portTaken[{in, port}] = true;
            int n = in ? tm.getNumDestSwitchboxConnections(
                             c.col, c.row, AIE::WireBundle::Core)
                       : tm.getNumSourceSwitchboxConnections(
                             c.col, c.row, AIE::WireBundle::Core);
            if (port >= n)
              return "@" + k.str() + " out of core stream ports";
            (in ? m.dst : m.src)[k] = Port{(int)c.col, (int)c.row, port, true};
            m.streamPort[{coreIdx, op}] = port;
            portOf[k] = port;
          }
        }
        for (Operation *o : chOps) {
          auto op = cast<air::ChannelInterface>(o);
          if (auto it = m.mmioData.find(op.getChanName());
              it != m.mmioData.end()) {
            auto a = allocOf(op.getMemref());
            if (!a || !herd->isAncestor(a) ||
                cast<MemRefType>(a.getType()).getNumElements() !=
                    it->second.getNumElements() ||
                !op.getMixedOffsets().empty())
              return std::string("npu_mmio receive not of a whole buffer");
            m.initOf[a] = it->second;
            continue;
          }
          auto s = subOf(op, c.env, H.inst);
          if (!s)
            return std::string("core subchannel index not constant");
          StringRef k = internSub(*s);
          if (isCascade(op)) {
            // A herd buffer, or a contiguous view of one.
            Value root = op.getMemref();
            while (auto v = root.getDefiningOp<ViewLikeOpInterface>())
              root = v.getViewSource();
            auto a = allocOf(root);
            if (!a || !herd->isAncestor(a) ||
                !memref::isStaticShapeAndContiguousRowMajor(
                    cast<MemRefType>(op.getMemref().getType())))
              return "@" + k.str() + " cascade buffer not in the herd";
            auto p = bdPattern(op, c.env);
            if (!p || !p->dims.empty())
              return "@" + k.str() + " cascade run not contiguous";
            auto et = cast<MemRefType>(op.getMemref().getType());
            int64_t chunk = llvm::divideCeil(tm.getAccumulatorCascadeSize(),
                                             et.getElementTypeBitWidth());
            if (p->len > chunk && p->len % chunk)
              return "@" + k.str() + " cascade run not whole chunks";
            Model::Cascade &cs = m.cascades[k];
            SmallVector<int> &ends =
                isa<air::ChannelPutOp>(o) ? cs.srcs : cs.dsts;
            if (!llvm::is_contained(ends, (int)coreIdx))
              ends.push_back(coreIdx);
            m.cascadeRun[{coreIdx, o}] = *p;
            continue;
          }
          // A receive the core starts itself.
          if (auto id = o->getAttrOfType<IntegerAttr>("air.device_issue")) {
            auto isu = m.coreIssues.lookup(id.getInt());
            if (!isu.empty() && llvm::all_of(isu, [&](air::ChannelIssueOp i) {
                  return herd->isAncestor(i);
                })) {
              if (!isa<air::ChannelGetOp>(o))
                return "@" + k.str() + " send a core starts";
              if (reruns)
                return "@" + k.str() + " started by its core in a loop of runs";
              auto a = allocOf(op.getMemref());
              if (!a || !herd->isAncestor(a))
                return "@" + k.str() +
                       " core-started receive not into a herd "
                       "buffer";
              auto p = bdPattern(op, c.env);
              if (!p || !p->pads.empty())
                return "@" + k.str() + " core-started receive pattern";
              SmallVector<Operation *> &flat = flats[blockOf[o]];
              Operation *anchor = nullptr;
              for (Operation *f : flat)
                if (!f->hasTrait<OpTrait::IsTerminator>())
                  anchor = f;
              // Unrolled copies of one receive share its descriptor.
              auto li = llvm::find_if(m.l1Issues, [&](Model::L1Issue &x) {
                return x.core == coreIdx && x.id == id.getInt();
              });
              if (li != m.l1Issues.end()) {
                if (li->sub != k || li->buf != a || !(li->pat == *p))
                  return "@" + k.str() + " core-started receives differ";
                li->ops.push_back(op);
                li->anchors.push_back(anchor);
                continue;
              }
              if (m.recvLevel.count(k))
                return "@" + k.str() + " one end in two places";
              m.recvLevel[k] = Level::L1;
              m.l1Issues.push_back(
                  {coreIdx, k.str(), id.getInt(), {op}, a, *p, {anchor}});
              continue;
            }
          }
          auto [it, fresh] = c.ringIdx.try_emplace(k, m.rings.size());
          if (fresh) {
            Ring r;
            r.core = coreIdx;
            r.sub = k.str();
            r.fill = isa<air::ChannelGetOp>(o);
            m.rings.push_back(r);
            auto &lv = r.fill ? m.recvLevel : m.sendLevel;
            if (lv.count(k))
              return "@" + k.str() + " one end in two places";
            lv[k] = Level::L1;
          }
          Ring &r = m.rings[it->second];
          if (r.fill != isa<air::ChannelGetOp>(o))
            return "@" + k.str() + " both put and get in a core";
          auto a = allocOf(op.getMemref());
          // An L1 operand of the herd that each core has its own copy of:
          // the operand's alloc stands for it.
          if (auto ba = dyn_cast<BlockArgument>(op.getMemref());
              !a && ba && ba.getOwner() == &herd.getBody().front()) {
            Value outer = herd.getTiedKernelOperand(ba);
            unsigned users = 0;
            for (Model::Herd &H2 : m.herds)
              if (H2.inst == H.inst && H2.op != herd)
                for (auto [x, y] : H2.l1)
                  users += y == outer;
            if (outer && users == 0 && !crossCore(herd, outer)) {
              if ((a = allocOf(outer)))
                c.argOf[a] = ba;
            } else if (outer && (a = allocOf(outer))) {
              // One the cores share: it goes on this core's tile, whose DMA
              // moves it, and on no other's.
              c.argOf[a] = ba;
              auto [it, fresh] = m.sharedDma.try_emplace(outer, coreIdx);
              if (!fresh && it->second != coreIdx)
                return "@" + k.str() +
                       " shared L1 buffer moved by the DMAs of two cores";
            }
          }
          if (!a || (!herd->isAncestor(a) && !c.argOf.count(a)))
            return "@" + k.str() + " core buffer not allocated in the herd";
          {
            auto p = bdPattern(op, c.env);
            if (!p)
              return "@" + k.str() + " core access pattern not constant";
            if (hasZeroStride(*p))
              return "@" + k.str() + " core BD with a stride-0 dim";
            // A fill writes within its slot; one that writes part of it
            // leaves the rest as it was, as with air-to-aie.
            if (r.fill &&
                !within(*p, cast<MemRefType>(a.getType()).getNumElements()))
              return "@" + k.str() + " core fill outside its buffer";
            r.pats.push_back(*p);
          }
          r.ops.push_back(op);
          r.bufs.push_back(a);
          r.times.push_back(r.fill ? 1 : air::getRefeedCount(op));
          r.maxTimes = std::max(r.maxTimes, r.times.back());
        }
        // Lock points. Each op of a ring is one visit of its slot. A fill's
        // visit serves the uses after its get, up to the slot's next get in
        // the same block; a drain's visit serves the uses after the slot's
        // previous put in the same block, up to its own put. Every use must be
        // served by a visit. Within one block, lock operations come in slot
        // order; a ring over several blocks has one slot and one pattern.
        // Fill rings taking turns on one buffer, each with that buffer only,
        // their gets in one block in turn.
        {
          SmallVector<unsigned> one;
          for (auto &[k, ri] : c.ringIdx) {
            Ring &r = m.rings[ri];
            if (r.fill && !r.ops.empty() &&
                llvm::all_of(
                    r.bufs,
                    [&](memref::AllocOp a) { return a == r.bufs.front(); }) &&
                llvm::none_of(r.ops, [&](air::ChannelInterface o) {
                  return underData.contains(o) ||
                         blockOf[o] != blockOf[r.ops.front()];
                }))
              one.push_back(ri);
          }
          for (unsigned a = 0; a < one.size(); ++a)
            for (unsigned b2 = a + 1; b2 < one.size(); ++b2) {
              Ring &x = m.rings[one[a]], &y = m.rings[one[b2]];
              if (x.chainNext >= 0 || y.chainNext >= 0 ||
                  x.bufs.front() != y.bufs.front() ||
                  blockOf[x.ops.front()] != blockOf[y.ops.front()])
                continue;
              auto &fl = flats[blockOf[x.ops.front()]];
              SmallVector<std::pair<unsigned, unsigned>> at; // position, ring
              for (Ring *r : {&x, &y})
                for (auto o : r->ops)
                  at.push_back({(unsigned)(llvm::find(fl, o.getOperation()) -
                                           fl.begin()),
                                r == &x ? one[a] : one[b2]});
              llvm::sort(at);
              bool turns = x.ops.size() == y.ops.size();
              for (unsigned i = 1; turns && i < at.size(); ++i)
                turns = at[i].second != at[i - 1].second;
              if (!turns)
                continue;
              x.chainNext = one[b2];
              y.chainNext = one[a];
              (at.front().second == one[a] ? x : y).chainFirst = true;
            }
        }
        // The herd's gets and puts on each buffer this tile runs, cascades
        // aside, in program order. (An op in a block of a branch this tile
        // does not take is not one.)
        auto runs = [&](Operation *u) {
          for (Operation *q = u; q && q != herd; q = q->getParentOp()) {
            Operation *br = q->getParentOp();
            if (br &&
                isa<affine::AffineIfOp, scf::IfOp, scf::IndexSwitchOp>(br))
              if (auto tb = takenBlock(br, c.env); tb && *tb != q->getBlock())
                return false;
          }
          return true;
        };
        std::optional<llvm::DenseMap<Operation *, SmallVector<Operation *>>>
            moves;
        auto movesOf = [&](memref::AllocOp a) -> ArrayRef<Operation *> {
          if (!moves) {
            moves.emplace();
            herd.walk([&](air::ChannelInterface g) {
              if (!isa<air::ChannelGetOp, air::ChannelPutOp>(g) || isCascade(g))
                return;
              if (runs(g))
                (*moves)[allocOf(g.getMemref())].push_back(g);
            });
          }
          auto it = moves->find(a);
          return it == moves->end() ? ArrayRef<Operation *>()
                                    : ArrayRef<Operation *>(it->second);
        };
        for (auto &[k, ri] : c.ringIdx) {
          Ring &r = m.rings[ri];
          // Ops under a branch on data: a run takes one block of the branch.
          // The DMA's BDs are those of the first block with ops of the ring;
          // any other such block must make the same transfers.
          if (llvm::none_of(r.ops, [&](air::ChannelInterface o) {
                return underData.contains(o);
              })) {
            for (unsigned i = 0; i < r.ops.size(); ++i)
              r.bdOps.push_back(i);
          } else if (auto seq = [&]() -> std::optional<SmallVector<unsigned>> {
                       // Gets in a loop, under branches its index decides:
                       // the fills in the order the turns take them.
                       if (!r.fill)
                         return std::nullopt;
                       llvm::DenseMap<Operation *, unsigned> at;
                       for (auto [i, o] : llvm::enumerate(r.ops))
                         at[o] = i;
                       SmallVector<unsigned> out;
                       bool inLoop = false;
                       std::function<bool(Block &, Env &)> walk =
                           [&](Block &blk, Env &env) {
                             for (Operation &op : blk) {
                               if (auto it = at.find(&op); it != at.end()) {
                                 out.push_back(it->second);
                                 continue;
                               }
                               bool has =
                                   op.walk([&](air::ChannelInterface o) {
                                       return at.count(o)
                                                  ? WalkResult::interrupt()
                                                  : WalkResult::advance();
                                     }).wasInterrupted();
                               if (!has)
                                 continue;
                               if (auto f = dyn_cast<scf::ForOp>(op)) {
                                 auto lb = evalIndex(f.getLowerBound(), env);
                                 auto ub = evalIndex(f.getUpperBound(), env);
                                 auto st = evalIndex(f.getStep(), env);
                                 if (!lb || !ub || !st || *st <= 0 || inLoop)
                                   return false;
                                 inLoop = true;
                                 for (int64_t t = *lb; t < *ub; t += *st) {
                                   env[f.getInductionVar()] = t;
                                   if (!walk(*f.getBody(), env))
                                     return false;
                                 }
                                 env.erase(f.getInductionVar());
                                 continue;
                               }
                               if (isa<scf::IfOp, scf::IndexSwitchOp,
                                       affine::AffineIfOp>(op)) {
                                 auto tb = takenBlock(&op, env);
                                 if (!tb)
                                   return false;
                                 if (*tb && !walk(**tb, env))
                                   return false;
                                 continue;
                               }
                               // (the ring's ops in another op's regions)
                               if (!isa<air::ExecuteOp>(op))
                                 return false;
                             }
                             return true;
                           };
                       Env env = c.env;
                       if (!walk(herd.getBody().front(), env) || !inLoop)
                         return std::nullopt;
                       // (filled ahead before the loop, refilled in it: a
                       // turn reads the slots filled last; else the slots
                       // take turns as other rings' do)
                       if (llvm::none_of(r.ops, [&](Operation *o) {
                             return o->getBlock() == &herd.getBody().front();
                           }))
                         return std::nullopt;
                       // (the slots strictly in turn: each turn of them
                       // takes every slot once, in one order, so the slot
                       // the DMA refills is the one filled longest ago)
                       SmallVector<Operation *> turn;
                       for (unsigned i : out) {
                         Operation *b = r.bufs[i];
                         if (llvm::is_contained(turn, b))
                           break;
                         turn.push_back(b);
                       }
                       if (turn.size() < 2 || out.size() % turn.size())
                         return std::nullopt;
                       for (auto [j, i] : llvm::enumerate(out))
                         if (r.bufs[i] != turn[j % turn.size()])
                           return std::nullopt;
                       return out;
                     }()) {
            r.bdOps = *seq;
            r.lineBuffer = true;
          } else {
            llvm::DenseMap<Operation *, unsigned> idxOf;
            for (auto [i, o] : llvm::enumerate(r.ops))
              idxOf[o] = i;
            bool differ = false;
            // Whether a branch on data can take its blocks in turn: on the
            // indices of loops around it alone, it does if the blocks it
            // takes, turn by turn, are those with the ring's ops in order,
            // round and round; on anything else (a herd operand the host
            // sets per run, a kernel's state in memory) the program decides,
            // as with air-to-aie.
            auto takesTurns = [&](Operation *br, ArrayRef<Block *> blocks) {
              SmallVector<scf::ForOp> loops;
              for (Operation *p = br->getParentOp(); p && p != herd;
                   p = p->getParentOp())
                if (auto f = dyn_cast<scf::ForOp>(p))
                  loops.insert(loops.begin(), f);
              llvm::DenseSet<Value> ivs;
              for (auto f : loops)
                ivs.insert(f.getInductionVar());
              bool onIndices = true;
              SmallVector<Value> work(br->getOperands().take_front(1));
              llvm::DenseSet<Value> seen;
              while (!work.empty()) {
                Value v = work.pop_back_val();
                if (!seen.insert(v).second || ivs.contains(v) ||
                    c.env.count(v) || isa<air::AsyncTokenType>(v.getType()))
                  continue;
                if (isa<BlockArgument>(v)) {
                  onIndices = false;
                  continue;
                }
                Operation *d = v.getDefiningOp();
                if (auto ex = dyn_cast<air::ExecuteOp>(d)) {
                  ex.walk([&](Operation *in) {
                    if (isa<memref::LoadOp, vector::TransferReadOp,
                            func::CallOp>(in))
                      onIndices = false;
                    for (Value x : in->getOperands())
                      if (!ex->isAncestor(x.getParentRegion()->getParentOp()))
                        work.push_back(x);
                  });
                  continue;
                }
                if (isa<memref::LoadOp, vector::TransferReadOp>(d))
                  onIndices = false;
                llvm::append_range(work, d->getOperands());
              }
              if (!onIndices)
                return true;
              Env env = c.env;
              int64_t turns = 0;
              unsigned next = 0;
              std::function<bool(unsigned)> run = [&](unsigned li) {
                if (li == loops.size()) {
                  auto tb = takenBlock(br, env);
                  if (!tb || ++turns > 100000)
                    return false;
                  auto it = llvm::find(blocks, *tb);
                  if (it == blocks.end())
                    return true; // (a block with none of the ring's ops)
                  if ((unsigned)(it - blocks.begin()) != next)
                    return false;
                  next = (next + 1) % blocks.size();
                  return true;
                }
                scf::ForOp f = loops[li];
                auto lb = evalIndex(f.getLowerBound(), env);
                auto ub = evalIndex(f.getUpperBound(), env);
                auto st = evalIndex(f.getStep(), env);
                if (!lb || !ub || !st || *st <= 0)
                  return false;
                for (int64_t t = *lb; t < *ub; t += *st) {
                  env[f.getInductionVar()] = t;
                  if (!run(li + 1))
                    return false;
                }
                env.erase(f.getInductionVar());
                return true;
              };
              return !loops.empty() && run(0) && next == 0;
            };
            std::function<SmallVector<unsigned>(Block &)> seqOf =
                [&](Block &blk) {
                  SmallVector<unsigned> out;
                  for (Operation &op : blk) {
                    if (auto it = idxOf.find(&op); it != idxOf.end()) {
                      out.push_back(it->second);
                      continue;
                    }
                    bool data = isa<scf::IfOp, scf::IndexSwitchOp>(op) &&
                                !takenBlock(&op, c.env);
                    SmallVector<SmallVector<unsigned>> alts;
                    SmallVector<Block *> altBlocks;
                    for (Region &rg : op.getRegions())
                      for (Block &nb : rg) {
                        SmallVector<unsigned> sub = seqOf(nb);
                        if (!data)
                          out.append(sub);
                        else if (!sub.empty()) {
                          alts.push_back(sub);
                          altBlocks.push_back(&nb);
                        }
                      }
                    if (alts.empty())
                      continue;
                    // Each block's transfers up to repetition: the DMA
                    // repeats its BDs.
                    auto period = [&](ArrayRef<unsigned> q) {
                      for (unsigned p = 1; p < q.size(); ++p) {
                        if (q.size() % p)
                          continue;
                        bool rep = true;
                        for (unsigned j = p; rep && j < q.size(); ++j)
                          rep = r.pats[q[j]] == r.pats[q[j - p]] &&
                                r.bufs[q[j]] == r.bufs[q[j - p]];
                        if (rep)
                          return SmallVector<unsigned>(q.take_front(p));
                      }
                      return SmallVector<unsigned>(q);
                    };
                    // Buffers each block allocates for itself, no other
                    // ring using them: one buffer serves both, as only one
                    // block runs.
                    auto ringOnly = [&](memref::AllocOp a) {
                      for (Value v : valuesOf(a))
                        for (Operation *u : v.getUsers())
                          if (isa<air::ChannelInterface>(u) && !idxOf.count(u))
                            return false;
                      return true;
                    };
                    // In a block, a buffer allocated only after an earlier
                    // one of its type is freed takes that one's place: the
                    // block never holds both.
                    SmallVector<std::pair<Operation *, Operation *>> aliases;
                    auto freedBefore = [&](memref::AllocOp x,
                                           memref::AllocOp y) {
                      Operation *d = nullptr;
                      for (Value v : valuesOf(x))
                        for (Operation *u : v.getUsers())
                          if (isa<memref::DeallocOp>(u))
                            d = u;
                      if (!d)
                        return false;
                      Operation *at = y;
                      while (at && !at->getBlock()->findAncestorOpInBlock(*d))
                        at = at->getParentOp();
                      if (!at)
                        return false;
                      Operation *da = at->getBlock()->findAncestorOpInBlock(*d);
                      return da != at && da->isBeforeInBlock(at);
                    };
                    bool samePats = true, shared = true;
                    auto compare = [&]() {
                      samePats = shared = true;
                      aliases.clear();
                      SmallVector<unsigned> pc = period(alts.front());
                      for (auto &alt : ArrayRef(alts).drop_front()) {
                        SmallVector<unsigned> ps = period(alt);
                        if (ps.size() != pc.size()) {
                          samePats = false;
                          break;
                        }
                        for (unsigned j = 0; j < ps.size(); ++j) {
                          memref::AllocOp x = r.bufs[ps[j]], y = r.bufs[pc[j]];
                          samePats &= r.pats[ps[j]] == r.pats[pc[j]];
                          if (x == y)
                            continue;
                          if (x.getType() == y.getType() &&
                              op.isProperAncestor(x) &&
                              op.isProperAncestor(y) && ringOnly(x) &&
                              ringOnly(y) &&
                              (!c.l1Alias.count(x) ||
                               c.l1Alias[x] == y.getOperation()))
                            aliases.push_back({x, y});
                          else
                            shared = false;
                        }
                      }
                    };
                    compare();
                    if (!samePats) {
                      for (auto &alt : alts) {
                        SmallVector<memref::AllocOp> seen;
                        for (unsigned j : alt) {
                          memref::AllocOp y = r.bufs[j];
                          for (memref::AllocOp x : seen)
                            if (x != y && x.getType() == y.getType() &&
                                ringOnly(x) && ringOnly(y) &&
                                !c.l1Alias.count(y) && freedBefore(x, y)) {
                              c.l1Alias[y] = x;
                              r.bufs[j] = x;
                              break;
                            }
                          if (!llvm::is_contained(seen, r.bufs[j]))
                            seen.push_back(r.bufs[j]);
                        }
                      }
                      compare();
                    }
                    if (!samePats) {
                      differ = true;
                      continue;
                    }
                    if (shared) {
                      for (auto [x, y] : aliases)
                        c.l1Alias[x] = y;
                      out.append(alts.front());
                      continue;
                    }
                    // Blocks taking turns on buffers of their own (ping-pong
                    // by a branch): the DMA serves them in block order, a
                    // lock pair per buffer.
                    // Blocks taking turns: the branch decided by the indices
                    // of loops around it alone, the blocks it takes, turn
                    // by turn, those with the ring's ops in order, round and
                    // round. Else the DMA cannot know which block runs.
                    if (!takesTurns(&op, altBlocks)) {
                      differ = true;
                      return out;
                    }
                    for (auto &alt : alts)
                      out.append(alt);
                    r.perSlot = true;
                  }
                  return out;
                };
            r.bdOps = seqOf(herd.getBody().front());
            for (auto &b : r.bufs)
              if (auto it = c.l1Alias.find(b); it != c.l1Alias.end())
                b = cast<memref::AllocOp>(it->second);
            if (differ)
              return "@" + k.str() + " core ops under a branch on data " +
                     "differ";
          }
          for (auto b : r.bufs)
            if (!llvm::is_contained(r.slotBufs, b))
              r.slotBufs.push_back(b);
          r.slots = r.slotBufs.size();
          if (r.lineBuffer) {
            // (the fills' BDs: the shortest run of slots that repeats)
            ArrayRef<unsigned> q = r.bdOps;
            r.period = q.size();
            for (unsigned p = 1; p < q.size(); ++p) {
              if (q.size() % p)
                continue;
              bool rep = true;
              for (unsigned j = p; rep && j < q.size(); ++j)
                rep = r.pats[q[j]] == r.pats[q[j - p]] &&
                      r.bufs[q[j]] == r.bufs[q[j - p]];
              if (rep) {
                r.period = p;
                break;
              }
            }
            r.oneBlock = false;
            for (auto op : r.ops)
              r.anchors.push_back(op);
            continue;
          }
          // Buffers that do not take turns: a lock pair per slot.
          if (r.bufs.size() % r.slots)
            r.perSlot = true;
          // A slot sent several times a put: the core takes and gives that
          // many credits; the DMA moves one a send.
          if (r.maxTimes > 1 &&
              (r.slots > 1 || r.maxTimes > (int)tm.getMaxLockValue()))
            return "@" + k.str() + " re-fed core send";
          for (unsigned i = r.slots; i < r.bufs.size(); ++i)
            if (r.bufs[i] != r.bufs[i - r.slots])
              r.perSlot = true;
          if (r.perSlot && r.maxTimes > 1)
            return "@" + k.str() + " re-fed core send";
          llvm::SetVector<Block *> blocks;
          for (auto op : r.ops)
            blocks.insert(blockOf[op]);
          // (the ops the DMA follows, in one block)
          r.oneBlock = true;
          for (unsigned i : r.bdOps)
            r.oneBlock &= blockOf[r.ops[i]] == blockOf[r.ops[r.bdOps[0]]];
          if (!r.bdOps.empty())
            r.bdBlock = blockOf[r.ops[r.bdOps[0]]];
          // Over several blocks, with several slots no block is inside
          // another (a turn may run on from one block into the next, as the
          // DMA's BDs do), and the patterns repeat with the slots.
          // The DMA's BDs: the shortest run of the transfers that repeats
          // to make them all.
          {
            ArrayRef<unsigned> q = r.bdOps;
            r.period = q.size();
            for (unsigned p = 1; p < q.size(); ++p) {
              if (q.size() % p)
                continue;
              bool rep = true;
              for (unsigned j = p; rep && j < q.size(); ++j)
                rep = r.pats[q[j]] == r.pats[q[j - p]] &&
                      r.bufs[q[j]] == r.bufs[q[j - p]];
              if (rep) {
                r.period = p;
                break;
              }
            }
          }
          if (blocks.size() > 1) {
            // Buffers taking turns keep their order whatever the blocks;
            // others must not nest.
            for (Block *blk : blocks)
              for (Block *other : blocks)
                if (r.slots > 1 && r.perSlot && other != blk &&
                    other->getParentOp()->isAncestor(blk->getParentOp()) &&
                    other->getParentOp() != blk->getParentOp())
                  return "@" + k.str() + " core ops in nested blocks";
            // A block makes whole runs of the BDs (the blocks of a branch on
            // data counting as the block the branch is in); else the BDs
            // are one per op, the blocks taking turns as with air-to-aie.
            auto outerBlock = [&](Operation *o) {
              Block *bl = blockOf[o];
              for (Operation *q = o->getParentOp(); q && q != herd;
                   q = q->getParentOp())
                if (isa<scf::IfOp, scf::IndexSwitchOp>(q) &&
                    !takenBlock(q, c.env))
                  bl = q->getBlock();
              return bl;
            };
            llvm::MapVector<Block *, unsigned> perBlock;
            for (unsigned i : r.bdOps)
              ++perBlock[outerBlock(r.ops[i])];
            for (auto &[_, n] : perBlock)
              if (n % r.period)
                r.period = r.bdOps.size();
          }
          // Fill rings taking turns: each get serves the uses up to the next
          // get of either; the core then frees the buffer to the other.
          if (r.chainNext >= 0) {
            Ring &o = m.rings[r.chainNext];
            Block *blk = blockOf[r.ops.front()];
            auto &fl = flats[blk];
            auto posOf = [&](Operation *op) -> int {
              for (Operation *t = op; t; t = t->getParentOp())
                if (auto it = llvm::find(fl, t); it != fl.end())
                  return it - fl.begin();
              return -1;
            };
            SmallVector<int> gets;
            for (Ring *q : {&r, &o})
              for (auto g : q->ops)
                gets.push_back(posOf(g));
            llvm::sort(gets);
            SmallVector<Value> vs{r.bufs.front().getResult()};
            if (auto e =
                    dyn_cast<air::ExecuteOp>(r.bufs.front()->getParentOp()))
              for (Value res : e.getResults())
                vs.push_back(res);
            addViews(vs);
            SmallVector<int> uses;
            for (unsigned i = 0; i < vs.size(); ++i)
              for (Operation *u : vs[i].getUsers()) {
                if (isa<ViewLikeOpInterface, memref::DeallocOp,
                        air::ExecuteTerminatorOp>(u) ||
                    llvm::is_contained(r.ops, u) ||
                    llvm::is_contained(o.ops, u))
                  continue;
                int p = posOf(u);
                if (p < 0 || p < gets.front())
                  return "@" + k.str() + " slot used outside its gets";
                uses.push_back(p);
              }
            r.slotBufs.assign(1, r.bufs.front());
            r.slots = 1;
            for (auto g : r.ops) {
              int at = posOf(g), end = (int)fl.size();
              for (int q : gets)
                if (q > at) {
                  end = q;
                  break;
                }
              int last = at;
              for (int u : uses)
                if (u > at && u < end)
                  last = std::max(last, u);
              r.anchors.push_back(fl[last]);
            }
            continue;
          }
          llvm::DenseMap<Operation *, std::pair<Block *, unsigned>> pos;
          for (Block *blk : blocks)
            for (auto [i, o] : llvm::enumerate(flats[blk]))
              pos[o] = {blk, i};
          // Other channels' gets and puts on a slot of this ring: the slot
          // passes between them in turn, each ring with its own lock pair,
          // as air-to-aie's do.
          // A buffer several channels move, in turn: each ring takes it at
          // its own transfers, and the core's uses between them rely on
          // the program's order, as with air-to-aie.
          auto sharedBuf = [&](memref::AllocOp a) {
            llvm::StringSet<> chans;
            for (Operation *g : movesOf(a))
              chans.insert(cast<air::ChannelInterface>(g).getChanName());
            return chans.size() > 1;
          };
          auto othersInto = [&](memref::AllocOp a) {
            SmallVector<Operation *> gs;
            StringRef own =
                cast<air::ChannelInterface>(r.ops.front()).getChanName();
            for (Operation *g : movesOf(a))
              if (!llvm::is_contained(r.ops, g) &&
                  cast<air::ChannelInterface>(g).getChanName() != own)
                gs.push_back(g);
            return gs;
          };
          // The uses of each slot, as (block, position) of their top-level op.
          llvm::DenseMap<Operation *, SmallVector<std::pair<Block *, unsigned>>>
              usesOf;
          for (auto a : ArrayRef(r.slotBufs)) {
            SmallVector<Value> vs;
            // The slot's buffer, and those of other blocks of a branch on
            // data it stands for.
            for (auto [x, y] : c.l1Alias)
              if (y == a.getOperation() || x == a.getOperation())
                vs.push_back(x->getResult(0));
            // (a herd's own L1 operand: the uses of the herd's argument)
            if (Value arg = c.argOf.lookup(a))
              vs.push_back(arg);
            else
              vs.push_back(a.getResult());
            for (unsigned i = 0, n = vs.size(); i < n; ++i)
              if (auto e = vs[i].getDefiningOp()
                               ? dyn_cast<air::ExecuteOp>(
                                     vs[i].getDefiningOp()->getParentOp())
                               : air::ExecuteOp())
                for (Value res : e.getResults())
                  vs.push_back(res);
            addViews(vs);
            auto &uses = usesOf[a];
            for (Value v : vs)
              for (Operation *u : v.getUsers()) {
                if (isa<memref::DeallocOp, ViewLikeOpInterface,
                        air::ExecuteTerminatorOp>(u))
                  continue;
                // A use in a branch this tile does not take is not one.
                bool notRun = false;
                for (Operation *q = u; q && !notRun; q = q->getParentOp()) {
                  Operation *br = q->getParentOp();
                  if (br &&
                      isa<affine::AffineIfOp, scf::IfOp, scf::IndexSwitchOp>(
                          br))
                    if (auto tb = takenBlock(br, c.env))
                      notRun = *tb != q->getBlock();
                }
                if (notRun)
                  continue;
                Operation *t = u;
                while (t && !pos.count(t))
                  t = t->getParentOp();
                if (!t) {
                  // A read after the loop all the sends are in: it runs on
                  // as the DMA reads the slot too, as after a block's last
                  // put.
                  Operation *loop = blocks.size() == 1
                                        ? blocks.front()->getParentOp()
                                        : nullptr;
                  Operation *at = u;
                  while (at && loop && at->getBlock() != loop->getBlock())
                    at = at->getParentOp();
                  auto eff = dyn_cast<MemoryEffectOpInterface>(u);
                  bool reads = eff && !eff.hasEffect<MemoryEffects::Write>() &&
                               !eff.hasEffect<MemoryEffects::Free>();
                  if (!r.fill && loop && isa<scf::ForOp>(loop) && at &&
                      loop->isBeforeInBlock(at) && reads)
                    continue;
                  // A fill's slot the core reuses after the loop the gets
                  // are in, up to a send of it: the send's ring takes it
                  // before the loop, as air-to-aie's does.
                  if (r.fill && loop && isa<scf::ForOp>(loop) && at &&
                      loop->isBeforeInBlock(at) &&
                      llvm::any_of(
                          loop->getBlock()->getOperations(), [&](Operation &o) {
                            auto put = dyn_cast<air::ChannelPutOp>(&o);
                            return put &&
                                   (at == &o || at->isBeforeInBlock(&o)) &&
                                   llvm::is_contained(vs, put.getMemref());
                          }))
                    continue;
                  // A write before the loop a block of sends is in.
                  bool before = false;
                  for (Block *rb : blocks) {
                    auto l = dyn_cast<scf::ForOp>(rb->getParentOp());
                    if (r.fill || !l)
                      continue;
                    Operation *w = u;
                    while (w && w->getBlock() != l->getBlock())
                      w = w->getParentOp();
                    if (!w || !w->isBeforeInBlock(l))
                      continue;
                    auto [it, fresh] = r.preLoop.try_emplace(l, w);
                    if (!fresh && w->isBeforeInBlock(it->second))
                      it->second = w;
                    before = true;
                    break;
                  }
                  if (before)
                    continue;
                  if (sharedBuf(a))
                    continue;
                  // A use after another channel's get on the slot, or before
                  // its put, in that op's block: that ring serves it.
                  if (llvm::any_of(othersInto(a), [&](Operation *g) {
                        Block *gb = g->getBlock();
                        Operation *ua = gb->findAncestorOpInBlock(*u);
                        if (!ua || ua == g)
                          return ua != nullptr;
                        return isa<air::ChannelGetOp>(g)
                                   ? g->isBeforeInBlock(ua)
                                   : ua->isBeforeInBlock(g);
                      }))
                    continue;
                  return "@" + k.str() + " slot used outside its ring's block";
                }
                uses.push_back(pos[t]);
              }
          }
          // Per op, the next (fill) or previous (drain) visit of its slot in
          // its block.
          SmallVector<int> bound(r.ops.size());
          for (unsigned vi = 0; vi < r.ops.size(); ++vi) {
            auto [blk, at] = pos[r.ops[vi]];
            bound[vi] = r.fill ? flats[blk].size() : -1;
            // (another channel's get into the slot bounds this visit too; its
            // sends do not, as several rings may send one slot)
            for (Operation *g : othersInto(r.bufs[vi]))
              if (Operation *o = isa<air::ChannelGetOp>(g)
                                     ? blk->findAncestorOpInBlock(*g)
                                     : nullptr)
                if (pos.count(o) && pos[o].first == blk) {
                  if (r.fill && pos[o].second > at)
                    bound[vi] = std::min<int>(bound[vi], pos[o].second);
                  if (!r.fill && pos[o].second < at)
                    bound[vi] = std::max<int>(bound[vi], pos[o].second);
                }
            for (unsigned vj = 0; vj < r.ops.size(); ++vj) {
              if (vj == vi || r.bufs[vj] != r.bufs[vi])
                continue;
              // The visit, or the op of this block that holds it.
              Operation *o = r.ops[vj];
              while (o && !(pos.count(o) && pos[o].first == blk))
                o = o->getParentOp();
              if (!o)
                continue;
              unsigned aj = pos[o].second;
              if (r.fill && aj > at)
                bound[vi] = std::min<int>(bound[vi], aj);
              if (!r.fill && aj < at)
                bound[vi] = std::max<int>(bound[vi], aj);
            }
          }
          llvm::DenseSet<std::pair<Block *, unsigned>> served;
          llvm::DenseMap<Block *, int> prev;
          bool perSlotBefore = r.perSlot;
          for (unsigned vi = 0; vi < r.ops.size(); ++vi) {
            auto [blk, at] = pos[r.ops[vi]];
            int edge = at;
            for (auto [ub, up] : usesOf[r.bufs[vi]]) {
              if (ub != blk)
                continue;
              bool in = r.fill ? (up >= at && (int)up < bound[vi])
                               : ((int)up > bound[vi] && up <= at);
              if (!in)
                continue;
              served.insert({ub, up});
              edge = r.fill ? std::max<int>(edge, up) : std::min<int>(edge, up);
            }
            // Lock operations out of slot order: a lock pair per slot, so
            // that a slot is taken only when the DMA has freed it.
            auto [pit, _] = prev.try_emplace(blk, -1);
            if (edge < pit->second)
              r.perSlot = true;
            pit->second = std::max(pit->second, edge);
            r.anchors.push_back(flats[blk][edge]);
            r.edges.push_back(edge);
          }
          r.outOfOrder = r.perSlot && !perSlotBefore && blocks.size() == 1;
          // Uses of a sent slot after its last put in the block run on as
          // the DMA reads it, as with air-to-aie; the next acquire waits for
          // the DMA.
          llvm::DenseMap<std::pair<Operation *, Block *>, unsigned> lastPut;
          for (auto [vi, op] : llvm::enumerate(r.ops)) {
            auto [blk, at] = pos[op];
            unsigned &lp = lastPut[{r.bufs[vi].getOperation(), blk}];
            lp = std::max(lp, at);
          }
          for (auto a : ArrayRef(r.slotBufs))
            for (auto u : usesOf[a]) {
              if (served.count(u))
                continue;
              if (sharedBuf(a))
                continue;
              // (after another channel's get on the slot, or before its put,
              // in its block)
              if (llvm::any_of(othersInto(a), [&](Operation *g) {
                    Operation *ga = u.first->findAncestorOpInBlock(*g);
                    if (!ga || !pos.count(ga) || pos[ga].first != u.first)
                      return false;
                    return isa<air::ChannelGetOp>(g)
                               ? pos[ga].second <= u.second
                               : pos[ga].second >= u.second;
                  }))
                continue;
              if (!r.fill) {
                auto it = lastPut.find({a.getOperation(), u.first});
                if (it != lastPut.end() && u.second > it->second)
                  continue;
              }
              return "@" + k.str() +
                     (r.fill ? " slot used before its get"
                             : " slot used after its put");
            }
        }
        // A buffer belongs to one ring at most, but for a relay (a fill ring
        // and a drain ring over the same slots in the same order, which the
        // core uses for nothing but those gets and puts) and for drain rings
        // that each send it: the core takes each ring's slot before writing
        // it, and each DMA frees its own.
        llvm::DenseMap<Operation *, unsigned> ringOfBuf;
        for (auto &[_, ri] : c.ringIdx) {
          Ring &r = m.rings[ri];
          for (auto a : ArrayRef(r.slotBufs)) {
            auto [it, fresh] = ringOfBuf.try_emplace(a, ri);
            if (fresh)
              continue;
            Ring &o = m.rings[it->second];
            if (!r.fill && !o.fill)
              continue;
            if (r.chainNext == (int)it->second)
              continue;
            // Two channels on one slot in turn, each with its pair, where
            // the slot is no relay: the transfers keep their own order, as
            // with air-to-aie.
            // (one buffer in common; a ring with others gets a pair per
            // slot)
            unsigned common =
                llvm::count_if(r.slotBufs, [&](memref::AllocOp b) {
                  return llvm::is_contained(o.slotBufs, b);
                });
            auto canSplit = [](Ring &x) {
              return x.slots == 1 || (x.maxTimes == 1 && x.relayOf < 0 &&
                                      !x.relayed && x.chainNext < 0);
            };
            bool ownPairs = common == 1 && canSplit(r) && canSplit(o);
            auto split = [&]() {
              for (Ring *x : {&r, &o})
                if (x->slots > 1)
                  x->perSlot = true;
            };
            if (r.fill && o.fill && ownPairs) {
              split();
              continue;
            }
            Ring &f = r.fill ? r : o, &d = r.fill ? o : r;
            unsigned di = r.fill ? it->second : ri;
            unsigned fi = r.fill ? ri : it->second;
            // A fill's one slot that the core reuses after the loop its
            // gets are in and sends from there: each ring keeps its pair,
            // the send's taking the slot before the loop, as air-to-aie's
            // does.
            if (f.fill != d.fill && f.slots == 1 && d.slots == 1 &&
                f.slotBufs == d.slotBufs) {
              Block *fb = blockOf.lookup(f.ops.front());
              auto loop =
                  fb ? dyn_cast<scf::ForOp>(fb->getParentOp()) : scf::ForOp();
              if (loop &&
                  llvm::all_of(
                      f.ops,
                      [&](Operation *o) { return blockOf.lookup(o) == fb; }) &&
                  llvm::all_of(d.ops, [&](Operation *o) {
                    Operation *a = loop->getBlock()->findAncestorOpInBlock(*o);
                    return blockOf.lookup(o) == loop->getBlock() && a &&
                           loop->isBeforeInBlock(a);
                  }))
                continue;
            }
            // (some of the fill's slots only: those it relays)
            bool partial =
                f.fill != d.fill && !d.perSlot && d.relayOf < 0 &&
                (f.slots != d.slots ||
                 !llvm::equal(ArrayRef(f.slotBufs), ArrayRef(d.slotBufs))) &&
                llvm::all_of(d.slotBufs, [&](memref::AllocOp a) {
                  return llvm::is_contained(f.slotBufs, a);
                });
            if (!partial &&
                (f.fill == d.fill || f.slots != d.slots ||
                 !llvm::equal(ArrayRef(f.slotBufs), ArrayRef(d.slotBufs)))) {
              if (ownPairs) {
                split();
                continue;
              }
              return "core buffer in two rings (@" + f.sub + ", @" + d.sub +
                     ")";
            }
            bool other = false; // a use outside the relay's windows
            // The core's own uses of the slots: each between a get and the
            // put after it, in the block they run in, while the core holds
            // the slot.
            Block *gb = blockOf.lookup(d.ops.front());
            SmallVector<std::pair<unsigned, bool>> marks; // position, get?
            auto posIn = [&](Operation *op) -> std::optional<unsigned> {
              auto &fl = flats[gb];
              for (Operation *t = op; t; t = t->getParentOp())
                if (auto it = llvm::find(fl, t); it != fl.end())
                  return it - fl.begin();
              return std::nullopt;
            };
            bool window = gb != nullptr;
            for (auto [fi2, o] : llvm::enumerate(f.ops))
              if (llvm::is_contained(d.slotBufs, f.bufs[fi2]))
                if (window &= blockOf.lookup(o) == gb)
                  marks.push_back({*posIn(o), true});
            for (auto o : d.ops)
              if (window &= blockOf.lookup(o) == gb)
                marks.push_back({*posIn(o), false});
            llvm::sort(marks);
            for (auto [i, mk] : llvm::enumerate(marks))
              window &= mk.second == (i % 2 == 0);
            window &= marks.size() % 2 == 0;
            auto held = [&](Operation *u) {
              if (!window)
                return false;
              auto p = posIn(u);
              if (!p)
                return false;
              for (unsigned i = 0; i + 1 < marks.size(); i += 2)
                if (marks[i].first < *p && *p < marks[i + 1].first)
                  return true;
              return false;
            };
            for (auto b : ArrayRef(d.slotBufs)) {
              // (a herd's own L1 operand: the uses of the herd's argument)
              SmallVector<Value> vs;
              if (Value arg = c.argOf.lookup(b)) {
                vs.push_back(arg);
              } else {
                vs.push_back(b.getResult());
                if (auto e = dyn_cast<air::ExecuteOp>(b->getParentOp()))
                  for (Value res : e.getResults())
                    vs.push_back(res);
              }
              addViews(vs);
              for (unsigned i = 0; i < vs.size(); ++i)
                for (Operation *u : vs[i].getUsers()) {
                  if (isa<ViewLikeOpInterface, memref::DeallocOp,
                          air::ExecuteTerminatorOp>(u))
                    continue;
                  if (!llvm::is_contained(f.ops, u) &&
                      !llvm::is_contained(d.ops, u) && !held(u)) {
                    if (!ownPairs)
                      return "core buffer in two rings (@" + f.sub + ", @" +
                             d.sub + ")";
                    other = true;
                  }
                }
            }
            // (no relay: the core uses the slot between them)
            if (other) {
              split();
              continue;
            }
            if (partial) {
              // The fill's slots each a lock pair: the drain frees the ones
              // it relays, the core the others.
              f.perSlot = true;
              f.relayedBufs.assign(d.slotBufs.begin(), d.slotBufs.end());
              d.relayOf = fi;
              (void)di;
              break;
            }
            if (f.perSlot || d.perSlot)
              return std::string("relay with a lock pair per slot");
            d.relayOf = fi;
            f.relayed = true;
            (void)di;
            break;
          }
        }
        m.cores.push_back(std::move(c));
      }
    }
  }
  return std::nullopt;
}

std::optional<std::string> Lowering::analyzeShim() {
  llvm::SmallPtrSet<Value, 8> ivs;
  for (Value iv : m.launch.getIds())
    ivs.insert(iv);
  std::optional<std::string> err;
  // Subchannels fed by several host ops in one launch iteration: their tasks
  // keep the launch dims outside, so that each iteration's ops run in order.
  llvm::StringSet<> multiSite;
  // One host transfer, with the enclosing scf.parallel ids fixed by `env`.
  std::function<void(air::ChannelInterface, const Env &)> one =
      [&](air::ChannelInterface op, const Env &env) {
        auto fail = [&](const char *why) { err = std::string(why); };
        auto s = subOf(op, env);
        if (!s)
          return fail("host subchannel index not constant");
        StringRef k = internSub(*s);
        ShimTask t;
        t.op = op;
        t.sub = k.str();
        t.isPut = isa<air::ChannelPutOp>(op.getOperation());
        auto &lv = t.isPut ? m.sendLevel : m.recvLevel;
        if (auto l = lv.find(k); l != lv.end() && l->second != Level::L3)
          return fail("one end at two levels");
        lv[k] = Level::L3;
        auto arg = dyn_cast<BlockArgument>(op.getMemref());
        if (!arg || arg.getOwner() != &m.launch.getBody().front())
          return fail("host buffer not a launch argument");
        // Launch block arguments: ids, sizes, then kernel operands.
        unsigned nIds = m.launch.getIds().size();
        Value outerOperand =
            m.launch.getKernelOperands()[arg.getArgNumber() - 2 * nIds];
        auto base = hostBase(outerOperand, m.func);
        if (!base)
          return fail("host buffer not a function argument or a view of one");
        t.argIndex = base->index;
        if (getElementTypeOrSelf(base->type) !=
            getElementTypeOrSelf(outerOperand.getType()))
          return fail("host view of another element type");
        if (op->hasAttr("air.direct_phantom")) {
          t.phantom = true;
          t.offset = 0;
          t.bdDims = {Dim{1, 1}};
          m.tasks.push_back(t);
          return;
        }
        auto bt = cast<BaseMemRefType>(op.getMemref().getType());
        // Dimensions, outermost first: launch ids, enclosing loops, the
        // pattern.
        SmallVector<scf::ForOp> loops;
        for (Operation *p = op->getParentOp(); p != m.launch;
             p = p->getParentOp())
          if (auto f = dyn_cast<scf::ForOp>(p)) {
            // (the host loop is the sequence's: a trip's task, its offsets
            // in the trip index computed there)
            if (f == m.hostLoop)
              t.inHostLoop = true;
            else
              loops.insert(loops.begin(), f);
          }
        // Launch ids `env` fixes are constants here.
        llvm::SmallPtrSet<Value, 8> allIvs;
        for (Value iv : ivs)
          if (!env.count(iv))
            allIvs.insert(iv);
        for (auto f : loops)
          allIvs.insert(f.getInductionVar());
        SmallVector<int64_t> sizes, strides;
        SmallVector<OpFoldResult> offs = op.getMixedOffsets();
        if (op.getMixedSizes().empty()) {
          auto mt = dyn_cast<MemRefType>(bt);
          auto rs = mt ? rowMajorStrides(mt) : std::nullopt;
          if (!rs)
            return fail("whole host buffer of unknown shape");
          sizes.assign(mt.getShape().begin(), mt.getShape().end());
          strides = *rs;
        } else {
          auto ms = op.getMixedSizes();
          auto mst = op.getMixedStrides();
          // Dims inside a run-time count of blocks: part of the one run.
          bool inRun = false;
          for (auto [d, v] : llvm::enumerate(ms)) {
            if (inRun) {
              sizes.push_back(1);
              continue;
            }
            auto c = getConstantIntValue(v);
            if (!c)
              c = evalIndex(cast<Value>(v), env);
            // A run-time count of the contiguous block the inner dims make,
            // the outer dims of one: one run of that many blocks.
            bool run = !c;
            int64_t unit = 1;
            for (int i = (int)ms.size() - 1; run && i >= (int)d; --i) {
              auto st = getConstantIntValue(mst[i]);
              run = st && *st == unit;
              if (i > (int)d) {
                auto n = getConstantIntValue(ms[i]);
                run &= n.has_value();
                if (run)
                  unit *= *n;
              }
            }
            // (Outer dims of the innermost run stay dims of the task; one of
            // more than one element becomes the BD's iteration.)
            std::optional<Dim> runIter;
            unsigned runIterAt = 0;
            for (unsigned i = 0; run && d + 1 < ms.size() && i < d; ++i) {
              auto n = getConstantIntValue(ms[i]);
              if (!n && isa<Value>(ms[i]))
                n = evalIndex(cast<Value>(ms[i]), env);
              auto st = getConstantIntValue(mst[i]);
              if (n && *n > 1 && st && !runIter) {
                runIter = Dim{*n, *st};
                runIterAt = i;
                continue;
              }
              run = n == 1;
            }
            if (run) {
              Value len = cast<Value>(v);
              int64_t lsc, lad;
              BlockArgument lfa = outputElf
                                      ? affineInFuncArg(len, lsc, lad, env)
                                      : BlockArgument();
              if (lfa && lsc * unit > 0 && lad * unit >= 0) {
                // A scratchpad parameter of a function argument: the BD moves
                // `lenBase` elements plus `lenUnit` per unit of it.
                t.lenArg = lfa.getArgNumber();
                t.lenUnit = lsc * unit;
                t.lenBase = lad * unit;
              } else {
                // (else computed by the sequence, as air-to-aie's is)
                IRMapping none;
                if (failed(seqValue(len, env, nullptr, none)))
                  return fail("host transfer size not computable at run time");
              }
              t.dynLen = len;
              t.dynUnit = unit;
              t.dynEnv = env;
              c = 1;
              inRun = true;
              if (runIter) {
                // (the outer dim's place in the sizes: one, its runs are
                // the task's)
                sizes[runIterAt] = 1;
                t.runIter = runIter;
              }
              // The host keeps the length within the buffer's dim.
              if (auto mt = dyn_cast<MemRefType>(bt);
                  mt && mt.getRank() == (int64_t)ms.size() &&
                  !mt.isDynamicDim(d)) {
                int64_t sc, ad;
                if (BlockArgument fa = affineInFuncArg(len, sc, ad, env))
                  t.lenBound = {(int64_t)fa.getArgNumber(), sc * unit,
                                ad * unit, mt.getDimSize(d) * unit};
              }
            }
            // A run-time count of the outermost dim: the task repeats over
            // it, up to the dim's extent in the buffer.
            if (!c && d == 0 && ms.size() > 1 && !t.dynLen) {
              auto mt = dyn_cast<MemRefType>(bt);
              if (!mt || mt.getRank() != (int64_t)ms.size() ||
                  mt.isDynamicDim(0))
                return fail("host transfer size not constant");
              // (affine in an argument, which the host keeps in range)
              Value n = cast<Value>(v);
              int64_t sc, ad;
              BlockArgument fa = affineInFuncArg(n, sc, ad, env);
              if (!fa || sc <= 0)
                return fail("run-time host repeat count not affine");
              t.repArg = fa.getArgNumber();
              t.repScale = sc;
              t.repAddend = ad;
              if (!outputElf) {
                IRMapping none;
                if (failed(seqValue(n, env, nullptr, none)))
                  return fail("host transfer size not computable at run time");
              }
              t.dynRep = n;
              t.dynEnv = env;
              c = mt.getDimSize(0);
            }
            if (!c)
              return fail("host transfer size not constant");
            sizes.push_back(*c);
          }
          for (OpFoldResult v : op.getMixedStrides()) {
            auto c = getConstantIntValue(v);
            if (!c)
              return fail("host transfer stride not constant");
            strides.push_back(*c);
          }
        }
        Lin total;
        // Offsets align with the innermost dims (missing outer ones are 0).
        if (offs.size() > strides.size())
          return fail("host transfer with more offsets than dims");
        size_t skip = strides.size() - offs.size();
        for (unsigned d = 0; d < offs.size(); ++d) {
          std::optional<Lin> l;
          if (auto c = getConstantIntValue(offs[d])) {
            l = Lin();
            l->base = *c;
          } else {
            if (auto c = evalIndex(cast<Value>(offs[d]), env)) {
              l = Lin();
              l->base = *c;
            } else {
              l = linearize(cast<Value>(offs[d]), allIvs, &env);
            }
          }
          if (!l) {
            // A value known at run time: computed by the sequence, or in ELF
            // output a scratchpad parameter of a function argument.
            Value ov = cast<Value>(offs[d]);
            int64_t sc, ad;
            if (outputElf) {
              BlockArgument fa = affineInFuncArg(ov, sc, ad, env);
              if (fa && t.offArg < 0) {
                t.offArg = fa.getArgNumber();
                t.offScale = sc * strides[skip + d];
                total.base += ad * strides[skip + d];
                continue;
              }
              // (else computed by the sequence, as air-to-aie's is)
            }
            IRMapping none;
            if (failed(seqValue(ov, env, nullptr, none))) {
              // Linear in the loops' indices over a base known at run time
              // (arguments, the host loop's trip): the loops' terms are
              // dims, each run-time leaf times its coefficient the sequence
              // adds.
              llvm::SmallPtrSet<Value, 8> leaves(allIvs.begin(), allIvs.end());
              SmallVector<Value> rt;
              std::function<void(Value)> collect = [&](Value x) {
                if (leaves.contains(x) || env.count(x))
                  return;
                if (isa<BlockArgument>(x)) {
                  IRMapping n2;
                  if (succeeded(seqValue(x, env, nullptr, n2))) {
                    leaves.insert(x);
                    rt.push_back(x);
                  }
                  return;
                }
                if (Operation *dd = x.getDefiningOp())
                  for (Value o : dd->getOperands())
                    collect(o);
              };
              collect(ov);
              std::optional<Lin> ml;
              if (!outputElf && !rt.empty())
                ml = linearize(ov, leaves, &env);
              if (!ml)
                return fail("host transfer offset not affine");
              total.base += ml->base * strides[skip + d];
              for (auto &[iv, c] : ml->coef) {
                if (llvm::is_contained(rt, iv))
                  t.dynOff.push_back({iv, c * strides[skip + d]});
                else
                  total.coef[iv] += c * strides[skip + d];
              }
              t.dynEnv = env;
              continue;
            }
            t.dynOff.push_back({ov, strides[skip + d]});
            t.dynEnv = env;
            continue;
          }
          total.base += l->base * strides[skip + d];
          for (auto &[iv, c] : l->coef)
            total.coef[iv] += c * strides[skip + d];
        }
        // Loop and pattern dims, merged where contiguous; then launch dims,
        // kept whole so that tasks order by launch iteration.
        SmallVector<Dim> inner;
        for (auto f : loops) {
          int64_t lb = *constIndex(f.getLowerBound());
          int64_t ub = *constIndex(f.getUpperBound());
          int64_t st = *constIndex(f.getStep());
          int64_t c = total.coef.lookup(f.getInductionVar());
          total.base += c * lb;
          inner.push_back({ub > lb ? (ub - lb + st - 1) / st : 0, c * st});
        }
        for (unsigned d = 0; d < sizes.size(); ++d)
          inner.push_back({sizes[d], strides[d]});
        t.offset = total.base + base->offset;
        inner = simplify(inner);
        // Hardware limits of a shim BD, the innermost size in 32-bit words.
        int shimCol = 0;
        while (shimCol < tm.columns() && !tm.isShimNOCTile(shimCol, 0))
          ++shimCol;
        int64_t wrapMax = (int64_t(1) << tm.getDmaBdWrapBits(shimCol, 0)) - 1;
        int64_t stepMax = int64_t(1) << tm.getDmaBdStepBits(shimCol, 0);
        int64_t iterMax = int64_t(1) << tm.getDmaBdIterBits(shimCol, 0);
        // (a fourth dim, where a shim BD has one, repeats the lower three
        // as an iteration does: three address dims)
        unsigned maxDims =
            std::min(tm.getBDMaxDims(AIE::AIETileType::ShimNOCTile), 3u);
        int64_t elemBytes = bt.getElementTypeBitWidth() / 8;
        if (elemBytes == 0)
          return fail("host element narrower than a byte");
        auto limitOf = [&](unsigned i, const SmallVector<Dim> &v) {
          bool innermost = i + 1 == v.size() && v[i].stride == 1;
          return innermost ? wrapMax * 4 / std::max<int64_t>(elemBytes, 1)
                           : wrapMax;
        };
        for (int i = (int)inner.size() - 1; i >= 0 && !t.dynLen; --i) {
          int64_t lim = limitOf(i, inner);
          if (inner[i].size <= lim)
            continue;
          // The largest factor within the wrap limit whose outer step also fits
          // the step field; failing that, the largest within the wrap limit.
          auto stepOk = [&](int64_t f) {
            return inner[i].stride * f * elemBytes / 4 <= stepMax;
          };
          // The innermost run stays whole 32-bit words.
          bool innermost = i + 1 == (int)inner.size() && inner[i].stride == 1;
          auto wordOk = [&](int64_t f) {
            return !innermost || f * elemBytes % 4 == 0;
          };
          int64_t f = lim;
          while (f > 1 && (inner[i].size % f || !stepOk(f) || !wordOk(f)))
            --f;
          if (f <= 1) {
            f = lim;
            while (f > 1 && (inner[i].size % f || !wordOk(f)))
              --f;
          }
          if (f <= 1)
            return fail("host transfer dim too large to factor");
          Dim o{inner[i].size / f, inner[i].stride * f};
          inner[i].size = f;
          inner.insert(inner.begin() + i, o);
          ++i; // recheck the new outer part
        }
        if (inner.empty())
          inner.push_back({1, 1});
        if (!t.dynLen && inner.back().stride != 1 && elemBytes < 4)
          return fail("host transfer not contiguous innermost");
        if (!t.dynLen && inner.back().size * elemBytes % 4)
          return fail("host transfer innermost not whole words");
        SmallVector<Dim> full;
        SmallVector<int> fullLaunch;
        for (auto [i, iv] : llvm::enumerate(m.launch.getIds())) {
          if (m.launchSizes[i] == 1 || env.count(iv))
            continue;
          full.push_back({m.launchSizes[i], total.coef.lookup(iv)});
          fullLaunch.push_back(i);
        }
        unsigned keepOut = multiSite.contains(k) ? full.size() : 0;
        for (Dim d : inner) {
          full.push_back(d);
          fullLaunch.push_back(-1);
        }
        // The BD: innermost dims with nonzero strides, within the limits.
        unsigned outerEnd = full.size();
        SmallVector<Dim> bd;
        while (!t.dynLen && outerEnd > keepOut && bd.size() < maxDims) {
          Dim d = full[outerEnd - 1];
          if (d.stride == 0 || d.size > wrapMax * (bd.empty() ? 4 : 1) ||
              d.stride * elemBytes / 4 > stepMax)
            break;
          if (bd.empty() && d.size * elemBytes / 4 > wrapMax)
            break;
          bd.insert(bd.begin(), d);
          --outerEnd;
        }
        if (bd.empty() && !t.dynLen)
          return fail("host transfer has no BD dims");
        SmallVector<Dim> outer(full.begin(), full.begin() + outerEnd);
        SmallVector<int> outerLaunch(fullLaunch.begin(),
                                     fullLaunch.begin() + outerEnd);
        // Runs of one task: an iterated dim innermost, repeats outside it.
        unsigned split = outer.size();
        std::optional<Dim> iter;
        int64_t runs = 1;
        if (!t.dynLen && split > keepOut && outer[split - 1].stride != 0 &&
            outer[split - 1].size <= iterMax &&
            outer[split - 1].stride * elemBytes / 4 <= stepMax) {
          iter = outer[split - 1];
          runs *= iter->size;
          --split;
        }
        while (split > keepOut && outer[split - 1].stride == 0 &&
               runs * outer[split - 1].size <= 256) {
          runs *= outer[split - 1].size;
          --split;
        }
        SmallVector<int64_t> launchStride(m.launchSizes.size(), 1);
        for (int i = (int)m.launchSizes.size() - 2; i >= 0; --i)
          launchStride[i] = launchStride[i + 1] * m.launchSizes[i + 1];
        for (auto [i, iv] : llvm::enumerate(m.launch.getIds()))
          if (auto it = env.find(iv); it != env.end())
            t.firstIteration += it->second * launchStride[i];
        size_t firstNew = m.tasks.size();
        SmallVector<int64_t> idx(split, 0);
        while (true) {
          ShimTask u = t;
          u.bdDims = bd;
          u.iteration = iter;
          u.repeat = runs - 1;
          for (unsigned d = 0; d < split; ++d) {
            u.offset += idx[d] * outer[d].stride;
            if (outerLaunch[d] >= 0)
              u.firstIteration += idx[d] * launchStride[outerLaunch[d]];
          }
          m.tasks.push_back(u);
          int d = (int)split - 1;
          while (d >= 0 && ++idx[d] == outer[d].size)
            idx[d--] = 0;
          if (d < 0)
            break;
        }
        if (t.runIter) {
          if (m.tasks.size() != firstNew + 1 || m.tasks.back().iteration ||
              m.tasks.back().repeat || t.runIter->size > iterMax ||
              t.runIter->stride * elemBytes / 4 > stepMax)
            return fail("run-time host length beside other dims");
          m.tasks.back().iteration = t.runIter;
          m.tasks.back().repeat = t.runIter->size - 1;
        }
        // A run-time repeat: the outermost dim is the task's iteration.
        if (t.dynRep) {
          if (m.tasks.size() != firstNew + 1)
            return fail("run-time host repeat count over several tasks");
          ShimTask &u = m.tasks.back();
          if (!u.iteration && u.repeat == 0 && u.bdDims.size() > 1) {
            u.iteration = u.bdDims.front();
            u.bdDims.erase(u.bdDims.begin());
          } else if (!u.iteration || u.repeat + 1 != u.iteration->size) {
            return fail("run-time host repeat count not of the outermost dim");
          }
          if (u.iteration->size > iterMax ||
              u.iteration->stride * elemBytes / 4 > stepMax)
            return fail("run-time host repeat beyond BD iteration limits");
          u.repeat = u.iteration->size - 1;
        }
      };
  SmallVector<std::pair<air::ChannelInterface, Env>> sites;
  m.launch.getBody().walk([&](air::ChannelInterface op) {
    if (err || levelOf(op) != Level::L3 || m.mmioData.count(op.getChanName()))
      return;
    if (isCascade(op)) {
      err = "cascade channel at the host";
      return;
    }
    // Every combination of the enclosing scf.parallel ids.
    SmallVector<scf::ParallelOp> pars;
    for (Operation *p = op->getParentOp(); p != m.launch; p = p->getParentOp())
      if (auto par = dyn_cast<scf::ParallelOp>(p))
        pars.insert(pars.begin(), par);
    SmallVector<std::pair<Value, SmallVector<int64_t>>> axes;
    for (auto par : pars)
      for (auto [iv, lb, ub, st] :
           llvm::zip(par.getInductionVars(), par.getLowerBound(),
                     par.getUpperBound(), par.getStep())) {
        SmallVector<int64_t> vals;
        for (int64_t x = *constIndex(lb); x < *constIndex(ub);
             x += *constIndex(st))
          vals.push_back(x);
        axes.push_back({iv, vals});
      }
    Env env;
    std::function<void(unsigned)> rec = [&](unsigned a) {
      if (err)
        return;
      if (a == axes.size()) {
        sites.push_back({op, env});
        return;
      }
      for (int64_t x : axes[a].second) {
        env[axes[a].first] = x;
        rec(a + 1);
      }
    };
    rec(0);
  });
  if (err)
    return err;
  // Several ops on one subchannel run in program order per launch iteration;
  // within a loop they would interleave, which one task per op cannot.
  llvm::StringMap<SmallVector<Operation *>> opsOf;
  for (auto &[op, env] : sites)
    if (auto sb = subOf(op, env); sb && !op->hasAttr("air.direct_phantom"))
      opsOf[internSub(*sb)].push_back(op);
  for (auto &[k, ops] : opsOf) {
    if (ops.size() < 2)
      continue;
    multiSite.insert(k);
    for (Operation *a : ops)
      for (Operation *b : ops)
        if (a != b)
          for (auto f = a->getParentOfType<scf::ForOp>();
               f && m.launch->isProperAncestor(f);
               f = f->getParentOfType<scf::ForOp>())
            // (the host loop is the sequence's: each trip's tasks go in
            // program order)
            if (f != m.hostLoop && f->isProperAncestor(b))
              return "@" + k.str() + " host ops on one subchannel in a loop";
  }
  for (auto &[op, env] : sites) {
    one(op, env);
    // An offset not affine in the launch ids: one set of tasks per launch
    // iteration, its ids fixed.
    if (err && *err == "host transfer offset not affine") {
      err.reset();
      SmallVector<int64_t> at(m.launchSizes.size(), 0);
      Env e = env;
      while (!err) {
        for (auto [i, iv] : llvm::enumerate(m.launch.getIds()))
          e[iv] = at[i];
        one(op, e);
        int d = (int)at.size() - 1;
        while (d >= 0 && ++at[d] == m.launchSizes[d])
          at[d--] = 0;
        if (d < 0)
          break;
      }
    }
    if (err)
      return err;
  }
  // Transfers cores start: one BD each, which the core finds by its id.
  {
    llvm::DenseMap<Operation *, unsigned> nTasks;
    for (ShimTask &t : m.tasks)
      ++nTasks[t.op];
    llvm::DenseSet<int64_t> seenIds;
    for (ShimTask &t : m.tasks) {
      auto id = t.op->getAttrOfType<IntegerAttr>("air.device_issue");
      if (!id)
        continue;
      bool host = m.hostIssues.count(id.getInt());
      if (!m.coreIssues.count(id.getInt()) && !host)
        return std::string("transfer the host issues");
      // (an iterated BD runs one iteration a start, as with air-to-aie)
      bool iterOnly = t.iteration && t.repeat + 1 == t.iteration->size;
      if (!t.isPut || nTasks[t.op] != 1 || (t.repeat && !iterOnly) ||
          (t.iteration && !iterOnly) || t.dynLen || !t.dynOff.empty() ||
          t.offArg >= 0 || !seenIds.insert(id.getInt()).second)
        return std::string("core-issued transfer not one plain BD");
      if (host) {
        t.issueId = id.getInt();
        t.hostIssued = true;
        continue;
      }
      auto isu = m.coreIssues[id.getInt()];
      if (isu.size() > 1 && !t.op->hasAttr("air.device_issue_count"))
        return std::string("core-issued transfer started by several issues");
      t.issueId = id.getInt();
      if (auto n = t.op->getAttrOfType<IntegerAttr>("air.device_issue_count"))
        t.starts = n.getInt();
    }
    for (Model::L1Issue &li : m.l1Issues)
      seenIds.insert(li.id);
    for (auto &[_, e] : m.l2ends)
      if (e.issued >= 0)
        seenIds.insert(e.issued);
    for (auto &[id, isu] : m.coreIssues)
      if (!seenIds.contains(id))
        return std::string("core issue without its host transfer");
    for (auto &[id, hi] : m.hostIssues)
      if (!seenIds.contains(id))
        return std::string("host issue without its transfer");
  }
  {
    // The fields of a shim BD.
    auto shim = AIE::AIETileType::ShimNOCTile;
    int64_t maxWrap = (int64_t(1) << tm.getDmaBdWrapBits(shim)) - 1;
    int64_t maxIter = int64_t(1) << tm.getDmaBdIterBits(shim);
    for (ShimTask &t : m.tasks) {
      if (t.bdDims.size() > 3 || t.repeat > (int64_t)tm.getMaxRepeatCount() ||
          (t.iteration && t.iteration->size > maxIter))
        return std::string("host transfer exceeds BD limits");
      for (unsigned i = 0; i + 1 < t.bdDims.size(); ++i)
        if (t.bdDims[i].size > maxWrap)
          return std::string("host transfer exceeds BD limits");
    }
  }
  // Whether two host transfers address slices of one memref, by its own
  // strides, that differ in a dimension where both slices are constant: an
  // index in bounds stays in its slice whatever the run-time terms in the
  // other dimensions.
  auto disjointSlices = [](Operation *a, Operation *b) {
    auto ca = dyn_cast<air::ChannelInterface>(a);
    auto cb = dyn_cast<air::ChannelInterface>(b);
    if (!ca || !cb || ca.getMemref() != cb.getMemref())
      return false;
    auto ty = dyn_cast<MemRefType>(ca.getMemref().getType());
    SmallVector<int64_t> layout;
    int64_t base;
    if (!ty || failed(ty.getStridesAndOffset(layout, base)))
      return false;
    auto slice = [&](air::ChannelInterface c,
                     unsigned d) -> std::optional<std::pair<int64_t, int64_t>> {
      auto off = getConstantIntValue(c.getMixedOffsets()[d]);
      auto size = getConstantIntValue(c.getMixedSizes()[d]);
      if (!off || !size)
        return std::nullopt;
      return std::make_pair(*off, *off + *size);
    };
    auto byLayout = [&](air::ChannelInterface c) {
      if (c.getMixedOffsets().size() != layout.size() ||
          c.getMixedSizes().size() != layout.size() ||
          c.getMixedStrides().size() != layout.size())
        return false;
      for (auto [v, l] : llvm::zip(c.getMixedStrides(), layout))
        if (getConstantIntValue(v) != l)
          return false;
      return true;
    };
    if (!byLayout(ca) || !byLayout(cb))
      return false;
    for (unsigned d = 0; d < layout.size(); ++d) {
      auto sa = slice(ca, d), sb = slice(cb, d);
      if (sa && sb && (sa->second <= sb->first || sb->second <= sa->first))
        return true;
    }
    return false;
  };
  std::stable_sort(m.tasks.begin(), m.tasks.end(),
                   [](const ShimTask &a, const ShimTask &b) {
                     return a.firstIteration < b.firstIteration;
                   });
  // A host transfer that depends on another one over the same host memory,
  // where either writes it (a receive), starts after the other is done.
  llvm::DenseMap<Operation *, SmallVector<unsigned>> tasksOf;
  for (auto [i, t] : llvm::enumerate(m.tasks))
    tasksOf[t.op].push_back(i);
  int64_t launchIters = 1;
  for (int64_t n : m.launchSizes)
    launchIters *= n;
  // (the host loop is the sequence's: a trip's tasks wait for each other
  // within it, and each trip's are awaited before the next)
  auto inLoop = [&](Operation *o) {
    auto f = o->getParentOfType<scf::ForOp>();
    return f && m.launch->isProperAncestor(f) && f != m.hostLoop;
  };
  for (auto [pi, p] : llvm::enumerate(m.tasks)) {
    // The host transfers this one depends on, through its tokens.
    llvm::SetVector<Operation *> seen;
    SmallVector<Value> work(
        cast<air::AsyncOpInterface>(p.op).getAsyncDependencies().begin(),
        cast<air::AsyncOpInterface>(p.op).getAsyncDependencies().end());
    while (!work.empty()) {
      Operation *d = work.pop_back_val().getDefiningOp();
      if (!d || !seen.insert(d))
        continue;
      for (Value v : d->getOperands())
        if (isa<air::AsyncTokenType>(v.getType()))
          work.push_back(v);
    }
    for (Operation *d : seen) {
      if (d == p.op || !tasksOf.count(d))
        continue;
      for (unsigned gi : tasksOf[d]) {
        ShimTask &g = m.tasks[gi];
        if (g.isPut && p.isPut)
          continue;
        if (g.issueId >= 0 || p.issueId >= 0)
          return std::string("host transfer ordered with a core-issued one");
        if (g.argIndex != p.argIndex || !g.mayOverlap(p) ||
            disjointSlices(g.op, p.op))
          continue;
        // (the host loop awaits every trip's tasks before its next trip and
        // before what follows it; within a trip, its drains of one buffer
        // are the trip's blocks of the result, as each trip's are)
        bool hostG = m.hostLoop && m.hostLoop->isAncestor(d);
        bool hostP = m.hostLoop && m.hostLoop->isAncestor(p.op);
        if (hostG && !hostP)
          continue;
        if (hostG && hostP && !g.isPut && !p.isPut)
          continue;
        // Two receives on one subchannel run on its shim channel in order:
        // the later one's writes land after the earlier one's.
        if (!g.isPut && !p.isPut && g.sub == p.sub && gi < pi)
          continue;
        // Tasks spanning loop or launch iterations cannot wait per
        // iteration. A receive into memory an earlier send read (the
        // device writes what it made from what it read) is left unordered
        // there, as with air-to-aie.
        bool war = g.isPut && !p.isPut;
        if ((launchIters > 1 || inLoop(p.op) || inLoop(d)) && war)
          continue;
        if (launchIters > 1)
          return std::string("host transfers ordered in a launch loop");
        if (inLoop(p.op) || inLoop(d))
          return std::string("host transfers ordered in a loop");
        if (gi > pi)
          return std::string("host transfer waits for a later one");
        p.after.push_back(gi);
      }
    }
  }
  // Coalescing: a transfer that runs right after another of its subchannel,
  // from where it ended, in the same launch iteration, joins it. Only plain
  // one-run transfers no ordering names.
  if (coalesce && m.launch->hasAttr("air.preserve_shim_dma_order")) {
    llvm::DenseSet<unsigned> ordered;
    for (ShimTask &t : m.tasks)
      for (unsigned g : t.after)
        ordered.insert(g);
    // A run of contiguous elements: its length, else 0.
    auto runOf = [](const ShimTask &t) -> int64_t {
      int64_t n = 1;
      for (int i = (int)t.bdDims.size() - 1; i >= 0; --i) {
        if (t.bdDims[i].stride != n)
          return 0;
        n *= t.bdDims[i].size;
      }
      return n;
    };
    auto plain = [&](unsigned i) {
      ShimTask &t = m.tasks[i];
      return !t.phantom && !t.inHostLoop && t.issueId < 0 && !t.dynLen &&
             t.dynOff.empty() && t.offArg < 0 && !t.iteration &&
             t.repeat == 0 && runOf(t) && t.after.empty() &&
             !ordered.contains(i);
    };
    llvm::StringMap<unsigned> last; // subchannel -> its last task
    SmallVector<bool> gone(m.tasks.size(), false);
    for (unsigned i = 0; i < m.tasks.size(); ++i) {
      ShimTask &t = m.tasks[i];
      auto it = last.find(t.sub);
      if (it != last.end() && plain(i) && plain(it->second)) {
        ShimTask &h = m.tasks[it->second];
        int64_t a = runOf(h), c = runOf(t);
        if (h.argIndex == t.argIndex && h.isPut == t.isPut &&
            h.firstIteration == t.firstIteration && h.offset + a == t.offset) {
          // One linear run, which the shim BD takes as its length.
          h.bdDims = {Dim{a + c, 1}};
          gone[i] = true;
          continue;
        }
      }
      last[t.sub] = i;
    }
    if (llvm::is_contained(gone, true)) {
      SmallVector<int> newIdx(m.tasks.size(), -1);
      std::vector<ShimTask> kept;
      for (unsigned i = 0; i < m.tasks.size(); ++i)
        if (!gone[i]) {
          newIdx[i] = kept.size();
          kept.push_back(std::move(m.tasks[i]));
        }
      for (ShimTask &t : kept)
        for (unsigned &g : t.after)
          g = newIdx[g];
      m.tasks = std::move(kept);
    }
  }
  return std::nullopt;
}

std::optional<std::string> Lowering::analyzeStreams() {
  llvm::DenseMap<int, int> cascadeOut, cascadeIn;
  for (auto &[k, cs] : m.cascades) {
    if (cs.srcs.empty() || cs.dsts.empty())
      return "@" + k.str() + " cascade without both ends";
    // One sender and one receiver; or several, each sender linked to the
    // one receiver next to it (a cascade only reaches a neighbour).
    if (cs.srcs.size() == 1 && cs.dsts.size() == 1) {
      cs.links.push_back({cs.srcs[0], cs.dsts[0]});
    } else {
      if (cs.srcs.size() != cs.dsts.size())
        return "@" + k.str() + " cascade ends not in pairs";
      llvm::DenseSet<int> taken;
      for (int sc : cs.srcs) {
        int match = -1;
        for (int dc : cs.dsts) {
          Core &a = m.cores[sc], &d = m.cores[dc];
          if (std::abs(a.col - d.col) + std::abs(a.row - d.row) != 1)
            continue;
          if (match >= 0)
            return "@" + k.str() + " cascade end next to two others";
          match = dc;
        }
        if (match < 0 || !taken.insert(match).second)
          return "@" + k.str() + " cascade ends not in pairs";
        cs.links.push_back({sc, match});
      }
    }
    for (auto [src, dst] : cs.links) {
      if (src == dst)
        return "@" + k.str() + " cascade within one core";
      // A core has one cascade output and one input.
      auto [o, newOut] = cascadeOut.try_emplace(src, dst);
      auto [i, newIn] = cascadeIn.try_emplace(dst, src);
      if (o->second != dst || i->second != src)
        return "@" + k.str() + " cascade links a core to two others";
    }
  }
  for (auto &[k, _] : m.sendLevel)
    m.streams[k];
  // Tagged senders (see subOf), by the key they share.
  llvm::StringMap<SmallVector<StringRef>> sendersOf;
  for (auto &[k, _] : m.sendLevel)
    if (!subs[k].from.empty()) {
      Sub b = subs[k];
      b.from.clear();
      // On a one-element bundle, with or without indices: one subchannel.
      air::ChannelOp d = chanDecl.lookup(b.ch);
      if (d && llvm::all_of(d.getSize(), [](Attribute a) {
            return cast<IntegerAttr>(a).getInt() == 1;
          }))
        b.idx.clear();
      sendersOf[b.key()].push_back(k);
    }
  for (auto &[k, rl] : m.recvLevel) {
    const Sub &r = subs[k];
    air::ChannelOp decl = chanDecl[r.ch];
    // Receiver index to sender index: a bundle dim of size 1 broadcasts.
    Sub sender{r.ch, {}, r.inst, ""};
    auto size = decl.getSize();
    if (!r.idx.empty() && r.idx.size() != size.size())
      return "@" + k.str() + " index rank";
    for (unsigned d = 0; d < r.idx.size(); ++d) {
      int64_t sz = cast<IntegerAttr>(size[d]).getInt();
      sender.idx.push_back(sz == 1 ? 0 : r.idx[d]);
    }
    std::string sk = sender.key();
    // On a one-element bundle, a sender written without indices, or a
    // receiver written without them.
    auto known = [&](const std::string &x) {
      return m.sendLevel.count(x) || sendersOf.count(x);
    };
    bool allZero = llvm::all_of(sender.idx, [](int64_t i) { return i == 0; });
    std::string bare = Sub{r.ch, {}, r.inst, ""}.key();
    Sub zeros{r.ch, SmallVector<int64_t, 2>(size.size(), 0), r.inst, ""};
    bool one = llvm::all_of(
        size, [](Attribute a) { return cast<IntegerAttr>(a).getInt() == 1; });
    if (!known(sk) && allZero && known(bare))
      sk = bare;
    else if (!known(sk) && r.idx.empty() && one && known(zeros.key()))
      sk = zeros.key();
    // Several senders, each its own stream to the receiver.
    if (one && sendersOf.count(bare))
      sk = bare;
    if (auto it = sendersOf.find(sk); it != sendersOf.end()) {
      for (StringRef t : it->second) {
        m.streams[t].push_back(k);
        m.baseOf[t] = intern(sk);
      }
      continue;
    }
    if (!m.sendLevel.count(sk))
      return "@" + k.str() + " has no sender";
    m.streams[intern(sk)].push_back(k);
  }
  for (auto &[s, rs] : m.streams) {
    if (rs.empty())
      return "@" + s.str() + " has no receiver";
    Level sl = m.sendLevel.lookup(s);
    for (StringRef r : rs) {
      Level rl = m.recvLevel.lookup(r);
      // Core to core and memtile to memtile streams run DMA to DMA; host to
      // host ones do not exist.
      if (sl == rl && sl == Level::L3)
        return "@" + s.str() + " within one level";
    }
  }
  // Packet streams carry an id, unique in the device, which the BDs at both
  // ends name; or ids the channel pins. A kernel that writes the header into
  // the data (several pinned ids, or a header the receiver keeps) leaves the
  // BDs without one, as with air-to-aie.
  llvm::DenseSet<int> pinnedAll;
  for (auto &[_, ch] : chanDecl)
    if (auto ids = ch.getPacketIDs())
      for (Attribute a : ids)
        if (auto i = dyn_cast<IntegerAttr>(a))
          pinnedAll.insert(i.getInt());
  auto freshId = [&]() {
    while (pinnedAll.count(res.nextPktId))
      ++res.nextPktId;
    return res.nextPktId++;
  };
  // The first receive of a subchannel: whether it writes from offset 0.
  auto receivesAtZero = [&](StringRef r) {
    Operation *op = nullptr;
    for (ShimTask &t : m.tasks)
      if (!op && !t.isPut && t.sub == r)
        op = t.op;
    for (Ring &rg : m.rings)
      if (!op && rg.fill && rg.sub == r)
        op = rg.ops.front();
    if (auto it = m.l2ends.find(intern(("r:" + r).str()));
        !op && it != m.l2ends.end())
      op = it->second.first;
    if (!op)
      return false;
    return llvm::all_of(cast<air::ChannelInterface>(op).getMixedOffsets(),
                        [](OpFoldResult o) {
                          auto c = getConstantIntValue(o);
                          return c && *c == 0;
                        });
  };
  // A launch run several times lowers to one device: its streams in an
  // order no run's program order changes.
  if (reruns) {
    auto v = m.streams.takeVector();
    llvm::stable_sort(v, [](auto &a, auto &b) { return a.first < b.first; });
    for (auto &x : v)
      m.streams.insert(std::move(x));
  }
  llvm::StringMap<int> autoIds;
  for (auto &[k, rs] : m.streams) {
    air::ChannelOp decl = chanDecl.lookup(subs[k].ch);
    if (!decl || decl.getChannelType() != "npu_dma_packet")
      continue;
    SmallVector<int> pinned;
    if (auto ids = decl.getPacketIDs())
      for (Attribute a : ids)
        pinned.push_back(cast<IntegerAttr>(a).getInt());
    bool keep = decl->hasAttr(air::attrs::KeepPktHeader);
    bool kernelHeader = keep || pinned.size() > 1 ||
                        decl->hasAttr(air::attrs::SrcWritesPktHeader);
    // Senders of one subchannel share its ids.
    StringRef base = m.baseOf.count(k) ? m.baseOf.lookup(k) : k;
    int &autoId = autoIds.try_emplace(base, -1).first->second;
    auto shared = [&]() {
      if (autoId < 0)
        autoId = freshId();
      return autoId;
    };
    m.packetEnds.insert(k);
    // Destination i of a broadcast, whose id is pinned[i], is the receiver
    // at index i of the broadcast shape, in row-major order: the kernel
    // writes that id into the header, whatever order the receives are met in.
    auto destIndex = [&](unsigned i, StringRef r) -> unsigned {
      ArrayAttr shape = decl.getBroadcastShape();
      const Sub &sr = subs[r];
      if (!shape || sr.idx.size() != shape.size())
        return i;
      int64_t at = 0;
      for (auto [d, x] : llvm::zip_equal(shape, sr.idx))
        at = at * cast<IntegerAttr>(d).getInt() + x;
      return at;
    };
    for (auto [i, r] : llvm::enumerate(rs)) {
      m.packetEnds.insert(r);
      SmallVector<int> &ids = m.flowIds[r];
      unsigned at = destIndex(i, r);
      if (pinned.empty())
        ids = {shared()};
      else if (pinned.size() == 1)
        ids = {pinned[0]};
      else if (rs.size() == 1)
        ids = pinned;
      else if (at < pinned.size())
        ids = {pinned[at]};
      else
        ids = {shared()};
      // Only the receive that writes from the start keeps the header.
      if (keep && receivesAtZero(r))
        m.keepHeader.insert(r);
    }
    if (kernelHeader)
      continue;
    int id = pinned.size() == 1 ? pinned[0] : shared();
    m.pktId[k] = id;
    for (StringRef r : rs)
      m.pktId[r] = id;
  }
  if (res.nextPktId > 32)
    return std::string("out of packet ids");
  return std::nullopt;
}

std::optional<std::string> Lowering::place() {
  int cols = tm.columns();
  // BDs an end needs: a BD that waits for (or frees) several lock pairs
  // comes with a sync BD for each other pair before and after it.
  auto bdCount = [&](L2End &e) {
    unsigned n = 0;
    for (L2Op &o : e.ops) {
      L2Buf &lb = m.l2bufs[o.first];
      if ((e.fill && lb.drainPairs) || (!e.fill && lb.fillPairs))
        n += 2 * lb.pairs.size() - 1;
      else
        n += 1;
    }
    return n;
  };
  // The other ends of a stream end.
  llvm::StringMap<SmallVector<StringRef>> partners;
  for (auto &[s, rs] : m.streams)
    for (StringRef r : rs) {
      partners[("s:" + s).str()].push_back(r);
      partners[("r:" + r).str()].push_back(s);
    }
  auto byDistance = [&](int pref) {
    SmallVector<int> order;
    for (int c = 0; c < cols; ++c)
      order.push_back(c);
    llvm::stable_sort(order, [&](int a, int b) {
      return std::abs(a - pref) < std::abs(b - pref);
    });
    return order;
  };

  // Core ends. A core with more rings in a direction than channels moves
  // its packet streams, each one turn of BDs in one block, on one channel.
  {
    llvm::MapVector<std::pair<unsigned, int>, SmallVector<unsigned>> drainsOf;
    for (auto [ri, r] : llvm::enumerate(m.rings))
      drainsOf[{r.core, r.fill ? 0 : 1}].push_back(ri);
    for (auto &[core, ds] : drainsOf) {
      if (ds.size() <= 2)
        continue;
      // A receive's packets keep their order only against those of senders
      // on the same channel: the host's, whose shim tasks into one receiver
      // share a channel (see the shim ends). Another sender's interleave
      // with them in any order, and on one ring of BDs would land in
      // another stream's slots, as air-to-aie's own channel keeps apart.
      auto hostSent = [&](StringRef sub) {
        for (auto &[s, rs] : m.streams)
          if (llvm::is_contained(rs, sub))
            return m.sendLevel.lookup(s) == Level::L3;
        return false;
      };
      SmallVector<unsigned> pk;
      for (unsigned ri : ds) {
        Ring &r = m.rings[ri];
        if (m.packetEnds.contains(r.sub) && r.relayOf < 0 && !r.relayed &&
            r.oneBlock && r.period == r.bdOps.size() &&
            (!r.fill || hostSent(r.sub)))
          pk.push_back(ri);
      }
      // (those of one block: the channel takes their BDs in its order)
      llvm::erase_if(pk, [&](unsigned ri) {
        return m.rings[ri].bdBlock != m.rings[pk.front()].bdBlock;
      });
      if (pk.size() < 2)
        continue;
      for (unsigned ri : ArrayRef(pk).drop_front())
        m.rings[ri].mergedInto = pk.front();
    }
  }
  llvm::DenseMap<std::pair<unsigned, int>, int> coreUsed;
  for (Ring &r : m.rings) {
    if (r.mergedInto >= 0)
      continue;
    int &n = coreUsed[{r.core, r.fill ? 0 : 1}];
    if (n >= 2)
      return "out of core DMA channels (@" + r.sub + " at " +
             std::to_string(m.cores[r.core].col) + "," +
             std::to_string(m.cores[r.core].row) + ")";
    r.ch = n++;
    Core &c = m.cores[r.core];
    (r.fill ? m.dst : m.src)[r.sub] = Port{(int)c.col, (int)c.row, r.ch};
  }
  for (Ring &r : m.rings) {
    if (r.mergedInto < 0)
      continue;
    r.ch = m.rings[r.mergedInto].ch;
    Core &c = m.cores[r.core];
    (r.fill ? m.dst : m.src)[r.sub] = Port{(int)c.col, (int)c.row, r.ch};
  }
  // A core-started receive takes a channel of its own, and its core one MM2S
  // channel for the control packets.
  for (Model::L1Issue &li : m.l1Issues) {
    int &n = coreUsed[{li.core, 0}];
    Core &c = m.cores[li.core];
    if (n >= 2 || coreUsed[{li.core, 1}] >= 2)
      return "out of core DMA channels (@" + li.sub + " at " +
             std::to_string(c.col) + "," + std::to_string(c.row) + ")";
    li.ch = n++;
    m.dst[li.sub] = Port{(int)c.col, (int)c.row, li.ch};
  }
  for (Core &c : m.cores)
    if (2 * c.ringIdx.size() > tm.getNumLocks(c.col, c.row))
      return std::string("out of core locks");

  // Memtile ends: buffers joined by a shared end go on one memtile, nearest
  // the cores the group talks to; groups needing the most channels first.
  unsigned nb = m.l2bufs.size();
  SmallVector<unsigned> parent(nb);
  for (unsigned i = 0; i < nb; ++i)
    parent[i] = i;
  std::function<unsigned(unsigned)> find = [&](unsigned x) {
    return parent[x] == x ? x : parent[x] = find(parent[x]);
  };
  for (auto &[_, e] : m.l2ends)
    for (L2Op &o : e.ops)
      parent[find(o.first)] = find(e.ops.front().first);
  int memRow = -1;
  for (int r = 0; r < tm.rows() && memRow < 0; ++r)
    if (tm.isMemTile(0, r))
      memRow = r;
  if (memRow < 0)
    return std::string("device without memtiles");
  if (res.mem.empty())
    res.mem.resize(cols);
  SmallVector<MemUse> &mu = res.mem;
  // (what other launches of a shared device hold)
  SmallVector<MemUse> mu0 = mu;
  llvm::MapVector<unsigned, SmallVector<StringRef>> groupEnds;
  llvm::MapVector<unsigned, SmallVector<unsigned>> groupBufs;
  for (unsigned b = 0; b < nb; ++b)
    groupBufs[find(b)].push_back(b);
  for (auto &[k, e] : m.l2ends)
    groupEnds[find(e.ops.front().first)].push_back(k);
  SmallVector<unsigned> groups;
  for (auto &[g, _] : groupBufs)
    groups.push_back(g);
  llvm::stable_sort(groups, [&](unsigned a, unsigned b) {
    return groupEnds[a].size() > groupEnds[b].size();
  });
  // Short of room: buffers filled from several channels and drained once
  // pass the buffer along a chain of locks instead, the fills in turn, as
  // air-to-aie's do; the drain needs no sync BDs. Likewise buffers filled
  // once and sent once on each of several channels, the sends in turn.
  // Whether any buffer changed.
  auto economize = [&](ArrayRef<unsigned> bufList,
                       ArrayRef<StringRef> endList) {
    bool any = false;
    // Buffers filled once and sent once on each of several channels.
    auto drainOnce = [&](const L2Buf &lb) {
      return lb.drainPairs && !lb.fillPairs && lb.fills == 1 &&
             llvm::all_of(lb.pairs, [](auto &p) { return p.second == 1; });
    };
    // Their sends in turn: each channel takes the same turn in all of
    // them, or two channels could each wait for the other.
    llvm::StringMap<int> turn;
    bool sameTurns = true;
    for (StringRef k : endList) {
      L2End &e = m.l2ends[k];
      if (e.fill)
        continue;
      for (L2Op &o : e.ops)
        if (drainOnce(m.l2bufs[o.first]))
          sameTurns &= turn.try_emplace(e.sub, o.k).first->second == o.k;
    }
    for (unsigned b : bufList) {
      L2Buf &lb = m.l2bufs[b];
      if (lb.fillPairs && !lb.drainPairs && lb.drains == 1) {
        lb.chain = true;
        lb.fillPairs = false;
        lb.pairs.clear();
        any = true;
      } else if (sameTurns && drainOnce(lb)) {
        lb.drainChain = true;
        lb.drainPairs = false;
        lb.pairs.clear();
        any = true;
      }
    }
    return any;
  };
  // Two passes: first each group the program pins to a column
  // (air.memtile_col) on that column alone, then the rest, nearest first. A
  // pinned group that spills over takes its room only after every pin has
  // had its own column.
  llvm::DenseSet<unsigned> done;
  for (int pass = 0; pass < 2; ++pass)
    for (unsigned g : groups) {
      if (done.contains(g))
        continue;
      SmallVector<unsigned> &bufs = groupBufs[g];
      int64_t bytes = 0;
      for (unsigned b : bufs) {
        auto t = cast<MemRefType>(m.l2bufs[b].alloc.getType());
        bytes += t.getNumElements() * t.getElementTypeBitWidth() / 8;
      }
      // Preferred column: the mean column of the cores at the other ends.
      int64_t sum = 0, n = 0;
      for (StringRef k : groupEnds[g]) {
        L2End &e = m.l2ends[k];
        for (StringRef o : partners[k]) {
          auto &ports = e.fill ? m.src : m.dst;
          if (auto it = ports.find(o); it != ports.end()) {
            sum += it->second.col;
            ++n;
          }
        }
      }
      int pref = n ? (int)((sum + n / 2) / n) : m.herds.front().col;
      // A column the program pins a buffer to (air.memtile_col) comes first.
      SmallVector<int> order = byDistance(pref);
      int pinCol = -1;
      for (unsigned b : bufs)
        if (auto pin = m.l2bufs[b].alloc->getAttrOfType<IntegerAttr>(
                air::attrs::MemtileCol)) {
          int pc = pin.getInt();
          if (pc >= 0 && pc < cols && tm.isMemTile(pc, memRow)) {
            llvm::erase(order, pc);
            order.insert(order.begin(), pc);
            pinCol = pc;
            break;
          }
        }
      // The group on memtile `c`, its ends on the free channels whose BD pools
      // have the most room; with `repack`, the column's earlier ends too.
      auto tryColumn = [&](int c, bool repack) {
        MemUse u = mu[c];
        if (u.bytes + bytes > (int64_t)tm.getMemTileSize())
          return false;
        u.bytes += bytes;
        for (unsigned b : bufs) {
          L2Buf &lb = m.l2bufs[b];
          u.locks +=
              lb.sink              ? lb.sinkSubs
              : !lb.phases.empty() ? lb.phases.size()
              : lb.turns           ? 2 * lb.turns
              : lb.chain           ? lb.fills + 1
              : lb.drainChain
                  ? lb.drains + 1
                  : 2 * ((lb.fillPairs || lb.drainPairs) ? lb.pairs.size() : 1);
        }
        if (u.locks > tm.getNumLocks(c, memRow))
          return false;
        SmallVector<StringRef> ends(groupEnds[g]);
        if (repack) {
          u.s2mm = mu0[c].s2mm;
          u.mm2s = mu0[c].mm2s;
          u.bds = mu0[c].bds;
          for (auto &[k, e] : m.l2ends)
            if (e.mem == c)
              ends.push_back(k);
        }
        // Ends with the most BDs first.
        llvm::stable_sort(ends, [&](StringRef a, StringRef b) {
          return bdCount(m.l2ends[a]) > bdCount(m.l2ends[b]);
        });
        SmallVector<std::pair<StringRef, int>> chans;
        for (StringRef k : ends) {
          L2End &e = m.l2ends[k];
          unsigned &busy = e.fill ? u.s2mm : u.mm2s;
          auto dir =
              e.fill ? AIE::DMAChannelDir::S2MM : AIE::DMAChannelDir::MM2S;
          unsigned need = bdCount(e);
          int best = -1;
          int64_t bestRoom = -1;
          for (int ch = 0; ch < 6; ++ch) {
            if (busy & (1u << ch))
              continue;
            uint32_t pool = tm.getBdPoolId(c, memRow, ch, dir);
            int64_t room = (int64_t)tm.getNumBDsInPool(c, memRow, pool) -
                           u.bds[pool] - need;
            if (room >= 0 && room > bestRoom) {
              best = ch;
              bestRoom = room;
            }
          }
          if (best < 0)
            return false;
          busy |= 1u << best;
          u.bds[tm.getBdPoolId(c, memRow, best, dir)] += need;
          chans.push_back({k, best});
        }
        mu[c] = u;
        for (unsigned b : bufs)
          m.l2bufs[b].mem = c;
        for (auto &[k, ch] : chans) {
          L2End &e = m.l2ends[k];
          e.mem = c;
          e.ch = ch;
          (e.fill ? m.dst : m.src)[e.sub] = Port{c, memRow, ch};
        }
        return true;
      };
      if (pass == 0) {
        if (pinCol < 0)
          continue;
        order.assign({pinCol});
      }
      bool placed = false;
      for (int attempt = 0; attempt < 2 && !placed; ++attempt) {
        if (attempt == 1 && !economize(bufs, groupEnds[g]))
          continue;
        for (int c : order)
          if ((placed = tryColumn(c, false)))
            break;
      }
      // Still short of room: the column's channels dealt out again, its
      // earlier ends with this group's, the BD pools balanced over them all.
      for (int c : order)
        if (!placed && (placed = tryColumn(c, true)))
          break;
      // Still short: the buffers already on the column take the cheaper form
      // too, and the column is dealt out again.
      for (int c : order) {
        if (placed)
          break;
        SmallVector<unsigned> colBufs(bufs);
        SmallVector<StringRef> colEnds(groupEnds[g]);
        for (auto [b, lb] : llvm::enumerate(m.l2bufs))
          if (lb.mem == c)
            colBufs.push_back(b);
        for (auto &[k, e] : m.l2ends)
          if (e.mem == c)
            colEnds.push_back(k);
        if (economize(colBufs, colEnds))
          placed = tryColumn(c, true);
      }
      if (placed)
        done.insert(g);
      else if (pass == 0)
        continue;
      if (!placed) {
        int s2mm = 0, mm2s = 0;
        unsigned nbd = 0;
        for (StringRef k : groupEnds[g]) {
          (m.l2ends[k].fill ? s2mm : mm2s)++;
          nbd += bdCount(m.l2ends[k]);
        }
        return "memtile buffers do not fit (" + std::to_string(bufs.size()) +
               " buffers, " + std::to_string(bytes) + " bytes, " +
               std::to_string(s2mm) + "+" + std::to_string(mm2s) +
               " channels, " + std::to_string(nbd) + " BDs:" +
               [&] {
                 std::string ends;
                 for (StringRef k : groupEnds[g])
                   ends += " @" + m.l2ends[k].sub + "#" +
                           std::to_string(bdCount(m.l2ends[k]));
                 return ends;
               }() +
               ")";
      }
    }

  // Shim ends: the column of the memtile at the other end, or the nearest.
  // Packet streams may share a channel; when the channels run out, they
  // take theirs after the others.
  auto savedShim = res.shim;
  auto savedPacket = res.packetShim;
  auto savedSrc = m.src, savedDst = m.dst;
  auto assign = [&](bool packetsLast) -> bool {
    auto &used = res.shim; // (col, dir) -> count
    // (in reruns, in an order of their subchannels, as for the streams)
    SmallVector<ShimTask *> order;
    for (ShimTask &t : m.tasks)
      order.push_back(&t);
    if (reruns)
      llvm::stable_sort(order, [](ShimTask *a, ShimTask *b) {
        return std::make_pair(a->isPut, a->sub) <
               std::make_pair(b->isPut, b->sub);
      });
    // Packet streams into one receiver: the channel of the first sender. On
    // two channels their packets would interleave at the receiver in any
    // order, and one stream filling it while the other is what drains the
    // core can deadlock (air-to-aie sends them on one channel, in order).
    llvm::StringMap<Port> toReceiver;
    // A receiver's DMA channel (several subchannels may share one), else
    // the subchannel itself.
    auto receiverKey = [&](StringRef r) -> std::string {
      auto it = m.dst.find(r);
      if (it == m.dst.end() || it->second.core)
        return r.str();
      return std::to_string(it->second.col) + "," +
             std::to_string(it->second.row) + "," +
             std::to_string(it->second.ch);
    };
    for (int pass = 0; pass < 2; ++pass)
      for (ShimTask *tp : order) {
        ShimTask &t = *tp;
        bool packet = t.isPut && m.packetEnds.contains(t.sub);
        if (packetsLast ? (packet != (pass == 1)) : pass == 1)
          continue;
        auto &ports = t.isPut ? m.src : m.dst;
        if (ports.count(t.sub))
          continue;
        if (packet) {
          Port q;
          for (StringRef r : m.streams.lookup(t.sub))
            if (auto it = toReceiver.find(receiverKey(r));
                it != toReceiver.end())
              q = it->second;
          if (q.valid()) {
            ports[t.sub] = q;
            m.shimAlloc[t.sub] = "air_" + t.sub;
            continue;
          }
        }
        int pref = 0;
        for (StringRef o : partners[((t.isPut ? "s:" : "r:") + t.sub)]) {
          auto &other = t.isPut ? m.dst : m.src;
          if (auto it = other.find(o); it != other.end())
            pref = it->second.col;
        }
        Port p;
        for (int c : byDistance(pref)) {
          if (!tm.isShimNOCTile(c, 0))
            continue;
          int &n = used[{c, t.isPut ? 1 : 0}];
          // (the trace takes one S2MM)
          int cap = tm.getNumDMAChannels(c, 0,
                                         t.isPut ? AIE::DMAChannelDir::MM2S
                                                 : AIE::DMAChannelDir::S2MM);
          if (n < (trace && !t.isPut ? cap - 1 : cap)) {
            p = Port{c, 0, n++};
            if (packet)
              res.packetShim[c].push_back(p.ch);
            break;
          }
        }
        // A packet stream may share a channel with other packet streams.
        for (int c : byDistance(pref)) {
          if (p.valid() || !packet || res.packetShim[c].empty())
            continue;
          p = Port{c, 0, res.packetShim[c].front()};
        }
        if (!p.valid())
          return false;
        ports[t.sub] = p;
        m.shimAlloc[t.sub] = "air_" + t.sub;
        if (packet)
          for (StringRef r : m.streams.lookup(t.sub))
            toReceiver.try_emplace(receiverKey(r), p);
      }
    return true;
  };
  if (!assign(false)) {
    res.shim = savedShim;
    res.packetShim = savedPacket;
    m.src = savedSrc;
    m.dst = savedDst;
    if (!assign(true))
      return std::string("out of shim DMA channels");
  }
  // Host issues: a free shim MM2S of the target's column streams the
  // control packets.
  for (auto &[id, hi] : m.hostIssues) {
    int col = -1;
    for (ShimTask &t : m.tasks)
      if (t.issueId == id && t.hostIssued)
        col = m.src.lookup(t.sub).col;
    for (auto &[_, e] : m.l2ends)
      if (e.issued == id)
        col = e.mem;
    if (col < 0)
      return std::string("host issue without its transfer");
    int &n = res.shim[{col, 1}];
    if (n >= (int)tm.getNumDMAChannels(col, 0, AIE::DMAChannelDir::MM2S))
      return std::string("no shim MM2S channel for host-issue control packets");
    hi.ctl = Port{col, 0, n++};
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// Emission
// ---------------------------------------------------------------------------

struct DmaChain {
  AIE::DMAChannelDir dir;
  int channel;
  struct Bd {
    Value acq;
    int acqVal;
    Value buf;
    Value rel;
    int relVal;
    Pattern pat;
    /// T14: the acquire is present but disabled.
    bool acqDisabled = false;
    /// An equal acquire (takes nothing): a host chain's first fill, which
    /// finds the lock at its initial value.
    bool acqEqual = false;
    /// Its own packet id, on a channel several packet streams share.
    int pktId = -1;
  };
  SmallVector<Bd> bds;
  int pktId = -1; // a sender of a packet stream: its BDs' packet id
  /// A finite task run this many more times, its BDs once each; or, -1, a
  /// ring of BDs.
  int64_t repeat = -1;
};

/// A BD with its locks: the acquire, the transfer, the release.
void emitBd(OpBuilder &b, Location loc, const DmaChain::Bd &bd, int chPkt) {
  auto acq =
      AIE::UseLockOp::create(b, loc, bd.acq,
                             bd.acqEqual ? AIE::LockAction::Acquire
                                         : AIE::LockAction::AcquireGreaterEqual,
                             bd.acqVal);
  if (bd.acqDisabled)
    acq->setAttr("acq_en", b.getBoolAttr(false));
  AIE::DMABDOp bdOp;
  if (bd.pat.dims.empty()) {
    bdOp = AIE::DMABDOp::create(b, loc, bd.buf, bd.pat.offset, bd.pat.len);
  } else {
    SmallVector<AIE::BDDimLayoutAttr> dl;
    for (Dim d : bd.pat.dims)
      dl.push_back(AIE::BDDimLayoutAttr::get(b.getContext(), d.size, d.stride));
    if (bd.pat.pads.empty()) {
      bdOp = AIE::DMABDOp::create(
          b, loc, bd.buf, bd.pat.offset, bd.pat.len,
          AIE::BDDimLayoutArrayAttr::get(b.getContext(), dl));
    } else {
      SmallVector<AIE::BDPadLayoutAttr> pl;
      for (auto [pb, pa] : bd.pat.pads)
        pl.push_back(AIE::BDPadLayoutAttr::get(b.getContext(), pb, pa));
      bdOp = AIE::DMABDOp::create(
          b, loc, bd.buf, bd.pat.offset, bd.pat.len,
          AIE::BDDimLayoutArrayAttr::get(b.getContext(), dl),
          AIE::BDPadLayoutArrayAttr::get(b.getContext(), pl));
    }
  }
  // (a zero-length BD only syncs locks: it moves no packet, and a
  // zero-length BD with packets enabled is undefined)
  int id = bd.pktId >= 0 ? bd.pktId : chPkt;
  if (id >= 0 && bd.pat.len > 0)
    bdOp.setPacketAttr(AIE::PacketInfoAttr::get(b.getContext(), 0, id));
  AIE::UseLockOp::create(b, loc, bd.rel, AIE::LockAction::Release, bd.relVal);
}

void emitChains(OpBuilder &b, Location loc, Region &region,
                ArrayRef<DmaChain> chains) {
  Block *entry = b.createBlock(&region);
  Block *endBlk = b.createBlock(&region);
  b.setInsertionPointToStart(endBlk);
  AIE::EndOp::create(b, loc);
  Block *startBlk = entry;
  for (unsigned c = 0; c < chains.size(); ++c) {
    const DmaChain &ch = chains[c];
    SmallVector<Block *> bdBlocks;
    for (unsigned i = 0; i < ch.bds.size(); ++i)
      bdBlocks.push_back(b.createBlock(&region, Region::iterator(endBlk)));
    Block *next = c + 1 < chains.size()
                      ? b.createBlock(&region, Region::iterator(endBlk))
                      : endBlk;
    b.setInsertionPointToEnd(startBlk);
    AIE::DMAStartOp::create(b, loc, ch.dir, ch.channel,
                            ch.repeat > 0 ? ch.repeat : 0, 0, false,
                            bdBlocks.front(), next);
    for (unsigned i = 0; i < ch.bds.size(); ++i) {
      b.setInsertionPointToEnd(bdBlocks[i]);
      emitBd(b, loc, ch.bds[i], ch.pktId);
      bool last = i + 1 == bdBlocks.size();
      AIE::NextBDOp::create(b, loc,
                            ch.repeat >= 0 && last
                                ? endBlk
                                : bdBlocks[(i + 1) % bdBlocks.size()]);
    }
    startBlk = next;
  }
}

std::string Lowering::emit() {
  MLIRContext *ctx = module.getContext();
  Location loc = m.segment ? m.segment.getLoc() : m.launch.getLoc();
  OpBuilder b(ctx);
  b.setInsertionPointToEnd(module.getBody());
  // A lone herd's device takes the herd's name.
  StringAttr segName =
      m.segment ? m.segment.getSymNameAttr() : m.loneHerd.getSymNameAttr();
  if (!segName)
    segName = b.getStringAttr(
        m.loneHerd
            ? "herd_" + defaultSegName.substr(defaultSegName.rfind('_') + 1)
            : defaultSegName);
  auto dev = AIE::DeviceOp::create(b, loc, AIE::AIEDeviceAttr::get(ctx, device),
                                   segName, nullptr);
  dev.getRegion().emplaceBlock();
  // Cores compute with 32-bit indices.
  dev->setAttr(DLTIDialect::kDataLayoutAttrName,
               DataLayoutSpecAttr::get(
                   ctx, {DataLayoutEntryAttr::get(b.getIndexType(),
                                                  b.getI64IntegerAttr(32))}));
  b.setInsertionPointToStart(&dev.getRegion().front());
  Type idx = b.getIndexType();

  llvm::SmallPtrSet<Operation *, 4> callees;
  for (Model::Herd &H : m.herds)
    H.op.walk([&](func::CallOp call) {
      if (auto f =
              module.lookupSymbol<func::FuncOp>(call.getCalleeAttr().getAttr()))
        callees.insert(f);
    });

  llvm::DenseMap<std::pair<int, int>, AIE::TileOp> tiles;
  llvm::DenseMap<Operation *, int> nextLock;
  auto tile = [&](int col, int row) {
    auto &t = tiles[{col, row}];
    if (!t) {
      t = AIE::TileOp::create(b, loc, idx, b.getI32IntegerAttr(col),
                              b.getI32IntegerAttr(row));
      nextLock[t] = res.locks[{col, row}];
    }
    return t;
  };
  // Tiles first, in a fixed order: shims, memtiles, cores.
  {
    std::set<std::pair<int, int>> want;
    for (auto &[_, p] : m.src)
      want.insert({p.col, p.row});
    for (auto &[_, p] : m.dst)
      want.insert({p.col, p.row});
    for (Core &c : m.cores)
      want.insert({(int)c.col, (int)c.row});
    SmallVector<std::pair<int, int>> order(want.begin(), want.end());
    llvm::stable_sort(order, [](auto a, auto x) {
      return std::make_pair(a.second, a.first) <
             std::make_pair(x.second, x.first);
    });
    for (auto [c, r] : order)
      tile(c, r);
  }
  auto lock = [&](AIE::TileOp t, int init) -> Value {
    int id = nextLock[t]++;
    return AIE::LockOp::create(b, loc, t, b.getI32IntegerAttr(id),
                               b.getI32IntegerAttr(init), StringAttr());
  };
  int bufCount = 0;
  auto buffer = [&](AIE::TileOp t, MemRefType ty) -> Value {
    return AIE::BufferOp::create(
        b, loc, ty, t,
        b.getStringAttr(res.prefix + "buf" + std::to_string(bufCount++)));
  };

  // Memtile buffers and their lock pairs.
  int memRow = m.dst.empty() ? 1 : 1;
  for (int r = 0; r < tm.rows(); ++r)
    if (tm.isMemTile(0, r)) {
      memRow = r;
      break;
    }
  // Per buffer: a counting pair, or a pair per fill (drain) of a round.
  struct BufPairs {
    Value buf;
    SmallVector<Value> prod, cons;
    llvm::StringMap<Value> sinkLock; // a sink's lock per filling subchannel
  };
  SmallVector<BufPairs> l2;
  for (L2Buf &lb : m.l2bufs) {
    AIE::TileOp t = tile(lb.mem, memRow);
    BufPairs bp;
    bp.buf = buffer(t, cast<MemRefType>(lb.alloc.getType()));
    if (lb.sink) {
      l2.push_back(bp);
      continue;
    }
    if (!lb.fillReads.empty()) {
      // (the first fill waits for the sends of the last)
      bp.prod.push_back(lock(t, lb.fillReads[lb.fillPairOf[0]].first));
      bp.cons.push_back(lock(t, 0));
      l2.push_back(bp);
      continue;
    }
    if (!lb.phases.empty()) {
      // (the first phase's lock holds what the last releases into it)
      int n = lb.phases.size(), last = lb.phases.back(), first = lb.phases[0];
      int g = std::gcd(last, first);
      for (int i = 0; i < n; ++i)
        bp.prod.push_back(lock(t, i ? 0 : last * (first / g)));
      l2.push_back(bp);
      continue;
    }
    if (lb.turns) {
      for (unsigned i = 0; i < lb.turns; ++i) {
        bp.prod.push_back(lock(t, 1));
        bp.cons.push_back(lock(t, 0));
      }
      l2.push_back(bp);
      continue;
    }
    if (lb.chain) {
      for (int i = 0; i <= lb.fills; ++i)
        bp.prod.push_back(lock(t, i ? 0 : lb.drains));
      l2.push_back(bp);
      continue;
    }
    if (lb.drainChain) {
      for (int i = 0; i <= lb.drains; ++i)
        bp.prod.push_back(lock(t, i ? 0 : 1));
      l2.push_back(bp);
      continue;
    }
    if (lb.fillPairs || lb.drainPairs) {
      for (auto &[_, cnt] : lb.pairs) {
        bp.prod.push_back(lock(t, cnt));
        bp.cons.push_back(lock(t, 0));
      }
    } else {
      bp.prod.push_back(lock(t, lb.fills * lb.drains));
      bp.cons.push_back(lock(t, 0));
    }
    l2.push_back(bp);
  }
  // Memtile chains, per memtile.
  std::map<int, SmallVector<DmaChain>> memChains;
  // Host chains' tasks: the sequence writes and starts them every dispatch
  // (see L2End::hostChain), per task its memtile, the segment loop whose
  // trip count repeats it, and per BD its transfer's issue.
  struct HostChainTask {
    int mem;
    DmaChain chain;
    SmallVector<int64_t> issues;
    /// Its BDs' runs: these many, and per run-time segment loop, these many
    /// a trip.
    int64_t fixed = 0;
    SmallVector<std::pair<Operation *, int64_t>> loops;
  };
  std::vector<HostChainTask> hostChainTasks;
  // Sends cores start: their descriptors.
  struct MemTemplate {
    StringRef end;
    int col, ch;
    DmaChain::Bd bd;
    uint32_t bdId;
  };
  SmallVector<MemTemplate> memTemplates;
  llvm::DenseMap<int, int64_t> memTop;
  std::map<std::pair<int, int>, int> memTopBd;
  for (auto &[k, e] : m.l2ends) {
    DmaChain c{
        e.fill ? AIE::DMAChannelDir::S2MM : AIE::DMAChannelDir::MM2S, e.ch, {}};
    SmallVector<unsigned> opStart;
    for (L2Op &o : e.ops) {
      opStart.push_back(c.bds.size());
      L2Buf &lb = m.l2bufs[o.first];
      BufPairs &bp = l2[o.first];
      Pattern empty;
      // This side's own pair, and whether it must wait for (and free) the
      // other side's several pairs.
      bool otherPairs = e.fill ? lb.drainPairs : lb.fillPairs;
      bool ownPairs = e.fill ? lb.fillPairs : lb.drainPairs;
      SmallVector<Value> &mine = e.fill ? bp.prod : bp.cons;
      SmallVector<Value> &theirs = e.fill ? bp.cons : bp.prod;
      if (lb.sink) {
        // Each fill takes its lock and gives it back: nothing waits for it.
        Value &l = bp.sinkLock[e.sub];
        if (!l)
          l = lock(tile(lb.mem, memRow), 1);
        c.bds.push_back({l, 1, bp.buf, l, 1, o.second});
      } else if (!lb.fillReads.empty()) {
        if (e.fill) {
          auto [prev, own] = lb.fillReads[o.k];
          c.bds.push_back(
              {bp.prod[0], prev, bp.buf, bp.cons[0], own, o.second});
          c.bds.back().acqEqual = o.eqAcquire;
        } else {
          c.bds.push_back({bp.cons[0], 1, bp.buf, bp.prod[0], 1, o.second});
        }
      } else if (!lb.phases.empty()) {
        // Phase p takes, per transfer, its share of what phase p - 1
        // released, and releases its share of what phase p + 1 takes.
        int n = lb.phases.size(), p = o.k;
        int prev = lb.phases[(p + n - 1) % n], cur = lb.phases[p],
            next = lb.phases[(p + 1) % n];
        int acq = prev / std::gcd(prev, cur);
        int rel = next / std::gcd(cur, next);
        c.bds.push_back(
            {bp.prod[p], acq, bp.buf, bp.prod[(p + 1) % n], rel, o.second});
      } else if (lb.turns) {
        c.bds.push_back({mine[o.k], 1, bp.buf, theirs[o.k], 1, o.second});
      } else if (lb.chain) {
        int f = lb.fills, d = lb.drains;
        if (e.fill)
          c.bds.push_back(
              {bp.prod[o.k], d, bp.buf, bp.prod[o.k + 1], d, o.second});
        else
          c.bds.push_back({bp.prod[f], 1, bp.buf, bp.prod[0], 1, o.second});
      } else if (lb.drainChain) {
        int d = lb.drains;
        if (e.fill)
          c.bds.push_back({bp.prod[0], 1, bp.buf, bp.prod[1], 1, o.second});
        else
          c.bds.push_back({bp.prod[o.k + 1], 1, bp.buf,
                           bp.prod[(o.k + 2) % (d + 1)], 1, o.second});
      } else if (otherPairs) {
        // Each pair's transfers of the round, then its credits back.
        int n = mine.size();
        auto cnt = [&](int i) { return lb.pairs[i].second; };
        for (int i = 1; i < n; ++i)
          c.bds.push_back({mine[i], cnt(i), bp.buf, theirs[i], 0, empty});
        c.bds.push_back({mine[0], cnt(0), bp.buf, theirs[0], cnt(0), o.second});
        for (int i = 1; i < n; ++i) {
          DmaChain::Bd sync{mine[i], cnt(i), bp.buf, theirs[i], cnt(i), empty};
          sync.acqDisabled = true;
          c.bds.push_back(sync);
        }
      } else if (ownPairs) {
        unsigned i = lb.pairOf(e.sub);
        c.bds.push_back({mine[i], 1, bp.buf, theirs[i], 1, o.second});
      } else {
        int acqV = e.fill ? lb.drains : lb.fills;
        c.bds.push_back({mine[0], acqV, bp.buf, theirs[0], acqV, o.second});
      }
    }
    c.pktId = m.pktId.count(e.sub) ? m.pktId.lookup(e.sub) : -1;
    // Finite tasks, one per unit, one after another on the channel.
    if (!e.tasks.empty()) {
      opStart.push_back(c.bds.size());
      unsigned op = 0;
      if (e.hostChain) {
        for (auto [ui, unit] : llvm::enumerate(e.tasks)) {
          DmaChain u{c.dir, c.channel, {}};
          u.pktId = c.pktId;
          u.repeat = unit.second - 1;
          u.bds.assign(c.bds.begin() + opStart[op],
                       c.bds.begin() + opStart[op + unit.first]);
          SmallVector<int64_t> issues;
          for (unsigned i = op; i < op + unit.first; ++i)
            issues.push_back(e.ops[i].hostChain);
          op += unit.first;
          // (a unit of the same BDs as the one before it: one task, run as
          // often as both, as air-to-aie's)
          auto sameBd = [](const DmaChain::Bd &x, const DmaChain::Bd &y) {
            return x.acq == y.acq && x.acqVal == y.acqVal && x.buf == y.buf &&
                   x.rel == y.rel && x.relVal == y.relVal && x.pat == y.pat &&
                   x.acqDisabled == y.acqDisabled && x.pktId == y.pktId &&
                   x.acqEqual == y.acqEqual;
          };
          if (ui > 0) {
            HostChainTask &prev = hostChainTasks.back();
            // (issues alike: the same length, in the same units)
            auto sameIssue = [&](int64_t x, int64_t y) {
              air::ChannelIssueOp a = m.hostChainIssues.lookup(x),
                                  c = m.hostChainIssues.lookup(y);
              if (!a || !c)
                return x == y;
              return a.getLength() == c.getLength() &&
                     a->getAttr("air.length_bound") ==
                         c->getAttr("air.length_bound");
            };
            if (llvm::equal(prev.issues, issues, sameIssue) &&
                llvm::equal(prev.chain.bds, u.bds, sameBd)) {
              if (Operation *l = e.taskLoops[ui])
                prev.loops.push_back({l, unit.second});
              else
                prev.fixed += unit.second;
              continue;
            }
          }
          HostChainTask hc{e.mem, std::move(u), std::move(issues)};
          if (Operation *l = e.taskLoops[ui])
            hc.loops.push_back({l, unit.second});
          else
            hc.fixed = unit.second;
          hostChainTasks.push_back(std::move(hc));
        }
        continue;
      }
      for (auto [len, reps] : e.tasks) {
        DmaChain u{c.dir, c.channel, {}};
        u.pktId = c.pktId;
        u.repeat = reps - 1;
        u.bds.assign(c.bds.begin() + opStart[op],
                     c.bds.begin() + opStart[op + len]);
        memChains[e.mem].push_back(std::move(u));
        op += len;
      }
      continue;
    }
    if (e.issued >= 0) {
      // Its descriptor, at a fixed address the core can write: the buffer
      // at the top of the memtile, the BD the highest its channel reaches.
      auto buf = cast<AIE::BufferOp>(c.bds.front().buf.getDefiningOp());
      if (!buf.getAddress()) {
        int64_t &top =
            memTop.try_emplace(e.mem, tm.getMemTileSize()).first->second;
        int64_t addr = (top - (int64_t)buf.getAllocationSize()) & ~int64_t(63);
        if (addr < 0) {
          emitFailure = "@" + e.sub + " buffer does not fit at the top";
          break;
        }
        buf.setAddressAttr(b.getI32IntegerAttr(addr));
        top = addr;
      }
      int &next =
          memTopBd
              .try_emplace(
                  {e.mem, e.ch % 2},
                  e.ch % 2
                      ? (int)tm.getNumBDs(AIE::AIETileType::MemTile) - 1
                      : (int)tm.getNumBDs(AIE::AIETileType::MemTile) / 2 - 1)
              .first->second;
      memTemplates.push_back({k, e.mem, e.ch, c.bds.front(), (uint32_t)next--});
      continue;
    }
    memChains[e.mem].push_back(std::move(c));
  }

  // L1 buffers from outside the herds: a buffer per core, or, used by
  // several herds or passing data between a herd's cores, one they share,
  // made once the cores exist; a stand-in until then.
  llvm::MapVector<Value, Value> sharedL1; // operand -> stand-in
  SmallVector<llvm::DenseMap<Value, Value>> l1Of(m.cores.size());
  {
    llvm::MapVector<Value, llvm::SmallSetVector<Operation *, 2>> herdsOf;
    for (Model::Herd &H : m.herds)
      for (auto [arg, opnd] : H.l1)
        herdsOf[opnd].insert(H.op);
    for (auto &[opnd, hs] : herdsOf)
      if (hs.size() > 1 || crossCore(cast<air::HerdOp>(hs.front()), opnd)) {
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToStart(&dev.getRegion().front());
        sharedL1[opnd] =
            memref::AllocOp::create(b, loc, cast<MemRefType>(opnd.getType()));
      }
    for (auto [ci, c] : llvm::enumerate(m.cores))
      for (auto [arg, opnd] : m.herds[c.herd].l1)
        l1Of[ci][arg] =
            sharedL1.count(opnd)
                ? sharedL1[opnd]
                : buffer(tile(c.col, c.row), cast<MemRefType>(opnd.getType()));
  }

  // Core buffers and rings.
  struct RingLocks {
    Value prod, cons;
  };
  SmallVector<llvm::DenseMap<Operation *, Value>> l1Buf(m.cores.size());
  SmallVector<RingLocks> ringLocks;
  SmallVector<SmallVector<DmaChain>> coreChains(m.cores.size());
  for (unsigned ci = 0; ci < m.cores.size(); ++ci) {
    Core &c = m.cores[ci];
    AIE::TileOp t = tile(c.col, c.row);
    // The buffers of the branches this tile takes.
    std::function<void(Block &)> visit = [&](Block &blk) {
      for (Operation &op : blk) {
        if (auto a = dyn_cast<memref::AllocOp>(op))
          if (!l1Buf[ci].count(a)) {
            Value buf = buffer(t, cast<MemRefType>(a.getType()));
            // (a requested bank: aie-assign-buffer-addresses places it there)
            if (auto bank = a->getAttrOfType<IntegerAttr>("aie.mem_bank"))
              buf.getDefiningOp<AIE::BufferOp>().setMemBankAttr(
                  b.getI32IntegerAttr(bank.getInt()));
            l1Buf[ci][a] = buf;
          }
        if (isa<affine::AffineIfOp, scf::IfOp, scf::IndexSwitchOp>(op))
          if (auto tb = takenBlock(&op, c.env)) {
            if (*tb)
              visit(**tb);
            continue;
          }
        for (Region &r : op.getRegions())
          for (Block &nb : r)
            visit(nb);
      }
    };
    visit(m.herds[c.herd].op.getBody().front());
    for (auto [x, y] : c.l1Alias) {
      if (Value own = l1Buf[ci].lookup(x); own && own != l1Buf[ci][y])
        own.getDefiningOp()->erase();
      l1Buf[ci][x] = l1Buf[ci][y];
    }
    // Buffers an npu_mmio channel fills with a constant.
    for (auto [a, init] : m.initOf)
      if (Value buf = l1Buf[ci].lookup(a)) {
        auto ty = cast<MemRefType>(buf.getType());
        cast<AIE::BufferOp>(buf.getDefiningOp())
            .setInitialValueAttr(init.reshape(
                RankedTensorType::get(ty.getShape(), ty.getElementType())));
      }
    // A herd's own L1 operand: its rings name the operand's alloc.
    for (auto [arg, opnd] : m.herds[c.herd].l1)
      if (auto a = allocOf(opnd))
        l1Buf[ci][a] = l1Of[ci][arg];
  }
  // Core-started receives: a lock pair each, and the buffer at a fixed
  // address at the top of the tile's memory, as the core writes the
  // descriptor's address itself.
  SmallVector<RingLocks> issuedLocks;
  llvm::DenseMap<unsigned, int64_t> issueTop;
  for (Model::L1Issue &li : m.l1Issues) {
    Core &c = m.cores[li.core];
    AIE::TileOp t = tile(c.col, c.row);
    issuedLocks.push_back({lock(t, 1), lock(t, 0)});
    auto buf = cast<AIE::BufferOp>(l1Buf[li.core][li.buf].getDefiningOp());
    int64_t &top =
        issueTop.try_emplace(li.core, tm.getLocalMemorySize()).first->second;
    int64_t addr = (top - (int64_t)buf.getAllocationSize()) & ~int64_t(63);
    if (addr < 0) {
      emitFailure = "@" + li.sub + " buffer does not fit at the top of memory";
      break;
    }
    buf.setAddressAttr(b.getI32IntegerAttr(addr));
    top = addr;
  }
  // Per ring with a lock pair per slot: the pairs.
  std::vector<SmallVector<RingLocks>> slotLocks(m.rings.size());
  for (auto [ri, r] : llvm::enumerate(m.rings)) {
    AIE::TileOp t = tile(m.cores[r.core].col, m.cores[r.core].row);
    if (r.perSlot) {
      // Slots the core frees in the order it takes them share a counting
      // pair: each op, in program order, joins the first group whose last
      // slot the core frees no later. A relayed slot, which a DMA frees,
      // keeps a pair of its own.
      SmallVector<int> group(r.slots, -1);
      SmallVector<std::pair<int, unsigned>> groups; // last edge, slots
      bool grouped = r.outOfOrder && r.ops.size() == r.slots &&
                     r.maxTimes == 1 && r.chainNext < 0 && !r.chainFirst;
      for (unsigned i = 0; grouped && i < r.ops.size(); ++i) {
        unsigned slot = r.slotOf(i);
        int g = -1;
        if (!llvm::is_contained(r.relayedBufs, r.bufs[i]))
          for (auto [gi, gr] : llvm::enumerate(groups))
            if (gr.first >= 0 && gr.first <= r.edges[i]) {
              g = gi;
              break;
            }
        if (g < 0) {
          g = groups.size();
          groups.push_back({-1, 0});
        }
        groups[g] = {llvm::is_contained(r.relayedBufs, r.bufs[i]) ? -1
                                                                  : r.edges[i],
                     groups[g].second + 1};
        group[slot] = g;
      }
      if (grouped && groups.size() < r.slots) {
        SmallVector<RingLocks> pairs;
        for (auto [_, n] : groups)
          pairs.push_back({lock(t, n), lock(t, 0)});
        for (unsigned s = 0; s < r.slots; ++s)
          slotLocks[ri].push_back(pairs[group[s]]);
      } else {
        for (unsigned s = 0; s < r.slots; ++s)
          slotLocks[ri].push_back({lock(t, r.maxTimes), lock(t, 0)});
      }
      ringLocks.push_back(slotLocks[ri].front());
      continue;
    }
    // A relay's drain takes the slots as the core hands them over, so its
    // count starts at 0; it frees them to the fill ring.
    // (a relay's own producer lock goes unused: the core does not take its
    // slots, and its DMA frees the fill ring's)
    RingLocks lk{r.relayOf >= 0
                     ? Value()
                     : lock(t, r.chainNext >= 0 && !r.chainFirst ? 0
                               : r.lineBuffer                    ? 1
                                              : r.slots * r.maxTimes),
                 lock(t, 0)};
    ringLocks.push_back(lk);
  }
  // The lock pair op i of ring ri takes.
  auto pairOf = [&](unsigned ri, unsigned i) {
    Ring &r = m.rings[ri];
    return r.perSlot ? slotLocks[ri][r.slotOf(i)] : ringLocks[ri];
  };
  // Per ring, its chain and the program position of each BD's op.
  std::vector<DmaChain> ringChain;
  std::vector<SmallVector<unsigned>> bdAt(m.rings.size());
  llvm::DenseMap<Operation *, unsigned> opPos;
  for (Model::Herd &H : m.herds)
    H.op.walk<WalkOrder::PreOrder>(
        [&](Operation *op) { opPos.try_emplace(op, opPos.size()); });
  for (auto [ri, r] : llvm::enumerate(m.rings)) {
    RingLocks lk = ringLocks[ri];
    Value freed = r.relayOf >= 0 ? ringLocks[r.relayOf].prod : lk.prod;
    DmaChain c{
        r.fill ? AIE::DMAChannelDir::S2MM : AIE::DMAChannelDir::MM2S, r.ch, {}};
    ArrayRef<unsigned> seq = r.bdOps;
    for (unsigned j = 0; j < r.period; ++j) {
      unsigned i = seq[j];
      Value buf = l1Buf[r.core][r.bufs[i]];
      if (r.perSlot) {
        lk = pairOf(ri, i);
        freed = lk.prod;
      }
      // (a slot it relays from a fill ring of a lock pair per slot)
      if (r.relayOf >= 0 && m.rings[r.relayOf].perSlot) {
        Ring &rf = m.rings[r.relayOf];
        unsigned slot =
            llvm::find(rf.slotBufs, r.bufs[i]) - rf.slotBufs.begin();
        freed = slotLocks[r.relayOf][slot].prod;
      }
      if (r.fill) {
        c.bds.push_back({lk.prod, 1, buf, lk.cons, 1, r.pats[i]});
      } else {
        c.bds.push_back({lk.cons, 1, buf, freed, 1, r.pats[i]});
      }
      bdAt[ri].push_back(opPos.lookup(r.ops[i]));
    }
    c.pktId = m.pktId.count(r.sub) ? m.pktId.lookup(r.sub) : -1;
    ringChain.push_back(std::move(c));
  }
  // Rings sharing a channel: one chain of their BDs in program order, each
  // with its own packet id.
  for (auto [ri, r] : llvm::enumerate(m.rings)) {
    if (r.mergedInto < 0)
      continue;
    DmaChain &root = ringChain[r.mergedInto];
    for (DmaChain *ch : {&root, &ringChain[ri]})
      for (auto &bd : ch->bds)
        if (bd.pktId < 0)
          bd.pktId = ch->pktId;
    root.bds.append(ringChain[ri].bds);
    bdAt[r.mergedInto].append(bdAt[ri]);
  }
  for (auto [ri, r] : llvm::enumerate(m.rings)) {
    if (r.mergedInto >= 0)
      continue;
    DmaChain &c = ringChain[ri];
    SmallVector<unsigned> idx;
    for (unsigned j = 0; j < c.bds.size(); ++j)
      idx.push_back(j);
    ArrayRef<unsigned> at = bdAt[ri];
    llvm::stable_sort(idx,
                      [&](unsigned a, unsigned b) { return at[a] < at[b]; });
    SmallVector<DmaChain::Bd> sorted;
    for (unsigned j : idx)
      sorted.push_back(c.bds[j]);
    c.bds = std::move(sorted);
    coreChains[r.core].push_back(std::move(c));
  }

  // Shim allocations and flows.
  llvm::StringSet<> allocated;
  SmallVector<ShimTask *> allocOrder;
  for (ShimTask &t : m.tasks)
    allocOrder.push_back(&t);
  if (reruns)
    llvm::stable_sort(allocOrder, [](ShimTask *a, ShimTask *b) {
      return std::make_pair(a->isPut, a->sub) <
             std::make_pair(b->isPut, b->sub);
    });
  for (ShimTask *tp : allocOrder) {
    ShimTask &t = *tp;
    if (!allocated.insert(t.sub).second)
      continue;
    bool mm2s = t.isPut;
    StringRef sym = m.shimAlloc[t.sub];
    Port p = mm2s ? m.src.lookup(t.sub) : m.dst.lookup(t.sub);
    AIE::ShimDMAAllocationOp::create(
        b, loc, b.getStringAttr(sym), tile(p.col, p.row),
        AIE::DMAChannelDirAttr::get(ctx, mm2s ? AIE::DMAChannelDir::MM2S
                                              : AIE::DMAChannelDir::S2MM),
        b.getI64IntegerAttr(p.ch), b.getBoolAttr(false), nullptr, nullptr);
  }
  for (auto &[s, rs] : m.streams) {
    Port sp = m.src.lookup(s);
    // A packet stream: a packet flow from its sender per id, to the
    // receivers of that id that keep (or strip) the header alike.
    if (m.packetEnds.contains(s)) {
      llvm::MapVector<std::pair<int, int>, SmallVector<StringRef>> groups;
      for (StringRef r : rs)
        for (int id : m.flowIds.lookup(r))
          groups[{id, (int)m.keepHeader.contains(r)}].push_back(r);
      for (auto &[key, dests] : groups) {
        auto pf = AIE::PacketFlowOp::create(
            b, loc, (uint8_t)key.first,
            key.second ? b.getBoolAttr(true) : nullptr, nullptr);
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToStart(b.createBlock(&pf.getPorts()));
        AIE::PacketSourceOp::create(b, loc, tile(sp.col, sp.row),
                                    AIE::WireBundle::DMA, sp.ch);
        for (StringRef r : dests) {
          Port dp = m.dst.lookup(r);
          AIE::PacketDestOp::create(b, loc, tile(dp.col, dp.row),
                                    AIE::WireBundle::DMA, dp.ch);
        }
        AIE::EndOp::create(b, loc);
      }
      continue;
    }
    for (StringRef r : rs) {
      Port dp = m.dst.lookup(r);
      auto bundle = [](const Port &p) {
        return p.core ? AIE::WireBundle::Core : AIE::WireBundle::DMA;
      };
      AIE::FlowOp::create(b, loc, tile(sp.col, sp.row), bundle(sp), sp.ch,
                          tile(dp.col, dp.row), bundle(dp), dp.ch);
    }
  }

  std::set<std::pair<int, int>> cascadeLinks;
  for (auto &[k, cs] : m.cascades)
    for (auto [src, dst] : cs.links) {
      if (!cascadeLinks.insert({src, dst}).second)
        continue;
      Core &a = m.cores[src], &d = m.cores[dst];
      AIE::CascadeFlowOp::create(b, loc, tile(a.col, a.row),
                                 tile(d.col, d.row));
    }

  // DMA programs.
  for (auto &[col, chains] : memChains) {
    auto memDma = AIE::MemTileDMAOp::create(b, loc, idx, tile(col, memRow));
    OpBuilder::InsertionGuard g(b);
    emitChains(b, loc, memDma.getRegion(), chains);
  }
  for (unsigned ci = 0; ci < m.cores.size(); ++ci) {
    Core &c = m.cores[ci];
    if (coreChains[ci].empty())
      continue;
    auto mem = AIE::MemOp::create(b, loc, idx, tile(c.col, c.row));
    OpBuilder::InsertionGuard g(b);
    emitChains(b, loc, mem.getRegion(), coreChains[ci]);
  }

  // Run-time herd arguments: per core, a buffer and the lock that says it
  // holds a run's values.
  SmallVector<Value> rtpBuf(m.cores.size()), rtpLock(m.cores.size()),
      rtpFree(m.cores.size());
  SmallVector<std::string> rtpName(m.cores.size());
  for (unsigned ci = 0; ci < m.cores.size(); ++ci) {
    Core &c = m.cores[ci];
    auto &rtp = m.herds[c.herd].rtp;
    if (rtp.empty())
      continue;
    AIE::TileOp t = tile(c.col, c.row);
    std::string at = std::to_string(c.col) + "_" + std::to_string(c.row);
    rtpName[ci] = "__air_herd_rtp_" + at;
    rtpBuf[ci] = AIE::BufferOp::create(
        b, loc, MemRefType::get({(int64_t)rtp.size()}, b.getI32Type()), t,
        b.getStringAttr(rtpName[ci]));
    rtpLock[ci] = AIE::LockOp::create(
        b, loc, t, b.getI32IntegerAttr(nextLock[t]++), b.getI32IntegerAttr(0),
        b.getStringAttr("__air_herd_lock_" + at));
    if (reruns)
      rtpFree[ci] = AIE::LockOp::create(
          b, loc, t, b.getI32IntegerAttr(nextLock[t]++), b.getI32IntegerAttr(1),
          b.getStringAttr("__air_herd_free_" + at));
    // Scratchpad parameters are the module's, one per herd slot, with the
    // sequence argument the host writes each from.
    for (auto &[name, argNo] : m.herds[c.herd].param) {
      if (name.empty() || module.lookupSymbol(name))
        continue;
      OpBuilder mb = OpBuilder::atBlockBegin(module.getBody());
      auto p = AIEX::ScratchpadParameterOp::create(
          mb, loc, mb.getStringAttr(name), TypeAttr::get(mb.getI32Type()),
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
      p->setAttr("air.source", mb.getDenseI64ArrayAttr({argNo, 1, 0}));
    }
  }

  // Cores: the herd body for each tile, without tokens, run forever.
  // (each core's own copies of the herd's L1 operands, narrowed below)
  SmallVector<std::pair<AIE::CoreOp, AIE::BufferOp>> ownCopies;
  for (unsigned ci = 0; ci < m.cores.size(); ++ci) {
    Core &c = m.cores[ci];
    air::HerdOp herd = m.herds[c.herd].op;
    auto linkWith = herd->getAttrOfType<StringAttr>("link_with");
    auto core = AIE::CoreOp::create(b, loc, tile(c.col, c.row));
    if (linkWith)
      core->setAttr("link_with", linkWith);
    if (auto st = herd->getAttrOfType<IntegerAttr>("stack_size"))
      core.setStackSize(st.getInt());
    else
      core.setStackSize(stackSize);
    OpBuilder::InsertionGuard g(b);
    Block *entry = b.createBlock(&core.getBody());
    Block *body = b.createBlock(&core.getBody());
    b.setInsertionPointToEnd(entry);
    cf::BranchOp::create(b, loc, body);
    b.setInsertionPointToEnd(body);
    IRMapping map;
    auto ids = herd.getIds();
    auto szs = herd.getSize();
    map.map(ids[0], arith::ConstantIndexOp::create(b, loc, c.tx));
    map.map(ids[1], arith::ConstantIndexOp::create(b, loc, c.ty));
    map.map(szs[0],
            arith::ConstantIndexOp::create(b, loc, m.herds[c.herd].cols));
    map.map(szs[1],
            arith::ConstantIndexOp::create(b, loc, m.herds[c.herd].rows));
    for (auto [arg, v] : m.herds[c.herd].args)
      map.map(arg, arith::ConstantOp::create(b, loc,
                                             b.getIntegerAttr(arg.getType(), v))
                       .getResult());
    for (auto [arg, v] : l1Of[ci])
      map.map(arg, v);
    // Each run: wait for its arguments, then read them.
    if (rtpBuf[ci]) {
      AIE::UseLockOp::create(b, loc, rtpLock[ci],
                             AIE::LockAction::AcquireGreaterEqual, 1);
      for (auto [i, arg] : llvm::enumerate(m.herds[c.herd].rtp)) {
        StringRef param = m.herds[c.herd].param[i].first;
        Value x;
        if (!param.empty()) {
          x = AIEX::ReadScratchpadParameterOp::create(
              b, loc, b.getI32Type(), FlatSymbolRefAttr::get(ctx, param),
              /*buffer=*/nullptr);
          // The herd lock already holds the core until the run's values are
          // in place.
          core->setAttr("emit_parameter_sync_preamble", b.getBoolAttr(false));
        } else {
          x = memref::LoadOp::create(
              b, loc, rtpBuf[ci],
              ValueRange{arith::ConstantIndexOp::create(b, loc, i)});
        }
        Type ty = arg.getType();
        if (ty.isIndex())
          x = arith::IndexCastOp::create(b, loc, ty, x);
        else if (ty.getIntOrFloatBitWidth() > 32)
          x = arith::ExtSIOp::create(b, loc, ty, x);
        else if (ty.getIntOrFloatBitWidth() < 32)
          x = arith::TruncIOp::create(b, loc, ty, x);
        map.map(arg, x);
      }
      if (rtpFree[ci])
        AIE::UseLockOp::create(b, loc, rtpFree[ci], AIE::LockAction::Release,
                               1);
    }
    llvm::DenseMap<Operation *, unsigned> ringOf; // channel op -> ring
    // The core's slot acquires (drains) and releases (fills), by anchor.
    llvm::DenseMap<Operation *, SmallVector<std::pair<Value, int>>>
        acquireBefore, releaseAfter, releaseBefore;
    llvm::DenseMap<Operation *, int> sends;    // a put's credits
    llvm::DenseMap<Operation *, Value> consOf; // the lock a get or put uses
    for (auto &[_, ri] : c.ringIdx) {
      Ring &r = m.rings[ri];
      for (auto [i, op] : llvm::enumerate(r.ops)) {
        ringOf[op] = ri;
        sends[op] = r.times[i];
        consOf[op] = pairOf(ri, i).cons;
      }
      // In a relay the DMAs free and take the slots, not the core.
      if (r.relayed || r.relayOf >= 0)
        continue;
      for (auto [i, a] : llvm::enumerate(r.anchors))
        if (!llvm::is_contained(r.relayedBufs, r.bufs[i]))
          (r.fill ? releaseAfter : acquireBefore)[a].push_back(
              {r.chainNext >= 0 ? pairOf(r.chainNext, 0).prod
                                : pairOf(ri, i).prod,
               r.times[i]});
      // A slot written before the loop its sends are in: the core takes all
      // its credits before the write (the last run's sends done) and gives
      // them back at the loop, whose sends each take theirs.
      if (!r.preLoop.empty()) {
        if (r.slots != 1 || r.perSlot || r.chainNext >= 0 ||
            r.relayedBufs.size())
          emitFailure = "@" + r.sub + " written before its sends' loop";
        int all = r.slots * r.maxTimes;
        for (auto [loop, first] : r.preLoop) {
          acquireBefore[first].push_back({pairOf(ri, 0).prod, all});
          releaseBefore[loop].push_back({pairOf(ri, 0).prod, all});
        }
      }
    }
    for (auto [ii, li] : llvm::enumerate(m.l1Issues)) {
      if (li.core != ci)
        continue;
      for (auto [j, op] : llvm::enumerate(li.ops)) {
        consOf[op] = issuedLocks[ii].cons;
        releaseAfter[li.anchors[j]].push_back({issuedLocks[ii].prod, 1});
      }
    }
    // Constants defined above the herd and used in it.
    herd.getBody().walk([&](Operation *op) {
      for (Value v : op->getOperands())
        if (auto d = v.getDefiningOp())
          if (!herd->isAncestor(d) && !map.contains(v) &&
              isa<arith::ConstantOp>(d))
            map.map(v, b.clone(*d)->getResult(0));
    });
    std::function<void(Block &, Block *)> cloneBlock;
    cloneBlock = [&](Block &src, Block *dst) {
      SmallVector<Operation *> flat;
      (void)flatten(src, c.env, flat);
      OpBuilder::InsertionGuard g2(b);
      b.setInsertionPointToEnd(dst);
      for (Operation *opp : flat) {
        Operation &op = *opp;
        if (auto it = acquireBefore.find(&op); it != acquireBefore.end())
          for (auto [l, n] : it->second)
            AIE::UseLockOp::create(b, loc, l,
                                   AIE::LockAction::AcquireGreaterEqual, n);
        if (auto it = releaseBefore.find(&op); it != releaseBefore.end())
          for (auto [l, n] : it->second)
            AIE::UseLockOp::create(b, loc, l, AIE::LockAction::Release, n);
        if (isa<affine::AffineIfOp, scf::IfOp, scf::IndexSwitchOp>(op) &&
            takenBlock(&op, c.env)) {
          // The taken block's ops are cloned; bind the results to what it
          // yields.
          if (Block *tb = *takenBlock(&op, c.env))
            for (auto [r, v] :
                 llvm::zip(op.getResults(), tb->getTerminator()->getOperands()))
              if (!isa<air::AsyncTokenType>(r.getType()))
                map.map(r, map.lookupOrDefault(v));
        } else if (auto i = dyn_cast<scf::IfOp>(op)) {
          // A branch on data: kept, tokens dropped.
          SmallVector<Type> types;
          SmallVector<unsigned> kept;
          for (auto [j, r] : llvm::enumerate(i.getResults()))
            if (!isa<air::AsyncTokenType>(r.getType())) {
              types.push_back(r.getType());
              kept.push_back(j);
            }
          auto ni = scf::IfOp::create(b, i.getLoc(), types,
                                      map.lookupOrDefault(i.getCondition()),
                                      !i.getElseRegion().empty());
          for (auto [rs, rd] :
               {std::make_pair(&i.getThenRegion(), &ni.getThenRegion()),
                std::make_pair(&i.getElseRegion(), &ni.getElseRegion())}) {
            if (rs->empty())
              continue;
            Block *nb = &rd->front();
            if (!nb->empty() && nb->back().hasTrait<OpTrait::IsTerminator>())
              nb->back().erase();
            cloneBlock(rs->front(), nb);
            SmallVector<Value> ys;
            for (Value v : rs->front().getTerminator()->getOperands())
              if (!isa<air::AsyncTokenType>(v.getType()))
                ys.push_back(map.lookupOrDefault(v));
            OpBuilder::InsertionGuard g4(b);
            b.setInsertionPointToEnd(nb);
            scf::YieldOp::create(b, i.getLoc(), ys);
          }
          for (auto [j, k] : llvm::enumerate(kept))
            map.map(i.getResult(k), ni.getResult(j));
        } else if (auto sw = dyn_cast<scf::IndexSwitchOp>(op)) {
          // A switch on data: kept, tokens dropped.
          SmallVector<Type> types;
          SmallVector<unsigned> kept;
          for (auto [j, r] : llvm::enumerate(sw.getResults()))
            if (!isa<air::AsyncTokenType>(r.getType())) {
              types.push_back(r.getType());
              kept.push_back(j);
            }
          auto ns = scf::IndexSwitchOp::create(b, sw.getLoc(), types,
                                               map.lookupOrDefault(sw.getArg()),
                                               sw.getCases(), sw.getNumCases());
          SmallVector<std::pair<Region *, Region *>> regions{
              {&sw.getDefaultRegion(), &ns.getDefaultRegion()}};
          for (auto [rs, rd] :
               llvm::zip(sw.getCaseRegions(), ns.getCaseRegions()))
            regions.push_back({&rs, &rd});
          for (auto [rs, rd] : regions) {
            Block *nb = new Block();
            rd->push_back(nb);
            cloneBlock(rs->front(), nb);
            SmallVector<Value> ys;
            for (Value v : rs->front().getTerminator()->getOperands())
              if (!isa<air::AsyncTokenType>(v.getType()))
                ys.push_back(map.lookupOrDefault(v));
            OpBuilder::InsertionGuard g4(b);
            b.setInsertionPointToEnd(nb);
            scf::YieldOp::create(b, sw.getLoc(), ys);
          }
          for (auto [j, k] : llvm::enumerate(kept))
            map.map(sw.getResult(k), ns.getResult(j));
        } else if (auto e = dyn_cast<air::ExecuteOp>(op)) {
          Block &eb = e.getBody();
          for (Operation &in : eb.without_terminator()) {
            if (auto a = dyn_cast<memref::AllocOp>(in)) {
              map.map(a.getResult(), l1Buf[ci][a]);
              continue;
            }
            if (isa<memref::DeallocOp>(in))
              continue;
            b.clone(in, map);
          }
          auto term = cast<air::ExecuteTerminatorOp>(eb.getTerminator());
          for (auto [r, v] : llvm::zip(e.getResults(), term.getOperands()))
            map.map(r, map.lookupOrDefault(v));
        } else if (isa<air::WaitAllOp>(op)) {
        } else if (auto al = dyn_cast<memref::AllocOp>(op)) {
          // The core's buffer, which its DMAs use too.
          map.map(al.getResult(), l1Buf[ci][al]);
        } else if (isa<memref::DeallocOp>(op)) {
        } else if (isa<air::ChannelInterface>(op) &&
                   isCascade(cast<air::ChannelInterface>(op))) {
          emitCascade(b, loc, cast<air::ChannelInterface>(op),
                      m.cascadeRun.lookup({ci, &op}), map);
        } else if (isa<air::ChannelStreamGetOp, air::ChannelStreamPutOp>(op)) {
          // The kernel takes the core's stream port by number.
          int port = m.streamPort.lookup({ci, &op});
          map.map(op.getResult(0),
                  arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(port))
                      .getResult());
        } else if (isa<air::ChannelIssueOp>(op)) {
          // Lowered once the device's DMAs and flows are all there.
          auto n = cast<air::ChannelIssueOp>(b.clone(op, map));
          n.getAsyncDependenciesMutable().clear();
        } else if (auto get = dyn_cast<air::ChannelGetOp>(op)) {
          if (!m.mmioData.count(get.getChanName()))
            AIE::UseLockOp::create(b, loc, consOf[get],
                                   AIE::LockAction::AcquireGreaterEqual, 1);
        } else if (auto put = dyn_cast<air::ChannelPutOp>(op)) {
          AIE::UseLockOp::create(b, loc, consOf[put], AIE::LockAction::Release,
                                 sends[put]);
        } else if (auto f = dyn_cast<scf::ForOp>(op)) {
          SmallVector<Value> inits;
          SmallVector<unsigned> kept;
          for (auto [i, v] : llvm::enumerate(f.getInitArgs()))
            if (!isa<air::AsyncTokenType>(v.getType())) {
              inits.push_back(map.lookupOrDefault(v));
              kept.push_back(i);
            }
          auto nf = scf::ForOp::create(b, f.getLoc(),
                                       map.lookupOrDefault(f.getLowerBound()),
                                       map.lookupOrDefault(f.getUpperBound()),
                                       map.lookupOrDefault(f.getStep()), inits);
          map.map(f.getInductionVar(), nf.getInductionVar());
          for (auto [j, i] : llvm::enumerate(kept)) {
            map.map(f.getRegionIterArgs()[i], nf.getRegionIterArgs()[j]);
            map.map(f.getResult(i), nf.getResult(j));
          }
          Block *nb = nf.getBody();
          if (!nb->empty() && nb->back().hasTrait<OpTrait::IsTerminator>())
            nb->back().erase();
          cloneBlock(*f.getBody(), nb);
          SmallVector<Value> ys;
          auto y = cast<scf::YieldOp>(f.getBody()->getTerminator());
          for (Value v : y.getOperands())
            if (!isa<air::AsyncTokenType>(v.getType()))
              ys.push_back(map.lookupOrDefault(v));
          OpBuilder::InsertionGuard g3(b);
          b.setInsertionPointToEnd(nb);
          scf::YieldOp::create(b, y.getLoc(), ys);
        } else {
          b.clone(op, map);
        }
        if (auto it = releaseAfter.find(&op); it != releaseAfter.end())
          for (auto [l, n] : it->second)
            AIE::UseLockOp::create(b, loc, l, AIE::LockAction::Release, n);
      }
    };
    // The herd body runs once per launch iteration (times its runs in a
    // segment loop); without the endless loop the core runs it that often.
    if (!emitWhileLoop && m.herds[c.herd].reps > 1) {
      b.setInsertionPointToEnd(body);
      auto reps = scf::ForOp::create(
          b, loc, arith::ConstantIndexOp::create(b, loc, 0),
          arith::ConstantIndexOp::create(b, loc, m.herds[c.herd].reps),
          arith::ConstantIndexOp::create(b, loc, 1));
      Block *rb = reps.getBody();
      rb->getTerminator()->erase();
      cloneBlock(herd.getBody().front(), rb);
      b.setInsertionPointToEnd(rb);
      scf::YieldOp::create(b, loc);
    } else {
      cloneBlock(herd.getBody().front(), body);
    }
    b.setInsertionPointToEnd(body);
    if (emitWhileLoop)
      cf::BranchOp::create(b, loc, body);
    else
      AIE::EndOp::create(b, loc);
    for (auto &[arg, buf] : l1Of[ci])
      if (auto own = buf.getDefiningOp<AIE::BufferOp>())
        ownCopies.push_back({core, own});
  }
  {
    std::string err;
    ScopedDiagnosticHandler h(ctx, [&](Diagnostic &d) {
      if (d.getSeverity() != DiagnosticSeverity::Error)
        return failure();
      if (err.empty())
        err = d.str();
      return success();
    });
    uint64_t id = 0;
    // (with its value, if nothing else uses it)
    auto eraseUseLock = [](AIE::UseLockOp ul) {
      Operation *v = ul.getValue().getDefiningOp();
      ul.erase();
      if (v && v->use_empty() && mlir::isPure(v))
        v->erase();
    };
    // The locks of the rings whose BDs now take a shared buffer's.
    llvm::SetVector<Value> ringLocksDropped;
    for (auto &[opnd, standIn] : sharedL1) {
      llvm::SmallSet<AIE::CoreOp, 2> users;
      for (Operation *u : standIn.getUsers())
        if (auto core = u->getParentOfType<AIE::CoreOp>())
          users.insert(core);
      if (users.empty())
        continue;
      // (on the tile of the core whose DMA moves it, if one does)
      AIE::TileOp owner;
      bool sends = false, fills = false;
      if (auto it = m.sharedDma.find(opnd); it != m.sharedDma.end()) {
        owner = tile(m.cores[it->second].col, m.cores[it->second].row);
        // (its core shares it, through its DMA if not in its code)
        dev.walk([&](AIE::CoreOp core) {
          if (core.getTile() == owner.getResult())
            users.insert(core);
        });
        for (Ring &r : m.rings)
          if (r.core == it->second && llvm::is_contained(r.bufs, allocOf(opnd)))
            (r.fill ? fills : sends) = true;
      }
      AIE::BufferOp made;
      air::SharedL1Dma dma;
      if (failed(air::lowerSharedL1Buffer(standIn, users, id, owner, &made,
                                          !quiet, sends ? &dma : nullptr))) {
        emitFailure = "shared L1 buffer: " + err;
        break;
      }
      // The DMA's BDs.
      if (owner)
        standIn.replaceAllUsesWith(made.getResult());
      // A buffer the cores read or write that the owner's DMA moves: the
      // cores' locks order their accesses among themselves only, so the DMA
      // has to take part in them. One the cores write and the DMA sends, it
      // reads as their reader would, all the writers' at a time; its ring's
      // locks, which the owner's core takes only around its own writes, go.
      if (fills && dma.locked) {
        emitFailure = "shared L1 buffer the cores access that a core's DMA "
                      "fills";
        break;
      }
      if (sends && dma.locked) {
        if (fills || !dma.prod) {
          emitFailure = "shared L1 buffer a core's DMA sends that the cores "
                        "do not only write";
          break;
        }
        for (Operation *u : llvm::to_vector(made->getUsers())) {
          if (!isa<AIE::DMABDOp>(u))
            continue;
          for (auto ul :
               llvm::to_vector(u->getBlock()->getOps<AIE::UseLockOp>())) {
            ringLocksDropped.insert(ul.getLock());
            OpBuilder lb(ul);
            bool acq = ul.getAction() != AIE::LockAction::Release;
            AIE::UseLockOp::create(lb, ul.getLoc(), acq ? dma.cons : dma.prod,
                                   ul.getAction(), dma.count);
            eraseUseLock(ul);
          }
        }
      }
    }
    // (only if no other BD takes them: a ring of the buffer and others)
    for (Value l : ringLocksDropped) {
      if (emitFailure)
        break;
      SmallVector<Operation *> coreUses;
      for (Operation *u : l.getUsers()) {
        if (!u->getParentOfType<AIE::CoreOp>()) {
          emitFailure = "shared L1 buffer a core's DMA sends in turn with "
                        "other buffers";
          break;
        }
        coreUses.push_back(u);
      }
      if (emitFailure)
        break;
      for (Operation *u : coreUses)
        eraseUseLock(cast<AIE::UseLockOp>(u));
      if (l.use_empty())
        l.getDefiningOp()->erase();
    }
    for (auto &[opnd, standIn] : sharedL1)
      if (standIn.use_empty())
        standIn.getDefiningOp()->erase();
      else if (!emitFailure)
        emitFailure = std::string("shared L1 buffer used outside the cores");
  }

  // Transfers the cores start: a core sends control packets to the shim
  // tile whose BD it patches and queues; the host writes the BD and arms
  // the core (see lowerDeviceIssue).
  // A core-started receive's descriptor: the tile's highest BDs.
  auto issuedBd = [&](unsigned ii) {
    unsigned n = 0;
    for (unsigned j = 0; j < ii; ++j)
      n += m.l1Issues[j].core == m.l1Issues[ii].core;
    return (uint32_t)(tm.getNumBDs(AIE::AIETileType::CoreTile) - 1 - n);
  };
  // The locks cores wait on until the runtime sequence has written the
  // descriptors they start.
  llvm::SetVector<Value> templateReady;
  llvm::DenseMap<int64_t, AIE::LockOp> issueArm; // issue id -> arm lock
  llvm::DenseMap<int64_t, int> issueCtrlId;      // issue id -> controller id
  if (!emitFailure && !m.coreIssues.empty()) {
    SmallVector<air::ChannelIssueOp> issues;
    dev.walk([&](air::ChannelIssueOp op) { issues.push_back(op); });
    llvm::DenseMap<int64_t, ShimTask *> taskOf;
    for (ShimTask &t : m.tasks)
      if (t.issueId >= 0)
        taskOf[t.issueId] = &t;
    auto controllerIds = tm.getTileToControllerIdMap(true);
    llvm::DenseSet<int> usedPkt;
    for (auto &[_, ids] : m.flowIds)
      for (int id : ids)
        usedPkt.insert(id);
    auto freePacketId = [&]() {
      int id = 1;
      while (usedPkt.count(id) || llvm::any_of(controllerIds, [&](auto &kv) {
               return kv.second == id;
             }))
        ++id;
      usedPkt.insert(id);
      return id;
    };
    auto packetFlow = [&](int id, Value src, AIE::WireBundle sb, int sc,
                          Value dst, AIE::WireBundle db, int dc) {
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPointToEnd(&dev.getRegion().front());
      auto f = AIE::PacketFlowOp::create(b, loc, id, nullptr, nullptr);
      b.setInsertionPointToStart(b.createBlock(&f.getPorts()));
      AIE::PacketSourceOp::create(b, loc, src, sb, sc);
      AIE::PacketDestOp::create(b, loc, dst, db, dc);
      AIE::EndOp::create(b, loc);
    };
    llvm::DenseMap<Operation *, air::DeviceIssueCore> ics;
    llvm::DenseMap<int64_t, Operation *> issuer;
    llvm::DenseMap<Operation *, int> nextBd;
    llvm::DenseSet<Operation *> onChipCore;
    auto setUp = [&](AIE::CoreOp core, bool onChip) -> bool {
      if (ics.count(core)) {
        if (onChipCore.contains(core) == onChip)
          return true;
        emitFailure = std::string("a core starting on-chip and L3 transfers");
        return false;
      }
      std::string err;
      ScopedDiagnosticHandler h(ctx, [&](Diagnostic &d) {
        if (d.getSeverity() != DiagnosticSeverity::Error)
          return failure();
        err = d.str();
        return success();
      });
      auto ic = air::setUpDeviceIssueCore(core, onChip);
      if (failed(ic)) {
        emitFailure = "core-issued transfer: " + err;
        return false;
      }
      ics[core] = *ic;
      if (onChip)
        onChipCore.insert(core);
      return true;
    };
    for (air::ChannelIssueOp issue : issues) {
      int64_t id = issue.getIssueId();
      auto core = issue->getParentOfType<AIE::CoreOp>();
      auto ctile0 = cast<AIE::TileOp>(core.getTile().getDefiningOp());
      // A receive the core starts on its own tile: it patches the
      // descriptor's address and queues it.
      auto li = llvm::find_if(m.l1Issues, [&](Model::L1Issue &x) {
        Core &c = m.cores[x.core];
        return x.id == id && c.col == ctile0.getCol() &&
               c.row == ctile0.getRow();
      });
      if (li != m.l1Issues.end()) {
        if (!setUp(core, /*onChip=*/true))
          break;
        air::DeviceIssueCore &ic = ics[core];
        auto [pk, newT] = ic.targetPackets.try_emplace(ctile0.getResult());
        if (newT) {
          pk->second = {freePacketId(), -1};
          packetFlow(pk->second.first, ctile0, AIE::WireBundle::DMA, ic.mm2s,
                     ctile0, AIE::WireBundle::TileControl, 0);
        }
        unsigned ii = li - m.l1Issues.begin();
        Core &c = m.cores[li->core];
        auto buf =
            cast<AIE::BufferOp>(l1Buf[li->core][li->buf].getDefiningOp());
        Type elem = cast<MemRefType>(buf.getType()).getElementType();
        int64_t bytes = elem.getIntOrFloatBitWidth() / 8;
        const AIE::DmaBdLayout *layout = tm.getDmaBdLayout(c.col, c.row);
        int64_t addr = *buf.getAddress() + li->pat.offset * bytes;
        uint32_t word = layout->bufferOffset.place(addr / 4);
        if (layout->bufferLength.word == layout->bufferOffset.word)
          word |= layout->bufferLength.place(li->pat.len * bytes / 4);
        templateReady.insert(ic.ready);
        air::lowerOnChipIssue(issue, ic, c.col, c.row, AIE::DMAChannelDir::S2MM,
                              li->ch, issuedBd(ii), pk->second.first, word,
                              elem);
        continue;
      }
      // A memtile send the core starts.
      auto mt = llvm::find_if(memTemplates, [&](MemTemplate &x) {
        return m.l2ends[x.end].issued == id;
      });
      if (mt != memTemplates.end()) {
        if (!setUp(core, /*onChip=*/true))
          break;
        air::DeviceIssueCore &ic = ics[core];
        AIE::TileOp target = tile(mt->col, memRow);
        auto [pk, newT] = ic.targetPackets.try_emplace(target.getResult());
        if (newT) {
          pk->second = {freePacketId(), -1};
          packetFlow(pk->second.first, ctile0, AIE::WireBundle::DMA, ic.mm2s,
                     target, AIE::WireBundle::TileControl, 0);
        }
        auto buf = cast<AIE::BufferOp>(mt->bd.buf.getDefiningOp());
        Type elem = cast<MemRefType>(buf.getType()).getElementType();
        int64_t bytes = elem.getIntOrFloatBitWidth() / 8;
        const AIE::DmaBdLayout *layout = tm.getDmaBdLayout(mt->col, memRow);
        // A memtile addresses its own memory in its middle window.
        int64_t addr =
            *buf.getAddress() + mt->bd.pat.offset * bytes + tm.getMemTileSize();
        uint32_t word = layout->bufferOffset.place(addr / 4);
        if (layout->bufferLength.word == layout->bufferOffset.word)
          word |= layout->bufferLength.place(mt->bd.pat.len * bytes / 4);
        templateReady.insert(ic.ready);
        air::lowerOnChipIssue(issue, ic, mt->col, memRow,
                              AIE::DMAChannelDir::MM2S, mt->ch, mt->bdId,
                              pk->second.first, word, elem);
        continue;
      }
      ShimTask *t = taskOf.lookup(id);
      auto [it, fresh] = issuer.try_emplace(id, core);
      if (!t || it->second != core) {
        emitFailure = std::string("a transfer several cores start");
        break;
      }
      if (!setUp(core, /*onChip=*/false))
        break;
      air::DeviceIssueCore &ic = ics[core];
      auto ctile = cast<AIE::TileOp>(core.getTile().getDefiningOp());
      Port p = m.src.lookup(t->sub);
      AIE::TileOp shim = tile(p.col, p.row);
      auto [pk, newShim] = ic.targetPackets.try_emplace(shim.getResult());
      if (newShim) {
        pk->second = {freePacketId(), freePacketId()};
        packetFlow(pk->second.first, ctile, AIE::WireBundle::DMA, ic.mm2s, shim,
                   AIE::WireBundle::TileControl, 0);
        packetFlow(pk->second.second, shim, AIE::WireBundle::TileControl, 0,
                   ctile, AIE::WireBundle::DMA, ic.s2mm);
        // The id aiecc would give the shim tile: the host programs it into
        // the channel for the core's tokens.
        if (!shim->hasAttr("controller_id"))
          shim->setAttr("controller_id",
                        AIE::PacketInfoAttr::get(
                            ctx, 0, controllerIds.lookup({p.col, p.row})));
      }
      if (t->bdId < 0) {
        auto [nb, _] = nextBd.try_emplace(
            shim.getOperation(), tm.getNumBDs(AIE::AIETileType::ShimNOCTile));
        t->bdId = --nb->second;
      }
      bool reused = t->op->hasAttr("air.device_issue_count");
      bool token = !t->starts || *t->starts != 0;
      Type elem = cast<BaseMemRefType>(
                      cast<air::ChannelInterface>(t->op).getMemref().getType())
                      .getElementType();
      air::lowerDeviceIssue(issue, ic, p.ch, t->bdId, pk->second.first,
                            pk->second.second, elem, reused, token);
      issueArm[id] = ic.armed;
      issueCtrlId[id] =
          cast<AIE::PacketInfoAttr>(shim->getAttr("controller_id"))
              .assignedId();
    }
  }

  // Host issues: the descriptors' BDs, below any pinned on the same shim;
  // the control packets, one entry of a table per length; their stream.
  llvm::DenseMap<int64_t, int64_t> ctrlBase; // issue id -> table entry 0
  if (!emitFailure && !m.hostIssues.empty()) {
    for (ShimTask &t : m.tasks) {
      if (!t.hostIssued || t.bdId >= 0)
        continue;
      int col = m.src.lookup(t.sub).col;
      int low = tm.getNumBDs(AIE::AIETileType::ShimNOCTile);
      for (ShimTask &u : m.tasks)
        if (u.isPut && u.bdId >= 0 && m.src.lookup(u.sub).col == col)
          low = std::min(low, u.bdId);
      t.bdId = low - 1;
    }
    llvm::DenseSet<int> usedPkt;
    dev.walk([&](AIE::PacketFlowOp f) { usedPkt.insert(f.IDInt()); });
    auto controllerIds = tm.getTileToControllerIdMap(true);
    for (auto &[_, id] : controllerIds)
      usedPkt.insert(id);
    SmallVector<int32_t> table;
    SmallVector<int64_t> bounds;
    uint32_t localMask = (1u << tm.getRowShift()) - 1;
    for (auto &[id0, hi] : m.hostIssues) {
      int64_t id = id0;
      int col, row, tchan, bdId = -1, pkt = -1;
      int64_t lenWords;
      if (auto mt = llvm::find_if(
              memTemplates,
              [&](MemTemplate &x) { return m.l2ends[x.end].issued == id; });
          mt != memTemplates.end()) {
        col = mt->col;
        row = memRow;
        tchan = mt->ch;
        bdId = mt->bdId;
        auto ty = cast<MemRefType>(mt->bd.buf.getType());
        lenWords = mt->bd.pat.len * ty.getElementTypeBitWidth() / 32;
        if (auto it = m.pktId.find(m.l2ends[mt->end].sub); it != m.pktId.end())
          pkt = it->second;
      } else {
        auto t = llvm::find_if(m.tasks, [&](ShimTask &x) {
          return x.hostIssued && x.issueId == id;
        });
        Port p = m.src.lookup(t->sub);
        col = p.col;
        row = p.row;
        tchan = p.ch;
        bdId = t->bdId;
        int64_t n = 1;
        for (Dim d : t->bdDims)
          n *= d.size;
        lenWords = n *
                   cast<BaseMemRefType>(
                       cast<air::ChannelInterface>(t->op).getMemref().getType())
                       .getElementTypeBitWidth() /
                   32;
        if (auto it = m.pktId.find(t->sub); it != m.pktId.end())
          pkt = it->second;
        AIE::TileOp shim = tile(col, row);
        if (!shim->hasAttr("controller_id"))
          shim->setAttr("controller_id",
                        AIE::PacketInfoAttr::get(
                            ctx, 0, controllerIds.lookup({col, row})));
      }
      if (lenWords % hi.bound) {
        emitFailure = std::string("host-issued length unit not whole words");
        break;
      }
      int64_t unitWords = lenWords / hi.bound;
      auto dir = AIE::DMAChannelDir::MM2S;
      int flowId = 1;
      while (usedPkt.count(flowId))
        ++flowId;
      usedPkt.insert(flowId);
      {
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToEnd(&dev.getRegion().front());
        AIE::TileOp shim = tile(hi.ctl.col, 0);
        auto f = AIE::PacketFlowOp::create(b, loc, flowId, nullptr, nullptr);
        b.setInsertionPointToStart(b.createBlock(&f.getPorts()));
        AIE::PacketSourceOp::create(b, loc, shim, AIE::WireBundle::DMA,
                                    hi.ctl.ch);
        AIE::PacketDestOp::create(b, loc, tile(col, row),
                                  AIE::WireBundle::TileControl, 0);
        AIE::EndOp::create(b, loc);
        b.setInsertionPointAfter(f);
        AIE::ShimDMAAllocationOp::create(
            b, loc, b.getStringAttr("__air_ctrltab_" + std::to_string(id)),
            shim, AIE::DMAChannelDirAttr::get(ctx, AIE::DMAChannelDir::MM2S),
            b.getI64IntegerAttr(hi.ctl.ch), b.getBoolAttr(false), nullptr,
            nullptr);
      }
      // One entry per length: write the BD's word 0, then queue it.
      const AIE::DmaBdLayout *layout = tm.getDmaBdLayout(col, row);
      uint32_t word0Addr =
          tm.getDmaBdAddress(col, row, bdId, tchan, dir) & localMask;
      uint32_t queueAddr =
          tm.getLocalDmaControlAddress(col, row, tchan, dir) + 4;
      uint32_t fields = 0;
      if (pkt >= 0)
        fields = layout->enablePacket.place(1) | layout->packetType.place(0) |
                 layout->packetId.place(pkt);
      // A shim task's completion token is what the host waits on.
      uint32_t queueWord =
          tm.isShimNOCTile(col, row) ? (1u << 31) | bdId : bdId;
      uint32_t hdr = air::ctrlPacketHeader(hi.ctl.col, 0, flowId);
      ctrlBase[id] = table.size();
      for (int64_t v = 1; v <= hi.bound; v++)
        for (uint32_t w :
             {hdr, air::ctrlPacketWord(flowId, false, 1, word0Addr),
              fields | layout->bufferLength.place(v * unitWords), hdr,
              air::ctrlPacketWord(flowId, false, 1, queueAddr), queueWord})
          table.push_back(static_cast<int32_t>(w));
      bounds.append({(int64_t)hi.arg, hi.scale, hi.addend, hi.bound});
    }
    if (!emitFailure) {
      if (module->hasAttr("air.ctrl_table")) {
        emitFailure = std::string("a second control-packet table");
      } else {
        module->setAttr("air.ctrl_table", DenseI32ArrayAttr::get(ctx, table));
        SmallVector<int64_t> all;
        if (auto prev =
                module->getAttrOfType<DenseI64ArrayAttr>("air.ctrl_bounds"))
          all.append(prev.asArrayRef().begin(), prev.asArrayRef().end());
        for (size_t i = 0; i + 3 < bounds.size(); i += 4) {
          bool seen = false;
          for (size_t j = 0; j + 3 < all.size() && !seen; j += 4)
            seen = ArrayRef(all).slice(j, 4) == ArrayRef(bounds).slice(i, 4);
          if (!seen)
            all.append(bounds.begin() + i, bounds.begin() + i + 4);
        }
        module->setAttr("air.ctrl_bounds", DenseI64ArrayAttr::get(ctx, all));
        m.func->setAttr("air.ctrl_table_words",
                        b.getI64IntegerAttr(table.size()));
      }
    }
  }

  // Run-time repeat counts: the host keeps each within its task's count.
  for (ShimTask &t : m.tasks) {
    if (!t.dynRep && t.lenBound.empty())
      continue;
    SmallVector<int64_t> all;
    if (auto prev = module->getAttrOfType<DenseI64ArrayAttr>("air.ctrl_bounds"))
      all.append(prev.asArrayRef().begin(), prev.asArrayRef().end());
    SmallVector<int64_t> e =
        t.dynRep ? SmallVector<int64_t>{t.repArg, t.repScale, t.repAddend,
                                        t.repeat + 1}
                 : t.lenBound;
    bool seen = false;
    for (size_t j = 0; j + 3 < all.size() && !seen; j += 4)
      seen = ArrayRef(all).slice(j, 4) == ArrayRef(e);
    if (!seen)
      all.append(e.begin(), e.end());
    module->setAttr("air.ctrl_bounds", DenseI64ArrayAttr::get(ctx, all));
  }

  if (emitFailure)
    return segName.str();

  // Runtime sequence.
  {
    // A full ELF runs the device's sequence from a device named main.
    std::string seqName = outputElf || ranByMain
                              ? (segName.getValue() + "_sequence").str()
                              : m.func.getSymName().str();
    auto seq = AIE::RuntimeSequenceOp::create(
        b, loc, b.getStringAttr(seqName), nullptr, nullptr, nullptr, nullptr);
    OpBuilder::InsertionGuard g(b);
    Block *sb = b.createBlock(&seq.getBody());
    for (Type t : hostArgTypes(m.func))
      sb->addArgument(t, loc);
    b.setInsertionPointToEnd(sb);
    // Values the sequence computes from the function's arguments.
    IRMapping smap;
    for (auto [fa, sa] : llvm::zip(m.func.getArguments(), sb->getArguments()))
      smap.map(fa, sa);
    // Host chains, written and started at the dispatch's start (the DDR
    // tasks feeding and draining their memtile channels wait on them), each
    // BD as long as its transfer's issue says, a run-time loop's unit
    // repeated as often as the loop runs; awaited at the end.
    SmallVector<AIEX::DMAConfigureTaskOp> chainTasks;
    for (HostChainTask &hc : hostChainTasks) {
      Value rep;
      if (!hc.loops.empty()) {
        auto ci = [&](int64_t v) {
          return arith::ConstantIndexOp::create(b, loc, v);
        };
        Value runs = ci(hc.fixed);
        for (auto [loop, per] : hc.loops) {
          auto f = cast<scf::ForOp>(loop);
          int64_t lb = *evalIndex(f.getLowerBound(), Env());
          int64_t st = *evalIndex(f.getStep(), Env());
          Value ub = *seqValue(f.getUpperBound(), Env(), &b, smap);
          if (!ub.getType().isIndex())
            ub = arith::IndexCastOp::create(b, loc, b.getIndexType(), ub);
          Value trips = arith::DivUIOp::create(
              b, loc,
              arith::AddIOp::create(b, loc,
                                    arith::SubIOp::create(b, loc, ub, ci(lb)),
                                    ci(st - 1)),
              ci(st));
          runs = arith::AddIOp::create(
              b, loc, runs, arith::MulIOp::create(b, loc, trips, ci(per)));
        }
        rep = arith::IndexCastOp::create(
            b, loc, b.getI32Type(), arith::SubIOp::create(b, loc, runs, ci(1)));
      }
      // The BDs' lengths: the issue's, in its transfer's outer units.
      SmallVector<Value> lens;
      for (auto [bd, id] : llvm::zip(hc.chain.bds, hc.issues)) {
        air::ChannelIssueOp issue = m.hostChainIssues.lookup(id);
        if (!issue) {
          lens.push_back(Value());
          continue;
        }
        int64_t bound =
            issue->getAttrOfType<IntegerAttr>("air.length_bound").getInt();
        if (!bd.pat.dims.empty() || bd.pat.len % bound) {
          emitFailure = "host chain BD not a whole number of its units";
          return segName.str();
        }
        Value n = *seqValue(issue.getLength(), Env(), &b, smap);
        if (n.getType().isIndex())
          n = arith::IndexCastOp::create(b, loc, b.getI32Type(), n);
        else if (n.getType() != b.getI32Type())
          n = arith::TruncIOp::create(b, loc, b.getI32Type(), n);
        lens.push_back(arith::MulIOp::create(
            b, loc, n,
            arith::ConstantIntOp::create(b, loc, b.getI32Type(),
                                         bd.pat.len / bound)));
      }
      auto task = AIEX::DMAConfigureTaskOp::create(
          b, loc, b.getIndexType(), tile(hc.mem, memRow).getResult(),
          hc.chain.dir, hc.chain.channel, /*issue_token=*/true,
          /*repeat_count=*/rep ? 0 : (uint32_t)(hc.fixed - 1),
          /*repeat_count_val=*/rep, /*packet=*/nullptr,
          /*out_of_order=*/false, /*alloc=*/nullptr);
      {
        OpBuilder::InsertionGuard g2(b);
        SmallVector<Block *> blks;
        for (size_t i = 0; i < hc.chain.bds.size(); ++i)
          blks.push_back(b.createBlock(&task.getBody(), task.getBody().end()));
        for (auto [i, bd] : llvm::enumerate(hc.chain.bds)) {
          b.setInsertionPointToEnd(blks[i]);
          emitBd(b, loc, bd, hc.chain.pktId);
          if (lens[i]) {
            AIE::DMABDOp bdOp;
            for (auto x : blks[i]->getOps<AIE::DMABDOp>())
              bdOp = x;
            bdOp.getLenMutable().assign(lens[i]);
            bdOp.removeStaticLenAttr();
          }
          if (i + 1 < blks.size())
            AIE::NextBDOp::create(b, loc, blks[i + 1]);
          else
            AIE::EndOp::create(b, loc);
        }
      }
      AIEX::DMAStartTaskOp::create(b, loc, task.getResult());
      chainTasks.push_back(task);
    }
    // The descriptors of core-started receives, written once; then their
    // cores may start them.
    {
      for (auto [ii, li] : llvm::enumerate(m.l1Issues)) {
        Core &c = m.cores[li.core];
        auto task = AIEX::DMAConfigureTaskOp::create(
            b, loc, b.getIndexType(), tile(c.col, c.row).getResult(),
            AIE::DMAChannelDir::S2MM, li.ch, /*issue_token=*/false,
            /*repeat_count=*/0, /*repeat_count_val=*/Value(),
            /*packet=*/nullptr, /*out_of_order=*/false, /*alloc=*/nullptr);
        OpBuilder::InsertionGuard g2(b);
        b.setInsertionPointToStart(b.createBlock(&task.getBody()));
        AIE::UseLockOp::create(b, loc, issuedLocks[ii].prod,
                               AIE::LockAction::AcquireGreaterEqual, 1);
        Value buf = l1Buf[li.core][li.buf];
        AIE::DMABDOp bd;
        if (li.pat.dims.empty()) {
          bd = AIE::DMABDOp::create(b, loc, buf, li.pat.offset, li.pat.len);
        } else {
          SmallVector<AIE::BDDimLayoutAttr> dl;
          for (Dim d : li.pat.dims)
            dl.push_back(AIE::BDDimLayoutAttr::get(ctx, d.size, d.stride));
          bd = AIE::DMABDOp::create(b, loc, buf, li.pat.offset, li.pat.len,
                                    AIE::BDDimLayoutArrayAttr::get(ctx, dl));
        }
        bd.setBdIdAttr(b.getI32IntegerAttr(issuedBd(ii)));
        AIE::UseLockOp::create(b, loc, issuedLocks[ii].cons,
                               AIE::LockAction::Release, 1);
        AIE::EndOp::create(b, loc);
      }
      for (MemTemplate &mt : memTemplates) {
        auto task = AIEX::DMAConfigureTaskOp::create(
            b, loc, b.getIndexType(), tile(mt.col, memRow).getResult(),
            AIE::DMAChannelDir::MM2S, mt.ch, /*issue_token=*/false,
            /*repeat_count=*/0, /*repeat_count_val=*/Value(),
            /*packet=*/nullptr, /*out_of_order=*/false, /*alloc=*/nullptr);
        OpBuilder::InsertionGuard g2(b);
        b.setInsertionPointToStart(b.createBlock(&task.getBody()));
        AIE::UseLockOp::create(b, loc, mt.bd.acq,
                               AIE::LockAction::AcquireGreaterEqual,
                               mt.bd.acqVal);
        AIE::DMABDOp bd;
        if (mt.bd.pat.dims.empty()) {
          bd = AIE::DMABDOp::create(b, loc, mt.bd.buf, mt.bd.pat.offset,
                                    mt.bd.pat.len);
        } else {
          SmallVector<AIE::BDDimLayoutAttr> dl;
          for (Dim d : mt.bd.pat.dims)
            dl.push_back(AIE::BDDimLayoutAttr::get(ctx, d.size, d.stride));
          bd = AIE::DMABDOp::create(b, loc, mt.bd.buf, mt.bd.pat.offset,
                                    mt.bd.pat.len,
                                    AIE::BDDimLayoutArrayAttr::get(ctx, dl));
        }
        bd.setBdIdAttr(b.getI32IntegerAttr(mt.bdId));
        AIE::UseLockOp::create(b, loc, mt.bd.rel, AIE::LockAction::Release,
                               mt.bd.relVal);
        AIE::EndOp::create(b, loc);
      }
      for (Value r : templateReady)
        AIEX::SetLockOp::create(
            b, loc, r,
            arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(1)));
    }
    // Cores whose herd lock waits for their batch's arm; released by it.
    SmallVector<unsigned> heldCores;
    auto releaseHeld = [&](Value tileOfArm) {
      for (auto it = heldCores.begin(); it != heldCores.end();) {
        auto l = cast<AIE::LockOp>(rtpLock[*it].getDefiningOp());
        if (tileOfArm && l.getTile() != tileOfArm) {
          ++it;
          continue;
        }
        AIEX::SetLockOp::create(
            b, loc, rtpLock[*it],
            arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(1)));
        it = heldCores.erase(it);
      }
    };
    // Run-time herd arguments first, then the locks that release the cores.
    {
      // A core that reruns: wait until it has read its previous arguments.
      for (unsigned ci = 0; ci < m.cores.size(); ++ci) {
        if (!rtpFree[ci])
          continue;
        auto lock = cast<AIE::LockOp>(rtpFree[ci].getDefiningOp());
        auto i32 = [&](int64_t v) {
          return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(v));
        };
        std::optional<uint32_t> addr =
            tm.getLocalLockAddress(lock.getLockIDValue(), lock.getTileID());
        assert(addr && "a core lock has an address");
        uint32_t mask = llvm::NextPowerOf2(tm.getMaxLockValue()) - 1;
        AIEX::NpuMaskPollOp::create(b, loc, i32(*addr), i32(1), i32(mask),
                                    nullptr,
                                    b.getI32IntegerAttr(lock.colIndex()),
                                    b.getI32IntegerAttr(lock.rowIndex()));
        AIEX::SetLockOp::create(b, loc, rtpFree[ci], i32(0));
      }
      for (unsigned ci = 0; ci < m.cores.size(); ++ci) {
        if (!rtpBuf[ci])
          continue;
        Model::Herd &H = m.herds[m.cores[ci].herd];
        // Values depend on the segment instance: computed per core.
        IRMapping cmap = smap;
        for (auto [i, arg] : llvm::enumerate(H.rtp)) {
          if (!H.param[i].first.empty())
            continue;
          Value opnd;
          for (auto [ka, ko] :
               llvm::zip(H.op.getKernelArguments(), H.op.getKernelOperands()))
            if (ka == arg)
              opnd = ko;
          Value v = *seqValue(opnd, m.segEnvs[H.inst], &b, cmap);
          Type i32 = b.getI32Type();
          if (v.getType().isIndex())
            v = arith::IndexCastOp::create(b, loc, i32, v);
          else if (v.getType().getIntOrFloatBitWidth() > 32)
            v = arith::TruncIOp::create(b, loc, i32, v);
          else if (v.getType().getIntOrFloatBitWidth() < 32)
            v = arith::ExtSIOp::create(b, loc, i32, v);
          AIEX::NpuWriteRTPOp::create(b, loc, rtpName[ci], i, v);
        }
      }
      // A core that starts transfers waits until its batch is armed: the
      // arm lock may hold what the core did not use of the last batch, and
      // the core would start those on descriptors the host has not yet
      // rewritten (as air-to-aie's, its herd lock follows the arm).
      llvm::DenseSet<Value> issuing;
      for (ShimTask &t : m.tasks)
        if (t.issueId >= 0 && !t.hostIssued && issueArm.count(t.issueId))
          issuing.insert(issueArm[t.issueId].getTile());
      for (unsigned ci = 0; ci < m.cores.size(); ++ci) {
        if (!rtpBuf[ci])
          continue;
        if (issuing.contains(
                cast<AIE::LockOp>(rtpLock[ci].getDefiningOp()).getTile())) {
          heldCores.push_back(ci);
          continue;
        }
        AIEX::SetLockOp::create(
            b, loc, rtpLock[ci],
            arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(1)));
      }
    }
    // The shim task queue depth: tasks in flight per channel.
    constexpr unsigned queueDepth = 4;
    // Tasks in flight, per shim DMA channel (packet streams may share one).
    llvm::StringMap<std::deque<AIEX::DMAConfigureTaskForOp>> inFlight;
    auto channelOf = [&](const ShimTask &t) {
      Port p = t.isPut ? m.src.lookup(t.sub) : m.dst.lookup(t.sub);
      return (std::to_string(p.col) + (t.isPut ? "m" : "s") +
              std::to_string(p.ch));
    };
    // Each task's channel, numbered.
    SmallVector<std::string> chName;
    SmallVector<unsigned> chOf;
    {
      llvm::StringMap<unsigned> num;
      for (const ShimTask &t : m.tasks) {
        auto [it, fresh] = num.try_emplace(channelOf(t), chName.size());
        if (fresh)
          chName.push_back(it->first().str());
        chOf.push_back(it->second);
      }
    }
    SmallVector<AIEX::DMAConfigureTaskForOp> taskOps(m.tasks.size());
    llvm::BitVector issued(m.tasks.size());
    // Tasks cores start, per arm lock: written and not yet armed (pending),
    // and armed and not yet retired (outstanding). A batch is armed before
    // anything waits or another task takes one of its channels.
    using Issued =
        SmallVector<std::pair<AIEX::DMAConfigureTaskForOp, ShimTask *>>;
    llvm::MapVector<Operation *, Issued> pending, outstanding;
    Issued hostTasks; // host-issued tasks, written and not yet started
    std::set<std::pair<int, int>> tokenChannels;
    auto retire = [&](Issued &ts) {
      for (auto [task, t] : ts) {
        Port p = m.src.lookup(t->sub);
        auto c = [&](int64_t v) -> Value {
          return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(v));
        };
        // The core asked for a token per start.
        for (int64_t i = 0, n = t->starts.value_or(1); i < n; ++i)
          AIEX::NpuSyncOp::create(
              b, loc, c(p.col), c(p.row),
              c(static_cast<int64_t>(AIE::DMAChannelDir::MM2S)), c(p.ch), c(1),
              c(1));
        AIEX::DMAFreeTaskOp::create(b, loc, task.getResult());
      }
      ts.clear();
    };
    auto flush = [&]() {
      for (auto &[lock, ts] : pending) {
        if (ts.empty())
          continue;
        retire(outstanding[lock]);
        auto c = [&](int64_t v) -> Value {
          return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(v));
        };
        // The core's tokens go out under the controller id in the channel's
        // control register, which only a host start would set.
        for (auto [task, t] : ts) {
          Port p = m.src.lookup(t->sub);
          if (!tokenChannels.insert({p.col, p.ch}).second)
            continue;
          uint32_t ctrl = tm.getDmaControlAddress(p.col, p.row, p.ch,
                                                  AIE::DMAChannelDir::MM2S);
          AIEX::NpuMaskWrite32Op::create(b, loc, c(ctrl),
                                         c(issueCtrlId.lookup(t->issueId) << 8),
                                         c(0x1F00), nullptr, nullptr, nullptr);
        }
        AIEX::SetLockOp::create(b, loc, lock->getResult(0), c(ts.size()));
        releaseHeld(cast<AIE::LockOp>(lock).getTile());
        outstanding[lock] = std::move(ts);
        ts.clear();
      }
    };
    auto onChannel = [&](const Issued &ts, StringRef ch) {
      return llvm::any_of(ts,
                          [&](auto &x) { return channelOf(*x.second) == ch; });
    };
    // Whether a task on `ch` waits for the cores' tasks on it first.
    auto busy = [&](StringRef ch) {
      return llvm::any_of(pending,
                          [&](auto &kv) { return onChannel(kv.second, ch); }) ||
             llvm::any_of(outstanding,
                          [&](auto &kv) { return onChannel(kv.second, ch); });
    };
    std::function<void(unsigned)> startAhead;
    auto emitHost = [&](unsigned ti) {
      ShimTask &t = m.tasks[ti];
      issued.set(ti);
      StringRef ch = chName[chOf[ti]];
      // Before the sequence waits on anything, it starts the tasks after
      // this one that can go now: the wait may need their transfers.
      if (!t.after.empty() || inFlight[ch].size() == queueDepth || busy(ch))
        startAhead(ti);
      // Another task on a channel of the cores' tasks queues behind them.
      if (llvm::any_of(pending,
                       [&](auto &kv) { return onChannel(kv.second, ch); }))
        flush();
      for (auto &[lock, ts] : outstanding)
        if (onChannel(ts, ch))
          retire(ts);
      // Transfers this task must follow: each, and the tasks before it on
      // its channel, in order, so that each await takes its own task's
      // completion.
      if (!t.after.empty() || inFlight[ch].size() == queueDepth)
        flush();
      for (unsigned gi : t.after) {
        auto &gq = inFlight[chName[chOf[gi]]];
        auto it = llvm::find(gq, taskOps[gi]);
        if (it == gq.end())
          continue; // already awaited
        while (true) {
          auto done = gq.front();
          gq.pop_front();
          done.setIssueToken(true);
          AIEX::DMAAwaitTaskOp::create(b, loc, done.getResult());
          AIEX::DMAFreeTaskOp::create(b, loc, done.getResult());
          if (done == taskOps[gi])
            break;
        }
      }
      auto &q = inFlight[ch];
      if (q.size() == queueDepth) {
        auto oldest = q.front();
        q.pop_front();
        oldest.setIssueToken(true);
        AIEX::DMAAwaitTaskOp::create(b, loc, oldest.getResult());
        AIEX::DMAFreeTaskOp::create(b, loc, oldest.getResult());
      }
      // A run-time repeat count: computed here, or in ELF output a parameter
      // the host writes, at most the task's own count.
      Value repVal;
      if (t.dynRep && !outputElf) {
        IRMapping tmap = smap;
        Value n = *seqValue(t.dynRep, t.dynEnv, &b, tmap);
        if (n.getType().isIndex())
          n = arith::IndexCastOp::create(b, loc, b.getI32Type(), n);
        else if (n.getType() != b.getI32Type())
          n = arith::TruncIOp::create(b, loc, b.getI32Type(), n);
        repVal = arith::SubIOp::create(
            b, loc, n,
            arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(1)));
      }
      auto task = AIEX::DMAConfigureTaskForOp::create(
          b, loc, idx, FlatSymbolRefAttr::get(ctx, m.shimAlloc[t.sub]), false,
          repVal ? 0 : static_cast<uint32_t>(t.repeat), repVal);
      {
        OpBuilder::InsertionGuard g3(b);
        Block *tb = b.createBlock(&task.getBody());
        b.setInsertionPointToEnd(tb);
        SmallVector<AIE::BDDimLayoutAttr> dl;
        int64_t len = 1;
        // The iteration is the fourth dim: fewer BD dims are padded with
        // ones.
        if (t.iteration && !t.dynLen) {
          dl.push_back(AIE::BDDimLayoutAttr::get(ctx, t.iteration->size,
                                                 t.iteration->stride));
          for (size_t i = t.bdDims.size(); i < 3; ++i)
            dl.push_back(AIE::BDDimLayoutAttr::get(ctx, 1, 0));
        }
        for (Dim d : t.bdDims) {
          dl.push_back(AIE::BDDimLayoutAttr::get(ctx, d.size, d.stride));
          len *= d.size;
        }
        auto bd =
            AIE::DMABDOp::create(b, loc, sb->getArgument(t.argIndex), t.offset,
                                 len, AIE::BDDimLayoutArrayAttr::get(ctx, dl));
        if (t.isPut)
          if (auto id = m.pktId.find(t.sub); id != m.pktId.end())
            bd.setPacketAttr(AIE::PacketInfoAttr::get(ctx, 0, id->second));
        // A run of run-time length: its outer dim is an iteration of the
        // BD, not one of its dims.
        if (t.iteration && t.dynLen)
          bd.setIterationAttr(AIE::BDIterationAttr::get(
              ctx, t.iteration->size, t.iteration->stride, 0));
        if (t.lenArg >= 0) {
          // The host writes the argument per run; firmware adds that many
          // units to the BD's length.
          std::string name = "__air_param_arglen_" + std::to_string(t.lenArg);
          // An iterated BD keeps a length of at least one unit: the
          // parameter adds one less.
          int64_t base = t.lenBase;
          if (t.iteration && base == 0) {
            name += "_x1_m1";
            base = t.lenUnit;
          }
          if (!module.lookupSymbol(name)) {
            OpBuilder mb = OpBuilder::atBlockBegin(module.getBody());
            AIEX::ScratchpadParameterOp::create(
                mb, loc, mb.getStringAttr(name), TypeAttr::get(mb.getI32Type()),
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
          }
          bd.setStaticLenAttr(b.getI32IntegerAttr(base));
          bd.setLengthParameterAttr(FlatSymbolRefAttr::get(ctx, name));
          bd.setLengthUnitAttr(b.getI32IntegerAttr(t.lenUnit));
        } else if (t.dynLen) {
          // The run's length as the sequence computes it, in elements.
          OpBuilder::InsertionGuard g4(b);
          b.setInsertionPoint(task);
          IRMapping tmap = smap;
          Value n = *seqValue(t.dynLen, t.dynEnv, &b, tmap);
          if (!n.getType().isIndex())
            n = arith::IndexCastOp::create(b, loc, b.getIndexType(), n);
          if (t.dynUnit != 1)
            n = arith::MulIOp::create(
                b, loc, n, arith::ConstantIndexOp::create(b, loc, t.dynUnit));
          n = arith::IndexCastOp::create(b, loc, b.getI32Type(), n);
          bd.getLenMutable().assign(n);
          bd.removeStaticLenAttr();
        }
        if (!t.dynOff.empty()) {
          // The run's offset as the sequence computes it, in elements.
          OpBuilder::InsertionGuard g4(b);
          b.setInsertionPoint(task);
          IRMapping tmap = smap;
          Value off = arith::ConstantIndexOp::create(b, loc, t.offset);
          for (auto [v, stride] : t.dynOff) {
            Value x = *seqValue(v, t.dynEnv, &b, tmap);
            if (!x.getType().isIndex())
              x = arith::IndexCastOp::create(b, loc, b.getIndexType(), x);
            off = arith::AddIOp::create(
                b, loc, off,
                arith::MulIOp::create(
                    b, loc, x, arith::ConstantIndexOp::create(b, loc, stride)));
          }
          off = arith::IndexCastOp::create(b, loc, b.getI32Type(), off);
          bd.getOffsetMutable().assign(off);
          bd.removeStaticOffsetAttr();
        }
        if (t.offArg >= 0) {
          // The host writes the parameter per run; firmware adds it to the
          // BD's offset. A negative constant part (the row before a
          // position) goes into the parameter: the BD's offset is an address
          // the ELF assembler takes unsigned.
          int64_t addend = std::min<int64_t>(t.offset, 0);
          if (addend)
            bd.setStaticOffsetAttr(b.getI32IntegerAttr(t.offset - addend));
          std::string name = "__air_param_argoff_" + std::to_string(t.offArg);
          if (t.offScale != 1 || addend)
            name += "_x" + std::to_string(t.offScale) +
                    (addend ? "_m" + std::to_string(-addend) : "_p0");
          if (!module.lookupSymbol(name)) {
            OpBuilder mb = OpBuilder::atBlockBegin(module.getBody());
            AIEX::ScratchpadParameterOp::create(
                mb, loc, mb.getStringAttr(name), TypeAttr::get(mb.getI32Type()),
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
          }
          bd.setOffsetParameterAttr(FlatSymbolRefAttr::get(ctx, name));
        }
        AIE::EndOp::create(b, loc);
      }
      auto start = AIEX::DMAStartTaskOp::create(b, loc, task.getResult());
      if (t.dynRep && outputElf) {
        int64_t c0 = t.repAddend - 1;
        std::string name = "__air_param_argrep_" + std::to_string(t.repArg) +
                           "_x" + std::to_string(t.repScale) + "_" +
                           (c0 < 0 ? "m" : "p") +
                           std::to_string(c0 < 0 ? -c0 : c0);
        if (!module.lookupSymbol(name)) {
          OpBuilder mb = OpBuilder::atBlockBegin(module.getBody());
          AIEX::ScratchpadParameterOp::create(
              mb, loc, mb.getStringAttr(name), TypeAttr::get(mb.getI32Type()),
              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        }
        start->setAttr("repeat_parameter", FlatSymbolRefAttr::get(ctx, name));
      }
      q.push_back(task);
      taskOps[ti] = task;
    };
    // Start the host tasks after task `ti` that wait for nothing: no
    // transfer to follow, room in their channel's queue, and no earlier task
    // on their channel still to start. Starting them cannot block, and a
    // sequence that waits first can deadlock: e.g. on its input queue while
    // the cores wait on an output the host has not yet asked for.
    // Each channel's tasks, in order: a task starts after those before it on
    // its channel.
    SmallVector<SmallVector<unsigned>> chTasks(chName.size());
    for (unsigned ti = 0, e = m.tasks.size(); ti < e; ++ti)
      chTasks[chOf[ti]].push_back(ti);
    // The tasks before the host loop (0), a trip's (1) and those after (2):
    // each group goes in before the next.
    SmallVector<int> grp(m.tasks.size(), 0);
    {
      bool seen = false, after = false;
      for (unsigned ti = 0, e = m.tasks.size(); ti < e; ++ti) {
        if (m.tasks[ti].inHostLoop) {
          if (after) {
            emitFailure = "host loop transfers apart";
            return segName.str();
          }
          grp[ti] = 1;
          seen = true;
        } else if (seen) {
          grp[ti] = 2;
          after = true;
        }
      }
    }
    auto nextOn = [&](unsigned c) -> int {
      for (unsigned j : chTasks[c])
        if (!issued[j])
          return j;
      return -1;
    };
    startAhead = [&](unsigned ti) {
      // (once every channel is held, no later task can go)
      llvm::BitVector held(chName.size());
      held.set(chOf[ti]);
      for (unsigned j = ti + 1, e = m.tasks.size();
           j < e && !held.all() && grp[j] == grp[ti]; ++j) {
        ShimTask &u = m.tasks[j];
        if (issued[j] || u.phantom)
          continue;
        StringRef uc = chName[chOf[j]];
        if (u.issueId >= 0 || !u.after.empty() || held.test(chOf[j]) ||
            nextOn(chOf[j]) != (int)j || inFlight[uc].size() == queueDepth ||
            busy(uc)) {
          held.set(chOf[j]);
          continue;
        }
        emitHost(j);
      }
    };
    // The order the tasks go in: the channels in turn, a task each, as
    // air-to-aie weaves them. In program order, a channel of more tasks than
    // it queues would have the sequence wait on each of its tasks in turn
    // while the other channels' queues ran dry: e.g. a GEMM's output
    // columns, each column's cores held up by the next column's, through
    // the inputs they share. A task that follows drains goes after all the
    // tasks before it, and a drain after the earlier sends of host memory it
    // writes.
    SmallVector<unsigned> order;
    {
      unsigned n = m.tasks.size();
      llvm::BitVector placed(n);
      SmallVector<unsigned> at(chName.size(), 0);
      // The earliest launch iteration with a task still to place: the
      // channels take turns within it and go on to the next together, as
      // air-to-aie's sequence loop issues them. Turns across iterations would
      // run a channel of fewer tasks an iteration ahead of one of more (one
      // flash-attention head's values ahead of its keys), the cores waiting
      // on transfers queued behind the one the sequence waits on.
      int64_t iter = 0;
      int group = 0;
      auto ready = [&](unsigned t) {
        if (grp[t] > group || m.tasks[t].firstIteration > iter)
          return false;
        // (a task that follows drains waits on them where it goes: after
        // every task before it, as in program order, those drains' inputs
        // among them)
        if (!m.tasks[t].after.empty())
          for (unsigned j = 0; j < t; ++j)
            if (!placed[j])
              return false;
        if (!m.tasks[t].isPut)
          for (unsigned j = 0; j < t; ++j)
            if (!placed[j] && m.tasks[j].isPut &&
                m.tasks[j].argIndex == m.tasks[t].argIndex)
              return false;
        return true;
      };
      auto place = [&](unsigned t) {
        placed.set(t);
        order.push_back(t);
        ++at[chOf[t]];
      };
      unsigned lowest = 0;
      while (order.size() < n) {
        iter = std::numeric_limits<int64_t>::max();
        group = 2;
        for (unsigned t = 0; t < n; ++t)
          if (!placed[t])
            group = std::min(group, grp[t]);
        for (unsigned t = 0; t < n; ++t)
          if (!placed[t] && grp[t] == group)
            iter = std::min(iter, m.tasks[t].firstIteration);
        bool any = false;
        for (unsigned c = 0; c < chName.size(); ++c) {
          if (at[c] == chTasks[c].size())
            continue;
          unsigned t = chTasks[c][at[c]];
          if (ready(t)) {
            place(t);
            any = true;
          }
        }
        if (!any) {
          while (placed[lowest])
            ++lowest;
          place(lowest);
        }
      }
    }
    // The host loop: the sequence's own scf.for around a trip's tasks. Room
    // in each queue for a trip's tasks (up to a full queue) is made before
    // it, a trip's tasks are
    // all awaited at its end, and nothing in it waits on a task from outside
    // it (which every trip would wait on again).
    scf::ForOp seqLoop;
    IRMapping outerMap;
    auto enterLoop = [&]() -> bool {
      llvm::StringMap<unsigned> perCh;
      for (unsigned ti = 0, e = m.tasks.size(); ti < e; ++ti) {
        if (grp[ti] != 1)
          continue;
        ShimTask &u = m.tasks[ti];
        if (u.issueId >= 0 || u.hostIssued) {
          emitFailure = "core- or host-issued transfer in the host loop";
          return false;
        }
        for (unsigned g : u.after)
          if (grp[g] != 1) {
            emitFailure = "host loop transfer ordered with one outside it";
            return false;
          }
        ++perCh[chName[chOf[ti]]];
      }
      // (a trip of more tasks on a channel than its queue holds awaits its
      // own oldest ones as it goes, as outside the loop)
      for (auto &[ch, n] : perCh) {
        auto &q = inFlight[ch];
        while (!q.empty() && q.size() + std::min(n, queueDepth) > queueDepth) {
          auto oldest = q.front();
          q.pop_front();
          oldest.setIssueToken(true);
          AIEX::DMAAwaitTaskOp::create(b, loc, oldest.getResult());
          AIEX::DMAFreeTaskOp::create(b, loc, oldest.getResult());
        }
      }
      auto bound = [&](Value v) -> Value {
        if (auto c = constIndex(v))
          return arith::ConstantIndexOp::create(b, loc, *c);
        Value r = *seqValue(v, Env(), &b, smap);
        if (!r.getType().isIndex())
          r = arith::IndexCastOp::create(b, loc, b.getIndexType(), r);
        return r;
      };
      Value lb = bound(m.hostLoop.getLowerBound());
      Value ub = bound(m.hostLoop.getUpperBound());
      Value st = bound(m.hostLoop.getStep());
      seqLoop = scf::ForOp::create(b, loc, lb, ub, st);
      outerMap = smap;
      smap.map(m.hostLoop.getInductionVar(), seqLoop.getInductionVar());
      b.setInsertionPoint(seqLoop.getBody()->getTerminator());
      return true;
    };
    auto leaveLoop = [&]() {
      // (every task of the trip, those started ahead among them)
      for (unsigned ti = 0, e = m.tasks.size(); ti < e; ++ti) {
        if (grp[ti] != 1 || !taskOps[ti])
          continue;
        auto &q = inFlight[chName[chOf[ti]]];
        auto it = llvm::find(q, taskOps[ti]);
        if (it == q.end())
          continue;
        q.erase(it);
        taskOps[ti].setIssueToken(true);
        AIEX::DMAAwaitTaskOp::create(b, loc, taskOps[ti].getResult());
        AIEX::DMAFreeTaskOp::create(b, loc, taskOps[ti].getResult());
      }
      b.setInsertionPointAfter(seqLoop);
      smap = outerMap;
      seqLoop = scf::ForOp();
    };
    bool loopDone = false;
    for (unsigned ti : order) {
      if (issued[ti])
        continue;
      if (grp[ti] == 1 && !seqLoop && !loopDone) {
        if (!enterLoop())
          return segName.str();
        loopDone = true;
      }
      if (grp[ti] != 1 && seqLoop)
        leaveLoop();
      ShimTask &t = m.tasks[ti];
      issued.set(ti);
      if (t.phantom)
        continue;
      if (t.issueId >= 0) {
        auto task = AIEX::DMAConfigureTaskForOp::create(
            b, loc, idx, FlatSymbolRefAttr::get(ctx, m.shimAlloc[t.sub]), true,
            0, Value());
        OpBuilder::InsertionGuard g3(b);
        b.setInsertionPointToEnd(b.createBlock(&task.getBody()));
        SmallVector<AIE::BDDimLayoutAttr> dl;
        int64_t len = 1;
        // (its iteration the fourth dim, a step per start)
        if (t.iteration) {
          dl.push_back(AIE::BDDimLayoutAttr::get(ctx, t.iteration->size,
                                                 t.iteration->stride));
          for (size_t i = t.bdDims.size(); i < 3; ++i)
            dl.push_back(AIE::BDDimLayoutAttr::get(ctx, 1, 0));
        }
        for (Dim d : t.bdDims) {
          dl.push_back(AIE::BDDimLayoutAttr::get(ctx, d.size, d.stride));
          len *= d.size;
        }
        auto bd =
            AIE::DMABDOp::create(b, loc, sb->getArgument(t.argIndex), t.offset,
                                 len, AIE::BDDimLayoutArrayAttr::get(ctx, dl));
        if (auto id = m.pktId.find(t.sub); id != m.pktId.end())
          bd.setPacketAttr(AIE::PacketInfoAttr::get(ctx, 0, id->second));
        bd.setBdIdAttr(b.getI32IntegerAttr(t.bdId));
        AIE::EndOp::create(b, loc);
        if (t.hostIssued)
          hostTasks.push_back({task, &t});
        else
          pending[issueArm[t.issueId].getOperation()].push_back({task, &t});
        taskOps[ti] = task;
        continue;
      }
      emitHost(ti);
    }
    if (seqLoop)
      leaveLoop();
    // Host issues: each shim task's channel sends its token under the
    // shim's controller id; a table entry per issue sets the length and
    // queues the descriptor.
    for (auto [task, t] : hostTasks) {
      Port p = m.src.lookup(t->sub);
      if (!tokenChannels.insert({p.col, p.ch}).second)
        continue;
      auto c = [&](int64_t v) -> Value {
        return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(v));
      };
      auto shim = tile(p.col, p.row);
      int ctrlId = cast<AIE::PacketInfoAttr>(shim->getAttr("controller_id"))
                       .assignedId();
      uint32_t ctrl =
          tm.getDmaControlAddress(p.col, p.row, p.ch, AIE::DMAChannelDir::MM2S);
      AIEX::NpuMaskWrite32Op::create(b, loc, c(ctrl), c(ctrlId << 8), c(0x1F00),
                                     nullptr, nullptr, nullptr);
    }
    for (auto &[id, hi] : m.hostIssues) {
      constexpr int64_t entryWords = 6;
      Value tbl = sb->getArgument(sb->getNumArguments() - 1);
      auto task = AIEX::DMAConfigureTaskForOp::create(
          b, loc, idx,
          FlatSymbolRefAttr::get(ctx, "__air_ctrltab_" + std::to_string(id)),
          false, 0, Value());
      {
        OpBuilder::InsertionGuard g3(b);
        b.setInsertionPointToEnd(b.createBlock(&task.getBody()));
        auto bd = AIE::DMABDOp::create(
            b, loc, tbl, 0, entryWords,
            AIE::BDDimLayoutArrayAttr::get(
                ctx, {AIE::BDDimLayoutAttr::get(ctx, entryWords, 1)}));
        // Entry (length - 1) of the issue's part of the table.
        int64_t k = entryWords * hi.scale;
        int64_t c0 = entryWords * (hi.addend - 1) + ctrlBase.lookup(id);
        if (outputElf) {
          std::string name = "__air_param_argoff_" + std::to_string(hi.arg) +
                             "_x" + std::to_string(k) + "_" +
                             (c0 < 0 ? "m" : "p") +
                             std::to_string(c0 < 0 ? -c0 : c0);
          if (!module.lookupSymbol(name)) {
            OpBuilder mb = OpBuilder::atBlockBegin(module.getBody());
            AIEX::ScratchpadParameterOp::create(
                mb, loc, mb.getStringAttr(name), TypeAttr::get(mb.getI32Type()),
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
          }
          bd.setOffsetParameterAttr(FlatSymbolRefAttr::get(ctx, name));
        } else {
          OpBuilder::InsertionGuard g4(b);
          b.setInsertionPoint(task);
          auto i64 = [&](int64_t v) -> Value {
            return arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(v));
          };
          Value x = sb->getArgument(hi.arg);
          if (x.getType().isIndex())
            x = arith::IndexCastOp::create(b, loc, b.getI64Type(), x);
          else if (x.getType() != b.getI64Type())
            x = arith::ExtSIOp::create(b, loc, b.getI64Type(), x);
          Value off = arith::AddIOp::create(
              b, loc, arith::MulIOp::create(b, loc, x, i64(k)), i64(c0));
          off = arith::TruncIOp::create(b, loc, b.getI32Type(), off);
          bd.getOffsetMutable().assign(off);
          bd.removeStaticOffsetAttr();
        }
        AIE::EndOp::create(b, loc);
      }
      AIEX::DMAStartTaskOp::create(b, loc, task.getResult());
      AIEX::DMAFreeTaskOp::create(b, loc, task.getResult());
    }
    // Drains finish before the sequence ends; every task is freed.
    flush();
    releaseHeld(Value());
    for (ShimTask &t : m.tasks) {
      auto &q = inFlight[channelOf(t)];
      while (!q.empty()) {
        auto task = q.front();
        q.pop_front();
        if (!t.isPut) {
          task.setIssueToken(true);
          AIEX::DMAAwaitTaskOp::create(b, loc, task.getResult());
        }
        AIEX::DMAFreeTaskOp::create(b, loc, task.getResult());
      }
    }
    for (auto &[lock, ts] : outstanding)
      retire(ts);
    for (AIEX::DMAConfigureTaskOp task : chainTasks)
      AIEX::DMAAwaitTaskOp::create(b, loc, task.getResult());
    retire(hostTasks);
    // Finite memtile tasks: the device reloaded for the next run.
    if (reset)
      AIEX::NpuLoadPdiOp::create(
          b, loc, FlatSymbolRefAttr::get(ctx, segName.str() + "_reset"),
          IntegerAttr(), IntegerAttr(), IntegerAttr(), AIEX::ExpandModeAttr());
  }
  b.setInsertionPointToEnd(&dev.getRegion().front());
  AIE::EndOp::create(b, loc);

  // A constant global a core reads: the device's copy, in the core's memory
  // space, as air-to-aie's.
  if (!emitFailure) {
    std::string err;
    ScopedDiagnosticHandler h(ctx, [&](Diagnostic &d) {
      if (d.getSeverity() != DiagnosticSeverity::Error)
        return failure();
      if (err.empty())
        err = d.str();
      return success();
    });
    SmallVector<memref::GetGlobalOp> reads;
    dev.walk([&](AIE::CoreOp core) {
      core.walk([&](memref::GetGlobalOp r) { reads.push_back(r); });
    });
    for (memref::GetGlobalOp read : reads) {
      auto global = module.lookupSymbol<memref::GlobalOp>(read.getNameAttr());
      FailureOr<memref::GlobalOp> copy =
          global ? air::copyConstantGlobal(dev, global, read)
                 : FailureOr<memref::GlobalOp>(failure());
      if (failed(copy)) {
        emitFailure = "core global: " +
                      (err.empty() ? std::string("not a module global") : err);
        break;
      }
      OpBuilder gb(read);
      Value v = memref::GetGlobalOp::create(gb, read.getLoc(), copy->getType(),
                                            copy->getSymName());
      if (v.getType() != read.getType())
        v = memref::MemorySpaceCastOp::create(gb, read.getLoc(), read.getType(),
                                              v);
      read.replaceAllUsesWith(v);
      read.erase();
    }
  }
  if (emitFailure)
    return segName.str();
  // Kernel calls: declared in the device as external kernels take them.
  SmallVector<func::CallOp> calls;
  dev.walk([&](func::CallOp call) { calls.push_back(call); });
  llvm::DenseMap<StringAttr, func::FuncOp> fns;
  for (auto f : dev.getOps<func::FuncOp>())
    fns[f.getSymNameAttr()] = f;
  // A core stream handle a function takes is the port's number.
  auto retypeStreams = [&]() {
    auto retype = [&](Type t) -> Type {
      return isa<air::StreamType>(t) ? Type(b.getI32Type()) : t;
    };
    for (auto f : dev.getOps<func::FuncOp>()) {
      FunctionType ft = f.getFunctionType();
      SmallVector<Type> ins = llvm::map_to_vector(ft.getInputs(), retype);
      f.setType(FunctionType::get(ctx, ins, ft.getResults()));
      if (!f.isExternal())
        for (BlockArgument a : f.getArguments())
          a.setType(retype(a.getType()));
    }
  };
  for (func::CallOp call : calls) {
    auto core = call->getParentOfType<AIE::CoreOp>();
    func::FuncOp &fn = fns[call.getCalleeAttr().getAttr()];
    // A function the module defines: its clone, as air-to-aie's.
    auto orig = module.lookupSymbol<func::FuncOp>(call.getCalleeAttr());
    bool defined = orig && isCoreFunc(orig);
    if (!fn && defined) {
      FailureOr<func::FuncOp> c = air::cloneDefinedCallee(dev, core, orig);
      if (failed(c)) {
        emitFailure = "core callee @" + orig.getSymName().str();
        return segName.str();
      }
      fn = *c;
      retypeStreams();
    }
    if (fn && defined)
      air::narrowNoAlias(call, fn);
    if (!fn)
      fn = air::declareExternalCallee(dev, core, call.getCallee(),
                                      call.getCalleeType());
    air::matchCallToCallee(call, fn);
  }
  // An operand of the herd partitioned by tile index: the core's copy holds
  // the slice the core takes, as air-to-aie's does, once the calls take it
  // through casts to their callees' types.
  for (auto [core, own] : ownCopies)
    air::narrowCoreCopyToSlice(core, own, own.getResult());
  // The functions cloned for cores: no async tokens in the device, the
  // dependences the program states being its order.
  for (auto f : dev.getOps<func::FuncOp>()) {
    if (f.isExternal())
      continue;
    air::lowerAirExecuteIn(f.getRegion(), tm, /*canonicalizeChannels=*/false);
    air::lowerScfAirTokensIn(f.getRegion());
    SmallVector<air::WaitAllOp> waits;
    f.walk([&](air::WaitAllOp w) { waits.push_back(w); });
    for (air::WaitAllOp w : llvm::reverse(waits)) {
      if (!w->use_empty()) {
        emitFailure =
            "core callee @" + f.getSymName().str() + " keeps an async token";
        return segName.str();
      }
      w.erase();
    }
  }

  // The device the sequence reloads after a run: a copy with no sequence
  // and no code, which sets up its locks and DMAs again.
  if (reset) {
    OpBuilder rb(ctx);
    rb.setInsertionPointAfter(dev);
    auto clone = cast<AIE::DeviceOp>(rb.clone(*dev));
    clone.setSymName(segName.str() + "_reset");
    SmallVector<Operation *> seqs;
    clone.walk([&](AIE::RuntimeSequenceOp q) { seqs.push_back(q); });
    for (Operation *q : seqs)
      q->erase();
    clone.walk([&](AIE::CoreOp core) {
      Region &body = core.getBody();
      body.dropAllReferences();
      body.getBlocks().clear();
      OpBuilder cb = OpBuilder::atBlockEnd(&body.emplaceBlock());
      AIE::EndOp::create(cb, core.getLoc());
      core.removeLinkWithAttr();
      core.removeLinkFilesAttr();
      core.removeLinkMergeFilesAttr();
      core.removeElfFileAttr();
    });
  }

  for (auto &[at, t] : tiles)
    res.locks[at] = nextLock[t];
  return segName.str();
}

/// In a herd: a buffer received on one channel in a block of a branch on
/// data and sent on another, where another block of the branch receives the
/// first channel into a buffer of its own. The receive's buffer is then
/// shared across the branch, so the send takes a copy of its own, as with
/// air-to-aie.
void splitRelays(air::HerdOp herd) {
  SmallVector<std::pair<air::ChannelGetOp, air::ChannelPutOp>> todo;
  herd.walk([&](air::ChannelGetOp get) {
    Operation *br = get->getParentOp();
    while (br && br != herd && !isa<scf::IfOp, scf::IndexSwitchOp>(br))
      br = br->getParentOp();
    if (!br || br == herd)
      return;
    bool elsewhere = false;
    for (Region &rg : br->getRegions())
      if (!rg.isAncestor(get->getParentRegion()))
        rg.walk([&](air::ChannelGetOp o) {
          elsewhere |= o.getChanName() == get.getChanName() &&
                       o.getMemref() != get.getMemref();
        });
    if (!elsewhere)
      return;
    for (Operation *u : get.getMemref().getUsers())
      if (auto put = dyn_cast<air::ChannelPutOp>(u))
        if (put->getBlock() == get->getBlock() &&
            put.getChanName() != get.getChanName() &&
            put.getMixedOffsets().empty())
          todo.push_back({get, put});
  });
  for (auto [get, put] : todo) {
    auto ty = dyn_cast<MemRefType>(get.getMemref().getType());
    if (!ty || ty.getRank() != 1 || !ty.hasStaticShape())
      continue;
    OpBuilder b(put);
    Location loc = put.getLoc();
    Value copy = memref::AllocOp::create(b, loc, ty);
    Value c0 = arith::ConstantIndexOp::create(b, loc, 0);
    Value n = arith::ConstantIndexOp::create(b, loc, ty.getNumElements());
    Value c1 = arith::ConstantIndexOp::create(b, loc, 1);
    auto f = scf::ForOp::create(b, loc, c0, n, c1);
    {
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPointToStart(f.getBody());
      Value v = memref::LoadOp::create(b, loc, get.getMemref(),
                                       ValueRange{f.getInductionVar()});
      memref::StoreOp::create(b, loc, v, copy, ValueRange{f.getInductionVar()});
    }
    put.getSrcMutable().assign(copy);
  }
}

/// Inside `region` (an air.launch or air.segment body): uses of its
/// arguments whose operands have known values become constants, and the
/// branches those values decide are replaced by the ops of the branch taken.
/// Herds and segments below are left alone; segment bodies are visited when
/// `region` is a launch's.
void specialize(Operation *hier) {
  Block &body = hier->getRegion(0).front();
  OpBuilder b(hier->getContext());
  b.setInsertionPointToStart(&body);
  auto hop = cast<air::HierarchyInterface>(hier);
  for (auto [arg, opnd] :
       llvm::zip(hop.getKernelArguments(), hop.getKernelOperands())) {
    if (!arg.getType().isIntOrIndex() || arg.use_empty())
      continue;
    auto v = evalIndex(opnd, Env());
    if (!v)
      continue;
    BlockArgument(arg).replaceAllUsesWith(
        arith::ConstantOp::create(b, hier->getLoc(),
                                  b.getIntegerAttr(arg.getType(), *v))
            .getResult());
  }
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<Operation *> branches;
    hier->getRegion(0).walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<air::HerdOp, air::SegmentOp>(op))
        return WalkResult::skip();
      if (isa<scf::IfOp, scf::IndexSwitchOp>(op))
        branches.push_back(op);
      return WalkResult::advance();
    });
    for (Operation *op : branches) {
      auto t = takenBlock(op, Env());
      if (!t)
        continue;
      // A segment's memtile transfers are the device's in every run: when
      // the block taken has none, another block's stand in (their channels
      // wait for data this run does not send).
      auto hasChannels = [](Block *blk) {
        return blk && blk->walk([](air::ChannelInterface) {
                           return WalkResult::interrupt();
                         })
                          .wasInterrupted();
      };
      bool tokensOnly = llvm::all_of(op->getResultTypes(), [](Type ty) {
        return isa<air::AsyncTokenType>(ty);
      });
      if (isa<air::SegmentOp>(hier) && !hasChannels(*t) && tokensOnly)
        for (Region &rg : op->getRegions())
          if (!rg.empty() && hasChannels(&rg.front())) {
            t = &rg.front();
            break;
          }
      // Blocks with transfers of different shapes: the memtile program has
      // each block's, one turn of each loop whose turns are alike, in turn,
      // as air-to-aie's does (their buffers take turns as one ring).
      if (isa<air::SegmentOp>(hier) && tokensOnly) {
        SmallVector<Block *> alts;
        for (Region &rg : op->getRegions())
          if (!rg.empty() && hasChannels(&rg.front()))
            alts.push_back(&rg.front());
        auto shape = [](Block *blk) {
          std::string sig;
          blk->walk([&](air::ChannelInterface ch) {
            sig += (isa<air::ChannelPutOp>(ch.getOperation()) ? ">" : "<") +
                   ch.getChanName().str() + ";";
          });
          return sig;
        };
        if (alts.size() > 1 && llvm::any_of(alts, [&](Block *x) {
              return shape(x) != shape(alts.front());
            })) {
          OpBuilder ub(op);
          for (Block *alt : alts) {
            IRMapping map;
            for (Operation &o : alt->without_terminator()) {
              Operation *c = ub.clone(o, map);
              auto f = dyn_cast<scf::ForOp>(c);
              if (f && f.getInductionVar().use_empty() &&
                  llvm::all_of(f.getRegionIterArgs(), [](BlockArgument a) {
                    return isa<air::AsyncTokenType>(a.getType());
                  }))
                f.getUpperBoundMutable().assign(arith::AddIOp::create(
                    ub, f.getLoc(), f.getLowerBound(), f.getStep()));
            }
          }
          for (Value r : op->getResults())
            r.replaceAllUsesWith(air::WaitAllOp::create(
                                     ub, op->getLoc(),
                                     air::AsyncTokenType::get(op->getContext()),
                                     ValueRange())
                                     .getAsyncToken());
          op->erase();
          changed = true;
          break;
        }
      }
      // A launch's host transfers in the blocks not taken stay as
      // stand-ins: their shim channels and flows are the device's in every
      // run, though this run moves no data on them.
      if (isa<air::LaunchOp>(hier)) {
        OpBuilder pb(op);
        for (Region &rg : op->getRegions())
          for (Block &blk : rg) {
            if (*t == &blk)
              continue;
            blk.walk([&](air::ChannelInterface ch) {
              auto arg = dyn_cast<BlockArgument>(ch.getMemref());
              if (!arg || arg.getOwner() != &body)
                return;
              SmallVector<Value> idx;
              for (Value i : ch.getIndices()) {
                auto x = evalIndex(i, Env());
                if (!x)
                  return;
                idx.push_back(
                    arith::ConstantIndexOp::create(pb, op->getLoc(), *x));
              }
              Operation *ph;
              if (isa<air::ChannelPutOp>(ch.getOperation()))
                ph = air::ChannelPutOp::create(
                    pb, op->getLoc(), TypeRange(), ValueRange(),
                    ch.getChanName(), idx, ch.getMemref(), ValueRange(),
                    ValueRange(), ValueRange());
              else
                ph = air::ChannelGetOp::create(
                    pb, op->getLoc(), TypeRange(), ValueRange(),
                    ch.getChanName(), idx, ch.getMemref(), ValueRange(),
                    ValueRange(), ValueRange());
              ph->setAttr("air.direct_phantom", pb.getUnitAttr());
            });
          }
      }
      if (*t) {
        Operation *yield = (*t)->getTerminator();
        for (auto [r, y] : llvm::zip(op->getResults(), yield->getOperands()))
          r.replaceAllUsesWith(y);
        yield->erase();
        op->getBlock()->getOperations().splice(op->getIterator(),
                                               (*t)->getOperations());
      } else if (op->getNumResults()) {
        continue;
      }
      op->erase();
      changed = true;
      break;
    }
  }
  if (isa<air::LaunchOp>(hier))
    for (auto sg : llvm::to_vector(body.getOps<air::SegmentOp>()))
      specialize(sg);
  if (isa<air::SegmentOp>(hier))
    for (auto h : llvm::to_vector(body.getOps<air::HerdOp>()))
      splitRelays(h);
}

struct AIRToAIEDirectPass
    : public air::impl::AIRToAIEDirectBase<AIRToAIEDirectPass> {
  using AIRToAIEDirectBase::AIRToAIEDirectBase;
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<AIE::AIEDialect, AIEX::AIEXDialect, cf::ControlFlowDialect,
                    scf::SCFDialect, arith::ArithDialect, DLTIDialect,
                    vector::VectorDialect, memref::MemRefDialect,
                    LLVM::LLVMDialect>();
  }
  /// Several functions, each one launch of one segment, all of one name:
  /// one device holding every function's hardware and a runtime sequence per
  /// function. Functions with the same herds must lower to the same
  /// hardware; functions with other herds take what the earlier ones left.
  std::optional<std::string> lowerShared(ModuleOp module,
                                         SmallVector<func::FuncOp> funcs,
                                         AIE::AIEDevice dev) {
    if (clOutputElf)
      return std::string("several functions in ELF output");
    StringAttr segName;
    // Per function: its launch and the herds it places, as a key.
    SmallVector<air::LaunchOp> launches;
    llvm::MapVector<std::string, SmallVector<unsigned>,
                    std::map<std::string, unsigned>>
        groups;
    for (auto [i, f] : llvm::enumerate(funcs)) {
      air::LaunchOp launch;
      for (Operation &op : f.getBody().front()) {
        if (auto l = dyn_cast<air::LaunchOp>(op)) {
          if (launch)
            return std::string("several launches in a shared device");
          launch = l;
          continue;
        }
        if (!isa<air::WaitAllOp, arith::ConstantOp, func::ReturnOp>(op) &&
            !isHostView(&op))
          return "function body op " + op.getName().getStringRef().str();
      }
      if (!launch)
        return std::string("function without a launch");
      launches.push_back(launch);
      std::string key;
      bool oneSeg = true;
      launch.walk([&](air::SegmentOp sg) {
        StringAttr n = sg.getSymNameAttr();
        if (!n || (segName && n != segName))
          oneSeg = false;
        segName = n;
      });
      if (!oneSeg || !segName)
        return std::string("functions of different segments");
      launch.walk([&](air::HerdOp h) {
        llvm::raw_string_ostream os(key);
        os << (h.getSymNameAttr() ? h.getSymName() : "?") << "@"
           << h->getAttr("x_loc") << "," << h->getAttr("y_loc");
        for (Value v : h.getSizeOperands())
          os << "x" << constIndex(v).value_or(-1);
        os << ";";
      });
      groups[key].push_back(i);
    }
    // The device text without its runtime sequences.
    auto hardware = [](AIE::DeviceOp d) {
      std::string t;
      llvm::raw_string_ostream os(t);
      AsmState state(d, OpPrintingFlags().assumeVerified());
      for (Operation &op : d.getRegion().front())
        if (!isa<AIE::RuntimeSequenceOp>(op))
          op.print(os, state);
      return t;
    };
    Reserve r;
    SmallVector<AIE::DeviceOp> devOf(funcs.size());
    std::set<std::pair<int64_t, int64_t>> cores;
    unsigned gi = 0;
    for (auto &[key, members] : groups) {
      r.prefix = gi ? "g" + std::to_string(gi) + "_" : "";
      Reserve after;
      std::string first;
      for (unsigned fi : members) {
        Lowering l(module, launches[fi], dev, false, clStackSize,
                   clEmitWhileLoop, /*shared=*/true);
        l.res = r;
        l.coalesce = clCoalesceShimDma;
        l.trace = clTraceSize > 0;
        if (auto why = l.analyze())
          return "function " + funcs[fi].getSymName().str() + ": " + *why;
        l.emit();
        if (l.emitFailure)
          return "function " + funcs[fi].getSymName().str() + ": " +
                 *l.emitFailure;
        // The device just made is the last one.
        AIE::DeviceOp d;
        for (auto x : module.getOps<AIE::DeviceOp>())
          d = x;
        d.setSymName((segName.getValue() + "__" + std::to_string(fi)).str());
        devOf[fi] = d;
        std::string hw = hardware(d);
        if (fi == members.front()) {
          first = hw;
          after = l.res;
        } else if (hw != first) {
          return "functions " + funcs[members.front()].getSymName().str() +
                 " and " + funcs[fi].getSymName().str() +
                 " lower to different hardware";
        }
      }
      // Cores of different groups are on different tiles.
      for (auto t : devOf[members.front()].getOps<AIE::CoreOp>()) {
        auto tile = cast<AIE::TileOp>(t.getTile().getDefiningOp());
        if (!cores.insert({tile.getCol(), tile.getRow()}).second)
          return std::string("functions share a core");
      }
      r = after;
      ++gi;
    }
    // The first group's device takes the others' hardware and every
    // function's sequence.
    AIE::DeviceOp base = devOf[groups.front().second.front()];
    OpBuilder b(module.getContext());
    Block &bb = base.getRegion().front();
    llvm::DenseMap<std::pair<int, int>, Value> tiles;
    for (auto t : base.getOps<AIE::TileOp>())
      tiles[{t.getCol(), t.getRow()}] = t;
    llvm::StringMap<Value> namedLocks;
    auto noteLocks = [&](AIE::DeviceOp d) {
      for (auto l : d.getOps<AIE::LockOp>())
        if (auto n = l.getSymName())
          namedLocks[*n] = l;
    };
    noteLocks(base);
    for (auto &[key, members] : llvm::drop_begin(groups)) {
      AIE::DeviceOp src = devOf[members.front()];
      IRMapping map;
      for (Operation &op : src.getRegion().front()) {
        if (auto t = dyn_cast<AIE::TileOp>(op)) {
          Value &bt = tiles[{t.getCol(), t.getRow()}];
          if (!bt) {
            b.setInsertionPointToStart(&bb);
            bt = b.clone(op)->getResult(0);
          }
          map.map(t.getResult(), bt);
          continue;
        }
        if (isa<AIE::RuntimeSequenceOp, AIE::EndOp>(op))
          continue;
        b.setInsertionPoint(bb.getTerminator());
        b.clone(op, map);
      }
    }
    noteLocks(base);
    for (auto [fi, f] : llvm::enumerate(funcs)) {
      AIE::DeviceOp src = devOf[fi];
      for (auto seq :
           llvm::make_early_inc_range(src.getOps<AIE::RuntimeSequenceOp>())) {
        IRMapping map;
        bool ok = true;
        seq.walk([&](Operation *op) {
          for (Value v : op->getOperands())
            if (auto l = v.getDefiningOp<AIE::LockOp>()) {
              auto n = l.getSymName();
              if (!n || !namedLocks.count(*n))
                ok = false;
              else
                map.map(v, namedLocks[*n]);
            }
        });
        if (!ok)
          return std::string("sequence uses an unnamed lock");
        if (src == base) {
          for (auto [from, to] : map.getValueMap())
            if (from != to)
              return std::string("sequence lock mismatch");
          continue;
        }
        b.setInsertionPoint(bb.getTerminator());
        b.clone(*seq, map);
      }
    }
    for (auto d : llvm::make_early_inc_range(module.getOps<AIE::DeviceOp>()))
      if (d != base)
        d.erase();
    base.setSymName(segName.getValue());
    return std::nullopt;
  }

  /// A loop of constant bounds around a launch: the launch for each value
  /// of the loop's induction variable, lowered to one device that every
  /// iteration must agree on, and one runtime sequence running them in turn.
  /// Returns the device's name, or the reason it is not lowered.
  FailureOr<std::string> lowerLoop(ModuleOp module, scf::ForOp loop,
                                   AIE::AIEDevice dev, std::string &why) {
    auto lb = constIndex(loop.getLowerBound()),
         ub = constIndex(loop.getUpperBound()), st = constIndex(loop.getStep());
    if (!lb || !ub || !st || *st < 1) {
      why = "function-level loop bounds not constant";
      return failure();
    }
    air::LaunchOp launch;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (auto l = dyn_cast<air::LaunchOp>(op)) {
        if (launch) {
          why = "several launches in a function-level loop";
          return failure();
        }
        launch = l;
        continue;
      }
      if (!isa<air::WaitAllOp, arith::ConstantOp>(op)) {
        why =
            "function-level loop body op " + op.getName().getStringRef().str();
        return failure();
      }
    }
    if (!launch) {
      why = "function-level loop without a launch";
      return failure();
    }
    if (loop->getNumResults() && llvm::any_of(loop->getResults(), [](Value r) {
          return !r.use_empty() && !isa<air::AsyncTokenType>(r.getType());
        })) {
      why = "function-level loop with results";
      return failure();
    }
    // Whether two devices are alike but for their runtime sequences.
    auto sameHardware = [](AIE::DeviceOp x, AIE::DeviceOp y) {
      auto ops = [](AIE::DeviceOp d) {
        return llvm::make_filter_range(
            d.getRegion().front(),
            [](Operation &op) { return !isa<AIE::RuntimeSequenceOp>(op); });
      };
      llvm::DenseMap<Value, Value> eq;
      auto check = [&](Value a, Value b) {
        return success(a == b || eq.lookup(a) == b);
      };
      auto mark = [&](Value a, Value b) { eq[a] = b; };
      auto xs = ops(x), ys = ops(y);
      auto xi = xs.begin(), yi = ys.begin();
      for (; xi != xs.end() && yi != ys.end(); ++xi, ++yi) {
        if (!OperationEquivalence::isEquivalentTo(
                &*xi, &*yi, check, mark, OperationEquivalence::IgnoreLocations))
          return false;
        for (auto [a, b] : llvm::zip(xi->getResults(), yi->getResults()))
          mark(a, b);
      }
      return xi == xs.end() && yi == ys.end();
    };
    // Which L1 herd operands pass data between cores, from the loop's
    // launch itself: every run must lower them alike.
    llvm::StringMap<bool> hint;
    launch.walk([&](air::HerdOp h) {
      if (!h.getSymName())
        return;
      for (auto [i, o] : llvm::enumerate(h.getKernelOperands()))
        if (auto ty = dyn_cast<MemRefType>(o.getType()); ty && air::isL1(ty))
          hint[h.getSymName()->str() + "#" + std::to_string(i)] =
              air::herdBufferHasCrossCoreDependence(h, o);
    });
    OpBuilder b(loop);
    // The induction variable's values, made for the iterations' launches.
    SmallVector<Operation *> made;
    auto cleanup = llvm::scope_exit([&] {
      for (Operation *op : made)
        op->erase();
    });
    AIE::DeviceOp base;
    AIE::RuntimeSequenceOp baseSeq;
    std::string name;
    SmallVector<Operation *> baseOps;
    for (int64_t k = *lb; k < *ub; k += *st) {
      IRMapping map;
      made.push_back(arith::ConstantIndexOp::create(b, loop.getLoc(), k));
      map.map(loop.getInductionVar(), made.back()->getResult(0));
      for (auto [ia, init] :
           llvm::zip(loop.getRegionIterArgs(), loop.getInitArgs()))
        map.map(ia, init);
      auto inst = cast<air::LaunchOp>(b.clone(*launch, map));
      specialize(inst);
      Lowering l(module, inst, dev, clOutputElf, clStackSize, clEmitWhileLoop,
                 /*shared=*/true);
      l.reruns = true;
      // (iterations after the first, whose hardware must be the first's,
      // would repeat its warnings)
      l.quiet = static_cast<bool>(base);
      l.coalesce = clCoalesceShimDma;
      l.trace = clTraceSize > 0;
      l.crossCoreHint = hint;
      if (auto r = l.analyze()) {
        inst.erase();
        why = "loop iteration " + std::to_string(k) + ": " + *r;
        return failure();
      }
      std::string n = l.emit();
      inst.erase();
      if (l.emitFailure) {
        why = "loop iteration " + std::to_string(k) + ": " + *l.emitFailure;
        return failure();
      }
      AIE::DeviceOp d;
      for (auto x : module.getOps<AIE::DeviceOp>())
        d = x;
      if (!base) {
        base = d;
        name = n;
        base.setSymName(n + "__loop");
        for (Operation &op : base.getRegion().front())
          if (!isa<AIE::RuntimeSequenceOp>(op))
            baseOps.push_back(&op);
          else
            baseSeq = cast<AIE::RuntimeSequenceOp>(op);
        continue;
      }
      if (!sameHardware(base, d)) {
        why = "loop iterations lower to different hardware";
        return failure();
      }
      // Append this iteration's sequence to the first one's, its uses of the
      // device's ops (equal, so in the same order) mapped to the first's.
      IRMapping dm;
      unsigned i = 0;
      AIE::RuntimeSequenceOp seq;
      for (Operation &op : d.getRegion().front()) {
        if (auto s = dyn_cast<AIE::RuntimeSequenceOp>(op)) {
          seq = s;
          continue;
        }
        for (auto [x, y] : llvm::zip(op.getResults(), baseOps[i]->getResults()))
          dm.map(x, y);
        ++i;
      }
      Block &to = baseSeq.getBody().front();
      Block &from = seq.getBody().front();
      for (auto [x, y] : llvm::zip(from.getArguments(), to.getArguments()))
        dm.map(x, y);
      OpBuilder sb = OpBuilder::atBlockEnd(&to);
      for (Operation &op : from)
        sb.clone(op, dm);
      d.erase();
    }
    if (!base) {
      why = "function-level loop without iterations";
      return failure();
    }
    base.setSymName(name);
    return name;
  }

  // Trace flows from every traced tile to its column's shim, and the
  // sequences' writes that configure them; or why not.
  std::optional<std::string> addTrace(ModuleOp module) {
    if (clTraceSize == 0)
      return std::nullopt;
    SmallVector<std::string> tiles(clTraceTiles.begin(), clTraceTiles.end());
    for (auto d : module.getOps<AIE::DeviceOp>()) {
      llvm::DenseSet<int> used;
      d.walk([&](AIE::PacketFlowOp f) { used.insert(f.IDInt()); });
      int next = 0;
      auto nextId = [&]() {
        while (used.count(next))
          ++next;
        used.insert(next);
        return next++;
      };
      if (failed(air::createTracePacketFlows(d, tiles, nextId)))
        return std::string("trace-tiles");
      if (llvm::any_of(used, [](int id) { return id > 31; }))
        return std::string("out of packet ids for the trace");
    }
    // Below the shim BDs pinned for transfers cores start.
    auto firstBd = [](AIE::DeviceOp d, int) {
      int low = 16;
      d.walk([&](AIE::DMABDOp bd) {
        if (auto id = bd.getBdId())
          low = std::min<int>(low, *id);
      });
      return low - 1;
    };
    if (failed(air::insertTraceConfig(module, clTraceSize, clTraceOffset,
                                      firstBd)))
      return std::string("trace configuration");
    return std::nullopt;
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto dev = AIE::symbolizeAIEDevice(clDevice);
    if (!dev) {
      module.emitError("unknown device ") << clDevice;
      return signalPassFailure();
    }
    // (bank requests refused as air-to-aie refuses them)
    if (failed(air::diagnoseMemBankRequests(module, /*useObjFifo=*/false)))
      return signalPassFailure();
    auto unsupported = [&](const std::string &why) {
      module->removeAttr("air.ctrl_table");
      module->removeAttr("air.ctrl_bounds");
      for (auto f : module.getOps<func::FuncOp>())
        f->removeAttr("air.ctrl_table_words");
      module->setAttr(kUnsupported,
                      StringAttr::get(module.getContext(),
                                      why + " [" + census(module) + "]"));
    };
    // One function holding the launches, in order; nothing else to lower.
    SmallVector<func::FuncOp> funcs;
    for (auto f : module.getOps<func::FuncOp>())
      if (!f.isExternal() && !isCoreFunc(f))
        funcs.push_back(f);
    for (Operation &op : module.getBody()->getOperations())
      if (!isa<func::FuncOp, air::ChannelOp, memref::GlobalOp>(op))
        return unsupported("module-level op " +
                           op.getName().getStringRef().str());
    if (funcs.empty())
      return unsupported("no function with a body");
    breakBranchRelays(module);
    // A device verified, or the reason it is not.
    auto verifyDevices = [&]() -> std::optional<std::string> {
      std::string first;
      ScopedDiagnosticHandler h(module.getContext(), [&](Diagnostic &d) {
        if (first.empty() && d.getSeverity() == DiagnosticSeverity::Error) {
          first = d.str();
          for (Diagnostic &n : d.getNotes())
            if (StringRef(n.str()).starts_with("see current operation"))
              first += " (" + n.str().substr(0, 240) + ")";
        }
        return success();
      });
      for (auto d : module.getOps<AIE::DeviceOp>())
        if (failed(mlir::verify(d)))
          return "device fails verification: " + first;
      return std::nullopt;
    };
    auto dropDevices = [&]() {
      for (auto d : llvm::make_early_inc_range(module.getOps<AIE::DeviceOp>()))
        d.erase();
    };
    auto dropAir = [&]() {
      for (auto ch :
           llvm::make_early_inc_range(module.getOps<air::ChannelOp>()))
        ch.erase();
      for (auto f : llvm::make_early_inc_range(module.getOps<func::FuncOp>()))
        f.erase();
      for (auto g :
           llvm::make_early_inc_range(module.getOps<memref::GlobalOp>()))
        g.erase();
    };
    // Several functions: one device they share, a runtime sequence each.
    if (funcs.size() > 1) {
      if (auto why = lowerShared(module, funcs, *dev)) {
        dropDevices();
        return unsupported(*why);
      }
      if (auto why = addTrace(module)) {
        dropDevices();
        return unsupported(*why);
      }
      if (auto why = verifyDevices()) {
        dropDevices();
        return unsupported(*why);
      }
      return dropAir();
    }
    func::FuncOp fn = funcs.front();
    for (Operation &op : module.getBody()->getOperations())
      if (!isa<func::FuncOp, air::ChannelOp, memref::GlobalOp>(op))
        return unsupported("module-level op " +
                           op.getName().getStringRef().str());
    SmallVector<air::LaunchOp> launches;
    scf::ForOp loop;
    for (Operation &op : fn.getBody().front()) {
      if (auto l = dyn_cast<air::LaunchOp>(op)) {
        launches.push_back(l);
        continue;
      }
      if (auto f = dyn_cast<scf::ForOp>(op); f && !loop) {
        loop = f;
        continue;
      }
      if (!isa<air::WaitAllOp, arith::ConstantOp, func::ReturnOp>(op) &&
          !isHostView(&op))
        return unsupported("function body op " +
                           op.getName().getStringRef().str());
    }
    SmallVector<std::string> names;
    if (loop) {
      if (!launches.empty())
        return unsupported("launches beside a function-level loop");
      std::string why;
      auto n = lowerLoop(module, loop, *dev, why);
      if (failed(n)) {
        dropDevices();
        return unsupported(why);
      }
      names.push_back(*n);
    }
    if (launches.empty() && !loop)
      return unsupported("no air.launch");
    // Several launches run one after another, each its own device, run in
    // turn by a device of the function's sequence.
    SmallVector<std::unique_ptr<Lowering>> ls;
    for (auto [i, l] : llvm::enumerate(loop ? ArrayRef<air::LaunchOp>()
                                            : ArrayRef(launches))) {
      ls.push_back(std::make_unique<Lowering>(module, l, *dev, clOutputElf,
                                              clStackSize, clEmitWhileLoop));
      ls.back()->defaultSegName = "segment_" + std::to_string(i);
      ls.back()->ranByMain = launches.size() > 1;
      ls.back()->coalesce = clCoalesceShimDma;
      ls.back()->trace = clTraceSize > 0;
      if (auto reason = ls.back()->analyze())
        return unsupported(launches.size() > 1
                               ? "launch " + std::to_string(i) + ": " + *reason
                               : *reason);
    }
    for (auto &l : ls) {
      names.push_back(l->emit());
      if (l->emitFailure) {
        dropDevices();
        return unsupported(*l->emitFailure);
      }
    }
    if (llvm::SmallSet<std::string, 8>(names.begin(), names.end()).size() !=
        names.size()) {
      dropDevices();
      return unsupported("launches lower to devices of one name");
    }
    if (auto why = addTrace(module)) {
      dropDevices();
      return unsupported(*why);
    }
    MLIRContext *ctx = module.getContext();
    // Computations the cores share go into functions, as air-to-aie's do: a
    // core that runs one more than once calls it out of line, so that its
    // frame is not part of the core's.
    {
      unsigned shared = 0;
      for (auto d : module.getOps<AIE::DeviceOp>())
        air::shareCoreComputeInDevice(d, shared);
    }
    // A device the verifier rejects is a gap in the analysis: drop the
    // devices and leave the program to the other lowering.
    {
      std::string first;
      ScopedDiagnosticHandler h(ctx, [&](Diagnostic &d) {
        if (first.empty() && d.getSeverity() == DiagnosticSeverity::Error) {
          first = d.str();
          // The op, abbreviated.
          for (Diagnostic &n : d.getNotes())
            if (StringRef(n.str()).starts_with("see current operation")) {
              std::string t = n.str();
              first += " (" + t.substr(0, 240) + ")";
            }
        }
        return success();
      });
      SmallVector<AIE::DeviceOp> devs;
      for (auto d : module.getOps<AIE::DeviceOp>())
        devs.push_back(d);
      bool bad = llvm::any_of(
          devs, [](AIE::DeviceOp d) { return failed(mlir::verify(d)); });
      if (bad) {
        for (auto d : devs)
          d.erase();
        return unsupported("device fails verification: " + first);
      }
    }
    Location loc = fn.getLoc();
    // An AIE4 full ELF runs one device as it is: the device named main, its
    // sequence the function's. Its runs do not reload the device, so one
    // that is reset by a reload between runs is not lowered here.
    bool aie4 = isa<AIE::BaseNPU3TargetModel>(AIE::getTargetModel(*dev));
    if (aie4 && clOutputElf && names.size() == 1) {
      if (module.lookupSymbol(names.front() + "_reset")) {
        dropDevices();
        return unsupported("AIE4 device reset between runs");
      }
      auto d = module.lookupSymbol<AIE::DeviceOp>(names.front());
      d.setSymName("main");
      for (auto seq : d.getOps<AIE::RuntimeSequenceOp>())
        seq.setSymName(fn.getSymName());
    } else if (clOutputElf || launches.size() > 1) {
      OpBuilder b(ctx);
      b.setInsertionPointToEnd(module.getBody());
      // (in a full ELF named main; else the default device)
      auto mainDev = AIE::DeviceOp::create(
          b, loc, AIE::AIEDeviceAttr::get(ctx, *dev),
          clOutputElf ? b.getStringAttr("main") : StringAttr(),
          FlatSymbolRefAttr());
      Block *mb = b.createBlock(&mainDev.getRegion());
      b.setInsertionPointToStart(mb);
      auto mainSeq = AIE::RuntimeSequenceOp::create(
          b, loc, b.getStringAttr(fn.getSymName()), nullptr, nullptr, nullptr,
          nullptr);
      Block *msb = b.createBlock(&mainSeq.getBody());
      for (Type t : hostArgTypes(fn))
        msb->addArgument(t, loc);
      b.setInsertionPointToStart(msb);
      for (const std::string &n : names) {
        auto cfg = AIEX::ConfigureOp::create(
            b, loc, FlatSymbolRefAttr::get(ctx, n), AIEX::ExpandModeAttr());
        b.createBlock(&cfg.getBody());
        AIEX::RunOp::create(b, loc,
                            FlatSymbolRefAttr::get(ctx, n + "_sequence"),
                            SmallVector<Value>(msb->getArguments()));
        b.setInsertionPointAfter(cfg);
      }
      b.setInsertionPointToEnd(mb);
      AIE::EndOp::create(b, loc);
    }
    // The AIR program is replaced by the devices.
    fn.erase();
    for (auto ch : llvm::make_early_inc_range(module.getOps<air::ChannelOp>()))
      ch.erase();
    for (auto f : llvm::make_early_inc_range(module.getOps<func::FuncOp>()))
      f.erase();
    for (auto g : llvm::make_early_inc_range(module.getOps<memref::GlobalOp>()))
      g.erase();
  }
};

} // namespace

std::unique_ptr<Pass> xilinx::air::createAIRToAIEDirectPass() {
  return std::make_unique<AIRToAIEDirectPass>();
}
