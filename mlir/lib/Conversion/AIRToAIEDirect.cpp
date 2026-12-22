//===- AIRToAIEDirect.cpp ---------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Lowers a placed AIR module straight to an aie.device with its runtime
// sequence: the result air-to-aie followed by the NPU stage would give, built
// in one pass over a model of the program instead of by rewriting the IR.
//
// The pass first builds the model and checks that every construct is one it
// lowers. If one is not, the module is left unchanged and tagged with
// `air.direct_unsupported`, naming the construct, so that the driver can take
// the general path.
//
// Lowering schemes:
// - A stream between a memtile buffer and its other end: the memtile side is
//   one BD per buffer in a cycle, each buffer with its own lock pair.
// - A stream into or out of core-local buffers: the buffers a core fills
//   from (or drains to) one channel, in program order, form a ring with a
//   counting lock pair. The core acquires a filled slot at its get and
//   releases it after the slot's last use in the get's block; it acquires an
//   empty slot where the buffer is allocated and releases it at its put.
// - A transfer between host memory and the array: one or more shim tasks,
//   the launch iterations and enclosing loops folded into BD dimensions,
//   iterations and repeats.
//
//===----------------------------------------------------------------------===//

#include "air/Conversion/AIRToAIEDirect.h"
#include "air/Dialect/AIR/AIRDialect.h"

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringMap.h"

#include <deque>
#include <optional>

using namespace mlir;
using namespace xilinx;

namespace xilinx {
namespace air {
#define GEN_PASS_DECL_AIRTOAIEDIRECT
#define GEN_PASS_DEF_AIRTOAIEDIRECT
#include "air/Conversion/Passes.h.inc"
} // namespace air
} // namespace xilinx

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

/// One side of a channel: the op that moves data and the buffer it moves.
struct End {
  air::ChannelInterface op;
  Level level;
  bool isPut;
};

struct Channel {
  StringRef name;
  SmallVector<End> ends;
};

/// A memtile buffer: filled by one get, drained by one put.
struct L2Buf {
  memref::AllocOp alloc;
  air::ChannelGetOp get;
  air::ChannelPutOp put;
};

/// Core-local buffers one channel fills or drains, in program order.
struct Ring {
  StringRef channel;
  bool fill; // a get into the core; otherwise a put out of it
  SmallVector<air::ChannelInterface> ops;
  SmallVector<memref::AllocOp> bufs;
};

/// A shim task: a BD over host memory and how many times it runs.
struct ShimTask {
  StringRef channel;
  bool isPut; // the host sends (MM2S)
  unsigned argIndex;
  int64_t offset;
  SmallVector<Dim> bdDims;      // at most 3, outermost first
  std::optional<Dim> iteration; // T17
  int64_t repeat = 0;           // runs - 1
  int64_t firstIteration = 0;   // launch iteration it starts at
  unsigned programOrder = 0;
};

struct Model {
  func::FuncOp func;
  air::LaunchOp launch;
  air::SegmentOp segment;
  air::HerdOp herd;
  SmallVector<int64_t> launchSizes;
  int64_t herdCols = 1, herdRows = 1, herdCol = 0, herdRow = 0;
  llvm::MapVector<StringRef, Channel> channels;
  SmallVector<L2Buf> l2bufs;
  llvm::MapVector<StringRef, Ring> rings;
  SmallVector<ShimTask> tasks;
};

std::optional<int64_t> constIndex(Value v) {
  if (auto c = v.getDefiningOp<arith::ConstantIndexOp>())
    return c.value();
  if (auto c = v.getDefiningOp<arith::ConstantOp>())
    if (auto i = dyn_cast<IntegerAttr>(c.getValue()))
      return i.getInt();
  return std::nullopt;
}

/// `v` as an affine function of the given induction variables.
std::optional<Lin> linearize(Value v, const llvm::SmallPtrSetImpl<Value> &ivs) {
  Lin r;
  if (auto c = constIndex(v)) {
    r.base = *c;
    return r;
  }
  if (ivs.contains(v)) {
    r.coef[v] = 1;
    return r;
  }
  auto apply = v.getDefiningOp<affine::AffineApplyOp>();
  if (!apply || apply.getAffineMap().getNumResults() != 1)
    return std::nullopt;
  AffineMap map = apply.getAffineMap();
  SmallVector<Lin> ins;
  for (Value o : apply.getMapOperands()) {
    auto l = linearize(o, ivs);
    if (!l)
      return std::nullopt;
    ins.push_back(*l);
  }
  // An affine map with constant coefficients is determined by its value at 0
  // and at each unit vector, provided it is linear: check with a second point.
  auto eval = [&](ArrayRef<int64_t> pt) -> std::optional<int64_t> {
    SmallVector<AffineExpr> repl;
    MLIRContext *ctx = map.getContext();
    for (int64_t x : pt)
      repl.push_back(getAffineConstantExpr(x, ctx));
    unsigned nd = map.getNumDims();
    AffineExpr e = map.getResult(0).replaceDimsAndSymbols(
        ArrayRef<AffineExpr>(repl).take_front(nd),
        ArrayRef<AffineExpr>(repl).drop_front(nd));
    if (auto c = dyn_cast<AffineConstantExpr>(e))
      return c.getValue();
    return std::nullopt;
  };
  unsigned n = ins.size();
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

/// A put's access pattern as BD dims over its buffer: offset and dims. The
/// offsets may depend on the herd's tile ids, given in `ids`.
static std::optional<std::pair<int64_t, SmallVector<Dim>>>
bdPattern(air::ChannelInterface op,
          ArrayRef<std::pair<Value, int64_t>> ids = {}) {
  if (op.getMixedOffsets().empty())
    return std::make_pair(int64_t(0), SmallVector<Dim>());
  llvm::SmallPtrSet<Value, 4> ivs;
  for (auto &[v, _] : ids)
    ivs.insert(v);
  int64_t off = 0;
  SmallVector<Dim> dims;
  for (auto [o, s, st] : llvm::zip(op.getMixedOffsets(), op.getMixedSizes(),
                                   op.getMixedStrides())) {
    auto cs = getConstantIntValue(s), cst = getConstantIntValue(st);
    if (!cs || !cst)
      return std::nullopt;
    int64_t ov;
    if (auto co = getConstantIntValue(o)) {
      ov = *co;
    } else {
      auto l = linearize(cast<Value>(o), ivs);
      if (!l)
        return std::nullopt;
      ov = l->base;
      for (auto &[v, x] : ids)
        ov += l->coef.lookup(v) * x;
    }
    off += ov * *cst;
    dims.push_back({*cs, *cst});
  }
  return std::make_pair(off, dims);
}

class Lowering {
public:
  Lowering(ModuleOp module, AIE::AIEDevice device)
      : module(module), device(device) {}

  /// Build the model; on failure, the reason.
  std::optional<std::string> analyze();
  void emit();

private:
  std::optional<std::string> analyzeLaunch();
  std::optional<std::string> analyzeSegment();
  std::optional<std::string> analyzeHerd();
  std::optional<std::string> analyzeChannels();
  std::optional<std::string> analyzeShim();
  std::optional<std::string> analyzeRings();

  SmallVector<std::pair<Value, int64_t>> herdIds() {
    SmallVector<std::pair<Value, int64_t>> r;
    for (Value id : m.herd.getIds())
      r.push_back({id, 0});
    return r;
  }

  ModuleOp module;
  AIE::AIEDevice device;
  Model m;
};

// ---------------------------------------------------------------------------
// Analysis
// ---------------------------------------------------------------------------

std::optional<std::string> Lowering::analyze() {
  SmallVector<func::FuncOp> funcs;
  for (auto f : module.getOps<func::FuncOp>())
    if (!f.isExternal())
      funcs.push_back(f);
  if (funcs.size() != 1)
    return std::string("not exactly one function with a body");
  m.func = funcs.front();
  for (Operation &op : module.getBody()->getOperations())
    if (!isa<func::FuncOp, air::ChannelOp>(op))
      return "module-level op " + op.getName().getStringRef().str();
  SmallVector<air::LaunchOp> launches;
  m.func.walk([&](air::LaunchOp l) { launches.push_back(l); });
  if (launches.size() != 1)
    return std::string("not exactly one air.launch");
  m.launch = launches.front();
  if (auto r = analyzeLaunch())
    return r;
  if (auto r = analyzeSegment())
    return r;
  if (auto r = analyzeHerd())
    return r;
  if (auto r = analyzeChannels())
    return r;
  if (auto r = analyzeRings())
    return r;
  if (auto r = analyzeShim())
    return r;
  return std::nullopt;
}

std::optional<std::string> Lowering::analyzeLaunch() {
  for (Value s : m.launch.getSizeOperands()) {
    auto c = constIndex(s);
    if (!c)
      return std::string("launch size not constant");
    m.launchSizes.push_back(*c);
  }
  SmallVector<air::SegmentOp> segs;
  for (Operation &op : m.launch.getBody().front()) {
    if (auto s = dyn_cast<air::SegmentOp>(op)) {
      segs.push_back(s);
      continue;
    }
    if (isa<air::ChannelPutOp, air::ChannelGetOp, air::WaitAllOp,
            arith::ConstantOp, affine::AffineApplyOp, scf::ForOp,
            air::LaunchTerminatorOp>(op))
      continue;
    return "launch body op " + op.getName().getStringRef().str();
  }
  if (segs.size() != 1)
    return std::string("not exactly one segment");
  m.segment = segs.front();
  if (!m.segment.getKernelOperands().empty())
    return std::string("segment with operands");
  WalkResult w = m.launch.getBody().walk([&](scf::ForOp f) {
    if (f->getParentOfType<air::SegmentOp>())
      return WalkResult::skip();
    if (!constIndex(f.getLowerBound()) || !constIndex(f.getUpperBound()) ||
        !constIndex(f.getStep()))
      return WalkResult::interrupt();
    for (Operation &op : f.getBody()->getOperations())
      if (!isa<air::ChannelPutOp, air::ChannelGetOp, air::WaitAllOp,
               arith::ConstantOp, affine::AffineApplyOp, scf::ForOp,
               scf::YieldOp>(op))
        return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (w.wasInterrupted())
    return std::string("launch-level loop not supported");
  return std::nullopt;
}

std::optional<std::string> Lowering::analyzeSegment() {
  SmallVector<air::HerdOp> herds;
  for (Operation &op : m.segment.getBody().front()) {
    if (auto h = dyn_cast<air::HerdOp>(op)) {
      herds.push_back(h);
      continue;
    }
    if (auto e = dyn_cast<air::ExecuteOp>(op)) {
      for (Operation &in : e.getBody().without_terminator())
        if (!isa<memref::AllocOp, memref::DeallocOp>(in))
          return "segment execute body op " + in.getName().getStringRef().str();
      continue;
    }
    if (isa<air::ChannelPutOp, air::ChannelGetOp, air::WaitAllOp,
            arith::ConstantOp, air::SegmentTerminatorOp>(op))
      continue;
    return "segment body op " + op.getName().getStringRef().str();
  }
  if (herds.size() != 1)
    return std::string("not exactly one herd");
  m.herd = herds.front();
  return std::nullopt;
}

std::optional<std::string> Lowering::analyzeHerd() {
  auto sizes = m.herd.getSizeOperands();
  auto c = constIndex(sizes[0]), r = constIndex(sizes[1]);
  if (!c || !r)
    return std::string("herd size not constant");
  m.herdCols = *c;
  m.herdRows = *r;
  if (m.herdCols != 1 || m.herdRows != 1)
    return std::string("herd larger than one tile");
  auto x = m.herd->getAttrOfType<IntegerAttr>("x_loc");
  auto y = m.herd->getAttrOfType<IntegerAttr>("y_loc");
  if (!x || !y)
    return std::string("herd not placed");
  m.herdCol = x.getInt();
  m.herdRow = y.getInt();
  if (!m.herd.getKernelOperands().empty())
    return std::string("herd with operands");
  if (m.herd->hasAttr("link_with"))
    return std::string("herd with a kernel object");
  WalkResult w = m.herd.getBody().walk([&](Operation *op) {
    if (isa<affine::AffineIfOp, scf::IfOp, scf::ParallelOp, func::CallOp,
            air::HerdOp, air::SegmentOp>(op))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (w.wasInterrupted())
    return std::string("herd body construct not supported");
  return std::nullopt;
}

static Level levelOf(Operation *op) {
  if (op->getParentOfType<air::HerdOp>())
    return Level::L1;
  if (op->getParentOfType<air::SegmentOp>())
    return Level::L2;
  return Level::L3;
}

static memref::AllocOp allocOf(Value v) {
  if (auto res = dyn_cast<OpResult>(v))
    if (auto e = dyn_cast<air::ExecuteOp>(res.getOwner()))
      for (Operation &in : e.getBody())
        if (auto a = dyn_cast<memref::AllocOp>(in))
          return a;
  return v.getDefiningOp<memref::AllocOp>();
}

std::optional<std::string> Lowering::analyzeChannels() {
  for (auto ch : module.getOps<air::ChannelOp>()) {
    if (ch->hasAttr("broadcast_shape"))
      return "broadcast channel @" + ch.getSymName().str();
    if (ch.getChannelType() != "npu_dma_stream" &&
        ch.getChannelType() != "dma_stream")
      return "channel type " + ch.getChannelType().str();
    m.channels[ch.getSymName()].name = ch.getSymName();
  }
  WalkResult w = m.func.walk([&](air::ChannelInterface op) {
    auto it = m.channels.find(op.getChanName());
    if (it == m.channels.end())
      return WalkResult::interrupt();
    it->second.ends.push_back(
        {op, levelOf(op), isa<air::ChannelPutOp>(op.getOperation())});
    return WalkResult::advance();
  });
  if (w.wasInterrupted())
    return std::string("channel op on an undeclared channel");
  for (auto &[name, ch] : m.channels) {
    std::optional<Level> putL, getL;
    for (End &e : ch.ends) {
      std::optional<Level> &l = e.isPut ? putL : getL;
      if (l && *l != e.level)
        return "@" + name.str() + " used at two levels on one side";
      l = e.level;
      if (e.level == Level::L1) {
        // A one-tile herd: the bundle index must be the tile's id.
        for (Value i : e.op.getIndices())
          if (!isa<BlockArgument>(i) && !constIndex(i))
            return "@" + name.str() + " index not a tile id";
      } else if (!e.op.getIndices().empty()) {
        for (Value i : e.op.getIndices())
          if (constIndex(i) != 0)
            return "@" + name.str() + " indexed outside a herd";
      }
    }
    if (!putL || !getL)
      return "@" + name.str() + " missing a put or a get";
    if (*putL == *getL)
      return "@" + name.str() + " within one level";
    if ((*putL == Level::L3 && *getL == Level::L1) ||
        (*putL == Level::L1 && *getL == Level::L3))
      return "@" + name.str() + " between host and core directly";
    if (*putL == Level::L1 && *getL == Level::L1)
      return "@" + name.str() + " between cores";
  }

  // Memtile buffers: each filled by one get, drained by one put.
  llvm::MapVector<Operation *, L2Buf> bufs;
  for (Operation &op : m.segment.getBody().front()) {
    auto ci = dyn_cast<air::ChannelInterface>(op);
    if (!ci)
      continue;
    auto a = allocOf(ci.getMemref());
    if (!a)
      return std::string("memtile channel op not on an allocated buffer");
    L2Buf &b = bufs[a];
    b.alloc = a;
    if (auto g = dyn_cast<air::ChannelGetOp>(op)) {
      if (b.get || b.put)
        return std::string("memtile buffer filled twice or after its drain");
      if (!g.getMixedOffsets().empty() || !g.getMixedSizes().empty())
        return std::string("memtile get with an access pattern");
      b.get = g;
    } else {
      auto p = cast<air::ChannelPutOp>(op);
      if (!b.get || b.put)
        return std::string("memtile buffer drained twice or before its fill");
      b.put = p;
    }
  }
  for (auto &[_, b] : bufs) {
    if (b.put && !bdPattern(b.put))
      return std::string("memtile put pattern not constant");
    if (!b.get || !b.put)
      return std::string("memtile buffer without both a fill and a drain");
    auto t = cast<MemRefType>(b.alloc.getType());
    if (!t.hasStaticShape())
      return std::string("memtile buffer of dynamic shape");
    m.l2bufs.push_back(b);
  }
  return std::nullopt;
}

std::optional<std::string> Lowering::analyzeRings() {
  // Core-side channel ops, in program order, grouped by channel. A ring's ops
  // must all sit in one block, each on its own buffer.
  m.herd.getBody().walk([&](air::ChannelInterface op) {
    Ring &r = m.rings[op.getChanName()];
    r.channel = op.getChanName();
    r.fill = isa<air::ChannelGetOp>(op.getOperation());
    r.ops.push_back(op);
  });
  for (auto &[name, r] : m.rings) {
    Block *blk = r.ops.front()->getBlock();
    for (auto op : r.ops) {
      if (op->getBlock() != blk)
        return "@" + name.str() + " core ops in different blocks";
      if (r.fill != isa<air::ChannelGetOp>(op.getOperation()))
        return "@" + name.str() + " both put and get in a core";
      if (r.fill &&
          (!op.getMixedOffsets().empty() || !op.getMixedSizes().empty()))
        return "@" + name.str() + " core-side fill with an access pattern";
      auto a = allocOf(op.getMemref());
      if (!a || !a->getParentOfType<air::HerdOp>())
        return "@" + name.str() + " core buffer not allocated in the herd";
      if (llvm::is_contained(r.bufs, a))
        return "@" + name.str() + " one buffer twice in a ring";
      r.bufs.push_back(a);
    }
    if (!r.fill) {
      if (!bdPattern(r.ops.front(), herdIds()))
        return "@" + name.str() + " core-side put pattern not constant";
      // A drained buffer: one put, allocated in the put's block.
      if (r.ops.size() != 1)
        return "@" + name.str() + " several core puts";
      Operation *allocExec = r.bufs.front()->getParentOp();
      if (allocExec->getBlock() != blk ||
          !allocExec->isBeforeInBlock(r.ops.front()))
        return "@" + name.str() + " drained buffer allocated elsewhere";
    }
  }
  // A buffer may belong to one ring only.
  llvm::SmallPtrSet<Operation *, 8> seen;
  for (auto &[_, r] : m.rings)
    for (auto a : r.bufs)
      if (!seen.insert(a).second)
        return std::string("core buffer in two rings");
  return std::nullopt;
}

std::optional<std::string> Lowering::analyzeShim() {
  llvm::SmallPtrSet<Value, 8> ivs;
  for (Value iv : m.launch.getIds())
    ivs.insert(iv);
  unsigned order = 0;
  WalkResult w = m.launch.getBody().walk([&](air::ChannelInterface op)
                                             -> WalkResult {
    if (levelOf(op) != Level::L3)
      return WalkResult::advance();
    ShimTask t;
    t.channel = op.getChanName();
    t.isPut = isa<air::ChannelPutOp>(op.getOperation());
    t.programOrder = order++;
    auto arg = dyn_cast<BlockArgument>(op.getMemref());
    if (!arg || arg.getOwner() != &m.launch.getBody().front())
      return WalkResult::interrupt();
    // Launch block arguments: ids, sizes, then kernel operands.
    unsigned nIds = m.launch.getIds().size();
    unsigned k = arg.getArgNumber() - 2 * nIds;
    Value outerOperand = m.launch.getKernelOperands()[k];
    auto farg = dyn_cast<BlockArgument>(outerOperand);
    if (!farg || farg.getOwner() != &m.func.getBody().front())
      return WalkResult::interrupt();
    t.argIndex = farg.getArgNumber();
    auto mt = cast<MemRefType>(op.getMemref().getType());
    // Dimensions, outermost first: launch ids, enclosing loops, the pattern.
    SmallVector<scf::ForOp> loops;
    for (Operation *p = op->getParentOp(); p != m.launch; p = p->getParentOp())
      if (auto f = dyn_cast<scf::ForOp>(p))
        loops.insert(loops.begin(), f);
    llvm::SmallPtrSet<Value, 8> allIvs = ivs;
    for (auto f : loops)
      allIvs.insert(f.getInductionVar());
    SmallVector<int64_t> sizes, strides;
    SmallVector<OpFoldResult> offs = op.getMixedOffsets();
    if (offs.empty()) {
      sizes.assign(mt.getShape().begin(), mt.getShape().end());
      strides = *rowMajorStrides(mt);
    } else {
      for (OpFoldResult v : op.getMixedSizes()) {
        auto c = getConstantIntValue(v);
        if (!c)
          return WalkResult::interrupt();
        sizes.push_back(*c);
      }
      for (OpFoldResult v : op.getMixedStrides()) {
        auto c = getConstantIntValue(v);
        if (!c)
          return WalkResult::interrupt();
        strides.push_back(*c);
      }
    }
    Lin total;
    for (unsigned d = 0; d < offs.size(); ++d) {
      std::optional<Lin> l;
      if (auto c = getConstantIntValue(offs[d])) {
        l = Lin();
        l->base = *c;
      } else {
        l = linearize(cast<Value>(offs[d]), allIvs);
      }
      if (!l)
        return WalkResult::interrupt();
      total.base += l->base * strides[d];
      for (auto &[iv, c] : l->coef)
        total.coef[iv] += c * strides[d];
    }
    SmallVector<Dim> dims;
    // Launch ids, the first outermost. Strides per unit step of the id.
    SmallVector<bool> isLaunch;
    for (auto [i, iv] : llvm::enumerate(m.launch.getIds())) {
      dims.push_back({m.launchSizes[i], total.coef.lookup(iv)});
      isLaunch.push_back(true);
    }
    for (auto f : loops) {
      int64_t lb = *constIndex(f.getLowerBound());
      int64_t ub = *constIndex(f.getUpperBound());
      int64_t st = *constIndex(f.getStep());
      int64_t c = total.coef.lookup(f.getInductionVar());
      total.base += c * lb;
      dims.push_back({ub > lb ? (ub - lb + st - 1) / st : 0, c * st});
      isLaunch.push_back(false);
    }
    for (unsigned d = 0; d < sizes.size(); ++d) {
      dims.push_back({sizes[d], strides[d]});
      isLaunch.push_back(false);
    }
    t.offset = total.base;
    // Split: the innermost three non-unit dims go in the BD; outside them,
    // stride-0 dims repeat the BD, the innermost nonzero one iterates it, and
    // any other one makes separate tasks.
    SmallVector<Dim> all;
    SmallVector<int> launchPos; // for each dim in `all`, its launch id or -1
    {
      int li = 0;
      for (unsigned d = 0; d < dims.size(); ++d) {
        int pos = isLaunch[d] ? li++ : -1;
        if (dims[d].size == 1)
          continue;
        all.push_back(dims[d]);
        launchPos.push_back(pos);
      }
    }
    // Merge contiguous runs among the inner dims only (launch-side positions
    // are needed for ordering, so dims outside the BD are kept as they are).
    unsigned nIn = std::min<unsigned>(3, all.size());
    // Pull further dims into the BD while they merge with its outermost.
    SmallVector<Dim> bd(all.end() - nIn, all.end());
    unsigned outerEnd = all.size() - nIn;
    bd = simplify(bd);
    while (outerEnd > 0 && bd.size() < 3) {
      bd.insert(bd.begin(), all[outerEnd - 1]);
      --outerEnd;
      bd = simplify(bd);
    }
    while (outerEnd > 0) {
      Dim o = all[outerEnd - 1];
      if (o.stride != bd.front().stride * bd.front().size)
        break;
      bd.front().size *= o.size;
      --outerEnd;
    }
    if (bd.empty())
      bd.push_back({1, 1});
    SmallVector<Dim> outer(all.begin(), all.begin() + outerEnd);
    SmallVector<int> outerLaunch(launchPos.begin(),
                                 launchPos.begin() + outerEnd);
    // Runs of one task: an iterated dim innermost, repeats outside it.
    unsigned split = outer.size();
    std::optional<Dim> iter;
    int64_t runs = 1;
    if (split > 0 && outer[split - 1].stride != 0) {
      iter = outer[split - 1];
      runs *= iter->size;
      --split;
    }
    while (split > 0 && outer[split - 1].stride == 0) {
      runs *= outer[split - 1].size;
      --split;
    }
    // Each remaining dim is its own task index.
    SmallVector<int64_t> idx(split, 0);
    SmallVector<int64_t> launchStride(m.launchSizes.size(), 1);
    for (int i = (int)m.launchSizes.size() - 2; i >= 0; --i)
      launchStride[i] = launchStride[i + 1] * m.launchSizes[i + 1];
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
    return WalkResult::advance();
  });
  if (w.wasInterrupted())
    return std::string("host transfer not foldable");
  for (ShimTask &t : m.tasks) {
    if (t.bdDims.size() > 3 || t.repeat > 255 ||
        (t.iteration && t.iteration->size > 64))
      return std::string("host transfer exceeds BD limits");
    for (Dim d : t.bdDims)
      if (d.size > 1023 && &d != &t.bdDims.back())
        return std::string("host transfer exceeds BD limits");
  }
  std::stable_sort(m.tasks.begin(), m.tasks.end(),
                   [](const ShimTask &a, const ShimTask &b) {
                     return a.firstIteration < b.firstIteration;
                   });
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// Emission
// ---------------------------------------------------------------------------

struct DmaChain {
  AIE::DMAChannelDir dir;
  int channel;
  // Each BD: acquire lock, buffer, dims, release lock.
  struct Bd {
    Value acq, buf, rel;
    int64_t offset, len;
    SmallVector<Dim> dims;
  };
  SmallVector<Bd> bds;
};

static void emitChains(OpBuilder &b, Location loc, Region &region,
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
    AIE::DMAStartOp::create(b, loc, ch.dir, ch.channel, 0, 0, false,
                            bdBlocks.front(), next);
    for (unsigned i = 0; i < ch.bds.size(); ++i) {
      const DmaChain::Bd &bd = ch.bds[i];
      b.setInsertionPointToEnd(bdBlocks[i]);
      AIE::UseLockOp::create(b, loc, bd.acq,
                             AIE::LockAction::AcquireGreaterEqual, 1);
      if (bd.dims.empty()) {
        AIE::DMABDOp::create(b, loc, bd.buf, bd.offset, bd.len);
      } else {
        SmallVector<AIE::BDDimLayoutAttr> dl;
        for (Dim d : bd.dims)
          dl.push_back(
              AIE::BDDimLayoutAttr::get(b.getContext(), d.size, d.stride));
        AIE::DMABDOp::create(
            b, loc, bd.buf, bd.offset, bd.len,
            AIE::BDDimLayoutArrayAttr::get(b.getContext(), dl));
      }
      AIE::UseLockOp::create(b, loc, bd.rel, AIE::LockAction::Release, 1);
      AIE::NextBDOp::create(b, loc, bdBlocks[(i + 1) % bdBlocks.size()]);
    }
    startBlk = next;
  }
}

void Lowering::emit() {
  MLIRContext *ctx = module.getContext();
  Location loc = m.segment.getLoc();
  OpBuilder b(ctx);
  b.setInsertionPointToEnd(module.getBody());
  StringAttr segName = m.segment.getSymNameAttr();
  if (!segName)
    segName = b.getStringAttr("segment_0");
  auto dev = AIE::DeviceOp::create(b, loc, AIE::AIEDeviceAttr::get(ctx, device),
                                   segName, nullptr);
  dev.getRegion().emplaceBlock();
  b.setInsertionPointToStart(&dev.getRegion().front());
  auto idx = b.getIndexType();
  auto tile = [&](int col, int row) {
    return AIE::TileOp::create(b, loc, idx, b.getI32IntegerAttr(col),
                               b.getI32IntegerAttr(row));
  };
  int col = m.herdCol;
  auto shimT = tile(col, 0);
  auto memT = tile(col, 1);
  auto coreT = tile(col, m.herdRow);
  llvm::DenseMap<Operation *, int> nextLock;
  auto lock = [&](AIE::TileOp t, int init) -> Value {
    int id = nextLock[t]++;
    return AIE::LockOp::create(b, loc, t, b.getI32IntegerAttr(id),
                               b.getI32IntegerAttr(init), StringAttr());
  };
  int bufCount = 0;
  auto buffer = [&](AIE::TileOp t, MemRefType ty) -> Value {
    return AIE::BufferOp::create(
        b, loc, ty, t, b.getStringAttr("buf" + std::to_string(bufCount++)));
  };

  // Endpoint DMA channels: one per channel per tile and direction.
  struct Port {
    AIE::TileOp tile;
    int ch;
  };
  llvm::StringMap<Port> srcPort, dstPort;
  llvm::DenseMap<Operation *, int> nextMM2S, nextS2MM;
  auto port = [&](AIE::TileOp t, bool mm2s) {
    return mm2s ? nextMM2S[t]++ : nextS2MM[t]++;
  };

  // Memtile buffers and their chains.
  llvm::DenseMap<Operation *, Value> l2Buf;
  struct L2Locks {
    Value prod, cons;
  };
  llvm::DenseMap<Operation *, L2Locks> l2Locks;
  for (L2Buf &lb : m.l2bufs) {
    auto ty = cast<MemRefType>(lb.alloc.getType());
    l2Buf[lb.alloc] = buffer(memT, ty);
    l2Locks[lb.alloc] = {lock(memT, 1), lock(memT, 0)};
  }
  llvm::MapVector<StringRef, DmaChain> memChains;
  for (L2Buf &lb : m.l2bufs) {
    auto ty = cast<MemRefType>(lb.alloc.getType());
    L2Locks lk = l2Locks[lb.alloc];
    // Fill (S2MM).
    {
      StringRef c = lb.get.getChanName();
      auto it = memChains.find(c);
      if (it == memChains.end()) {
        int ch = port(memT, false);
        dstPort[c] = {memT, ch};
        it = memChains.insert({c, DmaChain{AIE::DMAChannelDir::S2MM, ch, {}}})
                 .first;
      }
      it->second.bds.push_back(
          {lk.prod, l2Buf[lb.alloc], lk.cons, 0, ty.getNumElements(), {}});
    }
    // Drain (MM2S).
    {
      StringRef c = lb.put.getChanName();
      auto it = memChains.find(c);
      if (it == memChains.end()) {
        int ch = port(memT, true);
        srcPort[c] = {memT, ch};
        it = memChains.insert({c, DmaChain{AIE::DMAChannelDir::MM2S, ch, {}}})
                 .first;
      }
      auto pat = *bdPattern(lb.put);
      int64_t len = 1;
      for (Dim d : pat.second)
        len *= d.size;
      if (pat.second.empty())
        len = ty.getNumElements();
      it->second.bds.push_back({lk.cons, l2Buf[lb.alloc], lk.prod, pat.first,
                                len, simplify(pat.second)});
    }
  }

  // Core buffers, rings and their chains.
  llvm::DenseMap<Operation *, Value> l1Buf;
  struct RingLocks {
    Value prod, cons;
  };
  llvm::StringMap<RingLocks> ringLocks;
  SmallVector<DmaChain> coreChains;
  m.herd.getBody().walk([&](memref::AllocOp a) {
    if (!l1Buf.count(a))
      l1Buf[a] = buffer(coreT, cast<MemRefType>(a.getType()));
  });
  for (auto &[name, r] : m.rings) {
    int n = r.bufs.size();
    RingLocks lk{lock(coreT, n), lock(coreT, 0)};
    ringLocks[name] = lk;
    int ch = port(coreT, !r.fill);
    (r.fill ? dstPort : srcPort)[name] = {coreT, ch};
    DmaChain c{
        r.fill ? AIE::DMAChannelDir::S2MM : AIE::DMAChannelDir::MM2S, ch, {}};
    for (unsigned i = 0; i < r.bufs.size(); ++i) {
      auto ty = cast<MemRefType>(r.bufs[i].getType());
      if (r.fill) {
        c.bds.push_back(
            {lk.prod, l1Buf[r.bufs[i]], lk.cons, 0, ty.getNumElements(), {}});
      } else {
        auto pat = *bdPattern(r.ops[i], herdIds());
        int64_t len = 1;
        for (Dim d : pat.second)
          len *= d.size;
        if (pat.second.empty())
          len = ty.getNumElements();
        c.bds.push_back({lk.cons, l1Buf[r.bufs[i]], lk.prod, pat.first, len,
                         simplify(pat.second)});
      }
    }
    coreChains.push_back(std::move(c));
  }

  // Shim channels.
  llvm::StringMap<std::string> shimAlloc;
  for (ShimTask &t : m.tasks) {
    if (shimAlloc.count(t.channel))
      continue;
    int ch = port(shimT, t.isPut);
    (t.isPut ? srcPort : dstPort)[t.channel] = {shimT, ch};
    std::string sym = ("air_" + t.channel).str();
    shimAlloc[t.channel] = sym;
    AIE::ShimDMAAllocationOp::create(
        b, loc, b.getStringAttr(sym), shimT,
        AIE::DMAChannelDirAttr::get(ctx, t.isPut ? AIE::DMAChannelDir::MM2S
                                                 : AIE::DMAChannelDir::S2MM),
        b.getI64IntegerAttr(ch), b.getBoolAttr(false), nullptr, nullptr);
  }

  // Flows.
  for (auto &[name, _] : m.channels) {
    Port s = srcPort.lookup(name), d = dstPort.lookup(name);
    AIE::FlowOp::create(b, loc, s.tile, AIE::WireBundle::DMA, s.ch, d.tile,
                        AIE::WireBundle::DMA, d.ch);
  }

  // DMA programs.
  {
    SmallVector<DmaChain> mc;
    for (auto &[_, c] : memChains)
      mc.push_back(c);
    auto memDma = AIE::MemTileDMAOp::create(b, loc, idx, memT);
    OpBuilder::InsertionGuard g(b);
    emitChains(b, loc, memDma.getRegion(), mc);
  }
  {
    auto mem = AIE::MemOp::create(b, loc, idx, coreT);
    OpBuilder::InsertionGuard g(b);
    emitChains(b, loc, mem.getRegion(), coreChains);
  }

  // The core: the herd body without tokens, run forever.
  {
    auto core = AIE::CoreOp::create(b, loc, coreT);
    OpBuilder::InsertionGuard g(b);
    Block *entry = b.createBlock(&core.getBody());
    Block *body = b.createBlock(&core.getBody());
    b.setInsertionPointToEnd(entry);
    cf::BranchOp::create(b, loc, body);
    b.setInsertionPointToEnd(body);
    IRMapping map;
    Block &hb = m.herd.getBody().front();
    for (Value id : m.herd.getIds())
      map.map(id, arith::ConstantIndexOp::create(b, loc, 0));
    for (Value s : m.herd.getSize())
      map.map(s, arith::ConstantIndexOp::create(b, loc, 1));
    // Values from outside the herd: constants only (checked by the clone).
    llvm::DenseMap<Operation *, StringRef> ringOf; // channel op -> ring
    llvm::DenseMap<Operation *, Operation *> putOfAlloc;
    for (auto &[name, r] : m.rings) {
      for (auto op : r.ops)
        ringOf[op] = name;
      if (!r.fill)
        putOfAlloc[r.bufs.front()] = r.ops.front();
    }
    // Views of each core buffer, for last uses.
    auto viewsOf = [&](Value root) {
      SmallVector<Value> vs{root};
      for (unsigned i = 0; i < vs.size(); ++i)
        for (Operation *u : vs[i].getUsers())
          if (isa<ViewLikeOpInterface>(u))
            for (Value r : u->getResults())
              vs.push_back(r);
      return vs;
    };
    std::function<void(Block &, Block *)> cloneBlock;
    cloneBlock = [&](Block &src, Block *dst) {
      // Releases due after each op of `src`: the last top-level op of the
      // block using the slot a get filled.
      llvm::DenseMap<Operation *, SmallVector<Value>> releasesAfter;
      for (Operation &op : src) {
        auto get = dyn_cast<air::ChannelGetOp>(op);
        if (!get || !ringOf.count(get))
          continue;
        Value root = get.getMemref();
        SmallVector<Value> vs = viewsOf(root);
        llvm::SmallPtrSet<Value, 8> vset(vs.begin(), vs.end());
        Operation *last = &op;
        for (Operation *o = op.getNextNode(); o; o = o->getNextNode()) {
          bool uses = false;
          o->walk([&](Operation *in) {
            for (Value v : in->getOperands())
              if (vset.contains(v))
                uses = true;
          });
          // Deallocs do not use the contents.
          if (uses && !isa<air::ExecuteOp>(o)) {
            last = o;
          } else if (uses) {
            bool onlyDealloc = true;
            for (Operation &in : cast<air::ExecuteOp>(o).getBody())
              if (!isa<memref::DeallocOp, air::ExecuteTerminatorOp>(in))
                onlyDealloc = false;
            if (!onlyDealloc)
              last = o;
          }
        }
        releasesAfter[last].push_back(ringLocks[ringOf[get]].prod);
      }
      OpBuilder::InsertionGuard g2(b);
      b.setInsertionPointToEnd(dst);
      for (Operation &op : src) {
        if (auto e = dyn_cast<air::ExecuteOp>(op)) {
          Block &eb = e.getBody();
          for (Operation &in : eb.without_terminator()) {
            if (auto a = dyn_cast<memref::AllocOp>(in)) {
              map.map(a.getResult(), l1Buf[a]);
              if (Operation *put = putOfAlloc.lookup(a))
                AIE::UseLockOp::create(b, loc, ringLocks[ringOf[put]].prod,
                                       AIE::LockAction::AcquireGreaterEqual, 1);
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
        } else if (auto get = dyn_cast<air::ChannelGetOp>(op)) {
          AIE::UseLockOp::create(b, loc, ringLocks[ringOf[get]].cons,
                                 AIE::LockAction::AcquireGreaterEqual, 1);
        } else if (auto put = dyn_cast<air::ChannelPutOp>(op)) {
          AIE::UseLockOp::create(b, loc, ringLocks[ringOf[put]].cons,
                                 AIE::LockAction::Release, 1);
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
        } else if (auto y = dyn_cast<scf::YieldOp>(op)) {
          SmallVector<Value> vals;
          for (Value v : y.getOperands())
            if (!isa<air::AsyncTokenType>(v.getType()))
              vals.push_back(map.lookupOrDefault(v));
          scf::YieldOp::create(b, y.getLoc(), vals);
        } else if (isa<air::HerdTerminatorOp>(op)) {
        } else {
          b.clone(op, map);
        }
        if (auto it = releasesAfter.find(&op); it != releasesAfter.end())
          for (Value l : it->second)
            AIE::UseLockOp::create(b, loc, l, AIE::LockAction::Release, 1);
      }
    };
    // Constants defined above the herd and used in it.
    m.herd.getBody().walk([&](Operation *op) {
      for (Value v : op->getOperands())
        if (auto d = v.getDefiningOp())
          if (!m.herd->isAncestor(d) && !map.contains(v) &&
              isa<arith::ConstantOp>(d))
            map.map(v, b.clone(*d)->getResult(0));
    });
    cloneBlock(hb, body);
    b.setInsertionPointToEnd(body);
    cf::BranchOp::create(b, loc, body);
  }

  // Runtime sequence.
  {
    auto seq = AIE::RuntimeSequenceOp::create(
        b, loc, b.getStringAttr(m.func.getSymName()), nullptr, nullptr, nullptr,
        nullptr);
    OpBuilder::InsertionGuard g(b);
    Block *sb = b.createBlock(&seq.getBody());
    for (Type t : m.func.getArgumentTypes())
      sb->addArgument(t, loc);
    b.setInsertionPointToEnd(sb);
    constexpr unsigned queueDepth = 4;
    llvm::StringMap<std::deque<AIEX::DMAConfigureTaskForOp>> inFlight;
    SmallVector<AIEX::DMAConfigureTaskForOp> issued;
    for (ShimTask &t : m.tasks) {
      auto &q = inFlight[t.channel];
      if (q.size() == queueDepth) {
        auto oldest = q.front();
        q.pop_front();
        oldest.setIssueToken(true);
        AIEX::DMAAwaitTaskOp::create(b, loc, oldest.getResult());
        AIEX::DMAFreeTaskOp::create(b, loc, oldest.getResult());
      }
      auto task = AIEX::DMAConfigureTaskForOp::create(
          b, loc, b.getIndexType(),
          FlatSymbolRefAttr::get(ctx, shimAlloc[t.channel]), false,
          static_cast<uint32_t>(t.repeat), Value());
      {
        OpBuilder::InsertionGuard g3(b);
        Block *tb = b.createBlock(&task.getBody());
        b.setInsertionPointToEnd(tb);
        SmallVector<AIE::BDDimLayoutAttr> dl;
        int64_t len = 1;
        if (t.iteration)
          dl.push_back(AIE::BDDimLayoutAttr::get(ctx, t.iteration->size,
                                                 t.iteration->stride));
        for (Dim d : t.bdDims) {
          dl.push_back(AIE::BDDimLayoutAttr::get(ctx, d.size, d.stride));
          len *= d.size;
        }
        AIE::DMABDOp::create(b, loc, sb->getArgument(t.argIndex), t.offset, len,
                             AIE::BDDimLayoutArrayAttr::get(ctx, dl));
        AIE::EndOp::create(b, loc);
      }
      AIEX::DMAStartTaskOp::create(b, loc, task.getResult());
      q.push_back(task);
      issued.push_back(task);
    }
    // Drains finish before the sequence ends; every task is freed.
    for (ShimTask &t : m.tasks) {
      auto &q = inFlight[t.channel];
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
    AIE::EndOp::create(b, loc);
  }
  b.setInsertionPointToEnd(&dev.getRegion().front());
  AIE::EndOp::create(b, loc);

  // The AIR program is replaced by the device.
  m.func.erase();
  for (auto ch : llvm::make_early_inc_range(module.getOps<air::ChannelOp>()))
    ch.erase();
}

struct AIRToAIEDirectPass
    : public air::impl::AIRToAIEDirectBase<AIRToAIEDirectPass> {
  using AIRToAIEDirectBase::AIRToAIEDirectBase;
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<AIE::AIEDialect, AIEX::AIEXDialect, cf::ControlFlowDialect,
                    scf::SCFDialect, arith::ArithDialect>();
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto dev = AIE::symbolizeAIEDevice(clDevice);
    if (!dev) {
      module.emitError("unknown device ") << clDevice;
      return signalPassFailure();
    }
    Lowering l(module, *dev);
    if (auto reason = l.analyze()) {
      module->setAttr(kUnsupported,
                      StringAttr::get(module.getContext(), *reason));
      return;
    }
    l.emit();
  }
};

} // namespace

std::unique_ptr<Pass> xilinx::air::createAIRToAIEDirectPass() {
  return std::make_unique<AIRToAIEDirectPass>();
}
