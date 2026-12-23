//===- AIRL1BankPlacement.cpp -----------------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Places the L1 buffers of the cores that call kernels marked
// `air.spread_operands_across_banks` so that the buffers each call passes share
// as few memory banks as possible; see the pass description in Passes.td.
//
//===----------------------------------------------------------------------===//

#include "air/Conversion/AIRRtToNpuPass.h"

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/IR/AIETargetModel.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <cstdint>
#include <limits>

using namespace mlir;
using namespace xilinx;

namespace xilinx {

#define GEN_PASS_DECL_AIRL1BANKPLACEMENT
#define GEN_PASS_DEF_AIRL1BANKPLACEMENT
#include "air/Conversion/Passes.h.inc"

namespace {

constexpr StringLiteral spreadOperandsAcrossBanks =
    "air.spread_operands_across_banks";

// A tile with more hot buffers than this is left to aiecc: the search tries
// every order of them.
constexpr unsigned maxHot = 7;

// The aie.buffer a memref operand views, or null. `args` maps the block
// arguments of a function the core calls to the buffers it was passed.
AIE::BufferOp bufferOf(Value v,
                       const llvm::DenseMap<Value, AIE::BufferOp> &args) {
  while (true) {
    if (AIE::BufferOp buffer = args.lookup(v))
      return buffer;
    Operation *def = v.getDefiningOp();
    if (!def)
      return nullptr;
    if (auto buffer = dyn_cast<AIE::BufferOp>(def))
      return buffer;
    if (!isa<memref::SubViewOp, memref::ReinterpretCastOp, memref::CastOp,
             memref::CollapseShapeOp, memref::ExpandShapeOp, memref::ViewOp,
             memref::MemorySpaceCastOp>(def))
      return nullptr;
    v = def->getOperand(0);
  }
}

// The buffers each call to a marked kernel passes, from `body` and the
// functions it calls (air-to-aie outlines parts of a core into functions).
void collectCalls(AIE::DeviceOp device, AIE::TileOp tile, Region &body,
                  const llvm::DenseMap<Value, AIE::BufferOp> &args,
                  llvm::SetVector<Operation *> &hot,
                  SmallVectorImpl<SmallVector<Operation *>> &calls,
                  unsigned depth) {
  body.walk([&](func::CallOp call) {
    auto callee = device.lookupSymbol<func::FuncOp>(call.getCallee());
    if (!callee)
      return;
    if (!callee->hasAttr(spreadOperandsAcrossBanks)) {
      if (callee.isExternal() || depth == 0)
        return;
      llvm::DenseMap<Value, AIE::BufferOp> inner;
      for (auto [arg, operand] :
           llvm::zip(callee.getArguments(), call.getOperands()))
        if (AIE::BufferOp buffer = bufferOf(operand, args))
          inner[arg] = buffer;
      collectCalls(device, tile, callee.getBody(), inner, hot, calls,
                   depth - 1);
      return;
    }
    llvm::SetVector<Operation *> passed;
    for (Value operand : call.getOperands())
      if (AIE::BufferOp buffer = bufferOf(operand, args))
        if (buffer.getTile() == tile.getResult())
          passed.insert(buffer);
    if (passed.size() < 2)
      return;
    hot.insert(passed.begin(), passed.end());
    calls.emplace_back(passed.begin(), passed.end());
  });
}

// One tile's layout problem: the hot buffers (passed together to a marked
// kernel) in a search order, the pairs that must not share a bank, and the
// bank geometry.
struct Problem {
  SmallVector<int64_t> size;
  // Pairs of indices into size, each counted once per call passing both.
  SmallVector<std::pair<unsigned, unsigned>> pairs;
  int64_t bank = 0;
  int64_t align = 1; // of every buffer's address
  int64_t start = 0; // first byte after the stack, which aiecc puts at 0
  int64_t limit = 0; // bytes the hot buffers may end at

  // The bytes of [a, a + n) and [b, b + m) that share banks: per bank, the
  // smaller of the two's bytes in it.
  int64_t shared(int64_t a, int64_t n, int64_t b, int64_t m) const {
    int64_t total = 0;
    for (int64_t lo = 0; lo < limit; lo += bank) {
      int64_t x = std::min(a + n, lo + bank) - std::max(a, lo);
      int64_t y = std::min(b + m, lo + bank) - std::max(b, lo);
      if (x > 0 && y > 0)
        total += std::min(x, y);
    }
    return total;
  }
};

// Depth-first search over buffer orders, each buffer either packed or moved up
// to the next bank boundary: the least shared bytes, then the lowest end.
struct Search {
  const Problem &p;
  SmallVector<int64_t> at, best;
  SmallVector<bool> placed;
  int64_t bestCost = std::numeric_limits<int64_t>::max();
  int64_t bestEnd = std::numeric_limits<int64_t>::max();

  explicit Search(const Problem &p)
      : p(p), at(p.size.size(), -1), placed(p.size.size(), false) {}

  int64_t cost() const {
    int64_t c = 0;
    for (auto [x, y] : p.pairs)
      if (placed[x] && placed[y])
        c += p.shared(at[x], p.size[x], at[y], p.size[y]);
    return c;
  }

  void run(int64_t offset, unsigned done) {
    int64_t c = cost();
    if (c > bestCost)
      return;
    if (done == p.size.size()) {
      if (c < bestCost || offset < bestEnd) {
        bestCost = c;
        bestEnd = offset;
        best = at;
      }
      return;
    }
    int64_t packed = llvm::alignTo(offset, p.align);
    int64_t aligned = llvm::alignTo(offset, p.bank);
    SmallVector<int64_t, 2> starts = {packed};
    if (aligned != packed)
      starts.push_back(aligned);
    for (unsigned i = 0; i < p.size.size(); ++i) {
      if (placed[i])
        continue;
      for (int64_t a : starts) {
        if (a + p.size[i] > p.limit)
          continue;
        placed[i] = true;
        at[i] = a;
        run(a + p.size[i], done + 1);
        placed[i] = false;
        at[i] = -1;
      }
    }
  }
};

// Places the buffers of `tile`, the core of which is `core`. Returns whether
// it set addresses.
bool placeTile(AIE::DeviceOp device, AIE::TileOp tile, AIE::CoreOp core) {
  auto stack = core->getAttrOfType<IntegerAttr>("stack_size");
  if (!stack)
    return false;
  SmallVector<AIE::BufferOp> buffers;
  for (auto buffer : device.getOps<AIE::BufferOp>()) {
    if (buffer.getTile() != tile.getResult())
      continue;
    if (buffer.getAddress() || buffer.getMemBank())
      return false;
    buffers.push_back(buffer);
  }

  llvm::SetVector<Operation *> hot;
  SmallVector<SmallVector<Operation *>> calls;
  collectCalls(device, tile, core.getBody(), {}, hot, calls, /*depth=*/4);
  if (calls.empty() || hot.size() > maxHot)
    return false;

  const AIE::AIETargetModel &tm = device.getTargetModel();
  int64_t memory = tm.getLocalMemorySize();
  Problem p;
  p.bank = memory / tm.getNumBanks(tile.getCol(), tile.getRow());
  p.align = tm.getComputeTileMaxVectorAlignBits() / 8;
  p.start = llvm::alignTo(stack.getInt(), p.align);
  int64_t cold = 0;
  for (auto buffer : buffers)
    if (!hot.contains(buffer))
      cold += llvm::alignTo(buffer.getAllocationSize(), p.align);
  p.limit = memory - cold;
  for (Operation *op : hot)
    p.size.push_back(cast<AIE::BufferOp>(op).getAllocationSize());
  llvm::DenseMap<Operation *, unsigned> index;
  for (auto [i, op] : llvm::enumerate(hot))
    index[op] = i;
  for (auto &passed : calls)
    for (unsigned i = 0; i < passed.size(); ++i)
      for (unsigned j = i + 1; j < passed.size(); ++j)
        p.pairs.emplace_back(index[passed[i]], index[passed[j]]);

  Search search(p);
  search.run(p.start, 0);
  if (search.best.empty())
    return false;

  // The hot buffers where the search put them, the others packed after them;
  // what the objects linked into the core keep is placed by aiecc in the gaps.
  OpBuilder builder(device.getContext());
  int64_t end = search.bestEnd;
  for (auto buffer : buffers) {
    int64_t address;
    if (hot.contains(buffer)) {
      address = search.best[index[buffer]];
    } else {
      address = end = llvm::alignTo(end, p.align);
      end += buffer.getAllocationSize();
    }
    buffer.setAddressAttr(builder.getI32IntegerAttr(address));
  }
  return true;
}

struct AIRL1BankPlacementPass
    : public impl::AIRL1BankPlacementBase<AIRL1BankPlacementPass> {
  void runOnOperation() override {
    for (auto device : getOperation().getOps<AIE::DeviceOp>())
      for (auto core : device.getOps<AIE::CoreOp>())
        if (auto tile = core.getTile().getDefiningOp<AIE::TileOp>())
          placeTile(device, tile, core);
  }
};

} // namespace

namespace airrt {

std::unique_ptr<mlir::Pass> createAIRL1BankPlacementPass() {
  return std::make_unique<AIRL1BankPlacementPass>();
}

} // namespace airrt
} // namespace xilinx
