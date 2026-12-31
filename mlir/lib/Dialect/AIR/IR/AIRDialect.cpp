//===- AIRDialect.cpp -------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2019-2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "air/Dialect/AIR/AIRDialect.h"

#include "mlir/Analysis/AliasAnalysis/LocalAliasAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"

#include <iostream>
#include <limits>

using namespace mlir;

#include "air/Dialect/AIR/AIRDialect.cpp.inc"
#include "air/Dialect/AIR/AIREnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "air/Dialect/AIR/AIRAttrs.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "air/Dialect/AIR/AIRTypes.cpp.inc"

namespace xilinx {

void air::airDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "air/Dialect/AIR/AIRTypes.cpp.inc"
      >();
  addAttributes<
#define GET_ATTRDEF_LIST
#include "air/Dialect/AIR/AIRAttrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "air/Dialect/AIR/AIR.cpp.inc"
      >();
}

template <class T>
static LogicalResult canonicalizeHierarchyOpArgs(T op,
                                                 PatternRewriter &rewriter) {

  // make a list of new hierarchy operands
  SmallVector<Value> newOperands;
  SmallVector<int> newOperandsIdx;
  for (int i = 0, e = op.getNumKernelOperands(); i < e; i++) {
    auto arg = op.getKernelArgument(i);
    // don't include unused operands
    if (arg.getUsers().empty())
      continue;
    newOperands.push_back(op.getKernelOperand(i));
    newOperandsIdx.push_back(i);
  }

  // if the operands won't change, return
  if (newOperands.size() == op.getNumKernelOperands())
    return failure();

  IRMapping remap;
  auto newOp = T::create(rewriter, op.getLoc(), op.getAsyncDependencies(),
                         op.getSizeOperands(), newOperands,
                         op->getNumResults() > 0, op->getAttrs());

  rewriter.setInsertionPointToStart(&newOp.getBody().front());
  for (auto p : llvm::zip(op.getSize(), newOp.getSize()))
    remap.map(std::get<0>(p), std::get<1>(p));
  for (auto p : llvm::zip(op.getIds(), newOp.getIds()))
    remap.map(std::get<0>(p), std::get<1>(p));

  int newIdx = 0;
  for (int i : newOperandsIdx)
    remap.map(op.getKernelArgument(i), newOp.getKernelArgument(newIdx++));

  auto &ops = op.getBody().front().getOperations();
  for (auto oi = ops.begin(), oe = --ops.end(); oi != oe; ++oi)
    rewriter.clone(*oi, remap);

  rewriter.replaceOp(op, newOp->getResults());
  return success();
}

//===----------------------------------------------------------------------===//
// AsyncOpInterface
//===----------------------------------------------------------------------===//

void air::copyChannelSteeringAttrs(Operation *src, Operation *dst) {
  // Producer-side re-feed count (single-buffer count-free re-broadcast), read
  // by AIRToAIE's lock allocators.
  if (auto rc = src->getAttrOfType<IntegerAttr>(attrs::RefeedCount))
    dst->setAttr(attrs::RefeedCount, rc);
  // User-pinned packet routing ids, read by AIRToAIE's packet-flow creation.
  if (auto pids = src->getAttrOfType<ArrayAttr>(attrs::PacketIDs))
    dst->setAttr(attrs::PacketIDs, pids);
  // Kernel-writes-header marker. Copied verbatim;
  // SpecializeChannelBundlePattern narrows it to the offset-0 bearer per-flow
  // after this copy.
  if (auto kph = src->getAttr(attrs::KeepPktHeader))
    dst->setAttr(attrs::KeepPktHeader, kph);
  // Shim DMA channel pin, read by AIRToAIE's shim allocator. A per-index list
  // is narrowed to the one entry by SpecializeChannelBundlePattern.
  if (auto pin = src->getAttr(attrs::ShimDmaChannel))
    dst->setAttr(attrs::ShimDmaChannel, pin);
  // The pairing with the air.channel.issue that patches and starts the op.
  if (auto issue = src->getAttr("air.device_issue"))
    dst->setAttr("air.device_issue", issue);
  // A transfer of a host chain: the issue that gives its BD its length.
  if (auto chain = src->getAttr("air.host_chain"))
    dst->setAttr("air.host_chain", chain);
  // A host-chain transfer whose issue also sets a run-time offset.
  if (auto off = src->getAttr("air.host_chain_offset"))
    dst->setAttr("air.host_chain_offset", off);
  // The stream port an npu_core_stream channel is pinned to.
  if (auto port = src->getAttr("core_port"))
    dst->setAttr("core_port", port);
}

void air::addAsyncDependency(Operation *op, Value token) {
  addAsyncDependencies(op, token);
}

void air::addAsyncDependencies(Operation *op, ValueRange tokens) {
  if (tokens.empty())
    return;
  // Each token goes first, as addAsyncDependency would put it.
  op->insertOperands(0, llvm::to_vector(llvm::reverse(tokens)));
  if (!op->template hasTrait<OpTrait::AttrSizedOperandSegments>())
    return;
  auto attrName =
      OpTrait::AttrSizedOperandSegments<void>::getOperandSegmentSizeAttr();
  auto sizeAttr = op->template getAttrOfType<DenseI32ArrayAttr>(attrName);
  if (!sizeAttr)
    return; // Async dependencies is the only variadic operand.
  SmallVector<int32_t, 8> sizes;
  for (auto size : sizeAttr.asArrayRef())
    sizes.push_back(size);
  sizes.front() += tokens.size();
  op->setAttr(attrName, Builder(op->getContext()).getDenseI32ArrayAttr(sizes));
}

void air::eraseAsyncDependency(Operation *op, unsigned index) {
  eraseAsyncDependencies(op, index, 1);
}

void air::eraseAsyncDependencies(Operation *op, unsigned index,
                                 unsigned count) {
  if (!count)
    return;
  if (index + count > op->getNumOperands())
    llvm::reportFatalInternalError(
        "eraseAsyncDependencies: operand index out of range");
  op->eraseOperands(index, count);
  if (!op->template hasTrait<OpTrait::AttrSizedOperandSegments>())
    return;
  auto attrName =
      OpTrait::AttrSizedOperandSegments<void>::getOperandSegmentSizeAttr();
  auto sizeAttr = op->template getAttrOfType<DenseI32ArrayAttr>(attrName);
  if (!sizeAttr)
    return; // Async dependencies is the only variadic operand.
  SmallVector<int32_t, 8> sizes;
  for (auto size : sizeAttr.asArrayRef())
    sizes.push_back(size);
  sizes.front() -= count;
  op->setAttr(attrName, Builder(op->getContext()).getDenseI32ArrayAttr(sizes));
}

void air::walkAsyncTokenConsumers(Operation *root,
                                  llvm::SetVector<Operation *> &consumers) {
  // `expanded` dedupes tokens; this is what bounds the worklist.
  llvm::SmallPtrSet<Value, 16> expanded;
  SmallVector<Value> tokenWorklist;
  auto enqueue = [&](Value v) {
    if (!v || !isa<air::AsyncTokenType>(v.getType()))
      return;
    if (expanded.insert(v).second)
      tokenWorklist.push_back(v);
  };
  for (Value res : root->getResults())
    enqueue(res);
  while (!tokenWorklist.empty()) {
    Value tok = tokenWorklist.pop_back_val();
    for (OpOperand &use : tok.getUses()) {
      Operation *user = use.getOwner();
      consumers.insert(user);
      for (Value res : user->getResults())
        enqueue(res);
      if (auto loop = dyn_cast<LoopLikeOpInterface>(user))
        if (BlockArgument iterArg = loop.getTiedLoopRegionIterArg(&use))
          enqueue(iterArg);
    }
  }
}

static ParseResult parseAsyncDependencies(
    OpAsmParser &parser, Type &asyncTokenType,
    SmallVectorImpl<OpAsmParser::UnresolvedOperand> &asyncDependencies) {
  auto loc = parser.getCurrentLocation();
  if (succeeded(parser.parseOptionalKeyword("async"))) {
    if (parser.getNumResults() == 0)
      return parser.emitError(loc, "needs to be named when marked 'async'");
    asyncTokenType = parser.getBuilder().getType<air::AsyncTokenType>();
  }
  return parser.parseOperandList(asyncDependencies,
                                 OpAsmParser::Delimiter::OptionalSquare);
}

static void printAsyncDependencies(OpAsmPrinter &printer, Operation *op,
                                   Type asyncTokenType,
                                   OperandRange asyncDependenciesUnsorted) {

  if (asyncTokenType)
    printer << "async ";
  if (asyncDependenciesUnsorted.empty())
    return;

  // The values can be sorted by their order in a basic block, but only if they
  // all have defining ops in the same basic block. We go through all the
  // values, and check that they have defining ops in the same block.
  bool canSort = [&]() {
    auto v0 = asyncDependenciesUnsorted[0];
    if (!v0.getDefiningOp())
      return false;
    auto block = v0.getDefiningOp()->getBlock();
    for (auto v : asyncDependenciesUnsorted) {
      auto op = v.getDefiningOp();
      if (!op)
        return false;
      auto b = op->getBlock();
      if (b != block)
        return false;
    }
    return true;
  }();

  printer << "[";

  if (!canSort) {
    llvm::interleaveComma(asyncDependenciesUnsorted, printer);
  } else {
    SmallVector<std::pair<Operation *, Value>> asyncDependencies;
    for (Value v : asyncDependenciesUnsorted)
      asyncDependencies.push_back({v.getDefiningOp(), v});
    llvm::sort(asyncDependencies, [&](auto &a, auto &b) {
      return a.first->isBeforeInBlock(b.first);
    });
    llvm::interleaveComma(llvm::make_second_range(asyncDependencies), printer);
  }
  printer << "] ";
}

template <class OpT>
static LogicalResult CanonicalizeAsyncOpDeps(OpT op,
                                             PatternRewriter &rewriter) {
  // Fallback for the AIR-domain assumption that distinct top-level memref
  // SSA values address distinct storage; upstream alias analysis cannot
  // make that claim because MLIR has no noalias on func args. Aliasing
  // here gates dead-edge removal, so over-approximation only suppresses
  // an optimization (#1559).
  auto getRoot = [](Value v) -> Value {
    while (true) {
      if (auto view = v.getDefiningOp<ViewLikeOpInterface>()) {
        v = view.getViewSource();
        continue;
      }
      if (auto barg = dyn_cast<BlockArgument>(v)) {
        Operation *parent = barg.getOwner()->getParentOp();
        if (auto h = dyn_cast_if_present<air::HierarchyInterface>(parent)) {
          if (Value outer = h.getTiedKernelOperand(barg)) {
            v = outer;
            continue;
          }
        }
        if (auto loop = dyn_cast_if_present<LoopLikeOpInterface>(parent)) {
          if (OpOperand *init = loop.getTiedLoopInit(barg)) {
            v = init->get();
            continue;
          }
        }
      }
      return v;
    }
  };
  mlir::LocalAliasAnalysis aliasAnalysis;
  auto mayAlias = [&aliasAnalysis, &getRoot](Value a, Value b) {
    if (aliasAnalysis.alias(a, b).isNo())
      return false;
    return getRoot(a) == getRoot(b);
  };
  auto getAllReadAccess = [](Operation *op) {
    SmallVector<Value> operands;
    if (auto linalgop = dyn_cast_if_present<linalg::LinalgOp>(op)) {
      for (auto oper : linalgop.getDpsInputs())
        operands.push_back(oper);
    } else if (auto memref_copy = dyn_cast_if_present<memref::CopyOp>(op)) {
      operands.push_back(memref_copy.getSource());
    } else if (auto memcpy =
                   mlir::dyn_cast_if_present<xilinx::air::MemcpyInterface>(
                       op)) {
      if (memcpy.getSrcMemref())
        operands.push_back(memcpy.getSrcMemref());
    } else { // If unknown op, then assume all operands are read.
      for (auto oper : op->getOperands()) {
        if (!isa<MemRefType>(oper.getType()))
          continue;
        operands.push_back(oper);
      }
    }
    return operands;
  };
  auto getAllWriteAccess = [](Operation *op) {
    SmallVector<Value> operands;
    if (auto linalgop = dyn_cast_if_present<linalg::LinalgOp>(op)) {
      for (auto oper :
           llvm::concat<Value>(linalgop.getDpsInits(), linalgop->getResults()))
        operands.push_back(oper);
    } else if (auto memref_copy = dyn_cast_if_present<memref::CopyOp>(op)) {
      operands.push_back(memref_copy.getTarget());
    } else if (auto memcpy =
                   mlir::dyn_cast_if_present<xilinx::air::MemcpyInterface>(
                       op)) {
      if (memcpy.getDstMemref())
        operands.push_back(memcpy.getDstMemref());
    } else {
      // Operands only — results are fresh SSA values, not writes through
      // pre-existing storage. Body writes are picked up by the region walk
      // in getAllMemrefsAccessedByOp.
      for (auto oper : op->getOperands()) {
        if (isa<MemRefType>(oper.getType()))
          operands.push_back(oper);
      }
    }
    return operands;
  };
  // The memrefs `o` reads and writes, in its regions too. `consumers`, `o`'s
  // transitive async-token consumers, add theirs (required for sync
  // primitives, #1559); the source side passes none, or the source inherits
  // its own sink's accesses.
  auto getAllMemrefsAccessedByOp = [&getAllReadAccess, &getAllWriteAccess](
                                       Operation *o,
                                       ArrayRef<Operation *> consumers,
                                       llvm::SetVector<Value> &reads,
                                       llvm::SetVector<Value> &writes) {
    SmallVector<Region *> regions;
    for (Operation *x :
         llvm::concat<Operation *const>(ArrayRef<Operation *>(o), consumers)) {
      reads.insert_range(getAllReadAccess(x));
      writes.insert_range(getAllWriteAccess(x));
      for (auto &region : x->getRegions())
        regions.push_back(&region);
    }
    llvm::DenseMap<Operation *,
                   std::pair<SmallVector<Value>, SmallVector<Value>>>
        accessesOf;
    for (auto region : regions) {
      visitUsedValuesDefinedAbove(*region, [&](OpOperand *use) {
        Operation *owner = use->getOwner();
        auto [it, fresh] = accessesOf.try_emplace(owner);
        if (fresh)
          it->second = {getAllReadAccess(owner), getAllWriteAccess(owner)};
        if (llvm::is_contained(it->second.first, use->get()))
          reads.insert(use->get());
        if (llvm::is_contained(it->second.second, use->get()))
          writes.insert(use->get());
      });
    }
  };
  auto getAllSymbolRefAccess = [](Operation *o) {
    SmallVector<SymbolRefAttr> result;
    for (NamedAttribute attr : o->getAttrs()) {
      // Skip attributes that define a symbol name
      if (attr.getName() == "sym_name")
        continue;
      if (auto symRef = dyn_cast_if_present<SymbolRefAttr>(attr.getValue())) {
        result.push_back(symRef);
      }
      // Also check for ArrayAttr containing SymbolRefAttrs
      else if (auto arrayAttr =
                   dyn_cast_if_present<ArrayAttr>(attr.getValue())) {
        for (Attribute elem : arrayAttr) {
          if (auto symRef = dyn_cast_if_present<SymbolRefAttr>(elem)) {
            result.push_back(symRef);
          }
        }
      }
    }
    return result;
  };
  auto collectAllSymbolRefAttrsInRegion = [](Region &region) {
    SmallVector<SymbolRefAttr> result;
    region.walk([&](Operation *op) {
      for (NamedAttribute attr : op->getAttrs()) {
        Attribute value = attr.getValue();
        // Direct SymbolRefAttr
        if (auto sym = llvm::dyn_cast_if_present<SymbolRefAttr>(value))
          result.push_back(sym);
        // Array of SymbolRefAttr
        else if (auto arr = llvm::dyn_cast_if_present<ArrayAttr>(value)) {
          for (Attribute elem : arr) {
            if (auto sym = llvm::dyn_cast_if_present<SymbolRefAttr>(elem))
              result.push_back(sym);
          }
        }
      }
    });
    return result;
  };
  auto getSymbolRefsUsedByOp =
      [getAllSymbolRefAccess, collectAllSymbolRefAttrsInRegion](Operation *o) {
        llvm::SetVector<SymbolRefAttr> result;
        auto opSymbolRefAccesses = getAllSymbolRefAccess(o);
        result.insert(opSymbolRefAccesses.begin(), opSymbolRefAccesses.end());
        if (isa<air::AsyncOpInterface>(o))
          return result;
        // If op isn't an air.async op, then collect symref uses in its regions.
        SmallVector<Region *> regions;
        for (auto &region : o->getRegions())
          regions.push_back(&region);
        for (auto region : regions) {
          auto symRefsInRegion = collectAllSymbolRefAttrsInRegion(*region);
          result.insert(symRefsInRegion.begin(), symRefsInRegion.end());
        }
        return result;
      };
  // Nothing to drop or flatten.
  if (op.getAsyncDependencies().empty())
    return failure();
  // The sink's transitive async-token consumers, found one token at a time.
  llvm::SetVector<Operation *> sinkConsumers;
  llvm::SmallPtrSet<Value, 16> expandedTokens;
  SmallVector<Value> tokenWorklist;
  auto enqueueToken = [&](Value v) {
    if (v && isa<air::AsyncTokenType>(v.getType()) &&
        expandedTokens.insert(v).second)
      tokenWorklist.push_back(v);
  };
  bool walkStarted = false;
  auto findMoreConsumers = [&]() {
    if (!walkStarted) {
      walkStarted = true;
      if (isa<air::AsyncOpInterface>(op.getOperation()))
        for (Value res : op->getResults())
          enqueueToken(res);
    }
    if (tokenWorklist.empty())
      return false;
    Value tok = tokenWorklist.pop_back_val();
    for (OpOperand &use : tok.getUses()) {
      Operation *user = use.getOwner();
      sinkConsumers.insert(user);
      for (Value res : user->getResults())
        enqueueToken(res);
      if (auto loop = dyn_cast<LoopLikeOpInterface>(user))
        if (BlockArgument iterArg = loop.getTiedLoopRegionIterArg(&use))
          enqueueToken(iterArg);
    }
    return true;
  };
  // What the sink and its consumers access (the consumers matter for sync
  // primitives), gathered only as far as a question needs: each question asks
  // whether some access exists, which later finds cannot undo.
  llvm::SetVector<Value> sinkReads, sinkWrites;
  size_t sinkOpsAdded = 0;
  llvm::DenseMap<Operation *, std::pair<SmallVector<Value>, SmallVector<Value>>>
      sinkAccessesOf;
  auto extendSink = [&]() {
    Operation *x = nullptr;
    if (sinkOpsAdded == 0) {
      x = op.getOperation();
    } else {
      while (sinkConsumers.size() < sinkOpsAdded && findMoreConsumers())
        ;
      if (sinkConsumers.size() < sinkOpsAdded)
        return false;
      x = sinkConsumers[sinkOpsAdded - 1];
    }
    ++sinkOpsAdded;
    sinkReads.insert_range(getAllReadAccess(x));
    sinkWrites.insert_range(getAllWriteAccess(x));
    for (Region &region : x->getRegions())
      visitUsedValuesDefinedAbove(region, [&](OpOperand *use) {
        Operation *owner = use->getOwner();
        auto [it, fresh] = sinkAccessesOf.try_emplace(owner);
        if (fresh)
          it->second = {getAllReadAccess(owner), getAllWriteAccess(owner)};
        if (llvm::is_contained(it->second.first, use->get()))
          sinkReads.insert(use->get());
        if (llvm::is_contained(it->second.second, use->get()))
          sinkWrites.insert(use->get());
      });
    return true;
  };
  auto sinkTouchesMemref = [&]() {
    while (sinkReads.empty() && sinkWrites.empty())
      if (!extendSink())
        return false;
    return true;
  };
  // Whether `reads` or `writes` conflict (RAW, WAR or WAW) with the sink.
  auto conflictsWithSink = [&](const llvm::SetVector<Value> &reads,
                               const llvm::SetVector<Value> &writes) {
    size_t checkedReads = 0, checkedWrites = 0;
    while (true) {
      for (Value b : llvm::drop_begin(sinkReads, checkedReads))
        for (Value a : writes)
          if (mayAlias(a, b))
            return true;
      for (Value b : llvm::drop_begin(sinkWrites, checkedWrites))
        for (Value a : llvm::concat<const Value>(reads, writes))
          if (mayAlias(a, b))
            return true;
      checkedReads = sinkReads.size();
      checkedWrites = sinkWrites.size();
      if (!extendSink())
        return false;
    }
  };
  std::optional<llvm::SetVector<SymbolRefAttr>> resourcesUsedBySinkOp;
  auto sinkResources = [&]() -> llvm::SetVector<SymbolRefAttr> & {
    if (!resourcesUsedBySinkOp)
      resourcesUsedBySinkOp = getSymbolRefsUsedByOp(op.getOperation());
    return *resourcesUsedBySinkOp;
  };
  // make a list of new async token operands. Flatten transitive WaitAllOp
  // chains down to their non-WaitAll leaf tokens. A visited-set is required:
  // the WaitAll async-dependency graph can be a DAG with shared ancestors
  // (e.g. buffers reused across unrolled loop rounds), and without dedup this
  // recursion re-descends shared sub-graphs exponentially. Visiting each
  // WaitAll once is correctness-preserving here: leaves are deduplicated by
  // the caller's newAsyncDeps SetVector.
  llvm::SmallPtrSet<Operation *, 16> visitedWaitAll;
  std::function<void(SmallVector<Value>, SmallVector<Value> &)>
      getDirectDependenciesGreedily;
  getDirectDependenciesGreedily = [&getDirectDependenciesGreedily,
                                   &visitedWaitAll](
                                      SmallVector<Value> depList,
                                      SmallVector<Value> &directDeps) {
    for (auto v : depList) {
      if (auto wa = dyn_cast_if_present<air::WaitAllOp>(v.getDefiningOp())) {
        if (visitedWaitAll.insert(wa.getOperation()).second)
          getDirectDependenciesGreedily(wa.getAsyncDependencies(), directDeps);
      } else
        directDeps.push_back(v);
    }
    return;
  };
  // The tokens an op waits for: its token operands and, for an op with
  // regions, the tokens its regions use from above.
  auto getIncomingTokens = [](Operation *o) {
    SmallVector<Value> tokens;
    for (Value v : o->getOperands())
      if (isa<air::AsyncTokenType>(v.getType()))
        tokens.push_back(v);
    if (o->getNumRegions()) {
      llvm::SetVector<Value> above;
      getUsedValuesDefinedAbove(o->getRegions(), above);
      for (Value v : above)
        if (isa<air::AsyncTokenType>(v.getType()))
          tokens.push_back(v);
    }
    return tokens;
  };
  // Whether the sink, or an op waiting for it, uses a value (other than a
  // token) that `def` defines.
  std::optional<llvm::SetVector<Operation *>> sinkAndConsumers;
  auto getSinkAndConsumers = [&]() -> llvm::SetVector<Operation *> & {
    if (!sinkAndConsumers) {
      sinkAndConsumers.emplace();
      sinkAndConsumers->insert(op.getOperation());
      while (findMoreConsumers())
        ;
      sinkAndConsumers->insert_range(sinkConsumers);
    }
    return *sinkAndConsumers;
  };
  // Found from the uses: by such an op, or inside one that `def` is not in.
  auto sinkUsesResultOf = [&](Operation *def) {
    for (Value v : def->getResults()) {
      if (isa<air::AsyncTokenType>(v.getType()))
        continue;
      for (Operation *owner : v.getUsers())
        for (Operation *a = owner; a; a = a->getParentOp())
          if (getSinkAndConsumers().contains(a) &&
              (a == owner || !a->isAncestor(def)))
            return true;
    }
    return false;
  };
  // The sink and the ops waiting for it, also through a yielded token: the
  // parent's result waits for it. The parent itself is not added, as it holds
  // ops that may run first.
  std::optional<llvm::SetVector<Operation *>> sinkAndWaiters;
  auto getSinkAndWaiters = [&]() -> llvm::SetVector<Operation *> & {
    if (!sinkAndWaiters) {
      sinkAndWaiters.emplace();
      sinkAndWaiters->insert(op.getOperation());
      SmallVector<Operation *> roots = {op.getOperation()};
      while (!roots.empty()) {
        llvm::SetVector<Operation *> found;
        air::walkAsyncTokenConsumers(roots.pop_back_val(), found);
        for (Operation *c : found) {
          if (!sinkAndWaiters->insert(c))
            continue;
          Operation *parent = c->getParentOp();
          if (isa<scf::YieldOp, affine::AffineYieldOp>(c) &&
              isa<scf::IfOp, scf::ForOp, affine::AffineIfOp,
                  affine::AffineForOp>(parent))
            roots.push_back(parent);
        }
      }
    }
    return *sinkAndWaiters;
  };
  // When an op holding channel transfers has finished, so have the accesses
  // of the transfers' other ends: a conflict of those with the sink orders
  // the op before the sink. Other ends in the sink, or in an op waiting for
  // it, finish only after the sink has started, so they order nothing here.
  // Nor do other ends that another op the sink waits for has itself waited
  // for: that op orders them.
  // Whether `before`'s token completes only after `inner`, an op nested in
  // it: a hierarchy op finishes its body first; a loop, a branch or a
  // parallel op only what its terminator's tokens wait for.
  auto tokenAwaits = [](Operation *before, Operation *inner) {
    Operation *root = inner;
    for (Operation *p = inner; p && p != before; p = p->getParentOp())
      if (isa<air::HierarchyInterface>(p))
        root = p;
    if (root == before || isa<air::HierarchyInterface>(before))
      return true;
    llvm::SmallPtrSet<Operation *, 4> seen;
    SmallVector<Operation *> roots = {root};
    while (!roots.empty()) {
      llvm::SetVector<Operation *> found;
      air::walkAsyncTokenConsumers(roots.pop_back_val(), found);
      for (Operation *c : found) {
        if (!isa<scf::YieldOp, affine::AffineYieldOp, scf::ReduceOp>(c))
          continue;
        Operation *parent = c->getParentOp();
        if (parent == before)
          return true;
        if (before->isAncestor(parent) && seen.insert(parent).second)
          roots.push_back(parent);
      }
    }
    return false;
  };
  // The ops defining the tokens the sink waits for.
  std::optional<llvm::SmallPtrSet<Operation *, 16>> depOps;
  auto getDepOps = [&]() -> llvm::SmallPtrSet<Operation *, 16> & {
    if (!depOps) {
      depOps.emplace();
      for (Value dep : op.getAsyncDependencies())
        if (Operation *d = dep.getDefiningOp())
          depOps->insert(d);
    }
    return *depOps;
  };
  // The accesses of the other ends of one channel's puts or gets that may
  // order the sink after an op holding them. An other end in the sink or in
  // an op waiting for it is left out. Of the rest, one that no op the sink
  // waits for orders (`reads`, `writes`) counts for every op; one that exactly
  // one such op orders (`only`) counts for that op alone, as an op does not
  // order its own transfers' other ends; one that two or more order counts
  // for none. Computed once per channel and direction, not for each op holding
  // the channel and each of its other ends (#2701).
  struct OtherEnds {
    llvm::SetVector<Value> reads, writes;
    // Whether `reads` and `writes` conflict with the sink, once asked.
    std::optional<bool> conflicts;
    llvm::DenseMap<Operation *,
                   std::pair<llvm::SetVector<Value>, llvm::SetVector<Value>>>
        only;
  };
  std::optional<llvm::StringMap<SmallVector<Operation *>>> channelOps;
  llvm::StringMap<OtherEnds> otherEndsOf;
  auto getOtherEnds = [&](air::ChannelInterface ch) -> OtherEnds * {
    if (!channelOps) {
      channelOps.emplace();
      Operation *scope = op->template getParentOfType<FunctionOpInterface>();
      if (!scope)
        scope = op->template getParentOfType<ModuleOp>();
      if (!scope)
        return nullptr;
      scope->walk([&](air::ChannelInterface c) {
        (*channelOps)[c.getChanName()].push_back(c.getOperation());
      });
    }
    bool isPut = isa<air::ChannelPutOp>(ch.getOperation());
    std::string key = (isPut ? "put:" : "get:") + ch.getChanName().str();
    auto [it, fresh] = otherEndsOf.try_emplace(key);
    OtherEnds &ends = it->second;
    if (!fresh)
      return &ends;
    for (Operation *other : (*channelOps)[ch.getChanName()]) {
      if (isa<air::ChannelPutOp>(other) == isPut)
        continue;
      // `other` is in the sink or in an op waiting for it.
      bool inWaiter = false;
      for (Operation *a = other; a && !inWaiter; a = a->getParentOp())
        inWaiter = getSinkAndWaiters().contains(a);
      if (inWaiter)
        continue;
      // The ops the sink waits for that hold `other` and wait for it.
      SmallVector<Operation *, 2> orderedBy;
      for (Operation *a = other; a && orderedBy.size() < 2;
           a = a->getParentOp())
        if (getDepOps().contains(a) && tokenAwaits(a, other))
          orderedBy.push_back(a);
      if (orderedBy.size() > 1)
        continue;
      llvm::SetVector<Value> *reads = &ends.reads, *writes = &ends.writes;
      if (!orderedBy.empty()) {
        auto &only = ends.only[orderedBy.front()];
        reads = &only.first;
        writes = &only.second;
      }
      reads->insert_range(getAllReadAccess(other));
      writes->insert_range(getAllWriteAccess(other));
    }
    return &ends;
  };
  auto otherEndsConflict = [&](Operation *o) {
    // A conflict of any part of the other ends' accesses is one of the whole:
    // the part every op shares is asked once.
    llvm::SetVector<Value> reads, writes;
    llvm::SmallPtrSet<OtherEnds *, 4> seen;
    bool shared = false;
    o->walk([&](air::ChannelInterface ch) {
      OtherEnds *ends = getOtherEnds(ch);
      if (shared || !ends || !seen.insert(ends).second)
        return;
      if (!ends->conflicts)
        ends->conflicts = (!ends->reads.empty() || !ends->writes.empty()) &&
                          conflictsWithSink(ends->reads, ends->writes);
      if (*ends->conflicts) {
        shared = true;
        return;
      }
      if (auto it = ends->only.find(o); it != ends->only.end()) {
        reads.insert_range(it->second.first);
        writes.insert_range(it->second.second);
      }
    });
    if (shared)
      return true;
    if (reads.empty() && writes.empty())
      return false;
    return conflictsWithSink(reads, writes);
  };
  llvm::SetVector<Value> newAsyncDeps; // don't include duplicates
  SmallVector<Value> directDeps;
  getDirectDependenciesGreedily(op.getAsyncDependencies(), directDeps);
  // Deps past this index were reached through a dropped dep, not listed.
  size_t numListed = directDeps.size();
  // A wait_all that starts a loop air-fuse-channels has ordered after other
  // loops on one of its channels (air.channel_order: the two were merged into
  // one channel) carries that order: of the listed dependencies moving data
  // into or out of a FIFO the loop does too, the last in program order is
  // kept -- the FIFO's data order, which no memory access of theirs shows.
  // (The earlier ones come before it through their own tokens.)
  std::optional<llvm::SmallPtrSet<Operation *, 4>> orderingDeps;
  auto ordersLoopChannel = [&](Operation *dep) {
    if (!isa<air::WaitAllOp>(op.getOperation()))
      return false;
    if (!orderingDeps) {
      orderingDeps.emplace();
      // (a FIFO: "put:" or "get:", the channel's name and its constant
      // indices; one at a run-time index matches none)
      auto fifos = [](Operation *o, llvm::StringSet<> &out) {
        o->walk([&](air::ChannelInterface ch) {
          std::string key =
              (isa<air::ChannelPutOp>(ch.getOperation()) ? "put:" : "get:") +
              ch.getChanName().str();
          for (Value i : ch.getIndices()) {
            auto c = getConstantIntValue(i);
            if (!c)
              return;
            key += "," + std::to_string(*c);
          }
          out.insert(key);
        });
      };
      llvm::StringSet<> loopFifos;
      for (Operation *user : op->getUsers())
        if (isa<LoopLikeOpInterface>(user) &&
            user->hasAttr("air.channel_order"))
          fifos(user, loopFifos);
      if (loopFifos.empty())
        return false;
      llvm::StringMap<Operation *> lastOnFifo;
      for (size_t k = 0; k < numListed; ++k) {
        Operation *d = directDeps[k].getDefiningOp();
        if (!d || d->getBlock() != op->getBlock())
          continue;
        llvm::StringSet<> depFifos;
        fifos(d, depFifos);
        for (auto &f : depFifos) {
          if (!loopFifos.contains(f.getKey()))
            continue;
          Operation *&last = lastOnFifo[f.getKey()];
          if (!last || last->isBeforeInBlock(d))
            last = d;
        }
      }
      for (auto &f : lastOnFifo)
        orderingDeps->insert(f.getValue());
    }
    return orderingDeps->contains(dep);
  };
  llvm::DenseSet<Value> visitedDeps;
  for (size_t i = 0; i < directDeps.size(); ++i) {
    Value v = directDeps[i];
    if (!visitedDeps.insert(v).second)
      continue;
    // don't include any false (RAR) dependencies
    if (v.getDefiningOp() && !sinkUsesResultOf(v.getDefiningOp())) {
      llvm::SetVector<Value> memrefsReadBySourceOp, memrefsWrittenBySourceOp;
      getAllMemrefsAccessedByOp(v.getDefiningOp(), {}, memrefsReadBySourceOp,
                                memrefsWrittenBySourceOp);
      // Whether v's op uses a symbol the sink uses.
      auto sharesResource = [&]() {
        return !sinkResources().empty() &&
               llvm::any_of(getSymbolRefsUsedByOp(v.getDefiningOp()),
                            [&](SymbolRefAttr r) {
                              return sinkResources().contains(r);
                            });
      };
      bool sourceOpTouchesMemref =
          llvm::range_size(llvm::concat<Value>(memrefsReadBySourceOp,
                                               memrefsWrittenBySourceOp)) != 0;
      bool sinkOpTouchesMemref = sourceOpTouchesMemref && sinkTouchesMemref();
      // A reached dep only matters for the order it carries, unless it shares
      // a resource with the sink.
      if (i >= numListed && !(sourceOpTouchesMemref && sinkOpTouchesMemref)) {
        if (!sharesResource() && !otherEndsConflict(v.getDefiningOp())) {
          getDirectDependenciesGreedily(getIncomingTokens(v.getDefiningOp()),
                                        directDeps);
          continue;
        }
      }
      if (sourceOpTouchesMemref && sinkOpTouchesMemref) {
        // No RAW, WAR, WAW or resource conflict with v's op itself, but the
        // ops v waits for may conflict: wait for those instead.
        if (!conflictsWithSink(memrefsReadBySourceOp,
                               memrefsWrittenBySourceOp) &&
            !(i < numListed && ordersLoopChannel(v.getDefiningOp())) &&
            !sharesResource() && !otherEndsConflict(v.getDefiningOp())) {
          getDirectDependenciesGreedily(getIncomingTokens(v.getDefiningOp()),
                                        directDeps);
          continue;
        }
      }
    }
    newAsyncDeps.insert(v);
  }

  // don't include a dependency of another dependency
  auto getDepsOfDeps = [](llvm::SetVector<Value> deps) {
    llvm::SetVector<Value> depsOfDeps;
    for (auto v : deps) {
      if (auto asyncOperand =
              dyn_cast_if_present<air::AsyncOpInterface>(v.getDefiningOp())) {
        auto deps = asyncOperand.getAsyncDependencies();
        depsOfDeps.insert(deps.begin(), deps.end());
      }
    }
    return depsOfDeps;
  };
  llvm::SetVector<Value> erased;
  llvm::SetVector<Value> depsOfDeps = getDepsOfDeps(newAsyncDeps);
  for (auto v : newAsyncDeps) {
    if (depsOfDeps.contains(v))
      erased.insert(v);
  }
  for (auto e : erased)
    newAsyncDeps.remove(e);

  // if the operands won't change, return
  if (newAsyncDeps.size() == op.getAsyncDependencies().size())
    return failure();

  air::eraseAsyncDependencies(op, 0, op.getAsyncDependencies().size());
  air::addAsyncDependencies(op, newAsyncDeps.getArrayRef());
  auto newOp = rewriter.clone(*op.getOperation());
  rewriter.replaceOp(op, newOp->getResults());
  return success();
}

// Enforce that, within op's region, all loop-carried dependency tokens to
// scf.for loops must enter as iter_args.
template <class OpT>
static LogicalResult
CanonicalizeAsyncLoopCarriedDepsInRegion(OpT op, PatternRewriter &rewriter) {
  // Bail out for large regions to avoid O(N²) analysis cost.
  // Get async tokens used by ops within region.getOps(), which are defined
  // above this region.
  auto getUsedAsyncTokensDefinedAbove = [](Region *region,
                                           SetVector<Value> &regionTokens) {
    for (auto &o : region->getOps()) {
      for (auto oper : o.getOperands()) {
        if (!isa<air::AsyncTokenType>(oper.getType()))
          continue;
        if (!oper.getParentRegion()->isProperAncestor(region))
          continue;
        regionTokens.insert(oper);
      }
    }
    return;
  };
  // Whether an op of the region uses one; the scan only asks this.
  auto usesAsyncTokenDefinedAbove = [](Region *region) {
    for (auto &o : region->getOps())
      for (auto oper : o.getOperands())
        if (isa<air::AsyncTokenType>(oper.getType()) &&
            oper.getParentRegion()->isProperAncestor(region))
          return true;
    return false;
  };
  // Get all scf.for ops which might require loop-carried token
  // canonicalization. Limit walk to avoid O(N²) for large container ops.
  SetVector<scf::ForOp> candidateForOps;
  op.getBody().template walk<WalkOrder::PreOrder, ForwardDominanceIterator<>>(
      [&](Operation *o) {
        if (o->hasTrait<OpTrait::IsIsolatedFromAbove>())
          return WalkResult::skip();
        if (auto forOp = dyn_cast_if_present<scf::ForOp>(o)) {
          if (llvm::none_of(forOp.getRegionIterArgs(), [](BlockArgument arg) {
                return isa<air::AsyncTokenType>(arg.getType());
              }))
            return WalkResult::advance();
          if (!usesAsyncTokenDefinedAbove(&forOp.getRegion()))
            return WalkResult::advance();
          candidateForOps.insert(forOp);
        }
        return WalkResult::advance();
      });
  if (candidateForOps.empty())
    return failure();
  // Enforce that all loop-carried tokens must be passed in from the iter_args.
  bool modified = false;
  for (auto forOp : candidateForOps) {
    SetVector<Value> regionTokens;
    getUsedAsyncTokensDefinedAbove(&forOp.getRegion(), regionTokens);
    // Skip if no external tokens need consolidation
    if (regionTokens.empty())
      continue;
    BlockArgument loopCarriedTokenArg =
        *llvm::find_if(forOp.getRegionIterArgs(), [](BlockArgument arg) {
          return isa<air::AsyncTokenType>(arg.getType());
        });
    // Check if tokens are already the loop-carried arg's init value
    // (already consolidated by a previous pattern application).
    auto initArgIdx =
        loopCarriedTokenArg.getArgNumber() - forOp.getNumInductionVars();
    Value currentInit = forOp.getInitArgs()[initArgIdx];
    if (regionTokens.size() == 1 && regionTokens[0] == currentInit)
      continue;
    // Found from the loop's region: a token from above may have many more
    // uses outside it.
    llvm::SmallPtrSet<Value, 8> replaced(regionTokens.begin(),
                                         regionTokens.end());
    forOp.getRegion().walk([&](Operation *o) {
      for (OpOperand &use : o->getOpOperands())
        if (replaced.contains(use.get()))
          use.set(loopCarriedTokenArg);
    });
    rewriter.setInsertionPoint(forOp);
    for (auto arg : forOp.getInitArgs()) {
      if (isa<air::AsyncTokenType>(arg.getType()))
        regionTokens.insert(arg);
    }
    auto newWaitAll =
        air::WaitAllOp::create(rewriter, forOp->getLoc(),
                               air::AsyncTokenType::get(forOp->getContext()),
                               regionTokens.takeVector());
    forOp.getInitsMutable()[initArgIdx].assign(newWaitAll.getAsyncToken());
    modified = true;
  }
  return modified ? success() : failure();
}

//
// LaunchOp
//

void air::LaunchOp::build(OpBuilder &builder, OperationState &result,
                          ValueRange asyncDependencies, ValueRange sizes,
                          ValueRange launchOperands, bool isAsync,
                          ArrayRef<NamedAttribute> attrs) {

  result.addOperands(asyncDependencies);
  if (isAsync)
    result.addTypes(AsyncTokenType::get(builder.getContext()));
  result.addOperands(sizes);
  result.addOperands(launchOperands);

  SmallVector<int32_t, 8> segmentSizes(3, 1);
  segmentSizes.front() = asyncDependencies.size();
  segmentSizes[1] = sizes.size();
  segmentSizes.back() = static_cast<int32_t>(launchOperands.size());
  result.addAttribute(getOperandSegmentSizeAttr(),
                      builder.getDenseI32ArrayAttr(segmentSizes));

  for (auto attr : attrs)
    if (attr.getName() == getOperandSegmentSizeAttr())
      continue;
    else
      result.addAttribute(attr.getName(), attr.getValue());

  Region *r = result.addRegion();
  Block *body = new Block();
  for (Value v : sizes) {
    body->addArgument(v.getType(), builder.getUnknownLoc());
    body->addArgument(v.getType(), builder.getUnknownLoc());
  }
  for (Value v : launchOperands) {
    body->addArgument(v.getType(), builder.getUnknownLoc());
  }
  r->push_back(body);
  LaunchOp::ensureTerminator(*r, builder, result.location);
}

void air::LaunchOp::build(OpBuilder &builder, OperationState &result,
                          ValueRange sizes, ValueRange launchOperands) {

  build(builder, result, {}, sizes, launchOperands, false);
}

void air::LaunchOp::print(OpAsmPrinter &p) {

  p << ' ';

  auto nameAttr = (*this)->getAttrOfType<StringAttr>(
      mlir::SymbolTable::getSymbolAttrName());
  if (nameAttr) {
    p.printSymbolName(nameAttr);
    p << ' ';
  }

  printAsyncDependencies(p, *this,
                         (getAsyncToken() ? getAsyncToken().getType() : Type()),
                         getAsyncDependencies());
  p << "(";
  p.printOperands(getIds());
  p << ") in (";
  auto sizeArgs = getSize();
  auto sizeOpers = getSizeOperands();
  for (int i = 0, e = getNumDims(); i < e; i++) {
    if (i)
      p << ", ";
    p << sizeArgs[i] << "=";
    p << sizeOpers[i];
  }
  p << ")";

  if (getNumKernelOperands()) {
    auto args = getKernelArguments();
    p << " args(";
    for (int i = 0, e = getNumKernelOperands(); i < e; i++) {
      if (i)
        p << ", ";
      p << args[i] << "=";
      p << getKernelOperand(i);
    }
    p << ") : ";
    for (int i = 0, e = getNumKernelOperands(); i < e; i++) {
      if (i)
        p << ", ";
      p << getKernelOperand(i).getType();
    }
  }

  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(),
      {getOperandSegmentSizeAttr(), mlir::SymbolTable::getSymbolAttrName()});
  p << ' ';
  if (nameAttr && getBody().front().getOperations().size() == 1)
    return;
  p.printRegion(getBody(), /*printEntryBlockArgs=*/false,
                /*printBlockTerminators=*/false);
}

ParseResult air::LaunchOp::parse(OpAsmParser &parser, OperationState &result) {

  SmallVector<OpAsmParser::UnresolvedOperand, 4> asyncDependencies;
  SmallVector<OpAsmParser::Argument, 4> tileArgs;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> tileSize;
  SmallVector<OpAsmParser::Argument, 4> tileSizeRef;

  StringAttr nameAttr;
  (void)parser.parseOptionalSymbolName(
      nameAttr, mlir::SymbolTable::getSymbolAttrName(), result.attributes);

  Type asyncTokenType = nullptr;
  if (parseAsyncDependencies(parser, asyncTokenType, asyncDependencies))
    return failure();
  if (asyncTokenType)
    result.addTypes(asyncTokenType);

  if (parser.parseArgumentList(tileArgs, OpAsmParser::Delimiter::Paren) ||
      parser.parseKeyword("in") ||
      parser.parseAssignmentList(tileSizeRef, tileSize))
    return failure();
  if (tileSize.size() != tileArgs.size())
    return parser.emitError(parser.getCurrentLocation(),
                            "expected one size per id");

  Type indexType = parser.getBuilder().getIndexType();

  tileArgs.append(tileSizeRef);
  for (auto &a : tileArgs)
    a.type = indexType;

  auto tokenType = AsyncTokenType::get(parser.getBuilder().getContext());
  if (parser.resolveOperands(asyncDependencies, tokenType, result.operands))
    return failure();
  if (parser.resolveOperands(tileSize, indexType, result.operands))
    return failure();

  SmallVector<OpAsmParser::UnresolvedOperand, 4> kernelOperands;
  SmallVector<OpAsmParser::Argument, 4> kernelArguments;
  SmallVector<Type, 4> types;
  if (succeeded(parser.parseOptionalKeyword("args"))) {
    if (parser.parseAssignmentList(kernelArguments, kernelOperands))
      return failure();
    if (!kernelOperands.empty() && parser.parseColonTypeList(types))
      return failure();
    if (types.size() != kernelOperands.size())
      return parser.emitError(parser.getCurrentLocation(),
                              "expected one type per kernel operand");
  }

  for (int i = 0, e = kernelOperands.size(); i < e; i++) {
    kernelArguments[i].type = types[i];
    tileArgs.push_back(kernelArguments[i]);
    if (parser.resolveOperand(kernelOperands[i], types[i], result.operands))
      return failure();
  }

  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();

  Region *body = result.addRegion();

  auto regionResult = parser.parseOptionalRegion(*body, tileArgs);
  LaunchOp::ensureTerminator(*body, parser.getBuilder(), result.location);

  if (!regionResult.has_value()) {
    if (!nameAttr)
      return failure();
    for (auto ta : tileArgs)
      body->addArgument(ta.type, result.location);
  }

  SmallVector<int32_t, 8> segmentSizes(3, 1);
  segmentSizes.front() = asyncDependencies.size();
  segmentSizes[1] = tileSize.size();
  segmentSizes.back() = kernelOperands.size();
  result.addAttribute(getOperandSegmentSizeAttr(),
                      parser.getBuilder().getDenseI32ArrayAttr(segmentSizes));
  return success();
}

// A launch body runs on the host, so a constant passed into it is rebuilt
// inside the body, where later passes see its value. Segment and herd
// operands are left alone: they reach the cores as run-time values.
static LogicalResult
rematerializeConstantLaunchArgs(air::LaunchOp op, PatternRewriter &rewriter) {
  bool changed = false;
  Block &body = op.getBody().front();
  for (unsigned i = 0, e = op.getNumKernelOperands(); i < e; i++) {
    BlockArgument arg = op.getKernelArgument(i);
    Operation *def = op.getKernelOperand(i).getDefiningOp();
    if (arg.use_empty() || !def || !def->hasTrait<OpTrait::ConstantLike>())
      continue;
    rewriter.setInsertionPointToStart(&body);
    Operation *c = rewriter.clone(*def);
    rewriter.replaceAllUsesWith(arg, c->getResult(0));
    changed = true;
  }
  return success(changed);
}

void air::LaunchOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                MLIRContext *context) {
  patterns.add(rematerializeConstantLaunchArgs);
  patterns.add(canonicalizeHierarchyOpArgs<LaunchOp>);
  patterns.add(CanonicalizeAsyncOpDeps<LaunchOp>);
  patterns.add(CanonicalizeAsyncLoopCarriedDepsInRegion<LaunchOp>);
}

ArrayRef<BlockArgument> air::LaunchOp::getIds() {
  auto s = getBody().front().getArguments();
  auto n = getNumDims();
  return s.take_front(n);
}

ArrayRef<BlockArgument> air::LaunchOp::getSize() {
  auto s = getBody().front().getArguments();
  auto n = getNumDims();
  return s.slice(n, n);
}

OperandRange air::LaunchOp::getSizeOperands() {
  auto start = getAsyncDependencies().size();
  auto n = getNumDims();
  return getOperands().slice(start, n);
}

unsigned air::LaunchOp::getNumKernelOperands() {
  return getNumOperands() - getAsyncDependencies().size() - getNumDims();
}

OperandRange air::LaunchOp::getKernelOperands() {
  return getOperands().drop_front(getAsyncDependencies().size() + getNumDims());
}

Value air::LaunchOp::getKernelOperand(unsigned i) {
  return getOperand(getAsyncDependencies().size() + getNumDims() + i);
}

ArrayRef<BlockArgument> air::LaunchOp::getKernelArguments() {
  return getBody().front().getArguments().drop_front(getNumDims() * 2);
}

BlockArgument air::LaunchOp::getKernelArgument(unsigned i) {
  return getKernelArguments()[i];
}

unsigned air::LaunchOp::getNumDims() {
  auto size_attr_name = getOperandSegmentSizeAttr();
  auto size_attr = (*this)->getAttrOfType<DenseI32ArrayAttr>(size_attr_name);
  auto segment_sizes = size_attr.asArrayRef();
  return segment_sizes[1];
}

// Hierarchy body invokes once per iteration-space coordinate — product of
// the size operands when all are constant, Unknown otherwise.
static InvocationBounds computeHierarchyBounds(ArrayRef<Attribute> operands,
                                               unsigned sizeStart,
                                               unsigned numDims) {
  constexpr uint64_t kMaxUnsigned = std::numeric_limits<unsigned>::max();
  uint64_t product = 1;
  for (unsigned i = 0; i < numDims; ++i) {
    auto intAttr = dyn_cast_if_present<IntegerAttr>(operands[sizeStart + i]);
    if (!intAttr)
      return InvocationBounds::getUnknown();
    int64_t v = intAttr.getInt();
    if (v < 0)
      return InvocationBounds::getUnknown();
    uint64_t uv = static_cast<uint64_t>(v);
    if (uv != 0 && product > kMaxUnsigned / uv)
      return InvocationBounds::getUnknown();
    product *= uv;
  }
  unsigned n = static_cast<unsigned>(product);
  return InvocationBounds(n, n);
}

OperandRange air::LaunchOp::getEntrySuccessorOperands(RegionSuccessor succ) {
  if (succ.getSuccessor() == &getBody())
    return getKernelOperands();
  auto end = (*this)->operand_end();
  return OperandRange(end, end);
}
ValueRange air::LaunchOp::getSuccessorInputs(RegionSuccessor succ) {
  if (succ.getSuccessor() == &getBody())
    return ValueRange(getKernelArguments());
  return {};
}
void air::LaunchOp::getSuccessorRegions(
    RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  if (point.isParent())
    regions.push_back(RegionSuccessor(&getBody()));
  else
    regions.push_back(RegionSuccessor(getOperation()));
}
void air::LaunchOp::getRegionInvocationBounds(
    ArrayRef<Attribute> operands, SmallVectorImpl<InvocationBounds> &bounds) {
  bounds.push_back(computeHierarchyBounds(
      operands, getAsyncDependencies().size(), getNumDims()));
}

//
// RankOp
//

// Specialized canonicalizer for RankOp that threads the universe operand.
static LogicalResult canonicalizeRankOpArgs(air::RankOp op,
                                            PatternRewriter &rewriter) {
  SmallVector<Value> newOperands;
  SmallVector<int> newOperandsIdx;
  for (int i = 0, e = op.getNumKernelOperands(); i < e; i++) {
    auto arg = op.getKernelArgument(i);
    if (arg.getUsers().empty())
      continue;
    newOperands.push_back(op.getKernelOperand(i));
    newOperandsIdx.push_back(i);
  }

  if (newOperands.size() == op.getNumKernelOperands())
    return failure();

  IRMapping remap;
  air::RankOp newOp;
  if (op.getUniverse()) {
    newOp =
        air::RankOp::create(rewriter, op.getLoc(), op.getAsyncDependencies(),
                            op.getUniverse(), op.getSizeOperands(), newOperands,
                            op->getNumResults() > 0, op->getAttrs());
  } else {
    newOp = air::RankOp::create(
        rewriter, op.getLoc(), op.getAsyncDependencies(), op.getSizeOperands(),
        newOperands, op->getNumResults() > 0, op->getAttrs());
  }

  rewriter.setInsertionPointToStart(&newOp.getBody().front());
  for (auto p : llvm::zip(op.getSize(), newOp.getSize()))
    remap.map(std::get<0>(p), std::get<1>(p));
  for (auto p : llvm::zip(op.getIds(), newOp.getIds()))
    remap.map(std::get<0>(p), std::get<1>(p));

  int newIdx = 0;
  for (int i : newOperandsIdx)
    remap.map(op.getKernelArgument(i), newOp.getKernelArgument(newIdx++));

  auto &ops = op.getBody().front().getOperations();
  for (auto oi = ops.begin(), oe = --ops.end(); oi != oe; ++oi)
    rewriter.clone(*oi, remap);

  rewriter.replaceOp(op, newOp->getResults());
  return success();
}

void air::RankOp::build(OpBuilder &builder, OperationState &result,
                        ValueRange asyncDependencies, ValueRange sizes,
                        ValueRange rankOperands, bool isAsync,
                        ArrayRef<NamedAttribute> attrs) {

  result.addOperands(asyncDependencies);
  if (isAsync)
    result.addTypes(AsyncTokenType::get(builder.getContext()));
  result.addOperands(sizes);
  result.addOperands(rankOperands);

  SmallVector<int32_t, 8> segmentSizes(4, 0);
  segmentSizes[0] = asyncDependencies.size();
  segmentSizes[1] = 0; // no universe
  segmentSizes[2] = sizes.size();
  segmentSizes[3] = static_cast<int32_t>(rankOperands.size());
  result.addAttribute(getOperandSegmentSizeAttr(),
                      builder.getDenseI32ArrayAttr(segmentSizes));

  for (auto attr : attrs)
    if (attr.getName() == getOperandSegmentSizeAttr())
      continue;
    else
      result.addAttribute(attr.getName(), attr.getValue());

  Region *r = result.addRegion();
  Block *body = new Block();
  for (Value v : sizes) {
    body->addArgument(v.getType(), builder.getUnknownLoc());
    body->addArgument(v.getType(), builder.getUnknownLoc());
  }
  for (Value v : rankOperands) {
    body->addArgument(v.getType(), builder.getUnknownLoc());
  }
  r->push_back(body);
  RankOp::ensureTerminator(*r, builder, result.location);
}

void air::RankOp::build(OpBuilder &builder, OperationState &result,
                        ValueRange asyncDependencies, Value universe,
                        ValueRange sizes, ValueRange rankOperands, bool isAsync,
                        ArrayRef<NamedAttribute> attrs) {

  result.addOperands(asyncDependencies);
  if (isAsync)
    result.addTypes(AsyncTokenType::get(builder.getContext()));
  if (universe)
    result.addOperands(universe);
  result.addOperands(sizes);
  result.addOperands(rankOperands);

  SmallVector<int32_t, 8> segmentSizes(4, 0);
  segmentSizes[0] = asyncDependencies.size();
  segmentSizes[1] = universe ? 1 : 0;
  segmentSizes[2] = sizes.size();
  segmentSizes[3] = static_cast<int32_t>(rankOperands.size());
  result.addAttribute(getOperandSegmentSizeAttr(),
                      builder.getDenseI32ArrayAttr(segmentSizes));

  for (auto attr : attrs)
    if (attr.getName() == getOperandSegmentSizeAttr())
      continue;
    else
      result.addAttribute(attr.getName(), attr.getValue());

  Region *r = result.addRegion();
  Block *body = new Block();
  for (Value v : sizes) {
    body->addArgument(v.getType(), builder.getUnknownLoc());
    body->addArgument(v.getType(), builder.getUnknownLoc());
  }
  for (Value v : rankOperands) {
    body->addArgument(v.getType(), builder.getUnknownLoc());
  }
  r->push_back(body);
  RankOp::ensureTerminator(*r, builder, result.location);
}

void air::RankOp::build(OpBuilder &builder, OperationState &result,
                        ValueRange sizes, ValueRange rankOperands) {
  build(builder, result, {}, sizes, rankOperands, false);
}

void air::RankOp::print(OpAsmPrinter &p) {

  p << ' ';

  auto nameAttr = (*this)->getAttrOfType<StringAttr>(
      mlir::SymbolTable::getSymbolAttrName());
  if (nameAttr) {
    p.printSymbolName(nameAttr);
    p << ' ';
  }

  printAsyncDependencies(p, *this,
                         (getAsyncToken() ? getAsyncToken().getType() : Type()),
                         getAsyncDependencies());

  if (getUniverse()) {
    p << "universe(";
    p.printOperand(getUniverse());
    p << ") ";
  }

  p << "(";
  p.printOperands(getIds());
  p << ") in (";
  auto sizeArgs = getSize();
  auto sizeOpers = getSizeOperands();
  for (int i = 0, e = getNumDims(); i < e; i++) {
    if (i)
      p << ", ";
    p << sizeArgs[i] << "=";
    p << sizeOpers[i];
  }
  p << ")";

  if (getNumKernelOperands()) {
    auto args = getKernelArguments();
    p << " args(";
    for (int i = 0, e = getNumKernelOperands(); i < e; i++) {
      if (i)
        p << ", ";
      p << args[i] << "=";
      p << getKernelOperand(i);
    }
    p << ") : ";
    for (int i = 0, e = getNumKernelOperands(); i < e; i++) {
      if (i)
        p << ", ";
      p << getKernelOperand(i).getType();
    }
  }

  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(),
      {getOperandSegmentSizeAttr(), mlir::SymbolTable::getSymbolAttrName()});
  p << ' ';
  if (nameAttr && getBody().front().getOperations().size() == 1)
    return;
  p.printRegion(getBody(), /*printEntryBlockArgs=*/false,
                /*printBlockTerminators=*/false);
}

ParseResult air::RankOp::parse(OpAsmParser &parser, OperationState &result) {

  SmallVector<OpAsmParser::UnresolvedOperand, 4> asyncDependencies;
  SmallVector<OpAsmParser::Argument, 4> tileArgs;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> tileSize;
  SmallVector<OpAsmParser::Argument, 4> tileSizeRef;

  StringAttr nameAttr;
  (void)parser.parseOptionalSymbolName(
      nameAttr, mlir::SymbolTable::getSymbolAttrName(), result.attributes);

  Type asyncTokenType = nullptr;
  if (parseAsyncDependencies(parser, asyncTokenType, asyncDependencies))
    return failure();
  if (asyncTokenType)
    result.addTypes(asyncTokenType);

  // Parse optional universe operand
  bool hasUniverse = false;
  OpAsmParser::UnresolvedOperand universeOperand;
  if (succeeded(parser.parseOptionalKeyword("universe"))) {
    if (parser.parseLParen() || parser.parseOperand(universeOperand) ||
        parser.parseRParen())
      return failure();
    hasUniverse = true;
  }

  if (parser.parseArgumentList(tileArgs, OpAsmParser::Delimiter::Paren) ||
      parser.parseKeyword("in") ||
      parser.parseAssignmentList(tileSizeRef, tileSize))
    return failure();
  if (tileSize.size() != tileArgs.size())
    return parser.emitError(parser.getCurrentLocation(),
                            "expected one size per id");

  Type indexType = parser.getBuilder().getIndexType();

  tileArgs.append(tileSizeRef);
  for (auto &a : tileArgs)
    a.type = indexType;

  auto tokenType = AsyncTokenType::get(parser.getBuilder().getContext());
  if (parser.resolveOperands(asyncDependencies, tokenType, result.operands))
    return failure();

  // Resolve universe operand
  if (hasUniverse) {
    auto univType = UniverseType::get(parser.getBuilder().getContext());
    if (parser.resolveOperand(universeOperand, univType, result.operands))
      return failure();
  }

  if (parser.resolveOperands(tileSize, indexType, result.operands))
    return failure();

  SmallVector<OpAsmParser::UnresolvedOperand, 4> kernelOperands;
  SmallVector<OpAsmParser::Argument, 4> kernelArguments;
  SmallVector<Type, 4> types;
  if (succeeded(parser.parseOptionalKeyword("args"))) {
    if (parser.parseAssignmentList(kernelArguments, kernelOperands))
      return failure();
    if (!kernelOperands.empty() && parser.parseColonTypeList(types))
      return failure();
    if (types.size() != kernelOperands.size())
      return parser.emitError(parser.getCurrentLocation(),
                              "expected one type per kernel operand");
  }

  for (int i = 0, e = kernelOperands.size(); i < e; i++) {
    kernelArguments[i].type = types[i];
    tileArgs.push_back(kernelArguments[i]);
    if (parser.resolveOperand(kernelOperands[i], types[i], result.operands))
      return failure();
  }

  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();

  Region *body = result.addRegion();

  auto regionResult = parser.parseOptionalRegion(*body, tileArgs);
  RankOp::ensureTerminator(*body, parser.getBuilder(), result.location);

  if (!regionResult.has_value()) {
    if (!nameAttr)
      return failure();
    for (auto ta : tileArgs)
      body->addArgument(ta.type, result.location);
  }

  SmallVector<int32_t, 8> segmentSizes(4, 0);
  segmentSizes[0] = asyncDependencies.size();
  segmentSizes[1] = hasUniverse ? 1 : 0;
  segmentSizes[2] = tileSize.size();
  segmentSizes[3] = kernelOperands.size();
  result.addAttribute(getOperandSegmentSizeAttr(),
                      parser.getBuilder().getDenseI32ArrayAttr(segmentSizes));
  return success();
}

void air::RankOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                              MLIRContext *context) {
  patterns.add(canonicalizeRankOpArgs);
  patterns.add(CanonicalizeAsyncOpDeps<RankOp>);
  patterns.add(CanonicalizeAsyncLoopCarriedDepsInRegion<RankOp>);
}

ArrayRef<BlockArgument> air::RankOp::getIds() {
  auto s = getBody().front().getArguments();
  auto n = getNumDims();
  return s.take_front(n);
}

ArrayRef<BlockArgument> air::RankOp::getSize() {
  auto s = getBody().front().getArguments();
  auto n = getNumDims();
  return s.slice(n, n);
}

OperandRange air::RankOp::getSizeOperands() {
  auto start = getAsyncDependencies().size() + (getUniverse() ? 1 : 0);
  auto n = getNumDims();
  return getOperands().slice(start, n);
}

unsigned air::RankOp::getNumKernelOperands() {
  return getNumOperands() - getAsyncDependencies().size() -
         (getUniverse() ? 1 : 0) - getNumDims();
}

OperandRange air::RankOp::getKernelOperands() {
  return getOperands().drop_front(getAsyncDependencies().size() +
                                  (getUniverse() ? 1 : 0) + getNumDims());
}

Value air::RankOp::getKernelOperand(unsigned i) {
  return getOperand(getAsyncDependencies().size() + (getUniverse() ? 1 : 0) +
                    getNumDims() + i);
}

ArrayRef<BlockArgument> air::RankOp::getKernelArguments() {
  return getBody().front().getArguments().drop_front(getNumDims() * 2);
}

BlockArgument air::RankOp::getKernelArgument(unsigned i) {
  return getKernelArguments()[i];
}

unsigned air::RankOp::getNumDims() {
  auto size_attr_name = getOperandSegmentSizeAttr();
  auto size_attr = (*this)->getAttrOfType<DenseI32ArrayAttr>(size_attr_name);
  auto segment_sizes = size_attr.asArrayRef();
  return segment_sizes[2];
}

OperandRange air::RankOp::getEntrySuccessorOperands(RegionSuccessor succ) {
  if (succ.getSuccessor() == &getBody())
    return getKernelOperands();
  auto end = (*this)->operand_end();
  return OperandRange(end, end);
}
ValueRange air::RankOp::getSuccessorInputs(RegionSuccessor succ) {
  if (succ.getSuccessor() == &getBody())
    return ValueRange(getKernelArguments());
  return {};
}
void air::RankOp::getSuccessorRegions(
    RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  if (point.isParent())
    regions.push_back(RegionSuccessor(&getBody()));
  else
    regions.push_back(RegionSuccessor(getOperation()));
}
void air::RankOp::getRegionInvocationBounds(
    ArrayRef<Attribute> operands, SmallVectorImpl<InvocationBounds> &bounds) {
  unsigned sizeStart = getAsyncDependencies().size() + (getUniverse() ? 1 : 0);
  bounds.push_back(computeHierarchyBounds(operands, sizeStart, getNumDims()));
}

LogicalResult air::RankOp::verify() {
  // RankOp may be nested inside air.launch (for multi-GPU parallelism),
  // but not inside air.segment, air.herd, or another air.rank.
  if ((*this)->getParentOfType<air::SegmentOp>() ||
      (*this)->getParentOfType<air::HerdOp>() ||
      (*this)->getParentOfType<air::RankOp>())
    return emitOpError("cannot be nested inside air.segment, air.herd, "
                       "or another air.rank");
  return success();
}

//
// SegmentOp
//

void air::SegmentOp::build(OpBuilder &builder, OperationState &result,
                           ValueRange asyncDependencies, ValueRange sizes,
                           ValueRange segmentOperands, bool isAsync,
                           ArrayRef<NamedAttribute> attrs) {

  result.addOperands(asyncDependencies);
  if (isAsync)
    result.addTypes(AsyncTokenType::get(builder.getContext()));
  result.addOperands(sizes);
  result.addOperands(segmentOperands);

  SmallVector<int32_t, 8> segmentSizes(3, 1);
  segmentSizes.front() = asyncDependencies.size();
  segmentSizes[1] = sizes.size();
  segmentSizes.back() = static_cast<int32_t>(segmentOperands.size());
  result.addAttribute(getOperandSegmentSizeAttr(),
                      builder.getDenseI32ArrayAttr(segmentSizes));

  for (auto attr : attrs)
    if (attr.getName() == getOperandSegmentSizeAttr())
      continue;
    else
      result.addAttribute(attr.getName(), attr.getValue());

  Region *r = result.addRegion();
  Block *body = new Block();
  for (Value v : sizes) {
    body->addArgument(v.getType(), builder.getUnknownLoc());
    body->addArgument(v.getType(), builder.getUnknownLoc());
  }
  for (Value v : segmentOperands) {
    body->addArgument(v.getType(), builder.getUnknownLoc());
  }
  r->push_back(body);
  air::SegmentOp::ensureTerminator(*r, builder, result.location);
}

void air::SegmentOp::build(OpBuilder &builder, OperationState &result,
                           ValueRange sizes, ValueRange segmentOperands) {

  build(builder, result, {}, sizes, segmentOperands, false);
}

void air::SegmentOp::print(OpAsmPrinter &p) {

  p << ' ';
  auto nameAttr = (*this)->getAttrOfType<StringAttr>(
      mlir::SymbolTable::getSymbolAttrName());
  if (nameAttr) {
    p.printSymbolName(nameAttr);
    p << ' ';
  }

  printAsyncDependencies(p, *this,
                         (getAsyncToken() ? getAsyncToken().getType() : Type()),
                         getAsyncDependencies());

  if (getNumDims()) {
    p << " unroll(";
    p.printOperands(getIds());
    p << ") in (";
    auto sizeArgs = getSize();
    auto sizeOpers = getSizeOperands();
    for (int i = 0, e = getNumDims(); i < e; i++) {
      if (i)
        p << ", ";
      p << sizeArgs[i] << "=";
      p << sizeOpers[i];
    }
    p << ")";
  }

  if (getNumKernelOperands()) {
    auto args = getKernelArguments();
    p << " args(";
    for (int i = 0, e = getNumKernelOperands(); i < e; i++) {
      if (i)
        p << ", ";
      p << args[i] << "=";
      p << getKernelOperand(i);
    }
    p << ") : ";
    for (int i = 0, e = getNumKernelOperands(); i < e; i++) {
      if (i)
        p << ", ";
      p << getKernelOperand(i).getType();
    }
  }

  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(),
      {getOperandSegmentSizeAttr(), mlir::SymbolTable::getSymbolAttrName()});
  p << ' ';
  if (nameAttr && getBody().front().getOperations().size() == 1)
    return;
  p.printRegion(getBody(), /*printEntryBlockArgs=*/false,
                /*printBlockTerminators=*/false);
}

ParseResult air::SegmentOp::parse(OpAsmParser &parser, OperationState &result) {

  SmallVector<OpAsmParser::UnresolvedOperand, 4> asyncDependencies;
  SmallVector<OpAsmParser::Argument, 4> tileArgs;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> tileSize;
  SmallVector<OpAsmParser::Argument, 4> tileSizeRef;

  StringAttr nameAttr;
  (void)parser.parseOptionalSymbolName(
      nameAttr, mlir::SymbolTable::getSymbolAttrName(), result.attributes);

  Type asyncTokenType = nullptr;
  if (parseAsyncDependencies(parser, asyncTokenType, asyncDependencies))
    return failure();
  if (asyncTokenType)
    result.addTypes(asyncTokenType);

  Type indexType = parser.getBuilder().getIndexType();

  auto tokenType = air::AsyncTokenType::get(parser.getBuilder().getContext());
  if (parser.resolveOperands(asyncDependencies, tokenType, result.operands))
    return failure();

  if (succeeded(parser.parseOptionalKeyword("unroll"))) {
    if (parser.parseArgumentList(tileArgs, OpAsmParser::Delimiter::Paren) ||
        parser.parseKeyword("in") ||
        parser.parseAssignmentList(tileSizeRef, tileSize))
      return failure();
    if (tileSize.size() != tileArgs.size())
      return parser.emitError(parser.getCurrentLocation(),
                              "expected one size per id");

    tileArgs.append(tileSizeRef);
    for (auto &a : tileArgs)
      a.type = indexType;

    if (parser.resolveOperands(tileSize, indexType, result.operands))
      return failure();
  }

  SmallVector<OpAsmParser::UnresolvedOperand, 4> kernelOperands;
  SmallVector<OpAsmParser::Argument, 4> kernelArguments;
  SmallVector<Type, 4> types;
  if (succeeded(parser.parseOptionalKeyword("args"))) {
    if (parser.parseAssignmentList(kernelArguments, kernelOperands))
      return failure();
    if (!kernelOperands.empty() && parser.parseColonTypeList(types))
      return failure();
    if (types.size() != kernelOperands.size())
      return parser.emitError(parser.getCurrentLocation(),
                              "expected one type per kernel operand");
  }

  for (int i = 0, e = kernelOperands.size(); i < e; i++) {
    kernelArguments[i].type = types[i];
    tileArgs.push_back(kernelArguments[i]);
    if (parser.resolveOperand(kernelOperands[i], types[i], result.operands))
      return failure();
  }

  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();

  Region *body = result.addRegion();
  auto regionResult = parser.parseOptionalRegion(*body, tileArgs);
  air::SegmentOp::ensureTerminator(*body, parser.getBuilder(), result.location);

  if (!regionResult.has_value()) {
    if (!nameAttr)
      return failure();
    for (auto ta : tileArgs)
      body->addArgument(ta.type, result.location);
  }

  SmallVector<int32_t, 8> segmentSizes(3, 1);
  segmentSizes.front() = asyncDependencies.size();
  segmentSizes[1] = tileSize.size();
  segmentSizes.back() = kernelOperands.size();
  result.addAttribute(getOperandSegmentSizeAttr(),
                      parser.getBuilder().getDenseI32ArrayAttr(segmentSizes));
  return success();
}

void air::SegmentOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                 MLIRContext *context) {
  patterns.add(canonicalizeHierarchyOpArgs<air::SegmentOp>);
  patterns.add(CanonicalizeAsyncOpDeps<air::SegmentOp>);
  patterns.add(CanonicalizeAsyncLoopCarriedDepsInRegion<air::SegmentOp>);
}

ArrayRef<BlockArgument> air::SegmentOp::getIds() {
  auto s = getBody().front().getArguments();
  auto n = getNumDims();
  return s.take_front(n);
}

ArrayRef<BlockArgument> air::SegmentOp::getSize() {
  auto s = getBody().front().getArguments();
  auto n = getNumDims();
  return s.slice(n, n);
}

OperandRange air::SegmentOp::getSizeOperands() {
  auto start = getAsyncDependencies().size();
  auto n = getNumDims();
  return getOperands().slice(start, n);
}

unsigned air::SegmentOp::getNumKernelOperands() {
  return getNumOperands() - getAsyncDependencies().size() - getNumDims();
}

OperandRange air::SegmentOp::getKernelOperands() {
  return getOperands().drop_front(getAsyncDependencies().size() + getNumDims());
}

Value air::SegmentOp::getKernelOperand(unsigned i) {
  return getOperand(getAsyncDependencies().size() + getNumDims() + i);
}

ArrayRef<BlockArgument> air::SegmentOp::getKernelArguments() {
  return getBody().front().getArguments().drop_front(getNumDims() * 2);
}

BlockArgument air::SegmentOp::getKernelArgument(unsigned i) {
  return getKernelArguments()[i];
}

unsigned air::SegmentOp::getNumDims() {
  auto size_attr_name = getOperandSegmentSizeAttr();
  auto size_attr = (*this)->getAttrOfType<DenseI32ArrayAttr>(size_attr_name);
  auto segment_sizes = size_attr.asArrayRef();
  return segment_sizes[1];
}

OperandRange air::SegmentOp::getEntrySuccessorOperands(RegionSuccessor succ) {
  if (succ.getSuccessor() == &getBody())
    return getKernelOperands();
  auto end = (*this)->operand_end();
  return OperandRange(end, end);
}
ValueRange air::SegmentOp::getSuccessorInputs(RegionSuccessor succ) {
  if (succ.getSuccessor() == &getBody())
    return ValueRange(getKernelArguments());
  return {};
}
void air::SegmentOp::getSuccessorRegions(
    RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  if (point.isParent())
    regions.push_back(RegionSuccessor(&getBody()));
  else
    regions.push_back(RegionSuccessor(getOperation()));
}
void air::SegmentOp::getRegionInvocationBounds(
    ArrayRef<Attribute> operands, SmallVectorImpl<InvocationBounds> &bounds) {
  bounds.push_back(computeHierarchyBounds(
      operands, getAsyncDependencies().size(), getNumDims()));
}

/// Utility function to verify that all memref.alloc operations within a region
/// have a memory space at least as local as the specified minimum.
/// For example, minMemorySpace=L2 means allocations must be L2 or L1;
/// minMemorySpace=L1 means allocations must be L1.
/// Returns failure if any alloc violates the constraint.
template <typename OpT>
static LogicalResult verifyAllocMemorySpace(OpT op,
                                            air::MemorySpace minMemorySpace,
                                            StringRef opName) {
  auto minVal = static_cast<uint32_t>(minMemorySpace);
  WalkResult result =
      op.getBody().walk([&](memref::AllocOp allocOp) -> WalkResult {
        auto memrefType = allocOp.getType();
        // Symmetric-heap allocations are always permitted regardless of the
        // enclosing scope's per-level constraint — they target HBM via the
        // GPU runtime, not the NPU memory hierarchy.
        if (isa_and_nonnull<air::SymmetricHeapMemorySpaceAttr>(
                memrefType.getMemorySpace()))
          return WalkResult::advance();
        unsigned memorySpace = memrefType.getMemorySpaceAsInt();

        // Verify that the memory space is at least as local as the minimum.
        // Higher numeric value = more local (L1=2 > L2=1 > L3=0).
        if (memorySpace < minVal) {
          if (auto actualEnum = air::symbolizeMemorySpace(memorySpace)) {
            allocOp.emitOpError() << "memref.alloc inside " << opName
                                  << " must have memory space >= "
                                  << stringifyMemorySpace(minMemorySpace)
                                  << ", but found memory space "
                                  << stringifyMemorySpace(*actualEnum);
          } else {
            allocOp.emitOpError()
                << "memref.alloc inside " << opName
                << " must have memory space >= "
                << stringifyMemorySpace(minMemorySpace)
                << ", but found numeric memory space " << memorySpace;
          }
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });

  if (result.wasInterrupted())
    return failure();

  return success();
}

/// Return the memref value accessed by a direct memory access operation (load,
/// store, vector transfer), or an empty Value if the op is not a direct memory
/// access.
/// This only covers low-level ops that become actual core load/store
/// instructions, not higher-level ops (linalg, DMA) that are lowered later.
static Value getDirectlyAccessedMemref(Operation *op) {
  return llvm::TypeSwitch<Operation *, Value>(op)
      .Case<memref::LoadOp>([](auto op) { return op.getMemRef(); })
      .Case<memref::StoreOp>([](auto op) { return op.getMemRef(); })
      .Case<affine::AffineLoadOp>([](auto op) { return op.getMemRef(); })
      .Case<affine::AffineStoreOp>([](auto op) { return op.getMemRef(); })
      .Case<vector::TransferReadOp>([](auto op) -> Value {
        return dyn_cast<MemRefType>(op.getBase().getType()) ? op.getBase()
                                                            : Value();
      })
      .Case<vector::TransferWriteOp>([](auto op) -> Value {
        return dyn_cast<MemRefType>(op.getBase().getType()) ? op.getBase()
                                                            : Value();
      })
      .Case<vector::LoadOp>([](auto op) { return op.getBase(); })
      .Case<vector::StoreOp>([](auto op) { return op.getBase(); })
      .Default([](Operation *) { return Value(); });
}

/// Verify that direct memory access operations inside an air.herd body only
/// reference memrefs with memory space >= minMemorySpace (L1). AIE core tiles
/// can only access their local L1 memory directly; non-local memory must be
/// staged via DMA. This checks low-level load/store and vector transfer ops
/// but not higher-level ops (linalg, memref.copy) that are lowered later.
///
/// Memrefs whose `memory_space` is `#air.symmetric_heap` are exempt: that
/// attribute marks GPU symmetric-heap (HBM) memory, which any kernel thread
/// can address directly via XGMI. The NPU per-level access constraint does
/// not apply.
static LogicalResult
verifyComputeMemoryAccess(air::HerdOp op, air::MemorySpace minMemorySpace) {
  auto minVal = static_cast<uint32_t>(minMemorySpace);
  WalkResult result = op.getBody().walk([&](Operation *innerOp) -> WalkResult {
    Value memref = getDirectlyAccessedMemref(innerOp);
    if (!memref)
      return WalkResult::advance();
    auto memrefType = dyn_cast<MemRefType>(memref.getType());
    if (!memrefType)
      return WalkResult::advance();
    // Skip the per-level check for symmetric-heap memrefs (GPU only): they
    // live in HBM and are reachable from kernel threads by direct addressing.
    if (isa_and_nonnull<air::SymmetricHeapMemorySpaceAttr>(
            memrefType.getMemorySpace()))
      return WalkResult::advance();
    unsigned memorySpace = memrefType.getMemorySpaceAsInt();
    if (memorySpace < minVal) {
      auto msStr = air::symbolizeMemorySpace(memorySpace)
                       ? std::string(stringifyMemorySpace(
                             *air::symbolizeMemorySpace(memorySpace)))
                       : std::to_string(memorySpace);
      innerOp->emitOpError()
          << "inside 'air.herd' accesses memref with memory_space " << msStr
          << "; AIE core tiles can only access "
          << stringifyMemorySpace(minMemorySpace)
          << " or more local memory directly. "
             "Use air.dma_memcpy_nd to stage data first.";
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });

  return failure(result.wasInterrupted());
}

LogicalResult air::SegmentOp::verify() {
  return verifyAllocMemorySpace(*this, air::MemorySpace::L2, "air.segment");
}

//
// HerdOp
//

void air::HerdOp::build(OpBuilder &builder, OperationState &result,
                        ValueRange asyncDependencies, ValueRange sizes,
                        ValueRange launchOperands, bool isAsync,
                        ArrayRef<NamedAttribute> attrs) {

  result.addOperands(asyncDependencies);
  if (isAsync)
    result.addTypes(AsyncTokenType::get(builder.getContext()));
  result.addOperands(sizes);
  result.addOperands(launchOperands);

  SmallVector<int32_t, 8> segmentSizes(3, 1);
  segmentSizes.front() = asyncDependencies.size();
  segmentSizes[1] = sizes.size();
  segmentSizes.back() = static_cast<int32_t>(launchOperands.size());
  result.addAttribute(getOperandSegmentSizeAttr(),
                      builder.getDenseI32ArrayAttr(segmentSizes));

  for (auto attr : attrs)
    if (attr.getName() == getOperandSegmentSizeAttr())
      continue;
    else
      result.addAttribute(attr.getName(), attr.getValue());

  Region *r = result.addRegion();
  Block *body = new Block();
  for (Value v : sizes) {
    body->addArgument(v.getType(), builder.getUnknownLoc());
    body->addArgument(v.getType(), builder.getUnknownLoc());
  }
  for (Value v : launchOperands) {
    body->addArgument(v.getType(), builder.getUnknownLoc());
  }
  r->push_back(body);
  air::HerdOp::ensureTerminator(*r, builder, result.location);
}

void air::HerdOp::build(OpBuilder &builder, OperationState &result,
                        ValueRange sizes, ValueRange launchOperands) {

  build(builder, result, {}, sizes, launchOperands);
}

void air::HerdOp::print(OpAsmPrinter &p) {

  p << ' ';

  auto nameAttr = (*this)->getAttrOfType<StringAttr>(
      mlir::SymbolTable::getSymbolAttrName());
  if (nameAttr) {
    p.printSymbolName(nameAttr);
    p << ' ';
  }

  printAsyncDependencies(p, *this,
                         (getAsyncToken() ? getAsyncToken().getType() : Type()),
                         getAsyncDependencies());
  p << " tile (";
  p.printOperands(getIds());
  p << ") in (";
  auto sizeArgs = getSize();
  auto sizeOpers = getSizeOperands();
  for (int i = 0, e = getNumDims(); i < e; i++) {
    if (i)
      p << ", ";
    p << sizeArgs[i] << "=";
    p << sizeOpers[i];
  }
  p << ")";

  if (getNumKernelOperands()) {
    auto args = getKernelArguments();
    p << " args(";
    for (int i = 0, e = getNumKernelOperands(); i < e; i++) {
      if (i)
        p << ", ";
      p << args[i] << "=";
      p << getKernelOperand(i);
    }
    p << ") : ";
    for (int i = 0, e = getNumKernelOperands(); i < e; i++) {
      if (i)
        p << ", ";
      p << getKernelOperand(i).getType();
    }
  }

  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(),
      {getOperandSegmentSizeAttr(), mlir::SymbolTable::getSymbolAttrName()});
  p << ' ';
  if (nameAttr && getBody().front().getOperations().size() == 1)
    return;
  p.printRegion(getBody(), /*printEntryBlockArgs=*/false,
                /*printBlockTerminators=*/false);
}

ParseResult air::HerdOp::parse(OpAsmParser &parser, OperationState &result) {

  SmallVector<OpAsmParser::UnresolvedOperand, 4> asyncDependencies;
  SmallVector<OpAsmParser::Argument, 4> tileArgs;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> tileSize;
  SmallVector<OpAsmParser::Argument, 4> tileSizeRef;

  StringAttr nameAttr;
  (void)parser.parseOptionalSymbolName(
      nameAttr, mlir::SymbolTable::getSymbolAttrName(), result.attributes);

  Type asyncTokenType = nullptr;
  if (parseAsyncDependencies(parser, asyncTokenType, asyncDependencies))
    return failure();
  if (asyncTokenType)
    result.addTypes(asyncTokenType);

  if (parser.parseKeyword("tile"))
    return failure();

  if (parser.parseArgumentList(tileArgs, OpAsmParser::Delimiter::Paren) ||
      parser.parseKeyword("in") ||
      parser.parseAssignmentList(tileSizeRef, tileSize))
    return failure();
  if (tileSize.size() != tileArgs.size())
    return parser.emitError(parser.getCurrentLocation(),
                            "expected one size per id");

  Type indexType = parser.getBuilder().getIndexType();

  tileArgs.append(tileSizeRef);
  for (auto &a : tileArgs)
    a.type = indexType;

  auto tokenType = AsyncTokenType::get(parser.getBuilder().getContext());
  if (parser.resolveOperands(asyncDependencies, tokenType, result.operands))
    return failure();
  if (parser.resolveOperands(tileSize, indexType, result.operands))
    return failure();

  SmallVector<OpAsmParser::UnresolvedOperand, 4> kernelOperands;
  SmallVector<OpAsmParser::Argument, 4> kernelArguments;
  SmallVector<Type, 4> types;
  if (succeeded(parser.parseOptionalKeyword("args"))) {
    if (parser.parseAssignmentList(kernelArguments, kernelOperands))
      return failure();
    if (!kernelOperands.empty() && parser.parseColonTypeList(types))
      return failure();
    if (types.size() != kernelOperands.size())
      return parser.emitError(parser.getCurrentLocation(),
                              "expected one type per kernel operand");
  }

  for (int i = 0, e = kernelOperands.size(); i < e; i++) {
    kernelArguments[i].type = types[i];
    tileArgs.push_back(kernelArguments[i]);
    if (parser.resolveOperand(kernelOperands[i], types[i], result.operands))
      return failure();
  }

  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();

  Region *body = result.addRegion();

  auto regionResult = parser.parseOptionalRegion(*body, tileArgs);
  air::HerdOp::ensureTerminator(*body, parser.getBuilder(), result.location);

  if (!regionResult.has_value()) {
    if (!nameAttr)
      return failure();
    for (auto ta : tileArgs)
      body->addArgument(ta.type, result.location);
  }

  SmallVector<int32_t, 8> segmentSizes(3, 1);
  segmentSizes.front() = asyncDependencies.size();
  segmentSizes[1] = tileSize.size();
  segmentSizes.back() = kernelOperands.size();
  result.addAttribute(getOperandSegmentSizeAttr(),
                      parser.getBuilder().getDenseI32ArrayAttr(segmentSizes));
  return success();
}

void air::HerdOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                              MLIRContext *context) {
  patterns.add(canonicalizeHierarchyOpArgs<HerdOp>);
  patterns.add(CanonicalizeAsyncOpDeps<HerdOp>);
  patterns.add(CanonicalizeAsyncLoopCarriedDepsInRegion<HerdOp>);
}

ArrayRef<BlockArgument> air::HerdOp::getIds() {
  auto s = getBody().front().getArguments();
  auto n = getNumDims();
  return s.take_front(n);
}

ArrayRef<BlockArgument> air::HerdOp::getSize() {
  auto s = getBody().front().getArguments();
  auto n = getNumDims();
  return s.slice(n, n);
}

OperandRange air::HerdOp::getSizeOperands() {
  auto start = getAsyncDependencies().size();
  auto n = getNumDims();
  return getOperands().slice(start, n);
}

unsigned air::HerdOp::getNumKernelOperands() {
  return getNumOperands() - getAsyncDependencies().size() - getNumDims();
}

OperandRange air::HerdOp::getKernelOperands() {
  return getOperands().drop_front(getAsyncDependencies().size() + getNumDims());
}

Value air::HerdOp::getKernelOperand(unsigned i) {
  return getOperand(getAsyncDependencies().size() + getNumDims() + i);
}

ArrayRef<BlockArgument> air::HerdOp::getKernelArguments() {
  return getBody().front().getArguments().drop_front(getNumDims() * 2);
}

BlockArgument air::HerdOp::getKernelArgument(unsigned i) {
  return getKernelArguments()[i];
}

unsigned air::HerdOp::getNumDims() {
  auto size_attr_name = getOperandSegmentSizeAttr();
  auto size_attr = (*this)->getAttrOfType<DenseI32ArrayAttr>(size_attr_name);
  auto segment_sizes = size_attr.asArrayRef();
  return segment_sizes[1];
}

OperandRange air::HerdOp::getEntrySuccessorOperands(RegionSuccessor succ) {
  if (succ.getSuccessor() == &getBody())
    return getKernelOperands();
  auto end = (*this)->operand_end();
  return OperandRange(end, end);
}
ValueRange air::HerdOp::getSuccessorInputs(RegionSuccessor succ) {
  if (succ.getSuccessor() == &getBody())
    return ValueRange(getKernelArguments());
  return {};
}
void air::HerdOp::getSuccessorRegions(
    RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  if (point.isParent())
    regions.push_back(RegionSuccessor(&getBody()));
  else
    regions.push_back(RegionSuccessor(getOperation()));
}
void air::HerdOp::getRegionInvocationBounds(
    ArrayRef<Attribute> operands, SmallVectorImpl<InvocationBounds> &bounds) {
  bounds.push_back(computeHierarchyBounds(
      operands, getAsyncDependencies().size(), getNumDims()));
}

uint64_t air::HerdOp::getNumCols() {
  auto cols = getSizeOperands()[0].getDefiningOp();
  return cast<arith::ConstantIndexOp>(cols).value();
}

uint64_t air::HerdOp::getNumRows() {
  auto rows = getSizeOperands()[1].getDefiningOp();
  return cast<arith::ConstantIndexOp>(rows).value();
}

LogicalResult air::HerdOp::verify() {
  if (failed(verifyAllocMemorySpace(*this, air::MemorySpace::L1, "air.herd")))
    return failure();
  return verifyComputeMemoryAccess(*this, air::MemorySpace::L1);
}

//
// Asynchronous execute
//

// Mirror body effects up to the execute op. Inner Allocate effects on
// yielded values get retargeted to the outer result so alias analysis
// can prove distinct execute-yielded memrefs NoAlias. Inner ops with no
// declared effects fall back to conservative R+W+Free unless upstream
// can prove them effect-free.
// The values an air.execute returns after its token are those its terminator
// yields.
LogicalResult air::ExecuteOp::verify() {
  Block &body = getBody();
  if (!body.mightHaveTerminator())
    return emitOpError("body has no terminator");
  TypeRange yielded = body.getTerminator()->getOperandTypes();
  TypeRange returned = TypeRange(getOperation()->getResultTypes()).drop_front();
  if (yielded.size() != returned.size())
    return emitOpError("returns ")
           << returned.size()
           << " value(s) after its token, but its terminator "
           << "yields " << yielded.size();
  for (auto [i, pair] : llvm::enumerate(llvm::zip(returned, yielded)))
    if (std::get<0>(pair) != std::get<1>(pair))
      return emitOpError("result #")
             << i + 1 << " has type " << std::get<0>(pair)
             << ", but its terminator yields " << std::get<1>(pair);
  return success();
}

void air::ExecuteOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  if (getBody().empty())
    return;
  llvm::SmallDenseMap<Value, OpResult> yieldToResult;
  if (auto execTerm = dyn_cast_if_present<air::ExecuteTerminatorOp>(
          getBody().getTerminator())) {
    unsigned numYields = execTerm->getNumOperands();
    unsigned firstYieldResult = getNumResults() - numYields;
    for (unsigned i = 0; i < numYields; ++i)
      yieldToResult[execTerm->getOperand(i)] =
          cast<OpResult>(getResult(firstYieldResult + i));
  }
  bool sawUnknownOp = false;
  getBody().walk([&](Operation *inner) {
    if (inner == getBody().getTerminator())
      return;
    auto effectOp = dyn_cast<MemoryEffectOpInterface>(inner);
    if (!effectOp) {
      if (mlir::isMemoryEffectFree(inner))
        return;
      sawUnknownOp = true;
      return;
    }
    SmallVector<MemoryEffects::EffectInstance> innerEffects;
    effectOp.getEffects(innerEffects);
    for (auto &e : innerEffects) {
      if (isa<MemoryEffects::Allocate>(e.getEffect())) {
        Value v = e.getValue();
        auto it = v ? yieldToResult.find(v) : yieldToResult.end();
        if (it != yieldToResult.end())
          effects.emplace_back(e.getEffect(), it->second, e.getResource());
      } else {
        effects.emplace_back(e.getEffect(), e.getResource());
      }
    }
  });
  if (sawUnknownOp) {
    effects.emplace_back(MemoryEffects::Read::get(),
                         SideEffects::DefaultResource::get());
    effects.emplace_back(MemoryEffects::Write::get(),
                         SideEffects::DefaultResource::get());
    effects.emplace_back(MemoryEffects::Free::get(),
                         SideEffects::DefaultResource::get());
  }
}

static LogicalResult FoldExecute(air::ExecuteOp op, PatternRewriter &rewriter) {

  // if the terminator is the only thing in the ExecuteOp,
  // and the op is unused, then it can be removed.
  auto &body = op.getRegion().front();
  auto et = body.getTerminator();
  if (op.use_empty() && body.getOperations().size() == 1) {
    rewriter.eraseOp(op);
    return success();
  }

  // replace returns of (1) constants with the constant, and (2) values not
  // defined within the execute with its original value
  int idx = 0;
  for (auto v : et->getOperands()) {
    idx++;
    if (op.getResult(idx).use_empty())
      continue;
    if (!op.getRegion().isAncestor(v.getParentRegion())) {
      rewriter.replaceAllUsesWith(op.getResult(idx), v);
      return success();
    }
    if (auto constOp =
            dyn_cast_if_present<arith::ConstantOp>(v.getDefiningOp())) {
      rewriter.replaceAllUsesWith(op.getResult(idx),
                                  rewriter.clone(*constOp)->getResult(0));
      return success();
    }
  }

  // if any of the results are used, return failure()
  for (auto v : op->getResults().drop_front())
    if (!v.use_empty())
      return failure();

  // if we get here then only the async token result has uses.

  // ExecuteOp::getEffects mirrors body effects up; an inner Write or any
  // unknown-effect op blocks folding.
  if (mlir::mightHaveEffect<MemoryEffects::Write>(op))
    return failure();

  // if there are extra results than async token, and none of them are used,
  // then replace the execute with a wait_all no-op.
  if (op->getNumResults() > 1) {
    op.getResult(0).replaceAllUsesWith(
        air::WaitAllOp::create(rewriter, op->getLoc(),
                               op->getResult(0).getType(), op->getOperands())
            .getResult(0));
    rewriter.eraseOp(op);
    return success();
  }

  return failure();
}

void air::ExecuteOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                 MLIRContext *context) {
  patterns.add(FoldExecute);
  patterns.add(CanonicalizeAsyncOpDeps<ExecuteOp>);
  patterns.add(CanonicalizeAsyncLoopCarriedDepsInRegion<ExecuteOp>);
}

//
// WaitAllOp
//

static LogicalResult FoldWaitAll(air::WaitAllOp op, PatternRewriter &rewriter) {

  // Erase wait_all with no operands and no uses
  if (op.use_empty() && !op->getOperands().size()) {
    rewriter.eraseOp(op);
    return success();
  }

  // If async wait_all has a single operand, forward it to any uses
  if (op.getAsyncDependencies().size() == 1 && op.getResults().size() == 1) {
    rewriter.replaceOp(op, op.getAsyncDependencies()[0]);
    return success();
  }

  // If all of async wait_all's users have AsyncOpInterface, fold it into its
  // users
  if (op.getResults().size() == 1 &&
      llvm::all_of(op.getResults().front().getUsers(), [](Operation *user) {
        return isa_and_present<air::AsyncOpInterface>(user);
      })) {
    SmallVector<Operation *> users;
    for (auto user : op.getResults().front().getUsers()) {
      users.push_back(user);
    }
    for (auto user : users) {
      air::AsyncOpInterface asyncUser =
          dyn_cast_if_present<air::AsyncOpInterface>(user);
      for (int i = asyncUser.getAsyncDependencies().size() - 1; i >= 0; i--) {
        if (asyncUser.getAsyncDependencies()[i] == op.getResults().front())
          asyncUser.eraseAsyncDependency(i);
      }
      for (auto dep : op.getAsyncDependencies())
        asyncUser.addAsyncDependency(dep);
    }
    rewriter.eraseOp(op);
    return success();
  }

  return failure();
}

void air::WaitAllOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                 MLIRContext *context) {
  patterns.add(FoldWaitAll);
  patterns.add(CanonicalizeAsyncOpDeps<air::WaitAllOp>);
}

// Get strides from MemRefType.
static SmallVector<Value> extractStridesFromMemrefType(MemRefType memrefTy,
                                                       OpBuilder &builder) {
  SmallVector<Value> strides;
  int64_t offset;
  SmallVector<int64_t, 4> layout_strides;
  auto successStrides = memrefTy.getStridesAndOffset(layout_strides, offset);
  if (failed(successStrides)) {
    llvm::outs() << "Failed to get strides\n";
    return strides;
  }

  for (auto s : layout_strides)
    strides.push_back(getValueOrCreateConstantIndexOp(
        builder, builder.getUnknownLoc(), builder.getIndexAttr(s)));

  return strides;
}

// Get sizes from MemRefType.
static SmallVector<Value> extractSizesFromMemrefType(MemRefType memrefTy,
                                                     OpBuilder &builder) {
  SmallVector<Value> sizes;
  for (auto s : memrefTy.getShape())
    sizes.push_back(getValueOrCreateConstantIndexOp(
        builder, builder.getUnknownLoc(), builder.getIndexAttr(s)));
  return sizes;
}

// Check if the access pattern represents the default (contiguous, row-major)
// data access pattern.
static bool isDefaultDataAccessPattern(ArrayRef<OpFoldResult> memcpy_sizes,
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
    if (!stepsize)
      return false;
    auto wrap = mlir::getConstantIntValue(memcpy_sizes[i]);
    if (!wrap)
      return false;
    if (*wrap == 1 && *stepsize == 0)
      continue; // dummy dimension.
    if (static_cast<uint64_t>(*stepsize) != stride_factor)
      return false;
    stride_factor *= static_cast<uint64_t>(*wrap);
  }
  return true;
}

// Check if the volume of sizes equals the volume of the memref.
// Return true if equal, and return false if any size value is not constant,
// or memref shape isn't static.
static bool isVolumeEqualToMemrefVolume(ArrayRef<OpFoldResult> memcpy_sizes,
                                        BaseMemRefType memref) {
  if (!memref.hasStaticShape())
    return false;
  std::optional<SmallVector<int64_t>> sizes =
      getConstantIntValues(memcpy_sizes);
  return sizes && llvm::product_of(*sizes) == memref.getNumElements();
}

static LogicalResult canonicalizeEmptyLists(SmallVector<Value> &offsets,
                                            SmallVector<Value> &sizes,
                                            SmallVector<Value> &strides,
                                            BaseMemRefType memref) {
  // Check if the access pattern represents the default (contiguous, row-major)
  // data access pattern. If so, clear all lists to their canonical empty form.
  if (offsets.empty() && sizes.empty() && strides.empty())
    return failure();
  if (isDefaultDataAccessPattern(getAsOpFoldResult(sizes),
                                 getAsOpFoldResult(strides)) &&
      isVolumeEqualToMemrefVolume(getAsOpFoldResult(sizes), memref)) {
    offsets.clear();
    sizes.clear();
    strides.clear();
    return success();
  }
  return failure();
}

static LogicalResult canonicalizeAIRDmaOperands(OpBuilder builder,
                                                SmallVector<Value> &offsets,
                                                SmallVector<Value> &sizes,
                                                SmallVector<Value> &strides,
                                                MemRefType memref) {
  // Increase vector sizes up to memref size. When offsets, sizes and strides
  // are all empty, then it implies that the whole memref is accessed in the
  // default order.
  auto loc = builder.getUnknownLoc();
  auto max_dim_size =
      std::max(std::max(offsets.size(), sizes.size()), strides.size());
  auto target_dim_size = max_dim_size;
  if (max_dim_size && offsets.size() < target_dim_size) {
    for (unsigned i = offsets.size(); i < target_dim_size; i++) {
      offsets.insert(offsets.begin(),
                     getValueOrCreateConstantIndexOp(builder, loc,
                                                     builder.getIndexAttr(0)));
    }
  }
  if (max_dim_size && sizes.size() < target_dim_size) {
    for (unsigned i = sizes.size(); i < target_dim_size; i++) {
      sizes.insert(sizes.begin(), getValueOrCreateConstantIndexOp(
                                      builder, loc, builder.getIndexAttr(1)));
    }
  }
  int memref_size = 1;
  for (auto size : memref.getShape())
    memref_size *= size;
  if (max_dim_size && strides.size() < target_dim_size) {
    for (unsigned i = strides.size(); i < target_dim_size; i++) {
      strides.insert(strides.begin(),
                     getValueOrCreateConstantIndexOp(
                         builder, loc, builder.getIndexAttr(memref_size)));
    }
  }

  if (offsets.size() != sizes.size() || sizes.size() != strides.size())
    return failure();

  return success();
}

/// Combine mixed offsets with existing offsets and strides in-place:
///   offsets[i] = sourceOffset[i] + opOffset[i] *
///   (applyStrideWhenFoldingOffsets ? stride[i] : 1)
///
/// This function handles offset composition for memref operations like subview
/// and reinterpret_cast.
/// - When applyStrideWhenFoldingOffsets=true: applies stride scaling (for
/// reinterpret_cast/subview)
/// - When applyStrideWhenFoldingOffsets=false: no stride scaling (for air
/// offset folding)
/// - Folds fully-static cases to index constants
/// - Uses affine.apply when stride is a known constant (to keep it affine)
/// - Falls back to arith ops for general dynamic cases
static void combineMixedOffsetsInPlace(
    mlir::PatternRewriter &rewriter, SmallVector<OpFoldResult> mixedOffsets,
    SmallVectorImpl<mlir::Value> &offsets, ArrayRef<mlir::Value> strides,
    bool applyStrideWhenFoldingOffsets = false) {

  const auto loc = rewriter.getUnknownLoc();
  if (offsets.size() != strides.size() || offsets.size() != mixedOffsets.size())
    llvm::reportFatalInternalError("combineMixedOffsetsInPlace: offsets, "
                                   "strides and mixed offsets differ in rank");

  auto makeIndexCst = [&](int64_t v) -> Value {
    return getValueOrCreateConstantIndexOp(rewriter, loc,
                                           rewriter.getIndexAttr(v));
  };

  auto addExprToExpr = [](AffineExpr &exprA, AffineExpr exprB) {
    exprA = (exprA) ? (exprA + exprB) : (exprB);
    return;
  };

  for (auto it : llvm::enumerate(mixedOffsets)) {
    const unsigned i = it.index();
    OpFoldResult opOffset = it.value();
    Value sourceOffset = offsets[i];
    Value sourceStride = strides[i];

    // Static opOffset?
    Attribute opOffsetAttr = llvm::dyn_cast_if_present<Attribute>(opOffset);

    // Try to read constants from Value-typed sourceOffset/sourceStride.
    auto sourceOffsetConst = getConstantIntValue(sourceOffset);
    auto sourceStrideConst = getConstantIntValue(sourceStride);
    // Case 1: everything static -> fold to a constant Value and overwrite.
    if (opOffsetAttr && sourceOffsetConst && sourceStrideConst) {
      auto opOff = mlir::cast<IntegerAttr>(opOffsetAttr).getInt();
      auto srcOff = *sourceOffsetConst;
      auto srcStr = *sourceStrideConst;
      offsets[i] = makeIndexCst(opOff * srcStr + srcOff);
      continue;
    }

    // Case 2: stride is a known constant -> use affine.apply.
    if (sourceStrideConst) {
      AffineExpr expr, newExpr;
      SmallVector<Value> affineOperands;

      // Start with sourceOffset (const or symbol).
      if (sourceOffsetConst) {
        newExpr = rewriter.getAffineConstantExpr(*sourceOffsetConst);
      } else {
        newExpr = rewriter.getAffineSymbolExpr(affineOperands.size());
        affineOperands.push_back(sourceOffset);
      }
      addExprToExpr(expr, newExpr);

      // Add opOffset * strideConst.
      newExpr = AffineExpr();
      int64_t k = (applyStrideWhenFoldingOffsets) ? *sourceStrideConst : 1;
      if (opOffsetAttr) {
        newExpr = rewriter.getAffineConstantExpr(
            mlir::cast<IntegerAttr>(opOffsetAttr).getInt() * k);
      } else {
        newExpr = rewriter.getAffineSymbolExpr(affineOperands.size()) * k;
        affineOperands.push_back(mlir::cast<Value>(opOffset));
      }
      addExprToExpr(expr, newExpr);

      AffineMap map = AffineMap::get(/*dimCount=*/0,
                                     /*symCount=*/affineOperands.size(), expr);
      offsets[i] =
          affine::AffineApplyOp::create(rewriter, loc, map, affineOperands)
              .getResult();
      continue;
    }

    // Case 3: general dynamic -> arith: sourceOffset + opOffset * sourceStride.
    Value mulTerm;
    if (opOffsetAttr) {
      Value opOffCst =
          makeIndexCst(mlir::cast<IntegerAttr>(opOffsetAttr).getInt());
      mulTerm = arith::MulIOp::create(rewriter, loc, opOffCst, sourceStride);
    } else {
      Value opOffsetVal = mlir::cast<Value>(opOffset);
      mulTerm = arith::MulIOp::create(rewriter, loc, opOffsetVal, sourceStride);
    }
    offsets[i] = arith::AddIOp::create(rewriter, loc, sourceOffset, mulTerm);
  }
}

/// Combine a reinterpret_cast's offset with the first dimension's existing
/// offset:
///   offsets[0] = sourceOffset[0] + reinterpretCastOffset
///
/// - Folds fully-static cases to an index constant.
/// - Falls back to arith ops otherwise.
static void
combineReinterpretCastOffsetInPlace(mlir::PatternRewriter &rewriter,
                                    memref::ReinterpretCastOp reinterpretCastOp,
                                    SmallVectorImpl<mlir::Value> &offsets,
                                    ArrayRef<mlir::Value> strides) {

  combineMixedOffsetsInPlace(rewriter, reinterpretCastOp.getMixedOffsets(),
                             offsets, strides,
                             /*applyStrideWhenFoldingOffsets*/ true);
}

/// Combine a subview's op offset with its source offset/stride in-place:
///   offsets[i] = sourceOffset[i] + opOffset[i] * stride[i]
///
/// - Folds fully-static cases to an index constant.
/// - Uses affine.apply when the stride is a known constant (to keep it affine).
/// - Falls back to arith ops otherwise.
template <typename SubViewLikeOp>
static void combineSubviewOffsetsInPlace(mlir::PatternRewriter &rewriter,
                                         SubViewLikeOp subviewOp,
                                         SmallVectorImpl<mlir::Value> &offsets,
                                         ArrayRef<mlir::Value> strides) {

  combineMixedOffsetsInPlace(rewriter, subviewOp.getMixedOffsets(), offsets,
                             strides, /*applyStrideWhenFoldingOffsets*/ true);
}

// Collect the chain of memref ops that produce `memref`, outermost first.
// Returns an empty vector if `memref` is not produced by a composable chain.
// Shared by ComposeMemrefOp and by the cheap pre-check the canonicalization
// patterns run before materializing any index Values.
static std::vector<Operation *> getComposableMemrefChain(Value memref) {
  std::vector<Operation *> memrefOpVec;
  Operation *defop = memref.getDefiningOp();
  bool exit = false;
  while (defop && !exit) {
    if (auto transposeOp = dyn_cast_if_present<memref::TransposeOp>(defop)) {
      memrefOpVec.push_back(defop);
      defop = transposeOp.getIn().getDefiningOp();
    } else if (auto castOp = dyn_cast_if_present<memref::CastOp>(defop)) {
      memrefOpVec.push_back(defop);
      defop = castOp.getSource().getDefiningOp();
    } else if (auto viewLikeOp =
                   dyn_cast_if_present<ViewLikeOpInterface>(defop)) {
      memrefOpVec.push_back(defop);
      defop = viewLikeOp.getViewSource().getDefiningOp();
    } else
      exit = true;
  }
  // Built with push_back, so reverse to get outermost-first order.
  std::reverse(memrefOpVec.begin(), memrefOpVec.end());
  return memrefOpVec;
}

// Cheap check for whether the Compose/canonicalize-empty-lists rewrite below
// would change anything, evaluated on the mixed lists.
//
// This must be run *before* materializing the access pattern into index
// Values. getValueOrCreateConstantIndexOp inserts an arith.constant for every
// statically-known entry, so materializing first and only then discovering
// there is nothing to do leaves dead constants behind on every attempt. The
// greedy rewrite driver then sees the IR change on each sweep and never
// reaches a fixpoint -- an outright hang, not just wasted work.
// Whether composing `chain` may turn the offset of a dim it drops (by a
// rank-reducing subview, or a unit dim a collapse_shape folds) into a leading
// unit dim, which ComposeMemrefOp only does for an implicit access pattern.
static bool chainMayDropOffsetDims(ArrayRef<Operation *> chain) {
  auto subview = dyn_cast<memref::SubViewOp>(chain.front());
  if (!subview || llvm::all_of(subview.getMixedOffsets(), [](OpFoldResult o) {
        return isConstantIntValue(o, 0);
      }))
    return false;
  if (subview.getDroppedDims().any())
    return true;
  return llvm::any_of(chain, [](Operation *op) {
    auto collapse = dyn_cast<memref::CollapseShapeOp>(op);
    if (!collapse)
      return false;
    return llvm::any_of(
        collapse.getReassociationIndices(), [&](ReassociationIndices g) {
          return llvm::count_if(g,
                                [&](int64_t d) {
                                  return collapse.getSrcType().getDimSize(d) ==
                                         1;
                                }) > 0 &&
                 g.size() > 1;
        });
  });
}

// Whether an explicit access pattern through `chain` cannot be composed
// because the view's layout strides are not static. The view's offsets are in
// units of its layout strides and the pattern's in units of its own strides,
// so composing has to convert between them. Only matters when an offset in the
// chain is not 0. Does not modify the IR.
static bool chainLayoutUnknown(ArrayRef<Operation *> chain) {
  bool anyOffset = llvm::any_of(chain, [](Operation *op) {
    auto o = dyn_cast<OffsetSizeAndStrideOpInterface>(op);
    return o && llvm::any_of(o.getMixedOffsets(), [](OpFoldResult x) {
             return !isConstantIntValue(x, 0);
           });
  });
  if (!anyOffset)
    return false;
  auto sinkTy = dyn_cast<MemRefType>(chain.back()->getResultTypes().front());
  SmallVector<int64_t> layout;
  int64_t layoutOffset;
  return !sinkTy || failed(sinkTy.getStridesAndOffset(layout, layoutOffset)) ||
         ShapedType::isDynamicShape(layout);
}

// Whether composing `chain` would fold a subview whose step is not 1 in a way
// ComposeMemrefOp does not support: anywhere but at the front of the chain;
// at the front, with an explicit access pattern, followed by an op that does
// not keep each dim's step, or with a dynamic step or source layout. Only
// matters when an offset in the chain is not 0. Checked without touching the
// IR, so a pattern can bail out before materializing anything.
static bool chainHasUnsupportedSteps(ArrayRef<Operation *> chain,
                                     bool explicitPattern) {
  auto unitSteps = [](memref::SubViewOp sv) {
    return llvm::all_of(sv.getStaticStrides(),
                        [](int64_t st) { return st == 1; });
  };
  bool anyOffset = llvm::any_of(chain, [](Operation *op) {
    auto o = dyn_cast<OffsetSizeAndStrideOpInterface>(op);
    return o && llvm::any_of(o.getMixedOffsets(), [](OpFoldResult x) {
             return !isConstantIntValue(x, 0);
           });
  });
  if (!anyOffset)
    return false;
  for (Operation *op : llvm::drop_begin(chain))
    if (auto sv = dyn_cast<memref::SubViewOp>(op); sv && !unitSteps(sv))
      return true;
  auto front = dyn_cast<memref::SubViewOp>(chain.front());
  if (!front || unitSteps(front))
    return false;
  if (explicitPattern)
    return true;
  if (!llvm::all_of(llvm::drop_begin(chain), [](Operation *op) {
        return isa<memref::CastOp, memref::TransposeOp, memref::ExpandShapeOp,
                   memref::CollapseShapeOp, memref::SubViewOp>(op);
      }))
    return true;
  SmallVector<int64_t> srcStrides;
  int64_t srcOffset;
  return ShapedType::isDynamicShape(front.getStaticStrides()) ||
         failed(front.getSourceType().getStridesAndOffset(srcStrides,
                                                          srcOffset)) ||
         ShapedType::isDynamicShape(srcStrides);
}

// Whether ComposeMemrefOp can fold `chain` into an access pattern; explicit
// when the op lists any offsets, sizes or strides. Does not modify the IR.
static bool chainComposable(ArrayRef<Operation *> chain, bool explicitPattern) {
  return !chain.empty() &&
         !(explicitPattern && chainMayDropOffsetDims(chain)) &&
         !(explicitPattern && chainLayoutUnknown(chain)) &&
         !chainHasUnsupportedSteps(chain, explicitPattern);
}

static bool memcpyAccessPatternNeedsRewrite(Value memref,
                                            ArrayRef<OpFoldResult> offsets,
                                            ArrayRef<OpFoldResult> sizes,
                                            ArrayRef<OpFoldResult> strides) {
  // Mirrors ComposeMemrefOp's early exits, and its refusal to add leading
  // unit dims to an explicit access pattern.
  std::vector<Operation *> chain = getComposableMemrefChain(memref);
  bool explicitPattern = !offsets.empty() || !sizes.empty() || !strides.empty();
  if (chainComposable(chain, explicitPattern))
    return true;
  // Mirrors canonicalizeEmptyLists.
  if (offsets.empty() && sizes.empty() && strides.empty())
    return false;
  auto memrefTy = llvm::dyn_cast_if_present<BaseMemRefType>(memref.getType());
  if (!memrefTy)
    return false;
  return isDefaultDataAccessPattern(sizes, strides) &&
         isVolumeEqualToMemrefVolume(sizes, memrefTy);
}

// Rewrite `offsets` (in the coordinates of a view chain's source, one per dim
// of the access pattern) into units of `strides` (the pattern's strides, the
// source's layout strides times `steps`). For a dim of step s and a constant
// offset o: o / s, with (o mod s) times the source stride carried into the dim
// of stride 1. An offset that cannot be placed so (dynamic, or no dim of
// stride 1) becomes a leading unit dim with the source stride, appended to
// `leadOffsets`/`leadStrides`. Fails for a dynamic step or stride.
static LogicalResult
scaleOffsetsBySteps(PatternRewriter &rewriter, Location loc,
                    SmallVectorImpl<Value> &offsets, ArrayRef<Value> steps,
                    ArrayRef<Value> strides,
                    SmallVectorImpl<Value> &leadOffsets,
                    SmallVectorImpl<int64_t> &leadStrides) {
  if (offsets.size() != steps.size() || offsets.size() != strides.size())
    return failure();
  auto cst = [&](int64_t v) {
    return getValueOrCreateConstantIndexOp(rewriter, loc,
                                           rewriter.getIndexAttr(v));
  };
  int64_t carry = 0;
  for (unsigned i = 0; i < offsets.size(); ++i) {
    if (isConstantIntValue(steps[i], 1) || isConstantIntValue(offsets[i], 0))
      continue;
    auto step = getConstantIntValue(steps[i]);
    auto stride = getConstantIntValue(strides[i]);
    if (!step || !stride || *step <= 0 || *stride % *step)
      return failure();
    int64_t srcStride = *stride / *step;
    if (auto off = getConstantIntValue(offsets[i])) {
      offsets[i] = cst(*off / *step);
      carry += (*off % *step) * srcStride;
      continue;
    }
    leadOffsets.push_back(offsets[i]);
    leadStrides.push_back(srcStride);
    offsets[i] = cst(0);
  }
  if (carry == 0)
    return success();
  for (unsigned i = 0; i < offsets.size(); ++i) {
    if (!isConstantIntValue(strides[i], 1))
      continue;
    if (auto off = getConstantIntValue(offsets[i])) {
      offsets[i] = cst(*off + carry);
      return success();
    }
  }
  leadOffsets.push_back(cst(carry));
  leadStrides.push_back(1);
  return success();
}

static LogicalResult ComposeMemrefOp(Value memref, PatternRewriter &rewriter,
                                     Value &input_memref,
                                     SmallVector<Value> &offsets,
                                     SmallVector<Value> &sizes,
                                     SmallVector<Value> &strides) {

  auto memref_type =
      llvm::dyn_cast_if_present<BaseMemRefType>(memref.getType());
  if (!memref_type)
    return rewriter.notifyMatchFailure(rewriter.getUnknownLoc(),
                                       "not operating on MemRef");
  auto defop = memref.getDefiningOp();
  if (!defop)
    return failure();
  auto loc = defop->getLoc();

  // Get a chain of memref ops that produce the memref consumed by the memcpy
  // op.
  std::vector<Operation *> memrefOpVec = getComposableMemrefChain(memref);
  if (memrefOpVec.empty())
    return failure();
  // Whether the access pattern comes from the sink's type alone.
  bool implicitPattern = offsets.empty() && sizes.empty() && strides.empty();
  if (chainHasUnsupportedSteps(memrefOpVec, !implicitPattern))
    return failure();
  if (!implicitPattern && chainLayoutUnknown(memrefOpVec))
    return failure();

  // Init. source memref and offsets at the front of the vector of memref ops.
  auto constZero =
      getValueOrCreateConstantIndexOp(rewriter, loc, rewriter.getIndexAttr(0));
  auto constOne =
      getValueOrCreateConstantIndexOp(rewriter, loc, rewriter.getIndexAttr(1));
  SmallVector<Value> initialOffsets, initialStrides;
  SmallVector<Value> droppedOffsets;
  SmallVector<int64_t> droppedStrides;
  // A reinterpret_cast's offset counts elements from its source's base,
  // whatever the result's strides; it is placed once the pattern is known.
  Value flatOffset;
  if (isa<ViewLikeOpInterface>(memrefOpVec[0]) &&
      isa<OffsetSizeAndStrideOpInterface>(memrefOpVec[0])) {
    auto viewLikeOp = dyn_cast_if_present<ViewLikeOpInterface>(memrefOpVec[0]);
    auto offSizStrOp =
        dyn_cast_if_present<OffsetSizeAndStrideOpInterface>(memrefOpVec[0]);
    input_memref = viewLikeOp.getViewSource();
    initialOffsets = getValueOrCreateConstantIndexOp(
        rewriter, offSizStrOp.getLoc(), offSizStrOp.getMixedOffsets());
    initialStrides = getValueOrCreateConstantIndexOp(
        rewriter, offSizStrOp.getLoc(), offSizStrOp.getMixedStrides());
    // A rank-reducing subview: the ops after it index its result, which has
    // no dims for the dropped ones. Their offsets still address the source:
    // they become leading unit dims of the access pattern, with the source's
    // strides (a subview's offsets are in source coordinates, unscaled by its
    // own strides).
    if (auto subview = dyn_cast<memref::SubViewOp>(memrefOpVec[0])) {
      llvm::SmallBitVector dropped = subview.getDroppedDims();
      if (dropped.any()) {
        SmallVector<int64_t> srcStrides;
        int64_t srcOffset;
        if (failed(subview.getSourceType().getStridesAndOffset(srcStrides,
                                                               srcOffset)))
          return failure();
        SmallVector<Value> keptOffsets, keptStrides;
        for (unsigned i = 0; i < dropped.size(); ++i) {
          if (!dropped[i]) {
            keptOffsets.push_back(initialOffsets[i]);
            keptStrides.push_back(initialStrides[i]);
            continue;
          }
          // At offset 0 the dim adds nothing to the address.
          if (isConstantIntValue(subview.getMixedOffsets()[i], 0))
            continue;
          if (ShapedType::isDynamic(srcStrides[i]))
            return failure();
          droppedOffsets.push_back(initialOffsets[i]);
          droppedStrides.push_back(srcStrides[i]);
        }
        initialOffsets = keptOffsets;
        initialStrides = keptStrides;
      }
    }
    if (auto rcOp = dyn_cast<memref::ReinterpretCastOp>(memrefOpVec[0])) {
      if (!isConstantIntValue(initialOffsets.front(), 0))
        flatOffset = initialOffsets.front();
      initialOffsets.assign(rcOp.getType().getRank(), constZero);
      initialStrides.assign(rcOp.getType().getRank(), constOne);
    }
  } else if (auto transposeOp =
                 dyn_cast_if_present<memref::TransposeOp>(memrefOpVec[0])) {
    input_memref = transposeOp.getIn();
    initialOffsets.clear();
    initialStrides.clear();
    for (unsigned i = 0; i < transposeOp.getPermutation().getNumInputs(); i++) {
      initialOffsets.push_back(constZero);
      initialStrides.push_back(constOne);
    }
  } else if (auto expandShapeOp =
                 dyn_cast_if_present<memref::ExpandShapeOp>(memrefOpVec[0])) {
    input_memref = expandShapeOp.getSrc();
    initialOffsets.clear();
    initialStrides.clear();
    for (unsigned i = 0;
         i < llvm::cast<MemRefType>(input_memref.getType()).getRank(); i++) {
      initialOffsets.push_back(constZero);
      initialStrides.push_back(constOne);
    }
  } else if (auto collapseShapeOp =
                 dyn_cast_if_present<memref::CollapseShapeOp>(memrefOpVec[0])) {
    input_memref = collapseShapeOp.getSrc();
    initialOffsets.clear();
    initialStrides.clear();
    for (unsigned i = 0;
         i < llvm::cast<MemRefType>(input_memref.getType()).getRank(); i++) {
      initialOffsets.push_back(constZero);
      initialStrides.push_back(constOne);
    }
  } else if (auto castOp =
                 dyn_cast_if_present<memref::CastOp>(memrefOpVec[0])) {
    input_memref = castOp.getSource();
    initialOffsets.clear();
    initialStrides.clear();
    for (unsigned i = 0;
         i < llvm::cast<MemRefType>(input_memref.getType()).getRank(); i++) {
      initialOffsets.push_back(constZero);
      initialStrides.push_back(constOne);
    }
  } else
    return failure();

  // Compose offsets as the memref type propagates through the chain of memref
  // ops.
  for (auto memrefOp : memrefOpVec) {
    if (auto transposeOp = dyn_cast_if_present<memref::TransposeOp>(memrefOp)) {
      if (transposeOp.getPermutation().getNumInputs() != initialOffsets.size())
        continue;
      initialOffsets = applyPermutationMap<Value>(transposeOp.getPermutation(),
                                                  initialOffsets);
      initialStrides = applyPermutationMap<Value>(transposeOp.getPermutation(),
                                                  initialStrides);
    } else if (auto castOp = dyn_cast_if_present<memref::CastOp>(memrefOp)) {
      // memref.cast doesn't change data layout, so no offset/stride adjustments
      // needed
      continue;
    } else if (auto reinterpretCastOp =
                   dyn_cast_if_present<memref::ReinterpretCastOp>(memrefOp)) {
      // For reinterpret_cast operations that aren't the first in the chain,
      // we need to combine their offset with existing offsets
      if (reinterpretCastOp != memrefOpVec.front() &&
          !reinterpretCastOp.hasZeroOffset()) {
        combineReinterpretCastOffsetInPlace(rewriter, reinterpretCastOp,
                                            initialOffsets, initialStrides);
      }
    } else if (auto expandShapeOp =
                   dyn_cast_if_present<memref::ExpandShapeOp>(memrefOp)) {
      for (int i = (int)expandShapeOp.getReassociationIndices().size() - 1;
           i >= 0; i--) {
        if (expandShapeOp.getReassociationIndices()[i].size() <= 1)
          continue;
        for (unsigned j = 1;
             j < expandShapeOp.getReassociationIndices()[i].size(); j++) {
          initialOffsets.insert(initialOffsets.begin() + i, constZero);
          initialStrides.insert(initialStrides.begin() + i, constOne);
        }
      }
    } else if (auto collapseShapeOp =
                   dyn_cast_if_present<memref::CollapseShapeOp>(memrefOp)) {
      // For each collapsed dimension, keep the offset/stride of the first
      // source dim in the group that is not a unit dim. A unit dim's offset
      // cannot be expressed on the collapsed dim: like a dim a rank-reducing
      // subview drops, it becomes a leading unit dim. The offset is in the
      // coordinates of the first view's source, whose stride is the layout
      // stride here divided by the step taken so far.
      auto srcType = collapseShapeOp.getSrcType();
      SmallVector<int64_t> srcLayoutStrides;
      int64_t srcLayoutOffset;
      bool haveLayout = succeeded(
          srcType.getStridesAndOffset(srcLayoutStrides, srcLayoutOffset));
      SmallVector<Value> newOffsets, newStrides;
      for (ReassociationIndices group :
           collapseShapeOp.getReassociationIndices()) {
        int64_t keep = group.front();
        for (int64_t d : group)
          if (srcType.getDimSize(d) != 1) {
            keep = d;
            break;
          }
        for (int64_t d : group) {
          if (d == keep || isConstantIntValue(initialOffsets[d], 0))
            continue;
          auto step = getConstantIntValue(initialStrides[d]);
          if (srcType.getDimSize(d) != 1 || !haveLayout || !step ||
              *step <= 0 || ShapedType::isDynamic(srcLayoutStrides[d]) ||
              srcLayoutStrides[d] % *step)
            return failure();
          droppedOffsets.push_back(initialOffsets[d]);
          droppedStrides.push_back(srcLayoutStrides[d] / *step);
        }
        newOffsets.push_back(initialOffsets[keep]);
        newStrides.push_back(initialStrides[keep]);
      }
      initialOffsets = newOffsets;
      initialStrides = newStrides;
    } else if (auto subviewOp =
                   dyn_cast_if_present<memref::SubViewOp>(memrefOp)) {
      if (subviewOp != memrefOpVec.front() && !subviewOp.hasZeroOffset()) {
        combineSubviewOffsetsInPlace(rewriter, subviewOp, initialOffsets,
                                     initialStrides);
      }
    }
  }

  // Memref type at the sink memref op.
  MemRefType sink_memref_ty =
      llvm::cast<MemRefType>(memrefOpVec.back()->getResultTypes().front());

  // Leading unit dims for dropped dimensions are only added when the access
  // pattern comes from the sink's type, with no explicit offsets, sizes or
  // strides.
  if (!droppedOffsets.empty() &&
      (!strides.empty() || !sizes.empty() || !offsets.empty()))
    return failure();

  // // Compose sizes and strides from the output memref type's layout.
  if (strides.empty())
    strides = extractStridesFromMemrefType(sink_memref_ty, rewriter);
  if (sizes.empty())
    sizes = extractSizesFromMemrefType(sink_memref_ty, rewriter);

  // The view's offsets are in units of its layout strides, an explicit
  // pattern's in units of its own strides. Where a dim's strides differ,
  // convert the view's offset o: o * L / s when the pattern's stride s divides
  // it, else move it into a leading unit dim of stride L. Dims are matched
  // from the innermost. An implicit pattern takes the view's layout strides,
  // so there is nothing to convert.
  if (!implicitPattern) {
    SmallVector<int64_t> layout;
    int64_t layoutOffset;
    if (failed(sink_memref_ty.getStridesAndOffset(layout, layoutOffset)))
      return failure();
    int64_t n = initialOffsets.size(), m = strides.size();
    for (int64_t i = 0; i < n; ++i) {
      if (isConstantIntValue(initialOffsets[i], 0))
        continue;
      if (i >= (int64_t)layout.size() || ShapedType::isDynamic(layout[i]))
        return failure();
      int64_t L = layout[i];
      int64_t j = m - n + i;
      std::optional<int64_t> st =
          j >= 0 ? getConstantIntValue(strides[j]) : std::nullopt;
      if (st && *st == L)
        continue;
      auto o = getConstantIntValue(initialOffsets[i]);
      if (o && st && *st != 0 && (*o * L) % *st == 0) {
        initialOffsets[i] = getValueOrCreateConstantIndexOp(
            rewriter, loc, rewriter.getIndexAttr(*o * L / *st));
        continue;
      }
      droppedOffsets.push_back(initialOffsets[i]);
      droppedStrides.push_back(L);
      initialOffsets[i] = constZero;
    }
  }

  // Compose offsets with any offsets already in place.
  if (initialOffsets.size() && offsets.size()) {
    while (initialOffsets.size() < initialStrides.size()) {
      initialOffsets.insert(initialOffsets.begin(), constZero);
    }
    while (initialOffsets.size() < offsets.size()) {
      initialOffsets.insert(initialOffsets.begin(), constZero);
      initialStrides.insert(initialStrides.begin(), constOne);
    }
    while (offsets.size() < initialOffsets.size()) {
      offsets.insert(offsets.begin(), constZero);
    }
    combineMixedOffsetsInPlace(rewriter, mlir::getAsOpFoldResult(offsets),
                               initialOffsets, initialStrides);
  }
  // The offsets are in the coordinates of the first view's source, and
  // initialStrides holds the step each dim took through the chain (a
  // subview's strides). An access pattern counts an offset in units of its
  // stride, the layout stride: the source's times the step. Convert, and
  // carry what the step does not divide into the dim of stride 1.
  // A chain starting at a subview whose step is not 1 (chainHasUnsupportedSteps
  // rejected every other such chain above): initialStrides holds the steps.
  if (auto front = dyn_cast<memref::SubViewOp>(memrefOpVec.front());
      front && !llvm::all_of(front.getStaticStrides(),
                             [](int64_t st) { return st == 1; }))
    if (failed(scaleOffsetsBySteps(rewriter, loc, initialOffsets,
                                   initialStrides, strides, droppedOffsets,
                                   droppedStrides)))
      return failure();
  offsets = initialOffsets;
  if (!droppedOffsets.empty() || flatOffset) {
    // Dims are matched from the innermost; extra leading offsets are those of
    // view dims the pattern does not list, 0 once converted above.
    while (offsets.size() < strides.size())
      offsets.insert(offsets.begin(), constZero);
    while (offsets.size() > strides.size()) {
      if (!isConstantIntValue(offsets.front(), 0))
        return failure();
      offsets.erase(offsets.begin());
    }
  }
  // Add the flat offset to the innermost dim whose stride divides it (a
  // dynamic one only to a dim of stride 1), else give it a leading unit dim of
  // stride 1.
  if (flatOffset) {
    auto f = getConstantIntValue(flatOffset);
    bool placed = false;
    for (int64_t j = (int64_t)strides.size() - 1; j >= 0 && !placed; --j) {
      auto st = getConstantIntValue(strides[j]);
      if (!st || *st <= 0)
        continue;
      auto o = getConstantIntValue(offsets[j]);
      if (f && o && *f % *st == 0) {
        offsets[j] = getValueOrCreateConstantIndexOp(
            rewriter, loc, rewriter.getIndexAttr(*o + *f / *st));
        placed = true;
      } else if (!f && *st == 1) {
        offsets[j] =
            arith::AddIOp::create(rewriter, loc, offsets[j], flatOffset);
        placed = true;
      }
    }
    if (!placed) {
      droppedOffsets.push_back(flatOffset);
      droppedStrides.push_back(1);
    }
  }
  for (auto [o, st] :
       llvm::reverse(llvm::zip(droppedOffsets, droppedStrides))) {
    offsets.insert(offsets.begin(), o);
    sizes.insert(sizes.begin(), constOne);
    strides.insert(strides.begin(),
                   getValueOrCreateConstantIndexOp(rewriter, loc,
                                                   rewriter.getIndexAttr(st)));
  }

  return canonicalizeAIRDmaOperands(rewriter, offsets, sizes, strides,
                                    sink_memref_ty);
}

//
// Dma op
//

static LogicalResult
ComposeMemrefOpOnDmaMemcpyNdSrc(air::DmaMemcpyNdOp op,
                                PatternRewriter &rewriter) {

  Value memref = op.getSrcMemref();
  if (!memref)
    return failure();
  Value input_memref = memref;
  // Bail out before materializing anything if there is nothing to rewrite.
  // Padding is given per dimension of the source pattern, so with padding
  // the pattern is kept explicit (as on channels) and only a composable
  // memref chain can make this pattern apply.
  bool hasPadding = op.getPadBeforeAttr() || op.getPadAfterAttr();
  bool explicitPattern = !op.getMixedSrcOffsets().empty() ||
                         !op.getMixedSrcSizes().empty() ||
                         !op.getMixedSrcStrides().empty();
  if (hasPadding
          ? !chainComposable(getComposableMemrefChain(memref), explicitPattern)
          : !memcpyAccessPatternNeedsRewrite(memref, op.getMixedSrcOffsets(),
                                             op.getMixedSrcSizes(),
                                             op.getMixedSrcStrides()))
    return failure();
  // ComposeMemrefOp works on index Values; materialize the static entries and
  // fold them back into the static arrays when rebuilding the op below.
  auto loc = op.getLoc();
  SmallVector<Value> offsets =
      getValueOrCreateConstantIndexOp(rewriter, loc, op.getMixedSrcOffsets());
  SmallVector<Value> sizes =
      getValueOrCreateConstantIndexOp(rewriter, loc, op.getMixedSrcSizes());
  SmallVector<Value> strides =
      getValueOrCreateConstantIndexOp(rewriter, loc, op.getMixedSrcStrides());

  auto composeMemrefRes =
      ComposeMemrefOp(memref, rewriter, input_memref, offsets, sizes, strides);
  LogicalResult canonicalizeListsRes = failure();
  if (!hasPadding)
    canonicalizeListsRes = canonicalizeEmptyLists(
        offsets, sizes, strides,
        dyn_cast_if_present<BaseMemRefType>(input_memref.getType()));

  if (failed(composeMemrefRes) && failed(canonicalizeListsRes))
    return failure();

  rewriter.replaceOpWithNewOp<air::DmaMemcpyNdOp>(
      op, op->getResultTypes(), op.getAsyncDependencies(), op.getDstMemref(),
      op.getMixedDstOffsets(), op.getMixedDstSizes(), op.getMixedDstStrides(),
      input_memref, getAsOpFoldResult(offsets), getAsOpFoldResult(sizes),
      getAsOpFoldResult(strides), op.getPadBeforeAttr(), op.getPadAfterAttr());

  return success();
}

static LogicalResult
ComposeMemrefOpOnDmaMemcpyNdDst(air::DmaMemcpyNdOp op,
                                PatternRewriter &rewriter) {

  Value memref = op.getDstMemref();
  if (!memref)
    return failure();
  Value input_memref = memref;
  // Bail out before materializing anything if there is nothing to rewrite.
  if (!memcpyAccessPatternNeedsRewrite(memref, op.getMixedDstOffsets(),
                                       op.getMixedDstSizes(),
                                       op.getMixedDstStrides()))
    return failure();
  auto loc = op.getLoc();
  SmallVector<Value> offsets =
      getValueOrCreateConstantIndexOp(rewriter, loc, op.getMixedDstOffsets());
  SmallVector<Value> sizes =
      getValueOrCreateConstantIndexOp(rewriter, loc, op.getMixedDstSizes());
  SmallVector<Value> strides =
      getValueOrCreateConstantIndexOp(rewriter, loc, op.getMixedDstStrides());

  auto composeMemrefRes =
      ComposeMemrefOp(memref, rewriter, input_memref, offsets, sizes, strides);
  auto canonicalizeListsRes = canonicalizeEmptyLists(
      offsets, sizes, strides,
      dyn_cast_if_present<BaseMemRefType>(input_memref.getType()));

  if (failed(composeMemrefRes) && failed(canonicalizeListsRes))
    return failure();
  rewriter.replaceOpWithNewOp<air::DmaMemcpyNdOp>(
      op, op->getResultTypes(), op.getAsyncDependencies(), input_memref,
      getAsOpFoldResult(offsets), getAsOpFoldResult(sizes),
      getAsOpFoldResult(strides), op.getSrcMemref(), op.getMixedSrcOffsets(),
      op.getMixedSrcSizes(), op.getMixedSrcStrides(), op.getPadBeforeAttr(),
      op.getPadAfterAttr());

  return success();
}

// Erase self-copy DMAs where src and dst are the same buffer with identical
// offsets/sizes/strides. If the DMA produces an async token, replace it with a
// wait_all to preserve the dependency chain.
static LogicalResult EraseSelfCopyDma(air::DmaMemcpyNdOp op,
                                      PatternRewriter &rewriter) {
  if (op.getSrcMemref() != op.getDstMemref())
    return failure();
  if (op.getMixedSrcOffsets() != op.getMixedDstOffsets() ||
      op.getMixedSrcSizes() != op.getMixedDstSizes() ||
      op.getMixedSrcStrides() != op.getMixedDstStrides())
    return failure();

  if (auto token = op.getAsyncToken()) {
    auto waitAll = air::WaitAllOp::create(
        rewriter, op.getLoc(), air::AsyncTokenType::get(op->getContext()),
        op.getAsyncDependencies());
    token.replaceAllUsesWith(waitAll.getAsyncToken());
  }
  rewriter.eraseOp(op);
  return success();
}

//===----------------------------------------------------------------------===//
// Mixed static/dynamic access-pattern builders
//===----------------------------------------------------------------------===//

// Split a mixed list into its (dynamic operands, static array attr) pair.
static DenseI64ArrayAttr splitMixed(OpBuilder &b, ArrayRef<OpFoldResult> mixed,
                                    SmallVectorImpl<Value> &dynamicValues) {
  SmallVector<int64_t> staticValues;
  dispatchIndexOpFoldResults(mixed, dynamicValues, staticValues);
  return b.getDenseI64ArrayAttr(staticValues);
}

// Build an all-dynamic static array (every entry marked kDynamic).
static DenseI64ArrayAttr allDynamic(OpBuilder &b, size_t n) {
  return b.getDenseI64ArrayAttr(SmallVector<int64_t>(n, ShapedType::kDynamic));
}

void air::DmaMemcpyNdOp::build(
    OpBuilder &b, OperationState &result, TypeRange resultTypes,
    ValueRange async_dependencies, Value dst,
    ArrayRef<OpFoldResult> dst_offsets, ArrayRef<OpFoldResult> dst_sizes,
    ArrayRef<OpFoldResult> dst_strides, Value src,
    ArrayRef<OpFoldResult> src_offsets, ArrayRef<OpFoldResult> src_sizes,
    ArrayRef<OpFoldResult> src_strides, DenseI32ArrayAttr pad_before,
    DenseI32ArrayAttr pad_after) {
  SmallVector<Value> dynDstOffsets, dynDstSizes, dynDstStrides;
  SmallVector<Value> dynSrcOffsets, dynSrcSizes, dynSrcStrides;
  auto staticDstOffsets = splitMixed(b, dst_offsets, dynDstOffsets);
  auto staticDstSizes = splitMixed(b, dst_sizes, dynDstSizes);
  auto staticDstStrides = splitMixed(b, dst_strides, dynDstStrides);
  auto staticSrcOffsets = splitMixed(b, src_offsets, dynSrcOffsets);
  auto staticSrcSizes = splitMixed(b, src_sizes, dynSrcSizes);
  auto staticSrcStrides = splitMixed(b, src_strides, dynSrcStrides);
  build(b, result, resultTypes, async_dependencies, dst, dynDstOffsets,
        dynDstSizes, dynDstStrides, src, dynSrcOffsets, dynSrcSizes,
        dynSrcStrides, staticDstOffsets, staticDstSizes, staticDstStrides,
        staticSrcOffsets, staticSrcSizes, staticSrcStrides, pad_before,
        pad_after, /*src_rank=*/IntegerAttr(), /*dst_rank=*/IntegerAttr());
}

void air::DmaMemcpyNdOp::build(
    OpBuilder &b, OperationState &result, TypeRange resultTypes,
    ValueRange async_dependencies, Value dst, ValueRange dst_offsets,
    ValueRange dst_sizes, ValueRange dst_strides, Value src,
    ValueRange src_offsets, ValueRange src_sizes, ValueRange src_strides,
    DenseI32ArrayAttr pad_before, DenseI32ArrayAttr pad_after) {
  build(b, result, resultTypes, async_dependencies, dst, dst_offsets, dst_sizes,
        dst_strides, src, src_offsets, src_sizes, src_strides,
        allDynamic(b, dst_offsets.size()), allDynamic(b, dst_sizes.size()),
        allDynamic(b, dst_strides.size()), allDynamic(b, src_offsets.size()),
        allDynamic(b, src_sizes.size()), allDynamic(b, src_strides.size()),
        pad_before, pad_after, /*src_rank=*/IntegerAttr(),
        /*dst_rank=*/IntegerAttr());
}

void air::ChannelPutOp::build(
    OpBuilder &b, OperationState &result, TypeRange resultTypes,
    ValueRange async_dependencies, FlatSymbolRefAttr chan_name,
    ValueRange indices, Value src, ArrayRef<OpFoldResult> src_offsets,
    ArrayRef<OpFoldResult> src_sizes, ArrayRef<OpFoldResult> src_strides,
    DenseI32ArrayAttr pad_before, DenseI32ArrayAttr pad_after) {
  SmallVector<Value> dynOffsets, dynSizes, dynStrides;
  auto staticOffsets = splitMixed(b, src_offsets, dynOffsets);
  auto staticSizes = splitMixed(b, src_sizes, dynSizes);
  auto staticStrides = splitMixed(b, src_strides, dynStrides);
  build(b, result, resultTypes, async_dependencies, chan_name, indices, src,
        dynOffsets, dynSizes, dynStrides, /*dest=*/Value(), staticOffsets,
        staticSizes, staticStrides, pad_before, pad_after);
}

void air::ChannelPutOp::build(OpBuilder &b, OperationState &result,
                              TypeRange resultTypes,
                              ValueRange async_dependencies,
                              FlatSymbolRefAttr chan_name, ValueRange indices,
                              Value src, ValueRange src_offsets,
                              ValueRange src_sizes, ValueRange src_strides,
                              DenseI32ArrayAttr pad_before,
                              DenseI32ArrayAttr pad_after) {
  build(b, result, resultTypes, async_dependencies, chan_name, indices, src,
        src_offsets, src_sizes, src_strides, /*dest=*/Value(),
        allDynamic(b, src_offsets.size()), allDynamic(b, src_sizes.size()),
        allDynamic(b, src_strides.size()), pad_before, pad_after);
}

void air::ChannelGetOp::build(
    OpBuilder &b, OperationState &result, TypeRange resultTypes,
    ValueRange async_dependencies, FlatSymbolRefAttr chan_name,
    ValueRange indices, Value dst, ArrayRef<OpFoldResult> dst_offsets,
    ArrayRef<OpFoldResult> dst_sizes, ArrayRef<OpFoldResult> dst_strides,
    DenseI32ArrayAttr pad_before, DenseI32ArrayAttr pad_after) {
  SmallVector<Value> dynOffsets, dynSizes, dynStrides;
  auto staticOffsets = splitMixed(b, dst_offsets, dynOffsets);
  auto staticSizes = splitMixed(b, dst_sizes, dynSizes);
  auto staticStrides = splitMixed(b, dst_strides, dynStrides);
  build(b, result, resultTypes, async_dependencies, chan_name, indices, dst,
        dynOffsets, dynSizes, dynStrides, staticOffsets, staticSizes,
        staticStrides, pad_before, pad_after);
}

void air::ChannelGetOp::build(OpBuilder &b, OperationState &result,
                              TypeRange resultTypes,
                              ValueRange async_dependencies,
                              FlatSymbolRefAttr chan_name, ValueRange indices,
                              Value dst, ValueRange dst_offsets,
                              ValueRange dst_sizes, ValueRange dst_strides,
                              DenseI32ArrayAttr pad_before,
                              DenseI32ArrayAttr pad_after) {
  build(b, result, resultTypes, async_dependencies, chan_name, indices, dst,
        dst_offsets, dst_sizes, dst_strides, allDynamic(b, dst_offsets.size()),
        allDynamic(b, dst_sizes.size()), allDynamic(b, dst_strides.size()),
        pad_before, pad_after);
}

// Replace one mixed list in place. The static array and its variadic operand
// group must be updated together to stay consistent.
static void setMixedList(Operation *op, ArrayRef<OpFoldResult> values,
                         StringRef staticAttrName,
                         MutableOperandRange dynamicOperands) {
  SmallVector<int64_t> staticValues;
  SmallVector<Value> dynamicValues;
  dispatchIndexOpFoldResults(values, dynamicValues, staticValues);
  dynamicOperands.assign(dynamicValues);
  op->setAttr(staticAttrName, OpBuilder(op).getDenseI64ArrayAttr(staticValues));
}

void air::DmaMemcpyNdOp::setMixedSrcOffsets(ArrayRef<OpFoldResult> values) {
  setMixedList(*this, values, getStaticSrcOffsetsAttrName(),
               getDynamicSrcOffsetsMutable());
}

void air::DmaMemcpyNdOp::setMixedSrcSizes(ArrayRef<OpFoldResult> values) {
  setMixedList(*this, values, getStaticSrcSizesAttrName(),
               getDynamicSrcSizesMutable());
}

void air::DmaMemcpyNdOp::setMixedSrcStrides(ArrayRef<OpFoldResult> values) {
  setMixedList(*this, values, getStaticSrcStridesAttrName(),
               getDynamicSrcStridesMutable());
}

void air::DmaMemcpyNdOp::setMixedDstOffsets(ArrayRef<OpFoldResult> values) {
  setMixedList(*this, values, getStaticDstOffsetsAttrName(),
               getDynamicDstOffsetsMutable());
}

void air::DmaMemcpyNdOp::setMixedDstSizes(ArrayRef<OpFoldResult> values) {
  setMixedList(*this, values, getStaticDstSizesAttrName(),
               getDynamicDstSizesMutable());
}

void air::DmaMemcpyNdOp::setMixedDstStrides(ArrayRef<OpFoldResult> values) {
  setMixedList(*this, values, getStaticDstStridesAttrName(),
               getDynamicDstStridesMutable());
}

void air::ChannelPutOp::setMixedSrcOffsets(ArrayRef<OpFoldResult> values) {
  setMixedList(*this, values, getStaticSrcOffsetsAttrName(),
               getDynamicSrcOffsetsMutable());
}

void air::ChannelPutOp::setMixedSrcSizes(ArrayRef<OpFoldResult> values) {
  setMixedList(*this, values, getStaticSrcSizesAttrName(),
               getDynamicSrcSizesMutable());
}

void air::ChannelPutOp::setMixedSrcStrides(ArrayRef<OpFoldResult> values) {
  setMixedList(*this, values, getStaticSrcStridesAttrName(),
               getDynamicSrcStridesMutable());
}

void air::ChannelGetOp::setMixedDstOffsets(ArrayRef<OpFoldResult> values) {
  setMixedList(*this, values, getStaticDstOffsetsAttrName(),
               getDynamicDstOffsetsMutable());
}

void air::ChannelGetOp::setMixedDstSizes(ArrayRef<OpFoldResult> values) {
  setMixedList(*this, values, getStaticDstSizesAttrName(),
               getDynamicDstSizesMutable());
}

void air::ChannelGetOp::setMixedDstStrides(ArrayRef<OpFoldResult> values) {
  setMixedList(*this, values, getStaticDstStridesAttrName(),
               getDynamicDstStridesMutable());
}

/// Verify that sizes and strides operand lists have the same number of
/// elements. Offsets may have fewer dimensions (implying leading zeros).
/// All three being empty is valid.
static LogicalResult verifySizesStridesRank(Operation *op,
                                            ArrayRef<OpFoldResult> sizes,
                                            ArrayRef<OpFoldResult> strides,
                                            StringRef label) {
  if (sizes.size() != strides.size())
    return op->emitOpError()
           << label
           << " sizes and strides must have the same number of dimensions, "
              "but got "
           << sizes.size() << " and " << strides.size();
  return success();
}

// The number of ranks of an air.rank, if its sizes are constants and their
// product fits.
static std::optional<int64_t> constantRankCount(air::RankOp rank) {
  int64_t count = 1;
  for (Value size : rank.getSizeOperands()) {
    auto c = getConstantIntValue(size);
    if (!c || llvm::MulOverflow(count, *c, count))
      return std::nullopt;
  }
  return count;
}

// The number of elements a DMA pattern moves, if it is constant: the product
// of its sizes, or the memref's element count for an empty pattern. Padding,
// per dimension of the pattern, adds pad_before[i] + pad_after[i] to size i.
static std::optional<int64_t>
constantPatternElements(Value memref, ArrayRef<OpFoldResult> sizes,
                        ArrayRef<int32_t> padBefore = {},
                        ArrayRef<int32_t> padAfter = {}) {
  SmallVector<int64_t> dims;
  if (sizes.empty()) {
    auto type = dyn_cast<MemRefType>(memref.getType());
    if (!type || !type.hasStaticShape())
      return std::nullopt;
    llvm::append_range(dims, type.getShape());
  } else {
    for (OpFoldResult size : sizes) {
      auto c = getConstantIntValue(size);
      if (!c)
        return std::nullopt;
      dims.push_back(*c);
    }
  }
  if (!padBefore.empty() &&
      (padBefore.size() != dims.size() || padAfter.size() != dims.size()))
    return std::nullopt;
  int64_t count = 1;
  for (auto [i, d] : llvm::enumerate(dims)) {
    int64_t n = d;
    if (!padBefore.empty() && (llvm::AddOverflow(n, int64_t(padBefore[i]), n) ||
                               llvm::AddOverflow(n, int64_t(padAfter[i]), n)))
      return std::nullopt;
    if (llvm::MulOverflow(count, n, count))
      return std::nullopt;
  }
  return count;
}

// The value a memref comes from, through views and the kernel arguments of
// the hierarchy ops it enters.
static Value traceMemrefSource(Value v) {
  for (unsigned step = 0; v && step < 64; ++step) {
    if (auto view = v.getDefiningOp<ViewLikeOpInterface>()) {
      v = view.getViewSource();
      continue;
    }
    auto arg = dyn_cast<BlockArgument>(v);
    auto hier = arg ? dyn_cast_if_present<air::HierarchyInterface>(
                          arg.getOwner()->getParentOp())
                    : nullptr;
    if (!hier)
      return v;
    bool found = false;
    for (unsigned i = 0; i < hier.getNumKernelOperands(); ++i)
      if (hier.getKernelArgument(i) == arg) {
        v = hier.getKernelOperand(i);
        found = true;
        break;
      }
    if (!found)
      return v;
  }
  return v;
}

LogicalResult air::DmaMemcpyNdOp::verify() {
  if (failed(verifySizesStridesRank(getOperation(), getMixedSrcSizes(),
                                    getMixedSrcStrides(), "src")))
    return failure();
  if (failed(verifySizesStridesRank(getOperation(), getMixedDstSizes(),
                                    getMixedDstStrides(), "dst")))
    return failure();

  // The destination takes what the source sends, padding included.
  if (getSrcMemref() && getDstMemref()) {
    ArrayRef<int32_t> padBefore, padAfter;
    if (getPadBefore() && getPadAfter()) {
      padBefore = *getPadBefore();
      padAfter = *getPadAfter();
    }
    auto srcCount = constantPatternElements(getSrcMemref(), getMixedSrcSizes(),
                                            padBefore, padAfter);
    auto dstCount = constantPatternElements(getDstMemref(), getMixedDstSizes());
    if (srcCount && dstCount && *srcCount != *dstCount)
      return emitOpError() << "src pattern moves " << *srcCount << " elements"
                           << (padBefore.empty() ? "" : " with padding")
                           << " but dst pattern takes " << *dstCount;
  }

  auto padBefore = getPadBefore();
  auto padAfter = getPadAfter();
  if (padBefore.has_value() != padAfter.has_value())
    return emitOpError(
        "pad_before and pad_after must both be present or both absent");
  if (padBefore.has_value()) {
    if (padBefore->size() != padAfter->size())
      return emitOpError(
          "pad_before and pad_after must have the same number of dimensions");
    for (size_t i = 0; i < padBefore->size(); i++) {
      if ((*padBefore)[i] < 0 || (*padAfter)[i] < 0)
        return emitOpError("padding values must be non-negative");
      if ((*padBefore)[i] > 65535 || (*padAfter)[i] > 65535)
        return emitOpError("padding values must be <= 65535");
    }
  }

  // Cross-rank addressing requires an enclosing air.rank scope, and the
  // peer-side memref (when it is a direct memref.alloc result) must carry
  // the air.symmetric attribute.
  if (hasCrossRank()) {
    Operation *p = (*this)->getParentOp();
    while (p && !isa<air::RankOp>(p))
      p = p->getParentOp();
    if (!p)
      return emitOpError("src_rank/dst_rank attributes require an enclosing "
                         "air.rank scope");

    // Rank indices are non-negative. Use the typed *Attr accessor instead
    // of the generated getSrcRank()/getDstRank() (those return uint64_t
    // for OptionalAttr<I64Attr>, so a comparison against 0 is meaningless
    // for negative values stored as i64).
    std::optional<int64_t> numRanks = constantRankCount(cast<air::RankOp>(p));
    if (auto srAttr = getSrcRankAttr()) {
      int64_t sr = srAttr.getInt();
      if (sr < 0)
        return emitOpError() << "src_rank must be >= 0, got " << sr;
      if (numRanks && sr >= *numRanks)
        return emitOpError() << "src_rank " << sr << " is outside the "
                             << *numRanks << " ranks of the enclosing air.rank";
    }
    if (auto drAttr = getDstRankAttr()) {
      int64_t dr = drAttr.getInt();
      if (dr < 0)
        return emitOpError() << "dst_rank must be >= 0, got " << dr;
      if (numRanks && dr >= *numRanks)
        return emitOpError() << "dst_rank " << dr << " is outside the "
                             << *numRanks << " ranks of the enclosing air.rank";
    }

    auto requireSymmetricAlloc = [&](Value v, StringRef side) -> LogicalResult {
      auto alloc = traceMemrefSource(v).getDefiningOp<memref::AllocOp>();
      if (!alloc)
        return success(); // Block args / non-alloc sources are user-trusted.
      if (!alloc->hasAttr("air.symmetric"))
        return emitOpError() << side
                             << " memref is referenced cross-rank but its "
                                "memref.alloc lacks the \"air.symmetric\" "
                                "attribute";
      // A symmetric allocation is one per rank of the air.rank around it;
      // outside one there is no other rank's copy to address.
      if (!alloc->getParentOfType<air::RankOp>())
        return emitOpError() << side
                             << " memref is referenced cross-rank but its "
                                "air.symmetric memref.alloc is not inside an "
                                "air.rank";
      return success();
    };
    if (getSrcRank().has_value() &&
        failed(requireSymmetricAlloc(getSrc(), "src")))
      return failure();
    if (getDstRank().has_value() &&
        failed(requireSymmetricAlloc(getDst(), "dst")))
      return failure();
  }
  return success();
}

// Fold access-pattern operands that are `arith.constant` into the op's static
// offset / size / stride arrays, so a compile-time-known entry is stored as a
// plain number instead of costing an SSA operand (and a constant op that must
// dominate every position the memcpy is later moved to).
template <typename OpT>
static LogicalResult FoldConstantAccessPattern(OpT op,
                                               PatternRewriter &rewriter) {
  bool changed = false;
  auto fold = [&](SmallVector<OpFoldResult> mixed,
                  llvm::function_ref<void(ArrayRef<OpFoldResult>)> setter) {
    if (succeeded(foldDynamicIndexList(mixed))) {
      setter(mixed);
      changed = true;
    }
  };
  if constexpr (std::is_same_v<OpT, air::DmaMemcpyNdOp>) {
    fold(op.getMixedSrcOffsets(),
         [&](ArrayRef<OpFoldResult> v) { op.setMixedSrcOffsets(v); });
    fold(op.getMixedSrcSizes(),
         [&](ArrayRef<OpFoldResult> v) { op.setMixedSrcSizes(v); });
    fold(op.getMixedSrcStrides(),
         [&](ArrayRef<OpFoldResult> v) { op.setMixedSrcStrides(v); });
    fold(op.getMixedDstOffsets(),
         [&](ArrayRef<OpFoldResult> v) { op.setMixedDstOffsets(v); });
    fold(op.getMixedDstSizes(),
         [&](ArrayRef<OpFoldResult> v) { op.setMixedDstSizes(v); });
    fold(op.getMixedDstStrides(),
         [&](ArrayRef<OpFoldResult> v) { op.setMixedDstStrides(v); });
  } else {
    fold(op.getMixedOffsets(),
         [&](ArrayRef<OpFoldResult> v) { op.setMixedOffsets(v); });
    fold(op.getMixedSizes(),
         [&](ArrayRef<OpFoldResult> v) { op.setMixedSizes(v); });
    fold(op.getMixedStrides(),
         [&](ArrayRef<OpFoldResult> v) { op.setMixedStrides(v); });
  }
  return success(changed);
}

void air::DmaMemcpyNdOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add(FoldConstantAccessPattern<air::DmaMemcpyNdOp>);
  patterns.add(EraseSelfCopyDma);
  patterns.add(ComposeMemrefOpOnDmaMemcpyNdSrc);
  patterns.add(ComposeMemrefOpOnDmaMemcpyNdDst);
  patterns.add(CanonicalizeAsyncOpDeps<air::DmaMemcpyNdOp>);
}

//
// Channel put/get utilities
//

/// Returns a memref.subview or a tensor.extract_slice based on the type of the
/// `source`.
static Operation *getSlice(OpBuilder &b, Location loc, Value source,
                           ArrayRef<OpFoldResult> offsets,
                           ArrayRef<OpFoldResult> sizes,
                           ArrayRef<OpFoldResult> strides) {
  return TypeSwitch<Type, Operation *>(source.getType())
      .Case<RankedTensorType>([&](RankedTensorType t) -> Operation * {
        return tensor::ExtractSliceOp::create(b, loc, source, offsets, sizes,
                                              strides);
      })
      .Case<MemRefType>([&](MemRefType type) -> Operation * {
        return memref::SubViewOp::create(b, loc, source, offsets, sizes,
                                         strides);
      })
      .Default([&](Type t) -> Operation * { return nullptr; });
}

// Required by TilingInterface.
//
// Constructs the iteration domain (i.e., a list of Ranges) for a given
// air::ChannelInterface op. This domain represents the loop bounds to iterate
// over the tensor or memref involved in the channel operation.
//
// If the channel op does not explicitly define `sizes`, it infers the domain
// from the full shape of the memref. Otherwise, it uses the (offset, size,
// stride) attributes encoded in the op.
SmallVector<Range> getIterationDomainFromChanIf(OpBuilder &builder,
                                                air::ChannelInterface op) {
  Location loc = op.getLoc();
  Value source = op.getMemref();

  auto opSizes = op.getMixedSizes();
  if (opSizes.empty()) {
    // Case 1: Sizes are not explicitly provided: use full shape of the memref.
    int64_t operandRank =
        dyn_cast_if_present<MemRefType>(op.getMemref().getType()).getRank();
    SmallVector<Range> loopBounds(operandRank);
    Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
    Value one = arith::ConstantIndexOp::create(builder, loc, 1);
    for (auto dim : llvm::seq<int64_t>(0, operandRank)) {
      loopBounds[dim].offset = zero;
      loopBounds[dim].size =
          linalg::createFoldedDimOp(builder, loc, source, dim);
      loopBounds[dim].stride = one;
    }
    return loopBounds;
  } else {
    // Case 2: Sizes are explicitly provided: construct the domain directly from
    // op attributes.
    auto opOffsets = op.getMixedOffsets();
    auto opStrides = op.getMixedStrides();
    int64_t operandRank = opSizes.size();
    SmallVector<Range> loopBounds(operandRank);
    for (auto dim : llvm::seq<int64_t>(0, operandRank)) {
      loopBounds[dim].offset = opOffsets[dim];
      loopBounds[dim].size = opSizes[dim];
      loopBounds[dim].stride = opStrides[dim];
    }
    return loopBounds;
  }
}

// Required by TilingInterface.
//
// Returns a vector of `IteratorType::parallel` for each dimension in the
// channel op. The rank is either derived from the full memref shape or the
// explicit sizes if provided.
SmallVector<utils::IteratorType>
getLoopIteratorTypesFromChanIf(air::ChannelInterface op) {
  int64_t operandRank = 0;

  // If sizes are not provided, infer rank from the memref type.
  auto opSizes = op.getMixedSizes();
  if (opSizes.empty())
    operandRank =
        dyn_cast_if_present<MemRefType>(op.getMemref().getType()).getRank();
  else
    operandRank = opSizes.size();

  // All dimensions are marked as parallel iterators.
  SmallVector<utils::IteratorType> iteratorTypes(operandRank,
                                                 utils::IteratorType::parallel);
  return iteratorTypes;
}

// Required by TilingInterface.
//
// Instantiates a tiled version of an air::ChannelPut or ChannelGet operation.
//
// It creates a sliced view of the original memref using (offsets, sizes,
// strides), and uses that slice to construct a new instance of the same channel
// operation.
//
// Template parameter PutGetTy should be either air::ChannelPutOp or
// air::ChannelGetOp.
template <typename PutGetTy>
FailureOr<TilingResult> getTiledImplementationFromChanIf(
    OpBuilder &builder, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, air::ChannelInterface op) {
  int64_t rank = 0;
  auto oneAttr = builder.getI64IntegerAttr(1);

  // Determine the rank from memref or explicit sizes.
  auto opSizes = op.getMixedSizes();
  auto opStrides = op.getMixedStrides();
  if (opSizes.empty())
    rank = dyn_cast_if_present<MemRefType>(op.getMemref().getType()).getRank();
  else
    rank = opSizes.size();

  // Compute strides for slicing — use op's strides if available.
  SmallVector<OpFoldResult> strides(rank, oneAttr);
  if (!opSizes.empty()) {
    for (auto dim : llvm::seq<int64_t>(0, rank)) {
      strides[dim] = opStrides[dim];
    }
  }

  // Compute a sliced subview of the memref.
  Operation *inputSlice =
      getSlice(builder, op.getLoc(), op.getMemref(), offsets, sizes, strides);
  if (!inputSlice) {
    return op.emitOpError("failed to compute input slice");
  }

  // Clone a new tiled op with the sliced subview and same async/channel
  // attributes.
  air::AsyncOpInterface asyncIf =
      dyn_cast_if_present<air::AsyncOpInterface>(op.getOperation());
  auto padBefore = op->template getAttrOfType<DenseI32ArrayAttr>("pad_before");
  auto padAfter = op->template getAttrOfType<DenseI32ArrayAttr>("pad_after");
  PutGetTy tiledOp = PutGetTy::create(
      builder, op.getLoc(), op->getResultTypes(),
      asyncIf.getAsyncDependencies(), op.getChanName(), op.getIndices(),
      inputSlice->getResult(0), offsets, sizes, ArrayRef<OpFoldResult>(strides),
      /*pad_before=*/padBefore, /*pad_after=*/padAfter);

  // Return the tiling result, including the new op and the sliced input.
  return TilingResult{{tiledOp},
                      SmallVector<Value>{},
                      llvm::to_vector(ArrayRef<Operation *>{inputSlice})};
}

//
// Channel put op
//

// Fold memref.cast operations for cascade channels (simplified version)
template <typename OpT>
static LogicalResult FoldMemrefCastOnChannelOp(OpT op,
                                               PatternRewriter &rewriter) {
  Value memref = op.getMemref();
  if (!memref)
    return failure();

  // Check if the memref is directly produced by a memref.cast
  auto castOp = dyn_cast_if_present<memref::CastOp>(memref.getDefiningOp());
  if (!castOp)
    return failure();

  // Only proceed if offsets, sizes, and strides are empty (no explicit access
  // pattern)
  if (!op.getMixedOffsets().empty() || !op.getMixedSizes().empty() ||
      !op.getMixedStrides().empty())
    return failure();

  // Extract padding attributes before replacing (old op will be erased).
  auto padBefore = op->template getAttrOfType<DenseI32ArrayAttr>("pad_before");
  auto padAfter = op->template getAttrOfType<DenseI32ArrayAttr>("pad_after");
  // Replace the channel op with a new one using the cast's source
  rewriter.replaceOpWithNewOp<OpT>(
      op, op->getResultTypes(), op.getAsyncDependencies(), op.getChanName(),
      op.getIndices(), castOp.getSource(), op.getMixedOffsets(),
      op.getMixedSizes(), op.getMixedStrides(),
      /*pad_before=*/padBefore, /*pad_after=*/padAfter);

  return success();
}

// Resolve the air.channel declaration referenced by a channel interface op.
// Wraps `SymbolTable::lookupNearestSymbolFrom`, which walks up to the
// nearest enclosing SymbolTable and queries it. This dialect file cannot
// depend on Util/Util.cpp (the dependency points the other way), so the
// `air::getChannelDeclarationThroughSymbol` helper there can't be used —
// but the MLIR core utility serves the same role for the verifier /
// canonicalizer call sites in this file (channels are visible from the
// nearest SymbolTable above the put/get).
static air::ChannelOp resolveChannelDecl(air::ChannelInterface op) {
  if (!op)
    return air::ChannelOp();
  return SymbolTable::lookupNearestSymbolFrom<air::ChannelOp>(
      op.getOperation(), StringAttr::get(op->getContext(), op.getChanName()));
}

template <typename OpT>
static LogicalResult ComposeMemrefOpOnChannelOp(OpT op,
                                                PatternRewriter &rewriter) {
  // Extract the memref operand from the operation.
  Value memref = op.getMemref();
  if (!memref)
    // If there is no associated memref, signal a failure.
    return failure();
  // Resolve the channel declaration for the given channel interface operation.
  air::ChannelOp chan = resolveChannelDecl(op);
  if (!chan)
    // If the channel declaration cannot be resolved, signal a failure.
    return failure();
  // If the channel is of type "npu_cascade", try to fold memref.cast but skip
  // full composition
  if (chan.getChannelType() == "npu_cascade")
    return FoldMemrefCastOnChannelOp(op, rewriter);

  // Init. memref type and offsets from memref's defining op's input type
  Value input_memref = memref;
  // Bail out before materializing anything if there is nothing to rewrite.
  // When padding is present the empty-list canonicalization below is skipped,
  // so only a composable memref chain can make this pattern apply.
  bool hasPadding =
      op->template getAttrOfType<DenseI32ArrayAttr>("pad_before") ||
      op->template getAttrOfType<DenseI32ArrayAttr>("pad_after");
  std::vector<Operation *> chain = getComposableMemrefChain(memref);
  bool explicitPattern = !op.getMixedOffsets().empty() ||
                         !op.getMixedSizes().empty() ||
                         !op.getMixedStrides().empty();
  if (hasPadding ? !chainComposable(chain, explicitPattern)
                 : !memcpyAccessPatternNeedsRewrite(
                       memref, op.getMixedOffsets(), op.getMixedSizes(),
                       op.getMixedStrides()))
    return failure();
  // ComposeMemrefOp works on index Values; materialize the static entries and
  // fold them back into the static arrays when rebuilding the op below.
  auto loc = op.getLoc();
  SmallVector<Value> offsets =
      getValueOrCreateConstantIndexOp(rewriter, loc, op.getMixedOffsets());
  SmallVector<Value> sizes =
      getValueOrCreateConstantIndexOp(rewriter, loc, op.getMixedSizes());
  SmallVector<Value> strides =
      getValueOrCreateConstantIndexOp(rewriter, loc, op.getMixedStrides());

  auto composeMemrefRes =
      ComposeMemrefOp(memref, rewriter, input_memref, offsets, sizes, strides);
  // Extract padding attributes before replacing (old op will be erased).
  auto padBefore = op->template getAttrOfType<DenseI32ArrayAttr>("pad_before");
  auto padAfter = op->template getAttrOfType<DenseI32ArrayAttr>("pad_after");
  // Don't canonicalize sizes/strides to empty when padding is present;
  // padding requires explicit wraps/strides in the generated DMA BD.
  LogicalResult canonicalizeListsRes = failure();
  if (!padBefore && !padAfter) {
    canonicalizeListsRes = canonicalizeEmptyLists(
        offsets, sizes, strides,
        dyn_cast_if_present<BaseMemRefType>(input_memref.getType()));
  }

  if (failed(composeMemrefRes) && failed(canonicalizeListsRes))
    return failure();
  // Build the rebuilt op first, carry the DMA-steering / runtime-ordering
  // markers across this wrap/stride canonicalization while both ops are live
  // (they are discardable attrs, otherwise lost on rebuild and the AIRToAIE /
  // AIRRtToNpu consumers never fire), then replace -- so `op` is not read after
  // it is erased.
  auto newOp =
      OpT::create(rewriter, op.getLoc(), op->getResultTypes(),
                  op.getAsyncDependencies(), op.getChanName(), op.getIndices(),
                  input_memref, getAsOpFoldResult(offsets),
                  getAsOpFoldResult(sizes), getAsOpFoldResult(strides),
                  /*pad_before=*/padBefore, /*pad_after=*/padAfter);
  copyChannelSteeringAttrs(op, newOp);
  rewriter.replaceOp(op, newOp->getResults());

  return success();
}

// The following methods are required by TilingInterface.
SmallVector<Range> air::ChannelPutOp::getIterationDomain(OpBuilder &builder) {
  air::ChannelInterface put =
      dyn_cast_if_present<air::ChannelInterface>(getOperation());
  return getIterationDomainFromChanIf(builder, put);
}

SmallVector<utils::IteratorType> air::ChannelPutOp::getLoopIteratorTypes() {
  air::ChannelInterface put =
      dyn_cast_if_present<air::ChannelInterface>(getOperation());
  return getLoopIteratorTypesFromChanIf(put);
}

FailureOr<TilingResult>
air::ChannelPutOp::getTiledImplementation(OpBuilder &builder,
                                          ArrayRef<OpFoldResult> offsets,
                                          ArrayRef<OpFoldResult> sizes) {
  air::ChannelInterface put =
      dyn_cast_if_present<air::ChannelInterface>(getOperation());
  return getTiledImplementationFromChanIf<air::ChannelPutOp>(builder, offsets,
                                                             sizes, put);
}

// LLVM 24 added a second overload carrying per-dimension InnerTileAlignment
// hints. The hints only mean something to pack/unpack ops, which relate a tile
// size to an inner tile; a channel put has no such inner tile, so ignore them.
// TableGen declares both overloads whenever the name is listed in
// DeclareOpInterfaceMethods, so this has to be defined rather than inherited.
FailureOr<TilingResult> air::ChannelPutOp::getTiledImplementation(
    OpBuilder &builder, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, ArrayRef<InnerTileAlignment>) {
  return getTiledImplementation(builder, offsets, sizes);
}

LogicalResult air::ChannelPutOp::getResultTilePosition(
    OpBuilder &builder, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, SmallVector<OpFoldResult> &resultOffsets,
    SmallVector<OpFoldResult> &resultSizes) {
  // An optional result (air::AsyncTokenType) may be returned, but it doesn't
  // represent any tile.
  return success();
}

// Validate an air.refeed_count attribute (single-buffer count-free
// re-broadcast). Legal on the channel declaration and as a per-emission
// override on a channel put/get; getRefeedCount reads either carrier. The count
// sizes 32-bit AIE semaphore locks, so it must be a positive integer in
// [1, INT32_MAX] -- reject a malformed value here rather than silently
// narrowing it downstream. No-op when the attribute is absent.
static LogicalResult verifyRefeedCountAttr(Operation *op) {
  auto rc = op->getAttr(air::attrs::RefeedCount);
  if (!rc)
    return success();
  auto rcInt = dyn_cast<IntegerAttr>(rc);
  if (!rcInt)
    return op->emitOpError()
           << "\"" << air::attrs::RefeedCount << "\" must be an integer "
           << "attribute";
  if (rcInt.getInt() < 1 ||
      rcInt.getInt() > std::numeric_limits<int32_t>::max())
    return op->emitOpError() << "\"" << air::attrs::RefeedCount << "\" ("
                             << rcInt.getInt() << ") must be in [1, INT32_MAX]";
  return success();
}

// A put or get names one channel of its bundle: one index per dim of the
// bundle's size, or none on a bundle of a single channel, which then means
// [0, ..., 0]. A constant index is within its dim; a get on a broadcast
// channel addresses the broadcast shape.
static LogicalResult verifyChannelIndices(air::ChannelInterface op,
                                          bool isGet) {
  air::ChannelOp chan = resolveChannelDecl(op);
  if (!chan)
    return success();
  ArrayAttr dims =
      isGet && chan.isBroadcast() ? chan.getBroadcastShape() : chan.getSize();
  SmallVector<int64_t> shape;
  for (Attribute dim : dims) {
    auto size = dyn_cast<IntegerAttr>(dim);
    if (!size)
      return success(); // the declaration's verifier reports it
    shape.push_back(size.getInt());
  }
  auto indices = op.getIndices();
  if (indices.empty()) {
    if (llvm::all_of(shape, [](int64_t s) { return s == 1; }))
      return success();
    return op->emitOpError()
           << "has no channel indices, but @" << chan.getSymName()
           << " is a bundle of more than one channel";
  }
  if (indices.size() != shape.size())
    return op->emitOpError()
           << "has " << indices.size() << " channel indices, but @"
           << chan.getSymName() << " has rank " << shape.size();
  for (auto [i, idx] : llvm::enumerate(indices)) {
    auto c = getConstantIntValue(idx);
    if (c && (*c < 0 || *c >= shape[i]))
      return op->emitOpError()
             << "channel index " << i << " (" << *c << ") is outside @"
             << chan.getSymName() << "'s dimension of size " << shape[i];
  }
  return success();
}

LogicalResult air::ChannelPutOp::verify() {
  if (failed(verifySizesStridesRank(getOperation(), getMixedSrcSizes(),
                                    getMixedSrcStrides(), "src")))
    return failure();
  if (failed(verifyRefeedCountAttr(getOperation())))
    return failure();
  if (failed(verifyChannelIndices(*this, /*isGet=*/false)))
    return failure();

  // Channel bundle indices must not be temporal loop induction variables.
  for (auto [i, idx] : llvm::enumerate(getIndices())) {
    if (scf::getForInductionVarOwner(idx))
      return emitOpError()
             << "channel index " << i
             << " is an scf.for induction variable; channel bundle indices "
                "must not be temporal scf.for induction variables";
  }

  // For channel_type="npu_mmio", the put runs from the host runtime sequence
  // and writes into a tile-local L1 buffer. Its source memref must
  // therefore live in L3 (host memory). Allow lookup-failure to silently
  // pass — that's a separate diagnostic surface.
  if (auto chan = resolveChannelDecl(*this)) {
    if (chan.getChannelType() == "npu_mmio") {
      auto memrefTy = dyn_cast<MemRefType>(getMemref().getType());
      if (memrefTy && memrefTy.getMemorySpaceAsInt() != 0)
        return emitOpError() << "channel_type=\"npu_mmio\" put source must be "
                                "in L3 (memory_space=0), got memory_space="
                             << memrefTy.getMemorySpaceAsInt();
    }
    // For channel_type="gpu_symmetric_heap", the put must be inside an
    // air.rank scope (cross-rank addressing requires a multi-rank world).
    if (chan.getChannelType() == "gpu_symmetric_heap") {
      Operation *p = (*this)->getParentOp();
      while (p && !isa<air::RankOp>(p))
        p = p->getParentOp();
      if (!p)
        return emitOpError()
               << "channel_type=\"gpu_symmetric_heap\" put requires an "
                  "enclosing air.rank scope";
    }
  }

  auto padBefore = getPadBefore();
  auto padAfter = getPadAfter();
  if (padBefore.has_value() != padAfter.has_value())
    return emitOpError(
        "pad_before and pad_after must both be present or both absent");
  if (padBefore.has_value()) {
    if (padBefore->size() != padAfter->size())
      return emitOpError(
          "pad_before and pad_after must have the same number of dimensions");
    for (size_t i = 0; i < padBefore->size(); i++) {
      if ((*padBefore)[i] < 0 || (*padAfter)[i] < 0)
        return emitOpError("padding values must be non-negative");
      if ((*padBefore)[i] > 65535 || (*padAfter)[i] > 65535)
        return emitOpError("padding values must be <= 65535");
    }
  }
  return success();
}

void air::ChannelPutOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                    MLIRContext *context) {
  patterns.add(FoldConstantAccessPattern<air::ChannelPutOp>);
  patterns.add(ComposeMemrefOpOnChannelOp<air::ChannelPutOp>);
  patterns.add(CanonicalizeAsyncOpDeps<air::ChannelPutOp>);
}

//
// Channel get op
//

// The following methods are required by TilingInterface.
SmallVector<Range> air::ChannelGetOp::getIterationDomain(OpBuilder &builder) {
  air::ChannelInterface get =
      dyn_cast_if_present<air::ChannelInterface>(getOperation());
  return getIterationDomainFromChanIf(builder, get);
}

SmallVector<utils::IteratorType> air::ChannelGetOp::getLoopIteratorTypes() {
  air::ChannelInterface get =
      dyn_cast_if_present<air::ChannelInterface>(getOperation());
  return getLoopIteratorTypesFromChanIf(get);
}

FailureOr<TilingResult>
air::ChannelGetOp::getTiledImplementation(OpBuilder &builder,
                                          ArrayRef<OpFoldResult> offsets,
                                          ArrayRef<OpFoldResult> sizes) {
  air::ChannelInterface get =
      dyn_cast_if_present<air::ChannelInterface>(getOperation());
  return getTiledImplementationFromChanIf<air::ChannelGetOp>(builder, offsets,
                                                             sizes, get);
}

// See the ChannelPutOp overload above: the InnerTileAlignment hints are a
// pack/unpack concept and carry no meaning for a channel get.
FailureOr<TilingResult> air::ChannelGetOp::getTiledImplementation(
    OpBuilder &builder, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, ArrayRef<InnerTileAlignment>) {
  return getTiledImplementation(builder, offsets, sizes);
}

LogicalResult air::ChannelGetOp::getResultTilePosition(
    OpBuilder &builder, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, SmallVector<OpFoldResult> &resultOffsets,
    SmallVector<OpFoldResult> &resultSizes) {
  // An optional result (air::AsyncTokenType) may be returned, but it doesn't
  // represent any tile.
  return success();
}

LogicalResult air::ChannelGetOp::verify() {
  if (failed(verifySizesStridesRank(getOperation(), getMixedDstSizes(),
                                    getMixedDstStrides(), "dst")))
    return failure();
  if (failed(verifyRefeedCountAttr(getOperation())))
    return failure();
  if (failed(verifyChannelIndices(*this, /*isGet=*/true)))
    return failure();

  // Channel bundle indices must not be temporal loop induction variables.
  for (auto [i, idx] : llvm::enumerate(getIndices())) {
    if (scf::getForInductionVarOwner(idx))
      return emitOpError()
             << "channel index " << i
             << " is an scf.for induction variable; channel bundle indices "
                "must not be temporal scf.for induction variables";
  }

  // For channel_type="npu_mmio", the destination must be a tile-local L1
  // buffer (memory_space=2): the host writes into it via runtime-sequence
  // blockwrites before the consuming core starts. L2/L3 destinations have
  // no representation in the lowered IR.
  if (auto chan = resolveChannelDecl(*this)) {
    if (chan.getChannelType() == "npu_mmio") {
      auto memrefTy = dyn_cast<MemRefType>(getMemref().getType());
      if (memrefTy && memrefTy.getMemorySpaceAsInt() != 2)
        return emitOpError()
               << "channel_type=\"npu_mmio\" get destination must be "
                  "in L1 (memory_space=2), got memory_space="
               << memrefTy.getMemorySpaceAsInt();
    }
    // For channel_type="gpu_symmetric_heap", the get must be inside an
    // air.rank scope.
    if (chan.getChannelType() == "gpu_symmetric_heap") {
      Operation *p = (*this)->getParentOp();
      while (p && !isa<air::RankOp>(p))
        p = p->getParentOp();
      if (!p)
        return emitOpError()
               << "channel_type=\"gpu_symmetric_heap\" get requires an "
                  "enclosing air.rank scope";
    }
  }

  auto padBefore = getPadBefore();
  auto padAfter = getPadAfter();
  if (padBefore.has_value() != padAfter.has_value())
    return emitOpError(
        "pad_before and pad_after must both be present or both absent");
  if (padBefore.has_value()) {
    if (padBefore->size() != padAfter->size())
      return emitOpError(
          "pad_before and pad_after must have the same number of dimensions");
    for (size_t i = 0; i < padBefore->size(); i++) {
      if ((*padBefore)[i] < 0 || (*padAfter)[i] < 0)
        return emitOpError("padding values must be non-negative");
      if ((*padBefore)[i] > 65535 || (*padAfter)[i] > 65535)
        return emitOpError("padding values must be <= 65535");
    }
  }
  return success();
}

// The herd-side end of an npu_core_stream channel: inside a herd (or what a
// herd lowers to), on a channel of that type, with one index per dimension.
static LogicalResult verifyCoreStreamEnd(Operation *op, StringRef chanName,
                                         OperandRange indices) {
  for (Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
    if (isa<air::HerdOp>(p))
      break;
    if (isa<air::SegmentOp, air::LaunchOp>(p))
      return op->emitOpError("must be inside an air.herd: it names a core's "
                             "stream port");
  }
  auto chan = SymbolTable::lookupNearestSymbolFrom<air::ChannelOp>(
      op, StringAttr::get(op->getContext(), chanName));
  if (!chan)
    return op->emitOpError("channel @") << chanName << " not found";
  if (chan.getChannelType() != "npu_core_stream")
    return op->emitOpError("needs a channel of channel_type "
                           "\"npu_core_stream\", got \"")
           << chan.getChannelType() << "\"";
  if (!indices.empty() && !chan.getSize().empty() &&
      indices.size() != chan.getSize().size())
    return op->emitOpError("expected ")
           << chan.getSize().size() << " channel indices, got "
           << indices.size();
  if (indices.empty() && chan.getBundleSize() > 1)
    return op->emitOpError("needs channel indices: @")
           << chanName << " is a bundle of " << chan.getBundleSize();
  // A receiving end of a broadcast names a destination of the broadcast; any
  // other end, an element of the bundle.
  auto extents = extractFromIntegerArrayAttr<int64_t>(chan.getSize());
  if (isa<air::ChannelStreamGetOp>(op))
    if (auto bcast = chan->getAttrOfType<ArrayAttr>("broadcast_shape")) {
      extents = extractFromIntegerArrayAttr<int64_t>(bcast);
      int64_t dests = llvm::product_of(extents);
      if (indices.empty() && dests > 1)
        return op->emitOpError("needs channel indices: @")
               << chanName << " broadcasts to " << dests << " destinations";
    }
  for (auto [i, idx] : llvm::enumerate(indices)) {
    auto c = getConstantIntValue(idx);
    if (c && i < extents.size() && (*c < 0 || *c >= extents[i]))
      return op->emitOpError("channel index ")
             << i << " is " << *c << ", out of the range [0, " << extents[i]
             << ")";
  }
  return success();
}

LogicalResult air::ChannelStreamGetOp::verify() {
  return verifyCoreStreamEnd(*this, getChanName(), getIndices());
}

LogicalResult air::ChannelStreamPutOp::verify() {
  return verifyCoreStreamEnd(*this, getChanName(), getIndices());
}

void air::ChannelGetOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                    MLIRContext *context) {
  patterns.add(FoldConstantAccessPattern<air::ChannelGetOp>);
  patterns.add(ComposeMemrefOpOnChannelOp<air::ChannelGetOp>);
  patterns.add(CanonicalizeAsyncOpDeps<air::ChannelGetOp>);
}

//
// Channel op
//

LogicalResult air::ChannelOp::verify() {
  // Allow-list of supported channel_type values. Values are namespaced by
  // backend: NPU (AIE) channels use the "npu_" prefix, GPU channels use the
  // "gpu_" prefix. Adding a new transport requires both an entry here and a
  // lowering branch in the appropriate conversion pass.
  StringRef chanType = getChannelType();
  if (chanType != "npu_dma_stream" && chanType != "npu_dma_packet" &&
      chanType != "npu_cascade" && chanType != "npu_mmio" &&
      chanType != "npu_core_stream" && chanType != "gpu_symmetric_heap")
    return emitOpError() << "unsupported channel_type \"" << chanType
                         << "\"; expected one of \"npu_dma_stream\", "
                            "\"npu_dma_packet\", \"npu_cascade\", "
                            "\"npu_mmio\", \"npu_core_stream\", or "
                            "\"gpu_symmetric_heap\"";
  if (auto port = (*this)->getAttrOfType<IntegerAttr>("core_port")) {
    if (chanType != "npu_core_stream")
      return emitOpError("core_port is only meaningful on an "
                         "\"npu_core_stream\" channel");
    if (port.getInt() < 0)
      return emitOpError("core_port must be non-negative");
  }

  if (isBroadcast()) {
    auto bundle_size = getSize();
    auto broadcast_shape = getBroadcastShape();
    if (bundle_size.size() != broadcast_shape.size())
      return emitOpError("bundle rank should match broadcast_shape rank");

    // Validate NumPy-style broadcasting rules for each dimension.
    for (unsigned i = 0; i < bundle_size.size(); i++) {
      auto sizeAttr = dyn_cast_if_present<IntegerAttr>(bundle_size[i]);
      if (!sizeAttr)
        return emitOpError() << "expected integer attribute for size[" << i
                             << "], but found " << bundle_size[i];
      auto bcastAttr = dyn_cast_if_present<IntegerAttr>(broadcast_shape[i]);
      if (!bcastAttr)
        return emitOpError()
               << "expected integer attribute for broadcast_shape[" << i
               << "], but found " << broadcast_shape[i];
      int64_t sizeVal = sizeAttr.getInt();
      int64_t bcastVal = bcastAttr.getInt();
      if (bcastVal < sizeVal)
        return emitOpError() << "broadcast_shape[" << i << "] (" << bcastVal
                             << ") must be >= size[" << i << "] (" << sizeVal
                             << "): broadcasting cannot shrink a dimension";
      if (sizeVal != bcastVal && sizeVal != 1)
        return emitOpError()
               << "size[" << i << "] (" << sizeVal
               << ") is not compatible with broadcast_shape[" << i << "] ("
               << bcastVal << "): size must be 1 or equal to broadcast_shape "
               << "(NumPy broadcasting rules)";
    }
  }

  // air.refeed_count (single-buffer count-free re-broadcast) must be a positive
  // integer count of re-sends. The channel declaration is its authoritative
  // carrier; a put/get may also carry a per-emission override (validated the
  // same way in its own verifier).
  if (failed(verifyRefeedCountAttr(getOperation())))
    return failure();

  // packet_ids pins explicit switchbox routing ids; only meaningful for
  // packet-switched channels. Each id must be a 5-bit AIE pkt_id and unique.
  if (auto pids = (*this)->getAttr(attrs::PacketIDs)) {
    auto arr = dyn_cast<ArrayAttr>(pids);
    if (!arr)
      return emitOpError() << "\"" << attrs::PacketIDs
                           << "\" must be an array attribute";
    if (chanType != "npu_dma_packet")
      return emitOpError()
             << "\"" << attrs::PacketIDs
             << "\" is only valid on a \"npu_dma_packet\" channel";
    uint32_t seen = 0;
    for (auto idAttr : arr) {
      auto idInt = dyn_cast<IntegerAttr>(idAttr);
      if (!idInt)
        return emitOpError() << "\"" << attrs::PacketIDs
                             << "\" elements must be integer attributes";
      int64_t id = idInt.getInt();
      if (id < 0 || id > 31)
        return emitOpError() << "\"" << attrs::PacketIDs << "\" id (" << id
                             << ") must be in [0, 31]";
      if (seen & (1u << id))
        return emitOpError() << "\"" << attrs::PacketIDs << "\" id (" << id
                             << ") is duplicated";
      seen |= (1u << id);
    }
  }
  return success();
}

bool air::channelSourceWritesHeader(air::ChannelOp chanOp) {
  if (!chanOp)
    return false;
  // Several pinned ids on one channel is itself the kernel-written-header
  // contract: the DMA cannot stamp more than one id, so the core must be
  // writing it. See the packet_ids docs on air.channel.
  if (auto pids = chanOp.getPacketIDs(); pids && pids.size() > 1)
    return true;
  return chanOp->hasAttr(air::attrs::KeepPktHeader) ||
         chanOp->hasAttr(air::attrs::SrcWritesPktHeader);
}

int air::ChannelOp::getBroadcastDimension() {
  int broadcastDim = -1;
  auto bundle_size = getSize();
  auto broadcast_shape = getBroadcastShape();
  if (isBroadcast()) {
    for (int i = 0; i < (int)bundle_size.size(); i++) {
      if (dyn_cast_if_present<IntegerAttr>(bundle_size[i]).getInt() !=
          dyn_cast_if_present<IntegerAttr>(broadcast_shape[i]).getInt()) {
        broadcastDim = i;
        break;
      }
    }
  }
  return broadcastDim;
}

static LogicalResult FoldChannel(air::ChannelOp op, PatternRewriter &rewriter) {

  Operation *parent = op;
  std::vector<Operation *> parent_sts;
  while ((parent = parent->getParentOp())) {
    if (parent->hasTrait<OpTrait::SymbolTable>()) {
      parent_sts.push_back(parent);
    }
  }
  if (parent_sts.empty()) {
    return failure();
  }
  for (auto st : parent_sts) {
    if (mlir::SymbolTable::lookupSymbolIn(st, op.getSymName())) {
      auto attr =
          op->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());

      // Any end keeps the channel, a core stream end included.
      bool used = false;
      st->walk([&](air::ChannelEndInterface end) {
        if (end.getChanName() == attr.getValue()) {
          used = true;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
      if (!used) {
        rewriter.eraseOp(op);
        return success();
      }
    }
  }
  return failure();
}

namespace {
// Named so that a pipeline which erases unused channels in bulk
// (air-erase-unused-channels) can turn the per-channel version off.
struct FoldUnusedChannel : public OpRewritePattern<air::ChannelOp> {
  FoldUnusedChannel(MLIRContext *context)
      : OpRewritePattern<air::ChannelOp>(context) {
    setDebugName("FoldUnusedChannel");
  }
  LogicalResult matchAndRewrite(air::ChannelOp op,
                                PatternRewriter &rewriter) const override {
    return FoldChannel(op, rewriter);
  }
};
} // namespace

void air::ChannelOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                 MLIRContext *context) {
  patterns.add<FoldUnusedChannel>(context);
}

//
// ChannelIssue op
//

// Counting tokens (D90).

LogicalResult air::TokenAllocOp::verify() {
  // (an I64Attr's getter is unsigned)
  int64_t init = getInitAttr().getInt();
  if (init < 0)
    return emitOpError("starts at ") << init << "; a count is not negative";
  return success();
}

LogicalResult air::TokenAcquireOp::verify() {
  int64_t amount = getAmountAttr().getInt();
  if (amount < 1)
    return emitOpError("takes ") << amount << "; the amount is at least 1";
  return success();
}

LogicalResult air::TokenReleaseOp::verify() {
  int64_t amount = getAmountAttr().getInt();
  if (amount < 1)
    return emitOpError("adds ") << amount << "; the amount is at least 1";
  return success();
}

LogicalResult air::ChannelIssueOp::verify() {
  if (!getOffset() && !getLength())
    return emitOpError("patches nothing: give it an offset or a length");
  // The issuer is the op's place: a herd's core, or else the host, which
  // cannot read a core's values.
  bool core = getOperation()->getParentOfType<air::HerdOp>();
  for (Operation *p = getOperation()->getParentOp(); p && !core;
       p = p->getParentOp())
    core = p->getName().getStringRef() == "aie.core";
  // A host chain's offset comes from the sequence's arguments, which the
  // host knows.
  if (!core && getOffset() && !getOperation()->hasAttr("air.host_chain"))
    return emitOpError("is issued by the host, which can set a length but not "
                       "an offset a core computes");
  if (core && getLength())
    return emitOpError("is issued by a core, which can set an offset but not "
                       "a length");
  // (the runs of a host chain's transfer: the host writes its chain)
  if (getCount() && !getLength())
    return emitOpError("counts the runs of a transfer whose length the host "
                       "sets; give it a length");
  return success();
}

//
// Custom op
//

void air::CustomOp::build(OpBuilder &builder, OperationState &result,
                          ValueRange asyncDependencies,
                          ValueRange customOperands, bool isAsync,
                          ArrayRef<NamedAttribute> attrs) {

  result.addOperands(asyncDependencies);
  if (isAsync)
    result.addTypes(AsyncTokenType::get(builder.getContext()));
  result.addOperands(customOperands);

  SmallVector<int32_t, 8> segmentSizes(2, 1);
  segmentSizes.front() = asyncDependencies.size();
  segmentSizes.back() = static_cast<int32_t>(customOperands.size());
  result.addAttribute(getOperandSegmentSizeAttr(),
                      builder.getDenseI32ArrayAttr(segmentSizes));

  for (auto attr : attrs)
    if (attr.getName() == getOperandSegmentSizeAttr())
      continue;
    else
      result.addAttribute(attr.getName(), attr.getValue());
}

void air::CustomOp::build(OpBuilder &builder, OperationState &result,
                          ValueRange customOperands) {

  build(builder, result, {}, customOperands, false);
}

void air::CustomOp::print(OpAsmPrinter &p) {

  p << ' ';

  auto nameAttr = (*this)->getAttrOfType<StringAttr>(
      mlir::SymbolTable::getSymbolAttrName());
  if (nameAttr) {
    p.printSymbolName(nameAttr);
    p << ' ';
  }

  printAsyncDependencies(p, *this,
                         (getAsyncToken() ? getAsyncToken().getType() : Type()),
                         getAsyncDependencies());

  if (!getCustomOperands().empty()) {
    auto operands = getCustomOperands();
    p << " operands (";
    for (int i = 0, e = getCustomOperands().size(); i < e; i++) {
      if (i)
        p << ", ";
      p << operands[i];
    }
    p << ") : ";
    for (int i = 0, e = getCustomOperands().size(); i < e; i++) {
      if (i)
        p << ", ";
      p << operands[i].getType();
    }
  }

  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(),
      {getOperandSegmentSizeAttr(), mlir::SymbolTable::getSymbolAttrName()});
}

ParseResult air::CustomOp::parse(OpAsmParser &parser, OperationState &result) {

  SmallVector<OpAsmParser::UnresolvedOperand, 4> asyncDependencies;

  StringAttr nameAttr;
  (void)parser.parseOptionalSymbolName(
      nameAttr, mlir::SymbolTable::getSymbolAttrName(), result.attributes);

  Type asyncTokenType = nullptr;
  if (parseAsyncDependencies(parser, asyncTokenType, asyncDependencies))
    return failure();
  if (asyncTokenType)
    result.addTypes(asyncTokenType);

  auto tokenType = AsyncTokenType::get(parser.getBuilder().getContext());
  if (parser.resolveOperands(asyncDependencies, tokenType, result.operands))
    return failure();

  SmallVector<OpAsmParser::UnresolvedOperand, 4> customOperands;
  SmallVector<Type, 4> types;
  if (succeeded(parser.parseOptionalKeyword("operands"))) {
    if (parser.parseLParen())
      return failure();
    if (parser.parseOptionalRParen()) {
      do {
        OpAsmParser::UnresolvedOperand operand;
        if (parser.parseOperand(operand))
          return failure();
        customOperands.push_back(operand);
      } while (succeeded(parser.parseOptionalComma()));
      if (parser.parseRParen())
        return failure();
      if (parser.parseColonTypeList(types))
        return failure();
    }
  }

  for (int i = 0, e = customOperands.size(); i < e; i++) {
    if (parser.resolveOperand(customOperands[i], types[i], result.operands))
      return failure();
  }

  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();

  SmallVector<int32_t, 8> segmentSizes(2, 1);
  segmentSizes.front() = asyncDependencies.size();
  segmentSizes.back() = customOperands.size();
  result.addAttribute(getOperandSegmentSizeAttr(),
                      parser.getBuilder().getDenseI32ArrayAttr(segmentSizes));
  return success();
}

//
// TranslateOp
//

LogicalResult air::TranslateOp::verify() {
  // The ranks are those of the air.rank around the op; once a lowering has
  // removed it, there is nothing left to check against.
  auto rank = (*this)->getParentOfType<air::RankOp>();
  if (!rank)
    return success();
  auto alloc = traceMemrefSource(getSource()).getDefiningOp<memref::AllocOp>();
  if (!alloc || !alloc->hasAttr("air.symmetric"))
    return success(); // other sources are the caller's contract
  auto allocRank = alloc->getParentOfType<air::RankOp>();
  if (!allocRank)
    return emitOpError("source is an air.symmetric memref.alloc that is not "
                       "inside an air.rank, so it has no copy on other ranks");
  // This rank's own allocation is rank id's; a constant source rank names
  // it for one rank only. Only checked directly in the rank's body: control
  // flow around the op may select the rank it runs on.
  if (allocRank != rank || (*this)->getParentOp() != rank.getOperation())
    return success();
  auto from = getConstantIntValue(getFromRank());
  std::optional<int64_t> numRanks = constantRankCount(allocRank);
  if (from && numRanks && *numRanks > 1)
    return emitOpError() << "source is this rank's own air.symmetric buffer, "
                            "but from_rank is the constant "
                         << *from << ", which is this rank only on one of the "
                         << *numRanks << " ranks";
  return success();
}

OpFoldResult air::TranslateOp::fold(FoldAdaptor adaptor) {
  if (getFromRank() == getToRank())
    return getSource();
  auto fromAttr = dyn_cast_if_present<IntegerAttr>(adaptor.getFromRank());
  auto toAttr = dyn_cast_if_present<IntegerAttr>(adaptor.getToRank());
  if (fromAttr && toAttr && fromAttr.getValue() == toAttr.getValue())
    return getSource();
  return {};
}

} // namespace xilinx

#include "air/Dialect/AIR/AIROpInterfaces.cpp.inc"

#define GET_OP_CLASSES
#include "air/Dialect/AIR/AIR.cpp.inc"
