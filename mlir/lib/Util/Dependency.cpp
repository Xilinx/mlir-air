//===- Dependency.cpp -------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "air/Util/Dependency.h"

#include "air/Util/Util.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/RegionGraphTraits.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"

#define DEBUG_TYPE "air-dependency-util"

using namespace mlir;

namespace xilinx {
namespace air {

using Graph = dependencyGraph::Graph;

// A missing index covers the whole memref, so it matches any index.
bool areEqualIndices(mlir::OpFoldResult index_0, mlir::OpFoldResult index_1) {
  return !index_0 || !index_1 || isEqualConstantIntOrValue(index_0, index_1);
}

bool areEqualIndices(mlir::Value index_0, mlir::Value index_1) {
  return areEqualIndices(OpFoldResult(index_0), OpFoldResult(index_1));
}

void traceDependentInductionVar(SmallVector<Value, 1> candidate_scalar_operands,
                                SmallVector<Value, 1> &loop_dep_history,
                                std::vector<Operation *> &op_history) {
  for (auto operand : candidate_scalar_operands) {
    if (!llvm::isa<IndexType, IntegerType, FloatType>(operand.getType()))
      continue; // Only tracing scalar operands
    // If parent loop op is an scf.for
    if (auto for_op = mlir::scf::getForInductionVarOwner(operand)) {
      loop_dep_history.push_back(for_op.getInductionVar());
    }
    // If parent loop op is an scf.parallel
    if (auto par_op = mlir::scf::getParallelForInductionVarOwner(operand)) {
      for (auto ind_var : par_op.getInductionVars())
        if (ind_var == operand)
          loop_dep_history.push_back(ind_var);
    }

    // If parent loop op is an air.herd
    if (auto hl_op = getHerdArgOwner(operand)) {
      for (auto id : hl_op.getIds()) {
        if (operand == id) {
          loop_dep_history.push_back(id);
        }
      }
    }
  }

  // Recursively trace dependency to loop induction vars
  for (auto operand : candidate_scalar_operands) {
    if (!llvm::isa<IndexType, IntegerType, FloatType>(operand.getType()))
      continue; // Only tracing scalar operands
    auto defOp = operand.getDefiningOp();
    if (defOp) {
      op_history.push_back(defOp);
      traceDependentInductionVar(defOp, loop_dep_history, op_history);
    } else {
      // Trace dependency through a for loop
      if (auto for_op = getForRegionIterArgsOwner(operand)) {
        for (auto iter_arg : for_op.getInitArgs()) {
          if (operand == iter_arg) {
            loop_dep_history.push_back(iter_arg);
          }
        }
      }
      // Trace dependency through a parallel loop
      // TODO: decide if parallel should exist in herd launch
    }
  }
}

// Recursively check for dependency to loop induction vars arising from dma
void traceDependentInductionVar(air::MemcpyInterface memcpyif_op,
                                SmallVector<Value, 1> &loop_dep_history,
                                std::vector<Operation *> &op_history) {
  // Check for immediate dependency to loop induction vars
  SmallVector<Value, 1> candidate_scalar_operands;
  // Only the dynamic entries of the access pattern can carry an induction-var
  // dependence; a compile-time constant has no producer.
  auto collectDynamic = [&](ArrayRef<OpFoldResult> ofrs) {
    for (auto ofr : ofrs)
      if (auto v = dyn_cast_if_present<Value>(ofr))
        candidate_scalar_operands.push_back(v);
  };
  if (memcpyif_op.getSrcMemref()) {
    collectDynamic(memcpyif_op.getMixedSrcOffsets());
    collectDynamic(memcpyif_op.getMixedSrcSizes());
    collectDynamic(memcpyif_op.getMixedSrcStrides());
  }
  if (memcpyif_op.getDstMemref()) {
    collectDynamic(memcpyif_op.getMixedDstOffsets());
    collectDynamic(memcpyif_op.getMixedDstSizes());
    collectDynamic(memcpyif_op.getMixedDstStrides());
  }

  // Check for dependency through any parent affine if guards
  if (auto parentAffineIf =
          memcpyif_op->getParentOfType<affine::AffineIfOp>()) {
    if (parentAffineIf->getParentOfType<air::HerdOp>()) {
      candidate_scalar_operands.insert(candidate_scalar_operands.end(),
                                       parentAffineIf.getOperands().begin(),
                                       parentAffineIf.getOperands().end());
    }
  }

  // Start recursion.
  traceDependentInductionVar(candidate_scalar_operands, loop_dep_history,
                             op_history);
}

// Recursively check for dependency to any loop induction vars
void traceDependentInductionVar(Operation *op,
                                SmallVector<Value, 1> &loop_dep_history,
                                std::vector<Operation *> &op_history) {
  SmallVector<Value, 1> candidate_scalar_operands;
  // Get child op if op is air.execute
  if (auto air_region_op = dyn_cast_if_present<air::ExecuteOp>(op)) {
    if (air_region_op.getRegion().front().getOperations().size() != 2) {
      air_region_op->emitOpError("air::ExecuteOp should have only one child "
                                 "operation beside the terminator");
      return;
    }
    for (auto &child_op : air_region_op.getRegion().front().getOperations()) {
      if (!dyn_cast_if_present<air::ExecuteTerminatorOp>(child_op))
        op = &child_op;
    }
  }
  candidate_scalar_operands.insert(candidate_scalar_operands.end(),
                                   op->getOperands().begin(),
                                   op->getOperands().end());

  // Check for dependency through any parent affine if guards
  if (auto parentAffineIf = op->getParentOfType<affine::AffineIfOp>()) {
    if (parentAffineIf->getParentOfType<air::HerdOp>()) {
      candidate_scalar_operands.insert(candidate_scalar_operands.end(),
                                       parentAffineIf.getOperands().begin(),
                                       parentAffineIf.getOperands().end());
    }
  }

  // Start recursion.
  traceDependentInductionVar(op->getOperands(), loop_dep_history, op_history);
}

// Recursively check for dependency to any air.herd induction variables.
void traceDependentHerdId(Operation *async_op,
                          SmallVector<Value> &loop_dep_history,
                          SmallVector<Operation *> &op_history) {
  if (!isAsyncOp(async_op))
    return;
  // Get child op if async_op is air.execute
  Operation *op = nullptr;
  if (auto air_execute_op = dyn_cast_if_present<air::ExecuteOp>(async_op)) {
    op = &air_execute_op.getChildOps().front();
  } else {
    op = async_op;
  }

  // Check for immediate dependency to loop induction vars
  for (auto operand : op->getOperands()) {
    // If parent loop op is an air.launch_herd
    if (auto hl_op = air::getHerdArgOwner(operand)) {
      for (auto id : hl_op.getIds()) {
        if (operand == id) {
          loop_dep_history.push_back(id);
        }
      }
    }
  }

  // Recursively trace dependency to loop induction vars
  for (auto operand : op->getOperands()) {
    if (operand && llvm::isa<IndexType>(
                       operand.getType())) { // Only tracing scalar operands
      if (operand.getDefiningOp() &&
          mlir::dyn_cast_if_present<air::AsyncOpInterface>(
              operand.getDefiningOp())) {
        op_history.push_back(operand.getDefiningOp());
        traceDependentHerdId(operand.getDefiningOp(), loop_dep_history,
                             op_history);
      } else if (auto scf_for = scf::getForInductionVarOwner(operand)) {
        op_history.push_back(scf_for);
        traceDependentHerdId(scf_for, loop_dep_history, op_history);
      }
    }
  }
}

// Recursively check for dependency to air herd op induction vars.
std::vector<std::tuple<Value, SmallVector<Value>, SmallVector<Operation *>>>
traceDependentHerdId(air::DmaMemcpyNdOp dmaNd_op) {
  // Tuple fields: value, ancestors and producers to those ancestors.
  std::vector<std::tuple<Value, SmallVector<Value>, SmallVector<Operation *>>>
      loop_dep_history;
  // Only the dynamic entries can be (or depend on) a herd id.
  auto seedFrom = [&](ArrayRef<OpFoldResult> ofrs) {
    for (auto ofr : ofrs)
      if (auto v = dyn_cast_if_present<Value>(ofr))
        loop_dep_history.push_back(std::make_tuple(v, SmallVector<Value>{},
                                                   SmallVector<Operation *>{}));
  };
  seedFrom(dmaNd_op.getMixedSrcOffsets());
  seedFrom(dmaNd_op.getMixedSrcSizes());
  seedFrom(dmaNd_op.getMixedSrcStrides());
  seedFrom(dmaNd_op.getMixedDstOffsets());
  seedFrom(dmaNd_op.getMixedDstSizes());
  seedFrom(dmaNd_op.getMixedDstStrides());
  for (auto &elem : loop_dep_history) {
    // If parent loop op is an air.launch_herd
    if (auto hl_op = air::getHerdArgOwner(std::get<0>(elem))) {
      for (auto id : hl_op.getIds()) {
        if (std::get<0>(elem) == id) {
          std::get<1>(elem).push_back(id);
        }
      }
    }
  }

  // Recursively trace dependency to loop induction vars
  for (auto &elem : loop_dep_history) {
    if (std::get<0>(elem) &&
        llvm::isa<IndexType>(
            std::get<0>(elem).getType())) { // Only tracing scalar operands
      if (std::get<0>(elem).getDefiningOp() &&
          mlir::dyn_cast_if_present<air::AsyncOpInterface>(
              std::get<0>(elem).getDefiningOp())) {
        auto ancestor_async_op = std::get<0>(elem).getDefiningOp();
        std::get<2>(elem).push_back(ancestor_async_op);
        traceDependentHerdId(ancestor_async_op, std::get<1>(elem),
                             std::get<2>(elem));
      }
    }
  }

  return loop_dep_history;
}

void eraseAsyncDependencyFromAsyncOp(xilinx::air::AsyncOpInterface op,
                                     Value token) {
  if (!token)
    return;
  if (!llvm::isa<air::AsyncTokenType>(token.getType()))
    return;
  auto dependency_list = op.getAsyncDependencies();
  if (!dependency_list.size())
    return;
  for (int i = dependency_list.size() - 1; i >= 0; i--) {
    if (dependency_list[i] == token) {
      op.eraseAsyncDependency(i);
    }
  }
}

void clearAsyncDependenciesOfAsyncOpImpl(xilinx::air::AsyncOpInterface op) {
  auto dependency_list = op.getAsyncDependencies();
  if (!dependency_list.size())
    return;
  for (int i = dependency_list.size() - 1; i >= 0; i--) {
    op.eraseAsyncDependency(i);
  }
}
void clearAsyncDependenciesOfAsyncOpImpl(scf::ForOp op) {
  SmallVector<Value> operands_without_wait_all;
  for (auto iter_oper : op.getInitArgs()) {
    // Push to vec if unique
    if (std::find(operands_without_wait_all.begin(),
                  operands_without_wait_all.end(),
                  iter_oper) == operands_without_wait_all.end()) {
      operands_without_wait_all.push_back(iter_oper);
    }
  }
  for (auto v : operands_without_wait_all) {
    OpBuilder builder(op);
    SmallVector<Value> dep_list = {};
    air::WaitAllOp wait_all_op_before_loop = xilinx::air::WaitAllOp::create(
        builder, builder.getUnknownLoc(),
        air::AsyncTokenType::get(op->getContext()), dep_list);
    op->replaceUsesOfWith(v, wait_all_op_before_loop.getAsyncToken());
  }
}
void clearAsyncDependenciesOfAsyncOpImpl(scf::ParallelOp op) {
  SmallVector<Value> operands_without_wait_all;
  for (auto init_val : op.getInitVals()) {
    if (auto wa_op =
            dyn_cast_if_present<air::WaitAllOp>(init_val.getDefiningOp())) {
      clearAsyncDependenciesOfAsyncOpImpl(wa_op);
    } else {
      // Push to vec if unique
      if (std::find(operands_without_wait_all.begin(),
                    operands_without_wait_all.end(),
                    init_val) == operands_without_wait_all.end()) {
        operands_without_wait_all.push_back(init_val);
      }
    }
  }
  for (auto v : operands_without_wait_all) {
    OpBuilder builder(op);
    SmallVector<Value> dep_list = {};
    air::WaitAllOp wait_all_op_before_loop = xilinx::air::WaitAllOp::create(
        builder, builder.getUnknownLoc(),
        air::AsyncTokenType::get(op->getContext()), dep_list);
    op->replaceUsesOfWith(v, wait_all_op_before_loop.getAsyncToken());
  }
}
void clearAsyncDependenciesOfAsyncOp(Operation *op) {
  if (!isAsyncOp(op)) {
    return;
  }
  if (auto async_op = dyn_cast_if_present<air::AsyncOpInterface>(op)) {
    clearAsyncDependenciesOfAsyncOpImpl(async_op);
  } else if (auto for_op = dyn_cast_if_present<scf::ForOp>(op)) {
    clearAsyncDependenciesOfAsyncOpImpl(for_op);
  } else if (auto parallel_op = dyn_cast_if_present<scf::ParallelOp>(op)) {
    clearAsyncDependenciesOfAsyncOpImpl(parallel_op);
  } else
    op->emitOpError("unknown async op");
}

// Get loop-carried dependency token from scf loop op
Value getLoopCarriedTokenFromScfOp(scf::ParallelOp op) {
  if (!op.getInitVals().size()) {
    op->emitOpError("has no init_val");
    return nullptr;
  }
  auto token = op.getInitVals()[0];
  if (!llvm::isa<air::AsyncTokenType>(token.getType())) {
    op->emitOpError("init_val is not an async token");
    return nullptr;
  }
  return token;
}
Value getLoopCarriedTokenFromScfOp(scf::ForOp op,
                                   std::string operand_or_argument) {
  if (operand_or_argument == "operand") {
    if (!op.getInitArgs().size()) {
      return nullptr;
    }
    for (auto initArg : op.getInitArgs()) {
      if (isa<air::AsyncTokenType>(initArg.getType()))
        return initArg;
    }
    // No async token found - return nullptr without error
    return nullptr;
  } else if (operand_or_argument == "argument") {
    if (!op.getRegionIterArgs().size()) {
      return nullptr;
    }
    for (auto iterArg : op.getRegionIterArgs()) {
      if (isa<air::AsyncTokenType>(iterArg.getType())) {
        return iterArg;
      }
    }
    // No async token found - return nullptr without error
    return nullptr;
  } else {
    op->emitOpError("unknown string in operand_or_argument");
    return nullptr;
  }
}
air::WaitAllOp assignEmptyWaitAllAtScfForIterArg(OpBuilder builder,
                                                 scf::ForOp &op) {
  auto checkpoint = builder.saveInsertionPoint();
  builder.setInsertionPoint(op);
  air::WaitAllOp sink_wait_all_op = air::WaitAllOp::create(
      builder, op->getLoc(), air::AsyncTokenType::get(builder.getContext()),
      SmallVector<Value>{});
  op->getOpOperand(op.getNumControlOperands())
      .assign(sink_wait_all_op.getAsyncToken());
  builder.restoreInsertionPoint(checkpoint);
  return sink_wait_all_op;
}

// Create scf.reduce op to reduce all async tokens in an scf.parallel
scf::ReduceOp createSCFReduceForAsyncSCFParallel(OpBuilder builder,
                                                 Location loc, Value token,
                                                 MLIRContext *ctx) {
  auto reduce_op = scf::ReduceOp::create(builder, loc, token);
  builder.setInsertionPointToStart(&reduce_op.getRegion(0).front());
  SmallVector<Value, 4> reduce_tokens;
  reduce_tokens.push_back(reduce_op.getRegion(0).front().getArgument(0));
  reduce_tokens.push_back(reduce_op.getRegion(0).front().getArgument(1));
  auto reduce_res = xilinx::air::WaitAllOp::create(
      builder, builder.getUnknownLoc(), air::AsyncTokenType::get(ctx),
      reduce_tokens);
  scf::ReduceReturnOp::create(builder, builder.getUnknownLoc(),
                              reduce_res.getResult(0));
  return reduce_op;
}

// Get dependency list of op
SmallVector<Value> getAsyncDependenciesFromOpImpl(air::AsyncOpInterface op) {
  return op.getAsyncDependencies();
}
SmallVector<Value> getAsyncDependenciesFromOpImpl(scf::ForOp op) {
  return op.getInitArgs();
}
SmallVector<Value> getAsyncDependenciesFromOpImpl(scf::ParallelOp op) {
  return op.getInitVals();
}
SmallVector<Value> getAsyncDependenciesFromOpImpl(affine::AffineIfOp op) {
  SmallVector<Value> depList;
  for (auto operand : op->getOperands()) {
    if (!isa<air::AsyncTokenType>(operand.getType()))
      continue;
    depList.push_back(operand);
  }
  return depList;
}
// Collect async token values used inside a multi-region branch op but defined
// outside it, so that the branch op is seen to depend on the async tokens
// consumed by ops in any of its branches.
//
// Written against getRegions() rather than then/else so it serves scf.if and
// scf.index_switch alike: an n-way branch differs from a 2-way one only in how
// many regions it has, and nothing below reads a region's identity.
SmallVector<Value> getAsyncDependenciesFromBranchRegions(Operation *op) {
  SmallVector<Value> depList;
  for (auto &region : op->getRegions()) {
    region.walk([&](Operation *innerOp) {
      for (auto operand : innerOp->getOperands()) {
        if (!isa<air::AsyncTokenType>(operand.getType()))
          continue;
        // Check if defined outside the branch op.
        if (auto *defOp = operand.getDefiningOp()) {
          if (op->isAncestor(defOp))
            continue;
        } else {
          // Block argument: check if the owning block is inside the branch op.
          auto blockArg = cast<BlockArgument>(operand);
          if (auto *ownerOp = blockArg.getOwner()->getParentOp())
            if (op->isAncestor(ownerOp))
              continue;
        }
        if (llvm::find(depList, operand) == depList.end())
          depList.push_back(operand);
      }
    });
  }
  return depList;
}
SmallVector<Value> getAsyncDependenciesFromOp(Operation *op) {
  if (auto async_op = dyn_cast_if_present<air::AsyncOpInterface>(op))
    return getAsyncDependenciesFromOpImpl(async_op);
  else if (auto for_op = dyn_cast_if_present<scf::ForOp>(op))
    return getAsyncDependenciesFromOpImpl(for_op);
  else if (auto par_op = dyn_cast_if_present<scf::ParallelOp>(op))
    return getAsyncDependenciesFromOpImpl(par_op);
  else if (auto aif_op = dyn_cast_if_present<affine::AffineIfOp>(op))
    return getAsyncDependenciesFromOpImpl(aif_op);
  else if (isa_and_present<scf::IfOp, scf::IndexSwitchOp>(op))
    return getAsyncDependenciesFromBranchRegions(op);
  else
    return SmallVector<Value>();
}

// Get returned async token from op
Value getAsyncTokenFromOpImpl(air::AsyncOpInterface op) {
  return op.getAsyncToken();
}
Value getAsyncTokenFromOpImpl(Operation *op) {
  for (auto res : op->getResults()) {
    if (isa<air::AsyncTokenType>(res.getType()))
      return res;
  }
  return nullptr;
}
Value getAsyncTokenFromOp(Operation *op) {
  if (auto async_op = dyn_cast_if_present<air::AsyncOpInterface>(op))
    return getAsyncTokenFromOpImpl(async_op);
  else
    return getAsyncTokenFromOpImpl(op);
}

// Convert scf.for op to async, by adding an async token iter arg.
struct MakeAsyncScfForPattern : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  MakeAsyncScfForPattern(MLIRContext *ctx, Value token)
      : OpRewritePattern(ctx), token(token) {}

  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const override {
    if (!air::getAsyncDependenciesFromOp(forOp).empty())
      return failure();
    if (!isa<air::AsyncTokenType>(token.getType()))
      return failure();
    if (failed(forOp.replaceWithAdditionalIterOperands(
            rewriter, SmallVector<Value>{token}, true)))
      return failure();
    return success();
  }

private:
  Value token;
};

// Add async dependency to op if unique
void addAsyncDependencyIfNewImpl(air::AsyncOpInterface op, Value token) {
  if (!llvm::isa<air::AsyncTokenType>(token.getType())) {
    op->emitOpError("value is not an async token");
    return;
  }
  bool foundTokenInDepList = false;
  if (op.getAsyncDependencies().size()) {
    for (auto old_dep : op.getAsyncDependencies())
      if (old_dep == token)
        foundTokenInDepList = true;
    if (!foundTokenInDepList) {
      op.addAsyncDependency(token);
    }
  } else {
    op.addAsyncDependency(token);
  }
}
void addAsyncDependencyIfNewImpl(scf::ForOp op, Value token) {
  auto ctx = op->getContext();
  llvm::SetVector<Value> operands_without_wait_all;
  for (auto iter_oper : op.getInitArgs()) {
    if (!isa_and_present<air::AsyncTokenType>(iter_oper.getType()))
      continue;
    auto wa_op = dyn_cast_if_present<air::WaitAllOp>(iter_oper.getDefiningOp());
    if (wa_op && wa_op.getAsyncToken().hasOneUse())
      addAsyncDependencyIfNewImpl(wa_op, token);
    else
      operands_without_wait_all.insert(iter_oper);
  }
  for (auto v : operands_without_wait_all) {
    OpBuilder builder(op);
    SmallVector<Value> dep_list = {token, v};
    air::WaitAllOp wait_all_op_before_loop =
        xilinx::air::WaitAllOp::create(builder, builder.getUnknownLoc(),
                                       air::AsyncTokenType::get(ctx), dep_list);
    op->replaceUsesOfWith(v, wait_all_op_before_loop.getAsyncToken());
  }
  // If scf.for loop isn't async, then make it async.
  if (!isAsyncOp(op)) {
    RewritePatternSet patterns(ctx);
    patterns.insert<MakeAsyncScfForPattern>(ctx, token);
    (void)applyOpPatternsGreedily(ArrayRef<Operation *>{op},
                                  std::move(patterns));
  }
}
void addAsyncDependencyIfNewImpl(scf::ParallelOp op, Value token) {
  SmallVector<Value> operands_without_wait_all;
  for (auto init_val : op.getInitVals()) {
    if (init_val.getDefiningOp() &&
        isa<air::WaitAllOp>(init_val.getDefiningOp())) {
      auto wa_op =
          dyn_cast_if_present<air::WaitAllOp>(init_val.getDefiningOp());
      addAsyncDependencyIfNewImpl(wa_op, token);
    } else {
      // Push to vec if unique
      if (std::find(operands_without_wait_all.begin(),
                    operands_without_wait_all.end(),
                    init_val) == operands_without_wait_all.end()) {
        operands_without_wait_all.push_back(init_val);
      }
    }
  }
  for (auto v : operands_without_wait_all) {
    OpBuilder builder(op);
    SmallVector<Value> dep_list = {};
    air::WaitAllOp wait_all_op_before_loop = xilinx::air::WaitAllOp::create(
        builder, builder.getUnknownLoc(),
        air::AsyncTokenType::get(op->getContext()), dep_list);
    op->replaceUsesOfWith(v, wait_all_op_before_loop.getAsyncToken());
    replaceAllUsesInRegionWith(v, wait_all_op_before_loop.getAsyncToken(),
                               op.getRegion());
    addAsyncDependencyIfNewImpl(wait_all_op_before_loop, v);
    addAsyncDependencyIfNewImpl(wait_all_op_before_loop, token);
  }
}
void addAsyncDependencyIfNewImpl(affine::AffineIfOp op, Value token) {
  // Process operations in the then block
  for (auto &nested_op : op.getThenBlock()->getOperations()) {
    // Skip affine.yield terminators
    if (isa<affine::AffineYieldOp>(nested_op))
      continue;

    // Recursively process nested affine.if operations
    if (auto nested_affine_if =
            dyn_cast_if_present<affine::AffineIfOp>(nested_op)) {
      addAsyncDependencyIfNewImpl(nested_affine_if, token);
    } else {
      // For non-affine.if operations, call addAsyncDependencyIfNew
      addAsyncDependencyIfNew(&nested_op, token);
    }
  }

  // Process operations in the else block if it exists
  if (op.hasElse()) {
    for (auto &nested_op : op.getElseBlock()->getOperations()) {
      // Skip affine.yield terminators
      if (isa<affine::AffineYieldOp>(nested_op))
        continue;

      // Recursively process nested affine.if operations
      if (auto nested_affine_if =
              dyn_cast_if_present<affine::AffineIfOp>(nested_op)) {
        addAsyncDependencyIfNewImpl(nested_affine_if, token);
      } else {
        // For non-affine.if operations, call addAsyncDependencyIfNew
        addAsyncDependencyIfNew(&nested_op, token);
      }
    }
  }
}
void addAsyncDependencyIfNew(Operation *op, Value token) {
  if (!op)
    return;
  if (!isAsyncOp(op))
    return;
  if (!token)
    return;
  if (token.getDefiningOp() && token.getDefiningOp() == op)
    return;
  if (auto async_op = dyn_cast_if_present<air::AsyncOpInterface>(op)) {
    addAsyncDependencyIfNewImpl(async_op, token);
  } else if (auto for_op = dyn_cast_if_present<scf::ForOp>(op)) {
    addAsyncDependencyIfNewImpl(for_op, token);
  } else if (auto parallel_op = dyn_cast_if_present<scf::ParallelOp>(op)) {
    addAsyncDependencyIfNewImpl(parallel_op, token);
  } else if (auto affine_if_op = dyn_cast_if_present<affine::AffineIfOp>(op)) {
    addAsyncDependencyIfNewImpl(affine_if_op, token);
  } else
    op->emitOpError("unknown async op");
}

//===----------------------------------------------------------------------===//
// Channel endpoint identity and FIFO ordering
//===----------------------------------------------------------------------===//

ChannelEndpointKey getChannelEndpointKey(air::ChannelInterface chan) {
  ChannelEndpointKey k;
  k.name = chan.getChanName();
  k.isPut = isa<air::ChannelPutOp>(chan.getOperation());
  for (auto idx : chan.getIndices()) {
    k.indices.push_back(idx);
    k.constIndices.push_back(getConstantIntValue(idx));
  }
  return k;
}

bool sameChannelEndpoint(const ChannelEndpointKey &a,
                         const ChannelEndpointKey &b) {
  if (a.isPut != b.isPut || a.name != b.name)
    return false;
  if (a.indices.size() != b.indices.size())
    return false;
  for (auto it : llvm::zip(a.indices, b.indices))
    if (!areEqualIndices(std::get<0>(it), std::get<1>(it)))
      return false;
  return true;
}

// Is this op a conditional whose arms are guarded straight-line code?
static bool isConditionalOp(Operation *op) {
  return isa<affine::AffineIfOp, scf::IfOp, scf::IndexSwitchOp>(op);
}

// Are `a` and `b` the same value, or computed by the same pure ops from the
// same values? Hoisting copies a selector once per transfer it hoists. `memo`
// holds the pairs already compared, so shared subexpressions are compared once.
static bool sameValue(Value a, Value b,
                      llvm::DenseMap<std::pair<Value, Value>, bool> &memo) {
  if (a == b)
    return true;
  auto [it, fresh] = memo.try_emplace({a, b}, false);
  if (!fresh)
    return it->second;
  Operation *da = a.getDefiningOp(), *db = b.getDefiningOp();
  if (!da || !db || !mlir::isPure(da) || !mlir::isPure(db) ||
      da->getNumRegions() || db->getNumRegions() ||
      cast<OpResult>(a).getResultNumber() !=
          cast<OpResult>(b).getResultNumber())
    return false;
  bool same = OperationEquivalence::isEquivalentTo(
      da, db, [&](Value x, Value y) { return success(sameValue(x, y, memo)); },
      /*markEquivalent=*/nullptr, OperationEquivalence::IgnoreLocations);
  memo[{a, b}] = same;
  return same;
}

static bool sameValue(Value a, Value b) {
  llvm::DenseMap<std::pair<Value, Value>, bool> memo;
  return sameValue(a, b, memo);
}

// Do two conditionals select on the same runtime value?
static bool sameCondition(Operation *a, Operation *b) {
  if (a == b)
    return true;
  if (auto ifA = dyn_cast<scf::IfOp>(a)) {
    auto ifB = dyn_cast<scf::IfOp>(b);
    return ifB && sameValue(ifA.getCondition(), ifB.getCondition());
  }
  if (auto afA = dyn_cast<affine::AffineIfOp>(a)) {
    auto afB = dyn_cast<affine::AffineIfOp>(b);
    return afB && afA.getIntegerSet() == afB.getIntegerSet() &&
           afA.getOperands() == afB.getOperands();
  }
  if (auto swA = dyn_cast<scf::IndexSwitchOp>(a)) {
    auto swB = dyn_cast<scf::IndexSwitchOp>(b);
    return swB && sameValue(swA.getArg(), swB.getArg()) &&
           swA.getCases() == swB.getCases();
  }
  return false;
}

bool sameGuardChain(ArrayRef<std::pair<Operation *, unsigned>> a,
                    ArrayRef<std::pair<Operation *, unsigned>> b) {
  if (a.size() != b.size())
    return false;
  for (auto [ga, gb] : llvm::zip(a, b)) {
    // Different arms of the same condition never run together.
    if (ga.second != gb.second)
      return false;
    if (!sameCondition(ga.first, gb.first))
      return false;
  }
  return true;
}

// Does token `v` wait on token `target`, through the async dependency lists
// of the ops that produce it? `memo` holds each token's answer, so a token
// several paths reach is walked once.
static bool tokenWaitsOn(Value v, Value target,
                         llvm::DenseMap<Value, bool> &memo) {
  if (v == target)
    return true;
  auto [it, fresh] = memo.try_emplace(v, false);
  if (!fresh)
    return it->second;
  Operation *def = v.getDefiningOp();
  bool waits = false;
  if (isa_and_present<scf::IfOp, scf::IndexSwitchOp>(def)) {
    // A branch result waits on `target` only if every arm's yield for it does.
    unsigned i = cast<OpResult>(v).getResultNumber();
    waits = llvm::all_of(def->getRegions(), [&](Region &r) {
      return !r.empty() &&
             tokenWaitsOn(r.front().getTerminator()->getOperand(i), target,
                          memo);
    });
  } else if (def) {
    waits = llvm::any_of(getAsyncDependenciesFromOp(def), [&](Value dep) {
      return tokenWaitsOn(dep, target, memo);
    });
  }
  memo[v] = waits;
  return waits;
}

void getChannelScopeChain(air::ChannelInterface chan, Value directToken,
                          SmallVectorImpl<ChannelScopeLevel> &chain) {
  Block *block = chan->getBlock();
  Value token = directToken;
  SmallVector<std::pair<Operation *, unsigned>> guards;
  chain.push_back({block, token, guards});
  bool viaLoop = false;
  while (Operation *parent = block->getParentOp()) {
    if (auto par = dyn_cast<scf::ParallelOp>(parent)) {
      // A parallel loop of one iteration runs its body once, as a branch
      // taken does: the result its reduction carries this op's token to
      // stands for it (hoisting puts a transfer into such a nest).
      bool oneTrip = llvm::all_of(
          llvm::zip(par.getLowerBound(), par.getUpperBound(), par.getStep()),
          [](auto lus) {
            auto [l, u, st] = lus;
            auto lc = getConstantIntValue(l), uc = getConstantIntValue(u),
                 sc = getConstantIntValue(st);
            return lc && uc && sc && *sc > 0 && *uc > *lc && *uc - *lc <= *sc;
          });
      auto reduce = dyn_cast<scf::ReduceOp>(block->getTerminator());
      if (!oneTrip || !reduce)
        break;
      Value promoted;
      for (auto [i, v] : llvm::enumerate(reduce.getOperands())) {
        llvm::DenseMap<Value, bool> memo;
        if (isa<air::AsyncTokenType>(v.getType()) &&
            tokenWaitsOn(v, token, memo)) {
          promoted = par->getResult(i);
          break;
        }
      }
      if (!promoted)
        break;
      token = promoted;
      block = par->getBlock();
      chain.push_back({block, token, guards, viaLoop});
      continue;
    }
    if (auto loop = dyn_cast<scf::ForOp>(parent)) {
      // The loop result of a yielded token that waits on this op.
      auto yield = cast<scf::YieldOp>(block->getTerminator());
      Value promoted;
      for (auto [i, v] : llvm::enumerate(yield.getOperands())) {
        llvm::DenseMap<Value, bool> memo;
        if (isa<air::AsyncTokenType>(v.getType()) &&
            tokenWaitsOn(v, token, memo)) {
          promoted = loop->getResult(i);
          break;
        }
      }
      if (!promoted)
        break;
      viaLoop = true;
      guards.clear();
      token = promoted;
      block = loop->getBlock();
      chain.push_back({block, token, guards, viaLoop});
      continue;
    }
    if (!isConditionalOp(parent))
      break;
    // Promote to the result that carries `token` out of this arm: the arm's
    // yielded operand that is `token`, or else one that waits on it. A
    // conditional can have several token results --
    // rebuildIndexSwitchWithTrailingAsyncToken appends its summary token after
    // the existing ones -- so taking the first would publish a result that
    // says nothing about this endpoint. Where no yielded operand carries
    // `token`, the relationship cannot be established and the walk stops.
    Operation *term = block->getTerminator();
    if (!term)
      break;
    auto operands = term->getOperands();
    auto it = llvm::find(operands, token);
    if (it == operands.end())
      it = llvm::find_if(operands, [&](Value v) {
        llvm::DenseMap<Value, bool> memo;
        return isa<air::AsyncTokenType>(v.getType()) &&
               tokenWaitsOn(v, token, memo);
      });
    if (it == operands.end())
      break;
    unsigned idx = std::distance(operands.begin(), it);
    if (idx >= parent->getNumResults())
      break;
    Value promoted = parent->getResult(idx);
    if (!isa<air::AsyncTokenType>(promoted.getType()))
      break;
    guards.push_back({parent, block->getParent()->getRegionNumber()});
    token = promoted;
    block = parent->getBlock();
    chain.push_back({block, token, guards, viaLoop});
  }
}

void enforceChannelFifoOrder(Operation *root) {
  // Per scope block, the token of the most recent endpoint at each slot, with
  // the guard chain that token stands behind. walk() runs in program order, so
  // linking each op to its last-seen match builds the nearest-preceding chain
  // in one pass.
  //
  // Publishing at every scope in the chain and looking up innermost-first is
  // what lets a nested endpoint pair with a sibling under the same guard, while
  // a loop boundary keeps the two apart.
  // A loop's token result need not wait on the endpoint before the loop, so
  // publishing it keeps that endpoint's token as well.
  struct Slot {
    ChannelEndpointKey key;
    SmallVector<Value, 2> tokens;
    SmallVector<std::pair<Operation *, unsigned>> guards;
  };
  llvm::DenseMap<Block *, SmallVector<Slot>> lastSeen;
  root->walk([&](air::ChannelInterface chan) {
    auto async = dyn_cast<air::AsyncOpInterface>(chan.getOperation());
    if (!async || !async.getAsyncToken())
      return;
    ChannelEndpointKey key = getChannelEndpointKey(chan);
    SmallVector<ChannelScopeLevel> chain;
    getChannelScopeChain(chan, async.getAsyncToken(), chain);

    auto findSlot = [&](const ChannelScopeLevel &level) -> Slot * {
      auto it = lastSeen.find(level.block);
      if (it == lastSeen.end())
        return nullptr;
      for (auto &slot : it->second)
        if (sameChannelEndpoint(slot.key, key) &&
            sameGuardChain(slot.guards, level.guards))
          return &slot;
      return nullptr;
    };

    // Link to the nearest preceding match, innermost scope outward. A match
    // outside a loop the endpoint is in orders the loop's first iteration; the
    // iteration argument each crossed loop carries this endpoint's token in
    // orders the iterations after it.
    SmallVector<Value> carried;
    for (auto [i, level] : llvm::enumerate(chain)) {
      if (i > 0)
        if (auto loop =
                dyn_cast<scf::ForOp>(chain[i - 1].block->getParentOp())) {
          auto res = cast<OpResult>(level.token);
          carried.push_back(loop.getRegionIterArgs()[res.getResultNumber()]);
        }
      if (Slot *slot = findSlot(level)) {
        // A loop around this endpoint publishes its own result here for an
        // endpoint earlier in its body; the iteration argument stands for it.
        for (Value t : slot->tokens)
          if (Operation *def = t.getDefiningOp();
              !def || !def->isAncestor(chan.getOperation()))
            addAsyncDependencyIfNew(chan.getOperation(), t);
        for (Value t : carried)
          addAsyncDependencyIfNew(chan.getOperation(), t);
        break;
      }
    }

    // Publish at every scope level, so a later endpoint at any of them matches.
    for (auto &level : chain) {
      if (Slot *slot = findSlot(level)) {
        if (!level.viaLoop)
          slot->tokens.clear();
        slot->tokens.push_back(level.token);
        continue;
      }
      lastSeen[level.block].push_back({key, {level.token}, level.guards});
    }
  });
}

bool isAsyncOp(Operation *op) {
  if (!op)
    return false;
  if (llvm::any_of(op->getResults(), [](Value r) {
        return isa<air::AsyncTokenType>(r.getType());
      }))
    return true;
  return false;
}

// Generate a wait_all at the end of block, which gathers all dangling async
// tokens.
air::WaitAllOp generateWaitAllToTerminateBlock(Block &block, OpBuilder &b,
                                               bool isBlocking) {
  llvm::SetVector<Value> blockTokens, danglingTokens;
  blockTokens.insert(block.getArguments().begin(), block.getArguments().end());
  for (auto &o : block.getOperations())
    blockTokens.insert(o.getResults().begin(), o.getResults().end());
  for (auto t : blockTokens) {
    if (!t.use_empty())
      continue;
    if (!isa<air::AsyncTokenType>(t.getType()))
      continue;
    danglingTokens.insert(t);
  }
  if (block.mightHaveTerminator())
    b.setInsertionPoint(block.getTerminator());
  else
    b.setInsertionPointToEnd(&block);
  if (isBlocking)
    return air::WaitAllOp::create(b, b.getUnknownLoc(),
                                  /*result_type*/ Type(),
                                  danglingTokens.takeVector());
  else
    return air::WaitAllOp::create(b, b.getUnknownLoc(),
                                  air::AsyncTokenType::get(b.getContext()),
                                  danglingTokens.takeVector());
}

// Splits an SCF for loop into two for loops, by hoisting target operations in
// for loop to a new for loop located at the same scope.
scf::ForOp hoistTargetOpsToNewSCFFor(PatternRewriter &rewriter,
                                     scf::ForOp for_op,
                                     SmallVector<Operation *> target_ops) {
  auto loc = for_op->getLoc();
  // If target ops are already perfectly nested, then skip
  auto hasNChannelOps = [target_ops](Block *block, unsigned N) {
    unsigned counter = 0;
    block->walk<WalkOrder::PreOrder, ForwardDominanceIterator<>>(
        [target_ops, &counter](Operation *op) {
          if (op->hasTrait<OpTrait::IsIsolatedFromAbove>())
            return WalkResult::skip();
          if (llvm::is_contained(target_ops, op)) {
            counter++;
            return WalkResult::skip();
          }
          if (isa<air::ChannelInterface>(op))
            counter++;
          counter++;
          return WalkResult::advance();
        });
    return counter == N;
  };
  if (hasNChannelOps(for_op.getBody(), 1))
    return for_op;

  rewriter.setInsertionPoint(for_op);
  IRMapping remap;
  auto new_for_op = scf::ForOp::create(rewriter, loc, for_op.getLowerBound(),
                                       for_op.getUpperBound(), for_op.getStep(),
                                       for_op.getInitArgs());
  // Copy select attributes from old loop (sym_name, etc.)
  // Don't copy "unroll" — the new loop is the hoisted subset,
  // not the one targeted for ping-pong.
  if (auto attr =
          for_op->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
    new_for_op->setAttr(SymbolTable::getSymbolAttrName(), attr);
  // Preserve loop_annotation (user code attaches it to disable Peano
  // unrolling). Without this, Peano -O2 aggressively unrolls small-trip
  // loops and blows program memory.
  if (auto attr = for_op->getAttr("loop_annotation"))
    new_for_op->setAttr("loop_annotation", attr);
  // Preserve the user-facing ping-pong opt-out so labeling later still
  // sees it.
  if (auto attr = for_op->getAttr("air.disable_ping_pong"))
    new_for_op->setAttr("air.disable_ping_pong", attr);
  remap.map(for_op.getInductionVar(), new_for_op.getInductionVar());
  remap.map(getLoopCarriedTokenFromScfOp(for_op, "argument"),
            getLoopCarriedTokenFromScfOp(new_for_op, "argument"));
  rewriter.setInsertionPointToStart(new_for_op.getBody());
  // Build up a log of ops to be cloned; using SetVector to avoid repetition.
  llvm::SetVector<Operation *> ops_to_be_cloned;
  for (auto op : target_ops) {
    if (op->getParentOp() != for_op.getOperation())
      continue;
    // Clone defining ops of both the target_op's operands, and any used values
    // within its regions.
    llvm::SetVector<Value> region_opers;
    for (auto &region : op->getRegions())
      getUsedValuesDefinedAbove(region, region_opers);
    region_opers.insert(op->getOperands().begin(), op->getOperands().end());
    SmallVector<Value> region_opers_vec = region_opers.takeVector();
    llvm::SetVector<Operation *> backwardSlices;
    air::getBackwardSliceInRegion(rewriter, &for_op.getRegion(),
                                  region_opers_vec, backwardSlices);
    ops_to_be_cloned.insert(backwardSlices.begin(), backwardSlices.end());
    ops_to_be_cloned.insert(op);
  }

  // Clone all collected operations into the new for loop body
  for (auto o : ops_to_be_cloned)
    rewriter.clone(*o, remap);

  SmallVector<Value> yield_operands;
  // If the new for loop is async, we need to properly terminate it with async
  // tokens
  if (air::isAsyncOp(new_for_op)) {
    // Generate a wait_all op that collects all dangling async tokens in the
    // loop body. This ensures all async operations within the loop are properly
    // synchronized.
    auto waitAllOp = generateWaitAllToTerminateBlock(
        *new_for_op.getBody(), rewriter, /*isBlocking*/ false);
    yield_operands.push_back(getAsyncTokenFromOp(waitAllOp));

    // Create the scf.yield operation for the loop, yielding a wait_all token.
    // The yielded wait_all synchronizes on all operations collected by
    // waitAllOp, allowing the for loop to properly propagate async dependencies
    // to subsequent iterations.
    scf::YieldOp::create(
        rewriter, loc,
        SmallVector<Value>{air::WaitAllOp::create(
                               rewriter, loc,
                               air::AsyncTokenType::get(rewriter.getContext()),
                               yield_operands)
                               ->getResult(0)});
  }

  return new_for_op;
}

// Walk the body of an scf.for loop and attaches an attribute (e.g.,
// "scf.for_result_id") to each operation that defines a value yielded by
// scf.yield. Each label includes the index of the result it corresponds to
// (e.g., 0 for the first result, etc.).
void labelYieldDefiningOpsOfForLoop(scf::ForOp forOp, StringRef attrName) {
  // Get the yield operation in the loop body.
  auto yieldOp =
      dyn_cast_if_present<scf::YieldOp>(forOp.getBody()->getTerminator());
  if (!yieldOp)
    return;

  for (auto it : llvm::enumerate(yieldOp.getOperands())) {
    Value yieldedValue = it.value();
    Operation *defOp = yieldedValue.getDefiningOp();

    // Only label ops that are defined within the loop body
    if (defOp && forOp.getRegion().isAncestor(defOp->getParentRegion())) {
      defOp->setAttr(attrName,
                     IntegerAttr::get(IntegerType::get(forOp->getContext(), 32),
                                      static_cast<int32_t>(it.index())));
    }
  }
}

// Collect operations with the integer attribute "scf.for_result_id" and
// groups them into vectors by the attribute value. Result is a vector of
// vectors Operation*, where each sub-vector corresponds to a specific result
// index.
SmallVector<SmallVector<Operation *>>
collectOpsByScfForResultId(Block &block, StringRef attrName) {
  llvm::DenseMap<int64_t, SmallVector<Operation *>> resultAsMap;
  block.walk([&](Operation *op) {
    auto attr = op->getAttrOfType<IntegerAttr>(attrName);
    if (!attr)
      return;
    int64_t resultId = attr.getInt();
    resultAsMap[resultId].push_back(op);
    op->removeAttr(attrName);
  });

  // Convert to a vector of vectors.
  SmallVector<SmallVector<Operation *>> groupedOps;
  for (auto &entry : resultAsMap) {
    groupedOps.push_back(entry.second);
  }

  return groupedOps;
}

llvm::SmallDenseSet<OpOperand *>
getUsesOfAsyncTokens(const SmallVector<Operation *> &ops) {
  llvm::SmallDenseSet<OpOperand *> uses;

  for (Operation *op : ops) {
    if (!air::isAsyncOp(op))
      continue;
    Value token = air::getAsyncTokenFromOp(op);
    for (OpOperand &use : token.getUses()) {
      uses.insert(&use);
    }
  }

  return uses;
}

// Maintain async token dependencies for unrolled loop ops.
void preserveAsyncDependenciesAfterUnroll(Block &parentBlock) {
  // Collect unrolled ops corresponding to each original loop result
  SmallVector<SmallVector<Operation *>> unrolledOps =
      collectOpsByScfForResultId(parentBlock, "scf.for_result_id");

  // Pass 1: materialize any WaitAllOp wrappers for yield users up front.
  // Batching all structural edits here keeps them from interleaving with the
  // dominance queries below; interleaved inserts otherwise invalidate the
  // block's op-order cache on every use, making isBeforeInBlock O(N^2) on
  // large (fully-unrolled) blocks.
  SmallVector<std::pair<SmallVector<Operation *> *, air::AsyncOpInterface>>
      worklist;
  for (auto &vec : unrolledOps) {
    for (OpOperand *use : getUsesOfAsyncTokens(vec)) {
      Operation *user = use->getOwner();
      if (auto yieldUser = dyn_cast_if_present<scf::YieldOp>(user)) {
        OpBuilder builder(yieldUser);
        user = air::WaitAllOp::create(
            builder, yieldUser->getLoc(),
            air::AsyncTokenType::get(yieldUser->getContext()),
            SmallVector<Value>{use->get()});
        use->assign(user->getResult(0));
      }

      air::AsyncOpInterface asyncUser =
          dyn_cast_if_present<air::AsyncOpInterface>(user);
      if (!asyncUser) {
        user->emitWarning(
            "An async token returned by an unrolled scf.for loop is used by "
            "an op not in AsyncOpInterface type. Only the last unrolled "
            "iteration's dependency is preserved.");
        continue;
      }
      worklist.push_back({&vec, asyncUser});
    }
  }

  // Pass 2: add async dependencies from each dominating unrolled op. Adding an
  // async-dependency operand does not change the CFG, so a single DominanceInfo
  // (and the op-order cache it relies on) stays valid across the whole loop.
  // The tokens are gathered per user and added at once, as adding them one by
  // one rewrites the user's operands each time.
  DominanceInfo domInfo(parentBlock.getParentOp());
  llvm::MapVector<Operation *, llvm::SetVector<Value>> added;
  for (auto &[vec, asyncUser] : worklist) {
    if (!air::isAsyncOp(asyncUser))
      continue;
    for (Operation *op : *vec) {
      if (!air::isAsyncOp(op))
        continue;
      if (!domInfo.properlyDominates(op, asyncUser))
        continue;
      Value token = air::getAsyncTokenFromOp(op);
      if (!token || token.getDefiningOp() == asyncUser)
        continue;
      if (!isa<air::AsyncTokenType>(token.getType())) {
        air::addAsyncDependencyIfNew(asyncUser, token);
        continue;
      }
      if (!llvm::is_contained(asyncUser.getAsyncDependencies(), token))
        added[asyncUser].insert(token);
    }
  }
  for (auto &[user, tokens] : added)
    air::addAsyncDependencies(user, tokens.getArrayRef());
}

// Returns the set of ops in herdBody that must be kept when performing a
// lightweight herd clone: channel ops, allocs, deallocations, wait_alls, the
// terminator, and any ops that transitively define operands consumed by those.
static SetVector<Operation *> collectHerdBodyOpsToKeep(Block &herdBody) {
  BackwardSliceOptions options;
  options.inclusive = true;
  options.omitBlockArguments = true;
  options.filter = [&](Operation *op) { return op->getBlock() == &herdBody; };
  SetVector<Operation *> toKeep;
  for (Operation &op : herdBody) {
    if (isa<air::ChannelInterface, memref::AllocOp, memref::DeallocOp,
            air::WaitAllOp>(op) ||
        op.hasTrait<OpTrait::IsTerminator>())
      (void)getBackwardSlice(&op, &toKeep, options);
  }
  return toKeep;
}

// Lightweight clone of air.HerdOp: creates a new herd shell via OperationState
// with the same operands (remapped through mapper), result types, and
// attributes, but populates the body with ONLY channel ops, allocs,
// deallocations, wait_alls, their transitive operand-defining ops, and the
// terminator. Heavy compute ops whose results do not feed any of the above are
// skipped entirely. Updates mapper with result mappings for the new herd.
static void cloneHerdOpLightweight(OpBuilder &builder, air::HerdOp herdOp,
                                   IRMapping &mapper) {
  Block &origBody = herdOp.getBody().front();
  SetVector<Operation *> toKeep = collectHerdBodyOpsToKeep(origBody);

  // Map operands through the outer mapper.
  SmallVector<Value> mappedOperands;
  for (Value v : herdOp->getOperands())
    mappedOperands.push_back(mapper.lookupOrDefault(v));

  // Create the herd shell via OperationState (no body yet).
  OperationState state(herdOp.getLoc(), air::HerdOp::getOperationName());
  state.addOperands(mappedOperands);
  state.addTypes(herdOp->getResultTypes());
  state.addAttributes(herdOp->getAttrs());
  state.addRegion(); // Placeholder for the body region.
  Operation *newHerd = builder.create(state);

  // Map original herd results -> new herd results.
  for (auto [origRes, newRes] :
       llvm::zip(herdOp->getResults(), newHerd->getResults()))
    mapper.map(origRes, newRes);

  // Create the body block with the same block-argument types as the original.
  Block *newBody = new Block();
  newHerd->getRegion(0).push_back(newBody);
  IRMapping innerMapper;
  for (BlockArgument origArg : origBody.getArguments()) {
    BlockArgument newArg =
        newBody->addArgument(origArg.getType(), origArg.getLoc());
    innerMapper.map(origArg, newArg);
  }

  // Clone only the kept ops in original block order to preserve use-def.
  OpBuilder bodyBuilder(newBody, newBody->end());
  for (Operation &op : origBody) {
    if (toKeep.contains(&op))
      bodyBuilder.clone(op, innerMapper);
  }
}

// Forward declaration for mutual recursion.
static void cloneBlockBodyLightweight(OpBuilder &builder, Block &srcBlock,
                                      IRMapping &mapper);

// Lightweight clone of air.SegmentOp: clones the segment shell and fully
// clones all ops directly in the segment body (including L3 channel ops needed
// by BD folding), but substitutes lightweight copies for any contained
// air.HerdOp. Updates mapper with segment result mappings.
static void cloneSegmentOpLightweight(OpBuilder &builder, air::SegmentOp segOp,
                                      IRMapping &mapper) {
  // Clone segment shell (without regions); this maps operands and results.
  Operation *newSeg = segOp->cloneWithoutRegions(mapper);
  builder.insert(newSeg);

  // Create and populate the segment body block.
  Block &origBody = segOp.getBody().front();
  Block *newBody = new Block();
  newSeg->getRegion(0).push_back(newBody);

  // Map block arguments (segment IDs, sizes, segment_operands).
  IRMapping innerMapper;
  for (BlockArgument origArg : origBody.getArguments()) {
    BlockArgument newArg =
        newBody->addArgument(origArg.getType(), origArg.getLoc());
    innerMapper.map(origArg, newArg);
  }

  // Clone segment body, using lightweight cloning for any air.HerdOp.
  OpBuilder bodyBuilder(newBody, newBody->end());
  cloneBlockBodyLightweight(bodyBuilder, origBody, innerMapper);
}

// Clone all ops in srcBlock into the current builder insertion point.
// HerdOps are cloned lightweight (body stripped to channel ops + deps);
// SegmentOps are cloned with lightweight recursion into their bodies;
// all other ops are cloned fully. mapper is updated with result mappings.
static void cloneBlockBodyLightweight(OpBuilder &builder, Block &srcBlock,
                                      IRMapping &mapper) {
  for (Operation &op : srcBlock) {
    if (auto herdOp = dyn_cast<air::HerdOp>(&op)) {
      cloneHerdOpLightweight(builder, herdOp, mapper);
    } else if (auto segOp = dyn_cast<air::SegmentOp>(&op)) {
      cloneSegmentOpLightweight(builder, segOp, mapper);
    } else {
      builder.clone(op, mapper);
    }
  }
}

// Manually unroll a shim-level scf.for that contains air.SegmentOp or
// air.HerdOp, using lightweight cloning for herd bodies to avoid
// O(N * body_size) IR explosion. Inserts N copies of the loop body before the
// forOp, replaces forOp results with the final iteration's yields, and erases
// the forOp. Returns failure if bounds are not statically known.
static LogicalResult manuallyUnrollForOpLightweight(scf::ForOp forOp) {
  auto maybeCount = air::getStaticScfForTripCountAsInt(forOp);
  if (!maybeCount) {
    forOp->emitOpError("lightweight unroll failed: dynamic trip count");
    return failure();
  }
  unsigned tripCount = *maybeCount;

  if (tripCount == 0) {
    // Loop body never executes: replace results with init args and erase.
    for (auto [result, initArg] :
         llvm::zip(forOp.getResults(), forOp.getInitArgs()))
      result.replaceAllUsesWith(initArg);
    forOp.erase();
    return success();
  }

  auto lbConst = getConstantIntValue(forOp.getLowerBound());
  auto stepConst = getConstantIntValue(forOp.getStep());
  if (!lbConst || !stepConst) {
    forOp->emitOpError("lightweight unroll failed: non-constant bounds");
    return failure();
  }

  // Insert new ops immediately before the forOp.
  OpBuilder builder(forOp);
  auto loc = forOp.getLoc();
  Block &loopBody = forOp.getRegion().front();
  auto yieldOp = cast<scf::YieldOp>(loopBody.getTerminator());

  // prevYields starts as the loop's init args.
  SmallVector<Value> prevYields(forOp.getInitArgs().begin(),
                                forOp.getInitArgs().end());

  for (unsigned i = 0; i < tripCount; ++i) {
    IRMapping mapper;
    // Map the induction variable to a constant for this iteration.
    int64_t ivVal = *lbConst + static_cast<int64_t>(i) * *stepConst;
    Value ivConst = arith::ConstantIndexOp::create(builder, loc, ivVal);
    mapper.map(forOp.getInductionVar(), ivConst);

    // Map iter_args to the previous iteration's yielded values.
    for (auto [iterArg, prevYield] :
         llvm::zip(forOp.getRegionIterArgs(), prevYields))
      mapper.map(iterArg, prevYield);

    // Clone the loop body ops (excluding the yield terminator) with
    // lightweight treatment for air.SegmentOp and air.HerdOp.
    for (Operation &op : loopBody.without_terminator()) {
      if (auto segOp = dyn_cast<air::SegmentOp>(&op)) {
        cloneSegmentOpLightweight(builder, segOp, mapper);
      } else if (auto herdOp = dyn_cast<air::HerdOp>(&op)) {
        cloneHerdOpLightweight(builder, herdOp, mapper);
      } else {
        builder.clone(op, mapper);
      }
    }

    // Collect this iteration's yielded values for the next iteration.
    prevYields.clear();
    for (Value yieldVal : yieldOp.getOperands())
      prevYields.push_back(mapper.lookupOrDefault(yieldVal));
  }

  // Replace forOp results with the final iteration's yields and erase.
  for (auto [result, finalYield] : llvm::zip(forOp.getResults(), prevYields))
    result.replaceAllUsesWith(finalYield);
  forOp.erase();
  return success();
}

// Fully unrolls an `scf.for` loop while preserving async token dependencies.
//
// This function labels the operations that define the values yielded by
// `scf.yield`, then performs full unrolling of the loop. After unrolling,
// it identifies async-producing operations corresponding to each yielded value
// and ensures that any users of the original loop results (which consume async
// tokens) are updated to depend on the corresponding unrolled ops that dominate
// them.
//
// If `annotateFn` is provided, it is passed to `loopUnrollByFactor` for result
// tagging.
//
// For shim-level loops (loops whose bodies contain air.SegmentOp or directly
// contain air.HerdOp), lightweight unrolling is used: herd bodies are NOT
// deep-cloned N times. Instead, only channel ops, allocs, and their transitive
// operand-defining ops are cloned into each iteration's herd copy. This avoids
// O(N * body_size) IR explosion while preserving all channel ops needed by
// downstream passes (BD folding, air-to-std channel matching).
LogicalResult loopUnrollFullWithAsyncTokenPreserved(
    scf::ForOp forOp,
    function_ref<void(unsigned, Operation *, OpBuilder)> annotateFn) {
  // Label the ops that define values yielded by scf.yield
  labelYieldDefiningOpsOfForLoop(forOp, "scf.for_result_id");

  Block *parentBlock = forOp->getBlock();

  // For shim-level loops containing segments or herds, use lightweight
  // unrolling to avoid O(N * herd_body_size) deep-clone cost.
  bool containsSegmentOrHerd = false;
  forOp->walk([&](Operation *op) -> WalkResult {
    if (isa<air::SegmentOp, air::HerdOp>(op)) {
      containsSegmentOrHerd = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });

  if (!annotateFn && containsSegmentOrHerd) {
    if (failed(manuallyUnrollForOpLightweight(forOp)))
      return failure();
    preserveAsyncDependenciesAfterUnroll(*parentBlock);
    return success();
  }

  // Fully unroll the loop
  if (annotateFn) {
    auto unroll_factor = air::getStaticScfForTripCountAsInt(forOp);
    if (!unroll_factor) {
      forOp->emitOpError("failed to fully unroll: dynamic loop bound.");
      return failure();
    }
    if (failed(loopUnrollByFactor(forOp, *unroll_factor, annotateFn))) {
      forOp->emitOpError("failed to fully unroll.");
      return failure();
    }
  } else {
    if (failed(loopUnrollFull(forOp))) {
      forOp->emitOpError("failed to fully unroll.");
      return failure();
    }
  }

  preserveAsyncDependenciesAfterUnroll(*parentBlock);
  return success();
}

// Returns true if `forOp`'s trip count is provably a multiple of `factor`.
// Conservatively handles the common dynamic case `for %i = 0 to (x * C) step 1`
// where `C % factor == 0` (so the trip count `C * x` is divisible by `factor`),
// in addition to constant trip counts.
bool isTripCountDivisibleByFactor(scf::ForOp forOp, uint64_t factor) {
  if (factor == 0)
    return false;
  if (auto ct = forOp.getStaticTripCount())
    return (ct->getSExtValue() % (int64_t)factor) == 0;
  // Dynamic bound: require lb == 0, step == 1, ub == muli(_, C) with
  // C % factor == 0 (constant on either operand).
  auto lb = getConstantIntValue(forOp.getLowerBound());
  auto step = getConstantIntValue(forOp.getStep());
  if (!lb || *lb != 0 || !step || *step != 1)
    return false;
  if (auto mul = forOp.getUpperBound().getDefiningOp<arith::MulIOp>()) {
    for (Value operand : {mul.getLhs(), mul.getRhs()})
      if (auto c = getConstantIntValue(operand))
        if (*c != 0 && (*c % (int64_t)factor) == 0)
          return true;
    return false;
  }
  // The same bound written as one affine map rather than an arith chain. A
  // frontend that folds index arithmetic into affine.apply -- which AIR's own
  // dependency analysis and DMA specialisation prefer -- would otherwise lose
  // this, and lose it silently: the loop still unrolls, with a dead runtime
  // epilogue whose never-filled DMA BD ring slots corrupt the count-free ring
  // locks. getLargestKnownDivisor answers exactly the question asked here.
  if (auto apply =
          forOp.getUpperBound().getDefiningOp<affine::AffineApplyOp>()) {
    AffineMap map = apply.getAffineMap();
    if (map.getNumResults() != 1)
      return false;
    return (map.getResult(0).getLargestKnownDivisor() % (int64_t)factor) == 0;
  }
  return false;
}

// Unrolls an `scf.for` loop by a given factor while preserving async token
// dependencies.
//
// This function first labels operations that define yielded values, then
// performs unrolling by the specified factor using `loopUnrollByFactor`.
// After unrolling, it ensures that users of async tokens returned by the
// original loop are properly connected to async-producing ops from unrolled
// iterations, based on SSA dominance rules.
LogicalResult loopUnrollByFactorWithAsyncTokenPreserved(
    scf::ForOp forOp, uint64_t unrollFactor,
    function_ref<void(unsigned, Operation *, OpBuilder)> annotateFn) {
  // Label the ops that define values yielded by scf.yield
  labelYieldDefiningOpsOfForLoop(forOp, "scf.for_result_id");

  Block *parentBlock = forOp->getBlock();

  // For a dynamic bound that is provably divisible by the unroll factor (e.g.
  // a runtime `2*J2` trip count unrolled by 2), MLIR still emits a runtime
  // epilogue/remainder loop because it cannot statically prove divisibility.
  // That dead remainder lowers to extra (never-filled) DMA BD ring slots and
  // corrupts the count-free ring locks. Detect divisibility up front so we can
  // erase the zero-trip epilogue afterwards.
  bool divisible = isTripCountDivisibleByFactor(forOp, unrollFactor);

  // Unroll the loop by factor
  auto info = loopUnrollByFactor(forOp, unrollFactor, annotateFn);
  if (failed(info)) {
    forOp->emitOpError("failed to fully unroll.");
    return failure();
  }

  // Erase the provably-dead epilogue loop. With zero trip count its results
  // equal its init args, so rewire result uses to the init args first.
  if (divisible && info->epilogueLoopOp) {
    scf::ForOp epi = *info->epilogueLoopOp;
    for (auto [res, init] : llvm::zip(epi.getResults(), epi.getInitArgs()))
      res.replaceAllUsesWith(init);
    epi.erase();
  }

  preserveAsyncDependenciesAfterUnroll(*parentBlock);
  return success();
}

// Unroll scf.parallel ops.
LogicalResult unrollScfParallel(
    OpBuilder builder, scf::ParallelOp par, IRMapping remap,
    llvm::DenseMap<Operation *, SmallVector<Operation *>> &opMap) {
  auto loc = par->getLoc();
  auto ctx = par->getContext();
  SmallVector<int, 2> lbs_spatial, ubs_spatial;
  air::getSizesFromSpatialLoop(par.getOperation(), lbs_spatial, ubs_spatial);
  std::vector<unsigned> par_size;
  unsigned par_vol = 1;
  for (unsigned i = 0; i < lbs_spatial.size(); i++) {
    par_size.push_back(ubs_spatial[i] - lbs_spatial[i] + 1);
    par_vol *= ubs_spatial[i] - lbs_spatial[i] + 1;
  }
  SmallVector<Value> yieldedTokens;
  Operation *curr_new_op = nullptr;
  for (unsigned iter = 0; iter < par_vol; iter++) {
    IRMapping localRemap = remap;
    std::vector<unsigned> position =
        air::getMDVectorFromIterator(par_size, iter);
    for (unsigned i = 0; i < position.size(); i++) {
      localRemap.map(par.getInductionVars()[i],
                     arith::ConstantIndexOp::create(
                         builder, builder.getUnknownLoc(),
                         position[i] * *getConstantIntValue(par.getStep()[i]) +
                             *getConstantIntValue(par.getLowerBound()[i])));
    }
    SmallVector<Value> yieldedTokensInIter;
    // Clone ops
    for (auto &op : par.getBody()->without_terminator()) {
      curr_new_op = builder.clone(op, localRemap);
      if (air::getAsyncTokenFromOp(curr_new_op))
        yieldedTokensInIter.push_back(air::getAsyncTokenFromOp(curr_new_op));
      opMap[&op].push_back(curr_new_op);
    }
    // Unroll air.wait_all token reduction
    if (getAsyncTokenFromOp(par)) {
      auto yieldedWaitAll = air::WaitAllOp::create(
          builder, loc, air::AsyncTokenType::get(builder.getContext()),
          yieldedTokensInIter);
      yieldedTokens.push_back(yieldedWaitAll.getAsyncToken());
    }
  }

  if (auto parToken = getAsyncTokenFromOp(par)) {
    parToken.replaceAllUsesWith(
        air::WaitAllOp::create(builder, loc, air::AsyncTokenType::get(ctx),
                               yieldedTokens)
            .getAsyncToken());
  }
  return success();
}

// Separate one scf.parallel with multiple loops into two scf.parallels, with
// the outer parallel containing the specified dimensions.
FailureOr<std::pair<scf::ParallelOp, scf::ParallelOp>>
separateScfParallelByDims(RewriterBase &rewriter, scf::ParallelOp par,
                          IRMapping remap, SmallVector<int> dims) {
  if (par.getNumLoops() < dims.size())
    return failure();
  auto loc = par->getLoc();
  // Separate scf.parallel into multiple scf.parallel loops
  SmallVector<Value> lbs = par.getLowerBound();
  SmallVector<Value> ubs = par.getUpperBound();
  SmallVector<Value> steps = par.getStep();
  SmallVector<Value> inits = par.getInitVals();

  SmallVector<Value> outerLbs, outerUbs, outerSteps, innerLbs, innerUbs,
      innerSteps;
  for (unsigned i = 0; i < par.getNumLoops(); i++) {
    if (llvm::is_contained(dims, i)) {
      outerLbs.push_back(lbs[i]);
      outerUbs.push_back(ubs[i]);
      outerSteps.push_back(steps[i]);
    } else {
      innerLbs.push_back(lbs[i]);
      innerUbs.push_back(ubs[i]);
      innerSteps.push_back(steps[i]);
    }
  }

  auto outerPar = scf::ParallelOp::create(rewriter, loc, outerLbs, outerUbs,
                                          outerSteps, inits);
  rewriter.setInsertionPointToStart(outerPar.getBody());
  auto innerPar = scf::ParallelOp::create(rewriter, loc, innerLbs, innerUbs,
                                          innerSteps, inits);
  int innerIdx = 0;
  int outerIdx = 0;
  for (unsigned i = 0; i < par.getNumLoops(); i++) {
    if (llvm::is_contained(dims, i)) {
      remap.map(par.getInductionVars()[i],
                outerPar.getInductionVars()[outerIdx]);
      outerIdx++;
    } else {
      remap.map(par.getInductionVars()[i],
                innerPar.getInductionVars()[innerIdx]);
      innerIdx++;
    }
  }

  // Clone body with remap.
  rewriter.setInsertionPointToStart(innerPar.getBody());
  for (auto &o : par.getOps()) {
    rewriter.clone(o, remap);
  }

  // Clone the terminator.
  auto term = innerPar.getBody()->getTerminator();
  rewriter.setInsertionPointToEnd(&outerPar.getRegion().front());
  remap.map(term->getOperands(), innerPar->getResults());
  rewriter.clone(*term, remap);

  rewriter.replaceOp(par, outerPar);

  return std::make_pair(outerPar, innerPar);
}

// Unroll scf.parallel ops along a specific set of dimensions.
LogicalResult unrollScfParallelOnDims(
    RewriterBase &rewriter, scf::ParallelOp par, IRMapping remap,
    SmallVector<int> dims,
    llvm::DenseMap<Operation *, SmallVector<Operation *>> &opMap) {

  // Separate the parallel op into two parallel ops, with the outer loop
  // containing dimensions specified in dims.
  auto sepRes = separateScfParallelByDims(rewriter, par, remap, dims);
  if (failed(sepRes))
    return failure();
  auto [outerPar, innerPar] = *sepRes;

  // Unroll outer parallel.
  rewriter.setInsertionPoint(outerPar);
  IRMapping unrollRemap;
  if (failed(unrollScfParallel(rewriter, outerPar, unrollRemap, opMap)))
    return failure();

  if (air::isAsyncOp(outerPar)) {
    rewriter.setInsertionPoint(outerPar);
    auto waitAll =
        air::replaceAsyncOpWithWaitAll(rewriter, unrollRemap, outerPar, false);
    air::getAsyncTokenFromOp(outerPar).replaceAllUsesWith(
        waitAll.getAsyncToken());
  }
  rewriter.eraseOp(outerPar);
  return success();
}

// Unroll air.channel.put/get in scf.parallel.
struct unrollAIRChannelPutInScfParallelPattern
    : public OpRewritePattern<air::ChannelPutOp> {
  using OpRewritePattern<air::ChannelPutOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(air::ChannelPutOp put,
                                PatternRewriter &rewriter) const override {
    scf::ParallelOp parParentOp = put->getParentOfType<scf::ParallelOp>();
    SmallVector<scf::ParallelOp> parOps;
    while (parParentOp) {
      parOps.push_back(parParentOp);
      parParentOp = parParentOp->getParentOfType<scf::ParallelOp>();
    }
    if (parOps.empty())
      return failure();
    IRMapping remap;
    llvm::DenseMap<Operation *, SmallVector<Operation *>> opMap;
    for (auto par : parOps) {
      rewriter.setInsertionPoint(par);
      auto res = unrollScfParallel(rewriter, par, remap, opMap);
      if (res.failed())
        return failure();
      rewriter.eraseOp(par);
    }
    return success();
  }

private:
};
struct unrollAIRChannelGetInScfParallelPattern
    : public OpRewritePattern<air::ChannelGetOp> {
  using OpRewritePattern<air::ChannelGetOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(air::ChannelGetOp get,
                                PatternRewriter &rewriter) const override {
    scf::ParallelOp parParentOp = get->getParentOfType<scf::ParallelOp>();
    SmallVector<scf::ParallelOp> parOps;
    while (parParentOp) {
      parOps.push_back(parParentOp);
      parParentOp = parParentOp->getParentOfType<scf::ParallelOp>();
    }
    if (parOps.empty())
      return failure();
    IRMapping remap;
    llvm::DenseMap<Operation *, SmallVector<Operation *>> opMap;
    for (auto par : parOps) {
      rewriter.setInsertionPoint(par);
      auto res = unrollScfParallel(rewriter, par, remap, opMap);
      if (res.failed())
        return failure();
      rewriter.eraseOp(par);
    }
    return success();
  }

private:
};

// Erase empty async scf.parallel ops. Non-empty reduce op region, if filled
// with air.wait_all, doesn't get automatically canonicalized.
struct EmptyAIRAsyncScfParallelRemovalPattern
    : public OpRewritePattern<scf::ParallelOp> {
  using OpRewritePattern<scf::ParallelOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ParallelOp par,
                                PatternRewriter &rewriter) const override {
    if (llvm::all_of(par.getBody()->without_terminator(), [](Operation &op) {
          return air::isPure(&op) || isa<air::WaitAllOp>(op);
        })) {
      rewriter.replaceOpWithNewOp<air::WaitAllOp>(
          par, air::AsyncTokenType::get(par->getContext()),
          getAsyncDependenciesFromOp(par));
      return success();
    }
    return failure();
  }

private:
};

void populateAIRunrollAIRChannelPutGetInScfParallelPatterns(
    RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns.insert<unrollAIRChannelPutInScfParallelPattern,
                  unrollAIRChannelGetInScfParallelPattern,
                  EmptyAIRAsyncScfParallelRemovalPattern>(ctx);
  air::WaitAllOp::getCanonicalizationPatterns(patterns, ctx);
  air::ExecuteOp::getCanonicalizationPatterns(patterns, ctx);
  affine::AffineApplyOp::getCanonicalizationPatterns(patterns, ctx);
}

// Replace async op with wait_all op
air::WaitAllOp replaceAsyncOpWithWaitAll(OpBuilder builder, IRMapping &remap,
                                         Operation *op, bool cloneDepList) {
  if (!air::isAsyncOp(op)) {
    op->emitOpError("op isn't an async op");
    return air::WaitAllOp();
  }
  SmallVector<Value> dep_list_remap;
  if (cloneDepList) {
    for (auto dep : air::getAsyncDependenciesFromOp(op)) {
      dep_list_remap.push_back(remap.lookupOrDefault(dep));
    }
  }
  auto wa_op = air::WaitAllOp::create(
      builder, builder.getUnknownLoc(),
      air::AsyncTokenType::get(op->getContext()), dep_list_remap);
  remap.map(air::getAsyncTokenFromOp(op), wa_op.getAsyncToken());
  return wa_op;
}

// Get memref operands which are read accessed by op. Each entry has the
// following format: pair<memref, tuple<offsets, sizes, strides>>.
FailureOr<SmallVector<MemrefAccessPattern>>
getAllReadAccessedMemrefOperandsFromOp(Operation *op) {
  SmallVector<MemrefAccessPattern> operands;
  if (!op)
    return failure();
  auto getMemrefEntry = [](Value memref) {
    air::MemrefAccessPattern entry;
    entry.first = memref;
    return entry;
  };
  auto getMemrefAndAccessPatternEntry =
      [](Value memref, ArrayRef<OpFoldResult> offsets,
         ArrayRef<OpFoldResult> sizes, ArrayRef<OpFoldResult> strides) {
        air::MemrefAccessPattern entry;
        entry.first = memref;
        std::get<0>(entry.second).assign(offsets.begin(), offsets.end());
        std::get<1>(entry.second).assign(sizes.begin(), sizes.end());
        std::get<2>(entry.second).assign(strides.begin(), strides.end());
        return entry;
      };
  auto pushMemrefEntryToVector = [](auto entry, auto &vector) {
    if (!isa<BaseMemRefType>(entry.first.getType()))
      return;
    vector.push_back(entry);
  };
  // Below is an incomplete list of common mlir ops that provide interfaces
  // allowing for separating read and write accesses in its operands.
  if (auto linalgop = dyn_cast_if_present<linalg::LinalgOp>(op)) {
    for (auto oper : linalgop.getDpsInputs())
      pushMemrefEntryToVector(getMemrefEntry(oper), operands);
  } else if (auto memref_copy = dyn_cast_if_present<memref::CopyOp>(op)) {
    pushMemrefEntryToVector(getMemrefEntry(memref_copy.getSource()), operands);
  } else if (auto memcpy =
                 mlir::dyn_cast_if_present<xilinx::air::MemcpyInterface>(op)) {
    if (memcpy.getSrcMemref())
      pushMemrefEntryToVector(
          getMemrefAndAccessPatternEntry(
              memcpy.getSrcMemref(), memcpy.getMixedSrcOffsets(),
              memcpy.getMixedSrcSizes(), memcpy.getMixedSrcStrides()),
          operands);
  } else if (auto loadOp = dyn_cast_if_present<memref::LoadOp>(op)) {
    // memref.load reads from the memref
    pushMemrefEntryToVector(getMemrefEntry(loadOp.getMemRef()), operands);
  } else if (isa<memref::StoreOp>(op)) {
    // memref.store writes to the memref -- no read of the memref itself
  } else { // If unknown op, then assume all operands are read.
    for (auto oper : op->getOperands())
      pushMemrefEntryToVector(getMemrefEntry(oper), operands);
  }

  // if operand is defined by a memref reshape op
  // TODO: fix me
  for (auto &oper : operands) {
    if (isa_and_present<memref::ReshapeOp, memref::ExpandShapeOp,
                        memref::CollapseShapeOp>(oper.first.getDefiningOp())) {
      oper.first = oper.first.getDefiningOp()->getOperand(0);
    }
  }
  return operands;
}

// Get memref operands which are write accessed by op. Each entry has the
// following format: pair<memref, tuple<offsets, sizes, strides>>.
FailureOr<SmallVector<MemrefAccessPattern>>
getAllWriteAccessedMemrefOperandsFromOp(Operation *op) {
  SmallVector<MemrefAccessPattern> operands;
  if (!op)
    return failure();
  auto getMemrefEntry = [](Value memref) {
    air::MemrefAccessPattern entry;
    entry.first = memref;
    return entry;
  };
  auto getMemrefAndAccessPatternEntry =
      [](Value memref, ArrayRef<OpFoldResult> offsets,
         ArrayRef<OpFoldResult> sizes, ArrayRef<OpFoldResult> strides) {
        air::MemrefAccessPattern entry;
        entry.first = memref;
        std::get<0>(entry.second).assign(offsets.begin(), offsets.end());
        std::get<1>(entry.second).assign(sizes.begin(), sizes.end());
        std::get<2>(entry.second).assign(strides.begin(), strides.end());
        return entry;
      };
  auto pushMemrefEntryToVector = [](auto entry, auto &vector) {
    if (!isa<BaseMemRefType>(entry.first.getType()))
      return;
    vector.push_back(entry);
  };
  // Below is an incomplete list of common mlir ops that provide interfaces
  // allowing for separating read and write accesses in its operands.
  if (auto linalgop = dyn_cast_if_present<linalg::LinalgOp>(op)) {
    for (auto oper :
         llvm::concat<Value>(linalgop.getDpsInits(), linalgop->getResults()))
      pushMemrefEntryToVector(getMemrefEntry(oper), operands);
  } else if (auto memref_copy = dyn_cast_if_present<memref::CopyOp>(op)) {
    pushMemrefEntryToVector(getMemrefEntry(memref_copy.getTarget()), operands);
  } else if (auto memcpy =
                 mlir::dyn_cast_if_present<xilinx::air::MemcpyInterface>(op)) {
    if (memcpy.getDstMemref())
      pushMemrefEntryToVector(
          getMemrefAndAccessPatternEntry(
              memcpy.getDstMemref(), memcpy.getMixedDstOffsets(),
              memcpy.getMixedDstSizes(), memcpy.getMixedDstStrides()),
          operands);
  } else if (auto storeOp = dyn_cast_if_present<memref::StoreOp>(op)) {
    // memref.store writes to the memref destination only
    pushMemrefEntryToVector(getMemrefEntry(storeOp.getMemRef()), operands);
  } else if (isa<memref::LoadOp>(op)) {
    // memref.load reads from the memref -- no write access
  } else { // If unknown op, then assume all operands and results are written
           // to.
    for (auto oper : llvm::concat<Value>(op->getOperands(), op->getResults()))
      pushMemrefEntryToVector(getMemrefEntry(oper), operands);
  }
  return operands;
}

HierarchyArgAccess getHierarchyArgAccess(Value kernelArg) {
  bool read = false;
  llvm::SmallPtrSet<Value, 8> seen;
  SmallVector<Value> work{kernelArg};
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    // The read helper reports a read through a reshape under the reshape's
    // source.
    Value readName = v;
    if (Operation *def = v.getDefiningOp())
      if (isa<memref::ReshapeOp, memref::ExpandShapeOp,
              memref::CollapseShapeOp>(def))
        readName = def->getOperand(0);
    for (OpOperand &u : v.getUses()) {
      Operation *user = u.getOwner();
      if (auto view = dyn_cast<ViewLikeOpInterface>(user)) {
        if (view.getViewSource() == v) {
          llvm::append_range(work, user->getResults());
          continue;
        }
      }
      if (auto hier = dyn_cast<air::HierarchyInterface>(user)) {
        bool isKernelOperand = false;
        for (unsigned i = 0; i < hier.getNumKernelOperands(); i++)
          if (u.is(hier.getKernelOperand(i))) {
            work.push_back(hier.getKernelArgument(i));
            isKernelOperand = true;
          }
        if (isKernelOperand)
          continue;
      }
      auto writes = getAllWriteAccessedMemrefOperandsFromOp(user);
      auto reads = getAllReadAccessedMemrefOperandsFromOp(user);
      if (failed(writes) || failed(reads))
        return HierarchyArgAccess::Write;
      if (llvm::any_of(*writes, [&](const MemrefAccessPattern &entry) {
            return entry.first == v;
          }))
        return HierarchyArgAccess::Write;
      if (!llvm::any_of(*reads, [&](const MemrefAccessPattern &entry) {
            return entry.first == readName;
          }))
        return HierarchyArgAccess::Write;
      read = true;
    }
  }
  return read ? HierarchyArgAccess::Read : HierarchyArgAccess::None;
}

// Get index or scalar operands accessed by op.
FailureOr<SmallVector<Value>>
getAllAccessedScalarOperandsFromOp(Operation *op) {
  SmallVector<Value> operands;
  if (!op)
    return failure();
  for (Value oper : op->getOperands()) {
    Type type = oper.getType();
    if (isa<IndexType>(type) || isa<IntegerType>(type) || isa<FloatType>(type))
      operands.push_back(oper);
  }
  return operands;
}

//===----------------------------------------------------------------------===//
// Dependency graph
//===----------------------------------------------------------------------===//

// Recursively parse all dependency edges in the given graph and its subgraphs.
// This function walks the hierarchy of the dependencyGraph and applies
// parseDependencyEdgesInGraph to each level.
void dependencyCanonicalizer::parseAllDependencyEdges(
    dependencyGraph &graph, dependencyContext &dep_ctx) {
  parseDependencyEdgesInGraph(graph.g, dep_ctx);
  for (auto &subgraph : graph.subgraphs) {
    parseAllDependencyEdges(subgraph, dep_ctx);
  }
}

// Recursively connect terminator nodes to all leaf operations in the graph
// and its subgraphs. This ensures that each command graph is properly
// terminated.
void dependencyCanonicalizer::connectAllTerminators(dependencyGraph &graph) {
  connectTerminatorInGraph(graph.g);
  for (auto &subgraph : graph.subgraphs) {
    connectAllTerminators(subgraph);
  }
}

// Recursively connect the start node and set up pointer relationships between
// each graph and its associated hierarchy operation and terminator.
// If a parent graph is provided, link the child's terminator to the parent's
// graph.
void dependencyCanonicalizer::connectAndUpdateGraphPointers(
    dependencyGraph &graph, dependencyGraph *parent) {
  connectStartNodeInCommandGraph(graph);
  updatePointerFromGraphToHierarchyTerminator(graph);

  if (parent)
    updatePointerFromHierarchyTerminatorToGraph(*parent, graph);

  updatePointerFromHierarchyOpToGraph(graph);

  for (auto &subgraph : graph.subgraphs) {
    connectAndUpdateGraphPointers(subgraph, &graph);
  }
}

LogicalResult dependencyCanonicalizer::parseCommandGraphs(
    func::FuncOp &toplevel, dependencyGraph &global_graph,
    dependencyContext &dep_ctx, std::string granularity, bool dump_dot,
    std::string dump_dir) {
  // Keyed by op: entries from an earlier function may name erased ops.
  dep_ctx.execute_front.clear();
  // Graph parsing granularity. Tuple format: <expandLaunch, expandSegment,
  // expandHerd, expandCore>
  graphGranularityProperties expandHier = {true, true, true, false};
  if (granularity == "herd") {
    std::get<2>(expandHier) = true;
    std::get<3>(expandHier) = false;
  } else if (granularity == "core") {
    std::get<2>(expandHier) = true;
    std::get<3>(expandHier) = true;
  } else {
    toplevel->emitOpError("unknown graph parsing granularity");
    return failure();
  }

  // Create vertices for graphs
  // Build up host graph
  LogicalResult result = success();
  toplevel.walk([&](Operation *op) {
    if (!op->getParentOfType<air::HierarchyInterface>()) {
      if (failed(addVertexFromOpImpls(op, &global_graph, dep_ctx)))
        result = failure();
      if (auto launch = dyn_cast_if_present<air::LaunchOp>(op)) {
        if (failed(addVerticesInLaunch(global_graph.subgraphs, launch, dep_ctx,
                                       expandHier)))
          result = failure();
      } else if (dyn_cast_if_present<air::SegmentOp>(op) &&
                 (!op->getParentOfType<air::LaunchOp>())) {
        auto segment = dyn_cast_if_present<air::SegmentOp>(op);
        if (failed(addVerticesInSegment(global_graph.subgraphs, segment,
                                        dep_ctx, expandHier)))
          result = failure();
      } else if (dyn_cast_if_present<air::HerdOp>(op) &&
                 (!op->getParentOfType<air::LaunchOp>()) &&
                 (!op->getParentOfType<air::SegmentOp>())) {
        auto herd = dyn_cast_if_present<air::HerdOp>(op);
        if (failed(addVerticesInHerd(global_graph.subgraphs, herd, dep_ctx,
                                     expandHier)))
          result = failure();
      }
    }
  });
  if (failed(result))
    return failure();

  // Adds edges between async ops.
  parseAllDependencyEdges(global_graph, dep_ctx);

  // Connect leaf vertices to launch, segment and herd terminators.
  for (auto &G_l : global_graph.subgraphs) {
    connectAllTerminators(G_l);
  }

  // Connect the start node per graph as graph inception point;
  // update pointer from graph to air.hierarchy op terminators.
  connectStartNodeInCommandGraph(global_graph);
  updatePointerFromGraphToHierarchyTerminator(global_graph);
  updatePointerFromHierarchyOpToGraph(global_graph);

  for (auto &launchGraph : global_graph.subgraphs) {
    connectAndUpdateGraphPointers(launchGraph, &global_graph);
  }
  return success();
}

LogicalResult dependencyCanonicalizer::addVerticesInHerd(
    std::vector<dependencyGraph> &herd_subgraphs, air::HerdOp herd,
    dependencyContext &dep_ctx, graphGranularityProperties expandHier) {
  // Build up herd graph
  LogicalResult result = success();
  bool showCores = std::get<3>(expandHier);
  if (showCores) {
    auto hier =
        dyn_cast_if_present<air::HierarchyInterface>(herd.getOperation());
    for (unsigned i = 0; i < getTripCountInHierarchyOp(hier); i++) {
      herd_subgraphs.push_back(dependencyGraph(herd.getOperation(), true));
      dependencyGraph *current_herd_graph = &(herd_subgraphs.back());

      // Core id
      auto current_position = getPositionFromIterator(i, herd);
      auto &position_ref = current_herd_graph->position;
      // auto check_prod = 1;
      for (auto id : current_position) {
        position_ref.push_back(id);
      }
      // Write core position at "start" node
      std::string position_str = "core position: ";
      position_str += toPositionString(current_position);
      current_herd_graph->g[current_herd_graph->start_vertex]
          .detailed_description = position_str;

      herd.walk([&](Operation *herd_childop) {
        if (!dyn_cast_if_present<air::HerdOp>(herd_childop)) {
          if (failed(addVertexFromOpImpls(herd_childop, current_herd_graph,
                                          dep_ctx)))
            result = failure();
        }
      });
    }
  } else {
    herd_subgraphs.push_back(dependencyGraph(herd.getOperation(), true));
    dependencyGraph *current_herd_graph = &(herd_subgraphs.back());

    herd.walk([&](Operation *herd_childop) {
      if (!dyn_cast_if_present<air::HerdOp>(herd_childop)) {
        if (failed(addVertexFromOpImpls(herd_childop, current_herd_graph,
                                        dep_ctx)))
          result = failure();
      }
    });
  }
  return result;
}

LogicalResult dependencyCanonicalizer::addVerticesInSegment(
    std::vector<dependencyGraph> &part_subgraphs, air::SegmentOp segment,
    dependencyContext &dep_ctx, graphGranularityProperties expandHier) {
  // Build up segment graph
  LogicalResult result = success();
  part_subgraphs.push_back(dependencyGraph(segment.getOperation(), true));
  dependencyGraph *current_part_graph = &(part_subgraphs.back());

  segment.walk([&](Operation *part_childop) {
    if (!part_childop->getParentOfType<air::HerdOp>() &&
        !dyn_cast_if_present<air::SegmentOp>(part_childop)) {
      if (failed(
              addVertexFromOpImpls(part_childop, current_part_graph, dep_ctx)))
        result = failure();
      if (auto herd = dyn_cast_if_present<air::HerdOp>(part_childop)) {
        if (failed(addVerticesInHerd(current_part_graph->subgraphs, herd,
                                     dep_ctx, expandHier)))
          result = failure();
      }
    }
  });
  return result;
}

LogicalResult dependencyCanonicalizer::addVerticesInLaunch(
    std::vector<dependencyGraph> &launch_subgraphs, air::LaunchOp launch,
    dependencyContext &dep_ctx, graphGranularityProperties expandHier) {
  // Build up launch graph
  LogicalResult result = success();
  launch_subgraphs.push_back(dependencyGraph(launch.getOperation(), true));
  dependencyGraph *current_launch_graph = &(launch_subgraphs.back());

  launch.walk([&](Operation *launch_childop) {
    if (!launch_childop->getParentOfType<air::SegmentOp>() &&
        !launch_childop->getParentOfType<air::HerdOp>() &&
        !dyn_cast_if_present<air::LaunchOp>(launch_childop)) {
      if (failed(addVertexFromOpImpls(launch_childop, current_launch_graph,
                                      dep_ctx)))
        result = failure();
      if (auto segment = dyn_cast_if_present<air::SegmentOp>(launch_childop)) {
        if (failed(addVerticesInSegment(current_launch_graph->subgraphs,
                                        segment, dep_ctx, expandHier)))
          result = failure();
      } else if (dyn_cast_if_present<air::HerdOp>(launch_childop) &&
                 (!launch_childop->getParentOfType<air::SegmentOp>())) {
        auto herd = dyn_cast_if_present<air::HerdOp>(launch_childop);
        if (failed(addVerticesInHerd(current_launch_graph->subgraphs, herd,
                                     dep_ctx, expandHier)))
          result = failure();
      }
    }
  });
  return result;
}

LogicalResult
dependencyCanonicalizer::addVertexFromOpImpls(Operation *op, dependencyGraph *G,
                                              dependencyContext &dep_ctx) {
  if (auto dma_op = mlir::dyn_cast_if_present<xilinx::air::DmaMemcpyNdOp>(op)) {
    addVertexFromDmaOp(dma_op, G, dep_ctx);
  } else if (auto channel_op =
                 mlir::dyn_cast_if_present<xilinx::air::ChannelInterface>(op)) {
    addVertexFromChannelOp(channel_op, G, dep_ctx);
  } else if (auto execute_op =
                 dyn_cast_if_present<xilinx::air::ExecuteOp>(op)) {
    addVertexFromExecuteOp(execute_op, G, dep_ctx);
  } else if (auto wa_op = dyn_cast_if_present<xilinx::air::WaitAllOp>(op)) {
    addVertexFromWaitAllOp(wa_op, G, dep_ctx);
  } else if (auto forop = dyn_cast_if_present<scf::ForOp>(op)) {
    addVertexFromOp(op, dep_ctx.ForOpID, "for_loop", "ScfForOp",
                    graphNodeProperties("control"), G, dep_ctx);
  } else if (auto parallelop = dyn_cast_if_present<scf::ParallelOp>(op)) {
    addVertexFromOp(op, dep_ctx.ParallelOpID, "parallel_loop", "ScfParallelOp",
                    graphNodeProperties("control"), G, dep_ctx);
  } else if (auto ifop = dyn_cast_if_present<scf::IfOp>(op)) {
    addVertexFromOp(op, dep_ctx.IfOpID, "if_branch", "ScfIfOp",
                    graphNodeProperties("control"), G, dep_ctx);
  } else if (auto switchop = dyn_cast_if_present<scf::IndexSwitchOp>(op)) {
    // Same control node as scf.if -- an n-way branch rather than a 2-way one.
    // It shares IfOpID and the "if_branch" event type so vertex ids stay
    // unique across both. Without this an scf.index_switch that air-dependency
    // has given an async token falls through to the catch-all below and is
    // rejected as "unknown op type producing async token", which is what
    // happens as soon as one is nested inside another region op.
    //
    // This is one of five places the pass reasons about a branch op; the others
    // are getAsyncDependenciesFromOp, getGraphNodeTypeFromOp, the scf.yield
    // terminator vertex, and the token-source trace. scf.index_switch has to be
    // known to ALL of them -- handling only this one silences the diagnostic
    // while still building a graph with missing edges.
    addVertexFromOp(op, dep_ctx.IfOpID, "if_branch", "ScfIndexSwitchOp",
                    graphNodeProperties("control"), G, dep_ctx);
  } else if (auto affineifop = dyn_cast_if_present<affine::AffineIfOp>(op)) {
    addVertexFromOp(op, dep_ctx.IfOpID, "if_branch", "AffineIfOp",
                    graphNodeProperties("control"), G, dep_ctx);
  } else if (auto hier_op =
                 mlir::dyn_cast_if_present<xilinx::air::HierarchyInterface>(
                     op)) {
    addVertexFromHierarchyOp(hier_op, G, dep_ctx);
  } else if (auto reduce_op = dyn_cast_if_present<scf::ReduceOp>(op)) {
    addVertexFromReduceOp(reduce_op, G, dep_ctx);
  } else if (op->mightHaveTrait<OpTrait::IsTerminator>()) {
    addVertexFromTerminatorOp(op, G, dep_ctx);
  } else if (!isa<xilinx::air::ExecuteOp>(op->getParentOp()) &&
             !op->getResultTypes().empty()) {
    // Unknown op producing results outside of air.execute; signal an error
    // only if it produces async tokens that could be used as dependencies.
    for (auto resultType : op->getResultTypes()) {
      if (isa<air::AsyncTokenType>(resultType))
        return op->emitOpError("unknown op type producing async token");
    }
  }
  return success();
}

// The vertex and graph recorded for an op's type-id pair, or defaults when
// none is.
static std::pair<Graph::VertexId, dependencyGraph *>
lookupVertex(const dependencyContext &dep_ctx,
             const std::pair<std::string, unsigned> &key) {
  std::pair<Graph::VertexId, dependencyGraph *> out{};
  if (auto it = dep_ctx.op_to_v.find(key); it != dep_ctx.op_to_v.end())
    out.first = it->second;
  if (auto it = dep_ctx.op_to_g.find(key); it != dep_ctx.op_to_g.end())
    out.second = it->second;
  return out;
}

// Create graph vertex from op
Graph::VertexId dependencyCanonicalizer::addVertexFromOp(
    Operation *op, uint64_t &id, std::string event_type, std::string event_name,
    graphNodeProperties properties, dependencyGraph *G,
    dependencyContext &dep_ctx, Operation *pointer_op) {
  op->setAttr("id", mlir::IntegerAttr::get(
                        mlir::IntegerType::get(op->getContext(), 32), ++id));
  auto v = G->g.addVertex();
  G->g[v].asyncEventName = event_name;
  G->g[v].asyncEventType = event_type;
  G->g[v].color = properties.color;
  G->g[v].shape = properties.shape;
  G->g[v].detailed_description = properties.detailed_description;
  G->g[v].operationId = id;
  if (pointer_op)
    G->g[v].op = pointer_op;
  else
    G->g[v].op = op;
  // Update op-to-graph mapping
  auto entry = make_pair(event_type, id);
  dep_ctx.op_to_v.insert(make_pair(entry, v));
  dep_ctx.op_to_g.insert(make_pair(entry, G));
  return v;
}

Graph::VertexId
dependencyCanonicalizer::addVertexFromDmaOp(xilinx::air::DmaMemcpyNdOp op,
                                            dependencyGraph *G,
                                            dependencyContext &dep_ctx) {
  if (dyn_cast_if_present<xilinx::air::DmaMemcpyNdOp>(op.getOperation())) {
    return addVertexFromOp(op, dep_ctx.DmaOpID, "dma", "DmaMemcpyNdOp",
                           graphNodeProperties("data"), G, dep_ctx);
  } else {
    op->emitOpError("unknown dma op");
    return 0;
  }
}

// The memory a channel end reads or writes, for a node label: a core stream
// end has no memref.
static std::string getChannelEndMemorySpaceAsString(Operation *end) {
  if (air::isCoreStreamEnd(end))
    return "L1 core stream";
  return getMemorySpaceAsString(cast<air::ChannelInterface>(end).getMemref());
}

Graph::VertexId dependencyCanonicalizer::addVertexFromChannelOp(
    xilinx::air::ChannelInterface op, dependencyGraph *G,
    dependencyContext &dep_ctx) {
  if (auto channel_put =
          dyn_cast_if_present<xilinx::air::ChannelPutOp>(op.getOperation())) {
    std::string memorySpaceSrcStr =
        getMemorySpaceAsString(channel_put.getSrc());
    std::vector<Operation *> channel_gets = getTheOtherChannelEnds(
        cast<air::ChannelEndInterface>(op.getOperation()));
    if (!channel_gets.size()) {
      op->emitOpError("found channel op not in pairs");
      return 0;
    }
    std::string memorySpaceDstStr =
        getChannelEndMemorySpaceAsString(channel_gets[0]);
    std::string event_name = "ChannelPutOp@" + channel_put.getChanName().str() +
                             "(" + memorySpaceSrcStr + "-->" +
                             memorySpaceDstStr + ")";
    auto channel_op = getChannelDeclarationThroughSymbol(op);
    std::string detailed_description = "";
    if (channel_op->hasAttr("broadcast_shape")) {
      auto size = extractFromIntegerArrayAttr<int64_t>(channel_op.getSize());
      detailed_description += "(broadcast[";
      for (auto &s : size) {
        detailed_description += std::to_string(s);
        if (&s != &size.back())
          detailed_description += ",";
      }
      detailed_description += "]-->[";
      auto bsize = extractFromIntegerArrayAttr<int64_t>(
          channel_op->getAttrOfType<mlir::ArrayAttr>("broadcast_shape"));
      for (auto &s : bsize) {
        detailed_description += std::to_string(s);
        if (&s != &bsize.back())
          detailed_description += ",";
      }
      detailed_description += "])";
    }
    return addVertexFromOp(op, dep_ctx.ChannelOpID, "channel", event_name,
                           graphNodeProperties("data", detailed_description), G,
                           dep_ctx);
  } else if (auto channel_get = dyn_cast_if_present<xilinx::air::ChannelGetOp>(
                 op.getOperation())) {
    std::string memorySpaceDstStr =
        getMemorySpaceAsString(channel_get.getDst());
    std::vector<Operation *> channel_puts = getTheOtherChannelEnds(
        cast<air::ChannelEndInterface>(op.getOperation()));
    // A segment's get from the launch may have no put: the launch-side loop
    // ran zero times for this function's sizes and folded away. The device
    // body is shared with functions whose launches do put to it.
    bool fromLaunch = channel_get->getParentOfType<air::SegmentOp>() &&
                      !channel_get->getParentOfType<air::HerdOp>();
    if (!channel_puts.size() && !fromLaunch) {
      op->emitOpError("found channel op not in pairs");
      return 0;
    }
    std::string memorySpaceSrcStr =
        channel_puts.size() ? getChannelEndMemorySpaceAsString(channel_puts[0])
                            : std::string("L3");
    std::string event_name = "ChannelGetOp@" + channel_get.getChanName().str() +
                             "(" + memorySpaceDstStr + "<--" +
                             memorySpaceSrcStr + ")";
    auto channel_op = getChannelDeclarationThroughSymbol(op);
    std::string detailed_description = "";
    if (channel_op->hasAttr("broadcast_shape")) {
      auto size = extractFromIntegerArrayAttr<int64_t>(channel_op.getSize());
      detailed_description += "(broadcast[";
      for (auto &s : size) {
        detailed_description += std::to_string(s);
        if (&s != &size.back())
          detailed_description += ",";
      }
      detailed_description += "]-->[";
      auto bsize = extractFromIntegerArrayAttr<int64_t>(
          channel_op->getAttrOfType<mlir::ArrayAttr>("broadcast_shape"));
      for (auto &s : bsize) {
        detailed_description += std::to_string(s);
        if (&s != &bsize.back())
          detailed_description += ",";
      }
      detailed_description += "])";
    }
    return addVertexFromOp(op, dep_ctx.ChannelOpID, "channel", event_name,
                           graphNodeProperties("data", detailed_description), G,
                           dep_ctx);
  } else {
    op->emitOpError("unknown channel op");
    return 0;
  }
}

Graph::VertexId dependencyCanonicalizer::addVertexFromHierarchyOp(
    xilinx::air::HierarchyInterface op, dependencyGraph *G,
    dependencyContext &dep_ctx) {
  std::string detailed_description = "";
  auto nameAttr =
      op->getAttrOfType<StringAttr>(mlir::SymbolTable::getSymbolAttrName());
  // Annotate hierarchy op's symbolic name
  if (nameAttr)
    detailed_description += "(" + nameAttr.str() + ")";
  if (dyn_cast_if_present<xilinx::air::LaunchOp>(op.getOperation())) {
    return addVertexFromOp(
        op, dep_ctx.HierarchyOpID, "hierarchy", "LaunchOp",
        graphNodeProperties("hierarchy", detailed_description), G, dep_ctx);
  } else if (auto seg = dyn_cast_if_present<xilinx::air::SegmentOp>(
                 op.getOperation())) {
    // Annotate with physical address, if already placed
    if (seg.getNumRows() && seg.getNumCols()) {
      detailed_description += "[" + std::to_string(*seg.getNumCols()) + ", " +
                              std::to_string(*seg.getNumRows()) + "]";
    }
    return addVertexFromOp(
        op, dep_ctx.HierarchyOpID, "hierarchy", "SegmentOp",
        graphNodeProperties("hierarchy", detailed_description), G, dep_ctx);
  } else if (auto herd =
                 dyn_cast_if_present<xilinx::air::HerdOp>(op.getOperation())) {
    // Annotate with physical address, if already placed
    if (herd.getNumRows() && herd.getNumCols()) {
      detailed_description += "[" + std::to_string(herd.getNumCols()) + ", " +
                              std::to_string(herd.getNumRows()) + "]";
    }
    return addVertexFromOp(
        op, dep_ctx.HierarchyOpID, "hierarchy", "HerdOp",
        graphNodeProperties("hierarchy", detailed_description), G, dep_ctx);
  } else {
    op->emitOpError("unknown hierarchy op");
    return 0;
  }
}

Graph::VertexId dependencyCanonicalizer::addVertexFromTerminatorOp(
    Operation *op, dependencyGraph *G, dependencyContext &dep_ctx) {
  std::string detailed_description = "";
  if (dyn_cast_if_present<xilinx::air::LaunchTerminatorOp>(op)) {
    return addVertexFromOp(
        op, dep_ctx.TerminatorID, "hierarchy_terminator", "LaunchTerminator",
        graphNodeProperties("hierarchy", detailed_description), G, dep_ctx);
  } else if (dyn_cast_if_present<xilinx::air::SegmentTerminatorOp>(op)) {
    return addVertexFromOp(
        op, dep_ctx.TerminatorID, "hierarchy_terminator", "SegmentTerminator",
        graphNodeProperties("hierarchy", detailed_description), G, dep_ctx);
  } else if (dyn_cast_if_present<xilinx::air::HerdTerminatorOp>(op)) {
    // Annotate core id, if showing cores
    if (G->position.size()) {
      detailed_description += "core id: ";
      detailed_description += toPositionString(G->position);
    }
    return addVertexFromOp(
        op, dep_ctx.TerminatorID, "hierarchy_terminator", "HerdTerminator",
        graphNodeProperties("hierarchy", detailed_description), G, dep_ctx);
  } else if (isa<scf::YieldOp>(op)) {
    if (getScfParentOpFromYieldOp<scf::ParallelOp>(op)) {
      // Note: disabled parsing scf parallel yield op since it currently acts as
      // a no-op return addVertexFromOp(op, dep_ctx.TerminatorID, "terminator",
      //                        "ScfParallelYieldOp", "crimson", "box", G,
      //                        dep_ctx);
    } else if (getScfParentOpFromYieldOp<scf::ForOp>(op)) {
      return addVertexFromOp(
          op, dep_ctx.TerminatorID, "terminator", "ScfForYieldOp",
          graphNodeProperties("control", detailed_description), G, dep_ctx);
    } else if (getScfParentOpFromYieldOp<scf::IfOp>(op)) {
      return addVertexFromOp(
          op, dep_ctx.TerminatorID, "terminator", "ScfIfYieldOp",
          graphNodeProperties("control", detailed_description), G, dep_ctx);
    } else if (getScfParentOpFromYieldOp<scf::IndexSwitchOp>(op)) {
      // Every case region of an scf.index_switch is terminated by an scf.yield,
      // exactly as an scf.if's branches are. Without this the yield matches
      // none of the parents above and gets no terminator vertex, so the edge
      // that carries a case's last token out to the switch's result is missing.
      return addVertexFromOp(
          op, dep_ctx.TerminatorID, "terminator", "ScfIndexSwitchYieldOp",
          graphNodeProperties("control", detailed_description), G, dep_ctx);
    }
  } else if (isa<affine::AffineYieldOp>(op)) {
    if (op->getParentOfType<affine::AffineIfOp>()) {
      return addVertexFromOp(
          op, dep_ctx.TerminatorID, "terminator", "AffineIfYieldOp",
          graphNodeProperties("control", detailed_description), G, dep_ctx);
    }
  }
  return 0;
}

// Note: in the current scf parallel spec, reduce op takes the role of yielding
// the ssa value. Hence, here we parse reduce op as a terminator.
Graph::VertexId dependencyCanonicalizer::addVertexFromReduceOp(
    Operation *op, dependencyGraph *G, dependencyContext &dep_ctx) {
  return addVertexFromOp(op, dep_ctx.TerminatorID, "terminator", "ScfReduceOp",
                         graphNodeProperties("control"), G, dep_ctx);
}

Graph::VertexId dependencyCanonicalizer::addVertexFromExecuteOp(
    xilinx::air::ExecuteOp op, dependencyGraph *G, dependencyContext &dep_ctx) {
  int iter_count = 0;
  Graph::VertexId v_prev = 0;
  Graph::VertexId v = 0;
  Operation *pointer_op = op;
  int num_non_shape_alt_ops = 0;
  for (auto &child_op : op->getRegions().front().getOps()) {
    // The graph is built in post-order, so an op the walk gives a vertex of
    // its own (a loop, a branch, a wait_all) already has one, found by its id.
    // Adding it to this chain below overwrites that id; it is restored at the
    // end of the iteration so the op still finds its own vertex.
    std::optional<IntegerAttr> ownId;
    if (getOpTypeFromOpImpls(&child_op) != "execute") {
      auto [existing, existingG] =
          lookupVertex(dep_ctx, getTypeIdPairFromOp(&child_op));
      if (existingG == G && G->g[existing].op == &child_op)
        ownId = child_op.getAttrOfType<IntegerAttr>("id");
    }
    if (auto linalg_child_op =
            dyn_cast_if_present<linalg::LinalgOp>(child_op)) {
      std::string detailed_description = "";
      // Annotate linalg op's type
      if (auto broadcast_pattern = linalg_child_op->getAttrOfType<StringAttr>(
              "__internal_linalg_transform__")) {
        detailed_description += "(" + broadcast_pattern.str() + ")";
      } else {
        detailed_description += "(" + to_string(&child_op) + ")";
      }
      v = addVertexFromOp(&child_op, dep_ctx.ExecuteOpID, "execute", "LinalgOp",
                          graphNodeProperties("compute", detailed_description),
                          G, dep_ctx, pointer_op);
    } else if (auto alloc_child_op =
                   dyn_cast_if_present<memref::AllocOp>(child_op)) {
      std::string detailed_description = "";
      // Annotate memref's memory space
      std::string memorySpaceStr =
          getMemorySpaceAsString(alloc_child_op.getMemref());
      auto ty =
          llvm::cast<BaseMemRefType>(alloc_child_op.getMemref().getType());
      detailed_description += "(" + memorySpaceStr + ", " +
                              std::to_string(getTensorVolume(ty)) + ", " +
                              getElementTypeAsString(ty) + ")";
      v = addVertexFromOp(&child_op, dep_ctx.ExecuteOpID, "execute", "AllocOp",
                          graphNodeProperties("compute", detailed_description),
                          G, dep_ctx, pointer_op);
    } else if (auto dealloc_child_op =
                   dyn_cast_if_present<memref::DeallocOp>(child_op)) {
      std::string detailed_description = "";
      // Annotate memref's memory space
      std::string memorySpaceStr =
          getMemorySpaceAsString(dealloc_child_op.getMemref());
      auto ty =
          llvm::cast<BaseMemRefType>(dealloc_child_op.getMemref().getType());
      detailed_description += "(" + memorySpaceStr + ", " +
                              std::to_string(getTensorVolume(ty)) + ", " +
                              getElementTypeAsString(ty) + ")";
      v = addVertexFromOp(&child_op, dep_ctx.ExecuteOpID, "execute",
                          "DeallocOp",
                          graphNodeProperties("compute", detailed_description),
                          G, dep_ctx, pointer_op);
    } else if (dyn_cast_if_present<memref::CopyOp>(child_op)) {
      v = addVertexFromOp(&child_op, dep_ctx.ExecuteOpID, "execute", "CopyOp",
                          graphNodeProperties("data"), G, dep_ctx, pointer_op);
    } else if (dyn_cast_if_present<xilinx::air::ExecuteTerminatorOp>(
                   child_op)) {
      v = addVertexFromOp(&child_op, dep_ctx.ExecuteOpID, "execute",
                          "ExecuteTerminatorOp", graphNodeProperties("compute"),
                          G, dep_ctx, pointer_op);
    } else if (isa_and_present<memref::ReshapeOp, memref::ExpandShapeOp,
                               memref::CollapseShapeOp>(child_op)) {
      v = addVertexFromOp(&child_op, dep_ctx.ExecuteOpID, "execute",
                          "ReshapeOp", graphNodeProperties("data"), G, dep_ctx,
                          pointer_op);
      num_non_shape_alt_ops--;
    } else {
      v = addVertexFromOp(
          &child_op, dep_ctx.ExecuteOpID, "execute", air::to_string(&child_op),
          graphNodeProperties("compute"), G, dep_ctx, pointer_op);
    }
    // Make connections within execute
    if (iter_count > 0)
      G->g.addEdge(v_prev, v);
    if (num_non_shape_alt_ops > 0)
      pointer_op = nullptr;
    if (iter_count == 0)
      dep_ctx.execute_front[op] = {v, G};
    if (ownId && *ownId)
      child_op.setAttr("id", *ownId);
    v_prev = v;
    iter_count++;
    num_non_shape_alt_ops++;
  }
  return v;
}

Graph::VertexId dependencyCanonicalizer::addVertexFromWaitAllOp(
    xilinx::air::WaitAllOp op, dependencyGraph *G, dependencyContext &dep_ctx) {
  // Note: disabled parsing wait_all op inside of reduce op
  if (op->getParentOfType<scf::ReduceOp>())
    return 0;
  return addVertexFromOp(op, dep_ctx.WaitAllOpID, "wait_all", "WaitAllOp",
                         graphNodeProperties("control"), G, dep_ctx);
}

// Get type-id pair from op, which will be used to look up vertex in op_to_v
std::pair<std::string, unsigned>
dependencyCanonicalizer::getTypeIdPairFromOp(Operation *op) {
  std::pair<std::string, unsigned> output;
  std::string type = getOpTypeFromOpImpls(op);
  output.first = type;
  output.second = xilinx::air::getIdAttr(op);
  return output;
}

std::string dependencyCanonicalizer::getOpTypeFromOpImpls(Operation *op) {
  if (isa<air::DmaMemcpyNdOp>(op)) {
    return "dma";
  } else if (isa<air::ChannelInterface>(op)) {
    return "channel";
  } else if (isa<air::WaitAllOp>(op)) {
    return "wait_all";
  } else if (isa<xilinx::air::HierarchyInterface>(op)) {
    return "hierarchy";
  } else if (isa<scf::ForOp>(op)) {
    return "for_loop";
  } else if (isa<scf::ParallelOp>(op)) {
    return "parallel_loop";
  } else if (isa<scf::IfOp>(op)) {
    return "if_branch";
  } else if (isa<scf::IndexSwitchOp>(op)) {
    return "if_branch";
  } else if (isa<affine::AffineIfOp>(op)) {
    return "if_branch";
  } else if (isa<xilinx::air::LaunchTerminatorOp>(op)) {
    return "hierarchy_terminator";
  } else if (isa<xilinx::air::SegmentTerminatorOp>(op)) {
    return "hierarchy_terminator";
  } else if (isa<xilinx::air::HerdTerminatorOp>(op)) {
    return "hierarchy_terminator";
  } else if (isa<scf::YieldOp>(op)) {
    return "terminator";
  } else if (isa<scf::ReduceOp>(op)) {
    return "terminator";
  } else if (isa<affine::AffineYieldOp>(op)) {
    return "terminator";
  } else {
    if (isa<xilinx::air::ExecuteOp>(op->getParentOp())) {
      return "execute";
    } else {
      op->emitOpError("unknown op type");
      return "";
    }
  }
}

// Get vertex descriptor from op
// "front_or_back": if op is an air.execute, then "front" returns the first op
// in region, while "back" returns the terminator in region.
std::pair<Graph::VertexId, dependencyGraph *>
dependencyCanonicalizer::getVertexFromOp(Operation *op,
                                         const dependencyContext &dep_ctx,
                                         std::string front_or_back) {
  std::pair<Graph::VertexId, dependencyGraph *> output;
  if (auto execute_op = dyn_cast_if_present<xilinx::air::ExecuteOp>(op)) {
    if (front_or_back == "front") {
      if (auto it = dep_ctx.execute_front.find(op);
          it != dep_ctx.execute_front.end())
        return it->second;
      auto execute_front_op = &execute_op.getChildOps().front();
      std::pair<std::string, unsigned> entry_pair =
          getTypeIdPairFromOp(execute_front_op);
      output = lookupVertex(dep_ctx, entry_pair);
    } else if (front_or_back == "back") {
      auto execute_end_op =
          execute_op.getRegion().getBlocks().front().getTerminator();
      std::pair<std::string, unsigned> entry_pair =
          getTypeIdPairFromOp(execute_end_op);
      output = lookupVertex(dep_ctx, entry_pair);
    } else {
      op->emitOpError(
          "unknown string operand (only accepts 'front' or 'back')");
    }
  } else {
    std::pair<std::string, unsigned> entry_pair = getTypeIdPairFromOp(op);
    output = lookupVertex(dep_ctx, entry_pair);
  }
  return output;
}

// Trace dependency of every op in a graph
void dependencyCanonicalizer::parseDependencyEdgesInGraph(
    Graph &g, const dependencyContext &dep_ctx) {
  auto vp = g.getVertices();
  for (auto vit : vp) {
    auto op = g[vit].op;
    if (!op)
      continue;
    connectOpToItsDepListImpls(op, g, dep_ctx);
  }
}

void dependencyCanonicalizer::connectOpToItsDepListImpls(
    Operation *op, Graph &g, const dependencyContext &dep_ctx) {
  SmallVector<Value, 1> dep_list;
  // Only async tokens carry dependency edges. A loop may also carry ordinary
  // data as an iter_arg (a runtime scalar, an accumulator), whose defining op
  // is not a graph vertex and has no type name here.
  auto pushIfToken = [&dep_list](Value v) {
    if (isa<air::AsyncTokenType>(v.getType()))
      dep_list.push_back(v);
  };
  // air.asyncopinterface
  if (auto async_op =
          mlir::dyn_cast_if_present<xilinx::air::AsyncOpInterface>(op)) {
    for (auto dep_token : async_op.getAsyncDependencies()) {
      dep_list.push_back(dep_token);
    }
  }
  // scf.for
  else if (auto forop = dyn_cast_if_present<scf::ForOp>(op)) {
    for (auto iter_operand : forop.getInitArgs()) {
      pushIfToken(iter_operand);
    }
  }
  // scf.parallel
  else if (auto parallelop = dyn_cast_if_present<scf::ParallelOp>(op)) {
    for (auto operand : parallelop->getOperands()) {
      pushIfToken(operand);
    }
  }
  // scf.yield
  else if (auto yieldop = dyn_cast_if_present<scf::YieldOp>(op)) {
    for (auto operand : yieldop->getOperands()) {
      pushIfToken(operand);
    }
  }
  // scf.reduce
  else if (auto reduceop = dyn_cast_if_present<scf::ReduceOp>(op)) {
    for (auto operand : reduceop->getOperands()) {
      pushIfToken(operand);
    }
  }
  // affine.yield
  else if (auto affineyieldop =
               dyn_cast_if_present<affine::AffineYieldOp>(op)) {
    for (auto operand : affineyieldop->getOperands()) {
      pushIfToken(operand);
    }
  }
  if (dep_list.size()) {
    connectOpToItsDepList(op, dep_list, g, dep_ctx);
  }
}

// Connect an async op to ops in its dependency list
void dependencyCanonicalizer::connectOpToItsDepList(
    Operation *op, SmallVector<Value, 1> dep_list, Graph &g,
    const dependencyContext &dep_ctx) {
  auto dst_v = getVertexFromOp(op, dep_ctx, "front").first;
  if (dep_list.size()) {
    for (auto dep_token : dep_list) {
      auto src_vector = traceOpFromToken(op, dep_token);
      if (src_vector.size()) {
        for (auto src_op : src_vector) {
          auto src_v = getVertexFromOp(src_op, dep_ctx, "back").first;
          if (!g.hasEdge(src_v, dst_v)) {
            g.addEdge(src_v, dst_v);
          }
        }
      }
    }
  }
}

// Sources of a branch op's joint token: the defining op of each branch's
// yielded token. A branch may also yield ordinary data, whose defining op is
// not a graph vertex.
static void pushTokenDefiningOps(Operation *terminator,
                                 std::vector<Operation *> &output) {
  for (auto operand : terminator->getOperands()) {
    if (!isa<air::AsyncTokenType>(operand.getType()))
      continue;
    if (auto *defOp = operand.getDefiningOp())
      output.push_back(defOp);
  }
}

// Trace op from a token in dependency list
std::vector<Operation *>
dependencyCanonicalizer::traceOpFromToken(Operation *op, Value dep_token) {
  std::vector<Operation *> output;
  // If dependency token is the init arg of an scf parallel loop
  // Note: checking for scf parallel first here, because its init_val is not its
  // block argument
  if (auto parallelop = getParallelRegionInitValsOwner(op, dep_token)) {
    output.push_back(parallelop);
    return output;
  }
  // Else if dependency token is the iter arg of an scf for loop
  else if (auto forop = getForRegionIterArgsOwner(dep_token)) {
    output.push_back(forop);
    return output;
  }
  // Else if dependency token originates from async op
  else if (dep_token.getDefiningOp() &&
           mlir::dyn_cast_if_present<xilinx::air::AsyncOpInterface>(
               dep_token.getDefiningOp())) {
    output.push_back(dep_token.getDefiningOp());
    return output;
  }
  // Else if dependency token is yielded from scf.for
  else if (dep_token.getDefiningOp() &&
           dyn_cast_if_present<scf::ForOp>(dep_token.getDefiningOp())) {
    auto forop = dyn_cast_if_present<scf::ForOp>(dep_token.getDefiningOp());
    auto forop_terminator = forop.getBody()->getTerminator();
    output.push_back(forop_terminator);
    return output;
  }
  // Else if dependency token is yielded from scf.parallel
  else if (dep_token.getDefiningOp() &&
           dyn_cast_if_present<scf::ParallelOp>(dep_token.getDefiningOp())) {
    auto parallelop =
        dyn_cast_if_present<scf::ParallelOp>(dep_token.getDefiningOp());
    for (auto parallelop_reduceop : parallelop.getOps<scf::ReduceOp>()) {
      output.push_back(parallelop_reduceop);
      return output;
    }
  }
  // Else if dependency token is from an scf branch op (a joint token from every
  // branch). Walking getRegions() covers scf.if (then + else) and
  // scf.index_switch (n cases + default) with one rule: the token a branch op
  // returns is joined from the terminator of EVERY branch, so each branch's
  // last op is a source of it. Enumerating then/else by name would silently
  // return an empty source list for an index_switch, dropping the dependency.
  else if (dep_token.getDefiningOp() &&
           isa<scf::IfOp, scf::IndexSwitchOp>(dep_token.getDefiningOp())) {
    auto *branchop = dep_token.getDefiningOp();
    for (auto &region : branchop->getRegions()) {
      if (region.empty())
        continue;
      for (auto &block : region) {
        if (!block.mightHaveTerminator())
          continue;
        auto *terminator = block.getTerminator();
        pushTokenDefiningOps(terminator, output);
      }
    }
    return output;
  }
  // Else if dependency token is from affine if (joint token from multiple ops)
  else if (dep_token.getDefiningOp() &&
           dyn_cast_if_present<affine::AffineIfOp>(dep_token.getDefiningOp())) {
    auto aifop =
        dyn_cast_if_present<affine::AffineIfOp>(dep_token.getDefiningOp());
    // The first then block
    auto then_terminator = aifop.getThenBlock()->getTerminator();
    pushTokenDefiningOps(then_terminator, output);
    // Recursion
    affine::AffineIfOp current_aif = aifop;
    while (getAffineIfInBlock(current_aif.getElseBlock())) {
      auto child_aif_op = getAffineIfInBlock(current_aif.getElseBlock());
      auto child_aif_terminator = child_aif_op.getThenBlock()->getTerminator();
      pushTokenDefiningOps(child_aif_terminator, output);
      current_aif = child_aif_op;
    }
    // The last else block
    auto last_else_terminator = current_aif.getElseBlock()->getTerminator();
    pushTokenDefiningOps(last_else_terminator, output);
    return output;
  }
  return output;
}

// Connects launch, segment and herd terminators
void dependencyCanonicalizer::connectTerminatorInGraph(Graph &g) {
  Graph::VertexId terminator_v = 0;
  for (auto vit : g.getVertices()) {
    if (g[vit].asyncEventType == "hierarchy_terminator") {
      terminator_v = vit;
    }
  }
  if (terminator_v == 0)
    return;

  for (auto vit : g.getVertices()) {
    if ((terminator_v != vit) && !g.outDegree(vit) &&
        (g[vit].asyncEventType != "start")) {
      g.addEdge(vit, terminator_v);
    }
  }
}

// Create start node for graph
void dependencyCanonicalizer::connectStartNodeInCommandGraph(
    dependencyGraph &G) {
  auto v = G.start_vertex;
  auto vp = G.g.getVertices();
  for (auto vit : vp) {
    if ((v != vit) && !G.g.inDegree(vit)) {
      G.g.addEdge(v, vit);
    }
  }
}

// Adds pointer from command graph to launch, segment and herd terminators
void dependencyCanonicalizer::updatePointerFromGraphToHierarchyTerminator(
    dependencyGraph &G) {
  auto vp = G.g.getVertices();
  for (auto v : vp) {
    if (G.g[v].asyncEventType == "hierarchy_terminator") {
      G.terminator_vertex = v;
      return;
    }
  }
}

// Adds pointer from hierarchy terminator to parent command graph
void dependencyCanonicalizer::updatePointerFromHierarchyTerminatorToGraph(
    dependencyGraph &G, dependencyGraph &subG) {
  for (auto v : subG.g.getVertices()) {
    if (subG.g[v].asyncEventType == "hierarchy_terminator") {
      subG.g[v].nextDependencyGraphs.push_back(&G);
      return;
    }
  }
}

// Adds pointer from hierarchy op to sub command graph
void dependencyCanonicalizer::updatePointerFromHierarchyOpToGraph(
    dependencyGraph &G) {
  unsigned idx = 0;
  std::vector<Graph::VertexId> hier_vs;
  auto vp = G.g.getVertices();
  for (auto v : vp) {
    if (G.g[v].asyncEventType == "hierarchy") {
      hier_vs.push_back(v);
    }
  }

  for (auto v : hier_vs) {

    // If expand cores in herd
    if (G.subgraphs[idx].position.size()) {
      if (!isa<air::HerdOp>(G.g[v].op))
        G.g[v].op->emitOpError("found non-herd op with core id");
      auto hier = dyn_cast_if_present<air::HierarchyInterface>(G.g[v].op);
      for (unsigned i = 0; i < getTripCountInHierarchyOp(hier); i++) {
        G.g[v].nextDependencyGraphs.push_back(&(G.subgraphs[idx]));
        if (G.g[v].op != G.subgraphs[idx].hierarchyOp)
          G.g[v].op->emitOpError("mismatch between graph and hierarchy op");
        idx++;
      }
    } else {
      G.g[v].nextDependencyGraphs.push_back(&(G.subgraphs[idx]));
      if (G.g[v].op != G.subgraphs[idx].hierarchyOp)
        G.g[v].op->emitOpError("mismatch between graph and hierarchy op");
      idx++;
    }
  }
}

//===----------------------------------------------------------------------===//
// Dropping implied dependencies
//===----------------------------------------------------------------------===//

namespace {

// The tokens each token of one isolated scope (a function body or a hierarchy
// op's body) waits for in every execution, as bits indexed by token. This is
// `ana` of formal/AirFormal/TokPrune.lean (D86), whose theorem `prune_ana` is
// that dropping a dependency another dependency of the same op waits for keeps
// the order of every execution, whichever regions and iteration counts it
// takes:
//  - an async op's token waits for its dependencies and what they wait for;
//  - a branch op's token, for what the token of every region's yield is or
//    waits for;
//  - the iteration argument of an scf.for carrying one token, for the initial
//    token and what it waits for, if the yielded token waits for the iteration
//    argument (then every iteration's does); otherwise for nothing. The loop's
//    token waits for what its iteration argument does;
//  - the token of an scf.parallel with one initial token whose reduction
//    joins both its arguments, for that token and what it waits for;
//  - any other token (a block argument, a loop carrying more than one token,
//    an op this does not know), for nothing.
class ScopeClaims {
public:
  // Blocks in reverse post-order, so that an op is analysed after the ops
  // defining its dependencies; blocks the entry does not reach, after.
  void analyze(Region &region) {
    if (region.empty())
      return;
    llvm::SmallPtrSet<Block *, 8> seen;
    for (Block *block :
         llvm::ReversePostOrderTraversal<Block *>(&region.front())) {
      seen.insert(block);
      for (Operation &op : *block)
        analyze(&op);
    }
    for (Block &block : region)
      if (!seen.contains(&block))
        for (Operation &op : block)
          analyze(&op);
  }

  // Drops each dependency of an async op in `region` that another one waits
  // for, and repeated ones. The bodies of hierarchy ops are scopes of their
  // own, added to `scopes`.
  void prune(Region &region, SmallVectorImpl<Region *> &scopes);

private:
  llvm::DenseMap<Value, unsigned> ids;
  llvm::DenseMap<Value, llvm::BitVector> claims;
  // Whether each scf.for's yield waits for its iteration argument. It does
  // not depend on what tokens before the loop wait for
  // (`TokPrune.loop_decision_agree`), so a second analysis of an enclosing body
  // keeps it.
  llvm::DenseMap<Operation *, bool> carries;

  unsigned getId(Value v) {
    return ids.try_emplace(v, ids.size()).first->second;
  }

  // The tokens `v` waits for.
  llvm::BitVector claimsOf(Value v) {
    auto it = claims.find(v);
    return it == claims.end() ? llvm::BitVector() : it->second;
  }

  // `v` and the tokens it waits for.
  llvm::BitVector closure(Value v) {
    llvm::BitVector bits = claimsOf(v);
    unsigned id = getId(v);
    if (bits.size() <= id)
      bits.resize(id + 1);
    bits.set(id);
    return bits;
  }

  bool waitsFor(Value v, Value token) {
    auto it = claims.find(v);
    if (it == claims.end())
      return false;
    unsigned id = getId(token);
    return id < it->second.size() && it->second.test(id);
  }

  void set(Value v, llvm::BitVector bits) {
    getId(v);
    claims[v] = std::move(bits);
  }

  void analyze(Operation *op);
};

static bool isBranchOp(Operation *op) {
  return isa<scf::IfOp, scf::IndexSwitchOp, affine::AffineIfOp>(op);
}

// The one token an scf.for or scf.parallel carries, as an operand index into
// its initial values, or none when it carries no token or more than one.
static std::optional<unsigned> getSoleTokenIndex(ValueRange inits) {
  std::optional<unsigned> index;
  for (auto [i, v] : llvm::enumerate(inits)) {
    if (!isa<air::AsyncTokenType>(v.getType()))
      continue;
    if (index)
      return std::nullopt;
    index = i;
  }
  return index;
}

// Whether reduction `k` of an scf.parallel returns a token that waits for
// both its arguments, so that the loop's token waits for its initial token
// and every iteration's.
static bool joinsBoth(scf::ParallelOp par, unsigned k) {
  auto reduce = dyn_cast<scf::ReduceOp>(par.getBody()->getTerminator());
  if (!reduce || k >= reduce.getReductions().size())
    return false;
  Region &region = reduce.getReductions()[k];
  if (!region.hasOneBlock())
    return false;
  Block &block = region.front();
  auto ret = dyn_cast<scf::ReduceReturnOp>(block.getTerminator());
  if (!ret || block.getNumArguments() != 2)
    return false;
  auto join = ret.getResult().getDefiningOp<air::AsyncOpInterface>();
  if (!join)
    return false;
  auto deps = join.getAsyncDependencies();
  return llvm::is_contained(deps, block.getArgument(0)) &&
         llvm::is_contained(deps, block.getArgument(1));
}

void ScopeClaims::analyze(Operation *op) {
  if (auto async = dyn_cast<air::AsyncOpInterface>(op)) {
    llvm::BitVector bits;
    for (Value dep : async.getAsyncDependencies()) {
      llvm::BitVector c = closure(dep);
      if (bits.size() < c.size())
        bits.resize(c.size());
      bits |= c;
    }
    if (Value token = async.getAsyncToken())
      set(token, std::move(bits));
    // A hierarchy op's body is a scope of its own.
    if (isa<air::HierarchyInterface>(op))
      return;
  }

  if (auto forOp = dyn_cast<scf::ForOp>(op)) {
    std::optional<unsigned> k = getSoleTokenIndex(forOp.getInitArgs());
    if (!k) {
      analyze(forOp.getRegion());
      return;
    }
    Value arg = forOp.getRegionIterArgs()[*k];
    Value yield = forOp.getBody()->getTerminator()->getOperand(*k);
    llvm::BitVector initial = closure(forOp.getInitArgs()[*k]);
    // Read before analysing the body: inner loops add entries to `carries`.
    std::optional<bool> known;
    if (auto it = carries.find(op); it != carries.end())
      known = it->second;
    if (known && !*known) {
      set(arg, llvm::BitVector());
      analyze(forOp.getRegion());
      return;
    }
    set(arg, initial);
    analyze(forOp.getRegion());
    bool carried = known || yield == arg || waitsFor(yield, arg);
    carries[op] = carried;
    if (carried) {
      set(forOp.getResult(*k), std::move(initial));
      return;
    }
    // Some iteration's argument need not wait for the initial token: analyse
    // the body again from scratch, with no claim for it.
    forOp.getRegion().walk([&](Operation *inner) {
      for (Value v : inner->getResults())
        claims.erase(v);
      for (Region &r : inner->getRegions())
        for (Block &b : r)
          for (Value v : b.getArguments())
            claims.erase(v);
    });
    set(arg, llvm::BitVector());
    analyze(forOp.getRegion());
    return;
  }

  if (auto par = dyn_cast<scf::ParallelOp>(op)) {
    analyze(par.getRegion());
    std::optional<unsigned> k = getSoleTokenIndex(par.getInitVals());
    if (k && joinsBoth(par, *k))
      set(par.getResult(*k), closure(par.getInitVals()[*k]));
    return;
  }

  for (Region &region : op->getRegions())
    analyze(region);

  if (!isBranchOp(op))
    return;
  for (OpResult result : op->getResults()) {
    if (!isa<air::AsyncTokenType>(result.getType()))
      continue;
    std::optional<llvm::BitVector> meet;
    for (Region &region : op->getRegions()) {
      if (region.empty() || !region.front().mightHaveTerminator()) {
        meet = llvm::BitVector();
        break;
      }
      llvm::BitVector c = closure(
          region.front().getTerminator()->getOperand(result.getResultNumber()));
      if (!meet) {
        meet = std::move(c);
        continue;
      }
      c.resize(std::max(c.size(), meet->size()));
      meet->resize(c.size());
      *meet &= c;
    }
    set(result, meet ? std::move(*meet) : llvm::BitVector());
  }
}

void ScopeClaims::prune(Region &region, SmallVectorImpl<Region *> &scopes) {
  region.walk<WalkOrder::PreOrder>([&](Operation *op) {
    auto async = dyn_cast<air::AsyncOpInterface>(op);
    // An scf.reduce's air.wait_all joins its two block arguments.
    if (async && !op->getParentOfType<scf::ReduceOp>()) {
      SmallVector<Value> deps(async.getAsyncDependencies());
      llvm::BitVector waited;
      for (Value dep : deps) {
        llvm::BitVector c = claimsOf(dep);
        if (waited.size() < c.size())
          waited.resize(c.size());
        waited |= c;
      }
      llvm::SetVector<Value> kept;
      for (Value dep : deps) {
        unsigned id = getId(dep);
        if (id >= waited.size() || !waited.test(id))
          kept.insert(dep);
      }
      if (kept.size() != deps.size()) {
        clearAsyncDependenciesOfAsyncOp(op);
        for (Value dep : kept)
          async.addAsyncDependency(dep);
      }
    }
    if (isa<air::HierarchyInterface>(op)) {
      scopes.push_back(&op->getRegion(0));
      return WalkResult::skip();
    }
    return WalkResult::advance();
  });
}

} // namespace

void pruneImpliedDependencies(Operation *root) {
  SmallVector<Region *> scopes;
  for (Region &region : root->getRegions())
    scopes.push_back(&region);
  while (!scopes.empty()) {
    Region *region = scopes.pop_back_val();
    ScopeClaims claims;
    claims.analyze(*region);
    claims.prune(*region, scopes);
  }
}

// Numbers the DMA, channel and hierarchy ops in the order parseCommandGraphs
// gives them vertices, and removes every other op's id.
void dependencyCanonicalizer::renumberIds(func::FuncOp func,
                                          dependencyContext &dep_ctx) {
  auto setId = [](Operation *op, uint64_t &id) {
    op->setAttr("id",
                IntegerAttr::get(IntegerType::get(op->getContext(), 32), ++id));
  };
  auto number = [&](Operation *op) {
    if (isa<air::DmaMemcpyNdOp>(op)) {
      setId(op, dep_ctx.DmaOpID);
    } else if (auto put = dyn_cast<air::ChannelPutOp>(op)) {
      if (getTheOtherChannelEnds(cast<air::ChannelEndInterface>(op)).empty())
        put->emitOpError("found channel op not in pairs");
      else
        setId(op, dep_ctx.ChannelOpID);
    } else if (auto get = dyn_cast<air::ChannelGetOp>(op)) {
      // A segment's get from the launch may have no put: the launch-side loop
      // ran zero times for this function's sizes and folded away. The device
      // body is shared with functions whose launches do put to it.
      bool fromLaunch = get->getParentOfType<air::SegmentOp>() &&
                        !get->getParentOfType<air::HerdOp>();
      if (getTheOtherChannelEnds(cast<air::ChannelEndInterface>(op)).empty() &&
          !fromLaunch)
        get->emitOpError("found channel op not in pairs");
      else
        setId(op, dep_ctx.ChannelOpID);
    } else if (isa<air::ChannelInterface>(op)) {
      op->emitOpError("unknown channel op");
    } else if (isa<air::LaunchOp, air::SegmentOp, air::HerdOp>(op)) {
      setId(op, dep_ctx.HierarchyOpID);
    } else if (isa<air::HierarchyInterface>(op)) {
      op->emitOpError("unknown hierarchy op");
    }
  };
  auto inHerd = [&](air::HerdOp herd) {
    herd.walk([&](Operation *op) {
      if (!isa<air::HerdOp>(op))
        number(op);
    });
  };
  auto inSegment = [&](air::SegmentOp segment) {
    segment.walk([&](Operation *op) {
      if (op->getParentOfType<air::HerdOp>() || isa<air::SegmentOp>(op))
        return;
      number(op);
      if (auto herd = dyn_cast<air::HerdOp>(op))
        inHerd(herd);
    });
  };
  auto inLaunch = [&](air::LaunchOp launch) {
    launch.walk([&](Operation *op) {
      if (op->getParentOfType<air::SegmentOp>() ||
          op->getParentOfType<air::HerdOp>() || isa<air::LaunchOp>(op))
        return;
      number(op);
      if (auto segment = dyn_cast<air::SegmentOp>(op))
        inSegment(segment);
      else if (auto herd = dyn_cast<air::HerdOp>(op))
        inHerd(herd);
    });
  };
  func.walk([&](Operation *op) {
    if (op->getParentOfType<air::HierarchyInterface>())
      return;
    number(op);
    if (auto launch = dyn_cast<air::LaunchOp>(op))
      inLaunch(launch);
    else if (auto segment = dyn_cast<air::SegmentOp>(op))
      inSegment(segment);
    else if (auto herd = dyn_cast<air::HerdOp>(op))
      inHerd(herd);
  });
  func.walk([&](Operation *op) {
    if (!isa<air::DmaMemcpyNdOp, air::ChannelInterface,
             air::HierarchyInterface>(op))
      op->removeAttr("id");
  });
}

// Get number of cores in herd
unsigned dependencyCanonicalizer::getTripCountInHierarchyOp(
    air::HierarchyInterface hier) {
  return llvm::product_of(
      *getConstantIntValues(getAsOpFoldResult(hier.getSizeOperands())));
}

// Write position of each core to dependency graph, if showing cores
std::vector<unsigned>
dependencyCanonicalizer::getPositionFromIterator(unsigned iter,
                                                 air::HerdOp herd) {
  auto herd_size = herd.getSizeOperands();
  auto herd_size_uint = convertVecOfConstIndexToVecOfUInt(herd_size);
  if (herd_size_uint.empty())
    herd->emitOpError("hierarchy op has empty iteration size");
  return getMDVectorFromIterator(herd_size_uint, iter);
}

// Write position of each core to dependency graph, if showing cores
unsigned
dependencyCanonicalizer::getIteratorFromPosition(std::vector<unsigned> position,
                                                 Operation *hier_op) {
  auto herd = dyn_cast_if_present<air::HerdOp>(hier_op);
  if (!herd) {
    return 0;
  }
  if (!position.size()) {
    return 0;
  }
  auto herd_size = herd.getSizeOperands();
  auto herd_size_uint = convertVecOfConstIndexToVecOfUInt(herd_size);
  if (herd_size_uint.empty())
    hier_op->emitOpError("hierarchy op has empty iteration size");
  return getIteratorFromMDVector(herd_size_uint, position);
}

// Write position in string
std::string
dependencyCanonicalizer::toPositionString(std::vector<unsigned> position) {
  std::string output;
  llvm::raw_string_ostream os(output);
  os << '[';
  llvm::interleave(position, os, ",");
  os << ']';
  return output;
}

// Views that cover the whole buffer they are made from: an access through one
// is an access of the same elements as through the buffer.
static bool isWholeBufferView(Operation *op) {
  return isa_and_present<memref::CollapseShapeOp, memref::ExpandShapeOp,
                         memref::ReshapeOp, memref::CastOp>(op);
}

// Adds every other whole-buffer view of each memref in `memrefs`: the views it
// was made from, and the views made from those. An op that accesses the
// buffer through another view (a hierarchy op whose operand is a
// collapse_shape of it, say) is a use of that view, not of the memref traced.
// Views of part of the buffer (subview, ...) are not followed: they may not
// overlap what the traced op accesses, and a dependency on an op that does not
// can deadlock (a channel.get whose put is inside the hierarchy op).
static void addViewAliases(SmallVector<air::partialMemref, 1> &memrefs) {
  SmallVector<air::partialMemref, 1> views;
  for (auto &m : memrefs) {
    Value root = m.memrefValue;
    while (isWholeBufferView(root.getDefiningOp()))
      root = root.getDefiningOp()->getOperand(0);
    llvm::SmallDenseSet<Value> aliases{root};
    SmallVector<Value> worklist{root};
    while (!worklist.empty()) {
      Value current = worklist.pop_back_val();
      for (OpOperand &use : current.getUses()) {
        Operation *user = use.getOwner();
        Value result;
        // A view made in an air.execute and yielded by it: the execute's
        // result is the view (result 0 is the token).
        if (isa<air::ExecuteTerminatorOp>(user) &&
            isWholeBufferView(current.getDefiningOp()))
          result = user->getParentOp()->getResult(use.getOperandNumber() + 1);
        else if (isWholeBufferView(user) && use.getOperandNumber() == 0)
          result = user->getResult(0);
        if (result && aliases.insert(result).second)
          worklist.push_back(result);
      }
    }
    for (Value alias : aliases)
      if (alias != m.memrefValue)
        views.push_back(air::partialMemref(alias));
  }
  llvm::append_range(memrefs, views);
}

// Re-trace ops which depend on air.hierarchy
LogicalResult
dependencyCanonicalizer::redoDepTraceIfDepOnHier(func::FuncOp func) {
  air::dependencyTracer depTracer;
  SmallVector<air::ExecuteOp> exec_ops;
  func.walk([&](air::ExecuteOp exec_op) { exec_ops.push_back(exec_op); });
  for (auto exec_op : exec_ops) {
    // Get partial memref reads/writes
    SmallVector<air::partialMemref, 1> sink_op_memref_reads;
    SmallVector<air::partialMemref, 1> sink_op_memref_writes;
    SmallVector<Value, 1> sink_op_scalar_ins;
    SmallVector<Value, 1> sink_op_scalar_outs;
    // Pick the first op that is not a shape altering op.
    Operation *child_op = nullptr;
    for (auto &op : exec_op.getRegion().front().getOperations()) {
      child_op = &op;
      if (!isa_and_present<memref::ReshapeOp, memref::ExpandShapeOp,
                           memref::CollapseShapeOp>(child_op)) {
        break;
      }
    }
    depTracer.getPartialMemrefFromOp(child_op, sink_op_memref_reads,
                                     sink_op_memref_writes, sink_op_scalar_ins,
                                     sink_op_scalar_outs);
    if (sink_op_memref_reads.empty() && sink_op_memref_writes.empty()) {
      continue;
    }
    // Update dependency to air.hierarchy ops
    bool hasDepToHier = false;
    auto dep_list = exec_op.getAsyncDependencies();
    for (auto dep : dep_list) {
      if (dep.getDefiningOp() &&
          isa<air::HierarchyInterface>(dep.getDefiningOp())) {
        hasDepToHier = true;
      }
    }
    if (hasDepToHier) {
      addViewAliases(sink_op_memref_reads);
      addViewAliases(sink_op_memref_writes);
      // Snapshot before erasing to avoid mutating OperandRange while iterating.
      for (auto dep : llvm::to_vector(dep_list)) {
        if (dep.getDefiningOp() &&
            isa<air::HierarchyInterface>(dep.getDefiningOp())) {
          eraseAsyncDependencyFromAsyncOp(exec_op, dep);
        }
      }
      // Trace dependency of op again
      if (failed(
              depTracer.template traceDependencyFromOp<air::AsyncOpInterface>(
                  sink_op_memref_reads, exec_op, "RAW")))
        return failure();
      if (failed(
              depTracer.template traceDependencyFromOp<air::AsyncOpInterface>(
                  sink_op_memref_writes, exec_op, "WAW/WAR")))
        return failure();
      // Detect tile index deps
      depTracer.traceTileIndices(sink_op_memref_reads, sink_op_memref_writes,
                                 sink_op_scalar_ins, sink_op_scalar_outs,
                                 exec_op);
    }
  }

  // Also re-trace dependencies for air.herd ops that depend on hierarchy ops.
  // When a herd depends on another herd, the dependency may have been
  // established via a loop that was later folded by canonicalize, losing the
  // intermediate dependency. Re-tracing memory deps through kernel operands
  // recovers the correct ordering.
  SmallVector<air::HerdOp> herd_ops;
  func.walk([&](air::HerdOp herd_op) { herd_ops.push_back(herd_op); });
  for (auto herd_op : herd_ops) {
    bool hasDepToHier = false;
    auto dep_list = herd_op.getAsyncDependencies();
    for (auto dep : dep_list) {
      if (dep.getDefiningOp() &&
          isa<air::HierarchyInterface>(dep.getDefiningOp())) {
        hasDepToHier = true;
      }
    }
    if (!hasDepToHier)
      continue;

    // The herd accesses its memref args as its body does.
    SmallVector<air::partialMemref, 1> herd_memref_reads;
    SmallVector<air::partialMemref, 1> herd_memref_writes;
    for (unsigned i = 0; i < herd_op.getNumKernelOperands(); i++) {
      auto operand = herd_op.getKernelOperand(i);
      if (!isa<BaseMemRefType>(operand.getType()))
        continue;
      HierarchyArgAccess access =
          getHierarchyArgAccess(herd_op.getKernelArgument(i));
      if (access == HierarchyArgAccess::None)
        continue;
      herd_memref_reads.push_back(air::partialMemref(operand));
      if (access == HierarchyArgAccess::Write)
        herd_memref_writes.push_back(air::partialMemref(operand));
    }
    if (herd_memref_reads.empty())
      continue;
    addViewAliases(herd_memref_reads);
    addViewAliases(herd_memref_writes);

    // Erase hierarchy deps and re-trace.
    for (auto dep : llvm::to_vector(dep_list)) {
      if (dep.getDefiningOp() &&
          isa<air::HierarchyInterface>(dep.getDefiningOp())) {
        eraseAsyncDependencyFromAsyncOp(herd_op, dep);
      }
    }
    if (failed(depTracer.template traceDependencyFromOp<air::AsyncOpInterface>(
            herd_memref_reads, herd_op, "RAW")))
      return failure();
    if (failed(depTracer.template traceDependencyFromOp<air::AsyncOpInterface>(
            herd_memref_writes, herd_op, "WAW/WAR")))
      return failure();
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Dependency tracing
//===----------------------------------------------------------------------===//

// Trace operand's uses at current scope
void dependencyTracer::pushDepsAtCurrentScope(mlir::Value operand,
                                              air::AsyncOpInterface op, char rw,
                                              partialMemref *tile) {
  if (!llvm::isa<BaseMemRefType>(operand.getType()))
    op->emitOpError("operand being traced is not a memref");
  for (auto &u : operand.getUses()) {
    // If used in MemcpyInterface Op
    if (auto memcpy =
            dyn_cast_if_present<xilinx::air::MemcpyInterface>(u.getOwner())) {
      partialMemref memcpy_src, memcpy_dst;
      if (memcpy.getSrcMemref()) {
        memcpy_src = partialMemref(
            memcpy.getSrcMemref(), memcpy.getMixedSrcOffsets(),
            memcpy.getMixedSrcSizes(), memcpy.getMixedSrcStrides());
      }
      if (memcpy.getDstMemref()) {
        memcpy_dst = partialMemref(
            memcpy.getDstMemref(), memcpy.getMixedDstOffsets(),
            memcpy.getMixedDstSizes(), memcpy.getMixedDstStrides());
      }

      if (rw == 'r') {
        if (u.is(memcpy.getSrcMemref())) {
          if (tile == nullptr) {
            addDependencyBetweenOps(memcpy.getOperation(), op.getOperation());
          } else if (areOverlappingPartialMemrefs(tile, &memcpy_src)) {
            addDependencyBetweenOps(memcpy.getOperation(), op.getOperation());
          }
        }
      } else if (rw == 'w') {
        if (u.is(memcpy.getDstMemref())) {
          if (tile == nullptr) {
            addDependencyBetweenOps(memcpy.getOperation(), op.getOperation());
          } else if (areOverlappingPartialMemrefs(tile, &memcpy_dst)) {
            addDependencyBetweenOps(memcpy.getOperation(), op.getOperation());
          }
        }
      } else {
        if (tile == nullptr) {
          addDependencyBetweenOps(memcpy.getOperation(), op.getOperation());
        } else if (u.is(memcpy.getDstMemref())) {
          if (areOverlappingPartialMemrefs(tile, &memcpy_dst)) {
            addDependencyBetweenOps(memcpy.getOperation(), op.getOperation());
          }
        } else if (u.is(memcpy.getSrcMemref())) {
          if (areOverlappingPartialMemrefs(tile, &memcpy_src)) {
            addDependencyBetweenOps(memcpy.getOperation(), op.getOperation());
          }
        }
      }
    }

    // If used in a linalg op
    else if (auto linalgop =
                 mlir::dyn_cast_if_present<linalg::LinalgOp>(u.getOwner())) {
      if (auto ar = dyn_cast_if_present<xilinx::air::ExecuteOp>(
              linalgop->getParentOp())) {
        if (rw == 'r') {
          if (u.getOperandNumber() <
              linalgop.getNumDpsInputs() + linalgop.getNumDpsInits()) {
            addDependencyBetweenOps(ar.getOperation(), op.getOperation());
          }
        } else if (rw == 'w') {
          if (u.getOperandNumber() >= linalgop.getNumDpsInputs() &&
              u.getOperandNumber() - linalgop.getNumDpsInputs() <
                  linalgop.getNumDpsInits()) {
            addDependencyBetweenOps(ar.getOperation(), op.getOperation());
          }
        } else {
          addDependencyBetweenOps(ar.getOperation(), op.getOperation());
        }
      }
    }

    // If used in hierarchy op
    else if (auto hier = dyn_cast_if_present<xilinx::air::HierarchyInterface>(
                 u.getOwner())) {
      // check if the use inside hierarchy op matches with the tracing mode
      // (r or w)
      for (unsigned hier_argument_id = 0;
           hier_argument_id < hier.getNumKernelOperands(); hier_argument_id++) {
        if (u.is(hier.getKernelOperand(hier_argument_id))) {
          HierarchyArgAccess access =
              getHierarchyArgAccess(hier.getKernelArgument(hier_argument_id));
          if (access == HierarchyArgAccess::Write ||
              (access == HierarchyArgAccess::Read && rw == 'n')) {
            addDependencyBetweenOps(hier.getOperation(), op.getOperation());
          }
        }
      }
    }

    // If used in an unknown op
    else {
      auto unknownop = u.getOwner();
      if (auto ar = dyn_cast_if_present<xilinx::air::ExecuteOp>(
              unknownop->getParentOp())) {
        addDependencyBetweenOps(ar.getOperation(), op.getOperation());
      }
    }
  }
}

// Get partial memref tiles from op
void dependencyTracer::getPartialMemrefFromOp(
    Operation *sink_op, SmallVector<partialMemref, 1> &sink_op_memref_reads,
    SmallVector<partialMemref, 1> &sink_op_memref_writes,
    SmallVector<Value, 1> &sink_op_scalar_ins,
    SmallVector<Value, 1> &sink_op_scalar_outs) {
  auto readAccessedMemrefs =
      air::getAllReadAccessedMemrefOperandsFromOp(sink_op);
  auto writeAccessedMemrefs =
      air::getAllWriteAccessedMemrefOperandsFromOp(sink_op);
  auto readAccessedScalars = air::getAllAccessedScalarOperandsFromOp(sink_op);
  auto writeAccessedScalars = air::getAllAccessedScalarOperandsFromOp(sink_op);
  if (failed(readAccessedMemrefs) || failed(writeAccessedMemrefs) ||
      failed(readAccessedScalars) || failed(writeAccessedScalars)) {
    sink_op->emitOpError("failed to get read-accessed operands.");
    return;
  }
  auto getPartialMemrefsFromMemrefAccessPatterns =
      [](SmallVector<air::MemrefAccessPattern> &accessPattern,
         SmallVector<partialMemref, 1> &partialMemrefs) {
        for (auto &entry : accessPattern) {
          if (std::get<0>(entry.second).empty()) {
            partialMemref tile(entry.first);
            partialMemrefs.push_back(tile);
          } else {
            partialMemref tile(entry.first, std::get<0>(entry.second),
                               std::get<1>(entry.second),
                               std::get<2>(entry.second));
            partialMemrefs.push_back(tile);
          }
        }
        return;
      };
  getPartialMemrefsFromMemrefAccessPatterns(*readAccessedMemrefs,
                                            sink_op_memref_reads);
  getPartialMemrefsFromMemrefAccessPatterns(*writeAccessedMemrefs,
                                            sink_op_memref_writes);
  llvm::append_range(sink_op_scalar_ins, *readAccessedScalars);
  llvm::append_range(sink_op_scalar_outs, *writeAccessedScalars);
}

bool dependencyTracer::definingOpDominatesSink(Operation *def,
                                               Operation *sink) {
  // AIR regions are single-block, so proper dominance reduces to: some
  // ancestor of sink lives in def's block, and def precedes it.
  Operation *sinkAncestor = def->getBlock()->findAncestorOpInBlock(*sink);
  if (!sinkAncestor || sinkAncestor == def)
    return false;
  return def->isBeforeInBlock(sinkAncestor);
}

// Add dependency edge
void dependencyTracer::addDependencyBetweenOps(Operation *source,
                                               Operation *sink) {
  auto async_sink = dyn_cast_if_present<air::AsyncOpInterface>(sink);
  if (!async_sink)
    sink->emitOpError("dependency sink op has no async interface");
  if (source->getBlock() == sink->getBlock() && source->isBeforeInBlock(sink)) {
    if (auto async_source =
            dyn_cast_if_present<air::AsyncOpInterface>(source)) {
      addAsyncDependencyIfNew(async_sink, async_source.getAsyncToken());
      return;
    }
  }
  for (auto parent = source->getParentOp(); !llvm::isa<mlir::ModuleOp>(parent);
       parent = parent->getParentOp()) {
    if (parent->getBlock() == sink->getBlock() &&
        parent->isBeforeInBlock(sink)) {
      if (auto async_source =
              dyn_cast_if_present<air::AsyncOpInterface>(parent)) {
        addAsyncDependencyIfNew(async_sink, async_source.getAsyncToken());
        return;
      }
      // A preceding loop's token results carry completion of its nested
      // accesses, even when it also returns non-token loop-carried values.
      if (isa<scf::ForOp, scf::ParallelOp>(parent)) {
        bool added = false;
        for (Value result : parent->getResults())
          if (isa<air::AsyncTokenType>(result.getType())) {
            addAsyncDependencyIfNew(async_sink, result);
            added = true;
          }
        if (added)
          return;
      }
    }
  }
}

// Check if two partial memref tiles have overlapping access ranges.
// Returns true if they overlap or if overlap cannot be determined.
// Only returns false when provably disjoint.
bool dependencyTracer::areOverlappingPartialMemrefs(partialMemref *tile_0,
                                                    partialMemref *tile_1) {
  // If any of the two partialMemrefs have empty offsets list, then that
  // partialMemref represents the entire memref, and therefore guarantees to
  // conflict with any other accesses.
  if (tile_0->offsets.empty() || tile_1->offsets.empty())
    return true;
  auto range = [](partialMemref *tile) {
    return getLinearAccessRange(tile->offsets, tile->sizes, tile->strides);
  };
  return mayOverlap(range(tile_0), range(tile_1));
}

LogicalResult dependencyTracer::traceDependencyFromScfForOp(scf::ForOp &forOp) {
  OpBuilder builder(forOp);
  air::WaitAllOp sink_wait_all_op =
      assignEmptyWaitAllAtScfForIterArg(builder, forOp);
  SmallVector<air::AsyncOpInterface> asyncChildOps;
  forOp.walk<WalkOrder::PreOrder, ForwardDominanceIterator<>>(
      [&](air::AsyncOpInterface op) {
        if (op->hasTrait<OpTrait::IsIsolatedFromAbove>())
          return WalkResult::skip();
        asyncChildOps.push_back(op);
        return WalkResult::advance();
      });
  for (auto op : asyncChildOps) {
    SmallVector<air::partialMemref, 1> sink_op_memref_reads;
    SmallVector<air::partialMemref, 1> sink_op_memref_writes;
    SmallVector<Value, 1> sink_op_scalar_ins;
    SmallVector<Value, 1> sink_op_scalar_outs;
    getPartialMemrefFromOp(op.getOperation(), sink_op_memref_reads,
                           sink_op_memref_writes, sink_op_scalar_ins,
                           sink_op_scalar_outs);
    if (failed(traceDependencyFromOp<air::WaitAllOp>(sink_op_memref_reads,
                                                     sink_wait_all_op, "RAW")))
      return failure();
    if (failed(traceDependencyFromOp<air::WaitAllOp>(
            sink_op_memref_writes, sink_wait_all_op, "WAW/WAR")))
      return failure();
  }
  return success();
}

void dependencyTracer::reconnectLoopCarriedDependencyFromOp(Operation *op) {
  // Get async sink op wrt op
  air::AsyncOpInterface async_op = nullptr;
  if (dyn_cast_if_present<air::AsyncOpInterface>(op)) {
    async_op = dyn_cast_if_present<air::AsyncOpInterface>(op);
  } else if (auto scf_par = dyn_cast_if_present<scf::ParallelOp>(op)) {
    auto token = getLoopCarriedTokenFromScfOp(scf_par);
    if (!token.getDefiningOp()) {
      // loop carried token has no defining op
      return;
    }
    async_op =
        dyn_cast_if_present<air::AsyncOpInterface>(token.getDefiningOp());
  } else if (auto scf_for = dyn_cast_if_present<scf::ForOp>(op)) {
    auto token = getLoopCarriedTokenFromScfOp(scf_for, "operand");
    if (!token.getDefiningOp()) {
      // loop carried token has no defining op
      return;
    }
    async_op =
        dyn_cast_if_present<air::AsyncOpInterface>(token.getDefiningOp());
  } else {
    op->emitOpError("unsupported op for loop-carried dependency");
  }

  if (!async_op)
    op->emitOpError("is not an async op");

  // Under an scf.if or scf.index_switch that yields tokens, the op's token
  // leaves through every token the branch yields, and the loop waits on the
  // branch op's token results. (Values it yields too, such as an offset, are
  // not tokens to wait on.)
  auto isToken = [](Value v) { return isa<air::AsyncTokenType>(v.getType()); };
  SmallVector<Value> opTokens;
  if (Value t = getAsyncTokenFromOp(op))
    opTokens.push_back(t);
  auto parent = op->getParentOp();
  Operation *child = op;
  while (isa_and_present<scf::IfOp, scf::IndexSwitchOp>(parent)) {
    Operation *ifOp = parent;
    if (llvm::none_of(ifOp->getResults(), isToken))
      return;
    auto yield = cast<scf::YieldOp>(child->getBlock()->getTerminator());
    for (Value y : llvm::make_filter_range(yield.getOperands(), isToken)) {
      auto yieldWaitAll =
          dyn_cast_if_present<air::WaitAllOp>(y.getDefiningOp());
      if (!yieldWaitAll)
        return;
      for (Value t : opTokens)
        addAsyncDependencyIfNew(yieldWaitAll, t);
    }
    opTokens.assign(
        llvm::make_filter_range(ifOp->getResults(), isToken).begin(),
        llvm::make_filter_range(ifOp->getResults(), isToken).end());
    child = ifOp;
    parent = ifOp->getParentOp();
  }

  if (auto scf_par = dyn_cast_if_present<scf::ParallelOp>(parent)) {
    // Get scf parallel's loop-carried token
    auto token = getLoopCarriedTokenFromScfOp(scf_par);

    // Connect dependency between op and token
    addAsyncDependencyIfNew(async_op, token);

    // Get scf parallel's wait_all op before reduce
    SmallVector<scf::ReduceOp, 1> reduce_ops;
    for (auto scf_par_reduce : scf_par.getOps<scf::ReduceOp>()) {
      reduce_ops.push_back(scf_par_reduce);
    }
    if (reduce_ops.size() != 1)
      scf_par->emitOpError("number of reduce ops is not one");
    if (reduce_ops[0].getNumOperands() != 1)
      scf_par->emitOpError("number of reduce operands is not one");
    auto reduce_wait_all = dyn_cast_if_present<air::WaitAllOp>(
        reduce_ops[0].getOperand(0).getDefiningOp());
    if (!reduce_wait_all)
      scf_par->emitOpError("reduce op is not dependent on any air::WaitAllOp");

    // Connect op's async token to scf reduce
    for (Value t : opTokens)
      addAsyncDependencyIfNew(reduce_wait_all, t);

    // Recurse with parent
    reconnectLoopCarriedDependencyFromOp(parent);
  } else if (auto scf_for = dyn_cast_if_present<scf::ForOp>(parent)) {
    // Get scf for's loop-carried token
    auto token = getLoopCarriedTokenFromScfOp(scf_for, "argument");

    // Connect dependency between op and token
    addAsyncDependencyIfNew(async_op, token);

    // Get scf for's wait_all op before yield
    auto scf_for_yield =
        dyn_cast_if_present<scf::YieldOp>(scf_for.getBody()->getTerminator());

    // The async token is the last operand in the yield
    Value tokenOperand = scf_for_yield.getOperands().back();
    auto yield_wait_all =
        dyn_cast_if_present<air::WaitAllOp>(tokenOperand.getDefiningOp());
    if (!yield_wait_all) {
      OpBuilder b_yield(scf_for_yield);

      // Preserve all existing yield operands except the last one (token)
      SmallVector<Value> yieldOperands;
      auto operands = scf_for_yield.getOperands();
      yieldOperands.append(operands.begin(), std::prev(operands.end()));

      yield_wait_all = air::WaitAllOp::create(
          b_yield, scf_for_yield->getLoc(),
          air::AsyncTokenType::get(scf_for_yield->getContext()),
          SmallVector<Value>{tokenOperand});

      // Append the new wait_all token to the preserved operands
      yieldOperands.push_back(yield_wait_all.getAsyncToken());

      scf::YieldOp::create(b_yield, scf_for_yield->getLoc(), yieldOperands);
      scf_for_yield->erase();
    }

    // Connect op's async token to scf yield
    for (Value t : opTokens)
      addAsyncDependencyIfNew(yield_wait_all, t);

    // Recurse with parent
    reconnectLoopCarriedDependencyFromOp(parent);
  } else
    return;
}

// Trace tile index deps
void dependencyTracer::traceTileIndices(
    SmallVector<partialMemref, 1> read_operands,
    SmallVector<partialMemref, 1> write_operands,
    SmallVector<Value, 1> in_scalars, SmallVector<Value, 1> out_scalars,
    air::AsyncOpInterface sink_air_op) {
  for (auto operand : read_operands) {
    for (auto v : operand.getDynamicEntries())
      pushTileIndexAsDep(v, sink_air_op);
  }
  for (auto operand : write_operands) {
    for (auto v : operand.getDynamicEntries())
      pushTileIndexAsDep(v, sink_air_op);
  }
  for (auto scalar : in_scalars) {
    pushTileIndexAsDep(scalar, sink_air_op);
  }
  for (auto scalar : out_scalars) {
    pushTileIndexAsDep(scalar, sink_air_op);
  }
}

// Add tile index deps to op
void dependencyTracer::pushTileIndexAsDep(mlir::Value tile_index,
                                          air::AsyncOpInterface op) {
  if (tile_index != nullptr) {
    // If tile_index is not a nullptr
    // If created by async_region
    if (auto defop = tile_index.getDefiningOp<air::ExecuteOp>()) {
      addAsyncDependencyIfNew(op, defop.getResult(0));
    }
  }
}

} // namespace air
} // namespace xilinx
