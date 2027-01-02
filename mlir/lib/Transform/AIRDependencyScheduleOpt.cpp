//===- AIRDependencyScheduleOpt.cpp -----------------------------*- C++ -*-===//
//
// Copyright (C) 2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "air/Transform/AIRDependencyScheduleOpt.h"
#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Util/Dependency.h"
#include "air/Util/DirectedAdjacencyMap.h"
#include "air/Util/Util.h"

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/InliningUtils.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

using namespace mlir;

#define DEBUG_TYPE "air-dependency-schedule-opt"

namespace xilinx {
namespace air {

//===----------------------------------------------------------------------===//
// Utility methods for op hoisting
//===----------------------------------------------------------------------===//

// Return the air.execute op in the op's dep list which contains an op of type
// OpTy.
template <typename OpTy>
air::ExecuteOp getDependentExecuteContainingOpTy(Operation *op) {
  auto it = llvm::find_if(air::getAsyncDependenciesFromOp(op), [](Value tok) {
    if (auto execOp = dyn_cast_if_present<air::ExecuteOp>(tok.getDefiningOp()))
      if (llvm::any_of(execOp.getChildOps(),
                       [](Operation &o) { return isa<OpTy>(o); }))
        return true;
    return false;
  });
  if (it == air::getAsyncDependenciesFromOp(op).end())
    return air::ExecuteOp();
  return dyn_cast_if_present<air::ExecuteOp>(it->getDefiningOp());
}

// Return the air.execute op which depends on this op and contains an op of type
// OpTy.
template <typename OpTy>
air::ExecuteOp getUserExecuteOpContainingOpTy(Operation *op) {
  auto opTok = air::getAsyncTokenFromOp(op);
  if (!opTok)
    return air::ExecuteOp();
  auto it = llvm::find_if(opTok.getUsers(), [](Operation *usr) {
    if (auto execOp = dyn_cast_if_present<air::ExecuteOp>(usr))
      if (llvm::any_of(execOp.getChildOps(),
                       [](Operation &o) { return isa<OpTy>(o); }))
        return true;
    return false;
  });
  if (it == opTok.getUsers().end())
    return air::ExecuteOp();
  return dyn_cast_if_present<air::ExecuteOp>(*it);
}

// Reconnect incoming DMA event in the dependency graph
void reconnectIncomingDataMovements(Operation *op, scf::ForOp for_op) {
  air::AsyncOpInterface async_op =
      dyn_cast_if_present<air::AsyncOpInterface>(op);
  auto dependency_list = async_op.getAsyncDependencies();
  if (dependency_list.size()) {
    // Erase dependence to upstream scf.forOp
    eraseAsyncDependencyFromAsyncOp(
        dyn_cast_if_present<air::AsyncOpInterface>(async_op.getOperation()),
        for_op.getRegionIterArgs()[0]);
    auto for_op_iter_operand = for_op.getInitArgs()[0];
    op->getResult(0).replaceAllUsesWith(for_op.getRegionIterArgs()[0]);

    replaceAllUsesInRegionWith(for_op_iter_operand, op->getResult(0),
                               *for_op->getParentRegion());
    async_op.addAsyncDependency(for_op_iter_operand);
  }
}

// Reconnect outgoing channel and dealloc events in the dependency graph
void reconnectOutgoingEvents(Operation *op, air::ExecuteOp dealloc_op,
                             scf::ForOp for_op,
                             air::WaitAllOp wait_all_after_for) {
  air::AsyncOpInterface async_op =
      dyn_cast_if_present<air::AsyncOpInterface>(op);
  auto dependency_list = async_op.getAsyncDependencies();
  if (dependency_list.size()) {
    for (unsigned i = 0; i < dependency_list.size(); i++) {
      wait_all_after_for.addAsyncDependency(dependency_list[i]);
    }
    clearAsyncDependenciesOfAsyncOp(async_op);
  }
  eraseAsyncDependencyFromAsyncOp(dyn_cast_if_present<air::AsyncOpInterface>(
                                      wait_all_after_for.getOperation()),
                                  dealloc_op.getAsyncToken());
  for_op.getResult(0).replaceAllUsesWith(dealloc_op.getResult(0));
  async_op.addAsyncDependency(for_op.getResult(0));
}

//===----------------------------------------------------------------------===//
// Passes
//===----------------------------------------------------------------------===//

struct HoistDmaInAccumPattern : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp for_op,
                                PatternRewriter &rewriter) const override {

    SmallVector<air::DmaMemcpyNdOp, 1> dmamemcpy_incoming_history;
    SmallVector<air::DmaMemcpyNdOp, 1> dmamemcpy_outgoing_history;
    for (auto dma_op : for_op.getOps<air::DmaMemcpyNdOp>()) {
      if (isIncomingDmaOp(dma_op)) {
        dmamemcpy_incoming_history.push_back(dma_op);
      }
      if (isOutgoingDmaOp(dma_op)) {
        dmamemcpy_outgoing_history.push_back(dma_op);
      }
    }
    auto isInvariantWRTForLoop = [](Operation *op, scf::ForOp for_op) {
      return llvm::all_of(op->getOperands(), [&for_op](Value oper) {
        if (isa<air::AsyncTokenType>(oper.getType()))
          return true;
        if (isa_and_present<memref::AllocOp>(oper.getDefiningOp()))
          return true; // HoistDmaInAccumPattern also hoists
                       // memref.alloc/dealloc.
        if (auto execOp =
                dyn_cast_if_present<air::ExecuteOp>(oper.getDefiningOp()))
          if (isa<memref::AllocOp>(execOp.getChildOps().front()))
            return true;
        if (getConstantIntValue(oper))
          return true;
        if (for_op.isDefinedOutsideOfLoop(oper))
          return true;
        return false;
      });
    };
    bool foundDmaPairToHoist = false;
    for (auto op_2 : dmamemcpy_outgoing_history) {
      bool foundDmaPairForThisOp2 = false;
      for (auto op_1 : dmamemcpy_incoming_history) {
        bool areInvariantWRTForLoop = true;
        // Check if the pair of dmas form symmetry in their src and dst
        bool areSymmetric = areSymmetricDmaOps(op_1, op_2);
        // Check if the pair of dmas are invariant with respect to for loop
        // iterations
        areInvariantWRTForLoop &=
            isInvariantWRTForLoop(op_1.getOperation(), for_op);
        areInvariantWRTForLoop &=
            isInvariantWRTForLoop(op_2.getOperation(), for_op);
        if (areSymmetric & areInvariantWRTForLoop) {
          foundDmaPairToHoist = true;
          foundDmaPairForThisOp2 = true;
          // Found a pair of dmas which cancel out each other
          air::ExecuteOp alloc_exec_op =
              getDependentExecuteContainingOpTy<memref::AllocOp>(op_1);
          air::ExecuteOp dealloc_exec_op =
              getUserExecuteOpContainingOpTy<memref::DeallocOp>(op_2);
          if (alloc_exec_op.getAsyncDependencies().size() > 1)
            alloc_exec_op->emitOpError(
                "alloc event should have only one dependent");

          // Reconnect incoming alloc event
          if (alloc_exec_op.getAsyncDependencies().size()) {
            alloc_exec_op.eraseAsyncDependency(0);
          }
          // Reconnect incoming dma event
          reconnectIncomingDataMovements(op_1, for_op);
          // Move ops to before the for loop
          alloc_exec_op->moveBefore(for_op);
          op_1->moveBefore(for_op);

          // Reconnect outgoing dealloc event
          // Reconnect outgoing dma event
          scf::YieldOp yield_op = dyn_cast_if_present<scf::YieldOp>(
              for_op.getBody()->getTerminator());
          air::WaitAllOp wait_all_after_for =
              dyn_cast_if_present<air::WaitAllOp>(
                  yield_op->getOperand(0).getDefiningOp());
          reconnectOutgoingEvents(op_2, dealloc_exec_op, for_op,
                                  wait_all_after_for);
          // If wait_all depends on outgoing dma, then erase this dependency
          eraseAsyncDependencyFromAsyncOp(
              dyn_cast_if_present<air::AsyncOpInterface>(
                  wait_all_after_for.getOperation()),
              dyn_cast_if_present<air::AsyncOpInterface>(op_2.getOperation())
                  .getAsyncToken());
          // Move ops to after the for loop
          dealloc_exec_op->moveAfter(for_op);
          op_2->moveAfter(for_op);

          // Move const ops which produce op_2 operands
          // Note: moving consts of which op_1 depends on AFTER op_2 to maintain
          // dominance if consts are shared by both
          for (auto op_2_operand : op_2->getOperands()) {
            if (op_2_operand.getDefiningOp() &&
                isa<arith::ConstantOp>(op_2_operand.getDefiningOp())) {
              rewriter.setInsertionPoint(op_2);
              rewriter.clone(*op_2_operand.getDefiningOp());
            }
          }
          // Move const ops which produce op_1 operands
          for (auto op_1_operand : op_1->getOperands()) {
            if (op_1_operand.getDefiningOp() &&
                isa<arith::ConstantOp>(op_1_operand.getDefiningOp())) {
              rewriter.setInsertionPoint(op_1);
              rewriter.clone(*op_1_operand.getDefiningOp());
            }
          }
        }
      }
      if (foundDmaPairForThisOp2)
        continue; // Ensure unique pairing
    }
    if (foundDmaPairToHoist)
      return success();
    return failure();
  }

private:
  // Check if the dma performs memory copy inbound to the for loop with help
  // from dependency graph
  bool isIncomingDmaOp(air::DmaMemcpyNdOp dma_op) const {
    bool foundScfForDep = false;
    bool foundMemrefAllocDep = false;
    Operation *current_op = dma_op.getOperation();
    air::AsyncOpInterface current_async_op =
        dyn_cast_if_present<air::AsyncOpInterface>(current_op);
    auto dependency_list = current_async_op.getAsyncDependencies();
    if (dependency_list.size()) {
      for (auto dep_op : dependency_list) {
        if (dep_op ==
            current_op->getParentOfType<scf::ForOp>().getRegionIterArgs()[0]) {
          // Found scf.forOp in upstream dependency
          foundScfForDep = true;
        } else if (auto exec_op = dyn_cast_if_present<air::ExecuteOp>(
                       dep_op.getDefiningOp())) {
          // Found air.ExecuteOp in upstream dependency
          if (llvm::any_of(exec_op.getChildOps(), [](Operation &child_op) {
                return isa<memref::AllocOp>(child_op);
              }))
            foundMemrefAllocDep =
                true; // Found memref.allocOp inside air.ExecuteOp
        }
      }
    }
    return foundScfForDep & foundMemrefAllocDep;
  }

  // Check if the dma performs memory copy outbound to the for loop with help
  // from dependency graph
  bool isOutgoingDmaOp(air::DmaMemcpyNdOp dma_op) const {
    bool foundDepToWaitall = false;
    bool foundDepToMemrefDealloc = false;
    Operation *current_op = dma_op.getOperation();
    air::AsyncOpInterface current_async_op =
        dyn_cast_if_present<air::AsyncOpInterface>(current_op);
    auto dependency_token = current_async_op.getAsyncToken();
    for (auto user : dependency_token.getUsers()) {
      auto exec_op = dyn_cast_if_present<air::ExecuteOp>(user);
      if (!exec_op)
        continue;
      // Found air.ExecuteOp in downstream dependency
      if (llvm::any_of(exec_op.getChildOps(), [](Operation &child_op) {
            return isa<memref::DeallocOp>(child_op);
          }))
        foundDepToMemrefDealloc = true;
    }
    if (llvm::any_of(dependency_token.getUsers(),
                     [](Operation *user) { return isa<air::WaitAllOp>(user); }))
      foundDepToWaitall = true;
    return foundDepToWaitall & foundDepToMemrefDealloc;
  }

  // Check if two dma ops are symmetric
  bool areSymmetricDmaOps(air::DmaMemcpyNdOp op_1,
                          air::DmaMemcpyNdOp op_2) const {
    bool areSymmetric = op_1.getSrcMemref() == op_2.getDstMemref();
    areSymmetric &= op_2.getSrcMemref() == op_1.getDstMemref();
    // Check offsets, sizes and strides
    auto op_1_dmaNd =
        dyn_cast_if_present<air::DmaMemcpyNdOp>(op_1.getOperation());
    auto op_2_dmaNd =
        dyn_cast_if_present<air::DmaMemcpyNdOp>(op_2.getOperation());
    auto op_1_dst_offsets = op_1_dmaNd.getMixedDstOffsets();
    auto op_1_src_offsets = op_1_dmaNd.getMixedSrcOffsets();
    auto op_2_dst_offsets = op_2_dmaNd.getMixedDstOffsets();
    auto op_2_src_offsets = op_2_dmaNd.getMixedSrcOffsets();
    auto op_1_dst_sizes = op_1_dmaNd.getMixedDstSizes();
    auto op_1_src_sizes = op_1_dmaNd.getMixedSrcSizes();
    auto op_2_dst_sizes = op_2_dmaNd.getMixedDstSizes();
    auto op_2_src_sizes = op_2_dmaNd.getMixedSrcSizes();
    auto op_1_dst_strides = op_1_dmaNd.getMixedDstStrides();
    auto op_1_src_strides = op_1_dmaNd.getMixedSrcStrides();
    auto op_2_dst_strides = op_2_dmaNd.getMixedDstStrides();
    auto op_2_src_strides = op_2_dmaNd.getMixedSrcStrides();
    unsigned op_1_dst_num_entries = op_1_dst_offsets.size();
    unsigned op_1_src_num_entries = op_1_src_offsets.size();
    unsigned op_2_dst_num_entries = op_2_dst_offsets.size();
    unsigned op_2_src_num_entries = op_2_src_offsets.size();
    if (areSymmetric && (op_1_dst_num_entries == op_2_src_num_entries) &&
        (op_1_src_num_entries == op_2_dst_num_entries)) {
      for (unsigned i = 0; i < op_1_dst_num_entries; i++) {
        areSymmetric &=
            areEqualIndices(op_1_dst_offsets[i], op_2_src_offsets[i]);
        areSymmetric &= areEqualIndices(op_1_dst_sizes[i], op_2_src_sizes[i]);
        areSymmetric &=
            areEqualIndices(op_1_dst_strides[i], op_2_src_strides[i]);
      }
      for (unsigned i = 0; i < op_1_src_num_entries; i++) {
        areSymmetric &=
            areEqualIndices(op_1_src_offsets[i], op_2_dst_offsets[i]);
        areSymmetric &= areEqualIndices(op_1_src_sizes[i], op_2_dst_sizes[i]);
        areSymmetric &=
            areEqualIndices(op_1_src_strides[i], op_2_dst_strides[i]);
      }
    } else {
      areSymmetric = false;
    }

    return areSymmetric;
  }
};

struct AnnotateFrontAndBackOpsInForPattern
    : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp for_op,
                                PatternRewriter &rewriter) const override {

    // Check if the for loop is targetted for unrolling
    if (!for_op->hasAttr("unroll"))
      return failure();
    // The attributes of each op this match touches, as they were before. The
    // annotations are set unconditionally, so only a difference from these,
    // or a barrier inserted, is a rewrite.
    llvm::MapVector<Operation *, DictionaryAttr> touched;
    bool inserted = false;

    // Check if the for loop is async
    SmallVector<Value> iterTokens;
    for (auto iter_arg : for_op.getRegionIterArgs()) {
      if (llvm::isa<air::AsyncTokenType>(iter_arg.getType())) {
        iterTokens.push_back(iter_arg);
      }
    }
    if (!iterTokens.size())
      return failure();

    // Get async alloc ops
    SmallVector<Operation *> allocOps;
    for (auto &op : for_op.getOps()) {
      if (auto exec_op = dyn_cast_if_present<air::ExecuteOp>(op)) {
        bool isFrontCandidate = false;
        if (!exec_op.getAsyncDependencies().size())
          isFrontCandidate = true;
        for (auto d : exec_op.getAsyncDependencies()) {
          for (auto t : iterTokens) {
            if (d == t) {
              isFrontCandidate = true;
            }
          }
        }
        auto child_op = &exec_op.getChildOps().front();
        if (isa<memref::AllocOp>(child_op) && isFrontCandidate) {
          iterTokens.push_back(op.getResult(0));
          // Note: skipping over alloc ops, since they will get hoisted out of
          // loop
          allocOps.push_back(&op);
        }
      }
    }
    if (!allocOps.size())
      return failure();

    // Get ops which are at the front of the loop body's dependency graph
    for (auto &op : for_op.getOps()) {
      bool skip_this_op = false;
      for (auto allocOp : allocOps) {
        if (&op == allocOp)
          skip_this_op = true;
      }

      SmallVector<Value> dep_list;
      skip_this_op |= !getAsyncDependenciesFromOp(&op, dep_list);
      if (skip_this_op)
        continue;

      if (!dep_list.size())
        setBoolAttrForAsyncOp(&op, "async_front", touched);
      for (auto dep : dep_list) {
        // Token is in iter_args
        if (llvm::any_of(iterTokens,
                         [dep](Value token) { return token == dep; }))
          setBoolAttrForAsyncOp(&op, "async_front", touched);
      }
      // Token is declared outside of for loop
      if (llvm::any_of(dep_list, [for_op](Value token) {
            auto tokenDefOp = token.getDefiningOp();
            if (!tokenDefOp)
              return false;
            return !for_op->isProperAncestor(tokenDefOp);
          })) {
        setBoolAttrForAsyncOp(&op, "async_front", touched);
      }
    }

    // Get ops which are at the back of the loop body's dependency graph
    auto yield = for_op.getBody()->getTerminator();
    SmallVector<Value> yielded_tokens;
    for (auto operand : yield->getOperands()) {
      if (llvm::isa<air::AsyncTokenType>(operand.getType())) {
        yielded_tokens.push_back(operand);
      }
    }
    SmallVector<Operation *> back_candidates;
    for (auto token : yielded_tokens) {
      auto *back_candidate = token.getDefiningOp();
      // If the yielded token is a block argument (iter_arg), the loop body
      // passes through the token without modifying it. Find the last async
      // op in the body that produces a token as the back candidate.
      if (!back_candidate) {
        for (auto &bodyOp : llvm::reverse(for_op.getBody()->getOperations())) {
          if (&bodyOp == yield)
            continue;
          if (auto asyncOp =
                  dyn_cast_if_present<air::AsyncOpInterface>(&bodyOp)) {
            if (asyncOp.getAsyncToken()) {
              back_candidate = &bodyOp;
              break;
            }
          }
        }
      }
      if (auto exec_op = dyn_cast_if_present<air::ExecuteOp>(back_candidate)) {
        auto child_op = &exec_op.getChildOps().front();
        if (isa<memref::DeallocOp>(child_op)) {
          for (auto d : exec_op.getAsyncDependencies()) {
            back_candidates.push_back(
                getOpAsBackOpCandidate(rewriter, d.getDefiningOp(), inserted));
          }
        } else {
          back_candidates.push_back(
              getOpAsBackOpCandidate(rewriter, back_candidate, inserted));
        }
      } else {
        back_candidates.push_back(
            getOpAsBackOpCandidate(rewriter, back_candidate, inserted));
      }
    }
    LLVM_DEBUG(llvm::dbgs()
               << "back_candidates size: " << back_candidates.size() << "\n");
    for (auto op : back_candidates) {
      if (!op) {
        LLVM_DEBUG(llvm::dbgs() << "  null back candidate\n");
        continue;
      }
      LLVM_DEBUG(llvm::dbgs() << "  setting async_back on: " << *op << "\n");
      setBoolAttrForAsyncOp(op, "async_back", touched);
      if (op->hasAttr("async_front"))
        // An op cannot be both "async_back" and "async_front".
        op->removeAttr("async_front");
    }

    bool changed = inserted;
    for (auto [op, attrs] : touched) {
      if (op->getAttrDictionary() == attrs)
        continue;
      changed = true;
      rewriter.modifyOpInPlace(op, [] {});
    }
    return success(changed);
  }

private:
  bool getAsyncDependenciesFromOp(Operation *op,
                                  SmallVector<Value> &dep_list) const {
    bool result = true;
    if (auto async_op = dyn_cast_if_present<air::AsyncOpInterface>(op)) {
      dep_list = async_op.getAsyncDependencies();
    } else if (auto async_for_op = dyn_cast_if_present<scf::ForOp>(op)) {
      dep_list = async_for_op.getInitArgs();
    } else if (auto async_parallel_op =
                   dyn_cast_if_present<scf::ParallelOp>(op)) {
      dep_list = async_parallel_op.getInitVals();
    } else if (auto affine_if_op =
                   dyn_cast_if_present<mlir::affine::AffineIfOp>(op)) {
      auto &first_child_op_in_then_block =
          affine_if_op.getThenBlock()->getOperations().front();
      return getAsyncDependenciesFromOp(&first_child_op_in_then_block,
                                        dep_list);
    } else
      result = false;
    return result;
  }

  void setBoolAttrForAsyncOp(
      Operation *op, std::string attr,
      llvm::MapVector<Operation *, DictionaryAttr> &touched) const {
    if (!op)
      return;
    auto touch = [&](Operation *o) {
      touched.try_emplace(o, o->getAttrDictionary());
    };
    auto boolAttr = BoolAttr::get(op->getContext(), true);
    if (auto aif = dyn_cast_if_present<affine::AffineIfOp>(op)) {
      if (aif.getThenBlock())
        aif.getThenBlock()->walk([&](Operation *child_op) {
          touch(child_op);
          child_op->setAttr(attr, boolAttr);
        });
      if (aif.hasElse() && aif.getElseBlock())
        aif.getElseBlock()->walk([&](Operation *child_op) {
          touch(child_op);
          child_op->setAttr(attr, boolAttr);
        });
    } else {
      touch(op);
      op->setAttr(attr, boolAttr);
    }
  }

  Operation *getOpAsBackOpCandidate(PatternRewriter &builder, Operation *op,
                                    bool &inserted) const {
    if (auto for_candidate = dyn_cast_if_present<scf::ForOp>(op)) {
      // Note: if back candidate is scf.for, then since scf.yield is non
      // blocking, an air.wait_all barrier needs to be inserted here
      builder.setInsertionPointAfter(for_candidate);
      SmallVector<Value> dep_list = {};
      air::WaitAllOp wa_op = xilinx::air::WaitAllOp::create(
          builder, builder.getUnknownLoc(),
          air::AsyncTokenType::get(for_candidate->getContext()), dep_list);
      replaceAllUsesInRegionWith(for_candidate->getResult(0),
                                 wa_op.getAsyncToken(), *op->getParentRegion());
      wa_op.addAsyncDependency(for_candidate->getResult(0));
      inserted = true;
      return wa_op.getOperation();
    } else
      return op;
  }
};

// An alloc is a hoisting target if it, or its parent air.execute, carries the
// "hoist_alloc" attribute. Shared by the pattern and its seeding walk so the
// two never drift apart.
static bool isMarkedForHoist(memref::AllocOp allocOp,
                             StringRef attr = "hoist_alloc") {
  auto exec = allocOp->getParentOfType<air::ExecuteOp>();
  return allocOp->hasAttr(attr) || (exec && exec->hasAttr(attr));
}

// An L1 buffer the core reads within the loop and that no channel or DMA
// touches. Ping-pong has no transfer to overlap with it, so it moves out of
// the loop once instead of being doubled. Its first access in the body is a
// full write, which isUnsafeToDuplicate checks.
static bool isCoreScratch(memref::AllocOp alloc) {
  if (!air::isL1(alloc.getType()))
    return false;
  Value v = alloc.getResult();
  if (auto exec = alloc->getParentOfType<air::ExecuteOp>())
    v = exec->getResult(1);
  bool read = false;
  SmallVector<Value> worklist = {v};
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    for (Operation *user : cur.getUsers()) {
      if (isa<air::ChannelInterface, air::DmaMemcpyNdOp>(user))
        return false;
      if (auto view = dyn_cast<ViewLikeOpInterface>(user)) {
        if (view.getViewSource() == cur)
          worklist.push_back(view->getResult(0));
        continue;
      }
      // A buffer passed into a nested region can be read through the region's
      // arguments; that is not followed, so it is not scratch.
      if (user->getNumRegions())
        return false;
      if (auto effects = dyn_cast<MemoryEffectOpInterface>(user))
        read |= effects.getEffectOnValue<MemoryEffects::Read>(cur).has_value();
    }
  }
  return read;
}

struct HoistMemallocInForPattern : public OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern<memref::AllocOp>::OpRewritePattern;

  HoistMemallocInForPattern(MLIRContext *ctx, StringRef attr = "hoist_alloc")
      : OpRewritePattern(ctx), attr(attr) {}

  LogicalResult matchAndRewrite(memref::AllocOp alloc_op,
                                PatternRewriter &rewriter) const override {

    // Find parent air.execute
    auto alloc_exec = alloc_op->getParentOfType<air::ExecuteOp>();
    if (!alloc_exec)
      return failure();

    // Find dealloc
    air::ExecuteOp dealloc_exec = nullptr;
    auto alloc_exec_memref = alloc_exec->getResults()[1];
    if (!llvm::isa<MemRefType>(alloc_exec_memref.getType()))
      alloc_op->emitOpError("the ssa value yielded from execute is not memref");
    auto optDealloc = memref::findDealloc(alloc_exec_memref);
    if (optDealloc.has_value() && optDealloc.value()) {
      dealloc_exec = optDealloc.value()->getParentOfType<air::ExecuteOp>();
    }

    // Check if alloc is the target
    if (!isMarkedForHoist(alloc_op, attr))
      return failure();

    // Get parent for loop
    auto for_op = alloc_exec->getParentOfType<scf::ForOp>();
    if (!for_op)
      return failure();
    if (for_op.getOperation() != alloc_exec->getParentOp())
      return failure();

    // Reconnect alloc dependency
    skipOverOpInDependencyGraph(rewriter, alloc_exec.getOperation(),
                                for_op.getRegion());

    for (auto ia : for_op.getInitArgs()) {
      alloc_exec.addAsyncDependency(ia);
      for_op->replaceUsesOfWith(ia, alloc_exec.getAsyncToken());
    }

    // Reconnect dealloc dependency
    if (dealloc_exec)
      skipOverOpInDependencyGraph(rewriter, dealloc_exec.getOperation(),
                                  for_op.getRegion());

    if (dealloc_exec) {
      for (auto for_op_token : for_op->getResults()) {
        dealloc_exec.addAsyncDependency(for_op_token);
      }
    }

    // Hoist alloc and dealloc out of for loop
    alloc_exec->moveBefore(for_op);
    if (dealloc_exec)
      dealloc_exec->moveAfter(for_op);

    // Erase alloc hoisting attr
    alloc_op->removeAttr(attr);
    alloc_exec->removeAttr(attr);

    return success();
  }

private:
  std::string attr;

  void skipOverOpInDependencyGraph(OpBuilder &builder, Operation *op,
                                   mlir::Region &region) const {

    auto async_op = dyn_cast_if_present<air::AsyncOpInterface>(op);
    if (!async_op)
      return;

    SmallVector<Value> deps;
    for (Value dep : async_op.getAsyncDependencies())
      deps.push_back(dep);
    Value asyncToken = async_op.getAsyncToken();

    if (deps.size() == 1) {
      replaceAllUsesInRegionWith(asyncToken, deps[0], region);
    } else if (deps.size() > 1) {
      builder.setInsertionPoint(async_op);
      air::WaitAllOp wa = xilinx::air::WaitAllOp::create(
          builder, async_op->getLoc(),
          air::AsyncTokenType::get(async_op->getContext()), deps);
      replaceAllUsesInRegionWith(asyncToken, wa.getAsyncToken(), region);
    }

    air::clearAsyncDependenciesOfAsyncOp(async_op);
  }
};

// Collects the run-time values that the loop control value `v` is computed
// from into `leaves`, and the pure ops between them and `v`, in def-use order,
// into `ops`. Cloning those ops into the herd keeps the bound's form (`x * 2`)
// visible to the herd's loop analyses; only the leaves become herd operands.
static void collectControlLeaves(Value v, SmallVectorImpl<Value> &leaves,
                                 SetVector<Operation *> &ops,
                                 unsigned depth = 0) {
  Operation *def = v.getDefiningOp();
  if (getConstantIntValue(v)) {
    if (def)
      ops.insert(def);
    return;
  }
  if (!def || depth > 8 || def->getNumRegions() || !mlir::isPure(def)) {
    if (!llvm::is_contained(leaves, v))
      leaves.push_back(v);
    return;
  }
  for (Value o : def->getOperands())
    collectControlLeaves(o, leaves, ops, depth + 1);
  ops.insert(def);
}

// Whether token `t` may complete only after a channel transfer: through its
// async dependencies it reaches a channel op, or an op that is not an
// air.execute or air.wait_all, which could hide one. An air.execute's body
// counts too: it may hold air ops other than air.wait_all, such as a blocking
// channel transfer, and its air.wait_all ops may wait on tokens from outside.
static bool mayWaitForChannel(Value t) {
  SmallVector<Value> work{t};
  DenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    Operation *def = v.getDefiningOp();
    if (!def || !isa<air::ExecuteOp, air::WaitAllOp>(def))
      return true;
    llvm::append_range(work, air::getAsyncDependenciesFromOp(def));
    auto exec = dyn_cast<air::ExecuteOp>(def);
    if (!exec)
      continue;
    WalkResult result = exec.getRegion().walk([&](Operation *op) {
      if (isa<air::airDialect>(op->getDialect()) &&
          !isa<air::WaitAllOp, air::ExecuteTerminatorOp>(op))
        return WalkResult::interrupt();
      for (Value operand : op->getOperands())
        if (isa<air::AsyncTokenType>(operand.getType()))
          work.push_back(operand);
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return true;
  }
  return false;
}

// Hoist the herd out of a parent scf.for loop.
FailureOr<air::HerdOp> hoistAIRHerdInForImpl(air::HerdOp herdOp,
                                             Region *destRegion,
                                             OpBuilder &builder) {
  auto insertionCheckpoint = builder.saveInsertionPoint();
  auto loc = herdOp->getLoc();
  auto ctx = herdOp->getContext();
  if (!destRegion->isAncestor(herdOp->getParentRegion()))
    return failure();
  SmallVector<scf::ForOp> for_loop_nest;
  Operation *parent = herdOp->getParentOp();
  while (parent && parent != destRegion->getParentOp()) {
    if (auto fop = dyn_cast_if_present<scf::ForOp>(parent)) {
      if (hasNImpureOps(fop.getBody(), 1))
        for_loop_nest.push_back(fop);
      else
        return failure(); // Herd is not in perfectly nested loop.
    }
    parent = parent->getParentOp();
  }

  if (for_loop_nest.empty())
    return failure();
  // The herd's body is spliced where the herd is, which must be the innermost
  // loop's body (not, say, an scf.if in it).
  if (herdOp->getBlock() != for_loop_nest.front().getBody())
    return failure();

  scf::ForOp outerMostLoop = for_loop_nest.back();

  // Tokens that ops in the loop nest, other than the herd, wait for from
  // outside the nest become dependencies of the hoisted herd, which waits for
  // them before it starts. A channel transfer behind such a token may need
  // the herd to make progress, so do not hoist then. A token the outermost
  // loop starts an iter_arg from is no such wait if the herd waits for it,
  // directly or through the iter_args that carry it down: the herd waits
  // for it before its first run either way.
  auto herdWaitsForInit = [&](Value v) {
    if (llvm::is_contained(herdOp.getAsyncDependencies(), v))
      return true;
    Value carried = v;
    for (scf::ForOp loop : llvm::reverse(for_loop_nest)) {
      auto inits = loop.getInitArgs();
      auto it = llvm::find(inits, carried);
      if (it == inits.end())
        return false;
      carried = loop.getRegionIterArgs()[std::distance(inits.begin(), it)];
    }
    return llvm::is_contained(herdOp.getAsyncDependencies(), carried);
  };
  auto usedBesidesHerd = [&](Value v, Operation *scope) {
    return llvm::any_of(v.getUsers(), [&](Operation *user) {
      if (user == outerMostLoop.getOperation() && herdWaitsForInit(v))
        return false;
      return user != herdOp && scope->isAncestor(user);
    });
  };
  SetVector<Value> usedAbove;
  getUsedValuesDefinedAbove(outerMostLoop.getRegion(), usedAbove);
  if (llvm::any_of(usedAbove, [&](Value v) {
        return isa<air::AsyncTokenType>(v.getType()) &&
               usedBesidesHerd(v, outerMostLoop) && mayWaitForChannel(v);
      }))
    return failure();
  // Only async tokens are carried through the hoisted nest; check before
  // anything is changed.
  if (llvm::any_of(outerMostLoop.getInitArgs(), [](Value v) {
        return !isa<air::AsyncTokenType>(v.getType());
      }))
    return failure();

  // Create new herd op as parent to the scf.for loop nest.
  builder.setInsertionPoint(outerMostLoop);
  auto originalHerdOperands = herdOp.getOperands().drop_front(
      herdOp.getAsyncDependencies().size() + herdOp.getNumDims());
  SmallVector<Value> herdOperands;
  SmallVector<unsigned> sparseKernelArgIndices;
  IRMapping remap;
  for (unsigned i = 0; i < originalHerdOperands.size(); i++) {
    if (originalHerdOperands[i].getParentRegion()->isAncestor(
            outerMostLoop->getParentRegion())) {
      herdOperands.push_back(originalHerdOperands[i]);
      sparseKernelArgIndices.push_back(i);
    } else
      remap.map(herdOp.getKernelArgument(i), herdOp.getKernelOperand(i));
  }
  // Loop bounds, starts and steps are copied into the herd with the pure ops
  // computing them; a run-time value they start from moves in as an operand,
  // as any value the herd body reads from outside does.
  SmallVector<Value> controlLeaves, controlOperands;
  SetVector<Operation *> controlOps;
  for (auto loop : llvm::reverse(for_loop_nest))
    for (Value v : {loop.getLowerBound(), loop.getUpperBound(), loop.getStep()})
      if (v.getParentRegion()->isAncestor(outerMostLoop->getParentRegion()))
        collectControlLeaves(v, controlLeaves, controlOps);
  for (Value v : controlLeaves)
    if (v.getParentRegion()->isAncestor(outerMostLoop->getParentRegion()))
      controlOperands.push_back(v);
  herdOperands.append(controlOperands);
  auto forRegionIterOperands = outerMostLoop.getOperands().drop_front(
      outerMostLoop.getNumControlOperands());
  auto newHerdOp = air::HerdOp::create(builder, loc, forRegionIterOperands,
                                       herdOp.getSizeOperands(), herdOperands,
                                       true, herdOp->getAttrs());
  // Tokens from outside the nest the herd waited for (the allocations of its
  // arguments, say): the hoisted herd waits for them before it starts, as its
  // first run did. They complete once, so later runs need no wait.
  for (Value dep : herdOp.getAsyncDependencies())
    if (!outerMostLoop.getRegion().isAncestor(dep.getParentRegion()))
      air::addAsyncDependencyIfNew(newHerdOp, dep);
  outerMostLoop->moveBefore(newHerdOp.getBody().front().getTerminator());
  builder.setInsertionPoint(outerMostLoop);
  for (unsigned i = 0; i < sparseKernelArgIndices.size(); i++)
    remap.map(herdOp.getKernelArgument(sparseKernelArgIndices[i]),
              newHerdOp.getKernelArgument(i));
  for (auto [i, v] : llvm::enumerate(controlOperands))
    remap.map(v,
              newHerdOp.getKernelArgument(sparseKernelArgIndices.size() + i));

  // Replace uses of tokens in for loop nest with air.wait_all located at the
  // start of air.herd body.
  for (auto val : forRegionIterOperands) {
    auto newAsyncToken =
        air::WaitAllOp::create(builder, loc, air::AsyncTokenType::get(ctx),
                               SmallVector<Value>{})
            .getAsyncToken();
    remap.map(val, newAsyncToken);
  }
  for (Operation *op : controlOps)
    builder.clone(*op, remap);

  // Splice herd block into inner-most for loop, where the herd was: after the
  // ops computing its operands.
  scf::ForOp innerMostLoop = for_loop_nest.front();
  auto &bb = innerMostLoop.getBody()->getOperations();
  auto &body = herdOp.getBody().front().getOperations();
  SmallVector<Operation *> splicedRoots;
  for (auto &o : herdOp.getBody().front().without_terminator())
    if (air::getAsyncDependenciesFromOp(&o).empty())
      splicedRoots.push_back(&o);
  bb.splice(herdOp->getIterator(), body, body.begin(), --body.end());

  // The herd body started after the herd's dependencies in the nest (an
  // air.execute computing one of its operands, say); its ops that waited for
  // nothing else wait for them now.
  for (Value dep : herdOp.getAsyncDependencies())
    if (outerMostLoop.getRegion().isAncestor(dep.getParentRegion()))
      for (Operation *o : splicedRoots)
        addAsyncDependencyIfNew(o, dep);

  // Connect spliced body ops with the inner-most loop's loop-carried token, to
  // synchronize the herd body operations with the inner-most loop's
  // loop-carried dependency.
  if (air::isAsyncOp(innerMostLoop)) {
    for (auto &bodyOp : innerMostLoop.getBody()->without_terminator()) {
      if (!air::getAsyncDependenciesFromOp(&bodyOp).empty())
        continue;
      addAsyncDependencyIfNew(&bodyOp, air::getLoopCarriedTokenFromScfOp(
                                           innerMostLoop, "argument"));
    }
    // Generate a wait_all op that collects all dangling async tokens in the
    // loop body.
    auto waitAllOp = generateWaitAllToTerminateBlock(
        *innerMostLoop.getBody(), builder, /*isBlocking*/ false);
    // Assign the wait_all token to the loop's terminator (scf.yield).
    innerMostLoop.getBody()->getTerminator()->getOpOperand(0).assign(
        waitAllOp.getAsyncToken());
  }

  builder.setInsertionPoint(herdOp);
  for (auto res : herdOp->getResults())
    remap.map(res, air::WaitAllOp::create(builder, loc,
                                          air::AsyncTokenType::get(ctx),
                                          SmallVector<Value>{})
                       .getAsyncToken());
  for (unsigned i = 0; i < herdOp.getNumDims(); i++) {
    remap.map(herdOp.getIds()[i], newHerdOp.getIds()[i]);
    remap.map(herdOp.getSize()[i], newHerdOp.getSize()[i]);
  }
  for (auto [key, val] : remap.getValueMap())
    replaceAllUsesInRegionWith(key, val, newHerdOp.getBody());

  // The loop nest may use other values from outside it. Copy the constants
  // in, pass the other values as herd operands, and make the herd wait for
  // the tokens. The original herd's own operands go away with it.
  builder.setInsertionPointToStart(&newHerdOp.getBody().front());
  SmallVector<Value, 4> constants, liveIns, operands;
  air::getUsedConstsDefinedAbove(newHerdOp.getRegion(), constants);
  air::replaceAllUsesOfConstsInRegionWithNew(constants, builder,
                                             newHerdOp.getRegion());
  air::getUsedArgsDefinedAbove(newHerdOp.getRegion(), liveIns);
  for (Value v : liveIns) {
    if (!usedBesidesHerd(v, newHerdOp))
      continue;
    if (!isa<air::AsyncTokenType>(v.getType())) {
      if (!newHerdOp.getTiedKernelArgument(v))
        operands.push_back(v);
    } else {
      air::addAsyncDependencyIfNew(newHerdOp, v);
      replaceAllUsesInRegionWith(
          v,
          air::WaitAllOp::create(builder, loc, air::AsyncTokenType::get(ctx),
                                 SmallVector<Value>{})
              .getAsyncToken(),
          newHerdOp.getRegion());
    }
  }
  newHerdOp.appendKernelOperands(operands);
  for (Value v : liveIns)
    if (BlockArgument arg = newHerdOp.getTiedKernelArgument(v))
      replaceAllUsesInRegionWith(v, arg, newHerdOp.getRegion());

  for (auto res : outerMostLoop->getResults())
    res.replaceAllUsesWith(newHerdOp.getAsyncToken());

  builder.restoreInsertionPoint(insertionCheckpoint);
  return newHerdOp;
}

// Returns true iff the op's only memory effects (recursively through nested
// regions) are `Free` effects — i.e. it does pure cleanup. Used by
// MergeAIRHerdsPattern to exclude such ops from a herd group's "live-out"
// async tokens, since downstream memref-flow-aware canonicalisation may
// drop dependency edges that point to freed memory.
//
// `air.execute` and other container ops without the MemoryEffectOpInterface
// or HasRecursiveMemoryEffects trait are opaque to MLIR's standard helpers,
// so we walk into nested regions ourselves. Ops with no interface contribute
// nothing to the tally; the walk descends into their bodies and inspects the
// leaf ops there.
//
// Returns false for ops whose body mixes `Free` with any
// `Read`/`Write`/`Allocate` (the non-Free effects are real work) and for ops
// whose effects are entirely empty (a pure compute op, not cleanup).
static bool isFreeOnlyOp(Operation *op) {
  bool sawFree = false;
  bool sawNonFree = false;
  op->walk([&](Operation *child) {
    if (mlir::hasEffect<MemoryEffects::Free>(child))
      sawFree = true;
    if (mlir::hasEffect<MemoryEffects::Read>(child) ||
        mlir::hasEffect<MemoryEffects::Write>(child) ||
        mlir::hasEffect<MemoryEffects::Allocate>(child))
      sawNonFree = true;
  });
  return sawFree && !sawNonFree;
}

// Merge all herds which are (1) sharing one common parent region and (2) using
// the same symname into one herd.
struct MergeAIRHerdsPattern : public OpRewritePattern<air::HerdOp> {
  using OpRewritePattern<air::HerdOp>::OpRewritePattern;

  MergeAIRHerdsPattern(MLIRContext *ctx) : OpRewritePattern(ctx) {}

  LogicalResult matchAndRewrite(air::HerdOp herdOp,
                                PatternRewriter &rewriter) const override {
    auto parentRegion = herdOp->getParentRegion();

    auto symName = herdOp.getSymName();
    SmallVector<air::HerdOp> herdsWithSameName;
    parentRegion->walk<WalkOrder::PreOrder, ForwardDominanceIterator<>>(
        [symName, &herdsWithSameName](air::HerdOp herd) {
          if (herd.getSymName() != symName)
            return WalkResult::skip();
          herdsWithSameName.push_back(herd);
          return WalkResult::advance();
        });
    // Pattern is only applied to the last herd with the same herd name.
    if (herdOp != herdsWithSameName.back())
      return failure();
    // Failure if there's only one herd with the same herd name.
    if (herdsWithSameName.size() == 1)
      return failure();
    // Get the innermost region that is ancestor to all herds sharing the same
    // herd name.
    Region *region = herdOp->getParentRegion();
    // Failure if not all herds with the same symname are under one single
    // region.
    if (!llvm::all_of(herdsWithSameName, [region](air::HerdOp h) {
          return h->getParentRegion() == region;
        }))
      return failure();

    // Verify that all specified herds are mergeable.
    if (!llvm::all_of(herdsWithSameName, [&herdOp](air::HerdOp h) {
          if (herdOp.getNumDims() != h.getNumDims())
            return false;
          for (unsigned i = 0; i < herdOp.getNumDims(); i++) {
            auto herdOpS = getConstantIntValue(herdOp.getSizeOperands()[i]);
            auto hS = getConstantIntValue(h.getSizeOperands()[i]);
            if (herdOpS && hS && *herdOpS != *hS)
              return false;
          }
          return true;
        }))
      return failure();

    // Single pass over the herds to collect the merged-herd inputs:
    //   * kernelOperands  — union of all kernel operands.
    //   * tokenToHerdIdx  — map from each herd's async token to its index;
    //                       used both to identify inter-herd vs external
    //                       deps and (later) to look up the predecessor
    //                       index without an O(N) scan.
    llvm::SetVector<Value> kernelOperands;
    llvm::DenseMap<Value, unsigned> tokenToHerdIdx;
    for (unsigned i = 0; i < herdsWithSameName.size(); i++) {
      auto h = herdsWithSameName[i];
      kernelOperands.insert(h.getKernelOperands().begin(),
                            h.getKernelOperands().end());
      if (h.getAsyncToken())
        tokenToHerdIdx[h.getAsyncToken()] = i;
    }

    // Classify each herd's async deps:
    //   * External deps become the merged herd's async dep list (deduped).
    //   * Inter-herd deps (a dep token is another merged herd's async
    //     token) are recorded for later barrier insertion. The walk visits
    //     herds in ForwardDominance order so any inter-herd dep target
    //     necessarily has a smaller index than the dependent herd.
    SmallVector<Value> mergedExternalDeps;
    llvm::SetVector<Value> seenDeps;
    llvm::DenseMap<unsigned, SmallVector<unsigned>> interHerdDeps;
    // The tokens an op, or an op nested in it, waits for from outside it.
    auto tokensWaitedFor = [](Operation *op) {
      SmallVector<Value> tokens;
      op->walk([&](Operation *o) {
        for (Value v : o->getOperands())
          if (isa<air::AsyncTokenType>(v.getType()) &&
              !op->isAncestor(v.getParentRegion()->getParentOp()))
            tokens.push_back(v);
      });
      return tokens;
    };
    // Each herd but the last moves to where the last is, after the ops
    // between them. An op there that waits for one of them and uses a buffer
    // or channel it uses would then run before it: do not merge then. Such
    // an op after the last herd must wait for the merged herd instead, which
    // is done (below) only for an air.execute that frees memory and nothing
    // waiting for which uses a channel: waiting for the whole merged herd
    // could otherwise deadlock (the op feeding the last herd's body, say).
    // `waitsFor`: the herds but the last that a token may wait for; nested
    // ops count, so it over-approximates for an op with regions.
    unsigned lastIdx = herdsWithSameName.size() - 1;
    Operation *lastHerd = herdsWithSameName[lastIdx];
    DenseMap<Value, llvm::SmallBitVector> waitsFor;
    auto waitedFor = [&](Operation *op) {
      llvm::SmallBitVector herds(lastIdx);
      for (Value v : tokensWaitedFor(op)) {
        auto it = waitsFor.find(v);
        if (it != waitsFor.end())
          herds |= it->second;
      }
      return herds;
    };
    // The allocation or function argument a memref is a view of; null if not
    // known (an scf.if result, say), which counts as any buffer.
    auto bufferOf = [](Value v) -> Value {
      Value root = air::resolveBufferRoot(v);
      if (auto arg = dyn_cast<BlockArgument>(root))
        return isa<FunctionOpInterface>(arg.getOwner()->getParentOp())
                   ? root
                   : Value();
      if (auto def = root.getDefiningOp<MemoryEffectOpInterface>())
        if (def.getEffectOnValue<MemoryEffects::Allocate>(root))
          return root;
      return Value();
    };
    SmallVector<DenseSet<Value>> herdBuffers(lastIdx);
    SmallVector<llvm::StringSet<>> herdChannels(lastIdx);
    for (unsigned i = 0; i < lastIdx; i++) {
      auto h = herdsWithSameName[i];
      for (Value v : h.getKernelOperands())
        if (isa<MemRefType>(v.getType()))
          herdBuffers[i].insert(bufferOf(v));
      h.walk([&](air::ChannelInterface c) {
        herdChannels[i].insert(c.getChanName());
      });
    }
    // Whether `op` uses a buffer or channel of one of `herds`.
    auto conflicts = [&](Operation *op, const llvm::SmallBitVector &herds) {
      return op
          ->walk([&](Operation *o) {
            for (unsigned i : herds.set_bits()) {
              if (auto c = dyn_cast<air::ChannelInterface>(o))
                if (herdChannels[i].contains(c.getChanName()))
                  return WalkResult::interrupt();
              for (Value v : o->getOperands()) {
                if (!isa<MemRefType>(v.getType()))
                  continue;
                Value buf = bufferOf(v);
                if (!buf || herdBuffers[i].contains(buf) ||
                    herdBuffers[i].contains(Value()))
                  return WalkResult::interrupt();
              }
            }
            return WalkResult::advance();
          })
          .wasInterrupted();
    };
    // Whether an op after `op`, waiting for it, uses a channel.
    auto feedsChannel = [&](Operation *op) {
      SmallVector<Operation *> work = {op};
      DenseSet<Operation *> seen;
      while (!work.empty()) {
        Operation *o = work.pop_back_val();
        if (!seen.insert(o).second)
          continue;
        if (o != op && o->walk([](air::ChannelInterface) {
                          return WalkResult::interrupt();
                        }).wasInterrupted())
          return true;
        for (Value r : o->getResults())
          for (Operation *user : r.getUsers()) {
            Operation *top = region->findAncestorOpInRegion(*user);
            if (!top)
              return true; // Used outside the herds' region.
            work.push_back(top);
          }
      }
      return false;
    };
    SmallVector<air::ExecuteOp> waitAfter;
    bool pastLast = false;
    for (Operation *o = herdsWithSameName.front(); o; o = o->getNextNode()) {
      if (o == lastHerd) {
        pastLast = true;
        continue;
      }
      llvm::SmallBitVector herds = waitedFor(o);
      auto it = llvm::find(herdsWithSameName, dyn_cast<air::HerdOp>(o));
      if (it != herdsWithSameName.end()) {
        herds.set(std::distance(herdsWithSameName.begin(), it));
      } else if (herds.none()) {
        continue;
      } else if (conflicts(o, herds)) {
        auto exec = dyn_cast<air::ExecuteOp>(o);
        if (!pastLast || !exec || !isFreeOnlyOp(exec) || feedsChannel(exec))
          return failure();
        waitAfter.push_back(exec);
        continue;
      }
      for (Value r : o->getResults())
        if (isa<air::AsyncTokenType>(r.getType()))
          waitsFor[r] = herds;
    }
    if (!pastLast)
      return failure(); // The herds are not in one block.

    // The herds to merge that `dep` waits for, through the ops between them
    // (a wait_all on a herd's token, say); each is ordered before the herd
    // waiting for `dep`. Through an op with regions, which of its nested
    // tokens its result waits for is not known: the herds it may wait for
    // are returned in `unsure`.
    auto herdsReached = [&](Value dep, llvm::SmallBitVector &unsure) {
      SmallVector<unsigned> found;
      SmallVector<Value> work = {dep};
      DenseSet<Value> seen;
      while (!work.empty()) {
        Value v = work.pop_back_val();
        if (!seen.insert(v).second)
          continue;
        auto it = tokenToHerdIdx.find(v);
        if (it != tokenToHerdIdx.end()) {
          found.push_back(it->second);
          continue;
        }
        Operation *def = v.getDefiningOp();
        if (!def || def->getParentRegion() != region)
          continue;
        auto wf = waitsFor.find(v);
        if (wf == waitsFor.end() || wf->second.none())
          continue;
        auto asyncOp = dyn_cast<air::AsyncOpInterface>(def);
        // An air.execute or a hierarchy op waits for its dependencies only.
        if (!asyncOp || (def->getNumRegions() &&
                         !isa<air::ExecuteOp, air::HierarchyInterface>(def))) {
          unsure |= wf->second;
          continue;
        }
        llvm::append_range(work, asyncOp.getAsyncDependencies());
      }
      return found;
    };
    // `before[i]`: the herds herd i is ordered after, directly or through
    // the herds it waits for. A herd that may wait for another through an op
    // with regions needs no barrier for it when it is ordered after it
    // anyway; otherwise do not merge.
    SmallVector<llvm::SmallBitVector> before(
        herdsWithSameName.size(),
        llvm::SmallBitVector(herdsWithSameName.size()));
    for (unsigned i = 0; i < herdsWithSameName.size(); i++) {
      llvm::SmallBitVector unsure(lastIdx);
      for (auto dep : herdsWithSameName[i].getAsyncDependencies()) {
        auto it = tokenToHerdIdx.find(dep);
        if (it != tokenToHerdIdx.end()) {
          interHerdDeps[i].push_back(it->second);
          continue;
        }
        llvm::append_range(interHerdDeps[i], herdsReached(dep, unsure));
        if (seenDeps.insert(dep))
          mergedExternalDeps.push_back(dep);
      }
      for (unsigned j : interHerdDeps[i]) {
        before[i].set(j);
        before[i] |= before[j];
      }
      for (unsigned j : unsure.set_bits())
        if (!before[i].test(j))
          return failure();
    }

    // The merged herd starts after the dependencies it keeps, before any
    // body runs. A dependency of a later herd (an L2 put loop feeding an
    // earlier herd, say) would then delay the earlier bodies too, which may
    // be what it waits for. So a dependency is kept only if a herd waiting
    // for it uses one of its buffers or channels or takes a value it
    // computes, or one of the ops it waits for does (up to another kept
    // dependency or a herd to merge), or it waits for something outside the
    // herds' region; one kept may then not move data through a channel of a
    // herd that did not wait for it. The others only carry order to the
    // herds' consumers after the last herd, which wait for them instead.
    unsigned numHerds = herdsWithSameName.size();
    SmallVector<DenseSet<Value>> buffersOf(numHerds);
    SmallVector<llvm::StringSet<>> channelsOf(numHerds);
    for (unsigned i = 0; i < numHerds; i++) {
      air::HerdOp h = herdsWithSameName[i];
      for (Value v : h.getKernelOperands())
        if (isa<MemRefType>(v.getType()))
          buffersOf[i].insert(bufferOf(v));
      h.walk([&](air::ChannelInterface c) {
        channelsOf[i].insert(c.getChanName());
      });
    }
    // Whether `op` uses a buffer of a herd in `herds`, or a channel of one
    // in `herds` (`channelsOnly`: only channels count).
    auto usesResourceOf = [&](Operation *op, const llvm::SmallBitVector &herds,
                              bool channelsOnly) {
      return op
          ->walk([&](Operation *o) {
            for (unsigned i : herds.set_bits()) {
              if (auto c = dyn_cast<air::ChannelInterface>(o))
                if (channelsOf[i].contains(c.getChanName()))
                  return WalkResult::interrupt();
              if (channelsOnly)
                continue;
              for (Value v : o->getOperands()) {
                if (!isa<MemRefType>(v.getType()))
                  continue;
                Value buf = bufferOf(v);
                if (!buf || buffersOf[i].contains(buf) ||
                    buffersOf[i].contains(Value()))
                  return WalkResult::interrupt();
              }
            }
            return WalkResult::advance();
          })
          .wasInterrupted();
    };
    // Whether a herd in `herds` takes a value `op` computes (an
    // air.execute's index, say) as an operand: the token orders its use.
    auto feedsHerd = [&](Operation *op, const llvm::SmallBitVector &herds) {
      for (Value r : op->getResults())
        if (!isa<air::AsyncTokenType>(r.getType()))
          for (Operation *user : r.getUsers())
            for (unsigned i : herds.set_bits())
              if (user == herdsWithSameName[i].getOperation())
                return true;
      return false;
    };
    llvm::DenseMap<Value, llvm::SmallBitVector> waiters;
    for (unsigned i = 0; i < numHerds; i++)
      for (Value dep : herdsWithSameName[i].getAsyncDependencies())
        if (!tokenToHerdIdx.count(dep))
          waiters.try_emplace(dep, llvm::SmallBitVector(numHerds))
              .first->second.set(i);
    auto needed = [&](Operation *op, const llvm::SmallBitVector &herds) {
      return usesResourceOf(op, herds, /*channelsOnly=*/false) ||
             feedsHerd(op, herds);
    };
    DenseSet<Value> kept;
    for (Value dep : mergedExternalDeps) {
      Operation *def = dep.getDefiningOp();
      if (!def || def->getParentRegion() != region || needed(def, waiters[dep]))
        kept.insert(dep);
    }
    // The ops `dep` waits for in the herds' region, itself included, up to
    // the kept dependencies and the herds to merge; `unresolved` if it
    // waits for a token from outside the region (a loop's iter_arg, say),
    // whose ops are not known.
    auto opsBehind = [&](Value dep, bool &unresolved) {
      SmallVector<Operation *> ops;
      SmallVector<Value> work = {dep};
      DenseSet<Value> seen;
      while (!work.empty()) {
        Value v = work.pop_back_val();
        if (!seen.insert(v).second || tokenToHerdIdx.count(v) ||
            (v != dep && kept.contains(v)))
          continue;
        Operation *def = v.getDefiningOp();
        if (!def || def->getParentRegion() != region) {
          unresolved = true;
          continue;
        }
        ops.push_back(def);
        llvm::append_range(work, tokensWaitedFor(def));
      }
      return ops;
    };
    SmallVector<Value> moved;
    for (Value dep : mergedExternalDeps) {
      bool unresolved = false;
      SmallVector<Operation *> behind = opsBehind(dep, unresolved);
      if (!kept.contains(dep) &&
          (unresolved || llvm::any_of(behind, [&](Operation *o) {
             return needed(o, waiters[dep]);
           })))
        kept.insert(dep);
      if (!kept.contains(dep)) {
        // Wait_alls on the herds only order them, which the merged body
        // does.
        if (!llvm::all_of(behind, llvm::IsaPred<air::WaitAllOp>))
          moved.push_back(dep);
        continue;
      }
      llvm::SmallBitVector others = waiters[dep];
      others.flip();
      if (llvm::any_of(behind, [&](Operation *o) {
            return usesResourceOf(o, others, /*channelsOnly=*/true);
          }))
        return failure();
    }
    // The consumers of the herds waiting for a moved dependency, after the
    // last herd: they wait for it instead of the merged herd doing so.
    SmallVector<std::pair<air::AsyncOpInterface, Value>> waitMoved;
    for (Value dep : moved) {
      SmallVector<Value> work;
      for (unsigned i : waiters[dep].set_bits())
        if (Value t = herdsWithSameName[i].getAsyncToken())
          work.push_back(t);
      DenseSet<Operation *> seen;
      while (!work.empty()) {
        Value v = work.pop_back_val();
        for (Operation *user : v.getUsers()) {
          Operation *top = region->findAncestorOpInRegion(*user);
          if (!top)
            return failure(); // Used outside the herds' region.
          if (!seen.insert(top).second)
            continue;
          if (lastHerd->isBeforeInBlock(top)) {
            auto async = dyn_cast<air::AsyncOpInterface>(top);
            if (!async || (top->getNumRegions() &&
                           !isa<air::ExecuteOp, air::HierarchyInterface>(top)))
              return failure(); // No dependency list to add it to.
            waitMoved.push_back({async, dep});
          }
          for (Value r : top->getResults())
            if (isa<air::AsyncTokenType>(r.getType()))
              work.push_back(r);
        }
      }
    }
    llvm::erase_if(mergedExternalDeps,
                   [&](Value dep) { return !kept.contains(dep); });
    for (auto &moved : waitMoved) {
      air::AsyncOpInterface op = moved.first;
      Value dep = moved.second;
      if (!llvm::is_contained(op.getAsyncDependencies(), dep))
        rewriter.modifyOpInPlace(op, [&] { op.addAsyncDependency(dep); });
    }

    rewriter.setInsertionPointAfter(herdsWithSameName.back());
    auto newMergedHerd = air::HerdOp::create(
        rewriter, herdOp->getLoc(), mergedExternalDeps,
        herdOp.getSizeOperands(), kernelOperands.takeVector(),
        (bool)herdOp.getAsyncToken(), herdOp->getAttrs());
    rewriter.setInsertionPointToStart(&newMergedHerd.getBody().front());
    IRMapping remap;

    // Clone ops from each herd into the merged body, tracking the last
    // async token produced by each herd's group for inter-herd barriers.
    SmallVector<Value> lastAsyncTokenPerHerd(herdsWithSameName.size());
    for (unsigned herdIdx = 0; herdIdx < herdsWithSameName.size(); herdIdx++) {
      auto h = herdsWithSameName[herdIdx];
      // Update "link_with" attr
      if (h.getLinkWith())
        newMergedHerd.setLinkWith(h.getLinkWith());
      // Remap kernel arguments
      for (unsigned i = 0; i < h.getNumDims() * 2; i++)
        remap.map(h.getBody().getArgument(i),
                  newMergedHerd.getBody().getArgument(i));
      for (unsigned i = 0; i < h.getNumKernelOperands(); i++)
        remap.map(h.getKernelArgument(i),
                  newMergedHerd.getTiedKernelArgument(
                      h.getTiedKernelOperand(h.getKernelArgument(i))));

      // If this herd depends on a predecessor herd, insert a wait_all
      // barrier that collects the predecessor's last async tokens.
      Value barrierToken;
      if (interHerdDeps.count(herdIdx)) {
        llvm::SetVector<Value> barrierDeps;
        for (unsigned predIdx : interHerdDeps[herdIdx]) {
          if (lastAsyncTokenPerHerd[predIdx])
            barrierDeps.insert(lastAsyncTokenPerHerd[predIdx]);
        }
        if (!barrierDeps.empty()) {
          auto barrierWaitAll = xilinx::air::WaitAllOp::create(
              rewriter, h->getLoc(), air::AsyncTokenType::get(h->getContext()),
              barrierDeps.getArrayRef());
          barrierToken = barrierWaitAll.getAsyncToken();
        }
      }

      // Clone ops, injecting the barrier dependency where needed.
      // addAsyncDependencyIfNew dispatches over AsyncOpInterface, scf.for,
      // scf.parallel and affine.if — covering all op shapes that may appear
      // at the top of a herd body.
      SmallVector<Operation *> clonedOps;
      for (auto &o : h.getBody().front().without_terminator()) {
        auto *cloned = rewriter.clone(o, remap);
        if (barrierToken)
          air::addAsyncDependencyIfNew(cloned, barrierToken);
        clonedOps.push_back(cloned);
      }

      // Compute this group's live-out async tokens — tokens produced by
      // cloned ops that no other op in the group consumes. A single
      // overwriting `lastToken` would miss parallel fan-out at the end of
      // a herd body (e.g. two independent channel.puts), causing the next
      // herd's barrier to wait on only one branch.
      //
      // Skip dealloc executes: their tokens reference freed memory, and
      // downstream memref-flow-aware canonicalisation may drop dependency
      // edges to ops that access different memory, weakening the barrier.
      llvm::SmallPtrSet<Operation *, 16> clonedSet(clonedOps.begin(),
                                                   clonedOps.end());
      SmallVector<Value> liveOuts;
      for (Operation *cloned : clonedOps) {
        // Skip ops whose only memory effect is `Free` — their tokens
        // reference freed memory and downstream canonicalisation may drop
        // edges to ops accessing different memory. Generalises over a bare
        // `memref.dealloc` and any container that wraps one (air.execute,
        // scf.for, etc.).
        if (isFreeOnlyOp(cloned))
          continue;
        Value tok = air::getAsyncTokenFromOp(cloned);
        if (!tok)
          continue;
        // A user nested inside another cloned top-level op (e.g. inside an
        // scf.for body) still counts as in-group: walk up to the top-level
        // ancestor to test membership. Free-only users are ignored — if a
        // real-work token's only consumer is a dealloc-only op, the
        // real-work token is still a live-out (the dealloc consumer is
        // skipped above and its "freed memory" token shouldn't anchor the
        // group's completion signal either).
        bool hasInGroupUser = llvm::any_of(tok.getUsers(), [&](Operation *u) {
          Operation *top = u;
          while (top && !clonedSet.contains(top))
            top = top->getParentOp();
          return top != nullptr && !isFreeOnlyOp(top);
        });
        if (!hasInGroupUser)
          liveOuts.push_back(tok);
      }

      Value lastToken;
      if (liveOuts.size() == 1) {
        lastToken = liveOuts.front();
      } else if (liveOuts.size() > 1) {
        auto joinWaitAll = xilinx::air::WaitAllOp::create(
            rewriter, clonedOps.back()->getLoc(),
            air::AsyncTokenType::get(rewriter.getContext()), liveOuts);
        lastToken = joinWaitAll.getAsyncToken();
      }
      lastAsyncTokenPerHerd[herdIdx] = lastToken;
    }

    // An op that waits for the last herd waits for the merged herd already.
    if (newMergedHerd.getAsyncToken())
      for (air::ExecuteOp exec : waitAfter)
        if (!llvm::is_contained(exec.getAsyncDependencies(),
                                herdsWithSameName.back().getAsyncToken()))
          rewriter.modifyOpInPlace(exec, [&] {
            exec.addAsyncDependency(newMergedHerd.getAsyncToken());
          });

    // Erase the original herds and replace their async tokens. Each herd but
    // the last becomes a wait_all on its own dependencies, which are outside
    // the merged herd and need no remapping. `remap` must not be used: its
    // keys include values of the erased herd bodies, and an op created at the
    // address of one of them would be mapped into the merged herd. For the
    // same reason each herd gets a mapping of its own: the replacement maps
    // the erased herd's token.
    for (auto it = herdsWithSameName.begin(); it != herdsWithSameName.end();
         it++) {
      if (!it->getAsyncToken()) {
        rewriter.eraseOp(*it);
        continue;
      }
      rewriter.setInsertionPoint(*it);
      if (it == herdsWithSameName.end() - 1) {
        rewriter.replaceOp(*it, newMergedHerd.getAsyncToken());
        continue;
      }
      IRMapping noRemap;
      auto newWaitAll = air::replaceAsyncOpWithWaitAll(rewriter, noRemap, *it);
      rewriter.replaceOp(*it, newWaitAll.getAsyncToken());
    }

    return success();
  }

private:
};

struct HoistAIRHerdsToSharedRegionPattern
    : public OpRewritePattern<air::HerdOp> {
  using OpRewritePattern<air::HerdOp>::OpRewritePattern;

  HoistAIRHerdsToSharedRegionPattern(MLIRContext *ctx)
      : OpRewritePattern(ctx) {}

  LogicalResult matchAndRewrite(air::HerdOp herdOp,
                                PatternRewriter &rewriter) const override {
    // The herds of one name anywhere in the herd's segment (or other
    // isolated-from-above parent), not only next to it: a herd in a loop
    // nested deeper than its siblings is found from either. When those share
    // no region to hoist to (herds of the name in sibling loops), the herds
    // of the name in the herd's own region.
    auto *isolated = herdOp->getParentWithTrait<OpTrait::IsIsolatedFromAbove>();
    SmallVector<Operation *> herdsWithSameName;
    for (Region &r : isolated->getRegions())
      collectHerdsNamed(r, herdOp.getSymName(), herdsWithSameName);
    Region *region = hoistRegion(herdsWithSameName);
    if (!region) {
      herdsWithSameName.clear();
      collectHerdsNamed(*herdOp->getParentRegion(), herdOp.getSymName(),
                        herdsWithSameName);
      region = hoistRegion(herdsWithSameName);
      if (!region)
        return failure();
    }
    if (herdOp != herdsWithSameName.back())
      return failure(); // Apply pattern at the last herd

    // If only one herd uses the same symname, then hoist it all the way to the
    // body of any parent op with trait "IsolatedFromAbove".
    if (herdsWithSameName.size() == 1)
      while (region->getParentOp() &&
             !region->getParentOp()
                  ->mightHaveTrait<OpTrait::IsIsolatedFromAbove>())
        region = region->getParentRegion();

    // Hoist herds to the shared parent region
    SmallVector<Operation *> processed, unprocessed;
    for (auto h : herdsWithSameName) {
      auto newHerd = hoistAIRHerdInForImpl(dyn_cast_if_present<air::HerdOp>(h),
                                           region, rewriter);
      if (succeeded(newHerd)) {
        rewriter.eraseOp(h);
        processed.push_back(*newHerd);
        continue;
      }
      unprocessed.push_back(h);
    }
    if (processed.empty())
      return failure();
    processed.insert(processed.end(), unprocessed.begin(), unprocessed.end());
    return success();
  }

private:
  // The herds named `symName` in `root`, in order.
  static void collectHerdsNamed(Region &root, std::optional<StringRef> symName,
                                SmallVector<Operation *> &herds) {
    root.walk<WalkOrder::PreOrder, ForwardDominanceIterator<>>(
        [&](air::HerdOp herd) {
          if (herd.getSymName() != symName)
            return WalkResult::skip();
          herds.push_back(herd.getOperation());
          return WalkResult::advance();
        });
  }

  // The innermost region holding all of `herds`, if one of them is directly
  // in it; else null (hoisting would break the IR).
  static Region *hoistRegion(SmallVector<Operation *> herds) {
    if (herds.empty())
      return nullptr;
    Region *region = air::findCommonRegionContainingAllAncestors(
        herds,
        herds.front()->getParentWithTrait<OpTrait::IsIsolatedFromAbove>());
    if (!region || llvm::none_of(herds, [region](Operation *h) {
          return h->getParentRegion() == region;
        }))
      return nullptr;
    return region;
  }
};

struct ConstructPingPongDependencyPattern
    : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp for_op,
                                PatternRewriter &rewriter) const override {

    // Check if the loop has been unrolled by factor 2
    if (!for_op->hasAttr("unroll"))
      return failure();
    uint64_t unroll_factor =
        for_op->getAttrOfType<IntegerAttr>("unroll").getInt();
    if (unroll_factor != 2)
      return failure();

    // Find ping and pong allocs and deallocs
    SmallVector<Operation *> alloc_execs;
    for (auto ia : for_op.getInitArgs()) {
      pushToAllocExecsIfHoistedFromLoop(ia, alloc_execs);
    }
    if (!alloc_execs.size())
      return failure();

    SmallVector<Operation *> dealloc_execs;
    for (auto alloc_exec : alloc_execs) {
      for (auto user : alloc_exec->getResult(1).getUsers()) {
        if (isa<memref::DeallocOp>(user) &&
            isa<air::ExecuteOp>(user->getParentOp())) {
          dealloc_execs.push_back(user->getParentOp());
        }
      }
    }

    // Find producer and consumer ops that use ping and pong buffers
    SmallVector<std::pair<SmallVector<Operation *>, SmallVector<Operation *>>>
        all_buffers_user_ops;
    for (auto alloc_exec : alloc_execs) {
      auto buffer_memref = alloc_exec->getResult(1);
      SmallVector<Operation *> producer_ops;
      SmallVector<Operation *> consumer_ops;
      SmallVector<Operation *> candidate_ops;
      for_op.getBody()->walk([&](Operation *child_op) {
        for (auto operand : child_op->getOperands()) {
          if (operand == buffer_memref) {
            push_back_if_unique<Operation *>(candidate_ops, child_op);
          }
        }
      });
      // Check if producer or consumer
      for (auto candidate_op : candidate_ops) {
        if (checkOpOperandReadOrWrite(buffer_memref, candidate_op) == 'w') {
          if (auto candidate_for_op =
                  getOutermostForOpInForOpNest(candidate_op, for_op)) {
            push_back_if_unique<Operation *>(producer_ops,
                                             candidate_for_op.getOperation());
          } else if (auto candidate_parallel_op =
                         getOutermostParallelOpInForOpNest(candidate_op,
                                                           for_op)) {
            push_back_if_unique<Operation *>(
                producer_ops, candidate_parallel_op.getOperation());
          } else if (isa<air::ExecuteOp>(candidate_op->getParentOp())) {
            push_back_if_unique<Operation *>(producer_ops,
                                             candidate_op->getParentOp());
          } else if (isa<affine::AffineIfOp>(candidate_op->getParentOp())) {
            push_back_if_unique<Operation *>(producer_ops, candidate_op);
          } else if (isa<air::AsyncOpInterface>(candidate_op)) {
            push_back_if_unique<Operation *>(producer_ops, candidate_op);
          } else {
            push_back_if_unique<Operation *>(producer_ops, candidate_op);
          }
        } else if (checkOpOperandReadOrWrite(buffer_memref, candidate_op) ==
                   'r') {
          if (auto candidate_for_op =
                  getOutermostForOpInForOpNest(candidate_op, for_op)) {
            push_back_if_unique<Operation *>(consumer_ops,
                                             candidate_for_op.getOperation());
          } else if (auto candidate_parallel_op =
                         getOutermostParallelOpInForOpNest(candidate_op,
                                                           for_op)) {
            push_back_if_unique<Operation *>(
                consumer_ops, candidate_parallel_op.getOperation());
          } else if (isa<air::ExecuteOp>(candidate_op->getParentOp())) {
            push_back_if_unique<Operation *>(consumer_ops,
                                             candidate_op->getParentOp());
          } else if (isa<affine::AffineIfOp>(candidate_op->getParentOp())) {
            push_back_if_unique<Operation *>(consumer_ops, candidate_op);
          } else if (isa<air::AsyncOpInterface>(candidate_op)) {
            push_back_if_unique<Operation *>(consumer_ops, candidate_op);
          } else
            push_back_if_unique<Operation *>(consumer_ops, candidate_op);
        }
      }
      std::pair<SmallVector<Operation *>, SmallVector<Operation *>> vec_pair =
          std::make_pair(producer_ops, consumer_ops);
      all_buffers_user_ops.push_back(vec_pair);
    }

    // Annotate ping and pong
    annotatePingPong(rewriter, alloc_execs);
    annotatePingPong(rewriter, dealloc_execs);
    for (auto pair : all_buffers_user_ops) {
      annotatePingPong(rewriter, pair.first, "producer");
      annotatePingPong(rewriter, pair.second, "consumer");
    }

    // Construct essential dep edges

    // Part 1: alloc to for

    auto alloc_ping_exec = dyn_cast_if_present<air::ExecuteOp>(alloc_execs[0]);
    auto alloc_pong_exec = dyn_cast_if_present<air::ExecuteOp>(alloc_execs[1]);
    auto alloc_ping_token = alloc_ping_exec.getAsyncToken();
    auto alloc_pong_token = alloc_pong_exec.getAsyncToken();
    air::WaitAllOp ping_pong_token_wait = air::WaitAllOp::create(
        rewriter, rewriter.getUnknownLoc(),
        air::AsyncTokenType::get(rewriter.getContext()),
        SmallVector<Value>{alloc_ping_token, alloc_pong_token});
    SmallVector<Value> upstream_tokens = alloc_pong_exec.getAsyncDependencies();
    clearAsyncDependenciesOfAsyncOp(alloc_ping_exec);
    for (auto t : upstream_tokens) {
      alloc_ping_exec.addAsyncDependency(t);
    }
    alloc_ping_exec->moveBefore(alloc_pong_exec);

    SmallVector<Value, 1> iter_operands = {
        alloc_ping_token, alloc_pong_token,
        ping_pong_token_wait.getAsyncToken(),
        ping_pong_token_wait.getAsyncToken()};
    scf::ForOp new_loop_op =
        replaceForLoopAndAddIterArgs(rewriter, for_op, iter_operands);
    for_op.getResult(0).replaceAllUsesWith(new_loop_op.getResult(1));

    // Collect ping/pong producer/consumer fronts and backs for ping pong
    // dependency edge connection
    SmallVector<Operation *> ping_producer_fronts;
    SmallVector<Operation *> ping_producer_backs;
    SmallVector<Operation *> ping_consumer_fronts;
    SmallVector<Operation *> ping_consumer_backs;
    SmallVector<Operation *> pong_producer_fronts;
    SmallVector<Operation *> pong_producer_backs;
    SmallVector<Operation *> pong_consumer_fronts;
    SmallVector<Operation *> pong_consumer_backs;

    // Classify a single op by its ping_pong / async_front / async_back /
    // producer / consumer annotations into the appropriate bucket. Shared
    // between the inner-scf.for branch and the general branch below to keep
    // the two paths in lockstep — any future bucket / attr change is made
    // exactly once.
    auto classifyOp = [&](Operation *op) {
      if (!op->hasAttr("ping_pong") && !op->hasAttr("unrolled_iteration"))
        return;
      auto ping_pong_id =
          op->hasAttr("ping_pong")
              ? (op->getAttrOfType<IntegerAttr>("ping_pong").getUInt())
              : (op->getAttrOfType<IntegerAttr>("unrolled_iteration").getInt());
      if (op->hasAttr("async_front") && ping_pong_id == 0)
        ping_producer_fronts.push_back(op);
      else if (op->hasAttr("async_front") && ping_pong_id == 1)
        pong_producer_fronts.push_back(op);
      else if (op->hasAttr("async_back") && ping_pong_id == 0)
        ping_consumer_backs.push_back(op);
      else if (op->hasAttr("async_back") && ping_pong_id == 1)
        pong_consumer_backs.push_back(op);
      if (op->hasAttr("producer") && ping_pong_id == 0)
        ping_producer_backs.push_back(op);
      if (op->hasAttr("producer") && ping_pong_id == 1)
        pong_producer_backs.push_back(op);
      if (op->hasAttr("consumer") && ping_pong_id == 0)
        ping_consumer_fronts.push_back(op);
      if (op->hasAttr("consumer") && ping_pong_id == 1)
        pong_consumer_fronts.push_back(op);
    };

    // Walk new_loop_op's body, but do NOT descend into nested scf.for ops:
    // the greedy rewriter may have already pp-transformed an inner scf.for,
    // in which case its body carries the inner loop's own ping_pong /
    // producer / consumer / async_front / async_back annotations. Picking
    // those up here would wire an outer-scope sink to an inner-region SSA
    // value, producing "operand #0 does not dominate this use". The inner
    // scf.for op itself is still classified — it may legitimately be a
    // producer / consumer of the outer-level buffer — we only prune its
    // body. Pre-order is required: WalkResult::skip prunes regions not yet
    // visited, so under post-order the body has already been walked by the
    // time the parent's callback fires.
    new_loop_op.getBody()->walk<WalkOrder::PreOrder>(
        [&](Operation *op) -> WalkResult {
          classifyOp(op);
          // Block::walk starts inside the body, so new_loop_op itself is
          // never visited — every scf.for we see here is a nested one.
          if (isa<scf::ForOp>(op))
            return WalkResult::skip();
          return WalkResult::advance();
        });

    // Part 2: Connect producers
    for (auto sink : ping_producer_fronts) {
      // "Ping" producers
      addAsyncDependencyIfNew(sink, new_loop_op.getRegionIterArgs()[0]);
      addAsyncDependencyIfNew(sink, new_loop_op.getRegionIterArgs()[3]);
    }
    for (auto sink : pong_producer_fronts) {
      // "Pong" producers
      addAsyncDependencyIfNew(sink, new_loop_op.getRegionIterArgs()[1]);
      for (auto source : ping_producer_backs) {
        Value token = getTokenFromOutermostParentAffineIfOp(source);
        addAsyncDependencyIfNew(sink, token);
      }
    }

    // Part 3: Connect consumers
    for (auto sink : ping_consumer_fronts) {
      // "Ping" consumers
      addAsyncDependencyIfNew(sink, new_loop_op.getRegionIterArgs()[2]);
    }
    for (auto sink : pong_consumer_fronts) {
      // "Pong" consumers
      for (auto source : ping_consumer_backs) {
        Value token = getTokenFromOutermostParentAffineIfOp(source);
        addAsyncDependencyIfNew(sink, token);
      }
    }

    // Part 4: Connect yield
    // Note: currently only supports producer and consumer dep graphs with
    // single back.
    // Insert new ops BEFORE the yield terminator (not after).
    auto *yieldTerm = new_loop_op.getBody()->getTerminator();
    if (yieldTerm)
      rewriter.setInsertionPoint(yieldTerm);
    else
      rewriter.setInsertionPointToEnd(new_loop_op.getBody());
    SmallVector<Value, 1> yield_operands = {
        getJointTokenFromOps(rewriter, ping_consumer_backs),
        getJointTokenFromOps(rewriter, pong_consumer_backs),
        getJointTokenFromOps(rewriter, pong_consumer_backs),
        getJointTokenFromOps(rewriter, pong_producer_backs)};
    for (unsigned i = 0; i < yield_operands.size(); i++) {
      if (!yield_operands[i]) {
        // Create a placeholder wait_all if yield operand is null (e.g.,
        // when consumer/producer backs are empty after isolation).
        yield_operands[i] = air::WaitAllOp::create(
                                rewriter, new_loop_op.getLoc(),
                                air::AsyncTokenType::get(rewriter.getContext()),
                                SmallVector<Value>{})
                                .getAsyncToken();
      }
    }
    // Erase any existing yield and create a new one with the correct operands.
    auto *bodyBlock = new_loop_op.getBody();
    if (!bodyBlock->empty() &&
        bodyBlock->back().hasTrait<OpTrait::IsTerminator>())
      rewriter.eraseOp(&bodyBlock->back());
    scf::YieldOp::create(rewriter, new_loop_op.getLoc(), yield_operands);

    for_op.erase();

    return success();
  }

private:
  void annotatePingPong(OpBuilder builder, SmallVector<Operation *> ops,
                        std::string flag = "") const {
    uint64_t unroll_iter = 0;
    for (auto op : ops) {
      bool hit = false;
      if (op->hasAttr("unrolled_iteration")) {
        hit = true;
        unroll_iter =
            op->getAttrOfType<IntegerAttr>("unrolled_iteration").getInt();
      }
      // If op is in region of an unrolled affine if
      else if (isa<affine::AffineIfOp>(op->getParentOp())) {
        Operation *parent = op->getParentOp();
        while (isa<affine::AffineIfOp>(parent)) {
          if (parent->hasAttr("unrolled_iteration")) {
            unroll_iter =
                parent->getAttrOfType<IntegerAttr>("unrolled_iteration")
                    .getInt();
            hit = true;
          }
          parent = parent->getParentOp();
        }
      }

      if (hit) {
        op->setAttr("ping_pong", builder.getUI32IntegerAttr(unroll_iter));
        op->removeAttr("unrolled_iteration");
        if (flag != "") {
          op->setAttr(flag, builder.getUI32IntegerAttr(unroll_iter));
        }
      }
    }
  }

  scf::ForOp
  replaceForLoopAndAddIterArgs(OpBuilder &builder, scf::ForOp loop_op,
                               SmallVector<Value, 1> iter_operands) const {

    builder.setInsertionPoint(loop_op);
    scf::ForOp new_loop_op = scf::ForOp::create(
        builder, loop_op.getLoc(), loop_op.getLowerBound(),
        loop_op.getUpperBound(), loop_op.getStep(), iter_operands);

    // LLVM 23: ForOp::create may not auto-insert a yield. Ensure one
    // exists before splicing so ops get inserted before it.
    if (new_loop_op.getBody()->empty() ||
        !new_loop_op.getBody()->back().hasTrait<OpTrait::IsTerminator>()) {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToEnd(new_loop_op.getBody());
      scf::YieldOp::create(builder, new_loop_op.getLoc(),
                           ValueRange(new_loop_op.getRegionIterArgs()));
    }

    // Copy all attributes from old loop (sym_name, unroll, etc.)
    for (auto attr : loop_op->getAttrs())
      new_loop_op->setAttr(attr.getName(), attr.getValue());

    // Splice the operations inside loop op
    auto &bb = new_loop_op.getBody()->getOperations();
    auto &body = loop_op.getBody()->getOperations();
    bb.splice(bb.begin(), body, body.begin(), --body.end());

    auto iv = loop_op.getInductionVar();
    iv.replaceAllUsesWith(new_loop_op.getInductionVar());
    builder.setInsertionPointToStart(new_loop_op.getBody());

    for (unsigned i = 0; i < loop_op.getRegionIterArgs().size(); i++) {
      loop_op.getRegionIterArgs()[i].replaceAllUsesWith(
          new_loop_op.getRegionIterArgs()[i]);
    }

    return new_loop_op;
  }

  Value getTokenFromOutermostParentAffineIfOp(Operation *op) const {
    Value token = nullptr;
    Operation *parent = op->getParentOp();
    if (isa<affine::AffineIfOp>(parent)) {
      while (isa<affine::AffineIfOp>(parent)) {
        token = getAsyncTokenFromValues(parent->getResults());
        parent = parent->getParentOp();
      }
      return token;
    } else if (auto async_op = dyn_cast_if_present<air::AsyncOpInterface>(op)) {
      return async_op.getAsyncToken();
    } else if (auto for_op = dyn_cast_if_present<scf::ForOp>(op)) {
      token = getAsyncTokenFromValues(for_op->getResults());
      return token;
    } else if (auto parallel_op = dyn_cast_if_present<scf::ParallelOp>(op)) {
      token = getAsyncTokenFromValues(parallel_op->getResults());
      return token;
    } else
      return nullptr;
  }

  Value getAsyncTokenFromValues(SmallVector<Value> vec) const {
    for (auto v : vec) {
      if (llvm::isa<air::AsyncTokenType>(v.getType())) {
        return v;
      }
    }
    return nullptr;
  }

  Value getJointTokenFromOps(OpBuilder builder,
                             SmallVector<Operation *> vec) const {
    Value token = nullptr;
    if (vec.size() > 1) {
      SmallVector<Value> wa_operands;
      for (auto op : vec) {
        token = getTokenFromOutermostParentAffineIfOp(op);
        push_back_if_unique<Value>(wa_operands, token);
      }
      auto wa = air::WaitAllOp::create(
          builder, builder.getUnknownLoc(),
          air::AsyncTokenType::get(builder.getContext()), wa_operands);
      token = wa.getAsyncToken();
    } else if (vec.size() == 1) {
      token = getTokenFromOutermostParentAffineIfOp(vec[0]);
    }
    return token;
  }

  scf::ForOp getOutermostForOpInForOpNest(Operation *op,
                                          scf::ForOp ancestor_for) const {
    if (!ancestor_for->isProperAncestor(op)) {
      return scf::ForOp();
    }
    if (op->getParentOfType<scf::ForOp>() == ancestor_for) {
      return scf::ForOp();
    }
    Operation *parent = op->getParentOp();
    scf::ForOp output = nullptr;
    while (parent != ancestor_for.getOperation()) {
      if (auto parent_for = dyn_cast_if_present<scf::ForOp>(parent)) {
        output = parent_for;
      }
      parent = parent->getParentOp();
    }
    return output;
  }

  scf::ParallelOp
  getOutermostParallelOpInForOpNest(Operation *op,
                                    scf::ForOp ancestor_for) const {
    if (!ancestor_for->isProperAncestor(op)) {
      return scf::ParallelOp();
    }
    Operation *parent = op->getParentOp();
    scf::ParallelOp output = nullptr;
    while (parent != ancestor_for.getOperation()) {
      if (auto parent_parallel = dyn_cast_if_present<scf::ParallelOp>(parent)) {
        output = parent_parallel;
      }
      parent = parent->getParentOp();
    }
    return output;
  }

  // Recursively trace dependency of scf.for's iter args, and search for hoisted
  // allocs
  void pushToAllocExecsIfHoistedFromLoop(
      Value v, SmallVector<Operation *> &alloc_execs) const {
    if (auto exec = v.getDefiningOp<air::ExecuteOp>()) {
      if (exec->hasAttr("unrolled_iteration") && exec->getNumResults() == 2 &&
          llvm::isa<MemRefType>(exec->getResult(1).getType())) {
        alloc_execs.push_back(exec.getOperation());
        for (auto dep : exec.getAsyncDependencies()) {
          pushToAllocExecsIfHoistedFromLoop(dep, alloc_execs);
        }
      }
    }
  }
};

struct HoistOpsNotUsingPingPongPattern : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp for_op,
                                PatternRewriter &rewriter) const override {

    // Check if the loop has already been processed
    if (for_op->hasAttr("isolated"))
      return failure();

    // Check if the loop has been unrolled by factor 2
    if (!for_op->hasAttr("unroll"))
      return failure();
    uint64_t unroll_factor =
        for_op->getAttrOfType<IntegerAttr>("unroll").getInt();
    if (unroll_factor != 2)
      return failure();
    if (for_op.getInitArgs().size() != 1)
      return failure();

    // Check if any alloc.op in the scf.for loop is targetted for ping-pong
    // transform
    bool foundHoistAlloc = false;
    for (auto child_exec : for_op.getOps<air::ExecuteOp>()) {
      for (auto child_alloc : child_exec.getOps<memref::AllocOp>()) {
        if (child_alloc->hasAttr("hoist_alloc")) {
          foundHoistAlloc = true;
        }
      }
    }
    if (!foundHoistAlloc)
      return failure();

    // Find ops which are to be hoisted
    SmallVector<Operation *> target_ops;
    // Find air.herd in scf.for
    for (auto child_herd : for_op.getOps<air::HerdOp>()) {
      target_ops.push_back(child_herd.getOperation());
    }
    // Find scf.parallel only dependent on scf.for's (one) loop-carried
    // dependency token
    for (auto child_par : for_op.getOps<scf::ParallelOp>()) {
      if (child_par.getInitVals().size() == 1 &&
          child_par.getInitVals()[0] == for_op.getRegionIterArgs()[0]) {
        target_ops.push_back(child_par.getOperation());
      }
    }
    // An op stays when something staying in the loop waits on it, since the
    // new loop would take its producer away, or when it depends on an op that
    // stays, since the new loop gets a copy of what a moved op depends on and
    // that op would run twice.
    llvm::SmallPtrSet<Operation *, 8> staying;
    auto dependsOnStaying = [&](Operation *op) {
      llvm::SetVector<Value> used;
      for (Region &region : op->getRegions())
        getUsedValuesDefinedAbove(region, used);
      used.insert(op->operand_begin(), op->operand_end());
      SmallVector<Value> vals = used.takeVector();
      llvm::SetVector<Operation *> slice;
      air::getBackwardSliceInRegion(rewriter, &for_op.getRegion(), vals, slice);
      return llvm::any_of(slice,
                          [&](Operation *o) { return staying.contains(o); });
    };
    for (size_t n = 0; n != target_ops.size();) {
      n = target_ops.size();
      llvm::SmallPtrSet<Operation *, 8> targets(target_ops.begin(),
                                                target_ops.end());
      auto moves = [&](Operation *user) {
        for (Operation *p = user; p && p != for_op; p = p->getParentOp())
          if (targets.contains(p))
            return true;
        return false;
      };
      llvm::erase_if(target_ops, [&](Operation *op) {
        if (llvm::all_of(op->getUsers(), moves) && !dependsOnStaying(op))
          return false;
        staying.insert(op);
        return true;
      });
    }
    if (target_ops.empty()) {
      // Loop is already in isolation
      for_op->setAttr("isolated", rewriter.getBoolAttr(true));
      return failure();
    }

    // Hoist ops out to a new scf.for loop
    hoistTargetOpsToNewSCFFor(rewriter, for_op, target_ops);
    // Erasing the original ops backwards, to avoid erasing op that still has
    // valid uses.
    for (auto o : llvm::reverse(target_ops))
      rewriter.eraseOp(o);

    for_op->setAttr("isolated", rewriter.getBoolAttr(true));

    return success();
  }

private:
};

// A half-open interval per dimension of a memref.
using MemRefBox = SmallVector<std::pair<int64_t, int64_t>>;

// The elements a write at `indices` of extent `extents` covers over all
// iterations of the loops enclosing it inside `fn`, shifted by `offsets`.
// Every op between the write and `fn` must be an air.execute or an scf.for
// with constant bounds that runs at least once. Each index must be a constant,
// or a positive multiple of one loop's IV plus a constant that steps by no
// more than its extent, with each IV used by one index only.
static FailureOr<MemRefBox> writtenBox(Operation *write, func::FuncOp fn,
                                       ValueRange indices,
                                       ArrayRef<int64_t> extents,
                                       ArrayRef<int64_t> offsets) {
  llvm::DenseMap<Value, std::tuple<int64_t, int64_t, int64_t>> ivs;
  for (Operation *p = write->getParentOp(); p != fn; p = p->getParentOp()) {
    if (isa<air::ExecuteOp>(p))
      continue;
    auto forOp = dyn_cast<scf::ForOp>(p);
    if (!forOp)
      return failure();
    std::optional<int64_t> trips = air::getStaticScfForTripCountAsInt(forOp);
    if (!trips || *trips <= 0)
      return failure();
    ivs[forOp.getInductionVar()] = {*getConstantIntValue(forOp.getLowerBound()),
                                    *getConstantIntValue(forOp.getStep()),
                                    *trips};
  }
  MemRefBox box;
  llvm::SmallPtrSet<Value, 4> used;
  for (auto [idx, extent, offset] :
       llvm::zip_equal(indices, extents, offsets)) {
    if (std::optional<int64_t> c = getConstantIntValue(idx)) {
      box.push_back({offset + *c, offset + *c + extent});
      continue;
    }
    // idx = a * iv + b.
    Value iv = idx;
    int64_t a = 1, b = 0;
    if (auto apply = idx.getDefiningOp<affine::AffineApplyOp>()) {
      if (apply.getMapOperands().size() != 1)
        return failure();
      iv = apply.getMapOperands()[0];
      std::optional<int64_t> coef = air::getAffineApplyCoefficient(apply, iv);
      SmallVector<Attribute> at0;
      if (!coef ||
          failed(apply.getAffineMap().constantFold(
              {IntegerAttr::get(IndexType::get(fn.getContext()), 0)}, at0)))
        return failure();
      a = *coef;
      b = cast<IntegerAttr>(at0[0]).getInt();
    }
    auto it = ivs.find(iv);
    if (it == ivs.end() || a <= 0 || !used.insert(iv).second)
      return failure();
    auto [lb, step, trips] = it->second;
    if (a * step > extent)
      return failure();
    int64_t first = offset + a * lb + b;
    box.push_back({first, first + a * step * (trips - 1) + extent});
  }
  return box;
}

// Whether `boxes` together cover every element of `shape`.
static bool coversShape(ArrayRef<MemRefBox> boxes, ArrayRef<int64_t> shape) {
  // Cut each dimension at every box edge; then each cell is either inside a
  // box or outside all of them.
  SmallVector<SmallVector<int64_t>> cuts(shape.size());
  for (auto [d, extent] : llvm::enumerate(shape)) {
    cuts[d] = {0, extent};
    for (const MemRefBox &box : boxes)
      for (int64_t e : {box[d].first, box[d].second})
        if (e > 0 && e < extent)
          cuts[d].push_back(e);
    llvm::sort(cuts[d]);
    cuts[d].erase(llvm::unique(cuts[d]), cuts[d].end());
  }
  int64_t cells = 1;
  for (auto &c : cuts)
    cells *= c.size() - 1;
  if (cells > 4096)
    return false;
  SmallVector<size_t> cell(shape.size(), 0);
  for (int64_t n = 0; n < cells; ++n) {
    bool covered = llvm::any_of(boxes, [&](const MemRefBox &box) {
      for (auto [d, i] : llvm::enumerate(cell))
        if (cuts[d][i] < box[d].first || cuts[d][i + 1] > box[d].second)
          return false;
      return true;
    });
    if (!covered)
      return false;
    for (int64_t d = shape.size() - 1; d >= 0; --d) {
      if (++cell[d] + 1 < cuts[d].size())
        break;
      cell[d] = 0;
    }
  }
  return true;
}

// Whether every call to `fn` overwrites all of its memref argument `i` and
// never reads it. Writes count toward coverage when the analysis can place
// them: unmasked in-bounds transfer_writes with minor identity maps and
// memref.stores, on the argument or a static unit-stride subview of it.
static bool overwritesArgument(func::FuncOp fn, unsigned i) {
  Value arg = fn.getArgument(i);
  auto type = dyn_cast<MemRefType>(arg.getType());
  if (!type || !type.hasStaticShape() || !fn.getBody().hasOneBlock())
    return false;
  bool reads = false, writes = false;
  air::getFuncArgAccess(fn, i, reads, writes);
  if (reads)
    return false;

  SmallVector<MemRefBox> boxes;
  std::function<void(Value, SmallVector<int64_t>)> collect =
      [&](Value m, SmallVector<int64_t> offsets) {
        for (Operation *user : m.getUsers()) {
          if (auto sv = dyn_cast<memref::SubViewOp>(user)) {
            if (sv.getSource() != m ||
                sv.getType().getRank() != type.getRank() ||
                !sv.hasUnitStride() ||
                llvm::any_of(sv.getStaticOffsets(), ShapedType::isDynamic))
              continue;
            SmallVector<int64_t> inner(offsets);
            for (auto [o, s] : llvm::zip_equal(inner, sv.getStaticOffsets()))
              o += s;
            collect(sv.getResult(), inner);
            continue;
          }
          FailureOr<MemRefBox> box = failure();
          if (auto w = dyn_cast<vector::TransferWriteOp>(user)) {
            if (w.getBase() != m || w.getMask() ||
                !w.getPermutationMap().isMinorIdentity() ||
                !llvm::all_of(w.getInBoundsValues(), [](bool b) { return b; }))
              continue;
            SmallVector<int64_t> extents(type.getRank(), 1);
            ArrayRef<int64_t> vs = w.getVectorType().getShape();
            llvm::copy(vs, extents.end() - vs.size());
            box = writtenBox(w, fn, w.getIndices(), extents, offsets);
          } else if (auto st = dyn_cast<memref::StoreOp>(user)) {
            if (st.getMemRef() != m)
              continue;
            box = writtenBox(st, fn, st.getIndices(),
                             SmallVector<int64_t>(type.getRank(), 1), offsets);
          }
          if (succeeded(box))
            boxes.push_back(*box);
        }
      };
  collect(arg, SmallVector<int64_t>(type.getRank(), 0));
  return coversShape(boxes, type.getShape());
}

LogicalResult fuseAllocDeallocExecsIntoBlock(
    Block *block, PatternRewriter &rewriter, IRMapping &remap,
    std::vector<std::pair<air::ExecuteOp, air::ExecuteOp>> &allocDeallocExecs);
static bool mayAccess(Value memref, bool write);
static bool writtenWholeFirst(Block &block, Value memref);
static bool noIterationReadsAnEarlierOne(Operation *loop, Value memref);

// The loop air-fuse-alloc-dealloc would move the buffer `exec` allocates
// into, as it did before it learnt to keep buffers that may carry data across
// iterations out: the innermost loop holding every use, unless that loop's
// body is just another loop, and only if the alloc is outside it.
static Operation *loopAnAllocWouldSinkInto(air::ExecuteOp exec) {
  if (exec.getNumResults() < 2 || exec.getChildOps().size() != 2)
    return nullptr;
  auto alloc = dyn_cast<memref::AllocOp>(exec.getChildOps().front());
  if (!alloc || alloc->hasAttr(air::attrs::DisableAllocSink))
    return nullptr;
  SmallVector<Operation *> users;
  for (Operation *user : exec->getResult(1).getUsers()) {
    if (isa<memref::DeallocOp>(user))
      continue;
    users.push_back(user);
  }
  if (users.empty())
    return nullptr;
  for (Operation *loop = users.front()->getParentOp();
       loop && exec->getParentRegion()->isProperAncestor(&loop->getRegion(0));
       loop = loop->getParentOp()) {
    if (!isa<scf::ForOp, scf::ParallelOp>(loop))
      continue;
    if (!llvm::all_of(users, [&](Operation *u) { return loop->isAncestor(u); }))
      continue;
    Block *body =
        &cast<LoopLikeOpInterface>(loop).getLoopRegions().front()->front();
    if (hasNImpureOps(body, 1) &&
        llvm::any_of(body->without_terminator(),
                     [](Operation &o) { return isa<LoopLikeOpInterface>(o); }))
      continue;
    // One it can show carries nothing across iterations it moves itself; if
    // that one is still outside, it was not run or chose not to.
    Value memref = exec->getResult(1);
    if (!mayAccess(memref, /*write=*/true) ||
        !mayAccess(memref, /*write=*/false) ||
        noIterationReadsAnEarlierOne(loop, memref))
      return nullptr;
    return loop;
  }
  return nullptr;
}

// The allocs outside `forOp` whose buffers air-fuse-alloc-dealloc would have
// moved into it, with their deallocs.
static std::vector<std::pair<air::ExecuteOp, air::ExecuteOp>>
allocsKeptOutOf(scf::ForOp forOp) {
  std::vector<std::pair<air::ExecuteOp, air::ExecuteOp>> out;
  Operation *scope = forOp->getParentOfType<air::HierarchyInterface>();
  if (!scope)
    scope = forOp->getParentOfType<func::FuncOp>();
  if (!scope)
    return out;
  scope->walk([&](air::ExecuteOp exec) {
    if (forOp->isAncestor(exec) || loopAnAllocWouldSinkInto(exec) != forOp)
      return;
    air::ExecuteOp dealloc;
    if (auto d = memref::findDealloc(exec->getResult(1)); d && *d)
      dealloc = (*d)->getParentOfType<air::ExecuteOp>();
    out.push_back({exec, dealloc});
  });
  return out;
}

struct LabelScfForLoopForPingPongPattern : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LabelScfForLoopForPingPongPattern(MLIRContext *ctx,
                                    std::string omitMemorySpace,
                                    uint64_t l1Budget = 0)
      : OpRewritePattern(ctx), omitMemorySpace(omitMemorySpace),
        l1Budget(l1Budget) {}

  // Shared predicate for the rewriter and the nested-loop suppression check.
  // Rejects loops whose candidate alloc receives >1 channel.get per outer
  // iteration -- the K fills are sequential overwrites; doubling the buffer
  // doesn't decouple them and the downstream ping-pong transform miscompiles.
  // `allocsOut`, if non-null, receives the matched allocs on success.
  // The transform duplicates exactly the allocs directly in `forOp`'s body;
  // every other memref the body touches stays single. Two things break under
  // that, and together they cover what designs used to opt out of by hand.
  //
  // (1) An alloc that would be duplicated must be dead on entry to the body.
  // If the first access reads it, the value flows from one iteration into the
  // next, and splitting it across the two instances gives each parity its own
  // half of the accumulation. A channel.get filling the whole buffer is a
  // definite write; an opaque callee may read, so it disqualifies.
  // (Loop-carried accumulators reach this pass sunk into the body by
  // air-fuse-alloc-dealloc, so they look per-iteration until you ask who
  // touches them first.)
  //
  // (2) A memref that stays single must not be reachable by an op whose
  // effects are unknown. A herd block argument is shared with the herd's
  // other tiles under a handshake taken once per body, so a second write
  // inside one handshake races it, and an opaque callee may be that writer.
  // Ops that do model their effects are left alone: a read-only use is fine.
  static bool isUnsafeToDuplicate(scf::ForOp forOp) {
    // The allocations the transform would duplicate. A buffer is reached
    // through an air.execute result or a view; resolveBufferRoot maps every
    // spelling to the allocation.
    llvm::SmallPtrSet<Value, 8> allocs;
    for (auto exec : forOp.getOps<air::ExecuteOp>())
      for (auto alloc : exec.getOps<memref::AllocOp>())
        allocs.insert(alloc.getResult());
    // Buffers air-fuse-alloc-dealloc kept out of the loop are moved in if it
    // is labelled; they are judged as the allocs in the body are.
    // Each is reached in the loop through its execute's result.
    llvm::SmallDenseMap<Value, Value> keptOut;
    for (auto [exec, dealloc] : allocsKeptOutOf(forOp))
      for (auto alloc : exec.getOps<memref::AllocOp>()) {
        allocs.insert(alloc.getResult());
        keptOut[alloc.getResult()] = exec->getResult(1);
      }

    auto isDefiniteWrite = [](Operation *op, Value v) {
      if (auto get = dyn_cast<air::ChannelGetOp>(op))
        return get.getMemref() == v;
      // A call into a function the module defines is a definite write of an
      // argument that function provably overwrites in full.
      if (auto call = dyn_cast<func::CallOp>(op)) {
        auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        if (!callee || callee.isExternal())
          return false;
        bool any = false;
        for (auto [i, operand] : llvm::enumerate(call.getOperands())) {
          if (operand != v)
            continue;
          if (!overwritesArgument(callee, i))
            return false;
          any = true;
        }
        return any;
      }
      auto effects = dyn_cast<MemoryEffectOpInterface>(op);
      if (!effects)
        return false;
      return !effects.getEffectOnValue<MemoryEffects::Read>(v) &&
             effects.getEffectOnValue<MemoryEffects::Write>(v).has_value();
    };

    bool unsafe = false;
    llvm::SmallPtrSet<Value, 8> firstAccessSeen;
    forOp.getBody()->walk<WalkOrder::PreOrder>([&](Operation *op) {
      // Neither allocating, freeing, nor yielding a buffer out of the
      // air.execute that produced it is an access to its contents.
      if (isa<memref::AllocOp, memref::DeallocOp>(op) ||
          op->hasTrait<OpTrait::IsTerminator>())
        return WalkResult::advance();
      for (auto operand : op->getOperands()) {
        if (!isa<MemRefType>(operand.getType()))
          continue;
        Value root = air::resolveBufferRoot(operand);
        if (allocs.contains(root)) {
          // Taking a view is not an access; the first access through the
          // view is what counts.
          if (auto view = dyn_cast<ViewLikeOpInterface>(op);
              view && view.getViewSource() == operand)
            continue;
          if (!firstAccessSeen.insert(root).second)
            continue;
          // A buffer kept out is one the iterations share, and fuse moves in
          // every one it can show no iteration reads an earlier one's data
          // from. What is left may be moved in only if each iteration
          // overwrites it all before anything else: a call, on every way
          // through the body, to a function that overwrites the whole buffer.
          if (auto it = keptOut.find(root); it != keptOut.end()) {
            Operation *parent = op->getParentOp();
            if (isa_and_present<air::ExecuteOp>(parent))
              parent = parent->getParentOp();
            if (!isa<func::CallOp>(op) || operand != it->second ||
                parent != forOp.getOperation())
              unsafe = true;
          }
          if (!isDefiniteWrite(op, operand))
            unsafe = true;
          continue;
        }
        // A channel put only reads its source; a get writes its destination.
        auto blockArg = dyn_cast<BlockArgument>(operand);
        if (blockArg && isa<air::HerdOp>(blockArg.getOwner()->getParentOp()) &&
            (!isa<MemoryEffectOpInterface>(op) || isa<air::ChannelGetOp>(op)))
          unsafe = true;
      }
      return unsafe ? WalkResult::interrupt() : WalkResult::advance();
    });
    return unsafe;
  }

  // Bytes an L1 memref.alloc occupies, or 0 if it is not L1 / not static.
  static uint64_t l1AllocBytes(memref::AllocOp alloc) {
    auto ty = llvm::dyn_cast<MemRefType>(alloc.getType());
    if (!ty || !air::isL1(ty) || !ty.hasStaticShape())
      return 0;
    uint64_t elems = 1;
    for (auto d : ty.getShape())
      elems *= (uint64_t)d;
    return elems * llvm::divideCeil(ty.getElementTypeBitWidth(), 8);
  }

  // Would labeling this loop push its tile's L1 over `budget`? The herd body's
  // whole L1 footprint counts once; the allocs the unroll-by-2 duplicates
  // count once more.
  static bool exceedsL1Budget(scf::ForOp forOp, uint64_t budget) {
    auto herd = forOp->getParentOfType<air::HerdOp>();
    if (!herd)
      return false;
    uint64_t total = 0;
    herd.getBody().walk([&](memref::AllocOp a) { total += l1AllocBytes(a); });
    uint64_t duplicated = 0;
    forOp.getBody()->walk([&](memref::AllocOp a) {
      auto exec = a->getParentOfType<air::ExecuteOp>();
      if (!exec || exec->getParentOp() != forOp || !isCoreScratch(a))
        duplicated += l1AllocBytes(a);
    });
    for (auto [exec, dealloc] : allocsKeptOutOf(forOp))
      for (auto a : exec.getOps<memref::AllocOp>())
        if (!isCoreScratch(a))
          duplicated += l1AllocBytes(a);
    return total + duplicated > budget;
  }

  static bool isPingPongCandidate(scf::ForOp forOp, StringRef omitMemorySpace,
                                  uint64_t l1Budget,
                                  SmallVectorImpl<Operation *> *allocsOut) {
    if (forOp->hasAttr("unroll"))
      return false;
    // The ping-pong transform takes a loop carrying async tokens only: on one
    // also carrying a value (an offset stepped each trip), its walk of the
    // tokens recursed without end.
    if (llvm::any_of(forOp.getRegionIterArgs(), [](Value v) {
          return !isa<air::AsyncTokenType>(v.getType());
        }))
      return false;
    // Unroll-by-2 rotates the producer through 2 buffers, but an odd trip count
    // peels a remainder that allocates a third. AIRToAIE chains one BD per
    // static put site, so the consumer round-robins 3 slots against a producer
    // alternating 2, and every third transfer carries a buffer the core did not
    // write this trip. Locks still balance, so nothing deadlocks or warns.
    //
    // Same predicate the unroller uses to decide its remainder loop is dead, so
    // the two cannot disagree on "even". Unprovable parity rejects: the failure
    // is silent wrong data.
    if (!air::isTripCountDivisibleByFactor(forOp, 2))
      return false;
    // Labeling a loop unrolls its body by 2, which duplicates a nested loop
    // and everything that loop allocates per trip. So an unsafe loop anywhere
    // in the region tree disqualifies the enclosing candidate, exactly as the
    // air.disable_ping_pong opt-out below does -- rejecting only the inner
    // loop would instead release the outer one, which
    // hasLabelableNestedFor had been suppressing, and duplicate a bigger
    // buffer at a worse level.
    if (isUnsafeToDuplicate(forOp))
      return false;
    bool nestedUnsafe = false;
    forOp.getBody()->walk([&](scf::ForOp inner) -> WalkResult {
      if (isUnsafeToDuplicate(inner)) {
        nestedUnsafe = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (nestedUnsafe)
      return false;
    // Labeling doubles every L1 buffer the candidate's region tree allocates,
    // on top of whatever else the herd body already holds on that tile. If the
    // result does not fit in local memory the design fails to compile far
    // downstream, with nothing pointing back here -- so decline instead. This
    // is what `air.disable_ping_pong` was supplying by hand for the bfp16
    // matmuls (74 KiB against a 64 KiB tile).
    if (l1Budget && exceedsL1Budget(forOp, l1Budget))
      return false;

    // User-facing opt-out: an scf.for in the candidate's region tree
    // (including the candidate itself) carrying `air.disable_ping_pong`
    // disables PP labeling for the enclosing candidate. Used by designs
    // that know PP is unsafe or unprofitable for the surrounding loop
    // -- e.g. an inner scf.for with vector iter_args, which today
    // miscompiles under PP body duplication. Attaching the attr at the
    // bug site (the inner loop) is more robust than attaching on the
    // outer candidate, because compiler passes that rebuild fresh
    // scf.for ops mostly leave pure-compute inner loops intact.
    if (forOp->hasAttr("air.disable_ping_pong"))
      return false;
    bool optedOut = false;
    forOp.getBody()->walk([&](scf::ForOp inner) -> WalkResult {
      if (inner->hasAttr("air.disable_ping_pong")) {
        optedOut = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (optedOut)
      return false;
    SmallVector<Operation *> allocs;
    SmallVector<air::ExecuteOp> execs(forOp.getOps<air::ExecuteOp>());
    for (auto [exec, dealloc] : allocsKeptOutOf(forOp))
      execs.push_back(exec);
    for (auto exec : execs) {
      for (auto alloc : exec.getOps<memref::AllocOp>()) {
        if (isCoreScratch(alloc))
          continue;
        auto ty = llvm::cast<MemRefType>(alloc.getType());
        if (!omitMemorySpace.empty()) {
          if (omitMemorySpace == "L1" && air::isL1(ty))
            return false;
          if (omitMemorySpace == "L2" && air::isL2(ty))
            return false;
        }
        allocs.push_back(alloc.getOperation());
      }
    }
    if (allocs.empty())
      return false;

    // Each air.execute wraps a single memref.alloc and yields it as the
    // non-token result at index 1 (see AIR.td and HoistMemallocInForPattern).
    // Map every alias (bare alloc result and execute yield) to the bare alloc
    // result as canonical key so a get-via-yield and a get-via-bare don't
    // count as separate destinations for the same buffer.
    llvm::DenseMap<Value, Value> aliasToCanonical;
    for (auto *allocOp : allocs) {
      Value canonical = allocOp->getResult(0);
      aliasToCanonical[canonical] = canonical;
      if (auto exec = allocOp->getParentOfType<air::ExecuteOp>();
          exec && exec->getNumResults() >= 2)
        aliasToCanonical[exec->getResults()[1]] = canonical;
    }

    // Reject if any candidate alloc has >1 channel.get/iter, or if any
    // intervening loop has a non-static trip count (can't bound the count).
    // The same holds for a buffer a nested loop allocates: the unroll
    // duplicates it too, and the copies take turns.
    //
    // Channel.gets dispatched by `air-specialize-dma-broadcast` into a chain
    // of `affine.if` branches all read into the same alloc but only ONE runs
    // per iter — which is safe for ping-pong. To distinguish that case from
    // genuinely unsafe multi-fill, check mutual exclusivity directly: two
    // gets to the same alloc are safe iff they share a common `affine.if`
    // ancestor where they sit in different regions (then-vs-else). Any other
    // arrangement — siblings under separate top-level affine.ifs, two gets
    // in the same `then`/`else` block of one ladder, gets entirely outside
    // any affine.if — implies both can execute in the same iter, so reject.
    llvm::SmallPtrSet<Value, 8> nestedAllocs;
    forOp.getBody()->walk([&](memref::AllocOp a) { nestedAllocs.insert(a); });
    llvm::SmallDenseMap<Value, SmallVector<Operation *>, 4> getsByAlloc;
    bool reject = false;
    forOp.getBody()->walk<WalkOrder::PreOrder>(
        [&](Operation *op) -> WalkResult {
          if (isa<air::HerdOp, air::SegmentOp, air::LaunchOp>(op))
            return WalkResult::skip();
          auto getOp = dyn_cast<air::ChannelGetOp>(op);
          if (!getOp)
            return WalkResult::advance();
          Value root = air::resolveBufferRoot(getOp.getMemref());
          auto it = aliasToCanonical.find(getOp.getMemref());
          if (it == aliasToCanonical.end() && !nestedAllocs.contains(root))
            return WalkResult::advance();
          auto trip = air::getStaticTripCountInRange(op, forOp.getOperation());
          if (!trip || *trip > 1) {
            reject = true;
            return WalkResult::interrupt();
          }
          getsByAlloc[it != aliasToCanonical.end() ? it->second : root]
              .push_back(op);
          return WalkResult::advance();
        });
    if (reject)
      return false;

    // For each op, collect the (affine.if, region) chain that encloses it,
    // stopping at forOp's body.
    auto getAffineIfPath = [&](Operation *op) {
      SmallVector<std::pair<Operation *, Region *>, 4> path;
      for (Region *r = op->getParentRegion();
           r && r->getParentOp() && r->getParentOp() != forOp.getOperation();
           r = r->getParentOp()->getParentRegion()) {
        if (isa<mlir::affine::AffineIfOp>(r->getParentOp()))
          path.emplace_back(r->getParentOp(), r);
      }
      return path;
    };
    // Two ops are mutually exclusive at runtime iff some common affine.if
    // ancestor places them in different regions (one in `then`, the other
    // in `else`).
    auto areMutuallyExclusive = [&](Operation *a, Operation *b) {
      auto pa = getAffineIfPath(a);
      auto pb = getAffineIfPath(b);
      for (auto &[aIf, aReg] : pa)
        for (auto &[bIf, bReg] : pb)
          if (aIf == bIf && aReg != bReg)
            return true;
      return false;
    };
    for (auto &kv : getsByAlloc) {
      auto &gets = kv.second;
      for (size_t i = 0; i < gets.size(); ++i)
        for (size_t j = i + 1; j < gets.size(); ++j)
          if (!areMutuallyExclusive(gets[i], gets[j]))
            return false;
    }

    if (allocsOut)
      *allocsOut = std::move(allocs);
    return true;
  }

  // Skip outer loop if any nested scf.for in the same async scope is itself
  // a labeling candidate (or already labeled). This avoids cascading pingpong
  // unrolls, e.g. matvec-add where the outer M-loop has a per-iter partial
  // alloc and the inner K-loop has per-iter A/B allocs: labeling both would
  // expand the inner body 2x for the outer pingpong AND 2x for the inner one,
  // producing 4 buffer instances for A/B instead of 2. Only the deepest
  // qualifying loop in any nest gets labeled. Sibling fors at the same depth
  // are labeled independently. Nested loops inside an air.herd / air.segment /
  // air.launch are in a different scope and do not count, so the walk stops at
  // those boundaries.
  static bool hasLabelableNestedFor(scf::ForOp forOp, StringRef omitMemorySpace,
                                    uint64_t l1Budget) {
    bool found = false;
    forOp.getBody()->walk<WalkOrder::PreOrder>(
        [&](Operation *op) -> WalkResult {
          if (isa<air::HerdOp, air::SegmentOp, air::LaunchOp>(op))
            return WalkResult::skip();
          auto innerFor = dyn_cast<scf::ForOp>(op);
          if (!innerFor)
            return WalkResult::advance();
          if (innerFor->hasAttr("unroll") ||
              isPingPongCandidate(innerFor, omitMemorySpace, l1Budget,
                                  /*allocsOut=*/nullptr)) {
            found = true;
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });
    return found;
  }

  LogicalResult matchAndRewrite(scf::ForOp for_op,
                                PatternRewriter &rewriter) const override {

    SmallVector<Operation *> alloc_ops;
    if (!isPingPongCandidate(for_op, omitMemorySpace, l1Budget, &alloc_ops))
      return failure();

    if (hasLabelableNestedFor(for_op, omitMemorySpace, l1Budget))
      return failure();

    // Each iteration's first access writes the buffers air-fuse-alloc-dealloc
    // kept out (isUnsafeToDuplicate), so moving them in, a buffer per
    // iteration, keeps the program's meaning.
    auto keptOut = allocsKeptOutOf(for_op);
    if (!keptOut.empty()) {
      IRMapping remap;
      if (failed(fuseAllocDeallocExecsIntoBlock(for_op.getBody(), rewriter,
                                                remap, keptOut)))
        return failure();
    }

    // Label the scf.for loop and all its child memref.allocs
    int unroll_factor = 2; // Unroll factor hardened as 2. TODO: add support for
                           // an arbitrary factor.
    for_op->setAttr("unroll", rewriter.getI32IntegerAttr(unroll_factor));
    for (auto op : alloc_ops) {
      op->setAttr("hoist_alloc", rewriter.getBoolAttr(true));
    }
    for (auto exec : for_op.getOps<air::ExecuteOp>())
      for (auto alloc : exec.getOps<memref::AllocOp>())
        if (isCoreScratch(alloc))
          alloc->setAttr("hoist_alloc_once", rewriter.getBoolAttr(true));

    return success();
  }

private:
  std::string omitMemorySpace;
  uint64_t l1Budget = 0;
};

struct UnrollScfParallel : public OpRewritePattern<scf::ParallelOp> {
  using OpRewritePattern<scf::ParallelOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ParallelOp par,
                                PatternRewriter &rewriter) const override {

    auto loc = rewriter.getUnknownLoc();

    if (!llvm::all_of(par.getLowerBound(),
                      [](Value lb) { return getConstantIntValue(lb); })) {
      par->emitOpError("non-static scf.parallel lb, NYI");
      return failure();
    }
    if (!llvm::all_of(par.getLowerBound(),
                      [](Value lb) { return *getConstantIntValue(lb) == 0; })) {
      par->emitOpError("non-zero scf.parallel lb, NYI");
      return failure();
    }

    // Get parallel loop trip count.
    SmallVector<int, 2> lbs_spatial, ubs_spatial;
    air::getSizesFromSpatialLoop(par.getOperation(), lbs_spatial, ubs_spatial);
    std::vector<unsigned> par_size;
    unsigned par_vol = 1;
    for (unsigned i = 0; i < lbs_spatial.size(); i++) {
      par_size.push_back(ubs_spatial[i] - lbs_spatial[i] + 1);
      par_vol *= ubs_spatial[i] - lbs_spatial[i] + 1;
    }

    // Collect yielded tokens.
    SmallVector<Value> yieldedTokens;

    // Walk all iterations. Assumption: LB starts from 0.
    for (unsigned iter = 0; iter < par_vol; iter++) {
      IRMapping remap;
      std::vector<unsigned> position =
          air::getMDVectorFromIterator(par_size, iter);
      // Create arith.const ops per position
      SmallVector<Value> positionVals;
      for (unsigned i = 0; i < position.size(); i++) {
        positionVals.push_back(
            arith::ConstantIndexOp::create(rewriter, loc, position[i]));
        remap.map(par.getInductionVars()[i], positionVals[i]);
      }

      // Splice
      for (auto &op : par.getBody()->without_terminator()) {
        rewriter.clone(op, remap);
      }
      if (!par.getBody()->mightHaveTerminator())
        continue;
      auto terminator = par.getBody()->getTerminator();
      SmallVector<Value> tokens;
      for (auto reducedOper : terminator->getOperands())
        if (isa<air::AsyncTokenType>(reducedOper.getType()))
          tokens.push_back(reducedOper);
      auto newWaitAll = air::WaitAllOp::create(
          rewriter, loc, air::AsyncTokenType::get(rewriter.getContext()),
          lookupOrDefaultRange(tokens, remap));
      yieldedTokens.push_back(newWaitAll.getAsyncToken());
    }

    // Scf.parallel returned token
    if (par->getNumResults()) {
      auto newWaitAll = air::WaitAllOp::create(
          rewriter, loc, air::AsyncTokenType::get(rewriter.getContext()),
          yieldedTokens);
      par->getResult(0).replaceAllUsesWith(newWaitAll.getAsyncToken());
    }

    rewriter.eraseOp(par);
    return success();
  }

private:
};

void updateAffineForBounds(affine::AffineForOp loop_op, int64_t lb, int64_t ub,
                           int64_t step) {
  loop_op.setConstantLowerBound(lb);
  loop_op.setConstantUpperBound(ub);
  loop_op.setStep(step);
}

// Update scf.for with specified loop bounds, steps, and induction variable
// type.
FailureOr<scf::ForOp> updateScfForBounds(RewriterBase &rewriter,
                                         scf::ForOp loopOp, int64_t lb,
                                         int64_t ub, int64_t step, Type type) {
  auto loc = loopOp.getLoc();
  rewriter.setInsertionPoint(loopOp);

  Value lbVal, ubVal, stepVal;
  if (isa<IntegerType>(type)) {
    lbVal = arith::ConstantOp::create(rewriter, loc, type,
                                      rewriter.getIntegerAttr(type, lb));
    ubVal = arith::ConstantOp::create(rewriter, loc, type,
                                      rewriter.getIntegerAttr(type, ub));
    stepVal = arith::ConstantOp::create(rewriter, loc, type,
                                        rewriter.getIntegerAttr(type, step));
  } else if (isa<IndexType>(type)) {
    lbVal = arith::ConstantIndexOp::create(rewriter, loc, lb);
    ubVal = arith::ConstantIndexOp::create(rewriter, loc, ub);
    stepVal = arith::ConstantIndexOp::create(rewriter, loc, step);
  } else {
    loopOp->emitOpError("Expected index or integer type, but got: ") << type;
    return failure();
  }

  auto newFor = scf::ForOp::create(rewriter, loc, lbVal, ubVal, stepVal,
                                   loopOp.getInitArgs());
  // The old body brings its own yield, so drop the one the builder may have
  // added.
  Block *newBody = newFor.getBody();
  if (!newBody->empty() && newBody->back().hasTrait<OpTrait::IsTerminator>())
    rewriter.eraseOp(&newBody->back());
  rewriter.mergeBlocks(loopOp.getBody(), newBody, newBody->getArguments());
  // Keep the user's request that aiecc share pointers in this loop.
  if (auto attr = loopOp->getAttr("aie.share_pointers"))
    newFor->setAttr("aie.share_pointers", attr);
  rewriter.replaceOp(loopOp, newFor);
  return newFor;
}

// Erase op from within an scf.for loop, and reconstruct ssa value usage in the
// process.
LogicalResult eraseOpFromScfFor(RewriterBase &rewriter, scf::ForOp sfo,
                                Operation *op) {
  OpBuilder::InsertionGuard guard(rewriter);
  IRMapping remap;
  if (auto exec = dyn_cast_if_present<air::ExecuteOp>(op->getParentOp())) {
    rewriter.replaceAllUsesWith(exec.getResult(1), sfo.getInductionVar());
    if (sfo.getNumRegionIterArgs())
      rewriter.replaceAllUsesWith(exec.getAsyncToken(),
                                  sfo.getRegionIterArgs()[0]);
    else if (exec.getAsyncDependencies().size() == 1)
      rewriter.replaceAllUsesWith(exec.getAsyncToken(),
                                  exec.getAsyncDependencies()[0]);
    else {
      rewriter.setInsertionPoint(exec);
      auto newWaitAll = air::replaceAsyncOpWithWaitAll(rewriter, remap, exec);
      rewriter.replaceAllUsesWith(exec.getAsyncToken(),
                                  newWaitAll.getAsyncToken());
    }
    rewriter.eraseOp(exec);
  } else {
    op->getResult(0).replaceAllUsesWith(sfo.getInductionVar());
    rewriter.eraseOp(op);
  }
  return success();
}

// Utility function to fold a single affine.apply op into scf.for loop bounds.
// Returns success if the transformation was applied.
// Whether `arg` is the induction variable of the scf.for or affine.for whose
// body it belongs to, not one of the loop's iteration arguments (a value it
// carries from one trip to the next, which folding into the bounds would
// replace with the induction variable, and shift the bounds every other use
// of the induction variable sees).
static bool isLoopInductionVar(BlockArgument arg) {
  Operation *parent = arg.getOwner() ? arg.getOwner()->getParentOp() : nullptr;
  if (auto sfo = dyn_cast_if_present<scf::ForOp>(parent))
    return arg == sfo.getInductionVar();
  if (auto afo = dyn_cast_if_present<affine::AffineForOp>(parent))
    return arg == afo.getInductionVar();
  return false;
}

static FailureOr<scf::ForOp> foldSingleAffineApplyIntoScfForBounds(
    scf::ForOp sfo, affine::AffineApplyOp apply, RewriterBase &rewriter) {
  auto ctx = apply->getContext();

  if (apply.getAffineMap().getNumInputs() != 1)
    return failure();
  auto val = apply->getOperand(0);
  auto ivArg = llvm::dyn_cast_if_present<BlockArgument>(val);
  if (!ivArg)
    return failure();
  if (!isLoopInductionVar(ivArg))
    return failure();
  if (ivArg.getOwner()->getParentOp() != sfo.getOperation())
    return failure();
  if (!val.hasOneUse())
    return failure();
  if (apply.getResult().use_empty())
    return failure();
  if (auto exec_apply =
          dyn_cast_if_present<air::ExecuteOp>(apply->getParentOp()))
    if (exec_apply->getResult(1).use_empty())
      return failure();

  if (!getStaticScfForTripCountAsInt(sfo))
    return failure();
  auto step = mlir::getConstantIntValue(sfo.getStep());
  // The new bounds describe the values the apply takes only when it is
  // a * iv + b with a > 0; a mod, a division or a negative scale is not a
  // loop of its own.
  auto scale = air::getAffineApplyCoefficient(apply, val);
  if (!step || !scale || *scale <= 0)
    return failure();
  auto new_ub = air::evaluateConstantsInMap(
      apply.getAffineMap(),
      SmallVector<std::optional<int64_t>>{
          *mlir::getConstantIntValue(sfo.getUpperBound())},
      ctx);
  auto new_lb = air::evaluateConstantsInMap(
      apply.getAffineMap(),
      SmallVector<std::optional<int64_t>>{
          *mlir::getConstantIntValue(sfo.getLowerBound())},
      ctx);
  if (!new_lb) {
    apply->emitOpError("failed to evaluate lower bound.");
    return failure();
  }
  if (!new_ub) {
    apply->emitOpError("failed to evaluate upper bound.");
    return failure();
  }
  int64_t newStep;
  if (llvm::MulOverflow(*scale, *step, newStep))
    return failure();
  auto valueType = apply.getResult().getType();
  if (failed(eraseOpFromScfFor(rewriter, sfo, apply)))
    return failure();
  return updateScfForBounds(rewriter, sfo, *new_lb, *new_ub, newStep,
                            valueType);
}

// Fold affine.apply op operating on loop induction variable into loop bounds.
struct CanonicalizeAffineApplyOnLoopInductionVar
    : public OpRewritePattern<affine::AffineApplyOp> {
  using OpRewritePattern<affine::AffineApplyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(affine::AffineApplyOp apply,
                                PatternRewriter &rewriter) const override {

    auto ctx = apply->getContext();

    if (apply.getAffineMap().getNumInputs() != 1)
      return failure();
    auto val = apply->getOperand(0);
    auto ivArg = llvm::dyn_cast_if_present<BlockArgument>(val);
    if (!ivArg)
      return failure();
    if (!isLoopInductionVar(ivArg))
      return failure();
    if (!val.hasOneUse())
      return failure();
    if (apply.getResult().use_empty())
      return failure();
    if (auto exec_apply =
            dyn_cast_if_present<air::ExecuteOp>(apply->getParentOp()))
      if (exec_apply->getResult(1).use_empty())
        return failure();
    auto *containingOp = ivArg.getOwner()->getParentOp();

    // Apply affine map to loop step and bound
    if (auto sfo = dyn_cast_if_present<scf::ForOp>(containingOp)) {
      return foldSingleAffineApplyIntoScfForBounds(sfo, apply, rewriter);
    } else if (auto afo =
                   dyn_cast_if_present<affine::AffineForOp>(containingOp)) {
      if (!afo.hasConstantBounds())
        return failure();
      // As for scf.for: only a * iv + b with a > 0 is a loop of its own.
      auto scale = air::getAffineApplyCoefficient(apply, val);
      if (!scale || *scale <= 0)
        return failure();
      auto new_ub = air::evaluateConstantsInMap(
          apply.getAffineMap(),
          SmallVector<std::optional<int64_t>>{afo.getConstantUpperBound()},
          ctx);
      auto new_lb = air::evaluateConstantsInMap(
          apply.getAffineMap(),
          SmallVector<std::optional<int64_t>>{afo.getConstantLowerBound()},
          ctx);
      if (!new_lb) {
        apply->emitOpError("failed to evaluate lower bound.");
        return failure();
      }
      if (!new_ub) {
        apply->emitOpError("failed to evaluate upper bound.");
        return failure();
      }
      int64_t newStep;
      if (llvm::MulOverflow(*scale, afo.getStepAsInt(), newStep))
        return failure();
      IRMapping remap;
      apply.getResult().replaceAllUsesWith(afo.getInductionVar());
      rewriter.eraseOp(apply);
      updateAffineForBounds(afo, *new_lb, *new_ub, newStep);
    } else
      return failure();

    return success();
  }

private:
};

// Fold arith.muli op operating on loop induction variable into loop bounds.
struct CanonicalizeArithMuliOpOnLoopInductionVar
    : public OpRewritePattern<arith::MulIOp> {
  using OpRewritePattern<arith::MulIOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::MulIOp op,
                                PatternRewriter &rewriter) const override {
    Operation *containingOp = nullptr;
    Value const_val = nullptr;
    Value var_val = nullptr;
    for (auto val : SmallVector<Value>{op.getLhs(), op.getRhs()}) {
      if (getConstantIntValue(val)) {
        const_val = val;
        continue;
      }
      auto ivArg = llvm::dyn_cast_if_present<BlockArgument>(val);
      if (!ivArg)
        continue;
      if (!isLoopInductionVar(ivArg))
        continue;
      if (!val.hasOneUse())
        continue;
      if (op.getResult().use_empty())
        continue;
      if (auto exec_muli =
              dyn_cast_if_present<air::ExecuteOp>(op->getParentOp()))
        if (exec_muli->getResult(1).use_empty())
          continue;
      if (isa<scf::ForOp>(ivArg.getOwner()->getParentOp())) {
        containingOp = ivArg.getOwner()->getParentOp();
        var_val = val;
      } else if (isa<affine::AffineForOp>(ivArg.getOwner()->getParentOp())) {
        containingOp = ivArg.getOwner()->getParentOp();
        var_val = val;
      }
    }
    if (!containingOp)
      return failure();
    if (!const_val)
      return failure();
    if (!var_val)
      return failure();

    // Apply arith muli to loop step and bound
    int muli_factor = *mlir::getConstantIntValue(const_val);
    if (auto sfo = dyn_cast_if_present<scf::ForOp>(containingOp)) {
      std::optional<int64_t> trips = getStaticScfForTripCountAsInt(sfo);
      // The new step divides by the trip count.
      if (!trips || *trips == 0)
        return failure();
      int tripCount = *trips;
      int new_ub =
          *mlir::getConstantIntValue(sfo.getUpperBound()) * muli_factor;
      int new_lb =
          *mlir::getConstantIntValue(sfo.getLowerBound()) * muli_factor;
      int newStepInInt = llvm::divideCeilSigned(new_ub - new_lb, tripCount);
      auto valueType = op.getResult().getType();
      if (failed(eraseOpFromScfFor(rewriter, sfo, op)))
        return failure();
      auto res = updateScfForBounds(rewriter, sfo, new_lb, new_ub, newStepInInt,
                                    valueType);
      if (failed(res))
        return failure();
    } else if (auto afo =
                   dyn_cast_if_present<affine::AffineForOp>(containingOp)) {
      std::optional<int64_t> trips = getStaticAffineForTripCountAsInt(afo);
      if (!afo.hasConstantBounds() || !trips || *trips == 0)
        return failure();
      int tripCount = *trips;
      int new_ub = afo.getConstantUpperBound() * muli_factor;
      int new_lb = afo.getConstantLowerBound() * muli_factor;
      int newStepInInt = llvm::divideCeilSigned(new_ub - new_lb, tripCount);
      IRMapping remap;
      op.getResult().replaceAllUsesWith(afo.getInductionVar());
      rewriter.eraseOp(op);
      updateAffineForBounds(afo, new_lb, new_ub, newStepInInt);
    } else
      return failure();

    return success();
  }

private:
};

// Fold arith.addi op operating on loop induction variable into loop bounds.
struct CanonicalizeArithAddiOpOnLoopInductionVar
    : public OpRewritePattern<arith::AddIOp> {
  using OpRewritePattern<arith::AddIOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::AddIOp op,
                                PatternRewriter &rewriter) const override {
    Operation *containingOp = nullptr;
    Value const_val = nullptr;
    Value var_val = nullptr;
    for (auto val : SmallVector<Value>{op.getLhs(), op.getRhs()}) {
      if (getConstantIntValue(val)) {
        const_val = val;
        continue;
      }
      auto ivArg = llvm::dyn_cast_if_present<BlockArgument>(val);
      if (!ivArg)
        continue;
      if (!isLoopInductionVar(ivArg))
        continue;
      if (!val.hasOneUse())
        continue;
      if (op.getResult().use_empty())
        continue;
      if (auto exec_addi =
              dyn_cast_if_present<air::ExecuteOp>(op->getParentOp()))
        if (exec_addi->getResult(1).use_empty())
          continue;
      if (isa<scf::ForOp>(ivArg.getOwner()->getParentOp())) {
        containingOp = ivArg.getOwner()->getParentOp();
        var_val = val;
      } else if (isa<affine::AffineForOp>(ivArg.getOwner()->getParentOp())) {
        containingOp = ivArg.getOwner()->getParentOp();
        var_val = val;
      }
    }
    if (!containingOp)
      return failure();
    if (!const_val)
      return failure();
    if (!var_val)
      return failure();

    // Apply arith muli to loop step and bound
    int addi_operand = *mlir::getConstantIntValue(const_val);
    if (auto sfo = dyn_cast_if_present<scf::ForOp>(containingOp)) {
      std::optional<int64_t> trips = getStaticScfForTripCountAsInt(sfo);
      // The new step divides by the trip count.
      if (!trips || *trips == 0)
        return failure();
      int tripCount = *trips;
      int new_ub =
          *mlir::getConstantIntValue(sfo.getUpperBound()) + addi_operand;
      int new_lb =
          *mlir::getConstantIntValue(sfo.getLowerBound()) + addi_operand;
      int newStepInInt = llvm::divideCeilSigned(new_ub - new_lb, tripCount);
      auto valueType = op.getResult().getType();
      if (failed(eraseOpFromScfFor(rewriter, sfo, op)))
        return failure();
      auto res = updateScfForBounds(rewriter, sfo, new_lb, new_ub, newStepInInt,
                                    valueType);
      if (failed(res))
        return failure();
    } else if (auto afo =
                   dyn_cast_if_present<affine::AffineForOp>(containingOp)) {
      std::optional<int64_t> trips = getStaticAffineForTripCountAsInt(afo);
      if (!afo.hasConstantBounds() || !trips || *trips == 0)
        return failure();
      int tripCount = *trips;
      int new_ub = afo.getConstantUpperBound() + addi_operand;
      int new_lb = afo.getConstantLowerBound() + addi_operand;
      int newStepInInt = llvm::divideCeilSigned(new_ub - new_lb, tripCount);
      IRMapping remap;
      op.getResult().replaceAllUsesWith(afo.getInductionVar());
      rewriter.eraseOp(op);
      updateAffineForBounds(afo, new_lb, new_ub, newStepInInt);
    } else
      return failure();

    return success();
  }

private:
};

// Fold arith.index_cast op operating on loop induction variable into loop
// bounds.
struct CanonicalizeArithIndexCastOpOnLoopInductionVar
    : public OpRewritePattern<arith::IndexCastOp> {
  using OpRewritePattern<arith::IndexCastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::IndexCastOp op,
                                PatternRewriter &rewriter) const override {
    Operation *containingOp = nullptr;
    Value var_val = nullptr;

    Value val = op.getOperand();
    if (!val)
      return failure();
    auto ivArg = llvm::dyn_cast_if_present<BlockArgument>(val);
    if (!ivArg)
      return failure();
    if (!isLoopInductionVar(ivArg))
      return failure();
    if (!val.hasOneUse())
      return failure();
    if (op.getResult().use_empty())
      return failure();
    if (auto exec = dyn_cast_if_present<air::ExecuteOp>(op->getParentOp()))
      if (exec->getResult(1).use_empty())
        return failure();
    if (auto containingScfFor =
            dyn_cast_if_present<scf::ForOp>(ivArg.getOwner()->getParentOp())) {
      if (containingScfFor.getInductionVar() != ivArg)
        return failure();
      containingOp = containingScfFor;
      var_val = val;
    } else if (isa<affine::AffineForOp>(ivArg.getOwner()->getParentOp())) {
      // Affine for op only operates on index type.
      return failure();
    } else
      return failure();

    // Cast back all of the loop's bounds to index type.
    auto sfo = dyn_cast_if_present<scf::ForOp>(containingOp);
    if (!getStaticScfForTripCountAsInt(sfo))
      return failure();
    int new_ub = *mlir::getConstantIntValue(sfo.getUpperBound());
    int new_lb = *mlir::getConstantIntValue(sfo.getLowerBound());
    int new_step = *mlir::getConstantIntValue(sfo.getStep());
    auto valueType = op.getResult().getType();
    if (failed(eraseOpFromScfFor(rewriter, sfo, op)))
      return failure();
    auto res =
        updateScfForBounds(rewriter, sfo, new_lb, new_ub, new_step, valueType);
    if (failed(res))
      return failure();

    return success();
  }

private:
};

static bool isFilledOncePerLaunchIteration(scf::ForOp for_op);
static bool readsRefedL2Buffer(air::ChannelPutOp put);

// Whether `forOp` runs at least one trip wherever it runs: it sits, under
// loops of static trip count only, in the then region of an scf.if on its
// upper bound being greater than its lower bound, as guardRunTimeLoops makes.
static bool hasPositiveTripGuard(scf::ForOp forOp) {
  auto step = getConstantIntValue(forOp.getStep());
  if (!step || *step <= 0 || forOp.getUnsignedCmp())
    return false;
  Operation *op = forOp;
  while (auto parent = dyn_cast<scf::ForOp>(op->getParentOp())) {
    if (!air::getStaticScfForTripCountAsInt(parent))
      return false;
    op = parent;
  }
  auto ifOp = dyn_cast<scf::IfOp>(op->getParentOp());
  if (!ifOp || op->getParentRegion() != &ifOp.getThenRegion())
    return false;
  auto cmp = ifOp.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::sgt)
    return false;
  auto same = [](Value a, Value b) {
    if (auto cast = a.getDefiningOp<arith::IndexCastOp>())
      a = cast.getIn();
    if (a == b)
      return true;
    auto ca = getConstantIntValue(a), cb = getConstantIntValue(b);
    return ca && cb && *ca == *cb;
  };
  return same(cmp.getLhs(), forOp.getUpperBound()) &&
         same(cmp.getRhs(), forOp.getLowerBound());
}

struct AIRSpecializeChannelWrapAndStrideInScfFor
    : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  AIRSpecializeChannelWrapAndStrideInScfFor(MLIRContext *ctx,
                                            const DmaBdLimits &limits,
                                            bool &enableRepeatAtHighestDim,
                                            bool &skipZeroStride)
      : OpRewritePattern(ctx), limits(limits), maxNumDims(limits.listDims()),
        maxSize(limits.maxWrap),
        enableRepeatAtHighestDim(enableRepeatAtHighestDim),
        skipZeroStride(skipZeroStride) {}

  // Whether `get` writes an L2 buffer that puts read, at an offset that moves
  // with the loop's induction variable, over a small number of trips, and
  // the puts read it slot by slot: none reads more than one trip's write.
  static bool fillsSlotPerTrip(scf::ForOp forOp, air::ChannelInterface get) {
    auto ty = dyn_cast<BaseMemRefType>(get.getMemref().getType());
    if (!ty || !air::isL2(ty))
      return false;
    auto trips = air::getStaticScfForTripCountAsInt(forOp);
    if (!trips || *trips < 2 || *trips > 8)
      return false;
    Value iv = forOp.getInductionVar();
    auto reaches = [&](Value v) {
      SmallVector<Value> work{v};
      DenseSet<Value> seen;
      while (!work.empty()) {
        Value x = work.pop_back_val();
        if (x == iv)
          return true;
        if (!seen.insert(x).second)
          continue;
        if (Operation *def = x.getDefiningOp())
          def->walk([&](Operation *o) {
            for (Value operand : o->getOperands())
              if (!isa<air::AsyncTokenType>(operand.getType()))
                work.push_back(operand);
          });
      }
      return false;
    };
    if (!llvm::any_of(air::getOffsetsAsValues(get), reaches))
      return false;
    auto volume = [&](air::ChannelInterface op) -> std::optional<int64_t> {
      auto sizes = op.getMixedSizes();
      if (sizes.empty())
        return ty.hasStaticShape() ? std::optional<int64_t>(ty.getNumElements())
                                   : std::nullopt;
      int64_t v = 1;
      for (OpFoldResult sz : sizes) {
        auto c = getConstantIntValue(sz);
        if (!c)
          return std::nullopt;
        v *= *c;
      }
      return v;
    };
    auto slot = volume(get);
    if (!slot)
      return false;
    bool anyPut = false;
    for (Operation *u : get.getMemref().getUsers()) {
      auto put = dyn_cast<air::ChannelPutOp>(u);
      if (!put)
        continue;
      auto v = volume(put);
      if (!v || *v > *slot)
        return false;
      anyPut = true;
    }
    return anyPut;
  }

  LogicalResult matchAndRewrite(scf::ForOp for_op,
                                PatternRewriter &rewriter) const override {
    auto loc = for_op->getLoc();
    auto ctx = for_op->getContext();

    // Check if the loop is the outermost loop in a perfect loop nest
    if (!hasNImpureOps(for_op.getBody(), 1))
      return failure();

    // Check if the loop contains exactly one channel op
    if (llvm::range_size(for_op.getBody()->getOps<air::ChannelInterface>()) !=
        1)
      return failure();
    air::ChannelInterface channel_op =
        *(for_op.getBody()->getOps<air::ChannelInterface>().begin());

    // Do not fold a get that fills a different slot of an L2 buffer each
    // trip while puts drain the buffer. One BD per slot (the unroll below)
    // gives each slot its own lock handshake, so a drained slot refills while
    // the others still drain; a single folded BD would wait for all of them.
    if (isa<air::ChannelGetOp>(channel_op.getOperation()) &&
        fillsSlotPerTrip(for_op, channel_op))
      return failure();

    // A packet destination that changes from trip to trip is no dim of the
    // transfer; one computed in the loop the same way each trip is computed
    // before the folded put, with its offsets.
    Value dest;
    if (auto put = dyn_cast<air::ChannelPutOp>(channel_op.getOperation()))
      dest = put.getDest();
    if (dest && !for_op.isDefinedOutsideOfLoop(dest)) {
      auto isLoopArg = [&](Value v) {
        auto arg = dyn_cast<BlockArgument>(v);
        return arg && arg.getOwner() == for_op.getBody();
      };
      SmallVector<Value> destVals{dest};
      llvm::SetVector<Operation *> destSlice;
      air::getBackwardSliceInRegion(rewriter, &for_op.getRegion(), destVals,
                                    destSlice);
      bool varies = isLoopArg(dest);
      for (Operation *o : destSlice)
        o->walk([&](Operation *nested) {
          varies |= llvm::any_of(nested->getOperands(), isLoopArg);
        });
      if (varies)
        return failure();
    }

    // Fold for loops into channel op's wrap and stride fields
    SmallVector<Value> offsets = air::getOffsetsAsValues(channel_op);
    SmallVector<Value> wraps = air::getSizesAsValues(channel_op);
    SmallVector<Value> strides = air::getStridesAsValues(channel_op);

    // A hardware buffer descriptor has a constant shape per dimension. If the
    // channel op already carries a non-constant wrap or stride (e.g. an
    // IV-dependent transfer size like a causal-triangle (lx+1)*N), folding the
    // loop into it can never produce a legal constant-shape BD. Decline the
    // fold and leave the loop intact so AIRUnrollScfForIntoBDChain can unroll
    // it into a chain of constant-shape descriptors instead.
    auto isNonConst = [](Value v) { return !getConstantIntValue(v); };
    bool runTimeWrap = llvm::any_of(wraps, isNonConst);
    bool runTimeTrips = !air::getStaticScfForTripCountAsInt(for_op);
    if (llvm::any_of(strides, isNonConst))
      return failure();
    // Two exceptions, for an L3 buffer only, where a run-time size can be the
    // shim descriptor's length (with the dims below it one dense run) under
    // a repeat count: a loop with a run-time trip count over a dense run that
    // each trip continues becomes that length, and a static loop whose
    // induction variable reaches neither offsets nor sizes, around such a
    // run-time size, becomes the repeat. A descriptor cannot be of length
    // zero, so the first needs a guard that the loop runs at least once.
    Value iv = for_op.getInductionVar();
    auto ivFree = [&](Value v) {
      return air::getInductionVarCoefficient(v, iv) == 0;
    };
    if (runTimeWrap || runTimeTrips) {
      auto memTy = dyn_cast<BaseMemRefType>(channel_op.getMemref().getType());
      if (skipZeroStride || !memTy || !air::isL3(memTy) ||
          (runTimeWrap && runTimeTrips) ||
          !getConstantIntValue(for_op.getLowerBound()) ||
          !getConstantIntValue(for_op.getStep()))
        return failure();
      if (runTimeTrips && !hasPositiveTripGuard(for_op))
        return failure();
      if (runTimeWrap &&
          (!llvm::all_of(offsets, ivFree) || !llvm::all_of(wraps, ivFree)))
        return failure();
    }

    // With skipZeroStride a loop whose induction variable reaches no offset is
    // folded as a dropped stride-0 dimension: one transfer instead of one per
    // trip. A buffer filled once per launch iteration and re-sent every trip
    // (an A- or B-stationary GEMM tile) needs every send, and a core's get
    // needs every receive, since the core takes each one; leave those loops
    // to AIRUnrollScfForIntoBDChain, which keeps the count.
    if (skipZeroStride) {
      Value iv = for_op.getInductionVar();
      auto reachesIV = [&](Value v) {
        SmallVector<Value> worklist{v};
        llvm::SmallPtrSet<Value, 8> seen;
        while (!worklist.empty()) {
          Value cur = worklist.pop_back_val();
          if (!seen.insert(cur).second)
            continue;
          if (cur == iv)
            return true;
          Operation *def = cur.getDefiningOp();
          if (auto exec = dyn_cast_if_present<air::ExecuteOp>(def))
            for (Operation &child : exec.getChildOps())
              llvm::append_range(worklist, child.getOperands());
          else if (def)
            llvm::append_range(worklist, def->getOperands());
        }
        return false;
      };
      // (A buffer that counts its sends a fill, air.refeed_count, needs every
      // send too, however it is filled.)
      auto put = dyn_cast<air::ChannelPutOp>(channel_op.getOperation());
      if (llvm::none_of(offsets, reachesIV) &&
          ((isa<air::ChannelGetOp>(channel_op) &&
            channel_op->getParentOfType<air::HerdOp>()) ||
           isFilledOncePerLaunchIteration(for_op) ||
           (put && readsRefedL2Buffer(put))))
        return failure();
    }

    OpBuilder b(channel_op);
    auto memrefTy =
        llvm::dyn_cast<BaseMemRefType>(channel_op.getMemref().getType());
    int innerAlignment =
        memrefTy ? air::getDmaInnerElementAlignment(memrefTy, channel_op) : 1;
    (void)canonicalizeWrapAndStrideList(
        b, offsets, wraps, strides,
        air::getTensorVolume(channel_op.getMemref().getType()),
        limits.on(memrefTy), innerAlignment);

    // If empty offsets/sizes/strides, then populate the lists with default
    // values.
    if (offsets.empty() && wraps.empty() && strides.empty())
      populateDefaultWrapsAndStrides(b, channel_op.getMemref(), offsets, wraps,
                                     strides);

    if (runTimeTrips) {
      // Each trip must continue the dense run the trip before it read.
      int64_t run = 1, advance = 0;
      for (auto [o, s] : llvm::zip(offsets, strides)) {
        auto c = air::getInductionVarCoefficient(o, iv);
        if (!c)
          return failure();
        advance += *c * *getConstantIntValue(s);
      }
      for (auto [w, s] : llvm::reverse(llvm::zip(wraps, strides))) {
        int64_t wrap = *getConstantIntValue(w);
        if (wrap > 1 && *getConstantIntValue(s) != run)
          return failure();
        run *= wrap;
      }
      if (advance * *getConstantIntValue(for_op.getStep()) != run)
        return failure();
    }
    if (runTimeWrap) {
      // canonicalizeWrapAndStrideList leaves a list with a run-time size as
      // it is; drop the outer dims of size one at offset zero, as it would,
      // so that the repeat takes the outermost dim.
      while (wraps.size() > 1 && getConstantIntValue(wraps[0]) == 1 &&
             getConstantIntValue(offsets[0]) == 0) {
        offsets.erase(offsets.begin());
        wraps.erase(wraps.begin());
        strides.erase(strides.begin());
      }
    }

    // A run-time size counts as a dim in use.
    auto inUse = [](Value v) {
      auto c = getConstantIntValue(v);
      return !c || *c > 1;
    };
    int numActualWrapDims = llvm::count_if(wraps, inUse);
    // Pre-fold gate. At the maxNumDims boundary, admit only when some
    // parent IV reaches an offset that canonicalize can collapse: offset[0]
    // (outermost) or any offset whose wrap is statically 1 (size-1 dim
    // erased by canonicalize). Memtile pass only (skipZeroStride=true).
    bool admitBoundary = false;
    if (skipZeroStride && maxNumDims >= 0 && numActualWrapDims == maxNumDims) {
      SmallVector<Value> origOffsets = air::getOffsetsAsValues(channel_op);
      SmallVector<Value> origWraps = air::getSizesAsValues(channel_op);
      SmallVector<scf::ForOp> parentForOps;
      Operation *parent = channel_op->getParentOp();
      while (parent) {
        if (auto pf = dyn_cast<scf::ForOp>(parent))
          parentForOps.push_back(pf);
        if (parent == for_op)
          break;
        parent = parent->getParentOp();
      }
      auto reachesIV = [&](Value v, Value iv) -> bool {
        if (v == iv)
          return true;
        Operation *defOp = v.getDefiningOp();
        if (auto exec = dyn_cast_if_present<air::ExecuteOp>(defOp))
          defOp = &exec.getChildOps().front();
        if (defOp && isa<arith::AddIOp>(defOp)) {
          for (Value oper : defOp->getOperands())
            if (oper == iv)
              return true;
        }
        return false;
      };
      for (unsigned i = 0; i < origOffsets.size() && !admitBoundary; ++i) {
        bool slotIsCollapsible = (i == 0);
        if (!slotIsCollapsible && i < origWraps.size())
          if (auto cw = getConstantIntValue(origWraps[i]))
            slotIsCollapsible = (*cw == 1);
        if (!slotIsCollapsible)
          continue;
        for (auto pf : parentForOps)
          if (reachesIV(origOffsets[i], pf.getInductionVar())) {
            admitBoundary = true;
            break;
          }
      }
    }
    int effectiveMax = admitBoundary ? maxNumDims : (maxNumDims - 1);
    if (maxNumDims >= 0 && numActualWrapDims > effectiveMax)
      return failure();

    auto res = foldForLoopNestAsExtendedSizesAndStrides(
        rewriter, for_op.getOperation(), channel_op.getOperation(), offsets,
        wraps, strides, channel_op.getMemref(), limits, skipZeroStride);
    if (res.failed())
      return failure();

    (void)canonicalizeWrapAndStrideList(
        rewriter, offsets, wraps, strides,
        air::getTensorVolume(channel_op.getMemref().getType()),
        limits.on(memrefTy), innerAlignment);

    // Post-fold legality: reject when canonicalize did not bring the active
    // dim count back within maxNumDims. The rejection falls through to
    // AIRUnrollScfForIntoBDChain, which unrolls at the AIR level and
    // preserves per-op paired waits.
    if (maxNumDims >= 0 && llvm::count_if(wraps, inUse) > maxNumDims)
      return failure();

    // Outermost-dimension rebalance (shim only).
    //
    // canonicalizeWrapAndStrideList splits an oversized extent against a
    // single `maxSize` for every dimension, but the outermost shim BD
    // dimension, the iteration count, is narrower than the rest.
    // A fold that lands 1024 iterations as [512, 2, ...] is therefore legal by
    // maxSize and illegal in the slot it occupies, and airrt-to-npu has to
    // split it again. The descriptor is already at the 4-dim limit by then, so
    // that second split overflows to 5 dims and gets unrolled into a chain of
    // one BD per outer iteration: 16 BDs for llama's SwiGLU drain at seq_len
    // 4096, which alone exhausts a shim tile's 16 BD slots and fails the
    // build.
    //
    // Whenever strides[0] == strides[1] * wraps[1] the two outermost dims
    // describe one contiguous iteration space, so the same extent can be
    // re-split as any factor pair. Pick the largest outer factor that fits the
    // outermost bound while keeping strides[0] under the stride cap: [512, 2]
    // becomes [32, 32], legal in place, and the descriptor stays a single BD.
    // Only rebalances descriptors that would otherwise be split downstream, so
    // anything already legal is emitted byte-for-byte as before.
    if (!skipZeroStride && wraps.size() >= 2) {
      const int64_t kOutermostWrapMax = limits.maxIterWrap;
      auto w0 = getConstantIntValue(wraps[0]);
      auto w1 = getConstantIntValue(wraps[1]);
      auto s0 = getConstantIntValue(strides[0]);
      auto s1 = getConstantIntValue(strides[1]);
      // Re-splitting is only address-preserving from the START of the run.
      // The addresses covered are s1 * [(o0+k0)*w1 + (o1+k1)], so the first is
      // s1 * (o0*w1 + o1); after the re-split it is s1 * (o0*b + o1). Those
      // agree only when o0 == 0 -- with a non-zero outer offset, rewriting
      // strides[0] silently moves the base of the DMA region. o1 is required
      // zero too: it indexes within the outer dim's span, and that span
      // changes from w1 to b.
      auto o0 = getConstantIntValue(offsets[0]);
      auto o1 = getConstantIntValue(offsets[1]);
      bool zeroOuterOffsets = o0 && o1 && *o0 == 0 && *o1 == 0;
      if (w0 && w1 && s0 && s1 && zeroOuterOffsets && *w0 > kOutermostWrapMax &&
          *s1 != 0 && *s0 == *s1 * *w1) {
        int64_t total = *w0 * *w1;
        for (int64_t a = kOutermostWrapMax; a >= 1; a--) {
          if (total % a)
            continue;
          int64_t b = total / a;
          if (b > maxSize)
            continue;
          int64_t newS0 = *s1 * b;
          if (!limits.strideFits(newS0))
            continue;
          wraps[0] = arith::ConstantIndexOp::create(rewriter, loc, a);
          wraps[1] = arith::ConstantIndexOp::create(rewriter, loc, b);
          strides[0] = arith::ConstantIndexOp::create(rewriter, loc, newS0);
          break;
        }
      }
    }
    // Whether repeat (i.e. stride = 0) is supported at highest dimension.
    if (enableRepeatAtHighestDim && !wraps.empty()) {
      // Force bump up number of dims to maxNumDims.
      auto zeroIdx = arith::ConstantIndexOp::create(rewriter, loc, 0);
      auto oneIdx = arith::ConstantIndexOp::create(rewriter, loc, 1);
      while ((int)offsets.size() < maxNumDims) {
        offsets.insert(offsets.begin(), zeroIdx);
      }
      while ((int)wraps.size() < maxNumDims) {
        wraps.insert(wraps.begin(), oneIdx);
      }
      while ((int)strides.size() < maxNumDims) {
        strides.insert(strides.begin(), zeroIdx);
      }
      // Stride = 0 means repeat that dimension. If highest dimension (dim 0) is
      // not used, then move the repeat dimension to dim 0, which is the only
      // dim with repeat capability. Else, fall back to unrolling BDs.
      unsigned activeDimsInBetween = 0;
      for (unsigned i = 1; i < strides.size(); i++) {
        auto constWrap = mlir::getConstantIntValue(wraps[i]);
        auto constStride = mlir::getConstantIntValue(strides[i]);
        if (!constStride)
          continue;
        if (!constWrap) {
          // A run-time size is in use.
          if (*constStride)
            activeDimsInBetween++;
          continue;
        }
        if (*constWrap <= 1)
          continue; // Inactive dimension. Continue.
        if (*constStride) {
          // Found active dimension after dim 0. Any subsequent repeat dimension
          // shall not bump to dim 0 anymore.
          activeDimsInBetween++;
          continue;
        }
        // This is a repeat dimension. Start converting offsets, wraps and
        // strides...
        if (mlir::getConstantIntValue(wraps[0]) &&
            *mlir::getConstantIntValue(wraps[0]) == 1 && !activeDimsInBetween) {
          // Dimension 0 is available. Move the repeat dimension i to dimension
          // 0.
          auto tmp = wraps[0];
          wraps[0] = wraps[i];
          wraps[i] = tmp;
          tmp = strides[0];
          strides[0] = strides[i];
          strides[i] = tmp;
          tmp = offsets[0];
          offsets[0] = offsets[i];
          offsets[i] = tmp;
        } else {
          return air::loopUnrollFullWithAsyncTokenPreserved(for_op);
        }
      }
    }

    air::ChannelInterface new_chan_op = nullptr;
    SmallVector<Type, 1> tys;
    if (isAsyncOp(channel_op.getOperation())) {
      tys.push_back(air::AsyncTokenType::get(ctx));
    }
    SmallVector<Value, 1> deps =
        for_op.getOperands().drop_front(for_op.getNumControlOperands());
    // What the transfer waits for from outside the loop, it still waits for.
    for (Value d : air::getAsyncDependenciesFromOp(channel_op))
      if (for_op.isDefinedOutsideOfLoop(d) && !llvm::is_contained(deps, d))
        deps.push_back(d);

    // Hoist any pure ops that the new channel op depends on.
    SmallVector<Value> new_opers = llvm::to_vector(
        llvm::concat<Value>(SmallVector<Value>{channel_op.getMemref()},
                            channel_op.getIndices(), offsets, wraps, strides));
    if (dest)
      new_opers.push_back(dest);
    IRMapping remap;
    llvm::SetVector<Operation *> backwardSlices;
    air::getBackwardSliceInRegion(rewriter, &for_op.getRegion(), new_opers,
                                  backwardSlices);
    for (auto o : backwardSlices) {
      auto cloned = rewriter.clone(*o, remap);
      clearAsyncDependenciesOfAsyncOp(cloned);
      for (auto token : deps)
        addAsyncDependencyIfNew(cloned, token);
      if (auto token = getAsyncTokenFromOp(cloned))
        deps.push_back(token);
    }

    // Create specialized air.channel.put/get.
    if (isa<air::ChannelPutOp>(channel_op))
      new_chan_op = air::ChannelPutOp::create(
          rewriter, loc, tys, deps, channel_op.getChanName(),
          air::lookupOrDefaultRange(channel_op.getIndices(), remap),
          air::lookupOrDefaultRange(channel_op.getMemref(), remap),
          air::lookupOrDefaultRange(offsets, remap),
          air::lookupOrDefaultRange(wraps, remap),
          air::lookupOrDefaultRange(strides, remap),
          /*pad_before=*/nullptr, /*pad_after=*/nullptr);
    else if (isa<air::ChannelGetOp>(channel_op))
      new_chan_op = air::ChannelGetOp::create(
          rewriter, loc, tys, deps, channel_op.getChanName(),
          air::lookupOrDefaultRange(channel_op.getIndices(), remap),
          air::lookupOrDefaultRange(channel_op.getMemref(), remap),
          air::lookupOrDefaultRange(offsets, remap),
          air::lookupOrDefaultRange(wraps, remap),
          air::lookupOrDefaultRange(strides, remap),
          /*pad_before=*/nullptr, /*pad_after=*/nullptr);
    new_chan_op->setAttrs(channel_op->getDiscardableAttrDictionary());
    air::copyPaddingAttributes(channel_op, new_chan_op);
    if (dest)
      cast<air::ChannelPutOp>(new_chan_op.getOperation())
          .getDestMutable()
          .assign(remap.lookupOrDefault(dest));

    // Clear all external uses of for_op before erasing it.
    for (auto res : for_op.getResults()) {
      if (isa<air::AsyncTokenType>(res.getType())) {
        res.replaceAllUsesWith(dyn_cast_if_present<air::AsyncOpInterface>(
                                   new_chan_op.getOperation())
                                   .getAsyncToken());
      }
    }
    rewriter.replaceAllUsesWith(for_op.getInductionVar(),
                                for_op.getLowerBound());
    rewriter.eraseOp(for_op.getOperation());

    return success();
  }

private:
  DmaBdLimits limits;
  int maxNumDims;
  int maxSize;
  bool &enableRepeatAtHighestDim;
  bool &skipZeroStride;
};

// This pattern should be executed after
// AIRSpecializeChannelWrapAndStrideInScfFor. The pattern unrolls any remaining
// scf.for loops that iterates over air.channel.put/get but cannot be converted
// directly to wraps and strides. The unrolled air.channel.put/get ops form a bd
// chain.
// Product of the static trip counts of the scf.for / affine.for loops enclosing
// `op`, up to its launch, segment or herd; nullopt if one is dynamic.
static std::optional<int64_t> tripsWithinHierarchy(Operation *op) {
  Operation *scope = op->getParentOp();
  while (scope && !isa<air::HerdOp, air::SegmentOp, air::LaunchOp>(scope))
    scope = scope->getParentOp();
  return air::getStaticTripCountInRange(op, scope);
}

// Sends into `get`'s channel element per launch iteration: the trip-weighted
// count of the producers whose constant indices name the same element;
// nullopt if any producer's (or the get's) indices are not constant.
static std::optional<int64_t> sendsInto(air::ChannelGetOp get,
                                        air::ChannelOp chan) {
  auto constIndices = [](air::ChannelInterface op) {
    return getConstantIntValues(getAsOpFoldResult(op.getIndices()));
  };
  auto getIdx = constIndices(get);
  if (!getIdx)
    return std::nullopt;
  int64_t sends = 0;
  for (auto producer : air::getChannelPutOpThroughSymbol(chan)) {
    auto putIdx = constIndices(producer);
    if (!putIdx)
      return std::nullopt;
    if (!putIdx->empty() && *putIdx != *getIdx)
      continue;
    auto trips = tripsWithinHierarchy(producer);
    if (!trips)
      return std::nullopt;
    sends += *trips;
  }
  return sends;
}

// True if every buffer `for_op` puts from is written only by channel.gets that
// run once and receive one send per launch iteration: the loop re-sends a
// buffer filled once.
static bool isFilledOncePerLaunchIteration(scf::ForOp for_op) {
  bool any = false, once = true, written = false;
  for_op.getBody()->walk([&](air::ChannelPutOp put) {
    any = true;
    for (Operation *user : put.getMemref().getUsers()) {
      if (isa<air::ChannelPutOp, memref::DeallocOp>(user) ||
          isa<air::ExecuteOp>(user->getParentOp()))
        continue;
      auto get = dyn_cast<air::ChannelGetOp>(user);
      auto chan = get ? air::getChannelDeclarationThroughSymbol(get) : nullptr;
      if (!get || !chan || tripsWithinHierarchy(get) != 1 ||
          sendsInto(get, chan) != 1) {
        once = false;
        return WalkResult::interrupt();
      }
      written = true;
    }
    return WalkResult::advance();
  });
  return any && written && once;
}

// The memtile buffer `put` reads carries air.refeed_count: its sends a fill
// are counted on the buffer, not by its BDs.
static bool readsRefedL2Buffer(air::ChannelPutOp put) {
  Value m = put.getSrcMemref();
  auto ty = dyn_cast<BaseMemRefType>(m.getType());
  if (!ty || !air::isL2(ty))
    return false;
  auto alloc = air::resolveBufferRoot(m).getDefiningOp<memref::AllocOp>();
  return alloc && air::getRefeedCount(alloc) > 1;
}

// True if `for_op` fills a memtile (L2) buffer whose fills are not all read
// the same number of times (one filled once and re-sent several times, the
// others sent once each, say). air-to-aie counts that per fill
// (air::getFillLockCounts) only if each fill is a transfer of its own: left as
// a loop, the trips share one transfer and the buffer falls back to one lock
// count for every fill.
static bool fillsL2BufferReadUnevenly(scf::ForOp for_op) {
  bool uneven = false;
  llvm::SmallDenseSet<Value> seen;
  for_op.getBody()->walk([&](air::ChannelGetOp get) {
    Value buf = get.getMemref();
    auto ty = dyn_cast<BaseMemRefType>(buf.getType());
    if (!ty || !air::isL2(ty) || !seen.insert(buf).second)
      return WalkResult::advance();
    auto fills = air::getFillReadCounts(buf);
    uneven = fills && llvm::any_of(*fills, [&](auto &f) {
               return f.second != fills->front().second;
             });
    return uneven ? WalkResult::interrupt() : WalkResult::advance();
  });
  return uneven;
}

using ShimChannel = std::tuple<int64_t, int64_t, int64_t>;
static FailureOr<SmallVector<ShimChannel>>
shimChannelsOf(air::ChannelInterface op);

// The shim allocation symbols air-to-aie gave a host transfer: `metadata`
// when it is there, else the entry of `metadataArray` the bundle indices pick
// (all of them when the indices are not constants).
static FailureOr<SmallVector<StringRef>>
shimSymbolsOf(air::ChannelInterface op) {
  SmallVector<StringRef> symbols;
  if (auto md = op->getAttrOfType<FlatSymbolRefAttr>("metadata")) {
    symbols.push_back(md.getValue());
  } else if (auto meta = op->getAttrOfType<ArrayAttr>("metadataArray")) {
    SmallVector<Attribute> entries(meta.begin(), meta.end());
    if (getConstantIntValues(getAsOpFoldResult(op.getIndices())) &&
        air::getChannelDeclarationThroughSymbol(op)) {
      auto i = air::getIndexToMetadataArrayFromChannelIndices(
          cast<air::ChannelEndInterface>(op.getOperation()));
      if (!i || *i < 0 || (size_t)*i >= meta.size())
        return failure();
      entries = {meta[*i]};
    }
    for (Attribute a : entries) {
      auto entry = dyn_cast<DictionaryAttr>(a);
      auto base = entry ? entry.getAs<StringAttr>("base") : StringAttr();
      if (!base)
        return failure();
      symbols.push_back(base.getValue());
    }
  }
  return symbols;
}

// maxInterleavedHostTransfers for `put`'s shim channel, in the devices that
// place it: the tile's other channels and the chains their loops in the same
// func could become, and whether the channel carries transfers outside
// `for_op` there. The floor when the channel is not known yet.
static int64_t interleavedChainRoom(scf::ForOp for_op,
                                    air::ChannelInterface put,
                                    const air::DmaBdLimits &limits) {
  auto syms = shimSymbolsOf(put);
  auto module = for_op->getParentOfType<ModuleOp>();
  if (failed(syms) || syms->size() != 1 || !module)
    return air::kMaxInterleavedHostTransfers;
  // Only the devices that place this channel: other devices (another
  // kernel's, in a module of several) use the tile at other times.
  SmallVector<std::pair<AIE::DeviceOp, AIE::ShimDMAAllocationOp>> owners;
  for (auto device : module.getOps<AIE::DeviceOp>())
    if (auto alloc =
            AIE::ShimDMAAllocationOp::getForSymbol(device, syms->front()))
      owners.push_back({device, alloc});
  if (owners.empty())
    return air::kMaxInterleavedHostTransfers;
  using Channel = std::tuple<Operation *, int64_t, int64_t>;
  auto channelOf = [](AIE::ShimDMAAllocationOp a) -> Channel {
    return {a.getTile().getDefiningOp(), int64_t(a.getChannelDir()),
            int64_t(a.getChannelIndex())};
  };
  // Other transfers on the channel in the same program only: another func
  // (another dispatch of a full ELF) runs at other times.
  Operation *program = for_op->getParentOfType<func::FuncOp>();
  if (!program)
    program = module;
  // The channels of `device` a host transfer may be queued on; none when the
  // device does not place it, and failure when that cannot be told.
  auto channelsIn =
      [&](air::ChannelInterface c,
          AIE::DeviceOp device) -> FailureOr<SmallVector<Channel>> {
    auto cs = shimSymbolsOf(c);
    if (failed(cs))
      return failure();
    SmallVector<Channel> out;
    for (StringRef sym : *cs)
      if (auto a = AIE::ShimDMAAllocationOp::getForSymbol(device, sym))
        out.push_back(channelOf(a));
    return out;
  };
  auto isHostTransfer = [](air::ChannelInterface c) {
    auto ty = dyn_cast<BaseMemRefType>(c.getMemref().getType());
    return ty && air::isL3(ty);
  };
  int64_t room = std::numeric_limits<int64_t>::max();
  for (auto &owner : owners) {
    AIE::DeviceOp device = owner.first;
    AIE::ShimDMAAllocationOp own = owner.second;
    SmallVector<Channel> peers;
    for (auto alloc : device.getOps<AIE::ShimDMAAllocationOp>())
      if (alloc.getTile().getDefiningOp() == own.getTile().getDefiningOp() &&
          channelOf(alloc) != channelOf(own) &&
          !llvm::is_contained(peers, channelOf(alloc)))
        peers.push_back(channelOf(alloc));
    bool shared = false;
    program->walk([&](air::ChannelInterface c) {
      if (shared || !isHostTransfer(c) || for_op->isAncestor(c))
        return;
      auto chs = channelsIn(c, device);
      shared = failed(chs) || llvm::is_contained(*chs, channelOf(own));
    });
    // A peer may chain past the floor too, at the same time: count it at the
    // transfers a trip of one of its loops sends, nested loops unrolled.
    SmallVector<int64_t> peerChains(peers.size(), 0);
    program->walk([&](scf::ForOp loop) {
      if (loop == for_op || loop->isAncestor(for_op) ||
          for_op->isAncestor(loop))
        return;
      int64_t n = 0;
      std::optional<Channel> only;
      bool one = true;
      std::function<int64_t(Block *)> perTrip = [&](Block *b) -> int64_t {
        int64_t k = 0;
        for (Operation &o : *b) {
          if (auto c = dyn_cast<air::ChannelInterface>(o)) {
            if (!isHostTransfer(c))
              continue;
            auto chs = channelsIn(c, device);
            if (failed(chs) || chs->size() != 1 || (only && *only != (*chs)[0]))
              one = false;
            else
              only = (*chs)[0];
            k++;
          } else if (auto inner = dyn_cast<scf::ForOp>(o)) {
            auto t = air::getStaticScfForTripCountAsInt(inner);
            k += t.value_or(limits.numBDs) * perTrip(inner.getBody());
          }
        }
        return k;
      };
      n = perTrip(loop.getBody());
      if (!one || !only || n <= air::kMaxInterleavedHostTransfers)
        return;
      for (auto [i, peer] : llvm::enumerate(peers))
        if (peer == *only)
          peerChains[i] = std::max(peerChains[i], n);
    });
    room = std::min(room, air::maxInterleavedHostTransfers(limits.numBDs,
                                                           peerChains, shared));
  }
  return room;
}

// Whether `for_op` sends several host transfers in turn on one channel slot,
// each from an address that moves by a fixed amount every trip (zero for one
// the trips re-send): all of its transfers are puts from L3 with static sizes
// and strides, the loop's static trip count fits a descriptor's iteration
// count, and each transfer leaves the descriptor's iteration dimension free.
// Left as a loop, airrt-to-npu issues it as one task, a chain of one
// descriptor per transfer repeated once per trip. Unrolled, each trip would
// be a task per transfer, and the shim weave, which counts a channel's tasks
// as its progress, would see this channel that many times behind the others.
// The transfers may be pieces of one buffer: the rows of a block whose row
// stride a descriptor cannot hold, say.
static bool isInterleavedHostTransferLoop(scf::ForOp for_op) {
  SmallVector<air::ChannelInterface> chans(
      for_op.getBody()->getOps<air::ChannelInterface>());
  if (chans.size() < 2)
    return false;
  auto trip = air::getStaticScfForTripCountAsInt(for_op);
  auto step = getConstantIntValue(for_op.getStep());
  if (!trip || *trip < 2 || !step)
    return false;
  air::ChannelInterface first = chans.front();
  air::DmaBdLimits limits =
      air::getDmaBdLimits(first.getOperation(), air::MemorySpace::L3);
  if (limits.dims < 0 || *trip > limits.maxIterWrap)
    return false;
  if ((int64_t)chans.size() > air::kMaxInterleavedHostTransfers &&
      (int64_t)chans.size() > interleavedChainRoom(for_op, first, limits))
    return false;
  for (air::ChannelInterface c : chans) {
    auto ty = dyn_cast<BaseMemRefType>(c.getMemref().getType());
    if (!ty || !air::isL3(ty) || !isa<air::ChannelPutOp>(c.getOperation()) ||
        c.getChanName() != first.getChanName() ||
        !llvm::equal(c.getIndices(), first.getIndices(), [](Value a, Value b) {
          auto ca = getConstantIntValue(a);
          return ca && ca == getConstantIntValue(b);
        }))
      return false;
    SmallVector<Value> offsets = air::getOffsetsAsValues(c);
    SmallVector<Value> sizes = air::getSizesAsValues(c);
    SmallVector<Value> strides = air::getStridesAsValues(c);
    int64_t dims = 0, advance = 0;
    for (auto [offset, size, stride] :
         llvm::zip_equal(offsets, sizes, strides)) {
      auto s = getConstantIntValue(size);
      auto st = getConstantIntValue(stride);
      auto coef =
          air::getInductionVarCoefficient(offset, for_op.getInductionVar());
      // (a repeat inside the transfer would not be the chain's)
      if (!s || !st || !coef || (*s > 1 && *st == 0))
        return false;
      dims += *s != 1;
      advance += *coef * *st * *step;
    }
    // The iteration step is counted in 32-bit words.
    int64_t bits = ty.getElementTypeBitWidth();
    if (dims > limits.dims || advance < 0 || (advance * bits) % 32 ||
        !limits.strideFits(limits.bytesToGranules(advance * bits / 8)))
      return false;
  }
  // airrt-to-npu waits for the chain to finish before a loop around it
  // configures the next trip's. A loop around it must then issue every other
  // slot's host sends too: in a nest of the slot's own, the others come only
  // after the whole nest, and the chain cannot finish while the cores that
  // drain it wait for them.
  auto slotOf = [](air::ChannelInterface c) {
    std::string slot = c.getChanName().str();
    for (Value i : c.getIndices()) {
      auto v = getConstantIntValue(i);
      slot += "," + (v ? std::to_string(*v) : std::string("?"));
    }
    return slot;
  };
  auto hostSendSlots = [&](Operation *scope) {
    std::set<std::string> slots;
    scope->walk([&](air::ChannelPutOp put) {
      auto c = cast<air::ChannelInterface>(put.getOperation());
      auto ty = dyn_cast<BaseMemRefType>(c.getMemref().getType());
      if (ty && air::isL3(ty))
        slots.insert(slotOf(c));
    });
    return slots;
  };
  Operation *scope = for_op->getParentOfType<air::LaunchOp>();
  if (!scope)
    scope = for_op->getParentOfType<func::FuncOp>();
  SmallVector<Operation *> outer;
  for (Operation *p = for_op->getParentOp(); p && p != scope;
       p = p->getParentOp())
    if (isa<scf::ForOp>(p))
      outer.push_back(p);
  if (!scope || outer.empty())
    return true;
  std::set<std::string> all = hostSendSlots(scope);
  return llvm::all_of(outer,
                      [&](Operation *p) { return hostSendSlots(p) == all; });
}

struct AIRUnrollScfForIntoBDChain : public OpRewritePattern<scf::ForOp> {
  // Loops at or above `scope` are not counted in the compound trip count. For a
  // rolled tile body these are the inter-tile loops, which are not part of the
  // BD chain.
  AIRUnrollScfForIntoBDChain(MLIRContext *ctx, Operation *scope = nullptr,
                             bool keepInterleavedHostTransfers = false)
      : OpRewritePattern(ctx), scope(scope),
        keepInterleavedHostTransfers(keepInterleavedHostTransfers) {}
  Operation *scope;
  // Keep loops of interleaved host transfers (see
  // isInterleavedHostTransferLoop) for airrt-to-npu to issue as one task.
  bool keepInterleavedHostTransfers;

  LogicalResult matchAndRewrite(scf::ForOp for_op,
                                PatternRewriter &rewriter) const override {
    // Check if the loop contains only air.channel.put/get ops, or pure ops.
    auto containsOnlyAIRChannels = [](Block *block) {
      if (block->getOperations().empty())
        return false;
      for (auto &o : block->getOperations()) {
        if (isa<air::ChannelInterface>(o))
          continue;
        else if (isa<air::WaitAllOp>(o))
          continue;
        else if (air::isPure(&o))
          continue;
        return false;
      }
      return true;
    };

    if (!containsOnlyAIRChannels(for_op.getBody()))
      return failure();

    // A loop with a run-time trip count cannot be unrolled into a BD chain.
    if (!air::getStaticScfForTripCountAsInt(for_op))
      return failure();

    // Check if the loop is ping-pong buffered. Ping-pong buffered loop's body
    // already forms a bd chain.
    int resAsyncTokenCount = 0;
    for (auto resTy : for_op->getResultTypes())
      if (isa<air::AsyncTokenType>(resTy))
        resAsyncTokenCount++;
    if (resAsyncTokenCount > 1)
      return failure();

    // Host buffers sent in turn on one channel become one task repeating a
    // chain of their descriptors (see isInterleavedHostTransferLoop).
    if (keepInterleavedHostTransfers && isInterleavedHostTransferLoop(for_op))
      return failure();

    // Reject unroll of a deeply-nested redundant-repeat cascade: if no
    // enclosing IV reaches any channel offset and the compound trip
    // count reaches the per-channel lock capacity, unrolling would emit
    // K chained identical ops and downstream air-to-aie would set the
    // lock init count to K, breaking per-iter pairing. Leaving the loop
    // intact keeps init=1 with an implicit per-iter BD repeat.
    constexpr int64_t kRedundantUnrollLockLimit = 16;
    auto satMul = [](int64_t a, int64_t b) -> int64_t {
      if (a < 0 || b < 0)
        return -1;
      int64_t prod;
      if (llvm::MulOverflow(a, b, prod) || prod > kRedundantUnrollLockLimit)
        return kRedundantUnrollLockLimit + 1;
      return prod;
    };
    SmallVector<Value> enclosingIVs{for_op.getInductionVar()};
    int64_t compoundTrip =
        air::getStaticScfForTripCountAsInt(for_op).value_or(-1);
    for (Operation *p = for_op->getParentOp(); p; p = p->getParentOp()) {
      if (p == scope || isa<air::HerdOp, air::SegmentOp, air::LaunchOp>(p))
        break;
      if (auto pf = dyn_cast<scf::ForOp>(p)) {
        enclosingIVs.push_back(pf.getInductionVar());
        auto t = air::getStaticScfForTripCountAsInt(pf);
        compoundTrip = t ? satMul(compoundTrip, *t) : -1;
      }
    }
    // True iff `v` transitively depends on some enclosing IV via its
    // def-use chain (handles arith ops, affine.apply, index_cast,
    // air.execute wrappers).
    auto ivReachesValue = [&](Value v) -> bool {
      SmallVector<Value> worklist{v};
      llvm::SmallPtrSet<Value, 8> seen;
      while (!worklist.empty()) {
        Value cur = worklist.pop_back_val();
        if (!seen.insert(cur).second)
          continue;
        for (Value iv : enclosingIVs)
          if (cur == iv)
            return true;
        Operation *def = cur.getDefiningOp();
        if (!def)
          continue;
        if (auto exec = dyn_cast<air::ExecuteOp>(def))
          for (Operation &child : exec.getChildOps())
            for (Value oper : child.getOperands())
              worklist.push_back(oper);
        else
          for (Value oper : def->getOperands())
            worklist.push_back(oper);
      }
      return false;
    };
    bool someIVInOffsets = false;
    for_op.getBody()->walk([&](air::ChannelInterface chan) {
      for (Value off : air::getOffsetsAsValues(chan))
        if (ivReachesValue(off)) {
          someIVInOffsets = true;
          return WalkResult::interrupt();
        }
      return WalkResult::advance();
    });
    // A re-feed loop air-annotate-refeed kept, as its put shares a channel
    // endpoint with another send: one invariant put of a buffer whose sends a
    // fill are counted on it. Unrolled, each trip would take a BD of the
    // channel; as a loop, air-to-aie makes it one task repeating its BD.
    // (Not when its sizes or strides change with the loop.)
    if (!someIVInOffsets) {
      SmallVector<air::ChannelInterface> chans;
      for (auto &o : for_op.getBody()->without_terminator())
        if (auto c = dyn_cast<air::ChannelInterface>(o))
          chans.push_back(c);
      auto put = chans.size() == 1
                     ? dyn_cast<air::ChannelPutOp>(chans[0].getOperation())
                     : air::ChannelPutOp();
      if (put && readsRefedL2Buffer(put) &&
          llvm::none_of(air::getSizesAsValues(put), ivReachesValue) &&
          llvm::none_of(air::getStridesAsValues(put), ivReachesValue))
        return failure();
    }
    // The guard is for a buffer refilled every iteration. A buffer filled once
    // per launch iteration and re-sent every iteration (a B-stationary GEMM
    // tile) needs the unroll: its lock must count the re-sends.
    // Nor when the loop fills a buffer whose fills are read different numbers
    // of times: as a loop, all of its trips would take one lock count.
    if (!someIVInOffsets && compoundTrip >= kRedundantUnrollLockLimit &&
        !isFilledOncePerLaunchIteration(for_op) &&
        !fillsL2BufferReadUnevenly(for_op))
      return failure();

    // Unroll loop; preserve async tokens after unroll.
    return air::loopUnrollFullWithAsyncTokenPreserved(for_op);
  }

private:
};

// Affine for version of the `AIRUnrollScfForIntoBDChain` pattern above.
struct AIRUnrollAffineForIntoBDChain
    : public OpRewritePattern<affine::AffineForOp> {
  using OpRewritePattern<affine::AffineForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(affine::AffineForOp for_op,
                                PatternRewriter &rewriter) const override {
    // Check if the loop contains only air.channel.put/get ops, or pure ops.
    auto containsOnlyAIRChannels = [](Block *block) {
      if (block->getOperations().empty())
        return false;
      for (auto &o : block->getOperations()) {
        if (isa<air::ChannelInterface>(o))
          continue;
        else if (isa<air::WaitAllOp>(o))
          continue;
        else if (air::isPure(&o))
          continue;
        return false;
      }
      return true;
    };

    if (!containsOnlyAIRChannels(for_op.getBody()))
      return failure();

    auto unroll_factor = air::getStaticAffineForTripCountAsInt(for_op);
    if (!unroll_factor)
      return failure(); // Dynamic loop bound.
    (void)loopUnrollFull(for_op);

    return success();
  }

private:
};

struct AIRSpecializeChannelWrapAndStrideInAffineFor
    : public OpRewritePattern<affine::AffineForOp> {
  using OpRewritePattern<affine::AffineForOp>::OpRewritePattern;

  // Wraps are not split here; only the stride limit applies.
  AIRSpecializeChannelWrapAndStrideInAffineFor(MLIRContext *ctx,
                                               const DmaBdLimits &limits)
      : OpRewritePattern(ctx), limits(limits) {
    this->limits.maxWrap = -1;
  }

  LogicalResult matchAndRewrite(affine::AffineForOp for_op,
                                PatternRewriter &rewriter) const override {
    auto loc = for_op->getLoc();
    auto ctx = for_op->getContext();

    // Check if the loop is the outermost loop in a perfect loop nest
    if (!hasNImpureOps(for_op.getBody(), 1))
      return failure();

    // Check if the loop contains exactly one channel op
    if (llvm::range_size(for_op.getBody()->getOps<air::ChannelInterface>()) !=
        1)
      return failure();
    air::ChannelInterface channel_op =
        *(for_op.getBody()->getOps<air::ChannelInterface>().begin());

    // // Fold for loops int channel op's wrap and stride fields
    SmallVector<Value> offsets = air::getOffsetsAsValues(channel_op);
    SmallVector<Value> wraps = air::getSizesAsValues(channel_op);
    SmallVector<Value> strides = air::getStridesAsValues(channel_op);

    // Non-constant wrap/stride can't fold into a constant-shape BD; decline so
    // the loop falls through to AIRUnrollAffineForIntoBDChain (see the scf.for
    // twin above for the rationale).
    auto isNonConst = [](Value v) { return !getConstantIntValue(v); };
    if (llvm::any_of(wraps, isNonConst) || llvm::any_of(strides, isNonConst))
      return failure();

    (void)canonicalizeWrapAndStrideList(
        rewriter, offsets, wraps, strides,
        air::getTensorVolume(channel_op.getMemref().getType()), limits);

    // If empty offsets/sizes/strides, then populate the lists with default
    // values.
    if (offsets.empty() && wraps.empty() && strides.empty())
      populateDefaultWrapsAndStrides(rewriter, channel_op.getMemref(), offsets,
                                     wraps, strides);

    auto res = foldForLoopNestAsExtendedSizesAndStrides(
        rewriter, for_op.getOperation(), channel_op.getOperation(), offsets,
        wraps, strides, channel_op.getMemref(), limits, false);
    if (res.failed())
      return failure();

    (void)canonicalizeWrapAndStrideList(
        rewriter, offsets, wraps, strides,
        air::getTensorVolume(channel_op.getMemref().getType()), limits);

    air::ChannelInterface new_chan_op = nullptr;
    SmallVector<Type, 1> tys;
    if (isAsyncOp(channel_op.getOperation())) {
      tys.push_back(air::AsyncTokenType::get(ctx));
    }
    SmallVector<Value, 1> deps =
        for_op.getOperands().drop_front(for_op.getNumControlOperands());

    // Hoist any pure ops that the new channel op depends on.
    SmallVector<Value> new_opers = llvm::to_vector(
        llvm::concat<Value>(SmallVector<Value>{channel_op.getMemref()},
                            channel_op.getIndices(), offsets, wraps, strides));
    IRMapping remap;
    llvm::SetVector<Operation *> backwardSlices;
    air::getBackwardSliceInRegion(rewriter, &for_op.getRegion(), new_opers,
                                  backwardSlices);
    for (auto o : backwardSlices) {
      auto cloned = rewriter.clone(*o, remap);
      clearAsyncDependenciesOfAsyncOp(cloned);
      for (auto token : deps)
        addAsyncDependencyIfNew(cloned, token);
      if (auto token = getAsyncTokenFromOp(cloned))
        deps.push_back(token);
    }

    // Create specialized air.channel.put/get.
    if (isa<air::ChannelPutOp>(channel_op))
      new_chan_op = air::ChannelPutOp::create(
          rewriter, loc, tys, deps, channel_op.getChanName(),
          air::lookupOrDefaultRange(channel_op.getIndices(), remap),
          air::lookupOrDefaultRange(channel_op.getMemref(), remap),
          air::lookupOrDefaultRange(offsets, remap),
          air::lookupOrDefaultRange(wraps, remap),
          air::lookupOrDefaultRange(strides, remap),
          /*pad_before=*/nullptr, /*pad_after=*/nullptr);
    else if (isa<air::ChannelGetOp>(channel_op))
      new_chan_op = air::ChannelGetOp::create(
          rewriter, loc, tys, deps, channel_op.getChanName(),
          air::lookupOrDefaultRange(channel_op.getIndices(), remap),
          air::lookupOrDefaultRange(channel_op.getMemref(), remap),
          air::lookupOrDefaultRange(offsets, remap),
          air::lookupOrDefaultRange(wraps, remap),
          air::lookupOrDefaultRange(strides, remap),
          /*pad_before=*/nullptr, /*pad_after=*/nullptr);
    new_chan_op->setAttrs(channel_op->getDiscardableAttrDictionary());
    air::copyPaddingAttributes(channel_op, new_chan_op);

    for (auto res : for_op.getResults()) {
      if (isa<air::AsyncTokenType>(res.getType())) {
        res.replaceAllUsesWith(dyn_cast_if_present<air::AsyncOpInterface>(
                                   new_chan_op.getOperation())
                                   .getAsyncToken());
      }
    }
    rewriter.replaceAllUsesWith(
        for_op.getInductionVar(),
        arith::ConstantIndexOp::create(rewriter, loc,
                                       for_op.getConstantLowerBound()));
    rewriter.eraseOp(for_op.getOperation());

    return success();
  }

private:
  DmaBdLimits limits;
};

/// This pattern canonicalizes the offset/size/stride lists of `OpT` channel
/// put/get operations.
///
/// **Main transformations**:
/// 1. Detect whether a "highest-dimension repeat" pattern is active (special
///    case where the highest dimension repeats and requires padding to
///    `maxNumDims`).
/// 2. Canonicalize the wrap-and-stride list by invoking
///    `canonicalizeWrapAndStrideList()`, which normalizes
///    offsets/sizes/strides.
/// 3. If highest-dimension repeat is active, extend the rank of
///    offsets/sizes/strides to `maxNumDims` by inserting zeros/ones.
/// 4. Recreate the `OpT` operation with the canonicalized parameters and
///    replace the original operation.
template <typename OpT>
struct AIRCanonicalizeChannelPutGetOpWrapAndStrideList
    : public OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  AIRCanonicalizeChannelPutGetOpWrapAndStrideList(
      MLIRContext *ctx, const DmaBdLimits &limits,
      bool &enableRepeatAtHighestDim)
      : OpRewritePattern<OpT>(ctx), limits(limits),
        maxNumDims(limits.listDims()),
        enableRepeatAtHighestDim(enableRepeatAtHighestDim) {}

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    // Collect async token types and dependencies if the op is asynchronous.
    SmallVector<Value, 1> deps;
    SmallVector<Type, 1> tys;
    if (isAsyncOp(op)) {
      tys.push_back(air::AsyncTokenType::get(op->getContext()));
      deps = op.getAsyncDependencies();
    }

    // Extract offsets, sizes, and strides from the op. Static entries become
    // constants made through the rewriter, and a match that declines erases
    // the ones it made: left behind, they would be folded away by the driver,
    // which counts that as a change and sweeps the whole region again.
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(op);
    SmallVector<Operation *> made;
    auto materialize = [&](ArrayRef<OpFoldResult> list) {
      SmallVector<Value> values;
      for (OpFoldResult ofr : list) {
        values.push_back(
            getValueOrCreateConstantIndexOp(rewriter, op.getLoc(), ofr));
        if (isa<Attribute>(ofr))
          made.push_back(values.back().getDefiningOp());
      }
      return values;
    };
    auto decline = [&]() {
      for (Operation *c : llvm::reverse(made))
        if (c->use_empty())
          rewriter.eraseOp(c);
      return failure();
    };
    SmallVector<Value> offsets = materialize(op.getMixedOffsets());
    SmallVector<Value> sizes = materialize(op.getMixedSizes());
    SmallVector<Value> strides = materialize(op.getMixedStrides());

    // Detect if highest-dimension repeat logic should be applied.
    // This is true when:
    //  (1) The option enableRepeatAtHighestDim is set,
    //  (2) The stride list is not empty,
    //  (3) The highest (first) stride is 0, indicating repeat dimension,
    //  (4) The highest (first) size is not 1, indicating non-zero repetition.
    // A non-constant highest stride/size (e.g. an IV-dependent transfer) can be
    // neither proven to be a repeat dim (stride 0) nor folded; treat it as
    // "not a repeat" so the op falls through to canonicalizeWrapAndStrideList
    // (which declines on dynamic dims) rather than dereferencing a null
    // optional.
    std::optional<int64_t> frontStride =
        strides.empty() ? std::nullopt : getConstantIntValue(strides.front());
    std::optional<int64_t> frontSize =
        sizes.empty() ? std::nullopt : getConstantIntValue(sizes.front());
    bool highestDimRepeatActive =
        enableRepeatAtHighestDim && !strides.empty() && frontStride &&
        *frontStride == 0 && frontSize && *frontSize != 1;
    // If highest-dimension repeat is active but the op already has the maximum
    // number of dimensions, no rewrite is needed.
    if (highestDimRepeatActive && (int)offsets.size() == maxNumDims) {
      return decline();
    } else {
      // Skip wrap/stride canonicalization when padding is present, as padding
      // requires explicit sizes/strides in the generated DMA BD.
      auto padBeforeCheck =
          op->template getAttrOfType<DenseI32ArrayAttr>("pad_before");
      if (padBeforeCheck)
        return decline();
      // Canonicalize offsets/sizes/strides using a helper function.
      auto memrefTy = llvm::dyn_cast<BaseMemRefType>(op.getMemref().getType());
      int innerAlignment =
          memrefTy ? air::getDmaInnerElementAlignment(memrefTy, op) : 1;
      if (failed(canonicalizeWrapAndStrideList(
              rewriter, offsets, sizes, strides,
              air::getTensorVolume(op.getMemref().getType()),
              limits.on(memrefTy), innerAlignment)))
        return decline();

      // When highest-dimension repeat is active, pad offsets/sizes/strides to
      // match maxNumDims by inserting:
      //  - offset = 0
      //  - size   = 1
      //  - stride = 0
      if (highestDimRepeatActive) {
        auto zeroIdx =
            arith::ConstantIndexOp::create(rewriter, op->getLoc(), 0);
        auto oneIdx = arith::ConstantIndexOp::create(rewriter, op->getLoc(), 1);
        while ((int)offsets.size() < maxNumDims) {
          offsets.insert(offsets.begin() + 1, zeroIdx);
        }
        while ((int)sizes.size() < maxNumDims) {
          sizes.insert(sizes.begin() + 1, oneIdx);
        }
        while ((int)strides.size() < maxNumDims) {
          strides.insert(strides.begin() + 1, zeroIdx);
        }
      }
    }

    // Create a new op with the canonicalized attributes and operands.
    auto attrs = op->getDiscardableAttrDictionary();
    auto padBefore =
        op->template getAttrOfType<DenseI32ArrayAttr>("pad_before");
    auto padAfter = op->template getAttrOfType<DenseI32ArrayAttr>("pad_after");
    // Read before the replacement erases `op`.
    Value dest;
    if constexpr (std::is_same_v<OpT, air::ChannelPutOp>)
      dest = op.getDest();
    auto new_op = rewriter.replaceOpWithNewOp<OpT>(
        op, tys, deps, op.getChanName(), op.getIndices(), op.getMemref(),
        offsets, sizes, strides,
        /*pad_before=*/padBefore, /*pad_after=*/padAfter);
    new_op->setAttrs(attrs);
    if constexpr (std::is_same_v<OpT, air::ChannelPutOp>)
      if (dest)
        new_op.getDestMutable().assign(dest);

    return success();
  }

private:
  DmaBdLimits limits;
  int maxNumDims;
  bool &enableRepeatAtHighestDim;
};

struct BroadcastDetection {

public:
  // Trace dma ops' dependency to loop induction variables
  void getDmaOpLoopDependency(func::FuncOp f) {
    f.walk([&](air::DmaMemcpyNdOp dma_op) {
      // Only a copy into the tiles can be a broadcast: one source, many
      // receivers. Tiles copying out to one place are each a transfer of
      // their own.
      bool intoL1 =
          dma_op.getDstMemref() && air::isL1(llvm::cast<BaseMemRefType>(
                                       dma_op.getDstMemref().getType()));
      if (dma_op->getParentOfType<xilinx::air::HerdOp>() && intoL1) {
        // Start recursively tracing for loop induction variables
        dma_op_history.push_back(dma_op);
        SmallVector<Value, 1> loop_dep_history;
        std::vector<Operation *> op_history;
        traceDependentInductionVar(broadcastCandidates(dma_op),
                                   loop_dep_history, op_history);
        addConditionHerdIds(dma_op, loop_dep_history);
        dma_op_loop_dep_history.push_back(loop_dep_history);
      }
    });
  }

  // The scalars that can make a copy into the tiles differ between cores:
  // those of its access patterns, and of any affine.if around it in the herd.
  // Destination offsets that only pick the receiving core's own slice of a
  // buffer partitioned by tile index are left out: each core stores at the
  // same place in its own slice, so they do not change what the copy carries.
  SmallVector<Value, 1> broadcastCandidates(air::DmaMemcpyNdOp dma_op) {
    SmallVector<Value, 1> candidates;
    auto collect = [&](ArrayRef<OpFoldResult> ofrs, unsigned skip = 0) {
      for (auto [i, ofr] : llvm::enumerate(ofrs))
        if (auto v = dyn_cast_if_present<Value>(ofr); v && i >= skip)
          candidates.push_back(v);
    };
    auto memcpy = cast<MemcpyInterface>(dma_op.getOperation());
    if (memcpy.getSrcMemref()) {
      collect(memcpy.getMixedSrcOffsets());
      collect(memcpy.getMixedSrcSizes());
      collect(memcpy.getMixedSrcStrides());
    }
    if (memcpy.getDstMemref()) {
      collect(memcpy.getMixedDstOffsets(), air::dmaDstOwnSliceDims(dma_op));
      collect(memcpy.getMixedDstSizes());
      collect(memcpy.getMixedDstStrides());
    }
    if (auto aif = dma_op->getParentOfType<affine::AffineIfOp>())
      if (aif->getParentOfType<air::HerdOp>())
        candidates.append(aif->operand_begin(), aif->operand_end());
    return candidates;
  }

  // A dma under a condition on the herd ids runs only on the cores that meet
  // it, so it varies with those ids even when its operands do not.
  void addConditionHerdIds(air::DmaMemcpyNdOp dma_op,
                           SmallVector<Value, 1> &deps) {
    auto herd = dma_op->getParentOfType<air::HerdOp>();
    SmallVector<Value> worklist;
    for (Operation *p = dma_op->getParentOp(); p && p != herd;
         p = p->getParentOp()) {
      if (auto ifOp = dyn_cast<scf::IfOp>(p))
        worklist.push_back(ifOp.getCondition());
      else if (auto ifOp = dyn_cast<affine::AffineIfOp>(p))
        worklist.append(ifOp->operand_begin(), ifOp->operand_end());
    }
    llvm::SmallPtrSet<Value, 8> seen;
    while (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      if (llvm::is_contained(herd.getIds(), v)) {
        deps.push_back(v);
        continue;
      }
      if (Operation *def = v.getDefiningOp())
        if (herd->isProperAncestor(def))
          worklist.append(def->operand_begin(), def->operand_end());
    }
  }

  // Detect boradcast opportunity based on dependency to loops
  void broadcastDetection() {
    for (unsigned i = 0; i < dma_op_history.size(); i++) {
      auto dma_op = dma_op_history[i];
      SmallVector<Value, 1> loop_dep_history = dma_op_loop_dep_history[i];
      air::HerdOp hl_op = nullptr;
      bool isVariantWrtHerdRows = false;
      bool isVariantWrtHerdCols = false;
      // Create an affine set to represent the broadcast pattern
      auto ctx = dma_op->getContext();
      for (auto v : loop_dep_history) {
        // Check row-wise or col-wise broadcastable based on variance wrt herd
        // dimensions.
        if (getHerdArgOwner(v)) {
          hl_op = getHerdArgOwner(v);
          if (v == hl_op.getIds()[0]) {
            isVariantWrtHerdRows = true;
          }
          if (v == hl_op.getIds()[1]) {
            isVariantWrtHerdCols = true;
          }
        }
      }

      if (!hl_op) {
        // If dma op is completely independent of the parent herd induction
        // vars, then it is broadcastable either row or column wise.
        hl_op = dma_op->getParentOfType<air::HerdOp>();
        isVariantWrtHerdRows = false;
        isVariantWrtHerdCols = false;
      }

      auto numColsOp = dyn_cast_if_present<arith::ConstantIndexOp>(
          hl_op.getSizeOperands()[1].getDefiningOp());
      auto numCols = numColsOp.value();
      auto numRowsOp = dyn_cast_if_present<arith::ConstantIndexOp>(
          hl_op.getSizeOperands()[0].getDefiningOp());
      auto numRows = numRowsOp.value();
      if (isVariantWrtHerdRows && !isVariantWrtHerdCols) {
        if (numCols > 1) {
          SmallVector<AffineExpr, 5> constraints{
              getAffineDimExpr(0, ctx) - getAffineSymbolExpr(0, ctx),
              getAffineDimExpr(1, ctx), numCols - 1 - getAffineDimExpr(1, ctx),
              getAffineSymbolExpr(0, ctx),
              numRows - 1 - getAffineSymbolExpr(0, ctx)};
          SmallVector<bool, 5> eqflags{true, false, false, false, false};
          auto int_set = IntegerSet::get(2, 1, constraints, eqflags);
          dma_op->setAttr("broadcast_pattern",
                          mlir::IntegerSetAttr::get(int_set));
        }
      } else if (!isVariantWrtHerdRows && isVariantWrtHerdCols) {
        if (numRows > 1) {
          SmallVector<AffineExpr, 5> constraints{
              getAffineDimExpr(0, ctx), numRows - 1 - getAffineDimExpr(0, ctx),
              getAffineDimExpr(1, ctx) - getAffineSymbolExpr(0, ctx),
              getAffineSymbolExpr(0, ctx),
              numCols - 1 - getAffineSymbolExpr(0, ctx)};
          SmallVector<bool, 5> eqflags{false, false, true, false, false};
          auto int_set = IntegerSet::get(2, 1, constraints, eqflags);
          dma_op->setAttr("broadcast_pattern",
                          mlir::IntegerSetAttr::get(int_set));
        }
      } else if (!isVariantWrtHerdRows && !isVariantWrtHerdCols) {
        // If a dma op is independent of herd induction vars, then we broadcast
        // it to every core in the herd.
        if (numRows == 1 && numCols == 1)
          continue;
        else if (numRows > 1 && numCols == 1) {
          SmallVector<AffineExpr, 5> constraints{
              getAffineDimExpr(0, ctx), numRows - 1 - getAffineDimExpr(0, ctx),
              getAffineDimExpr(1, ctx) - getAffineSymbolExpr(0, ctx),
              getAffineSymbolExpr(0, ctx),
              numCols - 1 - getAffineSymbolExpr(0, ctx)};
          SmallVector<bool, 5> eqflags{false, false, true, false, false};
          auto int_set = IntegerSet::get(2, 1, constraints, eqflags);
          dma_op->setAttr("broadcast_pattern",
                          mlir::IntegerSetAttr::get(int_set));
        } else if (numRows == 1 && numCols > 1) {
          SmallVector<AffineExpr, 5> constraints{
              getAffineDimExpr(0, ctx) - getAffineSymbolExpr(0, ctx),
              getAffineDimExpr(1, ctx), numCols - 1 - getAffineDimExpr(1, ctx),
              getAffineSymbolExpr(0, ctx),
              numRows - 1 - getAffineSymbolExpr(0, ctx)};
          SmallVector<bool, 5> eqflags{true, false, false, false, false};
          auto int_set = IntegerSet::get(2, 1, constraints, eqflags);
          dma_op->setAttr("broadcast_pattern",
                          mlir::IntegerSetAttr::get(int_set));
        } else {
          // Broadcast to a 2d array of cores
          SmallVector<AffineExpr, 6> constraints{
              getAffineDimExpr(0, ctx),
              numRows - 1 - getAffineDimExpr(0, ctx),
              getAffineDimExpr(1, ctx),
              numCols - 1 - getAffineDimExpr(1, ctx),
              getAffineSymbolExpr(0, ctx),
              -getAffineSymbolExpr(0, ctx)};
          SmallVector<bool, 5> eqflags{false, false, false,
                                       false, false, false};
          auto int_set = IntegerSet::get(2, 1, constraints, eqflags);
          dma_op->setAttr("broadcast_pattern",
                          mlir::IntegerSetAttr::get(int_set));
        }
      }
    }
  }

  void runBroadcastPattern(func::FuncOp funcOp) {
    // Trace dma ops' dependency to loop induction variables
    // This info will be used for broadcast detection
    getDmaOpLoopDependency(funcOp);
    broadcastDetection();
  }

private:
  // DMA dependency to loop induction variables
  std::vector<MemcpyInterface> dma_op_history;
  SmallVector<SmallVector<Value, 1>, 1> dma_op_loop_dep_history;
};

class AIRHoistDmaInAccumPattern
    : public xilinx::air::impl::AIRHoistDmaInAccumPatternBase<
          AIRHoistDmaInAccumPattern> {

public:
  AIRHoistDmaInAccumPattern() = default;
  AIRHoistDmaInAccumPattern(const AIRHoistDmaInAccumPattern &pass){};

  void runOptPatterns(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();
    RewritePatternSet patterns(&getContext());
    patterns.insert<HoistDmaInAccumPattern>(ctx);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  void runOnOperation() override {
    auto module = getOperation();
    SmallVector<func::FuncOp, 4> funcOps;
    module.walk([&](func::FuncOp op) { funcOps.push_back(op); });
    for (auto f : funcOps)
      runOptPatterns(f);
  }

private:
};

class AIRBroadcastDetection
    : public xilinx::air::impl::AIRBroadcastDetectionBase<
          AIRBroadcastDetection> {

public:
  AIRBroadcastDetection() = default;
  AIRBroadcastDetection(const AIRBroadcastDetection &pass){};

  void runOnOperation() override {
    BroadcastDetection proc;
    auto module = getOperation();
    SmallVector<func::FuncOp, 4> funcOps;
    module.walk([&](func::FuncOp op) { funcOps.push_back(op); });
    for (auto f : funcOps)
      proc.runBroadcastPattern(f);
  }

private:
};

class AIRAnnotateFrontAndBackOpsInForPattern
    : public xilinx::air::impl::AIRAnnotateFrontAndBackOpsInForPatternBase<
          AIRAnnotateFrontAndBackOpsInForPattern> {

public:
  AIRAnnotateFrontAndBackOpsInForPattern() = default;
  AIRAnnotateFrontAndBackOpsInForPattern(
      const AIRAnnotateFrontAndBackOpsInForPattern &pass){};

  void runOptPatterns(func::FuncOp funcOp) {
    RewritePatternSet patterns(&getContext());
    populateAIRAnnotateFrontAndBackOpsInForPatterns(patterns);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  void runOnOperation() override {
    auto module = getOperation();
    SmallVector<func::FuncOp, 4> funcOps;
    module.walk([&](func::FuncOp op) { funcOps.push_back(op); });
    for (auto f : funcOps)
      runOptPatterns(f);
  }

private:
};

class AIRHoistMemallocInForPattern
    : public xilinx::air::impl::AIRHoistMemallocInForPatternBase<
          AIRHoistMemallocInForPattern> {

public:
  AIRHoistMemallocInForPattern() = default;
  AIRHoistMemallocInForPattern(const AIRHoistMemallocInForPattern &pass){};

  void runOptPatterns(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();
    RewritePatternSet patterns(&getContext());
    patterns.insert<HoistMemallocInForPattern>(ctx);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  void runOnOperation() override {
    auto module = getOperation();
    SmallVector<func::FuncOp, 4> funcOps;
    module.walk([&](func::FuncOp op) { funcOps.push_back(op); });
    for (auto f : funcOps)
      runOptPatterns(f);
  }

private:
};

class AIRConstructPingPongDependencyPattern
    : public xilinx::air::impl::AIRConstructPingPongDependencyPatternBase<
          AIRConstructPingPongDependencyPattern> {

public:
  AIRConstructPingPongDependencyPattern() = default;
  AIRConstructPingPongDependencyPattern(
      const AIRConstructPingPongDependencyPattern &pass){};

  void runOptPatterns(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();
    RewritePatternSet patterns(&getContext());
    patterns.insert<ConstructPingPongDependencyPattern>(ctx);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  void runOnOperation() override {
    auto module = getOperation();
    SmallVector<func::FuncOp, 4> funcOps;
    module.walk([&](func::FuncOp op) { funcOps.push_back(op); });
    for (auto f : funcOps)
      runOptPatterns(f);
  }

private:
};

class AIRUnrollLoopForPipeliningPattern
    : public xilinx::air::impl::AIRUnrollLoopForPipeliningPatternBase<
          AIRUnrollLoopForPipeliningPattern> {

public:
  AIRUnrollLoopForPipeliningPattern() = default;
  AIRUnrollLoopForPipeliningPattern(
      const AIRUnrollLoopForPipeliningPattern &pass){};

  void runOnOperation() override {
    auto module = getOperation();
    module.walk([&](scf::ForOp for_op) {
      // Check if loop is the target
      if (for_op->hasAttr("unroll")) {
        uint64_t unroll_factor =
            for_op->getAttrOfType<IntegerAttr>("unroll").getInt();
        auto annotateFn = [](unsigned i, Operation *op, OpBuilder b) {
          op->setAttr("unrolled_iteration", b.getI32IntegerAttr(i));
        };
        OpBuilder builder(for_op);
        if (failed(air::loopUnrollByFactorWithAsyncTokenPreserved(
                for_op, unroll_factor, annotateFn)))
          signalPassFailure();
      }
    });
  }

private:
};

// Convert any air.herd op within an scf.for loop body to be strictly async wrt
// other async ops in the loop body.
struct MakeHerdOpAsyncInScfForLoopPattern
    : public OpRewritePattern<air::HerdOp> {
  using OpRewritePattern<air::HerdOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(air::HerdOp herdOp,
                                PatternRewriter &rewriter) const override {
    auto forOp = dyn_cast_if_present<scf::ForOp>(herdOp->getParentOp());
    if (!forOp)
      return failure();
    auto loopCarriedToken = getLoopCarriedTokenFromScfOp(forOp, "argument");
    if (herdOp.getAsyncDependencies().size() == 1 &&
        herdOp.getAsyncDependencies().front() == loopCarriedToken &&
        herdOp.getAsyncToken().use_empty())
      return failure();
    clearAsyncDependenciesOfAsyncOp(herdOp);
    herdOp.addAsyncDependency(loopCarriedToken);
    if (!herdOp.getAsyncToken().use_empty())
      herdOp.getAsyncToken().replaceAllUsesWith(loopCarriedToken);
    return success();
  }

private:
};

class AIRHoistOpsNotUsingPingPongPattern
    : public xilinx::air::impl::AIRHoistOpsNotUsingPingPongPatternBase<
          AIRHoistOpsNotUsingPingPongPattern> {

public:
  AIRHoistOpsNotUsingPingPongPattern() = default;
  AIRHoistOpsNotUsingPingPongPattern(
      const AIRHoistOpsNotUsingPingPongPattern &pass){};

  void runOptPatterns(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();
    RewritePatternSet patterns(&getContext());
    patterns.insert<HoistOpsNotUsingPingPongPattern,
                    MakeHerdOpAsyncInScfForLoopPattern>(ctx);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  void runOnOperation() override {
    auto module = getOperation();
    SmallVector<func::FuncOp, 4> funcOps;
    module.walk([&](func::FuncOp op) { funcOps.push_back(op); });
    for (auto f : funcOps)
      runOptPatterns(f);
  }

private:
};

class AIRPingPongTransformationPattern
    : public xilinx::air::impl::AIRPingPongTransformationPatternBase<
          AIRPingPongTransformationPattern> {

public:
  AIRPingPongTransformationPattern() = default;
  AIRPingPongTransformationPattern(
      const AIRPingPongTransformationPattern &pass){};
  AIRPingPongTransformationPattern(
      const AIRPingPongTransformationPatternOptions &options)
      : AIRPingPongTransformationPatternBase(options) {}

  void runIsolateScfForOpForPingPong(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();
    RewritePatternSet patterns(&getContext());
    patterns.insert<HoistOpsNotUsingPingPongPattern,
                    MakeHerdOpAsyncInScfForLoopPattern>(ctx);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  void runOpAnnotationPatterns(func::FuncOp funcOp) {
    RewritePatternSet patterns(&getContext());
    populateAIRAnnotateFrontAndBackOpsInForPatterns(patterns);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  void runHoistMemallocPatterns(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();
    RewritePatternSet patterns(&getContext());
    patterns.insert<HoistMemallocInForPattern>(ctx);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  void runConstructPingPongDependencyPatterns(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();
    RewritePatternSet patterns(&getContext());
    patterns.insert<ConstructPingPongDependencyPattern>(ctx);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  void runLoopUnroll(func::FuncOp funcOp) {
    funcOp.walk([&](scf::ForOp for_op) {
      // Check if loop is the target
      if (for_op->hasAttr("unroll")) {
        uint64_t unroll_factor =
            for_op->getAttrOfType<IntegerAttr>("unroll").getInt();
        auto annotateFn = [](unsigned i, Operation *op, OpBuilder b) {
          op->setAttr("unrolled_iteration", b.getI32IntegerAttr(i));
        };
        // When the trip count is provably divisible by the unroll factor (e.g.
        // a runtime `2*J2` bound unrolled by 2), MLIR still emits a zero-trip
        // runtime epilogue because it cannot statically prove divisibility.
        // That dead remainder lowers to never-filled DMA BD ring slots and
        // corrupts the count-free ring locks, so erase it.
        bool divisible =
            air::isTripCountDivisibleByFactor(for_op, unroll_factor);
        auto info = loopUnrollByFactor(for_op, unroll_factor, annotateFn);
        if (succeeded(info) && divisible && info->epilogueLoopOp) {
          scf::ForOp epi = *info->epilogueLoopOp;
          for (auto [res, init] :
               llvm::zip(epi.getResults(), epi.getInitArgs()))
            res.replaceAllUsesWith(init);
          epi.erase();
        }
      }
    });
  }

  void runCleanUpAttrs(func::FuncOp funcOp) {
    funcOp.walk([&](Operation *op) {
      // Check if loop is the target
      op->removeAttr("unroll");
      op->removeAttr("hoist_alloc");
      op->removeAttr("hoist_alloc_once");
      op->removeAttr("unrolled_iteration");
      op->removeAttr("isolated");
      op->removeAttr("ping_pong");
      op->removeAttr("producer");
      op->removeAttr("consumer");
      op->removeAttr("async_front");
      op->removeAttr("async_back");
    });
  }

  void shareResidentRings(func::FuncOp funcOp) {
    auto pushUnique = [](auto &vec, auto entry) {
      if (!llvm::is_contained(vec, entry))
        vec.push_back(entry);
    };
    // The channel declaration `g` reads from, or null.
    auto getDecl = [](air::ChannelGetOp g) -> Operation * {
      auto d = air::getChannelDeclarationThroughSymbol(
          cast<air::ChannelInterface>(g.getOperation()));
      return d ? d.getOperation() : nullptr;
    };
    auto isMarked = [](Operation *decl) {
      return decl && decl->hasAttr("air.shared_resident_ring");
    };
    // The set of channel declarations the loop's gets target, sorted for stable
    // comparison and deduplicated. Chains are keyed on this so two loops merge
    // only when they re-read the SAME streams -- loops reading different
    // channels are never merged together (even if their buffer shapes
    // coincide).
    auto channelSet = [&](scf::ForOp forOp) {
      SmallVector<Operation *> decls;
      for (auto g : forOp.getBody()->getOps<air::ChannelGetOp>())
        if (auto *d = getDecl(g); d && !llvm::is_contained(decls, d))
          decls.push_back(d);
      llvm::sort(decls);
      return decls;
    };
    // A constructed ping-pong loop (exactly 4 ping-pong async tokens) whose
    // ring is shareable. The ping-pong ring rotates over ALL the loop's buffers
    // as one unit, so it can only be shared when EVERY get in the loop targets
    // a marked channel -- a loop mixing marked and unmarked gets is left
    // untouched (the opt-in stays honest; an unmarked channel is never
    // rewired).
    auto isMarkedRingLoop = [&](scf::ForOp forOp) -> bool {
      if (forOp.getNumResults() != 4)
        return false;
      bool any = false;
      for (auto g : forOp.getBody()->getOps<air::ChannelGetOp>()) {
        if (!isMarked(getDecl(g)))
          return false;
        any = true;
      }
      return any;
    };
    // Ring buffers read by the loop, in channel.get program order.
    auto ringBuffers = [&](scf::ForOp forOp) {
      SmallVector<Value> bufs;
      for (auto g : forOp.getBody()->getOps<air::ChannelGetOp>())
        pushUnique(bufs, g.getDstMemref());
      return bufs;
    };

    // Collect, per (block, channel-set), the ordered chain of ring loops.
    struct Chain {
      Block *block;
      SmallVector<Operation *> channels;
      SmallVector<scf::ForOp> loops;
    };
    SmallVector<Chain> chains;
    funcOp.walk([&](scf::ForOp forOp) {
      if (!isMarkedRingLoop(forOp))
        return;
      SmallVector<Operation *> channels = channelSet(forOp);
      Chain *dst = nullptr;
      for (auto &c : chains)
        if (c.block == forOp->getBlock() && c.channels == channels) {
          dst = &c;
          break;
        }
      if (!dst)
        chains.push_back({forOp->getBlock(), channels, {forOp}});
      else
        dst->loops.push_back(forOp);
    });

    for (auto &chainRec : chains) {
      auto &chain = chainRec.loops;
      if (chain.size() < 2)
        continue;
      // Owner buffers define the shared ring; all followers must match in count
      // and element type, position-by-position, or we bail on this chain.
      SmallVector<Value> ownerBufs = ringBuffers(chain[0]);
      bool ok = !ownerBufs.empty();
      for (unsigned k = 1; k < chain.size() && ok; k++) {
        auto fb = ringBuffers(chain[k]);
        if (fb.size() != ownerBufs.size()) {
          ok = false;
          break;
        }
        for (unsigned i = 0; i < fb.size(); i++)
          if (fb[i].getType() != ownerBufs[i].getType())
            ok = false;
      }
      if (!ok)
        continue;

      // The follower deallocs free the shared ring at the end; the owner's (and
      // any middle loop's) deallocs would double-free, so drop them. Collect
      // the dealloc-executes of every loop EXCEPT the last before any rewrite.
      auto deallocExecsOf = [&](ArrayRef<Value> bufs) {
        SmallVector<Operation *> execs;
        for (auto b : bufs)
          for (auto *u : b.getUsers())
            if (isa<memref::DeallocOp>(u))
              if (auto *p = u->getParentOp())
                if (isa<air::ExecuteOp>(p))
                  pushUnique(execs, p);
        return execs;
      };
      SmallVector<Operation *> deadDeallocs = deallocExecsOf(ownerBufs);
      for (unsigned k = 1; k + 1 < chain.size(); k++)
        for (auto *d : deallocExecsOf(ringBuffers(chain[k])))
          pushUnique(deadDeallocs, d);

      // Merge each follower onto the owner's ring.
      SmallVector<Operation *> deadAllocs;
      for (unsigned k = 1; k < chain.size(); k++) {
        auto followerBufs = ringBuffers(chain[k]);
        for (auto b : followerBufs)
          if (auto *def = b.getDefiningOp())
            pushUnique(deadAllocs, def);
        // Capture the wait_all (if any) that seeds this follower's init args;
        // it becomes dead once we rechain the iter args.
        for (auto init : chain[k].getInitArgs())
          if (auto *def = init.getDefiningOp())
            if (isa<air::WaitAllOp>(def))
              pushUnique(deadAllocs, def);
        // Reuse the owner's physical buffers.
        for (unsigned i = 0; i < followerBufs.size(); i++)
          followerBufs[i].replaceAllUsesWith(ownerBufs[i]);
        // Continue the ring rotation from the previous loop's results.
        chain[k].getInitArgsMutable().assign(chain[k - 1].getResults());
      }

      // Drop the now-dead duplicate allocs and deallocs.
      Value doneTok = chain.back().getResult(1);
      for (auto *d : deadDeallocs) {
        d->getResult(0).replaceAllUsesWith(doneTok);
        d->erase();
      }
      // Erase dead allocs / wait_alls to fixpoint (they form a token chain).
      bool changed = true;
      while (changed) {
        changed = false;
        SmallVector<Operation *> still;
        for (auto *a : deadAllocs) {
          if (a->use_empty()) {
            a->erase();
            changed = true;
          } else
            still.push_back(a);
        }
        deadAllocs = still;
      }
    }
  }

  void runOnOperation() override {
    auto module = getOperation();
    SmallVector<func::FuncOp, 4> funcOps;
    module.walk([&](func::FuncOp op) { funcOps.push_back(op); });
    for (auto f : funcOps)
      runIsolateScfForOpForPingPong(f);
    for (auto f : funcOps)
      runOpAnnotationPatterns(f);
    LLVM_DEBUG(llvm::dbgs() << "After annotation:\n" << module << "\n");
    // Move core scratch buffers out of their loops before the unroll, so
    // that they are not duplicated.
    for (auto f : funcOps) {
      RewritePatternSet patterns(&getContext());
      patterns.insert<HoistMemallocInForPattern>(f.getContext(),
                                                 "hoist_alloc_once");
      (void)applyPatternsGreedily(f, std::move(patterns));
    }
    for (auto f : funcOps)
      runLoopUnroll(f);
    LLVM_DEBUG(llvm::dbgs() << "After unroll:\n" << module << "\n");
    for (auto f : funcOps)
      runHoistMemallocPatterns(f);
    LLVM_DEBUG(llvm::dbgs() << "After hoist:\n" << module << "\n");
    for (auto f : funcOps)
      runConstructPingPongDependencyPatterns(f);
    LLVM_DEBUG(llvm::dbgs() << "After construct:\n" << module << "\n");
    for (auto f : funcOps)
      shareResidentRings(f);
    LLVM_DEBUG(llvm::dbgs() << "After share-resident-rings:\n"
                            << module << "\n");
    for (auto f : funcOps)
      runCleanUpAttrs(f);
  }

private:
};

class AIRLabelScfForLoopForPingPongPattern
    : public xilinx::air::impl::AIRLabelScfForLoopForPingPongPatternBase<
          AIRLabelScfForLoopForPingPongPattern> {

public:
  AIRLabelScfForLoopForPingPongPattern() = default;
  AIRLabelScfForLoopForPingPongPattern(
      const AIRLabelScfForLoopForPingPongPattern &pass){};

  void runOptPatterns(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();
    RewritePatternSet patterns(&getContext());
    // Use the clOmitMemorySpace option from the pass. The L1 budget comes from
    // the target model when a device was named; 0 leaves the check off.
    uint64_t l1Budget = 0;
    if (!clDevice.empty()) {
      if (auto dev = AIE::symbolizeAIEDevice(clDevice))
        l1Budget = AIE::getTargetModel(*dev).getLocalMemorySize();
      else {
        funcOp.emitOpError("Invalid aie.device option: ") << clDevice;
        signalPassFailure();
        return;
      }
    }
    patterns.insert<LabelScfForLoopForPingPongPattern>(ctx, clOmitMemorySpace,
                                                       l1Budget);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  void runOnOperation() override {
    auto module = getOperation();
    SmallVector<func::FuncOp, 4> funcOps;
    module.walk([&](func::FuncOp op) { funcOps.push_back(op); });
    for (auto f : funcOps)
      runOptPatterns(f);
  }

private:
};

// Like applyPatternsGreedily(region), but also works on a region that is not
// isolated from above, such as an scf.for body. Ops outside the region are not
// rewritten.
static void
applyPatternsGreedilyInRegion(Region &region,
                              const FrozenRewritePatternSet &patterns,
                              bool *changed = nullptr) {
  if (region.getParentOp()->hasTrait<OpTrait::IsIsolatedFromAbove>()) {
    (void)applyPatternsGreedily(region, patterns, GreedyRewriteConfig(),
                                changed);
    return;
  }
  SmallVector<Operation *> ops;
  region.walk<WalkOrder::PreOrder>([&](Operation *op) { ops.push_back(op); });
  GreedyRewriteConfig config;
  config.setScope(&region);
  config.setStrictness(GreedyRewriteStrictness::AnyOp);
  (void)applyOpPatternsGreedily(ops, patterns, config, changed);
}

static void applyPatternsGreedilyInRegion(Region &region,
                                          RewritePatternSet &&patterns) {
  applyPatternsGreedilyInRegion(region,
                                FrozenRewritePatternSet(std::move(patterns)));
}

LogicalResult AIRSpecializeChannelWrapAndStrideImpl(
    Region *region, const DmaBdLimits &limits,
    bool enableForLoopUnrolling = true, bool enableRepeatAtHighestDim = false,
    bool skipZeroStride = false, bool keepInterleavedHostTransfers = false) {
  MLIRContext *ctx = region->getContext();
  RewritePatternSet preproc_patterns(ctx);
  preproc_patterns
      .insert<UnrollScfParallel, CanonicalizeAffineApplyOnLoopInductionVar,
              CanonicalizeArithMuliOpOnLoopInductionVar,
              CanonicalizeArithAddiOpOnLoopInductionVar,
              CanonicalizeArithIndexCastOpOnLoopInductionVar>(ctx);
  // Canonicalize constant operands in affine.apply.
  mlir::affine::AffineApplyOp::getCanonicalizationPatterns(preproc_patterns,
                                                           ctx);
  air::WaitAllOp::getCanonicalizationPatterns(preproc_patterns, ctx);
  air::ExecuteOp::getCanonicalizationPatterns(preproc_patterns, ctx);
  applyPatternsGreedilyInRegion(*region, std::move(preproc_patterns));

  // Canonicalize wrap and stride list to remove redundant dimensions
  RewritePatternSet preproc_wns_patterns(ctx);
  populateAIRCanonicalizeChannelWrapAndStridePatterns(
      preproc_wns_patterns, limits, enableRepeatAtHighestDim);
  applyPatternsGreedilyInRegion(*region, std::move(preproc_wns_patterns));

  RewritePatternSet patterns(ctx);
  patterns.insert<CanonicalizeAffineApplyOnLoopInductionVar,
                  CanonicalizeArithMuliOpOnLoopInductionVar,
                  CanonicalizeArithAddiOpOnLoopInductionVar,
                  CanonicalizeArithIndexCastOpOnLoopInductionVar>(ctx);
  patterns.insert<AIRSpecializeChannelWrapAndStrideInAffineFor>(ctx, limits);
  patterns.insert<AIRSpecializeChannelWrapAndStrideInScfFor>(
      ctx, limits, enableRepeatAtHighestDim, skipZeroStride);
  air::ExecuteOp::getCanonicalizationPatterns(patterns, ctx);
  affine::AffineApplyOp::getCanonicalizationPatterns(patterns, ctx);
  applyPatternsGreedilyInRegion(*region, std::move(patterns));

  // Unroll any remaining loops which contain only data movements.
  if (enableForLoopUnrolling) {
    RewritePatternSet unroll_patterns(ctx);
    unroll_patterns.insert<AIRUnrollScfForIntoBDChain>(
        ctx, region->getParentOp(), keepInterleavedHostTransfers);
    unroll_patterns.insert<AIRUnrollAffineForIntoBDChain>(ctx);
    applyPatternsGreedilyInRegion(*region, std::move(unroll_patterns));
  }

  // Canonicalize wrap and stride list to remove redundant dimensions
  RewritePatternSet cano_patterns(ctx);
  populateAIRCanonicalizeChannelWrapAndStridePatterns(cano_patterns, limits,
                                                      enableRepeatAtHighestDim);
  ExecuteOp::getCanonicalizationPatterns(cano_patterns, ctx);
  applyPatternsGreedilyInRegion(*region, std::move(cano_patterns));

  // Remove duplicate async token dependencies created by loop unrolling.
  // Without this, the downstream canonicalize pass spends O(n^2) time
  // scanning the expanded IR to remove these duplicates.
  region->walk([](Operation *op) {
    auto asyncOp = dyn_cast<air::AsyncOpInterface>(op);
    if (!asyncOp)
      return;
    auto deps = asyncOp.getAsyncDependencies();
    if (deps.empty())
      return;
    llvm::SmallDenseSet<Value> seen;
    SmallVector<unsigned> toRemove;
    for (unsigned i = 0; i < deps.size(); i++) {
      if (!seen.insert(deps[i]).second)
        toRemove.push_back(i);
    }
    for (auto it = toRemove.rbegin(); it != toRemove.rend(); ++it)
      asyncOp.eraseAsyncDependency(*it);
  });

  return success();
}

class AIRSpecializeChannelWrapAndStridePattern
    : public xilinx::air::impl::AIRSpecializeChannelWrapAndStridePatternBase<
          AIRSpecializeChannelWrapAndStridePattern> {

public:
  AIRSpecializeChannelWrapAndStridePattern() = default;
  AIRSpecializeChannelWrapAndStridePattern(
      const AIRSpecializeChannelWrapAndStridePattern &pass){};

  void runOnOperation() override {
    auto module = getOperation();
    SmallVector<Region *, 4> regions;
    if (clScope == "segment")
      module.walk(
          [&](air::SegmentOp op) { regions.push_back(&op.getRegion()); });
    else if (clScope == "launch")
      module.walk(
          [&](air::LaunchOp op) { regions.push_back(&op.getRegion()); });
    else if (clScope == "func")
      module.walk([&](func::FuncOp op) { regions.push_back(&op.getRegion()); });
    else {
      emitError(module.getLoc(),
                "Unknown scope for -air-specialize-channel-wrap-and-stride. "
                "Must be one of [segment, launch, func].");
      signalPassFailure();
    }
    // No dimension or wrap limit here; only the stride limit applies.
    DmaBdLimits limits = getDmaBdLimits(module, MemorySpace::L3);
    limits.dims = -1;
    limits.maxWrap = -1;
    for (auto region : regions)
      if (AIRSpecializeChannelWrapAndStrideImpl(region, limits).failed())
        signalPassFailure();
  }

private:
};

// ChannelEndpointKey and friends live in air/Util/Dependency.h: every emitter
// of FIFO ordering shares one definition of "same channel slot".

// Isolation policy: same-direction endpoints on the same channel whose indices
// are not provably distinct constitute an ordering resource dependency. Unknown
// (non-constant) indices are treated as possibly-dependent so the two ops are
// not split into independent loops. Returns false when independence is proven
// (some dimension has both indices constant and unequal).
static bool channelEndpointsResourceDep(const ChannelEndpointKey &a,
                                        const ChannelEndpointKey &b) {
  if (a.isPut != b.isPut || a.name != b.name)
    return false;
  if (a.constIndices.size() != b.constIndices.size())
    return true; // arity mismatch: cannot prove independent -> dependent
  for (unsigned i = 0; i < a.constIndices.size(); i++)
    if (a.constIndices[i] && b.constIndices[i] &&
        *a.constIndices[i] != *b.constIndices[i])
      return false; // proven independent
  return true;
}

// Re-establishes channel endpoint ordering ("Endpoint ordering requirement" in
// docs/AIRComputeModel.md) late in the pipeline.
//
// Earlier emitters order the endpoints they can see, but rewrites that replace
// channel ops leave the replacements ordered only transitively, and a
// transitive path through other channels is made of false dependencies that
// canonicalization is free to delete. Re-running here restores direct edges.
//
// Idempotent, so running it when nothing is missing costs only the walk.
class AIREnforceChannelFifoOrder
    : public xilinx::air::impl::AIREnforceChannelFifoOrderBase<
          AIREnforceChannelFifoOrder> {
public:
  AIREnforceChannelFifoOrder() = default;

  void runOnOperation() override {
    air::enforceChannelFifoOrder(getOperation());
  }
};

// A host loop nest of a launch: an scf.parallel over a herd's tiles, async,
// whose body computes indices and then runs one scf.for over the herd's trips,
// carrying one token, whose result the parallel reduces; or, for a herd of
// one core, that scf.for alone. Its trips feed or drain the cores' channels.
// `trips` is that scf.for, `outer` the parallel or, without one, `trips`.
struct HostTripNest {
  Operation *outer;
  scf::ParallelOp par;
  scf::ForOp trips;
};

// Whether host loop nests may move ahead of `op`: it has no effect they
// could reorder, or waits on tokens making one (the nests wait on none of
// theirs). Not a wait without a result, which the host blocks on.
static bool nestsMayPass(Operation *op) {
  if (auto w = dyn_cast<air::WaitAllOp>(op))
    return bool(w.getAsyncToken());
  return op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() ||
         isMemoryEffectFree(op);
}

// The token `n` starts from.
static Value startOf(HostTripNest n) {
  return n.par ? n.par.getInitVals()[0] : n.trips.getInitArgs()[0];
}

// Whether a trip loop's body only moves data to or from the host, and
// computes the offsets it moves.
static bool onlyHostTransfers(scf::ForOp trips) {
  bool hostOnly = true;
  trips.getBody()->walk([&](Operation *op) {
    if (isa<air::ChannelInterface, air::WaitAllOp, scf::ForOp, scf::YieldOp>(
            op) ||
        isMemoryEffectFree(op))
      return;
    hostOnly = false;
  });
  return hostOnly;
}

// Whether `op` is an air.wait_all that waits on nothing: a token to start
// from.
static bool isFreshToken(Operation *op) {
  auto w = dyn_cast_if_present<air::WaitAllOp>(op);
  return w && w.getAsyncDependencies().empty();
}

static std::optional<HostTripNest> getHostTripNest(scf::ParallelOp par) {
  if (par.getInitVals().size() != 1 || par.getNumResults() != 1 ||
      !isa<air::AsyncTokenType>(par.getResult(0).getType()))
    return std::nullopt;
  if (!isFreshToken(par.getInitVals()[0].getDefiningOp()))
    return std::nullopt;
  auto constant = [](Value v) { return getConstantIntValue(v).has_value(); };
  if (!llvm::all_of(par.getLowerBound(), constant) ||
      !llvm::all_of(par.getUpperBound(), constant) ||
      !llvm::all_of(par.getStep(), constant))
    return std::nullopt;
  Block &body = par.getRegion().front();
  scf::ForOp trips;
  for (Operation &op : body.without_terminator()) {
    if (auto f = dyn_cast<scf::ForOp>(op); f && !trips) {
      trips = f;
      continue;
    }
    // Before the trip loop, only its offsets and the token it starts from.
    if (trips || !(isMemoryEffectFree(&op) || isFreshToken(&op)))
      return std::nullopt;
  }
  if (!trips || trips.getNumResults() != 1 ||
      trips.getNumRegionIterArgs() != 1 ||
      !isa<air::AsyncTokenType>(trips.getRegionIterArgs()[0].getType()) ||
      !constant(trips.getLowerBound()) || !constant(trips.getStep()))
    return std::nullopt;
  // The first trip waits on nothing: running it after another nest's trip
  // drops no dependency.
  if (!isFreshToken(trips.getInitArgs()[0].getDefiningOp()))
    return std::nullopt;
  auto reduce = dyn_cast<scf::ReduceOp>(body.getTerminator());
  if (!reduce || reduce->getNumOperands() != 1 ||
      reduce->getOperand(0) != trips.getResult(0))
    return std::nullopt;
  std::optional<APInt> n = trips.getStaticTripCount();
  if (!n || n->getSExtValue() < 2)
    return std::nullopt;
  // Only host transfers and what computes their offsets.
  if (!onlyHostTransfers(trips))
    return std::nullopt;
  return HostTripNest{par, par, trips};
}

// The nest of a herd of one core: its trip loop alone in the launch,
// carrying one token, the token it starts from any (it keeps waiting for
// it).
static std::optional<HostTripNest> getHostTripNest(scf::ForOp trips) {
  // (the loop made from such nests compares signed)
  if (trips.getUnsignedCmp() || trips.getNumResults() != 1 ||
      trips.getNumRegionIterArgs() != 1 ||
      !isa<air::AsyncTokenType>(trips.getRegionIterArgs()[0].getType()) ||
      !getConstantIntValue(trips.getLowerBound()) ||
      !getConstantIntValue(trips.getStep()))
    return std::nullopt;
  std::optional<APInt> n = trips.getStaticTripCount();
  if (!n || n->getSExtValue() < 2 || !onlyHostTransfers(trips))
    return std::nullopt;
  return HostTripNest{trips, scf::ParallelOp(), trips};
}

// Whether `a` and `b` run the same cores over the same trips.
static bool sameTrips(HostTripNest a, HostTripNest b) {
  auto same = [](ValueRange x, ValueRange y) {
    return x.size() == y.size() && llvm::all_of(llvm::zip(x, y), [](auto p) {
             return getConstantIntValue(std::get<0>(p)) ==
                    getConstantIntValue(std::get<1>(p));
           });
  };
  if (!a.par != !b.par)
    return false;
  return (!a.par || (same(a.par.getLowerBound(), b.par.getLowerBound()) &&
                     same(a.par.getUpperBound(), b.par.getUpperBound()) &&
                     same(a.par.getStep(), b.par.getStep()))) &&
         a.trips.getInductionVar().getType() ==
             b.trips.getInductionVar().getType() &&
         *a.trips.getStaticTripCount() == *b.trips.getStaticTripCount() &&
         getConstantIntValue(a.trips.getLowerBound()) ==
             getConstantIntValue(b.trips.getLowerBound()) &&
         getConstantIntValue(a.trips.getStep()) ==
             getConstantIntValue(b.trips.getStep());
}

// Whether every value `nest` uses from outside it, besides the token it
// starts from, is defined before `at`.
static bool usesOnlyValuesBefore(HostTripNest n, Operation *at) {
  bool ok = true;
  Operation *nest = n.outer;
  nest->walk([&](Operation *op) {
    for (Value v : op->getOperands()) {
      // (the token the nest starts from, as its initial value: the combined
      // loop starts from it, or from a fresh one; a use of it inside the
      // nest must come before `at` as any value)
      if (op == nest && v == startOf(n))
        continue;
      Operation *def = v.getDefiningOp();
      Operation *owner =
          def ? def : cast<BlockArgument>(v).getOwner()->getParentOp();
      if (nest->isAncestor(owner))
        continue;
      if (def && def->getBlock() == at->getBlock() && !def->isBeforeInBlock(at))
        ok = false;
    }
  });
  return ok;
}

// Runs one trip of `nest`, trip `iv`, after `prev`: its parallel cloned at
// `b`, the trip loop replaced by its body. Returns the clone's token.
static Value cloneOneTrip(OpBuilder &b, HostTripNest nest, Value iv,
                          Value prev) {
  if (!nest.par) {
    IRMapping map;
    map.map(nest.trips.getInductionVar(), iv);
    map.map(nest.trips.getRegionIterArgs()[0], prev);
    Block *body = nest.trips.getBody();
    for (Operation &op : body->without_terminator())
      b.clone(op, map);
    return map.lookupOrDefault(body->getTerminator()->getOperand(0));
  }
  auto par = cast<scf::ParallelOp>(b.clone(*nest.par));
  par.getInitValsMutable()[0].set(prev);
  scf::ForOp trips;
  par.getRegion().walk([&](scf::ForOp f) {
    if (f->getParentOp() == par)
      trips = f;
  });
  OpBuilder inner(trips);
  Value after = air::WaitAllOp::create(inner, trips.getLoc(),
                                       air::AsyncTokenType::get(b.getContext()),
                                       ValueRange{prev})
                    .getAsyncToken();
  Block *body = trips.getBody();
  auto yield = cast<scf::YieldOp>(body->getTerminator());
  trips.getInductionVar().replaceAllUsesWith(iv);
  trips.getRegionIterArgs()[0].replaceAllUsesWith(after);
  // (after the replacement: a trip may yield the token it was given)
  Value done = yield.getOperand(0);
  Value init = trips.getInitArgs()[0];
  trips->getBlock()->getOperations().splice(
      trips->getIterator(), body->getOperations(), body->begin(),
      yield->getIterator());
  trips.getResult(0).replaceAllUsesWith(done);
  trips->erase();
  if (auto w = init.getDefiningOp<air::WaitAllOp>(); w && w->use_empty())
    w->erase();
  return par.getResult(0);
}

// In a launch whose host transfers keep their order
// (air.preserve_shim_dma_order), host loop nests one after another over the
// same cores and trips are run trip by trip: for each trip, each nest's
// transfers of that trip, in the nests' order. One nest after another, a
// core waiting to drain a trip holds up the feeds of its next trip, which the
// host only issues after that core takes them; and a core taking one nest's
// feeds a trip at a time holds up another nest's, when the host waits for the
// first nest's transfers to finish (to reuse their descriptors) before it
// issues the second's: deadlocks.
static void interleaveHostTrips(ArrayRef<HostTripNest> group);

// For each host transfer in `launch` (a channel op outside its herds), the op
// of a herd's body holding the core transfers it serves (a loop the core
// runs): the one op holding all of its channel's core transfers; or, the
// channel's core transfers in several such ops, the one holding the core
// transfer it pairs with, a channel's host transfers in the launch's program
// order pairing with its core transfers in the herd's. The launch itself for
// a channel with no core transfer in it (its cores not in view: nothing to
// tell its nests apart by). None for a channel in several ops whose host and
// core transfers differ in number.
static DenseMap<Operation *, Operation *> corePhases(air::LaunchOp launch) {
  llvm::MapVector<StringRef,
                  std::pair<SmallVector<Operation *>, SmallVector<Operation *>>>
      ends;
  launch.walk<WalkOrder::PreOrder>([&](air::ChannelInterface c) {
    auto &[host, core] = ends[c.getChanName()];
    (c->getParentOfType<air::HerdOp>() ? core : host)
        .push_back(c.getOperation());
  });
  DenseMap<Operation *, Operation *> phases;
  for (auto &[name, both] : ends) {
    auto &[host, core] = both;
    if (core.empty()) {
      for (Operation *h : host)
        phases[h] = launch.getOperation();
      continue;
    }
    auto phaseOf = [](Operation *c) {
      Block &body = c->getParentOfType<air::HerdOp>().getBody().front();
      return body.findAncestorOpInBlock(*c);
    };
    // (a core loop unrolled, for ping-pong say, has more transfers than the
    // host's loop feeding it)
    if (llvm::all_equal(llvm::map_range(core, phaseOf))) {
      for (Operation *h : host)
        phases[h] = phaseOf(core.front());
      continue;
    }
    if (host.size() != core.size())
      continue;
    for (auto [h, c] : llvm::zip_equal(host, core))
      phases[h] = phaseOf(c);
  }
  return phases;
}

// The op of a herd's body the core transfers of `n` are all in (a loop the
// core runs), or null.
static Operation *
corePhaseOf(HostTripNest n, const DenseMap<Operation *, Operation *> &phases) {
  Operation *phase = nullptr;
  bool one = true;
  n.outer->walk([&](air::ChannelInterface c) {
    Operation *p = phases.lookup(c.getOperation());
    one &= p && (!phase || phase == p);
    phase = p;
  });
  return one ? phase : nullptr;
}

static void interleaveHostTrips(air::LaunchOp launch) {
  if (!launch->hasAttr(air::attrs::PreserveShimDmaOrder))
    return;
  // Each run of nests over the same trips, with nothing but waits and pure
  // ops between them (the loops a herd runs one after another each have
  // theirs), looked for again after each rewrite.
  llvm::SmallPtrSet<Operation *, 8> tried;
  auto nestAt = [](Operation &op) -> std::optional<HostTripNest> {
    if (auto par = dyn_cast<scf::ParallelOp>(op))
      return getHostTripNest(par);
    if (auto f = dyn_cast<scf::ForOp>(op))
      return getHostTripNest(f);
    return std::nullopt;
  };
  // (what interleaveHostTrips lets the nests move ahead of: not a wait the
  // host blocks on)
  auto quiet = [](Operation &op) {
    return !op.walk([](Operation *o) {
                return nestsMayPass(o) ? WalkResult::advance()
                                       : WalkResult::interrupt();
              }).wasInterrupted();
  };
  while (true) {
    // (two loops a core runs in turn can have equal trips; a run takes the
    // nests serving one of them)
    DenseMap<Operation *, Operation *> phases = corePhases(launch);
    SmallVector<HostTripNest> run;
    Operation *phase = nullptr;
    for (Operation &op : launch.getBody().front()) {
      std::optional<HostTripNest> nest = nestAt(op);
      Operation *p = nest ? corePhaseOf(*nest, phases) : nullptr;
      if (nest && p && !tried.contains(nest->outer) &&
          (run.empty() || (sameTrips(*nest, run.front()) && p == phase))) {
        run.push_back(*nest);
        phase = p;
        continue;
      }
      if (!run.empty() && (nest || !quiet(op)))
        break;
    }
    if (run.empty())
      return;
    for (auto &nest : run)
      tried.insert(nest.outer);
    interleaveHostTrips(run);
  }
}

static void interleaveHostTrips(ArrayRef<HostTripNest> group) {
  if (group.size() < 2)
    return;
  Operation *first = group.front().outer;
  // A value a later nest computes from values before the first (an index
  // from the launch's), computed before the first instead.
  for (Operation *op = first->getNextNode(); op && op != group.back().outer;) {
    Operation *next = op->getNextNode();
    if (op->getNumRegions() == 0 && isMemoryEffectFree(op) &&
        llvm::all_of(op->getOperands(), [&](Value v) {
          Operation *def = v.getDefiningOp();
          return !def || def->getBlock() != first->getBlock() ||
                 def->isBeforeInBlock(first);
        }))
      op->moveBefore(first);
    op = next;
  }
  if (!llvm::all_of(group, [&](HostTripNest n) {
        return usesOnlyValuesBefore(n, first);
      }))
    return;
  // A nest of one core's starts from its token, as before: a fresh one, or
  // one defined before the first nest (the loop run before it).
  auto freshStart = [](HostTripNest n) {
    return isFreshToken(startOf(n).getDefiningOp());
  };
  // (a block argument dominates the combined loop too)
  for (const HostTripNest &n : group) {
    Operation *def = startOf(n).getDefiningOp();
    if (!n.par && !freshStart(n) && def &&
        def->getBlock() == first->getBlock() && !def->isBeforeInBlock(first))
      return;
  }
  // Between them, nothing with an effect the later nests would move ahead
  // of, waits on tokens aside (the nests wait on none of theirs, see
  // usesOnlyValuesBefore): only the group's order changes.
  for (Operation *op = first; op != group.back().outer;
       op = op->getNextNode()) {
    if (llvm::any_of(group, [&](HostTripNest n) { return n.outer == op; }))
      continue;
    if (op->walk([](Operation *o) {
            return nestsMayPass(o) ? WalkResult::advance()
                                   : WalkResult::interrupt();
          }).wasInterrupted())
      return;
  }

  OpBuilder b(first);
  Location loc = first->getLoc();
  auto tokenTy = air::AsyncTokenType::get(b.getContext());
  scf::ForOp model = group.front().trips;
  Type ivTy = model.getInductionVar().getType();
  auto cst = [&](Value v) {
    return arith::ConstantOp::create(
               b, loc, b.getIntegerAttr(ivTy, *getConstantIntValue(v)))
        .getResult();
  };
  SmallVector<Value> inits;
  for (const HostTripNest &n : group)
    inits.push_back(n.par || freshStart(n)
                        ? air::WaitAllOp::create(b, loc, tokenTy, ValueRange{})
                              .getAsyncToken()
                        : startOf(n));
  Value lb = cst(model.getLowerBound());
  Value step = cst(model.getStep());
  int64_t ub = *getConstantIntValue(model.getLowerBound()) +
               model.getStaticTripCount()->getSExtValue() *
                   *getConstantIntValue(model.getStep());
  Value ubv =
      arith::ConstantOp::create(b, loc, b.getIntegerAttr(ivTy, ub)).getResult();
  auto loop = scf::ForOp::create(
      b, loc, lb, ubv, step, inits,
      [&](OpBuilder &nb, Location, Value iv, ValueRange prev) {
        SmallVector<Value> done;
        for (auto [i, nest] : llvm::enumerate(group))
          done.push_back(cloneOneTrip(nb, nest, iv, prev[i]));
        scf::YieldOp::create(nb, loc, done);
      });
  for (auto [i, nest] : llvm::enumerate(group)) {
    nest.outer->getResult(0).replaceAllUsesWith(loop.getResult(i));
    Operation *init = startOf(nest).getDefiningOp();
    nest.outer->erase();
    if (init && isFreshToken(init) && init->use_empty())
      init->erase();
  }
}

class AIRInterleaveHostTrips
    : public xilinx::air::impl::AIRInterleaveHostTripsBase<
          AIRInterleaveHostTrips> {
public:
  AIRInterleaveHostTrips() = default;

  void runOnOperation() override {
    SmallVector<air::LaunchOp> launches;
    getOperation().walk([&](air::LaunchOp l) { launches.push_back(l); });
    for (auto l : launches)
      interleaveHostTrips(l);
  }
};

static bool isBranchOp(Operation *op) {
  return isa<affine::AffineIfOp, scf::IfOp, scf::IndexSwitchOp>(op);
}

static bool asyncValueCarries(Value v, Value target,
                              llvm::SmallPtrSetImpl<Operation *> &visited);

// Does `op` transitively depend on `target`?
static bool asyncDependsOnValue(Operation *op, Value target,
                                llvm::SmallPtrSetImpl<Operation *> &visited) {
  for (Value dep : air::getAsyncDependenciesFromOp(op))
    if (asyncValueCarries(dep, target, visited))
      return true;
  return false;
}

// Does `v` complete no earlier than `target`?
//
// Walks by value rather than op-to-op: `target` may be a conditional's token
// result, which no channel op defines.
//
// A branch result carries `target` only when EVERY arm does. An arm that does
// not run contributes whatever it yields, so one arm reaching `target` says
// nothing about the result as a whole. Arms are explored because a dependency
// list alone stops at the branch: air::getAsyncDependenciesFromOp reports an
// affine.if's operands, which are index values.
static bool asyncValueCarries(Value v, Value target,
                              llvm::SmallPtrSetImpl<Operation *> &visited) {
  if (v == target)
    return true;
  // A loop's iteration argument is the initial value on the first iteration
  // and the yielded one after: it carries `target` when the initial value
  // does and each iteration passes it on, by yielding a token that carries
  // the argument or `target` itself.
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || arg.getArgNumber() < loop.getNumInductionVars() ||
        !visited.insert(loop).second)
      return false;
    Value yielded = loop.getTiedLoopYieldedValue(arg)->get();
    llvm::SmallPtrSet<Operation *, 16> fromArg, fromTarget;
    return asyncValueCarries(loop.getTiedLoopInit(arg)->get(), target,
                             visited) &&
           (asyncValueCarries(yielded, arg, fromArg) ||
            asyncValueCarries(yielded, target, fromTarget));
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;

  if (isBranchOp(def)) {
    bool sawArm = false;
    for (Region &region : def->getRegions())
      for (Block &block : region) {
        Operation *term = block.getTerminator();
        if (!term)
          continue;
        bool armYieldsToken = false, armCarries = false;
        for (Value operand : term->getOperands()) {
          if (!isa<air::AsyncTokenType>(operand.getType()))
            continue;
          armYieldsToken = true;
          // A fresh visited set per arm: sharing one would let an op explored
          // for an earlier arm short-circuit a later arm into a false negative.
          llvm::SmallPtrSet<Operation *, 16> armVisited;
          if (asyncValueCarries(operand, target, armVisited)) {
            armCarries = true;
            break;
          }
        }
        if (!armYieldsToken)
          continue;
        if (!armCarries)
          return false;
        sawArm = true;
      }
    if (sawArm)
      return true;
  }

  if (!air::isAsyncOp(def))
    return false;
  if (!visited.insert(def).second)
    return false;
  return asyncDependsOnValue(def, target, visited);
}

// Mirrors air::enforceChannelFifoOrder's traversal, testing reachability where
// the emitter adds an edge. Sharing the scope chain and the slot predicate is
// what keeps checker and emitter from disagreeing about which endpoints need
// ordering.
class AIRVerifyChannelFifoOrder
    : public xilinx::air::impl::AIRVerifyChannelFifoOrderBase<
          AIRVerifyChannelFifoOrder> {
public:
  AIRVerifyChannelFifoOrder() = default;

  void runOnOperation() override {
    // Each token a later endpoint must follow, with the endpoint it stands
    // for.
    struct Slot {
      air::ChannelEndpointKey key;
      SmallVector<std::pair<Value, Operation *>, 2> tokens;
      SmallVector<std::pair<Operation *, unsigned>> guards;
    };
    llvm::DenseMap<Block *, SmallVector<Slot, 1>> lastSeen;
    bool failed = false;

    getOperation().walk([&](air::ChannelInterface chan) {
      auto async = dyn_cast<air::AsyncOpInterface>(chan.getOperation());
      if (!async || !async.getAsyncToken())
        return;
      air::ChannelEndpointKey key = air::getChannelEndpointKey(chan);
      SmallVector<air::ChannelScopeLevel> chain;
      air::getChannelScopeChain(chan, async.getAsyncToken(), chain);

      auto findSlot = [&](const air::ChannelScopeLevel &level) -> Slot * {
        auto it = lastSeen.find(level.block);
        if (it == lastSeen.end())
          return nullptr;
        for (auto &slot : it->second)
          if (air::sameChannelEndpoint(slot.key, key) &&
              air::sameGuardChain(slot.guards, level.guards))
            return &slot;
        return nullptr;
      };

      auto check = [&](Value token, Operation *earlier) {
        llvm::SmallPtrSet<Operation *, 16> visited;
        if (asyncDependsOnValue(chan.getOperation(), token, visited))
          return;
        failed = true;
        InFlightDiagnostic diag = chan->emitOpError()
                                  << "addresses the same channel slot as an "
                                     "earlier op but is not ordered after it";
        diag.attachNote(earlier->getLoc())
            << "earlier op addressing the same slot";
        diag.attachNote()
            << "ops on one channel share a FIFO and must be totally ordered; "
               "see 'Endpoint ordering requirement' in "
               "docs/AIRComputeModel.md";
      };

      // The nearest match, innermost scope outward. Past a loop the endpoint
      // is in, it must follow the match, which orders the loop's first
      // iteration, and the iteration argument the loop carries its token in,
      // which orders the iterations after it.
      SmallVector<Value> carried;
      for (auto [i, level] : llvm::enumerate(chain)) {
        if (i > 0)
          if (auto loop =
                  dyn_cast<scf::ForOp>(chain[i - 1].block->getParentOp())) {
            auto res = cast<OpResult>(level.token);
            carried.push_back(loop.getRegionIterArgs()[res.getResultNumber()]);
          }
        Slot *slot = findSlot(level);
        if (!slot)
          continue;
        // A loop around this endpoint publishes its own result here for an
        // endpoint earlier in its body; the iteration argument stands for it.
        for (auto [token, earlier] : slot->tokens)
          if (Operation *def = token.getDefiningOp();
              !def || !def->isAncestor(chan.getOperation()))
            check(token, earlier);
        for (Value t : carried)
          check(t, slot->tokens.back().second);
        break;
      }

      for (auto &level : chain) {
        if (Slot *slot = findSlot(level)) {
          if (!level.viaLoop)
            slot->tokens.clear();
          slot->tokens.push_back({level.token, chan.getOperation()});
          continue;
        }
        lastSeen[level.block].push_back(
            {key, {{level.token, chan.getOperation()}}, level.guards});
      }
    });

    if (failed)
      signalPassFailure();
  }
};

// A pass which transform multiple channel ops into one, where the data movement
// is time-multiplexed.
class AIRFuseChannels
    : public xilinx::air::impl::AIRFuseChannelsBase<AIRFuseChannels> {

public:
  AIRFuseChannels() = default;
  AIRFuseChannels(const AIRFuseChannels &pass) {}
  AIRFuseChannels(const AIRFuseChannelsOptions &options)
      : AIRFuseChannelsBase(options) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect, air::airDialect>();
  }

  // air::getChannel{Put,Get}OpThroughSymbol walks the WHOLE module per call,
  // and the O(N^2) channel-pair loop in runOnFunction calls them 16x per pair:
  // an 84-channel module did 55,776 module walks and spent 114s in this pass
  // without changing the IR. The mapping is invariant except when a merge
  // rewrites the IR, so keep one air::ChannelIndex and rebuild it after a
  // mutation.
  //
  // These member overloads deliberately shadow the air:: free functions for
  // unqualified calls inside this class; ChannelIndex uses the same walk order,
  // so callers that index puts[0]/gets[0] see the same op.
  air::ChannelIndex chanIndex;

  // The columns of the herds marked air.multiplex_l2 (see checkIfMergeable).
  std::optional<std::set<int64_t>> multiplexL2Cols;

  // Call after ANY IR mutation that can add/remove/reparent a channel put/get.
  void invalidateChannelIndex() { chanIndex.clear(); }

  air::ChannelIndex &indexFor(air::ChannelOp channel) {
    Operation *scope = channel->getParentOfType<ModuleOp>();
    if (!chanIndex.isBuiltFor(scope))
      chanIndex.rebuild(scope);
    return chanIndex;
  }

  std::vector<air::ChannelPutOp>
  getChannelPutOpThroughSymbol(air::ChannelOp channel) {
    if (!channel)
      return {};
    auto puts = indexFor(channel).getPuts(channel);
    return {puts.begin(), puts.end()};
  }

  std::vector<air::ChannelGetOp>
  getChannelGetOpThroughSymbol(air::ChannelOp channel) {
    if (!channel)
      return {};
    auto gets = indexFor(channel).getGets(channel);
    return {gets.begin(), gets.end()};
  }

  void runOnFunction(func::FuncOp f, std::vector<air::ChannelOp> channelOps) {
    init_options();
    currentFunction = f;
    multiplexL2Cols.reset();
    // The function's own multiplexing spaces, besides the option's.
    if (auto spaces =
            f->getAttrOfType<ArrayAttr>(air::attrs::ChannelMultiplexing))
      for (Attribute a : spaces)
        if (auto name = dyn_cast<StringAttr>(a))
          if (auto ms = air::symbolizeMemorySpace(name.getValue()))
            if (!llvm::is_contained(targetMemorySpaces, *ms)) {
              targetMemorySpaces.push_back(*ms);
              functionOnlySpaces.push_back(*ms);
            }
    // The index is a pass member, so drop anything left from a previous
    // function on this pass instance rather than trusting the scope guard.
    invalidateChannelIndex();
    // A core patches and starts a descriptor of one of these channels by
    // name, so each keeps its own.
    auto startedByCores = air::getChannelsStartedByCores(f);
    llvm::erase_if(channelOps, [&](air::ChannelOp c) {
      return startedByCores.contains(c.getSymName());
    });
    if (channelOps.empty())
      return;
    if (clSequentialLoops) {
      std::map<air::ChannelOp, air::ChannelOp> merged;
      mergeChannelsOfSequentialLoops(channelOps, merged);
      for (auto &entry : merged) {
        air::ChannelOp from = entry.first, root = entry.second;
        while (merged.count(root))
          root = merged[root];
        (void)mlir::SymbolTable::replaceAllSymbolUses(
            from.getOperation(), mlir::SymbolTable::getSymbolName(root),
            from->getParentOfType<ModuleOp>());
      }
      invalidateChannelIndex();
      return;
    }
    // Rename symbols
    // TODO: make this greedy
    // Captures `this` to invalidate the channel index: this rewrites chan_name
    // attributes, which are that index's KEYS, so any cached name -> ops bucket
    // is stale afterwards. Invalidating inside the lambda covers every call
    // site (including a later runOnFunction on the same pass instance) rather
    // than relying on each one to remember.
    auto renameSymbols =
        [this](std::vector<air::ChannelOp> &channelOps,
               std::map<air::ChannelOp, air::ChannelOp> chan_merge_map) {
          // Each merged channel's uses go to the end of its chain of merges,
          // all in one walk of the module (a walk per channel and pass over
          // the chains took minutes on a module of a thousand channels).
          ModuleOp module;
          llvm::DenseMap<StringAttr, FlatSymbolRefAttr> target;
          for (auto chanKey : channelOps) {
            if (!chan_merge_map.count(chanKey))
              continue;
            module = chanKey->getParentOfType<ModuleOp>();
            air::ChannelOp root = chan_merge_map[chanKey];
            // (bounded: a cycle of merges keeps the last step's name)
            for (size_t n = 0;
                 n < chan_merge_map.size() && chan_merge_map.count(root) &&
                 chan_merge_map[root] != root;
                 n++)
              root = chan_merge_map[root];
            target[chanKey.getSymNameAttr()] =
                FlatSymbolRefAttr::get(root.getSymNameAttr());
          }
          if (module) {
            AttrTypeReplacer replacer;
            replacer.addReplacement(
                [&](FlatSymbolRefAttr ref) -> std::optional<Attribute> {
                  auto it = target.find(ref.getAttr());
                  if (it == target.end())
                    return std::nullopt;
                  return it->second;
                });
            replacer.recursivelyReplaceElementsIn(module, /*replaceAttrs=*/true,
                                                  /*replaceLocs=*/false,
                                                  /*replaceTypes=*/false);
          }
          invalidateChannelIndex();
        };
    std::map<air::ChannelOp, air::ChannelOp> chan_merge_map;
    SmallVector<Unpeel> unpeels;
    std::vector<std::pair<air::ChannelOp, air::ChannelOp>> nfl_merge_pairs;

    // wrapRegionsWithForLoops (used by the NFL merge below) can only wrap a
    // region whose parent op yields a single async token. Broadcast
    // specialization can place several channel puts in one multi-result scf.if
    // (e.g. a per-row multicast of a broadcast channel), which that helper
    // erases while results #1.. still have uses. Detect that case so the NFL
    // merge is skipped for such channels (leaving them un-multiplexed, which is
    // correct -- fusion is only an optimization). Scan ALL enclosing scf.if
    // ancestors (not just the nearest), and memoize per channel since this runs
    // inside the O(N^2) channel-pair loop below.
    llvm::DenseMap<Operation *, bool> multiResultIfMemo;
    auto opInMultiResultIfOp =
        [&multiResultIfMemo](air::ChannelOp chan) -> bool {
      auto it = multiResultIfMemo.find(chan.getOperation());
      if (it != multiResultIfMemo.end())
        return it->second;
      auto inMultiResultIf = [](Operation *op) -> bool {
        for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
          if (auto ifOp = dyn_cast<scf::IfOp>(p))
            if (ifOp->getNumResults() > 1)
              return true;
        return false;
      };
      bool res = false;
      for (auto p : air::getChannelPutOpThroughSymbol(chan))
        if (inMultiResultIf(p)) {
          res = true;
          break;
        }
      if (!res)
        for (auto g : air::getChannelGetOpThroughSymbol(chan))
          if (inMultiResultIf(g)) {
            res = true;
            break;
          }
      multiResultIfMemo[chan.getOperation()] = res;
      return res;
    };

    // True when every op of one channel sits in the `then` arm of some scf.if
    // and every op of the other sits in that same if's `else` arm. NFL fusion
    // rewrites two channels into one loop and keeps only the destination's
    // ops, on the understanding that the new loop's trip count is what
    // distinguishes the two. Complementary arms break that understanding: the
    // condition is invariant in the loop being created, so the surviving arm
    // runs on every trip and the erased arm's data is simply never moved. The
    // symptom is silent -- op counts, channel counts and call counts all stay
    // the same, and only the flows for the dropped channel go missing.
    //
    // Not reachable from the raw-bindings examples, which spell a per-core
    // guard as affine.if; air.api spells it as scf.if, and its two arms then
    // look to checkIfTemporalMergeable like two independently loop-nested
    // channels. Skipping is always safe: fusion here is an optimization.
    // The arm index (0 = then, 1 = else) of the nearest enclosing scf.if that
    // `op` and `other` have in common, or nullopt when they share none.
    auto armIn = [](Operation *op, scf::IfOp ifOp) -> std::optional<unsigned> {
      for (Operation *q = op; q; q = q->getParentOp())
        if (q->getParentOp() == ifOp.getOperation())
          return q->getBlock() == ifOp.thenBlock() ? 0u : 1u;
      return std::nullopt;
    };
    auto inComplementaryArmsOfOneIf = [&armIn](air::ChannelOp a,
                                               air::ChannelOp b) -> bool {
      SmallVector<Operation *> aOps, bOps;
      for (auto p : air::getChannelPutOpThroughSymbol(a))
        aOps.push_back(p);
      for (auto p : air::getChannelPutOpThroughSymbol(b))
        bOps.push_back(p);
      for (auto *x : aOps) {
        for (Operation *p = x->getParentOp(); p; p = p->getParentOp()) {
          auto ifOp = dyn_cast<scf::IfOp>(p);
          if (!ifOp)
            continue;
          auto armA = armIn(x, ifOp);
          if (!armA)
            continue;
          for (auto *y : bOps) {
            auto armB = armIn(y, ifOp);
            if (armB && *armA != *armB)
              return true;
          }
        }
      }
      return false;
    };

    // Channels merged by renaming alone: their ops stay where they are.
    llvm::DenseSet<Operation *> renamedInPlace;
    // True when fusing `a` and `b` into one loop would move a host put of one
    // across a host put of another packet channel. air-to-aie may queue packet
    // flows from the host on one shim DMA channel, which sends them in the
    // order their tasks are queued, while the receiving BD chain takes them in
    // program order: the fused loop would send `b`'s data ahead of the put in
    // between. Which flows share a shim channel is not known yet, so any host
    // packet put counts, except those of channels that move with `a`.
    auto isHostPacketPut = [](air::ChannelPutOp put) {
      auto chan = air::getChannelDeclarationThroughSymbol(put);
      return chan && chan.getChannelType() == "npu_dma_packet" &&
             air::isL3(cast<BaseMemRefType>(put.getMemref().getType()));
    };
    auto crossesHostPacketPut = [&](air::ChannelOp a, air::ChannelOp b) {
      auto mergesIntoA = [&](air::ChannelPutOp put) {
        auto chan = air::getChannelDeclarationThroughSymbol(put);
        for (size_t n = 0; chan && n <= chan_merge_map.size(); n++) {
          if (renamedInPlace.contains(chan))
            return false;
          if (chan == a || chan == b)
            return true;
          auto it = chan_merge_map.find(chan);
          if (it == chan_merge_map.end() || it->second == chan)
            return false;
          chan = it->second;
        }
        return false;
      };
      for (auto pa : getChannelPutOpThroughSymbol(a)) {
        if (!isHostPacketPut(pa))
          continue;
        for (auto pb : getChannelPutOpThroughSymbol(b)) {
          if (!isHostPacketPut(pb))
            continue;
          // the ancestors of the two puts in their innermost common block,
          // themselves included: a put beside `a`'s or `b`'s in its loop is
          // crossed too
          Operation *x = pa, *y = pb;
          while (x && !x->getBlock()->findAncestorOpInBlock(*y))
            x = x->getParentOp();
          if (!x)
            return true;
          y = x->getBlock()->findAncestorOpInBlock(*y);
          if (y->isBeforeInBlock(x))
            std::swap(x, y);
          for (Operation *op = x;; op = op->getNextNode()) {
            bool crosses = false;
            op->walk([&](air::ChannelPutOp put) {
              if (isHostPacketPut(put) && !mergesIntoA(put))
                crosses = true;
            });
            if (crosses)
              return true;
            if (op == y)
              break;
          }
        }
      }
      return false;
    };

    // Identify mergeable channel pairs and classify fusion type.
    for (unsigned i = 0; i < channelOps.size() - 1; i++) {
      for (unsigned j = i + 1; j < channelOps.size(); j++) {
        // A channel already merged into another is merged no further: its
        // transfers move with that channel's, which its pairs account for.
        // (Three alike channels pair as (0, 1) and (0, 2), not also (1, 2).)
        if (chan_merge_map.count(channelOps[i]) ||
            chan_merge_map.count(channelOps[j]))
          continue;
        // Check if channels [i] and [j] are temporally mergeable, and get the
        // merge type.
        auto [mergeable, mergeType] =
            checkIfTemporalMergeable(channelOps[i], channelOps[j]);
        if (!mergeable)
          continue;
        air::ChannelOp chanA = channelOps[i];
        air::ChannelOp chanB = channelOps[j];
        if (mergeType == "LB" || mergeType == "UB") {
          // Case 1: Merge via loop unpeeling (recover missing first/last
          // iterations).
          sortChannelsByLoopNests(chanA, chanB);
          // Applied once every merge into the loop's bounds is known.
          unpeels.push_back({chanA, chanB, mergeType});
          for (auto [a, b] : unpeelMoves(chanA, chanB))
            pendingSteps[{a, mergeType == "LB" ? 1u : 0u}]++;
          chan_merge_map[chanB] = chanA;
        } else if (mergeType == "NFL") {
          // Case 2: Fuse channels into a new loop (requires creating an
          // scf.for). Skip if either channel's ops sit inside a multi-result
          // scf.if, which wrapRegionsWithForLoops cannot safely wrap.
          if (opInMultiResultIfOp(chanA) || opInMultiResultIfOp(chanB))
            continue;
          if (inComplementaryArmsOfOneIf(chanA, chanB))
            continue;
          if (crossesHostPacketPut(chanA, chanB)) {
            // Rename instead, keeping every op in place, if the two run one
            // after the other. Not into a channel others move into.
            SmallVector<air::ChannelOp> group{chanA};
            bool othersMove = false;
            for (auto &[from, to] : chan_merge_map)
              if (to == chanA) {
                group.push_back(from);
                othersMove |= !renamedInPlace.contains(from);
              }
            if (othersMove)
              continue;
            std::vector<air::ChannelGetOp> gets;
            std::vector<air::ChannelPutOp> puts;
            for (air::ChannelOp c : group) {
              llvm::append_range(gets, getChannelGetOpThroughSymbol(c));
              llvm::append_range(puts, getChannelPutOpThroughSymbol(c));
            }
            if (!canMergeInSequence(group, gets, puts, chanB))
              continue;
            chan_merge_map[chanB] = chanA;
            renamedInPlace.insert(chanB);
            continue;
          }
          chan_merge_map[chanB] = chanA;
          nfl_merge_pairs.push_back(std::make_pair(chanA, chanB));
        }
      }
    }

    applyUnpeels(unpeels, chan_merge_map);

    // Collect the channel interface ops to fuse. The ops to *erase* are
    // deliberately not collected here -- see the NFL branch below.
    llvm::SetVector<Operation *> nfl_merge_destinations;
    for (auto &[destChan, srcChan] : nfl_merge_pairs) {
      auto [toFuse, toErase] = getChannelIfOpsFusableByFor(destChan, srcChan);
      for (auto chanIf : toFuse) {
        nfl_merge_destinations.insert(chanIf);
      }
    }
    // Find minimal enclosing regions for the destinations that need wrapping.
    auto nfl_merge_regions =
        findMinimalChannelIfOpContainingRegions(nfl_merge_destinations);
    IRRewriter rewriter(f.getContext());

    // Apply transformations: create dummy loops or wrap existing regions.
    if (nfl_merge_regions.empty()) {
      // No enclosing regions -> create dummy scf.for loops around fusable ops.
      for (auto &[destChan, srcChan] : nfl_merge_pairs) {
        createDummyForOpsAroundOps<air::ChannelPutOp>(
            getChannelPutsFusableByFor(destChan, srcChan));
        createDummyForOpsAroundOps<air::ChannelGetOp>(
            getChannelGetsFusableByFor(destChan, srcChan));
        invalidateChannelIndex();
        // Merge temporally after wrapping with dummy loops.
        mergeChannelOpsTemporally(destChan, srcChan, "UB");
        invalidateChannelIndex();
      }
    } else {
      // Found enclosing regions → wrap them with scf.for loops, one trip for
      // each channel's own transfers and one for each channel merged into it.
      // The region's channels repeat with its loop alike, so each must have
      // the same number merged into it.
      SmallVector<int64_t> trips;
      for (Region *region : nfl_merge_regions) {
        llvm::MapVector<Operation *, int64_t> mergedInto;
        for (auto &[destChan, srcChan] : nfl_merge_pairs) {
          auto [toFuse, toErase] =
              getChannelIfOpsFusableByFor(destChan, srcChan);
          if (llvm::any_of(toFuse, [&](air::ChannelInterface c) {
                return region->isAncestor(c->getParentRegion());
              }))
            mergedInto[destChan.getOperation()]++;
        }
        std::optional<int64_t> n;
        for (auto &[dest, count] : mergedInto) {
          if (n && *n != count + 1) {
            dest->emitOpError("channels merged in time into this one and into "
                              "another channel of the same region would "
                              "repeat different numbers of times");
            return signalPassFailure();
          }
          n = count + 1;
        }
        trips.push_back(n.value_or(1));
      }
      wrapRegionsWithForLoops(rewriter, nfl_merge_regions, trips);
      invalidateChannelIndex();
      // Re-derive the ops to erase, rather than reusing a list collected
      // before the wrap. wrapRegionsWithForLoops clones each region's parent
      // into a new scf.for and then erases the original, which destroys every
      // op inside it -- so any pointer taken beforehand to a channel op in one
      // of those regions is dangling by now, and the isAsyncOp below reads
      // freed memory. The channels themselves survive the wrap, so asking them
      // again is both safe and the same question.
      llvm::SetVector<Operation *> nfl_erased_ops;
      for (auto &[destChan, srcChan] : nfl_merge_pairs) {
        auto [toFuse, toErase] = getChannelIfOpsFusableByFor(destChan, srcChan);
        for (auto chanIf : toErase)
          nfl_erased_ops.insert(chanIf);
      }
      // Erase obsolete ops and replace async semantics.
      for (auto e : nfl_erased_ops) {
        if (air::isAsyncOp(e)) {
          IRMapping remap;
          rewriter.setInsertionPoint(e);
          auto waitAll = air::replaceAsyncOpWithWaitAll(rewriter, remap, e);
          air::getAsyncTokenFromOp(e).replaceAllUsesWith(
              waitAll.getAsyncToken());
        }
        rewriter.eraseOp(e);
        invalidateChannelIndex();
      }
    }

    renameSymbols(channelOps, chan_merge_map);
    if (!targetMemorySpaces.empty()) {
      // The memtiles pinning the L2 buffers of each channel and of those this
      // loop merges into it, which are renamed to it only after the loop.
      auto root = [&](air::ChannelOp c) {
        while (chan_merge_map.count(c))
          c = chan_merge_map[c];
        return c;
      };
      llvm::DenseMap<Operation *, std::set<int64_t>> pins;
      auto pinsOf = [&](air::ChannelOp c) -> std::set<int64_t> & {
        c = root(c);
        auto [it, fresh] = pins.try_emplace(c.getOperation());
        if (fresh)
          it->second = pinnedMemtiles(getChannelPutOpThroughSymbol(c),
                                      getChannelGetOpThroughSymbol(c));
        return it->second;
      };
      // Three phases: first the channels that fill one L1 buffer, which must
      // be one channel (two would each take the buffer when their own locks
      // let them, out of the core's order); then channels interleaved within
      // loops (a block step's several transfers on one channel); then whole
      // channels concatenated across the loops a core runs one after the
      // other.
      for (int phase = 0; phase < 3; phase++)
        for (unsigned i = 0; i < channelOps.size() - 1; i++) {
          for (unsigned j = i + 1; j < channelOps.size(); j++) {
            // (concatenation renames, moving no transfer: the two need not
            // pair up)
            bool sibling = inSiblingCoreLoops(channelOps[i], channelOps[j]);
            bool mergeable =
                checkIfMergeable(channelOps[i], channelOps[j], sibling);
            // A core taking the two in several of its steps: they merge by
            // projecting the core's program on the other end, as one channel
            // of one shape. (Interleaving pairs of their transfers can move
            // one end's and not the other's, when a step of the core holds
            // transfers of other channels too; it is left for what the
            // projection does not take.)
            bool steps = inSeveralCoreSteps(channelOps[i], channelOps[j]);
            bool projectable =
                steps &&
                (sibling ? mergeable
                         : checkIfMergeable(channelOps[i], channelOps[j],
                                            /*rename=*/true));
            if (!mergeable && !projectable)
              continue;
            // A core running its herd's body several times in a dispatch
            // chains each channel's transfers in one circular BD chain, a BD
            // for each transfer of the period of its run. Two channels merge
            // only into one whose period is at most theirs together; padding
            // the core's loop steps to one pattern, the projection may make
            // it so.
            bool pad = false;
            {
              auto both = runSequence({channelOps[i], channelOps[j]}, false);
              if (both && herdReruns(both->first)) {
                auto one = runSequence({channelOps[i]}, false);
                auto other = runSequence({channelOps[j]}, false);
                if (one && other) {
                  size_t budget =
                      chainPeriod(one->second) + chainPeriod(other->second);
                  if (chainPeriod(both->second) > budget) {
                    auto padded =
                        projectable
                            ? runSequence({channelOps[i], channelOps[j]}, true)
                            : std::nullopt;
                    if (!padded || chainPeriod(padded->second) > budget)
                      continue;
                    pad = true;
                  }
                }
              }
            }
            std::set<int64_t> merged = pinsOf(channelOps[i]);
            const std::set<int64_t> &jPins = pinsOf(channelOps[j]);
            merged.insert(jPins.begin(), jPins.end());
            if (merged.size() > 1)
              continue;
            // Channels of exclusive arms merge by renaming when alike, and not
            // at all otherwise; others by time multiplexing.
            ArmsRelation arms = armsRelation(channelOps[i], channelOps[j]);
            if (arms == ArmsRelation::Unlike ||
                (arms == ArmsRelation::Alike && !mergeable))
              continue;
            auto project = [&] {
              if (!projectable ||
                  crossesOrderedHostTransfers(channelOps[i], channelOps[j]) ||
                  !projectChannelsOnCoreSteps(rewriter, channelOps[i],
                                              channelOps[j], pad))
                return false;
              invalidateChannelIndex();
              chan_merge_map[channelOps[j]] = channelOps[i];
              pinsOf(channelOps[i]) = merged;
              return true;
            };
            bool oneBuffer = fillOneL1Buffer(channelOps[i], channelOps[j]);
            // (a channel whose core transfers come between the two -- the
            // other buffer of a ping-pong pair -- must join them in the core's
            // order. The projection does that on ends in scf.for nests;
            // elsewhere, renamed first, the two would keep it apart, while
            // the later phases interleave all of them)
            if (phase == 0 &&
                (!oneBuffer ||
                 (othersBetweenOnCore(channelOps[i], channelOps[j]) &&
                  !(farEndInForNests(channelOps[i]) &&
                    farEndInForNests(channelOps[j])))))
              continue;
            // (only the projection pads)
            if (pad) {
              if (arms == ArmsRelation::None && phase != 1)
                (void)project();
              continue;
            }
            // A core's transfers of the two in loops one after the other that
            // move one buffer or do other work (a row's passes): interleaving
            // would land one loop's data before its loop runs. Such channels
            // share one by concatenation only: when every transfer of one
            // comes before every transfer of the other on both ends, the later
            // is renamed to the earlier, nothing moved.
            if (arms == ArmsRelation::None && sibling) {
              if (phase == 1)
                continue;
              int order = channelOrder(channelOps[i], channelOps[j]);
              // (no such order: the core takes them in a mix)
              if (order == 0) {
                (void)project();
                continue;
              }
              air::ChannelOp first = order > 0 ? channelOps[i] : channelOps[j];
              air::ChannelOp later = order > 0 ? channelOps[j] : channelOps[i];
              orderConcatenation(first, later);
              (void)mlir::SymbolTable::replaceAllSymbolUses(
                  later.getOperation(), mlir::SymbolTable::getSymbolName(first),
                  later->getParentOfType<ModuleOp>());
              invalidateChannelIndex();
              chan_merge_map[later] = first;
              pinsOf(first) = merged;
              if (later == channelOps[i])
                break;
              continue;
            }
            if (phase == 2)
              continue;
            if (arms == ArmsRelation::None) {
              if (steps && project())
                continue;
              // The merged channel takes the transfers of the one merged into
              // first, on every end. Where a core takes the other's first, it
              // is merged into that one instead: the core's ops stay where
              // they are, in program order, and the other end follows it.
              // (Moving a core's transfer after the work that uses it would
              // leave the work waiting for nothing.)
              // A channel another was merged into here, its transfers moved
              // next to this one's, is not merged into a third: those moved
              // transfers would not be taken along. It is merged into
              // instead; where that would move a core's transfer past what
              // waits for it, mergeChannels refuses.
              bool swap = coreTakesFirst(channelOps[j], channelOps[i]) &&
                          !receivedMoves.contains(channelOps[i].getOperation());
              air::ChannelOp into = swap ? channelOps[j] : channelOps[i];
              air::ChannelOp from = swap ? channelOps[i] : channelOps[j];
              if (receivedMoves.contains(from.getOperation()))
                continue;
              if (!mergeable || !mergeChannels(rewriter, into, from))
                continue;
              receivedMoves.insert(into.getOperation());
              invalidateChannelIndex();
              chan_merge_map[from] = into;
              pinsOf(into) = merged;
              if (swap)
                break;
              continue;
            }
            invalidateChannelIndex();
            chan_merge_map[channelOps[j]] = channelOps[i];
            pinsOf(channelOps[i]) = merged;
          }
        }
      lastMergedAfter.clear();
      receivedMoves.clear();
      mergedClones.clear();
      movedTokens.clear();
      renameSymbols(channelOps, chan_merge_map);
      foldAlikeCoreSteps(f);
    }
    renameSymbols(channelOps, chan_merge_map);
    // Extend each loop that peeled iterations were merged into by the number
    // of iterations merged. The channel ops in the loop must all agree on
    // that number, since they share the loop's iterations.
    auto extend = [this](scf::ForOp fop, StringRef mark, StringRef count,
                         unsigned operand, int64_t sign) {
      if (!fop->hasAttr(mark))
        return;
      fop->removeAttr(mark);
      std::optional<int64_t> n;
      bool same = true;
      fop->walk<WalkOrder::PreOrder>([&](Operation *op) {
        if (isa<air::HerdOp>(op))
          return WalkResult::skip();
        if (isa<air::ChannelInterface>(op)) {
          auto c = op->getAttrOfType<IntegerAttr>(count);
          int64_t k = c ? c.getInt() : 0;
          same &= !n || *n == k;
          n = k;
        }
        return WalkResult::advance();
      });
      auto bound = getConstantIntValue(fop->getOperand(operand));
      auto step = getConstantIntValue(fop.getStep());
      if (!same) {
        fop->emitOpError("channel ops in this loop merged different numbers "
                         "of peeled iterations");
        signalPassFailure();
      }
      if (!same || !n || !*n || !bound || !step)
        return;
      OpBuilder builder(fop);
      fop->getOpOperand(operand).assign(arith::ConstantIndexOp::create(
          builder, fop->getLoc(), *bound + sign * *n * *step));
    };
    f.walk([&](scf::ForOp fop) {
      extend(fop, kExtendLB, kLBSteps, 0, -1);
      extend(fop, kExtendUB, kUBSteps, 1, 1);
    });
    f.walk([](air::ChannelInterface op) {
      op->removeAttr(kLBSteps);
      op->removeAttr(kUBSteps);
    });
  }

  void runOnOperation() override {
    auto module = getOperation();
    auto ctx = &getContext();

    SmallVector<func::FuncOp, 4> funcOps;
    std::vector<air::ChannelOp> channelOps;
    module.walk([&](air::ChannelOp op) { channelOps.push_back(op); });
    module.walk([&](func::FuncOp op) { funcOps.push_back(op); });
    for (auto f : funcOps) {
      // Only the channels this function uses. Channels of other functions
      // are fused when those functions are processed; checking every pair of
      // module channels for every function grows with the cube of the number
      // of functions.
      llvm::DenseSet<StringRef> used;
      f.walk([&](air::ChannelInterface op) { used.insert(op.getChanName()); });
      std::vector<air::ChannelOp> fChannels;
      for (auto c : channelOps)
        if (used.contains(c.getSymName()))
          fChannels.push_back(c);
      runOnFunction(f, fChannels);
      // Canonicalization patterns.
      RewritePatternSet patterns(ctx);
      air::WaitAllOp::getCanonicalizationPatterns(patterns, ctx);
      scf::ForOp::getCanonicalizationPatterns(patterns, ctx);
      (void)applyPatternsGreedily(f, std::move(patterns));
    }
  }

  void init_options() {
    targetMemorySpaces.clear();
    functionOnlySpaces.clear();
    if (clAggressiveMode.empty())
      return;
    for (unsigned i = 0; i < clAggressiveMode.size(); ++i) {
      auto ms = air::symbolizeMemorySpace(clAggressiveMode[i]);
      if (ms)
        targetMemorySpaces.push_back(*ms);
      LLVM_DEBUG(llvm::dbgs() << "clAggressiveMode[" << i
                              << "] = " << clAggressiveMode[i] << "\n");
    }
  }

  SmallVector<air::MemorySpace> targetMemorySpaces;
  // Spaces only the current function names in air.channel_multiplexing.
  SmallVector<air::MemorySpace> functionOnlySpaces;
  func::FuncOp currentFunction;

private:
  // Get a vector of channel ops which can be fused using a new for loop.
  template <typename T>
  bool areConsistentMemoryAccessPattern(std::vector<T> a_vec,
                                        std::vector<T> b_vec) {
    // a_vec[0] is the pattern every other op is compared against, so there is
    // nothing to compare when it is empty -- and indexing it is out of bounds.
    // A channel reaches here with no puts, or no gets, once an earlier fusion
    // in this same pass has moved them onto another symbol.
    if (a_vec.empty())
      return false;
    Value memref = a_vec[0].getMemref();
    SmallVector<OpFoldResult> offsets = a_vec[0].getMixedOffsets();
    SmallVector<OpFoldResult> sizes = a_vec[0].getMixedSizes();
    SmallVector<OpFoldResult> strides = a_vec[0].getMixedStrides();
    for (unsigned i = 1; i < a_vec.size(); i++)
      if ((!memrefsAreAffinitiveToSameChannel(memref, a_vec[i].getMemref())) ||
          (!areTheSameSSAValueLists(offsets, a_vec[i].getMixedOffsets())) ||
          (!areTheSameSSAValueLists(sizes, a_vec[i].getMixedSizes())) ||
          (!areTheSameSSAValueLists(strides, a_vec[i].getMixedStrides())))
        return false; // Inconsistent memory use for all puts
    for (unsigned i = 0; i < b_vec.size(); i++)
      if ((!memrefsAreAffinitiveToSameChannel(memref, b_vec[i].getMemref())) ||
          (!areTheSameSSAValueLists(offsets, b_vec[i].getMixedOffsets())) ||
          (!areTheSameSSAValueLists(sizes, b_vec[i].getMixedSizes())) ||
          (!areTheSameSSAValueLists(strides, b_vec[i].getMixedStrides())))
        return false; // Inconsistent memory use between a puts and b puts
    return true;
  }
  std::vector<air::ChannelPutOp>
  getChannelPutsFusableByFor(air::ChannelOp chanA, air::ChannelOp chanB) {
    std::vector<air::ChannelPutOp> a_puts = getChannelPutOpThroughSymbol(chanA);
    std::vector<air::ChannelPutOp> b_puts = getChannelPutOpThroughSymbol(chanB);

    if (areConsistentMemoryAccessPattern<air::ChannelPutOp>(a_puts, b_puts))
      return a_puts;
    else
      return std::vector<air::ChannelPutOp>{};
  }
  std::vector<air::ChannelGetOp>
  getChannelGetsFusableByFor(air::ChannelOp chanA, air::ChannelOp chanB) {
    std::vector<air::ChannelGetOp> a_gets = getChannelGetOpThroughSymbol(chanA);
    std::vector<air::ChannelGetOp> b_gets = getChannelGetOpThroughSymbol(chanB);

    if (areConsistentMemoryAccessPattern<air::ChannelGetOp>(a_gets, b_gets))
      return a_gets;
    else
      return std::vector<air::ChannelGetOp>{};
  }

  /// Analyzes two channel symbols (`chanA` and `chanB`) and determines which
  /// channel operations can be fused when wrapping them with a `scf.for` loop.
  ///
  /// This function checks both `ChannelPutOp`s and `ChannelGetOp`s associated
  /// with the given channels. If the memory access patterns between the
  /// operations from `chanA` and `chanB` are consistent, it classifies:
  ///   - The ops from `chanA` as **fusableOps** (to be preserved and fused).
  ///   - The ops from `chanB` as **erasedOps** (to be removed after fusion).
  ///
  /// Additionally, any channel ops located under an `air::HerdOp` are excluded
  /// from fusion because they reside in a special execution context.
  ///
  /// \returns A pair `(fusableOps, erasedOps)`:
  ///   - `fusableOps`: channel ops to keep and fuse.
  ///   - `erasedOps`: channel ops to be eliminated after fusion.
  std::pair<std::vector<air::ChannelInterface>,
            std::vector<air::ChannelInterface>>
  getChannelIfOpsFusableByFor(air::ChannelOp chanA, air::ChannelOp chanB) {
    // Collect all channel put/get ops associated with chanA and chanB via
    // symbol references.
    std::vector<air::ChannelPutOp> a_puts = getChannelPutOpThroughSymbol(chanA);
    std::vector<air::ChannelPutOp> b_puts = getChannelPutOpThroughSymbol(chanB);
    std::vector<air::ChannelGetOp> a_gets = getChannelGetOpThroughSymbol(chanA);
    std::vector<air::ChannelGetOp> b_gets = getChannelGetOpThroughSymbol(chanB);
    std::vector<air::ChannelInterface> fusableOps, erasedOps;

    // Step 1: Check if the memory access patterns of all puts (A vs. B) are
    // consistent.
    //   - If consistent, mark puts from A as fusable and puts from B as
    //   erasable.
    //   - Skip any put ops under a HerdOp (cannot fuse them).
    if (areConsistentMemoryAccessPattern<air::ChannelPutOp>(a_puts, b_puts)) {
      for (auto put : a_puts) {
        if (put->getParentOfType<air::HerdOp>())
          continue;
        fusableOps.push_back(put);
      }
      for (auto put : b_puts) {
        if (put->getParentOfType<air::HerdOp>())
          continue;
        erasedOps.push_back(put);
      }
    }
    // Step 2: Perform the same analysis as Step 1 with all gets.
    if (areConsistentMemoryAccessPattern<air::ChannelGetOp>(a_gets, b_gets)) {
      for (auto get : a_gets) {
        if (get->getParentOfType<air::HerdOp>())
          continue;
        fusableOps.push_back(get);
      }
      for (auto get : b_gets) {
        if (get->getParentOfType<air::HerdOp>())
          continue;
        erasedOps.push_back(get);
      }
    }
    // Return the pair of (to-fuse ops, to-erase ops) to guide further
    // transformation.
    return std::make_pair(fusableOps, erasedOps);
  }
  // Create single-iteration for loops around a vector of operations of type T.
  template <typename T>
  void createDummyForOpsAroundOps(std::vector<T> ops) {
    for (auto t_o : ops) {
      Operation *op = t_o.getOperation();
      OpBuilder builder(op);
      IRMapping remap;
      auto loc = op->getLoc();
      auto ctx = op->getContext();
      auto zeroIdx = arith::ConstantIndexOp::create(builder, loc, 0);
      auto oneIdx = arith::ConstantIndexOp::create(builder, loc, 1);
      auto newForOp = scf::ForOp();

      if (air::getAsyncTokenFromOp(op)) {
        newForOp = scf::ForOp::create(
            builder, loc, zeroIdx, oneIdx, oneIdx,
            air::WaitAllOp::create(builder, loc, air::AsyncTokenType::get(ctx),
                                   air::getAsyncDependenciesFromOp(op))
                .getAsyncToken());
        for (auto dep : air::getAsyncDependenciesFromOp(op))
          remap.map(dep, newForOp.getRegionIterArgs()[0]);
      } else
        newForOp = scf::ForOp::create(builder, loc, zeroIdx, oneIdx, oneIdx);
      builder.setInsertionPointToStart(newForOp.getBody());
      auto newOp = dyn_cast_if_present<T>(builder.clone(*op, remap));

      if (auto oldAsyncToken = air::getAsyncTokenFromOp(op)) {
        scf::YieldOp::create(builder, loc, newOp.getAsyncToken());
        oldAsyncToken.replaceAllUsesWith(newForOp->getResult(0));
      } else
        scf::YieldOp::create(builder, loc);
    }
    for (auto e : ops)
      e->erase();
    return;
  }

  void sortChannelsByLoopNests(air::ChannelOp &chan_a, air::ChannelOp &chan_b) {
    std::vector<air::ChannelPutOp> a_puts =
        getChannelPutOpThroughSymbol(chan_a);
    std::vector<air::ChannelPutOp> b_puts =
        getChannelPutOpThroughSymbol(chan_b);
    std::vector<air::ChannelGetOp> a_gets =
        getChannelGetOpThroughSymbol(chan_a);
    std::vector<air::ChannelGetOp> b_gets =
        getChannelGetOpThroughSymbol(chan_b);
    if (a_puts.size() != 1 || a_gets.size() != 1) {
      chan_a->emitOpError("has more than one puts or gets.");
      return;
    }
    if (b_puts.size() != 1 || b_gets.size() != 1) {
      chan_b->emitOpError("has more than one puts or gets.");
      return;
    }
    int a_put_loop_nest_size =
        getParentLoopNest(a_puts[0].getOperation()).size();
    int b_put_loop_nest_size =
        getParentLoopNest(b_puts[0].getOperation()).size();
    int a_get_loop_nest_size =
        getParentLoopNest(a_gets[0].getOperation()).size();
    int b_get_loop_nest_size =
        getParentLoopNest(b_gets[0].getOperation()).size();
    if ((a_put_loop_nest_size - b_put_loop_nest_size == 1) &&
        (a_get_loop_nest_size - b_get_loop_nest_size == 1))
      return;
    else if ((b_put_loop_nest_size - a_put_loop_nest_size == 1) &&
             (b_get_loop_nest_size - a_get_loop_nest_size == 1)) {
      air::ChannelOp temp = chan_a;
      chan_a = chan_b;
      chan_b = temp;
      return;
    }
  }

  // Helper function to check if two channels have the same channel_type
  // attribute
  bool haveSameChannelType(air::ChannelOp chan_a, air::ChannelOp chan_b) {
    return chan_a.getChannelType() == chan_b.getChannelType();
  }

  // Check whether puts and gets hit the aggressive mode target memory spaces
  bool hitsMemorySpaceForAggMode(std::vector<air::ChannelPutOp> &puts,
                                 std::vector<air::ChannelGetOp> &gets,
                                 ArrayRef<air::MemorySpace> spaces = {}) {
    if (spaces.empty())
      spaces = targetMemorySpaces;
    for (auto put : puts) {
      BaseMemRefType ty = llvm::cast<BaseMemRefType>(put.getMemref().getType());
      auto ms = air::getMemorySpace(ty);
      if (ms && llvm::is_contained(spaces, *ms)) {
        return true;
      }
    }
    for (auto get : gets) {
      BaseMemRefType ty = llvm::cast<BaseMemRefType>(get.getMemref().getType());
      auto ms = air::getMemorySpace(ty);
      if (ms && llvm::is_contained(spaces, *ms)) {
        return true;
      }
    }
    return false;
  }

  bool checkIfMergeable(air::ChannelOp chan_a, air::ChannelOp chan_b,
                        bool rename = false) {
    // Check if channels have the same channel_type
    if (!haveSameChannelType(chan_a, chan_b))
      return false;
    // Each npu_core_stream channel is a core stream port of its own.
    if (chan_a.getChannelType() == "npu_core_stream")
      return false;

    // Check which memory space to time-multiplex channels onto.
    if (targetMemorySpaces.empty())
      return false;
    std::vector<air::ChannelPutOp> a_puts =
        getChannelPutOpThroughSymbol(chan_a);
    std::vector<air::ChannelPutOp> b_puts =
        getChannelPutOpThroughSymbol(chan_b);
    std::vector<air::ChannelGetOp> a_gets =
        getChannelGetOpThroughSymbol(chan_a);
    std::vector<air::ChannelGetOp> b_gets =
        getChannelGetOpThroughSymbol(chan_b);
    if (!rename && a_puts.size() != b_puts.size())
      return false;
    if (!rename && a_gets.size() != b_gets.size())
      return false;
    // A herd marked air.multiplex_l2 has its channels multiplexed in L2 as
    // well, whatever the function's spaces (a superkernel's attention cores,
    // whose memtile has no channel to spare, among cores whose channels must
    // not be).
    // (its cores' ends, and its own L2 buffers: those pinned to its column)
    // (collected once per function: the pass makes no herds and sets none
    // of these attributes, and a walk of the module per pair of channels
    // took minutes on a module of a thousand channels)
    if (!multiplexL2Cols) {
      multiplexL2Cols.emplace();
      if (auto f = chan_a->getParentOfType<ModuleOp>())
        f.walk([&](air::HerdOp h) {
          if (h->hasAttr("air.multiplex_l2"))
            if (auto x = h->getAttrOfType<IntegerAttr>("x_loc"))
              multiplexL2Cols->insert(x.getInt());
        });
    }
    const std::set<int64_t> &l2Cols = *multiplexL2Cols;
    auto inL2Herd = [&](Operation *op) {
      if (auto h = op->getParentOfType<air::HerdOp>())
        return h->hasAttr("air.multiplex_l2");
      auto ch = cast<air::ChannelInterface>(op);
      auto ms =
          air::getMemorySpace(cast<BaseMemRefType>(ch.getMemref().getType()));
      if (!ms || *ms != air::MemorySpace::L2)
        return true; // an L3 end: the shim
      Value m = ch.getMemref();
      Operation *def = m.getDefiningOp();
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(def))
        for (auto a : exec.getOps<memref::AllocOp>())
          def = a;
      auto col = def ? def->getAttrOfType<IntegerAttr>("air.memtile_col")
                     : IntegerAttr();
      return col && l2Cols.count(col.getInt());
    };
    auto allIn = [&](auto &ops) {
      return llvm::all_of(ops, [&](auto op) { return inL2Herd(op); });
    };
    bool herdL2 = !l2Cols.empty() && !a_gets.empty() && !b_gets.empty() &&
                  allIn(a_gets) && allIn(b_gets) && allIn(a_puts) &&
                  allIn(b_puts);
    SmallVector<air::MemorySpace> withL2(targetMemorySpaces.begin(),
                                         targetMemorySpaces.end());
    if (herdL2 && !llvm::is_contained(withL2, air::MemorySpace::L2))
      withL2.push_back(air::MemorySpace::L2);
    // Filter out put/get memory space based on aggressive mode option
    if (!hitsMemorySpaceForAggMode(a_puts, a_gets, withL2))
      return false;
    if (!hitsMemorySpaceForAggMode(b_puts, b_gets, withL2))
      return false;
    // A merge that only the function's own spaces allow must not reach a
    // channel other functions use too.
    SmallVector<air::MemorySpace> moduleSpaces;
    for (air::MemorySpace ms : targetMemorySpaces)
      if (!llvm::is_contained(functionOnlySpaces, ms))
        moduleSpaces.push_back(ms);
    auto inFunction = [&](Operation *op) {
      return currentFunction->isAncestor(op);
    };
    bool onlyInFunction =
        llvm::all_of(a_puts, inFunction) && llvm::all_of(a_gets, inFunction) &&
        llvm::all_of(b_puts, inFunction) && llvm::all_of(b_gets, inFunction);
    if (!functionOnlySpaces.empty() && !onlyInFunction &&
        !(!moduleSpaces.empty() &&
          hitsMemorySpaceForAggMode(a_puts, a_gets, moduleSpaces) &&
          hitsMemorySpaceForAggMode(b_puts, b_gets, moduleSpaces)))
      return false;
    bool multiplexesL2 =
        herdL2 || llvm::is_contained(moduleSpaces, air::MemorySpace::L2) ||
        (llvm::is_contained(functionOnlySpaces, air::MemorySpace::L2) &&
         onlyInFunction);
    // b's ops may sit in loops of their own inside the nest they share with
    // a's (b runs several times for each a); the merge moves those loops
    // with them. The shared loops must match.
    auto sameOuterNest = [&](Operation *a, Operation *b) {
      auto aNest = getParentLoopNest(a);
      auto bNest = getParentLoopNest(b);
      if (bNest.size() < aNest.size())
        return false;
      unsigned extra = bNest.size() - aNest.size();
      // On a core, a and then b's loop run in program order inside the same
      // loops. The L2 side must then send a's data and b's through one DMA
      // channel, which needs L2 multiplexing; without it two memtile
      // channels would feed one core channel. L2 multiplexing that only the
      // function names covers channels no other function uses.
      if (extra && programOrderOnOneCore(a, b, /*bInLoops=*/true) == 1) {
        Region *herdBody = &a->getParentOfType<air::HerdOp>().getRegion();
        return sameGuardsBelow(a, herdBody, b, herdBody) && multiplexesL2;
      }
      if (extra && !opToMergeWith(a, b))
        return false;
      for (unsigned i = 0; i < aNest.size(); i++)
        if (!areEquivalentControlLoops(aNest[i], bNest[i + extra]))
          return false;
      return true;
    };
    if (rename) {
      // Renamed, the two are one channel of one shape: each must move data
      // the same way (into the cores, or out of them) and reach the same
      // cores, under the same guards.
      auto inHerd = [](auto &ops) {
        return llvm::any_of(ops, [](auto op) {
          return op->template getParentOfType<air::HerdOp>();
        });
      };
      if (inHerd(a_gets) != inHerd(b_gets) || inHerd(a_puts) != inHerd(b_puts))
        return false;
      if (chan_a.getSize() != chan_b.getSize() ||
          chan_a->getAttr("broadcast_shape") !=
              chan_b->getAttr("broadcast_shape"))
        return false;
      auto sameGuards = [&](auto &xs, auto &ys) {
        return llvm::all_of(xs, [&](auto x) {
          return llvm::all_of(
              ys, [&](auto y) { return areUnderTheSameAffineIfCond(x, y); });
        });
      };
      return sameGuards(a_puts, b_puts) && sameGuards(a_gets, b_gets);
    }
    for (unsigned i = 0; i < a_puts.size(); i++)
      if (!sameOuterNest(a_puts[i], b_puts[i]))
        return false;
    for (unsigned i = 0; i < a_gets.size(); i++)
      if (!sameOuterNest(a_gets[i], b_gets[i]))
        return false;
    return true;
  }

  // Find the first control loop that is mismatching. Assume longer_loop_nest is
  // one-loop more than shorter_loop_nest.
  scf::ForOp findMismatchControlLoop(std::vector<Block *> longer_loop_nest,
                                     std::vector<Block *> shorter_loop_nest) {
    if (longer_loop_nest.size() - shorter_loop_nest.size() != 1)
      return scf::ForOp();
    scf::ForOp mismatchScfFor = scf::ForOp();
    unsigned index = 0;
    for (unsigned i = 0; i < shorter_loop_nest.size(); i++) {
      auto aLoop = shorter_loop_nest[i];
      auto bLoop = longer_loop_nest[index++];
      if (!areEquivalentControlLoops(aLoop, bLoop)) {
        mismatchScfFor = dyn_cast_if_present<scf::ForOp>(bLoop->getParentOp());
        bLoop = longer_loop_nest[index++];
        if (!areEquivalentControlLoops(aLoop, bLoop))
          return scf::ForOp();
      }
    }
    return mismatchScfFor;
  }

  std::tuple<bool, std::string>
  checkIfTemporalMergeableByScfForImpl(std::vector<Block *> a_loop_nest,
                                       std::vector<Block *> b_loop_nest) {
    std::tuple<bool, std::string> notMergeable = {false, ""};
    std::tuple<bool, std::string> mergeableToLB = {true, "LB"};
    std::tuple<bool, std::string> mergeableToUB = {true, "UB"};
    if (std::abs((int)a_loop_nest.size() - (int)b_loop_nest.size()) != 1)
      return notMergeable;
    if (a_loop_nest.size() < b_loop_nest.size()) {
      auto mismatchScfFor = findMismatchControlLoop(b_loop_nest, a_loop_nest);
      if (!mismatchScfFor)
        return notMergeable;
      if (auto constLB = getConstantIntValue(mismatchScfFor.getLowerBound()))
        if (*constLB < 1)
          return notMergeable;
      // Merge by unpeeling into LB.
      return mergeableToLB;
    } else {
      auto mismatchScfFor = findMismatchControlLoop(a_loop_nest, b_loop_nest);
      if (!mismatchScfFor)
        return notMergeable;
      // Merge by unpeeling into UB.
      return mergeableToUB;
    }
  }
  std::tuple<bool, std::string>
  checkIfTemporalMergeableImpl(std::vector<Block *> a_loop_nest,
                               std::vector<Block *> b_loop_nest) {
    std::tuple<bool, std::string> notMergeable = {false, ""};
    std::tuple<bool, std::string> mergeableToLB = {true, "LB"};
    std::tuple<bool, std::string> mergeableToUB = {true, "UB"};
    std::tuple<bool, std::string> mergeableNoForLoop = {true, "NFL"};
    if (std::abs((int)a_loop_nest.size() - (int)b_loop_nest.size()) == 1)
      return checkIfTemporalMergeableByScfForImpl(a_loop_nest, b_loop_nest);
    else if (a_loop_nest.size() != b_loop_nest.size())
      return notMergeable;

    for (unsigned i = 0; i < a_loop_nest.size(); i++) {
      if (!areEquivalentControlLoops(a_loop_nest[i], b_loop_nest[i]))
        return notMergeable;
    }
    return mergeableNoForLoop;
  }
  // An L2 buffer pinned to a memtile is moved by that memtile's DMA
  // channels, so channels whose L2 buffers are pinned to different memtiles
  // cannot share one.
  bool pinnedMemtilesDiffer(const std::vector<air::ChannelPutOp> &aPuts,
                            const std::vector<air::ChannelGetOp> &aGets,
                            const std::vector<air::ChannelPutOp> &bPuts,
                            const std::vector<air::ChannelGetOp> &bGets) {
    std::set<int64_t> cols = pinnedMemtiles(aPuts, aGets);
    std::set<int64_t> bCols = pinnedMemtiles(bPuts, bGets);
    cols.insert(bCols.begin(), bCols.end());
    return cols.size() > 1;
  }
  // The memtile columns that air.memtile_col pins the L2 buffers of `puts`
  // and `gets` to, read where AIRToAIE reads it: on the memref.alloc.
  std::set<int64_t> pinnedMemtiles(const std::vector<air::ChannelPutOp> &puts,
                                   const std::vector<air::ChannelGetOp> &gets) {
    std::set<int64_t> cols;
    auto visit = [&](Value memref) {
      if (air::getMemorySpace(llvm::cast<BaseMemRefType>(memref.getType())) !=
          air::MemorySpace::L2)
        return;
      while (auto arg = dyn_cast<BlockArgument>(memref)) {
        memref = getHierOperandFromHierBlockArgument(arg);
        if (!memref)
          return;
      }
      // Through an air.execute, the value its terminator yields for this
      // result; the execute's first result is its token.
      if (auto exec = memref.getDefiningOp<air::ExecuteOp>()) {
        unsigned n = cast<OpResult>(memref).getResultNumber();
        if (n == 0)
          return;
        memref = exec.getBody().getTerminator()->getOperand(n - 1);
      }
      auto alloc = memref.getDefiningOp<memref::AllocOp>();
      if (!alloc)
        return;
      if (auto pin = alloc->getAttrOfType<IntegerAttr>(air::attrs::MemtileCol))
        cols.insert(pin.getInt());
    };
    for (auto op : puts)
      visit(op.getMemref());
    for (auto op : gets)
      visit(op.getMemref());
    return cols;
  }
  static Value getHierOperandFromHierBlockArgument(BlockArgument arg) {
    if (!arg)
      return nullptr;
    auto hierArgOwner = air::getHierarchyArgOwner(arg);
    if (!hierArgOwner)
      return nullptr;
    if (auto tiedOper = hierArgOwner.getTiedKernelOperand(arg))
      return tiedOper;
    return nullptr;
  }
  // Whether two memrefs are one buffer: the same value once hierarchy
  // arguments are traced to the operands they are tied to.
  bool memrefsAreTheSameBuffer(Value a, Value b) {
    auto root = [&](Value v) {
      while (Value o = getHierOperandFromHierBlockArgument(
                 llvm::dyn_cast_if_present<BlockArgument>(v)))
        v = o;
      return v;
    };
    return root(a) == root(b);
  }
  // Returns true if the two memref values are affinitive to the same DMA
  // channel. This is used to determine whether DMA operations between them can
  // share the same channel.
  bool memrefsAreAffinitiveToSameChannel(Value a, Value b) {
    // Extract the memory space (e.g., L1, L2, L3) from the memref types.
    auto aMemorySpace =
        air::getMemorySpace(llvm::cast<BaseMemRefType>(a.getType()));
    auto bMemorySpace =
        air::getMemorySpace(llvm::cast<BaseMemRefType>(b.getType()));
    // If both memrefs are in L3 (DDR), they are considered affinitive to all
    // shim DMA channels.
    if (aMemorySpace == air::MemorySpace::L3 &&
        bMemorySpace == air::MemorySpace::L3)
      return true;
    // For non-L3 cases, memrefs are only guaranteed to share a channel if they
    // are the same. First, check if both values are proper MemRefType values.
    if (!isa<MemRefType>(a.getType()))
      return false;
    if (!isa<MemRefType>(b.getType()))
      return false;
    // If both values are exactly the same SSA value, they clearly share
    // affinity.
    if (a == b)
      return true;
    // Try to resolve their defining operations through hierarchy, if they're
    // block arguments.
    auto aHierOper = getHierOperandFromHierBlockArgument(
        llvm::dyn_cast_if_present<BlockArgument>(a));
    auto bHierOper = getHierOperandFromHierBlockArgument(
        llvm::dyn_cast_if_present<BlockArgument>(b));
    // If either couldn't be resolved, conservatively assume no affinity.
    if (!(aHierOper && bHierOper))
      return false;
    // If both resolved to the same defining operation, they share affinity.
    if (aHierOper == bHierOper)
      return true;
    // Otherwise, they are assumed to be affinitive to different channels.
    return false;
  }
  // Check if two ssa value lists are identical.
  // Whether the lists agree on every entry both give as a constant; the
  // others are not compared.
  bool areTheSameSSAValueLists(ArrayRef<OpFoldResult> a,
                               ArrayRef<OpFoldResult> b) {
    if (a.size() != b.size())
      return false;
    for (unsigned i = 0; i < a.size(); i++) {
      auto constAElem = getConstantIntValue(a[i]);
      auto constBElem = getConstantIntValue(b[i]);
      if (constAElem && constBElem)
        // Unequal constant values
        if (*constAElem != *constBElem)
          return false;
    }
    return true;
  }
  // Check if two channel ops are under identical affine.if condition blocks.
  bool areUnderTheSameAffineIfCond(Operation *a, Operation *b) {
    auto a_loop_nest = getParentLoopNest(a);
    auto b_loop_nest = getParentLoopNest(b);
    affine::AffineIfOp a_aif = nullptr;
    affine::AffineIfOp b_aif = nullptr;
    for (unsigned i = 0; i < a_loop_nest.size(); i++) {
      for (unsigned j = 0; j < b_loop_nest.size(); j++) {
        auto a_parent = a_loop_nest[i]->getParentOp();
        if (!a_parent)
          continue;
        auto b_parent = b_loop_nest[j]->getParentOp();
        if (!b_parent)
          continue;
        a_aif = dyn_cast_if_present<affine::AffineIfOp>(a_parent);
        if (!a_aif)
          continue;
        b_aif = dyn_cast_if_present<affine::AffineIfOp>(b_parent);
        if (!b_aif)
          continue;
        // Reached innermost affine.if op for both a and b loop nests.
        if (a_aif.getIntegerSet() == b_aif.getIntegerSet())
          return true;
        else
          return false;
      }
    }
    // One of a or b is under affine.if.
    if (a_aif || b_aif)
      return false;
    // Default case when neither a nor b is under affine.if.
    return true;
  }
  // Check of two air.channels are mergeable in time, by fusing into a shared
  // scf.for loop. Returns a tuple of bool of whether mergeable, and string of
  // fusing into for loop lower bound (LB) or upper bound (UB), or fuse with no
  // for loop (NFL).
  std::tuple<bool, std::string>
  checkIfTemporalMergeable(air::ChannelOp chan_a, air::ChannelOp chan_b) {
    std::tuple<bool, std::string> notMergeable = {false, ""};

    // Each npu_core_stream channel is a core stream port of its own.
    if (chan_a.getChannelType() == "npu_core_stream" ||
        chan_b.getChannelType() == "npu_core_stream")
      return notMergeable;

    // Check if channels have the same channel_type
    if (!haveSameChannelType(chan_a, chan_b))
      return notMergeable;

    std::vector<air::ChannelPutOp> a_puts =
        getChannelPutOpThroughSymbol(chan_a);
    std::vector<air::ChannelPutOp> b_puts =
        getChannelPutOpThroughSymbol(chan_b);
    std::vector<air::ChannelGetOp> a_gets =
        getChannelGetOpThroughSymbol(chan_a);
    std::vector<air::ChannelGetOp> b_gets =
        getChannelGetOpThroughSymbol(chan_b);
    std::tuple<bool, std::string> mergeableToLB = {true, "LB"};
    std::tuple<bool, std::string> mergeableToUB = {true, "UB"};
    std::tuple<bool, std::string> mergeableNoForLoop = {true, "NFL"};
    if (a_puts.size() != b_puts.size())
      return notMergeable;
    if (a_puts.size() != 1)
      return notMergeable;
    if (a_gets.size() != b_gets.size())
      return notMergeable;
    if (a_gets.size() != 1)
      return notMergeable;
    // Check for identical src and dst memrefs, offset, size and stride lists
    Value aMemref = a_puts[0].getMemref();
    SmallVector<OpFoldResult> aOffsets = a_puts[0].getMixedOffsets();
    SmallVector<OpFoldResult> aSizes = a_puts[0].getMixedSizes();
    SmallVector<OpFoldResult> aStrides = a_puts[0].getMixedStrides();
    for (unsigned i = 1; i < a_puts.size(); i++)
      if ((!memrefsAreAffinitiveToSameChannel(aMemref,
                                              a_puts[i].getMemref())) ||
          (!areTheSameSSAValueLists(aOffsets, a_puts[i].getMixedOffsets())) ||
          (!areTheSameSSAValueLists(aSizes, a_puts[i].getMixedSizes())) ||
          (!areTheSameSSAValueLists(aStrides, a_puts[i].getMixedStrides())))
        return notMergeable; // Inconsistent memory use for all puts
    Value bMemref = b_puts[0].getMemref();
    SmallVector<OpFoldResult> bOffsets = b_puts[0].getMixedOffsets();
    SmallVector<OpFoldResult> bSizes = b_puts[0].getMixedSizes();
    SmallVector<OpFoldResult> bStrides = b_puts[0].getMixedStrides();
    for (unsigned i = 1; i < b_puts.size(); i++)
      if ((!memrefsAreAffinitiveToSameChannel(bMemref,
                                              b_puts[i].getMemref())) ||
          (!areTheSameSSAValueLists(bOffsets, b_puts[i].getMixedOffsets())) ||
          (!areTheSameSSAValueLists(bSizes, b_puts[i].getMixedSizes())) ||
          (!areTheSameSSAValueLists(bStrides, b_puts[i].getMixedStrides())))
        return notMergeable; // Inconsistent memory use for all puts
    if ((!memrefsAreAffinitiveToSameChannel(aMemref, bMemref)))
      return notMergeable;
    aMemref = a_gets[0].getMemref();
    aOffsets = a_gets[0].getMixedOffsets();
    aSizes = a_gets[0].getMixedSizes();
    aStrides = a_gets[0].getMixedStrides();
    for (unsigned i = 1; i < a_gets.size(); i++)
      if ((!memrefsAreAffinitiveToSameChannel(aMemref,
                                              a_gets[i].getMemref())) ||
          (!areTheSameSSAValueLists(aOffsets, a_gets[i].getMixedOffsets())) ||
          (!areTheSameSSAValueLists(aSizes, a_gets[i].getMixedSizes())) ||
          (!areTheSameSSAValueLists(aStrides, a_gets[i].getMixedStrides())))
        return notMergeable; // Inconsistent memory use for all gets
    bMemref = b_gets[0].getMemref();
    bOffsets = b_gets[0].getMixedOffsets();
    bSizes = b_gets[0].getMixedSizes();
    bStrides = b_gets[0].getMixedStrides();
    for (unsigned i = 1; i < b_gets.size(); i++)
      if ((!memrefsAreAffinitiveToSameChannel(bMemref,
                                              b_gets[i].getMemref())) ||
          (!areTheSameSSAValueLists(bOffsets, b_gets[i].getMixedOffsets())) ||
          (!areTheSameSSAValueLists(bSizes, b_gets[i].getMixedSizes())) ||
          (!areTheSameSSAValueLists(bStrides, b_gets[i].getMixedStrides())))
        return notMergeable; // Inconsistent memory use for all gets
    if ((!memrefsAreAffinitiveToSameChannel(aMemref, bMemref)) ||
        (!areTheSameSSAValueLists(aOffsets, bOffsets)) ||
        (!areTheSameSSAValueLists(aSizes, bSizes)) ||
        (!areTheSameSSAValueLists(aStrides, bStrides)))
      return notMergeable;
    // If destinations of the two channel ops fall into different affine.if
    // conditions, which imply spatial scaling, then they are not fusable in
    // time.
    for (unsigned i = 0; i < a_gets.size(); i++)
      if ((!areUnderTheSameAffineIfCond(a_gets[i], b_gets[i])))
        return notMergeable;
    // A temporal merge keeps one channel's transfers outside herds and erases
    // the other's, so the two must move one buffer. Affinity is not enough:
    // any two L3 buffers are affinitive to the shim's channels, and merging
    // transfers into two of them would fill one twice and the other never.
    auto sameBufferOutsideHerds = [&](auto aOp, auto bOp) {
      if (aOp->template getParentOfType<air::HerdOp>() ||
          bOp->template getParentOfType<air::HerdOp>())
        return true;
      return memrefsAreTheSameBuffer(aOp.getMemref(), bOp.getMemref());
    };
    if (!sameBufferOutsideHerds(a_puts[0], b_puts[0]) ||
        !sameBufferOutsideHerds(a_gets[0], b_gets[0]))
      return notMergeable;
    // Prevent temporal merge when channel puts read from the same non-L3
    // buffer (same SSA value) in sibling loops at the same nesting depth but
    // in different loop bodies. The buffer may contain different data in each
    // phase (e.g., gate vs up weights refilled by different L3-to-L2 transfers
    // in sequential scf.for loops), and merging would collapse both phases into
    // one, losing the second phase's data.
    // We only check same-size nests here; different-size nests proceed to
    // checkIfTemporalMergeableImpl which handles valid loop-unpeeling merges.
    // We use SSA identity (==) rather than memrefsAreAffinitiveToSameChannel
    // because affinity means "can share a DMA channel" (hardware
    // compatibility), not "contains the same data." NOTE: This guard only
    // applies to the non-aggressive temporal merge path. The aggressive spatial
    // merge path (checkIfMergeable / mergeChannels) does not have this guard
    // and may still merge such channels.
    if (a_puts[0].getMemref() == b_puts[0].getMemref()) {
      auto ms = air::getMemorySpace(
          llvm::cast<BaseMemRefType>(a_puts[0].getMemref().getType()));
      if (ms && *ms != air::MemorySpace::L3) {
        auto aNest = getParentLoopNest(a_puts[0].getOperation());
        auto bNest = getParentLoopNest(b_puts[0].getOperation());
        if (aNest.size() == bNest.size() && aNest != bNest)
          return notMergeable;
      }
    }
    std::vector<std::tuple<bool, std::string>> putResults;
    for (unsigned i = 0; i < a_puts.size(); i++) {
      auto a_put_loop_nest = getParentLoopNest(a_puts[i].getOperation());
      auto b_put_loop_nest = getParentLoopNest(b_puts[i].getOperation());
      putResults.push_back(
          checkIfTemporalMergeableImpl(a_put_loop_nest, b_put_loop_nest));
    }
    std::vector<std::tuple<bool, std::string>> getResults;
    for (unsigned i = 0; i < a_gets.size(); i++) {
      auto a_get_loop_nest = getParentLoopNest(a_gets[i].getOperation());
      auto b_get_loop_nest = getParentLoopNest(b_gets[i].getOperation());
      getResults.push_back(
          checkIfTemporalMergeableImpl(a_get_loop_nest, b_get_loop_nest));
    }
    bool overallUBMergeable = true;
    bool overallLBMergeable = true;
    bool overallNFLMergeable = true;
    for (auto putRes : putResults) {
      if (!std::get<0>(putRes))
        return notMergeable;
      overallUBMergeable &= (std::get<1>(putRes) == "UB");
      overallLBMergeable &= (std::get<1>(putRes) == "LB");
      overallNFLMergeable &= (std::get<1>(putRes) == "NFL");
    }
    for (auto getRes : getResults) {
      if (!std::get<0>(getRes))
        return notMergeable;
      overallUBMergeable &= (std::get<1>(getRes) == "UB");
      overallLBMergeable &= (std::get<1>(getRes) == "LB");
      overallNFLMergeable &= (std::get<1>(getRes) == "NFL");
    }
    if (overallNFLMergeable)
      return mergeableNoForLoop;
    // Merging into a loop bound erases one channel's ops and adds an
    // iteration to the other channel's loop. Each erased op must do what the
    // loop's op would do in that added iteration. Whether the op comes before
    // or after the loop decides which bound is extended.
    if (!overallLBMergeable && !overallUBMergeable)
      return notMergeable;
    SmallVector<air::ChannelInterface> xs, ys;
    xs.append(a_puts.begin(), a_puts.end());
    xs.append(a_gets.begin(), a_gets.end());
    ys.append(b_puts.begin(), b_puts.end());
    ys.append(b_gets.begin(), b_gets.end());
    std::optional<std::string> bound;
    for (auto [x, y] : llvm::zip(xs, ys)) {
      auto side = peeledMatchesLoop(x, y);
      if (!side || (bound && *bound != *side))
        return notMergeable;
      bound = side;
    }
    return *bound == "LB" ? mergeableToLB : mergeableToUB;
  }

  // Expresses index value `v` as an affine expression. `iv` is replaced by
  // the constant `ivValue`, induction variables in `same` by the ones they
  // map to, and air.execute results by the value the execute yields. Values
  // not computed by affine or integer arithmetic become symbols, collected in
  // `syms`. None if `v` is not affine in these.
  static std::optional<AffineExpr> asAffine(Value v, Value iv, int64_t ivValue,
                                            const IRMapping &same,
                                            SmallVectorImpl<Value> &syms,
                                            unsigned depth = 0) {
    MLIRContext *ctx = v.getContext();
    if (depth > 32)
      return std::nullopt;
    v = same.lookupOrDefault(v);
    if (iv && v == iv)
      return getAffineConstantExpr(ivValue, ctx);
    if (auto c = getConstantIntValue(v))
      return getAffineConstantExpr(*c, ctx);
    auto symbol = [&]() {
      auto it = llvm::find(syms, v);
      unsigned n = it - syms.begin();
      if (it == syms.end())
        syms.push_back(v);
      return getAffineSymbolExpr(n, ctx);
    };
    Operation *def = v.getDefiningOp();
    if (!def)
      return symbol();
    auto operand = [&](Value x) {
      return asAffine(x, iv, ivValue, same, syms, depth + 1);
    };
    if (auto exec = dyn_cast<air::ExecuteOp>(def)) {
      unsigned n = cast<OpResult>(v).getResultNumber();
      if (n == 0)
        return std::nullopt; // async token
      return operand(exec.getBody().getTerminator()->getOperand(n - 1));
    }
    if (auto apply = dyn_cast<affine::AffineApplyOp>(def)) {
      SmallVector<AffineExpr> operands;
      for (Value x : apply.getMapOperands()) {
        auto e = operand(x);
        if (!e)
          return std::nullopt;
        operands.push_back(*e);
      }
      AffineMap map = apply.getAffineMap();
      return map.getResult(0).replaceDimsAndSymbols(
          ArrayRef(operands).take_front(map.getNumDims()),
          ArrayRef(operands).drop_front(map.getNumDims()));
    }
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(def))
      return operand(def->getOperand(0));
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def)) {
      auto l = operand(def->getOperand(0)), r = operand(def->getOperand(1));
      if (!l || !r)
        return std::nullopt;
      if (isa<arith::AddIOp>(def))
        return *l + *r;
      if (isa<arith::SubIOp>(def))
        return *l - *r;
      if (!isa<AffineConstantExpr>(*l) && !isa<AffineConstantExpr>(*r))
        return std::nullopt;
      return *l * *r;
    }
    return symbol();
  }

  // The memref underlying `v`, looking through views and hierarchy op block
  // arguments.
  static Value bufferOf(Value v) {
    for (unsigned step = 0; v && step < 64; ++step) {
      if (auto view = v.getDefiningOp<ViewLikeOpInterface>()) {
        v = view.getViewSource();
        continue;
      }
      Value outer = getHierOperandFromHierBlockArgument(
          llvm::dyn_cast_if_present<BlockArgument>(v));
      if (!outer)
        return v;
      v = outer;
    }
    return v;
  }

  // Collects the ops that run after `first` and before `second`: walking up
  // from `first` to the closest region containing both, across to the
  // ancestor of `second` there, then down to `second`. None if `second` does
  // not come after `first` in program order.
  std::optional<SmallVector<Operation *>> opsBetween(Operation *first,
                                                     Operation *second) {
    Region *common = first->getParentRegion();
    while (common && !common->isAncestor(second->getParentRegion()))
      common = common->getParentOp() ? common->getParentOp()->getParentRegion()
                                     : nullptr;
    if (!common)
      return std::nullopt;
    Operation *a = common->findAncestorOpInRegion(*first);
    Operation *b = common->findAncestorOpInRegion(*second);
    if (!a || !b || a == b || a->getBlock() != b->getBlock() ||
        !a->isBeforeInBlock(b))
      return std::nullopt;
    SmallVector<Operation *> ops;
    for (Operation *x = first; x != a; x = x->getParentOp())
      for (Operation *o = x->getNextNode(); o; o = o->getNextNode())
        ops.push_back(o);
    for (Operation *o = a->getNextNode(); o != b; o = o->getNextNode())
      ops.push_back(o);
    for (Operation *x = second; x != b; x = x->getParentOp())
      for (Operation &o : *x->getBlock()) {
        if (&o == x)
          break;
        ops.push_back(&o);
      }
    return ops;
  }

  // One of `x` and `y` is in a loop and the other just outside it. Returns
  // the loop bound the outside op can be merged into: "LB" if it comes before
  // the loop, "UB" if after. The outside op must move exactly what the loop's
  // op would move in the added iteration (lb - step, or ub): the same buffer,
  // offsets, sizes, strides and padding, under loops with the same bounds.
  // None otherwise.
  std::optional<std::string> peeledMatchesLoop(air::ChannelInterface x,
                                               air::ChannelInterface y) {
    bool xInLoop = getParentLoopNest(x).size() > getParentLoopNest(y).size();
    air::ChannelInterface inLoop = xInLoop ? x : y;
    air::ChannelInterface peeled = xInLoop ? y : x;
    scf::ForOp loop = findMismatchControlLoop(getParentLoopNest(inLoop),
                                              getParentLoopNest(peeled));
    if (!loop)
      return std::nullopt;
    auto lb = getConstantIntValue(loop.getLowerBound());
    auto ub = getConstantIntValue(loop.getUpperBound());
    auto step = getConstantIntValue(loop.getStep());
    if (!lb || !ub || !step)
      return std::nullopt;
    std::string bound;
    if (opsBetween(peeled, loop))
      bound = "LB";
    else if (opsBetween(loop, peeled))
      bound = "UB";
    else
      return std::nullopt;
    // The iteration the merge adds: before the first, or after the last,
    // past those already merged into this bound.
    int64_t pending =
        pendingSteps.lookup({inLoop.getOperation(), bound == "LB" ? 1u : 0u});
    int64_t trips = *ub > *lb ? llvm::divideCeilSigned(*ub - *lb, *step) : 0;
    int64_t at = bound == "LB" ? *lb - (pending + 1) * *step
                               : *lb + (trips + pending) * *step;

    // The loops enclosing `op` below `until`, innermost first.
    auto loopsOf = [](Operation *op, Operation *until) {
      SmallVector<LoopLikeOpInterface> loops;
      for (Operation *p = op->getParentOp(); p && p != until;
           p = p->getParentOp())
        if (isa<scf::ForOp, scf::ParallelOp>(p))
          loops.push_back(cast<LoopLikeOpInterface>(p));
      return loops;
    };
    // Pair the loops around the in-loop op, minus `loop` itself, with the
    // loops around the peeled op. Paired loops that are different ops must
    // have the same bounds; their induction variables are then treated as
    // equal.
    SmallVector<LoopLikeOpInterface> inner = loopsOf(inLoop, loop);
    SmallVector<LoopLikeOpInterface> outer = loopsOf(loop, nullptr);
    inner.append(outer.begin(), outer.end());
    SmallVector<LoopLikeOpInterface> peeledLoops = loopsOf(peeled, nullptr);
    if (peeledLoops.size() != inner.size())
      return std::nullopt;
    auto sameValues = [](std::optional<SmallVector<OpFoldResult>> a,
                         std::optional<SmallVector<OpFoldResult>> b) {
      if (!a || !b || a->size() != b->size())
        return false;
      for (auto [x, y] : llvm::zip(*a, *b)) {
        auto cx = getConstantIntValue(x), cy = getConstantIntValue(y);
        if (x != y && (!cx || !cy || *cx != *cy))
          return false;
      }
      return true;
    };
    IRMapping same;
    for (auto [f, g] : llvm::zip(inner, peeledLoops)) {
      if (f == g)
        continue;
      if (f->getName() != g->getName() ||
          !sameValues(f.getLoopLowerBounds(), g.getLoopLowerBounds()) ||
          !sameValues(f.getLoopUpperBounds(), g.getLoopUpperBounds()) ||
          !sameValues(f.getLoopSteps(), g.getLoopSteps()))
        return std::nullopt;
      auto fv = f.getLoopInductionVars(), gv = g.getLoopInductionVars();
      if (!fv || !gv || fv->size() != gv->size())
        return std::nullopt;
      for (auto [a, b] : llvm::zip(*fv, *gv))
        same.map(b, a);
    }

    if (bufferOf(inLoop.getMemref()) != bufferOf(peeled.getMemref()) ||
        inLoop->getAttr("pad_before") != peeled->getAttr("pad_before") ||
        inLoop->getAttr("pad_after") != peeled->getAttr("pad_after"))
      return std::nullopt;
    Value iv = loop.getInductionVar();
    auto equal = [&](ArrayRef<OpFoldResult> a, ArrayRef<OpFoldResult> b) {
      if (a.size() != b.size())
        return false;
      for (auto [fa, fb] : llvm::zip(a, b)) {
        SmallVector<Value> syms;
        auto expr = [&](OpFoldResult f) -> std::optional<AffineExpr> {
          if (auto c = getConstantIntValue(f))
            return getAffineConstantExpr(*c, iv.getContext());
          return asAffine(cast<Value>(f), iv, at, same, syms);
        };
        auto ea = expr(fa), eb = expr(fb);
        if (!ea || !eb ||
            simplifyAffineExpr(*ea, 0, syms.size()) !=
                simplifyAffineExpr(*eb, 0, syms.size()))
          return false;
      }
      return true;
    };
    // Empty offsets mean all zeros.
    auto offsets = [&](air::ChannelInterface op, size_t rank) {
      SmallVector<OpFoldResult> o = op.getMixedOffsets();
      if (o.empty())
        o.assign(rank, OpBuilder(op).getIndexAttr(0));
      return o;
    };
    size_t rank = std::max(inLoop.getMixedOffsets().size(),
                           peeled.getMixedOffsets().size());
    if (!equal(offsets(inLoop, rank), offsets(peeled, rank)) ||
        !equal(inLoop.getMixedSizes(), peeled.getMixedSizes()) ||
        !equal(inLoop.getMixedStrides(), peeled.getMixedStrides()))
      return std::nullopt;
    // What the transfer crosses on its way into the loop is checked with the
    // other merges into the same bound (unpeelGroupValid).
    return bound;
  }

  // A merge of channel `b` into a bound of `a`'s loops, found by the pairing
  // in runOnFunction and applied by applyUnpeels.
  struct Unpeel {
    air::ChannelOp a, b;
    std::string bound;
  };

  // The (in-loop op, peeled op) pairs an Unpeel erases the second of: a
  // core's peeled op is renamed, not erased.
  SmallVector<std::pair<Operation *, Operation *>>
  unpeelMoves(air::ChannelOp a, air::ChannelOp b) {
    SmallVector<std::pair<Operation *, Operation *>> moves;
    auto aPuts = getChannelPutOpThroughSymbol(a);
    auto bPuts = getChannelPutOpThroughSymbol(b);
    auto aGets = getChannelGetOpThroughSymbol(a);
    auto bGets = getChannelGetOpThroughSymbol(b);
    if (!aPuts.empty() && !bPuts.empty() &&
        !bPuts[0]->getParentOfType<air::HerdOp>())
      moves.push_back({aPuts[0], bPuts[0]});
    if (!aGets.empty() && !bGets.empty() &&
        !bGets[0]->getParentOfType<air::HerdOp>())
      moves.push_back({aGets[0], bGets[0]});
    return moves;
  }

  // Whether the merges `members` (in-loop op, peeled op) into the lower
  // (`lb`) or upper bound of `loop` can all be applied.
  bool unpeelGroupValid(scf::ForOp loop, bool lb,
                        ArrayRef<std::pair<Operation *, Operation *>> members) {
    // The channel ops of the loop (cores aside) share its iterations, so
    // each must take the same number of added ones.
    DenseMap<Operation *, int64_t> count;
    llvm::SmallPtrSet<Operation *, 8> moving;
    for (auto [a, b] : members) {
      count[a]++;
      moving.insert(b);
    }
    std::optional<int64_t> n;
    bool same = true;
    loop->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<air::HerdOp>(op))
        return WalkResult::skip();
      if (isa<air::ChannelInterface>(op)) {
        int64_t k = count.lookup(op);
        same &= !n || *n == k;
        n = k;
      }
      return WalkResult::advance();
    });
    if (!same)
      return false;
    // Each peeled transfer moves to the loop's start (or end). Nothing it
    // crosses may write its buffer, nor, for a get, use it at all, apart
    // from the peeled transfers moving with it.
    for (auto [a, b] : members) {
      auto between = lb ? opsBetween(b, loop) : opsBetween(loop, b);
      if (!between)
        return false;
      Value buffer = bufferOf(cast<air::ChannelInterface>(b).getMemref());
      bool isGet = isa<air::ChannelGetOp>(b);
      for (Operation *o : *between) {
        bool conflict = false;
        o->walk([&](Operation *in) {
          if (moving.contains(in))
            return;
          for (OpOperand &use : in->getOpOperands()) {
            Value v = use.get();
            if (!isa<BaseMemRefType>(v.getType()) || bufferOf(v) != buffer)
              continue;
            if (isGet ? !isa<ViewLikeOpInterface, air::HierarchyInterface>(in)
                      : !onlyReads(in, use))
              conflict = true;
          }
        });
        if (conflict)
          return false;
      }
    }
    return true;
  }

  // Applies the merges into loop bounds, all of a loop's bound or none: a
  // merge that cannot be applied takes back every other merge into the
  // bounds it touches, as their added iterations were counted with it.
  void applyUnpeels(ArrayRef<Unpeel> unpeels,
                    std::map<air::ChannelOp, air::ChannelOp> &chan_merge_map) {
    SmallVector<bool> declined(unpeels.size(), false);
    for (bool changed = true; changed;) {
      changed = false;
      llvm::MapVector<
          std::pair<Operation *, unsigned>,
          SmallVector<std::pair<unsigned, std::pair<Operation *, Operation *>>>>
          groups;
      for (auto [i, u] : llvm::enumerate(unpeels)) {
        if (declined[i])
          continue;
        for (auto move : unpeelMoves(u.a, u.b)) {
          scf::ForOp loop = mismatchLoop(move.first, move.second);
          groups[{loop.getOperation(), u.bound == "LB" ? 1u : 0u}].push_back(
              {i, move});
        }
      }
      for (auto &[key, members] : groups) {
        SmallVector<std::pair<Operation *, Operation *>> moves;
        for (auto &m : members)
          moves.push_back(m.second);
        if (key.first && unpeelGroupValid(cast<scf::ForOp>(key.first),
                                          key.second == 1, moves))
          continue;
        for (auto &m : members)
          if (!declined[m.first])
            declined[m.first] = changed = true;
      }
    }
    for (auto [i, u] : llvm::enumerate(unpeels)) {
      if (declined[i]) {
        chan_merge_map.erase(u.b);
        continue;
      }
      mergeChannelOpsTemporally(u.a, u.b, u.bound);
      invalidateChannelIndex();
    }
    pendingSteps.clear();
  }

  // Whether `op` only reads the memref passed as `use`: a put, a load, a
  // linalg input. Views and hierarchy ops count as reads here because the
  // caller walks into the ops that use them.
  static bool onlyReads(Operation *op, OpOperand &use) {
    if (isa<air::ChannelPutOp, memref::LoadOp, vector::TransferReadOp,
            ViewLikeOpInterface, air::HierarchyInterface>(op))
      return true;
    if (auto dma = dyn_cast<air::DmaMemcpyNdOp>(op))
      return use.get() == dma.getSrcMemref() && use.get() != dma.getDstMemref();
    if (auto linalg = dyn_cast<linalg::LinalgOp>(op))
      return linalg.isDpsInput(&use);
    return false;
  }
  std::vector<Block *> getParentLoopNest(Operation *op) {
    std::vector<Block *> parent_loop_nest;
    Operation *parent = op;
    while (parent) {
      if (auto forOp = dyn_cast_if_present<scf::ForOp>(parent))
        parent_loop_nest.push_back(forOp.getBody());
      else if (auto parOp = dyn_cast_if_present<scf::ParallelOp>(parent))
        parent_loop_nest.push_back(parOp.getBody());
      else if (auto hierOp =
                   dyn_cast_if_present<air::HierarchyInterface>(parent))
        parent_loop_nest.push_back(&hierOp->getRegion(0).front());
      else if (auto aifOp = dyn_cast_if_present<affine::AffineIfOp>(parent)) {
        if (aifOp.getThenBlock()->findAncestorOpInBlock(*op))
          parent_loop_nest.push_back(aifOp.getThenBlock());
        else if (aifOp.hasElse() &&
                 aifOp.getElseBlock()->findAncestorOpInBlock(*op))
          parent_loop_nest.push_back(aifOp.getElseBlock());
      }
      parent = parent->getParentOp();
    }
    return parent_loop_nest;
  }
  // Whether two affine.if ops test the same condition on the same core
  // coordinates: the same set, with operands that are the same value, equal
  // constants, or the same tile index of their herds.
  static bool guardSameCores(affine::AffineIfOp aIf, affine::AffineIfOp bIf) {
    if (aIf.getIntegerSet() != bIf.getIntegerSet())
      return false;
    auto tileDim = [](Value v) -> std::optional<unsigned> {
      auto arg = dyn_cast<BlockArgument>(v);
      if (!arg)
        return std::nullopt;
      auto herd = dyn_cast<air::HerdOp>(arg.getOwner()->getParentOp());
      if (!herd)
        return std::nullopt;
      for (auto [i, id] : llvm::enumerate(herd.getIds()))
        if (id == arg)
          return i;
      return std::nullopt;
    };
    return llvm::all_of(llvm::zip(aIf->getOperands(), bIf->getOperands()),
                        [&](auto pair) {
                          auto [x, y] = pair;
                          if (x == y)
                            return true;
                          if (auto cx = getConstantIntValue(x))
                            return getConstantIntValue(y) == cx;
                          auto dx = tileDim(x);
                          return dx && tileDim(y) == dx;
                        });
  }
  bool areEquivalentControlLoops(Block *aBlock, Block *bBlock) {
    Operation *a = aBlock->getParentOp();
    Operation *b = bBlock->getParentOp();
    if (!a)
      return false;
    if (!b)
      return false;
    if (isa<scf::ForOp>(a) && isa<scf::ForOp>(b)) {
      auto a_for = dyn_cast_if_present<scf::ForOp>(a);
      auto b_for = dyn_cast_if_present<scf::ForOp>(b);
      if (a_for == b_for)
        return true;
      // Loops with the same (possibly run-time) bound values have the same
      // trip count.
      if (a_for.getLowerBound() == b_for.getLowerBound() &&
          a_for.getUpperBound() == b_for.getUpperBound() &&
          a_for.getStep() == b_for.getStep())
        return true;
      std::optional<int64_t> aLbCstOp =
          mlir::getConstantIntValue(a_for.getLowerBound());
      std::optional<int64_t> aUbCstOp =
          mlir::getConstantIntValue(a_for.getUpperBound());
      std::optional<int64_t> aStepCstOp =
          mlir::getConstantIntValue(a_for.getStep());
      std::optional<int64_t> bLbCstOp =
          mlir::getConstantIntValue(b_for.getLowerBound());
      std::optional<int64_t> bUbCstOp =
          mlir::getConstantIntValue(b_for.getUpperBound());
      std::optional<int64_t> bStepCstOp =
          mlir::getConstantIntValue(b_for.getStep());
      if (aLbCstOp && aUbCstOp && aStepCstOp && bLbCstOp && bUbCstOp &&
          bStepCstOp)
        if (*aLbCstOp == *bLbCstOp && *aUbCstOp == *bUbCstOp &&
            *aStepCstOp == *bStepCstOp)
          return true;
    } else if (isa<scf::ParallelOp>(a) && isa<scf::ParallelOp>(b)) {
      auto a_par = dyn_cast_if_present<scf::ParallelOp>(a);
      auto b_par = dyn_cast_if_present<scf::ParallelOp>(b);
      if (a_par == b_par)
        return true;
      if (a_par.getStep().size() != b_par.getStep().size())
        return false;
      for (unsigned i = 0; i < a_par.getLowerBound().size(); i++) {
        std::optional<int64_t> aLbCstOp =
            mlir::getConstantIntValue(a_par.getLowerBound()[i]);
        std::optional<int64_t> aUbCstOp =
            mlir::getConstantIntValue(a_par.getUpperBound()[i]);
        std::optional<int64_t> aStepCstOp =
            mlir::getConstantIntValue(a_par.getStep()[i]);
        std::optional<int64_t> bLbCstOp =
            mlir::getConstantIntValue(b_par.getLowerBound()[i]);
        std::optional<int64_t> bUbCstOp =
            mlir::getConstantIntValue(b_par.getUpperBound()[i]);
        std::optional<int64_t> bStepCstOp =
            mlir::getConstantIntValue(b_par.getStep()[i]);
        if (aLbCstOp && aUbCstOp && aStepCstOp && bLbCstOp && bUbCstOp &&
            bStepCstOp) {
          if (*aLbCstOp != *bLbCstOp || *aUbCstOp != *bUbCstOp ||
              *aStepCstOp != *bStepCstOp)
            return false;
        } else
          return false;
      }
      return true;
    } else if (isa<air::HierarchyInterface>(a) &&
               isa<air::HierarchyInterface>(b)) {
      if (a == b)
        return true;
      auto aHierSym =
          a->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
      auto bHierSym =
          b->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
      if (aHierSym && bHierSym && aHierSym.str() == bHierSym.str())
        return true;
    } else if (isa<affine::AffineIfOp>(a) && isa<affine::AffineIfOp>(b)) {
      if (a == b)
        return false; // Sharing the same affine.if means spatially parallel
                      // ops. Cannot merge by for loop (i.e. in time).
      auto aIf = dyn_cast_if_present<affine::AffineIfOp>(a);
      auto bIf = dyn_cast_if_present<affine::AffineIfOp>(b);
      // Merging moves b's ops under a's guard. The guards must pick the same
      // cores, or the data meant for one core reaches another.
      if (!guardSameCores(aIf, bIf))
        return false;
      if (aBlock == aIf.getThenBlock() && bBlock == bIf.getThenBlock())
        return true;
      if (aIf.hasElse() && bIf.hasElse() && aBlock == aIf.getElseBlock() &&
          bBlock == bIf.getElseBlock())
        return true;
    }
    return false;
  }
  // Makes `v` available at `a` when `v` is an allocation (an air.execute
  // holding only a memref.alloc) that does not dominate `a`: the allocation
  // moves above the op enclosing `a` in its block, provided its operands
  // dominate that point. It must move rather than be cloned with the channel
  // op, which would fill a different buffer; moveValueDefinitions declines
  // ops with side effects, an allocation among them. Returns false only for
  // an allocation that cannot move; with `dryRun`, moves nothing.
  // Whether `op` is an air.execute whose body is a memref.alloc and the
  // terminator yielding it.
  static bool isAllocExecute(Operation *op) {
    auto exec = dyn_cast_if_present<air::ExecuteOp>(op);
    return exec && exec.getChildOps().size() == 2 &&
           isa<memref::AllocOp>(exec.getChildOps().front());
  }
  bool hoistAllocAbove(Value v, Operation *a, DominanceInfo &dom, bool dryRun) {
    Operation *def = v.getDefiningOp();
    if (!def || !isAllocExecute(def))
      return true;
    if (dom.properlyDominates(def, a))
      return true;
    Operation *anchor = def->getBlock()->findAncestorOpInBlock(*a);
    if (!anchor || !anchor->isBeforeInBlock(def))
      return false;
    for (Value operand : def->getOperands())
      if (!dom.properlyDominates(operand, anchor))
        return false;
    if (!dryRun)
      def->moveBefore(anchor);
    return true;
  }

  // Whether a and b are the same value, or are computed by side-effect free
  // ops without regions that are alike and read the same values.
  static bool sameValue(Value a, Value b) {
    if (a == b)
      return true;
    auto ra = dyn_cast<OpResult>(a), rb = dyn_cast<OpResult>(b);
    if (!ra || !rb || ra.getResultNumber() != rb.getResultNumber())
      return false;
    Operation *da = ra.getOwner(), *db = rb.getOwner();
    if (da->getNumRegions() || db->getNumRegions() || !mlir::isPure(da) ||
        !mlir::isPure(db))
      return false;
    return OperationEquivalence::isEquivalentTo(
        da, db, [](Value x, Value y) { return success(sameValue(x, y)); },
        /*markEquivalent=*/nullptr, OperationEquivalence::IgnoreLocations);
  }
  static bool sameOpFoldResult(OpFoldResult a, OpFoldResult b) {
    auto ca = getConstantIntValue(a), cb = getConstantIntValue(b);
    if (ca || cb)
      return ca == cb;
    return sameValue(cast<Value>(a), cast<Value>(b));
  }

  // A channel op's transfer: its memref, indices and access pattern, the
  // latter as getLinearAccessPattern reduces it when its sizes and strides are
  // constant, so that one access spelled two ways compares equal, and as the
  // op spells it otherwise.
  struct Transfer {
    Value memref;
    SmallVector<OpFoldResult> indices;
    std::optional<air::LinearAccessPattern> pattern;
    SmallVector<OpFoldResult> offsets, sizes, strides;

    bool operator==(const Transfer &o) const {
      auto sameList = [](ArrayRef<OpFoldResult> x, ArrayRef<OpFoldResult> y) {
        return x.size() == y.size() &&
               llvm::all_of(llvm::zip_equal(x, y), [](auto p) {
                 return sameOpFoldResult(std::get<0>(p), std::get<1>(p));
               });
      };
      if (memref != o.memref || !sameList(indices, o.indices) ||
          !sameList(offsets, o.offsets) || !sameList(sizes, o.sizes) ||
          !sameList(strides, o.strides) ||
          pattern.has_value() != o.pattern.has_value())
        return false;
      if (!pattern)
        return true;
      const air::LinearAccessPattern &x = *pattern, &y = *o.pattern;
      if (x.offset != y.offset || x.sizes != y.sizes ||
          x.strides != y.strides ||
          x.offsetTerms.size() != y.offsetTerms.size())
        return false;
      // Each offset term matches a distinct term of the other.
      SmallVector<bool> used(y.offsetTerms.size(), false);
      for (auto &[v, c] : x.offsetTerms) {
        bool found = false;
        for (auto [i, t] : llvm::enumerate(y.offsetTerms)) {
          if (used[i] || t.second != c || !sameValue(v, t.first))
            continue;
          used[i] = found = true;
          break;
        }
        if (!found)
          return false;
      }
      return true;
    }
  };
  static Transfer transferOf(air::ChannelInterface op) {
    Transfer t;
    t.memref = op.getMemref();
    for (Value v : op.getIndices())
      t.indices.push_back(v);
    auto offsets = op.getMixedOffsets();
    auto sizes = op.getMixedSizes();
    auto strides = op.getMixedStrides();
    auto ty = cast<BaseMemRefType>(t.memref.getType());
    if (ty.hasStaticShape())
      t.pattern = air::getLinearAccessPattern(offsets, sizes, strides,
                                              ty.getNumElements());
    if (!t.pattern) {
      t.offsets = offsets;
      t.sizes = sizes;
      t.strides = strides;
    }
    return t;
  }
  // The shortest prefix of s that the whole sequence repeats.
  template <typename T, unsigned N>
  static SmallVector<T, N> repeatingUnit(SmallVector<T, N> s) {
    for (size_t p = 1; p < s.size(); p++) {
      if (s.size() % p)
        continue;
      bool repeats = true;
      for (size_t i = p; i < s.size() && repeats; i++)
        repeats = s[i] == s[i % p];
      if (repeats) {
        s.resize(p);
        break;
      }
    }
    return s;
  }
  // The transfers of `ops` in order, cut to the shortest prefix that the
  // whole sequence repeats: the rotation of buffers the ops go through, the
  // same however many times a loop body was unrolled.
  template <typename OpT>
  static SmallVector<Transfer, 2> rotationOf(const std::vector<OpT> &ops) {
    SmallVector<Transfer, 2> s;
    for (auto op : ops)
      s.push_back(transferOf(op));
    return repeatingUnit(s);
  }
  // Maps each channel that inSequentialLoops pairs with an earlier one to that
  // channel. Only symbols are renamed afterwards; no op moves.
  void mergeChannelsOfSequentialLoops(
      std::vector<air::ChannelOp> &channelOps,
      std::map<air::ChannelOp, air::ChannelOp> &merged) {
    for (unsigned i = 0; i < channelOps.size(); i++) {
      air::ChannelOp a = channelOps[i];
      if (merged.count(a))
        continue;
      // The gets and puts of a and of every channel merged into it so far:
      // a further channel must be ordered against all of them.
      auto aGets = getChannelGetOpThroughSymbol(a);
      auto aPuts = getChannelPutOpThroughSymbol(a);
      if (aGets.empty() && aPuts.empty())
        continue;
      SmallVector<air::ChannelOp> group{a};
      for (unsigned j = i + 1; j < channelOps.size(); j++) {
        air::ChannelOp b = channelOps[j];
        if (merged.count(b) || !canMergeInSequence(group, aGets, aPuts, b))
          continue;
        merged[b] = a;
        group.push_back(b);
        llvm::append_range(aGets, getChannelGetOpThroughSymbol(b));
        llvm::append_range(aPuts, getChannelPutOpThroughSymbol(b));
      }
    }
  }

  // Whether channel b can join `group` (whose gets and puts are aGets and
  // aPuts) by renaming alone, every op staying where it is: see
  // inSequentialLoops.
  bool canMergeInSequence(ArrayRef<air::ChannelOp> group,
                          const std::vector<air::ChannelGetOp> &aGets,
                          const std::vector<air::ChannelPutOp> &aPuts,
                          air::ChannelOp b) {
    air::ChannelOp a = group.front();
    if (a.getSize() != b.getSize() ||
        a->getAttr("broadcast_shape") != b->getAttr("broadcast_shape") ||
        !haveSameChannelType(a, b))
      return false;
    auto bGets = getChannelGetOpThroughSymbol(b);
    auto bPuts = getChannelPutOpThroughSymbol(b);
    if (!inSequentialLoops(aGets, bGets, aPuts, bPuts))
      return false;
    if (pinnedMemtilesDiffer(aPuts, aGets, bPuts, bGets))
      return false;
    // The two arms of an if choose between channels; those stay apart.
    if (llvm::any_of(aPuts, [&](air::ChannelPutOp p) {
          return llvm::any_of(
              bPuts, [&](air::ChannelPutOp q) { return inOppositeArms(p, q); });
        }))
      return false;
    // A core running its herd's body several times in a dispatch: the
    // merged channel's period at most theirs together (as for L1
    // multiplexing).
    SmallVector<air::ChannelOp> both(group.begin(), group.end());
    both.push_back(b);
    if (auto seq = runSequence(both, false); seq && herdReruns(seq->first)) {
      auto one = runSequence(group, false);
      auto other = runSequence({b}, false);
      if (one && other &&
          chainPeriod(seq->second) >
              chainPeriod(one->second) + chainPeriod(other->second))
        return false;
    }
    return true;
  }

  // Whether channels a and b are driven by two loops that run one after the
  // other and move equal transfers between the same places. On each side,
  // every op of a is in a different loop than every op of b, a's loops come
  // first on both sides or b's do, and the ops run on the same cores and
  // move the same volumes in turn. Gets into core memory must go through the
  // same rotation of buffers, moving the same elements. One channel can then
  // carry both loops' transfers in program order, as for two specializations of
  // a loop.
  static bool inSequentialLoops(std::vector<air::ChannelGetOp> aGets,
                                std::vector<air::ChannelGetOp> bGets,
                                std::vector<air::ChannelPutOp> aPuts,
                                std::vector<air::ChannelPutOp> bPuts) {
    auto space = [](air::ChannelInterface op) {
      return air::getMemorySpace(
          cast<BaseMemRefType>(op.getMemref().getType()));
    };
    // The elements an op moves through the channel, padding included.
    auto volume = [](air::ChannelInterface op) -> std::optional<int64_t> {
      auto sizes = op.getMixedSizes();
      if (sizes.empty()) {
        auto ty = cast<BaseMemRefType>(op.getMemref().getType());
        if (!ty.hasStaticShape())
          return std::nullopt;
        return ty.getNumElements();
      }
      auto padBefore = op->getAttrOfType<DenseI32ArrayAttr>("pad_before");
      auto padAfter = op->getAttrOfType<DenseI32ArrayAttr>("pad_after");
      int64_t v = 1;
      for (auto [i, sz] : llvm::enumerate(sizes)) {
        auto c = getConstantIntValue(sz);
        if (!c)
          return std::nullopt;
        int64_t n = *c;
        if (padBefore && (int64_t)i < padBefore.size())
          n += padBefore[i];
        if (padAfter && (int64_t)i < padAfter.size())
          n += padAfter[i];
        v *= n;
      }
      return v;
    };
    // The ancestors of x and y in the innermost region containing both.
    auto phases = [](Operation *x,
                     Operation *y) -> std::pair<Operation *, Operation *> {
      Region *r = x->getParentRegion();
      while (r && !r->isAncestor(y->getParentRegion()))
        r = r->getParentOp()->getParentRegion();
      if (!r)
        return {nullptr, nullptr};
      return {r->findAncestorOpInRegion(*x), r->findAncestorOpInRegion(*y)};
    };
    // Whether x or y is a lone transfer rather than inside a loop of its
    // own.
    auto single = [&](Operation *x, Operation *y) {
      auto [ax, ay] = phases(x, y);
      return !isa_and_present<scf::ForOp>(ax) ||
             !isa_and_present<scf::ForOp>(ay);
    };
    // Orders the phases holding x and y, each a loop or a lone transfer (for
    // example a loop's peeled last step). Lone transfers are only ordered
    // when x and y move the same buffer: lone transfers of different buffers
    // are more likely two streams (A and B) than two phases of one stream.
    // Returns 1 if x's phase comes first, -1 if y's does, and 0 otherwise.
    // `streams`: both channels move the same buffers in turn, more than one
    // (each multiplexes the same streams, A's blocks and B's), so a lone
    // transfer of one buffer is ordered against the other's of another.
    auto loopsOrder = [&](Operation *x, Operation *y, bool streams) {
      auto [ax, ay] = phases(x, y);
      if (!ax || !ay || ax == ay || ax->getBlock() != ay->getBlock())
        return 0;
      if (single(x, y) && !streams &&
          bufferOf(cast<air::ChannelInterface>(x).getMemref()) !=
              bufferOf(cast<air::ChannelInterface>(y).getMemref()))
        return 0;
      return ax->isBeforeInBlock(ay) ? 1 : -1;
    };
    // Which cores run an op: the affine.if arms around it, and for a
    // broadcast put the cores it broadcasts to.
    auto where = [](Operation *op) {
      SmallVector<const void *> sig;
      for (Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
        auto ifOp = dyn_cast<affine::AffineIfOp>(p);
        if (!ifOp)
          continue;
        sig.push_back(ifOp.getIntegerSet().getAsOpaquePointer());
        for (Value v : ifOp.getOperands())
          sig.push_back(v.getAsOpaquePointer());
        sig.push_back(ifOp.getThenRegion().isAncestor(op->getParentRegion())
                          ? (const void *)1
                          : (const void *)2);
      }
      if (auto b = op->getAttr("broadcast_set"))
        sig.push_back(b.getAsOpaquePointer());
      return sig;
    };
    // 1 if all of xs's loops come before ys's, -1 if after, 0 if neither.
    auto sideOrder = [&](auto &xs, auto &ys) {
      auto sp = space(xs.front());
      auto inSpace = [&](auto op) { return space(op) == sp; };
      if (!llvm::all_of(xs, inSpace) || !llvm::all_of(ys, inSpace))
        return 0;
      // The volumes the ops move in turn.
      auto volumes = [&](auto &ops) {
        SmallVector<std::optional<int64_t>> v;
        for (auto op : ops)
          v.push_back(volume(op));
        return repeatingUnit(v);
      };
      // Outside the cores, lone transfers of one buffer may move different
      // volumes (a K loop's L2 tile, then its partial last tile), since a
      // channel's descriptors there run as a chain in program order. Core
      // transfers must match in volume, as loops must.
      bool singles =
          sp != air::MemorySpace::L1 && llvm::all_of(xs, [&](auto x) {
            return llvm::all_of(ys, [&](auto y) {
              return single(x.getOperation(), y.getOperation());
            });
          });
      auto vx = volumes(xs);
      if (llvm::is_contained(vx, std::nullopt) ||
          (!singles && vx != volumes(ys)))
        return 0;
      std::set<SmallVector<const void *>> wx, wy;
      for (auto x : xs)
        wx.insert(where(x));
      for (auto y : ys)
        wy.insert(where(y));
      if (wx != wy)
        return 0;
      auto buffers = [&](auto &ops) {
        std::set<void *> set;
        for (auto op : ops)
          set.insert(bufferOf(op.getMemref()).getAsOpaquePointer());
        return set;
      };
      auto bx = buffers(xs);
      bool streams = bx.size() > 1 && bx == buffers(ys);
      int order = 0;
      for (auto x : xs)
        for (auto y : ys) {
          int o = loopsOrder(x, y, streams);
          if (!o || (order && o != order))
            return 0;
          order = o;
        }
      return order;
    };
    // The order of one side's loops as sideOrder gives it, or 2 if the side
    // is missing for a channel and at the launch for the other, if it has
    // it: a loop that cannot run for this function's sizes may have had its
    // launch-side ops folded away, its puts or its gets. Then only the other
    // side is compared.
    auto sideOrFolded = [&](auto &xs, auto &ys) {
      if (xs.empty() || ys.empty()) {
        auto atLaunch = [&](auto op) {
          return space(op) == air::MemorySpace::L3;
        };
        return llvm::all_of(xs.empty() ? ys : xs, atLaunch) ? 2 : 0;
      }
      return sideOrder(xs, ys);
    };
    int getOrder = sideOrFolded(aGets, bGets);
    int putOrder = sideOrFolded(aPuts, bPuts);
    if (!getOrder || !putOrder || (getOrder == 2 && putOrder == 2) ||
        (getOrder != 2 && putOrder != 2 && getOrder != putOrder))
      return false;
    // Gets into core memory must go through the same rotation of buffers.
    if (!aGets.empty() && space(aGets.front()) == air::MemorySpace::L1)
      return rotationOf(aGets) == rotationOf(bGets);
    return true;
  }

  // Whether a and b sit in the two arms of one scf.if or affine.if.
  static bool inOppositeArms(Operation *a, Operation *b) {
    for (Operation *p = a->getParentOp(); p; p = p->getParentOp()) {
      if (!isa<scf::IfOp, affine::AffineIfOp>(p) || !p->isAncestor(b))
        continue;
      Region *ra = a->getParentRegion(), *rb = b->getParentRegion();
      while (ra->getParentOp() != p)
        ra = ra->getParentOp()->getParentRegion();
      while (rb->getParentOp() != p)
        rb = rb->getParentOp()->getParentRegion();
      return ra != rb;
    }
    return false;
  }

  // Whether some core takes transfers of both, and every core takes each of
  // `first`'s before each of `second`'s, in program order (the two under
  // affine.if guards only, in one block of the core). Transfers of different
  // herds (a channel shared by several functions) are not compared.
  bool coreTakesFirst(air::ChannelOp first, air::ChannelOp second) {
    auto coreOps = [&](air::ChannelOp c) {
      SmallVector<Operation *> out;
      for (auto p : getChannelPutOpThroughSymbol(c))
        if (p->getParentOfType<air::HerdOp>())
          out.push_back(p);
      for (auto g : getChannelGetOpThroughSymbol(c))
        if (g->getParentOfType<air::HerdOp>())
          out.push_back(g);
      return out;
    };
    bool any = false;
    for (Operation *x : coreOps(first))
      for (Operation *y : coreOps(second)) {
        if (isa<air::ChannelPutOp>(x) != isa<air::ChannelPutOp>(y) ||
            x->getParentOfType<air::HerdOp>() !=
                y->getParentOfType<air::HerdOp>())
          continue;
        if (programOrderOnOneCore(x, y) != 1)
          return false;
        any = true;
      }
    return any;
  }

  // When a and b are in one herd with only affine.if ops between them and
  // the block that holds both, a core that runs both runs them in program
  // order: 1 if a comes first, -1 if b does. 0 otherwise. With
  // `bInLoops`, b may also sit in scf.for loops below that block, and a must
  // come first: each time the core runs the block, it runs a once and then
  // all of b's runs. 1 if so, 0 otherwise.
  static int programOrderOnOneCore(Operation *a, Operation *b,
                                   bool bInLoops = false) {
    auto herd = a->getParentOfType<air::HerdOp>();
    if (!herd || herd != b->getParentOfType<air::HerdOp>())
      return 0;
    Region *common = a->getParentRegion();
    while (common && !common->isAncestor(b->getParentRegion()))
      common = common->getParentOp()->getParentRegion();
    if (!common || !herd.getBody().isAncestor(common))
      return 0;
    for (Operation *op : {a, b}) {
      Operation *anchor = common->findAncestorOpInRegion(*op);
      for (Operation *p = op; p != anchor;) {
        p = p->getParentOp();
        if (!isa<affine::AffineIfOp>(p) &&
            !(bInLoops && op == b && isa<scf::ForOp>(p)))
          return 0;
      }
    }
    Operation *aAnchor = common->findAncestorOpInRegion(*a);
    Operation *bAnchor = common->findAncestorOpInRegion(*b);
    if (aAnchor == bAnchor)
      return 0;
    if (aAnchor->isBeforeInBlock(bAnchor))
      return 1;
    return bInLoops ? 0 : -1;
  }

  // For each merge destination, the last op cloned after it by a merge.
  llvm::DenseMap<Operation *, Operation *> lastMergedAfter;
  // The channels a merge moved another channel's transfers next to.
  llvm::SmallPtrSet<Operation *, 8> receivedMoves;
  // Ops cloned next to a merge destination.
  llvm::DenseSet<Operation *> mergedClones;
  // For each op a merge moved, the air.wait_all left in its place, mapped to
  // the token of its clone: an op merged later that waited for the moved op
  // waits for the clone.
  llvm::DenseMap<Value, Value> movedTokens;
  // The tokens of the ops a dry run found it would move. Those ops are moved
  // before any later op that waits for them, which then waits for the clone.
  llvm::DenseSet<Value> dryMovedTokens;
  // Merges into a loop bound accepted so far, by in-loop op and bound
  // (1: lower, 0: upper), not yet applied.
  DenseMap<std::pair<Operation *, unsigned>, int64_t> pendingSteps;
  // The outermost scf.for around b that a's nest has no counterpart for, if
  // b sits deeper than a; b itself otherwise. Such loops run b several times
  // for each run of a, and move with it. Null if they hold another channel
  // op or are not all scf.for.
  Operation *opToMergeWith(Operation *a, Operation *b) {
    auto aNest = getParentLoopNest(a);
    auto bNest = getParentLoopNest(b);
    if (bNest.size() <= aNest.size())
      return b;
    Operation *stem = bNest[bNest.size() - aNest.size() - 1]->getParentOp();
    for (unsigned i = 0; i < bNest.size() - aNest.size(); i++)
      if (!isa<scf::ForOp>(bNest[i]->getParentOp()))
        return nullptr;
    bool alone = true;
    stem->walk([&](air::ChannelInterface c) {
      if (c.getOperation() != b)
        alone = false;
    });
    return alone ? stem : nullptr;
  }
  // Maps what `loop`, the loops around b that a's nest has no counterpart
  // for, uses from b's nest into a's, for a clone of it after a: pure
  // producers are cloned, and an air.wait_all that does not dominate a is
  // rebuilt from its mapped tokens. Fails on anything else, such as a token
  // the clone would no longer wait for.
  bool remapLoopIntoNestOf(RewriterBase &rewriter, IRMapping &remap,
                           Operation *a, Operation *loop, bool dryRun) {
    // The loop's one result, its token, is what the merge replaces.
    if (loop->getNumResults() != 1 ||
        !isa<air::AsyncTokenType>(loop->getResult(0).getType()))
      return false;
    DominanceInfo dom(a->getParentOfType<func::FuncOp>());
    std::function<bool(Value)> mapValue = [&](Value v) -> bool {
      if (remap.contains(v) || dom.properlyDominates(v, a))
        return true;
      if (Value moved = movedTokens.lookup(v)) {
        remap.map(v, moved);
        return true;
      }
      if (dryRun && dryMovedTokens.contains(v))
        return true;
      Operation *def = v.getDefiningOp();
      if (!def || def->getNumRegions())
        return false;
      if (auto wa = dyn_cast<air::WaitAllOp>(def)) {
        SmallVector<Value> deps;
        for (Value d : wa.getAsyncDependencies()) {
          if (!mapValue(d))
            return false;
          deps.push_back(remap.lookupOrDefault(d));
        }
        if (!dryRun)
          remap.map(v, air::WaitAllOp::create(
                           rewriter, wa.getLoc(),
                           air::AsyncTokenType::get(wa.getContext()), deps)
                           .getAsyncToken());
        return true;
      }
      if (isa<air::AsyncTokenType>(v.getType()) || !air::isEffectFree(def))
        return false;
      for (Value operand : def->getOperands())
        if (!mapValue(operand))
          return false;
      if (!dryRun)
        rewriter.clone(*def, remap);
      return true;
    };
    SetVector<Value> used(loop->getOperands().begin(),
                          loop->getOperands().end());
    for (Region &r : loop->getRegions())
      getUsedValuesDefinedAbove(r, used);
    return llvm::all_of(used, mapValue);
  }
  // Whether cloning host transfer `b` next to host transfer `a` moves it past
  // a transfer of another channel, in a launch whose host issues its
  // transfers in program order (air.preserve_shim_dma_order). A core can need
  // the one passed first: the drain of a loop it runs before the loop `b`
  // feeds. The host then waits for `b`'s feed to finish before it issues that
  // drain, which the core waits for before it takes the feed. The transfers
  // passed are those between the two in the launch's program order, in the
  // nests holding them too (a drain after `a` in its loop).
  static bool movesPastOrderedHostTransfer(air::ChannelInterface a,
                                           air::ChannelInterface b) {
    if (a->getParentOfType<air::HerdOp>() || b->getParentOfType<air::HerdOp>())
      return false;
    auto launch = a->getParentOfType<air::LaunchOp>();
    if (!launch || !launch->hasAttr(air::attrs::PreserveShimDmaOrder) ||
        launch != b->getParentOfType<air::LaunchOp>())
      return false;
    SmallVector<air::ChannelInterface> order;
    launch.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<air::HerdOp>(op))
        return WalkResult::skip();
      if (auto c = dyn_cast<air::ChannelInterface>(op))
        order.push_back(c);
      return WalkResult::advance();
    });
    auto ia = llvm::find(order, a), ib = llvm::find(order, b);
    if (ia == order.end() || ib == order.end())
      return false;
    if (ib < ia)
      std::swap(ia, ib);
    StringRef aName = a.getChanName(), bName = b.getChanName();
    return std::any_of(ia + 1, ib, [&](air::ChannelInterface c) {
      return c.getChanName() != aName && c.getChanName() != bName;
    });
  }

  // Whether merging channels `a` and `b` by moving transfers (as a projection
  // on a core's steps does, its host end rebuilt in one place) could move a
  // host transfer of one past another channel's: see
  // movesPastOrderedHostTransfer.
  bool crossesOrderedHostTransfers(air::ChannelOp a, air::ChannelOp b) {
    SmallVector<air::ChannelInterface> as, bs;
    auto host = [&](air::ChannelOp c, SmallVector<air::ChannelInterface> &out) {
      for (auto p : getChannelPutOpThroughSymbol(c))
        if (!p->getParentOfType<air::HerdOp>())
          out.push_back(p);
      for (auto g : getChannelGetOpThroughSymbol(c))
        if (!g->getParentOfType<air::HerdOp>())
          out.push_back(g);
    };
    host(a, as);
    host(b, bs);
    for (auto x : as)
      for (auto y : bs)
        if (movesPastOrderedHostTransfer(x, y))
          return true;
    return false;
  }

  // With `dryRun`, only reports whether the merge is possible.
  bool mergeChannelOps(RewriterBase &rewriter, air::ChannelInterface a,
                       air::ChannelInterface b, bool dryRun = false) {
    // fuse a and b under the same loop nest, if a and b are under different
    // loop nests. In one block, b only moves if it comes before a.
    if (a->getParentRegion() == b->getParentRegion() &&
        (a->getBlock() != b->getBlock() || !b->isBeforeInBlock(a)))
      return true;
    if (movesPastOrderedHostTransfer(a, b))
      return false;
    // b, or the loops around b that a's nest has no counterpart for, is
    // cloned next to a.
    Operation *bOp = opToMergeWith(a, b);
    if (!bOp)
      return false;
    Operation *bNestOp = bOp == b.getOperation() ? bOp : bOp->getParentOp();
    auto aNest = getParentLoopNest(a);
    auto bNest = getParentLoopNest(bNestOp);
    if (bOp != b.getOperation() && aNest.size() != bNest.size())
      return false;
    for (auto [aBlk, bBlk] : llvm::zip(aNest, bNest))
      if (bOp != b.getOperation() &&
          aBlk->getNumArguments() != bBlk->getNumArguments())
        return false;
    if (!loopArgsAlike(a, bNestOp))
      return false;
    IRMapping remap;
    remapAllParentLoopArgs(remap, a, bNestOp);
    OpBuilder::InsertionGuard guard(rewriter);
    // Insert after a and after any op that earlier merges into a placed
    // after it, so that channels merged into a keep their merge order.
    Operation *anchor = lastMergedAfter.lookup(a);
    rewriter.setInsertionPointAfter(anchor ? anchor : a.getOperation());
    if (bOp == b.getOperation()) {
      // What b uses from a region enclosing both nests is not cloned with
      // it, so it has to be defined before a.
      DominanceInfo dom(a->getParentOfType<func::FuncOp>());
      for (Value operand : b->getOperands()) {
        Operation *def = operand.getDefiningOp();
        if (def && def->getParentRegion()->isAncestor(a->getParentRegion()) &&
            !hoistAllocAbove(operand, a, dom, dryRun))
          return false;
      }
      for (Value dep : air::getAsyncDependenciesFromOp(b))
        if (Value moved = movedTokens.lookup(dep))
          remap.map(dep, moved);
      // The clone of b reads b's operands and those of the effect-free
      // producers cloned with it. Each must be available where the clone
      // goes. This fails when b's nest also computes what b waits for, as on
      // a core running a's loop and then b's: the clone would read a token
      // that is only defined later.
      SetVector<Operation *> slice;
      (void)getBackwardSlice(b.getOperation(), &slice);
      auto available = [&](Value v) {
        Operation *def = v.getDefiningOp();
        return remap.contains(v) || dom.properlyDominates(v, a) ||
               (def && slice.contains(def) && air::isEffectFree(def)) ||
               (dryRun && dryMovedTokens.contains(v));
      };
      // Allocations in a region enclosing a were hoisted above a by
      // hoistAllocAbove; other definitions there are not moved.
      if (!llvm::all_of(b->getOperands(), [&](Value v) {
            Operation *def = v.getDefiningOp();
            return available(v) ||
                   (isAllocExecute(def) &&
                    def->getParentRegion()->isAncestor(a->getParentRegion()));
          }))
        return false;
      for (Operation *op : slice)
        if (air::isEffectFree(op) &&
            !llvm::all_of(op->getOperands(), available))
          return false;
    } else if (!remapLoopIntoNestOf(rewriter, remap, a, bOp, dryRun)) {
      return false;
    }
    // The ops outside b's own loops that wait for b, or for a loop or branch
    // around b that a is not in: after the move they wait for what holds b's
    // clone in their block, which goes where a is. When that comes after them,
    // the move would leave them waiting for nothing: no merge.
    SmallVector<Operation *> waitersOfB;
    for (Operation *p = b.getOperation(); p && !p->isAncestor(a);
         p = p->getParentOp()) {
      if (!isa<air::ChannelInterface, scf::ForOp, scf::ParallelOp,
               affine::AffineIfOp, scf::IfOp>(p))
        break;
      for (Value r : p->getResults())
        if (isa<air::AsyncTokenType>(r.getType()))
          for (Operation *u : r.getUsers())
            if (!p->isAncestor(u) && !bOp->isAncestor(u) &&
                isa<air::AsyncOpInterface, scf::ForOp, scf::ParallelOp>(u))
              waitersOfB.push_back(u);
    }
    for (Operation *u : waitersOfB) {
      Operation *holder = u->getBlock()->findAncestorOpInBlock(*a);
      if (holder && holder != u && !holder->isBeforeInBlock(u))
        return false;
    }
    if (dryRun) {
      if (Value t = air::getAsyncTokenFromOp(bOp))
        dryMovedTokens.insert(t);
      return true;
    }
    // b's loops pass their tokens on as a's do: a loop of a's then starts
    // when b's would have, too (b waited for b's loop's initial tokens, an
    // allocation of b's buffer, say).
    if (bOp == b.getOperation()) {
      DominanceInfo dom(a->getParentOfType<func::FuncOp>());
      auto aNestLoops = getParentLoopNest(a);
      auto bNestLoops = getParentLoopNest(b.getOperation());
      if (aNestLoops.size() == bNestLoops.size())
        for (auto [aBlk, bBlk] : llvm::zip_equal(aNestLoops, bNestLoops)) {
          auto aFor = dyn_cast_if_present<scf::ForOp>(aBlk->getParentOp());
          auto bFor = dyn_cast_if_present<scf::ForOp>(bBlk->getParentOp());
          if (!aFor || !bFor || aFor == bFor ||
              aFor.getInitArgs().size() != bFor.getInitArgs().size())
            continue;
          for (auto [ai, bi] :
               llvm::zip_equal(aFor.getInitArgsMutable(), bFor.getInitArgs())) {
            Value av = ai.get();
            if (!isa<air::AsyncTokenType>(av.getType()) ||
                !isa<air::AsyncTokenType>(bi.getType()) || av == bi)
              continue;
            // b's token, or what it waits for when it is a wait_all made
            // after a's loop.
            SmallVector<Value> bTokens{bi};
            if (!dom.properlyDominates(bi, aFor)) {
              auto wa = bi.getDefiningOp<air::WaitAllOp>();
              if (!wa)
                continue;
              bTokens.assign(wa.getAsyncDependencies().begin(),
                             wa.getAsyncDependencies().end());
              if (!llvm::all_of(bTokens, [&](Value t) {
                    return dom.properlyDominates(t, aFor);
                  }))
                continue;
            }
            SmallVector<Value> both{av};
            llvm::append_range(both, bTokens);
            OpBuilder::InsertionGuard g(rewriter);
            rewriter.setInsertionPoint(aFor);
            ai.set(air::WaitAllOp::create(rewriter, aFor.getLoc(), av.getType(),
                                          both)
                       .getAsyncToken());
          }
        }
    }
    Operation *newB = bOp == b.getOperation()
                          ? air::cloneOpAndOperands(rewriter, remap, b)
                          : rewriter.clone(*bOp, remap);
    lastMergedAfter[a] = newB;
    newB->walk([&](air::ChannelInterface c) { mergedClones.insert(c); });
    Value aToken = air::getAsyncTokenFromOp(a);
    Value newToken = air::getAsyncTokenFromOp(newB);
    if (aToken && newToken) {
      auto newWaitAll = air::WaitAllOp::create(
          rewriter, a->getLoc(), air::AsyncTokenType::get(a->getContext()),
          SmallVector<Value>{aToken, newToken});
      // Only what comes after the wait_all waits for both; the ops made
      // between a and it, the clone among them, keep a's token.
      DominanceInfo after(a->getParentOfType<func::FuncOp>());
      aToken.replaceUsesWithIf(newWaitAll.getAsyncToken(), [&](OpOperand &u) {
        return u.getOwner() != newWaitAll &&
               after.properlyDominates(newWaitAll.getOperation(), u.getOwner());
      });
    }
    // Erase b, or its loops.
    if (air::isAsyncOp(bOp)) {
      IRMapping waitAllRemap;
      rewriter.setInsertionPoint(bOp);
      auto waitAll =
          air::replaceAsyncOpWithWaitAll(rewriter, waitAllRemap, bOp);
      air::getAsyncTokenFromOp(bOp).replaceAllUsesWith(waitAll.getAsyncToken());
      if (newToken)
        movedTokens[waitAll.getAsyncToken()] = newToken;
    }
    rewriter.eraseOp(bOp);
    for (Operation *u : waitersOfB) {
      Operation *holder = u->getBlock()->findAncestorOpInBlock(*newB);
      if (!holder || holder == u || !holder->isBeforeInBlock(u))
        continue;
      if (Value t = air::getAsyncTokenFromOp(holder))
        air::addAsyncDependencyIfNew(u, t);
    }
    return true;
  }

  // Fuse parent region nests to both a and b, interleaving pairs of
  // air::ChannelInterface ops, originating from a and b loop nests
  // respectively, into the fused loop nest.
  // With `dryRun`, only reports whether every pair can be merged.
  bool fuseParentRegionNestByIneterleaving(RewriterBase &rewriter, Operation *a,
                                           Operation *b, bool dryRun = false) {
    // A core already runs them one after the other; the renamed channel
    // takes them in that order. Moving b next to a would make the core wait
    // for b's data before the work between them. The producer side is merged
    // a first, so this holds only when the core takes a first too.
    if (programOrderOnOneCore(a, b) == 1)
      return true;
    if (programOrderOnOneCore(a, b, /*bInLoops=*/true) == 1) {
      Region *herdBody = &a->getParentOfType<air::HerdOp>().getRegion();
      return sameGuardsBelow(a, herdBody, b, herdBody);
    }
    // b already runs after a in a's block, inside loops of its own: the
    // channel takes a's transfer and then b's, in that order, as they are.
    if (Operation *bAnchor = a->getParentRegion()->findAncestorOpInRegion(*b))
      if (bAnchor != a && bAnchor != b &&
          bAnchor->getBlock() == a->getBlock() && a->isBeforeInBlock(bAnchor))
        return true;
    // b (or the loop around it) is already in a's block but before a,
    // typically because an earlier merge placed it there. The other ends of
    // the merged channel handle a's transfer first, so b is merged after a
    // here too.
    if (Operation *bAnchor = a->getParentRegion()->findAncestorOpInRegion(*b))
      if (bAnchor != a && bAnchor->getBlock() == a->getBlock() &&
          bAnchor->isBeforeInBlock(a))
        return mergeChannelOps(rewriter, cast<air::ChannelInterface>(a),
                               cast<air::ChannelInterface>(b), dryRun);
    // b in loops a has no counterpart for would need moving after a.
    bool bDeeper = getParentLoopNest(b).size() > getParentLoopNest(a).size();
    if (!a->getParentOfType<LoopLikeOpInterface>())
      return !bDeeper;
    if (!b->getParentOfType<LoopLikeOpInterface>())
      return true;
    Region *aRegion = a->getParentRegion();
    Region *bRegion = b->getParentRegion();
    while (!aRegion->getParentOp()->getParentRegion()->isAncestor(
        b->getParentRegion()))
      aRegion = aRegion->getParentOp()->getParentRegion();
    while (!bRegion->getParentOp()->getParentRegion()->isAncestor(
        a->getParentRegion()))
      bRegion = bRegion->getParentOp()->getParentRegion();
    SmallVector<air::ChannelInterface> aChanOps, bChanOps;
    // Skip ops that earlier merges cloned into either nest. They belong to
    // other channels, so pairing them would misalign the ops of a and b.
    aRegion->walk([&](air::ChannelInterface chanOp) {
      if (!mergedClones.contains(chanOp))
        aChanOps.push_back(chanOp);
    });
    bRegion->walk([&](air::ChannelInterface chanOp) {
      if (!mergedClones.contains(chanOp))
        bChanOps.push_back(chanOp);
    });
    // Nests whose transfers do not pair up merge their channels as they are.
    // b in loops a has no counterpart for would then run in a loop of its
    // own, which would interleave with a's, so it does not merge.
    if (aChanOps.size() != bChanOps.size())
      return getParentLoopNest(b).size() <= getParentLoopNest(a).size();
    for (auto [aOtherOp, bOtherOp] : llvm::zip_equal(aChanOps, bChanOps))
      if (!sameGuardsBelow(aOtherOp, aRegion, bOtherOp, bRegion))
        return false;
    for (auto [aOtherOp, bOtherOp] : llvm::zip_equal(aChanOps, bChanOps))
      if (!mergeChannelOps(rewriter, aOtherOp, bOtherOp, dryRun))
        return false;
    return true;
  }
  // Whether `a` and `b` sit under affine.if guards, up to `aRoot` and `bRoot`,
  // that pick the same cores, each in the same branch. Every pair of channel
  // ops in two fused nests moves b's op next to a's, under a's guards.
  static bool sameGuardsBelow(Operation *a, Region *aRoot, Operation *b,
                              Region *bRoot) {
    auto guards = [](Operation *op, Region *root) {
      SmallVector<std::pair<affine::AffineIfOp, bool>> out;
      for (Region *r = op->getParentRegion(); r && r != root;
           r = r->getParentRegion())
        if (auto ifOp = dyn_cast<affine::AffineIfOp>(r->getParentOp()))
          out.push_back({ifOp, r == &ifOp.getThenRegion()});
      return out;
    };
    auto aGuards = guards(a, aRoot);
    auto bGuards = guards(b, bRoot);
    if (aGuards.size() != bGuards.size())
      return false;
    return llvm::all_of(llvm::zip_equal(aGuards, bGuards), [](auto pair) {
      auto [x, y] = pair;
      return x.second == y.second && guardSameCores(x.first, y.first);
    });
  }
  // The loop that one of `a` and `b` is in and the other is just outside.
  scf::ForOp mismatchLoop(Operation *a, Operation *b) {
    scf::ForOp loop =
        findMismatchControlLoop(getParentLoopNest(a), getParentLoopNest(b));
    if (!loop)
      loop =
          findMismatchControlLoop(getParentLoopNest(b), getParentLoopNest(a));
    return loop;
  }

  // Erases `b` and gives the loop around `a` one more iteration to do b's
  // transfer.
  void mergeChannelOpsTemporally(air::ChannelInterface a,
                                 air::ChannelInterface b,
                                 std::string mergeByLBOrUB) {
    scf::ForOp mismatchScfFor = mismatchLoop(a, b);
    if (!mismatchScfFor)
      return;

    // The bound is not changed here: the loop is marked and `a` counts the
    // merged iterations. The bounds are updated at the end of the pass.
    OpBuilder builder(mismatchScfFor);
    auto step = getConstantIntValue(mismatchScfFor.getStep());
    if (!step) {
      mismatchScfFor->emitOpError("non-constant loop step, NYI.");
      return;
    }
    if (mergeByLBOrUB != "LB" && mergeByLBOrUB != "UB") {
      mismatchScfFor->emitOpError("invalid mergeByLBOrUB flag.");
      return;
    }
    bool lb = mergeByLBOrUB == "LB";
    StringRef count = lb ? kLBSteps : kUBSteps;
    int64_t n = 1;
    if (auto c = a->getAttrOfType<IntegerAttr>(count))
      n += c.getInt();
    if (lb &&
        *getConstantIntValue(mismatchScfFor.getLowerBound()) - n * *step < 0) {
      mismatchScfFor->emitOpError("non-positive loop lower bound, NYI.");
      return;
    }
    a->setAttr(count, builder.getI64IntegerAttr(n));
    mismatchScfFor->setAttr(lb ? kExtendLB : kExtendUB, builder.getUnitAttr());
    // Erase b.
    if (air::isAsyncOp(b)) {
      IRMapping remap;
      builder.setInsertionPoint(b);
      auto waitAll = air::replaceAsyncOpWithWaitAll(builder, remap, b);
      air::getAsyncTokenFromOp(b).replaceAllUsesWith(waitAll.getAsyncToken());
    }
    b->erase();
  }

  // Renamed into one channel, `later`'s transfers must follow `first`'s on
  // each end in the IR, not only in program order: the passes after this one
  // keep only the order tokens give. On each end outside the cores (a core's
  // order is its program's), each of `later`'s transfers waits for the last
  // of `first`'s before it -- the ops holding them in their common block --
  // unless a token path already orders the two.
  void orderConcatenation(air::ChannelOp first, air::ChannelOp later) {
    auto dependsOn = [](Operation *op, Operation *on) {
      SmallVector<Operation *> work{op};
      llvm::SmallPtrSet<Operation *, 16> seen;
      while (!work.empty()) {
        Operation *x = work.pop_back_val();
        if (!seen.insert(x).second)
          continue;
        for (Value v : air::getAsyncDependenciesFromOp(x))
          if (Operation *d = v.getDefiningOp()) {
            if (d == on)
              return true;
            if (d->getBlock() == on->getBlock())
              work.push_back(d);
          }
      }
      return false;
    };
    auto ends = [&](air::ChannelOp c, bool puts) {
      SmallVector<Operation *> out;
      if (puts) {
        for (auto p : getChannelPutOpThroughSymbol(c))
          if (!p->getParentOfType<air::HerdOp>())
            out.push_back(p);
      } else {
        for (auto g : getChannelGetOpThroughSymbol(c))
          if (!g->getParentOfType<air::HerdOp>())
            out.push_back(g);
      }
      return out;
    };
    for (bool puts : {true, false})
      for (Operation *y : ends(later, puts)) {
        Operation *ay = nullptr, *last = nullptr;
        for (Operation *x : ends(first, puts)) {
          Region *common = x->getParentRegion();
          while (common && !common->isAncestor(y->getParentRegion()))
            common = common->getParentOp()
                         ? common->getParentOp()->getParentRegion()
                         : nullptr;
          if (!common)
            continue;
          Operation *ax = common->findAncestorOpInRegion(*x);
          Operation *a = common->findAncestorOpInRegion(*y);
          if (!ax || !a || ax == a || ax->getBlock() != a->getBlock() ||
              !ax->isBeforeInBlock(a))
            continue;
          if (ay && ay != a)
            continue;
          ay = a;
          if (!last || last->isBeforeInBlock(ax))
            last = ax;
        }
        if (!ay || !last || !air::getAsyncTokenFromOp(last) ||
            !air::isAsyncOp(ay) || dependsOn(ay, last))
          continue;
        air::addAsyncDependencyIfNew(ay, air::getAsyncTokenFromOp(last));
        // (an order canonicalization keeps for a loop: see air.channel_order)
        if (isa<scf::ForOp>(ay))
          ay->setAttr("air.channel_order", UnitAttr::get(ay->getContext()));
      }
    invalidateChannelIndex();
  }

  // 1 when every transfer of chan_a comes before every transfer of chan_b
  // in program order on each end (their ancestors in the nearest common
  // block, a's first), -1 the other way round, 0 otherwise.
  int channelOrder(air::ChannelOp chan_a, air::ChannelOp chan_b) {
    auto ops = [&](air::ChannelOp c) {
      SmallVector<Operation *> out;
      for (auto p : getChannelPutOpThroughSymbol(c))
        out.push_back(p);
      for (auto g : getChannelGetOpThroughSymbol(c))
        out.push_back(g);
      return out;
    };
    auto before = [](Operation *x, Operation *y) -> int {
      Region *common = x->getParentRegion();
      while (common && !common->isAncestor(y->getParentRegion()))
        common = common->getParentOp()
                     ? common->getParentOp()->getParentRegion()
                     : nullptr;
      if (!common)
        return 0;
      Operation *ax = common->findAncestorOpInRegion(*x);
      Operation *ay = common->findAncestorOpInRegion(*y);
      if (!ax || !ay || ax == ay || ax->getBlock() != ay->getBlock())
        return 0;
      // (in one loop's body, the two alternate trip by trip: not one
      // before the other)
      for (Operation *p = common->getParentOp();
           p &&
           !isa<air::HerdOp, air::SegmentOp, air::LaunchOp, func::FuncOp>(p);
           p = p->getParentOp())
        if (isa<LoopLikeOpInterface>(p))
          return 0;
      return ax->isBeforeInBlock(ay) ? 1 : -1;
    };
    // Pairs on one end only: a put against the other's puts, a get against
    // the other's gets (a put and a get of different ends are not ordered by
    // program order).
    int order = 0;
    auto aOps = ops(chan_a), bOps = ops(chan_b);
    for (Operation *x : aOps)
      for (Operation *y : bOps) {
        if (isa<air::ChannelPutOp>(x) != isa<air::ChannelPutOp>(y))
          continue;
        int o = before(x, y);
        if (o == 0 || (order != 0 && o != order))
          return 0;
        order = o;
      }
    return order;
  }

  // Whether some core-side (in-herd) transfers of chan_a and chan_b sit in
  // different loops, neither inside the other -- loops a core runs one after
  // the other -- that move one buffer or do work besides moving data (a
  // row's passes, each using its blocks before the next arrive): moving one
  // loop's transfers into the other's would land its data before its loop
  // runs.
  // Whether a core's transfers of the two fill one L1 buffer.
  bool fillOneL1Buffer(air::ChannelOp chan_a, air::ChannelOp chan_b) {
    auto coreGets = [&](air::ChannelOp c) {
      SmallVector<Value> out;
      for (auto g : getChannelGetOpThroughSymbol(c))
        if (g->getParentOfType<air::HerdOp>())
          out.push_back(air::resolveBufferRoot(g.getMemref()));
      return out;
    };
    SmallVector<Value> a = coreGets(chan_a);
    return llvm::any_of(coreGets(chan_b),
                        [&](Value b) { return llvm::is_contained(a, b); });
  }

  // Whether a core takes a transfer of another channel between its first and
  // its last transfer of the two, in program order.
  bool othersBetweenOnCore(air::ChannelOp chan_a, air::ChannelOp chan_b) {
    llvm::SmallPtrSet<Operation *, 8> herds;
    for (air::ChannelOp c : {chan_a, chan_b})
      for (auto g : getChannelGetOpThroughSymbol(c))
        if (auto herd = g->getParentOfType<air::HerdOp>())
          herds.insert(herd);
    for (Operation *herd : herds) {
      SmallVector<std::pair<air::ChannelGetOp, bool>> gets;
      herd->walk([&](air::ChannelGetOp g) {
        StringRef name = g.getChanName();
        gets.push_back(
            {g, name == chan_a.getSymName() || name == chan_b.getSymName()});
      });
      auto first = llvm::find_if(gets, [](auto &e) { return e.second; });
      auto last =
          llvm::find_if(llvm::reverse(gets), [](auto &e) { return e.second; });
      if (first == gets.end())
        continue;
      if (std::any_of(first, last.base(), [](auto &e) { return !e.second; }))
        return true;
    }
    return false;
  }

  // Whether the channel's transfers outside cores sit in scf.for nests only,
  // up to their segment (or launch).
  bool farEndInForNests(air::ChannelOp chan) {
    auto inFors = [](Operation *op) {
      for (Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
        if (isa<air::SegmentOp, air::LaunchOp, func::FuncOp>(p))
          return true;
        if (!isa<scf::ForOp>(p))
          return false;
      }
      return true;
    };
    for (auto put : getChannelPutOpThroughSymbol(chan))
      if (!put->getParentOfType<air::HerdOp>() && !inFors(put))
        return false;
    for (auto get : getChannelGetOpThroughSymbol(chan))
      if (!get->getParentOfType<air::HerdOp>() && !inFors(get))
        return false;
    return true;
  }

  bool inSiblingCoreLoops(air::ChannelOp chan_a, air::ChannelOp chan_b) {
    auto mover = [](scf::ForOp loop) {
      bool only = true;
      loop->walk([&](Operation *o) {
        if (!isa<air::ChannelInterface, air::MemcpyInterface, scf::ForOp,
                 scf::YieldOp, air::WaitAllOp>(o) &&
            !air::isPure(o))
          only = false;
      });
      return only;
    };
    auto coreOps = [&](air::ChannelOp c) {
      SmallVector<air::ChannelInterface> out;
      for (auto p : getChannelPutOpThroughSymbol(c))
        if (p->getParentOfType<air::HerdOp>())
          out.push_back(p);
      for (auto g : getChannelGetOpThroughSymbol(c))
        if (g->getParentOfType<air::HerdOp>())
          out.push_back(g);
      return out;
    };
    // Loops one after the other are one core's: every core end of the two
    // must be in one herd (two herds' loops are other cores' routes, which
    // their textual order does not sequence).
    llvm::SmallPtrSet<Operation *, 2> herds;
    for (air::ChannelOp c : {chan_a, chan_b})
      for (air::ChannelInterface x : coreOps(c))
        herds.insert(x->getParentOfType<air::HerdOp>());
    if (herds.size() != 1)
      return false;
    // The two are interleaved, not each a loop's of their own, when every
    // core loop holding a transfer of either holds transfers of both, in the
    // same order in each (a causal attention's K and then V blocks, in each
    // of two loops one after the other). A loop holding only one of them, or
    // the two in another order than the other loops, is left to the checks
    // below.
    {
      llvm::SmallPtrSet<Operation *, 8> aOps, bOps;
      llvm::SetVector<Operation *> loops;
      bool outsideLoops = false;
      for (auto [chan, set] :
           {std::make_pair(chan_a, &aOps), std::make_pair(chan_b, &bOps)})
        for (air::ChannelInterface x : coreOps(chan)) {
          set->insert(x);
          if (auto l = x->getParentOfType<scf::ForOp>())
            loops.insert(l);
          else
            outsideLoops = true;
        }
      std::optional<std::string> order;
      bool sameOrder = !outsideLoops && !loops.empty();
      for (Operation *l : loops) {
        std::string seq;
        l->walk([&](Operation *o) {
          if (o->getParentOfType<scf::ForOp>() != l)
            return;
          if (aOps.contains(o))
            seq += 'a';
          else if (bOps.contains(o))
            seq += 'b';
        });
        if (seq.find('a') == std::string::npos ||
            seq.find('b') == std::string::npos || (order && *order != seq)) {
          sameOrder = false;
          break;
        }
        order = seq;
      }
      if (sameOrder)
        return false;
    }
    for (air::ChannelInterface x : coreOps(chan_a))
      for (air::ChannelInterface y : coreOps(chan_b)) {
        auto lx = x->getParentOfType<scf::ForOp>();
        auto ly = y->getParentOfType<scf::ForOp>();
        // A lone transfer of a buffer and another of the same buffer, lone
        // or a loop's, one after the other in the herd's body (a block's
        // output stored once, then each trip's of the next loop): phases of
        // one buffer too.
        if ((!lx || !ly) && x.getMemref() == y.getMemref()) {
          Block *body = &x->getParentOfType<air::HerdOp>().getBody().front();
          Operation *px = body->findAncestorOpInBlock(*x);
          Operation *py = body->findAncestorOpInBlock(*y);
          if (px && py && px != py)
            return true;
        }
        if (!lx || !ly || lx == ly)
          continue;
        if (lx->isAncestor(ly) || ly->isAncestor(lx))
          continue;
        if (x.getMemref() == y.getMemref() || !mover(lx) || !mover(ly))
          return true;
      }
    return false;
  }

  // Whether every transfer of b sits in another arm of an scf.if or
  // scf.index_switch than every transfer of a, on both ends: only one of the
  // two runs, so one channel carries whichever does, by renaming alone -- how
  // a herd's cores serve one class of waves or another, chosen by the arm.
  // Alike when the arms move the same data the same way; Unlike arms are not
  // merged at all (time multiplexing would move transfers across arms).
  enum class ArmsRelation { None, Alike, Unlike };
  ArmsRelation armsRelation(air::ChannelOp chan_a, air::ChannelOp chan_b) {
    // Only arms within one segment: separate segments (several launches of
    // a device, one per arm of a dispatch switch) are separate programs.
    auto exclusive = [](Operation *a, Operation *b) {
      auto seg = a->getParentOfType<air::SegmentOp>();
      if (!seg || seg != b->getParentOfType<air::SegmentOp>())
        return false;
      for (Operation *p = a->getParentOp(); p && p != seg;
           p = p->getParentOp()) {
        if (!isa<scf::IfOp, scf::IndexSwitchOp>(p))
          continue;
        Region *ra = nullptr, *rb = nullptr;
        for (Region &r : p->getRegions()) {
          if (r.findAncestorOpInRegion(*a))
            ra = &r;
          if (r.findAncestorOpInRegion(*b))
            rb = &r;
        }
        if (ra && rb && ra != rb)
          return true;
      }
      return false;
    };
    auto aPuts = getChannelPutOpThroughSymbol(chan_a);
    auto bPuts = getChannelPutOpThroughSymbol(chan_b);
    auto aGets = getChannelGetOpThroughSymbol(chan_a);
    auto bGets = getChannelGetOpThroughSymbol(chan_b);
    if (aPuts.empty() || aGets.empty() || bPuts.empty() || bGets.empty())
      return ArmsRelation::None;
    // The merged channel's DMA chains hold both arms' transfers in turn,
    // whichever arm runs: the arms must move the same data the same way. A
    // channel may already carry several of its arm's transfers (merged one
    // at a time), so each transfer of the one with fewer must have an alike
    // transfer in the other; the lock counts check the arms as merged
    // (countOnOnePath).
    auto alike = [](auto &as, auto &bs) {
      auto covered = [](auto &few, auto &many) {
        return llvm::all_of(few, [&](auto x) {
          return llvm::any_of(many, [&](auto y) {
            return air::sameChannelTransfer(x, y, /*sameChannel=*/false);
          });
        });
      };
      return as.size() <= bs.size() ? covered(as, bs) : covered(bs, as);
    };
    for (auto bp : bPuts)
      for (auto ap : aPuts)
        if (!exclusive(ap, bp))
          return ArmsRelation::None;
    for (auto bg : bGets)
      for (auto ag : aGets)
        if (!exclusive(ag, bg))
          return ArmsRelation::None;
    return alike(aPuts, bPuts) && alike(aGets, bGets) ? ArmsRelation::Alike
                                                      : ArmsRelation::Unlike;
  }

  // Whether a core runs its herd's body several times in one dispatch: the
  // herd sits in a loop, or in a launch of several iterations (air-to-aie
  // marks such a core air.reruns). Each of its DMA channels then chains its
  // transfers in one circular BD chain: as many BDs as the period of the
  // transfers it moves in one run of the body.
  static bool herdReruns(air::HerdOp herd) {
    for (Operation *p = herd->getParentOp(); p; p = p->getParentOp()) {
      if (isa<scf::ForOp, affine::AffineForOp, scf::WhileOp>(p))
        return true;
      if (auto launch = dyn_cast<air::LaunchOp>(p))
        if (llvm::any_of(launch.getSizeOperands(), [](Value size) {
              auto n = getConstantIntValue(size);
              return !n || *n > 1;
            }))
          return true;
    }
    return false;
  }

  // The buffers a core's transfers of `chans` fill or send in one run of its
  // herd's body, in order, loops unrolled: the herd, and the sequence. With
  // `pad`, each loop step of theirs moves every buffer they move in loop
  // steps, in the order they first come (projectChannelsOnCoreSteps). None
  // when the transfers are not one herd's whole buffers, sit under anything
  // but constant scf.for loops, or are too many to unroll.
  std::optional<std::pair<air::HerdOp, SmallVector<Value>>>
  runSequence(ArrayRef<air::ChannelOp> chans, bool pad) {
    llvm::SmallPtrSet<Operation *, 8> coreOps;
    air::HerdOp herd;
    for (air::ChannelOp c : chans) {
      SmallVector<air::ChannelInterface> ops;
      for (auto p : getChannelPutOpThroughSymbol(c))
        ops.push_back(p);
      for (auto g : getChannelGetOpThroughSymbol(c))
        ops.push_back(g);
      for (air::ChannelInterface op : ops) {
        auto h = op->getParentOfType<air::HerdOp>();
        if (!h)
          continue;
        if ((herd && h != herd) || !op.getMixedOffsets().empty())
          return std::nullopt;
        herd = h;
        coreOps.insert(op);
      }
    }
    if (!herd)
      return std::nullopt;
    auto rootOf = [](Operation *op) {
      return air::resolveBufferRoot(
          cast<air::ChannelInterface>(op).getMemref());
    };
    constexpr size_t cap = 1 << 16;
    SmallVector<Value> pattern;
    Block &body = herd.getRegion().front();
    if (pad)
      for (Operation &step : body)
        if (isa<scf::ForOp>(step))
          step.walk([&](Operation *op) {
            if (coreOps.contains(op) &&
                !llvm::is_contained(pattern, rootOf(op)))
              pattern.push_back(rootOf(op));
          });
    SmallVector<Value> seq;
    std::function<bool(Block &, bool)> expand = [&](Block &blk,
                                                    bool top) -> bool {
      for (Operation &op : blk) {
        if (coreOps.contains(&op)) {
          seq.push_back(rootOf(&op));
          continue;
        }
        bool holds = false;
        op.walk([&](Operation *o) { holds |= coreOps.contains(o); });
        if (!holds)
          continue;
        auto loop = dyn_cast<scf::ForOp>(op);
        if (!loop)
          return false;
        auto lb = getConstantIntValue(loop.getLowerBound());
        auto ub = getConstantIntValue(loop.getUpperBound());
        auto st = getConstantIntValue(loop.getStep());
        if (!lb || !ub || !st || *st <= 0)
          return false;
        int64_t trips = *ub > *lb ? (*ub - *lb + *st - 1) / *st : 0;
        if (top && pad) {
          // (a padded step: the pattern for each run of its innermost body)
          int64_t runs = 1;
          Operation *inner = nullptr;
          loop.walk([&](Operation *o) {
            if (coreOps.contains(o))
              inner = o->getParentOp();
          });
          for (Operation *p = inner; p && p != loop->getParentOp();
               p = p->getParentOp()) {
            auto l = dyn_cast<scf::ForOp>(p);
            if (!l)
              return false;
            auto a = getConstantIntValue(l.getLowerBound());
            auto b = getConstantIntValue(l.getUpperBound());
            auto c = getConstantIntValue(l.getStep());
            if (!a || !b || !c || *c <= 0)
              return false;
            runs *= *b > *a ? (*b - *a + *c - 1) / *c : 0;
          }
          for (int64_t i = 0; i < runs; i++) {
            seq.append(pattern.begin(), pattern.end());
            if (seq.size() > cap)
              return false;
          }
          continue;
        }
        for (int64_t i = 0; i < trips; i++)
          if (!expand(loop.getRegion().front(), false) || seq.size() > cap)
            return false;
      }
      return true;
    };
    if (!expand(body, true))
      return std::nullopt;
    return std::make_pair(herd, seq);
  }

  // The shortest prefix whose copies make up `seq`: the BDs of a circular
  // chain moving it.
  static size_t chainPeriod(ArrayRef<Value> seq) {
    size_t n = seq.size();
    for (size_t p = 1; p < n; p++) {
      if (n % p)
        continue;
      bool copies = true;
      for (size_t i = p; i < n && copies; i++)
        copies = seq[i] == seq[i - p];
      if (copies)
        return p;
    }
    return n;
  }

  // The op of its herd's body that holds `op`: one of the steps a core runs
  // one after the other (a loop, or a single op). Null outside herds.
  static Operation *coreStep(Operation *op) {
    auto herd = op->getParentOfType<air::HerdOp>();
    return herd ? herd.getRegion().front().findAncestorOpInBlock(*op) : nullptr;
  }

  // Whether the two's transfers on cores are those of one herd, in more than
  // one of its steps.
  bool inSeveralCoreSteps(air::ChannelOp chan_a, air::ChannelOp chan_b) {
    llvm::SmallPtrSet<Operation *, 4> steps, herds;
    auto add = [&](Operation *op) {
      if (Operation *s = coreStep(op)) {
        steps.insert(s);
        herds.insert(s->getParentOp());
      }
    };
    for (air::ChannelOp c : {chan_a, chan_b}) {
      for (auto p : getChannelPutOpThroughSymbol(c))
        add(p);
      for (auto g : getChannelGetOpThroughSymbol(c))
        add(g);
    }
    return herds.size() == 1 && steps.size() > 1;
  }

  static constexpr StringLiteral kCoreStepAttr = "air.core_step";
  // Set by mergeChannelOpsTemporally: kExtendLB / kExtendUB mark a loop whose
  // lower / upper bound takes merged iterations, and kLBSteps / kUBSteps on
  // a channel op count the iterations merged into it.
  static constexpr StringLiteral kExtendLB = "air.extend_lb";
  static constexpr StringLiteral kExtendUB = "air.extend_ub";
  static constexpr StringLiteral kLBSteps = "air.merged_lb_steps";
  static constexpr StringLiteral kUBSteps = "air.merged_ub_steps";

  // Shares one nest among consecutive core-step nests the projection built
  // (projectChannelsOnCoreSteps) that move the same transfers in the same
  // loops, but for the loops' own induction variables: one nest in a loop
  // over them, as many BDs as one step's (a padded core's steps, all reading
  // one pattern). Run once the merging is done, which matches nests to steps
  // one to one. Drops the marks.
  void foldAlikeCoreSteps(func::FuncOp f) {
    // x and y: the same value, equal constants, or the induction variables of
    // loops as deep in their nests.
    auto sameValue = [](Value x, Value y) {
      if (x == y)
        return true;
      auto cx = getConstantIntValue(x), cy = getConstantIntValue(y);
      if (cx && cy)
        return *cx == *cy;
      auto ax = dyn_cast<BlockArgument>(x), ay = dyn_cast<BlockArgument>(y);
      if (!ax || !ay)
        return false;
      auto lx = dyn_cast<scf::ForOp>(ax.getOwner()->getParentOp());
      auto ly = dyn_cast<scf::ForOp>(ay.getOwner()->getParentOp());
      if (!lx || !ly || ax != lx.getInductionVar() ||
          ay != ly.getInductionVar())
        return false;
      int dx = 0, dy = 0;
      for (Operation *p = lx; p && !p->hasAttr(kCoreStepAttr);
           p = p->getParentOp())
        dx++;
      for (Operation *p = ly; p && !p->hasAttr(kCoreStepAttr);
           p = p->getParentOp())
        dy++;
      return dx == dy;
    };
    auto same = [&](ArrayRef<Value> as, ArrayRef<Value> bs) {
      return as.size() == bs.size() &&
             llvm::all_of(llvm::zip_equal(as, bs), [&](auto pair) {
               return sameValue(std::get<0>(pair), std::get<1>(pair));
             });
    };
    // Two nests alike: loops of equal bounds and, in order, transfers of one
    // channel, buffer and padding at alike places.
    auto alike = [&](scf::ForOp a, scf::ForOp b) {
      SmallVector<Operation *> as, bs;
      a->walk<WalkOrder::PreOrder>([&](Operation *o) {
        if (isa<scf::ForOp, air::ChannelInterface>(o))
          as.push_back(o);
      });
      b->walk<WalkOrder::PreOrder>([&](Operation *o) {
        if (isa<scf::ForOp, air::ChannelInterface>(o))
          bs.push_back(o);
      });
      if (as.size() != bs.size())
        return false;
      for (auto [x, y] : llvm::zip_equal(as, bs)) {
        if (x->getName() != y->getName())
          return false;
        if (auto lx = dyn_cast<scf::ForOp>(x)) {
          if (!areEquivalentControlLoops(lx.getBody(),
                                         cast<scf::ForOp>(y).getBody()))
            return false;
          continue;
        }
        auto cx = cast<air::ChannelInterface>(x);
        auto cy = cast<air::ChannelInterface>(y);
        auto split = [](SmallVector<OpFoldResult> fs, SmallVector<Value> &vs,
                        SmallVector<int64_t> &cs) {
          for (OpFoldResult r : fs) {
            if (auto v = dyn_cast<Value>(r)) {
              vs.push_back(v);
              cs.push_back(INT64_MIN);
            } else {
              cs.push_back(*getConstantIntValue(r));
            }
          }
        };
        SmallVector<Value> vx, vy;
        SmallVector<int64_t> sx, sy;
        for (auto fs :
             {cx.getMixedOffsets(), cx.getMixedSizes(), cx.getMixedStrides()})
          split(fs, vx, sx);
        for (auto fs :
             {cy.getMixedOffsets(), cy.getMixedSizes(), cy.getMixedStrides()})
          split(fs, vy, sy);
        if (cx.getChanName() != cy.getChanName() ||
            cx.getMemref() != cy.getMemref() || sx != sy ||
            !same(SmallVector<Value>(cx.getIndices()),
                  SmallVector<Value>(cy.getIndices())) ||
            !same(vx, vy) ||
            x->getAttr("pad_before") != y->getAttr("pad_before") ||
            x->getAttr("pad_after") != y->getAttr("pad_after"))
          return false;
        // (computed in the nests: only from the loops' induction variables)
        for (Value v : vx)
          if (Operation *d = v.getDefiningOp(); d && a->isAncestor(d))
            return false;
      }
      return true;
    };
    SmallVector<SmallVector<scf::ForOp>> runs;
    f.walk([&](Block *blk) {
      SmallVector<scf::ForOp> run;
      for (Operation &op : *blk) {
        auto loop = dyn_cast<scf::ForOp>(op);
        if (loop && loop->hasAttr(kCoreStepAttr)) {
          if (!run.empty() && !alike(run.front(), loop)) {
            if (run.size() > 1)
              runs.push_back(run);
            run.clear();
          }
          run.push_back(loop);
          continue;
        }
        // (a nest's own start)
        if (isa<air::WaitAllOp>(op) &&
            llvm::all_of(op.getUsers(), [](Operation *u) {
              return isa<scf::ForOp>(u) && u->hasAttr(kCoreStepAttr);
            }))
          continue;
        if (run.size() > 1)
          runs.push_back(run);
        run.clear();
      }
      if (run.size() > 1)
        runs.push_back(run);
    });
    IRRewriter rewriter(f.getContext());
    auto tokTy = air::AsyncTokenType::get(f.getContext());
    for (auto &run : runs) {
      llvm::SmallPtrSet<Operation *, 8> inRun;
      for (scf::ForOp l : run)
        inRun.insert(l);
      // (what the first waits for, and the others but for the run's own)
      llvm::SetVector<Value> deps;
      std::function<void(Value)> add = [&](Value v) {
        Operation *d = v.getDefiningOp();
        if (d && inRun.contains(d))
          return;
        if (auto wa = dyn_cast_if_present<air::WaitAllOp>(d);
            wa && llvm::all_of(d->getUsers(), [&](Operation *u) {
              return inRun.contains(u);
            })) {
          for (Value w : wa.getAsyncDependencies())
            add(w);
          return;
        }
        deps.insert(v);
      };
      for (scf::ForOp l : run)
        for (Value v : l.getInitArgs())
          add(v);
      scf::ForOp last = run.back();
      Location loc = last.getLoc();
      rewriter.setInsertionPointAfter(last);
      Value init =
          air::WaitAllOp::create(rewriter, loc, tokTy,
                                 SmallVector<Value>(deps.begin(), deps.end()))
              .getAsyncToken();
      auto over = scf::ForOp::create(
          rewriter, loc, arith::ConstantIndexOp::create(rewriter, loc, 0),
          arith::ConstantIndexOp::create(rewriter, loc, run.size()),
          arith::ConstantIndexOp::create(rewriter, loc, 1),
          SmallVector<Value>{init});
      rewriter.setInsertionPointToStart(over.getBody());
      IRMapping remap;
      remap.map(run.front().getInitArgs()[0], over.getRegionIterArgs()[0]);
      Operation *body = rewriter.clone(*run.front(), remap);
      body->removeAttr(kCoreStepAttr);
      // (ordered after a step before the run: the order is now the new
      // loop's, through its init)
      if (run.front()->hasAttr("air.channel_order"))
        over->setAttr("air.channel_order", rewriter.getUnitAttr());
      scf::YieldOp::create(rewriter, loc, body->getResult(0));
      for (scf::ForOp l : run)
        l.getResult(0).replaceUsesWithIf(over.getResult(0), [&](OpOperand &u) {
          Operation *top = l->getBlock()->findAncestorOpInBlock(*u.getOwner());
          return !top || !inRun.contains(top);
        });
      for (scf::ForOp l : llvm::reverse(run)) {
        SmallVector<Operation *> inits;
        for (Value v : l.getInitArgs())
          if (Operation *d = v.getDefiningOp())
            inits.push_back(d);
        l->dropAllUses();
        rewriter.eraseOp(l);
        for (Operation *d : inits)
          if (d->use_empty() && isa<air::WaitAllOp>(d))
            rewriter.eraseOp(d);
      }
    }
    f.walk([&](scf::ForOp l) { l->removeAttr(kCoreStepAttr); });
  }

  // Merges chan_b into chan_a when a core's transfers of the two sit in
  // several of its steps (loops it runs one after the other), by rebuilding
  // the other end -- a memtile's or a shim's -- as the projection of the
  // core's program: for each of the core's steps moving data of either, in
  // the core's order, one nest of loops like that step's, holding the other
  // end's transfers in the order the core takes them, each nest waiting for
  // the one before. The core's end is left as it is; renaming makes it one
  // channel. Interleaving the two ends pair by pair cannot do this: the
  // core's steps take the two channels' transfers in different mixes, so no
  // pairing of one channel's transfers with the other's is the core's order.
  //
  // Each channel's transfers pair up in program order, the k-th of the
  // core's with the k-th of the other end's, in loops alike, and the other
  // end gives each of the core's steps one nest of its own (as the core
  // takes them on a channel: concatenated or interleaved). Returns false,
  // changing nothing, when that does not hold, or when a nest of the other
  // end does anything besides these transfers.
  bool projectChannelsOnCoreSteps(RewriterBase &rewriter, air::ChannelOp chan_a,
                                  air::ChannelOp chan_b, bool pad = false) {
    if (chan_a.getSize() != chan_b.getSize())
      return false;
    // The scf.for loops around op below `top`, outermost first; false when
    // anything else is between.
    auto forsBelow = [](Operation *op, Block *top,
                        SmallVectorImpl<scf::ForOp> &out) {
      out.clear();
      for (Block *blk = op->getBlock(); blk != top;) {
        auto loop = dyn_cast_if_present<scf::ForOp>(blk->getParentOp());
        if (!loop)
          return false;
        out.insert(out.begin(), loop);
        blk = loop->getBlock();
      }
      return true;
    };
    air::HerdOp herd;
    Block *farBlock = nullptr;
    std::optional<bool> corePuts;
    // Core op -> the other end's op moving its data.
    llvm::DenseMap<Operation *, Operation *> partner;
    // The other end's top-level ops (in farBlock) -> the core step each
    // serves, and core step -> innermost loop on each end.
    llvm::DenseMap<Operation *, Operation *> stepOfFarTop, coreParentOfStep,
        farParentOfFarTop;
    llvm::SmallPtrSet<Operation *, 8> farOps;
    for (air::ChannelOp c : {chan_a, chan_b}) {
      SmallVector<Operation *> core, far;
      for (auto p : getChannelPutOpThroughSymbol(c))
        (coreStep(p) ? core : far).push_back(p);
      for (auto g : getChannelGetOpThroughSymbol(c))
        (coreStep(g) ? core : far).push_back(g);
      if (core.empty() || core.size() != far.size())
        return false;
      for (Operation *op : core) {
        if (!corePuts)
          corePuts = isa<air::ChannelPutOp>(op);
        if (isa<air::ChannelPutOp>(op) != *corePuts)
          return false;
        auto h = op->getParentOfType<air::HerdOp>();
        if (herd && h != herd)
          return false;
        herd = h;
      }
      for (Operation *op : far) {
        if (isa<air::ChannelPutOp>(op) == *corePuts ||
            !currentFunction->isAncestor(op))
          return false;
        Operation *hier = op->getParentOfType<air::HierarchyInterface>();
        if (!hier || isa<air::HerdOp>(hier))
          return false;
        Block *blk = &hier->getRegion(0).front();
        if (farBlock && blk != farBlock)
          return false;
        farBlock = blk;
        farOps.insert(op);
      }
      // This channel's step -> its nest on the other end: one each.
      llvm::DenseMap<Operation *, Operation *> farTopOfStep;
      for (auto [g, p] : llvm::zip_equal(core, far)) {
        SmallVector<scf::ForOp> gLoops, pLoops;
        if (!forsBelow(g, &herd.getRegion().front(), gLoops) ||
            !forsBelow(p, farBlock, pLoops) || gLoops.size() != pLoops.size())
          return false;
        for (auto [gl, pl] : llvm::zip_equal(gLoops, pLoops))
          if (!areEquivalentControlLoops(gl.getBody(), pl.getBody()))
            return false;
        Operation *step = coreStep(g);
        Operation *farTop = farBlock->findAncestorOpInBlock(*p);
        auto [s, sFresh] = stepOfFarTop.try_emplace(farTop, step);
        auto [f, fFresh] = farTopOfStep.try_emplace(step, farTop);
        if (s->second != step || f->second != farTop)
          return false;
        // (a step's transfers in one loop body on each end)
        auto [cp, cpFresh] =
            coreParentOfStep.try_emplace(step, g->getParentOp());
        auto [fp, fpFresh] =
            farParentOfFarTop.try_emplace(farTop, p->getParentOp());
        if (cp->second != g->getParentOp() || fp->second != p->getParentOp())
          return false;
        partner[g] = p;
      }
    }
    // The other end's nests move these transfers and nothing else.
    llvm::SetVector<Operation *> erased;
    for (auto &[farTop, step] : stepOfFarTop) {
      if (farTop->getNumResults() > 1)
        return false;
      bool onlyThese = true;
      farTop->walk([&](Operation *o) {
        if (isa<air::ChannelInterface>(o)
                ? !farOps.contains(o)
                : !isa<scf::ForOp, scf::YieldOp, air::WaitAllOp>(o) &&
                      !air::isPure(o))
          onlyThese = false;
      });
      if (!onlyThese)
        return false;
      erased.insert(farTop);
    }
    auto inErased = [&](Operation *user) {
      Operation *top = farBlock->findAncestorOpInBlock(*user);
      return top && erased.contains(top);
    };
    // The air.wait_all ops only the erased nests wait for go with them.
    for (bool grew = true; grew;) {
      grew = false;
      for (auto wa : farBlock->getOps<air::WaitAllOp>())
        if (!erased.contains(wa) && !wa->use_empty() &&
            llvm::all_of(wa->getUsers(), inErased)) {
          erased.insert(wa);
          grew = true;
        }
    }
    Operation *last = nullptr;
    for (Operation *op : erased)
      if (!last || last->isBeforeInBlock(op))
        last = op;
    // What waits for an erased op waits for its step's new nest, made after
    // `last`.
    for (Operation *op : erased)
      for (Operation *user : op->getUsers())
        if (!inErased(user)) {
          Operation *top = farBlock->findAncestorOpInBlock(*user);
          if (!top || !last->isBeforeInBlock(top))
            return false;
        }
    // The steps, in the core's order, and the core's transfers of each.
    SmallVector<Operation *> steps;
    llvm::DenseMap<Operation *, SmallVector<Operation *>> coreOpsOfStep;
    auto collectSteps = [&] {
      steps.clear();
      coreOpsOfStep.clear();
      herd.getRegion().front().walk([&](Operation *o) {
        if (!partner.count(o))
          return;
        Operation *step = coreStep(o);
        if (!coreOpsOfStep.count(step))
          steps.push_back(step);
        coreOpsOfStep[step].push_back(o);
      });
      llvm::sort(steps, [](Operation *x, Operation *y) {
        return x->isBeforeInBlock(y);
      });
    };
    collectSteps();
    // The tokens a nest waits for, from outside the erased ops: for an
    // erased op, what it waits for (an erased nest is rebuilt in the core's
    // order, which need not follow it, so what it waited for is waited for
    // here directly).
    llvm::SmallPtrSet<Operation *, 8> resolvedThrough;
    std::function<void(Value, llvm::SetVector<Value> &)> resolve =
        [&](Value v, llvm::SetVector<Value> &out) {
          Operation *def = v.getDefiningOp();
          if (def && def->getBlock() == farBlock && erased.contains(def)) {
            if (!resolvedThrough.insert(def).second)
              return;
            for (Value d : def->getOperands())
              if (isa<air::AsyncTokenType>(d.getType()))
                resolve(d, out);
            return;
          }
          out.insert(v);
        };
    for (Operation *step : steps)
      for (Operation *g : coreOpsOfStep[step]) {
        Operation *p = partner[g];
        if (!air::getAsyncTokenFromOp(p))
          return false;
        Operation *farTop = farBlock->findAncestorOpInBlock(*p);
        SmallVector<scf::ForOp> loops;
        (void)forsBelow(p, farBlock, loops);
        for (scf::ForOp l : loops) {
          for (Value v : {l.getLowerBound(), l.getUpperBound(), l.getStep()})
            if (Operation *d = v.getDefiningOp(); d && farTop->isAncestor(d))
              return false;
          // (the new nests carry a token only)
          if (llvm::any_of(l.getInitArgs(), [](Value v) {
                return !isa<air::AsyncTokenType>(v.getType());
              }))
            return false;
        }
      }

    // With `pad`, each of the core's loop steps reads every buffer the two
    // fill in loop steps, in the order they first come: a buffer a step does
    // not read is filled there too, with a block of the data that fills it
    // elsewhere, in that step's iteration. The channel then moves one pattern
    // over and over, which a core running its herd's body several times in a
    // dispatch chains in as many BDs (see the callers). A buffer is filled so
    // only where nothing in the step uses it, and every later use is in a
    // step filling it, after its fill.
    if (pad) {
      if (*corePuts)
        return false;
      Block &herdBody = herd.getRegion().front();
      auto rootOf = [](Operation *op) {
        return air::resolveBufferRoot(
            cast<air::ChannelInterface>(op).getMemref());
      };
      // The buffers in order, and the core op filling each first.
      llvm::MapVector<Value, Operation *> pattern;
      for (Operation *step : steps)
        if (isa<scf::ForOp>(step))
          for (Operation *g : coreOpsOfStep[step])
            pattern.insert({rootOf(g), g});
      struct Fill {
        Operation *step, *first;
        SmallVector<Value> deps;
        SmallVector<Value> missing;
        llvm::DenseMap<Value, Operation *> existing;
      };
      SmallVector<Fill> fills;
      for (Operation *step : steps) {
        if (!isa<scf::ForOp>(step))
          continue;
        Fill f{step, nullptr, {}, {}, {}};
        SmallVector<Operation *> &gs = coreOpsOfStep[step];
        f.first = gs.front();
        Block *body = f.first->getBlock();
        if (!isa<scf::YieldOp>(body->getTerminator()) ||
            body->getTerminator()->getNumOperands() != 1)
          return false;
        llvm::SmallPtrSet<Operation *, 4> here(gs.begin(), gs.end());
        // What the step's transfers wait for, from before the first: through
        // the step's other transfers (only ordering them), what those wait
        // for.
        std::function<bool(Value)> addDep = [&](Value d) {
          Operation *def = d.getDefiningOp();
          if (def && here.contains(def))
            return true;
          if (def && def->getBlock() == body &&
              !def->isBeforeInBlock(f.first)) {
            if (!isa<air::ChannelInterface>(def))
              return false;
            for (Value dd : air::getAsyncDependenciesFromOp(def))
              if (!addDep(dd))
                return false;
            return true;
          }
          if (!llvm::is_contained(f.deps, d))
            f.deps.push_back(d);
          return true;
        };
        for (Operation *g : gs) {
          if (!f.existing.try_emplace(rootOf(g), g).second)
            return false;
          for (Value d : air::getAsyncDependenciesFromOp(g))
            if (!addDep(d))
              return false;
        }
        for (auto &entry : pattern) {
          Value root = entry.first;
          Operation *tmpl = entry.second;
          if (f.existing.count(root))
            continue;
          // A fill like the template's, in this step's loops: its operands
          // other than tokens are there, and the loops are alike.
          if (!root.getDefiningOp() || !herd->isAncestor(root.getDefiningOp()))
            return false;
          auto availableAtStep = [&](Value v) {
            if (auto arg = dyn_cast<BlockArgument>(v))
              return arg.getOwner()->getParentOp()->isAncestor(step);
            Operation *d = v.getDefiningOp();
            return !herd->isAncestor(d) ||
                   (d->getBlock() == &herdBody && d->isBeforeInBlock(step));
          };
          for (Value v : tmpl->getOperands())
            if (!isa<air::AsyncTokenType>(v.getType()) && !availableAtStep(v))
              return false;
          SmallVector<scf::ForOp> tLoops, sLoops;
          (void)forsBelow(tmpl, &herdBody, tLoops);
          (void)forsBelow(f.first, &herdBody, sLoops);
          if (tLoops.size() != sLoops.size())
            return false;
          for (auto [t, l] : llvm::zip_equal(tLoops, sLoops))
            if (!areEquivalentControlLoops(t.getBody(), l.getBody()))
              return false;
          // Nothing in the step uses the buffer; a later use is in a step
          // filling it, after the fill.
          bool dead = true;
          herdBody.walk([&](Operation *u) {
            if (isa<memref::DeallocOp>(u) ||
                !llvm::any_of(u->getOperands(), [&](Value v) {
                  return isa<BaseMemRefType>(v.getType()) &&
                         air::resolveBufferRoot(v) == root;
                }))
              return;
            Operation *t = coreStep(u);
            if (t == step) {
              dead = false;
              return;
            }
            if (!t || t->isBeforeInBlock(step))
              return;
            Operation *fill = nullptr;
            for (Operation *g : coreOpsOfStep.lookup(t))
              if (rootOf(g) == root)
                fill = g;
            if (!fill) {
              dead = false;
              return;
            }
            Operation *anc = fill->getBlock()->findAncestorOpInBlock(*u);
            if (u != fill && (!anc || !fill->isBeforeInBlock(anc)))
              dead = false;
          });
          if (!dead)
            return false;
          f.missing.push_back(root);
        }
        fills.push_back(std::move(f));
      }
      // Fill, and order each step's transfers as the pattern.
      for (Fill &f : fills) {
        Block *body = f.first->getBlock();
        SmallVector<Value> padTokens;
        Operation *prev = nullptr;
        for (auto &[root, tmpl] : pattern) {
          Operation *g = f.existing.lookup(root);
          if (!g) {
            OpBuilder::InsertionGuard g2(rewriter);
            rewriter.setInsertionPoint(f.first);
            g = rewriter.clone(*tmpl);
            partner[g] = partner[tmpl];
            padTokens.push_back(air::getAsyncTokenFromOp(g));
          }
          if (!prev) {
            if (g != f.first)
              g->moveBefore(f.first);
          } else {
            g->moveAfter(prev);
          }
          prev = g;
          air::clearAsyncDependenciesOfAsyncOp(g);
          for (Value d : f.deps)
            cast<air::AsyncOpInterface>(g).addAsyncDependency(d);
        }
        if (!padTokens.empty()) {
          Operation *yield = body->getTerminator();
          OpBuilder::InsertionGuard g2(rewriter);
          rewriter.setInsertionPoint(yield);
          padTokens.push_back(yield->getOperand(0));
          yield->setOperand(
              0, air::WaitAllOp::create(
                     rewriter, yield->getLoc(),
                     air::AsyncTokenType::get(rewriter.getContext()), padTokens)
                     .getAsyncToken());
        }
      }
      collectSteps();
    }

    // Rebuild.
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointAfter(last);
    Location loc = last->getLoc();
    auto tokTy = air::AsyncTokenType::get(rewriter.getContext());
    Value prev;
    llvm::DenseMap<Operation *, Value> newTokenOfStep;
    for (Operation *step : steps) {
      SmallVector<Operation *> &gs = coreOpsOfStep[step];
      llvm::SetVector<Value> deps;
      resolvedThrough.clear();
      if (prev)
        deps.insert(prev);
      for (Operation *g : gs) {
        Operation *p = partner[g];
        Operation *farTop = farBlock->findAncestorOpInBlock(*p);
        for (Value v : farTop->getOperands())
          if (isa<air::AsyncTokenType>(v.getType()))
            resolve(v, deps);
        for (Value v : air::getAsyncDependenciesFromOp(p))
          if (!farTop->isAncestor(v.getParentBlock()->getParentOp()))
            resolve(v, deps);
      }
      Value init =
          air::WaitAllOp::create(rewriter, loc, tokTy,
                                 SmallVector<Value>(deps.begin(), deps.end()))
              .getAsyncToken();
      SmallVector<scf::ForOp> pattern;
      (void)forsBelow(partner[gs.front()], farBlock, pattern);
      OpBuilder::InsertionGuard nestGuard(rewriter);
      SmallVector<scf::ForOp> nest;
      Value inner = init;
      for (scf::ForOp l : pattern) {
        auto loop = scf::ForOp::create(rewriter, loc, l.getLowerBound(),
                                       l.getUpperBound(), l.getStep(),
                                       SmallVector<Value>{inner});
        nest.push_back(loop);
        rewriter.setInsertionPointToStart(loop.getBody());
        inner = loop.getRegionIterArgs()[0];
      }
      // (a step's nest, which foldAlikeCoreSteps may share with the next;
      // after the last, an order canonicalization keeps)
      if (!nest.empty()) {
        nest.front()->setAttr(kCoreStepAttr, rewriter.getUnitAttr());
        if (prev)
          nest.front()->setAttr("air.channel_order", rewriter.getUnitAttr());
      }
      SmallVector<Value> tokens;
      for (Operation *g : gs) {
        Operation *p = partner[g];
        Operation *farTop = farBlock->findAncestorOpInBlock(*p);
        SmallVector<scf::ForOp> loops;
        (void)forsBelow(p, farBlock, loops);
        IRMapping remap;
        for (auto [old, now] : llvm::zip_equal(loops, nest))
          remap.map(old.getInductionVar(), now.getInductionVar());
        for (Value d : air::getAsyncDependenciesFromOp(p))
          remap.map(d, inner);
        // (with what it computes its operands with inside its nest)
        llvm::SetVector<Operation *> producers;
        std::function<void(Operation *)> collect = [&](Operation *o) {
          for (Value v : o->getOperands())
            if (Operation *d = v.getDefiningOp();
                d && d != farTop && farTop->isAncestor(d) && air::isPure(d) &&
                !producers.contains(d)) {
              collect(d);
              producers.insert(d);
            }
        };
        collect(p);
        for (Operation *d : producers)
          rewriter.clone(*d, remap);
        Operation *clone = rewriter.clone(*p, remap);
        tokens.push_back(air::getAsyncTokenFromOp(clone));
      }
      Value done = tokens.size() == 1
                       ? tokens.front()
                       : air::WaitAllOp::create(rewriter, loc, tokTy, tokens)
                             .getAsyncToken();
      for (scf::ForOp loop : llvm::reverse(nest)) {
        scf::YieldOp::create(rewriter, loc, done);
        done = loop.getResult(0);
        rewriter.setInsertionPointAfter(loop);
      }
      prev = newTokenOfStep[step] = done;
    }
    // What waited for an erased nest waits for its step's new one.
    for (auto &[farTop, step] : stepOfFarTop)
      for (Value r : farTop->getResults())
        r.replaceUsesWithIf(newTokenOfStep[step], [&](OpOperand &u) {
          return !inErased(u.getOwner());
        });
    // (and the bookkeeping of earlier merges forgets them)
    llvm::SmallPtrSet<Operation *, 16> gone;
    for (Operation *op : erased) {
      op->walk([&](Operation *o) { gone.insert(o); });
      op->dropAllUses();
    }
    for (Operation *o : gone) {
      lastMergedAfter.erase(o);
      mergedClones.erase(o);
    }
    SmallVector<Operation *> staleAfter;
    for (auto &[a, after] : lastMergedAfter)
      if (gone.contains(after))
        staleAfter.push_back(a);
    for (Operation *a : staleAfter)
      lastMergedAfter.erase(a);
    SmallVector<Value> staleMoved;
    for (auto &[from, to] : movedTokens)
      if (Operation *d = to.getDefiningOp(); d && gone.contains(d))
        staleMoved.push_back(from);
    for (Value v : staleMoved)
      movedTokens.erase(v);
    SmallVector<Operation *> order(erased.begin(), erased.end());
    llvm::sort(order, [](Operation *x, Operation *y) {
      return y->isBeforeInBlock(x);
    });
    for (Operation *op : order)
      rewriter.eraseOp(op);
    (void)mlir::SymbolTable::replaceAllSymbolUses(
        chan_b.getOperation(), mlir::SymbolTable::getSymbolName(chan_a),
        chan_b->getParentOfType<ModuleOp>());
    return true;
  }

  // Returns false, changing nothing, when some pair of b's ops cannot be
  // merged into a's nests: merging only one side of a channel pair would
  // interleave on one side and not the other.
  bool mergeChannels(RewriterBase &rewriter, air::ChannelOp chan_a,
                     air::ChannelOp chan_b) {
    std::vector<air::ChannelPutOp> a_puts =
        getChannelPutOpThroughSymbol(chan_a);
    std::vector<air::ChannelPutOp> b_puts =
        getChannelPutOpThroughSymbol(chan_b);
    std::vector<air::ChannelGetOp> a_gets =
        getChannelGetOpThroughSymbol(chan_a);
    std::vector<air::ChannelGetOp> b_gets =
        getChannelGetOpThroughSymbol(chan_b);
    dryMovedTokens.clear();
    // If b's transfers already come before a's in the same block on every
    // end, both ends agree and nothing has to move. Otherwise b's transfers
    // are placed after a's on every end.
    auto bFirstInBlock = [](Operation *a, Operation *b) {
      return a->getBlock() == b->getBlock() && b->isBeforeInBlock(a);
    };
    bool bFirstEverywhere = true;
    for (unsigned i = 0; i < a_puts.size(); i++)
      bFirstEverywhere &= bFirstInBlock(a_puts[i], b_puts[i]);
    for (unsigned i = 0; i < a_gets.size(); i++)
      bFirstEverywhere &= bFirstInBlock(a_gets[i], b_gets[i]);
    if (bFirstEverywhere)
      return true;
    for (unsigned i = 0; i < a_puts.size(); i++)
      if (!fuseParentRegionNestByIneterleaving(rewriter, a_puts[i], b_puts[i],
                                               /*dryRun=*/true))
        return false;
    for (unsigned i = 0; i < a_gets.size(); i++)
      if (!fuseParentRegionNestByIneterleaving(rewriter, a_gets[i], b_gets[i],
                                               /*dryRun=*/true))
        return false;
    // Interleave puts and gets
    for (unsigned i = 0; i < a_puts.size(); i++)
      fuseParentRegionNestByIneterleaving(rewriter, a_puts[i], b_puts[i]);
    for (unsigned i = 0; i < a_gets.size(); i++)
      fuseParentRegionNestByIneterleaving(rewriter, a_gets[i], b_gets[i]);
    return true;
  }
  void mergeChannelOpsTemporally(air::ChannelOp chan_a, air::ChannelOp chan_b,
                                 std::string mergeByLBOrUB) {
    std::vector<air::ChannelPutOp> a_puts =
        getChannelPutOpThroughSymbol(chan_a);
    std::vector<air::ChannelPutOp> b_puts =
        getChannelPutOpThroughSymbol(chan_b);
    std::vector<air::ChannelGetOp> a_gets =
        getChannelGetOpThroughSymbol(chan_a);
    std::vector<air::ChannelGetOp> b_gets =
        getChannelGetOpThroughSymbol(chan_b);
    // Each side is merged only when both channels have one to merge. A channel
    // whose puts or gets have already been moved onto another symbol earlier
    // in this pass reaches here with an empty list, and there is simply
    // nothing to do for that half -- indexing it is out of bounds.
    if (!a_puts.empty() && !b_puts.empty() &&
        !b_puts[0]->getParentOfType<air::HerdOp>())
      mergeChannelOpsTemporally(a_puts[0], b_puts[0], mergeByLBOrUB);
    if (!a_gets.empty() && !b_gets.empty() &&
        !b_gets[0]->getParentOfType<air::HerdOp>())
      mergeChannelOpsTemporally(a_gets[0], b_gets[0], mergeByLBOrUB);
  }
  // Whether each scf.for around `b` carries, in each iter_arg that is not a
  // token and that its body reads, what the loop around `a` at the same depth
  // carries in that position: the same initial value, and a yielded value
  // computed alike from it. remapAllParentLoopArgs makes b's clone read a's
  // iter_args in place of its own: two offsets stepping by different amounts
  // (a block of A's columns, a block of B's rows) are not one.
  bool loopArgsAlike(Operation *a, Operation *b) {
    auto aNest = getParentLoopNest(a);
    auto bNest = getParentLoopNest(b);
    if (aNest.size() != bNest.size())
      return true;
    for (auto [aBlk, bBlk] : llvm::zip_equal(aNest, bNest)) {
      auto aFor = dyn_cast_if_present<scf::ForOp>(aBlk->getParentOp());
      auto bFor = dyn_cast_if_present<scf::ForOp>(bBlk->getParentOp());
      if (!aFor || !bFor || aFor == bFor)
        continue;
      Operation *aYield = aFor.getBody()->getTerminator();
      Operation *bYield = bFor.getBody()->getTerminator();
      for (auto [j, bArg] : llvm::enumerate(bFor.getRegionIterArgs())) {
        if (isa<air::AsyncTokenType>(bArg.getType()) || bArg.use_empty())
          continue;
        if (j >= aFor.getNumRegionIterArgs())
          return false;
        Value aArg = aFor.getRegionIterArgs()[j];
        if (aArg.getType() != bArg.getType() ||
            !sameValue(aFor.getInitArgs()[j], bFor.getInitArgs()[j]))
          return false;
        Value ay = aYield->getOperand(j), by = bYield->getOperand(j);
        if (ay == aArg && by == bArg)
          continue;
        Operation *ao = ay.getDefiningOp(), *bo = by.getDefiningOp();
        if (!ao || !bo ||
            cast<OpResult>(ay).getResultNumber() !=
                cast<OpResult>(by).getResultNumber() ||
            ao->getName() != bo->getName() ||
            ao->getAttrDictionary() != bo->getAttrDictionary() ||
            ao->getNumOperands() != bo->getNumOperands() ||
            ao->getNumRegions() || !air::isPure(ao))
          return false;
        for (auto [x, y] :
             llvm::zip_equal(ao->getOperands(), bo->getOperands()))
          if (!(x == aArg && y == bArg) && !sameValue(x, y))
            return false;
      }
    }
    return true;
  }

  void remapAllParentLoopArgs(IRMapping &remap, Operation *a, Operation *b) {
    auto a_loop_nest = getParentLoopNest(a);
    auto b_loop_nest = getParentLoopNest(b);
    if (a_loop_nest.size() != b_loop_nest.size())
      return;
    for (unsigned i = 0; i < a_loop_nest.size(); i++) {
      if (auto a_for =
              dyn_cast_if_present<scf::ForOp>(a_loop_nest[i]->getParentOp())) {
        if (auto b_for = dyn_cast_if_present<scf::ForOp>(
                b_loop_nest[i]->getParentOp())) {
          for (unsigned j = 0; j < a_for.getBody()->getNumArguments(); j++) {
            remap.map(b_for.getBody()->getArgument(j),
                      a_for.getBody()->getArgument(j));
          }
        }
      }
      if (auto a_par = dyn_cast_if_present<scf::ParallelOp>(
              a_loop_nest[i]->getParentOp())) {
        if (auto b_par = dyn_cast_if_present<scf::ParallelOp>(
                b_loop_nest[i]->getParentOp())) {
          for (unsigned j = 0; j < a_par.getBody()->getNumArguments(); j++)
            remap.map(b_par.getBody()->getArgument(j),
                      a_par.getBody()->getArgument(j));
          for (unsigned j = 0; j < a_par.getInitVals().size(); j++)
            remap.map(b_par.getInitVals()[j], a_par.getInitVals()[j]);
        }
      }
    }
  }

  /// Finds a minimal set of regions in the IR that collectively contain all the
  /// target channel operations (`opSet`). The resulting regions must:
  ///   - Contain **all** the specified channel operations from `opSet`.
  ///   - Not contain any unrelated (non-target) channel operations.
  ///   - Be minimal, meaning if a parent region already qualifies, its
  ///     sub-regions are not included.
  SmallVector<Region *> findMinimalChannelIfOpContainingRegions(
      const llvm::SetVector<Operation *> &opSet) {

    // Helper to check whether a region:
    //   (1) Contains at least one of the target channel operations.
    //   (2) Does not contain any unrelated channel operations.
    auto isValidRegion = [&](Region *region) -> bool {
      bool foundTarget = false;
      for (auto &op : region->getOps()) {
        if (opSet.contains(&op)) {
          foundTarget = true;
        } else if (isa<air::ChannelInterface>(&op)) {
          // Region contains a channel op not in the target set -> invalid.
          return false;
        }
      }
      return foundTarget;
    };

    // Step 1: For each target op, walk up its parent regions to find the
    //         innermost region that is "valid" according to the above criteria.
    //         Collect all such candidate regions.
    SmallVector<Region *> candidateRegions;
    for (auto op : opSet) {
      Region *region = op->getParentRegion();
      while (region) {
        if (isValidRegion(region)) {
          candidateRegions.push_back(region);
          break; // Stop at the first valid region found for this op.
        }
        // Move up to the next enclosing region.
        Operation *parentOp = region->getParentOp();
        if (!parentOp)
          break;
        region = parentOp->getParentRegion();
      }
    }

    // Step 2: Deduplicate candidate regions and remove any region that is
    //         strictly nested inside another already-selected region.
    //         This ensures minimality: only outermost valid regions are kept.
    llvm::SmallPtrSet<Region *, 4> seen;
    SmallVector<Region *> result;

    // Sort by region number (a stable property of regions within an op),
    // so that outer regions tend to be considered before their nested ones.
    llvm::sort(candidateRegions, [](Region *a, Region *b) {
      return a->getRegionNumber() < b->getRegionNumber();
    });

    for (Region *r : candidateRegions) {
      bool skip = false;
      for (Region *other : result) {
        if (other->isAncestor(r)) {
          // If an already-chosen region is an ancestor of this one,
          // we skip the nested region to enforce minimality.
          skip = true;
          break;
        }
      }
      if (!skip)
        result.push_back(r);
    }

    return result;
  }

  /// Wraps the given regions with `scf.for` loops.
  ///
  /// For each region in `regions`, this function:
  ///   1. Inserts a new `scf.for` loop with lower bound = 0, upper bound =
  ///   the region's entry of `trips` (the channels merged into one), and
  ///   step = 1
  ///      **before** the operation that owns the region.
  ///   2. Moves (clones) the parent operation of the region into the body of
  ///   the new loop.
  ///   3. Properly handles asynchronous dependencies if the parent operation
  ///   produces or
  ///      consumes `air::AsyncTokenType`.
  ///   4. Replaces the original parent operation with the new loop and erases
  ///   the old op.
  void wrapRegionsWithForLoops(OpBuilder &builder,
                               const SmallVector<Region *> &regions,
                               ArrayRef<int64_t> trips) {
    for (auto [region, n] : llvm::zip_equal(regions, trips)) {
      if (!region || region->empty())
        continue;

      // Get the operation that owns this region.
      Operation *parentOp = region->getParentOp();

      // wrapRegionsWithForLoops replaces parentOp with a new scf.for whose
      // single result carries the async token. A multi-result parent (e.g. a
      // multi-result scf.if) would leave results #1.. with dangling uses after
      // the erase. Callers must filter such ops out before reaching here.
      if (parentOp->getNumResults() > 1)
        llvm::reportFatalInternalError(
            "wrapRegionsWithForLoops: parent op has more than one result");

      // Insert the new `scf.for` loop *before* the parent operation.
      builder.setInsertionPoint(parentOp);

      // Create constant bounds: lb = 0, ub = n, step = 1.
      auto loc = parentOp->getLoc();
      auto lb = arith::ConstantIndexOp::create(builder, loc, 0);
      auto ub = arith::ConstantIndexOp::create(builder, loc, n);
      auto step = arith::ConstantIndexOp::create(builder, loc, 1);

      // Prepare to create the new loop. Also set up a remapping for SSA values
      // (used when cloning the original op to preserve async dependencies).
      auto newForOp = scf::ForOp();
      IRMapping remap;

      // Handle the case where the parent operation has an async token:
      //   - Create a `WaitAllOp` to aggregate its dependencies.
      //   - Pass the resulting token as the loop's iter_arg.
      //   - Map original async dependencies to the loop's iter_arg.
      if (air::getAsyncTokenFromOp(parentOp)) {
        newForOp = scf::ForOp::create(
            builder, loc, lb, ub, step,
            air::WaitAllOp::create(
                builder, loc, air::AsyncTokenType::get(builder.getContext()),
                air::getAsyncDependenciesFromOp(parentOp))
                .getAsyncToken());
        for (auto dep : air::getAsyncDependenciesFromOp(parentOp))
          remap.map(dep, newForOp.getRegionIterArgs()[0]);
      } else // Create a standard for loop with no async iter_args.
        newForOp = scf::ForOp::create(builder, loc, lb, ub, step);
      // Set insertion point to the start of the loop body so that we can clone
      // the op.
      builder.setInsertionPointToStart(newForOp.getBody());
      // Clone the original parent operation into the loop body, applying the
      // SSA remap.
      auto newOp = builder.clone(*parentOp, remap);

      // Emit the yield from the loop body:
      //   - If the cloned op produces an async token, yield it.
      //   - Replace all uses of the old async token with the loop's result.
      if (auto oldAsyncToken = air::getAsyncTokenFromOp(parentOp)) {
        scf::YieldOp::create(builder, loc, air::getAsyncTokenFromOp(newOp));
        oldAsyncToken.replaceAllUsesWith(newForOp->getResult(0));
      } else
        scf::YieldOp::create(builder, loc);

      // Finally, erase the original parent operation since it has been replaced
      // by the loop.
      parentOp->erase();
    }
  }
};

// The buffers read and written by an op of a loop body, used to decide which
// of the body's ops may be placed in different loops.
//
// An op is a data mover if it only moves data through channels or DMAs:
// channel and DMA ops, and loops containing only those and index arithmetic.
// Any other op, such as a herd or an execute that computes, is treated as
// reading and writing every memref it uses.
struct LoopBodyAccess {
  llvm::DenseSet<Value> reads, writes;
  bool mover = true;
  bool host = false; // touches L3

  static LoopBodyAccess of(Operation *op) {
    LoopBodyAccess acc;
    auto add = [&](Value memref, llvm::DenseSet<Value> &set) {
      Value root = air::resolveBufferRoot(memref);
      set.insert(root);
      if (auto ty = dyn_cast<BaseMemRefType>(root.getType()))
        acc.host |= air::isL3(ty);
    };
    op->walk([&](Operation *o) {
      if (auto copy = dyn_cast<air::MemcpyInterface>(o)) {
        if (Value src = copy.getSrcMemref())
          add(src, acc.reads);
        if (Value dst = copy.getDstMemref())
          add(dst, acc.writes);
        return;
      }
      if (!isa<scf::ForOp, scf::ParallelOp, scf::YieldOp, scf::ReduceOp,
               scf::ReduceReturnOp, air::WaitAllOp>(o) &&
          !air::isPure(o))
        acc.mover = false;
    });
    if (!acc.mover)
      op->walk([&](Operation *o) {
        for (Value v : o->getOperands())
          if (isa<BaseMemRefType>(v.getType()) &&
              !op->isAncestor(v.getParentBlock()->getParentOp())) {
            add(v, acc.reads);
            add(v, acc.writes);
          }
      });
    return acc;
  }

  static bool intersects(const llvm::DenseSet<Value> &a,
                         const llvm::DenseSet<Value> &b) {
    return llvm::any_of(a, [&](Value v) { return b.contains(v); });
  }
  // True if one of the two reads a buffer the other writes.
  static bool readWrite(const LoopBodyAccess &a, const LoopBodyAccess &b) {
    return intersects(a.writes, b.reads) || intersects(a.reads, b.writes);
  }
  static bool writeWrite(const LoopBodyAccess &a, const LoopBodyAccess &b) {
    return intersects(a.writes, b.writes);
  }
  // True if both are data movers that do not access L3 memory.
  static bool onChipMovers(const LoopBodyAccess &a, const LoopBodyAccess &b) {
    return a.mover && b.mover && !a.host && !b.host;
  }
  // True if the hardware keeps the order between `a` and `b` when they are in
  // different loops: one reads an on-chip buffer that the other writes, and
  // that buffer's locks order the two DMAs. Locks do not order two writers of
  // the same buffer.
  static bool lockOrdered(const LoopBodyAccess &a, const LoopBodyAccess &b) {
    return onChipMovers(a, b) && readWrite(a, b) && !writeWrite(a, b);
  }
};

// Returns true if `op` is one channel or DMA endpoint: a single transfer, or an
// scf.for whose body holds exactly one transfer and no scf.parallel or
// hierarchy op.
static bool isSingleEndpoint(Operation *op) {
  unsigned transfers = 0;
  bool other = false;
  op->walk([&](Operation *o) {
    if (isa<air::MemcpyInterface>(o))
      transfers++;
    else if (isa<scf::ParallelOp, air::HierarchyInterface>(o))
      other = true;
  });
  return !other && transfers == 1 &&
         (isa<air::MemcpyInterface>(op) || isa<scf::ForOp>(op));
}

// Returns true if `sink` or an op nested in it uses a result of `source` that
// is not an async token. Only a token can be dropped when the two are split.
static bool usesNonTokenResult(Operation *source, Operation *sink) {
  for (Value result : source->getResults()) {
    if (isa<air::AsyncTokenType>(result.getType()))
      continue;
    for (Operation *user : result.getUsers())
      if (sink->isAncestor(user))
        return true;
  }
  return false;
}

// Returns the tokens `op` waits for: its async dependencies, plus the tokens
// that ops in its regions use from above.
static llvm::SetVector<Value> tokensWaitedOn(Operation *op) {
  llvm::SetVector<Value> tokens;
  for (Value dep : getAsyncDependenciesFromOp(op))
    tokens.insert(dep);
  llvm::SetVector<Value> above;
  for (Region &region : op->getRegions())
    getUsedValuesDefinedAbove(region, above);
  for (Value v : above)
    if (isa<air::AsyncTokenType>(v.getType()))
      tokens.insert(v);
  return tokens;
}

// The shim DMA channels (column, direction, index) air-to-aie gave a host
// transfer and that it may be queued on: none if it has no allocation (not
// lowered yet); all of its bundle's when its bundle indices are not
// constants, and every device's when devices name its symbol differently.
// Failure if one of them cannot be told yet (an unplaced shim tile with no
// column hint).
static FailureOr<SmallVector<ShimChannel>>
shimChannelsOf(air::ChannelInterface op) {
  auto syms = shimSymbolsOf(op);
  if (failed(syms))
    return failure();
  SmallVector<StringRef> symbols = *syms;
  SmallVector<ShimChannel> channels;
  auto module = op->getParentOfType<ModuleOp>();
  if (!symbols.empty() && !module)
    return failure();
  for (StringRef sym : symbols) {
    for (auto device : module.getOps<AIE::DeviceOp>()) {
      auto alloc = AIE::ShimDMAAllocationOp::getForSymbol(device, sym);
      if (!alloc)
        continue;
      Operation *tile = alloc.getTile().getDefiningOp();
      std::optional<int> col;
      if (auto t = dyn_cast_if_present<AIE::TileOp>(tile))
        col = t.getCol();
      else if (auto lt = dyn_cast_if_present<AIE::LogicalTileOp>(tile))
        col = lt.tryGetCol();
      if (!col)
        return failure();
      ShimChannel ch(*col, int64_t(alloc.getChannelDir()),
                     int64_t(alloc.getChannelIndex()));
      if (!llvm::is_contained(channels, ch))
        channels.push_back(ch);
    }
  }
  return channels;
}

struct IsolateAsyncDmaLoopNestInSCFForPattern
    : public OpRewritePattern<scf::ForOp> {
  IsolateAsyncDmaLoopNestInSCFForPattern(
      MLIRContext *ctx, bool keepInterleavedHostTransfers = false)
      : OpRewritePattern(ctx),
        keepInterleavedHostTransfers(keepInterleavedHostTransfers) {}
  // Loops of interleaved host transfers (see isInterleavedHostTransferLoop)
  // stay in one loop.
  bool keepInterleavedHostTransfers;

  LogicalResult matchAndRewrite(scf::ForOp for_op,
                                PatternRewriter &rewriter) const override {

    auto f = for_op->getParentOfType<func::FuncOp>();
    if (!f)
      return failure();

    // A host read-back couples all feeds of the producing job, including
    // channels with no SSA edge to the drain. Splitting this loop by channel
    // moves later jobs' waits ahead of feeds still needed by earlier jobs.
    // Keep the loop's cross-channel order; BD specialization can still fold
    // its inner single-channel loops and unroll the remaining mixed loop.
    llvm::DenseSet<Value> hostWrites;
    for_op.walk([&](air::ChannelGetOp get) {
      if (air::isL3(cast<BaseMemRefType>(get.getMemref().getType())))
        hostWrites.insert(air::resolveBufferRoot(get.getMemref()));
    });
    bool readsBack = false;
    for_op.walk([&](air::ChannelPutOp put) {
      if (air::isL3(cast<BaseMemRefType>(put.getMemref().getType())) &&
          hostWrites.contains(air::resolveBufferRoot(put.getMemref())))
        readsBack = true;
    });
    if (readsBack)
      return failure();

    // A loop of a run-time trip count stays a loop in the control program:
    // nothing unrolls it or folds it into a descriptor. Split by channel, each
    // channel's loop would issue all its trips before the next channel's
    // first, while the cores need every channel's data of a trip together; the
    // shim task queues, a few entries deep, then wait for data that comes in a
    // later loop. Kept whole, each trip issues every channel's transfers of
    // that trip (and the queue cap applies trip by trip). Only a loop of the
    // host's transfers (L3) is at stake: the control program issues those.
    if (!air::getStaticScfForTripCountAsInt(for_op) &&
        for_op
            .walk([](air::ChannelInterface ch) {
              return air::isL3(cast<BaseMemRefType>(ch.getMemref().getType()))
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted())
      return failure();

    // Identify target child ops for hoisting.
    SmallVector<llvm::SetVector<Operation *>> target_ops_sets;

    SmallVector<std::pair<Operation *, Operation *>> leftOut;
    identifyTargetOpsInSCFFor(f, for_op, target_ops_sets, leftOut);
    if (target_ops_sets.size() < 2)
      return failure();
    dropCrossLoopDependencies(rewriter, for_op, target_ops_sets, leftOut);

    // Mark the allocs to hoist only now that we know this loop will be split,
    // so every marked alloc sits under this loop and the seeding walk below is
    // complete.
    markAllocsToHoist(for_op, target_ops_sets);

    // If necessary, hoist allocs out of the loops, too. Seed the driver with
    // only this loop's marked allocs (not a whole-region walk) and disable
    // region simplification: this rewrite fires once per scf.for, so a
    // full-region walk + DCE here is O(N^2) on large multi-loop modules.
    // Hoisting only moves alloc/dealloc ops; later passes handle cleanup.
    SmallVector<Operation *> allocsToHoist;
    for_op.walk([&](memref::AllocOp allocOp) {
      if (isMarkedForHoist(allocOp))
        allocsToHoist.push_back(allocOp);
    });
    if (!allocsToHoist.empty()) {
      RewritePatternSet patterns(f.getContext());
      patterns.insert<HoistMemallocInForPattern>(f.getContext());
      GreedyRewriteConfig hoistCfg;
      hoistCfg.setRegionSimplificationLevel(
          GreedySimplifyRegionLevel::Disabled);
      (void)applyOpPatternsGreedily(allocsToHoist, std::move(patterns),
                                    hoistCfg);
    }

    // Hoist ops out of each scf.for.
    llvm::SetVector<Operation *> erasedOps;
    SmallVector<scf::ForOp> hoistedScfFors;
    for (auto set : target_ops_sets) {
      SmallVector<Operation *> setAsSmallVec = set.takeVector();
      auto hoistedScfFor =
          hoistTargetOpsToNewSCFFor(rewriter, for_op, setAsSmallVec);
      hoistedScfFors.push_back(hoistedScfFor);
      erasedOps.insert(setAsSmallVec.begin(), setAsSmallVec.end());
    }

    // Replace for op uses
    if (air::isAsyncOp(for_op)) {
      if (hoistedScfFors.size() == 1) {
        rewriter.replaceOp(for_op, hoistedScfFors.front());
      } else {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPoint(for_op);
        SmallVector<Value> deps;
        for (auto scfFor : hoistedScfFors) {
          if (air::isAsyncOp(scfFor))
            deps.push_back(air::getAsyncTokenFromOp(scfFor));
        }
        rewriter.replaceOpWithNewOp<air::WaitAllOp>(
            for_op, air::AsyncTokenType::get(f.getContext()), deps);
      }
    } else {
      rewriter.eraseOp(for_op);
    }

    return success();
  }

private:
  // Build a set of child ops from the body of one scf.for op, each of which is
  // to be hoisted into a new loop.
  // `leftOut` receives, as (source, sink) pairs, the dependency edges left
  // out of the partition because the hardware keeps their order or nothing
  // needs it.
  void identifyTargetOpsInSCFFor(
      func::FuncOp f, scf::ForOp for_op,
      SmallVector<llvm::SetVector<Operation *>> &target_ops_sets,
      SmallVector<std::pair<Operation *, Operation *>> &leftOut) const {
    int for_op_token_count = 0;
    for (auto v : for_op->getResults())
      if (isa<air::AsyncTokenType>(v.getType()))
        for_op_token_count++;
    if (for_op_token_count > 1)
      return; // This for op has more than one loop-carried dep token,
              // suggesting pipelining pattern. Will be handelled by
              // -air-unroll-loop-for-pipelining-pattern instead.
    SmallVector<Operation *> candidate_ops;
    // The split keeps only the ops it partitions and erases the loop, so an
    // op with effects but no token would be dropped: such an op is fine only
    // when the loop is left whole.
    bool untokenedEffects = false;
    for (auto &o : for_op.getBody()->getOperations()) {
      // Get for_op's immediate child op
      if (!isAsyncOp(&o)) {
        if (!o.hasTrait<OpTrait::IsTerminator>() && !air::isPure(&o) &&
            !isa<memref::AllocOp, memref::DeallocOp, air::WaitAllOp>(o))
          untokenedEffects = true;
        continue; // This pass requires an async IR.
      }

      if (o.getParentOfType<air::HerdOp>())
        continue; // Skip over herd op's body for now. TODO: generalize this.
      if (o.getParentOfType<affine::AffineIfOp>())
        continue; // Skip over if-else bodies for now. TODO: generalize this.
      if (air::isPure(&o))
        continue; // Pure ops do not touch memory, and therefore do not require
                  // explicit hoisting.
      if (isa<air::WaitAllOp>(o))
        continue;
      if (isa<memref::AllocOp, memref::DeallocOp>(o))
        continue; // Skip over allocs and deallocs; they are hoisted separately
                  // beforehand.
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(o)) {
        if (llvm::any_of(exec.getChildOps(), [](Operation &child) {
              return isa<memref::AllocOp, memref::DeallocOp>(child);
            })) {
          // Same as above.
          continue;
        }
      }
      candidate_ops.push_back(&o);
    }

    // Perform DFS and mark all nodes in the current connected component.
    std::function<void(
        Operation *, llvm::MapVector<Operation *, SmallVector<Operation *>> &,
        llvm::SetVector<Operation *> &, llvm::SetVector<Operation *> &)>
        dfs;
    dfs = [&dfs](Operation *node,
                 llvm::MapVector<Operation *, SmallVector<Operation *>> &graph,
                 llvm::SetVector<Operation *> &visited,
                 llvm::SetVector<Operation *> &component) {
      visited.insert(node);
      component.insert(node);
      for (Operation *neighbour : graph[node])
        if (!visited.contains(neighbour))
          dfs(neighbour, graph, visited, component);
      return;
    };
    // Partition the graph into connected subgraphs.
    std::function<SmallVector<llvm::SetVector<Operation *>>(
        llvm::MapVector<Operation *, SmallVector<Operation *>> &)>
        partitionGraph;
    partitionGraph =
        [&dfs](llvm::MapVector<Operation *, SmallVector<Operation *>> &graph) {
          llvm::SetVector<Operation *> visited;
          SmallVector<llvm::SetVector<Operation *>> connectedComponents;
          for (const auto &[node, neighbours] : graph) {
            if (!visited.contains(node)) {
              llvm::SetVector<Operation *> component;
              dfs(node, graph, visited, component);
              connectedComponents.push_back(component);
            }
          }
          return connectedComponents;
        };
    // Precompute channel endpoint keys per candidate op, walking nested ops
    // once.
    llvm::DenseMap<Operation *, SmallVector<ChannelEndpointKey>>
        candidateChanKeys;
    for (auto op : candidate_ops) {
      SmallVector<ChannelEndpointKey> keys;
      auto collect = [&](air::ChannelInterface chan) {
        keys.push_back(getChannelEndpointKey(chan));
      };
      if (auto chan = dyn_cast<air::ChannelInterface>(op))
        collect(chan);
      else
        op->walk([&](air::ChannelInterface chan) { collect(chan); });
      candidateChanKeys[op] = std::move(keys);
    }
    // The shim DMA channels each candidate's host transfers may be queued
    // on. Packet flows that share a shim channel go out in the order their
    // tasks are queued, and the receiving BD chain takes them in program
    // order, so splitting them into separate loops would reorder the data. A
    // host transfer whose channels are not known may share any.
    struct HostChannels {
      llvm::SmallDenseSet<ShimChannel, 2> channels;
      bool unknown = false;
    };
    llvm::DenseMap<Operation *, HostChannels> candidateShimChannels;
    for (auto op : candidate_ops) {
      auto collect = [&](air::ChannelInterface chan) {
        if (!air::isL3(cast<BaseMemRefType>(chan.getMemref().getType())))
          return;
        auto chs = shimChannelsOf(chan);
        auto &host = candidateShimChannels[op];
        if (failed(chs))
          host.unknown = true;
        else
          host.channels.insert(chs->begin(), chs->end());
      };
      if (auto chan = dyn_cast<air::ChannelInterface>(op))
        collect(chan);
      else
        op->walk([&](air::ChannelInterface chan) { collect(chan); });
    }
    auto shareShimChannel = [&](Operation *a, Operation *b) {
      auto it = candidateShimChannels.find(a);
      auto jt = candidateShimChannels.find(b);
      if (it == candidateShimChannels.end() ||
          jt == candidateShimChannels.end())
        return false;
      if (it->second.unknown || jt->second.unknown)
        return true;
      return llvm::any_of(it->second.channels, [&](const ShimChannel &ch) {
        return jt->second.channels.contains(ch);
      });
    };
    // Check if two candidate ops have a same-direction channel-resource
    // dependency using the precomputed keys.  This prevents the isolation
    // pattern from splitting same-channel, same-direction ops at
    // different loop depths into independent loops, which would break
    // the per-iteration interleaving needed by cycling tile BD chains.
    auto haveChannelResourceDep = [&](Operation *a, Operation *b) -> bool {
      for (auto &keyA : candidateChanKeys[a])
        for (auto &keyB : candidateChanKeys[b])
          if (channelEndpointsResourceDep(keyA, keyB))
            return true;
      return false;
    };
    // Build the graph of ops that must stay in the same loop. The loops
    // created by the split are not ordered against each other, neither within
    // an iteration nor across iterations, so two ops may only be separated if
    // nothing orders them or if their order is kept by other means:
    //
    // - Endpoints of the same channel slot stay together, since only tokens
    //   order the slot's FIFO.
    // - A dependency edge keeps its ops together unless the source is a loop
    //   and the edge is lock-ordered (see LoopBodyAccess::lockOrdered), or
    //   the edge is between a herd and a transfer that share no buffer (see
    //   herdApart). A herd's cores reach memory only through their own
    //   buffers and their channels, and a channel keeps the order of its
    //   transfers.
    // - If either op is not a data mover, a buffer conflict between them keeps
    //   them together even without an edge, since nothing else would order
    //   them across iterations.
    //
    // Two data movers that access L3 memory are kept together only by edges.
    // A conflict between them across iterations would need an analysis of the
    // regions each iteration accesses.
    Block *body = for_op.getBody();
    llvm::SmallPtrSet<Operation *, 16> candidates(candidate_ops.begin(),
                                                  candidate_ops.end());
    llvm::DenseMap<Operation *, LoopBodyAccess> access;
    for (auto op : candidate_ops)
      access[op] = LoopBodyAccess::of(op);
    // Collects the candidates a token depends on, looking through the body's
    // other async ops such as wait_all and allocs.
    std::function<void(Value, llvm::SetVector<Operation *> &,
                       llvm::SmallPtrSetImpl<Operation *> &)>
        sourcesOf = [&](Value token, llvm::SetVector<Operation *> &out,
                        llvm::SmallPtrSetImpl<Operation *> &seen) {
          Operation *def = token.getDefiningOp();
          if (!def || def->getBlock() != body)
            return;
          if (candidates.contains(def)) {
            out.insert(def);
            return;
          }
          if (seen.insert(def).second)
            for (Value dep : getAsyncDependenciesFromOp(def))
              sourcesOf(dep, out, seen);
        };
    auto sameChannel = [&](Operation *a, Operation *b) {
      auto chanA = dyn_cast<air::ChannelInterface>(a);
      auto chanB = dyn_cast<air::ChannelInterface>(b);
      if (!chanA || !chanB || chanA.getChanName() != chanB.getChanName())
        return false;
      if (chanA.getIndices().size() != chanB.getIndices().size())
        return true;
      for (unsigned i = 0; i < chanA.getIndices().size(); i++) {
        auto a0 = getConstantIntValue(chanA.getIndices()[i]);
        auto b0 = getConstantIntValue(chanB.getIndices()[i]);
        if (a0 && b0 && *a0 != *b0)
          return false;
      }
      return true;
    };
    // Whether no other op of the body writes the buffers `a` and `b` share.
    // Locks do not order two writers: a join of several fills (a loop nest
    // per part) read whole takes its lock counts from the body they share, so
    // its transfers stay in one loop.
    auto soleWriter = [&](Operation *a, Operation *b) {
      const auto &x = access[a], &y = access[b];
      llvm::DenseSet<Value> shared;
      for (Value v : x.writes)
        if (y.reads.contains(v))
          shared.insert(v);
      for (Value v : x.reads)
        if (y.writes.contains(v))
          shared.insert(v);
      return llvm::none_of(candidate_ops, [&](Operation *o) {
        if (o == a || o == b)
          return false;
        const auto &z = access[o];
        return llvm::any_of(shared,
                            [&](Value v) { return z.writes.contains(v); });
      });
    };
    // Whether only partitioned ops, wait_alls and the yield wait on `op`. An
    // op outside the partition that waits on it (an alloc ordered after it)
    // is cloned into every new loop that uses it, and would take `op` along.
    auto waitedOnInPartition = [&](Operation *op) {
      SmallVector<Value> tokens;
      for (Value r : op->getResults())
        if (isa<air::AsyncTokenType>(r.getType()))
          tokens.push_back(r);
      llvm::SmallPtrSet<Operation *, 16> seen;
      while (!tokens.empty()) {
        Value t = tokens.pop_back_val();
        for (Operation *user : t.getUsers()) {
          if (candidates.contains(user) ||
              user->hasTrait<OpTrait::IsTerminator>())
            continue;
          // A blocking wait_all has no token to follow.
          auto wait = dyn_cast<air::WaitAllOp>(user);
          if (!wait || !wait.getAsyncToken())
            return false;
          if (seen.insert(user).second)
            tokens.push_back(wait.getAsyncToken());
        }
      }
      return true;
    };
    // Whether `sink` waits for `source` through the tokens it is given,
    // directly or through wait_alls.
    auto waitsWithinIteration = [](Operation *sink, Operation *source) {
      SmallVector<Value> work(air::getAsyncDependenciesFromOp(sink));
      llvm::SmallPtrSet<Operation *, 16> seen;
      while (!work.empty()) {
        Operation *def = work.pop_back_val().getDefiningOp();
        if (def == source)
          return true;
        auto wait = dyn_cast_if_present<air::WaitAllOp>(def);
        if (wait && def->getBlock() == sink->getBlock() &&
            seen.insert(def).second)
          llvm::append_range(work, wait.getAsyncDependencies());
      }
      return false;
    };
    // Whether the edge from `source` to `sink` can be left out: the sink
    // holds a herd and waits for the source (directly or through
    // wait_alls); the source is a data mover sharing no buffer with it; and
    // the sink's loop would not take the source along. It would through an
    // op outside the partition that waits on the source, or a value the
    // source computes (a loop's index result), which the sink may use
    // indirectly. An edge out of a herd is kept: what waits for a herd may
    // read what the herd sent through its channels into a buffer.
    auto herdApart = [&](Operation *source, Operation *sink) {
      bool sinkHoldsHerd =
          sink->walk([](air::HerdOp) { return WalkResult::interrupt(); })
              .wasInterrupted();
      if (!sinkHoldsHerd || !waitsWithinIteration(sink, source))
        return false;
      const auto &x = access[source], &y = access[sink];
      if (!x.mover)
        return false;
      bool usedValue = llvm::any_of(source->getResults(), [](Value r) {
        return !isa<air::AsyncTokenType>(r.getType()) && !r.use_empty();
      });
      return !usedValue && waitedOnInPartition(source) &&
             !LoopBodyAccess::readWrite(x, y) &&
             !LoopBodyAccess::writeWrite(x, y);
    };
    // Loops of interleaved host transfers (see isInterleavedHostTransferLoop)
    // stay in one loop, issued in turn: each becomes one task running all of
    // its trips, and the cores may need several of them at once. Apart, the
    // host would issue every task of one loop before the next loop's, and
    // the first would wait for data the host has not sent.
    // (once per candidate: the pairs below ask again and again)
    llvm::DenseMap<Operation *, bool> holds;
    if (keepInterleavedHostTransfers)
      for (Operation *op : candidate_ops)
        holds[op] = op->walk([](scf::ForOp loop) {
                        return isInterleavedHostTransferLoop(loop)
                                   ? WalkResult::interrupt()
                                   : WalkResult::advance();
                      }).wasInterrupted();
    auto holdsInterleaved = [&](Operation *op) { return holds.lookup(op); };
    llvm::MapVector<Operation *, SmallVector<Operation *>> depGraph;
    for (auto op : candidate_ops)
      depGraph[op] = SmallVector<Operation *>{};
    for (auto sinkOp : candidate_ops) {
      llvm::SetVector<Operation *> sources;
      llvm::SmallPtrSet<Operation *, 8> seen;
      for (Value dep : tokensWaitedOn(sinkOp))
        sourcesOf(dep, sources, seen);
      for (auto sourceOp : sources) {
        if (sourceOp == sinkOp)
          continue;
        // Only an edge from a loop is dropped: an op waiting for a loop that
        // fills a buffer it reads, or reads a buffer it writes. Both sides
        // must be a single endpoint. With several writers or readers of the
        // buffer (a gather by scf.parallel, a transfer and the one forwarding
        // it), the lowering derives the buffer's lock counts from the loop
        // body they share.
        if ((isa<LoopLikeOpInterface>(sourceOp) && isSingleEndpoint(sourceOp) &&
             isSingleEndpoint(sinkOp) &&
             !usesNonTokenResult(sourceOp, sinkOp) &&
             LoopBodyAccess::lockOrdered(access[sourceOp], access[sinkOp]) &&
             soleWriter(sourceOp, sinkOp)) ||
            herdApart(sourceOp, sinkOp))
          leftOut.push_back({sourceOp, sinkOp});
        else
          depGraph[sinkOp].push_back(sourceOp);
      }
      for (auto sourceOp : candidate_ops) {
        if (sourceOp == sinkOp)
          continue;
        const auto &a = access[sourceOp], &b = access[sinkOp];
        bool conflict =
            (!a.mover || !b.mover) && (LoopBodyAccess::readWrite(a, b) ||
                                       LoopBodyAccess::writeWrite(a, b));
        if (conflict || sameChannel(sourceOp, sinkOp) ||
            haveChannelResourceDep(sourceOp, sinkOp) ||
            shareShimChannel(sourceOp, sinkOp) ||
            (holdsInterleaved(sourceOp) && holdsInterleaved(sinkOp)))
          depGraph[sinkOp].push_back(sourceOp);
      }
    }
    // partitionGraph expects an undirected graph.
    for (auto &[sink, sources] : llvm::to_vector(depGraph))
      for (auto source : sources)
        depGraph[source].push_back(sink);
    // Partition the graph.
    target_ops_sets = partitionGraph(depGraph);
    if (untokenedEffects && target_ops_sets.size() > 1) {
      target_ops_sets.clear();
      return;
    }
    // Sort ops in each partition based on their order in block.
    auto sortSetVectorByOpOrder = [](llvm::SetVector<Operation *> &setVec) {
      SmallVector<Operation *> sortedVec = setVec.takeVector();
      llvm::sort(
          sortedVec.begin(), sortedVec.end(),
          [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
      setVec = llvm::SetVector<Operation *>(sortedVec.begin(), sortedVec.end());
      return;
    };
    for (auto &setVec : target_ops_sets)
      sortSetVectorByOpOrder(setVec);
  }

  // Removes the dependencies left out of the partition between ops placed in
  // different loops.
  // The new loops cannot use each other's tokens, and keeping the edge would
  // make hoisting clone the source into the sink's loop. The sink's token
  // operands are rebuilt as a wait_all of the tokens that remain valid in its
  // loop.
  void dropCrossLoopDependencies(
      PatternRewriter &rewriter, scf::ForOp for_op,
      SmallVector<llvm::SetVector<Operation *>> &target_ops_sets,
      SmallVector<std::pair<Operation *, Operation *>> &leftOut) const {
    Block *body = for_op.getBody();
    llvm::DenseMap<Operation *, unsigned> loopOf;
    for (auto [i, set] : llvm::enumerate(target_ops_sets))
      for (auto op : set)
        loopOf[op] = i;
    llvm::SetVector<Operation *> sinks;
    for (auto [source, sink] : leftOut)
      if (loopOf.lookup(source) != loopOf.lookup(sink))
        sinks.insert(sink);
    // Collects the tokens reachable from `token` that `sink`'s loop can still
    // wait for, excluding tokens of ops placed in other loops.
    std::function<void(Value, unsigned, llvm::SetVector<Value> &,
                       llvm::SmallPtrSetImpl<Operation *> &)>
        keep = [&](Value token, unsigned loop, llvm::SetVector<Value> &out,
                   llvm::SmallPtrSetImpl<Operation *> &seen) {
          Operation *def = token.getDefiningOp();
          if (!def || def->getBlock() != body) {
            out.insert(token);
            return;
          }
          if (auto it = loopOf.find(def); it != loopOf.end()) {
            if (it->second == loop) {
              out.insert(token);
              return;
            }
            // An op placed in another loop: keep the tokens it depends on,
            // which include the loop's iteration token.
          }
          if (seen.insert(def).second)
            for (Value dep : getAsyncDependenciesFromOp(def))
              if (isa<air::AsyncTokenType>(dep.getType()))
                keep(dep, loop, out, seen);
        };
    for (auto sink : sinks) {
      unsigned loop = loopOf.lookup(sink);
      // Rewrite tokens that ops in the sink's regions use from the body.
      llvm::SetVector<Value> above;
      for (Region &region : sink->getRegions())
        getUsedValuesDefinedAbove(region, above);
      for (Value token : above) {
        if (!isa<air::AsyncTokenType>(token.getType()))
          continue;
        llvm::SetVector<Value> kept;
        llvm::SmallPtrSet<Operation *, 8> seen;
        keep(token, loop, kept, seen);
        if (kept.size() == 1 && kept.front() == token)
          continue;
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPoint(sink);
        auto wait = air::WaitAllOp::create(
            rewriter, sink->getLoc(),
            air::AsyncTokenType::get(sink->getContext()), kept.takeVector());
        rewriter.replaceUsesWithIf(
            token, wait.getAsyncToken(), [&](OpOperand &use) {
              return sink->isProperAncestor(use.getOwner());
            });
      }
      // Rebuild an async op's dependency list as a whole. Other sinks, such as
      // loops, take tokens as operands, which are rewritten one at a time.
      if (auto async = dyn_cast<air::AsyncOpInterface>(sink)) {
        llvm::SetVector<Value> kept;
        llvm::SmallPtrSet<Operation *, 8> seen;
        for (Value token : async.getAsyncDependencies())
          keep(token, loop, kept, seen);
        rewriter.modifyOpInPlace(sink, [&]() {
          for (int i = async.getAsyncDependencies().size() - 1; i >= 0; i--)
            async.eraseAsyncDependency(i);
          for (Value token : kept)
            async.addAsyncDependency(token);
        });
        continue;
      }
      for (OpOperand &use : sink->getOpOperands()) {
        Value token = use.get();
        if (!isa<air::AsyncTokenType>(token.getType()))
          continue;
        llvm::SetVector<Value> kept;
        llvm::SmallPtrSet<Operation *, 8> seen;
        keep(token, loop, kept, seen);
        if (kept.size() == 1 && kept.front() == token)
          continue;
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPoint(sink);
        auto wait = air::WaitAllOp::create(
            rewriter, sink->getLoc(),
            air::AsyncTokenType::get(sink->getContext()), kept.takeVector());
        rewriter.modifyOpInPlace(sink,
                                 [&]() { use.set(wait.getAsyncToken()); });
      }
    }
  }

  // Mark the in-loop allocs feeding this loop's target ops so they get hoisted
  // out before the loop is split. Kept separate from identifyTargetOpsInSCFFor
  // and invoked only after the caller commits to splitting (target set >= 2),
  // so a marked alloc always sits under the currently-processed loop -- the
  // seeding walk in matchAndRewrite is then complete.
  void markAllocsToHoist(
      scf::ForOp for_op,
      SmallVector<llvm::SetVector<Operation *>> &target_ops_sets) const {
    auto mark = [&](Value memref) {
      auto exec = dyn_cast_if_present<air::ExecuteOp>(memref.getDefiningOp());
      if (exec && for_op->isProperAncestor(exec))
        exec->setAttr("hoist_alloc",
                      mlir::BoolAttr::get(exec->getContext(), true));
    };
    // The sets that use each memref inside their ops' regions.
    llvm::DenseMap<Value, llvm::SmallDenseSet<unsigned, 2>> usedBySets;
    for (auto [i, set] : llvm::enumerate(target_ops_sets)) {
      for (Operation *o : set) {
        for (auto operand : o->getOperands())
          if (isa_and_present<MemRefType>(operand.getType()))
            mark(operand);
        llvm::SetVector<Value> above;
        for (Region &region : o->getRegions())
          getUsedValuesDefinedAbove(region, above);
        for (Value v : above)
          if (isa<MemRefType>(v.getType()))
            usedBySets[v].insert(i);
      }
    }
    // A buffer that ops of several new loops use must stay one buffer, so its
    // alloc is hoisted rather than cloned into each loop.
    for (auto &[memref, sets] : usedBySets)
      if (sets.size() > 1)
        mark(memref);
  }
};

LogicalResult
AIRIsolateAsyncDmaLoopNestsImpl(Region *region,
                                bool keepInterleavedHostTransfers = false) {
  SmallVector<Operation *> forOps;
  region->walk([&](scf::ForOp op) { forOps.push_back(op); });
  auto ctx = region->getContext();

  RewritePatternSet patterns(ctx);
  patterns.insert<IsolateAsyncDmaLoopNestInSCFForPattern>(
      ctx, keepInterleavedHostTransfers);
  (void)applyOpPatternsGreedily(forOps, std::move(patterns));

  // Greedily hoisting air.herd ops out of for loops and merging, and then
  // re-applying loop splitting.
  RewritePatternSet patterns_1(ctx);
  patterns_1.insert<MergeAIRHerdsPattern, HoistAIRHerdsToSharedRegionPattern>(
      ctx);
  patterns_1.insert<IsolateAsyncDmaLoopNestInSCFForPattern>(
      ctx, keepInterleavedHostTransfers);
  air::LaunchOp::getCanonicalizationPatterns(patterns_1, ctx);
  air::SegmentOp::getCanonicalizationPatterns(patterns_1, ctx);
  air::HerdOp::getCanonicalizationPatterns(patterns_1, ctx);
  air::WaitAllOp::getCanonicalizationPatterns(patterns_1, ctx);
  scf::ForOp::getCanonicalizationPatterns(patterns_1, ctx);
  // Splitting a loop can leave a herd alone in it, hoistable, after the
  // greedy driver has last looked at the herd; apply until nothing changes.
  FrozenRewritePatternSet frozen(std::move(patterns_1));
  for (int round = 0; round < 8; round++) {
    bool changed = false;
    applyPatternsGreedilyInRegion(*region, frozen, &changed);
    if (!changed)
      break;
  }
  return success();
}

// A pass which hoists dma ops out of shared for loops, into perfectly nested
// loops.
class AIRIsolateAsyncDmaLoopNests
    : public xilinx::air::impl::AIRIsolateAsyncDmaLoopNestsBase<
          AIRIsolateAsyncDmaLoopNests> {

public:
  AIRIsolateAsyncDmaLoopNests() = default;
  AIRIsolateAsyncDmaLoopNests(const AIRIsolateAsyncDmaLoopNests &pass) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect, air::airDialect>();
  }

  void runOnOperation() override {
    auto module = getOperation();

    SmallVector<Region *> regions;
    if (clScope == "segment")
      module.walk(
          [&](air::SegmentOp op) { regions.push_back(&op.getRegion()); });
    else if (clScope == "launch")
      module.walk(
          [&](air::LaunchOp op) { regions.push_back(&op.getRegion()); });
    else if (clScope == "func")
      module.walk([&](func::FuncOp op) { regions.push_back(&op.getRegion()); });
    else {
      emitError(module.getLoc(),
                "Unknown scope for -air-isolate-async-dma-loop-nests. Must be "
                "one of [segment, launch, func].");
      signalPassFailure();
    }

    for (auto region : regions) {
      if (AIRIsolateAsyncDmaLoopNestsImpl(region).failed())
        signalPassFailure();
    }
  }

private:
};

// A pattern which attempts to fix memref.subview output type, after memref
// shrinkage changes the memref shapes being allocated.
struct UpdateSubViewOutputTypeAfterMemrefShrinkage
    : public OpRewritePattern<memref::SubViewOp> {
  using OpRewritePattern<memref::SubViewOp>::OpRewritePattern;

  // Two memref types can spell the same layout differently: an identity
  // layout and an explicit `strided<[1]>` describe the same walk over the
  // same buffer. inferRankReducedResultType always produces the explicit
  // form, so a plain `!=` reports a difference for a subview that shrinkage
  // never touched -- and retyping it then invalidates any func.call into an
  // extern kernel whose declaration is written in the identity form.
  static bool layoutsAgree(MemRefType lhs, MemRefType rhs) {
    if (lhs.getShape() != rhs.getShape() ||
        lhs.getElementType() != rhs.getElementType() ||
        lhs.getMemorySpace() != rhs.getMemorySpace())
      return false;
    SmallVector<int64_t> lhsStrides, rhsStrides;
    int64_t lhsOffset = 0, rhsOffset = 0;
    if (failed(lhs.getStridesAndOffset(lhsStrides, lhsOffset)) ||
        failed(rhs.getStridesAndOffset(rhsStrides, rhsOffset)))
      return false;
    return lhsStrides == rhsStrides && lhsOffset == rhsOffset;
  }

  LogicalResult matchAndRewrite(memref::SubViewOp op,
                                PatternRewriter &rewriter) const override {
    MemRefType newResultType = memref::SubViewOp::inferRankReducedResultType(
        op.getType().getShape(), op.getSourceType(), op.getMixedOffsets(),
        op.getMixedSizes(), op.getMixedStrides());
    if (newResultType != op.getType() &&
        !layoutsAgree(newResultType, op.getType())) {
      op.getResult().setType(newResultType);
      return success();
    } else
      return failure();
  }
};

// Recomputes the result type of a memref.expand_shape or
// memref.collapse_shape from its source, whose type may have changed when a
// memref it views was shrunk.
struct UpdateExpandShapeTypeAfterMemrefShrinkage
    : public OpRewritePattern<memref::ExpandShapeOp> {
  using OpRewritePattern<memref::ExpandShapeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::ExpandShapeOp op,
                                PatternRewriter &rewriter) const override {
    FailureOr<MemRefType> newResultType =
        memref::ExpandShapeOp::computeExpandedType(
            op.getSrcType(), op.getResultType().getShape(),
            op.getReassociationIndices());
    if (failed(newResultType) || *newResultType == op.getResultType())
      return failure();
    rewriter.modifyOpInPlace(op,
                             [&]() { op.getResult().setType(*newResultType); });
    return success();
  }
};

struct UpdateCollapseShapeTypeAfterMemrefShrinkage
    : public OpRewritePattern<memref::CollapseShapeOp> {
  using OpRewritePattern<memref::CollapseShapeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CollapseShapeOp op,
                                PatternRewriter &rewriter) const override {
    if (!memref::CollapseShapeOp::isGuaranteedCollapsible(
            op.getSrcType(), op.getReassociationIndices()))
      return failure();
    MemRefType newResultType = memref::CollapseShapeOp::computeCollapsedType(
        op.getSrcType(), op.getReassociationIndices());
    if (newResultType == op.getResultType())
      return failure();
    rewriter.modifyOpInPlace(op,
                             [&]() { op.getResult().setType(newResultType); });
    return success();
  }
};

// A pattern which attempts to shrink the memref sizes, based on the access
// patterns of all its uses.
struct ShrinkMemrefSizesByAccessPattern
    : public OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern<memref::AllocOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &rewriter) const override {

    // Get memref.
    Value memref = alloc.getMemref();
    if (auto exec = dyn_cast_if_present<air::ExecuteOp>(alloc->getParentOp()))
      memref = exec->getResult(1);

    if (alloc->hasAttr("air.shrinkage"))
      return failure();

    // Get dealloc.
    memref::DeallocOp dealloc;
    // Get channel op users.
    SmallVector<air::ChannelGetOp> gets;
    SmallVector<air::ChannelPutOp> puts;
    SmallVector<Operation *> users;
    if (getAllChanUsers(memref, users, dealloc, rewriter).failed())
      return failure();

    // A core adds a run-time offset computed with the buffer's strides.
    auto startedByCores =
        air::getChannelsStartedByCores(alloc->getParentOfType<func::FuncOp>());
    if (llvm::any_of(users, [&](Operation *user) {
          auto chan = dyn_cast<air::ChannelInterface>(user);
          return chan && startedByCores.contains(chan.getChanName());
        }))
      return failure();

    // An L1 buffer allocated outside a herd is one buffer, always (D46).
    // Shrunk to one core's accesses, it is a buffer per core: the alloc moves
    // into the herd, which allocates one for each core, when the herd is its
    // only user and runs once in its lifetime. Otherwise (a herd in a loop,
    // the phases of one herd, herds of other names) it stays one buffer, each
    // core's part taken by tile index, and is not shrunk: shrunk in place,
    // every core would use the same elements of one buffer.
    air::HerdOp sinkInto;
    auto memrefTy = llvm::cast<BaseMemRefType>(memref.getType());
    if (air::isL1(memrefTy) && !alloc->getParentOfType<air::HerdOp>()) {
      sinkInto = getHerdToSinkInto(memref);
      if (!sinkInto)
        return failure();
    }

    // Analyze data access pattern.
    SmallVector<int64_t> overall_access_bounds =
        air::getDataAccessShapeFromMemcpyOp(memref, users);
    auto memref_shape = getTensorShape(memref.getType());

    // The bounds come from sizes and strides alone. An offset can reach past
    // them (the slots of a buffer that holds several transfers, or the slices
    // a loop of transfers fills for one read), so such buffers are not shrunk
    // below it.
    if (!offsetsStayInBounds(memref, users, memref_shape,
                             overall_access_bounds))
      return failure();

    bool shrinkMemref = false;
    bool boundsAreAllOnes = true;
    for (unsigned i = 0; i < memref_shape.size(); i++) {
      if (overall_access_bounds[i] != 1)
        boundsAreAllOnes = false;
      if (overall_access_bounds[i] < memref_shape[i])
        shrinkMemref = true;
    }
    if (boundsAreAllOnes)
      return failure(); // Memref access pattern analysis failed
    if (shrinkMemref) {
      // Shrink access patterns to memref.
      for (auto user : users) {
        auto chanOp = dyn_cast_if_present<air::ChannelInterface>(user);
        if (!chanOp)
          continue;
        if (updateAccessPatternAfterShrinkage(chanOp, memref_shape,
                                              overall_access_bounds, rewriter)
                .failed()) {
          alloc->setAttr("air.shrinkage", rewriter.getBoolAttr(false));
          return failure();
        }
      }
      for (auto user : users) {
        // Update access patterns to shrunk memref from memref.subview.
        auto subViewOp = dyn_cast_if_present<memref::SubViewOp>(user);
        if (!subViewOp)
          continue;
        if (updateAccessPatternAfterShrinkage(subViewOp, users,
                                              overall_access_bounds, rewriter)
                .failed()) {
          alloc->setAttr("air.shrinkage", rewriter.getBoolAttr(false));
          return failure();
        }
      }
      for (auto user : users) {
        // Update access patterns to shrunk memref from
        // vector.transfer_read/write.
        auto transReadOp = dyn_cast_if_present<vector::TransferReadOp>(user);
        auto transWriteOp = dyn_cast_if_present<vector::TransferWriteOp>(user);
        if (transReadOp) {
          if (updateAccessPatternAfterShrinkage(transReadOp, rewriter)
                  .failed()) {
            alloc->setAttr("air.shrinkage", rewriter.getBoolAttr(false));
            return failure();
          }
        } else if (transWriteOp) {
          if (updateAccessPatternAfterShrinkage(transWriteOp, rewriter)
                  .failed()) {
            alloc->setAttr("air.shrinkage", rewriter.getBoolAttr(false));
            return failure();
          }
        }
      }

      // Replace memref alloc op;
      Type elemType =
          llvm::cast<BaseMemRefType>(memref.getType()).getElementType();
      Attribute memorySpace =
          llvm::cast<BaseMemRefType>(memref.getType()).getMemorySpace();
      auto newMemrefType = MemRefType::get(overall_access_bounds, elemType,
                                           nullptr, memorySpace);
      if (sinkInto) {
        sinkAllocIntoHerd(alloc, memref, sinkInto, newMemrefType, rewriter);
        return success();
      }
      if (auto execOp =
              dyn_cast_if_present<air::ExecuteOp>(alloc->getParentOp())) {
        rewriter.setInsertionPoint(execOp);
        auto newExecOp = air::ExecuteOp::create(
            rewriter, execOp->getLoc(),
            air::AsyncTokenType::get(rewriter.getContext()), newMemrefType,
            execOp.getAsyncDependencies());
        // Mark the wrapping air.execute (more durable across canonicalize
        // than an attribute on the inner alloc, which gets stripped by
        // op folding) so downstream passes / verifier can recognize this
        // as a shrunk-by-pipeline alloc whose lowering will replicate per
        // PE.
        newExecOp->setAttr("air.shrinkage", rewriter.getBoolAttr(true));
        Block *async_exec_bb = rewriter.createBlock(&newExecOp.getRegion());
        rewriter.setInsertionPointToStart(async_exec_bb);
        auto newAlloc =
            memref::AllocOp::create(rewriter, alloc->getLoc(), newMemrefType);
        // Keep the original alloc's attributes, e.g. air.memtile_col.
        newAlloc->setDiscardableAttrs(alloc->getDiscardableAttrDictionary());
        newAlloc->setAttr("air.shrinkage", rewriter.getBoolAttr(true));
        air::ExecuteTerminatorOp::create(rewriter, rewriter.getUnknownLoc(),
                                         newAlloc.getResult());
        for (unsigned i = 0; i < execOp->getNumResults(); i++)
          execOp->getResult(i).replaceAllUsesWith(newExecOp->getResult(i));
        // For air hierarchy ops, also update the argument type
        for (auto res : newExecOp->getResults())
          for (auto user : res.getUsers()) {
            if (!isa<air::HerdOp>(user))
              continue;
            auto herdOp = dyn_cast_if_present<air::HerdOp>(user);
            updateHerdArgumentTypes(herdOp);
          }
        rewriter.eraseOp(execOp);

      } else {
        rewriter.setInsertionPoint(alloc);
        auto newAlloc =
            memref::AllocOp::create(rewriter, alloc->getLoc(), newMemrefType);
        // Keep the original alloc's attributes, e.g. air.memtile_col.
        newAlloc->setDiscardableAttrs(alloc->getDiscardableAttrDictionary());
        newAlloc->setAttr("air.shrinkage", rewriter.getBoolAttr(true));
        alloc.getResult().replaceAllUsesWith(newAlloc.getResult());
        rewriter.eraseOp(alloc);
      }
      return success();
    }

    return failure();
  }

private:
  // Whether, in each memref dim, every channel op's offset, plus the op's
  // size, stays within `bounds`: a nonzero constant, and an offset computed
  // from tile ids as the shrink rewrites it. Other offsets are taken per trip,
  // as the bounds are, except one an scf.for walks while another access spans
  // more than the op's slice: that access reads what several trips wrote, so
  // the offset counts over every trip.
  static bool offsetsStayInBounds(Value memref, ArrayRef<Operation *> users,
                                  ArrayRef<int> shape,
                                  ArrayRef<int64_t> bounds) {
    SmallVector<int64_t> natural(shape.size(), 1);
    for (int d = (int)shape.size() - 2; d >= 0; d--)
      natural[d] = natural[d + 1] * shape[d + 1];
    for (Operation *user : users) {
      auto chanOp = dyn_cast<air::ChannelInterface>(user);
      if (!chanOp)
        continue;
      auto offs = chanOp.getMixedOffsets();
      auto sizes = chanOp.getMixedSizes();
      auto strides = chanOp.getMixedStrides();
      SmallVector<int64_t> own;
      for (auto [o, sz, st] : llvm::zip(offs, sizes, strides)) {
        auto stc = getConstantIntValue(st), szc = getConstantIntValue(sz);
        std::optional<int64_t> d;
        if (stc)
          if (auto it = llvm::find(natural, *stc); it != natural.end())
            d = it - natural.begin();
        std::optional<int64_t> hi = getConstantIntValue(o);
        if (!hi) {
          auto v = cast<Value>(o);
          if (air::dependsOnHerdId(v)) {
            // The rewrite resets the whole offset in some cases (its defining
            // op uses a tile id directly); it is then 0.
            auto rewritten =
                air::getUpdatedOffsetsAfterShrinkage({1}, {1}, {v});
            if (!rewritten.empty() && rewritten.front() == 0)
              continue;
          } else {
            if (!walkedByForLoop(v))
              continue;
            if (own.empty())
              own = air::getDataAccessShapeFromMemcpyOp(memref, {user});
            if (own.size() != bounds.size())
              continue;
            // With no memref dim to count the trips in, only an op as wide as
            // every other access is safe to take per trip.
            if (!d) {
              if (llvm::equal(own, bounds))
                continue;
              return false;
            }
            if (own[*d] >= bounds[*d])
              continue;
          }
          auto range = air::getShrunkOffsetRange(v);
          if (!range || range->first < 0)
            return false;
          hi = range->second;
        }
        if (*hi == 0)
          continue;
        if (!szc || !d)
          return false;
        if (*hi + *szc > bounds[*d])
          return false;
      }
    }
    return true;
  }

  // Whether `v` is computed from an scf.for induction variable.
  static bool walkedByForLoop(Value v) {
    llvm::SmallPtrSet<Value, 8> seen;
    SmallVector<Value> work{v};
    while (!work.empty()) {
      Value x = work.pop_back_val();
      if (!seen.insert(x).second)
        continue;
      if (scf::getForInductionVarOwner(x))
        return true;
      if (Operation *def = x.getDefiningOp())
        def->walk([&](Operation *op) {
          llvm::append_range(work, op->getOperands());
        });
    }
    return false;
  }

  // The herd an L1 `memref` allocated outside it can move into: its only
  // user, but for deallocs, in the block of the alloc (no loop between them,
  // so the herd runs once while the buffer lives), and passed to it once.
  static air::HerdOp getHerdToSinkInto(Value memref) {
    Operation *allocOp = memref.getDefiningOp();
    air::HerdOp herd;
    for (OpOperand &use : memref.getUses()) {
      Operation *user = use.getOwner();
      if (isa<memref::DeallocOp>(user))
        continue;
      if (auto exec = dyn_cast<air::ExecuteOp>(user->getParentOp());
          exec && isa<memref::DeallocOp>(user))
        continue;
      auto h = dyn_cast<air::HerdOp>(user);
      if (!h || herd || h->getBlock() != allocOp->getBlock() ||
          llvm::count(h.getKernelOperands(), memref) != 1)
        return {};
      herd = h;
    }
    if (!herd)
      return {};
    // The herd does not free it itself.
    if (llvm::any_of(herd.getTiedKernelArgument(memref).getUsers(),
                     [](Operation *u) { return isa<memref::DeallocOp>(u); }))
      return {};
    // A dealloc frees it after the herd, in the same block.
    for (Operation *user : memref.getUsers()) {
      if (user == herd.getOperation())
        continue;
      Operation *top =
          isa<air::ExecuteOp>(user->getParentOp()) ? user->getParentOp() : user;
      if (top->getBlock() != herd->getBlock() || !herd->isBeforeInBlock(top))
        return {};
    }
    return herd;
  }

  // Moves the alloc of `memref` into `herd` as an alloc of `type`, which the
  // herd's cores each get one of, and drops it from the herd's operands. The
  // herd waits for what the alloc waited for instead; the dealloc goes to the
  // end of the herd's body, after every op there.
  static void sinkAllocIntoHerd(memref::AllocOp alloc, Value memref,
                                air::HerdOp herd, MemRefType type,
                                PatternRewriter &rewriter) {
    auto exec = dyn_cast<air::ExecuteOp>(alloc->getParentOp());
    Block &body = herd.getBody().front();
    Location loc = alloc->getLoc();
    auto tokenTy = air::AsyncTokenType::get(rewriter.getContext());

    // The new alloc, at the start of the body.
    rewriter.setInsertionPointToStart(&body);
    Value newMemref;
    air::ExecuteOp newExec;
    if (exec) {
      newExec =
          air::ExecuteOp::create(rewriter, loc, tokenTy, type, ValueRange{});
      Block *b = rewriter.createBlock(&newExec.getRegion());
      rewriter.setInsertionPointToStart(b);
      auto newAlloc = memref::AllocOp::create(rewriter, loc, type);
      newAlloc->setAttr("air.shrinkage", rewriter.getBoolAttr(true));
      air::ExecuteTerminatorOp::create(rewriter, loc, newAlloc.getResult());
      newMemref = newExec->getResult(1);
    } else {
      auto newAlloc = memref::AllocOp::create(rewriter, loc, type);
      newAlloc->setAttr("air.shrinkage", rewriter.getBoolAttr(true));
      newMemref = newAlloc.getResult();
    }

    // The body's ops use it, and those that wait for nothing wait for it.
    unsigned idx = llvm::find(herd.getKernelOperands(), memref) -
                   herd.getKernelOperands().begin();
    BlockArgument arg = herd.getKernelArgument(idx);
    for (OpOperand &use : llvm::make_early_inc_range(arg.getUses()))
      use.set(newMemref);
    // An async op of the body using the buffer waits for the alloc; an op
    // that cannot take the wait (one running in line, or a loop or if
    // carrying tokens) starts after a blocking wait for it. The dealloc
    // waits for every token the body's ops produce.
    SmallVector<Value> bodyTokens;
    bool waitInLine = false;
    for (Operation &op : body.without_terminator()) {
      if (&op == newExec.getOperation())
        continue;
      for (Value r : op.getResults())
        if (isa<air::AsyncTokenType>(r.getType()))
          bodyTokens.push_back(r);
      if (!newExec)
        continue;
      bool uses = op.walk([&](Operation *o) {
                      return llvm::is_contained(o->getOperands(), newMemref)
                                 ? WalkResult::interrupt()
                                 : WalkResult::advance();
                    }).wasInterrupted();
      if (!uses)
        continue;
      auto async = dyn_cast<air::AsyncOpInterface>(op);
      if (async && async.getAsyncToken())
        air::addAsyncDependencyIfNew(&op, newExec.getAsyncToken());
      else
        waitInLine = true;
    }
    if (waitInLine) {
      rewriter.setInsertionPointAfter(newExec);
      air::WaitAllOp::create(rewriter, loc, Type(),
                             ValueRange{newExec.getAsyncToken()});
    }

    // The dealloc, at the end of the body, after everything in it.
    rewriter.setInsertionPoint(body.getTerminator());
    if (newExec) {
      auto deallocExec =
          air::ExecuteOp::create(rewriter, loc, tokenTy, bodyTokens);
      Block *b = rewriter.createBlock(&deallocExec.getRegion());
      rewriter.setInsertionPointToStart(b);
      memref::DeallocOp::create(rewriter, loc, newMemref);
      air::ExecuteTerminatorOp::create(rewriter, loc);
    } else {
      if (!bodyTokens.empty())
        air::WaitAllOp::create(rewriter, loc, Type(), bodyTokens);
      memref::DeallocOp::create(rewriter, loc, newMemref);
    }

    // The herd no longer takes the outside buffer.
    rewriter.modifyOpInPlace(herd, [&]() {
      herd.getHerdOperandsMutable().erase(idx);
      body.eraseArgument(arg.getArgNumber());
    });

    // The outside alloc and its deallocs go: what waited for them waits for
    // what they waited for.
    auto eraseWaitingFor = [&](Operation *op) {
      auto async = dyn_cast<air::AsyncOpInterface>(op);
      if (async && async.getAsyncToken()) {
        rewriter.setInsertionPoint(op);
        auto wa = air::WaitAllOp::create(rewriter, op->getLoc(), tokenTy,
                                         async.getAsyncDependencies());
        rewriter.replaceAllUsesWith(async.getAsyncToken(), wa.getAsyncToken());
      }
      rewriter.eraseOp(op);
    };
    for (Operation *user : llvm::make_early_inc_range(memref.getUsers())) {
      auto wrapper = dyn_cast<air::ExecuteOp>(user->getParentOp());
      rewriter.eraseOp(user);
      if (wrapper && wrapper->getNumResults() == 1 &&
          llvm::hasSingleElement(wrapper.getChildOps()))
        eraseWaitingFor(wrapper);
    }
    eraseWaitingFor(exec ? exec.getOperation() : alloc.getOperation());
  }

  LogicalResult getAllChanUsers(Value memref, SmallVector<Operation *> &users,
                                memref::DeallocOp &dealloc,
                                OpBuilder &builder) const {
    for (auto user : memref.getUsers()) {
      if (auto da = dyn_cast_if_present<memref::DeallocOp>(user))
        dealloc = da;
      else if (isa<air::ChannelInterface>(user))
        users.push_back(user);
      else if (isa<memref::SubViewOp>(user))
        users.push_back(user);
      else if (isa<mlir::vector::TransferReadOp>(user))
        users.push_back(user);
      else if (isa<mlir::vector::TransferWriteOp>(user))
        users.push_back(user);
      else if (auto herdOp = dyn_cast_if_present<air::HerdOp>(user)) {
        // A buffer the herd's cores share is not per core: sizing it to one
        // core's accesses would fold the cores' parts onto one.
        if (air::herdBufferHasCrossCoreDependence(herdOp, memref))
          return failure();
        auto memrefInHerd = herdOp.getTiedKernelArgument(memref);
        if (memrefInHerd &&
            getAllChanUsers(memrefInHerd, users, dealloc, builder).failed())
          return failure();
      } else
        return failure(); // NYI.
    }
    if (users.empty())
      return failure();
    return success();
  }

  // Update herd argument types based on herd operand types
  void updateHerdArgumentTypes(air::HerdOp herdOp) const {
    for (unsigned i = 0; i < herdOp.getNumKernelOperands(); i++) {
      if (herdOp.getKernelArgument(i).getType() ==
          herdOp.getKernelOperand(i).getType())
        continue;
      auto oldArg = herdOp.getKernelArgument(i);
      auto newArg = herdOp.getBody().front().insertArgument(
          herdOp.getNumDims() * 2 + i, herdOp.getKernelOperand(i).getType(),
          herdOp->getLoc());
      for (auto &oldArgUse : oldArg.getUses())
        oldArgUse.assign(newArg);
      oldArg.replaceAllUsesWith(newArg);
      herdOp.getBody().front().eraseArgument(herdOp.getNumDims() * 2 + i + 1);
    }
  }

  // Update access patterns to shrunk memref from air.channel puts and gets.
  LogicalResult
  updateAccessPatternAfterShrinkage(air::ChannelInterface chanOp,
                                    SmallVector<int> memref_shape,
                                    SmallVector<int64_t> overall_access_bounds,
                                    PatternRewriter &rewriter) const {
    rewriter.setInsertionPoint(chanOp);
    // Update offsets. Entries are addressed by dimension: the access pattern
    // is a mixed list, so a raw operand index would skip the static entries.
    auto new_offsets = getUpdatedOffsetsAfterShrinkage(
        memref_shape, overall_access_bounds, air::getOffsetsAsValues(chanOp));
    auto mixedOffsets = chanOp.getMixedOffsets();
    for (unsigned i = 0; i < mixedOffsets.size(); i++) {
      if (new_offsets[i] < 0)
        continue;
      mixedOffsets[i] = rewriter.getIndexAttr(new_offsets[i]);
    }
    chanOp.setMixedOffsets(mixedOffsets);
    // Update strides.
    auto new_strides = getUpdatedStridesAfterShrinkage(
        memref_shape, overall_access_bounds, air::getStridesAsValues(chanOp));
    auto mixedStrides = chanOp.getMixedStrides();
    for (unsigned i = 0; i < mixedStrides.size(); i++)
      mixedStrides[i] = rewriter.getIndexAttr(new_strides[i]);
    chanOp.setMixedStrides(mixedStrides);
    return success();
  }

  // Update access patterns to shrunk memref from memref.subview.
  LogicalResult
  updateAccessPatternAfterShrinkage(memref::SubViewOp subViewOp,
                                    SmallVector<Operation *> &users,
                                    SmallVector<int64_t> overall_access_bounds,
                                    PatternRewriter &rewriter) const {
    rewriter.setInsertionPoint(subViewOp);
    auto subview_sizes = subViewOp.getSizes().begin();
    auto subview_strides = subViewOp.getStrides().begin();
    auto static_sizes = subViewOp.getStaticSizes();
    auto static_strides = subViewOp.getStaticStrides();
    auto static_offsets = subViewOp.getStaticOffsets();
    // Returns the dynamic offset operand of dim `i`, or null if the offset of
    // dim `i` is static.
    auto offsetOf = [&](unsigned i) -> Value {
      if (!ShapedType::isDynamic(static_offsets[i]))
        return nullptr;
      unsigned k = llvm::count_if(static_offsets.take_front(i), [](int64_t o) {
        return ShapedType::isDynamic(o);
      });
      return subViewOp.getOffsets()[k];
    };
    // Replaces the herd induction variables in dim `i`'s offset with 0.
    auto rebaseOffset = [&](unsigned i) {
      Value offset = offsetOf(i);
      if (auto updatedOffset = getUpdatedOffsetAfterShrinkage(offset, rewriter))
        subViewOp->replaceUsesOfWith(offset, updatedOffset);
    };
    // Get MemRefType after shrinkage.
    Type elemType = llvm::cast<BaseMemRefType>(subViewOp.getSource().getType())
                        .getElementType();
    Attribute memorySpace =
        llvm::cast<BaseMemRefType>(subViewOp.getSource().getType())
            .getMemorySpace();
    auto shrunkMemrefType =
        MemRefType::get(overall_access_bounds, elemType, nullptr, memorySpace);
    MemRefType inferredSubViewOutputTy =
        llvm::cast<MemRefType>(memref::SubViewOp::inferRankReducedResultType(
            subViewOp.getType().getShape(), shrunkMemrefType,
            subViewOp.getStaticOffsets(), subViewOp.getStaticSizes(),
            subViewOp.getStaticStrides()));
    // Case 1: static size mismatches the shrunk shape.
    for (unsigned i = 0; i < static_sizes.size(); i++) {
      int64_t size = static_sizes[i] < 0
                         ? *getConstantIntValue(*subview_sizes++)
                         : static_sizes[i];
      if (size != overall_access_bounds[i]) {
        subViewOp.getResult().setType(inferredSubViewOutputTy);
        rebaseOffset(i);
      }
    }
    // Case 2: static strides aren't ones.
    for (unsigned i = 0; i < static_strides.size(); i++) {
      int64_t stride = static_strides[i] < 0
                           ? *getConstantIntValue(*subview_strides++)
                           : static_strides[i];
      if (stride != 1) {
        subViewOp.getResult().setType(inferredSubViewOutputTy);
        rebaseOffset(i);
      }
    }
    // Case 3: offset at dimension where output stride accesses beyond memref
    // volume.
    auto outputStrides =
        llvm::cast<StridedLayoutAttr>(inferredSubViewOutputTy.getLayout())
            .getStrides();
    auto memrefVolume = air::getTensorVolume(inferredSubViewOutputTy);
    for (unsigned i = 0; i < outputStrides.size(); i++) {
      if (memrefVolume == 1)
        continue;
      if (outputStrides[i] < (int)memrefVolume)
        continue;
      subViewOp.getResult().setType(inferredSubViewOutputTy);
      rebaseOffset(i);
    }

    // Case 4: offset are directly or indirectly herd induction variables.
    for (unsigned i = 0; i < static_offsets.size(); i++) {
      Value offset = offsetOf(i);
      if (!offset || getConstantIntValue(offset))
        continue;
      bool offsetIsHerdIndVar = static_cast<bool>(getHerdArgOwner(offset));
      if (auto defOp = offset.getDefiningOp()) {
        SetVector<Value> opers = getOperandsToOpOrExecute(defOp);
        if (llvm::any_of(opers,
                         [](Value oper) { return getHerdArgOwner(oper); }))
          offsetIsHerdIndVar = true;
      }
      if (offsetIsHerdIndVar)
        rebaseOffset(i);
    }

    auto subview_offsets = subViewOp.getOffsets().begin();
    // Drop memref.subview, if it isn't doing anything useful.
    auto allOffsetsAreZeros = [&]() {
      subview_offsets = subViewOp.getOffsets().begin();
      static_offsets = subViewOp.getStaticOffsets();
      for (unsigned i = 0; i < static_offsets.size(); i++) {
        if (static_offsets[i] > 0)
          return false;
        else if (static_offsets[i] == 0)
          continue;
        if (!getConstantIntValue(*subview_offsets)) {
          auto defOp = (*subview_offsets).getDefiningOp();
          if (!defOp)
            return false;
          SetVector<Value> opers = getOperandsToOpOrExecute(defOp);
          if (llvm::any_of(
                  opers, [](Value oper) { return !getConstantIntValue(oper); }))
            return false;
          if (llvm::any_of(opers, [](Value oper) {
                return *getConstantIntValue(oper) != 0;
              }))
            return false;
        } else if (*getConstantIntValue(*subview_offsets) != 0)
          return false;
        subview_offsets++;
      }
      return true;
    };
    auto allStridesAreOnes = [&]() {
      subview_strides = subViewOp.getStrides().begin();
      for (unsigned i = 0; i < static_strides.size(); i++) {
        if (static_strides[i] > 0 && static_strides[i] != 1)
          return false;
        else if (static_strides[i] < 0) {
          if (!getConstantIntValue(*subview_strides))
            return false;
          if (*getConstantIntValue(*subview_strides++) != 1)
            return false;
        }
      }
      return true;
    };
    auto memrefVolumeUnchanged = [&]() {
      int subviewVolume = 1;
      for (auto s : static_sizes)
        subviewVolume *= s;
      return subviewVolume ==
             (int)air::getTensorVolume(subViewOp.getResult().getType());
    };

    // Keep rank-reducing subviews; their users expect the reduced rank.
    if (subViewOp.getSourceType().getRank() == subViewOp.getType().getRank() &&
        allOffsetsAreZeros() && allStridesAreOnes() &&
        memrefVolumeUnchanged()) {
      subViewOp.getResult().replaceAllUsesWith(subViewOp.getSource());
      rewriter.eraseOp(subViewOp);
    }
    return success();
  }

  // Update access patterns to shrunk memref from vector.transfer_read/write.
  LogicalResult
  updateAccessPatternAfterShrinkage(vector::TransferReadOp transReadOp,
                                    PatternRewriter &rewriter) const {
    for (auto index : transReadOp.getIndices())
      if (auto updatedOffset = getUpdatedOffsetAfterShrinkage(index, rewriter))
        transReadOp->replaceUsesOfWith(index, updatedOffset);
    return success();
  }
  LogicalResult
  updateAccessPatternAfterShrinkage(vector::TransferWriteOp transWriteOp,
                                    PatternRewriter &rewriter) const {
    for (auto index : transWriteOp.getIndices())
      if (auto updatedOffset = getUpdatedOffsetAfterShrinkage(index, rewriter))
        transWriteOp->replaceUsesOfWith(index, updatedOffset);
    return success();
  }

  // Update access patterns to shrunk memref implementation. The buffer was
  // sized by getOffsetRangeAfterShrinkage in Util.cpp, which models which herd
  // tile indices this zeroes; change the two together.
  Value getUpdatedOffsetAfterShrinkage(Value index,
                                       PatternRewriter &rewriter) const {
    if (!index)
      return nullptr;
    if (getConstantIntValue(index))
      return nullptr;
    auto defOp = index.getDefiningOp();
    if (defOp) {
      IRMapping zeroed;
      for (auto oper : getOperandsToOpOrExecute(defOp)) {
        auto herdOp = air::getHerdArgOwner(oper);
        if (!herdOp)
          continue;
        rewriter.setInsertionPointToStart(&herdOp.getBody().front());
        zeroed.map(oper, arith::ConstantIndexOp::create(
                             rewriter, rewriter.getUnknownLoc(), 0));
      }
      if (zeroed.getValueMap().empty())
        return nullptr;
      // The offset may have other users -- a transfer of another buffer, say
      // -- whose accesses do not shrink: zero the tile indices in a copy of
      // its definition, which only this access uses.
      rewriter.setInsertionPointAfter(defOp);
      // An air.execute's body is copied out of it rather than the execute
      // itself, which would give a token no consumer waits for. The body has
      // no effects, so it needs no ordering.
      if (auto exec = dyn_cast<air::ExecuteOp>(defOp);
          exec && llvm::all_of(exec.getChildOps(), [](Operation &op) {
            return isMemoryEffectFree(&op);
          })) {
        for (Operation &op : exec.getChildOps()) {
          if (auto term = dyn_cast<air::ExecuteTerminatorOp>(op))
            // Result 0 is the token; result k + 1 is the terminator's k.
            return zeroed.lookupOrDefault(
                term->getOperand(cast<OpResult>(index).getResultNumber() - 1));
          rewriter.clone(op, zeroed);
        }
      }
      if (!isa<air::ExecuteOp>(defOp) && isMemoryEffectFree(defOp)) {
        Operation *copy = rewriter.clone(*defOp, zeroed);
        return copy->getResult(cast<OpResult>(index).getResultNumber());
      }
      // A definition with effects cannot be duplicated; it is rewritten in
      // place, and so are its other users.
      for (auto [oper, zero] : zeroed.getValueMap()) {
        defOp->replaceUsesOfWith(oper, zero);
        for (auto &reg : defOp->getRegions())
          replaceAllUsesInRegionWith(oper, zero, reg);
      }
    } else if (auto herdOp = air::getHerdArgOwner(index)) {
      rewriter.setInsertionPointToStart(&herdOp.getBody().front());
      return arith::ConstantIndexOp::create(rewriter, rewriter.getUnknownLoc(),
                                            0);
    }
    return nullptr;
  }

  // Get operands to either an operation or an air.execute op. For air.execute
  // op, get all values being used by its region but defined above.
  SetVector<Value> getOperandsToOpOrExecute(Operation *op) const {
    SetVector<Value> opers;
    if (auto execOp = dyn_cast_if_present<air::ExecuteOp>(op))
      getUsedValuesDefinedAbove(execOp.getRegion(), opers);
    else
      opers.insert(op->getOperands().begin(), op->getOperands().end());
    return opers;
  }
};

// Scf.for loop tiling. This simple tiling implementation generates a new
// inner scf.for loop which starts from the original loop's lower bound. It
// may change the meaning of the original scf.for loop, therefore it requires
// a separate check to make sure that it is legal to tile this way.
scf::ForOp simpleScfForLoopTiling(scf::ForOp forOp, int original_step,
                                  int tiled_step) {
  // Check if it is legal to tile the for loop this way, by checking the
  // access pattern of all memrefs within the loop.
  SmallVector<air::ChannelInterface> channel_ops;
  forOp.walk([&](air::ChannelInterface op) { channel_ops.push_back(op); });
  if (channel_ops.size() != 1)
    return scf::ForOp(); // Expected to only have one channel op in loop body.
  auto offsets = air::getOffsetsAsValues(channel_ops[0]);
  auto sizes = air::getSizesAsValues(channel_ops[0]);
  auto strides = air::getStridesAsValues(channel_ops[0]);
  int induction_var_dim = -1;
  // Find memref type dimension which the for loop iterates on.
  auto memref_shape = getTensorShape(channel_ops[0].getMemref().getType());
  for (unsigned i = 0; i < offsets.size(); i++) {
    if (scf::getForInductionVarOwner(offsets[i]) == forOp)
      induction_var_dim = i;
  }
  if (induction_var_dim == -1 ||
      (unsigned)induction_var_dim < offsets.size() - memref_shape.size())
    return scf::ForOp(); // NYI.
  if (offsets.size() > memref_shape.size())
    induction_var_dim -= offsets.size() - memref_shape.size();
  unsigned access_volume = 1;
  for (auto v : sizes)
    access_volume *= *getConstantIntValue(v);
  if (offsets.empty() ||
      access_volume == getTensorVolume(channel_ops[0].getMemref().getType()))
    return scf::ForOp(); // May access the whole memref.

  int effective_access_size = getEffectiveMemrefSizeFromAccessPattern(
      memref_shape, sizes, strides)[induction_var_dim];
  effective_access_size *= llvm::divideCeilSigned(original_step, tiled_step);
  if (effective_access_size > original_step)
    return scf::ForOp(); // Loop iteration access out of bound.

  // Tiling.
  auto loc = forOp->getLoc();
  OpBuilder builder(forOp);
  forOp.getStepMutable().assign(
      arith::ConstantIndexOp::create(builder, loc, original_step));
  builder.setInsertionPointToStart(forOp.getBody());
  auto new_for_op = scf::ForOp::create(
      builder, loc, arith::ConstantIndexOp::create(builder, loc, 0),
      arith::ConstantIndexOp::create(builder, loc, original_step),
      arith::ConstantIndexOp::create(builder, loc, tiled_step),
      forOp.getRegionIterArgs());
  builder.setInsertionPointToStart(new_for_op.getBody());
  IRMapping remap;
  for (unsigned j = 0; j < forOp.getNumRegionIterArgs(); j++)
    remap.map(forOp.getRegionIterArgs()[j], new_for_op.getRegionIterArgs()[j]);
  remap.map(forOp.getInductionVar(), new_for_op.getInductionVar());
  llvm::SmallSet<Operation *, 1> erased;
  Value yielded_token = nullptr;
  for (auto &o : forOp.getOps()) {
    if (&o != new_for_op && &o != forOp.getBody()->getTerminator()) {
      auto new_o = builder.clone(o, remap);
      if (isAsyncOp(new_o)) {
        yielded_token = new_o->getResult(0);
        erased.insert(&o);
      }
    }
  }
  if (!new_for_op.getBody()->mightHaveTerminator()) {
    if (yielded_token)
      scf::YieldOp::create(builder, loc, yielded_token);
    else
      scf::YieldOp::create(builder, loc);
  }
  for (auto o : erased) {
    // Replace all remaining uses of erased op's token with the new for op's.
    for (auto res : o->getResults())
      if (isa<air::AsyncTokenType>(res.getType()) && !res.use_empty())
        res.replaceAllUsesWith(new_for_op->getResult(0));
    o->erase();
  }

  return new_for_op;
}

// Fuse allocs and deallocs into the specified block, if the memref value is
// only used inside the block.
LogicalResult fuseAllocDeallocExecsIntoBlock(
    Block *block, PatternRewriter &rewriter, IRMapping &remap,
    std::vector<std::pair<air::ExecuteOp, air::ExecuteOp>> &allocDeallocExecs) {
  SmallVector<air::ExecuteOp> erase_keys;
  for (auto &[alloc_exec, dealloc_exec] : allocDeallocExecs) {
    Value memref = alloc_exec->getResult(1);
    bool canMove = llvm::all_of(memref.getUsers(), [block](Operation *user) {
      return block->getParentOp()->isAncestor(user) ||
             isa<memref::DeallocOp>(user);
    });
    llvm::SetVector<Value> vals;
    getUsedValuesDefinedAbove(*block->getParent(), vals);
    canMove &= llvm::is_contained(vals, memref);

    if (!canMove) {
      erase_keys.push_back(alloc_exec);
      continue;
    }
  }
  for (auto e : erase_keys)
    for (unsigned i = 0; i < allocDeallocExecs.size(); i++)
      if (e == allocDeallocExecs[i].first)
        allocDeallocExecs.erase(allocDeallocExecs.begin() + i);
  // Move the original allocs/deallocs.
  auto addDepToAllocUsersInBlock = [](air::ExecuteOp alloc, Block *blk) {
    Value memref = alloc->getResult(1);
    SmallVector<Operation *> asyncUsers;
    blk->walk([memref, &asyncUsers](Operation *user) {
      if (!llvm::is_contained(user->getOperands(), memref))
        return;
      if (air::isAsyncOp(user))
        asyncUsers.push_back(user);
      else if (auto exec =
                   dyn_cast_if_present<air::ExecuteOp>(user->getParentOp()))
        asyncUsers.push_back(exec);
    });
    for (auto user : asyncUsers)
      air::addAsyncDependencyIfNew(user, alloc.getAsyncToken());
  };
  auto addDepToDeallocInBlock = [](air::ExecuteOp dealloc, Value memref,
                                   Block *blk) {
    SmallVector<Operation *> asyncUsers;
    blk->walk([dealloc, memref, &asyncUsers](Operation *user) {
      if (user == dealloc)
        return;
      if (!llvm::is_contained(user->getOperands(), memref))
        return;
      if (air::isAsyncOp(user))
        asyncUsers.push_back(user);
      else if (auto exec =
                   dyn_cast_if_present<air::ExecuteOp>(user->getParentOp()))
        asyncUsers.push_back(exec);
    });
    // Find parents to asyncUsers in blk
    llvm::SetVector<Operation *> asyncUsersInBlk;
    for (auto user : asyncUsers) {
      if (!blk->getParent()->isAncestor(user->getParentRegion()))
        continue;
      asyncUsersInBlk.insert(blk->getParent()->findAncestorOpInRegion(*user));
    }
    for (auto user : asyncUsersInBlk)
      air::addAsyncDependencyIfNew(dealloc, air::getAsyncTokenFromOp(user));
  };
  auto resolveDepToExecs = [](PatternRewriter &rewriter,
                              SmallVector<air::ExecuteOp> execs, Block *blk) {
    IRMapping remap;
    llvm::DenseMap<air::ExecuteOp, air::WaitAllOp> execToWaitAll;
    for (auto exec : execs) {
      rewriter.setInsertionPoint(exec);
      execToWaitAll[exec] =
          air::replaceAsyncOpWithWaitAll(rewriter, remap, exec);
    }
    for (auto exec : execs) {
      auto waitAll = execToWaitAll[exec];
      rewriter.replaceUsesWithIf(
          exec.getAsyncToken(), waitAll.getAsyncToken(),
          [blk, &execs](OpOperand &u) {
            return !blk->getParent()->isAncestor(
                       u.getOwner()->getParentRegion()) &&
                   !llvm::is_contained(execs, u.getOwner());
          });
    }
    return;
  };
  auto resolveDepFromAllocExec = [](AsyncOpInterface alloc, Block *blk) {
    SmallVector<Value> erasedD;
    for (auto d : alloc.getAsyncDependencies()) {
      if (blk->getParent()->isAncestor(d.getParentRegion()))
        continue;
      erasedD.push_back(d);
      air::addAsyncDependencyIfNew(blk->getParentOp(), d);
    }
    for (auto d : erasedD)
      air::eraseAsyncDependencyFromAsyncOp(alloc, d);
    return;
  };
  auto resolveDepFromDeallocExec = [](AsyncOpInterface delloc, Block *blk) {
    SmallVector<Value> erasedD;
    for (auto d : delloc.getAsyncDependencies()) {
      if (blk->getParent()->isAncestor(d.getParentRegion()))
        continue;
      erasedD.push_back(d);
    }
    for (auto d : erasedD)
      air::eraseAsyncDependencyFromAsyncOp(delloc, d);
    return;
  };
  for (auto &[alloc, dealloc] : allocDeallocExecs) {
    SmallVector<air::ExecuteOp> execs({alloc});
    resolveDepFromAllocExec(alloc, block);
    if (dealloc)
      execs.push_back(dealloc);
    // Leave the stand-ins behind before the deallocs are stripped, not after.
    //
    // resolveDepToExecs puts an air.wait_all where each exec used to be and
    // points the exec's outside-the-block users at it; the wait_all inherits
    // the exec's dependence list. resolveDepFromDeallocExec then erases the
    // dependences that come from outside the block, because the dealloc is
    // about to move inside it -- among them the enclosing loop's own token,
    // which the dealloc cannot keep waiting on once it lives in that loop's
    // body.
    //
    // Run the erasure first and the stand-in inherits nothing: an
    // air.wait_all with no operands, ready the instant its region starts.
    // Where the dealloc's token was the loop-carried value of an scf.for --
    // it is the last thing to happen in an iteration, so it usually is -- the
    // loop's yield stops depending on the body altogether, and the loop
    // retires before a single transfer in it has completed.
    resolveDepToExecs(rewriter, execs, block);
    if (dealloc)
      resolveDepFromDeallocExec(dealloc, block);
    addDepToAllocUsersInBlock(alloc, block);
    if (dealloc) {
      addDepToDeallocInBlock(dealloc, alloc->getResult(1), block);
    }

    // Move alloc and dealloc
    rewriter.moveOpBefore(alloc, block, block->without_terminator().begin());
    if (dealloc) {
      if (block->mightHaveTerminator())
        rewriter.moveOpBefore(dealloc, block->getTerminator());
      else
        rewriter.moveOpBefore(dealloc, block, block->getOperations().end());
    }
  }
  return success();
}

// Fuse scf.for loops in region. "fuseWithAllocDeallocs" is a bool argument
// configuring whether the pass fuses allocs and deallocs together with the loop
// bands. "maxDepth" is the maximum depth of the fused loop band. "-1" means
// unlimited.
LogicalResult fuseLoopsInRegion(Region *region, PatternRewriter &rewriter,
                                bool fuseWithAllocDeallocs = true,
                                int maxDepth = 1) {
  auto loc = region->getLoc();
  auto ctx = region->getContext();
  // Map from air.execute op containing alloc to air.execute op containing
  // dealloc.
  std::vector<std::pair<air::ExecuteOp, air::ExecuteOp>> alloc_dealloc_execs;
  for (auto execOp : region->getOps<air::ExecuteOp>()) {
    if (llvm::none_of(execOp.getChildOps(), [](Operation &child_op) {
          return isa<memref::AllocOp>(child_op);
        }))
      continue;
    SmallVector<Value> memrefs;
    for (auto res : execOp->getResults())
      if (isa<MemRefType>(res.getType()))
        memrefs.push_back(res);
    // Skip over any memref results used by other than air.channel.put/get ops
    // in loops.
    if (llvm::any_of(memrefs, [](Value v) {
          return llvm::any_of(v.getUsers(), [](Operation *user) {
            return isa<air::ChannelInterface>(user) &&
                   !isa<scf::ForOp>(user->getParentOp());
          });
        }))
      continue;
    alloc_dealloc_execs.push_back(std::make_pair(execOp, nullptr));
  }
  for (auto execOp : region->getOps<air::ExecuteOp>()) {
    if (llvm::none_of(execOp.getChildOps(), [](Operation &child_op) {
          return isa<memref::DeallocOp>(child_op);
        }))
      continue;
    auto dealloc =
        dyn_cast_if_present<memref::DeallocOp>(execOp.getChildOps().front());
    for (auto &pair : alloc_dealloc_execs) {
      if (dealloc.getMemref() == pair.first.getResult(1)) {
        pair.second = execOp;
      }
    }
  }
  // Get roots to perfectly nested scf.for loops.
  auto getNumChannelPutsGetsInBlock = [](Block *block) {
    return (int)llvm::range_size(block->getOps<air::ChannelInterface>());
  };
  auto getNumUniqueChannelsInBlock = [](Block *block) {
    llvm::SmallSet<std::string, 1> chanNamesInBlock;
    for (auto chanOp : block->getOps<air::ChannelInterface>())
      chanNamesInBlock.insert(chanOp.getChanName().str());
    return (int)chanNamesInBlock.size();
  };
  std::function<void(Block *, SmallVector<scf::ForOp> &, int, int)>
      getPerfectlyNestedForInForBody;
  getPerfectlyNestedForInForBody = [&](Block *body,
                                       SmallVector<scf::ForOp> &forOpNest,
                                       int max_depth, int curr_depth) {
    if (max_depth >= 0 && curr_depth >= max_depth)
      return;
    for (auto forOp : body->getOps<scf::ForOp>()) {
      if (getNumUniqueChannelsInBlock(forOp.getBody()) <= 1 &&
          hasNImpureOps(
              forOp.getBody(),
              std::max(getNumChannelPutsGetsInBlock(forOp.getBody()), 1)) &&
          air::getStaticScfForTripCountAsInt(forOp)) {
        forOpNest.push_back(forOp);
        getPerfectlyNestedForInForBody(forOp.getBody(), forOpNest, max_depth,
                                       ++curr_depth);
      }
    }
    return;
  };
  SmallVector<SmallVector<scf::ForOp>> perfectlyNestedForBands;
  for (auto forOp : region->getOps<scf::ForOp>()) {
    // Conditions for candicate scf.for op for fusion: (1) has at most 1
    // unique channels operating in the block, (2) is either perfectly nested,
    // or contains only channel ops, (3) is static for loop.
    if (getNumUniqueChannelsInBlock(forOp.getBody()) <= 1 &&
        hasNImpureOps(
            forOp.getBody(),
            std::max(getNumChannelPutsGetsInBlock(forOp.getBody()), 1)) &&
        air::getStaticScfForTripCountAsInt(forOp)) {
      SmallVector<scf::ForOp> newForOpNest = {forOp};
      getPerfectlyNestedForInForBody(forOp.getBody(), newForOpNest, maxDepth,
                                     1);
      perfectlyNestedForBands.push_back(newForOpNest);
    }
  }
  if (perfectlyNestedForBands.empty())
    return failure();
  if (fuseWithAllocDeallocs && alloc_dealloc_execs.empty())
    return failure();

  // From the loop bands, get fusable scf.for for loop bands.
  SmallVector<SmallVector<scf::ForOp>> equalIterationForOps;
  SmallVector<scf::ForOp> equalIterFirstBand = perfectlyNestedForBands.front();
  equalIterationForOps.push_back(equalIterFirstBand);
  for (unsigned i = 1; i < perfectlyNestedForBands.size(); i++) {
    if (perfectlyNestedForBands[i].size() != equalIterFirstBand.size())
      continue;
    if (llvm::all_of(
            llvm::zip_equal(equalIterFirstBand, perfectlyNestedForBands[i]),
            [&](std::tuple<scf::ForOp, scf::ForOp> pair) {
              int lb = *getConstantIntValue(std::get<0>(pair).getLowerBound());
              int ub = *getConstantIntValue(std::get<0>(pair).getUpperBound());
              int step = *getConstantIntValue(std::get<0>(pair).getStep());
              int band_step = *getConstantIntValue(std::get<1>(pair).getStep());
              int band_lb =
                  *getConstantIntValue(std::get<1>(pair).getLowerBound());
              int band_ub =
                  *getConstantIntValue(std::get<1>(pair).getUpperBound());
              if (band_lb == lb && band_ub == ub && band_step == step) {
                return true;
              } else if (band_lb == lb && band_ub == ub &&
                         llvm::mod(std::max(band_step, step),
                                   std::min(band_step, step)) == 0) {
                // If scf.for loops are not identical, but tilable to having
                // identical roots.
                if (simpleScfForLoopTiling(std::get<1>(pair), step, band_step))
                  return true;
              }
              return false;
            }))
      equalIterationForOps.push_back(perfectlyNestedForBands[i]);
  }
  if (equalIterationForOps.empty())
    return failure();

  // Folding memref.alloc / dealloc ops into fused loop.
  SmallVector<scf::ForOp> fusableForOps;
  for (auto forOpNest : equalIterationForOps) {
    auto nestBack = forOpNest.back();
    if (!fuseWithAllocDeallocs) {
      fusableForOps.push_back(nestBack);
      continue;
    }
    // If fuseWithAllocDeallocs, check whether the loop is using any memrefs
    // with alloc/dealloc hoisted.
    SetVector<Value> vals;
    getUsedValuesDefinedAbove(nestBack.getRegion(), vals);
    if (llvm::any_of(alloc_dealloc_execs,
                     [&](std::pair<air::ExecuteOp, air::ExecuteOp> exec_pair) {
                       return llvm::is_contained(vals,
                                                 exec_pair.first->getResult(1));
                     }))
      fusableForOps.push_back(nestBack);
  }
  if (fusableForOps.size() <= 1)
    return failure();

  rewriter.setInsertionPointAfter(equalIterationForOps.back().front());
  auto new_loop_op_init_arg =
      air::WaitAllOp::create(rewriter, loc, air::AsyncTokenType::get(ctx),
                             SmallVector<Value>{})
          .getAsyncToken();
  scf::ForOp new_loop_op = nullptr; // Inner-most newly created scf.for op.
  for (unsigned i = 0; i < equalIterFirstBand.size(); i++) {
    new_loop_op = scf::ForOp::create(rewriter, rewriter.getUnknownLoc(),
                                     equalIterFirstBand[i].getLowerBound(),
                                     equalIterFirstBand[i].getUpperBound(),
                                     equalIterFirstBand[i].getStep(),
                                     SmallVector<Value>{new_loop_op_init_arg});
    if (i > 0) {
      // Create scf.yield for perfectly nested scf.for.
      scf::YieldOp::create(rewriter, loc,
                           air::getAsyncTokenFromOp(new_loop_op));
    }
    // Dive in.
    rewriter.setInsertionPointToStart(new_loop_op.getBody());
    new_loop_op_init_arg =
        air::getLoopCarriedTokenFromScfOp(new_loop_op, "argument");
  }
  IRMapping remap;

  // Loop fusion.
  auto getParentScfForNest = [](Operation *op) {
    SmallVector<scf::ForOp> forNest;
    if (auto forOp = dyn_cast_if_present<scf::ForOp>(op))
      forNest.push_back(forOp);
    scf::ForOp parent = dyn_cast_if_present<scf::ForOp>(op->getParentOp());
    while (parent) {
      forNest.push_back(parent);
      parent = dyn_cast_if_present<scf::ForOp>(parent->getParentOp());
    }
    return forNest;
  };
  for (auto forOp : fusableForOps) {
    for (std::tuple<scf::ForOp, scf::ForOp> pair : llvm::zip_equal(
             getParentScfForNest(forOp), getParentScfForNest(new_loop_op))) {
      remap.map(std::get<0>(pair).getInductionVar(),
                std::get<1>(pair).getInductionVar());
      for (unsigned i = 0; i < std::get<0>(pair).getRegionIterArgs().size();
           i++)
        remap.map(std::get<0>(pair).getRegionIterArgs()[i],
                  std::get<1>(pair).getRegionIterArgs()[i]);
    }
    // Preserve the original outermost scf.for's iter_arg.
    for (unsigned i = 0; i < forOp.getRegionIterArgs().size(); i++)
      if (forOp.getInitArgs()[i].getParentRegion()->isProperAncestor(
              forOp->getParentRegion()))
        remap.map(forOp.getRegionIterArgs()[i], forOp.getInitArgs()[i]);
    rewriter.setInsertionPointToEnd(new_loop_op.getBody());
    // Clone ops
    for (auto &child_op : forOp.getBody()->without_terminator())
      rewriter.clone(child_op, remap);
  }

  // Erase original scf.for ops.
  for (auto forOp : fusableForOps) {
    auto fusableBandHead = getParentScfForNest(forOp).back();
    for (unsigned i = 0; i < fusableBandHead.getNumResults(); i++) {
      fusableBandHead.getResult(i).replaceAllUsesWith(new_loop_op.getResult(i));
    }
    rewriter.eraseOp(fusableBandHead);
  }

  // The fused loop sits after the last loop it replaces, so an op between two
  // of the replaced loops that waits on one of them now precedes the value it
  // uses. Sink such ops, and whatever they feed, below the fused loop.
  {
    Operation *fusedHead = getParentScfForNest(new_loop_op).back();
    Block *fusedBlock = fusedHead->getBlock();
    SetVector<Operation *> sunk;
    SmallVector<Operation *> worklist = {fusedHead};
    while (!worklist.empty()) {
      Operation *def = worklist.pop_back_val();
      for (Operation *user : def->getUsers()) {
        Operation *ancestor = fusedBlock->findAncestorOpInBlock(*user);
        if (ancestor && ancestor != fusedHead &&
            ancestor->isBeforeInBlock(fusedHead) && sunk.insert(ancestor))
          worklist.push_back(ancestor);
      }
    }
    SmallVector<Operation *> ordered = sunk.takeVector();
    llvm::sort(ordered, [](Operation *a, Operation *b) {
      return a->isBeforeInBlock(b);
    });
    Operation *anchor = fusedHead;
    for (Operation *op : ordered) {
      op->moveAfter(anchor);
      anchor = op;
    }
  }

  // Fuse allocs and deallocs into the created scf.for loop.
  if (fuseWithAllocDeallocs)
    (void)fuseAllocDeallocExecsIntoBlock(new_loop_op.getBody(), rewriter, remap,
                                         alloc_dealloc_execs);

  // Scf.yield op.
  rewriter.setInsertionPointToEnd(new_loop_op.getBody());
  SmallVector<Value> yield_dep_list;
  for (auto &child_op : new_loop_op.getBody()->getOperations()) {
    if (!child_op.getResults().empty()) {
      if (isa<air::AsyncTokenType>(child_op.getResult(0).getType()) &&
          child_op.getResult(0).getUsers().empty()) {
        yield_dep_list.push_back(child_op.getResult(0));
      }
    }
  }
  auto wa_op = air::WaitAllOp::create(
      rewriter, loc, air::AsyncTokenType::get(ctx), yield_dep_list);
  scf::YieldOp::create(rewriter, loc, wa_op.getAsyncToken());

  // Map from channel.put (or any parent scf.for op) to dependent channel.get.
  std::vector<Operation *> put_parents;
  std::map<Operation *, Operation *> put_get_mapping;
  new_loop_op.walk([&](air::ChannelPutOp putOp) {
    air::ChannelGetOp getOp = nullptr;
    for (auto user : putOp.getMemref().getUsers())
      if (auto get_user = dyn_cast_if_present<air::ChannelGetOp>(user))
        getOp = get_user;
    Operation *put_parent =
        new_loop_op.getBody()->findAncestorOpInBlock(*putOp);
    Operation *get_parent = getOp;
    if (!get_parent) {
      if (fuseWithAllocDeallocs)
        putOp->emitOpError(
            "is producing data for memref in the fused scf.for loop, but no "
            "consumer is found for this data within the fused loop. This "
            "likely indicates a failure in the compiler pass.");
      return;
    }
    get_parent = new_loop_op.getBody()->findAncestorOpInBlock(*getOp);
    put_get_mapping[put_parent] = get_parent;
    put_parents.push_back(put_parent);
  });
  for (auto put_parent : put_parents) {
    auto get_parent = put_get_mapping[put_parent];
    if (put_parent == get_parent)
      continue;
    if (put_parent->isBeforeInBlock(get_parent))
      put_parent->moveAfter(get_parent);
    Value get_parent_token = air::getAsyncTokenFromOp(get_parent);
    for (unsigned i = 0; i < put_parent->getNumOperands(); i++)
      if (get_parent_token &&
          isa<AsyncTokenType>(put_parent->getOperand(i).getType())) {
        put_parent->getOpOperand(i).assign(get_parent_token);
      }
  }

  return success();
}

struct AIRLaunchLoopFusionPattern : public OpRewritePattern<air::LaunchOp> {
  using OpRewritePattern<air::LaunchOp>::OpRewritePattern;

  AIRLaunchLoopFusionPattern(MLIRContext *ctx) : OpRewritePattern(ctx) {}

  LogicalResult matchAndRewrite(air::LaunchOp op,
                                PatternRewriter &rewriter) const override {
    return fuseLoopsInRegion(&op.getRegion(), rewriter,
                             /*fuseWithAllocDeallocs*/ false, /*maxDepth*/ -1);
  }

private:
};

struct AIRSegmentLoopFusionPattern : public OpRewritePattern<air::SegmentOp> {
  using OpRewritePattern<air::SegmentOp>::OpRewritePattern;

  AIRSegmentLoopFusionPattern(MLIRContext *ctx) : OpRewritePattern(ctx) {}

  LogicalResult matchAndRewrite(air::SegmentOp op,
                                PatternRewriter &rewriter) const override {
    return fuseLoopsInRegion(&op.getRegion(), rewriter);
  }

private:
};

// A pass which performs loop fusion within air.segment op's region.
class AIRLoopFusion
    : public xilinx::air::impl::AIRLoopFusionBase<AIRLoopFusion> {

public:
  AIRLoopFusion() = default;
  AIRLoopFusion(const AIRLoopFusion &pass) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect, air::airDialect>();
  }

  void runPreProcPatterns(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();
    RewritePatternSet patterns(&getContext());
    patterns
        .insert<CanonicalizeAffineApplyOnLoopInductionVar, UnrollScfParallel>(
            ctx);
    air::WaitAllOp::getCanonicalizationPatterns(patterns, ctx);
    air::ExecuteOp::getCanonicalizationPatterns(patterns, ctx);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  void runPostProcPatterns(func::FuncOp funcOp) {
    MLIRContext *ctx = funcOp.getContext();
    RewritePatternSet patterns(&getContext());
    patterns.insert<ShrinkMemrefSizesByAccessPattern,
                    UpdateSubViewOutputTypeAfterMemrefShrinkage,
                    UpdateExpandShapeTypeAfterMemrefShrinkage,
                    UpdateCollapseShapeTypeAfterMemrefShrinkage>(ctx);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
    // Update func.call declaration post memref shrinkage
    SmallVector<memref::AllocOp> shrunkMemallocs;
    funcOp.walk([&](memref::AllocOp op) {
      if (op->hasAttr("air.shrinkage"))
        shrunkMemallocs.push_back(op);
    });

    // Find indirect funcCall users of memref.
    auto getFuncCallIndirUser = [](Operation *u,
                                   SmallVector<func::CallOp> &funcCalls) {
      if (auto funcCall = dyn_cast_if_present<func::CallOp>(u))
        funcCalls.push_back(funcCall);
      else if (auto subview = dyn_cast_if_present<memref::SubViewOp>(u)) {
        for (auto subViewUser : subview.getResult().getUsers())
          if (auto funcCall = dyn_cast_if_present<func::CallOp>(subViewUser))
            funcCalls.push_back(funcCall);
      }
    };

    SmallVector<func::CallOp> funcCalls;
    for (auto alloc : shrunkMemallocs) {
      Value memref = alloc.getMemref();
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(alloc->getParentOp()))
        memref = exec.getResult(1);
      for (auto user : memref.getUsers()) {
        getFuncCallIndirUser(user, funcCalls);
        if (auto herdOp = dyn_cast_if_present<air::HerdOp>(user)) {
          auto herdArg = herdOp.getTiedKernelArgument(memref);
          if (!herdArg)
            continue;
          for (auto userInHerd : herdArg.getUsers())
            getFuncCallIndirUser(userInHerd, funcCalls);
        }
      }
    }
    for (auto funcCall : funcCalls)
      updateFuncOpInputTypesFromCall(funcCall);
  }

  void runOnOperation() override {
    // A module pass, though it fuses one function at a time: it updates the
    // declaration a func.call reaches, which other functions may call too.
    SmallVector<func::FuncOp> funcs(getOperation().getOps<func::FuncOp>());
    for (func::FuncOp f : funcs)
      runOnFunction(f);
  }

  void runOnFunction(func::FuncOp func) {
    runPreProcPatterns(func);
    RewritePatternSet patterns(func.getContext());
    if (clFusionScope == "segment")
      patterns.insert<AIRSegmentLoopFusionPattern>(func.getContext(), false);
    else if (clFusionScope == "launch")
      patterns.insert<AIRLaunchLoopFusionPattern>(func.getContext(), false);
    else if (clFusionScope == "all")
      patterns.insert<AIRSegmentLoopFusionPattern, AIRLaunchLoopFusionPattern>(
          func.getContext(), false);
    else {
      emitError(func.getLoc(), "Unknown fusion-scope for -air-loop-fusion. "
                               "Must be one of [segment, launch, all].");
      signalPassFailure();
    }
    (void)applyPatternsGreedily(func, std::move(patterns));
    runPostProcPatterns(func);
    func.walk([&](memref::AllocOp op) { op->removeAttr("air.shrinkage"); });
  }

private:
  void updateFuncOpInputTypesFromCall(func::CallOp callOp) const {
    // Fetch name.
    StringRef fnName = callOp.getCallee();
    auto fnDecl = dyn_cast_or_null<func::FuncOp>(SymbolTable::lookupSymbolIn(
        callOp->getParentOfType<ModuleOp>(), fnName));
    if (!fnDecl) {
      callOp->emitOpError("expected function declaration");
      return;
    }

    // Update function's argument types.
    auto functionType = fnDecl.getFunctionType();
    auto newArgTypes = llvm::to_vector<6>(callOp.getOperandTypes());
    auto newFunctionType = FunctionType::get(fnDecl.getContext(), newArgTypes,
                                             functionType.getResults());
    fnDecl.setType(newFunctionType);
  }
};

// Air launch is converted to scf for loop nest here, so as to enable
// compile-time shim dma bd optimizations.
struct AIRLaunchToScfForPattern : public OpRewritePattern<air::LaunchOp> {
  using OpRewritePattern<air::LaunchOp>::OpRewritePattern;

  AIRLaunchToScfForPattern(MLIRContext *ctx) : OpRewritePattern(ctx) {}

  LogicalResult matchAndRewrite(air::LaunchOp launch,
                                PatternRewriter &rewriter) const override {
    if (launch->hasAttr("dummyLaunch"))
      return failure(); // Ignore dummy launch having no iteration space
    auto loc = launch->getLoc();
    auto context = rewriter.getContext();

    // Create a dummy single-iteration air launch op in place of the original
    // launch, to preserve the original launch's region which represents the
    // lifetime of all hardware inside it.
    auto dummyLaunch = air::LaunchOp::create(
        rewriter, loc, /*async_dependencies*/ SmallVector<Value>(),
        /*sizes*/ SmallVector<Value>(), launch.getKernelOperands(),
        /*is_async*/ true);
    dummyLaunch->setAttrs(launch->getDiscardableAttrDictionary());
    dummyLaunch->setAttr("dummyLaunch", BoolAttr::get(context, true));
    rewriter.setInsertionPointToStart(&dummyLaunch.getBody().front());

    SmallVector<Value> lbs, ubs, steps;
    auto c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    auto c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);

    // make scf.for loop nest to replace air.launch
    for (auto d : launch.getSizeOperands()) {
      lbs.push_back(c0);
      auto const_d = getConstantIntValue(d);
      ubs.push_back(arith::ConstantIndexOp::create(rewriter, loc, *const_d));
      steps.push_back(c1);
    }
    if (lbs.empty()) {
      lbs.push_back(c0);
      ubs.push_back(c1);
      steps.push_back(c1);
    }

    SmallVector<Value> ivs;
    Block *body = nullptr;

    // Serialize launch into scf.for.
    SmallVector<Value> iterArgs;
    if (air::isAsyncOp(launch)) {
      auto waitAll = air::WaitAllOp::create(rewriter, loc,
                                            air::AsyncTokenType::get(context),
                                            SmallVector<Value>{});
      iterArgs.push_back(waitAll.getAsyncToken());
    }
    for (unsigned i = 0; i < lbs.size(); i++) {
      auto scfFor =
          scf::ForOp::create(rewriter, loc, lbs[i], ubs[i], steps[i], iterArgs);
      if (i != 0 && scfFor->getNumResults())
        scf::YieldOp::create(rewriter, loc, scfFor->getResults());
      iterArgs.clear();
      for (auto v : scfFor.getRegionIterArgs())
        iterArgs.push_back(v);
      body = scfFor.getBody();
      ivs.push_back(scfFor.getInductionVar());
      rewriter.setInsertionPointToStart(scfFor.getBody());
    }

    IRMapping remap;

    // map launch iteration space to scf.for loop nest's ivs
    for (auto p : llvm::zip(launch.getIds(), ivs))
      remap.map(std::get<0>(p), std::get<1>(p));

    // map launch size to scf.for loop nest's upper bounds
    for (auto p : llvm::zip(launch.getSizeOperands(), ubs))
      remap.map(std::get<0>(p), std::get<1>(p));

    // remap isolated from above launch arguments
    for (unsigned i = 0; i < launch.getNumKernelOperands(); i++)
      remap.map(launch.getKernelArgument(i), dummyLaunch.getKernelArgument(i));

    // clone the body
    rewriter.setInsertionPointToStart(body);
    auto &launchOps = launch.getBody().front().getOperations();
    for (auto bi = launchOps.begin(), be = --launchOps.end(); bi != be; ++bi)
      rewriter.clone(*bi, remap);

    // Create scf.yield to terminate scf.for body.
    if (air::isAsyncOp(launch)) {
      OpBuilder::InsertionGuard guard(rewriter);
      auto wa = generateWaitAllToTerminateBlock(*body, rewriter,
                                                /*isBlocking*/ false);
      scf::YieldOp::create(rewriter, rewriter.getUnknownLoc(),
                           wa.getAsyncToken());
    }

    // replace output events with air.wait_all
    if (air::isAsyncOp(launch)) {
      rewriter.setInsertionPoint(launch);
      rewriter.replaceOpWithNewOp<air::WaitAllOp>(
          launch, air::AsyncTokenType::get(context),
          air::getAsyncDependenciesFromOp(launch));
    } else
      rewriter.eraseOp(launch);

    return success();
  }
};

// Re-establish an async drain token on a launch-scope scf.index_switch that
// selects per-iteration host feeds (a fused multi-iteration launch may wrap
// each iteration's L3->L2 feeds in an scf.index_switch). air-dependency
// async-converts it,
// but a subsequent canonicalize drops the switch's unused async-token result --
// trapping the branch feeds' tokens inside its regions, so the launch-block
// drain (generateWaitAllToTerminateBlock, later folded into air.launch_end)
// finds no dangling token and the launch_end marker is never built. Without
// air.launch_end the fused launch is not detected as multi-iteration
// (markDevicesNeedingLockReset) so no per-wave boundary/pacing is emitted.
// Rebuild the switch with a trailing !air.async.token result whose regions each
// yield a wait_all over their dangling tokens, so the scf.for conversion below
// threads it into the loop-carried drain. Shares the switch rebuild with
// air-dependency's convertScfIndexSwitchToAsync via
// air::rebuildIndexSwitchWithTrailingAsyncToken.
// A branch that already yields a drain token also waits on the tokens of the
// branches nested in it that were just given one (`fresh`), which nothing in
// its regions uses yet.
static void absorbNestedDrains(Operation *branch,
                               const llvm::DenseSet<Value> &fresh,
                               OpBuilder &b) {
  for (Region &r : branch->getRegions()) {
    if (r.empty())
      continue;
    Block &blk = r.front();
    SmallVector<Value> dangling;
    for (Operation &o : blk.without_terminator())
      for (Value res : o.getResults())
        if (fresh.contains(res) && res.use_empty())
          dangling.push_back(res);
    if (dangling.empty())
      continue;
    Operation *term = blk.getTerminator();
    OpOperand &drain = term->getOpOperand(term->getNumOperands() - 1);
    dangling.insert(dangling.begin(), drain.get());
    b.setInsertionPoint(term);
    drain.set(air::WaitAllOp::create(
                  b, branch->getLoc(),
                  air::AsyncTokenType::get(branch->getContext()), dangling)
                  .getAsyncToken());
  }
}

static scf::IndexSwitchOp restoreIndexSwitchDrainToken(scf::IndexSwitchOp sw,
                                                       OpBuilder &b) {
  auto tokTy = air::AsyncTokenType::get(sw.getContext());
  // Already async: nothing to do.
  if (sw.getNumResults() &&
      isa<air::AsyncTokenType>(sw.getResult(sw.getNumResults() - 1).getType()))
    return sw;
  // Only rebuild if some region actually holds a dangling async token.
  auto regionHasDanglingToken = [](Region &r) {
    if (r.empty())
      return false;
    for (Operation &o : r.front().without_terminator())
      for (Value res : o.getResults())
        if (isa<air::AsyncTokenType>(res.getType()) && res.use_empty())
          return true;
    return false;
  };
  if (llvm::none_of(sw->getRegions(),
                    [&](Region &r) { return regionHasDanglingToken(r); }))
    return sw;

  // The rebuild leaves each region's old yield behind: keep what it yielded.
  SmallVector<SmallVector<Value>> oldYields;
  for (Region &r : sw->getRegions())
    oldYields.emplace_back(
        r.empty()
            ? SmallVector<Value>{}
            : SmallVector<Value>(r.front().getTerminator()->getOperands()));
  // Shared rebuild (new switch + trailing async token + region splice + RAUW);
  // this caller then populates each region's wait_all yield and erases sw.
  auto newSw = air::rebuildIndexSwitchWithTrailingAsyncToken(b, sw);
  // Terminate each region with a yield of a wait_all over its dangling tokens.
  for (auto [nR, kept] : llvm::zip_equal(newSw->getRegions(), oldYields)) {
    if (nR.empty())
      b.createBlock(&nR);
    Block &blk = nR.front();
    SmallVector<Value> dangling;
    for (Operation &o : blk.without_terminator())
      for (Value res : o.getResults())
        if (isa<air::AsyncTokenType>(res.getType()) && res.use_empty())
          dangling.push_back(res);
    SmallVector<Value> yieldVals(kept);
    b.setInsertionPointToEnd(&blk);
    auto wa = air::WaitAllOp::create(b, sw.getLoc(), tokTy, dangling);
    yieldVals.push_back(wa.getResult(0));
    scf::YieldOp::create(b, sw.getLoc(), yieldVals);
  }
  // The helper already RAUW'd the original results onto newSw.
  sw.erase();
  return newSw;
}

// The same for a launch-scope scf.if: a branch on the launch's iteration (a
// launch whose waves run one of two kinds of feeds, e.g. air.api's ops.branch)
// loses its token result to the same canonicalize, and a drain in it is then
// never awaited -- its BD is not released and the dispatch can finish before
// the drain does. Rebuild it with a trailing !air.async.token result, each
// branch yielding a wait_all over its dangling tokens; a missing else yields
// an empty wait_all.
static scf::IfOp restoreIfDrainToken(scf::IfOp ifOp, OpBuilder &b) {
  auto tokTy = air::AsyncTokenType::get(ifOp.getContext());
  if (ifOp.getNumResults() &&
      isa<air::AsyncTokenType>(
          ifOp.getResult(ifOp.getNumResults() - 1).getType()))
    return ifOp;
  auto dangling = [](Block *blk) {
    SmallVector<Value> tokens;
    if (!blk)
      return tokens;
    for (Operation &o : blk->without_terminator())
      for (Value res : o.getResults())
        if (isa<air::AsyncTokenType>(res.getType()) && res.use_empty())
          tokens.push_back(res);
    return tokens;
  };
  if (dangling(ifOp.thenBlock()).empty() && dangling(ifOp.elseBlock()).empty())
    return ifOp;

  SmallVector<Type> resTys(ifOp.getResultTypes());
  resTys.push_back(tokTy);
  b.setInsertionPoint(ifOp);
  auto newIf = scf::IfOp::create(b, ifOp.getLoc(), resTys, ifOp.getCondition(),
                                 /*withElseRegion=*/true);
  if (auto attr =
          ifOp->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
    newIf->setAttr(SymbolTable::getSymbolAttrName(), attr);
  for (auto [oldBlk, newBlk] :
       {std::pair{ifOp.thenBlock(), newIf.thenBlock()},
        std::pair{ifOp.elseBlock(), newIf.elseBlock()}}) {
    SmallVector<Value> yieldVals;
    if (oldBlk) {
      auto y = cast<scf::YieldOp>(oldBlk->getTerminator());
      yieldVals.append(y.getOperands().begin(), y.getOperands().end());
      newBlk->getOperations().splice(newBlk->end(), oldBlk->getOperations(),
                                     oldBlk->begin(), Block::iterator(y));
    }
    SmallVector<Value> tokens = dangling(newBlk);
    b.setInsertionPointToEnd(newBlk);
    auto wa = air::WaitAllOp::create(b, ifOp.getLoc(), tokTy, tokens);
    yieldVals.push_back(wa.getResult(0));
    scf::YieldOp::create(b, ifOp.getLoc(), yieldVals);
  }
  for (auto [o, n] : llvm::zip(ifOp.getResults(), newIf.getResults()))
    o.replaceAllUsesWith(n);
  ifOp.erase();
  return newIf;
}

// Channel declarations whose data reaches a herd that also consumes a
// broadcast channel.
//
// Such a herd advances all of the broadcast's destinations in lockstep, and
// that couples every other feed landing in it: the feeds must be issued
// round-major and kept under backpressure, or one channel over-commits its
// in-flight BDs while its siblings starve and the schedule deadlocks. A feed
// landing only in herds with no broadcast consumer has no such sibling to stay
// in step with, and is free to run fire-and-free.
//
// Reachability is a fixpoint over the channel graph rather than a single hop:
// a shim feed is normally consumed at L2 and re-emitted on another channel
// before it ever reaches a herd (e.g. inW* -> memtile -> wL2ToL1 -> herd), so
// an edge C -> D exists whenever a get on C fills a buffer that a put on D
// then reads.
static llvm::SmallPtrSet<Operation *, 16>
findLockstepCoupledChannels(func::FuncOp func) {
  auto declOf = [](air::ChannelGetOp g) {
    return air::getChannelDeclarationThroughSymbol(
        cast<air::ChannelInterface>(g.getOperation()));
  };

  // Seed: herds holding a get on a broadcast channel.
  llvm::SmallPtrSet<Operation *, 4> lockstepHerds;
  func.walk([&](air::ChannelGetOp g) {
    auto decl = declOf(g);
    if (!decl || !decl.isBroadcast())
      return;
    if (auto herd = g->getParentOfType<air::HerdOp>())
      lockstepHerds.insert(herd.getOperation());
  });

  llvm::SmallPtrSet<Operation *, 16> coupled;
  SmallVector<Operation *> worklist;
  // Edges, reversed for propagation: producer channel <- consumer channel.
  llvm::DenseMap<Operation *, llvm::SmallPtrSet<Operation *, 4>> feeders;
  func.walk([&](air::ChannelGetOp g) {
    auto decl = declOf(g);
    if (!decl)
      return;
    if (auto herd = g->getParentOfType<air::HerdOp>())
      if (lockstepHerds.contains(herd.getOperation()) &&
          coupled.insert(decl.getOperation()).second)
        worklist.push_back(decl.getOperation());
    // The buffer this get fills is re-emitted by any put that reads it.
    for (auto *user : g.getDstMemref().getUsers()) {
      auto put = dyn_cast<air::ChannelPutOp>(user);
      if (!put)
        continue;
      if (auto downstream = air::getChannelDeclarationThroughSymbol(
              cast<air::ChannelInterface>(put.getOperation())))
        feeders[downstream.getOperation()].insert(decl.getOperation());
    }
  });

  while (!worklist.empty()) {
    Operation *decl = worklist.pop_back_val();
    auto it = feeders.find(decl);
    if (it == feeders.end())
      continue;
    for (Operation *upstream : it->second)
      if (coupled.insert(upstream).second)
        worklist.push_back(upstream);
  }
  return coupled;
}

static void foldChannelPutChains(Region *region, air::MemorySpace space,
                                 const DmaBdLimits &limits);

// A loop with a run-time trip count, holding one transfer of an L3 buffer,
// folds into a dim of that size (AIRSpecializeChannelWrapAndStrideInScfFor),
// which holds only for a positive count: a descriptor cannot be of length
// zero. So the loop, with the static loops around it that do nothing else,
// runs only when its trip count is positive; otherwise the nest yields its
// inits, as it would with no trip. The pattern folds such a loop only under
// this guard. Returns the guards.
static SmallVector<scf::IfOp> guardRunTimeLoops(Region *region) {
  SmallVector<scf::IfOp> guards;
  SmallVector<scf::ForOp> loops;
  region->walk([&](scf::ForOp loop) {
    if (loop->getParentOfType<air::SegmentOp>() ||
        loop->getParentOfType<air::HerdOp>() ||
        air::getStaticScfForTripCountAsInt(loop) ||
        !getConstantIntValue(loop.getLowerBound()) ||
        !getConstantIntValue(loop.getStep()) ||
        *getConstantIntValue(loop.getStep()) <= 0 || loop.getUnsignedCmp() ||
        !air::hasNImpureOps(loop.getBody(), 1) ||
        llvm::range_size(loop.getBody()->getOps<air::ChannelInterface>()) != 1)
      return;
    auto chan = *loop.getBody()->getOps<air::ChannelInterface>().begin();
    auto memTy = dyn_cast<BaseMemRefType>(chan.getMemref().getType());
    if (!memTy || !air::isL3(memTy))
      return;
    loops.push_back(loop);
  });
  for (scf::ForOp loop : loops) {
    scf::ForOp nest = loop;
    // Not above a loop of run-time trip count: that loop may run while this
    // one runs no trip, and stays a loop that the guard would be dropped for.
    while (auto parent = dyn_cast<scf::ForOp>(nest->getParentOp())) {
      if (!air::getStaticScfForTripCountAsInt(parent) ||
          !air::hasNImpureOps(parent.getBody(), 1) ||
          !parent.isDefinedOutsideOfLoop(loop.getLowerBound()) ||
          !parent.isDefinedOutsideOfLoop(loop.getUpperBound()))
        break;
      nest = parent;
    }
    OpBuilder b(nest);
    Location loc = loop.getLoc();
    auto toIndex = [&](Value v) -> Value {
      if (v.getType().isIndex())
        return v;
      return arith::IndexCastOp::create(b, loc, b.getIndexType(), v);
    };
    Value runs = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt,
                                       toIndex(loop.getUpperBound()),
                                       toIndex(loop.getLowerBound()));
    auto ifOp = scf::IfOp::create(b, loc, nest.getResultTypes(), runs,
                                  /*withElseRegion=*/nest.getNumResults() > 0);
    OpBuilder thenB = ifOp.getThenBodyBuilder();
    if (nest.getNumResults()) {
      nest->replaceAllUsesWith(ifOp.getResults());
      nest->moveBefore(thenB.getInsertionBlock(), thenB.getInsertionPoint());
      scf::YieldOp::create(thenB, loc, nest.getResults());
      OpBuilder elseB = ifOp.getElseBodyBuilder();
      scf::YieldOp::create(elseB, loc, nest.getInitArgs());
    } else {
      nest->moveBefore(ifOp.thenBlock()->getTerminator());
    }
    guards.push_back(ifOp);
  }
  return guards;
}

// Removes the guards of guardRunTimeLoops around loops that did not fold: a
// loop that stays a loop runs no trip when its count is not positive.
static void dropGuardsOfUnfoldedLoops(ArrayRef<scf::IfOp> guards) {
  for (scf::IfOp ifOp : guards) {
    bool unfolded = false;
    ifOp.getThenRegion().walk([&](scf::ForOp loop) {
      unfolded |= !air::getStaticScfForTripCountAsInt(loop).has_value();
    });
    if (!unfolded)
      continue;
    Block *then = ifOp.thenBlock();
    auto yield = cast<scf::YieldOp>(then->getTerminator());
    ifOp->replaceAllUsesWith(yield.getOperands());
    for (Operation &op : llvm::make_early_inc_range(then->without_terminator()))
      op.moveBefore(ifOp);
    Operation *cond = ifOp.getCondition().getDefiningOp();
    ifOp->erase();
    // The condition's ops, now unused.
    SmallVector<Operation *> dead{cond};
    llvm::SmallPtrSet<Operation *, 4> erased;
    while (!dead.empty()) {
      Operation *op = dead.pop_back_val();
      if (!op || erased.contains(op) || !op->use_empty() ||
          !isMemoryEffectFree(op))
        continue;
      for (Value operand : op->getOperands())
        dead.push_back(operand.getDefiningOp());
      erased.insert(op);
      op->erase();
    }
  }
}

// An offset as a linear form of loop induction variables: one coefficient per
// variable that occurs, and a constant. std::nullopt if it is not linear in
// them, or depends on anything else.
struct LinearOffset {
  llvm::SmallDenseMap<Value, int64_t, 2> coefficients;
  int64_t constant = 0;
};
static std::optional<LinearOffset> getLinearOffset(OpFoldResult offset,
                                                   ArrayRef<scf::ForOp> loops) {
  LinearOffset form;
  if (auto c = getConstantIntValue(offset)) {
    form.constant = *c;
    return form;
  }
  Value v = cast<Value>(offset);
  auto isIv = [&](Value x) {
    return llvm::any_of(loops,
                        [&](scf::ForOp l) { return l.getInductionVar() == x; });
  };
  AffineMap map;
  ValueDimList operands;
  auto stop = [&](Value x, std::optional<int64_t>, ValueBoundsConstraintSet &) {
    return isIv(x);
  };
  if (failed(ValueBoundsConstraintSet::computeBound(
          map, operands, presburger::BoundType::EQ,
          ValueBoundsConstraintSet::Variable(v), stop)))
    return std::nullopt;
  std::vector<SmallVector<int64_t, 8>> flat;
  if (map.getNumResults() != 1 || failed(getFlattenedAffineExprs(map, &flat)) ||
      flat[0].size() != map.getNumInputs() + 1)
    return std::nullopt;
  for (auto [pos, operand] : llvm::enumerate(operands)) {
    if (!isIv(operand.first))
      return std::nullopt;
    if (flat[0][pos])
      form.coefficients[operand.first] += flat[0][pos];
  }
  form.constant = flat[0].back();
  return form;
}

// Whether the channel ops `ops`, in one loop body, touch pairwise disjoint
// elements of their buffers over all the iterations of `loops`. Proven only
// for the simplest case: ops on one buffer have the same static sizes and
// strides, the same offset in every dimension but one, and in that one
// offsets `a * iv + b_k` with one `a` and `iv` for all of them, whose blocks
// [b_k, b_k + size) are disjoint and together span no more than one step of
// `a * iv`, so that no trip's block of one op meets another trip's block of
// another (the tiles of a GEMM's C written one from each of several channels,
// say).
static bool channelOpsTouchDisjointElements(ArrayRef<air::ChannelInterface> ops,
                                            ArrayRef<scf::ForOp> loops) {
  for (unsigned i = 0; i < ops.size(); i++) {
    air::ChannelInterface a = ops[i];
    for (unsigned j = i + 1; j < ops.size(); j++) {
      air::ChannelInterface b = ops[j];
      // Two buffers are disjoint only as two allocations: arguments may be
      // one buffer passed twice.
      Value ra = air::resolveBufferRoot(a.getMemref());
      Value rb = air::resolveBufferRoot(b.getMemref());
      if (ra != rb) {
        if (!ra.getDefiningOp<memref::AllocOp>() ||
            !rb.getDefiningOp<memref::AllocOp>())
          return false;
        continue;
      }
      if (a.getMemref() != b.getMemref())
        return false;
      auto sizesA = getConstantIntValues(a.getMixedSizes());
      auto sizesB = getConstantIntValues(b.getMixedSizes());
      auto stridesA = getConstantIntValues(a.getMixedStrides());
      auto stridesB = getConstantIntValues(b.getMixedStrides());
      if (!sizesA || !sizesB || !stridesA || !stridesB || *sizesA != *sizesB ||
          *stridesA != *stridesB || sizesA->empty())
        return false;
      SmallVector<OpFoldResult> offA = a.getMixedOffsets();
      SmallVector<OpFoldResult> offB = b.getMixedOffsets();
      if (offA.size() != sizesA->size() || offB.size() != offA.size())
        return false;
      // The one dimension whose offsets differ.
      std::optional<unsigned> differ;
      for (unsigned d = 0; d < offA.size(); d++) {
        if (offA[d] == offB[d])
          continue;
        auto ca = getConstantIntValue(offA[d]),
             cb = getConstantIntValue(offB[d]);
        if (ca && cb && *ca == *cb)
          continue;
        if (differ)
          return false;
        differ = d;
      }
      if (!differ)
        return false;
      unsigned d = *differ;
      int64_t size = (*sizesA)[d];
      auto fa = getLinearOffset(offA[d], loops);
      auto fb = getLinearOffset(offB[d], loops);
      if (!fa || !fb || fa->coefficients != fb->coefficients ||
          fa->coefficients.size() > 1)
        return false;
      // The blocks of the two ops in one trip, and the span of every op's
      // block in that dimension, against the step of the shared offset.
      if (std::abs(fa->constant - fb->constant) < size)
        return false;
      if (fa->coefficients.empty())
        continue;
      Value iv = fa->coefficients.begin()->first;
      int64_t coefficient = fa->coefficients.begin()->second;
      int64_t lo = std::numeric_limits<int64_t>::max();
      int64_t hi = std::numeric_limits<int64_t>::min();
      for (air::ChannelInterface c : ops) {
        if (c.getMemref() != a.getMemref())
          continue;
        auto fc = getLinearOffset(c.getMixedOffsets()[d], loops);
        if (!fc || fc->coefficients != fa->coefficients)
          return false;
        lo = std::min(lo, fc->constant);
        hi = std::max(hi, fc->constant + size);
      }
      scf::ForOp loop = *llvm::find_if(
          loops, [&](scf::ForOp l) { return l.getInductionVar() == iv; });
      auto step = getConstantIntValue(loop.getStep());
      if (!step || hi - lo > std::abs(coefficient * *step))
        return false;
    }
  }
  return true;
}

// Splits a loop nest of the host that only moves data through a chain of
// channel ops on distinct channels, touching disjoint elements, into one nest
// per op, all started from the nest's start token and joined at its end.
// Hoisted together (air-dma-to-channel keeps a hierarchy's transfers on one
// buffer in one nest), each trip of the nest takes one transfer of each
// channel in turn, which a shim BD cannot express: the nest is unrolled into a
// task per transfer, and past a channel's queue depth the control program must
// wait on them one by one, in an order that has to match the producer's.
// Nothing orders transfers on distinct channels and elements but the chain,
// so each op gets a nest of its own that folds into BDs, and the channels
// run concurrently as they do in hardware. Ops that touch a common element (a
// read and its write-back) stay chained.
static void splitDisjointChannelChains(func::FuncOp func) {
  SmallVector<scf::ForOp> roots;
  func.walk([&](scf::ForOp forOp) {
    if (isa<air::LaunchOp, func::FuncOp>(forOp->getParentOp()))
      roots.push_back(forOp);
  });
  for (scf::ForOp root : roots) {
    SmallVector<scf::ForOp> loops;
    getPerfectlyNestedLoops(loops, root);
    // Every loop carries one async token and yields the one of the loop
    // inside it; the innermost yields the chain's last token.
    bool tokenNest = llvm::all_of(loops, [](scf::ForOp l) {
      return l.getNumRegionIterArgs() == 1 && l->getNumResults() == 1 &&
             isa<air::AsyncTokenType>(l->getResult(0).getType());
    });
    if (!tokenNest)
      continue;
    scf::ForOp inner = loops.back();
    SmallVector<air::ChannelInterface> chain;
    bool onlyChain = true;
    Value prev = inner.getRegionIterArgs().front();
    // Besides the token before it in the chain, an op may wait for the
    // nest's loop-carried tokens and for tokens from before the nest: those
    // each op keeps when the nest is split.
    auto isEntryToken = [&](Value t) {
      if (llvm::any_of(loops, [&](scf::ForOp l) {
            return l.getRegionIterArgs().front() == t;
          }))
        return true;
      Operation *def = t.getDefiningOp();
      return def ? !root->isAncestor(def)
                 : !root->isAncestor(
                       cast<BlockArgument>(t).getOwner()->getParentOp());
    };
    for (Operation &op : inner.getBody()->without_terminator()) {
      if (auto ch = dyn_cast<air::ChannelInterface>(&op)) {
        auto async = dyn_cast<air::AsyncOpInterface>(&op);
        if (!async || !async.getAsyncToken() ||
            !async.getAsyncToken().hasOneUse() ||
            !llvm::is_contained(async.getAsyncDependencies(), prev) ||
            !llvm::all_of(async.getAsyncDependencies(), [&](Value t) {
              return t == prev || isEntryToken(t);
            })) {
          onlyChain = false;
          break;
        }
        chain.push_back(ch);
        prev = async.getAsyncToken();
        continue;
      }
      if (!mlir::isPure(&op)) {
        onlyChain = false;
        break;
      }
    }
    auto yield = cast<scf::YieldOp>(inner.getBody()->getTerminator());
    if (!onlyChain || chain.size() < 2 || yield.getOperands().size() != 1 ||
        yield.getOperand(0) != prev)
      continue;
    // Distinct channels, and disjoint elements.
    llvm::SmallSet<std::pair<StringRef, SmallVector<int64_t>>, 4> channels;
    bool distinct = true;
    for (air::ChannelInterface ch : chain) {
      SmallVector<int64_t> indices;
      for (Value idx : ch.getIndices()) {
        auto c = getConstantIntValue(idx);
        if (!c) {
          distinct = false;
          break;
        }
        indices.push_back(*c);
      }
      if (!distinct || !channels.insert({ch.getChanName(), indices}).second) {
        distinct = false;
        break;
      }
    }
    if (!distinct || !channelOpsTouchDisjointElements(chain, loops))
      continue;

    // One clone of the nest per op, keeping only that op.
    OpBuilder b(root);
    SmallVector<Value> ends;
    for (unsigned k = 0; k < chain.size(); k++) {
      auto clone = cast<scf::ForOp>(b.clone(*root));
      SmallVector<scf::ForOp> cloneLoops;
      getPerfectlyNestedLoops(cloneLoops, clone);
      scf::ForOp cloneInner = cloneLoops.back();
      SmallVector<Operation *> ops;
      for (Operation &op : cloneInner.getBody()->without_terminator())
        if (isa<air::ChannelInterface>(op))
          ops.push_back(&op);
      Operation *keep = ops[k];
      // Drop the tokens of the other ops of the chain; keep the entry tokens.
      SmallVector<Value> deps;
      for (Value t : cast<air::AsyncOpInterface>(keep).getAsyncDependencies())
        if (!llvm::is_contained(ops, t.getDefiningOp()))
          deps.push_back(t);
      air::clearAsyncDependenciesOfAsyncOp(keep);
      for (Value t : deps)
        air::addAsyncDependencyIfNew(keep, t);
      air::addAsyncDependencyIfNew(keep,
                                   cloneInner.getRegionIterArgs().front());
      cloneInner.getBody()->getTerminator()->setOperand(
          0, cast<air::AsyncOpInterface>(keep).getAsyncToken());
      for (Operation *op : llvm::reverse(ops))
        if (op != keep)
          op->erase();
      ends.push_back(clone->getResult(0));
    }
    auto join = air::WaitAllOp::create(
        b, root.getLoc(), air::AsyncTokenType::get(root.getContext()), ends);
    root->getResult(0).replaceAllUsesWith(join.getAsyncToken());
    root->erase();
  }
}

// A pass which performs a series of scf.for loop splitting, fusion and
// specialization, with the goal of generating efficient shim dma block
// descriptors (BD).
class AIROptimizeShimDMABDs
    : public xilinx::air::impl::AIROptimizeShimDMABDsBase<
          AIROptimizeShimDMABDs> {

public:
  AIROptimizeShimDMABDs() = default;
  AIROptimizeShimDMABDs(const AIROptimizeShimDMABDs &pass) {}
  AIROptimizeShimDMABDs(
      const ::xilinx::air::AIROptimizeShimDMABDsOptions &options)
      : AIROptimizeShimDMABDsBase(options) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect, air::airDialect, AIE::AIEDialect,
                    mlir::affine::AffineDialect>();
  }

  void runOnOperation() override {
    // A module pass, though it optimizes one function at a time: deciding to
    // unroll a loop counts a channel's puts in the whole module, which a pass
    // run on other functions at the same time would be rewriting.
    SmallVector<func::FuncOp> funcs(getOperation().getOps<func::FuncOp>());
    for (func::FuncOp f : funcs)
      runOnFunction(f);
  }

  void runOnFunction(func::FuncOp func) {

    if (func.isExternal())
      return;

    auto ctx = &getContext();
    auto device = AIE::symbolizeAIEDevice(clDevice);
    if (!device) {
      func.emitOpError("Invalid aie.device option");
      signalPassFailure();
      return;
    }

    // AIE1 architecture doesn't support multi-dimensional dma bds. Tiling shim
    // dma for AIE1 does not optimize the schedule.
    if (isa<AIE::AIE1TargetModel>(AIE::getTargetModel(*device))) {
      // AIE1 has no multi-dimensional DMA at shim. No need to tile. Apply dma
      // folding and finish.
      applyAIRL3DmaFoldingPatterns(func, *device);
      return;
    }

    // Re-establish drain tokens on any sync launch-scope scf.index_switch
    // (mode-select host feeds) or scf.if before the launch is serialized into
    // scf.for, so AIRLaunchToScfForPattern's generateWaitAllToTerminateBlock
    // threads the branch-feed tokens into the loop-carried drain /
    // air.launch_end.
    {
      OpBuilder b(ctx);
      // Nested branches first: a rebuilt inner branch's token is then a
      // dangling token of the outer branch's region.
      SmallVector<Operation *> branchesToFix;
      func.walk([&](air::LaunchOp launch) {
        launch.getBody().walk([&](Operation *op) {
          if (!isa<scf::IndexSwitchOp, scf::IfOp>(op))
            return;
          for (Operation *p = op->getParentOp(); p != launch;
               p = p->getParentOp())
            if (!isa<scf::IndexSwitchOp, scf::IfOp>(p))
              return;
          branchesToFix.push_back(op);
        });
      });
      llvm::DenseSet<Value> fresh;
      for (Operation *op : branchesToFix) {
        bool async = op->getNumResults() &&
                     isa<air::AsyncTokenType>(
                         op->getResult(op->getNumResults() - 1).getType());
        if (async)
          absorbNestedDrains(op, fresh, b);
        Operation *rebuilt =
            isa<scf::IndexSwitchOp>(op)
                ? restoreIndexSwitchDrainToken(cast<scf::IndexSwitchOp>(op), b)
                      .getOperation()
                : restoreIfDrainToken(cast<scf::IfOp>(op), b).getOperation();
        if (!async && rebuilt != op)
          fresh.insert(rebuilt->getResult(rebuilt->getNumResults() - 1));
      }
    }

    // A nest of transfers on distinct channels and elements, chained only by
    // its tokens, becomes one nest per transfer, so each folds into BDs.
    splitDisjointChannelChains(func);

    // Convert air.launch to scf.for.
    RewritePatternSet patterns(ctx);
    patterns.insert<AIRLaunchToScfForPattern>(ctx);
    (void)applyPatternsGreedily(func, std::move(patterns));

    // Tile all shim dma scf.for loops into smaller and repeating tiles.
    SmallVector<scf::ForOp> shimFors;
    func.walk([&shimFors](scf::ForOp forOp) {
      // Get for loop band outside of any segment or herd region, and directly
      // nested in a launch or func op.
      if (isa<air::LaunchOp, air::RankOp, func::FuncOp>(forOp->getParentOp())) {
        shimFors.push_back(forOp);
      }
    });
    if (shimFors.empty()) {
      // No for loops at shim to tile. Apply dma folding and finish.
      applyAIRL3DmaFoldingPatterns(func, *device);
      return;
    }
    // Helper function converting a vector of unsigned int to a vector of Value.
    auto convertVecOfIntToVecOfValue = [](OpBuilder &b,
                                          SmallVector<unsigned> clTileSizes) {
      OpBuilder::InsertionGuard guard(b);
      SmallVector<Value> optTileSizes;
      for (unsigned i = 0; i < clTileSizes.size(); ++i) {
        optTileSizes.push_back(arith::ConstantIndexOp::create(
            b, b.getUnknownLoc(), clTileSizes[i]));
      }
      return optTileSizes;
    };
    IRRewriter rewriter(ctx);
    rewriter.setInsertionPoint(shimFors.front());

    // Sentinel `shim-dma-tile-sizes=0`: globally disable tiling for every
    // launch. Loops pass through un-tiled and the post-pass wrap-stride
    // fold collapses them into multi-D BD descriptors. Useful as a kill
    // switch when a per-launch attribute is preferred for selective
    // re-enabling.
    bool tilingDisabled = clTileSizes.size() == 1 && clTileSizes[0] == 0;
    if (!tilingDisabled && llvm::is_contained(clTileSizes, 0u)) {
      func.emitError("shim-dma-tile-sizes=0 is only valid as a single-value "
                     "sentinel; got a list containing 0");
      signalPassFailure();
      return;
    }

    SmallVector<Value> optTileSizes;
    if (!tilingDisabled && !clTileSizes.empty()) {
      optTileSizes = convertVecOfIntToVecOfValue(
          rewriter,
          SmallVector<unsigned>(clTileSizes.begin(), clTileSizes.end()));
    }
    auto getActualTileSizesPerScfRoot = [](OpBuilder &b, scf::ForOp root,
                                           SmallVector<Value> optTileSizes) {
      OpBuilder::InsertionGuard guard(b);
      SmallVector<scf::ForOp> perfectlyNestedLoops;
      getPerfectlyNestedLoops(perfectlyNestedLoops, root);
      SmallVector<Value> actualTileSizes;
      for (size_t i = 0;
           i < std::min(perfectlyNestedLoops.size(), optTileSizes.size());
           i++) {
        auto largestFactor = arith::ConstantIndexOp::create(
            b, b.getUnknownLoc(),
            air::findLargestFactor(
                *air::getStaticScfForTripCountAsInt(perfectlyNestedLoops[i]),
                *getConstantIntValue(optTileSizes[i])));
        actualTileSizes.push_back(largestFactor);
      }
      return actualTileSizes;
    };
    // Tile-size vector of length = root's perfectly-nested depth, filled
    // with `value`. Used by the per-launch attribute auto-expand path.
    auto tileSizesByDepth = [&](scf::ForOp root, unsigned value) {
      SmallVector<scf::ForOp> nested;
      getPerfectlyNestedLoops(nested, root);
      unsigned depth = std::max((size_t)1, nested.size());
      rewriter.setInsertionPoint(root);
      return convertVecOfIntToVecOfValue(rewriter,
                                         SmallVector<unsigned>(depth, value));
    };
    llvm::SetVector<scf::ForOp> forLoopsToUnroll;
    SmallVector<Region *> tileBodies;
    llvm::SetVector<air::LaunchOp> tiledLaunches;
    if (tilingDisabled)
      shimFors.clear();
    for (auto forOp : shimFors) {
      auto enclosingLaunch = forOp->getParentOfType<air::LaunchOp>();
      // Per-loop tile decision flow:
      //   1. global CLI non-empty -> use as tile sizes
      //   2. else: per-launch `air.shim_dma_tile_sizes` attribute:
      //         single value 0  -> skip tiling for this launch
      //         single value N  -> auto-expand to perfectly-nested depth
      //         multi-value     -> use literally
      //   3. else: skip tiling (wrap-stride fold collapses loops into
      //      multi-D BD descriptors -- pre-#1616 default behavior).
      SmallVector<Value> perLoopTileSizes;
      DenseI64ArrayAttr launchAttr =
          enclosingLaunch ? enclosingLaunch->getAttrOfType<DenseI64ArrayAttr>(
                                "air.shim_dma_tile_sizes")
                          : nullptr;
      if (!optTileSizes.empty()) {
        perLoopTileSizes = optTileSizes;
      } else if (launchAttr) {
        // Validate: empty rejected; single [0] is the skip-tile sentinel;
        // any other value must be > 0 (multi-value 0 would later reach
        // findLargestFactor(_, 0); negative would wrap when cast to unsigned).
        ArrayRef<int64_t> attrSizes = launchAttr.asArrayRef();
        if (attrSizes.empty()) {
          enclosingLaunch->emitOpError(
              "air.shim_dma_tile_sizes must not be empty");
          signalPassFailure();
          return;
        }
        bool isSkipSentinel = attrSizes.size() == 1 && attrSizes[0] == 0;
        if (!isSkipSentinel) {
          for (int64_t v : attrSizes) {
            if (v <= 0) {
              enclosingLaunch->emitOpError(
                  "air.shim_dma_tile_sizes values must be > 0 (use "
                  "single-value [0] for the skip-tile sentinel)");
              signalPassFailure();
              return;
            }
          }
        }
        if (isSkipSentinel)
          continue;
        if (attrSizes.size() == 1) {
          perLoopTileSizes =
              tileSizesByDepth(forOp, static_cast<unsigned>(attrSizes[0]));
        } else {
          rewriter.setInsertionPoint(forOp);
          perLoopTileSizes = convertVecOfIntToVecOfValue(
              rewriter,
              SmallVector<unsigned>(attrSizes.begin(), attrSizes.end()));
        }
      } else {
        // No CLI, no attribute -> skip tiling (pre-#1616 default).
        continue;
      }
      if (perLoopTileSizes.empty())
        llvm::reportFatalInternalError("shim DMA tiling: no tile sizes");
      if (enclosingLaunch)
        tiledLaunches.insert(enclosingLaunch);
      SmallVector<Value> actualTileSizes =
          getActualTileSizesPerScfRoot(rewriter, forOp, perLoopTileSizes);
      auto tiledLoops = tilePerfectlyNested(forOp, ArrayRef(actualTileSizes));

      // Fixup loop-carried deps in tiled loops
      if (forOp->getNumResults()) {
        // Forward traversing through tiledLoops, to update iter args.
        for (size_t i = 0; i < tiledLoops.size(); i++) {
          scf::ForOp parentFor = tiledLoops[i]->getParentOfType<scf::ForOp>();
          auto replaceRes = tiledLoops[i].replaceWithAdditionalIterOperands(
              rewriter, parentFor.getRegionIterArgs(), true);
          if (failed(replaceRes)) {
            tiledLoops[i]->emitOpError("adding iter operands failed.");
            signalPassFailure();
          }
          tiledLoops[i] =
              dyn_cast_if_present<scf::ForOp>(replaceRes->getOperation());
        }
        // Backward traversing through tiledLoops, to update yields.
        for (auto tiledLoop : llvm::reverse(tiledLoops)) {
          auto loopTerm = tiledLoop.getBody()->getTerminator();
          rewriter.setInsertionPoint(loopTerm);
          rewriter.replaceOpWithNewOp<scf::YieldOp>(
              loopTerm, loopTerm->getPrevNode()->getResult(0));
        }
        // Fixup the yield connecting the innermost outer-loops to the outermost
        // inner-loops; create disconnected async edge between loop iterations
        // to make it blocking.
        rewriter.setInsertionPointAfter(tiledLoops.front());
        auto blockingWaitAll = rewriter.replaceOpWithNewOp<air::WaitAllOp>(
            tiledLoops.front()->getNextNode(), /*result_type*/ Type(),
            tiledLoops.front()->getResult(0));
        // Label this wait_all as the end of a launch body so that later
        // passes can identify it for reconfiguration operations.
        blockingWaitAll->setAttr("air.launch_end", rewriter.getUnitAttr());
        rewriter.setInsertionPointAfter(blockingWaitAll);
        auto disconnectedWaitAll = air::WaitAllOp::create(
            rewriter, tiledLoops.front()->getLoc(),
            air::AsyncTokenType::get(rewriter.getContext()),
            SmallVector<Value>{});
        scf::YieldOp::create(rewriter, rewriter.getUnknownLoc(),
                             disconnectedWaitAll.getAsyncToken());
      }

      // Unroll for loop nest from root down until shim-dma-unroll-depth.
      auto forLoopNest = tiledLoops;
      scf::ForOp newForLoopBand = tiledLoops.front();
      while (auto parent = dyn_cast_if_present<scf::ForOp>(
                 newForLoopBand->getParentOp())) {
        forLoopNest.insert(forLoopNest.begin(), parent);
        newForLoopBand = parent;
      }
      // Keep the inter-tile loops. The L3 DMA folding below then works on the
      // tile body instead of the whole launch.
      if (clKeepTileLoopsRolled &&
          prepareRolledTile(rewriter, forLoopNest, actualTileSizes.size(),
                            tiledLoops, actualTileSizes)) {
        tileBodies.push_back(
            &forLoopNest[actualTileSizes.size() - 1].getRegion());
        continue;
      }
      // Perform unrolling on the remainder loop nests after tiling, inner loop
      // first.
      for (int i = actualTileSizes.size() - 1; i >= 0; i--) {
        forLoopsToUnroll.insert(forLoopNest[i]);
      }
    }

    auto applyCanonicalizationPatterns = [](MLIRContext *ctx, Region &region) {
      RewritePatternSet affineArithCanoPatterns(ctx);
      mlir::affine::AffineApplyOp::getCanonicalizationPatterns(
          affineArithCanoPatterns, ctx);
      mlir::affine::AffineMinOp::getCanonicalizationPatterns(
          affineArithCanoPatterns, ctx);
      mlir::affine::AffineMaxOp::getCanonicalizationPatterns(
          affineArithCanoPatterns, ctx);
      mlir::arith::AddIOp::getCanonicalizationPatterns(affineArithCanoPatterns,
                                                       ctx);
      mlir::arith::MulIOp::getCanonicalizationPatterns(affineArithCanoPatterns,
                                                       ctx);
      (void)applyPatternsGreedily(region, std::move(affineArithCanoPatterns));
      return;
    };

    // Canonicalize IR to make loop bounds explicitly static.
    applyCanonicalizationPatterns(ctx, func.getBody());

    // Unroll outer scf.for loop nest.
    for (auto scfFor : forLoopsToUnroll) {
      if (failed(air::loopUnrollFullWithAsyncTokenPreserved(scfFor)))
        signalPassFailure();
    }
    // Canonicalize IR to make loop bounds explicitly static.
    applyCanonicalizationPatterns(ctx, func.getBody());

    // Apply DMA folding.
    applyAIRL3DmaFoldingPatterns(func, *device, tileBodies);

    // Fallback end-of-block wait_all: func body when nothing tiled anywhere,
    // plus every async launch whose shim fors did NOT get tiled. Uses
    // generateWaitAllToTerminateBlock to gather all dangling async tokens
    // (tokens inside surviving scf.fors would be missed otherwise).
    SmallVector<Block *> blocksToFixup;
    if (forLoopsToUnroll.empty() && tileBodies.empty())
      blocksToFixup.push_back(&func.getBody().front());
    func.walk([&](air::LaunchOp launch) {
      if (air::isAsyncOp(launch) && !tiledLaunches.contains(launch))
        blocksToFixup.push_back(&launch.getRegion().front());
    });
    for (auto blk : blocksToFixup) {
      OpBuilder::InsertionGuard guard(rewriter);
      auto launchEndWaitAll = air::generateWaitAllToTerminateBlock(
          *blk, rewriter, /*isBlocking=*/true);
      launchEndWaitAll->setAttr("air.launch_end", rewriter.getUnitAttr());
    }
    if (failed(restoreRolledTileBases(func, rewriter)))
      signalPassFailure();
  }

private:
  // While the tile body is folded, each L3 transfer in it holds the offsets of
  // the first tile. The difference to the current tile (its base) is added back
  // by restoreRolledTileBases. The transfer is tagged with the index of its
  // base in this attribute, which the folding copies to the ops it creates.
  // The attribute does not outlive the pass.
  static constexpr llvm::StringLiteral kRolledBaseAttr = "air.rolled_tile_base";
  // The ops computing each base are kept in a detached block until they are
  // cloned next to the transfer. In the tile body they would be unused during
  // the folding and erased.
  DenseMap<int64_t, Value> rolledBases;
  SmallVector<std::unique_ptr<Block>> rolledBaseRecipes;

  // Returns true if the ops computing `v` inside `scope` are pure, looking
  // through air.execute, so that they can be cloned. Induction variables of
  // loops inside `scope` that `v` uses, except those in `handled`, are added to
  // `innerIvs`. Returns false for any other block argument inside `scope`.
  static bool collectOffsetChain(Value v, Operation *scope,
                                 ArrayRef<Value> handled,
                                 llvm::SetVector<Value> &innerIvs,
                                 llvm::SmallPtrSetImpl<Value> &seen) {
    if (!seen.insert(v).second || llvm::is_contained(handled, v))
      return true;
    Operation *def = v.getDefiningOp();
    if (!def) {
      Operation *owner = cast<BlockArgument>(v).getOwner()->getParentOp();
      if (!scope->isAncestor(owner))
        return true;
      auto loop = scf::getForInductionVarOwner(v);
      if (!loop || !getConstantIntValue(loop.getLowerBound()))
        return false;
      innerIvs.insert(v);
      return true;
    }
    if (!scope->isProperAncestor(def))
      return true;
    if (auto exec = dyn_cast<air::ExecuteOp>(def)) {
      unsigned idx = cast<OpResult>(v).getResultNumber();
      if (idx == 0)
        return false;
      return collectOffsetChain(
          exec.getBody().getTerminator()->getOperand(idx - 1), scope, handled,
          innerIvs, seen);
    }
    if (def->getNumRegions() || !mlir::isPure(def))
      return false;
    return llvm::all_of(def->getOperands(), [&](Value o) {
      return collectOffsetChain(o, scope, handled, innerIvs, seen);
    });
  }

  // Clones the ops computing `v` inside `scope`, with each value in `ivs`
  // replaced by the constant at the same position in `at`. The constant has the
  // value's type: a loop may iterate over an integer type rather than index.
  static Value cloneAtIVs(RewriterBase &rewriter, Value v, ArrayRef<Value> ivs,
                          ArrayRef<int64_t> at, Operation *scope,
                          IRMapping &map) {
    if (Value m = map.lookupOrNull(v))
      return m;
    for (auto [iv, c] : llvm::zip(ivs, at))
      if (v == iv) {
        Value cst =
            arith::ConstantOp::create(rewriter, v.getLoc(), v.getType(),
                                      rewriter.getIntegerAttr(v.getType(), c));
        map.map(v, cst);
        return cst;
      }
    Operation *def = v.getDefiningOp();
    if (!def || !scope->isProperAncestor(def))
      return v;
    if (auto exec = dyn_cast<air::ExecuteOp>(def)) {
      Value inner = exec.getBody().getTerminator()->getOperand(
          cast<OpResult>(v).getResultNumber() - 1);
      Value r = cloneAtIVs(rewriter, inner, ivs, at, scope, map);
      map.map(v, r);
      return r;
    }
    for (Value o : def->getOperands())
      (void)cloneAtIVs(rewriter, o, ivs, at, scope, map);
    rewriter.clone(*def, map);
    return map.lookup(v);
  }

  // Replaces `chan` with the same channel op using `offsets`.
  static Operation *rebuildWithOffsets(RewriterBase &rewriter,
                                       air::ChannelInterface chan,
                                       ArrayRef<Value> offsets) {
    Operation *op = chan.getOperation();
    rewriter.setInsertionPoint(op);
    SmallVector<Value> sizes = air::getSizesAsValues(chan);
    SmallVector<Value> strides = air::getStridesAsValues(chan);
    SmallVector<Value> deps =
        cast<air::AsyncOpInterface>(op).getAsyncDependencies();
    Operation *newOp = nullptr;
    if (isa<air::ChannelPutOp>(op))
      newOp = air::ChannelPutOp::create(
          rewriter, op->getLoc(), op->getResultTypes(), deps,
          chan.getChanName(), chan.getIndices(), chan.getMemref(), offsets,
          sizes, strides, /*pad_before=*/nullptr, /*pad_after=*/nullptr);
    else
      newOp = air::ChannelGetOp::create(
          rewriter, op->getLoc(), op->getResultTypes(), deps,
          chan.getChanName(), chan.getIndices(), chan.getMemref(), offsets,
          sizes, strides, /*pad_before=*/nullptr, /*pad_after=*/nullptr);
    newOp->setAttrs(op->getDiscardableAttrDictionary());
    air::copyPaddingAttributes(op, newOp);
    rewriter.replaceOp(op, newOp->getResults());
    return newOp;
  }

  // Evaluates an index built from constants with arith.muli and arith.addi.
  static std::optional<int64_t> evalConstIndex(Value v) {
    if (auto c = getConstantIntValue(v))
      return c;
    Operation *def = v.getDefiningOp();
    if (!isa_and_present<arith::MulIOp, arith::AddIOp>(def))
      return std::nullopt;
    auto a = evalConstIndex(def->getOperand(0));
    auto b = evalConstIndex(def->getOperand(1));
    if (!a || !b)
      return std::nullopt;
    return isa<arith::MulIOp>(def) ? *a * *b : *a + *b;
  }

  // Prepares the tile body of a tiled launch nest so that its inter-tile loops
  // can stay loops. Returns false without changing the IR if the nest is not
  // supported, for example when a channel index depends on a launch induction
  // variable, or when an L3 offset is not linear in the intra-tile induction
  // variables.
  bool prepareRolledTile(IRRewriter &rewriter, MutableArrayRef<scf::ForOp> nest,
                         unsigned nInter,
                         MutableArrayRef<scf::ForOp> intraLoops,
                         ArrayRef<Value> tileSizes) {
    auto reject = [&](const char *why) {
      LLVM_DEBUG(llvm::dbgs()
                 << "keep-tile-loops-rolled: fallback: " << why << "\n");
      return false;
    };
    // Outside a launch the folding works on the whole function, including the
    // inter-tile loops.
    if (!nest[0]->getParentOfType<air::LaunchOp>())
      return reject("not inside an air.launch");
    scf::ForOp innerInter = nest[nInter - 1];
    SmallVector<Value> allIvs, interIvs;
    SmallVector<int64_t> interLbs;
    for (scf::ForOp l : nest)
      allIvs.push_back(l.getInductionVar());
    for (unsigned k = 0; k < nInter; k++) {
      auto lb = getConstantIntValue(nest[k].getLowerBound());
      if (!lb)
        return reject("non-constant inter-tile lower bound");
      interIvs.push_back(nest[k].getInductionVar());
      interLbs.push_back(*lb);
    }
    // A single tile is unrolled.
    if (llvm::all_of(nest.take_front(nInter), [](scf::ForOp l) {
          auto lb = getConstantIntValue(l.getLowerBound());
          auto ub = evalConstIndex(l.getUpperBound());
          auto st = evalConstIndex(l.getStep());
          return lb && ub && st && *st > 0 && *ub - *lb <= *st;
        }))
      return reject("a single tile");
    for (auto [intra, size] : llvm::zip(intraLoops, tileSizes))
      if (!getConstantIntValue(intra.getStep()) || !getConstantIntValue(size))
        return reject("non-constant intra-tile step or tile size");
    auto reachesIV = [&](Value v) {
      SmallVector<Value> work{v};
      llvm::SmallPtrSet<Value, 16> seen;
      while (!work.empty()) {
        Value cur = work.pop_back_val();
        if (!seen.insert(cur).second)
          continue;
        if (llvm::is_contained(allIvs, cur))
          return true;
        Operation *def = cur.getDefiningOp();
        if (auto exec = dyn_cast_if_present<air::ExecuteOp>(def)) {
          if (auto r = dyn_cast<OpResult>(cur); r && r.getResultNumber() > 0)
            work.push_back(exec.getBody().getTerminator()->getOperand(
                r.getResultNumber() - 1));
        } else if (def) {
          llvm::append_range(work, def->getOperands());
        }
      }
      return false;
    };
    SmallVector<air::ChannelInterface> l3Chans;
    bool ok = true;
    innerInter.getBody()->walk([&](air::ChannelInterface chan) {
      if (llvm::any_of(chan.getIndices(), reachesIV)) {
        ok = false;
        return WalkResult::interrupt();
      }
      auto ty = dyn_cast<BaseMemRefType>(chan.getMemref().getType());
      if (!chan->getParentOfType<air::SegmentOp>() && ty && air::isL3(ty))
        l3Chans.push_back(chan);
      return WalkResult::advance();
    });
    if (!ok)
      return reject("channel index reads a launch IV");
    for (auto chan : l3Chans) {
      auto offsets = chan.getMixedOffsets();
      auto sizes = chan.getMixedSizes();
      auto strides = chan.getMixedStrides();
      for (auto ofr : llvm::concat<OpFoldResult>(sizes, strides))
        if (auto v = dyn_cast<Value>(ofr); v && reachesIV(v))
          return reject("size or stride depends on a launch IV");
      bool usesIV = false;
      for (auto [k, ofr] : llvm::enumerate(offsets)) {
        auto v = dyn_cast<Value>(ofr);
        if (!v || !reachesIV(v))
          continue;
        usesIV = true;
        if (k >= strides.size() || !getConstantIntValue(strides[k]))
          return reject("non-constant stride");
        for (auto [intra, size] : llvm::zip(intraLoops, tileSizes))
          if (*getConstantIntValue(size) > 1 &&
              !air::getInductionVarCoefficient(v, intra.getInductionVar()))
            return reject("offset not linear in a folded intra-tile IV");
        llvm::SmallPtrSet<Value, 16> seen;
        llvm::SetVector<Value> innerIvs;
        if (!collectOffsetChain(v, innerInter, allIvs, innerIvs, seen))
          return reject("offset computation not cloneable");
        for (Value iv : innerIvs)
          if (!air::getInductionVarCoefficient(v, iv))
            return reject("offset not linear in a loop nested in the tile");
      }
      // The base is added to a unit-stride dimension. One of size 1 can be
      // dropped by the folding, so it must be longer than that.
      if (usesIV && !llvm::any_of(llvm::zip(sizes, strides), [](auto p) {
            auto sz = getConstantIntValue(std::get<0>(p));
            auto st = getConstantIntValue(std::get<1>(p));
            return sz && st && *st == 1 && *sz > 1;
          }))
        return reject("no unit-stride dimension longer than 1");
    }

    // Make the intra-tile loops run from 0 to the tile size with step 1, so
    // that their bounds are constant. Uses of the old induction variable get
    // old_lb + iv * step.
    for (auto [intra, size] : llvm::zip(intraLoops, tileSizes)) {
      int64_t step = *getConstantIntValue(intra.getStep());
      Location loc = intra.getLoc();
      Value origLb = intra.getLowerBound();
      rewriter.setInsertionPoint(intra);
      intra.setLowerBound(arith::ConstantIndexOp::create(rewriter, loc, 0));
      intra.setUpperBound(arith::ConstantIndexOp::create(
          rewriter, loc, *getConstantIntValue(size)));
      intra.setStep(arith::ConstantIndexOp::create(rewriter, loc, 1));
      Value iv = intra.getInductionVar();
      rewriter.setInsertionPointToStart(intra.getBody());
      Value scaled = iv;
      if (step != 1)
        scaled = arith::MulIOp::create(
            rewriter, loc, iv,
            arith::ConstantIndexOp::create(rewriter, loc, step));
      Value orig = arith::AddIOp::create(rewriter, loc, origLb, scaled);
      SmallPtrSet<Operation *, 3> keep{orig.getDefiningOp()};
      if (scaled != iv) {
        keep.insert(scaled.getDefiningOp());
        keep.insert(scaled.getDefiningOp()->getOperand(1).getDefiningOp());
      }
      iv.replaceAllUsesExcept(orig, keep);
    }

    // Replace each L3 offset by its value in the first tile (inter-tile
    // induction variables at their lower bounds). The base is the linear
    // offset of the current tile's first element minus that of the first
    // tile.
    SmallVector<Value> intraIvs;
    SmallVector<int64_t> zeros;
    for (scf::ForOp intra : intraLoops) {
      intraIvs.push_back(intra.getInductionVar());
      zeros.push_back(0);
    }
    SmallVector<Value> bothIvs(intraIvs);
    llvm::append_range(bothIvs, interIvs);
    SmallVector<int64_t> bothAt(zeros);
    llvm::append_range(bothAt, interLbs);
    for (auto chan : l3Chans) {
      SmallVector<Value> offsets = air::getOffsetsAsValues(chan);
      SmallVector<Value> strides = air::getStridesAsValues(chan);
      if (!llvm::any_of(offsets, reachesIV))
        continue;
      Location loc = chan.getLoc();
      IRMapping atTile, atFirst;
      Value base = nullptr;
      rolledBaseRecipes.push_back(std::make_unique<Block>());
      rewriter.setInsertionPointToEnd(rolledBaseRecipes.back().get());
      for (auto [k, v] : llvm::enumerate(offsets)) {
        if (!reachesIV(v))
          continue;
        // Loops inside the tile are set to their lower bounds in both terms.
        // The offset is linear in them, so they cancel.
        llvm::SmallPtrSet<Value, 16> seen;
        llvm::SetVector<Value> innerIvs;
        (void)collectOffsetChain(v, innerInter, allIvs, innerIvs, seen);
        SmallVector<Value> hereIvs(intraIvs), firstIvs(bothIvs);
        SmallVector<int64_t> hereAt(zeros), firstAt(bothAt);
        for (Value iv : innerIvs) {
          int64_t lb = *getConstantIntValue(
              scf::getForInductionVarOwner(iv).getLowerBound());
          hereIvs.push_back(iv);
          hereAt.push_back(lb);
          firstIvs.push_back(iv);
          firstAt.push_back(lb);
        }
        Value here =
            cloneAtIVs(rewriter, v, hereIvs, hereAt, innerInter, atTile);
        Value first =
            cloneAtIVs(rewriter, v, firstIvs, firstAt, innerInter, atFirst);
        Value d = arith::SubIOp::create(rewriter, loc, here, first);
        int64_t st = *getConstantIntValue(strides[k]);
        if (st != 1)
          d = arith::MulIOp::create(
              rewriter, loc, d,
              arith::ConstantIndexOp::create(rewriter, loc, st));
        base = base ? arith::AddIOp::create(rewriter, loc, base, d).getResult()
                    : d;
      }
      IRMapping map;
      rewriter.setInsertionPoint(chan);
      SmallVector<Value> local;
      for (Value v : offsets)
        local.push_back(reachesIV(v) ? cloneAtIVs(rewriter, v, interIvs,
                                                  interLbs, innerInter, map)
                                     : v);
      Operation *newOp = rebuildWithOffsets(rewriter, chan, local);
      int64_t id = rolledBases.size();
      rolledBases[id] = base;
      newOp->setAttr(kRolledBaseAttr, rewriter.getI64IntegerAttr(id));
    }
    return true;
  }

  // Adds each tagged transfer's base to its offset in the unit-stride
  // dimension and removes the tag.
  LogicalResult restoreRolledTileBases(func::FuncOp func,
                                       IRRewriter &rewriter) {
    SmallVector<air::ChannelInterface> tagged;
    func.walk([&](air::ChannelInterface chan) {
      if (chan->hasAttr(kRolledBaseAttr))
        tagged.push_back(chan);
    });
    for (auto chan : tagged) {
      int64_t id = chan->getAttrOfType<IntegerAttr>(kRolledBaseAttr).getInt();
      Value base = rolledBases.lookup(id);
      if (!base)
        llvm::reportFatalInternalError("rolled transfer without a base");
      chan->removeAttr(kRolledBaseAttr);
      // Clone the ops computing the base right before the transfer.
      rewriter.setInsertionPoint(chan);
      IRMapping recipe;
      for (Operation &o : *base.getParentBlock())
        rewriter.clone(o, recipe);
      base = recipe.lookup(base);
      SmallVector<Value> offsets = air::getOffsetsAsValues(chan);
      SmallVector<Value> strides = air::getStridesAsValues(chan);
      int unit = -1;
      for (int k = (int)strides.size() - 1; k >= 0; k--)
        if (auto c = getConstantIntValue(strides[k]); c && *c == 1) {
          unit = k;
          break;
        }
      if (unit < 0)
        return chan->emitOpError(
            "has no unit-stride dimension to add the tile offset to");
      rewriter.setInsertionPoint(chan);
      offsets[unit] =
          arith::AddIOp::create(rewriter, chan.getLoc(), offsets[unit], base);
      rebuildWithOffsets(rewriter, chan, offsets);
    }
    rolledBases.clear();
    rolledBaseRecipes.clear();
    return success();
  }

  void applyAIRL3DmaFoldingPatterns(func::FuncOp func, AIE::AIEDevice device,
                                    ArrayRef<Region *> tileBodies = {}) {
    // Preprocess the IR's L3 dma bds by applying loop splitting, fusion and
    // specialization patterns.
    //
    // Scope the work per-launch to avoid super-linear scaling. Since
    // air.launch is IsolatedFromAbove, each launch's channel ops can be
    // processed independently.
    const auto &tm = AIE::getTargetModel(device);
    bool isAIE1 = isa<AIE::AIE1TargetModel>(tm);
    // The AIE2 family (npu1, npu2) and AIE4 (npu3) are treated alike at the
    // n-d shim DMA level; AIE4's target model is not an AIE2 one, so it is
    // named here. The limits themselves come from the target model.
    bool isAIE2 = isa<AIE::AIE2TargetModel>(tm);
    bool isNDShimLikeAIE2 = isAIE2 || isa<AIE::AIE4TargetModel>(tm);
    DmaBdLimits limits = getDmaBdLimits(tm, MemorySpace::L3);
    bool enableForLoopUnrolling = !isAIE1;

    // Collect launch regions to process. If there are no launches, fall back
    // to the function region (e.g. when channel ops are directly in the
    // function body).
    //
    // Opt-out: a launch carrying `air.preserve_shim_dma_order` keeps its
    // air.channel.put/get program order untouched (no per-channel BD
    // regrouping/folding). Required when sibling shim channels are coupled by a
    // downstream broadcast/multicast consumer that advances all destinations in
    // lockstep: the cross-channel (round-major) issue order is then
    // semantically load-bearing but is not expressed as SSA dependences, so the
    // default per-channel fold would reorder it into a non-drainable
    // (deadlocking) schedule.
    SmallVector<Region *> regionsToProcess;
    bool foundLaunch = false;
    std::optional<llvm::SmallPtrSet<Operation *, 16>> coupledChannels;
    func.walk([&](air::LaunchOp launch) {
      foundLaunch = true;
      if (launch->hasAttr(air::attrs::PreserveShimDmaOrder)) {
        // Propagate the marker onto this launch's channel ops so it survives
        // air-to-std (which copies discardable attrs onto airrt.dma_memcpy_nd)
        // and reaches airrt-to-npu, where it enables issue_token + bounded
        // double-buffered awaits (backpressure) for these lockstep-coupled
        // shim feeds.
        //
        // A host feed whose data reaches no broadcast-consuming herd has no
        // sibling to stay in step with, so it is left out of the pacing and
        // lowers to a fire-and-free MM2S feed instead. It still gets the
        // launch's no-fold guarantee (the early return below skips per-channel
        // BD folding for the whole launch region). Only host feeds are
        // exempted: the marker on everything else is left exactly as it was.
        if (!coupledChannels)
          coupledChannels = findLockstepCoupledChannels(func);
        launch.walk([&](Operation *op) {
          if (!isa<air::ChannelPutOp, air::ChannelGetOp>(op))
            return;
          auto chanIf = cast<air::ChannelInterface>(op);
          auto srcTy = dyn_cast<BaseMemRefType>(chanIf.getMemref().getType());
          bool isHostFeed =
              isa<air::ChannelPutOp>(op) && srcTy && air::isL3(srcTy);
          auto decl = air::getChannelDeclarationThroughSymbol(chanIf);
          if (isHostFeed && decl &&
              !coupledChannels->contains(decl.getOperation()))
            return;
          op->setAttr(air::attrs::PreserveShimDmaOrder,
                      mlir::UnitAttr::get(op->getContext()));
        });
        return;
      }
      // A launch with rolled tiles is folded one tile body at a time.
      bool rolled = false;
      for (Region *body : tileBodies)
        if (launch->isProperAncestor(body->getParentOp())) {
          regionsToProcess.push_back(body);
          rolled = true;
        }
      if (!rolled)
        regionsToProcess.push_back(&launch.getRegion());
    });
    if (!foundLaunch)
      regionsToProcess.push_back(&func.getRegion());

    for (Region *region : regionsToProcess) {
      foldChannelPutChains(region, air::MemorySpace::L3, limits);
      if (isNDShimLikeAIE2)
        air::applyAIRIsolateAsyncDmaLoopNestsPattern(
            region,
            /*keepInterleavedHostTransfers=*/true);
      SmallVector<scf::IfOp> guards = guardRunTimeLoops(region);

      air::applyAIRSpecializeChannelWrapAndStridePattern(
          region, limits,
          /*enableForLoopUnrolling=*/enableForLoopUnrolling,
          /*enableRepeatAtHighestDim=*/true,
          /*skipZeroStride=*/false, /*keepInterleavedHostTransfers=*/true);
      dropGuardsOfUnfoldedLoops(guards);
    }
  }
};

// A pass which performs a series of scf.for loop splitting, fusion and
// specialization, with the goal of generating efficient memtile dma block
// descriptors (BD).
// Returns the static offsets, sizes and strides of `put`. Fails if any of
// them is dynamic or if the put has no explicit access pattern.
static bool getStaticPattern(air::ChannelPutOp put,
                             SmallVector<int64_t> &offsets,
                             SmallVector<int64_t> &sizes,
                             SmallVector<int64_t> &strides) {
  auto get = [](ArrayRef<OpFoldResult> ofrs, SmallVector<int64_t> &out) {
    for (auto ofr : ofrs) {
      auto c = getConstantIntValue(ofr);
      if (!c)
        return false;
      out.push_back(*c);
    }
    return true;
  };
  if (!get(put.getMixedSrcOffsets(), offsets) ||
      !get(put.getMixedSrcSizes(), sizes) ||
      !get(put.getMixedSrcStrides(), strides))
    return false;
  return !offsets.empty() && offsets.size() == sizes.size() &&
         sizes.size() == strides.size();
}

// Returns true if `put`, or the L2 buffer it reads, is re-fed: a count-free
// chain sends it several times per fill, and the count is tied to the number
// of drain ops on the buffer.
static bool isRefed(air::ChannelPutOp put) {
  if (air::getRefeedCount(cast<air::ChannelInterface>(put.getOperation())) > 1)
    return true;
  Operation *def = put.getSrc().getDefiningOp();
  if (auto exec = dyn_cast_if_present<air::ExecuteOp>(def))
    def = exec.getChildOps().empty() ? nullptr : &exec.getChildOps().front();
  return def && air::getRefeedCount(def) > 1;
}

static bool readsFrom(air::ChannelPutOp put, air::MemorySpace space) {
  auto ty = dyn_cast<BaseMemRefType>(put.getSrc().getType());
  return ty && air::getMemorySpace(ty) == space;
}

static bool isPadded(air::ChannelPutOp put) {
  return put.getPadBefore().has_value() || put.getPadAfter().has_value();
}

// Returns true if `op` can stay between two puts of a chain while their
// sends move to the last one: it has no memory effects, or it is a put on
// another channel or bundle entry (constant indices that differ from
// `first`'s) that is not queued on the same shim DMA channel.
static bool mayCross(Operation *op, air::ChannelPutOp first) {
  if (isMemoryEffectFree(op))
    return true;
  auto put = dyn_cast<air::ChannelPutOp>(op);
  if (!put)
    return false;
  if (put.getChanName() == first.getChanName()) {
    auto a = getConstantIntValues(getAsOpFoldResult(first.getIndices()));
    auto b = getConstantIntValues(getAsOpFoldResult(put.getIndices()));
    if (!a || !b || *a == *b)
      return false;
  }
  auto a = shimChannelsOf(first), b = shimChannelsOf(put);
  if (failed(a) || failed(b))
    return false;
  return llvm::none_of(
      *a, [&](const ShimChannel &ch) { return llvm::is_contained(*b, ch); });
}

// Returns the put that follows `put` in the chain started by `first`, or
// null. It must be the next put in the block on the same channel and
// indices, with only ops that `mayCross` allows in between. It must read the
// same buffer, have no padding, depend only on `put` or on dependencies of
// `first`, and satisfy `fits(put, next)`.
static air::ChannelPutOp
nextInChain(air::ChannelPutOp put, air::ChannelPutOp first,
            air::MemorySpace space,
            function_ref<bool(air::ChannelPutOp, air::ChannelPutOp)> fits) {
  air::ChannelPutOp next = nullptr;
  for (Operation *op = put->getNextNode(); op; op = op->getNextNode()) {
    auto p = dyn_cast<air::ChannelPutOp>(op);
    if (p && p.getChanName() == first.getChanName() &&
        p.getIndices() == first.getIndices()) {
      next = p;
      break;
    }
    if (!mayCross(op, first))
      return nullptr;
  }
  if (!next || !next.getAsyncToken() || next.getSrc() != first.getSrc() ||
      next.getDest() || !readsFrom(next, space) || isRefed(next) ||
      isPadded(next) || !fits(put, next))
    return nullptr;
  auto firstDeps = first.getAsyncDependencies();
  for (Value d : next.getAsyncDependencies())
    if (d != put.getAsyncToken() && !llvm::is_contained(firstDeps, d))
      return nullptr;
  return next;
}

// Writes `lin` as lin[0] + a * steps[0] + b * steps[1] with
// i = a * dims[1] + b, or as lin[0] + i * steps[0] if the step is uniform.
// Steps must be positive.
static bool findLattice(ArrayRef<int64_t> lin, SmallVector<int64_t> &dims,
                        SmallVector<int64_t> &steps) {
  int64_t n = lin.size();
  auto fits = [&](int64_t n2, int64_t s1, int64_t s2) {
    for (int64_t i = 0; i < n; i++)
      if (lin[i] != lin[0] + (i / n2) * s1 + (i % n2) * s2)
        return false;
    return true;
  };
  int64_t s2 = lin[1] - lin[0];
  if (s2 <= 0)
    return false;
  if (fits(n, 0, s2)) {
    dims = {n};
    steps = {s2};
    return true;
  }
  for (int64_t n2 = 2; n2 < n; n2++) {
    if (n % n2)
      continue;
    int64_t s1 = lin[n2] - lin[0];
    if (s1 > 0 && fits(n2, s1, s2)) {
      dims = {n / n2, n2};
      steps = {s1, s2};
      return true;
    }
  }
  return false;
}

// Returns true if `buf` is only used by channel puts, channel gets that
// write the whole buffer, and its dealloc. A buffer filled slot by slot keeps
// one put per slot so that each slot can be refilled as soon as it is
// drained; any other use, such as a view, may hide such a fill.
static bool isFilledWhole(Value buf) {
  for (Operation *user : buf.getUsers()) {
    if (isa<air::ChannelPutOp, memref::DeallocOp>(user))
      continue;
    auto get = dyn_cast<air::ChannelGetOp>(user);
    if (!get || !get.getMixedDstOffsets().empty() ||
        !get.getMixedDstSizes().empty())
      return false;
  }
  return true;
}

// Returns true if every token of `chain` but the last is used only by chain
// members, or by ops that also wait on the last token: the put the chain
// folds into completes with the whole chain.
static bool waitsForWholeChain(ArrayRef<air::ChannelPutOp> chain) {
  Value lastToken = air::ChannelPutOp(chain.back()).getAsyncToken();
  llvm::SmallPtrSet<Operation *, 8> members;
  for (auto p : chain)
    members.insert(p);
  for (air::ChannelPutOp p : chain.drop_back())
    for (Operation *user : p.getAsyncToken().getUsers())
      if (!members.contains(user) &&
          !llvm::is_contained(user->getOperands(), lastToken))
        return false;
  return true;
}

// Replaces `chain` by `folded`, created before its last put.
static void replaceChain(ArrayRef<air::ChannelPutOp> chain,
                         air::ChannelPutOp folded,
                         llvm::DenseSet<Operation *> &erased) {
  air::ChannelPutOp first = chain.front();
  folded->setDiscardableAttrs(first->getDiscardableAttrDictionary());
  for (air::ChannelPutOp p : chain)
    p.getAsyncToken().replaceAllUsesWith(folded.getAsyncToken());
  for (air::ChannelPutOp p : llvm::reverse(chain)) {
    erased.insert(p);
    p->erase();
  }
}

// Folds `chain`, puts of one static shape, into a single put whose outer dims
// step through the chain's start offsets. Returns false, changing nothing, if
// the starts do not form a lattice or the folded put exceeds `limits`.
static bool foldLatticeChain(ArrayRef<air::ChannelPutOp> chain,
                             SmallVector<int64_t> offsets,
                             SmallVector<int64_t> sizes,
                             SmallVector<int64_t> strides,
                             const DmaBdLimits &limits,
                             llvm::DenseSet<Operation *> &erased) {
  air::ChannelPutOp first = chain.front();
  SmallVector<int64_t> lin;
  for (auto p : chain) {
    SmallVector<int64_t> o, sz, st;
    getStaticPattern(p, o, sz, st);
    lin.push_back(air::getLinearOffset(o, st));
  }
  SmallVector<int64_t> dims, steps;
  if (!findLattice(lin, dims, steps))
    return false;
  // Drop unit dims, moving their offset into the innermost offset when it is a
  // whole number of innermost strides.
  {
    SmallVector<int64_t> o, sz, st;
    int64_t extra = 0;
    int64_t inner = strides.back();
    for (size_t i = 0; i + 1 < sizes.size(); i++) {
      if (sizes[i] == 1 && inner != 0 &&
          (offsets[i] * strides[i]) % inner == 0) {
        extra += offsets[i] * strides[i] / inner;
        continue;
      }
      o.push_back(offsets[i]);
      sz.push_back(sizes[i]);
      st.push_back(strides[i]);
    }
    o.push_back(offsets.back() + extra);
    sz.push_back(sizes.back());
    st.push_back(strides.back());
    offsets = o;
    sizes = sz;
    strides = st;
  }
  if (limits.dims >= 0 && (int)(dims.size() + sizes.size()) > limits.dims)
    return false;
  for (auto [d, st] : llvm::zip(dims, steps))
    if ((limits.maxWrap >= 0 && d > limits.maxWrap) || !limits.strideFits(st))
      return false;

  OpBuilder b(chain.back());
  auto idx = [&](ArrayRef<int64_t> v) {
    SmallVector<OpFoldResult> r;
    for (auto x : v)
      r.push_back(b.getIndexAttr(x));
    return r;
  };
  SmallVector<int64_t> newOffsets(dims.size(), 0), newSizes(dims),
      newStrides(steps);
  newOffsets.append(offsets);
  newSizes.append(sizes);
  newStrides.append(strides);
  SmallVector<Value> deps(first.getAsyncDependencies());
  auto folded = air::ChannelPutOp::create(
      b, first.getLoc(), air::AsyncTokenType::get(b.getContext()), deps,
      first.getChanName(), first.getIndices(), first.getSrc(), idx(newOffsets),
      idx(newSizes), idx(newStrides),
      /*pad_before=*/nullptr, /*pad_after=*/nullptr);
  replaceChain(chain, folded, erased);
  return true;
}

// The number of elements `put` reads if they form one dense row-major run:
// the innermost dim steps by one element, and every other dim of size above
// one by the elements of the dims inside it.
static std::optional<int64_t> denseRunLength(air::ChannelPutOp put) {
  auto sizes = put.getMixedSrcSizes();
  auto strides = put.getMixedSrcStrides();
  if (sizes.empty() || sizes.size() != strides.size() ||
      put.getMixedSrcOffsets().size() != sizes.size() ||
      getConstantIntValue(strides.back()) != 1)
    return std::nullopt;
  int64_t run = 1;
  for (auto [size, stride] : llvm::reverse(llvm::zip(sizes, strides))) {
    auto sz = getConstantIntValue(size);
    auto st = getConstantIntValue(stride);
    if (!sz || !st || *sz < 1 || (*sz > 1 && *st != run))
      return std::nullopt;
    run *= *sz;
  }
  return run;
}

// The first element `put` reads, as a linear index: `constant` plus, for
// each offset known only at run time, the offset times `factors`' entry for
// it.
static void linearStart(air::ChannelPutOp put, int64_t &constant,
                        llvm::MapVector<Value, int64_t> &factors) {
  for (auto [o, st] :
       llvm::zip(put.getMixedSrcOffsets(), put.getMixedSrcStrides())) {
    int64_t stride = *getConstantIntValue(st);
    if (auto c = getConstantIntValue(o))
      constant += *c * stride;
    else
      factors[cast<Value>(o)] += stride;
  }
}

// How many elements after the first element `a` reads the first element `b`
// reads, if that is a constant.
static std::optional<int64_t> startDelta(air::ChannelPutOp a,
                                         air::ChannelPutOp b) {
  int64_t constant = 0;
  llvm::MapVector<Value, int64_t> factors;
  linearStart(b, constant, factors);
  constant = -constant;
  for (auto &[v, f] : factors)
    f = -f;
  linearStart(a, constant, factors);
  MLIRContext *ctx = a.getContext();
  AffineExpr e = getAffineConstantExpr(-constant, ctx);
  SmallVector<Value> operands;
  for (auto [v, f] : factors) {
    if (!f)
      continue;
    e = e - getAffineDimExpr(operands.size(), ctx) * f;
    operands.push_back(v);
  }
  if (operands.empty())
    return -constant;
  using VB = ValueBoundsConstraintSet;
  FailureOr<int64_t> d = VB::computeConstantBound(
      presburger::BoundType::EQ,
      VB::Variable(AffineMap::get(operands.size(), 0, e), operands));
  if (failed(d))
    return std::nullopt;
  return *d;
}

// Folds `chain`, dense runs that each start where the one before ends, into
// one put of the whole run. The puts may have different shapes and offsets
// known only at run time.
static void foldDenseRunChain(ArrayRef<air::ChannelPutOp> chain,
                              llvm::DenseSet<Operation *> &erased) {
  air::ChannelPutOp first = chain.front();
  int64_t total = 0;
  for (auto p : chain)
    total += *denseRunLength(p);
  OpBuilder b(chain.back());
  Location loc = first.getLoc();
  int64_t constant = 0;
  llvm::MapVector<Value, int64_t> factors;
  linearStart(first, constant, factors);
  Value start;
  auto add = [&](Value v) {
    start = start ? arith::AddIOp::create(b, loc, start, v).getResult() : v;
  };
  for (auto [v, f] : factors) {
    if (f == 0)
      continue;
    add(f == 1 ? v
               : arith::MulIOp::create(
                     b, loc, v, arith::ConstantIndexOp::create(b, loc, f))
                     .getResult());
  }
  if (constant || !start)
    add(arith::ConstantIndexOp::create(b, loc, constant));
  SmallVector<Value> deps(first.getAsyncDependencies());
  auto folded = air::ChannelPutOp::create(
      b, loc, air::AsyncTokenType::get(b.getContext()), deps,
      first.getChanName(), first.getIndices(), first.getSrc(),
      SmallVector<OpFoldResult>{start},
      SmallVector<OpFoldResult>{b.getIndexAttr(total)},
      SmallVector<OpFoldResult>{b.getIndexAttr(1)},
      /*pad_before=*/nullptr, /*pad_after=*/nullptr);
  replaceChain(chain, folded, erased);
}

// Folds the chain of puts from `space` starting at `first` into a single put
// that sends the same data in the same order with one BD instead of one per
// put. Puts of one static shape whose starts form a lattice become the outer
// dims of that shape; dense runs that continue each other become one run.
static void foldPutChainFrom(air::ChannelPutOp first, air::MemorySpace space,
                             const DmaBdLimits &limits,
                             llvm::DenseSet<Operation *> &erased) {
  if (!first.getAsyncToken() || first.getDest() || !readsFrom(first, space) ||
      isRefed(first) || isPadded(first) || !isFilledWhole(first.getSrc()))
    return;
  auto buildChain = [&](auto fits) {
    SmallVector<air::ChannelPutOp> chain{first};
    while (auto next = nextInChain(chain.back(), first, space, fits))
      chain.push_back(next);
    return chain;
  };
  SmallVector<int64_t> offsets, sizes, strides;
  if (getStaticPattern(first, offsets, sizes, strides)) {
    auto chain = buildChain([&](air::ChannelPutOp, air::ChannelPutOp next) {
      SmallVector<int64_t> o, sz, st;
      return getStaticPattern(next, o, sz, st) && sz == sizes && st == strides;
    });
    if (chain.size() > 1 && waitsForWholeChain(chain) &&
        foldLatticeChain(chain, offsets, sizes, strides, limits, erased))
      return;
  }
  if (!denseRunLength(first))
    return;
  auto chain = buildChain([](air::ChannelPutOp prev, air::ChannelPutOp next) {
    // The run of `next` starts where the run of `prev` ends.
    return denseRunLength(next) &&
           startDelta(prev, next) == denseRunLength(prev);
  });
  if (chain.size() > 1 && waitsForWholeChain(chain))
    foldDenseRunChain(chain, erased);
}

// Folds, in program order, every chain of puts from `space` in `region`.
static void foldChannelPutChains(Region *region, air::MemorySpace space,
                                 const DmaBdLimits &limits) {
  SmallVector<air::ChannelPutOp> puts;
  region->walk([&](air::ChannelPutOp put) { puts.push_back(put); });
  llvm::DenseSet<Operation *> erased;
  for (auto put : puts)
    if (!erased.contains(put))
      foldPutChainFrom(put, space, limits, erased);
}

class AIROptimizeMemtileDMABDs
    : public xilinx::air::impl::AIROptimizeMemtileDMABDsBase<
          AIROptimizeMemtileDMABDs> {

public:
  AIROptimizeMemtileDMABDs() = default;
  AIROptimizeMemtileDMABDs(const AIROptimizeMemtileDMABDs &pass) {}
  AIROptimizeMemtileDMABDs(
      const ::xilinx::air::AIROptimizeMemtileDMABDsOptions &options)
      : AIROptimizeMemtileDMABDsBase(options) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect, air::airDialect, AIE::AIEDialect>();
  }

  void runOnOperation() override {
    // A module pass, though it optimizes one function at a time: deciding to
    // unroll a loop counts a channel's puts in the whole module, which a pass
    // run on other functions at the same time would be rewriting.
    SmallVector<func::FuncOp> funcs(getOperation().getOps<func::FuncOp>());
    for (func::FuncOp f : funcs)
      runOnFunction(f);
  }

  void runOnFunction(func::FuncOp func) {
    auto device = AIE::symbolizeAIEDevice(clDevice);
    if (!device) {
      func.emitOpError("Invalid aie.device option");
      signalPassFailure();
      return;
    }
    if (isa<AIE::AIE1TargetModel>(AIE::getTargetModel(*device))) {
      func.emitOpError("AIE1 architecture does not come with memtiles.");
      signalPassFailure();
      return;
    }
    DmaBdLimits limits =
        getDmaBdLimits(AIE::getTargetModel(*device), MemorySpace::L3);
    // Preprocess the IR's L2 dma bds by applying loop splitting, fusion and
    // specialization patterns.
    llvm::SetVector<air::SegmentOp> segs;
    func.walk([&](air::SegmentOp seg) { segs.insert(seg); });
    DmaBdLimits l2Limits =
        getDmaBdLimits(AIE::getTargetModel(*device), MemorySpace::L2);
    for (auto seg : segs) {
      foldChannelPutChains(&seg.getBody(), air::MemorySpace::L2, l2Limits);
      air::applyAIRIsolateAsyncDmaLoopNestsPattern(&seg.getBody());
      air::applyAIRSpecializeChannelWrapAndStridePattern(
          &seg.getBody(), limits,
          /*enableForLoopUnrolling*/ true, /*enableRepeatAtHighestDim*/ false,
          /*skipZeroStride*/ true);

      // Create wait_all to synchronize body.
      IRRewriter rewriter(func.getContext());
      if (air::isAsyncOp(seg)) {
        OpBuilder::InsertionGuard guard(rewriter);
        auto segEndWaitAll =
            generateWaitAllToTerminateBlock(seg.getBody().front(), rewriter,
                                            /*isBlocking*/ true);
        if (!segEndWaitAll)
          signalPassFailure();
        // Label this wait_all as the end of a segment body so that later
        // passes can identify it for reconfiguration operations.
        segEndWaitAll->setAttr("air.segment_end", rewriter.getUnitAttr());
      }
    }
  }

private:
};

// Whether an access pattern covers all of `type`, each element once: from
// offset 0, its dims sorted by stride step through the elements without gap
// or overlap (the innermost by 1, each next by the previous stride times its
// size), in any order, and their sizes multiply to the memref's size.
static bool coversMemref(ArrayRef<OpFoldResult> offsets,
                         ArrayRef<OpFoldResult> sizes,
                         ArrayRef<OpFoldResult> strides, MemRefType type) {
  if (offsets.empty() && sizes.empty() && strides.empty())
    return true;
  if (!type.hasStaticShape() || sizes.size() != strides.size() ||
      !llvm::all_of(offsets,
                    [](OpFoldResult o) { return isConstantIntValue(o, 0); }))
    return false;
  SmallVector<std::pair<int64_t, int64_t>> dims; // (stride, size)
  for (auto [sz, st] : llvm::zip(sizes, strides)) {
    auto szc = getConstantIntValue(sz), stc = getConstantIntValue(st);
    if (!szc || !stc || *szc <= 0)
      return false;
    if (*szc > 1)
      dims.push_back({*stc, *szc});
  }
  llvm::sort(dims);
  int64_t next = 1;
  for (auto [stride, size] : dims) {
    if (stride != next)
      return false;
    next = stride * size;
  }
  return next == type.getNumElements();
}

static bool mayAccess(Value memref, bool write);
static bool writesAllWithoutReading(Operation *op, Value memref);

// Whether `loop` writes every element of `memref` and does not read it: its
// body only writes it, stepping through one dim by the step from 0 to the
// dim's end with the others covered whole, either with one vector write or
// through a subview of that slice that one vector write covers.
static bool loopWritesAll(scf::ForOp loop, Value memref, MemRefType type) {
  auto lb = getConstantIntValue(loop.getLowerBound());
  auto ub = getConstantIntValue(loop.getUpperBound());
  auto step = getConstantIntValue(loop.getStep());
  if (!lb || !ub || !step || *lb != 0 || !type.hasStaticShape())
    return false;
  Value iv = loop.getInductionVar();
  ArrayRef<int64_t> shape = type.getShape();
  // In the body, or alone in an air.execute there.
  auto inBody = [&](Operation *op) {
    Operation *parent = op->getParentOp();
    if (isa_and_present<air::ExecuteOp>(parent))
      parent = parent->getParentOp();
    return parent == loop.getOperation();
  };
  // The one vector write of `target` covering it from its origin.
  auto soleWholeWrite = [&](Value target) -> bool {
    auto users = llvm::to_vector(target.getUsers());
    if (users.size() != 1)
      return false;
    auto write = dyn_cast<vector::TransferWriteOp>(users.front());
    return write && inBody(write) && writesAllWithoutReading(write, target);
  };
  // Dims: `slice[d]` is the extent written at the loop's position in dim d,
  // which must be the step in the stepped dim and the whole dim elsewhere.
  auto stepsThrough = [&](ArrayRef<OpFoldResult> offsets,
                          ArrayRef<int64_t> slice) {
    bool stepped = false;
    for (auto [d, off] : llvm::enumerate(offsets)) {
      if (dyn_cast<Value>(off) == iv) {
        if (stepped || slice[d] != *step || *ub != shape[d])
          return false;
        stepped = true;
      } else if (!isConstantIntValue(off, 0) || slice[d] != shape[d]) {
        return false;
      }
    }
    return stepped;
  };
  Operation *only = nullptr;
  for (Operation *user : memref.getUsers()) {
    if (!loop->isAncestor(user))
      continue;
    if (only)
      return false;
    only = user;
  }
  if (!only || !inBody(only))
    return false;
  if (auto write = dyn_cast<vector::TransferWriteOp>(only)) {
    if (write.getMask() || !write.getPermutationMap().isMinorIdentity())
      return false;
    ArrayRef<int64_t> vec = write.getVectorType().getShape();
    if (vec.size() > shape.size())
      return false;
    SmallVector<int64_t> slice(shape.size() - vec.size(), 1);
    llvm::append_range(slice, vec);
    return stepsThrough(getAsOpFoldResult(write.getIndices()), slice);
  }
  if (auto sv = dyn_cast<memref::SubViewOp>(only)) {
    if (!llvm::all_of(sv.getMixedStrides(),
                      [](OpFoldResult s) { return isConstantIntValue(s, 1); }))
      return false;
    SmallVector<int64_t> slice;
    for (OpFoldResult sz : sv.getMixedSizes()) {
      auto c = getConstantIntValue(sz);
      if (!c)
        return false;
      slice.push_back(*c);
    }
    return stepsThrough(sv.getMixedOffsets(), slice) &&
           soleWholeWrite(sv.getResult());
  }
  return false;
}

// Whether `op` writes every element of `memref` and does not read it.
static bool writesAllWithoutReading(Operation *op, Value memref) {
  auto type = dyn_cast<MemRefType>(memref.getType());
  if (!type)
    return false;
  if (auto get = dyn_cast<air::ChannelGetOp>(op))
    return get.getMemref() == memref &&
           coversMemref(get.getMixedOffsets(), get.getMixedSizes(),
                        get.getMixedStrides(), type);
  if (auto dma = dyn_cast<air::DmaMemcpyNdOp>(op))
    return dma.getDstMemref() == memref && dma.getSrcMemref() != memref &&
           coversMemref(dma.getMixedDstOffsets(), dma.getMixedDstSizes(),
                        dma.getMixedDstStrides(), type);
  if (auto fill = dyn_cast<linalg::FillOp>(op))
    return fill.getOutputs().front() == memref &&
           !llvm::is_contained(fill.getInputs(), memref);
  if (auto copy = dyn_cast<memref::CopyOp>(op))
    return copy.getTarget() == memref && copy.getSource() != memref;
  // A store into a buffer of one element writes all of it.
  if (auto store = dyn_cast<memref::StoreOp>(op))
    return store.getMemRef() == memref && type.hasStaticShape() &&
           type.getNumElements() == 1;
  // A vector write of the buffer's shape, from its origin: the vector's dims
  // are the trailing dims, the leading ones of size 1.
  if (auto write = dyn_cast<vector::TransferWriteOp>(op)) {
    ArrayRef<int64_t> vec = write.getVectorType().getShape();
    ArrayRef<int64_t> shape = type.getShape();
    return write.getBase() == memref && !write.getMask() &&
           write.getPermutationMap().isMinorIdentity() &&
           type.hasStaticShape() && vec.size() <= shape.size() &&
           shape.take_back(vec.size()) == vec &&
           llvm::all_of(shape.drop_back(vec.size()),
                        [](int64_t d) { return d == 1; }) &&
           llvm::all_of(write.getIndices(),
                        [](Value i) { return isConstantIntValue(i, 0); });
  }
  if (auto loop = dyn_cast<scf::ForOp>(op))
    return loopWritesAll(loop, memref, type);
  return false;
}

// Whether any use of `memref` may write it (`write`) or read it (`!write`).
// Uses known not to are skipped; views of it and the hierarchy ops it is
// passed to are looked into.
static bool mayAccess(Value memref, bool write) {
  for (OpOperand &use : memref.getUses()) {
    Operation *user = use.getOwner();
    if (isa<memref::DeallocOp>(user))
      continue;
    if (auto view = dyn_cast<ViewLikeOpInterface>(user)) {
      if (view.getViewSource() == memref &&
          !mayAccess(user->getResult(0), write))
        continue;
      return true;
    }
    if (auto hier = dyn_cast<air::HierarchyInterface>(user)) {
      for (unsigned i = 0; i < hier.getNumKernelOperands(); i++)
        if (hier.getKernelOperand(i) == memref &&
            mayAccess(hier.getKernelArgument(i), write))
          return true;
      continue;
    }
    bool reads = true, writes = true;
    if (isa<air::ChannelPutOp, memref::LoadOp, vector::TransferReadOp>(user))
      writes = false;
    else if (isa<air::ChannelGetOp, memref::StoreOp, vector::TransferWriteOp,
                 linalg::FillOp>(user))
      reads = false;
    else if (auto dma = dyn_cast<air::DmaMemcpyNdOp>(user)) {
      writes = dma.getDstMemref() == memref;
      reads = dma.getSrcMemref() == memref;
    } else if (auto copy = dyn_cast<memref::CopyOp>(user)) {
      writes = copy.getTarget() == memref;
      reads = copy.getSource() == memref;
    } else if (auto linalgOp = dyn_cast<linalg::LinalgOp>(user)) {
      writes = linalgOp.isDpsInit(&use);
      reads = !writes || linalgOp.payloadUsesValueFromOperand(&use);
    }
    if (write ? writes : reads)
      return true;
  }
  return false;
}

// Whether an affine.if on constants and the tile ids of a herd of constant
// size holds for every tile (true), for none (false), or depends on the tile.
static std::optional<bool> affineIfForEveryTile(affine::AffineIfOp ifOp) {
  SmallVector<SmallVector<int64_t>> choices;
  int64_t combos = 1;
  for (Value v : ifOp.getOperands()) {
    if (auto c = getConstantIntValue(v)) {
      choices.push_back({*c});
      continue;
    }
    auto herd = air::getHerdArgOwner(v);
    if (!herd)
      return std::nullopt;
    std::optional<int64_t> size;
    for (auto [id, sz] : llvm::zip(herd.getIds(), herd.getSizeOperands()))
      if (id == v)
        size = getConstantIntValue(sz);
    if (!size || *size <= 0 || (combos *= *size) > 4096)
      return std::nullopt;
    choices.push_back(llvm::to_vector(llvm::seq<int64_t>(0, *size)));
  }
  IntegerSet set = ifOp.getIntegerSet();
  MLIRContext *ctx = ifOp.getContext();
  bool anyTrue = false, anyFalse = false;
  SmallVector<size_t> pick(choices.size(), 0);
  for (int64_t n = 0; n < combos; n++) {
    SmallVector<AffineExpr> dims, syms;
    for (unsigned i = 0; i < choices.size(); i++) {
      auto c = getAffineConstantExpr(choices[i][pick[i]], ctx);
      (i < set.getNumDims() ? dims : syms).push_back(c);
    }
    bool holds = true;
    for (unsigned i = 0; i < set.getNumConstraints(); i++) {
      auto v = dyn_cast<AffineConstantExpr>(simplifyAffineExpr(
          set.getConstraint(i).replaceDimsAndSymbols(dims, syms), 0, 0));
      if (!v)
        return std::nullopt;
      holds &= set.isEq(i) ? v.getValue() == 0 : v.getValue() >= 0;
    }
    (holds ? anyTrue : anyFalse) = true;
    for (unsigned i = 0; i < pick.size(); i++) {
      if (++pick[i] < choices[i].size())
        break;
      pick[i] = 0;
    }
  }
  if (anyTrue != anyFalse)
    return anyTrue;
  return std::nullopt;
}

// How a block first accesses a buffer: not at all, by writing all of it
// without reading it, or otherwise (or in a way not modelled).
enum class FirstAccess { None, WholeWrite, Other };

// A loop's induction variable taken at one value, to look at one iteration.
struct IvAt {
  Value iv;
  int64_t value = 0;
};

// The elements a channel get or DMA writes into `memref` (`write`), or a
// channel put or DMA reads from it (`!write`), if its pattern is constant once
// `at.iv` is `at.value`: offset o, sizes n and strides s address
// Σ (o_d + i_d) * s_d for 0 <= i_d < n_d; an empty pattern, a read of the whole
// buffer, all of it. Empty for anything else.
static SmallVector<int64_t> constantAccessedPositions(Operation *op,
                                                      Value memref, bool write,
                                                      IvAt at = {}) {
  SmallVector<OpFoldResult> offsets, sizes, strides;
  if (auto get = dyn_cast<air::ChannelGetOp>(op)) {
    if (!write || get.getMemref() != memref)
      return {};
    offsets = get.getMixedOffsets();
    sizes = get.getMixedSizes();
    strides = get.getMixedStrides();
  } else if (auto put = dyn_cast<air::ChannelPutOp>(op)) {
    if (write || put.getMemref() != memref)
      return {};
    offsets = put.getMixedOffsets();
    sizes = put.getMixedSizes();
    strides = put.getMixedStrides();
  } else if (auto dma = dyn_cast<air::DmaMemcpyNdOp>(op)) {
    if (dma.getSrcMemref() == dma.getDstMemref())
      return {};
    if (write && dma.getDstMemref() == memref) {
      offsets = dma.getMixedDstOffsets();
      sizes = dma.getMixedDstSizes();
      strides = dma.getMixedDstStrides();
    } else if (!write && dma.getSrcMemref() == memref) {
      offsets = dma.getMixedSrcOffsets();
      sizes = dma.getMixedSrcSizes();
      strides = dma.getMixedSrcStrides();
    } else {
      return {};
    }
  } else {
    return {};
  }
  auto type = cast<MemRefType>(memref.getType());
  if (!write && sizes.empty() && type.hasStaticShape())
    return llvm::to_vector(llvm::seq<int64_t>(0, type.getNumElements()));
  if (sizes.empty() || sizes.size() != strides.size() ||
      offsets.size() != sizes.size())
    return {};
  auto constant = [&](OpFoldResult v) -> std::optional<int64_t> {
    if (at.iv && dyn_cast<Value>(v) == at.iv)
      return at.value;
    return getConstantIntValue(v);
  };
  SmallVector<int64_t> o, n, st;
  int64_t count = 1;
  for (auto [off, sz, str] : llvm::zip(offsets, sizes, strides)) {
    auto oc = constant(off), nc = getConstantIntValue(sz),
         sc = getConstantIntValue(str);
    if (!oc || !nc || !sc || *nc <= 0)
      return {};
    o.push_back(*oc);
    n.push_back(*nc);
    st.push_back(*sc);
    count *= *nc;
    if (count > (1 << 20))
      return {};
  }
  SmallVector<int64_t> positions;
  SmallVector<int64_t> idx(n.size(), 0);
  for (int64_t k = 0; k < count; k++) {
    int64_t pos = 0;
    for (unsigned d = 0; d < n.size(); d++)
      pos += (o[d] + idx[d]) * st[d];
    positions.push_back(pos);
    for (int d = n.size() - 1; d >= 0; d--) {
      if (++idx[d] < n[d])
        break;
      idx[d] = 0;
    }
  }
  return positions;
}

// The first access to `memref` in `block`, with `at.iv` at `at.value` if set.
// An air.execute, a hierarchy op the buffer is passed to, and the arms of a
// branch are looked into. A branch some arms of which write the whole buffer
// and the others do not touch it leaves the next access to decide.
static FirstAccess firstAccess(Block &block, Value memref, IvAt at = {}) {
  // Writes of parts of the buffer seen so far, and reads only of what they
  // wrote: the buffer is written whole once they cover it.
  auto type = dyn_cast<MemRefType>(memref.getType());
  llvm::BitVector covered;
  bool partial = false;
  for (Operation &o : block) {
    if (!llvm::any_of(memref.getUsers(),
                      [&](Operation *u) { return o.isAncestor(u); }))
      continue;
    if (writesAllWithoutReading(&o, memref))
      return FirstAccess::WholeWrite;
    if (type && type.hasStaticShape() && type.getNumElements() <= (1 << 20)) {
      SmallVector<int64_t> written =
          constantAccessedPositions(&o, memref, /*write=*/true, at);
      if (!written.empty()) {
        if (!partial)
          covered.resize(type.getNumElements());
        partial = true;
        for (int64_t pos : written) {
          if (pos < 0 || pos >= (int64_t)covered.size())
            return FirstAccess::Other;
          covered.set(pos);
        }
        if (covered.all())
          return FirstAccess::WholeWrite;
        continue;
      }
      // A read of elements written above sees nothing an earlier run of the
      // block left.
      if (partial) {
        SmallVector<int64_t> read =
            constantAccessedPositions(&o, memref, /*write=*/false, at);
        if (!read.empty() && llvm::all_of(read, [&](int64_t pos) {
              return pos >= 0 && pos < (int64_t)covered.size() &&
                     covered.test(pos);
            }))
          continue;
      }
    }
    if (partial)
      return FirstAccess::Other;
    // An execute or hierarchy op that leaves the buffer alone passes the
    // question on to the ops after it.
    if (auto exec = dyn_cast<air::ExecuteOp>(o)) {
      FirstAccess inner = firstAccess(exec.getBody(), memref, at);
      if (inner != FirstAccess::None)
        return inner;
      continue;
    }
    if (auto hier = dyn_cast<air::HierarchyInterface>(o)) {
      std::optional<unsigned> arg;
      for (unsigned i = 0; i < hier.getNumKernelOperands(); i++)
        if (hier.getKernelOperand(i) == memref) {
          if (arg)
            return FirstAccess::Other;
          arg = i;
        }
      if (!arg)
        return FirstAccess::Other;
      FirstAccess inner =
          firstAccess(o.getRegion(0).front(), hier.getKernelArgument(*arg), at);
      if (inner != FirstAccess::None)
        return inner;
      continue;
    }
    if (isa<scf::IfOp, affine::AffineIfOp, scf::IndexSwitchOp>(o)) {
      // An affine.if on tile ids that every tile takes the same way: only
      // that arm runs.
      SmallVector<Region *> arms;
      auto affineIf = dyn_cast<affine::AffineIfOp>(o);
      std::optional<bool> always =
          affineIf ? affineIfForEveryTile(affineIf) : std::nullopt;
      if (always)
        arms.push_back(*always ? &affineIf.getThenRegion()
                               : &affineIf.getElseRegion());
      else
        for (Region &r : o.getRegions())
          arms.push_back(&r);
      bool allWrite = true;
      for (Region *rp : arms) {
        Region &r = *rp;
        FirstAccess arm =
            r.empty() ? FirstAccess::None : firstAccess(r.front(), memref, at);
        if (arm == FirstAccess::Other)
          return FirstAccess::Other;
        allWrite &= arm == FirstAccess::WholeWrite;
      }
      if (allWrite)
        return FirstAccess::WholeWrite;
      continue;
    }
    return FirstAccess::Other;
  }
  return FirstAccess::None;
}

// Whether no read of `memref` in `block` can see what an earlier run of the
// block left in it: its first access, on every way through, writes all of it.
static bool writtenWholeFirst(Block &block, Value memref) {
  return firstAccess(block, memref) != FirstAccess::Other;
}

// Whether no iteration of `loop` reads what an earlier one left in `memref`:
// its body writes it whole first, or, for an scf.for of constant bounds, each
// iteration reads only elements it wrote itself before.
static bool noIterationReadsAnEarlierOne(Operation *loop, Value memref) {
  Block &body =
      cast<LoopLikeOpInterface>(loop).getLoopRegions().front()->front();
  if (writtenWholeFirst(body, memref))
    return true;
  auto forOp = dyn_cast<scf::ForOp>(loop);
  auto type = dyn_cast<MemRefType>(memref.getType());
  if (!forOp || !type || !type.hasStaticShape())
    return false;
  auto lb = getConstantIntValue(forOp.getLowerBound());
  auto ub = getConstantIntValue(forOp.getUpperBound());
  auto step = getConstantIntValue(forOp.getStep());
  if (!lb || !ub || !step || *step <= 0 || *ub <= *lb)
    return false;
  int64_t trips = llvm::divideCeil(*ub - *lb, *step);
  if (trips * type.getNumElements() > (1 << 24))
    return false;
  for (int64_t v = *lb; v < *ub; v += *step)
    if (firstAccess(body, memref, {forOp.getInductionVar(), v}) ==
        FirstAccess::Other)
      return false;
  return true;
}

// Fuse pairs of alloc and dealloc into the inner-most loop-like op's body,
// which contains all uses of the memref.
template <typename OpTy>
struct AIRFuseAllocDeallocToLoopLike : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    // Skip if the loop-like op is not the inner-most loop of a perfect loop
    // nest.
    Region *opRegion = op.getLoopRegions().front();
    Block *opBlock = &opRegion->front();
    if (hasNImpureOps(opBlock, 1))
      if (llvm::any_of(opBlock->without_terminator(), [](Operation &o) {
            return isa_and_present<LoopLikeOpInterface>(o);
          }))
        return failure();

    llvm::SetVector<Value> usedValsDefedAbove, usedMemrefsDefedAbove;
    getUsedValuesDefinedAbove(*opRegion, usedValsDefedAbove);
    for (auto v : usedValsDefedAbove)
      if (isa<MemRefType>(v.getType()))
        usedMemrefsDefedAbove.insert(v);

    auto memrefIsOnlyUsedInRegionOrByDealloc = [](Region *region,
                                                  Value memref) {
      return llvm::all_of(memref.getUsers(), [region](Operation *user) {
        return isa<memref::DeallocOp>(user) ||
               region->isAncestor(user->getParentRegion());
      });
    };

    // Preserve explicitly pinned scratch and activation buffers. Moving an
    // opaque callee's scratch into the loop disqualifies otherwise initialized
    // weight buffers from the following ping-pong transformation.
    auto carriesNoSink = [](Value memref) {
      Operation *defOp = memref.getDefiningOp();
      if (!defOp)
        return false;
      if (defOp->hasAttr(air::attrs::DisableAllocSink))
        return true;
      // air-dependency wraps the allocation but keeps its attributes inside.
      if (auto exec = dyn_cast<air::ExecuteOp>(defOp))
        for (auto alloc : exec.template getOps<memref::AllocOp>())
          if (alloc->hasAttr(air::attrs::DisableAllocSink))
            return true;
      return false;
    };

    // Get candidate allocs and deallocs to be fused.
    std::vector<std::pair<memref::AllocOp, memref::DeallocOp>> allocsDeallocs;
    std::vector<std::pair<air::ExecuteOp, air::ExecuteOp>> allocDeallocExecs;
    for (auto memref : usedMemrefsDefedAbove) {
      if (!memrefIsOnlyUsedInRegionOrByDealloc(opRegion, memref))
        continue;
      if (carriesNoSink(memref))
        continue;
      // Inside the loop the buffer is fresh on every iteration: only move it
      // there if no iteration reads what an earlier one left in it (it is
      // never written, never read, or each iteration writes what it reads
      // first).
      if (mayAccess(memref, /*write=*/true) &&
          mayAccess(memref, /*write=*/false) &&
          !noIterationReadsAnEarlierOne(op.getOperation(), memref))
        continue;
      air::ExecuteOp allocExec = nullptr;
      air::ExecuteOp deallocExec = nullptr;
      memref::AllocOp alloc = nullptr;
      memref::DeallocOp dealloc = nullptr;
      auto defOp = memref.getDefiningOp();
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(defOp))
        allocExec = exec;
      else if (auto a = dyn_cast_if_present<memref::AllocOp>(defOp))
        alloc = a;
      else
        continue;
      auto deallocOpt = memref::findDealloc(memref);
      if (deallocOpt && *deallocOpt) {
        if (auto exec = dyn_cast_if_present<air::ExecuteOp>(
                (*deallocOpt)->getParentOp()))
          deallocExec = exec;
        else if (auto d = dyn_cast_if_present<memref::DeallocOp>(*deallocOpt))
          dealloc = d;
      }
      if (allocExec)
        allocDeallocExecs.push_back(std::make_pair(allocExec, deallocExec));
      else if (alloc)
        allocsDeallocs.push_back(std::make_pair(alloc, dealloc));
    }

    // Fuse async allocs and deallocs, i.e. alloc and dealloc enclosed in an
    // air.execute.
    IRMapping remap;
    if (failed(fuseAllocDeallocExecsIntoBlock(opBlock, rewriter, remap,
                                              allocDeallocExecs)))
      return failure();
    // The call above drops the execs it cannot move.
    if (allocDeallocExecs.empty() && allocsDeallocs.empty())
      return failure();

    // Fuse non-async allocs and deallocs.
    for (auto [alloc, dealloc] : allocsDeallocs) {
      rewriter.moveOpBefore(alloc, opBlock,
                            opBlock->without_terminator().begin());
      if (!dealloc)
        continue;
      if (opBlock->mightHaveTerminator())
        rewriter.moveOpBefore(dealloc, opBlock->getTerminator());
      else
        rewriter.moveOpBefore(dealloc, opBlock, opBlock->getOperations().end());
    }
    return success();
  }

private:
};

// Fuse pairs of alloc and dealloc into the inner-most air.hierarchy op's body,
// which contains all uses of the memref.
template <typename OpTy>
struct AIRFuseAllocDeallocToAIRHierarchy : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    llvm::SetVector<Value> usedMemrefsDefedAbove;
    for (auto v : op->getOperands())
      if (isa<MemRefType>(v.getType()))
        usedMemrefsDefedAbove.insert(v);

    auto memrefIsOnlyUsedByOpOrByDealloc = [](Operation *o, Value memref) {
      return llvm::all_of(memref.getUsers(), [o](Operation *user) {
        return isa<memref::DeallocOp>(user) || o == user;
      });
    };
    auto crossesLoop = [&](Value memref) {
      Region *defRegion = memref.getParentRegion();
      for (Operation *p = op->getParentOp();
           p && defRegion->isAncestor(p->getParentRegion());
           p = p->getParentOp())
        if (isa<LoopLikeOpInterface>(p))
          return true;
      return false;
    };
    // Get candidate allocs and deallocs to be fused.
    std::vector<std::pair<Operation *, Operation *>> allocsDeallocs;
    std::vector<std::pair<Operation *, Operation *>> allocDeallocExecs;
    for (auto memref : usedMemrefsDefedAbove) {
      if (!memrefIsOnlyUsedByOpOrByDealloc(op, memref))
        continue;
      // Do not sink a shared L1 herd operand carrying a cross-core
      // producer/consumer dependence into the SPMD herd body: sinking would
      // give each core a private copy and break neighbor L1 communication.
      if (auto herd = dyn_cast<air::HerdOp>(op.getOperation()))
        if (air::herdBufferHasCrossCoreDependence(herd, memref))
          continue;
      // Across a loop between the alloc and the op, the buffer would be fresh
      // on every iteration: only sink if no iteration reads what an earlier
      // one left in it (as for loops, above).
      if (crossesLoop(memref) && mayAccess(memref, /*write=*/true) &&
          mayAccess(memref, /*write=*/false) &&
          !writtenWholeFirst(*op->getBlock(), memref))
        continue;
      air::ExecuteOp allocExec = nullptr;
      air::ExecuteOp deallocExec = nullptr;
      memref::AllocOp alloc = nullptr;
      memref::DeallocOp dealloc = nullptr;
      auto defOp = memref.getDefiningOp();
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(defOp))
        allocExec = exec;
      else if (auto a = dyn_cast_if_present<memref::AllocOp>(defOp))
        alloc = a;
      else
        continue;
      auto deallocOpt = memref::findDealloc(memref);
      if (deallocOpt && *deallocOpt) {
        if (auto exec = dyn_cast_if_present<air::ExecuteOp>(
                (*deallocOpt)->getParentOp()))
          deallocExec = exec;
        else if (auto d = dyn_cast_if_present<memref::DeallocOp>(*deallocOpt))
          dealloc = d;
      }
      if (allocExec)
        allocDeallocExecs.push_back(std::make_pair(allocExec, deallocExec));
      else if (alloc)
        allocsDeallocs.push_back(std::make_pair(alloc, dealloc));
    }
    if (allocDeallocExecs.empty() && allocsDeallocs.empty())
      return failure();
    // Fuse async allocs and deallocs, i.e. alloc and dealloc enclosed in an
    // air.execute.
    SmallVector<Value> deps = op.getAsyncDependencies();
    SmallVector<Value> kernelOpers = op.getKernelOperands();
    for (auto [alloc, dealloc] :
         llvm::concat<std::pair<Operation *, Operation *>>(allocDeallocExecs,
                                                           allocsDeallocs)) {
      Value memref = nullptr;
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(alloc))
        memref = alloc->getResult(1);
      else
        memref = dyn_cast_if_present<memref::AllocOp>(alloc).getMemref();
      // By position: one value may feed several kernel operands.
      for (unsigned i = 0; i < op.getNumKernelOperands(); i++)
        if (op.getKernelOperand(i) == memref)
          rewriter.replaceAllUsesWith(op.getKernelArgument(i), memref);
      // Remove alloc and dealloc results from the new herd's arg list.
      llvm::erase(kernelOpers, memref);
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(alloc))
        llvm::erase(deps, exec.getAsyncToken());
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(dealloc))
        llvm::erase(deps, exec.getAsyncToken());
      auto addDepToAllocUsersInRegion = [](air::ExecuteOp alloc, Region *dest) {
        Value memref = alloc->getResult(1);
        SmallVector<Operation *> asyncUsers;
        dest->walk([memref, &asyncUsers](Operation *user) {
          if (!llvm::is_contained(user->getOperands(), memref))
            return;
          if (air::isAsyncOp(user))
            asyncUsers.push_back(user);
          else if (auto exec =
                       dyn_cast_if_present<air::ExecuteOp>(user->getParentOp()))
            asyncUsers.push_back(exec);
        });
        for (auto user : asyncUsers)
          air::addAsyncDependencyIfNew(user, alloc.getAsyncToken());
      };
      auto addDepToDeallocInRegion = [](air::ExecuteOp dealloc, Value memref,
                                        Region *dest) {
        SmallVector<Operation *> asyncUsers;
        dest->walk([dealloc, memref, &asyncUsers](Operation *user) {
          if (user == dealloc)
            return;
          if (!llvm::is_contained(user->getOperands(), memref))
            return;
          if (air::isAsyncOp(user))
            asyncUsers.push_back(user);
          else if (auto exec =
                       dyn_cast_if_present<air::ExecuteOp>(user->getParentOp()))
            asyncUsers.push_back(exec);
        });
        // Find parents to asyncUsers in blk
        llvm::SetVector<Operation *> asyncUsersInDest;
        for (auto user : asyncUsers) {
          if (!dest->isAncestor(user->getParentRegion()))
            continue;
          asyncUsersInDest.insert(dest->findAncestorOpInRegion(*user));
        }
        for (auto user : asyncUsersInDest)
          air::addAsyncDependencyIfNew(dealloc, air::getAsyncTokenFromOp(user));
      };
      auto resolveDepFromAllocExec = [](AsyncOpInterface alloc,
                                        air::HierarchyInterface dest) {
        Region &destRegion = dest.getBody();
        SmallVector<Value> erasedD;
        for (auto d : alloc.getAsyncDependencies()) {
          if (destRegion.isAncestor(d.getParentRegion()))
            continue;
          erasedD.push_back(d);
          air::addAsyncDependencyIfNew(dest.getOperation(), d);
        }
        for (auto d : erasedD)
          air::eraseAsyncDependencyFromAsyncOp(alloc, d);
        return;
      };
      auto resolveDepToExecs = [](PatternRewriter &rewriter,
                                  SmallVector<air::ExecuteOp> execs,
                                  air::HierarchyInterface dest) {
        IRMapping remap;
        llvm::DenseMap<air::ExecuteOp, air::WaitAllOp> execToWaitAll;
        for (auto exec : execs) {
          rewriter.setInsertionPoint(exec);
          execToWaitAll[exec] =
              air::replaceAsyncOpWithWaitAll(rewriter, remap, exec);
        }
        for (auto exec : execs) {
          auto waitAll = execToWaitAll[exec];
          Region &destRegion = dest.getBody();
          rewriter.replaceUsesWithIf(
              exec.getAsyncToken(), waitAll.getAsyncToken(),
              [&destRegion, &execs](OpOperand &u) {
                return !destRegion.isAncestor(
                           u.getOwner()->getParentRegion()) &&
                       !llvm::is_contained(execs, u.getOwner());
              });
        }
        return;
      };
      auto resolveDepFromDeallocExec = [](AsyncOpInterface delloc,
                                          air::HierarchyInterface dest) {
        Region &destRegion = dest.getBody();
        SmallVector<Value> erasedD;
        for (auto d : delloc.getAsyncDependencies()) {
          if (destRegion.isAncestor(d.getParentRegion()))
            continue;
          erasedD.push_back(d);
        }
        for (auto d : erasedD)
          air::eraseAsyncDependencyFromAsyncOp(delloc, d);
        return;
      };
      SmallVector<air::ExecuteOp> execs;
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(alloc)) {
        resolveDepFromAllocExec(exec, op);
        execs.push_back(exec);
      }
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(dealloc)) {
        resolveDepFromDeallocExec(exec, op);
        execs.push_back(exec);
      }
      resolveDepToExecs(rewriter, execs, op);
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(dealloc))
        addDepToDeallocInRegion(exec, alloc->getResult(1), &op.getBody());
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(alloc))
        addDepToAllocUsersInRegion(exec, &op.getBody());

      // Move alloc and dealloc
      rewriter.moveOpBefore(alloc, &op.getBody().front(),
                            op.getBody().front().without_terminator().begin());
      if (dealloc)
        rewriter.moveOpBefore(dealloc, op.getBody().front().getTerminator());
    }

    // Update air.hierarchy args.
    rewriter.setInsertionPoint(op);
    auto newHerd =
        OpTy::create(rewriter, op->getLoc(), deps, op.getSizeOperands(),
                     kernelOpers, (bool)op.getAsyncToken(), op->getAttrs());
    for (unsigned i = 0; i < op.getNumDims(); i++) {
      rewriter.replaceAllUsesWith(op.getIds()[i], newHerd.getIds()[i]);
      rewriter.replaceAllUsesWith(op.getSize()[i], newHerd.getSize()[i]);
    }
    // Every occurrence of a sunk memref was dropped, so the remaining operands
    // map to the new op in order.
    unsigned newIdx = 0;
    for (unsigned i = 0; i < op.getNumKernelOperands(); i++)
      if (llvm::is_contained(kernelOpers, op.getKernelOperand(i)))
        rewriter.replaceAllUsesWith(op.getKernelArgument(i),
                                    newHerd.getKernelArgument(newIdx++));
    Block &newBody = newHerd.getBody().front();
    Block::iterator insertPt = newBody.begin();
    for (Operation &o :
         llvm::make_early_inc_range(op.getBody().front().without_terminator()))
      rewriter.moveOpBefore(&o, &newBody, insertPt);
    rewriter.replaceOp(op, newHerd);
    return success();
  }

private:
};

// Fuse pairs of alloc and dealloc into the inner-most region, which contains
// all uses of the memref.
class AIRFuseAllocDealloc
    : public xilinx::air::impl::AIRFuseAllocDeallocBase<AIRFuseAllocDealloc> {

public:
  AIRFuseAllocDealloc() = default;
  AIRFuseAllocDealloc(const AIRFuseAllocDealloc &pass) {}

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<air::airDialect>();
  }

  void runOnOperation() override {
    auto func = getOperation();
    MLIRContext *ctx = &getContext();
    RewritePatternSet patterns(ctx);
    populateAIRFuseAllocDeallocPatterns(patterns);
    (void)applyPatternsGreedily(func, std::move(patterns));
  }

private:
};

// Shrink the size of each memref based on the actual access pattern. This
// avoids allocating buffers which are too large.
class AIRShrinkMemrefSizesByAccess
    : public xilinx::air::impl::AIRShrinkMemrefSizesByAccessBase<
          AIRShrinkMemrefSizesByAccess> {
public:
  AIRShrinkMemrefSizesByAccess() = default;
  AIRShrinkMemrefSizesByAccess(const AIRShrinkMemrefSizesByAccess &pass) {}
  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect, air::airDialect>();
  }
  void runOnOperation() override {
    // A module pass, though it shrinks one function at a time: it updates the
    // declaration a func.call reaches, which other functions may call too.
    SmallVector<func::FuncOp> funcs(getOperation().getOps<func::FuncOp>());
    for (func::FuncOp f : funcs)
      runOnFunction(f);
  }

  void runOnFunction(func::FuncOp funcOp) {
    MLIRContext *ctx = &getContext();
    RewritePatternSet patterns(&getContext());
    patterns.insert<ShrinkMemrefSizesByAccessPattern,
                    UpdateSubViewOutputTypeAfterMemrefShrinkage,
                    UpdateExpandShapeTypeAfterMemrefShrinkage,
                    UpdateCollapseShapeTypeAfterMemrefShrinkage>(ctx);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
    // Update func.call declaration after memref shrinkage
    SmallVector<memref::AllocOp> shrunkMemallocs;
    funcOp.walk([&](memref::AllocOp op) {
      if (op->hasAttr("air.shrinkage"))
        shrunkMemallocs.push_back(op);
    });
    // Find indirect funcCall users of memref.
    auto getFuncCallIndirUser = [](Operation *u,
                                   SmallVector<func::CallOp> &funcCalls) {
      if (auto funcCall = dyn_cast_if_present<func::CallOp>(u))
        funcCalls.push_back(funcCall);
      else if (auto subview = dyn_cast_if_present<memref::SubViewOp>(u)) {
        for (auto subViewUser : subview.getResult().getUsers())
          if (auto funcCall = dyn_cast_if_present<func::CallOp>(subViewUser))
            funcCalls.push_back(funcCall);
      }
    };
    SmallVector<func::CallOp> funcCalls;
    for (auto alloc : shrunkMemallocs) {
      Value memref = alloc.getMemref();
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(alloc->getParentOp()))
        memref = exec.getResult(1);
      for (auto user : memref.getUsers()) {
        getFuncCallIndirUser(user, funcCalls);
        if (auto herdOp = dyn_cast_if_present<air::HerdOp>(user)) {
          auto herdArg = herdOp.getTiedKernelArgument(memref);
          if (!herdArg)
            continue;
          for (auto userInHerd : herdArg.getUsers())
            getFuncCallIndirUser(userInHerd, funcCalls);
        }
      }
    }
    auto updateFuncOpInputTypesFromCall = [](func::CallOp callOp) {
      // Fetch name.
      StringRef fnName = callOp.getCallee();
      auto fnDecl = dyn_cast_or_null<func::FuncOp>(SymbolTable::lookupSymbolIn(
          callOp->getParentOfType<ModuleOp>(), fnName));
      if (!fnDecl) {
        callOp->emitOpError("expected function declaration");
        return;
      }
      // Update function's argument types.
      auto functionType = fnDecl.getFunctionType();
      auto newArgTypes = llvm::to_vector<6>(callOp.getOperandTypes());
      auto newFunctionType = FunctionType::get(fnDecl.getContext(), newArgTypes,
                                               functionType.getResults());
      fnDecl.setType(newFunctionType);
    };
    for (auto funcCall : funcCalls)
      updateFuncOpInputTypesFromCall(funcCall);
  }

private:
};

} // namespace air
} // namespace xilinx

namespace xilinx {
namespace air {

std::unique_ptr<Pass> createAIRHoistDmaInAccumPattern() {
  return std::make_unique<AIRHoistDmaInAccumPattern>();
}

std::unique_ptr<Pass> createAIRAnnotateFrontAndBackOpsInForPattern() {
  return std::make_unique<AIRAnnotateFrontAndBackOpsInForPattern>();
}

std::unique_ptr<Pass> createAIRHoistMemallocInForPattern() {
  return std::make_unique<AIRHoistMemallocInForPattern>();
}

std::unique_ptr<Pass> createAIRUnrollLoopForPipeliningPattern() {
  return std::make_unique<AIRUnrollLoopForPipeliningPattern>();
}

std::unique_ptr<Pass> createAIRConstructPingPongDependencyPattern() {
  return std::make_unique<AIRConstructPingPongDependencyPattern>();
}

std::unique_ptr<Pass> createAIRHoistOpsNotUsingPingPongPattern() {
  return std::make_unique<AIRHoistOpsNotUsingPingPongPattern>();
}

std::unique_ptr<Pass> createAIRBroadcastDetection() {
  return std::make_unique<AIRBroadcastDetection>();
}

std::unique_ptr<Pass> createAIRPingPongTransformationPattern() {
  return std::make_unique<AIRPingPongTransformationPattern>();
}
std::unique_ptr<OperationPass<ModuleOp>> createAIRPingPongTransformationPattern(
    const AIRPingPongTransformationPatternOptions &options) {
  return std::make_unique<AIRPingPongTransformationPattern>(options);
}

std::unique_ptr<Pass> createAIRLabelScfForLoopForPingPongPattern() {
  return std::make_unique<AIRLabelScfForLoopForPingPongPattern>();
}

std::unique_ptr<Pass> createAIRSpecializeChannelWrapAndStridePattern() {
  return std::make_unique<AIRSpecializeChannelWrapAndStridePattern>();
}

// std::unique_ptr<mlir::Pass> createAIRDependencyScheduleOptPass() {
//   return std::make_unique<AIRDependencyScheduleOpt>();
// }

std::unique_ptr<Pass> createAIREnforceChannelFifoOrder() {
  return std::make_unique<AIREnforceChannelFifoOrder>();
}

std::unique_ptr<Pass> createAIRInterleaveHostTrips() {
  return std::make_unique<AIRInterleaveHostTrips>();
}

std::unique_ptr<Pass> createAIRVerifyChannelFifoOrder() {
  return std::make_unique<AIRVerifyChannelFifoOrder>();
}

std::unique_ptr<Pass> createAIRFuseChannels() {
  return std::make_unique<AIRFuseChannels>();
}
std::unique_ptr<OperationPass<ModuleOp>>
createAIRFuseChannels(const AIRFuseChannelsOptions &options) {
  return std::make_unique<AIRFuseChannels>(options);
}

std::unique_ptr<Pass> createAIRIsolateAsyncDmaLoopNests() {
  return std::make_unique<AIRIsolateAsyncDmaLoopNests>();
}

std::unique_ptr<Pass> createAIRLoopFusion() {
  return std::make_unique<AIRLoopFusion>();
}

std::unique_ptr<Pass> createAIROptimizeShimDMABDs() {
  return std::make_unique<AIROptimizeShimDMABDs>();
}
std::unique_ptr<Pass>
createAIROptimizeShimDMABDs(AIROptimizeShimDMABDsOptions options) {
  return std::make_unique<AIROptimizeShimDMABDs>(options);
}

std::unique_ptr<Pass> createAIROptimizeMemtileDMABDs() {
  return std::make_unique<AIROptimizeMemtileDMABDs>();
}
std::unique_ptr<Pass>
createAIROptimizeMemtileDMABDs(AIROptimizeMemtileDMABDsOptions options) {
  return std::make_unique<AIROptimizeMemtileDMABDs>(options);
}

std::unique_ptr<Pass> createAIRFuseAllocDealloc() {
  return std::make_unique<AIRFuseAllocDealloc>();
}

std::unique_ptr<Pass> createAIRShrinkMemrefSizesByAccess() {
  return std::make_unique<AIRShrinkMemrefSizesByAccess>();
}

// Fold affine.apply operations on loop induction variables into the loop
// bounds. Returns success if any transformation was applied.
FailureOr<scf::ForOp> foldAffineApplyIntoLoopBounds(scf::ForOp forOp,
                                                    RewriterBase &rewriter) {
  // Find the affine.apply operation in the loop body that operates on
  // the loop's induction variable with single use
  affine::AffineApplyOp targetApply;
  Value loopIV = forOp.getInductionVar();

  forOp.walk([&](affine::AffineApplyOp applyOp) {
    // Check if this affine.apply operates on the loop induction variable
    // and matches the criteria in foldSingleAffineApplyIntoScfForBounds
    if (applyOp.getAffineMap().getNumInputs() == 1) {
      Value operand = applyOp.getOperand(0);
      if (operand == loopIV && operand.hasOneUse() &&
          !applyOp.getResult().use_empty()) {
        targetApply = applyOp;
        return;
      }
    }
  });

  if (!targetApply)
    return failure();

  // Reuse the existing utility function
  return foldSingleAffineApplyIntoScfForBounds(forOp, targetApply, rewriter);
}

void populateAIRFuseAllocDeallocPatterns(RewritePatternSet &patterns) {
  patterns.insert<AIRFuseAllocDeallocToLoopLike<scf::ForOp>,
                  AIRFuseAllocDeallocToLoopLike<scf::ParallelOp>,
                  AIRFuseAllocDeallocToAIRHierarchy<air::HerdOp>,
                  AIRFuseAllocDeallocToAIRHierarchy<air::SegmentOp>,
                  AIRFuseAllocDeallocToAIRHierarchy<air::LaunchOp>>(
      patterns.getContext());
}

void populateAIRAnnotateFrontAndBackOpsInForPatterns(
    RewritePatternSet &patterns) {
  patterns.insert<AnnotateFrontAndBackOpsInForPattern>(patterns.getContext());
}

void populateAIRCanonicalizeChannelWrapAndStridePatterns(
    RewritePatternSet &patterns, const DmaBdLimits &limits,
    bool &enableRepeatAtHighestDim) {
  MLIRContext *ctx = patterns.getContext();
  patterns.insert<
      AIRCanonicalizeChannelPutGetOpWrapAndStrideList<air::ChannelPutOp>,
      AIRCanonicalizeChannelPutGetOpWrapAndStrideList<air::ChannelGetOp>>(
      ctx, limits, enableRepeatAtHighestDim);
}

void applyAIRSpecializeChannelWrapAndStridePattern(
    Region *region, const DmaBdLimits &limits, bool enableForLoopUnrolling,
    bool enableRepeatAtHighestDim, bool skipZeroStride,
    bool keepInterleavedHostTransfers) {
  (void)AIRSpecializeChannelWrapAndStrideImpl(
      region, limits, enableForLoopUnrolling, enableRepeatAtHighestDim,
      skipZeroStride, keepInterleavedHostTransfers);
}

void applyAIRIsolateAsyncDmaLoopNestsPattern(
    Region *region, bool keepInterleavedHostTransfers) {
  (void)AIRIsolateAsyncDmaLoopNestsImpl(region, keepInterleavedHostTransfers);
}

} // namespace air
} // namespace xilinx
