//===- AIRDependencyScheduleOpt.h -------------------------------*- C++ -*-===//
//
// Copyright (C) 2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef AIR_DEPENDENCY_SCHEDULE_OPT_H
#define AIR_DEPENDENCY_SCHEDULE_OPT_H

#include "air/Transform/PassDetail.h"
#include "air/Util/Util.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include <memory>

namespace xilinx {
namespace air {

std::unique_ptr<mlir::Pass> createAIRHoistDmaInAccumPattern();

std::unique_ptr<mlir::Pass> createAIRAnnotateFrontAndBackOpsInForPattern();

std::unique_ptr<mlir::Pass> createAIRHoistMemallocInForPattern();

std::unique_ptr<mlir::Pass> createAIRUnrollLoopForPipeliningPattern();

std::unique_ptr<mlir::Pass> createAIRConstructPingPongDependencyPattern();

std::unique_ptr<mlir::Pass> createAIRHoistOpsNotUsingPingPongPattern();

std::unique_ptr<mlir::Pass> createAIRBroadcastDetection();

std::unique_ptr<mlir::Pass> createAIRPingPongTransformationPattern();
std::unique_ptr<OperationPass<ModuleOp>> createAIRPingPongTransformationPattern(
    const AIRPingPongTransformationPatternOptions &);

std::unique_ptr<mlir::Pass> createAIRLabelScfForLoopForPingPongPattern();

std::unique_ptr<mlir::Pass> createAIRSpecializeChannelWrapAndStridePattern();

std::unique_ptr<mlir::Pass> createAIRFuseChannels();
std::unique_ptr<OperationPass<ModuleOp>>
createAIRFuseChannels(const AIRFuseChannelsOptions &);

std::unique_ptr<mlir::Pass> createAIREnforceChannelFifoOrder();
std::unique_ptr<mlir::Pass> createAIRInterleaveHostTrips();

std::unique_ptr<mlir::Pass> createAIRVerifyChannelFifoOrder();

std::unique_ptr<mlir::Pass> createAIRIsolateAsyncDmaLoopNests();

std::unique_ptr<mlir::Pass> createAIRLoopFusion();

std::unique_ptr<mlir::Pass> createAIROptimizeShimDMABDs();
std::unique_ptr<Pass>
createAIROptimizeShimDMABDs(AIROptimizeShimDMABDsOptions options);

std::unique_ptr<mlir::Pass> createAIROptimizeMemtileDMABDs();
std::unique_ptr<Pass>
createAIROptimizeMemtileDMABDs(AIROptimizeMemtileDMABDsOptions options);

std::unique_ptr<mlir::Pass> createAIRFuseAllocDealloc();

std::unique_ptr<mlir::Pass> createAIRShrinkMemrefSizesByAccess();

// Populate patterns for canonicalizing offsets, sizes and strides in air
// channel_interface operations.
void populateAIRCanonicalizeChannelWrapAndStridePatterns(
    RewritePatternSet &patterns, const DmaBdLimits &limits,
    bool &enableRepeatAtHighestDim);

// Populate the patterns of air-fuse-alloc-dealloc.
void populateAIRFuseAllocDeallocPatterns(RewritePatternSet &patterns);

// Populate the pattern that marks the ops at the front and back of the
// dependency graph of each scf.for marked for unrolling.
void populateAIRAnnotateFrontAndBackOpsInForPatterns(
    RewritePatternSet &patterns);

// Apply AIRSpecializeChannelWrapAndStridePattern on region. With
// `keepInterleavedHostTransfers`, a host loop sending several buffers in turn
// on one shim channel is kept for airrt-to-npu to issue as one task.
void applyAIRSpecializeChannelWrapAndStridePattern(
    Region *region, const DmaBdLimits &limits, bool enableForLoopUnrolling,
    bool enableRepeatAtHighestDim, bool skipZeroStride = false,
    bool keepInterleavedHostTransfers = false);

// Apply AIRIsolateAsyncDmaLoopNestsPattern on region. With
// `keepInterleavedHostTransfers`, such host loops stay in one loop.
void applyAIRIsolateAsyncDmaLoopNestsPattern(
    Region *region, bool keepInterleavedHostTransfers = false);

// Fold affine.apply operations on loop induction variables into the loop
// bounds. Returns the new ForOp on success if transformation was applied,
// or the original ForOp if no transformation was needed.
FailureOr<scf::ForOp> foldAffineApplyIntoLoopBounds(scf::ForOp forOp,
                                                    RewriterBase &rewriter);

} // namespace air
} // namespace xilinx

#endif // AIR_DEPENDENCY_SCHEDULE_OPT_H
