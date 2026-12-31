//===- AIRRtToNpuPass.h -----------------------------------------*- C++ -*-===//
//
// Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef AIRRT_TO_NPU_H
#define AIRRT_TO_NPU_H

#include "air/Conversion/PassDetail.h"

#include "mlir/Pass/Pass.h"
#include <memory>

namespace xilinx {
namespace airrt {

using namespace mlir;

std::unique_ptr<mlir::Pass> createAIRRtToNpuPass();
std::unique_ptr<mlir::Pass> createAIRCtrlPktShimSharingPass();
std::unique_ptr<mlir::Pass> createAIRL1BankPlacementPass();

// Give the main device cfg_ / td_ / run_ sequences that keep the configuration
// of each device several funcs drive (see AIRCtrlPktShimSharing).
void addResidentSequences(ModuleOp module);

} // namespace airrt
} // namespace xilinx

#endif // AIRRT_TO_NPU_H
