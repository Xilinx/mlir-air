//===- AIRToAIEDirect.h -----------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef AIR_TO_AIE_DIRECT_H
#define AIR_TO_AIE_DIRECT_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace xilinx {
namespace air {

std::unique_ptr<mlir::Pass> createAIRToAIEDirectPass();

} // namespace air
} // namespace xilinx

#endif // AIR_TO_AIE_DIRECT_H
