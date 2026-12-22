//===- AIRToAIECalls.h ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// How a core calls an external kernel, shared by air-to-aie and
// air-to-aie-direct.
//
//===----------------------------------------------------------------------===//

#ifndef AIR_TO_AIE_CALLS_H
#define AIR_TO_AIE_CALLS_H

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace xilinx {
namespace air {

/// A declaration in `device` of the external function `name`, called with
/// `callType`. Memref layouts are dropped: external kernels take bare
/// pointers.
mlir::func::FuncOp declareExternalCallee(AIE::DeviceOp device, AIE::CoreOp core,
                                         llvm::StringRef name,
                                         mlir::FunctionType callType);

/// Casts the operands of `call`, and its results back, where their types
/// differ from `fn`'s in layout or memory space. Returns the call, which is a
/// new one if a result type changed.
mlir::func::CallOp matchCallToCallee(mlir::func::CallOp call,
                                     mlir::func::FuncOp fn);

} // namespace air
} // namespace xilinx

#endif // AIR_TO_AIE_CALLS_H
