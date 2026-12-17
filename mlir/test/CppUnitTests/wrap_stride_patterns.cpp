// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Transform/AIRDependencyScheduleOpt.h"
#include "air/Util/Util.h"

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/IR/AIETargetModel.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <iostream>
#include <string>

using namespace mlir;
using namespace xilinx;

static int failures = 0;

static void expect(const std::string &what, bool ok) {
  if (ok)
    return;
  std::cerr << "FAIL " << what << "\n";
  failures++;
}

static int64_t countOps(ModuleOp m) {
  int64_t n = 0;
  m.walk([&](Operation *) { n++; });
  return n;
}

// Wraps and strides the canonicalization has nothing to do for: no unit
// dimension, no contiguous pair to merge, every size and stride within the
// BD limits.
static const char *canonicalIR = R"mlir(
  air.channel @c [1, 1]
  func.func @f(%m: memref<64x64xbf16>) {
    air.channel.put @c[] (%m[0, 0] [32, 32] [64, 1]) : (memref<64x64xbf16>)
    air.channel.get @c[] (%m[0, 0] [32, 32] [64, 1]) : (memref<64x64xbf16>)
    return
  })mlir";

static FrozenRewritePatternSet makePatterns(MLIRContext &ctx) {
  air::DmaBdLimits limits = air::getDmaBdLimits(
      AIE::getTargetModel(AIE::AIEDevice::npu2), air::MemorySpace::L2);
  // The patterns keep a reference to this flag.
  static bool repeatAtHighestDim = false;
  RewritePatternSet patterns(&ctx);
  air::populateAIRCanonicalizeChannelWrapAndStridePatterns(patterns, limits,
                                                           repeatAtHighestDim);
  return FrozenRewritePatternSet(std::move(patterns));
}

// A channel op the patterns decline is left exactly as it was: nothing is
// inserted around it, seen by the driver or not.
static void checkDeclineLeavesIRAlone(MLIRContext &ctx) {
  auto m = parseSourceString<ModuleOp>(canonicalIR, &ctx);
  expect("parses", !!m);
  if (!m)
    return;
  FrozenRewritePatternSet patterns = makePatterns(ctx);
  int64_t before = countOps(*m);
  SmallVector<Operation *> chanOps;
  m->walk([&](air::ChannelInterface op) { chanOps.push_back(op); });
  bool changed = true;
  GreedyRewriteConfig config;
  config.setStrictness(GreedyRewriteStrictness::ExistingOps);
  (void)applyOpPatternsGreedily(chanOps, patterns, config, &changed);
  expect("decline: driver reports no change", !changed);
  expect("decline: op count " + std::to_string(countOps(*m)) +
             " == " + std::to_string(before),
         countOps(*m) == before);
}

// Over the whole module the driver settles: a declined match must not leave
// anything for the next sweep to clean up.
static void checkDriverConverges(MLIRContext &ctx) {
  auto m = parseSourceString<ModuleOp>(canonicalIR, &ctx);
  expect("parses", !!m);
  if (!m)
    return;
  FrozenRewritePatternSet patterns = makePatterns(ctx);
  bool changed = true;
  LogicalResult converged = applyPatternsGreedily(
      m->getOperation(), patterns, GreedyRewriteConfig(), &changed);
  expect("converges", succeeded(converged));
  expect("whole module: driver reports no change", !changed);
}

int main() {
  MLIRContext ctx;
  ctx.loadDialect<air::airDialect, AIE::AIEDialect, arith::ArithDialect,
                  func::FuncDialect, memref::MemRefDialect>();
  checkDeclineLeavesIRAlone(ctx);
  checkDriverConverges(ctx);
  if (failures) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "PASS\n";
  return 0;
}
