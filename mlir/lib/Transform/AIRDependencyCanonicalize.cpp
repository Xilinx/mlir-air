//===- AIRDependencyCanonicalize.cpp ----------------------------*- C++ -*-===//
//
// Copyright (C) 2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "air/Transform/AIRDependencyCanonicalize.h"
#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Util/Dependency.h"
#include "air/Util/DependencyDot.h"
#include "llvm/Support/Path.h"

using namespace mlir;

#define DEBUG_TYPE "air-dependency-canonicalize"

namespace xilinx {
namespace air {

class AIRDependencyCanonicalize
    : public xilinx::air::impl::AIRDependencyCanonicalizeBase<
          AIRDependencyCanonicalize> {

public:
  AIRDependencyCanonicalize() = default;
  AIRDependencyCanonicalize(const AIRDependencyCanonicalize &pass) {}

  dependencyCanonicalizer canonicalizer;

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect, air::airDialect>();
  }

  void runOnOperation() override {
    auto module = getOperation();

    for (auto func : module.getOps<func::FuncOp>()) {
      // Re-trace ops which depend on air.hierarchies
      // (Removes obsolete dep edges after -canonicalize)
      if (failed(canonicalizer.redoDepTraceIfDepOnHier(func)))
        signalPassFailure();

      // Drop the dependencies another dependency of the same op implies.
      pruneImpliedDependencies(func);

      ChannelLookupCacheScope channelLookups;
      // Dump DOT files if requested: the graph of the result.
      if (clDumpGraph) {
        dependencyGraph graph = dependencyGraph(func, true);
        dependencyContext ctx;
        if (failed(canonicalizer.parseCommandGraphs(func, graph, ctx)))
          return signalPassFailure();
        std::string dumpDir = clDumpDir;
        dumpDotGraphFiles(graph, dumpDir);
        SmallString<128> combinedPath(dumpDir);
        llvm::sys::path::append(combinedPath, "combined.dot");
        dumpCombinedDotGraph(graph, std::string(combinedPath));
      }

      // Cleanup op ids. Only leave dma, channel and hierarchy ids.
      canonicalizer.renumberIds(func, dep_ctx);
    }
  }

private:
  xilinx::air::dependencyContext dep_ctx;
};

} // namespace air
} // namespace xilinx

namespace xilinx {
namespace air {

std::unique_ptr<mlir::Pass> createAIRDependencyCanonicalizePass() {
  return std::make_unique<AIRDependencyCanonicalize>();
}

} // namespace air
} // namespace xilinx
