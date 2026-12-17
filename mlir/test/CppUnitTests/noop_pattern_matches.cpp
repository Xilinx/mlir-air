// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// Patterns that find nothing left to do must say so. A match reported as a
// rewrite makes the greedy driver sweep the function again, up to its
// iteration limit, without ever settling.

#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Transform/AIRDependencyScheduleOpt.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <functional>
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

// The alloc and dealloc around the loop move into it on the first run.
static const char *fuseIR = R"mlir(
  air.channel @channel_0 [1, 1]
  func.func @f() {
    %c0 = arith.constant 0 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    %t0, %buf = air.execute -> (memref<4x1x64x64xbf16>) {
      %alloc = memref.alloc() : memref<4x1x64x64xbf16>
      air.execute_terminator %alloc : memref<4x1x64x64xbf16>
    }
    %l = scf.for %i = %c0 to %c512 step %c256 iter_args(%t = %t0) -> (!air.async.token) {
      %p = air.channel.put async [%t] @channel_0[] (%buf[] [] []) : (memref<4x1x64x64xbf16>)
      scf.yield %p : !air.async.token
    }
    %t1 = air.execute [%l] {
      memref.dealloc %buf : memref<4x1x64x64xbf16>
    }
    return
  })mlir";

// The get after the alloc is the front of the loop body, the put the back.
static const char *annotateIR = R"mlir(
  air.channel @channel_0 [1, 1]
  air.channel @channel_1 [1, 1]
  func.func @f() {
    %c1 = arith.constant 1 : index
    %h = air.herd @herd_0 async tile (%x, %y) in (%sx = %c1, %sy = %c1) {
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c512 = arith.constant 512 : index
      %t0 = air.wait_all async
      %l = scf.for %i = %c0 to %c512 step %c64 iter_args(%t = %t0) -> (!air.async.token) {
        %ta, %buf = air.execute [%t] -> (memref<32x32xbf16, 2>) {
          %alloc = memref.alloc() : memref<32x32xbf16, 2>
          air.execute_terminator %alloc : memref<32x32xbf16, 2>
        }
        %g = air.channel.get async [%ta] @channel_0[] (%buf[] [] []) : (memref<32x32xbf16, 2>)
        %p = air.channel.put async [%g] @channel_1[] (%buf[] [] []) : (memref<32x32xbf16, 2>)
        %td = air.execute [%g] {
          memref.dealloc %buf : memref<32x32xbf16, 2>
        }
        scf.yield %p : !air.async.token
      } {unroll = 2 : i32}
    }
    return
  })mlir";

// The loop yields a token made before it, so its back is outside the loop.
static const char *outsideBackIR = R"mlir(
  air.channel @channel_0 [1, 1]
  func.func @f() {
    %c1 = arith.constant 1 : index
    %h = air.herd @herd_0 async tile (%x, %y) in (%sx = %c1, %sy = %c1) {
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c512 = arith.constant 512 : index
      %t0 = air.wait_all async
      %w = air.wait_all async {tag = "outside"}
      %l = scf.for %i = %c0 to %c512 step %c64 iter_args(%t = %t0) -> (!air.async.token) {
        %ta, %buf = air.execute [%t] -> (memref<32x32xbf16, 2>) {
          %alloc = memref.alloc() : memref<32x32xbf16, 2>
          air.execute_terminator %alloc : memref<32x32xbf16, 2>
        }
        %g = air.channel.get async [%ta] @channel_0[] (%buf[] [] []) : (memref<32x32xbf16, 2>)
        %td = air.execute [%g] {
          memref.dealloc %buf : memref<32x32xbf16, 2>
        }
        scf.yield %w : !air.async.token
      } {unroll = 2 : i32}
    }
    return
  })mlir";

static bool hasAttr(ModuleOp m, StringRef name) {
  bool found = false;
  m.walk([&](Operation *op) { found |= op->hasAttr(name); });
  return found;
}

static void check(MLIRContext &ctx, const std::string &name, const char *ir,
                  std::function<void(RewritePatternSet &)> populate,
                  std::function<bool(ModuleOp)> rewritten) {
  auto m = parseSourceString<ModuleOp>(ir, &ctx);
  expect(name + ": parses", !!m);
  if (!m)
    return;
  RewritePatternSet set(&ctx);
  populate(set);
  FrozenRewritePatternSet patterns(std::move(set));
  bool changed = false;
  expect(name + ": converges",
         succeeded(applyPatternsGreedily(m->getOperation(), patterns,
                                         GreedyRewriteConfig(), &changed)));
  expect(name + ": first run rewrites", changed && rewritten(*m));
  changed = true;
  (void)applyPatternsGreedily(m->getOperation(), patterns,
                              GreedyRewriteConfig(), &changed);
  expect(name + ": second run reports no change", !changed);
}

// An annotation that lands outside the loop is still a rewrite.
static void checkBackOutsideLoop(MLIRContext &ctx) {
  auto m = parseSourceString<ModuleOp>(outsideBackIR, &ctx);
  expect("outside back: parses", !!m);
  if (!m)
    return;
  Operation *outside = nullptr;
  m->walk([&](Operation *op) {
    if (op->hasAttr("tag"))
      outside = op;
  });
  RewritePatternSet set(&ctx);
  air::populateAIRAnnotateFrontAndBackOpsInForPatterns(set);
  FrozenRewritePatternSet patterns(std::move(set));
  (void)applyPatternsGreedily(m->getOperation(), patterns);
  expect("outside back: annotated", outside->hasAttr("async_back"));
  // Everything in the loop is annotated already; only the outside op changes.
  outside->removeAttr("async_back");
  bool changed = false;
  (void)applyPatternsGreedily(m->getOperation(), patterns,
                              GreedyRewriteConfig(), &changed);
  expect("outside back: re-annotated", outside->hasAttr("async_back"));
  expect("outside back: reported as a change", changed);
}

int main() {
  MLIRContext ctx;
  ctx.loadDialect<air::airDialect, arith::ArithDialect, func::FuncDialect,
                  memref::MemRefDialect, scf::SCFDialect>();
  check(ctx, "fuse-alloc-dealloc", fuseIR,
        air::populateAIRFuseAllocDeallocPatterns, [](ModuleOp m) {
          bool inLoop = false;
          m.walk([&](memref::AllocOp a) {
            inLoop |= !!a->getParentOfType<scf::ForOp>();
          });
          return inLoop;
        });
  check(ctx, "annotate-front-and-back", annotateIR,
        air::populateAIRAnnotateFrontAndBackOpsInForPatterns, [](ModuleOp m) {
          return hasAttr(m, "async_front") && hasAttr(m, "async_back");
        });
  checkBackOutsideLoop(ctx);
  if (failures) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "PASS\n";
  return 0;
}
