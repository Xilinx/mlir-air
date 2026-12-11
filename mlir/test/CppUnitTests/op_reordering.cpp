// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Util/Util.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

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

static OwningOpRef<ModuleOp> parse(MLIRContext &ctx, const char *ir) {
  return parseSourceString<ModuleOp>(ir, &ctx);
}

static Operation *tagged(ModuleOp m, StringRef tag) {
  Operation *found = nullptr;
  m.walk([&](Operation *op) {
    if (auto t = op->getAttrOfType<StringAttr>("tag"); t && t == tag)
      found = op;
  });
  return found;
}

// The tags of the ops in `op`'s block, in order.
static std::string order(Operation *op) {
  std::string s;
  for (Operation &o : *op->getBlock())
    if (auto t = o.getAttrOfType<StringAttr>("tag"))
      s += (s.empty() ? "" : " ") + t.str();
  return s;
}

static void checkMoveWithPureBackwardSlice(MLIRContext &ctx) {
  // `op` moves before `dest`, which it uses: `x` and `dest`, the slice ops not
  // ahead of where `op` lands, go with it, operands first; `c` stays.
  const char *before = R"mlir(
    func.func @f(%a: index) -> index {
      %c = arith.constant {tag = "c"} 1 : index
      %u = arith.constant {tag = "u"} 2 : index
      %d = arith.addi %a, %a {tag = "dest"} : index
      %x = arith.muli %c, %a {tag = "x"} : index
      %v = arith.constant {tag = "v"} 3 : index
      %y = arith.addi %x, %d {tag = "op"} : index
      return {tag = "ret"} %y : index
    })mlir";
  auto m = parse(ctx, before);
  bool moved = air::moveWithPureBackwardSlice(tagged(*m, "op"),
                                              tagged(*m, "dest"), false);
  expect("before: moved", moved);
  expect("before: order is " + order(tagged(*m, "op")),
         order(tagged(*m, "op")) == "c u x dest op v ret");
  expect("before: verifies", succeeded(verify(*m)));

  // `op` moves right after `dest`: `x`, after `dest`, goes with it; `c`,
  // before `dest`, stays.
  const char *after = R"mlir(
    func.func @f(%a: index) -> index {
      %c = arith.constant {tag = "c"} 1 : index
      %d = arith.addi %a, %a {tag = "dest"} : index
      %x = arith.muli %a, %a {tag = "x"} : index
      %y = arith.addi %c, %x {tag = "op"} : index
      return {tag = "ret"} %y : index
    })mlir";
  m = parse(ctx, after);
  moved = air::moveWithPureBackwardSlice(tagged(*m, "op"), tagged(*m, "dest"),
                                         true);
  expect("after: moved", moved);
  expect("after: order is " + order(tagged(*m, "op")),
         order(tagged(*m, "op")) == "c dest x op ret");
  expect("after: verifies", succeeded(verify(*m)));

  // Not past a user of its result.
  const char *user = R"mlir(
    func.func @f(%a: index) -> index {
      %d = arith.addi %a, %a {tag = "dest"} : index
      %y = arith.addi %a, %a {tag = "op"} : index
      %z = arith.addi %y, %a {tag = "user"} : index
      return {tag = "ret"} %z : index
    })mlir";
  m = parse(ctx, user);
  moved = air::moveWithPureBackwardSlice(tagged(*m, "op"), tagged(*m, "user"),
                                         true);
  expect("user: not moved", !moved);
  expect("user: order is " + order(tagged(*m, "op")),
         order(tagged(*m, "op")) == "dest op user ret");
}

static void checkAsyncDependencies(MLIRContext &ctx) {
  // A channel.get has more operands than its async dependencies, so its
  // operand segment sizes must follow.
  const char *ir = R"mlir(
    air.channel @ch [2]
    func.func @f(%m: memref<4xi32>, %i: index) {
      %t0 = air.wait_all async {tag = "t0"}
      %t1 = air.wait_all async {tag = "t1"}
      %t2 = air.wait_all async {tag = "t2"}
      %g = air.channel.get async [%t0] @ch[%i] (%m[] [] []) {tag = "g"} : (memref<4xi32>)
      %h = air.channel.get async [%t0] @ch[%i] (%m[] [] []) {tag = "h"} : (memref<4xi32>)
      return
    })mlir";
  auto m = parse(ctx, ir);
  Value t0 = tagged(*m, "t0")->getResult(0);
  Value t1 = tagged(*m, "t1")->getResult(0);
  Value t2 = tagged(*m, "t2")->getResult(0);
  auto g = cast<air::ChannelGetOp>(tagged(*m, "g"));
  auto h = cast<air::ChannelGetOp>(tagged(*m, "h"));

  air::addAsyncDependencies(g, {t1, t2});
  air::addAsyncDependency(h, t1);
  air::addAsyncDependency(h, t2);
  expect("add: same operands as one at a time",
         llvm::equal(g->getOperands(), h->getOperands()));
  StringRef segments =
      OpTrait::AttrSizedOperandSegments<void>::getOperandSegmentSizeAttr();
  expect("add: same segment sizes as one at a time",
         g->getAttr(segments) == h->getAttr(segments));
  expect("add: deps",
         llvm::equal(g.getAsyncDependencies(), ArrayRef<Value>{t2, t1, t0}));
  expect("add: indices", g.getIndices().size() == 1);

  air::eraseAsyncDependencies(g, 0, 2);
  air::eraseAsyncDependency(h, 0);
  air::eraseAsyncDependency(h, 0);
  expect("erase: same operands as one at a time",
         llvm::equal(g->getOperands(), h->getOperands()));
  expect("erase: same segment sizes as one at a time",
         g->getAttr(segments) == h->getAttr(segments));
  expect("erase: deps",
         llvm::equal(g.getAsyncDependencies(), ArrayRef<Value>{t0}));
  expect("erase: indices", g.getIndices().size() == 1);

  air::addAsyncDependencies(g, {});
  air::eraseAsyncDependencies(g, 0, 0);
  expect("none: deps",
         llvm::equal(g.getAsyncDependencies(), ArrayRef<Value>{t0}));
  expect("verifies", succeeded(verify(*m)));
}

int main() {
  MLIRContext ctx;
  ctx.loadDialect<air::airDialect, arith::ArithDialect, func::FuncDialect,
                  memref::MemRefDialect>();
  checkMoveWithPureBackwardSlice(ctx);
  checkAsyncDependencies(ctx);
  if (failures) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "PASS\n";
  return 0;
}
