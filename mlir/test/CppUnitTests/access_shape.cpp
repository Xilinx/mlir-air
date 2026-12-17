// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// getDataAccessShapeFromMemcpyOp only reads the IR. Called from a rewrite
// pattern that then declines, constants it left behind would be folded away
// by the greedy driver as a change, so the driver would never settle.

#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Util/Util.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/MLIRContext.h"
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

static int64_t countOps(ModuleOp m) {
  int64_t n = 0;
  m.walk([&](Operation *) { n++; });
  return n;
}

static std::string str(ArrayRef<int64_t> v) {
  std::string s;
  for (int64_t x : v)
    s += (s.empty() ? "" : "x") + std::to_string(x);
  return s;
}

// Each buffer is read in its top-left corner, by one kind of user.
static const char *ir = R"mlir(
  air.channel @c [1, 1]
  func.func @f(%i: index) {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : bf16
    %chan = memref.alloc() : memref<64x64xbf16>
    air.channel.put @c[] (%chan[0, 0] [16, 32] [64, 1]) : (memref<64x64xbf16>)
    %sv = memref.alloc() : memref<64x64xbf16>
    %view = memref.subview %sv[0, 0] [8, 16] [1, 1] : memref<64x64xbf16> to memref<8x16xbf16, strided<[64, 1]>>
    %vec = memref.alloc() : memref<64x64xbf16>
    %r = vector.transfer_read %vec[%c0, %c0], %pad {in_bounds = [true, true]} : memref<64x64xbf16>, vector<4x8xbf16>
    return
  })mlir";

int main() {
  MLIRContext ctx;
  ctx.loadDialect<air::airDialect, arith::ArithDialect, func::FuncDialect,
                  memref::MemRefDialect, vector::VectorDialect>();
  auto m = parseSourceString<ModuleOp>(ir, &ctx);
  expect("parses", !!m);
  if (!m)
    return 1;
  SmallVector<memref::AllocOp> allocs;
  m->walk([&](memref::AllocOp a) { allocs.push_back(a); });
  expect("three buffers", allocs.size() == 3);
  if (allocs.size() != 3)
    return 1;

  const char *expected[] = {"16x32", "8x16", "4x8"};
  int64_t before = countOps(*m);
  for (auto [alloc, want] : llvm::zip(allocs, expected)) {
    Value memref = alloc.getMemref();
    SmallVector<Operation *> users(memref.getUsers());
    SmallVector<int64_t> bounds =
        air::getDataAccessShapeFromMemcpyOp(memref, users);
    expect(std::string("bounds ") + str(bounds) + " == " + want,
           str(bounds) == want);
  }
  expect("op count " + std::to_string(countOps(*m)) +
             " == " + std::to_string(before),
         countOps(*m) == before);

  if (failures) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "PASS\n";
  return 0;
}
