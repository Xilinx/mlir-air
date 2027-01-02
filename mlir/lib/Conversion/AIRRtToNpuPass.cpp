//===- AIRRtToNpuPass.cpp --------------------------------------*- C++ -*-===//
//
// Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "air/Conversion/AIRRtToNpuPass.h"
#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Dialect/AIRRt/AIRRtDialect.h"
#include "air/Dialect/AIRRt/AIRRtOps.h"
#include "air/Transform/AIRDependencyScheduleOpt.h"
#include "air/Util/Util.h"

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/IR/AIETargetModel.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"

#include "mlir/Dialect/Affine/Analysis/LoopAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include <cstddef>

#define DEBUG_TYPE "airrt-to-npu-pass"

using namespace mlir;

// Path B: airrt-to-npu runs before aie-place-tiles (which now lives only in
// aiecc). Read the shim col from either a physical aie.tile or, if the
// shim hasn't been placed yet, the col hint on aie.logical_tile<...>(col,?).
// AIR sets that hint to the compute-side col so the placer's hint-respecting
// behavior gives the same physical col here as it will downstream.
// Returns -1 if neither is available.
static int getColFromTileValue(mlir::Value tile) {
  if (!tile)
    return -1;
  mlir::Operation *def = tile.getDefiningOp();
  if (auto t = llvm::dyn_cast_or_null<xilinx::AIE::TileOp>(def))
    return t.getCol();
  if (auto lto = llvm::dyn_cast_or_null<xilinx::AIE::LogicalTileOp>(def))
    if (auto col = lto.tryGetCol())
      return *col;
  return -1;
}

// True if `tile` is a shim tile defining op. Accepts either a physical
// aie.tile or an unplaced aie.logical_tile<ShimNOCTile|ShimPLTile>.
static bool isShimTileValue(mlir::Value tile) {
  if (!tile)
    return false;
  mlir::Operation *def = tile.getDefiningOp();
  if (auto t = llvm::dyn_cast_or_null<xilinx::AIE::TileOp>(def))
    return t.isShimTile();
  if (auto lto = llvm::dyn_cast_or_null<xilinx::AIE::LogicalTileOp>(def))
    return lto.getTileType() == xilinx::AIE::AIETileType::ShimNOCTile ||
           lto.getTileType() == xilinx::AIE::AIETileType::ShimPLTile;
  return false;
}

// Helper function to check if an aie.device contains core/memtile DMAs with
// repeat_count > 0. This indicates that the DMA engine state needs to be reset
// after each launch to avoid stale repeat counters affecting the next launch.
static bool deviceHasRepeatCountDMAs(xilinx::AIE::DeviceOp device) {
  bool hasRepeatCount = false;

  // Walk through all DMAStartOp operations in the device
  device.walk([&](xilinx::AIE::DMAStartOp dmaStart) {
    // Check if repeat_count attribute is set and > 0
    if (dmaStart.getRepeatCount() > 0)
      hasRepeatCount = true;
  });

  return hasRepeatCount;
}

// Helper function to check if an aie.device uses the cascade bus (cascade flows
// or core-side get/put_cascade). Cascade core locks/credits, like repeat_count
// DMA state, must be re-armed after each launch via the load_pdi reset (which
// runs initLocks). A single-trip launch has repeat_count == 0, so
// deviceHasRepeatCountDMAs() misses cascade kernels -> they abort on the 2nd
// host dispatch ("qds_device::wait() unexpected command state"). Detecting
// cascade lets the existing reset path fire for single-trip cascade too.
static bool deviceHasCascade(xilinx::AIE::DeviceOp device) {
  bool hasCascade = false;
  device.walk([&](mlir::Operation *op) {
    if (llvm::isa<xilinx::AIE::CascadeFlowOp, xilinx::AIE::GetCascadeOp,
                  xilinx::AIE::PutCascadeOp>(op))
      hasCascade = true;
  });
  return hasCascade;
}

// Static trip count of the affine loops enclosing `op` (1 if none). Used to
// tell a SINGLE-TRIP launch (the launch boundary runs once per host dispatch)
// from a MULTI-ITERATION launch (the boundary sits inside an iteration loop,
// e.g. flash-attention's lq_iters loop). A non-constant affine loop or any scf
// loop is treated as multi-trip. Must be evaluated before unrollAffineFors
// strips these loops.
static int64_t enclosingLoopTrips(mlir::Operation *op) {
  int64_t trips = 1;
  for (mlir::Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
    if (auto forOp = llvm::dyn_cast<mlir::affine::AffineForOp>(p)) {
      std::optional<uint64_t> n = mlir::affine::getConstantTripCount(forOp);
      if (!n)
        return std::numeric_limits<int64_t>::max();
      trips *= std::max<int64_t>(*n, 1);
    } else if (llvm::isa<mlir::scf::ForOp, mlir::scf::WhileOp>(p)) {
      return std::numeric_limits<int64_t>::max();
    }
  }
  return trips;
}

// Count air.launch_end markers in a device and whether any are enclosed by a
// multi-trip loop. Returns {count, anyMultiTrip}. Both
// deviceHasSingleTripCascade and markDevicesNeedingLockReset need this
// information; centralizing it here avoids duplicating the walk.
// Per control func: a device driven by several funcs (segments of one name)
// runs each as a dispatch of its own, so the count is the most any one has.
static std::pair<int64_t, bool> countLaunchEnds(xilinx::AIE::DeviceOp device) {
  llvm::DenseMap<Operation *, int64_t> perFunc;
  bool anyMultiTrip = false;
  device.walk([&](xilinx::airrt::WaitAllOp wa) {
    if (!wa->hasAttr("air.launch_end"))
      return;
    Operation *f = wa->getParentOfType<mlir::func::FuncOp>();
    if (!f)
      f = wa->getParentOfType<xilinx::AIE::RuntimeSequenceOp>();
    ++perFunc[f];
    if (enclosingLoopTrips(wa) != 1)
      anyMultiTrip = true;
  });
  int64_t n = 0;
  for (auto &[f, c] : perFunc)
    n = std::max(n, c);
  return {n, anyMultiTrip};
}

// Cascade core locks/credits need the per-launch reset only for a SINGLE-TRIP
// launch: across a host re-dispatch they are stale and the kernel aborts on the
// 2nd dispatch without the reset. A MULTI-ITERATION launch re-arms them every
// iteration on its own, so inserting the reset between iterations is
// unnecessary and costs a load_pdi PDI reload per boundary (a silent perf
// regression, e.g. flash-attention prefill). A multi-iteration launch presents
// two ways depending on whether its iteration loop survived: either one
// air.launch_end inside a multi-trip loop, or -- once the loop is unrolled --
// several air.launch_end markers. Single-trip is therefore exactly one
// air.launch_end that is not enclosed by a multi-trip loop. MUST be evaluated
// before the launch_end wait_all ops are converted/erased and before
// unrollAffineFors -- see markDevicesNeedingLockReset.
static bool deviceHasSingleTripCascade(xilinx::AIE::DeviceOp device) {
  if (!deviceHasCascade(device))
    return false;
  auto [numLaunchEnds, anyMultiTrip] = countLaunchEnds(device);
  return numLaunchEnds == 1 && !anyMultiTrip;
}

// Internal marker carrying the per-launch reset decision from
// markDevicesNeedingLockReset() (computed while the launch_end markers and
// their loops still exist) to the load_pdi insertion and reset-clone sites.
// Stripped at the end of the pass.
static constexpr llvm::StringLiteral kNeedsLockResetAttr =
    "air.needs_lock_reset";

// Marks the wait on a core's free lock and the set_lock that takes it back,
// which lead the herd's arm wherever the arm is moved. Stripped at the end of
// the pass.
static constexpr llvm::StringLiteral kHerdFreeAttr = "air.herd_free";

// A device needs the per-launch lock/DMA-state reset (load_pdi + initLocks) if
// it has repeat_count DMAs OR is a single-trip cascade launch. The decision is
// cached on the device because the launch_end markers it depends on are erased
// during conversion (and the loops unrolled afterwards), so it cannot be
// recomputed at the insertion / reset-clone sites.
static bool deviceNeedsLockReset(xilinx::AIE::DeviceOp device) {
  return device->hasAttr(kNeedsLockResetAttr);
}

// Internal marker: the device's launch boundary runs MORE THAN ONCE per host
// dispatch (a fused multi-iteration launch, e.g. an scf.for wrapping air.launch
// to stitch N iterations into one dispatch). Such a launch must fully DRAIN
// every shim channel at each iteration boundary before the next iteration's
// feeds issue -- otherwise consecutive iterations overlap and a finite-depth
// (e.g. 2-slot ping-pong) device lock accumulates an imbalance and deadlocks
// after a few iterations. The single-dispatch shim drain that enforces this is
// otherwise only emitted on the output-elf path (issue #1373); this marker
// extends it to the multi-iteration xclbin path too. Computed while the
// launch_end markers + their loops still exist (they are erased during
// conversion), same as kNeedsLockResetAttr.
static constexpr llvm::StringLiteral kMultiIterLaunchAttr =
    "air.multi_iter_launch";

// Number of launch iterations (stitched iterations) for a fused multi-iteration
// launch, carried from markDevicesNeedingLockReset (computed from the unrolled
// launch_end count) to synthesizeDoubleBufferedAwaits, which must segment its
// per-channel paced-MM2S backpressure PER ITERATION so the double-buffered
// pacing does not overlap an iteration boundary (which accumulates a 2-deep
// in-flight imbalance and deadlocks after a couple of iterations).
static constexpr llvm::StringLiteral kNumLaunchItersAttr =
    "air.num_launch_iters";

static bool deviceHasMultiIterLaunch(xilinx::AIE::DeviceOp device) {
  return device->hasAttr(kMultiIterLaunchAttr);
}

// Stamp a per-op launch-iteration ("wave") index on the source airrt ops of a
// fused multi-iteration launch (airrt.dma_memcpy_nd / airrt.herd_load). Must
// run after the fused launch loop is unrolled (so each iteration's ops are laid
// out contiguously and program order reflects wave membership) and before the
// launch_end airrt.wait_all markers are lowered away. The index rides through
// lowering onto the emitted DMAConfigureTaskForOp / NpuWriteRTPOp / SetLockOp,
// so the downstream per-wave hoist groups by index rather than inferring wave
// boundaries from op positions. Gated to fused devices; single-dispatch funcs
// are left untagged (wave 0 everywhere) for byte-identical output.
static void assignLaunchWaveIndices(mlir::ModuleOp module) {
  module.walk([&](mlir::func::FuncOp f) {
    if (f.getBody().empty())
      return;
    auto device = f->getParentOfType<xilinx::AIE::DeviceOp>();
    if (!device || !deviceHasMultiIterLaunch(device))
      return;
    int64_t wave = 0;
    auto i64 = mlir::IntegerType::get(f.getContext(), 64);
    f.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
      if (isa<xilinx::airrt::DmaMemcpyNdOp, xilinx::airrt::HerdLoadOp>(op))
        op->setAttr(xilinx::air::attrs::LaunchWave,
                    mlir::IntegerAttr::get(i64, wave));
      if (auto w = dyn_cast<xilinx::airrt::WaitAllOp>(op))
        if (w->hasAttr("air.launch_end"))
          wave++;
    });
  });
}

// Compute and stamp the reset decision on every device. MUST run after
// moveFuncOpToEndOfDeviceOp (so the control funcs, hence the launch_end
// markers, are inside their devices) and before lowerLaunchEnds /
// unrollAffineFors (which erase the markers and strip the loops).
static void markDevicesNeedingLockReset(mlir::ModuleOp module) {
  module.walk([&](xilinx::AIE::DeviceOp device) {
    if (deviceHasRepeatCountDMAs(device) || deviceHasSingleTripCascade(device))
      device->setAttr(kNeedsLockResetAttr,
                      mlir::UnitAttr::get(device.getContext()));
    // Multi-iteration launch = a launch_end enclosed by a multi-trip loop, or
    // several launch_end markers (an already-unrolled iteration loop). Single
    // dispatch is exactly one launch_end not in a multi-trip loop (mirrors
    // deviceHasSingleTripCascade's launch-count logic).
    auto [numLaunchEnds, anyMultiTrip] = countLaunchEnds(device);
    if (numLaunchEnds >= 1 && (numLaunchEnds > 1 || anyMultiTrip)) {
      device->setAttr(kMultiIterLaunchAttr,
                      mlir::UnitAttr::get(device.getContext()));
      // air-opt-shim-dma-bds stamps one marker per air.launch, so several
      // markers means several launches flattened into this func. A launch
      // iteration loop is NOT that shape: it keeps its single marker inside
      // the loop, so the count stays 1 and the pacing stays per-loop-body,
      // which is already correct in that form.
      if (numLaunchEnds > 1)
        device->setAttr(kNumLaunchItersAttr,
                        mlir::IntegerAttr::get(
                            mlir::IntegerType::get(device.getContext(), 64),
                            numLaunchEnds));
    }
  });
}

namespace {

// True when AIRToAIE routed this herd slot through the scratchpad rather than
// the RTP buffer. The name it records on the herd (air.herd_params, carried
// to the herd_load) is the contract between the two passes; see "Runtime herd
// parameters via the scratchpad" in AIRToAIEPass.cpp for why the decision is
// recorded rather than recomputed. A herd_load without the record names the
// parameter by the herd: `__air_param_<herd>[_rtp<n>]_<slot>`, the n-th herd of
// a name (air.herd_rtp_index on its herd_load) having its own.
static std::string scratchpadParameterName(xilinx::AIE::CoreOp coreOp,
                                           xilinx::airrt::HerdLoadOp herdLoad,
                                           unsigned slot) {
  if (auto names =
          herdLoad->getAttrOfType<ArrayAttr>(xilinx::air::attrs::HerdParams)) {
    if (slot >= names.size())
      return "";
    return cast<StringAttr>(names[slot]).getValue().str();
  }
  auto herdName = coreOp->getAttrOfType<StringAttr>("air.herd_name");
  if (!herdName)
    return "";
  std::string name = "__air_param_" + herdName.getValue().str();
  if (auto n = herdLoad->getAttrOfType<IntegerAttr>(
          xilinx::air::attrs::HerdRtpIndex))
    name += "_rtp" + std::to_string(n.getInt());
  return name + "_" + std::to_string(slot);
}

static bool isScratchpadParameterSlot(ModuleOp module,
                                      xilinx::AIE::CoreOp coreOp,
                                      xilinx::airrt::HerdLoadOp herdLoad,
                                      unsigned slot) {
  if (!coreOp)
    return false;
  std::string name = scratchpadParameterName(coreOp, herdLoad, slot);
  if (name.empty())
    return false;
  return static_cast<bool>(
      module.lookupSymbol<xilinx::AIEX::ScratchpadParameterOp>(name));
}

// A BD offset that traces back to the runtime sequence's own operand is
// unknowable at compile time and belongs in the scratchpad. Anything else --
// a constant, or an offset computed from constants -- stays on the normal
// path, so this only fires where the static encoding was impossible anyway.
// Returns the parameter's name, or null if the offset is not a block argument.
//
// The name is keyed on the argument number rather than on the transfer, so
// that every BD driven by the same operand (a KV append writes one chunk per
// group) shares one parameter and one state-table entry.
// Does this value reach the runtime sequence's own argument? Pure predicate --
// no declaration, no IR change -- used to decide which side of an add is the
// per-dispatch one.
static bool reachesSequenceArg(Value v) {
  while (Operation *def = v.getDefiningOp()) {
    if (llvm::isa<arith::IndexCastOp, arith::TruncIOp, arith::ExtUIOp,
                  arith::ExtSIOp, arith::BitcastOp>(def)) {
      v = def->getOperand(0);
      continue;
    }
    if (llvm::isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def)) {
      if (reachesSequenceArg(def->getOperand(0)))
        return true;
      v = def->getOperand(1);
      continue;
    }
    return false;
  }
  auto blockArg = llvm::dyn_cast<BlockArgument>(v);
  return blockArg && llvm::isa<xilinx::AIE::RuntimeSequenceOp>(
                         blockArg.getOwner()->getParentOp());
}

// The scratchpad lowering below reads an offset as adds and multiplies of the
// sequence's argument; expand the affine.apply a DSL may have built it with.
static Value expandAffineOffset(OpBuilder &builder, Location loc, Value v) {
  Operation *def = v.getDefiningOp();
  if (!def)
    return v;
  // (through casts, and through the adds and multiplies an offset folded
  // from several dimensions is made of)
  if (llvm::isa<arith::IndexCastOp, arith::TruncIOp, arith::ExtUIOp,
                arith::ExtSIOp, arith::AddIOp, arith::MulIOp>(def)) {
    IRMapping map;
    bool changed = false;
    for (Value o : def->getOperands()) {
      Value e = expandAffineOffset(builder, loc, o);
      changed |= e != o;
      map.map(o, e);
    }
    if (!changed)
      return v;
    return builder.clone(*def, map)->getResult(0);
  }
  auto apply = llvm::dyn_cast<affine::AffineApplyOp>(def);
  if (!apply)
    return v;
  SmallVector<Value> operands;
  for (Value o : apply.getMapOperands())
    operands.push_back(expandAffineOffset(builder, loc, o));
  auto expanded =
      affine::expandAffineMap(builder, loc, apply.getAffineMap(), operands);
  return expanded ? (*expanded)[0] : v;
}

// Peel the offset's top-level additive chain into the part that varies per
// dispatch and the part that does not. Every addend that does not reach the
// sequence argument is static -- a loop-varying base, a constant, or both --
// and stays on the BD as its ordinary offset, which `offset_parameter` is
// added to rather than replacing ("update_from_scratchpad to add the runtime
// offset to the BD address register", AIEDmaToNpu.cpp). Returns the remaining
// per-dispatch term, or null when an add has runtime on both sides (no single
// parameter can stand for it).
//
// Dropping a constant addend here instead of banking it is a silent
// miscompile, not a missed optimisation: the KV append's V transfer is
// `base + KV_HALF + f(L)` against the K transfer's `base + f(L)`, so losing
// KV_HALF lands both on the same slot.
static Value peelStaticAddends(Value v, OpBuilder &builder, Location loc,
                               Value &residual) {
  SmallVector<Value> staticSides;
  while (Operation *def = v.getDefiningOp()) {
    // AIR wraps the offset in width adjustments on the way to the BD
    // (index -> i64 -> i32); the addends sit underneath them. Narrowing
    // distributes over the add for the ranges a BD offset can hold.
    if (llvm::isa<arith::IndexCastOp, arith::TruncIOp, arith::ExtUIOp,
                  arith::ExtSIOp, arith::BitcastOp>(def)) {
      v = def->getOperand(0);
      continue;
    }
    // A sum scaled by a constant -- a runtime index plus a static one on the
    // same axis, times the axis's stride -- scales each addend: the static
    // one stays on the BD like any other, so BDs that differ only in it
    // share the runtime part's one parameter.
    if (auto mul = llvm::dyn_cast<arith::MulIOp>(def)) {
      Value k = mul.getRhs(), x = mul.getLhs();
      if (!matchPattern(k, m_Constant()))
        std::swap(k, x);
      // (the sum may sit under the width adjustments too)
      while (Operation *c = x.getDefiningOp())
        if (llvm::isa<arith::IndexCastOp, arith::ExtUIOp, arith::ExtSIOp>(c))
          x = c->getOperand(0);
        else
          break;
      auto inner = x.getDefiningOp<arith::AddIOp>();
      if (!matchPattern(k, m_Constant()) || !inner)
        break;
      bool lhsRuntime = reachesSequenceArg(inner.getLhs());
      if (lhsRuntime == reachesSequenceArg(inner.getRhs()))
        break;
      auto widen = [&](Value a) {
        return getValueOrCreateCastToIndexLike(builder, loc, k.getType(), a);
      };
      Value rt = widen(lhsRuntime ? inner.getLhs() : inner.getRhs());
      Value rawSt = lhsRuntime ? inner.getRhs() : inner.getLhs();
      std::optional<int64_t> sc = getConstantIntValue(rawSt);
      Value st = widen(rawSt);
      // a constant addend stays one, for the sign check below
      staticSides.push_back(
          sc ? Value(arith::ConstantOp::create(
                   builder, loc,
                   builder.getIntegerAttr(k.getType(),
                                          *sc * *getConstantIntValue(k))))
             : Value(arith::MulIOp::create(builder, loc, st, k)));
      v = arith::MulIOp::create(builder, loc, rt, k);
      continue;
    }
    auto add = llvm::dyn_cast<arith::AddIOp>(def);
    if (!add)
      break;
    Value lhs = add.getLhs(), rhs = add.getRhs();
    bool lhsRuntime = reachesSequenceArg(lhs);
    if (lhsRuntime == reachesSequenceArg(rhs))
      break;
    staticSides.push_back(lhsRuntime ? rhs : lhs);
    v = lhsRuntime ? lhs : rhs;
  }
  // A negative constant cannot stay on the BD, whose offset the ELF encodes
  // unsigned; it goes into the parameter instead.
  int64_t constant = 0;
  for (Value s : staticSides)
    if (auto c = getConstantIntValue(s))
      constant += *c;
  bool constantsInParameter = constant < 0;
  for (Value s : staticSides) {
    if (constantsInParameter && getConstantIntValue(s))
      continue;
    // The sides sit at different widths of the chain (index, i64); a BD
    // offset fits either, so bring them to the residual's.
    if (residual && residual.getType() != s.getType()) {
      Type t = residual.getType();
      if (t.isIndex() || s.getType().isIndex())
        s = arith::IndexCastOp::create(builder, loc, t, s);
      else if (t.getIntOrFloatBitWidth() > s.getType().getIntOrFloatBitWidth())
        s = arith::ExtSIOp::create(builder, loc, t, s);
      else
        s = arith::TruncIOp::create(builder, loc, t, s);
    }
    residual = residual ? arith::AddIOp::create(builder, loc, residual, s) : s;
  }
  if (constantsInParameter)
    v = arith::AddIOp::create(
        builder, loc, v,
        arith::ConstantOp::create(
            builder, loc, builder.getIntegerAttr(v.getType(), constant)));
  return v;
}

// Reduce a per-dispatch term to `arg * scale + addend`, walking outside in.
// Two BDs may share one parameter only if they need the same number written,
// so these coefficients identify the parameter alongside the argument number.
// Returns the sequence argument, or null if the term is not affine in one.
// With `widenOnly`, a narrowing cast also returns null: the host writes the
// argument itself, so a cast that can change its value cannot be peeled.
static BlockArgument affineInSequenceArg(Value v, int64_t &scale,
                                         int64_t &addend,
                                         bool widenOnly = false,
                                         bool funcArg = false,
                                         std::optional<bool> selectArm = {}) {
  scale = 1;
  addend = 0;
  auto width = [](Type t) -> unsigned {
    return t.isIndex() ? IndexType::kInternalStorageBitWidth
                       : t.getIntOrFloatBitWidth();
  };
  while (Operation *def = v.getDefiningOp()) {
    if (llvm::isa<arith::IndexCastOp, arith::TruncIOp, arith::ExtUIOp,
                  arith::ExtSIOp, arith::BitcastOp>(def)) {
      Value src = def->getOperand(0);
      if (widenOnly &&
          width(def->getResult(0).getType()) < width(src.getType()))
        return nullptr;
      v = src;
      continue;
    }
    // With `selectArm`, follow that arm of a select.
    if (auto sel = dyn_cast<arith::SelectOp>(def); sel && selectArm) {
      v = *selectArm ? sel.getTrueValue() : sel.getFalseValue();
      continue;
    }
    if (!llvm::isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def))
      return nullptr;
    Value lhs = def->getOperand(0), rhs = def->getOperand(1);
    IntegerAttr c;
    bool constOnRight = matchPattern(rhs, m_Constant(&c));
    if (!constOnRight && !matchPattern(lhs, m_Constant(&c)))
      return nullptr;
    int64_t k = c.getInt();
    Value inner = constOnRight ? lhs : rhs;
    // f is what has been applied so far; compose the new innermost op into it.
    if (llvm::isa<arith::MulIOp>(def)) {
      scale *= k; // f(k*x) = scale*k*x + addend
    } else if (llvm::isa<arith::AddIOp>(def)) {
      addend += scale * k; // f(x+k)
    } else if (constOnRight) {
      addend -= scale * k; // f(x-k)
    } else {
      addend += scale * k; // f(k-x)
      scale = -scale;
    }
    v = inner;
  }
  auto blockArg = llvm::dyn_cast<BlockArgument>(v);
  if (!blockArg)
    return nullptr;
  // Only the runtime sequence's own argument is a per-dispatch value. A loop
  // induction variable is also a block argument but varies per iteration, and
  // the scratchpad holds one value per dispatch -- those offsets are folded
  // by unrolling further down the pipeline instead.
  Operation *owner = blockArg.getOwner()->getParentOp();
  if (!llvm::isa<xilinx::AIE::RuntimeSequenceOp>(owner) &&
      !(funcArg && llvm::isa<func::FuncOp>(owner)))
    return nullptr;
  return blockArg;
}

// The parameters of a DMA's runtime offset, length or repeat are named by the
// sequence argument they come from, so the BDs of a sequence that need the
// same value share one. A device with several runtime sequences (one per func
// driving it) names them by the sequence too: each sequence's argument numbers
// mean its own operands, and a parameter's bounds are its own tasks'.
static std::string sequenceParamPrefix(BlockArgument arg) {
  auto seq =
      dyn_cast<xilinx::AIE::RuntimeSequenceOp>(arg.getOwner()->getParentOp());
  if (!seq)
    return "";
  auto device = seq->getParentOfType<xilinx::AIE::DeviceOp>();
  unsigned n = 0;
  if (device)
    device.walk([&](xilinx::AIE::RuntimeSequenceOp) { n++; });
  if (n < 2)
    return "";
  return seq.getSymName().str() + "_";
}

// A BD offset that traces back to the runtime sequence's own operand is
// unknowable at compile time and belongs in the scratchpad. Anything else --
// a constant, or an offset computed from constants -- stays on the normal
// path, so this only fires where the static encoding was impossible anyway.
// Returns the parameter's name, or null if the offset is not separable.
//
// On success, `residual` is the part of the offset the parameter does *not*
// cover, which the caller leaves on the BD.
static StringAttr declareBlockArgOffsetParameter(ModuleOp module, Value offset,
                                                 OpBuilder &builder,
                                                 Value &residual) {
  if (!module)
    return nullptr;
  Value dynamic = peelStaticAddends(offset, builder, offset.getLoc(), residual);
  if (!dynamic)
    return nullptr;
  int64_t scale, addend;
  BlockArgument blockArg = affineInSequenceArg(dynamic, scale, addend);
  if (!blockArg)
    return nullptr;
  // The host writes the whole affine value, so the coefficients are part of
  // the parameter's identity: BDs needing `(L-1)*256` and `L*256` are two
  // parameters, not one shared entry that would be right for one of them.
  std::string suffix;
  if (scale != 1 || addend != 0) {
    suffix = "_x" + std::to_string(scale);
    suffix += (addend < 0 ? "_m" : "_p") +
              std::to_string(addend < 0 ? -addend : addend);
  }
  auto name = builder.getStringAttr(
      "__air_param_" + sequenceParamPrefix(blockArg) + "argoff_" +
      std::to_string(blockArg.getArgNumber()) + suffix);
  if (!module.lookupSymbol(name)) {
    OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointToStart(module.getBody());
    xilinx::AIEX::ScratchpadParameterOp::create(
        builder, module.getLoc(), name, TypeAttr::get(builder.getI32Type()),
        /*state_table_idx=*/nullptr, /*kind=*/nullptr, /*min_value=*/nullptr,
        /*max_value=*/nullptr, /*joint_bounds=*/nullptr,
        /*offset_multiple=*/nullptr);
  }
  return name;
}

// A runtime transfer length `unit * arg + base` that is affine in the runtime
// sequence's own argument becomes a BD of static length `base` whose
// `length_parameter` adds `arg * unit` elements at dispatch: the host writes
// the argument itself, so one parameter per argument serves every unit.
// Returns the parameter's name, or null if the length is not of that form.
// A BD with an iteration takes the added length on every iteration, none
// included (the shim DMA runs a zero-length iteration as an empty one).
static StringAttr declareBlockArgLengthParameter(ModuleOp module, Value length,
                                                 OpBuilder &builder,
                                                 int64_t &unit, int64_t &base) {
  if (!module)
    return nullptr;
  BlockArgument blockArg =
      affineInSequenceArg(length, unit, base, /*widenOnly=*/true);
  if (!blockArg || unit <= 0 || base < 0)
    return nullptr;
  auto name = builder.getStringAttr("__air_param_" +
                                    sequenceParamPrefix(blockArg) + "arglen_" +
                                    std::to_string(blockArg.getArgNumber()));
  if (!module.lookupSymbol(name)) {
    OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointToStart(module.getBody());
    xilinx::AIEX::ScratchpadParameterOp::create(
        builder, module.getLoc(), name, TypeAttr::get(builder.getI32Type()),
        /*state_table_idx=*/nullptr, /*kind=*/nullptr, /*min_value=*/nullptr,
        /*max_value=*/nullptr, /*joint_bounds=*/nullptr,
        /*offset_multiple=*/nullptr);
  }
  return name;
}

// A value the host computes from one sequence argument x:
// scale * floor((x + pre) / div) + addend, with 0 <= pre < div.
struct SeqArgRule {
  BlockArgument arg;
  int64_t scale = 1, addend = 0, pre = 0, div = 1;
};

// `v` as a SeqArgRule: affine in a sequence (or func) argument through casts,
// adds, subtracts and multiplies by constants, and at most one affine.apply of
// it whose map may take one floor division.
static std::optional<SeqArgRule> seqArgRule(Value v) {
  SeqArgRule r;
  // f(x) = scale * x + addend is what has been applied so far.
  int64_t scale = 1, addend = 0;
  bool floored = false;
  auto width = [](Type t) -> unsigned {
    return t.isIndex() ? IndexType::kInternalStorageBitWidth
                       : t.getIntOrFloatBitWidth();
  };
  while (Operation *def = v.getDefiningOp()) {
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::TruncIOp,
            arith::ExtUIOp, arith::ExtSIOp>(def)) {
      // A narrowing cast would change the value the host computes.
      Value src = def->getOperand(0);
      if (width(def->getResult(0).getType()) < width(src.getType()))
        return std::nullopt;
      v = src;
      continue;
    }
    if (auto apply = dyn_cast<affine::AffineApplyOp>(def)) {
      AffineMap map = apply.getAffineMap();
      if (floored || map.getNumResults() != 1 || apply->getNumOperands() != 1)
        return std::nullopt;
      // g(s) = a * floor((s + p) / d) + b
      struct G {
        int64_t a = 1, b = 0, p = 0, d = 1;
      };
      std::function<std::optional<G>(AffineExpr)> parse =
          [&](AffineExpr e) -> std::optional<G> {
        if (isa<AffineDimExpr, AffineSymbolExpr>(e))
          return G{};
        auto bin = dyn_cast<AffineBinaryOpExpr>(e);
        if (!bin)
          return std::nullopt;
        auto c = dyn_cast<AffineConstantExpr>(bin.getRHS());
        AffineExpr other = bin.getLHS();
        if (!c && e.getKind() == AffineExprKind::Add) {
          c = dyn_cast<AffineConstantExpr>(bin.getLHS());
          other = bin.getRHS();
        }
        if (!c)
          return std::nullopt;
        std::optional<G> g = parse(other);
        if (!g)
          return std::nullopt;
        int64_t k = c.getValue();
        switch (e.getKind()) {
        case AffineExprKind::Add:
          g->b += k;
          return g;
        case AffineExprKind::Mul:
          g->a *= k;
          g->b *= k;
          return g;
        case AffineExprKind::FloorDiv:
          if (g->d != 1 || g->a != 1 || k <= 0)
            return std::nullopt;
          return G{1, 0, g->b, k};
        default:
          return std::nullopt;
        }
      };
      std::optional<G> g = parse(map.getResult(0));
      if (!g)
        return std::nullopt;
      addend += scale * g->b;
      scale *= g->a;
      r.pre = g->p;
      r.div = g->d;
      floored = g->d != 1;
      v = apply->getOperand(0);
      continue;
    }
    if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def))
      return std::nullopt;
    IntegerAttr c;
    Value lhs = def->getOperand(0), rhs = def->getOperand(1);
    bool constOnRight = matchPattern(rhs, m_Constant(&c));
    if (!constOnRight && !matchPattern(lhs, m_Constant(&c)))
      return std::nullopt;
    int64_t k = c.getInt();
    if (floored) {
      // Under the floor only x + c folds into the rule, as more of pre.
      if (isa<arith::MulIOp>(def) || (isa<arith::SubIOp>(def) && !constOnRight))
        return std::nullopt;
      r.pre += isa<arith::SubIOp>(def) ? -k : k;
      v = constOnRight ? lhs : rhs;
      continue;
    }
    if (isa<arith::MulIOp>(def)) {
      scale *= k;
    } else if (isa<arith::AddIOp>(def)) {
      addend += scale * k;
    } else if (constOnRight) {
      addend -= scale * k;
    } else {
      addend += scale * k;
      scale = -scale;
    }
    v = constOnRight ? lhs : rhs;
  }
  auto arg = dyn_cast<BlockArgument>(v);
  if (!arg || !isa<func::FuncOp, xilinx::AIE::RuntimeSequenceOp>(
                  arg.getOwner()->getParentOp()))
    return std::nullopt;
  // floor((x + p) / d) = floor((x + p mod d) / d) + p floordiv d
  int64_t q = llvm::divideFloorSigned(r.pre, r.div);
  r.pre -= q * r.div;
  r.arg = arg;
  r.scale = scale;
  r.addend = addend + scale * q;
  return r;
}

// The scratchpad parameter `prefix_<arg>...` holding `scale * floor((arg +
// pre) / div) + addend`; its air.source tells the host how to compute it.
static StringAttr declareRuleParameter(ModuleOp module, OpBuilder &builder,
                                       StringRef prefix, const SeqArgRule &r) {
  std::string name = (prefix + "_" + Twine(r.arg.getArgNumber())).str();
  if (r.scale != 1 || r.addend != 0)
    name += "_x" + std::to_string(r.scale) + (r.addend < 0 ? "_m" : "_p") +
            std::to_string(r.addend < 0 ? -r.addend : r.addend);
  if (r.div != 1)
    name += "_d" + std::to_string(r.div) + "_p" + std::to_string(r.pre);
  auto attr = builder.getStringAttr(name);
  if (!module.lookupSymbol(attr)) {
    OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointToStart(module.getBody());
    auto p = xilinx::AIEX::ScratchpadParameterOp::create(
        builder, module.getLoc(), attr, TypeAttr::get(builder.getI32Type()),
        /*state_table_idx=*/nullptr, /*kind=*/nullptr, /*min_value=*/nullptr,
        /*max_value=*/nullptr, /*joint_bounds=*/nullptr,
        /*offset_multiple=*/nullptr);
    if (r.div != 1)
      p->setAttr("air.source",
                 builder.getDenseI64ArrayAttr(
                     {r.arg.getArgNumber(), r.scale, r.addend, r.pre, r.div}));
  }
  return attr;
}

// The task queue's repeat field for a run count of `(fixed + sum of counts) /
// div`, as a rule in one sequence argument: the counts must be rules of that
// argument without a floor division of their own.
static std::optional<SeqArgRule> repeatFieldRule(ArrayRef<Value> counts,
                                                 int64_t fixed, int64_t div) {
  SeqArgRule r;
  int64_t scale = 0, addend = fixed;
  for (Value c : counts) {
    std::optional<SeqArgRule> cr = seqArgRule(c);
    if (!cr || cr->div != 1 || (r.arg && cr->arg != r.arg))
      return std::nullopt;
    r.arg = cr->arg;
    scale += cr->scale;
    addend += cr->addend;
  }
  if (!r.arg || scale <= 0 || div <= 0)
    return std::nullopt;
  if (scale % div == 0) {
    // floor((k div x + a) / div) = k x + floor(a / div)
    r.scale = scale / div;
    r.addend = llvm::divideFloorSigned(addend, div) - 1;
  } else if (scale == 1) {
    // floor((x + a) / div) = floor((x + pre) / div) + q, 0 <= pre < div
    int64_t q = llvm::divideFloorSigned(addend, div);
    r.div = div;
    r.pre = addend - q * div;
    r.addend = q - 1;
  } else {
    return std::nullopt;
  }
  return r;
}

// Each (argument, scale, addend, most) in `air.ctrl_bounds` asks the host to
// keep `scale * argument + addend` within [1, most]: a runtime size that the
// descriptor cannot hold the transfer to by itself.
static void appendHostBounds(ModuleOp module, ArrayRef<int64_t> bounds) {
  SmallVector<int64_t> all;
  if (auto prev = module->getAttrOfType<DenseI64ArrayAttr>("air.ctrl_bounds"))
    all.append(prev.asArrayRef().begin(), prev.asArrayRef().end());
  for (size_t i = 0; i + 3 < bounds.size(); i += 4) {
    bool seen = false;
    for (size_t j = 0; j + 3 < all.size() && !seen; j += 4)
      seen = ArrayRef(all).slice(j, 4) == bounds.slice(i, 4);
    if (!seen)
      all.append(bounds.begin() + i, bounds.begin() + i + 4);
  }
  module->setAttr("air.ctrl_bounds",
                  DenseI64ArrayAttr::get(module.getContext(), all));
}

// A runtime run count `scale * arg + addend` becomes a repeat parameter holding
// one less than it, the field the task queue takes. Returns its name, or null
// if the count is not of that form.
static StringAttr declareBlockArgRepeatParameter(ModuleOp module, Value runs,
                                                 OpBuilder &builder) {
  int64_t scale, addend;
  BlockArgument blockArg =
      affineInSequenceArg(runs, scale, addend, /*widenOnly=*/true);
  if (!module || !blockArg || scale <= 0)
    return nullptr;
  addend -= 1;
  std::string suffix = "_x" + std::to_string(scale) +
                       (addend < 0 ? "_m" : "_p") +
                       std::to_string(addend < 0 ? -addend : addend);
  auto name = builder.getStringAttr(
      "__air_param_" + sequenceParamPrefix(blockArg) + "argrep_" +
      std::to_string(blockArg.getArgNumber()) + suffix);
  if (!module.lookupSymbol(name)) {
    OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointToStart(module.getBody());
    xilinx::AIEX::ScratchpadParameterOp::create(
        builder, module.getLoc(), name, TypeAttr::get(builder.getI32Type()),
        /*state_table_idx=*/nullptr, /*kind=*/nullptr, /*min_value=*/nullptr,
        /*max_value=*/nullptr, /*joint_bounds=*/nullptr,
        /*offset_multiple=*/nullptr);
  }
  return name;
}

// `v` as the i32 a BD offset operand takes, created right after `v` is defined
// so it stays outside the descriptor block.
static Value castToI32(OpBuilder &b, Location loc, Value v) {
  if (!v || v.getType().isInteger(32))
    return v;
  OpBuilder::InsertionGuard g(b);
  if (Operation *def = v.getDefiningOp())
    b.setInsertionPointAfter(def);
  else
    b.setInsertionPointToStart(cast<BlockArgument>(v).getOwner());
  if (v.getType().isIndex())
    return arith::IndexCastOp::create(b, loc, b.getI32Type(), v);
  return arith::TruncIOp::create(b, loc, b.getI32Type(), v);
}

// The BD operand without the i32 narrowing the DMA lowering adds to it. The
// BD field is 32-bit either way, so the parameter sees the same value.
static Value stripI32Narrowing(Value v) {
  if (auto t = v.getDefiningOp<arith::TruncIOp>())
    return t.getIn();
  if (auto c = v.getDefiningOp<arith::IndexCastOp>())
    if (c.getType().isInteger(32))
      return c.getIn();
  return v;
}

static bool dependsOnSequenceArg(Value v, int depth = 0) {
  if (auto arg = dyn_cast<BlockArgument>(v))
    return isa<xilinx::AIE::RuntimeSequenceOp>(arg.getOwner()->getParentOp());
  Operation *def = v.getDefiningOp();
  if (!def || depth > 32)
    return false;
  return llvm::any_of(def->getOperands(), [&](Value o) {
    return dependsOnSequenceArg(o, depth + 1);
  });
}

// A select in `v`'s operand tree that picks between per-dispatch values on a
// condition that depends only on a loop, so it folds once the sequence unrolls.
static Value findLoopSelectCondition(Value v, int depth = 0) {
  Operation *def = v.getDefiningOp();
  if (!def || depth > 32)
    return Value();
  if (auto sel = dyn_cast<arith::SelectOp>(def)) {
    Value c = sel.getCondition();
    if (!matchPattern(c, m_Constant()) && !dependsOnSequenceArg(c) &&
        (dependsOnSequenceArg(sel.getTrueValue()) ||
         dependsOnSequenceArg(sel.getFalseValue())))
      return c;
  }
  for (Value o : def->getOperands())
    if (Value c = findLoopSelectCondition(o, depth + 1))
      return c;
  return Value();
}

// Bounds a runtime size the host sets: `size` must be affine in one sequence
// argument, or pick between two such terms by a select. Returns failure if it
// is neither.
static LogicalResult boundHostSize(ModuleOp module, Value size, int64_t most) {
  if (!module)
    return failure();
  SmallVector<std::optional<bool>> arms = {std::nullopt};
  if (findLoopSelectCondition(size))
    arms = {true, false};
  SmallVector<int64_t> bounds;
  for (std::optional<bool> arm : arms) {
    int64_t scale, addend;
    BlockArgument arg = affineInSequenceArg(
        size, scale, addend, /*widenOnly=*/true, /*funcArg=*/true, arm);
    if (!arg)
      return failure();
    bounds.append(
        {static_cast<int64_t>(arg.getArgNumber()), scale, addend, most});
  }
  appendHostBounds(module, bounds);
  return success();
}

// `v` with every select on `cond` replaced by its `arm` operand, cloning only
// the ops between them at the builder's insertion point.
static Value resolveSelect(Value v, Value cond, bool arm, OpBuilder &b,
                           IRMapping &map) {
  if (Value m = map.lookupOrNull(v))
    return m;
  Operation *def = v.getDefiningOp();
  if (!def || !findLoopSelectCondition(v) ||
      (!isa<arith::SelectOp>(def) && def->getNumRegions()))
    return v;
  if (auto sel = dyn_cast<arith::SelectOp>(def))
    if (sel.getCondition() == cond) {
      Value r = resolveSelect(arm ? sel.getTrueValue() : sel.getFalseValue(),
                              cond, arm, b, map);
      map.map(v, r);
      return r;
    }
  bool changed = false;
  SmallVector<Value> operands;
  for (Value o : def->getOperands()) {
    operands.push_back(resolveSelect(o, cond, arm, b, map));
    changed |= operands.back() != o;
  }
  if (!changed)
    return v;
  Operation *clone = b.clone(*def);
  clone->setOperands(operands);
  map.map(v, clone->getResult(0));
  return clone->getResult(0);
}

// A runtime length under a BD iteration, as rows: a divisor of its unit (and
// of its static part) that fits a BD's innermost wrap in whole address
// granules, and how many such rows fit the buffer past `offset` and the
// iteration's span. The shim DMA takes no iteration over a BD of no dimensions
// whose length may be zero. Returns {0, 0} when no row fits twice.
static std::pair<int64_t, int64_t>
iterationRows(MemRefType memTy, const xilinx::air::DmaBdLimits &limits,
              int64_t unit, int64_t base, int64_t offset, int64_t iterSize,
              int64_t iterStride) {
  int64_t elemBits = memTy.getElementTypeBitWidth();
  int64_t maxRow = limits.maxWrap < 0
                       ? unit
                       : limits.maxWrap * limits.granuleBits / elemBits;
  int64_t row = 0;
  for (int64_t d = std::min(unit, maxRow); d > 0 && !row; d--)
    if (unit % d == 0 && base % d == 0 &&
        (d * elemBits) % limits.granuleBits == 0)
      row = d;
  if (!row)
    return {0, 0};
  int64_t most =
      (memTy.getNumElements() - offset - (iterSize - 1) * iterStride) / row;
  return most < 2 ? std::make_pair<int64_t, int64_t>(0, 0)
                  : std::make_pair(most, row);
}

// A contiguous run of n elements as the fewest rows (rows, row elements) that
// a BD's innermost wrap holds in whole address granules; {0, 0} when none do.
static std::pair<int64_t, int64_t>
contiguousRows(int64_t n, int64_t bits,
               const xilinx::air::DmaBdLimits &limits) {
  for (int64_t k = 1; k <= std::min<int64_t>(n, limits.maxWrap); k++)
    if (n % k == 0 && n / k * bits % limits.granuleBits == 0 &&
        n / k * bits / limits.granuleBits <= limits.maxWrap)
      return {k, n / k};
  return {0, 0};
}

// Move a runtime BD length and an offset taken from a sequence argument into
// scratchpad parameters, as the DMA lowering does when it can see them.
static void parameterizeRuntimeBD(ModuleOp module, xilinx::AIE::DMABDOp bd) {
  Value len = bd.getLen() ? stripI32Narrowing(bd.getLen()) : Value();
  int64_t unit = 0, base = 0;
  if (len && !(affineInSequenceArg(len, unit, base, /*widenOnly=*/true) &&
               unit > 0 && base >= 0))
    return;
  OpBuilder b(bd->getParentOfType<xilinx::AIEX::DMAConfigureTaskForOp>());
  StringAttr offParam;
  Value offResidual;
  if (bd.getOffset() && !bd.getOffsetParameterAttr() &&
      reachesSequenceArg(bd.getOffset())) {
    offParam = declareBlockArgOffsetParameter(
        module, stripI32Narrowing(bd.getOffset()), b, offResidual);
    if (!offParam)
      return;
  }
  if (len) {
    // Under an iteration the length is counted in rows; without a row that
    // fits, the BD keeps its runtime length (checked before anything changes).
    std::pair<int64_t, int64_t> rows{0, 0};
    if (auto it = bd.getIteration()) {
      auto memTy = dyn_cast<MemRefType>(bd.getBuffer().getType());
      if (memTy && memTy.hasStaticShape())
        rows = iterationRows(
            memTy,
            xilinx::air::getDmaBdLimits(bd, xilinx::air::MemorySpace::L3), unit,
            base, bd.getConstantOffset().value_or(0), it->getSize(),
            it->getStride());
      if (!rows.second)
        return;
    }
    StringAttr lenParam =
        declareBlockArgLengthParameter(module, len, b, unit, base);
    if (!lenParam)
      return;
    bd.getLenMutable().clear();
    bd.setStaticLenAttr(b.getI32IntegerAttr(base));
    if (rows.second) {
      bd->setAttr(bd.getStaticSizesAttrName(),
                  b.getDenseI64ArrayAttr({rows.first, rows.second}));
      bd->setAttr(bd.getStaticStridesAttrName(),
                  b.getDenseI64ArrayAttr({rows.second, 1}));
    }
    bd.setLengthParameterAttr(FlatSymbolRefAttr::get(lenParam));
    bd.setLengthUnitAttr(b.getI32IntegerAttr(unit));
  }
  if (!offParam)
    return;
  bd.setOffsetParameterAttr(FlatSymbolRefAttr::get(offParam));
  if (offResidual) {
    bd.getOffsetMutable().assign(castToI32(b, bd.getLoc(), offResidual));
  } else {
    bd.getOffsetMutable().clear();
    bd.setStaticOffsetAttr(b.getI32IntegerAttr(0));
  }
}

// A full ELF holds a runtime BD length or offset only as a scratchpad parameter
// affine in one sequence argument. When one picks between such terms on a loop
// condition, the configure task is cloned into the arms of an scf.if on that
// condition, which folds once the sequence's loops are unrolled.
static void versionLoopSelectedBDs(ModuleOp module) {
  SmallVector<xilinx::AIEX::DMAConfigureTaskForOp> work;
  module.walk(
      [&](xilinx::AIEX::DMAConfigureTaskForOp t) { work.push_back(t); });
  while (!work.empty()) {
    xilinx::AIEX::DMAConfigureTaskForOp task = work.pop_back_val();
    Value cond;
    task.walk([&](xilinx::AIE::DMABDOp bd) {
      for (Value v : {bd.getLen(), bd.getOffset()})
        if (v && !cond)
          cond = findLoopSelectCondition(v);
    });
    if (!cond) {
      task.walk(
          [&](xilinx::AIE::DMABDOp bd) { parameterizeRuntimeBD(module, bd); });
      continue;
    }
    OpBuilder b(task);
    auto ifOp = scf::IfOp::create(b, task.getLoc(),
                                  TypeRange{task.getResult().getType()}, cond,
                                  /*withElseRegion=*/true);
    for (bool arm : {true, false}) {
      Block *blk =
          arm ? &ifOp.getThenRegion().front() : &ifOp.getElseRegion().front();
      if (blk->mightHaveTerminator())
        blk->getTerminator()->erase();
      OpBuilder ab = OpBuilder::atBlockEnd(blk);
      IRMapping map;
      task.walk([&](xilinx::AIE::DMABDOp bd) {
        for (Value v : {bd.getLen(), bd.getOffset()})
          if (v)
            resolveSelect(v, cond, arm, ab, map);
      });
      auto clone =
          cast<xilinx::AIEX::DMAConfigureTaskForOp>(ab.clone(*task, map));
      scf::YieldOp::create(ab, task.getLoc(), clone.getResult());
      work.push_back(clone);
    }
    task.getResult().replaceAllUsesWith(ifOp.getResult(0));
    task.erase();
  }
}

// Whether a shim allocation's channel sources a packet flow. Each task there
// is one packet, its end the end of a BD on the receiving side.
static bool sourcesPacketFlow(xilinx::AIE::DeviceOp device,
                              xilinx::AIE::ShimDMAAllocationOp alloc) {
  bool found = false;
  device.walk([&](xilinx::AIE::PacketSourceOp src) {
    if (src.port().bundle == xilinx::AIE::WireBundle::DMA &&
        src.getTile().getDefiningOp() == alloc.getTile().getDefiningOp() &&
        src.port().channel == (int)alloc.getChannelIndex())
      found = true;
  });
  return found;
}

// Helper function to check if a value is a memref on host memory (space 0)
static bool isHostMemory(Value val) {
  if (auto memrefType = dyn_cast_if_present<BaseMemRefType>(val.getType()))
    return xilinx::air::isL3(memrefType);
  return false;
}

// Helper function to check if an op has memory effects on host memory
static bool hasMemoryEffectsOnHostMemory(Operation *op) {
  // Check if this op has memory effects interface
  auto effects = dyn_cast_if_present<MemoryEffectOpInterface>(op);
  if (!effects)
    return false;

  SmallVector<MemoryEffects::EffectInstance> memEffects;
  effects.getEffects(memEffects);

  for (auto &effect : memEffects) {
    // Check if the effect is on a host memory value
    Value val = effect.getValue();
    if (val && isHostMemory(val))
      return true;
  }
  return false;
}

// Helper function to check if an op is a "live root" that should be preserved
bool isLiveRoot(Operation *op) {
  // Ops in airrt dialect are always live roots
  if (op->getDialect()->getNamespace() == "airrt")
    return true;

  // Ops in aie/aiex dialects are live roots
  if (op->getDialect()->getNamespace() == "aie" ||
      op->getDialect()->getNamespace() == "aiex")
    return true;

  // Terminators are live roots
  if (op->hasTrait<OpTrait::IsTerminator>())
    return true;

  // func.func is a live root
  if (isa<func::FuncOp>(op))
    return true;

  // A host-issued patch, lowered to its control-packet table read.
  if (isa<xilinx::air::ChannelIssueOp>(op))
    return true;

  // Ops that have memory effects on host memory (space 0) should be kept
  if (hasMemoryEffectsOnHostMemory(op))
    return true;

  return false;
}

// Recursively mark an op and its operand-defining ops as live
void markLive(Operation *op, DenseSet<Operation *> &liveOps) {
  if (!liveOps.insert(op).second)
    return; // Already marked

  // Mark all operand-defining ops as live
  for (Value operand : op->getOperands()) {
    if (auto *defOp = operand.getDefiningOp())
      markLive(defOp, liveOps);
  }

  // Also mark parent ops as live (for nested ops in regions)
  if (auto *parentOp = op->getParentOp()) {
    if (!isa<ModuleOp>(parentOp))
      markLive(parentOp, liveOps);
  }
}

// Check if a loop body only contains the yield terminator (effectively empty)
bool isLoopBodyEmpty(LoopLikeOpInterface loopOp) {
  auto regions = loopOp.getLoopRegions();
  if (regions.empty())
    return false;
  return llvm::hasSingleElement(regions.front()->front().getOperations());
}

// The functions the cores call, directly or through one another.
static DenseSet<Operation *> functionsCalledByCores(ModuleOp module) {
  DenseSet<Operation *> called;
  SmallVector<Operation *> worklist;
  auto addCallees = [&](Operation *root) {
    root->walk([&](func::CallOp call) {
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (callee && called.insert(callee).second)
        worklist.push_back(callee);
    });
  };
  module.walk([&](xilinx::AIE::CoreOp core) { addCallees(core); });
  while (!worklist.empty())
    addCallees(worklist.pop_back_val());
  return called;
}

// Core code: in a core, or in one of `coreFuncs`, the functions the cores
// call. The host-side rewrites below leave it alone.
static bool isCoreCode(Operation *op, const DenseSet<Operation *> &coreFuncs) {
  if (op->getParentOfType<xilinx::AIE::CoreOp>())
    return true;
  auto f = isa<func::FuncOp>(op) ? cast<func::FuncOp>(op)
                                 : op->getParentOfType<func::FuncOp>();
  return f && coreFuncs.contains(f);
}

// Remove dead device compute ops (L1/L2 memory ops, pure compute) that won't
// be converted to NPU ops. This is a performance optimization to avoid
// processing thousands of ops that will just be removed.
void removeDeadDeviceComputeOps(func::FuncOp funcOp) {
  DenseSet<Operation *> liveOps;

  // Step 1: Find all live roots and propagate liveness backwards
  funcOp.walk([&](Operation *op) {
    if (isLiveRoot(op))
      markLive(op, liveOps);
  });

  // Step 2: Collect dead ops (those not in liveOps)
  // We need to process in reverse order so that users are erased before defs
  SmallVector<Operation *> deadOps;

  // Walk the function and collect dead ops
  funcOp.walk([&](Operation *op) {
    // Skip the function itself
    if (op == funcOp.getOperation())
      return;

    if (!liveOps.contains(op))
      deadOps.push_back(op);
  });

  // Step 3: Erase dead ops in reverse order
  // Reverse the list so we erase inner-most ops first
  for (Operation *op : llvm::reverse(deadOps)) {
    // Double-check the op is still dead (use_empty)
    // Skip if it still has uses (defensive programming)
    if (!op->use_empty())
      continue;

    op->erase();
  }

  LLVM_DEBUG({
    llvm::dbgs() << "Removed " << deadOps.size()
                 << " dead device compute ops from function "
                 << funcOp.getSymName() << "\n";
  });

  // Step 4: Remove empty loops (loops that have empty bodies after dead code
  // removal). This needs to be done iteratively since removing inner loops may
  // make outer loops empty.
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<Operation *> emptyLoops;

    funcOp.walk([&](LoopLikeOpInterface loopOp) {
      // Check if loop has no results being used
      if (!loopOp->use_empty())
        return;

      // Check if loop body is empty (only contains yield)
      if (isLoopBodyEmpty(loopOp))
        emptyLoops.push_back(loopOp);
    });

    for (Operation *op : llvm::reverse(emptyLoops)) {
      if (op->use_empty()) {
        op->erase();
        changed = true;
      }
    }
  }
}

// Re-arming finite tile DMA tasks.
//
// air-to-aie gives a core or memtile DMA channel a circular BD chain when every
// transfer on it repeats equally per run, and otherwise one finite task per
// repeat bucket (aie.dma_start ... repeat_count). The device configuration
// pushes those tasks once, when it is loaded, so a second dispatch on the same
// hardware context finds the channel without a task and hangs unless the host
// switches contexts, which reloads the whole configuration.
// On AIE4, whose per-launch reset is not a configuration reload (the load_pdi
// reset covers npu2), a device whose finite tasks are all safe to re-arm gets
// them re-armed instead: the head of each runtime sequence resets
// each such channel, sets the locks its BDs acquire back to their initial
// values (after a configuration load its tasks may already hold them), and
// pushes its tasks again in order. BD ids must already be assigned. A device
// with anything unsafe to re-arm is left as it is.

struct RearmTask {
  int32_t headBd;
  int32_t repeat;
};

struct RearmChannel {
  xilinx::AIE::TileOp tile;
  xilinx::AIE::DMAChannelDir dir;
  int32_t index;
  bool finite = false;
  bool corePushes = false; // some task is queued by the core itself
  bool onCoreTile = false;
  Operation *firstStart = nullptr;
  SmallVector<RearmTask> tasks;
  llvm::SetVector<xilinx::AIE::LockOp> acquired;
  llvm::SetVector<xilinx::AIE::LockOp> used;     // acquired or released
  llvm::SetVector<xilinx::AIE::LockOp> released; // released
};

// Walk the BD chain from `head`; true if it ends at an aie.end block rather
// than returning to a block it has visited (a circular chain).
static bool chainIsFinite(Block *head) {
  llvm::SmallPtrSet<Block *, 8> seen;
  for (Block *b = head; b;) {
    if (!seen.insert(b).second)
      return false;
    if (isa<xilinx::AIE::EndOp>(b->getTerminator()))
      return true;
    auto next = dyn_cast<xilinx::AIE::NextBDOp>(b->getTerminator());
    if (!next)
      return true;
    b = next.getDest();
  }
  return true;
}

static void collectChain(Block *head, RearmChannel &ch) {
  llvm::SmallPtrSet<Block *, 8> seen;
  for (Block *b = head; b && seen.insert(b).second;) {
    for (auto useLock : b->getOps<xilinx::AIE::UseLockOp>())
      if (auto lock = useLock.getLock().getDefiningOp<xilinx::AIE::LockOp>()) {
        ch.used.insert(lock);
        if (useLock.getAction() != xilinx::AIE::LockAction::Release)
          ch.acquired.insert(lock);
        else
          ch.released.insert(lock);
      }
    auto next = dyn_cast<xilinx::AIE::NextBDOp>(b->getTerminator());
    if (!next)
      break;
    b = next.getDest();
  }
}

// Whether every stream into the S2MM channel (tile, index) comes from a shim
// DMA, as a circuit: data the control code queues. Such a channel moves
// nothing between two runs. A stream from a core, a memtile, a packet flow or
// none found: false.
static bool fedOnlyFromShim(xilinx::AIE::DeviceOp device,
                            xilinx::AIE::TileOp tile, int32_t index) {
  for (auto pkt : device.getOps<xilinx::AIE::PacketFlowOp>())
    for (auto dest : pkt.getOps<xilinx::AIE::PacketDestOp>())
      if (dest.getTile() == tile.getResult() &&
          dest.getBundle() == xilinx::AIE::WireBundle::DMA &&
          dest.getChannel() == index)
        return false;
  bool found = false;
  for (auto flow : device.getOps<xilinx::AIE::FlowOp>()) {
    if (flow.getDest() != tile.getResult() ||
        flow.getDestBundle() != xilinx::AIE::WireBundle::DMA ||
        flow.getDestChannel() != index)
      continue;
    auto src = flow.getSource().getDefiningOp<xilinx::AIE::TileOp>();
    if (!src || !src.isShimTile() ||
        flow.getSourceBundle() != xilinx::AIE::WireBundle::DMA)
      return false;
    found = true;
  }
  return found;
}

bool rearmTileDmaTasks(xilinx::AIE::DeviceOp device) {
  SmallVector<xilinx::AIE::RuntimeSequenceOp> seqs(
      device.getOps<xilinx::AIE::RuntimeSequenceOp>());
  if (seqs.empty())
    return false;

  // One entry per (tile, direction, channel), in IR order.
  llvm::MapVector<std::tuple<Operation *, int, int32_t>, RearmChannel> channels;
  auto visit = [&](xilinx::AIE::TileOp tile, Region &region,
                   bool coreTile) -> bool {
    // The tasks in the order the configuration queues them: each
    // aie.dma_start's chain successor holds the next one.
    SmallVector<xilinx::AIE::DMAStartOp> starts;
    llvm::SmallPtrSet<Block *, 8> seenBlocks;
    for (Block *blk = region.empty() ? nullptr : &region.front();
         blk && seenBlocks.insert(blk).second;) {
      auto it = blk->getOps<xilinx::AIE::DMAStartOp>();
      if (it.empty())
        break;
      auto start = *it.begin();
      starts.push_back(start);
      blk = start.getChain();
    }
    for (auto start : starts) {
      auto key = std::make_tuple(tile.getOperation(),
                                 static_cast<int>(start.getChannelDir()),
                                 start.getChannelIndex());
      RearmChannel &ch = channels[key];
      ch.tile = tile;
      ch.dir = start.getChannelDir();
      ch.index = start.getChannelIndex();
      ch.onCoreTile = coreTile;
      if (!ch.firstStart)
        ch.firstStart = start;
      if (start.getCorePushes())
        ch.corePushes = true;
      Block *head = start.getDest();
      auto bd = head->getOps<xilinx::AIE::DMABDOp>();
      if (bd.empty())
        continue;
      std::optional<int32_t> id = (*bd.begin()).getBdId();
      if (!id)
        return false; // BD ids not assigned: nothing to push by

      ch.tasks.push_back({*id, start.getRepeatCount()});
      if (chainIsFinite(head))
        ch.finite = true;
      collectChain(head, ch);
    }
    return true;
  };
  for (auto mem : device.getOps<xilinx::AIE::MemOp>())
    if (!visit(cast<xilinx::AIE::TileOp>(mem.getTile().getDefiningOp()),
               mem.getBody(), /*coreTile=*/true))
      return false;
  for (auto mem : device.getOps<xilinx::AIE::MemTileDMAOp>())
    if (!visit(cast<xilinx::AIE::TileOp>(mem.getTile().getDefiningOp()),
               mem.getBody(), /*coreTile=*/false))
      return false;

  // A channel the core queues itself is the core's to rearm.
  SmallVector<RearmChannel *> finite;
  // Zero-init locks a finite task acquires that a circular channel also
  // uses: not set back (see below).
  llvm::SmallPtrSet<Operation *, 8> shared;
  for (auto &[key, ch] : channels)
    if (ch.finite && !ch.corePushes)
      finite.push_back(&ch);
  if (finite.empty())
    return false;

  // A device left as it is hangs on its second dispatch on one hardware
  // context; say why at compile time.
  auto leave = [&](RearmChannel *ch, StringRef why) {
    device.emitWarning("finite DMA tasks of tile (")
        << ch->tile.getCol() << ", " << ch->tile.getRow() << ") "
        << stringifyDMAChannelDir(ch->dir) << " " << ch->index
        << " are not re-armed (" << why
        << "): a second dispatch of this design on one hardware context "
           "hangs, unless another design runs in between";
    return false;
  };
  // Locks a core's own code releases: the core may do so at any time.
  llvm::SmallPtrSet<Operation *, 8> coreReleased;
  device.walk([&](xilinx::AIE::CoreOp core) {
    core.walk([&](xilinx::AIE::UseLockOp use) {
      if (use.getAction() == xilinx::AIE::LockAction::Release)
        if (auto lock = use.getLock().getDefiningOp<xilinx::AIE::LockOp>())
          coreReleased.insert(lock.getOperation());
    });
  });
  // Whether the circular channel `c` cannot move data between two runs: an
  // S2MM fed only by streams the control code queues, or an MM2S that waits
  // on some lock and only on locks no core and no circular channel (itself
  // included) releases.
  auto idleBetweenRuns = [&](const RearmChannel &c) {
    if (c.corePushes)
      return false;
    if (c.dir == xilinx::AIE::DMAChannelDir::S2MM)
      return !c.onCoreTile && fedOnlyFromShim(device, c.tile, c.index);
    if (c.acquired.empty())
      return false;
    for (xilinx::AIE::LockOp lock : c.acquired) {
      if (coreReleased.contains(lock.getOperation()))
        return false;
      for (auto &[k, r] : channels)
        if (r.released.contains(lock) && !(r.finite && !r.corePushes))
          return false;
    }
    return true;
  };
  for (RearmChannel *ch : finite) {
    // A core-tile MM2S task drains data its core produces, and a core that
    // is not held until the run starts may have produced and signalled it
    // already: resetting the channel and its locks would drop that output.
    if (ch->onCoreTile && ch->dir == xilinx::AIE::DMAChannelDir::MM2S)
      return leave(ch, "a core-tile MM2S channel may hold its core's output");
    // Setting a lock back to its initial value is only sound when every
    // user of the lock is re-armed with it: a circular or core-queued channel
    // that takes the lock may hold a credit of it at this point. A lock that
    // starts at zero is the exception, and is left alone rather than set,
    // when nothing can release it between two runs: a run that completed gave
    // every credit of it back (a buffer's "full" lock once all its fills are
    // read), and a channel that releases it moves only data the control code
    // queues (a shim stream). A channel fed by a core could release it before
    // the re-arm, to a finite task the reset then drops. A channel that only
    // gives a lock that starts above zero back (a circular reader freeing the
    // buffer a finite task fills) holds no credit of it once the run
    // completed, provided it cannot run between two runs: the lock is set
    // back, which also returns a credit a finite task took before its channel
    // was reset.
    for (auto &[key, other] : channels) {
      if (&other == ch || (other.finite && !other.corePushes))
        continue;
      StringRef user =
          other.corePushes ? "a channel its core queues" : "a circular channel";
      for (xilinx::AIE::LockOp lock : ch->acquired) {
        if (!other.used.contains(lock))
          continue;
        if (lock.getInit().value_or(0) != 0) {
          if (other.acquired.contains(lock) || other.corePushes)
            return leave(
                ch, (Twine("a lock it takes starts above zero and ") + user +
                     (other.acquired.contains(lock) ? " takes" : " uses") +
                     " it too")
                        .str());
          if (!idleBetweenRuns(other))
            return leave(ch, (Twine("a lock it takes is released by ") + user +
                              " that can move data between two runs")
                                 .str());
          continue;
        }
        if (other.corePushes || other.onCoreTile ||
            (other.released.contains(lock) &&
             (other.dir != xilinx::AIE::DMAChannelDir::S2MM ||
              !fedOnlyFromShim(device, other.tile, other.index))))
          return leave(ch, (Twine("a lock it takes is released by ") + user +
                            " that can move data between two runs")
                               .str());
        shared.insert(lock.getOperation());
      }
    }
  }

  for (auto seq : seqs) {
    Block &body = seq.getBody().front();
    OpBuilder b = OpBuilder::atBlockBegin(&body);
    Location loc = seq.getLoc();
    auto i32 = b.getI32Type();
    auto dirAttr = [&](xilinx::AIE::DMAChannelDir d) {
      return xilinx::AIE::DMAChannelDirAttr::get(b.getContext(), d);
    };
    // Every channel is reset before any lock is set, and every lock is
    // set before any task is pushed: a pushed task acquires at once.
    for (RearmChannel *ch : finite)
      xilinx::AIEX::DmaChannelResetOp::create(b, loc, ch->tile.getResult(),
                                              dirAttr(ch->dir),
                                              b.getI32IntegerAttr(ch->index));
    llvm::SetVector<xilinx::AIE::LockOp> locks;
    for (RearmChannel *ch : finite)
      locks.insert(ch->acquired.begin(), ch->acquired.end());
    for (xilinx::AIE::LockOp lock : locks) {
      if (shared.contains(lock.getOperation()))
        continue;
      Value init = arith::ConstantOp::create(
          b, loc, i32, b.getI32IntegerAttr(lock.getInit().value_or(0)));
      xilinx::AIEX::SetLockOp::create(b, loc, lock.getResult(), init);
    }
    for (RearmChannel *ch : finite)
      for (const RearmTask &t : ch->tasks) {
        Value bd = arith::ConstantOp::create(b, loc, i32,
                                             b.getI32IntegerAttr(t.headBd));
        Value rep = arith::ConstantOp::create(b, loc, i32,
                                              b.getI32IntegerAttr(t.repeat));
        xilinx::AIEX::NpuPushQueueOp::create(
            b, loc, b.getI32IntegerAttr(ch->tile.getCol()),
            b.getI32IntegerAttr(ch->tile.getRow()), dirAttr(ch->dir),
            b.getI32IntegerAttr(ch->index), b.getBoolAttr(false), rep, bd,
            /*repeat_state_table_idx=*/nullptr);
      }
  }
  return true;
}

} // namespace

namespace xilinx {

#define GEN_PASS_DECL_AIRRTTONPU
#define GEN_PASS_DEF_AIRRTTONPU
#include "air/Conversion/Passes.h.inc"

//
//
// Converts IR like:
//
// %0 = some.op
// %1 = memref.assume_alignment %0
// %2 = unrealized_conversion_cast %0
//
// to IR like:
//
// %0 = some.op
// %1 = unrealized_conversion_cast %0
// %2 = memref.assume_alignment %1
//

struct RelocateAssumeAlignmentOp
    : public mlir::OpRewritePattern<memref::AssumeAlignmentOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(memref::AssumeAlignmentOp assumeOp,
                  mlir::PatternRewriter &rewriter) const override {

    auto producerOp = assumeOp.getOperand().getDefiningOp();
    if (!producerOp)
      return rewriter.notifyMatchFailure(assumeOp,
                                         "No producer for AssumeAlignmentOp");

    auto castConsumerOp = [&]() -> mlir::Operation * {
      for (auto u : producerOp->getUsers()) {
        if (auto castOp =
                dyn_cast_if_present<mlir::UnrealizedConversionCastOp>(u)) {
          return castOp;
        }
      }
      return {};
    }();

    if (!castConsumerOp)
      return rewriter.notifyMatchFailure(
          assumeOp, "No unrealized_conversion_cast consumer of producer.");

    // Create a new AssumeAlignmentOp that consumes the cast operation's result
    (void)memref::AssumeAlignmentOp::create(rewriter, assumeOp.getLoc(),
                                            castConsumerOp->getResult(0),
                                            assumeOp.getAlignment());

    // Erase the old AssumeAlignmentOp
    rewriter.eraseOp(assumeOp);

    return success();
  }
};

// Fold a constant-index scf.index_switch on the host (runtime-sequence) side.
// After the fused per-wave launch loop is fully unrolled (unrollSCFFors), the
// wave induction variable becomes a constant in each copy, so a launch-scope
// scf.index_switch that selects per-wave host feeds (each wave may run a
// different per-wave mode) has a constant condition. Inline the selected branch
// so its feed ops land
// directly in the runtime-sequence body -- an scf.index_switch cannot be a
// parent of aiex.dma_configure_task_for. On-core (CoreOp) index_switches carry
// a runtime RTP arm and are lowered elsewhere, so they are left untouched.
struct FoldConstIndexSwitchPattern
    : public OpRewritePattern<scf::IndexSwitchOp> {
  using OpRewritePattern<scf::IndexSwitchOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(scf::IndexSwitchOp op,
                                PatternRewriter &rewriter) const override {
    if (op->getParentOfType<AIE::CoreOp>())
      return failure();
    auto argConst = mlir::getConstantIntValue(op.getArg());
    if (!argConst)
      return failure();
    Region *reg = nullptr;
    ArrayRef<int64_t> cases = op.getCases();
    for (size_t i = 0; i < cases.size(); ++i) {
      if (cases[i] == *argConst) {
        reg = &op.getCaseRegions()[i];
        break;
      }
    }
    if (!reg)
      reg = &op.getDefaultRegion();
    Block &bb = reg->front();
    auto yield = cast<scf::YieldOp>(bb.getTerminator());
    SmallVector<Value> results(yield.getOperands());
    rewriter.eraseOp(yield);
    // If the switch carried an async drain token (a fused per-wave mode switch
    // wrapping host feeds is made async upstream so shim-dma-bds can build the
    // launch_end drain), sever the drain's dependency on it. At this stage feed
    // synchronization comes from the transfers' own events; the launch_end
    // wait_all only needs its marker attribute (already counted by
    // markDevicesNeedingLockReset). Rebuild each consuming airrt.wait_all
    // without the switch-token operand, so the token becomes dead and the
    // switch (and its inlined branch wait_all) can be erased cleanly -- a
    // surviving airrt.wait_all -> launch_end wait_all token chain otherwise
    // breaks the dialect conversion's erase ordering.
    if (op.getNumResults() > 0 &&
        isa<airrt::EventType>(op.getResult(op.getNumResults() - 1).getType())) {
      Value switchTok = op.getResult(op.getNumResults() - 1);
      SmallVector<Operation *> users(switchTok.getUsers());
      for (Operation *u : users) {
        auto wa = dyn_cast<airrt::WaitAllOp>(u);
        if (!wa)
          continue;
        SmallVector<Value> newOperands;
        for (Value v : wa->getOperands())
          if (v != switchTok)
            newOperands.push_back(v);
        rewriter.setInsertionPoint(wa);
        auto nwa = airrt::WaitAllOp::create(rewriter, wa.getLoc(),
                                            wa->getResultTypes(), newOperands);
        // Copy the full attribute set (matching AIRRtDialect's FoldWaitAll) so
        // the air.launch_end marker -- load-bearing for multi-iteration launch
        // detection and wave tagging -- is preserved on the rebuilt op.
        nwa->setAttrs(wa->getAttrs());
        rewriter.replaceOp(wa, nwa->getResults());
      }
    }
    rewriter.inlineBlockBefore(&bb, op);
    rewriter.replaceOp(op, results);
    return success();
  }
};

// [chain, position, length] of a transfer of a host loop
// foldInterleavedHostTransferLoops folded; chainInterleavedHostTransferTasks
// joins each run of the loop's tasks, from position 0 on, into one task.
static constexpr llvm::StringLiteral kInterleavedTransfersAttr =
    "air.interleaved_transfers";

// A loop whose trips wait on transfers of the trip before
// (markCarriedTransfers, buildCarriedTasks): on the loop, whether each carried
// transfer is a drain (device to host); on a transfer, its slot; on a wait, the
// slots it waits on, of the previous trip (in the body) or of the last trip
// (after the loop).
static constexpr llvm::StringLiteral kCarriedDrainsAttr = "air.carried_drains";
static constexpr llvm::StringLiteral kCarriedSlotAttr = "air.carried_slot";
static constexpr llvm::StringLiteral kCarriedWaitAttr = "air.carried_wait";
static constexpr llvm::StringLiteral kCarriedLastAttr = "air.carried_last";
// On a loop buildCarriedTasks made: where its carried tasks start among its
// iter_args (after the loop's own).
static constexpr llvm::StringLiteral kCarriedFirstAttr = "air.carried_first";
// On the wait that releases the previous trip's transfers of a queue chain (see
// markCarriedTransfersOf): its releases may go as early as the trip's first
// wait on its own transfers (hoistEarlyReleases).
static constexpr llvm::StringLiteral kPrevTripWaitAttr = "air.prev_trip_wait";

// Whether `v` is a task a loop carries: an iter_arg or a result of a loop
// buildCarriedTasks made.
static bool isCarriedTask(Value v) {
  auto firstOf = [](scf::ForOp loop) -> std::optional<int64_t> {
    if (!loop)
      return std::nullopt;
    if (auto a = loop->getAttrOfType<IntegerAttr>(kCarriedFirstAttr))
      return a.getInt();
    return std::nullopt;
  };
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    auto first = firstOf(loop);
    return first && arg.getArgNumber() >= loop.getNumInductionVars() + *first;
  }
  auto res = dyn_cast<OpResult>(v);
  if (!res)
    return false;
  auto first = firstOf(dyn_cast<scf::ForOp>(res.getOwner()));
  return first && res.getResultNumber() >= *first;
}

struct DmaToNpuPattern : public OpConversionPattern<airrt::DmaMemcpyNdOp> {
  using OpConversionPattern<airrt::DmaMemcpyNdOp>::OpConversionPattern;

  // Only the static-TXN (full ELF) output cannot encode a runtime BD offset.
  // Everywhere else the SSA offset is a legal BD word, and rerouting it to the
  // scratchpad would silently change the host contract: an unwritten parameter
  // reads as zero, so an existing design would keep running and transfer from
  // the wrong address.
  bool outputElf = false;

  DmaToNpuPattern(MLIRContext *context, bool outputElf = false,
                  PatternBenefit benefit = 1)
      : OpConversionPattern<airrt::DmaMemcpyNdOp>(context, benefit),
        outputElf(outputElf) {}

  LogicalResult
  matchAndRewrite(airrt::DmaMemcpyNdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value memref = adaptor.getMemref();
    BaseMemRefType memrefTy = cast<BaseMemRefType>(memref.getType());
    unsigned int bitwidth = memrefTy.getElementTypeBitWidth();
    if (bitwidth != 32 && bitwidth != 16 && bitwidth != 8)
      return failure();

    // Get metadata symbol - must exist
    SymbolRefAttr metadata;
    if (!op->hasAttr("metadata"))
      return failure();
    metadata = op->getAttrOfType<mlir::FlatSymbolRefAttr>("metadata");
    if (!metadata)
      return failure();

    // Verify the metadata symbol exists as a ShimDMAAllocationOp or
    // ObjectFifo. If device doesn't exist or symbol lookup fails, we fail
    // the pattern to avoid crashes.
    auto device = op->getParentOfType<AIE::DeviceOp>();
    if (!device)
      return failure();

    StringRef metadataStr = cast<FlatSymbolRefAttr>(metadata).getValue();
    auto allocOp = AIE::ShimDMAAllocationOp::getForSymbol(device, metadataStr);
    if (!allocOp) {
      // Check for objectfifo as alternative
      auto objFifo = device.lookupSymbol<AIE::ObjectFifoCreateOp>(metadataStr);
      if (!objFifo)
        return failure();
    }

    // Reduce the mixed static/dynamic access pattern to plain constants. A
    // still-dynamic entry indicates an unresolved loop induction variable
    // (e.g. from an unhandled scf.forall); fall back to a neutral value, and
    // for offsets warn so that such bugs are caught early instead of silently
    // producing wrong results.
    auto constify = [](ArrayRef<OpFoldResult> mixed, int64_t defaultValue,
                       llvm::function_ref<void(int)> onDynamic) {
      SmallVector<int64_t> values;
      for (auto [dim, ofr] : llvm::enumerate(mixed)) {
        if (auto constInt = getConstantIntValue(ofr)) {
          values.push_back(*constInt);
          continue;
        }
        if (onDynamic)
          onDynamic(dim);
        values.push_back(defaultValue);
      }
      return values;
    };
    auto *ctx = rewriter.getContext();

    // Runtime-valued access pattern. mlir-aie's shim-NOC BD lowering
    // (AIEDMATasksToNPU rewriteSingleBDDynamic) takes a runtime size as a
    // descriptor operand, so a loop-invariant dynamic dim does not have to be
    // folded away. The descriptor keeps its dimensions and the runtime value
    // rides in the mixed sizes list -- the shape upstream's own static-vs-
    // dynamic equivalence test uses, and the one that lands register-equivalent
    // to the static baseline. (Collapsing a contiguous nest to a runtime `len`
    // instead looks simpler but programs d1_size differently.)
    //
    // Sizes and offsets may be runtime -- a size for a context-length-sized
    // transfer, an offset for a slot that moves per dispatch (a KV append
    // writes position L-1). At most one size, though: constify() below would
    // otherwise silently substitute a default and emit a wrong-sized transfer
    // with no diagnostic.
    SmallVector<OpFoldResult> mixedLengths =
        getMixedValues(adaptor.getStaticLengths(), adaptor.getLengths(), ctx);
    SmallVector<OpFoldResult> mixedStrides =
        getMixedValues(adaptor.getStaticStrides(), adaptor.getStrides(), ctx);
    SmallVector<OpFoldResult> mixedOffsets =
        getMixedValues(adaptor.getStaticOffsets(), adaptor.getOffsets(), ctx);
    // A runtime size becomes the BD's `len`, which is only meaningful if the
    // transfer is one linear run: contiguous row-major below the runtime
    // dimension and inert above it. Then no descriptor dimension is needed and
    // the length is that size scaled by the extent below it.
    // The iteration of a runtime-length BD: its repeats step by iterStride.
    int64_t iterSize = 1, iterStride = 0;
    unsigned iterDim = 0;
    Value dynLen;       // runtime transfer length, in elements (i64)
    Value dynOuterSize; // runtime repeat count (zero outer stride)
    Value dynOffset;    // runtime start offset, in elements (i64)
    // Full ELF only: a runtime number of steps of a strided pattern. It becomes
    // the outermost of the BD's dimensions, counted by a `length_parameter`,
    // so the count may be zero (the BD moves nothing). wrapStride is the step
    // in elements, wrapUnit the elements one step moves.
    Value dynWrapLen;
    int64_t wrapStride = 0, wrapUnit = 0;
    unsigned wrapDim = 0;
    {
      for (auto ofr : mixedStrides)
        if (!getConstantIntValue(ofr))
          return op->emitOpError("runtime-valued DMA stride is not supported");
      SmallVector<unsigned> dynDims;
      for (auto [dim, ofr] : llvm::enumerate(mixedLengths))
        if (!getConstantIntValue(ofr))
          dynDims.push_back(dim);
      if (dynDims.size() > 1)
        return op->emitOpError(
            "more than one runtime-valued DMA size is not supported");
      if (!dynDims.empty()) {
        unsigned dim = dynDims.front();
        // Unit dimensions are inert: with only those outside it, the runtime
        // one is the outermost.
        if (llvm::all_of(
                ArrayRef(mixedLengths).take_front(dim),
                [](OpFoldResult s) { return isConstantIntValue(s, 1); })) {
          for (auto *list : {&mixedLengths, &mixedStrides, &mixedOffsets})
            std::rotate(list->begin(), list->begin() + dim,
                        list->begin() + dim + 1);
          dim = 0;
        }
        // read as adds and multiplies of the sequence's argument, as an
        // offset is (a DSL's slice bound may be an affine.apply)
        Value dynVal = expandAffineOffset(rewriter, op.getLoc(),
                                          cast<Value>(mixedLengths[dim]));
        int64_t below = 1;
        bool contiguous = true;
        for (int i = mixedLengths.size() - 1; i > (int)dim; i--) {
          auto sz = *getConstantIntValue(mixedLengths[i]);
          auto st = *getConstantIntValue(mixedStrides[i]);
          if (st != below && sz != 1)
            contiguous = false;
          below *= sz;
        }
        // A dimension outside the run-time one with stride 0 only repeats the
        // transfer; the repeat count covers it, so it does not break the
        // contiguous run. The outermost other one may step: the BD's iteration
        // moves each repeat along.
        for (unsigned i = 0; i < dim; i++) {
          int64_t sz = *getConstantIntValue(mixedLengths[i]);
          int64_t st = *getConstantIntValue(mixedStrides[i]);
          if (sz == 1 || st == 0)
            continue;
          if (iterSize == 1) {
            iterSize = sz;
            iterStride = st;
            iterDim = i;
            continue;
          }
          contiguous = false;
        }
        int64_t thisStride = *getConstantIntValue(mixedStrides[dim]);
        if (contiguous && thisStride == below) {
          dynLen = below == 1 ? dynVal
                              : arith::MulIOp::create(
                                    rewriter, op.getLoc(), dynVal,
                                    arith::ConstantOp::create(
                                        rewriter, op.getLoc(),
                                        rewriter.getI64IntegerAttr(below)))
                                    .getResult();
        } else if (int64_t unit, base;
                   outputElf && thisStride != 0 &&
                   (iterSize == 1 ||
                    llvm::all_of(
                        llvm::seq<unsigned>(0, dim),
                        [&](unsigned i) {
                          return i == iterDim ||
                                 isConstantIntValue(mixedLengths[i], 1) ||
                                 (i < iterDim &&
                                  isConstantIntValue(mixedStrides[i], 0));
                        })) &&
                   (dim > 0 || !contiguous) &&
                   llvm::count_if(
                       llvm::seq<size_t>(dim + 1, mixedLengths.size()),
                       [&](size_t i) {
                         return i + 1 == mixedLengths.size() ||
                                !isConstantIntValue(mixedLengths[i], 1);
                       }) <= 2 &&
                   llvm::all_of(
                       llvm::seq<size_t>(dim + 1, mixedLengths.size()),
                       [&](size_t i) {
                         return isConstantIntValue(mixedLengths[i], 1) ||
                                !isConstantIntValue(mixedStrides[i], 0);
                       }) &&
                   affineInSequenceArg(dynVal, unit, base,
                                       /*widenOnly=*/true) &&
                   unit > 0 && base == 0) {
          // The runtime size becomes a BD dimension whose steps the BD's
          // length counts: unlike a repeat count, which runs at least once,
          // the count may be zero. Outer dimensions of stride 0 repeat the BD;
          // one outer stepping dimension becomes its iteration. (An outermost
          // runtime size over a contiguous step keeps the repeat count path.)
          dynWrapLen = dynVal;
          wrapDim = dim;
          wrapStride = thisStride;
          wrapUnit = unit * below;
        } else if (dim == 0) {
          // The outermost dim re-runs the descriptor, which the task's
          // repeat_count takes as an operand; a nonzero stride steps its
          // iteration dimension between runs. A repeat inside a stepping one
          // would need a second repeat count.
          if (thisStride != 0)
            for (unsigned i = 1; i < mixedLengths.size(); i++)
              if (*getConstantIntValue(mixedStrides[i]) == 0 &&
                  *getConstantIntValue(mixedLengths[i]) != 1)
                return op->emitOpError("runtime outer size that steps, with a "
                                       "repeat inside it, is not supported");
          dynOuterSize = dynVal;
        } else {
          return op->emitOpError("runtime-valued DMA size in dimension ")
                 << (3 - dim)
                 << " requires a contiguous transfer or a zero outer stride";
        }
      }
      // Runtime offsets go into the BD's linear `offset` operand. Strides are
      // constant, so each runtime dimension adds offset * stride to it.
      for (auto [dim, ofr] : llvm::enumerate(mixedOffsets)) {
        if (getConstantIntValue(ofr))
          continue;
        int64_t stride = *getConstantIntValue(mixedStrides[dim]);
        Value v = expandAffineOffset(rewriter, op.getLoc(), cast<Value>(ofr));
        Value term =
            stride == 1
                ? v
                : arith::MulIOp::create(rewriter, op.getLoc(), v,
                                        arith::ConstantOp::create(
                                            rewriter, op.getLoc(),
                                            rewriter.getI64IntegerAttr(stride)))
                      .getResult();
        dynOffset = dynOffset ? arith::AddIOp::create(rewriter, op.getLoc(),
                                                      dynOffset, term)
                                    .getResult()
                              : term;
      }
    }

    // Entry i of each list is dimension 3-i, outermost first. Runtime offsets
    // are counted as 0 here; they are in dynOffset.
    SmallVector<int64_t> staticOffsets =
        constify(mixedOffsets, /*defaultValue=*/0, nullptr);
    SmallVector<int64_t> staticSizes =
        constify(mixedLengths, /*defaultValue=*/1, nullptr);
    // The innermost transfer length is at least one element.
    staticSizes[3] = std::max((int64_t)1, staticSizes[3]);
    SmallVector<int64_t> staticStrides =
        constify(mixedStrides, /*defaultValue=*/0, nullptr);

    // The offset in elements.
    int64_t totalOffset = air::getLinearOffset(staticOffsets, staticStrides);

    // Transfer length is ALWAYS the product of lowest 3 dimensions only
    int64_t transferLen = staticSizes[1] * staticSizes[2] * staticSizes[3];

    // repeat_count is ALWAYS size[0] - 1 (the highest dimension)
    // repeat_count = 0 means execute once, repeat_count = 3 means execute 4
    // times
    int64_t repeatCount = std::max((int64_t)0, staticSizes[0] - 1);
    // A runtime outer size drives the task's repeat_count operand; the
    // descriptor itself stays constant. mlir-aie wants (n - 1). Its iteration
    // dimension, if it steps, wraps at the most runs that stay in the buffer
    // and that the BD's iteration size field holds.
    Value repeatCountVal;
    int64_t maxRuns = 256;
    if (dynOuterSize && staticStrides[0] != 0) {
      maxRuns = std::min<int64_t>(
          maxRuns, air::getDmaBdLimits(op, air::MemorySpace::L3).maxIterWrap);
      auto memTy = dyn_cast<MemRefType>(op.getMemref().getType());
      if (!memTy || !memTy.hasStaticShape())
        return op->emitOpError("a runtime outer size that steps through its "
                               "buffer needs a static buffer");
      // A runtime offset only moves the runs further in; the bound takes the
      // static part.
      int64_t span = 1;
      for (int i = 1; i < 4; i++)
        span += (staticSizes[i] - 1) * staticStrides[i];
      maxRuns = std::min<int64_t>(
          maxRuns,
          (memTy.getNumElements() - totalOffset - span) / staticStrides[0] + 1);
      if (maxRuns < 1)
        return op->emitOpError("runtime outer size: one run overruns the "
                               "buffer");
      staticSizes[0] = maxRuns;
      // Past maxRuns the iteration wraps and re-reads the first run.
      if (failed(boundHostSize(op->getParentOfType<ModuleOp>(), dynOuterSize,
                               maxRuns)))
        return op->emitOpError("a runtime outer size that steps through its "
                               "buffer must be affine in one sequence "
                               "argument, for the host to bound it");
    }
    if (dynOuterSize) {
      auto i32 = rewriter.getI32Type();
      Value n =
          arith::TruncIOp::create(rewriter, op.getLoc(), i32, dynOuterSize);
      repeatCountVal = arith::SubIOp::create(
          rewriter, op.getLoc(), n,
          arith::ConstantOp::create(rewriter, op.getLoc(),
                                    rewriter.getI32IntegerAttr(1)));
    }

    // The 4th dimension is included in dma_bd dimensions if stride[0] != 0
    // (the iteration_stride tells the hardware how to advance offset each
    // repeat)
    bool use4thDimInBd = (staticStrides[0] != 0);

    // Build BDDimLayoutArrayAttr for the data layout transformation
    SmallVector<AIE::BDDimLayoutAttr> dimLayouts;

    // Determine starting index for dims based on whether we use 4th dim
    int startDim = use4thDimInBd ? 0 : 1;

    // Build dimension layouts from sizes and strides
    for (int i = startDim; i < 4; i++) {
      int64_t size = staticSizes[i];
      int64_t stride = staticStrides[i];
      // stride=0 with size>1 at dims 1-2 means "repeat at same address"
      // (broadcast pattern). Fold into repeat_count instead of passing to
      // BD dimensions, since aie.dma_bd rejects stride=0. Dim 3 (innermost)
      // is excluded because stride=0 there is the trivial/degenerate case.
      if (i > 0 && i < 3 && stride == 0 && size > 1) {
        repeatCount = (repeatCount + 1) * size - 1;
        // Adjust transfer length to exclude the folded dimension.
        transferLen /= size;
        continue;
      }
      // Include dimension if size > 1, if it's the innermost dimension,
      // or if the 4th dim is in use and this is a middle dim (retain size-1
      // dims to preserve the 4-entry layout needed for iteration_stride).
      if (size > 1 || i == 3 || (use4thDimInBd && i > 0)) {
        auto dimLayout = AIE::BDDimLayoutAttr::get(ctx, size, stride);
        dimLayouts.push_back(dimLayout);
      }
    }
    // A runtime number of steps: the BD's outermost dimension is sized for
    // the most steps the buffer holds (the length parameter decides how many
    // run), the pattern's other dimensions below it.
    if (dynWrapLen) {
      auto memTy = dyn_cast<MemRefType>(op.getMemref().getType());
      if (!memTy || !memTy.hasStaticShape())
        return op->emitOpError("a runtime count of strided steps needs a "
                               "static buffer");
      int64_t span = 1;
      for (int i = wrapDim + 1; i < 4; i++)
        span += (staticSizes[i] - 1) * staticStrides[i];
      if (iterSize > 1)
        span += (iterSize - 1) * iterStride;
      int64_t most =
          (memTy.getNumElements() - totalOffset - span) / wrapStride + 1;
      if (most < 2)
        return op->emitOpError("runtime count of strided steps: the buffer "
                               "holds fewer than two");
      dimLayouts.clear();
      dimLayouts.push_back(AIE::BDDimLayoutAttr::get(ctx, most, wrapStride));
      for (int i = wrapDim + 1; i < 4; i++)
        if (staticSizes[i] > 1 || i == 3)
          dimLayouts.push_back(
              AIE::BDDimLayoutAttr::get(ctx, staticSizes[i], staticStrides[i]));
      // A lone contiguous run per step past the innermost wrap (a block of
      // keys, say) goes as rows the wrap holds.
      if (dimLayouts.size() == 2 && dimLayouts[1].getStride() == 1) {
        air::DmaBdLimits lim = air::getDmaBdLimits(op, air::MemorySpace::L3);
        int64_t n = dimLayouts[1].getSize();
        if (auto [k, row] =
                contiguousRows(n, memTy.getElementTypeBitWidth(), lim);
            k > 1) {
          dimLayouts.pop_back();
          dimLayouts.push_back(AIE::BDDimLayoutAttr::get(ctx, k, row));
          dimLayouts.push_back(AIE::BDDimLayoutAttr::get(ctx, row, 1));
        }
      }
      transferLen = 0;
      // the dimensions outside it (stride 0 or extent 1, or the one that
      // steps) repeat it
      int64_t runs = 1;
      for (unsigned i = 0; i < wrapDim; i++)
        runs *= staticSizes[i];
      repeatCount = runs - 1;
    }
    // A runtime-length BD has no dimensions: an inner stepping dimension runs
    // as repeats of its iteration.
    if (dynLen && iterDim > 0)
      repeatCount = (repeatCount + 1) * iterSize - 1;

    AIE::BDDimLayoutArrayAttr dimsAttr =
        AIE::BDDimLayoutArrayAttr::get(ctx, dimLayouts);

    // Determine if this is an output (S2MM) channel.
    // S2MM channels issue tokens by default, MM2S channels do not.
    // Feeds marked `air.preserve_shim_dma_order` (lockstep-coupled shim feeds
    // that opted out of per-channel BD folding) also issue a token so they can
    // be awaited for bounded double-buffered backpressure (see
    // synthesizeDoubleBufferedAwaits below).
    bool paced = op->hasAttr(air::attrs::PreserveShimDmaOrder);
    // A core-started task is armed here and queued by the core with a
    // completion token, which the host awaits.
    auto issueBd = op->getAttrOfType<IntegerAttr>("air.device_issue_bd");
    bool issueToken = air::isDeviceToHostShimDMA(op) || paced || issueBd;

    // Narrow the runtime length/offset here, not inside the descriptor block:
    // that block admits only the BD ops themselves. Place each narrowing at its
    // operand's definition rather than at the rewriter's cursor -- a converted
    // operand can be materialized further down the block, and a use built at
    // the cursor would then not be dominated by it.
    auto narrowToI32 = [&](Value v) -> Value {
      if (!v)
        return Value();
      OpBuilder::InsertionGuard g(rewriter);
      if (Operation *def = v.getDefiningOp())
        rewriter.setInsertionPointAfter(def);
      else
        rewriter.setInsertionPointToStart(cast<BlockArgument>(v).getOwner());
      return arith::TruncIOp::create(rewriter, op.getLoc(),
                                     rewriter.getI32Type(), v);
    };
    // A dynamic offset replaces the BD's static offset, so include the
    // contributions of the constant dimensions as well. Stride unrolling,
    // for example, puts each split group's base in those dimensions.
    auto addStaticOffset = [&](Value v) -> Value {
      if (!v || !totalOffset)
        return v;
      OpBuilder::InsertionGuard g(rewriter);
      if (Operation *def = v.getDefiningOp())
        rewriter.setInsertionPointAfter(def);
      else
        rewriter.setInsertionPointToStart(cast<BlockArgument>(v).getOwner());
      Value addend = arith::ConstantOp::create(
          rewriter, op.getLoc(),
          rewriter.getIntegerAttr(v.getType(), totalOffset));
      return arith::AddIOp::create(rewriter, op.getLoc(), v, addend);
    };
    Value dynLenI32 = narrowToI32(dynLen);
    AIE::BDIterationAttr iteration =
        dynLen && iterSize > 1
            ? AIE::BDIterationAttr::get(ctx, iterSize, iterStride, 0)
            : nullptr;
    // The descriptor bounds its length but not the runs its iteration adds.
    if (iteration) {
      auto memTy = dyn_cast<MemRefType>(op.getMemref().getType());
      if (!memTy || !memTy.hasStaticShape())
        return op->emitOpError("a runtime length under a stepping dimension "
                               "needs a static buffer");
      int64_t most =
          memTy.getNumElements() - totalOffset - (iterSize - 1) * iterStride;
      if (most < 1)
        return op->emitOpError("runtime length: its iteration overruns the "
                               "buffer");
      if (failed(boundHostSize(op->getParentOfType<ModuleOp>(), dynLen, most)))
        return op->emitOpError("a runtime length under a stepping dimension "
                               "must be affine in one sequence argument, for "
                               "the host to bound it");
    }
    Value dynOffsetI32 = narrowToI32(addStaticOffset(dynOffset));

    // In a full ELF, a run-time outer size that steps through the buffer is a
    // length parameter when the runs fit the BD's addressing dimensions: the
    // outermost one runs as far as the length the host sets. A repeat
    // parameter restricts which BD id may start the task, and a shim runs out
    // of those ids with several such tasks in flight.
    StringAttr stepLenParam, stepOffParam;
    int64_t stepUnit = 0, stepBase = 0;
    Value stepOffResidual;
    SmallVector<AIE::BDDimLayoutAttr> stepDims;
    auto packetChannel = [&]() {
      ModuleOp module = op->getParentOfType<ModuleOp>();
      bool found = false;
      module.walk([&](AIE::ShimDMAAllocationOp alloc) {
        if (alloc.getSymName() == metadata.getLeafReference().getValue())
          found |=
              sourcesPacketFlow(alloc->getParentOfType<AIE::DeviceOp>(), alloc);
      });
      return found;
    };
    // On a packet flow each run is a packet of its own, so the runs stay
    // repeats there.
    if (outputElf && repeatCountVal && !issueBd && !dynLen &&
        staticStrides[0] != 0 && staticSizes[1] == 1 &&
        !op->hasAttr("packet") && !packetChannel() &&
        affineInSequenceArg(dynOuterSize, stepUnit, stepBase,
                            /*widenOnly=*/true) &&
        stepUnit > 0 && stepBase == 0) {
      air::DmaBdLimits lim = air::getDmaBdLimits(op, air::MemorySpace::L3);
      int64_t bits =
          cast<MemRefType>(op.getMemref().getType()).getElementTypeBitWidth();
      // An addressing dimension's wrap, in the BD's units, if it fits.
      auto wrap = [&](int64_t elems) {
        return elems * bits % lim.granuleBits == 0 &&
               elems * bits / lim.granuleBits <= lim.maxWrap;
      };
      SmallVector<std::pair<int64_t, int64_t>> inner;
      if (staticSizes[2] > 1) {
        if (staticSizes[2] <= lim.maxWrap && staticStrides[3] == 1 &&
            wrap(staticSizes[3]))
          inner = {{staticSizes[2], staticStrides[2]}, {staticSizes[3], 1}};
      } else if (staticStrides[3] == 1) {
        // One contiguous run per step: split it into rows the innermost wrap
        // holds.
        if (auto [k, row] = contiguousRows(staticSizes[3], bits, lim); k)
          inner = {{k, row}, {row, 1}};
      }
      // The length's unit must be whole 16-byte blocks.
      int64_t unitBits = stepUnit * transferLen * bits;
      if (!inner.empty() && unitBits % 128 == 0) {
        ModuleOp module = op->getParentOfType<ModuleOp>();
        bool ok = true;
        if (dynOffset && reachesSequenceArg(dynOffset)) {
          stepOffParam = declareBlockArgOffsetParameter(
              module, dynOffset, rewriter, stepOffResidual);
          ok = bool(stepOffParam);
        }
        if (ok)
          stepLenParam = declareBlockArgLengthParameter(
              module, dynOuterSize, rewriter, stepUnit, stepBase);
      }
      if (stepLenParam) {
        // The static length is 0; the parameter gives all of it.
        stepUnit *= transferLen;
        stepDims.push_back(
            AIE::BDDimLayoutAttr::get(ctx, staticSizes[0], staticStrides[0]));
        for (auto [size, stride] : inner)
          stepDims.push_back(AIE::BDDimLayoutAttr::get(ctx, size, stride));
        repeatCount = 0;
        repeatCountVal = Value();
      }
    }

    // A full ELF has no queue word to compute the count into: the host writes
    // it to the scratchpad, and the task's own count is the most it may be.
    StringAttr repeatParam;
    if (outputElf && repeatCountVal && !issueBd) {
      repeatParam = declareBlockArgRepeatParameter(
          op->getParentOfType<ModuleOp>(), dynOuterSize, rewriter);
      if (!repeatParam)
        return op->emitOpError("a runtime repeat count in a full ELF must be "
                               "affine in a runtime sequence argument");
      repeatCount = maxRuns - 1;
      repeatCountVal = Value();
    }

    // Create DMAConfigureTaskForOp with proper repeat_count from highest
    // dimension
    auto configTaskOp = AIEX::DMAConfigureTaskForOp::create(
        rewriter, op.getLoc(),
        rewriter.getIndexType(),          // result type
        metadata,                         // alloc symbol reference
        rewriter.getBoolAttr(issueToken), // issue_token = true for S2MM / paced
        rewriter.getI32IntegerAttr(
            repeatCount), // repeat_count from highest dim
        repeatCountVal    // runtime repeat count, when the outer size is one
    );
    if (paced)
      configTaskOp->setAttr(air::attrs::PreserveShimDmaOrder,
                            rewriter.getUnitAttr());
    // Carry the coalesced-feed marker so the double-buffered await synthesis
    // paces this merged channel at depth 1 (no cross-run overlap).
    if (op->hasAttr(air::attrs::CoalescedShimFeed))
      configTaskOp->setAttr(air::attrs::CoalescedShimFeed,
                            rewriter.getUnitAttr());
    // Carry the fused-launch wave index so the per-wave
    // RTP/set_lock/output-S2MM hoist can group this feed by its launch
    // iteration.
    if (auto wave = op->getAttr(air::attrs::LaunchWave))
      configTaskOp->setAttr(air::attrs::LaunchWave, wave);
    if (auto chain = op->getAttr(kInterleavedTransfersAttr))
      configTaskOp->setAttr(kInterleavedTransfersAttr, chain);

    // Create the body region of the configure task op
    Block *bodyBlock = rewriter.createBlock(&configTaskOp.getBody());
    rewriter.setInsertionPointToStart(bodyBlock);

    // Check for packet attribute on the source DMA op. This is needed for
    // direct L3→L1 packet-switched flows where the shim DMA BD must include
    // the packet header for correct routing.
    auto pktAttr = op->getAttrOfType<AIE::PacketInfoAttr>("packet");

    // Runtime length or offset: the descriptor carries no dimensions -- it is
    // one linear run -- and takes `len` / `offset` as operands, the form
    // mlir-aie's shim-NOC lowering encodes into a runtime BD. Staying on the
    // DMA-task path matters: npu.dma_memcpy_nd's dynamic lowering hardwires BD
    // id 0, so a dynamic transfer sharing a shim tile with a task-path one
    // would silently overwrite its descriptor.
    // A runtime length in a full ELF has no BD word to compute it into; when
    // it is affine in the sequence's argument, the scratchpad carries it
    // instead (see declareBlockArgLengthParameter).
    // An offset that only varies with a loop folds once the loop unrolls and
    // stays an operand. One taken from the sequence's argument needs its own
    // offset parameter; if it cannot have one, the length stays runtime too.
    int64_t lenUnit = 0, lenBase = 0;
    StringAttr lenParam, offParam;
    Value offResidual;
    if (outputElf && dynLenI32 &&
        affineInSequenceArg(dynLen, lenUnit, lenBase, /*widenOnly=*/true) &&
        lenUnit > 0 && lenBase >= 0) {
      bool seqOffset = dynOffset && reachesSequenceArg(dynOffset);
      if (seqOffset) {
        OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPoint(configTaskOp);
        offParam = declareBlockArgOffsetParameter(
            op->getParentOfType<ModuleOp>(), dynOffset, rewriter, offResidual);
      }
      if (!seqOffset || offParam)
        lenParam =
            declareBlockArgLengthParameter(op->getParentOfType<ModuleOp>(),
                                           dynLen, rewriter, lenUnit, lenBase);
    }
    if (stepLenParam) {
      Value offset = dynOffsetI32;
      if (stepOffParam)
        offset = stepOffResidual ? castToI32(rewriter, op.getLoc(),
                                             addStaticOffset(stepOffResidual))
                                 : Value();
      AIE::DMABDOp::create(
          rewriter, op.getLoc(), memref, offset, /*len=*/Value(),
          /*static_offset=*/
          offset ? nullptr : rewriter.getI32IntegerAttr(totalOffset),
          /*static_len=*/rewriter.getI32IntegerAttr(0),
          /*sizes=*/ValueRange{}, /*strides=*/ValueRange{},
          /*static_sizes=*/
          rewriter.getDenseI64ArrayAttr(llvm::to_vector(
              llvm::map_range(stepDims,
                              [](AIE::BDDimLayoutAttr d) {
                                return static_cast<int64_t>(d.getSize());
                              }))),
          /*static_strides=*/
          rewriter.getDenseI64ArrayAttr(llvm::to_vector(
              llvm::map_range(stepDims,
                              [](AIE::BDDimLayoutAttr d) {
                                return static_cast<int64_t>(d.getStride());
                              }))),
          /*pad_dimensions=*/nullptr, /*bd_id_val=*/nullptr,
          /*bd_id=*/nullptr, pktAttr,
          /*out_of_order_id=*/nullptr, /*bd_tag=*/nullptr,
          /*out_of_order_tag=*/nullptr,
          /*burst_length=*/nullptr, /*axcache=*/nullptr,
          /*iteration=*/nullptr,
          stepOffParam ? FlatSymbolRefAttr::get(stepOffParam) : nullptr,
          /*offset_unit=*/nullptr, /*offset_state_table_idx=*/nullptr,
          FlatSymbolRefAttr::get(stepLenParam),
          rewriter.getI32IntegerAttr(stepUnit),
          /*length_state_table_idx=*/nullptr,
          /*length_core_encoded=*/nullptr, /*next_bd_id=*/nullptr);
    } else if (lenParam) {
      Value offset = dynOffsetI32;
      if (offParam)
        offset = castToI32(rewriter, op.getLoc(), addStaticOffset(offResidual));
      // Under an iteration the length is counted in rows (iterationRows).
      DenseI64ArrayAttr rowSizes, rowStrides;
      if (iteration) {
        auto [most, row] = iterationRows(
            cast<MemRefType>(op.getMemref().getType()),
            xilinx::air::getDmaBdLimits(op, xilinx::air::MemorySpace::L3),
            lenUnit, lenBase, totalOffset, iterSize, iterStride);
        if (!row)
          return op->emitOpError("runtime length under an iteration: no row "
                                 "of its unit fits a BD dimension twice");
        rowSizes = rewriter.getDenseI64ArrayAttr({most, row});
        rowStrides = rewriter.getDenseI64ArrayAttr({row, 1});
      }
      AIE::DMABDOp::create(
          rewriter, op.getLoc(), memref, offset, /*len=*/Value(),
          /*static_offset=*/
          offset ? nullptr : rewriter.getI32IntegerAttr(totalOffset),
          /*static_len=*/rewriter.getI32IntegerAttr(lenBase),
          /*sizes=*/ValueRange{}, /*strides=*/ValueRange{},
          /*static_sizes=*/rowSizes, /*static_strides=*/rowStrides,
          /*pad_dimensions=*/nullptr, /*bd_id_val=*/nullptr,
          /*bd_id=*/nullptr, pktAttr,
          /*out_of_order_id=*/nullptr, /*bd_tag=*/nullptr,
          /*out_of_order_tag=*/nullptr,
          /*burst_length=*/nullptr, /*axcache=*/nullptr, iteration,
          offParam ? FlatSymbolRefAttr::get(offParam) : nullptr,
          /*offset_unit=*/nullptr, /*offset_state_table_idx=*/nullptr,
          FlatSymbolRefAttr::get(lenParam), rewriter.getI32IntegerAttr(lenUnit),
          /*length_state_table_idx=*/nullptr,
          /*length_core_encoded=*/nullptr, /*next_bd_id=*/nullptr);
    } else if (dynLenI32) {
      // A runtime length only arises for a transfer this pass has already
      // checked is one linear run, so the descriptor needs no dimensions --
      // the length carries the whole extent.
      AIE::DMABDOp::create(
          rewriter, op.getLoc(), memref, dynOffsetI32, dynLenI32,
          /*static_offset=*/
          dynOffsetI32 ? nullptr : rewriter.getI32IntegerAttr(totalOffset),
          /*static_len=*/nullptr,
          /*sizes=*/ValueRange{}, /*strides=*/ValueRange{},
          /*static_sizes=*/nullptr, /*static_strides=*/nullptr,
          /*pad_dimensions=*/nullptr, /*bd_id_val=*/nullptr,
          /*bd_id=*/nullptr, pktAttr,
          /*out_of_order_id=*/nullptr, /*bd_tag=*/nullptr,
          /*out_of_order_tag=*/nullptr,
          /*burst_length=*/nullptr, /*axcache=*/nullptr, iteration,
          /*offset_parameter=*/nullptr, /*offset_unit=*/nullptr,
          /*offset_state_table_idx=*/nullptr, /*length_parameter=*/nullptr,
          /*length_unit=*/nullptr, /*length_state_table_idx=*/nullptr,
          /*length_core_encoded=*/nullptr, /*next_bd_id=*/nullptr);
    } else if (dynOffsetI32) {
      // Only the address moves. Build the descriptor exactly as the static path
      // would -- a KV append writes NGRP chunks at a region stride, and
      // collapsing that to one linear run would scatter every group but the
      // first -- then swap the constant offset for the runtime one.
      AIE::DMABDOp bd =
          dimLayouts.empty()
              ? (pktAttr
                     ? AIE::DMABDOp::create(rewriter, op.getLoc(), memref, 0,
                                            static_cast<int>(transferLen),
                                            pktAttr)
                     : AIE::DMABDOp::create(rewriter, op.getLoc(), memref, 0,
                                            static_cast<int>(transferLen)))
              : (pktAttr
                     ? AIE::DMABDOp::create(rewriter, op.getLoc(), memref, 0,
                                            static_cast<int>(transferLen),
                                            dimsAttr, pktAttr)
                     : AIE::DMABDOp::create(rewriter, op.getLoc(), memref, 0,
                                            static_cast<int>(transferLen),
                                            dimsAttr));
      // A runtime offset carried as an SSA operand becomes a BD word computed
      // at dispatch, which only the C++ TXN target can encode -- a static TXN,
      // and therefore the full-ELF output, cannot. When the offset is
      // genuinely the sequence's own operand, hand it to the scratchpad
      // instead: `offset_parameter` names a parameter the host writes per
      // dispatch and firmware folds into the BD address, leaving the
      // instruction stream constant. Same mechanism as a herd's runtime
      // scalar, in its `addr` flavour.
      Value offsetResidual;
      StringAttr paramName = outputElf
                                 ? declareBlockArgOffsetParameter(
                                       op->getParentOfType<ModuleOp>(),
                                       dynOffset, rewriter, offsetResidual)
                                 : nullptr;
      if (paramName) {
        bd.setOffsetParameterAttr(FlatSymbolRefAttr::get(paramName));
        // Decompose only the original dynamic expression above, preserving
        // the scratchpad parameter's identity and any casts in its residual.
        // The static dimensions belong on the BD, not in the host parameter.
        bd.setStaticOffsetAttr(rewriter.getI32IntegerAttr(totalOffset));
        offsetResidual = addStaticOffset(offsetResidual);
        if (offsetResidual) {
          // The BD's offset operand is i32; the residual is whatever type the
          // address arithmetic left it in.
          bd.getOffsetMutable().assign(
              castToI32(rewriter, op.getLoc(), offsetResidual));
          bd.removeStaticOffsetAttr();
        }
      } else {
        bd.getOffsetMutable().assign(dynOffsetI32);
        bd.removeStaticOffsetAttr();
      }
    } else if (dimLayouts.empty() && !pktAttr) {
      AIE::DMABDOp::create(rewriter, op.getLoc(), memref,
                           static_cast<int>(totalOffset),
                           static_cast<int>(transferLen));
    } else if (dimLayouts.empty() && pktAttr) {
      AIE::DMABDOp::create(rewriter, op.getLoc(), memref,
                           static_cast<int>(totalOffset),
                           static_cast<int>(transferLen), pktAttr);
    } else if (!dimLayouts.empty() && !pktAttr) {
      AIE::DMABDOp::create(rewriter, op.getLoc(), memref,
                           static_cast<int>(totalOffset),
                           static_cast<int>(transferLen), dimsAttr);
    } else {
      AIE::DMABDOp::create(rewriter, op.getLoc(), memref,
                           static_cast<int>(totalOffset),
                           static_cast<int>(transferLen), dimsAttr, pktAttr);
    }

    if (dynWrapLen) {
      int64_t unit = 0, base = 0;
      StringAttr lenParam = declareBlockArgLengthParameter(
          op->getParentOfType<ModuleOp>(), dynWrapLen, rewriter, unit, base);
      if (!lenParam)
        return op->emitOpError("runtime count of strided steps: no length "
                               "parameter");
      AIE::DMABDOp bd;
      bodyBlock->walk([&](AIE::DMABDOp b) { bd = b; });
      if (iterSize > 1)
        bd.setIterationAttr(
            AIE::BDIterationAttr::get(ctx, iterSize, iterStride, 0));
      bd.setLengthParameterAttr(FlatSymbolRefAttr::get(lenParam));
      bd.setLengthUnitAttr(rewriter.getI32IntegerAttr(wrapUnit));
    }

    // Create aie.end to terminate the block
    AIE::EndOp::create(rewriter, op.getLoc());

    // Move insertion point after the configure task op
    rewriter.setInsertionPointAfter(configTaskOp);

    if (issueBd) {
      // The core addresses the BD by id, so it is pinned; the core starts it.
      configTaskOp.walk([&](AIE::DMABDOp bd) {
        bd.setBdIdAttr(rewriter.getI32IntegerAttr(issueBd.getInt()));
      });
      if (op->hasAttr("air.host_issue")) {
        // The host's control packets set its length and queue it, by BD id.
        if (repeatCountVal || repeatCount)
          return op->emitOpError("a host-patched transfer must be one BD "
                                 "without repeats");
        configTaskOp->setAttr("air.host_issue", rewriter.getUnitAttr());
        configTaskOp->setAttr("air.device_issue_lock",
                              rewriter.getStringAttr(""));
      } else {
        configTaskOp->setAttr("air.device_issue_lock",
                              op->getAttr("air.device_issue_lock"));
        // A core that starts it in a loop starts it this many times.
        if (auto n = op->getAttr("air.device_issue_count"))
          configTaskOp->setAttr("air.device_issue_count", n);
      }
      // The core's task-queue word carries the repeat count the BD was shaped
      // with here (bits 16-23), as a host start's would.
      if (repeatCountVal || repeatCount > 0xFF)
        return op->emitOpError("a core-started transfer needs a constant "
                               "repeat count below 256");
      auto issueId = op->hasAttr("air.host_issue")
                         ? Attribute()
                         : op->getAttr("air.device_issue");
      // every copy of the issue (an unrolled loop) pushes its own word
      SmallVector<memref::StoreOp> pushes;
      op->getParentOfType<ModuleOp>().walk([&](memref::StoreOp st) {
        if (issueId && st->getAttr("air.device_issue") == issueId)
          pushes.push_back(st);
      });
      if (issueId && pushes.empty())
        return op->emitOpError("no core-side queue word for this transfer");
      for (memref::StoreOp push : pushes) {
        auto word = getConstantIntValue(push.getValue());
        if (!word)
          return op->emitOpError("no core-side queue word for this transfer");
        if (!repeatCount)
          continue;
        OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPoint(push);
        Value v = arith::ConstantOp::create(
            rewriter, push.getLoc(),
            rewriter.getI32IntegerAttr(*word | (repeatCount << 16)));
        rewriter.modifyOpInPlace(push,
                                 [&] { push.getValueMutable().assign(v); });
      }
    } else {
      auto start = AIEX::DMAStartTaskOp::create(rewriter, op.getLoc(),
                                                configTaskOp.getResult());
      if (repeatParam)
        start.setRepeatParameterAttr(FlatSymbolRefAttr::get(repeatParam));
    }

    // The task stands for the transfer: the wait_alls naming the transfer's
    // event await or free it (AIRRtWaitAllOpConversion). A transfer a loop
    // carries to its next trip keeps its slot (markCarriedTransfers).
    if (auto slot = op->getAttr(kCarriedSlotAttr))
      configTaskOp->setAttr(kCarriedSlotAttr, slot);
    if (op->getNumResults())
      rewriter.replaceOp(op, configTaskOp.getResult());
    else
      rewriter.eraseOp(op);

    return success();
  }
};

// Helper method to get AIE device by segment name
AIE::DeviceOp getDeviceByName(ModuleOp module, StringAttr segmentName) {
  for (auto d : module.getOps<AIE::DeviceOp>()) {
    if (d.getSymName() == segmentName)
      return d;
  }
  return nullptr;
}

// Helper method to get AIE device by segment name.
// This overload accepts the segment name as a StringRef and returns the
// AIE::DeviceOp whose symbol name matches the given segment name, or nullptr
// if no matching device is found in the module.
AIE::DeviceOp getDeviceByName(ModuleOp module, StringRef segmentName) {
  for (auto d : module.getOps<AIE::DeviceOp>()) {
    if (d.getSymName() == segmentName)
      return d;
  }
  return nullptr;
}

struct HerdLoadToNpuPattern : public OpConversionPattern<airrt::HerdLoadOp> {
  using OpConversionPattern<airrt::HerdLoadOp>::OpConversionPattern;

  HerdLoadToNpuPattern(MLIRContext *context, PatternBenefit benefit = 1)
      : OpConversionPattern<airrt::HerdLoadOp>(context, benefit) {}

  // A device's cores by tile and its buffers by name, keeping the first of
  // each in walk order. Built once per device: every herd load asks about
  // every core of its herd, and this conversion adds no cores or buffers.
  struct DeviceIndex {
    llvm::DenseMap<std::pair<int, int>, AIE::CoreOp> cores;
    llvm::StringMap<AIE::BufferOp> buffers;
  };
  const DeviceIndex &indexOf(AIE::DeviceOp device) const {
    auto inserted = indexes.try_emplace(device.getOperation());
    DeviceIndex &index = inserted.first->second;
    if (inserted.second) {
      device.walk([&](AIE::CoreOp core) {
        auto tile = core.getTileOp();
        index.cores.try_emplace({tile.getCol(), tile.getRow()}, core);
      });
      device.walk([&](AIE::BufferOp buffer) {
        if (auto name = buffer->getAttrOfType<StringAttr>(
                SymbolTable::getSymbolAttrName()))
          index.buffers.try_emplace(name.getValue(), buffer);
      });
    }
    return index;
  }
  mutable llvm::DenseMap<Operation *, DeviceIndex> indexes;

  // Before a herd's arm: wait until the core at (x, y) has read the previous
  // one, then mark this one unread. Only cores that rerun have a free lock,
  // and only a herd load that sets the herd lock arms one.
  static LogicalResult waitForHerdFree(ConversionPatternRewriter &rewriter,
                                       airrt::HerdLoadOp op,
                                       AIE::DeviceOp device, int x, int y,
                                       Attribute waveAttr) {
    if (!device || !op.getNumOperands())
      return success();
    auto lock = air::lookupBySymName<AIE::LockOp>(
        device,
        "__air_herd_free_" + std::to_string(x) + "_" + std::to_string(y));
    if (!lock)
      return success();
    const AIE::AIETargetModel &tm = device.getTargetModel();
    std::optional<uint32_t> addr;
    if (lock.getLockID())
      addr = tm.getLocalLockAddress(lock.getLockIDValue(), lock.getTileID());
    if (!addr)
      return op.emitOpError("cannot wait on the free lock of the core at (")
             << x << ", " << y << "): it has no lock address";
    Location loc = op.getLoc();
    auto i32 = [&](int64_t v) {
      return arith::ConstantIntOp::create(rewriter, loc, rewriter.getI32Type(),
                                          v);
    };
    uint32_t mask = llvm::NextPowerOf2(tm.getMaxLockValue()) - 1;
    auto poll = AIEX::NpuMaskPollOp::create(
        rewriter, loc, i32(*addr), i32(1), i32(mask), nullptr,
        rewriter.getI32IntegerAttr(lock.colIndex()),
        rewriter.getI32IntegerAttr(lock.rowIndex()));
    auto take =
        AIEX::SetLockOp::create(rewriter, loc, lock.getResult(), i32(0));
    for (Operation *o : {poll.getOperation(), take.getOperation()}) {
      o->setAttr(kHerdFreeAttr, rewriter.getUnitAttr());
      if (waveAttr)
        o->setAttr(air::attrs::LaunchWave, waveAttr);
    }
    return success();
  }

  LogicalResult
  matchAndRewrite(airrt::HerdLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto module = op->getParentOfType<ModuleOp>();

    // get the size metadata associated with this herd load
    int64_t size_x = -1;
    int64_t size_y = -1;
    int64_t loc_x = -1;
    int64_t loc_y = -1;
    module.walk([&](airrt::HerdMetadataOp metadata) {
      // return the first match by name
      if (metadata.getSymName() != op.getSymName())
        return WalkResult::advance();
      auto sxAttr = metadata->getAttrOfType<IntegerAttr>("size_x");
      auto syAttr = metadata->getAttrOfType<IntegerAttr>("size_y");
      auto lxAttr = metadata->getAttrOfType<IntegerAttr>("loc_x");
      auto lyAttr = metadata->getAttrOfType<IntegerAttr>("loc_y");
      if (sxAttr && syAttr && lxAttr && lyAttr) {
        size_x = sxAttr.getInt();
        size_y = syAttr.getInt();
        loc_x = lxAttr.getInt();
        loc_y = lyAttr.getInt();
      } else {
        metadata.emitWarning(
            "airrt.herd_metadata missing size_x, size_y, loc_x, or loc_y.");
      }
      return WalkResult::interrupt();
    });
    if (size_x < 0 || size_y < 0 || loc_x < 0 || loc_y < 0) {
      op.emitWarning("airrt.herd_metadata missing or incomplete.");
      return failure();
    }

    // Get the segment_name attribute and look up the device early
    auto segmentName = op->getAttrOfType<StringAttr>("segment_name");
    AIE::DeviceOp device = nullptr;
    if (segmentName) {
      device = getDeviceByName(module, segmentName);
      if (!device) {
        return rewriter.notifyMatchFailure(
            op, "segment_name attribute is set, but no matching AIE device "
                "was found in the module");
      }
    }

    // Fused-launch wave index (if any): propagated onto the emitted RTP writes
    // and set_locks so the per-wave hoist groups this arm by its iteration.
    auto waveAttr = op->getAttr(air::attrs::LaunchWave);

    // Any herd scalar that AIRToAIE routed through the scratchpad has to be
    // in place before a core is let past its herd lock, so the sync goes ahead
    // of the whole arm. One per sequence is enough -- it syncs the table, not
    // an individual parameter -- and AIR's own herd lock is what orders the
    // cores against it, which is why the pass's built-in preamble is off.
    if (!module.getOps<AIEX::ScratchpadParameterOp>().empty()) {
      if (auto seq = op->getParentOfType<AIE::RuntimeSequenceOp>()) {
        // The marker is what --aie-lower-scratchpad-parameters expands into
        // the real preamble, and it must be a *direct* child of the sequence
        // (HasParent), while this pattern may be rewriting several regions
        // deep. Walk out to the ancestor that does sit at sequence level and
        // put the marker in front of it, which keeps it ahead of this herd's
        // set_locks without hoisting it past unrelated work.
        Operation *anchor = op;
        while (anchor && anchor->getParentOp() != seq.getOperation())
          anchor = anchor->getParentOp();
        // Only a marker that is already a *direct* child counts as done:
        // --aie-lower-scratchpad-parameters expands those and ignores any
        // other, so treating a nested one as "already marked" would leave the
        // sequence with no preamble at all.
        bool alreadyMarked = false;
        for (Operation &o : seq.getBody().front())
          if (isa<AIEX::SyncScratchpadParametersFromHostOp>(o)) {
            alreadyMarked = true;
            break;
          }
        if (anchor && !alreadyMarked) {
          OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPoint(anchor);
          AIEX::SyncScratchpadParametersFromHostOp::create(rewriter,
                                                           op.getLoc());
        }
      }
    }

    // for each herd core, emit write_rtp ops for every herd operand
    // followed by a write32 to the herd lock, setting it to 1.
    for (int phys_x = loc_x; phys_x < size_x + loc_x; phys_x++) {
      for (int phys_y = loc_y; phys_y < size_y + loc_y; phys_y++) {

        std::string name = "__air_herd_rtp";
        if (auto n = op->getAttrOfType<IntegerAttr>(air::attrs::HerdRtpIndex))
          name += std::to_string(n.getInt());
        name += "_" + std::to_string(phys_x) + "_" + std::to_string(phys_y);

        // Only generate RTP writes if the RTP buffer was actually created.
        bool rtpBufferExists = false;
        // The device that actually owns this tile's RTP buffer. Without it
        // there is no core to ask which slots AIRToAIE moved to the
        // scratchpad, and every slot would get an RTP write -- including the
        // runtime ones, which is exactly the non-constant write32 a static TXN
        // cannot encode. So the fallback has to resolve the device too, not
        // just answer whether the buffer exists somewhere.
        AIE::DeviceOp owningDevice = device;
        if (device) {
          rtpBufferExists = indexOf(device).buffers.contains(name);
        } else {
          // Fallback for IR without segment_name: search all AIE::DeviceOp's.
          module.walk([&](AIE::DeviceOp d) {
            if (!rtpBufferExists && indexOf(d).buffers.contains(name)) {
              rtpBufferExists = true;
              owningDevice = d;
            }
          });
        }

        xilinx::AIE::CoreOp coreOp =
            owningDevice ? indexOf(owningDevice).cores.lookup({phys_x, phys_y})
                         : xilinx::AIE::CoreOp();

        // A core that reruns its herd tells when it has read its arm through
        // its free lock (see air-to-aie). Wait for that before writing the
        // next arm, and take the lock back for this one.
        if (failed(waitForHerdFree(rewriter, op, device, phys_x, phys_y,
                                   waveAttr)))
          return failure();

        if (rtpBufferExists) {
          unsigned rtp_slot = 0;
          for (int i = 0, e = op.getNumOperands(); i < e; i++) {
            Value oper = adaptor.getOperands()[i];
            if (!llvm::isa<IntegerType, IndexType, FloatType>(oper.getType()))
              continue;

            // The core loads this slot unconditionally, so a slot left
            // unwritten is a read of stale memory -- not a value that merely
            // defaults. A runtime operand therefore has to be written too: it
            // is how a core's trip count can follow a dispatch-time context
            // length, and how that count stays equal to the shim's push count.
            Value vVal;
            if (isa<IntegerType, IndexType>(oper.getType())) {
              auto i32Ty = rewriter.getI32Type();
              if (auto constOp = dyn_cast_if_present<arith::ConstantOp>(
                      oper.getDefiningOp())) {
                vVal = arith::ConstantOp::create(
                    rewriter, op.getLoc(), i32Ty,
                    rewriter.getI32IntegerAttr(
                        cast<IntegerAttr>(constOp.getValue()).getInt()));
              } else if (isa<IndexType>(oper.getType())) {
                vVal = arith::IndexCastOp::create(rewriter, op.getLoc(), i32Ty,
                                                  oper);
              } else if (oper.getType() == i32Ty) {
                vVal = oper;
              } else if (oper.getType().getIntOrFloatBitWidth() > 32) {
                vVal =
                    arith::TruncIOp::create(rewriter, op.getLoc(), i32Ty, oper);
              } else {
                vVal =
                    arith::ExtUIOp::create(rewriter, op.getLoc(), i32Ty, oper);
              }
            }
            // A float RTP is written as its bit pattern, which is how the
            // core reads it: an f32 fills the slot, a 16-bit float its low
            // half.
            if (auto fty = dyn_cast<FloatType>(oper.getType())) {
              auto i32Ty = rewriter.getI32Type();
              unsigned w = fty.getWidth();
              if (auto constOp = dyn_cast_if_present<arith::ConstantOp>(
                      oper.getDefiningOp())) {
                APInt bits = cast<FloatAttr>(constOp.getValue())
                                 .getValue()
                                 .bitcastToAPInt()
                                 .zextOrTrunc(32);
                vVal = arith::ConstantOp::create(
                    rewriter, op.getLoc(), i32Ty,
                    rewriter.getI32IntegerAttr(bits.getZExtValue()));
              } else if (w == 32) {
                vVal = arith::BitcastOp::create(rewriter, op.getLoc(), i32Ty,
                                                oper);
              } else if (w == 16) {
                Value b16 = arith::BitcastOp::create(
                    rewriter, op.getLoc(), rewriter.getI16Type(), oper);
                vVal =
                    arith::ExtUIOp::create(rewriter, op.getLoc(), i32Ty, b16);
              }
            }
            // AIRToAIE routes a herd's *runtime* scalars through the
            // scratchpad instead of this buffer, so that the value never has
            // to be encoded into a static instruction stream (see "Runtime
            // herd parameters via the scratchpad" there). It records the
            // slot's parameter on the herd (air.herd_params) and declares it
            // at module scope; the host writes that parameter per dispatch and
            // the core reads it directly, so there is nothing to write here.
            // The record is the contract between the two passes: re-deciding
            // "is this constant?" here could disagree with AIRToAIE after
            // canonicalization.
            if (isScratchpadParameterSlot(module, coreOp, op, rtp_slot)) {
              // Which sequence argument the host writes it from, for hosts
              // that cannot tell by its name.
              int64_t scale, addend;
              std::string pname = scratchpadParameterName(coreOp, op, rtp_slot);
              auto decl =
                  module.lookupSymbol<xilinx::AIEX::ScratchpadParameterOp>(
                      pname);
              // A slot AIRToAIE recorded (air.herd_params) reads the
              // argument itself: its core recomputes the operand from it
              // (air::getScalarSourceArg there).
              BlockArgument arg;
              if (op->hasAttr(xilinx::air::attrs::HerdParams)) {
                arg = xilinx::air::getScalarSourceArg(oper);
                scale = 1;
                addend = 0;
                // The cores recompute the operand from one argument; a
                // sequence passing something else (a constant, say) has no
                // argument to write the parameter from.
                if (!arg)
                  return op->emitOpError("slot ")
                         << rtp_slot << " is read from scratchpad parameter "
                         << pname
                         << ", but this sequence passes it a value not "
                            "computed from one of its arguments";
              } else {
                arg = affineInSequenceArg(oper, scale, addend);
              }
              if (arg) {
                auto src = rewriter.getDenseI64ArrayAttr(
                    {arg.getArgNumber(), scale, addend});
                // Several runtime sequences of one device may read it; the
                // host writes it from one argument in each.
                auto prev =
                    decl->getAttrOfType<DenseI64ArrayAttr>("air.source");
                if (prev && prev != src)
                  return op->emitOpError("scratchpad parameter ")
                         << pname << " is read from argument " << prev[0]
                         << " by another runtime sequence and from argument "
                         << arg.getArgNumber() << " by this one";
                decl->setAttr("air.source", src);
              }
              rtp_slot++;
              continue;
            }
            if (vVal) {
              auto rtpOp = AIEX::NpuWriteRTPOp::create(rewriter, op.getLoc(),
                                                       name, rtp_slot, vVal);
              if (waveAttr)
                rtpOp->setAttr(air::attrs::LaunchWave, waveAttr);
            }
            rtp_slot++;
          }
        }
        // FIXME: this should depend on the metadata to enable and to get the id
        if (!op.getNumOperands())
          continue;

        std::string lock_name = "__air_herd_lock_" + std::to_string(phys_x) +
                                "_" + std::to_string(phys_y);

        // Find the corresponding device using the segment_name attribute
        auto segmentName = op->getAttrOfType<StringAttr>("segment_name");
        if (!segmentName)
          continue;

        auto device = getDeviceByName(module, segmentName);
        if (!device)
          continue;

        auto lockOp = air::lookupBySymName<AIE::LockOp>(device, lock_name);
        if (!lockOp)
          continue;

        Value one = arith::ConstantIntOp::create(rewriter, op.getLoc(),
                                                 rewriter.getI32Type(), 1);
        auto setLockOp = AIEX::SetLockOp::create(rewriter, op.getLoc(),
                                                 lockOp.getResult(), one);
        if (waveAttr)
          setLockOp->setAttr(air::attrs::LaunchWave, waveAttr);
      }
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct SegmentLoadToNpuPattern
    : public OpConversionPattern<airrt::SegmentLoadOp> {
  using OpConversionPattern<airrt::SegmentLoadOp>::OpConversionPattern;

  SegmentLoadToNpuPattern(MLIRContext *context, PatternBenefit benefit = 1)
      : OpConversionPattern<airrt::SegmentLoadOp>(context, benefit) {}

  LogicalResult
  matchAndRewrite(airrt::SegmentLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.eraseOp(op);
    return success();
  }
};

struct ModuleMetadataToNpuPattern
    : public OpConversionPattern<airrt::ModuleMetadataOp> {
  using OpConversionPattern<airrt::ModuleMetadataOp>::OpConversionPattern;

  ModuleMetadataToNpuPattern(MLIRContext *context, PatternBenefit benefit = 1)
      : OpConversionPattern<airrt::ModuleMetadataOp>(context, benefit) {}

  LogicalResult
  matchAndRewrite(airrt::ModuleMetadataOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.eraseOp(op);
    return success();
  }
};

class L1AffineStoreOpConversion
    : public OpConversionPattern<affine::AffineStoreOp> {
public:
  using OpConversionPattern<affine::AffineStoreOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(affine::AffineStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto memrefTy = llvm::cast<BaseMemRefType>(op.getMemref().getType());
    if (!xilinx::air::isL1(memrefTy))
      return failure();

    rewriter.eraseOp(op);
    return success();
  }
};

class L1MemRefStoreOpConversion : public OpConversionPattern<memref::StoreOp> {
public:
  using OpConversionPattern<memref::StoreOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto memrefTy = llvm::cast<BaseMemRefType>(op.getMemref().getType());
    if (!xilinx::air::isL1(memrefTy))
      return failure();

    rewriter.eraseOp(op);
    return success();
  }
};

class AIRRtAllocOpConversion : public OpConversionPattern<airrt::AllocOp> {
public:
  using OpConversionPattern<airrt::AllocOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(airrt::AllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    rewriter.eraseOp(op);
    return success();
  }
};

class AIRRtDeallocOpConversion : public OpConversionPattern<airrt::DeallocOp> {
public:
  using OpConversionPattern<airrt::DeallocOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(airrt::DeallocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    rewriter.eraseOp(op);
    return success();
  }
};

// Whether shim channel `metadata` of `device` moves data to the host.
static bool isDeviceToHostShimChannel(AIE::DeviceOp device,
                                      StringRef metadata) {
  if (auto alloc = AIE::ShimDMAAllocationOp::getForSymbol(device, metadata))
    return alloc.getChannelDir() == AIE::DMAChannelDir::S2MM;
  // An objectfifo whose consumer is a shim tile.
  if (auto objFifo = device.lookupSymbol<AIE::ObjectFifoCreateOp>(metadata))
    for (auto consumerTile : objFifo.getConsumerTiles())
      if (isShimTileValue(consumerTile))
        return true;
  return false;
}

// A wait_all on shim transfers becomes, at its position, an await of each
// device-to-host task it names (wait for completion, free the BD) and a free
// of each host-to-device one (no wait). A paced host-to-device task is
// awaited by synthesizeDoubleBufferedAwaits instead. Operands that are not
// transfers -- other wait_alls -- lower to nothing.
class AIRRtWaitAllOpConversion : public OpConversionPattern<airrt::WaitAllOp> {
public:
  using OpConversionPattern<airrt::WaitAllOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(airrt::WaitAllOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto device = op->getParentOfType<AIE::DeviceOp>();
    if (!device) {
      rewriter.eraseOp(op);
      return success();
    }
    auto channelOf = [](AIEX::DMAConfigureTaskForOp task) {
      return task.getAlloc().getLeafReference().getValue();
    };
    // A channel retires its tasks in the order they were issued, so the
    // tasks named on one channel are released in that order.
    SmallVector<AIEX::DMAConfigureTaskForOp> named;
    llvm::MapVector<StringRef, SmallVector<AIEX::DMAConfigureTaskForOp>>
        inIssueOrder;
    for (Value v : adaptor.getOperands())
      if (auto task = v.getDefiningOp<AIEX::DMAConfigureTaskForOp>()) {
        named.push_back(task);
        inIssueOrder[channelOf(task)].push_back(task);
      }
    for (auto &[channel, tasks] : inIssueOrder)
      if (llvm::all_equal(llvm::map_range(
              tasks, [](Operation *t) { return t->getBlock(); })))
        llvm::sort(tasks, [](Operation *a, Operation *b) {
          return a->isBeforeInBlock(b);
        });
    llvm::StringMap<unsigned> next;
    for (auto namedTask : named) {
      StringRef channel = channelOf(namedTask);
      auto task = inIssueOrder[channel][next[channel]++];
      if (task->hasAttr("air.device_issue_lock"))
        continue;
      if (isDeviceToHostShimChannel(device, channel))
        AIEX::DMAAwaitTaskOp::create(rewriter, op.getLoc(), task.getResult());
      else if (!task->hasAttr(air::attrs::PreserveShimDmaOrder))
        AIEX::DMAFreeTaskOp::create(rewriter, op.getLoc(), task.getResult());
    }
    rewriter.eraseOp(op);
    return success();
  }
};

// Convert FuncOp control function into aiex.runtime_sequence op.
// Functions are converted if they are not external, are inside an aie.device
// and contain aiex.npu.* ops, aiex.dma_* ops, or airrt.dma_memcpy_nd ops
class ControlFuncConversion : public OpConversionPattern<func::FuncOp> {
public:
  using OpConversionPattern<func::FuncOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    if (op.isExternal())
      return failure();

    auto device = op->getParentOfType<AIE::DeviceOp>();
    if (!device)
      return failure();

    bool contains_relevant_ops = false;
    op.walk([&](Operation *o) {
      if (o->getName().getStringRef().starts_with("aiex.npu.") ||
          o->getName().getStringRef().starts_with("aiex.dma_") ||
          isa<airrt::DmaMemcpyNdOp>(o))
        contains_relevant_ops = true;
    });
    if (!contains_relevant_ops)
      return failure();

    auto seq = AIE::RuntimeSequenceOp::create(
        rewriter, op->getLoc(), op.getSymNameAttr(),
        /*emit_parameter_sync_preamble=*/nullptr, /*trace_buffer=*/nullptr,
        /*trace_slices=*/nullptr, /*scratchpad_parameters=*/nullptr);
    seq.getBody().push_back(new Block);

    // Add and remap the arguments
    IRMapping mapper;
    for (int i = 0, e = op.getNumArguments(); i < e; i++) {
      auto a = op.getBody().getArgument(i);
      seq.getBody().addArgument(a.getType(), a.getLoc());
      mapper.map(a, seq.getBody().getArgument(i));
    }

    // Clone the body of the function into the sequence, skipping the return op.
    rewriter.setInsertionPointToStart(&seq.getBody().front());
    for (auto &o : op.getBody().front().getOperations())
      if (!isa<func::ReturnOp>(o))
        rewriter.clone(o, mapper);

    rewriter.eraseOp(op);
    return success();
  }
};

// This is a hack due to the short-term limited support with lowering host code.
// This should be removed in the future.
class HostMemRefCopyOpConversion : public OpConversionPattern<memref::CopyOp> {
public:
  using OpConversionPattern<memref::CopyOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::CopyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    llvm::SmallSet<Operation *, 1> erased;
    if (auto alloc = op.getSource().getDefiningOp()) {
      op.getSource().replaceAllUsesWith(op.getTarget());
      erased.insert(alloc);
    } else if (auto alloc = op.getTarget().getDefiningOp()) {
      op.getTarget().replaceAllUsesWith(op.getSource());
      erased.insert(alloc);
    }
    for (auto o : erased)
      rewriter.eraseOp(o);
    rewriter.eraseOp(op);
    return success();
  }
};

AIE::DeviceOp getDeviceForSegmentLoad(Operation *s) {
  auto module = s->getParentOfType<ModuleOp>();

  // Use the airrt metadata to lookup the segment associated with each head
  // or segment load operation.
  if (auto segmentName =
          s->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName())) {
    return getDeviceByName(module, segmentName);
  }
  return nullptr;
}

// Represents a launch region identified by its affine.for boundary
struct LaunchRegion {
  affine::AffineForOp boundaryOp; // The affine.for %arg = 0 to 1 loop
  StringRef deviceName;           // Name of the target aie.device
  AIE::DeviceOp device;           // The target device op
};

// Check if an affine.for loop is a launch boundary.
// Launch boundaries are affine.for %arg = 0 to 1 loops with the
// "affine_opt_label" attribute.
bool isLaunchBoundaryLoop(affine::AffineForOp forOp) {
  // Check for affine_opt_label attribute (marks original air.launch boundary)
  if (!forOp->hasAttr("affine_opt_label"))
    return false;

  // Check bounds: 0 to 1
  if (!forOp.hasConstantLowerBound() || !forOp.hasConstantUpperBound())
    return false;
  if (forOp.getConstantLowerBound() != 0 || forOp.getConstantUpperBound() != 1)
    return false;

  return true;
}

// Identify launch regions within a function.
// Launch regions are delimited by affine.for %arg = 0 to 1 loops
// with "affine_opt_label" attribute, and contain airrt.segment_load
// or airrt.herd_load operations that link to device ops.
SmallVector<LaunchRegion> identifyLaunchRegions(func::FuncOp funcOp,
                                                ModuleOp module) {
  SmallVector<LaunchRegion> regions;

  funcOp.walk([&](affine::AffineForOp forOp) {
    // Check if this is a launch boundary
    if (!isLaunchBoundaryLoop(forOp))
      return;

    // Look for airrt.segment_load or airrt.herd_load inside this loop
    forOp.walk([&](Operation *op) {
      StringRef deviceName;
      if (auto segLoad = dyn_cast<airrt::SegmentLoadOp>(op))
        deviceName = segLoad.getSymName();
      else if (auto herdLoad = dyn_cast<airrt::HerdLoadOp>(op))
        deviceName = herdLoad.getSymName();
      else
        return;
      AIE::DeviceOp device = getDeviceByName(module, deviceName);
      if (device) {
        regions.push_back({forOp, deviceName, device});
      }
    });
  });

  return regions;
}

// Collect operations that should be part of the function "prologue" -
// operations that are used by multiple launch regions and should be
// cloned to each device's function.
SmallVector<Operation *>
collectPrologueOps(func::FuncOp funcOp, SmallVector<LaunchRegion> &regions) {
  SmallVector<Operation *> prologueOps;
  DenseSet<Operation *> launchOps;

  // Collect all operations that are inside launch regions
  for (auto &region : regions) {
    region.boundaryOp->walk([&](Operation *op) { launchOps.insert(op); });
  }

  // Prologue ops are those in the function body but not inside any launch
  // region
  for (auto &op : funcOp.getBody().front().getOperations()) {
    if (!launchOps.contains(&op) && !isa<func::ReturnOp>(&op)) {
      prologueOps.push_back(&op);
    }
  }

  return prologueOps;
}

// Structure representing a device and its sequence that needs a main wrapper.
struct DeviceSequenceInfo {
  // Name of the target device for which the sequence is generated.
  std::string deviceName;
  // Name of the sequence associated with this device.
  std::string sequenceName;
  // Types of the arguments passed to the sequence. This must be kept in
  // lockstep with `argLocs` such that `argTypes[i]` has source location
  // information stored in `argLocs[i]`.
  SmallVector<Type> argTypes;
  // Source locations corresponding to each entry in `argTypes`. This vector
  // must always be the same size as `argTypes`, and both arrays are indexed
  // in parallel.
  SmallVector<Location> argLocs;
};

// Structure to track pending main device creation
struct PendingMainDevice {
  LocationAttr loc;
  AIE::AIEDevice deviceType;
  std::string mainSeqName;
  // deviceNames and sequenceNames are parallel arrays:
  //   - they must have the same length
  //   - deviceNames[i] corresponds to sequenceNames[i]
  SmallVector<std::string> deviceNames;
  SmallVector<std::string> sequenceNames;
};

// In an ELF of several funcs, each device can stay configured across the
// dispatches that run on it: several funcs may drive one device (one runtime
// sequence each on a shared configuration, see moveFuncOpToEndOfDeviceOp),
// and a host alternating between devices switches instead of configuring each
// dispatch. For each device the main device gets:
//   cfg_<device>  configure the device and keep the configuration
//   td_<device>   tear the kept configuration down
//   run_<seq>     beside each of the device's main sequences <seq>: run it on
//                 the kept configuration
// A host running the device's funcs back to back then configures it once, and
// switches to another device of the ELF with td_ of the one and cfg_ of the
// other. Only main sequences consisting of a single configure take part.
void xilinx::airrt::addResidentSequences(ModuleOp module) {
  AIE::DeviceOp mainDevice;
  for (auto d : module.getOps<AIE::DeviceOp>())
    if (d.getSymName() == "main")
      mainDevice = d;
  if (!mainDevice)
    return;
  llvm::MapVector<StringRef, SmallVector<AIE::RuntimeSequenceOp>> byDevice;
  for (auto seq : mainDevice.getOps<AIE::RuntimeSequenceOp>()) {
    Block &body = seq.getBody().front();
    if (!llvm::hasSingleElement(body))
      continue;
    if (auto configure = dyn_cast<AIEX::ConfigureOp>(body.front()))
      byDevice[configure.getSymbol()].push_back(seq);
  }
  MLIRContext *ctx = module.getContext();
  OpBuilder b(ctx);
  b.setInsertionPoint(mainDevice.getBody()->getTerminator());
  auto rename = [&](AIE::RuntimeSequenceOp seq, const Twine &name) {
    seq.setSymNameAttr(StringAttr::get(ctx, name));
  };
  auto configureOf = [](AIE::RuntimeSequenceOp seq) {
    return cast<AIEX::ConfigureOp>(seq.getBody().front().front());
  };
  // (an ELF of one func keeps its plain sequence)
  size_t total = 0;
  for (auto &entry : byDevice)
    total += entry.second.size();
  if (total < 2)
    return;
  for (auto &[device, seqs] : byDevice) {
    // The configuration alone, with the first sequence's arguments (the host
    // binds its buffers; it moves no data).
    auto cfg = cast<AIE::RuntimeSequenceOp>(b.clone(*seqs.front()));
    rename(cfg, "cfg_" + device);
    AIEX::ConfigureOp keep = configureOf(cfg);
    for (Operation &op : llvm::make_early_inc_range(keep.getBody().front()))
      op.erase();
    keep.setKeep(true);
    auto td = AIE::RuntimeSequenceOp::create(
        b, keep.getLoc(), StringAttr::get(ctx, "td_" + device),
        /*emit_parameter_sync_preamble=*/nullptr, /*trace_buffer=*/nullptr,
        /*trace_slices=*/nullptr, /*scratchpad_parameters=*/nullptr);
    td.getBody().push_back(new Block);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&td.getBody().front());
      AIEX::NpuWriteTeardownOp::create(b, keep.getLoc(),
                                       FlatSymbolRefAttr::get(ctx, device),
                                       UnitAttr::get(ctx));
    }
    for (AIE::RuntimeSequenceOp seq : seqs) {
      auto run = cast<AIE::RuntimeSequenceOp>(b.clone(*seq));
      rename(run, "run_" + seq.getSymName());
      configureOf(run).setResident(true);
    }
  }
}

// Helper to create a main device with orchestration runtime_sequence.
// This is used both for multi-device func lowering and for wrapping
// existing aie.device ops with runtime_sequence when emit-main-device is set.
AIE::DeviceOp createMainDeviceWrapper(
    ModuleOp module, Location loc, AIE::AIEDevice deviceType,
    StringRef mainSeqName,
    const SmallVector<DeviceSequenceInfo> &deviceSequences) {

  OpBuilder builder(module.getContext());

  // The main device of an earlier func takes this one's runtime_sequence too:
  // the ELF has one main device, with a sequence per func.
  AIE::DeviceOp mainDevice = nullptr;
  for (auto d : module.getOps<AIE::DeviceOp>())
    if (d.getSymName() == "main")
      mainDevice = d;
  bool created = !mainDevice;
  Block *mainDeviceBody = nullptr;
  if (created) {
    builder.setInsertionPointToEnd(module.getBody());
    mainDevice = AIE::DeviceOp::create(builder, loc, deviceType, "main",
                                       /*overlay=*/FlatSymbolRefAttr());
    mainDeviceBody = new Block;
    mainDevice.getRegion().push_back(mainDeviceBody);
    builder.setInsertionPointToStart(mainDeviceBody);
  } else {
    mainDeviceBody = &mainDevice.getRegion().front();
    builder.setInsertionPoint(mainDeviceBody->getTerminator());
  }

  // Create runtime_sequence inside main device
  auto mainSeq = AIE::RuntimeSequenceOp::create(
      builder, loc, builder.getStringAttr(mainSeqName.str()),
      /*emit_parameter_sync_preamble=*/nullptr, /*trace_buffer=*/nullptr,
      /*trace_slices=*/nullptr, /*scratchpad_parameters=*/nullptr);
  mainSeq.getBody().push_back(new Block);

  // Add arguments to runtime_sequence based on first device's signature
  // (all devices should have the same signature)
  if (!deviceSequences.empty()) {
    if (deviceSequences[0].argTypes.size() != deviceSequences[0].argLocs.size())
      llvm::reportFatalInternalError(
          "runtime sequence argument types and locations differ in number");
    for (unsigned i = 0; i < deviceSequences[0].argTypes.size(); ++i) {
      mainSeq.getBody().addArgument(deviceSequences[0].argTypes[i],
                                    deviceSequences[0].argLocs[i]);
    }
  }

  builder.setInsertionPointToStart(&mainSeq.getBody().front());

  // Generate aiex.configure and aiex.run for each device in order
  for (const auto &devInfo : deviceSequences) {
    StringRef deviceName = devInfo.deviceName;

    // Create aiex.configure @device_name { ... }
    auto configureOp = AIEX::ConfigureOp::create(
        builder, loc, FlatSymbolRefAttr::get(builder.getContext(), deviceName),
        AIEX::ExpandModeAttr());
    configureOp.getBody().push_back(new Block);
    builder.setInsertionPointToStart(&configureOp.getBody().front());

    // Create aiex.run @sequence_name (args)
    SmallVector<Value> args;
    for (unsigned i = 0; i < mainSeq.getBody().getNumArguments(); ++i) {
      args.push_back(mainSeq.getBody().getArgument(i));
    }
    AIEX::RunOp::create(
        builder, loc,
        FlatSymbolRefAttr::get(builder.getContext(), devInfo.sequenceName),
        args);

    // Move insertion point after configure op
    builder.setInsertionPointAfter(configureOp);
  }

  // Add aie.end terminator to a new main device's body
  if (created) {
    builder.setInsertionPointToEnd(mainDeviceBody);
    AIE::EndOp::create(builder, loc);
  }

  return mainDevice;
}

// Largest divisor of `n` that is at most `limit` (0 if none, i.e. limit < 1).
static int64_t largestDivisorUpTo(int64_t n, int64_t limit) {
  for (int64_t d = std::min(n, limit); d >= 1; d--)
    if (n % d == 0)
      return d;
  return 0;
}

// Re-partition the outermost run of dims so that fewer shim BDs get unrolled
// out of it.
//
// tileIllegalWrapDim splits an over-long dim into exactly two factors, then
// hands everything past what one BD holds to the affine.for unroller, which
// costs one shim BD per iteration. Splitting a single dim can leave a partition
// that is legal but needlessly fine-grained, because it never reconsiders the
// dims NEXT to the one it split. gelu_and_mul at 4096x10240 (Gemma-3-4B's GeGLU
// at padded prefill 4096) is the case that motivated this: the airrt descriptor
// [512, 2, 8, 640] x [81920, 40960, 640, 1] becomes [16, 32, 2, 8, 640], i.e.
// sixteen BDs each covering only 32*2 = 64 of a 1024-step outer walk. Sixteen
// is a shim tile's entire budget, so the design fails to compile.
//
// Adjacent dims where strides[j] == strides[j+1] * wraps[j+1] describe ONE
// logical extent walked at the run's innermost stride, so the run can be
// re-partitioned freely without changing which addresses are touched. Picking
// the pair that MAXIMIZES the per-BD volume -- subject to the position-0 wrap
// bound, the position-1 wrap bound, and the stride ceiling on the dim built out
// of it -- turns the example into [2, 32, 16, 8, 640]: the same transfer in two
// BDs instead of sixteen.
//
// Only ever applied when the list is already over the BD's dims (so BDs were
// going to be unrolled regardless) and only when it strictly reduces the unroll
// count without lengthening the list, so it cannot make a working design worse.
static void minimizeUnrolledBdCount(SmallVector<OpFoldResult> &offsets,
                                    SmallVector<OpFoldResult> &wraps,
                                    SmallVector<OpFoldResult> &strides,
                                    OpBuilder &builder,
                                    const air::DmaBdLimits &limits) {
  const size_t dimCount = limits.listDims();
  if (wraps.size() <= dimCount)
    return;
  SmallVector<int64_t> w, s;
  for (auto [wrap, stride] : llvm::zip_equal(wraps, strides)) {
    auto cw = getConstantIntValue(wrap);
    auto cs = getConstantIntValue(stride);
    if (!cw || !cs)
      return;
    w.push_back(*cw);
    s.push_back(*cs);
  }
  // Maximal run of mergeable dims starting at the outermost.
  unsigned runEnd = 0;
  while (runEnd + 1 < w.size() && s[runEnd] == s[runEnd + 1] * w[runEnd + 1])
    runEnd++;
  unsigned runLen = runEnd + 1;
  if (runLen < 2)
    return;
  // Every dim the run swallows must sit at a known offset 0; re-partitioning
  // one that does not would move the base address. Offsets past the run are
  // carried over untouched and so may be anything.
  for (unsigned j = 0; j <= runEnd; j++) {
    auto off = getConstantIntValue(offsets[j]);
    if (!off || *off != 0)
      return;
  }

  int64_t runStride = s[runEnd];
  // A run reaching the contiguous innermost dim would need the shim's inner
  // element-alignment rule applied to the re-split; leave those alone.
  if (runStride <= 1)
    return;
  int64_t runExtent = 1;
  for (unsigned j = 0; j <= runEnd; j++)
    runExtent *= w[j];

  // wraps[0] of the emitted BD must fit the position-0 bound; the dim built on
  // top of the innermost factor must keep its stride under the ceiling.
  const int64_t maxOuter = limits.maxWrapAt(0);
  const int64_t maxInner =
      std::min<int64_t>(limits.maxWrapAt(1), limits.maxStride / runStride);
  int64_t bestOuter = 0, bestInner = 0, bestVolume = 0;
  for (int64_t inner = std::min(runExtent, maxInner); inner >= 1; inner--) {
    if (inner * maxOuter <= bestVolume)
      break; // cannot beat the incumbent from here down
    if (runExtent % inner)
      continue;
    int64_t outer = largestDivisorUpTo(runExtent / inner, maxOuter);
    if (outer * inner > bestVolume) {
      bestVolume = outer * inner;
      bestOuter = outer;
      bestInner = inner;
    }
  }
  if (!bestVolume)
    return;

  int64_t unrollCount = runExtent / bestVolume;

  // Candidate leading dims: the unroll counter (dropped when it is 1) plus the
  // pair, followed by whatever the run did not cover.
  SmallVector<int64_t> newW, newS;
  if (unrollCount > 1) {
    newW.push_back(unrollCount);
    newS.push_back(runStride * bestVolume);
  }
  newW.push_back(bestOuter);
  newS.push_back(runStride * bestInner);
  newW.push_back(bestInner);
  newS.push_back(runStride);
  for (unsigned j = runLen; j < w.size(); j++) {
    newW.push_back(w[j]);
    newS.push_back(s[j]);
  }
  // The airrt op holds exactly dimCount dims, and a run merged into a single
  // BD can leave fewer; fill the front with unit dims.
  while (newW.size() < dimCount) {
    newW.insert(newW.begin(), 1);
    newS.insert(newS.begin(), 0);
  }

  // Validate the descriptor the unroller will actually emit. It peels leading
  // dims until dimCount remain, so the positional wrap bounds and the
  // stride ceiling apply to the TAIL of the list -- the dim that ends up at BD
  // position 0 is not necessarily the outer factor chosen above (with an unroll
  // count of 1 the pair shifts left by one and the inner factor lands there).
  auto bdStartOf = [&](size_t n) -> unsigned {
    return n > dimCount ? n - dimCount : 0;
  };
  auto bdCount = [&](ArrayRef<int64_t> ws) {
    int64_t bds = 1;
    for (unsigned j = 0, e = bdStartOf(ws.size()); j < e; j++)
      bds *= ws[j];
    return bds;
  };
  auto isLegalBd = [&](ArrayRef<int64_t> ws, ArrayRef<int64_t> ss) {
    unsigned bdStart = bdStartOf(ws.size());
    for (unsigned j = bdStart; j < ws.size(); j++)
      if (ws[j] > limits.maxWrapAt(j - bdStart) || !limits.strideFits(ss[j]))
        return false;
    return true;
  };
  if (!isLegalBd(newW, newS))
    return; // candidate is not a legal descriptor
  if (bdCount(newW) >= bdCount(w))
    return; // no improvement over what the split already produced

  // The run's own dims were all at offset 0 (checked above); the dims past it
  // keep the offsets they had.
  SmallVector<OpFoldResult> tailOffsets(offsets.begin() + runLen,
                                        offsets.end());
  unsigned newLeading = newW.size() - (w.size() - runLen);
  wraps.clear();
  strides.clear();
  offsets.clear();
  for (unsigned j = 0; j < newW.size(); j++) {
    wraps.push_back(builder.getI64IntegerAttr(newW[j]));
    strides.push_back(builder.getI64IntegerAttr(newS[j]));
    offsets.push_back(j < newLeading ? builder.getI64IntegerAttr(0)
                                     : tailOffsets[j - newLeading]);
  }
}

bool violatesAIE2WrapLimit(airrt::DmaMemcpyNdOp dma) {
  // Linear shim BDs (contiguous row-major + optional outer dummies/repeat)
  // use the wide buffer_length register and bypass the per-dim 10-bit limit.
  SmallVector<OpFoldResult> wrap_list = dma.getMixedLengths();
  SmallVector<OpFoldResult> stride_list = dma.getMixedStrides();
  if (air::isContiguousRowMajorOrRepeated(wrap_list, stride_list))
    return false;
  // A run-time size makes a linear BD too (its iteration may step it), which
  // the DMA lowering checks itself.
  if (llvm::any_of(wrap_list,
                   [](OpFoldResult w) { return !getConstantIntValue(w); }))
    return false;
  air::DmaBdLimits limits = air::getDmaBdLimits(dma, air::MemorySpace::L3);
  for (unsigned i = 0; i < wrap_list.size(); i++) {
    if (auto const_val = getConstantIntValue(wrap_list[i])) {
      // Wrap over the limit for its position.
      if (*const_val > limits.maxWrapAt(i))
        return true;
    }
  }
  return false;
}

// Make the wait_alls that name `transfer` name the `pieces` it was split into
// instead. Its event is used only by wait_alls: this pass drops the events
// carried through region results and loop arguments before splitting.
static void replaceTransferEvent(airrt::DmaMemcpyNdOp transfer,
                                 ArrayRef<airrt::DmaMemcpyNdOp> pieces) {
  if (!transfer->getNumResults())
    return;
  Value event = transfer->getResult(0);
  SmallVector<Operation *> users(event.getUsers());
  for (Operation *user : users) {
    if (!isa<airrt::WaitAllOp>(user))
      llvm::reportFatalInternalError(
          "split transfer's event used by something other than wait_all");
    SmallVector<Value> operands;
    for (Value v : user->getOperands()) {
      if (v != event) {
        operands.push_back(v);
        continue;
      }
      for (auto piece : pieces)
        operands.push_back(piece->getResult(0));
    }
    user->setOperands(operands);
  }
}

LogicalResult tileIllegalWrapDim(airrt::DmaMemcpyNdOp memcpy_op) {
  auto loc = memcpy_op->getLoc();
  auto ctx = memcpy_op->getContext();
  SmallVector<OpFoldResult> offsets = memcpy_op.getMixedOffsets();
  SmallVector<OpFoldResult> wraps = memcpy_op.getMixedLengths();
  SmallVector<OpFoldResult> strides = memcpy_op.getMixedStrides();
  OpBuilder builder(memcpy_op);

  auto memrefTy =
      llvm::dyn_cast<BaseMemRefType>(memcpy_op.getMemref().getType());
  int innerAlignment =
      memrefTy ? air::getDmaInnerElementAlignment(memrefTy, memcpy_op) : 1;
  air::DmaBdLimits limits =
      air::getDmaBdLimits(memcpy_op, air::MemorySpace::L3);

  // Tiling needs every size; a runtime one is only taken as the length of a
  // linear run (isContiguousRowMajorOrRepeated), which is never tiled.
  if (llvm::any_of(wraps,
                   [](OpFoldResult w) { return !getConstantIntValue(w); }))
    return memcpy_op.emitOpError(
        "runtime-valued DMA size requires a contiguous transfer or a zero "
        "outer stride");

  for (int i = wraps.size() - 1; i >= 0; i--) {
    auto const_wrap = *getConstantIntValue(wraps[i]);
    auto const_stride = *getConstantIntValue(strides[i]);
    if (const_wrap > limits.maxWrapAt(i)) {
      // Found dimension with illegal wrap. Prefers smaller outer wrap as
      // long as stride fits. For stride==1, force the inner wrap to a
      // multiple of innerAlignment elements so its byte size stays aligned
      // to the shim address granularity (otherwise aie.dma_bd rejects it).
      int alignment = (const_stride == 1) ? innerAlignment : 1;
      int a_wrap = air::findLargestAlignedFactor(
          const_wrap, limits.maxWrapAt(i), alignment);
      if (a_wrap == 0) {
        return memcpy_op.emitOpError()
               << "cannot tile dim " << i << " of size " << const_wrap
               << " into shim-legal chunks: no factor in [" << alignment << ", "
               << limits.maxWrapAt(i) << "] is a multiple of " << alignment
               << " elements. Reshape the transfer or pad the inner dimension.";
      }
      // A factor of 1 splits nothing, and the dim would be revisited forever.
      if (a_wrap == 1)
        return memcpy_op.emitOpError()
               << "cannot tile dim " << i << " of size " << const_wrap
               << " into shim-legal chunks: it has no factor in [2, "
               << limits.maxWrapAt(i) << "]. Pad it to a size that has one.";
      int b_wrap = llvm::divideCeilSigned(const_wrap, a_wrap);
      int new_a_stride = const_stride * a_wrap;
      auto volume = air::getTensorVolume(
          llvm::cast<BaseMemRefType>(memcpy_op.getMemref().getType()));
      if (volume != 1)
        new_a_stride %=
            volume; // Avoids striding out of memory size, if memref is ranked
      int inner_wrap =
          (!limits.strideFits(new_a_stride) && i != 0) ? (b_wrap) : (a_wrap);
      int outer_wrap =
          (!limits.strideFits(new_a_stride) && i != 0) ? (a_wrap) : (b_wrap);
      wraps[i] = builder.getI64IntegerAttr(inner_wrap);
      wraps.insert(wraps.begin() + i, builder.getI64IntegerAttr(outer_wrap));
      auto new_const_stride = const_stride * inner_wrap;
      if (volume != 1)
        new_const_stride %=
            volume; // Avoids striding out of memory size, if memref is ranked
      strides.insert(strides.begin() + i,
                     builder.getI64IntegerAttr(new_const_stride));
      offsets.insert(offsets.begin() + i, builder.getI64IntegerAttr(0));
      // Attempt to find one dummy dimension in the wrap-and-stride list and
      // erase.
      auto offsetWrapZip = llvm::zip_equal(offsets, wraps);
      auto it = llvm::find_if(
          offsetWrapZip, [](std::tuple<OpFoldResult, OpFoldResult> entry) {
            auto off = getConstantIntValue(std::get<0>(entry));
            auto siz = getConstantIntValue(std::get<1>(entry));
            return off && siz && *off == 0 && *siz == 1;
          });
      if (it != offsetWrapZip.end()) {
        offsets.erase(offsets.begin() +
                      std::distance(offsetWrapZip.begin(), it));
        wraps.erase(wraps.begin() + std::distance(offsetWrapZip.begin(), it));
        strides.erase(strides.begin() +
                      std::distance(offsetWrapZip.begin(), it));
      }
      i++;
    }
  }

  // The split above factors one dim at a time, which can leave more BDs to
  // unroll below than the shim's descriptor limits actually require.
  minimizeUnrolledBdCount(offsets, wraps, strides, builder, limits);

  // Runtime offsets only move the start address. Take them out as one linear
  // element offset so that the unrolling below sees constant offsets, then add
  // it to the innermost offset of each new transfer.
  Value dynBase = nullptr;
  if (wraps.size() > (size_t)limits.listDims()) {
    for (unsigned j = 0; j < offsets.size(); j++) {
      if (getConstantIntValue(offsets[j]))
        continue;
      int64_t stride = *getConstantIntValue(strides[j]);
      Value v = cast<Value>(offsets[j]);
      if (stride != 1)
        v = arith::MulIOp::create(
                builder, loc, v,
                arith::ConstantOp::create(builder, loc,
                                          builder.getI64IntegerAttr(stride)))
                .getResult();
      dynBase =
          dynBase ? arith::AddIOp::create(builder, loc, dynBase, v).getResult()
                  : v;
      offsets[j] = builder.getI64IntegerAttr(0);
    }
    if (dynBase && *getConstantIntValue(strides.back()) != 1)
      return memcpy_op.emitOpError(
          "with a runtime offset needs an innermost stride of 1 to be split "
          "into several BDs");
  }
  // The unrolling below adds the start of each new transfer to its innermost
  // offset, which is in units of the innermost stride. So the loops step in
  // those units too, and each unrolled stride must be a multiple of it.
  int64_t innerStride = 1;
  if (wraps.size() > (size_t)limits.listDims()) {
    auto inner = getConstantIntValue(strides.back());
    if (!inner || *inner <= 0)
      return memcpy_op.emitOpError(
          "needs a constant innermost stride to be split into several BDs");
    innerStride = *inner;
    for (unsigned j = 0; j + limits.listDims() < wraps.size(); j++)
      if (*getConstantIntValue(strides[j]) % innerStride)
        return memcpy_op.emitOpError(
            "needs each outer stride to be a multiple of the innermost stride "
            "to be split into several BDs");
  }

  // Unroll highest dimensions of wrap and stride, if the new dimension count
  // goes beyond what one BD holds.
  SmallVector<affine::AffineForOp> for_loop_nest;
  Value inner_affine_for_iv = nullptr;
  while (wraps.size() > (size_t)limits.listDims()) {
    affine::AffineForOp inner_affine_for = nullptr;
    auto const_offset = *getConstantIntValue(offsets[0]);
    auto const_lowest_offset = *getConstantIntValue(offsets.back());
    auto const_wrap = *getConstantIntValue(wraps[0]);
    // In units of the innermost stride.
    auto const_stride = *getConstantIntValue(strides[0]) / innerStride;

    // Convert the outer dimension into an affine.for loop.
    int const_lower_bound =
        const_stride ? (const_offset * const_stride + const_lowest_offset) : 0;
    auto const_upper_bound =
        const_stride ? (const_offset * const_stride +
                        const_wrap * const_stride + const_lowest_offset)
                     : const_wrap;
    int const_step = const_stride ? const_stride : 1;
    auto new_for_op =
        (inner_affine_for_iv)
            ? (affine::AffineForOp::create(
                  builder, loc,
                  SmallVector<Value>{arith::AddIOp::create(
                      builder, loc, inner_affine_for_iv,
                      arith::ConstantIndexOp::create(builder, loc,
                                                     const_lower_bound))},
                  AffineMap::get(ctx),
                  SmallVector<Value>{arith::AddIOp::create(
                      builder, loc, inner_affine_for_iv,
                      arith::ConstantIndexOp::create(builder, loc,
                                                     const_upper_bound))},
                  AffineMap::get(ctx), const_step))
            : (affine::AffineForOp::create(builder, loc, const_lower_bound,
                                           const_upper_bound, const_step));
    for_loop_nest.push_back(new_for_op);
    inner_affine_for = new_for_op;

    // Pop front.
    offsets.erase(offsets.begin());
    wraps.erase(wraps.begin());
    strides.erase(strides.begin());

    builder.setInsertionPointToStart(inner_affine_for.getBody());
    if (const_stride)
      inner_affine_for_iv = inner_affine_for.getInductionVar();
  }

  // Keep all strides including the innermost (stride0).

  // Create new airrt.dma_memcpy_nd op.
  if (inner_affine_for_iv) {
    // Innermost tiled affine.for loop induction variable as lowest offset, if
    // original rank exceeds hw limit.
    offsets.back() =
        arith::IndexCastOp::create(builder, loc, IntegerType::get(ctx, 64),
                                   inner_affine_for_iv)
            .getResult();
  }
  if (dynBase) {
    Value lowest = isa<Value>(offsets.back())
                       ? cast<Value>(offsets.back())
                       : arith::ConstantOp::create(
                             builder, loc,
                             builder.getI64IntegerAttr(
                                 *getConstantIntValue(offsets.back())))
                             .getResult();
    offsets.back() =
        arith::AddIOp::create(builder, loc, lowest, dynBase).getResult();
  }
  auto newOp = airrt::DmaMemcpyNdOp::create(
      builder, loc, SmallVector<Type>(memcpy_op->getResultTypes()),
      memcpy_op.getId(), memcpy_op.getX(), memcpy_op.getY(),
      memcpy_op.getMemref(), offsets, wraps, strides);
  // Only discardable attrs carry over; the static_* arrays are inherent and
  // already set by the builder above.
  newOp->setAttrs(memcpy_op->getDiscardableAttrDictionary());

  // Unroll the loop nest. The copies it leaves ahead of the transfer are the
  // transfer's pieces.
  SmallVector<airrt::DmaMemcpyNdOp> pieces;
  if (for_loop_nest.empty()) {
    pieces.push_back(newOp);
  } else {
    Operation *before = for_loop_nest.front()->getPrevNode();
    for (auto forOp : llvm::reverse(for_loop_nest))
      (void)loopUnrollFull(forOp);
    for (Operation *o = before ? before->getNextNode()
                               : &memcpy_op->getBlock()->front();
         o != memcpy_op.getOperation(); o = o->getNextNode())
      if (auto piece = dyn_cast<airrt::DmaMemcpyNdOp>(o))
        pieces.push_back(piece);
  }
  replaceTransferEvent(memcpy_op, pieces);

  memcpy_op.erase();
  return success();
}

// Coalesce consecutive contiguous shim DMA transfers on the same channel
// (marked air.preserve_shim_dma_order) into one wide contiguous transfer.
//
// A large host feed can be lowered as many small per-block shim transfers, each
// of which the shim sequencer executes as a separate configure/start/await
// triplet. That per-triplet microcontroller overhead can dominate the dataflow
// floor. Merging a run of same-channel BDs whose source offsets are contiguous
// (offset[k+1] == offset[k] + len[k]) into a single BD collapses the triplet
// count without touching the device configuration: the receiving memtile ring
// drains the wider stream via backpressure exactly as it drained the fragments.
//
// Only pure contiguous 1D runs are merged, producing a linear row-major BD.
// Such a BD uses the wide buffer_length register and bypasses the per-dim wrap
// limit (see violatesAIE2WrapLimit / isContiguousRowMajorOrRepeated), so the
// coalesced transfer remains a single DMA task. Gated to
// air.preserve_shim_dma_order feeds -- the lockstep-coupled shim feeds that
// already opt out of the per-channel BD fold -- because the merge reorders the
// channel's transfers ahead of the sibling-channel round-major interleave; that
// reorder is numerically equivalent to the fragmented feed (verified
// output-identical on an exercising design).
// Peel an offset into (base, constant addend, shape): a rolled body's offsets
// are a loop-derived base plus a constant, so two feeds are contiguous when
// they share a base and their addends are. A constant offset has a null base,
// which is the straight-line case.
//
// `shape` distinguishes two offsets that peel to the same base Value but scale
// it differently. It is null for the arith spelling, where peeling only ever
// strips additive constants, and carries the affine.apply's non-constant
// sub-expression otherwise. Without it, `apply(s0 * 8 + 4)` and
// `apply(s0 * 64 + 4)` would both report base s0 and addend 4, and be merged as
// if they addressed the same run.
struct PeeledOffset {
  Value base;
  int64_t addend;
  const void *shape;
};

// Split an affine result expression into its whole constant term and the rest.
// The rest is null when the expression was entirely constant.
//
// Simplify first. AffineExpr's own construction already folds successive
// constants and moves a constant to the RHS of an add, so `4 + s0 * 8` and
// `s0 * 8 + 4 + 16` cannot reach here unsimplified -- but it does NOT
// distribute a product, so `(s0 + 2) * 8` keeps its constant buried where a
// top-level scan cannot see it. simplifyAffineExpr expands that to
// `s0 * 8 + 16`, and the 16 then reaches the addend where it belongs. Without
// this, two feeds at `(s0 + 2) * 8` and `(s0 + 4) * 8` -- a contiguous run --
// land in different groups and do not coalesce.
//
// The loop that follows is defensive rather than load-bearing, for expressions
// built outside that canonicalisation.
static std::pair<AffineExpr, int64_t>
splitAffineConstant(AffineExpr expr, unsigned numDims, unsigned numSymbols) {
  expr = simplifyAffineExpr(expr, numDims, numSymbols);
  int64_t constant = 0;
  while (true) {
    if (auto c = dyn_cast<AffineConstantExpr>(expr))
      return {AffineExpr(), constant + c.getValue()};
    auto add = dyn_cast<AffineBinaryOpExpr>(expr);
    if (!add || add.getKind() != AffineExprKind::Add)
      break;
    if (auto c = dyn_cast<AffineConstantExpr>(add.getRHS())) {
      constant += c.getValue();
      expr = add.getLHS();
      continue;
    }
    if (auto c = dyn_cast<AffineConstantExpr>(add.getLHS())) {
      constant += c.getValue();
      expr = add.getRHS();
      continue;
    }
    break;
  }
  return {expr, constant};
}

static PeeledOffset peelOffset(Value v) {
  int64_t addend = 0;
  while (v) {
    if (auto c = getConstantIntValue(v))
      return {nullptr, addend + *c, nullptr};
    Operation *def = v.getDefiningOp();
    if (auto cast = dyn_cast_if_present<arith::IndexCastOp>(def)) {
      v = cast.getIn();
      continue;
    }
    if (auto add = dyn_cast_if_present<arith::AddIOp>(def)) {
      if (auto c = getConstantIntValue(add.getRhs())) {
        addend += *c;
        v = add.getLhs();
        continue;
      }
      if (auto c = getConstantIntValue(add.getLhs())) {
        addend += *c;
        v = add.getRhs();
        continue;
      }
    }
    // The same address written as one affine.apply rather than an arith chain.
    // A frontend that folds index arithmetic into a single map -- which AIR's
    // own dependency analysis and DMA specialisation prefer -- otherwise loses
    // shim coalescing entirely, silently: the feed still runs, in twice as many
    // BDs.
    if (auto apply = dyn_cast_if_present<affine::AffineApplyOp>(def)) {
      AffineMap map = apply.getAffineMap();
      if (map.getNumResults() == 1 && apply.getMapOperands().size() == 1) {
        auto [rest, constant] = splitAffineConstant(
            map.getResult(0), map.getNumDims(), map.getNumSymbols());
        // A map that simplified to a bare constant addresses a fixed offset,
        // so it has no base at all -- the straight-line case, which groups
        // with the other constant-offset feeds rather than against itself.
        if (!rest)
          return {nullptr, addend + constant, nullptr};
        return {apply.getMapOperands().front(), addend + constant,
                rest.getAsOpaquePointer()};
      }
    }
    break;
  }
  return {v, addend, nullptr};
}

static void coalesceShimDmaOrder(ModuleOp module) {
  SmallVector<func::FuncOp> funcOps;
  module.walk([&](func::FuncOp f) { funcOps.push_back(f); });

  // Return (totalOffset, len) for a pure contiguous 1D transfer, or nullopt if
  // the op is not a mergeable contiguous 1D transfer (non-constant descriptor,
  // multi-dim wrap, or non-unit inner stride).
  struct Desc {
    Value base;
    const void *shape;
    int64_t offset;
    int64_t len;
  };
  auto describe = [](airrt::DmaMemcpyNdOp d) -> std::optional<Desc> {
    // Packet-switched transfers merge only with transfers of the same packet
    // id (the packet attribute is part of the group key below): consecutive
    // BDs on one channel may carry different ids, i.e. go to different
    // destinations, and one merged BD would send all of it with the first id.
    auto lengths = getConstantIntValues(d.getMixedLengths());
    auto strides = getConstantIntValues(d.getMixedStrides());
    if (!lengths || !strides)
      return std::nullopt;
    // Pure contiguous 1D: only the innermost dim carries data, unit inner
    // stride (the higher dims are size-1 dummies).
    if ((*lengths)[0] != 1 || (*lengths)[1] != 1 || (*lengths)[2] != 1 ||
        (*strides)[3] != 1)
      return std::nullopt;
    Value base = nullptr;
    const void *shape = nullptr;
    int64_t totalOffset = 0;
    for (auto [off, str] : llvm::zip_equal(d.getMixedOffsets(), *strides)) {
      if (auto c = getConstantIntValue(off)) {
        totalOffset += *c * str;
        continue;
      }
      // One dynamic offset, on the unit-stride innermost dim.
      if (base || str != 1)
        return std::nullopt;
      auto peeled = peelOffset(cast<Value>(off));
      if (!peeled.base)
        return std::nullopt;
      base = peeled.base;
      shape = peeled.shape;
      totalOffset += peeled.addend;
    }
    return Desc{base, shape, totalOffset, (*lengths)[3]};
  };

  for (auto f : funcOps) {
    // Collect paced shim feeds (program order preserved by the walk).
    SmallVector<airrt::DmaMemcpyNdOp> paced;
    f.walk([&](airrt::DmaMemcpyNdOp dma) {
      if (dma->hasAttr(air::attrs::PreserveShimDmaOrder))
        paced.push_back(dma);
    });
    if (paced.size() < 2)
      continue;

    // Group by (launch wave, channel metadata symbol, source memref). The wave
    // key prevents merging a channel's feed across launch iterations: in a
    // fused multi-iteration launch each wave loads a distinct slice and has its
    // own per-wave arming that must sit between waves, so wave N+1's feed must
    // not be delivered inside wave N even if their source offsets happen to be
    // contiguous.
    struct Entry {
      airrt::DmaMemcpyNdOp op;
      int64_t offset;
      int64_t len;
      int64_t seq;
    };
    // Each feed's position on its shim channel. Packet flows of different ids
    // (and different symbols) can share one channel, so two same-id feeds that
    // are contiguous in source may still have another feed between them on the
    // channel; merging those would reorder it. The channel comes from the
    // segment's shim_dma_allocation when it is known, else the symbol stands
    // for it.
    AIE::DeviceOp device;
    f.walk([&](airrt::SegmentLoadOp s) {
      device = getDeviceByName(module, s.getSymName());
    });
    llvm::DenseMap<std::pair<const void *, int64_t>, int64_t> nextSeq;
    auto channelSeq = [&](StringRef sym) {
      std::pair<const void *, int64_t> key{sym.data(), -1};
      if (device)
        if (auto alloc = AIE::ShimDMAAllocationOp::getForSymbol(device, sym))
          key = {alloc.getTile().getDefiningOp(),
                 (int64_t)alloc.getChannelIndex() * 2 +
                     (int64_t)alloc.getChannelDir()};
      return nextSeq[key]++;
    };
    // The base joins the key: feeds off different bases are never contiguous,
    // and for a rolled body the base is what distinguishes one wave's slice.
    // So does the block: the walk visits an scf.index_switch's arms back to
    // back, and a merge across them would erase one arm's feed and lengthen
    // the other's.
    llvm::MapVector<std::tuple<int64_t, StringRef, void *, void *, const void *,
                               Block *, const void *>,
                    SmallVector<Entry>>
        groups;
    for (auto d : paced) {
      auto md = d->getAttrOfType<FlatSymbolRefAttr>("metadata");
      if (!md)
        continue;
      int64_t seq = channelSeq(md.getValue());
      auto desc = describe(d);
      if (!desc)
        continue;
      int64_t wave = -1;
      if (auto w = d->getAttrOfType<IntegerAttr>(air::attrs::LaunchWave))
        wave = w.getInt();
      groups[{wave, md.getValue(), d.getMemref().getAsOpaquePointer(),
              desc->base.getAsOpaquePointer(), desc->shape, d->getBlock(),
              d->getAttr("packet").getAsOpaquePointer()}]
          .push_back({d, desc->offset, desc->len, seq});
    }

    for (auto &kv : groups) {
      auto &entries = kv.second;
      if (entries.size() < 2)
        continue;
      // Entries are in program (walk) order. Merge only ops that are BOTH
      // consecutive on their shim channel AND contiguous in source offset
      // (entries[k+1].offset == entries[k].offset + entries[k].len). This
      // preserves the channel's original delivery order: we never reorder a
      // later-program-order op ahead of an earlier one, so a channel whose
      // program order is not monotonically increasing by offset is coalesced
      // only where the program already delivers a contiguous run.
      size_t i = 0;
      while (i < entries.size()) {
        size_t j = i;
        int64_t end = entries[i].offset + entries[i].len;
        while (j + 1 < entries.size() && entries[j + 1].offset == end &&
               entries[j + 1].seq == entries[j].seq + 1) {
          j++;
          end = entries[j].offset + entries[j].len;
        }
        if (j > i) {
          // Merge run [i..j]: enlarge the first op's innermost length to cover
          // the whole run, then erase the rest (redirecting their event tokens
          // to the merged op so any WaitAll dependencies stay valid).
          auto first = entries[i].op;
          // Only merge if the merged op can carry the redirected tokens.
          bool tokensOk = true;
          for (size_t k = i + 1; k <= j && tokensOk; k++)
            if (entries[k].op.getEvent() && !first.getEvent())
              tokensOk = false;
          if (tokensOk) {
            int64_t total = end - entries[i].offset;
            OpBuilder b(first);
            auto lengths = first.getMixedLengths();
            lengths.back() = b.getI64IntegerAttr(total);
            first.setMixedLengths(lengths);
            // Mark the merged feed so the double-buffered await synthesis paces
            // it with the cross-channel phase barrier (no cross-run overlap).
            first->setAttr(air::attrs::CoalescedShimFeed, b.getUnitAttr());
            for (size_t k = i + 1; k <= j; k++) {
              auto d = entries[k].op;
              if (d.getEvent() && first.getEvent())
                d.getEvent().replaceAllUsesWith(first.getEvent());
              d.erase();
            }
          }
        }
        i = j + 1;
      }
    }
  }
}

// Shim BDs encode each dimension's stride in a fixed-width field, so a stride
// above the limit cannot be expressed at all. Unlike an illegal wrap, an
// illegal stride cannot be tiled away: splitting the dim leaves the stride
// unchanged.
//
// It CAN be turned into base offsets. A dim (wrap W, stride S) contributes the
// address set {(off + k) * S : k in [0, W)}, so the transfer is equivalent to W
// separate BDs that drop the dim and fold its contribution into the base:
//   offset_k = offset + (off + k) * S
// Same bytes, same addresses, same order, same channel -- only the descriptor
// count changes, by a factor of W.
//
// That is only worth doing when W is small, which is the case this exists for:
// a KV cache laid out region-major strides its per-group dim by
// ATTN_MAXL*REGION_W, which crosses the 20-bit field once the context is long
// enough, while the dim itself stays tiny (one entry per KV group). A large W
// is left alone rather than silently exploding the runtime sequence: W may not
// exceed the shim tile's BD count.

// Index of the outermost dim whose stride exceeds the hardware field, or
// std::nullopt. Dims of wrap 1 are ignored: they contribute a single address
// and the stride is dead, so the BD builder drops them. Strides are in
// elements of `dma`'s memref and the field counts address granules, so an
// i8 stride of 1179648 (294912 words) fits.
static std::optional<unsigned>
findIllegalStrideDim(airrt::DmaMemcpyNdOp dma, SmallVector<OpFoldResult> wraps,
                     SmallVector<OpFoldResult> strides,
                     const air::DmaBdLimits &limits) {
  auto ty = dyn_cast<BaseMemRefType>(dma.getMemref().getType());
  int64_t bits = ty ? ty.getElementTypeBitWidth() : 32;
  for (unsigned i = 0; i < strides.size(); i++) {
    auto s = getConstantIntValue(strides[i]);
    auto w = getConstantIntValue(wraps[i]);
    if (s && w && *w > 1 &&
        !limits.strideFits(limits.bytesToGranules(*s * bits / 8)))
      return i;
  }
  return std::nullopt;
}

bool violatesAIE2StrideLimit(airrt::DmaMemcpyNdOp dma) {
  return findIllegalStrideDim(dma, dma.getMixedLengths(), dma.getMixedStrides(),
                              air::getDmaBdLimits(dma, air::MemorySpace::L3))
      .has_value();
}

// Replace a transfer by `wrap` copies of it, copy k having dim i at wrap 1 and
// offset off + k, issued back to back in that order.
static void splitDimIntoPieces(airrt::DmaMemcpyNdOp memcpy_op, unsigned i,
                               OpFoldResult off, int64_t constWrap) {
  auto loc = memcpy_op->getLoc();
  OpBuilder builder(memcpy_op);
  SmallVector<OpFoldResult> offsets = memcpy_op.getMixedOffsets();
  SmallVector<OpFoldResult> wraps = memcpy_op.getMixedLengths();
  SmallVector<OpFoldResult> strides = memcpy_op.getMixedStrides();
  SmallVector<airrt::DmaMemcpyNdOp> pieces;
  for (int64_t k = 0; k < constWrap; k++) {
    SmallVector<OpFoldResult> newOffsets(offsets), newWraps(wraps),
        newStrides(strides);
    if (auto c = getConstantIntValue(off))
      newOffsets[i] = builder.getI64IntegerAttr(*c + k);
    else if (k == 0)
      newOffsets[i] = off;
    else
      newOffsets[i] =
          arith::AddIOp::create(builder, loc, cast<Value>(off),
                                arith::ConstantOp::create(
                                    builder, loc, builder.getI64IntegerAttr(k)))
              .getResult();
    newWraps[i] = builder.getI64IntegerAttr(1);
    auto piece = airrt::DmaMemcpyNdOp::create(
        builder, loc, SmallVector<Type>(memcpy_op->getResultTypes()),
        memcpy_op.getId(), memcpy_op.getX(), memcpy_op.getY(),
        memcpy_op.getMemref(), newOffsets, newWraps, newStrides);
    // Ordering markers must ride along on every piece, or the split silently
    // drops the shim order constraint.
    piece->setAttrs(memcpy_op->getDiscardableAttrDictionary());
    pieces.push_back(piece);
  }
  // The waits on the transfer wait on every piece.
  replaceTransferEvent(memcpy_op, pieces);
  memcpy_op.erase();
}

// Replace one over-strided dim with `wrap` copies of the transfer, each
// carrying that dim's address contribution in its own base offset.
//
// The rewrite is in place, not a rank reduction: DmaToNpuPattern indexes the
// wrap-and-stride lists as a fixed rank-4 layout. Instead the dim is set to
// wrap 1 with offset (off + k), which
//   - keeps the rank, and
//   - keeps the address, because that pattern computes the BD base as
//     sum(offsets[i] * strides[i]) -- so (off + k) * S lands in the base
//     exactly as the strided walk would have reached it, and
//   - drops the dim from the BD, because a middle dim of size 1 fails the
//     `size > 1 || i == 3 || (use4thDimInBd && i > 0)` test that decides which
//     dims become BDDimLayout entries. The over-limit stride is therefore never
//     encoded.
// The last point is what makes this legal, so it is checked rather than
// assumed: only a middle dim of a BD that does not use the 4th dim qualifies.
LogicalResult unrollIllegalStrideDim(airrt::DmaMemcpyNdOp memcpy_op,
                                     bool &folded) {
  SmallVector<OpFoldResult> offsets = memcpy_op.getMixedOffsets();
  SmallVector<OpFoldResult> wraps = memcpy_op.getMixedLengths();
  SmallVector<OpFoldResult> strides = memcpy_op.getMixedStrides();

  folded = false;
  air::DmaBdLimits limits =
      air::getDmaBdLimits(memcpy_op, air::MemorySpace::L3);
  auto dim = findIllegalStrideDim(memcpy_op, wraps, strides, limits);
  if (!dim)
    return success();
  unsigned i = *dim;

  auto constOff = getConstantIntValue(offsets[i]);
  auto constWrap = getConstantIntValue(wraps[i]);
  auto constStride = getConstantIntValue(strides[i]);
  auto outerStride =
      strides.empty() ? std::nullopt : getConstantIntValue(strides[0]);
  // Everything below is a REASON NOT TO FOLD, never a reason to fail. A large
  // airrt-level stride does not by itself mean the emitted BD is illegal --
  // later steps still reshape the access pattern -- so an op this rewrite
  // cannot help is left exactly as it was, and downstream decides. Erroring
  // here instead would reject transfers that compiled fine before this existed.
  if (!constOff || !constWrap || !constStride || !outerStride)
    return success();
  // Only a middle dim of a BD whose 4th dim is unused is dropped once its wrap
  // becomes 1; anywhere else the over-limit stride would still be encoded.
  if (strides.size() != (size_t)limits.listDims() || i == 0 ||
      i + 1 == strides.size() || *outerStride != 0)
    return success();
  // Folding costs one descriptor per entry of the folded dim.
  if (*constWrap > limits.numBDs)
    return success();
  // The pieces are issued back to back, so an enclosing dim that still walks is
  // traversed inside each piece instead of around them: (d,k) order becomes
  // (k,d). Same addresses, different arrival order, which an S2MM consumer
  // synchronising on locks reads as corrupt data. A stride-0 repeat counts --
  // it revisits the same addresses, so only the order distinguishes it. Only
  // fold when every enclosing dim is degenerate, which is the shape this exists
  // for: the KV append is wrap 1 outside the folded dim.
  for (unsigned d = 0; d < i; d++)
    if (getConstantIntValue(wraps[d]).value_or(0) != 1)
      return success();
  splitDimIntoPieces(memcpy_op, i, offsets[i], *constWrap);
  folded = true;
  return success();
}

// A shim task repeats its whole BD, so a stride-0 middle dim can become the
// task's repeat count only when every dim outside it is degenerate. Otherwise
// the repeat would run outside the walking dim instead of inside it, and the
// BD length would no longer match its dims. Split the outermost walking dim
// outside a repeat into pieces, each of which then repeats correctly; the
// pieces are issued in that dim's order.
static std::optional<unsigned>
findWalkOutsideRepeat(SmallVector<OpFoldResult> wraps,
                      SmallVector<OpFoldResult> strides, unsigned dimCount) {
  if (wraps.size() != dimCount)
    return std::nullopt;
  for (unsigned d = 1; d + 1 < dimCount; d++) {
    auto w = getConstantIntValue(wraps[d]);
    auto st = getConstantIntValue(strides[d]);
    if (!w || !st || *w <= 1 || *st != 0)
      continue;
    for (unsigned e = 0; e < d; e++) {
      auto we = getConstantIntValue(wraps[e]);
      auto se = getConstantIntValue(strides[e]);
      if (we && se && *we > 1 && *se != 0)
        return e;
    }
  }
  return std::nullopt;
}

LogicalResult enforceRepeatOutermost(ModuleOp module) {
  // Each split removes one walking dim outside a repeat; iterate to a
  // fixpoint, bounded by the dim count.
  air::DmaBdLimits limits = air::getDmaBdLimits(module, air::MemorySpace::L3);
  unsigned dimCount = limits.listDims();
  for (unsigned round = 0; round < dimCount; round++) {
    SmallVector<std::pair<airrt::DmaMemcpyNdOp, unsigned>> targets;
    module.walk([&](airrt::DmaMemcpyNdOp dma) {
      if (auto e = findWalkOutsideRepeat(dma.getMixedLengths(),
                                         dma.getMixedStrides(), dimCount))
        targets.push_back({dma, *e});
    });
    if (targets.empty())
      return success();
    for (auto [op, e] : targets) {
      auto wrap = getConstantIntValue(op.getMixedLengths()[e]);
      if (!wrap || *wrap > limits.numBDs)
        return op->emitOpError("a repeated dim inside a walking dim of ")
               << (wrap ? *wrap : -1)
               << " entries cannot be expressed as shim tasks";
      splitDimIntoPieces(op, e, op.getMixedOffsets()[e], *wrap);
    }
  }
  return success();
}

LogicalResult enforceAIE2StrideLimit(ModuleOp module) {
  // One pass peels one dim; a transfer with several illegal strides needs
  // several. Iterate to a fixpoint, bounded by the dim count.
  unsigned dimCount =
      air::getDmaBdLimits(module, air::MemorySpace::L3).listDims();
  for (unsigned round = 0; round < dimCount; round++) {
    SmallVector<airrt::DmaMemcpyNdOp> targets;
    module.walk([&](func::FuncOp f) {
      f.walk([&](airrt::DmaMemcpyNdOp dma) {
        if (violatesAIE2StrideLimit(dma))
          targets.push_back(dma);
      });
    });
    if (targets.empty())
      return success();
    bool changed = false;
    for (auto op : targets) {
      bool folded = false;
      if (failed(unrollIllegalStrideDim(op, folded)))
        return failure();
      changed |= folded;
    }
    // Nothing left that this rewrite can help with; the rest is downstream's.
    if (!changed)
      return success();
  }
  return success();
}

LogicalResult enforceAIE2WrapLimit(ModuleOp module) {
  // Identify airrt.dma_memcpy_nd ops that violate the AIE2 wrap size
  // constraint.
  SmallVector<airrt::DmaMemcpyNdOp> target_airrt_dmas;
  SmallVector<func::FuncOp> funcOps;
  module.walk([&](func::FuncOp f) { funcOps.push_back(f); });
  for (auto f : funcOps) {
    f.walk([&](airrt::DmaMemcpyNdOp dma) {
      if (!violatesAIE2WrapLimit(dma))
        return;
      // Not tiled on AIE4.
      auto dev = dma->getParentOfType<AIE::DeviceOp>();
      if (dev && isa<AIE::BaseNPU3TargetModel>(dev.getTargetModel())) {
        dma->emitRemark() << "exceeds the shim buffer descriptor limits; it "
                             "is not tiled on this device";
        return;
      }
      target_airrt_dmas.push_back(dma);
    });
  }

  // Enforce the AIE2 wrap limit by tiling that dimension.
  for (auto memcpy_op : target_airrt_dmas)
    if (failed(tileIllegalWrapDim(memcpy_op)))
      return failure();
  return success();
}

// The hardware channel a shim task runs on, from its allocation's tile,
// direction and index: two allocation symbols may name the same channel.
static std::optional<int64_t> shimChannelOf(AIEX::DMAConfigureTaskForOp cfg) {
  auto device = cfg->getParentOfType<AIE::DeviceOp>();
  if (!device)
    return std::nullopt;
  auto alloc = AIE::ShimDMAAllocationOp::getForSymbol(
      device, cfg.getAlloc().getLeafReference().getValue());
  if (!alloc)
    return std::nullopt;
  auto tile = dyn_cast_if_present<AIE::TileOp>(alloc.getTile().getDefiningOp());
  if (!tile)
    return std::nullopt;
  return ((int64_t(tile.getCol()) * 64 + tile.getRow()) * 2 +
          int64_t(alloc.getChannelDir() == AIE::DMAChannelDir::MM2S)) *
             64 +
         alloc.getChannelIndex();
}

// The symbol name of the lock a set_lock sets.
static StringRef setLockName(Operation *set) {
  auto lock = cast<AIEX::SetLockOp>(set).getLock().getDefiningOp<AIE::LockOp>();
  return lock && lock.getSymName() ? *lock.getSymName() : "";
}

// The arm lock of the core a herd release lets run, or "" for another lock.
static std::string issueLockOfRelease(Operation *set) {
  StringRef herd = setLockName(set);
  if (set->hasAttr("air.device_issue") ||
      !herd.consume_front("__air_herd_lock_"))
    return "";
  return ("__air_device_issue_lock_" + herd).str();
}

// The ops of `anchor`'s block after it that the values `op` (and its
// regions) use are computed by, and those that theirs are, in block order:
// `defs`. False when one of them is not memory-effect free.
static bool pureDefsAfter(Operation *op, Operation *anchor,
                          SmallVectorImpl<Operation *> &defs) {
  Block *blk = anchor->getBlock();
  llvm::SetVector<Operation *> found;
  SmallVector<Value> todo;
  op->walk([&](Operation *o) { llvm::append_range(todo, o->getOperands()); });
  while (!todo.empty()) {
    Operation *d = todo.pop_back_val().getDefiningOp();
    if (!d || d->getBlock() != blk || d->isBeforeInBlock(anchor) ||
        d == anchor || found.contains(d) || op->isAncestor(d))
      continue;
    if (d->getNumRegions() || !isMemoryEffectFree(d))
      return false;
    found.insert(d);
    llvm::append_range(todo, d->getOperands());
  }
  defs.assign(found.begin(), found.end());
  llvm::sort(defs,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  return true;
}

struct AIRRtToNpuPass : public impl::AIRRtToNpuBase<AIRRtToNpuPass> {
  // Tasks in flight per shim feed channel: the shim DMA task queue depth,
  // which a channel holds regardless of how large its tasks are.
  static constexpr unsigned kShimFeedsInFlight = air::kShimTasksInFlight;

  // Track pending main device creation - stores info needed to create main
  // device AFTER all argument-modifying patterns have run
  // One per func.func split into devices: each becomes a runtime_sequence of
  // the one main device, named after its func.
  SmallVector<PendingMainDevice> pendingMainDevices;

  // Devices whose finite tile DMA tasks are re-armed at the head of each
  // runtime sequence (see rearmTileDmaTasks), decided with the reset.
  llvm::SmallPtrSet<Operation *, 4> rearmDevices;

  void runOnOperation() override {

    ModuleOp module = getOperation();

    // Move func op to the end of device op's body
    if (failed(moveFuncOpToEndOfDeviceOp(module))) {
      signalPassFailure();
      return;
    }
    if (failed(lowerHostChains(module))) {
      signalPassFailure();
      return;
    }
    if (failed(lowerHostIssues(module))) {
      signalPassFailure();
      return;
    }

    // Early cleanup: remove dead device compute ops (L1/L2 memory ops, pure
    // compute) that won't be converted to NPU ops. This is a performance
    // optimization to avoid processing thousands of ops during loop unrolling
    // and pattern matching.
    // Not in core code, whose effects (on its buffers, or a call setting a
    // core register) are not the host's.
    DenseSet<Operation *> coreFuncs = functionsCalledByCores(module);
    SmallVector<func::FuncOp> funcOps;
    module.walk([&](func::FuncOp f) {
      if (!isCoreCode(f, coreFuncs))
        funcOps.push_back(f);
    });
    for (auto f : funcOps)
      removeDeadDeviceComputeOps(f);

    // Purge all wait all ops
    purgeSCFParContainingOnlyWaitAllOps(module);

    // Purge airrt.dma x and y fields, as they are obsolete for AIE2.
    purgeAIRRtDmaXAndY(module);

    // Remove any duplicate shim dma allocations
    purgeDuplicateShimDmaAllocs(module);

    auto ctx = &getContext();

    // Convert any surviving scf.forall ops to scf.for before unrolling.
    // scf.forall is not handled by the loop unrolling passes below and would
    // leave dynamic induction variables that DmaToNpuPattern silently zeros.
    {
      SmallVector<scf::ForallOp> forallOps;
      module.walk([&](scf::ForallOp op) { forallOps.push_back(op); });
      if (!forallOps.empty()) {
        IRRewriter rewriter(ctx);
        for (auto forallOp : forallOps) {
          if (failed(scf::forallToForLoop(rewriter, forallOp))) {
            forallOp->emitOpError("failed to convert forall to for loop");
            signalPassFailure();
            return;
          }
        }
      }
    }

    // The runtime sequence's loops stay rolled; aiecc's
    // aie-unroll-runtime-sequence-loops is the one unroller in the stack. The
    // affine.for nests are the launch/segment scaffolding, which still has to
    // go for the airrt ops to sit directly in the sequence.
    unrollAffineFors(module);
    waitForBranchTransfers(module);
    foldInterleavedHostTransferLoops(module);
    dropAirrtEventResults(module);
    if (failed(markCarriedTransfers(module)))
      return signalPassFailure();
    dropAirrtEventIterArgs(module);

    // Fold affine.apply ops with constant operands after loop unrolling.
    // After unrolling, induction variables become constants, but
    // affine.apply(constant) is not automatically folded. Without this,
    // DmaToNpuPattern's getConstantIntValue() fails and defaults offsets to 0.
    {
      RewritePatternSet affinePatterns(ctx);
      affine::AffineApplyOp::getCanonicalizationPatterns(affinePatterns, ctx);
      if (failed(applyPatternsGreedily(module, std::move(affinePatterns)))) {
        module.emitError("failed to canonicalize affine.apply ops after loop "
                         "unrolling");
        signalPassFailure();
        return;
      }
    }

    // Fold constant-condition launch-scope scf.index_switch after unrolling.
    // A fused per-wave launch that selects per-wave host feeds via an
    // scf.index_switch(select(wave_iv < K, ...)) has a constant condition once
    // the wave loop is unrolled; the arith chain (cmpi/select/index_cast) folds
    // to a constant and the switch's chosen branch must be inlined so its feed
    // ops sit directly in the runtime sequence (an index_switch cannot parent
    // aiex.dma_configure_task_for). Runs the arith folds + branch inlining
    // greedily so the chain collapses in one sweep.
    {
      RewritePatternSet p(ctx);
      arith::CmpIOp::getCanonicalizationPatterns(p, ctx);
      arith::SelectOp::getCanonicalizationPatterns(p, ctx);
      arith::IndexCastOp::getCanonicalizationPatterns(p, ctx);
      arith::ExtUIOp::getCanonicalizationPatterns(p, ctx);
      arith::ExtSIOp::getCanonicalizationPatterns(p, ctx);
      arith::AddIOp::getCanonicalizationPatterns(p, ctx);
      arith::MulIOp::getCanonicalizationPatterns(p, ctx);
      arith::SubIOp::getCanonicalizationPatterns(p, ctx);
      p.insert<FoldConstIndexSwitchPattern>(ctx);
      (void)applyPatternsGreedily(module, std::move(p));
    }

    // Decide the per-launch lock/DMA reset for each device now, while the
    // launch_end markers (and the loops that mark a multi-iteration launch) are
    // still present: the conversion below erases the markers and
    // unrollAffineFors strips the loops, so the decision cannot be recomputed
    // afterwards.
    markDevicesNeedingLockReset(module);
    // AIE4 devices to re-arm instead of reloading: a per-launch reset is
    // needed, the launch runs once per dispatch, and no cascade credit needs
    // restoring (re-arming touches only DMA channels and their locks).
    if (clOutputElf)
      module.walk([&](xilinx::AIE::DeviceOp device) {
        if (deviceNeedsLockReset(device) && !deviceHasMultiIterLaunch(device) &&
            llvm::isa<xilinx::AIE::AIE4TargetModel>(device.getTargetModel()) &&
            !deviceHasCascade(device))
          rearmDevices.insert(device.getOperation());
      });

    // Tag each fused-launch source airrt op with its wave index while the
    // launch_end markers are still present and program order reflects wave
    // membership (before the markers are lowered by the next step).
    assignLaunchWaveIndices(module);

    // Coalesce contiguous same-channel paced shim feeds into wider
    // transfers before the wrap-enforcement steps, so fewer DMA tasks and
    // awaits are emitted. Runs after wave tagging (the kept op keeps its wave
    // attribute); erased ops' event tokens are redirected to the merged op.
    if (clCoalesceShimDma)
      coalesceShimDmaOrder(module);

    lowerLaunchEnds(module);

    // Enforce AIE2 hardware constraints.
    if (failed(enforceAIE2WrapLimit(module))) {
      signalPassFailure();
      return;
    }

    // After wrap tiling, since tiling can introduce a new outer dim whose
    // stride is the product of the tiled ones.
    if (failed(enforceAIE2StrideLimit(module))) {
      signalPassFailure();
      return;
    }

    if (failed(enforceRepeatOutermost(module))) {
      signalPassFailure();
      return;
    }

    // Simplify arith ops (from airrt)
    RewritePatternSet canoPatterns_3(ctx);
    arith::IndexCastOp::getCanonicalizationPatterns(canoPatterns_3, ctx);
    (void)applyPatternsGreedily(module, std::move(canoPatterns_3));

    // Core code keeps its stores to L1 and its copies.
    DenseSet<Operation *> coreFuncsAtConversion =
        functionsCalledByCores(module);
    ConversionTarget target(getContext());
    target.addIllegalDialect<airrt::AIRRtDialect>();
    target.addLegalDialect<arith::ArithDialect, AIE::AIEDialect,
                           AIEX::AIEXDialect, memref::MemRefDialect>();
    target.addLegalOp<UnrealizedConversionCastOp>();
    // the waits on carried transfers stay until buildCarriedTasks
    target.addDynamicallyLegalOp<airrt::WaitAllOp>([](airrt::WaitAllOp w) {
      return w->hasAttr(kCarriedWaitAttr) || w->hasAttr(kCarriedLastAttr);
    });
    target.addDynamicallyLegalOp<affine::AffineStoreOp>(
        [&](affine::AffineStoreOp op) {
          if (isCoreCode(op, coreFuncsAtConversion))
            return true;
          return !xilinx::air::isL1(
              llvm::cast<BaseMemRefType>(op.getMemref().getType()));
        });
    target.addDynamicallyLegalOp<memref::StoreOp>([&](memref::StoreOp op) {
      if (isCoreCode(op, coreFuncsAtConversion))
        return true;
      return !xilinx::air::isL1(
          llvm::cast<BaseMemRefType>(op.getMemref().getType()));
    });
    target.addDynamicallyLegalOp<memref::CopyOp>([&](memref::CopyOp op) {
      if (isCoreCode(op, coreFuncsAtConversion))
        return true;
      // Either container: on the rolled path the control func has already
      // become its runtime_sequence by the time this runs, and a copy against
      // a sequence argument still has to be folded away.
      ValueRange args;
      if (auto f = op->getParentOfType<func::FuncOp>())
        args = f.getArguments();
      else if (auto s = op->getParentOfType<AIE::RuntimeSequenceOp>())
        args = s.getBody().getArguments();
      for (auto arg : args) {
        if (op.getTarget() == arg)
          return false;
        else if (op.getSource() == arg)
          return false;
      }
      return true;
    });
    // A DMA that stays inside an scf.for has to be created under the
    // runtime_sequence directly: the AIEX ops require it as an ancestor, and
    // nothing hoists them out of the loop later the way unrolling did. So for
    // the rolled path the func becomes the sequence first.
    {
      // Its own target: the airrt ops are still there and are legal until the
      // main conversion below runs.
      ConversionTarget seqTarget(getContext());
      seqTarget.addLegalDialect<arith::ArithDialect, AIE::AIEDialect,
                                AIEX::AIEXDialect, memref::MemRefDialect,
                                airrt::AIRRtDialect, scf::SCFDialect,
                                affine::AffineDialect>();
      // Illegal exactly where ControlFuncConversion matches: the kernel
      // declarations sitting in the device are not control funcs.
      seqTarget.addDynamicallyLegalOp<func::FuncOp>([](func::FuncOp f) {
        if (f.isExternal() || !f->getParentOfType<AIE::DeviceOp>())
          return true;
        bool relevant = false;
        f.walk([&](Operation *o) {
          if (o->getName().getStringRef().starts_with("aiex.npu.") ||
              o->getName().getStringRef().starts_with("aiex.dma_") ||
              isa<airrt::DmaMemcpyNdOp>(o))
            relevant = true;
        });
        return !relevant;
      });
      RewritePatternSet earlySeq(ctx);
      earlySeq.add<ControlFuncConversion>(ctx);
      if (failed(
              applyPartialConversion(module, seqTarget, std::move(earlySeq)))) {
        signalPassFailure();
        return;
      }
    }

    RewritePatternSet patterns(ctx);
    patterns.add<HerdLoadToNpuPattern, SegmentLoadToNpuPattern,
                 ModuleMetadataToNpuPattern, L1MemRefStoreOpConversion,
                 L1AffineStoreOpConversion, HostMemRefCopyOpConversion,
                 AIRRtAllocOpConversion, AIRRtDeallocOpConversion>(ctx);
    patterns.add<DmaToNpuPattern>(ctx, clOutputElf);
    patterns.add<AIRRtWaitAllOpConversion>(ctx);

    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
    if (failed(buildCarriedTasks(module)))
      return signalPassFailure();
    if (failed(chainInterleavedHostTransferTasks(module)))
      return signalPassFailure();

    // Simplify arith ops (from airrt-to-npu)
    RewritePatternSet canoPatterns_2(ctx);
    canoPatterns_2.insert<RelocateAssumeAlignmentOp>(ctx);
    arith::IndexCastOp::getCanonicalizationPatterns(canoPatterns_2, ctx);
    (void)applyPatternsGreedily(module, std::move(canoPatterns_2));

    // Unroll any affine for loops
    unrollAffineFors(module);

    // Buffer npu.dma_memcpy_nd memref to function's argument list. Has to run
    // here, after the copy folding above has removed the L3 allocs it would
    // otherwise promote; on the rolled path the container is already a
    // runtime_sequence, which the func-shaped pattern cannot see.
    RewritePatternSet castPattern(ctx);
    air::populateBufferMemrefToFuncArgsPattern(castPattern);
    (void)applyPatternsGreedily(module, std::move(castPattern));
    bufferMemrefToSequenceArgs(module);

    paceShimFeeds(module);
    if (failed(armDeviceIssuedTasks(module)))
      return signalPassFailure();

    // Configure the tile trace units and the shimDMA
    if (clTraceSize > 0)
      if (failed(insertNpuWrite32ForTrace(module, clTraceSize, clTraceOffset)))
        signalPassFailure();

    RewritePatternSet funcToSeqPatterns(ctx);
    funcToSeqPatterns.add<ControlFuncConversion>(ctx);

    if (failed(applyPartialConversion(module, target,
                                      std::move(funcToSeqPatterns))))
      signalPassFailure();

    // load_pdi is only emitted in ELF output mode, so the reset clones are
    // too.
    if (clOutputElf)
      createLightweightResetDevice(module);

    // Generate main device wrapper if needed. This handles two mutually
    // exclusive cases:
    // 1. Multi-device: pendingMainDevices were set by moveFuncOpToEndOfDeviceOp
    // 2. Single device fallback: XRTRunner path with emit-main-device flag
    // This MUST run at the very end after ALL patterns that modify
    // runtime_sequence arguments.
    generateMainDeviceIfNeeded(module);

    // Strip the internal reset-decision marker so it does not leak into the
    // emitted IR (the reset clones copy it too).
    module.walk([](xilinx::AIE::DeviceOp device) {
      device->removeAttr(kNeedsLockResetAttr);
    });

    // Hoist each herd's RTP writes and herd-release set_locks to the front of
    // their OWN configuration region, so every RTP value is latched and every
    // core released before the data movement that region drives. RTP writes and
    // set_locks are emitted at the herd-load position, which can fall after the
    // DMAs that trigger the cores (the control program may even await a core's
    // output before reaching them) -- the core then latches a stale (zero) RTP
    // or is never released and produces no output. This ordering is not
    // expressible in the async dependence graph (RTP writes have no SSA
    // operands; set_locks are batched separately).
    //
    // For single-dispatch sequences the region is delimited by
    // aiex.npu.load_pdi resets (ELF path); each region's own RTP block hoists
    // to the front of its own feeds. Fused multi-iteration launches take the
    // wave-keyed path below instead (each arm is placed by its air.launch_wave
    // index).
    // Move an NpuWriteRTPOp before `anchor`, re-materializing any defining op
    // that would otherwise end up after it. The #1732 AIEX API materializes the
    // RTP value as an SSA operand (not an attribute), so its definition must
    // dominate the moved write. Constants are the usual case; a runtime RTP
    // value adds the narrowing cast that carries a sequence argument into the
    // slot's i32. Both are pure and rooted at block arguments, so cloning them
    // at the new position is sound; anything else is left where it is.
    auto moveRtpBefore = [](Operation *rtp, Operation *anchor) {
      rtp->moveBefore(anchor);
      for (OpOperand &operandUse : rtp->getOpOperands()) {
        Value operand = operandUse.get();
        auto *defOp = operand.getDefiningOp();
        if (!defOp || defOp->getBlock() != rtp->getBlock())
          continue;
        if (!isMemoryEffectFree(defOp) || defOp->getNumResults() != 1)
          continue;
        if (llvm::any_of(defOp->getOperands(),
                         [](Value v) { return v.getDefiningOp() != nullptr; }))
          continue;
        bool defIsAfter = false;
        for (Operation *cur = rtp->getNextNode(); cur != nullptr;
             cur = cur->getNextNode())
          if (cur == defOp) {
            defIsAfter = true;
            break;
          }
        if (defIsAfter) {
          OpBuilder b(rtp);
          Operation *cloned = b.clone(*defOp);
          operandUse.set(cloned->getResult(0));
          // The original is left for canonicalization: the op-order snapshot
          // this hoist walks still points at it.
        }
      }
    };
    // A core that starts transfers itself takes their arms as it starts
    // them; one it starts an uncounted number of times may leave its arm for
    // the next run, which must then not start before the host has rewritten
    // the descriptors. So such a core is released after its run's arm.
    auto issueArmFor = [](ArrayRef<Operation *> arms,
                          StringRef issue) -> Operation * {
      for (Operation *arm : arms)
        if (setLockName(arm) == issue)
          return arm;
      return nullptr;
    };
    bool hoistFailed = false;
    auto waitsBetween = [](Operation *from, Operation *to) {
      for (Operation *o = from; o && o != to; o = o->getNextNode()) {
        bool waits = false;
        o->walk([&](Operation *w) {
          waits |= isa<AIEX::NpuSyncOp, AIEX::DMAAwaitTaskOp>(w);
        });
        if (waits)
          return true;
      }
      return false;
    };
    module.walk([&](AIE::RuntimeSequenceOp seq) {
      if (seq.getBody().empty())
        return;
      // Rolled, the arms and the feeds they arm both live in the loop body, so
      // hoisting only within the sequence's entry block moves nothing and the
      // cores are released after the first wave's data is already in flight.
      // Hoist within every block instead.
      SmallVector<Block *> blocks;
      seq.getBody().walk([&](Block *b) { blocks.push_back(b); });
      // A sync marker is only honoured as a direct child of the sequence, so
      // it may be reordered within the entry block but never moved or cloned
      // into a nested one -- there the lowering would ignore it and the arm
      // would run with whatever the parameter buffers last held.
      Block *seqEntry = &seq.getBody().front();
      // Cores that start a transfer an uncounted number of times. An arm one
      // leaves unused stays until a reset, so this holds for every wave and
      // branch of the sequence, whatever that one starts.
      llvm::StringSet<> uncounted;
      seq.walk([&](AIEX::DMAConfigureTaskForOp t) {
        auto n = t->getAttrOfType<IntegerAttr>("air.device_issue_count");
        auto lock = t->getAttrOfType<StringAttr>("air.device_issue_lock");
        if (n && lock && n.getInt() == 0)
          uncounted.insert(lock.getValue());
      });
      for (Block *blkPtr : blocks) {
        Block &blk = *blkPtr;
        const bool syncsAllowed = blkPtr == seqEntry;
        // Snapshot the op order; the delimiters never move, and RTP/set_lock
        // ops only move within their own region, so region membership computed
        // from this snapshot stays valid across the moves below.
        SmallVector<Operation *> ops;
        for (auto &o : blk)
          ops.push_back(&o);

        // One arm group per launch. Both things that can delimit a launch
        // boundary are cuts of this block's op list, emitted from the SAME
        // air.launch_end marker: lowerLaunchEnds turns each marker into an
        // aiex.npu.load_pdi (ELF + lock reset) or into drain waits
        // (plain xclbin), while assignLaunchWaveIndices turns markers into a
        // wave index on each op. So cut on either signal: a load_pdi, or a
        // change of wave. Single dispatch has neither and stays one group.
        //
        // Cutting on both matters because neither alone covers every mode. A
        // plain xclbin multi-iteration launch emits no load_pdi, so only the
        // wave index separates its launches -- collapsing them would let a
        // later launch's RTP value land before an earlier one has run. And an
        // arm must never be hoisted above a load_pdi, or the reload clobbers
        // the RTP write it just placed.
        auto getWave = [](Operation *o) -> std::optional<int64_t> {
          if (auto a = o->getAttrOfType<IntegerAttr>(air::attrs::LaunchWave))
            return a.getInt();
          return std::nullopt;
        };
        struct ArmGroup {
          Operation *anchor = nullptr;
          SmallVector<Operation *> rtps;
          SmallVector<Operation *> locks;
          // The scratchpad sync has to lead its arm for the same reason the
          // RTP writes do, and more strictly: it is what puts a herd's runtime
          // scalar in place, and the set_locks below it are what let the cores
          // read that scalar.
          SmallVector<Operation *> syncs;
          // The waits for the cores to have read their previous arm; they lead
          // the RTP writes they protect.
          SmallVector<Operation *> frees;
          // The counts that arm the transfers cores start; the cores armed
          // inside a branch of the group instead, and those with a transfer
          // configured in the group.
          SmallVector<Operation *> issueArms;
          llvm::StringSet<> nestedArms, issuing;
          // A PDI reload rewrites tile memory, so the per-core parameter
          // buffers the sync populated are gone and the arm needs its own.
          bool afterLoadPdi = false;
        };
        SmallVector<ArmGroup, 1> groups(1);
        std::optional<int64_t> curWave;
        for (Operation *o : ops) {
          if (isa<AIEX::NpuLoadPdiOp>(o)) {
            groups.emplace_back();
            groups.back().afterLoadPdi = true;
            curWave.reset();
            continue;
          }
          if (auto w = getWave(o)) {
            if (curWave && *w != *curWave)
              groups.emplace_back();
            curWave = w;
          }
          ArmGroup &g = groups.back();
          if (o->hasAttr(kHerdFreeAttr))
            g.frees.push_back(o);
          else if (isa<AIEX::NpuWriteRTPOp>(o))
            g.rtps.push_back(o);
          else if (isa<AIEX::SyncScratchpadParametersFromHostOp>(o))
            g.syncs.push_back(o);
          else if (isa<AIEX::SetLockOp>(o) && !o->hasAttr("air.device_issue"))
            g.locks.push_back(o);
          else {
            if (isa<AIEX::SetLockOp>(o))
              g.issueArms.push_back(o);
            if (auto lock =
                    o->getAttrOfType<StringAttr>("air.device_issue_lock"))
              g.issuing.insert(lock.getValue());
            for (Region &r : o->getRegions())
              r.walk([&](AIEX::SetLockOp in) {
                if (in->hasAttr("air.device_issue"))
                  g.nestedArms.insert(setLockName(in));
              });
            if (!g.anchor)
              g.anchor = o;
          }
        }
        // Each move inserts immediately before the anchor, so the order these
        // run in is the order they end up in: sync, then the waits for the
        // previous arms to be read, then RTP writes, then the releases that let
        // the cores read both.
        Operation *anySync = nullptr;
        for (auto &g : groups)
          if (!g.syncs.empty() && !anySync)
            anySync = g.syncs.front();
        for (auto &g : groups) {
          if (!g.anchor)
            continue;
          // An arm that reloads its PDI has lost the parameter buffers the
          // earlier sync wrote, so give it its own.
          if (syncsAllowed && anySync && g.syncs.empty() && g.afterLoadPdi &&
              !g.locks.empty()) {
            OpBuilder b(g.anchor);
            g.syncs.push_back(b.clone(*anySync));
          }
          if (syncsAllowed)
            for (auto *sy : g.syncs)
              sy->moveBefore(g.anchor);
          for (auto *f : g.frees)
            moveRtpBefore(f, g.anchor);
          for (auto *rtp : g.rtps)
            moveRtpBefore(rtp, g.anchor);
          for (auto *lk : g.locks) {
            std::string issue = issueLockOfRelease(lk);
            Operation *arm = uncounted.contains(issue)
                                 ? issueArmFor(g.issueArms, issue)
                                 : nullptr;
            if (!arm && uncounted.contains(issue) &&
                g.nestedArms.contains(issue)) {
              lk->emitOpError("releases a core whose transfers are armed "
                              "inside a branch of its run");
              hoistFailed = true;
            } else if (!arm && uncounted.contains(issue) &&
                       g.issuing.contains(issue)) {
              // Its arm comes after a later wave's RTP write, which the core
              // must not see first.
              lk->emitOpError("releases a core whose transfers are armed only "
                              "after its run");
              hoistFailed = true;
            } else if (!arm) {
              lk->moveBefore(g.anchor);
            } else if (waitsBetween(g.anchor, arm)) {
              // Released after the wait it may have to feed, the core could
              // hang; released before its arm, it could misread.
              lk->emitOpError("releases a core whose transfers are armed only "
                              "after a wait in its run");
              hoistFailed = true;
            } else {
              lk->moveAfter(arm);
            }
          }
        }
      }
    });
    if (hoistFailed)
      return signalPassFailure();

    // Per-wave output-S2MM-first ordering for fused multi-iteration launches.
    // The runtime emits each wave's output S2MM (core->DDR) tasks AFTER that
    // wave's input MM2S feeds (they follow the
    // producing air.channel.get in program order). An output S2MM must be armed
    // BEFORE its producing core hands off data, else the core blocks releasing
    // its output buffer lock (the S2MM BD is not yet running to drain it) while
    // the control program is still issuing later input feeds -> deadlock. A
    // single-mode sequence already arms its outputs first; extend that
    // to each fused wave by hoisting the wave's output-S2MM configure+start
    // ahead of the wave's first input feed (after the arm/set_lock block the
    // RTP hoist just placed). The output drain (dma_await_task) stays at the
    // wave boundary (emitted for the launch end's wait). Gated to fused
    // multi-iteration launches so single-dispatch sequences are byte-identical.
    bool armFailed = false;
    module.walk([&](AIE::RuntimeSequenceOp seq) {
      if (seq.getBody().empty())
        return;
      auto device = seq->getParentOfType<xilinx::AIE::DeviceOp>();
      if (!device || !deviceHasMultiIterLaunch(device))
        return;
      auto isS2MMOutput = [&](AIEX::DMAConfigureTaskForOp cfg) {
        StringRef sym = cfg.getAlloc().getLeafReference().getValue();
        auto alloc = AIE::ShimDMAAllocationOp::getForSymbol(device, sym);
        return alloc && alloc.getChannelDir() == AIE::DMAChannelDir::S2MM;
      };
      // A wave whose feeds and outputs sit in two adjacent `scf.if`s on one
      // condition (the outputs' gets come after the segment, the feeds'
      // puts before it) is one arm: merge them first, so the outputs are
      // armed ahead of that arm's feeds as in a single if.
      seq.getBody().walk([&](Block *b) {
        for (Operation *o = b->empty() ? nullptr : &b->front(); o;
             o = o->getNextNode()) {
          auto first = dyn_cast<scf::IfOp>(o);
          if (!first || first.getNumResults())
            continue;
          while (auto next =
                     dyn_cast_or_null<scf::IfOp>(first->getNextNode())) {
            if (next.getNumResults() ||
                next.getCondition() != first.getCondition() ||
                next.getElseRegion().empty() != first.getElseRegion().empty())
              break;
            auto append = [](Block *from, Block *to) {
              to->getOperations().splice(to->getTerminator()->getIterator(),
                                         from->getOperations(), from->begin(),
                                         from->getTerminator()->getIterator());
            };
            append(next.thenBlock(), first.thenBlock());
            if (!next.getElseRegion().empty())
              append(next.elseBlock(), first.elseBlock());
            next.erase();
          }
        }
      });
      // Rolled, the wave is the loop IV, so key by block instead: within each
      // block the first input feed anchors that block's output arming. Same
      // rule, one level down.
      SmallVector<Block *> blocks;
      seq.getBody().walk([&](Block *b) { blocks.push_back(b); });
      for (Block *blkPtr : blocks) {
        Block &blk = *blkPtr;
        SmallVector<Operation *> ops;
        for (auto &o : blk)
          ops.push_back(&o);
        // Wave-keyed: for each wave, its first input feed (an MM2S configure)
        // is the anchor; hoist that wave's output-S2MM configure+start ahead
        // of it. Rolled, the key is the block itself.
        // Block first, then wave within the block: a rolled body holds one
        // wave and keys to 0, while an already-flattened multi-wave block
        // still arms each wave's output ahead of that wave's own input.
        auto getWave = [](Operation *o) -> std::optional<int64_t> {
          if (auto a = o->getAttrOfType<IntegerAttr>(air::attrs::LaunchWave))
            return a.getInt();
          return std::nullopt;
        };
        llvm::SmallDenseSet<int64_t> wavesHere;
        for (Operation *o : ops)
          if (auto w = getWave(o))
            wavesHere.insert(*w);
        bool byWave = wavesHere.size() > 1;
        llvm::DenseMap<int64_t, Operation *> waveInputAnchor;
        auto key = [&](Operation *o) -> std::optional<int64_t> {
          if (!byWave)
            return 0;
          return getWave(o);
        };
        for (Operation *o : ops) {
          auto cfg = dyn_cast<AIEX::DMAConfigureTaskForOp>(o);
          if (!cfg || isS2MMOutput(cfg))
            continue;
          if (auto w = key(o))
            waveInputAnchor.try_emplace(*w, o);
        }
        for (Operation *o : ops) {
          auto cfg = dyn_cast<AIEX::DMAConfigureTaskForOp>(o);
          if (!cfg || !isS2MMOutput(cfg))
            continue;
          auto w = key(o);
          if (!w)
            continue;
          auto it = waveInputAnchor.find(*w);
          if (it == waveInputAnchor.end())
            continue;
          Operation *anchor = it->second;
          if (!cfg->isBeforeInBlock(anchor)) {
            // What the configure reads from after the anchor (its offsets),
            // computed ahead of it too. Left after the feeds, the output
            // would be armed too late: a core could hold its output while
            // the host waits on a feed it takes after.
            SmallVector<Operation *> defs;
            if (!pureDefsAfter(cfg, anchor, defs)) {
              cfg->emitOpError("output transfer cannot be armed ahead of "
                               "its wave's first input feed: its descriptor "
                               "reads a value computed after that feed by an "
                               "op that cannot move ahead of it");
              armFailed = true;
              continue;
            }
            for (Operation *d : defs)
              d->moveBefore(anchor);
            cfg->moveBefore(anchor);
          }
          // its single start task moves with it, staying right after the cfg.
          for (auto *u : cfg.getResult().getUsers())
            if (isa<AIEX::DMAStartTaskOp>(u) && !u->isBeforeInBlock(anchor))
              u->moveBefore(anchor);
        }
      }
    });
    if (armFailed)
      return signalPassFailure();

    // Bound how far one shim feed channel may run ahead of its siblings.
    if (failed(boundShimFeedBursts(module))) {
      signalPassFailure();
      return;
    }
    module.walk([&](AIE::RuntimeSequenceOp seq) {
      if (auto device = seq->getParentOfType<AIE::DeviceOp>())
        capShimDrains(seq, device);
    });
    awaitInChannelOrder(module);
    // A loop body cloned whole must be in order: a use the hoists above put
    // ahead of its definition would keep the first trip's value.
    repairDominance(module);
    if (clUnrollFeedLoops) {
      protectLoopFeedDescriptors(module);
      awaitBeforeLoops(module);
    }
    if (clMergeContiguousFeeds)
      mergeContiguousFeeds(module);
    releaseAwaitedTasks(module);
    if (clUnrollFeedLoops)
      freeAwaitedTopLevelTasks(module);
    if (failed(releaseCoresBeforeWaits(module))) {
      signalPassFailure();
      return;
    }
    interleaveSiblingFeedIfs(module);

    repairDominance(module);

    if (clOutputElf)
      versionLoopSelectedBDs(module);

    if (failed(dropCarriedReleasesOfReleasedTasks(module)))
      return signalPassFailure();
    hoistEarlyReleases(module);
    // Last: the host chains' later segments, among the sequence's DDR
    // transfers and waits in their final order.
    if (failed(placeHostChainSegments(module)))
      return signalPassFailure();
    // A host chain's run-time repeat count in a full ELF (lowerHostChains):
    // every start of the task takes it from the scratchpad.
    module.walk([](AIEX::DMAStartTaskOp start) {
      auto task = start.getTask().getDefiningOp<AIEX::DMAConfigureTaskOp>();
      if (auto rp = task ? task->getAttrOfType<FlatSymbolRefAttr>(
                               "air.host_chain_repeat")
                         : nullptr)
        start.setRepeatParameterAttr(rp);
    });
    module.walk([](AIEX::DMAConfigureTaskOp t) {
      t->removeAttr("air.host_chain_repeat");
    });

    // Strip the internal per-op wave index now that all per-wave ordering
    // (paced segmentation, RTP/set_lock hoist, output-S2MM hoist) has consumed
    // it, so it does not leak into the emitted IR.
    module.walk([](Operation *o) {
      if (o->hasAttr(air::attrs::LaunchWave))
        o->removeAttr(air::attrs::LaunchWave);
      o->removeAttr(kHerdFreeAttr);
      o->removeAttr(kCarriedDrainsAttr);
      o->removeAttr(kPrevTripWaitAttr);
      o->removeAttr(kCarriedFirstAttr);
    });
    // Strip the internal multi-iteration launch markers -- all their consumers
    // (the launch_end drain, per-iteration paced-MM2S segmentation) have run --
    // so they do not leak into the emitted device IR.
    module.walk([](xilinx::AIE::DeviceOp device) {
      device->removeAttr(kMultiIterLaunchAttr);
      device->removeAttr(kNumLaunchItersAttr);
    });

    for (Operation *device : rearmDevices)
      (void)rearmTileDmaTasks(cast<xilinx::AIE::DeviceOp>(device));
    rearmDevices.clear();
  }

  // Whether two buffer descriptors touch a common element of their buffer;
  // std::nullopt when an offset, length or dimension is only known at runtime.
  static std::optional<bool> bdsIntersect(AIE::DMABDOp a, AIE::DMABDOp b) {
    struct Pattern {
      SmallVector<OpFoldResult> offsets, sizes, strides;
    };
    auto pattern = [](AIE::DMABDOp bd) -> std::optional<Pattern> {
      if (bd.getOffset() || bd.getLen() || !bd.getSizes().empty() ||
          !bd.getStrides().empty() || bd.getOffsetParameterAttr() ||
          bd.getLengthParameterAttr())
        return std::nullopt;
      auto offset = bd.getStaticOffset();
      if (!offset)
        return std::nullopt;
      Builder b(bd.getContext());
      Pattern p;
      auto sizes = bd.getStaticSizesAttr();
      auto strides = bd.getStaticStridesAttr();
      if (!sizes || !strides || sizes.empty()) {
        auto len = bd.getStaticLen();
        if (!len)
          return std::nullopt;
        p.offsets = {b.getIndexAttr(*offset)};
        p.sizes = {b.getIndexAttr(*len)};
        p.strides = {b.getIndexAttr(1)};
        return p;
      }
      // The offset as a leading dimension of one element.
      p.offsets = {b.getIndexAttr(*offset)};
      p.sizes = {b.getIndexAttr(1)};
      p.strides = {b.getIndexAttr(1)};
      for (auto [size, stride] :
           llvm::zip(sizes.asArrayRef(), strides.asArrayRef())) {
        p.offsets.push_back(b.getIndexAttr(0));
        p.sizes.push_back(b.getIndexAttr(size));
        p.strides.push_back(b.getIndexAttr(stride));
      }
      return p;
    };
    auto pa = pattern(a), pb = pattern(b);
    if (!pa || !pb)
      return std::nullopt;
    return air::accessesIntersect(pa->offsets, pa->sizes, pa->strides,
                                  pb->offsets, pb->sizes, pb->strides);
  }

  // A wait the bursts below add can land ahead of the release of the cores
  // that start transfers, and wait for one of theirs. Move each release (its
  // token words and the lock), and the core's arms after that wait, up to the
  // first wait after the core's first arm. A wait counts where an op holds one
  // in its regions, too.
  LogicalResult releaseCoresBeforeWaits(ModuleOp module) {
    SmallVector<AIEX::SetLockOp> releases;
    module.walk([&](AIEX::SetLockOp rel) {
      if (rel->hasAttr("air.device_issue"))
        releases.push_back(rel);
    });
    auto waits = [](Operation *o) {
      if (isa<AIEX::DMAAwaitTaskOp, AIEX::NpuSyncOp>(o))
        return true;
      return o->getNumRegions() &&
             o->walk([](Operation *in) {
                return isa<AIEX::DMAAwaitTaskOp, AIEX::NpuSyncOp>(in)
                           ? WalkResult::interrupt()
                           : WalkResult::advance();
              }).wasInterrupted();
    };
    for (auto rel : releases) {
      auto lock = rel.getLock().getDefiningOp<AIE::LockOp>();
      StringRef lockName = lock && lock.getSymName() ? *lock.getSymName() : "";
      Operation *first = rel;
      while (auto *prev = first->getPrevNode()) {
        if (!isa<AIEX::NpuMaskWrite32Op, arith::ConstantOp>(prev))
          break;
        first = prev;
      }
      // the ops since the core's previous release
      Operation *start = first;
      for (Operation *o = first->getPrevNode(); o; o = o->getPrevNode()) {
        auto r = dyn_cast<AIEX::SetLockOp>(o);
        if (r && r->hasAttr("air.device_issue") && r.getLock() == rel.getLock())
          break;
        start = o;
      }
      // the first wait after the core's first arm, and its arms after it
      Operation *firstArm = nullptr, *wait = nullptr;
      SmallVector<Operation *> laterArms;
      for (Operation *o = start; o != first; o = o->getNextNode()) {
        auto t = dyn_cast<AIEX::DMAConfigureTaskForOp>(o);
        auto l = t ? t->getAttrOfType<StringAttr>("air.device_issue_lock")
                   : StringAttr();
        if (l && l.getValue() == lockName) {
          if (!firstArm)
            firstArm = o;
          else if (wait)
            laterArms.push_back(o);
          continue;
        }
        if (firstArm && !wait && waits(o))
          wait = o;
      }
      if (!wait)
        continue;
      for (Operation *arm : laterArms)
        arm->moveBefore(wait);
      SmallVector<Operation *> group;
      for (Operation *o = first; o != rel->getNextNode(); o = o->getNextNode())
        group.push_back(o);
      // A core released right after its arm goes with it.
      SmallVector<Operation *> release;
      Operation *next = rel->getNextNode();
      for (; next && isa<arith::ConstantOp>(next); next = next->getNextNode())
        release.push_back(next);
      if (next && isa<AIEX::SetLockOp>(next) &&
          issueLockOfRelease(next) == lockName) {
        release.push_back(next);
        group.append(release);
      }
      for (Operation *o : group)
        o->moveBefore(wait);
    }
    return releaseAheadOfEarlierWaits(releases, waits);
  }

  // A core released right after its arm (see the herd release hoist) must
  // also not wait behind a wait put in ahead of its first descriptor, which
  // may be for a feed only that core drains. Move its descriptors, arm and
  // release up to the first such wait, but not above the RTP write the core
  // reads first.
  LogicalResult
  releaseAheadOfEarlierWaits(ArrayRef<AIEX::SetLockOp> arms,
                             llvm::function_ref<bool(Operation *)> waits) {
    for (auto arm : arms) {
      auto lock = arm.getLock().getDefiningOp<AIE::LockOp>();
      StringRef lockName = lock && lock.getSymName() ? *lock.getSymName() : "";
      SmallVector<Operation *> release;
      Operation *next = arm->getNextNode();
      for (; next && isa<arith::ConstantOp>(next); next = next->getNextNode())
        release.push_back(next);
      if (!next || !isa<AIEX::SetLockOp>(next) ||
          issueLockOfRelease(next) != lockName)
        continue;
      release.push_back(next);
      StringRef herd = setLockName(next);
      herd.consume_front("__air_herd_lock_");
      std::string rtpName = ("__air_herd_rtp_" + herd).str();
      // Back to the core's previous arm, its RTP write, or the block start.
      SmallVector<Operation *> descriptors;
      Operation *wait = nullptr;
      for (Operation *o = arm->getPrevNode(); o; o = o->getPrevNode()) {
        auto other = dyn_cast<AIEX::SetLockOp>(o);
        if (other && other->hasAttr("air.device_issue") &&
            other.getLock() == arm.getLock())
          break;
        auto rtp = dyn_cast<AIEX::NpuWriteRTPOp>(o);
        if (rtp && rtp.getBuffer() == rtpName)
          break;
        auto t = dyn_cast<AIEX::DMAConfigureTaskForOp>(o);
        auto l = t ? t->getAttrOfType<StringAttr>("air.device_issue_lock")
                   : StringAttr();
        if (l && l.getValue() == lockName)
          descriptors.push_back(o);
        else if (!descriptors.empty() && waits(o))
          wait = o;
      }
      if (!wait)
        continue;
      // The descriptors, then the token words and count written before the
      // arm, the arm and the release.
      SmallVector<Operation *> group(descriptors.rbegin(), descriptors.rend());
      Operation *first = arm;
      while (auto *prev = first->getPrevNode()) {
        if (!isa<AIEX::NpuMaskWrite32Op, arith::ConstantOp>(prev))
          break;
        first = prev;
      }
      for (Operation *o = first; o != arm; o = o->getNextNode())
        group.push_back(o);
      group.push_back(arm);
      group.append(release);
      llvm::SmallPtrSet<Operation *, 16> moving(group.begin(), group.end());
      for (Operation *o : group) {
        WalkResult r = o->walk([&](Operation *in) {
          for (Value v : in->getOperands()) {
            Operation *def = v.getDefiningOp();
            if (def && def->getBlock() == wait->getBlock() &&
                !moving.contains(def) && !def->isBeforeInBlock(wait))
              return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });
        if (r.wasInterrupted())
          return next->emitOpError("releases a core whose transfers are "
                                   "armed after a wait it may feed, and "
                                   "cannot be moved ahead of it");
      }
      for (Operation *o : group)
        o->moveBefore(wait);
    }
    return success();
  }

  // Lay out a launch's shim tasks so the control program never waits on a task
  // that depends on something issued after it, and bound how many tasks each
  // shim channel has in flight.
  //
  // A shim channel's task queue is a few entries deep and does not
  // backpressure: a push onto a full queue is lost unless the control program
  // first waits for a free slot. Either way a push can only go out once an
  // older task on that channel retires, so an older task must never depend on
  // a later push -- the launch hangs. How many pushes a channel takes before
  // that matters depends on the task sizes, so it is not a count to check.
  //
  // Feeds come out of the conversion channel-major -- every task for A, then
  // every task for B -- so A can use up its channel before B is fed at all,
  // and the cores wait on a B chunk that was never sent. They are woven
  // round-robin instead, and each channel's in-flight set is capped by awaiting
  // task i-limit before starting task i.
  //
  // air-to-std arms a launch's drains ahead of the inputs that drive their
  // producer, so that a drain is running before its producer emits. Past the
  // limit that is the same inversion: drain j cannot retire until the feeds
  // producing its data run, and those now come after it. So the drains ahead
  // of a burst are woven between its feeds in proportion to how far through
  // the burst each is. Drains between the feeds, and the drain awaits
  // air-to-std put in front of a feed that reads a drained region, are woven
  // with the feeds they precede. Every drain on a channel counts toward its
  // cap, which a drain-only launch gets too.
  //
  // Bursts without read-backs or middle drains that already fit the queue keep
  // their emission order and await structure unchanged. Read-backs need
  // ordering constraints even when every channel is below the queue limit.
  LogicalResult boundShimFeedBursts(ModuleOp module) {
    constexpr unsigned burstLimit = kShimFeedsInFlight;
    bool invalidSchedule = false;

    module.walk([&](AIE::RuntimeSequenceOp seq) {
      if (invalidSchedule)
        return;
      if (seq.getBody().empty())
        return;
      auto device = seq->getParentOfType<AIE::DeviceOp>();
      if (!device)
        return;
      bool multiWave = deviceHasMultiIterLaunch(device);
      // A core that starts shim tasks itself (device-issued transfers) issues
      // into the same channels and descriptors at times the control program
      // does not see, so its bursts are not known never to block.
      bool deviceIssued =
          seq.getBody()
              .walk([](Operation *op) {
                for (NamedAttribute a : op->getAttrs())
                  if (a.getName().getValue().starts_with("air.device_issue"))
                    return WalkResult::interrupt();
                return WalkResult::advance();
              })
              .wasInterrupted();

      // A feed whose position is already load-bearing is left alone, and fences
      // the burst it sits in: the paced/coalesced feeds are bounded by
      // synthesizeDoubleBufferedAwaits.
      auto channelDir = [&](AIEX::DMAConfigureTaskForOp cfg)
          -> std::optional<AIE::DMAChannelDir> {
        for (StringRef a :
             {air::attrs::PreserveShimDmaOrder, air::attrs::CoalescedShimFeed})
          if (cfg->hasAttr(a))
            return std::nullopt;
        auto allocOp = AIE::ShimDMAAllocationOp::getForSymbol(
            device, cfg.getAlloc().getLeafReference().getValue());
        if (!allocOp)
          return std::nullopt;
        return allocOp.getChannelDir();
      };
      auto isReorderable = [&](AIEX::DMAConfigureTaskForOp cfg) {
        return channelDir(cfg) == AIE::DMAChannelDir::MM2S;
      };
      // The shim channel a task runs on, named by the first symbol seen for
      // it: packet flows that share a channel share its queue.
      llvm::DenseMap<std::pair<Operation *, int64_t>, StringRef> nameOfChannel;
      auto channelOf = [&](AIEX::DMAConfigureTaskForOp cfg) -> StringRef {
        StringRef sym = cfg.getAlloc().getLeafReference().getValue();
        auto allocOp = AIE::ShimDMAAllocationOp::getForSymbol(device, sym);
        if (!allocOp)
          return sym;
        auto key = std::make_pair(allocOp.getTile().getDefiningOp(),
                                  (int64_t)allocOp.getChannelIndex() * 2 +
                                      (int64_t)allocOp.getChannelDir());
        return nameOfChannel.try_emplace(key, sym).first->second;
      };
      // A drain's position among the feeds is not load-bearing: air-to-std
      // armed it early, and any feed that reads it back is preceded by an
      // await of it.
      auto isDrain = [&](AIEX::DMAConfigureTaskForOp cfg) {
        return channelDir(cfg) == AIE::DMAChannelDir::S2MM;
      };
      // Whether `feed` reads what the drain `await` waits for wrote: the
      // await air-to-std put in front of a read-back. Unknown footprints
      // count as overlapping.
      auto guardsReadBack = [&](AIEX::DMAAwaitTaskOp await,
                                AIEX::DMAConfigureTaskForOp feed) {
        auto drain =
            await.getTask().getDefiningOp<AIEX::DMAConfigureTaskForOp>();
        if (!drain || channelDir(drain) != AIE::DMAChannelDir::S2MM)
          return false;
        bool overlap = false;
        drain.getBody().walk([&](AIE::DMABDOp w) {
          feed.getBody().walk([&](AIE::DMABDOp r) {
            if (w.getBuffer() == r.getBuffer() &&
                bdsIntersect(w, r).value_or(true))
              overlap = true;
          });
        });
        return overlap;
      };

      struct Unit {
        AIEX::DMAConfigureTaskForOp cfg;
        Operation *start;
        StringRef chan;
        // Drain awaits that must stay right in front of this feed: it reads
        // what those drains wrote (air-to-std put them there).
        SmallVector<Operation *> prefix = {};
        // Input position among feeds; for a drain, the following feed's index.
        unsigned pos = 0;
        unsigned round = 0;
        // Original channel index, used to preserve peer pacing frontiers.
        unsigned baseRound = 0;
        // Earliest slot after all feeds preceding this feed in the input.
        unsigned before = 0;
        unsigned slot = 0;
      };

      SmallVector<Block *> blocks;
      seq.getBody().walk([&](Block *b) { blocks.push_back(b); });
      for (Block *blk : blocks) {
        SmallVector<Unit> run;
        // Drains ahead of the run's first feed.
        SmallVector<Unit> drains;
        // Drains between feeds, or after the last feed.
        SmallVector<Unit> midDrains;
        SmallVector<Unit> pendingDrains;
        // Drain awaits waiting for the feed they guard.
        SmallVector<Operation *> pendingAwaits;
        llvm::SmallPtrSet<Operation *, 8> travelling;
        SmallVector<Operation *> staleFrees;

        // The times a task runs its descriptors: its constant repeat count plus
        // one. A run-time count (an operand, or a full ELF's repeat parameter,
        // where repeat_count only bounds it) is not known here and counts as
        // one.
        auto trips = [](const Unit &u) -> unsigned {
          AIEX::DMAConfigureTaskForOp cfg = u.cfg;
          auto start = dyn_cast_or_null<AIEX::DMAStartTaskOp>(u.start);
          if (cfg.getRepeatCountVal() ||
              (start && start.getRepeatParameterAttr()))
            return 1;
          return cfg.getRepeatCount() + 1;
        };

        // Cap one channel's in-flight set: before starting task i, await the
        // token from task i-burstLimit, which cannot have retired any later
        // than that. The await lands at `at(i)`.
        auto capChannel = [&](SmallVector<Unit> &chan,
                              function_ref<Operation *(unsigned)> at) {
          for (unsigned i = burstLimit; i < chan.size(); i++) {
            AIEX::DMAConfigureTaskForOp older = chan[i - burstLimit].cfg;
            // An MM2S task issues no completion token by default, so there
            // would be nothing to wait on.
            older.setIssueToken(true);
            Operation *where = at(i);
            OpBuilder b(where);
            auto await = AIEX::DMAAwaitTaskOp::create(b, where->getLoc(),
                                                      older.getResult());
            // The await also frees the BD, so the fire-and-free this task was
            // given at conversion would now be a second release. Erase those
            // only once the block walk is done -- they sit after the burst, so
            // erasing them here would pull the ground out from under the
            // iterator. A second await of the task is left to
            // awaitInChannelOrder, which keeps the first.
            (void)await;
            for (auto *u : older.getResult().getUsers())
              if (isa<AIEX::DMAFreeTaskOp>(u))
                staleFrees.push_back(u);
          }
        };

        // Lay the burst back down just before `fence`, round-robin over the
        // channels it feeds, then cap each channel's in-flight set. Each
        // channel keeps its own relative order -- the consumer ring depends on
        // it -- so the weave only changes how the channels are interleaved with
        // each other. A single-channel burst has nothing to weave and just gets
        // the cap.
        // Whether the run's feeds, added to the feeds started earlier in the
        // block and not yet awaited or freed (counted as awaitInChannelOrder
        // counts them), stay within each channel's queue. `first` is the
        // burst's first op. A nested op that starts, awaits or frees a task
        // makes the count unknown.
        auto feedsFitWithOpen = [&](Operation *first) {
          using Key = std::pair<int64_t, StringRef>;
          auto keyOf = [](AIEX::DMAConfigureTaskForOp cfg) -> Key {
            if (auto hw = shimChannelOf(cfg))
              return {*hw, StringRef()};
            return {-1, cfg.getAlloc().getLeafReference().getValue()};
          };
          llvm::MapVector<Key, llvm::SmallPtrSet<Operation *, 4>> open;
          for (Operation &o : *blk) {
            if (&o == first)
              break;
            if (o.getNumRegions()) {
              bool touches =
                  o.walk([](Operation *n) {
                     return isa<AIEX::DMAStartTaskOp, AIEX::DMAAwaitTaskOp,
                                AIEX::DMAFreeTaskOp>(n)
                                ? WalkResult::interrupt()
                                : WalkResult::advance();
                   }).wasInterrupted();
              if (touches)
                return false;
              continue;
            }
            Value task;
            if (auto st = dyn_cast<AIEX::DMAStartTaskOp>(&o))
              task = st.getTask();
            else if (auto aw = dyn_cast<AIEX::DMAAwaitTaskOp>(&o))
              task = aw.getTask();
            else if (auto fr = dyn_cast<AIEX::DMAFreeTaskOp>(&o))
              task = fr.getTask();
            auto cfg = task ? task.getDefiningOp<AIEX::DMAConfigureTaskForOp>()
                            : AIEX::DMAConfigureTaskForOp();
            if (!cfg || channelDir(cfg) != AIE::DMAChannelDir::MM2S)
              continue;
            if (isa<AIEX::DMAStartTaskOp>(&o))
              open[keyOf(cfg)].insert(cfg);
            else
              open[keyOf(cfg)].erase(cfg);
          }
          llvm::DenseMap<Key, unsigned> fresh;
          for (const Unit &u : run)
            fresh[keyOf(u.cfg)]++;
          return llvm::all_of(fresh, [&](auto &kv) {
            auto it = open.find(kv.first);
            unsigned before = it == open.end() ? 0 : it->second.size();
            return before + kv.second <= burstLimit;
          });
        };

        auto flush = [&](Operation *fence) {
          // Drain awaits after the run's last feed stay behind every feed.
          SmallVector<Operation *> trailing = std::move(pendingAwaits);
          pendingAwaits.clear();
          if (invalidSchedule)
            return;
          llvm::append_range(midDrains, pendingDrains);
          pendingDrains.clear();
          if (!fence)
            return;
          if (run.empty()) {
            // Drains with no feed after them in the block (a drain-only
            // launch): their producer needs nothing later in the sequence, so a
            // wait on an older drain always retires, and they are capped like
            // any other channel.
            bool feedAfter = false;
            for (Operation *o = fence; o && !feedAfter; o = o->getNextNode())
              o->walk([&](AIEX::DMAConfigureTaskForOp c) {
                if (channelDir(c) != AIE::DMAChannelDir::S2MM)
                  feedAfter = true;
              });
            if (feedAfter)
              return;
            llvm::MapVector<StringRef, SmallVector<Unit>> drainsByChan;
            for (const Unit &u : drains)
              drainsByChan[u.chan].push_back(u);
            for (auto &kv : drainsByChan)
              capChannel(kv.second, [&](unsigned i) {
                return kv.second[i].cfg.getOperation();
              });
            return;
          }
          // Slots 2*r and 2*r+1 are respectively before and after round r's
          // ordinary feeds. Emit early drains, ordinary feeds, late drains,
          // then read-back waits and their feeds. All constraints below use
          // this same order: an ordinary feed finishes issuing at slot 2*r+1,
          // an awaiting feed at slot 2*r+2. In particular, two awaiting feeds
          // cannot share a round if the later one's wait must follow the
          // earlier one's start.
          llvm::MapVector<StringRef, SmallVector<Unit>> byChan;
          bool readsBack = llvm::any_of(
              run, [](const Unit &u) { return !u.prefix.empty(); });
          // Where each feed falls in the burst, and the rounds it spans: the
          // share of its channel's bytes sent before it and by its end, on a
          // scale of the most trips any channel runs, or its trips if later.
          // Neither measure alone says what a task pairs with on another
          // channel (attention K/V repeated per query pass vs one task for
          // all passes; a big last task behind small ones), and counting wrong
          // puts a cap wait ahead of the feeds it needs. A run-time length or
          // repeat keeps trips; so do read-back bursts, the unit their
          // ordering constraints are stated in.
          llvm::DenseMap<Operation *, std::pair<unsigned, unsigned>> place;
          if (readsBack) {
            llvm::StringMap<unsigned> at;
            for (Unit &u : run) {
              unsigned &r = at[u.chan];
              place[u.cfg] = {r, trips(u)};
              r += trips(u);
            }
          } else {
            llvm::MapVector<StringRef, SmallVector<Unit *>> chans;
            for (Unit &u : run)
              chans[u.chan].push_back(&u);
            uint64_t scale = 1;
            for (auto &kv : chans) {
              uint64_t n = 0;
              for (Unit *u : kv.second)
                n += trips(*u);
              scale = std::max(scale, n);
            }
            auto bytesOf = [&](const Unit &u) -> std::optional<uint64_t> {
              AIEX::DMAConfigureTaskForOp cfg = u.cfg;
              auto start = dyn_cast_or_null<AIEX::DMAStartTaskOp>(u.start);
              if (cfg.getRepeatCountVal() ||
                  (start && start.getRepeatParameterAttr()))
                return std::nullopt;
              uint64_t b = 0;
              bool known = true;
              cfg.getBody().walk([&](AIE::DMABDOp bd) {
                auto len = bd.getConstantLen();
                if (!len || bd.getLengthParameterAttr())
                  known = false;
                else
                  b += uint64_t(*len) * bd.getBufferElementTypeWidthInBytes();
              });
              if (!known || !b)
                return std::nullopt;
              return b * trips(u);
            };
            for (auto &kv : chans) {
              SmallVector<uint64_t> w;
              for (Unit *u : kv.second) {
                auto b = bytesOf(*u);
                if (!b) {
                  w.clear();
                  break;
                }
                w.push_back(*b);
              }
              if (w.empty()) {
                unsigned r = 0;
                for (Unit *u : kv.second) {
                  place[u->cfg] = {r, trips(*u)};
                  r += trips(*u);
                }
                continue;
              }
              uint64_t total = 0;
              for (uint64_t v : w)
                total += v;
              // A task goes no earlier than its trips or its bytes say.
              uint64_t sofar = 0, tripsSoFar = 0;
              SmallVector<unsigned> at;
              for (auto [u, v] : llvm::zip_equal(kv.second, w)) {
                at.push_back(
                    std::max<uint64_t>(tripsSoFar, sofar * scale / total));
                sofar += v;
                tripsSoFar += trips(*u);
              }
              at.push_back(std::max<uint64_t>(tripsSoFar, scale));
              for (auto [i, u] : llvm::enumerate(kv.second))
                place[u->cfg] = {at[i], std::max(at[i + 1], at[i] + 1) - at[i]};
            }
          }
          auto spanOf = [&](const Unit &u) { return place[u.cfg].second; };
          unsigned rounds = 0;
          unsigned before = 0;
          unsigned deepestFeed = 0;
          for (Unit &u : run) {
            auto &ch = byChan[u.chan];
            unsigned r = place[u.cfg].first;
            if (!ch.empty())
              r = std::max(r, ch.back().round + spanOf(ch.back()));
            u.baseRound = ch.size();
            u.before = before;
            if (!u.prefix.empty())
              r = std::max(r, before / 2);
            u.round = r;
            before = std::max(before, 2 * r + (u.prefix.empty() ? 1 : 2));
            rounds = std::max(rounds, r + spanOf(u));
            ch.push_back(u);
            deepestFeed = std::max<unsigned>(deepestFeed, ch.size());
          }
          llvm::MapVector<StringRef, SmallVector<Unit>> drainsByChan;
          for (const Unit &u : drains)
            drainsByChan[u.chan].push_back(u);
          llvm::MapVector<StringRef, SmallVector<Unit>> allDrainsByChan =
              drainsByChan;
          for (const Unit &u : midDrains)
            allDrainsByChan[u.chan].push_back(u);
          unsigned deepestDrain = 0;
          for (auto &kv : drainsByChan)
            deepestDrain = std::max<unsigned>(deepestDrain, kv.second.size());
          bool weaveDrains = deepestDrain > burstLimit;
          if (deepestFeed <= burstLimit && !weaveDrains && !readsBack &&
              midDrains.empty()) {
            // Every task of the burst fits its channel's queue and nothing in
            // it waits, so the control program issues all of it without
            // blocking: the leading drains are running before anything at or
            // after the fence either way. Issue them after the feeds, so the
            // cores' first inputs do not queue behind the configuration of
            // every output. A sequence of several waves keeps each wave's
            // outputs ahead of its feeds (see the per-wave hoist), and so does
            // a sequence whose cores start shim tasks themselves. So do the
            // drains of a burst whose feeds, with those still open from
            // earlier in the block, would fill a channel's queue:
            // awaitInChannelOrder then waits ahead of a feed, which would be
            // ahead of the moved drains too.
            if (trailing.empty() && !multiWave && !deviceIssued &&
                !drains.empty() && feedsFitWithOpen(drains.front().cfg))
              for (const Unit &u : drains) {
                u.cfg->moveBefore(fence);
                u.start->moveBefore(fence);
              }
            return;
          }

          // Preserve peer feeds that the channel-index weave issued before
          // each pacing wait. An awaiting peer originally after the paced task
          // belongs to a later read-back phase; its producer boundary takes
          // precedence over its old channel index. Other peer inversions need
          // explicit ordering constraints, not a post-emission cap insertion.
          // Search each channel's ordered baseline to find its last such peer.
          // Store feed indices and round distances; no IR is moved yet.
          SmallVector<SmallVector<std::pair<unsigned, unsigned>>> capPeers(
              run.size());
          auto key = [&](const Unit &u, unsigned channel) -> uint64_t {
            return uint64_t(2 * u.baseRound + (u.prefix.empty() ? 0 : 1)) *
                       byChan.size() +
                   channel;
          };
          if (readsBack) {
            for (auto [channel, kv] : llvm::enumerate(byChan)) {
              for (unsigned i = burstLimit; i < kv.second.size(); i++) {
                const Unit &u = kv.second[i];
                for (auto [peerChannel, peer] : llvm::enumerate(byChan)) {
                  if (channel == peerChannel)
                    continue;
                  uint64_t at = key(u, channel);
                  unsigned peerIndex = peerChannel;
                  auto it = llvm::lower_bound(peer.second, at,
                                              [&](const Unit &p, uint64_t at) {
                                                return key(p, peerIndex) < at;
                                              });
                  // A channel's tasks have increasing input positions. At most
                  // one awaiting feed can occupy its final baseline round.
                  while (it != peer.second.begin()) {
                    const Unit &p = *--it;
                    if (!p.prefix.empty() &&
                        p.pos > kv.second[i - burstLimit].pos)
                      continue;
                    unsigned phase = u.prefix.empty() ? 0 : 1;
                    unsigned peerPhase = p.prefix.empty() ? 0 : 1;
                    unsigned distance =
                        phase > peerPhase ||
                                (phase == peerPhase && channel > peerChannel)
                            ? 0
                            : 1;
                    capPeers[u.pos].push_back({p.pos, distance});
                    break;
                  }
                }
              }
            }
            // Propagate the constraints below with channel order and read-back
            // producer boundaries. Every constraint has a nonnegative round
            // distance, so a change on the Nth pass means a positive cycle.
            // Channel order and the read-back bound only point to earlier
            // input positions. A peer constraint to a later position is a
            // preference taken from the channel-index weave, not a dependency
            // the IR states, and it is the only edge that can close a cycle.
            // So a cycle drops those and keeps the peers that precede the
            // paced task; any cycle left is a conflict to report.
            // The last read-back feed before each feed, in input order. Task i
            // of a channel is preceded by a wait on task i - burstLimit. That
            // wait goes after the read-back feed before task i - burstLimit,
            // and so after every feed before that read-back. Otherwise the host
            // blocks on a task whose job cannot run yet: it needs the read-back
            // data, or an earlier job still needs inputs issued after the wait.
            SmallVector<std::optional<unsigned>> readerBefore(run.size());
            std::optional<unsigned> lastReader;
            for (const Unit &u : run) {
              readerBefore[u.pos] = lastReader;
              if (!u.prefix.empty())
                lastReader = u.pos;
            }
            SmallVector<unsigned> startRound;
            for (const Unit &u : run)
              startRound.push_back(u.round);
            auto propagate = [&]() {
              for (Unit &u : run)
                u.round = startRound[u.pos];
              for (unsigned iteration = 0; iteration < run.size();
                   iteration++) {
                llvm::StringMap<unsigned> next;
                bool changed = false;
                before = 0;
                rounds = 0;
                for (Unit &u : run) {
                  unsigned r = std::max(u.round, next.lookup(u.chan));
                  u.before = before;
                  if (!u.prefix.empty())
                    r = std::max(r, before / 2);
                  for (auto [peer, distance] : capPeers[u.pos])
                    r = std::max(r, run[peer].round + distance);
                  if (u.baseRound >= burstLimit) {
                    const Unit &paced =
                        byChan[u.chan][u.baseRound - burstLimit];
                    if (auto reader = readerBefore[paced.pos])
                      r = std::max(r, run[*reader].round + 1);
                  }
                  changed |= r != u.round;
                  u.round = r;
                  next[u.chan] = r + spanOf(u);
                  before = std::max(before, 2 * r + (u.prefix.empty() ? 1 : 2));
                  rounds = std::max(rounds, r + spanOf(u));
                }
                if (!changed)
                  return true;
              }
              return false;
            };
            if (!propagate()) {
              for (unsigned pos = 0; pos < capPeers.size(); pos++)
                llvm::erase_if(capPeers[pos],
                               [pos](std::pair<unsigned, unsigned> e) {
                                 return e.first >= pos;
                               });
              if (!propagate()) {
                seq.emitError("cannot schedule shim DMA tasks: channel pacing "
                              "and read-back ordering form a cycle");
                invalidSchedule = true;
                return;
              }
            }
            for (auto &kv : byChan)
              for (Unit &u : kv.second)
                u = run[u.pos];
          }

          const unsigned endSlot = 2 * rounds;
          // Compute the first explicit await once. The second value is the
          // producer-feed boundary that any earlier synthetic await must also
          // respect. Channel-order normalization waits for older drains too.
          llvm::DenseMap<Value, std::pair<unsigned, unsigned>> firstAwaiter;
          for (const Unit &u : run)
            for (Operation *a : u.prefix)
              firstAwaiter.try_emplace(cast<AIEX::DMAAwaitTaskOp>(a).getTask(),
                                       2 * u.round + 1, u.before);

          // A middle drain may receive output from an earlier streaming feed.
          // Arm it before any new cap wait for such a feed. Store prefix minima
          // indexed by input position, so finding this deadline is linear in
          // the number of feeds and drains, not a scan per drain.
          SmallVector<unsigned> capBefore(run.size() + 1, endSlot);
          for (auto &kv : byChan) {
            const auto &ch = kv.second;
            for (unsigned i = burstLimit; i < ch.size(); i++) {
              unsigned pos = ch[i - burstLimit].pos + 1;
              unsigned slot = 2 * ch[i].round + (ch[i].prefix.empty() ? 0 : 1);
              capBefore[pos] = std::min(capBefore[pos], slot);
            }
          }
          for (unsigned i = 1; i < capBefore.size(); i++)
            capBefore[i] = std::min(capBefore[i], capBefore[i - 1]);

          // The channels of a burst share the streams that feed them, so a
          // channel's drains cannot finish unless the other channels' first
          // drains are armed too. When an await of a woven leading drain
          // follows, every channel's first burstLimit leading drains are armed
          // before it, or the cap waits of one channel would block on tiles
          // that the others cannot produce yet. It is a preference, like the
          // cap bound below: it gives way to a channel's own producer boundary.
          unsigned leadingDeadline = endSlot;
          if (readsBack && weaveDrains)
            for (auto &kv : allDrainsByChan)
              for (Unit d : kv.second)
                if (auto it = firstAwaiter.find(d.cfg.getResult());
                    it != firstAwaiter.end())
                  leadingDeadline = std::min(leadingDeadline, it->second.first);
          // Position of each drain in its channel, for ordering within a slot.
          llvm::DenseMap<Operation *, unsigned> drainIndex;

          SmallVector<SmallVector<Unit>> drainsAt(endSlot + 1);
          for (auto &kv : allDrainsByChan) {
            auto &ds = kv.second;
            auto leadingIt = drainsByChan.find(kv.first);
            unsigned leading =
                leadingIt == drainsByChan.end() ? 0 : leadingIt->second.size();
            SmallVector<unsigned> upper(ds.size(), endSlot);
            SmallVector<unsigned> feedUpper(ds.size(), endSlot);
            SmallVector<unsigned> producerBefore(ds.size(), 0);
            // Propagate await deadlines and producer boundaries over leading
            // and middle drains together, in reverse channel order. An await
            // of a later drain also waits for all older drains on that channel.
            unsigned awaitSlot = endSlot, feedBoundary = 0;
            for (unsigned j = ds.size(); j-- > 0;) {
              if (auto it = firstAwaiter.find(ds[j].cfg.getResult());
                  it != firstAwaiter.end() && it->second.first <= awaitSlot) {
                awaitSlot = it->second.first;
                feedBoundary = it->second.second;
              }
              upper[j] = awaitSlot;
              producerBefore[j] = feedBoundary;
              // A feed's cap wait may need a later drain armed, but nothing
              // in the IR says it does. Keep that bound apart: it holds when
              // the drain's own constraints leave room, and gives way when
              // they do not.
              feedUpper[j] = upper[j];
              if (readsBack && j >= leading)
                feedUpper[j] = std::min(feedUpper[j], capBefore[ds[j].pos]);
              if (j + 1 < ds.size()) {
                upper[j] = std::min(upper[j], upper[j + 1]);
                feedUpper[j] = std::min(feedUpper[j], feedUpper[j + 1]);
              }
            }
            for (unsigned j = 0;
                 j < std::min<unsigned>(
                         {leading, (unsigned)burstLimit, (unsigned)ds.size()});
                 j++) {
              feedUpper[j] = std::min(feedUpper[j], leadingDeadline);
            }
            unsigned previous = 0;
            for (unsigned j = 0; j < ds.size(); j++) {
              Unit &u = ds[j];
              drainIndex[u.cfg.getOperation()] = j;
              unsigned target = 0, lower = previous, spread = 0;
              if (j < leading) {
                if (weaveDrains) {
                  // Retain the proportional leading-drain weave. Its pacing
                  // lower bound assumes drains consume feeds evenly; read-back
                  // producer boundaries below must never be weakened by it.
                  target = 2 * (j * rounds / leading);
                  if (j >= burstLimit) {
                    unsigned afterProducer = llvm::divideCeil(
                        (j - burstLimit + 1) * rounds, leading);
                    spread = 2 * afterProducer;
                  }
                }
              } else {
                target = u.pos < run.size() ? 2 * run[u.pos].round : endSlot;
              }
              if (j >= burstLimit)
                lower = std::max(lower, producerBefore[j - burstLimit]);
              // Resolve both bounds before moving IR. A drain cap can require
              // the late slot in a round; clamping it to an early slot would
              // put a blocking wait ahead of the inputs producing that drain.
              unsigned bound = lower <= feedUpper[j] ? feedUpper[j] : upper[j];
              u.slot = std::max(lower, std::min(target, bound));
              // The spread of the leading drains over the rounds is a
              // preference. It holds only where an await of the drain, or the
              // producer bound above, leaves room for it.
              if (spread <= bound)
                u.slot = std::max(u.slot, spread);
              if (u.slot > upper[j]) {
                u.cfg.emitError(
                    "cannot schedule shim DMA tasks: channel pacing conflicts "
                    "with read-back or streaming-drain ordering");
                invalidSchedule = true;
                return;
              }
              previous = u.slot;
              // Leading drains that were not woven already precede every feed.
              if (j >= leading || weaveDrains)
                drainsAt[u.slot].push_back(u);
            }
          }

          // Within a slot the channels take turns, one drain index at a time:
          // each cap wait then follows the same-index drain of every channel.
          for (auto &at : drainsAt)
            llvm::stable_sort(at, [&](Unit a, Unit b) {
              return drainIndex[a.cfg.getOperation()] <
                     drainIndex[b.cfg.getOperation()];
            });

          llvm::StringMap<unsigned> cursor;
          for (unsigned slot = 0; slot <= endSlot; slot++) {
            for (const Unit &u : drainsAt[slot]) {
              u.cfg->moveBefore(fence);
              u.start->moveBefore(fence);
            }
            if (slot == endSlot)
              break;
            for (auto &kv : byChan) {
              unsigned &cur = cursor[kv.first];
              if (cur >= kv.second.size())
                continue;
              const Unit &u = kv.second[cur];
              if (2 * u.round + (u.prefix.empty() ? 0 : 1) != slot)
                continue;
              cur++;
              for (Operation *a : u.prefix)
                a->moveBefore(fence);
              u.cfg->moveBefore(fence);
              u.start->moveBefore(fence);
            }
          }
          for (Operation *a : trailing)
            a->moveBefore(fence);
          for (auto &kv : byChan)
            capChannel(kv.second, [&](unsigned i) {
              return kv.second[i].cfg.getOperation();
            });
          // Free a drain's BD before configuring its replacement.
          for (auto &kv : allDrainsByChan)
            capChannel(kv.second, [&](unsigned i) {
              return kv.second[i].cfg.getOperation();
            });
        };

        // The single start of `cfg` in this block, or null if it has none or
        // several (then it is not a plain single-shot task).
        auto singleStart = [&](AIEX::DMAConfigureTaskForOp cfg) -> Operation * {
          Operation *start = nullptr;
          for (auto *u : cfg.getResult().getUsers()) {
            if (!isa<AIEX::DMAStartTaskOp>(u) || u->getBlock() != blk)
              continue;
            if (start)
              return nullptr;
            start = u;
          }
          return start;
        };
        auto reset = [&]() {
          run.clear();
          drains.clear();
          midDrains.clear();
          pendingDrains.clear();
        };

        // Walk the block, growing a run of reorderable feeds, led by the drains
        // ahead of it. Anything that is not such a task and is not pure ends
        // it: an await, a free, an RTP write, a lock set, a PDI load -- each is
        // an ordering point, and a burst only exists between them. Drains
        // between the feeds stay in the burst, and so do the drain awaits in
        // front of a feed that reads a drained region: ending the burst there
        // would leave the other channels' feeds behind every task before it.
        // Pure ops (the arith chain narrowing a runtime length or offset) are
        // transparent; moving a task above its operands is repaired by the
        // rematerialization pass below, which is there for exactly this.
        for (Operation &o : llvm::make_early_inc_range(*blk)) {
          if (invalidSchedule)
            break;
          if (auto await = dyn_cast<AIEX::DMAAwaitTaskOp>(&o)) {
            if (travelling.contains(&o)) {
              pendingAwaits.push_back(&o);
              continue;
            }
            // A drain await in front of a feed that reads the drain's region
            // travels with that feed; any other await is an ordering point.
            // The awaits in front of a feed go together: they are for the
            // drains it reads.
            SmallVector<AIEX::DMAAwaitTaskOp> group = {await};
            Operation *next = o.getNextNode();
            while (next && (isMemoryEffectFree(next) ||
                            isa<AIEX::DMAAwaitTaskOp>(next))) {
              if (auto a = dyn_cast<AIEX::DMAAwaitTaskOp>(next))
                group.push_back(a);
              next = next->getNextNode();
            }
            auto feed = dyn_cast_or_null<AIEX::DMAConfigureTaskForOp>(next);
            if (feed && singleStart(feed) && isReorderable(feed) &&
                llvm::any_of(group, [&](AIEX::DMAAwaitTaskOp a) {
                  return guardsReadBack(a, feed);
                })) {
              for (AIEX::DMAAwaitTaskOp a : group)
                travelling.insert(a);
              pendingAwaits.push_back(&o);
              continue;
            }
          }
          if (auto cfg = dyn_cast<AIEX::DMAConfigureTaskForOp>(&o)) {
            Operation *start = singleStart(cfg);
            StringRef chan = channelOf(cfg);
            if (start && isDrain(cfg)) {
              (run.empty() ? drains : pendingDrains)
                  .push_back({cfg, start, chan, {}, (unsigned)run.size()});
              continue;
            }
            if (start && isReorderable(cfg)) {
              llvm::append_range(midDrains, pendingDrains);
              pendingDrains.clear();
              run.push_back({cfg, start, chan, std::move(pendingAwaits),
                             (unsigned)run.size()});
              pendingAwaits.clear();
              continue;
            }
            flush(&o);
            reset();
            continue;
          }
          if (isa<AIEX::DMAStartTaskOp>(&o)) {
            // The start of a task already in the run travels with its
            // configure and does not break the burst; any other start does.
            auto owns = [&](const Unit &u) { return u.start == &o; };
            if (llvm::any_of(run, owns) || llvm::any_of(drains, owns) ||
                llvm::any_of(pendingDrains, owns))
              continue;
            flush(&o);
            reset();
            continue;
          }
          if (isMemoryEffectFree(&o))
            continue;
          flush(&o);
          reset();
        }
        if (blk->mightHaveTerminator())
          flush(blk->getTerminator());
        reset();
        for (Operation *f : staleFrees)
          f->erase();
      }
    });
    return failure(invalidSchedule);
  }

  // Frees each task configured inside a runtime loop or condition right after
  // its await, unless a free of it already follows the await, in the same
  // block or after an op enclosing the await.
  // aie-lower-dynamic-bd-pool draws the BD ids of such tasks from a runtime
  // pool that only dma_free_task returns them to; an await there only
  // synchronizes. The await guarantees the task has completed, so the free is
  // safe. Tasks at the top level of the sequence get their ids at compile time,
  // and the await releases those.
  void releaseAwaitedTasks(ModuleOp module) {
    module.walk([&](AIEX::DMAAwaitTaskOp await) {
      Value task = await.getTask();
      Operation *cfg = task.getDefiningOp();
      // A carried task (an iter_arg or a loop's result) was configured in the
      // loop: its ids are the runtime pool's.
      if (!isCarriedTask(task) &&
          (!cfg ||
           isa<AIE::RuntimeSequenceOp, func::FuncOp>(cfg->getParentOp())))
        return;
      for (Operation *u : task.getUsers()) {
        if (!isa<AIEX::DMAFreeTaskOp>(u))
          continue;
        Operation *anc = u->getBlock()->findAncestorOpInBlock(*await);
        if (anc && anc->isBeforeInBlock(u))
          return;
      }
      OpBuilder after(await->getBlock(), std::next(await->getIterator()));
      AIEX::DMAFreeTaskOp::create(after, await.getLoc(), task);
    });
  }

  // Two `scf.if`s of a runtime sequence on one condition, whose bodies only
  // feed shim channels -- each its own channels -- issue one after the other:
  // the second's tasks wait behind the first's queue-depth awaits, so the
  // consumers of its channels idle until the first's are nearly done (two
  // columns' runtime-length feeds, say). Merge them, their tasks alternating,
  // each if's own order kept. Feeds between the two, on other channels, move
  // ahead of the first.
  void interleaveSiblingFeedIfs(ModuleOp module) {
    auto device = [&](Operation *op) {
      return op->getParentOfType<AIE::DeviceOp>();
    };
    auto isFeed = [&](AIEX::DMAConfigureTaskForOp cfg) {
      auto alloc = AIE::ShimDMAAllocationOp::getForSymbol(
          device(cfg), cfg.getAlloc().getLeafReference().getValue());
      return alloc && alloc.getChannelDir() == AIE::DMAChannelDir::MM2S;
    };
    auto channelOf = [&](AIEX::DMAConfigureTaskForOp cfg) -> int64_t {
      return *shimChannelOf(cfg);
    };
    // The channels of `ops`, if they are all feed tasks configured among
    // them, those tasks' starts, awaits and frees, or pure.
    auto feedChannels = [&](iterator_range<Block::iterator> ops,
                            llvm::SmallDenseSet<int64_t> &chans) -> bool {
      llvm::SmallPtrSet<Operation *, 16> cfgs;
      for (Operation &o : ops) {
        if (auto cfg = dyn_cast<AIEX::DMAConfigureTaskForOp>(&o)) {
          if (!isFeed(cfg))
            return false;
          chans.insert(channelOf(cfg));
          cfgs.insert(cfg);
          continue;
        }
        Value task;
        if (auto st = dyn_cast<AIEX::DMAStartTaskOp>(&o))
          task = st.getTask();
        else if (auto aw = dyn_cast<AIEX::DMAAwaitTaskOp>(&o))
          task = aw.getTask();
        else if (auto fr = dyn_cast<AIEX::DMAFreeTaskOp>(&o))
          task = fr.getTask();
        if (task) {
          if (!cfgs.contains(task.getDefiningOp()))
            return false;
          continue;
        }
        if (isa<scf::YieldOp>(&o) || isMemoryEffectFree(&o))
          continue;
        return false;
      }
      return true;
    };
    // Whether x and y are the same value: the same, or made by the same pure
    // op from the same values.
    std::function<bool(Value, Value, int)> same = [&](Value x, Value y,
                                                      int depth) {
      if (x == y)
        return true;
      Operation *dx = x.getDefiningOp(), *dy = y.getDefiningOp();
      if (!dx || !dy || depth > 6 || !isMemoryEffectFree(dx) ||
          dx->getName() != dy->getName() || dx->getAttrs() != dy->getAttrs() ||
          dx->getNumOperands() != dy->getNumOperands() || dx->getNumRegions() ||
          dy->getNumRegions() || x.getType() != y.getType() ||
          cast<OpResult>(x).getResultNumber() !=
              cast<OpResult>(y).getResultNumber())
        return false;
      for (auto [ox, oy] : llvm::zip(dx->getOperands(), dy->getOperands()))
        if (!same(ox, oy, depth + 1))
          return false;
      return true;
    };
    auto feedIf = [&](scf::IfOp i, llvm::SmallDenseSet<int64_t> &chans) {
      return i.getNumResults() == 0 &&
             (i.getElseRegion().empty() ||
              llvm::hasSingleElement(i.elseBlock()->getOperations())) &&
             feedChannels(*i.thenBlock(), chans);
    };
    module.walk([&](AIE::RuntimeSequenceOp seq) {
      SmallVector<Block *> blocks;
      seq.getBody().walk([&](Block *b) { blocks.push_back(b); });
      for (Block *blk : blocks) {
        for (bool changed = true; changed;) {
          changed = false;
          for (Operation &o : *blk) {
            auto a = dyn_cast<scf::IfOp>(&o);
            llvm::SmallDenseSet<int64_t> chA, chB;
            if (!a || !feedIf(a, chA))
              continue;
            // The next if on the same condition, past feeds only: an await
            // there would wait ahead of a's feeds once moved.
            Operation *n = a->getNextNode();
            Operation *firstBetween = n;
            scf::IfOp b;
            for (; n; n = n->getNextNode()) {
              if (isa<AIEX::DMAAwaitTaskOp, AIEX::DMAFreeTaskOp>(n))
                break;
              if (auto i = dyn_cast<scf::IfOp>(n)) {
                if (same(i.getCondition(), a.getCondition(), 0) &&
                    feedIf(i, chB))
                  b = i;
                break;
              }
            }
            if (!b ||
                !feedChannels(llvm::make_range(firstBetween->getIterator(),
                                               b->getIterator()),
                              chB) ||
                llvm::any_of(chA, [&](int64_t c) { return chB.contains(c); }))
              continue;
            // The ops between, ahead of a.
            SmallVector<Operation *> between;
            for (Operation *x = firstBetween; x != b; x = x->getNextNode())
              between.push_back(x);
            for (Operation *x : between)
              x->moveBefore(a);
            // Each body as tasks: the ops up to and including a start.
            auto units = [](Block *body) {
              SmallVector<SmallVector<Operation *>> us(1);
              for (Operation &x : body->without_terminator()) {
                us.back().push_back(&x);
                if (isa<AIEX::DMAStartTaskOp>(&x))
                  us.emplace_back();
              }
              return us;
            };
            auto ua = units(a.thenBlock()), ub = units(b.thenBlock());
            Operation *yield = a.thenBlock()->getTerminator();
            for (size_t i = 0; i < std::max(ua.size(), ub.size()); ++i)
              for (auto *us : {&ua, &ub})
                if (i < us->size())
                  for (Operation *x : (*us)[i])
                    x->moveBefore(yield);
            b->erase();
            changed = true;
            break;
          }
        }
      }
    });
  }

  // A feed freed without an await gives its descriptor back while it may still
  // be queued on its channel, and the run-time BD pool hands out the id
  // returned last: the next configure on the tile rewrites the descriptor
  // under the queued task, which then moves the next task's data (a loop's
  // feeds swapping descriptors, or a phase loop's weight stream reading the
  // next phase's offset). Straight-line code frees at the launch end, but in a
  // loop body the free follows its start.
  //
  // A loop with a constant trip count is unrolled, and a feed keeps its
  // descriptor through the next trip, at whose end it is awaited and freed (a
  // feed of the last trip, to the end of the sequence, as in straight-line
  // code). (Awaiting it in its own trip would block the control program on a
  // transfer whose consumer may need the next trip's feeds.) In a loop that
  // stays -- a run-time trip count -- the feed is awaited before its free.
  // So does one whose unrolled trips would hold more descriptors at once than
  // a shim tile has (see protectLoopFeedDescriptors).
  static bool freesUnawaited(Operation *op) {
    bool found = false;
    op->walk([&](AIEX::DMAFreeTaskOp free) {
      auto cfg = free.getTask().getDefiningOp<AIEX::DMAConfigureTaskForOp>();
      if (cfg && llvm::none_of(cfg.getResult().getUsers(), [](Operation *u) {
            return isa<AIEX::DMAAwaitTaskOp>(u);
          }))
        found = true;
    });
    return found;
  }

  // The descriptors the tasks of `seq` hold at once on each shim tile, in
  // program order: a task holds its BDs from its configure until it is
  // awaited or freed. A loop that stays is followed through one trip, its
  // feeds being awaited in the trip. Returns the first task that takes a tile
  // past its descriptors, or null.
  static AIEX::DMAConfigureTaskForOp
  firstTaskPastShimBDs(AIE::RuntimeSequenceOp seq) {
    auto device = seq->getParentOfType<AIE::DeviceOp>();
    if (!device)
      return {};
    unsigned budget =
        device.getTargetModel().getNumBDs(AIE::AIETileType::ShimNOCTile);
    auto bdsOf = [](AIEX::DMAConfigureTaskForOp cfg) {
      unsigned n = 0;
      cfg.walk([&](AIE::DMABDOp) { ++n; });
      return n;
    };
    llvm::DenseMap<int64_t, unsigned> held;
    llvm::DenseSet<Operation *> released;
    AIEX::DMAConfigureTaskForOp past;
    seq.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (auto cfg = dyn_cast<AIEX::DMAConfigureTaskForOp>(op)) {
        if (auto hw = shimChannelOf(cfg)) {
          // (tile, direction, channel): see shimChannelOf
          unsigned &n = held[*hw / 128];
          n += bdsOf(cfg);
          if (n > budget) {
            past = cfg;
            return WalkResult::interrupt();
          }
        }
        return WalkResult::skip();
      }
      Value task;
      if (auto aw = dyn_cast<AIEX::DMAAwaitTaskOp>(op))
        task = aw.getTask();
      else if (auto fr = dyn_cast<AIEX::DMAFreeTaskOp>(op))
        task = fr.getTask();
      auto cfg = task ? task.getDefiningOp<AIEX::DMAConfigureTaskForOp>()
                      : AIEX::DMAConfigureTaskForOp();
      if (cfg && released.insert(cfg).second)
        if (auto hw = shimChannelOf(cfg))
          held[*hw / 128] -= bdsOf(cfg);
      return WalkResult::advance();
    });
    return past;
  }

  // Unrolled loops whose trips hold more descriptors at once than a shim tile
  // has are left rolled: the sequence is protected on a copy, and if a task
  // takes a tile past its descriptors there, the innermost loop it was
  // unrolled from stays a loop in the next attempt (then the next one out,
  // if that is not enough).
  void protectLoopFeedDescriptors(ModuleOp module) {
    SmallVector<AIE::RuntimeSequenceOp> seqs;
    module.walk([&](AIE::RuntimeSequenceOp seq) { seqs.push_back(seq); });
    for (auto seq : seqs) {
      if (seq.getBody().empty())
        continue;
      // Name the loops, so that a copy's loops are known by the original's.
      int64_t nextName = 0;
      seq.walk([&](scf::ForOp f) {
        f->setAttr(
            "air.feed_loop",
            IntegerAttr::get(IntegerType::get(f.getContext(), 64), nextName++));
      });
      llvm::DenseSet<int64_t> rolled;
      while (true) {
        OpBuilder b(seq);
        auto copy = cast<AIE::RuntimeSequenceOp>(b.clone(*seq));
        std::optional<int64_t> keep = protectSequence(copy, rolled);
        if (keep && rolled.insert(*keep).second) {
          copy->erase();
          continue;
        }
        seq->erase();
        seq = copy;
        break;
      }
      seq.walk([](scf::ForOp f) { f->removeAttr("air.feed_loop"); });
    }
  }

  // protectLoopFeedDescriptors on one sequence, leaving the loops named in
  // `rolled` as loops. Returns the name of the innermost loop not yet kept
  // rolled that was unrolled into the first task that takes a shim tile past
  // its descriptors, if any.
  std::optional<int64_t>
  protectSequence(AIE::RuntimeSequenceOp seq,
                  const llvm::DenseSet<int64_t> &rolled) {
    constexpr int64_t maxUnrolledTrips = 256;
    // Mark the frees in loops: their clones keep the mark.
    seq.walk([&](AIEX::DMAFreeTaskOp free) {
      if (free->getParentOfType<LoopLikeOpInterface>())
        free->setAttr("air.loop_free", UnitAttr::get(free->getContext()));
    });
    int64_t nextLoopId = 1;
    for (bool changed = true; changed;) {
      changed = false;
      SmallVector<scf::ForOp> loops;
      seq.walk([&](scf::ForOp f) { loops.push_back(f); }); // innermost first
      for (auto f : loops) {
        auto trips = f.getStaticTripCount();
        // A loop whose count folded to zero (once an outer loop is unrolled:
        // a causal attention's blocks before the diagonal, in its first
        // program) runs no trip: its results are its initial values.
        // (loopUnrollFull leaves such a loop in place, and it would be found
        // again on every round.)
        if (trips && trips->isZero()) {
          f.replaceAllUsesWith(f.getInitArgs());
          f.erase();
          changed = true;
          break;
        }
        auto name = f->getAttrOfType<IntegerAttr>("air.feed_loop");
        if (!trips || trips->getSExtValue() > maxUnrolledTrips ||
            !freesUnawaited(f) || (name && rolled.contains(name.getInt())))
          continue;
        // Each op cloned for trip t of this loop carries (loop, t); an
        // outer loop unrolled later overwrites it, so in the end an op
        // names the outermost unrolled trip it belongs to. A loop unrolled
        // after an outer one (its trip count a select on the outer index,
        // folded only then) is inside a trip already: its ops keep it.
        int64_t loopId = nextLoopId++;
        bool inTrip = f->hasAttr("air.unrolled_trip");
        auto annotate = [&](unsigned t, Operation *op, OpBuilder b) {
          // The names of the loops each op was unrolled from, innermost
          // first: the names are in post-order, so of the loops around an op
          // an inner one has the smaller name, whatever order they unroll in.
          if (name)
            op->walk([&](Operation *o) {
              SmallVector<Attribute> loops;
              if (auto a = o->getAttrOfType<ArrayAttr>("air.unrolled_loops"))
                loops.assign(a.begin(), a.end());
              loops.push_back(name);
              llvm::sort(loops, [](Attribute x, Attribute y) {
                return cast<IntegerAttr>(x).getInt() <
                       cast<IntegerAttr>(y).getInt();
              });
              o->setAttr("air.unrolled_loops", b.getArrayAttr(loops));
            });
          if (inTrip)
            return;
          op->walk([&](Operation *o) {
            o->setAttr("air.unrolled_trip",
                       b.getI64IntegerAttr((loopId << 20) | t));
          });
        };
        Operation *parent = f->getParentOp();
        if (trips->getZExtValue() > 1 ? succeeded(loopUnrollByFactor(
                                            f, trips->getZExtValue(), annotate))
                                      : succeeded(loopUnrollFull(f))) {
          // Fold what the trips' constants decide (a phase's tile count is
          // a select on the phase index): the loops inside then have
          // constant trip counts of their own.
          SmallVector<Operation *> arith;
          parent->walk([&](Operation *op) {
            if (isa<arith::ArithDialect>(op->getDialect()))
              arith.push_back(op);
          });
          GreedyRewriteConfig fold;
          fold.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
          (void)applyOpPatternsGreedily(arith, FrozenRewritePatternSet(), fold);
          changed = true;
          break;
        }
      }
    }
    // The unrolled trips' guards are constants now.
    SmallVector<Operation *> guards;
    seq.walk([&](Operation *op) {
      if (isa<arith::ArithDialect>(op->getDialect()) || isa<scf::IfOp>(op))
        guards.push_back(op);
    });
    RewritePatternSet patterns(seq->getContext());
    scf::IfOp::getCanonicalizationPatterns(patterns, seq->getContext());
    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
    (void)applyOpPatternsGreedily(guards, std::move(patterns), config);

    Block &top = seq.getBody().front();
    Operation *end = &top.back();
    if (!end->hasTrait<OpTrait::IsTerminator>())
      end = nullptr;
    llvm::DenseMap<Operation *, Operation *> movedAfter;
    seq.walk([&](AIEX::DMAFreeTaskOp free) {
      if (!free->hasAttr("air.loop_free"))
        return;
      free->removeAttr("air.loop_free");
      auto cfg = free.getTask().getDefiningOp<AIEX::DMAConfigureTaskForOp>();
      if (!cfg || llvm::any_of(cfg.getResult().getUsers(), [](Operation *u) {
            return isa<AIEX::DMAAwaitTaskOp>(u);
          }))
        return;
      if (free->getBlock() == &top) {
        // The end of a trip proves nothing about its feeds, so the
        // descriptor is held through the next trip of the outermost
        // unrolled loop it came from (the next wave of the decode, say) and
        // given back at that trip's end, once the feed is awaited -- which
        // by then waits for nothing in practice, and does not hold up the
        // next trip's feeds behind this one's consumers. A feed of the last
        // trip keeps its descriptor to the end, as in straight-line code. A
        // trip ends after its last tagged op; the ops between (an inner
        // unroll's index arithmetic, say) carry no tag.
        Operation *nextEnd = nullptr;
        if (auto tr = free->getAttrOfType<IntegerAttr>("air.unrolled_trip")) {
          int64_t next = tr.getInt() + 1; // (loop << 20) | trip
          for (Operation *o = free->getNextNode(); o; o = o->getNextNode())
            if (auto ot = o->getAttrOfType<IntegerAttr>("air.unrolled_trip"))
              if (ot.getInt() == next)
                nextEnd = o;
        }
        if (!nextEnd) {
          if (end)
            free->moveBefore(end);
          else
            free->moveBefore(&top, top.end());
          return;
        }
        // After the ones moved there before it: in program order.
        Operation *&after = movedAfter[nextEnd];
        free->moveAfter(after ? after : nextEnd);
        after = free;
        cfg.setIssueToken(true);
        OpBuilder b(free);
        AIEX::DMAAwaitTaskOp::create(b, free.getLoc(), cfg.getResult());
        return;
      }
      if (cfg->getBlock() != free->getBlock())
        return;
      cfg.setIssueToken(true);
      OpBuilder b(free);
      AIEX::DMAAwaitTaskOp::create(b, free.getLoc(), cfg.getResult());
    });
    // The innermost loop the task was unrolled from that is not kept rolled
    // already: an outer loop left rolled would leave the loops inside it,
    // whose counts may depend on its index (a causal attention's key blocks
    // before the diagonal, per program), with run-time counts, which a
    // static instruction stream cannot hold.
    std::optional<int64_t> keep;
    if (auto past = firstTaskPastShimBDs(seq))
      if (auto loops = past->getAttrOfType<ArrayAttr>("air.unrolled_loops"))
        for (Attribute a : loops)
          if (!rolled.contains(cast<IntegerAttr>(a).getInt())) {
            keep = cast<IntegerAttr>(a).getInt();
            break;
          }
    seq.walk([](Operation *o) {
      o->removeAttr("air.unrolled_trip");
      o->removeAttr("air.unrolled_loops");
    });
    return keep;
  }

  // Repair dominance after the pass's reordering. Every hoist moves a
  // configure task or an RTP write past other ops, and a runtime access
  // pattern brings along the small arith chain that narrows a sequence
  // argument into the BD's i32 length or offset. That chain is pure and
  // rooted at block arguments, so re-materializing it at the moved use is
  // sound -- and is the only option, since the hoists are ordering decisions
  // that cannot be undone. A chain reaching anything impure is left alone and
  // will be caught by the verifier rather than silently miscompiled.
  void repairDominance(ModuleOp module) {
    module.walk([&](AIE::RuntimeSequenceOp seq) {
      if (seq.getBody().empty())
        return;
      // As for the RTP hoist: rolled, the ops that moved are in the loop
      // body, not the sequence's entry block.
      SmallVector<Block *> blocks;
      seq.getBody().walk([&](Block *b) { blocks.push_back(b); });
      for (Block *blkPtr : blocks) {
        Block &blk = *blkPtr;
        llvm::DenseSet<Operation *> seen;
        // Clone `v`'s defining chain immediately before `user`, returning the
        // re-materialized value, or null if any step is not safely clonable.
        std::function<Value(Value, Operation *)> rematerialize =
            [&](Value v, Operation *user) -> Value {
          Operation *def = v.getDefiningOp();
          if (!def || def->getBlock() != &blk || seen.contains(def))
            return v;
          if (!isMemoryEffectFree(def) || def->getNumResults() != 1)
            return Value();
          SmallVector<Value> operands;
          for (Value o : def->getOperands()) {
            Value r = rematerialize(o, user);
            if (!r)
              return Value();
            operands.push_back(r);
          }
          OpBuilder b(user);
          Operation *cloned = b.clone(*def);
          cloned->setOperands(operands);
          seen.insert(cloned);
          return cloned->getResult(0);
        };
        for (Operation &o : blk) {
          SmallVector<OpOperand *> uses;
          for (OpOperand &u : o.getOpOperands())
            uses.push_back(&u);
          o.walk([&](Operation *nested) {
            for (OpOperand &u : nested->getOpOperands())
              uses.push_back(&u);
          });
          for (OpOperand *u : uses) {
            Operation *def = u->get().getDefiningOp();
            if (!def || def->getBlock() != &blk || seen.contains(def))
              continue;
            if (Value r = rematerialize(u->get(), &o))
              u->set(r);
          }
          seen.insert(&o);
        }
      }
    });
  }

  // A channel's feeds that continue one another in host memory -- a weight
  // stream laid out in consumption order, issued as one task a phase -- are
  // one task. The shim channel's task queue holds a few tasks and the
  // control program waits for room before each push: a stream of more tasks
  // than that, issued ahead of the feeds its later phases' consumers wait
  // for, blocks the control program before those feeds go out.
  void mergeContiguousFeeds(ModuleOp module) {
    module.walk([&](AIE::RuntimeSequenceOp seq) {
      if (seq.getBody().empty())
        return;
      auto device = seq->getParentOfType<AIE::DeviceOp>();
      if (!device)
        return;
      // The shim channels that source packet flows: each task there is one
      // packet, its end the end of a BD on the receiving side, so the tasks
      // stay apart.
      auto isFeed = [&](AIEX::DMAConfigureTaskForOp cfg) {
        auto alloc = AIE::ShimDMAAllocationOp::getForSymbol(
            device, cfg.getAlloc().getLeafReference().getValue());
        return alloc && alloc.getChannelDir() == AIE::DMAChannelDir::MM2S &&
               !sourcesPacketFlow(device, alloc);
      };
      // The task's one linear BD with a constant range, run once, else null.
      // (A repeated task sends its range several times in a row, and a run-time
      // offset or length is not in the BD's constant range.)
      auto linearBd = [](AIEX::DMAConfigureTaskForOp cfg) -> AIE::DMABDOp {
        if (cfg.getRepeatCount() != 0 || cfg.getRepeatCountVal())
          return {};
        AIE::DMABDOp bd;
        int n = 0;
        cfg.getBody().walk([&](AIE::DMABDOp b) {
          bd = b;
          n++;
        });
        if (n != 1 || bd.getPacketAttr() || !bd.getConstantOffset() ||
            !bd.getConstantLen() || !isa<BlockArgument>(bd.getBuffer()) ||
            bd.getOffsetParameterAttr() || bd.getLengthParameterAttr() ||
            bd.getOffsetStateTableIdxAttr() || bd.getLengthStateTableIdxAttr())
          return {};
        // linear: row-major contiguous dims (a tile's [rows, cols] too)
        auto sizes = bd.getMixedSizes(), strides = bd.getMixedStrides();
        if (sizes.size() != strides.size())
          return {};
        int64_t inner = 1;
        for (int i = (int)sizes.size() - 1; i >= 0; i--) {
          auto sz = getConstantIntValue(sizes[i]);
          auto st = getConstantIntValue(strides[i]);
          if (!sz || !st || (*sz > 1 && *st != inner))
            return {};
          inner *= *sz;
        }
        if (!sizes.empty() && inner != *bd.getConstantLen())
          return {};
        return bd;
      };
      Block &top = seq.getBody().front();
      llvm::StringMap<AIEX::DMAConfigureTaskForOp> last;
      SmallVector<Operation *> dead;
      for (Operation &o : top) {
        if (auto cfg = dyn_cast<AIEX::DMAConfigureTaskForOp>(&o)) {
          if (!isFeed(cfg))
            continue;
          StringRef chan = cfg.getAlloc().getLeafReference().getValue();
          AIE::DMABDOp bd = linearBd(cfg);
          auto awaitOf = [](AIEX::DMAConfigureTaskForOp t) -> Operation * {
            for (Operation *u : t.getResult().getUsers())
              if (isa<AIEX::DMAAwaitTaskOp>(u))
                return u;
            return nullptr;
          };
          // Merged, the task is awaited where the earlier one was: both, or
          // neither, must be awaited, the earlier one first.
          auto awaitsAllow = [&](AIEX::DMAConfigureTaskForOp prevCfg) {
            Operation *a = awaitOf(prevCfg), *b = awaitOf(cfg);
            if (!a || !b)
              return !a && !b;
            return a->getBlock() == b->getBlock() && a->isBeforeInBlock(b);
          };
          auto it = last.find(chan);
          if (bd && it != last.end() && awaitsAllow(it->second)) {
            AIE::DMABDOp prev = linearBd(it->second);
            if (prev && prev.getBuffer() == bd.getBuffer() &&
                *prev.getConstantOffset() + *prev.getConstantLen() ==
                    *bd.getConstantOffset()) {
              int32_t len = *prev.getConstantLen() + *bd.getConstantLen();
              OpBuilder b(it->second);
              if (Value l = prev.getLen())
                prev.getLenMutable().assign(arith::ConstantOp::create(
                    b, prev.getLoc(), IntegerAttr::get(l.getType(), len)));
              else
                prev.setStaticLenAttr(b.getI32IntegerAttr(len));
              if (!prev.getMixedSizes().empty()) {
                prev->setAttr(prev.getStaticSizesAttrName(),
                              b.getDenseI64ArrayAttr({len}));
                prev->setAttr(prev.getStaticStridesAttrName(),
                              b.getDenseI64ArrayAttr({1}));
              }
              for (Operation *u :
                   llvm::make_early_inc_range(cfg.getResult().getUsers()))
                dead.push_back(u);
              dead.push_back(cfg);
              continue;
            }
          }
          if (bd)
            last[chan] = cfg;
          else
            last.erase(chan);
          continue;
        }
        if (isa<AIEX::DMAStartTaskOp, AIEX::DMAFreeTaskOp>(&o) ||
            isMemoryEffectFree(&o))
          continue;
        // An await, a loop, an RTP write...: an ordering point.
        last.clear();
      }
      for (Operation *op : dead)
        op->erase();
    });
  }

  // Free each awaited task at the top level of the sequence right after its
  // await, as releaseAwaitedTasks does in loops. Unrolled feed loops leave
  // their tasks at the top level, and the run-time BD pool
  // (aie-lower-dynamic-bd-pool), in use when the sequence keeps a run-time
  // loop, returns a descriptor only at a free: a sequence of unrolled waves
  // that awaits a transfer each wave would run out of descriptors.
  void freeAwaitedTopLevelTasks(ModuleOp module) {
    module.walk([&](AIEX::DMAAwaitTaskOp await) {
      Value task = await.getTask();
      Operation *cfg = task.getDefiningOp();
      if (!cfg || !isa<AIE::RuntimeSequenceOp>(cfg->getParentOp()))
        return;
      // A free after the await on its path (not one in another arm of a
      // branch the await is in).
      for (Operation *u : task.getUsers()) {
        if (!isa<AIEX::DMAFreeTaskOp>(u))
          continue;
        Operation *anc = u->getBlock()->findAncestorOpInBlock(*await);
        if (anc && anc->isBeforeInBlock(u))
          return;
      }
      OpBuilder after(await->getBlock(), std::next(await->getIterator()));
      AIEX::DMAFreeTaskOp::create(after, await.getLoc(), task);
    });
  }

  // A loop left rolled among unrolled trips (protectLoopFeedDescriptors)
  // awaits its own tasks on a channel, taking that channel's tokens in turn:
  // a task of the same block started before it on that channel, with a
  // token, not awaited by then, has its token taken by the loop's first
  // await, and the loop frees and reconfigures a descriptor still moving
  // data. Such a task is awaited before the loop. (Unrolled, a trip's last
  // tasks come right before the next trip's loop, after the ordering above
  // has run.)
  void awaitBeforeLoops(ModuleOp module) {
    module.walk([&](AIE::RuntimeSequenceOp seq) {
      SmallVector<Block *> blocks;
      seq.getBody().walk([&](Block *b) { blocks.push_back(b); });
      for (Block *blk : blocks) {
        using ChannelKey = std::pair<int64_t, StringRef>;
        auto channelOf = [](AIEX::DMAConfigureTaskForOp cfg) -> ChannelKey {
          if (auto hw = shimChannelOf(cfg))
            return {*hw, StringRef()};
          return {-1, cfg.getAlloc().getLeafReference().getValue()};
        };
        auto cfgOf = [](Value task) {
          return task.getDefiningOp<AIEX::DMAConfigureTaskForOp>();
        };
        llvm::MapVector<ChannelKey, SmallVector<AIEX::DMAConfigureTaskForOp>>
            open;
        auto close = [&](AIEX::DMAConfigureTaskForOp cfg) {
          if (cfg)
            llvm::erase(open[channelOf(cfg)], cfg);
        };
        // (by hand: the awaits erased below come after the current op)
        for (Operation *op = blk->empty() ? nullptr : &blk->front(); op;
             op = op->getNextNode()) {
          Operation &o = *op;
          if (auto start = dyn_cast<AIEX::DMAStartTaskOp>(&o)) {
            auto cfg = cfgOf(start.getTask());
            if (cfg && cfg->getBlock() == blk && cfg.getIssueToken())
              open[channelOf(cfg)].push_back(cfg);
            continue;
          }
          if (auto aw = dyn_cast<AIEX::DMAAwaitTaskOp>(&o)) {
            close(cfgOf(aw.getTask()));
            continue;
          }
          if (auto fr = dyn_cast<AIEX::DMAFreeTaskOp>(&o)) {
            close(cfgOf(fr.getTask()));
            continue;
          }
          // (a task released in a branch, on any path, is taken as released:
          // awaiting it again before a loop could wait on a token taken)
          auto closeInside = [&](Operation &region) {
            region.walk([&](Operation *n) {
              if (auto aw = dyn_cast<AIEX::DMAAwaitTaskOp>(n))
                close(cfgOf(aw.getTask()));
              else if (auto fr = dyn_cast<AIEX::DMAFreeTaskOp>(n))
                close(cfgOf(fr.getTask()));
            });
          };
          if (!isa<scf::ForOp>(o)) {
            if (o.getNumRegions())
              closeInside(o);
            continue;
          }
          // The channels the loop awaits tasks of its own on.
          llvm::SmallSetVector<ChannelKey, 4> awaited;
          o.walk([&](AIEX::DMAAwaitTaskOp aw) {
            auto cfg = cfgOf(aw.getTask());
            if (cfg && o.isAncestor(cfg))
              awaited.insert(channelOf(cfg));
          });
          OpBuilder before(&o);
          for (const ChannelKey &ch : awaited) {
            for (auto older : open[ch]) {
              AIEX::DMAAwaitTaskOp::create(before, o.getLoc(),
                                           older.getResult());
              // (its later awaits, now second ones, go: in this block or in
              // an op of it from the loop on)
              for (Operation *u :
                   llvm::make_early_inc_range(older.getResult().getUsers())) {
                Operation *at = blk->findAncestorOpInBlock(*u);
                if (isa<AIEX::DMAAwaitTaskOp>(u) && at &&
                    (at == &o || o.isBeforeInBlock(at)))
                  u->erase();
              }
            }
            open[ch].clear();
          }
          // (tasks of this block released inside the loop: no longer open)
          closeInside(o);
        }
      }
    });
  }

  // Put each channel's awaits in the order its tasks were started, and release
  // what an await proves finished. A shim channel retires its tasks in order
  // and an await consumes the oldest completion token outstanding on the
  // channel, whichever task it names. So an await of task j while an older
  // token-issuing task i on the channel is still unawaited returns once i
  // completes, not j: pacing meant to bound the channel lets it run further
  // ahead, and BD assignment, which models the same rule, cannot release j's
  // descriptors. This happens when a paced burst's tail is awaited, or only
  // freed, at the end of the sequence while a later burst on the channel is
  // already awaiting its own tasks. So await i right before j, which costs
  // nothing since i completes first, and free the older tasks that issue no
  // token right after it, instead of holding their descriptors to the end.
  //
  // It also caps each feed channel at kShimFeedsInFlight started tasks that
  // are neither awaited nor freed. boundShimFeedBursts caps each run of feeds
  // on its own, but a drain await that ends one run leaves that run's feeds in
  // flight, and the next run counts from zero; past the shim's descriptors,
  // BD assignment fails. A start that would exceed the cap first awaits the
  // channel's oldest open task.
  void awaitInChannelOrder(ModuleOp module) {
    module.walk([&](AIE::RuntimeSequenceOp seq) {
      auto device = seq->getParentOfType<AIE::DeviceOp>();
      auto isFeed = [&](AIEX::DMAConfigureTaskForOp cfg) {
        auto alloc =
            device ? AIE::ShimDMAAllocationOp::getForSymbol(
                         device, cfg.getAlloc().getLeafReference().getValue())
                   : AIE::ShimDMAAllocationOp();
        return alloc && alloc.getChannelDir() == AIE::DMAChannelDir::MM2S;
      };
      SmallVector<Block *> blocks;
      seq.getBody().walk([&](Block *b) { blocks.push_back(b); });
      for (Block *blk : blocks) {
        // Started tasks still holding their descriptors, per channel, in
        // start order. A task whose allocation does not resolve to a tile
        // is kept under its symbol.
        using ChannelKey = std::pair<int64_t, StringRef>;
        llvm::MapVector<ChannelKey, SmallVector<AIEX::DMAConfigureTaskForOp>>
            open;
        llvm::SmallPtrSet<Operation *, 16> released;
        SmallVector<Operation *> stale;
        auto channelOf = [](AIEX::DMAConfigureTaskForOp cfg) -> ChannelKey {
          if (auto hw = shimChannelOf(cfg))
            return {*hw, StringRef()};
          return {-1, cfg.getAlloc().getLeafReference().getValue()};
        };
        // A task of this block awaited or freed in some arms of a branch: the
        // branch, and which arms await it and which free it.
        struct InArms {
          Operation *branch;
          llvm::SmallBitVector awaited, freed;
        };
        llvm::DenseMap<Operation *, InArms> inArms;
        // A release of such a task after the branch may repeat, on the paths
        // through some arms, what they did: a second free of a descriptor, or
        // an await of a token already consumed or of a freed task. Keep it
        // where it is but only on the other paths: under a copy of the branch
        // (same condition, same cases) holding it in each arm where it does
        // not repeat, so that every path releases the task once and nothing
        // between the branch and the release is reordered. A free after arms
        // that only awaited is the usual pair, and stays.
        auto releaseInArms = [&](Operation *release,
                                 AIEX::DMAConfigureTaskForOp cfg) {
          auto it = inArms.find(cfg);
          if (it == inArms.end() || !it->second.branch)
            return false;
          InArms &arms = it->second;
          bool isAwait = isa<AIEX::DMAAwaitTaskOp>(release);
          auto repeats = [&](unsigned i) {
            return arms.freed[i] || (isAwait && arms.awaited[i]);
          };
          unsigned n = arms.branch->getNumRegions();
          if (llvm::none_of(llvm::seq(0u, n), repeats))
            return false;
          OpBuilder b(release);
          Location loc = release->getLoc();
          Operation *guard;
          if (auto ifOp = dyn_cast<scf::IfOp>(arms.branch)) {
            guard = scf::IfOp::create(b, loc, TypeRange{}, ifOp.getCondition(),
                                      /*withElseRegion=*/true);
          } else {
            auto sw = cast<scf::IndexSwitchOp>(arms.branch);
            guard =
                scf::IndexSwitchOp::create(b, loc, TypeRange{}, sw.getArg(),
                                           sw.getCases(), sw.getCases().size());
            for (Region &r : guard->getRegions()) {
              OpBuilder rb(r.getContext());
              rb.setInsertionPointToStart(&r.emplaceBlock());
              scf::YieldOp::create(rb, loc);
            }
          }
          for (auto [i, r] : llvm::enumerate(guard->getRegions())) {
            if (repeats(i))
              continue;
            OpBuilder rb(r.front().getTerminator());
            rb.clone(*release);
            (isAwait ? arms.awaited : arms.freed).set(i);
          }
          stale.push_back(release);
          return true;
        };
        for (Operation &o : llvm::make_early_inc_range(*blk)) {
          // A task of this block awaited or freed in a nested region, on
          // some path only, can neither be counted as open here nor be
          // awaited again: its token may be gone. Stop tracking it, and
          // remember in which arms of a branch it was released.
          if (o.getNumRegions()) {
            bool branch = isa<scf::IfOp, scf::IndexSwitchOp>(o);
            for (auto [idx, region] : llvm::enumerate(o.getRegions())) {
              // named copies: a lambda cannot capture structured bindings
              unsigned i = idx;
              Region &r = region;
              r.walk([&](Operation *n) {
                Value task;
                if (auto aw = dyn_cast<AIEX::DMAAwaitTaskOp>(n))
                  task = aw.getTask();
                else if (auto fr = dyn_cast<AIEX::DMAFreeTaskOp>(n))
                  task = fr.getTask();
                auto cfg =
                    task ? task.getDefiningOp<AIEX::DMAConfigureTaskForOp>()
                         : AIEX::DMAConfigureTaskForOp();
                if (!cfg || cfg->getBlock() != blk)
                  return;
                // Released before the branch, on every path to it.
                if (released.contains(cfg)) {
                  stale.push_back(n);
                  return;
                }
                llvm::erase(open[channelOf(cfg)], cfg);
                unsigned arms = o.getNumRegions();
                auto [it, fresh] =
                    inArms.try_emplace(cfg, InArms{branch ? &o : nullptr,
                                                   llvm::SmallBitVector(arms),
                                                   llvm::SmallBitVector(arms)});
                // Released in a loop, in two branches, or deeper in an arm
                // than its own block (so not on every path through it):
                // leave it.
                if ((!fresh && it->second.branch != &o) ||
                    n->getParentRegion() != &r)
                  it->second.branch = nullptr;
                if (it->second.branch)
                  (isa<AIEX::DMAAwaitTaskOp>(n) ? it->second.awaited
                                                : it->second.freed)
                      .set(i);
              });
            }
            continue;
          }
          if (auto start = dyn_cast<AIEX::DMAStartTaskOp>(&o)) {
            auto cfg =
                start.getTask().getDefiningOp<AIEX::DMAConfigureTaskForOp>();
            if (!cfg || cfg->getBlock() != blk || released.contains(cfg))
              continue;
            auto &pending = open[channelOf(cfg)];
            if (isFeed(cfg) && pending.size() >= kShimFeedsInFlight) {
              AIEX::DMAConfigureTaskForOp oldest = pending.front();
              oldest.setIssueToken(true);
              // Before the configure, as boundShimFeedBursts waits, when the
              // oldest task has started by then: a task holds its BDs from
              // its configure on.
              Operation *at = start;
              bool startedBefore = llvm::any_of(
                  oldest.getResult().getUsers(), [&](Operation *u) {
                    return isa<AIEX::DMAStartTaskOp>(u) &&
                           u->getBlock() == blk && u->isBeforeInBlock(cfg);
                  });
              if (startedBefore)
                at = cfg;
              OpBuilder before(at);
              AIEX::DMAAwaitTaskOp::create(before, start.getLoc(),
                                           oldest.getResult());
              released.insert(oldest);
              pending.erase(pending.begin());
            }
            pending.push_back(cfg);
            continue;
          }
          if (auto free = dyn_cast<AIEX::DMAFreeTaskOp>(&o)) {
            auto cfg =
                free.getTask().getDefiningOp<AIEX::DMAConfigureTaskForOp>();
            if (!cfg || releaseInArms(free, cfg))
              continue;
            if (released.contains(cfg)) {
              stale.push_back(free);
              continue;
            }
            auto &pending = open[channelOf(cfg)];
            llvm::erase(pending, cfg);
            released.insert(cfg);
            continue;
          }
          auto await = dyn_cast<AIEX::DMAAwaitTaskOp>(&o);
          if (!await)
            continue;
          auto cfg =
              await.getTask().getDefiningOp<AIEX::DMAConfigureTaskForOp>();
          if (!cfg || releaseInArms(await, cfg))
            continue;
          if (released.contains(cfg)) {
            // Already awaited, or freed, in order further up.
            stale.push_back(await);
            continue;
          }
          auto &pending = open[channelOf(cfg)];
          auto it = llvm::find(pending, cfg);
          if (it == pending.end())
            continue;
          OpBuilder before(await);
          OpBuilder after(await->getBlock(), std::next(await->getIterator()));
          for (auto older : llvm::make_range(pending.begin(), it)) {
            if (older.getIssueToken())
              AIEX::DMAAwaitTaskOp::create(before, await.getLoc(),
                                           older.getResult());
            else
              AIEX::DMAFreeTaskOp::create(after, await.getLoc(),
                                          older.getResult());
            released.insert(older);
          }
          released.insert(cfg);
          pending.erase(pending.begin(), std::next(it));
        }
        for (Operation *op : stale)
          op->erase();
      }
    });
  }

  LogicalResult moveFuncOpToEndOfDeviceOp(ModuleOp module) {
    // Collect all func ops that need to be processed
    SmallVector<func::FuncOp> funcOps;
    module.walk([&](func::FuncOp f) {
      // Only process functions that contain segment/herd load ops
      bool hasSegmentOrHerd = false;
      f.walk([&](Operation *o) {
        if (isa<airrt::SegmentLoadOp, airrt::HerdLoadOp>(o))
          hasSegmentOrHerd = true;
      });
      if (hasSegmentOrHerd)
        funcOps.push_back(f);
    });

    // With output-elf, each device's sequence is named after the device; a
    // second func driving the same device (a segment of one name in several
    // funcs: one configuration, several runtime sequences) names its own after
    // the func as well, @<device>_<func>_sequence.
    llvm::DenseMap<Operation *, std::string> elfDeviceFunc;
    std::map<std::pair<Operation *, std::string>, std::string> seqNames;
    for (auto funcOp : funcOps) {
      // Identify launch regions (affine.for with affine_opt_label containing
      // segment_load/herd_load)
      SmallVector<LaunchRegion> regions = identifyLaunchRegions(funcOp, module);

      if (regions.empty()) {
        // Fallback: no launch boundaries found, use old behavior
        funcOp.walk([&](Operation *o) {
          if (isa<airrt::SegmentLoadOp, airrt::HerdLoadOp>(o)) {
            auto d = getDeviceForSegmentLoad(o);
            if (d)
              funcOp->moveBefore(d.getBody()->getTerminator());
          }
        });
        continue;
      }

      // Group regions by device
      llvm::MapVector<AIE::DeviceOp, SmallVector<LaunchRegion *>>
          deviceToRegions;
      for (auto &region : regions) {
        deviceToRegions[region.device].push_back(&region);
      }
      auto sequenceName = [&](AIE::DeviceOp device) {
        auto it =
            seqNames.find({device.getOperation(), funcOp.getName().str()});
        if (it != seqNames.end())
          return it->second;
        return device.getSymName().str() + "_sequence";
      };
      if (clOutputElf)
        for (auto &[device, _] : deviceToRegions) {
          auto [it, fresh] =
              elfDeviceFunc.try_emplace(device, funcOp.getName().str());
          if (!fresh)
            seqNames[{device.getOperation(), funcOp.getName().str()}] =
                device.getSymName().str() + "_" + funcOp.getName().str() +
                "_sequence";
        }

      // If all regions target the same device and we're not forcing main
      // device generation, just move the entire func to that device
      if (deviceToRegions.size() == 1 && !clOutputElf) {
        AIE::DeviceOp device = deviceToRegions.begin()->first;
        funcOp->moveBefore(device.getBody()->getTerminator());
        continue;
      }

      // Multiple devices: verify all have the same device type
      AIE::AIEDevice deviceType = deviceToRegions.begin()->first.getDevice();
      for (auto &[device, _] : deviceToRegions) {
        if (device.getDevice() != deviceType) {
          funcOp.emitError("Multiple devices with different device types "
                           "are not supported");
          return failure();
        }
      }

      // Collect prologue ops (constants and other shared ops)
      SmallVector<Operation *> prologueOps =
          collectPrologueOps(funcOp, regions);

      OpBuilder builder(module.getContext());

      // For each device, create a new func with device-specific name
      for (auto &[device, deviceRegions] : deviceToRegions) {
        builder.setInsertionPoint(device.getBody()->getTerminator());

        // Create new function with device-specific name (e.g.,
        // add_two_sequence)
        std::string newFuncName = sequenceName(device);
        auto newFuncOp = func::FuncOp::create(
            builder, funcOp.getLoc(), newFuncName, funcOp.getFunctionType());
        newFuncOp.setVisibility(funcOp.getVisibility());

        // Create entry block with same arguments
        Block *entryBlock = newFuncOp.addEntryBlock();
        builder.setInsertionPointToStart(entryBlock);

        // Map from old values to new values
        IRMapping mapper;
        for (unsigned i = 0; i < funcOp.getNumArguments(); ++i) {
          mapper.map(funcOp.getArgument(i), newFuncOp.getArgument(i));
        }

        // Clone prologue ops
        for (Operation *op : prologueOps) {
          builder.clone(*op, mapper);
        }

        // Clone each launch region for this device
        for (LaunchRegion *region : deviceRegions) {
          builder.clone(*region->boundaryOp.getOperation(), mapper);
        }

        // Add return
        func::ReturnOp::create(builder, funcOp.getLoc());
      }

      // Record pending main device creation - will be done at the end of the
      // pass after all argument-modifying patterns have run
      PendingMainDevice pending;
      pending.loc = funcOp.getLoc();
      pending.deviceType = deviceType;
      pending.mainSeqName = funcOp.getName().str();
      for (auto &region : regions) {
        pending.deviceNames.push_back(region.deviceName.str());
        pending.sequenceNames.push_back(sequenceName(region.device));
      }
      pendingMainDevices.push_back(std::move(pending));

      // Erase the original function
      funcOp.erase();
    }
    return success();
  }

  // Wrap existing aie.device ops with a main device when emit-main-device is
  // set but no func.func with segment_load was processed. This handles the
  // XRTRunner path where IR goes directly to AIE dialect with
  // runtime_sequence.
  void wrapExistingDevicesWithMainIfNeeded(ModuleOp module) {
    // Only proceed if output-elf mode is enabled
    if (!clOutputElf)
      return;

    // If funcs are pending, createDeferredMainDeviceWrapper will handle main
    // device creation instead
    if (!pendingMainDevices.empty())
      return;

    // Check if a "main" device already exists (created by
    // moveFuncOpToEndOfDeviceOp)
    bool mainDeviceExists = false;
    module.walk([&](AIE::DeviceOp d) {
      if (d.getSymName() == "main")
        mainDeviceExists = true;
    });

    if (mainDeviceExists)
      return;

    // Find existing devices that have runtime_sequence but no main wrapper
    SmallVector<AIE::DeviceOp> devices;
    module.walk([&](AIE::DeviceOp d) { devices.push_back(d); });

    // Only handle the single-device case for now
    if (devices.size() != 1)
      return;

    AIE::DeviceOp device = devices[0];
    AIE::RuntimeSequenceOp existingSeq = nullptr;
    device.walk([&](AIE::RuntimeSequenceOp seq) { existingSeq = seq; });

    if (!existingSeq)
      return;

    // An AIE4 device is not wrapped: it is named @main itself and its
    // runtime sequence keeps the function's name, the shape the full-ELF
    // flow expects.
    if (isa<AIE::BaseNPU3TargetModel>(device.getTargetModel())) {
      OpBuilder b(module.getContext());
      device->setAttr(SymbolTable::getSymbolAttrName(),
                      b.getStringAttr("main"));
      return;
    }

    // Get the original sequence name and rename it to <device>_sequence
    StringRef deviceName = device.getSymName();
    std::string originalSeqName = existingSeq.getSymName().str();
    std::string newSeqName = deviceName.str() + "_sequence";

    // Rename the existing sequence
    OpBuilder builder(module.getContext());
    existingSeq->setAttr(SymbolTable::getSymbolAttrName(),
                         builder.getStringAttr(newSeqName));

    // Collect argument types and locations from existing sequence
    SmallVector<DeviceSequenceInfo> deviceSequences;
    DeviceSequenceInfo devInfo;
    devInfo.deviceName = device.getSymName();
    devInfo.sequenceName = newSeqName;
    for (auto arg : existingSeq.getBody().getArguments()) {
      devInfo.argTypes.push_back(arg.getType());
      devInfo.argLocs.push_back(arg.getLoc());
    }
    deviceSequences.push_back(devInfo);

    // Create main device wrapper using the helper function
    createMainDeviceWrapper(module, device.getLoc(), device.getDevice(),
                            originalSeqName, deviceSequences);
  }

  // Unified entry point for main device generation. Handles two mutually
  // exclusive cases:
  // 1. Multi-device: pendingMainDevice was set by moveFuncOpToEndOfDeviceOp
  // 2. Single device fallback: XRTRunner path with emit-main-device flag
  void generateMainDeviceIfNeeded(ModuleOp module) {
    // Early exit if no main device generation is needed
    if (!clOutputElf && pendingMainDevices.empty()) {
      LLVM_DEBUG(llvm::dbgs()
                 << "Skipping main device generation: not requested\n");
      return;
    }

    // Two mutually exclusive paths based on how the IR was processed
    if (!pendingMainDevices.empty()) {
      LLVM_DEBUG(llvm::dbgs()
                 << "Creating main device for multi-device func.func\n");
      createDeferredMainDeviceWrapperImpl(module);
    } else {
      LLVM_DEBUG(llvm::dbgs()
                 << "Creating main device wrapper for existing device\n");
      wrapExistingDevicesWithMainIfNeeded(module);
    }
  }

  // Create the deferred main device wrapper from func.func that was split
  // into multiple device-specific functions. This reads the FINAL argument
  // list from the runtime_sequences after all patterns (including
  // buffer-to-funcargs) have run.
  void createDeferredMainDeviceWrapperImpl(ModuleOp module) {
    if (pendingMainDevices.empty())
      return;

    // A single AIE4 device of a single func is not wrapped either (see
    // wrapExistingDevicesWithMainIfNeeded). Several devices still need the
    // wrapper to name them all, as on npu1 and npu2.
    const PendingMainDevice &first = pendingMainDevices.front();
    if (pendingMainDevices.size() == 1 &&
        isa<AIE::BaseNPU3TargetModel>(AIE::getTargetModel(first.deviceType)) &&
        first.deviceNames.size() == 1) {
      if (AIE::DeviceOp device =
              getDeviceByName(module, first.deviceNames[0])) {
        OpBuilder b(module.getContext());
        device->setAttr(SymbolTable::getSymbolAttrName(),
                        b.getStringAttr("main"));
        StringRef seqName = first.sequenceNames[0];
        device.walk([&](AIE::RuntimeSequenceOp s) {
          if (s.getSymName() == seqName)
            s->setAttr(SymbolTable::getSymbolAttrName(),
                       b.getStringAttr(first.mainSeqName));
        });
      }
      pendingMainDevices.clear();
      return;
    }

    // One runtime_sequence of the main device per func, named after it: the
    // ELF's kernel "main" has an instance per func, dispatched on its own in
    // one hw_context.
    for (const PendingMainDevice &pending : pendingMainDevices) {
      // Build DeviceSequenceInfo by reading the FINAL argument list from each
      // device's runtime_sequence. This is done AFTER ControlFuncConversion
      // has converted func.func to runtime_sequence AND after
      // buffer-to-funcargs has added output memrefs to the argument list.
      SmallVector<DeviceSequenceInfo> deviceSequences;

      for (unsigned i = 0; i < pending.deviceNames.size(); ++i) {
        StringRef deviceName = pending.deviceNames[i];
        StringRef sequenceName = pending.sequenceNames[i];

        AIE::DeviceOp device = getDeviceByName(module, deviceName);
        if (!device)
          continue;

        // Find the runtime_sequence with the expected name
        AIE::RuntimeSequenceOp seq = nullptr;
        device.walk([&](AIE::RuntimeSequenceOp s) {
          if (s.getSymName() == sequenceName)
            seq = s;
        });

        if (!seq)
          continue;

        DeviceSequenceInfo devInfo;
        devInfo.deviceName = deviceName.str();
        devInfo.sequenceName = sequenceName.str();

        // Read the FINAL argument list from the runtime_sequence
        for (auto arg : seq.getBody().getArguments()) {
          devInfo.argTypes.push_back(arg.getType());
          devInfo.argLocs.push_back(arg.getLoc());
        }

        deviceSequences.push_back(devInfo);
      }

      if (deviceSequences.empty())
        continue;

      createMainDeviceWrapper(module, pending.loc, pending.deviceType,
                              pending.mainSeqName, deviceSequences);
    }
    pendingMainDevices.clear();
  }

  // Clone each device that is reset after a launch, without its runtime
  // sequences and with empty core bodies, and point the reset's load_pdi at
  // the clone. The reset reprograms the BDs from the clone, so the clone must
  // place every buffer where the device it resets does: its cores keep every
  // attribute except the ones that name the core's code. AIE4 re-arms in place
  // and has no load_pdi; a clone there would only be a second device, which
  // keeps the runtime device from being named main.
  void createLightweightResetDevice(ModuleOp module) {
    SmallVector<std::pair<AIE::DeviceOp, std::string>> devicesToClone;
    module.walk([&](AIE::DeviceOp device) {
      if (!deviceNeedsLockReset(device))
        return;
      if (isa<AIE::BaseNPU3TargetModel>(device.getTargetModel()))
        return;
      if (device.getSymName().empty())
        return;
      devicesToClone.push_back({device, device.getSymName().str()});
    });

    for (auto &[device, origName] : devicesToClone) {
      std::string resetName = origName + "_reset";
      OpBuilder builder(device);
      auto clone = cast<AIE::DeviceOp>(builder.clone(*device));
      clone.setSymName(resetName);

      // Drop the runtime sequences and empty the cores. The cores stay so
      // that the reset still resets and re-enables them.
      SmallVector<AIE::RuntimeSequenceOp> seqsToErase;
      clone.walk([&](AIE::RuntimeSequenceOp op) { seqsToErase.push_back(op); });
      for (auto op : seqsToErase)
        op->erase();

      clone.walk([&](xilinx::AIE::CoreOp coreOp) {
        Region &body = coreOp.getBody();
        body.dropAllReferences();
        body.getBlocks().clear();
        OpBuilder b = OpBuilder::atBlockEnd(&body.emplaceBlock());
        xilinx::AIE::EndOp::create(b, coreOp.getLoc());
        coreOp.removeLinkWithAttr();
        coreOp.removeLinkFilesAttr();
        coreOp.removeLinkMergeFilesAttr();
        coreOp.removeElfFileAttr();
      });

      AIE::RuntimeSequenceOp runtimeSeq = nullptr;
      device.walk([&](AIE::RuntimeSequenceOp seq) { runtimeSeq = seq; });
      if (!runtimeSeq)
        continue;
      auto resetRef = FlatSymbolRefAttr::get(module.getContext(), resetName);
      auto &origNameRef = origName;
      runtimeSeq.walk([&origNameRef, &resetRef](AIEX::NpuLoadPdiOp op) {
        if (auto ref = op.getDeviceRefAttr()) {
          if (ref.getValue() == origNameRef)
            op.setDeviceRefAttr(resetRef);
        }
      });
    }
  }

  // Lower each air.launch_end. Between launch iterations every shim channel
  // the launch used is drained, so the next iteration's configuration cannot
  // race this one's transfers (issue #1373). On the NPU2 family, a device
  // whose locks need it is reset instead. The drain waits on each of the
  // launch's transfers the launch end does not wait on itself. A transfer in a
  // nested block -- an arm of a feed select, a rolled loop body -- is waited at
  // the end of that block, the last point its event is visible.
  void lowerLaunchEnds(ModuleOp module) {
    SmallVector<airrt::WaitAllOp> launchEnds;
    module.walk([&](airrt::WaitAllOp w) {
      if (w->hasAttr("air.launch_end"))
        launchEnds.push_back(w);
    });
    // Each launch's transfers, per block and channel in program order, read
    // while every launch end still marks where its launch begins.
    using Transfers = llvm::MapVector<
        Block *, llvm::MapVector<StringRef, SmallVector<airrt::DmaMemcpyNdOp>>>;
    SmallVector<Transfers> launches;
    for (auto launchEnd : launchEnds) {
      SmallVector<Operation *> window;
      for (Operation *o = launchEnd->getPrevNode();
           o && !(isa<airrt::WaitAllOp>(o) && o->hasAttr("air.launch_end"));
           o = o->getPrevNode())
        window.push_back(o);
      Transfers &transfers = launches.emplace_back();
      for (Operation *o : llvm::reverse(window))
        o->walk([&](airrt::DmaMemcpyNdOp dma) {
          if (auto md = dma->getAttrOfType<FlatSymbolRefAttr>("metadata"))
            transfers[dma->getBlock()][md.getValue()].push_back(dma);
        });
    }

    for (auto [launchEnd, transfers] : llvm::zip(launchEnds, launches)) {
      launchEnd->removeAttr("air.launch_end");
      auto device = launchEnd->getParentOfType<AIE::DeviceOp>();
      if (!device)
        continue;
      OpBuilder b(launchEnd->getContext());
      b.setInsertionPointAfter(launchEnd);
      if (llvm::isa<AIE::BaseNPU2TargetModel>(device.getTargetModel()) &&
          clOutputElf && deviceNeedsLockReset(device)) {
        auto deviceRef = FlatSymbolRefAttr::get(launchEnd->getContext(),
                                                device.getSymName());
        AIEX::NpuLoadPdiOp::create(b, launchEnd.getLoc(), deviceRef,
                                   IntegerAttr(), IntegerAttr(), IntegerAttr(),
                                   AIEX::ExpandModeAttr());
        continue;
      }
      if (!clOutputElf && !deviceHasMultiIterLaunch(device))
        continue;
      llvm::SmallPtrSet<Operation *, 8> waited;
      for (Value v : launchEnd->getOperands())
        if (Operation *def = v.getDefiningOp())
          waited.insert(def);
      // The device's shim allocations in declaration order, then any other
      // channel the launch's transfers name (an object FIFO).
      llvm::SetVector<StringRef> channels;
      for (auto alloc : device.getOps<AIE::ShimDMAAllocationOp>())
        channels.insert(alloc.getSymName());
      for (auto &[blk, byChannel] : transfers)
        for (auto &[channel, dmas] : byChannel)
          channels.insert(channel);
      for (StringRef channel : channels) {
        for (auto &[blk, byChannel] : transfers) {
          auto it = byChannel.find(channel);
          if (it == byChannel.end())
            continue;
          SmallVector<Value> events;
          // a transfer a loop carries is waited on by its next trip
          for (auto &dma : it->second)
            if (!waited.contains(dma) && !dma->hasAttr(kCarriedSlotAttr))
              events.push_back(withEvent(dma));
          if (events.empty())
            continue;
          if (blk == launchEnd->getBlock()) {
            auto wait = airrt::WaitAllOp::create(b, launchEnd.getLoc(),
                                                 TypeRange{}, events);
            b.setInsertionPointAfter(wait);
          } else {
            OpBuilder atEnd(blk->getTerminator());
            airrt::WaitAllOp::create(atEnd, launchEnd.getLoc(), TypeRange{},
                                     events);
          }
        }
      }
    }
  }

  // The event of `dma`, giving it one if it has none.
  static Value withEvent(airrt::DmaMemcpyNdOp &dma) {
    if (dma->getNumResults())
      return dma->getResult(0);
    OpBuilder b(dma);
    auto withResult = airrt::DmaMemcpyNdOp::create(
        b, dma.getLoc(), airrt::EventType::get(dma->getContext()), dma.getId(),
        dma.getX(), dma.getY(), dma.getMemref(), dma.getMixedOffsets(),
        dma.getMixedLengths(), dma.getMixedStrides());
    withResult->setAttrs(dma->getDiscardableAttrDictionary());
    dma->erase();
    dma = withResult;
    return withResult->getResult(0);
  }

  // A host chain's segments (see lowerHostChains): chain, index, runs per
  // dispatch, count.
  static constexpr StringLiteral kSegmentTag = "air.host_chain_seg";
  int64_t hostChainCount = 0;

  // Run the later segments of the host chains cut into segments, in the
  // sequence's final order of DDR transfers and waits. A chain runs R times a
  // dispatch; a DDR channel with a multiple of R transfers gives each run its
  // share, in order, and one without gives its transfers to every run (they
  // start before the first run, and finish after the last). Run r's later
  // segments go right before the first wait for a transfer of run r or later
  // (as late as that, so the host queues what it can first), and no earlier
  // than run r - 1's; every transfer of runs up to r must have started by
  // then. Each step awaits the
  // chain's segment before (its BDs free), then starts the next, a segment of
  // every chain per step: the chains feed cores that work together (a row of
  // cores waits for the others' operands), so no chain may run ahead; that
  // keeps them in pace only if their segments are alike.
  LogicalResult placeHostChainSegments(ModuleOp module) {
    llvm::MapVector<Block *, SmallVector<AIEX::DMAConfigureTaskOp>> byBlock;
    module.walk([&](AIEX::DMAConfigureTaskOp t) {
      if (t->hasAttr(kSegmentTag))
        byBlock[t->getBlock()].push_back(t);
    });
    for (auto &[block, tagged] : byBlock) {
      struct Chain {
        SmallVector<AIEX::DMAConfigureTaskOp> segs;
        int64_t runs = 0;
      };
      llvm::MapVector<int64_t, Chain> chains;
      for (AIEX::DMAConfigureTaskOp t : tagged) {
        auto tag = t->getAttrOfType<DenseI64ArrayAttr>(kSegmentTag);
        Chain &c = chains[tag[0]];
        c.runs = tag[2];
        c.segs.resize(tag[3]);
        c.segs[tag[1]] = t;
      }
      Operation *any = tagged.front();
      int64_t runs = chains.front().second.runs;
      auto shape = [](AIEX::DMAConfigureTaskOp t) {
        SmallVector<int64_t> out;
        t.walk([&](Operation *op) {
          if (isa<AIE::DMABDOp>(op))
            out.push_back(-1);
          else if (auto use = dyn_cast<AIE::UseLockOp>(op))
            if (auto v = use.getConstantValue(); succeeded(v))
              out.push_back(*v * 4 + static_cast<int64_t>(use.getAction()));
        });
        return out;
      };
      auto &c0 = chains.front().second;
      for (auto &[id, c] : chains) {
        bool alike = c.runs == runs && c.segs.size() == c0.segs.size();
        for (size_t k = 0; alike && k < c.segs.size(); k++)
          alike = c.segs[k] && shape(c.segs[k]) == shape(c0.segs[k]);
        if (!alike)
          return c.segs.front()->emitOpError(
              "is a host chain cut into segments unlike another chain's of "
              "its dispatch; the segments of the dispatch's chains run in "
              "steps, one of each, which keeps the cores they feed together "
              "only for chains in segments alike");
      }
      // The block's DDR tasks per channel, in order, and the runs each one
      // serves (first and last).
      llvm::DenseMap<Operation *, int64_t> index;
      for (auto [i, op] : llvm::enumerate(*block))
        index[&op] = i;
      llvm::StringMap<SmallVector<AIEX::DMAConfigureTaskForOp>> ddr;
      for (Operation &op : *block)
        if (auto t = dyn_cast<AIEX::DMAConfigureTaskForOp>(op))
          ddr[t.getAlloc().getRootReference().getValue()].push_back(t);
      int64_t end = static_cast<int64_t>(block->getOperations().size()) - 1;
      SmallVector<int64_t> at(runs, end);   // per run: where its segments go
      SmallVector<int64_t> needs(runs, -1); // per run: its last task start
      for (auto &[name, tasks] : ddr) {
        int64_t n = tasks.size();
        bool shared = n % runs != 0;
        for (auto [j, t] : llvm::enumerate(tasks)) {
          int64_t first = shared ? 0 : int64_t(j) / (n / runs);
          int64_t last = shared ? runs - 1 : first;
          for (Operation *u : t->getUsers()) {
            if (!index.count(u))
              continue;
            int64_t pos = index[u];
            if (isa<AIEX::DMAAwaitTaskOp, AIEX::DMAFreeTaskOp>(u))
              for (int64_t r = 0; r <= last; r++)
                at[r] = std::min(at[r], pos);
            if (isa<AIEX::DMAStartTaskOp>(u))
              for (int64_t r = first; r < runs; r++)
                needs[r] = std::max(needs[r], pos);
          }
        }
      }
      for (int64_t r = 1; r < runs; r++)
        at[r] = std::max(at[r], at[r - 1]);
      for (int64_t r = 0; r < runs; r++)
        if (needs[r] >= at[r])
          return any->emitOpError(
                     "is a host chain cut into segments whose run ")
                 << r
                 << " needs a DDR transfer the sequence starts after a wait "
                    "that needs the run's later segments";
      SmallVector<Operation *> anchors;
      SmallVector<Operation *> ops;
      for (Operation &op : *block)
        ops.push_back(&op);
      for (int64_t r = 0; r < runs; r++)
        anchors.push_back(ops[at[r]]);
      Location loc = any->getLoc();
      SmallVector<Value> prev;
      for (auto &[id, c] : chains)
        prev.push_back(c.segs.front().getResult());
      for (int64_t r = 0; r < runs; r++) {
        OpBuilder q(anchors[r]);
        for (size_t k = r ? 0 : 1; k < c0.segs.size(); k++)
          for (auto [ci, entry] : llvm::enumerate(chains)) {
            AIEX::DMAAwaitTaskOp::create(q, loc, prev[ci]);
            auto next =
                cast<AIEX::DMAConfigureTaskOp>(q.clone(*entry.second.segs[k]));
            next->removeAttr(kSegmentTag);
            AIEX::DMAStartTaskOp::create(q, loc, next.getResult());
            prev[ci] = next.getResult();
          }
      }
      // (a runtime sequence's body has no terminator)
      OpBuilder e = block->mightHaveTerminator()
                        ? OpBuilder(block->getTerminator())
                        : OpBuilder::atBlockEnd(block);
      for (Value v : prev)
        AIEX::DMAAwaitTaskOp::create(e, loc, v);
      for (auto &[id, c] : chains) {
        c.segs.front()->removeAttr(kSegmentTag);
        for (size_t k = 1; k < c.segs.size(); k++)
          c.segs[k]->erase();
      }
    }
    return success();
  }

  // Host chains (air.host_chain, see air-to-aie): a memtile channel's chain the
  // host writes and starts in every dispatch. Where the issues of a chain's
  // transfers stand (hoisted to the start of their segment), the sequence
  // writes the template with each BD's length from its transfer's issue, starts
  // it, and waits for it at its end.
  LogicalResult lowerHostChains(ModuleOp module) {
    SmallVector<air::ChannelIssueOp> issues;
    module.walk([&](air::ChannelIssueOp op) {
      if (op->hasAttr("air.host_chain"))
        issues.push_back(op);
    });
    llvm::MapVector<std::pair<Operation *, Operation *>,
                    SmallVector<air::ChannelIssueOp>>
        groups;
    for (air::ChannelIssueOp issue : issues) {
      auto func = issue->getParentOfType<func::FuncOp>();
      auto device = issue->getParentOfType<AIE::DeviceOp>();
      if (!func || !device || !issue.getLength())
        return issue->emitOpError("is not a host chain's length");
      int64_t id = issue.getIssueId();
      AIEX::DMAConfigureTaskOp tmpl;
      device.walk([&](AIEX::DMAConfigureTaskOp t) {
        if (!t->hasAttr("air.host_chain"))
          return;
        t.walk([&](AIE::DMABDOp bd) {
          auto a = bd->getAttrOfType<IntegerAttr>("air.host_chain");
          if (a && a.getInt() == id)
            tmpl = t;
        });
        // (a transfer folded into another's BD)
        if (auto aliases =
                t->getAttrOfType<DenseI64ArrayAttr>("air.host_chain_aliases"))
          for (int64_t i = 0; i + 1 < aliases.size(); i += 2)
            if (aliases[i] == id)
              tmpl = t;
      });
      if (!tmpl)
        return issue->emitOpError("has no host chain to write");
      // (a chain cut into segments: its issues go with its first segment)
      if (auto seg =
              tmpl->getAttrOfType<DenseI64ArrayAttr>("air.host_chain_segment"))
        device.walk([&](AIEX::DMAConfigureTaskOp t) {
          auto o =
              t->getAttrOfType<DenseI64ArrayAttr>("air.host_chain_segment");
          if (o && o[3] == seg[3] && o[0] == 0)
            tmpl = t;
        });
      groups[{func.getOperation(), tmpl.getOperation()}].push_back(issue);
    }
    // Every chain is written and started at the start of the dispatch: the
    // sequence waits for some of its DDR transfers on the way (a full task
    // queue), and those feeding or draining a chain's memtile channel finish
    // only once the chain runs. Lengths are recomputed there from the
    // sequence's arguments.
    llvm::DenseMap<Operation *, OpBuilder> heads;
    llvm::DenseMap<Operation *, IRMapping> hoisted;
    std::function<FailureOr<Value>(Value, OpBuilder &, IRMapping &)> hoist =
        [&](Value v, OpBuilder &b, IRMapping &m) -> FailureOr<Value> {
      if (m.contains(v) ||
          isa<BlockArgument>(v) &&
              isa<func::FuncOp>(
                  cast<BlockArgument>(v).getOwner()->getParentOp()))
        return m.lookupOrDefault(v);
      Operation *def = v.getDefiningOp();
      if (!def || !mlir::isPure(def) || def->getNumRegions())
        return failure();
      for (Value o : def->getOperands())
        if (failed(hoist(o, b, m)))
          return failure();
      return b.clone(*def, m)->getResult(cast<OpResult>(v).getResultNumber());
    };
    for (auto &entry : groups) {
      auto func = cast<func::FuncOp>(entry.first.first);
      auto tmpl = cast<AIEX::DMAConfigureTaskOp>(entry.first.second);
      // (a reference, not a structured binding: lambdas below capture it)
      SmallVector<air::ChannelIssueOp> &group = entry.second;
      air::ChannelIssueOp first = group.front();
      for (air::ChannelIssueOp i : group)
        for (Operation *p = i->getParentOp(); p != func; p = p->getParentOp()) {
          // (the chain is written and started unconditionally)
          if (isa<scf::IfOp, scf::IndexSwitchOp, affine::AffineIfOp>(p))
            return i->emitOpError("is a host chain's length under a "
                                  "condition; a host chain is written and "
                                  "started in every dispatch");
          std::optional<int64_t> trips;
          if (auto f = dyn_cast<affine::AffineForOp>(p))
            trips = air::getStaticAffineForTripCountAsInt(f);
          else if (auto f = dyn_cast<scf::ForOp>(p))
            trips = air::getStaticScfForTripCountAsInt(f);
          else
            continue;
          if (trips != 1)
            return i->emitOpError("is a host chain's length in a loop of the "
                                  "sequence; a host chain is written once "
                                  "per dispatch");
        }
      auto [it, fresh] = heads.try_emplace(
          func, OpBuilder::atBlockBegin(&func.getBody().front()));
      (void)fresh;
      OpBuilder &b = it->second;
      IRMapping &lenMap = hoisted[func];
      Location loc = first.getLoc();
      // Values the template uses from its holder (constants a canonicalizer
      // hoisted out of the task: lock counts) come along: the holder goes.
      IRMapping map;
      WalkResult walked = tmpl.walk([&](Operation *op) {
        for (Value v : op->getOperands()) {
          Operation *def = v.getDefiningOp();
          if (!def || map.contains(v) || tmpl->isAncestor(def) ||
              def->getParentOp() != tmpl->getParentOp())
            continue;
          if (!mlir::isPure(def) || def->getNumRegions() ||
              def->getNumOperands()) {
            op->emitOpError("in a host chain uses a value of its template's "
                            "holder that is not a constant");
            return WalkResult::interrupt();
          }
          map.map(v, b.clone(*def)->getResult(0));
        }
        return WalkResult::advance();
      });
      if (walked.wasInterrupted())
        return failure();
      // A transfer folded into another's BD runs with that BD's length.
      auto issueOf = [&](int64_t id) {
        air::ChannelIssueOp found;
        for (air::ChannelIssueOp i : group)
          if (i.getIssueId() == static_cast<uint64_t>(id))
            found = i;
        return found;
      };
      if (auto aliases =
              tmpl->getAttrOfType<DenseI64ArrayAttr>("air.host_chain_aliases"))
        for (int64_t i = 0; i + 1 < aliases.size(); i += 2) {
          air::ChannelIssueOp alias = issueOf(aliases[i]);
          air::ChannelIssueOp bdIssue = issueOf(aliases[i + 1]);
          if (alias && bdIssue &&
              air::peelValueCasts(alias.getLength()) !=
                  air::peelValueCasts(bdIssue.getLength()))
            return alias->emitOpError(
                "shares a BD of its host chain with a transfer of another "
                "run-time length");
          if (alias && bdIssue &&
              (bool(alias.getOffset()) != bool(bdIssue.getOffset()) ||
               (alias.getOffset() &&
                air::peelValueCasts(alias.getOffset()) !=
                    air::peelValueCasts(bdIssue.getOffset()))))
            return alias->emitOpError(
                "shares a BD of its host chain with a transfer of another "
                "run-time offset");
        }
      auto instantiate = [&](AIEX::DMAConfigureTaskOp from)
          -> FailureOr<AIEX::DMAConfigureTaskOp> {
        auto task = cast<AIEX::DMAConfigureTaskOp>(b.clone(*from, map));
        task->removeAttr("air.host_chain_segment");
        task->removeAttr("air.host_chain");
        task->removeAttr("air.host_chain_aliases");
        // A run-time repeat count: the runs per dispatch of the transfers its
        // first BD stands for (their issues' counts), over the BD's copies.
        if (auto from = task->getAttrOfType<DenseI64ArrayAttr>(
                "air.host_chain_runs_from")) {
          auto div =
              task->getAttrOfType<IntegerAttr>("air.host_chain_runs_div");
          OpBuilder rb(task);
          auto fixed =
              task->getAttrOfType<IntegerAttr>("air.host_chain_runs_static");
          // A full ELF holds no computed task word: the host writes the
          // repeat field to the scratchpad, and the task's own count is the
          // most the queue takes.
          if (clOutputElf) {
            SmallVector<Value> counts;
            for (int64_t id : from.asArrayRef()) {
              air::ChannelIssueOp issue = issueOf(id);
              if (!issue || !issue.getCount())
                return LogicalResult(
                    task->emitOpError("of a host chain has no run-time count "
                                      "for transfer ")
                    << id);
              counts.push_back(issue.getCount());
            }
            std::optional<SeqArgRule> rep = repeatFieldRule(
                counts, fixed ? fixed.getInt() : 0, div ? div.getInt() : 1);
            if (!rep)
              return LogicalResult(task->emitOpError(
                  "of a host chain has a run-time repeat count that a full "
                  "ELF cannot hold: its runs must be one rule in one "
                  "sequence argument"));
            StringAttr rp =
                declareRuleParameter(module, rb, "__air_param_argrep", *rep);
            task.setRepeatCount(255);
            task->setAttr("air.host_chain_repeat", FlatSymbolRefAttr::get(rp));
            task->removeAttr("air.host_chain_runs_from");
            task->removeAttr("air.host_chain_runs_div");
            task->removeAttr("air.host_chain_runs_static");
          }
        }
        if (auto from = task->getAttrOfType<DenseI64ArrayAttr>(
                "air.host_chain_runs_from")) {
          auto div =
              task->getAttrOfType<IntegerAttr>("air.host_chain_runs_div");
          OpBuilder rb(task);
          auto fixed =
              task->getAttrOfType<IntegerAttr>("air.host_chain_runs_static");
          Value sum = arith::ConstantIndexOp::create(
              rb, loc, fixed ? fixed.getInt() : 0);
          for (int64_t id : from.asArrayRef()) {
            air::ChannelIssueOp issue = issueOf(id);
            if (!issue || !issue.getCount())
              return LogicalResult(
                  task->emitOpError("of a host chain has no run-time count "
                                    "for transfer ")
                  << id);
            FailureOr<Value> c = hoist(issue.getCount(), rb, lenMap);
            if (failed(c))
              return LogicalResult(
                  issue->emitOpError("has a host chain's count that is not "
                                     "computed from the sequence's "
                                     "arguments"));
            sum = arith::AddIOp::create(rb, loc, sum, *c);
          }
          Value runs = arith::DivUIOp::create(
              rb, loc, sum,
              arith::ConstantIndexOp::create(rb, loc, div ? div.getInt() : 1));
          Value repeat = arith::IndexCastOp::create(
              rb, loc, rb.getI32Type(),
              arith::SubIOp::create(
                  rb, loc, runs, arith::ConstantIndexOp::create(rb, loc, 1)));
          task.getRepeatCountValMutable().assign(repeat);
          task.removeRepeatCountAttr();
          task->removeAttr("air.host_chain_runs_from");
          task->removeAttr("air.host_chain_runs_div");
          task->removeAttr("air.host_chain_runs_static");
        }
        SmallVector<AIE::DMABDOp> bds;
        task.walk([&](AIE::DMABDOp bd) { bds.push_back(bd); });
        for (AIE::DMABDOp bd : bds) {
          auto a = bd->getAttrOfType<IntegerAttr>("air.host_chain");
          if (!a)
            return LogicalResult(
                bd->emitOpError("in a host chain stands for no transfer"));
          air::ChannelIssueOp issue = issueOf(a.getInt());
          if (!issue)
            return LogicalResult(
                first->emitOpError("leaves a BD of its host chain without a "
                                   "length"));
          if (bd.getStaticSizes() && !bd.getStaticSizes()->empty())
            return LogicalResult(
                bd->emitOpError("of a host chain has a multi-dimensional "
                                "pattern; only a whole-buffer one is "
                                "supported"));
          auto bound = issue->getAttrOfType<IntegerAttr>("air.length_bound");
          int64_t full = bd.getLenInBytes() * 8 /
                         cast<BaseMemRefType>(bd.getBuffer().getType())
                             .getElementTypeBitWidth();
          if (!bound || full % bound.getInt())
            return LogicalResult(
                bd->emitOpError("of a host chain: its length is no whole "
                                "number of the transfer's outer units"));
          // elements per unit of the transfer's run-time outer size
          int64_t unit = full / bound.getInt();
          OpBuilder lb(task);
          // A full ELF holds no computed BD word: the host writes the
          // length's (and offset's) parameter to the scratchpad.
          if (clOutputElf) {
            bd.getLenMutable().clear();
            // (a chain with only a run-time offset has a constant length)
            if (std::optional<int64_t> c =
                    getConstantIntValue(issue.getLength())) {
              bd.setStaticLenAttr(lb.getI32IntegerAttr(unit * *c));
            } else {
              std::optional<SeqArgRule> lr = seqArgRule(issue.getLength());
              if (!lr || lr->scale <= 0 || lr->addend < 0)
                return LogicalResult(issue->emitOpError(
                    "has a host chain's length that a full ELF cannot hold: "
                    "it must be scale * floor((x + c) / d) + addend in one "
                    "sequence argument x"));
              SeqArgRule raw = *lr;
              raw.scale = 1;
              raw.addend = 0;
              StringAttr lp =
                  declareRuleParameter(module, lb, "__air_param_arglen", raw);
              bd.setStaticLenAttr(lb.getI32IntegerAttr(unit * lr->addend));
              bd.setLengthParameterAttr(FlatSymbolRefAttr::get(lp));
              bd.setLengthUnitAttr(lb.getI32IntegerAttr(unit * lr->scale));
            }
            if (Value off = issue.getOffset()) {
              std::optional<SeqArgRule> orule = seqArgRule(off);
              // A memtile BD's address counts 4-byte words: an offset into
              // narrower elements is a parameter in whole words.
              int64_t ebytes = cast<BaseMemRefType>(bd.getBuffer().getType())
                                   .getElementTypeBitWidth() /
                               8;
              int64_t k = ebytes && ebytes < 4 ? 4 / ebytes : 1;
              if (orule && k > 1) {
                if (orule->scale % k || orule->addend % k)
                  orule.reset();
                else {
                  orule->scale /= k;
                  orule->addend /= k;
                  bd.setOffsetUnit(k);
                }
              }
              if (!orule)
                return LogicalResult(issue->emitOpError(
                    "has a host chain's offset that a full ELF cannot hold"));
              StringAttr offP = declareRuleParameter(
                  module, lb, "__air_param_argoff", *orule);
              bd.setOffsetParameterAttr(FlatSymbolRefAttr::get(offP));
            }
            bd->removeAttr("air.host_chain");
            continue;
          }
          FailureOr<Value> hl = hoist(issue.getLength(), lb, lenMap);
          if (failed(hl))
            return LogicalResult(
                issue->emitOpError("has a host chain's length that is not "
                                   "computed from the sequence's arguments"));
          // A BD word is i32; lengths and offsets are never negative.
          auto toI32 = [&](Value v) -> Value {
            Type i32 = lb.getI32Type();
            if (v.getType().isIndex())
              return arith::IndexCastOp::create(lb, loc, i32, v);
            unsigned w = v.getType().getIntOrFloatBitWidth();
            if (w < 32)
              return arith::ExtUIOp::create(lb, loc, i32, v);
            if (w > 32)
              return arith::TruncIOp::create(lb, loc, i32, v);
            return v;
          };
          Value n = toI32(*hl);
          Value len = arith::MulIOp::create(
              lb, loc, n,
              arith::ConstantIntOp::create(lb, loc, lb.getI32Type(), unit));
          bd.getLenMutable().assign(len);
          bd.removeStaticLenAttr();
          // The issue's run-time offset, in elements, adds to the BD's
          // static offset.
          if (Value off = issue.getOffset()) {
            FailureOr<Value> ho = hoist(off, lb, lenMap);
            if (failed(ho))
              return LogicalResult(issue->emitOpError(
                  "has a host chain's offset that is not computed from the "
                  "sequence's arguments"));
            Value o = toI32(*ho);
            int64_t base = 0;
            if (auto so = bd.getStaticOffset())
              base = *so;
            if (base)
              o = arith::AddIOp::create(
                  lb, loc, o,
                  arith::ConstantIntOp::create(lb, loc, lb.getI32Type(), base));
            bd.getOffsetMutable().assign(o);
            bd.removeStaticOffsetAttr();
          }
          bd->removeAttr("air.host_chain");
        }
        return task;
      };
      auto segAttr =
          tmpl->getAttrOfType<DenseI64ArrayAttr>("air.host_chain_segment");
      if (!segAttr) {
        FailureOr<AIEX::DMAConfigureTaskOp> task = instantiate(tmpl);
        if (failed(task))
          return failure();
        b.setInsertionPointAfter(*task);
        AIEX::DMAStartTaskOp::create(b, loc, task->getResult());
        OpBuilder e(func.getBody().back().getTerminator());
        AIEX::DMAAwaitTaskOp::create(e, loc, task->getResult());
        continue;
      }
      // A chain cut into segments (see air-to-aie): its first segment starts
      // here, the others run one after another, each once the one before it is
      // done (its BDs then free), from after the dispatch's last DDR transfer
      // is issued: the transfers that feed the chain are queued by then.
      int64_t nseg = segAttr[1], runs = segAttr[2];
      SmallVector<AIEX::DMAConfigureTaskOp> segs(nseg);
      tmpl->getParentOfType<AIE::DeviceOp>().walk(
          [&](AIEX::DMAConfigureTaskOp t) {
            auto o =
                t->getAttrOfType<DenseI64ArrayAttr>("air.host_chain_segment");
            if (o && o[3] == segAttr[3])
              segs[o[0]] = t;
          });
      SmallVector<AIEX::DMAConfigureTaskOp> made;
      for (AIEX::DMAConfigureTaskOp t : segs) {
        if (!t)
          return tmpl->emitOpError("is a host chain with a segment missing");
        // (each segment's constants from its holder come along too)
        t.walk([&](Operation *op) {
          for (Value v : op->getOperands()) {
            Operation *def = v.getDefiningOp();
            if (def && !map.contains(v) && !t->isAncestor(def) &&
                def->getParentOp() == t->getParentOp() && mlir::isPure(def) &&
                !def->getNumRegions() && !def->getNumOperands())
              map.map(v, b.clone(*def)->getResult(0));
          }
        });
        FailureOr<AIEX::DMAConfigureTaskOp> task = instantiate(t);
        if (failed(task))
          return failure();
        made.push_back(*task);
      }
      b.setInsertionPointAfter(made.back());
      AIEX::DMAStartTaskOp::create(b, loc, made.front().getResult());
      // The other segments wait, configured and tagged, for the end of the
      // pass (placeHostChainSegments), when the sequence's DDR transfers and
      // waits are in their final order. Their DDR transfers may not be in a
      // loop (a loop of one trip -- the launch's, say -- is no loop) or under
      // a condition.
      std::string why;
      func.walk([&](airrt::DmaMemcpyNdOp dma) {
        for (Operation *p = dma->getParentOp(); p != func;
             p = p->getParentOp()) {
          if (isa<scf::IfOp, scf::IndexSwitchOp, affine::AffineIfOp>(p)) {
            why = "under a condition";
            return WalkResult::interrupt();
          }
          std::optional<int64_t> trips;
          if (auto f = dyn_cast<scf::ForOp>(p))
            trips = air::getStaticScfForTripCountAsInt(f);
          else if (auto f = dyn_cast<affine::AffineForOp>(p))
            trips = air::getStaticAffineForTripCountAsInt(f);
          else if (!isa<scf::ParallelOp, affine::AffineParallelOp>(p))
            continue;
          if (trips != 1) {
            why = "in a loop";
            return WalkResult::interrupt();
          }
        }
        return WalkResult::advance();
      });
      if (!why.empty())
        return tmpl->emitOpError(
                   "is a host chain cut into segments; the host places its "
                   "later segments among the dispatch's DDR transfers, but it "
                   "issues them ")
               << why;
      OpBuilder ab(made.front());
      for (auto [k, t] : llvm::enumerate(made))
        t->setAttr(kSegmentTag,
                   ab.getDenseI64ArrayAttr({hostChainCount, int64_t(k), runs,
                                            int64_t(made.size())}));
      hostChainCount++;
    }
    for (air::ChannelIssueOp issue : issues)
      issue.erase();
    return success();
  }

  // Release core-started tasks to their cores. Arms written back to back
  // form a batch: the host sets the core's lock to the batch size, so each
  // core issue consumes one armed BD. Lock writes are absolute, so a batch
  // is released only once the previous one has completed; every task is
  // awaited and freed before its block ends, so a rolled loop re-arms the
  // same BDs each iteration.
  // A transfer the host sizes at run time (an air.channel.issue outside any
  // core): its descriptor waits in @__air_issue_templates. A shim MM2S of its
  // column streams the control packets that set its length and start it,
  // from a table in a hidden last argument holding one entry per length; the
  // entry for this length is a run-time offset into it.
  LogicalResult lowerHostIssues(ModuleOp module) {
    SmallVector<air::ChannelIssueOp> issues;
    module.walk([&](air::ChannelIssueOp op) { issues.push_back(op); });
    constexpr int64_t entryWords = 6;
    llvm::MapVector<func::FuncOp, SmallVector<int32_t>> tables;
    SmallVector<std::tuple<air::ChannelIssueOp, int64_t, StringAttr>> reads;
    SmallVector<int64_t> bounds;
    for (air::ChannelIssueOp issue : issues) {
      auto func = issue->getParentOfType<func::FuncOp>();
      auto device = issue->getParentOfType<AIE::DeviceOp>();
      auto bound = issue->getAttrOfType<IntegerAttr>("air.length_bound");
      if (!func || !device || !issue.getLength() || !bound)
        return issue->emitOpError("is not a host-issued length");
      if (issue.getAsyncToken() && !issue.getAsyncToken().use_empty())
        return issue->emitOpError("is ordered by its token, which the host "
                                  "sequence cannot express");
      const auto &tm = device.getTargetModel();
      AIEX::DMAConfigureTaskOp tmpl;
      device.walk([&](AIEX::DMAConfigureTaskOp t) {
        auto id = t->getAttrOfType<IntegerAttr>("air.device_issue");
        if (id && id.getInt() == static_cast<int64_t>(issue.getIssueId()))
          tmpl = t;
      });
      // The descriptor: a template on chip, or the shim task of an L3 put.
      AIE::TileOp tile;
      AIE::DMAChannelDir dir;
      int tchan;
      uint32_t bdId;
      int64_t lenWords;
      std::optional<AIE::PacketInfoAttr> packet;
      if (tmpl) {
        auto bd = *tmpl.getBody().getOps<AIE::DMABDOp>().begin();
        tile = cast<AIE::TileOp>(tmpl.getTile().getDefiningOp());
        dir = tmpl.getDirection();
        tchan = tmpl.getChannel();
        bdId = *bd.getBdId();
        lenWords = bd.getLenInBytes() / 4;
        if (auto p = bd.getPacket())
          packet = *p;
      } else {
        airrt::DmaMemcpyNdOp put;
        func.walk([&](airrt::DmaMemcpyNdOp d) {
          if (d->hasAttr("air.host_issue") &&
              d->getAttr("air.device_issue") == issue.getIssueIdAttr())
            put = d;
        });
        auto alloc =
            put ? air::lookupBySymName<AIE::ShimDMAAllocationOp>(
                      device, put->getAttrOfType<FlatSymbolRefAttr>("metadata")
                                  .getValue())
                : AIE::ShimDMAAllocationOp();
        if (!alloc)
          return issue->emitOpError("has no descriptor to patch");
        tile = cast<AIE::TileOp>(alloc.getTile().getDefiningOp());
        dir = alloc.getChannelDir();
        tchan = alloc.getChannelIndex();
        bdId = put->getAttrOfType<IntegerAttr>("air.device_issue_bd").getInt();
        int64_t elems = 1;
        for (OpFoldResult l : put.getMixedLengths())
          elems *= *getConstantIntValue(l);
        lenWords = elems *
                   cast<MemRefType>(put.getMemref().getType())
                       .getElementTypeBitWidth() /
                   32;
      }
      // The host checks the length against the table before it dispatches.
      // One length per dispatch also makes every issue of the descriptor
      // write the same word, so one landing while an earlier start is still
      // queued changes nothing.
      int64_t scale, addend;
      BlockArgument lenArg =
          affineInSequenceArg(issue.getLength(), scale, addend,
                              /*widenOnly=*/true, /*funcArg=*/true);
      if (!lenArg)
        return issue->emitOpError(
            "length is not affine in one argument of the sequence");
      bounds.append({static_cast<int64_t>(lenArg.getArgNumber()), scale, addend,
                     bound.getInt()});
      int col = tile.getCol(), row = tile.getRow();
      // The controller id the shim's completion tokens go out under; the
      // host programs it into the channel before it waits on one.
      if (tm.isShimNOCTile(col, row) && !tile->hasAttr("controller_id"))
        tile->setAttr(
            "controller_id",
            AIE::PacketInfoAttr::get(
                module.getContext(), 0,
                tm.getTileToControllerIdMap(true).lookup({col, row})));
      if (lenWords % bound.getInt())
        return issue->emitOpError("its length unit is not a whole word");
      int64_t unitWords = lenWords / bound.getInt();

      // The control packets' route: a free shim MM2S of the column.
      OpBuilder db(device.getBody()->getTerminator());
      auto shim = AIE::TileOp::getOrCreate(db, device, col, 0);
      llvm::DenseSet<int> usedChans, usedIds;
      device.walk([&](Operation *op) {
        if (auto a = dyn_cast<AIE::ShimDMAAllocationOp>(op)) {
          if (a.getTile() == shim.getResult() &&
              a.getChannelDir() == AIE::DMAChannelDir::MM2S)
            usedChans.insert(a.getChannelIndex());
        } else if (auto f = dyn_cast<AIE::FlowOp>(op)) {
          if (f.getSource() == shim.getResult() &&
              f.getSourceBundle() == AIE::WireBundle::DMA)
            usedChans.insert(f.getSourceChannel());
        } else if (auto p = dyn_cast<AIE::PacketFlowOp>(op)) {
          usedIds.insert(p.getID());
        } else if (auto p = dyn_cast<AIE::PacketSourceOp>(op)) {
          if (p.getTile() == shim.getResult() &&
              p.getBundle() == AIE::WireBundle::DMA)
            usedChans.insert(p.getChannel());
        }
      });
      for (auto &[t, id] : tm.getTileToControllerIdMap(true))
        usedIds.insert(id);
      int chan = 0;
      while (usedChans.contains(chan))
        chan++;
      int pkt = 1;
      while (usedIds.contains(pkt))
        pkt++;
      if (chan > 1)
        return issue->emitOpError("has no free shim MM2S channel in column ")
               << col << " to stream its control packets";
      auto flow =
          AIE::PacketFlowOp::create(db, issue.getLoc(), pkt, nullptr, nullptr);
      {
        OpBuilder::InsertionGuard g(db);
        db.createBlock(&flow.getPorts());
        AIE::PacketSourceOp::create(db, issue.getLoc(), shim,
                                    AIE::WireBundle::DMA, chan);
        AIE::PacketDestOp::create(db, issue.getLoc(), tile,
                                  AIE::WireBundle::TileControl, 0);
        AIE::EndOp::create(db, issue.getLoc());
      }
      std::string name = "__air_ctrltab_" + std::to_string(issue.getIssueId());
      AIE::ShimDMAAllocationOp::create(db, issue.getLoc(), name, shim,
                                       AIE::DMAChannelDir::MM2S, chan,
                                       /*plio=*/false, nullptr,
                                       /*consumed_by=*/nullptr);

      // One entry per length: write word 0, then queue the BD.
      const AIE::DmaBdLayout *layout = tm.getDmaBdLayout(col, row);
      uint32_t localMask = (1u << tm.getRowShift()) - 1;
      uint32_t word0Addr =
          tm.getDmaBdAddress(col, row, bdId, tchan, dir) & localMask;
      uint32_t queueAddr =
          tm.getLocalDmaControlAddress(col, row, tchan, dir) + 4;
      uint32_t fields = 0;
      if (packet)
        fields = layout->enablePacket.place(1) |
                 layout->packetType.place(packet->getPktType()) |
                 layout->packetId.place(packet->assignedId());
      // A shim task's completion token is what the host waits on.
      uint32_t queueWord =
          tm.isShimNOCTile(col, row) ? (1u << 31) | bdId : bdId;
      uint32_t hdr = air::ctrlPacketHeader(col, 0, pkt);
      auto &table = tables[func];
      int64_t base = table.size();
      for (int64_t v = 1; v <= bound.getInt(); v++) {
        for (uint32_t w :
             {hdr, air::ctrlPacketWord(pkt, false, 1, word0Addr),
              fields | layout->bufferLength.place(v * unitWords), hdr,
              air::ctrlPacketWord(pkt, false, 1, queueAddr), queueWord})
          table.push_back(static_cast<int32_t>(w));
      }
      reads.push_back(
          {issue, base, StringAttr::get(module.getContext(), name)});
    }

    // The table is the function's last argument; the host fills it.
    llvm::DenseMap<func::FuncOp, Value> tableArg;
    for (auto &[func, table] : tables) {
      auto ty = MemRefType::get({static_cast<int64_t>(table.size())},
                                IntegerType::get(module.getContext(), 32));
      if (failed(func.insertArgument(func.getNumArguments(), ty, {},
                                     func.getLoc())))
        return func->emitOpError("cannot take the control-packet table");
      tableArg[func] = func.getArgument(func.getNumArguments() - 1);
      if (module->hasAttr("air.ctrl_table"))
        return func->emitOpError("is a second sequence with a control-packet "
                                 "table; only one is supported");
      module->setAttr("air.ctrl_table",
                      DenseI32ArrayAttr::get(module.getContext(), table));
      appendHostBounds(module, bounds);
    }
    for (auto &[issue, base, name] : reads) {
      OpBuilder b(issue);
      Location loc = issue.getLoc();
      auto i64 = [&](int64_t v) -> Value {
        return arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(v));
      };
      Value len =
          arith::IndexCastOp::create(b, loc, b.getI64Type(), issue.getLength());
      Value off = arith::AddIOp::create(
          b, loc,
          arith::MulIOp::create(b, loc,
                                arith::SubIOp::create(b, loc, len, i64(1)),
                                i64(entryWords)),
          i64(base));
      SmallVector<OpFoldResult> offsets{b.getI64IntegerAttr(0),
                                        b.getI64IntegerAttr(0),
                                        b.getI64IntegerAttr(0), off};
      SmallVector<OpFoldResult> lengths{
          b.getI64IntegerAttr(1), b.getI64IntegerAttr(1),
          b.getI64IntegerAttr(1), b.getI64IntegerAttr(entryWords)};
      SmallVector<OpFoldResult> strides{
          b.getI64IntegerAttr(0), b.getI64IntegerAttr(0),
          b.getI64IntegerAttr(0), b.getI64IntegerAttr(1)};
      auto dma = airrt::DmaMemcpyNdOp::create(
          b, loc, TypeRange{airrt::EventType::get(b.getContext())},
          arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0)), i64(0),
          i64(0), tableArg[issue->getParentOfType<func::FuncOp>()], offsets,
          lengths, strides);
      dma->setAttr("metadata", FlatSymbolRefAttr::get(name));
      airrt::WaitAllOp::create(b, loc, Type(), ValueRange{dma.getEvent()});
      issue.erase();
    }
    return success();
  }

  LogicalResult armDeviceIssuedTasks(ModuleOp module) {
    // Descriptors cores patch on chip (air-to-aie parks them in
    // @__air_issue_templates): each runtime sequence of their device writes
    // them first, then lets the cores go. Their buffers do not move, so once
    // per dispatch is enough.
    SmallVector<AIE::RuntimeSequenceOp> holders;
    module.walk([&](AIE::RuntimeSequenceOp s) {
      if (s.getSymName() == "__air_issue_templates")
        holders.push_back(s);
    });
    // Not into the funcs the cores call: those are core code.
    DenseSet<Operation *> coreFuncs = functionsCalledByCores(module);
    for (AIE::RuntimeSequenceOp holder : holders) {
      auto device = holder->getParentOfType<AIE::DeviceOp>();
      SmallVector<Block *> bodies;
      device.walk([&](Operation *op) {
        if ((isa<AIE::RuntimeSequenceOp>(op) && op != holder) ||
            (isa<func::FuncOp>(op) && !op->getRegion(0).empty() &&
             !coreFuncs.contains(op)))
          bodies.push_back(&op->getRegion(0).front());
      });
      for (Block *body : bodies) {
        OpBuilder b(body, body->begin());
        IRMapping map;
        // Each core may start one iteration per launch iteration of this
        // dispatch, once the descriptors are written.
        llvm::MapVector<StringAttr, int64_t> locks;
        for (Operation &op : holder.getBody().front()) {
          if (op.hasAttr("air.host_chain"))
            continue;
          b.clone(op, map);
          if (auto lock =
                  op.getAttrOfType<StringAttr>("air.device_issue_lock")) {
            auto n =
                op.getAttrOfType<IntegerAttr>("air.device_issue_iterations");
            locks[lock] = std::max(locks.lookup(lock), n ? n.getInt() : 1);
          }
        }
        for (auto &[name, iterations] : locks) {
          auto lock =
              air::lookupBySymName<AIE::LockOp>(device, name.getValue());
          if (!lock)
            return holder->emitOpError("has no core lock ") << name;
          Value count = arith::ConstantIntOp::create(
              b, holder.getLoc(), b.getI32Type(), iterations);
          AIEX::SetLockOp::create(b, holder.getLoc(), lock.getResult(), count)
              ->setAttr("air.device_issue", b.getUnitAttr());
        }
      }
      holder.erase();
    }

    // Sequences may still be func.func ops here.
    SmallVector<Operation *> seqs;
    module.walk([&](func::FuncOp f) { seqs.push_back(f); });
    module.walk([&](AIE::RuntimeSequenceOp s) { seqs.push_back(s); });
    for (Operation *seq : seqs) {
      auto device = seq->getParentOfType<AIE::DeviceOp>();
      if (!device || seq->getRegion(0).empty())
        continue;
      llvm::SetVector<Block *> blocks;
      // Per core: its tasks, and whether one is started an uncounted number
      // of times.
      llvm::MapVector<StringAttr, SmallVector<AIEX::DMAConfigureTaskForOp>>
          coreTasks;
      llvm::DenseSet<StringAttr> uncounted;
      seq->walk([&](AIEX::DMAConfigureTaskForOp t) {
        auto lock = t->getAttrOfType<StringAttr>("air.device_issue_lock");
        if (!lock)
          return;
        blocks.insert(t->getBlock());
        if (lock.getValue().empty())
          return;
        coreTasks[lock].push_back(t);
        auto n = t->getAttrOfType<IntegerAttr>("air.device_issue_count");
        if (n && n.getInt() == 0)
          uncounted.insert(lock);
      });
      // Each block arms its own batch. For such a core, two blocks that can
      // both run in one dispatch are two batches of a run; only the arms of
      // two branches of one choice are a single batch.
      for (auto &[lock, tasks] : coreTasks) {
        if (!uncounted.contains(lock))
          continue;
        Block *first = tasks.front()->getBlock();
        for (auto t : tasks) {
          Block *other = t->getBlock();
          Operation *parent = first->getParentOp();
          if (other == first || (isa<scf::IfOp, scf::IndexSwitchOp>(parent) &&
                                 other->getParentOp() == parent &&
                                 other->getParent() != first->getParent()))
            continue;
          return t->emitOpError("is armed in another block than an earlier "
                                "transfer of its core, which may have left "
                                "arms for this one to take before it is "
                                "written")
                     .attachNote(tasks.front().getLoc())
                 << "the earlier transfer";
        }
      }
      for (Block *b : blocks)
        if (failed(armDeviceIssuedTasks(device, *b)))
          return failure();
    }
    return success();
  }

  LogicalResult armDeviceIssuedTasks(AIE::DeviceOp device, Block &body) {
    using Tasks = SmallVector<AIEX::DMAConfigureTaskForOp>;
    // The host waits for no start of an uncounted task (count 0), so a host
    // task on the same shim channel could overtake them: refuse one.
    auto channelOf = [&](AIEX::DMAConfigureTaskForOp t) {
      auto alloc = air::lookupBySymName<AIE::ShimDMAAllocationOp>(
          device, t.getAlloc().getLeafReference().getValue());
      auto tile = cast<AIE::TileOp>(alloc.getTile().getDefiningOp());
      return std::make_tuple(tile.getCol(),
                             static_cast<int>(alloc.getChannelDir()),
                             static_cast<int>(alloc.getChannelIndex()));
    };
    auto startedByCore = [](AIEX::DMAConfigureTaskForOp t) {
      auto lock = t->getAttrOfType<StringAttr>("air.device_issue_lock");
      return lock && !lock.getValue().empty();
    };
    std::map<std::tuple<int, int, int>, AIEX::DMAConfigureTaskForOp> uncounted;
    body.walk([&](AIEX::DMAConfigureTaskForOp t) {
      auto n = t->getAttrOfType<IntegerAttr>("air.device_issue_count");
      if (startedByCore(t) && n && n.getInt() == 0)
        uncounted.try_emplace(channelOf(t), t);
    });
    if (!uncounted.empty()) {
      LogicalResult shared = success();
      body.walk([&](AIEX::DMAConfigureTaskForOp t) {
        if (startedByCore(t))
          return WalkResult::advance();
        auto it = uncounted.find(channelOf(t));
        if (it == uncounted.end())
          return WalkResult::advance();
        t->emitOpError("shares its shim channel with transfers a core starts "
                       "an uncounted number of times, which the host cannot "
                       "order it after")
                .attachNote(it->second.getLoc())
            << "the core-started transfer";
        shared = failure();
        return WalkResult::interrupt();
      });
      if (failed(shared))
        return failure();
    }
    llvm::MapVector<StringAttr, Tasks> pending, outstanding;
    // A core takes an arm when it first starts a transfer in a run, so one
    // it starts an uncounted number of times may leave its arm unused. Only
    // a count that arms the whole run clears what the last run left.
    llvm::DenseSet<StringAttr> uncountedLocks;
    for (auto t : body.getOps<AIEX::DMAConfigureTaskForOp>()) {
      auto n = t->getAttrOfType<IntegerAttr>("air.device_issue_count");
      if (startedByCore(t) && n && n.getInt() == 0)
        uncountedLocks.insert(
            t->getAttrOfType<StringAttr>("air.device_issue_lock"));
    }
    llvm::DenseSet<std::pair<StringAttr, Attribute>> armed;
    // A token the core requests goes out under the controller id in the
    // channel's control register, which only a host push would set.
    llvm::DenseSet<std::pair<int, int>> tokenChannels;
    auto programTokenId = [&](OpBuilder &b,
                              AIEX::DMAConfigureTaskForOp t) -> LogicalResult {
      auto alloc = air::lookupBySymName<AIE::ShimDMAAllocationOp>(
          device, t.getAlloc().getLeafReference().getValue());
      auto tile = cast<AIE::TileOp>(alloc.getTile().getDefiningOp());
      if (!tokenChannels.insert({tile.getCol(), alloc.getChannelIndex()})
               .second)
        return success();
      auto id = tile->getAttrOfType<AIE::PacketInfoAttr>("controller_id");
      if (!id || !id.getPktId())
        return t->emitOpError("has no controller id on its shim tile");
      uint32_t ctrl = device.getTargetModel().getDmaControlAddress(
          tile.getCol(), tile.getRow(), alloc.getChannelIndex(),
          alloc.getChannelDir());
      auto c = [&](uint32_t v) -> Value {
        return arith::ConstantIntOp::create(b, t.getLoc(), b.getI32Type(),
                                            static_cast<int32_t>(v));
      };
      AIEX::NpuMaskWrite32Op::create(b, t.getLoc(), c(ctrl),
                                     c(id.assignedId() << 8), c(0x1F00),
                                     nullptr, nullptr, nullptr);
      return success();
    };
    // The core queued the task with a token, which the DMA-task verifier
    // cannot see, so wait on the channel directly.
    auto retire = [&](OpBuilder &b, Tasks &tasks) {
      for (auto t : tasks) {
        auto alloc = air::lookupBySymName<AIE::ShimDMAAllocationOp>(
            device, t.getAlloc().getLeafReference().getValue());
        auto tile = cast<AIE::TileOp>(alloc.getTile().getDefiningOp());
        auto c = [&](int64_t v) -> Value {
          return arith::ConstantIntOp::create(b, t.getLoc(), b.getI32Type(), v);
        };
        // One completion token per start.
        int64_t starts = 1;
        if (auto n = t->getAttrOfType<IntegerAttr>("air.device_issue_count"))
          starts = n.getInt();
        for (int64_t i = 0; i < starts; ++i)
          AIEX::NpuSyncOp::create(
              b, t.getLoc(), c(tile.getCol()), c(tile.getRow()),
              c(static_cast<int64_t>(alloc.getChannelDir())),
              c(alloc.getChannelIndex()), c(1), c(1));
        AIEX::DMAFreeTaskOp::create(b, t.getLoc(), t.getResult());
      }
      tasks.clear();
    };
    auto flush = [&](OpBuilder &b) -> LogicalResult {
      for (auto &[lockName, tasks] : pending) {
        if (tasks.empty())
          continue;
        // Host-started tasks (empty lock name) have no core lock to release.
        auto lock = lockName.getValue().empty()
                        ? AIE::LockOp()
                        : air::lookupBySymName<AIE::LockOp>(device, lockName);
        if (!lock && !lockName.getValue().empty())
          return tasks.front()->emitOpError("has no core lock ")
                 << lockName << " to release";
        retire(b, outstanding[lockName]);
        for (auto t : tasks)
          if (failed(programTokenId(b, t)))
            return failure();
        if (lock) {
          if (uncountedLocks.contains(lockName) &&
              !armed
                   .insert({lockName,
                            tasks.front()->getAttr(air::attrs::LaunchWave)})
                   .second)
            return tasks.front()->emitOpError(
                "is armed after an earlier batch of its core's transfers in "
                "the same run, which may have left arms for this batch's "
                "starts to take before it is written");
          Value n = arith::ConstantIntOp::create(b, tasks.front().getLoc(),
                                                 b.getI32Type(), tasks.size());
          AIEX::SetLockOp::create(b, tasks.front().getLoc(), lock.getResult(),
                                  n)
              ->setAttr("air.device_issue", b.getUnitAttr());
        }
        outstanding[lockName] = std::move(tasks);
        tasks.clear();
      }
      return success();
    };
    for (Operation &op : llvm::make_early_inc_range(body)) {
      auto task = dyn_cast<AIEX::DMAConfigureTaskForOp>(op);
      if (auto lockName =
              task ? task->getAttrOfType<StringAttr>("air.device_issue_lock")
                   : nullptr) {
        pending[lockName].push_back(task);
        continue;
      }
      OpBuilder b(&op);
      llvm::StringSet<> channels;
      bool waits = false;
      op.walk([&](Operation *o) {
        if (auto t = dyn_cast<AIEX::DMAConfigureTaskForOp>(o))
          channels.insert(t.getAlloc().getLeafReference().getValue());
        waits |= isa<AIEX::NpuSyncOp, AIEX::DMAAwaitTaskOp>(o);
      });
      auto onChannels = [&](const Tasks &tasks) {
        return llvm::any_of(tasks, [&](AIEX::DMAConfigureTaskForOp t) {
          return channels.contains(t.getAlloc().getLeafReference().getValue());
        });
      };
      // Tasks the cores start are armed and their cores released before
      // anything that may wait on their transfers, and before a host task on
      // one of their channels. Host tasks on other channels go ahead:
      // releasing the cores batch by batch would make each batch wait for the
      // last. A task the host starts itself is armed at once.
      if (waits || llvm::any_of(pending, [&](auto &kv) {
            return !kv.second.empty() &&
                   (kv.first.getValue().empty() || onChannels(kv.second));
          }))
        if (failed(flush(b)))
          return failure();
      // A host task queued behind core-started ones on the same channel waits
      // for them; otherwise it would overtake them in the channel's queue.
      for (auto &[lockName, tasks] : outstanding)
        if (onChannels(tasks))
          retire(b, tasks);
    }
    OpBuilder b(device.getContext());
    if (!body.empty() && body.back().hasTrait<OpTrait::IsTerminator>())
      b.setInsertionPoint(&body.back());
    else
      b.setInsertionPointToEnd(&body);
    if (failed(flush(b)))
      return failure();
    for (auto &[lockName, tasks] : outstanding)
      retire(b, tasks);
    return success();
  }

  // Pace the shim feeds that are kept in order, after the awaits and frees
  // the conversion emits.
  void paceShimFeeds(ModuleOp module) {
    // Either container is possible here: the rolled path has already turned
    // the control func into its runtime_sequence.
    SmallVector<Operation *> funcOps;
    module.walk([&](func::FuncOp f) { funcOps.push_back(f); });
    module.walk([&](AIE::RuntimeSequenceOp s) { funcOps.push_back(s); });
    for (auto f : funcOps)
      if (auto device = f->getParentOfType<AIE::DeviceOp>())
        if (!f->getRegion(0).empty())
          synthesizeDoubleBufferedAwaits(f, device, /*depth=*/2);
  }

  // A shim channel's task queue holds getDmaTaskQueueDepth() tasks, and a
  // push to a full queue is dropped. For drains kept in order with their feeds
  // (air.preserve_shim_dma_order, which boundShimFeedBursts leaves alone),
  // air-to-std arms at most that many of a channel's drains ahead and leaves
  // the rest where the program put them. Here, before configuring drain i of a
  // block, await drain i - depth of its channel unless it is already awaited;
  // that also frees its descriptor.
  void capShimDrains(Operation *f, AIE::DeviceOp device) {
    unsigned depth = device.getTargetModel().getDmaTaskQueueDepth();
    if (!depth)
      return;
    SmallVector<Block *> blocks;
    f->walk([&](Block *b) { blocks.push_back(b); });
    for (Block *blk : blocks) {
      llvm::MapVector<std::pair<Operation *, int64_t>,
                      SmallVector<AIEX::DMAConfigureTaskForOp>>
          byChannel;
      for (Operation &o : *blk) {
        auto cfg = dyn_cast<AIEX::DMAConfigureTaskForOp>(&o);
        if (!cfg || !cfg->hasAttr(air::attrs::PreserveShimDmaOrder))
          continue;
        auto alloc = AIE::ShimDMAAllocationOp::getForSymbol(
            device, cfg.getAlloc().getLeafReference().getValue());
        if (!alloc || alloc.getChannelDir() != AIE::DMAChannelDir::S2MM)
          continue;
        auto &chan = byChannel[{alloc.getTile().getDefiningOp(),
                                (int64_t)alloc.getChannelIndex()}];
        chan.push_back(cfg);
        if (chan.size() <= depth)
          continue;
        AIEX::DMAConfigureTaskForOp older = chan[chan.size() - 1 - depth];
        // An await of it, or of a later drain of the channel (drains retire in
        // order), before this one already frees the slot.
        bool awaited = false;
        for (size_t j = chan.size() - 1 - depth; j + 1 < chan.size(); j++)
          for (Operation *u : chan[j].getResult().getUsers())
            awaited |= isa<AIEX::DMAAwaitTaskOp>(u) && u->getBlock() == blk &&
                       u->isBeforeInBlock(cfg);
        if (awaited)
          continue;
        OpBuilder b(cfg);
        AIEX::DMAAwaitTaskOp::create(b, cfg.getLoc(), older.getResult());
      }
    }
  }

  // For shim feeds marked `air.preserve_shim_dma_order`, replace fire-and-free
  // with bounded double-buffered completion-token awaits. Such feeds are
  // coupled by a downstream broadcast/multicast consumer that advances all its
  // destinations in lockstep; with no backpressure the runtime over-commits one
  // channel's in-flight BDs while sibling channels starve, and deadlocks.
  // Keeping at most `depth` tasks in flight per channel (await task i-depth
  // before reusing its BD at start i, then drain the final `depth`) bounds the
  // in-flight set and preserves the drainable round-major schedule.
  void synthesizeDoubleBufferedAwaits(Operation *f, AIE::DeviceOp device,
                                      unsigned depth) {
    // Group marked MM2S config tasks per shim channel, in program order. Packet
    // flows that share a channel share its task queue and BDs, so they are
    // one group, named by the first of their symbols.
    llvm::MapVector<StringRef, SmallVector<AIEX::DMAConfigureTaskForOp>> groups;
    llvm::DenseMap<std::pair<Operation *, int64_t>, StringRef> groupOfChannel;
    f->walk([&](AIEX::DMAConfigureTaskForOp ct) {
      if (!ct->hasAttr(air::attrs::PreserveShimDmaOrder))
        return;
      StringRef md = ct.getAlloc().getLeafReference().getValue();
      auto allocOp = AIE::ShimDMAAllocationOp::getForSymbol(device, md);
      if (!allocOp || allocOp.getChannelDir() != AIE::DMAChannelDir::MM2S)
        return;
      auto key = std::make_pair(allocOp.getTile().getDefiningOp(),
                                (int64_t)allocOp.getChannelIndex());
      groups[groupOfChannel.try_emplace(key, md).first->second].push_back(ct);
    });
    if (groups.empty())
      return;
    // Map each config task to its start op.
    llvm::DenseMap<Operation *, AIEX::DMAStartTaskOp> startOf;
    f->walk([&](AIEX::DMAStartTaskOp st) {
      if (auto *def = st.getTask().getDefiningOp())
        startOf[def] = st;
    });

    // A segment is one (block, launch wave): a rolled body is one block and one
    // wave, a flattened multi-wave body is one block and several waves.
    auto waveOf = [](AIEX::DMAConfigureTaskForOp ct) -> int64_t {
      if (auto a = ct->getAttrOfType<IntegerAttr>(air::attrs::LaunchWave))
        return a.getInt();
      return -1;
    };
    using SegmentKey = std::pair<Block *, int64_t>;
    auto segmentOf = [&](AIEX::DMAStartTaskOp st,
                         AIEX::DMAConfigureTaskForOp ct) -> SegmentKey {
      return {st->getBlock(), waveOf(ct)};
    };
    auto keepLater = [](llvm::DenseMap<SegmentKey, AIEX::DMAStartTaskOp> &m,
                        SegmentKey key, AIEX::DMAStartTaskOp st) {
      auto &cur = m[key];
      if (!cur || cur->isBeforeInBlock(st))
        cur = st;
    };

    // Cross-channel phase barrier for coalesced feeds. After coalescing, each
    // channel contributes one task per phase, emitted phase-major across
    // channels (all channels' phase p, then all channels' phase p+1, ...). Each
    // phase feeds a distinct downstream consumer, so overlapping two phases
    // deadlocks (a per-channel double-buffer would keep phase p of one channel
    // in flight while a sibling channel is still on phase p-1). Instead drain
    // every channel's phase-p transfer before any phase-(p+1) transfer starts:
    // fire all of a phase in parallel, then await the whole phase. A new phase
    // group begins whenever a channel repeats in program order (robust to
    // varying per-phase channel counts and to fused multi-iteration launches,
    // whose waves just append more phase groups).
    SmallVector<SmallVector<AIEX::DMAConfigureTaskForOp>> phaseGroups;
    {
      SmallVector<AIEX::DMAConfigureTaskForOp> cur;
      llvm::DenseSet<StringRef> seen;
      // A phase group is a run within one block: the awaits go after the
      // group's last start, which only has a meaning among siblings.
      Block *curBlock = nullptr;
      f->walk([&](AIEX::DMAConfigureTaskForOp ct) {
        if (!ct->hasAttr(air::attrs::CoalescedShimFeed))
          return;
        StringRef c = ct.getAlloc().getLeafReference().getValue();
        auto allocOp = AIE::ShimDMAAllocationOp::getForSymbol(device, c);
        if (!allocOp || allocOp.getChannelDir() != AIE::DMAChannelDir::MM2S)
          return;
        if (seen.contains(c) || (curBlock && ct->getBlock() != curBlock)) {
          phaseGroups.push_back(cur);
          cur.clear();
          seen.clear();
        }
        curBlock = ct->getBlock();
        cur.push_back(ct);
        seen.insert(c);
      });
      if (!cur.empty())
        phaseGroups.push_back(cur);
    }
    // Each phase's last start (program order), and the segment it ends in.
    SmallVector<std::pair<AIEX::DMAStartTaskOp, SegmentKey>> phaseEnds;
    for (auto &grp : phaseGroups) {
      std::pair<AIEX::DMAStartTaskOp, SegmentKey> end = {nullptr, {}};
      for (auto ct : grp)
        if (auto st = startOf.lookup(ct.getOperation()))
          if (!end.first || end.first->isBeforeInBlock(st))
            end = {st, segmentOf(st, ct)};
      phaseEnds.push_back(end);
    }

    // Paced feeds on a channel with no coalesced run in the segment are
    // siblings of the segment's phases. A consumer may need a sibling and a
    // phase together to make progress, so neither is awaited before the other
    // has started. A sibling belongs to the first phase that ends after it, or
    // to the last phase if it is issued after all of them. The paced tail
    // therefore drains no earlier than the end of that phase, and the last
    // phase no earlier than the last sibling start. A paced task on a channel
    // that also carries a coalesced run is a leftover piece of that run, which
    // the channel orders by itself; it is not a sibling.
    llvm::DenseSet<std::pair<SegmentKey, StringRef>> coalescedIn;
    for (auto &grp : phaseGroups)
      for (auto ct : grp)
        if (auto st = startOf.lookup(ct.getOperation()))
          coalescedIn.insert(
              {segmentOf(st, ct), ct.getAlloc().getLeafReference().getValue()});
    llvm::DenseMap<SegmentKey, AIEX::DMAStartTaskOp> pacedDrainAt, siblingEnd;
    for (auto &kv : groups)
      for (auto ct : kv.second) {
        auto st = startOf.lookup(ct.getOperation());
        if (!st || ct->hasAttr(air::attrs::CoalescedShimFeed))
          continue;
        SegmentKey seg = segmentOf(st, ct);
        keepLater(pacedDrainAt, seg, st);
        if (!coalescedIn.contains(
                {seg, ct.getAlloc().getLeafReference().getValue()}))
          keepLater(siblingEnd, seg, st);
      }
    for (auto &[seg, sibling] : siblingEnd)
      for (auto &[end, phaseSeg] : phaseEnds)
        if (end && phaseSeg == seg && sibling->isBeforeInBlock(end)) {
          keepLater(pacedDrainAt, seg, end);
          break;
        }
    // `fenceEnd` forces the segment's in-flight tail to be fully drained after
    // its last start (a per-iteration fence) even when the segment fits in
    // flight; used for the per-iteration segments of a fused multi-iteration
    // launch. The whole-list single-dispatch call passes fenceEnd=false to keep
    // the original behavior (no drain when the whole channel fits in flight).
    auto paceSegment = [&](ArrayRef<AIEX::DMAConfigureTaskForOp> tasks,
                           bool fenceEnd) {
      unsigned n = tasks.size();
      if (n == 0)
        return;
      // Before reusing task i's BD (start i), await task i-depth.
      for (unsigned i = depth; i < n; i++) {
        AIEX::DMAConfigureTaskForOp ti = tasks[i];
        AIEX::DMAConfigureTaskForOp tprev = tasks[i - depth];
        auto startOp = startOf.lookup(ti.getOperation());
        if (!startOp) {
          ti->emitWarning(
              "air.preserve_shim_dma_order: paced task has no dma_start_task; "
              "backpressure await was not inserted for it");
          continue;
        }
        OpBuilder b(startOp);
        AIEX::DMAAwaitTaskOp::create(b, startOp.getLoc(), tprev.getResult());
      }
      if (!fenceEnd && n <= depth)
        return; // whole-list, fits in flight: no pacing/drain needed
      // Drain the in-flight tail after the last start. For a per-iteration
      // segment this fences the iteration: its feeds fully drain before the
      // next iteration's first start. In-flight = the last `depth` tasks once
      // pacing ran, or all `n` when the segment itself fits in flight (n <=
      // depth).
      AIEX::DMAConfigureTaskForOp tlast = tasks[n - 1];
      auto lastStart = startOf.lookup(tlast.getOperation());
      if (!lastStart) {
        tlast->emitWarning(
            "air.preserve_shim_dma_order: last paced task has no "
            "dma_start_task; drain awaits were not inserted");
        return;
      }
      // Drain after the last start in the SEGMENT, not after this channel's own
      // last start. Both honour the fence -- everything is drained before the
      // next segment's first start, which for a rolled body is the back edge --
      // but the per-channel anchor additionally serializes channels that have
      // to be in flight TOGETHER.
      //
      // A one-task segment is the sharp case: drainStart == 0, so the task is
      // awaited immediately after its own start, turning a fire-and-forget feed
      // into a synchronous one. That deadlocks whenever the transfer can only
      // complete if its consumer runs and the consumer needs a SIBLING channel
      // that has not been issued yet.
      //
      // Measured: the LFM2 hybrid's KV read-back is four one-task channels
      // (K/V for two CU pairs) consumed by four CU pairs in parallel. The
      // per-channel anchor emitted
      //     cfg K_0; start K_0; await K_0; cfg V_0; await V_0; cfg K_1; ...
      // so CU0 could not drain K_0 until V_0 arrived, and V_0 was not issued
      // until K_0 completed. It survived while a whole region still fit in the
      // memtile ring plus the CUs' own buffering -- up to 5 blocks, ATTN_MAXL
      // 80 -- and cold-deadlocked from 6 blocks (96) upward at every ring
      // depth. Anchoring at the end of the segment puts all four in flight
      // together, which is what this same design already did whenever the feeds
      // happened to coalesce instead of being paced.
      //
      // The SEGMENT, not the block: a flattened multi-wave body is several
      // segments in ONE block, and draining at the block end there would let an
      // earlier wave's in-flight set straddle the next wave. If the paced feeds
      // belong to a coalesced phase, the drain also waits for that phase to
      // start.
      AIEX::DMAStartTaskOp anchor = lastStart;
      auto drainAt = pacedDrainAt.lookup(segmentOf(lastStart, tasks[0]));
      if (drainAt && anchor->isBeforeInBlock(drainAt))
        anchor = drainAt;
      // Move past the drains started right after the last feed: a channel
      // arms only as many drains ahead as its queue holds, the rest after the
      // feeds of the work they drain. Awaiting the feeds before those drains
      // start would wait on work whose output has nowhere to go.
      for (Operation *o = anchor->getNextNode(); o; o = o->getNextNode()) {
        auto st = dyn_cast<AIEX::DMAStartTaskOp>(o);
        if (!st)
          continue;
        auto cfg = st.getTask().getDefiningOp<AIEX::DMAConfigureTaskForOp>();
        auto alloc =
            cfg ? AIE::ShimDMAAllocationOp::getForSymbol(
                      device, cfg.getAlloc().getLeafReference().getValue())
                : AIE::ShimDMAAllocationOp();
        if (!alloc || alloc.getChannelDir() != AIE::DMAChannelDir::S2MM ||
            waveOf(cfg) != waveOf(tasks[0]))
          break;
        anchor = st;
      }
      OpBuilder b(anchor);
      b.setInsertionPointAfter(anchor);
      unsigned drainStart = (n > depth) ? n - depth : 0;
      for (unsigned j = drainStart; j < n; j++) {
        AIEX::DMAConfigureTaskForOp tj = tasks[j];
        AIEX::DMAAwaitTaskOp::create(b, lastStart.getLoc(), tj.getResult());
      }
    };

    // Insert each phase's awaits after its last start, so the whole phase
    // drains before the next phase's first start; the segment's last phase
    // drains after its paced siblings have started.
    for (auto [p, grp] : llvm::enumerate(phaseGroups)) {
      AIEX::DMAStartTaskOp lastStart = phaseEnds[p].first;
      SegmentKey seg = phaseEnds[p].second;
      if (!lastStart)
        continue;
      bool lastInSegment = llvm::none_of(
          ArrayRef(phaseEnds).drop_front(p + 1),
          [&](auto &later) { return later.first && later.second == seg; });
      auto end = siblingEnd.lookup(seg);
      if (lastInSegment && end && lastStart->isBeforeInBlock(end))
        lastStart = end;
      OpBuilder b(lastStart);
      b.setInsertionPointAfter(lastStart);
      for (auto ct : grp)
        AIEX::DMAAwaitTaskOp::create(b, lastStart.getLoc(), ct.getResult());
    }

    for (auto &kv : groups) {
      // Coalesced feeds are paced by the cross-channel phase barrier below
      // (each coalesced task is a whole contiguous run feeding a distinct
      // consumer; per-channel pacing cannot prevent phase p of channel A
      // overlapping phase p-1 of channels B/C/D). Pace only the NON-coalesced
      // tasks here: a channel may hold a mix (a coalesced contiguous run plus
      // isolated non-contiguous fragments), and those fragments still need
      // per-channel backpressure -- filtering instead of skipping the whole
      // channel avoids leaving them with no synthesized awaits.
      SmallVector<AIEX::DMAConfigureTaskForOp> tasks;
      for (auto ct : kv.second)
        if (!ct->hasAttr(air::attrs::CoalescedShimFeed))
          tasks.push_back(ct);
      unsigned n = tasks.size();
      if (n == 0)
        continue;
      // Segment per launch iteration when the iteration count divides the task
      // count evenly (each iteration emits the same per-channel feeds).
      // Otherwise fall back to whole-list pacing.
      // Rolled: the wave is the loop IV, so every task in the body carries the
      // same wave index and wave segmentation collapses. Segment by block
      // instead -- a loop body and each arm of a feed select are separate
      // segments, pacing never has to pair across them, and the back edge is
      // the iteration fence the per-wave segmentation was providing.
      {
        SmallVector<AIEX::DMAConfigureTaskForOp> seg;
        Block *segBlock = nullptr;
        auto flush = [&]() {
          if (!seg.empty()) {
            paceSegment(seg, /*fenceEnd=*/true);
            seg.clear();
          }
        };
        // Segment on block, and on wave within a block: a rolled body is one
        // block and one wave, so only the block boundary fires; an already
        // flattened multi-wave block is still paced and fenced per wave, so no
        // channel's in-flight set straddles an iteration boundary.
        // waveOf is shared with the segment-anchor map built above, so the
        // segmentation here and the drain anchor there cannot drift apart.
        int64_t segWave = -1;
        for (auto ct : tasks) {
          if (ct->getBlock() != segBlock || waveOf(ct) != segWave) {
            flush();
            segBlock = ct->getBlock();
            segWave = waveOf(ct);
          }
          seg.push_back(ct);
        }
        flush();
      }
    }
  }

  // Set all X and Y values of airrt::dma_memcpy_nd ops to 0.
  void purgeAIRRtDmaXAndY(ModuleOp module) {
    auto i64Ty = IntegerType::get(module.getContext(), 64);
    SmallVector<airrt::DmaMemcpyNdOp> dmas;
    module.walk([&](airrt::DmaMemcpyNdOp dma) { dmas.push_back(dma); });
    for (auto dma : dmas) {
      OpBuilder builder(dma);
      bool resetX = !(getConstantIntValue(dma.getX()) &&
                      *getConstantIntValue(dma.getX()) == 0);
      bool resetY = !(getConstantIntValue(dma.getY()) &&
                      *getConstantIntValue(dma.getY()) == 0);
      if (resetX)
        dma.getXMutable().assign(arith::ConstantOp::create(
            builder, dma->getLoc(), i64Ty, IntegerAttr::get(i64Ty, 0)));
      if (resetY)
        dma.getYMutable().assign(arith::ConstantOp::create(
            builder, dma->getLoc(), i64Ty, IntegerAttr::get(i64Ty, 0)));
    }
  }

  void purgeDuplicateShimDmaAllocs(ModuleOp module) {
    // Process each device separately to avoid cross-device deduplication
    SmallVector<AIE::DeviceOp> devices;
    module.walk([&](AIE::DeviceOp d) { devices.push_back(d); });

    for (auto device : devices) {
      llvm::SetVector<AIE::ShimDMAAllocationOp> allocs;
      device.walk(
          [&](AIE::ShimDMAAllocationOp alloc) { allocs.insert(alloc); });
      llvm::SmallSet<AIE::ShimDMAAllocationOp, 1> uniqueAllocs;

      // Map each unique set of <dir, chan, col> to a shim dma alloc op
      // within THIS device only
      DenseMap<StringRef, StringRef> uniqueAllocMap;
      for (auto alloc : allocs) {
        std::tuple<bool, int, int> allocInfo = {
            alloc.getChannelDir() == AIE::DMAChannelDir::MM2S,
            alloc.getChannelIndex(), getColFromTileValue(alloc.getTile())};

        auto it =
            llvm::find_if(uniqueAllocs, [&](AIE::ShimDMAAllocationOp ualloc) {
              std::tuple<bool, int, int> uallocInfo = {
                  ualloc.getChannelDir() == AIE::DMAChannelDir::MM2S,
                  ualloc.getChannelIndex(),
                  getColFromTileValue(ualloc.getTile())};
              return allocInfo == uallocInfo;
            });
        if (it != uniqueAllocs.end()) {
          AIE::ShimDMAAllocationOp uniqueAlloc = *it;
          uniqueAllocMap[alloc.getSymName()] = uniqueAlloc.getSymName();
        } else {
          uniqueAllocs.insert(alloc);
          uniqueAllocMap[alloc.getSymName()] = alloc.getSymName();
        }
      }

      // Replace all uses of metadata to unique within THIS device only
      device.walk([&](airrt::DmaMemcpyNdOp dma) {
        if (!dma->hasAttr("metadata"))
          return;
        StringRef metadata =
            dma->getAttrOfType<mlir::FlatSymbolRefAttr>("metadata").getValue();
        if (!uniqueAllocMap.count(metadata))
          return;
        if (uniqueAllocMap[metadata] != metadata) {
          dma->setAttr("metadata",
                       FlatSymbolRefAttr::get(dma->getContext(),
                                              uniqueAllocMap[metadata]));
        }
      });
    }
  }

  void unrollAffineFors(ModuleOp module) {
    // Taking into account for loop nests, outside core code.
    DenseSet<Operation *> coreFuncs = functionsCalledByCores(module);
    module.walk([&](mlir::func::FuncOp f) {
      if (isCoreCode(f, coreFuncs))
        return;
      // The launch/segment affine scaffolding nested inside the kept scf.for
      // has nothing else to unroll it.
      SmallVector<affine::AffineForOp> afos;
      f.walk([&](affine::AffineForOp op) {
        if (!op->getParentOfType<affine::AffineForOp>())
          afos.push_back(op);
      });
      for (auto op : afos) {
        unrollAffineFor(op);
        // Renumber unrolled memcpy ops
        int unrolled_op_id = 0;
        f.walk([&](airrt::DmaMemcpyNdOp dma) {
          if (dma->hasAttr("unrolled")) {
            auto metadata =
                dma->getAttrOfType<mlir::FlatSymbolRefAttr>("metadata")
                    .getValue()
                    .str();
            // Start from unrolled_op_id 1
            if (unrolled_op_id)
              dma->setAttr("metadata", FlatSymbolRefAttr::get(
                                           dma->getContext(),
                                           metadata + "_" +
                                               std::to_string(unrolled_op_id)));
            unrolled_op_id++;
            dma->removeAttr("unrolled");
          }
        });
      }
    });
  }

  void unrollAffineFor(affine::AffineForOp affine_for_op) {
    SmallVector<affine::AffineForOp> afos;
    affine_for_op.walk([&](affine::AffineForOp afo) { afos.push_back(afo); });
    for (auto afo : afos)
      if (failed(loopUnrollFull(afo))) {
        afo->emitOpError("failed to fully unroll");
        signalPassFailure();
      }
  }

  void unrollSCFFors(ModuleOp module) {
    SmallVector<scf::ForOp> scf_fors;
    module.walk([&](mlir::func::FuncOp f) {
      f.walk([&](scf::ForOp for_op) { scf_fors.push_back(for_op); });
    });
    for (auto for_op : scf_fors) {
      std::optional<int64_t> lbCstOp =
          mlir::getConstantIntValue(for_op.getLowerBound());
      std::optional<int64_t> ubCstOp =
          mlir::getConstantIntValue(for_op.getUpperBound());
      std::optional<int64_t> stepCstOp =
          mlir::getConstantIntValue(for_op.getStep());
      if (lbCstOp && ubCstOp && stepCstOp) {
        if (failed(loopUnrollFull(for_op))) {
          for_op->emitOpError("failed to fully unroll");
          signalPassFailure();
        }
      }
    }
  }

  // Runtime-sequence twin of BufferMemrefToFuncArgsPattern: promote L3 allocs
  // sitting directly in the sequence body to sequence arguments.
  void bufferMemrefToSequenceArgs(ModuleOp module) {
    module.walk([&](AIE::RuntimeSequenceOp seq) {
      if (seq.getBody().empty())
        return;
      llvm::SetVector<Value> memrefs;
      for (auto &op : seq.getBody().front()) {
        if (!isa<memref::AllocOp, memref::AssumeAlignmentOp>(op))
          continue;
        for (auto res : op.getResults())
          if (auto t = dyn_cast_if_present<BaseMemRefType>(res.getType()))
            if (air::isL3(t))
              memrefs.insert(res);
      }
      for (Value v : memrefs)
        v.replaceAllUsesWith(
            seq.getBody().addArgument(v.getType(), seq.getLoc()));
    });
  }

  // A transfer in a branch of an scf.if / scf.index_switch (a per-wave feed
  // select) has no wait outside it to name it: a branch yields an event the
  // launch's end would wait on at best, and its result is dropped below. So
  // wait, at the end of the branch, for the transfers of the branch that no
  // wait in it covers yet -- a drain is awaited there, a feed's descriptors
  // freed (AIRRtWaitAllOpConversion). A drain is awaited there only when
  // nothing between the branch and the wait on its event (the launch's end)
  // feeds or dispatches cores: that may be what the drain's producer waits
  // for, and the wait in the branch would block the sequence before it. Such a
  // drain is left unawaited, as before.
  void waitForBranchTransfers(ModuleOp module) {
    // Whether `dma` moves data to the host, on whichever device holds its
    // shim channel.
    auto isDrainDma = [&](airrt::DmaMemcpyNdOp dma) {
      auto md = dma->getAttrOfType<FlatSymbolRefAttr>("metadata");
      if (!md)
        return false;
      bool drain = false;
      module.walk([&](AIE::DeviceOp d) {
        drain |= isDeviceToHostShimChannel(d, md.getValue());
      });
      return drain;
    };
    // Whether an op after branch `o`, up to the first use of its results (or
    // the end of its block), feeds or dispatches cores.
    auto feedsAfter = [&](Operation *o) {
      for (Operation *n = o->getNextNode(); n; n = n->getNextNode()) {
        if (llvm::any_of(n->getOperands(),
                         [&](Value v) { return v.getDefiningOp() == o; }))
          return false;
        bool found = n->walk([&](Operation *x) {
                        auto dma = dyn_cast<airrt::DmaMemcpyNdOp>(x);
                        if ((dma && !isDrainDma(dma)) ||
                            isa<airrt::HerdLoadOp, airrt::SegmentLoadOp>(x))
                          return WalkResult::interrupt();
                        return WalkResult::advance();
                      }).wasInterrupted();
        if (found)
          return true;
      }
      return false;
    };
    module.walk([&](Operation *o) {
      if (!isa<scf::IfOp, scf::IndexSwitchOp>(o))
        return;
      bool keepDrains = feedsAfter(o);
      for (Region &r : o->getRegions())
        for (Block &blk : r) {
          llvm::SetVector<Value> open;
          for (Operation &op : blk)
            if (auto dma = dyn_cast<airrt::DmaMemcpyNdOp>(op))
              if (dma->getNumResults() && !(keepDrains && isDrainDma(dma)))
                open.insert(dma->getResult(0));
          if (open.empty())
            continue;
          // what a blocking wait in the branch waits for, through the
          // wait_alls that join events
          for (Operation &op : blk) {
            auto wa = dyn_cast<airrt::WaitAllOp>(op);
            if (!wa || wa->getNumResults())
              continue;
            SmallVector<Value> work(wa->getOperands());
            llvm::SmallPtrSet<Operation *, 8> seen;
            while (!work.empty()) {
              Value v = work.pop_back_val();
              open.remove(v);
              if (auto j = v.getDefiningOp<airrt::WaitAllOp>())
                if (seen.insert(j).second)
                  for (Value x : j->getOperands())
                    work.push_back(x);
            }
          }
          if (open.empty())
            continue;
          OpBuilder b(blk.getTerminator());
          airrt::WaitAllOp::create(b, o->getLoc(), TypeRange{},
                                   open.getArrayRef());
        }
    });
  }

  // The same for an scf.if / scf.index_switch that yields a token -- a
  // per-wave feed select does, once the loop around it stays rolled and its
  // condition no longer folds. Results and yield operands line up one to one
  // here, so dropping is symmetric.
  void dropAirrtEventResults(ModuleOp module) {
    SmallVector<Operation *> ops;
    module.walk([&](Operation *o) {
      if (!isa<scf::IfOp, scf::IndexSwitchOp>(o))
        return;
      if (llvm::any_of(o->getResultTypes(),
                       [](Type t) { return isa<airrt::EventType>(t); }))
        ops.push_back(o);
    });
    for (auto *op : llvm::reverse(ops)) {
      OpBuilder builder(op);
      auto eventTy = airrt::EventType::get(op->getContext());
      SmallVector<Type> keptTypes;
      SmallVector<unsigned> keptIdx;
      for (auto [i, t] : llvm::enumerate(op->getResultTypes()))
        if (!isa<airrt::EventType>(t)) {
          keptTypes.push_back(t);
          keptIdx.push_back(i);
        }
      OperationState state(op->getLoc(), op->getName());
      state.addOperands(op->getOperands());
      state.addTypes(keptTypes);
      state.addAttributes(op->getAttrs());
      for (unsigned i = 0, e = op->getNumRegions(); i < e; i++)
        state.addRegion();
      Operation *newOp = builder.create(state);
      for (auto [oldRegion, newRegion] :
           llvm::zip(op->getRegions(), newOp->getRegions()))
        newRegion.takeBody(oldRegion);
      for (Region &r : newOp->getRegions())
        for (Block &blk : r) {
          auto yield = dyn_cast<scf::YieldOp>(blk.getTerminator());
          if (!yield)
            continue;
          SmallVector<Value> keptYields;
          for (unsigned i : keptIdx)
            keptYields.push_back(yield.getOperand(i));
          yield->setOperands(keptYields);
        }
      builder.setInsertionPointAfter(newOp);
      unsigned kept = 0;
      for (auto res : op->getResults())
        res.replaceAllUsesWith(
            isa<airrt::EventType>(res.getType())
                ? airrt::WaitAllOp::create(builder, op->getLoc(), eventTy,
                                           SmallVector<Value>{})
                      .getResult(0)
                : newOp->getResult(kept++));
      op->erase();
    }
  }

  // A carried task that its own trip awaits or frees after all (a paced feed
  // the conversion's later scheduling awaits in its trip) is released there:
  // its release by the next trip, and after the loop, would be a second one.
  LogicalResult dropCarriedReleasesOfReleasedTasks(ModuleOp module) {
    SmallVector<scf::ForOp> loops;
    module.walk([&](scf::ForOp loop) {
      if (loop->hasAttr(kCarriedFirstAttr))
        loops.push_back(loop);
    });
    for (scf::ForOp loop : loops) {
      auto first = loop->getAttrOfType<IntegerAttr>(kCarriedFirstAttr);
      Block *body = loop.getBody();
      auto yield = cast<scf::YieldOp>(body->getTerminator());
      for (unsigned k = first.getInt(); k < loop.getNumResults(); ++k) {
        Value task = yield.getOperand(k);
        bool releasedInTrip = false, conditional = false;
        for (Operation *u : task.getUsers())
          if (isa<AIEX::DMAAwaitTaskOp, AIEX::DMAFreeTaskOp>(u)) {
            releasedInTrip = true;
            conditional |= u->getBlock() != body;
          }
        if (!releasedInTrip)
          continue;
        // Released on some paths of its trip only: neither keeping nor
        // dropping the carried release is right on every path.
        if (conditional)
          return loop.emitOpError("carries a task its own trip releases "
                                  "only conditionally, which is not "
                                  "supported");
        for (Value v : {Value(loop.getRegionIterArgs()[k]), loop.getResult(k)})
          for (Operation *u : llvm::make_early_inc_range(v.getUsers()))
            if (isa<AIEX::DMAAwaitTaskOp, AIEX::DMAFreeTaskOp>(u))
              u->erase();
      }
    }
    return success();
  }

  // A trip's releases of the previous trip's tasks, from a wait
  // air-defer-host-loop-waits made, move up to just before the trip's first
  // wait on its own transfers (with the frees that follow their awaits): the
  // previous trip's transfers never wait for this trip's work, and released
  // early their descriptors are free for the trip's later transfers.
  void hoistEarlyReleases(ModuleOp module) {
    SmallVector<Block *> blocks;
    module.walk([&](scf::ForOp loop) {
      if (llvm::any_of(*loop.getBody(), [](Operation &o) {
            return o.hasAttr(kPrevTripWaitAttr);
          }))
        blocks.push_back(loop.getBody());
    });
    for (Block *blk : blocks) {
      SmallVector<Operation *> early;
      llvm::SmallPtrSet<Value, 16> tasks;
      for (Operation &o : *blk)
        if (o.hasAttr(kPrevTripWaitAttr)) {
          early.push_back(&o);
          if (auto a = dyn_cast<AIEX::DMAAwaitTaskOp>(&o))
            tasks.insert(a.getTask());
        }
      // the frees releaseAwaitedTasks put after those awaits
      for (Operation &o : *blk)
        if (auto f = dyn_cast<AIEX::DMAFreeTaskOp>(&o))
          if (tasks.contains(f.getTask()) && !f->hasAttr(kPrevTripWaitAttr))
            early.push_back(&o);
      llvm::sort(early, [](Operation *a, Operation *b) {
        return a->isBeforeInBlock(b);
      });
      Operation *first = nullptr;
      for (Operation &o : *blk)
        if (auto a = dyn_cast<AIEX::DMAAwaitTaskOp>(&o);
            a && !llvm::is_contained(early, &o)) {
          first = &o;
          break;
        }
      if (early.empty())
        continue;
      // just before the trip's first wait on its own transfers: after the
      // trip has issued what it can (an earlier release would hold it back
      // behind the previous trip's last outputs), before it waits
      if (!first)
        first = blk->getTerminator();
      for (Operation *o : early)
        o->moveBefore(first);
    }
  }

  // maxInterleavedHostTransfers for `alloc`'s channel: the tile's other
  // allocations, and whether the channel carries transfers outside `loop`.
  static int64_t chainRoom(AIE::DeviceOp device, AIE::ShimDMAAllocationOp alloc,
                           scf::ForOp loop, const air::DmaBdLimits &limits) {
    auto channelOf = [](AIE::ShimDMAAllocationOp a) {
      return std::make_tuple(a.getTile().getDefiningOp(),
                             int64_t(a.getChannelDir()),
                             int64_t(a.getChannelIndex()));
    };
    auto own = channelOf(alloc);
    SmallVector<std::tuple<Operation *, int64_t, int64_t>> others;
    for (auto a : device.getOps<AIE::ShimDMAAllocationOp>())
      if (a.getTile().getDefiningOp() == alloc.getTile().getDefiningOp() &&
          channelOf(a) != own && !llvm::is_contained(others, channelOf(a)))
        others.push_back(channelOf(a));
    // Transfers of the same program only: another func runs at other times.
    Operation *program = loop->getParentOfType<func::FuncOp>();
    if (!program)
      program = device;
    auto channelOfDma = [&](airrt::DmaMemcpyNdOp dma)
        -> std::optional<std::tuple<Operation *, int64_t, int64_t>> {
      auto sym = dma->getAttrOfType<FlatSymbolRefAttr>("metadata");
      auto a =
          sym ? AIE::ShimDMAAllocationOp::getForSymbol(device, sym.getValue())
              : AIE::ShimDMAAllocationOp();
      if (!a)
        return std::nullopt;
      return channelOf(a);
    };
    bool shared = false;
    program->walk([&](airrt::DmaMemcpyNdOp dma) {
      if (!loop->isAncestor(dma))
        shared |= channelOfDma(dma) == own;
    });
    // A peer may chain past the floor too, at the same time: count it at the
    // longest chain a loop of its own could become.
    SmallVector<int64_t> peerChains(others.size(), 0);
    program->walk([&](scf::ForOp peerLoop) {
      if (peerLoop == loop)
        return;
      auto dmas = peerLoop.getBody()->getOps<airrt::DmaMemcpyNdOp>();
      int64_t n = std::distance(dmas.begin(), dmas.end());
      if (n <= air::kMaxInterleavedHostTransfers)
        return;
      auto ch = channelOfDma(*dmas.begin());
      if (!ch || !llvm::all_of(dmas, [&](airrt::DmaMemcpyNdOp d) {
            return channelOfDma(d) == ch;
          }))
        return;
      for (auto [i, other] : llvm::enumerate(others))
        if (other == *ch)
          peerChains[i] = std::max(peerChains[i], n);
    });
    return air::maxInterleavedHostTransfers(limits.numBDs, peerChains, shared);
  }

  // A host loop whose trips each send several transfers in turn on one shim
  // channel, each from an address that moves by a fixed amount (or zero) every
  // trip (air-opt-shim-dma-bds keeps such a loop rolled), is issued as one
  // task: a chain of one descriptor per transfer, repeated once per trip, each
  // descriptor stepping by its own amount in its iteration dimension. Here
  // each transfer of such a loop is replaced, ahead of the loop, by one whose
  // outermost dimension is the loop's trips, marked with the loop's chain;
  // chainInterleavedHostTransferTasks joins the tasks they become. A loop that
  // does not qualify is left as it is.
  void foldInterleavedHostTransferLoops(ModuleOp module) {
    SmallVector<scf::ForOp> loops;
    module.walk([&](func::FuncOp f) {
      f.walk([&](scf::ForOp loop) { loops.push_back(loop); });
    });
    int64_t chains = 0;
    for (scf::ForOp loop : loops) {
      SmallVector<airrt::DmaMemcpyNdOp> dmas;
      bool onlyTransfers = true;
      for (Operation &o : loop.getBody()->without_terminator()) {
        if (auto dma = dyn_cast<airrt::DmaMemcpyNdOp>(o))
          dmas.push_back(dma);
        else if (!isa<airrt::WaitAllOp>(o) && !isMemoryEffectFree(&o))
          onlyTransfers = false;
      }
      // The body's waits go with the loop, so they may only join the trip's
      // transfers and what the trip started from, for the next trip.
      auto inBody = [&](Value v) {
        Operation *def = v.getDefiningOp();
        return def ? def->getBlock() == loop.getBody()
                   : cast<BlockArgument>(v).getOwner() == loop.getBody();
      };
      for (auto wait : loop.getBody()->getOps<airrt::WaitAllOp>())
        if (wait->getNumResults() == 0 ||
            !llvm::all_of(wait->getOperands(), inBody) ||
            llvm::any_of(wait->getUsers(), [&](Operation *u) {
              return u->getBlock() != loop.getBody();
            }))
          onlyTransfers = false;
      if (!onlyTransfers || dmas.size() < 2 ||
          !llvm::all_of(loop.getResultTypes(), llvm::IsaPred<airrt::EventType>))
        continue;
      auto trips = air::getStaticScfForTripCountAsInt(loop);
      auto step = getConstantIntValue(loop.getStep());
      auto symbol = dmas.front()->getAttrOfType<FlatSymbolRefAttr>("metadata");
      if (!trips || *trips < 2 || !step || !symbol)
        continue;
      auto device = loop->getParentOfType<AIE::DeviceOp>();
      auto alloc = device ? AIE::ShimDMAAllocationOp::getForSymbol(
                                device, symbol.getValue())
                          : AIE::ShimDMAAllocationOp();
      if (!alloc || alloc.getChannelDir() != AIE::DMAChannelDir::MM2S)
        continue;
      air::DmaBdLimits limits =
          air::getDmaBdLimits(device.getTargetModel(), air::MemorySpace::L3);
      if (*trips > limits.maxIterWrap)
        continue;
      if ((int64_t)dmas.size() > air::kMaxInterleavedHostTransfers &&
          (int64_t)dmas.size() > chainRoom(device, alloc, loop, limits))
        continue;
      // Each transfer's address advance per trip, in elements.
      SmallVector<int64_t> advances;
      for (airrt::DmaMemcpyNdOp dma : dmas) {
        if (dma->getAttr("metadata") != symbol || inBody(dma.getMemref()) ||
            llvm::any_of(dma->getAttrs(), [](NamedAttribute a) {
              StringRef n = a.getName().getValue();
              return n == air::attrs::PreserveShimDmaOrder ||
                     n == air::attrs::CoalescedShimFeed ||
                     n.starts_with("air.device_issue");
            }))
          break;
        auto offsets = dma.getMixedOffsets();
        auto lengths = dma.getMixedLengths();
        auto strides = dma.getMixedStrides();
        // The outermost entry becomes the loop's; it must add nothing.
        auto len0 = getConstantIntValue(lengths[0]);
        auto off0 = getConstantIntValue(offsets[0]);
        auto stride0 = getConstantIntValue(strides[0]);
        if (len0 != 1 || !stride0 || (*stride0 != 0 && off0 != 0))
          break;
        int64_t advance = 0;
        bool linear = true;
        for (auto [offset, stride] : llvm::zip_equal(offsets, strides)) {
          auto st = getConstantIntValue(stride);
          std::optional<int64_t> coef = 0;
          if (auto v = dyn_cast<Value>(offset))
            coef = air::getInductionVarCoefficient(v, loop.getInductionVar());
          if (!st || !coef) {
            linear = false;
            break;
          }
          advance += *coef * *st * *step;
        }
        // A repeat inside a transfer (a stride-0 dimension) would count
        // towards its own task's repeats, which a chain shares.
        bool innerRepeat = llvm::any_of(
            llvm::drop_begin(llvm::zip_equal(lengths, strides)), [](auto ls) {
              auto l = getConstantIntValue(std::get<0>(ls));
              auto st = getConstantIntValue(std::get<1>(ls));
              return !l || (*l > 1 && st == 0);
            });
        auto ty = cast<BaseMemRefType>(dma.getMemref().getType());
        int64_t bits = ty.getElementTypeBitWidth();
        if (!linear || innerRepeat || advance < 0 || (advance * bits) % 32 ||
            !limits.strideFits(limits.bytesToGranules(advance * bits / 8)))
          break;
        advances.push_back(advance);
      }
      if (advances.size() != dmas.size())
        continue;

      // Values the transfers use from the body, at the first trip, ahead of
      // the loop.
      OpBuilder b(loop);
      IRMapping firstTrip;
      firstTrip.map(loop.getInductionVar(), loop.getLowerBound());
      std::function<Value(Value)> atFirstTrip = [&](Value v) -> Value {
        if (Value m = firstTrip.lookupOrNull(v))
          return m;
        Operation *def = v.getDefiningOp();
        if (!def || !loop->isProperAncestor(def))
          return v;
        for (Value operand : def->getOperands())
          (void)atFirstTrip(operand);
        b.clone(*def, firstTrip);
        return firstTrip.lookup(v);
      };
      SmallVector<Value> events;
      for (auto [pos, dma, advance] : llvm::enumerate(dmas, advances)) {
        auto mixed = [&](SmallVector<OpFoldResult> list, int64_t outer) {
          list[0] = b.getI64IntegerAttr(outer);
          for (OpFoldResult &e : llvm::drop_begin(list))
            if (auto v = dyn_cast<Value>(e))
              e = atFirstTrip(v);
          return list;
        };
        auto folded = airrt::DmaMemcpyNdOp::create(
            b, dma.getLoc(), SmallVector<Type>(dma->getResultTypes()),
            atFirstTrip(dma.getId()), atFirstTrip(dma.getX()),
            atFirstTrip(dma.getY()), dma.getMemref(),
            mixed(dma.getMixedOffsets(), 0),
            mixed(dma.getMixedLengths(), *trips),
            mixed(dma.getMixedStrides(), advance));
        folded->setAttrs(dma->getDiscardableAttrDictionary());
        folded->setAttr(kInterleavedTransfersAttr,
                        b.getDenseI64ArrayAttr(
                            {chains, (int64_t)pos, (int64_t)dmas.size()}));
        if (folded.getEvent())
          events.push_back(folded.getEvent());
      }
      chains++;
      // The loop is done when its transfers are, and what it started from.
      // A wait on the loop waits on those instead, where it is: a wait on a
      // transfer is where the transfer is released.
      for (auto [result, init] :
           llvm::zip_equal(loop.getResults(), loop.getInitArgs())) {
        SmallVector<Value> deps(events);
        deps.push_back(init);
        for (OpOperand &use : llvm::make_early_inc_range(result.getUses())) {
          auto wait = dyn_cast<airrt::WaitAllOp>(use.getOwner());
          if (!wait)
            continue;
          SmallVector<Value> operands;
          for (Value v : wait->getOperands())
            if (v != result)
              operands.push_back(v);
          llvm::append_range(operands, deps);
          wait->setOperands(operands);
        }
        if (!result.use_empty()) {
          auto done = airrt::WaitAllOp::create(
              b, loop.getLoc(), airrt::EventType::get(loop.getContext()), deps);
          result.replaceAllUsesWith(done.getResult(0));
        }
      }
      loop.erase();
    }
  }

  // Joins the tasks of each host loop foldInterleavedHostTransferLoops folded
  // into one task: their descriptors chained in order under the last one's
  // position (all their operands are defined by then), started once, awaited
  // or freed where any of them was. A loop's tasks may have been copied (a
  // carried loop's first trip is peeled); each copy is joined on its own.
  LogicalResult chainInterleavedHostTransferTasks(ModuleOp module) {
    SmallVector<SmallVector<AIEX::DMAConfigureTaskForOp>> chains;
    llvm::DenseMap<std::pair<Block *, int64_t>, unsigned> open;
    module.walk([&](AIEX::DMAConfigureTaskForOp task) {
      auto at =
          task->getAttrOfType<DenseI64ArrayAttr>(kInterleavedTransfersAttr);
      if (!at)
        return;
      auto key = std::make_pair(task->getBlock(), at[0]);
      if (at[1] == 0) {
        open[key] = chains.size();
        chains.push_back({task});
      } else if (auto it = open.find(key);
                 it != open.end() &&
                 (int64_t)chains[it->second].size() == at[1]) {
        chains[it->second].push_back(task);
      }
    });
    auto startOf = [](AIEX::DMAConfigureTaskForOp task) -> Operation * {
      for (Operation *u : task.getResult().getUsers())
        if (isa<AIEX::DMAStartTaskOp>(u))
          return u;
      return nullptr;
    };
    llvm::SetVector<Value> joined;
    for (auto &tasks : chains) {
      // Apart, each task would repeat on its own and the buffers would no
      // longer take turns.
      auto at = tasks.front()->getAttrOfType<DenseI64ArrayAttr>(
          kInterleavedTransfersAttr);
      if ((int64_t)tasks.size() != at[2])
        return tasks.front()->emitOpError(
            "a host loop's transfers taking turns on a channel were not all "
            "lowered together");
      AIEX::DMAConfigureTaskForOp head = tasks.front();
      if (llvm::any_of(tasks, [&](AIEX::DMAConfigureTaskForOp t) {
            return t.getRepeatCount() != head.getRepeatCount();
          }))
        return head->emitOpError("a host loop's transfers taking turns on a "
                                 "channel do not repeat alike");
      Operation *lastStart = startOf(tasks.back());
      Operation *headStart = startOf(head);
      if (!lastStart || !headStart)
        return head->emitOpError(
            "a host loop's transfers taking turns on a channel are not "
            "started by the host");
      head->moveBefore(tasks.back());
      headStart->moveBefore(lastStart);
      Block *tail = &head.getBody().back();
      for (AIEX::DMAConfigureTaskForOp task : llvm::drop_begin(tasks)) {
        Block *next = &task.getBody().front();
        head.getBody().getBlocks().splice(head.getBody().end(),
                                          task.getBody().getBlocks());
        Operation *end = tail->getTerminator();
        OpBuilder b(end);
        AIE::NextBDOp::create(b, end->getLoc(), next);
        end->erase();
        tail = next;
        if (task.getIssueToken())
          head.setIssueToken(true);
        if (Operation *start = startOf(task))
          start->erase();
        task.getResult().replaceAllUsesWith(head.getResult());
        task->erase();
      }
      joined.insert(head.getResult());
    }
    // A loop that carried several of a chain's transfers to its next trip
    // now carries the one task several times: it is carried once.
    module.walk([&](scf::ForOp loop) {
      auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
      auto inits = loop.getInitArgs();
      for (unsigned i = 0; i < inits.size(); i++) {
        if (!joined.contains(inits[i]))
          continue;
        for (unsigned j = i + 1; j < inits.size(); j++) {
          if (inits[j] != inits[i] ||
              yield.getOperand(j) != yield.getOperand(i))
            continue;
          loop.getRegionIterArg(j).replaceAllUsesWith(loop.getRegionIterArg(i));
          loop.getResult(j).replaceAllUsesWith(loop.getResult(i));
        }
        joined.insert(loop.getRegionIterArg(i));
        joined.insert(loop.getResult(i));
      }
    });
    // A chain's descriptors are handed out again once it is released, so
    // it is released only once it has finished: each free becomes an await.
    for (Value task : joined) {
      for (Operation *u : llvm::make_early_inc_range(task.getUsers()))
        if (auto free = dyn_cast<AIEX::DMAFreeTaskOp>(u)) {
          OpBuilder b(free);
          AIEX::DMAAwaitTaskOp::create(b, free.getLoc(), task);
          free.erase();
        }
      if (auto cfg = task.getDefiningOp<AIEX::DMAConfigureTaskForOp>())
        cfg.setIssueToken(true);
    }
    // A loop carrying a chain to its next trip waits for it to finish before
    // configuring the next trip's: each channel holds one chain's
    // descriptors at a time.
    module.walk([&](scf::ForOp loop) {
      auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
      for (BlockArgument arg : loop.getRegionIterArgs()) {
        if (!joined.contains(arg))
          continue;
        Value next = yield.getOperand(arg.getArgNumber() - 1);
        auto cfg = next.getDefiningOp<AIEX::DMAConfigureTaskForOp>();
        if (!cfg || cfg->getBlock() != loop.getBody())
          continue;
        for (Operation *u : arg.getUsers())
          if (isa<AIEX::DMAAwaitTaskOp>(u) &&
              u->getBlock() == cfg->getBlock() && cfg->isBeforeInBlock(u))
            u->moveBefore(cfg);
      }
    });
    // Within a block, a chain waits for the one before it on its channel.
    for (Value task : joined) {
      auto cfg = task.getDefiningOp<AIEX::DMAConfigureTaskForOp>();
      if (!cfg)
        continue;
      auto channel = shimChannelOf(cfg);
      for (Operation *o = cfg->getPrevNode(); o && channel;
           o = o->getPrevNode()) {
        auto prev = dyn_cast<AIEX::DMAConfigureTaskForOp>(o);
        if (auto await = dyn_cast<AIEX::DMAAwaitTaskOp>(o))
          prev = await.getTask().getDefiningOp<AIEX::DMAConfigureTaskForOp>();
        if (!prev || !joined.contains(prev.getResult()) ||
            shimChannelOf(prev) != channel)
          continue;
        if (!isa<AIEX::DMAAwaitTaskOp>(o)) {
          OpBuilder b(cfg);
          AIEX::DMAAwaitTaskOp::create(b, cfg.getLoc(), prev.getResult());
        }
        break;
      }
    }
    // One await per place: the joined tasks were each awaited there.
    for (Value task : joined) {
      llvm::MapVector<Block *, SmallVector<Operation *>> awaits;
      for (Operation *u : task.getUsers())
        if (isa<AIEX::DMAAwaitTaskOp>(u))
          awaits[u->getBlock()].push_back(u);
      for (auto &[blk, ops] : awaits) {
        llvm::sort(ops, [](Operation *x, Operation *y) {
          return x->isBeforeInBlock(y);
        });
        for (Operation *op : llvm::drop_begin(ops))
          op->erase();
      }
    }
    // A task left out of a run would repeat on its own.
    auto left = module.walk([&](AIEX::DMAConfigureTaskForOp task) {
      if (!task->hasAttr(kInterleavedTransfersAttr))
        return WalkResult::advance();
      if (task.getBody().getBlocks().size() == 1 ||
          task->getAttrOfType<DenseI64ArrayAttr>(
              kInterleavedTransfersAttr)[1] != 0) {
        task.emitOpError("a host loop's transfer taking turns on a channel "
                         "was lowered apart from the others");
        return WalkResult::interrupt();
      }
      task->removeAttr(kInterleavedTransfersAttr);
      return WalkResult::advance();
    });
    return failure(left.wasInterrupted());
  }

  // A runtime loop that waits on a transfer of its previous trip names it
  // through an !airrt.event iter_arg, and on its last trip's through a result.
  // Lowered, the transfer is a DMA task the next trip has to hold on to. Here,
  // before the conversion, each such transfer gets a slot, and each wait on
  // the iter_arg (in the body) or on the result (moved to right after the
  // loop) is marked with the slots it waits on; the events are then dropped
  // with the others (dropAirrtEventIterArgs). buildCarriedTasks carries the
  // tasks once they exist. Iter_args that carry no transfer are only dropped.
  LogicalResult markCarriedTransfers(ModuleOp module) {
    SmallVector<scf::ForOp> loops;
    module.walk([&](func::FuncOp f) {
      f.walk([&](scf::ForOp l) {
        if (llvm::any_of(l.getResultTypes(),
                         [](Type t) { return isa<airrt::EventType>(t); }))
          loops.push_back(l);
      });
    });
    for (scf::ForOp loop : loops)
      if (failed(markCarriedTransfersOf(module, loop)))
        return failure();
    return success();
  }

  // The transfers an event stands for, through the wait_alls that join
  // events; whether they are all ops of `blk`.
  static bool transfersOf(Value v, Block *blk,
                          llvm::SetVector<Operation *> &out) {
    SmallVector<Value> work{v};
    llvm::SmallPtrSet<Value, 16> seen;
    bool inBlk = true;
    while (!work.empty()) {
      Value x = work.pop_back_val();
      if (!seen.insert(x).second)
        continue;
      Operation *d = x.getDefiningOp();
      if (auto dma = dyn_cast_if_present<airrt::DmaMemcpyNdOp>(d)) {
        inBlk &= dma->getBlock() == blk;
        out.insert(dma);
      } else if (auto wa = dyn_cast_if_present<airrt::WaitAllOp>(d)) {
        for (Value o : wa->getOperands())
          work.push_back(o);
      }
    }
    return inBlk;
  }

  LogicalResult markCarriedTransfersOf(ModuleOp module, scf::ForOp loop) {
    Block *body = loop.getBody();
    auto yield = cast<scf::YieldOp>(body->getTerminator());
    unsigned n = loop.getNumRegionIterArgs();
    SmallVector<llvm::SetVector<Operation *>> carried(n);
    // per queue chain, the wait that releases the previous trip's tasks
    SmallVector<Operation *> chainWaits(n, nullptr);
    bool any = false;
    for (unsigned i = 0; i < n; ++i) {
      Value arg = loop.getRegionIterArgs()[i];
      if (!isa<airrt::EventType>(arg.getType()))
        continue;
      // Carried: the next trip waits on this trip's transfers, and only on
      // them. An event the trips only fold into the next one's (a join with
      // the iter_arg, the usual loop-carried token) stands for every trip's
      // transfers so far; the trip's end waits for those, as before. So does
      // an event no trip waits on.
      if (arg.use_empty())
        continue;
      llvm::SetVector<Operation *> transfers;
      bool own = transfersOf(yield.getOperand(i), body, transfers);
      bool folds = false;
      SmallVector<Value> work{yield.getOperand(i)};
      llvm::SmallPtrSet<Value, 16> seen;
      while (!work.empty()) {
        Value x = work.pop_back_val();
        if (!seen.insert(x).second)
          continue;
        folds |= x == arg;
        if (auto wa = x.getDefiningOp<airrt::WaitAllOp>())
          llvm::append_range(work, wa->getOperands());
      }
      // A transfer its own trip already waits on is done by the next trip.
      llvm::SetVector<Operation *> waitedInTrip;
      for (Operation &o : *body)
        if (auto w = dyn_cast<airrt::WaitAllOp>(&o); w && !w->getNumResults())
          for (Value v : w->getOperands())
            (void)transfersOf(v, body, waitedInTrip);
      transfers.set_subtract(waitedInTrip);
      if (transfers.empty())
        continue;
      if (folds) {
        llvm::SetVector<Operation *> init;
        (void)transfersOf(loop.getInitArgs()[i], nullptr, init);
        if (!init.empty())
          return loop.emitOpError("carries a transfer across trips from "
                                  "before the loop, which is not supported");
        // A queue chain: each trip's transfers on one shim channel join the
        // previous trip's (air-defer-host-loop-waits chains a host loop's
        // transfers per queue). The channel runs its tasks in the order
        // they are issued, which is the order the chain asks for, so a trip
        // issues without waiting; it releases the previous trip's tasks
        // instead. Anything else folded into the next trip's event (the
        // usual token over the whole trip) waits at the trip's end, as
        // before.
        if (llvm::any_of(arg.getUsers(),
                         [&](Operation *u) {
                           return !isa<airrt::WaitAllOp>(u) ||
                                  u->getBlock() != body ||
                                  u->getNumResults() != 1;
                         }) ||
            !own)
          continue;
        auto channelOf = [](Operation *dma) {
          auto md = dma->getAttrOfType<FlatSymbolRefAttr>("metadata");
          return md ? md.getValue() : StringRef();
        };
        StringRef ch = channelOf(transfers.front());
        if (ch.empty() || llvm::any_of(transfers, [&](Operation *t) {
              return channelOf(t) != ch;
            }))
          continue;
        for (Operation *u : llvm::make_early_inc_range(arg.getUsers())) {
          SmallVector<Value> rest;
          for (Value v : u->getOperands())
            if (v != arg)
              rest.push_back(v);
          u->setOperands(rest);
        }
        // At the trip's end for now: a release among the trip's feeds would
        // fence the bursts the scheduling weaves across channels.
        // hoistEarlyReleases moves it up once the trip's waits are placed.
        OpBuilder wb(yield);
        chainWaits[i] = airrt::WaitAllOp::create(wb, loop.getLoc(), TypeRange{},
                                                 ValueRange{});
        carried[i] = std::move(transfers);
        any = true;
        continue;
      }
      for (Operation *u : arg.getUsers())
        if (!isa<airrt::WaitAllOp>(u) || u->getBlock() != body ||
            u->getNumResults())
          return u->emitOpError("uses a loop-carried transfer event other "
                                "than by a blocking wait in the loop body, "
                                "which is not supported");
      if (!own)
        return loop.emitOpError("carries the event of a transfer outside its "
                                "body across trips, which is not supported");
      llvm::SetVector<Operation *> init;
      (void)transfersOf(loop.getInitArgs()[i], nullptr, init);
      if (!init.empty())
        return loop.emitOpError("carries a transfer across trips from before "
                                "the loop, which is not supported");
      // A wait on the result is moved to right after the loop: nothing
      // before it may be work the last trip's transfers wait for.
      for (Operation *u : loop.getResult(i).getUsers()) {
        if (!isa<airrt::WaitAllOp>(u) || u->getBlock() != loop->getBlock())
          return u->emitOpError("uses a loop-carried transfer event other "
                                "than by a wait after the loop, which is not "
                                "supported");
        for (Operation *o = loop->getNextNode(); o != u; o = o->getNextNode())
          if (!isa<airrt::WaitAllOp>(o) && !isMemoryEffectFree(o))
            return u->emitOpError("waits on a loop's last trip of carried "
                                  "transfers after other work, which is not "
                                  "supported");
      }
      carried[i] = std::move(transfers);
      any = true;
    }
    if (!any)
      return success();
    auto isCarrying = [&](unsigned i) { return !carried[i].empty(); };
    // the carried transfers, each once, in body order
    SmallVector<Operation *> slots;
    for (Operation &o : *body)
      if (llvm::any_of(carried, [&](auto &c) { return c.contains(&o); }))
        slots.push_back(&o);
    OpBuilder b(loop->getContext());
    SmallVector<bool> drains;
    for (auto [k, dma] : llvm::enumerate(slots)) {
      dma->setAttr(kCarriedSlotAttr, b.getI32IntegerAttr(k));
      auto md = dma->getAttrOfType<FlatSymbolRefAttr>("metadata");
      bool drain = false;
      if (md)
        module.walk([&](AIE::DeviceOp d) {
          drain |= isDeviceToHostShimChannel(d, md.getValue());
        });
      drains.push_back(drain);
    }
    loop->setAttr(kCarriedDrainsAttr, b.getDenseBoolArrayAttr(drains));
    auto slotsOf = [&](unsigned i) {
      SmallVector<int32_t> out;
      for (auto [k, dma] : llvm::enumerate(slots))
        if (carried[i].contains(dma))
          out.push_back(k);
      return out;
    };
    auto mark = [&](Operation *w, StringRef attr, ArrayRef<int32_t> ks) {
      SmallVector<int32_t> all;
      if (auto old = w->getAttrOfType<DenseI32ArrayAttr>(attr))
        llvm::append_range(all, old.asArrayRef());
      llvm::append_range(all, ks);
      w->setAttr(attr, b.getDenseI32ArrayAttr(all));
    };
    for (unsigned i = 0; i < n; ++i)
      if (chainWaits[i]) {
        mark(chainWaits[i], kCarriedWaitAttr, slotsOf(i));
        chainWaits[i]->setAttr(kPrevTripWaitAttr, b.getUnitAttr());
      }
    // the waits in the body: the previous trip's transfers
    for (unsigned i = 0; i < n; ++i) {
      if (!isCarrying(i))
        continue;
      Value arg = loop.getRegionIterArgs()[i];
      for (Operation *u : llvm::make_early_inc_range(arg.getUsers())) {
        // what else it waits on stays an ordinary wait, just before
        SmallVector<Value> rest;
        for (Value v : u->getOperands())
          if (v != arg)
            rest.push_back(v);
        if (!rest.empty() && !u->hasAttr(kCarriedWaitAttr)) {
          b.setInsertionPoint(u);
          auto w = airrt::WaitAllOp::create(b, u->getLoc(), TypeRange{}, rest);
          w->setAttrs(u->getAttrs());
          rest.clear();
        }
        u->setOperands(rest);
        mark(u, kCarriedWaitAttr, slotsOf(i));
      }
    }
    // The joins that make a carried event only pass it on: lowered, a join
    // waits like any wait_all, which would await the transfers in their own
    // trip.
    for (unsigned i = 0; i < n; ++i) {
      if (!isCarrying(i))
        continue;
      llvm::SetVector<Operation *> work;
      if (Operation *d = yield.getOperand(i).getDefiningOp())
        work.insert(d);
      b.setInsertionPoint(yield);
      yield->setOperand(
          i, airrt::WaitAllOp::create(b, loop.getLoc(),
                                      airrt::EventType::get(loop.getContext()),
                                      ValueRange{})
                 .getResult(0));
      llvm::SmallPtrSet<Operation *, 16> erased;
      while (!work.empty()) {
        Operation *op = work.pop_back_val();
        auto j = dyn_cast<airrt::WaitAllOp>(op);
        if (!j || !j->use_empty() || j->getNumResults() != 1)
          continue;
        for (Value o : j->getOperands())
          if (Operation *d = o.getDefiningOp())
            if (!erased.contains(d))
              work.insert(d);
        erased.insert(j);
        j->erase();
      }
    }
    // a wait on a result: the last trip's, right after the loop
    SmallVector<int32_t> last;
    for (unsigned i = 0; i < n; ++i)
      if (isCarrying(i) && !loop.getResult(i).use_empty())
        llvm::append_range(last, slotsOf(i));
    if (!last.empty()) {
      b.setInsertionPointAfter(loop);
      auto w =
          airrt::WaitAllOp::create(b, loop.getLoc(), TypeRange{}, ValueRange{});
      w->setAttr(kCarriedLastAttr, b.getDenseI32ArrayAttr(last));
    }
    return success();
  }

  // After the conversion: the loops markCarriedTransfers marked carry their
  // slots' tasks. The first trip is peeled (there is no previous trip to wait
  // on, and an iter_arg needs a task to start from), under a guard that the
  // loop runs at all; the loop from the second trip on carries one task per
  // slot; a marked wait in it awaits (a drain) or frees (a feed) the previous
  // trip's, the one after it the last trip's.
  LogicalResult buildCarriedTasks(ModuleOp module) {
    SmallVector<scf::ForOp> loops;
    module.walk([&](scf::ForOp l) {
      if (l->hasAttr(kCarriedDrainsAttr))
        loops.push_back(l);
    });
    for (scf::ForOp loop : loops) {
      auto drains = loop->getAttrOfType<DenseBoolArrayAttr>(kCarriedDrainsAttr)
                        .asArrayRef();
      Block *body = loop.getBody();
      // A slot's transfer may have become several tasks (a split transfer):
      // the loop carries each.
      SmallVector<Value> tasks;
      SmallVector<int32_t> slotOf;
      llvm::SmallBitVector seen(drains.size());
      for (Operation &o : *body)
        if (auto a = o.getAttrOfType<IntegerAttr>(kCarriedSlotAttr)) {
          tasks.push_back(o.getResult(0));
          slotOf.push_back(a.getInt());
          seen.set(a.getInt());
        }
      if (!seen.all())
        return loop.emitOpError("lost a transfer it carries to its next trip "
                                "(merged with another?), which is not "
                                "supported");
      Operation *lastWait = loop->getNextNode();
      if (lastWait && !lastWait->hasAttr(kCarriedLastAttr))
        lastWait = nullptr;
      Location loc = loop.getLoc();
      OpBuilder b(loop);
      Value lb = loop.getLowerBound(), ub = loop.getUpperBound(),
            step = loop.getStep();
      bool unsignedCmp = loop.getUnsignedCmp();
      // The loop's own iter_args ride along; a loop that does not run
      // returns their inits.
      unsigned nown = loop.getNumRegionIterArgs();
      auto runs = arith::CmpIOp::create(b, loc,
                                        unsignedCmp ? arith::CmpIPredicate::ult
                                                    : arith::CmpIPredicate::slt,
                                        lb, ub);
      auto guard = scf::IfOp::create(b, loc, loop.getResultTypes(), runs,
                                     /*withElseRegion=*/nown != 0);
      if (nown) {
        b.setInsertionPointToStart(guard.elseBlock());
        scf::YieldOp::create(b, loc, loop.getInitArgs());
      }
      b.setInsertionPointToStart(guard.thenBlock());
      // Each slot once per trip, however many waits name it.
      auto release = [&](OpBuilder &ob, ArrayRef<int32_t> ks,
                         ValueRange carried, llvm::SmallBitVector &done) {
        for (int32_t k : ks) {
          if (done.test(k))
            continue;
          done.set(k);
          for (auto [t, slot] : llvm::zip(carried, slotOf))
            if (slot == k) {
              if (drains[k])
                AIEX::DMAAwaitTaskOp::create(ob, loc, t);
              else
                AIEX::DMAFreeTaskOp::create(ob, loc, t);
            }
        }
      };
      auto cloneTrip = [&](OpBuilder &ob, Value iv, ValueRange own,
                           ValueRange prev, IRMapping &map) {
        map.map(loop.getInductionVar(), iv);
        for (auto [a, v] : llvm::zip(loop.getRegionIterArgs(), own))
          map.map(a, v);
        llvm::SmallBitVector done(drains.size());
        for (Operation &o : body->without_terminator()) {
          auto ks = o.getAttrOfType<DenseI32ArrayAttr>(kCarriedWaitAttr);
          if (!ks) {
            ob.clone(o, map);
            continue;
          }
          if (prev.empty())
            continue;
          Block *blk = ob.getInsertionBlock();
          Operation *before = blk->empty() ? nullptr : &blk->back();
          release(ob, ks.asArrayRef(), prev, done);
          if (o.hasAttr(kPrevTripWaitAttr))
            for (Operation *r = before ? before->getNextNode() : &blk->front();
                 r; r = r->getNextNode())
              r->setAttr(kPrevTripWaitAttr, ob.getUnitAttr());
        }
      };
      auto yieldOf = [&](IRMapping &map) {
        SmallVector<Value> ys;
        for (Value y : body->getTerminator()->getOperands())
          ys.push_back(map.lookupOrDefault(y));
        return ys;
      };
      IRMapping first;
      cloneTrip(b, lb, loop.getInitArgs(), {}, first);
      SmallVector<Value> init = yieldOf(first);
      for (Value t : tasks)
        init.push_back(first.lookup(t));
      Value next = arith::AddIOp::create(b, loc, lb, step);
      auto rest = scf::ForOp::create(
          b, loc, next, ub, step, init,
          [&](OpBuilder &ob, Location l, Value iv, ValueRange args) {
            IRMapping map;
            cloneTrip(ob, iv, args.take_front(nown), args.drop_front(nown),
                      map);
            SmallVector<Value> yields = yieldOf(map);
            for (Value t : tasks)
              yields.push_back(map.lookup(t));
            scf::YieldOp::create(ob, l, yields);
          },
          unsignedCmp);
      rest->setAttr(kCarriedDrainsAttr, b.getDenseBoolArrayAttr(drains));
      // the carried tasks are rest's results after its own
      rest->setAttr(kCarriedFirstAttr, b.getI32IntegerAttr(nown));
      b.setInsertionPointAfter(rest);
      if (lastWait) {
        llvm::SmallBitVector done(drains.size());
        release(b,
                lastWait->getAttrOfType<DenseI32ArrayAttr>(kCarriedLastAttr)
                    .asArrayRef(),
                rest.getResults().drop_front(nown), done);
        lastWait->erase();
      }
      if (nown)
        scf::YieldOp::create(b, loc, rest.getResults().take_front(nown));
      loop.replaceAllUsesWith(guard.getResults());
      loop.erase();
    }
    // the slot marks are spent
    module.walk([](Operation *o) { o->removeAttr(kCarriedSlotAttr); });
    return success();
  }

  // Drop !airrt.event iter_args from scf.for loops. Unrolling used to dissolve
  // them; a loop that stays rolled carries the token across the back edge, and
  // the conversion has nothing to replace a loop-carried event with. Every
  // reader becomes a fresh empty airrt.wait_all, which the conversion erases.
  void dropAirrtEventIterArgs(ModuleOp module) {
    SmallVector<scf::ForOp> forOps;
    module.walk([&](mlir::func::FuncOp f) {
      f.walk([&](scf::ForOp forOp) {
        if (llvm::any_of(forOp.getResultTypes(),
                         [](Type t) { return isa<airrt::EventType>(t); }))
          forOps.push_back(forOp);
      });
    });
    for (auto forOp : llvm::reverse(forOps)) {
      OpBuilder builder(forOp);
      auto eventTy = airrt::EventType::get(forOp->getContext());
      SmallVector<Value> keptInits;
      SmallVector<unsigned> keptIdx;
      for (auto [i, init] : llvm::enumerate(forOp.getInitArgs()))
        if (!isa<airrt::EventType>(init.getType())) {
          keptInits.push_back(init);
          keptIdx.push_back(i);
        }
      auto newFor =
          scf::ForOp::create(builder, forOp.getLoc(), forOp.getLowerBound(),
                             forOp.getUpperBound(), forOp.getStep(), keptInits);
      newFor->setAttrs(forOp->getAttrs());
      Block *newBody = newFor.getBody();
      // The moved body brings its own scf.yield, with the event operands
      // dropped below. scf.for materializes one only for a loop without
      // iter_args.
      if (keptInits.empty())
        newBody->getTerminator()->erase();
      SmallVector<Value> argRepl;
      argRepl.push_back(newFor.getInductionVar());
      builder.setInsertionPointToStart(newBody);
      unsigned kept = 0;
      for (auto regionArg : forOp.getRegionIterArgs())
        argRepl.push_back(
            isa<airrt::EventType>(regionArg.getType())
                ? airrt::WaitAllOp::create(builder, forOp.getLoc(), eventTy,
                                           SmallVector<Value>{})
                      .getResult(0)
                : newFor.getRegionIterArgs()[kept++]);
      newBody->getOperations().splice(newBody->end(),
                                      forOp.getBody()->getOperations());
      for (auto [oldArg, newArg] :
           llvm::zip(forOp.getBody()->getArguments(), argRepl))
        oldArg.replaceAllUsesWith(newArg);
      auto yield = cast<scf::YieldOp>(newBody->getTerminator());
      SmallVector<Value> keptYields;
      for (unsigned i : keptIdx)
        keptYields.push_back(yield.getOperand(i));
      yield->setOperands(keptYields);
      builder.setInsertionPointAfter(newFor);
      kept = 0;
      for (auto res : forOp.getResults())
        res.replaceAllUsesWith(
            isa<airrt::EventType>(res.getType())
                ? airrt::WaitAllOp::create(builder, forOp.getLoc(), eventTy,
                                           SmallVector<Value>{})
                      .getResult(0)
                : newFor.getResult(kept++));
      forOp.erase();
    }
  }

  void purgeSCFParContainingOnlyWaitAllOps(ModuleOp module) {
    SmallVector<scf::ParallelOp> scf_pars;
    module.walk([&](mlir::func::FuncOp f) {
      f.walk([&](scf::ParallelOp par_op) { scf_pars.push_back(par_op); });
    });
    OpBuilder builder(module);
    for (auto par_op : scf_pars) {
      bool containsOnlyWaitAll = true;
      par_op.walk([&](Operation *o) {
        if (isa<airrt::WaitAllOp>(o))
          return;
        else if (isa<scf::ParallelOp>(o))
          return;
        else if (o->mightHaveTrait<OpTrait::IsTerminator>())
          return;
        else {
          containsOnlyWaitAll = false;
          return;
        }
      });
      builder.setInsertionPoint(par_op);
      auto newWaitAll = airrt::WaitAllOp::create(
          builder, par_op->getLoc(),
          airrt::EventType::get(par_op->getContext()), par_op.getInitVals());
      for (auto res : par_op->getResults())
        res.replaceAllUsesWith(newWaitAll->getResult(0));
      par_op->erase();
    }
  }

  // Each element of 'port' is a {Port_N_Master_Slave, Port_N_ID} pair. They
  // will be read sequentially to select up to 8 stream switch ports to
  // monitor, using the select register at address {col, row, offset}.
  void insertNpuWriteStreamSwitchEventSel(
      OpBuilder &builder, std::vector<std::pair<uint8_t, uint8_t>> &ports,
      uint32_t offset, IntegerAttr col, IntegerAttr row) {
    uint32_t v0 = 0;
    for (unsigned i = 0; i < std::min(ports.size(), (size_t)4); i++) {
      v0 |= (ports[i].second << (i * 8));
      v0 |= (ports[i].first << ((i * 8) + 5));
    }
    auto loc0 = builder.getUnknownLoc();
    auto i32Ty = builder.getI32Type();
    Value addrVal0 = arith::ConstantOp::create(
        builder, loc0, i32Ty, builder.getI32IntegerAttr(offset));
    Value dataVal0 = arith::ConstantOp::create(builder, loc0, i32Ty,
                                               builder.getI32IntegerAttr(v0));
    AIEX::NpuWrite32Op::create(builder, loc0, addrVal0, dataVal0,
                               FlatSymbolRefAttr{}, col, row);
    uint32_t v1 = 0;
    if (ports.size() > 4)
      for (unsigned i = 4; i < std::min(ports.size(), (size_t)8); i++) {
        v1 |= (ports[i].second << ((i - 4) * 8));
        v1 |= (ports[i].first << (((i - 4) * 8) + 5));
      }
    Value addrVal1 = arith::ConstantOp::create(
        builder, loc0, i32Ty, builder.getI32IntegerAttr(offset + 0x4));
    Value dataVal1 = arith::ConstantOp::create(builder, loc0, i32Ty,
                                               builder.getI32IntegerAttr(v1));
    AIEX::NpuWrite32Op::create(builder, loc0, addrVal1, dataVal1,
                               FlatSymbolRefAttr{}, col, row);
  }

  // up to 8 events (up to 64 bits) will be written to the 8 event slots
  // (bytes) at address {col, row, offset}
  void insertNpuWriteTraceEvents(OpBuilder &builder,
                                 SmallVectorImpl<uint32_t> &events,
                                 uint32_t offset, IntegerAttr col,
                                 IntegerAttr row) {
    uint32_t v0 = 0;
    for (unsigned i = 0; i < std::min(events.size(), (size_t)4); i++)
      v0 |= ((events[i] & 0xff) << (i * 8));
    uint32_t v1 = 0;
    if (events.size() > 4)
      for (unsigned i = 4; i < std::min(events.size(), (size_t)8); i++)
        v1 |= ((events[i] & 0xff) << ((i - 4) * 8));

    auto loc1 = builder.getUnknownLoc();
    auto i32Ty1 = builder.getI32Type();
    Value addrV0 = arith::ConstantOp::create(builder, loc1, i32Ty1,
                                             builder.getI32IntegerAttr(offset));
    Value dataV0 = arith::ConstantOp::create(builder, loc1, i32Ty1,
                                             builder.getI32IntegerAttr(v0));
    AIEX::NpuWrite32Op::create(builder, loc1, addrV0, dataV0,
                               FlatSymbolRefAttr{}, col, row);
    Value addrV1 = arith::ConstantOp::create(
        builder, loc1, i32Ty1, builder.getI32IntegerAttr(offset + 0x4));
    Value dataV1 = arith::ConstantOp::create(builder, loc1, i32Ty1,
                                             builder.getI32IntegerAttr(v1));
    AIEX::NpuWrite32Op::create(builder, loc1, addrV1, dataV1,
                               FlatSymbolRefAttr{}, col, row);
  }

  // configure events to monitor
  LogicalResult insertNpuWrite32ForTrace(ModuleOp module, int64_t trace_size,
                                         int64_t trace_offset) {
    // Either container: the rolled path has already turned the control func
    // into its runtime_sequence by the time this runs.
    DenseSet<Operation *> coreFuncs = functionsCalledByCores(module);
    SmallVector<Operation *> funcOps;
    module.walk([&](mlir::func::FuncOp f) {
      if (!isCoreCode(f, coreFuncs))
        funcOps.push_back(f);
    });
    module.walk([&](AIE::RuntimeSequenceOp s) { funcOps.push_back(s); });

    for (auto f : funcOps) {
      OpBuilder builder(f);
      auto d = f->getParentOfType<AIE::DeviceOp>();
      if (!d)
        continue;

      auto &target_model = d.getTargetModel();
      std::map<int, int> chanToIdMap;
      if (f->getRegion(0).empty())
        continue;
      builder.setInsertionPointToStart(&f->getRegion(0).front());
      // Helper: emit NpuWrite32Op from integer address/value literals.
      auto makeNpuWrite32Fn = [&](uint32_t addr, uint32_t val,
                                  IntegerAttr colAttr, IntegerAttr rowAttr) {
        auto loc = builder.getUnknownLoc();
        auto ty = builder.getI32Type();
        Value addrV = arith::ConstantOp::create(
            builder, loc, ty, builder.getI32IntegerAttr(addr));
        Value dataV = arith::ConstantOp::create(builder, loc, ty,
                                                builder.getI32IntegerAttr(val));
        AIEX::NpuWrite32Op::create(builder, loc, addrV, dataV,
                                   FlatSymbolRefAttr{}, colAttr, rowAttr);
      };
      for (auto pktFlow : d.getOps<AIE::PacketFlowOp>()) {
        Region &r = pktFlow.getPorts();
        Block &b = r.front();
        int flowID = pktFlow.IDInt();
        // Value-initialize: AIE::Port is a plain aggregate, and a packet
        // flow region without a PacketSourceOp / PacketDestOp would
        // otherwise leave these indeterminate before the bundle check.
        AIE::Port sourcePort{}, destPort{};
        AIE::TileOp srcTile, destTile;

        // find all packet flow with trace port as source
        for (Operation &Op : b.getOperations()) {
          if (auto pktSrc = dyn_cast_if_present<AIE::PacketSourceOp>(Op)) {
            srcTile = dyn_cast_if_present<AIE::TileOp>(
                pktSrc.getTile().getDefiningOp());
            sourcePort = pktSrc.port();
          } else if (auto pktDest =
                         dyn_cast_if_present<AIE::PacketDestOp>(Op)) {
            destTile = dyn_cast_if_present<AIE::TileOp>(
                pktDest.getTile().getDefiningOp());
            destPort = pktDest.port();
          }
        }
        if (sourcePort.bundle != AIE::WireBundle::Trace)
          continue;

        int srcColIndex = srcTile.colIndex();
        int srcRowIndex = srcTile.rowIndex();
        int dstColIndex = destTile.colIndex();
        int dstRowIndex = destTile.rowIndex();
        if (!target_model.isCoreTile(srcColIndex, srcRowIndex) &&
            !target_model.isMemTile(srcColIndex, srcRowIndex)) {
          pktFlow->emitOpError("unsupported trace src.");
          return failure();
        }
        if (!target_model.isShimNOCTile(dstColIndex, dstRowIndex)) {
          pktFlow->emitOpError("unsupported trace dest.");
          return failure();
        }
        int pkt_type = 0;
        if (target_model.isMemTile(srcColIndex, srcRowIndex))
          pkt_type = 3;
        else if (sourcePort.channel == 1)
          pkt_type = 1;
        int buff_size = trace_size / target_model.columns();
        int buff_offset = trace_offset; // todo: get from func args?
        buff_offset += dstColIndex * buff_size;
        auto col = builder.getIntegerAttr(builder.getI32Type(), srcColIndex);
        auto row = builder.getIntegerAttr(builder.getI32Type(), srcRowIndex);
        // configure tile trace
        if (target_model.isCoreTile(srcColIndex, srcRowIndex)) {
          // event boardcast to sync timer
          uint32_t core_reg_timer_control = 0x34000;
          uint32_t core_reg_trace_control0 = 0x340D0;
          uint32_t core_reg_trace_control1 = 0x340D4;
          uint32_t core_event_broadcast_15 = 122;
          makeNpuWrite32Fn(core_reg_timer_control, core_event_broadcast_15 << 8,
                           col, row);
          makeNpuWrite32Fn(core_reg_trace_control0,
                           core_event_broadcast_15 << 16, col, row);
          makeNpuWrite32Fn(core_reg_trace_control1, pkt_type << 12 | flowID,
                           col, row);

          // configure events to monitor
          // todo: allow user to specify?
          // INSTR_VECTOR, INSTR_EVENT_1, INSTR_EVENT_0, true,
          // PORT_RUNNING_1 PORT_RUNNING_0, LOCK_RELEASE_REQ,LOCK_ACQUIRE_REQ
          SmallVector<uint32_t> trace_events = {37, 34, 33, 1, 79, 75, 45, 44};
          uint32_t core_reg_trace_event0 = 0x340E0;
          insertNpuWriteTraceEvents(builder, trace_events,
                                    core_reg_trace_event0, col, row);

          // configure ports to monitor
          // todo: allow user to specify?
          // {Port_N_Master_Slave, Port_N_ID}
          std::vector<std::pair<uint8_t, uint8_t>> ports{{1, 1}, {0, 1}};
          uint32_t core_reg_strm_sw_event_sel_0 = 0x3FF00;
          insertNpuWriteStreamSwitchEventSel(
              builder, ports, core_reg_strm_sw_event_sel_0, col, row);

        } else if (target_model.isMemTile(dstColIndex, srcRowIndex)) {
          // event boardcast to sync timer
          uint32_t mem_reg_timer_control = 0x94000;
          uint32_t mem_reg_trace_control0 = 0x940D0;
          uint32_t mem_reg_trace_control1 = 0x940D4;
          uint32_t mem_event_broadcast_15 = 157;
          makeNpuWrite32Fn(mem_reg_timer_control, mem_event_broadcast_15 << 8,
                           col, row);
          makeNpuWrite32Fn(mem_reg_trace_control0, mem_event_broadcast_15 << 16,
                           col, row);
          makeNpuWrite32Fn(mem_reg_trace_control1, pkt_type << 12 | flowID, col,
                           row);

          // configure events to monitor
          // todo: allow user to specify?
          // PORT_RUNNING_2, PORT_RUNNING_1, PORT_RUNNING_0, true,
          // PORT_RUNNING_6, PORT_RUNNING_5, PORT_RUNNING_4, PORT_RUNNING_3
          SmallVector<uint32_t> trace_events = {88,  84,  80, 1,
                                                104, 100, 96, 92};
          uint32_t mem_reg_trace_event0 = 0x940E0;
          insertNpuWriteTraceEvents(builder, trace_events, mem_reg_trace_event0,
                                    col, row);

          // {Port_N_Master_Slave, Port_N_ID}
          std::vector<std::pair<uint8_t, uint8_t>> ports{
              {1, 0}, {1, 1}, {1, 2}, {0, 0}, {0, 1}, {0, 2}, {0, 3}};
          uint32_t mem_reg_strm_sw_event_sel_0 = 0xB0F00;
          insertNpuWriteStreamSwitchEventSel(
              builder, ports, mem_reg_strm_sw_event_sel_0, col, row);
        }

        // configure shim tile
        if (chanToIdMap.count(dstColIndex) == 0)
          chanToIdMap[dstColIndex] = 15;
        int bdID = chanToIdMap[dstColIndex];
        if (bdID < 4) {
          pktFlow->emitOpError("runs out of bd_id.");
          return failure();
        }

        // The BD length is in 32-bit words; buff_size is in bytes.
        AIEX::NpuWriteBdOp::create(
            builder, builder.getUnknownLoc(), dstColIndex, bdID, buff_size / 4,
            buff_offset,
            /*enable_packet*/ 1, /*out_of_order_id*/ 0,
            /*packet_id*/ flowID, pkt_type,
            /* d0_size */ 0, /* d0_stride */ 0, /* d1_size */ 0,
            /* d1_stride */ 0, /* d2_size */ 0, /* d2_stride */ 0,
            /* iteration_current */ 0, /* iteration_size */ 0,
            /* iteration_stride */ 0, /* next_bd */ 0, dstRowIndex,
            /* use_next_bd */ 0,
            /* valid_bd */ 1, /* lock_rel_val */ 0, /* lock_rel_id */ 0,
            /* lock_acq_enable */ 0, /* lock_acq_val */ 0,
            /* lock_acq_id */ 0,
            /* d0_zero_before */ 0, /* d1_zero_before */ 0,
            /* d2_zero_before */ 0,
            /* d0_zero_after */ 0, /* d1_zero_after */ 0,
            /* d2_zero_after */ 0, /* burst_length */ 0,
            /* axcache */ nullptr, /* channel */ nullptr,
            /* direction */ nullptr, /* d3_size */ nullptr,
            /* d3_stride */ nullptr);
        uint32_t addr = (dstColIndex << target_model.getColumnShift()) |
                        (0x1D004 + bdID * 0x20);
        {
          auto patchLoc = builder.getUnknownLoc();
          Value buffOffsetVal =
              arith::ConstantOp::create(builder, patchLoc, builder.getI32Type(),
                                        builder.getI32IntegerAttr(buff_offset));
          AIEX::NpuAddressPatchOp::create(builder, patchLoc, addr,
                                          /* addr_val */ Value(),
                                          /* ddr_id */ 2, buffOffsetVal);
        }

        int address;
        if (destPort.channel == 0)
          address = 0x1D204;
        else if (destPort.channel == 1)
          address = 0x1D20C;
        else {
          pktFlow->emitOpError("unknown trace dest.");
          return failure();
        }
        makeNpuWrite32Fn(
            address, bdID,
            builder.getIntegerAttr(builder.getI32Type(), dstColIndex),
            builder.getIntegerAttr(builder.getI32Type(), dstRowIndex));
        chanToIdMap[dstColIndex]--;
      }

      // broadcast event to sync timer
      auto zero = builder.getIntegerAttr(builder.getI32Type(), 0);
      makeNpuWrite32Fn(0x34000, 127 << 8, zero, zero);
      makeNpuWrite32Fn(0x3404C, 127, zero, zero);
      makeNpuWrite32Fn(0x34008, 127, zero, zero);
    }
    return success();
  }
};

} // namespace xilinx

namespace xilinx {
namespace airrt {

std::unique_ptr<mlir::Pass> createAIRRtToNpuPass() {
  return std::make_unique<AIRRtToNpuPass>();
}

} // namespace airrt
} // namespace xilinx
