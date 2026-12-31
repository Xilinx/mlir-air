//===- AIRToAIEPass.cpp -----------------------------------------*- C++ -*-===//
//
// Copyright (C) 2021-2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "air/Conversion/AIRToAIESchedulingUtils.h"
#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Dialect/AIRRt/AIRRtDialect.h"
#include "air/Dialect/AIRRt/AIRRtOps.h"
#include "air/Transform/AIRDependencyScheduleOpt.h"
#include "air/Util/Dependency.h"
#include "air/Util/Util.h"
#include <numeric>

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEPlacer.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"

#include "mlir/Conversion/LinalgToStandard/LinalgToStandard.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/IR/Iterators.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetOperations.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <deque>
#include <numeric>
#include <set>
#include <unordered_set>
#include <vector>

#define DEBUG_TYPE "air-to-aie"

using namespace mlir;

// namespace {
namespace xilinx {
namespace air {

// A circular chain that repeats a unit of transfers, each copy at addresses a
// fixed stride per slot past the last copy's, wrapping after `size` copies --
// a memtile sending a pattern of buffers a block at a time over a row, say:
// the unit and, per slot, its stride. Each BD then advances its address on
// each run (aie.dma_bd iteration), as an objectFifo's deep pool does; the
// chain's copies a whole number of wraps, each cycle starts where the last
// did. None when the chain is not such copies.
struct IteratingChain {
  size_t unit;
  int64_t size;
  SmallVector<int64_t> strides;
};
static std::optional<IteratingChain>
foldIteratingChain(ArrayRef<Operation *> ops) {
  // A transfer's buffer, sizes and strides, and its constant start, in
  // elements.
  struct Shape {
    Value memref;
    SmallVector<int64_t> sizes, strides;
    int64_t start;
  };
  auto shapeOf = [](Operation *op) -> std::optional<Shape> {
    auto chan = dyn_cast<air::ChannelInterface>(op);
    if (!chan)
      return std::nullopt;
    auto ty = dyn_cast<MemRefType>(chan.getMemref().getType());
    if (!ty || !ty.hasStaticShape())
      return std::nullopt;
    Shape s{chan.getMemref(), {}, {}, 0};
    for (OpFoldResult r : chan.getMixedSizes()) {
      auto c = getConstantIntValue(r);
      if (!c)
        return std::nullopt;
      s.sizes.push_back(*c);
    }
    for (OpFoldResult r : chan.getMixedStrides()) {
      auto c = getConstantIntValue(r);
      if (!c)
        return std::nullopt;
      s.strides.push_back(*c);
    }
    auto offsets = chan.getMixedOffsets();
    if (offsets.size() != s.strides.size())
      return offsets.empty() ? std::optional<Shape>(s) : std::nullopt;
    for (auto [o, st] : llvm::zip_equal(offsets, s.strides)) {
      auto c = getConstantIntValue(o);
      if (!c)
        return std::nullopt;
      s.start += *c * st;
    }
    return s;
  };
  // One BD sends a copy as it does the unit's transfer: so the copy must be
  // on the same channel, to the same destination (indices), with the same
  // padding -- the BD keeps the unit's packet header and padding.
  auto sameRoute = [](Operation *x, Operation *y) {
    auto cx = cast<air::ChannelInterface>(x);
    auto cy = cast<air::ChannelInterface>(y);
    return cx.getChanName() == cy.getChanName() &&
           llvm::equal(cx.getIndices(), cy.getIndices(),
                       [](Value a, Value b) {
                         auto ca = getConstantIntValue(a);
                         return a == b || (ca && ca == getConstantIntValue(b));
                       }) &&
           x->getAttr("pad_before") == y->getAttr("pad_before") &&
           x->getAttr("pad_after") == y->getAttr("pad_after");
  };
  size_t m = ops.size();
  SmallVector<Shape> shapes;
  for (Operation *op : ops) {
    auto s = shapeOf(op);
    if (!s)
      return std::nullopt;
    shapes.push_back(*s);
  }
  for (size_t p = 1; 2 * p <= m; p++) {
    if (m % p)
      continue;
    size_t copies = m / p;
    bool alike = true;
    for (size_t i = p; i < m && alike; i++) {
      const Shape &a = shapes[i], &b = shapes[i % p];
      alike = a.memref == b.memref && a.sizes == b.sizes &&
              a.strides == b.strides &&
              isa<air::ChannelPutOp>(ops[i]) ==
                  isa<air::ChannelPutOp>(ops[i % p]) &&
              sameRoute(ops[i], ops[i % p]);
    }
    if (!alike)
      continue;
    // The wrap: the first copy back at the unit's addresses.
    size_t n = copies;
    for (size_t c = 1; c < copies; c++)
      if (llvm::all_of(llvm::seq<size_t>(0, p), [&](size_t u) {
            return shapes[c * p + u].start == shapes[u].start;
          })) {
        n = c;
        break;
      }
    if (n < 2 || copies % n)
      continue;
    SmallVector<int64_t> strides;
    for (size_t u = 0; u < p; u++)
      strides.push_back(shapes[p + u].start - shapes[u].start);
    bool steps = llvm::all_of(llvm::seq<size_t>(0, m), [&](size_t i) {
      size_t c = i / p, u = i % p;
      return shapes[i].start == shapes[u].start + (int64_t)(c % n) * strides[u];
    });
    if (steps && llvm::all_of(strides, [](int64_t s) { return s >= 0; }))
      return IteratingChain{p, (int64_t)n, strides};
  }
  return std::nullopt;
}

struct AIRToAIEConversionOptions {
  int64_t col_offset;
  int64_t row_offset;
  bool emit_while;
  bool emit_herd_lock;
  bool generate_shim_dma;
  bool insert_trace_packet_flow;
  bool use_lock_race_condition_fix;
  // v2: daisy-chained lock emission for shared L2 buffers with
  // fan-in (N writers + 1 reader) or fan-out (1 writer + N readers) sub-
  // region access patterns. Emits 1 cap lock + N init=0 signal locks
  // forming a strict producer-ordering chain, eliminating concurrent-
  // access races on the memtile DMA. Mutually exclusive with v1.
  bool use_lock_race_condition_fix_v2;
  // Target a static TXN binary (full ELF). Only then does a herd's runtime
  // scalar have to leave the control plane for a scratchpad parameter.
  bool output_elf;
  AIE::AIEDevice device;
  unsigned stack_size;
};

// Where a transfer through `view`, a view of an L1 buffer, starts in the
// buffer, in elements. A subview or a reinterpret_cast can move the start. A
// chain with one is accepted when it selects a contiguous run of the buffer at
// a static offset: subviews, reinterpret_casts, reshapes and casts, which keep
// the view's offset from the buffer in its layout, ending in the canonical
// strides of its shape. 0 for a chain with neither, or a view of another
// buffer than `buffer` (the other end of a two-ended copy); failure for one
// a BD cannot address.
static FailureOr<int64_t> getViewStartInBuffer(Value view, Operation *buffer) {
  bool moved = false, layoutKept = true;
  Operation *root = nullptr;
  for (Value v = view; Operation *def = v.getDefiningOp();) {
    root = def;
    if (!isa<ViewLikeOpInterface, CastOpInterface>(def))
      break;
    moved |= isa<memref::SubViewOp, memref::ReinterpretCastOp>(def);
    layoutKept &=
        isa<memref::SubViewOp, memref::ReinterpretCastOp, memref::ExpandShapeOp,
            memref::CollapseShapeOp, memref::CastOp>(def);
    v = def->getOperand(0);
  }
  if (!moved || root != buffer)
    return 0;
  auto ty = dyn_cast<MemRefType>(view.getType());
  SmallVector<int64_t> strides;
  int64_t offset = 0;
  if (!layoutKept || !ty || !ty.hasStaticShape() ||
      failed(ty.getStridesAndOffset(strides, offset)) ||
      ShapedType::isDynamic(offset) ||
      !ty.areTrailingDimsContiguous(ty.getRank()))
    return failure();
  return offset;
}

// --- Runtime herd parameters via the scratchpad ---------------------------
//
// A herd's scalar operands reach its cores through the `__air_herd_rtp` buffer,
// which the runtime sequence fills with `aiex.npu.write32`. That works only
// when the value is a compile-time constant: a static TXN binary -- what the
// full-ELF output format emits -- has nowhere to put a value the host has not
// supplied yet, and rejects the write with
//
//   'aiex.npu.write32' op Cannot translate write32 with non-constant address
//   or value to a static TXN binary
//
// mlir-aie's scratchpad parameters are the data-plane alternative: the core
// reads the value from a firmware scratchpad the host writes per dispatch, so
// the instruction stream stays constant. Only *runtime* operands are routed
// this way; a constant keeps the existing RTP path, which costs no state-table
// entry (there are 32 for the whole module) and leaves every existing design
// lowering exactly as before.
//
// The slot numbering is deliberately left alone -- a runtime operand still
// consumes its `__air_herd_rtp` word, it just goes unread. Keeping the two
// sides' slot arithmetic identical is worth one wasted word per parameter.
// "Not an arith.constant" is too weak a test here: this pass runs long before
// the canonicalization that folds an index_cast of a constant, so it would
// classify values that do end up constant as runtime, move them to the
// scratchpad, and leave nobody to write them -- silently changing a design
// that built correctly before. The value has to be genuinely unknowable at
// compile time, which means it traces back to a block argument (the runtime
// sequence's own operand) rather than to any computation on constants.
// Not every block argument qualifies. The scratchpad holds ONE value per
// dispatch, so a value that varies within a dispatch cannot live there: an
// scf.for induction variable is a block argument too, and routing it to the
// scratchpad would freeze it at whatever the host last wrote. The operand has
// to reach the enclosing function's own argument, which is the only thing that
// is fixed for a dispatch and supplied by the host.
//
// Herd operands normally arrive through air.launch/segment/herd nesting rather
// than directly, so the walk resolves each hierarchy block argument to the
// operand it is tied to and keeps going.
static bool isRuntimeHerdOperand(Value koperand) {
  Value v = koperand;
  while (true) {
    // Look through the width/type adjustments AIR inserts around scalars.
    while (Operation *def = v.getDefiningOp()) {
      if (!llvm::isa<arith::IndexCastOp, arith::TruncIOp, arith::ExtUIOp,
                     arith::ExtSIOp, arith::BitcastOp>(def))
        return false;
      v = def->getOperand(0);
    }
    auto blockArg = llvm::dyn_cast<BlockArgument>(v);
    if (!blockArg)
      return false;
    Operation *owner = blockArg.getOwner()->getParentOp();
    if (llvm::isa<func::FuncOp>(owner))
      return true;
    auto hier = llvm::dyn_cast<air::HierarchyInterface>(owner);
    if (!hier)
      return false; // a loop IV, or any other region we cannot see through
    Value tied = hier.getTiedKernelOperand(blockArg);
    if (!tied) // an induction variable of the hierarchy op itself
      return false;
    v = tied;
  }
}

// The name both halves of the lowering agree on. AIRRtToNpu re-derives it to
// decide whether to skip a write, so this must stay a pure function of the
// herd's symbol, its instance number among herds of that name
// (air.herd_rtp_index) and the slot. Herds without a symbol keep the RTP path:
// there would be no stable name to agree on.
static std::string getHerdParamName(air::HerdOp h, unsigned slot) {
  auto sym = h->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
  if (!sym)
    return "";
  std::string name = "__air_param_" + sym.getValue().str();
  if (auto n = h->getAttrOfType<IntegerAttr>(air::attrs::HerdRtpIndex))
    name += "_rtp" + std::to_string(n.getInt());
  return name + "_" + std::to_string(slot);
}

// Declare the parameter at module scope, once. The scratchpad is one hardware
// resource shared by every PDI a runtime sequence loads, so the declaration is
// global and every core of the herd refers to the same one -- which is also
// why a herd spanning N cores costs one state-table entry per slot rather than
// N.
static void declareHerdScratchpadParameter(air::HerdOp h, StringRef name,
                                           Type type) {
  auto module = h->getParentOfType<ModuleOp>();
  if (!module || module.lookupSymbol(name))
    return;
  OpBuilder b(module.getBodyRegion());
  b.setInsertionPointToStart(module.getBody());
  AIEX::ScratchpadParameterOp::create(b, h.getLoc(), b.getStringAttr(name),
                                      TypeAttr::get(type),
                                      /*state_table_idx=*/nullptr,
                                      /*kind=*/nullptr, /*min_value=*/nullptr,
                                      /*max_value=*/nullptr,
                                      /*joint_bounds=*/nullptr,
                                      /*offset_multiple=*/nullptr);
}

// Breakpoint stages for debugging with --test-patterns
// Each stage represents a point in the pipeline where execution can stop
// for debugging purposes.
enum class PipelineStage {
  AfterCreateAIEModules,  // After createAIEModulesAndOutlineCores
  AfterCloneMemcpys,      // After cloneL2AndL3MemcpysToDeviceOp
  AfterLowerExecute,      // After lowerAirExecute + lowerScfAirTokens
  AfterSpecializeChannel, // After specializeChannelBundle
  AfterAllocBuffers,      // After allocL1/L2Buffers
  AfterRenumberMemcpy,    // After renumberMemcpyIfOps
  AfterLowerAIRMemcpy,    // After lowerAIRMemcpyOp
  AfterTracePacketFlow,   // After createTracePacketFlow
  AfterLowerMemRefCopy,   // After lowerMemRefCopyToLoops
  Complete                // Full pipeline including metadata/cleanup
};

// get memcpy operation volumn (elements) as int
int getMemcpySizesAsInt(Value memref, ArrayRef<OpFoldResult> sizes) {
  BaseMemRefType memTy = llvm::cast<BaseMemRefType>(memref.getType());
  if (sizes.empty())
    return air::getTensorVolume(memTy);
  else {
    int output = 1;
    for (auto s : sizes) {
      auto c = getConstantIntValue(s);
      if (!c) {
        output = -1;
        break;
      }
      output *= *c;
    }
    return output;
  }
}

// Allocator for shim NOC tiles. AIR no longer makes shim placement decisions;
// each call to getShimTile() emits an unplaced aie.logical_tile<ShimNOCTile>.
// resolveLogicalShimTiles() runs the placer after channel lowering completes
// to convert them into physical aie.tile ops. The placer's
// findTileWithCapacity / hasAvailableChannels logic in mlir-aie absorbs the
// channel-aware merging that used to live here. See RFC #1567.
struct ShimTileAllocator {

  const AIE::AIETargetModel &aie_target;
  // Channel symbol names that went through getShimTile(); consumed downstream
  // for objectfifo metadata labeling.
  std::vector<std::string> chan_names;
  // Logical shim tiles emitted during channel lowering, one per call. Each
  // is a fresh op created via the active PatternRewriter; entries are
  // cleared and replaced with physical aie.tile by resolveLogicalShimTiles.
  std::vector<AIE::LogicalTileOp> logical_shim_tiles;

  ShimTileAllocator(const AIE::AIETargetModel &target) : aie_target(target) {}

  // Emit a fresh aie.logical_tile<ShimNOCTile>(?, ?) and return its result.
  // No round-robin column selection, no per-direction capacity tracking; the
  // placer handles all of that. Must be called from inside a pattern with an
  // active rewriter, since the result is immediately consumed by ops the
  // rewriter is building.
  Value getShimTile(PatternRewriter &rewriter, AIE::DeviceOp aie_device,
                    std::string chan_name) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(aie_device.getBody());
    auto logical = AIE::LogicalTileOp::create(rewriter, aie_device.getLoc(),
                                              AIE::AIETileType::ShimNOCTile,
                                              /*col=*/IntegerAttr(),
                                              /*row=*/IntegerAttr());
    logical_shim_tiles.push_back(logical);
    chan_names.push_back(chan_name);
    return logical.getResult();
  }

  // Resolve all aie.logical_tile<ShimNOCTile> into physical aie.tile via the
  // SequentialPlacer. Must be called after channel lowering completes — once
  // the greedy rewriter has settled — so no Operation* is held across rewrite
  // iterations.
  LogicalResult resolveLogicalShimTiles(AIE::DeviceOp aie_device) {
    if (logical_shim_tiles.empty())
      return success();

    AIE::SequentialPlacer placer;
    placer.initialize(aie_device, /*controlOverlay=*/false,
                      /*adaptiveOverlay=*/false, /*packetSwitched=*/false);
    if (failed(placer.place(aie_device)))
      return aie_device.emitError("failed to place logical shim tiles");

    for (auto logical : logical_shim_tiles) {
      auto placement = placer.getPlacement(logical.getOperation());
      if (!placement)
        return logical.emitError("no placement for logical shim tile");
      auto physTile =
          air::getPhysTileOp(aie_device, placement->col, placement->row);
      logical.getResult().replaceAllUsesWith(physTile.getResult());
      logical.erase();
    }
    logical_shim_tiles.clear();
    return success();
  }
};

bool isMM2S(AIE::DMAChannel channel) {
  return (channel.direction == AIE::DMAChannelDir::MM2S);
}

std::string createSymbolName(Operation *symbol_table, std::string dma_name) {
  // Scans for `sym_name` rather than using `SymbolTable::lookupSymbolIn`, for
  // the reason given on `air::lookupBySymName`: the ops named here need not
  // implement `SymbolOpInterface`, and lookup only finds ops that do.
  llvm::DenseSet<StringRef> taken;
  for (Region &region : symbol_table->getRegions())
    for (Block &block : region)
      for (Operation &op : block)
        if (auto name =
                op.getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
          taken.insert(name.getValue());

  std::string new_cname = dma_name;
  int which_try = 0;
  while (taken.contains(new_cname))
    new_cname = dma_name + "_" + std::to_string(++which_try);
  return new_cname;
}

// Accepts either a physical AIE::TileOp or an unplaced AIE::LogicalTileOp via
// the AIE::TileLike interface.
AIE::BufferOp allocateBufferOp(uint64_t &BufferId, MemRefType memrefTy,
                               AIE::TileLike tileLike,
                               mlir::StringAttr attr = nullptr, int x = -1,
                               int y = -1) {
  Operation *tileOp = tileLike.getOperation();
  OpBuilder builder(tileOp);
  Operation *t = tileOp;
  while (isa_and_present<AIE::TileLike>(t->getNextNode()))
    t = t->getNextNode();
  builder.setInsertionPointAfter(t);
  AIE::BufferOp bufferOp = AIE::BufferOp::create(
      builder, tileOp->getLoc(), memrefTy, tileOp->getResult(0),
      /*sym_name*/ nullptr,
      /*address*/ nullptr, /*initial_value*/ nullptr,
      /*mem_bank*/ nullptr);

  std::stringstream ss =
      air::generateBufferNameInStringStream("buf", BufferId, attr, x, y);
  bufferOp->setAttr(SymbolTable::getSymbolAttrName(),
                    StringAttr::get(tileOp->getContext(), ss.str()));

  return bufferOp;
}

// Set data layout attribute on AIE device to specify index type has 32 bits
// width
void setAIEDeviceDataLayout(OpBuilder &builder, AIE::DeviceOp aie_dev) {
  auto indexType = builder.getIndexType();
  auto dlEntry =
      DataLayoutEntryAttr::get(indexType, builder.getI64IntegerAttr(32));
  auto dlSpec = DataLayoutSpecAttr::get(builder.getContext(), {dlEntry});
  aie_dev->setAttr(DLTIDialect::kDataLayoutAttrName, dlSpec);
}

// Every memref type in `f`, its signature included, in the default memory
// space. aie-normalize-address-spaces leaves a core's buffers there; it retypes
// a function's signature but not the uses of its arguments.
static void toDefaultMemorySpace(func::FuncOp f) {
  AttrTypeReplacer replacer;
  replacer.addReplacement([](UnrankedMemRefType u) -> std::optional<Type> {
    if (!u.getMemorySpace())
      return std::nullopt;
    return UnrankedMemRefType::get(u.getElementType(), Attribute());
  });
  replacer.addReplacement([](MemRefType m) -> std::optional<Type> {
    if (!m.getMemorySpace())
      return std::nullopt;
    return MemRefType::get(m.getShape(), m.getElementType(), m.getLayout(),
                           nullptr);
  });
  // (the signature is the function_type attribute: attributes too)
  replacer.recursivelyReplaceElementsIn(f, /*replaceAttrs=*/true,
                                        /*replaceLocs=*/false,
                                        /*replaceTypes=*/true);
}

// Removes llvm.noalias from each memref argument of a cloned callee that
// `call` does not prove disjoint from the other memref arguments (different
// buffers, or both only read). Only the frontend sets it, as __restrict in a C
// kernel; it stays where every call proves it.
static void narrowNoAlias(func::CallOp call, func::FuncOp fn) {
  auto writes = [&](unsigned i) {
    bool r = false, w = false;
    air::getFuncArgAccess(fn, i, r, w);
    return w;
  };
  // Distinct roots are distinct buffers only when both are allocations;
  // block arguments, globals and other definitions may still alias.
  auto allocated = [](Value root) {
    return isa_and_present<memref::AllocOp, memref::AllocaOp, AIE::BufferOp>(
        root.getDefiningOp());
  };
  StringRef noalias = LLVM::LLVMDialect::getNoAliasAttrName();
  unsigned n = call.getNumOperands();
  for (unsigned i = 0; i < n; ++i) {
    if (!isa<MemRefType>(call.getOperand(i).getType()))
      continue;
    Value ri = air::resolveBufferRoot(call.getOperand(i));
    bool disjoint = true;
    for (unsigned j = 0; j < n && disjoint; ++j) {
      if (j == i || !isa<MemRefType>(call.getOperand(j).getType()))
        continue;
      Value rj = air::resolveBufferRoot(call.getOperand(j));
      bool distinct = ri != rj && allocated(ri) && allocated(rj);
      if (!distinct && (writes(i) || writes(j)))
        disjoint = false;
    }
    if (!disjoint)
      fn.removeArgAttr(i, noalias);
  }
}

// A declaration in `device` of the external function `name`, called with
// `callType`. Memref layouts are dropped: external kernels take bare pointers.
// LLVM intrinsics (`llvm.*`) are declared as they are.
static func::FuncOp declareExternalCallee(AIE::DeviceOp device,
                                          AIE::CoreOp core, StringRef name,
                                          FunctionType callType) {
  SmallVector<Type> inputs;
  for (Type t : callType.getInputs()) {
    auto m = dyn_cast<MemRefType>(t);
    inputs.push_back(m ? MemRefType::get(m.getShape(), m.getElementType(),
                                         MemRefLayoutAttrInterface{},
                                         m.getMemorySpace())
                       : t);
  }
  auto fn = func::FuncOp::create(
      device.getLoc(), name,
      FunctionType::get(device.getContext(), inputs, callType.getResults()));
  fn.setPrivate();
  if (name.starts_with("llvm.")) {
    device.insert(device.getBody()->getTerminator(), fn);
    return fn;
  }
  // Attributes of the host declaration (link_with, llvm.emit_c_interface).
  if (auto parentModule = device->getParentOfType<ModuleOp>())
    if (auto origFn = parentModule.lookupSymbol<func::FuncOp>(name))
      for (auto attr : origFn->getDiscardableAttrs())
        fn->setAttr(attr.getName(), attr.getValue());
  if (!fn->hasAttr("link_with"))
    if (auto attr = core->getAttrOfType<StringAttr>("link_with"))
      fn->setAttr("link_with", attr);
  if (!fn->hasAttr(LLVM::LLVMDialect::getEmitCWrapperAttrName()))
    fn->setAttr(LLVM::LLVMDialect::getEmitCWrapperAttrName(),
                UnitAttr::get(device.getContext()));
  device.insert(device.getBody()->getTerminator(), fn);
  return fn;
}

// Casts the operands of `call`, and its results back, where their types
// differ from `fn`'s in layout or memory space. Returns the call, which is a
// new one if a result type changed.
static func::CallOp matchCallToCallee(func::CallOp call, func::FuncOp fn) {
  FunctionType fnType = fn.getFunctionType();
  OpBuilder b(call);
  SmallVector<Value> newOperands;
  bool needsUpdate = false;
  for (auto [operand, inputType] :
       llvm::zip(call.getOperands(), fnType.getInputs())) {
    if (operand.getType() == inputType) {
      newOperands.push_back(operand);
      continue;
    }
    auto om = dyn_cast<BaseMemRefType>(operand.getType());
    auto im = dyn_cast<BaseMemRefType>(inputType);
    if (om && im && om.getMemorySpace() != im.getMemorySpace() &&
        memref::MemorySpaceCastOp::areCastCompatible(om, im)) {
      newOperands.push_back(memref::MemorySpaceCastOp::create(
          b, call.getLoc(), inputType, operand));
      needsUpdate = true;
      continue;
    }
    if (!memref::CastOp::areCastCompatible(operand.getType(), inputType)) {
      call.emitError("cannot cast operand type ")
          << operand.getType() << " to normalized function type " << inputType;
      newOperands.push_back(operand);
      continue;
    }
    newOperands.push_back(
        memref::CastOp::create(b, call.getLoc(), inputType, operand));
    needsUpdate = true;
  }
  if (needsUpdate)
    call->setOperands(newOperands);
  if (call.getResultTypes() == fnType.getResults())
    return call;
  auto newCall = func::CallOp::create(b, call.getLoc(), fn, call.getOperands());
  for (auto [oldRes, newRes] :
       llvm::zip(call.getResults(), newCall.getResults())) {
    Value v = newRes;
    if (v.getType() != oldRes.getType())
      v = memref::MemorySpaceCastOp::create(b, call.getLoc(), oldRes.getType(),
                                            v);
    oldRes.replaceAllUsesWith(v);
  }
  call->erase();
  return newCall;
}

// The device's copy of `global`, which `user` in a cloned function refers to:
// one already there, or a new private constant with its type, value and
// alignment. Each core gets its own copy, so `global` must be a constant with
// an initial value. Copies of two globals stay apart even when equal, as each
// global has its own address. The copy is in the default memory space, as the
// cloned function's memrefs are, and is named apart from every symbol of the
// device and the module, so that the two can be lowered into one symbol table.
static FailureOr<memref::GlobalOp> copyConstantGlobal(AIE::DeviceOp device,
                                                      memref::GlobalOp global,
                                                      Operation *user) {
  if (!global.getConstant() ||
      !isa_and_present<ElementsAttr>(global.getInitialValueAttr()))
    return user->emitOpError("refers to ")
           << global.getSymNameAttr()
           << ", which a core can only have a copy of if it is a constant "
              "with an initial value";
  MemRefType t = global.getType();
  auto type =
      MemRefType::get(t.getShape(), t.getElementType(), t.getLayout(), nullptr);
  constexpr StringLiteral copyOf = "air.copy_of";
  auto source = FlatSymbolRefAttr::get(global.getSymNameAttr());
  for (auto g : device.getOps<memref::GlobalOp>())
    if (g->getAttr(copyOf) == source)
      return g;
  auto copy = cast<memref::GlobalOp>(global->clone());
  copy.setType(type);
  copy.setSymVisibility("private");
  copy->setAttr(copyOf, source);
  auto taken = [](Operation *table, const std::string &name) {
    return table && createSymbolName(table, name) != name;
  };
  ModuleOp module = device->getParentOfType<ModuleOp>();
  std::string name;
  for (int i = 0; name.empty() || taken(device, name) || taken(module, name);
       ++i)
    name = global.getSymName().str() + "_" + std::to_string(i);
  copy.setSymName(name);
  device.insert(device.getBody()->getTerminator(), copy);
  return copy;
}

// --- Sharing compute that cores repeat -------------------------------------
//
// As its last step, air-to-aie outlines the largest lock-free region ops of
// every aie.core into a private func and merges structurally equivalent ones,
// so the backend lowers each shared body once rather than once per core. A
// region with no equivalent in its device stays inline, and equivalence is
// checked after per-core specialization. Calls are formed as for a core's call
// to a func with a body.

// Ops a core must keep in its own body: they name the core's locks, streams and
// cascade, which the backend resolves per tile.
static bool bindsToCore(Operation *op) {
  Dialect *dialect = op->getDialect();
  if (isa_and_present<AIE::AIEDialect, AIEX::AIEXDialect>(dialect))
    return true;
  // A func with a body keeps its own noalias proofs, which a call from a
  // shared func would void for every caller; leave such calls in the core.
  if (auto call = dyn_cast<func::CallOp>(op)) {
    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        call, call.getCalleeAttr());
    return callee && !callee.isExternal();
  }
  // A symbol other than a call's callee could name a per-core object.
  return llvm::any_of(op->getAttrs(), [](NamedAttribute attr) {
    return isa<SymbolRefAttr>(attr.getValue());
  });
}

static bool containsCoreBoundOp(Operation *op) {
  return op
      ->walk([](Operation *nested) {
        return bindsToCore(nested) ? WalkResult::interrupt()
                                   : WalkResult::advance();
      })
      .wasInterrupted();
}

// The largest region-holding ops of a core body that bind to nothing per-core.
static void collectShareCandidates(Region &region,
                                   SmallVectorImpl<Operation *> &out) {
  for (Block &block : region)
    for (Operation &op : block) {
      if (op.getNumRegions() == 0)
        continue;
      if (!containsCoreBoundOp(&op)) {
        out.push_back(&op);
        continue;
      }
      for (Region &nested : op.getRegions())
        collectShareCandidates(nested, out);
    }
}

struct ShareCandidate {
  Operation *op;
  // The func's arguments, as the region read them when it was outlined.
  SmallVector<Value> args;
  func::FuncOp func;
};

// The values `op` reads from outside itself, in first-use order. Constants go
// to `constants`, to be cloned into a func; the rest go to `args`. A widening
// cast (extf, extsi, extui) goes to `constants` too, its source in its place:
// lowerings look through it to the narrow type (a product of bf16 values in
// f32 is a bf16 multiply), and a func argument of the wide type would hide it.
static void collectCaptures(Operation *op, SmallVectorImpl<Value> &args,
                            SmallVectorImpl<Operation *> *constants = nullptr) {
  llvm::SetVector<Value> captured;
  for (Value operand : op->getOperands())
    captured.insert(operand);
  for (Region &region : op->getRegions()) {
    llvm::SetVector<Value> above;
    getUsedValuesDefinedAbove(region, region, above);
    captured.insert(above.begin(), above.end());
  }
  // (each value and each op once: a constant may be used both directly and
  // through a cast)
  llvm::SetVector<Value> argSet;
  llvm::SetVector<Operation *> cloned;
  auto capture = [&](Value v) {
    Operation *def = v.getDefiningOp();
    if (def && def->hasTrait<OpTrait::ConstantLike>())
      cloned.insert(def);
    else
      argSet.insert(v);
  };
  for (Value v : captured) {
    Operation *def = v.getDefiningOp();
    if (isa_and_present<arith::ExtFOp, arith::ExtSIOp, arith::ExtUIOp>(def)) {
      capture(def->getOperand(0));
      cloned.insert(def);
      continue;
    }
    capture(v);
  }
  args.append(argSet.begin(), argSet.end());
  if (constants)
    constants->append(cloned.begin(), cloned.end());
}

// A core calls a func through bare pointers, which carry no layout, offset or
// dynamic size; a memref crossing the call must be fully described by its type.
// A vector of rank above 1 crosses as an LLVM array, which the backend packs
// and unpacks lane by lane; it stays in the core, where it is flattened.
static bool crossesCall(Type t) {
  if (auto v = dyn_cast<VectorType>(t))
    return v.getRank() <= 1;
  auto m = dyn_cast<MemRefType>(t);
  return !m || (m.getLayout().isIdentity() && m.hasStaticShape());
}

// Builds `cand.func`, a private func computing `cand.op` from `cand.args`;
// returns false, building nothing, if a value cannot cross the call.
static bool outlineShareCandidate(ShareCandidate &cand, OpBuilder &builder,
                                  unsigned id) {
  Operation *op = cand.op;
  SmallVector<Operation *> constants;
  collectCaptures(op, cand.args, &constants);
  if (!llvm::all_of(ValueRange(cand.args).getTypes(), crossesCall) ||
      !llvm::all_of(op->getResultTypes(), crossesCall))
    return false;

  auto type = builder.getFunctionType(ValueRange(cand.args).getTypes(),
                                      op->getResultTypes());
  cand.func = func::FuncOp::create(
      builder, op->getLoc(), ("__air_core_compute_" + Twine(id)).str(), type);
  cand.func.setPrivate();
  Block *entry = cand.func.addEntryBlock();
  OpBuilder body = OpBuilder::atBlockEnd(entry);
  IRMapping mapping;
  for (auto [v, arg] : llvm::zip(cand.args, entry->getArguments()))
    mapping.map(v, arg);
  for (Operation *def : constants)
    body.clone(*def, mapping);
  Operation *clone = body.clone(*op, mapping);
  func::ReturnOp::create(body, op->getLoc(), clone->getResults());
  return true;
}

static bool sameComputation(func::FuncOp a, func::FuncOp b) {
  return a.getFunctionType() == b.getFunctionType() &&
         OperationEquivalence::isRegionEquivalentTo(
             &a.getBody(), &b.getBody(), OperationEquivalence::IgnoreLocations);
}

// Whether call operand `i` is a buffer no other operand of the call reaches.
// A root that is not a buffer (an scf.if result, a loop iter_arg) may be any.
static bool distinctBuffer(func::CallOp call, unsigned i) {
  Value root = air::resolveBufferRoot(call.getOperand(i));
  if (!root.getDefiningOp<AIE::BufferOp>())
    return false;
  for (auto [j, operand] : llvm::enumerate(call.getOperands())) {
    if (j == i || !isa<MemRefType>(operand.getType()))
      continue;
    Value other = air::resolveBufferRoot(operand);
    if (other == root || !other.getDefiningOp<AIE::BufferOp>())
      return false;
  }
  return true;
}

// A shared func is inlined back into each core, which then compiles as one
// function -- unless a core calls it more than once and its body is big
// enough, where one body serves every call, as a kernel object's would. A body
// with no loop and a few ops (a kernel call and its casts, under an scf.if)
// costs less than the argument setup and register saves of each call, so it
// is inlined however often a core calls it. Out of line the body no longer
// sees which buffers its arguments are, so an argument that is a buffer of its
// own at every call is noalias.
static void setInlining(func::FuncOp rep, ArrayRef<func::CallOp> calls) {
  MLIRContext *ctx = rep.getContext();
  llvm::SmallDenseMap<Operation *, int> perCore;
  bool repeated = false;
  for (func::CallOp call : calls)
    repeated |= ++perCore[call->getParentOfType<AIE::CoreOp>()] > 1;
  unsigned numOps = 0;
  bool hasLoop = false;
  rep.getBody().walk([&](Operation *op) {
    ++numOps;
    hasLoop |= isa<LoopLikeOpInterface>(op);
  });
  constexpr unsigned kMaxInlinedOps = 16;
  if (!repeated || (!hasLoop && numOps <= kMaxInlinedOps)) {
    rep->setAttr("llvm.always_inline", UnitAttr::get(ctx));
    return;
  }
  rep->setAttr("llvm.no_inline", UnitAttr::get(ctx));
  for (unsigned i = 0; i < rep.getNumArguments(); ++i)
    if (isa<MemRefType>(rep.getArgument(i).getType()) &&
        llvm::all_of(
            calls, [&](func::CallOp call) { return distinctBuffer(call, i); }))
      rep.setArgAttr(i, "llvm.noalias", UnitAttr::get(ctx));
}

static void shareInDevice(AIE::DeviceOp device, unsigned &shared) {
  SmallVector<ShareCandidate> cands;
  device.walk([&](AIE::CoreOp core) {
    SmallVector<Operation *> ops;
    collectShareCandidates(core.getBody(), ops);
    for (Operation *op : ops)
      cands.push_back({op, {}, {}});
  });
  if (cands.size() < 2)
    return;

  // At the end of the device, as air-to-aie places the funcs cores call.
  OpBuilder builder(device.getBody()->getTerminator());
  for (auto [i, cand] : llvm::enumerate(cands))
    if (!outlineShareCandidate(cand, builder, i))
      cand.op = nullptr;
  llvm::erase_if(cands, [](ShareCandidate &c) { return !c.op; });

  // Group by equivalence; the first member of a group is its representative.
  SmallVector<SmallVector<ShareCandidate *>> groups;
  for (ShareCandidate &cand : cands) {
    auto it = llvm::find_if(groups, [&](auto &group) {
      return sameComputation(group.front()->func, cand.func);
    });
    if (it == groups.end())
      groups.push_back({&cand});
    else
      it->push_back(&cand);
  }

  SymbolTable symbols(device);
  for (auto &group : groups) {
    if (group.size() < 2) {
      group.front()->func.erase();
      continue;
    }
    func::FuncOp rep = group.front()->func;
    symbols.remove(rep);
    rep.setSymName(("__air_core_compute_shared_" + Twine(shared++)).str());
    symbols.insert(rep);
    toDefaultMemorySpace(rep);
    rep->setAttr("llvm.linkage",
                 LLVM::LinkageAttr::get(rep.getContext(),
                                        LLVM::linkage::Linkage::Internal));
    // Calls inside now pass default-space memrefs to declarations that may
    // keep the memory space.
    rep.walk([&](func::CallOp nested) {
      if (auto callee = symbols.lookup<func::FuncOp>(nested.getCallee()))
        matchCallToCallee(nested, callee);
    });
    SmallVector<func::CallOp> calls;
    for (ShareCandidate *cand : group) {
      // Read from the IR again: an earlier call may have replaced a value the
      // region uses. The call keeps the region's result types until
      // matchCallToCallee casts them from the func's.
      SmallVector<Value> args;
      collectCaptures(cand->op, args);
      OpBuilder at(cand->op);
      auto call = func::CallOp::create(at, cand->op->getLoc(), rep.getSymName(),
                                       cand->op->getResultTypes(), args);
      cand->op->replaceAllUsesWith(call.getResults());
      cand->op->erase();
      if (cand->func != rep)
        cand->func.erase();
      calls.push_back(matchCallToCallee(call, rep));
    }
    setInlining(rep, calls);
  }
}

// Clones `orig`, a function the module defines and a core calls, into
// `device`, with every function and global it refers to: defined functions
// cloned the same way, external ones declared as for a direct call from the
// core, globals copied by `copyConstantGlobal`. The callee is kept a function
// of its own rather than inlined into the core, so that it is compiled
// separately from the code around the call.
static FailureOr<func::FuncOp>
cloneDefinedCallee(AIE::DeviceOp device, AIE::CoreOp core, func::FuncOp orig) {
  ModuleOp parentModule = device->getParentOfType<ModuleOp>();
  auto clone = [&](func::FuncOp f) -> FailureOr<func::FuncOp> {
    // Allocations become aie.buffer ops only directly under the core.
    if (f.walk([](memref::AllocOp) {
           return WalkResult::interrupt();
         }).wasInterrupted())
      return f.emitOpError("is called from a herd and allocates memory; "
                           "allocate the buffer in the herd and pass it in");
    auto copy = cast<func::FuncOp>(f->clone());
    copy.setPrivate();
    copy->setAttr("air.cloned_callee", UnitAttr::get(copy.getContext()));
    toDefaultMemorySpace(copy);
    device.insert(device.getBody()->getTerminator(), copy);
    return copy;
  };
  FailureOr<func::FuncOp> top = clone(orig);
  if (failed(top))
    return failure();
  // A function a cloned function calls gets that function's arguments, which
  // nothing here proves disjoint.
  auto dropNoAlias = [](func::FuncOp g) {
    for (unsigned i = 0; i < g.getNumArguments(); ++i)
      g.removeArgAttr(i, LLVM::LLVMDialect::getNoAliasAttrName());
  };
  SmallVector<func::FuncOp> work{*top};
  while (!work.empty()) {
    func::FuncOp f = work.pop_back_val();
    std::optional<SymbolTable::UseRange> uses =
        SymbolTable::getSymbolUses(&f.getBody());
    if (!uses)
      return f.emitOpError("has symbol uses that cannot be resolved");
    SmallVector<func::CallOp> calls;
    SmallVector<std::pair<StringAttr, StringAttr>> renames;
    for (const SymbolTable::SymbolUse &use : *uses) {
      StringRef name = use.getSymbolRef().getRootReference();
      if (auto global = parentModule.lookupSymbol<memref::GlobalOp>(name)) {
        FailureOr<memref::GlobalOp> copy =
            copyConstantGlobal(device, global, use.getUser());
        if (failed(copy))
          return failure();
        renames.push_back({global.getSymNameAttr(), copy->getSymNameAttr()});
        continue;
      }
      if (auto known = device.lookupSymbol<func::FuncOp>(name)) {
        if (known->hasAttr("air.cloned_callee"))
          dropNoAlias(known);
      } else if (auto callee = parentModule.lookupSymbol<func::FuncOp>(name)) {
        if (callee.isExternal()) {
          auto call = dyn_cast<func::CallOp>(use.getUser());
          declareExternalCallee(device, core, name,
                                call ? call.getCalleeType()
                                     : callee.getFunctionType());
        } else {
          FailureOr<func::FuncOp> copy = clone(callee);
          if (failed(copy))
            return failure();
          dropNoAlias(*copy);
          work.push_back(*copy);
        }
      }
      if (auto call = dyn_cast<func::CallOp>(use.getUser()))
        calls.push_back(call);
    }
    for (auto [from, to] : renames)
      if (failed(SymbolTable::replaceAllSymbolUses(from, to, &f.getBody())))
        return f.emitOpError("cannot rename its uses of ") << from;
    for (func::CallOp call : calls)
      if (auto callee = device.lookupSymbol<func::FuncOp>(call.getCallee()))
        matchCallToCallee(call, callee);
  }
  return *top;
}

void lowerAirExecuteIn(Region &region, const AIE::AIETargetModel &tm,
                       bool canonicalizeChannels);
void lowerScfAirTokensIn(Region &region);

// Marks, until lowerAirExecuteAndScfTokens, a core whose body came only from
// herd templates that outlineAIECores lowered already.
static constexpr llvm::StringLiteral kCoreBodyLowered = "air.core_body_lowered";

// What cloneL2AndL3MemcpysToDeviceOp folds over the device.
static FrozenRewritePatternSet coreCleanupPatterns(MLIRContext *ctx) {
  RewritePatternSet patterns(ctx);
  air::populateAIRunrollAIRChannelPutGetInScfParallelPatterns(patterns);
  return FrozenRewritePatternSet(std::move(patterns));
}

// The canonicalizations among coreCleanupPatterns.
static FrozenRewritePatternSet coreCanonicalizationPatterns(MLIRContext *ctx) {
  RewritePatternSet patterns(ctx);
  air::WaitAllOp::getCanonicalizationPatterns(patterns, ctx);
  air::ExecuteOp::getCanonicalizationPatterns(patterns, ctx);
  affine::AffineApplyOp::getCanonicalizationPatterns(patterns, ctx);
  return FrozenRewritePatternSet(std::move(patterns));
}

// Drops the mark outlineAIECores leaves for lowerAirExecuteAndScfTokens, for
// pipelines that stop before that clears it.
static void clearCoreBodyLoweredMarks(Operation *root) {
  root->walk([](AIE::CoreOp core) { core->removeAttr(kCoreBodyLowered); });
}

LogicalResult outlineAIECores(OpBuilder &builder, AIE::DeviceOp aie_device,
                              air::HerdOp h,
                              AIRToAIEConversionOptions &options) {
  builder.setInsertionPointToStart(aie_device.getBody());

  int64_t herd_size_x = h.getNumCols();
  int64_t herd_size_y = h.getNumRows();

  h.walk([&](air::ChannelEndInterface op) {
    if (!aie_device.lookupSymbol(op.getChanName())) {
      auto ch = air::getChannelDeclarationOfEnd(op);
      builder.clone(*ch.getOperation());
    }
  });

  // Use the offsets from options. For segment unroll, col_offset is already
  // set to 0 in iter_options by createAIEModulesAndOutlineCores.
  int64_t col_offset = options.col_offset;
  int64_t row_offset = options.row_offset;

  auto col_name = air::HerdOp::getColOffsetAttrName();
  auto row_name = air::HerdOp::getRowOffsetAttrName();
  auto ctx = h->getContext();
  if (auto co = h.getColOffset())
    col_offset = *co;
  else
    h->setAttr(col_name,
               IntegerAttr::get(IntegerType::get(ctx, 32), col_offset));
  if (auto ro = h.getRowOffset())
    row_offset = *ro;
  else
    h->setAttr(row_name,
               IntegerAttr::get(IntegerType::get(ctx, 32), row_offset));

  // What lowerAirExecute and lowerScfAirTokens do to a core body does not
  // depend on where the core is, so do it once, to a copy of the herd, and
  // clone that into every core. The copy sits in the device until then, so
  // that the channels its ops name resolve as they do from the cores.
  // A herd given an L1 buffer from outside keeps its body as it is: whether
  // that buffer is shared between cores is decided from the cores' accesses
  // to it before these lowerings run, and they can drop an access.
  air::HerdOp tmpl = h;
  // So does a herd given a counting token (D90): its acquires and releases
  // become locks once the shared buffer has a tile.
  bool takesL1Buffer = llvm::any_of(h.getKernelOperands(), [](Value v) {
    auto ty = dyn_cast<MemRefType>(v.getType());
    return (ty && air::isL1(ty)) || isa<air::TokenType>(v.getType());
  });
  if (!takesL1Buffer) {
    OpBuilder templateBuilder(aie_device.getBody()->getTerminator());
    tmpl = cast<air::HerdOp>(templateBuilder.clone(*h));
    // Unnamed, so that it holds no name in the device's symbol table while
    // names for the cores' globals are picked.
    tmpl->removeAttr(SymbolTable::getSymbolAttrName());
    // The channels' wrap-and-stride lists are left to the cores, where the
    // tile indices are constants.
    lowerAirExecuteIn(tmpl.getRegion(), aie_device.getTargetModel(),
                      /*canonicalizeChannels=*/false);
    lowerScfAirTokensIn(tmpl.getRegion());
    // The canonicalization cloneL2AndL3MemcpysToDeviceOp applies to the
    // device, done here once for every core. Unrolling scf.parallel waits for
    // the cores: its bounds may come from the herd's arguments.
    (void)applyPatternsGreedily(
        tmpl.getRegion(), coreCanonicalizationPatterns(ctx),
        GreedyRewriteConfig().setRegionSimplificationLevel(
            GreedySimplifyRegionLevel::Disabled));
  }
  llvm::scope_exit eraseTmpl([&] {
    if (tmpl != h)
      tmpl->erase();
  });

  for (auto y = 0; y < herd_size_y; y++) {
    for (auto x = 0; x < herd_size_x; x++) {
      auto hloc = h.getLoc();
      IRMapping remap;
      auto phys_x = x + col_offset;
      auto phys_y = y + row_offset;

      // Emit aie.logical_tile<CoreTile>(phys_x, phys_y) and resolve via
      // mlir-aie's SequentialPlacer (RFC #1567 Stage A milestone 4). For
      // this milestone we keep both coordinates fully constrained, so the
      // Compute tiles here are fully constrained to (phys_x, phys_y) by the
      // AIR herd; we can resolve directly to a physical aie.tile without any
      // placer involvement. (Memtiles and shim tiles take the LTO route — see
      // outlineAIEMemtiles and ShimDMAAllocator::allocNewDmaChannel — and let
      // the downstream `aie-place-tiles` pass pick rows/columns.)
      auto tile = air::getPhysTileOp(aie_device, phys_x, phys_y);

      Operation *t = tile.getOperation();
      while (isa_and_present<AIE::TileLike>(t->getNextNode()))
        t = t->getNextNode();
      builder.setInsertionPointAfter(t);

      // make the aie.core for the tile core
      auto herd_name =
          aie_device
              ->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName())
              .getValue()
              .str();
      auto core = tile.getCoreOp();
      if (!core) {
        core = AIE::CoreOp::create(builder, hloc, tile);
        // A core built only from lowered templates needs no device-wide
        // lowering of air.execute and scf tokens; see
        // lowerAirExecuteAndScfTokens.
        if (tmpl != h)
          core->setAttr(kCoreBodyLowered, builder.getUnitAttr());
        // Persist herd metadata as aie.core attributes so downstream code
        // doesn't need a tileToHerdMap to recover (RFC #1567 Stage C #3).
        // air.herd_local_id stores the per-cell (x, y) within the herd;
        // air.herd_size stores the herd's (x_size, y_size); air.herd_name
        // stores the herd's symbol name when available.
        core->setAttr("air.herd_local_id",
                      builder.getDenseI64ArrayAttr(
                          {static_cast<int64_t>(x), static_cast<int64_t>(y)}));
        core->setAttr("air.herd_size",
                      builder.getDenseI64ArrayAttr({herd_size_x, herd_size_y}));
        if (auto sym =
                h->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
          core->setAttr("air.herd_name", sym);
        if (auto a = h->getAttrOfType<StringAttr>("link_with"))
          core->setAttr("link_with", a);
      } else if (tmpl == h) {
        core->removeAttr(kCoreBodyLowered);
      }

      // Size every core this pass touches, not just the ones it creates: the
      // device default is smaller than the frames Peano now generates, so
      // leaving it absent overflows the stack into this core's buffers. A
      // size already on the core was chosen deliberately, so it wins; then
      // one the herd asks for (`stack_size`); then the option's.
      if (!core.getStackSizeAttr()) {
        if (auto s = h->getAttrOfType<IntegerAttr>("stack_size"))
          core.setStackSize(s.getInt());
        else
          core.setStackSize(options.stack_size);
      }

      // A herd in a loop -- of its segment, or around its launch in the host
      // function -- runs its body several times in one dispatch; so does one
      // in a launch of several iterations, its core looping (emit_while) over
      // them.
      auto severalIterations = [](air::LaunchOp launch) {
        return llvm::any_of(launch.getSizeOperands(), [](Value size) {
          auto n = getConstantIntValue(size);
          return !n || *n > 1;
        });
      };
      for (Operation *p = h->getParentOp(); p; p = p->getParentOp()) {
        auto launch = dyn_cast<air::LaunchOp>(p);
        if (isa<scf::ForOp, affine::AffineForOp, scf::WhileOp>(p) ||
            (launch && options.emit_while && severalIterations(launch))) {
          core->setAttr("air.reruns", builder.getUnitAttr());
          break;
        }
      }
      // A core looping over its body (emit_while) runs it again in the next
      // dispatch, on the DMA chains the first one left.
      if (options.emit_while)
        core->setAttr("air.loops", builder.getUnitAttr());

      // Collect IDs from all parent hierarchy ops (Launch, Segment, etc.).
      // These values become compile-time constants and don't need RTP slots.
      llvm::SmallDenseSet<Value> hierarchyIdSet;
      for (auto *parentOp = h->getParentOp(); parentOp;
           parentOp = parentOp->getParentOp()) {
        if (auto hierarchy =
                dyn_cast_if_present<air::HierarchyInterface>(parentOp)) {
          for (auto id : hierarchy.getIds())
            hierarchyIdSet.insert(id);
        }
      }

      int64_t rtp_buffer_size = 0; // size in i32s
      for (unsigned ki = 0, ke = h.getNumKernelOperands(); ki < ke; ki++) {
        BlockArgument karg = h.getKernelArgument(ki);
        Value koperand = h.getKernelOperand(ki);
        // Skip operands that come from parent hierarchy IDs (they become
        // compile-time constants, not runtime parameters)
        if (hierarchyIdSet.contains(koperand))
          continue;
        // each one gets 32-bits in the rtp buffer
        if (llvm::isa<IntegerType, IndexType, FloatType>(karg.getType()))
          rtp_buffer_size++;
      }
      AIE::BufferOp rtp_buffer = nullptr;
      if (rtp_buffer_size) {
        uint64_t buffer_id = 0;
        std::string rtp_name = "__air_herd_rtp";
        if (auto n = h->getAttrOfType<IntegerAttr>(air::attrs::HerdRtpIndex))
          rtp_name = "__air_herd_rtp" + std::to_string(n.getInt());
        rtp_buffer = allocateBufferOp(
            buffer_id, MemRefType::get({rtp_buffer_size}, builder.getI32Type()),
            tile, builder.getStringAttr(rtp_name), phys_x, phys_y);
        if (!options.emit_herd_lock) {
          h.emitWarning("Herd RTP buffer allocated but herd lock disabled");
          h.emitWarning("Enabling herd lock for RTP buffer synchronization");
          options.emit_herd_lock = true;
        }
      }

      Value herd_lock = nullptr;
      if (options.emit_herd_lock) {
        StringAttr name =
            builder.getStringAttr("__air_herd_lock_" + std::to_string(phys_x) +
                                  "_" + std::to_string(phys_y));
        // herd lock is always lock zero
        herd_lock =
            air::allocateLockOp(aie_device, tile, /*init=*/0, /*id=*/0, name);
      }

      // A core that reruns its herd reads a new arm (RTP words and a herd lock
      // credit) every run. The runtime sequence writes them without knowing
      // whether the core has read the previous ones, so a later run's arm can
      // overwrite an earlier one before any core reads it: a wrong operand, and
      // a lost credit -- set_lock sets the value, it does not add to it. The
      // core releases this lock once it has read its operands, and the
      // sequence waits for it before writing the next arm (see airrt-to-npu).
      // It starts released: nothing is unread before the first arm.
      Value herd_free_lock = nullptr;
      if (herd_lock && core->hasAttr("air.reruns") &&
          aie_device.getTargetModel().hasProperty(
              AIE::AIETargetModel::UsesSemaphoreLocks)) {
        std::string name = "__air_herd_free_" + std::to_string(phys_x) + "_" +
                           std::to_string(phys_y);
        auto lock = air::lookupBySymName<AIE::LockOp>(aie_device, name);
        if (!lock)
          lock = air::allocateLockOp(aie_device, tile, /*init=*/1, /*id=*/-1,
                                     builder.getStringAttr(name));
        herd_free_lock = lock;
      }

      // set insertion point for anything below created on behalf of the core
      builder.setInsertionPoint(core);

      // generate the aie.core body
      //
      OpBuilder core_builder(core);
      Block *core_bb = nullptr;
      Block *entry_bb = nullptr;
      // check if entry block already exists
      if (core.getBody().empty()) {
        core_bb = core_builder.createBlock(&core.getBody());
        entry_bb = core_builder.createBlock(core_bb);
        core_builder.setInsertionPointToEnd(entry_bb);
        cf::BranchOp::create(core_builder, hloc, core_bb);
        core_builder.setInsertionPointToEnd(core_bb);
      } else {
        // extending upon the existing bb chain
        for (auto &b : core.getBody().getBlocks())
          if (b.isEntryBlock())
            entry_bb = &b;
        Block *prev_bb_back = &core.getBody().back();
        auto prev_bb_branch =
            dyn_cast_if_present<cf::BranchOp>(prev_bb_back->getTerminator());
        auto prev_bb_end =
            dyn_cast_if_present<AIE::EndOp>(prev_bb_back->getTerminator());
        core_bb = core_builder.createBlock(&core.getBody());
        if (prev_bb_branch)
          prev_bb_branch.setDest(core_bb);
        else if (prev_bb_end) {
          core_builder.setInsertionPoint(prev_bb_end);
          cf::BranchOp::create(core_builder, hloc, core_bb);
          prev_bb_end->erase();
        }
        core_builder.setInsertionPointToEnd(core_bb);
      }

      // map the tile ids and herd size to constants
      SmallVector<Operation *> positionConsts;
      auto positionConst = [&](int64_t v) {
        auto c = arith::ConstantIndexOp::create(core_builder, hloc, v);
        positionConsts.push_back(c);
        return c;
      };
      remap.map(tmpl.getIds()[0], positionConst(x));
      remap.map(tmpl.getIds()[1], positionConst(y));
      remap.map(tmpl.getSize()[0], positionConst(herd_size_x));
      remap.map(tmpl.getSize()[1], positionConst(herd_size_y));

      // Map segment unroll IDs to constants if the herd is in an unrolled
      // segment. Handle dimension-by-dimension to support 1-D segments.
      if (auto seg = h->getParentOfType<air::SegmentOp>()) {
        auto segIds = seg.getIds();
        // Get unroll indices from device attributes
        int64_t unrollX = 0, unrollY = 0;
        if (auto attr =
                aie_device->getAttrOfType<IntegerAttr>("segment_unroll_x"))
          unrollX = attr.getInt();
        if (auto attr =
                aie_device->getAttrOfType<IntegerAttr>("segment_unroll_y"))
          unrollY = attr.getInt();

        // Map segment unroll IDs to constants, dimension by dimension
        if (segIds.size() >= 1)
          remap.map(segIds[0], positionConst(unrollX));
        if (segIds.size() >= 2)
          remap.map(segIds[1], positionConst(unrollY));
      }

      if (options.emit_herd_lock) {
        AIE::LockAction lockAction =
            aie_device.getTargetModel().hasProperty(
                AIE::AIETargetModel::UsesSemaphoreLocks)
                ? AIE::LockAction::AcquireGreaterEqual
                : AIE::LockAction::Acquire;
        int lockValue = aie_device.getTargetModel().hasProperty(
                            AIE::AIETargetModel::UsesSemaphoreLocks)
                            ? 1
                            : 0;
        AIE::UseLockOp::create(core_builder, core_builder.getUnknownLoc(),
                               herd_lock, lockAction, lockValue);
      }

      unsigned rtp_slot = 0;
      for (unsigned ki = 0, ke = h.getNumKernelOperands(); ki < ke; ki++) {
        BlockArgument karg = tmpl.getKernelArgument(ki);

        // If the kernel operand is already mapped (e.g., segment unroll ID),
        // use the mapped constant value instead of RTP load. This ensures that
        // segment unroll IDs passed as herd kernel arguments become
        // compile-time constants in the outlined cores.
        Value koperand = h.getKernelOperand(ki);
        if (remap.contains(koperand)) {
          remap.map(karg, remap.lookup(koperand));
          continue;
        }

        // Remap the kernel operands to the rtp buffer.
        // For each kernel operand of a supported type, load the data from the
        // rtp buffer and remap uses of the kernel operand to the loaded value.
        if (llvm::isa<IntegerType, IndexType, FloatType>(karg.getType())) {

          // A runtime operand is read from the scratchpad instead of the RTP
          // buffer, so that nothing downstream has to encode its value into a
          // static instruction stream. Both reads produce an i32 that the
          // conversion below treats identically.
          std::string paramName = getHerdParamName(h, rtp_slot);
          Value load;
          if (options.output_elf && !paramName.empty() &&
              isRuntimeHerdOperand(koperand)) {
            declareHerdScratchpadParameter(h, paramName,
                                           IntegerType::get(ctx, 32));
            load = AIEX::ReadScratchpadParameterOp::create(
                core_builder, hloc, IntegerType::get(ctx, 32),
                FlatSymbolRefAttr::get(ctx, paramName),
                /*buffer=*/nullptr);
            // AIR already gates the core on its herd lock, which the runtime
            // sequence releases only after the parameters are synced. Letting
            // --aie-lower-scratchpad-parameters add its own lock as well would
            // put two independent protocols on the same core.
            core->setAttr("emit_parameter_sync_preamble",
                          core_builder.getBoolAttr(false));
          } else {
            SmallVector<Value> offsets{
                arith::ConstantIndexOp::create(core_builder, hloc, rtp_slot)};
            load = memref::LoadOp::create(core_builder, hloc,
                                          IntegerType::get(ctx, 32), rtp_buffer,
                                          offsets);
          }

          // truncate, extend or bitcast the value to the correct type
          Value rtp = nullptr;
          llvm::TypeSwitch<Type>(karg.getType())
              .Case<IntegerType>([&](IntegerType ity) {
                unsigned int width = ity.getWidth();
                if (width < 32)
                  rtp = arith::TruncIOp::create(core_builder, hloc, ity, load);
                else if (width > 32)
                  rtp = arith::ExtUIOp::create(core_builder, hloc, ity, load);
                else
                  rtp = load;
              })
              .Case<IndexType>([&](IndexType ity) {
                rtp = arith::IndexCastOp::create(core_builder, hloc, ity, load);
              })
              .Case<FloatType>([&](FloatType fty) {
                if (fty.getWidth() == 32) {
                  rtp = arith::BitcastOp::create(core_builder, hloc, fty, load);
                } else if (fty.getWidth() == 16) {
                  auto ity = IntegerType::get(ctx, 16);
                  auto tr =
                      arith::TruncIOp::create(core_builder, hloc, ity, load);
                  rtp = arith::BitcastOp::create(core_builder, hloc, fty, tr);
                }
              });

          // remap the kernel operand
          if (rtp)
            remap.map(karg, rtp);
          else
            h.emitWarning("Unsupported runtime parameter int or float type");
          rtp_slot++;
        }

        // A counting token (D90) stays the token.alloc's until it becomes a
        // lock of the shared buffer's tile.
        if (isa<air::TokenType>(karg.getType())) {
          remap.map(karg, koperand);
          continue;
        }

        auto memrefTy = llvm::dyn_cast_if_present<MemRefType>(karg.getType());
        if (!memrefTy)
          continue;

        if (air::isL1(memrefTy)) {
          // fused herds sometimes have L1 memref allocation outside of herds.
          // mapping them back
          remap.map(karg, h.getKernelOperand(ki));
          continue;
        }

        std::string sym_name = createSymbolName(aie_device, "__air_herd_arg");
        memref::GlobalOp::create(builder, builder.getUnknownLoc(), sym_name,
                                 builder.getStringAttr("public"), memrefTy,
                                 nullptr, false, nullptr);

        auto m = memref::GetGlobalOp::create(
            core_builder, hloc, SmallVector<Type, 1>{karg.getType()}, sym_name);
        remap.map(karg, m);
      }

      // The operands are read: the next arm may overwrite them.
      if (herd_free_lock)
        AIE::UseLockOp::create(core_builder, hloc, herd_free_lock,
                               AIE::LockAction::Release, 1);

      Region &r = tmpl.getRegion();
      r.cloneInto(&core.getBody(), remap);

      Block *launch_bb = remap.lookup(&r.front());
      cf::BranchOp::create(core_builder, hloc, launch_bb);
      core_builder.setInsertionPoint(launch_bb->getTerminator());
      if (options.emit_herd_lock) {
        if (aie_device.getTargetModel().hasProperty(
                AIE::AIETargetModel::UsesSemaphoreLocks)) {
          // we could release something, but we don't have to a way to observe
          // it yet in NPU
        } else {
          AIE::UseLockOp::create(core_builder, core_builder.getUnknownLoc(),
                                 herd_lock, AIE::LockAction::Release, 0);
        }
      }

      // A core that reruns its herd's body has to loop even without
      // emit_while: ended, it would sit out every run after the first.
      if (options.emit_while || core->hasAttr("air.reruns")) {
        auto entry_bb_br =
            dyn_cast_if_present<cf::BranchOp>(entry_bb->getTerminator());
        cf::BranchOp::create(core_builder, hloc, entry_bb_br.getDest());
      } else
        AIE::EndOp::create(core_builder, hloc);

      // A constant global the herd reads becomes the core's own copy, read
      // in the herd's memory space as the herd's buffers are. Only the
      // herd's own blocks are walked: the operand reads above name device
      // globals.
      SmallVector<memref::GetGlobalOp> reads;
      for (Block &b : r)
        remap.lookup(&b)->walk(
            [&](memref::GetGlobalOp read) { reads.push_back(read); });
      ModuleOp parentModule = aie_device->getParentOfType<ModuleOp>();
      for (memref::GetGlobalOp read : reads) {
        auto global = parentModule
                          ? parentModule.lookupSymbol<memref::GlobalOp>(
                                read.getNameAttr())
                          : memref::GlobalOp();
        if (!global)
          return read.emitOpError("refers to ")
                 << read.getNameAttr() << ", which is not a module global";
        // An L1 global is a buffer of the core's, which configuration
        // initializes and the allocator places with the core's others.
        auto init =
            dyn_cast_if_present<ElementsAttr>(global.getInitialValueAttr());
        if (air::isL1(global.getType()) && global.getConstant() && init) {
          std::string base = global.getSymName().str() + "_" +
                             std::to_string(phys_x) + "_" +
                             std::to_string(phys_y);
          std::string name = base;
          AIE::BufferOp buffer;
          // buffers are named, but not symbols of the device
          auto named = [&](StringRef n) -> AIE::BufferOp {
            for (auto b : aie_device.getOps<AIE::BufferOp>())
              if (b.getSymName() == n)
                return b;
            return nullptr;
          };
          for (int i = 0;; ++i) {
            buffer = named(name);
            if (!buffer && !aie_device.lookupSymbol(name) &&
                !parentModule.lookupSymbol(name))
              break;
            // the copy an earlier herd on this core made
            if (buffer && buffer.getTile() == tile.getResult() &&
                buffer.getType() == global.getType() &&
                buffer.getInitialValueAttr() == init)
              break;
            buffer = nullptr;
            name = base + "_" + std::to_string(i);
          }
          if (!buffer) {
            uint64_t id = 0;
            buffer = allocateBufferOp(id, global.getType(), tile);
            buffer.setSymName(name);
            buffer.setInitialValueAttr(init);
          }
          read.replaceAllUsesWith(buffer.getResult());
          read.erase();
          continue;
        }
        FailureOr<memref::GlobalOp> copy =
            copyConstantGlobal(aie_device, global, read);
        if (failed(copy))
          return failure();
        OpBuilder b(read);
        Value value = memref::GetGlobalOp::create(
            b, read.getLoc(), copy->getType(), copy->getSymName());
        if (value.getType() != read.getType())
          value = memref::MemorySpaceCastOp::create(b, read.getLoc(),
                                                    read.getType(), value);
        read.replaceAllUsesWith(value);
        read.erase();
      }

      bool calleeFailed = false;
      core.walk([&](func::CallOp call) {
        auto fn = aie_device.lookupSymbol<func::FuncOp>(call.getCallee());
        if (fn && fn->hasAttr("air.cloned_callee"))
          narrowNoAlias(call, fn);
        if (!fn) {
          auto parentModule = aie_device->getParentOfType<ModuleOp>();
          auto origFn =
              parentModule
                  ? parentModule.lookupSymbol<func::FuncOp>(call.getCallee())
                  : func::FuncOp();
          if (origFn && !origFn.isExternal()) {
            FailureOr<func::FuncOp> cloned =
                cloneDefinedCallee(aie_device, core, origFn);
            if (failed(cloned)) {
              calleeFailed = true;
              return WalkResult::interrupt();
            }
            fn = *cloned;
            narrowNoAlias(call, fn);
          }
        }
        if (!fn)
          fn = declareExternalCallee(aie_device, core, call.getCallee(),
                                     call.getCalleeType());
        matchCallToCallee(call, fn);
        return WalkResult::advance();
      });
      if (calleeFailed)
        return failure();

      // erase air.herd_termintor ops
      launch_bb->walk([&](air::HerdTerminatorOp op) { op->erase(); });

      // The template was canonicalized already; fold what this core's
      // position reaches, and unroll the scf.parallel loops around channel
      // ops.
      if (tmpl != h) {
        SmallVector<Operation *> reached(positionConsts);
        for (Operation *c : positionConsts)
          for (Operation *user : c->getUsers())
            reached.push_back(user);
        core.walk([&](air::ChannelInterface chan) {
          if (chan->getParentOfType<scf::ParallelOp>())
            reached.push_back(chan);
        });
        (void)applyOpPatternsGreedily(reached, coreCleanupPatterns(ctx),
                                      GreedyRewriteConfig().setStrictness(
                                          GreedyRewriteStrictness::AnyOp));
      }
    }
  }
  return success();
}

// Get all tile ops representing memtiles from device op.
// Return all memtile-typed tile-defining ops in the device, as TileLike.
// Picks up both physical AIE::TileOp (post-aie-place-tiles) and unplaced
// AIE::LogicalTileOp emitted by outlineAIEMemtiles. Callers that need a
// physical TileOp must check the underlying op type before casting.
std::vector<AIE::TileLike> getMemtilesFromDeviceOp(AIE::DeviceOp d) {
  std::vector<AIE::TileLike> memtiles;
  for (auto t : d.getBody()->getOps<AIE::TileLike>())
    if (t.isMemTile())
      memtiles.push_back(t);
  return memtiles;
}

// Get segment unroll factors from air.segment's iteration space
// Returns {unrollX, unrollY} where X is dim 0 and Y is dim 1
// Note: AIE only supports column-wise device slicing, so unrollY should be 1.
// Returns failure if any dimension has a non-static size, since segment
// unrolling requires static sizes to determine the number of AIE devices
// at compile time.
FailureOr<std::pair<int64_t, int64_t>>
getSegmentUnrollFactors(air::SegmentOp seg) {
  int64_t factors[2] = {1, 1};
  auto sizes = seg.getSizeOperands();
  for (unsigned i = 0, e = std::min(seg.getNumDims(), 2u); i < e; ++i) {
    std::optional<int64_t> size = getConstantIntValue(sizes[i]);
    if (!size) {
      seg.emitOpError() << "segment unroll " << (i ? 'Y' : 'X')
                        << "-dimension size must be a static constant";
      return failure();
    }
    factors[i] = *size;
  }
  return std::make_pair(factors[0], factors[1]);
}

// Validate segment unroll factors for AIE lowering.
// AIE only supports column-wise device slicing, so Y-dimension unrolling
// (unrollY > 1) is not allowed.
LogicalResult validateSegmentUnrollFactors(air::SegmentOp seg) {
  auto unrollFactors = getSegmentUnrollFactors(seg);
  if (failed(unrollFactors))
    return failure();
  auto [unrollX, unrollY] = *unrollFactors;
  if (unrollY > 1) {
    return seg.emitOpError(
        "segment unroll Y-dimension (row-wise) is not supported. "
        "AIE only supports column-wise device slicing. "
        "Please set Y-dimension unroll factor to 1.");
  }
  return success();
}

// Map (original device, unroll factor) -> sub-device type for NPU1, NPU2 and
// NPU3. Returns the appropriate sub-device type based on column count
// division.
AIE::AIEDevice computeSubDeviceType(AIE::AIEDevice origDevice,
                                    int unrollFactor) {
  switch (origDevice) {
  // NPU1 family (4 columns)
  case AIE::AIEDevice::npu1:
    // npu1 has 4 columns
    switch (unrollFactor) {
    case 1:
      return AIE::AIEDevice::npu1;
    case 2:
      return AIE::AIEDevice::npu1_2col;
    case 4:
      return AIE::AIEDevice::npu1_1col;
    default:
      return origDevice;
    }
  case AIE::AIEDevice::npu1_3col:
    // npu1_3col has 3 columns
    switch (unrollFactor) {
    case 1:
      return AIE::AIEDevice::npu1_3col;
    case 3:
      return AIE::AIEDevice::npu1_1col;
    default:
      return origDevice;
    }
  case AIE::AIEDevice::npu1_2col:
    // npu1_2col has 2 columns
    switch (unrollFactor) {
    case 1:
      return AIE::AIEDevice::npu1_2col;
    case 2:
      return AIE::AIEDevice::npu1_1col;
    default:
      return origDevice;
    }
  // NPU3 family (3 columns). A factor that does not divide the columns leaves
  // the remaining column unused.
  case AIE::AIEDevice::npu3:
    switch (unrollFactor) {
    case 1:
      return AIE::AIEDevice::npu3;
    case 2:
    case 3:
      return AIE::AIEDevice::npu3_1col;
    default:
      return origDevice;
    }
  case AIE::AIEDevice::npu3_2col:
    switch (unrollFactor) {
    case 1:
      return AIE::AIEDevice::npu3_2col;
    case 2:
      return AIE::AIEDevice::npu3_1col;
    default:
      return origDevice;
    }
  // NPU2 family (8 columns)
  case AIE::AIEDevice::npu2:
    // npu2 has 8 columns
    switch (unrollFactor) {
    case 1:
      return AIE::AIEDevice::npu2;
    case 2:
      return AIE::AIEDevice::npu2_4col;
    case 4:
      return AIE::AIEDevice::npu2_2col;
    case 8:
      return AIE::AIEDevice::npu2_1col;
    default:
      return origDevice;
    }
  case AIE::AIEDevice::npu2_4col:
    // npu2_4col has 4 columns
    switch (unrollFactor) {
    case 1:
      return AIE::AIEDevice::npu2_4col;
    case 2:
      return AIE::AIEDevice::npu2_2col;
    case 4:
      return AIE::AIEDevice::npu2_1col;
    default:
      return origDevice;
    }
  case AIE::AIEDevice::npu2_2col:
    // npu2_2col has 2 columns
    switch (unrollFactor) {
    case 1:
      return AIE::AIEDevice::npu2_2col;
    case 2:
      return AIE::AIEDevice::npu2_1col;
    default:
      return origDevice;
    }
  default:
    return origDevice;
  }
}

LogicalResult outlineAIEMemtiles(OpBuilder &builder, AIE::DeviceOp aie_device,
                                 air::SegmentOp seg,
                                 AIRToAIEConversionOptions &options) {
  builder.setInsertionPointToStart(aie_device.getBody());

  int64_t seg_size_x = 1;
  if (auto num_cols = seg.getNumCols()) {
    seg_size_x = *num_cols;
  }

  // For segment unroll, divide by unroll factor since each sub-device gets
  // a portion of the segment's columns
  auto unrollFactors = getSegmentUnrollFactors(seg);
  if (succeeded(unrollFactors)) {
    auto [unrollX, unrollY] = *unrollFactors;
    if (unrollX > 1) {
      seg_size_x = llvm::divideCeilSigned(seg_size_x, unrollX);
    }
  }

  // Extend to the max herd column footprint inside the segment. When the
  // segment carries no explicit x_size (Python sugar like
  // `@segment(name="seg")` defaults to 1x1), it doesn't reflect the actual
  // physical column extent the herds will occupy. Memtile is column-bound
  // so we need one logical memtile per column the herds will land on, or
  // L2 buffers for distinct columns wrap-collide onto the same memtile
  // LTO and the placer fails (matvec_2tile_add 8-col reproduces this).
  // Falling back to herd footprint matches what an explicitly-sized
  // segment (e.g. matmul_i8 with x_size=8) already gets.
  int64_t herd_max_x = 0;
  seg.walk([&](air::HerdOp h) {
    int64_t x_loc = 0;
    if (auto loc = h->getAttrOfType<IntegerAttr>("x_loc"))
      x_loc = loc.getInt();
    int64_t x_size = 1;
    auto sizeOperands = h.getSizeOperands();
    if (!sizeOperands.empty()) {
      if (auto cst = sizeOperands[0].getDefiningOp<arith::ConstantIndexOp>())
        x_size = cst.value();
      else if (auto cst = sizeOperands[0].getDefiningOp<arith::ConstantOp>())
        if (auto intAttr = dyn_cast_if_present<IntegerAttr>(cst.getValue()))
          x_size = intAttr.getInt();
    }
    herd_max_x = std::max(herd_max_x, x_loc + x_size);
  });
  seg_size_x = std::max(seg_size_x, herd_max_x);

  seg.walk([&](air::ChannelInterface op) {
    if (!aie_device.lookupSymbol(op.getChanName())) {
      auto ch = air::getChannelDeclarationThroughSymbol(op);
      builder.clone(*ch.getOperation());
    }
  });

  // use the command line offsets unless the attribute is present
  int64_t col_offset = options.col_offset;

  // Emit each memtile as an unplaced aie.logical_tile<MemTile>(col, ?) and
  // leave it logical. The downstream `aie-place-tiles` pass picks the row
  // (and may merge multiple LTOs onto one physical memtile when DMA capacity
  // permits). The column is constrained because the segment owns that column.
  //
  // Skip columns that have no memtile in this device (e.g., out-of-range
  // columns due to a too-large segment x_size + col_offset). The placer is
  // strict on out-of-range hints, so we filter here.
  const auto &targetModel = aie_device.getTargetModel();
  auto colHasMemTile = [&](int col) {
    if (col < 0 || col >= targetModel.columns())
      return false;
    for (int row = 0; row < targetModel.rows(); row++)
      if (targetModel.isMemTile(col, row))
        return true;
    return false;
  };

  // Emit one unhinted memtile LTO per logical memtile slot the segment
  // needs; aie-place-tiles assigns the col. The merge-ltos=false pass
  // option (set by aircc) keeps each LTO on its own physical memtile.
  // A device shared by segments of the same name already has the memtiles
  // of the bodies outlined before this one.
  int64_t existing = llvm::count_if(
      aie_device.getOps<AIE::LogicalTileOp>(), [](AIE::LogicalTileOp t) {
        return t.getTileType() == AIE::AIETileType::MemTile;
      });
  SmallVector<AIE::LogicalTileOp> logicalMemTiles;
  for (auto x = 0; x < seg_size_x; x++) {
    auto phys_x = x + col_offset;
    if (!colHasMemTile(phys_x))
      continue;
    if (existing-- > 0)
      continue;
    logicalMemTiles.push_back(AIE::LogicalTileOp::create(
        builder, aie_device.getLoc(), AIE::AIETileType::MemTile,
        /*col=*/IntegerAttr(),
        /*row=*/IntegerAttr()));
  }

  // Anchor each emitted memtile with a tiny L2 buffer so it isn't folded
  // away before L2 allocation runs.
  auto memrefTy = MemRefType::get(SmallVector<int64_t>{1}, builder.getI8Type());
  static uint64_t BufferId = 0;
  for (auto tile : logicalMemTiles) {
    allocateBufferOp(BufferId, memrefTy, tile,
                     builder.getStringAttr("__L2_tmp"));
  }
  return success();
}

/// Collect all values that alias the given buffer through view-like operations.
/// This includes memref.subview, memref.collapse_shape, memref.expand_shape,
/// memref.reinterpret_cast, etc.
// Forward declaration (defined later): whether `op` executes within its
// enclosing aie.core given the constant tile-index guards. Used to ignore
// dead per-core branches (not yet folded) when analyzing shared L1 buffers.
static bool accessReachableInCore(Operation *op);

// The subscripts of a load or store that indexes a buffer directly; none for
// any other access, such as a call, which takes the buffer whole.
static std::optional<ValueRange> directSubscripts(Operation *access) {
  if (auto op = dyn_cast<memref::LoadOp>(access))
    return op.getIndices();
  if (auto op = dyn_cast<memref::StoreOp>(access))
    return op.getIndices();
  if (auto op = dyn_cast<vector::TransferReadOp>(access))
    return op.getIndices();
  if (auto op = dyn_cast<vector::TransferWriteOp>(access))
    return op.getIndices();
  if (auto op = dyn_cast<vector::LoadOp>(access))
    return op.getIndices();
  if (auto op = dyn_cast<vector::StoreOp>(access))
    return op.getIndices();
  if (auto op = dyn_cast<affine::AffineLoadOp>(access))
    return op.getMapOperands();
  if (auto op = dyn_cast<affine::AffineStoreOp>(access))
    return op.getMapOperands();
  return std::nullopt;
}

// Whether `iv` feeds any of `values`.
static bool dependsOnIv(ValueRange values, Value iv) {
  SmallVector<Value> worklist(values.begin(), values.end());
  llvm::SmallPtrSet<Value, 16> seen;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (v == iv)
      return true;
    if (!seen.insert(v).second)
      continue;
    Operation *def = v.getDefiningOp();
    if (def && !def->getNumRegions())
      llvm::append_range(worklist, def->getOperands());
  }
  return false;
}

/// A core's ops in walk order, the locks of other shared buffers and
/// constants (which may already be placed differently) aside.
static SmallVector<Operation *> bodyOps(Operation *core) {
  SmallVector<Operation *> ops;
  core->walk([&](Operation *o) {
    if (o != core && !isa<AIE::UseLockOp, arith::ConstantOp>(o))
      ops.push_back(o);
  });
  return ops;
}

/// Whether two cores' ops (`bodyOps`) are the same code: the same ops, each
/// in the same region and block of the same parent, and loops of the same
/// static trip counts, so that they pair one to one and their accesses come
/// at the same rates.
static bool alikeBodies(ArrayRef<Operation *> xs, ArrayRef<Operation *> ys) {
  if (xs.size() != ys.size())
    return false;
  // an op's index in its core's list, the core itself -1
  auto indices = [](ArrayRef<Operation *> ops) {
    DenseMap<Operation *, int> index;
    for (auto [i, op] : llvm::enumerate(ops))
      index[op] = i;
    return index;
  };
  DenseMap<Operation *, int> xi = indices(xs), yi = indices(ys);
  auto place = [](Operation *op, DenseMap<Operation *, int> &index) {
    Region *r = op->getParentRegion();
    return std::make_tuple(
        index.lookup_or(op->getParentOp(), -1), r->getRegionNumber(),
        std::distance(r->begin(), op->getBlock()->getIterator()));
  };
  for (auto [x, y] : llvm::zip_equal(xs, ys)) {
    if (x->getName() != y->getName() ||
        x->getNumRegions() != y->getNumRegions() ||
        place(x, xi) != place(y, yi))
      return false;
    if (auto fx = dyn_cast<scf::ForOp>(x))
      if (air::getStaticScfForTripCountAsInt(fx) !=
          air::getStaticScfForTripCountAsInt(cast<scf::ForOp>(y)))
        return false;
  }
  return true;
}

static std::optional<bool> evalConstBoolCond(Value cond);

/// Whether `to` waits, through tokens, for `from`'s token: through the ops
/// that wait for a token, and the loops and branches that carry or yield one.
static bool tokenReaches(Operation *from, Operation *to) {
  auto async = dyn_cast<air::AsyncOpInterface>(from);
  if (!async || !async.getAsyncToken())
    return false;
  SmallVector<Value> work{async.getAsyncToken()};
  llvm::DenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (user == to)
        return true;
      if (auto a = dyn_cast<air::AsyncOpInterface>(user)) {
        if (Value t = a.getAsyncToken())
          work.push_back(t);
      } else if (isa<scf::YieldOp>(user)) {
        Operation *parent = user->getParentOp();
        unsigned i = use.getOperandNumber();
        if (i < parent->getNumResults())
          work.push_back(parent->getResult(i));
        if (auto loop = dyn_cast<scf::ForOp>(parent))
          work.push_back(loop.getRegionIterArgs()[i]);
      } else if (auto loop = dyn_cast<scf::ForOp>(user)) {
        unsigned first = loop.getNumControlOperands();
        unsigned n = use.getOperandNumber();
        if (n >= first) {
          work.push_back(loop.getRegionIterArgs()[n - first]);
          work.push_back(loop.getResult(n - first));
        }
      }
    }
  }
  return false;
}

/// The fewest loop back edges (a loop body's yield into its next iteration's
/// iter_args) on a token path from `from` to `to`, or std::nullopt when `to`
/// does not wait for `from`. With loops, reachability alone does not order an
/// op between two others: it may be in another iteration. It is between them
/// when a path through it crosses no more back edges than the shortest path.
static std::optional<unsigned> tokenDistance(Operation *from, Operation *to) {
  auto async = dyn_cast<air::AsyncOpInterface>(from);
  if (!async || !async.getAsyncToken())
    return std::nullopt;
  std::deque<std::pair<Value, unsigned>> work{{async.getAsyncToken(), 0}};
  llvm::DenseMap<Value, unsigned> best;
  std::optional<unsigned> found;
  auto push = [&](Value v, unsigned d, bool backEdge) {
    if (backEdge)
      work.push_back({v, d + 1});
    else
      work.push_front({v, d});
  };
  while (!work.empty()) {
    auto [v, d] = work.front();
    work.pop_front();
    auto it = best.find(v);
    if (it != best.end() && it->second <= d)
      continue;
    best[v] = d;
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (user == to) {
        if (!found || d < *found)
          found = d;
        continue;
      }
      if (auto a = dyn_cast<air::AsyncOpInterface>(user)) {
        if (Value t = a.getAsyncToken())
          push(t, d, false);
      } else if (isa<scf::YieldOp>(user)) {
        Operation *parent = user->getParentOp();
        unsigned i = use.getOperandNumber();
        if (i < parent->getNumResults())
          push(parent->getResult(i), d, false);
        if (auto loop = dyn_cast<scf::ForOp>(parent))
          push(loop.getRegionIterArgs()[i], d, true);
      } else if (auto loop = dyn_cast<scf::ForOp>(user)) {
        unsigned first = loop.getNumControlOperands();
        unsigned n = use.getOperandNumber();
        if (n >= first) {
          push(loop.getRegionIterArgs()[n - first], d, false);
          push(loop.getResult(n - first), d, false);
        }
      }
    }
  }
  return found;
}

/// Whether `mid` is ordered between `from` and `to` in one execution: on a
/// token path from one to the other that crosses no more loop back edges than
/// the shortest (tokenDistance).
static bool tokenBetween(Operation *from, Operation *mid, Operation *to) {
  std::optional<unsigned> direct = tokenDistance(from, to);
  std::optional<unsigned> a = tokenDistance(from, mid);
  std::optional<unsigned> b = tokenDistance(mid, to);
  return direct && a && b && *a + *b == *direct;
}

/// The positions of a buffer an access may touch, as a closed interval of
/// its row-major positions; std::nullopt for any of them.
using PositionSpan = std::optional<std::pair<int64_t, int64_t>>;

/// A pattern of constant offsets, sizes and strides, the strides in elements
/// of the buffer (a channel's) or of the source's dimensions (`base`).
static PositionSpan patternSpan(ArrayRef<OpFoldResult> offsets,
                                ArrayRef<OpFoldResult> sizes,
                                ArrayRef<OpFoldResult> strides,
                                ArrayRef<int64_t> base) {
  if (offsets.empty())
    return std::nullopt;
  int64_t lo = 0, hi = 0;
  for (unsigned i = 0; i < offsets.size(); i++) {
    auto o = getConstantIntValue(offsets[i]);
    auto n = getConstantIntValue(sizes[i]);
    auto st = getConstantIntValue(strides[i]);
    if (!o || !n || !st || *n < 1)
      return std::nullopt;
    int64_t unit = base.empty() ? 1 : base[i];
    lo += base.empty() ? *o * *st : *o * unit;
    hi += (*n - 1) * *st * unit;
  }
  return std::make_pair(lo, lo + hi);
}

/// What an op in a core touches of a shared buffer (`aliases`): whether it
/// does, whether it may write, and the span of positions.
struct BufferAccess {
  Operation *op;
  bool writes;
  PositionSpan span;
};

static std::optional<BufferAccess>
bufferAccessOf(Operation *op, const llvm::SmallDenseSet<Value> &aliases,
               Value buffer) {
  auto rowMajor = [&]() {
    SmallVector<int64_t> strides;
    auto ty = cast<MemRefType>(buffer.getType());
    int64_t s = 1;
    for (int64_t d : llvm::reverse(ty.getShape())) {
      strides.insert(strides.begin(), s);
      s *= d;
    }
    return strides;
  };
  auto unite = [](PositionSpan a, PositionSpan b, bool first) -> PositionSpan {
    if (first)
      return b;
    if (!a || !b)
      return std::nullopt;
    return std::make_pair(std::min(a->first, b->first),
                          std::max(a->second, b->second));
  };
  if (auto chan = dyn_cast<air::ChannelInterface>(op)) {
    if (!aliases.contains(chan.getMemref()))
      return std::nullopt;
    PositionSpan span = std::nullopt;
    if (chan.getMemref() == buffer)
      span = patternSpan(chan.getMixedOffsets(), chan.getMixedSizes(),
                         chan.getMixedStrides(), {});
    return BufferAccess{op, isa<air::ChannelGetOp>(op), span};
  }
  if (!isa<air::ExecuteOp, air::DmaMemcpyNdOp>(op))
    return std::nullopt;
  // The buffer itself is all of it; a subview with constant offsets, sizes
  // and strides is its span, and so is a load or store whose indices have
  // constant bounds.
  auto indexSpan = [&](ValueRange indices) -> PositionSpan {
    SmallVector<int64_t> strides = rowMajor();
    if (indices.size() != strides.size())
      return std::nullopt;
    int64_t lo = 0, hi = 0;
    for (auto [i, idx] : llvm::enumerate(indices)) {
      FailureOr<int64_t> l = ValueBoundsConstraintSet::computeConstantBound(
          presburger::BoundType::LB, idx);
      ValueBoundsOptions closed;
      closed.closedUB = true;
      FailureOr<int64_t> u = ValueBoundsConstraintSet::computeConstantBound(
          presburger::BoundType::UB, idx, /*stopCondition=*/nullptr, closed);
      if (failed(l) || failed(u))
        return std::nullopt;
      lo += *l * strides[i];
      hi += *u * strides[i];
    }
    return std::make_pair(lo, hi);
  };
  bool any = false;
  PositionSpan span = std::nullopt;
  op->walk([&](Operation *inner) {
    if (auto ld = dyn_cast<memref::LoadOp>(inner))
      if (ld.getMemRef() == buffer) {
        span = unite(span, indexSpan(ld.getIndices()), !any);
        any = true;
        return;
      }
    if (auto st = dyn_cast<memref::StoreOp>(inner))
      if (st.getMemRef() == buffer) {
        span = unite(span, indexSpan(st.getIndices()), !any);
        any = true;
        return;
      }
    for (Value v : inner->getOperands()) {
      Value root = v;
      PositionSpan s = std::nullopt;
      if (auto sv = v.getDefiningOp<memref::SubViewOp>())
        if (sv.getSource() == buffer) {
          root = sv.getSource();
          s = patternSpan(sv.getMixedOffsets(), sv.getMixedSizes(),
                          sv.getMixedStrides(), rowMajor());
        }
      if (!aliases.contains(root) && root != buffer)
        continue;
      if (isa<memref::SubViewOp>(inner) && inner->getOperand(0) == v)
        continue; // the view itself touches nothing
      span = unite(span, s, !any);
      any = true;
    }
  });
  if (!any)
    return std::nullopt;
  return BufferAccess{op, true, span};
}

static bool spansMeet(PositionSpan a, PositionSpan b) {
  if (!a || !b)
    return true;
  return a->first <= b->second && b->first <= a->second;
}

/// The counting tokens (D90) bound to a shared L1 buffer: a lock each on the
/// buffer's tile, starting at the token's init; in every core, an acquire
/// becomes a lock acquire of its amount and a release a lock release, in
/// place (a core runs in program order). An async one's token becomes an
/// air.wait_all on its dependencies, which the core's token lowering drops.
static LogicalResult lowerCountingTokens(AIE::DeviceOp aie_device,
                                         AIE::BufferOp sharedBuffer,
                                         AIE::TileOp ownerTile,
                                         ArrayRef<air::TokenAllocOp> tokens) {
  bool semaphore = aie_device.getTargetModel().hasProperty(
      AIE::AIETargetModel::UsesSemaphoreLocks);
  if (!semaphore)
    return tokens.front()->emitOpError(
        "needs counting locks (AIE2 and later) for its acquires and releases");
  std::string bufName = sharedBuffer.getSymName().value_or("shared_l1").str();
  OpBuilder lockBuilder(ownerTile);
  llvm::DenseMap<Value, AIE::LockOp> lockOf;
  // A lock holds counts up to the target's maximum.
  int64_t maxCount = aie_device.getTargetModel().getMaxLockValue();
  for (auto constToken : tokens) {
    air::TokenAllocOp token = constToken;
    if (token.getInitAttr().getInt() > maxCount)
      return token->emitOpError("starts at ")
             << token.getInitAttr().getInt() << "; a lock of this device holds "
             << maxCount << " at most";
    for (Operation *user : token.getResult().getUsers())
      if (isa<air::TokenAcquireOp, air::TokenReleaseOp>(user)) {
        int64_t v =
            isa<air::TokenAcquireOp>(user)
                ? cast<air::TokenAcquireOp>(user).getAmountAttr().getInt()
                : cast<air::TokenReleaseOp>(user).getAmountAttr().getInt();
        if (v > maxCount)
          return user->emitOpError("moves ")
                 << v << "; a lock of this device holds " << maxCount
                 << " at most";
      }
  }
  for (auto [k, constToken] : llvm::enumerate(tokens)) {
    air::TokenAllocOp token = constToken;
    lockOf[token.getResult()] = air::allocateLockOp(
        aie_device, ownerTile, token.getInitAttr().getInt(), -1,
        lockBuilder.getStringAttr(bufName + "_token" + std::to_string(k)));
  }
  auto amountOf = [](Operation *op) {
    if (auto a = dyn_cast<air::TokenAcquireOp>(op))
      return a.getAmountAttr().getInt();
    return cast<air::TokenReleaseOp>(op).getAmountAttr().getInt();
  };
  auto tokenOf = [](Operation *op) {
    return op->getOperand(op->getNumOperands() - 1);
  };
  // The async acquire or release an op's token feeds, or an op waits for.
  auto replaceByWait = [](Operation *op) {
    auto async = cast<air::AsyncOpInterface>(op);
    if (Value t = async.getAsyncToken()) {
      OpBuilder b(op);
      auto wait = air::WaitAllOp::create(
          b, op->getLoc(), air::AsyncTokenType::get(op->getContext()),
          async.getAsyncDependencies());
      t.replaceAllUsesWith(wait.getAsyncToken());
    }
    op->erase();
  };
  // A put or get of the buffer between an acquire and a release is the tile
  // DMA's: its buffer descriptor takes and gives the locks, not the core.
  // The acquire's token feeds only the transfer, and the release waits only
  // for it. A put (the DMA reads) acquires what the writers release; a get
  // (the DMA writes) the other way round: as the producer/consumer pair
  // allocateSharedL1BufferLocks gives a DMA, whose counts are the
  // producer lock's init.
  llvm::SmallDenseSet<Value> aliases;
  air::collectBufferAliases(sharedBuffer.getResult(), aliases);
  // A cascade transfer is the core's own access, not its DMA's: its acquire
  // and release stay with the core.
  SmallVector<air::ChannelInterface> transfers;
  aie_device.walk([&](air::ChannelInterface chan) {
    if (!chan->getParentOfType<AIE::CoreOp>() ||
        !aliases.contains(chan.getMemref()))
      return;
    auto decl = air::getChannelDeclarationThroughSymbol(chan);
    if (decl && decl.getChannelType() == "npu_cascade")
      return;
    transfers.push_back(chan);
  });
  // Each core's accesses to the buffer, and its acquires and releases.
  SmallVector<BufferAccess> accesses;
  SmallVector<Operation *> coreTokenOps;
  aie_device.walk([&](Operation *op) {
    if (!op->getParentOfType<AIE::CoreOp>())
      return;
    if (isa<air::TokenAcquireOp, air::TokenReleaseOp>(op)) {
      if (lockOf.count(op->getOperand(op->getNumOperands() - 1)))
        coreTokenOps.push_back(op);
      return;
    }
    if (op->getParentOfType<air::ExecuteOp>())
      return;
    if (auto a = bufferAccessOf(op, aliases, sharedBuffer.getResult()))
      accesses.push_back(*a);
  });
  SmallVector<std::tuple<air::ChannelInterface, Operation *, Operation *>>
      toDma;
  for (air::ChannelInterface chan : transfers) {
    auto async = dyn_cast<air::AsyncOpInterface>(chan.getOperation());
    Operation *acq = nullptr, *rel = nullptr;
    if (async)
      for (Value d : async.getAsyncDependencies())
        if (auto a = d.getDefiningOp<air::TokenAcquireOp>())
          if (lockOf.count(tokenOf(a)))
            acq = a;
    if (async && async.getAsyncToken())
      for (Operation *user : async.getAsyncToken().getUsers())
        if (auto r = dyn_cast<air::TokenReleaseOp>(user))
          if (lockOf.count(tokenOf(r)))
            rel = r;
    if (!acq && !rel)
      continue;
    if (!acq || !rel || !acq->getResult(0).hasOneUse() ||
        cast<air::AsyncOpInterface>(rel).getAsyncDependencies().size() != 1)
      return chan->emitOpError(
          "transfers a buffer with counting tokens: it needs an acquire whose "
          "token only it waits for, and a release that waits only for it");
    bool isPut = isa<air::ChannelPutOp>(chan.getOperation());
    AIE::LockOp cons = isPut ? lockOf[tokenOf(acq)] : lockOf[tokenOf(rel)];
    AIE::LockOp prod = isPut ? lockOf[tokenOf(rel)] : lockOf[tokenOf(acq)];
    int64_t n = prod.getInit().value_or(0);
    if (amountOf(acq) != n || amountOf(rel) != n)
      return chan->emitOpError("transfers a buffer with counting tokens with "
                               "an acquire of ")
             << amountOf(acq) << " and a release of " << amountOf(rel)
             << "; its buffer descriptor takes and gives the initial count "
                "of the token the writers acquire, "
             << n;
    // The core no longer waits for the DMA, nor the DMA for the core: only
    // the locks order them. What the core does to the transfer's positions
    // before it must be released into the token the transfer acquires, or
    // into a token that feeds it, and what it does to them after it must
    // acquire the token it releases.
    //
    // A token feeds another when both start with no count and each release
    // of the other that a core runs follows, in its block, an acquire of the
    // same amount of it, with no other such release between: a relay through
    // another core, which takes what this core released and only then
    // releases, unit for unit, what the transfer acquires.
    llvm::SmallDenseSet<Value> fed{tokenOf(acq)};
    auto feeds = [&](Value from, Value to) {
      if (lockOf[from].getInit().value_or(0) != 0 ||
          lockOf[to].getInit().value_or(0) != 0)
        return false;
      auto runs = [&](Operation *op, Value token, bool acquire) {
        return op && isa<air::TokenAcquireOp, air::TokenReleaseOp>(op) &&
               tokenOf(op) == token &&
               isa<air::TokenAcquireOp>(op) == acquire &&
               accessReachableInCore(op);
      };
      bool any = false;
      for (Operation *r : coreTokenOps) {
        if (!runs(r, to, /*acquire=*/false))
          continue;
        any = true;
        Operation *a = r->getPrevNode();
        while (a && !runs(a, from, /*acquire=*/true) &&
               !runs(a, to, /*acquire=*/false))
          a = a->getPrevNode();
        if (!runs(a, from, /*acquire=*/true) || amountOf(a) != amountOf(r))
          return false;
      }
      return any;
    };
    for (bool grew = true; grew;) {
      grew = false;
      for (auto &entry : lockOf) {
        Value token = entry.first;
        if (!fed.contains(token) &&
            llvm::any_of(fed, [&](Value to) { return feeds(token, to); }))
          grew = fed.insert(token).second;
      }
    }
    auto t =
        bufferAccessOf(chan.getOperation(), aliases, sharedBuffer.getResult());
    // A transfer or an access in a per-core branch its core does not take
    // (another core's role, not yet folded) never runs there.
    bool live = accessReachableInCore(chan.getOperation());
    for (const BufferAccess &other : accesses) {
      if (!live || other.op == chan.getOperation() ||
          !(other.writes || t->writes) || !spansMeet(other.span, t->span) ||
          !accessReachableInCore(other.op))
        continue;
      if (tokenReaches(other.op, chan.getOperation()) &&
          !llvm::any_of(coreTokenOps, [&](Operation *op) {
            return op != rel && fed.contains(tokenOf(op)) &&
                   isa<air::TokenReleaseOp>(op) &&
                   tokenBetween(other.op, op, chan.getOperation());
          })) {
        InFlightDiagnostic d = chan->emitOpError(
            "becomes a DMA transfer of a buffer with counting tokens, which "
            "waits for the token it acquires only: an access of the same "
            "positions before it must be released into that token, or into "
            "one that feeds it");
        d.attachNote(other.op->getLoc()) << "this access";
        return d;
      }
      if ((tokenReaches(chan.getOperation(), other.op) ||
           tokenReaches(rel, other.op)) &&
          !llvm::any_of(coreTokenOps, [&](Operation *op) {
            // The re-acquire comes after the transfer (or its release) and
            // before this access, in the same execution.
            return op != acq && tokenOf(op) == tokenOf(rel) &&
                   isa<air::TokenAcquireOp>(op) &&
                   (tokenBetween(chan.getOperation(), op, other.op) ||
                    tokenBetween(rel, op, other.op));
          })) {
        InFlightDiagnostic d = chan->emitOpError(
            "becomes a DMA transfer of a buffer with counting tokens, which "
            "the core does not wait for: an access of the same positions "
            "after it must acquire the token it releases");
        d.attachNote(other.op->getLoc()) << "this access";
        return d;
      }
    }
    toDma.push_back({chan, acq, rel});
    chan->setAttr("air.shared_prod_lock",
                  FlatSymbolRefAttr::get(prod.getSymNameAttr()));
    chan->setAttr("air.shared_cons_lock",
                  FlatSymbolRefAttr::get(cons.getSymNameAttr()));
  }
  for (auto [chan, acq, rel] : toDma) {
    replaceByWait(acq);
    replaceByWait(rel);
  }
  for (auto constToken : tokens) {
    air::TokenAllocOp token = constToken;
    AIE::LockOp lock = lockOf[token.getResult()];
    SmallVector<Operation *> uses;
    aie_device.walk([&](Operation *op) {
      if (!isa<air::TokenAcquireOp, air::TokenReleaseOp>(op))
        return;
      if (op->getParentOfType<AIE::CoreOp>() &&
          op->getOperand(op->getNumOperands() - 1) == token.getResult())
        uses.push_back(op);
    });
    for (Operation *op : uses) {
      OpBuilder b(op);
      bool acquire = isa<air::TokenAcquireOp>(op);
      int64_t amount = amountOf(op);
      AIE::UseLockOp::create(b, op->getLoc(), lock,
                             acquire ? AIE::LockAction::AcquireGreaterEqual
                                     : AIE::LockAction::Release,
                             amount);
      replaceByWait(op);
    }
  }
  return success();
}

/// Allocate producer/consumer locks for shared L1 buffer synchronization.
/// This enables safe inter-core communication via shared L1 memory.
///
/// The function:
/// 1. Pre-analyzes buffer access patterns across ALL participating cores
/// 2. Determines if producer/consumer protocol is needed or if mutex suffices
/// 3. Allocates appropriate locks and inserts lock pairs around operations
///
/// Access pattern handling:
/// - Both readers and writers exist: Use producer/consumer lock protocol
/// - Only writers exist (write-only): Use mutex-style lock (same lock for
/// acq/rel)
/// - Only readers exist (read-only): Use mutex-style lock (same lock for
/// acq/rel)
/// - Neither exists: Skip lock insertion entirely
///
/// This prevents deadlocks that occur when the producer/consumer protocol is
/// used on buffers that only have reads OR only have writes (locks never
/// get replenished without the complementary operation).
///
/// \param aie_device The surrounding AIE device operation
/// \param sharedBuffer The shared L1 buffer allocated on the owner tile
/// \param ownerTile The tile that owns the shared buffer
/// \param coreOps Set of cores that use the shared buffer
/// \param alloc The AIR allocation of the buffer, for diagnostics
static LogicalResult allocateSharedL1BufferLocks(
    AIE::DeviceOp aie_device, AIE::BufferOp sharedBuffer, AIE::TileOp ownerTile,
    const llvm::SmallSet<AIE::CoreOp, 2> &coreOps, Operation *alloc) {

  const auto &targetModel = aie_device.getTargetModel();
  bool usesSemaphoreLocks =
      targetModel.hasProperty(AIE::AIETargetModel::UsesSemaphoreLocks);

  std::string bufName = sharedBuffer.getSymName().value_or("shared_l1").str();

  // A put or a get in a core's body is its tile's DMA, not the core; the DMA
  // accessors are collected on their own below.
  auto isCoreAccess = [](Operation *op) {
    return !isa<air::ChannelInterface>(op) && accessReachableInCore(op);
  };

  // ========================================================================
  // PRE-ANALYSIS: Determine buffer access patterns across ALL participating
  // cores to detect write-only or read-only scenarios that would deadlock
  // with the standard producer/consumer protocol.
  // ========================================================================
  bool hasAnyProducer = false; // Any write to buffer across all cores
  bool hasAnyConsumer = false; // Any read from buffer across all cores

  // Collect all aliases of the shared buffer
  llvm::SmallDenseSet<Value> bufferAliases;
  air::collectBufferAliases(sharedBuffer->getResult(0), bufferAliases);

  for (auto coreOp : coreOps) {
    coreOp.walk([&](Operation *op) {
      // Ignore accesses in dead per-core branches (not yet folded).
      if (!isCoreAccess(op))
        return;
      air::getOpAccess(op, bufferAliases, hasAnyConsumer, hasAnyProducer);
    });
  }

  // Count how many cores are producers (write to the shared buffer), and how
  // many of them also read it.
  int numProducerCores = 0, numReadWriteCores = 0;
  AIE::CoreOp writerCore = nullptr;
  for (auto coreOp : coreOps) {
    bool coreIsProducer = false, coreIsConsumer = false;
    coreOp.walk([&](Operation *op) {
      if (!isCoreAccess(op))
        return;
      air::getOpAccess(op, bufferAliases, coreIsConsumer, coreIsProducer);
    });
    if (coreIsProducer) {
      numProducerCores++;
      writerCore = coreOp;
    }
    if (coreIsProducer && coreIsConsumer)
      numReadWriteCores++;
  }

  // ========================================================================
  // 3-WAY DETECTION: collect the DMA accessors of the shared buffer. An
  // air.channel.put whose source aliases the buffer becomes an MM2S BD that
  // READS the buffer out (DMA reader); an air.channel.get whose dest aliases
  // the buffer becomes an S2MM BD that WRITES it (DMA writer). These are the
  // "third participant" the core-only analysis above misses: with N writer
  // cores + 1 DMA reader on one buffer, the DMA is the
  // effective consumer. (At outline time the put/get still lives in the core
  // body; it is hoisted to mem_X_Y later by lowerAIRMemcpyOp.) We keep the ops
  // themselves so the shared prod/cons identity can be stamped onto the op that
  // becomes the DMA BD (see the 3-way carrier stash below).
  SmallVector<Operation *> dmaAccessOps;
  bool hasDmaReader = false;
  bool hasDmaWriter = false;
  for (auto coreOp : coreOps) {
    coreOp.walk([&](Operation *op) {
      bool isPut = isa<air::ChannelPutOp>(op);
      bool isGet = isa<air::ChannelGetOp>(op);
      if (!isPut && !isGet)
        return;
      for (Value operand : op->getOperands())
        if (bufferAliases.contains(operand)) {
          dmaAccessOps.push_back(op);
          hasDmaReader |= isPut;
          hasDmaWriter |= isGet;
          break;
        }
    });
  }

  // The buffer's only writer may read it as it pleases: no other core or DMA
  // writes it, and its next write waits on the producer lock until the
  // readers have taken the last one. Its reads take no locks; the locks order
  // its writes against the other cores' reads.
  bool ownerReads =
      numProducerCores == 1 && numReadWriteCores == 1 && !hasDmaWriter;
  if (ownerReads)
    numReadWriteCores = 0;
  else
    writerCore = nullptr;

  // 3-way share: the cores access the buffer ONE-SIDED (write-only or
  // read-only) AND a DMA participant supplies the missing side. This is the
  // shared-L1 pattern (N writer cores + 1 DMA reader). It UPGRADES the
  // would-be Mutex case to producer/consumer; it must NOT change the Skip
  // case (a buffer touched only by a DMA and never by core compute keeps its
  // locks from getLockForDMA as before). Requires AIE2 semaphore locks: the
  // DMA-side reuse in getLockForDMA / generateDmaBd is UsesSemaphoreLocks-
  // gated, so on AIE1 the DMA cannot share the prod/cons pair.
  bool coreOneSidedProducer = hasAnyProducer && !hasAnyConsumer;
  bool coreOneSidedConsumer = hasAnyConsumer && !hasAnyProducer;
  bool isThreeWay =
      usesSemaphoreLocks && ((coreOneSidedProducer && hasDmaReader) ||
                             (coreOneSidedConsumer && hasDmaWriter));

  // ========================================================================
  // DECISION: Determine lock strategy based on access patterns
  // ========================================================================
  enum class LockStrategy {
    Skip,  // No synchronization needed (no accesses)
    Mutex, // Single lock for mutual exclusion (write-only or read-only)
    ProducerConsumer // Standard producer/consumer protocol (mixed read/write)
  };

  LockStrategy strategy;
  if (!hasAnyProducer && !hasAnyConsumer) {
    // No CORE operations access the buffer - skip lock insertion entirely.
    // (A buffer touched only by DMA gets its locks from getLockForDMA.)
    strategy = LockStrategy::Skip;
    LLVM_DEBUG(llvm::dbgs()
               << "AIRToAIE: Skipping locks for shared L1 buffer " << bufName
               << " - no read/write operations detected\n");
  } else if ((hasAnyProducer && hasAnyConsumer) || isThreeWay) {
    // Both readers and writers exist - use producer/consumer protocol. This
    // covers the classic core-reader/core-writer case AND the 3-way case
    // (one-sided cores + DMA other side), where the DMA participant is the
    // counterpart that releases the lock and prevents the write-only deadlock
    // the mutex path guards against.
    strategy = LockStrategy::ProducerConsumer;
    LLVM_DEBUG(
        llvm::dbgs()
        << "AIRToAIE: Using producer/consumer locks for shared L1 buffer "
        << bufName << " - both readers and writers detected"
        << (isThreeWay ? " (3-way: includes DMA participant)" : "") << "\n");
  } else {
    // Only writers OR only readers AND no DMA counterpart - use mutex to
    // prevent deadlock
    strategy = LockStrategy::Mutex;
    // Emit warning about potential deadlock pattern that was avoided
    sharedBuffer->emitWarning()
        << "shared L1 buffer has "
        << (hasAnyProducer ? "write-only" : "read-only")
        << " access pattern; using mutex lock to avoid producer/consumer "
           "deadlock";
    LLVM_DEBUG(llvm::dbgs()
               << "AIRToAIE: Using mutex lock for shared L1 buffer " << bufName
               << " - " << (hasAnyProducer ? "write-only" : "read-only")
               << " access pattern detected (avoids deadlock)\n");
  }

  if (strategy == LockStrategy::Skip)
    return success();

  // A core that both writes and reads the buffer acquires the consumer lock
  // once per producer core before its accesses, but each producer releases
  // it once only after its own accesses, so that core waits forever. (A DMA
  // writer is not wired to these locks when a core both reads and writes.)
  if (strategy == LockStrategy::ProducerConsumer && numReadWriteCores > 0)
    return alloc->emitOpError()
           << "a core both writes and reads this shared L1 buffer, which "
              "the producer/consumer locks cannot order without deadlocking. "
              "Exchange the data through channels instead.";

  // ========================================================================
  // LOCK ALLOCATION: Allocate locks based on chosen strategy
  // ========================================================================
  AIE::LockOp prodLock = nullptr;
  AIE::LockOp consLock = nullptr;
  AIE::LockOp mutexLock = nullptr;

  OpBuilder lockBuilder(ownerTile);

  if (strategy == LockStrategy::ProducerConsumer) {
    // Producer/consumer: init prod lock to number of producers so all can
    // write concurrently before consumer reads.
    int prodLockInit = std::max(numProducerCores, 1);
    int consLockInit = 0;

    prodLock =
        air::allocateLockOp(aie_device, ownerTile, prodLockInit, -1,
                            lockBuilder.getStringAttr(bufName + "_prod_lock"));
    consLock =
        air::allocateLockOp(aie_device, ownerTile, consLockInit, -1,
                            lockBuilder.getStringAttr(bufName + "_cons_lock"));

    LLVM_DEBUG(llvm::dbgs()
               << "AIRToAIE: Allocated producer/consumer locks for " << bufName
               << " - prod_lock(init=" << prodLockInit
               << "), cons_lock(init=" << consLockInit << ")\n");

    // 3-way carrier stash: when a DMA participant accesses this shared
    // buffer, the DMA BD's locks are allocated much later (getLockForDMA,
    // after lowerAIRMemcpyOp), in a phase that has no view of these
    // prod/cons locks. Stamp the lock symbol-refs onto the channel put/get
    // op that becomes the DMA BD (the op both phases touch), so getLockForDMA
    // reads them off the op it is already processing and reuses the SAME pair
    // (instead of allocating a private channel-put pair, which would break the
    // 3-way share with no error). The per-side token count N is the prod
    // lock's init; the DMA side reads it back via LockOp::getInit(), so no
    // separate count attribute is carried.
    if (isThreeWay) {
      auto *ctx = aie_device.getContext();
      auto prodRef = FlatSymbolRefAttr::get(ctx, prodLock.getSymName().value());
      auto consRef = FlatSymbolRefAttr::get(ctx, consLock.getSymName().value());
      for (auto *op : dmaAccessOps) {
        op->setAttr("air.shared_prod_lock", prodRef);
        op->setAttr("air.shared_cons_lock", consRef);
      }
    }
  } else {
    // Mutex: allocate single lock initialized to 1 (available)
    mutexLock =
        air::allocateLockOp(aie_device, ownerTile, /*init=*/1, -1,
                            lockBuilder.getStringAttr(bufName + "_mutex_lock"));

    LLVM_DEBUG(llvm::dbgs() << "AIRToAIE: Allocated mutex lock for " << bufName
                            << " - mutex_lock(init=1)\n");
  }

  AIE::LockAction acqAction = usesSemaphoreLocks
                                  ? AIE::LockAction::AcquireGreaterEqual
                                  : AIE::LockAction::Acquire;

  // ========================================================================
  // LOCK INSERTION: Insert lock pairs around buffer-accessing operations.
  // For inline MLIR kernels (memref.load/store in loops), locks are placed
  // at the outermost loop scope that contains ALL accesses, not per-op.
  //
  // Cross-core scope normalization: pre-fix, per-core lock scope was
  // chosen independently. When producer and consumer cores accessed the
  // buffer at different nesting depths (e.g. one inside an inner scf.for,
  // the other at core-body level), the cadence of acquire/release
  // mismatched (N-per-iter on one side, 1-per-iter on the other) →
  // permanent stall after the first iteration. Two passes now:
  //   (1) compute per-core (accessingOps, lockScope, roles)
  //   (2) detect asymmetric scope (any NULL while any non-NULL); if so,
  //       HOIST ALL cores to core-body level by wrapping the closest
  //       ancestor of each accessing op that's a direct child of the
  //       core op (== the core-body-level "statement"). This produces
  //       1 acquire/release per AIE-core iteration regardless of inner
  //       scf.for nesting and is the minimum shared-L1 invariant.
  //   (3) emit per-core locks using the chosen scope.
  // ========================================================================
  struct PerCoreLockInfo {
    AIE::CoreOp coreOp;
    SmallVector<Operation *> accessingOps;
    bool coreIsProducer;
    bool coreIsConsumer;
    Operation *lockScope;
  };
  SmallVector<PerCoreLockInfo> coreInfos;

  for (auto coreOp : coreOps) {
    PerCoreLockInfo info;
    info.coreOp = coreOp;
    info.coreIsProducer = false;
    info.coreIsConsumer = false;
    info.lockScope = nullptr;

    coreOp.walk([&](Operation *op) {
      if (!isCoreAccess(op))
        return;
      bool isProducer = false;
      bool isConsumer = false;
      bool accessesBuffer =
          air::getOpAccess(op, bufferAliases, isConsumer, isProducer);

      // the only writer's reads are its own business (see ownerReads): an
      // access of its that also writes is a write only
      if (coreOp == writerCore) {
        isConsumer = false;
        accessesBuffer = isProducer;
      }
      if (accessesBuffer) {
        info.accessingOps.push_back(op);
        if (isProducer)
          info.coreIsProducer = true;
        if (isConsumer)
          info.coreIsConsumer = true;
      }
    });

    if (info.accessingOps.empty()) {
      coreInfos.push_back(info);
      continue;
    }

    // Find the OUTERMOST scf.for that contains ALL accessing ops
    Operation *candidate = info.accessingOps[0]->getParentOp();
    while (candidate && candidate != coreOp.getOperation()) {
      if (isa<scf::ForOp>(candidate)) {
        bool containsAll = true;
        for (auto *other : info.accessingOps) {
          if (!candidate->isProperAncestor(other)) {
            containsAll = false;
            break;
          }
        }
        if (containsAll)
          info.lockScope = candidate;
      }
      candidate = candidate->getParentOp();
    }

    // A loop whose induction variable subscripts the buffer walks through it:
    // its iterations together make one production or consumption, not one
    // each. The outermost such loop is the access, and the lock scope is the
    // loop around it, if any. Only when every access is a direct load or
    // store, and no DMA shares the locks: a call and a DMA transfer each still
    // hand the buffer over once per iteration.
    Operation *walk = nullptr;
    bool allDirect = llvm::all_of(info.accessingOps, [](Operation *a) {
      return directSubscripts(a).has_value();
    });
    for (Operation *p = info.accessingOps[0]->getParentOp();
         allDirect && !isThreeWay && p && p != coreOp.getOperation();
         p = p->getParentOp()) {
      auto forOp = dyn_cast<scf::ForOp>(p);
      if (!forOp || !llvm::all_of(info.accessingOps, [&](Operation *a) {
            return forOp->isProperAncestor(a);
          }))
        continue;
      if (llvm::any_of(info.accessingOps, [&](Operation *a) {
            return dependsOnIv(*directSubscripts(a), forOp.getInductionVar());
          }))
        walk = forOp;
    }
    if (walk) {
      info.accessingOps.assign({walk});
      info.lockScope = nullptr;
      for (Operation *p = walk->getParentOp(); p && p != coreOp.getOperation();
           p = p->getParentOp())
        if (isa<scf::ForOp>(p))
          info.lockScope = p;
    }
    coreInfos.push_back(info);
  }

  // Cores that run one kernel (bodies alike, op by op), as a herd's cores or
  // the herds of one kernel do, take the buffer in the same loop: the
  // innermost loop around every core's accesses, all of them placed in each
  // core's body by position. A core's own accesses may lie deeper (filling
  // the buffer under a loop the run-time may skip, reading it per row group)
  // than where its peer's are; by its own accesses alone, the cores would
  // hand the buffer over at different rates.
  SmallVector<PerCoreLockInfo *> users;
  for (auto &info : coreInfos)
    if (!info.accessingOps.empty())
      users.push_back(&info);
  SmallVector<SmallVector<Operation *>> ops;
  for (auto *u : users)
    ops.push_back(bodyOps(u->coreOp));
  bool alike = users.size() > 1 && llvm::all_of(ops, [&](auto &o) {
                 return alikeBodies(ops.front(), o);
               });
  {
    // the innermost op around every access, as the first core's op
    Operation *common = nullptr;
    for (auto [u, o] : llvm::zip_equal(users, ops)) {
      for (Operation *a : u->accessingOps) {
        auto *it = llvm::find(o, a);
        if (!alike || it == o.end()) {
          alike = false;
          break;
        }
        Operation *a0 = ops.front()[it - o.begin()];
        if (!common)
          common = a0;
        while (!common->isAncestor(a0))
          common = common->getParentOp();
      }
    }
    if (alike) {
      Operation *core0 = users.front()->coreOp;
      auto *pos = llvm::find(ops.front(), common);
      for (auto [u, o] : llvm::zip_equal(users, ops)) {
        Operation *at = common == core0 ? u->coreOp.getOperation()
                                        : o[pos - ops.front().begin()];
        // (an access itself is no scope; the loops around it are)
        if (llvm::is_contained(u->accessingOps, at))
          at = at->getParentOp();
        // (the innermost loop around it; the core has none around it)
        u->lockScope =
            isa<scf::ForOp>(at) ? at : at->getParentOfType<scf::ForOp>();
      }
    }
  }

  // Detect cross-core scope asymmetry that needs hoisting to core-body level.
  //
  // The genuine hazard is a core that accesses the buffer ONLY at core-body
  // level (no enclosing scf.for at all) paired with a core that accesses it
  // INSIDE a loop: the core-body-level participant cycles the shared lock once
  // per AIE-core iter while the loop-nested participant cycles it once per loop
  // iteration -> cadence mismatch / deadlock. Hoisting the loop-nested locks
  // out to core-body level makes both cycle once per AIE-core iter. This is
  // only correct when the core-body-level participant produces/consumes the
  // buffer ONCE (e.g. a whole-buffer write read N times); hoisting is what the
  // shared_l1_asymmetric_scope regression needs.
  //
  // It must NOT trigger when EVERY participant is loop-nested but merely lacks
  // a single common enclosing loop (e.g. a producer that writes the buffer in
  // a prologue AND inside its loop -> lockScope==null despite being
  // loop-nested). Such buffers are reused per loop iteration and require
  // per-iteration lock handoff; hoisting out of the loop would let the producer
  // overwrite the buffer N times before the consumer reads (correctness bug /
  // hang). So key the decision on core-body-only vs loop-nested, NOT on the
  // presence of a single common loop (lockScope null-ness).
  auto hasLoopNestedAccess = [&](PerCoreLockInfo &info) {
    for (auto *op : info.accessingOps) {
      for (Operation *p = op->getParentOp();
           p && p != info.coreOp.getOperation(); p = p->getParentOp())
        if (isa<scf::ForOp>(p))
          return true;
    }
    return false;
  };
  bool hoistAllToCoreBody = false;
  {
    bool anyCoreBodyOnly = false, anyLoopNested = false;
    for (auto &info : coreInfos) {
      if (info.accessingOps.empty())
        continue;
      if (hasLoopNestedAccess(info))
        anyLoopNested = true;
      else
        anyCoreBodyOnly = true;
    }
    if (anyCoreBodyOnly && anyLoopNested) {
      hoistAllToCoreBody = true;
      sharedBuffer->emitWarning()
          << "shared L1 buffer " << bufName
          << ": asymmetric per-core lock scopes detected (some cores "
             "access buffer at core-body level, others inside scf.for); "
             "hoisting all locks to core-body level to avoid cadence "
             "mismatch deadlock";
    }
  }

  // Group a program-ordered list of accesses into maximal runs of immediate
  // successors, returned as (first, last) pairs. Wherever locks are placed
  // per-access, they are placed per-RUN instead: a run is bracketed once.
  //
  // Two ADJACENT writes to one buffer must not take a section each. The first
  // release hands the buffer to the DMA before the second write has happened,
  // and the consumer lock is signalled twice per production. A compiler-emitted
  // packet header sitting next to its payload write is exactly that shape, and
  // on device it hangs. Accesses separated by other work are untouched, so
  // ping-ponged buffers keep the per-access placement they need.
  auto adjacentRuns = [](ArrayRef<Operation *> ops) {
    SmallVector<std::pair<Operation *, Operation *>> runs;
    for (size_t i = 0; i < ops.size();) {
      size_t j = i;
      while (j + 1 < ops.size() && ops[j]->getNextNode() == ops[j + 1])
        ++j;
      runs.push_back({ops[i], ops[j]});
      i = j + 1;
    }
    return runs;
  };

  // How many times `op` runs per iteration of `scope`, none if a run-time
  // loop or another region lies between. A branch's run is counted as if
  // taken: cores that hand a buffer over under branches (a polling
  // handshake) decide them alike, and bracketing the whole branch would hold
  // the buffer while its other accesses wait on the peer.
  auto timesPerIteration = [](Operation *op, Operation *scope) {
    return air::getStaticTripCountInRange(op, scope, /*strict=*/true);
  };
  // Every core's accesses one run: then each run is bracketed on its own,
  // unless two runs are known to run a different number of times per
  // iteration of their loops, which would hand the buffer over more often on
  // one side than the other.
  bool perRun = !hoistAllToCoreBody;
  std::optional<int64_t> runTimes;
  for (auto &info : coreInfos) {
    if (!perRun || info.accessingOps.empty())
      continue;
    auto runs = adjacentRuns(info.accessingOps);
    if (!info.lockScope || runs.size() != 1) {
      perRun = false;
      continue;
    }
    // (a run under a loop of unknown trip count may run any number of times
    // per iteration, or not at all)
    auto n = timesPerIteration(runs.front().first, info.lockScope);
    if (!n || (runTimes && *n != *runTimes))
      perRun = false;
    if (n)
      runTimes = n;
  }

  // Cores that run one kernel (alike), each handing the buffer over with
  // calls (a call takes or gives the whole buffer once), in runs at the same
  // places in every core (the k-th run of each in the same block, under
  // branches whose conditions are the same where they are constants): each
  // run is bracketed on its own, wherever it is, even when a core has several
  // in different loops (a kind of pass each, say). The cores reach their k-th
  // runs alike, so each handover on one side meets one on the other: alike
  // bodies have loops of the same static trip counts, and a run-time trip
  // count is trusted to be the same on every core, as it already is for the
  // loop each run's bracket sits in when it is the only run. Held
  // instead from the first run to the last, in the loop around them all,
  // each core of a pair handing buffers both ways would hold its own buffer
  // for the whole iteration and wait on its partner's, released only at the
  // end of the partner's iteration: neither would start.
  bool perRunAt = false;
  if (!perRun && !hoistAllToCoreBody && !isThreeWay && alike &&
      strategy != LockStrategy::Mutex) {
    perRunAt = true;
    SmallVector<std::tuple<int, unsigned, long>> where0;
    for (auto [i, u] : llvm::enumerate(users)) {
      if (!llvm::all_of(u->accessingOps,
                        [](Operation *a) { return isa<func::CallOp>(a); })) {
        perRunAt = false;
        break;
      }
      DenseMap<Operation *, int> index;
      for (auto [j, op] : llvm::enumerate(ops[i]))
        index[op] = j;
      SmallVector<std::tuple<int, unsigned, long>> where;
      for (auto [first, last] : adjacentRuns(u->accessingOps)) {
        // the place of the run's op, through the air.execute an async
        // body wraps each call in
        Operation *op = first, *parent = first->getParentOp();
        while (isa<air::ExecuteOp>(parent)) {
          op = parent;
          parent = parent->getParentOp();
        }
        Region *r = op->getParentRegion();
        where.push_back(
            std::make_tuple(index.lookup_or(parent, -1), r->getRegionNumber(),
                            static_cast<long>(std::distance(
                                r->begin(), op->getBlock()->getIterator()))));
        // the constant conditions of the branches around it (alikeBodies
        // compares no condition), -1 for a run-time one
        for (Operation *p = parent; p && p != u->coreOp.getOperation();
             p = p->getParentOp())
          if (auto ifOp = dyn_cast<scf::IfOp>(p)) {
            std::optional<bool> c = evalConstBoolCond(ifOp.getCondition());
            where.push_back(std::make_tuple(c ? int(*c) : -1, 0u, -2L));
          }
      }
      if (i == 0)
        where0 = where;
      else if (where != where0) {
        perRunAt = false;
        break;
      }
    }
  }

  for (auto &info : coreInfos) {
    auto coreOp = info.coreOp;
    auto &accessingOps = info.accessingOps;
    bool coreIsProducer = info.coreIsProducer;
    bool coreIsConsumer = info.coreIsConsumer;
    Operation *lockScope = hoistAllToCoreBody ? nullptr : info.lockScope;

    if (accessingOps.empty())
      continue;

    // The lock ops around [first, last] of one block, by the strategy and
    // the core's role: the acquires before `first`, the releases after
    // `last`.
    auto emitBracket = [&](Operation *first, Operation *last, Location loc) {
      OpBuilder builder(first);
      if (strategy == LockStrategy::Mutex) {
        AIE::UseLockOp::create(builder, loc, mutexLock, acqAction, 1);
        builder.setInsertionPointAfter(last);
        AIE::UseLockOp::create(builder, loc, mutexLock,
                               AIE::LockAction::Release, 1);
      } else if (coreIsProducer && !coreIsConsumer) {
        AIE::UseLockOp::create(builder, loc, prodLock, acqAction, 1);
        builder.setInsertionPointAfter(last);
        AIE::UseLockOp::create(builder, loc, consLock, AIE::LockAction::Release,
                               1);
      } else if (coreIsConsumer && !coreIsProducer) {
        AIE::UseLockOp::create(builder, loc, consLock, acqAction,
                               numProducerCores);
        builder.setInsertionPointAfter(last);
        AIE::UseLockOp::create(builder, loc, prodLock, AIE::LockAction::Release,
                               numProducerCores);
      } else {
        // Both producer and consumer
        AIE::UseLockOp::create(builder, loc, prodLock, acqAction, 1);
        AIE::UseLockOp::create(builder, loc, consLock, acqAction,
                               numProducerCores);
        builder.setInsertionPointAfter(last);
        AIE::UseLockOp::create(builder, loc, consLock, AIE::LockAction::Release,
                               1);
        AIE::UseLockOp::create(builder, loc, prodLock, AIE::LockAction::Release,
                               numProducerCores);
      }
    };

    // 3-way shared L1: wrap each accessing op INDIVIDUALLY (per-buffer
    // bracketing) rather than hoisting acquire/release to the loop-body
    // boundaries. Required when multiple shared buffers are ping-ponged in
    // one loop body: allocateSharedL1BufferLocks runs once per shared buffer,
    // and the for-body-boundary placement would batch every buffer's prod
    // acquire at loop top (serializing ping vs pong). Per-op placement keeps
    // each buffer's lock around only its own access; cadence stays 1-per-iter
    // because the accessing op is inside the loop. Symmetric across cores
    // (all writers access at the same nesting), so no cadence-mismatch risk.
    if (isThreeWay) {
      // Per RUN of back-to-back accesses (see adjacentRuns), not per access.
      for (auto [first, last] : adjacentRuns(accessingOps))
        emitBracket(first, last, first->getLoc());
      continue;
    }

    // Step 3: Insert locks at the determined scope, or around the core's one
    // run (perRun): holding the buffer from the top of the loop body would
    // also hold up the transfers its peer needs from this core before it can
    // fill the buffer.
    if (lockScope && !perRun && !perRunAt) {
      auto forOp = cast<scf::ForOp>(lockScope);
      // From the first access in the loop body to the last: held across the
      // whole body, a consumer's acquire would wait on its peer before this
      // core has made what the peer needs from it.
      Operation *first = nullptr, *last = nullptr;
      for (Operation *a : accessingOps) {
        Operation *anc = forOp.getBody()->findAncestorOpInBlock(*a);
        if (!first || anc->isBeforeInBlock(first))
          first = anc;
        if (!last || last->isBeforeInBlock(anc))
          last = anc;
      }
      emitBracket(first, last, forOp.getLoc());
    } else {
      // Fallback: no single enclosing scf.for contains all accesses.
      //
      // When hoistAllToCoreBody is set (asymmetric cross-core scopes), wrap
      // the closest core-body-level ancestor of each accessing op (the direct
      // child of the AIE::CoreOp): for a core-body-level access that is the op
      // itself; for an op inside an scf.for it is the scf.for. This hoists the
      // acquire/release out of inner loops so every core cycles the shared
      // lock once per AIE-core iter, avoiding the cadence-mismatch deadlock.
      //
      // Otherwise preserve the original per-op wrapping (acquire/release
      // around each accessing op), which is the pre-existing behavior for
      // symmetric cores with no common enclosing loop.
      SetVector<Operation *> wrappingOps;
      if (hoistAllToCoreBody) {
        for (auto *op : accessingOps) {
          Operation *stmt = op;
          while (stmt && stmt->getParentOp() != coreOp.getOperation())
            stmt = stmt->getParentOp();
          if (stmt)
            wrappingOps.insert(stmt);
        }
      } else {
        for (auto *op : accessingOps)
          wrappingOps.insert(op);
      }

      // Per RUN of back-to-back accesses (see adjacentRuns), not per access.
      for (auto [first, last] : adjacentRuns(wrappingOps.getArrayRef()))
        emitBracket(first, last, first->getLoc());
    }
  }
  return success();
}

// Evaluate a boolean condition value to a compile-time constant, if possible.
// Handles a constant i1, an arith.cmpi with constant operands, and an
// arith.index_cast of a constant. Returns nullopt when not statically known.
static std::optional<bool> evalConstBoolCond(Value cond) {
  if (auto c = cond.getDefiningOp<arith::ConstantOp>())
    if (auto ia = dyn_cast<IntegerAttr>(c.getValue()))
      return ia.getValue().getBoolValue();
  if (auto cmp = cond.getDefiningOp<arith::CmpIOp>()) {
    auto l = mlir::getConstantIntValue(cmp.getLhs());
    auto r = mlir::getConstantIntValue(cmp.getRhs());
    if (l && r) {
      unsigned bw = isa<IndexType>(cmp.getLhs().getType())
                        ? 64
                        : cmp.getLhs().getType().getIntOrFloatBitWidth();
      return arith::applyCmpPredicate(cmp.getPredicate(),
                                      APInt(bw, *l, /*isSigned=*/true),
                                      APInt(bw, *r, /*isSigned=*/true));
    }
  }
  if (auto ic = cond.getDefiningOp<arith::IndexCastOp>())
    if (auto v = mlir::getConstantIntValue(ic.getIn())) {
      unsigned dstBw = isa<IndexType>(ic.getType())
                           ? 64
                           : ic.getType().getIntOrFloatBitWidth();
      return APInt(dstBw, *v).getBoolValue();
    }
  return std::nullopt;
}

// Determine whether `op` actually executes within its enclosing aie.core, by
// evaluating the constant-operand tile-index guards (scf.if / scf.index_switch)
// that enclose it. After core outlining the herd tile ids are constants, so
// these guards are statically decidable. Any guard that cannot be evaluated
// (e.g. affine.if, data-dependent) is conservatively treated as taken, i.e.
// the op is assumed reachable -- matching the prior all-uses-count behavior.
static bool accessReachableInCore(Operation *op) {
  AIE::CoreOp core = op->getParentOfType<AIE::CoreOp>();
  if (!core)
    return false;
  Operation *child = op;
  for (Operation *p = op->getParentOp(); p && p != core.getOperation();
       child = p, p = p->getParentOp()) {
    Region *childRegion = child->getParentRegion();
    if (auto sif = dyn_cast<scf::IfOp>(p)) {
      if (auto c = evalConstBoolCond(sif.getCondition())) {
        bool inThen = sif.getThenRegion().isAncestor(childRegion);
        bool inElse = sif.getElseRegion().isAncestor(childRegion);
        if (*c && inElse)
          return false;
        if (!*c && inThen)
          return false;
      }
    } else if (auto sw = dyn_cast<scf::IndexSwitchOp>(p)) {
      if (auto arg = mlir::getConstantIntValue(sw.getArg())) {
        Region *selected = &sw.getDefaultRegion();
        ArrayRef<int64_t> cases = sw.getCases();
        for (size_t i = 0; i < cases.size(); ++i)
          if (cases[i] == *arg) {
            selected = &sw.getCaseRegions()[i];
            break;
          }
        if (!selected->isAncestor(childRegion))
          return false;
      }
    }
    // affine.if / unknown guards: assume reachable (conservative).
  }
  return true;
}

// Whether two segment bodies are the same, up to the values their launches
// pass in, the ops' own identifiers (`id`, `air.l2_buffer_id`) and the lock
// choices on L2 buffers. A repeated body adds no buffers or locks: the device
// holds the first body's, whose lock choices are the ones lowered.
static bool isSameSegment(air::SegmentOp a, air::SegmentOp b) {
  DenseMap<Value, Value> same;
  auto check = [&](Value x, Value y) {
    return success(x == y || same.lookup(x) == y);
  };
  auto mark = [&](Value x, Value y) { same[x] = y; };
  auto attrsOf = [](Operation *op) {
    NamedAttrList attrs(op->getDiscardableAttrDictionary());
    for (StringRef name :
         {StringRef("id"), StringRef(air::attrs::L2BufferId),
          StringRef(air::attrs::ChainLock), StringRef(air::attrs::CountedLock),
          StringRef(air::attrs::NoChainLock)})
      attrs.erase(name);
    return attrs.getDictionary(op->getContext());
  };
  SmallVector<Operation *> opsA, opsB;
  a->walk([&](Operation *op) { opsA.push_back(op); });
  b->walk([&](Operation *op) { opsB.push_back(op); });
  return opsA.size() == opsB.size() &&
         OperationEquivalence::isRegionEquivalentTo(
             &a.getBody(), &b.getBody(), check, mark,
             OperationEquivalence::IgnoreLocations |
                 OperationEquivalence::IgnoreDiscardableAttrs) &&
         llvm::all_of(llvm::zip(opsA, opsB), [&](auto p) {
           return attrsOf(std::get<0>(p)) == attrsOf(std::get<1>(p));
         });
}

// The channels of `b` named after those `a` uses in the same places: separate
// compilations of one body name the channels they create differently. Fails
// unless the pairing is one to one and the paired declarations match.
static FailureOr<DenseMap<StringAttr, StringAttr>>
pairChannels(air::SegmentOp a, air::SegmentOp b) {
  SmallVector<air::ChannelInterface> ca, cb;
  a.walk([&](air::ChannelInterface c) { ca.push_back(c); });
  b.walk([&](air::ChannelInterface c) { cb.push_back(c); });
  if (ca.size() != cb.size())
    return failure();
  DenseMap<StringAttr, StringAttr> fwd, back;
  for (auto [x, y] : llvm::zip(ca, cb)) {
    auto nx = StringAttr::get(a.getContext(), x.getChanName());
    auto ny = StringAttr::get(a.getContext(), y.getChanName());
    auto [it, fresh] = fwd.try_emplace(ny, nx);
    auto [jt, fresh2] = back.try_emplace(nx, ny);
    if (it->second != nx || jt->second != ny)
      return failure();
    if (!fresh)
      continue;
    auto dx = air::getChannelDeclarationThroughSymbol(x);
    auto dy = air::getChannelDeclarationThroughSymbol(y);
    if (!dx || !dy)
      return failure();
    NamedAttrList ax(dx->getAttrDictionary()), ay(dy->getAttrDictionary());
    ax.erase(SymbolTable::getSymbolAttrName());
    ay.erase(SymbolTable::getSymbolAttrName());
    if (ax.getDictionary(a.getContext()) != ay.getDictionary(a.getContext()))
      return failure();
  }
  return fwd;
}

// Point every channel op under `root`, outside `skip`, named in `names` at
// its new name.
static void renameChannels(Operation *root,
                           const DenseMap<StringAttr, StringAttr> &names,
                           Operation *skip = nullptr) {
  root->walk([&](air::ChannelInterface c) {
    if (skip && skip->isAncestor(c))
      return;
    auto it = names.find(StringAttr::get(root->getContext(), c.getChanName()));
    if (it != names.end())
      c->setAttr("chan_name", FlatSymbolRefAttr::get(it->second));
  });
}

// Whether `seg` repeats `body`, up to the names of its channels. If so, the
// channels of `seg`'s func are renamed to `body`'s, so its launch drives the
// device's channels.
static bool repeatsBody(air::SegmentOp body, air::SegmentOp seg) {
  // The channels are renamed throughout seg's func, which must not hold the
  // body it repeats.
  if (body->getParentOfType<func::FuncOp>() ==
      seg->getParentOfType<func::FuncOp>())
    return false;
  auto names = pairChannels(body, seg);
  if (failed(names))
    return false;
  DenseMap<StringAttr, StringAttr> undo;
  for (auto [from, to] : *names)
    undo[to] = from;
  renameChannels(seg, *names);
  if (!isSameSegment(body, seg)) {
    renameChannels(seg, undo);
    return false;
  }
  if (auto f = seg->getParentOfType<func::FuncOp>())
    renameChannels(f, *names, seg);
  return true;
}

// An L1 buffer allocated outside a herd, which each core of the herd uses
// through subviews at constant offsets in its leading dimensions, size 1 there:
// the core's slice of a buffer partitioned by tile index. Gives the core's copy
// `buf` (the result of `alloc`, a memref.alloc or the air.execute around one)
// only that slice, the leading dimensions at size 1 and the subviews' offsets
// there at 0. The rest of the buffer is never touched by the core, so its copy
// need not hold it. Leaves the copy whole when any use is not such a subview,
// or a subview's user could not take the subview's new layout.
static void narrowCoreCopyToSlice(AIE::CoreOp core, Operation *alloc,
                                  Value buf) {
  auto type = dyn_cast<MemRefType>(buf.getType());
  if (!type || !type.hasStaticShape() || !type.getLayout().isIdentity())
    return;
  // The alloc of `buf`: the op itself, or the one the air.execute yields as
  // `buf`, used by nothing else there.
  memref::AllocOp inner = dyn_cast<memref::AllocOp>(alloc);
  if (auto exec = dyn_cast<air::ExecuteOp>(alloc)) {
    unsigned i = cast<OpResult>(buf).getResultNumber();
    if (i == 0)
      return;
    Value yielded = exec.getRegion().front().getTerminator()->getOperand(i - 1);
    inner = yielded.getDefiningOp<memref::AllocOp>();
    if (!inner || !yielded.hasOneUse())
      return;
  }
  if (!inner || inner.getType() != type)
    return;

  SmallVector<memref::SubViewOp> subviews;
  for (OpOperand &use : buf.getUses()) {
    auto sv = dyn_cast<memref::SubViewOp>(use.getOwner());
    if (!sv || !core->isProperAncestor(sv))
      return;
    subviews.push_back(sv);
  }
  if (subviews.empty())
    return;

  // The leading dimensions every subview fixes to one constant index, the same
  // in all of them.
  int64_t rank = type.getRank();
  SmallVector<int64_t> slice;
  for (int64_t d = 0; d < rank; d++) {
    std::optional<int64_t> at;
    bool fixed = true;
    for (auto sv : subviews) {
      auto off = getConstantIntValue(sv.getMixedOffsets()[d]);
      auto size = getConstantIntValue(sv.getMixedSizes()[d]);
      if (!off || !size || *size != 1 || (at && *at != *off)) {
        fixed = false;
        break;
      }
      at = off;
    }
    if (!fixed)
      break;
    slice.push_back(*at);
  }
  int64_t k = slice.size();
  if (llvm::all_of(type.getShape().take_front(k),
                   [](int64_t n) { return n == 1; }))
    return;

  SmallVector<int64_t> shape(type.getShape());
  for (int64_t d = 0; d < k; d++)
    shape[d] = 1;
  auto sliceType =
      MemRefType::get(shape, type.getElementType(), MemRefLayoutAttrInterface{},
                      type.getMemorySpace());

  // The subviews' new result types, and whether their users can take them.
  SmallVector<MemRefType> newTypes;
  for (auto sv : subviews) {
    SmallVector<OpFoldResult> offsets = sv.getMixedOffsets();
    OpBuilder b(sv);
    for (int64_t d = 0; d < k; d++)
      offsets[d] = b.getIndexAttr(0);
    auto newType = memref::SubViewOp::inferRankReducedResultType(
        sv.getType().getShape(), sliceType, offsets, sv.getMixedSizes(),
        sv.getMixedStrides());
    // Users that access the memory through the value, whatever its offset.
    auto accesses = [](Operation *user) {
      return isa<memref::LoadOp, memref::StoreOp, vector::TransferReadOp,
                 vector::TransferWriteOp, linalg::LinalgOp, func::CallOp,
                 air::ChannelInterface, air::DmaMemcpyNdOp>(user);
    };
    for (Operation *user : sv->getUsers()) {
      // A cast's result keeps its type: what uses it must not rely on the
      // offset either (a further cast could require the old one).
      if (auto cast = dyn_cast<memref::CastOp>(user)) {
        if (!memref::CastOp::areCastCompatible(newType, cast.getType()) ||
            !llvm::all_of(cast->getUsers(), accesses))
          return;
        continue;
      }
      if (isa<func::CallOp>(user) || !accesses(user))
        return;
    }
    newTypes.push_back(newType);
  }

  // The core's copy holds its slice only.
  buf.setType(sliceType);
  inner.getResult().setType(sliceType);
  for (auto [sv, newType] : llvm::zip(subviews, newTypes)) {
    OpBuilder b(sv);
    SmallVector<OpFoldResult> offsets = sv.getMixedOffsets();
    for (int64_t d = 0; d < k; d++)
      offsets[d] = b.getIndexAttr(0);
    auto narrowed =
        memref::SubViewOp::create(b, sv.getLoc(), newType, buf, offsets,
                                  sv.getMixedSizes(), sv.getMixedStrides());
    sv.getResult().replaceAllUsesWith(narrowed.getResult());
    sv->erase();
  }
}

LogicalResult createAIEModulesAndOutlineCores(
    ModuleOp module,
    std::vector<std::tuple<AIE::DeviceOp, air::HerdOp,
                           AIRToAIEConversionOptions>> &aie_modules,
    AIRToAIEConversionOptions &options) {

  SmallVector<air::SegmentOp> segments;
  SmallVector<air::HerdOp> herds;
  module.walk([&](air::SegmentOp s) { segments.push_back(s); });
  module.walk([&](air::HerdOp h) {
    if (h->getParentOfType<air::SegmentOp>())
      return;
    herds.push_back(h);
  });

  // Segments with the same name, e.g. in different funcs, are one device. It
  // holds each distinct body once: a func drives the herds its own segment
  // names, and funcs that repeat a body (the same op at another shape) share
  // those herds. Each func is then one runtime sequence of the device.
  llvm::StringMap<AIE::DeviceOp> devicesByName;
  llvm::StringMap<SmallVector<air::SegmentOp>> bodiesByName;
  llvm::StringMap<int> nameCount;
  for (auto seg : segments)
    if (auto n =
            seg->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
      nameCount[n.getValue()]++;
  // The tiles a herd is placed on, when known: col, row, cols, rows.
  auto footprint = [](air::HerdOp h) -> std::optional<std::array<int64_t, 4>> {
    auto x = h->getAttrOfType<IntegerAttr>("x_loc");
    auto y = h->getAttrOfType<IntegerAttr>("y_loc");
    if (!x || !y)
      return std::nullopt;
    return std::array<int64_t, 4>{x.getInt(), y.getInt(),
                                  (int64_t)h.getNumCols(),
                                  (int64_t)h.getNumRows()};
  };
  for (auto seg : segments) {
    // Validate segment unroll factors - Y-dimension unrolling is not supported
    if (failed(validateSegmentUnrollFactors(seg)))
      return failure();

    auto name =
        seg->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
    if (name && nameCount.lookup(name.getValue()) > 1) {
      auto unroll = getSegmentUnrollFactors(seg);
      if (failed(unroll) || unroll->first * unroll->second != 1)
        return seg.emitOpError("shares its name with another segment, so it "
                               "must not be unrolled");
    }
    if (name && devicesByName.count(name.getValue())) {
      auto &bodies = bodiesByName[name.getValue()];
      if (llvm::any_of(bodies,
                       [&](air::SegmentOp b) { return repeatsBody(b, seg); })) {
        // The device's DMA allocations are linked to the first body's
        // air.dma_memcpy_nd ops by id; a repeat has others.
        WalkResult direct = seg.walk([&](air::DmaMemcpyNdOp op) {
          op.emitOpError("is in a repeat of another body of segment @")
              << name.getValue() << "; a shared body needs channels";
          return WalkResult::interrupt();
        });
        if (direct.wasInterrupted())
          return failure();
        continue;
      }
      AIE::DeviceOp aie_dev = devicesByName[name.getValue()];
      for (auto b : bodies) {
        WalkResult clash = seg.walk([&](air::HerdOp h) {
          auto hn = h.getSymName();
          bool inB = false;
          b.walk([&](air::HerdOp o) { inB |= hn && o.getSymName() == hn; });
          if (!inB)
            return WalkResult::advance();
          auto diag = h.emitOpError("is also in another body of segment @")
                      << name.getValue() << ", which differs from this one";
          diag.attachNote(b.getLoc()) << "the other body";
          return WalkResult::interrupt();
        });
        if (clash.wasInterrupted())
          return failure();
      }
      // Herds of distinct bodies are all on the device, each with its own
      // cores: they must not share tiles.
      for (auto b : bodies) {
        WalkResult overlap = seg.walk([&](air::HerdOp h) {
          auto fh = footprint(h);
          if (!fh)
            return WalkResult::advance();
          WalkResult inner = b.walk([&](air::HerdOp o) {
            auto fo = footprint(o);
            if (!fo || (*fh)[0] >= (*fo)[0] + (*fo)[2] ||
                (*fo)[0] >= (*fh)[0] + (*fh)[2] ||
                (*fh)[1] >= (*fo)[1] + (*fo)[3] ||
                (*fo)[1] >= (*fh)[1] + (*fh)[3])
              return WalkResult::advance();
            auto diag = h.emitOpError("shares tiles with a herd in another "
                                      "body of segment @")
                        << name.getValue();
            diag.attachNote(o.getLoc()) << "the other herd";
            return WalkResult::interrupt();
          });
          return inner.wasInterrupted() ? WalkResult::interrupt()
                                        : WalkResult::advance();
        });
        if (overlap.wasInterrupted())
          return failure();
      }
      bodies.push_back(seg);
      AIRToAIEConversionOptions iter_options = options;
      iter_options.device = aie_dev.getDevice();
      seg.walk([&](air::HerdOp h) {
        aie_modules.push_back({aie_dev, h, iter_options});
      });
      OpBuilder builder(module.getContext());
      if (aie_dev.getTargetModel().getNumMemTileRows())
        if (failed(outlineAIEMemtiles(builder, aie_dev, seg, iter_options)))
          return failure();
      continue;
    }

    // Get segment unroll factors
    auto unrollFactors = getSegmentUnrollFactors(seg);
    if (failed(unrollFactors))
      return failure();
    auto [unrollX, unrollY] = *unrollFactors;
    int64_t totalUnroll = unrollX * unrollY;

    // Get the base device target model to compute sub-device type
    AIE::AIEDevice baseDevice = options.device;
    AIE::AIEDevice subDevice = computeSubDeviceType(baseDevice, totalUnroll);

    // Track the last created device op to maintain correct ordering
    AIE::DeviceOp lastDeviceOp = nullptr;

    // For each unroll iteration, create a separate aie.device
    for (int64_t uy = 0; uy < unrollY; uy++) {
      for (int64_t ux = 0; ux < unrollX; ux++) {
        std::string segment_name;
        if (auto attr = seg->getAttrOfType<StringAttr>(
                SymbolTable::getSymbolAttrName()))
          segment_name = attr.getValue().str();
        else
          segment_name = "segment_" + std::to_string(aie_modules.size());

        // Append unroll indices to segment name if unrolling
        if (totalUnroll > 1)
          segment_name += "_" + std::to_string(ux) + "_" + std::to_string(uy);

        std::string aie_module_name = "aie." + segment_name;
        OpBuilder builder(module.getContext());
        // Insert after the last device to maintain iteration order (0_0, 1_0,
        // etc.)
        if (lastDeviceOp)
          builder.setInsertionPointAfter(lastDeviceOp);
        else
          builder.setInsertionPointToStart(module.getBody());
        auto aie_dev = AIE::DeviceOp::create(
            builder, module.getLoc(),
            AIE::AIEDeviceAttr::get(builder.getContext(), subDevice),
            builder.getStringAttr(segment_name),
            /*overlay=*/FlatSymbolRefAttr());
        lastDeviceOp = aie_dev;
        if (totalUnroll == 1) {
          devicesByName[segment_name] = aie_dev;
          bodiesByName[segment_name].push_back(seg);
        }
        setAIEDeviceDataLayout(builder, aie_dev);
        AIE::DeviceOp::ensureTerminator(aie_dev.getRegion(), builder,
                                        aie_dev.getLoc());

        // Create a modified options for this iteration
        AIRToAIEConversionOptions iter_options = options;
        iter_options.device = subDevice;
        // For segment unroll, reset col_offset to 0 since each sub-device
        // has its own column space starting from 0
        if (totalUnroll > 1) {
          iter_options.col_offset = 0;
        }

        // Store unroll indices as attributes on the device for later use
        if (totalUnroll > 1) {
          aie_dev->setAttr("segment_unroll_x", builder.getI64IntegerAttr(ux));
          aie_dev->setAttr("segment_unroll_y", builder.getI64IntegerAttr(uy));
        }

        seg.walk([&](air::HerdOp h) {
          aie_modules.push_back({aie_dev, h, iter_options});
        });
        // If the device has memtiles, then outline memtiles
        if (aie_dev.getTargetModel().getNumMemTileRows()) {
          if (failed(outlineAIEMemtiles(builder, aie_dev, seg, iter_options)))
            return failure();
        }
      }
    }
  };

  for (auto herd : herds) {
    std::string segment_name;
    if (auto attr =
            herd->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
      segment_name = attr.getValue().str();
    else
      segment_name = "herd_" + std::to_string(aie_modules.size());
    std::string aie_module_name = "aie." + segment_name;
    auto builder = OpBuilder::atBlockBegin(module.getBody());
    auto aie_dev = AIE::DeviceOp::create(
        builder, module.getLoc(),
        AIE::AIEDeviceAttr::get(builder.getContext(), options.device),
        builder.getStringAttr(segment_name), /*overlay=*/FlatSymbolRefAttr());
    setAIEDeviceDataLayout(builder, aie_dev);
    AIE::DeviceOp::ensureTerminator(aie_dev.getRegion(), builder,
                                    aie_dev.getLoc());
    aie_modules.push_back({aie_dev, herd, options});
  };
  for (auto &p : aie_modules) {
    auto aie_dev = std::get<0>(p);
    auto h = std::get<1>(p);
    auto device_options = std::get<2>(p);
    OpBuilder builder(aie_dev);
    if (failed(outlineAIECores(builder, aie_dev, h, device_options)))
      return failure();
  }
  // Outline any L1 memref allocs used by herds but located outside of any herd
  // This includes both local L1 buffers (used by single herd) and shared L1
  // buffers (used by multiple herds for inter-herd communication).
  std::vector<Value> sharedL1Memrefs;
  // The buffer a herd's token operand is bound to, under any views of it.
  auto tokenBuffer = [](Value operand) -> Value {
    auto t = operand.getDefiningOp<air::TokenAllocOp>();
    if (!t)
      return nullptr;
    Value m = t.getMemref();
    while (auto view = m.getDefiningOp<ViewLikeOpInterface>())
      m = view.getViewSource();
    if (!m.getDefiningOp() || !air::isL1(cast<MemRefType>(m.getType())))
      return nullptr;
    return m;
  };
  for (auto &p : aie_modules) {
    auto h = std::get<1>(p);
    for (unsigned i = 0; i < h.getNumKernelOperands(); i++) {
      auto oper = h.getKernelOperand(i);
      if (!oper.getDefiningOp())
        continue;
      auto memrefTy = llvm::dyn_cast_if_present<MemRefType>(oper.getType());
      if (!memrefTy)
        continue;
      if (!air::isL1(memrefTy))
        continue;
      push_back_if_unique<Value>(sharedL1Memrefs, oper);
    }
    // A herd that orders its work with a buffer's counting tokens but does
    // not take the buffer itself still shares it.
    for (unsigned i = 0; i < h.getNumKernelOperands(); i++)
      if (Value m = tokenBuffer(h.getKernelOperand(i)))
        push_back_if_unique<Value>(sharedL1Memrefs, m);
  }

  // Map each L1 memref alloc to the set of cores that use it
  std::map<Operation *, llvm::SmallSet<AIE::CoreOp, 2>> sharedL1AllocsToCoreMap;
  for (auto memref : sharedL1Memrefs) {
    for (auto user : memref.getUsers()) {
      auto coreOp = user->getParentOfType<AIE::CoreOp>();
      if (!coreOp)
        continue;
      // Only count a core if the use actually executes for that core's tile
      // id. In an SPMD herd, per-core control flow (not yet folded) means every
      // core textually references every operand; reachability filtering drops
      // uses in dead per-core branches so a neighbor buffer maps to just its
      // real producer/consumer cores.
      if (!accessReachableInCore(user))
        continue;
      sharedL1AllocsToCoreMap[memref.getDefiningOp()].insert(coreOp);
    }
  }

  // Map each L1 memref alloc to the set of herds that use it.
  // This distinguishes truly shared L1 buffers (used by multiple herds for
  // inter-herd communication) from local L1 buffers that appear in multiple
  // cores only because a single herd was unrolled into multiple cores.
  std::map<Operation *, llvm::SmallSet<air::HerdOp, 2>> sharedL1AllocsToHerdMap;
  for (auto &p : aie_modules) {
    auto h = std::get<1>(p);
    for (unsigned i = 0; i < h.getNumKernelOperands(); i++) {
      auto oper = h.getKernelOperand(i);
      if (!oper.getDefiningOp())
        continue;
      auto memrefTy = llvm::dyn_cast_if_present<MemRefType>(oper.getType());
      if (!memrefTy)
        continue;
      if (!air::isL1(memrefTy))
        continue;
      sharedL1AllocsToHerdMap[oper.getDefiningOp()].insert(h);
    }
    for (unsigned i = 0; i < h.getNumKernelOperands(); i++)
      if (Value m = tokenBuffer(h.getKernelOperand(i)))
        sharedL1AllocsToHerdMap[m.getDefiningOp()].insert(h);
  }

  // Process L1 memrefs: distinguish between local and shared cases.
  // - Local L1: Used by a single herd (even if multi-core). Clone the alloc
  //             into each core.
  // - Shared L1: Used by multiple herds. Allocate a single aie.buffer on one
  //              tile, and have all cores reference the same buffer. This
  //              enables shared L1 memory communication between neighboring
  //              AIE tiles.
  uint64_t sharedBufferId = 0;
  for (auto memref : sharedL1Memrefs) {
    auto &coreOps = sharedL1AllocsToCoreMap[memref.getDefiningOp()];
    auto &herds = sharedL1AllocsToHerdMap[memref.getDefiningOp()];

    // A buffer is shared when used by multiple herds (inter-herd communication)
    // OR when a single SPMD herd's neighbor cores hop data through it (a reader
    // core that is not a writer core -- a cross-core producer/consumer). The
    // latter is inferred purely from the IR's per-core access pattern; no
    // annotation is required.
    bool sharedAcrossHerds = herds.size() > 1;
    // A buffer with counting tokens (D90) is handed between cores: shared,
    // with the locks the program states.
    SmallVector<air::TokenAllocOp> tokens;
    {
      llvm::SmallDenseSet<Value> views;
      air::collectBufferAliases(memref, views);
      views.insert(memref);
      for (Value v : views)
        for (Operation *user : v.getUsers())
          if (auto t = dyn_cast<air::TokenAllocOp>(user))
            if (!llvm::is_contained(tokens, t))
              tokens.push_back(t);
    }
    // A core that only acquires or releases the buffer's tokens uses its
    // tile's locks: it is a participant too.
    for (air::TokenAllocOp t : tokens)
      for (Operation *user : t.getResult().getUsers())
        if (auto core = user->getParentOfType<AIE::CoreOp>())
          if (accessReachableInCore(user))
            coreOps.insert(core);
    // No core reaches the buffer: its herds pass it (or a token bound to it)
    // without using it, or the cores already took it through a view, with its
    // tokens. Nothing to place.
    if (coreOps.empty())
      continue;
    bool sharedAcrossCores =
        !sharedAcrossHerds && herds.size() == 1 &&
        (!tokens.empty() ||
         air::herdBufferHasCrossCoreDependence(*herds.begin(), memref));

    if (sharedAcrossHerds || sharedAcrossCores) {
      // SHARED L1 BUFFER: used by multiple cores/herds.
      // Allocate a single aie.buffer on one "owner" tile and have all cores
      // reference it. The downstream mlir-aie compiler will validate that
      // the tiles are adjacent and can share L1 memory.

      // Find a tile that has legal memory affinity with all other cores.
      // Use AIE target model's isLegalMemAffinity() to validate placement.
      //
      // Owner-tile preference: a core may acquire a lock on a neighbor tile
      // (UseLockOp inside a CoreOp is unconstrained), but a DMA/BD block
      // (aie.mem) may ONLY acquire a lock on its OWN tile (UseLockOp under a
      // MemOp must AccessesLocalLocks -- see AIEDialect UseLockOp::verify).
      // A shared buffer that is read/written by a channel put/get becomes a DMA
      // BD on the accessing tile, so that tile's aie.mem will use the buffer's
      // prod/cons locks -- which are placed on the owner tile. Therefore the
      // owner tile MUST be a DMA-accessor tile, otherwise the DMA references a
      // cross-tile lock and verification fails. Try DMA-accessor tiles first.
      llvm::SmallDenseSet<Value> ownerBufferAliases;
      air::collectBufferAliases(memref, ownerBufferAliases);
      auto coreHasDmaAccess = [&](AIE::CoreOp coreOp) {
        return coreOp
            .walk([&](Operation *op) {
              if (!isa<air::ChannelPutOp, air::ChannelGetOp>(op) ||
                  !accessReachableInCore(op))
                return WalkResult::advance();
              // A cascade transfer is the core's own access, not its DMA's
              // (as for dmaTiles below).
              auto decl = air::getChannelDeclarationThroughSymbol(
                  cast<air::ChannelInterface>(op));
              if (decl && decl.getChannelType() == "npu_cascade")
                return WalkResult::advance();
              for (Value operand : op->getOperands())
                if (ownerBufferAliases.contains(operand))
                  return WalkResult::interrupt();
              return WalkResult::advance();
            })
            .wasInterrupted();
      };
      // Partition once (each core walked a single time): DMA-accessor tiles
      // first, then the rest, preserving relative order.
      SmallVector<AIE::CoreOp> orderedCandidates, nonDmaCandidates;
      for (auto coreOp : coreOps) {
        if (coreHasDmaAccess(coreOp))
          orderedCandidates.push_back(coreOp);
        else
          nonDmaCandidates.push_back(coreOp);
      }
      // Tiles whose DMA accesses the buffer: each would need the buffer's
      // locks on its own tile, so there can be only one. A cascade channel is
      // the core's own access, not its DMA's.
      llvm::SmallDenseSet<Operation *> dmaTiles;
      for (AIE::CoreOp coreOp : coreOps) {
        bool viaDma = coreOp
                          .walk([&](air::ChannelInterface chan) {
                            if (!accessReachableInCore(chan) ||
                                !ownerBufferAliases.contains(chan.getMemref()))
                              return WalkResult::advance();
                            auto decl =
                                air::getChannelDeclarationThroughSymbol(chan);
                            if (decl && decl.getChannelType() == "npu_cascade")
                              return WalkResult::advance();
                            return WalkResult::interrupt();
                          })
                          .wasInterrupted();
        if (viaDma)
          dmaTiles.insert(coreOp.getTileOp());
      }
      // Within each group, the cores that only read the buffer first: it
      // goes in a reader's memory, as a buffer one core writes and its
      // neighbour reads does, also when the writer reads it too (so the
      // buffers neighbouring cores each fill, a row-split GEMM's halves,
      // split between their tiles).
      auto onlyReads = [&](AIE::CoreOp coreOp) {
        return !coreOp
                    .walk([&](Operation *op) {
                      if (!accessReachableInCore(op))
                        return WalkResult::advance();
                      bool reads = false, writes = false;
                      air::getOpAccess(op, ownerBufferAliases, reads, writes);
                      return writes ? WalkResult::interrupt()
                                    : WalkResult::advance();
                    })
                    .wasInterrupted();
      };
      std::stable_partition(orderedCandidates.begin(), orderedCandidates.end(),
                            onlyReads);
      std::stable_partition(nonDmaCandidates.begin(), nonDmaCandidates.end(),
                            onlyReads);
      orderedCandidates.append(nonDmaCandidates.begin(),
                               nonDmaCandidates.end());

      AIE::TileOp ownerTile = nullptr;
      for (auto coreOp : orderedCandidates) {
        AIE::TileOp candidateTile = coreOp.getTileOp();
        auto aie_device = candidateTile->getParentOfType<AIE::DeviceOp>();
        const auto &targetModel = aie_device.getTargetModel();
        int memCol = candidateTile.getCol();
        int memRow = candidateTile.getRow();

        // Check if this tile has legal memory affinity with all other cores
        bool validForAll = true;
        for (auto otherCore : coreOps) {
          AIE::TileOp otherTile = otherCore.getTileOp();
          int coreCol = otherTile.getCol();
          int coreRow = otherTile.getRow();
          if (!targetModel.isLegalMemAffinity(coreCol, coreRow, memCol,
                                              memRow)) {
            validForAll = false;
            break;
          }
        }
        if (validForAll) {
          ownerTile = candidateTile;
          break;
        }
      }

      if (ownerTile && dmaTiles.size() > 1) {
        auto diag = memref.getDefiningOp()->emitOpError()
                    << "L1 buffer is shared by the cores of one herd and "
                       "accessed by the DMAs of "
                    << dmaTiles.size()
                    << " tiles; a tile's DMA can only use locks on its own "
                       "tile, so it cannot be lowered to a shared L1 buffer. "
                       "Route the data through a channel instead.";
        return failure();
      }

      // No tile has memory affinity with all the cores, so there is no single
      // shared buffer. Splitting it into copies would change what the cores
      // see.
      if (!ownerTile) {
        auto diag = memref.getDefiningOp()->emitOpError()
                    << "L1 buffer is shared by " << coreOps.size()
                    << " cores, but no tile has legal memory affinity with "
                       "all of them, so it cannot be lowered to a shared L1 "
                       "buffer. If each core needs its own copy, allocate it "
                       "inside the herd body; to move data between cores, "
                       "route it through a channel (tile DMA + stream switch).";
        AIE::CoreOp firstCore = *coreOps.begin();
        auto aie_device =
            firstCore.getTileOp()->getParentOfType<AIE::DeviceOp>();
        // Whether any core of the device can address a neighbouring core's
        // memory at all; if none can, no placement helps.
        auto anyCoreSharesMemory = [](const AIE::AIETargetModel &tm) {
          for (int c = 0; c < tm.columns(); c++)
            for (int r = 0; r < tm.rows(); r++) {
              if (!tm.isCoreTile(c, r))
                continue;
              for (auto [dc, dr] : {std::pair{-1, 0}, {1, 0}, {0, -1}, {0, 1}})
                if (tm.isValidTile({c + dc, r + dr}) &&
                    tm.isCoreTile(c + dc, r + dr) &&
                    tm.isLegalMemAffinity(c, r, c + dc, r + dr))
                  return true;
            }
          return false;
        };
        if (aie_device && !anyCoreSharesMemory(aie_device.getTargetModel()))
          diag << " Note: compute tiles on this target have no load/store "
                  "interface to a neighbouring tile's data memory, so shared "
                  "L1 between cores is not available at any placement.";
        // Sorted for a deterministic note.
        SmallVector<std::pair<int, int>> at;
        for (AIE::CoreOp c : coreOps)
          at.push_back({c.getTileOp().getCol(), c.getTileOp().getRow()});
        llvm::sort(at);
        diag.attachNote() << "cores at: " << [&] {
          std::string s;
          llvm::raw_string_ostream os(s);
          llvm::interleaveComma(at, os, [&](std::pair<int, int> p) {
            os << "(" << p.first << ", " << p.second << ")";
          });
          return s;
        }();
        return failure();
      }

      // Get the memref type for buffer allocation
      auto memrefTy = llvm::cast<MemRefType>(memref.getType());

      // Create a single shared buffer on the owner tile
      OpBuilder bufBuilder(ownerTile);
      Operation *t = ownerTile.getOperation();
      while (dyn_cast_or_null<AIE::TileOp>(t->getNextNode()))
        t = t->getNextNode();
      bufBuilder.setInsertionPointAfter(t);

      AIE::BufferOp sharedBuffer =
          allocateBufferOp(sharedBufferId, memrefTy, ownerTile,
                           bufBuilder.getStringAttr("shared_l1"));

      LLVM_DEBUG(llvm::dbgs()
                 << "AIRToAIE: Created shared L1 buffer "
                 << sharedBuffer.getSymName().value_or("unnamed") << " on tile("
                 << ownerTile.getCol() << ", " << ownerTile.getRow() << ") for "
                 << coreOps.size() << " cores\n");

      // Replace uses in ALL cores with the SAME shared buffer
      for (auto coreOp : coreOps) {
        for (unsigned i = 0; i < memref.getDefiningOp()->getNumResults(); i++) {
          replaceAllUsesInRegionWith(memref.getDefiningOp()->getResult(i),
                                     sharedBuffer->getResult(0),
                                     coreOp.getBody());
        }
      }

      auto aie_device = ownerTile->getParentOfType<AIE::DeviceOp>();
      if (!tokens.empty()) {
        // The program's counting tokens (D90): a lock each, on the buffer's
        // tile, in place of the locks inferred below.
        if (failed(lowerCountingTokens(aie_device, sharedBuffer, ownerTile,
                                       tokens)))
          return failure();
        continue;
      }
      // Allocate producer/consumer locks for shared L1 buffer synchronization
      if (failed(allocateSharedL1BufferLocks(aie_device, sharedBuffer,
                                             ownerTile, coreOps,
                                             memref.getDefiningOp())))
        return failure();
    } else {
      // LOCAL L1 BUFFER: Single core uses the memref
      // Clone the alloc into the core
      for (auto coreOp : coreOps) {
        OpBuilder builder(coreOp);
        builder.setInsertionPointToStart(&coreOp.getBody().front());
        auto outlinedL1Alloc = builder.clone(*memref.getDefiningOp());
        for (unsigned i = 0; i < memref.getDefiningOp()->getNumResults(); i++)
          replaceAllUsesInRegionWith(memref.getDefiningOp()->getResult(i),
                                     outlinedL1Alloc->getResult(i),
                                     coreOp.getBody());
        // A buffer partitioned by tile index: the core's copy holds its
        // slice only.
        narrowCoreCopyToSlice(coreOp, outlinedL1Alloc,
                              outlinedL1Alloc->getResult(
                                  cast<OpResult>(memref).getResultNumber()));
      }
    }
  }
  return success();
}

bool isInSet(IntegerSet is) {
  auto constraints = is.getConstraints();
  auto eqFlags = is.getEqFlags();

  int i = 0;
  for (auto c : constraints) {
    auto expr =
        dyn_cast_if_present<AffineConstantExpr>(simplifyAffineExpr(c, 0, 1));
    if (!expr)
      return false;
    if (eqFlags[i++]) {
      if (expr.getValue() != 0)
        return false;
    } else {
      if (expr.getValue() < 0)
        return false;
    }
  }

  return true;
}

bool isInSet(int64_t x, int64_t y, affine::AffineIfOp aif) {
  auto is = aif.getIntegerSet();

  SmallVector<AffineExpr, 2> dims{
      getAffineConstantExpr(x, aif->getContext()),
      getAffineConstantExpr(y, aif->getContext()),
  };

  auto newIs = is.replaceDimsAndSymbols({}, dims, 0, 2);
  return isInSet(newIs);
}

struct SpecializeAffineIfPattern : public OpRewritePattern<affine::AffineIfOp> {
  using OpRewritePattern<affine::AffineIfOp>::OpRewritePattern;

  SpecializeAffineIfPattern(MLIRContext *ctx) : OpRewritePattern(ctx) {}

  LogicalResult matchAndRewrite(affine::AffineIfOp op,
                                PatternRewriter &rewriter) const override {

    // Allow specialization inside both AIE cores and at the segment level
    // within a device (for segment-unrolled affine.if ops on unroll indices).
    if (!op->getParentOfType<AIE::CoreOp>() &&
        !op->getParentOfType<AIE::DeviceOp>())
      return failure();

    bool in_set = false;
    if (op.getNumOperands() == 2) {
      SmallVector<int64_t, 2> operands;
      for (auto o : op.getOperands()) {
        if (auto v =
                dyn_cast_if_present<arith::ConstantIndexOp>(o.getDefiningOp()))
          operands.push_back(v.value());
        else if (auto v =
                     dyn_cast_if_present<arith::RemSIOp>(o.getDefiningOp())) {
          if (mlir::getConstantIntValue(v.getLhs()) &&
              mlir::getConstantIntValue(v.getRhs())) {
            int lhs = *mlir::getConstantIntValue(v.getLhs());
            int rhs = *mlir::getConstantIntValue(v.getRhs());
            operands.push_back(llvm::mod(lhs, rhs));
          } else
            return failure();
        } else if (auto v =
                       dyn_cast_if_present<arith::DivSIOp>(o.getDefiningOp())) {
          if (mlir::getConstantIntValue(v.getLhs()) &&
              mlir::getConstantIntValue(v.getRhs())) {
            int lhs = *mlir::getConstantIntValue(v.getLhs());
            int rhs = *mlir::getConstantIntValue(v.getRhs());
            operands.push_back(llvm::divideFloorSigned(lhs, rhs));
          } else
            return failure();
        } else
          return failure();
      }
      auto x = operands[0];
      auto y = operands[1];
      in_set = isInSet(x, y, op);
    } else {
      in_set = isInSet(op.getIntegerSet());
    }

    Block *bb = nullptr;
    if (in_set) {
      bb = op.getThenBlock();
    } else if (op.hasElse()) {
      bb = op.getElseBlock();
    }
    if (!bb) {
      rewriter.eraseOp(op);
      return success();
    }
    Operation *t = bb->getTerminator();
    rewriter.inlineBlockBefore(bb, op);
    rewriter.replaceOp(op, t->getOperands());
    rewriter.eraseOp(t);
    return success();
  }
};

// Inlines the taken region of an `opName` op (scf.if or scf.index_switch)
// inside an AIE core or device once its condition or index folds to a
// constant, such as an outlined herd tile id.
static void addScfBranchSpecialization(RewritePatternSet &patterns,
                                       StringRef opName) {
  populateRegionBranchOpInterfaceInliningPattern(
      patterns, opName, mlir::detail::defaultReplBuilderFn, [](Operation *op) {
        return success(op->getParentOfType<AIE::CoreOp>() ||
                       op->getParentOfType<AIE::DeviceOp>());
      });
}

void specializeHerdAffineIf(AIE::DeviceOp m) {
  auto ctx = m->getContext();
  RewritePatternSet patterns(ctx);
  patterns.insert<SpecializeAffineIfPattern>(ctx);
  addScfBranchSpecialization(patterns, scf::IfOp::getOperationName());
  addScfBranchSpecialization(patterns, scf::IndexSwitchOp::getOperationName());
  // Start from the branches and what their conditions are computed from, and
  // let the rewrites spread to whatever they touch: a run over every op of
  // every core costs far more than the branches themselves.
  SmallVector<Operation *> roots;
  llvm::SmallPtrSet<Operation *, 32> seen;
  std::function<void(Value)> addDefs = [&](Value v) {
    Operation *def = v.getDefiningOp();
    if (!def || !m->isProperAncestor(def) || !seen.insert(def).second)
      return;
    for (Value o : def->getOperands())
      addDefs(o);
    roots.push_back(def);
  };
  m.walk([&](Operation *op) {
    if (!isa<affine::AffineIfOp, scf::IfOp, scf::IndexSwitchOp>(op))
      return;
    for (Value o : op->getOperands())
      addDefs(o);
    if (seen.insert(op).second)
      roots.push_back(op);
  });
  if (roots.empty())
    return;
  (void)applyOpPatternsGreedily(
      roots, std::move(patterns),
      GreedyRewriteConfig().setStrictness(GreedyRewriteStrictness::AnyOp));
}

struct LowerAIRExecutePattern : public OpRewritePattern<air::ExecuteOp> {
  using OpRewritePattern<air::ExecuteOp>::OpRewritePattern;

  LowerAIRExecutePattern(MLIRContext *ctx) : OpRewritePattern(ctx) {}

  LogicalResult matchAndRewrite(air::ExecuteOp op,
                                PatternRewriter &rewriter) const override {
    Block &bb = op.getRegion().front();
    if (op.getAsyncDependencies().size()) {
      air::WaitAllOp::create(rewriter, op->getLoc(), Type{},
                             op.getAsyncDependencies());
    }
    Operation *t = bb.getTerminator();
    rewriter.inlineBlockBefore(
        &bb, op, op->getOperands().take_front(bb.getNumArguments()));
    // Result 0 is the async token; the rest are the terminator's operands.
    SmallVector<Value> results;
    if (op.getNumResults() > 0) {
      rewriter.setInsertionPointAfter(op);
      auto w = air::WaitAllOp::create(
          rewriter, op->getLoc(), air::AsyncTokenType::get(op->getContext()),
          SmallVector<Value, 1>{});
      results.push_back(w.getResult(0));
      llvm::append_range(results, t->getOperands());
    }
    rewriter.replaceOp(op, results);
    rewriter.eraseOp(t);
    return success();
  }
};

void lowerAirExecuteIn(Region &region, const AIE::AIETargetModel &tm,
                       bool canonicalizeChannels) {
  auto ctx = region.getContext();
  RewritePatternSet patterns(ctx);
  air::DmaBdLimits limits = air::getDmaBdLimits(tm, air::MemorySpace::L3);
  patterns.insert<LowerAIRExecutePattern>(ctx);
  bool enableRepeatAtHighestDim = false;
  if (canonicalizeChannels)
    air::populateAIRCanonicalizeChannelWrapAndStridePatterns(
        patterns, limits, enableRepeatAtHighestDim);
  // Region simplification walks the whole device after every iteration; the
  // canonicalizations later in the pipeline clean up what it would.
  (void)applyPatternsGreedily(
      region, std::move(patterns),
      GreedyRewriteConfig().setRegionSimplificationLevel(
          GreedySimplifyRegionLevel::Disabled));
}

void lowerAirExecute(AIE::DeviceOp d) {
  lowerAirExecuteIn(d.getRegion(), d.getTargetModel(),
                    /*canonicalizeChannels=*/true);
}

struct LowerScfTokenPattern : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LowerScfTokenPattern(MLIRContext *ctx) : OpRewritePattern(ctx) {}

  LogicalResult matchAndRewrite(scf::ForOp fop,
                                PatternRewriter &rewriter) const override {

    if (!fop.getInitArgs().size())
      return failure();

    SmallVector<Value, 4> iter_args;
    BitVector iter_args_idx(fop.getNumOperands());

    // erase air.event from the iter args
    for (auto block_arg : fop.getRegionIterArgs()) {
      Value v =
          fop.getOperand(block_arg.getArgNumber() - fop.getNumInductionVars() +
                         fop.getNumControlOperands());
      if (llvm::isa<air::AsyncTokenType>(v.getType())) {
        block_arg.replaceAllUsesWith(v);
        iter_args_idx.set(block_arg.getArgNumber());
      } else {
        iter_args.push_back(v);
      }
    }

    // if none of the iter args were air.async.token, return
    if (iter_args.size() == fop.getInitArgs().size())
      return failure();

    // make a new scf.for without air.async.token
    IRMapping remap;
    auto new_fop =
        scf::ForOp::create(rewriter, fop->getLoc(), fop.getLowerBound(),
                           fop.getUpperBound(), fop.getStep(), iter_args);
    auto &new_region = new_fop.getRegion();
    fop.getRegion().cloneInto(&new_region, new_region.begin(), remap);
    new_region.back().erase();
    new_region.front().eraseArguments(iter_args_idx);

    // copy ping-pong pattern flags over to the new scf.for
    if (fop->hasAttr("isolated")) {
      new_fop->setAttr("isolated", fop->getAttr("isolated"));
    }
    if (fop->hasAttr("unroll")) {
      new_fop->setAttr("unroll", fop->getAttr("unroll"));
    }
    // Preserve user-attached loop_annotation (e.g., unroll-disable for
    // Peano). Without this, Peano -O2 aggressively unrolls small-trip
    // loops and blows program memory on AIE2P.
    if (fop->hasAttr("loop_annotation")) {
      new_fop->setAttr("loop_annotation", fop->getAttr("loop_annotation"));
    }
    // Preserve the user-facing ping-pong opt-out so labeling later in
    // the pipeline still sees it.
    if (fop->hasAttr("air.disable_ping_pong")) {
      new_fop->setAttr("air.disable_ping_pong",
                       fop->getAttr("air.disable_ping_pong"));
    }
    // And the request that aiecc share pointers in it.
    if (fop->hasAttr("aie.share_pointers")) {
      new_fop->setAttr("aie.share_pointers",
                       fop->getAttr("aie.share_pointers"));
    }

    // use the new for op's results
    int idx = 0;
    for (auto r : fop.getResults()) {
      if (llvm::isa<air::AsyncTokenType>(r.getType()))
        r.replaceAllUsesWith(
            air::WaitAllOp::create(rewriter, fop->getLoc(),
                                   air::AsyncTokenType::get(fop->getContext()),
                                   SmallVector<Value, 1>{})
                .getResult(0));
      else
        r.replaceAllUsesWith(new_fop.getResult(idx++));
    }

    // remove air.async.token from the yield op
    auto yield = new_region.back().getTerminator();
    rewriter.setInsertionPoint(yield);
    SmallVector<Value, 4> yield_operands;
    SmallVector<Value, 4> token_operands;
    for (auto o : yield->getOperands()) {
      if (llvm::isa<air::AsyncTokenType>(o.getType()))
        token_operands.push_back(o);
      else
        yield_operands.push_back(o);
    }
    air::WaitAllOp::create(rewriter, fop->getLoc(), SmallVector<Type, 1>{},
                           token_operands);
    scf::YieldOp::create(rewriter, yield->getLoc(), yield_operands);
    rewriter.eraseOp(yield);

    rewriter.eraseOp(fop);
    return success();
  }
};

// The scf.if / scf.index_switch counterpart of LowerScfTokenPattern: drop the
// op's air.async.token results. A dropped result becomes a dependency-free
// air.wait_all, and each region waits on the tokens it used to yield.
template <typename OpT>
struct LowerScfBranchTokenPattern : public OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto isToken = [](Type t) { return isa<air::AsyncTokenType>(t); };
    if (llvm::none_of(op->getResultTypes(), isToken))
      return failure();

    OperationState state(op->getLoc(), op->getName());
    state.addOperands(op->getOperands());
    state.addAttributes(op->getDiscardableAttrDictionary().getValue());
    state.propertiesAttr = op->getPropertiesAsAttribute();
    for (Type t : op->getResultTypes())
      if (!isToken(t))
        state.addTypes(t);
    for (unsigned i = 0, e = op->getNumRegions(); i < e; ++i)
      state.addRegion();
    Operation *newOp = rewriter.create(state);
    for (auto [from, to] :
         llvm::zip_equal(op->getRegions(), newOp->getRegions()))
      rewriter.inlineRegionBefore(from, to, to.end());

    for (Region &region : newOp->getRegions())
      for (Block &block : region) {
        auto yield = cast<scf::YieldOp>(block.getTerminator());
        SmallVector<Value> kept, tokens;
        for (Value v : yield.getOperands())
          (isToken(v.getType()) ? tokens : kept).push_back(v);
        rewriter.setInsertionPoint(yield);
        air::WaitAllOp::create(rewriter, op->getLoc(), TypeRange{}, tokens);
        rewriter.modifyOpInPlace(yield, [&] { yield->setOperands(kept); });
      }

    rewriter.setInsertionPoint(newOp);
    SmallVector<Value> results;
    unsigned next = 0;
    for (Value r : op->getResults()) {
      if (isToken(r.getType()))
        results.push_back(air::WaitAllOp::create(rewriter, op->getLoc(),
                                                 r.getType(), ValueRange{})
                              .getAsyncToken());
      else
        results.push_back(newOp->getResult(next++));
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct AttachMustProgressPattern : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  AttachMustProgressPattern(MLIRContext *ctx) : OpRewritePattern(ctx) {}

  LogicalResult matchAndRewrite(scf::ForOp fop,
                                PatternRewriter &rewriter) const override {

    // Check if the attribute is already present
    // if (fop->hasAttr("llvm.loop"))
    if (fop->hasAttr("loop_annotation"))
      return failure();

    // Create the loop annotation attribute with mustProgress = true
    auto ctx = fop->getContext();
    auto mustProgressAttr = LLVM::LoopAnnotationAttr::get(
        ctx,
        /*id=*/nullptr,
        /*disableNonforced=*/nullptr,
        /*vectorize=*/nullptr,
        /*interleave=*/nullptr,
        /*unroll=*/nullptr,
        /*unrollAndJam=*/nullptr,
        /*licm=*/nullptr,
        /*distribute=*/nullptr,
        /*pipeline=*/nullptr,
        /*peeled=*/nullptr,
        /*unswitch=*/nullptr,
        /*mustProgress=*/rewriter.getBoolAttr(true),
        /*isVectorized=*/nullptr,
        /*align=*/0,
        /*startLoc=*/nullptr,
        /*endLoc=*/nullptr,
        /*parallelAccesses=*/{});

    // Set the attribute on the for loop
    fop->setAttr("loop_annotation", mustProgressAttr);

    return success();
  }
};

void lowerScfAirTokensIn(Region &region) {
  auto ctx = region.getContext();
  RewritePatternSet patterns(ctx);
  patterns.insert<LowerScfTokenPattern, LowerScfBranchTokenPattern<scf::IfOp>,
                  LowerScfBranchTokenPattern<scf::IndexSwitchOp>>(ctx);
  patterns.insert<AttachMustProgressPattern>(ctx);
  (void)applyPatternsGreedily(region, std::move(patterns));
}

void lowerScfAirTokens(AIE::DeviceOp m) { lowerScfAirTokensIn(m.getRegion()); }

// Moves the bodies of the cores outlineAIECores built from templates out of
// the device for the lifetime of this object, so a device-wide rewrite skips
// them. A placeholder keeps each core valid meanwhile.
class ParkedCoreBodies {
public:
  explicit ParkedCoreBodies(AIE::DeviceOp d) {
    for (auto core : d.getOps<AIE::CoreOp>()) {
      if (!core->hasAttr(kCoreBodyLowered))
        continue;
      cores.push_back(core);
      bodies.push_back(std::make_unique<Region>(core));
      bodies.back()->takeBody(core.getBody());
      OpBuilder b = OpBuilder::atBlockEnd(&core.getBody().emplaceBlock());
      AIE::EndOp::create(b, core.getLoc());
    }
  }
  ~ParkedCoreBodies() {
    for (auto [core, body] : llvm::zip(cores, bodies))
      core.getBody().takeBody(*body);
  }
  ArrayRef<AIE::CoreOp> getCores() const { return cores; }

private:
  SmallVector<AIE::CoreOp> cores;
  SmallVector<std::unique_ptr<Region>> bodies;
};

// lowerAirExecute and lowerScfAirTokens over the device, leaving out the
// bodies of the cores outlineAIECores built from lowered templates: there is
// no air.execute or scf token left in them, and a greedy run over every core
// costs as much as the rest of the device. Their channel ops still get the
// wrap-and-stride canonicalization lowerAirExecute applies, since the tile
// indices are constants there.
void lowerAirExecuteAndScfTokens(AIE::DeviceOp d) {
  // The counting tokens the segment's copy brought into the device: their
  // acquires and releases are locks now (lowerCountingTokens).
  SmallVector<Operation *> tokens;
  d.walk([&](air::TokenAllocOp t) {
    if (t->use_empty())
      tokens.push_back(t);
  });
  for (Operation *t : tokens)
    t->erase();
  SmallVector<AIE::CoreOp> lowered;
  {
    ParkedCoreBodies parked(d);
    lowered.assign(parked.getCores().begin(), parked.getCores().end());
    lowerAirExecute(d);
    lowerScfAirTokens(d);
  }
  SmallVector<Operation *> channelOps;
  for (auto core : lowered) {
    core->removeAttr(kCoreBodyLowered);
    core.walk([&](air::ChannelInterface op) {
      channelOps.push_back(op.getOperation());
    });
  }
  if (channelOps.empty())
    return;
  RewritePatternSet patterns(d.getContext());
  air::DmaBdLimits limits =
      air::getDmaBdLimits(d.getTargetModel(), air::MemorySpace::L3);
  bool enableRepeatAtHighestDim = false;
  air::populateAIRCanonicalizeChannelWrapAndStridePatterns(
      patterns, limits, enableRepeatAtHighestDim);
  (void)applyOpPatternsGreedily(channelOps, std::move(patterns));
}

struct AllocL1BuffersPattern : public OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern<memref::AllocOp>::OpRewritePattern;

  AllocL1BuffersPattern(MLIRContext *ctx, uint64_t &bufferId)
      : OpRewritePattern(ctx), BufferId(bufferId) {}

  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &rewriter) const override {

    AIE::CoreOp core = alloc->getParentOfType<AIE::CoreOp>();
    if (!core)
      return failure();

    AIE::TileOp tile = core.getTileOp();
    if (!tile)
      return failure();

    MemRefType memrefTy = nullptr;
    memrefTy = alloc.getType();

    if (!air::isL1(memrefTy))
      return failure();

    // Read herd-local (x, y) from the aie.core attribute set at outline
    // time (RFC #1567 Stage C #3). Fall back to physical coords when the
    // attribute isn't present (e.g. cores not produced by outlineAIECores).
    int64_t herd_local_x = tile.getCol();
    int64_t herd_local_y = tile.getRow();
    if (auto idAttr =
            core->getAttrOfType<DenseI64ArrayAttr>("air.herd_local_id")) {
      auto ids = idAttr.asArrayRef();
      if (ids.size() == 2) {
        herd_local_x = ids[0];
        herd_local_y = ids[1];
      }
    }

    auto buffer = allocateBufferOp(
        BufferId, memrefTy, tile,
        alloc->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()),
        herd_local_x, herd_local_y);

    // Pass a requested bank on to the buffer; aie-assign-buffer-addresses
    // places it there.
    if (auto bank = alloc->getAttrOfType<IntegerAttr>("aie.mem_bank"))
      buffer.setMemBankAttr(rewriter.getI32IntegerAttr(bank.getInt()));

    rewriter.replaceOp(alloc, buffer->getResults());
    return success();
  }

private:
  uint64_t &BufferId;
};

struct AllocL2BuffersPattern : public OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern<memref::AllocOp>::OpRewritePattern;

  AllocL2BuffersPattern(
      MLIRContext *ctx,
      std::map<memref::AllocOp, AIE::TileLike> &memrefToTileMap,
      std::map<AIE::BufferOp, AIE::TileLike> &bufferToMemtileMap,
      uint64_t &bufferId)
      : OpRewritePattern(ctx), memrefToTileMap(memrefToTileMap),
        BufferId(bufferId), bufferToMemtileMap(bufferToMemtileMap) {}

  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &rewriter) const override {

    // L2 memref allocs should exist inside of device op but outside of core op
    AIE::DeviceOp device = alloc->getParentOfType<AIE::DeviceOp>();
    if (!device)
      return failure();
    AIE::CoreOp core = alloc->getParentOfType<AIE::CoreOp>();
    if (core)
      return failure();

    MemRefType memrefTy = nullptr;
    memrefTy = alloc.getType();

    if (!air::isL2(memrefTy))
      return failure();

    // Allocation of L2 memrefs in segment to buffer ops
    if (!memrefToTileMap.count(alloc)) {
      alloc->emitOpError("alloc not found in memrefToTileMap.");
      return failure();
    }
    AIE::TileLike tile = memrefToTileMap[alloc];
    if (!tile)
      return failure();

    auto seg = alloc->getParentOfType<air::SegmentOp>();
    int64_t col_offset = 0;
    int64_t row_offset = 0;
    if (seg) {
      auto c = seg.getColOffset();
      auto r = seg.getRowOffset();
      col_offset = c ? *c : 0;
      row_offset = r ? *r : 0;
    }
    // For unplaced memtiles (LogicalTileOp before aie-place-tiles runs)
    // tryGetCol/Row return nullopt; the buffer name suffix falls back to -1.
    int64_t tileCol = tile.tryGetCol().value_or(0);
    int64_t tileRow = tile.tryGetRow().value_or(0);
    AIE::BufferOp buffer = allocateBufferOp(
        BufferId, memrefTy, tile,
        alloc->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()),
        tileCol - col_offset, tileRow - row_offset);

    // Propagate the memtile L2 re-broadcast directive (mechanism 2: N re-reads
    // of this resident buffer per fill) onto the buffer op, the shared
    // fill/drain rendezvous that generateDmaBd / getLockForDMA read on the fill
    // (S2MM) side. This count is carried on the ALLOC and is distinct from any
    // channel-level re-feed (mechanism 1: the core-producer count on the
    // channel, applied in allocateCoreLocksPerMemcpyOp). air-to-aie skips the
    // channel re-feed for memtile producers, so the two must NOT be unified --
    // read only the alloc directive here.
    int64_t refeedN = air::getRefeedCount(alloc.getOperation());
    if (refeedN > 1)
      buffer->setAttr(air::attrs::RefeedCount,
                      rewriter.getI32IntegerAttr(refeedN));

    // Propagate the opt-out chain-lock pin from the source alloc to the
    // lowered buffer so isChainLockCandidate can exclude it. Used to keep
    // fan-out broadcast buffers (e.g. a per-column weight fan read by N
    // distinct compute cores) on the legacy counted-lock template instead of
    // the v2 daisy-chain, which over-serializes independent readers.
    if (alloc->hasAttr(air::attrs::NoChainLock))
      buffer->setAttr(air::attrs::NoChainLock, rewriter.getUnitAttr());
    for (StringRef name : {air::attrs::ChainLock, air::attrs::CountedLock,
                           air::attrs::L2BufferId})
      if (Attribute attr = alloc->getAttr(name))
        buffer->setAttr(name, attr);

    rewriter.replaceOp(alloc, buffer->getResults());
    bufferToMemtileMap[buffer] = tile;
    return success();
  }

private:
  std::map<memref::AllocOp, AIE::TileLike> &memrefToTileMap;
  uint64_t &BufferId;
  std::map<AIE::BufferOp, AIE::TileLike> &bufferToMemtileMap;
};

void allocL1Buffers(AIE::DeviceOp m, uint64_t &BufferId) {
  auto ctx = m->getContext();
  RewritePatternSet patterns(ctx);
  patterns.insert<AllocL1BuffersPattern>(ctx, BufferId);
  // Only the core allocations need visiting.
  SmallVector<Operation *> allocs;
  m.walk([&](memref::AllocOp alloc) {
    if (alloc->getParentOfType<AIE::CoreOp>())
      allocs.push_back(alloc);
  });
  if (allocs.empty())
    return;
  (void)applyOpPatternsGreedily(
      allocs, std::move(patterns),
      GreedyRewriteConfig().setStrictness(GreedyRewriteStrictness::AnyOp));
}

bool areReferencedByTheSameAIRChannel(Value memref_a, Value memref_b) {
  for (auto user_a : memref_a.getUsers()) {
    for (auto user_b : memref_b.getUsers()) {
      auto chan_user_a = dyn_cast_if_present<air::ChannelInterface>(user_a);
      auto chan_user_b = dyn_cast_if_present<air::ChannelInterface>(user_b);
      if (!chan_user_a || !chan_user_b)
        continue;
      if (chan_user_a.getChanName().str() != chan_user_b.getChanName().str())
        continue;
      if (chan_user_a.getIndices().size() != chan_user_b.getIndices().size())
        continue;

      bool hasIdenticalIndices = true;
      for (unsigned i = 0; i < chan_user_a.getIndices().size(); i++) {
        if (*getConstantIntValue(chan_user_a.getIndices()[i]) !=
            *getConstantIntValue(chan_user_b.getIndices()[i]))
          hasIdenticalIndices = false;
      }
      if (hasIdenticalIndices)
        return true;
    }
  }
  return false;
}

void L2MemrefToMemTileMap(
    AIE::DeviceOp m,
    std::map<memref::AllocOp, AIE::TileLike> &memrefToMemTileMap) {
  std::vector<memref::AllocOp> allocs;
  m.walk([&](memref::AllocOp alloc) {
    if (air::isL2(llvm::cast<MemRefType>(alloc.getMemref().getType()))) {
      allocs.push_back(alloc);
    }
  });
  std::vector<AIE::TileLike> memtiles = getMemtilesFromDeviceOp(m);
  if (memtiles.empty()) {
    if (!allocs.empty())
      m.emitWarning("L2 memrefs present but no memtiles available; skipping "
                    "memtile placement");
    return;
  }

  // First stage in memref placement: grouping memrefs referenced by the same
  // air.channel.
  SmallVector<SmallVector<memref::AllocOp>> memref_buckets;
  // `air.memtile_col` pins an L2 buffer to a physical memtile column (see
  // AIRToAIESchedulingUtils.cpp). Two deliberate differences: (1) it is carried
  // on the memref.alloc rather than the channel decl, because L2 placement
  // buckets are keyed by alloc; (2) it is hint-only (an invalid column warns
  // and falls through) rather than a hard error, because a memtile column that
  // exists on one target may not on another and the hint should stay portable.
  // Caveat: it is a discardable attr on memref.alloc, so set it late (after
  // air-dependency) — earlier rewrites that reconstruct allocs may drop it.
  // Returns the user-pinned col for an alloc if it carries
  // `air.memtile_col`, else -1.
  auto allocPinCol = [](memref::AllocOp a) -> int {
    if (auto attr = a->getAttrOfType<IntegerAttr>(air::attrs::MemtileCol))
      return static_cast<int>(attr.getInt());
    return -1;
  };
  // True iff `alloc` shares an air.channel with any member of `bucket`.
  auto sharesChannelWithBucket = [&](ArrayRef<memref::AllocOp> bucket,
                                     memref::AllocOp alloc) {
    for (auto bucket_elem : bucket)
      if (areReferencedByTheSameAIRChannel(alloc.getMemref(),
                                           bucket_elem.getMemref()))
        return true;
    return false;
  };
  // True iff `allocPin` (a valid pin, i.e. >= 0) conflicts with a distinct pin
  // already present in `bucket`.
  auto bucketHasConflictingPin = [&](ArrayRef<memref::AllocOp> bucket,
                                     int allocPin) {
    for (auto other : bucket) {
      int otherPin = allocPinCol(other);
      if (otherPin >= 0 && otherPin != allocPin)
        return true;
    }
    return false;
  };
  // The column of the cores that put into (true) or get from (false) each
  // channel: -2 if they are in several columns. Nothing below moves a channel
  // op or a core, so one walk serves every query.
  std::optional<llvm::DenseMap<std::pair<StringRef, int>, int>> coreCols;
  auto otherSideCoreCol = [&](StringRef channelName, bool weAreThePut) -> int {
    if (!coreCols) {
      coreCols.emplace();
      m.walk([&](AIE::CoreOp core) {
        auto tile =
            dyn_cast_if_present<AIE::TileOp>(core.getTile().getDefiningOp());
        if (!tile)
          return;
        int c = tile.getCol();
        core.walk([&](air::ChannelInterface chIf) {
          auto [it, fresh] = coreCols->try_emplace(
              {chIf.getChanName(), int(isa<air::ChannelPutOp>(*chIf))}, c);
          if (!fresh && it->second != c)
            it->second = -2;
        });
      });
    }
    auto it = coreCols->find({channelName, int(!weAreThePut)});
    return it == coreCols->end() || it->second < 0 ? -1 : it->second;
  };
  // The column of the cores on the far side of `alloc`'s channels, if they
  // agree on one; -1 otherwise.
  auto allocCoreCol = [&](memref::AllocOp alloc) -> int {
    int consensus = -1;
    for (auto user : alloc.getMemref().getUsers()) {
      auto ch = dyn_cast_if_present<air::ChannelInterface>(user);
      if (!ch)
        continue;
      int cand =
          otherSideCoreCol(ch.getChanName(), isa<air::ChannelPutOp>(*ch));
      if (cand < 0)
        continue;
      if (consensus == -1)
        consensus = cand;
      else if (consensus != cand)
        return -1;
    }
    return consensus;
  };
  // The pin of `bucket`, if any member carries one; -1 otherwise.
  auto bucketPinCol = [&](ArrayRef<memref::AllocOp> bucket) -> int {
    for (auto other : bucket)
      if (allocPinCol(other) >= 0)
        return allocPinCol(other);
    return -1;
  };
  auto placeMemrefInSharedBucket =
      [&](SmallVector<SmallVector<memref::AllocOp>> &memref_buckets,
          memref::AllocOp alloc) {
        int allocPin = allocPinCol(alloc);
        for (auto &bucket : memref_buckets) {
          if (!sharesChannelWithBucket(bucket, alloc))
            continue;
          // Pin-aware bucketing: if the alloc carries an air.memtile_col pin
          // distinct from any pin already in this bucket, skip it (don't
          // merge) and keep scanning — the alloc may still share a channel
          // with a different, pin-compatible bucket. Refusing the merge is
          // what makes MT->MT hops expressible: two L2 buffers sharing one
          // channel (the hop's intermediate) end up in DIFFERENT buckets, so
          // the shared channel becomes a real cross-memtile flow.
          if (allocPin >= 0 && bucketHasConflictingPin(bucket, allocPin))
            continue;
          // Likewise an unpinned buffer whose own cores sit in another column
          // than a pin: it is the near end of a hop to the pinned buffer
          // (cores -> this buffer -> the pinned one), so it stays with its
          // cores rather than crowding the pinned memtile with their flows --
          // whichever of the two is visited first.
          auto awayFromPin = [&](memref::AllocOp unpinned, int pin) {
            int own = allocCoreCol(unpinned);
            return pin >= 0 && own >= 0 && own != pin;
          };
          if (allocPin < 0 && awayFromPin(alloc, bucketPinCol(bucket)))
            continue;
          if (allocPin >= 0 && llvm::any_of(bucket, [&](memref::AllocOp o) {
                return allocPinCol(o) < 0 && awayFromPin(o, allocPin);
              }))
            continue;
          bucket.push_back(alloc);
          return true;
        }
        return false;
      };
  for (auto alloc : allocs) {
    if (!placeMemrefInSharedBucket(memref_buckets, alloc)) {
      memref_buckets.push_back(SmallVector<memref::AllocOp>{alloc});
    }
  }
  // Second stage in memref placement: try column-affinity assignment, but
  // fall back to round-robin when any one column would be saturated.
  //
  // Col-affinity (preferred): each bucket targets the column of its
  // consumer core. Memtile LTO at col X holds buckets whose consumer
  // herds are at col X. The placer with merge-logical-tiles=false lands
  // each col-hinted LTO at its physical memtile, so round-trip
  // core->memtile flow stays intra-column. Avoids the matmul_i8
  // Triton-XDNA#50 pathfinder latency regression from cross-col flows.
  //
  // Saturation fallback: when all consumer herds share one column (e.g.
  // flash_attention with 6 herds all defaulting to col 0), concentrating
  // every bucket onto a single memtile exhausts its 16-lock budget. If
  // any column would receive more buckets than one memtile can hold,
  // revert to round-robin across the full LTO pool.
  const auto &targetModel = m.getTargetModel();
  auto colHasMemTile = [&](int col) {
    if (col < 0 || col >= targetModel.columns())
      return false;
    for (int row = 0; row < targetModel.rows(); row++)
      if (targetModel.isMemTile(col, row))
        return true;
    return false;
  };
  auto deriveBucketCol = [&](ArrayRef<memref::AllocOp> bucket) -> int {
    int consensus = -1;
    for (auto alloc : bucket) {
      for (auto user : alloc.getMemref().getUsers()) {
        auto ch = dyn_cast_if_present<air::ChannelInterface>(user);
        if (!ch)
          continue;
        bool weArePut = isa<air::ChannelPutOp>(*ch);
        int cand = otherSideCoreCol(ch.getChanName(), weArePut);
        if (cand < 0)
          continue;
        if (consensus == -1)
          consensus = cand;
        else if (consensus != cand)
          return -1;
      }
    }
    return colHasMemTile(consensus) ? consensus : -1;
  };
  // Resolve the single valid pin for a bucket. Invalid columns (no memtile in
  // the target) warn and fall through. The conflict branch is a defensive net:
  // placeMemrefInSharedBucket already refuses to merge allocs carrying distinct
  // pins, so a bucket normally holds at most one distinct valid pin.
  auto deriveBucketPin = [&](ArrayRef<memref::AllocOp> bucket) -> int {
    int pinned = -1;
    for (auto alloc : bucket) {
      int col = allocPinCol(alloc);
      if (col < 0)
        continue;
      if (!colHasMemTile(col)) {
        alloc->emitWarning("air.memtile_col=")
            << col << " has no memtile in target; ignoring";
        continue;
      }
      if (pinned == -1)
        pinned = col;
      else if (pinned != col)
        alloc->emitWarning("air.memtile_col=")
            << col << " conflicts with bucket pin=" << pinned << "; ignoring";
    }
    return pinned;
  };

  // Derive pins once here (deriveBucketPin emits warnings), then reuse the
  // cached value on every downstream path so each invalid/conflicting pin is
  // diagnosed exactly once.
  SmallVector<int> bucketCols, bucketPins;
  bucketCols.reserve(memref_buckets.size());
  bucketPins.reserve(memref_buckets.size());
  llvm::DenseMap<int, int> colDemand;
  for (auto &bucket : memref_buckets) {
    int col = deriveBucketCol(bucket);
    int pin = deriveBucketPin(bucket);
    bucketPins.push_back(pin);
    if (pin >= 0)
      col = pin;
    bucketCols.push_back(col);
    // Only affinity-derived cols feed the saturation trigger. A user pin is an
    // explicit request that is honored on both branches, so it must not push
    // the module into the saturation fallback and thereby perturb the
    // placement of unrelated, unpinned buckets.
    if (pin < 0 && col >= 0)
      colDemand[col]++;
  }

  // Saturation check: col-affinity is only safe when each column would
  // receive at most one bucket. With more, downstream allocation tends
  // to ping-pong L1 buffers to keep up with the concentrated L2->L1 flow
  // (9 buckets across 3 cols → col 0
  // gets 5-6 buckets → L1 doubled to 6 buffers on tile (1,2) → 65536B,
  // over the 64KB budget). Fall back to round-robin across the full LTO
  // pool to match the pre-Path-B distribution that flash_attention
  // relied on, while still keeping the matvec case (1 bucket per col)
  // on the col-affinity path.
  constexpr int kBucketsPerMemtileBudget = 1;
  bool saturated = false;
  for (auto &kv : colDemand)
    if (kv.second > kBucketsPerMemtileBudget) {
      saturated = true;
      break;
    }

  // Hoisted out of the col-affinity branch so the saturation branch can
  // also honor user pins via findOrCreateLtoForCol.
  OpBuilder builder(m);
  builder.setInsertionPointToStart(m.getBody());
  for (auto &o : m.getBody()->getOperations()) {
    if (isa<AIE::TileOp, AIE::LogicalTileOp>(o))
      builder.setInsertionPointAfter(&o);
    else
      break;
  }
  llvm::DenseMap<int, AIE::TileLike> colToMemtile;
  llvm::SmallPtrSet<Operation *, 8> claimedLtos;
  auto findOrCreateLtoForCol = [&](int col) -> AIE::TileLike {
    auto it = colToMemtile.find(col);
    if (it != colToMemtile.end())
      return it->second;
    for (auto memtile : memtiles) {
      if (claimedLtos.contains(memtile.getOperation()))
        continue;
      auto preLto = dyn_cast<AIE::LogicalTileOp>(memtile.getOperation());
      if (!preLto || preLto.getCol().has_value())
        continue;
      preLto.setColAttr(builder.getI32IntegerAttr(col));
      claimedLtos.insert(memtile.getOperation());
      colToMemtile[col] = memtile;
      return memtile;
    }
    auto newLto = AIE::LogicalTileOp::create(
        builder, m.getLoc(), AIE::AIETileType::MemTile,
        /*col=*/builder.getI32IntegerAttr(col),
        /*row=*/IntegerAttr());
    AIE::TileLike tl = newLto;
    memtiles.push_back(tl);
    claimedLtos.insert(newLto.getOperation());
    colToMemtile[col] = tl;
    return tl;
  };

  if (saturated) {
    // Honor user pins even under saturation: pinned buckets route through
    // findOrCreateLtoForCol so they land on their requested col; unpinned
    // buckets distribute via the existing per-shape / global round-robin.
    auto bucketShape = [](SmallVectorImpl<memref::AllocOp> &bucket) -> Type {
      return bucket.empty() ? Type() : bucket.front().getMemref().getType();
    };
    llvm::DenseMap<Type, int> shapeCount;
    for (auto &bucket : memref_buckets)
      shapeCount[bucketShape(bucket)]++;
    llvm::DenseMap<Type, int> perShapeCounter;
    int globalCounter = 0;
    for (size_t i = 0; i < memref_buckets.size(); i++) {
      int pin = bucketPins[i];
      if (pin < 0)
        continue;
      AIE::TileLike memtile = findOrCreateLtoForCol(pin);
      for (auto bucket_elem : memref_buckets[i])
        memrefToMemTileMap[bucket_elem] = memtile;
    }
    // Unpinned buckets go to the memtiles no pin claimed. A pinned memtile
    // serves the herds of its column, which in a device shared by several
    // segments may belong to another segment.
    SmallVector<AIE::TileLike> pool;
    for (auto memtile : memtiles)
      if (!claimedLtos.contains(memtile.getOperation()))
        pool.push_back(memtile);
    if (pool.empty())
      pool.assign(memtiles.begin(), memtiles.end());
    for (size_t i = 0; i < memref_buckets.size(); i++) {
      auto &bucket = memref_buckets[i];
      if (bucketPins[i] >= 0)
        continue;
      Type shape = bucketShape(bucket);
      int slot =
          (shapeCount[shape] > 1) ? perShapeCounter[shape]++ : globalCounter++;
      auto memtile = pool[slot % pool.size()];
      for (auto bucket_elem : bucket)
        memrefToMemTileMap[bucket_elem] = memtile;
    }
    return;
  }

  // Col-affinity assignment: hint pre-emitted LTOs to derived cols and
  // share one LTO per col. Spill over to round-robin for unhinted buckets.

  SmallVector<size_t> unhintedBuckets;
  for (size_t i = 0; i < memref_buckets.size(); i++) {
    if (bucketCols[i] < 0) {
      unhintedBuckets.push_back(i);
      continue;
    }
    AIE::TileLike memtile = findOrCreateLtoForCol(bucketCols[i]);
    for (auto bucket_elem : memref_buckets[i])
      memrefToMemTileMap[bucket_elem] = memtile;
  }
  int rr = 0;
  for (size_t bi : unhintedBuckets) {
    AIE::TileLike memtile = nullptr;
    for (auto m2 : memtiles) {
      if (!claimedLtos.contains(m2.getOperation())) {
        memtile = m2;
        claimedLtos.insert(m2.getOperation());
        break;
      }
    }
    if (!memtile) {
      memtile = memtiles[rr % memtiles.size()];
      rr++;
    }
    for (auto bucket_elem : memref_buckets[bi])
      memrefToMemTileMap[bucket_elem] = memtile;
  }
}

void allocL2Buffers(AIE::DeviceOp m,
                    std::map<AIE::BufferOp, AIE::TileLike> &bufferToMemtileMap,
                    uint64_t &BufferId) {
  auto ctx = m->getContext();
  RewritePatternSet patterns(ctx);
  if (m.getTargetModel().getNumMemTileRows()) {
    std::map<memref::AllocOp, AIE::TileLike> memrefToTileMap;
    L2MemrefToMemTileMap(m, memrefToTileMap);
    patterns.insert<AllocL2BuffersPattern>(ctx, memrefToTileMap,
                                           bufferToMemtileMap, BufferId);
    // L2 allocs sit outside the cores, whose bodies make up most of the
    // device; leave those out of the worklist.
    SmallVector<Operation *> ops;
    m.getBody()->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<AIE::CoreOp>(op))
        return WalkResult::skip();
      ops.push_back(op);
      return WalkResult::advance();
    });
    (void)applyOpPatternsGreedily(
        ops, std::move(patterns),
        GreedyRewriteConfig()
            .setScope(&m.getRegion())
            .setStrictness(GreedyRewriteStrictness::AnyOp));
  }

  // Remove L2 temporary buffer allocs now that
  // allocation is complete.
  SmallVector<AIE::BufferOp> buffers;
  m.walk([&](AIE::BufferOp buffer) {
    auto name = buffer.getSymName();
    if (!name)
      return;
    if (name->starts_with("__L2_tmp"))
      buffers.push_back(buffer);
  });
  for (auto b : buffers)
    b.erase();
}

struct LowerAIRChannelsPattern : public OpRewritePattern<air::ChannelOp> {
  using OpRewritePattern<air::ChannelOp>::OpRewritePattern;

  LowerAIRChannelsPattern(
      MLIRContext *ctx, ShimTileAllocator &shimTileAlloc,
      std::map<AIE::BufferOp, AIE::TileLike> &bufferToMemtileMap,
      std::map<Operation *, AIE::ObjectFifoCreateOp> &linksToComplete)
      : OpRewritePattern(ctx), shimTileAlloc(shimTileAlloc),
        bufferToMemtileMap(bufferToMemtileMap),
        linksToComplete(linksToComplete) {}

  LogicalResult matchAndRewrite(air::ChannelOp channel,
                                PatternRewriter &rewriter) const override {
    auto device = channel->getParentOfType<AIE::DeviceOp>();
    auto ctx = device->getContext();
    if (!device)
      return failure();

    // SpecializeChannelBundlePattern should have removed them
    if (channel.getBundleSize() > 1)
      return failure();

    AIE::AIEObjectFifoType datatype;
    std::vector<air::ChannelPutOp> channelPuts =
        getChannelPutOpThroughSymbol(channel, device);
    std::vector<air::ChannelGetOp> channelGets =
        getChannelGetOpThroughSymbol(channel, device);

    // keep track of potential LinkOp
    bool linkToComplete =
        false; // track if objFifo has to be added to linksToComplete
    bool linkFound = false; // all ends of a link have been found
    Operation *endOfLink;   // one end of a link

    // put/get come in pairs, if one is missing then it's L3
    Value producerTile;
    if (channelPuts.size() > 0) {
      if (channelPuts.size() > 1)
        return channel.emitOpError(
            "channel lowering currently does not support many-to-one/many");
      auto res = findChannelPutGetTile<air::ChannelPutOp>(
          channelPuts[0], &producerTile, &datatype);
      if (res.failed())
        return res;

      // check if this put is linked to a get from another channel
      BaseMemRefType memref =
          llvm::cast<BaseMemRefType>(channelPuts[0].getMemref().getType());
      if (air::isL2(memref)) {
        if (linksToComplete.find(channelPuts[0].getOperation()) !=
            linksToComplete.end()) {
          endOfLink = channelPuts[0].getOperation();
          linkFound = true;
        } else {
          AIE::BufferOp buff = dyn_cast_if_present<AIE::BufferOp>(
              channelPuts[0].getMemref().getDefiningOp());
          for (auto user : buff->getUsers()) {
            if (auto pairedGet = dyn_cast_if_present<air::ChannelGetOp>(user)) {
              endOfLink = pairedGet.getOperation();
              linkToComplete = true;
            }
          }
        }
      }
    } else {
      // put from L3
      producerTile =
          shimTileAlloc.getShimTile(rewriter, device, channel.getName().str());
    }

    // put/get come in pairs, if one is missing then it's L3
    std::vector<Value> consumers;
    Value consumerTile;
    if (channelGets.size() > 1 && !channel.isBroadcast())
      return channel.emitOpError("has multiple gets but no broadcast shape");

    int expectedGets = channel.isBroadcast() ? channel.getBroadcastNum() : 1;
    for (auto get : channelGets) {
      auto res = findChannelPutGetTile<air::ChannelGetOp>(get, &consumerTile,
                                                          &datatype);
      if (res.failed())
        return res;
      consumers.push_back(consumerTile);

      // check if this get is linked to a put from another channel
      BaseMemRefType memref =
          llvm::cast<BaseMemRefType>(get.getMemref().getType());
      if (air::isL2(memref)) {
        if (linksToComplete.find(get.getOperation()) != linksToComplete.end()) {
          endOfLink = get.getOperation();
          linkFound = true;
        } else {
          AIE::BufferOp buff = dyn_cast_if_present<AIE::BufferOp>(
              get.getMemref().getDefiningOp());
          for (auto user : buff->getUsers()) {
            if (auto pairedPut = dyn_cast_if_present<air::ChannelPutOp>(user)) {
              endOfLink = pairedPut.getOperation();
              linkToComplete = true;
            }
          }
        }
      }
    }
    for (int i = 0; i < expectedGets - (int)channelGets.size(); i++) {
      // get from L3
      consumerTile =
          shimTileAlloc.getShimTile(rewriter, device, channel.getName().str());
      consumers.push_back(consumerTile);
    }

    if (!datatype)
      return failure();

    // create objFifo. Path B emits MemTile (and ShimNOC) as
    // aie.logical_tile, and those LTOs can sit anywhere in the device body
    // (e.g. after the cores) once the __L2_tmp anchor buffers are erased
    // and the greedy rewriter has reordered things. Hoist any out-of-order
    // tile-likes to the front of the body so the producer/consumer tile
    // operands always dominate the objfifo, then insert the objfifo right
    // after the last tile-like op.
    Block *body = device.getBody();
    Operation *firstNonTile = nullptr;
    SmallVector<Operation *> tilesToHoist;
    for (auto &op : *body) {
      if (!isa<AIE::TileOp, AIE::LogicalTileOp>(op)) {
        if (!firstNonTile)
          firstNonTile = &op;
      } else if (firstNonTile) {
        tilesToHoist.push_back(&op);
      }
    }
    for (auto *t : tilesToHoist)
      t->moveBefore(firstNonTile);

    rewriter.setInsertionPointToStart(body);
    for (auto &op : body->getOperations()) {
      if (isa<AIE::TileOp, AIE::LogicalTileOp>(op))
        rewriter.setInsertionPointAfter(&op);
      else
        break;
    }
    AIE::ObjectFifoCreateOp objFifo = createObjectFifo(
        rewriter, datatype, producerTile, consumers,
        channel.getBufferResources(), "air_" + channel.getName().str());

    // if this channel's get is linked with another put, register it
    if (linkToComplete)
      linksToComplete[endOfLink] = objFifo;
    // once the corresponding objFifo has been made, complete the link
    if (linkFound) {
      AIE::ObjectFifoCreateOp producerFifo = linksToComplete[endOfLink];
      if (isa<air::ChannelGetOp>(endOfLink))
        AIE::ObjectFifoLinkOp::create(
            rewriter, rewriter.getUnknownLoc(),
            rewriter.getArrayAttr({SymbolRefAttr::get(ctx, objFifo.name())}),
            rewriter.getArrayAttr(
                {SymbolRefAttr::get(ctx, producerFifo.name())}),
            rewriter.getArrayAttr({}), rewriter.getArrayAttr({}));
      else
        AIE::ObjectFifoLinkOp::create(
            rewriter, rewriter.getUnknownLoc(),
            rewriter.getArrayAttr(
                {SymbolRefAttr::get(ctx, producerFifo.name())}),
            rewriter.getArrayAttr({SymbolRefAttr::get(ctx, objFifo.name())}),
            rewriter.getArrayAttr({}), rewriter.getArrayAttr({}));
    }

    // replace put/get and any associated memref alloc/dealloc
    llvm::SmallSet<Operation *, 2> erased_deallocs;
    llvm::SmallSet<Operation *, 2> erased_allocs;
    for (auto put : channelPuts) {
      rewriteChannelAllocs<air::ChannelPutOp>(
          rewriter, put, objFifo, AIE::ObjectFifoPort::Produce, erased_allocs);
      rewriteChannelDeallocs<air::ChannelPutOp>(rewriter, put, objFifo,
                                                AIE::ObjectFifoPort::Produce,
                                                erased_deallocs);
      // clear any dependence to put
      if (put.getAsyncToken()) {
        for (auto u : put.getAsyncToken().getUsers()) {
          if (auto async_u = dyn_cast_if_present<air::AsyncOpInterface>(u))
            air::eraseAsyncDependencyFromAsyncOp(async_u, put.getAsyncToken());
          // TODO: complete else: account for scf.for and scf.parallel users
        }
      }
    }
    for (auto get : channelGets) {
      rewriteChannelAllocs<air::ChannelGetOp>(
          rewriter, get, objFifo, AIE::ObjectFifoPort::Consume, erased_allocs);
      rewriteChannelDeallocs<air::ChannelGetOp>(rewriter, get, objFifo,
                                                AIE::ObjectFifoPort::Consume,
                                                erased_deallocs);
      // clear any dependence to get
      if (get.getAsyncToken()) {
        for (auto u : get.getAsyncToken().getUsers()) {
          if (auto async_u = dyn_cast_if_present<air::AsyncOpInterface>(u))
            air::eraseAsyncDependencyFromAsyncOp(async_u, get.getAsyncToken());
          // TODO: complete else: account for scf.for and scf.parallel users
        }
      }
    }
    // erase dangling deallocs
    for (auto o : erased_deallocs)
      rewriter.eraseOp(o);
    // erase channel puts and gets
    for (auto get : channelGets)
      rewriter.eraseOp(get);
    for (auto put : channelPuts)
      rewriter.eraseOp(put);
    // erase the channel
    rewriter.eraseOp(channel);
    // erase dangling allocs
    for (auto o : erased_allocs)
      if (o->use_empty())
        rewriter.eraseOp(o);
    return success();
  }

private:
  // find AIE cores and their tiles based on memory hierarchy levels
  template <typename MyOp>
  LogicalResult findChannelPutGetTile(MyOp op, Value *tile,
                                      AIE::AIEObjectFifoType *datatype) const {
    MemRefType memref = llvm::cast<MemRefType>(op.getMemref().getType());
    auto mem_space = air::getMemorySpace(memref);
    *datatype = AIE::AIEObjectFifoType::get(
        MemRefType::get(memref.getShape(), memref.getElementType()));
    if (mem_space == air::MemorySpace::L1) {
      AIE::CoreOp core = op->template getParentOfType<AIE::CoreOp>();
      if (!core)
        return op.emitOpError("could not retrieve core for channel put/get op");
      *tile = core.getTileOp();
      return success();
    } else if (mem_space == air::MemorySpace::L2) {
      if (bufferToMemtileMap.find(dyn_cast_if_present<AIE::BufferOp>(
              op.getMemref().getDefiningOp())) != bufferToMemtileMap.end()) {
        AIE::TileLike memtile =
            bufferToMemtileMap[dyn_cast_if_present<AIE::BufferOp>(
                op.getMemref().getDefiningOp())];
        *tile = memtile->getResult(0);
      } else {
        return op.emitOpError("missing L2 alloc");
      }
      return success();
    } else {
      op->print(llvm::errs(), OpPrintingFlags().useLocalScope());
      llvm::errs() << "\n";
      op.getMemref().print(llvm::errs(), OpPrintingFlags().useLocalScope());
      llvm::errs() << "\n";
      return op.emitOpError("unsupported memory space");
    }
  }

  AIE::ObjectFifoCreateOp createObjectFifo(OpBuilder &builder,
                                           AIE::AIEObjectFifoType datatype,
                                           Value prodTile,
                                           const std::vector<Value> &consTile,
                                           int depth, StringRef name) const {
    // Create empty dimension arrays for each consumer to satisfy the
    // dimensionsFromStreamPerConsumer attribute size requirement.
    SmallVector<AIE::BDDimLayoutArrayAttr> dimsFromStreamPerConsumer;
    for (size_t i = 0; i < consTile.size(); i++) {
      dimsFromStreamPerConsumer.push_back(
          AIE::BDDimLayoutArrayAttr::get(builder.getContext(), {}));
    }
    AIE::ObjectFifoCreateOp fifo = AIE::ObjectFifoCreateOp::create(
        builder, builder.getUnknownLoc(), builder.getStringAttr(name), prodTile,
        consTile, builder.getIntegerAttr(builder.getI32Type(), depth), datatype,
        /*dimensionsToStream=*/{},
        /*dimensionsFromStreamPerConsumer=*/dimsFromStreamPerConsumer);
    return fifo;
  }

  template <typename MyOp>
  void
  rewriteChannelAllocs(PatternRewriter &rewriter, MyOp op,
                       AIE::ObjectFifoCreateOp objFifo,
                       AIE::ObjectFifoPort port,
                       llvm::SmallSet<Operation *, 2> &erased_allocs) const {
    BaseMemRefType memref = cast<BaseMemRefType>(op.getMemref().getType());
    if (air::isL2(memref)) {
      // add alloc to list of ops to erase
      erased_allocs.insert(op.getMemref().getDefiningOp());
      return;
    }

    AIE::AIEObjectFifoType ofTy =
        cast<AIE::AIEObjectFifoType>(objFifo.getElemType());
    auto elementType = ofTy.getElementType();

    // objectfifo.acquire returns the objects themselves, one result per
    // acquired object, so a single-object acquire is one memref result and
    // there is no subview to index into.
    rewriter.setInsertionPoint(&op->getBlock()->front());
    AIE::ObjectFifoAcquireOp producerAcq = AIE::ObjectFifoAcquireOp::create(
        rewriter, rewriter.getUnknownLoc(), TypeRange{elementType},
        AIE::ObjectFifoPortAttr::get(rewriter.getContext(), port),
        objFifo.getName());

    // replace uses of alloc with result of acquire
    if (auto a = dyn_cast_if_present<memref::AllocOp>(
            op.getMemref().getDefiningOp()))
      rewriter.replaceOpWithNewOp<UnrealizedConversionCastOp>(
          a.getOperation(), a.getType(), producerAcq.getObjects().front());
  }

  template <typename MyOp>
  void rewriteChannelDeallocs(
      PatternRewriter &rewriter, MyOp op, AIE::ObjectFifoCreateOp objFifo,
      AIE::ObjectFifoPort port,
      llvm::SmallSet<Operation *, 2> &erased_deallocs) const {
    BaseMemRefType memref =
        llvm::cast<BaseMemRefType>(op.getMemref().getType());
    if (air::isL2(memref)) {
      return;
    }
    for (auto u : op.getMemref().getDefiningOp()->getUsers()) {
      if (auto dealloc = dyn_cast_if_present<memref::DeallocOp>(u)) {
        rewriter.setInsertionPoint(&op->getBlock()->back());
        AIE::ObjectFifoReleaseOp::create(
            rewriter, dealloc->getLoc(),
            AIE::ObjectFifoPortAttr::get(rewriter.getContext(), port),
            objFifo.getName(), 1);
        // Delete ops at the end of the rewrite pattern to avoid repeatedly
        // deleting the same op
        erased_deallocs.insert(dealloc.getOperation());
      }
    }
  }

  ShimTileAllocator &shimTileAlloc;
  std::map<AIE::BufferOp, AIE::TileLike> &bufferToMemtileMap;
  std::map<Operation *, AIE::ObjectFifoCreateOp> &linksToComplete;
};

// This function replaces ChannelPutOp/ChannelGetOp with AIE_CreateObjectFifoOps
// and with ObjectFifoAcquireOp<Producer/Consumer>. It also erases memref allocs
// as the objFifo lowering allocates its own memory. It replaces the associated
// memref deallocs with ObjectFifoReleaseOps.
LogicalResult
lowerAIRChannels(AIE::DeviceOp &d, ShimTileAllocator &s,
                 std::map<AIE::BufferOp, AIE::TileLike> &bufferToMemtileMap) {
  auto ctx = d->getContext();
  RewritePatternSet patterns(ctx);
  std::map<Operation *, AIE::ObjectFifoCreateOp> linksToComplete;
  patterns.insert<LowerAIRChannelsPattern>(ctx, s, bufferToMemtileMap,
                                           linksToComplete);
  (void)applyPatternsGreedily(d, std::move(patterns));
  // Leave shim LTOs unresolved here. Downstream `aie-place-tiles` (invoked
  // from aircc after air-merge-unrolled-devices) sees the full set of
  // aie.objectfifo connections and resolves shim/memtile LTOs together via
  // the same Adjacency-driven placer that mlir-aie's native ObjectFifo
  // flow uses. Doing it in-AIR with SequentialPlacer would lose that
  // objfifo-aware placement context.
  return success();
}

struct SpecializeChannelBundlePattern
    : public OpRewritePattern<air::ChannelOp> {
  using OpRewritePattern<air::ChannelOp>::OpRewritePattern;

  SpecializeChannelBundlePattern(
      MLIRContext *ctx, std::map<std::string, std::string> &chan_to_chan_map,
      const air::DmaBdLimits &limits)
      : OpRewritePattern(ctx), chan_to_chan_map(chan_to_chan_map),
        limits(limits) {}

  LogicalResult matchAndRewrite(air::ChannelOp channel,
                                PatternRewriter &rewriter) const override {

    auto device = channel->getParentOfType<AIE::DeviceOp>();
    if (!device)
      return failure();

    if (channel.getBundleSize() <= 1)
      return failure();

    // mmio channels are handled directly by lowerAIRMMIOChannelOps, which
    // matches host-side puts to per-core gets by constant index across the
    // full bundle. Splitting the bundle here would orphan the original
    // host-side puts (they sit outside the device, where this pattern's
    // rewrites don't reach), leaving them to fail later as
    // "no matching device-side air.channel.get".
    if (channel.getChannelType() == "npu_mmio")
      return failure();

    std::vector<air::ChannelPutOp> channelPuts =
        getChannelPutOpThroughSymbol(channel, device);
    std::vector<air::ChannelGetOp> channelGets =
        getChannelGetOpThroughSymbol(channel, device);
    // Core stream ends are split along with the puts and gets. A stream end
    // takes the bundle element its indices name in the bundle's dimensions
    // and keeps its indices in the broadcast dimensions, which pick its
    // destination within the split channel's broadcast.
    auto bundleSize = extractFromIntegerArrayAttr<int64_t>(channel.getSize());
    SmallVector<std::pair<Operation *, unsigned>> streamEnds;
    for (bool puts : {true, false})
      for (Operation *end : getChannelEnds(channel, puts, device)) {
        if (!air::isCoreStreamEnd(end))
          continue;
        auto indices = air::convertVecOfConstIndexToVecOfUInt(
            cast<air::ChannelEndInterface>(end).getIndices());
        if (indices.size() != bundleSize.size())
          return end->emitOpError("core stream end's channel indices are not "
                                  "compile-time constants");
        unsigned element = 0;
        for (auto [idx, size] : llvm::zip(indices, bundleSize)) {
          unsigned i = size > 1 ? idx : 0;
          if (i >= size)
            return end->emitOpError("core stream end's channel index ")
                   << idx << " is out of the bundle's range " << size;
          element = element * size + i;
        }
        streamEnds.push_back({end, element});
      }

    // Walk through each element in a channel bundle
    SmallVector<std::string> splitNames;
    auto bundle_size = extractFromIntegerArrayAttr<int64_t>(channel.getSize());
    auto bundle_size_stdvec = convertToStdVec(bundle_size);
    for (unsigned iter = 0; iter < (unsigned)channel.getBundleSize(); iter++) {
      rewriter.setInsertionPoint(channel);
      auto cname = air::createChannelName(device.getOperation());
      splitNames.push_back(cname);
      // Add chan name to chan name map
      chan_to_chan_map[cname] = channel.getName().str();
      SmallVector<int64_t, 2> channel_sizes = {1, 1};
      auto new_chan = air::ChannelOp::create(
          rewriter, channel->getLoc(), cname,
          rewriter.getI64ArrayAttr(channel_sizes), channel.getChannelType());
      if (channel->hasAttr("broadcast_shape")) {
        auto broadcast_shape = specializeBroadcastShape(rewriter, channel);
        new_chan->setAttr("broadcast_shape",
                          rewriter.getArrayAttr(ArrayRef(broadcast_shape)));
      }
      // Propagate DMA-steering markers (incl. user-pinned packet_ids and
      // keep_pkt_header) onto each split channel: flow creation only sees the
      // split channels, so without this, indexed/convergent packet channels
      // fall back to auto-assigned consecutive ids, which alias under the
      // switchbox arbiter's binary-mask matching and deadlock. Routed through
      // the single-source-of-truth helper so this copy site stays in sync with
      // the marker set.
      air::copyChannelSteeringAttrs(channel, new_chan);
      if (auto pins =
              channel->getAttrOfType<ArrayAttr>(air::attrs::ShimDmaChannel)) {
        if (pins.size() != (size_t)channel.getBundleSize())
          return channel->emitOpError("air.shim_dma_channel has ")
                 << pins.size() << " entries for a bundle of "
                 << channel.getBundleSize();
        new_chan->setAttr(air::attrs::ShimDmaChannel, pins[iter]);
      }
      std::vector<unsigned> position =
          air::getMDVectorFromIterator(bundle_size_stdvec, iter);
      // keep_pkt_header is per-flow: only the split whose GET lands at offset 0
      // keeps the header (it becomes the single routing header); the others
      // strip it. But every split must still skip the static producer-BD stamp
      // (the kernel already wrote the header), so mark all splits with
      // SrcWritesPktHeader and drop KeepPktHeader (copied onto all splits
      // above) from the non-offset-0 ones.
      if (new_chan->hasAttr(air::attrs::KeepPktHeader)) {
        new_chan->setAttr(air::attrs::SrcWritesPktHeader,
                          rewriter.getUnitAttr());
        bool writesOffsetZero = false;
        for (auto get : channelGets) {
          if (!areIdenticalVectors(
                  air::convertVecOfConstIndexToVecOfUInt(get.getIndices()),
                  position))
            continue;
          writesOffsetZero =
              llvm::all_of(get.getMixedOffsets(), [](OpFoldResult o) {
                auto c = getConstantIntValue(o);
                return c && *c == 0;
              });
          break;
        }
        if (!writesOffsetZero)
          new_chan->removeAttr(air::attrs::KeepPktHeader);
      }
      for (auto put : channelPuts) {
        auto indices_uint =
            air::convertVecOfConstIndexToVecOfUInt(put.getIndices());
        if (indices_uint.empty() && !put.getIndices().empty() && iter == 0)
          put->emitWarning(
              "channel bundle indices cannot be resolved to compile-time "
              "constants; this channel put will be replaced with "
              "air.wait_all, which may cause data loss");
        if (areIdenticalVectors(indices_uint, position)) {
          // Found channel put for this channel
          rewriter.setInsertionPoint(put);
          auto new_put =
              createChannelPutGetWithoutBundle(rewriter, new_chan, put, limits);
          auto async_new_put = dyn_cast_if_present<air::AsyncOpInterface>(
              new_put.getOperation());
          if (put.getAsyncToken()) {
            replaceAllUsesInRegionWith(put.getAsyncToken(),
                                       async_new_put.getAsyncToken(),
                                       device.getRegion());
            clearAsyncDependenciesOfAsyncOp(new_put);
          }
        }
      }
      for (auto get : channelGets) {
        auto indices_uint =
            air::convertVecOfConstIndexToVecOfUInt(get.getIndices());
        if (indices_uint.empty() && !get.getIndices().empty() && iter == 0)
          get->emitWarning(
              "channel bundle indices cannot be resolved to compile-time "
              "constants; this channel get will be replaced with "
              "air.wait_all, which may cause data loss");
        if (areIdenticalVectors(indices_uint, position)) {
          // Found channel get for this channel
          rewriter.setInsertionPoint(get);
          auto new_get =
              createChannelPutGetWithoutBundle(rewriter, new_chan, get, limits);
          auto async_new_get = dyn_cast_if_present<air::AsyncOpInterface>(
              new_get.getOperation());
          if (get.getAsyncToken()) {
            replaceAllUsesInRegionWith(get.getAsyncToken(),
                                       async_new_get.getAsyncToken(),
                                       device.getRegion());
            clearAsyncDependenciesOfAsyncOp(new_get);
          }
        }
      }
    }

    for (auto [end, element] : streamEnds) {
      rewriter.setInsertionPoint(end);
      OperationState st(end->getLoc(), end->getName());
      st.addAttribute("chan_name", FlatSymbolRefAttr::get(rewriter.getContext(),
                                                          splitNames[element]));
      st.addAttributes(end->getDiscardableAttrDictionary().getValue());
      // On a broadcast, the indices in the broadcast dimensions stay; the
      // bundle's dimensions become 0.
      if (channel->hasAttr("broadcast_shape")) {
        SmallVector<Value> indices;
        for (auto [idx, size] : llvm::zip(
                 cast<air::ChannelEndInterface>(end).getIndices(), bundleSize))
          indices.push_back(size > 1 ? arith::ConstantIndexOp::create(
                                           rewriter, end->getLoc(), 0)
                                     : idx);
        st.addOperands(indices);
      }
      st.addTypes(end->getResultTypes());
      rewriter.replaceOp(end, rewriter.create(st)->getResults());
    }

    // Erase bundled channel ops and their corresponding put/get ops
    for (auto put : channelPuts) {
      if (!put->getNumResults()) {
        rewriter.eraseOp(put);
        continue;
      }
      rewriter.setInsertionPoint(put);
      rewriter.replaceOpWithNewOp<air::WaitAllOp>(
          put, air::AsyncTokenType::get(put->getContext()),
          put.getAsyncDependencies());
    }
    for (auto get : channelGets) {
      if (!get->getNumResults()) {
        rewriter.eraseOp(get);
        continue;
      }
      rewriter.setInsertionPoint(get);
      rewriter.replaceOpWithNewOp<air::WaitAllOp>(
          get, air::AsyncTokenType::get(get->getContext()),
          get.getAsyncDependencies());
    }
    rewriter.eraseOp(channel);

    return success();
  }

private:
  std::map<std::string, std::string> &chan_to_chan_map;
  air::DmaBdLimits limits;
  // Two bundle positions match only if neither is empty.
  bool areIdenticalVectors(const std::vector<unsigned> &a,
                           const std::vector<unsigned> &b) const {
    return !a.empty() && a == b;
  }

  std::vector<unsigned> convertToStdVec(ArrayRef<int64_t> vec) const {
    return {vec.begin(), vec.end()};
  }

  // Canonicalize a padded access pattern. Padding is counted per dimension,
  // so only folds that leave it in place are done: drop unit dimensions and
  // merge contiguous pairs of dimensions, where none of them is padded. A
  // merge could carry the padding over, but the larger count may not fit the
  // BD's padding field.
  // Then split unpadded dimensions longer than maxSize, as the unpadded path
  // does. A padded one cannot be split without moving its padding, so that is
  // an error.
  static LogicalResult canonicalizePaddedPattern(
      OpBuilder &builder, Operation *op, SmallVector<Value> &offsets,
      SmallVector<Value> &sizes, SmallVector<Value> &strides,
      SmallVector<int32_t> &padBefore, SmallVector<int32_t> &padAfter,
      int maxSize) {
    Location loc = op->getLoc();
    size_t rank = sizes.size();
    if (offsets.size() != rank || strides.size() != rank ||
        padBefore.size() != rank || padAfter.size() != rank)
      return failure();
    auto cst = [](Value v) { return getConstantIntValue(v); };
    auto index = [&](int64_t v) -> Value {
      return arith::ConstantIndexOp::create(builder, loc, v);
    };
    // Drop unpadded unit dimensions, moving a constant offset onto the
    // innermost dimension.
    for (int i = rank - 2; i >= 0; i--) {
      auto size = cst(sizes[i]);
      if (!size || *size != 1 || padBefore[i] || padAfter[i])
        continue;
      auto off = cst(offsets[i]), stride = cst(strides[i]),
           inner = cst(strides.back()), innerOff = cst(offsets.back());
      if (!off)
        continue;
      if (*off != 0) {
        if (!stride || !inner || !innerOff || *inner == 0 ||
            (*off * *stride) % *inner)
          continue;
        offsets.back() = index(*innerOff + *off * *stride / *inner);
      }
      for (auto *v : {&offsets, &sizes, &strides})
        v->erase(v->begin() + i);
      padBefore.erase(padBefore.begin() + i);
      padAfter.erase(padAfter.begin() + i);
    }
    // Merge contiguous dimensions, innermost pair first.
    for (int i = sizes.size() - 2; i >= 0; i--) {
      auto outerStride = cst(strides[i]), innerStride = cst(strides[i + 1]);
      auto innerSize = cst(sizes[i + 1]), outerSize = cst(sizes[i]);
      auto outerOff = cst(offsets[i]), innerOff = cst(offsets[i + 1]);
      if (!outerStride || !innerStride || !innerSize || !outerSize ||
          !outerOff || !innerOff)
        continue;
      if (*outerStride != *innerSize * *innerStride || padBefore[i] ||
          padAfter[i] || padBefore[i + 1] || padAfter[i + 1])
        continue;
      sizes[i] = index(*outerSize * *innerSize);
      strides[i] = strides[i + 1];
      offsets[i] = index(*outerOff * *innerSize + *innerOff);
      for (auto *v : {&offsets, &sizes, &strides})
        v->erase(v->begin() + i + 1);
      padBefore.erase(padBefore.begin() + i + 1);
      padAfter.erase(padAfter.begin() + i + 1);
    }
    if (maxSize <= 0)
      return success();
    for (int i = sizes.size() - 1; i >= 0; i--) {
      auto size = cst(sizes[i]);
      auto stride = cst(strides[i]);
      if (!size || !stride || *size <= maxSize)
        continue;
      if (padBefore[i] || padAfter[i]) {
        op->emitOpError("padded dimension ")
            << i << " has " << *size << " elements, more than the " << maxSize
            << " a buffer descriptor dimension takes";
        return success();
      }
      int64_t inner = 0;
      for (int64_t f = maxSize; f > 1 && !inner; f--)
        if (*size % f == 0 && *size / f <= maxSize)
          inner = f;
      if (!inner)
        continue;
      sizes[i] = index(inner);
      sizes.insert(sizes.begin() + i, index(*size / inner));
      strides.insert(strides.begin() + i, index(*stride * inner));
      offsets.insert(offsets.begin() + i, index(0));
      padBefore.insert(padBefore.begin() + i, 0);
      padAfter.insert(padAfter.begin() + i, 0);
    }
    return success();
  }

  air::ChannelInterface
  createChannelPutGetWithoutBundle(OpBuilder &builder, air::ChannelOp chan,
                                   air::ChannelInterface ci,
                                   const air::DmaBdLimits &limits) const {
    SmallVector<Type, 4> tys = {};
    SmallVector<Value, 4> deps = {};
    auto asyncOp =
        dyn_cast_if_present<air::AsyncOpInterface>(ci.getOperation());
    if (asyncOp.getAsyncToken()) {
      tys.push_back(air::AsyncTokenType::get(builder.getContext()));
      deps = asyncOp.getAsyncDependencies();
    }
    SmallVector<Value, 4> indices = {};
    // Canonicalize wrap and stride lists after specialization
    SmallVector<Value> offsets = getValueOrCreateConstantIndexOp(
        builder, ci->getLoc(), ci.getMixedOffsets());
    SmallVector<Value> wraps = getValueOrCreateConstantIndexOp(
        builder, ci->getLoc(), ci.getMixedSizes());
    SmallVector<Value> strides = getValueOrCreateConstantIndexOp(
        builder, ci->getLoc(), ci.getMixedStrides());
    auto memrefTy = llvm::dyn_cast<BaseMemRefType>(ci.getMemref().getType());
    int innerAlignment =
        memrefTy ? air::getDmaInnerElementAlignment(memrefTy, ci) : 1;
    auto padBeforeAttr = ci->getAttrOfType<DenseI32ArrayAttr>("pad_before");
    auto padAfterAttr = ci->getAttrOfType<DenseI32ArrayAttr>("pad_after");
    SmallVector<int32_t> padBefore, padAfter;
    bool padded = false;
    if (padBeforeAttr && padAfterAttr) {
      padBefore.assign(padBeforeAttr.asArrayRef().begin(),
                       padBeforeAttr.asArrayRef().end());
      padAfter.assign(padAfterAttr.asArrayRef().begin(),
                      padAfterAttr.asArrayRef().end());
      padded = succeeded(canonicalizePaddedPattern(
          builder, ci, offsets, wraps, strides, padBefore, padAfter,
          limits.on(memrefTy).maxWrap));
    }
    if (!padded)
      (void)air::canonicalizeWrapAndStrideList(
          builder, offsets, wraps, strides,
          air::getTensorVolume(ci.getMemref().getType()), limits.on(memrefTy),
          innerAlignment);
    air::ChannelInterface new_ci = nullptr;
    if (isa<air::ChannelPutOp>(ci))
      new_ci = air::ChannelPutOp::create(
          builder, ci->getLoc(), tys, deps, chan.getSymName(), indices,
          ci.getMemref(), getAsOpFoldResult(offsets), getAsOpFoldResult(wraps),
          getAsOpFoldResult(strides),
          /*pad_before=*/nullptr, /*pad_after=*/nullptr);
    else if (isa<air::ChannelGetOp>(ci))
      new_ci = air::ChannelGetOp::create(
          builder, ci->getLoc(), tys, deps, chan.getSymName(), indices,
          ci.getMemref(), getAsOpFoldResult(offsets), getAsOpFoldResult(wraps),
          getAsOpFoldResult(strides),
          /*pad_before=*/nullptr, /*pad_after=*/nullptr);
    new_ci->setAttrs(ci->getDiscardableAttrDictionary());
    air::copyPaddingAttributes(ci, new_ci);
    if (padded) {
      new_ci->setAttr("pad_before",
                      DenseI32ArrayAttr::get(builder.getContext(), padBefore));
      new_ci->setAttr("pad_after",
                      DenseI32ArrayAttr::get(builder.getContext(), padAfter));
    }
    return new_ci;
  }

  std::vector<Attribute> specializeBroadcastShape(OpBuilder builder,
                                                  air::ChannelOp chan) const {
    auto broadcast_shape = chan.getBroadcastShape();
    int diffDimension = chan.getBroadcastDimension();
    std::vector<Attribute> new_shape;
    for (int i = 0; i < (int)broadcast_shape.size(); i++) {
      if (i == diffDimension) {
        auto broadcast_dim =
            dyn_cast_if_present<IntegerAttr>(broadcast_shape[i]).getInt();
        new_shape.push_back(builder.getI64IntegerAttr(broadcast_dim));
      } else
        new_shape.push_back(builder.getI64IntegerAttr(1));
    }
    return new_shape;
  }
};

// By specializing each air.channel op in a channel bundle, this function
// removes air.channel bundled representation in a aie.device op.
LogicalResult
specializeChannelBundle(AIE::DeviceOp &d,
                        std::map<std::string, std::string> &chan_to_chan_map) {
  auto ctx = d->getContext();
  RewritePatternSet patterns(ctx);
  air::DmaBdLimits limits =
      air::getDmaBdLimits(AIE::getTargetModel(d), air::MemorySpace::L3);
  patterns.insert<SpecializeChannelBundlePattern>(ctx, chan_to_chan_map,
                                                  limits);
  // The pattern rewrites from each channel declaration.
  SmallVector<Operation *> channels;
  for (auto chan : d.getOps<air::ChannelOp>())
    channels.push_back(chan);
  if (channels.empty())
    return success();
  (void)applyOpPatternsGreedily(
      channels, std::move(patterns),
      GreedyRewriteConfig().setStrictness(GreedyRewriteStrictness::AnyOp));
  // A core stream end left on a bundle could not be split (the pattern said
  // why); its port cannot be allocated.
  WalkResult res = d.walk([](air::ChannelEndInterface end) {
    if (!air::isCoreStreamEnd(end))
      return WalkResult::advance();
    auto chan = air::getChannelDeclarationOfEnd(end);
    if (chan && chan.getBundleSize() > 1)
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return failure(res.wasInterrupted());
}

// Maps used by the index_switch arm-buffer helpers below: channel name ->
// arm-sibling channel ops, and each op -> its arm (region) index, so a channel
// can be required to span >= 2 mutually-exclusive arms.
using ArmChannelMap =
    llvm::MapVector<StringRef, SmallVector<air::ChannelInterface>>;
using ArmRegionMap = llvm::DenseMap<Operation *, unsigned>;

// (a) Break get->put zero-copy passthrough relays inside the switch. If a
// buffer is filled by an air.channel.get (S2MM) and forwarded by an
// air.channel.put (MM2S) using the SAME memref, the per-channel buffer-unify
// (c) would merge the get and put onto one cross-channel buffer -> a DMA relay
// whose S2MM and MM2S halves hold distinct lock pairs and deadlock. Split them:
// keep the get's buffer, copy it into a fresh hoisted buffer, and forward that
// from the put. The memref.copy lowers to a core loop (lowerMemRefCopyToLoops).
static void breakIndexSwitchGetPutRelays(scf::IndexSwitchOp sw,
                                         ArrayRef<Region *> regions) {
  llvm::DenseSet<Value> getBufs;
  for (Region *r : regions)
    r->walk([&](air::ChannelGetOp g) { getBufs.insert(g.getMemref()); });
  SmallVector<air::ChannelPutOp> relayPuts;
  for (Region *r : regions)
    r->walk([&](air::ChannelPutOp p) {
      if (getBufs.contains(p.getMemref()))
        relayPuts.push_back(p);
    });
  for (auto p : relayPuts) {
    Value src = p.getMemref();
    auto ty = dyn_cast<MemRefType>(src.getType());
    if (!ty)
      continue;
    OpBuilder hb(sw);
    Value m2 = memref::AllocOp::create(hb, sw.getLoc(), ty);
    OpBuilder cb(p);
    memref::CopyOp::create(cb, p.getLoc(), src, m2);
    src.replaceUsesWithIf(
        m2, [&](OpOperand &use) { return use.getOwner() == p.getOperation(); });
    OpBuilder db(sw->getBlock(), std::next(Block::iterator(sw)));
    memref::DeallocOp::create(db, sw.getLoc(), m2);
  }
}

// (b) Structure-A channel dedication: a core's S2MM-input (get) channels are
// multiplexed onto the tile's (few) physical S2MM channels. An arm-VARYING get
// channel (its producer only fires in one arm) must NOT share a physical S2MM
// with fixed channels, or in the idle arm its BD sits at the head of the
// channel queue and ahead-blocks. Pin the get channels: fixed (same buffer both
// arms) -> physical channel 0 (they converge harmlessly); each arm-varying get
// -> its own dedicated physical channel (1, 2, ...). Only applied to
// index_switches that actually contain an arm-varying get.
static void dedicateArmVaryingGetChannels(scf::IndexSwitchOp sw,
                                          ArmChannelMap &byChan,
                                          ArmRegionMap &opRegion) {
  // A get op is "loop-variable" within an arm if it is nested in an scf.for
  // inside the switch: its dynamic read count then differs across arms.
  auto opInLoopWithinSwitch = [&](Operation *op) {
    for (Operation *p = op->getParentOp(); p && p != sw.getOperation();
         p = p->getParentOp())
      if (isa<scf::ForOp>(p))
        return true;
    return false;
  };
  // A channel name's byChan bucket holds BOTH gets and puts; this dedication is
  // about S2MM (get) channels only, so classify from the get ops alone.
  // Filtering here (rather than assuming ops[0] is a get) keeps the result
  // independent of get/put visitation order within the bucket.
  auto getsOf = [](SmallVector<air::ChannelInterface> &ops) {
    SmallVector<air::ChannelInterface> gets;
    for (auto ci : ops)
      if (isa<air::ChannelGetOp>(ci.getOperation()))
        gets.push_back(ci);
    return gets;
  };
  auto armsOf = [&](SmallVector<air::ChannelInterface> &ops) {
    llvm::SmallSet<unsigned, 4> arms;
    for (auto ci : ops)
      arms.insert(opRegion[ci.getOperation()]);
    return arms;
  };
  // A get channel is "arm-varying" if its gets span >= 2 arms and at least one
  // is nested in an scf.for (its dynamic read count differs across arms; e.g. a
  // variable-trip loop in one arm vs a couple of fixed reads in the other).
  // Such a channel must own a dedicated count-free S2MM; fixed (non-loop) gets
  // can safely converge on one channel.
  auto isArmVaryingGet = [&](SmallVector<air::ChannelInterface> &ops) {
    SmallVector<air::ChannelInterface> gets = getsOf(ops);
    if (gets.size() < 2 || armsOf(gets).size() < 2)
      return false;
    return llvm::any_of(gets, [&](air::ChannelInterface ci) {
      return opInLoopWithinSwitch(ci.getOperation());
    });
  };
  bool anyVaryingGet =
      llvm::any_of(byChan, [&](auto &e) { return isArmVaryingGet(e.second); });
  // Count distinct get channels that span >= 2 arms: dedication is only needed
  // when several such channels would multiplex onto the tile's few physical
  // S2MM channels. A lone get channel is already unshared.
  int numArmGetChans = 0;
  for (auto &e : byChan) {
    SmallVector<air::ChannelInterface> gets = getsOf(e.second);
    if (gets.size() >= 2 && armsOf(gets).size() >= 2)
      numArmGetChans++;
  }
  if (!anyVaryingGet || numArmGetChans < 2)
    return;
  int dedicatedIdx = 1;
  for (auto &entry : byChan) {
    SmallVector<air::ChannelInterface> gets = getsOf(entry.second);
    if (gets.size() < 2 || armsOf(gets).size() < 2)
      continue;
    Operation *decl = air::getChannelDeclarationThroughSymbol(gets[0]);
    if (!decl)
      continue;
    int pin = isArmVaryingGet(entry.second) ? dedicatedIdx++ : 0;
    decl->setAttr(air::attrs::TileDmaChannel,
                  IntegerAttr::get(IntegerType::get(sw.getContext(), 32), pin));
  }
}

// (c) Unify per-arm buffers of a same-channel onto ONE shared buffer. For each
// channel whose ops span >= 2 arms and use >= 2 distinct same-typed buffers,
// hoist one shared alloc above the switch, redirect every arm buffer to it
// (erasing the per-arm allocs + deallocs), and emit one dealloc after the
// switch. Only one arm runs per dispatch, so the arms share one count-free
// ring.
static void unifyOnChipArmBuffers(scf::IndexSwitchOp sw, ArmChannelMap &byChan,
                                  ArmRegionMap &opRegion) {
  for (auto &entry : byChan) {
    SmallVector<air::ChannelInterface> &ops = entry.second;
    if (ops.size() < 2)
      continue;
    // Must span >= 2 distinct arms.
    llvm::SmallSet<unsigned, 4> arms;
    for (auto ci : ops)
      arms.insert(opRegion[ci.getOperation()]);
    if (arms.size() < 2)
      continue;
    // Only act when >= 2 distinct buffers are in use (else already unified).
    Value firstBuf = ops[0].getMemref();
    auto memrefTy = dyn_cast<MemRefType>(firstBuf.getType());
    if (!memrefTy)
      continue;
    bool allSame = llvm::all_of(ops, [&](air::ChannelInterface ci) {
      return ci.getMemref() == firstBuf;
    });
    if (allSame)
      continue;
    // All arm buffers must share the same memref type.
    bool sameTy = llvm::all_of(ops, [&](air::ChannelInterface ci) {
      return ci.getMemref().getType() == memrefTy;
    });
    if (!sameTy)
      continue;

    // Preserve placement/alignment/lifetime requirements when creating the
    // shared allocation. Buffers on different memtiles cannot be unified.
    auto firstAlloc = firstBuf.getDefiningOp<memref::AllocOp>();
    if (!firstAlloc || !llvm::all_of(ops, [&](air::ChannelInterface ci) {
          auto alloc = ci.getMemref().getDefiningOp<memref::AllocOp>();
          return alloc &&
                 alloc->getAttrDictionary() == firstAlloc->getAttrDictionary();
        }))
      continue;

    // Hoist one shared buffer above the switch.
    OpBuilder b(sw);
    Value shared = memref::AllocOp::create(b, sw.getLoc(), memrefTy);
    shared.getDefiningOp()->setAttrs(firstAlloc->getAttrs());

    // Redirect every distinct arm buffer to the shared buffer, erasing the
    // per-arm alloc + its deallocs.
    llvm::SmallPtrSet<Operation *, 8> handledAllocs;
    for (auto ci : ops) {
      Value armBuf = ci.getMemref();
      if (armBuf == shared)
        continue;
      Operation *allocOp = armBuf.getDefiningOp();
      if (!allocOp || !isa<memref::AllocOp>(allocOp) ||
          handledAllocs.count(allocOp))
        continue;
      handledAllocs.insert(allocOp);
      SmallVector<Operation *> deallocs;
      for (Operation *u : armBuf.getUsers())
        if (isa<memref::DeallocOp>(u))
          deallocs.push_back(u);
      armBuf.replaceAllUsesWith(shared);
      for (Operation *dop : deallocs)
        dop->erase();
      allocOp->erase();
    }
    // One dealloc after the switch.
    OpBuilder db(sw->getBlock(), std::next(Block::iterator(sw)));
    memref::DeallocOp::create(db, sw.getLoc(), shared);
  }
}

// For a scf.index_switch whose mutually-exclusive arms each consume the SAME
// air.channel into DIFFERENT per-arm on-chip (L1/L2) buffers, unify those arm
// buffers onto ONE shared buffer + one count-free ring. Only one arm executes
// per dispatch, so per-arm buffers/DMA tasks are redundant: distinct dma_start
// tasks on the same physical channel ahead-block the idle arm's task at the
// head of the channel queue and stall the active arm (and the extra unaccounted
// buffers unbalance the lock contract). This is the device-IR companion to the
// fused multi-iteration launch runtime support: the runtime feeds one channel
// across heterogeneous waves; this pass makes the on-chip consumer a single
// shared ring instead of one buffer per wave-arm. Runs three phases per switch:
// (a) break get->put relays, (b) dedicate arm-varying get channels, (c) unify
// the per-arm buffers.
static void unifyIndexSwitchArmBuffers(AIE::DeviceOp d) {
  SmallVector<scf::IndexSwitchOp> switches;
  d.walk([&](scf::IndexSwitchOp sw) { switches.push_back(sw); });
  for (auto sw : switches) {
    SmallVector<Region *> regions;
    for (Region &r : sw.getCaseRegions())
      regions.push_back(&r);
    regions.push_back(&sw.getDefaultRegion());

    // Only touch ON-CHIP (L1/L2) switches. Skip the launch-scope host-feed
    // selector, whose arms move L3/DDR host memrefs (launch args) and whose
    // condition is the per-wave launch index: that switch is lowered by the
    // fused multi-iteration launch runtime path. Mutating it here (relay break
    // / channel dedication / buffer hoist) orphans its wave-selector arith.cmpi
    // when air-to-aie later dissolves the launch.
    bool hasOnChipBuf = false;
    for (Region *r : regions)
      r->walk([&](air::ChannelInterface ci) {
        if (auto mt = dyn_cast<MemRefType>(ci.getMemref().getType())) {
          unsigned sp = mt.getMemorySpaceAsInt();
          if (sp == 1 || sp == 2)
            hasOnChipBuf = true;
        }
      });
    if (!hasOnChipBuf)
      continue;

    ArmChannelMap byChan;
    ArmRegionMap opRegion;
    for (auto it : llvm::enumerate(regions)) {
      unsigned ri = it.index();
      it.value()->walk([&](air::ChannelInterface ci) {
        byChan[ci.getChanName()].push_back(ci);
        opRegion[ci.getOperation()] = ri;
      });
    }

    // Relay breaking inserts a core-executed copy; dedication sets compute
    // tile port pins. Neither applies to segment-level L2 DMA, potentially on
    // several memtiles. In particular, pinning an L2 get's channel declaration
    // would constrain its producing core to a channel numbered across the
    // entire segment. L2 forwarding uses shared-buffer DMA locks directly.
    if (sw->getParentOfType<AIE::CoreOp>()) {
      breakIndexSwitchGetPutRelays(sw, regions);
      dedicateArmVaryingGetChannels(sw, byChan, opRegion);
    }
    unifyOnChipArmBuffers(sw, byChan, opRegion);
  }
}

// Remove orphaned specialized channels after specializeChannelBundle.
// An orphaned channel is one that has puts but no gets, or gets but no puts.
// This happens when cloning L3 ops to all devices, but each device only
// using a subset of them.
static void removeOrphanedChannels(AIE::DeviceOp &d) {
  SmallVector<air::ChannelOp> channelsToRemove;
  SmallVector<Operation *> opsToRemove;

  for (auto channel : d.getOps<air::ChannelOp>()) {
    // Core stream ends count as ends.
    auto puts = air::getChannelEnds(channel, /*puts=*/true, d);
    auto gets = air::getChannelEnds(channel, /*puts=*/false, d);

    // Orphaned: has puts but no gets, or has gets but no puts. A core stream
    // end is kept: its handle is a kernel's argument, and there is no token to
    // bypass it with.
    if ((puts.empty() && !gets.empty()) || (!puts.empty() && gets.empty())) {
      if (llvm::any_of(llvm::concat<Operation *>(puts, gets),
                       air::isCoreStreamEnd))
        continue;
      channelsToRemove.push_back(channel);
      llvm::append_range(opsToRemove, puts);
      llvm::append_range(opsToRemove, gets);
    }
  }

  // Replace uses of async tokens before erasing orphaned put/get ops
  OpBuilder builder(d.getContext());
  IRMapping remap;
  for (auto op : opsToRemove) {
    if (air::isAsyncOp(op)) {
      auto asyncToken = air::getAsyncTokenFromOp(op);
      // Only materialize a wait_all if the async token has uses to preserve.
      if (asyncToken && !asyncToken.use_empty()) {
        builder.setInsertionPoint(op);
        auto waitAll = air::replaceAsyncOpWithWaitAll(builder, remap, op,
                                                      /*cloneDepList=*/true);
        asyncToken.replaceAllUsesWith(waitAll.getAsyncToken());
      }
    }
    op->erase();
  }
  // Then erase orphaned channel declarations
  for (auto channel : channelsToRemove)
    channel->erase();
}

struct LowerAIRPingPongPattern : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp for_op,
                                PatternRewriter &rewriter) const override {

    // Check if the loop is already isolated for ping-pong transformation, so
    // that there are only data producers and consumers.
    if (!for_op->hasAttr("isolated"))
      return failure();

    // Check for ping-pong factor
    uint64_t unroll_factor = 0;
    if (!for_op->hasAttr("unroll"))
      return failure();
    unroll_factor = for_op->getAttrOfType<IntegerAttr>("unroll").getInt();

    // Get device op
    auto device = for_op->getParentOfType<AIE::DeviceOp>();
    if (!device)
      return failure();

    // Annotate channels with buffer_resource, i.e. object count
    for_op.walk([&](Operation *op) {
      if (auto get = dyn_cast_if_present<air::ChannelGetOp>(op)) {
        auto chan_op = air::getChannelDeclarationThroughSymbol(get);
        chan_op->setAttr(
            "buffer_resources",
            IntegerAttr::get(IntegerType::get(chan_op->getContext(), 32),
                             unroll_factor));
      } else if (auto put = dyn_cast_if_present<air::ChannelPutOp>(op)) {
        auto chan_op = air::getChannelDeclarationThroughSymbol(put);
        chan_op->setAttr(
            "buffer_resources",
            IntegerAttr::get(IntegerType::get(chan_op->getContext(), 32),
                             unroll_factor));
      }
    });

    for_op->removeAttr("isolated");
    for_op->removeAttr("unroll");

    return success();
  }

private:
};

// By specializing each air.channel op in a channel bundle, this function
// removes air.channel bundled representation in a aie.device op.
void LowerAIRPingPong(AIE::DeviceOp &d) {
  auto ctx = d->getContext();
  RewritePatternSet patterns(ctx);
  patterns.insert<LowerAIRPingPongPattern>(ctx);
  (void)applyPatternsGreedily(d, std::move(patterns));
}

template <typename OpT>
struct OpRemovalPattern : public OpConversionPattern<OpT> {
  using OpConversionPattern<OpT>::OpConversionPattern;
  using OpAdaptor = typename OpT::Adaptor;

  OpRemovalPattern(MLIRContext *context, PatternBenefit benefit = 1)
      : OpConversionPattern<OpT>(context, benefit) {}

  LogicalResult
  matchAndRewrite(OpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    for (auto res : op->getResults()) {
      if (res.use_empty())
        continue;
      if (isa<air::AsyncTokenType>(res.getType())) {
        res.replaceAllUsesWith(
            air::WaitAllOp::create(rewriter, op->getLoc(),
                                   air::AsyncTokenType::get(op->getContext()),
                                   air::getAsyncDependenciesFromOp(op))
                .getAsyncToken());
      }
    }
    rewriter.eraseOp(op);
    return success();
  }
};

// Helper function to check if a copy operation is an L1-to-L1 copy inside an
// AIE core.
static bool isL1ToL1CopyInCore(MemRefType srcType, MemRefType dstType,
                               Operation *op) {
  // Only handle L1-to-L1 copies (memory space 2)
  if (!air::isL1(srcType) || !air::isL1(dstType))
    return false;

  // Only handle copies inside AIE cores
  return op->getParentOfType<AIE::CoreOp>() != nullptr;
}

// Pattern to convert memref.copy to linalg.copy for L1-to-L1 copies.
// The actual lowering to loops is handled by LinalgCopyToLoopsPattern.
struct MemRefCopyToLinalgCopyPattern : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    auto srcType = llvm::cast<MemRefType>(copyOp.getSource().getType());
    auto dstType = llvm::cast<MemRefType>(copyOp.getTarget().getType());

    if (!isL1ToL1CopyInCore(srcType, dstType, copyOp))
      return failure();

    // Convert memref.copy to linalg.copy; LinalgCopyToLoopsPattern will
    // lower it to loops.
    rewriter.replaceOpWithNewOp<linalg::CopyOp>(copyOp, copyOp.getSource(),
                                                copyOp.getTarget());
    return success();
  }
};

// Pattern to lower L1-to-L1 linalg.copy to SCF loops.
// AIE cores don't have a native memcpy instruction, so we convert
// linalg.copy to explicit load/store loops using linalg::linalgOpToLoops.
struct LinalgCopyToLoopsPattern : public OpRewritePattern<linalg::CopyOp> {
  using OpRewritePattern<linalg::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    // Get input (source) and output (destination) memrefs
    auto inputs = copyOp.getDpsInputOperands();
    auto outputs = copyOp.getDpsInitsMutable();
    if (inputs.size() != 1 || outputs.size() != 1)
      return failure();

    auto srcType =
        llvm::dyn_cast_if_present<MemRefType>(inputs[0]->get().getType());
    auto dstType =
        llvm::dyn_cast_if_present<MemRefType>(outputs[0].get().getType());
    if (!srcType || !dstType)
      return failure();

    if (!isL1ToL1CopyInCore(srcType, dstType, copyOp))
      return failure();

    // Convert linalg.copy to SCF loops using linalgOpToLoops
    FailureOr<linalg::LinalgLoops> loops =
        linalg::linalgOpToLoops(rewriter, copyOp);
    if (failed(loops))
      return failure();

    rewriter.eraseOp(copyOp);
    return success();
  }
};

// Apply the memref.copy and linalg.copy to loops lowering patterns on L1-to-L1
// copies
void lowerMemRefCopyToLoops(AIE::DeviceOp d) {
  auto ctx = d->getContext();
  RewritePatternSet patterns(ctx);
  patterns.insert<MemRefCopyToLinalgCopyPattern>(ctx);
  patterns.insert<LinalgCopyToLoopsPattern>(ctx);
  // Over the whole device even without copies: this run also folds and
  // erases what the specializations before it, which only visit the ops they
  // rewrite, leave behind, and the shim allocation and device-issued put
  // lowering that follow depend on that.
  (void)applyPatternsGreedily(d, std::move(patterns));
}

/// Remove dead memref.get_global ops and their corresponding memref.global
/// declarations. outlineAIECores creates these for ALL L2/L3 herd memref
/// args, but DMA/channel lowering erases the ops that referenced them,
/// leaving orphaned globals that cause linker errors (issue #1404).
static void removeDeadGlobalOps(AIE::DeviceOp device) {
  // Erase dead memref.get_global ops (no users).
  SmallVector<memref::GetGlobalOp> deadGetGlobals;
  device.walk([&](memref::GetGlobalOp op) {
    if (op.use_empty())
      deadGetGlobals.push_back(op);
  });
  for (auto op : deadGetGlobals)
    op->erase();

  // Collect symbols still referenced by remaining get_global ops.
  llvm::DenseSet<StringRef> referencedGlobals;
  device.walk(
      [&](memref::GetGlobalOp op) { referencedGlobals.insert(op.getName()); });

  // Erase unreferenced memref.global declarations.
  SmallVector<memref::GlobalOp> deadGlobals;
  for (auto globalOp : device.getOps<memref::GlobalOp>()) {
    if (!referencedGlobals.contains(globalOp.getSymName()))
      deadGlobals.push_back(globalOp);
  }
  for (auto op : deadGlobals)
    op->erase();
}

// A packet channel whose kernel writes the routing header into the payload
// itself: the DMA must not stamp a static pkt_id (that would prepend a second
// header word). True for multi-id pinned channels (the core writes the id) and
// for keep_pkt_header / air.src_writes_pkt_header channels (the kernel writes
// the whole header).

// The memref an op reads or writes by addressing it directly, if it is that
// kind of op. Mirrors the set air::HerdOp::verify checks: the low-level
// accesses, not the higher-level ops that are lowered into them later.
static Value getDirectlyAccessedMemref(Operation *op) {
  return llvm::TypeSwitch<Operation *, Value>(op)
      .Case<memref::LoadOp>([](auto op) { return op.getMemRef(); })
      .Case<memref::StoreOp>([](auto op) { return op.getMemRef(); })
      .Case<affine::AffineLoadOp>([](auto op) { return op.getMemRef(); })
      .Case<affine::AffineStoreOp>([](auto op) { return op.getMemRef(); })
      .Case<vector::TransferReadOp>([](auto op) -> Value {
        return dyn_cast<MemRefType>(op.getBase().getType()) ? op.getBase()
                                                            : Value();
      })
      .Case<vector::TransferWriteOp>([](auto op) -> Value {
        return dyn_cast<MemRefType>(op.getBase().getType()) ? op.getBase()
                                                            : Value();
      })
      .Case<vector::LoadOp>([](auto op) { return op.getBase(); })
      .Case<vector::StoreOp>([](auto op) { return op.getBase(); })
      .Default([](Operation *) { return Value(); });
}

// Diagnose a direct memory access sitting in an air.segment body outside any
// air.herd. On this target nothing there can execute it: a segment describes
// data movement between L3, L2 and the herds it contains, and an AIE core --
// that is, a herd body -- is the only thing that runs loads and stores.
//
// This belongs here rather than in air::SegmentOp::verify because it is a
// property of lowering to AIE, not of the dialect. A segment means something
// else on the GPU path, where it is the workgroup body and its threads address
// memory directly; test/gpu/4k_4k_mul/air_sync.mlir zeroes an accumulator in
// exactly that position, and is valid.
//
// Without this the op is silently mislowered instead of rejected. A linalg op
// on an L2 buffer passes the verifier, becomes a scalar store nest at
// convert-linalg-to-loops, and arrives here, where it is emitted outside any
// aie.core with no DMA behind it and the pass exits 0. In a larger design it
// surfaces further on as a dominance error naming an operand, which points
// nowhere near the cause.
static LogicalResult diagnoseComputeOutsideHerd(ModuleOp module) {
  WalkResult result = module.walk([&](air::SegmentOp segment) -> WalkResult {
    WalkResult inner =
        segment.getBody().walk([&](Operation *op) -> WalkResult {
          if (!getDirectlyAccessedMemref(op))
            return WalkResult::advance();
          if (op->getParentOfType<air::HerdOp>())
            return WalkResult::advance();
          op->emitOpError()
              << "is inside 'air.segment' but outside any 'air.herd', so no "
                 "AIE core will execute it; only a herd body can access "
                 "memory directly. Move it into a herd, or use "
                 "air.dma_memcpy_nd if the intent was to move data.";
          return WalkResult::interrupt();
        });
    return inner.wasInterrupted() ? WalkResult::interrupt()
                                  : WalkResult::advance();
  });

  return failure(result.wasInterrupted());
}

//===----------------------------------------------------------------------===//
// L3 transfers a core starts (air.device_issue)
//===----------------------------------------------------------------------===//
//
// air-dma-to-channel splits a transfer whose offset a core computes into the
// channel op, whose BD is set up without being started, and an
// air.channel.issue in the herd. The core patches the BD's address and queues
// it through control packets to the tile that owns the BD. A shim BD's DDR
// address is only known at run time, so the core reads it back first; a
// memtile or core-tile BD points at a pinned buffer, so the core writes it.

// The lowest DMA channel `dir` on `tile` no DMA program or flow uses.
static int freeTileDmaChannel(AIE::DeviceOp device, Value tile,
                              AIE::DMAChannelDir dir) {
  llvm::DenseSet<int> used;
  bool out = dir == AIE::DMAChannelDir::MM2S;
  device.walk([&](Operation *op) {
    if (auto start = dyn_cast<AIE::DMAStartOp>(op)) {
      auto mem = start->getParentOfType<AIE::MemOp>();
      if (mem && mem.getTile() == tile && start.getChannelDir() == dir)
        used.insert(start.getChannelIndex());
    } else if (auto flow = dyn_cast<AIE::FlowOp>(op)) {
      if (out && flow.getSource() == tile &&
          flow.getSourceBundle() == AIE::WireBundle::DMA)
        used.insert(flow.getSourceChannel());
      if (!out && flow.getDest() == tile &&
          flow.getDestBundle() == AIE::WireBundle::DMA)
        used.insert(flow.getDestChannel());
    } else if (auto src = dyn_cast<AIE::PacketSourceOp>(op)) {
      if (out && src.getTile() == tile &&
          src.getBundle() == AIE::WireBundle::DMA)
        used.insert(src.getChannel());
    } else if (auto dst = dyn_cast<AIE::PacketDestOp>(op)) {
      if (!out && dst.getTile() == tile &&
          dst.getBundle() == AIE::WireBundle::DMA)
        used.insert(dst.getChannel());
    }
  });
  int channels =
      air::getNumTileDMAChannels(cast<AIE::TileOp>(tile.getDefiningOp()), out);
  for (int ch = 0; ch < channels; ch++)
    if (!used.contains(ch))
      return ch;
  return -1;
}

static int freeTileLockId(AIE::DeviceOp device, AIE::TileOp tile) {
  llvm::DenseSet<int> used;
  device.walk([&](AIE::LockOp lock) {
    if (lock.getTile() == tile.getResult() && lock.getLockID())
      used.insert(*lock.getLockID());
  });
  const auto &tm = device.getTargetModel();
  for (int id = 0, n = tm.getNumLocks(tile.getCol(), tile.getRow()); id < n;
       id++)
    if (!used.contains(id))
      return id;
  return -1;
}

// What an issuing core is given: two control buffers, their locks, the
// semaphore the host releases once per armed BD, and a control and a reply
// packet flow per shim tile it starts transfers on.
struct DeviceIssueCore {
  AIE::BufferOp out, in;
  AIE::LockOp outProd, outCons, inProd, inCons, armed;
  // Released once the runtime sequence has written the core's on-chip
  // descriptors (memtile, core tile); `started` records that it was taken.
  AIE::LockOp ready;
  AIE::BufferOp started;
  // An L3 transfer the core starts more than once per run (in a loop, or in
  // unrolled copies of one): whether this run has taken the host's arm, and
  // the BD's address as armed.
  llvm::DenseMap<int64_t, std::pair<AIE::BufferOp, AIE::BufferOp>> reused;
  int mm2s = -1, s2mm = -1;
  llvm::DenseMap<Value, std::pair<int, int>> targetPackets;
};

// Set up `core` to send control packets. A core that only patches on-chip
// descriptors writes and never reads, so it needs no reply channel.
static FailureOr<DeviceIssueCore> setUpDeviceIssueCore(AIE::CoreOp core,
                                                       bool onChip) {
  auto device = core->getParentOfType<AIE::DeviceOp>();
  auto tile = cast<AIE::TileOp>(core.getTile().getDefiningOp());
  DeviceIssueCore ic;
  ic.mm2s = freeTileDmaChannel(device, tile, AIE::DMAChannelDir::MM2S);
  if (!onChip)
    ic.s2mm = freeTileDmaChannel(device, tile, AIE::DMAChannelDir::S2MM);
  if (ic.mm2s < 0 || (!onChip && ic.s2mm < 0))
    return core->emitOpError(
        onChip ? "starts a transfer, which needs one free MM2S channel on its "
                 "tile for control packets"
               : "starts an L3 transfer, which needs one free MM2S and one "
                 "free S2MM channel on its tile for control packets");

  // Right after the tile, so the tile's aie.mem, wherever it is, sees them.
  OpBuilder b(core);
  b.setInsertionPointAfter(tile);
  Location loc = core.getLoc();
  std::string suffix =
      std::to_string(tile.getCol()) + "_" + std::to_string(tile.getRow());
  auto buffer = [&](int64_t n, StringRef name, ElementsAttr init = nullptr) {
    auto ty = MemRefType::get({n}, b.getI32Type(), AffineMap(),
                              b.getI32IntegerAttr(2));
    return AIE::BufferOp::create(b, loc, ty, tile, b.getStringAttr(name),
                                 /*address=*/nullptr, init,
                                 /*mem_bank=*/nullptr);
  };
  ic.out = buffer(4, "__air_issue_ctrl_out_" + suffix);
  if (!onChip)
    ic.in = buffer(2, "__air_issue_ctrl_in_" + suffix);
  auto lock = [&](int init, StringRef name) -> AIE::LockOp {
    int id = freeTileLockId(device, tile);
    if (id < 0)
      return nullptr;
    return AIE::LockOp::create(b, loc, tile, b.getI32IntegerAttr(id),
                               b.getI32IntegerAttr(init),
                               b.getStringAttr(name));
  };
  ic.outProd = lock(1, "__air_issue_out_prod_" + suffix);
  ic.outCons = lock(0, "__air_issue_out_cons_" + suffix);
  if (onChip) {
    ic.ready = lock(0, "__air_issue_ready_" + suffix);
    ic.started = buffer(
        1, "__air_issue_started_" + suffix,
        DenseElementsAttr::get(RankedTensorType::get({1}, b.getI32Type()),
                               ArrayRef<int32_t>{0}));
    if (!ic.outProd || !ic.outCons || !ic.ready)
      return core->emitOpError(
          "starts a transfer, which needs three free locks on its tile");
    // Every iteration of the core waits for the descriptors once.
    Block &entry = core.getBody().front();
    Block *iter = &entry;
    if (auto br = dyn_cast<cf::BranchOp>(entry.getTerminator()))
      iter = br.getDest();
    OpBuilder rb = OpBuilder::atBlockBegin(iter);
    memref::StoreOp::create(
        rb, loc, arith::ConstantIntOp::create(rb, loc, rb.getI32Type(), 0),
        ic.started,
        ValueRange{arith::ConstantIndexOp::create(rb, loc, 0).getResult()});
  } else {
    ic.inProd = lock(1, "__air_issue_in_prod_" + suffix);
    ic.inCons = lock(0, "__air_issue_in_cons_" + suffix);
    ic.armed = lock(0, "__air_device_issue_lock_" + suffix);
    if (!ic.outProd || !ic.outCons || !ic.inProd || !ic.inCons || !ic.armed)
      return core->emitOpError(
          "starts an L3 transfer, which needs five free locks on its tile");
  }

  AIE::MemOp mem = nullptr;
  device.walk([&](AIE::MemOp m) {
    if (m.getTile() == tile.getResult())
      mem = m;
  });
  if (!mem) {
    b.setInsertionPoint(core);
    mem = AIE::MemOp::create(b, loc, b.getIndexType(), tile);
    b.setInsertionPointToStart(b.createBlock(&mem.getBody()));
    AIE::EndOp::create(b, loc);
  }
  Block *endBlock = nullptr;
  for (Block &blk : mem.getBody())
    if (isa<AIE::EndOp>(blk.getTerminator()))
      endBlock = &blk;
  endBlock->getTerminator()->erase();
  Region &region = mem.getBody();
  auto bd = [&](Block *blk, AIE::BufferOp buf, AIE::LockOp acq, AIE::LockOp rel,
                int len, Block *next) {
    b.setInsertionPointToEnd(blk);
    AIE::UseLockOp::create(b, loc, acq, AIE::LockAction::AcquireGreaterEqual,
                           1);
    AIE::DMABDOp::create(b, loc, buf, 0, len);
    AIE::UseLockOp::create(b, loc, rel, AIE::LockAction::Release, 1);
    AIE::NextBDOp::create(b, loc, next);
  };
  Block *done = new Block();
  if (onChip) {
    // MM2S sends 3-word writes: the address word, then the queue.
    Block *wr = new Block();
    for (Block *blk : {wr, done})
      region.push_back(blk);
    b.setInsertionPointToEnd(endBlock);
    AIE::DMAStartOp::create(b, loc, AIE::DMAChannelDir::MM2S, ic.mm2s,
                            /*repeat_count=*/0, /*pad_value=*/0,
                            /*out_of_order=*/false, wr, done);
    bd(wr, ic.out, ic.outCons, ic.outProd, 3, wr);
  } else {
    // MM2S cycles read (2 words), write address (4), queue (3); S2MM takes
    // the 2-word replies.
    Block *rd = new Block(), *wr = new Block(), *pu = new Block();
    Block *s2 = new Block(), *in = new Block();
    for (Block *blk : {rd, wr, pu, s2, in, done})
      region.push_back(blk);
    b.setInsertionPointToEnd(endBlock);
    AIE::DMAStartOp::create(b, loc, AIE::DMAChannelDir::MM2S, ic.mm2s,
                            /*repeat_count=*/0, /*pad_value=*/0,
                            /*out_of_order=*/false, rd, s2);
    bd(rd, ic.out, ic.outCons, ic.outProd, 2, wr);
    bd(wr, ic.out, ic.outCons, ic.outProd, 4, pu);
    bd(pu, ic.out, ic.outCons, ic.outProd, 3, rd);
    b.setInsertionPointToEnd(s2);
    AIE::DMAStartOp::create(b, loc, AIE::DMAChannelDir::S2MM, ic.s2mm,
                            /*repeat_count=*/0, /*pad_value=*/0,
                            /*out_of_order=*/false, in, done);
    bd(in, ic.in, ic.inProd, ic.inCons, 2, in);
  }
  b.setInsertionPointToEnd(done);
  AIE::EndOp::create(b, loc);
  return ic;
}

// The patch runs in program order, so what waited on the issue's token waits
// on what the issue waited on.
static void eraseIssue(air::ChannelIssueOp issue) {
  if (Value token = issue.getAsyncToken(); token && !token.use_empty()) {
    OpBuilder b(issue);
    auto wait = air::WaitAllOp::create(b, issue.getLoc(), token.getType(),
                                       issue.getAsyncDependencies());
    token.replaceAllUsesWith(wait.getAsyncToken());
  }
  issue.erase();
}

// Replace `issue` with the core's side of starting BD `bdId` on MM2S
// `channel` of a shim tile, through packet `ctrlPkt` and reply `replyPkt`.
static void lowerDeviceIssue(air::ChannelIssueOp issue, DeviceIssueCore &ic,
                             int channel, uint32_t bdId, uint32_t ctrlPkt,
                             uint32_t replyPkt, Type elemType, bool reused,
                             bool token) {
  auto device = issue->getParentOfType<AIE::DeviceOp>();
  auto tile = cast<AIE::TileOp>(
      issue->getParentOfType<AIE::CoreOp>().getTile().getDefiningOp());
  const auto &tm = device.getTargetModel();
  Location loc = issue.getLoc();

  // Tile-local register offsets, the same in every shim NOC tile.
  int shimCol = 0;
  while (!tm.isShimNOCTile(shimCol, 0))
    shimCol++;
  uint32_t localMask = (1u << tm.getRowShift()) - 1;
  uint32_t bdAddr = tm.getDmaBdAddress(shimCol, 0, bdId) & localMask;
  uint32_t queueAddr = tm.getLocalDmaControlAddress(shimCol, 0, channel,
                                                    AIE::DMAChannelDir::MM2S) +
                       4;
  uint32_t hdr = air::ctrlPacketHeader(tile.getCol(), tile.getRow(), ctrlPkt);

  OpBuilder b(issue);
  auto i32 = [&](uint32_t v) -> Value {
    return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(v));
  };
  auto i64 = [&](uint64_t v) -> Value {
    return arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(v));
  };
  auto idx = [&](int64_t v) -> Value {
    return arith::ConstantIndexOp::create(b, loc, v);
  };
  auto send = [&](ArrayRef<Value> words) {
    AIE::UseLockOp::create(b, loc, ic.outProd,
                           AIE::LockAction::AcquireGreaterEqual, 1);
    memref::StoreOp last;
    for (auto [i, w] : llvm::enumerate(words))
      last = memref::StoreOp::create(b, loc, w, ic.out, ValueRange{idx(i)});
    AIE::UseLockOp::create(b, loc, ic.outCons, AIE::LockAction::Release, 1);
    return last;
  };

  // A transfer started more than once per run is armed once per run, and
  // the address read back after its first start is the last one's: the
  // first start of a run takes the arm and keeps the base it reads.
  Value fresh;
  AIE::BufferOp kept;
  if (reused) {
    auto &[taken, base] = ic.reused[issue.getIssueId()];
    if (!taken) {
      OpBuilder tb(tile);
      tb.setInsertionPointAfter(tile);
      auto buf = [&](int64_t n, StringRef what) {
        auto ty = MemRefType::get({n}, b.getI32Type(), AffineMap(),
                                  b.getI32IntegerAttr(2));
        return AIE::BufferOp::create(
            tb, loc, ty, tile,
            tb.getStringAttr("__air_issue_" + what.str() + "_" +
                             std::to_string(tile.getCol()) + "_" +
                             std::to_string(tile.getRow()) + "_" +
                             std::to_string(issue.getIssueId())),
            /*address=*/nullptr, /*initial_value=*/nullptr,
            /*mem_bank=*/nullptr);
      };
      taken = buf(1, "taken");
      base = buf(2, "base");
      // Cleared at the start of every run of the core.
      auto core = issue->getParentOfType<AIE::CoreOp>();
      Block &entry = core.getBody().front();
      Block *iter = &entry;
      if (auto br = dyn_cast<cf::BranchOp>(entry.getTerminator()))
        iter = br.getDest();
      OpBuilder rb = OpBuilder::atBlockBegin(iter);
      memref::StoreOp::create(
          rb, loc, arith::ConstantIntOp::create(rb, loc, rb.getI32Type(), 0),
          taken,
          ValueRange{arith::ConstantIndexOp::create(rb, loc, 0).getResult()});
    }
    kept = base;
    fresh = arith::CmpIOp::create(
        b, loc, arith::CmpIPredicate::eq,
        memref::LoadOp::create(b, loc, taken, ValueRange{idx(0)}), i32(0));
    auto arm = scf::IfOp::create(b, loc, fresh, /*withElseRegion=*/false);
    OpBuilder ab = OpBuilder::atBlockBegin(arm.thenBlock());
    AIE::UseLockOp::create(ab, loc, ic.armed,
                           AIE::LockAction::AcquireGreaterEqual, 1);
    memref::StoreOp::create(ab, loc, i32(1), taken, ValueRange{idx(0)});
  } else {
    // Wait for the host to arm the BD, then read its address (words 1-2).
    AIE::UseLockOp::create(b, loc, ic.armed,
                           AIE::LockAction::AcquireGreaterEqual, 1);
  }
  send({i32(hdr),
        i32(air::ctrlPacketWord(replyPkt, /*read=*/true, 2, bdAddr + 4))});
  AIE::UseLockOp::create(b, loc, ic.inCons,
                         AIE::LockAction::AcquireGreaterEqual, 1);
  Value lo = memref::LoadOp::create(b, loc, ic.in, ValueRange{idx(0)});
  Value w2 = memref::LoadOp::create(b, loc, ic.in, ValueRange{idx(1)});
  AIE::UseLockOp::create(b, loc, ic.inProd, AIE::LockAction::Release, 1);

  // Word 2 keeps its packet fields; its low 16 bits are the address's top.
  Value hi = arith::AndIOp::create(b, loc, w2, i32(0xFFFF));
  if (fresh) {
    lo = arith::SelectOp::create(
        b, loc, fresh, lo,
        memref::LoadOp::create(b, loc, kept, ValueRange{idx(0)}));
    hi = arith::SelectOp::create(
        b, loc, fresh, hi,
        memref::LoadOp::create(b, loc, kept, ValueRange{idx(1)}));
    memref::StoreOp::create(b, loc, lo, kept, ValueRange{idx(0)});
    memref::StoreOp::create(b, loc, hi, kept, ValueRange{idx(1)});
  }
  Value base = arith::OrIOp::create(
      b, loc,
      arith::ShLIOp::create(
          b, loc, arith::ExtUIOp::create(b, loc, b.getI64Type(), hi), i64(32)),
      arith::ExtUIOp::create(b, loc, b.getI64Type(), lo));
  Value elems = issue.getOffset();
  if (elems.getType().isIndex())
    elems = arith::IndexCastOp::create(b, loc, b.getI64Type(), elems);
  else if (elems.getType() != b.getI64Type())
    elems = arith::ExtSIOp::create(b, loc, b.getI64Type(), elems);
  unsigned bytes = elemType.getIntOrFloatBitWidth() / 8;
  Value addr = arith::AddIOp::create(
      b, loc, base, arith::MulIOp::create(b, loc, elems, i64(bytes)));
  Value newLo = arith::TruncIOp::create(b, loc, b.getI32Type(), addr);
  Value newHi = arith::OrIOp::create(
      b, loc, arith::AndIOp::create(b, loc, w2, i32(0xFFFF0000)),
      arith::TruncIOp::create(b, loc, b.getI32Type(),
                              arith::ShRUIOp::create(b, loc, addr, i64(32))));

  send({i32(hdr),
        i32(air::ctrlPacketWord(ctrlPkt, /*read=*/false, 2, bdAddr + 4)), newLo,
        newHi});
  // Bit 31 requests a completion token; only starts the host waits for set
  // it.
  auto push =
      send({i32(hdr),
            i32(air::ctrlPacketWord(ctrlPkt, /*read=*/false, 1, queueAddr)),
            i32((token ? 1u << 31 : 0u) | bdId)});
  // The task's repeat count is only known once airrt-to-npu shapes its BD;
  // it finds the queue word's store by this tag and adds the count.
  push->setAttr("air.device_issue", issue.getIssueIdAttr());
  eraseIssue(issue);
}

// Replace `issue` with the core's side of starting BD `bdId` on `channel` of
// a memtile or core tile, of the layout at (col, row). The core writes the
// word holding the BD's address: `word` with `issue`'s offset added to the
// address field. The buffer has a fixed address, so nothing is read back.
static void lowerOnChipIssue(air::ChannelIssueOp issue, DeviceIssueCore &ic,
                             int col, int row, AIE::DMAChannelDir dir,
                             int channel, uint32_t bdId, uint32_t ctrlPkt,
                             uint32_t word, Type elemType) {
  auto device = issue->getParentOfType<AIE::DeviceOp>();
  auto tile = cast<AIE::TileOp>(
      issue->getParentOfType<AIE::CoreOp>().getTile().getDefiningOp());
  const auto &tm = device.getTargetModel();
  Location loc = issue.getLoc();
  uint32_t localMask = (1u << tm.getRowShift()) - 1;
  AIE::DmaBdField field = tm.getDmaBdLayout(col, row)->bufferOffset;
  uint32_t wordAddr =
      (tm.getDmaBdAddress(col, row, bdId, channel, dir) & localMask) +
      4 * field.word;
  uint32_t queueAddr = tm.getLocalDmaControlAddress(col, row, channel, dir) + 4;
  uint32_t hdr = air::ctrlPacketHeader(tile.getCol(), tile.getRow(), ctrlPkt);

  OpBuilder b(issue);
  auto i32 = [&](uint32_t v) -> Value {
    return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(v));
  };
  auto idx = [&](int64_t v) -> Value {
    return arith::ConstantIndexOp::create(b, loc, v);
  };
  auto send = [&](ArrayRef<Value> words) {
    AIE::UseLockOp::create(b, loc, ic.outProd,
                           AIE::LockAction::AcquireGreaterEqual, 1);
    for (auto [i, w] : llvm::enumerate(words))
      memref::StoreOp::create(b, loc, w, ic.out, ValueRange{idx(i)});
    AIE::UseLockOp::create(b, loc, ic.outCons, AIE::LockAction::Release, 1);
  };

  // The first issue waits for the runtime sequence to write the descriptors.
  Value started = arith::CmpIOp::create(
      b, loc, arith::CmpIPredicate::ne,
      memref::LoadOp::create(b, loc, ic.started, ValueRange{idx(0)}), i32(0));
  auto wait = scf::IfOp::create(b, loc, started, /*withElseRegion=*/true);
  b.setInsertionPointToStart(wait.elseBlock());
  AIE::UseLockOp::create(b, loc, ic.ready, AIE::LockAction::AcquireGreaterEqual,
                         1);
  memref::StoreOp::create(b, loc, i32(1), ic.started, ValueRange{idx(0)});
  b.setInsertionPointAfter(wait);

  // The address field counts 32-bit words.
  Value elems = issue.getOffset();
  if (elems.getType().isIndex())
    elems = arith::IndexCastOp::create(b, loc, b.getI64Type(), elems);
  else if (elems.getType() != b.getI64Type())
    elems = arith::ExtSIOp::create(b, loc, b.getI64Type(), elems);
  unsigned bytes = elemType.getIntOrFloatBitWidth() / 8;
  Value delta = arith::TruncIOp::create(
      b, loc, b.getI32Type(),
      arith::ShRUIOp::create(
          b, loc,
          arith::MulIOp::create(
              b, loc, elems,
              arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(bytes))),
          arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(2))));
  Value patched = arith::AddIOp::create(
      b, loc, i32(word),
      arith::ShLIOp::create(b, loc, delta, i32(field.shift)));
  send({i32(hdr),
        i32(air::ctrlPacketWord(ctrlPkt, /*read=*/false, 1, wordAddr)),
        patched});
  send({i32(hdr),
        i32(air::ctrlPacketWord(ctrlPkt, /*read=*/false, 1, queueAddr)),
        i32(bdId)});
  eraseIssue(issue);
}

// The L2 side of a memtile transfer: the buffer its BD moves.
static Value memtileSideMemref(Operation *op) {
  if (auto ch = dyn_cast<air::ChannelInterface>(op))
    return ch.getMemref();
  if (auto m = dyn_cast<air::MemcpyInterface>(op))
    for (Value v : {m.getSrcMemref(), m.getDstMemref()})
      if (auto t = v ? dyn_cast<BaseMemRefType>(v.getType()) : nullptr)
        if (air::isL2(t))
          return v;
  return nullptr;
}

// Bank requests (aie.mem_bank on an alloc) are checked before anything is
// lowered: the bank is a non-negative i32 on a core's L1 alloc. A buffer that
// a core-started DMA moves is placed at a fixed address, and with
// use-objectfifo the objectfifo allocates the channel's buffers itself, so
// neither can take a bank.
static LogicalResult diagnoseMemBankRequests(ModuleOp module, bool useObjFifo) {
  WalkResult result = module.walk([&](memref::AllocOp alloc) {
    Attribute attr = alloc->getAttr("aie.mem_bank");
    if (!attr)
      return WalkResult::advance();
    auto bank = dyn_cast<IntegerAttr>(attr);
    if (!bank || !bank.getType().isSignlessInteger(32) ||
        bank.getValue().isNegative()) {
      alloc.emitOpError("aie.mem_bank must be a non-negative i32 bank index");
      return WalkResult::interrupt();
    }
    if (!air::isL1(alloc.getType())) {
      alloc.emitOpError("aie.mem_bank applies only to L1 allocations");
      return WalkResult::interrupt();
    }
    Value memref = alloc.getMemref();
    if (auto exec = dyn_cast_if_present<air::ExecuteOp>(alloc->getParentOp()))
      memref = exec->getResult(1);
    for (Operation *user : memref.getUsers()) {
      if (!isa<air::ChannelInterface>(user))
        continue;
      if (user->hasAttr("air.device_issue")) {
        user->emitOpError(
            "is started by a core at run time, which places its buffer at a "
            "fixed address; the buffer cannot also request a bank "
            "(aie.mem_bank)");
        return WalkResult::interrupt();
      }
      if (useObjFifo) {
        alloc.emitOpError("requests a bank (aie.mem_bank), which "
                          "use-objectfifo cannot honour: the objectfifo "
                          "allocates its own buffers");
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

class AIRToAIEPass : public air::impl::AIRToAIEBase<AIRToAIEPass> {

  uint64_t BufferId = 0;
  // Set while lowering in use-lock-race-condition-fix-auto mode.
  bool lockRaceFixAuto = false;

public:
  AIRToAIEPass() = default;
  AIRToAIEPass(const AIRToAIEPass &pass) {}
  AIRToAIEPass(const air::AIRToAIEOptions &options) : AIRToAIEBase(options) {}

  // Shared pipeline logic for a single AIE device.
  // This method runs the transformation pipeline for a device and stops at
  // the specified PipelineStage for debugging purposes.
  // Returns failure() if any transformation stage fails.
  LogicalResult
  runDevicePipeline(AIE::DeviceOp device, ModuleOp module, air::HerdOp herd,
                    std::map<AIE::BufferOp, AIE::TileLike> &bufferToMemtileMap,
                    AIRToAIEConversionOptions &options, bool useObjFifo,
                    PipelineStage stopAfter = PipelineStage::Complete) {

    auto ctx = device->getContext();
    OpBuilder builder(device);

    // Check hasDma/hasChan conflict
    bool hasDma = false;
    bool hasChan = false;
    device.walk([&](Operation *o) {
      hasDma |= isa<air::DmaMemcpyNdOp>(o);
      hasChan |= isa<air::ChannelInterface>(o);
    });
    if (hasDma && hasChan) {
      device.emitOpError(
          ": lowering of segments containing both dma copies and "
          "channels is not supported");
      return failure();
    }

    // Allocators
    air::ShimDMAAllocator shimDmaAlloc(device);
    ShimTileAllocator shimTileAlloc(device.getTargetModel());
    std::map<std::string, std::string> chan_to_chan_map;
    std::map<int, int> chan_renumber_reverse_map;

    if (stopAfter == PipelineStage::AfterCreateAIEModules)
      return success();

    // Get the parent launch for this herd to filter memcpy ops
    SmallVector<air::LaunchOp, 1> targetLaunches;
    if (auto l = herd->getParentOfType<air::LaunchOp>())
      targetLaunches.push_back(l);

    // Stage: Clone memcpys to device
    if (useObjFifo) {
      cloneL2AndL3MemcpysToDeviceOp(
          builder, device, module, /*clone_l2*/ true, /*clone_l3*/ false,
          /*use_lock_race_cond_fix*/ options.use_lock_race_condition_fix,
          targetLaunches);
    } else {
      cloneL2AndL3MemcpysToDeviceOp(
          builder, device, module, /*clone_l2*/ true, /*clone_l3*/ true,
          /*use_lock_race_cond_fix*/ options.use_lock_race_condition_fix,
          targetLaunches);
    }
    if (stopAfter == PipelineStage::AfterCloneMemcpys)
      return success();

    // Stage: Lower execute and tokens
    specializeHerdAffineIf(device);
    lowerAirExecuteAndScfTokens(device);
    if (stopAfter == PipelineStage::AfterLowerExecute)
      return success();

    // Stage: Specialize channel bundle
    if (failed(specializeChannelBundle(device, chan_to_chan_map)))
      return failure();
    // Remove orphaned channels that have puts but no gets (or vice versa).
    // This cleans up channels cloned from L3 that don't match any channel
    // in this device's segment unroll iteration.
    // Only run this when segment unroll is active.
    if (device->hasAttr("segment_unroll_x") ||
        device->hasAttr("segment_unroll_y"))
      removeOrphanedChannels(device);
    unifyIndexSwitchArmBuffers(device);
    if (stopAfter == PipelineStage::AfterSpecializeChannel)
      return success();

    // Stage: Allocate buffers (ObjFifo vs non-ObjFifo paths diverge)
    if (useObjFifo) {
      air::renumberMemcpyIfOps(&device.getRegion());
      LowerAIRPingPong(device);
      allocL2Buffers(device, bufferToMemtileMap, BufferId);
      if (failed(lowerAIRChannels(device, shimTileAlloc, bufferToMemtileMap)))
        return failure();
      allocL1Buffers(device, BufferId);
    } else {
      specializeL2MemrefsIntoMemtiles(device);
      allocL1Buffers(device, BufferId);
      allocL2Buffers(device, bufferToMemtileMap, BufferId);
    }
    if (stopAfter == PipelineStage::AfterAllocBuffers)
      return success();

    // Stage: Renumber memcpy ops
    if (!useObjFifo)
      air::renumberMemcpyIfOps(&device.getRegion(), chan_renumber_reverse_map);
    if (stopAfter == PipelineStage::AfterRenumberMemcpy)
      return success();

    // Stage: Lower AIR memcpy ops (WHERE CRASH OCCURS for the debugging case)
    if (!useObjFifo) {
      if (failed(lowerAIRMemcpyOp<air::ChannelInterface>(device, shimDmaAlloc,
                                                         options)))
        return failure();
    }
    if (failed(lowerAIRMemcpyOp<air::DmaMemcpyNdOp>(device, shimDmaAlloc,
                                                    options)))
      return failure();
    if (stopAfter == PipelineStage::AfterLowerAIRMemcpy)
      return success();

    // Stage: Trace packet flow
    if (options.insert_trace_packet_flow)
      createTracePacketFlow(device);
    if (stopAfter == PipelineStage::AfterTracePacketFlow)
      return success();

    // Stage: Lower L1-to-L1 memref.copy to loops
    lowerMemRefCopyToLoops(device);
    if (stopAfter == PipelineStage::AfterLowerMemRefCopy)
      return success();

    // Complete stage: Canonicalization and op removal
    RewritePatternSet patterns(ctx);
    air::WaitAllOp::getCanonicalizationPatterns(patterns, ctx);
    (void)applyPatternsGreedily(device, std::move(patterns));

    RewritePatternSet removepatterns(ctx);
    removepatterns
        .add<OpRemovalPattern<memref::DeallocOp>,
             OpRemovalPattern<air::WaitAllOp>, OpRemovalPattern<memref::CopyOp>,
             OpRemovalPattern<memref::AssumeAlignmentOp>>(ctx);
    ConversionTarget target(*ctx);
    target.addIllegalOp<memref::DeallocOp, air::WaitAllOp, memref::CopyOp,
                        memref::AssumeAlignmentOp>();
    if (failed(
            applyPartialConversion(device, target, std::move(removepatterns))))
      return failure();

    // Clean up dead memref.get_global/memref.global left by outlineAIECores
    // after DMA/channel lowering consumed their users.
    removeDeadGlobalOps(device);

    return success();
  }

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<air::airDialect>();
    registry.insert<airrt::AIRRtDialect>();
    registry.insert<xilinx::AIE::AIEDialect>();
    registry.insert<xilinx::AIEX::AIEXDialect>();
    registry.insert<LLVM::LLVMDialect>();
    registry.insert<cf::ControlFlowDialect>();
    registry.insert<vector::VectorDialect>();
    registry.insert<DLTIDialect>();
    registry.insert<linalg::LinalgDialect>();
    registry.insert<scf::SCFDialect>();
    registry.insert<func::FuncDialect>();
    registry.insert<memref::MemRefDialect>();
  }

  // Circuit-switched flow.
  AIE::FlowOp getFlowOp(AIE::DeviceOp aie_device, mlir::Value source,
                        xilinx::AIE::WireBundle sourceBundle,
                        uint32_t sourceChannel, mlir::Value dest,
                        xilinx::AIE::WireBundle destBundle,
                        uint32_t destChannel) {
    // aie.flow only sits directly in the device, so the core bodies need not
    // be searched.
    AIE::FlowOp flowOp = nullptr;
    for (auto fop : aie_device.getOps<AIE::FlowOp>())
      if (source == fop.getSource() && dest == fop.getDest() &&
          sourceBundle == fop.getSourceBundle() &&
          destBundle == fop.getDestBundle() &&
          static_cast<int64_t>(sourceChannel) == fop.getSourceChannel() &&
          static_cast<int64_t>(destChannel) == fop.getDestChannel())
        flowOp = fop;
    if (flowOp)
      return flowOp;

    OpBuilder builder(aie_device);
    builder.setInsertionPoint(aie_device.getBody()->getTerminator());
    return AIE::FlowOp::create(builder, builder.getUnknownLoc(), source,
                               sourceBundle, sourceChannel, dest, destBundle,
                               destChannel);
  }

  // Packet-switched flow.
  AIE::PacketSourceOp
  getPacketSourceOpInPacketFlowOp(AIE::PacketFlowOp packetFlowOp,
                                  Value source) {
    AIE::PacketSourceOp res = nullptr;
    packetFlowOp.walk([&](AIE::PacketSourceOp pktSoruceOp) {
      if (pktSoruceOp.getTile() == source)
        res = pktSoruceOp;
    });
    return res;
  }

  AIE::PacketDestOp
  getPacketDestOpInPacketFlowOp(AIE::PacketFlowOp packetFlowOp, Value dest) {
    AIE::PacketDestOp res = nullptr;
    packetFlowOp.walk([&](AIE::PacketDestOp pktDestOp) {
      if (pktDestOp.getTile() == dest)
        res = pktDestOp;
    });
    return res;
  }

  AIE::PacketFlowOp
  createPacketFlowOp(OpBuilder &builder, int flowID, Value source,
                     xilinx::AIE::WireBundle sourceBundle,
                     uint32_t sourceChannel, Value dest,
                     xilinx::AIE::WireBundle destBundle, uint32_t destChannel,
                     mlir::BoolAttr keep_pkt_header = nullptr) {
    AIE::PacketFlowOp pktFlow = AIE::PacketFlowOp::create(
        builder, builder.getUnknownLoc(), flowID, keep_pkt_header, nullptr);
    Region &r_pktFlow = pktFlow.getPorts();
    Block *b_pktFlow = builder.createBlock(&r_pktFlow);
    builder.setInsertionPointToStart(b_pktFlow);
    AIE::PacketSourceOp::create(builder, builder.getUnknownLoc(), source,
                                sourceBundle, sourceChannel);
    AIE::PacketDestOp::create(builder, builder.getUnknownLoc(), dest,
                              destBundle, destChannel);
    AIE::EndOp::create(builder, builder.getUnknownLoc());
    return pktFlow;
  }

  // BDs a memtile's tasks hold active at once (aiecc's check).
  static constexpr int64_t kMemtileActiveBDs = 24;
  // Host chains cut into segments so far: each gets its own group id.
  int64_t hostChainGroups = 0;

  static bool hostChainOf(ArrayRef<Operation *> ops) {
    return llvm::any_of(
        ops, [](Operation *op) { return op->hasAttr("air.host_chain"); });
  }

  // A host chain's start (air.host_chain_runs, built in the memtile's
  // memtile_dma like any circular chain) leaves the configuration: its BDs
  // become a task in @__air_issue_templates the host writes and starts in every
  // dispatch, finite -- its last BD ends it, and it repeats as many times as
  // the chain runs per dispatch. The other starts of the memtile stay linked.
  // How each host chain of a memtile becomes tasks: whole, or in segments of
  // segSize BDs; a send chain with copies of its BDs (see below). The
  // memtile's chains start together and share its active BDs
  // (kMemtileActiveBDs): chains that fit an equal share of what the others
  // leave stay whole, the others are cut into segments of that share.
  struct HostChainPlan {
    int64_t segSize;
    int64_t copies;
  };
  using HostChainKey = std::tuple<Operation *, int, int64_t>;
  static HostChainKey hostChainKey(AIE::DMAStartOp s) {
    return {s->getParentOp(), static_cast<int>(s.getChannelDir()),
            static_cast<int64_t>(s.getChannelIndex())};
  }
  static SmallVector<Block *> hostChainBlocks(AIE::DMAStartOp start) {
    SmallVector<Block *> chain;
    for (Block *b = start->getSuccessor(0);
         b && !llvm::is_contained(chain, b) &&
         !b->getOps<AIE::DMABDOp>().empty();) {
      chain.push_back(b);
      auto next = dyn_cast<AIE::NextBDOp>(b->getTerminator());
      b = next ? next.getDest() : nullptr;
    }
    return chain;
  }
  FailureOr<llvm::DenseMap<HostChainKey, HostChainPlan>>
  planHostChains(AIE::DeviceOp device) {
    int64_t perPush =
        int64_t(AIE::getTargetModel(device).getMaxRepeatCount()) + 1;
    struct Chain {
      AIE::DMAStartOp start;
      int64_t size, copies, need;
      bool fixedRuns;
    };
    llvm::MapVector<Operation *, SmallVector<Chain>> byTile;
    WalkResult walked = device.walk([&](AIE::DMAStartOp s) {
      if (!s->hasAttr("air.host_chain_runs") &&
          !s->hasAttr("air.host_chain_runs_from"))
        return WalkResult::advance();
      auto runsAttr = s->getAttrOfType<IntegerAttr>("air.host_chain_runs");
      bool fixedRuns = runsAttr && !s->hasAttr("air.host_chain_runs_from");
      int64_t runs = runsAttr ? runsAttr.getInt() : 1;
      int64_t size = hostChainBlocks(s).size();
      // A send chain that runs more times than one push repeats a task (the
      // target's repeat count, plus one) holds several copies of its BDs and
      // runs that many times fewer: one push, which the host makes at the head
      // of the dispatch. (Several pushes would take the channel's task queue
      // there, and the host would wait for room before the pushes and
      // transfers the chain waits for.)
      int64_t copies = 1;
      if (fixedRuns && s.getChannelDir() == AIE::DMAChannelDir::MM2S &&
          runs > perPush) {
        copies = 0;
        for (int64_t c = 2; c * size <= kMemtileActiveBDs && !copies; c++)
          if (runs % c == 0 && runs / c <= perPush)
            copies = c;
        if (!copies) {
          s->emitOpError("is a host chain of ")
              << size << " BDs run " << runs
              << " times a dispatch: more than one push repeats a task ("
              << perPush << "), and no number of copies of its BDs within "
              << kMemtileActiveBDs << " BDs divides the runs into one push";
          return WalkResult::interrupt();
        }
      }
      byTile[s->getParentOp()].push_back(
          {s, size, copies, size * copies, fixedRuns});
      return WalkResult::advance();
    });
    if (walked.wasInterrupted())
      return failure();
    llvm::DenseMap<HostChainKey, HostChainPlan> plans;
    for (auto &[tile, chains] : byTile) {
      int64_t left = kMemtileActiveBDs;
      SmallVector<Chain *> pending;
      for (Chain &c : chains)
        pending.push_back(&c);
      int64_t share = left;
      while (!pending.empty()) {
        share = left / static_cast<int64_t>(pending.size());
        SmallVector<Chain *> rest;
        for (Chain *c : pending) {
          if (c->need <= share) {
            plans[hostChainKey(c->start)] = {c->size, c->copies};
            left -= c->need;
          } else {
            rest.push_back(c);
          }
        }
        if (rest.size() == pending.size())
          break;
        pending = rest;
      }
      for (Chain *c : pending) {
        if (!c->fixedRuns || c->copies > 1 || share < 1)
          return c->start->emitOpError("is a host chain of ")
                 << c->need << " BDs; with the memtile's other host chains it "
                 << "takes more than the " << kMemtileActiveBDs
                 << " BDs a memtile holds active at once, and it "
                 << (c->fixedRuns ? "cannot be cut into segments"
                                  : "runs a run-time number of times; only "
                                    "a fixed number of runs is cut into "
                                    "segments");
        plans[hostChainKey(c->start)] = {share, 1};
      }
    }
    return plans;
  }

  LogicalResult moveHostChainsToTemplates(AIE::DeviceOp device) {
    // One start at a time: unlinking one can move the next start of its
    // memtile into the region's entry block (a new op).
    auto nextStart = [&]() {
      AIE::DMAStartOp found = nullptr;
      device.walk([&](AIE::DMAStartOp s) {
        if (!found && (s->hasAttr("air.host_chain_runs") ||
                       s->hasAttr("air.host_chain_runs_from")))
          found = s;
      });
      return found;
    };
    if (!nextStart())
      return success();
    AIE::RuntimeSequenceOp seq = nullptr;
    device.walk([&](AIE::RuntimeSequenceOp s) {
      if (s.getSymName() == "__air_issue_templates")
        seq = s;
    });
    OpBuilder cb(device.getBody()->getTerminator());
    if (!seq) {
      seq = AIE::RuntimeSequenceOp::create(cb, device.getLoc(),
                                           "__air_issue_templates", nullptr,
                                           nullptr, nullptr, nullptr);
      cb.createBlock(&seq.getBody());
    }
    FailureOr<llvm::DenseMap<HostChainKey, HostChainPlan>> plans =
        planHostChains(device);
    if (failed(plans))
      return failure();
    while (AIE::DMAStartOp start = nextStart()) {
      auto mem = dyn_cast<AIE::MemTileDMAOp>(start->getParentOp());
      if (!mem)
        return start->emitOpError("a host chain must be a memtile's");
      Location loc = start.getLoc();
      // (a run-time count: the host sets the repeat count, see airrt-to-npu)
      auto runsAttr = start->getAttrOfType<IntegerAttr>("air.host_chain_runs");
      int64_t runs = runsAttr ? runsAttr.getInt() : 1;
      // The chain's blocks, from its first BD around to the one that closes
      // the circle, or to the last BD of a finite chain.
      SmallVector<Block *> chain = hostChainBlocks(start);
      // Cut into segments (air.host_chain_segment: index, count, the chain's
      // runs per dispatch, the chain) the host runs one after another, each
      // its own task, finite, run once per run of the chain; or a send chain
      // in copies. See planHostChains.
      HostChainPlan plan{static_cast<int64_t>(chain.size()), 1};
      if (auto it = plans->find(hostChainKey(start)); it != plans->end())
        plan = it->second;
      int64_t segSize = std::min<int64_t>(plan.segSize, chain.size());
      int64_t nseg = llvm::divideCeil(chain.size(), segSize);
      int64_t group = hostChainGroups++;
      int64_t copies = plan.copies;
      runs /= copies;
      for (int64_t k = 0; k < nseg; k++) {
        SmallVector<Block *> blocks;
        for (int64_t c = 0; c < copies; c++)
          llvm::append_range(
              blocks,
              ArrayRef<Block *>(chain).slice(
                  k * segSize,
                  std::min<int64_t>(segSize, chain.size() - k * segSize)));
        cb.setInsertionPointToEnd(&seq.getBody().front());
        auto task = AIEX::DMAConfigureTaskOp::create(
            cb, loc, cb.getIndexType(), mem.getTile(), start.getChannelDir(),
            start.getChannelIndex(), /*issue_token=*/true,
            /*repeat_count=*/nseg > 1 ? 0 : runs - 1,
            /*repeat_count_val=*/Value(),
            /*packet=*/nullptr, /*out_of_order=*/false, /*alloc=*/nullptr);
        task->setAttr("air.host_chain", cb.getUnitAttr());
        if (nseg > 1)
          task->setAttr("air.host_chain_segment",
                        cb.getDenseI64ArrayAttr({k, nseg, runs, group}));
        for (StringRef name :
             {"air.host_chain_aliases", "air.host_chain_runs_from",
              "air.host_chain_runs_static", "air.host_chain_runs_div"})
          if (auto a = start->getAttr(name))
            task->setAttr(name, a);
        IRMapping map;
        SmallVector<Block *> made;
        for (size_t i = 0; i < blocks.size(); i++)
          made.push_back(cb.createBlock(&task.getBody(), task.getBody().end()));
        Block *entry = &task.getBody().front();
        for (auto [i, b] : llvm::enumerate(blocks)) {
          OpBuilder tb = OpBuilder::atBlockEnd(made[i]);
          for (Operation &op : *b) {
            // constants of the memtile_dma (lock counts): into the task
            for (Value v : op.getOperands())
              if (!map.contains(v))
                if (auto c = v.getDefiningOp<arith::ConstantOp>())
                  if (c->getParentRegion() == start->getParentRegion()) {
                    OpBuilder eb = OpBuilder::atBlockBegin(entry);
                    map.map(v, eb.clone(*c)->getResult(0));
                  }
            // (a fill that waits for no reads -- the first of a dispatch, see
            // getFillLockCounts -- waits for the lock to be back at its initial
            // value, which the previous dispatch leaves it at. A BD takes an
            // acquire with its release, and an acquire >= 0 is encoded as
            // "acquire when the lock is 0"; an equal acquire takes nothing.)
            if (auto use = dyn_cast<AIE::UseLockOp>(op))
              if (use.acquireGE())
                if (auto v = use.getConstantValue(); succeeded(v) && *v == 0)
                  if (auto lock = use.getLock().getDefiningOp<AIE::LockOp>()) {
                    auto init = lock.getInit() ? *lock.getInit() : 0;
                    OpBuilder eb = OpBuilder::atBlockBegin(entry);
                    Value c = arith::ConstantOp::create(
                        eb, loc, eb.getI32IntegerAttr(init));
                    AIE::UseLockOp::create(tb, loc,
                                           map.lookupOrDefault(use.getLock()),
                                           AIE::LockAction::Acquire, c,
                                           /*blocking=*/nullptr);
                    continue;
                  }
            // the chain's next BD: the next of the task, or its end
            if (isa<AIE::NextBDOp>(op)) {
              if (i + 1 < made.size())
                AIE::NextBDOp::create(tb, loc, made[i + 1]);
              else
                AIE::EndOp::create(tb, loc);
              continue;
            }
            tb.clone(op, map);
          }
        }
      }
      // Unlink the start: what led to its block leads to the next start.
      Block *own = start->getBlock();
      Block *next = start->getSuccessor(1);
      if (own->hasNoPredecessors()) {
        // the region's entry: it takes the next start (or the end) itself
        OpBuilder eb(start);
        Operation *nextTerm = next->getTerminator();
        bool nextIsStartOnly =
            isa<AIE::DMAStartOp>(nextTerm) && &next->front() == nextTerm;
        if (nextIsStartOnly) {
          eb.clone(*nextTerm);
          start->erase();
          nextTerm->erase();
          next->erase();
        } else {
          AIE::EndOp::create(eb, loc);
          start->erase();
          if (next->hasNoPredecessors())
            next->erase();
        }
      } else {
        for (Block *pred : llvm::to_vector(own->getPredecessors())) {
          Operation *t = pred->getTerminator();
          for (unsigned i = 0; i < t->getNumSuccessors(); i++)
            if (t->getSuccessor(i) == own)
              t->setSuccessor(next, i);
        }
        start->erase();
        own->erase();
      }
      // (a finite chain's end, now led to by nothing)
      Block *finiteEnd = nullptr;
      if (auto last = dyn_cast<AIE::NextBDOp>(chain.back()->getTerminator()))
        if (!llvm::is_contained(chain, last.getDest()))
          finiteEnd = last.getDest();
      for (Block *b : chain)
        b->getTerminator()->erase();
      for (Block *b : chain)
        b->erase();
      if (finiteEnd && finiteEnd->hasNoPredecessors() &&
          !finiteEnd->isEntryBlock())
        finiteEnd->erase();
    }
    return success();
  }

  // Start, from its core, every L3 put a herd addresses with a value it
  // computes (see lowerDeviceIssue). The put is the host's half: it gets a
  // pinned shim BD and the core lock the host releases once it is armed.
  LogicalResult
  lowerDeviceIssuedPuts(AIE::DeviceOp device,
                        ArrayRef<air::MemcpyInterface> shimMemcpyIfOps,
                        ArrayRef<air::LaunchOp> launches) {
    llvm::DenseMap<int64_t, air::ChannelPutOp> arms;
    for (auto op : shimMemcpyIfOps)
      if (auto put = dyn_cast<air::ChannelPutOp>(op.getOperation()))
        if (auto id = put->getAttrOfType<IntegerAttr>("air.device_issue")) {
          auto [it, isNew] = arms.try_emplace(id.getInt(), put);
          if (!isNew && it->second != put)
            return put->emitOpError("shares its air.device_issue id with "
                                    "another L3 transfer");
        }
    if (failed(moveHostChainsToTemplates(device)))
      return failure();
    // Host issues cloned in with the launch's transfers are lowered on the
    // host side; their copies here are dead.
    SmallVector<air::ChannelIssueOp> issues;
    device.walk([&](air::ChannelIssueOp op) {
      if (op->getParentOfType<AIE::CoreOp>())
        issues.push_back(op);
      else
        op.erase();
    });
    // Descriptors a core or the host patches on a memtile or core tile, by
    // issue id.
    llvm::DenseMap<int64_t, AIEX::DMAConfigureTaskOp> templates;
    device.walk([&](AIEX::DMAConfigureTaskOp chain) {
      if (auto id = chain->getAttrOfType<IntegerAttr>("air.device_issue"))
        templates[id.getInt()] = chain;
    });
    if (issues.empty() && templates.empty() && arms.empty())
      return success();

    // Every tile gets a controller id, and each shim's task-complete tokens
    // are routed out under it, so no flow here may take one.
    const auto &tm = device.getTargetModel();
    auto controllerIds = tm.getTileToControllerIdMap(true);
    auto freePacketId = [&]() {
      int id = 1;
      while (claimedPacketIDs.count(id) ||
             llvm::any_of(controllerIds,
                          [&](auto &kv) { return kv.second == id; }))
        ++id;
      claimedPacketIDs.insert(id);
      return id;
    };

    // The ids cores start, read before any issue is lowered (and erased).
    llvm::DenseSet<int64_t> coreIssued;
    for (air::ChannelIssueOp issue : issues)
      coreIssued.insert(issue.getIssueId());

    // A core patches either on-chip descriptors, which it writes, or shim
    // ones, whose DDR address it has to read first; not both.
    llvm::DenseMap<Operation *, bool> onChipCore;
    for (air::ChannelIssueOp issue : issues) {
      auto core = issue->getParentOfType<AIE::CoreOp>();
      bool onChip = templates.count(issue.getIssueId());
      auto [it, isNew] = onChipCore.try_emplace(core, onChip);
      if (!isNew && it->second != onChip)
        return issue->emitOpError(
            "is started by a core that also starts L3 transfers; a core "
            "starts either kind, not both");
    }

    llvm::DenseMap<Operation *, DeviceIssueCore> cores;
    llvm::DenseMap<Value, int> nextShimBd;
    llvm::DenseMap<std::pair<Value, int>, int> nextOnChipBd;
    for (air::ChannelIssueOp issue : issues) {
      int64_t id = issue.getIssueId();
      if (AIEX::DMAConfigureTaskOp chain = templates.lookup(id)) {
        auto tmpl = *chain.getBody().getOps<AIE::DMABDOp>().begin();
        auto buf = cast<AIE::BufferOp>(tmpl.getBuffer().getDefiningOp());
        Value target = buf.getTile();
        bool memtile = cast<AIE::TileLike>(target.getDefiningOp()).isMemTile();
        // Register offsets are the same in every tile of a kind.
        int col = 0, row = 0;
        if (auto t = target.getDefiningOp<AIE::TileOp>()) {
          col = t.getCol();
          row = t.getRow();
        } else {
          while (row < tm.rows() && !tm.isMemTile(col, row))
            row++;
        }
        int chan = chain->getAttrOfType<IntegerAttr>("air.device_issue_channel")
                       .getInt();
        auto dir = static_cast<AIE::DMAChannelDir>(
            chain->getAttrOfType<IntegerAttr>("air.device_issue_dir").getInt());
        if (tmpl.getPadDimensions())
          return issue->emitOpError(
              "starts a padded transfer; its descriptor's address word also "
              "holds the padding");
        auto core = issue->getParentOfType<AIE::CoreOp>();
        if (!cores.count(core)) {
          auto ic = setUpDeviceIssueCore(core, /*onChip=*/true);
          if (failed(ic))
            return failure();
          cores[core] = *ic;
        }
        DeviceIssueCore &ic = cores[core];
        auto tile = cast<AIE::TileOp>(core.getTile().getDefiningOp());
        auto [it, isNew] = ic.targetPackets.try_emplace(target);
        if (isNew) {
          it->second = {freePacketId(), -1};
          OpBuilder b(device.getBody()->getTerminator());
          createPacketFlowOp(b, it->second.first, tile, AIE::WireBundle::DMA,
                             ic.mm2s, target, AIE::WireBundle::TileControl, 0);
        }

        // Templates take the highest BDs a channel reaches: memtile channels
        // split theirs by parity. Unrolled copies of an issue share one.
        if (!tmpl.getBdId()) {
          int top = memtile ? (chan % 2 ? 47 : 23) : 15;
          int &next =
              nextOnChipBd.try_emplace({target, memtile ? chan % 2 : 0}, top)
                  .first->second;
          tmpl.setBdIdAttr(OpBuilder(tmpl).getI32IntegerAttr(next--));
        }
        uint32_t bdId = *tmpl.getBdId();
        OpBuilder ab(tmpl);
        chain->setAttr("air.device_issue_lock",
                       ab.getStringAttr(ic.ready.getSymName()->str()));
        // The core waits once per iteration; a dispatch runs the launch
        // once per trip of the loops around it.
        int64_t iterations = 0;
        for (air::LaunchOp launch : launches) {
          int64_t trips = 1;
          for (Operation *p = launch->getParentOp(); p && !isa<func::FuncOp>(p);
               p = p->getParentOp())
            if (auto loop = dyn_cast<scf::ForOp>(p)) {
              auto t = air::getStaticScfForTripCountAsInt(loop);
              if (!t)
                return issue->emitOpError(
                    "patches an on-chip descriptor under a launch repeated a "
                    "run-time number of times");
              trips *= *t;
            }
          iterations += trips;
        }
        chain->setAttr("air.device_issue_iterations",
                       ab.getI64IntegerAttr(std::max<int64_t>(iterations, 1)));

        // The word holding the address, as the runtime sequence writes it: a
        // memtile addresses its own memory in its middle window.
        const AIE::DmaBdLayout *layout = tm.getDmaBdLayout(col, row);
        int64_t addr = *buf.getAddress() + tmpl.getOffsetInBytes();
        if (memtile)
          addr += tm.getMemTileSize();
        uint32_t word = layout->bufferOffset.place(addr / 4);
        if (layout->bufferLength.word == layout->bufferOffset.word)
          word |= layout->bufferLength.place(tmpl.getLenInBytes() / 4);
        lowerOnChipIssue(issue, ic, col, row, dir, chan, bdId, it->second.first,
                         word,
                         cast<MemRefType>(buf.getType()).getElementType());
        continue;
      }
      air::ChannelPutOp arm = arms.lookup(id);
      if (!arm)
        return issue->emitOpError("has no host-side put to start");
      // One armed BD per put. A put started from a loop may be started by
      // copies of its issue (an unrolled loop): they share the BD. Any other
      // second issuer would queue one never armed.
      bool reused = arm->hasAttr("air.device_issue_count");
      auto count = arm->getAttrOfType<IntegerAttr>("air.device_issue_count");
      bool token = !count || count.getInt() != 0;
      auto armedBd = arm->getAttrOfType<IntegerAttr>("air.device_issue_bd");
      if (armedBd && !reused)
        return issue->emitOpError(
            "starts an L3 transfer another issue also starts");
      auto metadata = arm->getAttrOfType<ArrayAttr>("metadataArray");
      auto slot = air::getIndexToMetadataArrayFromChannelIndices(arm);
      if (!metadata || !slot || *slot < 0 ||
          static_cast<size_t>(*slot) >= metadata.size())
        return arm->emitOpError("has no shim allocation for its channel index");
      auto name =
          cast<DictionaryAttr>(metadata[*slot]).getAs<StringAttr>("base");
      auto alloc = air::lookupBySymName<AIE::ShimDMAAllocationOp>(
          device, name.getValue());
      if (!alloc || alloc.getChannelDir() != AIE::DMAChannelDir::MM2S)
        return arm->emitOpError("has no MM2S shim allocation in the device");
      Value shim = alloc.getTile();

      auto core = issue->getParentOfType<AIE::CoreOp>();
      if (!cores.count(core)) {
        auto ic = setUpDeviceIssueCore(core, /*onChip=*/false);
        if (failed(ic))
          return failure();
        cores[core] = *ic;
      }
      DeviceIssueCore &ic = cores[core];
      auto tile = cast<AIE::TileOp>(core.getTile().getDefiningOp());
      std::string lockName = "__air_device_issue_lock_" +
                             std::to_string(tile.getCol()) + "_" +
                             std::to_string(tile.getRow());
      // the BD's arm waits on one core's lock: only that core's copies share it
      auto armedLock = arm->getAttrOfType<StringAttr>("air.device_issue_lock");
      if (armedBd && armedLock && armedLock.getValue() != lockName)
        return issue->emitOpError(
            "starts an L3 transfer another core also starts");

      auto [it, isNew] = ic.targetPackets.try_emplace(shim);
      if (isNew) {
        it->second = {freePacketId(), freePacketId()};
        OpBuilder b(core);
        createPacketFlowOp(b, it->second.first, tile, AIE::WireBundle::DMA,
                           ic.mm2s, shim, AIE::WireBundle::TileControl, 0);
        b.setInsertionPoint(core);
        createPacketFlowOp(b, it->second.second, shim,
                           AIE::WireBundle::TileControl, 0, tile,
                           AIE::WireBundle::DMA, ic.s2mm);
        // Pin the controller id aiecc would assign: the host programs it into
        // the channel for the core's tokens (airrt-to-npu).
        Operation *shimOp = shim.getDefiningOp();
        if (!shimOp->hasAttr("controller_id"))
          shimOp->setAttr("controller_id",
                          AIE::PacketInfoAttr::get(
                              device.getContext(), 0,
                              controllerIds.lookup({tile.getCol(), 0})));
      }

      // Arms take the highest BDs of their shim; the host's tasks get the low
      // ones.
      int &next =
          nextShimBd
              .try_emplace(shim, tm.getNumBDs(AIE::AIETileType::ShimNOCTile))
              .first->second;
      uint32_t bdId = armedBd ? armedBd.getInt() : --next;
      lowerDeviceIssue(
          issue, ic, alloc.getChannelIndex(), bdId, it->second.first,
          it->second.second,
          cast<MemRefType>(arm.getMemref().getType()).getElementType(), reused,
          token);

      OpBuilder b(arm);
      arm->setAttr("air.device_issue_bd", b.getI32IntegerAttr(bdId));
      arm->setAttr("air.device_issue_lock", b.getStringAttr(lockName));
    }
    // L3 puts the host starts (no core issue names them): a pinned shim BD
    // the runtime sequence configures, then patches by control packets.
    for (auto &[id, arm] : arms) {
      if (coreIssued.contains(id) || templates.count(id))
        continue;
      auto metadata = arm->getAttrOfType<ArrayAttr>("metadataArray");
      auto slot = air::getIndexToMetadataArrayFromChannelIndices(arm);
      if (!metadata || !slot || *slot < 0 ||
          static_cast<size_t>(*slot) >= metadata.size())
        return arm->emitOpError("has no shim allocation for its channel index");
      auto name =
          cast<DictionaryAttr>(metadata[*slot]).getAs<StringAttr>("base");
      auto alloc = air::lookupBySymName<AIE::ShimDMAAllocationOp>(
          device, name.getValue());
      if (!alloc)
        return arm->emitOpError("has no shim allocation in the device");
      int &next = nextShimBd
                      .try_emplace(alloc.getTile(),
                                   tm.getNumBDs(AIE::AIETileType::ShimNOCTile))
                      .first->second;
      OpBuilder b(arm);
      arm->setAttr("air.device_issue_bd", b.getI32IntegerAttr(--next));
      arm->setAttr("air.host_issue", b.getUnitAttr());
    }

    // Templates the host starts: no core gave them a BD.
    for (auto &[id, chain] : templates) {
      auto tmpl = *chain.getBody().getOps<AIE::DMABDOp>().begin();
      if (tmpl.getBdId())
        continue;
      Value target =
          cast<AIE::BufferOp>(tmpl.getBuffer().getDefiningOp()).getTile();
      bool memtile = cast<AIE::TileLike>(target.getDefiningOp()).isMemTile();
      int chan = chain->getAttrOfType<IntegerAttr>("air.device_issue_channel")
                     .getInt();
      int top = memtile ? (chan % 2 ? 47 : 23) : 15;
      int &next =
          nextOnChipBd.try_emplace({target, memtile ? chan % 2 : 0}, top)
              .first->second;
      tmpl.setBdIdAttr(OpBuilder(tmpl).getI32IntegerAttr(next--));
    }
    return success();
  }

  // Assign a pkt_id for a shim (or trace) packet flow: monotonic global
  // counter, skipping any id already claimed by an intra-device flow in this
  // device. Records the assignment in claimedPacketIDs.
  int assignShimPacketID() {
    while (claimedPacketIDs.count(nextGlobalShimPacketID))
      ++nextGlobalShimPacketID;
    int id = nextGlobalShimPacketID++;
    claimedPacketIDs.insert(id);
    return id;
  }

  // Assign a pkt_id for an intra-device packet flow: lowest pkt_id not yet
  // claimed in this device. Records the assignment in claimedPacketIDs.
  int assignIntraDevicePacketID() {
    int id = 0;
    while (claimedPacketIDs.count(id))
      ++id;
    claimedPacketIDs.insert(id);
    return id;
  }

  // This method generates broadcast packet flow if found multiple flows with
  // the same source. TODO: packet flows sharing source do not always mean
  // broadcast.
  AIE::PacketFlowOp getPacketFlowOp(AIE::DeviceOp aie_device,
                                    mlir::Value source,
                                    xilinx::AIE::WireBundle sourceBundle,
                                    uint32_t sourceChannel, mlir::Value dest,
                                    xilinx::AIE::WireBundle destBundle,
                                    uint32_t destChannel, int flowID,
                                    bool keepPktHeader = false) {
    AIE::PacketFlowOp packetFlowOp = nullptr;
    for (auto pktFlowOp : aie_device.getOps<AIE::PacketFlowOp>()) {
      auto pktSrcOp = getPacketSourceOpInPacketFlowOp(pktFlowOp, source);
      if (!pktSrcOp)
        continue;
      auto pktSrcBundle = pktSrcOp.getBundle();
      if (pktSrcBundle != sourceBundle)
        continue;
      auto pktSrcChannel = pktSrcOp.getChannel();
      if (pktSrcChannel != (int)sourceChannel)
        continue;
      if (pktFlowOp.getID() != flowID)
        continue;
      packetFlowOp = pktFlowOp;
    }

    OpBuilder builder(aie_device);
    if (packetFlowOp) {
      auto pktDestOp = getPacketDestOpInPacketFlowOp(packetFlowOp, dest);
      if (pktDestOp) {
        auto pktDestBundle = pktDestOp.getBundle();
        auto pktDestChannel = pktDestOp.getChannel();
        if (pktDestBundle == destBundle && pktDestChannel == (int)destChannel) {
          return packetFlowOp;
        }
      }
      builder.setInsertionPoint(packetFlowOp.getBody()->getTerminator());
      AIE::PacketDestOp::create(builder, builder.getUnknownLoc(), dest,
                                destBundle, destChannel);
      return packetFlowOp;
    }

    builder.setInsertionPoint(aie_device.getBody()->getTerminator());
    return createPacketFlowOp(builder, flowID, source, sourceBundle,
                              sourceChannel, dest, destBundle, destChannel,
                              keepPktHeader ? builder.getBoolAttr(true)
                                            : mlir::BoolAttr());
  }

  /// Query an existing packet flow operation from within the AIE device.
  ///
  /// This method is used when looking up packet flows from operations that are
  /// already lowered within the aie.device operation. Since air.channel
  /// declarations are duplicated between the aie.device and its parent module,
  /// this method performs symbol name resolution to match the correct flow ID.
  ///
  /// \note Only air::ChannelInterface operations support packet-flow routing.
  ///       For non-channel memcpy operations, this returns null.
  AIE::PacketFlowOp getExistingPacketFlowOpFromDevice(
      mlir::Value source, xilinx::AIE::WireBundle sourceBundle,
      uint32_t sourceChannel, air::MemcpyInterface memcpyOp) {
    auto chanIfOp =
        dyn_cast_if_present<air::ChannelInterface>(memcpyOp.getOperation());
    if (!chanIfOp)
      return AIE::PacketFlowOp(); // Only air.channel_interface ops support
                                  // packet-flow routing.

    // packetIDForChannelName stores the pkt_id assigned at flow-creation time,
    // keyed by air.channel symbol name. Symbol names are stable across the
    // aie.device / parent module duplication of air.channel decls.
    auto it = packetIDForChannelName.find(chanIfOp.getChanName().str());
    if (it == packetIDForChannelName.end())
      return AIE::PacketFlowOp();
    return findPacketFlowOp(source, sourceBundle, sourceChannel,
                            /*checkFlowID=*/true, it->second);
  }

  /// Query an existing packet flow operation from the runtime function.
  ///
  /// This method is used when looking up packet flows from operations in the
  /// runtime func.func representation, where air.channel symbol linking works
  /// differently than within aie.device. No flowID matching is implemented
  /// because of that(TODO).
  ///
  /// \note This is a simpler lookup than getExistingPacketFlowOpFromDevice
  ///       because it doesn't need to resolve flowID through channel symbols.
  AIE::PacketFlowOp
  getExistingPacketFlowOpFromRuntime(mlir::Value source,
                                     xilinx::AIE::WireBundle sourceBundle,
                                     uint32_t sourceChannel) {
    // Search for the packet flow without flowID checking
    return findPacketFlowOp(source, sourceBundle, sourceChannel,
                            /*checkFlowID=*/false, /*flowID=*/-1);
  }

private:
  /// Core packet flow search logic shared by both device and runtime queries.
  ///
  /// This helper method encapsulates the common packet flow lookup logic,
  /// allowing both getExistingPacketFlowOpFromDevice and
  /// getExistingPacketFlowOpFromRuntime to reuse the same search implementation
  /// while differing only in whether they check the flowID.
  AIE::PacketFlowOp findPacketFlowOp(mlir::Value source,
                                     xilinx::AIE::WireBundle sourceBundle,
                                     uint32_t sourceChannel, bool checkFlowID,
                                     int flowID) {
    AIE::DeviceOp aieDeviceOp =
        source.getParentRegion()->getParentOfType<AIE::DeviceOp>();
    AIE::PacketFlowOp packetFlowOp = nullptr;

    // aie.packet_flow only sits directly in the device.
    for (auto pktFlowOp : aieDeviceOp.getOps<AIE::PacketFlowOp>()) {
      auto pktSrcOp = getPacketSourceOpInPacketFlowOp(pktFlowOp, source);
      if (!pktSrcOp)
        continue;

      auto pktSrcBundle = pktSrcOp.getBundle();
      if (pktSrcBundle != sourceBundle)
        continue;

      auto pktSrcChannel = pktSrcOp.getChannel();
      if (pktSrcChannel != (int)sourceChannel)
        continue;

      // Only check flowID if requested (device context requires it)
      if (checkFlowID && pktFlowOp.getID() != flowID)
        continue;

      packetFlowOp = pktFlowOp;
    }

    return packetFlowOp;
  }

public:
  // Cascade flow.

  // This helper function looks up or creates an AIE::CascadeFlowOp that
  // connects a given source tile to a destination tile.
  AIE::CascadeFlowOp getCascadeFlowOp(AIE::DeviceOp aie_device,
                                      mlir::Value source,
                                      xilinx::AIE::WireBundle sourceBundle,
                                      uint32_t sourceChannel, mlir::Value dest,
                                      xilinx::AIE::WireBundle destBundle,
                                      uint32_t destChannel) {
    AIE::CascadeFlowOp flowOp = nullptr;

    // Search the device for an existing CascadeFlowOp that matches the
    // source/dest tiles.
    aie_device.walk([&](Operation *op) {
      if (auto fop = dyn_cast_if_present<AIE::CascadeFlowOp>(op))
        if (source == fop.getSourceTile() && dest == fop.getDestTile())
          flowOp = fop;
    });

    // If found, return the existing flow.
    if (flowOp)
      return flowOp;

    // Otherwise, create a new CascadeFlowOp at the end of the device body.
    OpBuilder builder(aie_device);
    builder.setInsertionPoint(aie_device.getBody()->getTerminator());
    return AIE::CascadeFlowOp::create(builder, builder.getUnknownLoc(), source,
                                      dest);
  }

  /// Insert dummy air.channel.put or air.channel.get operations for L2 memrefs
  /// to ensure that the number of puts and gets match for each buffer.
  /// This helps prevent the risk if a race condition due to imbalanced lock
  /// allocated on both sides.
  ///
  /// For memrefs in L2 memory space:
  ///   - If there are more gets than puts: clone and insert dummy puts before
  ///   the first put
  ///   - If there are more puts than gets: clone and insert dummy gets after
  ///   the last get
  ///   - If the side with fewer ops has just one, insert nothing:
  ///   generateDmaBdProgram adds that side's lock-only BDs around its transfer
  ///
  /// \param aieDevice The surrounding aie.device operation to walk.
  /// \param builder An OpBuilder to insert new operations.
  ///
  void insertDummyChannelOpsForL2Memrefs(AIE::DeviceOp aieDevice,
                                         OpBuilder &builder) {
    // Map from L2 memref -> (list of puts, list of gets).
    // Use DenseMap for fast lookup, but track walk-order in a separate vector
    // to ensure deterministic iteration (DenseMap iterates in pointer-hash
    // order which varies with binary layout).
    llvm::DenseMap<Value, std::pair<llvm::SmallVector<air::ChannelPutOp>,
                                    llvm::SmallVector<air::ChannelGetOp>>>
        l2MemrefPutsGets;
    llvm::SmallVector<Value> l2MemrefOrder;

    // Walk all ChannelInterface ops under the device and categorize puts/gets
    // on L2 memrefs
    aieDevice.walk<mlir::WalkOrder::PreOrder, ForwardDominanceIterator<>>(
        [&](air::ChannelInterface chanI) {
          auto memrefTy =
              dyn_cast_if_present<BaseMemRefType>(chanI.getMemref().getType());
          if (!memrefTy || !air::isL2(memrefTy))
            return mlir::WalkResult::advance();

          Value memref = chanI.getMemref();
          if (!l2MemrefPutsGets.count(memref))
            l2MemrefOrder.push_back(memref);

          if (auto chanPut =
                  dyn_cast_if_present<air::ChannelPutOp>(chanI.getOperation()))
            l2MemrefPutsGets[memref].first.push_back(chanPut);
          else if (auto chanGet = dyn_cast_if_present<air::ChannelGetOp>(
                       chanI.getOperation()))
            l2MemrefPutsGets[memref].second.push_back(chanGet);

          return mlir::WalkResult::advance();
        });

    // Balance puts and gets by inserting dummy ops (iterate in walk order
    // for deterministic output regardless of binary layout)
    for (Value memref : l2MemrefOrder) {
      auto &putsAndGets = l2MemrefPutsGets[memref];
      auto &[puts, gets] = putsAndGets;
      if (puts.empty() || gets.empty())
        continue; // Skip buffers that only appear in one direction
      // A phased buffer's transfers are ordered by a ring of locks
      // (generateDmaBdProgram) and take no dummies.
      if (air::getPhasedTransfers(memref))
        continue;
      // A chain-locked buffer orders its channels with its own locks and
      // needs no balancing.
      Operation *def = memref.getDefiningOp();
      if (auto exec = dyn_cast_if_present<air::ExecuteOp>(def))
        for (auto alloc : exec.getOps<memref::AllocOp>())
          def = alloc.getOperation();
      if (def && def->hasAttr(air::attrs::ChainLock))
        continue;
      if (def && def->hasAttr(air::attrs::CountedLock))
        continue;
      // use-lock-race-condition-fix-auto balances a buffer only when each
      // many-side transfer has a channel to itself, or when the other side is
      // one transfer and the many side's transfers group by channel; see
      // air::attrs::CountedLock.
      if (lockRaceFixAuto) {
        SmallVector<air::ChannelInterface> manySide;
        if (puts.size() < gets.size())
          manySide.append(gets.begin(), gets.end());
        else
          manySide.append(puts.begin(), puts.end());
        // Two transfers are on different endpoints only if that is provable:
        // different channels, or a constant index that differs. Indices not
        // known to differ may name the same endpoint.
        auto differ = [](const air::ChannelEndpointKey &a,
                         const air::ChannelEndpointKey &b) {
          if (a.name != b.name)
            return true;
          if (a.constIndices.size() != b.constIndices.size())
            return false;
          for (auto it : llvm::zip(a.constIndices, b.constIndices))
            if (std::get<0>(it) && std::get<1>(it) &&
                *std::get<0>(it) != *std::get<1>(it))
              return true;
          return false;
        };
        SmallVector<air::ChannelEndpointKey> endpoints;
        for (air::ChannelInterface op : manySide)
          endpoints.push_back(air::getChannelEndpointKey(op));
        // Grouped: every two transfers are provably on different channels or
        // provably on the same one, and not all on one. With one transfer on
        // the other side, that transfer then holds a lock pair per channel
        // counting the channel's transfers; see generateDmaBdProgram. A
        // re-fed buffer's lock counts are set by its re-feed count instead.
        auto refed = [](air::ChannelInterface op) {
          return air::getRefeedCount(op) > 1;
        };
        bool channelEach = endpoints.size() > 1;
        bool grouped = std::min(puts.size(), gets.size()) == 1 &&
                       !(def && air::getRefeedCount(def) > 1) &&
                       llvm::none_of(puts, refed) && llvm::none_of(gets, refed);
        bool split = false;
        for (unsigned i = 0; i < endpoints.size(); i++)
          for (unsigned j = i + 1; j < endpoints.size(); j++) {
            bool d = differ(endpoints[i], endpoints[j]);
            split |= d;
            channelEach &= d;
            grouped &=
                d || air::sameChannelEndpoint(endpoints[i], endpoints[j]);
          }
        if (!channelEach && !(grouped && split)) {
          if (def)
            def->setAttr(air::attrs::CountedLock, builder.getUnitAttr());
          continue;
        }
      }

      unsigned numOpsToClone = 0;
      Operation *templateOp = nullptr;

      // Determine imbalance pattern and insertion point
      if (puts.size() < gets.size()) {
        // "Join" pattern — add dummy puts
        builder.setInsertionPoint(puts.front());
        templateOp = puts.front();
        numOpsToClone = gets.size() - puts.size();
      } else if (gets.size() < puts.size()) {
        // "Distribute" pattern — add dummy gets
        builder.setInsertionPointAfter(gets.back());
        templateOp = gets.back();
        numOpsToClone = puts.size() - gets.size();
      } else {
        continue; // Already balanced
      }
      if (std::min(puts.size(), gets.size()) == 1)
        continue;

      // Constants for dummy sizes: zero offset, one element
      Value zeroIdx =
          arith::ConstantIndexOp::create(builder, builder.getUnknownLoc(), 0);
      Value oneIdx =
          arith::ConstantIndexOp::create(builder, builder.getUnknownLoc(), 1);

      // Use the original op as a template to emit new dummy ops
      auto templateAsyncIf =
          dyn_cast_if_present<air::AsyncOpInterface>(templateOp);
      auto templateChanIf =
          dyn_cast_if_present<air::ChannelInterface>(templateOp);
      if (!templateAsyncIf || !templateChanIf)
        llvm::reportFatalInternalError(
            "dummy channel op template is not an async channel op");

      for (unsigned i = 0; i < numOpsToClone; ++i) {
        if (isa<air::ChannelPutOp>(templateOp)) {
          air::ChannelPutOp::create(
              builder, templateOp->getLoc(), templateOp->getResultTypes(),
              templateAsyncIf.getAsyncDependencies(),
              templateChanIf.getChanName(), templateChanIf.getIndices(),
              templateChanIf.getMemref(),
              /*sizes*/ SmallVector<Value>{zeroIdx},
              /*offsets*/ SmallVector<Value>{zeroIdx},
              /*steps*/ SmallVector<Value>{oneIdx},
              /*pad_before=*/nullptr, /*pad_after=*/nullptr);
        } else if (isa<air::ChannelGetOp>(templateOp)) {
          air::ChannelGetOp::create(
              builder, templateOp->getLoc(), templateOp->getResultTypes(),
              templateAsyncIf.getAsyncDependencies(),
              templateChanIf.getChanName(), templateChanIf.getIndices(),
              templateChanIf.getMemref(),
              /*sizes*/ SmallVector<Value>{zeroIdx},
              /*offsets*/ SmallVector<Value>{zeroIdx},
              /*steps*/ SmallVector<Value>{oneIdx},
              /*pad_before=*/nullptr, /*pad_after=*/nullptr);
        }
      }
    }
  }

  // Clone data movement ops to and from memtile and shim tile DMAs
  // If targetLaunches is not empty, only clone ops from those launches.
  void
  cloneL2AndL3MemcpysToDeviceOp(OpBuilder &builder, AIE::DeviceOp aie_device,
                                ModuleOp module, bool clone_l2, bool clone_l3,
                                bool lock_race_condition_fix = true,
                                ArrayRef<air::LaunchOp> targetLaunches = {},
                                ArrayRef<air::SegmentOp> bodies = {}) {

    if (!clone_l2 && !clone_l3)
      return;

    auto ctx = builder.getContext();

    Operation *t = nullptr;
    for (auto tile_op : aie_device.getBody()->getOps<AIE::TileOp>()) {
      t = tile_op.getOperation();
    }
    builder.setInsertionPointAfter(t);
    IRMapping remap;

    // Set up segment operand -> constant remapping.
    // For unrolled segments (totalUnroll > 1), use the stored unroll indices.
    // For non-unrolled segments (totalUnroll == 1), also remap segment IDs to
    // constant 0 so that channel ops using segment indices as channel bundle
    // positions get properly specialized (e.g., ChannelPut with indices=[seg_x]
    // becomes indices=[0]).
    {
      int64_t unrollX = 0;
      int64_t unrollY = 0;
      if (auto unrollXAttr =
              aie_device->getAttrOfType<IntegerAttr>("segment_unroll_x"))
        unrollX = unrollXAttr.getInt();
      if (auto unrollYAttr =
              aie_device->getAttrOfType<IntegerAttr>("segment_unroll_y"))
        unrollY = unrollYAttr.getInt();
      for (auto func : module.getOps<func::FuncOp>()) {
        func.walk([&](air::SegmentOp segOp) {
          auto segIds = segOp.getIds();
          if (segIds.size() >= 1) {
            remap.map(segIds[0],
                      arith::ConstantIndexOp::create(
                          builder, builder.getUnknownLoc(), unrollX));
          }
          if (segIds.size() >= 2) {
            remap.map(segIds[1],
                      arith::ConstantIndexOp::create(
                          builder, builder.getUnknownLoc(), unrollY));
          }
        });
      }
    }

    // Map index-typed segment kernel arguments to constant 0.  When a
    // segment receives launch iteration indices as kernel arguments (e.g.,
    // for computing L3 subview offsets), those SSA values live outside the
    // aie.device's isolated-from-above region.  At the device level the
    // actual offsets are handled by the shimDMA / NPU instruction sequence,
    // so zero is the correct placeholder.
    // An integer segment argument is a run-time scalar, such as a loop's trip
    // count. The device has no value for it: memtile DMAs that repeat it must
    // form a buffer rotation, which runs as a circular BD chain and takes no
    // count, and the shim side runs it from the instruction sequence. So is
    // an index argument that a loop's bounds or step are computed from. Only
    // through use chains, not into the regions of the ops on them: a herd that
    // takes the argument, or a switch on it, holds loops of its own.
    auto boundsLoop = [](Value v) {
      SmallVector<Value> work{v};
      DenseSet<Value> seen{v};
      while (!work.empty()) {
        Value x = work.pop_back_val();
        for (Operation *user : x.getUsers()) {
          if (auto loop = dyn_cast<scf::ForOp>(user))
            if (x == loop.getLowerBound() || x == loop.getUpperBound() ||
                x == loop.getStep())
              return true;
          for (Value r : user->getResults())
            if (seen.insert(r).second)
              work.push_back(r);
        }
      }
      return false;
    };
    for (auto func : module.getOps<func::FuncOp>()) {
      func.walk([&](air::SegmentOp segOp) {
        for (unsigned i = 0, e = segOp.getNumKernelOperands(); i < e; i++) {
          Value karg = segOp.getKernelArgument(i);
          if (remap.contains(karg))
            continue;
          if (isa<IndexType>(karg.getType()) && !boundsLoop(karg))
            remap.map(karg, arith::ConstantIndexOp::create(
                                builder, builder.getUnknownLoc(), 0));
          else if (isa<IntegerType, IndexType>(karg.getType()))
            remap.map(karg,
                      ub::PoisonOp::create(builder, builder.getUnknownLoc(),
                                           karg.getType()));
        }
      });
    }

    // Pre-create AIE::ExternalBufferOp for any L3 memrefs that will be used
    // by cloned ops. This is necessary because aie.device is an isolated-from-
    // above region and cannot reference values defined outside it.
    llvm::DenseSet<Value> l3MemrefsHandled;
    for (auto func : module.getOps<func::FuncOp>()) {
      func.walk([&](Operation *op) {
        // Skip ops that won't be cloned
        if (isa<air::LaunchOp, func::FuncOp, air::HerdOp>(op))
          return WalkResult::advance();
        if (isa<air::LaunchTerminatorOp, air::SegmentTerminatorOp,
                func::ReturnOp, air::WaitAllOp>(op))
          return WalkResult::advance();
        // Filter by target launch
        if (!targetLaunches.empty()) {
          auto parentLaunch = op->getParentOfType<air::LaunchOp>();
          if (!parentLaunch ||
              !llvm::is_contained(targetLaunches, parentLaunch))
            return WalkResult::advance();
        }
        // Check for L3 memref operands
        for (auto operand : op->getOperands()) {
          auto memrefTy = dyn_cast_if_present<MemRefType>(operand.getType());
          if (!memrefTy)
            continue;
          if (!air::isL3(memrefTy))
            continue;
          // Skip if already handled
          if (l3MemrefsHandled.contains(operand))
            continue;
          l3MemrefsHandled.insert(operand);

          // Create AIE::ExternalBufferOp for this L3 memref
          std::string sym_name = createSymbolName(aie_device.getOperation(),
                                                  "__air_external_buffer");
          auto extBuf = AIE::ExternalBufferOp::create(
              builder, builder.getUnknownLoc(), memrefTy,
              builder.getStringAttr(sym_name), /*address=*/nullptr);
          remap.map(operand, extBuf.getResult());
        }
        return WalkResult::advance();
      });
    }

    SmallVector<func::FuncOp> funcs;
    module.walk<WalkOrder::PreOrder, ForwardDominanceIterator<>>(
        [&](func::FuncOp f) {
          funcs.push_back(f);
          return WalkResult::advance();
        });
    for (auto f : funcs) {
      f.walk<WalkOrder::PreOrder, ForwardDominanceIterator<>>(
          [&](Operation *op) {
            if (isa<air::LaunchOp, func::FuncOp>(op))
              return WalkResult::advance();
            // A segment repeating a body the device already holds adds no
            // memtile DMAs of its own.
            if (isa<air::SegmentOp>(op) && !bodies.empty() &&
                !llvm::is_contained(bodies, op))
              return WalkResult::skip();
            if (isa<air::SegmentOp>(op) && clone_l2)
              return WalkResult::advance();
            if (isa<air::HerdOp>(op))
              return WalkResult::skip();
            if (isa<air::LaunchTerminatorOp, air::SegmentTerminatorOp,
                    func::ReturnOp, air::WaitAllOp>(op))
              return WalkResult::advance();
            bool hasParentSegmentOp = op->getParentOfType<air::SegmentOp>();
            if (!clone_l3 && !hasParentSegmentOp)
              return WalkResult::advance();
            // Filter by target launch: if a targetLaunch is specified, only
            // clone ops that belong to that launch
            if (!targetLaunches.empty()) {
              auto parentLaunch = op->getParentOfType<air::LaunchOp>();
              // If the op is not inside any launch or is inside a different
              // launch, do not clone it.
              if (!parentLaunch ||
                  !llvm::is_contained(targetLaunches, parentLaunch))
                return WalkResult::advance();
            }
            builder.clone(*op, remap);
            return WalkResult::skip();
          });
    }

    // Remove ops which are irrelevant to L2 and L3 data movements.
    aie_device.walk([ctx](air::HierarchyInterface hierOp) {
      OpBuilder b(hierOp);
      for (auto r : hierOp->getResults()) {
        if (isa<air::AsyncTokenType>(r.getType())) {
          r.replaceAllUsesWith(
              air::WaitAllOp::create(b, hierOp->getLoc(),
                                     air::AsyncTokenType::get(ctx),
                                     air::getAsyncDependenciesFromOp(hierOp))
                  .getAsyncToken());
        }
      }
      hierOp->erase();
    });

    // Unroll scf.parallel. The cores outlineAIECores built from a template
    // had this applied there. As in lowerAirExecute: no region simplification
    // over the device.
    {
      ParkedCoreBodies parked(aie_device);
      (void)applyPatternsGreedily(
          aie_device, coreCleanupPatterns(ctx),
          GreedyRewriteConfig().setRegionSimplificationLevel(
              GreedySimplifyRegionLevel::Disabled));
    }

    // Substituting index operands, such as strides and offsets, to constant
    // zero for convenience. TODO: generalize this
    aie_device.walk([](air::ChannelInterface chanI) {
      OpBuilder b(chanI);
      auto offsets = chanI.getMixedOffsets();
      auto sizes = chanI.getMixedSizes();
      auto strides = chanI.getMixedStrides();
      for (auto ofr : llvm::concat<OpFoldResult>(offsets, sizes, strides)) {
        auto oper = dyn_cast_if_present<Value>(ofr);
        if (oper && !getConstantIntValue(oper)) {
          chanI->replaceUsesOfWith(
              oper, arith::ConstantIndexOp::create(b, b.getUnknownLoc(), 0));
        }
      }
    });

    // Generate dummy air.channel ops to balance the number of BDs at either
    // side of an L2 buffer, to protect against risks of race conditions.
    if (lock_race_condition_fix) {
      insertDummyChannelOpsForL2Memrefs(aie_device, builder);
    }
  }

  bool everyAIRChannelAccessIsContiguousRowMajor(
      std::vector<air::ChannelInterface> ops) {
    for (auto op : ops) {
      auto memref = op.getMemref();
      auto memrefShape = air::getTensorShape(memref.getType());
      // The default data access pattern is contiguous and row major.
      auto opSizes = op.getMixedSizes();
      auto opStrides = op.getMixedStrides();
      if (air::isDefaultDataAccessPattern(opSizes, opStrides))
        continue;
      if (opStrides.size() != memrefShape.size())
        return false;
      int current_stride = 1;
      for (int i = opStrides.size() - 1; i >= 0; i--) {
        if (*getConstantIntValue(opStrides[i]) != current_stride)
          return false;
        current_stride *= memrefShape[i];
      }
    }
    return true;
  }
  // Check whether every channel op in the vector has non-overlapping access
  // pattern, by exhaustively scan through pairs of air channel ops in the
  // vector.
  bool everyAIRChannelAccessIsNonOverlapping(
      std::vector<air::ChannelInterface> ops) {
    if (!everyAIRChannelAccessIsContiguousRowMajor(ops))
      return false; // Incontiguous or not row-major, NYI.
    for (unsigned i = 0; i + 1 < ops.size(); i++) {
      for (unsigned j = i + 1; j < ops.size(); j++) {
        air::ChannelInterface op1 = ops[i];
        air::ChannelInterface op2 = ops[j];
        auto op1Offsets = op1.getMixedOffsets();
        auto op2Offsets = op2.getMixedOffsets();
        auto op1Sizes = op1.getMixedSizes();
        auto op2Sizes = op2.getMixedSizes();
        if (op1Offsets.size() != op2Offsets.size())
          return false;
        if (op1Sizes.size() != op2Sizes.size())
          return false;
        bool isOverlappingPair =
            true; // True if every dimension is overlapping.
        for (unsigned k = 0; k < op1Offsets.size(); k++) {
          int op1Offset = *getConstantIntValue(op1Offsets[k]);
          int op2Offset = *getConstantIntValue(op2Offsets[k]);
          int op1LowerRange = op1Offset;
          int op1UpperRange = op1Offset + *getConstantIntValue(op1Sizes[k]);
          int op2LowerRange = op2Offset;
          int op2UpperRange = op2Offset + *getConstantIntValue(op2Sizes[k]);
          bool isOverlappingDim = false;
          if (op1Offset >= op2LowerRange && op1Offset < op2UpperRange)
            isOverlappingDim = true;
          else if (op2Offset >= op1LowerRange && op2Offset < op1UpperRange)
            isOverlappingDim = true;
          if (!isOverlappingDim)
            isOverlappingPair = false;
        }
        if (isOverlappingPair)
          return false;
      }
    }
    return true;
  }
  bool
  everyAIRChannelAccessIsNonOverlapping(std::vector<air::ChannelPutOp> &ops) {
    std::vector<air::ChannelInterface> chanOps;
    for (auto op : ops)
      chanOps.push_back(op);
    return everyAIRChannelAccessIsNonOverlapping(chanOps);
  }
  bool
  everyAIRChannelAccessIsNonOverlapping(std::vector<air::ChannelGetOp> &ops) {
    std::vector<air::ChannelInterface> chanOps;
    for (auto op : ops)
      chanOps.push_back(op);
    return everyAIRChannelAccessIsNonOverlapping(chanOps);
  }
  bool hasSinglePutAndGet(air::ChannelOp chan) {
    auto puts = getChannelPutOpThroughSymbol(
        chan, chan->getParentOfType<AIE::DeviceOp>());
    auto gets = getChannelGetOpThroughSymbol(
        chan, chan->getParentOfType<AIE::DeviceOp>());
    return puts.size() == 1 && gets.size() == 1;
  }

  void partitionMemref(std::vector<air::ChannelPutOp> &puts,
                       std::vector<air::ChannelGetOp> &gets) {
    std::map<int, SmallVector<air::ChannelInterface>> chanOpPartitions;
    std::vector<int> keys;
    for (auto op : puts) {
      auto opOffsets = op.getMixedOffsets();
      if (opOffsets.empty())
        return; // Default access pattern (full memref), cannot partition.
      int firstOffset = *getConstantIntValue(opOffsets.front());
      push_back_if_unique<int>(keys, firstOffset);
      if (!chanOpPartitions.count(firstOffset))
        chanOpPartitions[firstOffset] = SmallVector<air::ChannelInterface>{op};
      else
        chanOpPartitions[firstOffset].push_back(op);
    }
    for (auto op : gets) {
      auto opOffsets = op.getMixedOffsets();
      if (opOffsets.empty())
        return; // Default access pattern (full memref), cannot partition.
      int firstOffset = *getConstantIntValue(opOffsets.front());
      push_back_if_unique<int>(keys, firstOffset);
      if (!chanOpPartitions.count(firstOffset))
        chanOpPartitions[firstOffset] = SmallVector<air::ChannelInterface>{op};
      else
        chanOpPartitions[firstOffset].push_back(op);
    }
    for (auto key : keys) {
      auto memref = chanOpPartitions[key][0].getMemref();
      auto allocOp = memref.getDefiningOp();
      MemRefType ty = llvm::cast<MemRefType>(memref.getType());
      SmallVector<int64_t> newMemrefShape;
      for (unsigned i = 0; i < air::getTensorShape(ty).size(); i++) {
        newMemrefShape.push_back(air::getTensorShape(ty)[i]);
      }
      for (auto op : chanOpPartitions[key])
        if (op.getMixedSizes().size() == newMemrefShape.size()) {
          newMemrefShape.front() =
              *getConstantIntValue(op.getMixedSizes().front());
          break;
        }

      OpBuilder builder(allocOp);
      auto loc = allocOp->getLoc();
      Value newMemref = memref::AllocOp::create(
          builder, loc,
          MemRefType::get(newMemrefShape, ty.getElementType(),
                          ty.getLayout().getAffineMap(), ty.getMemorySpace()));
      for (StringRef name : {air::attrs::ChainLock, air::attrs::CountedLock,
                             air::attrs::L2BufferId})
        if (Attribute attr = allocOp->getAttr(name))
          newMemref.getDefiningOp()->setAttr(name, attr);
      for (auto op : chanOpPartitions[key]) {
        int memrefOperandOffset =
            dyn_cast_if_present<air::AsyncOpInterface>(op.getOperation())
                .getAsyncDependencies()
                .size();
        auto &memrefOpOper = op->getOpOperand(memrefOperandOffset);
        memrefOpOper.assign(newMemref);
        // The partitioned memref starts at 0 in its outermost dimension.
        SmallVector<OpFoldResult> newOffsets = op.getMixedOffsets();
        newOffsets.front() = builder.getIndexAttr(0);
        op.setMixedOffsets(newOffsets);
        // Update strides (contiguous, row-major) after memref tiling.
        SmallVector<Value> offsets;
        SmallVector<Value> wraps;
        SmallVector<Value> strides;
        // One dimensional default stride value.
        if (op.getMixedSizes().size() == 1)
          strides.push_back(arith::ConstantIndexOp::create(builder, loc, 1));
        else
          air::populateDefaultWrapsAndStrides(builder, newMemref, offsets,
                                              wraps, strides);
        SmallVector<OpFoldResult> newStrides = getAsOpFoldResult(strides);
        newStrides.resize(op.getMixedStrides().size());
        op.setMixedStrides(newStrides);
      }
    }
  }

  // Optimize L2 (memtile) buffer allocation by attempting to partition
  // non-overlapping L2 memref accesses into (upto M, where M is the number of
  // memtiles being allocated to) separate memrefs.
  void specializeL2MemrefsIntoMemtiles(AIE::DeviceOp d) {
    // Get all memtiles to place L2 memrefs onto.
    std::vector<AIE::TileLike> memtiles = getMemtilesFromDeviceOp(d);
    if (memtiles.empty())
      return;
    int maxMemtileS2MM = air::getNumTileDMAChannels(memtiles[0], false);
    int maxMemtileMM2S = air::getNumTileDMAChannels(memtiles[0], true);

    // Get L2 memrefs which require partitioning, due to having more channel
    // puts/gets than memtile hardware limit.
    std::vector<Value> memrefs;
    d.walk([&](memref::AllocOp allocOp) {
      auto memref = allocOp.getMemref();
      auto memrefTy = llvm::cast<MemRefType>(memref.getType());
      if (air::isL2(memrefTy)) {
        // Count the number of unique incoming and outgoing channels.
        std::vector<std::string> uniqueS2MMChannels;
        std::vector<std::string> uniqueMM2SChannels;
        for (auto user : memref.getUsers()) {
          if (auto get = dyn_cast_if_present<air::ChannelGetOp>(user))
            push_back_if_unique<std::string>(uniqueS2MMChannels,
                                             get.getChanName().str());
          else if (auto put = dyn_cast_if_present<air::ChannelPutOp>(user))
            push_back_if_unique<std::string>(uniqueMM2SChannels,
                                             put.getChanName().str());
        }
        bool tooManyChannelConnections =
            (int)uniqueS2MMChannels.size() > maxMemtileS2MM ||
            (int)uniqueMM2SChannels.size() > maxMemtileMM2S;
        if (tooManyChannelConnections) {
          if (auto exec =
                  dyn_cast_if_present<air::ExecuteOp>(allocOp->getParentOp()))
            memrefs.push_back(exec->getResult(1));
          else
            memrefs.push_back(memref);
        }
      }
    });
    if (memrefs.empty())
      return;

    // Tile the memrefs based on air.channel put/get access pattern.
    for (auto memref : memrefs) {
      std::vector<air::ChannelPutOp> puts;
      std::vector<air::ChannelGetOp> gets;
      for (auto user : memref.getUsers()) {
        if (auto put = dyn_cast_if_present<air::ChannelPutOp>(user))
          puts.push_back(put);
        else if (auto get = dyn_cast_if_present<air::ChannelGetOp>(user))
          gets.push_back(get);
      }
      // Channels on one side only: the other side is not a channel, and
      // partitioning cannot rewrite it.
      if (puts.empty() || gets.empty())
        continue;
      if (everyAIRChannelAccessIsNonOverlapping(gets) &&
          everyAIRChannelAccessIsNonOverlapping(puts)) {
        partitionMemref(puts, gets);
      } else
        continue; // Multiple of puts and multiple of gets, NYI.
    }
  }

  template <typename T>
  LogicalResult
  placeDMAChannelsAndRouteFlows(AIE::DeviceOp aie_device,
                                air::ShimDMAAllocator &shim_dma_alloc,
                                air::MemTileDMAAllocator &memtile_dma_alloc,
                                air::TileDMAAllocator &tile_dma_alloc,
                                air::CascadeAllocator &core_cascade_alloc,
                                air::CoreStreamAllocator &core_stream_alloc,
                                AIRToAIEConversionOptions options) {

    std::vector<Operation *> dma_memcpy_ops;

    aie_device.walk(
        [&](T memcpyOp) { dma_memcpy_ops.push_back(memcpyOp.getOperation()); });

    // Step 1: Pair up memcpy ops into flow ops. Each entry in memcpy_flows is a
    // bundle of memcpy ops which share the same aie.flow.
    std::vector<air::MemcpyBundleAsFlow> memcpy_flows;
    // The bundle of each channel, by name. Pairing changes no IR, so the
    // channel declarations each op looks up can be memoized.
    llvm::StringMap<size_t> flowOfChannel;
    std::optional<air::ChannelLookupCacheScope> pairingLookups;
    pairingLookups.emplace();
    for (auto o : dma_memcpy_ops) {
      if (auto dma = dyn_cast_if_present<air::DmaMemcpyNdOp>(o)) {
        // DMA memcpy always creates a new flow bundle.
        air::MemcpyBundleAsFlow flow = air::MemcpyBundleAsFlow(dma);
        if (failed(flow.pushBackMemcpyOpToBundle(dma)))
          return failure();
        memcpy_flows.push_back(flow);
      } else if (auto putget = dyn_cast_if_present<air::ChannelInterface>(o)) {
        // Lookup channel declaration.
        auto chan = air::getChannelDeclarationThroughSymbol(putget);
        if (!chan) {
          putget->emitOpError("failed to get air.channel declaration.");
          return failure();
        }
        auto [it, isNew] = flowOfChannel.try_emplace(putget.getChanName(),
                                                     memcpy_flows.size());
        if (!isNew) {
          if (failed(memcpy_flows[it->second].pushBackMemcpyOpToBundle(putget)))
            return failure();
        } else {
          // Create new entry in memcpy_flows
          air::MemcpyBundleAsFlow flow = air::MemcpyBundleAsFlow(chan);
          if (failed(flow.pushBackMemcpyOpToBundle(putget)))
            return failure();
          memcpy_flows.push_back(flow);
        }
      } else {
        return o->emitOpError(
            "unknown memcpy op type. Expected air::MemcpyInterface.");
      }
    }
    // A core stream end joins its channel's flow: the far end gets a DMA
    // channel as usual, the core end a stream port.
    if constexpr (std::is_same_v<T, air::ChannelInterface>) {
      SmallVector<Operation *> streamEnds;
      aie_device.walk([&](Operation *op) {
        if (air::isCoreStreamEnd(op))
          streamEnds.push_back(op);
      });
      for (Operation *end : streamEnds) {
        auto endIf = cast<air::ChannelEndInterface>(end);
        auto chan = air::getChannelDeclarationOfEnd(endIf);
        if (!chan)
          return end->emitOpError("failed to get air.channel declaration.");
        auto [it, isNew] =
            flowOfChannel.try_emplace(endIf.getChanName(), memcpy_flows.size());
        if (isNew)
          memcpy_flows.push_back(air::MemcpyBundleAsFlow(chan));
        if (failed(memcpy_flows[it->second].pushBackCoreStreamEnd(end)))
          return failure();
      }
    }
    pairingLookups.reset();

    // Align shared-MM2S packet pkt_ids and launch-side L3 put IR order with
    // the receiver mem chain (herd-source order). See helper docs.
    air::sortPacketShimFlowsByReceiverOrder(memcpy_flows, aie_device);
    air::reorderL3PacketPutsByFlowOrder(aie_device, memcpy_flows);

    // Step 2: Allocate tile DMA channels, shim DMA channels and shim tiles.
    // Allocation adds tiles, locks and buffers but no channel ops, so channel
    // lookups can be memoized across it.
    LogicalResult r = success();
    {
      air::ChannelLookupCacheScope channelLookups;
      r = simpleDMAChannelAllocation(memcpy_flows, shim_dma_alloc,
                                     memtile_dma_alloc, tile_dma_alloc,
                                     core_cascade_alloc, core_stream_alloc);
    }
    if (failed(r))
      return r;

    // Steps 3 to 3f only reorder and move allocations, so the channel lookups
    // they make can be memoized.
    std::optional<air::ChannelLookupCacheScope> allocationLookups;
    allocationLookups.emplace();

    // Step 3: Sort all ops being allocated to each DMA channel, to avoid
    // ping-pong deadlock.
    tile_dma_alloc.sortMemcpyOps(dma_memcpy_ops);

    // Step 3b: with the per-channel op order final, move any compute-tile
    // S2MM chain that cannot stay in step with its per-dispatch packet
    // arrivals onto a spare channel of the same tile.
    tile_dma_alloc.repairS2MMChains(memcpy_flows);

    // Step 3c: packet multiplexing exists to exceed a tile's channel count, but
    // the allocator applies it before it ever looks for a free channel, so a
    // core can carry two independently-produced flows on one BD ring with its
    // other channel idle -- an arrival-order dependence nothing in the design
    // establishes, and a head-of-line deadlock when it goes the wrong way.
    // Spread what is left over the channels still free.
    //
    // After the repair, not before: the repair answers a sharper question (this
    // chain provably cannot stay in step) and picks its channel accordingly, so
    // letting the spread move first only overwrites a better-informed decision
    // with a positional one -- measurably, on three of the shipping decode
    // models, whose BD rings changed shape for no gain.
    tile_dma_alloc.spreadCollapsedPacketChannels(memcpy_flows);

    // Step 3d: the mirror check on the producer side. What is left after the
    // spread above is a chain the tile has no room to separate, and there is
    // nothing further to repair -- moving a producer to another MM2S would
    // change which port its flows leave from -- so a chain that still cannot
    // stay in step is rejected rather than emitted as a design that hangs.
    if (failed(tile_dma_alloc.verifyMM2SChains()))
      return failure();

    // Step 3e: the same redistribution at the shim, where the cost of a
    // needless collapse is not order but port diversity: flows squeezed
    // through one switchbox slave port deny the pathfinder the routes a
    // same-id convergent group elsewhere on the column needs. Redistribute
    // onto the free channels now that every allocation is known; collapse that
    // is load-bearing (bundled sub-channels, broadcasts, pinned/dedicated
    // flows) is left alone.
    shim_dma_alloc.spreadCollapsedPacketChannels(memcpy_flows, tile_dma_alloc);

    // Step 3f: with every channel final, reject a port two flows share in a way
    // the switchbox cannot carry. A tile out of free channels gets a flow
    // wrapped onto one already in use, whatever that one carries.
    if (failed(air::verifyDmaPortSharing(memcpy_flows)))
      return failure();
    allocationLookups.reset();

    // Step 4: Connect flows.
    //
    // Packet flows are assigned pkt_ids in two passes so that within one
    // device, no two packet flows share a pkt_id. (Pre-fix: shim and intra-
    // device flows ran independent 0-based counters, the first of each got
    // pkt_id=0, and switchbox arbiters silently mis-routed where their
    // physical routes crossed.) Each air.channel symbol maps to exactly one
    // pkt_id, recorded in packetIDForChannelName for broadcast reuse and for
    // lookup by getExistingPacketFlowOpFromDevice.
    //
    //   Pass 1: shim packet flows (assignShimPacketID -- monotonic global).
    //   Pass 2: intra-device packet flows (assignIntraDevicePacketID --
    //           lowest gap in claimedPacketIDs).
    //   Pass 3: stream and cascade flows (no pkt_id involved).
    auto isInvalidAlloc = [&](air::MemcpyBundleAsFlow &f, int j, int i) {
      if (!f.MM2S_alloc[j].getDmaTile() || !f.S2MM_alloc[i].getDmaTile()) {
        LLVM_DEBUG(llvm::dbgs()
                   << "AIRToAIE: skipping memcpy flow due to invalid DMA "
                      "tile allocation (MM2S or S2MM tile is null)\n");
        return true;
      }
      return false;
    };
    auto isShimFlowAt = [&](air::MemcpyBundleAsFlow &f, int j, int i) {
      return f.MM2S_alloc[j].getDmaTile().isShimNOCorPLTile() ||
             f.S2MM_alloc[i].getDmaTile().isShimNOCorPLTile();
    };
    // The flow-op key for packetIDForChannelName is the air.channel symbol
    // name. air.channel decls are duplicated under aie.device and its parent
    // module, so symbol name is the stable identifier across both contexts.
    auto getChannelName = [](air::MemcpyBundleAsFlow &f) -> std::string {
      if (auto chanOp = dyn_cast_if_present<air::ChannelOp>(f.air_flow_op))
        return chanOp.getSymName().str();
      return {};
    };
    // Assign or reuse a pkt_id for a packet flow. air.channel-rooted flows
    // dedupe by symbol name (broadcast: one source -> multiple receivers
    // share a pkt_id). Non-channel packet flows get a fresh id per call.
    auto assignOrLookupPacketID = [&](air::MemcpyBundleAsFlow &f,
                                      bool isShim) -> int {
      std::string chanName = getChannelName(f);
      if (chanName.empty())
        return isShim ? assignShimPacketID() : assignIntraDevicePacketID();
      auto [it, inserted] = packetIDForChannelName.try_emplace(chanName, -1);
      if (inserted)
        it->second =
            isShim ? assignShimPacketID() : assignIntraDevicePacketID();
      return it->second;
    };

    // Explicit per-destination packet ids pinned via the channel's `packet_ids`
    // array attribute. Read on-demand from the channel op (kept off the
    // MemcpyBundleAsFlow struct to avoid bloating it past the SmallVector
    // inline-size budget).
    auto getPinnedIDs = [](air::MemcpyBundleAsFlow &f) -> SmallVector<int> {
      SmallVector<int> ids;
      if (auto chanOp = dyn_cast_if_present<air::ChannelOp>(f.air_flow_op))
        if (auto attr = chanOp.getPacketIDs())
          for (auto idAttr : attr)
            // Verifier guarantees IntegerAttr elements in [0,31]; dyn_cast
            // keeps the pass robust on unverified IR (skip non-integer
            // entries).
            if (auto idInt = dyn_cast<IntegerAttr>(idAttr))
              ids.push_back((int)idInt.getInt());
      return ids;
    };

    // Pre-claim every explicitly-pinned packet id so the auto-assigner for
    // other flows skips them.
    for (auto &f : memcpy_flows)
      if (f.memcpyResourceType == "npu_dma_packet")
        for (int id : getPinnedIDs(f))
          claimedPacketIDs.insert(id);

    // Packet ids to emit for destination i. Normally one id (the shared
    // auto-assigned id memoized by channel name). When the channel pins
    // `packet_ids`:
    //   - N pinned ids with a SINGLE destination emits N flows (one per id) to
    //     that one dest -- every id routes to the same buffer and the
    //     kernel-written header carries the phase through to a later demux hop.
    //   - N pinned ids with multiple dests demuxes per-destination (dest i uses
    //     pinned[i]).
    //   - a SINGLE pinned id (incl. same-id N-producer convergence) is recorded
    //     in packetIDForChannelName so generateDmaBd STAMPS every producer
    //     (MM2S) and receiver (S2MM) BD with that id. Without this the pinned
    //     path left the map unset, so producers emitted UNTAGGED packets and
    //     the switchbox could not route N same-id sources onto one slave port.
    //   - MULTIPLE pinned ids are DELIBERATELY not recorded in
    //     packetIDForChannelName: under the pinned-multi-id contract the
    //     compute core writes the routing id into the payload header, so the
    //     DMA must NOT stamp/filter (generateDmaBd +
    //     labelMemcpyOpsWithPacketFlow both skip a channel with no map entry /
    //     >1 pinned id). The packet_flow ops alone install the switchbox
    //     routes.
    auto pktIDsForDest = [&](air::MemcpyBundleAsFlow &f, int i,
                             bool isShim) -> SmallVector<int> {
      auto pinned = getPinnedIDs(f);
      if (pinned.empty())
        return {assignOrLookupPacketID(f, isShim)};
      if (pinned.size() == 1) {
        std::string chanName = getChannelName(f);
        if (!chanName.empty())
          packetIDForChannelName[chanName] = pinned[0];
      }
      if (f.numS2MMAllocs == 1)
        return pinned; // N ids -> the single destination
      if (i < (int)pinned.size())
        return {pinned[i]}; // per-destination demux
      // Fewer pinned ids than destinations: the surplus dests fall back to
      // auto-assigned ids, silently mixing pinned + auto. Warn so this is not a
      // surprise -- a well-formed demux pins exactly one id per destination.
      if (auto chanOp = dyn_cast_if_present<air::ChannelOp>(f.air_flow_op))
        chanOp->emitWarning()
            << "packet_ids pins " << pinned.size() << " id(s) but channel has "
            << f.numS2MMAllocs << " destinations; destination " << i
            << " falls back to an auto-assigned id";
      return {assignOrLookupPacketID(f, isShim)};
    };

    // Pass 1: shim packet flows. Nested over producers (j) x dests (i): one
    // packet_flow per (producer, dest). For multi-producer convergence the
    // shared dest pkt id is memoized by channel name in assignOrLookupPacketID,
    // so all producers of one channel land on the dest S2MM with the SAME id.
    for (auto &f : memcpy_flows) {
      if (f.memcpyResourceType != "npu_dma_packet")
        continue;
      for (int i = 0; i < f.numS2MMAllocs; i++) {
        for (int j = 0; j < f.numMM2SAllocs; j++) {
          if (isInvalidAlloc(f, j, i))
            continue;
          if (!isShimFlowAt(f, j, i))
            continue;
          auto flowIDs = pktIDsForDest(f, i, /*isShim=*/true);
          // A shim source feeding >1 pinned id follows the kernel-header
          // contract (the core stamps the header), so no single id backlinks to
          // the shim alloc -- recording one would falsely tag the MM2S op with
          // a partial id (the last, pre-fix). Only the single-id path
          // backlinks.
          bool backlink = flowIDs.size() == 1;
          for (int flowID : flowIDs) {
            getPacketFlowOp(aie_device,
                            f.MM2S_alloc[j].getDmaTile()->getResult(0),
                            AIE::WireBundle::DMA,
                            (uint32_t)f.MM2S_alloc[j].dma_channel.channel,
                            f.S2MM_alloc[i].getDmaTile()->getResult(0),
                            AIE::WireBundle::DMA,
                            (uint32_t)f.S2MM_alloc[i].dma_channel.channel,
                            flowID, f.keep_pkt_header);
            if (!backlink)
              continue;
            // Backlink: the host runtime keys packet identification on
            // (shim tile, pkt_id), so the matching MM2S shim alloc carries the
            // id.
            for (auto &sa : shim_dma_alloc.mm2s_allocs) {
              if (sa.getDmaTile().getOperation() ==
                      f.MM2S_alloc[j].getDmaTile().getOperation() &&
                  sa.dma_channel == f.MM2S_alloc[j].dma_channel &&
                  sa.col == f.MM2S_alloc[j].col &&
                  sa.row == f.MM2S_alloc[j].row &&
                  sa.dma_id == f.MM2S_alloc[j].dma_id) {
                sa.packet_flow_id = flowID;
                break;
              }
            }
          }
        }
      }
    }

    // Pass 2: intra-device packet flows.
    for (auto &f : memcpy_flows) {
      if (f.memcpyResourceType != "npu_dma_packet")
        continue;
      for (int i = 0; i < f.numS2MMAllocs; i++) {
        for (int j = 0; j < f.numMM2SAllocs; j++) {
          if (isInvalidAlloc(f, j, i))
            continue;
          if (isShimFlowAt(f, j, i))
            continue;
          for (int flowID : pktIDsForDest(f, i, /*isShim=*/false)) {
            getPacketFlowOp(aie_device,
                            f.MM2S_alloc[j].getDmaTile()->getResult(0),
                            AIE::WireBundle::DMA,
                            (uint32_t)f.MM2S_alloc[j].dma_channel.channel,
                            f.S2MM_alloc[i].getDmaTile()->getResult(0),
                            AIE::WireBundle::DMA,
                            (uint32_t)f.S2MM_alloc[i].dma_channel.channel,
                            flowID, f.keep_pkt_header);
          }
        }
      }
    }

    // Pass 3: stream, core stream and cascade flows.
    for (auto &f : memcpy_flows) {
      if (f.memcpyResourceType != "npu_dma_stream" &&
          f.memcpyResourceType != "npu_core_stream" &&
          f.memcpyResourceType != "npu_cascade")
        continue;
      for (int i = 0; i < f.numS2MMAllocs; i++) {
        for (int j = 0; j < f.numMM2SAllocs; j++) {
          if (isInvalidAlloc(f, j, i))
            continue;
          if (f.memcpyResourceType == "npu_core_stream") {
            // The core's end is its stream port, not its DMA.
            auto end = [](air::allocation_info_t &a) {
              return air::isCoreStreamEnd(a.memcpyOps.front())
                         ? AIE::WireBundle::Core
                         : AIE::WireBundle::DMA;
            };
            getFlowOp(aie_device, f.MM2S_alloc[j].getDmaTile()->getResult(0),
                      end(f.MM2S_alloc[j]),
                      (uint32_t)f.MM2S_alloc[j].dma_channel.channel,
                      f.S2MM_alloc[i].getDmaTile()->getResult(0),
                      end(f.S2MM_alloc[i]),
                      (uint32_t)f.S2MM_alloc[i].dma_channel.channel);
          } else if (f.memcpyResourceType == "npu_dma_stream")
            getFlowOp(aie_device, f.MM2S_alloc[j].getDmaTile()->getResult(0),
                      AIE::WireBundle::DMA,
                      (uint32_t)f.MM2S_alloc[j].dma_channel.channel,
                      f.S2MM_alloc[i].getDmaTile()->getResult(0),
                      AIE::WireBundle::DMA,
                      (uint32_t)f.S2MM_alloc[i].dma_channel.channel);
          else
            getCascadeFlowOp(aie_device,
                             f.MM2S_alloc[j].getDmaTile()->getResult(0),
                             AIE::WireBundle::DMA,
                             (uint32_t)f.MM2S_alloc[j].dma_channel.channel,
                             f.S2MM_alloc[i].getDmaTile()->getResult(0),
                             AIE::WireBundle::DMA,
                             (uint32_t)f.S2MM_alloc[i].dma_channel.channel);
        }
      }
    }
    return success();
  }

  void getDmaAllocationMetadata(OpBuilder builder, MLIRContext *ctx,
                                air::HierarchyInterface op,
                                std::vector<air::allocation_info_t> allocs,
                                AIE::DMAChannelDir dir,
                                std::map<int, int> chan_renumber_reverse_map,
                                std::vector<Attribute> &dma_allocations) {

    std::set<int64_t> dma_ids;
    op.walk([&](air::MemcpyInterface o) {
      if (isa<air::HerdOp>(op))
        dma_ids.insert(o.getId());
      else if (!o->getParentOfType<air::HerdOp>())
        dma_ids.insert(o.getId());
    });

    int64_t col_offset = 0;
    int64_t row_offset = 0;
    if (auto herd = dyn_cast_if_present<air::HerdOp>(op.getOperation())) {
      auto c = herd.getColOffset();
      auto r = herd.getRowOffset();
      col_offset = c ? *c : 0;
      row_offset = r ? *r : 0;
    } else if (auto seg =
                   dyn_cast_if_present<air::SegmentOp>(op.getOperation())) {
      auto c = seg.getColOffset();
      auto r = seg.getRowOffset();
      col_offset = c ? *c : 0;
      row_offset = r ? *r : 0;
    } else {
      return; // failure();
    }

    for (auto &t : allocs) {
      // Shim DMA tiles are emitted as logical tiles by ShimDMAAllocator and
      // resolved to physical TileOps by mlir-aie's `aie-place-tiles` pass,
      // which runs (in aircc) BEFORE this metadata is consumed. At AIR-to-AIE
      // time the col is therefore not yet known; write tryGetCol() and
      // accept -1 when unplaced. The downstream metadata-fixup pass (run
      // after aie-place-tiles) patches the "location" field for entries
      // whose shim tile got a physical column from the placer.
      AIE::TileLike tileLike = t.getDmaTile();
      int64_t shimCol = tileLike ? tileLike.tryGetCol().value_or(-1) : -1;
      int64_t col = t.col - col_offset;
      int64_t row = t.row - row_offset;
      int64_t chan = dir == AIE::DMAChannelDir::MM2S ? t.dma_channel.channel + 2
                                                     : t.dma_channel.channel;

      for (int64_t id : t.dma_id) {
        int original_id = chan_renumber_reverse_map.size()
                              ? chan_renumber_reverse_map[id]
                              : id;
        if (dma_ids.count(original_id) == 0)
          continue;
        SmallVector<NamedAttribute, 5> attrs;
        attrs.push_back(NamedAttribute(StringAttr::get(ctx, "id"),
                                       builder.getI64IntegerAttr(original_id)));
        attrs.push_back(NamedAttribute(StringAttr::get(ctx, "row"),
                                       builder.getI64IntegerAttr(row)));
        attrs.push_back(NamedAttribute(StringAttr::get(ctx, "col"),
                                       builder.getI64IntegerAttr(col)));
        attrs.push_back(NamedAttribute(StringAttr::get(ctx, "channel"),
                                       builder.getI64IntegerAttr(chan)));
        attrs.push_back(NamedAttribute(StringAttr::get(ctx, "location"),
                                       builder.getI64IntegerAttr(shimCol)));
        push_back_if_unique<Attribute>(dma_allocations,
                                       DictionaryAttr::get(ctx, attrs));
      }
    }
  }

  bool annotateMetadataPerShimAIRChannel(air::ChannelInterface chan_o,
                                         MemRefType memref_ty,
                                         StringAttr dma_name_attr) {
    auto ctx = chan_o->getContext();
    auto internalIndices = chan_o.getIndices();
    bool shim_chans_annotated = false;
    for (Operation *other : getTheOtherChannelEnds(
             cast<air::ChannelEndInterface>(chan_o.getOperation()))) {
      auto the_other_chan_o = cast<air::ChannelEndInterface>(other);
      // Many on shim, one on air.hierarchy.
      if (!internalIndices.empty() &&
          internalIndices.size() == the_other_chan_o.getIndices().size()) {
        // Check if the two end points of the connection match
        bool matchingSubChannel = true;
        bool allConstantIndices = false;
        // Walk the channel bundle.
        for (unsigned i = 0; i < internalIndices.size(); i++) {
          Value internalIdx = internalIndices[i];
          Value externalIdx = the_other_chan_o.getIndices()[i];
          // Find matching sub-channels by walking the (spatial) iteration space
          // around the channel bundle indices.
          auto getAllStaticStepsInLoopLike =
              [](LoopLikeOpInterface loopLikeOwner, BlockArgument iterArg) {
                SmallVector<int> steps;
                if (!llvm::is_contained(*loopLikeOwner.getLoopInductionVars(),
                                        iterArg))
                  return steps;
                int idx = iterArg.getArgNumber();
                int intLb = *getConstantIntValue(
                    (*loopLikeOwner.getLoopLowerBounds())[idx]);
                int intUb = *getConstantIntValue(
                    (*loopLikeOwner.getLoopUpperBounds())[idx]);
                int intStep =
                    *getConstantIntValue((*loopLikeOwner.getLoopSteps())[idx]);
                for (int intIter = intLb; intIter < intUb; intIter += intStep)
                  steps.push_back(intIter);
                return steps;
              };
          auto getAllStaticStepsInAIRHerd = [](air::HerdOp herdOwner,
                                               BlockArgument iterArg) {
            SmallVector<int> steps;
            if (!llvm::is_contained(herdOwner.getIds(), iterArg))
              return steps;
            int idx = iterArg.getArgNumber();
            int intUb =
                *getConstantIntValue((herdOwner.getSizeOperands())[idx]);
            for (int intIter = 0; intIter < intUb; intIter++)
              steps.push_back(intIter);
            return steps;
          };
          if (isEqualConstantIntOrValue(internalIdx, externalIdx))
            allConstantIndices = true;
          else {
            auto constInternalIdx = getConstantIntValue(internalIdx);
            auto constExternalIdx = getConstantIntValue(externalIdx);
            auto internalBlockArg =
                dyn_cast_if_present<BlockArgument>(internalIdx);
            auto externalBlockArg =
                dyn_cast_if_present<BlockArgument>(externalIdx);
            SmallVector<int> internalSteps, externalSteps;
            if (internalBlockArg) {
              if (LoopLikeOpInterface loopLikeOwner =
                      dyn_cast_if_present<LoopLikeOpInterface>(
                          internalBlockArg.getOwner()->getParentOp()))
                internalSteps = getAllStaticStepsInLoopLike(loopLikeOwner,
                                                            internalBlockArg);
              else if (air::HerdOp herdOwner = dyn_cast_if_present<air::HerdOp>(
                           internalBlockArg.getOwner()->getParentOp()))
                internalSteps =
                    getAllStaticStepsInAIRHerd(herdOwner, internalBlockArg);
            } else if (constInternalIdx)
              internalSteps.push_back(*constInternalIdx);
            if (externalBlockArg) {
              if (LoopLikeOpInterface loopLikeOwner =
                      dyn_cast_if_present<LoopLikeOpInterface>(
                          externalBlockArg.getOwner()->getParentOp()))
                externalSteps = getAllStaticStepsInLoopLike(loopLikeOwner,
                                                            externalBlockArg);
              else if (air::HerdOp herdOwner = dyn_cast_if_present<air::HerdOp>(
                           externalBlockArg.getOwner()->getParentOp()))
                externalSteps =
                    getAllStaticStepsInAIRHerd(herdOwner, externalBlockArg);
            } else if (constExternalIdx)
              externalSteps.push_back(*constExternalIdx);

            // Check if externalSteps and internalSteps include one another
            if (!std::includes(internalSteps.begin(), internalSteps.end(),
                               externalSteps.begin(), externalSteps.end()) &&
                !std::includes(externalSteps.begin(), externalSteps.end(),
                               internalSteps.begin(), internalSteps.end()))
              matchingSubChannel = false;
          }
        }
        if (matchingSubChannel) {
          shim_chans_annotated = true;
          if (!the_other_chan_o->hasAttr("metadata")) {
            the_other_chan_o->setAttr(
                "metadata", FlatSymbolRefAttr::get(ctx, dma_name_attr));
            break;
          } else {
            if (allConstantIndices)
              shim_chans_annotated = false;
          }
        }
      } else { // Channel isn't a bundle.
        the_other_chan_o->setAttr("metadata",
                                  FlatSymbolRefAttr::get(ctx, dma_name_attr));
        shim_chans_annotated = true;
      }
    }
    return shim_chans_annotated;
  }

  // AIE2 metadata format is symbolic linked to shim dma ops
  bool labelAIRDmaOpsWithMetadataObjFifo(
      std::vector<air::ChannelInterface> channel_ops,
      std::string specializedChanName,
      std::map<std::string, std::string> chan_to_chan_map) {
    bool dmaops_labeled = false;
    for (auto o : channel_ops) {
      if (o.getChanName().str() == specializedChanName) {
        auto dma_name_attr =
            StringAttr::get(o->getContext(), "air_" + specializedChanName);
        o->setAttr("metadata",
                   FlatSymbolRefAttr::get(o->getContext(), dma_name_attr));
        dmaops_labeled = true;
      } else if (o.getChanName().str() ==
                 chan_to_chan_map[specializedChanName]) {
        auto dma_name_attr =
            StringAttr::get(o->getContext(), "air_" + specializedChanName);
        o->setAttr("metadata",
                   FlatSymbolRefAttr::get(o->getContext(), dma_name_attr));
        dmaops_labeled = true;
      }
    }
    return dmaops_labeled;
  }

  // Annotate AIR DMA ops that correspond to a SHIM DMA allocation with packet
  // information, specifically for MM2S (host-to-AIE) directions. The tile
  // operand is passed as a Value so it works for both physical aie.tile and
  // unplaced aie.logical_tile.
  LogicalResult labelMemcpyOpsWithPacketFlow(air::MemcpyInterface memcpyOpIf,
                                             StringAttr dmaNameAttr,
                                             mlir::Value tileVal, int channel,
                                             int packetFlowId = -1) {
    // Kernel-writes-header channels must not be statically stamped, so the
    // shim DMA does not prepend a second header word. Skip before the runtime
    // fallback below could tag it with an arbitrary flow id.
    if (auto ci = dyn_cast_if_present<air::ChannelInterface>(
            memcpyOpIf.getOperation()))
      if (air::channelSourceWritesHeader(
              air::getChannelDeclarationThroughSymbol(ci)))
        return success();

    // When a packet flow ID is available (from flow creation phase), use
    // exact flow ID matching to disambiguate multiple flows sharing the
    // same shim DMA channel. Otherwise fall back to source-only lookup.
    AIE::PacketFlowOp pktFlowOp;
    if (packetFlowId >= 0)
      pktFlowOp = findPacketFlowOp(tileVal, AIE::WireBundle::DMA, channel,
                                   /*checkFlowID=*/true, packetFlowId);
    if (!pktFlowOp)
      pktFlowOp = getExistingPacketFlowOpFromRuntime(
          tileVal, AIE::WireBundle::DMA, channel);
    if (!pktFlowOp)
      return success();

    // If memcpy op is air.channel: filter out channel bundles based on
    // metadata; get metadata from metadataArray based on channel indices.
    if (auto ci = dyn_cast_if_present<air::ChannelInterface>(
            memcpyOpIf.getOperation())) {
      // Get index to metadataArray based on channel indices.
      auto iter = air::getIndexToMetadataArrayFromChannelIndices(
          cast<air::ChannelEndInterface>(ci.getOperation()));
      if (!iter) {
        ci->emitOpError(
            "channel indices failed to convert to metadataArray index.");
        return failure();
      }
      // Get metadata from metadataArray.
      auto metadataArray = ci->getAttrOfType<ArrayAttr>("metadataArray");
      if (!metadataArray || (size_t)*iter >= metadataArray.size())
        return success();
      auto dictAttr = dyn_cast_if_present<DictionaryAttr>(metadataArray[*iter]);
      if (!dictAttr)
        return success();
      auto shimNameAttr = dictAttr.getAs<StringAttr>("base");
      if (!shimNameAttr)
        return success();
      // Check if metadata's shim allocation name matches the target name.
      if (shimNameAttr.getValue() != dmaNameAttr.getValue())
        return success();
    }

    auto pktInfoAttr = AIE::PacketInfoAttr::get(
        memcpyOpIf->getContext(), /*pkt_type=*/0, pktFlowOp.getID());
    memcpyOpIf->setAttr("packet", pktInfoAttr);
    return success();
  }

  // Determine the tile-side memref type of the DMA op.
  MemRefType getTileSideMemrefTypeForMemcpy(air::MemcpyInterface dmaOp,
                                            AIE::DMAChannelDir dir) {
    if (auto dma =
            dyn_cast_if_present<air::DmaMemcpyNdOp>(dmaOp.getOperation()))
      return cast<MemRefType>((dir == AIE::DMAChannelDir::MM2S)
                                  ? dma.getDstMemref().getType()
                                  : dma.getSrcMemref().getType());
    if (auto chan =
            dyn_cast_if_present<air::ChannelInterface>(dmaOp.getOperation())) {
      // The tile side's memref, or this end's own when the tile side is a
      // core's stream port, which has none.
      for (Operation *other : air::getTheOtherChannelEnds(
               cast<air::ChannelEndInterface>(chan.getOperation())))
        if (auto tileSide = dyn_cast<air::ChannelInterface>(other))
          return cast<MemRefType>(tileSide.getMemref().getType());
      return dyn_cast<MemRefType>(chan.getMemref().getType());
    }
    return nullptr;
  }

  // Create shim DMA allocation ops and annotate the corresponding memcpy
  // operations with symbolic metadata.
  // When skipUnlinked is true, shim-side memcpy ops that don't match any
  // allocation are silently skipped instead of producing an error. This is
  // used for segment-unrolled designs where each device processes its own
  // allocations independently, so ops belonging to other devices are expected
  // to be unlinked.
  LogicalResult createShimDMAAllocationOps(
      OpBuilder builder, MLIRContext *ctx,
      std::vector<air::MemcpyInterface> shimSideMemcpyIfOps,
      air::ShimDMAAllocator &shimDmaAllocs,
      std::map<int, int> chanRenumberReverseMap, bool skipUnlinked = false) {
    std::vector<air::MemcpyInterface> shimMemcpyS2MMOps, shimMemcpyMM2SOps;

    // Separate memcpy ops into S2MM and MM2S based on direction.
    for (auto memcpyIf : shimSideMemcpyIfOps) {
      if (auto put =
              dyn_cast_if_present<air::ChannelPutOp>(memcpyIf.getOperation()))
        shimMemcpyMM2SOps.push_back(memcpyIf);
      if (auto get =
              dyn_cast_if_present<air::ChannelGetOp>(memcpyIf.getOperation()))
        shimMemcpyS2MMOps.push_back(memcpyIf);
      if (auto dmaOp = dyn_cast_if_present<air::DmaMemcpyNdOp>(
              memcpyIf.getOperation())) {
        auto srcMemrefTy =
            dyn_cast_if_present<BaseMemRefType>(dmaOp.getSrcMemref().getType());
        auto dstMemrefTy =
            dyn_cast_if_present<BaseMemRefType>(dmaOp.getDstMemref().getType());
        if (air::isL3(srcMemrefTy))
          shimMemcpyMM2SOps.push_back(memcpyIf);
        if (air::isL3(dstMemrefTy))
          shimMemcpyS2MMOps.push_back(memcpyIf);
      }
    }

    // Create shim-side S2MM DMA allocs and annotate corresponding ops.
    if (failed(createShimDMAAllocationOpsImpl(
            builder, ctx, shimMemcpyS2MMOps, shimDmaAllocs.s2mm_allocs,
            AIE::DMAChannelDir::S2MM, chanRenumberReverseMap, skipUnlinked))) {
      return failure();
    }

    // Create shim-side MM2S DMA allocs and annotate corresponding ops.
    if (failed(createShimDMAAllocationOpsImpl(
            builder, ctx, shimMemcpyMM2SOps, shimDmaAllocs.mm2s_allocs,
            AIE::DMAChannelDir::MM2S, chanRenumberReverseMap, skipUnlinked))) {
      return failure();
    }
    return success();
  }

  // Get the original DMA IDs used on the tile side before any renumbering.
  // This function reverses any renumbering applied via chanRenumberReverseMap.
  SmallVector<int32_t>
  getOriginalTileSideDmaIds(air::allocation_info_t &t,
                            std::map<int, int> chanRenumberReverseMap) {
    SmallVector<int32_t> outputs;
    for (int32_t id : t.dma_id) {
      int original_id =
          chanRenumberReverseMap.size() ? chanRenumberReverseMap[id] : id;
      outputs.push_back(original_id);
    }
    return outputs;
  }

  // New metadata struct format
  static DictionaryAttr buildMetadataHint(OpBuilder &builder, StringRef base,
                                          int index) {
    return DictionaryAttr::get(
        builder.getContext(),
        {builder.getNamedAttr("base", builder.getStringAttr(base)),
         builder.getNamedAttr("index", builder.getI32IntegerAttr(index))});
  }

  LogicalResult createShimDMAAllocationOpsImpl(
      OpBuilder builder, MLIRContext *ctx,
      std::vector<air::MemcpyInterface> shimSideMemcpyIfOps,
      std::vector<air::allocation_info_t> allocs, AIE::DMAChannelDir dir,
      std::map<int, int> chanRenumberReverseMap, bool skipUnlinked = false) {

    // Helper function getting dma_name from the air::MemcpyInterface op.
    auto getDmaNameFromMemcpyIfOp = [](air::MemcpyInterface memcpyIfOp) {
      std::string dma_name = "";
      if (auto ci = dyn_cast_if_present<air::ChannelInterface>(
              memcpyIfOp.getOperation()))
        return "air_" + ci.getChanName().str();
      else if (auto dmaOp = dyn_cast_if_present<air::DmaMemcpyNdOp>(
                   memcpyIfOp.getOperation()))
        return "airMemcpyId" + std::to_string(dmaOp.getId());
      return dma_name;
    };

    // Get mapping between each shim channel op and shim allocations (one
    // channel op could map to many, as shim allocations are unrolled, but
    // channel op isn't).
    std::map<std::string, std::vector<air::allocation_info_t>>
        shimChanSymbolToAlloc;
    // The ops at the other end of each shim-side channel op.
    std::vector<std::vector<Operation *>> tileSideOps;
    for (air::MemcpyInterface memcpyIfOp : shimSideMemcpyIfOps) {
      auto &ops = tileSideOps.emplace_back();
      if (auto ci = dyn_cast_if_present<air::ChannelInterface>(
              memcpyIfOp.getOperation()))
        ops = air::getTheOtherChannelEnds(
            cast<air::ChannelEndInterface>(ci.getOperation()));
    }
    for (air::allocation_info_t &t : allocs) {
      // Currently, air::allocation_info_t only links the shim allocations to
      // the "internal" (tile-side) data movement op ids.
      auto linkedTileSideDmaIds =
          getOriginalTileSideDmaIds(t, chanRenumberReverseMap);
      auto linked = [&](size_t i) {
        Operation *op = shimSideMemcpyIfOps[i].getOperation();
        if (isa_and_present<air::ChannelInterface>(op))
          return llvm::any_of(tileSideOps[i], [&](Operation *tileSide) {
            return llvm::is_contained(
                linkedTileSideDmaIds,
                cast<air::ChannelEndInterface>(tileSide).getId());
          });
        if (auto dmaOp = dyn_cast_if_present<air::DmaMemcpyNdOp>(op))
          return llvm::is_contained(linkedTileSideDmaIds, dmaOp.getId());
        return false;
      };
      auto memcpyIfOpIt = shimSideMemcpyIfOps.begin();
      while (memcpyIfOpIt != shimSideMemcpyIfOps.end() &&
             !linked(memcpyIfOpIt - shimSideMemcpyIfOps.begin()))
        ++memcpyIfOpIt;
      if (memcpyIfOpIt != shimSideMemcpyIfOps.end()) {
        std::string dma_name = getDmaNameFromMemcpyIfOp(*memcpyIfOpIt);
        shimChanSymbolToAlloc[dma_name].push_back(t);
      }
    }

    // Sort each bucket lexicographically by its far-end tile's (col, row).
    // The bucket order determines per-device shim allocation naming
    // (outD_0, outD_1, ...) at line ~4711, which is what
    // getIndexToMetadataArrayFromChannelIndices indexes into via the
    // row-major formula (`idx[0]*dims[1] + idx[1]`). Without this sort the
    // bucket arrives in whatever order shimSideMemcpyIfOps was traversed,
    // which is col-fast/row-slow in physical tile order — opposite of the
    // formula's row-fast convention. The two coincide only when any dim
    // == 1, so 1D-style herds work but 2D channels with both dims > 1
    // misroute off-diagonal channel instances.
    // Sorting by (col, row) lex gives col-slow/row-fast iteration, which
    // matches `idx[0]=cx` (slow) and `idx[1]=cy` (fast) when channel index
    // [i,j] corresponds to herd tile (i,j) at (x_loc+i, y_loc+j).
    for (auto &kv : shimChanSymbolToAlloc) {
      auto &allocVec = kv.second;
      if (allocVec.size() <= 1)
        continue;
      auto getFarEndCoords = [](const air::allocation_info_t &t) {
        std::pair<int64_t, int64_t> coords{-1, -1};
        if (!t.otherSideLTO)
          return coords;
        if (auto tileLike = dyn_cast<AIE::TileLike>(t.otherSideLTO)) {
          coords.first = tileLike.tryGetCol().value_or(-1);
          coords.second = tileLike.tryGetRow().value_or(-1);
        }
        return coords;
      };
      std::stable_sort(allocVec.begin(), allocVec.end(),
                       [&](const air::allocation_info_t &a,
                           const air::allocation_info_t &b) {
                         auto ca = getFarEndCoords(a);
                         auto cb = getFarEndCoords(b);
                         return ca < cb;
                       });
    }

    // Capture errors when any shim memcpy op fails to link to shim allocation.
    // When skipUnlinked is true (segment-unrolled per-device processing),
    // unlinked ops belong to other devices and are silently skipped.
    if (!skipUnlinked) {
      auto unlinkedMemcpyIfOp = llvm::find_if(
          shimSideMemcpyIfOps, [&](air::MemcpyInterface memcpyIfOp) {
            std::string dma_name = getDmaNameFromMemcpyIfOp(memcpyIfOp);
            return !shimChanSymbolToAlloc.count(dma_name);
          });
      if (unlinkedMemcpyIfOp != shimSideMemcpyIfOps.end()) {
        unlinkedMemcpyIfOp->emitOpError(
            "failed to link to any shim dma allocation.");
        return failure();
      }
    }

    // Create shim dma allocation ops.
    for (auto memcpyIfOp : shimSideMemcpyIfOps) {
      std::string dma_name = getDmaNameFromMemcpyIfOp(memcpyIfOp);
      // Start index from the existing metadataArray size so that per-device
      // calls produce globally sequential indices across devices.
      ArrayAttr existingMeta =
          memcpyIfOp->getAttrOfType<ArrayAttr>("metadataArray");
      int t_idx = existingMeta ? existingMeta.size() : 0;
      // Track per-device allocation index so the shim name encodes a
      // within-device tile index (not the globally-sequential t_idx).
      // The metadataArray sorting code parses this trailing index as
      // tileIdx and feeds it to getIteratorFromMDVector; using the global
      // t_idx causes out-of-bounds linearized indices for device 1+.
      Operation *prevDevice = nullptr;
      int perDeviceIdx = 0;
      for (air::allocation_info_t &t : shimChanSymbolToAlloc[dma_name]) {
        auto deviceOp = t.getDmaTile()->getParentOfType<AIE::DeviceOp>();
        if (deviceOp.getOperation() != prevDevice) {
          perDeviceIdx = 0;
          prevDevice = deviceOp.getOperation();
        }
        // Create shim allocation symbol name shim_name_attr.
        // When segment unroll is active, append unroll indices to ensure
        // unique symbol names across devices.
        std::string shim_name = dma_name;
        if (auto unrollXAttr =
                deviceOp->getAttrOfType<IntegerAttr>("segment_unroll_x")) {
          shim_name += "_" + std::to_string(unrollXAttr.getInt());
        }
        if (auto unrollYAttr =
                deviceOp->getAttrOfType<IntegerAttr>("segment_unroll_y")) {
          shim_name += "_" + std::to_string(unrollYAttr.getInt());
        }
        if (shimChanSymbolToAlloc[dma_name].size() > 1 || t_idx > 0)
          shim_name += "_" + std::to_string(perDeviceIdx);
        perDeviceIdx++;
        StringAttr shim_name_attr = builder.getStringAttr(shim_name);

        // Create shim allocation op in the allocation's own DeviceOp.
        builder.setInsertionPoint(deviceOp.getBody()->getTerminator());
        if (!SymbolTable::lookupSymbolIn(deviceOp, shim_name)) {
          auto shimAllocationOp = AIE::ShimDMAAllocationOp::create(
              builder, builder.getUnknownLoc(), shim_name_attr,
              t.getDmaTile()->getResult(0),
              AIE::DMAChannelDirAttr::get(ctx, dir),
              builder.getI64IntegerAttr(t.dma_channel.channel),
              /*plio*/ builder.getBoolAttr(false),
              /*packet*/ nullptr, /*consumed_by*/ nullptr);

          // Get the tile-side channel op's MemRefType, needed when creating the
          // memref.global.
          MemRefType rankedTileSideMemRefTy =
              getTileSideMemrefTypeForMemcpy(memcpyIfOp, dir);

          if (!rankedTileSideMemRefTy)
            return shimAllocationOp->emitOpError(
                "failed to get MemRefType for memref.global op");
        }

        // Add metadata to each shim-side channel op, linking to shim
        // allocation. Get existing array if present
        ArrayAttr metadataArray =
            memcpyIfOp->getAttrOfType<ArrayAttr>("metadataArray");
        SmallVector<Attribute, 4> updatedMetadata;

        if (metadataArray)
          updatedMetadata.append(metadataArray.begin(), metadataArray.end());

        // Metadata hint format: {base: shim_name_attr, index: t_idx}
        DictionaryAttr hint =
            buildMetadataHint(builder, shim_name_attr, t_idx++);
        updatedMetadata.push_back(hint);
        memcpyIfOp->setAttr("metadataArray",
                            builder.getArrayAttr(updatedMetadata));

        // Annotate shim DMA packed-flow ops with packet information,
        // specifically for MM2S (host-to-AIE) directions.
        if (dir == AIE::DMAChannelDir::MM2S)
          if (failed(labelMemcpyOpsWithPacketFlow(
                  memcpyIfOp, shim_name_attr, t.getDmaTile()->getResult(0),
                  t.dma_channel.channel, t.packet_flow_id)))
            return failure();
      }

      // When segment unroll is active, the metadataArray may be in
      // device-iteration order (device 0 allocations first, then device 1),
      // but getIteratorFromMDVector expects a different linearization. Sort
      // the metadataArray to match by computing each entry's linearized
      // position from its channel coordinates.
      if (auto ci = dyn_cast_if_present<air::ChannelInterface>(
              memcpyIfOp.getOperation())) {
        ArrayAttr metadataArray =
            memcpyIfOp->getAttrOfType<ArrayAttr>("metadataArray");
        if (metadataArray && metadataArray.size() > 1) {
          auto chanDecl = air::getChannelDeclarationThroughSymbol(ci);
          if (chanDecl && chanDecl.getSize() &&
              chanDecl.getSize().size() >= 2) {
            // Check if any entry comes from a segment-unrolled device.
            bool hasUnroll = false;
            for (auto attr : metadataArray) {
              if (auto dict = dyn_cast_if_present<DictionaryAttr>(attr)) {
                auto base = dict.getAs<StringAttr>("base");
                if (base) {
                  // Segment unroll appends _X_ to the name. Check if the
                  // name has more than the usual number of underscores.
                  StringRef name = base.getValue();
                  // Count underscore-separated segments: "air_channel_0_X_Y_Z"
                  // Without unroll: "air_channel_0_Z" (4 segments)
                  // With unroll: "air_channel_0_X_Y_Z" (6+ segments)
                  size_t count = 0;
                  for (char c : name)
                    if (c == '_')
                      count++;
                  if (count >= 5) {
                    hasUnroll = true;
                    break;
                  }
                }
              }
            }

            if (hasUnroll) {
              // Build the linearized-index-to-entry map. Parse each entry's
              // base name to extract unrollCopy and tileIdx, then compute
              // the linearized position.
              std::vector<unsigned> channelDims;
              for (auto a : chanDecl.getSize()) {
                if (auto intAttr = dyn_cast_if_present<IntegerAttr>(a))
                  channelDims.push_back(
                      static_cast<unsigned>(intAttr.getInt()));
              }

              unsigned totalExpected = 1;
              for (unsigned d : channelDims)
                totalExpected *= d;

              if (channelDims.size() == 2 &&
                  totalExpected == metadataArray.size()) {
                // Determine which channel dimension corresponds to the
                // segment unroll index. Count distinct unrollCopy values
                // to get numUnrollCopies.
                llvm::SmallSet<int, 4> unrollValues;
                for (auto attr : metadataArray) {
                  auto dict = dyn_cast_if_present<DictionaryAttr>(attr);
                  if (!dict)
                    continue;
                  auto base = dict.getAs<StringAttr>("base");
                  if (!base)
                    continue;
                  SmallVector<StringRef, 8> parts;
                  base.getValue().split(parts, '_');
                  if (parts.size() >= 6) {
                    int unrollCopy = 0;
                    parts[3].getAsInteger(10, unrollCopy);
                    unrollValues.insert(unrollCopy);
                  }
                }
                unsigned numUnrollCopies = unrollValues.size();

                // Determine the unroll dimension index. The unroll
                // dimension is the one whose size equals
                // numUnrollCopies, while the other dimension is the
                // per-device tile count. When ambiguous (both dims
                // equal numUnrollCopies), skip sorting — device-
                // iteration order is already correct for this case.
                int unrollDimIdx = -1;
                int numMatches = 0;
                for (unsigned i = 0; i < channelDims.size(); i++) {
                  if (channelDims[i] == numUnrollCopies) {
                    unrollDimIdx = i;
                    numMatches++;
                  }
                }
                // Only sort when exactly one dimension matches the
                // unroll count, giving an unambiguous mapping.
                if (numMatches == 1) {
                  SmallVector<Attribute, 8> sorted(totalExpected);

                  for (auto attr : metadataArray) {
                    auto dict = dyn_cast_if_present<DictionaryAttr>(attr);
                    if (!dict)
                      continue;
                    auto base = dict.getAs<StringAttr>("base");
                    if (!base)
                      continue;

                    StringRef name = base.getValue();
                    SmallVector<StringRef, 8> parts;
                    name.split(parts, '_');
                    if (parts.size() >= 6) {
                      int unrollCopy = 0, tileIdx = 0;
                      parts[3].getAsInteger(10, unrollCopy);
                      parts.back().getAsInteger(10, tileIdx);

                      // Build position vector matching channelDims order:
                      // the unroll dimension gets unrollCopy, the other
                      // dimension gets tileIdx.
                      std::vector<unsigned> position(2);
                      position[unrollDimIdx] =
                          static_cast<unsigned>(unrollCopy);
                      position[1 - unrollDimIdx] =
                          static_cast<unsigned>(tileIdx);
                      unsigned linIdx =
                          air::getIteratorFromMDVector(channelDims, position);
                      if (linIdx < totalExpected)
                        sorted[linIdx] = attr;
                    }
                  }

                  // Verify all positions were filled.
                  bool allFilled = true;
                  for (auto &a : sorted) {
                    if (!a) {
                      allFilled = false;
                      break;
                    }
                  }
                  if (allFilled) {
                    memcpyIfOp->setAttr("metadataArray",
                                        builder.getArrayAttr(sorted));
                  }
                }
              }
            } else {
              // No segment unroll: the entries above were appended in
              // ALLOCATION order, which follows tile placement, but they are
              // consumed positionally by the linearized channel bundle index
              // (air::getIndexToMetadataArrayFromChannelIndices). The two
              // agree only when the bundle's endpoints happen to be placed in
              // bundle order; pin them to columns in any other order and every
              // endpoint drives the wrong physical stream (silently -- the
              // design compiles and runs, it just permutes its data). Permute
              // into bundle order whenever every allocation resolves to a
              // distinct in-range index.
              auto &tileAllocs = shimChanSymbolToAlloc[dma_name];
              std::vector<unsigned> channelDims;
              for (auto a : chanDecl.getSize())
                if (auto ia = dyn_cast_if_present<IntegerAttr>(a))
                  channelDims.push_back(static_cast<unsigned>(ia.getInt()));
              unsigned total = 1;
              for (unsigned d : channelDims)
                total *= d;
              if (total == metadataArray.size() &&
                  tileAllocs.size() == metadataArray.size()) {
                SmallVector<Attribute, 8> sorted(total, nullptr);
                bool ok = true;
                unsigned k = 0;
                for (air::allocation_info_t &t : tileAllocs) {
                  auto linkedTileSideDmaIds =
                      getOriginalTileSideDmaIds(t, chanRenumberReverseMap);
                  std::optional<int> lin;
                  for (Operation *tileSide : air::getTheOtherChannelEnds(
                           cast<air::ChannelEndInterface>(ci.getOperation()))) {
                    auto tileSideChannelOp =
                        cast<air::ChannelEndInterface>(tileSide);
                    if (!llvm::is_contained(linkedTileSideDmaIds,
                                            tileSideChannelOp.getId()))
                      continue;
                    lin = air::getIndexToMetadataArrayFromChannelIndices(
                        tileSideChannelOp);
                    if (lin)
                      break;
                  }
                  if (!lin || *lin < 0 || (unsigned)*lin >= total ||
                      sorted[*lin]) {
                    ok = false;
                    break;
                  }
                  sorted[*lin] = metadataArray[k++];
                }
                if (ok && k == total)
                  memcpyIfOp->setAttr("metadataArray",
                                      builder.getArrayAttr(sorted));
              }
            }
          }
        }
      }
    }
    return success();
  }

  airrt::SegmentMetadataOp
  getOrCreateSegmentMetadata(airrt::ModuleMetadataOp module_meta,
                             StringRef name) {

    for (auto pm :
         module_meta.getSegments().front().getOps<airrt::SegmentMetadataOp>())
      if (name == pm.getSymName().str())
        return pm;

    auto builder = OpBuilder::atBlockTerminator(module_meta.getBody());
    auto loc = builder.getUnknownLoc();
    auto segment_meta = airrt::SegmentMetadataOp::create(builder, loc, name);
    builder.createBlock(&segment_meta.getHerds());
    airrt::SegmentMetadataTerminatorOp::create(builder, loc);

    return segment_meta;
  }

  airrt::HerdMetadataOp
  createHerdMetadata(airrt::SegmentMetadataOp segment_meta, air::HerdOp herd) {
    auto builder = OpBuilder::atBlockTerminator(segment_meta.getBody());
    auto loc = builder.getUnknownLoc();

    std::string name = "herd";
    if (auto attr =
            herd->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
      name = attr.getValue().str();

    auto herd_meta = airrt::HerdMetadataOp::create(builder, loc, name);
    herd_meta->setAttr("size_x", builder.getI64IntegerAttr(herd.getNumCols()));
    herd_meta->setAttr("size_y", builder.getI64IntegerAttr(herd.getNumRows()));
    if (auto co = herd.getColOffset())
      herd_meta->setAttr("loc_x", builder.getI64IntegerAttr(*co));
    if (auto ro = herd.getRowOffset())
      herd_meta->setAttr("loc_y", builder.getI64IntegerAttr(*ro));
    return herd_meta;
  }

  // Checks if the given operation writes to, or deallocates, the specified
  // buffer and all its views.
  bool isDmaWriteToBuffer(Operation *op, SetVector<Value> &bufferViews) {
    if (!isa_and_present<air::MemcpyInterface>(op))
      return false;
    if (llvm::any_of(*air::getAllWriteAccessedMemrefOperandsFromOp(op),
                     [&bufferViews](auto &entry) {
                       return llvm::is_contained(bufferViews, entry.first);
                     }))
      return true;
    return false;
  }

  // Recursively searches for operations that write to, or deallocate, the
  // target buffer inside a nested region. Returns `true` if a writer is found,
  // setting `ancestorOp` to the outermost op under the same region as
  // `memcpyOp`.
  bool findNextDmaWriteOpInRegion(Region &region, SetVector<Value> &bufferViews,
                                  Operation *&ancestorOp) {
    bool writeOpFound = false;
    region.walk([&](Operation *op) {
      // Save buffer views.
      if (auto view = dyn_cast_if_present<ViewLikeOpInterface>(op)) {
        if (llvm::is_contained(bufferViews, view.getViewSource()))
          bufferViews.insert(view->getResult(0));
      }
      if (isDmaWriteToBuffer(op, bufferViews)) {
        ancestorOp = op; // Found a writer, set it as the closest ancestor
        writeOpFound = true;
        return;
      }
    });
    return writeOpFound;
  }

  /// Walks ops in the block and finds the end of lifetime for this memcpy op.
  /// Returns the first operation in the same block that writes to, or
  /// deallocates, `destBuffer`.
  Operation *findNextDmaWriteOp(Operation *memcpyOp, Value destBuffer) {
    // Ensure the given operation is an air memcpy operation
    auto memcpyOpIf = dyn_cast_if_present<air::MemcpyInterface>(memcpyOp);
    if (!memcpyOpIf)
      return nullptr;

    // Ensure that destBuffer is used in mempcy op.
    if (destBuffer != memcpyOpIf.getSrcMemref() &&
        destBuffer != memcpyOpIf.getDstMemref())
      return nullptr;

    // Iterate over operations after the memcpyOp
    SetVector<Value> bufferViews;
    bufferViews.insert(destBuffer);
    for (Operation *op = memcpyOpIf->getNextNode(); op != nullptr;
         op = op->getNextNode()) {
      // Save buffer views.
      if (auto view = dyn_cast_if_present<ViewLikeOpInterface>(op)) {
        if (llvm::is_contained(bufferViews, view.getViewSource()))
          bufferViews.insert(view->getResult(0));
      }
      if (isDmaWriteToBuffer(op, bufferViews)) {
        return op; // Found the next writer
      }
      // Check within any regions of this operation
      Operation *ancestorOp = nullptr;
      for (Region &region : op->getRegions()) {
        if (findNextDmaWriteOpInRegion(region, bufferViews, ancestorOp)) {
          return op; // Return the ancestor operation at the same level as
                     // memcpyOp
        }
      }
    }
    return nullptr; // memcpyOp end-of-lifetime not found
  }

  /// The pointers into a buffer, given its views: those an op makes from a
  /// view (a load stream's start), those an aievec op or llvm.getelementptr
  /// makes from such a pointer, and the iter_args and results of the scf.for
  /// and scf.if that carry one. `escapes` is set when an address of the
  /// buffer goes anywhere else: stored, made an integer, returned in an
  /// aggregate, or passed to any other op, a call included, where it cannot
  /// be followed.
  struct BufferPointers {
    SetVector<Value> pointers;
    bool escapes = false;
  };
  static BufferPointers collectBufferPointers(ArrayRef<Value> views) {
    BufferPointers out;
    auto add = [&](Value v) {
      if (v && isa<LLVM::LLVMPointerType>(v.getType()))
        out.pointers.insert(v);
    };
    // (an aggregate it returns may hold the address)
    auto fromOp = [&](Operation *user) {
      for (Value r : user->getResults()) {
        if (isa<LLVM::LLVMStructType, LLVM::LLVMArrayType>(r.getType()))
          out.escapes = true;
        add(r);
      }
    };
    for (Value v : views)
      for (Operation *user : v.getUsers()) {
        if (isa<memref::ExtractAlignedPointerAsIndexOp>(user))
          out.escapes = true;
        else if (!isa<ViewLikeOpInterface>(user))
          fromOp(user);
      }
    for (unsigned i = 0; i < out.pointers.size(); i++) {
      Value p = out.pointers[i];
      for (OpOperand &use : p.getUses()) {
        Operation *user = use.getOwner();
        unsigned n = use.getOperandNumber();
        if (auto loop = dyn_cast<scf::ForOp>(user)) {
          // (a loop that runs no trip returns its inits)
          BlockArgument iterArg = loop.getTiedLoopRegionIterArg(&use);
          add(iterArg);
          add(loop.getTiedLoopResult(iterArg));
        } else if (isa<scf::YieldOp>(user) &&
                   isa<scf::ForOp>(user->getParentOp())) {
          auto loop = cast<scf::ForOp>(user->getParentOp());
          add(loop.getRegionIterArgs()[n]);
          add(loop.getResult(n));
        } else if (isa<scf::YieldOp>(user) &&
                   isa<scf::IfOp>(user->getParentOp())) {
          add(user->getParentOp()->getResult(n));
        } else if (user->getName().getDialectNamespace() == "aievec" ||
                   isa<LLVM::GEPOp>(user)) {
          fromOp(user);
        } else if ((isa<LLVM::LoadOp>(user) &&
                    cast<LLVM::LoadOp>(user).getAddr() == p) ||
                   (isa<LLVM::StoreOp>(user) &&
                    cast<LLVM::StoreOp>(user).getAddr() == p &&
                    cast<LLVM::StoreOp>(user).getValue() != p)) {
          // an access through the pointer
        } else {
          out.escapes = true;
        }
      }
    }
    return out;
  }

  /// Checks if an operation reads from or writes to the given buffer.
  bool isReadOrWriteToBuffer(Operation *op,
                             const SetVector<Value> &bufferViews) {
    if (!op)
      return false;
    if (air::isPure(op))
      return false;

    // Check if the op reads from or writes to the buffer, through one of its
    // views or a pointer into it
    for (OpOperand &operand : op->getOpOperands())
      if (llvm::is_contained(bufferViews, operand.get()))
        return true;
    return false;
  }

  /// If `op` is a get or a put of an L1 buffer the core relays, the buffer's
  /// gets and puts in program order. The buffer is a whole allocation that the
  /// core fills by a channel get and sends by a channel put later in the same
  /// block, both through this tile's DMA, one or more times: in that block its
  /// gets and puts alternate, starting with a get and ending with a put. Each
  /// get-put pair is one hold of the buffer, in which the core may read and
  /// write it: every other use, besides its dealloc, lies inside a hold, as do
  /// the uses of the views and pointers made from it. Every other buffer the
  /// core moves on the same channels must be such a relay too, as a channel's
  /// buffers may share one counting lock pair.
  std::optional<SmallVector<Operation *>>
  findL1Relay(Operation *op, air::TileDMAAllocator &tileDmaAlloc,
              AIE::TileOp tile, bool wholeChannels = true) {
    if (!isa<air::ChannelGetOp, air::ChannelPutOp>(op))
      return std::nullopt;
    Value buf = cast<air::ChannelInterface>(op).getMemref();
    if (!isa_and_present<memref::AllocOp, AIE::BufferOp>(buf.getDefiningOp()))
      return std::nullopt;
    SmallVector<Operation *> ends;
    for (Operation *user : buf.getUsers()) {
      if (isa<memref::DeallocOp>(user))
        continue;
      if (isa<air::ChannelGetOp, air::ChannelPutOp>(user) &&
          cast<air::ChannelInterface>(user).getMemref() == buf) {
        if (!llvm::is_contained(ends, user))
          ends.push_back(user);
        continue;
      }
      if (isa<air::MemcpyInterface>(user))
        return std::nullopt;
    }
    if (ends.empty())
      return std::nullopt;
    Block *block = ends.front()->getBlock();
    if (llvm::any_of(ends,
                     [&](Operation *e) { return e->getBlock() != block; }))
      return std::nullopt;
    llvm::sort(
        ends, [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
    if (ends.size() % 2)
      return std::nullopt;
    for (auto [i, e] : llvm::enumerate(ends))
      if (isa<air::ChannelGetOp>(e) != (i % 2 == 0))
        return std::nullopt;
    // The core's own accesses, and anything made from the buffer, stay within
    // the holds the relay's locks give it: from a get to the following put.
    // The views of the buffer and the pointers into it are followed; one that
    // leaves them (stored, made an integer, put in an aggregate, forwarded
    // through a region) cannot be, and the buffer is then not a relay.
    SetVector<Value> views;
    views.insert(buf);
    for (unsigned i = 0; i < views.size(); i++)
      for (OpOperand &use : views[i].getUses()) {
        Operation *user = use.getOwner();
        if (auto view = dyn_cast<ViewLikeOpInterface>(user);
            view && view.getViewSource() == views[i]) {
          views.insert(view->getResult(0));
          continue;
        }
        if (isa<scf::YieldOp, scf::ConditionOp>(user) ||
            isa<scf::ForOp, scf::WhileOp>(user) ||
            (isa<memref::ExtractAlignedPointerAsIndexOp>(user)))
          return std::nullopt;
      }
    BufferPointers pointers = collectBufferPointers(views.getArrayRef());
    if (pointers.escapes)
      return std::nullopt;
    auto inHold = [&](Operation *user) {
      if (llvm::is_contained(ends, user) || isa<memref::DeallocOp>(user))
        return true;
      Operation *at = block->findAncestorOpInBlock(*user);
      if (!at)
        return false;
      for (unsigned i = 0; i < ends.size(); i += 2)
        if (ends[i]->isBeforeInBlock(at) && at->isBeforeInBlock(ends[i + 1]))
          return true;
      return false;
    };
    SmallVector<Value> followed(views.begin(), views.end());
    llvm::append_range(followed, pointers.pointers);
    for (Value v : followed)
      for (Operation *user : v.getUsers()) {
        if (isa<air::MemcpyInterface>(user) && !llvm::is_contained(ends, user))
          return std::nullopt;
        if (!inHold(user))
          return std::nullopt;
      }
    auto onTileDma = [&](Operation *o) {
      for (auto *allocs :
           {&tileDmaAlloc.mm2s_allocs, &tileDmaAlloc.s2mm_allocs})
        for (auto &alloc : *allocs)
          if (alloc.foundAlloc(tile, cast<air::MemcpyInterface>(o)))
            return true;
      return false;
    };
    // The gets of one buffer take turns on its locks in program order only if
    // one DMA channel serves them all, in its BD order; so do the puts.
    std::optional<AIE::DMAChannel> getChannel, putChannel;
    for (Operation *e : ends) {
      bool isPut = isa<air::ChannelPutOp>(e);
      if (isPut && air::getRefeedCount(cast<air::ChannelInterface>(e)) > 1)
        return std::nullopt;
      if (!onTileDma(e))
        return std::nullopt;
      auto memcpy = cast<air::MemcpyInterface>(e);
      auto alloc = tileDmaAlloc.lookupDMAAllocation(tile, memcpy);
      if (failed(alloc))
        return std::nullopt;
      std::optional<AIE::DMAChannel> &seen = isPut ? putChannel : getChannel;
      AIE::DMAChannel channel = alloc->dma_channel;
      if (seen && (seen->direction != channel.direction ||
                   seen->channel != channel.channel))
        return std::nullopt;
      seen = channel;
    }
    if (wholeChannels) {
      auto core = op->getParentOfType<AIE::CoreOp>();
      if (!core)
        return std::nullopt;
      llvm::SmallSet<StringRef, 2> channels;
      for (Operation *e : ends)
        channels.insert(cast<air::ChannelInterface>(e).getChanName());
      bool allRelays = true;
      core->walk([&](Operation *other) {
        auto chan = dyn_cast<air::ChannelInterface>(other);
        if (!chan || !isa<air::ChannelGetOp, air::ChannelPutOp>(other))
          return;
        if (!channels.contains(chan.getChanName()))
          return;
        if (!findL1Relay(other, tileDmaAlloc, tile, /*wholeChannels=*/false))
          allRelays = false;
      });
      if (!allRelays)
        return std::nullopt;
    }
    return ends;
  }

  /// Whether `op` is a channel get and every get on its channel in the same
  /// isolated region (the core) fills a different buffer.
  static bool getsFillDistinctBuffers(Operation *op) {
    auto get = dyn_cast<air::ChannelGetOp>(op);
    if (!get)
      return false;
    Operation *root = op->getParentWithTrait<OpTrait::IsIsolatedFromAbove>();
    if (!root)
      return false;
    llvm::SmallPtrSet<Value, 4> seen;
    if (auto *cache = air::ChannelLookupCacheScope::active())
      return llvm::all_of(cache->indexFor(root).getGets(get.getChanName()),
                          [&](air::ChannelGetOp g) {
                            return seen.insert(g.getMemref()).second;
                          });
    bool distinct = true;
    root->walk([&](air::ChannelGetOp g) {
      if (g.getChanName() == get.getChanName() &&
          !seen.insert(g.getMemref()).second)
        distinct = false;
    });
    return distinct;
  }

  /// Walks ops in the block and finds the last reader/writer. Returns the last
  /// operation in the same block that accesses `destBuffer`.
  Operation *findLastReadOrWriteOp(Operation *memcpyOp, Value destBuffer,
                                   bool ignoreFree = false) {
    // Ensure the given operation is an air memcpy operation
    auto memcpyOpIf = dyn_cast_if_present<air::MemcpyInterface>(memcpyOp);
    if (!memcpyOpIf)
      return nullptr;

    // Ensure that destBuffer is used in mempcy op.
    if (destBuffer != memcpyOpIf.getSrcMemref() &&
        destBuffer != memcpyOpIf.getDstMemref())
      return nullptr;

    // Iterate over operations after the memcpyOp. A dealloc does not touch
    // the buffer's contents, so it counts only when nothing else accesses the
    // buffer; otherwise a dealloc at the end of a loop body would hold the
    // buffer until then, long after its last reader. The release lets the
    // channel's DMA fill its next buffer. That is the buffer being released
    // only when the core's gets on the channel fill distinct buffers in turn,
    // as the DMA does; otherwise the dealloc still counts as an access.
    bool freeIsAccess = !ignoreFree && !getsFillDistinctBuffers(memcpyOp);
    Operation *lastAccessOp = nullptr, *lastFreeOp = nullptr;
    // every view of the buffer, wherever it is made: one made before the
    // memcpy still reaches the buffer after it
    SetVector<Value> bufferViews;
    bufferViews.insert(destBuffer);
    for (unsigned i = 0; i < bufferViews.size(); i++)
      for (Operation *user : bufferViews[i].getUsers())
        if (auto view = dyn_cast<ViewLikeOpInterface>(user))
          if (view.getViewSource() == bufferViews[i])
            bufferViews.insert(view->getResult(0));
    // and every pointer into it. If an address of a filled buffer escapes
    // (see collectBufferPointers), keep the buffer to the end of the block; a
    // sent buffer's release stays where its views put it.
    BufferPointers pointers = collectBufferPointers(bufferViews.getArrayRef());
    if (!pointers.escapes)
      bufferViews.insert_range(pointers.pointers);
    else if (!ignoreFree) {
      Operation *last = memcpyOpIf->getBlock()->getTerminator()->getPrevNode();
      return last ? last : memcpyOp;
    }
    auto visit = [&](Operation *o, Operation *top) {
      if (!isReadOrWriteToBuffer(o, bufferViews))
        return;
      if (isa<memref::DeallocOp>(o) && !freeIsAccess)
        lastFreeOp = top;
      else
        lastAccessOp = top;
    };
    for (Operation *op = memcpyOpIf->getNextNode(); op != nullptr;
         op = op->getNextNode()) {
      visit(op, op);
      // Check within any regions of this operation
      for (Region &region : op->getRegions())
        region.walk([&](Operation *o) { visit(o, op); });
    }
    if (ignoreFree)
      return lastAccessOp;
    return lastAccessOp ? lastAccessOp : lastFreeOp;
  }

  /// Where to release `get`'s slot when its channel's gets reuse a buffer.
  /// The BDs of one rotation of buffers on the channel share one counting
  /// lock (see getLockForDMA), so release k of a trip admits BD `slots + k`
  /// of the rotation, whichever buffer that fills: the release follows that
  /// buffer's last use and release k - 1. Gets into other buffers count on
  /// pairs of their own and are not part of the ring. Returns null, for the
  /// usual release after the get's last use, unless the core's gets on this
  /// DMA channel are one channel, in one block or in blocks that each take the
  /// channel's buffers whole and in order. Within a block, an op that contains
  /// another block's gets (e.g. an inner loop) splits the block's gets into
  /// separate groups, each of which must take the buffers whole. Fails, with an
  /// error, when the lock's credits let the DMA refill a buffer before its last
  /// use.
  FailureOr<Operation *> findRingReleasePoint(air::MemcpyInterface get,
                                              ArrayRef<Operation *> ringOps,
                                              int64_t slots) {
    auto self = dyn_cast<air::ChannelGetOp>(get.getOperation());
    if (!self)
      return nullptr;
    Block *block = get->getBlock();
    auto core = get->getParentOfType<AIE::CoreOp>();
    auto chan = self.getChanName();
    llvm::MapVector<Block *, SmallVector<air::ChannelGetOp>> byBlock;
    for (Operation *o : ringOps) {
      if (!o || o->getParentOfType<AIE::CoreOp>() != core)
        continue;
      auto g = dyn_cast<air::ChannelGetOp>(o);
      if (!g || g.getChanName() != chan)
        return nullptr;
      // gets into buffers of another rotation count on lock pairs of their
      // own (see getLockForDMA)
      if (!air::buffersShareRotation(
              air::getChannelDeclarationThroughSymbol(self),
              air::resolveBufferRoot(self.getMemref()),
              air::resolveBufferRoot(g.getMemref())))
        continue;
      byBlock[g->getBlock()].push_back(g);
    }
    for (auto &[b, gets] : byBlock)
      llvm::sort(gets, [](air::ChannelGetOp a, air::ChannelGetOp b) {
        return a->isBeforeInBlock(b);
      });
    // Split a block's gets at the ops that contain another block's gets on
    // this channel. Each group starts with the DMA at the head of the chain and
    // all lock credits returned, so its releases are placed independently. A
    // release whose fill belongs to the next group only has to follow the
    // buffer's last use before `end`, the op that starts that next group.
    struct Group {
      SmallVector<air::ChannelGetOp> gets;
      Operation *end = nullptr;
    };
    auto groupsOf = [&](Block *b) {
      SmallVector<Operation *> holders;
      for (Block *o : llvm::make_first_range(byBlock))
        if (o != b)
          if (Operation *h = b->findAncestorOpInBlock(*o->getParentOp()))
            holders.push_back(h);
      SmallVector<Group> groups;
      for (auto g : byBlock.lookup(b)) {
        if (groups.empty() || llvm::any_of(holders, [&](Operation *h) {
              return groups.back().gets.back()->isBeforeInBlock(h) &&
                     h->isBeforeInBlock(g);
            }))
          groups.emplace_back();
        groups.back().gets.push_back(g);
      }
      for (Group &grp : groups)
        for (Operation *h : holders)
          if (grp.gets.back()->isBeforeInBlock(h) &&
              (!grp.end || h->isBeforeInBlock(grp.end)))
            grp.end = h;
      return groups;
    };
    SmallVector<air::ChannelGetOp> ring;
    Operation *groupEnd = nullptr;
    for (Group &grp : groupsOf(block))
      if (llvm::is_contained(grp.gets, self)) {
        ring = grp.gets;
        groupEnd = grp.end;
      }
    int64_t n = ring.size();
    if (n < 2 || slots < 1)
      return nullptr;
    // Gets in several blocks: each group of gets must take the BD chain
    // whole, in order, so the DMA is at the chain's start whenever a group
    // begins.
    if (byBlock.size() > 1) {
      SmallVector<SmallVector<air::ChannelGetOp>> allGroups;
      for (Block *b : llvm::make_first_range(byBlock))
        for (Group &grp : groupsOf(b))
          allGroups.push_back(grp.gets);
      SmallVector<Value> roots, chain;
      for (auto g : ring)
        roots.push_back(air::resolveBufferRoot(g.getMemref()));
      for (Value r : roots) {
        if (llvm::is_contained(chain, r))
          break;
        chain.push_back(r);
      }
      auto takesWhole = [&](ArrayRef<Value> unit) {
        return llvm::all_of(allGroups, [&](auto &gets) {
          return gets.size() % unit.size() == 0 &&
                 llvm::all_of(llvm::enumerate(gets), [&](auto ig) {
                   return air::resolveBufferRoot(ig.value().getMemref()) ==
                          unit[ig.index() % unit.size()];
                 });
        });
      };
      if (!takesWhole(chain)) {
        // a chain that fills one buffer more than once, as [k, v, v] does:
        // the unit this block's gets are whole copies of
        size_t p = 1;
        while (roots.size() % p ||
               llvm::any_of(llvm::seq(p, roots.size()),
                            [&](size_t i) { return roots[i] != roots[i % p]; }))
          p++;
        if (!takesWhole(ArrayRef<Value>(roots).take_front(p)))
          return nullptr;
      }
    }
    auto *it = llvm::find(ring, self);
    if (it == ring.end())
      return nullptr;
    int64_t idx = it - ring.begin();
    auto root = [&](int64_t i) {
      return air::resolveBufferRoot(ring[i % n].getMemref());
    };
    auto unsafe = [&]() -> FailureOr<Operation *> {
      get->emitOpError("shares a counting lock with the other buffers of its "
                       "rotation, but the lock's credits let the DMA refill a "
                       "buffer before the core's last use of it");
      return failure();
    };
    // The lock's initial credits admit the first `slots` fills before the
    // core releases anything, so those must fill distinct buffers.
    for (int64_t i = 0; i < std::min(slots, n); i++)
      for (int64_t j = 0; j < i; j++)
        if (root(i) == root(j))
          return unsafe();

    // the pointers the core computes into each buffer of the ring; if an
    // address of one escapes (see collectBufferPointers), leave the release
    // to the usual search
    DenseMap<Value, SetVector<Value>> pointersInto;
    for (int64_t i = 0; i < n; i++) {
      Value buf = root(i);
      if (pointersInto.count(buf))
        continue;
      SmallVector<Value> views;
      core.walk([&](Operation *o) {
        for (Value r : o->getResults())
          if (isa<BaseMemRefType>(r.getType()) &&
              air::resolveBufferRoot(r) == buf)
            views.push_back(r);
      });
      views.push_back(buf);
      BufferPointers pointers = collectBufferPointers(views);
      if (pointers.escapes)
        return nullptr;
      pointersInto[buf] = std::move(pointers.pointers);
    }

    // last op after `from` and before `to` (or the block end) touching any
    // view of `buf` or pointer into it; deallocs do not count
    auto lastUse = [&](Operation *from, Operation *to,
                       Value buf) -> Operation * {
      const SetVector<Value> &pointers = pointersInto[buf];
      Operation *last = nullptr;
      for (Operation *op = from->getNextNode(); op && op != to;
           op = op->getNextNode())
        op->walk([&](Operation *o) {
          if (isa<memref::DeallocOp>(o) || air::isPure(o))
            return;
          if (llvm::any_of(o->getOperands(), [&](Value v) {
                return (isa<BaseMemRefType>(v.getType()) &&
                        air::resolveBufferRoot(v) == buf) ||
                       pointers.contains(v);
              }))
            last = op;
        });
      return last;
    };

    // Whether `holder` touches `buf` before it gets into `buf` from this
    // channel again, i.e. still reads the contents of this group's get.
    auto usedBeforeRefill = [&](Operation *holder, Value buf) {
      const SetVector<Value> &pointers = pointersInto[buf];
      bool used = false;
      holder->walk<WalkOrder::PreOrder>([&](Operation *o) {
        if (auto g = dyn_cast<air::ChannelGetOp>(o))
          if (g.getChanName() == chan &&
              air::resolveBufferRoot(g.getMemref()) == buf)
            return WalkResult::interrupt();
        if (o == holder || isa<memref::DeallocOp>(o) || air::isPure(o))
          return WalkResult::advance();
        if (llvm::any_of(o->getOperands(), [&](Value v) {
              return (isa<BaseMemRefType>(v.getType()) &&
                      air::resolveBufferRoot(v) == buf) ||
                     pointers.contains(v);
            })) {
          used = true;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
      return used;
    };

    Operation *pos = ring.front();
    for (int64_t k = 0; k <= idx; k++) {
      int64_t m = slots + k;
      Value buf = root(m);
      for (int64_t q = m - 1; q > m - 1 - n && q >= 0; q--) {
        if (root(q) != buf)
          continue;
        if (q >= n)
          return unsafe(); // more credits than buffers in the ring
        Operation *next = m < n ? ring[m].getOperation() : groupEnd;
        // The refill comes inside the op that ends the group; if that op
        // still uses the buffer before refilling it, keep the usual release.
        if (m >= n && groupEnd && usedBeforeRefill(groupEnd, buf))
          return nullptr;
        Operation *use = lastUse(ring[q], next, buf);
        Operation *bound = use ? use : ring[q].getOperation();
        if (pos->isBeforeInBlock(bound))
          pos = bound;
        break;
      }
    }
    return pos;
  }

  LogicalResult allocateCoreLocksPerMemcpyOp(
      OpBuilder builder, air::MemcpyInterface memcpyOpIf,
      llvm::SetVector<Operation *> &allocs_to_remap,
      const AIE::AIETargetModel &targetModel,
      air::TileDMAAllocator &tileDmaAlloc, AIE::TileOp tile) {
    bool UsesSemaphoreLocks =
        targetModel.hasProperty(AIE::AIETargetModel::UsesSemaphoreLocks);
    auto dma_alloc = tileDmaAlloc.lookupDMAAllocation(tile, memcpyOpIf);
    if (failed(dma_alloc)) {
      return memcpyOpIf->emitOpError("failed to look up dma allocation.");
    }
    auto tile_channel = dma_alloc.value().dma_channel;
    auto bufferOp = tileDmaAlloc.getBuffer(BufferId, tile, memcpyOpIf);
    if (failed(bufferOp)) {
      return memcpyOpIf->emitOpError("failed to get buffer.");
    }
    // 3-way shared L1: the core-side acquire/release for a channel put/get on
    // this buffer was already emitted by allocateSharedL1BufferLocks (the
    // shared prod/cons wrapping around the core's kernel write). Emitting
    // another core-side lock here would double-acquire the prod lock and
    // deadlock. The op carries the shared prod/cons symbol-refs; skip the
    // core-side lock. The DMA-side BD still picks up the shared pair via
    // getLockForDMA in generateDmaBdProgram.
    //
    // An L1 buffer the core only relays (a get fills it, a later put sends
    // it, nothing else here touches it; possibly several times in a row) is
    // chained through three locks: the S2MM takes "empty" and gives "full",
    // the core takes "full" at a get and gives "ready" at the following put,
    // the MM2S takes "ready" and gives "empty".
    // So the S2MM refills the buffer only after the MM2S has sent it. With a
    // lock pair per direction, the core would give the S2MM's lock back at
    // the put, before the MM2S has read the buffer. The DMA BDs pick up the
    // locks the same way as for a 3-way buffer.
    auto relay = findL1Relay(memcpyOpIf, tileDmaAlloc, tile);
    if (relay && UsesSemaphoreLocks && bufferOp->getSymName()) {
      auto device = tile->getParentOfType<AIE::DeviceOp>();
      auto *ctx = device.getContext();
      std::string name = bufferOp->getSymName()->str();
      std::string empty = name + "_prod_lock", full = name + "_cons_lock",
                  ready = name + "_send_lock";
      if (!relay->front()->hasAttr("air.shared_prod_lock")) {
        air::allocateLockOp(device, tile, /*init=*/1, -1,
                            StringAttr::get(ctx, empty));
        air::allocateLockOp(device, tile, /*init=*/0, -1,
                            StringAttr::get(ctx, full));
        air::allocateLockOp(device, tile, /*init=*/0, -1,
                            StringAttr::get(ctx, ready));
        for (Operation *op : *relay) {
          op->setAttr("air.shared_prod_lock",
                      FlatSymbolRefAttr::get(ctx, empty));
          op->setAttr("air.shared_cons_lock",
                      FlatSymbolRefAttr::get(
                          ctx, isa<air::ChannelGetOp>(op) ? full : ready));
        }
      }
      bool isGet = isa<air::ChannelGetOp>(memcpyOpIf.getOperation());
      auto lock =
          air::lookupBySymName<AIE::LockOp>(device, isGet ? full : ready);
      if (isGet)
        builder.setInsertionPoint(memcpyOpIf);
      else
        builder.setInsertionPointAfter(memcpyOpIf);
      AIE::UseLockOp::create(builder, memcpyOpIf->getLoc(), lock,
                             isGet ? AIE::LockAction::AcquireGreaterEqual
                                   : AIE::LockAction::Release,
                             1);
      Value buf = isGet ? memcpyOpIf.getDstMemref() : memcpyOpIf.getSrcMemref();
      allocs_to_remap.insert(buf.getDefiningOp());
      return success();
    }
    if (memcpyOpIf->hasAttr("air.shared_prod_lock"))
      return success();
    auto locks = tileDmaAlloc.getLockForDMA(memcpyOpIf, tile,
                                            bufferOp.value().getOperation(),
                                            /*lockRaceConditionFix*/ false);
    if (failed(locks))
      return memcpyOpIf->emitOpError("failed to get lock for dma.");
    auto acqLockOp =
        isMM2S(tile_channel) ? locks.value().second : locks.value().first;
    auto relLockOp =
        isMM2S(tile_channel) ? locks.value().first : locks.value().second;
    int64_t lockAqValue = -1;
    int64_t lockRelValue = -1;
    Value alloc = nullptr;
    auto tileInbound = isTileInbound(memcpyOpIf, air::MemorySpace::L1);
    if (failed(tileInbound))
      return failure();
    if (tileInbound.value()) {
      lockAqValue = UsesSemaphoreLocks ? 1 : 1;
      lockRelValue = UsesSemaphoreLocks ? 1 : 0;
      alloc = memcpyOpIf.getDstMemref();
    } else {
      lockAqValue = UsesSemaphoreLocks ? 1 : 0;
      lockRelValue = UsesSemaphoreLocks ? 1 : 1;
      alloc = memcpyOpIf.getSrcMemref();
    }

    // Producer-side re-feed. An outbound channel put that re-sends ONE resident
    // buffer N times (e.g. an activation output streamed once per GEMV
    // row-block iteration) is expressed by air.refeed_count=N. The producing
    // core writes the buffer once and the DMA's count-free self-loop BD
    // re-reads it; the single core-side release must free N read-tokens so the
    // BD fires N times. The count reaches the put via air-annotate-refeed,
    // which runs at the head of the pipeline and collapses the N-trip loop the
    // front end writes; by the time air-to-aie sees the put the loop is gone
    // and N is on the op.
    if (UsesSemaphoreLocks && !tileInbound.value()) {
      int64_t n = 1;
      if (auto chanIf =
              dyn_cast<air::ChannelInterface>(memcpyOpIf.getOperation()))
        n = air::getRefeedCount(chanIf);
      if (n > 1) {
        lockRelValue *= n;
        // Re-dispatch correctness: the DMA self-loop releases the buf-free
        // (acquire) lock once per re-send, i.e. N times per dispatch, while the
        // producing core overwrites the resident buffer only once. The core
        // must re-acquire ALL N freed tokens before the next overwrite, and the
        // buf-free lock must INIT to N (else the first dispatch's acquire>=N
        // can never fire). Without this the buf-free lock leaks N-1 every
        // dispatch, accumulating into a re-dispatch parity stall.
        lockAqValue *= n;
        // getRefeedCount guarantees 1 < n <= INT32_MAX, so the narrowing is
        // safe.
        if (auto initOpt = acqLockOp.getInit(); !initOpt || *initOpt < n)
          acqLockOp.setInit(static_cast<int32_t>(n));
      }
    }

    // Detect if multiple outbound puts in this DMA allocation share the same
    // source buffer. When true, use per-put interleaved lock placement to
    // prevent the second put from overwriting the buffer before the DMA
    // finishes reading the first put's data.
    bool sharedStagingBuffer = false;
    if (!tileInbound.value() && isa<AIE::BufferOp>(alloc.getDefiningOp()) &&
        dma_alloc.value().memcpyOps.size() > 1) {
      int sameBufCount = 0;
      for (auto *op : dma_alloc.value().memcpyOps) {
        if (auto other = dyn_cast_if_present<air::MemcpyInterface>(op)) {
          auto otherInbound = isTileInbound(other, air::MemorySpace::L1);
          if (succeeded(otherInbound) && !otherInbound.value() &&
              other.getSrcMemref() == alloc)
            sameBufCount++;
        }
      }
      sharedStagingBuffer = sameBufCount > 1;
    }

    if (auto bco = dyn_cast_if_present<bufferization::ToBufferOp>(
            alloc.getDefiningOp()))
      builder.setInsertionPoint(bco.getOperand().getDefiningOp());
    else if (isa<memref::AllocaOp>(alloc.getDefiningOp()))
      builder.setInsertionPoint(alloc.getDefiningOp());
    else if (!tileInbound.value() &&
             isa<AIE::BufferOp>(alloc.getDefiningOp())) {
      if (sharedStagingBuffer) {
        // Protect the writes that PREPARE this send, not just the put. A
        // put lowers to a DMA handoff, so acquiring immediately before it is
        // too late: an opaque kernel may already have overwritten the buffer
        // while the previous DMA is still reading it. Scan only this block
        // and stop at a preceding DMA access (including one in a region), so
        // consecutive sends remain separate critical sections. Opaque calls
        // conservatively count as accesses regardless of argument order.
        llvm::SmallDenseSet<Value> aliases;
        air::collectBufferAliases(alloc, aliases);
        Operation *firstAccess = memcpyOpIf.getOperation();
        for (Operation *op = memcpyOpIf->getPrevNode(); op;
             op = op->getPrevNode()) {
          bool hasAccess = false;
          bool hasDmaAccess = false;
          op->walk([&](Operation *nested) {
            if (air::isPure(nested))
              return;
            for (Value operand : nested->getOperands()) {
              if (!aliases.contains(operand))
                continue;
              hasAccess = true;
              hasDmaAccess |= isa<air::MemcpyInterface>(nested);
            }
          });
          if (hasDmaAccess)
            break;
          if (hasAccess)
            firstAccess = op;
        }
        builder.setInsertionPoint(firstAccess);
      } else {
        auto br = dyn_cast_if_present<cf::BranchOp>(
            memcpyOpIf->getBlock()->getTerminator());
        if (br)
          builder.setInsertionPointToStart(br.getDest());
        else
          builder.setInsertionPointToStart(memcpyOpIf->getBlock());
      }
    } else
      builder.setInsertionPoint(memcpyOpIf);

    AIE::UseLockOp::create(builder, memcpyOpIf->getLoc(), acqLockOp,
                           UsesSemaphoreLocks
                               ? AIE::LockAction::AcquireGreaterEqual
                               : AIE::LockAction::Acquire,
                           lockAqValue);

    // Try to find the end of lifetime for the data copied by memcpyOpIf, and
    // put the unlock.
    if (sharedStagingBuffer) {
      // Interleaved mode: release rlock immediately after the put so the DMA
      // can read the buffer before the next put overwrites it. The next put's
      // acquire(wlock) will block until the DMA completes reading.
      builder.setInsertionPointAfter(memcpyOpIf);
      AIE::UseLockOp::create(builder, memcpyOpIf->getLoc(), relLockOp,
                             AIE::LockAction::Release, lockRelValue);
    } else if (FailureOr<Operation *> ringPos =
                   tileInbound.value() && UsesSemaphoreLocks &&
                           relLockOp.getInit() &&
                           !getsFillDistinctBuffers(memcpyOpIf)
                       ? findRingReleasePoint(memcpyOpIf,
                                              dma_alloc.value().memcpyOps,
                                              *relLockOp.getInit())
                       : FailureOr<Operation *>(nullptr);
               failed(ringPos)) {
      return failure();
    } else if (*ringPos) {
      // the channel's gets reuse a buffer: release as the DMA refills
      builder.setInsertionPointAfter(*ringPos);
      AIE::UseLockOp::create(builder, (*ringPos)->getLoc(), relLockOp,
                             AIE::LockAction::Release, lockRelValue);
    } else if (auto nextWriter = findNextDmaWriteOp(memcpyOpIf, alloc)) {
      // Lifetime ends if dma writes into the same buffer.
      builder.setInsertionPoint(nextWriter);
      AIE::UseLockOp::create(builder, nextWriter->getLoc(), relLockOp,
                             AIE::LockAction::Release, lockRelValue);
    } else if (auto lastAccessOp = findLastReadOrWriteOp(
                   memcpyOpIf, alloc, /*ignoreFree=*/!tileInbound.value())) {
      // Lifetime ends after the last read/write access to buffer.
      builder.setInsertionPointAfter(lastAccessOp);
      AIE::UseLockOp::create(builder, lastAccessOp->getLoc(), relLockOp,
                             AIE::LockAction::Release, lockRelValue);
    } else if (!tileInbound.value()) {
      // A sent buffer is the DMA's once nothing here touches it again; its
      // dealloc does not, and may sit after the loop that sends it.
      builder.setInsertionPointAfter(memcpyOpIf);
      AIE::UseLockOp::create(builder, memcpyOpIf->getLoc(), relLockOp,
                             AIE::LockAction::Release, lockRelValue);
    } else {
      // Lifetime ends at end of block.
      auto t = memcpyOpIf->getBlock()->getTerminator();
      builder.setInsertionPoint(t);
      AIE::UseLockOp::create(builder, t->getLoc(), relLockOp,
                             AIE::LockAction::Release, lockRelValue);
    }
    allocs_to_remap.insert(alloc.getDefiningOp());
    return success();
  }

  template <typename dmaAllocatorTy, typename bufferOpTy, typename memOpTy>
  LogicalResult
  generateDmaBdProgram(OpBuilder builder,
                       const AIE::AIETargetModel &targetModel,
                       llvm::MapVector<std::pair<AIE::DMAChannelDir, int>,
                                       std::vector<Operation *>>
                           dma_memcpys,
                       dmaAllocatorTy dmaAlloc, mlir::Location loc, memOpTy mem,
                       AIE::TileLike tile, bool lockRaceConditionFix = false,
                       bool lockRaceConditionFixV2 = false) {

    // Under use-lock-race-condition-fix, a memtile buffer moved by one transfer
    // on one side and by several on the other: the one transfer holds the lock
    // pairs of all the others, so a slice cannot be refilled before it is read
    // out, nor read before the buffer is filled. Maps each such buffer to the
    // direction of its one transfer. Transfers on the same air.channel and DMA
    // channel share a lock pair, which counts them. If all of the several
    // share one, the buffer keeps one counted lock pair. One counted pair
    // shared by several channels is not enough: a DMA channel acquires its
    // next BD's lock as soon as its current BD is done, so a channel that
    // finishes its transfers early takes slots meant for another channel.
    llvm::DenseMap<Operation *, AIE::DMAChannelDir> heldLockSide;
    // For a buffer in heldLockSide: the number of transfers on each
    // (air.channel, DMA channel) of the side with several.
    llvm::DenseMap<std::tuple<Operation *, Operation *, int>, int64_t>
        heldTransferCounts;
    if constexpr (std::is_same_v<dmaAllocatorTy, air::MemTileDMAAllocator>) {
      if (lockRaceConditionFix) {
        // Per buffer: the (air.channel, DMA channel) of each transfer reading
        // it (MM2S) and of each transfer writing it (S2MM).
        using LockKey = std::pair<Operation *, int>;
        llvm::MapVector<Operation *,
                        std::pair<SmallVector<LockKey>, SmallVector<LockKey>>>
            transfers;
        for (auto &entry : dma_memcpys) {
          for (Operation *op : entry.second) {
            auto memcpyOp = cast<air::MemcpyInterface>(op);
            auto buf = dmaAlloc.getBuffer(BufferId, nullptr, memcpyOp);
            if (failed(buf))
              continue;
            Operation *chanDecl = op;
            if (auto chanIf = dyn_cast<air::ChannelInterface>(op))
              chanDecl = air::getChannelDeclarationThroughSymbol(chanIf);
            LockKey key(chanDecl, entry.first.second);
            auto &keys = transfers[buf.value().getOperation()];
            if (entry.first.first == AIE::DMAChannelDir::MM2S)
              keys.first.push_back(key);
            else
              keys.second.push_back(key);
          }
        }
        for (auto &entry : transfers) {
          auto buf = cast<AIE::BufferOp>(entry.first);
          if (buf->hasAttr(air::attrs::CountedLock) ||
              air::usesChainLock(buf, lockRaceConditionFixV2))
            continue;
          // A re-fed buffer's locks count re-sends, so each of its pairs must
          // stand for one transfer.
          bool refed = air::getRefeedCount(buf.getOperation()) > 1;
          auto ownPairs = [&](const SmallVector<LockKey> &keys) {
            size_t n = llvm::DenseSet<LockKey>(keys.begin(), keys.end()).size();
            return n > 1 && (!refed || n == keys.size());
          };
          const auto &reads = entry.second.first;
          const auto &writes = entry.second.second;
          const SmallVector<LockKey> *several = nullptr;
          if (reads.size() == 1 && ownPairs(writes)) {
            heldLockSide[entry.first] = AIE::DMAChannelDir::MM2S;
            several = &writes;
          } else if (writes.size() == 1 && ownPairs(reads)) {
            heldLockSide[entry.first] = AIE::DMAChannelDir::S2MM;
            several = &reads;
          }
          if (several) {
            for (const LockKey &key : *several)
              heldTransferCounts[{entry.first, key.first, key.second}]++;
          } else if ((reads.size() == 1 && writes.size() > 1) ||
                     (writes.size() == 1 && reads.size() > 1))
            dmaAlloc.countedLockBuffers.insert(entry.first);
        }
        for (auto &entry : heldLockSide)
          dmaAlloc.heldLockBuffers.insert(entry.first);
      }
    }
    // A memtile buffer moved by several transfers on both sides, in phases
    // (air::getPhasedTransfers): a ring of locks per slot, lock p of a slot
    // handing it from phase p to phase p + 1. None of the lock pairs below
    // orders such a buffer's transfers: a pair links one transfer on each side.
    struct PhasedBuffer {
      air::PhasedTransfers transfers;
      SmallVector<SmallVector<AIE::LockOp>> locks; // [phase][slot]
    };
    llvm::MapVector<Operation *, PhasedBuffer> phasedBuffers;
    llvm::DenseMap<Operation *, Operation *> phasedBufferOf;
    if constexpr (std::is_same_v<dmaAllocatorTy, air::MemTileDMAAllocator>) {
      if (targetModel.hasProperty(AIE::AIETargetModel::UsesSemaphoreLocks)) {
        auto device = tile->template getParentOfType<AIE::DeviceOp>();
        for (auto &entry : dma_memcpys) {
          for (Operation *op : entry.second) {
            auto memcpyOp = cast<air::MemcpyInterface>(op);
            auto buf = dmaAlloc.getBuffer(BufferId, nullptr, memcpyOp);
            if (failed(buf))
              continue;
            Operation *bufOp = buf.value().getOperation();
            if (!phasedBuffers.contains(bufOp)) {
              Value m = entry.first.first == AIE::DMAChannelDir::MM2S
                            ? memcpyOp.getSrcMemref()
                            : memcpyOp.getDstMemref();
              auto phased = air::getPhasedTransfers(m);
              if (!phased)
                continue;
              phasedBuffers.insert({bufOp, PhasedBuffer{*phased, {}}});
            }
            if (phasedBuffers[bufOp].transfers.phaseSlot.contains(op))
              phasedBufferOf[op] = bufOp;
          }
        }
        // Each transfer a DMA channel of its own: a channel's transfers fold
        // into repeats of one BD, which cannot keep their phases apart.
        llvm::DenseSet<Operation *> declined;
        for (auto &entry : dma_memcpys) {
          llvm::DenseSet<Operation *> onChannel;
          for (Operation *op : entry.second)
            if (auto it = phasedBufferOf.find(op); it != phasedBufferOf.end())
              if (!onChannel.insert(it->second).second)
                declined.insert(it->second);
        }
        for (auto &[bufOp, pb] : phasedBuffers) {
          if (declined.contains(bufOp))
            continue;
          // the last phase's locks start free: the first phase goes first
          int64_t k = pb.transfers.numPhases;
          for (int64_t p = 0; p < k; p++) {
            pb.locks.emplace_back();
            for (int64_t t = 0; t < pb.transfers.numSlots; t++)
              pb.locks.back().push_back(
                  air::allocateLockOp(device, tile, p == k - 1 ? 1 : 0));
          }
        }
        phasedBuffers.remove_if(
            [&](auto &entry) { return declined.contains(entry.first); });
        for (auto it = phasedBufferOf.begin(); it != phasedBufferOf.end();)
          if (!phasedBuffers.contains(it->second))
            phasedBufferOf.erase(it++);
          else
            ++it;
      }
    }

    auto holdsLocks = [&](AIE::DMAChannelDir dir, Operation *op) {
      if (heldLockSide.empty())
        return false;
      auto memcpyOp = cast<air::MemcpyInterface>(op);
      auto buf = dmaAlloc.getBuffer(BufferId, nullptr, memcpyOp);
      if (failed(buf))
        return false;
      auto it = heldLockSide.find(buf.value().getOperation());
      return it != heldLockSide.end() && it->second == dir;
    };

    llvm::MapVector<std::pair<AIE::DMAChannelDir, int>,
                    std::vector<Operation *>>
        dma_memcpys_sorted;
    if (lockRaceConditionFix) {
      // Sort MapVector dma_memcpys by moving all entries containing dummy BDs
      // to the end.
      auto isVectorOfZeros = [](ArrayRef<OpFoldResult> vector) {
        if (vector.empty())
          return false; // Return false if the vector is empty.
        return llvm::all_of(vector, [](OpFoldResult v) {
          auto constV = getConstantIntValue(v);
          if (!constV)
            return false;
          return *constV == 0;
        });
      };
      // Find dummy BDs.
      auto containsDummyBDs = [isVectorOfZeros](std::vector<Operation *> ops) {
        return llvm::any_of(ops, [&](Operation *op) {
          auto chanIf = dyn_cast_if_present<air::ChannelInterface>(op);
          return chanIf && isVectorOfZeros(chanIf.getMixedSizes());
        });
      };
      // A channel whose transfer holds another side's locks goes last too:
      // those locks are allocated by the other side's channels.
      auto goesLast = [&](AIE::DMAChannelDir dir,
                          const std::vector<Operation *> &ops) {
        return containsDummyBDs(ops) || llvm::any_of(ops, [&](Operation *op) {
                 return holdsLocks(dir, op);
               });
      };
      // Sort MapVector.
      for (auto &entry : dma_memcpys) {
        if (!goesLast(entry.first.first, entry.second))
          dma_memcpys_sorted.insert(std::move(entry));
      }
      for (auto &entry : dma_memcpys) {
        if (goesLast(entry.first.first, entry.second))
          dma_memcpys_sorted.insert(std::move(entry));
      }
    } else
      dma_memcpys_sorted = dma_memcpys;

    // The chain-lock ping-pong twin alternates a buffer between two instances,
    // so every channel moving it has to alternate too. A channel that also
    // moves other transfers, in the same task or in other tasks, runs each BD
    // once per repeat and cannot; such a buffer stays single.
    llvm::DenseSet<Value> singleSlot;
    for (auto &[dma_chan, memcpy_ops] : dma_memcpys_sorted) {
      auto counts = air::getRepeatCounts(memcpy_ops);
      for (auto &[rep, task_ops] : counts)
        if (task_ops.size() != 1 || counts.size() != 1)
          for (Operation *op : task_ops)
            if (Value m = memtileSideMemref(op))
              singleSlot.insert(m);
      // A descriptor a core patches points at one buffer.
      for (Operation *op : memcpy_ops)
        if (op->hasAttr("air.device_issue"))
          if (Value m = memtileSideMemref(op))
            singleSlot.insert(m);
    }

    // A core whose herd runs its body several times in one dispatch (a wave
    // of a decode, say): a channel of several finite tasks would run them
    // once, and the next run's transfers would never start. Each channel's
    // tasks are unrolled into one circular chain instead (below). The tile's
    // BDs are shared by all its channels, so the chains must fit together.
    // A looping core runs its body again in the next dispatch, too: its
    // chains are unrolled where they fit, and otherwise serve one dispatch.
    bool rerunChains = false;
    if constexpr (std::is_same_v<dmaAllocatorTy, air::TileDMAAllocator>) {
      auto tileOp = dyn_cast<AIE::TileOp>(tile.getOperation());
      AIE::CoreOp core = tileOp ? tileOp.getCoreOp() : AIE::CoreOp();
      bool reruns = core && core->hasAttr("air.reruns");
      if (core && (reruns || core->hasAttr("air.loops"))) {
        rerunChains = true;
        int64_t bds = 0;
        // (each channel's chain folded to its unit, as it is emitted below: a
        // single task too -- a rotation over the same buffers in each of the
        // core's loops is one copy of its buffers)
        for (auto &[dma_chan, memcpy_ops] : dma_memcpys_sorted)
          bds += air::getRerunChain(air::getRepeatCounts(memcpy_ops)).size();
        int64_t have = targetModel.getNumBDs(tileOp.getCol(), tileOp.getRow());
        if (bds > have && !reruns)
          rerunChains = false;
        else if (bds > have)
          return core.emitOpError("runs its herd's body several times in one "
                                  "dispatch, so each of its DMA channels "
                                  "chains its transfers, unrolled by their "
                                  "repeat counts, in one circular BD chain; "
                                  "the chains take ")
                 << bds << " BDs, and the tile has " << have;
      }
    }

    // The first block
    Block *channel_head = nullptr;
    Block *end_bb = nullptr;

    for (auto &[dma_chan, memcpy_ops] : dma_memcpys_sorted) {
      AIE::DMAChannelDir dir = dma_chan.first;
      int chan = dma_chan.second;

      // A transfer whose descriptor a core patches and starts: no chain starts
      // it. The runtime sequence writes it, so it needs its channel alone.
      if constexpr (!std::is_same_v<dmaAllocatorTy, air::ShimDMAAllocator>) {
        if (llvm::any_of(memcpy_ops, [](Operation *op) {
              return op->hasAttr("air.device_issue");
            })) {
          // Unrolled copies of one transfer are one descriptor, started
          // once per copy.
          Attribute id = memcpy_ops.front()->getAttr("air.device_issue");
          if (llvm::any_of(memcpy_ops, [&](Operation *op) {
                return op->getAttr("air.device_issue") != id;
              }))
            return memcpy_ops.front()->emitOpError(
                "is started by a core at run time, so it needs a DMA channel "
                "of its own");
          auto memcpyOp = cast<air::MemcpyInterface>(memcpy_ops.front());
          auto bufferOp =
              dmaAlloc.getBuffer(BufferId,
                                 dyn_cast<AIE::TileOp>(tile.getOperation())
                                     ? cast<AIE::TileOp>(tile.getOperation())
                                     : nullptr,
                                 memcpyOp);
          if (failed(bufferOp))
            return memcpyOp->emitOpError("failed to get buffer.");
          // The core writes the descriptor's address itself, so the buffer
          // gets a fixed one, at the top of the tile's memory.
          AIE::BufferOp buf = bufferOp.value();
          if (!buf.getAddress()) {
            int64_t top = tile.isMemTile() ? targetModel.getMemTileSize()
                                           : targetModel.getLocalMemorySize();
            mem->template getParentOfType<AIE::DeviceOp>().walk(
                [&](AIE::BufferOp b) {
                  if (b.getTile() == buf.getTile() && b.getAddress())
                    top = std::min<int64_t>(top, *b.getAddress());
                });
            int64_t addr = (top - buf.getAllocationSize()) & ~int64_t(63);
            if (addr < 0)
              return memcpyOp->emitOpError(
                  "is started by a core at run time, and its buffer does not "
                  "fit at the top of the tile's memory");
            buf.setAddressAttr(
                IntegerAttr::get(IntegerType::get(buf.getContext(), 32), addr));
          }
          auto locks = dmaAlloc.getLockForDMA(
              memcpyOp, tile, bufferOp->getOperation(), lockRaceConditionFix,
              lockRaceConditionFixV2);
          if (failed(locks))
            return memcpyOp->emitOpError("failed to get lock for dma.");
          // The descriptor is a task in a runtime sequence of its own: no
          // configuration starts it; airrt-to-npu moves it into the real one.
          auto device = mem->template getParentOfType<AIE::DeviceOp>();
          AIE::RuntimeSequenceOp seq = nullptr;
          device.walk([&](AIE::RuntimeSequenceOp s) {
            if (s.getSymName() == "__air_issue_templates")
              seq = s;
          });
          OpBuilder cb(device.getBody()->getTerminator());
          if (!seq) {
            seq = AIE::RuntimeSequenceOp::create(
                cb, loc, "__air_issue_templates", nullptr, nullptr, nullptr,
                nullptr);
            cb.createBlock(&seq.getBody());
          }
          cb.setInsertionPointToEnd(&seq.getBody().front());
          auto chain = AIEX::DMAConfigureTaskOp::create(
              cb, loc, cb.getIndexType(), tile->getResult(0), dir, chan,
              /*issue_token=*/false, /*repeat_count=*/0,
              /*repeat_count_val=*/Value(), /*packet=*/nullptr,
              /*out_of_order=*/false, /*alloc=*/nullptr);
          Block *blk = cb.createBlock(&chain.getBody());
          auto bd = generateDmaBd<bufferOpTy>(
              loc, dir, locks.value(), tile, targetModel, blk, memcpyOp,
              bufferOp.value(), chan, lockRaceConditionFixV2);
          if (failed(bd))
            return memcpyOp->emitOpError("failed to generate dma bd.");
          auto tb = OpBuilder::atBlockEnd(blk);
          AIE::EndOp::create(tb, loc);
          chain->setAttr("air.device_issue", id);
          chain->setAttr("air.device_issue_channel",
                         tb.getI32IntegerAttr(chan));
          chain->setAttr("air.device_issue_dir",
                         tb.getI32IntegerAttr(static_cast<int32_t>(dir)));
          continue;
        }
      }

      // One entry per BD task, in program order: the repeat count the task runs
      // at, and the transfers it chains. A repeat count can recur -- two loops
      // with equal trip counts are two tasks, not one (see getRepeatCounts).
      llvm::DenseMap<Operation *, int64_t> timesPerTrip;
      // A tile's or memtile's tasks are all queued when the device is
      // configured, and a full task queue drops what is pushed to it; every
      // task also takes a BD of the tile.
      unsigned maxTasks = 0;
      if constexpr (!std::is_same_v<dmaAllocatorTy, air::ShimDMAAllocator>) {
        maxTasks = targetModel.getDmaTaskQueueDepth();
        if (!maxTasks)
          maxTasks = targetModel.getNumBDs(tile.getTileType());
      }
      bool tooManyTasks = false;
      SmallVector<std::pair<int, llvm::SetVector<Operation *>>> repeat_counts =
          air::getRepeatCounts(memcpy_ops, &timesPerTrip, maxTasks,
                               &tooManyTasks);
      if (tooManyTasks)
        return memcpy_ops.front()->emitOpError(
                   "is moved in a loop nest whose trips each run several DMA "
                   "tasks on its channel, in order; that takes more than the ")
               << maxTasks << " tasks the channel can hold";

      // Note: each entry in repeat_counts is one BD task, in program order. If
      // the whole channel collapses to a single entry -- every memcpy op on it
      // repeating the same number of times, with nothing between them to split
      // the run -- there is no repeat count to program and we generate BDs in
      // infinite loop mode instead.
      bool infiniteBDLoopMode = repeat_counts.size() == 1;
      for (auto &[rep, task_ops] : repeat_counts)
        if (rep == air::kUnsupportedRunTimeRepeatCount)
          return task_ops.front()->emitOpError(
              "repeats a run-time number of times, but also a fixed number of "
              "times within it beside other transfers or from a re-fed "
              "buffer, or other times in a row than the transfers its BD "
              "also stands for, or in run-time loops with other bounds than "
              "those of the transfers before it on its DMA channel; one "
              "circular BD chain cannot express that");
      // The chain sends in BD order, so a core must release its puts in that
      // order. A put sent several times in a row per trip waits inside its
      // loop for the DMA to send its previous fill, while the DMA may wait for
      // an earlier put whose release comes after the loop.
      if constexpr (std::is_same_v<dmaAllocatorTy, air::TileDMAAllocator>) {
        if (dir == AIE::DMAChannelDir::MM2S && repeat_counts.size() == 1 &&
            repeat_counts.front().second.size() > 1)
          for (Operation *op : repeat_counts.front().second)
            if (timesPerTrip.lookup(op) > 1)
              return op->emitOpError(
                  "is sent several times in a row per trip from a core, "
                  "beside other transfers on its DMA channel; the core's "
                  "releases cannot follow the order of the circular BD chain");
      }
      if (!infiniteBDLoopMode && !hostChainOf(memcpy_ops))
        for (auto &[rep, task_ops] : repeat_counts)
          if (rep == air::kRunTimeRepeatCount)
            return task_ops.front()->emitOpError(
                "repeats a run-time number of times on a DMA channel with "
                "other tasks; its BD repeat count would be fixed in the "
                "configuration");

      // Sends per fill of a re-fed producer (air.refeed_count), read off the
      // same carrier the lock allocation reads: the put for a core producer,
      // the buffer for a memtile one. A memtile buffer drained by several ops
      // carries their summed count, so each op's share is unknown. Such a
      // buffer, and a transfer holding another side's locks, keep the chain as
      // built.
      auto sendsPerFill = [&](Operation *op) -> std::optional<int64_t> {
        if (dir != AIE::DMAChannelDir::MM2S)
          return 1;
        if constexpr (std::is_same_v<dmaAllocatorTy, air::TileDMAAllocator>) {
          if (auto chanIf = dyn_cast<air::ChannelInterface>(op))
            return air::getRefeedCount(chanIf);
          return 1;
        } else if constexpr (std::is_same_v<dmaAllocatorTy,
                                            air::MemTileDMAAllocator>) {
          auto memcpyOp = cast<air::MemcpyInterface>(op);
          auto buf = dmaAlloc.getBuffer(BufferId, nullptr, memcpyOp);
          if (failed(buf))
            return std::nullopt;
          int64_t n = air::getRefeedCount(buf.value().getOperation());
          if (n == 1)
            return 1;
          if (holdsLocks(dir, op))
            return std::nullopt;
          for (auto *user : buf.value().getResult().getUsers()) {
            auto other = dyn_cast<air::MemcpyInterface>(user);
            if (other && user != op &&
                other.getSrcMemref() == buf.value().getResult())
              return std::nullopt;
          }
          return n;
        } else {
          return 1;
        }
      };

      // On a core that reruns its herd's body (see rerunChains), a channel of
      // several tasks -- each of a constant repeat count, as checked above --
      // becomes one circular chain: each task's transfers as many times in a
      // row as it repeats, in program order, which is the order the core
      // releases them in.
      std::optional<SmallVector<Operation *>> unrolledChain;
      if (rerunChains && !infiniteBDLoopMode) {
        unrolledChain = air::getRerunChain(repeat_counts);
        infiniteBDLoopMode = true;
        auto all = repeat_counts.front();
        for (auto &rc : llvm::drop_begin(repeat_counts))
          all.second.insert(rc.second.begin(), rc.second.end());
        all.first = 0;
        repeat_counts.assign(1, all);
      }

      // A host chain (air.host_chain, see AIRDmaToChannel): the transfers of
      // the channel have run-time lengths, so the host writes the chain and
      // starts it in every dispatch. The chain is built as a circular one and
      // later moved into a template (moveHostChainsToTemplates), finite: it
      // runs as many times per dispatch as its transfers run.
      bool hostChain = hostChainOf(memcpy_ops);
      // A host chain's fill waits for the reads of the fill before it, counts
      // fixed in its BDs: a buffer read a run-time number of times between two
      // fills (a run-time loop of reads only) has no such count.
      if (hostChain && dir == AIE::DMAChannelDir::S2MM)
        for (Operation *op : memcpy_ops) {
          Value buf = cast<air::MemcpyInterface>(op).getDstMemref();
          if (!buf)
            continue;
          for (Operation *user : buf.getUsers()) {
            auto reader = dyn_cast<air::MemcpyInterface>(user);
            if (!reader || reader.getSrcMemref() != buf)
              continue;
            for (Operation *p = user->getParentOp();
                 p && !isa<AIE::DeviceOp, func::FuncOp>(p);
                 p = p->getParentOp()) {
              auto loop = dyn_cast<scf::ForOp>(p);
              if (!loop || air::getStaticScfForTripCountAsInt(loop))
                continue;
              bool fills = loop->walk([&](air::MemcpyInterface m) {
                                 return m.getDstMemref() == buf
                                            ? WalkResult::interrupt()
                                            : WalkResult::advance();
                               })
                               .wasInterrupted();
              if (!fills)
                return user->emitOpError(
                    "reads a buffer of a host chain a run-time number of "
                    "times between two of its fills; the fills' lock counts "
                    "are fixed in their descriptors");
            }
          }
        }
      // A host chain whose fills wait for different numbers of reads (a
      // staggered buffer's first, repeated and last fills): one task per loop
      // nest around its transfers, in program order, each repeated as often
      // as its loops run -- the repeated fills one task of a run-time repeat
      // count between the others.
      if (hostChain && dir == AIE::DMAChannelDir::S2MM &&
          llvm::any_of(memcpy_ops, [](Operation *op) {
            auto mc = cast<air::MemcpyInterface>(op);
            return mc.getDstMemref() &&
                   air::getFillLockCounts(mc.getDstMemref()).has_value();
          })) {
        llvm::SetVector<Operation *> mine(memcpy_ops.begin(), memcpy_ops.end());
        SmallVector<Operation *> ordered;
        Operation *first = memcpy_ops.front();
        first->getParentOfType<AIE::DeviceOp>().walk([&](Operation *o) {
          if (mine.contains(o))
            ordered.push_back(o);
        });
        auto loopsOf = [](Operation *op) {
          SmallVector<Operation *> loops;
          for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
            if (isa<scf::ForOp, affine::AffineForOp>(p))
              loops.push_back(p);
          return loops;
        };
        repeat_counts.clear();
        SmallVector<Operation *> groupLoops;
        for (Operation *op : ordered) {
          auto loops = loopsOf(op);
          if (repeat_counts.empty() || loops != groupLoops) {
            repeat_counts.push_back({0, llvm::SetVector<Operation *>()});
            groupLoops = loops;
          }
          repeat_counts.back().second.insert(op);
        }
        infiniteBDLoopMode = false;
        // (every task is queued at the start of the dispatch)
        if (maxTasks && repeat_counts.size() > maxTasks)
          return memcpy_ops.front()->emitOpError("is a host chain of fills in ")
                 << repeat_counts.size()
                 << " loop nests, one DMA task each; that takes more than the "
                 << maxTasks << " tasks the channel can hold";
      }
      if (hostChain) {
        if (!llvm::all_of(memcpy_ops, [](Operation *op) {
              return op->hasAttr("air.host_chain");
            }))
          return memcpy_ops.front()->emitOpError(
              "has a run-time size in a loop: its DMA channel is a chain the "
              "host writes every dispatch, and every transfer on the channel "
              "must have one");
      }
      // A host chain of several tasks (a loop with a run-time trip count
      // between others): each transfer belongs to the task that chains it, or
      // one equivalent to it.
      llvm::DenseMap<Operation *, unsigned> ownerTask;
      if (hostChain)
        for (Operation *op : memcpy_ops) {
          for (auto [i, rc] : llvm::enumerate(repeat_counts))
            if (!ownerTask.count(op) && rc.second.contains(op))
              ownerTask[op] = i;
          for (auto [i, rc] : llvm::enumerate(repeat_counts))
            if (!ownerTask.count(op) &&
                llvm::any_of(rc.second, [&](Operation *u) {
                  return air::memcpyIMappedToEquivalentBDs(op, u);
                }))
              ownerTask[op] = i;
          if (!ownerTask.count(op))
            return op->emitOpError(
                "has a run-time size but no task of its channel chains it");
        }

      unsigned taskId = 0;
      // For every BD task
      for (auto &[rep, task_ops] : repeat_counts) {
        // A circular chain sends each re-fed transfer as many times per fill
        // as its flow needs, and a transfer run several times in a row per
        // trip that many times (see getCircularChainBDs); a finite task runs
        // its BDs once per repeat.
        SmallVector<Operation *> bd_ops =
            unrolledChain ? *unrolledChain
            : infiniteBDLoopMode
                ? air::getCircularChainBDs(memcpy_ops, task_ops.getArrayRef(),
                                           sendsPerFill, timesPerTrip)
                : SmallVector<Operation *>(task_ops.begin(), task_ops.end());
        // (a rerun core's circular chain of copies of a unit -- a rotation
        // over the same buffers in each of its loops: the unit)
        if (rerunChains && infiniteBDLoopMode && !unrolledChain)
          bd_ops = air::getCircularChainUnit(bd_ops);
        // (a host chain of copies of a unit: the unit, its repeat count the
        // copies -- the host writes every BD of it in every dispatch)
        // (the chain before, to map each transfer to its slot of the unit)
        SmallVector<Operation *> hostChainFull(bd_ops.begin(), bd_ops.end());
        if (hostChain)
          bd_ops = air::getCircularChainUnit(bd_ops);
        // (a circular chain of copies of a unit, each a stride on: the unit,
        // its BDs iterating)
        std::optional<IteratingChain> iterating;
        if constexpr (std::is_same_v<bufferOpTy, AIE::BufferOp>)
          if (infiniteBDLoopMode)
            iterating = foldIteratingChain(bd_ops);
        // (and so are the transfers of a phased buffer, each with its locks)
        if (iterating && llvm::any_of(bd_ops, [&](Operation *op) {
              return phasedBufferOf.contains(op);
            }))
          iterating.reset();
        // (fills with counts of their own are BDs of their own)
        if (iterating && llvm::any_of(bd_ops, [](Operation *op) {
              auto mc = cast<air::MemcpyInterface>(op);
              return mc.getDstMemref() &&
                     air::getFillLockCounts(mc.getDstMemref()).has_value();
            }))
          iterating.reset();
        // (a host chain keeps one BD per transfer: the host sets each length)
        if (hostChain)
          iterating.reset();
        // (only an iteration the target encodes: else the chain as it is)
        if (iterating) {
          auto tileType = tile.getTileType();
          bool encodable =
              targetModel.hasProperty(AIE::AIETargetModel::UsesBDIteration) &&
              iterating->size <=
                  (int64_t(1) << targetModel.getDmaBdIterBits(tileType));
          for (size_t u = 0; u < iterating->unit && encodable; u++) {
            int64_t stride = iterating->strides[u];
            if (stride <= 0)
              continue;
            auto ty = cast<BaseMemRefType>(
                cast<air::ChannelInterface>(bd_ops[u]).getMemref().getType());
            int64_t bytes = stride * ty.getElementTypeBitWidth() / 8;
            int64_t maxStep = int64_t(1)
                              << targetModel.getDmaBdStepBits(tileType);
            encodable =
                bytes % 4 == 0 && bytes / 4 >= 1 && bytes / 4 <= maxStep;
          }
          if (!encodable)
            iterating.reset();
        }
        // (each copy's transfer on its slot's buffer and locks)
        if (iterating) {
          auto bufAndLocks = [&](Operation *op)
              -> std::optional<
                  std::tuple<Operation *, Operation *, Operation *>> {
            auto memcpyOp = cast<air::MemcpyInterface>(op);
            auto buf =
                dmaAlloc.getBuffer(BufferId,
                                   dyn_cast<AIE::TileOp>(tile.getOperation())
                                       ? cast<AIE::TileOp>(tile.getOperation())
                                       : nullptr,
                                   memcpyOp);
            if (failed(buf))
              return std::nullopt;
            auto locks = dmaAlloc.getLockForDMA(
                memcpyOp, tile, buf.value().getOperation(),
                lockRaceConditionFix, lockRaceConditionFixV2);
            if (failed(locks))
              return std::nullopt;
            return std::make_tuple(buf.value().getOperation(),
                                   locks->first.getOperation(),
                                   locks->second.getOperation());
          };
          // (looked up in program order, as the BDs are below, and undone:
          // the lookups pair each transfer with the next free pair on the
          // other side, so these would shift the pairs the BDs get)
          auto checkpoint = dmaAlloc.checkpointLocks();
          SmallVector<std::tuple<Operation *, Operation *, Operation *>> unit;
          for (size_t i = 0; i < bd_ops.size() && iterating; i++) {
            auto a = bufAndLocks(bd_ops[i]);
            if (!a || (i >= iterating->unit && *a != unit[i % iterating->unit]))
              iterating.reset();
            else if (i < iterating->unit)
              unit.push_back(*a);
          }
          dmaAlloc.rollbackLocks(checkpoint);
        }
        if (iterating)
          bd_ops.resize(iterating->unit);
        // The block containing aie.dma_start
        Block *start_bb = new Block();
        mem.getBody().push_back(start_bb);

        // The last block containing aie.end
        end_bb = new Block();
        mem.getBody().push_back(end_bb);
        auto end_bb_builder = OpBuilder::atBlockBegin(end_bb);
        end_bb_builder.setInsertionPointToEnd(end_bb);
        AIE::EndOp::create(end_bb_builder, loc);

        // First bd in task
        Block *first_bd = new Block();
        first_bd->insertBefore(end_bb);
        Block *next_bd = nullptr;
        for (size_t i = 0; i < bd_ops.size(); i++) {
          auto memcpyOp = cast<air::MemcpyInterface>(bd_ops[i]);
          Block *bd;
          if (i == 0)
            bd = first_bd;
          else
            bd = next_bd;
          auto b = OpBuilder::atBlockEnd(bd);
          if (i == bd_ops.size() - 1) {
            if (infiniteBDLoopMode)
              AIE::NextBDOp::create(b, loc, first_bd);
            else
              AIE::NextBDOp::create(b, loc, end_bb);
          } else {
            next_bd = new Block();
            next_bd->insertBefore(end_bb);
            AIE::NextBDOp::create(b, loc, next_bd);
          }
          // ShimDMA/MemTileDMA/TileDMA getBuffer subclass APIs still take
          // AIE::TileOp; the tile parameter is unused by Shim/MemTile (which
          // derive the buffer from the memcpy op) and used only as the owner
          // tile by TileDMAAllocator. For TileDMA, `tile` here is always
          // physical (compute tiles use getPhysTileOp), so cast<TileOp> is
          // safe. Shim/MemTile may pass an LTO; the cast is unsafe in that
          // case but the body never dereferences the tile value, so the
          // cast<>'s null cast (to nullptr_t) does not blow up.
          auto bufferOp =
              dmaAlloc.getBuffer(BufferId,
                                 dyn_cast<AIE::TileOp>(tile.getOperation())
                                     ? cast<AIE::TileOp>(tile.getOperation())
                                     : nullptr,
                                 memcpyOp);
          if (failed(bufferOp)) {
            memcpyOp->emitOpError("failed to get buffer.");
            return failure();
          }
          if (auto it = phasedBufferOf.find(memcpyOp.getOperation());
              it != phasedBufferOf.end()) {
            // Waits for the previous phase to be done with its slot, or with
            // every slot (a lock-only BD for each other one first), and hands
            // it on to the next phase likewise.
            PhasedBuffer &pb = phasedBuffers[it->second];
            auto [phase, slot] =
                pb.transfers.phaseSlot.lookup(memcpyOp.getOperation());
            int64_t k = pb.transfers.numPhases;
            auto &waitOn = pb.locks[(phase + k - 1) % k];
            auto &handTo = pb.locks[phase];
            int64_t own = slot < 0 ? 0 : slot;
            SmallVector<int64_t> others;
            if (slot < 0)
              for (int64_t t = 1; t < pb.transfers.numSlots; t++)
                others.push_back(t);
            SmallVector<AIE::DMABDOp> lockOnly;
            auto lockOnlyBd = [&](AIE::LockOp lock, bool acquire) {
              OpBuilder lb(bd->getTerminator());
              auto acq = AIE::UseLockOp::create(
                  lb, loc, lock, AIE::LockAction::AcquireGreaterEqual, 1);
              if (!acquire)
                acq.setAcqEnAttr(lb.getBoolAttr(false));
              lockOnly.push_back(AIE::DMABDOp::create(lb, loc, bufferOp.value(),
                                                      /*offset=*/0, /*len=*/0));
              AIE::UseLockOp::create(lb, loc, lock, AIE::LockAction::Release,
                                     acquire ? 0 : 1);
            };
            auto nextBd = [&]() {
              auto next = cast<AIE::NextBDOp>(bd->getTerminator());
              Block *blk = new Block();
              blk->insertBefore(end_bb);
              auto nb = OpBuilder::atBlockEnd(blk);
              AIE::NextBDOp::create(nb, loc, next.getDest());
              next->setSuccessor(blk, 0);
              bd = blk;
            };
            for (int64_t t : others) {
              lockOnlyBd(waitOn[t], /*acquire=*/true);
              nextBd();
            }
            // generateDmaBd's (first, second): MM2S acquires first, S2MM
            // second
            auto pair = dir == AIE::DMAChannelDir::MM2S
                            ? std::make_pair(waitOn[own], handTo[own])
                            : std::make_pair(handTo[own], waitOn[own]);
            auto newBD = generateDmaBd<bufferOpTy>(
                loc, dir, pair, tile, targetModel, bd, memcpyOp,
                bufferOp.value(), chan, lockRaceConditionFixV2,
                /*lockCount=*/1);
            if (failed(newBD))
              return bufferOp.value()->emitOpError(
                  "failed to generate dma bd.");
            auto task =
                IntegerAttr::get(IntegerType::get(b.getContext(), 32), taskId);
            newBD.value()->setAttr("task_id", task);
            for (int64_t t : others) {
              nextBd();
              lockOnlyBd(handTo[t], /*acquire=*/false);
            }
            for (AIE::DMABDOp lockBd : lockOnly)
              lockBd->setAttr("task_id", task);
            continue;
          }
          auto locks = dmaAlloc.getLockForDMA(
              memcpyOp, tile, bufferOp.value().getOperation(),
              lockRaceConditionFix, lockRaceConditionFixV2);
          if (failed(locks))
            return memcpyOp->emitOpError("failed to get lock for dma.");
          // The other side's lock pairs this transfer holds, besides its own,
          // with the number of the other side's transfers each counts.
          SmallVector<std::pair<AIE::LockOp, AIE::LockOp>> heldPairs;
          SmallVector<int64_t> heldCounts;
          int64_t ownCount = 1;
          Operation *bufOp = bufferOp.value().getOperation();
          bool holds = holdsLocks(dir, memcpyOp.getOperation());
          if (holds) {
            for (auto &alloc : dmaAlloc.lock_allocation_list) {
              auto pair =
                  std::make_pair(std::get<3>(alloc), std::get<4>(alloc));
              if (std::get<0>(alloc) != bufOp ||
                  std::get<2>(alloc).direction == dir ||
                  llvm::is_contained(heldPairs, pair))
                continue;
              heldPairs.push_back(pair);
              heldCounts.push_back(std::max<int64_t>(
                  1, heldTransferCounts.lookup(
                         {bufOp, std::get<1>(alloc).getOperation(),
                          std::get<2>(alloc).channel})));
            }
            auto *own = llvm::find(heldPairs, locks.value());
            if (own == heldPairs.end())
              return memcpyOp->emitOpError(
                  "moves a shared buffer in one transfer, but its lock pair is "
                  "not one of the other side's");
            // A pair counting several transfers starts with that many free
            // slots.
            for (auto [pair, count] : llvm::zip(heldPairs, heldCounts))
              if (count > 1)
                pair.second.setInit(count);
            ownCount = heldCounts[own - heldPairs.begin()];
            heldCounts.erase(heldCounts.begin() + (own - heldPairs.begin()));
            heldPairs.erase(own);
          }
          // A lock-only BD: an acquire with a release of 0, or a release with
          // the acquire disabled. A buffer descriptor has one field for each.
          bool isMM2S = dir == AIE::DMAChannelDir::MM2S;
          SmallVector<AIE::DMABDOp> lockOnlyBds;
          auto emitLockOnlyBd = [&](std::pair<AIE::LockOp, AIE::LockOp> pair,
                                    int64_t count, bool acquire) {
            OpBuilder lb(bd->getTerminator());
            auto acqOp = AIE::UseLockOp::create(
                lb, loc, isMM2S ? pair.first : pair.second,
                AIE::LockAction::AcquireGreaterEqual, acquire ? count : 1);
            if (!acquire)
              acqOp.setAcqEnAttr(lb.getBoolAttr(false));
            lockOnlyBds.push_back(AIE::DMABDOp::create(
                lb, loc, bufferOp.value(), /*offset=*/0, /*len=*/0));
            AIE::UseLockOp::create(lb, loc, isMM2S ? pair.second : pair.first,
                                   AIE::LockAction::Release,
                                   acquire ? 0 : count);
          };
          // Chain a new block after `bd` and continue in it.
          auto appendBd = [&]() {
            auto next = cast<AIE::NextBDOp>(bd->getTerminator());
            Block *blk = new Block();
            blk->insertBefore(end_bb);
            auto nb = OpBuilder::atBlockEnd(blk);
            AIE::NextBDOp::create(nb, loc, next.getDest());
            next->setSuccessor(blk, 0);
            bd = blk;
          };
          for (auto [pair, count] : llvm::zip(heldPairs, heldCounts)) {
            emitLockOnlyBd(pair, count, /*acquire=*/true);
            appendBd();
          }
          std::optional<int64_t> lockCount;
          if (dmaAlloc.heldLockBuffers.contains(bufOp))
            lockCount = holds ? ownCount : 1;
          // Fills read different numbers of times each count their own reads;
          // the write lock starts at the last fill's.
          std::optional<std::pair<int64_t, int64_t>> fillCounts;
          if (dir == AIE::DMAChannelDir::S2MM && !lockCount)
            if (auto fc = air::getFillLockCounts(memcpyOp.getDstMemref())) {
              auto it = fc->prevOwn.find(memcpyOp.getOperation());
              if (it != fc->prevOwn.end()) {
                fillCounts = it->second;
                locks.value().second.setInit(
                    static_cast<int32_t>(fc->writeLockInit));
              }
            }
          auto newBD = generateDmaBd<bufferOpTy>(
              loc, dir, locks.value(), tile, targetModel, bd, memcpyOp,
              bufferOp.value(), chan, lockRaceConditionFixV2, lockCount,
              fillCounts);
          // Attribute task_id is necessary to ensure that BDs do not get shared
          // across tasks, otherwise MLIR may fold BDs and cause BD sharing
          // across tasks.
          if (failed(newBD))
            return bufferOp.value()->emitOpError("failed to generate dma bd.");
          newBD.value()->setAttr(
              "task_id",
              IntegerAttr::get(IntegerType::get(b.getContext(), 32), taskId));
          if (auto id = memcpyOp->getAttr("air.host_chain"))
            newBD.value()->setAttr("air.host_chain", id);
          if (iterating && iterating->strides[i] > 0) {
            newBD.value().setIterationAttr(AIE::BDIterationAttr::get(
                b.getContext(), iterating->size, iterating->strides[i], 0));
            // Each BD advances an address of its own: two of a unit sending
            // the same block (a core taking it into several buffers) must
            // stay two BDs, which canonicalization would otherwise fold as
            // identical blocks into one, advancing on each of their runs.
            newBD.value()->setAttr(
                "iteration_slot",
                IntegerAttr::get(IntegerType::get(b.getContext(), 32), i));
          }
          for (auto [pair, count] : llvm::zip(heldPairs, heldCounts)) {
            appendBd();
            emitLockOnlyBd(pair, count, /*acquire=*/false);
          }
          for (AIE::DMABDOp lockOnlyBd : lockOnlyBds)
            lockOnlyBd->setAttr("task_id", newBD.value()->getAttr("task_id"));

          // v2 chain-lock 2-slot ping-pong: splice a twin BD (on a second
          // buffer instance, sharing the chain locks) between the primary BD
          // and its next_bd target, giving producer-consumer overlap on the
          // shared L2 buffer.
          if constexpr (std::is_same_v<bufferOpTy, AIE::BufferOp>) {
            if (task_ops.size() == 1) {
              AIE::BufferOp primaryBuf = bufferOp.value();
              if (air::usesChainLock(primaryBuf, lockRaceConditionFixV2)) {
                auto clsOrFail =
                    dmaAlloc.getOrCreateChainLockSet(primaryBuf, tile);
                if (failed(clsOrFail))
                  return primaryBuf->emitOpError(
                      "v2 chain-lock: failed to look up chain lock set "
                      "for ping-pong twin");
                air::ChainLockSet *cls = clsOrFail.value();
                // A buffer carrying air.refeed_count is a single-buffer
                // count-free re-broadcast: the resident data is re-sent N
                // times without a refill. Allocating a 2-slot ping-pong twin
                // would deadlock, since the second (pong) slot is never filled
                // when the producer emits a single token. Keep refeed buffers
                // single-buffer.
                if (cls->pp_slots == 1 &&
                    air::getRefeedCount(primaryBuf.getOperation()) <= 1 &&
                    !singleSlot.contains(memtileSideMemref(memcpyOp))) {
                  AIE::BufferOp twin = allocateBufferOp(
                      this->BufferId, primaryBuf.getType(), tile,
                      /*attr=*/nullptr, /*x=*/-1, /*y=*/-1);
                  dmaAlloc.activateChainPingPong(*cls, twin);
                }
                if (cls->twin_buf) {
                  // Splice bd_pong between bd and its current next_bd target.
                  auto primaryNextBd = cast<AIE::NextBDOp>(bd->getTerminator());
                  Block *origTarget = primaryNextBd.getDest();
                  Block *bd_pong = new Block();
                  bd_pong->insertBefore(end_bb);
                  primaryNextBd->setSuccessor(bd_pong, 0);
                  // Emit the twin's acq/dma_bd/rel into bd_pong using the
                  // SAME lock pair (chain locks are shared across ping/pong).
                  auto pongBD = generateDmaBd<bufferOpTy>(
                      loc, dir, locks.value(), tile, targetModel, bd_pong,
                      memcpyOp, cls->twin_buf, chan, lockRaceConditionFixV2);
                  if (failed(pongBD))
                    return cls->twin_buf->emitOpError(
                        "v2 chain-lock: failed to generate ping-pong twin BD");
                  pongBD.value()->setAttr(
                      "task_id",
                      IntegerAttr::get(IntegerType::get(b.getContext(), 32),
                                       taskId));
                  auto bd_pong_builder = OpBuilder::atBlockEnd(bd_pong);
                  AIE::NextBDOp::create(bd_pong_builder, loc, origTarget);
                }
              }
            }
          }
        }

        AIE::DMAStartOp startOp = nullptr;
        if (infiniteBDLoopMode)
          rep = 0;
        if (!channel_head) {
          channel_head = start_bb;
          auto b = OpBuilder::atBlockBegin(channel_head);
          startOp =
              AIE::DMAStartOp::create(b, loc, dir, chan, rep,
                                      /*pad_value*/ 0,
                                      /*out_of_order*/ false, first_bd, end_bb);
        } else {
          auto b = OpBuilder::atBlockBegin(start_bb);
          startOp = AIE::DMAStartOp::create(
              b, loc, dir, chan, rep, /*pad_value*/ 0, /*out_of_order*/ false,
              first_bd, channel_head->getTerminator()->getSuccessor(1));
          channel_head->getTerminator()->setSuccessor(start_bb, 1);
          channel_head = start_bb;
        }
        if (hostChain) {
          // Runs of the task per dispatch: the runs per dispatch of its
          // transfers (the trip counts of the loops around each) over its
          // BDs. A transfer folded into an equivalent one's BD (the same
          // buffer and pattern) is run by that BD; the host checks it has the
          // same length (air.host_chain_aliases). With a loop of a run-time
          // trip count around them, the host computes the runs from the
          // transfers' issues (their counts): those folded into the first BD
          // (air.host_chain_runs_from), over its copies in the task.
          auto idOf = [](Operation *op) {
            return op->getAttrOfType<IntegerAttr>("air.host_chain").getInt();
          };
          // Which transfers run a run-time number of times: those whose issue
          // carries a count (AIRDmaToChannel), from the loops of their segment.
          llvm::DenseSet<int64_t> counted;
          if (auto dev = startOp->getParentOfType<AIE::DeviceOp>())
            dev.walk([&](air::ChannelIssueOp issue) {
              if (issue.getCount())
                counted.insert(issue.getIssueId());
            });
          int64_t total = 0;
          bool dynamic = false;
          llvm::DenseMap<Operation *, int64_t> runsOfBD;
          llvm::DenseMap<Operation *, SmallVector<SmallVector<Operation *>>>
              loopsOfBD;
          // (per BD: the transfers in loops of run-time trip counts, and the
          // runs of those in static loops only)
          llvm::DenseMap<Operation *, SmallVector<int64_t>> idsOfBD;
          llvm::DenseMap<Operation *, int64_t> staticRunsOfBD;
          SmallVector<int64_t> aliases;
          for (Operation *op : memcpy_ops) {
            if (ownerTask.lookup(op) != taskId)
              continue;
            int64_t runs = 1;
            bool opDynamic = false;
            SmallVector<Operation *> loops;
            for (Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
              if (isa<AIE::DeviceOp, func::FuncOp, ModuleOp>(p))
                break;
              std::optional<int64_t> trips;
              if (auto f = dyn_cast<scf::ForOp>(p))
                trips = air::getStaticScfForTripCountAsInt(f);
              else if (auto f = dyn_cast<affine::AffineForOp>(p))
                trips = air::getStaticAffineForTripCountAsInt(f);
              else
                continue;
              loops.push_back(p);
              if (trips)
                runs *= *trips;
            }
            if (counted.contains(idOf(op))) {
              opDynamic = dynamic = true;
            }
            // Its slot in the unit, by its position in the chain the unit
            // repeats; a transfer folded into an equivalent one before (not
            // in that chain), the first equivalent slot.
            Operation *bd = nullptr;
            if (const auto *it = llvm::find(hostChainFull, op);
                it != hostChainFull.end())
              bd = bd_ops[(it - hostChainFull.begin()) % bd_ops.size()];
            for (Operation *u : bd_ops)
              if (!bd && air::memcpyIMappedToEquivalentBDs(op, u))
                bd = u;
            if (!bd)
              return op->emitOpError(
                  "has a run-time size but no BD in its channel's chain");
            if (bd != op)
              aliases.append({idOf(op), idOf(bd)});
            runsOfBD[bd] += runs;
            loopsOfBD[bd].push_back(loops);
            // (copies of one transfer a pass unrolled share its issue, whose
            // count is the runs of all of them)
            if (!opDynamic)
              staticRunsOfBD[bd] += runs;
            else if (!llvm::is_contained(idsOfBD[bd], idOf(op)))
              idsOfBD[bd].push_back(idOf(op));
            total += runs;
          }
          if (dynamic) {
            // Every BD must run as often: the transfers folded into each sit
            // in loops of the same trip counts (the same loops, or the same
            // positions in loops the BDs share).
            auto key = [&](Operation *u) {
              SmallVector<SmallVector<Operation *>> k = loopsOfBD[u];
              llvm::sort(k);
              return k;
            };
            auto k0 = key(bd_ops.front());
            for (Operation *u : bd_ops)
              if (key(u) != k0)
                return u->emitOpError(
                    "is a BD of a host chain in loops with run-time trip "
                    "counts that do not run it as often as the chain's first "
                    "BD");
            startOp->setAttr("air.host_chain_runs_from",
                             DenseI64ArrayAttr::get(startOp->getContext(),
                                                    idsOfBD[bd_ops.front()]));
            startOp->setAttr(
                "air.host_chain_runs_static",
                IntegerAttr::get(IntegerType::get(startOp->getContext(), 32),
                                 staticRunsOfBD.lookup(bd_ops.front())));
            startOp->setAttr(
                "air.host_chain_runs_div",
                IntegerAttr::get(IntegerType::get(startOp->getContext(), 32),
                                 llvm::count(bd_ops, bd_ops.front())));
          } else {
            int64_t cycles = total / static_cast<int64_t>(bd_ops.size());
            for (Operation *u : bd_ops)
              if (runsOfBD.lookup(u) != cycles * llvm::count(bd_ops, u))
                return u->emitOpError("runs ")
                       << runsOfBD.lookup(u)
                       << " times per dispatch with the transfers folded into "
                          "its BD, not as often as its host chain runs ("
                       << cycles << " times)";
            startOp->setAttr(
                "air.host_chain_runs",
                IntegerAttr::get(IntegerType::get(startOp->getContext(), 32),
                                 cycles));
          }
          if (!aliases.empty())
            startOp->setAttr(
                "air.host_chain_aliases",
                DenseI64ArrayAttr::get(startOp->getContext(), aliases));
        }
        taskId++;
      }
    }
    return success();
  }

  template <typename bufferOpTy>
  FailureOr<AIE::DMABDOp> generateDmaBd(
      mlir::Location loc, AIE::DMAChannelDir dir,
      std::pair<AIE::LockOp, AIE::LockOp> locks, AIE::TileLike tile,
      const AIE::AIETargetModel &targetModel, Block *bd,
      air::MemcpyInterface memcpyOp, bufferOpTy bufferOp, int chan,
      bool lockRaceConditionFixV2 = false,
      std::optional<int64_t> lockCount = std::nullopt,
      std::optional<std::pair<int64_t, int64_t>> fillCounts = std::nullopt) {
    bool UsesSemaphoreLocks =
        targetModel.hasProperty(AIE::AIETargetModel::UsesSemaphoreLocks);
    bool isMM2S = (dir == AIE::DMAChannelDir::MM2S);

    auto b = OpBuilder::atBlockEnd(bd);
    auto acqLockOp = isMM2S ? locks.first : locks.second;
    auto relLockOp = isMM2S ? locks.second : locks.first;
    b.setInsertionPointToStart(bd);
    int64_t lockAqValue = -1;
    int64_t lockRelValue = -1;
    // 3-way shared L1: the channel put/get op carries the shared prod/cons
    // identity. The DMA participant must acquire/release N tokens against the
    // shared prod/cons pair (init=N / 0) so it drains all N writer releases
    // per cycle. N is the prod lock's init; getLockForDMA returns (cons, prod)
    // for the shared case, so N = locks.second.getInit().
    std::optional<int> sharedLockCount;
    if (memcpyOp->hasAttr("air.shared_prod_lock"))
      sharedLockCount = locks.second.getInit();
    bool useSharedL1LockCounts = sharedLockCount.has_value();
    // v2: when the chain-lock template applies for this buffer (fan-in/
    // fan-out shared L2 with per-stage signal locks), force per-BD lock
    // acq/rel counts to 1. The chain semantics rely on each writer/
    // reader holding/releasing exactly one token at a time; using the
    // legacy `getLockValuePair`-derived counts (N for the multi-side)
    // would break the chain because the multi-side BD would acquire/
    // release N tokens against the cap lock (init=#slots), reverting
    // to the legacy parallel-acquire behaviour.
    // The 3-way (compute-tile) and chain-lock (memtile) cases are mutually
    // exclusive, so a chained selection is unambiguous.
    bool useChainLockCounts =
        isa_and_nonnull<AIE::BufferOp>(bufferOp.getOperation()) &&
        air::usesChainLock(cast<AIE::BufferOp>(bufferOp.getOperation()),
                           lockRaceConditionFixV2);
    auto aie2LockVal =
        useSharedL1LockCounts
            ? std::pair<int64_t, int64_t>(*sharedLockCount, *sharedLockCount)
        : useChainLockCounts ? std::make_pair<int64_t, int64_t>(1, 1)
        : lockCount
            ? std::make_pair(*lockCount, *lockCount)
            : air::getLockValuePair(targetModel, bufferOp->getResult(0));
    if (!isMM2S) {
      lockAqValue = UsesSemaphoreLocks ? aie2LockVal.first : 0;
      lockRelValue = UsesSemaphoreLocks ? aie2LockVal.first : 1;
    } else {
      lockAqValue = UsesSemaphoreLocks ? aie2LockVal.second : 1;
      lockRelValue = UsesSemaphoreLocks ? aie2LockVal.second : 0;
    }
    // Count-free re-fed broadcast/relay: the resident buffer is re-broadcast N
    // times per fill, once per consumer row-block. On AIE2 memtile/core BDs
    // this cannot be a stride-0 repeat dim (HW unsupported) nor a repeat_count
    // BD (lock-once -> stale rebroadcast). It is realized as a count-free ring
    // (the MM2S self-loops via infiniteBDLoopMode) driven by the FILL releasing
    // the read-lock xN: the fill (S2MM) acquires the refill-lock xN (waits for
    // all N re-reads done before overwriting) and releases the read-lock xN
    // (enables N count-free MM2S re-reads). The MM2S side is unchanged (x1 per
    // fire). N = air.refeed_count, propagated onto the memtile buffer op (the
    // shared fill/drain rendezvous) by AllocL2BuffersPattern; read via the same
    // helper the lock allocator uses so init and acq/rel cannot diverge.
    if (isa_and_nonnull<AIE::BufferOp>(bufferOp.getOperation()) &&
        UsesSemaphoreLocks && !isMM2S) {
      int64_t refeedN = air::getRefeedCount(bufferOp.getOperation());
      if (refeedN > 1) {
        lockAqValue = refeedN;
        lockRelValue = refeedN;
      }
    }
    // A fill of a buffer whose fills are read different numbers of times
    // (air::getFillLockCounts): wait for the previous fill's reads, enable its
    // own.
    if (fillCounts && UsesSemaphoreLocks && !isMM2S) {
      lockAqValue = fillCounts->first;
      lockRelValue = fillCounts->second;
    }
    auto ndcpy = cast<air::MemcpyInterface>(memcpyOp);

    if (failed(isTileInbound(ndcpy, air::MemorySpace::L1)))
      return failure();

    Value memref = isTileInbound(ndcpy, air::MemorySpace::L1).value()
                       ? ndcpy.getDstMemref()
                       : ndcpy.getSrcMemref();
    bool inbound = isTileInbound(ndcpy, air::MemorySpace::L1).value();
    SmallVector<OpFoldResult> sizes =
        inbound ? ndcpy.getMixedDstSizes() : ndcpy.getMixedSrcSizes();
    SmallVector<OpFoldResult> offsets =
        inbound ? ndcpy.getMixedDstOffsets() : ndcpy.getMixedSrcOffsets();
    SmallVector<OpFoldResult> strides =
        inbound ? ndcpy.getMixedDstStrides() : ndcpy.getMixedSrcStrides();

    // Skip over repeat pattern at highest dimension; repeat pattern handled at
    // AIE::DMAStartOp.
    if (!strides.empty() && !sizes.empty() && !offsets.empty())
      if (auto const_highest_stride = getConstantIntValue(strides[0]))
        if (*const_highest_stride == 0) {
          strides.erase(strides.begin());
          sizes.erase(sizes.begin());
          offsets.erase(offsets.begin());
        }

    int64_t len = getMemcpySizesAsInt(memref, sizes);
    int64_t offset = air::get1DOffset(offsets, strides);
    // A transfer through a subview of this BD's buffer (maybe behind a
    // reshape) starts where the subview does. (The other end of a two-ended
    // copy is another BD's.)
    auto viewStart = getViewStartInBuffer(memref, bufferOp.getOperation());
    if (failed(viewStart))
      return memcpyOp->emitOpError(
          "moves a view of its buffer that a BD cannot address: it must "
          "select a contiguous run of the buffer at a static offset");
    offset += *viewStart;

    Value length =
        arith::ConstantIndexOp::create(b, memcpyOp.getLoc(), len)->getResult(0);
    AIE::UseLockOp::create(b, loc, acqLockOp,
                           UsesSemaphoreLocks
                               ? AIE::LockAction::AcquireGreaterEqual
                               : AIE::LockAction::Acquire,
                           lockAqValue);

    // Packet flow routing: tag every BD (sender AND receiver) for a packet
    // channel with its pkt_id so the AIE switchbox and the receiving DMA's
    // per-BD packet-filter can demux. Pre-fix the lookup walked
    // PacketFlowOps by source, so receiver-side BDs (whose source value is
    // a different tile from the BD's owner) found nothing; the
    // `isMM2S && pktFlowOp` guard then dropped the filter entirely on the
    // receiver side. Result: a receiver channel multiplexed by two packet
    // flows (e.g. tile_0_2 S2MM 0 fed by gamma + res1ToCons in the
    // la_lgu_ld_cascade_fused design) accepted any arriving packet into
    // whichever BD was active, corrupting data and deadlocking on the
    // rate-imbalanced flow whose ping-pong BD slot got the wrong source's
    // packets. Each receiver memcpy op already emits its own BD in the
    // channel chain, so per-pkt_id filtering happens naturally once each
    // BD carries the right filter.
    //
    // Look up the pkt_id from packetIDForChannelName directly using the
    // air.channel symbol name. Non-packet channels (no entry) get no
    // filter -- same behaviour as today for circuit flows.
    AIE::PacketInfoAttr pktInfoAttr = nullptr;
    if (auto chanIfOp = dyn_cast_if_present<air::ChannelInterface>(
            memcpyOp.getOperation())) {
      // Channels whose kernel writes the routing header itself must NOT be
      // statically stamped: a static pkt_id would prepend a second header word
      // and shift the payload.
      bool kernelWritesHeader = air::channelSourceWritesHeader(
          air::getChannelDeclarationThroughSymbol(chanIfOp));
      auto it = packetIDForChannelName.find(chanIfOp.getChanName().str());
      if (!kernelWritesHeader && it != packetIDForChannelName.end())
        pktInfoAttr =
            AIE::PacketInfoAttr::get(ndcpy->getContext(), 0, it->second);
    }

    std::vector<AIE::BDDimLayoutAttr> dims =
        air::getWrapsAndStrides(sizes, strides, ndcpy->getContext());
    auto wraps_and_strides =
        AIE::BDDimLayoutArrayAttr::get(ndcpy->getContext(), ArrayRef(dims));
    bool useDefaultDataAccessPattern =
        UsesSemaphoreLocks ? air::isDefaultDataAccessPattern(sizes, strides)
                           : true;

    // Extract padding attributes from the channel op, if present.
    AIE::BDPadLayoutArrayAttr padDims = nullptr;
    auto padBeforeAttr = ndcpy->getAttrOfType<DenseI32ArrayAttr>("pad_before");
    auto padAfterAttr = ndcpy->getAttrOfType<DenseI32ArrayAttr>("pad_after");
    if (padBeforeAttr && padAfterAttr) {
      auto padBefore = padBeforeAttr.asArrayRef();
      auto padAfter = padAfterAttr.asArrayRef();

      // If sizes/strides were canonicalized away (empty), reconstruct them
      // from the memref shape to match padding dimensionality.
      if (sizes.empty() && !padBefore.empty()) {
        auto memrefType = dyn_cast<MemRefType>(memref.getType());
        if (memrefType) {
          auto shape = memrefType.getShape();
          int64_t totalElements = std::accumulate(
              shape.begin(), shape.end(), 1LL, std::multiplies<int64_t>());
          // For 1D memref with N-D padding, interpret as N-D with matching
          // dimensions. The innermost dimension is totalElements /
          // product-of-outer-pad-dims.
          if (shape.size() == 1 && padBefore.size() > 1) {
            // Reconstruct from the original sizes that were canonicalized:
            // We know padding has N dimensions. The total elements = product of
            // data sizes. Recover sizes from padding info:
            // size_i = (padded_total_i - pad_before_i - pad_after_i)
            // But we don't have padded_total_i. Use the flat memref size and
            // padding dims to infer: just use the flat length as innermost
            // with outer dim = 1 as a fallback, or look at buffer's actual
            // allocation for shape info.
            // For now, signal that wraps/strides must accompany padding.
            // Emit a warning and use simple 1D fallback.
            sizes.push_back(arith::ConstantIndexOp::create(b, memcpyOp.getLoc(),
                                                           totalElements)
                                ->getResult(0));
            strides.push_back(
                arith::ConstantIndexOp::create(b, memcpyOp.getLoc(), 1)
                    ->getResult(0));
            // Reduce padding to 1D to match
            padBefore = padBefore.take_back(1);
            padAfter = padAfter.take_back(1);
          } else if (shape.size() == padBefore.size()) {
            // N-D memref matches padding dims. Reconstruct default
            // sizes/strides
            int64_t stride = 1;
            for (int i = shape.size() - 1; i >= 0; i--) {
              sizes.insert(sizes.begin(), arith::ConstantIndexOp::create(
                                              b, memcpyOp.getLoc(), shape[i])
                                              ->getResult(0));
              strides.insert(strides.begin(), arith::ConstantIndexOp::create(
                                                  b, memcpyOp.getLoc(), stride)
                                                  ->getResult(0));
              stride *= shape[i];
            }
          } else {
            // 1D memref with 1D padding — simple case
            sizes.push_back(arith::ConstantIndexOp::create(b, memcpyOp.getLoc(),
                                                           totalElements)
                                ->getResult(0));
            strides.push_back(
                arith::ConstantIndexOp::create(b, memcpyOp.getLoc(), 1)
                    ->getResult(0));
          }
          // Recompute wraps and strides
          dims = air::getWrapsAndStrides(sizes, strides, ndcpy->getContext());
          wraps_and_strides = AIE::BDDimLayoutArrayAttr::get(
              ndcpy->getContext(), ArrayRef(dims));
        }
      }

      // Adjust padding rank to match sizes rank.
      // The sizes may have been recomputed by getWrapsAndStrides which can
      // change dimensionality (e.g., collapsing broadcast dimensions with
      // stride=0). Truncate leading zero-pad dimensions or extend with zeros.
      // Use SmallVectors for persistent storage of adjusted padding.
      SmallVector<int32_t> adjPadBefore(padBefore.begin(), padBefore.end());
      SmallVector<int32_t> adjPadAfter(padAfter.begin(), padAfter.end());
      if (!sizes.empty() && adjPadBefore.size() != sizes.size()) {
        if (adjPadBefore.size() > sizes.size()) {
          size_t excess = adjPadBefore.size() - sizes.size();
          bool canTruncate = true;
          for (size_t i = 0; i < excess; i++) {
            if (adjPadBefore[i] != 0 || adjPadAfter[i] != 0) {
              canTruncate = false;
              break;
            }
          }
          if (canTruncate) {
            adjPadBefore.erase(adjPadBefore.begin(),
                               adjPadBefore.begin() + excess);
            adjPadAfter.erase(adjPadAfter.begin(),
                              adjPadAfter.begin() + excess);
          } else {
            // Leading padding dimensions are non-zero — this happens when
            // getWrapsAndStrides collapsed a broadcast (stride=0) dimension
            // that had padding. The hardware handles broadcast via BD repeat
            // count, and the padded broadcast count is (size + pad_after).
            // Simply drop the leading padding dimensions — the BD repeat
            // count already accounts for the total iteration count including
            // padding via the air-split-launch-for-padding pass adjusting
            // the sizes in the boundary launch variants.
            adjPadBefore.erase(adjPadBefore.begin(),
                               adjPadBefore.begin() + excess);
            adjPadAfter.erase(adjPadAfter.begin(),
                              adjPadAfter.begin() + excess);
          }
        }
        if (adjPadBefore.size() < sizes.size()) {
          size_t deficit = sizes.size() - adjPadBefore.size();
          adjPadBefore.insert(adjPadBefore.begin(), deficit, 0);
          adjPadAfter.insert(adjPadAfter.begin(), deficit, 0);
        }
      }

      SmallVector<AIE::BDPadLayoutAttr> padLayouts;
      for (size_t i = 0; i < adjPadBefore.size(); i++) {
        padLayouts.push_back(AIE::BDPadLayoutAttr::get(
            ndcpy->getContext(), static_cast<uint16_t>(adjPadBefore[i]),
            static_cast<uint16_t>(adjPadAfter[i])));
      }
      padDims = AIE::BDPadLayoutArrayAttr::get(ndcpy->getContext(),
                                               ArrayRef(padLayouts));

      // Adjust len to include padding: product of (pad_before[i] + size[i] +
      // pad_after[i]) for all dimensions.
      int64_t paddedLen = 1;
      for (size_t i = 0; i < sizes.size(); i++) {
        auto sizeVal = getConstantIntValue(sizes[i]);
        if (!sizeVal) {
          return memcpyOp->emitOpError(
              "padding requires constant sizes for DMA BD length computation");
        }
        int32_t pb = i < adjPadBefore.size() ? adjPadBefore[i] : 0;
        int32_t pa = i < adjPadAfter.size() ? adjPadAfter[i] : 0;
        paddedLen *= (*sizeVal + pb + pa);
      }
      length = arith::ConstantIndexOp::create(b, memcpyOp.getLoc(), paddedLen)
                   ->getResult(0);
    }

    bool hasPad = padDims != nullptr;
    // When padding is present, wraps/strides must be emitted (the hardware
    // uses them together with padding).
    if (hasPad)
      useDefaultDataAccessPattern = false;
    bool hasWraps =
        !wraps_and_strides.getValue().empty() && !useDefaultDataAccessPattern;

    AIE::DMABDOp aieDmaBdOp = nullptr;
    if (hasWraps && hasPad)
      aieDmaBdOp = AIE::DMABDOp::create(
          b, loc, bufferOp, offset,
          cast<arith::ConstantIndexOp>(length.getDefiningOp()).value(),
          wraps_and_strides, padDims);
    else if (hasPad)
      aieDmaBdOp = AIE::DMABDOp::create(
          b, loc, bufferOp, offset,
          cast<arith::ConstantIndexOp>(length.getDefiningOp()).value(),
          padDims);
    else if (hasWraps)
      aieDmaBdOp = AIE::DMABDOp::create(
          b, loc, bufferOp, offset,
          cast<arith::ConstantIndexOp>(length.getDefiningOp()).value(),
          wraps_and_strides);
    else
      aieDmaBdOp = AIE::DMABDOp::create(
          b, loc, bufferOp, offset,
          cast<arith::ConstantIndexOp>(length.getDefiningOp()).value());
    // A zero-length MM2S BD sends nothing, and the hardware leaves a packet
    // header on one undefined.
    if (pktInfoAttr && !(isMM2S && len == 0))
      aieDmaBdOp->setAttr("packet", pktInfoAttr);
    AIE::UseLockOp::create(b, loc, relLockOp, AIE::LockAction::Release,
                           lockRelValue);
    return aieDmaBdOp;
  }

  // Converts an air.channel.put/get operation with channel_type = "npu_cascade"
  // into aie.get/put_cascade + vector.transfer_read/write sequence.
  // The conversion flattens the entire memref into a 1-D vector to match
  // the cascade data format expected by the AIE put/get_cascade ops.
  LogicalResult ConvertCascadeChannelIfToAIE(RewriterBase &rewriter,
                                             air::ChannelInterface op) {
    // Match only if the associated channel has channel_type = "npu_cascade".
    auto chan = air::getChannelDeclarationThroughSymbol(op);
    if (!chan)
      return op->emitOpError("cannot resolve channel symbol");

    if (chan.getChannelType().str() != "npu_cascade")
      return op->emitOpError("channel_type is not npu_cascade");

    Location loc = op.getLoc();
    Value memref = op.getMemref();
    MemRefType memrefTy = cast<MemRefType>(memref.getType());

    // Create the aie.get_cascade operation
    rewriter.setInsertionPoint(op);
    if (isa<air::ChannelGetOp>(op.getOperation())) {
      // For channel.get: Read data from the cascade interface into the memref.

      // Collapse the multi-dimensional shape into a 1D vector type to represent
      // the contiguous cascade payload.
      VectorType collapsedVecTy = VectorType::get(
          {std::accumulate(memrefTy.getShape().begin(),
                           memrefTy.getShape().end(), 1, std::multiplies<>())},
          memrefTy.getElementType());

      // Create the AIE get_cascade op to fetch cascade data as a single vector.
      Value cascadeData =
          AIE::GetCascadeOp::create(rewriter, loc, collapsedVecTy);

      // Collapse the destination memref into a 1D memref to match the data
      // layout.
      memref =
          collapseInnermostNDims(rewriter, loc, memrefTy.getRank(), memref);

      // Create a constant 0 index for writing at the beginning of the memref
      Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);

      // Write the cascade vector into the memref.
      vector::TransferWriteOp::create(rewriter, loc, cascadeData, memref,
                                      ValueRange(c0),
                                      /*inBounds*/ SmallVector<bool>{true});
    } else if (isa<air::ChannelPutOp>(op.getOperation())) {
      // For channel.put: Read data from the memref and send it over the
      // cascade.

      // Collapse the source memref into a 1D memref to read out the full data.
      memref =
          collapseInnermostNDims(rewriter, loc, memrefTy.getRank(), memref);
      VectorType collapsedVecTy = VectorType::get(
          {std::accumulate(memrefTy.getShape().begin(),
                           memrefTy.getShape().end(), 1, std::multiplies<>())},
          memrefTy.getElementType());

      // Create a constant 0 index for writing at the beginning of the memref
      Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);

      // Read the entire data payload as a 1D vector.
      Value cascadeData = vector::TransferReadOp::create(
          rewriter, loc, collapsedVecTy, memref, ValueRange(c0), /*padding*/
          arith::getZeroConstant(rewriter, loc, memrefTy.getElementType()),
          /*inBounds*/ SmallVector<bool>{true});

      // Send the vector data via AIE put_cascade.
      AIE::PutCascadeOp::create(rewriter, loc, cascadeData);
    }

    // Remove the original air.channel.get op
    if (air::isAsyncOp(op)) {
      IRMapping remap;
      auto newWaitAll = air::replaceAsyncOpWithWaitAll(rewriter, remap, op);
      rewriter.replaceOp(op, newWaitAll.getAsyncToken());
    } else
      rewriter.eraseOp(op);

    return success();
  }

  FailureOr<air::ChannelInterface> TileCascadeChannelIfUsingScfFor(
      RewriterBase &rewriter, air::ChannelInterface op, unsigned cascadeWidth) {
    // Match only if the associated channel has channel_type = "npu_cascade".
    auto chan = air::getChannelDeclarationThroughSymbol(op);
    if (!chan)
      return op->emitOpError("cannot resolve channel symbol");

    if (chan.getChannelType().str() != "npu_cascade")
      return op->emitOpError("channel_type is not npu_cascade");

    Location loc = op.getLoc();
    Value memref = op.getMemref();
    MemRefType memrefTy = cast<MemRefType>(memref.getType());

    // Calculate cascade tile size based on cascade width and element size
    Type elemType = memrefTy.getElementType();
    if (!isa<IntegerType, FloatType>(elemType))
      return op->emitOpError("cascade channel requires integer or float "
                             "element type, got ")
             << elemType;
    unsigned elementWidth = elemType.getIntOrFloatBitWidth();
    if (elementWidth == 0)
      return op->emitOpError("cascade channel element type has zero bit width");
    int64_t cascadeTileSize = llvm::divideCeil(cascadeWidth, elementWidth);

    // A region of the memref goes out as one contiguous run. Replace it with
    // a 1-D slice of the flattened memref, so that what follows sees a whole
    // memref.
    if (!op.getMixedSizes().empty()) {
      if (!memref::isStaticShapeAndContiguousRowMajor(memrefTy))
        return op->emitOpError("cascade channel requires contiguous row-major "
                               "memref layout, got ")
               << memrefTy;
      auto offsets = op.getMixedOffsets();
      auto sizes = op.getMixedSizes();
      auto strides = op.getMixedStrides();
      int64_t count = 1, expected = 1;
      for (int i = sizes.size() - 1; i >= 0; i--) {
        auto size = getConstantIntValue(sizes[i]);
        auto stride = getConstantIntValue(strides[i]);
        if (!size || !stride)
          return op->emitOpError(
              "cascade channel requires constant sizes and strides");
        if (*size == 1)
          continue;
        if (*stride != expected)
          return op->emitOpError(
              "cascade channel access pattern must be one contiguous run");
        expected *= *size;
        count *= *size;
      }
      rewriter.setInsertionPoint(op);
      Value linear = arith::ConstantIndexOp::create(rewriter, loc, 0);
      for (auto [off, stride] : llvm::zip(offsets, strides)) {
        Value o = getValueOrCreateConstantIndexOp(rewriter, loc, off);
        Value st = getValueOrCreateConstantIndexOp(rewriter, loc, stride);
        linear = arith::AddIOp::create(
            rewriter, loc, linear, arith::MulIOp::create(rewriter, loc, o, st));
      }
      ReassociationIndices allDims;
      for (int64_t i = 0; i < memrefTy.getRank(); i++)
        allDims.push_back(i);
      Value flat = memref::CollapseShapeOp::create(
          rewriter, loc, memref, SmallVector<ReassociationIndices>{allDims});
      Value slice = memref::SubViewOp::create(
          rewriter, loc, flat, ArrayRef<OpFoldResult>{linear},
          ArrayRef<OpFoldResult>{rewriter.getIndexAttr(count)},
          ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)});
      int memrefOperand = cast<air::AsyncOpInterface>(op.getOperation())
                              .getAsyncDependencies()
                              .size() +
                          op.getIndices().size();
      op->setOperand(memrefOperand, slice);
      op.setMixedOffsets({});
      op.setMixedSizes({});
      op.setMixedStrides({});
      memref = slice;
      memrefTy = cast<MemRefType>(slice.getType());
    }

    // Calculate total number of elements
    int64_t totalElements = 1;
    for (int64_t dim : memrefTy.getShape()) {
      if (ShapedType::isDynamic(dim))
        return op->emitOpError("cascade channel requires static memref shape");
      totalElements *= dim;
    }

    // If total elements is less than or equal to cascade tile size, no tiling
    // needed
    if (totalElements <= cascadeTileSize)
      return op;

    // ========== FLATTEN THE MEMREF TO 1D ==========
    rewriter.setInsertionPoint(op);

    // Check for layouts that cannot be safely flattened: the memref must be
    // contiguous row-major (at any offset, e.g. one core's slab of a larger
    // buffer), apart from a 1-D slice, which needs no flattening.
    if (memrefTy.getRank() != 1 &&
        !memref::isStaticShapeAndContiguousRowMajor(memrefTy))
      return op->emitOpError("cascade channel requires contiguous row-major "
                             "memref layout, got ")
             << memrefTy;

    // Create reassociation indices to collapse all dims into one
    // e.g., for rank 3: [[0, 1, 2]]
    SmallVector<ReassociationIndices> reassociation;
    ReassociationIndices allDims;
    for (int64_t i = 0; i < memrefTy.getRank(); i++)
      allDims.push_back(i);
    reassociation.push_back(allDims);

    // Create the collapsed (1D) memref type
    MemRefType flatMemrefTy =
        memref::CollapseShapeOp::computeCollapsedType(memrefTy, reassociation);

    // Create memref.collapse_shape op
    Value flatMemref =
        memrefTy.getRank() == 1
            ? memref
            : memref::CollapseShapeOp::create(rewriter, loc, flatMemrefTy,
                                              memref, reassociation)
                  .getResult();

    // ========== UPDATE MEMREF OPERAND IN PLACE ==========
    // Find the memref operand index (after async dependencies and indices)
    // Operand layout: [async_dependencies..., indices..., src, ...]
    int memrefOperandOffset = cast<air::AsyncOpInterface>(op.getOperation())
                                  .getAsyncDependencies()
                                  .size() +
                              op.getIndices().size();
    op->setOperand(memrefOperandOffset, flatMemref);

    // ========== TILE THE NOW-1D CHANNEL OP ==========
    scf::SCFTilingOptions options;
    options.setLoopType(scf::SCFTilingOptions::LoopType::ForOp);

    // Tile the 1D memref with cascadeTileSize
    SmallVector<OpFoldResult> tileSizesOfr = {
        rewriter.getIndexAttr(cascadeTileSize)};
    options.setTileSizes(tileSizesOfr);

    if (auto put = dyn_cast_if_present<air::ChannelPutOp>(op.getOperation())) {
      FailureOr<scf::SCFTilingResult> tilingResult =
          scf::tileUsingSCF(rewriter, put, options);
      if (failed(tilingResult))
        return failure();
      return dyn_cast_if_present<air::ChannelInterface>(
          tilingResult->tiledOps.front());
    } else if (auto get =
                   dyn_cast_if_present<air::ChannelGetOp>(op.getOperation())) {
      FailureOr<scf::SCFTilingResult> tilingResult =
          scf::tileUsingSCF(rewriter, get, options);
      if (failed(tilingResult))
        return failure();
      return dyn_cast_if_present<air::ChannelInterface>(
          tilingResult->tiledOps.front());
    }
    return failure();
  }

  AIE::ShimDMAOp getShimDMAOp(AIE::TileLike tile) {
    auto users = tile->getResult(0).getUsers();
    for (auto user : users)
      if (auto shimDMAOp = dyn_cast_if_present<AIE::ShimDMAOp>(*user))
        return shimDMAOp;
    return nullptr;
  }

  AIE::MemTileDMAOp getMemTileDMAOp(AIE::TileLike tile) {
    auto users = tile->getResult(0).getUsers();
    for (auto user : users)
      if (auto memTileDMAOp = dyn_cast_if_present<AIE::MemTileDMAOp>(*user))
        return memTileDMAOp;
    return nullptr;
  }

  // Gives the callee of `call` an i32 for each !air.stream parameter. A callee
  // with a body also gets i32 entry block arguments, and whatever it passes
  // them to is retyped the same way.
  static LogicalResult retypeStreamParams(func::CallOp call) {
    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        call, call.getCalleeAttr());
    if (!callee)
      return call.emitOpError("callee not found");
    FunctionType type = callee.getFunctionType();
    if (llvm::none_of(type.getInputs(), llvm::IsaPred<air::StreamType>))
      return success();
    auto i32 = IntegerType::get(call.getContext(), 32);
    SmallVector<Type> args;
    for (Type t : type.getInputs())
      args.push_back(isa<air::StreamType>(t) ? i32 : t);
    callee.setType(
        FunctionType::get(call.getContext(), args, type.getResults()));
    if (callee.isExternal())
      return success();
    for (BlockArgument arg : callee.getArguments()) {
      if (!isa<air::StreamType>(arg.getType()))
        continue;
      arg.setType(i32);
      for (Operation *user : arg.getUsers()) {
        auto inner = dyn_cast<func::CallOp>(user);
        if (!inner)
          return user->emitOpError(
              "takes a core stream handle; only a kernel call can");
        if (failed(retypeStreamParams(inner)))
          return failure();
      }
    }
    return success();
  }

  // Replaces the core stream ends (air.channel.stream_get/put) on `core` with
  // the stream port each was given. A kernel call that took an end's handle
  // gets the port number as an i32, and the kernel is redeclared with i32 for
  // its !air.stream parameters.
  LogicalResult finishCoreStreamEnds(AIE::CoreOp core,
                                     air::CoreStreamAllocator &alloc) {
    auto tile = core.getTileOp();
    OpBuilder b(core->getContext());
    for (auto *allocs : {&alloc.get_allocs, &alloc.put_allocs})
      for (auto &a : *allocs) {
        if (!a.foundAlloc(tile))
          continue;
        for (Operation *end : a.memcpyOps) {
          b.setInsertionPoint(end);
          Value port = arith::ConstantIntOp::create(b, end->getLoc(),
                                                    a.dma_channel.channel, 32);
          for (OpOperand &use :
               llvm::make_early_inc_range(end->getResult(0).getUses())) {
            auto call = dyn_cast<func::CallOp>(use.getOwner());
            if (!call)
              return use.getOwner()->emitOpError(
                  "takes a core stream handle; only a kernel call can");
            use.set(port);
            if (failed(retypeStreamParams(call)))
              return failure();
          }
          end->erase();
        }
      }
    return success();
  }

  // Lower mmio-typed channels into runtime-sequence MMIO writes.
  //
  // For each `air.channel @c [...] {channel_type = "npu_mmio"}`:
  //   * each `air.channel.get @c` inside an `aie.core` is replaced by an
  //     erase — the destination L1 `aie.buffer` is populated by the host
  //     before the core runs, so the get is a no-op;
  //   * each `air.channel.put @c` outside the device (i.e. living in the
  //     L3/launch-side `func.func` that becomes the runtime sequence) is
  //     rewritten to `aiex.npu.blockwrite` targeting the L1 buffer's
  //     symbol with the put's source memref as the data payload.
  //
  // V1 restrictions enforced here:
  //   * the put's source must be a `memref.get_global` of a constant
  //     `memref.global`, because `aiex.npu.blockwrite` encodes the data
  //     directly in the instruction stream;
  //   * the get's destination must resolve to an `aie.buffer` (it must be
  //     an L1 allocation, already converted by air-to-aie);
  //   * non-broadcast pairs match by equal constant indices; non-constant
  //     indices and host-side puts with no matching get are hard errors.
  //   * the source `memref.global` must have no users outside the put's
  //     enclosing func (V1 limitation; see Comment 2 in PR #1568).
  LogicalResult lowerAIRMMIOChannelOps(AIE::DeviceOp device) {
    IRRewriter rewriter(device->getContext());

    // Collect all mmio channel decls reachable from this device.
    SmallVector<air::ChannelOp> mmioChannels;
    auto collectMMIO = [&](Operation *root) {
      root->walk([&](air::ChannelOp chan) {
        if (chan.getChannelType() == "npu_mmio")
          if (!llvm::is_contained(mmioChannels, chan))
            mmioChannels.push_back(chan);
      });
    };
    collectMMIO(device);
    if (auto module = device->getParentOfType<ModuleOp>())
      collectMMIO(module);

    // Helper to compare two ValueRange of indices for constant equality.
    auto constIndices = [](ValueRange v) {
      return getConstantIntValues(getAsOpFoldResult(v));
    };
    auto sameConstIndices = [&](ValueRange a, ValueRange b) {
      auto av = constIndices(a), bv = constIndices(b);
      return av && bv && *av == *bv;
    };

    // Helper: trace a memref Value back through launch/segment/herd block
    // arguments and trivial view ops to a defining `memref.get_global`.
    // The put often appears inside an `air.launch` body, where its source
    // is a kernel block-arg whose backing operand outside the launch is
    // the actual `memref.get_global`.
    auto getSourceGlobal = [](Value v) -> memref::GetGlobalOp {
      while (v) {
        if (auto gg = v.getDefiningOp<memref::GetGlobalOp>())
          return gg;
        if (Operation *def = v.getDefiningOp()) {
          if (auto cs = dyn_cast<memref::CastOp>(def)) {
            v = cs.getSource();
            continue;
          }
          return nullptr;
        }
        // No defining op — `v` is a block argument. Walk to the
        // corresponding kernel operand of the enclosing launch/segment/herd.
        auto ba = dyn_cast<BlockArgument>(v);
        if (!ba)
          return nullptr;
        Operation *parent = ba.getOwner()->getParentOp();
        Value next = nullptr;
        if (auto launch = dyn_cast_if_present<air::LaunchOp>(parent)) {
          auto args = launch.getKernelArguments();
          auto operands = launch.getKernelOperands();
          for (size_t i = 0; i < args.size(); i++)
            if (args[i] == ba) {
              next = operands[i];
              break;
            }
        } else if (auto seg = dyn_cast_if_present<air::SegmentOp>(parent)) {
          auto args = seg.getKernelArguments();
          auto operands = seg.getKernelOperands();
          for (size_t i = 0; i < args.size(); i++)
            if (args[i] == ba) {
              next = operands[i];
              break;
            }
        } else if (auto herd = dyn_cast_if_present<air::HerdOp>(parent)) {
          auto args = herd.getKernelArguments();
          auto operands = herd.getKernelOperands();
          for (size_t i = 0; i < args.size(); i++)
            if (args[i] == ba) {
              next = operands[i];
              break;
            }
        }
        if (!next)
          return nullptr;
        v = next;
      }
      return nullptr;
    };

    // Helper: trace a memref Value back through trivial view ops to its
    // defining aie.buffer, if any.
    auto getDefiningBuffer = [](Value v) -> AIE::BufferOp {
      while (v) {
        if (auto buf = v.getDefiningOp<AIE::BufferOp>())
          return buf;
        // Peel through common view-style ops that don't change the buffer
        // identity.
        Operation *def = v.getDefiningOp();
        if (!def)
          return nullptr;
        if (auto sv = dyn_cast<memref::SubViewOp>(def)) {
          v = sv.getSource();
          continue;
        }
        if (auto cs = dyn_cast<memref::CastOp>(def)) {
          v = cs.getSource();
          continue;
        }
        return nullptr;
      }
      return nullptr;
    };

    Operation *root = device->getParentOp();
    while (root && !isa<ModuleOp>(root))
      root = root->getParentOp();
    if (!root)
      root = device->getParentOp();

    for (auto chan : mmioChannels) {
      auto chanName = chan.getSymName();

      SmallVector<air::ChannelPutOp> hostPuts;
      SmallVector<air::ChannelPutOp> devicePuts;
      SmallVector<air::ChannelGetOp> deviceGets;
      SmallVector<air::ChannelGetOp> hostGets;
      // air-to-aie's pre-processing clones each L3 channel.put into the
      // device with its source rebound to an aie.external_buffer (so that
      // later flow allocation can route through shim DMA). For mmio we
      // bypass shim DMA entirely, so those device-side puts are pure
      // artifacts and must be discarded — keep only puts in the L3 control
      // func, where the original `memref.get_global` source is reachable
      // via launch / segment / herd kernel args.
      root->walk([&](air::ChannelPutOp put) {
        if (put.getChanName() != chanName)
          return;
        if (put->getParentOfType<AIE::DeviceOp>())
          devicePuts.push_back(put);
        else
          hostPuts.push_back(put);
      });
      // Gets exist in two places after air-to-aie outlining:
      //   * inside `aie.core` ops within the device (the lowered form,
      //     where the destination is an `aie.buffer` whose sym_name is
      //     what blockwrite needs to reference),
      //   * inside the original `air.herd` body in the L3 control func
      //     (kept around for AIRLoweringPass; destination is a plain
      //     `memref.alloc`, no aie.buffer to reference).
      // Both must go for mmio. Use the device-side gets for buffer lookup;
      // erase the host-side gets without any further processing.
      device.walk([&](air::ChannelGetOp get) {
        if (get.getChanName() == chanName)
          deviceGets.push_back(get);
      });
      root->walk([&](air::ChannelGetOp get) {
        if (get.getChanName() != chanName)
          return;
        if (get->getParentOfType<AIE::DeviceOp>())
          return;
        hostGets.push_back(get);
      });

      if (hostPuts.empty() && devicePuts.empty() && deviceGets.empty() &&
          hostGets.empty())
        continue;

      // mmio has no hardware broadcast. When the channel is declared with a
      // `broadcast_shape`, the lowering instead emits one blockwrite per
      // destination buffer carrying the same payload — the controller
      // writes each tile individually. This matches the shape of
      // `q_n8_w128` in MMIO_BENCHMARK.md, which proved sub-microsecond per
      // write at LLaMA-3.2-1B Q sizes.
      bool isBcast = chan.isBroadcast();

      // Non-broadcast pairs match by constant-index equality. A non-
      // constant index would silently fail every match and the put would
      // be erased below with no blockwrite emitted — reject up front.
      if (!isBcast) {
        auto rejectIfNonConst = [&](Operation *op, ValueRange indices,
                                    StringRef kind) -> LogicalResult {
          if (constIndices(indices))
            return success();
          return op->emitOpError("channel_type=\"npu_mmio\" non-broadcast ")
                 << kind << " requires compile-time constant indices";
        };
        for (auto put : hostPuts)
          if (failed(rejectIfNonConst(put, put.getIndices(), "put")))
            return failure();
        for (auto get : deviceGets)
          if (failed(rejectIfNonConst(get, get.getIndices(), "get")))
            return failure();
      }

      // For each L3-side put, find every matching get and stamp the
      // source data onto the destination L1 buffer's `initial_value`
      // attribute. Match rule:
      //   * non-broadcast: indices must be constant-equal between put/get;
      //   * broadcast: every device-side get on this channel matches every
      //     put (one put fans out to all destinations).
      //
      // The aie.buffer initial_value is loaded into the tile by
      // AIERTControl::initBuffers (XAie_DataMemBlockWrite) at device-init
      // time — before any core starts. This eliminates the host↔core
      // race that would arise from placing the data delivery in the
      // runtime sequence (where blockwrites would race CDO-started cores).
      // It also handles bf16/other float types natively, so no i32
      // repack is required.
      for (auto put : hostPuts) {
        Value src = put.getMemref();
        memref::GetGlobalOp getGlobalOp = getSourceGlobal(src);
        if (!getGlobalOp)
          return put.emitOpError(
              "channel_type=\"npu_mmio\" put requires source memref defined by "
              "memref.get_global of a constant memref.global");

        StringAttr origName = getGlobalOp.getNameAttr().getAttr();
        Operation *moduleOp = device->getParentOp();
        while (moduleOp && !isa<ModuleOp>(moduleOp))
          moduleOp = moduleOp->getParentOp();
        auto moduleGlobal = dyn_cast_if_present<memref::GlobalOp>(
            moduleOp ? SymbolTable::lookupSymbolIn(moduleOp, origName)
                     : nullptr);
        if (!moduleGlobal)
          return getGlobalOp.emitOpError(
              "channel_type=\"npu_mmio\" lowering: cannot find memref.global "
              "for the put source at module scope");

        auto initOpt = moduleGlobal.getInitialValue();
        auto initDense =
            initOpt ? dyn_cast<DenseElementsAttr>(*initOpt) : nullptr;
        if (!initDense)
          return put.emitOpError(
              "channel_type=\"npu_mmio\" source memref.global must have a "
              "DenseElementsAttr initializer");

        unsigned matchCount = 0;
        for (auto get : deviceGets) {
          if (!isBcast && !sameConstIndices(put.getIndices(), get.getIndices()))
            continue;
          AIE::BufferOp bufferOp = getDefiningBuffer(get.getMemref());
          if (!bufferOp)
            return get.emitOpError(
                "channel_type=\"npu_mmio\" get destination does not resolve to "
                "an aie.buffer (must be an L1 allocation)");

          // Element type and total element count must match between source
          // and destination so the DenseElementsAttr is valid for the
          // buffer's memref type.
          auto bufMemTy = bufferOp.getType();
          auto srcMemTy = cast<MemRefType>(getGlobalOp.getType());
          if (bufMemTy.getElementType() != srcMemTy.getElementType())
            return get.emitOpError("channel_type=\"npu_mmio\" "
                                   "source/destination element type "
                                   "mismatch (source: ")
                   << srcMemTy.getElementType()
                   << ", destination: " << bufMemTy.getElementType() << ")";
          if (bufMemTy.getNumElements() != srcMemTy.getNumElements())
            return get.emitOpError("channel_type=\"npu_mmio\" "
                                   "source/destination element count "
                                   "mismatch (source: ")
                   << srcMemTy.getNumElements()
                   << ", destination: " << bufMemTy.getNumElements() << ")";

          // Reshape the source DenseElementsAttr to match the destination
          // buffer's tensor shape (same bytes, possibly different rank).
          auto bufTensorTy = RankedTensorType::get(bufMemTy.getShape(),
                                                   bufMemTy.getElementType());
          auto reshapedInit = initDense.reshape(bufTensorTy);

          if (auto existing = bufferOp.getInitialValue())
            return bufferOp.emitOpError(
                "channel_type=\"npu_mmio\" destination aie.buffer already has "
                "an "
                "initial_value; cannot stamp two sources into one buffer");
          bufferOp.setInitialValueAttr(reshapedInit);
          ++matchCount;
        }
        if (matchCount == 0)
          return put.emitOpError(
              "channel_type=\"npu_mmio\" put has no matching "
              "device-side air.channel.get");
      }

      // Erase all mmio puts (host-side ones have been replaced with
      // blockwrite; device-side ones are pure pre-processing artifacts
      // and have no representation in the lowered IR).
      auto erasePut = [](air::ChannelPutOp put) {
        if (auto async = dyn_cast<air::AsyncOpInterface>(put.getOperation())) {
          if (async.getAsyncToken()) {
            OpBuilder b(put);
            put->replaceAllUsesWith(air::WaitAllOp::create(
                b, put.getLoc(), air::AsyncTokenType::get(put.getContext()),
                async.getAsyncDependencies()));
          }
        }
        put->erase();
      };
      for (auto put : hostPuts)
        erasePut(put);
      for (auto put : devicePuts)
        erasePut(put);
      // Erase all mmio gets — the destination L1 buffer is populated by
      // the blockwrite issued from the host before the core starts.
      auto eraseGet = [](air::ChannelGetOp get) {
        if (auto async = dyn_cast<air::AsyncOpInterface>(get.getOperation())) {
          if (async.getAsyncToken()) {
            OpBuilder b(get);
            get->replaceAllUsesWith(air::WaitAllOp::create(
                b, get.getLoc(), air::AsyncTokenType::get(get.getContext()),
                async.getAsyncDependencies()));
          }
        }
        get->erase();
      };
      for (auto get : deviceGets)
        eraseGet(get);
      for (auto get : hostGets)
        eraseGet(get);
    }
    return success();
  }

  template <typename T>
  LogicalResult lowerAIRMemcpyOp(AIE::DeviceOp device,
                                 air::ShimDMAAllocator &shimDmaAlloc,
                                 AIRToAIEConversionOptions options) {
    SmallVector<AIE::CoreOp, 32> cores;
    for (auto c : device.getOps<AIE::CoreOp>())
      cores.push_back(c);

    const auto &target_model = device.getTargetModel();
    // OpBuilder builder(device);
    IRRewriter rewriter(device->getContext());

    // Unlike shimDmaAlloc, tileDmaAlloc is local to device because it does not
    // need to export to airrt.metadata
    air::TileDMAAllocator tileDmaAlloc(device);
    air::MemTileDMAAllocator memTileDmaAlloc(device);
    air::CascadeAllocator core_cascade_alloc(device);
    air::CoreStreamAllocator core_stream_alloc(device);

    // Place memcpy ops onto DMA tiles, channels and flows
    auto r = placeDMAChannelsAndRouteFlows<T>(
        device, shimDmaAlloc, memTileDmaAlloc, tileDmaAlloc, core_cascade_alloc,
        core_stream_alloc, options);
    if (failed(r))
      return r;

    // Lock allocation and the BD programs below add locks, BDs and lock uses
    // but leave the channel ops alone until they are erased further down.
    std::optional<air::ChannelLookupCacheScope> channelLookups;
    channelLookups.emplace();

    for (AIE::CoreOp core : cores) {
      AIE::TileOp tile = core.getTileOp();

      // emit the acquire and release of the L1 buffer locks
      // lock_allocation_list lock_allocs;
      llvm::SetVector<Operation *> allocs_to_remap;

      for (auto &alloc : tileDmaAlloc.mm2s_allocs) {
        if (!alloc.foundAlloc(tile))
          continue;
        for (auto o : alloc.memcpyOps) {
          if (!o)
            continue;
          auto memcpyOpIf = dyn_cast_if_present<air::MemcpyInterface>(o);
          if (!memcpyOpIf)
            return o->emitOpError("does not have air::MemcpyInterface");
          if (failed(allocateCoreLocksPerMemcpyOp(rewriter, memcpyOpIf,
                                                  allocs_to_remap, target_model,
                                                  tileDmaAlloc, tile))) {
            return o->emitOpError("failed to allocate core locks");
          }
        }
      }
      for (auto &alloc : tileDmaAlloc.s2mm_allocs) {
        if (!alloc.foundAlloc(tile))
          continue;
        for (auto o : alloc.memcpyOps) {
          if (!o)
            continue;
          auto memcpyOpIf = dyn_cast_if_present<air::MemcpyInterface>(o);
          if (!memcpyOpIf)
            return o->emitOpError("does not have air::MemcpyInterface");
          if (failed(allocateCoreLocksPerMemcpyOp(rewriter, memcpyOpIf,
                                                  allocs_to_remap, target_model,
                                                  tileDmaAlloc, tile))) {
            return o->emitOpError("failed to allocate core locks");
          }
        }
      }

      for (auto o : allocs_to_remap) {
        Value alloc = o->getResult(0);
        for (auto u : alloc.getUsers()) {
          if (auto dealloc = dyn_cast_if_present<memref::DeallocOp>(u)) {
            dealloc.erase();
            break;
          }
        }
        if (isa<memref::AllocOp>(o))
          o->erase();
      }

      // Generate the TileDMA bd program. That is, generate the aie.mem
      // body for the tile. Above we collected per channel lists of dma
      // copy operations. We'll assume these lists are in the correct
      // execution order and generate a aie.mem program to loop over
      // each list.

      // Collect memcpy ops wrt each DMA channel from chessboard; make aie.mem
      // dmabd program
      llvm::MapVector<std::pair<AIE::DMAChannelDir, int>,
                      std::vector<Operation *>>
          tile_dma_memcpys;

      for (auto &alloc : tileDmaAlloc.mm2s_allocs) {
        if (!alloc.foundAlloc(tile))
          continue;
        std::pair<AIE::DMAChannelDir, int> mm2s_chan = {
            alloc.dma_channel.direction, alloc.dma_channel.channel};
        for (auto &o : alloc.memcpyOps) {
          tile_dma_memcpys[mm2s_chan].push_back(o);
        }
      }
      for (auto &alloc : tileDmaAlloc.s2mm_allocs) {
        if (!alloc.foundAlloc(tile))
          continue;
        std::pair<AIE::DMAChannelDir, int> s2mm_chan = {
            alloc.dma_channel.direction, alloc.dma_channel.channel};
        for (auto &o : alloc.memcpyOps) {
          tile_dma_memcpys[s2mm_chan].push_back(o);
        }
      }

      auto loc = core->getLoc();

      // make a aie.mem for the tile dma
      auto mem = tile.getMemOp();
      if (!mem && tile_dma_memcpys.size()) {
        rewriter.setInsertionPoint(core);
        mem = AIE::MemOp::create(rewriter, loc, tile);
      }

      if (failed(generateDmaBdProgram<air::TileDMAAllocator, AIE::BufferOp,
                                      AIE::MemOp>(
              rewriter, target_model, tile_dma_memcpys, tileDmaAlloc, loc, mem,
              tile))) {
        mem->emitOpError("failed to generate dma bd program.");
        return failure();
      }

      // Materialize cascade put and get allocated on cores into put_ and
      // get_cascade ops.
      for (auto *allocList : {&core_cascade_alloc.cascade_put_allocs,
                              &core_cascade_alloc.cascade_get_allocs}) {
        for (auto &alloc : *allocList) {
          if (!alloc.foundAlloc(tile))
            continue;
          for (auto o : alloc.memcpyOps) {
            if (!o)
              continue;
            auto channelOpIf = dyn_cast_if_present<air::ChannelInterface>(o);
            if (!channelOpIf)
              return o->emitOpError("does not have air::ChannelInterface");
            auto tiledChannelIf = TileCascadeChannelIfUsingScfFor(
                rewriter, channelOpIf,
                target_model.getAccumulatorCascadeSize());
            if (failed(tiledChannelIf))
              continue;
            if (failed(
                    ConvertCascadeChannelIfToAIE(rewriter, *tiledChannelIf))) {
              return o->emitOpError("failed to generate cascade program");
            }
          }
        }
      }

      if (failed(finishCoreStreamEnds(core, core_stream_alloc)))
        return failure();
    }

    // Generate L3 DMA program

    // Gather all shim tiles and memtiles used in design. Both physical
    // (AIE::TileOp) and unplaced (AIE::LogicalTileOp) entries flow through
    // here uniformly via TileLike; the downstream aie.shim_dma /
    // aie.memtile_dma ops accept any Index-typed tile operand.
    std::vector<AIE::TileLike> shimtiles;
    std::vector<AIE::TileLike> memTileTiles;
    for (auto &alloc : shimDmaAlloc.mm2s_allocs) {
      auto tile = alloc.getDmaTile();
      if (tile.isShimTile())
        push_back_if_unique<AIE::TileLike>(shimtiles, tile);
      else {
        tile->emitOpError(
            "tile is logged for shim DMA allocation, but is not shim tile.");
        return failure();
      }
    }
    // A memtile may only receive: the buffer of an output block that lies
    // past the problem bounds is filled by the cores and never sent on.
    for (auto *allocs :
         {&memTileDmaAlloc.mm2s_allocs, &memTileDmaAlloc.s2mm_allocs}) {
      for (auto &alloc : *allocs) {
        auto tile = alloc.getDmaTile();
        if (tile.isMemTile())
          push_back_if_unique<AIE::TileLike>(memTileTiles, tile);
        else {
          tile->emitOpError(
              "tile is logged for memtile DMA allocation, but is not memtile.");
          return failure();
        }
      }
    }

    // Disable generation of shim dma program if generate_shim_dma unset
    if (!options.generate_shim_dma)
      shimtiles.clear();

    for (auto tile : shimtiles) {
      // Collect memcpy ops wrt each DMA channel
      llvm::MapVector<std::pair<AIE::DMAChannelDir, int>,
                      std::vector<Operation *>>
          shim_dma_memcpys;

      for (auto &alloc : shimDmaAlloc.mm2s_allocs) {
        if (alloc.foundAlloc(tile)) {
          std::pair<AIE::DMAChannelDir, int> mm2s_chan = {
              alloc.dma_channel.direction, alloc.dma_channel.channel};
          for (auto &o : alloc.memcpyOps) {
            shim_dma_memcpys[mm2s_chan].push_back(o);
          }
        }
      }
      for (auto &alloc : shimDmaAlloc.s2mm_allocs) {
        if (alloc.foundAlloc(tile)) {
          std::pair<AIE::DMAChannelDir, int> s2mm_chan = {
              alloc.dma_channel.direction, alloc.dma_channel.channel};
          for (auto &o : alloc.memcpyOps) {
            shim_dma_memcpys[s2mm_chan].push_back(o);
          }
        }
      }

      // Generate aie.shim_dma op
      AIE::ShimDMAOp shimDMA = getShimDMAOp(tile);
      if (!shimDMA) {
        rewriter.setInsertionPoint(device.getBody()->getTerminator());
        shimDMA =
            AIE::ShimDMAOp::create(rewriter, rewriter.getUnknownLoc(),
                                   rewriter.getIndexType(), tile->getResult(0));
      }

      auto loc = rewriter.getUnknownLoc();

      // Generate DMA BD program
      if (failed(generateDmaBdProgram<air::ShimDMAAllocator,
                                      AIE::ExternalBufferOp, AIE::ShimDMAOp>(
              rewriter, target_model, shim_dma_memcpys, shimDmaAlloc, loc,
              shimDMA, tile))) {
        shimDMA->emitOpError("failed to generate dma bd program.");
        return failure();
      }
    }

    // Generate L2 DMA program

    for (auto tile : memTileTiles) {
      // Collect memcpy ops wrt each DMA channel from chessboard; make aie.mem
      // dmabd program
      llvm::MapVector<std::pair<AIE::DMAChannelDir, int>,
                      std::vector<Operation *>>
          memtile_dma_memcpys;

      for (auto &alloc : memTileDmaAlloc.mm2s_allocs) {
        if (alloc.foundAlloc(tile)) {
          std::pair<AIE::DMAChannelDir, int> mm2s_chan = {
              alloc.dma_channel.direction, alloc.dma_channel.channel};
          for (auto &o : alloc.memcpyOps) {
            memtile_dma_memcpys[mm2s_chan].push_back(o);
          }
        }
      }
      for (auto &alloc : memTileDmaAlloc.s2mm_allocs) {
        if (alloc.foundAlloc(tile)) {
          std::pair<AIE::DMAChannelDir, int> s2mm_chan = {
              alloc.dma_channel.direction, alloc.dma_channel.channel};
          for (auto &o : alloc.memcpyOps) {
            memtile_dma_memcpys[s2mm_chan].push_back(o);
          }
        }
      }

      // Generate aie.memtile_dma op
      AIE::MemTileDMAOp memTileDMA = getMemTileDMAOp(tile);
      if (!memTileDMA) {
        rewriter.setInsertionPoint(device.getBody()->getTerminator());
        memTileDMA = AIE::MemTileDMAOp::create(
            rewriter, rewriter.getUnknownLoc(), rewriter.getIndexType(),
            tile->getResult(0));
      }

      auto loc = rewriter.getUnknownLoc();

      // Generate DMA BD program
      if (failed(generateDmaBdProgram<air::MemTileDMAAllocator, AIE::BufferOp,
                                      AIE::MemTileDMAOp>(
              rewriter, target_model, memtile_dma_memcpys, memTileDmaAlloc, loc,
              memTileDMA, tile, options.use_lock_race_condition_fix,
              options.use_lock_race_condition_fix_v2))) {
        memTileDMA->emitOpError("failed to generate dma bd program.");
        return failure();
      }
    }

    channelLookups.reset();

    // Clear air::allocation_info_t allocations' memcpyOps field
    for (auto &alloc : shimDmaAlloc.mm2s_allocs)
      alloc.memcpyOps.clear();
    for (auto &alloc : shimDmaAlloc.s2mm_allocs)
      alloc.memcpyOps.clear();
    for (auto &alloc : memTileDmaAlloc.mm2s_allocs)
      alloc.memcpyOps.clear();
    for (auto &alloc : memTileDmaAlloc.s2mm_allocs)
      alloc.memcpyOps.clear();
    for (auto &alloc : tileDmaAlloc.mm2s_allocs)
      alloc.memcpyOps.clear();
    for (auto &alloc : tileDmaAlloc.s2mm_allocs)
      alloc.memcpyOps.clear();

    // Lower channel_type="npu_mmio" puts/gets into runtime-sequence blockwrites
    // before the generic erase loop below removes the underlying air ops.
    // Only meaningful for the ChannelInterface specialization; for the
    // DmaMemcpyNd specialization there are no air.channel ops to convert.
    if constexpr (std::is_same_v<T, air::ChannelInterface>) {
      if (failed(lowerAIRMMIOChannelOps(device)))
        return failure();
    }

    // erase the memcpy operations in aie.device
    std::vector<Operation *> memcpy_ops;
    device.getRegion().walk<WalkOrder::PreOrder>(
        [&](T op) { memcpy_ops.push_back(op); });
    for (auto o : memcpy_ops) {
      auto a = dyn_cast_if_present<air::AsyncOpInterface>(o);
      if (a && a.getAsyncToken()) {
        OpBuilder b(o);
        o->replaceAllUsesWith(air::WaitAllOp::create(
            b, o->getLoc(), air::AsyncTokenType::get(o->getContext()),
            a.getAsyncDependencies()));
      }
      o->erase();
    }

    return success();
  }

  void createTracePacketFlow(AIE::DeviceOp device) {
    OpBuilder builder(device);
    const auto &target_model = device.getTargetModel();

    // Collect existing TileOps
    DenseMap<AIE::TileID, AIE::TileOp> tiles;
    for (auto tile : device.getOps<AIE::TileOp>()) {
      int colIndex = tile.colIndex();
      int rowIndex = tile.rowIndex();
      tiles[{colIndex, rowIndex}] = tile;
    }

    // On AIE2 core tiles the only legal switchbox destinations for the
    // Trace source bundle are FIFO and South (see AIE2TargetModel::
    // isLegalTileConnection in mlir-aie's AIETargetModel.cpp). When the
    // South channels of a compute-tile switchbox are already saturated by
    // circuit-switched data flows (the tile's own outbound DMA flow plus
    // any passthrough from tiles above it in the same column), the
    // pathfinder can't route Trace through South, falls back to the
    // Trace<->DMA0 hardware mux, and ends up generating an
    // 'aie.packet_rules source=DMA:0' that collides with the circuit
    // 'aie.connect source=DMA:0' for the local data flow:
    //   'aie.packet_rules' op packet switched source DMA0 cannot match
    //   another connect or masterset operation
    // (regressed by mlir-aie #3139 centroid-ing the data shim onto the
    // herd column, which concentrates all data flows on a single column
    // and saturates every south channel of every compute tile in that
    // column.)
    //
    // Estimate the south-bound circuit pressure on each compute tile and
    // skip trace emission when the pressure would consume every South
    // channel. Pressure for tile (col, row) = local outbound circuit
    // flows that exit south + outbound circuit flows from tiles strictly
    // above (col, row) in the same column (since the pathfinder routes
    // them straight down through (col, row)'s switchbox).
    const int southCapacity = 4; // AIE2 compute tile: South ch 0..3
    DenseMap<int, SmallVector<int>> colToSouthRows;
    auto getTileLike = [](Value v) -> AIE::TileLike {
      return dyn_cast_or_null<AIE::TileLike>(v.getDefiningOp());
    };
    for (auto flow : device.getOps<AIE::FlowOp>()) {
      auto srcT = getTileLike(flow.getSource());
      auto dstT = getTileLike(flow.getDest());
      if (!srcT || !dstT)
        continue;
      if (!srcT.isCoreTile())
        continue;
      auto srcCol = srcT.tryGetCol(), srcRow = srcT.tryGetRow();
      auto dstCol = dstT.tryGetCol(), dstRow = dstT.tryGetRow();
      if (!srcCol || !srcRow)
        continue;
      // Same-column south-bound flow: dst col matches src col, dst row
      // strictly less than src row. If dst has unknown coords (logical
      // memtile awaiting placement), assume it lands on the same column
      // as its consumer core (the herd column) -- which is the typical
      // post-#3139 placement and the case that triggers the conflict.
      bool isSouth = false;
      if (dstCol && dstRow)
        isSouth = (*dstCol == *srcCol) && (*dstRow < *srcRow);
      else if (dstT.isMemTile())
        isSouth = true; // unplaced memtile assumed south of the herd
      if (!isSouth)
        continue;
      colToSouthRows[*srcCol].push_back(*srcRow);
    }
    auto southPressureAt = [&](int col, int row) -> int {
      int pressure = 0;
      auto it = colToSouthRows.find(col);
      if (it == colToSouthRows.end())
        return 0;
      for (int r : it->second)
        if (r >= row)
          ++pressure;
      return pressure;
    };

    std::set<std::pair<int, int>> only;
    for (StringRef spec : clTraceTiles) {
      auto [col, row] = spec.split(':');
      int c, r;
      if (col.getAsInteger(10, c) || row.getAsInteger(10, r)) {
        device.emitError("trace-tiles: expected col:row, got '") << spec << "'";
        signalPassFailure();
        return;
      }
      if (!target_model.isCoreTile(0, r)) {
        device.emitError("trace-tiles: ") << spec << " is not a core tile";
        signalPassFailure();
        return;
      }
      only.insert({c, r});
    }
    // An unrolled segment's device is merged at this column.
    int colOffset = 0;
    if (auto ux = device->getAttrOfType<IntegerAttr>("segment_unroll_x"))
      colOffset = ux.getInt() * target_model.columns();

    // Create packet flows
    for (auto srcTile : device.getOps<AIE::TileOp>()) {
      int srcColIndex = srcTile.colIndex();
      int srcRowIndex = srcTile.rowIndex();
      AIE::TileOp destTile;
      bool listed = only.count({srcColIndex + colOffset, srcRowIndex});
      if (!only.empty() && !listed)
        continue;

      if (target_model.isCoreTile(srcColIndex, srcRowIndex) ||
          target_model.isMemTile(srcColIndex, srcRowIndex)) {
        if (target_model.isCoreTile(srcColIndex, srcRowIndex) && !listed &&
            southPressureAt(srcColIndex, srcRowIndex) >= southCapacity)
          continue;
        int destColIndex = srcColIndex; // todo: allocation?
        int destRowIndex = 0;
        if (!tiles[{destColIndex, destRowIndex}]) {
          builder.setInsertionPointToStart(device.getBody());
          destTile = AIE::TileOp::create(builder, builder.getUnknownLoc(),
                                         destColIndex, destRowIndex);
          tiles[{destColIndex, destRowIndex}] = destTile;
        } else {
          destTile = tiles[{destColIndex, destRowIndex}];
        }
        int destChan = 1; // todo: allocation?

        builder.setInsertionPoint(device.getBody()->getTerminator());
        auto keep_pkt_header = builder.getBoolAttr(true);
        // Trace packets terminate at shim DMA -> draw from the shim id pool.
        // assignShimPacketID skips ids already claimed by intra-device flows
        // placed earlier in this device (latent collision: pre-redesign trace
        // could reuse an id from the device's intra-device pass).
        (void)createPacketFlowOp(
            builder, assignShimPacketID(), srcTile, AIE::WireBundle::Trace, 0,
            destTile, AIE::WireBundle::DMA, destChan, keep_pkt_header);
      }
    }
  }

  void runTestPatterns() {

    auto m = getOperation();
    auto ctx = m->getContext();

    RewritePatternSet patterns(ctx);
    std::map<AIE::BufferOp, AIE::TileLike> bufferToMemtileMap;

    auto device = AIE::symbolizeAIEDevice(clDevice);
    if (!device) {
      m.emitOpError("Invalid aie.device option");
      signalPassFailure();
      return;
    }

    // Map test pattern strings to pipeline stages
    auto mapTestPatternToPipelineStage =
        [](StringRef testPattern) -> PipelineStage {
      if (testPattern.contains("after-clone-memcpys"))
        return PipelineStage::AfterCloneMemcpys;
      if (testPattern.contains("after-lower-execute"))
        return PipelineStage::AfterLowerExecute;
      if (testPattern.contains("after-specialize-channel"))
        return PipelineStage::AfterSpecializeChannel;
      if (testPattern.contains("after-alloc-buffers"))
        return PipelineStage::AfterAllocBuffers;
      if (testPattern.contains("after-renumber-memcpy"))
        return PipelineStage::AfterRenumberMemcpy;
      if (testPattern.contains("after-lower-memcpy"))
        return PipelineStage::AfterLowerAIRMemcpy;
      if (testPattern.contains("after-trace-packet-flow"))
        return PipelineStage::AfterTracePacketFlow;
      if (testPattern.contains("after-lower-memref-copy"))
        return PipelineStage::AfterLowerMemRefCopy;
      if (testPattern.contains("to-aie-full") ||
          testPattern.contains("complete"))
        return PipelineStage::Complete;
      // Default for "to-aie-mlir": stop right after
      // createAIEModulesAndOutlineCores This matches the original behavior of
      // printing the module before running any further transformations.
      return PipelineStage::AfterCreateAIEModules;
    };

    if (clTestPatterns.find("to-aie-mlir") != std::string::npos) {
      std::vector<
          std::tuple<AIE::DeviceOp, air::HerdOp, AIRToAIEConversionOptions>>
          aie_modules;
      AIRToAIEConversionOptions options = {
          /*.col_offset = */ clColOffset,
          /*.row_offset = */ clRowOffset,
          /*.emit_while = */ clEmitWhileLoop,
          /*.emit_herd_lock = */ clEmitHerdLock,
          /*.generate_shim_dma = */ clGenerateShimDMA,
          /*.insert_trace_packet_flow = */ clInsertTracePacketFlow,
          /*.use_lock_race_condition_fix = */ clUseLockRaceConditionFix,
          /*.use_lock_race_condition_fix_v2 = */ clUseLockRaceConditionFixV2,
          /*.output_elf = */ clOutputElf,
          /*.device = */ *device,
          /*.stack_size = */ clStackSize};

      // Pre-pipeline: renumber memcpy ops at module level
      air::renumberMemcpyIfOps(&m.getRegion());

      if (failed(createAIEModulesAndOutlineCores(m, aie_modules, options))) {
        signalPassFailure();
        return;
      }

      // Determine the pipeline stage to stop at based on test pattern flags
      PipelineStage stopStage =
          mapTestPatternToPipelineStage(StringRef(clTestPatterns));

      std::set<AIE::DeviceOp> seen;
      for (auto &p : aie_modules) {
        auto d = std::get<0>(p);
        auto h = std::get<1>(p);
        auto device_options = std::get<2>(p);
        auto parentModule = d->getParentOfType<ModuleOp>();

        if (seen.find(d) != seen.end())
          continue;
        seen.insert(d);

        // Run shared pipeline with the specified breakpoint
        if (failed(runDevicePipeline(d, parentModule, h, bufferToMemtileMap,
                                     device_options, clUseObjFifo,
                                     stopStage))) {
          signalPassFailure();
          return;
        }
        clearCoreBodyLoweredMarks(d);

        // Print the module after reaching the breakpoint for debugging
        if (stopStage == PipelineStage::AfterCreateAIEModules) {
          // Legacy "to-aie-mlir" behavior: print parent module after outline
          clearCoreBodyLoweredMarks(parentModule);
          parentModule.print(llvm::outs());
          llvm::outs() << "\n";
        }
      }
    }

    if (clTestPatterns.find("lower-air-execute") != std::string::npos)
      patterns.insert<LowerAIRExecutePattern>(ctx);
    if (clTestPatterns.find("alloc-l1-buffers") != std::string::npos)
      patterns.insert<AllocL1BuffersPattern, AllocL1BuffersPattern>(ctx,
                                                                    BufferId);
    if (clTestPatterns.find("specialize-affine-if") != std::string::npos)
      patterns.insert<SpecializeAffineIfPattern>(ctx);
    if (clTestPatterns.find("specialize-scf-if") != std::string::npos)
      addScfBranchSpecialization(patterns, scf::IfOp::getOperationName());
    if (clTestPatterns.find("lower-scf-tokens") != std::string::npos)
      patterns
          .insert<LowerScfTokenPattern, LowerScfBranchTokenPattern<scf::IfOp>,
                  LowerScfBranchTokenPattern<scf::IndexSwitchOp>>(ctx);

    ShimTileAllocator shimTileAlloc(AIE::getTargetModel(*device));
    std::map<Operation *, AIE::ObjectFifoCreateOp> linksToComplete;
    if (clTestPatterns.find("lower-air-channels") != std::string::npos) {
      patterns.insert<LowerAIRChannelsPattern>(
          ctx, shimTileAlloc, bufferToMemtileMap, linksToComplete);
    }
    if (clTestPatterns.find("lower-air-ping-pong") != std::string::npos) {
      patterns.insert<LowerAIRPingPongPattern>(ctx);
    }
    std::map<std::string, std::string> chan_to_chan_map;
    if (clTestPatterns.find("specialize-channel-bundle") != std::string::npos) {
      air::DmaBdLimits limits = air::getDmaBdLimits(
          AIE::getTargetModel(*device), air::MemorySpace::L3);
      patterns.insert<SpecializeChannelBundlePattern>(ctx, chan_to_chan_map,
                                                      limits);
    }

    if (patterns.getNativePatterns().size())
      (void)applyPatternsGreedily(m, std::move(patterns));

    // Shim LTOs emitted by the test-path LowerAIRChannelsPattern are left
    // unresolved here, matching the production path. Downstream
    // `aie-place-tiles` resolves them with full objfifo connectivity.
  }

  // Lowers every herd of `module` into aie.device ops. v1 and v2 are the
  // design-wide lock race fixes; per-buffer air.chain_lock marks apply on top.
  LogicalResult lowerModule(ModuleOp module, bool v1, bool v2) {
    OpBuilder builder(module);
    builder.setInsertionPointToStart(module.getBody());
    LogicalResult result = success();

    auto loc = builder.getUnknownLoc();
    auto module_meta = airrt::ModuleMetadataOp::create(builder, loc);
    builder.createBlock(&module_meta.getSegments());
    airrt::ModuleMetadataTerminatorOp::create(builder, loc);

    // If we have multiple herds then we must emit them into different aie
    // modules to avoid resource conflicts in the AIE physical dialect.
    std::vector<
        std::tuple<AIE::DeviceOp, air::HerdOp, AIRToAIEConversionOptions>>
        aie_devices;

    std::map<AIE::BufferOp, AIE::TileLike> bufferToMemtileMap;
    auto device = AIE::symbolizeAIEDevice(clDevice);
    if (!device) {
      module.emitOpError("Invalid aie.device option");
      return failure();
    }
    air::renumberMemcpyIfOps(&module.getRegion());
    AIRToAIEConversionOptions options = {
        /* .col_offset = */ clColOffset,
        /* .row_offset = */ clRowOffset,
        /* .emit_while = */ clEmitWhileLoop,
        /* .emit_herd_lock = */ clEmitHerdLock,
        /* .generate_shim_dma = */ clGenerateShimDMA,
        /* .insert_trace_packet_flow = */ clInsertTracePacketFlow,
        /* .use_lock_race_condition_fix = */ v1,
        /* .use_lock_race_condition_fix_v2 = */ v2,
        /* .output_elf = */ clOutputElf,
        /* .device = */ *device,
        /* .stack_size = */ clStackSize};
    if (failed(createAIEModulesAndOutlineCores(module, aie_devices, options))) {
      return failure();
    }
    module.walk([](func::FuncOp f) { f->removeAttr("air.cloned_callee"); });

    std::set<AIE::DeviceOp> seen;
    DenseSet<func::FuncOp> shimUnrolledFuncs;
    for (auto &p : aie_devices) {
      auto device = std::get<0>(p);
      air::HerdOp h = std::get<1>(p);
      auto device_options = std::get<2>(p);
      auto ctx = device->getContext();

      if (seen.find(device) != seen.end())
        continue;
      seen.insert(device);

      // Reset per-device packet-flow tracking for segment unroll. Each
      // isolated device assigns its own pkt_ids; shim ids are drawn from a
      // global counter (nextGlobalShimPacketID) for cross-device uniqueness.
      packetIDForChannelName.clear();
      claimedPacketIDs.clear();

      // The shim tile allocation is not unified for dma and channel lowering
      // so we disallow a mix of dma and channel ops.
      bool hasDma = false;
      bool hasChan = false;
      device.walk([&](Operation *o) {
        hasDma |= isa<air::DmaMemcpyNdOp>(o);
        hasChan |= isa<air::ChannelInterface>(o);
      });
      if (hasDma && hasChan) {
        device.emitOpError(
            ": lowering of segments containing both dma copies and "
            "channels is not supported");
        return failure();
      }

      air::ShimDMAAllocator shimDmaAlloc(device);
      std::map<int, int> chan_renumber_reverse_map;
      ShimTileAllocator shimTileAlloc(device.getTargetModel());
      std::map<std::string, std::string> chan_to_chan_map;

      // The segments of this device: `bodies` are the distinct ones, whose
      // herds and memtile DMAs it holds; `segs` are all of them, one per
      // launch that drives it.
      SmallVector<air::SegmentOp, 4> bodies, segs;
      for (auto &q : aie_devices)
        if (std::get<0>(q) == device)
          if (auto s = std::get<1>(q)->getParentOfType<air::SegmentOp>())
            if (!llvm::is_contained(bodies, s))
              bodies.push_back(s);
      if (!device->hasAttr("segment_unroll_x"))
        module.walk([&](air::SegmentOp s) {
          if (auto n = s->getAttrOfType<StringAttr>(
                  SymbolTable::getSymbolAttrName()))
            if (n.getValue() == device.getSymName())
              segs.push_back(s);
        });
      if (segs.empty())
        segs = bodies;
      SmallVector<Operation *, 4> roots(segs.begin(), segs.end());
      if (roots.empty())
        roots.push_back(h);
      SmallVector<air::LaunchOp, 4> targetLaunches;
      SmallVector<func::FuncOp, 4> deviceFuncs;
      for (Operation *o : roots) {
        if (auto l = o->getParentOfType<air::LaunchOp>())
          if (!llvm::is_contained(targetLaunches, l))
            targetLaunches.push_back(l);
        if (auto f = o->getParentOfType<func::FuncOp>())
          if (!llvm::is_contained(deviceFuncs, f))
            deviceFuncs.push_back(f);
      }

      if (clUseObjFifo) {
        cloneL2AndL3MemcpysToDeviceOp(
            builder, device, module, /*clone_l2*/ true, /*clone_l3*/ false,
            /*use_lock_race_cond_fix*/
            device_options.use_lock_race_condition_fix, targetLaunches, bodies);
        specializeHerdAffineIf(device);
        lowerAirExecuteAndScfTokens(device);
        if (failed(specializeChannelBundle(device, chan_to_chan_map)))
          return failure();
        // Only remove orphaned channels when segment unroll is active
        if (device->hasAttr("segment_unroll_x") ||
            device->hasAttr("segment_unroll_y"))
          removeOrphanedChannels(device);
        unifyIndexSwitchArmBuffers(device);
        air::renumberMemcpyIfOps(&device.getRegion());
        LowerAIRPingPong(device);
        allocL2Buffers(device, bufferToMemtileMap, BufferId);
        if (failed(
                lowerAIRChannels(device, shimTileAlloc, bufferToMemtileMap))) {
          return failure();
        }
        allocL1Buffers(device, BufferId);
      } else {
        cloneL2AndL3MemcpysToDeviceOp(
            builder, device, module, /*clone_l2*/ true, /*clone_l3*/ true,
            /*use_lock_race_cond_fix*/
            device_options.use_lock_race_condition_fix, targetLaunches, bodies);
        specializeHerdAffineIf(device);
        lowerAirExecuteAndScfTokens(device);
        if (failed(specializeChannelBundle(device, chan_to_chan_map)))
          return failure();
        // Only remove orphaned channels when segment unroll is active
        if (device->hasAttr("segment_unroll_x") ||
            device->hasAttr("segment_unroll_y"))
          removeOrphanedChannels(device);
        unifyIndexSwitchArmBuffers(device);
        specializeL2MemrefsIntoMemtiles(device);
        allocL1Buffers(device, BufferId);
        allocL2Buffers(device, bufferToMemtileMap, BufferId);
        air::renumberMemcpyIfOps(&device.getRegion(),
                                 chan_renumber_reverse_map);
        if (failed(lowerAIRMemcpyOp<air::ChannelInterface>(device, shimDmaAlloc,
                                                           device_options))) {
          return failure();
        }
      }

      if (failed(lowerAIRMemcpyOp<air::DmaMemcpyNdOp>(device, shimDmaAlloc,
                                                      device_options))) {
        return failure();
      }

      if (device_options.insert_trace_packet_flow)
        createTracePacketFlow(device);

      // Lower L1-to-L1 memref.copy to loops before removing remaining copies.
      // AIE cores don't have native memcpy, so L1-to-L1 copies must be
      // converted to explicit load/store loops via linalg.copy.
      lowerMemRefCopyToLoops(device);

      SmallVector<air::HerdOp, 4> herds;
      std::set<int64_t> dma_ids;
      if (bodies.empty())
        herds.push_back(h);
      for (auto b : bodies)
        b.walk([&](air::HerdOp h) { herds.push_back(h); });

      auto segment_name =
          device->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName())
              .getValue();
      auto segment_meta = getOrCreateSegmentMetadata(module_meta, segment_name);
      for (auto herd : herds) {
        auto herd_meta = createHerdMetadata(segment_meta, herd);

        std::vector<Attribute> dma_allocations;

        // AIE1 dma metadata format
        getDmaAllocationMetadata(builder, ctx, herd, shimDmaAlloc.s2mm_allocs,
                                 AIE::DMAChannelDir::S2MM,
                                 chan_renumber_reverse_map, dma_allocations);
        getDmaAllocationMetadata(builder, ctx, herd, shimDmaAlloc.mm2s_allocs,
                                 AIE::DMAChannelDir::MM2S,
                                 chan_renumber_reverse_map, dma_allocations);

        herd_meta->setAttr("dma_allocations",
                           ArrayAttr::get(ctx, dma_allocations));
      }
      if (!bodies.empty()) {
        std::vector<Attribute> dma_allocations;

        // AIE1 memtile dma metadata format
        for (auto b : bodies)
          getDmaAllocationMetadata(builder, ctx, b, shimDmaAlloc.mm2s_allocs,
                                   AIE::DMAChannelDir::MM2S,
                                   chan_renumber_reverse_map, dma_allocations);

        auto segment_name =
            device->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName())
                .getValue();
        auto segment_meta =
            getOrCreateSegmentMetadata(module_meta, segment_name);
        segment_meta->setAttr("dma_allocations",
                              ArrayAttr::get(ctx, dma_allocations));
      }

      // The shim DMA metadata and shim_dma_allocation emission below is the
      // path every NPU takes without the objectfifo lowering: the AIE2 family
      // (npu1, npu2) and AIE4 (npu3), whose target model is not an AIE2 one.
      const auto &deviceTm = device.getTargetModel();
      bool isShimDmaAllocFamily = isa<AIE::AIE2TargetModel>(deviceTm) ||
                                  isa<AIE::AIE4TargetModel>(deviceTm);
      if (isShimDmaAllocFamily && !clUseObjFifo) {
        bool isSegmentUnrolled = device->hasAttr("segment_unroll_x") ||
                                 device->hasAttr("segment_unroll_y");
        // Process shim DMA metadata per-device. For segment-unrolled designs,
        // each device processes its own allocations independently. Shim-side
        // ops belonging to other devices are silently skipped (skipUnlinked).
        // Unroll scf.parallel loops around shim-side channel ops (at func
        // level) so each tile gets a discrete channel put/get. This is needed
        // when air-dma-to-channel wraps channel ops in scf.parallel; without
        // unrolling, all tiles share one channel op and get the same packet ID.
        // Guard with shimUnrolledFuncs to avoid redundant rewrites when
        // multiple devices share the same parent func.
        for (auto func : deviceFuncs) {
          if (shimUnrolledFuncs.contains(func))
            continue;
          shimUnrolledFuncs.insert(func);
          RewritePatternSet shimUnrollPatterns(ctx);
          air::populateAIRunrollAIRChannelPutGetInScfParallelPatterns(
              shimUnrollPatterns);
          if (failed(
                  applyPatternsGreedily(func, std::move(shimUnrollPatterns)))) {
            func->emitOpError(
                "failed to unroll scf.parallel around shim channel ops");
            return failure();
          }
        }

        std::vector<air::MemcpyInterface> shimMemcpyIfOps;
        for (auto func : deviceFuncs) {
          func.walk([&](air::ChannelInterface o) {
            auto parentLaunch = o->getParentOfType<air::LaunchOp>();
            if (parentLaunch &&
                !llvm::is_contained(targetLaunches, parentLaunch))
              return;
            auto memrefTy =
                dyn_cast_if_present<BaseMemRefType>(o.getMemref().getType());
            if (memrefTy && air::isL3(memrefTy))
              shimMemcpyIfOps.push_back(
                  dyn_cast_if_present<air::MemcpyInterface>(o.getOperation()));
          });
          func.walk([&](air::DmaMemcpyNdOp o) {
            auto parentLaunch = o->getParentOfType<air::LaunchOp>();
            if (parentLaunch &&
                !llvm::is_contained(targetLaunches, parentLaunch))
              return;
            auto srcMemrefTy =
                dyn_cast_if_present<BaseMemRefType>(o.getSrcMemref().getType());
            if (srcMemrefTy && air::isL3(srcMemrefTy))
              shimMemcpyIfOps.push_back(o);
            auto dstMemrefTy =
                dyn_cast_if_present<BaseMemRefType>(o.getDstMemref().getType());
            if (dstMemrefTy && air::isL3(dstMemrefTy))
              shimMemcpyIfOps.push_back(o);
          });
        }
        builder.setInsertionPoint(device.getBody()->getTerminator());
        // Adds shim allocations and packet attributes, no channel ops.
        air::ChannelLookupCacheScope channelLookups;
        if (failed(createShimDMAAllocationOps(builder, ctx, shimMemcpyIfOps,
                                              shimDmaAlloc,
                                              chan_renumber_reverse_map,
                                              /*skipUnlinked=*/
                                              isSegmentUnrolled))) {
          return failure();
        }
        if (failed(
                lowerDeviceIssuedPuts(device, shimMemcpyIfOps, targetLaunches)))
          return failure();
      }

      else if (clUseObjFifo) {
        // ObjectFifo metadata linkage, for every func that drives the device
        SmallVector<func::FuncOp, 4> funcs(deviceFuncs.begin(),
                                           deviceFuncs.end());
        if (funcs.empty())
          funcs.push_back(h->getParentOfType<func::FuncOp>());

        std::vector<air::ChannelInterface> channel_ops;
        for (auto f : funcs)
          f.walk([&](air::ChannelInterface o) {
            if (!o->getParentOfType<air::HerdOp>())
              channel_ops.push_back(o);
          });
        for (auto &n : shimTileAlloc.chan_names)
          labelAIRDmaOpsWithMetadataObjFifo(channel_ops, n, chan_to_chan_map);
      }

      RewritePatternSet patterns(ctx);
      air::WaitAllOp::getCanonicalizationPatterns(patterns, ctx);
      (void)applyPatternsGreedily(device, std::move(patterns));

      // Remove ops via rewrite patterns.
      RewritePatternSet removepatterns(ctx);
      removepatterns.add<OpRemovalPattern<memref::DeallocOp>,
                         OpRemovalPattern<air::WaitAllOp>,
                         OpRemovalPattern<memref::CopyOp>,
                         OpRemovalPattern<memref::AssumeAlignmentOp>>(ctx);
      ConversionTarget target(*ctx);
      target.addIllegalOp<memref::DeallocOp, air::WaitAllOp, memref::CopyOp,
                          memref::AssumeAlignmentOp>();
      if (failed(applyPartialConversion(device, target,
                                        std::move(removepatterns))))
        result = failure();

      // Clean up dead memref.get_global/memref.global left by outlineAIECores
      // after DMA/channel lowering consumed their users.
      removeDeadGlobalOps(device);
    }

    // A function cloned into the devices keeps only a declaration in the
    // module once every use of it is in a herd: the later func.func passes
    // would otherwise compile its body as host code. Erasing one body can
    // remove the last host use of another, so repeat until nothing changes.
    {
      llvm::StringSet<> inDevice;
      module.walk([&](AIE::DeviceOp dev) {
        for (auto fn : dev.getOps<func::FuncOp>())
          inDevice.insert(fn.getSymName());
      });
      bool changed = true;
      while (changed) {
        changed = false;
        for (auto fn : module.getOps<func::FuncOp>()) {
          if (fn.isExternal() || !inDevice.contains(fn.getSymName()))
            continue;
          std::optional<SymbolTable::UseRange> uses =
              SymbolTable::getSymbolUses(fn, module);
          if (!uses || llvm::any_of(*uses, [](const SymbolTable::SymbolUse &u) {
                return !u.getUser()->getParentOfType<air::HerdOp>() &&
                       !u.getUser()->getParentOfType<AIE::DeviceOp>();
              }))
            continue;
          for (Block &b : fn.getBody())
            b.dropAllDefinedValueUses();
          fn.getBody().dropAllReferences();
          fn.eraseBody();
          fn.setPrivate();
          changed = true;
        }
      }
    }

    rebalanceMemtileBdPools(module);
    return result;
  }

  // A memtile's DMA channels draw their BDs from pools by channel index (on
  // AIE2, even channels from one and odd from the other), and channels are
  // allocated lowest index first, so one pool can overflow while the other has
  // room: a buffer refilled with a BD per fill on channel 0 next to MM2S 0 and
  // MM2S 2. Moves channels of a full pool to free indices of the same
  // direction in a pool that takes their BDs, renaming the channel in its
  // dma_start and in every flow on it. A memtile that already fits, or that
  // something other than its DMA, buffers, locks and flows names, is left as
  // it is; so is a channel fed from a shim, whose South port reaches only some
  // channels.
  static void rebalanceMemtileBdPools(ModuleOp module) {
    module.walk([&](AIE::MemTileDMAOp dma) {
      auto tile =
          dyn_cast_if_present<AIE::TileLike>(dma.getTile().getDefiningOp());
      if (!tile)
        return;
      const AIE::AIETargetModel &tm =
          dma->getParentOfType<AIE::DeviceOp>().getTargetModel();
      // As in findBdPoolOverflows: every memtile has the same BD layout, so a
      // tile not placed yet uses any memtile's coordinates.
      std::optional<int> col = tile.tryGetCol(), row = tile.tryGetRow();
      for (int c = 0; c < tm.columns() && !(col && row); c++)
        for (int r = 0; r < tm.rows() && !(col && row); r++)
          if (tm.isMemTile(c, r)) {
            col = c;
            row = r;
          }
      if (!col || !row)
        return;
      SmallVector<AIE::FlowOp> flows;
      SmallVector<Operation *> packetEnds;
      for (Operation *user : dma.getTile().getUsers()) {
        if (isa<AIE::MemTileDMAOp, AIE::BufferOp, AIE::LockOp>(user))
          continue;
        // (a host chain's template: counted below, on its own channel)
        if (isa<AIEX::DMAConfigureTaskOp>(user) &&
            user->hasAttr("air.host_chain"))
          continue;
        if (auto flow = dyn_cast<AIE::FlowOp>(user)) {
          flows.push_back(flow);
          continue;
        }
        if (isa<AIE::PacketSourceOp, AIE::PacketDestOp>(user)) {
          packetEnds.push_back(user);
          continue;
        }
        return;
      }

      auto bdCount = [](AIE::DMAStartOp start) {
        unsigned n = 0;
        llvm::SmallPtrSet<Block *, 8> visited;
        for (Block *b = start.getDest(); b && visited.insert(b).second;) {
          n += llvm::range_size(b->getOps<AIE::DMABDOp>());
          auto next = dyn_cast<AIE::NextBDOp>(b->getTerminator());
          b = next ? next.getDest() : nullptr;
        }
        return n;
      };
      auto poolOf = [&](int channel, AIE::DMAChannelDir dir) {
        return tm.getBdPoolId(*col, *row, channel, dir);
      };
      SmallVector<AIE::DMAStartOp> starts;
      std::map<uint32_t, unsigned> used;
      std::set<std::pair<AIE::DMAChannelDir, int>> taken;
      // A channel started more than once moves with all its starts or not at
      // all; it stays.
      std::map<std::pair<AIE::DMAChannelDir, int>, int> startsOn;
      dma.walk([&](AIE::DMAStartOp start) {
        startsOn[{start.getChannelDir(), start.getChannelIndex()}]++;
      });
      dma.walk([&](AIE::DMAStartOp start) {
        starts.push_back(start);
        used[poolOf(start.getChannelIndex(), start.getChannelDir())] +=
            bdCount(start);
        taken.insert({start.getChannelDir(), start.getChannelIndex()});
      });
      // A host chain's template (moveHostChainsToTemplates) is the channel's
      // BD program: its BDs draw from the channel's pool, and it stays.
      dma->getParentOfType<AIE::DeviceOp>().walk(
          [&](AIEX::DMAConfigureTaskOp task) {
            if (!task->hasAttr("air.host_chain") ||
                task.getTile() != dma.getTile())
              return;
            unsigned n = 0;
            task.walk([&](AIE::DMABDOp) { n++; });
            used[poolOf(task.getChannel(), task.getDirection())] += n;
            taken.insert({task.getDirection(), task.getChannel()});
          });
      // A flow on an index nothing starts still holds that port.
      for (AIE::FlowOp flow : flows) {
        if (flow.getSource() == dma.getTile() &&
            flow.getSourceBundle() == AIE::WireBundle::DMA)
          taken.insert({AIE::DMAChannelDir::MM2S, flow.getSourceChannel()});
        if (flow.getDest() == dma.getTile() &&
            flow.getDestBundle() == AIE::WireBundle::DMA)
          taken.insert({AIE::DMAChannelDir::S2MM, flow.getDestChannel()});
      }
      auto capacity = [&](uint32_t pool) {
        return tm.getNumBDsInPool(*col, *row, pool);
      };
      auto fedFromShim = [&](AIE::DMAStartOp start) {
        if (start.getChannelDir() != AIE::DMAChannelDir::S2MM)
          return false;
        return llvm::any_of(flows, [&](AIE::FlowOp flow) {
          auto src = dyn_cast_if_present<AIE::TileLike>(
              flow.getSource().getDefiningOp());
          return flow.getDest() == dma.getTile() &&
                 flow.getDestChannel() == start.getChannelIndex() &&
                 (!src || src.isShimTile());
        });
      };
      // MM2S channels feed the switchbox (its DMA destinations), S2MM channels
      // are fed by it.
      int channels[2] = {
          int(tile.getNumDestConnections(AIE::WireBundle::DMA)),
          int(tile.getNumSourceConnections(AIE::WireBundle::DMA))};
      for (bool moved = true; moved;) {
        moved = false;
        for (auto &entry : used) {
          // Named copies: a lambda below captures them.
          uint32_t pool = entry.first;
          unsigned &n = entry.second;
          if (n <= capacity(pool))
            continue;
          // The smallest channel that empties the pool enough, else the
          // largest one that fits somewhere.
          SmallVector<AIE::DMAStartOp> cands;
          for (AIE::DMAStartOp s : starts)
            if (poolOf(s.getChannelIndex(), s.getChannelDir()) == pool &&
                !fedFromShim(s) && packetEnds.empty() &&
                startsOn[{s.getChannelDir(), s.getChannelIndex()}] == 1)
              cands.push_back(s);
          llvm::stable_sort(cands, [&](AIE::DMAStartOp a, AIE::DMAStartOp b) {
            return bdCount(a) < bdCount(b);
          });
          unsigned over = n - capacity(pool);
          AIE::DMAStartOp pick;
          int to = -1;
          auto target = [&](AIE::DMAStartOp s) {
            AIE::DMAChannelDir dir = s.getChannelDir();
            int limit = channels[dir == AIE::DMAChannelDir::MM2S ? 0 : 1];
            for (int c = 0; c < limit; c++) {
              uint32_t p = poolOf(c, dir);
              if (p != pool && !taken.count({dir, c}) &&
                  used[p] + bdCount(s) <= capacity(p))
                return c;
            }
            return -1;
          };
          for (AIE::DMAStartOp s : cands)
            if (bdCount(s) >= over && (to = target(s)) >= 0) {
              pick = s;
              break;
            }
          for (auto it = cands.rbegin(); !pick && it != cands.rend(); ++it)
            if ((to = target(*it)) >= 0)
              pick = *it;
          if (!pick)
            continue;
          AIE::DMAChannelDir dir = pick.getChannelDir();
          int from = pick.getChannelIndex();
          unsigned bds = bdCount(pick);
          for (AIE::FlowOp flow : flows) {
            if (dir == AIE::DMAChannelDir::MM2S &&
                flow.getSource() == dma.getTile() &&
                flow.getSourceBundle() == AIE::WireBundle::DMA &&
                flow.getSourceChannel() == from)
              flow.setSourceChannel(to);
            if (dir == AIE::DMAChannelDir::S2MM &&
                flow.getDest() == dma.getTile() &&
                flow.getDestBundle() == AIE::WireBundle::DMA &&
                flow.getDestChannel() == from)
              flow.setDestChannel(to);
          }
          pick.setChannelAttr(
              IntegerAttr::get(IntegerType::get(pick.getContext(), 32), to));
          taken.erase({dir, from});
          taken.insert({dir, to});
          n -= bds;
          used[poolOf(to, dir)] += bds;
          moved = true;
          break;
        }
      }
    });
  }

  // A memtile BD pool that use-lock-race-condition-fix pushed past its size.
  // dummyBds counts, per air.l2_buffer_id, the lock-only BDs that fix added to
  // the pool.
  struct BdPoolOverflow {
    unsigned used = 0;
    unsigned capacity = 0;
    llvm::MapVector<int64_t, unsigned> dummyBds;
  };

  static SmallVector<BdPoolOverflow> findBdPoolOverflows(ModuleOp module) {
    SmallVector<BdPoolOverflow> overflows;
    module.walk([&](AIE::MemTileDMAOp dma) {
      const AIE::AIETargetModel &tm =
          dma->getParentOfType<AIE::DeviceOp>().getTargetModel();
      // Every memtile of a device has the same BD layout, so a tile that is
      // not placed yet can use any memtile's coordinates.
      std::optional<int> col, row;
      if (auto tile = dyn_cast_if_present<AIE::TileLike>(
              dma.getTile().getDefiningOp())) {
        col = tile.tryGetCol();
        row = tile.tryGetRow();
      }
      for (int c = 0; c < tm.columns() && !(col && row); c++)
        for (int r = 0; r < tm.rows() && !(col && row); r++)
          if (tm.isMemTile(c, r)) {
            col = c;
            row = r;
          }
      if (!col || !row)
        return;

      // Channels in one BD pool draw from it together. Pools are told apart
      // by the id the target model gives them, not by the BD ids they reach,
      // since BD numbering may restart per pool.
      std::map<uint32_t, BdPoolOverflow> pools;
      dma.walk([&](AIE::DMAStartOp start) {
        uint32_t poolId = tm.getBdPoolId(*col, *row, start.getChannelIndex(),
                                         start.getChannelDir());
        BdPoolOverflow &use = pools[poolId];
        use.capacity = tm.getNumBDsInPool(*col, *row, poolId);
        llvm::SmallPtrSet<Block *, 8> visited;
        for (Block *b = start.getDest(); b && visited.insert(b).second;) {
          for (auto bd : b->getOps<AIE::DMABDOp>()) {
            use.used++;
            if (bd.getConstantLen() != 0)
              continue;
            Operation *buf = bd.getBuffer().getDefiningOp();
            if (auto id = buf ? buf->getAttrOfType<IntegerAttr>(
                                    air::attrs::L2BufferId)
                              : nullptr)
              use.dummyBds[id.getInt()]++;
          }
          auto next = dyn_cast<AIE::NextBDOp>(b->getTerminator());
          b = next ? next.getDest() : nullptr;
        }
      });
      for (auto &entry : pools)
        if (entry.second.used > entry.second.capacity &&
            !entry.second.dummyBds.empty())
          overflows.push_back(std::move(entry.second));
    });
    return overflows;
  }

  // The air.l2_buffer_id of each buffer lowered with per-transfer locks whose
  // BDs acquire a lock none of them releases, or release one none of them
  // acquires. Dummy ops added before segment unrolling can outlive transfers
  // that unrolling removes, leaving a lock pair no BD services.
  static SmallVector<int64_t> findUnpairedLockBuffers(ModuleOp module) {
    llvm::MapVector<int64_t, llvm::SmallPtrSet<Operation *, 8>> acquired,
        released;
    llvm::DenseSet<int64_t> perTransfer;
    module.walk([&](AIE::MemTileDMAOp dma) {
      dma.walk([&](AIE::DMABDOp bd) {
        Operation *buf = bd.getBuffer().getDefiningOp();
        auto id = buf ? buf->getAttrOfType<IntegerAttr>(air::attrs::L2BufferId)
                      : nullptr;
        if (!id)
          return;
        if (bd.getConstantLen() == 0)
          perTransfer.insert(id.getInt());
        for (auto useLock : bd->getBlock()->getOps<AIE::UseLockOp>()) {
          auto value = useLock.getConstantValue();
          if (failed(value) || *value == 0)
            continue;
          Operation *lock = useLock.getLock().getDefiningOp();
          if (useLock.release())
            released[id.getInt()].insert(lock);
          else if (useLock.getAcqEn())
            acquired[id.getInt()].insert(lock);
        }
      });
    });
    SmallVector<int64_t> unpaired;
    for (int64_t id : perTransfer) {
      auto &acq = acquired[id];
      auto &rel = released[id];
      if (!llvm::set_is_subset(acq, rel) || !llvm::set_is_subset(rel, acq))
        unpaired.push_back(id);
    }
    llvm::sort(unpaired);
    return unpaired;
  }

  // The memref Value the memcpys of `alloc` name.
  static Value l2MemrefOf(memref::AllocOp alloc) {
    if (auto exec = dyn_cast_if_present<air::ExecuteOp>(alloc->getParentOp()))
      return exec->getResult(1);
    return alloc.getMemref();
  }

  // Why `alloc` cannot take the chain-lock template; empty if it can. The
  // same shape test as air::isChainLockCandidate, on the unlowered alloc.
  static std::string chainLockBlocker(memref::AllocOp alloc) {
    int numWriters = 0, numReaders = 0;
    air::classifyChainBuffer(l2MemrefOf(alloc), numWriters, numReaders);
    if (!air::chainStagesMoveOncePerFill(l2MemrefOf(alloc)))
      return "a stage moves it more than once per fill";
    if (numWriters > 1 && numReaders == 1)
      return "";
    if (numWriters == 1 && numReaders > 1)
      return alloc->hasAttr(air::attrs::NoChainLock)
                 ? "it carries air.no_chain_lock"
                 : "";
    return "it is neither a fan-in nor a fan-out buffer";
  }

  static void replaceModuleBody(ModuleOp dst, ModuleOp src) {
    Block *body = dst.getBody();
    for (Operation &op : *body)
      op.dropAllReferences();
    while (!body->empty())
      body->back().erase();
    body->getOperations().splice(body->end(), src.getBody()->getOperations());
    dst->setAttrs(src->getAttrDictionary());
    src.erase();
  }

  // use-lock-race-condition-fix-auto: lower with use-lock-race-condition-fix
  // and, until the result is usable, lower again from the unlowered module:
  // a buffer with an unserviced lock pair keeps the counted lock, and while a
  // memtile BD pool overflows, the buffer adding the most lock-only BDs to it
  // moves to the chain-lock template.
  LogicalResult lowerModuleWithBdFallback(ModuleOp module) {
    auto *ctx = module.getContext();
    lockRaceFixAuto = true;
    int64_t nextId = 0;
    llvm::DenseMap<int64_t, memref::AllocOp> allocById;
    module.walk([&](memref::AllocOp alloc) {
      if (!air::isL2(alloc.getType()))
        return;
      alloc->setAttr(air::attrs::L2BufferId,
                     IntegerAttr::get(IntegerType::get(ctx, 64), nextId++));
    });
    // The unlowered module every attempt starts from; air.chain_lock marks go
    // onto its allocs.
    ModuleOp unlowered = cast<ModuleOp>(module->clone());
    unlowered.walk([&](memref::AllocOp alloc) {
      if (auto id = alloc->getAttrOfType<IntegerAttr>(air::attrs::L2BufferId))
        allocById[id.getInt()] = alloc;
    });
    uint64_t savedBufferId = BufferId;
    auto savedPacketIDs = packetIDForChannelName;
    auto savedClaimedPacketIDs = claimedPacketIDs;
    int savedShimPacketID = nextGlobalShimPacketID;

    llvm::DenseSet<int64_t> chained;
    LogicalResult result = success();
    while (true) {
      if (failed(lowerModule(module, /*v1=*/true, /*v2=*/false))) {
        result = failure();
        break;
      }
      // A buffer whose per-transfer lock pairs did not each get both a
      // producer and a consumer BD keeps the counted lock.
      bool counted = false;
      for (int64_t id : findUnpairedLockBuffers(module)) {
        memref::AllocOp alloc = allocById.lookup(id);
        if (!alloc || alloc->hasAttr(air::attrs::CountedLock)) {
          mlir::emitError(alloc ? alloc.getLoc() : module.getLoc())
              << "use-lock-race-condition-fix-auto left a lock of this "
                 "buffer with no BD to release it";
          result = failure();
          break;
        }
        alloc->setAttr(air::attrs::CountedLock, UnitAttr::get(ctx));
        counted = true;
      }
      if (failed(result))
        break;
      SmallVector<BdPoolOverflow> overflows;
      if (!counted) {
        overflows = findBdPoolOverflows(module);
        if (overflows.empty())
          break;
      }

      for (BdPoolOverflow &overflow : overflows) {
        SmallVector<std::pair<int64_t, unsigned>> byCount(
            overflow.dummyBds.begin(), overflow.dummyBds.end());
        llvm::stable_sort(byCount,
                          [](auto &a, auto &b) { return a.second > b.second; });
        bool moved = false;
        Location errLoc = module.getLoc();
        std::string reasons;
        llvm::raw_string_ostream os(reasons);
        for (auto [id, count] : byCount) {
          if (chained.contains(id))
            continue;
          memref::AllocOp alloc = allocById.lookup(id);
          std::string blocker =
              alloc ? chainLockBlocker(alloc) : "it was not found";
          if (blocker.empty()) {
            alloc->setAttr(air::attrs::ChainLock, UnitAttr::get(ctx));
            chained.insert(id);
            moved = true;
            break;
          }
          if (alloc && reasons.empty())
            errLoc = alloc.getLoc();
          os << "\n  buffer at " << (alloc ? alloc.getLoc() : module.getLoc())
             << " adds " << count << " BDs, but " << blocker;
        }
        if (!moved) {
          mlir::emitError(errLoc)
              << "a memtile BD pool needs " << overflow.used
              << " BDs and holds " << overflow.capacity
              << ", and use-lock-race-condition-fix-auto has no buffer left "
                 "to move to chain locks:"
              << reasons;
          result = failure();
          break;
        }
      }
      if (failed(result))
        break;

      replaceModuleBody(module, cast<ModuleOp>(unlowered->clone()));
      BufferId = savedBufferId;
      packetIDForChannelName = savedPacketIDs;
      claimedPacketIDs = savedClaimedPacketIDs;
      nextGlobalShimPacketID = savedShimPacketID;
    }
    unlowered.erase();
    module.walk([](Operation *op) { op->removeAttr(air::attrs::L2BufferId); });
    lockRaceFixAuto = false;
    return result;
  }

  // A lock counts up to the target's maximum; a larger init (a buffer re-sent
  // more times per fill than that, through any lowering path) would overflow.
  static LogicalResult checkLockInits(ModuleOp module) {
    LogicalResult result = success();
    module.walk([&](AIE::DeviceOp dev) {
      int64_t maxLock = dev.getTargetModel().getMaxLockValue();
      dev.walk([&](AIE::LockOp lock) {
        auto init = lock.getInit();
        if (!init || *init <= maxLock)
          return;
        lock.emitOpError("init ")
            << *init << " is above the " << maxLock
            << " a lock holds: a buffer is re-sent more times per fill than a "
               "lock can count; split the loop over more launch iterations";
        result = failure();
      });
    });
    return result;
  }

  void runOnOperation() override {

    if (!clTestPatterns.empty()) {
      runTestPatterns();
      return;
    }

    auto module = getOperation();

    // Herds of one name run in turn on the same cores, each taking its own
    // scalars. Number them in program order, so that each gets an RTP buffer
    // of its own and the runtime sequence writes each one's scalars into it
    // (air-to-std carries the number to the herd's airrt.herd_load).
    // Counted per segment: the segments of several launches that share a
    // name (one device, a launch per op) each number their own herds.
    module.walk([&](air::SegmentOp seg) {
      llvm::StringMap<int64_t> seen;
      seg.walk([&](air::HerdOp h) {
        auto sym =
            h->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
        if (!sym)
          return;
        int64_t n = seen[sym.getValue()]++;
        if (n)
          h->setAttr(air::attrs::HerdRtpIndex,
                     IntegerAttr::get(IntegerType::get(h.getContext(), 64), n));
      });
    });

    // Before anything is emitted: an op no AIE core can run would otherwise
    // be lowered into IR that looks fine and cannot execute.
    if (failed(diagnoseComputeOutsideHerd(module))) {
      signalPassFailure();
      return;
    }
    if (failed(diagnoseMemBankRequests(module, clUseObjFifo))) {
      signalPassFailure();
      return;
    }

    // The host arms the descriptor of a put a core starts, so the put
    // belongs with the memory it reads, not in the core.
    auto inHerd = module.walk([](air::ChannelPutOp put) {
      if (!put->hasAttr("air.device_issue") ||
          !put->getParentOfType<air::HerdOp>())
        return WalkResult::advance();
      put->emitOpError("is started by a core, so it must sit outside the herd, "
                       "at the level of the memory it reads");
      return WalkResult::interrupt();
    });
    if (inHerd.wasInterrupted()) {
      signalPassFailure();
      return;
    }

    // Each of the three options decides how every shared buffer is locked, so
    // at most one may be on; auto mode makes the choice per buffer.
    if (int(clUseLockRaceConditionFix) + int(clUseLockRaceConditionFixV2) +
            int(clUseLockRaceConditionFixAuto) >
        1) {
      module.emitOpError(
          "use-lock-race-condition-fix, use-lock-race-condition-fix-v2 and "
          "use-lock-race-condition-fix-auto are mutually exclusive; enable at "
          "most one");
      signalPassFailure();
      return;
    }

    LogicalResult lowered = clUseLockRaceConditionFixAuto
                                ? lowerModuleWithBdFallback(module)
                                : lowerModule(module, clUseLockRaceConditionFix,
                                              clUseLockRaceConditionFixV2);
    if (failed(lowered) || failed(checkLockInits(module))) {
      signalPassFailure();
      return;
    }
    unsigned shared = 0;
    module.walk([&](AIE::DeviceOp device) { shareInDevice(device, shared); });
  }

  // Packet-flow id tracking.
  //
  // Per-device (reset each device):
  //   packetIDForChannelName: air.channel symbol -> assigned pkt_id. Drives
  //     reuse for broadcast (one source, many receivers) and lookup from
  //     downstream lowering. Keyed by symbol name because air.channel decls
  //     are duplicated under aie.device and its parent module.
  //   claimedPacketIDs: pkt_ids already assigned in this device. Drives gap-
  //     finding for intra-device flows and skip-on-collision for trace/shim.
  //
  // Global (persists across devices):
  //   nextGlobalShimPacketID: monotonic source for shim (and trace) pkt_ids.
  //     Shim flows require global uniqueness because the host runtime keys
  //     packet identification on (shim tile, pkt_id).
  llvm::StringMap<int> packetIDForChannelName;
  llvm::SmallSet<int, 32> claimedPacketIDs;
  int nextGlobalShimPacketID = 0;

private:
  // Collapses the innermost `numDims` dimensions of a MemRef `val` into a
  // single dimension.
  //
  // Example:
  //   Input shape:  [2, 3, 4]
  //   numDims:      2
  //   Result shape: [2, 12]
  //
  // This is achieved by multiplying the sizes of the innermost `numDims`
  // dimensions and creating a `memref.collapse_shape` operation with the
  // appropriate reassociation indices.
  Value collapseInnermostNDims(RewriterBase &b, Location loc, int numDims,
                               Value val) {
    if (numDims < 2)
      return val;
    // Ensure the value has a MemRefType.
    auto memRefTy = dyn_cast_if_present<MemRefType>(val.getType());
    if (!memRefTy)
      return nullptr;

    // Get the original shape of the memref.
    auto shape = memRefTy.getShape();

    // Compute the new collapsed dimension as the product of the last `numDims`
    // sizes.
    int64_t newInnerMostDim = std::accumulate(
        shape.end() - numDims, shape.end(), 1, std::multiplies<>());

    // Build the new shape: same as original except that the last `numDims` are
    // collapsed into one.
    SmallVector<int64_t, 4> newShape{shape.begin(), shape.end() - numDims + 1};
    newShape[shape.size() - numDims] = newInnerMostDim;

    // Compute reassociation indices required by `memref.collapse_shape`.
    auto reassocIndices =
        getReassociationIndicesForCollapse(shape, newShape).value();

    // Create a `memref.collapse_shape` op at the specified location.
    ImplicitLocOpBuilder iBuilder(loc, b);
    return memref::CollapseShapeOp::create(iBuilder, val, reassocIndices);
  }
};

// Custom version of LinalgOpToLibraryCallRewrite
class AIRLinalgOpToLibraryCallRewrite
    : public OpInterfaceRewritePattern<linalg::LinalgOp> {
public:
  AIRLinalgOpToLibraryCallRewrite(MLIRContext *ctx, std::string &linkWith,
                                  bool deriveLibraryCall)
      : OpInterfaceRewritePattern(ctx), linkWith(linkWith),
        deriveLibraryCall(deriveLibraryCall) {}

  LogicalResult matchAndRewrite(linalg::LinalgOp op,
                                PatternRewriter &rewriter) const override {
    auto fnName = op.getLibraryCallName();
    if (fnName.empty())
      return failure();

    // linalg.generic returns MLIR's "op_has_no_registered_library_name"
    // placeholder unless it carries a library_call attribute, and the OpDSL
    // emitter never sets one -- so every OpDSL-defined contraction in the tree
    // resolves to that single symbol. Two consequences: a kernel compiled for
    // different tile dimensions still links, and computes silently wrong
    // results; and two differently shaped contractions cannot coexist in one
    // core, which callers work around by renaming symbols in the object file.
    //
    // Deriving the name from the operation and its operand types fixes both:
    // the mangling encodes shapes, element types and memory spaces, so a
    // mismatch becomes a link error. generateLibraryCallName is MLIR's own
    // routine, the one that gives linalg.fill its
    // "linalg_fill_bf16_view1x1x8x8x4x4xbf16as2", so the derived names match
    // house style rather than inventing a second convention.
    //
    // Off unless asked for: that placeholder is the symbol every hand-written
    // kernel here exports today.
    if (deriveLibraryCall && fnName == "op_has_no_registered_library_name") {
      auto derived = linalg::generateLibraryCallName(op);
      if (derived.empty())
        return failure();
      fnName = derived;
    }

    // Function to get operands of the library call that will
    // replace the given linalg op.
    auto getLibFnOperands = [](linalg::LinalgOp op) {
      SmallVector<Value> operands;
      for (auto operand : op->getOperands()) {
        auto operation = operand.getDefiningOp();
        if (isa_and_present<memref::ReshapeOp, memref::ExpandShapeOp,
                            memref::CollapseShapeOp>(operation)) {
          operands.push_back(operation->getOperand(0));
          continue;
        }
        operands.push_back(operand);
      }
      return operands;
    };

    auto libFnOperands = getLibFnOperands(op);

    // fnName is a dynamic std::string, unique it via a SymbolRefAttr.
    FlatSymbolRefAttr fnNameAttr =
        SymbolRefAttr::get(rewriter.getContext(), fnName);
    auto module = op->getParentOfType<ModuleOp>();
    auto sym = module.lookupSymbol(fnNameAttr.getAttr());
    if (!sym) {
      auto libFnType = rewriter.getFunctionType(
          ValueRange(ArrayRef<Value>(libFnOperands)).getTypes(), {});
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(module.getBody(),
                                 std::prev(module.getBody()->end()));
      func::FuncOp funcOp = func::FuncOp::create(
          rewriter, op->getLoc(), fnNameAttr.getValue(), libFnType);
      // Insert a function attribute that will trigger the emission of the
      // corresponding `_mlir_ciface_xxx` interface so that external libraries
      // see a normalized ABI. This interface is added during std to llvm
      // conversion.
      funcOp->setAttr(LLVM::LLVMDialect::getEmitCWrapperAttrName(),
                      UnitAttr::get(op->getContext()));
      if (linkWith != "") {
        // Insert a function attribute that will link to the compiled kernel
        // object file (.o).
        funcOp->setAttr("link_with",
                        StringAttr::get(rewriter.getContext(), linkWith));
      }
      funcOp.setPrivate();
    }

    rewriter.replaceOpWithNewOp<func::CallOp>(
        op, fnNameAttr.getValue(), TypeRange(),
        ValueRange(ArrayRef<Value>(libFnOperands)));

    if (auto herd = op->getParentOfType<air::HerdOp>())
      rewriter.modifyOpInPlace(herd, [&]() {
        herd->setAttr("link_with",
                      StringAttr::get(rewriter.getContext(), linkWith));
      });

    return success();
  }

private:
  std::string &linkWith;
  bool deriveLibraryCall;
};

struct AIRLinalgToFuncPass
    : public air::impl::AIRLinalgToFuncBase<AIRLinalgToFuncPass> {
  void runOnOperation() override;
};

void AIRLinalgToFuncPass::runOnOperation() {
  auto module = getOperation();
  ConversionTarget target(getContext());
  target.addLegalDialect<affine::AffineDialect, arith::ArithDialect,
                         func::FuncDialect, memref::MemRefDialect,
                         scf::SCFDialect, air::airDialect, AIE::AIEDialect,
                         cf::ControlFlowDialect, ub::UBDialect>();
  target.addLegalOp<ModuleOp, func::FuncOp, func::ReturnOp>();
  RewritePatternSet patterns(&getContext());
  patterns.insert<AIRLinalgOpToLibraryCallRewrite>(&getContext(), clLinkWith,
                                                   clDeriveLibraryCall);
  if (failed(applyFullConversion(module, target, std::move(patterns))))
    signalPassFailure();
}

} // namespace air
} // namespace xilinx

namespace xilinx {
namespace air {

std::unique_ptr<mlir::Pass> createAIRToAIEPass() {
  return std::make_unique<AIRToAIEPass>();
}

std::unique_ptr<mlir::OperationPass<mlir::ModuleOp>>
createAIRToAIEPass(const AIRToAIEOptions &options) {
  return std::make_unique<AIRToAIEPass>(options);
}

std::unique_ptr<OperationPass<ModuleOp>> createAIRLinalgToFuncPass() {
  return std::make_unique<AIRLinalgToFuncPass>();
}

} // namespace air
} // namespace xilinx
