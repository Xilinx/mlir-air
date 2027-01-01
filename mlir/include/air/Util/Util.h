//===- Util.h ---------------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2020-2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef AIR_UTIL_UTIL_H
#define AIR_UTIL_UTIL_H

#include "air/Dialect/AIR/AIRDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace xilinx {
namespace AIE {
class AIETargetModel;
} // namespace AIE

namespace air {

// ===----------------------------------------------------------------------===//
// DMA buffer descriptor limits
// ===----------------------------------------------------------------------===//

// Limits of one DMA buffer descriptor (BD). Strides and lengths count
// address-generation granules of `granuleBits` bits. A negative limit means
// there is none.
struct DmaBdLimits {
  // Addressing dimensions, not counting the iteration dimension.
  int dims = -1;
  // Largest wrap of an addressing dimension.
  int64_t maxWrap = -1;
  // Largest wrap of the iteration dimension; 0 when the BD has none.
  int64_t maxIterWrap = 0;
  int64_t maxStride = -1;
  int64_t maxLen = -1;
  // BDs on the tile.
  int numBDs = -1;
  unsigned granuleBits = 8;
  // Largest wrap of a core tile's BD; -1 when not known.
  int64_t coreMaxWrap = -1;

  // Entries of a wrap-and-stride list that one BD holds: the addressing
  // dimensions, plus the iteration dimension outermost.
  int listDims() const {
    return dims < 0 ? -1 : dims + (maxIterWrap > 0 ? 1 : 0);
  }
  // Largest wrap at position `i` of such a list.
  int64_t maxWrapAt(unsigned i) const {
    return i == 0 && maxIterWrap > 0 ? maxIterWrap : maxWrap;
  }
  bool strideFits(int64_t stride) const {
    return maxStride < 0 || stride <= maxStride;
  }
  // `bytes` in granules, rounded up.
  int64_t bytesToGranules(int64_t bytes) const {
    return llvm::divideCeilSigned(bytes * 8, (int64_t)granuleBits);
  }
  // These limits for the side of a transfer on a buffer of `type`: on an L1
  // buffer that side is a core tile's BD, whose wraps can be narrower.
  DmaBdLimits on(BaseMemRefType type) const;
};

// Limits of a BD on the tile that serves `space`, read from `tm`.
DmaBdLimits getDmaBdLimits(const AIE::AIETargetModel &tm, MemorySpace space);

// A host loop sending several buffers in turn on one shim channel is issued
// as one task chaining a descriptor per buffer: air-opt-shim-dma-bds keeps
// the loop, airrt-to-npu chains it. Such a task holds at most this many of
// the shim tile's descriptors.
constexpr int64_t kMaxInterleavedHostTransfers = 4;

// Same, for the device that is or contains `op`, else the first device in the
// module that is or contains `op`, else the npu1 device.
DmaBdLimits getDmaBdLimits(Operation *op, MemorySpace space);

// ===----------------------------------------------------------------------===//
// Memory space helpers
// ===----------------------------------------------------------------------===//

// Get the memory space of a memref type as an air::MemorySpace enum.
// If the memref has no memory space attribute, this function defaults to the
// L3 memory space. Returns std::nullopt only if the memref has an
// unrecognized/unsupported memory space value.
std::optional<MemorySpace> getMemorySpace(BaseMemRefType memrefTy);

// Check if a memref type belongs to a specific memory space.
bool isL1(BaseMemRefType memrefTy);
bool isL2(BaseMemRefType memrefTy);

// One transfer of a buffer and the number of times it runs per run of the
// region linearizeBufferTransfers walks.
struct BufferTransferRun {
  Operation *op;
  int64_t times;
};

// The transfers `writers` and `readers` of a buffer in `block`, in program
// order, each with the number of times it runs per run of the block. A loop
// without a write in it contributes its reads times its trip count; a loop with
// one is unrolled. A loop of a run-time trip count that writes the buffer is
// taken as two trips when `runTime` (a host chain, see getFillLockCounts):
// enough to see its writes in steady state; one that only reads it fails, as
// does anything else that repeats or branches around the transfers.
LogicalResult linearizeBufferTransfers(
    Block &block, const llvm::DenseSet<Operation *> &writers,
    const llvm::DenseSet<Operation *> &readers,
    SmallVectorImpl<BufferTransferRun> &out, bool runTime = false);

// The fills of an L2 buffer filled by at least two transfers, in program
// order, each with the number of times it is read before the next fill (the
// reads before the first fill count for the last: the chain is circular), or
// nullopt if they cannot be counted. `hostChainOut`, if given, says whether the
// fills belong to a host chain (air.host_chain), whose loops may run a
// run-time number of times.
std::optional<SmallVector<std::pair<Operation *, int64_t>>>
getFillReadCounts(Value buffer_memref, bool *hostChainOut = nullptr);
bool isL3(BaseMemRefType memrefTy);

// The words of a control packet to a tile's TileControl port: the stream
// header, then the command (reads reply under `replyId`).
uint32_t ctrlPacketHeader(int col, int row, uint32_t pktId);
uint32_t ctrlPacketWord(uint32_t replyId, bool read, uint32_t words,
                        uint32_t addr);

// Compare memory space hierarchy levels. Higher numeric value = more local.
// L3(0) < L2(1) < L1(2).
// Returns true if space 'a' is strictly more local (closer to compute) than
// 'b'.
bool isMoreLocal(MemorySpace a, MemorySpace b);

// Return the more local of two memory spaces.
// E.g., moreLocal(L3, L1) returns L1.
MemorySpace moreLocal(MemorySpace a, MemorySpace b);

// ===----------------------------------------------------------------------===//

// Whether `type` has a name in getMangledFunction's function names.
bool hasMangledName(Type type);

// The runtime function named after `fnName` and the operand and result types,
// declared in `module` if it is not yet; null if a type has no name in it.
func::FuncOp getMangledFunction(ModuleOp module, std::string fnName,
                                ArrayRef<Value> operands,
                                ArrayRef<Type> retTys);

uint64_t getTensorVolume(const ShapedType ty);
uint64_t getTensorVolume(const Type ty);
SmallVector<int> getTensorShape(const ShapedType ty);
SmallVector<int> getTensorShape(const Type ty);
std::string getElementTypeAsString(const mlir::Type ty);

// Get the parent scf.for op of an iter_arg
scf::ForOp getForRegionIterArgsOwner(Value val);
// Get the parent scf.parallel op of an init_val
scf::ParallelOp getParallelRegionInitValsOwner(Operation *op, Value val);
// Rebuild an scf.index_switch with an extra trailing !air.async.token result.
// Creates a new switch (same arg/cases, original result types plus a trailing
// async token), copies the symbol attr, splices each region's ops (excluding
// the terminator) into the new regions, and RAUWs the original results. Does
// NOT add region terminators and does NOT erase `sw`: the caller populates each
// region's async yield and erases the old op in its own idiom.
scf::IndexSwitchOp
rebuildIndexSwitchWithTrailingAsyncToken(OpBuilder &b, scf::IndexSwitchOp sw);

// Get the parent air.launch_herd op of a tile id
HerdOp getHerdArgOwner(Value val);

// Whether `v` is computed from a herd's tile ids.
bool dependsOnHerdId(Value v);

// The [min, max] an offset takes once air-shrink-memref-sizes-by-access has
// rewritten it, or nullopt if it is computed by an op not modelled.
std::optional<std::pair<int64_t, int64_t>> getShrunkOffsetRange(Value offset);
// Whether the L1 buffer passed to `herd` as `memrefOperand` must stay one
// buffer the herd's cores share. An L1 buffer allocated outside a herd is one
// buffer for all its cores; it can be given a copy per core only when no core
// touches an element another core writes, which herdCoresUseDisjointElements
// proves element by element, or it is per-core scratch
// (herdBufferIsPerCoreScratch). Returns false if `memrefOperand` is not an L1
// kernel operand of `herd` or the herd has a single core.
bool herdBufferHasCrossCoreDependence(HerdOp herd, Value memrefOperand);

// The leading destination dimensions of a copy into the tiles that pick the
// receiving core's own slice of a buffer partitioned by tile index: the
// destination is an L1 buffer the herd takes, and each of these dimensions has
// size 1 and an offset computed from the herd ids alone.
unsigned dmaDstOwnSliceDims(DmaMemcpyNdOp dma);

// Whether some core of `herd` may read an element of the L1 buffer passed as
// `memrefOperand` that it never writes while another core may write it,
// decided element by element over bounds on the cores' accesses. std::nullopt
// if the accesses cannot be analysed.
std::optional<bool> herdCoresMayCommunicateThroughBuffer(HerdOp herd,
                                                         Value memrefOperand);

// Whether no core of `herd` touches an element of the L1 buffer passed as
// `memrefOperand` that another core writes, decided element by element.
// std::nullopt if the accesses cannot be analysed.
std::optional<bool> herdCoresUseDisjointElements(HerdOp herd,
                                                 Value memrefOperand);

// Whether the herd reads the L1 buffer passed to it as `memrefOperand`, and
// every read is preceded, on every path through the herd body, by a write of
// the whole buffer that certainly happens and completes before the read, with
// no channel send and receive in between. std::nullopt if an access cannot be
// classified.
std::optional<bool> herdCoresWriteBeforeReading(HerdOp herd,
                                                Value memrefOperand);

// Whether the L1 buffer passed to `herd` as `memrefOperand` is scratch each
// core could own: each core writes all of it before reading it
// (herdCoresWriteBeforeReading), with no channel traffic in both directions
// in between; nothing reads it after the herd without writing it first; and
// the cores share no other buffer they may communicate through. A copy per
// core then behaves as the shared buffer does when each core's writes and
// reads of it run without the other cores in between.
bool herdBufferIsPerCoreScratch(HerdOp herd, Value memrefOperand);
// Get the parent air.hierarchy op of a tile id
HierarchyInterface getHierarchyArgOwner(Value val);
// Get the scf parent op from scf.yield op
template <typename T>
T getScfParentOpFromYieldOp(Operation *yield) {
  return dyn_cast_if_present<T>(yield->getParentOp());
}

// Appends `entry` to `vec` unless `vec` already contains it.
template <typename T, typename Container>
void push_back_if_unique(Container &vec, T entry) {
  if (!llvm::is_contained(vec, entry))
    vec.push_back(entry);
}

// The coefficient of `v` in the single result of `applyOp`, summed over every
// operand position `v` takes (0 if `v` is not an operand). std::nullopt if the
// map has several results or is not linear in its operands: mod, floordiv,
// ceildiv, or a product of two operands.
std::optional<int64_t> getAffineApplyCoefficient(affine::AffineApplyOp applyOp,
                                                 Value v);

std::optional<int64_t> getStaticScfForTripCountAsInt(scf::ForOp for_op);
std::optional<int64_t>
getStaticAffineForTripCountAsInt(affine::AffineForOp for_op);

// How many times `inner` runs per run of `outer`'s body: the product of the
// trip counts of every scf.for / affine.for strictly between them in the
// parent-op chain, or, where a loop's bounds follow from the induction
// variables of loops around it in that range (a triangular nest), the sum
// over those loops' iterations. Returns nullopt if a loop's bounds depend on
// anything else (a run-time value); returns 1 if no loops sit between. With
// `strict`, any other op between them but an air.execute (which runs its body
// once) or an scf.if (counted as if taken) makes the count unknown too.
std::optional<int64_t> getStaticTripCountInRange(Operation *inner,
                                                 Operation *outer,
                                                 bool strict = false);

// ===----------------------------------------------------------------------===//
// Buffer aliasing
// ===----------------------------------------------------------------------===//

// Every value that names the same underlying buffer as `buffer`, reachable by
// walking DOWN through view-like ops (subview, reinterpret_cast, ...).
// `aliases` is added to, not cleared, so several roots can be accumulated.
void collectBufferAliases(Value buffer, llvm::SmallDenseSet<Value> &aliases);

// The canonical value naming the buffer that `v` refers to, reached by walking
// UP from `v`. Undoes the wrappers that let two ops touch one buffer through
// different SSA values:
//   - view-like ops (memref.subview / reinterpret_cast / expand_ / collapse_)
//   - an air.execute result, to the value its terminator yields
//   - an air.hierarchy block argument, to the matching `args(...)` operand
// Returns `v` itself when it is already a root. Two values comparing equal
// under this are the same buffer; two that differ MAY still alias (this is a
// canonicalizer, not an alias oracle), so use it to link, never to prove
// disjointness.
Value resolveBufferRoot(Value v);

// The function (or runtime sequence) argument a scalar `v` is computed from,
// when `v` is a function of that one argument alone: width casts (index_cast,
// trunci, extui, extsi, bitcast) and integer add / sub / mul / div / shift /
// and ops whose other operand is a constant, walking up through air.execute
// results and air.hierarchy block arguments to the operands they are tied to.
// Null otherwise (a loop induction variable, a value of two arguments, ...).
// With `chain`, the ops on the way, casts included, the one nearest the
// argument first: replaying them on the argument's value recomputes `v`.
BlockArgument getScalarSourceArg(Value v,
                                 SmallVectorImpl<Operation *> *chain = nullptr);

// How `call` accesses its operand `idx`, added to `reads` and `writes`: for a
// callee with a body, what the body does with that argument (through its
// views, and the calls it passes them to); for an external function, the
// convention that it writes its last memref operand and reads the others.
void getCallOperandAccess(CallOpInterface call, unsigned idx, bool &reads,
                          bool &writes);

// What the body of `fn` does with its argument `idx`, added to `reads` and
// `writes`: through its views, where a loop or branch passes it on, and the
// calls it passes it to; read and written where it escapes otherwise.
void getFuncArgAccess(func::FuncOp fn, unsigned idx, bool &reads, bool &writes);

// Whether `op` accesses one of `aliases`, adding how to `reads` and `writes`:
// by its memory effects, or as a call that takes one (getCallOperandAccess).
bool getOpAccess(Operation *op, const llvm::SmallDenseSet<Value> &aliases,
                 bool &reads, bool &writes);

// Moves into `region`'s entry block, until none is left, each op that defines
// a value the region uses from above and that `sink` accepts: the op itself
// where all its users are in the region, otherwise a clone of it for the
// region's uses. A chain of such ops (a view of a view) sinks whole, each
// before its users. Returns whether any op sank.
bool sinkIntoRegion(RewriterBase &rewriter, Region &region,
                    llvm::function_ref<bool(Operation *)> sink);

// Get operation's "id" attribute
int getIdAttr(Operation *op);

// Renumber the DMA ops. Mode can be within a herd or global
void renumberMemcpyIfOps(Region *region);
void renumberMemcpyIfOps(Region *region, std::map<int, int> &reverse_map);

// Return op name as string
std::string to_string(Operation *op);
// Return type name as string
std::string to_string(mlir::Type t);

// Generate a new unique channel name
std::string createChannelName(Operation *scope);
// Return memory space as string
std::string getMemorySpaceAsString(Value memref);

// Returns the first affine if op in block; nullptr otherwise
affine::AffineIfOp getAffineIfInBlock(mlir::Block *block);

// Get channel declaration through channel symbol
ChannelOp getChannelDeclarationThroughSymbol(ChannelInterface op);
// Names of the channels whose transfers a core starts at run time: those an
// air.channel.issue inside a herd names.
llvm::DenseSet<StringRef> getChannelsStartedByCores(Operation *root);

// Channel ends. An end is a put or get on a memref (ChannelInterface) or the
// core stream port of an "npu_core_stream" channel (air.channel.stream_get /
// stream_put), which has no memref. Code that pairs a channel's ends, counts
// them or renames their channel goes through these, so a stream end is seen
// wherever a put or get would be.
bool isCoreStreamEnd(Operation *op);
ChannelOp getChannelDeclarationOfEnd(ChannelEndInterface end);
// The puts and stream_puts (`puts`), or the gets and stream_gets, of `channel`
// under `scope` (default: the module), in walk order.
std::vector<Operation *> getChannelEnds(ChannelOp channel, bool puts,
                                        Operation *scope = nullptr);
// The ends on the other side of `end`'s channel.
std::vector<Operation *> getTheOtherChannelEnds(ChannelEndInterface end);
// Single-buffer count-free re-broadcast count (see AIRDialect.h
// attrs::RefeedCount): N re-sends of one resident buffer per production. Reads
// the count off `op` (per-emission override) falling back to its channel
// declaration (the authoritative carrier). Returns 1 when absent / < 1 / not a
// channel op. Single reader so the lock allocators cannot diverge on the value.
int64_t getRefeedCount(ChannelInterface op);
// Same, for a value already resolved to its buffer/alloc carrier (memtile L2
// rendezvous buffer): reads air.refeed_count directly off `op`.
int64_t getRefeedCount(Operation *op);
// The element an access pattern starts at: the sum of offsets[i] * strides[i].
// Each offset is in units of its own dimension's stride, the innermost one
// included, as with memrefs with a strided layout.
int64_t getLinearOffset(ArrayRef<int64_t> offsets, ArrayRef<int64_t> strides);
// One-shot index of a scope's channel puts/gets, keyed by channel symbol.
//
// getChannel{Put,Get}OpThroughSymbol walks the entire scope on EVERY call, so a
// pass that queries it inside a loop pays O(queries * scope size). Build this
// once instead and query it. Measured on an 84-channel prefill module,
// air-fuse-channels issued 55,776 such walks and spent 114s doing so; with the
// index that pass drops to 0.15s.
//
// The index is a SNAPSHOT: it holds raw Operation pointers into `scope`, so any
// mutation that adds, removes or reparents a channel put/get invalidates it.
// Call rebuild() after such a mutation (or use it only over a read-only phase).
// The visit order matches getChannel{Put,Get}OpThroughSymbol, so callers that
// index puts[0]/gets[0] see the same op either way.
class ChannelIndex {
public:
  ChannelIndex() = default;
  explicit ChannelIndex(Operation *scope) { rebuild(scope); }

  void rebuild(Operation *scope);
  void clear();
  // True once rebuild() has run for `scope`; cheap staleness guard for callers
  // that keep one index across a phase.
  bool isBuiltFor(Operation *scope) const { return builtScope == scope; }

  ArrayRef<ChannelPutOp> getPuts(ChannelOp channel) const;
  ArrayRef<ChannelGetOp> getGets(ChannelOp channel) const;
  ArrayRef<ChannelPutOp> getPuts(StringRef channelName) const;
  ArrayRef<ChannelGetOp> getGets(StringRef channelName) const;
  // Every sending (`puts`) or receiving end of the channel, core stream ends
  // included.
  ArrayRef<Operation *> getEnds(StringRef channelName, bool puts) const;

private:
  llvm::DenseMap<StringRef, std::vector<ChannelPutOp>> puts;
  llvm::DenseMap<StringRef, std::vector<ChannelGetOp>> gets;
  llvm::DenseMap<StringRef, std::vector<Operation *>> sendEnds, receiveEnds;
  Operation *builtScope = nullptr;
};

// While alive, getChannelDeclarationThroughSymbol and
// getChannel{Put,Get}OpThroughSymbol answer from memoized symbol lookups and a
// ChannelIndex per scope instead of rescanning the IR on every call. Results
// are snapshots: the owner must not add, remove, reorder or reparent channel
// declarations, puts or gets while the scope is alive. Scopes do not nest.
class ChannelLookupCacheScope {
public:
  ChannelLookupCacheScope();
  ~ChannelLookupCacheScope();
  ChannelLookupCacheScope(const ChannelLookupCacheScope &) = delete;
  ChannelLookupCacheScope &operator=(const ChannelLookupCacheScope &) = delete;

  // The active scope on this thread, or null.
  static ChannelLookupCacheScope *active();

  ChannelOp lookupDeclaration(Operation *symbolTable, StringRef name);
  const ChannelIndex &indexFor(Operation *scope);

private:
  llvm::DenseMap<std::pair<Operation *, StringRef>, Operation *> decls;
  llvm::DenseMap<Operation *, std::unique_ptr<ChannelIndex>> indexes;
};

// Get ChannelPutOps from ChannelOp
std::vector<ChannelPutOp>
getChannelPutOpThroughSymbol(ChannelOp channel, Operation *scope = nullptr);
// Get ChannelGetOps from ChannelOp
std::vector<ChannelGetOp>
getChannelGetOpThroughSymbol(ChannelOp channel, Operation *scope = nullptr);
// Get the other channel op through channel symbol
std::vector<ChannelGetOp> getTheOtherChannelOpThroughSymbol(ChannelPutOp put);
std::vector<ChannelPutOp> getTheOtherChannelOpThroughSymbol(ChannelGetOp get);
std::vector<air::ChannelInterface>
getTheOtherChannelOpThroughSymbol(air::ChannelInterface op);
FailureOr<StringRef> getChannelType(air::MemcpyInterface chanIfOp);

// What the v2 chain lock counts as a stage. A memcpy writes the buffer it names
// as destination and reads the one it names as source; endpoints sharing a
// (channel symbol, constant indices) key are one stage, anything without a
// provable key is its own.
//
// On a plain memref Value because both sides of conversion need the same
// answer: AIRToAIE sizes the chain from it, and the ping-pong labeller predicts
// that decision beforehand. Two copies would drift, and drift here is a silent
// hang rather than a diagnostic.
//
// Representatives come back in use-list order, so a stage index is its
// position.
SmallVector<Operation *> getOrderedChainEndpoints(Value memref, bool writers);
void classifyChainBuffer(Value memref, int &numWriters, int &numReaders);

// Whether each stage of a chain buffer's many side (the readers of a fan-out,
// the writers of a fan-in) moves it once per transfer of the single side: a
// chain lock passes the buffer from stage to stage once per fill, so a stage
// moving it twice per fill would wait for a turn that never comes.
bool chainStagesMoveOncePerFill(Value memref);

// Whether channel transfers `a` and `b` move the same data the same way: both
// puts or both gets, of one buffer through one view (indices, offsets, sizes,
// strides). With `sameChannel`, also on one channel. Two such transfers, in
// exclusive arms of a branch, are one DMA descriptor whichever arm runs.
bool sameChannelTransfer(Operation *a, Operation *b, bool sameChannel);
// Do two endpoints occupy the same chain stage? Only provably-equal keys share
// one, so an unkeyed endpoint never shares a stage with anything but itself.
bool chainEndpointsShareStage(Operation *a, Operation *b);

// Get integer index to metadataArray, from channel bundle indices.
std::optional<int>
getIndexToMetadataArrayFromChannelIndices(air::ChannelEndInterface op);
void getSizesFromIntegerSet(MLIRContext *ctx, IntegerSet int_set,
                            SmallVector<int, 2> &lbs_int,
                            SmallVector<int, 2> &ubs_int);
// Get spatial sizes from spatial loop (scf.parallel or air.hierarchy)
void getSizesFromSpatialLoop(Operation *spatial_loop,
                             SmallVector<int, 2> &lbs_spatial,
                             SmallVector<int, 2> &ubs_spatial);
// Get else sizes from affine.if. Assumption: rectangular input, then and else
// sizes only
void getElseSizesFromAffineIf(SmallVector<int, 2> &lbs_in,
                              SmallVector<int, 2> &ubs_in,
                              SmallVector<int, 2> &lbs_then,
                              SmallVector<int, 2> &ubs_then);
// Walk affine.if then and else blocks and check if current core lies in
// condition
bool positionHitsAffineIfCondition(Operation *op,
                                   std::vector<unsigned> position);
bool positionHitsAffineIfCondition(Operation *op, Operation *spatial_loop,
                                   std::vector<Operation *> affine_if_nest,
                                   std::vector<unsigned> position);
Operation *
getAffineIfNestAndSpatialLoopFromOp(Operation *op,
                                    std::vector<Operation *> &affine_if_nest,
                                    Operation *&spatial_loop);

// Evaluate the condition lower and upper boundaries that the specified op is
// hitting, from an affine if nest. Assumes a rectangular condition bound
// region.
SmallVector<std::pair<int, int>> getRectangularConditionBoundsThroughAffineIfs(
    Operation *op, Operation *spatial_loop,
    std::vector<Operation *> affine_if_nest);

// Evaluate the integer value of affine set expression if the only symbolic
// identifier is replaced with zero
int evaluateSymbolEqualityInSet(AffineExpr c, MLIRContext *ctx);

struct LinalgTransforms {
  static const StringLiteral kLinalgTransformMarker;
};

// Check if an operand of an operation is read or write access
char checkOpOperandReadOrWrite(mlir::OpOperand &op_operand);
char checkOpOperandReadOrWrite(Value op_operand, Operation *owner);

// Convert a vector of SSA returned from arith::ConstantIndexOp into a vector of
// uints
std::vector<unsigned>
convertVecOfConstIndexToVecOfUInt(SmallVector<Value> svec);

// Get iterator corresponding to a position in a multi-dimensional vector
unsigned getIteratorFromMDVector(std::vector<unsigned> dims,
                                 std::vector<unsigned> position);
// Get coordinates corresponding to a position in a multi-dimensional vector
// from an iterator
std::vector<unsigned> getMDVectorFromIterator(std::vector<unsigned> dims,
                                              unsigned iter);

// Fold perfectly nested parent loops into wraps and strides list
LogicalResult foldForLoopNestAsExtendedSizesAndStrides(
    OpBuilder builder, Operation *for_op, Operation *channel_op,
    SmallVector<Value> &offsets, SmallVector<Value> &wraps,
    SmallVector<Value> &strides, Value memref, const DmaBdLimits &limits,
    bool skipZeroStride = false);

// Find the largest factor of 'num' which is not larger than 'max'.
int findLargestFactor(int num, int max);

// Largest factor of 'num' that is <= 'max' and a multiple of 'alignment'.
// Returns 0 when no aligned factor exists, so the caller can emit a
// diagnostic instead of silently producing misaligned IR. With alignment<=1
// behaves as findLargestFactor.
int findLargestAlignedFactor(int num, int max, int alignment);

// Element-count alignment required so that an inner DMA wrap stays a
// multiple of the AIE shim address granularity. Queries the parent
// AIE::DeviceOp's target model when reachable (preferred); otherwise falls
// back to 32 bits (the AIE2 / AIE2P value). Returns 1 when each element
// already meets or exceeds the granularity (e.g. f32, i32); 2 for bf16/i16;
// 4 for i8/ui8. 'op' is used both to find the DeviceOp ancestor and to
// resolve the DataLayout via DataLayout::closest().
int getDmaInnerElementAlignment(mlir::BaseMemRefType memrefTy,
                                mlir::Operation *op);

// Canonicalize wrap and stride lists, by removing redundant dimensions, and
// split wraps above `limits.maxWrap`.
// 'innerAlignment' constrains the contiguous innermost dim (stride==1) when
// it must be split: the new inner wrap is forced to be a multiple of
// 'innerAlignment' elements (e.g. 2 for bf16 on a 4-byte shim BD). Pass 1
// (the default) when no extra constraint applies.
LogicalResult canonicalizeWrapAndStrideList(
    OpBuilder &builder, SmallVector<Value> &offsets, SmallVector<Value> &sizes,
    SmallVector<Value> &strides, int memref_volume, const DmaBdLimits &limits,
    int innerAlignment = 1);

// The size-1 dimensions canonicalizeWrapAndStrideList drops from constant
// `sizes`, highest first: every one, except the innermost when they are all of
// the dimensions and the access covers less than the memref's
// `memrefVolume` elements (no dimensions at all stands for the whole memref).
SmallVector<int> getDroppableUnitDims(ArrayRef<int64_t> sizes,
                                      int64_t memrefVolume);

// Whether a dimension of stride `outerStride` continues the dimension inside
// it, so that canonicalizeWrapAndStrideList merges the two into one.
inline bool continuesInnerDim(int64_t outerStride, int64_t innerSize,
                              int64_t innerStride) {
  return outerStride == innerSize * innerStride;
}

// An access pattern reduced by the rules canonicalizeWrapAndStrideList applies
// when no BD limits apply, worked out without changing IR: the offsets as one
// linear offset, a constant plus each non-constant offset times its stride,
// and the sizes and strides with size-1 dimensions dropped and continuing
// dimensions merged. No sizes and strides stand for the whole memref in order.
struct LinearAccessPattern {
  int64_t offset = 0;
  SmallVector<std::pair<Value, int64_t>> offsetTerms;
  SmallVector<int64_t> sizes, strides;
};

// The LinearAccessPattern of `offsets`, `sizes` and `strides` into a memref of
// `memrefVolume` elements; empty lists mean the whole memref, and offsets left
// out in front are 0. std::nullopt if a size or stride is not a constant, or
// the lists do not line up.
std::optional<LinearAccessPattern>
getLinearAccessPattern(ArrayRef<OpFoldResult> offsets,
                       ArrayRef<OpFoldResult> sizes,
                       ArrayRef<OpFoldResult> strides, int64_t memrefVolume);

// If wrap-and-stride lists are empty, populate them with default data access
// layout (contiguous, row-major).
void populateDefaultWrapsAndStrides(OpBuilder builder, Value memref,
                                    SmallVector<Value> &offsets,
                                    SmallVector<Value> &wraps,
                                    SmallVector<Value> &strides);

// Copy padding attributes (pad_before, pad_after) from one operation to
// another. These are inherent ODS attributes and are not included in the
// discardable attr dictionary, so they must be copied explicitly.
void copyPaddingAttributes(Operation *src, Operation *dst);

// True iff `op`'s "metadata" FlatSymbolRefAttr resolves to an S2MM
// (device->host / output) shim DMA allocation. The allocation is looked up in
// `op`'s parent AIE::DeviceOp when it has one, otherwise in every AIE::DeviceOp
// of the enclosing module (an airrt.dma_memcpy_nd still lives in a func before
// air-to-std sinks it into its device). Returns false when there is no metadata
// or no matching ShimDMAAllocationOp.
bool isDeviceToHostShimDMA(Operation *op);

// The linear element range [start, end) an access pattern touches, given one
// offset, size and stride per dimension (the offset counts in units of that
// dimension's stride). std::nullopt if any of them is not a constant. With
// `overLoops`, an offset may be any index value that value-bounds analysis
// bounds (loop induction variables, affine.apply, arith), and the range covers
// every value it can take.
std::optional<std::pair<int64_t, int64_t>>
getLinearAccessRange(ArrayRef<OpFoldResult> offsets,
                     ArrayRef<OpFoldResult> sizes,
                     ArrayRef<OpFoldResult> strides, bool overLoops = false);

// Whether two access patterns into the same buffer may touch a common element:
// false only when both linear ranges are known and disjoint.
bool mayOverlap(std::optional<std::pair<int64_t, int64_t>> a,
                std::optional<std::pair<int64_t, int64_t>> b);

// Whether two access patterns into the same buffer may touch a common element:
// false when they cannot, true when they may, std::nullopt when a footprint is
// not known. Footprints are bounded over the loops around the accesses.
// Constant patterns of up to a few thousand contiguous runs are compared
// element by element, so true means they do touch. Otherwise patterns with the
// same strides are compared dimension by dimension, and others by linear range.
std::optional<bool> accessesIntersect(ArrayRef<OpFoldResult> offsets0,
                                      ArrayRef<OpFoldResult> sizes0,
                                      ArrayRef<OpFoldResult> strides0,
                                      ArrayRef<OpFoldResult> offsets1,
                                      ArrayRef<OpFoldResult> sizes1,
                                      ArrayRef<OpFoldResult> strides1);

// Check if the wraps and strides imply the default (contiguous, row-major) data
// access pattern.
bool isDefaultDataAccessPattern(ArrayRef<OpFoldResult> memcpy_sizes,
                                ArrayRef<OpFoldResult> memcpy_strides);
// Materialize an AIR channel op's access pattern as index-typed SSA values,
// creating constants for the statically-known entries immediately before the
// op. Use these when the consumer needs a Value (e.g. to trace the producing
// affine.apply or scf.for); prefer the op's getMixed*() accessors when only
// the constant value matters.
// The coefficient c such that `v` = c * `iv` + (terms independent of `iv`),
// or nullopt if `v` depends on `iv` in any other way.
std::optional<int64_t> getInductionVarCoefficient(Value v, Value iv);
SmallVector<Value> getOffsetsAsValues(air::ChannelInterface op);
SmallVector<Value> getSizesAsValues(air::ChannelInterface op);
SmallVector<Value> getStridesAsValues(air::ChannelInterface op);
// True when the wraps/strides lower to a single linear shim BD: contiguous
// row-major body, whose outermost dim may have a run-time size, optionally
// preceded by outer size==1 dummies or outer stride==0 (BD repeat) dims. Such
// a transfer is exempt from the per-dim 10-bit wrap-size limit.
bool isContiguousRowMajorOrRepeated(ArrayRef<OpFoldResult> sizes,
                                    ArrayRef<OpFoldResult> strides);
// Check if the volume of sizes equals the volume of the memref.
// Return true if equal, and return false if any size value is not constant,
// or memref shape isn't static.
bool isVolumeEqualToMemrefVolume(SmallVector<Value> memcpy_sizes,
                                 BaseMemRefType memref);
// Get the memref size along a given dimension, that the access pattern actually
// covers.
SmallVector<int64_t>
getEffectiveMemrefSizeFromAccessPattern(ArrayRef<int> memref_shape,
                                        ArrayRef<OpFoldResult> sizes,
                                        ArrayRef<OpFoldResult> strides);
SmallVector<int64_t>
getEffectiveMemrefSizeFromAccessPattern(SmallVector<int> memref_shape,
                                        SmallVector<Value> sizes,
                                        SmallVector<Value> strides);

// Get the overall data access pattern from air.channel ops which access the
// memref. The patterns are offsets, sizes and strides; reading them creates
// no IR.
using AccessPattern =
    std::tuple<SmallVector<OpFoldResult>, SmallVector<OpFoldResult>,
               SmallVector<OpFoldResult>>;
AccessPattern writeAccessPattern(air::ChannelInterface chanOp);
AccessPattern writeAccessPattern(memref::SubViewOp subview);
AccessPattern writeAccessPattern(VectorTransferOpInterface transfer);
SmallVector<int64_t>
getDataAccessShapeFromMemcpyOp(Value memref, ArrayRef<AccessPattern> patterns);
SmallVector<int64_t>
getDataAccessShapeFromMemcpyOp(Value memref, SmallVector<Operation *> users);

// Update strides after memref shrinkage. Assuming there is only one dimension
// being shrunk.
SmallVector<int>
getUpdatedStridesAfterShrinkage(SmallVector<int> old_memref_shape,
                                SmallVector<int64_t> new_memref_shape,
                                SmallVector<Value> strides);
// Update offsets after memref shrinkage.
SmallVector<int>
getUpdatedOffsetsAfterShrinkage(SmallVector<int> old_memref_shape,
                                SmallVector<int64_t> new_memref_shape,
                                SmallVector<Value> offsets);

// Given a dimension on wrap-and-stride list, infer the dimension on memref that
// this pattern spans completely on.
std::optional<int> getMemrefDimFromOffsetDim(int dimOnOffset,
                                             SmallVector<Value> offsets,
                                             SmallVector<Value> strides,
                                             SmallVector<int> memrefShape);

// Given a dimension on memref shape, infer the dimension on wrap-and-stride
// list that spans on this memref dimension.
std::optional<int> getOffsetDimFromMemrefDim(int dimOnMemref,
                                             SmallVector<Value> strides,
                                             SmallVector<int> memrefShape);

// Evaluate a single-result affine map at the given inputs; a missing input is
// unknown. Returns nullopt unless the result folds to a constant.
std::optional<int64_t>
evaluateConstantsInMap(AffineMap map,
                       SmallVector<std::optional<int64_t>> symAndDimInputs,
                       MLIRContext *ctx);
std::optional<int64_t> evaluateConstantsInMap(
    AffineMap map, SmallVector<std::optional<int64_t>> symbolInputs,
    SmallVector<std::optional<int64_t>> dimInputs, MLIRContext *ctx);

// Extend the lookupOrDefault method to operate on a vector of values.
Value lookupOrDefaultRange(Value v, IRMapping &remap);
SmallVector<Value> lookupOrDefaultRange(SmallVectorImpl<Value> &vec,
                                        IRMapping &remap);
SmallVector<Value> lookupOrDefaultRange(OperandRange vec, IRMapping &remap);

// Extend isPure method to operate on air.execute.
bool isPure(Operation *op);

// Returns true if `op` has no memory effects, so that a clone of it placed
// under the same control flow computes the same results. Unlike isPure, this
// accepts ops that are not speculatable, such as arith.divsi; a clone of one
// must not be hoisted out of a condition.
bool isEffectFree(Operation *op);

// Collect the values used in `region` and defined above it: the constants
// (arith.constant and ub.poison), or all the others.
void getUsedConstsDefinedAbove(MutableArrayRef<Region> region,
                               SmallVector<Value, 4> &constants);
void getUsedArgsDefinedAbove(MutableArrayRef<Region> region,
                             SmallVector<Value, 4> &args);

// Replace the uses of `constants` in `region` with copies made at the
// builder's insertion point.
void replaceAllUsesOfConstsInRegionWithNew(SmallVector<Value, 4> constants,
                                           OpBuilder builder, Region &region);

// Return if the given block contains N ops which are impure and aren't async
// wait ops (such as air.wait_all).
bool hasNImpureOps(Block *block, unsigned N);

// Get backward slice to a vector of values, within a specified region.
void getBackwardSliceInRegion(OpBuilder builder, Region *region,
                              SmallVectorImpl<Value> &vals,
                              SetVector<Operation *> &backwardSlices);

// Move `op` next to `dest` (after it when `after`, else before), bringing its
// same-block backward slice along so SSA dominance is preserved: any slice op
// that ends up trailing `op` is pulled back before it, deps-first. Done only if
// every slice op is memory-effect-free; otherwise nothing is moved and false is
// returned, so the caller can avoid a reorder that would strand an impure dep.
bool moveWithPureBackwardSlice(Operation *op, Operation *dest, bool after);

// Buffer all allocations of memref directly within the func op's body into the
// func op's arguments.
void populateBufferMemrefToFuncArgsPattern(RewritePatternSet &patterns);

// Find a common region that contains all ops, or ancestors of ops, until a
// specified region.
Region *findCommonRegionContainingAllAncestors(SmallVector<Operation *> ops,
                                               Operation *until = nullptr);

// Generate composed affine apply op from arith addi op operating on Index
// values.
affine::AffineApplyOp
consructComposedAffineApplyOpFromArithAddI(OpBuilder &builder,
                                           arith::AddIOp addOp);

// Generate composed affine apply op from arith muli op operating on Index
// values.
affine::AffineApplyOp
consructComposedAffineApplyOpFromArithMulI(OpBuilder &builder,
                                           arith::MulIOp mulOp);

/// Get bands of loops that are valid to tile from the top-level of `f`.
/// Ref: mlir/lib/Dialect/Affine/Transforms/LoopTiling.cpp
void getTopLevelTileableBands(
    func::FuncOp f, std::vector<SmallVector<affine::AffineForOp, 6>> &bands);

// clones a given operation along with all of its dependency operations (from
// its backward slice) that satisfy a user-defined filter, remapping their
// operands and results in the process.
Operation *cloneOpAndOperands(
    RewriterBase &rewriter, IRMapping &remap, Operation *op,
    function_ref<bool(Operation *)> canClone = [](Operation *o) {
      // default: only pure ops; avoid loops/hierarchy
      return !isa<LoopLikeOpInterface>(o) && !isa<air::HierarchyInterface>(o);
    });

bool opOrAncestorIsDominantOver(Operation *a, Operation *b);

// Find the op of type `OpT` under `symbolTableOp` whose `sym_name` is `name`.
//
// Deliberately not `SymbolTable::lookupSymbolIn`: that only finds ops
// implementing `SymbolOpInterface`, and several AIE ops AIR looks up by name
// carry `sym_name` without implementing it.
template <typename OpT>
OpT lookupBySymName(Operation *symbolTableOp, llvm::StringRef name) {
  OpT found = nullptr;
  symbolTableOp->walk([&](OpT op) {
    auto symName = op->template getAttrOfType<mlir::StringAttr>(
        mlir::SymbolTable::getSymbolAttrName());
    if (symName && symName.getValue() == name) {
      found = op;
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return found;
}

} // namespace air
} // namespace xilinx

#endif // AIR_UTIL_UTIL_H
