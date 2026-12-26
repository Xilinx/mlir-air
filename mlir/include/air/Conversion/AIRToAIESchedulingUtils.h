//===- AIRToAIESchedulingUtils.h --------------------------------*- C++ -*-===//
//
// Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
#ifndef AIR_TO_AIE_SCHEDULING_UTILS_H
#define AIR_TO_AIE_SCHEDULING_UTILS_H

#include "air/Conversion/PassDetail.h"
#include <limits>

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "air/Dialect/AIR/AIRDialect.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace xilinx {
namespace air {

FailureOr<bool> isTileInbound(air::MemcpyInterface memcpyOp,
                              air::MemorySpace tileMemSpace);
FailureOr<bool> isTileOutbound(air::MemcpyInterface memcpyOp,
                               air::MemorySpace tileMemSpace);

AIE::TileOp getPhysTileOpOrNull(AIE::DeviceOp aie_device, int col, int row);

// get tileop using physical coordinates
AIE::TileOp getPhysTileOp(AIE::DeviceOp aie_device, int col, int row);

AIE::LockOp allocateLockOp(AIE::DeviceOp aie_device, AIE::TileLike tile,
                           int init = 0, int id = -1,
                           StringAttr name = nullptr);

std::stringstream
generateBufferNameInStringStream(StringRef prefix, uint64_t &BufferId,
                                 mlir::StringAttr attr = nullptr, int x = -1,
                                 int y = -1);

AIE::ExternalBufferOp allocateExternalBufferOp(uint64_t &BufferId,
                                               MemRefType memrefTy,
                                               AIE::DeviceOp device,
                                               mlir::StringAttr attr = nullptr,
                                               int x = -1, int y = -1);

int64_t get1DOffset(ArrayRef<OpFoldResult> memcpy_offsets,
                    ArrayRef<OpFoldResult> memcpy_strides);

// The repeat count of a transfer in a loop whose trip count is known only at
// run time. A channel whose transfers all share it runs as one circular BD
// chain, which needs no count; any other channel cannot be programmed.
constexpr int kRunTimeRepeatCount = std::numeric_limits<int>::min();
// The repeat count of a transfer in a loop with a run-time trip count that one
// circular BD chain cannot express: the transfer also repeats a fixed number
// of times per trip, or other transfers on the channel are in run-time loops
// with other bounds.
constexpr int kUnsupportedRunTimeRepeatCount = kRunTimeRepeatCount + 1;

// Given a vector of memcpy operations, split them into BD tasks paired with the
// repeat count each task runs at, relative to a common ancestor region. Tasks
// come back in program order, and a repeat count may appear more than once:
// only transfers ADJACENT in program order are merged into one task, because
// the DMA runs the tasks back to back in the order returned. Grouping every
// transfer that happens to share a trip count would hoist a later one into an
// earlier task and emit it ahead of the transfers it must follow.
//
// A transfer alone in fixed loops inside a run-time loop runs several times a
// trip, back to back. Such a transfer is accepted only when `timesPerTrip` is
// given; it then maps the transfer to that number, for getCircularChainBDs.
// The transfers folded onto one BD must all run that number of times, unless
// the chain has only that BD.
//
// Tasks of a fixed loop's body are repeated a trip at a time. When that would
// make more than `maxTasks` tasks (0: no limit), the loop's trips stay in the
// tasks' counts instead and `tooManyTasks`, if given, is set.
SmallVector<std::pair<int, llvm::SetVector<Operation *>>>
getRepeatCounts(std::vector<Operation *> memcpy_ops,
                llvm::DenseMap<Operation *, int64_t> *timesPerTrip = nullptr,
                unsigned maxTasks = 0, bool *tooManyTasks = nullptr);

// True if the two ops lower to interchangeable BDs (same memref and matching
// offsets/sizes/strides for channel ops; structural equivalence for dma ops).
bool memcpyIMappedToEquivalentBDs(Operation *opA, Operation *opB);

// True if the two channel ops are slots of one N-buffer rotation: same channel
// declaration, same memref type and access pattern, but possibly different
// buffer values.
bool chansPartOfSameRotation(air::ChannelInterface chanA,
                             air::ChannelInterface chanB);

// True if a tile's buffers `a` and `b` (buffer roots, see resolveBufferRoot)
// share one lock pair on `chan`: they are one buffer, or every transfer of
// `chan` on either is a slot of one rotation with the others and none moves
// its buffer several times in a row (in fixed loops of its own). Otherwise
// each buffer keeps a pair of its own, which all its transfers use.
bool buffersShareRotation(air::ChannelOp chan, Value a, Value b);

// The unique repeating unit of a chain of memcpy ops, the unit the chain is
// whole copies of when that unit repeats an op, or an empty vector when the
// chain does not repeat. This is the oracle the BD emitter itself uses to
// decide whether a chain folds into a circular ring.
llvm::SetVector<Operation *>
getUniqueBDPattern(llvm::SetVector<Operation *> memcpyIOps);

// A rerun core's channel of several tasks as one circular chain: each task's
// transfers as many times in a row as it repeats, in program order -- or the
// unit that sequence is whole copies of, which the circular chain repeats
// alike.
SmallVector<Operation *> getRerunChain(
    ArrayRef<std::pair<int, llvm::SetVector<Operation *>>> repeatCounts);

// The unit a circular chain is whole copies of, which it repeats alike, or the
// chain itself.
SmallVector<Operation *> getCircularChainUnit(ArrayRef<Operation *> chain);

// The BDs, in order, of one circular chain whose repeating unit is `unit`.
// A transfer re-fed n times (air.refeed_count) is one op but n sends per fill,
// and a chain with one BD per op serves the ops round-robin. That is the wrong
// order once two transfers of one logical flow share the chain: the flow is a
// FIFO and wants x^n y^m, not (x y)^n. It is also a deadlock when transfers of
// different flows are re-fed at different rates. Each op is repeated so that
// a whole number of passes sends what every flow needs per fill, using the
// fewest BDs that do so.
// `ops` are the chain's transfers in program order, which the emitter folded
// to `unit`. `sendsPerFill` gives an op's sends per fill, or nullopt when that
// is not known, in which case `unit` is returned unchanged.
// `timesPerTrip` maps a transfer that runs several times in a row per trip
// (see getRepeatCounts) to that number. Each of those runs is a fill of its
// own, so the transfer takes that many BDs in a row, in program order.
SmallVector<Operation *> getCircularChainBDs(
    ArrayRef<Operation *> ops, ArrayRef<Operation *> unit,
    llvm::function_ref<std::optional<int64_t>(Operation *)> sendsPerFill,
    const llvm::DenseMap<Operation *, int64_t> &timesPerTrip = {});

std::vector<AIE::BDDimLayoutAttr>
getWrapsAndStrides(ArrayRef<OpFoldResult> memcpy_sizes,
                   ArrayRef<OpFoldResult> memcpy_strides, MLIRContext *ctx);

// Fills of an L2 buffer that are read different numbers of times: a buffer
// filled by several transfers in program order, each fill read by the transfers
// that run between it and the next fill (loop trip counts included). With equal
// counts the buffer's counted lock pair (getLockValuePair) is right and this
// returns nullopt. Otherwise each fill takes the previous fill's reads from the
// write lock and gives its own to the read lock, and the write lock starts at
// the last fill's reads (the first fill waits for nothing). `prevOwn` maps each
// filling transfer to (reads of the fill before it, its own reads).
struct FillLockCounts {
  llvm::DenseMap<Operation *, std::pair<int64_t, int64_t>> prevOwn;
  int64_t writeLockInit = 0;
};
std::optional<FillLockCounts> getFillLockCounts(Value buffer_memref);

// The transfers of an L2 buffer moved by several transfers on both sides, in
// phases: the transfers in program order, grouped into runs of one direction,
// each transfer once per pass. A phase is either one transfer of the whole
// buffer or one transfer per slot, the slots (offset, length) the same in each
// phase of several. Transfer t of phase p waits for phase p - 1 to be done with
// its slot (all slots, for a whole transfer) and hands its slot on to phase
// p + 1; the last phase hands back to the first. A core's slice that comes back
// into the buffer it was sent from is one such pattern: fill, send the slices,
// receive them back, drain.
struct PhasedTransfers {
  int64_t numPhases = 0, numSlots = 0;
  // Per transfer: its phase, and its slot or -1 for the whole buffer.
  llvm::DenseMap<Operation *, std::pair<int64_t, int64_t>> phaseSlot;
};
std::optional<PhasedTransfers> getPhasedTransfers(Value buffer_memref);

std::pair<int64_t, int64_t>
getLockValuePair(const AIE::AIETargetModel &targetModel, Value buffer_memref);

std::pair<int64_t, int64_t>
getLockValuePair(const AIE::AIETargetModel &targetModel, Value buffer_memref,
                 air::ChannelOp air_chan);

// v2 chain-lock helpers (use_lock_race_condition_fix_v2).
//
// An L2 (memtile) buffer is a chain-lock candidate when its access pattern
// is fan-in (>1 writers + 1 reader) or fan-out (1 writer + >1 readers).
// The chain-lock template emits 1 capacity lock (init = # ping-pong slots)
// plus N init=0 signal locks, daisy-chained across the writer (or reader)
// stages, replacing the legacy `1 cap (init=N) + 1 done counter` template
// that allows concurrent stage firing and races on the memtile DMA.
//
// `isChainLockCandidate` is a pure structural predicate; the caller is
// responsible for gating it on the `use_lock_race_condition_fix_v2` pass
// option.
bool isChainLockCandidate(AIE::BufferOp buf);

// Whether `buf` gets the chain-lock template: it must be a candidate, and
// either v2 is on for the whole design or the buffer carries air.chain_lock.
bool usesChainLock(AIE::BufferOp buf, bool lockRaceConditionFixV2);

// Classify a chain-lock buffer's access shape. Counts distinct memcpy
// users (channel puts/gets) on the buffer's underlying memref result.
// Writes/reads from the buffer's perspective:
//   - writers = ops where the buffer's memref is the DST (S2MM into memtile)
//   - readers = ops where the buffer's memref is the SRC (MM2S out of memtile)
// Precondition: `isChainLockCandidate(buf)` returned true.
void classifyChainBuffer(AIE::BufferOp buf, int &numWriters, int &numReaders);

// Deterministic stage index (0..N-1) for one memcpy op on a chain-lock
// buffer. Order = position of `memcpyOp` in the buffer's user list,
// filtered to the matching direction (writers-only for an S2MM op,
// readers-only for an MM2S op).
int computeStageIndexForMemcpyOp(Operation *memcpyOp, AIE::BufferOp buf);

struct allocation_info_t {
  // dma_tile is the SSA value of the (logical or physical) AIE tile that owns
  // this DMA allocation. Stored as TileLike (op interface) so it works for
  // both AIE::TileOp (post-placement) and AIE::LogicalTileOp (pre-placement).
  // Pointer-equality on the underlying Operation* gives the same answer as
  // (col, row) integer comparison without dependence on physical placement.
  AIE::TileLike dma_tile = nullptr;
  int64_t col = -1;
  int64_t row = -1;
  AIE::DMAChannel dma_channel = {AIE::DMAChannelDir::MM2S, -1};
  int64_t tile_channel = -1;
  int packet_flow_id = -1; // Packet flow ID assigned during flow creation
  // The other-side LTO (Operation*) of the flow this allocation belongs to.
  // For a shim allocation, this is the memtile (or compute-core) LTO at the
  // far end of the flow; for tile/memtile allocations it is unused. Used as
  // the shim DMA bucket key so that one shim LTO never bundles flows whose
  // far-side LTOs differ — keying on TileLike Operation* identity is lossless
  // even when the far-side LTO is unplaced and its col is unknown (Path B,
  // RFC #1567). Pre-Path-B the bucket keyed on `col`, which was a lossless
  // proxy because each LTO had a unique col; with unhinted LTOs every flow
  // collapsed to col=-1 and one shim LTO swallowed every memtile-side flow.
  Operation *otherSideLTO = nullptr;
  std::vector<int32_t> dma_id;
  std::vector<Operation *> memcpyOps;
  // True when the shim is this flow's DESTINATION (S2MM), i.e. a readback whose
  // data leaves for host DDR. `otherSideLTO`/`col` then describe the PRODUCER
  // core, because the real far side is off-chip and has no column. Bucketing on
  // a producer column is wrong -- it says nothing about where a transfer should
  // leave the array, and it forces every readback out of a herd onto that
  // herd's column. That is how three llama-1b readbacks plus the feeds to the
  // same cores landed on one shim tile and one channel, which does not route.
  // A readback is therefore steered to the nearest free shim LTO holding no
  // other readback, instead of to its producer's bucket. See the readback
  // handling in ShimDMAAllocator::allocNewDmaChannel.
  //
  // Declared last on purpose: several sites aggregate-initialize this struct
  // positionally, so a field inserted earlier silently shifts them.
  bool isHostReadback = false;
  bool valid();
  AIE::TileLike getDmaTile();
  bool foundAlloc(AIE::TileLike tile);
  bool foundAlloc(AIE::TileLike tile, air::MemcpyInterface memcpyOp);
  bool foundAlloc(AIE::TileLike tile, air::ChannelOp channel_op);
  bool foundAlloc(AIE::TileLike tile, AIE::DMAChannel channel);
  bool foundPacketFlowAllocInTile(AIE::TileLike tile);
  // True if a memcpy on `tile` belongs to the SAME logical flow as `memcpyOp`
  // (same channel decl + same constant bundle indices), for either packet or
  // circuit flows. Used for S2MM-side collapse discrimination: distinct sources
  // must not share a physical channel. A non-constant index cannot be proven
  // equal and is treated as distinct (safe: forces a separate channel).
  bool foundSameLogicalFlowInTile(AIE::TileLike tile,
                                  air::MemcpyInterface memcpyOp);
  bool foundAlloc(air::ChannelOp channel_op);
  bool foundAlloc(AIE::DMAChannel channel);

  // Column-keyed; row is implied (shim is always row 0). Returns false for
  // unplaced tiles (tryGetCol() == nullopt) — column-keyed lookups are only
  // meaningful when the tile has a known column.
  bool foundAllocInColumn(int32_t col);
  bool foundAllocInColumn(int32_t col, AIE::DMAChannel channel);

  bool operator==(const allocation_info_t &other) const {
    // op interface getOperation() isn't const-qualified; cast away the
    // top-level const for the pointer-equality comparison.
    auto thisOp =
        const_cast<allocation_info_t *>(this)->dma_tile.getOperation();
    auto otherOp =
        const_cast<allocation_info_t &>(other).dma_tile.getOperation();
    return thisOp == otherOp && col == other.col && row == other.row &&
           dma_channel == other.dma_channel &&
           tile_channel == other.tile_channel;
  }
};

// Bundling up memcpy ops into MM2S and S2MM ops sharing the same aie.flow
struct MemcpyBundleAsFlow {
  Operation *air_flow_op; // Either air::DmaMemcpyNdOp or air::ChannelOp
  int flow_op_group = -1; // Scheduling group index; (in scheduling strategy 2,
                          // flows of the same index can share DMA channels)
  std::vector<allocation_info_t> S2MM_alloc;
  std::vector<std::vector<Operation *>> S2MM;
  // MM2S is symmetric to S2MM: one allocation per distinct producer tile, to
  // support N producers converging on a single destination S2MM (multi-producer
  // packet flow). MM2S_alloc is indexed by producer tile in [0, numMM2SAllocs);
  // MM2S holds one entry per put op, so several MM2S ops from the same producer
  // tile map to one MM2S_alloc entry (the index spaces do NOT align). Grouping
  // of puts to producer-tile indices happens in simpleDMAChannelAllocation.
  // All L3 (shim) puts share one entry, placed after the on-device producers.
  // Single-producer flows keep numMM2SAllocs == 1.
  std::vector<allocation_info_t> MM2S_alloc;
  std::vector<Operation *> MM2S; // air::ChannelPuts (one entry per put op)
  air::MemorySpace S2MM_memspace;
  int numMM2SAllocs = 0;
  int numS2MMAllocs = 0;
  std::string
      memcpyResourceType; // The type of mechanism used for the memcpy op,
                          // including dma_stream, dma_packet, and cascade.
  // When the source channel carries the `keep_pkt_header` attribute, the kernel
  // writes the packet-header word itself and the resulting aie.packet_flow is
  // emitted with {keep_pkt_header = true} so the switchbox keeps (does not
  // strip) the header at the destination.
  bool keep_pkt_header = false;
  LogicalResult pushBackMemcpyOpToBundle(air::DmaMemcpyNdOp memcpyOp);
  LogicalResult pushBackMemcpyOpToBundle(air::ChannelGetOp memcpyOp);
  LogicalResult pushBackMemcpyOpToBundle(air::ChannelPutOp memcpyOp);
  LogicalResult pushBackMemcpyOpToBundle(air::ChannelInterface memcpyOp);
  // An npu_core_stream channel's end at a core's stream port
  // (air.channel.stream_get/put).
  LogicalResult pushBackCoreStreamEnd(Operation *end);
  MemcpyBundleAsFlow(air::DmaMemcpyNdOp dmaMemcpyOp);
  MemcpyBundleAsFlow(air::ChannelOp chan);
};

// v2: chain-lock allocation record for one shared L2 buffer.
//   cap_lock: capacity (init = pp_slots, the number of ping-pong buffer
//             instances). When pp_slots == 2 the cap admits two
//             concurrent stage-K writes (one per buffer) before blocking,
//             matching a shared-L2 2-slot producer-consumer pattern.
//   sig_locks: N init=0 locks shared across BOTH ping/pong buffer
//             instances. One per writer→writer (or reader→reader)
//             transition + the writer→reader (or reader→writer) handoff.
//             For fan-in (N writers + 1 reader): sig_locks[i] signals
//             "writer i done"; writer i+1 acquires sig_locks[i]; the
//             reader acquires sig_locks[N-1] and releases cap_lock.
//             For fan-out (1 writer + N readers): sig_locks[0] signals
//             "writer done"; reader 0 acquires sig_locks[0]; reader i+1
//             acquires sig_locks[i+1] released by reader i; the last
//             reader releases cap_lock.
//   primary_buf / twin_buf: the two ping-pong buffer instances. When
//             pp_slots == 1, twin_buf is null and only primary_buf is
//             used. Both buffers share the cap_lock + sig_locks above.
//   pp_slots: 1 = single-buffer chain (no ping-pong overlap),
//             2 = 2-buffer ping-pong (default under v2).
struct ChainLockSet {
  AIE::LockOp cap_lock;
  SmallVector<AIE::LockOp> sig_locks;
  AIE::BufferOp primary_buf = nullptr;
  AIE::BufferOp twin_buf = nullptr;
  int n_writers = 0;
  int n_readers = 0;
  int pp_slots = 1;
  bool isFanIn() const { return n_writers > 1 && n_readers == 1; }
  bool isFanOut() const { return n_writers == 1 && n_readers > 1; }
};

// The number of DMA channels `tile` has in one direction: MM2S if `isMM2S`,
// else S2MM. A tile counts its DMA connections from the DMA's side, so MM2S
// channels are its destination connections and S2MM channels its sources, as
// mlir-aie's own DMA-channel verifier counts them.
int getNumTileDMAChannels(AIE::TileLike tile, bool isMM2S);

class DMAAllocator {

public:
  DMAAllocator() = delete;
  DMAAllocator(AIE::DeviceOp device, air::MemorySpace dmaMemorySpace)
      : device(device), dmaMemorySpace(dmaMemorySpace) {}

  FailureOr<allocation_info_t>
  lookupDMAAllocation(AIE::TileLike tile, air::MemcpyInterface &memcpyOp);
  std::optional<std::vector<Operation *>> channelOpsOn(AIE::TileLike tile,
                                                       Operation *op);
  FailureOr<std::pair<AIE::LockOp, AIE::LockOp>>
  getLockForDMA(air::MemcpyInterface &memcpyOp, AIE::TileLike tile,
                Operation *bufferOp, bool lockRaceConditionFix = false,
                bool lockRaceConditionFixV2 = false);
  FailureOr<allocation_info_t>
  allocNewDmaChannel(air::MemcpyInterface &memcpyOp, AIE::TileLike tile,
                     int chan, int col, int row, std::vector<int> dma_id);
  void sortMemcpyOps(std::vector<Operation *> dma_memcpy_ops);

  // v2: get-or-create the chain-lock allocation for a shared L2 buffer.
  // Allocates `cap_lock` + N signal locks on first call for `buf`; reuses
  // the cached set on subsequent calls. Returns failure if the buffer is
  // not a chain-lock candidate.
  FailureOr<ChainLockSet *> getOrCreateChainLockSet(AIE::BufferOp buf,
                                                    AIE::TileLike tile);

  // v2: promote a chain-lock set to 2-slot ping-pong. Records the twin buffer,
  // sets pp_slots = 2, and bumps cap_lock init to 2 together so the slot count
  // and buffer-instance count stay in sync.
  void activateChainPingPong(ChainLockSet &cls, AIE::BufferOp twin);

  // v2: pick the (acquire, release) lock pair for one BD's position in
  // the chain. `stage` is the per-direction stage index returned by
  // `computeStageIndexForMemcpyOp`.
  std::pair<AIE::LockOp, AIE::LockOp>
  pickChainBdLocks(const ChainLockSet &cls, AIE::DMAChannelDir dir, int stage);

protected:
  AIE::DeviceOp device;
  air::MemorySpace dmaMemorySpace;

public:
  std::vector<allocation_info_t> mm2s_allocs, s2mm_allocs;
  std::vector<std::tuple<Operation *, air::ChannelOp, AIE::DMAChannel,
                         AIE::LockOp, AIE::LockOp>>
      lock_allocation_list;
  DenseMap<Value, std::pair<int, int>> passiveSideBufferUseCounters;
  // Memtile buffers moved by one transfer on one side and several on the
  // other, filled by generateDmaBdProgram. With a lock pair per transfer on
  // the other side, the one transfer holds all their lock pairs, and each lock
  // counts one transfer at a time (heldLockBuffers). Otherwise the buffer keeps
  // one counted lock pair (countedLockBuffers).
  DenseSet<Operation *> heldLockBuffers, countedLockBuffers;
  // v2: one chain-lock set per shared L2 buffer (keyed on aie.buffer op).
  DenseMap<Operation *, ChainLockSet> chain_lock_sets;

  // What getLockForDMA changes -- its allocations, the passive side's use
  // counters, chain-lock sets and lock ops -- so that lookups made only to
  // ask (do a chain's copies share their locks?) can be undone: they would
  // shift the pairs the real lookups get.
  struct LockCheckpoint {
    size_t numAllocations;
    DenseMap<Value, std::pair<int, int>> passiveSideBufferUseCounters;
    DenseSet<Operation *> chainLockBuffers;
    DenseSet<Operation *> locks;
  };
  LockCheckpoint checkpointLocks();
  void rollbackLocks(const LockCheckpoint &checkpoint);
};

class TileDMAAllocator : public DMAAllocator {

public:
  TileDMAAllocator(AIE::DeviceOp device)
      : DMAAllocator(device, air::MemorySpace::L1) {}

  // A very simple scheme to allocate channels for dma operations:
  //  <description>
  FailureOr<allocation_info_t>
  simpleDmaChannelAlloc(air::MemcpyInterface &memcpyOp, AIE::TileOp tile,
                        int chan = -1);

  FailureOr<AIE::BufferOp> getBuffer(uint64_t, AIE::TileOp tile,
                                     air::MemcpyInterface &memcpyOp);

  // Move one flow off any compute-tile S2MM chain whose BD ring cannot stay
  // in step with its per-dispatch packet arrivals, onto a spare channel of the
  // same tile, so both halves fold back into rings that match arrival. Chains
  // already in step are untouched, and a chain that cannot be repaired within
  // the tile's channel budget is reported rather than silently emitted.
  // `memcpy_flows` is updated in lockstep so the flows connected afterwards
  // target the channel the BDs moved to. Run after sortMemcpyOps, before flows
  // are connected.
  void repairS2MMChains(std::vector<MemcpyBundleAsFlow> &memcpy_flows);
  // Reject MM2S chains whose BD ring cannot stay in step with the transfers the
  // core actually issues. Diagnosis only, and by the time it runs the repairs
  // have had their turn: spreadCollapsedPacketChannels moves an MM2S flow onto
  // a spare channel where the tile has one, so what reaches here is a chain no
  // spare channel could fix. Moving a producer does change which physical port
  // its flows leave from, which is why the move is made before flows are
  // connected rather than after. Returns failure if any chain is rejected.
  LogicalResult verifyMM2SChains();

  // Move every S2MM transfer of `decl` on (`tile`, `chan`) to a free S2MM
  // channel of the tile, keeping the order flows are created in. Returns
  // false, changing nothing, if the tile has no free S2MM channel.
  bool moveS2MMFlowToFreeChannel(Operation *decl, Operation *tile, int chan,
                                 std::vector<MemcpyBundleAsFlow> &memcpy_flows);
  // Whether `tile` has a free S2MM channel.
  bool hasFreeS2MMChannel(Operation *tile);

  // Separate the flows sharing a compute-tile DMA channel where sharing it is
  // unsound. Applies to BOTH directions -- the pass walks mm2s_allocs and
  // s2mm_allocs alike, since a ring is walked in order whichever way the data
  // moves. The compute-tile twin of
  // ShimDMAAllocator::spreadCollapsedPacketChannels, against the same bug in
  // the same shape: simpleDmaChannelAlloc's packet-reuse branch fires BEFORE
  // the free-channel search below it, and its fallback counts ALLOCATIONS
  // rather than occupied channels, so a core ends up with several flows queued
  // on channel 0 while channel 1 sits idle.
  //
  // Most such collapse is harmless and worth keeping: several flows on one
  // channel is how the emitter folds a repeating chain into one BD with a
  // repeat count. A channel is ONE BD ring walked strictly in order, and a
  // packet header steers a transfer to the tile without choosing which BD
  // receives it, so sharing is sound exactly when something fixes the arrival
  // order. Three things can, and only their absence breaks a ring up:
  //
  //   - one switching kind. A switchbox port is statically connected OR
  //     packet-arbitrated, never both, and a channel is one port.
  //   - a ROUND-ROBIN ring: every flow owning exactly one BD of the repeating
  //     unit, so a flow's k-th transfer always meets that same BD however the
  //     arrivals interleave. This is why an AIR matmul's A and B legs may
  //     share one.
  //   - a single producer, whose own BD order fixes the arrival order.
  //
  // The repair is a free channel of the tile, one already carrying the same
  // switching kind, or -- for unsynchronised producers -- a partition by
  // producer. See the .cpp for what counts as immovable and for how the
  // partition merges when producers outnumber channels.
  //
  // Runs after repairS2MMChains, which answers a sharper question about the
  // same chains and should not have its answer overwritten, and before
  // verifyMM2SChains, so what that check refuses is only what no spare channel
  // could fix.
  void
  spreadCollapsedPacketChannels(std::vector<MemcpyBundleAsFlow> &memcpy_flows);
};

class ShimDMAAllocator : public DMAAllocator {

public:
  // Per-direction shim DMA channel counts, from the target model; the two
  // directions can differ.
  // They cap how many channels AIR may pack onto one shim LTO before opening
  // a new LTO; aie-place-tiles (with merge-ltos=false) then maps each LTO
  // to its own physical shim col.
  int shim_mm2s_channels;
  int shim_s2mm_channels;

  ShimDMAAllocator(AIE::DeviceOp device);

  // Allocate a new shim DMA channel. The shim tile is emitted as an
  // unconstrained aie.logical_tile<ShimNOCTile>(?, ?). aie-place-tiles
  // assigns the physical column from flow adjacency to placed core peers.
  // `otherSide` is the LTO (or physical tile) at the OTHER end of the flow
  // (memtile or core); its Operation* identity is the bucket key used to
  // group shim allocations so flows targeting distinct far-side LTOs land
  // on distinct shim LTOs. col/row are kept for airrt metadata only and
  // may be -1 when otherSide is an unhinted LTO.
  FailureOr<allocation_info_t>
  allocNewDmaChannel(air::MemcpyInterface &memcpyOp, AIE::TileLike otherSide,
                     int col, int row, std::vector<Operation *> &dma_ops);

  FailureOr<allocation_info_t>
  allocNewDmaChannel(air::MemcpyInterface &memcpyOp,
                     allocation_info_t existing_alloc,
                     std::vector<Operation *> &dma_ops);

  FailureOr<AIE::ExternalBufferOp> getBuffer(uint64_t &BufferId,
                                             AIE::TileOp tile,
                                             air::MemcpyInterface &memcpyOp);

  FailureOr<air::allocation_info_t>
  foundFlowReuseOpportunity(std::vector<MemcpyBundleAsFlow> memcpy_flows,
                            air::allocation_info_t alloc, bool isMM2S);

  // Undo packet-flow collapse that the allocator applied while the shim tile
  // still had a free channel in that direction.
  //
  // Packet multiplexing exists to let a tile carry MORE flows than it has
  // physical channels. The allocator applies it as a FIRST choice instead: the
  // packet-reuse branch in allocNewDmaChannel reuses any existing packet
  // channel in the bucket before the free-channel search below it ever runs.
  // So a shim can end up with four flows queued on MM2S 0 and MM2S 1 idle --
  // no capacity was gained, and the flows are needlessly squeezed through one
  // switchbox slave port, which costs the pathfinder the port diversity it
  // needs to route same-id convergent groups elsewhere on the column.
  //
  // This runs after allocation, in the spirit of TileDMAAllocator::
  // repairS2MMChains: leave the streaming allocator's order-independent
  // decisions alone, then redistribute. Flows are peeled off over-subscribed
  // channels onto free ones, lowest free channel first, until each channel
  // holds one logical flow or the tile runs out. Collapse that is LOAD-BEARING
  // is never undone: sub-channels of one bundled decl are a single logical
  // transfer, broadcasts rely on fan-out from one port, and pinned or
  // dedicated flows already state where they belong.
  //
  // `memcpy_flows` is updated in lockstep -- the bundles carry their own copy
  // of the allocation and the flows are connected from that copy, so leaving
  // it behind would route packets to the channel the BDs just left.
  //
  // A flow moved to another channel is a second producer for every in-order
  // S2MM ring it shares with the flows left behind, and the ring's order no
  // longer fixes which buffer a packet lands in. So such a ring is first split
  // by producer, the moved flow onto a free S2MM channel of its tile
  // (`tileAlloc`); where that is not possible, the flow is not moved.
  void
  spreadCollapsedPacketChannels(std::vector<MemcpyBundleAsFlow> &memcpy_flows,
                                TileDMAAllocator &tileAlloc);
};

class MemTileDMAAllocator : public DMAAllocator {

public:
  std::vector<int> memtile_dma_columns;

  MemTileDMAAllocator(AIE::DeviceOp device);

  // fromShim: the S2MM receives a flow from a shim (L3) channel.
  FailureOr<allocation_info_t>
  simpleDmaChannelAlloc(air::MemcpyInterface &memcpyOp, int chan = -1,
                        bool fromShim = false);
  FailureOr<allocation_info_t>
  simpleDmaChannelAlloc(air::MemcpyInterface &memcpyOp,
                        allocation_info_t &existing_alloc);

  // Shim-fed S2MM channels allocated so far, per memtile.
  llvm::DenseMap<Operation *, int> shimFedS2MM;

  // tile derived from memcpyOp's buffer; param kept for signature uniformity.
  FailureOr<AIE::BufferOp> getBuffer(uint64_t, AIE::TileOp tile,
                                     air::MemcpyInterface &memcpyOp);

  FailureOr<air::allocation_info_t>
  foundFlowReuseOpportunity(std::vector<MemcpyBundleAsFlow> memcpy_flows,
                            air::allocation_info_t alloc, bool isMM2S);
};

class CascadeAllocator {

public:
  CascadeAllocator() = delete;
  CascadeAllocator(AIE::DeviceOp device)
      : device(device), dmaMemorySpace(air::MemorySpace::L1) {}
  FailureOr<allocation_info_t> coreCascadeAlloc(air::MemcpyInterface &memcpyOp);
  FailureOr<allocation_info_t> allocNewCascade(air::MemcpyInterface &memcpyOp,
                                               AIE::TileOp tile);

  // tile derived from memcpyOp's buffer; param kept for signature uniformity.
  FailureOr<AIE::BufferOp> getBuffer(uint64_t, AIE::TileOp tile,
                                     air::MemcpyInterface &memcpyOp);

protected:
  AIE::DeviceOp device;
  air::MemorySpace dmaMemorySpace;

public:
  std::vector<allocation_info_t> cascade_put_allocs, cascade_get_allocs;
};

// Ports of a core's own stream interface, for the herd-side ends of
// "npu_core_stream" channels. dma_channel.channel of an allocation is the
// stream port; the core gets no DMA channel, buffer descriptor or lock.
class CoreStreamAllocator {
public:
  CoreStreamAllocator() = delete;
  CoreStreamAllocator(AIE::DeviceOp device) : device(device) {}
  FailureOr<allocation_info_t> alloc(Operation *end);

protected:
  AIE::DeviceOp device;

public:
  std::vector<allocation_info_t> put_allocs, get_allocs;
};

LogicalResult simpleDMAChannelAllocation(
    std::vector<MemcpyBundleAsFlow> &memcpy_flows,
    ShimDMAAllocator &shim_dma_alloc, MemTileDMAAllocator &memtile_dma_alloc,
    TileDMAAllocator &tile_dma_alloc, air::CascadeAllocator &core_cascade_alloc,
    air::CoreStreamAllocator &core_stream_alloc);

// Shared-MM2S packet flow ordering. Receiver mem chain + core follow
// herd-source order; sender pkt_ids + dispatch order must too. Call
// sortPacketShimFlowsByReceiverOrder before simpleDMAChannelAllocation,
// reorderL3PacketPutsByFlowOrder after.
bool isPacketShimFlow(const MemcpyBundleAsFlow &f);
void sortPacketShimFlowsByReceiverOrder(
    std::vector<MemcpyBundleAsFlow> &memcpy_flows, AIE::DeviceOp aie_device);
void reorderL3PacketPutsByFlowOrder(
    AIE::DeviceOp aie_device,
    const std::vector<MemcpyBundleAsFlow> &memcpy_flows);
// Reject DMA port sharing the switchbox cannot carry, once every channel is
// allocated. A port is either circuit- or packet-switched, never both. A
// circuit-switched source port sends everything it streams down every route
// leaving it, so flows sharing one must go to the same destinations; and a
// circuit-switched destination port takes one source. Two distinct logical
// tiles not yet placed may still share a physical tile, so only conflicts that
// hold wherever they are placed are rejected. Two flows that both carry
// air.tile_dma_channel may still share a circuit source; the other two rules
// are hardware limits a pin cannot override.
LogicalResult
verifyDmaPortSharing(std::vector<MemcpyBundleAsFlow> &memcpy_flows);

} // namespace air
} // namespace xilinx

#endif // AIR_TO_AIE_SCHEDULING_UTILS_H
