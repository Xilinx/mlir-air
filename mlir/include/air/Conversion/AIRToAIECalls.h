//===- AIRToAIECalls.h ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// What air-to-aie and air-to-aie-direct lower alike: how a core calls an
// external kernel, an L1 buffer several cores share, and a transfer a core
// starts (air.channel.issue).
//
//===----------------------------------------------------------------------===//

#ifndef AIR_TO_AIE_CALLS_H
#define AIR_TO_AIE_CALLS_H

#include "air/Dialect/AIR/AIRDialect.h"

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/ADT/SmallSet.h"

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

/// A DMA that sends a shared L1 buffer, the put not being in the cores' code
/// (as air-to-aie-direct lowers a core's put): the cores that write the
/// buffer hand it to the DMA as to a reader core, each taking `prod` before
/// its writes and giving `cons` after them, and each of the DMA's BDs takes
/// `count` of `cons` and gives as many of `prod`. `locked` is set when the
/// cores' accesses take locks; `prod` and `cons` when they are these.
struct SharedL1Dma {
  bool locked = false;
  AIE::LockOp prod, cons;
  int64_t count = 0;
};

/// An L1 buffer, defined outside the cores `coreOps` and used in them, made
/// one aie.buffer on a tile whose memory every one of them reaches; their
/// accesses are ordered with locks on that tile. Fails, with an error on the
/// buffer's defining op, when no tile or lock protocol fits. `id` numbers
/// the buffers made. With `owner`, the buffer goes on that tile (the cores'
/// own, whose DMA moves it) or nowhere; `created` is set to the buffer.
/// Without `warn`, a buffer only written or only read is not warned of.
/// With `dma`, the owner's DMA moves the buffer though the cores' code does
/// not say so (see SharedL1Dma).
mlir::LogicalResult lowerSharedL1Buffer(
    mlir::Value memref, const llvm::SmallSet<AIE::CoreOp, 2> &coreOps,
    uint64_t &id, AIE::TileOp owner = nullptr, AIE::BufferOp *created = nullptr,
    bool warn = true, SharedL1Dma *dma = nullptr);

/// An L1 buffer allocated outside a herd, which each core of the herd uses
/// through subviews at constant offsets in its leading dimensions, size 1
/// there: the core's slice of a buffer partitioned by tile index. Gives the
/// core's copy `buf` -- the result of `alloc`, a memref.alloc, the air.execute
/// around one, or the core's own aie.buffer -- only that slice, the leading
/// dimensions at size 1 and the subviews' offsets there at 0. The rest of the
/// buffer is never touched by the core, so its copy need not hold it. Leaves
/// the copy whole when any use is not such a subview in `core`, or a
/// subview's user could not take the subview's new layout.
void narrowCoreCopyToSlice(AIE::CoreOp core, mlir::Operation *alloc,
                           mlir::Value buf);

/// Checks the bank requests (aie.mem_bank on an alloc) before anything is
/// lowered: the bank is a non-negative i32 on a core's L1 alloc. A buffer that
/// a core-started DMA moves is placed at a fixed address, and with
/// use-objectfifo the objectfifo allocates the channel's buffers itself, so
/// neither can take a bank. Emits an error and fails on a request it refuses.
mlir::LogicalResult diagnoseMemBankRequests(mlir::ModuleOp module,
                                            bool useObjFifo);

/// Clones `orig`, a function the module defines and `core` calls, into
/// `device`, with the functions and globals it refers to.
mlir::FailureOr<mlir::func::FuncOp> cloneDefinedCallee(AIE::DeviceOp device,
                                                       AIE::CoreOp core,
                                                       mlir::func::FuncOp orig);

/// Inlines the air.execute bodies in `region`, and drops the async tokens
/// its scf loops carry.
void lowerAirExecuteIn(mlir::Region &region, const AIE::AIETargetModel &tm,
                       bool canonicalizeChannels);
void lowerScfAirTokensIn(mlir::Region &region);

/// Drops llvm.noalias from the memref arguments of `fn` that `call` does not
/// show to be disjoint from its other memref arguments.
void narrowNoAlias(mlir::func::CallOp call, mlir::func::FuncOp fn);

/// The device's copy of the constant `global`, which `user` in a core reads:
/// one already there, or a new private constant named apart from the
/// device's and the module's symbols. Fails, with an error on `user`, when
/// `global` is not a constant with an initial value.
mlir::FailureOr<mlir::memref::GlobalOp>
copyConstantGlobal(AIE::DeviceOp device, mlir::memref::GlobalOp global,
                   mlir::Operation *user);

/// Outlines the compute regions of the cores in `device` that bind to
/// nothing per core into functions, one per set of equivalent regions that
/// more than one core (or call) runs, named __air_core_compute_shared_<n>
/// with n counted from `shared`. A function a core calls more than once is
/// kept out of line, so that its frame is not part of the core's.
void shareCoreComputeInDevice(AIE::DeviceOp device, unsigned &shared);

/// Packet flows from the trace port of every core and memtile in `device`,
/// or of the cores `traceTiles` lists (col:row), to its column's shim DMA
/// S2MM 1, with ids from `nextId`.
mlir::LogicalResult
createTracePacketFlows(AIE::DeviceOp device,
                       llvm::ArrayRef<std::string> traceTiles,
                       llvm::function_ref<int()> nextId);

/// Writes, at the start of every runtime sequence in `module`, the trace
/// configuration of each trace packet flow's source tile and the shim BD
/// that drains it into the trace buffer: `traceSize` bytes split over the
/// columns, from `traceOffset`. Shim BD ids are taken from
/// `firstBd(device, col)` downward, or from the last.
mlir::LogicalResult insertTraceConfig(
    mlir::ModuleOp module, int64_t traceSize, int64_t traceOffset,
    llvm::function_ref<int(AIE::DeviceOp, int)> firstBd = nullptr);

/// What an issuing core is given: two control buffers, their locks, the
/// semaphore the host releases once per armed BD, and a control and a reply
/// packet flow per shim tile it starts transfers on.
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
  llvm::DenseMap<mlir::Value, std::pair<int, int>> targetPackets;
};

/// Sets up `core` to send control packets: free DMA channels on its tile,
/// the control buffers and locks, and their descriptors in its aie.mem. A
/// core that only patches on-chip descriptors (`onChip`) needs no replies.
mlir::FailureOr<DeviceIssueCore> setUpDeviceIssueCore(AIE::CoreOp core,
                                                      bool onChip);

/// Replaces `issue`, in a core, with the core's side of starting BD `bdId` on
/// MM2S `channel` of a shim tile, through packet `ctrlPkt` and reply
/// `replyPkt`.
void lowerDeviceIssue(ChannelIssueOp issue, DeviceIssueCore &ic, int channel,
                      uint32_t bdId, uint32_t ctrlPkt, uint32_t replyPkt,
                      mlir::Type elemType, bool reused, bool token);

/// Replaces `issue`, in a core, with the core's side of starting BD `bdId` on
/// `channel` of a memtile or core tile laid out as (col, row): it writes
/// `word`, the BD's address word, with the issue's offset added.
void lowerOnChipIssue(ChannelIssueOp issue, DeviceIssueCore &ic, int col,
                      int row, AIE::DMAChannelDir dir, int channel,
                      uint32_t bdId, uint32_t ctrlPkt, uint32_t word,
                      mlir::Type elemType);

} // namespace air
} // namespace xilinx

#endif // AIR_TO_AIE_CALLS_H
