//===- AIRCtrlPktShimSharing.cpp --------------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Lets the control packets of aiecc --load-pdi-to-ctrl-pkt share the shim
// input channels of a lowered design; see the pass description in Passes.td.
//
//===----------------------------------------------------------------------===//

#include "air/Conversion/AIRRtToNpuPass.h"

#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEPacketIdSpace.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"

using namespace mlir;
using namespace xilinx;

namespace xilinx {

#define GEN_PASS_DECL_AIRCTRLPKTSHIMSHARING
#define GEN_PASS_DEF_AIRCTRLPKTSHIMSHARING
#include "air/Conversion/Passes.h.inc"

namespace {

// The attribute aie-generate-column-control-overlay puts on what it creates.
constexpr StringLiteral overlayMark = "aie.is_ctrl_pkt_overlay";

// The DMA programs of `tile`.
SmallVector<Operation *> receivingPrograms(AIE::DeviceOp device,
                                           AIE::TileOp tile) {
  SmallVector<Operation *> programs;
  for (auto mem : device.getOps<AIE::MemOp>())
    if (mem.getTile() == tile.getResult())
      programs.push_back(mem);
  for (auto mem : device.getOps<AIE::MemTileDMAOp>())
    if (mem.getTile() == tile.getResult())
      programs.push_back(mem);
  return programs;
}

// The S2MM aie.dma_start of the DMA program of `tile` on `channel`, or null
// when there is none or more than one.
AIE::DMAStartOp findReceiver(AIE::DeviceOp device, AIE::TileOp tile,
                             int channel) {
  AIE::DMAStartOp found;
  int count = 0;
  auto scan = [&](Operation *program) {
    program->walk([&](AIE::DMAStartOp start) {
      if (start.getChannelDir() != AIE::DMAChannelDir::S2MM)
        return;
      auto index = dyn_cast<IntegerAttr>(start.getChannelAttr());
      if (!index || index.getInt() != channel)
        return;
      found = start;
      ++count;
    });
  };
  for (Operation *program : receivingPrograms(device, tile))
    scan(program);
  return count == 1 ? found : AIE::DMAStartOp();
}

// Whether the host programs `tile`'s S2MM `channel`: a host chain (see
// air-to-aie), whose BDs the runtime sequence writes as a task, so no
// aie.dma_start of the tile's DMA program names the channel.
bool hostProgrammed(AIE::DeviceOp device, AIE::TileOp tile, int channel) {
  bool found = false;
  device.walk([&](AIEX::DMAConfigureTaskOp task) {
    found |= task.getTile() == tile.getResult() &&
             task.getDirection() == AIE::DMAChannelDir::S2MM &&
             static_cast<int>(task.getChannel()) == channel;
  });
  return found;
}

// The shim inputs of one MM2S channel: its allocations and the circuits or
// the packet flows out of it.
struct ShimChannel {
  SmallVector<AIE::ShimDMAAllocationOp> allocs;
  SmallVector<AIE::FlowOp> flows;
  SmallVector<AIE::PacketFlowOp> packetFlows;
};

// A receiving DMA channel, named by the tile op and channel index.
using RxKey = std::pair<Operation *, int>;

// One route a shim channel becomes: its source allocation, packet id (none
// yet for a circuit) and receiving channels.
struct Route {
  AIE::ShimDMAAllocationOp alloc;
  std::optional<int> id; // the flow's packet id, none for a circuit
  SmallVector<RxKey> dests;
  int newId = -1; // the route's
};

// The packet ids the runtime tasks of allocation `name` stamp on their BDs.
llvm::SmallSetVector<int, 2> taskPacketIds(AIE::DeviceOp device,
                                           StringAttr name) {
  llvm::SmallSetVector<int, 2> ids;
  device.walk([&](AIEX::DMAConfigureTaskForOp task) {
    if (task.getAlloc().getLeafReference() != name)
      return;
    task.walk([&](AIE::DMABDOp bd) {
      if (auto packet = bd.getPacketAttr())
        if (auto id = packet.getPktId())
          ids.insert(*id);
    });
  });
  return ids;
}

// Whether a runtime task or a core issues transfers on `alloc` by its channel
// and BD ids (air.device_issue_*, air.host_issue_*), or anything but a runtime
// task names it: those keep their channel as it is.
bool boundToChannel(AIE::DeviceOp device, AIE::ShimDMAAllocationOp alloc) {
  auto uses = SymbolTable::getSymbolUses(alloc.getSymNameAttr(), device);
  if (!uses)
    return true;
  for (const SymbolTable::SymbolUse &use : *uses) {
    auto task = dyn_cast<AIEX::DMAConfigureTaskForOp>(use.getUser());
    if (!task)
      return true;
    for (NamedAttribute a : task->getAttrs())
      if (a.getName().getValue().starts_with("air.device_issue") ||
          a.getName().getValue().starts_with("air.host_issue"))
        return true;
  }
  return false;
}

// The routes `chan` becomes, or nothing when it cannot be rewritten: an
// allocation bound to its channel, one it cannot tell its packet flows apart
// by, a packet flow keeping its header, or a receiver that is not a DMA
// channel (one branch of a broadcast left behind would lose its framing).
std::optional<SmallVector<Route>> planRoutes(AIE::DeviceOp device,
                                             const ShimChannel &chan) {
  for (auto alloc : chan.allocs)
    if (boundToChannel(device, alloc))
      return std::nullopt;
  auto rx = [](Value tile, int channel) -> std::optional<RxKey> {
    if (auto op = tile.getDefiningOp<AIE::TileOp>())
      return RxKey{op, channel};
    return std::nullopt;
  };
  SmallVector<Route> routes;
  if (!chan.flows.empty()) {
    if (chan.allocs.size() != 1)
      return std::nullopt;
    Route r{chan.allocs.front(), std::nullopt, {}};
    for (auto flow : chan.flows) {
      if (flow.getDestBundle() != AIE::WireBundle::DMA)
        return std::nullopt;
      auto key = rx(flow.getDest(), flow.getDestChannel());
      if (!key)
        return std::nullopt;
      r.dests.push_back(*key);
    }
    routes.push_back(r);
    return routes;
  }
  for (auto flow : chan.packetFlows) {
    if (flow.getKeepPktHeader().value_or(false))
      return std::nullopt;
    int id = flow.getID();
    AIE::ShimDMAAllocationOp owner;
    for (auto alloc : chan.allocs) {
      if (!taskPacketIds(device, alloc.getSymNameAttr()).contains(id))
        continue;
      if (owner)
        return std::nullopt;
      owner = alloc;
    }
    if (!owner)
      return std::nullopt;
    Route r{owner, id, {}};
    for (auto dest : flow.getOps<AIE::PacketDestOp>()) {
      auto key = dest.getBundle() == AIE::WireBundle::DMA
                     ? rx(dest.getTile(), dest.getChannel())
                     : std::nullopt;
      if (!key)
        return std::nullopt;
      r.dests.push_back(*key);
    }
    routes.push_back(r);
  }
  return routes;
}

// Rewrites the shim inputs of `device` -- circuits and packet flows out of a
// shim MM2S channel -- as packet routes between named endpoints, each pinned
// to the channel it had. Adds the shim input endpoints made to `byColumn`.
LogicalResult
routeShimInputs(AIE::DeviceOp device,
                llvm::MapVector<int, SmallVector<StringAttr>> &byColumn) {
  MLIRContext *ctx = device.getContext();
  OpBuilder builder(ctx);
  auto dma = AIE::WireBundleAttr::get(ctx, AIE::WireBundle::DMA);
  llvm::MapVector<std::pair<Operation *, int64_t>, ShimChannel> channels;
  for (auto alloc : device.getOps<AIE::ShimDMAAllocationOp>()) {
    if (alloc.getChannelDir() != AIE::DMAChannelDir::MM2S || alloc.getPlio() ||
        alloc.getPacket())
      continue;
    auto tile = alloc.getTile().getDefiningOp<AIE::TileOp>();
    if (!tile || !tile.isShimNOCTile())
      continue;
    channels[{tile, alloc.getChannelIndex()}].allocs.push_back(alloc);
  }

  // Every stream into each receiving DMA channel.
  llvm::DenseMap<RxKey, int> streamsIn;
  auto arrive = [&](Value dest, int channel) {
    if (auto tile = dest.getDefiningOp<AIE::TileOp>())
      ++streamsIn[{tile, channel}];
  };
  for (auto flow : device.getOps<AIE::FlowOp>()) {
    if (flow.getDestBundle() == AIE::WireBundle::DMA)
      arrive(flow.getDest(), flow.getDestChannel());
    auto tile = flow.getSource().getDefiningOp<AIE::TileOp>();
    if (!tile || flow.getSourceBundle() != AIE::WireBundle::DMA ||
        !flow.getVias().empty())
      continue;
    auto it = channels.find({tile, flow.getSourceChannel()});
    if (it != channels.end())
      it->second.flows.push_back(flow);
  }
  for (auto flow : device.getOps<AIE::PacketFlowOp>()) {
    for (auto dest : flow.getOps<AIE::PacketDestOp>())
      if (dest.getBundle() == AIE::WireBundle::DMA)
        arrive(dest.getTile(), dest.getChannel());
    auto sources = flow.getOps<AIE::PacketSourceOp>();
    if (!llvm::hasSingleElement(sources))
      continue;
    AIE::PacketSourceOp source = *sources.begin();
    auto tile = source.getTile().getDefiningOp<AIE::TileOp>();
    if (!tile || source.getBundle() != AIE::WireBundle::DMA)
      continue;
    auto it = channels.find({tile, source.getChannel()});
    if (it != channels.end())
      it->second.packetFlows.push_back(flow);
  }

  // Plan every channel, then drop those with a receiving channel that also
  // takes a stream no plan rewrites, until none has: a receiving channel ends
  // up all routes or all flows. Dropping a channel can strand another that
  // shares a receiving channel with it, hence the loop.
  llvm::MapVector<std::pair<Operation *, int64_t>, SmallVector<Route>> plans;
  for (auto &[key, chan] : channels)
    if (chan.flows.empty() != chan.packetFlows.empty())
      if (auto routes = planRoutes(device, chan))
        plans[key] = std::move(*routes);
  llvm::DenseMap<RxKey, AIE::DMAStartOp> receivers;
  for (bool changed = true; changed;) {
    changed = false;
    llvm::DenseMap<RxKey, int> plannedIn;
    for (auto &[key, routes] : plans)
      for (Route &r : routes)
        for (RxKey d : r.dests)
          ++plannedIn[d];
    SmallVector<std::pair<Operation *, int64_t>> drop;
    for (auto &[key, routes] : plans) {
      bool ok = true;
      for (Route &r : routes)
        for (RxKey d : r.dests) {
          if (plannedIn[d] != streamsIn[d]) {
            ok = false;
            continue;
          }
          if (!receivers.count(d))
            receivers[d] =
                findReceiver(device, cast<AIE::TileOp>(d.first), d.second);
          // (a host chain's channel keeps its index: its route endpoint is
          // pinned to it, with no aie.dma_start to name it)
          ok &= bool(receivers[d]) ||
                hostProgrammed(device, cast<AIE::TileOp>(d.first), d.second);
        }
      if (!ok)
        drop.push_back(key);
    }
    for (auto &key : drop)
      plans.erase(key);
    changed = !drop.empty();
  }

  // Each route's packet id, settled before anything changes: a circuit takes
  // a free one, and so does a packet flow whose id a tile controller owns
  // under the control overlay.
  llvm::SmallDenseSet<int> controllerIds;
  for (auto &[tile, id] :
       device.getTargetModel().getTileToControllerIdMap(true))
    controllerIds.insert(id);
  AIE::PacketIdSpace ids(device, /*reserveControllerIds=*/true);
  for (auto &[key, routes] : plans)
    for (Route &r : routes)
      if (!r.id || controllerIds.contains(*r.id)) {
        std::optional<int> fresh = ids.takeLowestFrom(0);
        if (!fresh)
          return r.alloc.emitError(
              "no packet id left to route this shim input");
        r.newId = *fresh;
      } else {
        r.newId = *r.id;
      }

  auto pin = [&](int64_t channel) {
    return IntegerAttr::get(IntegerType::get(ctx, 32), channel);
  };
  llvm::DenseMap<RxKey, StringAttr> made;
  for (auto &[key, routes] : plans) {
    ShimChannel &chan = channels[key];
    for (auto alloc : chan.allocs) {
      builder.setInsertionPoint(alloc);
      AIE::RouteEndpointOp::create(
          builder, alloc.getLoc(), alloc.getSymNameAttr(), alloc.getTile(), dma,
          pin(alloc.getChannelIndex()), AIE::PacketInfoAttr(),
          alloc.getSymNameAttr(), alloc.getConsumedByAttr());
    }
    for (Route &r : routes) {
      auto packet = AIE::PacketInfoAttr::get(ctx, 0, r.newId);
      StringAttr name = r.alloc.getSymNameAttr();
      builder.setInsertionPoint(r.alloc);
      SmallVector<Attribute> dests;
      for (RxKey d : r.dests) {
        StringAttr &rxName = made[d];
        auto tile = cast<AIE::TileOp>(d.first);
        if (!rxName) {
          rxName = StringAttr::get(
              ctx, "air_shim_rx_" + std::to_string(tile.colIndex()) + "_" +
                       std::to_string(tile.rowIndex()) + "_" +
                       std::to_string(d.second));
          if (receivers[d])
            receivers[d].setChannelAttr(FlatSymbolRefAttr::get(rxName));
          AIE::RouteEndpointOp::create(
              builder, tile.getLoc(), rxName, tile.getResult(), dma,
              pin(d.second), AIE::PacketInfoAttr(), StringAttr(), ArrayAttr());
        }
        dests.push_back(FlatSymbolRefAttr::get(rxName));
        // A receiving BD that filters on the old id follows it, in the
        // tile's DMA program or in a host chain's task on the channel.
        if (r.id && *r.id != r.newId) {
          auto follow = [&](AIE::DMABDOp bd) {
            auto old = bd.getPacketAttr();
            if (old && old.getPktId() == r.id)
              bd.setPacketAttr(packet);
          };
          for (Operation *program : receivingPrograms(device, tile))
            program->walk(follow);
          device.walk([&](AIEX::DMAConfigureTaskOp task) {
            if (task.getTile() == tile.getResult() &&
                task.getDirection() == AIE::DMAChannelDir::S2MM &&
                static_cast<int>(task.getChannel()) == d.second)
              task.walk(follow);
          });
        }
      }
      AIE::RouteOp::create(builder, r.alloc.getLoc(),
                           builder.getArrayAttr({FlatSymbolRefAttr::get(name)}),
                           builder.getArrayAttr(dests), packet, UnitAttr());
      // The runtime tasks of the route's allocation stamp its header.
      device.walk([&](AIEX::DMAConfigureTaskForOp task) {
        if (task.getAlloc().getLeafReference() != name)
          return;
        task.walk([&](AIE::DMABDOp bd) {
          auto old = bd.getPacketAttr();
          if (!old || !old.getPktId() || old.getPktId() == r.id)
            bd.setPacketAttr(packet);
        });
      });
    }
    for (auto flow : chan.flows)
      flow.erase();
    for (auto flow : chan.packetFlows)
      flow.erase();
    auto &column = byColumn[cast<AIE::TileOp>(key.first).colIndex()];
    for (auto alloc : chan.allocs) {
      if (!llvm::is_contained(column, alloc.getSymNameAttr()))
        column.push_back(alloc.getSymNameAttr());
      alloc.erase();
    }
  }
  return success();
}

struct AIRCtrlPktShimSharingPass
    : public impl::AIRCtrlPktShimSharingBase<AIRCtrlPktShimSharingPass> {
  using AIRCtrlPktShimSharingBase::AIRCtrlPktShimSharingBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<AIE::AIEDialect, AIEX::AIEXDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    llvm::MapVector<int, SmallVector<StringAttr>> byColumn;
    for (auto device : module.getOps<AIE::DeviceOp>())
      if (failed(routeShimInputs(device, byColumn)))
        return signalPassFailure();

    AIE::AIEGenerateColumnControlOverlayOptions options;
    options.configuration = true;
    options.multicastSpan = clMulticastSpan;
    OpPassManager pm(ModuleOp::getOperationName());
    pm.addPass(AIE::createAIEGenerateColumnControlOverlayPass(options));
    if (failed(runPipeline(pm, module)))
      return signalPassFailure();

    // The overlay's control packets flow only while a configuration loads or
    // is torn down, the application's inputs only while a sequence runs.
    for (auto device : module.getOps<AIE::DeviceOp>())
      for (auto alloc : device.getOps<AIE::ShimDMAAllocationOp>()) {
        if (!alloc->hasAttr(overlayMark) ||
            alloc.getChannelDir() != AIE::DMAChannelDir::MM2S ||
            alloc->hasAttr("aie.shareable_with"))
          continue;
        auto tile = alloc.getTile().getDefiningOp<AIE::TileOp>();
        if (!tile)
          continue;
        auto it = byColumn.find(tile.colIndex());
        if (it == byColumn.end())
          continue;
        SmallVector<Attribute> names;
        for (StringAttr name : it->second)
          names.push_back(FlatSymbolRefAttr::get(name));
        alloc->setAttr("aie.shareable_with",
                       ArrayAttr::get(module.getContext(), names));
      }

    // Configured by control packets, the devices of several funcs can stay
    // configured between their dispatches.
    xilinx::airrt::addResidentSequences(module);
  }
};

} // namespace

namespace airrt {

std::unique_ptr<mlir::Pass> createAIRCtrlPktShimSharingPass() {
  return std::make_unique<AIRCtrlPktShimSharingPass>();
}

} // namespace airrt
} // namespace xilinx
