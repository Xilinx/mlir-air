// Copyright (C) 2023, Xilinx Inc. All rights reserved.
// Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#include "air/Util/DirectedAdjacencyMap.h"

#include "llvm/Support/ErrorHandling.h"

namespace xilinx {
namespace air {

using VertexId = DirectedAdjacencyMap::VertexId;

void DirectedAdjacencyMap::addEdge(VertexId src, VertexId dst) {
  if (src >= numVertices() || dst >= numVertices())
    llvm::reportFatalInternalError("DirectedAdjacencyMap: no such vertex");
  fwdEdges[src].insert(dst);
  bwdEdges[dst].insert(src);
}

void DirectedAdjacencyMap::removeEdge(VertexId src, VertexId dst) {
  if (src >= numVertices() || dst >= numVertices()) {
    return;
  }
  if (fwdEdges[src].count(dst) > 0) {
    fwdEdges[src].erase(dst);
    bwdEdges[dst].erase(src);
  }
}

std::vector<VertexId> DirectedAdjacencyMap::getVertices() const {
  std::vector<VertexId> vs;
  vs.reserve(numVertices());
  for (uint64_t i = 0; i < numVertices(); ++i) {
    vs.push_back(i);
  }
  return vs;
}

} // namespace air
} // namespace xilinx
