// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// RUN: air-opt %s | air-opt | FileCheck %s --check-prefix=ROUNDTRIP
// RUN: air-opt %s -symbol-dce | FileCheck %s --check-prefix=DCE

// Symbol visibility must survive printing and control whether an unused
// channel can be removed through the SymbolOpInterface.
// ROUNDTRIP: air.channel @public_channel []
// ROUNDTRIP: air.channel @private_channel [] {sym_visibility = "private"}
// ROUNDTRIP: air.channel @nested_channel [] {sym_visibility = "nested"}
// DCE: air.channel @public_channel []
// DCE-NOT: air.channel
air.channel @public_channel []
air.channel @private_channel [] {sym_visibility = "private"}
air.channel @nested_channel [] {sym_visibility = "nested"}
