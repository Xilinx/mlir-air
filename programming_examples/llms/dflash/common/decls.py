# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Module-scope declarations for the raw-bindings bodies of an air.api launch.

The graphs' bodies emit raw air.dialects ops at the trace's insertion point,
inside the launch; channels and kernels have to be declared at module scope.
"""

from air import api as air_api
from air.api._trace import active_trace


def channel(name, size=None, broadcast_shape=None, channel_type=None):
    """Declare channel `name` at module scope and return its air.channel op."""
    air_api.channel(
        name, size=size, broadcast_shape=broadcast_shape, channel_type=channel_type
    ).declare()
    return next(
        op
        for op in active_trace().module.body.operations
        if op.operation.name == "air.channel"
        and op.operation.attributes["sym_name"].value == name
    )


def extern(name, signature, link_with, link_with_mode=None):
    """Declare kernel `name` at module scope and return its func.func."""
    return air_api.extern(
        name,
        signature=signature,
        link_with=link_with,
        link_with_mode=link_with_mode,
        emit_c_interface=False,
    ).decl
