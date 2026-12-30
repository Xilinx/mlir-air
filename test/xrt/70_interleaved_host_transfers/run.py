# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Host buffers sent in turn on one channel.
#
# Each trip of a host loop sends a block of each of NBUF buffers on one
# channel, one after another, each block starting LEN elements further into its
# buffer than the trip before. The core receives the blocks in the order the
# channel delivers them and sends each on to the host, so the output is that
# order: block 0 of every buffer, then block 1 of every buffer, and so on.
#
# The loop is issued as one task, the buffers' descriptors chained and the
# chain run once per trip. Run apart, each buffer's descriptor would send all
# of its blocks before the next buffer's, and the output would not interleave.

import argparse

import numpy as np

from air.ir import *
from air.dialects.air import *
from air.dialects import arith
from air.dialects.memref import AllocOp, DeallocOp, load, store
from air.dialects.func import FuncOp
from air.dialects.scf import for_, yield_
from air.backend.xrt_runner import XRTRunner, type_mapper

range_ = for_

LEN = 64
TRIPS = 8

INOUT_DATATYPE = np.int32


@module_builder
def build_module(nbuf):
    xrt_dtype = type_mapper(INOUT_DATATYPE)
    l3_in_type = MemRefType.get([TRIPS * LEN], xrt_dtype)
    l3_out_type = MemRefType.get([nbuf * TRIPS * LEN], xrt_dtype)
    l1_type = MemRefType.get(
        [LEN], xrt_dtype, memory_space=IntegerAttr.get(T.i32(), MemorySpace.L1)
    )

    Channel("In")
    Channel("Out")

    @FuncOp.from_py_func(*([l3_in_type] * nbuf), l3_out_type)
    def interleaved_host_transfers(*args):

        @launch(operands=list(args))
        def launch_body(*l3):
            ins, l3_y = l3[:-1], l3[-1]
            start = WaitAllOp(AsyncTokenType.get(), [])
            for k, tok, _ in range_(TRIPS, iter_args=[start.async_token]):
                off = arith.muli(k, arith.ConstantOp.create_index(LEN))
                for buf in ins:
                    put = ChannelPut(
                        "In",
                        buf,
                        offsets=[off],
                        sizes=[LEN],
                        strides=[1],
                        async_token=AsyncTokenType.get(),
                        async_dependencies=[tok],
                    )
                    tok = put.async_token
                yield_([tok])

            @segment(name="seg")
            def segment_body():

                @herd(name="fwd", sizes=[1, 1])
                def herd_body(tx, ty, sx, sy):
                    blk = AllocOp(l1_type, [], [])
                    sent = AllocOp(l1_type, [], [])
                    for _ in range_(nbuf * TRIPS):
                        ChannelGet("In", blk)
                        for i in range_(LEN):
                            store(load(blk, [i]), sent, [i])
                            yield_([])
                        ChannelPut("Out", sent)
                        yield_([])
                    DeallocOp(blk)
                    DeallocOp(sent)

            for i in range_(nbuf * TRIPS):
                off = arith.muli(i, arith.ConstantOp.create_index(LEN))
                ChannelGet("Out", l3_y, offsets=[off], sizes=[LEN], strides=[1])
                yield_([])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Host buffers sent in turn on one channel",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("-p", "--print-module-only", action="store_true")
    parser.add_argument("--buffers", type=int, default=2)
    parser.add_argument(
        "--output-format",
        type=str,
        choices=["xclbin", "elf"],
        default="xclbin",
        dest="output_format",
    )
    args = parser.parse_args()

    mlir_module = build_module(args.buffers)
    if args.print_module_only:
        print(mlir_module)
        exit(0)

    inputs = [
        np.arange(TRIPS * LEN, dtype=INOUT_DATATYPE) + 10000 * (b + 1)
        for b in range(args.buffers)
    ]
    expected = np.concatenate(
        [
            inputs[b][k * LEN : (k + 1) * LEN]
            for k in range(TRIPS)
            for b in range(args.buffers)
        ]
    )

    runner = XRTRunner(
        verbose=args.verbose,
        output_format=args.output_format,
        instance_name="interleaved_host_transfers",
    )
    exit(
        runner.run_test(
            mlir_module,
            inputs=inputs,
            expected_outputs=[expected],
        )
    )
