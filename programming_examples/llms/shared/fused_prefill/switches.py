# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Devices that share one hardware context, and the switches between them.

A model's prefill runs on more than one device: its fused prefill device (build.py) and, for a MoE model, the
shared experts device (shared/moe/experts.py). With a hardware context per device, every move from one to the other
is a hardware-context switch (about 3 ms on NPU2, twice a layer). Instead, the devices share the fused prefill
device's context: the array holds one device at a time, and a switch rewrites it from one to the other with register
writes, without a PDI load:

    aiex.npu.write_teardown @from {resident}
    aiex.npu.write_config @to

(mlir-aie: the teardown undoes the configuration the array holds when the sequence starts, the write_config writes
the next one). build() writes one such instruction stream per ordered pair of devices into BUILD_DIR/switches/; the
engine runs it as a run of the context's kernel before the first run of the other device.

Each device is taken as aiecc configures it: aiecc's configure sequence of the device's lowered module
(<name>.npu.mlir, kept by build.py), whose cores name their ELF files.
"""

import itertools
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

SWITCHES = "switches"


def _configured(device_dir, name, work):
    """aiecc's configure module of device_dir's lowered device (its cores' ELFs in work), as text."""
    npu = Path(device_dir) / f"{name}.npu.mlir"
    work.mkdir(parents=True)
    for o in Path(device_dir).glob("*.o"):
        os.symlink(o.resolve(), work / o.name)
    shutil.copy(npu, work / npu.name)
    subprocess.run(
        [
            shutil.which("aiecc"),
            "--peano",
            os.environ["PEANO_INSTALL_DIR"],
            "--no-progress",
            "--tmpdir=prj",
            "--get-txn",
            "--txn-name=configure.mlir",
            npu.name,
        ],
        cwd=work,
        check=True,
        capture_output=True,
    )
    return (work / "configure.mlir").read_text()


def _device(text, name):
    """The aie.device of aiecc's configure module `text` that holds cores, renamed `name`, as generic text (its
    attributes printed in place, so the devices of several modules can share one)."""
    import aie.dialects.aie  # noqa: F401  (registers the dialects)
    import aie.dialects.aiex  # noqa: F401
    from aie._mlir_libs import get_dialect_registry
    from aie.ir import Context, Module, StringAttr

    with Context() as ctx:
        ctx.append_dialect_registry(get_dialect_registry())
        ctx.load_all_available_dialects()
        mod = Module.parse(text)
        devices = [
            op
            for op in mod.body.operations
            if op.operation.name == "aie.device"
            and any(o.operation.name == "aie.core" for o in op.regions[0].blocks[0])
        ]
        assert len(devices) == 1, f"{len(devices)} devices with cores"
        dev = devices[0]
        dev.attributes["sym_name"] = StringAttr.get(name)
        return dev.operation.get_asm(print_generic_op_form=True)


def build(base, guests):
    """Write the switches between the device in `base` (a build dir: its xclbin makes the context) and each device
    in `guests` ({name: build dir}), both ways, into base/switches/, and their index switches.json:
    {"<from>_then_<to>": file}. The devices are named "base" and the guests' names."""
    base = Path(base)
    out = base / SWITCHES
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    devices = {"base": base, **{n: Path(d) for n, d in guests.items()}}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        texts = {
            n: _device(_configured(d, "fused_prefill", Path(tmp) / n), n)
            for n, d in devices.items()
        }
        seqs = []
        pairs = list(itertools.permutations(devices, 2))
        for a, b in pairs:
            seqs.append(f"""    aie.runtime_sequence @{a}_then_{b}() {{
      aiex.npu.write_teardown @{a} {{resident}}
      aiex.npu.write_config @{b}
    }}""")
        main = "  aie.device(npu2) @main {\n" + "\n".join(seqs) + "\n  }\n"
        mlir = Path(tmp) / "switches.mlir"
        mlir.write_text("module {\n" + "\n".join(texts.values()) + "\n" + main + "}\n")
        index = {}
        for a, b in pairs:
            name = f"{a}_then_{b}"
            subprocess.run(
                [
                    shutil.which("aie-translate"),
                    "--aie-npu-to-binary",
                    "--aie-output-binary",
                    "--aie-device-name=main",
                    f"--aie-sequence-name={name}",
                    str(mlir),
                    "-o",
                    str(out / f"{name}.txn"),
                ],
                check=True,
                capture_output=True,
            )
            index[name] = f"{name}.txn"
    (out / "switches.json").write_text(json.dumps(index, indent=1))
    return index
