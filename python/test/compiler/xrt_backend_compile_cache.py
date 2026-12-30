# ./python/test/compiler/xrt_backend_compile_cache.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""XRTBackend reuses a build from AIR_COMPILE_CACHE only when every component
of its key matches, and rebuilds when any one of them changes.

aircc is replaced by a script that writes outputs derived from its input and
counts how often it ran, so no toolchain or device is needed.
"""

import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import air.backend.xrt as xrt
from air.backend import compile_cache
from air.backend.xrt import XRTBackend

work = Path(tempfile.mkdtemp())
os.chdir(work)
runs = work / "runs.txt"

fake = work / "fake_aircc"
fake.write_text(f"""#!{sys.executable}
import hashlib, os, sys
args = sys.argv[1:]
text = open("air.mlir").read() + " ".join(args)
for flag in ("-o", "-i", "--elf-name"):
    if flag in args:
        open(args[args.index(flag) + 1], "w").write(flag + hashlib.sha256(text.encode()).hexdigest())
if "--elf-name" in args:
    open("params.txt", "w").write("0\\n")
if "--emit-txn-cpp" in args:
    os.makedirs("air_project", exist_ok=True)
    for name in ("npu.air.txn.h", "npu.air.mlir"):
        open(os.path.join("air_project", name), "w").write(name + hashlib.sha256(text.encode()).hexdigest())
open("aircc_args.txt", "w").write("\\n".join(args))
for a in args:
    if a.startswith("--device-cache="):
        entry = os.path.join(a.split("=", 1)[1], hashlib.sha256(text.encode()).hexdigest())
        os.makedirs(entry, exist_ok=True)
        open(os.path.join(entry, "core.elf"), "w").write("elf")
        open(os.path.join(a.split("=", 1)[1], "link-expansion-0"), "w").write("ld.lld")
with open({str(runs)!r}, "a") as f:
    f.write("x")
""")
fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
xrt.resolve_tool = lambda name: fake

peano = work / "peano"
(peano / "bin").mkdir(parents=True)
for tool in ("clang", "clang++", "opt", "llc", "ld.lld"):
    (peano / "bin" / tool).write_text("peano-v1")
os.environ["PEANO_INSTALL_DIR"] = str(peano)

MODULE = 'module { func.func private @k() attributes {link_with = "k.o"} }'
Path("k.o").write_text("object-v1")


def build(module=MODULE, label=None, **options):
    before = runs.stat().st_size if runs.exists() else 0
    options.setdefault("target_device", "npu2")
    art = XRTBackend(**options).compile(module, "design")
    ran = (runs.stat().st_size if runs.exists() else 0) - before
    result = "ran aircc" if ran else "reused"
    print(f"{label}: {result}" if label else result)
    return art


# CHECK-LABEL: cache off
print("cache off")
# CHECK: ran aircc
build()
# CHECK: ran aircc
build()
# CHECK: device cache passed: False
print("device cache passed:", "--device-cache" in Path("aircc_args.txt").read_text())

cache = work / "cache"
os.environ["AIR_COMPILE_CACHE"] = str(cache)

# CHECK-LABEL: first build is stored, an identical one reused
print("first build is stored, an identical one reused")
# CHECK: ran aircc
build()
reference = Path("design.xclbin").read_text()
Path("design.xclbin").unlink()
# CHECK: compile cache hit
# CHECK: reused
build()
# CHECK: restored outputs match: True
print("restored outputs match:", Path("design.xclbin").read_text() == reference)
manifest = json.loads(next(cache.glob("??/*/manifest.json")).read_text())
# CHECK: components: format link_files module options toolchain
print("components:", " ".join(sorted(manifest["components"])))
# CHECK: peano recorded: True
print("peano recorded:", manifest["components"]["toolchain"]["peano"] is not None)
# CHECK: peano path not in key: True
print("peano path not in key:", str(peano) not in json.dumps(manifest["components"]))
# A missed build hands aiecc the cache's device dir, which is not in the key.
# CHECK: device cache passed: True
print(
    "device cache passed:",
    f"--device-cache={cache / 'devices'}" in Path("aircc_args.txt").read_text(),
)
# CHECK: device cache not in key: True
print("device cache not in key:", "device-cache" not in json.dumps(manifest))

# CHECK-LABEL: verbose output does not change the key
print("verbose output does not change the key")
# CHECK: reused
build(verbose=True)

# CHECK-LABEL: each component invalidates the entry
print("each component invalidates the entry")
# CHECK: module: ran aircc
build(module=MODULE.replace("@k", "@k2"), label="module")
# CHECK: options: ran aircc
build(stack_size=4096, label="options")
# CHECK: linked object: ran aircc
Path("k.o").write_text("object-v2")
build(label="linked object")
# CHECK: peano: ran aircc
(peano / "bin" / "llc").write_text("peano-v2")
build(label="peano")
# CHECK: registered dependency: ran aircc
compile_cache.TOOLCHAIN["new-dependency"] = lambda ctx: "v1"
build(label="registered dependency")
# CHECK: same again: reused
build(label="same again")

# CHECK-LABEL: a damaged entry is rebuilt, not restored, and then replaced
print("a damaged entry is rebuilt, not restored, and then replaced")
for blob in cache.glob("??/*/blobs/*"):
    blob.write_text("damaged")
# CHECK: ran aircc
build()
# CHECK: reused
build()

# CHECK-LABEL: unresolvable or unkeyable builds are never cached
print("unresolvable or unkeyable builds are never cached")
missing = MODULE.replace("k.o", "missing.o")
# CHECK: ran aircc
build(module=missing)
# CHECK: ran aircc
build(module=missing)
# CHECK: ran aircc
build(debug_ir=True)
# CHECK: ran aircc
build(debug_ir=True)
# A build the cache cannot keep whole still shares compiled cores.
# CHECK: debug-ir build gets device cache: True
print(
    "debug-ir build gets device cache:",
    f"--device-cache={cache / 'devices'}" in Path("aircc_args.txt").read_text(),
)
find_peano = xrt._find_peano_install_dir
xrt._find_peano_install_dir = lambda: ""
del os.environ["PEANO_INSTALL_DIR"]
# CHECK: chess: ran aircc
build(label="chess")
# CHECK: chess again: ran aircc
build(label="chess again")
os.environ["PEANO_INSTALL_DIR"] = str(peano)
xrt._find_peano_install_dir = find_peano

# CHECK-LABEL: elf builds restore params.txt
print("elf builds restore params.txt")
# CHECK: ran aircc
build(output_format="elf")
Path("params.txt").unlink()
# CHECK: reused
build(output_format="elf")
# CHECK: params.txt restored: True
print("params.txt restored:", Path("params.txt").exists())

# CHECK-LABEL: txn builds restore the lowered module
print("txn builds restore the lowered module")
# CHECK: ran aircc
build(emit_txn_cpp=True)
Path("air_project/npu.air.mlir").unlink()
# CHECK: reused
build(emit_txn_cpp=True)
# CHECK: npu.air.mlir restored: True
print("npu.air.mlir restored:", Path("air_project/npu.air.mlir").exists())

# CHECK-LABEL: an entry missing one of the build's outputs is replaced
print("an entry missing one of the build's outputs is replaced")
# the entry as a build that kept only the TXN builder stored it
for m in cache.glob("??/*/manifest.json"):
    d = json.loads(m.read_text())
    if len(d["files"]) == 3 and all("output" in f for f in d["files"]):
        d["files"] = [f for f in d["files"] if f["output"] != 2]
        m.write_text(json.dumps(d))
# CHECK: ran aircc
build(emit_txn_cpp=True)
# CHECK: reused
build(emit_txn_cpp=True)

# CHECK-LABEL: prune
print("prune")
# CHECK: device entries before: True
print("device entries before:", any((cache / "devices").glob("*/core.elf")))
# A build holding the device lock keeps prune off the device entries.
holder = subprocess.Popen(
    [
        sys.executable,
        "-c",
        "import fcntl, sys; f = open(sys.argv[1], 'a');"
        " fcntl.flock(f, fcntl.LOCK_SH); print('held', flush=True);"
        " sys.stdin.read()",
        str(cache / "devices.lock"),
    ],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
)
holder.stdout.readline()
compile_cache.prune(cache, 0)
# CHECK: device entries kept during a build: True
print(
    "device entries kept during a build:",
    any((cache / "devices").glob("*/core.elf")),
)
holder.stdin.close()
holder.wait()
# Device entries go least recently used first: the newest file in an entry is
# when aiecc last stored or reused it.
devices = sorted(d for d in (cache / "devices").glob("*") if (d / "core.elf").exists())
for age, d in enumerate(devices):
    os.utime(d / "core.elf", (1e9 + age, 1e9 + age))
os.utime(devices[0] / "core.elf", (2e9, 2e9))
compile_cache.prune(cache, sum((d / "core.elf").stat().st_size for d in devices[:1]))
# CHECK: most recently used device entry kept: True
print(
    "most recently used device entry kept:",
    [d for d in devices if d.exists()] == devices[:1],
)
compile_cache.prune(cache, 0)
# CHECK: entries left: 0
print("entries left:", len(list(cache.glob("??/*/manifest.json"))))
# CHECK: device entries left: 0
print("device entries left:", len(list((cache / "devices").glob("*/core.elf"))))
# CHECK: linker commands kept: True
print("linker commands kept:", (cache / "devices" / "link-expansion-0").is_file())
