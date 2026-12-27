# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""KernelCache's device lock (infra/cache.py npu_lock) inside a script that holds the lock itself, as many examples
do from their first context to their last dispatch: it must not wait for the script's own lock. Without the outer
lock it is the file lock. No NPU needed.
"""

import sys
import threading
import types
from pathlib import Path

import filelock

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
from air_examples.llms.shared.infra import cache as C  # noqa: E402


def entered_within(seconds):
    """Whether `with npu_lock()` gets in within `seconds` (from another thread of this process)."""
    done = threading.Event()

    def take():
        with C.npu_lock():
            done.set()

    threading.Thread(target=take, daemon=True).start()
    return done.wait(seconds)


def main():
    ok = True
    outer = filelock.FileLock(C.NPU_LOCK)
    with outer:
        held = C._held_here(C.NPU_LOCK)
        inner = entered_within(5)
        print(f"outer lock held: seen {held}, inner lock taken {inner}")
        ok &= held and inner
    free = not C._held_here(C.NPU_LOCK)
    plain = isinstance(C.npu_lock(), filelock.BaseFileLock)
    print(f"outer lock released: seen free {free}, npu_lock is the file lock {plain}")
    ok &= free and plain
    print("PASS!" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
