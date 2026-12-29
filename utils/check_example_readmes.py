#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Checks the README.md files under programming_examples/ against the rules in
# programming_examples/README.md ("Writing an example README"):
#   - no measured performance numbers outside inline code (they go stale; the
#     nightly pages are the source of truth),
#   - relative links resolve,
#   - no absolute paths into a developer's home directory.
#
# Usage: utils/check_example_readmes.py [README.md ...]
# With no arguments every README.md under programming_examples/ is checked.

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "programming_examples"

NUM = r"\d+(?:[.,]\d+)?"
PERF_PATTERNS = [
    (re.compile(rf"{NUM}\s*(?:tok|tokens?)/s", re.I), "throughput"),
    (re.compile(rf"{NUM}\s*(?:[GT]FLOP/?s|GOPS|TOPS|[GMT]B/s)\b", re.I), "rate"),
    (re.compile(rf"(?<![\w.-]){NUM}\s*(?:ms|us|µs|ns)\b"), "latency"),
    (re.compile(rf"(?<![\w.-]){NUM}\s*s\b(?!/)"), "latency"),
    (re.compile(rf"(?<![\w.-]){NUM}\s*[x×]\s+(?:faster|slower)", re.I), "speedup"),
    (re.compile(r"\bspeed-?ups?\b\s*(?:of\s*)?[:=~]?\s*\**~?" + NUM, re.I), "speedup"),
]
HOME_PATH = re.compile(r"/home/[A-Za-z0-9_.-]+/")
INLINE_CODE = re.compile(r"`[^`]*`")
LINK = re.compile(r"\]\(([^)\s]+)\)")


def check(path):
    errors = []
    text = path.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), 1):
        prose = INLINE_CODE.sub("", line)
        for pat, kind in PERF_PATTERNS:
            m = pat.search(prose)
            if m:
                errors.append(f"{lineno}: measured {kind} '{m.group(0).strip()}'")
                break
        if HOME_PATH.search(line):
            errors.append(f"{lineno}: path into a home directory")
        for target in LINK.findall(line):
            target = target.split("#", 1)[0]
            if not target or re.match(r"[a-z][a-z0-9+.-]*:", target, re.I):
                continue
            base = REPO if target.startswith("/") else path.parent
            if not (base / target.lstrip("/")).exists():
                errors.append(f"{lineno}: broken link '{target}'")
    return errors


def main(argv):
    files = [Path(a).resolve() for a in argv] or sorted(EXAMPLES.rglob("README.md"))
    failed = 0
    for f in files:
        for e in check(f):
            print(f"{f.relative_to(REPO)}:{e}")
            failed += 1
    if failed:
        print(
            f"\n{failed} problem(s). Measured performance belongs on the nightly "
            "pages, not in READMEs; see 'Writing an example README' in "
            "programming_examples/README.md."
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
