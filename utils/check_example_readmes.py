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
# Inline links, optionally <bracketed> and with a title, and reference
# definitions ("[label]: target").
LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?")
REF_DEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*<?([^\s>]+)>?")

# A table column whose header names a timing or rate; a number in one of its
# cells is a measurement even though the cell carries no unit.
PERF_HEADER = re.compile(
    r"\((?:ms|us|µs|ns|s|sec|tok/s|tokens/s|[GMT]B/s|[GT]FLOP/?s|TOPS|x|×)\)"
    r"|\b(?:TTFT|TPOT|latency|throughput|speed-?up|tok/s|ms/tok(?:en)?)\b",
    re.I,
)
TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$")


def table_cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def check_link(path, lineno, target, errors):
    target = target.split("#", 1)[0]
    if not target or re.match(r"[a-z][a-z0-9+.-]*:", target, re.I):
        return
    base = REPO if target.startswith("/") else path.parent
    if not (base / target.lstrip("/")).exists():
        errors.append(f"{lineno}: broken link '{target}'")


def check_text(path, text):
    errors = []
    lines = text.splitlines()
    perf_cols = set()  # columns of the current table with a timing header
    for lineno, line in enumerate(lines, 1):
        prose = INLINE_CODE.sub("", line)
        for pat, kind in PERF_PATTERNS:
            m = pat.search(prose)
            if m:
                errors.append(f"{lineno}: measured {kind} '{m.group(0).strip()}'")
                break

        if "|" not in line:
            perf_cols = set()
        elif lineno < len(lines) and TABLE_RULE.match(lines[lineno]):
            perf_cols = {
                i for i, c in enumerate(table_cells(prose)) if PERF_HEADER.search(c)
            }
        elif perf_cols and not TABLE_RULE.match(line):
            cells = table_cells(prose)
            for i in sorted(perf_cols):
                if i < len(cells) and re.search(r"\d", cells[i]):
                    errors.append(
                        f"{lineno}: measured value '{cells[i]}' in a timing column"
                    )
                    break

        if HOME_PATH.search(line):
            errors.append(f"{lineno}: path into a home directory")
        for target in LINK.findall(line):
            check_link(path, lineno, target, errors)
        m = REF_DEF.match(line)
        if m:
            check_link(path, lineno, m.group(1), errors)
    return errors


def check(path):
    return check_text(path, path.read_text(encoding="utf-8"))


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
