#!/usr/bin/env bash
##===- utils/build-air-veir.sh - Build air-veir from formal/ ------*- Script -*-===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
##===----------------------------------------------------------------------===##
#
# Build `air-veir`, the checker of MLIR-AIR programs against AIR's semantics, from the Lean
# sources in formal/ (on upstream VeIR, fetched by Lake at the revision formal/lakefile.toml pins).
#
#   utils/build-air-veir.sh            build; print the path of the air-veir binary
#   utils/build-air-veir.sh --test     also run formal/test (lit) and the Lean unit tests
#   utils/build-air-veir.sh --check    also audit the proofs: every declaration depends on Lean's
#                                      standard axioms only (no sorry, no native_decide)
#
# Needs elan (https://github.com/leanprover/elan); Lake installs the Lean version in
# formal/lean-toolchain. --test needs `lit` and `filecheck` (pip install lit filecheck).
# The first build compiles VeIR too and takes about 15 minutes.
#
##===----------------------------------------------------------------------===##

set -euo pipefail

test=0
check=0
for arg in "$@"; do
  case "$arg" in
    --test) test=1 ;;
    --check) check=1 ;;
    -h | --help) sed -n '9,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
formal="$root/formal"

if ! command -v lake > /dev/null; then
  echo "error: lake not found. Install elan, which provides it:" >&2
  echo "  curl https://elan.lean-lang.org/elan-init.sh -sSf | sh -s -- -y --default-toolchain none" >&2
  echo "then add ~/.elan/bin to PATH." >&2
  exit 1
fi

cd "$formal"
log="$(mktemp)"
trap 'rm -f "$log"' EXIT

echo "Building air-veir (formal/) ..."
set +e
lake build air-veir AirFormal > "$log" 2>&1
status=$?
set -e
grep -E "error|Build completed" "$log" || true
if [ "$status" -ne 0 ]; then
  echo "error: build failed; the full log follows" >&2
  cat "$log" >&2
  exit 1
fi

if [ "$check" -eq 1 ]; then
  # Every declaration of AirFormal depends on Lean's standard axioms only: no sorryAx, no
  # Lean.ofReduceBool (native_decide), no axiom of our own.
  echo "Auditing the proofs ..."
  lake exe check-axioms
fi

if [ "$test" -eq 1 ]; then
  for tool in lit filecheck; do
    if ! command -v "$tool" > /dev/null; then
      echo "error: $tool not found (pip install lit filecheck)" >&2
      exit 1
    fi
  done
  # The Lean unit tests (#guard_msgs) are checked when their module builds.
  echo "Running the Lean unit tests ..."
  lake build AirFormalTest
  echo "Running formal/test ..."
  lit -sv "$formal/test"
fi

echo "air-veir: $formal/.lake/build/bin/air-veir"
