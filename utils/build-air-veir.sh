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
# The VeIR version is set in one place: `rev` in formal/lakefile.toml. When it differs from what
# formal/lake-manifest.json records, this script sets formal/lean-toolchain to that VeIR commit's
# Lean version and runs `lake update VeIR`; commit the three files together. In CI (CI is set) a
# mismatch is an error instead.
#
# Needs elan (https://github.com/leanprover/elan) and git. --test needs `lit` and `filecheck`
# (pip install lit filecheck). The first build compiles VeIR too; later builds are incremental.
#
##===----------------------------------------------------------------------===##

set -euo pipefail

test=0
check=0
for arg in "$@"; do
  case "$arg" in
    --test) test=1 ;;
    --check) check=1 ;;
    -h | --help) sed -n '9,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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

# Bring lean-toolchain and lake-manifest.json in line with the VeIR `rev` of lakefile.toml.
veir_url="$(sed -n 's/^git = "\(.*\)"/\1/p' lakefile.toml)"
veir_rev="$(sed -n 's/^rev = "\(.*\)"/\1/p' lakefile.toml)"
locked_rev="$(python3 -c 'import json; m = json.load(open("lake-manifest.json"))
print(next(p["rev"] for p in m["packages"] if p["name"] == "VeIR"))' 2> /dev/null || true)"
if [ "$veir_rev" != "$locked_rev" ]; then
  if [ -n "${CI:-}" ]; then
    echo "error: formal/lakefile.toml asks for VeIR $veir_rev but formal/lake-manifest.json has" \
      "${locked_rev:-none}; run utils/build-air-veir.sh locally and commit the files it updates" >&2
    exit 1
  fi
  echo "Moving to VeIR $veir_rev ..."
  tmp="$(mktemp -d)"
  git -C "$tmp" init -q
  git -C "$tmp" fetch -q --depth 1 "$veir_url" "$veir_rev"
  git -C "$tmp" show FETCH_HEAD:lean-toolchain > lean-toolchain
  rm -rf "$tmp"
  lake update VeIR
fi
if ! cmp -s lean-toolchain .lake/packages/VeIR/lean-toolchain 2> /dev/null &&
  [ -f .lake/packages/VeIR/lean-toolchain ]; then
  echo "error: formal/lean-toolchain ($(cat lean-toolchain)) is not the Lean version of VeIR" \
    "$veir_rev ($(cat .lake/packages/VeIR/lean-toolchain))" >&2
  exit 1
fi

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
