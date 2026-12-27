# What the proofs cover, and what is trusted

The proofs in `AirFormal/` are checked by Lean's kernel and use Lean's standard axioms only
(`utils/build-air-veir.sh --check`). They are statements about a model of AIR. This file lists
what is proven about the model, what was decided about AIR's meaning, and what is trusted.

## Proven

Statements about the model: its event graphs, its executions, its memory, channels and loops (see
the theorem table in `README.md`). For example, that dropping a dependency another dependency
guarantees keeps the order of every execution of the model's program, or that the channel verdicts
computed on blocks are those of the element-level program.

## Decided, not proven

What an AIR construct means: that an `scf.for` iteration argument carries order only through
`iter_args`, that an L1 alloc outside a herd is one buffer, and so on. These are choices, each
recorded in `docs/SEMANTICS.md` (and `docs/AIE_SEMANTICS.md`) with the date it was confirmed. A
proof about the model is a proof about AIR only as far as these choices are AIR's.

## Trusted, not proven

- **The reading of MLIR.** VeIR's parser reads the program; `AirFormal/Syntax.lean` first rewrites,
  as text, the MLIR syntax VeIR's parser does not read (untyped integers in arrays, `i1` arrays,
  `memref` types, affine maps). `Extract.lean` and `Instance.lean` turn the parsed IR into the
  model's program. None of this is proven; it is tested by the lit tests in `test/` and by round
  trips through `air-opt`.
- **The C++ passes.** The model is not extracted from, or compiled into, MLIR-AIR's passes. That a
  pass follows the rule the model proves is checked by reading it and by running `air-veir` on its
  inputs and outputs (`air-veir check`, `races`, `run`), program by program.
- **What runs after AIR.** The AIE model (`air-veir aie`) reads the output of `air-to-aie`; it is
  a model of the hardware's data movement, tested against it, not proven to match it.
- **The tools.** Lean, Lake, VeIR, and the compilers and libraries `air-veir` is built with.

## Limits of `air-veir`'s verdicts

`air-veir` decides by instantiating a program: a design with too many event instances, or with
control flow decided by data it does not have, is refused or checked only in part, and it says so.
A refused program has no verdict.
