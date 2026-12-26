# AIR semantics and proofs in Lean (`formal/`)

This directory holds a formal model of MLIR-AIR's asynchronous semantics, written in Lean 4 on
[VeIR](https://github.com/opencompl/veir), the proofs about it, and `air-veir`, a command-line
checker that reads MLIR-AIR programs and decides questions about them against the model: what a
program computes, whether two of its events race, whether it can deadlock, and whether a rewrite
of its dependencies preserves its order.

VeIR is used unmodified, at the revision `lakefile.toml` pins. Everything AIR-specific is here.

## Building

```bash
utils/build-air-veir.sh            # build; prints the path of formal/.lake/build/bin/air-veir
utils/build-air-veir.sh --test     # also the Lean unit tests and the lit tests in formal/test
utils/build-air-veir.sh --check    # also audit the proofs (see "Proofs" below)
```

The script needs [elan](https://github.com/leanprover/elan); Lake then installs the Lean version in
`lean-toolchain` and fetches VeIR. The first build compiles VeIR
too; later builds are incremental. `--test` needs `lit` and `filecheck` (`pip install lit filecheck`).

## Using `air-veir`

`air-veir` reads MLIR-AIR in MLIR's generic form (`air-opt --mlir-print-op-generic
--mlir-print-local-scope`):

```bash
air-veir graph  in.mlir              # each function's event graph and the edges its reduction keeps
air-veir run    in.mlir              # the values the program computes, and whether every order
                                     # its dependencies allow computes the same
air-veir races  in.mlir              # races (RAW, WAR, WAW, channel order), bounds, deadlocks
air-veir reduce in.mlir > out.mlir   # drop the dependencies other dependencies imply
air-veir check  before.mlir after.mlir   # whether a rewrite kept the order of events
air-veir print  in.mlir              # read and print back (a round trip through VeIR)
air-veir aie    aie.mlir             # explore the aie.device that air-to-aie produced
```

`air-veir --help` lists every command and option. A construct the model has no meaning for is
refused with a message naming it, not read as a no-op.

## Layout

| Path | Contents |
|------|----------|
| `AirFormal/` | The model and the proofs: events and their graphs (`Events`, `DepGraph`), memory and DMAs (`MemProgram`, `Pattern`, `Race`), channels (`Chan*`, `Glue*`), loops (`Loop*`), the AIE model (`Aie*`), the reading of MLIR into the model (`Extract`, `Instance`, `Syntax`) |
| `Exe/AirVeir.lean` | The `air-veir` command line |
| `AirFormalTest/` | Lean unit tests, including the axioms of the main theorems |
| `test/` | lit tests of `air-veir` on AIR programs; `test/bounded/` and the other scripts are exhaustive checks of small programs against `air-opt` (they need an `air-opt` binary) |
| `CheckAxioms.lean` | `lake exe check-axioms`: the proof audit `--check` runs |
| `docs/SEMANTICS.md` | Every decision about what an AIR construct means (D1, D2, ...), each with who confirmed it and where the model implements it |
| `docs/AIE_SEMANTICS.md` | The same for the AIE model (T1, T2, ...) |
| `TRUST.md` | What the proofs cover and what is trusted |

## Proofs

Every declaration in `AirFormal` is checked by Lean's kernel, and `utils/build-air-veir.sh --check`
verifies that each one depends on Lean's standard axioms only (`propext`, `Quot.sound`,
`Classical.choice`): no `sorry`, no `native_decide`, no axiom of our own.

The main theorems:

| Theorem | What it guarantees |
|---------|--------------------|
| `DepGraph.reach_reduce_iff`, `DepGraph.reach_between_iff` | The transitive reduction of an event graph, and any graph between it and the original, has the original's reachability |
| `steps_reduce_iff`, `steps_between_iff` | Such a graph admits exactly the executions of the original, under every event semantics |
| `DepGraph.sameReach_sound` | `air-veir check`'s comparison is sound |
| `steps_of_keepsReach` | When `air-veir check` reports that the second program only adds order, every execution of the second is one of the first |
| `deterministic` | A race-free program whose effects stay within its footprint ends with the same memory in every complete execution |
| `raceFree_iff_reaches_conflictGraph` | A program is race-free exactly when its token paths order every pair of conflicting events |
| `DeriveInput.reach_edges_iff` | The dependency rule `air-dependency` follows, as derived, orders what the full rule orders |
| `tokRaceFree_of_tokRaceFreeCB` | The token race check (D82) is sound |
| `blocks_sound`, `blocks_deadlock` | The channel verdicts computed on blocks of transfers are those of the element-level program |
| `TokPrune.prune_sameReach`, `TokPrune.prune_ana` | Dropping a dependency that another dependency of the same op guarantees, as `air-dependency-canonicalize` does, keeps the order of every execution, whichever branch regions and loop iterations it takes (D86) |

## Relation to the C++ passes

The model is of AIR's semantics, not of the C++ code. Where a pass implements a rule proven here,
its source names the theorem (for example `air-dependency-canonicalize` and `TokPrune.prune_ana`).
That the C++ follows the model is checked by reading it and by running `air-veir` on the pass's
inputs and outputs, not proven. See `TRUST.md`.

## Checking the passes in CI

`formal/test/pass_check.py` runs `air-dependency` and `air-dependency-canonicalize` on MLIR-AIR's own
lit inputs and checks each output against its input with `air-veir` (`races`, `check`). The verdicts
are compared with `formal/test/pass_check_expected.txt`; the compiler-only CI job runs it with the
`air-opt` it builds:

```bash
formal/test/pass_check.py --air-opt build/bin/air-opt            # compare
formal/test/pass_check.py --air-opt build/bin/air-opt --update   # accept new verdicts
```

A change of verdict fails until the expected file is updated in the same change. A pass that makes a
race or deadlock the input does not have (`introduced`), or drops order (`loses order`), fails
always. A construct the model does not cover shows up as a refusal: either give it a meaning here
(`docs/SEMANTICS.md`) or accept the refusal with `--update`.

## Updating VeIR

The VeIR version is set in one place: `rev` in `lakefile.toml`. Change it to the new commit and run
`utils/build-air-veir.sh --test --check`. The script sets `lean-toolchain` to that commit's Lean
version and updates `lake-manifest.json`; commit the three files together. CI refuses the three
when they disagree.
