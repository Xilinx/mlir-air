# lit configuration for the tests of formal/ (MLIR-AIR's semantics and proofs on VeIR).
#
# Run through utils/build-air-veir.sh --test, or `lit formal/test` after `lake build` in formal/.
# Needs `lit` and `filecheck` (pip install lit filecheck).

import os

import lit.formats

config.name = "AirFormal"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir"]
config.test_source_root = os.path.dirname(__file__)
config.excludes = ["Inputs", "bounded"]

formal_root = os.path.dirname(config.test_source_root)
air_veir = os.path.join(formal_root, ".lake", "build", "bin", "air-veir")
config.substitutions.append(("air-veir", air_veir))
config.environment["PATH"] = os.environ.get("PATH", "")
# As in VeIR's own suite: the IR context's maps are linear, so a copy panics instead.
config.environment["LEAN_ABORT_ON_NONLINEAR"] = "1"
