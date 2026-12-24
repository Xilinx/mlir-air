#!/usr/bin/env python3
"""Check MLIR-AIR's dependency passes against the model, on mlir-air's own lit inputs.

  formal/test/pass_check.py --air-opt BUILD/bin/air-opt [--update] [-j N]

Uses the air-veir of this checkout (build it first: utils/build-air-veir.sh). Two passes:

- `air-dependency`, on mlir/test/Transform/AIRDependency: each function's verdict from
  `sweep_dependency.py --verdicts` (`introduced`: the input is fine and the output deadlocks or
  races; `inherited`, `fragment`, `ok`, ...; see that script).
- `air-dependency-canonicalize`, on mlir/test/Transform/AIRDependencyCanonicalization, on the
  fixtures in this directory, and on what `air-dependency` makes of the AIRDependency inputs:
  `air-veir check` of each function before and after. `same order`; `adds order` (the output only
  orders more, `keepsReach`), also checked with `air-veir races` for a deadlock or race the input
  does not have (`adds order, introduced`); `loses order`; `refused: <reason>` when the model does
  not cover the input.

The verdicts are compared with pass_check_expected.txt, and any difference fails. `introduced` and
`loses order` fail even when expected. Other changes (a function that was `ok` and is now refused,
because a pass emits something the model does not cover, say) fail until the expected verdicts are
updated with --update in the same change, where reviewers see them.
"""

import argparse
import concurrent.futures
import difflib
import glob
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FORMAL = os.path.dirname(HERE)
REPO = os.path.dirname(FORMAL)
AIR_VEIR = os.path.join(FORMAL, ".lake", "build", "bin", "air-veir")
EXPECTED = os.path.join(HERE, "pass_check_expected.txt")
TRANSFORM = os.path.join(REPO, "mlir", "test", "Transform")
GENERIC = ["--mlir-print-op-generic", "--mlir-print-local-scope"]
ALWAYS_FAIL = ("introduced", "adds order, introduced", "loses order")

sys.path.insert(0, HERE)
import sweep_dependency as sweep  # noqa: E402

# The sweep's air-veir path is relative to formal/; this script runs from anywhere.
sweep.AIR_VEIR = AIR_VEIR

VERDICTS = (
    sweep.RANK
    + sweep.ASYNC_RANK
    + [
        "same order",
        "adds order",
        "adds order, introduced",
        "loses order",
        "events changed",
        "no function",
    ]
)


def chunks(air_opt, f, passes):
    r = subprocess.run(
        [air_opt, f, "-split-input-file"] + passes + GENERIC,
        capture_output=True,
        text=True,
    )
    return None if r.returncode else r.stdout.split("// -----")


def refusal(stderr):
    errs = [l for l in stderr.splitlines() if l.startswith("error")]
    line = errs[0] if errs else (stderr.strip().splitlines() or ["no output"])[0]
    # Event and iteration numbers are kept: they are deterministic. Paths are not.
    return re.sub(r"\S*/", "", line)[:160]


def bad_somewhere(before, after, values):
    """Whether, for some value of the scalar arguments, `after` deadlocks or races and `before`
    does not, per function."""
    hit = set()
    for val in values:
        o = sweep.analyse(after, val)
        if isinstance(o, str):
            continue
        i = sweep.analyse(before, val)
        for fn, t in o.items():
            if sweep.bad(t) and not (
                isinstance(i, dict) and fn in i and sweep.bad(i[fn])
            ):
                hit.add(fn)
    return hit


def check_canonicalize(air_opt, f, before_passes, tag_base):
    """Verdicts of air-dependency-canonicalize on each chunk of `f`, after `before_passes`."""
    ins = chunks(air_opt, f, before_passes)
    outs = chunks(air_opt, f, before_passes + ["-air-dependency-canonicalize"])
    if ins is None or outs is None:
        return [f"{tag_base}: air-opt failed"]
    if len(ins) != len(outs):
        return [f"{tag_base}: split differently before and after"]
    res = []
    with tempfile.TemporaryDirectory() as tmp:
        pi, po = os.path.join(tmp, "in.mlir"), os.path.join(tmp, "out.mlir")
        for k, (ci, co) in enumerate(zip(ins, outs)):
            if "func.func" not in ci:
                continue
            tag = f"{tag_base}#{k}"
            open(pi, "w").write(ci)
            open(po, "w").write(co)
            try:
                r = subprocess.run(
                    [AIR_VEIR, "check", "--allow-unregistered-dialect", pi, po],
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
            except subprocess.TimeoutExpired:
                res.append(f"{tag}: timeout")
                continue
            per, cur = {}, None
            for line in r.stdout.splitlines():
                m = re.match(r"^(OK|FAIL) @(\w+): (.*)", line)
                if m:
                    cur = m.group(2)
                    if m.group(1) == "OK":
                        per[cur] = "same order"
                    elif "order the events differently" in m.group(3):
                        per[cur] = "loses order"
                    else:
                        per[cur] = "events changed"
                elif cur and "the second only adds order" in line:
                    per[cur] = "adds order"
            if not per or any(l.startswith("error") for l in r.stderr.splitlines()):
                # Refused, possibly after giving verdicts for earlier functions.
                res.append(f"{tag}: refused: {refusal(r.stderr or r.stdout)}")
            if not per:
                continue
            if "adds order" in per.values():
                worse = bad_somewhere(pi, po, sweep.scalar_values(ci))
                for fn in per:
                    if per[fn] == "adds order" and fn in worse:
                        per[fn] = "adds order, introduced"
            res += [f"{tag} @{fn}: {v}" for fn, v in per.items()]
    return res


def check_dependency(air_opt, f):
    r = subprocess.run(
        [sys.executable, os.path.join(HERE, "sweep_dependency.py"), "--verdicts", f],
        capture_output=True,
        text=True,
        cwd=FORMAL,
        env=dict(os.environ, AIR_OPT=air_opt),
    )
    if r.returncode:
        return [f"{os.path.basename(f)}: sweep failed: {refusal(r.stderr)}"]
    return r.stdout.splitlines()


def jobs(air_opt):
    """(pass, function computing its verdict lines) for every input."""
    dep = sorted(glob.glob(os.path.join(TRANSFORM, "AIRDependency", "*.mlir")))
    canon = sorted(
        glob.glob(os.path.join(TRANSFORM, "AIRDependencyCanonicalization", "*.mlir"))
    )
    fixtures = sorted(glob.glob(os.path.join(HERE, "fixture_*.mlir.in")))
    name = lambda f: re.sub(r"\.mlir(\.in)?$", "", os.path.basename(f))
    out = []
    for f in dep:
        out.append(("air-dependency", lambda f=f: check_dependency(air_opt, f)))
        out.append(
            (
                "air-dependency-canonicalize after air-dependency",
                lambda f=f: check_canonicalize(
                    air_opt, f, ["-air-dependency"], name(f)
                ),
            )
        )
    for f in canon + fixtures:
        out.append(
            (
                "air-dependency-canonicalize",
                lambda f=f: check_canonicalize(air_opt, f, [], name(f)),
            )
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--air-opt", required=True)
    ap.add_argument(
        "--update", action="store_true", help="write the verdicts as expected"
    )
    ap.add_argument("-j", type=int, default=os.cpu_count())
    a = ap.parse_args()
    air_opt = os.path.abspath(a.air_opt)
    if not os.access(AIR_VEIR, os.X_OK):
        sys.exit(f"{AIR_VEIR} not found: run utils/build-air-veir.sh first")

    todo = jobs(air_opt)
    with concurrent.futures.ThreadPoolExecutor(a.j) as ex:
        results = list(ex.map(lambda j: [f"{j[0]}: {l}" for l in j[1]()], todo))
    got = sorted(l for r in results for l in r)

    hard = [l for l in got if l.rsplit(": ", 1)[-1] in ALWAYS_FAIL]
    if a.update:
        if hard:
            print("not written: these always fail\n  " + "\n  ".join(hard))
            return 1
        with open(EXPECTED, "w") as fh:
            fh.write(
                "# Verdicts of formal/test/pass_check.py; regenerate with --update.\n"
            )
            fh.write("\n".join(got) + "\n")
        print(f"wrote {len(got)} verdicts to {EXPECTED}")
        return 0

    expected = [
        l for l in open(EXPECTED).read().splitlines() if l and not l.startswith("#")
    ]
    diff = list(
        difflib.unified_diff(expected, got, "expected", "now", lineterm="", n=0)
    )
    counts = {}
    for l in got:
        v = l.rsplit(": ", 1)[-1]
        v = v if v in VERDICTS else "refused or failed"
        counts[v] = counts.get(v, 0) + 1
    print(
        f"{len(got)} verdicts: "
        + ", ".join(f"{v} {n}" for v, n in sorted(counts.items()))
    )
    if hard:
        print("FAIL: a pass broke the order of a program\n  " + "\n  ".join(hard))
    if diff:
        print(
            "FAIL: the verdicts differ from pass_check_expected.txt (-: expected, +: now)."
        )
        print("If the change is intended, run with --update and commit the file.")
        print("\n".join(d for d in diff if not d.startswith("@@")))
    return 1 if hard or diff else 0


if __name__ == "__main__":
    sys.exit(main())
