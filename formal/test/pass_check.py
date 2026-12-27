#!/usr/bin/env python3
"""Check MLIR-AIR's passes against the model, on mlir-air's own lit inputs.

  formal/test/pass_check.py --air-opt BUILD/bin/air-opt [--update] [-j N]
  formal/test/pass_check.py --air-opt BUILD/bin/air-opt --files LIT... (print verdicts only, with
  the same passes as the check)

Uses the air-veir of this checkout (build it first: utils/build-air-veir.sh). Two passes by name:

- `air-dependency`, on mlir/test/Transform/AIRDependency: each function's verdict from
  `sweep_dependency.py --verdicts` (`introduced`: the input is fine and the output deadlocks or
  races; `inherited`, `fragment`, `ok`, ...; see that script).
- `air-dependency-canonicalize`, on mlir/test/Transform/AIRDependencyCanonicalization, on the
  fixtures in this directory, and on what `air-dependency` makes of the AIRDependency inputs:
  `air-veir check` of each function before and after. `same order`; `adds order` (the output only
  orders more, `keepsReach`), also checked with `air-veir races` for a deadlock or race the input
  does not have (`adds order, introduced`); `loses order`; `refused: <reason>` when the model does
  not cover the input.

And every other pass, on the other lit inputs under mlir/test/Transform (but SLOW): each with its
own RUN line's passes, preceded or followed by what aircc runs with them (NEEDS_TOKENS,
FOLLOWED_BY). Each function's verdict compares the model's view of the input and the output:
`introduced` (the output deadlocks or races and the input does not), `outcome differs` (both
complete, race-free, with different host memory), `inherited`, `fragment`, `ok`, `not decided`,
... (see check_transform).

The verdicts are compared with pass_check_expected.txt, and any difference fails. `introduced` and
`loses order` fail even when expected, unless KNOWN names why the input's is not fixed. Other changes (a function that was `ok` and is now refused,
because a pass emits something the model does not cover, say) fail until the expected verdicts are
updated with --update in the same change, where reviewers see them.
"""

import argparse
import atexit
import concurrent.futures
import difflib
import glob
import os
import re
import shlex
import shutil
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

# The other Transform lit inputs are checked with their own RUN line's passes (check_transform).
# These directories are checked above, by pass.
BY_PASS = ("AIRDependency", "AIRDependencyCanonicalization")
# Inputs left out because the model takes too long on them (minutes; their verdicts are not
# decided, or there is no function to check).
SLOW = (
    "AIRDependencyScheduleOpt/broadcast_detection.mlir",
    "AIRDependencyScheduleOpt/fuse_channels_empty_endpoint_list.mlir",
    "AIRDependencyScheduleOpt/hoist_dma_in_nested_for.mlir",
    "AIRDmaToChannel/broadcast_to_channel.mlir",
    "AIRDmaToChannel/dma_to_channel_async.mlir",
    "AIRDmaToChannel/dma_to_channel_nested_for_in_segment.mlir",
    "AIRDmaToChannel/specialized_broadcast_to_channel.mlir",
    "AIRHerdPlacement/time_multiplexing_herds.mlir",
    "AIRLinalgCodegen/air_linalg_fold_subview.mlir",
    "AIRLinalgCodegen/air_linalg_kernelPartialResultAccum.mlir",
    "AIRLinalgCodegen/air_linalg_rm_view.mlir",
    "AIRMiscPasses/air_split_l2_memref.mlir",
    "AIRMiscPasses/air_split_l2_memref_memtile_col.mlir",
    "AIRMiscPasses/air_split_l2_memref_no_split.mlir",
    "AIRMiscPasses/air_split_l2_memref_strip_mined_loop.mlir",
    "AIRMiscPasses/air_specialize_dma_broadcast.mlir",
    "AIRTransform/air_transform_payload.mlir",
)
# What aircc runs with a pass, which its lit tests leave out: a pass that expects the
# dependencies air-dependency adds gets them first when its input has none, and
# air-fuse-channels is followed by air-enforce-channel-fifo-order, which restores the FIFO order
# of the channels it merged.
NEEDS_TOKENS = ("-air-dma-to-channel",)
FOLLOWED_BY = {"-air-fuse-channels": ["-air-enforce-channel-fifo-order"]}
# Known `introduced` verdicts, by input: they are expected (and fail if they go away, as any
# verdict does) instead of always failing. Each names why it is not fixed.
KNOWN = {
    "AIRDependencyScheduleOpt/shrink_memref_sizes_by_access_subview_loop.mlir": "what a shrunk "
    "buffer outside a herd means is not decided (formal/docs/SEMANTICS.md D46)",
    "AIRDependencyScheduleOpt/unroll_repeated_get.mlir#2": "the fold drops a repeat it "
    "cannot express, with a warning",
    "AIRDmaToChannel/read_write_back_in_loop.mlir#2": "a guarded read-modify-write of L3 is "
    "hoisted op by op (#2768)",
    "AIRDmaToChannel/broadcast_set_lower_bound.mlir#0": "the input's affine.if constants and "
    "broadcast_set disagree",
}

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


def run_args(f):
    """The air-opt options of the first `// RUN: air-opt %s ...` line of a lit file, without
    -split-input-file and -verify-diagnostics; None if there is none."""
    lines, cur = [], ""
    for l in open(f):
        m = re.match(r"\s*//\s*RUN:(.*)", l)
        if not m:
            continue
        c = m.group(1).rstrip()
        if c.endswith("\\"):
            cur += c[:-1] + " "
            continue
        lines.append(cur + c)
        cur = ""
    for r in lines:
        cmd = r.split("|")[0].split()
        if not cmd or cmd[0] != "air-opt" or "%s" not in cmd:
            continue
        try:
            toks = shlex.split(r.split("|")[0])[1:]
        except ValueError:
            continue
        toks = [
            t
            for t in toks
            if t != "%s"
            and t.lstrip("-") not in ("split-input-file", "verify-diagnostics")
            and not re.match(r"^\d*>", t)
        ]
        if toks and not any(t == "-o" for t in toks):
            return toks
    return None


def outcome(path, value):
    """{function: one complete run's host memory}, or a refusal string."""
    vec = list(value) if isinstance(value, tuple) else [value]
    args = ["--args=" + ",".join(str(x) for x in (vec + [vec[-1]] * 16)[:16])]
    try:
        r = subprocess.run(
            [AIR_VEIR, "outcome"] + args + [path],
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    errs = [l for l in r.stderr.splitlines() if l.startswith("error")]
    if errs:
        return refusal(r.stderr)
    out = {}
    for line in r.stdout.splitlines():
        m = re.match(r"^@(\w+): (.*)", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def expand(runs):
    """The values of one argument as `outcome` prints them (`a..b`, `v x n`, single values)."""
    out = []
    for item in runs.split(", ") if runs else []:
        m = re.fullmatch(r"(-?\d+)\.\.(-?\d+)", item)
        if m:
            out += [str(x) for x in range(int(m.group(1)), int(m.group(2)) + 1)]
            continue
        m = re.fullmatch(r"(.*) x (\d+)", item)
        if m:
            out += [m.group(1)] * int(m.group(2))
            continue
        out.append(item)
    return out


def compare_outcomes(a, b):
    """The verdict on two different host memories of a function. The model gives an unranked or
    dynamically sized argument the extent its accesses reach, so the two may differ in length:
    then only the common part is compared. Uninterpreted ops' values (`opaque<op:inputs>`) are named
    by what the op is, so a pass that changes such an op changes its values' names."""
    pa = dict(re.findall(r"(%arg\d+) = \[([^\]]*)\]", a))
    pb = dict(re.findall(r"(%arg\d+) = \[([^\]]*)\]", b))
    if pa.keys() != pb.keys():
        return "outcome differs"
    extent = opaque = False
    for k in pa:
        xa, xb = expand(pa[k]), expand(pb[k])
        if len(xa) != len(xb):
            extent = True
            n = min(len(xa), len(xb))
            xa, xb = xa[:n], xb[:n]
        for x, y in zip(xa, xb):
            if x == y:
                continue
            if x.startswith("opaque") or y.startswith("opaque"):
                opaque = True
            else:
                return "outcome differs"
    if opaque:
        return "outcome differs in opaque values"
    return "outcome differs in argument extent" if extent else "ok"


# Worst first.
TRANSFORM_RANK = [
    "introduced",
    "outcome differs",
    "output refused",
    "outcome differs in opaque values",
    "outcome differs in argument extent",
    "not decided",
    "inherited",
    "fragment",
    "ok",
]


def check_transform(air_opt, f, passes, tag_base, before=()):
    """Verdicts of `passes` on each chunk of `f`, by function: `introduced` (the output deadlocks
    or races and the input does not), `outcome differs` (both complete, race-free, with different
    host memory), `output refused` (the model reads the input but not the output), `inherited`,
    `fragment` (see sweep_dependency.py), `ok` (same host memory); `refused` for a chunk whose
    input the model does not read, `unchanged` when the pass did not change it."""
    ins = chunks(air_opt, f, list(before))
    outs = chunks(air_opt, f, list(before) + passes)
    if outs is None:
        return [f"{tag_base}: air-opt failed"]
    if ins is None or len(ins) != len(outs):
        return [f"{tag_base}: split differently before and after"]
    res = []
    with tempfile.TemporaryDirectory() as tmp:
        pi, po = os.path.join(tmp, "in.mlir"), os.path.join(tmp, "out.mlir")
        for k, (ci, co) in enumerate(zip(ins, outs)):
            if "func.func" not in ci:
                continue
            tag = f"{tag_base}#{k}"
            if ci == co:
                res.append(f"{tag}: unchanged")
                continue
            open(pi, "w").write(ci)
            open(po, "w").write(co)
            per, why = {}, None
            for val in sweep.scalar_values(ci):
                i, o = sweep.analyse(pi, val), sweep.analyse(po, val)
                if isinstance(i, str):
                    why = why or f"refused: {refusal(i)}"
                    continue
                if isinstance(o, str):
                    # Too large to check is not a verdict on the output.
                    size = o == "TIMEOUT" or "too large" in o or "more than" in o
                    for fn in i:
                        per.setdefault(fn, []).append(
                            "not decided" if size else "output refused"
                        )
                    why = why or f"output: {refusal(o)}"
                    continue
                oi, oo = outcome(pi, val), outcome(po, val)
                for fn, t in o.items():
                    ti = i.get(fn)
                    v = sweep.classify(ti, t)
                    if v == "output only":
                        v = "introduced"
                    if v == "ok":
                        # Both race-free and complete: compare what they leave in host memory.
                        a = None if isinstance(oi, str) else oi.get(fn)
                        b = None if isinstance(oo, str) else oo.get(fn)
                        if a is None or not (a == "" or a.startswith("%")):
                            # No outcome of the input (not covered, a fault, ...). An empty
                            # one is that of a function without host memory.
                            v = "not decided"
                        elif b is None or b.startswith("not covered"):
                            v = "output refused"
                        elif a != b:
                            v = compare_outcomes(a, b)
                    per.setdefault(fn, []).append(v)
            if not per:
                res.append(f"{tag}: {why or 'no function'}")
                continue
            for fn, vs in per.items():
                res.append(f"{tag} @{fn}: {min(vs, key=TRANSFORM_RANK.index)}")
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
    for f in sorted(glob.glob(os.path.join(TRANSFORM, "**", "*.mlir"), recursive=True)):
        rel = os.path.relpath(f, TRANSFORM)
        if rel.split(os.sep)[0] in BY_PASS or rel in SLOW:
            continue
        job = transform_job(air_opt, f)
        if job:
            out.append(job)
    return out


_TOKENS_DIR = tempfile.mkdtemp(prefix="pass_check_")
atexit.register(shutil.rmtree, _TOKENS_DIR, ignore_errors=True)


def with_tokens(air_opt, f):
    """`f` with each chunk that has no async token run through air-dependency first, as aircc
    does; the other chunks as they are."""
    parts = []
    for c in open(f).read().split("// -----"):
        code = [l for l in c.splitlines() if not l.lstrip().startswith("//")]
        if "func.func" in c and not any("async" in l for l in code):
            r = subprocess.run(
                [air_opt, "-air-dependency", "-allow-unregistered-dialect"],
                input=c,
                capture_output=True,
                text=True,
            )
            if not r.returncode:
                c = r.stdout
        parts.append(c)
    out = os.path.join(_TOKENS_DIR, os.path.relpath(f, TRANSFORM).replace(os.sep, "__"))
    open(out, "w").write("// -----".join(parts))
    return out


def transform_job(air_opt, f):
    """(label, function computing the verdict lines) for a lit file's own RUN-line passes, with
    what aircc runs with them; None if it has no such RUN line. The label keeps the RUN line's
    `%s` and `%S`, so it does not depend on where the checkout is."""
    passes = run_args(f)
    if not passes:
        return None
    rel = os.path.relpath(f, TRANSFORM)
    tokens = any(p.split("=")[0] in NEEDS_TOKENS for p in passes) and (
        "-air-dependency" not in passes
    )
    after = [a for p in passes for a in FOLLOWED_BY.get(p.split("=")[0], [])]
    label = ("(-air-dependency where synchronous) " if tokens else "") + " ".join(
        passes + after
    )
    expanded = [
        p.replace("%S", os.path.dirname(f)).replace("%s", f) for p in passes + after
    ]
    return (
        label,
        lambda: check_transform(
            air_opt, with_tokens(air_opt, f) if tokens else f, expanded, rel
        ),
    )


def known(line):
    """Why an `introduced` verdict line is expected, or None."""
    m = re.search(r": (\S+?)(#\d+)?( @\w+)?: introduced$", line)
    if not m:
        return None
    return KNOWN.get(m.group(1) + (m.group(2) or "")) or KNOWN.get(m.group(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--air-opt", required=True)
    ap.add_argument(
        "--update", action="store_true", help="write the verdicts as expected"
    )
    ap.add_argument("-j", type=int, default=os.cpu_count())
    ap.add_argument(
        "--files",
        nargs="+",
        help="print the verdicts of each lit file's own RUN-line passes, and nothing else",
    )
    a = ap.parse_args()
    air_opt = os.path.abspath(a.air_opt)
    if not os.access(AIR_VEIR, os.X_OK):
        sys.exit(f"{AIR_VEIR} not found: run utils/build-air-veir.sh first")

    if a.files:
        todo = [j for j in (transform_job(air_opt, f) for f in a.files) if j]
        with concurrent.futures.ThreadPoolExecutor(a.j) as ex:
            for r in ex.map(lambda j: [f"{j[0]}: {l}" for l in j[1]()], todo):
                print("\n".join(r), flush=True)
        return 0

    todo = jobs(air_opt)
    with concurrent.futures.ThreadPoolExecutor(a.j) as ex:
        results = list(ex.map(lambda j: [f"{j[0]}: {l}" for l in j[1]()], todo))
    got = sorted(l for r in results for l in r)

    hard = [l for l in got if l.rsplit(": ", 1)[-1] in ALWAYS_FAIL and not known(l)]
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
    for l in got:
        if l.rsplit(": ", 1)[-1] in ALWAYS_FAIL and known(l):
            print(f"known: {l} ({known(l)})")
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
