# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build, or gate and time, the fused prefill of a dense model (models.py).

  python3 dense_main.py build MODEL BUILD_DIR [-j N] [--max-len N]
  python3 dense_main.py verify MODEL BUILD_DIR [--prompt TEXT |
      --text-file F --text-tokens N] [--repeat R] [--tol T]
  python3 dense_main.py bench MODEL BUILD_DIR --lengths N,N,... [--repeat R]

--max-len sets the longest prompt the build takes (models.py's max_len by
default), a multiple of the model's lkp. verify and dense.load read it from the
build. For a model rt_dense.py takes, build also makes its run-time shape GEMM
prefill (BUILD_DIR/rt), on which verify and bench then run the prompts it takes.

verify prints the logit cosine and first token against the fp32 numpy
reference on the same 4-bit weights, and per-run prefill times. GATE PASS needs logit
cosine >= --tol and the same first token.

bench times the prefill of a synthetic prompt of each length, after one
untimed run at that length, and prints one line per length:
  [bench] prefill L=<n> median <ms> ms min <ms> ms
It has no reference, so it is as cheap at a long prompt as the prefill itself.
"""

import argparse
import gc
import json
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
# This directory's module names are too generic to publish: the package is
# reached as air_examples.*.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[2])
]

import numpy as np  # noqa: E402

from air_examples.llms.shared.fused_prefill.build import main as build  # noqa: E402
from air_examples.llms.shared.fused_prefill.models import MODELS  # noqa: E402


def cos(a, b):
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def verify(name, argv):
    from air_examples.llms.shared.fused_prefill import dense

    desc = MODELS[name]
    if desc.codec == "affine":
        sys.exit(f"{name}: gated through its deployment (make verify, ci-verify)")
    ap = argparse.ArgumentParser()
    ap.add_argument("build_dir")
    ap.add_argument("--prompt", default="What is the capital of France?")
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--text-tokens", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--tol", type=float, default=desc.tol)
    ap.add_argument("--model", default=None, help="bundle file or directory")
    # token ids instead of a prompt, for a model whose tokenizer is not at hand
    ap.add_argument("--ids-file", default=None, help="JSON list, or dict of lists")
    ap.add_argument("--ids-key", default=None)
    ap.add_argument("--ids-count", type=int, default=0)
    a = ap.parse_args(argv)

    if a.ids_file:
        ids = json.loads(Path(a.ids_file).read_text())
        ids = [int(t) for t in (ids[a.ids_key] if a.ids_key else ids)]
        ids = ids[: a.ids_count or None]
        # the embedding rows are read by offset, unchecked: an id from another
        # tokenizer would read some other tensor
        bad = [t for t in ids if not 0 <= t < desc.vocab]
        if bad:
            sys.exit(f"{a.ids_file}: ids outside [0, {desc.vocab}): {bad[:8]}")
    if desc.family == "lfm2":
        from air_examples.llms.shared.fused_prefill import lfm2 as fam
    else:
        fam = dense
    path = fam.resolve(desc, a.model)
    if a.ids_file:
        _gate(name, a, fam, desc, path, ids, str)
        return

    from transformers import AutoTokenizer

    meta = path.parent if desc.family == "lfm2" else dense.meta_dir(desc, path)
    tok = AutoTokenizer.from_pretrained(meta)
    prompt = a.prompt
    if a.text_file:
        body = tok(Path(a.text_file).read_text())["input_ids"]
        # repeated when shorter, so a prompt of any length comes from one file
        body = (body * -(-a.text_tokens // len(body)))[: a.text_tokens]
        prompt = "Summarize this:\n" + tok.decode(body)
    ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
        user_system_prompt="",
        date_string="26 Jul 2024",
    )
    ids = list(ids if isinstance(ids, list) else ids["input_ids"])
    _gate(name, a, fam, desc, path, ids, lambda t: repr(tok.decode([t])))


def _gate(name, a, fam, desc, path, ids, show):
    """Prefill ids, then gate the logits against the CPU reference."""
    from air_examples.llms.shared.fused_prefill import dense

    n = len(ids)
    print(f"prompt {n} tokens ({-(-n // 128)} chunk(s))", flush=True)

    t0 = time.perf_counter()
    pf = dense.load(name, a.build_dir, path)
    print(f"weights loaded in {time.perf_counter() - t0:.0f} s", flush=True)
    logits = pf.prefill(ids)
    fails = []
    for r in range(a.repeat):
        t0 = time.perf_counter()
        lg = pf.prefill(ids)
        wall = time.perf_counter() - t0
        print(f"run {r}: prefill {wall * 1e3:.1f} ms", flush=True)
        if int(lg.argmax()) != int(logits.argmax()):
            fails.append(f"run {r} first token differs from the first run")

    # the reference's working set next to a large model's weight buffers can
    # outgrow the host's memory, so the device side goes first
    logits = np.array(logits)
    pf = lg = None
    gc.collect()
    ref = fam.reference(desc, path, ids)
    c = cos(logits, ref)
    print(f"logit cosine vs CPU reference = {c:.5f}")
    first, rfirst = int(logits.argmax()), int(ref.argmax())
    print(
        f"first token: device {first} {show(first)}  "
        f"reference {rfirst} {show(rfirst)}"
    )
    if not c >= a.tol:  # also catches NaN
        fails.append(f"logit cosine {c:.5f} < {a.tol}")

    # two tokens within bf16 resolution of each other, in either the
    # device's logits or the reference's, are the same first token
    def tied(v, a, b):
        return v[b] >= float(v[a]) - abs(float(v[a])) * 2**-7

    if first != rfirst and not (
        tied(logits, first, rfirst) or tied(ref, rfirst, first)
    ):
        fails.append("first token differs from the reference")
    if fails:
        print("GATE FAIL: " + "; ".join(fails))
        sys.exit(1)
    print("GATE PASS")


def bench(name, argv):
    from air_examples.llms.shared.fused_prefill import dense

    ap = argparse.ArgumentParser()
    ap.add_argument("build_dir")
    ap.add_argument("--lengths", required=True, help="comma-separated prompt lengths")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--model", default=None, help="bundle file or directory")
    a = ap.parse_args(argv)

    vocab = MODELS[name].vocab
    pf = dense.load(name, a.build_dir, a.model)
    for n in (int(x) for x in a.lengths.split(",") if x.strip()):
        ids = [(7 + 13 * i) % vocab for i in range(n)]
        pf.prefill(ids)
        ts = []
        for _ in range(a.repeat):
            t0 = time.perf_counter()
            pf.prefill(ids)
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        print(
            f"[bench] prefill L={n} median {ts[len(ts) // 2]:.1f} ms min {ts[0]:.1f} ms",
            flush=True,
        )


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("build", "verify", "bench"):
        sys.exit(__doc__)
    cmd, name, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    if name not in MODELS:
        sys.exit(f"unknown model {name}; one of {', '.join(MODELS)}")
    if cmd == "build":
        ap = argparse.ArgumentParser()
        ap.add_argument("--max-len", type=int, default=None)
        a, rest = ap.parse_known_args(rest)
        ref = f"dense:{name}"
        if a.max_len is not None:
            lkp = MODELS[name].lkp
            if a.max_len <= 0 or a.max_len % lkp:
                sys.exit(f"--max-len must be a positive multiple of {lkp}")
            ref += f":{a.max_len}"
        built = build(ref, rest)
        # the run-time shape GEMM prefill beside it, for the models it takes
        from air_examples.llms.shared.fused_prefill import rt_dense

        rt_dense.build(
            MODELS[name], built.out, a.max_len or MODELS[name].max_len, built.j
        )
    elif cmd == "bench":
        bench(name, rest)
    else:
        verify(name, rest)


if __name__ == "__main__":
    main()
