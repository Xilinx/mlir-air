# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Models the nightly runs but does not publish (generate_readme.LLM_UNPUBLISHED)
stay off the LLM page and the history chart, while their history rows stay."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
EXAMPLES = BENCH.parents[1]


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


generate_readme = _load(EXAMPLES / "generate_readme.py")
generate_perf_history = _load(EXAMPLES / "generate_perf_history.py")

HIDDEN, SHOWN = "qwen3_4b", "qwen3_4b_q4nx"


def row(model):
    return {
        "model": model,
        "timestamp_utc": "2026-12-28T10:00:00Z",
        "date": "2026-12-28",
        "run_id": 1,
        "verify_status": "pass",
        "ttft_ms": 100.0,
        "decode_tokens_per_sec": 20.0,
        "context_len": 2048,
    }


class Unpublished(unittest.TestCase):
    def setUp(self):
        self.assertIn(HIDDEN, generate_readme.LLM_UNPUBLISHED)
        self.assertNotIn(SHOWN, generate_readme.LLM_UNPUBLISHED)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.hist = Path(d.name, "history.ndjson")
        self.hist.write_text(
            "\n".join(json.dumps(row(m)) for m in (HIDDEN, SHOWN)) + "\n"
        )

    def test_page_has_no_row_for_it(self):
        curve = lambda m: {  # noqa: E731
            "model": m,
            "points": [{"context_len": 2048, "decode_tokens_per_sec": 2.0}],
        }
        page = generate_readme.render_llm_benchmark(
            None,
            history_path=self.hist,
            sweep_recs=[curve(HIDDEN)],
            prefill_sweep_recs=[
                {"model": HIDDEN, "points": [{"prefill_len": 2048, "ttft_ms": 1.0}]}
            ],
        )
        self.assertNotIn(f"llms/{HIDDEN}/", page)
        self.assertIn(f"llms/{SHOWN}/", page)

    def test_history_chart_skips_it(self):
        rows = generate_perf_history.load_history(self.hist)
        self.assertEqual([r["model"] for r in rows], [SHOWN])


if __name__ == "__main__":
    unittest.main()
