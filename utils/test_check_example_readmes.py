#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Unit tests for check_example_readmes.py. Run: python3 utils/test_check_example_readmes.py

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_example_readmes import check_text  # noqa: E402


class CheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "exists.md").write_text("x")
        self.readme = self.dir / "README.md"

    def tearDown(self):
        self.tmp.cleanup()

    def errors(self, text):
        return check_text(self.readme, text)

    def test_inline_perf(self):
        for text in [
            "decode runs at 12.5 tok/s",
            "TTFT is 1.58 s",
            "97.8 ms per token",
            "reads 57.7 GB/s",
            "4.0x faster than before",
            "a speedup of 1.2",
        ]:
            self.assertTrue(self.errors(text), text)

    def test_inline_code_is_exempt(self):
        self.assertEqual(self.errors("the pair `s q = 16 s hi - 128 s`"), [])

    def test_unit_in_table_header(self):
        text = "| P | fused prefill (ms) |\n| --- | ---: |\n| 512 | 286 |\n"
        self.assertEqual(len(self.errors(text)), 1)

    def test_word_in_table_header(self):
        text = "| model | TTFT | decode |\n|---|---|---|\n| a | 1.9 | 12 |\n"
        self.assertEqual(len(self.errors(text)), 1)

    def test_design_table_passes(self):
        text = "| Input length P | KV capacity C |\n| --- | --- |\n| 512 | 1024 |\n"
        self.assertEqual(self.errors(text), [])

    def test_timing_column_ends_with_table(self):
        text = "| x (ms) |\n|---|\n| n/a |\n\n| P | C |\n|---|---|\n| 1 | 2 |\n"
        self.assertEqual(self.errors(text), [])

    def test_links(self):
        self.assertEqual(self.errors("[a](exists.md) [b](exists.md#x)"), [])
        self.assertEqual(self.errors("[a](https://example.com/missing.md)"), [])
        self.assertEqual(len(self.errors("[a](missing.md)")), 1)
        self.assertEqual(len(self.errors('[a](missing.md "Design notes")')), 1)
        self.assertEqual(len(self.errors("[a](<missing.md>)")), 1)

    def test_reference_links(self):
        self.assertEqual(self.errors("[a][r]\n\n[r]: exists.md\n"), [])
        self.assertEqual(len(self.errors("[a][r]\n\n[r]: missing.md\n")), 1)
        self.assertEqual(self.errors("[r]: https://example.com/x\n"), [])

    def test_home_path(self):
        self.assertEqual(len(self.errors("see /home/someone/data")), 1)
        self.assertEqual(self.errors("defaults to `~/q4nx_data`"), [])


if __name__ == "__main__":
    unittest.main()
