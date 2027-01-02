# Copyright (C) 2027, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""fused_prefill.prompt_rows: the prompt checks and the row a continued prefill runs from (the kept prefix's block),
as RtPrefill (64-row blocks) and MoEPrefill (128) take them, and the decode rows MoEPrefill.import_kv takes.
Host only."""

import unittest

from shared.fused_prefill.prompt_rows import check_prompt, import_rows, resume_from


class CheckPrompt(unittest.TestCase):
    def test_takes(self):
        check_prompt(300, 0, 4096)
        check_prompt(300, 299, 4096)
        check_prompt(4096, 100, 4096)

    def test_rejects(self):
        for n, past in ((4097, 0), (300, 300), (300, -1), (0, 0)):
            with self.assertRaises(ValueError):
                check_prompt(n, past, 4096)


class ResumeFrom(unittest.TestCase):
    kept = list(range(1000, 1700))  # the last prompt's ids, 700 rows

    def test_block_of_the_kept_prefix(self):
        ids = self.kept + [5] * 100
        for past, block, want in (
            (700, 128, 640),
            (700, 64, 640),
            (129, 128, 128),
            (127, 128, 0),
            (1, 64, 0),
        ):
            self.assertEqual(resume_from(self.kept, 700, ids, past, block), want)

    def test_valid_rows_only(self):
        ids = self.kept + [5] * 100
        self.assertEqual(resume_from(self.kept, 300, ids, 700, 128), 256)
        self.assertEqual(resume_from(self.kept, 0, ids, 700, 128), 0)

    def test_first_differing_token(self):
        ids = list(self.kept)
        ids[200] = 7
        self.assertEqual(resume_from(self.kept, 700, ids, 700, 128), 128)

    def test_past_beyond_the_prompt(self):
        # a shorter prompt than the kept one, past past its end: the scan stops at its length
        ids = self.kept[:150]
        self.assertEqual(resume_from(self.kept, 700, ids, 700, 128), 128)


class ImportRows(unittest.TestCase):
    kept = list(range(1000, 1700))

    def test_rows_past_the_kept_chunk(self):
        ids = self.kept + [5] * 100  # 100 decoded tokens
        self.assertEqual(import_rows(self.kept, 700, ids, 4096, 128), (640, 800))

    def test_nothing_to_take(self):
        self.assertIsNone(import_rows(self.kept, 700, self.kept, 4096, 128))
        self.assertIsNone(import_rows(self.kept, 0, self.kept + [5], 4096, 128))

    def test_longer_than_max_len(self):
        with self.assertRaises(ValueError):
            import_rows(self.kept, 700, self.kept + [5] * 4000, 4096, 128)


if __name__ == "__main__":
    unittest.main()
