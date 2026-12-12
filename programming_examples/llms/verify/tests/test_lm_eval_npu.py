# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""lm_eval_npu.py against a fake runner and tokenizer (no NPU, no weights)."""

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lm_eval_npu as le  # noqa: E402

try:
    import lm_eval  # noqa: F401
except ImportError:
    lm_eval = None

VOCAB = 10


class CharTokenizer:
    """One token per character, digits only; 9 is EOS."""

    bos_token_id = None
    bos_token = None
    eos_token_id = 9

    def encode(self, text, add_special_tokens=False):
        return [int(c) for c in text if c.isdigit()]

    def decode(self, ids):
        return "".join(str(i) for i in ids)


class CountingRunner:
    """Next token is always (last token + 1) % VOCAB."""

    def __init__(self):
        self.prefills = 0

    @staticmethod
    def _logits(tok):
        row = np.zeros(VOCAB, np.float32)
        row[(tok + 1) % VOCAB] = 5.0
        return row

    def prefill_logits(self, toks, logits_from):
        self.prefills += 1
        return np.stack([self._logits(t) for t in toks[logits_from:]])

    def prefill(self, toks):
        self.prompt = list(toks)
        return SimpleNamespace(top1_token=(int(toks[-1]) + 1) % VOCAB)

    def decode_step(self, tok, pos):
        return SimpleNamespace(top1_token=(tok + 1) % VOCAB)


def req(*args):
    return SimpleNamespace(args=args)


@unittest.skipIf(lm_eval is None, "needs lm_eval")
class NpuLMTest(unittest.TestCase):
    def setUp(self):
        self.runner = CountingRunner()
        self.lm = le._lm_class()(self.runner, CharTokenizer(), None, 64, 64)

    def test_shared_context_single_token_choices_share_a_prefill(self):
        res = self.lm.loglikelihood([req("123", "4"), req("123", "5"), req("123", "6")])
        self.assertEqual(self.runner.prefills, 1)
        self.assertEqual([g for _, g in res], [True, False, False])
        self.assertGreater(res[0][0], res[1][0])

    def test_multi_token_continuation(self):
        ((lp, greedy),) = self.lm.loglikelihood([req("12", "345")])
        self.assertTrue(greedy)
        self.assertAlmostEqual(lp, 3 * float(-np.log1p(9 * math.exp(-5))), places=4)

    def test_empty_context_starts_from_eos(self):
        ((lp, greedy),) = self.lm.loglikelihood([req("", "0")])
        self.assertTrue(greedy)

    def test_generate_stops_at_until_and_eos(self):
        out = self.lm.generate_until(
            [
                req("1", {"until": ["4"], "max_gen_toks": 20}),
                req("6", {"until": [], "max_gen_toks": 20}),
            ]
        )
        self.assertEqual(out, ["23", "78"])

    def test_generate_stops_at_any_stop_id(self):
        lm = le._lm_class()(self.runner, CharTokenizer(), None, 64, 64, {5})
        self.assertEqual(
            lm.generate_until([req("1", {"until": [], "max_gen_toks": 20})]), ["234"]
        )

    def test_prompt_cut_leaves_the_whole_budget(self):
        lm = le._lm_class()(self.runner, CharTokenizer(), None, 8, 8)
        lm.generate_until([req("12345678", {"until": [], "max_gen_toks": 3})])
        self.assertEqual(self.runner.prompt, [4, 5, 6, 7, 8])
        with self.assertRaises(ValueError):
            lm.generate_until([req("1", {"until": [], "max_gen_toks": 8})])


class BosTokenizer(CharTokenizer):
    """CharTokenizer whose BOS (id 8) is spelled "<s>"."""

    bos_token_id = 8
    bos_token = "<s>"

    def encode(self, text, add_special_tokens=False):
        if text.startswith("<s>"):
            return [8] + super().encode(text[3:])
        return super().encode(text)


@unittest.skipIf(lm_eval is None, "needs lm_eval")
class ChatPromptTest(unittest.TestCase):
    def test_no_second_bos_after_a_template(self):
        runner = CountingRunner()
        lm = le._lm_class()(runner, BosTokenizer(), 8, 64, 64)
        lm.generate_until([req("<s>12", {"until": [], "max_gen_toks": 2})])
        self.assertEqual(runner.prompt, [8, 1, 2])
        lm.generate_until([req("12", {"until": [], "max_gen_toks": 2})])
        self.assertEqual(runner.prompt, [8, 1, 2])


class PlainGreedyTest(unittest.TestCase):
    def test_reference_decodes_plain_greedy(self):
        try:
            from transformers import GenerationConfig
        except ImportError:
            self.skipTest("transformers not installed")
        model = SimpleNamespace(
            generation_config=GenerationConfig(
                do_sample=True,
                temperature=0.7,
                top_k=20,
                repetition_penalty=1.1,
                eos_token_id=[7, 9],
                pad_token_id=9,
            )
        )
        le.plain_greedy(model)
        gc = model.generation_config
        self.assertFalse(gc.do_sample)
        self.assertIn(gc.repetition_penalty, (None, 1.0))
        self.assertEqual(gc.eos_token_id, [7, 9])
        self.assertEqual(gc.pad_token_id, 9)


class DatedTemplate:
    """A tokenizer whose chat template writes a date into its system prompt."""

    def __init__(self, date):
        self.date, self.kwargs = date, None

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        return f"Current date: {self.date}\n{messages[-1]['content']}"


class StatsTest(unittest.TestCase):
    def test_chat_only_for_chat_tasks_when_both_sides_have_a_template(self):
        chat = SimpleNamespace(chat_template="{{ messages }}")
        plain = SimpleNamespace(chat_template=None)
        self.assertEqual(
            le.chat_tasks(["gsm8k", "mmlu"], chat, chat),
            {"gsm8k": True, "mmlu": False},
        )
        self.assertEqual(le.chat_tasks(["gsm8k"], chat, plain), {"gsm8k": False})

    def test_rendered_template_follows_what_the_template_writes(self):
        # A template that writes the date into its system prompt renders
        # differently on another day, so a cached reference keyed on it is
        # not reused for prompts it was not scored on.
        a, b = DatedTemplate("2026-12-02"), DatedTemplate("2026-12-03")
        self.assertNotEqual(le.rendered_template(a), le.rendered_template(b))
        self.assertEqual(le.rendered_template(a), le.rendered_template(a))
        self.assertEqual(a.kwargs["reasoning_effort"], "low")

    def test_thinking_goes_off_by_the_switch_the_template_has(self):
        # Qwen4's template takes enable_thinking and reasoning_effort and
        # rejects enable_thinking=False beside reasoning_effort=low.
        both = (
            "{% if enable_thinking is defined and not enable_thinking"
            " and reasoning_effort is defined and reasoning_effort != 'off' %}"
            "{{ raise_exception('Conflicting thinking settings') }}{% endif %}"
            "{{ messages[-1]['content'] }}"
        )
        switch = "{% if enable_thinking %}<think>{% endif %}{{ messages }}"
        effort = "Reasoning: {{ reasoning_effort }}"
        for template, want in (
            (both, {"enable_thinking": False}),
            (switch, {"enable_thinking": False}),
            (effort, {"reasoning_effort": "low"}),
            (None, {"reasoning_effort": "low"}),
        ):
            got = le.chat_args(SimpleNamespace(chat_template=template))
            self.assertEqual(got, want, template)
        import jinja2

        def raise_exception(msg):
            raise jinja2.TemplateError(msg)

        env = jinja2.Environment()
        env.globals["raise_exception"] = raise_exception
        msgs = [{"role": "user", "content": "1 + 1 ="}]
        args = le.chat_args(SimpleNamespace(chat_template=both))
        self.assertEqual(env.from_string(both).render(messages=msgs, **args), "1 + 1 =")
        with self.assertRaises(jinja2.TemplateError):
            env.from_string(both).render(
                messages=msgs, enable_thinking=False, reasoning_effort="low"
            )

    def test_a_date_change_during_the_run_stops_it(self):
        keyed = le.rendered_template(DatedTemplate("2026-12-02"))
        le.check_same_template(DatedTemplate("2026-12-02"), keyed)
        with self.assertRaises(SystemExit):
            le.check_same_template(DatedTemplate("2026-12-03"), keyed)

    def test_the_reference_subprocess_writes_the_file_its_parent_reads(self):
        args = SimpleNamespace(ref_cache=None, cache_dir="/c", tasks=["gsm8k"])
        own = le.reference_cache(args, "org/m", "abcd1234")
        self.assertEqual(own, Path("/c/org--m.lm_eval.gsm8k.abcd1234.json"))
        # The subprocess is handed the parent's file, whatever key it computes.
        args.ref_cache = str(own)
        self.assertEqual(le.reference_cache(args, "org/m", "ffff0000"), own)

    def test_mcnemar(self):
        self.assertEqual(le.mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(le.mcnemar_p(0, 6), 2 / 64)
        self.assertEqual(le.mcnemar_p(5, 5), 1.0)

    def test_group_shots(self):
        shots = {"gsm8k": 5, "mmlu_anatomy": 0, "mmlu_virology": 0}
        self.assertEqual(le.group_shots(shots), {"gsm8k": 5, "mmlu": 0})
        self.assertEqual(le.group_shots({"mmlu_a": 0, "mmlu_b": 5}), {"mmlu": None})

    def test_compare_pairs_items(self):
        npu = {"gsm8k": {"a:0": 1.0, "a:1": 0.0, "a:2": 1.0, "a:3": 1.0}}
        ref = {"gsm8k": {"a:0": 1.0, "a:1": 1.0, "a:2": 0.0, "a:9": 1.0}}
        r = le.compare(npu, ref)["gsm8k"]
        self.assertEqual(r["n"], 3)
        self.assertEqual((r["npu_only_right"], r["ref_only_right"]), (1, 1))
        self.assertAlmostEqual(r["npu"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
