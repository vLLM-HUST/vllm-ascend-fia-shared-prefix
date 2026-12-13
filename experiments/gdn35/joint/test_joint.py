"""CPU tests for the worker routing and offline comparisons."""

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def module(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name(name + ".py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ForkTest(unittest.TestCase):
    def setUp(self):
        with (
            patch.dict(os.environ, ARM="D"),
            patch.dict(
                sys.modules,
                {
                    k: SimpleNamespace()
                    for k in ("torch", "torch_npu", "branch", "compact")
                },
            ),
        ):
            self.worker = module("joint")

    def prefill(self):
        return SimpleNamespace(
            num_scheduled_tokens=dict.fromkeys("abcd", 1024),
            scheduled_new_reqs=[
                SimpleNamespace(prompt_token_ids=[7] * 1024, num_computed_tokens=0)
                for _ in range(4)
            ],
            scheduled_spec_decode_tokens={},
        )

    def decode(self, ids="abcd"):
        return SimpleNamespace(
            num_scheduled_tokens=dict.fromkeys(ids, 2),
            scheduled_new_reqs=[],
            scheduled_spec_decode_tokens={k: [7] for k in ids},
        )

    def test_only_first_step_can_share_parent(self):
        w = self.worker
        w.schedule(self.prefill())
        self.assertTrue(w.label)
        w.schedule(self.decode())
        self.assertEqual(w.step, 1)
        w.schedule(self.decode())
        self.assertEqual(w.step, 2)
        w.schedule(self.decode("abce"))
        self.assertFalse(w.eligible)
        w.schedule(self.decode())
        self.assertFalse(w.eligible)

    def test_no_partial_match_or_cached_rows(self):
        for field in ("tokens", "cached", "draft", "chunk"):
            p = self.prefill()
            d = self.decode()
            if field == "tokens":
                p.scheduled_new_reqs[1].prompt_token_ids[-1] = 8
            elif field == "cached":
                p.scheduled_new_reqs[0].num_computed_tokens = 128
            elif field == "draft":
                d.scheduled_spec_decode_tokens.pop("c")
            else:
                p.num_scheduled_tokens["a"] = 512
            self.worker.schedule(p)
            self.worker.schedule(d)
            self.assertFalse(self.worker.eligible)

    def test_selection_and_capacity(self):
        w = self.worker
        w.verified = True
        entry = object()
        w.graphs[id(entry)] = [("fork", 0), ("suffix", 1)]
        w.pages = [(None, None, None, 128)]
        w.schedule(self.prefill())
        ctx = SimpleNamespace(is_draft_model=False)
        with patch.dict(
            sys.modules,
            {"vllm_ascend.ascend_forward_context": SimpleNamespace(_EXTRA_CTX=ctx)},
        ):
            for step in range(1, 66):
                w.schedule(self.decode())
                selected = w.select(entry)
                if step == 65:
                    self.assertIsNone(selected)
                else:
                    self.assertEqual(selected[0], "fork" if step == 1 else "suffix")
                ctx.is_draft_model = True
                self.assertIsNone(w.select(entry))
                ctx.is_draft_model = False
        self.assertEqual(sum(w.hits), 1)
        self.assertEqual(len(w.hits), 64)

    def test_first_difference(self):
        report = module("report")

        def rows(ids, finish="stop"):
            return [
                {"batch": 1, "requests": [{"id": "x", "ids": ids, "finish": finish}]}
            ]

        a = rows([1, 2])
        self.assertEqual(report.diff(a, a), [])
        self.assertEqual(report.diff(a, rows([1, 3])), [["x", 1]])
        self.assertEqual(report.diff(a, rows([1])), [["x", 1]])
        self.assertEqual(report.diff(a, rows([1, 2], "length")), [["x", 2]])
