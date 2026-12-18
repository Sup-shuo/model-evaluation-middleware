from __future__ import annotations

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

from model_evaluation.adapters.backend.tinyllava.driver import TinyLlavaDriver
from model_evaluation.adapters.backend.transformers.driver import (
    TransformersCausalLMDriver,
)
from model_evaluation.sdk.native_backend import NativeDriverError
from model_evaluation.sdk.native_backend.generation import (
    finish_reason,
    generation_limit,
)


class NativeGenerationStopTests(unittest.TestCase):
    def test_stop_at_budget_and_actual_count(self):
        self.assertEqual(finish_reason([4, 0], 0, 2), "stop")
        self.assertEqual(finish_reason([4, 8], [2, 8], 2), "stop")
        self.assertEqual(finish_reason([4, 8], [2, 3], 2), "length")
        self.assertEqual(finish_reason([4], None, 2), "stop")
        for ids in ([], [4, 5, 8]):
            with self.assertRaises(NativeDriverError):
                finish_reason(ids, 8, 2)

    def test_budgets(self):
        self.assertEqual(generation_limit({}, default=64), 64)
        for key in ("max_tokens", "max_new_tokens", "max_completion_tokens"):
            self.assertEqual(generation_limit({key: 1}, default=64), 1)
            for invalid in (0, -1, False, "1", 1.5):
                with self.assertRaises(NativeDriverError):
                    generation_limit({key: invalid}, default=64)
        with self.assertRaises(NativeDriverError):
            generation_limit({"max_tokens": 2, "max_new_tokens": 3}, default=64)

    def test_transformers_uses_generated_ids_and_respects_explicit_stop(self):
        driver = TransformersCausalLMDriver({})
        driver._descriptor = {"context_length": 5}
        driver._inputs = lambda text: {"input_ids": SimpleNamespace(shape=(1, 3))}
        driver.torch = SimpleNamespace(inference_mode=nullcontext)
        driver.tokenizer = SimpleNamespace(eos_token_id=9, decode=Mock())
        driver.model = SimpleNamespace(
            generation_config=SimpleNamespace(eos_token_id=[2, 8]),
            generate=Mock(),
        )

        class Sequence:
            def __getitem__(self, index):
                self.last_index = index
                return self

            def tolist(self):
                return self.ids

        result = Sequence()
        driver.model.generate.return_value = result
        for ids, text, stops, expected in (
            ([4, 8], "A", [], "stop"),
            ([4, 9], "A", [], "length"),
            ([4, 9], "AEND", ["END"], "stop"),
        ):
            driver.tokenizer.decode.return_value = text
            result.ids = ids
            out = driver.completion("q", {"max_completion_tokens": 2, "stop": stops})
            self.assertEqual(result.last_index, (0, slice(3, None)))
            self.assertEqual(out["text"], "A")
            self.assertEqual(out["finish_reason"], expected)
            self.assertEqual(out["completion_tokens"], 2)
        with self.assertRaisesRegex(NativeDriverError, "context"):
            driver.completion("q", {"max_tokens": 3})

    def test_tinyllava_tracks_the_batch_that_chat_decoded(self):
        driver = TinyLlavaDriver({})
        driver._text_and_image = lambda messages: ("q", "local")
        driver._validate_image = lambda image: image
        driver.tokenizer = SimpleNamespace(
            encode=Mock(return_value=[1]),
            batch_decode=Mock(return_value=["A"]),
            eos_token_id=9,
        )
        language = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=2))

        def chat(tokenizer, max_new_tokens, **kwargs):
            self.assertEqual(max_new_tokens, 2)
            return tokenizer.batch_decode([ids], skip_special_tokens=True)[0], 0.1

        driver.model = SimpleNamespace(language_model=language, chat=chat)
        for ids, expected in (([4, 2], "stop"), ([4, 9], "length")):
            out = driver.chat([], {"max_tokens": 2})
            self.assertEqual(out["finish_reason"], expected)
            self.assertEqual(out["completion_tokens"], 2)
        driver.model.chat = lambda **kwargs: ("A", 0.1)
        with self.assertRaisesRegex(NativeDriverError, "token IDs"):
            driver.chat([], {"max_tokens": 2})
