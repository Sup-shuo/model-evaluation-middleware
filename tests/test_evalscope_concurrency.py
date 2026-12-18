"""Check the effective EvalScope worker limit and its comparison evidence."""

import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from model_evaluation.adapters.backend.vllm import impl as vllm
from model_evaluation.adapters.evaluator.evalscope import impl
from model_evaluation.sdk.runtime import AdapterError
from model_evaluation.summary_conditions import comparison_conditions


def request():
    return {
        "service": {
            "model": {"id": "fixture"},
            "protocols": {
                "openai_chat": {"url": "http://localhost:8080/v1/chat/completions"}
            },
        },
        "task": {"task_id": "fixture"},
        "evaluation": {"parameters": {}},
        "output_root": str(Path.cwd()),
    }


class EvalScopeConcurrencyTests(unittest.TestCase):
    def check_batch(self, inputs, expected):
        before = deepcopy(inputs)
        process = impl.plan_evaluate(inputs, {})["process"]
        self.assertEqual(inputs, before)
        argv = process["argv"]
        self.assertEqual(argv.count("--eval-batch-size"), 1)
        self.assertEqual(argv[argv.index("--eval-batch-size") + 1], str(expected))
        evidence = process["metadata"]["comparison_evaluator"]
        self.assertEqual(evidence["eval_batch_size"], expected)
        self.assertEqual(
            evidence["requested_eval_batch_size"],
            inputs["evaluation"]["parameters"].get("eval_batch_size", 8),
        )
        self.assertEqual(
            evidence["recommended_concurrency"],
            inputs["service"].get("limits", {}).get("recommended_concurrency"),
        )
        return evidence

    def test_vllm_concurrency_reaches_mmstar_worker_pool(self):
        inputs = request()
        start = vllm.plan_start(
            {
                "model": {"id": "fixture"},
                "deployment": {
                    "management": {"mode": "attached"},
                    "endpoint": {"base_url": "http://localhost:8080/v1"},
                    "parameters": {"num_concurrent": 1},
                },
            },
            {},
        )
        models = {"data": [{"id": "fixture", "max_model_len": 32768}]}
        chat = {"choices": [{"message": {"content": "Hi"}}]}
        with (
            patch.object(vllm, "request_json", return_value=(200, models)),
            patch.object(
                vllm,
                "probe_completion_capabilities",
                return_value=(True, False, False, {}),
            ),
            patch.object(vllm, "optional_json_probe", return_value=(True, chat, None)),
        ):
            inputs["service"] = vllm.probe_service({"attach": start["attach"]}, {})
        for mode in ("direct", "thinking"):
            with self.subTest(mode=mode):
                params = inputs["evaluation"]["parameters"]
                params.update(
                    eval_batch_size=8, max_tokens=16384, mmstar_answer_protocol=mode
                )
                inputs["task"] = {
                    "task_id": "mm_star",
                    "metadata": {
                        "mmstar_answer_protocol": impl.answer_protocol(params),
                        "evalscope_result_validation": {"require_images": True},
                    },
                }
                self.check_batch(inputs, 1)

    def test_service_limit_never_increases_batch_size(self):
        for batch, cap, expected in (
            (None, None, 8),
            (None, 2, 2),
            (4, None, 4),
            (4, 4, 4),
            (4, 16, 4),
            (16, 3, 3),
        ):
            with self.subTest(batch=batch, cap=cap):
                inputs = request()
                if batch is not None:
                    inputs["evaluation"]["parameters"]["eval_batch_size"] = batch
                if cap is not None:
                    inputs["service"]["limits"] = {"recommended_concurrency": cap}
                self.check_batch(inputs, expected)

    def test_invalid_limits_fail_instead_of_lifting_the_cap(self):
        for value in (0, -1, False, 1.5, "2", None):
            with self.subTest(value=value):
                inputs = request()
                inputs["service"]["limits"] = {"recommended_concurrency": value}
                with self.assertRaisesRegex(AdapterError, "recommended_concurrency"):
                    impl.plan_evaluate(inputs, {})
                inputs = request()
                inputs["evaluation"]["parameters"]["eval_batch_size"] = value
                with self.assertRaisesRegex(AdapterError, "eval_batch_size"):
                    impl.plan_evaluate(inputs, {})

    def test_comparison_keeps_historical_batch_when_execution_is_missing(self):
        inputs = request()
        inputs["evaluation"]["parameters"]["eval_batch_size"] = 8
        inputs["service"]["limits"] = {"recommended_concurrency": 1}
        frozen = {
            "model": {},
            "benchmark": {},
            "evaluator": inputs["evaluation"],
            "backend": {"parameters": {"num_concurrent": 1}},
        }
        evidence = self.check_batch(inputs, 1)
        for metadata, expected in (
            ({"comparison_execution": {"evaluator": evidence}}, 1),
            ({"comparison_execution": {"evaluator": {"eval_batch_size": 8}}}, 8),
            ({}, 8),
        ):
            conditions = comparison_conditions(
                frozen, {}, metadata, "evalscope", "vllm", "mmstar", is_derived=False
            )
            self.assertEqual(conditions["alignment"]["Evaluation batch size"], expected)
