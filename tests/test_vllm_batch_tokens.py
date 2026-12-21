import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from model_evaluation.adapters.backend.vllm import dispatch_inputs, impl, preflight
from model_evaluation.sdk.runtime import AdapterError


class VllmBatchTokenTests(unittest.TestCase):
    def args(self, root, params):
        return {
            "model": {"id": "model"},
            "deployment": {
                "management": {"mode": "managed"},
                "model_location": {"local_path": str(root)},
                "parameters": params,
            },
        }

    def test_same_batch_limit_reaches_service_and_engine_config(self):
        class Engine:
            def __init__(
                self,
                model,
                tokenizer,
                max_model_len,
                tensor_parallel_size,
                dtype,
                max_num_batched_tokens,
            ):
                self.budget = max_num_batched_tokens

            def create_engine_config(self):
                return SimpleNamespace(
                    scheduler_config=SimpleNamespace(
                        max_num_batched_tokens=self.budget
                    ),
                    model_config=SimpleNamespace(max_model_len=8192),
                )

        class Wrong(Engine):
            def create_engine_config(self):
                v = super().create_engine_config()
                v.scheduler_config.max_num_batched_tokens = 5776
                return v

        class Unsupported:
            def __init__(
                self, model, tokenizer, max_model_len, tensor_parallel_size, dtype
            ):
                raise AssertionError("missing parameter must fail before instantiation")

        with tempfile.TemporaryDirectory() as td:
            for params in (
                {"max_num_batched_tokens": 8192},
                {"extra_args": ["--max-num-batched-tokens", "8192"]},
                {"extra_args": ["--max_num_batched_tokens=8192"]},
            ):
                inp = self.args(td, params)
                payload = json.loads(
                    impl.plan_preflight(inp, {})["probes"][1]["process"]["argv"][-1]
                )
                self.assertEqual(payload["max_num_batched_tokens"], 8192)
                argv = impl.plan_start(inp, {})["process"]["argv"]
                self.assertEqual(
                    sum(
                        a.split("=")[0].replace("_", "-") == "--max-num-batched-tokens"
                        for a in argv
                    ),
                    1,
                )
                for backend, code in [
                    (Engine, None),
                    (Wrong, "MODEL_CONFIG_INCOMPATIBLE"),
                    (Unsupported, "BACKEND_API_INCOMPATIBLE"),
                ]:
                    modules = {
                        "vllm.engine.arg_utils": SimpleNamespace(EngineArgs=backend),
                        "vllm.platforms": SimpleNamespace(
                            current_platform=SimpleNamespace(device_name="test")
                        ),
                    }
                    with (
                        self.subTest(params=params, backend=backend.__name__),
                        patch.dict(sys.modules, modules),
                    ):
                        if code:
                            with self.assertRaises(
                                preflight.PreflightFailure
                            ) as failure:
                                preflight._engine_config(payload)
                            self.assertEqual(failure.exception.code, code)
                        else:
                            observed = preflight._engine_config(payload)
                            self.assertEqual(
                                observed["resolved_max_num_batched_tokens"], 8192
                            )

    def test_duplicate_and_nonpositive_fail_before_reading_weights(self):
        with tempfile.TemporaryDirectory() as td:
            for params in (
                {"max_num_batched_tokens": 0},
                {
                    "max_num_batched_tokens": 8192,
                    "extra_args": ["--max-num-batched-tokens", "8192"],
                },
                {
                    "extra_args": [
                        "--max_num_batched_tokens=8192",
                        "--max-num-batched-tokens",
                        "4096",
                    ]
                },
                {"extra_args": ["--max-num-batched-tokens", "0"]},
            ):
                for operation in (
                    impl.plan_preflight,
                    impl.plan_start,
                    impl.requirements,
                    dispatch_inputs.check_inputs,
                ):
                    with (
                        self.subTest(operation=operation.__name__, params=params),
                        self.assertRaises(AdapterError),
                    ):
                        operation(self.args(td, params), {})

    def test_service_advertises_the_lower_worker_and_sequence_limit(self):
        with tempfile.TemporaryDirectory() as td:
            for workers, sequences in ((4, 8), (8, 2), (32, 32)):
                inputs = self.args(
                    td, dict(num_concurrent=workers, max_num_seqs=sequences)
                )
                plan = impl.plan_start(inputs, {})
                self.assertEqual(
                    plan["attach"]["num_concurrent"], min(workers, sequences)
                )
                argv = plan["process"]["argv"]
                self.assertEqual(argv[argv.index("--max-num-seqs") + 1], str(sequences))
