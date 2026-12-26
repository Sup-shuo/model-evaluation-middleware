import importlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft202012Validator

from model_evaluation.adapters.backend.vllm import impl, preflight
from model_evaluation.adapters.evaluator.evalscope import impl as evalscope_impl
from model_evaluation.sdk.runtime import AdapterError

VLLM_SCHEMA = json.loads(
    (Path(impl.__file__).resolve().with_name("user_parameters.schema.json")).read_text(
        encoding="utf-8"
    )
)


class VllmRuntimeGuardsTests(unittest.TestCase):
    def _managed_inputs(self, root, params):
        return {
            "model": {"id": "model"},
            "deployment": {
                "management": {"mode": "managed"},
                "model_location": {"local_path": str(root)},
                "parameters": params,
            },
        }

    def test_runtime_timeout_parameters_inject_env_and_validate_schema(self):
        validator = Draft202012Validator(VLLM_SCHEMA)
        params = {
            "execute_model_timeout_seconds": 1800,
            "rpc_timeout_ms": 1800000,
            "engine_iteration_timeout_seconds": 1800,
        }
        self.assertTrue(validator.is_valid(params))
        with tempfile.TemporaryDirectory() as td:
            env = impl.plan_start(self._managed_inputs(td, params), {})["process"][
                "env_patch"
            ]["set"]
            self.assertEqual(env["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"], "1800")
            self.assertEqual(env["VLLM_RPC_TIMEOUT"], "1800000")
            self.assertEqual(env["VLLM_ENGINE_ITERATION_TIMEOUT_S"], "1800")

            default_env = impl.plan_start(self._managed_inputs(td, {}), {})["process"][
                "env_patch"
            ]["set"]
            self.assertNotIn("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", default_env)
            self.assertNotIn("VLLM_RPC_TIMEOUT", default_env)
            self.assertNotIn("VLLM_ENGINE_ITERATION_TIMEOUT_S", default_env)

    def test_invalid_runtime_timeout_parameters_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            for bad in (
                {"execute_model_timeout_seconds": 0},
                {"execute_model_timeout_seconds": True},
                {"rpc_timeout_ms": 0},
                {"rpc_timeout_ms": 1.5},
                {"engine_iteration_timeout_seconds": -10},
            ):
                with self.subTest(bad=bad):
                    with self.assertRaises(AdapterError) as ctx:
                        impl.requirements(self._managed_inputs(td, bad), {})
                    self.assertEqual(ctx.exception.code, "CONFIG_INVALID")

    def test_cpu_device_and_silent_cpu_offload_are_rejected_by_default(self):
        with tempfile.TemporaryDirectory() as td:
            for extra in (
                ["--device", "cpu"],
                ["--device=CPU"],
                ["--cpu-offload-gb", "16"],
                ["--cpu-offload-gb=51.5"],
                ["--offload-backend", "uva"],
                ["--offload-backend=uva"],
            ):
                with self.subTest(extra=extra):
                    with self.assertRaises(AdapterError) as ctx:
                        impl.plan_start(
                            self._managed_inputs(td, {"extra_args": extra}), {}
                        )
                    self.assertEqual(ctx.exception.code, "CONFIG_CONFLICT")

            # Explicit zero offload remains allowed by default.
            argv = impl.plan_start(
                self._managed_inputs(td, {"extra_args": ["--cpu-offload-gb", "0"]}), {}
            )["process"]["argv"]
            self.assertIn("--cpu-offload-gb", argv)

            # Explicit opt-in allows positive offload flags, while --device cpu stays forbidden.
            argv_opt_in = impl.plan_start(
                self._managed_inputs(
                    td,
                    {
                        "allow_cpu_offload": True,
                        "extra_args": [
                            "--cpu-offload-gb",
                            "16",
                            "--offload-backend",
                            "uva",
                        ],
                    },
                ),
                {},
            )["process"]["argv"]
            self.assertIn("--cpu-offload-gb", argv_opt_in)
            self.assertIn("--offload-backend", argv_opt_in)
            with self.assertRaises(AdapterError) as ctx:
                impl.plan_start(
                    self._managed_inputs(
                        td,
                        {
                            "allow_cpu_offload": True,
                            "extra_args": ["--device", "cpu"],
                        },
                    ),
                    {},
                )
            self.assertEqual(ctx.exception.code, "CONFIG_CONFLICT")

    def test_preflight_module_disables_humming_parallel_build(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HUMMING_DISABLE_PARALLEL_BUILD", None)
            importlib.reload(preflight)
            self.assertEqual(os.environ.get("HUMMING_DISABLE_PARALLEL_BUILD"), "1")

    def test_evalscope_forwards_preflight_timeout_to_image_probe(self):
        for params, expected in (
            ({"eval_batch_size": 1}, 60.0),
            ({"preflight_timeout_seconds": 600, "eval_batch_size": 1}, 600.0),
        ):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as td:
                inputs = {
                    "service": {
                        "auth": {"mode": "none"},
                        "context_length": 4096,
                        "limits": {"recommended_concurrency": 4},
                        "model": {"id": "vl"},
                        "protocols": {
                            "openai_chat": {
                                "url": "http://127.0.0.1:8091/v1/chat/completions"
                            }
                        },
                    },
                    "task": {
                        "task_id": "image_qa",
                        "metadata": {"input_modality": "image_text"},
                    },
                    "evaluation": {
                        "parameters": params,
                        "execution": {},
                    },
                    "output_root": td,
                }
                with patch.object(evalscope_impl, "require_chat_image") as probe:
                    evalscope_impl.plan_evaluate(inputs, {})
                probe.assert_called_once()
                self.assertEqual(probe.call_args.kwargs["timeout"], expected)


if __name__ == "__main__":
    unittest.main()
