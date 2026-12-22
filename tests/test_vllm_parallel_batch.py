from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model_evaluation.adapters.backend.vllm import impl as vllm
from model_evaluation.adapters.backend.vllm import preflight
from model_evaluation.core.app import Application
from model_evaluation.core.errors import ConfigError
from model_evaluation.core.parallel_execution import (
    compile_cache_path,
    parallel_claims,
    validate_storage,
)
from model_evaluation.core.results import build_run_config
from model_evaluation.sdk.runtime import AdapterError


class VllmParallelBatchTests(unittest.TestCase):
    def test_compile_cache_is_reusable_and_claimed_per_environment_and_device(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            params = {
                "compile_cache_root": str(root / "compiled"),
                "compile_cache_profile": "runtime-1",
            }
            data = {"readonly_dataset_dir": str(root / "datasets")}
            device = {"vendor": "test", "devices": [{"id": "0"}]}
            resolved = {
                "specs": {
                    "deployment": {"parameters": params},
                    "evaluation": {"parameters": data},
                },
                "management_mode": "managed",
                "platform": {"device": device},
                "endpoint": {"host": "localhost", "port": 8000},
            }
            plan = {
                "resolved": resolved,
                "resources": [
                    {"kind": "device", "id": "test:0", "exclusive": True},
                    {
                        "kind": "port",
                        "host": "localhost",
                        "id": "8000",
                        "exclusive": True,
                    },
                ],
            }
            path = compile_cache_path(resolved)
            self.assertEqual(path, root / "compiled/test/runtime-1/devices-0")
            for job in ("a", "b"):
                cache = root / job / "cache"
                results = root / job / "results"
                validate_storage(resolved, results, cache)
                claims = parallel_claims(plan, results_root=results, cache_root=cache)
                self.assertIn(str(path), [c["id"] for c in claims if c["exclusive"]])
                env = vllm._cache_env(
                    params,
                    {
                        "compile_cache_path": str(path),
                        "parallel_cache_root": str(cache),
                    },
                )
                self.assertEqual(env["HF_HOME"], str(cache / "huggingface"))
                self.assertEqual(env["VLLM_CACHE_ROOT"], str(path / "vllm"))
                self.assertEqual(env["TRITON_CACHE_DIR"], str(path / "triton"))
            with self.assertRaisesRegex(ConfigError, "overlap"):
                validate_storage(resolved, root / "datasets/output", cache)
            device["devices"].append({"id": "1"})
            self.assertNotEqual(path, compile_cache_path(resolved))
            params["compile_cache_profile"] = "../other"
            with self.assertRaises(ConfigError):
                compile_cache_path(resolved)
            with self.assertRaises(AdapterError):
                vllm._cache_env(params, {})

    def test_one_evaluation_freezes_each_models_parallelism_and_device_claims(
        self,
    ) -> None:
        cases = (
            ("data-parallel", 2, 1, 2),
            ("too-few-devices", 2, 2, 2),
            ("tensor-and-data-parallel", 4, 2, 2),
            ("legacy-auto-tensor-parallel", 3, None, None),
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            # Run the real inventory adapters against a simulated local tool.
            smi = root / "nvidia-smi"
            smi.write_text(
                "#!/bin/sh\n"
                'case "$*" in\n'
                "  *index,name,memory.total,uuid*)\n"
                '    for id in 0 1 2 3; do echo "$id, Test GPU, 24576, GPU-test-$id"; done ;;\n'
                "  *driver_version*) echo '555.42.02' ;;\n"
                "  *) exit 2 ;;\n"
                "esac\n",
                encoding="utf-8",
            )
            smi.chmod(0o755)
            catalog = root / "catalog"
            catalog.mkdir()
            system = {
                "schema_version": "1.3",
                "system": {"name": "vllm-parallel-test"},
                "profiles": {
                    "hardware": {
                        "nvidia": {
                            "type": "nvidia",
                            "devices": [0, 1, 2, 3],
                            "runtime": {
                                "type": "cuda",
                                "root": str(root),
                                "parameters": {"nvcc": str(root / "absent-nvcc")},
                            },
                        }
                    },
                    "backend": {
                        "vllm": {
                            "type": "vllm",
                            "compatibility": {"runtime_families": ["cuda"]},
                            "environment": {"type": "current"},
                            "executable": "/bin/true",
                            "parameters": {"cache_root": str(root / "backend-cache")},
                        }
                    },
                    "evaluator": {
                        "reference_eval": {
                            "type": "reference_eval",
                            "environment": {"type": "current"},
                        }
                    },
                },
                "models": {"root": str(root)},
                "paths": {"cache": "cache", "results": "results"},
            }
            evaluation = {
                "schema_version": "1.3",
                "model_catalog": str(catalog),
                "models": [],
                "benchmarks": ["mock_demo"],
                "backend": {"profile": "vllm"},
                "evaluator": {"profile": "reference_eval"},
                "execution": {"mode": "serial", "continue_on_error": True},
            }
            for model_id, count, tp, dp in cases:
                (root / model_id).mkdir()
                model_spec = {
                    "schema_version": "1.0",
                    "id": model_id,
                    "source": {"type": "local", "ref": model_id},
                    "provenance": {"policy": "migration"},
                }
                (catalog / f"{model_id}.yaml").write_text(
                    yaml.safe_dump(model_spec), encoding="utf-8"
                )
                model = {
                    "id": model_id,
                    "resources": {"device_count": count},
                }
                if dp is not None:
                    model["overrides"] = {
                        "backend": {
                            "tensor_parallel_size": tp,
                            "data_parallel_size": dp,
                        }
                    }
                evaluation["models"].append(model)

            system_path = root / "system.yaml"
            evaluation_path = root / "evaluation.yaml"
            system_path.write_text(yaml.safe_dump(system), encoding="utf-8")
            evaluation_path.write_text(yaml.safe_dump(evaluation), encoding="utf-8")
            with patch.dict(
                os.environ, {"PATH": str(root) + os.pathsep + os.environ["PATH"]}
            ):
                app = Application(ROOT / "model_evaluation", root)
                matrix, _ = app.user_matrix_plan(system_path, evaluation_path)

        plans = matrix["plans"]
        self.assertEqual(len(plans), len(cases))
        self.assertEqual(len({plan["plan_id"] for plan in plans}), len(cases))
        self.assertEqual(matrix["summary"]["incompatible"], 1)
        for plan, (model_id, count, tp, dp) in zip(plans, cases):
            with self.subTest(model=model_id):
                resolved = plan["resolved"]
                self.assertEqual(resolved["specs"]["model"]["experiment_id"], model_id)
                self.assertEqual(
                    resolved["specs"]["platform"]["device"]["devices"],
                    [str(i) for i in range(count)],
                )
                self.assertEqual(
                    [
                        claim["id"]
                        for claim in plan["resources"]
                        if claim["kind"] == "device"
                    ],
                    [f"nvidia:{i}" for i in range(count)],
                )
                params = resolved["specs"]["deployment"]["parameters"]
                run_config = build_run_config(
                    plan,
                    run_id="test-run",
                    started_at="2026-01-01T00:00:00+00:00",
                )
                self.assertEqual(run_config["plan_id"], plan["plan_id"])
                self.assertEqual(run_config["backend"]["parameters"], params)
                expected_tp, expected_dp = tp or count, dp or 1
                self.assertEqual(params["tensor_parallel_size"], expected_tp)
                self.assertEqual(params.get("data_parallel_size", 1), expected_dp)
                device_requirement = next(
                    req
                    for req in resolved["backend_requirements"]["requirements"]
                    if req["path"] == "device.count"
                )
                self.assertEqual(device_requirement["value"], expected_tp * expected_dp)
                self.assertEqual(
                    plan["compatibility"]["status"],
                    "incompatible" if expected_tp * expected_dp > count else "unknown",
                )
                backend_input = {
                    **resolved["specs"],
                    "endpoint": resolved["endpoint"],
                }
                workspace = next(
                    row for row in plan["resources"] if row["kind"] == "workspace"
                )
                (override,) = workspace["metadata"]["write_roots"]
                self.assertEqual(override["root"], str(root / "backend-cache"))
                self.assertIn("backend.parameters.cache_root", override["source"])
                parallel = {"parallel_cache_root": str(root / "cli-cache")}
                process = vllm.plan_start(backend_input, parallel)["process"]
                self.assertEqual(
                    process["metadata"]["cache_roots"],
                    {
                        "huggingface": str(root / "backend-cache/huggingface"),
                        "vllm": str(root / "cli-cache/vllm"),
                    },
                )
                self.assertEqual(
                    process["env_patch"]["set"]["HF_HOME"],
                    str(root / "backend-cache/huggingface"),
                )
                argv = vllm.plan_start(backend_input, {})["process"]["argv"]
                probes = vllm.plan_preflight(backend_input, {})["probes"]
                model_probe = next(
                    probe for probe in probes if probe["id"] == "model.config"
                )
                payload = json.loads(model_probe["process"]["argv"][-1])
                self.assertEqual(
                    argv[argv.index("--tensor-parallel-size") + 1], str(expected_tp)
                )
                self.assertEqual(payload["tensor_parallel_size"], expected_tp)
                if dp is None:
                    self.assertNotIn("--data-parallel-size", argv)
                    self.assertNotIn("data_parallel_size", payload)
                else:
                    self.assertEqual(argv.count("--data-parallel-size"), 1)
                    self.assertEqual(
                        argv[argv.index("--data-parallel-size") + 1], str(dp)
                    )
                    self.assertEqual(payload["data_parallel_size"], dp)

    def test_model_preflight_passes_explicit_dp_to_engine_args(self) -> None:
        calls = []

        class LegacyEngineArgs:
            def __init__(
                self, *, model, tokenizer, max_model_len, tensor_parallel_size, dtype
            ):
                calls.append((tensor_parallel_size,))
                self.config = SimpleNamespace(
                    model_config=SimpleNamespace(
                        max_model_len=max_model_len, dtype=dtype
                    ),
                    parallel_config=SimpleNamespace(
                        tensor_parallel_size=tensor_parallel_size
                    ),
                )

            def create_engine_config(self):
                return self.config

        class EngineArgsWithDP(LegacyEngineArgs):
            def __init__(
                self,
                *,
                model,
                tokenizer,
                max_model_len,
                tensor_parallel_size,
                dtype,
                data_parallel_size=1,
            ):
                super().__init__(
                    model=model,
                    tokenizer=tokenizer,
                    max_model_len=max_model_len,
                    tensor_parallel_size=tensor_parallel_size,
                    dtype=dtype,
                )
                calls[-1] += (data_parallel_size,)
                self.config.parallel_config.data_parallel_size = data_parallel_size

        class AdjustedDP(EngineArgsWithDP):
            def create_engine_config(self):
                config = super().create_engine_config()
                config.parallel_config.data_parallel_size = 1
                return config

        class EnvironmentAdjustedDP(EngineArgsWithDP):
            def create_engine_config(self):
                config = super().create_engine_config()
                config.parallel_config.data_parallel_size = 2
                return config

        class UnobservableDP(EngineArgsWithDP):
            def create_engine_config(self):
                config = super().create_engine_config()
                del config.parallel_config.data_parallel_size
                return config

        with tempfile.TemporaryDirectory() as model_path:
            for engine_args, dp, resolved_dp, failure in (
                (EngineArgsWithDP, 2, 2, None),
                (AdjustedDP, 2, 1, "MODEL_CONFIG_INCOMPATIBLE"),
                (EnvironmentAdjustedDP, None, 2, "MODEL_CONFIG_INCOMPATIBLE"),
                (UnobservableDP, 2, None, "MODEL_CONFIG_INCOMPATIBLE"),
                (LegacyEngineArgs, 2, None, "BACKEND_API_INCOMPATIBLE"),
                (LegacyEngineArgs, None, None, None),
            ):
                with self.subTest(engine_args=engine_args.__name__, dp=dp):
                    calls.clear()
                    params = {} if dp is None else {"data_parallel_size": dp}
                    adapter_input = {
                        "model": {"id": "test-model"},
                        "deployment": {
                            "management": {"mode": "managed"},
                            "model_location": {"local_path": model_path},
                            "parameters": params,
                        },
                    }
                    model_probe = next(
                        probe
                        for probe in vllm.plan_preflight(adapter_input, {})["probes"]
                        if probe["id"] == "model.config"
                    )
                    fake_modules = {
                        "vllm.engine.arg_utils": SimpleNamespace(
                            EngineArgs=engine_args
                        ),
                        "vllm.platforms": SimpleNamespace(
                            current_platform=SimpleNamespace(device_name="fixture")
                        ),
                    }
                    stdout = StringIO()
                    with (
                        patch.dict(sys.modules, fake_modules),
                        patch.object(sys, "argv", model_probe["process"]["argv"][1:]),
                        redirect_stdout(stdout),
                        self.assertRaises(SystemExit) as exited,
                    ):
                        preflight.main()
                    report = json.loads(stdout.getvalue())
                    if engine_args is LegacyEngineArgs:
                        self.assertEqual(calls, [] if dp is not None else [(1,)])
                    else:
                        self.assertEqual(calls, [(1, dp or 1)])
                    if failure is None:
                        self.assertEqual(exited.exception.code, 0)
                        self.assertEqual(report["status"], "passed")
                        facts = report["facts"]
                        self.assertEqual(facts["data_parallel_size"], dp or 1)
                        self.assertEqual(
                            facts["resolved_data_parallel_size"], resolved_dp
                        )
                        self.assertEqual(
                            facts["data_parallel_size_source"],
                            "explicit_config" if dp is not None else "adapter_default",
                        )
                        self.assertFalse(facts["weights_loaded"])
                    else:
                        self.assertEqual(exited.exception.code, 2)
                        self.assertEqual(report["status"], "failed")
                        self.assertEqual(report["error"]["code"], failure)
                        details = report["error"]["details"]
                        self.assertEqual(
                            details["declared_data_parallel_size"], dp or 1
                        )
                        self.assertEqual(
                            details["resolved_data_parallel_size"], resolved_dp
                        )
                        if engine_args is LegacyEngineArgs:
                            self.assertEqual(
                                details["unsupported_fields"], ["data_parallel_size"]
                            )

    def test_extra_args_cannot_bypass_managed_parallelism(self) -> None:
        with tempfile.TemporaryDirectory() as model_path:
            for dp_parameters, extra_args in (
                ({}, ["--data_parallel_size=2"]),
                ({}, ["-dp", "2"]),
                ({}, ["--pipeline-parallel-size=2"]),
                ({}, ["-pp", "2"]),
                ({}, ["--skip-tokenizer-init"]),
                ({"data_parallel_size": 2}, ["--pipeline-parallel-size", "2"]),
            ):
                backend_input = {
                    "model": {"id": "test-model"},
                    "deployment": {
                        "management": {"mode": "managed"},
                        "model_location": {"local_path": model_path},
                        "parameters": {**dp_parameters, "extra_args": extra_args},
                    },
                }
                for operation in (
                    vllm.requirements,
                    vllm.plan_start,
                    vllm.plan_preflight,
                ):
                    with self.subTest(args=extra_args, operation=operation.__name__):
                        with self.assertRaises(AdapterError) as raised:
                            operation(backend_input, {})
                        self.assertEqual(raised.exception.code, "CONFIG_CONFLICT")


if __name__ == "__main__":
    unittest.main()
