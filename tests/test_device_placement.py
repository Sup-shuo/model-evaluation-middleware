import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from model_evaluation.adapters.backend.vllm import impl as backend
from model_evaluation.adapters.device.ascend import impl as device
from model_evaluation.core.app import Application
from model_evaluation.core.errors import ConfigError, ModelEvalError, ResourceError
from model_evaluation.core.orchestration_pipeline import _check_device_memory
from model_evaluation.core.placement import validate_placement
from model_evaluation.core.run_lifecycle import RunContext
from model_evaluation.sdk.runtime import AdapterError


def frame(ids, free=42000):
    return {
        "vendor": "huawei",
        "devices": [
            {
                "id": key,
                "health": "OK",
                "total_memory_mb": 64000,
                "free_memory_mb": free,
                "used_memory_mb": 64000 - free,
                "utilization_percent": 0,
                "links": {peer: "HCCS" for peer in ids if peer != key},
            }
            for key in ids
        ],
    }


class PlacementIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        with patch.dict(os.environ, MODEL_EVAL_RUNTIME_ROOT=str(self.root / "runtime")):
            self.app = Application(Path("model_evaluation"), self.root)
        (self.root / "models" / "model").mkdir(parents=True)
        self.system = {
            "schema_version": "1.3",
            "system": {"name": "example"},
            "profiles": {
                "defaults": {"hardware": "local"},
                "hardware": {
                    "local": {
                        "type": "ascend",
                        "devices": [0, 1, 2, 3],
                        "runtime": {"type": "cpu"},
                    }
                },
                "backend": {
                    "local": {
                        "type": "vllm",
                        "mode": "managed",
                        "environment": {"type": "current"},
                        "compatibility": {"runtime_families": ["cpu"]},
                        "executable": "/bin/true",
                    }
                },
                "evaluator": {
                    "local": {
                        "type": "lm_eval",
                        "root": str(self.root),
                        "environment": {"type": "current"},
                    }
                },
            },
            "models": {"root": str(self.root / "models")},
            "paths": {
                "cache": str(self.root / "cache"),
                "results": str(self.root / "results"),
            },
        }
        self.policy = {
            "single_fraction": 0.7,
            "dual_fraction": 0.4,
            "required_link": "HCCS",
        }
        self.evaluation = {
            "schema_version": "1.3",
            "benchmarks": ["mmlu"],
            "backend": {"profile": "local"},
            "evaluator": {"profile": "local"},
            "resources": {"devices": [2, 1, 3]},
            "models": [{"name": "model", "resources": {"placement": self.policy}}],
        }
        self.samples = []
        self.requests = []
        get = self.app.registry.get
        client = get("device", "ascend")

        def invoke(operation, payload, **kwargs):
            if operation == "snapshot":
                self.requests.append(payload["requested_devices"])
                return self.samples.pop(0)
            with patch.object(device, "_ids", return_value=["0", "1", "2", "3"]):
                return device.OPERATIONS[operation](payload, {})

        client.invoke = invoke
        for p in (
            patch.object(
                self.app.registry,
                "get",
                side_effect=lambda kind, name: (
                    client if kind == "device" else get(kind, name)
                ),
            ),
            patch("model_evaluation.core.placement.time.sleep"),
        ):
            p.start()
            self.addCleanup(p.stop)

    def load(self):
        paths = [self.root / "system.json", self.root / "evaluation.json"]
        for path, doc in zip(paths, [self.system, self.evaluation]):
            path.write_text(json.dumps(doc))
        return self.app.load_user_config(*paths)

    def plan(self):
        bundle = self.load()
        return self.app.build_user_matrix_plan(bundle)["plans"][0]

    def test_dual_and_locked_recheck(self):
        pool = ["2", "1", "3"]
        self.samples = [frame(pool), frame(pool)]
        rm = self.app.planner.resources
        with rm.acquire([{"kind": "device", "id": "huawei:1"}]):
            plan = self.plan()
            validate_placement(plan, self.app.registry, self.app.schemas)
            self.assertEqual(self.requests, [pool, pool])
            selected = ["2", "3"]
            context = RunContext(
                plan, self.root, "", resolved_platform=plan["resolved"]["platform"]
            )
            self.assertEqual(context.platform["device"]["devices"], selected)
            self.assertEqual(
                context.resolved_platform["device_env_patch"]["set"][
                    "ASCEND_RT_VISIBLE_DEVICES"
                ],
                "2,3",
            )
            self.assertEqual(
                context.deployment["parameters"]["tensor_parallel_size"], 2
            )
            self.assertEqual(
                context.deployment["parameters"]["gpu_memory_utilization"], 0.4
            )
            inputs = {
                "model": context.model,
                "deployment": context.deployment,
                "endpoint": plan["resolved"]["endpoint"],
                "log_path": str(self.root / "backend.log"),
            }
            argv = backend.plan_start(
                inputs, {"placement": True, "workspace": str(self.root)}
            )["process"]["argv"]
            for flag, value in [
                ("--tensor-parallel-size", "2"),
                ("--gpu-memory-utilization", "0.4"),
            ]:
                self.assertEqual(argv[argv.index(flag) + 1], value)
            with rm.acquire(plan["resources"], check_ports=False):
                self.assertTrue(
                    all(rm.device_claimed("huawei", key) for key in selected)
                )
                self.samples = [frame(selected), frame(selected)]
                self.samples[0]["devices"][0]["unrelated"] = "not archived"
                _check_device_memory(self.app, context)
                saved = json.loads((self.root / "config/placement.json").read_text())
                self.assertTrue(saved["passed"])
                self.assertEqual(saved["plan_id"], plan["plan_id"])
                self.assertEqual(saved["policy"]["reserve_mib"], 8192)
                self.assertEqual(saved["samples"], [frame(selected), frame(selected)])
                self.samples = [frame(selected), frame(selected, 30000)]
                with self.assertRaises(ResourceError):
                    _check_device_memory(self.app, context)
                self.assertEqual(self.requests[2:], [selected] * 4)
                evidence = json.loads((self.root / "config/placement.json").read_text())
                self.assertFalse(evidence["passed"])
            for field in ("device", "port", "width"):
                changed = copy.deepcopy(plan)
                if field == "width":
                    changed["resolved"]["specs"]["deployment"]["parameters"][
                        "tensor_parallel_size"
                    ] = 1
                else:
                    next(c for c in changed["resources"] if c["kind"] == field)[
                        "exclusive"
                    ] = False
                with self.assertRaises(ConfigError):
                    validate_placement(changed, self.app.registry, self.app.schemas)

    def test_single_first_then_race_and_no_fallback_to_busy(self):
        pool = ["2", "1", "3"]
        self.samples = [frame(pool, 55000), frame(pool, 55000)]
        plan = self.plan()
        specs = plan["resolved"]["specs"]
        self.assertEqual(specs["platform"]["device"]["devices"], ["2"])
        self.assertEqual(specs["deployment"]["parameters"]["tensor_parallel_size"], 1)
        self.assertEqual(
            specs["deployment"]["parameters"]["gpu_memory_utilization"], 0.7
        )
        rm = self.app.planner.resources
        with rm.acquire([{"kind": "device", "id": "huawei:2"}]):
            with (
                self.assertRaises(ResourceError),
                rm.acquire(plan["resources"], check_ports=False),
            ):
                self.fail("stale lease was used")
        self.samples = [frame(pool), frame(pool, 5000)]
        with self.assertRaises(ResourceError):
            self.plan()

    def test_invalid_configuration(self):
        for change in (
            {"single_fraction": True},
            {"required_link": ""},
            {"reserve_mib": 0},
            {"dual_fraction": 1.1},
        ):
            with (
                self.subTest(change=change),
                patch.dict(self.policy, change),
                self.assertRaises(ModelEvalError),
            ):
                self.load()
        with (
            patch.dict(self.evaluation["models"][0]["resources"], device_count=2),
            self.assertRaises(ModelEvalError),
        ):
            self.load()
        with (
            patch.dict(
                self.evaluation["backend"], parameters={"tensor_parallel_size": 2}
            ),
            self.assertRaises(ConfigError),
        ):
            self.load()
        self.system["profiles"]["hardware"]["local"].pop("devices")
        self.evaluation.pop("resources")
        with self.assertRaises(ConfigError):
            self.load()
        self.assertEqual(self.requests, [])

    def test_requirements_reject_budget_bypass_before_execution(self):
        self.samples = [frame(["2", "1"]), frame(["2", "1"])]
        self.evaluation["backend"]["parameters"] = {
            "extra_args": ["--kv-cache-memory-bytes=512"]
        }
        with self.assertRaisesRegex(ModelEvalError, "kv-cache-memory-bytes"):
            self.plan()

    def test_backend_rejects_budget_and_topology_overrides(self):
        for flag in (
            "--kv-cache-memory-bytes=5000",
            "--num_gpu_blocks_override",
            "--nnodes",
            "--por",
            "--tensor-parallel-size=1",
        ):
            with self.subTest(flag=flag), self.assertRaises(AdapterError):
                backend._extra({"extra_args": [flag]}, 1, placement=True)
        with self.assertRaises(AdapterError):
            backend._extra({}, 2, placement=True)
