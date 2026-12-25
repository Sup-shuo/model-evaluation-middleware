import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, patch

from model_evaluation.adapters.device.metax import impl as metax
from model_evaluation.adapters.device.mthreads import impl as mthreads
from model_evaluation.adapters.device.nvidia import impl as nvidia
from model_evaluation.core.errors import CompatibilityError, ResourceError
from model_evaluation.core.orchestration_pipeline import start_service
from model_evaluation.core.placement_candidates import ranked_candidates
from model_evaluation.core.run_diagnostics import error_record
from model_evaluation.core.run_lifecycle import RunContext
from model_evaluation.core.schema.validator import SchemaStore


class MemoryProbeTests(unittest.TestCase):
    def test_nvidia_device_snapshots_do_not_depend_on_driver_pids(self):
        usage = "0, GPU, 8192, GPU-a, 6000, 2100, 0, 0\n1, GPU, 8192, GPU-b, 6000, 2100, 0, 0\n"
        topology = "\t\033[4mGPU0 GPU1 NIC0\033[0m\nGPU0 X NV12 SYS\nGPU1 NV12 X SYS\n"
        policy = {
            "single_fraction": 0.9,
            "dual_fraction": 0.5,
            "reserve_mib": 512,
            "required_link": "NV12",
        }
        for raw, links, expected in [
            (usage, topology, [["0", "1"]]),
            (usage, topology.replace("GPU1 NV12", "GPU1 SYS"), []),
            (usage.replace("0, 0\n", "0, [N/A]\n"), topology, []),
            (usage.replace("0, 0\n", "80, 0\n"), topology, []),
        ]:
            with patch.object(nvidia, "_query", side_effect=[raw, links]):
                obs = nvidia.snapshot({"requested_devices": ["0", "1"]}, {})
            self.assertEqual(
                ranked_candidates(["0", "1"], [obs, obs], policy), expected
            )

    def check_memory(self, descriptor, free, used):
        SchemaStore(Path("model_evaluation/schemas")).validate(
            "device_descriptor", descriptor
        )
        row = descriptor["devices"][0]
        self.assertEqual(row["memory_bytes"], 8192 * 1024**2)
        self.assertEqual(row["total_memory_mb"], 8192)
        self.assertEqual(row["free_memory_mb"], free)
        self.assertEqual(row["used_memory_mb"], used)

    def test_metax_visible_vram_and_partial_inventory(self):
        for usage, free, used in [
            ("vis_vram free : 6291456 KB\nvis_vram used : 2097152 KB", 6144, 2048),
            ("vis_vram used : 2097152 KB\nvis_vram usage : 25.0 %", 6144, 2048),
            ("vis_vram used : 8388608 KB", 0, 8192),
            ("vis_vram used : 9437184 KB", None, 9216),
            ("vis_vram used : -1024 KB", None, None),
            ("vis_vram used : 2097152 KB\nvis_vram free : 1024 KB", 1, 2048),
            ("vis_vram used : 2097152 KB\nvis_vram free : N/A", None, 2048),
            ("", None, None),
        ]:
            output = "vis_vram total : 8388608 KB\nvram free : 999 KB\n" + usage
            with (
                self.subTest(usage=usage),
                patch.object(metax, "_listed_devices", return_value=[{"id": "2"}]),
                patch.object(metax.shutil, "which", return_value="mx-smi"),
                patch.object(
                    metax, "_run", return_value=CompletedProcess([], 0, output)
                ) as run,
            ):
                self.check_memory(metax.probe({}, {}), free, used)
                self.assertEqual(run.call_args.args[0][-2:], ["-i", "2"])

    def test_metax_missing_total_is_unknown(self):
        with (
            patch.object(metax.shutil, "which", return_value="mx-smi"),
            patch.object(
                metax,
                "_run",
                return_value=CompletedProcess([], 0, "vis_vram used : 1024 KB"),
            ),
        ):
            self.assertIsNone(metax._memory("0", 2)["free_memory_mb"])

    def test_mthreads_optional_columns_and_legacy_query(self):
        base = "2, device, uuid, 8192 [MiB]"
        for usage, free, used in [
            (", 6144 MiB, 2048 [MiB]", 6144, 2048),
            (", N/A, 2048", None, 2048),
            ("", None, None),
        ]:
            replies = [CompletedProcess([], 0, base + usage)]
            if not usage:
                replies.insert(0, CompletedProcess([], 1, "", "unsupported column"))
            with (
                self.subTest(usage=usage),
                patch.object(mthreads.shutil, "which", return_value="mthreads-gmi"),
                patch.object(mthreads.subprocess, "run", side_effect=replies) as run,
            ):
                self.check_memory(mthreads.probe({}, {}), free, used)
                self.assertIn(
                    "memory.free,memory.used", run.call_args_list[0].args[0][1]
                )
                if not usage:
                    self.assertTrue(run.call_args.args[0][1].endswith("memory.total"))


class StartupMemoryTests(unittest.TestCase):
    def setUp(self):
        self.orch = Mock()
        self.orch.pm.parallel_cache_root = None
        self.orch.registry.get.return_value.identity.manifest = {}
        self.orch.prepare_process_for_environment.return_value = ({}, None)
        self.orch._run_backend_dependency_probe.return_value = {}
        specs = {
            "model": {},
            "platform": {"device": {"adapter": "metax", "parameters": {"test": True}}},
            "deployment": {
                "backend": {"adapter": "vllm"},
                "management": {"mode": "managed"},
                "parameters": {"gpu_memory_utilization": 0.8},
            },
        }
        self.context = RunContext(
            plan={"resolved": {"specs": specs}, "resources": [], "run_spec": {}},
            run_dir=Path("example"),
            started_at="",
            evaluator_requirements={"requirements": []},
            resolved_platform={
                "device": {
                    "vendor": "metax",
                    "devices": [
                        {"id": key, "total_memory_mb": 100, "free_memory_mb": 100}
                        for key in ("3", "5")
                    ],
                }
            },
        )
        self.current = {
            "vendor": "metax",
            "devices": [
                {"id": "3", "total_memory_mb": 100, "free_memory_mb": 80},
                {"id": "5", "total_memory_mb": 200, "free_memory_mb": 159},
            ],
        }
        self.orch._invoke.side_effect = [{"attach": {}, "process": {}}, self.current]

    def test_live_shortfall_on_second_device_blocks_launch(self):
        self.context.resolved_platform["device"]["devices"][1]["free_memory_mb"] = None
        with self.assertRaises(ResourceError) as caught:
            start_service(self.orch, self.context)
        self.orch.pm.start.assert_not_called()
        self.orch._run_backend_dependency_probe.assert_called_once()
        self.assertEqual(
            self.orch._invoke.call_args.args[1:],
            ("probe", {"requested_devices": ["3", "5"], "parameters": {"test": True}}),
        )
        record = error_record(caught.exception, redact=lambda value: value)
        self.assertTrue(record["retryable"])
        self.assertEqual(record["code"], "RESOURCE_UNAVAILABLE")
        self.assertEqual(
            record["details"],
            {
                "device_id": "5",
                "free_memory_mb": 159,
                "total_memory_mb": 200,
                "required_memory_mb": 160,
                "gpu_memory_utilization": 0.8,
            },
        )

    def test_exact_threshold_and_missing_free_memory_allow_launch(self):
        self.current["devices"][1]["free_memory_mb"] = None
        start_service(self.orch, self.context)
        self.orch.pm.start.assert_called_once()

    def test_legacy_descriptor_does_not_require_a_second_probe(self):
        for row in self.context.resolved_platform["device"]["devices"]:
            del row["free_memory_mb"]
        start_service(self.orch, self.context)
        self.orch._invoke.assert_called_once()
        self.orch.pm.start.assert_called_once()

    def test_changed_selection_blocks_launch(self):
        self.current["devices"].pop()
        with self.assertRaises(CompatibilityError):
            start_service(self.orch, self.context)
        self.orch.pm.start.assert_not_called()

    def test_unconfigured_and_attached_backends_skip_probe(self):
        self.context.deployment["management"]["mode"] = "attached"
        start_service(self.orch, self.context)
        self.orch.pm.start.assert_not_called()
        self.orch._invoke.assert_called_once()
        self.context.deployment["management"]["mode"] = "managed"
        self.context.deployment["parameters"].clear()
        self.orch._invoke.side_effect = [{"attach": {}, "process": {}}]
        start_service(self.orch, self.context)
        self.orch.pm.start.assert_called_once()
        self.assertEqual(self.orch._invoke.call_count, 2)
