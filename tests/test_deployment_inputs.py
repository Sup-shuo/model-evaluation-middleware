import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from model_evaluation.adapters.backend.vllm.dispatch_inputs import _validate_vllm
from model_evaluation.core.app import Application
from model_evaluation.core.errors import AdapterExecutionError
from model_evaluation.core.orchestrator_execution import execute_plan


class DeploymentInputTests(unittest.TestCase):
    def setUp(self):
        self.registry = Application(
            Path(__file__).resolve().parents[1] / "model_evaluation"
        ).registry
        self.parameters = {"gpu_memory_utilization": 0.9}
        self.plan = {
            "run_spec": {"overrides": {"deployment": {"parameters": self.parameters}}},
            "compatibility": {"status": "unknown"},
            "resolved": {
                "management_mode": "managed",
                "specs": {
                    "model": {
                        "schema_version": "1.0",
                        "id": "model",
                        "source": {"type": "local", "ref": "unused"},
                    },
                    "benchmark": {
                        "id": "mmstar",
                        "metadata": {"input_modality": "image_text"},
                    },
                    "deployment": {
                        "schema_version": "1.1",
                        "id": "checkpoint",
                        "management": {"mode": "managed"},
                        "backend": {"adapter": "vllm"},
                        "parameters": self.parameters,
                    },
                },
            },
        }

    def test_effective_override_rejected_before_any_resource_lease(self):
        self.parameters["language_model_only"] = True
        orchestrator = Mock(registry=self.registry)
        with (
            patch(
                "model_evaluation.core.orchestrator_execution.validate_execution_plan"
            ),
            self.assertRaisesRegex(
                AdapterExecutionError, "run_spec.overrides.*language_model_only"
            ),
        ):
            execute_plan(orchestrator, self.plan, parallel=True)
        orchestrator.resources.run_lock.assert_not_called()
        orchestrator.resources.acquire.assert_not_called()
        self.assertIsNone(_validate_vllm(self.parameters, requires_images=False))

    def test_memory_fraction_and_image_limit_forms(self):
        for extra in (
            ["--limit-mm-per-prompt", '{"image":0}'],
            ['--limit_mm_per_prompt={"image":{"count":0}}'],
            ["--limit-mm-per-prompt.image.count=0"],
        ):
            with self.subTest(extra=extra):
                self.parameters["extra_args"] = extra
                field, reason = _validate_vllm(self.parameters, requires_images=True)
                self.assertEqual(field, "extra_args")
                self.assertIn("disables image input", reason)
        self.parameters["extra_args"] = [
            "--limit-mm-per-prompt",
            '{"image":1,"video":0}',
        ]
        self.assertIsNone(_validate_vllm(self.parameters, requires_images=True))
        self.parameters["gpu_memory_utilization"] = 0
        field, reason = _validate_vllm(self.parameters, requires_images=True)
        self.assertEqual(field, "gpu_memory_utilization")
        self.assertIn("(0, 1]", reason)
