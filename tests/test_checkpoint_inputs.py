import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from model_evaluation.core.app import Application
from model_evaluation.core.dispatch_inputs import check_plan_inputs
from model_evaluation.core.errors import AdapterExecutionError
from model_evaluation.core.orchestrator_execution import execute_plan


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.registry = Application(
            Path(__file__).resolve().parents[1] / "model_evaluation"
        ).registry
        self.specs = {
            "model": {
                "schema_version": "1.0",
                "id": "vision-model",
                "source": {"type": "local", "ref": tmp.name},
            },
            "benchmark": {"id": "mmstar", "metadata": {"input_modality": "image_text"}},
            "deployment": {
                "schema_version": "1.1",
                "id": "checkpoint",
                "management": {"mode": "managed"},
                "backend": {"adapter": "vllm"},
                "model_location": {"local_path": tmp.name},
            },
        }
        self.plan = {
            "compatibility": {"status": "unknown"},
            "resolved": {"management_mode": "managed", "specs": self.specs},
        }
        self.write("config.json", {"model_type": "example"})
        self.write("preprocessor_config.json", {"image_processor_type": "Example"})
        self.write("tokenizer.json", {"model": {"type": "BPE"}})

    def write(self, name, content):
        (self.root / name).write_text(json.dumps(content))

    def shard(self, name, key, payload=b"1"):
        header = json.dumps({key: {"data_offsets": [0, 1]}}).encode()
        (self.root / name).write_bytes(
            len(header).to_bytes(8, "little") + header + payload
        )

    def test_index_requires_each_shard_and_its_mapped_keys(self):
        self.write(
            "model.safetensors.index.json",
            {
                "weight_map": {
                    "text": "first.safetensors",
                    "vision": "second.safetensors",
                }
            },
        )
        self.shard("first.safetensors", "text")
        with self.assertRaisesRegex(AdapterExecutionError, "second.safetensors"):
            check_plan_inputs(self.registry, self.plan)
        self.shard("second.safetensors", "unexpected")
        with self.assertRaisesRegex(AdapterExecutionError, "indexed tensor 'vision'"):
            check_plan_inputs(self.registry, self.plan)
        self.shard("second.safetensors", "vision", payload=b"")
        with self.assertRaisesRegex(AdapterExecutionError, "length disagrees"):
            check_plan_inputs(self.registry, self.plan)
        self.shard("second.safetensors", "vision")
        check_plan_inputs(self.registry, self.plan)

    def test_single_file_and_native_processor_layout(self):
        self.shard("model.safetensors", "vision")
        (self.root / "preprocessor_config.json").write_text("")
        self.write("processor_config.json", {"image_processor": {"size": 224}})
        check_plan_inputs(self.registry, self.plan)
        (self.root / "processor_config.json").unlink()
        with self.assertRaisesRegex(AdapterExecutionError, "processor"):
            check_plan_inputs(self.registry, self.plan)
        self.specs["benchmark"] = {"id": "bbh"}
        check_plan_inputs(self.registry, self.plan)

    def test_readme_only_rejected_before_serial_and_parallel_locks(self):
        (self.root / "config.json").unlink()
        (self.root / "README.md").write_text("A repository placeholder")
        with patch(
            "model_evaluation.core.orchestrator_execution.validate_execution_plan"
        ):
            for parallel in (False, True):
                orchestrator = Mock(registry=self.registry)
                with self.assertRaisesRegex(AdapterExecutionError, "config.json"):
                    execute_plan(orchestrator, self.plan, parallel=parallel)
                orchestrator.resources.run_lock.assert_not_called()
                orchestrator.resources.acquire.assert_not_called()
