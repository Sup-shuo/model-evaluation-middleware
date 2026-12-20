"""Run a COCO smoke through the production planner, adapter RPCs and archive."""

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from model_evaluation import package_root
from model_evaluation.adapters.evaluator.coco_caption import runner
from model_evaluation.core.app import Application
from model_evaluation.core.dispatch_inputs import backend_task_inputs
from model_evaluation.results import load_run
from model_evaluation.sdk.coco_caption import METRICS


class CaptionPipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.app = Application(package_root(), self.root)
        self.app.host_runtime_root = self.root / "runtime"

    def prepare(self):
        rows = []
        for i in range(1, 5001):
            name = f"COCO_val2014_{i:012d}.jpg"
            rows.append(
                {
                    "image_id": i,
                    "file_name": name,
                    "location": name,
                    "image_bytes": 5,
                    "references": [{"caption": "A street."}] * (6 if i <= 10 else 5),
                }
            )
        data = {
            "rows": rows,
            "dataset": "MS COCO 2014 Karpathy test",
            "image_store": "images",
            "image_store_is_zip": False,
        }
        (self.root / "manifest.json").write_text(json.dumps(data))
        mock = package_root() / "examples/mock"
        system = yaml.safe_load((mock / "system.yaml").read_text())
        evaluation = yaml.safe_load((mock / "evaluation.yaml").read_text())
        system["datasets"] = {
            "coco_karpathy_test": {
                "root": str(self.root),
                "snapshot_revision": "test-v1",
            }
        }
        system["profiles"]["evaluator"]["caption"] = {
            "type": "coco_caption",
            "environment": "current-python",
            "parameters": {
                "scorer_root": str(self.root / "scorer"),
                "java_home": str(self.root / "java"),
            },
        }
        evaluation["benchmarks"] = ["coco_karpathy_test"]
        evaluation["evaluator"] = {"profile": "caption"}
        system_path, eval_path = (
            self.root / "system.yaml",
            self.root / "evaluation.yaml",
        )
        system_path.write_text(json.dumps(system))
        eval_path.write_text(json.dumps(evaluation))
        matrix, _ = self.app.user_matrix_plan(system_path, eval_path, smoke=True)
        return matrix["plans"][0]

    def fake_service(self, orchestrator, context):
        orchestrator._status(context.run_dir, "SERVICE_STARTING")
        context.service = {
            "schema_version": "1.0",
            "service_type": "openai",
            "ownership": "managed",
            "auth": {"mode": "none"},
            "model": {"id": "mock"},
            "context_length": 24576,
            "protocols": {
                "openai_chat": {"url": "http://localhost:9001/v1/chat/completions"}
            },
            "capabilities": {
                "schema_version": "1.0",
                "values": {"service.generation": True},
            },
        }
        self.app.schemas.validate("service_descriptor", context.service)
        context.runtime_versions["backend"] = {
            "adapter": "reference",
            "adapter_version": "1.0.0",
        }
        orchestrator._save_runtime_versions(context.run_dir, context.runtime_versions)
        orchestrator._status(context.run_dir, "SERVICE_READY")

    def evaluate_locally(self, spec):
        # The process manager requires Linux procfs. Run these exact runner
        # arguments in-process so the lifecycle test also works on macOS.
        self.app.schemas.validate("process_spec", spec)
        env = spec["env_patch"]["prepend_path"]
        self.assertIn(str(self.root / "scorer"), env["PYTHONPATH"])
        self.assertIn(str(self.root / "java/bin"), env["PATH"])
        argv = spec["argv"]
        self.assertEqual(Path(argv[1]), Path(runner.__file__))
        with redirect_stdout(io.StringIO()) as output:
            if argv[2] == "--preflight":
                runner.preflight(argv[3])
            else:
                runner.run(Path(argv[2]), argv[3], argv[4], json.loads(argv[5]))
        return subprocess.CompletedProcess(argv, 0, output.getvalue(), "")

    def test_archive(self):
        plan = self.prepare()
        self.assertEqual(backend_task_inputs(plan)["thinking_mode"], "disabled")
        controller = self.app.orchestrator()
        reply = {
            "model": "mock",
            "usage": {"prompt_tokens": 1024, "completion_tokens": 3},
            "choices": [{"finish_reason": "stop", "message": {"content": "A street."}}],
        }
        with (
            patch(
                "model_evaluation.core.orchestrator_execution.start_service",
                self.fake_service,
            ),
            patch.object(controller.pm, "run", self.evaluate_locally),
            patch.object(runner, "dependencies", return_value="test-scorer"),
            patch.object(runner, "image_bytes", return_value=b"image"),
            patch.object(
                runner, "request_json", return_value=(200, reply)
            ) as transport,
            patch.object(runner, "tokenizer_workspace", return_value=nullcontext()),
            patch.object(
                runner, "score", return_value=dict.fromkeys(METRICS, 0.25)
            ) as score,
        ):
            root = controller.execute(plan)
        product = load_run(root)
        self.assertEqual(product.outcome, "success")
        self.assertEqual(product.terminal()["cleanup"]["status"], "clean")
        self.assertEqual(
            product.metrics.scope(), {"run_mode": "smoke", "sample_limit": 1}
        )
        self.assertEqual(product.summary()["effective_samples"], 1)
        versions = product.runtime()["runtime_versions"]
        self.assertEqual(versions["evaluator"]["facts"]["images"], 5000)
        self.assertEqual(product.result()["metadata"]["scorer_version"], "test-scorer")
        self.assertEqual(product.metrics.summary()["CIDEr"]["value"], 25)
        self.assertTrue(product.result()["metadata"]["quality_gate"]["passed"])
        self.assertEqual(
            json.loads((root / "samples/captions.jsonl").read_text())["image_id"], 1
        )
        self.assertEqual(
            json.loads((root / "raw/framework_result.json").read_text())["native"][
                "CIDEr"
            ],
            0.25,
        )
        transport.assert_called_once()
        payload = transport.call_args.kwargs["payload"]
        self.assertIs(payload["chat_template_kwargs"]["enable_thinking"], False)
        self.assertEqual(
            payload["messages"][0]["content"][1]["text"], "Describe this image."
        )
        self.assertEqual(score.call_count, 2)
