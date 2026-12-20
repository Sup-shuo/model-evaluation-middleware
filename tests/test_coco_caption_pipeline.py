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
from model_evaluation.core.errors import ConfigError
from model_evaluation.results import load_run
from model_evaluation.sdk.coco_caption import METRICS, SHORT_PROMPT


class CaptionPipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.app = Application(package_root(), self.root)
        self.app.host_runtime_root = self.root / "runtime"

    def prepare(self, mode=None):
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
        if mode is not None:
            evaluation["evaluator"]["parameters"] = {"caption_mode": mode}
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

    def test_unsupported_caption_mode_fails_before_inference(self):
        with self.assertRaises(ConfigError):
            self.prepare("brief")

    def test_archive(self):
        self.check_archive(None, "Describe this image.", "A street.")

    def test_short_caption_archive(self):
        self.check_archive(
            "short", SHORT_PROMPT, "A yellow bus passes a small shop on the street."
        )

    def check_archive(self, mode, prompt, caption):
        plan = self.prepare(mode)
        if mode is not None:
            params = plan["resolved"]["specs"]["evaluation"]["parameters"]
            self.assertEqual(params["caption_mode"], mode)
        self.assertEqual(backend_task_inputs(plan)["thinking_mode"], "disabled")
        controller = self.app.orchestrator()
        reply = {
            "model": "mock",
            "usage": {"prompt_tokens": 1024, "completion_tokens": 3},
            "choices": [{"finish_reason": "stop", "message": {"content": caption}}],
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
        metadata = product.result()["metadata"]
        self.assertEqual(metadata["caption_mode"], mode or "native")
        lengths = metadata["caption_lengths"]
        self.assertEqual(lengths["samples"], 1)
        self.assertEqual(lengths["median_words"], len(caption.split()))
        self.assertEqual(lengths["in_range"], int(mode == "short"))
        sample = json.loads((root / "samples/captions.jsonl").read_text())
        self.assertEqual(sample["image_id"], 1)
        self.assertEqual(sample["caption"], caption)
        raw = json.loads((root / "raw/framework_result.json").read_text())
        self.assertEqual(raw["native"]["CIDEr"], 0.25)
        self.assertEqual(raw["protocol"]["prompt"], prompt)
        if mode is None:
            self.assertNotIn("caption_mode", raw["protocol"])
        else:
            self.assertEqual(raw["protocol"]["caption_mode"], mode)
        transport.assert_called_once()
        payload = transport.call_args.kwargs["payload"]
        self.assertIs(payload["chat_template_kwargs"]["enable_thinking"], False)
        content = payload["messages"][0]["content"]
        self.assertEqual(content[1]["text"], prompt)
        self.assertEqual(sample["prompt"], content[1]["text"])
        self.assertEqual(sample["order"], [part["type"] for part in content])
        self.assertEqual(sample["order"], ["image_url", "text"])
        self.assertEqual(
            sample["parameters"], {k: v for k, v in payload.items() if k != "messages"}
        )
        self.assertEqual(score.call_count, 2)
