"""No model, network, Java, image or scorer installation required."""

import copy
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import yaml

from model_evaluation import package_root
from model_evaluation.adapters.binding.coco_caption import impl as binding
from model_evaluation.adapters.evaluator.coco_caption import impl, runner
from model_evaluation.core.app import Application
from model_evaluation.sdk.coco_caption import (
    METRICS,
    SHORT_PROMPT,
    audit_predictions,
    caption_lengths,
    read_manifest,
)
from model_evaluation.sdk.runtime import AdapterError


class CaptionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.app = Application(package_root(), self.root)
        self.b = self.app.specs.resolve("benchmark", "coco_karpathy_test")
        self.e = self.app.specs.resolve("evaluation", "coco_caption_current")
        self.service = {
            "ownership": "managed",
            "auth": {"mode": "none"},
            "model": {"id": "mock"},
            "context_length": 24576,
            "protocols": {
                "openai_chat": {"url": "http://localhost:9001/v1/chat/completions"}
            },
        }
        self.params = dict(self.b["protocol"]["generation"], model="mock")

    def test_caption_mode_separates_protocols_without_changing_native(self):
        original = copy.deepcopy(self.b)
        inputs = {
            "benchmark": self.b,
            "dataset_artifact": {"revision": "test"},
            "evaluation": self.e,
        }
        default = binding.fingerprint(inputs, {})
        params = self.e["parameters"]
        with patch.dict(params, caption_mode="native"):
            binding.requirements(inputs, {})
            self.assertEqual(binding.fingerprint(inputs, {}), default)
        with patch.dict(params, caption_mode="short"):
            binding.requirements(inputs, {})
            self.assertNotEqual(binding.fingerprint(inputs, {}), default)
        for mode in ("", "brief", None, True):
            with (
                self.subTest(mode=mode),
                patch.dict(params, caption_mode=mode),
                self.assertRaises(AdapterError),
            ):
                binding.requirements(inputs, {})
        with (
            patch.dict(self.b["protocol"], caption_mode="short"),
            self.assertRaises(AdapterError),
        ):
            binding.requirements(inputs, {})
        self.assertEqual(self.b, original)
        self.assertEqual(binding.fingerprint(inputs, {}), default)

    def test_lengths_include_both_limits_and_retain_outliers(self):
        records = [{"caption": "  ".join(["word"] * n)} for n in (16, 9, 10, 15)]
        self.assertEqual(
            caption_lengths(records),
            {"samples": 4, "median_words": 12.5, "in_range": 2},
        )

    def test_dependencies_require_tokenizer_class_in_jar(self):
        jar = self.root / "tokenizer.jar"
        ptb = ModuleType("pycocoevalcap.tokenizer.ptbtokenizer")
        ptb.__file__ = str(self.root / "ptbtokenizer.py")
        ptb.STANFORD_CORENLP_3_4_1_JAR = jar.name
        with (
            patch("shutil.which", return_value="java"),
            patch.object(runner, "version", return_value="test-scorer"),
            patch("importlib.import_module", return_value=ptb),
        ):
            with zipfile.ZipFile(jar, "w") as archive:
                archive.writestr("readme", "test")
            with self.assertRaises(KeyError):
                runner.dependencies()
            with zipfile.ZipFile(jar, "a") as archive:
                archive.writestr("edu/stanford/nlp/process/PTBTokenizer.class", b"test")
            self.assertEqual(runner.dependencies(), "test-scorer")

    def test_tokenizer_workspace_restores_module_after_failure(self):
        package = ModuleType("pycocoevalcap.tokenizer")
        ptb = ModuleType("pycocoevalcap.tokenizer.ptbtokenizer")
        package.ptbtokenizer = ptb
        source = self.root / "scorer"
        source.mkdir()
        jar = source / "tokenizer.jar"
        jar.touch()
        original = str(source / "ptbtokenizer.py")
        ptb.__file__ = original
        ptb.STANFORD_CORENLP_3_4_1_JAR = jar.name
        scratch = self.root / "output"
        scratch.mkdir()
        with (
            patch.dict(sys.modules, {package.__name__: package, ptb.__name__: ptb}),
            patch.object(Path, "symlink_to", side_effect=AssertionError("symlink")),
            self.assertRaisesRegex(RuntimeError, "scoring failed"),
            runner.tokenizer_workspace(scratch),
        ):
            self.assertEqual(Path(ptb.STANFORD_CORENLP_3_4_1_JAR), jar)
            self.assertTrue(Path(ptb.__file__).parent.is_relative_to(scratch))
            raise RuntimeError("scoring failed")
        self.assertEqual(ptb.__file__, original)
        self.assertEqual(ptb.STANFORD_CORENLP_3_4_1_JAR, jar.name)
        self.assertEqual(list(scratch.iterdir()), [])

    def test_planner_resolves_machine_inputs_and_rejects_wrong_evaluator(self):
        mock = package_root() / "examples/mock"
        system = yaml.safe_load((mock / "system.yaml").read_text())
        system["datasets"] = {
            self.b["id"]: {"root": "dataset", "snapshot_revision": "test-v1"}
        }
        system["profiles"]["evaluator"]["caption"] = {
            "type": "coco_caption",
            "environment": "current-python",
        }
        evaluation = yaml.safe_load((mock / "evaluation.yaml").read_text())
        evaluation["benchmarks"] = [self.b["id"]]
        evaluation["models"][0]["capabilities"] = {
            "tasks": {"image_captioning": "supported"},
            "output_types": ["free_text"],
            "modalities": ["image", "text"],
        }
        system_path = self.root / "system.yaml"
        eval_path = self.root / "evaluation.yaml"
        system_path.write_text(json.dumps(system))
        for profile in ("caption", "reference_eval"):
            evaluation["evaluator"]["profile"] = profile
            eval_path.write_text(json.dumps(evaluation))
            matrix, _ = self.app.user_matrix_plan(system_path, eval_path)
            plan = matrix["plans"][0]
            self.assertEqual(
                plan["compatibility"]["status"] == "incompatible", profile != "caption"
            )
            b = plan["resolved"]["specs"]["benchmark"]
            self.assertEqual(
                b["dataset"]["parameters"]["root"], str(self.root / "dataset")
            )
            self.assertEqual(b["metadata"]["dataset_snapshot_revision"], "test-v1")

    def test_manifest_and_smoke_normalization(self):
        manifest = self.root / "manifest.json"
        rows = []
        for i in range(1, 5001):
            name = f"COCO_val2014_{i:012d}.jpg"
            rows.append(
                {
                    "image_id": i,
                    "file_name": name,
                    "location": name,
                    "image_bytes": 5,
                    "references": [{"caption": "test"}] * (6 if i <= 10 else 5),
                }
            )
        data = {
            "rows": rows,
            "dataset": "MS COCO 2014 Karpathy test",
            "image_store": "images",
            "image_store_is_zip": False,
        }
        manifest.write_text(json.dumps(data))
        inputs = {
            "benchmark": self.b,
            "evaluation": dict(self.e, execution={"mode": "smoke", "sample_limit": 1}),
            "dataset_artifact": {
                "files": [{"path": str(manifest)}],
                "revision": "test",
            },
        }
        task = binding.build_task(inputs, {})
        self.app.schemas.validate("framework_task_artifact", task)
        self.assertEqual(task["metadata"]["limit"], 1)
        self.assertEqual(task["metadata"]["protocol"], self.b["protocol"])
        plan = impl.plan_evaluate(
            {
                "task": task,
                "service": self.service,
                "output_root": self.root,
                "log_path": self.root / "eval.log",
            },
            {},
        )
        self.app.schemas.validate("process_spec", plan["process"])
        record = {
            "image_id": 1,
            "caption": "A street.",
            "input_bytes": 5,
            "stop": "stop",
            "parameters": self.params,
            "usage": {"prompt_tokens": 128, "completion_tokens": 3},
        }
        gate = audit_predictions(rows[:1], [record], self.params)
        raw = {
            "native": dict.fromkeys(METRICS, 0.25),
            "model": "mock",
            "quality_gate": gate,
            "protocol": self.b["protocol"],
            "points_multiplier": 100,
        }
        (self.root / "scores.json").write_text(json.dumps(raw))
        samples = self.root / "captions.jsonl"
        samples.write_text(json.dumps(record))
        request = {
            "raw_result_root": str(self.root),
            "task": task,
            "service": self.service,
            "run_metadata": {
                "run_id": "smoke",
                "model": "mock",
                "benchmark": self.b["id"],
            },
        }
        result = impl.normalize(request, {})
        self.app.schemas.validate("canonical_result", result)
        self.assertEqual(result["metadata"]["caption_mode"], "native")
        self.assertEqual(result["metrics"]["CIDEr"]["value"], 25)
        self.assertEqual(
            result["breakdowns"]["summary"]["native_metrics"]["CIDEr"]["value"], 0.25
        )
        samples.write_text(json.dumps(dict(record, image_id=2)))
        with self.assertRaises(AdapterError):
            impl.normalize(request, {})

        with patch.dict(inputs["evaluation"]["parameters"], caption_mode="short"):
            short = binding.build_task(inputs, {})
            self.assertEqual(
                short["protocol_fingerprint"],
                binding.fingerprint(inputs, {})["protocol_fingerprint"],
            )
        self.assertNotEqual(short["protocol_fingerprint"], task["protocol_fingerprint"])
        protocol = short["metadata"]["protocol"]
        self.assertEqual(
            protocol,
            dict(
                task["metadata"]["protocol"], caption_mode="short", prompt=SHORT_PROMPT
            ),
        )
        request["task"] = short
        evidence = dict(record, prompt=SHORT_PROMPT, order=["image_url", "text"])
        samples.write_text(json.dumps(evidence))
        with self.assertRaises(AdapterError):
            impl.normalize(request, {})  # A native score report cannot be relabeled.
        (self.root / "scores.json").write_text(json.dumps(dict(raw, protocol=protocol)))
        self.assertEqual(
            impl.normalize(request, {})["metadata"]["caption_mode"], "short"
        )
        for key, wrong in (
            ("prompt", self.b["protocol"]["prompt"]),
            ("order", ["text", "image_url"]),
        ):
            for missing in (True, False):
                altered = dict(evidence)
                if missing:
                    del altered[key]
                else:
                    altered[key] = wrong
                samples.write_text(json.dumps(altered))
                with (
                    self.subTest(field=key, missing=missing),
                    self.assertRaises(AdapterError) as caught,
                ):
                    impl.normalize(request, {})
                self.assertEqual(caught.exception.code, "RESULT_INVALID")

        rows[0]["location"] = "../" + rows[0]["file_name"]
        manifest.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            read_manifest(manifest)

    def test_request_and_audit(self):
        answer = {
            "model": "mock",
            "usage": {"prompt_tokens": 100, "completion_tokens": 4},
            "choices": [{"finish_reason": "stop", "message": {"content": "A bridge."}}],
        }
        with patch.object(
            runner, "request_json", return_value=(200, answer)
        ) as transport:
            record = runner.predict(
                "dummy", self.params, "Describe this image.", b"test"
            )
            body = transport.call_args.kwargs["payload"]
            self.assertEqual(
                [item["type"] for item in body["messages"][0]["content"]],
                ["image_url", "text"],
            )
            self.assertIs(body["chat_template_kwargs"]["enable_thinking"], False)
            self.assertEqual(
                record["prompt"], body["messages"][0]["content"][1]["text"]
            )
            self.assertEqual(record["order"], ["image_url", "text"])
        record["image_id"] = 1
        rows = [{"image_id": 1, "image_bytes": 4}]
        for change in ({"stop": "length"}, {"caption": "looping phrase " * 4}):
            self.assertFalse(
                audit_predictions(rows, [{**record, **change}], self.params)["passed"]
            )
        for change in (
            {"caption": ""},
            {"input_bytes": 3},
            {"parameters": {}},
            {"stop": "unknown"},
        ):
            with self.assertRaises(ValueError):
                audit_predictions(rows, [{**record, **change}], self.params)

    def test_unmanaged_and_context_preflight(self):
        for change in ({"context_length": 512}, {"ownership": "attached"}):
            with self.assertRaises(AdapterError):
                impl.plan_evaluate(
                    {
                        "service": {**self.service, **change},
                        "task": {"metadata": {"protocol": self.b["protocol"]}},
                    },
                    {},
                )
