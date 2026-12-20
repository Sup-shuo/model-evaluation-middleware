import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from model_evaluation import package_root
from model_evaluation.core.app import Application
from model_evaluation.core.errors import ConfigError
from scripts import plan_campaign


class CampaignTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.spec = self.root / "campaign.yaml"
        self.output = self.root / "plans"
        self.evaluation = {
            "schema_version": "1.3",
            "models": ["first", "second"],
            "benchmarks": ["mmlu"],
            "backend": {"profile": "chat"},
            "evaluator": {"profile": "evaluation"},
        }
        (self.root / "evaluation.yaml").write_text(json.dumps(self.evaluation))
        self.targets = {}
        for name in ("alpha", "beta"):
            system = {
                "schema_version": "1.3",
                "system": {"name": name},
                "profiles": {
                    "backend": {
                        "chat": {
                            "type": "generic_openai",
                            "mode": "external",
                            "endpoint": {
                                "base_url": "http://localhost:9999/v1",
                                "auth": {"mode": "none"},
                            },
                        }
                    },
                    "evaluator": {
                        "evaluation": {
                            "type": "lm_eval",
                            "root": str(self.root),
                            "environment": {"type": "current"},
                        }
                    },
                },
                "models": {},
                "paths": {
                    "cache": str(self.root / name / "cache"),
                    "results": str(self.root / name / "results"),
                },
            }
            (self.root / f"{name}.yaml").write_text(json.dumps(system))
            self.targets[name] = {
                "system": f"{name}.yaml",
                "evaluation": "evaluation.yaml",
            }

    def invoke(self, *args, expected=0):
        self.spec.write_text(
            json.dumps({"schema_version": "1.0", "targets": self.targets})
        )
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(io.StringIO()):
            status = plan_campaign.main([str(self.spec), "-o", str(self.output), *args])
        self.assertEqual(status, expected, err.getvalue())
        return err.getvalue()

    def test_cli_on_packaged_cpu_example(self):
        root = package_root().parent
        proc = subprocess.run(
            [
                sys.executable,
                str(root / "scripts" / "plan_campaign.py"),
                str(root / "examples" / "campaign.yaml"),
                "--target",
                "mock",
                "--smoke",
                "--check-inputs",
                "-o",
                str(self.output),
            ],
            check=False,
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(Path(proc.stdout.strip()), self.output / "manifest.json")
        plan = Application(package_root(), self.root).load_matrix_plan(
            self.output / "plans" / "mock.json"
        )
        self.assertEqual(plan["plans"][0]["run_spec"]["benchmark"], "mock_demo")

    def test_plans_are_consumable_by_saved_matrix_route(self):
        app = Application(package_root(), self.root)
        with patch.object(
            plan_campaign, "check_plan_inputs", wraps=plan_campaign.check_plan_inputs
        ) as check:
            self.invoke("--smoke", "--check-inputs")
            self.assertEqual(check.call_count, 4)
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(set(manifest["targets"]), {"alpha", "beta"})
        for name, entry in manifest["targets"].items():
            plan = app.load_matrix_plan(self.output / entry["path"])
            self.assertEqual(plan["summary"]["user_config"]["system_name"], name)
            self.assertEqual(
                plan["summary"]["user_config"]["results_root"],
                str(self.root / name / "results"),
            )
            self.assertEqual(entry["runs"], 2)
            self.assertEqual(plan["matrix_id"], entry["matrix_id"])
            for child in plan["plans"]:
                specs = child["resolved"]["specs"]
                self.assertEqual(
                    specs["evaluation"]["execution"],
                    {"mode": "smoke", "sample_limit": 1},
                )
                self.assertFalse((self.root / name / "results").exists())

    def test_reference_plan_is_checked_before_publication(self):
        self.invoke("--target", "alpha")
        ref = self.output / "plans/alpha.json"
        self.output = self.root / "aligned"
        args = ("--target", "beta", "--reference-plan", str(ref))
        self.evaluation["models"].reverse()
        path = self.root / "evaluation.yaml"
        path.write_text(json.dumps(self.evaluation))
        self.invoke(*args)
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(
            manifest["reference_matrix_id"], json.loads(ref.read_text())["matrix_id"]
        )
        self.output = self.root / "rejected"
        self.assertIn("execution", self.invoke(*args, "--smoke", expected=1))
        self.evaluation["evaluator"]["parameters"] = {"request_seed": 1}
        path.write_text(json.dumps(self.evaluation))
        self.assertIn("evaluator.request_seed", self.invoke(*args, expected=1))
        self.assertFalse(self.output.exists())
        self.evaluation["models"].pop()
        path.write_text(json.dumps(self.evaluation))
        self.assertIn("pairs differ", self.invoke(*args, expected=1))
        self.assertFalse(self.output.exists())

    def test_local_selection_and_existing_output(self):
        self.targets["beta"]["system"] = "absent.yaml"
        self.assertIn("beta", self.invoke(expected=1))
        self.assertFalse(self.output.exists())
        self.invoke("--target", "alpha")
        manifest = (self.output / "manifest.json").read_text()
        self.assertEqual(set(json.loads(manifest)["targets"]), {"alpha"})
        self.invoke("--target", "alpha", "--smoke", expected=1)
        self.assertEqual((self.output / "manifest.json").read_text(), manifest)

    def test_input_failure_names_target_and_prevents_publication(self):
        with patch.object(
            plan_campaign,
            "check_plan_inputs",
            side_effect=ConfigError("missing inputs"),
        ):
            message = self.invoke("--check-inputs", expected=1)
        self.assertIn("missing inputs", message)
        self.assertIn("alpha", message)
        self.assertIn("beta", message)
        self.assertFalse(self.output.exists())

    def test_bad_names_duplicate_work_and_unknown_selection(self):
        self.assertIn(
            "Unknown campaign targets", self.invoke("--target", "absent", expected=1)
        )
        self.targets["beta"] = self.targets["alpha"]
        self.assertIn("duplicate execution plan", self.invoke(expected=1))
        self.targets["../escape"] = self.targets.pop("beta")
        self.assertIn("Invalid target name", self.invoke(expected=1))
        self.assertFalse(self.output.exists())

    def test_incompatible_model_fails_before_writing(self):
        self.evaluation.update(
            models=[
                {
                    "ref": "text-only",
                    "capabilities": {"tasks": {"multiple_choice_vqa": "unsupported"}},
                }
            ],
            benchmarks=["mmstar"],
        )
        (self.root / "evaluation.yaml").write_text(json.dumps(self.evaluation))
        message = self.invoke("--target", "alpha", expected=1)
        self.assertIn("unsupported", message)
        self.assertFalse(self.output.exists())
