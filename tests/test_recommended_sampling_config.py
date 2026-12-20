"""Check catalog ownership and per-model binding without launching a service."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from model_evaluation import package_root
from model_evaluation.core.app import Application
from model_evaluation.core.errors import ConfigError, ModelEvalError
from model_evaluation.core.run_mode import plan_scope

RECOMMENDATION = {
    "source": "model-card@revision-a",
    "thinking_mode": "enabled",
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
}


class RecommendedSamplingConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.app = Application(package_root(), self.root)
        mock = package_root() / "examples" / "mock"
        self.system = yaml.safe_load((mock / "system.yaml").read_text())
        self.system_params = {}
        self.system["profiles"]["evaluator"]["vision"] = {
            "type": "evalscope",
            "environment": "current-python",
            "parameters": self.system_params,
        }
        self.params = {
            "mmstar_standard": "recommended",
            "mmstar_answer_protocol": "thinking",
            "max_tokens": 32768,
            "thinking_mode": "enabled",
            "seed": 0,
            "metric_maps": {"mmstar": {"mean_acc": "accuracy"}},
        }
        self.model = {
            "id": "arbitrary-name",
            "source": {"type": "other", "ref": "example/model"},
            "recommended_sampling": RECOMMENDATION.copy(),
        }
        self.evaluation = {
            "schema_version": "1.3",
            "models": [self.model],
            "benchmarks": ["mmstar"],
            "backend": {"profile": "reference"},
            "evaluator": {"profile": "vision", "parameters": self.params},
        }

    def compile(self, *, smoke=False):
        system = self.root / "system.yaml"
        evaluation = self.root / "evaluation.yaml"
        system.write_text(json.dumps(self.system))
        evaluation.write_text(json.dumps(self.evaluation))
        return self.app.load_user_config(system, evaluation, smoke=smoke)

    def test_catalog_and_inline_models_get_only_their_own_parameters(self):
        catalog = self.root / "models"
        catalog.mkdir()
        (catalog / "a.yaml").write_text(
            json.dumps(dict(self.model, schema_version="1.0"))
        )
        other = copy.deepcopy(self.model)
        other["id"] = "other"
        other["recommended_sampling"].update(source="card-b", top_k=-1, temperature=1.1)
        self.evaluation["models"] = [
            "arbitrary-name",
            other,
            dict(self.model, id="same-settings"),
        ]
        for smoke in (True, False):
            with self.subTest(smoke=smoke):
                bundle = self.compile(smoke=smoke)
                matrix = self.app.build_user_matrix_plan(bundle)
                self.assertEqual(matrix["summary"]["incompatible"], 0)
                self.assertEqual(len(matrix["plans"]), 3)
                self.assertEqual(len(matrix["matrix_spec"]["evaluations"]), 2)
                path = self.root / "plan.json"
                path.write_text(json.dumps(matrix))
                self.assertEqual(self.app.load_matrix_plan(path), matrix)
                for child in matrix["plans"]:
                    specs = child["resolved"]["specs"]
                    model = specs["model"]
                    expected = (
                        other["recommended_sampling"]
                        if model["experiment_id"] == "other"
                        else RECOMMENDATION
                    )
                    self.assertEqual(
                        model["metadata"]["recommended_sampling"], expected
                    )
                    params = specs["evaluation"]["parameters"]
                    self.assertEqual(params["sampling_source"], expected["source"])
                    for key in expected.keys() - {"source"}:
                        self.assertEqual(params[key], expected[key])
                    self.assertEqual(params["seed"], 0)
                    self.assertEqual(params["eval_batch_size"], 1)
                    self.assertEqual(
                        plan_scope(child)["run_mode"], "smoke" if smoke else "full"
                    )

    def test_direct_answer_and_bad_budget_are_checked_by_the_binding(self):
        self.model["recommended_sampling"]["thinking_mode"] = "disabled"
        self.params.update(
            mmstar_answer_protocol="direct",
            thinking_mode="disabled",
            max_tokens=16384,
            seed=4294967295,
            eval_batch_size=1,
        )
        bundle = self.compile()
        matrix = self.app.build_user_matrix_plan(bundle)
        params = matrix["plans"][0]["resolved"]["specs"]["evaluation"]["parameters"]
        self.assertEqual(params["thinking_mode"], "disabled")
        self.assertEqual(params["seed"], 4294967295)
        self.params["max_tokens"] = 32768
        with self.assertRaisesRegex(ModelEvalError, "budget"):
            self.app.build_user_matrix_plan(self.compile())

    def test_no_fallback_or_metadata_override(self):
        declared = self.model.pop("recommended_sampling")
        self.model["metadata"] = {"recommended_sampling": declared}
        with self.assertRaisesRegex(ConfigError, "recommended_sampling"):
            self.compile()
        self.model["recommended_sampling"] = declared
        with self.assertRaisesRegex(ConfigError, "recommended_sampling"):
            self.compile()

    def test_invalid_or_incomplete_recommendation(self):
        for key in RECOMMENDATION:
            with (
                self.subTest(missing=key),
                patch.dict(self.model["recommended_sampling"]),
            ):
                del self.model["recommended_sampling"][key]
                with self.assertRaises(ConfigError):
                    self.compile()
        for key, value in (
            ("source", " "),
            ("top_k", 0),
            ("top_k", False),
            ("top_k", 3.0),
            ("temperature", 0),
            ("top_p", 0),
            ("min_p", -0.1),
            ("presence_penalty", 3),
            ("repetition_penalty", 0),
            ("seed", 42),
            ("thinking_mode", "disabled"),
        ):
            with (
                self.subTest(invalid=key, value=value),
                patch.dict(self.model["recommended_sampling"], {key: value}),
                self.assertRaises(ConfigError),
            ):
                self.compile()

    def test_reject_implicit_settings_and_cross_task_selection(self):
        for key in ("seed", "thinking_mode"):
            with (
                self.subTest(field=key),
                patch.dict(self.params),
                patch.dict(self.system_params),
            ):
                self.system_params[key] = self.params.pop(key)
                with self.assertRaisesRegex(ConfigError, key):
                    self.compile()
        self.evaluation["benchmarks"].append("evalscope_gsm8k_smoke")
        with self.assertRaisesRegex(ConfigError, "mmstar"):
            self.compile()

    def test_conflicts_even_if_values_equal(self):
        for layer in (self.params, self.system_params):
            for key in RECOMMENDATION.keys() - {"thinking_mode"}:
                param = "sampling_source" if key == "source" else key
                with (
                    self.subTest(field=key, system=layer is self.system_params),
                    patch.dict(layer, {param: RECOMMENDATION[key]}),
                    self.assertRaisesRegex(ConfigError, param),
                ):
                    self.compile()
            with (
                patch.dict(layer, eval_batch_size=2),
                self.assertRaisesRegex(ConfigError, "eval_batch_size"),
            ):
                self.compile()

    def test_native_and_unified_keep_existing_defaults(self):
        for standard in ("native", "unified"):
            self.params["mmstar_standard"] = standard
            bundle = self.compile()
            profile = bundle.specs.resolve(
                "evaluation", bundle.generated["evaluation_id"]
            )
            params = profile["parameters"]
            self.assertEqual(params["temperature"], 0)
            self.assertEqual(params["eval_batch_size"], 8)
            self.assertNotIn("sampling_source", params)
            self.assertNotIn("exclude", bundle.matrix_spec)
