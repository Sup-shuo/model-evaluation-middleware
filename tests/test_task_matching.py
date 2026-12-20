"""Offline checks of model task matching and the formal result boundary."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import yaml

from model_evaluation import package_root
from model_evaluation.core.app import Application
from model_evaluation.core.errors import CompatibilityError, SchemaValidationError
from model_evaluation.core.orchestrator_execution import execute_plan
from model_evaluation.core.results import build_run_config, run_id_base
from model_evaluation.core.run_mode import execution_scope, plan_scope
from model_evaluation.summary import candidate_from_run
from model_evaluation.summary_schema import formal_reason, validate_candidate

try:
    from test_batch_product import _write_json, _write_product
    from test_result_summary import candidate
except ModuleNotFoundError:
    from tests.test_batch_product import _write_json, _write_product
    from tests.test_result_summary import candidate

MOCK = package_root() / "examples" / "mock"
FORMAL = {"id": "vision-choice", "version": 1, "purpose": "formal"}
DIAGNOSTIC = {
    **FORMAL,
    "purpose": "diagnostic",
    "parent_run": "original-run",
    "variation": "shorter output budget",
}
CAPS = {
    "source": "reviewed",
    "tasks": {"multiple_choice_vqa": "supported"},
    "modalities": ["image", "text"],
    "output_types": ["choice"],
}


class TaskMatchingTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.app = Application(package_root(), self.root)
        self.evaluation = yaml.safe_load((MOCK / "evaluation.yaml").read_text())
        system = yaml.safe_load((MOCK / "system.yaml").read_text())
        system["profiles"]["evaluator"]["vision"] = {
            "type": "evalscope",
            "environment": "current-python",
        }
        self.system = self.root / "system.yaml"
        self.system.write_text(yaml.safe_dump(system), encoding="utf-8")
        self.evaluation["evaluator"] = {"profile": "vision"}
        self.evaluation["benchmarks"] = ["mmstar"]
        self.model = self.evaluation["models"][0]

    def load(self, *, smoke=False):
        path = self.root / "evaluation.yaml"
        path.write_text(yaml.safe_dump(self.evaluation), encoding="utf-8")
        return self.app.load_user_config(self.system, path, smoke=smoke)

    def plan(self, *, smoke=False):
        matrix = self.app.build_user_matrix_plan(self.load(smoke=smoke))
        return matrix["plans"][0]

    def test_catalog_matrix_records_decisions_and_blocks_before_resource_claims(self):
        catalog = self.root / "models"
        catalog.mkdir()
        rows = {
            "supported": CAPS,
            "unknown": {**CAPS, "tasks": {"multiple_choice_vqa": "unknown"}},
            "text-only": {**CAPS, "modalities": ["text"]},
            "captioner": {
                "tasks": {"multiple_choice_vqa": "unknown"},
                "output_types": ["free_text"],
                "recommended_benchmarks": ["caption-test"],
            },
        }
        for name, caps in rows.items():
            model = {
                **self.model,
                "schema_version": "1.0",
                "id": name,
                "capabilities": caps,
            }
            (catalog / f"{name}.yaml").write_text(
                yaml.safe_dump(model), encoding="utf-8"
            )
        self.evaluation["models"] = list(rows)
        matrix = self.app.build_user_matrix_plan(self.load())
        self.assertEqual(matrix["summary"]["incompatible"], 3)
        supported, unknown, text_only, captioner = matrix["plans"]
        match = supported["resolved"]["task_match"]
        self.assertEqual(match["source"], "reviewed")
        self.assertEqual(match["status"], "supported")
        self.assertNotEqual(supported["compatibility"]["status"], "incompatible")
        self.assertEqual(unknown["resolved"]["task_match"]["status"], "unknown")
        self.assertEqual(
            text_only["resolved"]["task_match"]["checks"]["modalities"], "unsupported"
        )
        self.assertEqual(captioner["resolved"]["task_match"]["status"], "unsupported")
        self.assertEqual(captioner["run_spec"]["benchmark"], "mmstar")
        controller = Mock(schemas=self.app.schemas, registry=self.app.registry)
        with self.assertRaisesRegex(CompatibilityError, "caption-test"):
            execute_plan(controller, captioner)
        controller.resources.run_lock.assert_not_called()
        controller.resources.acquire.assert_not_called()

    def test_unknown_is_probeable_but_explicit_mismatch_is_not(self):
        self.model["capabilities"] = {"tasks": CAPS["tasks"]}
        full = self.plan()
        self.assertEqual(full["compatibility"]["status"], "incompatible")
        self.assertEqual(
            full["compatibility"]["diagnostics"][0]["code"], "MODEL_TASK_UNKNOWN"
        )
        smoke = self.plan(smoke=True)
        self.assertNotEqual(smoke["compatibility"]["status"], "incompatible")
        self.assertEqual(
            smoke["compatibility"]["diagnostics"][0]["severity"], "warning"
        )
        self.assertEqual(plan_scope(smoke), {"run_mode": "smoke", "sample_limit": 1})
        self.model["capabilities"] = {
            **CAPS,
            "tasks": {"multiple_choice_vqa": "unsupported"},
        }
        blocked = self.plan(smoke=True)
        self.assertEqual(blocked["compatibility"]["status"], "incompatible")
        self.assertEqual(
            blocked["compatibility"]["diagnostics"][0]["code"], "MODEL_TASK_UNSUPPORTED"
        )

    def test_unsupported_evaluator_blocks_an_otherwise_matching_model(self):
        self.model["capabilities"] = CAPS
        self.evaluation["evaluator"] = {"profile": "reference_eval"}
        plan = self.plan(smoke=True)
        self.assertEqual(plan["compatibility"]["status"], "incompatible")
        self.assertEqual(
            plan["resolved"]["task_match"]["checks"]["evaluator.reference_eval"],
            "unsupported",
        )

    def test_legacy_opt_in_and_benchmark_without_requirements(self):
        legacy = self.plan()
        self.assertEqual(legacy["resolved"]["task_match"]["source"], "missing")
        self.assertNotEqual(legacy["compatibility"]["status"], "incompatible")
        self.evaluation["protocol"] = FORMAL
        self.assertEqual(self.plan()["compatibility"]["status"], "incompatible")
        self.evaluation["benchmarks"] = ["mock_demo"]
        untyped = self.plan()
        self.assertNotIn("task_match", untyped["resolved"])
        self.assertNotEqual(untyped["compatibility"]["status"], "incompatible")

    def test_diagnostic_lineage_survives_freezing_and_smoke(self):
        self.evaluation["protocol"] = DIAGNOSTIC
        for smoke in (False, True):
            with self.subTest(smoke=smoke):
                bundle = self.load(smoke=smoke)
                self.assertEqual(bundle.generated["run_mode"], "diagnostic")
                plan = self.app.build_user_matrix_plan(bundle)["plans"][0]
                self.assertNotEqual(plan["compatibility"]["status"], "incompatible")
                self.assertIn("_diagnostic_", run_id_base(plan))
                config = build_run_config(
                    plan, run_id="run-1", started_at="2026-01-01T00:00:00Z"
                )
                self.app.schemas.validate("run_config", config)
                self.assertEqual(config["evaluator"]["protocol"], DIAGNOSTIC)
                self.assertEqual(config["run_mode"], "diagnostic")
                self.assertEqual(config["sample_limit"], 1 if smoke else None)
                self.assertEqual(execution_scope(config), plan_scope(plan))
                self.assertEqual(formal_reason(config, "run-1"), "diagnostic run")

    def test_clean_completed_diagnostic_is_excluded_from_formal_results(self):
        root = self.root / "run-1"
        _write_product(root)
        for name in ("config/run_config", "terminal", "result", "metrics"):
            path = root / f"{name}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            if name == "config/run_config":
                data["evaluator"]["protocol"] = DIAGNOSTIC
            scope = data.setdefault("metadata", {}) if name == "result" else data
            scope["run_mode"] = "diagnostic"
            _write_json(path, data)
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            candidate_from_run(root, self.root)
        # A stale outer scope cannot override the bound purpose.
        config = {"run_mode": "full", "evaluator": {"protocol": DIAGNOSTIC}}
        self.assertEqual(execution_scope(config)["run_mode"], "diagnostic")
        self.assertEqual(formal_reason(config, "run-1"), "diagnostic run")

    def test_v3_import_requires_evidence_of_a_passed_gate(self):
        row = candidate(benchmark="mmstar", framework="evalscope")
        alignment = row["protocol"]["conditions"]["alignment"]
        alignment["Answer scoring version"] = 3
        with self.assertRaisesRegex(ValueError, "quality gate"):
            validate_candidate(row, allow_legacy_mmstar=True)
        alignment["Quality gate passed"] = True
        validate_candidate(row, allow_legacy_mmstar=True)

    def test_summary_import_rejects_diagnostic_protocol(self):
        row = candidate()
        evidence = row["protocol"]["conditions"]["alignment"]
        evidence["Evaluation protocol"] = FORMAL
        validate_candidate(row)
        evidence["Evaluation protocol"] = DIAGNOSTIC
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            validate_candidate(row)

    def test_failed_quality_gate_excludes_a_clean_result(self):
        root = self.root / "run-1"
        _write_product(root)
        path = root / "result.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["metadata"] = {"quality_gate": {"passed": False}}
        _write_json(path, data)
        with self.assertRaisesRegex(ValueError, "quality gate"):
            candidate_from_run(root, self.root)

    def test_schema_rejects_malformed_evidence_and_lineage(self):
        for key in ("parent_run", "variation"):
            self.evaluation["protocol"] = {
                k: v for k, v in DIAGNOSTIC.items() if k != key
            }
            with self.subTest(missing=key), self.assertRaises(SchemaValidationError):
                self.load()
        self.evaluation["protocol"] = {**FORMAL, "parent_run": "run-1"}
        with self.assertRaises(SchemaValidationError):
            self.load()
        self.evaluation["protocol"] = FORMAL
        for caps in (
            {"tasks": {"test": True}},
            {"modalities": ["text", "text"]},
            {"source": "guessed"},
        ):
            self.model["capabilities"] = caps
            with self.subTest(caps=caps), self.assertRaises(SchemaValidationError):
                self.load()
