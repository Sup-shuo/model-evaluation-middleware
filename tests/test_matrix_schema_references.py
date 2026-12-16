from __future__ import annotations

import copy
import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from jsonschema import RefResolver

from model_evaluation.core.errors import ConfigError
from model_evaluation.core.matrix_config import MatrixSchemas

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "model_evaluation" / "schemas" / "user"
STAGES = [
    "PLATFORM_READY",
    "DATA_READY",
    "TASK_READY",
    "EVALUATOR_PREFLIGHT",
    "SERVICE_STARTING",
    "SERVICE_READY",
    "EVALUATING",
    "NORMALIZING",
    "CLEANING",
]


def _execution_plan(index: int) -> dict:
    """A complete, static external-service plan: no planner, hardware, or IDs computed."""
    run = {
        "schema_version": "1.0",
        "model": f"model-{index}",
        "platform": "test-platform",
        "deployment": "test-backend",
        "benchmark": "test-benchmark",
        "evaluation": "test-evaluator",
    }
    deployment = {
        "schema_version": "1.1",
        "id": run["deployment"],
        "backend": {"adapter": "test-backend"},
        "management": {"mode": "external"},
    }
    evaluation = {
        "schema_version": "1.1",
        "id": run["evaluation"],
        "framework": {"adapter": "test-evaluator"},
        "binding": {"adapter": "test-binding"},
    }
    requirements = {"schema_version": "1.0", "requirements": []}
    return {
        "schema_version": "1.0",
        "plan_id": f"test-plan-{index}",
        "run_spec": run,
        "adapters": [],
        "compatibility": {"status": "compatible"},
        "resources": [],
        "stages": list(STAGES),
        "resolved": {
            "specs": {
                "run": copy.deepcopy(run),
                "model": {
                    "schema_version": "1.0",
                    "id": run["model"],
                    "source": {"type": "other", "ref": "example/model"},
                },
                "platform": {
                    "schema_version": "1.1",
                    "id": run["platform"],
                    "evaluation_environment": {
                        "provider": "current",
                        "profile": "test",
                    },
                },
                "deployment": copy.deepcopy(deployment),
                "benchmark": {
                    "schema_version": "1.0",
                    "id": run["benchmark"],
                    "dataset": {"provider": "virtual"},
                    "protocol": {},
                    "metrics": ["accuracy"],
                },
                "evaluation": copy.deepcopy(evaluation),
            },
            "source_deployment_spec": deployment,
            "deployment_resolution": {"mode": "none", "override_applied": False},
            "source_evaluation_spec": evaluation,
            "evaluation_resolution": {"parameter_templates_removed": True},
            "management_mode": "external",
            "binding_adapter": "test-binding",
            "deferred_checks": [],
            "model_source": {
                "policy": "migration",
                "source_type": "other",
                "source_ref": "example/model",
                "source_revision": None,
                "revision_stable": False,
                "management_mode": "external",
                "local_materialization": False,
                "recording": "remote_endpoint",
            },
            "backend_requirements": copy.deepcopy(requirements),
            "platform": {
                "evaluation_environment": {
                    "schema_version": "1.0",
                    "provider": "current",
                    "identity": "schema-test",
                },
                "device_probe_skipped": True,
                "runtime_probe_skipped": True,
                "reason": "external service fixture",
            },
            "dataset_resolution": {"dataset_id": "virtual", "revision": "fixture-v1"},
            "binding_requirements": copy.deepcopy(requirements),
        },
    }


def _matrix_plan(count: int = 21) -> dict:
    plans = [_execution_plan(index) for index in range(count)]
    return {
        "schema_version": "1.0",
        "matrix_id": "matrix-" + "0" * 24,
        "matrix_spec": {
            "schema_version": "1.0",
            "id": "test-matrix",
            "models": [plan["run_spec"]["model"] for plan in plans],
            "platforms": ["test-platform"],
            "deployments": ["test-backend"],
            "benchmarks": ["test-benchmark"],
            "evaluations": ["test-evaluator"],
        },
        "plans": plans,
        "summary": {"runs": count, "incompatible": 0, "planning_cache_entries": 0},
    }


class MatrixSchemaReferenceTests(unittest.TestCase):
    def setUp(self):
        self.schemas = MatrixSchemas(SCHEMAS)
        digest = patch.object(
            hashlib, "sha256", side_effect=AssertionError("hash computation forbidden")
        )
        self.no_hash = digest.start()
        self.addCleanup(digest.stop)
        remote = patch.object(
            RefResolver,
            "resolve_remote",
            side_effect=AssertionError(
                "schema must resolve from the canonical local store"
            ),
        )
        self.no_remote = remote.start()
        self.addCleanup(remote.stop)

    def test_document_ids_and_store_are_canonical_without_shadow_aliases(self):
        self.assertEqual(
            self.schemas._load("matrix_plan")["$id"],
            (SCHEMAS / "matrix_plan.schema.json").as_uri(),
        )
        store = self.schemas._resolver_store()
        expected = {
            path.as_uri()
            for directory in (SCHEMAS.parent, SCHEMAS)
            for path in directory.glob("*.schema.json")
        }
        self.assertEqual(set(store), expected)
        self.assertTrue(all(uri == document["$id"] for uri, document in store.items()))
        raw = json.loads((SCHEMAS / "matrix_plan.schema.json").read_text())
        self.assertEqual(raw["$id"], "matrix_plan.schema.json")

    def test_twenty_one_complete_execution_plans_resolve_offline(self):
        self.schemas.validate("matrix_plan", _matrix_plan())
        self.no_hash.assert_not_called()
        self.no_remote.assert_not_called()

    def test_repeated_validations_do_not_leak_reference_scope(self):
        for count in (1, 21, 50, 21):
            with self.subTest(count=count):
                self.schemas.validate("matrix_plan", _matrix_plan(count))

    def test_final_plan_still_requires_complete_execution_stages(self):
        payload = _matrix_plan()
        payload["plans"][-1]["stages"].pop()
        with self.assertRaisesRegex(ConfigError, r"plans\.20\.stages"):
            self.schemas.validate("matrix_plan", payload)

    def test_final_plan_nested_specs_are_not_skipped(self):
        payload = _matrix_plan()
        payload["plans"][-1]["resolved"]["specs"]["model"]["id"] = ""
        with self.assertRaisesRegex(
            ConfigError, r"plans\.20\.resolved\.specs\.model\.id"
        ):
            self.schemas.validate("matrix_plan", payload)

    def test_root_matrix_spec_references_still_validate(self):
        payload = _matrix_plan()
        payload["matrix_spec"]["models"] = []
        with self.assertRaisesRegex(ConfigError, r"matrix_spec\.models"):
            self.schemas.validate("matrix_plan", payload)


if __name__ == "__main__":
    unittest.main()
