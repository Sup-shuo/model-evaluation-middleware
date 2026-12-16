from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model_evaluation.core.batch_product import inspect_batch_product
from model_evaluation.core.errors import ResultProductError
from model_evaluation.core.matrix import MatrixExecutor
from model_evaluation.core.matrix_config import MatrixSchemas
from model_evaluation.core.result_relocation import (
    ResultRelocationMap,
    load_result_relocation,
)
from model_evaluation.core.schema.validator import SchemaStore

try:
    from test_result_protocol import _write_reproduction_records
except ModuleNotFoundError:
    from tests.test_result_protocol import _write_reproduction_records


PLAN_ID = "plan-" + "1" * 24
MATRIX_ID = "matrix-" + "1" * 24


def _plan(*, plan_id: str = PLAN_ID, timezone_name: str | None = None) -> dict:
    metadata = {} if timezone_name is None else {"timezone": timezone_name}
    return {
        "plan_id": plan_id,
        "run_spec": {
            "model": "model-catalog-entry",
            "benchmark": "bbh",
            "platform": "system",
            "deployment": "vllm",
            "evaluation": "lm-eval",
        },
        "resolved": {
            "specs": {
                "model": {
                    "id": "model-runtime-id",
                    "experiment_id": "model-catalog-entry",
                },
                "platform": {"metadata": metadata},
                "evaluation": {"framework": {"adapter": "lm_eval"}},
            }
        },
    }


def _result(run_id: str) -> dict:
    summary = {"accuracy": {"value": 0.75, "stderr": 0.02, "higher_is_better": True}}
    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "model": "model-catalog-entry",
        "benchmark": "bbh",
        "framework": "lm_eval",
        "metrics": summary,
        "raw_result": {
            "path": "raw/framework_result.json",
            "media_type": "application/json",
        },
        "breakdowns": {
            "summary": {
                "id": "bbh",
                "kind": "group",
                "metric_namespace": "canonical",
                "metrics": summary,
            },
            "groups": {
                "bbh": {
                    "label": "BBH",
                    "metrics": {"acc_norm,none": {"value": 0.75, "stderr": 0.02}},
                    "canonical_metrics": {"accuracy": {"value": 0.75}},
                    "subtasks": ["boolean_expressions"],
                }
            },
            "tasks": {
                "boolean_expressions": {
                    "label": "Boolean Expressions",
                    "metrics": {"acc_norm,none": {"value": 1.0}},
                    "canonical_metrics": {"accuracy": {"value": 1.0}},
                    "sample_count": {"original": 250, "effective": 1},
                    "num_fewshot": 3,
                    "version": "1.0",
                    "config": {"dataset_path": "/cache/bbh", "tag": "a\tb"},
                }
            },
        },
    }


def _metrics(result: dict) -> dict:
    breakdowns = result["breakdowns"]
    return {
        "schema_version": "1.0",
        "run_id": result["run_id"],
        "model": result["model"],
        "benchmark": result["benchmark"],
        "framework": result["framework"],
        "summary": result["metrics"],
        "groups": breakdowns["groups"],
        "tasks": breakdowns["tasks"],
    }


def _terminal(run_id: str) -> dict:
    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "outcome": "success",
        "started_at": "2026-01-01T08:00:00+08:00",
        "finished_at": "2026-01-01T08:01:00+08:00",
        "timezone": "Asia/Shanghai",
        "cleanup": {"status": "clean", "backend": {"status": "clean"}},
        "warnings": [],
    }


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_product(run_dir: Path) -> None:
    result = _result(run_dir.name)
    _write_json(run_dir / "result.json", result)
    _write_json(run_dir / "metrics.json", _metrics(result))
    _write_json(run_dir / "terminal.json", _terminal(run_dir.name))
    _write_reproduction_records(
        run_dir,
        model="model-catalog-entry",
        started_at="2026-01-01T08:00:00+08:00",
    )
    config_path = run_dir / "config" / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["plan_id"] = PLAN_ID
    _write_json(config_path, config)
    _write_json(run_dir / "raw" / "framework_result.json", {})


def _executor(results_root: Path) -> MatrixExecutor:
    executor = object.__new__(MatrixExecutor)
    executor.results_root = results_root.resolve()
    executor.result_relocation = ResultRelocationMap(executor.results_root)
    executor.app = SimpleNamespace(
        schemas=SchemaStore(ROOT / "model_evaluation" / "schemas"),
        matrix_schemas=MatrixSchemas(ROOT / "model_evaluation" / "schemas" / "user"),
    )
    return executor


class BatchProductTests(unittest.TestCase):
    def test_new_run_product_is_consumed_without_sha_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            run_dir = root / "run-new"
            _write_product(run_dir)
            (run_dir / "SHA256SUMS").write_text(
                "intentionally stale\n", encoding="utf-8"
            )

            ok, reason, result = _executor(root)._validate_success_record(
                {"run_dir": str(run_dir), "result_path": str(run_dir / "result.json")},
                _plan(),
            )

        self.assertTrue(ok, reason)
        self.assertEqual(result["metrics"]["accuracy"]["value"], 0.75)

    def test_new_run_product_rejects_result_metrics_disagreement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            run_dir = root / "run-new"
            _write_product(run_dir)
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            metrics["summary"]["accuracy"]["value"] = 0.1
            _write_json(run_dir / "metrics.json", metrics)

            ok, reason, result = _executor(root)._validate_success_record(
                {"run_dir": str(run_dir), "result_path": str(run_dir / "result.json")},
                _plan(),
            )

        self.assertFalse(ok)
        self.assertIn("summary metrics", reason)
        self.assertIsNone(result)

    def test_legacy_run_product_supports_relocation_without_sha(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            old_root = base / "old-results"
            current = base / "current-results"
            current.mkdir()
            run_dir = current / "run-legacy"
            old_run = old_root / run_dir.name
            _write_json(run_dir / "canonical_result.json", _result(run_dir.name))
            _write_json(run_dir / "terminal_record.json", {"outcome": "success"})
            _write_json(
                run_dir / "config" / "execution_plan.json", {"plan_id": PLAN_ID}
            )
            _write_json(
                current / "RELOCATION.json",
                {
                    "schema_version": "1.0",
                    "mappings": [{"old_root": str(old_root), "new_root": str(current)}],
                },
            )
            executor = _executor(current)
            executor.result_relocation = load_result_relocation(current)

            ok, reason, result = executor._validate_success_record(
                {
                    "run_dir": str(old_run),
                    "canonical_result_path": str(old_run / "canonical_result.json"),
                },
                _plan(),
            )

        self.assertTrue(ok, reason)
        self.assertEqual(result["run_id"], "run-legacy")

    def test_batch_id_uses_system_timezone_and_collision_suffix(self) -> None:
        instant = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(
            MatrixExecutor._batch_id({"plans": [_plan()]}, when=instant), "260101-0800"
        )
        matrix = {"plans": [_plan(timezone_name="America/Los_Angeles")]}
        self.assertEqual(MatrixExecutor._batch_id(matrix, when=instant), "251231-1600")

        with tempfile.TemporaryDirectory() as td:
            executor = _executor(Path(td))
            first = Path(td) / "_batches" / "251231-1600"
            first.mkdir(parents=True)
            allocated = executor._allocate_batch_dir(matrix, when=instant)
            self.assertEqual(allocated.name, "251231-1600-2")

    def test_finalize_writes_only_lightweight_public_product_and_detail_tables(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            run_dir = root / "run-new"
            batch_dir = root / "_batches" / "260101-0800"
            batch_dir.mkdir(parents=True)
            _write_product(run_dir)
            plan = _plan()
            matrix_plan = {"matrix_id": MATRIX_ID, "plans": [plan]}
            status = {
                PLAN_ID: {
                    "index": 1,
                    "plan_id": PLAN_ID,
                    "model_id": "model-experiment-id",
                    "model_label": "Model Label",
                    "model_ref": "Org/Model",
                    "benchmark": "bbh",
                    "platform": "system",
                    "deployment": "vllm",
                    "evaluation": "lm-eval",
                    "status": "success",
                    "attempts": 1,
                    "run_dir": str(run_dir),
                    "result_path": str(run_dir / "result.json"),
                }
            }

            executor = _executor(root)
            summary = executor._finalize_batch(
                batch_dir, matrix_plan, status, hard_stop=False, keep_going=False
            )

            public = {
                "summary.json",
                "runs.json",
                "metrics.tsv",
                "group_metrics.tsv",
                "task_metrics.tsv",
            }
            self.assertTrue(all((batch_dir / name).is_file() for name in public))
            self.assertFalse((batch_dir / "SHA256SUMS").exists())
            self.assertFalse((batch_dir / "batch_terminal_record.json").exists())
            self.assertFalse((batch_dir / "canonical_results.json").exists())
            runs = json.loads((batch_dir / "runs.json").read_text(encoding="utf-8"))
            groups = (batch_dir / "group_metrics.tsv").read_text(encoding="utf-8")
            tasks = (batch_dir / "task_metrics.tsv").read_text(encoding="utf-8")
            report = inspect_batch_product(
                batch_dir,
                matrix_schemas=executor.app.matrix_schemas,
                run_schemas=executor.app.schemas,
            )
            self.assertEqual(report["checked_runs"], 1)
            for name in ("metrics.tsv", "group_metrics.tsv", "task_metrics.tsv"):
                table = batch_dir / name
                original = table.read_text(encoding="utf-8")
                table.write_text(original + "unexpected-row\n", encoding="utf-8")
                with self.assertRaisesRegex(ResultProductError, "contents disagree"):
                    inspect_batch_product(
                        batch_dir,
                        matrix_schemas=executor.app.matrix_schemas,
                        run_schemas=executor.app.schemas,
                    )
                table.write_text(original, encoding="utf-8")

        self.assertEqual(summary["outcome"], "success")
        self.assertEqual(runs[0]["result_path"], str(run_dir / "result.json"))
        self.assertIn("framework_native\tacc_norm,none\t0.75", groups)
        self.assertIn("canonical\taccuracy\t0.75", groups)
        self.assertIn("boolean_expressions\tBoolean Expressions", tasks)
        self.assertIn("\t250\t1\t3\t1.0\t", tasks)


if __name__ == "__main__":
    unittest.main()
