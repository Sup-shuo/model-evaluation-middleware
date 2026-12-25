from __future__ import annotations

import errno
import json
import sys
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from model_evaluation import package_root
from model_evaluation.commands.queue import _drain, _execute, _failure, run_queue
from model_evaluation.core.app import Application
from model_evaluation.core.errors import (
    ConfigError,
    InsufficientDeviceMemoryError,
    ProcessError,
    ResourceError,
)
from model_evaluation.core.evaluation_pipeline import _finish_segment, _run_evaluator
from model_evaluation.core.resources import FileLease, ResourceManager
from model_evaluation.core.run_lifecycle import RunContext


class QueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.app = SimpleNamespace(
            root=self.root, project_root=self.root, host_runtime_root=self.root
        )
        self.submitted = []

    def submit(self, fn, package, project, directory, plan):
        self.submitted.append(directory.name)
        future = Future()
        future.set_result({"status": "failed" if directory.name == "a" else "success"})
        return future

    def drain(self, ids):
        claims = {
            key: [{"kind": "device", "id": device, "exclusive": True}]
            for key, device in ids.items()
        }
        rows = {key: {"status": "pending"} for key in ids}
        return _drain(self.app, self.root, ids, claims, rows, self, 2, 0)

    def test_skip_busy_head_and_refill_after_failure(self):
        rm = ResourceManager(self.root / "resources")
        with rm.acquire([{"kind": "device", "id": "0"}]):
            rows = self.drain({"busy": "0", "a": "1", "b": "1", "c": "2"})
        self.assertEqual(self.submitted, ["a", "c", "b"])
        self.assertEqual(rows["busy"]["status"], "pending")
        self.assertEqual(rows["a"]["status"], "failed")
        self.assertEqual(json.loads((self.root / "queue.json").read_text()), rows)

    def test_only_preallocation_contention_can_retry(self):
        with patch("model_evaluation.commands.queue.Application") as app:
            runner = app.return_value.orchestrator.return_value
            for details, status in (
                ({}, "pending"),
                ({"run_dir": "partial"}, "failed"),
            ):
                runner.execute.side_effect = ResourceError("busy", details=details)
                self.assertEqual(_execute(None, None, self.root, {})["status"], status)

    def test_retry_fills_gap_and_keeps_evidence_even_without_idle_wait(self):
        clock = [0]

        def submit(fn, package, project, directory, plan):
            self.submitted.append(directory.name)
            f = Future()
            if directory.name == "first":
                f.set_result(
                    dict(
                        status="failed",
                        retryable=True,
                        run_dir=str(len(self.submitted)),
                    )
                )
            else:
                f.set_result(dict(status="success"))
            return f

        self.submit = submit
        with (
            patch(
                "model_evaluation.commands.queue.time.monotonic",
                side_effect=lambda: clock[0],
            ),
            patch(
                "model_evaluation.commands.queue.time.sleep",
                side_effect=lambda delay: clock.__setitem__(0, clock[0] + delay),
            ),
        ):
            rows = self.drain({"first": "first", "later": "first"})
        self.assertEqual(self.submitted, ["first", "later", "first"])
        self.assertEqual(clock[0], 2)
        self.assertEqual(rows["first"]["history"][0]["run_dir"], "1")
        self.assertEqual(rows["first"]["run_dir"], "3")
        self.assertEqual(rows["later"]["status"], "success")
        self.assertEqual(json.loads((self.root / "queue.json").read_text()), rows)

    def test_admission_uses_stage_and_verified_cleanup(self):
        app = SimpleNamespace(schemas=None)
        exc = InsufficientDeviceMemoryError("busy")
        exc._model_eval_run_dir = self.root
        report = dict(
            plan_id="job",
            outcome="failed",
            failure_stage="SERVICE_STARTING",
            cleanup="clean",
        )
        with patch(
            "model_evaluation.commands.queue.inspect_run_product", return_value=report
        ):
            for cleanup, stage, early, retry in [
                ("clean", "SERVICE_STARTING", True, True),
                ("incomplete", "SERVICE_STARTING", True, False),
                ("clean", "SERVICE_STARTING", False, False),
                ("clean", "EVALUATING", True, False),
            ]:
                exc._model_eval_before_evaluation = early
                report.update(cleanup=cleanup, failure_stage=stage)
                row = _failure(exc, self.root, app, {"plan_id": "job"})
                self.assertEqual(row["retryable"], retry)
                self.assertEqual(row["stage"], stage)
                if cleanup == "incomplete":
                    self.assertEqual(row["category"], "cleanup")
            self.assertFalse(
                _failure(exc, self.root, app, {"plan_id": "different"})["retryable"]
            )

    def test_storage_failure_isolated_and_timeout_not_replayed(self):
        with patch("model_evaluation.commands.queue.Application") as app:
            runner = app.return_value.orchestrator.return_value
            for error, category, retry in [
                (OSError(errno.ESTALE, "stale"), "storage", True),
                (OSError(errno.ENOENT, "missing"), "storage", False),
                (
                    ProcessError("timeout", details={"reason": "readiness_timeout"}),
                    "readiness_timeout",
                    False,
                ),
                (ValueError("bad input"), "execution", False),
            ]:
                runner.execute.side_effect = error
                row = _execute(None, None, self.root, {})
                self.assertEqual((row["category"], row["retryable"]), (category, retry))

    def test_restart_cannot_reset_evaluation_progress(self):
        orch = Mock()
        orch.pm.run.return_value.returncode = 0
        orch.pm.stop_with_report.return_value = {"status": "clean"}
        orch._redact_diagnostic.side_effect = lambda x: x
        ctx = RunContext(plan={}, run_dir=self.root, started_at="")
        (self.root / "logs").mkdir()
        with patch(
            "model_evaluation.core.evaluation_pipeline.iso_now", return_value="now"
        ):
            _run_evaluator(orch, ctx, {})
        _finish_segment(orch, ctx, {"index": 0})
        self.assertIsNone(ctx.evaluator_returncode)
        self.assertTrue(ctx.evaluation_started)

    def test_unsafe_device_is_not_refilled_and_disjoint_device_runs(self):
        claims = {
            k: [{"kind": "device", "id": v}]
            for k, v in {"a": "0", "b": "0", "c": "1"}.items()
        }
        rows = {k: dict(status="pending") for k in claims}
        rows["a"] = dict(status="failed", category="cleanup")
        _drain(self.app, self.root, claims, claims, rows, self, 2, 0)
        self.assertEqual(self.submitted, ["c"])
        self.assertEqual(rows["b"]["status"], "pending")

    def test_busy_placement_does_not_allocate_run(self):
        plan = {
            "run_spec": {"overrides": {"placement": {"single_fraction": 0.7}}},
            "resolved": {"specs": {"platform": {}}, "platform": {"device": {}}},
        }
        with (
            patch("model_evaluation.commands.queue.Application") as app,
            patch(
                "model_evaluation.commands.queue.sample_placement",
                return_value=(False, []),
            ),
        ):
            self.assertEqual(
                _execute(None, None, self.root, plan), {"status": "pending"}
            )
            app.return_value.orchestrator.return_value.execute.assert_not_called()

    def mock_plan(self):
        app = Application(package_root(), self.root)
        demo = package_root() / "examples/mock"
        matrix, _ = app.user_matrix_plan(demo / "system.yaml", demo / "evaluation.yaml")
        path = self.root / "plan.json"
        path.write_text(json.dumps(matrix["plans"][0]))
        return app, path

    def test_duplicate_lock_and_interruption(self):
        app, path = self.mock_plan()
        with self.assertRaisesRegex(ConfigError, "duplicate"):
            run_queue(app, [path, path], self.root, 1, 0)
        with FileLease(self.root / ".queue.lock"), self.assertRaises(ResourceError):
            run_queue(app, [path], self.root, 1, 0)
        key = app.load_plan(path)["plan_id"]
        (self.root / "queue.json").write_text(json.dumps({key: {"status": "running"}}))
        with self.assertRaisesRegex(ConfigError, "interrupted"):
            run_queue(app, [path], self.root, 1, 0)

    @unittest.skipUnless(
        sys.platform.startswith("linux"), "requires procfs process ownership"
    )
    def test_managed_result_and_resume(self):
        app, path = self.mock_plan()
        rows = run_queue(app, [path], self.root, 2, 0)
        self.assertEqual(next(iter(rows.values()))["status"], "success", rows)
        self.assertEqual(run_queue(app, [path], self.root, 2, 0), rows)
