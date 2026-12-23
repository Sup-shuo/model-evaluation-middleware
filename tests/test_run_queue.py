from __future__ import annotations

import json
import sys
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from model_evaluation import package_root
from model_evaluation.commands.queue import _drain, _execute, run_queue
from model_evaluation.core.app import Application
from model_evaluation.core.errors import ConfigError, ResourceError
from model_evaluation.core.resources import FileLease, ResourceManager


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
