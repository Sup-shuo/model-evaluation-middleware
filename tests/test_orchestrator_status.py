import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from model_evaluation.core.orchestrator import Orchestrator


class OrchestratorStatusTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "first"
        self.controller = self.new_controller()
        self.controller._status(self.run, "CREATED")

    def new_controller(self):
        return Orchestrator(
            project_root=self.root,
            schemas=None,
            registry=None,
            process_manager=None,
            resource_manager=None,
            results_root=self.root,
            cache_root=self.root / "cache",
        )

    def test_stale_read_after_replace_cannot_roll_back_transition(self):
        self.controller._status(self.run, "PLANNED")
        with patch(
            "model_evaluation.core.orchestrator.current_state", return_value="CREATED"
        ):
            self.assertEqual(self.controller._current_state(self.run), "PLANNED")
            self.controller._status(self.run, "PLATFORM_READY")
            self.assertEqual(self.controller._current_state(self.run), "PLATFORM_READY")

    def test_status_is_scoped_to_run_directory(self):
        other = self.root / "second"
        self.assertIsNone(self.controller._current_state(other))
        self.controller._status(other, "CREATED")
        self.controller._status(other, "PLANNED")
        self.assertEqual(self.controller._current_state(self.run), "CREATED")
        self.controller._status(self.run, "PLANNED")

    def test_failed_replace_does_not_advance_state(self):
        with patch(
            "model_evaluation.core.files.os.replace",
            side_effect=OSError("write failed"),
        ):
            with self.assertRaisesRegex(OSError, "write failed"):
                self.controller._status(self.run, "PLANNED")
        self.assertEqual(self.controller._last_status, (self.run, "CREATED"))
        self.assertEqual(self.new_controller()._current_state(self.run), "CREATED")
        self.controller._status(self.run, "PLANNED")

    def test_restart_resumes_from_disk(self):
        self.controller._status(self.run, "PLANNED")
        restarted = self.new_controller()
        self.assertIsNone(restarted._last_status)
        self.assertEqual(restarted._current_state(self.run), "PLANNED")
        restarted._status(self.run, "PLATFORM_READY")
        self.assertEqual(
            self.new_controller()._current_state(self.run), "PLATFORM_READY"
        )
