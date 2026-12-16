import errno
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from model_evaluation.adapters.backend.vllm import impl
from model_evaluation.sdk.runtime import AdapterError


class VllmStorageInputTests(unittest.TestCase):
    def setUp(self):
        self.location = {"local_path": str(Path.cwd())}
        self.inputs = {
            "deployment": {
                "management": {"mode": "managed"},
                "model_location": self.location,
            }
        }

    def test_disconnected_mount_reports_path_and_errno(self):
        root = Path.cwd()
        original_stat = Path.stat

        def disconnected(path, *args, **kwargs):
            if path == mount:
                raise OSError(errno.ENOTCONN, os.strerror(errno.ENOTCONN), str(path))
            return original_stat(path, *args, **kwargs)

        for field in ("local_path", "tokenizer_path"):
            mount = root / field
            self.location.update({"local_path": str(root), field: str(mount)})
            with (
                self.subTest(field=field),
                patch.object(Path, "stat", disconnected),
                self.assertRaises(AdapterError) as caught,
            ):
                impl.OPERATIONS["requirements"](self.inputs, {})
            self.assertEqual(caught.exception.code, "DEPENDENCY_MISSING")
            self.assertEqual(caught.exception.details["errno"], errno.ENOTCONN)
            self.assertIn(str(mount), str(caught.exception))
            self.assertIn(os.strerror(errno.ENOTCONN), str(caught.exception))

    def test_missing_or_non_directory_model_keeps_missing_directory_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"
            self.location["local_path"] = str(path)
            for existing in (False, True):
                if existing:
                    path.touch()
                with self.assertRaisesRegex(
                    AdapterError, "model directory not found"
                ) as caught:
                    impl.requirements(self.inputs, {})
                self.assertEqual(caught.exception.code, "DEPENDENCY_MISSING")

    def test_unrelated_os_errors_propagate(self):
        error = OSError(errno.EIO, os.strerror(errno.EIO))
        with patch.object(Path, "stat", side_effect=error), self.assertRaises(OSError):
            impl.requirements(self.inputs, {})
