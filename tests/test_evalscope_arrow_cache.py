import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from model_evaluation.adapters.evaluator.evalscope import arrow_cache, impl, preflight

try:
    import pyarrow as pa
except ImportError:
    pa = None


class ArrowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "data.arrow"
        environment = patch.dict(os.environ, {"HF_HOME": temp.name}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def error(self, code):
        with self.assertRaises(arrow_cache.ArrowCacheError) as caught:
            arrow_cache.check_arrow_file(self.path)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(caught.exception.details["path"], str(self.path))

    def test_storage_errors_are_distinct(self):
        self.error("ARROW_UNREADABLE")
        self.path.symlink_to("missing.arrow")
        self.error("ARROW_BROKEN_LINK")
        self.path.unlink()
        self.path.touch()
        self.error("ARROW_ZERO_BYTES")
        with patch.object(Path, "open", side_effect=PermissionError):
            self.error("ARROW_UNREADABLE")

    def test_invalid_headers_without_dependency(self):
        with patch.dict(sys.modules, {"pyarrow": None}):
            for invalid in (
                b"not a dataset",
                b"ARROW1",
                b"FEA1badFEA1",
                b"\xff" * 4 + b"\x10\0\0\0" + b"\0" * 16,
            ):
                self.path.write_bytes(invalid)
                self.error("ARROW_INVALID_IPC")

    def test_task_scoping_cache_miss_and_nested_links(self):
        root = self.root / "datasets"
        root.mkdir()
        (root / "unrelated.arrow").touch()
        payload = {"task_id": "sample_task"}
        self.assertEqual(arrow_cache.check_dataset_cache(payload)["files_checked"], 0)
        shard = root / "org___SampleTask" / "default" / "data.arrow"
        shard.parent.mkdir(parents=True)
        shard.symlink_to("missing")
        with self.assertRaises(arrow_cache.ArrowCacheError) as caught:
            arrow_cache.check_dataset_cache(payload)
        self.assertEqual(caught.exception.code, "ARROW_BROKEN_LINK")

    def test_shared_cache_prunes_unrelated_datasets_and_checks_current_shards(self):
        cache = self.root / "shared"
        unrelated = cache / "sample-other"
        unrelated.mkdir(parents=True)
        (unrelated / "broken.arrow").touch()
        local = self.root / "DatasetName"
        local.mkdir()
        args = {"cache_dir": str(cache), "dataset_path": str(local)}
        plan = impl.plan_preflight(
            {
                "evaluation": {},
                "task": {
                    "task_id": "sample",
                    "benchmark_id": "benchmark",
                    "metadata": {"evalscope_dataset_args": args},
                },
            },
            {},
        )
        payload = json.loads(plan["process"]["argv"][-1])
        with patch.object(os, "scandir", wraps=os.scandir) as scan:
            self.assertEqual(
                arrow_cache.check_dataset_cache(payload)["files_checked"], 0
            )
            self.assertNotIn(
                unrelated, [Path(call.args[0]) for call in scan.call_args_list]
            )
        for folder in (
            cache / "sample",
            cache / "org___DatasetName",
            cache / "hub" / "datasets--org--benchmark",
            local,
        ):
            with self.subTest(folder=folder):
                folder.mkdir(parents=True, exist_ok=True)
                shard = folder / "test.arrow"
                shard.touch()
                with self.assertRaises(arrow_cache.ArrowCacheError) as caught:
                    arrow_cache.check_dataset_cache(payload)
                self.assertEqual(caught.exception.code, "ARROW_ZERO_BYTES")
                self.assertEqual(caught.exception.details["path"], str(shard))
                shard.unlink()

    def test_doctor_uses_benchmark_cache_without_a_bound_task(self):
        args = {"cache_dir": str(self.root)}
        plan = impl.plan_preflight(
            {"evaluation": {}},
            {
                "doctor": True,
                "benchmark": {
                    "protocol": {"task": "example", "evalscope_dataset_args": args}
                },
            },
        )
        payload = json.loads(plan["process"]["argv"][-1])
        self.assertEqual(payload["task_id"], "example")
        self.path.touch()
        with self.assertRaises(arrow_cache.ArrowCacheError) as caught:
            arrow_cache.check_dataset_cache(payload)
        self.assertEqual(caught.exception.code, "ARROW_ZERO_BYTES")

    def test_evaluator_plan_and_structured_failure(self):
        self.path.touch()
        plan = impl.plan_preflight(
            {
                "evaluation": {"parameters": {"executable": sys.executable}},
                "task": {
                    "task_id": "sample",
                    "metadata": {
                        "evalscope_dataset_args": {"dataset_path": str(self.root)}
                    },
                },
            },
            {},
        )
        argv = plan["process"]["argv"]
        output = io.StringIO()
        with (
            patch.dict(
                sys.modules, {"evalscope": SimpleNamespace(__version__="example")}
            ),
            patch.object(sys, "argv", argv[1:]),
            redirect_stdout(output),
            self.assertRaises(SystemExit),
        ):
            preflight.main()
        error = json.loads(output.getvalue())["error"]
        self.assertEqual(error["code"], "ARROW_ZERO_BYTES")
        self.assertEqual(error["details"]["path"], str(self.path))

    @unittest.skipUnless(pa, "optional pyarrow dependency")
    def test_real_file_and_stream_probe_with_and_without_pyarrow(self):
        table = pa.table({"label": ["left", "right"]})
        link = self.root / "alternate.arrow"
        link.symlink_to(self.path)
        for writer in (pa.ipc.new_file, pa.ipc.new_stream):
            with writer(str(self.path), table.schema) as stream:
                stream.write_table(table)
            with patch.object(os.path, "samefile", side_effect=AssertionError):
                facts = arrow_cache.check_arrow_file(link)
            self.assertTrue(facts["symlink"])
            self.assertEqual(facts["rows"], 2)
            with patch.dict(sys.modules, {"pyarrow": None}):
                self.assertIsNone(arrow_cache.check_arrow_file(link)["rows"])
        data = self.path.read_bytes()
        self.path.write_bytes(data[:-12])
        self.error("ARROW_INVALID_IPC")

    @unittest.skipUnless(pa, "optional pyarrow dependency")
    def test_feather_and_empty_schema_or_dataset(self):
        from pyarrow.feather import write_feather

        for version in (1, 2):
            write_feather(pa.table({"x": [1]}), str(self.path), version=version)
            self.assertEqual(arrow_cache.check_arrow_file(self.path)["rows"], 1)
        for schema, expected in (
            (pa.schema([]), "ARROW_EMPTY_SCHEMA"),
            (pa.schema([("x", pa.int32())]), "ARROW_EMPTY_DATASET"),
        ):
            with pa.ipc.new_stream(str(self.path), schema):
                pass
            self.error(expected)
