from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from model_evaluation.core.errors import ConfigError
from model_evaluation.core.result_relocation import (
    load_result_relocation,
    parse_result_relocation,
)
from model_evaluation.result_migration import migrate_results

try:
    from test_batch_product import MATRIX_ID, PLAN_ID, _executor, _plan, _write_product
except ModuleNotFoundError:
    from tests.test_batch_product import (
        MATRIX_ID,
        PLAN_ID,
        _executor,
        _plan,
        _write_product,
    )

IDENTITY = {
    "platform": "MLU",
    "original_model": "Org/Model",
    "model_directory": "Org%2FModel",
    "variant": "model",
    "model_ref": "Org/Model",
}


class ResultMigrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name).resolve()
        self.root = self.base / "results"
        self.root.mkdir()
        self.run = self.root / "existing-run-id"
        _write_product(self.run)
        self.runtime = patch(
            "model_evaluation.result_migration._host_runtime_root",
            return_value=self.base / "runtime",
        )
        self.identity = patch(
            "model_evaluation.result_migration.run_identity", return_value=IDENTITY
        )
        self.runtime.start()
        self.identity_mock = self.identity.start()

    def tearDown(self):
        self.identity.stop()
        self.runtime.stop()
        self.temporary.cleanup()

    @property
    def target(self):
        return self.root / "MLU" / "Org%2FModel" / self.run.name

    def snapshot(self, root):
        return {
            str(p.relative_to(root)): p.read_bytes()
            for p in root.rglob("*")
            if p.is_file()
        }

    def test_dry_run_and_byte_preserving_idempotent_apply_without_delete(self):
        before = self.snapshot(self.run)
        report = migrate_results(self.root)
        self.assertEqual(report["counts"], {"move": 1})
        self.assertFalse((self.root / "MIGRATION.json").exists())
        with (
            patch("os.unlink", side_effect=AssertionError("migration must not delete")),
            patch("os.rmdir", side_effect=AssertionError("migration must not delete")),
        ):
            migrated = migrate_results(self.root, apply=True)
        self.assertEqual(migrated["counts"], {"complete": 1})
        self.assertFalse(self.run.exists())
        self.assertEqual(before, self.snapshot(self.target))
        self.assertEqual(
            migrate_results(self.root, apply=True)["counts"], {"complete": 1}
        )
        self.assertEqual(
            load_result_relocation(self.root).relocate(
                str(self.run / "result.json"), label="test"
            ),
            self.target / "result.json",
        )
        executor = _executor(self.root)
        executor.result_relocation = load_result_relocation(self.root)
        ok, reason, _ = executor._validate_success_record(
            {"run_dir": str(self.run), "result_path": str(self.run / "result.json")},
            _plan(),
        )
        self.assertTrue(ok, reason)

    def test_recovery_after_rename_before_map_publication(self):
        from model_evaluation import result_migration as module

        original = module._atomic_json
        before = self.snapshot(self.run)

        def interrupt(path, value):
            if path.name == "RELOCATION.json":
                raise RuntimeError("simulated power loss")
            return original(path, value)

        with patch.object(module, "_atomic_json", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "power loss"):
                migrate_results(self.root, apply=True)
        self.assertFalse(self.run.exists())
        self.assertTrue(self.target.is_dir())
        self.assertEqual(migrate_results(self.root)["counts"], {"recover": 1})
        self.assertEqual(
            migrate_results(self.root, apply=True)["counts"], {"complete": 1}
        )
        self.assertEqual(before, self.snapshot(self.target))

    def test_recovery_from_pending_journal_before_rename(self):
        with patch(
            "model_evaluation.result_migration._rename_noreplace",
            side_effect=RuntimeError("interrupted before rename"),
        ):
            with self.assertRaisesRegex(RuntimeError, "before rename"):
                migrate_results(self.root, apply=True)
        self.assertTrue(self.run.is_dir())
        self.assertFalse(self.target.exists())
        self.assertEqual(migrate_results(self.root)["counts"], {"resume": 1})
        self.assertEqual(
            migrate_results(self.root, apply=True)["counts"], {"complete": 1}
        )

    def test_recovery_after_map_before_journal_completion(self):
        from model_evaluation import result_migration as module

        original = module._atomic_json

        def interrupt(path, value):
            if path.name == "MIGRATION.json" and any(
                row["state"] == "complete" for row in value["runs"]
            ):
                raise RuntimeError("interrupted after map")
            return original(path, value)

        with patch.object(module, "_atomic_json", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "after map"):
                migrate_results(self.root, apply=True)
        self.assertEqual(
            load_result_relocation(self.root).relocate(str(self.run), label="test"),
            self.target,
        )
        self.assertEqual(migrate_results(self.root)["counts"], {"recover": 1})
        self.assertEqual(
            migrate_results(self.root, apply=True)["counts"], {"complete": 1}
        )

    def test_atomic_destination_race_never_overwrites_even_empty_directory(self):
        from model_evaluation import result_migration as module

        original = module._rename_noreplace

        def racing_writer(source, target):
            target.mkdir()
            original(source, target)

        with patch.object(module, "_rename_noreplace", side_effect=racing_writer):
            with self.assertRaises(FileExistsError):
                migrate_results(self.root, apply=True)
        self.assertTrue(self.run.is_dir())
        self.assertTrue(self.target.is_dir())
        self.assertEqual(list(self.target.iterdir()), [])
        self.assertEqual(len(migrate_results(self.root)["conflicts"]), 1)

    def test_afs_fallback_only_replaces_own_reservation_and_preserves_bytes(self):
        import errno

        before = self.snapshot(self.run)
        with patch(
            "model_evaluation.result_migration._rename_noreplace",
            side_effect=OSError(errno.EINVAL, "AFS flags unsupported"),
        ):
            self.assertEqual(
                migrate_results(self.root, apply=True)["counts"], {"complete": 1}
            )
        self.assertEqual(before, self.snapshot(self.target))
        entry = json.loads((self.root / "MIGRATION.json").read_text())["runs"][0]
        self.assertEqual(len(entry["reservation"]), 2)
        self.assertNotEqual(entry["reservation"], entry["directory_identity"])

    def test_afs_recorded_reservation_resumes_after_interrupted_rename(self):
        import errno
        import stat

        with (
            patch(
                "model_evaluation.result_migration._rename_noreplace",
                side_effect=OSError(errno.EOPNOTSUPP, "AFS"),
            ),
            patch(
                "model_evaluation.result_migration.os.rename",
                side_effect=RuntimeError("before reserved rename"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "before reserved rename"):
                migrate_results(self.root, apply=True)
        self.assertTrue(self.run.is_dir())
        self.assertEqual(stat.S_IMODE(self.target.stat().st_mode), 0o700)
        self.assertEqual(migrate_results(self.root)["counts"], {"resume": 1})
        self.assertEqual(
            migrate_results(self.root, apply=True)["counts"], {"complete": 1}
        )

    def test_afs_unjournaled_reservation_fails_closed_for_manual_inspection(self):
        import errno

        from model_evaluation import result_migration as module

        original = module._atomic_json

        def interrupt(path, value):
            if path.name == "MIGRATION.json" and value["runs"][0].get("reservation"):
                raise RuntimeError("before reservation journal")
            return original(path, value)

        with (
            patch.object(
                module, "_rename_noreplace", side_effect=OSError(errno.EINVAL, "AFS")
            ),
            patch.object(module, "_atomic_json", side_effect=interrupt),
        ):
            with self.assertRaisesRegex(RuntimeError, "before reservation journal"):
                migrate_results(self.root, apply=True)
        report = migrate_results(self.root)
        self.assertEqual(len(report["conflicts"]), 1)
        self.assertIn("manual inspection", report["conflicts"][0]["reason"])
        self.assertTrue(self.run.is_dir())
        self.assertTrue(self.target.is_dir())

    def test_afs_changed_reservation_is_not_adopted_or_removed(self):
        import errno

        with (
            patch(
                "model_evaluation.result_migration._rename_noreplace",
                side_effect=OSError(errno.EINVAL, "AFS"),
            ),
            patch(
                "model_evaluation.result_migration.os.rename",
                side_effect=RuntimeError("interrupted"),
            ),
        ):
            with self.assertRaises(RuntimeError):
                migrate_results(self.root, apply=True)
        saved = self.target.with_name("displaced-reservation")
        self.target.rename(saved)
        self.target.mkdir()
        self.assertEqual(len(migrate_results(self.root)["conflicts"]), 1)
        self.assertTrue(self.target.is_dir())
        self.assertTrue(saved.is_dir())
        self.assertTrue(self.run.is_dir())

    def test_afs_fallback_does_not_handle_permission_or_existing_target_errors(self):
        import errno

        for error in (errno.EACCES, errno.EEXIST, errno.EXDEV):
            with patch(
                "model_evaluation.result_migration._rename_noreplace",
                side_effect=OSError(error, "must not fallback"),
            ):
                with self.assertRaises(OSError):
                    migrate_results(self.root, apply=True)
            self.assertTrue(self.run.is_dir())
            self.assertFalse(self.target.exists())

    def test_unknown_platform_literal_is_skipped(self):
        self.identity_mock.return_value = {**IDENTITY, "platform": "unknown-platform"}
        self.assertEqual(migrate_results(self.root)["counts"], {"unknown": 1})

    def test_target_conflict_refuses_apply_and_preserves_source(self):
        self.target.mkdir(parents=True)
        report = migrate_results(self.root)
        self.assertEqual(len(report["conflicts"]), 1)
        with self.assertRaises(ConfigError):
            migrate_results(self.root, apply=True)
        self.assertTrue(self.run.is_dir())

    def test_unclean_nonterminal_and_unknown_are_explicit(self):
        terminal = self.run / "terminal.json"
        value = json.loads(terminal.read_text())
        value["cleanup"]["status"] = "unclean"
        terminal.write_text(json.dumps(value))
        self.assertEqual(migrate_results(self.root)["counts"], {"skip": 1})
        terminal.rename(terminal.with_suffix(".saved"))
        self.assertEqual(migrate_results(self.root)["counts"], {"skip": 1})
        _write_product(self.run)
        self.identity_mock.return_value = {
            **IDENTITY,
            "original_model": "unknown:model",
        }
        self.assertEqual(migrate_results(self.root)["counts"], {"unknown": 1})

    def test_journal_cannot_adopt_unrelated_target(self):
        from model_evaluation.result_migration import _atomic_json

        _atomic_json(
            self.root / "MIGRATION.json",
            {
                "schema_version": "1.0",
                "results_root": str(self.root),
                "runs": [
                    {
                        "old_path": str(self.run),
                        "new_path": str(self.target),
                        "directory_identity": [0, 0],
                        "inventory": {"files": 0, "bytes": 0},
                        "state": "pending",
                    }
                ],
            },
        )
        self.assertEqual(len(migrate_results(self.root)["conflicts"]), 1)
        self.assertTrue(self.run.is_dir())

    def test_old_root_alias_and_persisted_batch_keep_working_without_rewrite(self):
        from model_evaluation.core.batch_product import inspect_batch_product

        executor = _executor(self.root)
        batch = self.root / "_batches" / "260101-0800"
        batch.mkdir(parents=True)
        record = {
            "index": 1,
            "plan_id": PLAN_ID,
            "model_id": "model-experiment-id",
            "model_label": "Model Label",
            "model_ref": "Org/Model",
            "benchmark": "bbh",
            "platform": "MLU",
            "deployment": "vllm",
            "evaluation": "lm-eval",
            "status": "success",
            "attempts": 1,
            "run_dir": str(self.run),
            "result_path": str(self.run / "result.json"),
        }
        executor._finalize_batch(
            batch,
            {"matrix_id": MATRIX_ID, "plans": [_plan()]},
            {PLAN_ID: record},
            hard_stop=False,
            keep_going=False,
        )
        old_root = self.base / "old-results"
        (self.root / "RELOCATION.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "mappings": [
                        {"old_root": str(old_root), "new_root": str(self.root)}
                    ],
                }
            )
        )
        before = self.snapshot(batch)
        migrate_results(self.root, apply=True)
        self.assertEqual(before, self.snapshot(batch))
        self.assertEqual(
            inspect_batch_product(
                batch,
                matrix_schemas=executor.app.matrix_schemas,
                run_schemas=executor.app.schemas,
            )["checked_runs"],
            1,
        )
        mapping = load_result_relocation(self.root)
        self.assertEqual(
            mapping.relocate(
                str(old_root / self.run.name / "result.json"), label="test"
            ),
            self.target / "result.json",
        )
        self.assertEqual(mapping.old_roots, (old_root,))

    def test_symlink_artifact_is_skipped_without_following_or_deleting(self):
        (self.run / "raw" / "unsafe").symlink_to(self.base)
        report = migrate_results(self.root)
        self.assertEqual(report["counts"], {"skip": 1})
        self.assertIn("symlink", report["runs"][0]["reason"])

    def test_existing_global_lease_blocks_migration(self):
        from model_evaluation.core.resources import ResourceManager

        with ResourceManager(self.base / "runtime" / "resources").run_lock():
            with self.assertRaisesRegex(Exception, "already claimed"):
                migrate_results(self.root)

    def test_shared_directory_lease_blocks_migration(self):
        import fcntl
        import os

        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                migrate_results(self.root)
        finally:
            os.close(fd)


class ResultRelocationV2Tests(unittest.TestCase):
    def test_root_alias_then_exact_run_prefix_and_other_runs_unchanged(self):
        root = Path("/safe/current-results")
        document = {
            "schema_version": "2.0",
            "mappings": [{"old_root": "/old/results", "new_root": str(root)}],
            "run_mappings": [
                {
                    "old_path": str(root / "run-a"),
                    "new_path": str(root / "MLU" / "Org%2FM" / "run-a"),
                }
            ],
        }
        mapping = parse_result_relocation(root, document)
        self.assertEqual(
            mapping.relocate("/old/results/run-a/result.json", label="test"),
            root / "MLU" / "Org%2FM" / "run-a" / "result.json",
        )
        self.assertEqual(
            mapping.relocate("/old/results/run-ab/result.json", label="test"),
            root / "run-ab" / "result.json",
        )
        self.assertEqual(
            mapping.relocate("/external/results/run-a", label="test"),
            Path("/external/results/run-a"),
        )

    def test_external_overlap_chains_reserved_and_traversal_rejected(self):
        root = Path("/safe/current-results")
        good = {"old_path": str(root / "a"), "new_path": str(root / "MLU" / "M" / "a")}
        cases = [
            [{**good, "new_path": "/external/MLU/M/a"}],
            [good, good],
            [
                good,
                {
                    "old_path": str(root / "MLU"),
                    "new_path": str(root / "X" / "Y" / "MLU"),
                },
            ],
            [{**good, "new_path": str(root / "Summary" / "M" / "a")}],
            [{**good, "old_path": str(root) + "/../a"}],
            [{**good, "new_path": str(root / "MLU" / "M" / "b")}],
        ]
        for rows in cases:
            with self.subTest(rows=rows):
                with self.assertRaises(ConfigError):
                    parse_result_relocation(
                        root,
                        {"schema_version": "2.0", "mappings": [], "run_mappings": rows},
                    )


if __name__ == "__main__":
    unittest.main()
