from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_evaluation.core.errors import ConfigError
from model_evaluation.core.result_layout import (
    iter_run_dirs,
    layout_identity,
    load_model_catalog,
    run_identity,
    safe_component,
)
from model_evaluation.core.results import allocate_run_dir


def model(model_id="native", ref="org/Native"):
    return {"id": model_id, "source": {"ref": ref}, "metadata": {}}


def config(spec=None):
    return {
        "model": spec or model(),
        "system": {"metadata": {"result_platform": "mlu"}},
        "selection": {"model": (spec or model())["id"], "platform": "mlu-config"},
    }


def plan(spec=None):
    saved = config(spec)
    return {
        "run_spec": saved["selection"],
        "resolved": {"specs": {"model": saved["model"], "platform": saved["system"]}},
    }


class ResultLayoutTests(unittest.TestCase):
    def test_native_and_plan_share_exact_original_identity(self):
        identity = layout_identity(config())
        self.assertEqual(identity, layout_identity(plan()))
        self.assertEqual(
            identity,
            {
                "platform": "mlu",
                "original_model": "org/Native",
                "model_directory": "org--Native",
                "variant": "native",
                "model_ref": "org/Native",
            },
        )

    def test_conversion_chain_and_legacy_catalog_enrichment(self):
        native = model()
        derived = model("derived", "org/Native-derived")
        derived["metadata"]["derived_from"] = {"id": "native", "ref": "org/Native"}
        text = model("text", "org/Native-text")
        text["metadata"]["derived_from"] = {
            "id": "derived",
            "ref": "org/Native-derived",
        }
        catalog = [native, derived, text]
        legacy = copy.deepcopy(text)
        legacy["metadata"] = {}
        identity = layout_identity(config(legacy), model_catalog=catalog)
        self.assertEqual(identity["original_model"], "org/Native")
        self.assertEqual(identity["model_ref"], "org/Native-text")
        self.assertEqual(identity["variant"], "text")

    def test_saved_ref_and_parent_win_over_new_catalog(self):
        saved = model("reused", "org/Saved")
        self.assertEqual(
            layout_identity(config(saved), model_catalog=[model("reused", "org/New")])[
                "original_model"
            ],
            "org/Saved",
        )
        saved["metadata"]["derived_from"] = {"ref": "org/Explicit"}
        candidate = copy.deepcopy(saved)
        candidate["metadata"]["derived_from"] = {"ref": "org/Changed"}
        self.assertEqual(
            layout_identity(config(saved), model_catalog=[candidate])["original_model"],
            "org/Explicit",
        )

    def test_cycles_and_ambiguity_fail_explicitly(self):
        left, right = model("a", "org/a"), model("b", "org/b")
        left["metadata"]["derived_from"] = {"id": "b", "ref": "org/b"}
        right["metadata"]["derived_from"] = {"id": "a", "ref": "org/a"}
        with self.assertRaises(ConfigError):
            layout_identity(config(left), model_catalog=[left, right])
        duplicate = model("native", "org/Native")
        duplicate["metadata"] = {"derived_from": {"ref": "org/Other"}}
        with self.assertRaises(ConfigError):
            layout_identity(config(), model_catalog=[model(), duplicate])

    def test_explicit_catalog_id_disambiguates_shared_ref(self):
        native = model("native", "org/Shared")
        alias = model("alias", "org/Shared")
        alias["metadata"]["derived_from"] = {"ref": "org/Parent"}
        catalog = [alias, native]
        self.assertEqual(
            layout_identity(config(native), model_catalog=catalog)["original_model"],
            "org/Shared",
        )
        self.assertEqual(
            layout_identity(config(alias), model_catalog=catalog)["original_model"],
            "org/Parent",
        )

    def test_long_identity_is_not_truncated_or_merged(self):
        first = "org/" + "a" * 120 + "1"
        second = first[:-1] + "2"
        self.assertNotEqual(safe_component(first), safe_component(second))
        self.assertEqual(unquote(safe_component(first).replace("--", "/")), first)
        with self.assertRaises(ConfigError):
            safe_component("x" * 256)

    def test_reversible_components_are_confined_and_collision_free(self):
        originals = [
            "../outside",
            "/absolute",
            "org/Model",
            "org%2FModel",
            "org--Model",
            "a-/b",
            "a/-b",
            "a---b",
            "a//b",
            ".",
            "..",
            ".hidden",
            "Summary",
            "测试/模型",
            "\x00",
        ]
        encoded = [safe_component(value) for value in originals]
        self.assertEqual(len(set(encoded)), len(originals))
        for original, component in zip(originals, encoded):
            self.assertEqual(unquote(component.replace("--", "/")), original)
            self.assertEqual(Path(component).name, component)
            self.assertNotIn(component, {".", ".."})
            self.assertFalse(component.startswith("."))
        with self.assertRaises(ConfigError):
            safe_component("")

    def test_unknown_has_model_specific_namespace_without_suffix_guessing(self):
        transformed = model("converted", "org/Model-derived")
        transformed["metadata"]["transformation"] = {"kind": "dequantize"}
        self.assertEqual(
            layout_identity(config(transformed))["original_model"],
            "unknown:org/Model-derived",
        )
        native_looking = model("native-derived", "org/Real-derived")
        self.assertEqual(
            layout_identity(config(native_looking))["original_model"],
            "org/Real-derived",
        )
        self.assertNotEqual(
            layout_identity(config({"id": "a"}))["model_directory"],
            layout_identity(config({"id": "b"}))["model_directory"],
        )

    def test_saved_config_plan_catalog_are_offline_only(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            catalog_root = root / "config/models"
            catalog_root.mkdir(parents=True)
            derived = model("derived", "org/Derived")
            derived["metadata"]["derived_from"] = {"ref": "org/Native"}
            (catalog_root / "derived.json").write_text(json.dumps(derived))
            run = root / "results/legacy/config"
            run.mkdir(parents=True)
            saved = config(model("derived", "org/Derived"))
            (run / "run_config.json").write_text(json.dumps(saved))
            self.assertEqual(len(load_model_catalog(root)), 1)
            self.assertEqual(run_identity(run.parent)["original_model"], "org/Native")
            # A mismatched saved plan must not donate its ancestry.
            saved["model"] = model("saved", "org/Saved")
            (run / "run_config.json").write_text(json.dumps(saved))
            (run / "execution_plan.json").write_text(json.dumps(plan(derived)))
            self.assertEqual(run_identity(run.parent)["original_model"], "org/Saved")

    def test_discovery_flat_grouped_incomplete_and_skip_internal_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            expected = [
                root / "old",
                root / "mlu/org--Native/new",
                root / "a100/model/incomplete",
            ]
            for run in expected:
                (run / "config").mkdir(parents=True)
                (run / "config/run_config.json").write_text("{}")
                (run / ".run/framework").mkdir(parents=True)
                (run / ".run/framework/result.json").write_text("{}")
            for skipped in ["Summary", "batches", "_batches", ".run"]:
                (root / skipped).mkdir()
                (root / skipped / "terminal.json").write_text("{}")
            (root / "linked").symlink_to(expected[0], target_is_directory=True)
            self.assertEqual(set(iter_run_dirs(root)), set(expected))
            self.assertEqual(list(iter_run_dirs(root / "linked")), [])

    def test_allocator_preserves_global_run_names_and_confines_model(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            (root / "same").mkdir()
            with (
                patch("model_evaluation.core.results.run_id_base", return_value="same"),
                patch(
                    "model_evaluation.core.results.load_model_catalog", return_value=[]
                ),
            ):
                first = allocate_run_dir(root, plan())
                second = allocate_run_dir(root, plan(model("other", "else/Model")))
                traversal = allocate_run_dir(root, plan(model("bad", "../../outside")))
            self.assertEqual(
                first.relative_to(root).parts, ("mlu", "org--Native", "same-2")
            )
            self.assertEqual(second.name, "same-3")
            self.assertEqual(traversal.name, "same-4")
            self.assertEqual(len(traversal.relative_to(root).parts), 3)

    def test_explicit_catalog_avoids_repeated_project_scan(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            (run / "config").mkdir()
            (run / "config/run_config.json").write_text(json.dumps(config()))
            with patch(
                "model_evaluation.core.result_layout.load_model_catalog",
                side_effect=AssertionError("catalog must be reused"),
            ):
                self.assertEqual(
                    run_identity(run, model_catalog=[])["original_model"], "org/Native"
                )

    def test_platform_uses_explicit_metadata_then_device_then_selection(self):
        saved = config()
        saved["system"]["device"] = {"adapter": "mlu"}
        saved["system"]["metadata"] = {}
        self.assertEqual(layout_identity(saved)["platform"], "mlu")
        saved["system"]["metadata"]["result_platform"] = "a100"
        self.assertEqual(layout_identity(saved)["platform"], "a100")
        saved["system"] = {}
        self.assertEqual(layout_identity(saved)["platform"], "mlu-config")

    def test_saved_run_id_platform_is_verified_and_metadata_wins(self):
        saved = config()
        saved["system"] = {"device": {"adapter": "nvidia"}}
        saved["backend"] = {"backend": {"adapter": "vllm"}}
        saved["selection"]["benchmark"] = "bbh"
        saved["run_id"] = "a100_model_vllm_bbh_260814-1214-2"
        self.assertEqual(layout_identity(saved)["platform"], "a100")
        saved["system"]["metadata"] = {"result_platform": "mlu"}
        self.assertEqual(layout_identity(saved)["platform"], "mlu")

    def test_saved_run_id_rejects_false_context_format_and_filename_hints(self):
        saved = config()
        saved["system"] = {"device": {"adapter": "nvidia"}}
        saved["backend"] = {"backend": {"adapter": "vllm"}}
        saved["selection"]["benchmark"] = "bbh"
        invalid = [
            "a100_model_sglang_bbh_260814-1214",
            "a100_model_vllm_other_260814-1214",
            "a100_model_vllm_bbh_261332-1214",
            "a100_extra_model_vllm_bbh_260814-1214",
            "a100_model_vllm_bbh_260814-1214-1",
            "opaque-run",
        ]
        for run_id in invalid:
            with self.subTest(run_id=run_id):
                saved["run_id"] = run_id
                self.assertEqual(layout_identity(saved)["platform"], "nvidia")
        with tempfile.TemporaryDirectory() as td:
            misleading = Path(td) / "a100_model_vllm_bbh_260814-1214" / "config"
            misleading.mkdir(parents=True)
            (misleading / "run_config.json").write_text(json.dumps(saved))
            self.assertEqual(
                run_identity(misleading.parent, model_catalog=[])["platform"], "nvidia"
            )

    def test_external_project_catalog_controls_allocation(self):
        with tempfile.TemporaryDirectory() as td:
            project = Path(td).resolve()
            catalog = project / "config/models"
            catalog.mkdir(parents=True)
            derived = model("derived", "org/Intermediate")
            derived["metadata"]["derived_from"] = {"ref": "org/Native"}
            (catalog / "derived.json").write_text(json.dumps(derived))
            leaf = model("text", "org/Text")
            leaf["metadata"]["derived_from"] = {
                "id": "derived",
                "ref": "org/Intermediate",
            }
            with patch("model_evaluation.core.results.run_id_base", return_value="run"):
                result = allocate_run_dir(
                    project / "results", plan(leaf), project_root=project
                )
            self.assertEqual(
                result.relative_to(project / "results").parts,
                ("mlu", "org--Native", "run"),
            )

    def test_allocator_rejects_symlink_group(self):
        with (
            tempfile.TemporaryDirectory() as td,
            tempfile.TemporaryDirectory() as outside,
        ):
            root = Path(td)
            (root / "mlu").symlink_to(outside, target_is_directory=True)
            with patch(
                "model_evaluation.core.results.load_model_catalog", return_value=[]
            ):
                with self.assertRaises(ConfigError):
                    allocate_run_dir(root, plan())


if __name__ == "__main__":
    unittest.main()
