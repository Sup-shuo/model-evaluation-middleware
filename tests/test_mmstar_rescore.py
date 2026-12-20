import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from model_evaluation.adapters.binding.evalscope.impl import build_task
from model_evaluation.adapters.evaluator.evalscope.impl import normalize
from model_evaluation.core.results import publish_result

SOURCE = Path(__file__).resolve().parents[1]
EXAMPLE = next((SOURCE / "examples" / "result_example").glob("*/terminal.json")).parent
SCRIPT = SOURCE / "scripts" / "rescore_mmstar.py"


def _read(path):
    return json.loads(path.read_text())


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


class MMStarRescoreTests(unittest.TestCase):
    def test_dual_relative_error_boundary(self):
        from scripts.rescore_mmstar import (
            ResultProductError,
            compare_full_reports,
            full_subset_counts,
        )

        def report(score):
            return {
                "conditions": {
                    "version": 3,
                    "alignment": {"task": "mmstar"},
                    "platform": {"hardware": "test"},
                    "artifact": {"revision": "pinned"},
                    "unknown": [],
                },
                "comparison_key": {
                    "release": "model",
                    "dataset_revision": "rev",
                    "protocol": {"version": 3},
                },
                "run_mode": "full",
                "sample_count": 1500,
                "requests_match": True,
                "configured_quality_passed": True,
                "quality_gate": {"passed": True},
                "unified_rescore": {
                    "quality_passed": True,
                    "subsets": dict.fromkeys(full_subset_counts(), 0.4),
                },
                "evalscope_native": {
                    "subsets": dict.fromkeys(full_subset_counts(), score)
                },
            }

        self.assertTrue(compare_full_reports(report(0.42), report(0.4))["passed"])
        self.assertFalse(compare_full_reports(report(0.424), report(0.4))["passed"])
        for change in (
            {"unknown": ["weights"]},
            {"artifact": {"revision": "other"}},
            {"alignment": {"task": "other"}},
        ):
            candidate = report(0.4)
            candidate["conditions"].update(change)
            decision = compare_full_reports(candidate, report(0.4))
            self.assertTrue(decision["within_tolerance"])
            self.assertFalse(decision["comparable"])
            self.assertFalse(decision["passed"])
        legacy = report(0.4)
        del legacy["conditions"]
        self.assertFalse(compare_full_reports(legacy, report(0.4))["passed"])
        for key in ("configured_quality_passed", "quality_gate"):
            incomplete = report(0.4)
            del incomplete[key]
            self.assertFalse(compare_full_reports(incomplete, report(0.4))["passed"])
        diagnostic = report(0.4)
        diagnostic["conditions"]["alignment"]["Evaluation protocol"] = {
            "purpose": "diagnostic"
        }
        self.assertFalse(compare_full_reports(diagnostic, diagnostic)["passed"])
        short = report(0.4)
        short["evalscope_native"]["subsets"].popitem()
        with self.assertRaisesRegex(ResultProductError, "official MMStar subsets"):
            compare_full_reports(short, short)
        rejected = dict(report(0.4), quality_gate={"passed": False})
        self.assertFalse(compare_full_reports(rejected, report(0.4))["passed"])
        overridden = {
            **report(0.4),
            "configured_quality_passed": False,
            "quality_gate": {"passed": True},
        }
        self.assertFalse(compare_full_reports(overridden, report(0.4))["passed"])
        with self.assertRaisesRegex(ResultProductError, "request audits"):
            compare_full_reports({**report(0.4), "requests_match": False}, report(0.4))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def product(
        self,
        *,
        legacy=False,
        thresholds=None,
        mode="managed",
        limited=False,
        content="Guessing A",
        generations=(("max_tokens", 16),),
    ):
        count = len(generations)
        benchmark = {
            "schema_version": "1.0",
            "id": "mmstar",
            "dataset": {"provider": "virtual", "revision": "evalscope-MMStar-val"},
            "metadata": {"input_modality": "image_text"},
            "metrics": ["accuracy"],
            "protocol": {
                "task": "mm_star",
                "split": "val",
                "fewshot": 0,
                "evalscope_result_validation": {
                    "require_images": True,
                    "subset_counts": {"math": 2 if limited else count},
                },
            },
        }
        config = _read(EXAMPLE / "config" / "run_config.json")
        scope = (
            {"run_mode": "limited", "sample_limit": 1}
            if limited
            else {
                "run_mode": "full",
                "sample_limit": None,
            }
        )
        config.update(benchmark=benchmark, **scope)
        config["backend"].update(
            backend={"adapter": "vllm"},
            management={"mode": mode},
            parameters={"max_model_len": 32768},
        )
        evaluation = config["evaluator"]
        evaluation.update(
            framework={"adapter": "evalscope"},
            binding={"adapter": "evalscope"},
            parameters={
                "mmstar_answer_protocol": "direct",
                "max_tokens": 16,
                "metric_maps": {"mmstar": {"mean_acc": "accuracy"}},
            },
        )
        evaluation["parameters"].update(thresholds or {})
        if limited:
            evaluation["parameters"]["limit"] = 1
        root = self.base / config["run_id"]
        _write(root / "config/run_config.json", config)
        runtime = _read(EXAMPLE / "config/runtime_versions.json")
        runtime["evaluator"].update(
            adapter="evalscope", facts={"framework_version": "1.10.0"}
        )
        runtime["backend"].update(adapter="vllm", management=mode)
        _write(root / "config/runtime_versions.json", runtime)
        terminal = _read(EXAMPLE / "terminal.json")
        terminal.update(scope)
        _write(root / "terminal.json", terminal)
        raw = self.base / "framework_output"
        _write(
            raw / "reports/model/mm_star.json",
            {
                "dataset_name": "mm_star",
                "metrics": [
                    {
                        "name": "mean_acc",
                        "num": count,
                        "score": 1.0,
                        "categories": [
                            {
                                "name": ["default"],
                                "num": count,
                                "subsets": [
                                    {
                                        "name": "math",
                                        "num": count,
                                        "score": 1.0,
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
        )
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": "data:image/png;base64,AA"}],
            }
        ]
        predictions, reviews = [], []
        for index, (reason, tokens) in enumerate(generations, start=1001):
            identity = {"category": "math", "index": index}
            predictions.append(
                {
                    "messages": messages,
                    "metadata": identity,
                    "model_output": {
                        "choices": [
                            {
                                "stop_reason": reason,
                                "message": {"content": content},
                            }
                        ],
                        "usage": {"input_tokens": 1200, "output_tokens": tokens},
                    },
                }
            )
            reviews.append(
                {
                    "messages": messages,
                    "target": "A",
                    "sample_score": {
                        "sample_metadata": identity,
                        "score": {"value": {"acc": 1.0}},
                    },
                }
            )
        for kind, rows in (("predictions", predictions), ("reviews", reviews)):
            path = raw / kind / "model/mm_star_math.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        task = build_task(
            {
                "benchmark": benchmark,
                "evaluation": evaluation,
                "dataset_artifact": {"materialization": {"kind": "virtual"}},
            },
            {},
        )
        result = normalize(
            {
                "raw_result_root": raw,
                "task": task,
                "service": {
                    "ownership": mode,
                    "context_length": 32768,
                    "metadata": {
                        "capability_evidence": {"context_length": "observed_models"}
                    },
                },
                "run_metadata": {
                    "run_id": config["run_id"],
                    "benchmark": "mmstar",
                    "model": "example-model",
                },
            },
            {},
        )
        if legacy:
            del result["metadata"]["parse_audit"]
            for key in (
                "max_input_tokens",
                "service_context_length",
                "service_context_length_evidence",
            ):
                del result["metadata"]["mmstar_answer_protocol"][key]
            log = root / "logs/backend.log"
            log.parent.mkdir(exist_ok=True)
            log.write_text("INFO 12:00:00 [model.py:1970] Using max model len 32768\n")
        publish_result(root, raw, result)
        return root

    def invoke(self, root, *args):
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), str(root), *args],
            cwd=self.base,
            capture_output=True,
            text=True,
        )

    def test_reads_only_public_product_preserves_distinct_scores_and_does_not_write(
        self,
    ):
        root = self.product()
        before = {
            path.relative_to(root): path.read_bytes()
            for path in root.rglob("*")
            if path.is_file()
        }
        self.assertFalse((root / ".run").exists())
        completed = self.invoke(root)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertEqual(
            report["canonical"], {"accuracy": 0.0, "subsets": {"math": 0.0}}
        )
        self.assertEqual(
            report["evalscope_native"], {"mean_acc": 1.0, "subsets": {"math": 1.0}}
        )
        self.assertEqual(report["sample_count"], 1)
        self.assertFalse(report["unified_rescore"]["quality_passed"])
        self.assertTrue(report["published_scores_match"])
        self.assertTrue(report["prediction_review_identities_match"])
        self.assertEqual(report["evidence"]["raw_report"], "raw/framework_result.json")
        self.assertEqual(
            report["evidence"]["predictions"], ["samples/mm_star_math.jsonl"]
        )
        self.assertEqual(
            report["evidence"]["reviews"], ["samples/mm_star_math-2.jsonl"]
        )
        self.assertEqual(
            report["answer_statistics"]["service_context_length_evidence"],
            "observed_models",
        )
        self.assertEqual(
            before,
            {
                path.relative_to(root): path.read_bytes()
                for path in root.rglob("*")
                if path.is_file()
            },
        )

    def test_rescore_checks_published_audit_and_can_override_reporting_limits(self):
        root = self.product(thresholds={"min_parseable_rate": 0.5})
        result = _read(root / "result.json")
        report = json.loads(self.invoke(root).stdout)
        self.assertFalse(report["quality_gate"]["passed"])
        self.assertEqual(report["quality_gate"], result["metadata"]["quality_gate"])
        self.assertEqual(report["parse_audit"], result["metadata"]["parse_audit"])
        changed = self.invoke(root, "--min-parseable-rate", "0")
        self.assertTrue(json.loads(changed.stdout)["quality_gate"]["passed"])
        self.assertFalse(json.loads(changed.stdout)["configured_quality_passed"])
        self.assertEqual(_read(root / "result.json"), result)
        self.assertNotEqual(
            self.invoke(root, "--max-budget-exhausted-rate", "1.1").returncode, 0
        )
        result["metadata"]["parse_audit"]["empty_output_count"] = 1
        _write(root / "result.json", result)
        self.assertIn("parse_audit", self.invoke(root).stderr)

    def test_v3_reporting_override_does_not_replace_the_bound_gate(self):
        from scripts.rescore_mmstar import quality_gate

        stats = {
            "protocol": {"version": 3},
            "total": 100,
            "answered": 95,
            "max_tokens": 1,
        }
        self.assertTrue(quality_gate(stats, {})["passed"])
        stricter = quality_gate(
            stats, {}, reporting_overrides={"min_parseable_rate": 0.96}
        )
        self.assertFalse(stricter["passed"])
        self.assertEqual(
            stricter["checks"]["max_budget_exhausted_rate"]["threshold"], 0.01
        )

    def test_formal_v3_gate_rechecks_sample_evidence(self):
        from model_evaluation.adapters.evaluator.evalscope import archived_mmstar
        from model_evaluation.core.errors import ResultProductError
        from model_evaluation.results import load_run

        root = self.product(
            thresholds={"mmstar_standard": "native"},
            generations=(("stop", 1),),
            content="A",
        )
        policy = {"require_images": True, "subset_counts": {"math": 1}}
        with patch.object(archived_mmstar, "_full_policy", return_value=policy):
            archived_mmstar.validate_full_run(load_run(root))
            for path in (root / "samples").glob("*.jsonl"):
                item = _read(path)
                if "model_output" in item:
                    item["model_output"]["choices"][0]["message"]["content"] = (
                        "Guessing A"
                    )
                    _write(path, item)
            with self.assertRaisesRegex(ResultProductError, "quality gate"):
                archived_mmstar.validate_full_run(load_run(root))

    def test_configured_gate_must_be_present(self):
        root = self.product(thresholds={"min_parseable_rate": 0.5})
        result = _read(root / "result.json")
        del result["metadata"]["quality_gate"]
        _write(root / "result.json", result)
        self.assertIn("quality_gate", self.invoke(root).stderr)

    def test_legacy_context_requires_managed_startup_corroboration(self):
        root = self.product(legacy=True)
        completed = self.invoke(root)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertNotIn("quality_gate", report)
        self.assertEqual(report["parse_audit"]["budget_exhausted_no_answer_count"], 1)
        self.assertEqual(
            report["answer_statistics"]["service_context_length_evidence"],
            "managed_vllm_startup_log",
        )
        self.assertEqual(
            report["evidence"]["context"],
            ["config/run_config.json", "logs/backend.log"],
        )
        (root / "logs/backend.log").write_text(
            "INFO [model.py:1970] Using max model len 65536\n"
        )
        failed = self.invoke(root)
        self.assertEqual(failed.returncode, 1)
        self.assertIn("startup context does not match", failed.stderr)

    def test_generation_statistics_use_validated_usage_and_termination(self):
        root = self.product(
            generations=(("max_tokens", 16), ("stop", 16), ("stop", 5), ("stop", 1))
        )
        completed = self.invoke(root)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            json.loads(completed.stdout)["generation_statistics"],
            {
                "max_tokens_per_sample": 16,
                "output_tokens_total": 38,
                "output_tokens_median": 10.5,
                "budget_stop_count": 1,
                "budget_stop_sample_share": 0.25,
                "budget_stop_output_tokens": 16,
                "budget_stop_output_token_share": 16 / 38,
            },
        )

    def test_generation_statistics_zero_output_has_undefined_token_share(self):
        completed = self.invoke(self.product(generations=(("stop", 0),)))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        stats = json.loads(completed.stdout)["generation_statistics"]
        self.assertEqual(stats["output_tokens_total"], 0)
        self.assertEqual(stats["output_tokens_median"], 0)
        self.assertEqual(stats["budget_stop_sample_share"], 0)
        self.assertIsNone(stats["budget_stop_output_token_share"])

    def test_limited_product_replays_the_bound_limit(self):
        completed = self.invoke(self.product(limited=True))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertEqual(report["run_mode"], "limited")
        self.assertEqual(report["sample_limit"], 1)
        self.assertEqual(report["sample_count"], 1)

    def test_legacy_unmanaged_context_is_not_inferred(self):
        failed = self.invoke(self.product(legacy=True, mode="attached"))
        self.assertEqual(failed.returncode, 1)
        self.assertIn("missing published context length evidence", failed.stderr)

    def test_missing_or_disagreeing_evidence_is_nonzero(self):
        root = self.product()
        report = root / "result.json"
        expected = _read(report)
        for failure, error in (
            (
                "missing_samples",
                "missing published raw report or paired sample artifacts",
            ),
            ("missing_protocol", "missing or inconsistent bound MMStar protocol"),
            (
                "native_score",
                "published canonical or EvalScope native summary score disagrees",
            ),
        ):
            with self.subTest(failure=failure):
                changed = _read(report)
                if failure == "missing_samples":
                    del changed["sample_artifacts"]
                elif failure == "missing_protocol":
                    del changed["metadata"]["mmstar_answer_protocol"]
                else:
                    changed["breakdowns"]["summary"]["native_metrics"]["mean_acc"][
                        "value"
                    ] = 0.0
                _write(report, changed)
                completed = self.invoke(root)
                self.assertEqual(completed.returncode, 1)
                self.assertIn(error, completed.stderr)
                self.assertEqual(completed.stdout, "")
                _write(report, expected)
        review = root / "samples/mm_star_math-2.jsonl"
        row = _read(review)
        row["sample_score"]["sample_metadata"]["index"] += 1
        _write(review, row)
        completed = self.invoke(root)
        self.assertEqual(completed.returncode, 1)
        self.assertIn(
            "prediction/review sample identities do not match", completed.stderr
        )
