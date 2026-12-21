"""Archive and comparison checks for MMStar request concurrency."""

import json
import unittest
from unittest.mock import patch

from model_evaluation.adapters.evaluator.evalscope import archived_mmstar
from model_evaluation.core.errors import ResultProductError
from model_evaluation.results import load_run
from model_evaluation.summary_conditions import comparison_blockers
from model_evaluation.summary_schema import formal_reason, validate_candidate
from scripts.rescore_mmstar import compare_full_reports, rescore
from tests import test_mmstar_rescore as offline
from tests import test_recommended_sampling_archive as recommended
from tests.test_result_summary import candidate


class ExecutionAuditTests(unittest.TestCase):
    def setUp(self):
        fixture = offline.MMStarRescoreTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.root = fixture.product(
            thresholds=dict(
                mmstar_standard="unified",
                thinking_mode="disabled",
                max_tokens=16384,
                execution_mode="standard",
                eval_batch_size=3,
            ),
            content="A",
            generations=(("stop", 1),) * 4,
        )
        self.config = self.root / "config/run_config.json"
        self.result = self.root / "result.json"
        self.log = self.root / "logs/evaluation.log"
        self.log.parent.mkdir(exist_ok=True)
        self.generation = dict(
            temperature=0.0, top_p=1.0, top_k=1, seed=42, max_tokens=16384
        )
        self.record()
        self.write_log()

    def record(self, **overrides):
        result = offline._read(self.result)
        result["metadata"]["comparison_execution"] = {
            "generation": self.generation,
            "service_context_length": 32768,
            "evaluator": {
                "execution_mode": "standard",
                "eval_batch_size": 3,
                "requested_eval_batch_size": 3,
                "recommended_concurrency": 8,
                **overrides,
            },
        }
        offline._write(self.result, result)

    def write_log(self, peak=2, **overrides):
        wire = dict(self.generation, enable_thinking=False)
        report = {
            "http_attempts": 4,
            "unreadable": 0,
            "peak_client_inflight": peak,
            "profiles": [{"parameters": wire, "attempts": 4}],
            **overrides,
        }
        self.log.write_text("MMSTAR_REQUEST_AUDIT " + json.dumps(report) + "\n")

    def validate(self):
        policy = {"require_images": True, "subset_counts": {"math": 4}}
        with patch.object(archived_mmstar, "_full_policy", return_value=policy):
            archived_mmstar.validate_full_run(load_run(self.root))

    def test_rate_uses_only_evaluator_time_and_verified_overlap(self):
        with patch(
            "model_evaluation.results.RunProduct.performance",
            return_value={"evaluation_duration_seconds": 10},
        ):
            stats = rescore(self.root)["execution_statistics"]
            self.assertEqual(stats["samples_per_hour"], 1440)
            self.assertEqual(stats["peak_client_inflight"], 2)
            self.assertEqual(stats["eval_batch_size"], 3)
            self.write_log(4)
            stats = rescore(self.root)["execution_statistics"]
            self.assertIsNone(stats["peak_client_inflight"])
            self.assertIsNone(stats["samples_per_hour"])

    def test_peak_is_bounded_by_workers_and_observed_samples(self):
        for peak in (1, 2, 3):
            self.write_log(peak)
            self.validate()
            self.assertTrue(rescore(self.root)["requests_match"])
        for peak in (0, -1, True, 2.0, None, 4):
            with self.subTest(peak=peak):
                self.write_log(peak)
                self.assertFalse(rescore(self.root)["requests_match"])
                with self.assertRaisesRegex(ResultProductError, "request audits"):
                    self.validate()
        config = offline._read(self.config)
        config["evaluator"]["parameters"]["eval_batch_size"] = 8
        offline._write(self.config, config)
        self.record(eval_batch_size=8, requested_eval_batch_size=8)
        self.write_log(5)
        self.assertFalse(rescore(self.root)["requests_match"])

    def test_runtime_must_agree_with_configuration(self):
        for change in (
            dict(execution_mode="throughput"),
            dict(eval_batch_size=2),
            dict(eval_batch_size=3.0),
            dict(requested_eval_batch_size=4),
            dict(recommended_concurrency=True),
            dict(recommended_concurrency=2),
        ):
            self.record(**change)
            with self.subTest(change=change), self.assertRaises(ResultProductError):
                rescore(self.root)
        self.generation["seed"] = 43
        self.record()
        self.write_log()
        with self.assertRaisesRegex(ResultProductError, "recorded generation"):
            self.validate()

    def test_same_mode_different_worker_counts_are_incompatible(self):
        first = rescore(self.root)
        config = offline._read(self.config)
        config["evaluator"]["parameters"]["eval_batch_size"] = 2
        offline._write(self.config, config)
        self.record(eval_batch_size=2, requested_eval_batch_size=2)
        second = rescore(self.root)
        self.assertTrue(second["requests_match"])
        self.assertNotEqual(first["comparison_key"], second["comparison_key"])
        self.assertIn(
            "alignment differs",
            comparison_blockers(first["conditions"], second["conditions"]),
        )

    def test_explicit_execution_evidence_cannot_be_silently_downgraded(self):
        for key in ("execution_mode", "recommended_concurrency", "eval_batch_size"):
            self.record()
            result = offline._read(self.result)
            del result["metadata"]["comparison_execution"]["evaluator"][key]
            offline._write(self.result, result)
            with self.subTest(key=key), self.assertRaises(ResultProductError):
                self.validate()
        self.record()
        config = offline._read(self.config)
        del config["evaluator"]["parameters"]["execution_mode"]
        offline._write(self.config, config)
        with self.assertRaisesRegex(ResultProductError, "execution_mode"):
            rescore(self.root)

    def test_exact_request_profile_and_single_audit_are_still_required(self):
        for change in (
            dict(http_attempts=5),
            dict(unreadable=1),
            dict(profiles=[{"parameters": self.generation, "attempts": 4}]),
        ):
            self.write_log(**change)
            self.assertFalse(rescore(self.root)["requests_match"])
        self.write_log()
        self.log.write_text(self.log.read_text() * 2)
        self.assertFalse(rescore(self.root)["requests_match"])

    def test_explicit_recommended_standard_can_exceed_one_worker(self):
        fixture = recommended.RecommendedArchiveTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        config = offline._read(fixture.config)
        config["evaluator"]["parameters"].update(
            execution_mode="standard", eval_batch_size=4
        )
        offline._write(fixture.config, config)
        result = offline._read(fixture.result)
        result["metadata"]["comparison_execution"]["evaluator"].update(
            execution_mode="standard",
            eval_batch_size=4,
            requested_eval_batch_size=4,
            recommended_concurrency=4,
        )
        offline._write(fixture.result, result)
        self.assertTrue(rescore(fixture.root)["requests_match"])
        fixture.wire["min_p"] = 0.2
        fixture.write_log()
        self.assertFalse(rescore(fixture.root)["requests_match"])

    def test_experimental_modes_rescore_separately(self):
        standard = rescore(self.root)
        config = offline._read(self.config)
        parameters = config["evaluator"]["parameters"]
        del parameters["eval_batch_size"]
        for mode, requested, effective in (("diagnostic", 1, 1), ("throughput", 16, 3)):
            parameters["execution_mode"] = mode
            offline._write(self.config, config)
            self.record(
                execution_mode=mode,
                requested_eval_batch_size=requested,
                eval_batch_size=effective,
                recommended_concurrency=3,
            )
            self.write_log(1)
            report = rescore(self.root)
            self.assertIsNotNone(formal_reason(config, "full"))
            self.assertTrue(report["requests_match"])
            alignment = report["conditions"]["alignment"]
            self.assertEqual(alignment["Execution mode"], mode)
            self.assertEqual(alignment["Evaluation batch size"], effective)
            blockers = comparison_blockers(report["conditions"], report["conditions"])
            self.assertTrue(any("non-formal execution" in s for s in blockers))
            with self.assertRaisesRegex(ResultProductError, "matching release"):
                compare_full_reports(report, standard)
            self.record(
                execution_mode=mode,
                requested_eval_batch_size=requested,
                eval_batch_size=effective + 1,
                recommended_concurrency=3,
            )
            with self.assertRaises(ResultProductError):
                rescore(self.root)

    def test_exported_summary_rejects_experiments_and_missing_worker_counts(self):
        counts = archived_mmstar.full_subset_counts()
        row = candidate(
            benchmark="mmstar",
            framework="evalscope",
            tasks=len(counts),
            effective_samples=sum(counts.values()),
            mmstar_coverage={
                "subset_counts": counts,
                "prediction_review_identities_match": True,
            },
        )
        alignment = row["protocol"]["conditions"]["alignment"]
        alignment["Evaluation batch size"] = 1
        for mode in ("diagnostic", "throughput"):
            alignment["Execution mode"] = mode
            with self.assertRaisesRegex(ValueError, "non-formal execution mode"):
                validate_candidate(row)
        alignment["Execution mode"] = "standard"
        validate_candidate(row)
        del alignment["Evaluation batch size"]
        with self.assertRaisesRegex(ValueError, "batch size"):
            validate_candidate(row)
