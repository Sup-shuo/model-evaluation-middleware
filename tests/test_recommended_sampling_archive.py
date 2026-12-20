"""Cross-check the model declaration, execution and on-wire sampling evidence."""

import json
import unittest
from unittest.mock import patch

from model_evaluation.adapters.evaluator.evalscope import archived_mmstar
from model_evaluation.core.errors import ResultProductError
from model_evaluation.results import load_run
from model_evaluation.sdk.evalscope_mmstar import answer_protocol
from model_evaluation.sdk.runtime import AdapterError
from scripts.rescore_mmstar import rescore
from tests import test_mmstar_rescore as offline


class RecommendedArchiveTests(unittest.TestCase):
    def setUp(self):
        fixture = offline.MMStarRescoreTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        sampling = dict(
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            min_p=0.0,
            presence_penalty=1.5,
            repetition_penalty=1.0,
        )
        generation = dict(**sampling, seed=42, max_tokens=16384)
        self.params = dict(
            mmstar_standard="recommended",
            mmstar_answer_protocol="direct",
            thinking_mode="disabled",
            sampling_source="model-card@revision",
            eval_batch_size=1,
            **generation,
        )
        self.root = fixture.product(
            thresholds=self.params, content="A", generations=(("stop", 1),)
        )
        self.config = self.root / "config/run_config.json"
        config = offline._read(self.config)
        config["model"].setdefault("metadata", {})["recommended_sampling"] = dict(
            **sampling, source=self.params["sampling_source"], thinking_mode="disabled"
        )
        offline._write(self.config, config)
        self.result = self.root / "result.json"
        result = offline._read(self.result)
        result["metadata"]["comparison_execution"] = {
            "generation": generation,
            "service_context_length": 32768,
            "evaluator": {"eval_batch_size": 1, "requested_eval_batch_size": 1},
        }
        offline._write(self.result, result)
        self.log = self.root / "logs/evaluation.log"
        self.log.parent.mkdir(exist_ok=True)
        self.wire = dict(**generation, enable_thinking=False)
        self.write_log()

    def write_log(self, **overrides):
        report = {
            "http_attempts": 1,
            "unreadable": 0,
            "peak_client_inflight": 1,
            "profiles": [{"parameters": self.wire, "attempts": 1}],
        }
        self.log.write_text(
            "MMSTAR_REQUEST_AUDIT " + json.dumps(report | overrides) + "\n"
        )

    def test_formal_acceptance_needs_matching_http_evidence(self):
        policy = {"require_images": True, "subset_counts": {"math": 1}}
        with patch.object(archived_mmstar, "_full_policy", return_value=policy):
            archived_mmstar.validate_full_run(load_run(self.root))
            report = rescore(self.root)
            self.assertTrue(report["requests_match"])
            alignment = report["conditions"]["alignment"]
            self.assertEqual(alignment["Sampling source"], "model-card@revision")
            self.assertEqual(alignment["Min-p"], 0)
            for value in (0.1, False, None):
                if value is None:
                    self.log.unlink()
                else:
                    self.wire["min_p"] = value
                    self.write_log()
                self.assertFalse(rescore(self.root)["requests_match"])
                with self.assertRaisesRegex(ResultProductError, "request audits"):
                    archived_mmstar.validate_full_run(load_run(self.root))

    def test_model_source_cannot_be_substituted(self):
        config = offline._read(self.config)
        config["model"]["metadata"]["recommended_sampling"]["source"] = "other"
        offline._write(self.config, config)
        with self.assertRaisesRegex(ResultProductError, "model declaration"):
            rescore(self.root)

    def test_audit_and_execution_concurrency_are_strict(self):
        self.write_log(peak_client_inflight=True)
        self.assertFalse(rescore(self.root)["requests_match"])
        self.write_log()
        result = offline._read(self.result)
        result["metadata"]["comparison_execution"]["evaluator"]["eval_batch_size"] = 8
        offline._write(self.result, result)
        with self.assertRaisesRegex(ResultProductError, "eval_batch_size"):
            rescore(self.root)

    def test_numeric_spelling_does_not_split_protocols(self):
        integers = dict(self.params, min_p=0, repetition_penalty=1)
        self.assertEqual(
            json.dumps(answer_protocol(integers), sort_keys=True),
            json.dumps(answer_protocol(self.params), sort_keys=True),
        )

    def test_execution_capacity_must_match_sample_audit(self):
        result = offline._read(self.result)
        result["metadata"]["comparison_execution"]["service_context_length"] = 65536
        offline._write(self.result, result)
        with self.assertRaisesRegex(ResultProductError, "context lengths"):
            rescore(self.root)

    def test_recorded_generation_must_be_complete(self):
        result = offline._read(self.result)
        del result["metadata"]["comparison_execution"]["generation"]["min_p"]
        offline._write(self.result, result)
        with self.assertRaisesRegex(ResultProductError, "recorded generation"):
            rescore(self.root)

    def test_invalid_values_are_rejected_before_binding(self):
        for field, value in (
            ("seed", True),
            ("top_p", float("nan")),
            ("temperature", 0),
            ("min_p", False),
            ("top_k", 0),
            ("eval_batch_size", True),
        ):
            with self.subTest(field=field), self.assertRaises(AdapterError):
                answer_protocol({**self.params, field: value})
