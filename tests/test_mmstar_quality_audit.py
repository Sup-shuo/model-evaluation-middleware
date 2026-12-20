"""Regression coverage for diagnostic-only MMStar response statistics."""

import json
import unittest
from itertools import product

from model_evaluation.sdk.repetition import periodic_tail
from tests import test_evalscope_mmstar as mmstar
from tests import test_mmstar_rescore as offline


class MMStarQualityAuditTests(unittest.TestCase):
    def fixture(self, case):
        self.addCleanup(case.doCleanups)
        case.setUp()
        return case

    def test_long_periods_at_limit_include_reasoning_and_exclude_normal_eos(self):
        case = self.fixture(mmstar.MMStarTests())
        long_cycle = "a" * 2048 + "终"
        for (prediction, _), content in zip(
            case.rows,
            (
                "draft " + long_cycle * 3,
                [
                    {"type": "reasoning", "reasoning": "ab" * 256},
                    {"type": "text", "text": "ANSWER: C"},
                ],
                "normal" * 200,
                [
                    {"type": "reasoning", "reasoning": "a" * 300},
                    {"type": "text", "text": "a" * 300},
                ],
            ),
        ):
            prediction["model_output"]["choices"][0]["message"]["content"] = content
        audit = case.normalize()["metadata"]["response_audit"]
        self.assertEqual(audit["repeated_tail_at_limit_count"], 2)
        self.assertEqual(
            audit["periodic_tail_at_limit"],
            {
                "count": 2,
                "outside_repeated_tail_count": 1,
                "max_period_chars": 2049,
                "periodic_chars": 2049 * 3 + 512,
            },
        )

    def test_periodic_tail_matches_exhaustive_token_search(self):
        def brute_force(tokens):
            for start in range(len(tokens)):
                tail = tokens[start:]
                for width in range(1, len(tail) // 3 + 1):
                    if tail[width:] == tail[:-width]:
                        return start, width, len(tail)
            return None

        for length in range(11):
            for tokens in product((0, 1), repeat=length):
                self.assertEqual(
                    periodic_tail(tokens, min_length=3), brute_force(tokens)
                )
        self.assertIsNone(periodic_tail("x" * 511))
        self.assertEqual(periodic_tail("!" + "abc" * 200 + "ab"), (1, 3, 602))

    def test_rescore_accepts_legacy_audit_and_verifies_present_loop_statistics(self):
        case = self.fixture(offline.MMStarRescoreTests())
        root = case.product()
        path = root / "result.json"
        result = json.loads(path.read_text())
        audit = result["metadata"]["response_audit"]
        loops = audit.pop("periodic_tail_at_limit")
        path.write_text(json.dumps(result))
        old = case.invoke(root)
        self.assertEqual(old.returncode, 0, old.stderr)
        self.assertEqual(
            json.loads(old.stdout)["response_audit"]["periodic_tail_at_limit"], loops
        )
        audit["periodic_tail_at_limit"] = dict(loops, count=loops["count"] + 1)
        path.write_text(json.dumps(result))
        bad = case.invoke(root)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("response_audit", bad.stderr)

    def test_distribution_repetitions_and_native_credit_are_independent(self):
        case = self.fixture(mmstar.MMStarTests())
        case.parameters["mmstar_answer_protocol"] = "direct"
        case.rows.clear()
        case.add("math", 0, "stop", "A", "A", 1)
        case.add("math", 1, "stop", "ANSWER: A", "B", 0)
        case.add("math", 2, "stop", "A Brown bird", "B", 1)
        case.add("science & technology", 3, "max_tokens", "looping!" * 3, "C", 1)
        review = case.rows[2][1]["sample_score"]["score"]
        review.update(prediction="A Brown bird", extracted_prediction="B")
        result = case.normalize()
        self.assertEqual(result["metrics"]["accuracy"]["value"], 0.25)
        native = result["breakdowns"]["summary"]["native_metrics"]
        self.assertEqual(native["mean_acc"]["value"], 0.75)
        metadata = result["metadata"]
        self.assertNotIn("quality_gate", metadata)
        self.assertEqual(metadata["parse_audit"]["native_only_correct_count"], 2)
        audit = metadata["response_audit"]
        self.assertEqual(audit["canonical_answer_counts"], dict(A=2, B=0, C=0, D=0))
        self.assertEqual(audit["target_counts"], dict(A=1, B=2, C=1, D=0))
        self.assertEqual(audit["repeated_tail_count"], 1)
        self.assertEqual(audit["repeated_tail_at_limit_count"], 1)
        self.assertEqual(audit["native_correct_unparseable_count"], 2)
        self.assertEqual(
            audit["native_correct_unparseable_by_extraction"],
            dict(marked=0, fallback_word_letter=1, fallback_other=0, unknown=1),
        )

    def test_markers_fallback_and_structured_reasoning(self):
        case = self.fixture(mmstar.MMStarTests())
        for index, text, extracted in (
            (0, "Let's assume the answer is (C) ", "C"),
            (3, "<think>Draft\nANSWER: B", "B"),
        ):
            score = case.rows[index][1]["sample_score"]["score"]
            score.update(prediction=text, extracted_prediction=extracted)
        parts = case.rows[1][0]["model_output"]["choices"][0]["message"]["content"]
        parts[0]["reasoning"] = "abcdefgh" * 3
        audit = case.normalize()["metadata"]["response_audit"]
        self.assertEqual(audit["repeated_tail_at_limit_count"], 1)
        self.assertEqual(
            audit["native_correct_unparseable_by_extraction"],
            dict(marked=1, fallback_word_letter=0, fallback_other=1, unknown=0),
        )

    def test_only_three_complete_suffix_copies_within_the_window_count(self):
        case = self.fixture(mmstar.MMStarTests())
        for (prediction, _), text in zip(
            case.rows,
            (
                "<think>" + "abcdefgh" * 3,
                "abcdefgh" * 2,
                "abcdefgh" * 3 + " done",
                ("x" * 2047 + "y") * 3,
            ),
        ):
            prediction["model_output"]["choices"][0]["message"]["content"] = text
        audit = case.normalize()["metadata"]["response_audit"]
        self.assertEqual(audit["repeated_tail_count"], 2)
        self.assertEqual(audit["repeated_tail_at_limit_count"], 2)

    def test_stop_at_budget_can_be_final_eos_and_is_not_a_budget_stop(self):
        case = self.fixture(offline.MMStarRescoreTests())
        root = case.product(
            generations=(("stop", 16), ("max_tokens", 16), ("stop", 15))
        )
        path = root / "result.json"
        result = json.loads(path.read_text())
        audit = result["metadata"]["response_audit"]
        self.assertEqual(audit.pop("stop_at_limit_count"), 1)
        # A prior response audit can lack the new observation.
        path.write_text(json.dumps(result))
        old = case.invoke(root)
        self.assertEqual(old.returncode, 0, old.stderr)
        report = json.loads(old.stdout)
        self.assertEqual(report["response_audit"]["stop_at_limit_count"], 1)
        self.assertEqual(report["answer_statistics"]["stop"], 2)
        self.assertEqual(report["generation_statistics"]["budget_stop_count"], 1)
        self.assertEqual(report["parse_audit"]["budget_exhausted_rate"], 1 / 3)
        audit["stop_at_limit_count"] = 2
        path.write_text(json.dumps(result))
        bad = case.invoke(root)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("response_audit", bad.stderr)

    def test_rescore_accepts_missing_audit_but_checks_present_evidence(self):
        case = self.fixture(offline.MMStarRescoreTests())
        root = case.product()
        path = root / "result.json"
        result = json.loads(path.read_text())
        expected = result["metadata"].pop("response_audit")
        path.write_text(json.dumps(result))
        old = case.invoke(root)
        self.assertEqual(old.returncode, 0, old.stderr)
        self.assertEqual(json.loads(old.stdout)["response_audit"], expected)
        expected["repeated_tail_count"] += 1
        result["metadata"]["response_audit"] = expected
        path.write_text(json.dumps(result))
        bad = case.invoke(root)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("response_audit", bad.stderr)
