import json
import tempfile
import unittest
from pathlib import Path

from model_evaluation.adapters.evaluator.evalscope.mmstar_cli import NATIVE_PROMPT
from model_evaluation.adapters.evaluator.evalscope.mmstar_scores import projection
from model_evaluation.sdk.runtime import AdapterError
from scripts.check_mmstar_resume import EvidenceError, _dataset, _pairs


class MMStarResumeDiagnosticTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        item = {
            "index": 250,
            "category": "math",
            "l2_category": "count",
            "question": "How many?",
            "answer": "A",
            "image": {"bytes": b"abc"},
            "meta_info": {"source": "test", "split": "val", "image_path": "test.jpg"},
        }
        self.samples = _dataset([item, dict(item, index=251)], {"math": 2})
        md = {k: item[k] for k in ("index", "category", "l2_category")}
        md.update(item["meta_info"])
        self.text = {
            "type": "text",
            "text": NATIVE_PROMPT.format(question=item["question"]),
        }
        self.image = {"type": "image", "image": "data:image/jpeg;base64,YWJj"}
        answer = {"role": "assistant", "content": "ANSWER: A"}
        messages = [{"role": "user", "content": [self.text, self.image]}, answer]
        self.output = {
            "model": "test",
            "choices": [{"stop_reason": "stop", "message": answer}],
            "usage": {"input_tokens": 40, "output_tokens": 3},
        }
        self.pred = {
            "index": 0,
            "model": "test",
            "model_output": self.output,
            "messages": messages,
            "metadata": md,
        }
        self.review = {
            "index": 0,
            "target": "A",
            "messages": messages,
            "sample_score": {
                "sample_id": 0,
                "sample_metadata": md,
                "score": {"prediction": answer["content"], "value": {"acc": 1}},
            },
        }
        _, self.project = projection(
            {
                "metadata": {
                    "mmstar_answer_protocol": {
                        "mode": "thinking",
                        "max_tokens": 16,
                        "version": 1,
                    }
                },
                "metrics": {
                    "namespace": "canonical",
                    "mapping": {"mean_acc": "accuracy"},
                },
            },
            64,
        )

    def write(self, kind, *records):
        path = self.root / kind / "test/mm_star_math.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in records))

    def check(self):
        return _pairs(self.root, "test", self.samples, NATIVE_PROMPT, self.project)

    def test_unpaired_is_distinct_from_missing_or_paired(self):
        self.write("predictions", self.pred)
        self.assertEqual(self.check()["predictions_only"], [250])
        self.assertEqual(self.check()["budget_stops"], [])
        self.assertFalse((self.root / "reviews").exists())
        self.write("reviews", self.review)
        self.assertEqual(self.check()["paired_indices"], [250])
        self.assertEqual(self.check()["unseen_count"], 1)

    def test_budget_loop_evidence_is_available_before_review_without_output_text(self):
        choice = self.output["choices"][0]
        choice["stop_reason"] = "max_tokens"
        choice["message"]["content"] = "private " + "abc" * 200
        self.output["usage"]["output_tokens"] = 16
        self.write("predictions", self.pred)
        report = self.check()
        self.assertEqual(report["paired_count"], 0)
        self.assertNotIn("private", json.dumps(report))
        self.assertEqual(
            report["budget_stops"],
            [
                {
                    "index": 250,
                    "repeated_tail": True,
                    "periodic_tail_chars": {"start": 8, "period": 3, "length": 600},
                }
            ],
        )

    def test_position_alone_does_not_identify_an_input(self):
        for record, key, value in [
            (self.pred["metadata"], "index", 251),
            (self.text, "text", "A different question"),
            (self.image, "image", "data:image/jpeg;base64,YWJk"),
            (self.review, "target", "B"),
            (self.review["sample_score"], "sample_id", 1),
            (self.output, "model", "another-model"),
        ]:
            with self.subTest(key=key):
                old = record[key]
                record[key] = value
                self.write("predictions", self.pred)
                self.write("reviews", self.review)
                with self.assertRaises(EvidenceError):
                    self.check()
                record[key] = old

    def test_duplicate_failed_or_overflowing_prediction_is_rejected(self):
        self.write("predictions", self.pred, self.pred)
        with self.assertRaisesRegex(EvidenceError, "duplicate"):
            self.check()
        self.output["error"] = "request failed"
        self.write("predictions", self.pred)
        with self.assertRaises(AdapterError):
            self.check()
        del self.output["error"]
        self.output["usage"]["input_tokens"] = 49
        self.write("predictions", self.pred)
        with self.assertRaisesRegex(AdapterError, "insufficient serving context"):
            self.check()
