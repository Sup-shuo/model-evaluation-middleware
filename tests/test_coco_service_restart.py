"""Checks for segmented COCO request evidence and whole-split replay."""

import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from model_evaluation.adapters.binding.coco_caption import impl as binding
from model_evaluation.adapters.evaluator.coco_caption import impl, runner
from model_evaluation.sdk.coco_caption import METRICS, segment_evidence
from model_evaluation.sdk.runtime import AdapterError


class RestartTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.policy = {"max_samples": 2, "max_tokens": 32}
        self.protocol = {
            "service_restart": self.policy,
            "prompt": "Describe this image.",
            "generation": {"max_tokens": 4},
        }
        self.rows = [{"image_id": i, "image_bytes": 1} for i in range(3)]
        self.data = {"rows": self.rows, "image_store": ".", "image_store_is_zip": False}
        self.requests = []

    def test_policy_is_explicit_and_part_of_protocol(self):
        params = {}
        inputs = {
            "dataset_artifact": {"revision": "test"},
            "benchmark": {"protocol": {}},
            "evaluation": {"parameters": params},
        }
        default = binding.fingerprint(inputs, {})
        for bad in (
            None,
            {},
            {"max_samples": True},
            {"max_samples": 5001},
            {"max_samples": 0},
            dict(self.policy, max_tokens=-1),
            dict(self.policy, typo=1),
        ):
            with self.subTest(bad=bad), self.assertRaises(AdapterError):
                params["service_restart"] = bad
                binding.fingerprint(inputs, {})
        params["service_restart"] = self.policy
        segmented = binding.fingerprint(inputs, {})
        self.assertNotEqual(segmented, default)
        del self.policy["max_tokens"]
        self.assertNotEqual(binding.fingerprint(inputs, {}), segmented)
        del params["service_restart"]
        self.assertEqual(binding.fingerprint(inputs, {}), default)

    def request(self, url, *, method, payload, timeout):
        self.requests.append(payload)
        return 200, {
            "model": "mock",
            "choices": [
                {
                    "message": {"content": f"Sentence {len(self.requests)}."},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
        }

    def segment(self, start, stop):
        task = {
            "protocol": self.protocol,
            "limit": None,
            "context_length": 16,
            "manifest": "manifest.json",
            "service_segment": {"start": start, "stop": stop},
        }
        with (
            patch.object(runner, "dependencies", return_value="test"),
            patch.object(runner, "read_manifest", return_value=self.data),
            patch.object(runner, "image_bytes", return_value=b"x"),
            patch.object(runner, "request_json", self.request),
            patch.object(runner, "tokenizer_workspace", return_value=nullcontext()),
            patch.object(
                runner, "score", return_value=dict.fromkeys(METRICS, 0.5)
            ) as score,
        ):
            runner.run(self.root, "unused", "mock", task)
            self.assertEqual(score.call_count, 2 if stop == len(self.rows) else 0)

    def test_budget_stops_before_an_unsafe_request(self):
        self.policy["max_tokens"] = 25
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            self.segment(0, 2)
        self.assertEqual(len(self.requests), 1)
        self.assertFalse((self.root / "scores.json").exists())

    def test_reject_bad_range_and_duplicate_segment(self):
        with self.assertRaisesRegex(ValueError, "boundaries"):
            self.segment(1, 3)
        self.segment(0, 2)
        with self.assertRaises(FileExistsError):
            self.segment(0, 2)
        self.assertEqual(len(self.requests), 2)

    def test_incomplete_segment_cannot_be_scored(self):
        self.segment(0, 2)
        first = self.root / "segment-0.jsonl"
        first.write_text(first.read_text().splitlines()[0] + "\n")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.segment(2, 3)
        self.assertFalse((self.root / "captions.jsonl").exists())
        self.assertFalse((self.root / "scores.json").exists())

    def test_replay_rejects_altered_usage_and_boundaries(self):
        for start, usage in (
            (False, {}),
            (1, {}),
            (0, {"total_tokens": 11}),
            (0, {"prompt_tokens": 16}),
        ):
            with self.subTest(start=start, usage=usage), self.assertRaises(ValueError):
                segment_evidence(
                    [
                        {
                            "segment_start": start,
                            "usage": {
                                "prompt_tokens": 8,
                                "completion_tokens": 2,
                                **usage,
                            },
                        }
                    ],
                    self.protocol,
                    16,
                )

    def test_normalization_rechecks_segment_totals(self):
        self.segment(0, 2)
        self.segment(2, 3)
        path = self.root / "scores.json"
        report = json.loads(path.read_text())
        self.assertEqual(
            [s["total_tokens"] for s in report["service_segments"]], [20, 10]
        )
        report["service_segments"][-1]["total_tokens"] += 1
        path.write_text(json.dumps(report))
        inputs = {
            "raw_result_root": self.root,
            "task": {
                "metadata": {
                    "manifest": "manifest.json",
                    "protocol": self.protocol,
                    "limit": None,
                }
            },
            "service": {"model": {"id": "mock"}, "context_length": 16},
        }
        with (
            patch.object(impl, "read_manifest", return_value=self.data),
            self.assertRaises(AdapterError),
        ):
            impl.normalize(inputs, {})
