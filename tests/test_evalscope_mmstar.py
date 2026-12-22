import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from jsonschema import Draft202012Validator

from model_evaluation.adapters.binding.evalscope import impl as binding
from model_evaluation.adapters.evaluator.evalscope import impl, mmstar_cli
from model_evaluation.core.evaluation_pipeline import _normalize_result
from model_evaluation.core.schema.validator import SchemaStore
from model_evaluation.sdk.runtime import AdapterError


class MMStarTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.report = self.root / "reports" / "mm_star.json"
        self.report.parent.mkdir()
        self.budget = 32768
        self.service = {
            "schema_version": "1.0",
            "service_type": "llm",
            "ownership": "managed",
            "context_length": 40960,
            "model": {"id": "test"},
            "protocols": {
                "openai_chat": {"url": "http://localhost/v1/chat/completions"}
            },
            "capabilities": {"schema_version": "1.0", "values": {}},
            "auth": {"mode": "none"},
            "metadata": {"capability_evidence": {"context_length": "observed_models"}},
        }
        self.parameters = {
            "mmstar_answer_protocol": "thinking",
            "max_tokens": self.budget,
            "metric_maps": {"mmstar": {"mean_acc": "accuracy"}},
        }
        self.benchmark = {
            "id": "mmstar",
            "metrics": ["accuracy"],
            "metadata": {"input_modality": "image_text"},
            "protocol": {
                "task": "mm_star",
                "evalscope_result_validation": {
                    "require_images": True,
                    "subset_counts": {"math": 3, "science & technology": 1},
                },
            },
        }
        self.rows = []
        # Reduced from the shapes and termination patterns of EvalScope 1.10
        # pilot records. The speculative C was credited by native last-letter fallback.
        self.add("math", 1004, "max_tokens", "Let's assume the answer is (C) ", "C", 1)
        self.add(
            "math",
            1005,
            "max_tokens",
            [
                {"type": "reasoning", "reasoning": "Draft: ANSWER: B"},
                {"type": "text", "text": "ANSWER: C"},
            ],
            "C",
            1,
        )
        self.add("math", 1006, "stop", "Explanation.\nANSWER: A", "B", 0)
        self.add(
            "science & technology",
            1253,
            "max_tokens",
            "<think>Draft\nANSWER: B",
            "B",
            1,
        )
        self.native_report = {
            "dataset_name": "mm_star",
            "metrics": [
                {
                    "name": "mean_acc",
                    "num": 4,
                    "score": 0.75,
                    "categories": [
                        {
                            "name": ["default"],
                            "num": 4,
                            "subsets": [
                                {"name": "math", "num": 3, "score": 0.6667},
                                {
                                    "name": "science & technology",
                                    "num": 1,
                                    "score": 1.0,
                                },
                            ],
                        }
                    ],
                }
            ],
        }

    def add(self, category, index, reason, content, target, score):
        meta = {"category": category, "index": index}
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": "data:image/jpeg;base64,AA"}],
            }
        ]
        prediction = {
            "index": len(self.rows),
            "metadata": meta,
            "messages": messages,
            "model_output": {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": content},
                        "stop_reason": reason,
                    }
                ],
                "usage": {
                    "input_tokens": 1200,
                    "output_tokens": self.budget if reason == "max_tokens" else 15,
                },
            },
        }
        review = {
            "index": len(self.rows),
            "target": target,
            "messages": messages,
            "sample_score": {
                "sample_metadata": meta,
                "score": {"value": {"acc": score}},
            },
        }
        self.rows.append((prediction, review))

    def task(self):
        return binding.build_task(
            {
                "benchmark": self.benchmark,
                "dataset_artifact": {"materialization": {"kind": "virtual"}},
                "evaluation": {"parameters": self.parameters},
            },
            {},
        )

    def test_readonly_snapshot_bound_to_preflight_and_native_command(self):
        directory = str(self.root.resolve() / "dataset")
        self.parameters["readonly_dataset_dir"] = directory
        request = {
            "task": self.task(),
            "evaluation": {"parameters": self.parameters},
            "service": self.service,
            "cache_root": str(self.root.resolve() / "private"),
            "output_root": str(self.root / "results"),
        }
        probe = impl.plan_preflight(request, {})["process"]
        self.assertEqual(
            json.loads(probe["argv"][-1])["readonly_dataset_dir"], directory
        )
        with patch.object(impl, "require_chat_image"):
            process = impl.plan_evaluate(request, {})["process"]
        argv = process["argv"]
        self.assertEqual(argv[argv.index("--dataset-dir") + 1], directory)
        self.assertEqual(process["metadata"]["readonly_dataset_dir"], directory)
        self.assertEqual(
            process["env_patch"]["set"]["MODELSCOPE_CACHE"],
            request["cache_root"] + "/modelscope",
        )
        request["task"]["metadata"]["evalscope_dataset_args"] = {"dataset_id": "other"}
        with self.assertRaises(AdapterError):
            impl.plan_preflight(request, {})
        with self.assertRaises(AdapterError):
            impl.plan_evaluate(request, {})

    def test_readonly_snapshot_rejects_writes_missing_shards_and_fallback(self):
        root = self.root / "data"
        snapshot = root / "datasets" / "evalscope_MMStar-test"
        snapshot.mkdir(parents=True)
        state = snapshot / "state.json"
        state.write_text(
            json.dumps({"_split": "val", "_data_files": [{"filename": "val.arrow"}]})
        )
        info = snapshot / "dataset_info.json"
        info.write_text("{}")
        with self.assertRaises(ValueError):
            mmstar_cli.readonly_mmstar(root)
        for path in (root, root / "datasets", snapshot, state, info):
            self.addCleanup(path.chmod, 0o755)
            path.chmod(0o555 if path.is_dir() else 0o444)
        with self.assertRaises(ValueError):
            mmstar_cli.readonly_mmstar(root)
        snapshot.chmod(0o755)
        shard = snapshot / "val.arrow"
        shard.touch()
        snapshot.chmod(0o555)
        with self.assertRaises(ValueError):
            mmstar_cli.readonly_mmstar(root)
        shard.chmod(0o444)
        self.assertEqual(mmstar_cli.readonly_mmstar(root), snapshot)
        with self.assertRaisesRegex(RuntimeError, "download disabled"):
            mmstar_cli.reject_download()

    def write(self):
        self.report.write_text(json.dumps(self.native_report))
        for n, kind in enumerate(("predictions", "reviews")):
            path = self.root / kind / "model" / "mm_star_math.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            records = [pair[n] for pair in self.rows]
            if kind == "reviews":
                records.reverse()  # Pair by dataset identity, never JSONL order.
            path.write_text("".join(json.dumps(record) + "\n" for record in records))

    def normalize(self, task=None):
        self.write()
        schemas = SchemaStore(Path("model_evaluation/schemas"))

        def invoke(_, operation, inputs, **kwargs):
            schemas.validate_def(
                "adapter_operation_inputs", f"evaluator_{operation}", inputs
            )
            return impl.normalize(inputs, {})

        return _normalize_result(
            SimpleNamespace(_status=lambda *_: None, _invoke=invoke),
            SimpleNamespace(
                evaluator=None,
                task=task if task is not None else self.task(),
                service=self.service,
                run_dir=self.root,
                run_id="test",
                benchmark=self.benchmark,
            ),
            {"raw_result_root": str(self.root)},
            "test",
        )

    def test_round_trip_rejects_fallback_but_keeps_genuine_answer_and_denominator(self):
        result = self.normalize()
        self.assertEqual(result["metrics"]["accuracy"]["value"], 0.25)
        summary = result["breakdowns"]["summary"]
        self.assertEqual(summary["native_metrics"]["mean_acc"]["value"], 0.75)
        details = result["breakdowns"]["tasks"]
        self.assertEqual(
            details["mm_star/default/math"]["metrics"]["accuracy"]["value"], 0.3333
        )
        self.assertEqual(
            details["mm_star/default/math"]["sample_count"]["effective"], 3
        )
        stats = result["metadata"]["mmstar_answer_protocol"]
        self.assertEqual(
            (stats["max_tokens"], stats["max_tokens_no_answer"], stats["total"]),
            (3, 2, 4),
        )
        self.assertEqual(stats["answer_coverage"], 0.5)
        self.assertEqual(stats["service_context_length"], 40960)
        self.assertEqual(stats["service_context_length_evidence"], "observed_models")
        self.assertEqual(stats["max_input_tokens"], 1200)
        self.assertEqual(json.loads(self.report.read_text()), self.native_report)
        SchemaStore(Path("model_evaluation/schemas")).validate(
            "canonical_result", result
        )

    def test_direct_accepts_exact_bare_option_and_rejects_invalid_option(self):
        self.parameters["mmstar_answer_protocol"] = "direct"
        self.rows.clear()
        self.add("math", 1, "stop", "D", "D", 1)
        self.add("math", 2, "stop", "ANSWER: E", "B", 0)
        self.add("math", 3, "max_tokens", "Guess: D", "D", 1)
        self.add("science & technology", 4, "max_tokens", "ANSWER: A", "A", 1)
        result = self.normalize()
        self.assertEqual(result["metrics"]["accuracy"]["value"], 0.5)
        self.assertEqual(
            result["metadata"]["mmstar_answer_protocol"]["stop_no_answer"], 1
        )

    def test_unified_scoring_is_independent_of_prompt(self):
        self.rows.clear()
        self.add("math", 1, "stop", "Explanation.\nANSWER: [A]", "A", 1)
        self.add("math", 2, "stop", "B", "B", 1)
        self.add("math", 3, "stop", "<think>Draft\nANSWER: C", "D", 0)
        self.add("science & technology", 4, "max_tokens", "Guess D", "D", 1)
        for mode in ("thinking", "direct"):
            self.parameters.update(
                mmstar_standard="native", mmstar_answer_protocol=mode
            )
            result = self.normalize()
            self.assertEqual(result["metrics"]["accuracy"]["value"], 0.5)
            meta = result["metadata"]
            self.assertFalse(meta["quality_gate"]["passed"])
            self.assertEqual(meta["mmstar_answer_protocol"]["protocol"]["version"], 3)
        self.parameters.update(mmstar_standard="unified")
        with self.assertRaisesRegex(AdapterError, "budget"):
            self.task()
        self.parameters.update(max_tokens=16384, thinking_mode="enabled")
        with self.assertRaisesRegex(AdapterError, "conflicts"):
            self.task()

    def test_parse_audit_is_independent_of_canonical_scoring(self):
        self.parameters["mmstar_answer_protocol"] = "direct"
        self.rows.clear()
        self.add("math", 1, "stop", "B: option text", "B", 1)
        self.add("math", 2, "max_tokens", "ANSWER: D (why)", "D", 1)
        self.add("math", 3, "stop", "Explanation.\nANSWER: A", "A", 0)
        self.add("science & technology", 4, "stop", "  ", "C", 1)
        result = self.normalize()
        self.assertEqual(result["metrics"]["accuracy"]["value"], 0)
        self.assertNotIn("quality_gate", result["metadata"])
        audit = result["metadata"]["parse_audit"]
        self.assertEqual(audit["format_mismatch_count"], 3)
        for key in (
            "empty_output",
            "option_with_text",
            "answer_with_trailing_text",
            "explanation_then_answer",
            "budget_exhausted_no_answer",
        ):
            self.assertEqual(audit[key + "_count"], 1, key)
        self.assertEqual(audit["native_only_correct_count"], 3)
        self.assertEqual(audit["canonical_only_correct_count"], 0)
        self.assertEqual(audit["score_disagreement_count"], 3)

    def test_trailing_text_requires_an_option_boundary(self):
        self.rows.clear()
        for index, answer in enumerate(("Because", "Choice", "D (why)", "B: why"), 1):
            self.add(
                "math" if index < 4 else "science & technology",
                index,
                "stop",
                "ANSWER: " + answer,
                "B",
                int(index != 3),
            )
        result = self.normalize()
        self.assertEqual(result["metrics"]["accuracy"]["value"], 0)
        self.assertEqual(
            result["metadata"]["parse_audit"]["answer_with_trailing_text_count"], 2
        )

    def test_optional_rate_schema_accepts_only_unit_interval_numbers(self):
        path = Path(impl.__file__).with_name("user_parameters.schema.json")
        schema = Draft202012Validator(json.loads(path.read_text()))
        for key in ("max_budget_exhausted_rate", "min_parseable_rate"):
            for value in (0, 0.25, 1):
                self.assertTrue(schema.is_valid({**self.parameters, key: value}))
            for value in (-0.1, 1.01, True, "0", None):
                self.assertFalse(schema.is_valid({**self.parameters, key: value}))

    def test_thresholds_are_inclusive_and_do_not_change_protocol_or_accuracy(self):
        self.rows[2][1]["target"] = "A"
        original = self.normalize()
        audit = original["metadata"]["parse_audit"]
        self.assertEqual(audit["empty_output_count"], 0)
        self.assertEqual(audit["unclosed_reasoning_count"], 1)
        self.assertEqual(audit["budget_exhausted_no_answer_count"], 2)
        self.assertEqual(audit["format_mismatch_count"], 1)
        self.assertEqual(audit["canonical_only_correct_count"], 1)
        self.assertEqual(audit["native_only_correct_count"], 2)
        self.assertEqual(audit["score_disagreement_count"], 3)
        self.parameters.update(max_budget_exhausted_rate=0.75, min_parseable_rate=0.5)
        self.assertTrue(self.normalize()["metadata"]["quality_gate"]["passed"])
        self.parameters.update(max_budget_exhausted_rate=0, min_parseable_rate=1)
        result = self.normalize()
        gate = result["metadata"].pop("quality_gate")
        self.assertFalse(gate["passed"])
        self.assertEqual(
            gate["checks"]["min_parseable_rate"],
            {"observed": 0.5, "threshold": 1, "passed": False},
        )
        self.assertEqual(
            gate["checks"]["max_budget_exhausted_rate"],
            {"observed": 0.75, "threshold": 0, "passed": False},
        )
        self.assertEqual(result, original)

    def test_native_rounds_subsets_before_aggregating(self):
        self.rows.clear()
        counts = {"a": 0, "b": 2, "c": 2}
        self.benchmark["protocol"]["evalscope_result_validation"]["subset_counts"] = (
            dict.fromkeys(counts, 3)
        )
        for category, hits in counts.items():
            for i in range(3):
                self.add(
                    category,
                    i,
                    "stop",
                    "ANSWER: A",
                    "A" if i < hits else "B",
                    int(i < hits),
                )
        metric = self.native_report["metrics"][0]
        metric.update(num=9, score=0.4445)
        metric["categories"][0].update(
            num=9,
            subsets=[
                {"name": category, "num": 3, "score": round(hits / 3, 4)}
                for category, hits in counts.items()
            ],
        )
        result = self.normalize()
        self.assertEqual(result["metrics"]["accuracy"]["value"], 0.4444)

    def test_infra_and_unknown_or_missing_evidence_fail(self):
        original = copy.deepcopy(self.rows)
        for change, error in (
            ({"error": "transport unavailable"}, "generation failure"),
            ({"choices": [{"stop_reason": "model_length"}]}, "generation failure"),
            ({"choices": [{"stop_reason": "error"}]}, "unknown termination"),
            ({"usage": None}, "output token usage"),
            ({"usage": {"output_tokens": self.budget - 1}}, "output token usage"),
            ({"choices": [{"stop_reason": "stop"}]}, "missing model message content"),
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(AdapterError, error),
            ):
                self.rows = copy.deepcopy(original)
                self.rows[0][0]["model_output"].update(change)
                self.normalize()
        self.rows = copy.deepcopy(original)
        self.native_report["metrics"][0]["score"] = 0.5
        with self.assertRaisesRegex(AdapterError, "accuracy does not match"):
            self.normalize()
        task = self.task()
        task["metadata"].pop("mmstar_answer_protocol")
        with self.assertRaisesRegex(AdapterError, "missing bound answer protocol"):
            self.normalize(task)

    def test_budget_is_explicit_and_runtime_context_must_be_known(self):
        self.assertNotIn("max_tokens", impl._generation_config({}))
        for invalid in (None, False, "512", 1.0, 0, -2):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(AdapterError, "positive integer"),
            ):
                impl._generation_config({"max_tokens": invalid})
        self.parameters.pop("max_tokens")
        with self.assertRaisesRegex(AdapterError, "requires explicit"):
            self.task()
        self.parameters["max_tokens"] = self.budget
        task = self.task()
        request = {
            "task": task,
            "evaluation": {"parameters": self.parameters},
            "output_root": str(self.root),
            "service": self.service,
        }
        for context in (None, self.budget):
            request["service"]["context_length"] = context
            with self.assertRaisesRegex(AdapterError, "context_length"):
                impl.plan_evaluate(request, {})
        request["service"]["context_length"] = 40960
        with patch.object(impl, "require_chat_image"):
            process = impl.plan_evaluate(request, {})["process"]
        argv = process["argv"]
        self.assertEqual(Path(argv[1]).name, "mmstar_cli.py")
        self.assertEqual(argv[2:4], ["--native-prompt", "eval"])
        generation = json.loads(argv[argv.index("--generation-config") + 1])
        self.assertEqual(generation["max_tokens"], self.budget)
        recorded = process["metadata"]["comparison_generation"]
        self.assertEqual(
            recorded,
            {
                key: generation[key]
                for key in ("temperature", "top_p", "top_k", "max_tokens", "seed")
            },
        )
        self.parameters["mmstar_answer_protocol"] = "direct"
        with self.assertRaisesRegex(AdapterError, "disagrees"):
            impl.plan_preflight(request, {})
        request["task"] = self.task()
        with patch.object(impl, "require_chat_image"):
            argv = impl.plan_evaluate(request, {})["process"]["argv"]
        self.assertEqual(
            (argv[0], Path(argv[1]).name, argv[2]), ("python", "mmstar_cli.py", "eval")
        )
        self.assertNotIn("Think step by step", mmstar_cli.DIRECT_PROMPT)

    def test_template_switch_bound_probed_sent_and_rescored(self):
        self.parameters["mmstar_answer_protocol"] = "direct"
        original = self.task()
        self.parameters["thinking_mode"] = "default"
        self.assertEqual(self.task(), original)
        for mode, enabled in (("enabled", True), ("disabled", False)):
            self.parameters["thinking_mode"] = mode
            task = self.task()
            self.assertNotEqual(
                task["protocol_fingerprint"], original["protocol_fingerprint"]
            )
            request = {
                "task": task,
                "evaluation": {"parameters": self.parameters},
                "output_root": str(self.root),
                "service": self.service,
            }

            def probe(url, *, payload, **kwargs):
                flag = payload["chat_template_kwargs"]["enable_thinking"]
                question = payload["messages"][0]["content"][0]["text"]
                return 200, {
                    "choices": [{"message": {"content": "red"}}],
                    "usage": {"prompt_tokens": len(question) + 2 * flag},
                }

            with patch(
                "model_evaluation.sdk.openai_image.request_json", side_effect=probe
            ) as http:
                argv = impl.plan_evaluate(request, {})["process"]["argv"]
            self.assertEqual(
                [
                    c.kwargs["payload"]["chat_template_kwargs"]["enable_thinking"]
                    for c in http.call_args_list
                ],
                [enabled, not enabled, enabled],
            )
            generation = json.loads(argv[argv.index("--generation-config") + 1])
            self.assertIs(
                generation["extra_body"]["chat_template_kwargs"]["enable_thinking"],
                enabled,
            )
            protocol = self.normalize(task)["metadata"]["mmstar_answer_protocol"][
                "protocol"
            ]
            self.assertEqual(protocol["thinking_mode"], mode)

    def test_unified_context_can_expand_for_large_visual_inputs(self):
        self.parameters.update(mmstar_standard="unified")
        self.rows[2][0]["model_output"]["usage"]["input_tokens"] = 8713
        with self.assertRaisesRegex(AdapterError, "insufficient serving context"):
            self.normalize()
        self.service["context_length"] = self.budget + 16384
        stats = self.normalize()["metadata"]["mmstar_answer_protocol"]
        self.assertEqual(stats["max_input_tokens"], 8713)
        self.assertEqual(stats["protocol"]["max_tokens"], self.budget)

    def test_actual_largest_input_must_leave_room_even_when_output_stops_early(self):
        usage = self.rows[2][0]["model_output"]["usage"]
        usage["input_tokens"] = self.service["context_length"] - self.budget
        result = self.normalize()
        self.assertEqual(
            result["metadata"]["mmstar_answer_protocol"]["max_input_tokens"], 8192
        )
        usage["input_tokens"] += 1
        with self.assertRaisesRegex(AdapterError, "insufficient serving context.*1006"):
            self.normalize()
        for invalid in (None, 0, True):
            with (
                self.subTest(usage=invalid),
                self.assertRaisesRegex(AdapterError, "input token usage"),
            ):
                usage["input_tokens"] = invalid
                self.normalize()

    def test_missing_or_unobserved_service_capacity_cannot_produce_score(self):
        length = self.service.pop("context_length")
        with self.assertRaisesRegex(AdapterError, "context_length"):
            self.normalize()
        self.service.update(ownership="attached", context_length=length, metadata={})
        with self.assertRaisesRegex(AdapterError, "observed capacity"):
            impl.plan_evaluate(
                {
                    "task": self.task(),
                    "evaluation": {"parameters": self.parameters},
                    "output_root": str(self.root),
                    "service": self.service,
                },
                {},
            )
        with self.assertRaisesRegex(AdapterError, "observed capacity"):
            self.normalize()
