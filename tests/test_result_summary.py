from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model_evaluation.results import MetricsView
from model_evaluation.summary import (
    candidate_from_run,
    collect_results,
    formal_reason,
    make_document,
    render_markdown,
    write_summary,
)
from model_evaluation.summary_conditions import COMPARISON_VERSION
from model_evaluation.summary_merge import (
    merge_documents,
    merge_summaries,
    read_summary,
)
from model_evaluation.summary_schema import validate_summary

try:
    from test_batch_product import _metrics, _result, _terminal, _write_json
    from test_result_protocol import _write_reproduction_records
except ModuleNotFoundError:
    from tests.test_batch_product import _metrics, _result, _terminal, _write_json
    from tests.test_result_protocol import _write_reproduction_records


def candidate(run_id="run-1", platform="MLU", value=0.12345678901234568, **changes):
    row = {
        "run_id": run_id,
        "platform": platform,
        "original_model": "org/Model",
        "variant": "model-native",
        "model_ref": "org/Model",
        "benchmark": "bbh",
        "framework": "lm_eval",
        "backend": "vllm",
        "finished_at": "2026-10-25T12:00:00+08:00",
        "metrics": {"accuracy": {"value": value, "higher_is_better": True}},
        "protocol": {
            "fewshot": 3,
            "conditions": {
                "version": COMPARISON_VERSION,
                "alignment": {},
                "platform": {},
                "artifact": {},
                "unknown": [],
            },
        },
        "tasks": 24,
        "effective_samples": 5761,
        "outcome": "success",
        "cleanup": "clean",
        "formal": True,
        "is_derived": False,
        "transformation": {},
        "origins": [{"source": "/source/results", "run_path": run_id}],
    }
    row.update(changes)
    return row


def document(*rows):
    return make_document(rows, kind="local-results", inputs=["/source/results"])


def fake_product(config=None, **report_changes):
    config = config or {
        "model": {"id": "model-native", "source": {"ref": "org/Model"}},
        "backend": {"backend": {"adapter": "vllm"}},
        "evaluator": {},
        "benchmark": {},
    }
    report = {
        "run_id": "run-1",
        "outcome": "success",
        "cleanup": "clean",
        "benchmark": "bbh",
        "framework": "lm_eval",
        "tasks": 24,
        "effective_samples": 5761,
        "finished_at": "2026-10-25T12:00:00+08:00",
    }
    report.update(report_changes)
    return SimpleNamespace(
        summary=lambda: report,
        runtime=lambda: {"run_config": config},
        result=lambda: {},
        terminal=lambda: {},
        metrics=MetricsView({"summary": {"accuracy": {"value": 0.75}}}),
    )


IDENTITY = {
    "platform": "MLU",
    "original_model": "org/Model",
    "variant": "model-native",
    "model_ref": "org/Model",
}

MMSTAR_SUBSETS = (
    "coarse perception",
    "fine-grained perception",
    "instance reasoning",
    "logical reasoning",
    "math",
    "science & technology",
)


def write_mmstar_run(run, parameters, accuracy, *, problem=None):
    result = _result(run.name)
    result.update(benchmark="mmstar", framework="evalscope")
    dataset = "other_dataset" if problem == "wrong-dataset" else "mm_star"
    result["metrics"]["accuracy"]["value"] = accuracy
    result["breakdowns"]["summary"].update(id="mm_star", kind="task")
    result["breakdowns"]["groups"] = {}
    result["breakdowns"]["tasks"] = {
        f"{dataset}/default/{name}": {
            "metrics": result["metrics"],
            "sample_count": {"original": 250, "effective": 250},
        }
        for name in MMSTAR_SUBSETS
    }
    if problem != "missing":
        result["sample_artifacts"] = [
            {"path": f"samples/{kind}.jsonl", "media_type": "application/x-ndjson"}
            for kind in ("inference", "judgments")
        ]
    if problem == "foreign":
        result["sample_artifacts"][0]["path"] = "../full/samples/inference.jsonl"
    if problem == "duplicate-artifact":
        result["sample_artifacts"].append(result["sample_artifacts"][0])
    _write_json(run / "result.json", result)
    metrics = _metrics(result)
    if problem == "metrics-limit":
        metrics["sample_limit"] = 250
    _write_json(run / "metrics.json", metrics)
    terminal = _terminal(run.name)
    if problem == "terminal-limit":
        terminal.update(run_mode="limited", sample_limit=250)
    _write_json(run / "terminal.json", terminal)
    _write_reproduction_records(
        run,
        model=result["model"],
        benchmark="mmstar",
        framework="evalscope",
        started_at=terminal["started_at"],
    )
    config_path = run / "config" / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["evaluator"]["parameters"] = parameters
    _write_json(config_path, config)
    subsets = [{"name": name, "num": 250, "score": accuracy} for name in MMSTAR_SUBSETS]
    if problem == "wrong-category":
        subsets[-1]["name"] = "another category"
    raw = {
        "dataset_name": dataset,
        "metrics": [
            {
                "name": "wrong_metric" if problem == "wrong-metric" else "mean_acc",
                "num": 1500,
                "score": accuracy,
                "categories": [{"name": ["default"], "num": 1500, "subsets": subsets}],
            }
        ],
    }
    if run.name == "historical" or problem == "wrong-detail-metric":
        common = {"dataset": dataset, "metric": "mean_acc", "score": accuracy}
        raw = {
            "results": [
                {**common, "sample_count": 1500},
                *[
                    {
                        **common,
                        "category": "default",
                        "subset": subset["name"],
                        "sample_count": subset["num"],
                    }
                    for subset in subsets
                ],
            ]
        }
        if problem == "wrong-detail-metric":
            raw["results"][-1]["metric"] = "wrong_metric"
    _write_json(run / "raw" / "framework_result.json", raw)
    # The unreferenced files in the missing case cannot qualify the run.
    samples = run / "samples"
    samples.mkdir()
    messages = [{"content": [{"type": "image", "image": "data:image/png;base64,AA"}]}]
    with (
        (samples / "inference.jsonl").open("w") as predictions,
        (samples / "judgments.jsonl").open("w") as reviews,
    ):
        for subset, name in enumerate(MMSTAR_SUBSETS):
            for index in range(subset * 250, (subset + 1) * 250):
                identity = {"category": name, "index": index}
                predictions.write(
                    json.dumps(
                        {
                            "metadata": identity,
                            "messages": messages,
                            "model_output": {"choices": [{}]},
                        }
                    )
                    + "\n"
                )
                if index == 1499 and problem == "short":
                    continue
                if index == 1499 and problem in {"repeat", "mismatch"}:
                    identity = {
                        **identity,
                        "index": 1498 if problem == "repeat" else 1500,
                    }
                reviews.write(
                    json.dumps(
                        {
                            "messages": messages,
                            "sample_score": {
                                "sample_metadata": identity,
                                "score": {"value": {"acc": 1}},
                            },
                        }
                    )
                    + "\n"
                )


def summarize_cli(root):
    process = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "summarize_results.py"),
            "--results-root",
            str(root),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(process.stdout)


def write_comparison_run(
    run,
    platform,
    version,
    *,
    temperature=0.0,
    tp=1,
    context_length=8192,
    verified=True,
    accuracy=0.5,
    hour=8,
    revision="a" * 40,
    eval_batch_size=8,
    backend_parameters=None,
    dataset_hub="modelscope",
    dataset_snapshot="mmstar-test-20260101",
    tokenizer_override=None,
):
    parameters = {
        "mmstar_answer_protocol": "direct",
        "max_tokens": 1024,
        "temperature": temperature,
        "dataset_hub": dataset_hub,
    }
    write_mmstar_run(run, parameters, accuracy)
    start = f"2026-01-01T{hour:02}:00:00+08:00"
    for relative in (
        "config/run_config.json",
        "config/runtime_versions.json",
        "terminal.json",
        "result.json",
    ):
        path = run / relative
        row = json.loads(path.read_text(encoding="utf-8"))
        if relative == "config/run_config.json":
            row["started_at"] = start
            row["adapters"][0]["name"] = "vllm"
            row["system"]["metadata"] = {"result_platform": platform}
            row["backend"].update(
                backend={"adapter": "vllm"},
                management={"mode": "managed"},
                parameters={
                    "tensor_parallel_size": tp,
                    "seed": 1234,
                    "generation_config": "vllm",
                    **(backend_parameters or {}),
                },
            )
            if revision is not None:
                row["model"]["source"]["revision"] = revision
            if dataset_snapshot is not None:
                row["benchmark"]["metadata"] = {
                    "dataset_snapshot_revision": dataset_snapshot
                }
            model_path = f"/internal/{platform}/model-fixture"
            row["backend"]["model_location"] = {
                "local_path": model_path,
                "tokenizer_path": tokenizer_override or model_path,
            }
        elif relative == "config/runtime_versions.json":
            row["adapters"][0]["name"] = "vllm"
            if verified:
                row["device"] = {
                    "schema_version": "1.0",
                    "vendor": platform.lower(),
                    "device_type": "accelerator",
                    "devices": [{"id": "0", "name": platform}],
                    "capabilities": {"schema_version": "1.0", "values": {}},
                }
                row["backend"].update(
                    adapter="vllm",
                    version=version,
                    probes=[
                        {
                            "id": "backend.compatibility",
                            "status": "passed",
                            "facts": {
                                "backend": "vllm",
                                "tensor_parallel_size": tp,
                                "resolved_data_parallel_size": 1,
                            },
                        }
                    ],
                )
                row["evaluator"]["facts"] = {"framework_version": "1.10.0"}
            else:
                row["backend"]["adapter"] = "vllm"
        elif relative == "terminal.json":
            row.update(
                started_at=start, finished_at=f"2026-01-01T{hour:02}:01:00+08:00"
            )
        elif verified:
            row["metadata"] = {
                "protocol_fingerprint": "comparison-test",
                "mmstar_answer_protocol": {
                    "protocol": {"mode": "direct", "max_tokens": 1024, "version": 1}
                },
                "comparison_execution": {
                    "generation": {
                        "temperature": temperature,
                        "top_p": 1.0,
                        "top_k": 1,
                        "max_tokens": 1024,
                        "seed": 42,
                    },
                    "service_context_length": context_length,
                    "evaluator": {"eval_batch_size": eval_batch_size},
                },
            }
        _write_json(path, row)


class SummaryTests(unittest.TestCase):
    def test_duplicate_inputs_deduplicate_and_full_precision_roundtrip(self):
        original = document(candidate())
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "source.json"
            path.write_text(json.dumps(original), encoding="utf-8")
            with patch(
                "model_evaluation.summary.load_run",
                side_effect=AssertionError("run access"),
            ):
                merged = merge_summaries([path, path])
            self.assertEqual(len(merged["candidates"]), 1)
            self.assertEqual(
                merged["candidates"][0]["metrics"]["accuracy"]["value"],
                0.12345678901234568,
            )
            self.assertEqual(read_summary(path), original)

    def test_same_run_conflict_is_rejected_not_overwritten(self):
        for changes in [
            {"metrics": {"accuracy": {"value": 0.9}}},
            {"original_model": "different/model"},
            {"protocol": {"fewshot": 0}},
            {"model_ref": "different/artifact"},
        ]:
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, "conflicting"),
            ):
                merge_documents(
                    [document(candidate()), document(candidate(**changes))],
                    inputs=["one", "two"],
                )

    def test_same_run_id_different_platform_is_not_a_duplicate(self):
        merged = merge_documents(
            [document(candidate()), document(candidate(platform="C500"))],
            inputs=["one", "two"],
        )
        self.assertEqual(len(merged["candidates"]), 2)

    def test_same_content_merges_origin_provenance(self):
        other = candidate(
            origins=[{"source": "/another/results", "run_path": "group/model/run-1"}]
        )
        merged = merge_documents(
            [document(candidate()), document(other)], inputs=["one", "two"]
        )
        self.assertEqual(len(merged["candidates"]), 1)
        self.assertEqual(len(merged["candidates"][0]["origins"]), 2)

    def test_native_and_multiple_transforms_share_original_model_row(self):
        native = candidate(value=0.4)
        bf16 = candidate(
            "bf16",
            value=0.5,
            variant="bf16",
            model_ref="org/Model-bf16",
            is_derived=True,
            transformation={"kind": "dequantize", "output_dtype": "bfloat16"},
        )
        text = candidate(
            "text",
            value=0.6,
            variant="text",
            model_ref="org/Model-text",
            is_derived=True,
            transformation={"kind": "text-view"},
        )
        output = render_markdown(document(native, bf16, text))
        self.assertEqual(output.count("| org/Model |"), 1)
        self.assertIn("[40.0000](#run-", output)
        self.assertIn("（BF16：[50.0000](#run-", output)
        self.assertIn("（text-view：[60.0000](#run-", output)
        self.assertNotIn("org/Model-bf16: 50", output)

    def test_latest_run_selected_per_variant_all_candidates_retained(self):
        old = candidate("older", value=0.9)
        latest = candidate("latest", value=0.3, finished_at="2026-10-26T04:00:00Z")
        original = document(old, latest)
        output = render_markdown(original)
        self.assertEqual(len(original["candidates"]), 2)
        self.assertIn("30.0000", output)
        self.assertNotIn("90.0000", output)
        self.assertIn("Superseded: older", output)

    def test_benchmarks_frameworks_backends_metrics_and_protocols_are_grouped(self):
        rows = [
            candidate(),
            candidate("mmlu", benchmark="mmlu"),
            candidate("evalscope", framework="evalscope"),
            candidate("other-backend", backend="other"),
            candidate("other-protocol", protocol={"fewshot": 0}),
            candidate(
                "latency", metrics={"latency": {"value": 1.23456789, "unit": "s"}}
            ),
        ]
        output = render_markdown(document(*rows))
        self.assertEqual(output.count("## bbh /"), 5)
        self.assertIn("## mmlu /", output)
        self.assertIn("Unit: s; source unit: s", output)
        self.assertIn("1.23456789", output)
        self.assertNotIn("123.4568", output)

    def test_cli_separates_mmstar_answer_protocols_and_generation_budgets(self):
        runs = [
            ("historical", {}, 0.3),
            (
                "thinking",
                {"mmstar_answer_protocol": "thinking", "max_tokens": 4096},
                0.4,
            ),
            ("direct", {"mmstar_answer_protocol": "direct", "max_tokens": 4096}, 0.5),
            (
                "direct-short",
                {"mmstar_answer_protocol": "direct", "max_tokens": 1024},
                0.6,
            ),
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "results"
            for run_id, parameters, accuracy in runs:
                write_mmstar_run(root / run_id, parameters, accuracy)
            paths = summarize_cli(root)
            self.assertEqual((paths["candidates"], paths["excluded"]), (4, 0))
            output = Path(paths["markdown"]).read_text(encoding="utf-8")
            self.assertEqual(output.count("## mmstar /"), 4)
            for score in ("30.0000", "40.0000", "50.0000", "60.0000"):
                self.assertIn(f"[{score}](#run-", output)
            self.assertNotIn("Superseded:", output)
            rows = {
                row["run_id"]: row for row in read_summary(paths["json"])["candidates"]
            }
            for run_id, parameters, _ in runs:
                for key in ("mmstar_answer_protocol", "max_tokens"):
                    if key in parameters:
                        self.assertEqual(rows[run_id]["protocol"][key], parameters[key])
                    else:
                        self.assertNotIn(key, rows[run_id]["protocol"])

    def test_cli_checks_bbh_scope_even_if_only_one_record_declares_it(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for source in ("legacy", "terminal", "result", "metrics"):
                run = root / source
                result = _result(source)
                result["breakdowns"]["tasks"] = {
                    f"task-{index}": {
                        "metrics": result["metrics"],
                        "sample_count": {"original": size, "effective": size},
                    }
                    for index, size in enumerate([250] * 23 + [11])
                }
                terminal = _terminal(source)
                metrics = _metrics(result)
                _write_reproduction_records(
                    run, model=result["model"], started_at=terminal["started_at"]
                )
                if source == "terminal":
                    terminal["sample_limit"] = 250
                elif source == "result":
                    result["metadata"] = {"run_mode": "smoke"}
                elif source == "metrics":
                    metrics["run_mode"] = "limited"
                _write_json(run / "result.json", result)
                _write_json(run / "terminal.json", terminal)
                _write_json(run / "metrics.json", metrics)
                _write_json(run / "raw" / "framework_result.json", {})
            summary = read_summary(summarize_cli(root)["json"])
            self.assertEqual(
                [row["run_id"] for row in summary["candidates"]], ["legacy"]
            )
            excluded = {row["run_path"]: row["reason"] for row in summary["excluded"]}
            self.assertIn("sample-limited run", excluded["terminal"])
            self.assertIn("smoke run", excluded["result"])
            self.assertIn("limited run", excluded["metrics"])

    def test_cli_excludes_incomplete_or_unbound_mmstar_and_continues(self):
        failures = {
            "missing": "missing published raw report or paired sample artifacts",
            "short": "reviews subset counts do not match",
            "repeat": "duplicate reviews sample identity",
            "mismatch": "prediction/review sample identities do not match",
            "foreign": "sample_artifacts.0.path",
            "duplicate-artifact": "duplicate published sample artifact",
            "wrong-category": "unexpected or duplicate MMStar raw report subset",
            "wrong-dataset": "mm_star dataset and mean_acc metric",
            "wrong-metric": "mm_star dataset and mean_acc metric",
            "wrong-detail-metric": "mm_star dataset and mean_acc metric",
            "terminal-limit": "limited run",
            "metrics-limit": "sample-limited run",
            "declared-limit": "sample-limited run",
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "results"
            write_mmstar_run(root / "full", {}, 0.5)
            for problem in failures:
                parameters = {"limit": 250} if problem == "declared-limit" else {}
                write_mmstar_run(root / problem, parameters, 0.7, problem=problem)
            paths = summarize_cli(root)
            self.assertEqual(
                (paths["candidates"], paths["excluded"]), (1, len(failures))
            )
            summary = read_summary(paths["json"])
            (verified,) = summary["candidates"]
            self.assertEqual(verified["run_id"], "full")
            self.assertEqual(
                verified["mmstar_coverage"],
                {
                    "subset_counts": dict.fromkeys(MMSTAR_SUBSETS, 250),
                    "prediction_review_identities_match": True,
                },
            )
            excluded = {row["run_path"]: row["reason"] for row in summary["excluded"]}
            for problem, expected in failures.items():
                self.assertIn(expected, excluded[problem])

            legacy = document(candidate("old-bbh"))
            legacy["schema_version"] = "1.0"
            legacy["candidates"].append(
                candidate(
                    "old-mmstar",
                    benchmark="mmstar",
                    framework="evalscope",
                    tasks=6,
                    effective_samples=1500,
                )
            )
            legacy["excluded"].append(
                {"source": "old", "run_path": "failed", "reason": "failed run"}
            )
            legacy_path = Path(td) / "legacy.json"
            _write_json(legacy_path, legacy)
            self.assertEqual(read_summary(legacy_path), legacy)
            self.assertNotIn("## mmstar /", render_markdown(legacy))
            rewritten = read_summary(
                write_summary(legacy, Path(td) / "rewritten")["json"]
            )
            self.assertEqual(rewritten["schema_version"], "1.1")
            self.assertEqual(
                [row["run_id"] for row in rewritten["candidates"]], ["old-bbh"]
            )
            self.assertEqual(len(rewritten["excluded"]), 2)
            with self.assertRaisesRegex(
                ValueError, "requires Summary schema_version 1.1"
            ):
                validate_summary({**summary, "schema_version": "1.0"})
            with self.assertRaisesRegex(ValueError, "coverage evidence is missing"):
                validate_summary({**legacy, "schema_version": "1.1"})
            process = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "merge_summaries.py"),
                    paths["json"],
                    str(legacy_path),
                    "--output-dir",
                    str(Path(td) / "merged"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            merged = read_summary(json.loads(process.stdout)["json"])
            self.assertEqual(
                {row["run_id"] for row in merged["candidates"]}, {"full", "old-bbh"}
            )
            rejected = {row["run_path"]: row["reason"] for row in merged["excluded"]}
            self.assertIn(
                "regenerate the Summary from the original run archive",
                rejected["old-mmstar"],
            )
            self.assertEqual(rejected["failed"], "failed run")
            coverage = verified["mmstar_coverage"]
            for bad_value in (
                {},
                {**coverage, "prediction_review_identities_match": False},
                {
                    **coverage,
                    "subset_counts": {**coverage["subset_counts"], "math": 249},
                },
            ):
                with (
                    self.subTest(bad_value=bad_value),
                    self.assertRaisesRegex(ValueError, "coverage evidence"),
                ):
                    document({**verified, "mmstar_coverage": bad_value})

    def test_cli_groups_known_conditions_and_retains_unknown_runs_through_merge(self):
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td)
            root = workspace / "archive"
            write_comparison_run(root / "first", "MLU", "vLLM 0.11", accuracy=0.81)
            write_comparison_run(
                root / "another-platform", "MUSA", "vLLM 0.28", accuracy=0.75
            )
            write_comparison_run(
                root / "latest", "MLU", "vLLM 0.11", accuracy=0.52, hour=9
            )
            write_comparison_run(
                root / "other-version", "MLU", "vLLM 0.12", accuracy=0.62
            )
            write_comparison_run(
                root / "sampling", "MLU", "vLLM 0.11", accuracy=0.43, temperature=0.8
            )
            write_comparison_run(
                root / "parallel", "MLU", "vLLM 0.11", accuracy=0.32, tp=2
            )
            write_comparison_run(
                root / "context",
                "MLU",
                "vLLM 0.11",
                accuracy=0.61,
                context_length=16384,
            )
            write_comparison_run(
                root / "batch", "MLU", "vLLM 0.11", accuracy=0.58, eval_batch_size=4
            )
            write_comparison_run(
                root / "old-a", "MLU", "", accuracy=0.30, verified=False
            )
            write_comparison_run(
                root / "old-b", "MLU", "", accuracy=0.40, verified=False, hour=10
            )
            paths = summarize_cli(root)
            self.assertEqual((paths["candidates"], paths["excluded"]), (10, 0))
            summary = read_summary(paths["json"])
            legacy = copy.deepcopy(summary)
            legacy["candidates"] = [
                row for row in legacy["candidates"] if row["run_id"] == "first"
            ]
            legacy["candidates"][0]["protocol"]["conditions"]["version"] = 2
            legacy_path = workspace / "old-summary.json"
            _write_json(legacy_path, legacy)
            process = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "merge_summaries.py"),
                    str(legacy_path),
                    paths["json"],
                    "--output-dir",
                    str(workspace / "merged"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            for outputs in (paths, json.loads(process.stdout)):
                self.assertEqual(outputs["candidates"], 10)
                output = Path(outputs["markdown"]).read_text(encoding="utf-8")
                self.assertEqual(output.count("## mmstar /"), 6)
                self.assertIn("| Original model | MLU | MUSA |", output)
                for score in ("52", "75", "62", "43", "32", "61", "58", "30", "40"):
                    self.assertIn(f"[{score}.0000]", output)
                self.assertNotIn("[81.0000]", output)
                self.assertIn("Superseded: first", output)
                self.assertNotIn("Superseded: old", output)
                for label in (
                    "Temperature = 0.8",
                    "Tensor parallel size = 2",
                    "Service context = 16384",
                    "Comparison unverified",
                    "Backend version = vLLM 0.28",
                    "Evaluation batch size = 4",
                    "Declared model revision = " + "a" * 40,
                ):
                    self.assertIn(label, output)

    def test_cli_does_not_replace_unpinned_or_custom_weight_runs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            custom_value = "/internal/secret-fixture/settings"
            for index, accuracy in enumerate((0.71, 0.72)):
                write_comparison_run(
                    root / f"unpinned-{index}",
                    "MLU",
                    "vLLM",
                    revision=None,
                    accuracy=accuracy,
                    hour=8 + index,
                )
                write_comparison_run(
                    root / f"custom-{index}",
                    "MLU",
                    "vLLM",
                    accuracy=accuracy + 0.10,
                    hour=8 + index,
                    backend_parameters={
                        "extra_args": ["--hf-overrides", custom_value],
                        "chat_template": custom_value,
                    },
                )
            paths = summarize_cli(root)
            self.assertEqual((paths["candidates"], paths["excluded"]), (4, 0))
            output = Path(paths["markdown"]).read_text(encoding="utf-8")
            for score in ("71", "72", "81", "82"):
                self.assertIn(f"[{score}.0000]", output)
            self.assertIn("model weight identity (no pinned artifact revision)", output)
            self.assertIn("custom chat template, custom backend arguments", output)
            self.assertNotIn("Superseded:", output)
            self.assertNotIn(custom_value, output)
            self.assertNotIn(
                custom_value, Path(paths["json"]).read_text(encoding="utf-8")
            )

    def test_cli_uses_evalscope_dataset_source_and_hides_independent_tokenizer_paths(
        self,
    ):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            write_comparison_run(root / "modelscope", "MLU", "vLLM", accuracy=0.51)
            write_comparison_run(
                root / "huggingface",
                "MLU",
                "vLLM",
                accuracy=0.52,
                dataset_hub="huggingface",
            )
            for index in (1, 2):
                write_comparison_run(
                    root / f"override-{index}",
                    "MLU",
                    "vLLM",
                    accuracy=(60 + index) / 100,
                    tokenizer_override=f"/internal/override-{index}",
                )
                write_comparison_run(
                    root / f"unpinned-dataset-{index}",
                    "MLU",
                    "vLLM",
                    accuracy=(70 + index) / 100,
                    dataset_snapshot=None,
                )
            paths = summarize_cli(root)
            self.assertEqual((paths["candidates"], paths["excluded"]), (6, 0))
            output = Path(paths["markdown"]).read_text(encoding="utf-8")
            self.assertEqual(output.count("## mmstar /"), 4)
            for score in ("51", "52", "61", "62", "71", "72"):
                self.assertIn(f"[{score}.0000]", output)
            self.assertNotIn("Superseded:", output)
            self.assertIn("Dataset hub = huggingface", output)
            self.assertIn("Dataset hub = modelscope", output)
            self.assertIn("independent tokenizer identity", output)
            self.assertIn(
                "Missing evidence for Declared dataset snapshot revision", output
            )
            self.assertNotIn("/internal/", output)
            self.assertNotIn(
                "/internal/", Path(paths["json"]).read_text(encoding="utf-8")
            )

    def test_accuracy_only_ratio_is_multiplied_by_100(self):
        output = render_markdown(
            document(
                candidate(metrics={"accuracy": {"value": 77.123456, "unit": "percent"}})
            )
        )
        self.assertIn("77.123456", output)
        self.assertNotIn("7712.", output)
        self.assertIn("source unit: percent", output)

    def test_invalid_values_shapes_and_paths_rejected(self):
        invalid = [
            {"metrics": {"accuracy": {"value": float("nan")}}},
            {"metrics": {"accuracy": {"value": float("inf")}}},
            {"metrics": {"accuracy": {"value": True}}},
            {"metrics": {"accuracy": {"value": "0.5"}}},
            {"metrics": {"accuracy": {"value": 1.5}}},
            {"metrics": {"accuracy": {"value": 0.5, "stderr": False}}},
            {"metrics": {"accuracy": {"value": 0.5, "unit": ""}}},
            {"outcome": "failed"},
            {"formal": False},
            {"cleanup": "dirty"},
            {"run_id": "model-smoke-test"},
            {"protocol": {"limit": 1}},
            {"protocol": {"execution": {"mode": "smoke"}}},
            {"tasks": 23},
            {"effective_samples": 5760},
            {"finished_at": "2026-10-25T12:00:00"},
            {"origins": [{"source": "x", "run_path": "../outside"}]},
            {"origins": [{"source": "x", "run_path": "/absolute"}]},
        ]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                document(candidate(**changes))
        good = document(candidate())
        for key, value in [
            ("schema_version", "999"),
            ("candidates", {}),
            ("extra", True),
        ]:
            bad = copy.deepcopy(good)
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_summary(bad)

    def test_read_rejects_nan_and_duplicate_json_keys(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "invalid.json"
            for content in ['{"x": NaN}', '{"x": 1, "x": 2}']:
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_summary(path)

    def test_formal_filters_failed_dirty_smoke_limited_and_incomplete_bbh(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run = root / "run-1"
            for report in [
                {"outcome": "failed"},
                {"cleanup": "dirty"},
                {"run_id": "test-smoke-run"},
                {"tasks": 23},
                {"effective_samples": 5760},
            ]:
                with (
                    self.subTest(report=report),
                    patch(
                        "model_evaluation.summary.load_run",
                        return_value=fake_product(**report),
                    ),
                    self.assertRaises(ValueError),
                ):
                    candidate_from_run(run, root)
            for config in [
                {"evaluator": {"parameters": {"limit": 10}}},
                {"evaluator": {"execution": {"sample_limit": 1}}},
                {"selection": {"benchmark": "bbh-smoke"}},
                {"smoke_test": True},
            ]:
                self.assertIsNotNone(formal_reason(config, "normal-run"))
            self.assertIsNone(
                formal_reason({"evaluator": {"parameters": {"limit": None}}}, "normal")
            )

    def test_collect_uses_public_loader_and_reports_invalid_runs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            runs = [root / "run-1", root / "broken"]
            with (
                patch("model_evaluation.summary.iter_run_dirs", return_value=runs),
                patch(
                    "model_evaluation.summary.load_run",
                    side_effect=[fake_product(), ValueError("invalid product")],
                ) as loader,
                patch("model_evaluation.summary.run_identity", return_value=IDENTITY),
            ):
                collected = collect_results(root)
            self.assertEqual(loader.call_count, 2)
            self.assertEqual(len(collected["candidates"]), 1)
            self.assertIn("invalid product", collected["excluded"][0]["reason"])

    def test_local_links_relative_but_merge_never_claims_links(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            root = base / "results"
            run = root / "MLU" / "model" / "run-1"
            run.mkdir(parents=True)
            (run / "result.json").write_text("{}", encoding="utf-8")
            alias = base / "results-alias"
            alias.symlink_to(root, target_is_directory=True)
            original = document(
                candidate(
                    origins=[{"source": str(root), "run_path": "MLU/model/run-1"}]
                )
            )
            output = render_markdown(
                original, local_root=alias, output_dir=alias / "Summary"
            )
            self.assertIn("[run-1](../MLU/model/run-1/result.json)", output)
            merged = merge_documents([original, original], inputs=["one", "two"])
            self.assertNotIn("../MLU/model/run-1/result.json", render_markdown(merged))
            self.assertNotIn(
                "../MLU/model/run-1/result.json",
                render_markdown(merged, local_root=root, output_dir=root),
            )
            self.assertIn("run-1", render_markdown(merged))

    def test_same_date_outputs_never_overwrite(self):
        original = document(candidate())
        with tempfile.TemporaryDirectory() as td:
            first = write_summary(original, td)
            second = write_summary(original, td)
            self.assertNotEqual(first["json"], second["json"])
            self.assertEqual(read_summary(first["json"]), original)
            self.assertEqual(read_summary(second["json"]), original)
            self.assertEqual(Path(first["json"]).stem, Path(first["markdown"]).stem)
            self.assertEqual(Path(second["json"]).stem, Path(second["markdown"]).stem)
            self.assertTrue(Path(second["json"]).stem.endswith("_2"))
            self.assertIn("+08:00", original["generated_at"])

    def test_same_artifact_generated_ids_share_one_selected_cell(self):
        older = candidate("old", variant="generated-old")
        latest = candidate(
            "new",
            variant="generated-new",
            value=0.7,
            finished_at="2026-10-26T12:00:00+08:00",
        )
        original = document(older, latest)
        output = render_markdown(original)
        self.assertEqual(len(original["candidates"]), 2)
        self.assertIn("[70.0000](#run-", output)
        self.assertNotIn("[12.3457](#run-", output)
        self.assertIn("Superseded: old", output)

    def test_catalog_transform_enrichment_and_parameter_precedence(self):
        config = {
            "model": {"id": "generated-new", "source": {"ref": "org/Model-bf16"}},
            "backend": {"backend": {"adapter": "vllm"}},
            "benchmark": {
                "protocol": {"fewshot": 3},
                "dataset": {
                    "provider": "local",
                    "revision": "revision",
                    "local_path": "/server/data",
                },
            },
            "evaluator": {
                "framework": {"parameters": {"random_seed": 99, "request_seed": 7}},
                "parameters": {
                    "random_seed": 0,
                    "num_concurrent": 16,
                    "tool_root": "/server/framework",
                },
                "execution": {"mode": "formal", "num_concurrent": 32},
            },
        }
        catalog = [
            {
                "id": "catalog-id",
                "source": {"ref": "org/Model-bf16"},
                "metadata": {
                    "derived_from": {"ref": "org/Model"},
                    "transformation": {
                        "kind": "dequantize",
                        "output_dtype": "bfloat16",
                    },
                },
            }
        ]
        identity = dict(IDENTITY, model_ref="org/Model-bf16")
        with (
            tempfile.TemporaryDirectory() as td,
            patch(
                "model_evaluation.summary.load_run", return_value=fake_product(config)
            ),
            patch("model_evaluation.summary.run_identity", return_value=identity),
        ):
            root = Path(td).resolve() / "results"
            root.mkdir()
            alias = root.with_name("results-alias")
            alias.symlink_to(root, target_is_directory=True)
            row = candidate_from_run(alias / "run-1", alias, model_catalog=catalog)
            self.assertEqual(
                row["origins"], [{"source": str(root), "run_path": "run-1"}]
            )
            self.assertTrue(row["is_derived"])
            self.assertEqual(row["transformation"]["output_dtype"], "bfloat16")
            self.assertEqual(
                row["protocol"]["seeds"], {"random_seed": 0, "request_seed": 7}
            )
            self.assertNotIn("/server", json.dumps(row["protocol"]))
            self.assertNotIn("num_concurrent", json.dumps(row["protocol"]))
            config["model"]["metadata"] = {"transformation": {"kind": "saved-original"}}
            saved = candidate_from_run(root / "run-1", root, model_catalog=catalog)
            self.assertEqual(saved["transformation"]["kind"], "saved-original")

    def test_merge_requires_at_least_two(self):
        with self.assertRaises(ValueError):
            merge_summaries(["only-one.json"])


if __name__ == "__main__":
    unittest.main()
