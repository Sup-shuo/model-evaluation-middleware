#!/usr/bin/env python3
"""Recompute MMStar scores from a completed Run Result without running EvalScope."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_evaluation.adapters.binding.evalscope.impl import _basis
from model_evaluation.adapters.evaluator.evalscope.archived_mmstar import (
    full_subset_counts,
    published_evidence,
)
from model_evaluation.adapters.evaluator.evalscope.completeness import (
    validate_completeness,
)
from model_evaluation.adapters.evaluator.evalscope.impl import (
    _mmstar_service_capacity,
    _report_rows,
)
from model_evaluation.adapters.evaluator.evalscope.mmstar_cli import VERSION
from model_evaluation.adapters.evaluator.evalscope.mmstar_scores import (
    audit_metadata,
    projection,
    quality_gate,
    reconcile,
)
from model_evaluation.core.errors import ModelEvalError, ResultProductError
from model_evaluation.core.run_mode import execution_scope
from model_evaluation.results import load_run
from model_evaluation.sdk.jsonutil import loads
from model_evaluation.sdk.runtime import AdapterError
from model_evaluation.summary_conditions import (
    comparison_blockers,
    comparison_conditions,
)


def _require(condition, message):
    if not condition:
        raise ResultProductError(message)


def _recorded_task(config, result):
    benchmark, evaluator = config["benchmark"], config["evaluator"]
    # The frozen Specs supply the same binding inputs; the original opaque
    # fingerprint is recorded in result.json, not regenerated without a dataset.
    basis = _basis(benchmark, {}, evaluator)
    metadata = result.get("metadata") or {}
    stats = metadata.get("mmstar_answer_protocol")
    _require(
        basis["task_id"] == metadata.get("task_id") == "mm_star"
        and metadata.get("metric_namespace") == "canonical"
        and isinstance(metadata.get("protocol_fingerprint"), str)
        and metadata["protocol_fingerprint"]
        and isinstance(stats, dict)
        and stats.get("protocol") == basis["mmstar_answer_protocol"],
        "missing or inconsistent bound MMStar protocol in result.json and config/run_config.json",
    )
    scope = execution_scope(config)
    _require(
        "sample_limit" not in config or config["sample_limit"] == scope["sample_limit"],
        "published sample limit disagrees with the effective evaluator configuration",
    )
    policy = basis["protocol"]["evalscope_result_validation"]
    _require(
        policy.get("require_images") is True,
        "the bound completeness policy must require images",
    )
    task = {
        "metrics": basis["metric_contract"],
        "metadata": {
            "mmstar_answer_protocol": basis["mmstar_answer_protocol"],
            "evalscope_dataset_args": basis["dataset_args"],
            "evalscope_result_validation": {
                **policy,
                "sample_limit": scope["sample_limit"],
            },
        },
    }
    return task, scope, stats


def _capacity(run, config, recorded):
    backend = config["backend"]
    ownership = backend["management"]["mode"]
    keys = ("service_context_length", "service_context_length_evidence")
    if any(key in recorded for key in keys):
        evidence = recorded.get(keys[1])
        _require(
            isinstance(evidence, str) and evidence,
            "incomplete published context length evidence",
        )
        capacity = _mmstar_service_capacity(
            {
                "context_length": recorded.get(keys[0]),
                "ownership": ownership,
                "metadata": {"context_length_evidence": evidence},
            },
            "RESULT_INVALID",
        )
        return capacity, ["result.json#/metadata/mmstar_answer_protocol"]

    # Older managed vLLM runs did not publish the capacity alongside their
    # score. Require the explicit frozen value and corroboration by vLLM itself.
    configured = (backend.get("parameters") or {}).get("max_model_len")
    _require(
        ownership == "managed"
        and backend["backend"]["adapter"] == "vllm"
        and run.terminal()["cleanup"]["backend"].get("status") == "clean"
        and type(configured) is int
        and configured > 0,
        "missing published context length evidence; no explicitly configured managed vLLM capacity",
    )
    path = run.root / "logs" / "backend.log"
    _require(
        not path.parent.is_symlink() and not path.is_symlink() and path.is_file(),
        "missing managed vLLM startup evidence in logs/backend.log",
    )
    pattern = re.compile(r"\bmodel\.py:\d+\]\s+Using max model len (\d+)\s*$")
    with path.open(encoding="utf-8") as stream:
        logged = {int(match[1]) for line in stream if (match := pattern.search(line))}
    _require(
        logged == {configured},
        "managed vLLM startup context does not match the frozen configuration",
    )
    return (configured, "managed_vllm_startup_log"), [
        "config/run_config.json",
        "logs/backend.log",
    ]


def _generation_statistics(predictions, budget):
    lengths = []
    budget_stops = 0
    budget_stop_tokens = 0
    for prediction in predictions.values():
        output_tokens = prediction.output_tokens
        lengths.append(output_tokens)
        if prediction.reason == "max_tokens":
            budget_stops += 1
            budget_stop_tokens += output_tokens
    total = sum(lengths)
    return {
        "max_tokens_per_sample": budget,
        "output_tokens_total": total,
        "output_tokens_median": median(lengths),
        "budget_stop_count": budget_stops,
        "budget_stop_sample_share": budget_stops / len(lengths),
        "budget_stop_output_tokens": budget_stop_tokens,
        "budget_stop_output_token_share": budget_stop_tokens / total if total else None,
    }


def _matching_requests(root, count, protocol, generation):
    path = root / "logs" / "evaluation.log"
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        return False
    marker = "MMSTAR_REQUEST_AUDIT "
    with path.open(encoding="utf-8", errors="replace") as stream:
        reports = [
            json.JSONDecoder().raw_decode(line.split(marker, 1)[1].strip())[0]
            for line in stream
            if marker in line
        ]
    expected = {**generation, "max_tokens": protocol["max_tokens"]}
    if "thinking_mode" in protocol:
        expected["enable_thinking"] = protocol["thinking_mode"] == "enabled"
    return reports == [
        {
            "http_attempts": count,
            "unreadable": 0,
            "peak_client_inflight": 1,
            "profiles": [{"parameters": expected, "attempts": count}],
        }
    ]


def rescore(path, *, max_budget_exhausted_rate=None, min_parseable_rate=None):
    run = load_run(path)
    _require(
        run.outcome == "success" and run.terminal()["cleanup"]["status"] == "clean",
        "offline rescoring requires a successful, clean Run Result",
    )
    result = run.result()
    _require(
        (result["benchmark"], result["framework"]) == ("mmstar", "evalscope"),
        "Run Result is not MMStar with EvalScope",
    )
    runtime = run.runtime()
    facts = runtime["runtime_versions"]["evaluator"].get("facts") or {}
    _require(
        facts.get("framework_version") == VERSION,
        f"expected recorded EvalScope version {VERSION}",
    )

    config = runtime["run_config"]
    task, scope, recorded = _recorded_task(config, result)
    capacity, capacity_paths = _capacity(run, config, recorded)
    raw, files = published_evidence(run)
    rows, details = _report_rows(loads(raw.read_text(encoding="utf-8")))
    protocol, project = projection(task, capacity[0])
    records = validate_completeness(
        run.root, task, rows, details, project, sample_files=files
    )
    accuracy, subsets, stats = reconcile(protocol, records, rows, details, capacity)
    native = rows[0]["score"]
    native_subsets = {row["subset_name"]: row["score"] for row in details}

    published = (result.get("breakdowns") or {}).get("summary") or {}
    _require(
        result["metrics"] == {"accuracy": {"value": accuracy}}
        and published.get("native_metrics") == {"mean_acc": {"value": native}},
        "published canonical or EvalScope native summary score disagrees with the evidence",
    )
    tasks = run.metrics.tasks()
    _require(
        len(tasks) == len(details), "published subset count disagrees with the evidence"
    )
    for row in details:
        subset, count = row["subset_name"], row["num"]
        detail = tasks.get(f"mm_star/default/{subset}") or {}
        _require(
            detail.get("metrics") == {"accuracy": {"value": subsets[subset]}}
            and detail.get("sample_count") == {"original": count, "effective": count},
            f"published subset score or sample count disagrees with the evidence: {subset}",
        )
    legacy = capacity[1] == "managed_vllm_startup_log"
    newer_fields = {
        "service_context_length",
        "service_context_length_evidence",
        "max_input_tokens",
    }
    _require(
        all(
            recorded.get(key) == value
            for key, value in stats.items()
            if not (legacy and key in newer_fields and key not in recorded)
        ),
        "published MMStar answer or capacity statistics disagree with the evidence",
    )

    parameters = dict(config["evaluator"].get("parameters") or {})
    audit = audit_metadata(records, stats, parameters)
    metadata = result["metadata"]
    if "quality_gate" in audit:
        _require(
            isinstance(metadata.get("quality_gate"), dict)
            and type(metadata["quality_gate"].get("passed")) is bool,
            "missing or invalid published MMStar quality_gate",
        )
    for key in ("parse_audit", "response_audit", "quality_gate"):
        if key in metadata:
            expected = audit.get(key)
            if key == "response_audit" and isinstance(metadata[key], dict):
                # Preserve older reports without weakening checks on recorded fields.
                expected = expected.copy()
                for field in ("stop_at_limit_count", "periodic_tail_at_limit"):
                    if field not in metadata[key]:
                        del expected[field]
            _require(
                metadata[key] == expected,
                f"published {key} disagrees with the evidence",
            )
    # A reporting override may tighten acceptance but cannot undo an archived failure.
    configured_quality = audit.get("quality_gate", {}).get("passed")
    overrides = {
        name: value
        for name, value in (
            ("max_budget_exhausted_rate", max_budget_exhausted_rate),
            ("min_parseable_rate", min_parseable_rate),
        )
        if value is not None
    }
    if overrides:
        audit["quality_gate"] = quality_gate(
            stats, parameters, reporting_overrides=overrides
        )

    unified = {
        i: p._replace(answer=p.unified_answer)
        for i, p in records["predictions"].items()
    }
    unified_score, unified_subsets, unified_stats = reconcile(
        protocol, {**records, "predictions": unified}, rows, details, capacity
    )
    valid = unified_stats["answered"]
    stops = unified_stats["max_tokens"]
    count = unified_stats["total"]

    terminal = run.terminal()
    elapsed = (
        datetime.fromisoformat(terminal["finished_at"])
        - datetime.fromisoformat(terminal["started_at"])
    ).total_seconds()
    params = config["evaluator"].get("parameters", {})
    generation = {
        k: params.get(k, v)
        for k, v in {"seed": 42, "temperature": 0.0, "top_p": 1.0, "top_k": 1}.items()
    }
    model = config["model"]
    origin = (model.get("metadata") or {}).get("derived_from")
    release = origin.get("ref") if isinstance(origin, dict) else None

    def relative(artifact):
        return artifact.relative_to(run.root).as_posix()

    return {
        "run_id": run.run_id,
        **scope,
        "sample_count": stats["total"],
        "prediction_review_identities_match": True,
        "published_scores_match": True,
        "configured_quality_passed": configured_quality,
        "run_elapsed_seconds": elapsed,
        "requests_match": (
            _matching_requests(run.root, count, protocol, generation)
            if protocol["version"] == 3
            else None
        ),
        "conditions": comparison_conditions(
            config,
            runtime["runtime_versions"],
            metadata,
            result["framework"],
            config["backend"]["backend"]["adapter"],
            result["benchmark"],
            is_derived=bool(
                origin or (model.get("metadata") or {}).get("transformation")
            ),
        ),
        "comparison_key": {
            "release": release or model.get("source", {}).get("ref"),
            "dataset_revision": config["benchmark"]["dataset"].get("revision"),
            "protocol": protocol,
            "context": capacity[0],
            "generation": generation,
        },
        "unified_rescore": {
            "accuracy": unified_score,
            "subsets": unified_subsets,
            "answered": valid,
            "budget_stops": stops,
            "quality_passed": valid * 100 >= 95 * count and stops * 100 <= count,
            "mean_output_tokens": sum(p.output_tokens for p in unified.values())
            / count,
        },
        "canonical": {"accuracy": accuracy, "subsets": subsets},
        "evalscope_native": {"mean_acc": native, "subsets": native_subsets},
        "answer_statistics": stats,
        **audit,
        "generation_statistics": _generation_statistics(
            records["predictions"], protocol["max_tokens"]
        ),
        "evidence": {
            "run_config": "config/run_config.json",
            "runtime_versions": "config/runtime_versions.json",
            "published_result": "result.json",
            "published_breakdowns": "metrics.json",
            "context": capacity_paths,
            "raw_report": relative(raw),
            **{
                kind: [relative(artifact) for artifact in paths]
                for kind, paths in files.items()
            },
        },
    }


def _full_hits(subsets):
    counts = full_subset_counts()
    _require(
        isinstance(subsets, dict) and subsets.keys() == counts.keys(),
        "expected all official MMStar subsets",
    )
    hits = 0
    for name, count in counts.items():
        value = subsets[name]
        _require(
            type(value) in (int, float)
            and 0 <= value <= 1
            and round(value * count) / count == value,
            f"invalid MMStar subset accuracy for {name}",
        )
        hits += round(value * count)
    return hits


def compare_full_reports(current, baseline):
    key = current["comparison_key"]
    _require(
        key == baseline["comparison_key"]
        and key["release"]
        and key["dataset_revision"]
        and key["protocol"]["version"] == 3,
        "a matching release, dataset, v3 protocol, context and generation settings are required",
    )
    for report in (current, baseline):
        _require(
            report["run_mode"] == "full"
            and report["sample_count"] == 1500
            and report.get("sample_limit") is None
            and report["requests_match"] is True
            and report["unified_rescore"]["quality_passed"] is True,
            "comparison requires two quality-checked full MMStar runs with matching request audits",
        )
    result = {}
    for metric in ("unified_rescore", "evalscope_native"):
        hits, ref = (_full_hits(r[metric]["subsets"]) for r in (current, baseline))
        _require(ref > 0, "relative error is undefined for a zero baseline")
        result[metric] = {
            "hits": hits,
            "baseline_hits": ref,
            "relative_error": (hits - ref) / ref,
            "passed": 20 * abs(hits - ref) <= ref,
        }
    within = all(v["passed"] for v in result.values())
    blockers = comparison_blockers(
        current.get("conditions"), baseline.get("conditions")
    )
    quality = all(
        report.get("configured_quality_passed") is True
        and isinstance(report.get("quality_gate"), dict)
        and report["quality_gate"].get("passed") is True
        for report in (current, baseline)
    )
    result.update(
        quality_passed=quality,
        comparable=not blockers,
        comparison_blockers=blockers,
        within_tolerance=within,
        passed=quality and not blockers and within,
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="the published Run Result directory")
    parser.add_argument(
        "--max-budget-exhausted-rate",
        type=float,
        help="maximum share of max_tokens stops, including answered samples",
    )
    parser.add_argument(
        "--min-parseable-rate", type=float, help="minimum share of canonical answers"
    )
    parser.add_argument(
        "--baseline", type=Path, help="Compare to a matching full MMStar reference run"
    )
    args = parser.parse_args(argv)
    try:
        limits = {
            "max_budget_exhausted_rate": args.max_budget_exhausted_rate,
            "min_parseable_rate": args.min_parseable_rate,
        }
        result = rescore(args.run_dir, **limits)
        if args.baseline:
            result["comparison"] = compare_full_reports(
                result, rescore(args.baseline, **limits)
            )
    except (ModelEvalError, AdapterError, OSError, ValueError) as exc:
        print(f"MMStar rescore failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
