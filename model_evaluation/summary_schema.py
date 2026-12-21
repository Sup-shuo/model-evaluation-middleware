"""Portable, finite-number-only Summary JSON contract (no signatures or digests)."""

from __future__ import annotations

import copy
import re
from datetime import datetime
from pathlib import PurePosixPath

from model_evaluation.adapters.evaluator.evalscope.archived_mmstar import (
    full_subset_counts,
)
from model_evaluation.core.serialization import reject_non_finite
from model_evaluation.summary_conditions import COMPARISON_VERSION

SCHEMA_VERSION = "1.1"
GENERATOR = "model_evaluation.summary"
MISSING_MMSTAR_COVERAGE = "MMStar coverage evidence is missing; regenerate the Summary from the original run archive"
TEXT_FIELDS = (
    "run_id",
    "platform",
    "original_model",
    "model_ref",
    "variant",
    "benchmark",
    "framework",
    "backend",
    "finished_at",
)
CANDIDATE_FIELDS = set(TEXT_FIELDS) | {
    "metrics",
    "protocol",
    "tasks",
    "effective_samples",
    "origins",
    "outcome",
    "cleanup",
    "formal",
    "transformation",
    "is_derived",
}


def formal_reason(config, run_id):
    evaluator = config.get("evaluator")
    protocol = evaluator.get("protocol") if isinstance(evaluator, dict) else None
    if isinstance(protocol, dict) and protocol.get("purpose") == "diagnostic":
        return "diagnostic run"
    if isinstance(evaluator, dict):
        parameters = evaluator.get("parameters") or {}
        if parameters.get("execution_mode", "standard") != "standard":
            return "non-formal execution mode"
    if config.get("run_mode") in {"smoke", "limited", "diagnostic"}:
        return config["run_mode"] + " run"
    if re.search(r"(^|[-_])smoke($|[-_])", run_id, flags=re.I):
        return "smoke run"

    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                normalized = key.lower().replace("-", "_")
                if (
                    normalized in {"limit", "sample_limit", "max_samples"}
                    and child is not None
                ):
                    return "sample-limited run"
                if normalized in {"smoke", "smoke_test", "is_smoke"} and child:
                    return "smoke run"
                if (
                    normalized == "mode"
                    and isinstance(child, str)
                    and child.lower() == "smoke"
                ):
                    return "smoke run"
                found = visit(child)
                if found:
                    return found
        elif isinstance(value, list):
            for child in value:
                found = visit(child)
                if found:
                    return found
        return None

    reason = visit(config)
    if reason:
        return reason
    selection = config.get("selection") or {}
    for value in selection.values():
        if isinstance(value, str) and re.search(r"(^|[-_])smoke($|[-_])", value, re.I):
            return "smoke configuration"
    return None


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")


def _timestamp(value, label):
    _text(value, label)
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} must be an ISO timestamp") from exc
    if stamp.tzinfo is None:
        raise ValueError(f"{label} must include timezone")
    return stamp


def _count(value, label, nullable=False):
    if nullable and value is None:
        return
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")


def validate_candidate(row, *, allow_legacy_mmstar=False):
    if (
        not isinstance(row, dict)
        or row.keys() - {"mmstar_coverage"} != CANDIDATE_FIELDS
    ):
        raise ValueError("candidate has missing or unexpected fields")
    for key in TEXT_FIELDS:
        _text(row[key], key)
    _timestamp(row["finished_at"], "finished_at")
    if (
        row["outcome"] != "success"
        or row["cleanup"] != "clean"
        or row["formal"] is not True
    ):
        raise ValueError("candidate is not a formal success+clean run")
    if not isinstance(row["protocol"], dict):
        raise ValueError("protocol must be an object")
    if formal_reason(row["protocol"], row["run_id"]):
        raise ValueError("candidate describes a smoke or sample-limited run")
    if "conditions" in row["protocol"]:
        conditions = row["protocol"]["conditions"]
        if (
            not isinstance(conditions, dict)
            or conditions.keys() - {"version"}
            != {"alignment", "platform", "artifact", "unknown"}
            or (
                "version" in conditions
                and conditions["version"] not in (2, COMPARISON_VERSION)
            )
            or any(
                not isinstance(conditions[key], dict)
                for key in ("alignment", "platform", "artifact")
            )
            or not isinstance(conditions["unknown"], list)
            or any(
                not isinstance(item, str) or not item for item in conditions["unknown"]
            )
        ):
            raise ValueError("invalid comparison conditions")
        alignment = conditions["alignment"]
        if (
            row["benchmark"].lower() == "mmstar"
            and alignment.get("Answer scoring version") == 3
            and alignment.get("Quality gate passed") is not True
        ):
            raise ValueError(
                "MMStar v3 requires a passed quality gate from the original archive"
            )
        evaluation = alignment.get("Evaluation protocol")
        if isinstance(evaluation, dict) and evaluation.get("purpose") == "diagnostic":
            raise ValueError("diagnostic runs cannot be formal candidates")
        if "Execution mode" in alignment:
            if alignment["Execution mode"] != "standard":
                raise ValueError("non-formal execution mode")
            batch = alignment.get("Evaluation batch size")
            if type(batch) is not int or batch < 1:
                raise ValueError("standard execution requires a positive batch size")
    if not isinstance(row["transformation"], dict):
        raise ValueError("transformation must be an object")
    if type(row["is_derived"]) is not bool:
        raise ValueError("is_derived must be boolean")
    _count(row["tasks"], "tasks")
    _count(row["effective_samples"], "effective_samples", nullable=True)
    if row["benchmark"].lower() == "bbh":
        if row["tasks"] != 24 or row["effective_samples"] != 5761:
            raise ValueError("BBH requires 24 tasks and 5761 effective samples")
    if row["benchmark"].lower() == "mmstar":
        if "mmstar_coverage" not in row:
            if not allow_legacy_mmstar:
                raise ValueError(MISSING_MMSTAR_COVERAGE)
        else:
            expected = full_subset_counts()
            coverage = row["mmstar_coverage"]
            if (
                not isinstance(coverage, dict)
                or coverage.keys()
                != {"subset_counts", "prediction_review_identities_match"}
                or coverage["prediction_review_identities_match"] is not True
                or not isinstance(coverage["subset_counts"], dict)
                or any(
                    type(count) is not int
                    for count in coverage["subset_counts"].values()
                )
                or coverage["subset_counts"] != expected
                or row["framework"] != "evalscope"
                or row["tasks"] != len(expected)
                or row["effective_samples"] != sum(expected.values())
            ):
                raise ValueError(
                    "invalid MMStar coverage evidence; expected six paired subsets with 250 samples each"
                )
    elif "mmstar_coverage" in row:
        raise ValueError("MMStar coverage requires an MMStar benchmark")
    metrics = row["metrics"]
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("metrics must be a nonempty object")
    for name, metric in metrics.items():
        _text(name, "metric name")
        if not isinstance(metric, dict) or "value" not in metric:
            raise ValueError("metric must contain value")
        if set(metric) - {"value", "stderr", "higher_is_better", "unit"}:
            raise ValueError("metric contains unsupported fields")
        if type(metric["value"]) not in (int, float):
            raise ValueError("metric value must be numeric, not boolean")
        if "stderr" in metric and type(metric["stderr"]) not in (int, float):
            raise ValueError("stderr must be numeric")
        if (
            "higher_is_better" in metric
            and type(metric["higher_is_better"]) is not bool
        ):
            raise ValueError("higher_is_better must be boolean")
        if "unit" in metric:
            _text(metric["unit"], "metric unit")
        if name == "accuracy" and metric.get("unit", "ratio") == "ratio":
            if not 0 <= metric["value"] <= 1:
                raise ValueError("ratio accuracy must be in [0, 1]")
    origins = row["origins"]
    if not isinstance(origins, list) or not origins:
        raise ValueError("origins must be a nonempty list")
    for origin in origins:
        if not isinstance(origin, dict) or set(origin) != {"source", "run_path"}:
            raise ValueError("invalid origin")
        _text(origin["source"], "origin.source")
        _text(origin["run_path"], "origin.run_path")
        path = PurePosixPath(origin["run_path"])
        if path.is_absolute() or ".." in path.parts or "\\" in origin["run_path"]:
            raise ValueError("run_path must be confined and relative")
    reject_non_finite(row)
    return row


def validate_summary(document):
    required = {
        "schema_version",
        "generator",
        "generated_at",
        "source",
        "candidates",
        "excluded",
    }
    if not isinstance(document, dict) or set(document) != required:
        raise ValueError("Summary has missing or unexpected fields")
    version = document["schema_version"]
    if version not in ("1.0", SCHEMA_VERSION):
        raise ValueError("unsupported Summary schema_version")
    _text(document["generator"], "generator")
    _timestamp(document["generated_at"], "generated_at")
    source = document["source"]
    if not isinstance(source, dict) or set(source) != {"kind", "inputs"}:
        raise ValueError("invalid Summary source")
    if source["kind"] not in {"local-results", "merged-summaries"}:
        raise ValueError("invalid source kind")
    if not isinstance(source["inputs"], list) or not source["inputs"]:
        raise ValueError("source.inputs must be nonempty")
    for item in source["inputs"]:
        _text(item, "source input")
    if not isinstance(document["candidates"], list) or not isinstance(
        document["excluded"], list
    ):
        raise ValueError("candidates and excluded must be arrays")
    for row in document["candidates"]:
        validate_candidate(row, allow_legacy_mmstar=version == "1.0")
        if version == "1.0" and "mmstar_coverage" in row:
            raise ValueError("mmstar_coverage requires Summary schema_version 1.1")
    for row in document["excluded"]:
        if not isinstance(row, dict) or set(row) != {"source", "run_path", "reason"}:
            raise ValueError("invalid excluded record")
        for name in row:
            _text(row[name], "excluded." + name)
    reject_non_finite(document)
    return document


def summary_for_output(document):
    """Convert readable legacy summaries to the current output contract."""
    validate_summary(document)
    if document["schema_version"] == SCHEMA_VERSION:
        return document
    candidates, excluded = [], list(document["excluded"])
    for row in document["candidates"]:
        if row["benchmark"].lower() == "mmstar":
            for origin in row["origins"]:
                exclusion = {**origin, "reason": MISSING_MMSTAR_COVERAGE}
                if exclusion not in excluded:
                    excluded.append(exclusion)
        else:
            candidates.append(row)
    return {
        **document,
        "schema_version": SCHEMA_VERSION,
        "candidates": candidates,
        "excluded": excluded,
    }


def deduplicate(candidates):
    """Same (platform, run_id) must have identical content; merge origins only."""
    by_identity = {}
    for supplied in candidates:
        row = copy.deepcopy(validate_candidate(supplied))
        key = (row["platform"], row["run_id"])
        previous = by_identity.get(key)
        if previous is None:
            by_identity[key] = row
            continue
        left = {k: v for k, v in previous.items() if k != "origins"}
        right = {k: v for k, v in row.items() if k != "origins"}
        if left != right:
            left_evidence = (left["protocol"].get("conditions") or {}).get(
                "version"
            ) == COMPARISON_VERSION
            right_evidence = (right["protocol"].get("conditions") or {}).get(
                "version"
            ) == COMPARISON_VERSION
            for record in (left, right):
                record["protocol"] = {
                    k: v for k, v in record["protocol"].items() if k != "conditions"
                }
            if left != right or left_evidence == right_evidence:
                raise ValueError(f"conflicting content for platform/run_id: {key!r}")
            if right_evidence:
                previous["protocol"] = row["protocol"]
        for origin in row["origins"]:
            if origin not in previous["origins"]:
                previous["origins"].append(origin)
        previous["origins"].sort(key=lambda x: (x["source"], x["run_path"]))
    return [by_identity[key] for key in sorted(by_identity)]
