"""Check evidence referenced by a published EvalScope MMStar run."""

import json
from functools import lru_cache

from model_evaluation import package_root
from model_evaluation.core.config.documents import load_yaml_document
from model_evaluation.core.errors import ResultProductError
from model_evaluation.sdk.evalscope_mmstar import answer_protocol, execution_batch
from model_evaluation.sdk.jsonutil import loads
from model_evaluation.sdk.runtime import AdapterError

from .completeness import validate_completeness
from .impl import _report_rows, _row_id
from .mmstar_scores import is_native_mmstar_row, projection, quality_gate, reconcile
from .predictions import sample_rows


@lru_cache(maxsize=1)
def _full_policy():
    preset = load_yaml_document(
        package_root() / "presets" / "benchmarks" / "mmstar.yaml"
    )
    return preset["protocol"]["evalscope_result_validation"]


def full_subset_counts():
    return dict(_full_policy()["subset_counts"])


def published_evidence(run):
    """Identify the published JSONL files by row structure rather than filename."""
    raw = []
    files = {"predictions": [], "reviews": []}
    seen = set()
    for artifact in run.artifacts():
        path = artifact.path
        if artifact.kind == "raw":
            raw.append(path)
            continue
        if path in seen:
            raise ResultProductError(
                f"duplicate published sample artifact: {path.name}"
            )
        seen.add(path)
        if path.suffix != ".jsonl":
            raise ResultProductError(
                f"expected a published JSONL sample artifact: {path.name}"
            )
        rows = sample_rows((path,), "sample")
        try:
            first = next(rows, (None, None, {}))[2]
        finally:
            rows.close()
        prediction, review = "model_output" in first, "sample_score" in first
        if prediction == review:
            raise ResultProductError(
                f"cannot identify published prediction/review artifact: {path.name}"
            )
        files["predictions" if prediction else "reviews"].append(path)
    if len(raw) != 1 or not all(files.values()):
        raise ResultProductError(
            "missing published raw report or paired sample artifacts (predictions and reviews)"
        )
    return raw[0], files


def verified_request_peak(root, count, protocol, generation, *, eval_batch_size=1):
    """Return the observed client peak only for a single matching request audit."""
    path = root / "logs" / "evaluation.log"
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        return None
    marker = "MMSTAR_REQUEST_AUDIT "
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            reports = [
                json.JSONDecoder().raw_decode(line.split(marker, 1)[1].strip())[0]
                for line in stream
                if marker in line
            ]
    except json.JSONDecodeError:
        return None
    if len(reports) != 1 or not isinstance(reports[0], dict):
        return None
    report = reports[0]
    peak = report.get("peak_client_inflight")
    # Worker slots are a ceiling. A short run need not occupy every slot.
    if type(peak) is not int or not 1 <= peak <= min(count, eval_batch_size):
        return None
    expected = {**generation, "max_tokens": protocol["max_tokens"]}
    if "thinking_mode" in protocol:
        expected["enable_thinking"] = protocol["thinking_mode"] == "enabled"
    if report != {
        "http_attempts": count,
        "unreadable": 0,
        "peak_client_inflight": peak,
        "profiles": [{"parameters": expected, "attempts": count}],
    }:
        return None
    profile = report["profiles"][0]
    counts = (
        report["http_attempts"],
        report["unreadable"],
        profile["attempts"],
    )
    if not all(type(n) is int for n in counts) or not _same_settings(
        profile["parameters"], expected
    ):
        return None
    return peak


def matching_requests(root, count, protocol, generation, *, eval_batch_size=1):
    return (
        verified_request_peak(
            root, count, protocol, generation, eval_batch_size=eval_batch_size
        )
        is not None
    )


def _same_settings(actual, expected):
    # JSON booleans must never stand in for numerical zero or one.
    return actual == expected and all(
        isinstance(actual[key], bool) == isinstance(value, bool)
        for key, value in expected.items()
    )


def _verify_recommended_sampling(config, protocol):
    generation = protocol["generation"]
    declaration = {
        "source": protocol["sampling_source"],
        "thinking_mode": protocol["thinking_mode"],
        **{k: v for k, v in generation.items() if k != "seed"},
    }
    declared = config["model"].get("metadata", {}).get("recommended_sampling")
    if not _same_settings(declared, declaration):
        raise ResultProductError(
            "Recommended sampling differs from the model declaration"
        )


def verify_execution_settings(config, metadata, protocol):
    """Reconstruct the requested generation and worker ceiling from frozen inputs."""
    parameters = config["evaluator"].get("parameters") or {}
    execution = metadata.get("comparison_execution") or {}
    if not isinstance(execution, dict):
        raise ResultProductError("Invalid MMStar comparison_execution")
    evaluator = execution.get("evaluator") or {}
    if not isinstance(evaluator, dict):
        raise ResultProductError("Invalid MMStar evaluator execution settings")
    explicit = "execution_mode" in parameters
    recommended = protocol.get("mmstar_standard") == "recommended"
    generation = protocol.get("generation") or {
        k: parameters.get(k, v)
        for k, v in {"seed": 42, "temperature": 0.0, "top_p": 1.0, "top_k": 1}.items()
    }
    if explicit != ("execution_mode" in evaluator) or (
        explicit and parameters["execution_mode"] != evaluator["execution_mode"]
    ):
        raise ResultProductError("MMStar execution_mode differs from configuration")
    if not explicit and not recommended:
        return generation, 1
    if recommended:
        _verify_recommended_sampling(config, protocol)
    if explicit:
        if protocol.get("version") != 3 or "recommended_concurrency" not in evaluator:
            raise ResultProductError(
                "MMStar execution modes require v3 and recorded service concurrency"
            )
        limit = evaluator["recommended_concurrency"]
        limits = {} if limit is None else {"recommended_concurrency": limit}
        try:
            requested, effective = execution_batch(parameters, limits)
        except AdapterError as exc:
            raise ResultProductError(str(exc)) from exc
    else:
        requested = effective = 1
    for key, value in (
        ("eval_batch_size", effective),
        ("requested_eval_batch_size", requested),
    ):
        if type(evaluator.get(key)) is not int or evaluator[key] != value:
            raise ResultProductError(f"MMStar requires recorded {key}={value}")
    capacity = (metadata.get("mmstar_answer_protocol") or {}).get(
        "service_context_length"
    )
    if (
        type(capacity) is not int
        or type(execution.get("service_context_length")) is not int
        or execution["service_context_length"] != capacity
    ):
        raise ResultProductError("MMStar requires matching service context lengths")
    if not _same_settings(
        execution.get("generation"),
        {**generation, "max_tokens": protocol["max_tokens"]},
    ):
        raise ResultProductError("MMStar sampling differs from the recorded generation")
    return generation, effective


def validate_full_run(run):
    """Verify formal MMStar coverage from the run's published artifacts."""
    policy = _full_policy()
    counts = full_subset_counts()
    raw, files = published_evidence(run)
    rows, details = _report_rows(loads(raw.read_text(encoding="utf-8")))
    if rows is details:  # Legacy flat reports list the aggregate and subsets together.
        rows = [
            row for row in details if not (row.get("subset_name") or row.get("subset"))
        ]
        details = [
            row for row in details if row.get("subset_name") or row.get("subset")
        ]
    if len(rows) != 1 or not all(
        is_native_mmstar_row(row) for row in (*rows, *details)
    ):
        raise ResultProductError(
            "MMStar raw report must identify the mm_star dataset and mean_acc metric in its aggregate and subsets"
        )
    tasks = run.metrics.tasks()
    expected = {}
    subsets = set()
    for index, detail in enumerate(details, 1):
        subset = detail.get("subset_name") or detail.get("subset")
        identity = _row_id(detail, index)
        if not isinstance(subset, str) or subset not in counts or subset in subsets:
            raise ResultProductError(
                f"unexpected or duplicate MMStar raw report subset: {subset!r}"
            )
        subsets.add(subset)
        expected[identity] = counts[subset]
    if len(expected) != len(counts) or tasks.keys() != expected.keys():
        raise ResultProductError(
            "MMStar published tasks must match the six official raw report subsets"
        )
    for identity, count in expected.items():
        if tasks[identity].get("sample_count", {}).get("effective") != count:
            raise ResultProductError(
                f"MMStar published task requires {count} effective samples: {identity}"
            )
    task = {"metadata": {"evalscope_result_validation": policy}}
    config = run.runtime()["run_config"]
    params = config["evaluator"].get("parameters", {})
    result = run.result()
    metadata = result.get("metadata") or {}
    recorded = metadata.get("mmstar_answer_protocol") or {}
    protocol = recorded.get("protocol") or {}
    project = None
    if (
        protocol.get("version") == 3
        or "mmstar_standard" in params
        or "execution_mode" in params
    ):
        if protocol != answer_protocol(params) or protocol.get("version") != 3:
            raise ResultProductError(
                "MMStar protocol differs from the configured standard"
            )
        generation, batch = verify_execution_settings(config, metadata, protocol)
        if (
            "execution_mode" in params
            or protocol.get("mmstar_standard") == "recommended"
        ) and not matching_requests(
            run.root, sum(counts.values()), protocol, generation, eval_batch_size=batch
        ):
            raise ResultProductError("MMStar requires matching request audits")
        task["metadata"]["mmstar_answer_protocol"] = protocol
        task["metrics"] = {
            "namespace": "canonical",
            "mapping": {"mean_acc": "accuracy"},
        }
        context = recorded.get("service_context_length")
        _, project = projection(task, context)
    records = validate_completeness(
        run.root,
        task,
        rows,
        details,
        project,
        sample_files=files,
    )
    if project:
        accuracy, _, stats = reconcile(
            protocol,
            records,
            rows,
            details,
            (context, recorded.get("service_context_length_evidence")),
        )
        gate = quality_gate(stats, params)
        if not gate["passed"] or gate != metadata.get("quality_gate"):
            raise ResultProductError(
                "MMStar quality gate is missing, failed or inconsistent with sample evidence"
            )
        if result["metrics"]["accuracy"]["value"] != accuracy:
            raise ResultProductError(
                "MMStar accuracy differs from paired sample evidence"
            )
    elif {
        "max_budget_exhausted_rate",
        "min_parseable_rate",
    } & params.keys() and "quality_gate" not in metadata:
        raise ResultProductError("missing configured MMStar quality gate")
    return {"subset_counts": counts, "prediction_review_identities_match": True}
