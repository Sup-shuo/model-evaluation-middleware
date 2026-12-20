"""OpenAI chat transport with native pycocoevalcap scores."""

from pathlib import Path

from model_evaluation.sdk.coco_caption import (
    METRICS,
    audit_predictions,
    caption_lengths,
    read_manifest,
    segment_evidence,
)
from model_evaluation.sdk.http import normalize_http_base_url
from model_evaluation.sdk.jsonutil import dumps, loads
from model_evaluation.sdk.runtime import AdapterError


def requirements(i, c):
    return {
        "schema_version": "1.0",
        "requirements": [
            {
                "path": path,
                "op": "equals",
                "value": True,
                "message": f"Caption evaluation requires {path}",
            }
            for path in (
                "service.protocol.openai_chat",
                "service.generation",
                "evaluation_environment.python",
            )
        ],
    }


def _env(i):
    params = i.get("evaluation", {}).get("parameters", {})
    prepend = {}
    if "scorer_root" in params:
        prepend["PYTHONPATH"] = [params["scorer_root"]]
    if "java_home" in params:
        prepend["PATH"] = [str(Path(params["java_home"]) / "bin")]
    return {"prepend_path": prepend, "set": {"PYTHONDONTWRITEBYTECODE": "1"}}


def plan_preflight(i, c):
    runner = Path(__file__).with_name("runner.py").resolve()
    manifest = (i.get("task") or {}).get("metadata", {}).get("manifest", "")
    return {
        "result_format": "preflight_result",
        "process": {
            "schema_version": "1.0",
            "argv": ["python", str(runner), "--preflight", manifest],
            "env_patch": _env(i),
            "stdin": {"mode": "null"},
            "stdout": {"mode": "capture"},
            "stderr": {"mode": "capture"},
            "timeout_seconds": 60,
        },
    }


def plan_evaluate(i, c):
    service = i["service"]
    model = service["model"]["id"]
    task = i["task"]["metadata"]
    endpoint = service["protocols"].get("openai_chat", {}).get("url")
    if (
        not endpoint
        or service["auth"]["mode"] != "none"
        or service["ownership"] != "managed"
    ):
        raise AdapterError(
            "COMPATIBILITY_ERROR",
            "COCO Caption requires a managed, unauthenticated chat service",
        )
    endpoint = normalize_http_base_url(endpoint)
    if (service.get("context_length") or 0) <= task["protocol"]["generation"][
        "max_tokens"
    ]:
        raise AdapterError(
            "COMPATIBILITY_ERROR", "Insufficient or unknown caption context length"
        )
    segment = c.get("service_segment")
    policy = task["protocol"].get("service_restart")
    if (policy is None) != (segment is None):
        raise AdapterError(
            "CONFIG_INVALID", "Caption restart policy and segment disagree"
        )
    if segment is not None:
        dimensions = i["task"]["execution"]["service_segments"]
        if dimensions["size"] != policy["max_samples"] or dimensions["samples"] != min(
            task["limit"] or 5000, 5000
        ):
            raise AdapterError(
                "CONFIG_INVALID", "Caption segment plan disagrees with task"
            )
        if (
            policy.get("max_tokens", service["context_length"])
            < service["context_length"]
        ):
            raise AdapterError(
                "CONFIG_INVALID", "Service token budget must cover one context"
            )
        task = dict(
            task, service_segment=segment, context_length=service["context_length"]
        )
    root = Path(i["output_root"]).resolve()
    runner = Path(__file__).with_name("runner.py").resolve()
    process = {
        "schema_version": "1.0",
        "argv": ["python", str(runner), str(root), endpoint, model, dumps(task)],
        "cwd": str(runner.parent),
        "env_patch": _env(i),
        "stdin": {"mode": "null"},
        "stdout": {"mode": "file", "path": str(i["log_path"])},
        "stderr": {"mode": "merge_stdout"},
        "timeout_seconds": 172800,
    }
    if segment is not None:
        process["metadata"] = {"service_segment": segment}
    return {"process": process, "raw_result_root": str(root)}


def normalize(i, c):
    root = Path(i["raw_result_root"])
    task = i["task"]
    meta = task["metadata"]
    service = i["service"]
    model = service["model"]["id"]
    raw = root / "scores.json"
    samples = root / "captions.jsonl"
    try:
        report = loads(raw.read_text(encoding="utf-8"))
        native = report["native"]
        rows = read_manifest(meta["manifest"])["rows"][: meta["limit"]]
        records = [
            loads(line) for line in samples.read_text(encoding="utf-8").splitlines()
        ]
        gate = audit_predictions(
            rows,
            records,
            dict(meta["protocol"]["generation"], model=model),
            protocol=meta["protocol"],
        )
        segments = segment_evidence(
            records, meta["protocol"], service["context_length"]
        )
        if (
            report["protocol"] != meta["protocol"]
            or report["model"] != model
            or report["points_multiplier"] != 100
            or report["quality_gate"] != gate
            or report.get("service_segments") != segments.get("service_segments")
            or set(native) != set(METRICS)
            or any(type(x) not in (float, int) or x < 0 for x in native.values())
        ):
            raise ValueError("caption result disagrees with task")
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        raise AdapterError("RESULT_INVALID", "Invalid COCO Caption evidence") from exc
    metrics = {
        k: {"value": v * 100, "higher_is_better": True, "unit": "points"}
        for k, v in native.items()
    }
    return {
        "schema_version": "1.0",
        **i["run_metadata"],
        "framework": "coco_caption",
        "metrics": metrics,
        "metadata": {
            "quality_gate": gate,
            "caption_mode": meta["protocol"].get("caption_mode", "native"),
            "caption_lengths": caption_lengths(records),
            **segments,
            "protocol_fingerprint": task["protocol_fingerprint"],
            "scorer_version": report.get("scorer_version"),
            "comparison_execution": {
                "service_context_length": service["context_length"]
            },
        },
        "raw_result": {"path": str(raw), "media_type": "application/json"},
        "sample_artifacts": [
            {"path": str(samples), "media_type": "application/x-ndjson"}
        ],
        "breakdowns": {
            "summary": {
                "id": task["task_id"],
                "kind": "task",
                "metric_namespace": "canonical",
                "metrics": metrics,
                "native_metrics": {k: {"value": v} for k, v in native.items()},
            },
            "groups": {},
            "tasks": {
                task["task_id"]: {
                    "metrics": metrics,
                    "sample_count": {"original": len(rows), "effective": len(records)},
                }
            },
        },
    }


def snapshot(i, c):
    return {"framework": "coco_caption", "scorer": "pycocoevalcap"}


OPERATIONS = {
    "requirements": requirements,
    "plan_preflight": plan_preflight,
    "plan_evaluate": plan_evaluate,
    "normalize": normalize,
    "snapshot": snapshot,
}
