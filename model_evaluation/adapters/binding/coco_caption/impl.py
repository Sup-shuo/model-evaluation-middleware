"""Bind one explicit local split to the native COCO caption evaluator."""

import hashlib
import json

from model_evaluation.sdk.coco_caption import METRICS, SHORT_PROMPT, read_manifest
from model_evaluation.sdk.runtime import AdapterError


def _protocol(i):
    protocol = i["benchmark"].get("protocol", {})
    params = i["evaluation"].get("parameters", {})
    mode = params.get("caption_mode", "native")
    if (
        mode not in ("native", "short")
        or {"caption_mode", "service_restart"} & protocol.keys()
    ):
        raise AdapterError(
            "CONFIG_INVALID",
            "Set caption_mode (native or short) and service_restart in evaluator parameters",
        )
    if mode == "short":
        protocol = dict(protocol, caption_mode=mode, prompt=SHORT_PROMPT)
    if "service_restart" in params:
        policy = params["service_restart"]
        if (
            not isinstance(policy, dict)
            or "max_samples" not in policy
            or set(policy) - {"max_samples", "max_tokens"}
            or any(type(v) is not int or v < 1 for v in policy.values())
            or policy["max_samples"] > 5000
        ):
            raise AdapterError(
                "CONFIG_INVALID", "Invalid caption service_restart policy"
            )
        protocol = dict(protocol, service_restart=policy)
    return protocol


def requirements(i, c):
    b = i["benchmark"]
    p = _protocol(i)
    params = i["evaluation"].get("parameters", {})
    if (
        b["dataset"]["provider"] != "local_files"
        or p.get("task") != "image_captioning"
        or p.get("split") != "test"
        or not p.get("prompt", "").strip()
        or set(b["metrics"]) != set(METRICS)
        or i["evaluation"]["framework"]["adapter"] != "coco_caption"
        or params.get("thinking_mode") != "disabled"
        or set(params)
        - {
            "scorer_root",
            "java_home",
            "thinking_mode",
            "caption_mode",
            "service_restart",
        }
    ):
        raise AdapterError(
            "CONFIG_INVALID",
            "Expected the local COCO Caption test protocol and evaluator",
        )
    generation = p.get("generation", {})
    if (
        set(generation)
        != {
            "temperature",
            "top_p",
            "top_k",
            "max_tokens",
            "seed",
            "chat_template_kwargs",
        }
        or type(generation["max_tokens"]) is not int
        or generation["max_tokens"] <= 0
        or generation["chat_template_kwargs"] != {"enable_thinking": False}
        or generation["chat_template_kwargs"]["enable_thinking"] is not False
    ):
        raise AdapterError("CONFIG_INVALID", "Invalid caption generation settings")
    return {"schema_version": "1.0", "requirements": []}


def fingerprint(i, c):
    # Required Binding protocol identity. No dataset or media bytes are hashed.
    basis = [
        "coco_caption/v1",
        _protocol(i),
        i["dataset_artifact"]["revision"],
        i["evaluation"].get("protocol"),
        i["evaluation"].get("execution"),
    ]
    encoded = json.dumps(basis, sort_keys=True, separators=(",", ":")).encode()
    return {"protocol_fingerprint": hashlib.sha256(encoded).hexdigest()}


def build_task(i, c):
    requirements(i, c)
    files = i["dataset_artifact"]["files"]
    if len(files) != 1:
        raise AdapterError("DATASET_INVALID", "Expected a single manifest")
    manifest = files[0]["path"]
    try:
        rows = read_manifest(manifest)["rows"]
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        raise AdapterError("DATASET_INVALID", "Invalid COCO manifest") from exc
    b = i["benchmark"]
    protocol = _protocol(i)
    limit = i["evaluation"].get("execution", {}).get("sample_limit")
    execution = {"inference": ["generation"]}
    if policy := protocol.get("service_restart"):
        execution["service_segments"] = {
            "samples": len(rows[:limit]),
            "size": policy["max_samples"],
        }
    return {
        "schema_version": "1.0",
        "benchmark_id": b["id"],
        "framework": "coco_caption",
        "task_id": b["id"],
        **fingerprint(i, c),
        "execution": execution,
        "metrics": {"namespace": "canonical", "required": list(METRICS)},
        "metadata": {
            "manifest": manifest,
            "protocol": protocol,
            "limit": limit,
        },
    }


OPERATIONS = {
    "requirements": requirements,
    "build_task": build_task,
    "protocol_fingerprint": fingerprint,
}
