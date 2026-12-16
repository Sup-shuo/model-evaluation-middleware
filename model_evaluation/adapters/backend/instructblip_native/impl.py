from __future__ import annotations

import json
from pathlib import Path

from model_evaluation.sdk.native_backend import probe_native_service
from model_evaluation.sdk.runtime import AdapterError

from .dispatch_inputs import (
    validate_checkpoint,
)
from .driver import DEVICES


def _configuration(inputs):
    model = inputs["model"]
    deployment = inputs["deployment"]
    path = Path((deployment.get("model_location") or {}).get("local_path") or "")
    if (
        model.get("architecture") != "InstructBlipForConditionalGeneration"
        or (deployment.get("management") or {}).get("mode") != "managed"
        or not path.is_absolute()
        or not model.get("context_length")
    ):
        raise AdapterError(
            "CONFIG_INVALID",
            "InstructBLIP requires a managed InstructBlipForConditionalGeneration "
            "checkpoint, an absolute local path, and a declared context_length",
        )
    return model, deployment.get("parameters") or {}, path


def _payload(inputs):
    model, parameters, path = _configuration(inputs)
    platform = inputs["platform"]
    runtime = platform.get("runtime", {}).get("family")
    if runtime not in DEVICES:
        raise AdapterError(
            "CONFIG_INVALID", f"Unsupported InstructBLIP runtime: {runtime}"
        )
    if runtime != "cpu" and len(platform.get("device", {}).get("devices", [])) != 1:
        raise AdapterError("CONFIG_INVALID", "InstructBLIP requires one accelerator")
    language_model = parameters.get("language_model", "decoder_only")
    default_dtype = (
        "float32" if runtime == "cpu" or language_model == "t5" else "float16"
    )
    return {
        "device": DEVICES[runtime],
        "runtime": runtime,
        "dtype": parameters.get("dtype", default_dtype),
        "language_model": language_model,
        "model_path": str(path),
        "model_id": str(parameters.get("api_model_name") or model["source"]["ref"]),
        "context_length": model["context_length"],
        "qformer_overflow": parameters.get(
            "qformer_overflow", "balanced_options_at_native_limit"
        ),
        "generation_eos": parameters.get("generation_eos", "processor_eos"),
    }


def _process(mode, payload, log_path=None):
    return {
        "schema_version": "1.0",
        "argv": [
            "python",
            "-B",
            str(Path(__file__).with_name("runner.py").resolve()),
            mode,
            json.dumps(payload, sort_keys=True),
        ],
        "env_patch": {
            "set": {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "4",
                "PYTHONUNBUFFERED": "1",
            }
        },
        "stdin": {"mode": "null"},
        "stdout": {"mode": "file", "path": log_path}
        if log_path
        else {"mode": "capture"},
        "stderr": {"mode": "merge_stdout" if log_path else "capture"},
        "metadata": {},
    }


def requirements(inputs, context):
    _configuration(inputs)
    return {
        "schema_version": "1.0",
        "requirements": [
            {
                "path": "runtime.available",
                "op": "equals",
                "value": True,
                "message": "InstructBLIP requires an available local runtime",
            },
            {
                "path": "runtime.family",
                "op": "in",
                "value": list(DEVICES),
                "message": "InstructBLIP requires a supported PyTorch runtime",
            },
        ],
    }


def _dependency(payload, parameters):
    dependency = _process("dependency", payload)
    dependency["timeout_seconds"] = parameters.get(
        "dependency_probe_timeout_seconds", 90
    )
    return dependency


def check_inputs(inputs, context):
    model, parameters, path = _configuration(inputs)
    validate_checkpoint(
        path,
        model["context_length"],
        parameters.get("language_model", "decoder_only"),
        parameters.get("dtype"),
    )
    return {}


def plan_preflight(inputs, context):
    _, parameters, _ = _configuration(inputs)
    payload = _payload(inputs)
    model = _process("model", payload)
    model["timeout_seconds"] = parameters.get("model_probe_timeout_seconds", 120)
    return {
        "schema_version": "1.0",
        "probes": [
            {
                "id": "backend.import",
                "phase": "backend_dependency",
                "required": True,
                "description": "Import native InstructBLIP dependencies",
                "result_format": "text",
                "process": _dependency(payload, parameters),
            },
            {
                "id": "model.family",
                "phase": "model_compatibility",
                "required": True,
                "description": "Check the local InstructBLIP configuration and weight paths",
                "result_format": "preflight_result",
                "process": model,
            },
        ],
    }


def plan_start(inputs, context):
    _, parameters, _ = _configuration(inputs)
    endpoint = inputs["endpoint"]
    host = endpoint.get("host") or "127.0.0.1"
    port = endpoint["port"]
    payload = {**_payload(inputs), "host": host, "port": port}
    return {
        "schema_version": "1.1",
        "process": _process("serve", payload, inputs["log_path"]),
        "dependency_probe": _dependency(payload, parameters),
        "shutdown": {
            "strategy": "signal",
            "signal": "SIGTERM",
            "timeout_seconds": parameters.get("shutdown_timeout_seconds", 30),
        },
        "readiness": {"timeout_seconds": parameters.get("ready_timeout_seconds", 900)},
        "attach": {
            "base_url": f"http://{host}:{port}/v1",
            "model_id": payload["model_id"],
            "ownership": "managed",
            "auth": {"mode": "none"},
            "context_length": payload["context_length"],
            "max_concurrent": 1,
        },
    }


def probe_service(inputs, context):
    attach = inputs["attach"]
    info = probe_native_service(
        base_url=attach["base_url"],
        model_id=attach["model_id"],
        ownership=attach["ownership"],
        timeout=float(context.get("timeout_seconds", 20)),
        max_concurrent=1,
    )
    values = info["capabilities"]["values"]
    # EvalScope requests generated answers over the chat protocol.
    values["service.generation"] = values["service.chat"]
    info["metadata"]["capability_evidence"] = {
        "context_length": "observed_models",
        "native_descriptor": "reported_by_loaded_native_driver",
    }
    return info


def snapshot(inputs, context):
    return {
        "backend": "instructblip_native",
        "execution_engine": "transformers.InstructBlipForConditionalGeneration.generate",
        "configured_dtype": (inputs.get("deployment") or {})
        .get("parameters", {})
        .get("dtype"),
    }


OPERATIONS = {
    "requirements": requirements,
    "check_inputs": check_inputs,
    "plan_preflight": plan_preflight,
    "plan_start": plan_start,
    "probe_service": probe_service,
    "snapshot": snapshot,
}
