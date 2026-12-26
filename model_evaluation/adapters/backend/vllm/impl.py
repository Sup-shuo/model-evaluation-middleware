from __future__ import annotations

import errno
import json
import stat
import tempfile
import time
from pathlib import Path

from model_evaluation.sdk.checkpoint_inputs import tokenizer as check_tokenizer
from model_evaluation.sdk.http import (
    normalize_http_base_url,
    optional_json_probe,
    optional_json_probe_detail,
    request_json,
)
from model_evaluation.sdk.jsonutil import loads as json_loads_strict
from model_evaluation.sdk.openai_service import probe_completion_capabilities
from model_evaluation.sdk.runtime import AdapterError

from .rendering import rendering

RESERVED = {
    "--served-model-name",
    "--host",
    "--port",
    "--tokenizer",
    "--tokenizer-mode",
    "--max-model-len",
    "--seed",
    "--generation-config",
    "--api-key",
    "--dtype",
    "--gpu-memory-utilization",
    "--max-num-seqs",
    "--trust-remote-code",
    "--chat-template",
    "--override-generation-config",
    "--enable-reasoning",
    "--reasoning-parser",
    "--language-model-only",
}

_MANAGED_PARALLEL_FLAGS = (
    "--tensor-parallel-size",
    "--pipeline-parallel-size",
    "--device-ids",
    "--data-parallel-size",
    "--data-parallel-rank",
    "--data-parallel-start-rank",
    "--data-parallel-size-local",
    "--data-parallel-address",
    "--data-parallel-rpc-port",
    "--data-parallel-backend",
    "--data-parallel-hybrid-lb",
    "--no-data-parallel-hybrid-lb",
    "--data-parallel-external-lb",
    "--no-data-parallel-external-lb",
    "--data-parallel-multi-port-external-lb",
)
_INTERNAL_DP_TOPOLOGY_FLAGS = (
    "--prefill-context-parallel-size",
    "--nnodes",
    "--node-rank",
    "--master-addr",
    "--master-port",
    "--distributed-executor-backend",
    "--enable-elastic-ep",
    "--headless",
    "--api-server-count",
)


def _auth(value):
    auth = value or {"mode": "none"}
    mode = auth.get("mode")
    ref = auth.get("secret_ref")
    if mode == "none" and ref is not None:
        raise AdapterError("CONFIG_INVALID", "auth.mode=none may not carry secret_ref")
    if mode == "bearer" and not isinstance(ref, str):
        raise AdapterError("CONFIG_INVALID", "auth.mode=bearer requires secret_ref")
    if mode not in {"none", "bearer"}:
        raise AdapterError("CONFIG_INVALID", f"unsupported auth mode: {mode}")
    return auth


def _data_parallel_size(params):
    size = params.get("data_parallel_size", 1)
    if type(size) is not int or size < 1:
        raise AdapterError(
            "CONFIG_INVALID", "data_parallel_size must be a positive integer"
        )
    return size


_CONTEXT_LIMITS = ("max_position_embeddings", "max_sequence_length")


def _check_context_override(option, value):
    protected = (*_CONTEXT_LIMITS, "model_max_length")
    path = option.replace("_", "-").split(".")[1:]
    if path and path[-1].replace("-", "_") in protected:
        changes_limit = True
    elif path in ([], ["text-config"]):
        try:
            fields = json_loads_strict(value)
        except ValueError as exc:
            raise AdapterError("CONFIG_INVALID", f"invalid {option} JSON") from exc
        if not isinstance(fields, dict):
            raise AdapterError("CONFIG_INVALID", f"{option} requires a JSON object")
        changes_limit = any(
            isinstance(item, dict) and any(key in item for key in protected)
            for item in (fields, fields.get("text_config"))
        )
    else:
        return
    if changes_limit:
        raise AdapterError(
            "CONFIG_CONFLICT",
            "hf_overrides may not replace a native context limit. Set max_model_len in the model profile.",
        )


def effective_max_model_len(params, model):
    return int(params.get("max_model_len", model.get("context_length", 4096)))


def _extra(params, dp, *, parallel=False, placement=False):
    if placement and dp != 1:
        raise AdapterError(
            "CONFIG_CONFLICT", "device placement requires a single replica"
        )
    extra = params.get("extra_args") or []
    if not isinstance(extra, list) or not all(isinstance(x, str) and x for x in extra):
        raise AdapterError(
            "CONFIG_INVALID", "parameters.extra_args must be a string array"
        )
    batch_tokens = params.get("max_num_batched_tokens")
    if batch_tokens is not None and (type(batch_tokens) is not int or batch_tokens < 1):
        raise AdapterError(
            "CONFIG_INVALID", "max_num_batched_tokens must be a positive integer"
        )
    native_mistral = params.get("checkpoint_format") == "mistral"
    load_format = params.get("load_format")
    if native_mistral and load_format is not None:
        raise AdapterError(
            "CONFIG_CONFLICT", "checkpoint_format=mistral already selects the loader"
        )
    long_flags = (
        *_MANAGED_PARALLEL_FLAGS,
        "--gpu-memory-utilization",
        "--language-model-only",
        "--load-format",
        "--max-model-len",
        "--max-num-batched-tokens",
        "--skip-tokenizer-init",
    )
    if native_mistral:
        long_flags += ("--config-format", "--tokenizer-mode")
    # vLLM's -dp family also covers rank, backend, local size and LB modes.
    short_flags = ("-tp", "-dp", "-pp")
    if placement:
        long_flags += ("--kv-cache-memory-bytes", "--num-gpu-blocks-override")
    if dp > 1 or parallel or placement:
        long_flags += _INTERNAL_DP_TOPOLOGY_FLAGS
        short_flags += ("-pcp", "-n", "-r", "-asc")
    if parallel or placement:
        long_flags += ("--host", "--port", "--grpc-port", "--download-dir", "--config")
    remaining = iter(extra)
    passthrough = []
    quantization = None
    allow_cpu_offload = bool(params.get("allow_cpu_offload", False))
    for arg in remaining:
        raw_flag, sep, value = arg.partition("=")
        # Match vLLM's underscore and dotted JSON forms, and argparse's long abbreviations.
        flag = raw_flag.split(".", 1)[0].replace("_", "-")
        if flag == "--device":
            if not sep:
                value = next(remaining, "")
                if not value or value.startswith("-"):
                    raise AdapterError("CONFIG_INVALID", "--device requires a value")
            if value.strip().lower() == "cpu":
                raise AdapterError(
                    "CONFIG_CONFLICT",
                    "managed vLLM requires accelerator inference; --device cpu is not allowed",
                )
            passthrough.extend([raw_flag, value] if not sep else [arg])
            continue
        if flag == "--cpu-offload-gb":
            if not sep:
                value = next(remaining, "")
                if not value or value.startswith("-"):
                    raise AdapterError(
                        "CONFIG_INVALID", "--cpu-offload-gb requires a number"
                    )
            try:
                offload_gb = float(value)
            except ValueError as exc:
                raise AdapterError(
                    "CONFIG_INVALID", "--cpu-offload-gb requires a number"
                ) from exc
            if offload_gb < 0:
                raise AdapterError(
                    "CONFIG_INVALID", "--cpu-offload-gb must be non-negative"
                )
            if offload_gb > 0 and not allow_cpu_offload:
                raise AdapterError(
                    "CONFIG_CONFLICT",
                    "CPU weight offload is disabled by default; allocate enough accelerator devices or set allow_cpu_offload=true explicitly",
                )
            passthrough.extend([raw_flag, value] if not sep else [arg])
            continue
        if flag == "--offload-backend":
            if not sep:
                value = next(remaining, "")
                if not value or value.startswith("-"):
                    raise AdapterError(
                        "CONFIG_INVALID", "--offload-backend requires a value"
                    )
            if not allow_cpu_offload:
                raise AdapterError(
                    "CONFIG_CONFLICT",
                    "CPU weight offload is disabled by default; allocate enough accelerator devices or set allow_cpu_offload=true explicitly",
                )
            passthrough.extend([raw_flag, value] if not sep else [arg])
            continue
        if raw_flag.replace("_", "-") == "--max-num-batched-tokens":
            if batch_tokens is not None:
                raise AdapterError(
                    "CONFIG_CONFLICT", "max_num_batched_tokens specified twice"
                )
            value = value if sep else next(remaining, "")
            if (
                not value
                or value.startswith("-")
                or (value.isdecimal() and not int(value))
            ):
                raise AdapterError(
                    "CONFIG_INVALID",
                    "--max-num-batched-tokens requires a positive value",
                )
            # Preserve CLI forms such as 8K for vLLM's native integer parser.
            batch_tokens = int(value) if value.isdecimal() else value
            passthrough.extend([raw_flag, value] if not sep else [arg])
            continue
        # Older catalogs selected the loader via extra_args. Keep the probe and
        # server on the same loader regardless of which spelling was used.
        if not native_mistral and raw_flag.replace("_", "-") == "--load-format":
            if load_format is not None:
                raise AdapterError("CONFIG_CONFLICT", "load_format specified twice")
            load_format = value if sep else next(remaining, "")
            if not load_format or load_format.startswith("-"):
                raise AdapterError("CONFIG_INVALID", "--load-format requires a value")
            continue
        if flag in ("--hf-overrides", "--quantization", "-q"):
            if not sep:
                value = next(remaining, "")
                if not value or value.startswith("-"):
                    raise AdapterError("CONFIG_INVALID", f"{flag} requires a value")
            if flag == "--hf-overrides":
                _check_context_override(raw_flag, value)
            else:
                quantization = value
            passthrough.extend([raw_flag, value] if not sep else [arg])
            continue
        if flag == "--config":
            raise AdapterError(
                "CONFIG_CONFLICT",
                "extra_args may not use vLLM --config; use the framework YAML to configure managed vLLM",
            )
        if (
            flag in RESERVED
            or flag.startswith(short_flags)
            or (
                len(flag) > 2
                and flag.startswith("--")
                and any(option.startswith(flag) for option in long_flags)
            )
        ):
            raise AdapterError(
                "CONFIG_CONFLICT",
                f"extra_args may not override adapter-owned field {raw_flag}",
            )
        passthrough.append(arg)
    if load_format is not None:
        if not isinstance(load_format, str) or not load_format.strip():
            raise AdapterError("CONFIG_INVALID", "load_format requires a loader name")
        if load_format.strip().lower() == "dummy":
            raise AdapterError(
                "CONFIG_CONFLICT",
                "load_format=dummy would report random weights as the selected checkpoint",
            )
        if load_format == "bitsandbytes" and quantization not in (None, load_format):
            raise AdapterError(
                "CONFIG_CONFLICT",
                f"bitsandbytes loader conflicts with quantization={quantization}",
            )
    return passthrough, load_format, batch_tokens


def _runtime_timeout_env(params):
    env = {}
    float_keys = (
        ("execute_model_timeout_seconds", "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"),
        ("engine_iteration_timeout_seconds", "VLLM_ENGINE_ITERATION_TIMEOUT_S"),
    )
    for key, env_name in float_keys:
        if key not in params or params[key] is None:
            continue
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise AdapterError("CONFIG_INVALID", f"{key} must be a positive number")
        env[env_name] = (
            str(int(value)) if float(value).is_integer() else str(float(value))
        )
    if "rpc_timeout_ms" in params and params["rpc_timeout_ms"] is not None:
        value = params["rpc_timeout_ms"]
        if type(value) is not int or value < 1:
            raise AdapterError(
                "CONFIG_INVALID", "rpc_timeout_ms must be a positive integer"
            )
        env["VLLM_RPC_TIMEOUT"] = str(value)
    return env


def _cache_env(params, c):
    parallel = c.get("parallel_cache_root")
    cache = params.get("cache_root") or parallel
    env = {}
    if cache:
        hf = Path(cache) / "huggingface"
        env.update(
            {
                "HF_HOME": str(hf),
                "HF_DATASETS_CACHE": str(hf / "datasets"),
                "HF_HUB_CACHE": str(hf / "hub"),
            }
        )
    compile_path = c.get("compile_cache_path")
    if params.get("compile_cache_root") and not compile_path and not c.get("doctor"):
        raise AdapterError("CONFIG_INVALID", "missing managed compile cache partition")
    scratch = c.get("local_scratch")
    if scratch:
        env.update(TMPDIR=scratch, VLLM_RPC_BASE_PATH=scratch)
    if compile_path or scratch or parallel:
        root = Path(compile_path or scratch or parallel)
        directories = {
            "VLLM_CACHE_ROOT": root / "vllm",
            "TRITON_CACHE_DIR": root / "triton",
            "TORCHINDUCTOR_CACHE_DIR": root / "torchinductor",
            "CUDA_CACHE_PATH": root / "nv-compute",
        }
        if compile_path and any(path.is_symlink() for path in directories.values()):
            raise AdapterError("CONFIG_INVALID", "compile cache directory is a symlink")
        if scratch and not c.get("preflight"):
            for path in directories.values():
                try:
                    path.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=path) as probe:
                        probe.write(b"ok")
                        probe.seek(0)
                        if probe.read() != b"ok":
                            raise OSError(errno.EIO, "cache readback failed")
                except OSError as exc:
                    raise AdapterError(
                        "DEPENDENCY_MISSING",
                        f"unusable compile cache: {path}",
                        details={"path": str(path), "errno": exc.errno},
                    ) from exc
        env.update({name: str(path) for name, path in directories.items()})
    return env


def _path_available(path: Path, *, directory: bool = False) -> bool:
    # Path.is_dir() and Path.exists() may suppress mount errors on newer Python.
    try:
        mode = path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        if exc.errno != errno.ENOTCONN:
            raise
        raise AdapterError(
            "DEPENDENCY_MISSING",
            f"storage unavailable for {path}: [Errno {exc.errno}] {exc.strerror}",
            details={"path": str(path), "errno": exc.errno},
        ) from exc
    return not directory or stat.S_ISDIR(mode)


def requirements(i, c):
    dep = i.get("deployment") or {}
    model = i.get("model") or {}
    mode = (dep.get("management") or {}).get("mode")
    params = dep.get("parameters") or {}
    req = []
    if mode == "managed":
        loc = (dep.get("model_location") or {}).get("local_path")
        if not loc or not Path(str(loc)).is_absolute():
            raise AdapterError(
                "CONFIG_INVALID",
                "managed vLLM requires absolute model_location.local_path",
            )
        model_path = Path(str(loc))
        if not _path_available(model_path, directory=True):
            raise AdapterError(
                "DEPENDENCY_MISSING", f"managed model directory not found: {model_path}"
            )
        tokenizer = model.get("tokenizer") or {}
        tok = (dep.get("model_location") or {}).get("tokenizer_path") or (
            tokenizer.get("ref") if isinstance(tokenizer, dict) else None
        )
        if tok and Path(str(tok)).is_absolute() and not _path_available(Path(str(tok))):
            raise AdapterError(
                "DEPENDENCY_MISSING", f"tokenizer path unavailable: {tok}"
            )
        dp = _data_parallel_size(params)
        _extra(params, dp, placement=bool(c.get("placement")))
        _runtime_timeout_env(params)
        tp = int(params.get("tensor_parallel_size", 1))
        if tp < 1:
            raise AdapterError("CONFIG_INVALID", "tensor_parallel_size must be >= 1")
        device_count = tp * dp
        device_message = (
            f"vLLM tensor_parallel_size={tp} requires at least {tp} selected devices"
        )
        if dp > 1:
            device_message = (
                f"vLLM tensor_parallel_size={tp} * data_parallel_size={dp} requires at least "
                f"{device_count} selected devices; set tensor_parallel_size explicitly for DP "
                "to avoid deriving it from all selected devices"
            )
        req += [
            {
                "path": "runtime.available",
                "op": "equals",
                "value": True,
                "message": "managed vLLM requires an available local runtime",
            },
            {
                "path": "device.count",
                "op": "gte",
                "value": device_count,
                "message": device_message,
            },
        ]
    elif mode in {"attached", "external"}:
        ep = dep.get("endpoint") or {}
        normalize_http_base_url(ep.get("base_url"))
        _auth(ep.get("auth"))
        tok = ep.get("tokenizer_path")
        if tok and (
            not Path(str(tok)).is_absolute() or not _path_available(Path(str(tok)))
        ):
            raise AdapterError(
                "DEPENDENCY_MISSING", f"local tokenizer_path unavailable: {tok}"
            )
    else:
        raise AdapterError(
            "CONFIG_INVALID", f"unsupported vLLM management mode: {mode}"
        )
    return {"schema_version": "1.0", "requirements": req}


def plan_start(i, c):
    model = i["model"]
    dep = i["deployment"]
    mode = dep["management"]["mode"]
    params = dep.get("parameters") or {}
    endpoint = i.get("endpoint") or {}
    if mode != "managed":
        ep = dep.get("endpoint") or {}
        base = normalize_http_base_url(ep.get("base_url") or endpoint.get("base_url"))
        auth = _auth(ep.get("auth"))
        attach = {
            "base_url": base,
            "model_id": str(
                ep.get("model_id") or params.get("api_model_name") or model["id"]
            ),
            "ownership": mode,
            "auth": auth,
            "num_concurrent": int(params.get("num_concurrent", 16)),
        }
        if ep.get("context_length") is not None:
            attach["context_length"] = int(ep["context_length"])
        if ep.get("tokenizer_path"):
            attach["tokenizer_path"] = str(ep["tokenizer_path"])
        return {
            "schema_version": "1.1",
            "attach": attach,
            "readiness": {
                "timeout_seconds": float(params.get("ready_timeout_seconds", 30))
            },
        }
    loc = (dep.get("model_location") or {}).get("local_path")
    if not loc or not Path(loc).is_absolute():
        raise AdapterError(
            "CONFIG_INVALID", "managed vLLM requires absolute model_location.local_path"
        )
    host = str(endpoint.get("host") or "127.0.0.1")
    port = int(endpoint.get("port") or params.get("port") or 8091)
    api_model = str(params.get("api_model_name") or model["id"])
    model_tokenizer = model.get("tokenizer") or {}
    tokenizer_ref = (
        model_tokenizer.get("ref") if isinstance(model_tokenizer, dict) else None
    )
    tokenizer = str(
        (dep.get("model_location") or {}).get("tokenizer_path") or tokenizer_ref or loc
    )
    max_len = effective_max_model_len(params, model)
    auth = _auth((dep.get("endpoint") or {}).get("auth"))
    seed = int(params.get("seed", 1234))
    generation_config = str(params.get("generation_config", "vllm"))
    argv = [
        str(params.get("executable") or "vllm"),
        "serve",
        loc,
        "--tokenizer",
        tokenizer,
        "--tokenizer-mode",
        "mistral" if params.get("checkpoint_format") == "mistral" else "auto",
        "--served-model-name",
        api_model,
        "--host",
        host,
        "--port",
        str(port),
        "--max-model-len",
        str(max_len),
        "--seed",
        str(seed),
        "--generation-config",
        generation_config,
    ]
    if params.get("checkpoint_format") == "mistral":
        argv += ["--config-format", "mistral", "--load-format", "mistral"]
    managed = {
        "tensor_parallel_size": "--tensor-parallel-size",
        "dtype": "--dtype",
        "gpu_memory_utilization": "--gpu-memory-utilization",
        "max_num_seqs": "--max-num-seqs",
    }
    defaults = {
        "tensor_parallel_size": 1,
        "dtype": "auto",
        "gpu_memory_utilization": 0.8,
        "max_num_seqs": 16,
    }
    for key, flag in managed.items():
        argv += [flag, str(params.get(key, defaults[key]))]
    dp = _data_parallel_size(params)
    if "data_parallel_size" in params:
        argv += ["--data-parallel-size", str(dp)]
    if params.get("trust_remote_code", model.get("trust_remote_code", False)):
        argv.append("--trust-remote-code")
    if params.get("language_model_only", False):
        argv.append("--language-model-only")
    chat_template = params.get("chat_template", model.get("chat_template"))
    if chat_template:
        argv += ["--chat-template", str(chat_template)]
    extra_args, load_format, _ = _extra(
        params,
        dp,
        parallel=bool(c.get("parallel_cache_root")),
        placement=bool(c.get("placement")),
    )
    diagnostics = rendering(i, c, tokenizer)
    facts = diagnostics["facts"]
    if facts["content_format_source"] in ("detected", "parameter"):
        argv += [
            "--chat-template-content-format",
            facts["chat_template_content_format"],
        ]
    argv += extra_args
    if "max_num_batched_tokens" in params:
        argv += ["--max-num-batched-tokens", str(params["max_num_batched_tokens"])]
    if load_format is not None:
        argv += ["--load-format", load_format]
    env = {
        "set": {
            "PYTHONHASHSEED": str(params.get("pythonhashseed", 1234)),
            "TOKENIZERS_PARALLELISM": str(
                params.get("tokenizers_parallelism", "false")
            ).lower(),
        }
    }
    env["set"].update(_cache_env(params, c))
    env["set"].update(_runtime_timeout_env(params))
    offline = bool(c.get("offline", False) or i.get("network_policy") == "offline")
    if offline:
        env["set"].update(
            {
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        )
    # Do not default cwd to the model's parent. Model roots are frequently
    # object-backed mounts; putting one on Python's implicit sys.path can make
    # every import perform remote directory lookups. Core supplies a private
    # run workspace, while an explicit user `cwd` remains supported.
    workspace = c.get("workspace")
    default_cwd = (
        str(workspace) if workspace and Path(str(workspace)).is_absolute() else None
    )
    cwd = params.get("cwd") or default_cwd
    spec = {
        "schema_version": "1.0",
        "argv": argv,
        "env_patch": env,
        "stdin": {"mode": "null"},
        "stdout": {"mode": "file", "path": str(i.get("log_path") or "vllm.log")},
        "stderr": {"mode": "merge_stdout"},
        "metadata": {},
    }
    if c.get("parallel_cache_root"):
        # Only the Hugging Face cache follows the explicit backend override.
        spec["metadata"]["cache_roots"] = {
            "huggingface": env["set"]["HF_HOME"],
            "vllm": env["set"]["VLLM_CACHE_ROOT"],
        }
    if c.get("compile_cache_path"):
        spec["metadata"].setdefault("cache_roots", {})["compile"] = c[
            "compile_cache_path"
        ]
    spec["metadata"]["comparison_backend"] = {
        **facts,
        "seed": seed,
        "generation_config": generation_config
        if generation_config in {"vllm", "auto"}
        else "custom",
        "custom_chat_template": bool(chat_template),
        "custom_arguments": bool(extra_args),
    }
    if cwd:
        spec["cwd"] = str(cwd)
    if auth.get("mode") == "bearer":
        spec["secret_env"] = {"VLLM_API_KEY": auth["secret_ref"]}
    probe = {
        "schema_version": "1.0",
        "argv": [str(params.get("executable") or "vllm"), "--version"],
        "env_patch": env,
        "stdin": {"mode": "null"},
        "stdout": {"mode": "capture"},
        "stderr": {"mode": "capture"},
        "timeout_seconds": float(params.get("dependency_probe_timeout_seconds", 45.0)),
        "metadata": {},
    }
    return {
        "schema_version": "1.1",
        "process": spec,
        "dependency_probe": probe,
        "shutdown": {
            "strategy": "signal",
            "signal": "SIGTERM",
            "timeout_seconds": float(params.get("shutdown_timeout_seconds", 15.0)),
        },
        "readiness": {
            "timeout_seconds": float(params.get("ready_timeout_seconds", 900))
        },
        "attach": {
            "base_url": f"http://{host}:{port}/v1",
            "model_id": api_model,
            "ownership": "managed",
            "auth": auth,
            "tokenizer_path": tokenizer,
            "context_length": max_len,
            "num_concurrent": min(
                int(params.get("num_concurrent", 16)),
                int(params.get("max_num_seqs", defaults["max_num_seqs"])),
            ),
        },
    }


def plan_preflight(i, c):
    model = i["model"]
    dep = i["deployment"]
    mode = dep["management"]["mode"]
    params = dep.get("parameters") or {}
    if mode != "managed":
        raise AdapterError(
            "CONFIG_INVALID",
            "vLLM local preflight is only available for managed deployments",
        )
    loc = str((dep.get("model_location") or {}).get("local_path") or "")
    if not loc or not Path(loc).is_absolute():
        raise AdapterError(
            "CONFIG_INVALID",
            "managed vLLM preflight requires absolute model_location.local_path",
        )
    dp = _data_parallel_size(params)
    _, load_format, batch_tokens = _extra(
        params,
        dp,
        parallel=bool(c.get("parallel_cache_root")),
        placement=bool(c.get("placement")),
    )
    model_tokenizer = model.get("tokenizer") or {}
    tokenizer_ref = (
        model_tokenizer.get("ref") if isinstance(model_tokenizer, dict) else None
    )
    tokenizer = str(
        (dep.get("model_location") or {}).get("tokenizer_path") or tokenizer_ref or loc
    )
    max_len = effective_max_model_len(params, model)
    timeout = float(params.get("dependency_probe_timeout_seconds", 45.0))
    env = {
        "set": {
            "PYTHONHASHSEED": str(params.get("pythonhashseed", 1234)),
            "TOKENIZERS_PARALLELISM": str(
                params.get("tokenizers_parallelism", "false")
            ).lower(),
        }
    }
    if (
        c.get("parallel_cache_root")
        or c.get("compile_cache_path")
        or c.get("local_scratch")
    ):
        env["set"].update(_cache_env(params, c))
    env["set"].update(_runtime_timeout_env(params))
    if bool(c.get("offline", False) or i.get("network_policy") == "offline"):
        env["set"].update(
            {
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        )
    platform = i.get("platform") or {}
    device = platform.get("device") or {}
    runtime = platform.get("runtime") or {}
    diagnostics = rendering(i, c, tokenizer)
    path = Path(tokenizer)
    if (
        params.get("checkpoint_format") != "mistral"
        and path.is_absolute()
        and (
            (path / "tokenizer.json").is_file()
            or (path.suffix == ".json" and path.is_file())
        )
    ):
        warning = check_tokenizer(path, max_model_len=max_len)
        if warning:
            diagnostics["warnings"].append(warning)
    payload = {
        "rendering": diagnostics,
        "model_path": loc,
        "tokenizer": tokenizer,
        "architecture": model.get("architecture"),
        "quantization": model.get("quantization"),
        "trust_remote_code": bool(
            params.get("trust_remote_code", model.get("trust_remote_code", False))
        ),
        "max_model_len": max_len,
        "tensor_parallel_size": int(params.get("tensor_parallel_size", 1)),
        "dtype": params.get("dtype", "auto"),
        "gpu_memory_utilization": float(params.get("gpu_memory_utilization", 0.8)),
        "max_num_seqs": int(params.get("max_num_seqs", 16)),
        "generation_config": str(params.get("generation_config", "vllm")),
        "language_model_only": bool(params.get("language_model_only", False)),
        "device_vendor": device.get("vendor"),
        "runtime_family": runtime.get("family"),
        "runtime_version": runtime.get("version"),
    }
    if params.get("checkpoint_format") == "mistral":
        payload["checkpoint_format"] = "mistral"
    if load_format is not None:
        payload["load_format"] = load_format
    if batch_tokens is not None:
        payload["max_num_batched_tokens"] = batch_tokens
    if "data_parallel_size" in params:
        payload["data_parallel_size"] = dp
    stdio = {
        "stdin": {"mode": "null"},
        "stdout": {"mode": "capture"},
        "stderr": {"mode": "capture"},
        "metadata": {},
    }
    version = {
        "schema_version": "1.0",
        "argv": [str(params.get("executable") or "vllm"), "--version"],
        "env_patch": env,
        "timeout_seconds": timeout,
        **stdio,
    }
    compatibility = {
        "schema_version": "1.0",
        "argv": [
            "python",
            str(Path(__file__).with_name("preflight.py").resolve()),
            "--payload",
            json.dumps(payload, separators=(",", ":"), sort_keys=True),
        ],
        "env_patch": env,
        "timeout_seconds": float(params.get("model_probe_timeout_seconds", 120.0)),
        **stdio,
    }
    return {
        "schema_version": "1.0",
        "probes": [
            {
                "id": "backend.import",
                "phase": "backend_dependency",
                "required": True,
                "description": "Import vLLM and the selected platform plugin",
                "result_format": "text",
                "process": version,
            },
            {
                "id": "model.config",
                "phase": "model_compatibility",
                "required": True,
                "description": "Build the backend-native model configuration without loading weights",
                "result_format": "preflight_result",
                "process": compatibility,
            },
        ],
    }


def _model_info(payload, model):
    data = (payload.get("data") or []) if isinstance(payload, dict) else []
    items = [x for x in data if isinstance(x, dict)]
    ids = {str(x.get("id")) for x in items}
    if not ids:
        raise AdapterError(
            "SERVICE_NOT_READY", "/models did not report any model ids", retryable=True
        )
    if model not in ids:
        raise AdapterError(
            "SERVICE_NOT_READY",
            f"model {model!r} not listed by service; available={sorted(ids)}",
            retryable=False,
        )
    item = next((x for x in items if str(x.get("id")) == model), None)
    return item or (items[0] if len(items) == 1 else {})


def probe_service(i, c):
    a = i.get("attach") or {}
    base = normalize_http_base_url(a.get("base_url"))
    model = str(a.get("model_id") or "")
    if not model:
        raise AdapterError("CONFIG_INVALID", "probe_service requires model_id")
    timeout = float(c.get("timeout_seconds", 20))
    deadline = time.monotonic() + timeout
    request_timeout = min(3.0, timeout / 8.0)
    token = i.get("auth_value")
    _, payload = request_json(base + "/models", bearer=token, timeout=request_timeout)
    info = _model_info(payload, model)
    protocols = {"openai_models": {"url": base + "/models"}}
    evidence = {"models": "observed"}
    generation, logprobs, echo, completion_evidence = probe_completion_capabilities(
        base=base, model=model, bearer=token, timeout=request_timeout
    )
    evidence.update(completion_evidence)
    if generation or logprobs or echo:
        protocols["openai_completion"] = {"url": base + "/completions"}
    root = base[:-3] if base.endswith("/v1") else base
    info_url = root + "/tokenizer_info"
    tokenize_url = root + "/tokenize"
    detokenize_url = root + "/detokenize"
    info_ok, _, info_err = optional_json_probe(
        info_url, method="GET", bearer=token, timeout=request_timeout
    )
    tok_ok, tok_obj, tok_err = optional_json_probe(
        tokenize_url,
        method="POST",
        payload={"model": model, "prompt": "hello"},
        bearer=token,
        timeout=request_timeout,
    )
    token_ids = []
    if tok_ok and isinstance(tok_obj, dict):
        token_ids = tok_obj.get("tokens") or tok_obj.get("token_ids") or []
    tokenize = bool(info_ok and tok_ok and isinstance(token_ids, list))
    evidence["tokenizer_info"] = "observed" if info_ok else f"probe_failed:{info_err}"
    evidence["tokenize"] = "observed" if tokenize else f"probe_failed:{tok_err}"
    if info_ok:
        protocols["tokenizer_info"] = {"url": info_url}
    if tokenize:
        protocols["tokenize"] = {"url": tokenize_url}
    detokenize = False
    if tokenize and token_ids:
        det_ok, det_obj, det_err = optional_json_probe(
            detokenize_url,
            method="POST",
            payload={"model": model, "tokens": token_ids[:8]},
            bearer=token,
            timeout=request_timeout,
        )
        detokenize = bool(det_ok and isinstance(det_obj, dict))
        evidence["detokenize"] = "observed" if detokenize else f"probe_failed:{det_err}"
        if detokenize:
            protocols["detokenize"] = {"url": detokenize_url}
    else:
        evidence["detokenize"] = "not_probed_without_tokens"
    chat_required = any(
        row["path"] in {"service.protocol.openai_chat", "service.chat"}
        and row["op"] == "equals"
        and row.get("value") is True
        for row in c.get("service_requirements", ())
    )
    chat_url = base + "/chat/completions"
    chat_payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 1,
        "temperature": 0,
    }
    if chat_required:
        # A required generation can trigger first-use warmup; give it what remains of this attempt.
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AdapterError(
                "SERVICE_NOT_READY",
                "readiness attempt expired before required Chat Completions probe",
                retryable=True,
            )
        chat_ok, chat_obj, chat_err, chat_retryable = optional_json_probe_detail(
            chat_url,
            method="POST",
            payload=chat_payload,
            bearer=token,
            timeout=remaining,
        )
    else:
        chat_ok, chat_obj, chat_err = optional_json_probe(
            chat_url,
            method="POST",
            payload=chat_payload,
            bearer=token,
            timeout=request_timeout,
        )
        chat_retryable = False
    choices = chat_obj.get("choices") if isinstance(chat_obj, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    chat = (
        chat_ok and isinstance(choice, dict) and isinstance(choice.get("message"), dict)
    )
    if chat:
        protocols["openai_chat"] = {"url": chat_url}
        evidence["chat"] = "observed"
    else:
        failure = chat_err or "response_shape (expected choices[0].message)"
        evidence["chat"] = f"probe_failed:{failure}"
        if chat_required:
            raise AdapterError(
                "SERVICE_NOT_READY" if chat_retryable else "COMPATIBILITY_ERROR",
                f"required Chat Completions probe failed: {failure}",
                retryable=chat_retryable,
            )
    caps = {
        "service.generation": generation,
        "service.chat": chat,
        "service.completion_logprobs": logprobs,
        "service.echo": echo,
        "service.tokenize": tokenize,
        "service.detokenize": detokenize,
    }
    context = None
    for key in ("max_model_len", "max_model_length", "context_length"):
        value = info.get(key)
        if type(value) is int and value > 0:
            context = value
            evidence["context_length"] = "observed_models"
            break
    configured = a.get("context_length")
    if configured is not None:
        if context is None:
            context = configured
            evidence["context_length"] = (
                "declared_by_managed_start_config"
                if a.get("ownership") == "managed"
                else "declared_by_endpoint_profile"
            )
        elif configured < context:
            context = configured
            evidence["context_length"] = "observed_models_capped_by_configuration"
    desc = {
        "schema_version": "1.0",
        "service_type": "llm",
        "ownership": a.get("ownership", "managed"),
        "model": {"id": model},
        "protocols": protocols,
        "capabilities": {"schema_version": "1.0", "values": caps},
        "auth": a.get("auth") or {"mode": "none"},
        "tokenizer": {"mode": "local", "path": str(a["tokenizer_path"])}
        if a.get("tokenizer_path")
        else {"mode": "remote" if tokenize and detokenize else "none"},
        "limits": {"recommended_concurrency": int(a.get("num_concurrent", 16))},
        "metadata": {"capability_evidence": evidence},
    }
    if context is not None:
        desc["context_length"] = int(context)
    return desc


def snapshot(i, c):
    exe = str(
        (i.get("deployment") or {}).get("parameters", {}).get("executable") or "vllm"
    )
    return {
        "backend": "vllm",
        "configured_executable": exe,
        "version_source": "selected_environment_probe",
    }


OPERATIONS = {
    "requirements": requirements,
    "plan_preflight": plan_preflight,
    "plan_start": plan_start,
    "probe_service": probe_service,
    "snapshot": snapshot,
}
