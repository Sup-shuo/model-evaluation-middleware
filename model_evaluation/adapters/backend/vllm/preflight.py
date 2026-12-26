#!/usr/bin/env python3
"""vLLM preflight helpers executed inside the selected backend environment."""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import os
import platform
import sys
from pathlib import Path

# Prevent third-party kernel packages imported during config preflight from
# spawning detached background build workers inside the owned process group.
os.environ.setdefault("HUMMING_DISABLE_PARALLEL_BUILD", "1")

_DTYPES = {"bf16", "bfloat16", "fp16", "float16", "half", "fp32", "float32"}


class PreflightFailure(RuntimeError):
    def __init__(self, code: str, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


def _normalized_quantization(value: object) -> str:
    method = str(value or "").strip().lower().replace("_", "-")
    return {"auto-awq": "awq"}.get(method, method)


_UNRESOLVED = object()

# vLLM can select a loader whose name differs from the checkpoint's quant_method.
# These are directional resolutions, never aliases between two metadata sources.
_LOADER_RESOLUTIONS = {("gptq", "auto-gptq"), ("auto-round", "inc")}

_METAX_COMPRESSED_TENSORS_RULE = {
    "device_vendor": "metax",
    "runtime_family": "maca",
    "runtime_version": "3.8.0.23",
    "backend_version": "0.23.0",
    "plugin_distribution": "vllm-metax",
    "plugin_version": ("0.23.0+ge3d464.d20260730.maca3.8.0.103.torch2.10.0"),
    "quantization": "compressed-tensors",
    "supported_group_sizes": [64, 128],
    "capability_source": "backend.vllm.preflight.validated-stack",
    "reason": (
        "the validated MetaX/MACA/vLLM-MetaX compressed-tensors weight kernel "
        "supports group_size 64 or 128"
    ),
    "recommendation": (
        "use a manually converted BF16 artifact or a compatible quantized checkpoint"
    ),
}


def _distribution_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for distribution in ("vllm", "vllm-metax", "torch", "transformers"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _weight_group_sizes(value: object) -> list[int]:
    if not isinstance(value, dict):
        return []
    config_groups = value.get("config_groups")
    if not isinstance(config_groups, dict):
        return []

    found: set[int] = set()
    for group in config_groups.values():
        if not isinstance(group, dict):
            continue
        weights = group.get("weights")
        if not isinstance(weights, dict):
            continue
        group_size = weights.get("group_size")
        if not isinstance(group_size, (int, str)):
            continue
        try:
            size = int(group_size)
        except ValueError:
            continue
        if size > 0:
            found.add(size)
    return sorted(found)


def _quantization_settings(config_path: Path) -> dict:
    native_mistral = config_path.name == "params.json"
    try:
        document = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(document, dict):
        return {}
    quantization = document.get(
        "quantization" if native_mistral else "quantization_config"
    )
    if quantization is None and not native_mistral:
        text = document.get("text_config")
        if isinstance(text, dict):
            quantization = text.get("quantization_config")
    if not isinstance(quantization, dict):
        return {}
    return quantization


def _matches_loader(
    configured: str | None, resolved: str | None, config_path: Path
) -> bool:
    if (configured, resolved) in _LOADER_RESOLUTIONS:
        return True
    if (configured, resolved) == ("modelopt", "modelopt-fp4"):
        # ModelOpt also exports FP8. Only the NVFP4 algorithm selects this loader.
        settings = _quantization_settings(config_path)
        return (
            _normalized_quantization(settings.get("quant_method")) == configured
            and _normalized_quantization(settings.get("quant_algo")) == "nvfp4"
        )
    return False


def _local_quantization_metadata(
    model_path: str,
    *,
    native_mistral: bool = False,
) -> tuple[str | None, list[int], Path]:
    config_path = Path(model_path).resolve() / (
        "params.json" if native_mistral else "config.json"
    )
    quantization = _quantization_settings(config_path)
    method = _normalized_quantization(
        quantization.get("quant_method") or quantization.get("format")
    )
    return method or None, _weight_group_sizes(quantization), config_path


def _catalog_quantization(value: object) -> str | None:
    method = _normalized_quantization(value)
    if not method or method in _DTYPES or method in {"auto", "none", "unquantized"}:
        return None
    return method


def _validate_quantization_methods(
    *,
    declared: object,
    configured: object,
    resolved: object = _UNRESOLVED,
    config_path: Path,
) -> str | None:
    declared_method = _catalog_quantization(declared)
    configured_method = _catalog_quantization(configured)
    if declared_method and configured_method and declared_method != configured_method:
        raise PreflightFailure(
            "MODEL_METADATA_INCONSISTENT",
            (
                f"model catalog declares quantization={declared_method!r}, but "
                f"{config_path.name} declares {configured_method!r}"
            ),
            details={
                "declared_quantization": declared_method,
                "configured_quantization": configured_method,
                "resolved_quantization": None,
                "model_config": str(config_path),
            },
        )

    expected = configured_method or declared_method
    if resolved is _UNRESOLVED:
        return expected

    resolved_method = _catalog_quantization(resolved)
    if (
        expected
        and resolved_method != expected
        and not _matches_loader(configured_method, resolved_method, config_path)
    ):
        rendered = resolved_method or "unquantized"
        raise PreflightFailure(
            "MODEL_METADATA_INCONSISTENT",
            (
                f"model metadata declares quantization={expected!r}, but vLLM "
                f"resolved {rendered!r}"
            ),
            details={
                "declared_quantization": declared_method,
                "configured_quantization": configured_method,
                "resolved_quantization": resolved_method,
                "model_config": str(config_path),
            },
        )
    return expected or resolved_method


def _validated_quantization_rule(
    payload: dict,
    packages: dict[str, str],
    quantization: object,
) -> dict | None:
    rule = _METAX_COMPRESSED_TENSORS_RULE
    if _normalized_quantization(quantization) != rule["quantization"]:
        return None
    actual = {
        "device_vendor": _normalized_quantization(payload.get("device_vendor")),
        "runtime_family": _normalized_quantization(payload.get("runtime_family")),
        "runtime_version": str(payload.get("runtime_version") or ""),
        "backend_version": packages.get("vllm", ""),
        "plugin_version": packages.get(rule["plugin_distribution"], ""),
    }
    expected = {
        "device_vendor": rule["device_vendor"],
        "runtime_family": rule["runtime_family"],
        "runtime_version": rule["runtime_version"],
        "backend_version": rule["backend_version"],
        "plugin_version": rule["plugin_version"],
    }
    if actual != expected:
        return None
    return dict(rule)


def _quantization_failure(
    rule: dict, config_path: Path, message: str, **details
) -> PreflightFailure:
    recommendation = str(rule.get("recommendation") or "").strip()
    if recommendation:
        message += f"; recommendation: {recommendation}"
    return PreflightFailure(
        "MODEL_QUANTIZATION_INCOMPATIBLE",
        message,
        details={
            "device_vendor": rule["device_vendor"],
            "runtime_family": rule["runtime_family"],
            "validated_runtime_version": rule["runtime_version"],
            "validated_backend_version": rule["backend_version"],
            "validated_plugin_version": rule["plugin_version"],
            "capability_source": rule["capability_source"],
            "quantization": rule["quantization"],
            "model_config": str(config_path),
            "recommendation": recommendation or None,
            **details,
        },
    )


def _enforce_quantization_rule(
    rule: dict | None,
    *,
    quantization: object,
    group_sizes: list[int],
    config_path: Path,
) -> None:
    if not rule:
        return
    method = _normalized_quantization(quantization)
    if method != _normalized_quantization(rule.get("quantization")):
        return
    supported = sorted(
        {
            int(value)
            for value in rule.get("supported_group_sizes", [])
            if isinstance(value, int) and value > 0
        }
    )
    unsupported = sorted(set(group_sizes) - set(supported))
    if not supported or not unsupported:
        return

    raise _quantization_failure(
        rule,
        config_path,
        f"{rule['reason']}; model declares weight group_size={unsupported}, "
        f"supported_group_sizes={supported}",
        model_weight_group_sizes=group_sizes,
        supported_group_sizes=supported,
    )


def _mistral_dense_fp8(config_path: Path) -> bool:
    settings = _quantization_settings(config_path)
    groups = settings.get("config_groups")
    ignored = settings.get("ignore", [])
    if (
        settings.get("format") != "float-quantized"
        or not isinstance(ignored, list)
        or any(name not in ("lm_head", "output") for name in ignored)
        or not isinstance(groups, dict)
        or len(groups) != 1
    ):
        return False
    group = next(iter(groups.values()))
    if not isinstance(group, dict) or group.get("targets") != ["Linear"]:
        return False
    for name, strategy, dynamic in (
        ("weights", "tensor", False),
        ("input_activations", "token", True),
    ):
        spec = group.get(name)
        if not (
            isinstance(spec, dict)
            and spec.get("type") == "float"
            and spec.get("num_bits") == 8
            and spec.get("symmetric") is True
            and spec.get("strategy") == strategy
            and spec.get("dynamic") is dynamic
        ):
            return False
    return True


def _check_metax_mistral_fp8(rule: dict, config_path: Path, config, platform) -> None:
    key = getattr(platform, "_enum", None)
    architectures = getattr(config.model_config, "architectures", None)
    load_format = getattr(getattr(config, "load_config", None), "load_format", None)
    if (
        getattr(key, "name", None) != "OOT"
        or getattr(platform, "device_name", None) != "maca"
        or architectures != ["PixtralForConditionalGeneration"]
        or load_format != "mistral"
        or not _mistral_dense_fp8(config_path)
    ):
        return

    # EngineArgs has loaded the plugins. Inspect the resolved registries without
    # importing a vendor package or constructing a potentially custom loader.
    quant = sys.modules.get("vllm_metax.quant_config.compressed_tensors")
    loaders = sys.modules.get("vllm.model_executor.model_loader")
    linear = sys.modules.get("vllm.model_executor.kernels.linear")
    formats = getattr(loaders, "_LOAD_FORMAT_TO_MODEL_LOADER", None)
    kernels = getattr(linear, "_POSSIBLE_FP8_KERNELS", None)
    if (
        type(getattr(config, "quant_config", None))
        is not getattr(quant, "MacaCompressedTensorsConfig", None)
        or not isinstance(formats, dict)
        or "mistral" not in formats
        or formats["mistral"] is not getattr(loaders, "DefaultModelLoader", None)
        or not isinstance(kernels, dict)
        or key in kernels
    ):
        return
    raise _quantization_failure(
        rule,
        config_path,
        "MetaX/MACA has no registered OOT FP8 W8A8 linear kernel for "
        "this compressed-tensors Mistral checkpoint",
        quantization_scheme="FP8 W8A8",
    )


def _tokenizer_identity(tokenizer, *, check_prefix: bool) -> dict:
    """Use fixed synthetic probes so comparison evidence needs no vocabulary digest."""
    backend = getattr(tokenizer, "backend_tokenizer", None) or getattr(
        tokenizer, "_tokenizer", None
    )
    normalizer = getattr(backend, "normalizer", None)
    normalize = getattr(normalizer, "normalize_str", None)
    normalized = normalize("Respond") if callable(normalize) else ""
    identity = {
        "class": type(tokenizer).__name__,
        "normalizer": type(normalizer).__name__ if normalizer is not None else None,
        "normalizer_prepends_marker": normalized.startswith("▁"),
        "normalizer_status": "not_applicable",
        "probe_ids": [
            list(tokenizer.encode(text, add_special_tokens=False))
            for text in ("Respond", "\nassistant")
        ],
    }
    if check_prefix:
        ids = identity["probe_ids"][0]
        if not ids:
            identity["normalizer_status"] = "unverified"
            return identity
        convert = getattr(tokenizer, "convert_ids_to_tokens", None)
        pieces = convert(ids) if callable(convert) else []
        # Metaspace pre-tokenizers and slow SentencePiece implementations can
        # supply an equivalent prefix without a Prepend normalizer.
        equivalent = ids == list(tokenizer.encode(" Respond", add_special_tokens=False))
        preserved = (
            identity["normalizer_prepends_marker"]
            or (bool(pieces) and pieces[0].startswith("▁"))
            or equivalent
        )
        identity["prefix_preserved"] = preserved
        identity["normalizer_status"] = (
            "verified" if preserved else "confirmed_mismatch"
        )
        if not preserved:
            raise PreflightFailure(
                "TOKENIZER_NORMALIZER_MISSING",
                "add_prefix_space=true but the loaded tokenizer dropped the SentencePiece word prefix. "
                "Use a tokenizer with Prepend('▁') or equivalent prefix handling.",
                details={"tokenizer_identity": identity},
            )
    return identity


def _load_tokenizer(path, trust_remote_code):
    try:
        from vllm.tokenizers import get_tokenizer
    except ImportError:
        try:
            from vllm.transformers_utils.tokenizer import get_tokenizer
        except ImportError:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(
                str(path), local_files_only=True, trust_remote_code=trust_remote_code
            )
    return get_tokenizer(str(path), trust_remote_code=trust_remote_code)


def _tokenizer_facts(payload, model):
    path = Path(payload.get("tokenizer") or payload["model_path"])
    if not path.is_absolute() or payload.get("checkpoint_format") == "mistral":
        return {}
    root = path if path.is_dir() else path.parent
    config_path = root / "tokenizer_config.json"
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.is_file()
        else {}
    )
    tokenizer = getattr(model, "tokenizer", None)
    if not callable(getattr(tokenizer, "encode", None)) or isinstance(
        tokenizer, (str, bytes)
    ):
        tokenizer = None
    prefix = config.get("add_prefix_space") is True
    declared = config.get("tokenizer_class")
    if not isinstance(declared, str) or not declared.isidentifier():
        declared = None
    sentencepiece = any(
        (root / name).is_file() for name in ("tokenizer.model", "spiece.model")
    ) or any(
        "SentencePiece" in name
        or name.removesuffix("Fast")
        in {
            "LlamaTokenizer",
            "T5Tokenizer",
            "AlbertTokenizer",
            "XLMRobertaTokenizer",
            "GemmaTokenizer",
            "XLNetTokenizer",
        }
        for name in (declared or "", type(tokenizer).__name__)
    )
    check_prefix = prefix and sentencepiece
    identity = {
        "declared_class": declared,
        "add_prefix_space": prefix,
        "sentencepiece": sentencepiece,
        "normalizer_status": "not_applicable",
    }
    try:
        if tokenizer is None and check_prefix:
            tokenizer = _load_tokenizer(path, bool(payload.get("trust_remote_code")))
        if tokenizer is not None:
            identity.update(_tokenizer_identity(tokenizer, check_prefix=check_prefix))
        elif check_prefix:
            identity["normalizer_status"] = "unverified"
    except PreflightFailure:
        raise
    except Exception as exc:
        # Optional identity probes must not turn loader failures into model errors.
        identity["probe_error"] = type(exc).__name__
        if check_prefix:
            identity["normalizer_status"] = "unverified"
    return {"tokenizer_identity": identity}


def _engine_config(payload: dict):
    model_path = str(payload["model_path"])
    explicit_dp = "data_parallel_size" in payload
    data_parallel_size = payload.get("data_parallel_size", 1)
    if type(data_parallel_size) is not int or data_parallel_size < 1:
        raise PreflightFailure(
            "PREFLIGHT_INPUT_INVALID", "data_parallel_size must be a positive integer"
        )
    declared_quantization = str(payload.get("quantization") or "").strip().lower()
    native_mistral = payload.get("checkpoint_format") == "mistral"
    config_quantization, config_group_sizes, config_path = _local_quantization_metadata(
        model_path, native_mistral=native_mistral
    )
    expected_quantization = _validate_quantization_methods(
        declared=declared_quantization,
        configured=config_quantization,
        config_path=config_path,
    )
    versions = _distribution_versions()
    quantization_rule = _validated_quantization_rule(
        payload,
        versions,
        expected_quantization,
    )
    _enforce_quantization_rule(
        quantization_rule,
        quantization=expected_quantization,
        group_sizes=config_group_sizes,
        config_path=config_path,
    )

    from vllm.engine.arg_utils import EngineArgs
    from vllm.platforms import current_platform

    candidates = {
        "model": model_path,
        "tokenizer": str(payload.get("tokenizer") or model_path),
        "trust_remote_code": bool(payload.get("trust_remote_code", False)),
        "max_model_len": int(payload["max_model_len"]),
        "tensor_parallel_size": int(payload.get("tensor_parallel_size", 1)),
        "dtype": payload.get("dtype") or "auto",
        "gpu_memory_utilization": float(payload.get("gpu_memory_utilization", 0.8)),
        "max_num_seqs": int(payload.get("max_num_seqs", 16)),
        "generation_config": str(payload.get("generation_config") or "vllm"),
    }
    supported = inspect.signature(EngineArgs).parameters
    language_model_only = bool(payload.get("language_model_only", False))
    if language_model_only:
        if "language_model_only" not in supported:
            raise PreflightFailure(
                "BACKEND_API_INCOMPATIBLE",
                "installed vLLM does not support language_model_only",
                details={"unsupported_fields": ["language_model_only"]},
            )
        candidates["language_model_only"] = True
    required = {"model", "tokenizer", "max_model_len", "tensor_parallel_size", "dtype"}
    formats = {}
    if native_mistral:
        formats = {
            "config_format": "mistral",
            "load_format": "mistral",
            "tokenizer_mode": "mistral",
        }
    elif "load_format" in payload:
        formats["load_format"] = payload["load_format"]
    candidates.update(formats)
    required.update(formats)
    if explicit_dp:
        candidates["data_parallel_size"] = data_parallel_size
        required.add("data_parallel_size")
    batch_tokens = payload.get("max_num_batched_tokens")
    if batch_tokens is not None:
        if isinstance(batch_tokens, str):
            from vllm.utils.argparse_utils import human_readable_int

            batch_tokens = human_readable_int(batch_tokens)
        candidates["max_num_batched_tokens"] = batch_tokens
        required.add("max_num_batched_tokens")
    unsupported = sorted(
        key for key in candidates if key in required and key not in supported
    )
    if unsupported:
        details = {"unsupported_fields": unsupported}
        if "data_parallel_size" in unsupported:
            details.update(
                declared_data_parallel_size=data_parallel_size,
                resolved_data_parallel_size=None,
            )
        raise PreflightFailure(
            "BACKEND_API_INCOMPATIBLE",
            f"installed vLLM EngineArgs lacks required preflight fields: {unsupported}",
            details=details,
        )
    kwargs = {key: value for key, value in candidates.items() if key in supported}
    config = EngineArgs(**kwargs).create_engine_config()
    scheduler = getattr(config, "scheduler_config", None)
    resolved_batch = getattr(scheduler, "max_num_batched_tokens", None)
    if batch_tokens is not None and resolved_batch != batch_tokens:
        raise PreflightFailure(
            "MODEL_CONFIG_INCOMPATIBLE",
            f"vLLM resolved max_num_batched_tokens={resolved_batch!r}, expected {batch_tokens}",
            details={
                "declared_max_num_batched_tokens": batch_tokens,
                "resolved_max_num_batched_tokens": resolved_batch,
            },
        )
    resolved_format = getattr(getattr(config, "load_config", None), "load_format", None)
    if formats.get("load_format") == "bitsandbytes" and resolved_format not in (
        None,
        "bitsandbytes",
    ):
        raise PreflightFailure(
            "BACKEND_API_INCOMPATIBLE",
            f"vLLM resolved load_format={resolved_format!r}, expected bitsandbytes",
            details={
                "declared_load_format": "bitsandbytes",
                "resolved_load_format": str(resolved_format),
            },
        )
    parallel_config = getattr(config, "parallel_config", None)
    resolved_dp = getattr(parallel_config, "data_parallel_size", None)
    if type(resolved_dp) is not int or resolved_dp < 1:
        resolved_dp = None
    if resolved_dp != data_parallel_size and (
        resolved_dp is not None or data_parallel_size > 1
    ):
        raise PreflightFailure(
            "MODEL_CONFIG_INCOMPATIBLE",
            f"vLLM parallel_config resolved data_parallel_size={resolved_dp!r}, expected {data_parallel_size}",
            details={
                "declared_data_parallel_size": data_parallel_size,
                "resolved_data_parallel_size": resolved_dp,
            },
        )
    model = config.model_config
    resolved_quantization = getattr(model, "quantization", None)
    effective_quantization = _validate_quantization_methods(
        declared=declared_quantization,
        configured=config_quantization,
        resolved=resolved_quantization,
        config_path=config_path,
    )
    hf_config = getattr(model, "hf_config", None)
    quantization_rule = _validated_quantization_rule(
        payload,
        versions,
        effective_quantization,
    )
    _enforce_quantization_rule(
        quantization_rule,
        quantization=effective_quantization,
        group_sizes=config_group_sizes,
        config_path=config_path,
    )
    if native_mistral and quantization_rule:
        _check_metax_mistral_fp8(
            quantization_rule, config_path, config, current_platform
        )
    return {
        "backend": "vllm",
        **(payload.get("rendering") or {}).get("facts", {}),
        "warnings": (payload.get("rendering") or {}).get("warnings", []),
        **_tokenizer_facts(payload, model),
        "python_executable": sys.executable,
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
        "packages": versions,
        "platform": getattr(current_platform, "device_name", None)
        or current_platform.__class__.__name__,
        "model_path": str(Path(model_path).resolve()),
        "architectures": list(getattr(model, "architectures", None) or []),
        "model_type": getattr(hf_config, "model_type", None),
        "quantization": resolved_quantization,
        "declared_quantization": declared_quantization or None,
        "quantization_group_sizes": config_group_sizes,
        "dtype": str(getattr(model, "dtype", None)),
        "max_model_len": int(model.max_model_len),
        "tensor_parallel_size": int(payload.get("tensor_parallel_size", 1)),
        "data_parallel_size": data_parallel_size,
        "data_parallel_size_source": "explicit_config"
        if explicit_dp
        else "adapter_default",
        "resolved_data_parallel_size": resolved_dp,
        "resolved_max_num_batched_tokens": resolved_batch,
        "language_model_only": language_model_only,
        "resolved_load_format": str(resolved_format)
        if resolved_format is not None
        else None,
        **formats,
        **(
            {
                "checkpoint_format": "mistral",
                "model_config": str(config_path),
            }
            if native_mistral
            else {}
        ),
        "weights_loaded": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", required=True)
    args = parser.parse_args()
    try:
        payload = json.loads(args.payload)
        if not isinstance(payload, dict):
            raise TypeError("preflight payload must be a JSON object")
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        result = {
            "schema_version": "1.0",
            "status": "failed",
            "error": {"code": "PREFLIGHT_INPUT_INVALID", "message": message},
        }
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        raise SystemExit(2)
    try:
        result = {
            "schema_version": "1.0",
            "status": "passed",
            "facts": _engine_config(payload),
        }
        returncode = 0
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        code = (
            exc.code
            if isinstance(exc, PreflightFailure)
            else "MODEL_CONFIG_INCOMPATIBLE"
        )
        error = {"code": code, "message": message}
        if isinstance(exc, PreflightFailure) and exc.details:
            error["details"] = exc.details
        result = {
            "schema_version": "1.0",
            "status": "failed",
            "error": error,
        }
        returncode = 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    raise SystemExit(returncode)


if __name__ == "__main__":
    main()
