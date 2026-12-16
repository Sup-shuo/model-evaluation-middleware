"""Read the on-disk inputs of a managed vLLM checkpoint without loading a model."""

from __future__ import annotations

import json
from pathlib import Path

from model_evaluation.sdk.checkpoint_inputs import (
    CheckpointInputError,
    json_object,
    processor,
    safetensors_shard,
    weights,
)
from model_evaluation.sdk.checkpoint_inputs import tokenizer as check_tokenizer
from model_evaluation.sdk.jsonutil import reject_non_finite
from model_evaluation.sdk.runtime import AdapterError

from .impl import _CONTEXT_LIMITS, _data_parallel_size, _extra, effective_max_model_len
from .rendering import rendering, visual_input


def _load_tekken(text: str) -> dict:
    def read_pairs(pairs):
        obj = {}
        for key, value in pairs:
            # Published Pixtral Tekken repeats identical multimodal metadata.
            if key in obj and (
                key != "multimodal"
                or json.dumps(obj[key], sort_keys=True)
                != json.dumps(value, sort_keys=True)
            ):
                raise ValueError(f"duplicate JSON key: {key}")
            obj[key] = value
        return obj

    result = json.loads(text, object_pairs_hook=read_pairs)
    reject_non_finite(result)
    return result


def _mistral_inputs(root: Path, tokenizer: Path, *, requires_images: bool) -> None:
    config_path = root / "params.json"
    config = json_object(config_path)
    if requires_images and not (
        isinstance(config.get("vision_encoder"), dict) and config["vision_encoder"]
    ):
        raise CheckpointInputError(
            f"{config_path}: image input requires a native vision_encoder",
            details={"path": str(config_path)},
        )
    if tokenizer.is_absolute():
        tekken_path = tokenizer / "tekken.json" if tokenizer.is_dir() else tokenizer
        tekken = json_object(tekken_path, loads=_load_tekken)
        for key, expected_type in (("config", dict), ("vocab", list)):
            if not isinstance(tekken.get(key), expected_type) or not tekken[key]:
                raise CheckpointInputError(
                    f"{tekken_path}: missing native Tekken {key}",
                    details={"path": str(tekken_path)},
                )
        if requires_images and not (
            isinstance(tekken.get("multimodal"), dict) and tekken["multimodal"]
        ):
            raise CheckpointInputError(
                f"{tekken_path}: missing native multimodal tokenizer configuration",
                details={"path": str(tekken_path)},
            )
    shard = root / "consolidated.safetensors"
    other_shards = sorted(
        path.name for path in root.glob("consolidated*.safetensors") if path != shard
    )
    if other_shards:
        raise CheckpointInputError(
            f"{root}: single-file Mistral route has additional consolidated files: {other_shards}",
            details={"path": str(root)},
        )
    tensors = safetensors_shard(shard, {"tok_embeddings.weight", "norm.weight"})
    layer_count = config.get("n_layers")
    if type(layer_count) is not int or layer_count < 1:
        raise CheckpointInputError(
            f"{config_path}: expected a positive n_layers",
            details={"path": str(config_path)},
        )
    layer_ids = {
        parts[1]
        for key in tensors
        if (parts := key.split(".", 2))[0] == "layers" and len(parts) == 3
    }
    if len(layer_ids) != layer_count or any(
        str(index) not in layer_ids for index in range(layer_count)
    ):
        raise CheckpointInputError(
            f"{shard}: consolidated Mistral language layers do not match n_layers",
            details={"path": str(shard)},
        )
    if requires_images:
        vision = config["vision_encoder"]
        visual_parts = ["vision_encoder", "vision_language_adapter"]
        if vision.get("mm_projector_id") == "patch_merge":
            visual_parts.append("patch_merger")
        if vision.get("add_pre_mm_projector_layer_norm"):
            visual_parts.append("pre_mm_projector_norm")
        for part in visual_parts:
            if not any(key.startswith(f"{part}.") for key in tensors):
                raise CheckpointInputError(
                    f"{shard}: Mistral checkpoint is missing {part} tensors",
                    details={"path": str(shard)},
                )


def _image_limit(extra: list[str]) -> int | None:
    """Read vLLM's JSON and dotted forms in command-line order."""
    limit = None
    for index, argument in enumerate(extra):
        flag, separator, value = argument.partition("=")
        flag = flag.replace("_", "-")
        if flag not in (
            "--limit-mm-per-prompt",
            "--limit-mm-per-prompt.image",
            "--limit-mm-per-prompt.image.count",
        ):
            continue
        if not separator and index + 1 < len(extra):
            value = extra[index + 1]
        try:
            setting = json.loads(value)
        except ValueError as exc:
            raise ValueError(f"{flag} requires a valid JSON argument") from exc
        if flag == "--limit-mm-per-prompt":
            if not isinstance(setting, dict):
                raise ValueError(f"{flag} requires a JSON object")
            setting = setting.get("image")
        if isinstance(setting, dict):
            setting = setting.get("count")
        if setting is not None and (type(setting) is not int or setting < 0):
            raise ValueError(f"{flag} image limit must be a non-negative integer")
        if setting is not None:
            limit = setting
    return limit


def _validate_vllm(params: dict, *, requires_images: bool) -> tuple[str, str] | None:
    memory = params.get("gpu_memory_utilization", 0.8)
    if type(memory) not in (int, float) or not 0 < memory <= 1:
        return "gpu_memory_utilization", f"expected a number in (0, 1], got {memory!r}"
    language_only = params.get("language_model_only", False)
    if type(language_only) is not bool:
        return "language_model_only", f"expected a boolean, got {language_only!r}"
    if not requires_images:
        return None
    if language_only:
        return "language_model_only", "image input requires language_model_only=false"
    try:
        image_limit = _image_limit(params.get("extra_args") or [])
    except ValueError as exc:
        return "extra_args", str(exc)
    if image_limit == 0:
        return "extra_args", "limit-mm-per-prompt disables image input (image=0)"
    return None


def _extended_context(config: dict, requested: int) -> bool:
    maximum = config.get("model_max_length")
    if type(maximum) is int and maximum >= requested:
        return True
    for key in ("rope_scaling", "rope_parameters"):
        rope = config.get(key)
        if not isinstance(rope, dict):
            continue
        # Hybrid models can configure RoPE separately for each attention type.
        layers = (
            rope.values()
            if all(isinstance(v, dict) for v in rope.values())
            else (rope,)
        )
        for layer in layers:
            method = layer.get("rope_type", layer.get("type", "default"))
            if method not in (None, "default", "none"):
                return True
    return False


def _check_text_config(path: Path, requested: int, load_format: str | None) -> None:
    config = json_object(path)
    text = config.get("text_config") or config
    if not isinstance(text, dict):
        raise CheckpointInputError(
            f"{path}: expected a text_config object", details={"path": str(path)}
        )
    if load_format == "bitsandbytes":
        quant = config.get("quantization_config")
        if quant is None:
            quant = text.get("quantization_config")
        if not isinstance(quant, dict) or quant.get("quant_method") != "bitsandbytes":
            raise AdapterError(
                "MODEL_METADATA_INCONSISTENT",
                f"bitsandbytes loader requires prequantized bitsandbytes metadata in {path}",
                details={"path": str(path), "parameter": "load_format"},
            )
    layers = text.get("layer_types")
    count = text.get("num_hidden_layers")
    if (
        text.get("model_type") in {"qwen3_5_text", "qwen3_5_moe_text"}
        and isinstance(layers, list)
        and type(count) is int
        and len(layers) != count
    ):
        raise CheckpointInputError(
            f"{path}: layer_types has {len(layers)} entries for {count} layers",
            details={"path": str(path)},
        )
    # vLLM uses the shortest language limit unless model_max_length is explicit.
    limit = text.get("model_max_length")
    key = "model_max_length"
    if type(limit) is not int or limit <= 0:
        limits = [
            (text[k], k)
            for k in _CONTEXT_LIMITS
            if type(text.get(k)) is int and text[k] > 0
        ]
        if not limits:
            return
        limit, key = min(limits)
    if (
        limit < requested
        and not _extended_context(text, requested)
        and not _extended_context(config, requested)
    ):
        raise AdapterError(
            "CONFIG_CONFLICT",
            f"max_model_len={requested} exceeds {key}={limit} in {path}",
            details={"path": str(path), "parameter": "max_model_len"},
        )


def check_inputs(inputs: dict, context: dict) -> dict:
    model = inputs["model"]
    deployment = inputs["deployment"]
    requires_images = visual_input(inputs)
    params = deployment.get("parameters") or {}
    issue = _validate_vllm(params, requires_images=requires_images)
    if issue:
        field, reason = issue
        raise AdapterError(
            "CONFIG_CONFLICT",
            reason,
            details={"parameter": field},
        )
    location = deployment.get("model_location") or {}
    if not location.get("local_path"):
        raise AdapterError(
            "CONFIG_INVALID", "managed backend requires model_location.local_path"
        )
    root = Path(location["local_path"])
    tokenizer_ref = (model.get("tokenizer") or {}).get("ref")
    tokenizer = Path(location.get("tokenizer_path") or tokenizer_ref or root)
    _, load_format, _ = _extra(params, _data_parallel_size(params))
    diagnostics = rendering(inputs, context, tokenizer)
    if params.get("checkpoint_format") == "mistral":
        _mistral_inputs(root, tokenizer, requires_images=requires_images)
        return diagnostics
    requested = effective_max_model_len(params, model)
    _check_text_config(root / "config.json", requested, load_format)
    if tokenizer.is_absolute():
        warning = check_tokenizer(tokenizer, max_model_len=requested)
        if warning:
            diagnostics["warnings"].append(warning)
    if requires_images:
        processor(root)
    weights(root, load_format=load_format)
    return diagnostics
