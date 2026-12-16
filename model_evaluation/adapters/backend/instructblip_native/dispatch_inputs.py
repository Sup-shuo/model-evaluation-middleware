from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from model_evaluation.sdk.checkpoint_inputs import (
    indexed_shards,
    input_file,
    json_object,
    processor,
    read_file,
    safetensors_shard,
    tokenizer,
)
from model_evaluation.sdk.runtime import AdapterError

from .driver import validate_language

# Native non-quantized Transformers InstructBLIP tensors and integer buffers.
_NATIVE_DTYPES = frozenset(
    {
        "F64",
        "F32",
        "BF16",
        "F16",
        "I64",
        "I32",
        "I16",
        "I8",
        "U64",
        "U32",
        "U16",
        "U8",
        "BOOL",
    }
)


def _t5_shapes(root, shards, config):
    # Inspect only the small headers of shards already validated by the SDK.
    patch = "vision_model.embeddings.patch_embedding.weight"
    position = "vision_model.embeddings.position_embedding"
    biases = {
        f"language_model.{stack}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"
        for stack in ("encoder", "decoder")
    }
    keys = biases | {patch, position}
    shapes = {}
    for name, expected in shards.items():
        if expected and not expected.intersection(keys):
            continue
        with read_file(root / name) as stream:
            length = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(length))
        shapes.update({key: header[key]["shape"] for key in keys & header.keys()})
    text = config["text_config"]
    relative = [text["relative_attention_num_buckets"], text["num_heads"]]
    if any(shapes.get(key) != relative for key in biases):
        raise ValueError(
            "T5 encoder and decoder relative attention tables must match config"
        )
    image = json_object(root / "preprocessor_config.json")
    size = image.get("size") or {}
    if image.get("image_processor_type") != "BlipImageProcessor" or not image.get(
        "do_resize"
    ):
        raise ValueError("Expected a resizing BlipImageProcessor")
    if not isinstance(size, dict) or not all(size.get(k) for k in ("height", "width")):
        raise ValueError("Expected explicit BLIP preprocessor size (height, width)")
    hidden, _, height, width = shapes[patch]
    rows, columns = size["height"] // height, size["width"] // width
    if shapes[position] != [1, 1 + rows * columns, hidden]:
        raise ValueError(
            "BLIP preprocessor size differs from the vision position table"
        )
    return {"image_size": size, "vision_positions": shapes[position][1]}


def validate_checkpoint(
    root: Path, context_length: int, language_model: str = "decoder_only", dtype=None
) -> dict:
    config = json_object(root / "config.json")
    try:
        if config.get("model_type") != "instructblip":
            raise ValueError("Expected a native InstructBLIP config")
        validate_language(
            SimpleNamespace(**config["text_config"]),
            config.get("use_decoder_only_language_model"),
            language_model,
            context_length,
            dtype,
        )
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise AdapterError(
            "COMPATIBILITY_ERROR", f"{root / 'config.json'}: {exc}"
        ) from exc

    processor(root)
    processor_config = root / "processor_config.json"
    if processor_config.exists() or processor_config.is_symlink():
        settings = json_object(processor_config)
        if settings.get(
            "num_query_tokens", config.get("num_query_tokens")
        ) != config.get("num_query_tokens"):
            raise AdapterError(
                "COMPATIBILITY_ERROR",
                f"{processor_config}: processor and model image query counts differ",
            )
    language_tokenizer = json_object(root / "tokenizer_config.json")
    if (
        language_model == "t5"
        and language_tokenizer.get("tokenizer_class") != "T5Tokenizer"
    ):
        raise AdapterError(
            "COMPATIBILITY_ERROR", f"{root}: expected a native T5Tokenizer"
        )
    qformer_root = root / "qformer_tokenizer"
    qformer_tokenizer = json_object(qformer_root / "tokenizer_config.json")
    for directory, tokenizer_config in (
        (root, language_tokenizer),
        (qformer_root, qformer_tokenizer),
    ):
        tokenizer(directory)
        slow_vocabulary = {
            "LlamaTokenizer": "tokenizer.model",
            "T5Tokenizer": "spiece.model",
            "BertTokenizer": "vocab.txt",
        }
        if filename := slow_vocabulary.get(tokenizer_config.get("tokenizer_class")):
            input_file(directory / filename)

    index = root / "model.safetensors.index.json"
    indexed = index.exists() or index.is_symlink()
    shards = (
        indexed_shards(index, ".safetensors")
        if indexed
        else {"model.safetensors": set()}
    )
    tensors = set()
    for name, expected in sorted(shards.items()):
        tensors.update(
            safetensors_shard(
                root / name, expected, indexed=indexed, allowed_dtypes=_NATIVE_DTYPES
            )
        )
    missing = {"query_tokens", "language_projection.weight"} - tensors
    for component in ("vision_model", "qformer", "language_model"):
        if not any(key.startswith(f"{component}.") for key in tensors):
            missing.add(component)
    if missing:
        raise AdapterError(
            "COMPATIBILITY_ERROR",
            f"{root}: missing InstructBLIP tensors for {', '.join(sorted(missing))}",
        )
    details = {}
    if language_model == "t5":
        try:
            details = _t5_shapes(root, shards, config)
        except (ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
            raise AdapterError("COMPATIBILITY_ERROR", f"{root}: {exc}") from exc
    return {
        "context_length": context_length,
        "language_model": language_model,
        **details,
        "weight_shards": len(shards),
        "weights_loaded": False,
    }
