"""Read the on-disk inputs of a managed vLLM checkpoint without loading a model."""

from __future__ import annotations

import json
import os
import stat
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from model_evaluation.sdk.jsonutil import loads as json_loads_strict
from model_evaluation.sdk.runtime import AdapterError


class CheckpointInputError(AdapterError):
    def __init__(self, message: str, *, details: dict):
        super().__init__("DEPENDENCY_MISSING", message, details=details)


@contextmanager
def _read_file(path: Path):
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("expected a regular file")
        with path.open("rb") as stream:
            yield stream
    except (OSError, ValueError, BadZipFile, RecursionError) as exc:
        raise CheckpointInputError(
            f"{path}: {exc}", details={"path": str(path)}
        ) from exc


def _json_object(path: Path) -> dict:
    with _read_file(path) as stream:
        obj = json_loads_strict(stream.read().decode("utf-8"))
        if not isinstance(obj, dict) or not obj:
            raise ValueError("expected a non-empty JSON object")
        return obj


def _input_file(path: Path, *, pytorch: bool = False) -> None:
    with _read_file(path) as stream:
        magic = stream.read(4)
        if not magic:
            raise ValueError("file is empty")
        if pytorch and magic == b"PK\x03\x04":
            # Opening the archive reads the directory and detects a missing ZIP tail.
            with ZipFile(stream) as archive:
                if not archive.infolist():
                    raise ValueError("PyTorch archive is empty")
        elif pytorch and (len(magic) < 4 or not magic.startswith(b"\x80")):
            raise ValueError("unrecognized PyTorch checkpoint header")


def _safetensors_shard(path: Path, expected_keys: set[str]) -> None:
    with _read_file(path) as stream:
        prefix = stream.read(8)
        length = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 0 < length <= 100_000_000:
            raise ValueError("invalid safetensors header length")
        raw = stream.read(length)
        if len(raw) != length or not raw.startswith(b"{"):
            raise ValueError("invalid or truncated safetensors header")
        header = json_loads_strict(raw.decode("utf-8"))
        header.pop("__metadata__", None)
        if not header:
            raise ValueError("safetensors header contains no tensors")
        missing = expected_keys.difference(header)
        if missing:
            raise ValueError(f"indexed tensor {min(missing)!r} is absent from shard")

        offsets = []
        for key, tensor in header.items():
            pair = tensor.get("data_offsets") if isinstance(tensor, dict) else None
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(offset) is not int for offset in pair)
                or not 0 <= pair[0] <= pair[1]
            ):
                raise ValueError(f"invalid safetensors offsets for {key!r}")
            offsets.append(pair)
        end = 0
        for begin, limit in sorted(offsets):
            if begin != end:
                raise ValueError("safetensors tensor offsets have a gap or overlap")
            end = limit
        size = 8 + length + end
        if os.fstat(stream.fileno()).st_size != size:
            raise ValueError(
                f"safetensors length disagrees with header (expected {size} bytes)"
            )
        if end:
            stream.seek(-1, os.SEEK_END)
            if not stream.read(1):
                raise ValueError("safetensors payload tail is unreadable")


def _indexed_shards(index: Path, suffix: str) -> dict[str, set[str]]:
    with _read_file(index) as stream:
        obj = json_loads_strict(stream.read().decode("utf-8"))
        weights = obj.get("weight_map") if isinstance(obj, dict) else None
        if not isinstance(weights, dict) or not weights:
            raise ValueError("weight_map must be a non-empty object")
        shards = defaultdict(set)
        for key, name in weights.items():
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or Path(name).suffix != suffix
            ):
                raise ValueError(
                    f"weight_map has an invalid shard name for {key!r}: {name!r}"
                )
            shards[name].add(key)
        return shards


def _weights(root: Path) -> None:
    for index_name, pattern, suffix in (
        ("model.safetensors.index.json", "*.safetensors", ".safetensors"),
        ("pytorch_model.bin.index.json", "pytorch_model*.bin", ".bin"),
    ):
        index = root / index_name
        if index.exists() or index.is_symlink():
            shards = _indexed_shards(index, suffix)
        else:
            files = sorted(root.glob(pattern))
            if not files:
                continue
            if any("-of-" in path.stem for path in files):
                raise CheckpointInputError(
                    f"{index}: weight shards are present but the index is missing",
                    details={"path": str(index)},
                )
            shards = {path.name: set() for path in files}
        for name, keys in sorted(shards.items()):
            if suffix == ".safetensors":
                _safetensors_shard(root / name, keys)
            else:
                _input_file(root / name, pytorch=True)
        return
    raise CheckpointInputError(
        f"{root}: no safetensors or PyTorch model weights found",
        details={"path": str(root)},
    )


def _tokenizer(path: Path) -> None:
    if not path.is_dir():
        if path.suffix == ".json":
            _json_object(path)
        else:
            _input_file(path)
        return
    config = path / "tokenizer_config.json"
    if config.exists():
        _json_object(config)
    for name in (
        "tokenizer.json",
        "tokenizer.model",
        "spiece.model",
        "vocab.txt",
        "vocab.json",
    ):
        candidate = path / name
        if candidate.exists():
            if candidate.suffix == ".json":
                _json_object(candidate)
            else:
                _input_file(candidate)
            if name == "vocab.json":
                _input_file(path / "merges.txt")
            return
    raise CheckpointInputError(
        f"{path}: no tokenizer vocabulary or model found",
        details={"path": str(path)},
    )


def _processor(root: Path) -> None:
    errors = []
    for name in ("processor_config.json", "preprocessor_config.json"):
        path = root / name
        try:
            config = _json_object(path)
            if name == "preprocessor_config.json" or config.get("image_processor"):
                return
            errors.append(f"{path}: no embedded image_processor")
        except CheckpointInputError as exc:
            errors.append(str(exc))
    raise CheckpointInputError(
        f"{root}: no readable image processor configuration ({'; '.join(errors)})",
        details={"path": str(root)},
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


def check_inputs(inputs: dict, context: dict) -> dict:
    model = inputs["model"]
    deployment = inputs["deployment"]
    requires_images = inputs.get("input_modality") == "image_text"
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
    _json_object(root / "config.json")
    if tokenizer.is_absolute():
        _tokenizer(tokenizer)
    if requires_images:
        _processor(root)
    _weights(root)
    return {}
