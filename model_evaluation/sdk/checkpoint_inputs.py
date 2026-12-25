"""Read local checkpoint metadata and weight boundaries without loading a model."""

from __future__ import annotations

import math
import os
import re
import stat
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from model_evaluation.sdk.jsonutil import loads as json_loads_strict
from model_evaluation.sdk.runtime import AdapterError

# Only byte-aligned, known storage widths are interpreted here. Backends own newer
# and packed dtypes; their bounds and payload readability are still checked.
_DTYPE_BYTES = {
    "BOOL": 1,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


class CheckpointInputError(AdapterError):
    def __init__(self, message: str, *, details: dict):
        super().__init__("DEPENDENCY_MISSING", message, details=details)


@contextmanager
def read_file(path: Path):
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("expected a regular file")
        with path.open("rb") as stream:
            yield stream
    except (OSError, ValueError, BadZipFile, RecursionError) as exc:
        details = {"path": str(path)}
        if isinstance(exc, OSError) and exc.errno is not None:
            details["errno"] = exc.errno
        raise CheckpointInputError(f"{path}: {exc}", details=details) from exc


def json_object(path: Path, *, loads=json_loads_strict) -> dict:
    with read_file(path) as stream:
        obj = loads(stream.read().decode("utf-8"))
        if not isinstance(obj, dict) or not obj:
            raise ValueError("expected a non-empty JSON object")
        return obj


def input_file(path: Path, *, pytorch: bool = False) -> None:
    with read_file(path) as stream:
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


def _check_tensor_extent(tensor: dict, key: str, size: int) -> None:
    dtype = tensor.get("dtype")
    shape = tensor.get("shape")
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"invalid safetensors dtype for {key!r}")
    if not isinstance(shape, list) or any(
        type(dim) is not int or dim < 0 for dim in shape
    ):
        raise ValueError(f"invalid safetensors shape for {key!r}")
    width = _DTYPE_BYTES.get(dtype)
    if (0 in shape) != (size == 0) or (
        width is not None and math.prod(shape) * width != size
    ):
        raise ValueError(
            f"safetensors data interval disagrees with dtype and shape for {key!r}"
        )


def safetensors_shard(
    path: Path,
    expected_keys: set[str],
    *,
    indexed: bool = False,
    allowed_dtypes: frozenset[str] | None = None,
) -> set[str]:
    with read_file(path) as stream:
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
        if indexed and (extra := header.keys() - expected_keys):
            raise ValueError(f"unindexed tensor {min(extra)!r} in shard")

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
            _check_tensor_extent(tensor, key, pair[1] - pair[0])
            if allowed_dtypes is not None and tensor["dtype"] not in allowed_dtypes:
                raise ValueError(
                    f"unsupported safetensors dtype for {key!r}: {tensor['dtype']}"
                )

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
        return set(header)


def indexed_shards(index: Path, suffix: str) -> dict[str, set[str]]:
    with read_file(index) as stream:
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


def weights(root: Path, *, load_format: str | None = None) -> None:
    if load_format == "pt":
        # vLLM's explicit pt loader skips training state and does not use HF .bin files.
        files = sorted(
            path
            for path in root.glob("*.pt")
            if not path.name.endswith(("optimizer.pt", "scheduler.pt", "scaler.pt"))
        )
        if not files:
            raise CheckpointInputError(
                f"{root}: no PyTorch .pt model weights found",
                details={"path": str(root)},
            )
        for path in files:
            input_file(path, pytorch=True)
        return

    for index_name, pattern, suffix in (
        ("model.safetensors.index.json", "*.safetensors", ".safetensors"),
        ("pytorch_model.bin.index.json", "pytorch_model*.bin", ".bin"),
    ):
        index = root / index_name
        if index.exists() or index.is_symlink():
            shards = indexed_shards(index, suffix)
        else:
            files = sorted(root.glob(pattern))
            if not files:
                if load_format == "safetensors":
                    raise CheckpointInputError(
                        f"{root}: no safetensors model weights found",
                        details={"path": str(root)},
                    )
                continue
            if any("-of-" in path.stem for path in files):
                raise CheckpointInputError(
                    f"{index}: weight shards are present but the index is missing",
                    details={"path": str(index)},
                )
            shards = {path.name: set() for path in files}
        for name, keys in sorted(shards.items()):
            if suffix == ".safetensors":
                safetensors_shard(root / name, keys, indexed=bool(keys))
            else:
                input_file(root / name, pytorch=True)
        return
    raise CheckpointInputError(
        f"{root}: no safetensors or PyTorch model weights found",
        details={"path": str(root)},
    )


_CONTENT = re.compile(
    r"""\w+(?:\s*\[\s*-?\d+\s*\])?\s*(?:\.\s*content\b|\[\s*['"]content['"]\s*\])"""
)
_LOOP = re.compile(r"for\s+\w+\s+in\s+(.+?)(?:\s*\||\s+if\b|$)", re.S)
_MACRO = re.compile(
    r"{%[-+]?\s*macro\s+(\w+)\s*\((.*?)\)\s*[-+]?%}(.*?){%[-+]?\s*endmacro\s*[-+]?%}",
    re.S,
)
_STATEMENT = re.compile(r"{%[-+]?\s*(.*?)\s*[-+]?%}", re.S)


def _structured_macro_calls(template: str, body: str) -> bool:
    """Link loops over macro parameters to content arguments at live call sites."""
    for name, parameters, definition in _MACRO.findall(template):
        params = [p.partition("=")[0].strip() for p in parameters.split(",")]
        loops = {
            loop[1].strip()
            for statement in _STATEMENT.findall(definition)
            if (loop := _LOOP.match(statement))
        }
        for call in re.finditer(rf"\b{name}\s*\(([^()]*)\)", body):
            if any(_CONTENT.fullmatch(expr) for expr in loops):
                return True
            for index, arg in enumerate(call[1].split(",")):
                keyword, sep, value = arg.partition("=")
                if not sep:
                    if index >= len(params):
                        break
                    keyword, value = params[index], arg
                if keyword.strip() in loops and _CONTENT.fullmatch(value.strip()):
                    return True
    return False


def template_traits(template: str) -> dict:
    """Recognize a small subset of Jinja statements without executing the template."""
    cleaned = re.sub(
        r"{#.*?#}|{%-?\s*raw\s*-?%}.*?{%-?\s*endraw\s*-?%}", "", template, flags=re.S
    )
    body = _MACRO.sub("", cleaned)
    calls = "\n".join(re.findall(r"{{.*?}}|{%.*?%}", body, re.S))
    structured = _structured_macro_calls(cleaned, calls)
    disabled = False
    depth = 0
    for statement in _STATEMENT.findall(body):
        loop = _LOOP.match(statement)
        if loop and _CONTENT.fullmatch(loop[1].strip()):
            structured = True
        # A default inside "if enable_thinking is not defined" is overridable.
        if re.match(r"(if|for|macro|block|call|with)\b", statement):
            depth += 1
        elif re.fullmatch(r"end(if|for|macro|block|call|with)", statement):
            depth = max(0, depth - 1)
        elif not depth and (
            assignment := re.fullmatch(r"set\s+enable_thinking\s*=\s*(.+)", statement)
        ):
            value = assignment[1].strip()
            while value.startswith("(") and value.endswith(")"):
                value = value[1:-1].strip()
            disabled = value in ("false", "False", "0")
    return {"structured_content": structured, "thinking_forced_off": disabled}


def tokenizer_config(path: Path) -> dict:
    config = (path if path.is_dir() else path.parent) / "tokenizer_config.json"
    return json_object(config) if config.exists() else {}


def chat_template(
    path: Path, override: str | None, *, cwd: Path | None = None
) -> tuple[str, str]:
    """Follow explicit template, standalone Jinja, then tokenizer defaults."""
    if override:
        if "{" in override or "\n" in override:
            return override, "explicit_inline"
        candidate = Path(override)
        if not candidate.is_absolute() and cwd:
            candidate = cwd / candidate
        if candidate.is_file():
            with read_file(candidate) as stream:
                return stream.read().decode(), "explicit_file"
        return override, "explicit_inline"
    if not path.is_absolute():
        return "", "unresolved"
    directory = path if path.is_dir() else path.parent
    candidate = directory / "chat_template.jinja"
    if candidate.is_file():
        with read_file(candidate) as stream:
            return stream.read().decode(), "chat_template.jinja"
    value = tokenizer_config(path).get("chat_template")
    if isinstance(value, list):
        value = next(
            (
                entry.get("template")
                for entry in value
                if isinstance(entry, dict) and entry.get("name") == "default"
            ),
            None,
        )
    if isinstance(value, dict):
        value = value.get("default")
    if isinstance(value, str) and value:
        return value, "tokenizer_config.json"
    return "", "unresolved"


def _check_truncation(
    path: Path, data: dict, target: int, declared: object
) -> dict | None:
    truncation = data.get("truncation")
    if truncation is None:
        return
    limit = truncation.get("max_length") if isinstance(truncation, dict) else None
    if type(limit) is not int or limit < 1:
        raise CheckpointInputError(
            f"{path}: invalid truncation.max_length", details={"path": str(path)}
        )
    if limit < target:
        raise AdapterError(
            "CONFIG_CONFLICT",
            f"tokenizer.json truncation.max_length={limit} is below the target context "
            f"of {target} tokens. Disable tokenizer truncation or reduce the service context.",
            details={
                "reason": "TOKENIZER_TRUNCATION_CONFLICT",
                "path": str(path),
                "truncation_max_length": limit,
                "target_context": target,
            },
        )

    # Transformers uses a very large sentinel when no limit is known.
    if type(declared) is int and limit < declared < 10**20:
        return {
            "code": "TOKENIZER_TRUNCATION_LIMIT",
            "message": (
                f"Checkpoint truncation.max_length={limit} covers max_model_len={target} "
                f"but is below tokenizer model_max_length={declared}. "
                "Review tokenizer truncation before increasing max_model_len."
            ),
        }
    return None


def tokenizer(
    path: Path,
    *,
    max_model_len: int | None = None,
    visual: bool = False,
    default_context: int | None = None,
) -> dict | None:
    """Validate local tokenizer inputs and return any non-blocking context warning."""
    directory = path.is_dir()
    target = max_model_len if max_model_len is not None else default_context
    config = tokenizer_config(path) if directory or visual or target else {}
    candidates = (
        "tokenizer.json",
        "tokenizer.model",
        "spiece.model",
        "vocab.txt",
        "vocab.json",
    )
    for name in candidates if directory else (path.name,):
        candidate = path / name if directory else path
        if candidate.exists() or not directory or candidate.is_symlink():
            if candidate.suffix == ".json":
                data = json_object(candidate)
                if target and (name == "tokenizer.json" or not directory):
                    return _check_truncation(
                        candidate, data, target, config.get("model_max_length")
                    )
            else:
                input_file(candidate)
            if name == "vocab.json" and directory:
                input_file(path / "merges.txt")
            return
    raise CheckpointInputError(
        f"{path}: no tokenizer vocabulary or model found",
        details={"path": str(path)},
    )


def processor(root: Path) -> None:
    errors = []
    for name in ("processor_config.json", "preprocessor_config.json"):
        path = root / name
        # Missing optional files may fall back. A present but unreadable
        # processor can still be selected by the loader and break startup.
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise CheckpointInputError(
                f"{path}: {exc}", details={"path": str(path), "errno": exc.errno}
            ) from exc
        try:
            config = json_object(path)
        except CheckpointInputError as exc:
            raise CheckpointInputError(
                f"image_processor configuration: {exc}", details=exc.details
            ) from exc
        if name == "processor_config.json":
            embedded = config.get("image_processor")
            if isinstance(embedded, dict) and embedded:
                return
            errors.append(f"{path}: no embedded image_processor")
        else:
            return
    raise CheckpointInputError(
        f"{root}: no readable image processor configuration ({'; '.join(errors)})",
        details={"path": str(root)},
    )
