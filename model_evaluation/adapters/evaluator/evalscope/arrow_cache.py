"""Read-only checks for local dataset shards, usable in standalone probes."""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path


class ArrowCacheError(ValueError):
    def __init__(self, code, path, message):
        super().__init__(f"{path}: {message}")
        self.code = code
        self.details = {"path": str(path)}


def _schema_header(stream, head, size):
    # IPC streams start with a schema message, optionally preceded by the
    # continuation marker. Read only offsets and the FlatBuffer header tag.
    start = 8 if head[:4] == b"\xff" * 4 else 4
    length = int.from_bytes(head[start - 4 : start], "little")
    if not 12 <= length <= size - start:
        return False
    stream.seek(start)
    root = int.from_bytes(stream.read(4), "little")
    if not 4 <= root <= length - 4:
        return False
    stream.seek(start + root)
    table = root - int.from_bytes(stream.read(4), "little", signed=True)
    if not 4 <= table <= length - 10:
        return False
    stream.seek(start + table)
    vtable = stream.read(10)
    tag = int.from_bytes(vtable[6:8], "little")
    if int.from_bytes(vtable[:2], "little") < 10 or not 0 < tag < length - root:
        return False
    stream.seek(start + root + tag)
    return stream.read(1) == b"\x01"


def _format(stream, size):
    head = stream.read(8)
    for magic, kind in ((b"ARROW1", "file"), (b"FEA1", "feather")):
        if not head.startswith(magic):
            continue
        tail = len(magic) + 4
        if size >= 8 + tail:
            stream.seek(-tail, os.SEEK_END)
            length = int.from_bytes(stream.read(4), "little")
            if (
                8 <= length <= size - tail - len(magic)
                and stream.read(len(magic)) == magic
            ):
                return kind
        raise ValueError("invalid Arrow or Feather footer")
    if _schema_header(stream, head, size):
        return "stream"
    raise ValueError("invalid Arrow IPC schema header")


def _rows(stream, kind, path):
    try:
        import pyarrow as pa
    except ImportError:
        return None
    stream.seek(0)
    if kind == "feather":
        from pyarrow.feather import read_table

        table = read_table(stream)
        schema, rows = table.schema, table.num_rows
    else:
        if kind == "file":
            reader = pa.ipc.open_file(stream)
            batches = (reader.get_batch(i) for i in range(reader.num_record_batches))
        else:
            reader = pa.ipc.open_stream(stream)
            batches = iter(reader)
        schema = reader.schema
        rows = sum(batch.num_rows for batch in batches)
    if not len(schema):
        raise ArrowCacheError("ARROW_EMPTY_SCHEMA", path, "empty Arrow schema")
    if not rows:
        raise ArrowCacheError("ARROW_EMPTY_DATASET", path, "no records in Arrow shard")
    return rows


def check_arrow_file(path: str | Path) -> dict:
    path = Path(path)
    try:
        try:
            target = path.resolve(strict=True)
        except (FileNotFoundError, RuntimeError) as exc:
            if path.is_symlink():
                raise ArrowCacheError(
                    "ARROW_BROKEN_LINK", path, "broken Arrow symlink"
                ) from exc
            raise
        if not stat.S_ISREG(target.stat().st_mode):
            raise ArrowCacheError("ARROW_UNREADABLE", path, "expected a regular file")
        with target.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            if not size:
                raise ArrowCacheError(
                    "ARROW_ZERO_BYTES",
                    path,
                    "zero-byte Arrow file, check for a degraded cache link",
                )
            kind = _format(stream, size)
            try:
                rows = _rows(stream, kind, path)
            except OSError as exc:
                # Arrow reports truncated record bodies as an IOError without errno.
                if exc.errno is not None:
                    raise
                raise ArrowCacheError("ARROW_INVALID_IPC", path, str(exc)) from exc
            return {
                "format": kind,
                "bytes": size,
                "rows": rows,
                "symlink": path.is_symlink(),
            }
    except ArrowCacheError:
        raise
    except (OSError, RuntimeError) as exc:
        raise ArrowCacheError("ARROW_UNREADABLE", path, str(exc)) from exc
    except (ValueError, TypeError, EOFError) as exc:
        raise ArrowCacheError("ARROW_INVALID_IPC", path, str(exc)) from exc


def _cache_roots():
    for key in (
        "EVALSCOPE_CACHE",
        "MODELSCOPE_CACHE",
        "HF_DATASETS_CACHE",
        "HF_HUB_CACHE",
    ):
        if os.environ.get(key):
            yield Path(os.environ[key])
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    if not os.environ.get("HF_DATASETS_CACHE"):
        yield home / "datasets"
    if not os.environ.get("HF_HUB_CACHE"):
        yield home / "hub"


def _normalized(value):
    return re.sub("[^a-z0-9]", "", value.lower())


def _matches(name, names):
    # Dataset caches use org___name and datasets--org--name.
    return (
        _normalized(name) in names
        or _normalized(re.split(r"___|--", name)[-1]) in names
    )


def _shards(root, names=None, *, loose_shards=False):
    if root.suffix.lower() in (".arrow", ".feather") and not root.is_dir():
        yield root
        return

    if root.is_file():
        return

    def inaccessible(exc):
        raise ArrowCacheError("ARROW_UNREADABLE", exc.filename, str(exc)) from exc

    for directory, dirs, files in os.walk(root, onerror=inaccessible):
        folder = Path(directory)
        scoped = names is None or any(
            _matches(part, names)
            for part in (root.name, *folder.relative_to(root).parts)
        )
        # A standalone cache can store its shards directly at the root.
        if loose_shards and folder == root and not dirs:
            scoped = True
        if not scoped:
            # Prune unrelated cache trees before walking their shards.
            dirs[:] = [
                name
                for name in dirs
                if _matches(name, names)
                or (folder == root and name in {"datasets", "hub"})
            ]
        for name in sorted(files):
            if name.lower().endswith((".arrow", ".feather")):
                path = folder / name
                if (
                    scoped
                    or _matches(path.stem, names)
                    or _matches(path.stem.split("-")[0], names)
                ):
                    yield path


def check_dataset_cache(payload: dict) -> dict:
    """Inspect declared local data and only task-matching shared cache entries."""
    count = rows = 0
    seen = set()
    names = {_normalized(payload.get(key) or "") for key in ("task_id", "benchmark_id")}
    roots = []
    for value in payload.get("dataset_paths", []):
        path = Path(value).expanduser()
        names.add(_normalized(path.stem if path.is_file() else path.name))
        if path.is_absolute() or path.exists() or path.is_symlink():
            roots.append((path, None))
    names.discard("")
    custom_cache = payload.get("dataset_cache")
    if custom_cache and Path(custom_cache).is_dir():
        roots.append((Path(custom_cache), names))
    elif names and not roots:
        roots.extend((root, names) for root in _cache_roots() if root.is_dir())
    for root, filters in roots:
        for path in _shards(
            root,
            filters,
            loose_shards=bool(custom_cache and not payload.get("dataset_paths")),
        ):
            if path in seen:
                continue
            seen.add(path)
            result = check_arrow_file(path)
            count += 1
            rows = (
                rows + result["rows"]
                if rows is not None and result["rows"] is not None
                else None
            )
    return {"files_checked": count, "rows": rows if count else None}
