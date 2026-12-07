from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from model_evaluation.core.errors import ConfigError
from model_evaluation.core.serialization import json_loads_strict

_MAP_NAME = "RELOCATION.json"


def _absolute_normal_path(value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{label} must be a non-empty absolute path")
    path = Path(value)
    if not path.is_absolute() or str(path) != value or ".." in path.parts:
        raise ConfigError(f"{label} must be a normalized absolute path: {value!r}")
    if path == Path(path.anchor):
        raise ConfigError(f"{label} may not be a filesystem root")
    return path


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _no_symlinks(path: Path, root: Path) -> None:
    if not _is_within(path, root):
        raise ConfigError(f"relocation path escapes results root: {path}")
    current = root
    for part in path.relative_to(root).parts:
        current /= part
        if current.is_symlink():
            raise ConfigError(f"relocation may not traverse a symlink: {current}")


@dataclass(frozen=True)
class ResultRelocationMap:
    """Resolve root aliases first, then a single exact run-prefix relocation."""

    current_root: Path
    old_roots: tuple[Path, ...] = ()
    run_mappings: tuple[tuple[Path, Path], ...] = ()

    def relocate(self, value: str, *, label: str) -> Path:
        path = _absolute_normal_path(value, label)
        if not _is_within(path, self.current_root):
            matches = [root for root in self.old_roots if _is_within(path, root)]
            if len(matches) == 1:
                path = self.current_root / path.relative_to(matches[0])
        for old, new in self.run_mappings:
            if _is_within(path, old):
                path = new / path.relative_to(old)
                break
        if _is_within(path, self.current_root):
            _no_symlinks(path, self.current_root)
        return path

    def as_document(self) -> dict:
        return {
            "schema_version": "2.0",
            "mappings": [
                {"old_root": str(old), "new_root": str(self.current_root)}
                for old in self.old_roots
            ],
            "run_mappings": [
                {"old_path": str(old), "new_path": str(new)}
                for old, new in self.run_mappings
            ],
        }


def parse_result_relocation(results_root: str | Path, obj: dict) -> ResultRelocationMap:
    current = Path(results_root).resolve()
    version = obj.get("schema_version") if isinstance(obj, dict) else None
    keys = {"schema_version", "mappings"} | (
        {"run_mappings"} if version == "2.0" else set()
    )
    if version not in {"1.0", "2.0"} or set(obj) != keys:
        raise ConfigError(
            "unsupported result relocation document fields/schema_version"
        )
    mappings = obj["mappings"]
    if not isinstance(mappings, list) or (version == "1.0" and not mappings):
        raise ConfigError("RELOCATION.json mappings must be an array (non-empty in v1)")
    old_roots = []
    for index, row in enumerate(mappings):
        label = f"RELOCATION.json mappings[{index}]"
        if not isinstance(row, dict) or set(row) != {"old_root", "new_root"}:
            raise ConfigError(f"{label} must contain only old_root and new_root")
        old = _absolute_normal_path(row["old_root"], f"{label}.old_root")
        new = _absolute_normal_path(row["new_root"], f"{label}.new_root")
        if new != current:
            raise ConfigError(
                f"{label}.new_root must equal current results root: {current}"
            )
        if _is_within(old, current) or _is_within(current, old):
            raise ConfigError(f"{label} creates a relocation chain/self-map")
        if any(_is_within(old, prior) or _is_within(prior, old) for prior in old_roots):
            raise ConfigError(
                f"{label}.old_root duplicates or overlaps another mapping"
            )
        old_roots.append(old)
    rows = obj.get("run_mappings", [])
    if not isinstance(rows, list):
        raise ConfigError("RELOCATION.json run_mappings must be an array")
    runs = []
    for index, row in enumerate(rows):
        label = f"RELOCATION.json run_mappings[{index}]"
        if not isinstance(row, dict) or set(row) != {"old_path", "new_path"}:
            raise ConfigError(f"{label} must contain only old_path and new_path")
        old = _absolute_normal_path(row["old_path"], f"{label}.old_path")
        new = _absolute_normal_path(row["new_path"], f"{label}.new_path")
        # v2 supports flat -> grouped moves, not arbitrary path forwarding.
        if not _is_within(new, current) or old.parent != current:
            raise ConfigError(f"{label} must use current results root")
        parts = new.relative_to(current).parts
        if (
            len(parts) != 3
            or old.name != new.name
            or parts[0].lower() in {"summary", "_batches", "batches"}
        ):
            raise ConfigError(
                f"{label} must map a flat run to a three-level grouped run preserving run_id"
            )
        _no_symlinks(old, current)
        _no_symlinks(new, current)
        for prior_old, prior_new in runs:
            if any(
                _is_within(a, b) or _is_within(b, a)
                for a, b in (
                    (old, prior_old),
                    (new, prior_new),
                    (old, prior_new),
                    (new, prior_old),
                )
            ):
                raise ConfigError(
                    f"{label} creates duplicate/overlapping/chained mappings"
                )
        if _is_within(new, old) or _is_within(old, new):
            raise ConfigError(f"{label} creates a relocation chain/self-map")
        runs.append((old, new))
    return ResultRelocationMap(current, tuple(old_roots), tuple(runs))


def load_result_relocation(results_root: str | Path) -> ResultRelocationMap:
    current = Path(results_root).resolve()
    path = current / _MAP_NAME
    if not path.exists() and not path.is_symlink():
        return ResultRelocationMap(current)
    if path.is_symlink() or not path.is_file():
        raise ConfigError(f"result relocation map is missing/unsafe: {path}")
    try:
        obj = json_loads_strict(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ConfigError(
            f"failed to parse result relocation map {path}: {exc}"
        ) from exc
    return parse_result_relocation(current, obj)
