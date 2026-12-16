"""Shared, offline identity and discovery for flat and grouped result trees."""

from __future__ import annotations

import copy
import json
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from model_evaluation.core.errors import ConfigError

_SKIP = {"summary", "batches", "_batches", ".run"}
_MARKERS = (
    "terminal.json",
    "status.json",
    "result.json",
    "execution_plan.json",
    "config/run_config.json",
    "config/execution_plan.json",
)


def safe_component(value: str) -> str:
    """Reversible UTF-8 percent encoding; never truncate or merge identities."""
    text = str(value)
    if not text:
        raise ConfigError("result layout component must not be empty")
    encoded = quote(text, safe="-_.")
    # Escape native double/boundary hyphens before using -- for source slashes.
    encoded = re.sub(
        r"-{2,}|-+(?=%2F)|(?<=%2F)-+", lambda match: "%2D" * len(match.group()), encoded
    )
    encoded = encoded.replace("%2F", "--")
    if encoded.startswith(".") or encoded.lower() in _SKIP:
        encoded = f"%{ord(encoded[0]):02X}" + encoded[1:]
    if len(encoded.encode()) > 255:
        raise ConfigError(
            "result layout component exceeds 255 bytes; identity is not truncated"
        )
    return encoded


def load_model_catalog(project_root: str | Path) -> list[dict]:
    """Read existing model specifications only, never model files or weights."""
    import yaml

    root = Path(project_root) / "config" / "models"
    if root.is_symlink():
        raise ConfigError(f"model catalog may not be a symlink: {root}")
    models = []
    for path in sorted(root.rglob("*")):
        if (
            path.suffix not in {".yaml", ".yml", ".json"}
            or path.is_symlink()
            or not path.is_file()
        ):
            continue
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(value, dict) and value.get("id"):
            models.append(value)
    return models


def _catalog_rows(catalog) -> list[dict]:
    if catalog is None:
        return []
    if isinstance(catalog, dict):
        if "source" in catalog:
            return [catalog]
        return [row for row in catalog.values() if isinstance(row, dict)]
    return [row for row in catalog if isinstance(row, dict)]


def _ref(model: dict) -> str:
    return str((model.get("source") or {}).get("ref") or "")


def _lookup(rows: list[dict], *, model_id: str = "", ref: str = "") -> dict | None:
    found = []
    for row in rows:
        if not ((model_id and row.get("id") == model_id) or (ref and _ref(row) == ref)):
            continue
        # A saved ref is authoritative: a reused catalog id must not rewrite it.
        if ref and _ref(row) and _ref(row) != ref:
            continue
        if row not in found:
            found.append(row)
    exact = [row for row in found if model_id and row.get("id") == model_id]
    if exact:
        found = exact
    if len(found) > 1:
        raise ConfigError(f"ambiguous model catalog identity: {model_id!r}, {ref!r}")
    return found[0] if found else None


def _enrich(model: dict, rows: list[dict]) -> dict:
    value = copy.deepcopy(model)
    known = _lookup(rows, model_id=str(value.get("id") or ""), ref=_ref(value))
    if known:
        metadata = value.setdefault("metadata", {})
        for key in ("derived_from", "transformation"):
            if key not in metadata and key in (known.get("metadata") or {}):
                metadata[key] = copy.deepcopy(known["metadata"][key])
        if not _ref(value) and _ref(known):
            value["source"] = copy.deepcopy(known["source"])
    return value


def _recorded_platform(document: dict, specs: dict, selection: dict) -> str:
    """Recover only a saved, structurally valid run id verified by its config."""
    match = re.fullmatch(
        r"([^_]+)_([^_]+)_([^_]+)_([^_]+)_([0-9]{6}-[0-9]{4})(?:-([1-9][0-9]*))?",
        str(document.get("run_id") or ""),
    )
    if not match:
        return ""
    platform, model, backend, benchmark, stamp, suffix = match.groups()

    def component(value) -> str:
        return (re.sub(r"[^A-Za-z0-9.+-]+", "-", str(value)).strip(".-") or "unknown")[
            :80
        ].rstrip(".-") or "unknown"

    if any(
        component(value) != value for value in (platform, model, backend, benchmark)
    ):
        return ""
    if suffix and not 2 <= int(suffix) <= 9999:
        return ""
    try:
        datetime.strptime(stamp, "%y%m%d-%H%M")
    except ValueError:
        return ""
    deployment = specs.get("deployment") or document.get("backend") or {}
    saved_backend = (deployment.get("backend") or {}).get("adapter") or selection.get(
        "deployment"
    )
    saved_benchmark = selection.get("benchmark") or (
        document.get("benchmark") or {}
    ).get("id")
    if not saved_backend or not saved_benchmark:
        return ""
    if backend != component(saved_backend) or benchmark != component(saved_benchmark):
        return ""
    return platform


def layout_identity(plan_or_run_config: dict, *, model_catalog=None) -> dict:
    """Return platform, original_model, model_directory, variant and model_ref.

    Saved source refs win over catalog entries. Only explicit derived_from links
    are followed; suffixes, model directories and weight files are never guessed.
    variant is the selected model id/ref (not a newly invented model identity).
    Missing identities remain namespaced unknown values, not a shared model.
    """
    document = plan_or_run_config
    specs = (document.get("resolved") or {}).get("specs") or {}
    selection = document.get("run_spec") or document.get("selection") or {}
    model = copy.deepcopy(specs.get("model") or document.get("model") or {})
    system = specs.get("platform") or document.get("system") or {}
    rows = _catalog_rows(model_catalog)
    if not model.get("id") and selection.get("model"):
        model["id"] = selection["model"]
    model = _enrich(model, rows)
    model_ref = _ref(model) or str(model.get("id") or "unknown-model")
    variant = str(model.get("id") or selection.get("model") or model_ref)
    platform = str(
        (system.get("metadata") or {}).get("result_platform")
        or _recorded_platform(document, specs, selection)
        or (system.get("device") or {}).get("adapter")
        or selection.get("platform")
        or "unknown-platform"
    )
    seen = set()
    current = model
    while True:
        identity = (str(current.get("id") or ""), _ref(current))
        if identity in seen:
            raise ConfigError(f"cyclic derived_from model identity: {identity!r}")
        seen.add(identity)
        metadata = current.get("metadata") or {}
        parent = metadata.get("derived_from")
        if not parent:
            original = _ref(current)
            if metadata.get("transformation") or not original:
                original = "unknown:" + (
                    _ref(current) or str(current.get("id") or variant)
                )
            break
        if not isinstance(parent, dict):
            raise ConfigError("model.metadata.derived_from must be an object")
        ref = str(parent.get("ref") or "")
        parent_id = str(parent.get("id") or "")
        known = _lookup(rows, model_id=parent_id, ref=ref)
        if known:
            current = copy.deepcopy(known)
        elif isinstance(parent.get("metadata"), dict) or parent.get("source"):
            current = copy.deepcopy(parent)
            if ref and not _ref(current):
                current["source"] = {"ref": ref}
        elif ref:
            original = ref
            break
        else:
            original = "unknown:" + (parent_id or variant)
            break
    return {
        "platform": platform,
        "original_model": original,
        "model_directory": safe_component(original),
        "variant": variant,
        "model_ref": model_ref,
    }


def _json(path: Path) -> dict:
    if path.is_symlink():
        raise ConfigError(f"result identity file may not be a symlink: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigError(f"result identity file must contain an object: {path}")
    return value


def run_identity(
    run_dir: str | Path, *, project_root: str | Path | None = None, model_catalog=None
) -> dict:
    """Read saved run identity offline; optionally enrich from the project catalog."""
    root = Path(run_dir)
    if root.is_symlink():
        raise ConfigError(f"run directory may not be a symlink: {root}")
    paths = (
        root / "config/run_config.json",
        root / "config/execution_plan.json",
        root / "execution_plan.json",
    )
    documents = [_json(path) for path in paths if path.is_file()]
    if not documents:
        raise ConfigError(f"run has no saved identity configuration: {root}")
    selected = copy.deepcopy(documents[0])
    # The saved run config takes precedence; a saved plan only fills missing fields.
    if "resolved" not in selected:
        for plan in documents[1:]:
            specs = (plan.get("resolved") or {}).get("specs") or {}
            for target, key in (("model", "model"), ("system", "platform")):
                saved = selected.get(target) or {}
                planned = specs.get(key) or {}
                if target == "model" and _ref(saved) and _ref(planned) != _ref(saved):
                    continue
                base = copy.deepcopy(planned)
                base.update(saved)
                metadata = copy.deepcopy((specs.get(key) or {}).get("metadata") or {})
                metadata.update((selected.get(target) or {}).get("metadata") or {})
                if metadata:
                    base["metadata"] = metadata
                selected[target] = base
    if model_catalog is None:
        if project_root is None:
            project_root = next(
                (
                    parent
                    for parent in root.resolve().parents
                    if (parent / "config/models").is_dir()
                ),
                None,
            )
        model_catalog = (
            load_model_catalog(project_root) if project_root is not None else None
        )
    return layout_identity(selected, model_catalog=model_catalog)


def iter_run_dirs(results_root: str | Path):
    """Yield old flat and new three-level runs, never descending into a run.

    Markers include incomplete-run status/config, so internal .run/framework
    output cannot be mistaken for independent experiments. Symlinks are skipped.
    """
    root = Path(results_root)
    if root.is_symlink() or not root.is_dir():
        return

    def walk(directory: Path, depth: int):
        if any((directory / marker).is_file() for marker in _MARKERS):
            yield directory
            return
        if depth >= 3:
            return
        for child in sorted(directory.iterdir()):
            if (
                child.name.lower() in _SKIP
                or child.name.startswith(".")
                or child.is_symlink()
            ):
                continue
            if child.is_dir():
                yield from walk(child, depth + 1)

    yield from walk(root, 0)
