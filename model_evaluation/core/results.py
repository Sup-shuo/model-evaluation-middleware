from __future__ import annotations

import copy
import fcntl
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from model_evaluation.core.errors import CompatibilityError, ConfigError
from model_evaluation.core.files import atomic_json
from model_evaluation.core.result_layout import (
    layout_identity,
    load_model_catalog,
    safe_component,
)
from model_evaluation.core.run_mode import execution_scope, plan_scope

DEFAULT_TIMEZONE = "Asia/Shanghai"


def plan_timezone(plan: dict) -> ZoneInfo:
    platform = ((plan.get("resolved") or {}).get("specs") or {}).get("platform") or {}
    name = str((platform.get("metadata") or {}).get("timezone") or DEFAULT_TIMEZONE)
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise ConfigError(f"system timezone is unavailable: {name!r}") from exc


def local_now(plan: dict) -> datetime:
    return datetime.now(plan_timezone(plan))


def iso_now(plan: dict) -> str:
    return local_now(plan).isoformat(timespec="seconds")


def _component(value: object) -> str:
    text = re.sub(r"[^A-Za-z0-9.+-]+", "-", str(value)).strip(".-") or "unknown"
    return text[:80].rstrip(".-") or "unknown"


def _platform_component(plan: dict) -> str:
    run_spec = plan.get("run_spec") or {}
    platform = ((plan.get("resolved") or {}).get("specs") or {}).get("platform") or {}
    metadata = platform.get("metadata") or {}
    device = platform.get("device") or {}
    return _component(
        metadata.get("result_platform")
        or device.get("adapter")
        or run_spec.get("platform")
        or "unknown-platform"
    )


def _backend_component(plan: dict) -> str:
    run_spec = plan.get("run_spec") or {}
    deployment = ((plan.get("resolved") or {}).get("specs") or {}).get(
        "deployment"
    ) or {}
    backend = deployment.get("backend") or {}
    return _component(
        backend.get("adapter") or run_spec.get("deployment") or "unknown-backend"
    )


def run_id_base(plan: dict, *, when: datetime | None = None) -> str:
    run_spec = plan.get("run_spec") or {}
    model_spec = ((plan.get("resolved") or {}).get("specs") or {}).get("model") or {}
    model_identity = (
        model_spec.get("experiment_id")
        or (model_spec.get("metadata") or {}).get("experiment_id")
        or run_spec.get("model")
        or "unknown-model"
    )
    stamp = (when or local_now(plan)).strftime("%y%m%d-%H%M")
    components = (
        _platform_component(plan),
        _component(model_identity),
        _backend_component(plan),
        _component(run_spec.get("benchmark") or "unknown-benchmark"),
        stamp,
    )
    scope = plan_scope(plan)
    if scope["run_mode"] != "full":
        components = (*components[:-1], scope["run_mode"], components[-1])
    return "_".join(components)


def allocate_run_dir(
    results_root: str | Path, plan: dict, *, project_root: str | Path | None = None
) -> Path:
    root = Path(results_root).resolve()
    catalog_root = (
        Path(project_root)
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    identity = layout_identity(plan, model_catalog=load_model_catalog(catalog_root))
    group = root / safe_component(identity["platform"]) / identity["model_directory"]
    root.mkdir(parents=True, exist_ok=True)
    base = run_id_base(plan)
    # Lock the directory itself: no extra lock artifact or hashed identity.
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        for parent in (group.parent, group):
            if parent.is_symlink():
                raise ConfigError(f"result layout may not traverse a symlink: {parent}")
            parent.mkdir(exist_ok=True)
        # Include empty reservations as well as old flat and grouped runs.
        children = [
            path for path in root.iterdir() if path.is_dir() and not path.is_symlink()
        ]
        used = {path.name for path in children}
        for platform in children:
            for model in platform.iterdir():
                if model.is_symlink() or not model.is_dir():
                    continue
                used.update(
                    path.name
                    for path in model.iterdir()
                    if path.is_dir() and not path.is_symlink()
                )
        for index in range(1, 10_000):
            name = base if index == 1 else f"{base}-{index}"
            if (
                len(name.encode()) > 255
                or Path(name).name != name
                or name in {".", ".."}
            ):
                raise ConfigError(
                    f"run id is not a safe filesystem component: {name!r}"
                )
            if name in used:
                continue
            candidate = group / name
            try:
                candidate.mkdir(exist_ok=False)
                return candidate
            except FileExistsError:
                continue
    finally:
        os.close(descriptor)
    raise ConfigError(f"could not allocate a unique result directory for {base!r}")


def build_run_config(plan: dict, *, run_id: str, started_at: str) -> dict:
    specs = copy.deepcopy(((plan.get("resolved") or {}).get("specs") or {}))
    resolved_platform = copy.deepcopy(
        (plan.get("resolved") or {}).get("platform") or {}
    )
    return {
        "schema_version": "1.0",
        "run_id": run_id,
        **plan_scope(plan),
        "plan_id": plan.get("plan_id"),
        "started_at": started_at,
        "timezone": getattr(plan_timezone(plan), "key", DEFAULT_TIMEZONE),
        "adapters": copy.deepcopy(plan.get("adapters") or []),
        "selection": copy.deepcopy(plan.get("run_spec") or {}),
        "model": specs.get("model") or {},
        "benchmark": specs.get("benchmark") or {},
        "backend": specs.get("deployment") or {},
        "evaluator": specs.get("evaluation") or {},
        "system": specs.get("platform") or {},
        "resolved_runtime": resolved_platform,
    }


def _confined_file(value: str | Path, root: Path, *, label: str) -> Path:
    base = root.resolve()
    raw = Path(value)
    path = raw.resolve()
    if base not in path.parents or not path.is_file():
        raise CompatibilityError(
            f"{label} is outside the evaluator output directory: {path}"
        )
    relative = path.relative_to(base)
    current = base
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise CompatibilityError(f"{label} may not traverse a symlink: {current}")
    return path


def _copy_artifact(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def publish_result(
    run_dir: str | Path,
    raw_root: str | Path,
    result: dict,
    *,
    performance: dict | None = None,
    schemas=None,
) -> dict:
    """Publish framework output as a compact, user-facing experiment result.

    Framework-native files remain lossless under ``raw/``.  ``result.json`` and
    ``metrics.json`` are convenient views; they are not cryptographic evidence.
    """

    root = Path(run_dir).resolve()
    evaluator_root = Path(raw_root).resolve()
    published = copy.deepcopy(result)
    config_path = root / "config" / "run_config.json"
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.exists()
        else {}
    )
    scope = execution_scope(config)
    published.setdefault("metadata", {}).update(scope)

    raw_ref = published.get("raw_result") or {}
    source = _confined_file(
        raw_ref.get("path") or "", evaluator_root, label="framework result"
    )
    suffix = source.suffix if source.suffix else ".json"
    destination = root / "raw" / f"framework_result{suffix}"
    _copy_artifact(source, destination)
    published["raw_result"] = {
        "path": destination.relative_to(root).as_posix(),
        "media_type": raw_ref.get("media_type") or "application/json",
    }

    sample_refs = []
    seen_names: set[str] = set()
    for index, artifact in enumerate(published.pop("sample_artifacts", []) or [], 1):
        sample_source = _confined_file(
            artifact.get("path") or "", evaluator_root, label="sample result"
        )
        base_name = (
            re.sub(r"[^A-Za-z0-9._+-]+", "-", sample_source.name).strip(".-")
            or f"samples-{index}.jsonl"
        )
        name = base_name
        counter = 2
        while name in seen_names:
            stem, suffix = Path(base_name).stem, Path(base_name).suffix
            name = f"{stem}-{counter}{suffix}"
            counter += 1
        seen_names.add(name)
        sample_destination = root / "samples" / name
        _copy_artifact(sample_source, sample_destination)
        sample_refs.append(
            {
                "path": sample_destination.relative_to(root).as_posix(),
                "media_type": artifact.get("media_type") or "application/x-ndjson",
            }
        )
    if sample_refs:
        published["sample_artifacts"] = sample_refs

    breakdowns = published.get("breakdowns") or {}
    metrics = {
        "schema_version": "1.0",
        "run_id": published["run_id"],
        "model": published["model"],
        "benchmark": published["benchmark"],
        "framework": published["framework"],
        **scope,
        "summary": copy.deepcopy(published.get("metrics") or {}),
        "groups": copy.deepcopy(breakdowns.get("groups") or {}),
        "tasks": copy.deepcopy(breakdowns.get("tasks") or {}),
    }
    if schemas is not None:
        schemas.validate("result", published)
        schemas.validate("metrics", metrics)
        if performance is not None:
            schemas.validate("performance", performance)
    if performance is not None:
        atomic_json(root / "performance.json", performance)
    atomic_json(root / "metrics.json", metrics)
    atomic_json(root / "result.json", published)
    return published
