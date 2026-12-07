"""Byte-preserving result layout migration; default execution is read-only audit."""

from __future__ import annotations

import errno
import fcntl
import os
import stat
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from model_evaluation.core.app import _host_runtime_root
from model_evaluation.core.errors import ConfigError
from model_evaluation.core.resources import ResourceManager
from model_evaluation.core.result_layout import (
    iter_run_dirs,
    load_model_catalog,
    run_identity,
    safe_component,
)
from model_evaluation.core.result_product import inspect_run_product
from model_evaluation.core.result_relocation import (
    _no_symlinks,
    load_result_relocation,
    parse_result_relocation,
)
from model_evaluation.core.schema.validator import SchemaStore
from model_evaluation.core.serialization import json_dumps_strict, json_loads_strict

JOURNAL = "MIGRATION.json"


@contextmanager
def migration_lock(root: Path):
    """Use the same host-global execution lease and shared allocation flock."""
    with ResourceManager(_host_runtime_root() / "resources").run_lock():
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
        finally:
            os.close(fd)


def _load(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ConfigError(f"missing or unsafe migration metadata: {path}")
    value = json_loads_strict(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigError(f"migration metadata must be an object: {path}")
    return value


def _atomic_json(path: Path, value: dict) -> None:
    # Only framework metadata is written; no run file is opened for writing.
    temporary = path.with_name("." + path.name + ".migration-tmp")
    for candidate in (path, temporary):
        if candidate.is_symlink() or (candidate.exists() and not candidate.is_file()):
            raise ConfigError(f"unsafe migration metadata target: {candidate}")
    fd = os.open(
        temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json_dumps_strict(value, indent=2, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _directory_identity(path: Path) -> list[int]:
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISDIR(info.st_mode):
        raise ConfigError(f"run is not a real directory: {path}")
    return [info.st_dev, info.st_ino]


def _tree_inventory(root: Path) -> dict:
    """Audit file types and counts with stat only, never content digests."""
    count = size = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            item = Path(directory) / name
            info = item.lstat()
            if stat.S_ISLNK(info.st_mode) or not (
                stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)
            ):
                raise ConfigError(f"run contains symlink or special file: {item}")
            if info.st_dev != root.stat().st_dev:
                raise ConfigError(f"run contains a different filesystem: {item}")
            if stat.S_ISREG(info.st_mode):
                count += 1
                size += info.st_size
    return {"files": count, "bytes": size}


def _validate_clean(path: Path, schemas) -> dict:
    terminal = _load(path / "terminal.json")
    if terminal.get("outcome") not in {"success", "failed", "interrupted"}:
        raise ConfigError("nonterminal run")
    if (terminal.get("cleanup") or {}).get("status") != "clean":
        raise ConfigError("terminal cleanup is not clean")
    report = inspect_run_product(path, schemas)
    _tree_inventory(path)
    return report


def _journal(root: Path) -> dict:
    path = root / JOURNAL
    if not path.exists() and not path.is_symlink():
        return {"schema_version": "1.0", "results_root": str(root), "runs": []}
    doc = _load(path)
    if (
        set(doc) != {"schema_version", "results_root", "runs"}
        or doc["schema_version"] != "1.0"
        or doc["results_root"] != str(root)
    ):
        raise ConfigError("migration journal schema/root mismatch")
    if not isinstance(doc["runs"], list):
        raise ConfigError("migration journal runs must be an array")
    return doc


def audit_migration(root: Path, project_root: Path, schemas) -> dict:
    relocation = load_result_relocation(root)
    journal = _journal(root)
    rows, conflicts = [], []
    catalog = load_model_catalog(project_root)
    seen = set()
    pending_paths = set()
    for entry in journal["runs"]:
        required = {"old_path", "new_path", "directory_identity", "inventory", "state"}
        if not isinstance(entry, dict) or set(entry) not in (
            required,
            required | {"reservation"},
        ):
            raise ConfigError("invalid migration journal entry")
        if entry["state"] not in {"pending", "complete"}:
            raise ConfigError("invalid migration journal state")
        pair = {"old_path": entry["old_path"], "new_path": entry["new_path"]}
        check = relocation.as_document()
        # Validate each journal mapping without requiring it already be committed.
        check["run_mappings"] = [pair]
        parse_result_relocation(root, check)
        old, new = Path(entry["old_path"]), Path(entry["new_path"])
        if str(old) in seen:
            raise ConfigError("duplicate migration journal source")
        seen.add(str(old))
        pending_paths.update((old, new))
        mapped = relocation.relocate(str(old), label="journal old_path")
        if old.exists() and entry["state"] == "pending" and mapped == old:
            try:
                if entry.get("reservation") is not None:
                    _validate_reservation(new, entry["reservation"])
                elif new.exists() or new.is_symlink():
                    raise ConfigError(
                        "unowned destination exists (reservation was not journaled); manual inspection required"
                    )
            except Exception as exc:
                conflicts.append({"source": str(old), "reason": str(exc)})
                continue
            active, action = old, "resume"
        elif not old.exists() and new.is_dir() and mapped in {old, new}:
            active, action = (
                new,
                "recover" if entry["state"] == "pending" else "complete",
            )
        else:
            conflicts.append(
                {
                    "source": str(old),
                    "reason": "journal filesystem/map state is inconsistent",
                }
            )
            continue
        try:
            if _directory_identity(active) != entry["directory_identity"]:
                raise ConfigError("journal directory inode/device disagrees")
            _validate_clean(active, schemas)
            if _tree_inventory(active) != entry["inventory"]:
                raise ConfigError("journal inventory count/bytes disagrees")
            if entry["state"] == "complete" and mapped != new:
                raise ConfigError("completed journal mapping is missing")
        except Exception as exc:
            conflicts.append({"source": str(old), "reason": str(exc)})
            continue
        rows.append({**entry, "action": action})
    # Audit all pre-existing exact mappings even if no migration journal exists.
    for old, new in relocation.run_mappings:
        if old.exists() or not new.is_dir():
            conflicts.append(
                {
                    "source": str(old),
                    "reason": "existing relocation source/target state is invalid",
                }
            )
        else:
            try:
                _validate_clean(new, schemas)
            except Exception as exc:
                conflicts.append(
                    {
                        "source": str(old),
                        "reason": "existing relocation target: " + str(exc),
                    }
                )
    for run in iter_run_dirs(root):
        if run in pending_paths:
            continue
        if run.parent != root:
            rows.append({"source": str(run), "action": "already_grouped"})
            continue
        try:
            _validate_clean(run, schemas)
            identity = run_identity(
                run, project_root=project_root, model_catalog=catalog
            )
            if (
                identity["original_model"].startswith("unknown:")
                or identity["platform"] == "unknown-platform"
                or identity["platform"].startswith("unknown-platform:")
            ):
                rows.append(
                    {"source": str(run), "action": "unknown", "identity": identity}
                )
                continue
            new = (
                root
                / safe_component(identity["platform"])
                / identity["model_directory"]
                / run.name
            )
            candidate = relocation.as_document()
            candidate["run_mappings"].append(
                {"old_path": str(run), "new_path": str(new)}
            )
            parse_result_relocation(root, candidate)
            if new.exists() or new.is_symlink():
                conflicts.append(
                    {"source": str(run), "reason": f"target already exists: {new}"}
                )
                continue
            for ancestor in (new.parent, new.parent.parent):
                if ancestor.exists() and (
                    not ancestor.is_dir()
                    or ancestor.stat().st_dev != root.stat().st_dev
                ):
                    raise ConfigError(
                        f"target ancestor is not a same-filesystem directory: {ancestor}"
                    )
            rows.append(
                {
                    "old_path": str(run),
                    "new_path": str(new),
                    "action": "move",
                    "directory_identity": _directory_identity(run),
                    "inventory": _tree_inventory(run),
                    "state": "pending",
                    "identity": identity,
                }
            )
        except Exception as exc:
            rows.append({"source": str(run), "action": "skip", "reason": str(exc)})
    # Validate the complete intended map together to catch cross-run ambiguity.
    proposed = relocation.as_document()
    for row in rows:
        if row["action"] in {"move", "resume", "recover"}:
            pair = {"old_path": row["old_path"], "new_path": row["new_path"]}
            if pair not in proposed["run_mappings"]:
                proposed["run_mappings"].append(pair)
    try:
        parse_result_relocation(root, proposed)
    except Exception as exc:
        conflicts.append({"source": str(root), "reason": str(exc)})
    counts = dict(Counter(row["action"] for row in rows))
    return {
        "schema_version": "1.0",
        "results_root": str(root),
        "dry_run": True,
        "counts": counts,
        "conflicts": conflicts,
        "runs": rows,
        "legacy_root_aliases": [str(old) for old in relocation.old_roots],
    }


def _rename_noreplace(source: Path, target: Path) -> None:
    """Linux atomic same-filesystem rename that cannot replace any target."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise OSError(errno.ENOSYS, "renameat2 unavailable")
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))


def _validate_reservation(target: Path, identity: list[int]) -> None:
    if _directory_identity(target) != identity or any(target.iterdir()):
        raise ConfigError("destination reservation identity changed or is not empty")


def _move_run(
    source: Path, target: Path, entry: dict, journal: dict, root: Path
) -> None:
    """Prefer kernel NOREPLACE; AFS fallback replaces only our recorded reservation.

    The fallback depends on every cooperating writer holding the shared root
    flock. It is not a kernel compare-and-swap against hostile namespace writers.
    A crash between exclusive mkdir and journaling its inode fails closed for
    manual inspection; an unrecorded empty directory is never adopted/deleted.
    """
    if entry.get("reservation") is None:
        try:
            _rename_noreplace(source, target)
            return
        except OSError as exc:
            if exc.errno not in {errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP}:
                raise
        target.mkdir(mode=0o700)  # Exclusive: no existing user target is accepted.
        entry["reservation"] = _directory_identity(target)
        _atomic_json(root / JOURNAL, journal)
    _validate_reservation(target, entry["reservation"])
    if _directory_identity(source) != entry["directory_identity"]:
        raise ConfigError("source identity changed before reserved rename")
    os.rename(source, target)


def migrate_results(
    results_root, *, project_root=None, apply=False, schemas=None
) -> dict:
    supplied = Path(results_root).absolute()
    if supplied.is_symlink():
        raise ConfigError("results root may not be a symlink")
    root = supplied.resolve(strict=True)
    project = Path(project_root).resolve() if project_root else root.parent
    schemas = schemas or SchemaStore(Path(__file__).parent / "schemas")
    with migration_lock(root):
        report = audit_migration(root, project, schemas)
        if not apply:
            return report
        if report["conflicts"]:
            raise ConfigError(
                "migration conflicts prevent apply: " + str(report["conflicts"])
            )
        journal = _journal(root)
        for row in report["runs"]:
            if row["action"] not in {"move", "resume", "recover"}:
                continue
            old, new = Path(row["old_path"]), Path(row["new_path"])
            entry = {
                key: row[key]
                for key in (
                    "old_path",
                    "new_path",
                    "directory_identity",
                    "inventory",
                    "state",
                )
            }
            if row["action"] == "move":
                journal["runs"].append(entry)
                _atomic_json(root / JOURNAL, journal)
            else:
                entry = next(
                    item for item in journal["runs"] if item["old_path"] == str(old)
                )
            if old.exists():
                if _directory_identity(old) != entry["directory_identity"]:
                    raise ConfigError("migration source changed since audit")
                if new.exists() or new.is_symlink():
                    if entry.get("reservation") is None:
                        raise ConfigError(
                            "unowned migration target appeared since audit"
                        )
                    _validate_reservation(new, entry["reservation"])
                _validate_clean(old, schemas)
                new.parent.mkdir(parents=True, exist_ok=True)
                _no_symlinks(new, root)
                if old.stat().st_dev != new.parent.stat().st_dev:
                    raise ConfigError("migration rename must remain on one filesystem")
                _move_run(old, new, entry, journal, root)
                for directory in (root, new.parent):
                    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
            if _directory_identity(new) != entry["directory_identity"]:
                raise ConfigError("renamed directory identity changed")
            _validate_clean(new, schemas)
            if _tree_inventory(new) != entry["inventory"]:
                raise ConfigError("renamed directory inventory changed")
            relocation = load_result_relocation(root)
            document = relocation.as_document()
            pair = {"old_path": str(old), "new_path": str(new)}
            if pair not in document["run_mappings"]:
                document["run_mappings"].append(pair)
            parse_result_relocation(root, document)
            _atomic_json(root / "RELOCATION.json", document)
            entry["state"] = "complete"
            _atomic_json(root / JOURNAL, journal)
        final = audit_migration(root, project, schemas)
        final["dry_run"] = False
        return final
