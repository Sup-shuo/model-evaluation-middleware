"""Fill unclaimed slots from a finite list of frozen managed plans."""

from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from model_evaluation.core.app import Application
from model_evaluation.core.errors import (
    ConfigError,
    ModelEvalError,
    ResourceError,
    ResultProductError,
)
from model_evaluation.core.files import atomic_json
from model_evaluation.core.parallel_execution import parallel_claims
from model_evaluation.core.placement import sample_placement, validate_placement
from model_evaluation.core.resources import FileLease, ResourceManager
from model_evaluation.core.result_product import inspect_run_product
from model_evaluation.core.serialization import json_loads_strict


def _verify(path, key, app):
    report = inspect_run_product(path, app.schemas)
    if report["outcome"] != "success" or report["plan_id"] != key:
        raise ResultProductError("queue product does not match completed plan")


def _execute(package, project, directory, plan):
    # Each worker needs a main thread for the orchestrator's signal handlers.
    app = Application(package, project)
    runner = app.orchestrator(
        results_root=directory / "results", cache_root=directory / "cache"
    )
    path = None
    try:
        # Avoid allocating a failed run while a placement is temporarily busy.
        # The orchestrator still samples again under the actual device leases.
        policy = plan.get("run_spec", {}).get("overrides", {}).get("placement")
        if policy is not None:
            resolved = plan["resolved"]
            passed, _ = sample_placement(
                app.registry,
                resolved["specs"]["platform"],
                resolved["platform"]["device"],
                policy,
            )
            if not passed:
                return {"status": "pending"}
        path = runner.execute(plan, parallel=True)
        _verify(path, plan["plan_id"], app)
        return {"status": "success", "run_dir": str(path)}
    except ModelEvalError as exc:
        path = path or exc.details.get("run_dir")
        if isinstance(exc, ResourceError) and not path:
            return {"status": "pending"}
        return {
            "status": "failed",
            "error": exc.code,
            "run_dir": str(path) if path else None,
        }


def _conflict(claims, held):
    return any(
        (c["kind"], c["id"]) in held
        and (c.get("exclusive", True) or held[c["kind"], c["id"]])
        for c in claims
    )


def _drain(app, root, plans, claims, rows, pool, workers, idle_timeout):
    resources = ResourceManager(app.host_runtime_root / "resources")
    active = {}
    retry_at = {}
    idle_since = time.monotonic()
    while True:
        held = {
            (c["kind"], c["id"]): c.get("exclusive", True)
            for key in active.values()
            for c in claims[key]
        }
        for key, row in rows.items():
            if len(active) == workers:
                break
            if row["status"] != "pending" or time.monotonic() < retry_at.get(key, 0):
                continue
            if _conflict(claims[key], held):
                continue
            # Advisory only. The worker repeats all runtime checks under lease.
            try:
                with (
                    resources.run_lock(exclusive=False),
                    resources.acquire(claims[key]),
                ):
                    pass
            except ResourceError:
                continue
            row["status"] = "running"
            atomic_json(root / "queue.json", rows)
            future = pool.submit(
                _execute, app.root, app.project_root, root / key, plans[key]
            )
            active[future] = key
            held.update(
                {(c["kind"], c["id"]): c.get("exclusive", True) for c in claims[key]}
            )
        if active:
            done, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
            for future in done:
                key = active.pop(future)
                rows[key] = future.result()
                if rows[key]["status"] == "pending":
                    retry_at[key] = time.monotonic() + 2
                else:
                    idle_since = time.monotonic()
                atomic_json(root / "queue.json", rows)
            continue
        remaining = idle_timeout - (time.monotonic() - idle_since)
        if remaining <= 0 or not any(r["status"] == "pending" for r in rows.values()):
            return rows
        time.sleep(min(2, remaining))


def run_queue(app, paths, directory, workers, idle_timeout):
    if workers < 1 or idle_timeout < 0:
        raise ConfigError("queue needs positive workers and nonnegative idle timeout")
    root = Path(directory).expanduser().resolve()
    plans, claims, targets = {}, {}, set()
    for path in paths:
        plan = app.load_plan(path)
        validate_placement(plan, app.registry, app.schemas)
        key = plan["plan_id"]
        resolved = plan["resolved"]
        if resolved["management_mode"] != "managed":
            raise ConfigError("queue requires managed single-run plans")
        model = resolved["specs"]["model"]
        target = (
            resolved["platform"]["device"]["vendor"],
            model.get("experiment_id") or model["id"],
        )
        if target in targets:
            raise ConfigError(f"duplicate queue target: {target}")
        targets.add(target)
        plans[key] = plan
        claims[key] = parallel_claims(
            plan, results_root=root / key / "results", cache_root=root / key / "cache"
        )
    with FileLease(root / ".queue.lock"):
        state = root / "queue.json"
        rows = {key: {"status": "pending"} for key in plans}
        if state.exists():
            saved = json_loads_strict(state.read_text(encoding="utf-8"))
            if not isinstance(saved, dict) or saved.keys() != rows.keys():
                raise ConfigError("queue plan set changed; use a new directory")
            for key, row in saved.items():
                if not isinstance(row, dict) or row.get("status") not in (
                    "pending",
                    "success",
                    "failed",
                ):
                    raise ConfigError(
                        "interrupted or invalid queue; reconcile workers and results before resuming"
                    )
                if row["status"] == "success":
                    run_dir = row.get("run_dir")
                    if not isinstance(run_dir, str) or not Path(
                        run_dir
                    ).resolve().is_relative_to(root / key / "results"):
                        raise ConfigError("invalid queue result directory")
                    _verify(run_dir, key, app)
                rows[key] = row
        atomic_json(state, rows)
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            return _drain(app, root, plans, claims, rows, pool, workers, idle_timeout)
