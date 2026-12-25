"""Fill unclaimed slots from a finite list of frozen managed plans."""

from __future__ import annotations

import errno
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


def _failure(exc, path, app, plan):
    code = exc.code if isinstance(exc, ModelEvalError) else type(exc).__name__
    details = exc.details if isinstance(exc, ModelEvalError) else {}
    number = getattr(exc, "errno", None) or details.get("errno")
    transient = number in (errno.EIO, errno.ESTALE, errno.ENOTCONN, errno.ETIMEDOUT)
    row = dict(
        status="failed",
        error=code,
        run_dir=str(path) if path else None,
        stage="dispatch",
        retryable=False,
    )
    if details.get("cleanup_status") == "incomplete":
        return {**row, "category": "cleanup"}
    if path and (app is None or not getattr(exc, "_model_eval_run_dir", None)):
        return {**row, "category": "result", "stage": "unverified"}
    if path:
        try:
            report = inspect_run_product(path, app.schemas)
        except (OSError, ModelEvalError, ValueError, KeyError, TypeError):
            return {**row, "category": "result", "stage": "unverified"}
        if report["plan_id"] != plan.get("plan_id") or report["outcome"] != "failed":
            return {**row, "category": "result", "stage": "verification"}
        row["stage"] = report["failure_stage"]
        if report["cleanup"] != "clean":
            return {**row, "category": "cleanup"}
    if code in (
        "PROCESS_CLEANUP_CRITICAL",
        "PROCESS_STALE_OWNERSHIP",
        "PROCESS_INTERRUPTED",
    ):
        category = "ownership"
    elif details.get("reason") == "readiness_timeout":
        category = "readiness_timeout"
    elif code == "RESOURCE_UNAVAILABLE":
        category = "resource"
    elif number is not None:
        category = "storage"
    elif code in (
        "COMPATIBILITY_ERROR",
        "CONFIG_INVALID",
        "CONFIG_CONFLICT",
        "DEPENDENCY_MISSING",
    ):
        category = "inputs"
    elif row["stage"] == "SERVICE_STARTING":
        category = "backend"
    elif row["stage"] in ("EVALUATING", "EVALUATOR_PREFLIGHT", "NORMALIZING"):
        category = "evaluation"
    else:
        category = "execution"
    # Retry only explicit transient signals, before any evaluated segment.
    early = not path or (
        getattr(exc, "_model_eval_before_evaluation", False)
        and row["stage"]
        in (
            "CREATED",
            "PLANNED",
            "PLATFORM_READY",
            "DATA_READY",
            "TASK_READY",
            "EVALUATOR_PREFLIGHT",
            "SERVICE_STARTING",
        )
    )
    row["retryable"] = bool(
        early
        and (
            (category == "storage" and transient)
            or (
                category in ("resource", "backend") and getattr(exc, "retryable", False)
            )
        )
    )
    row["category"] = category
    if type(number) is int:
        row["errno"] = number
    return row


def _execute(package, project, directory, plan):
    # Each worker needs a main thread for the orchestrator's signal handlers.
    path = None
    app = None
    try:
        app = Application(package, project)
        runner = app.orchestrator(
            results_root=directory / "results", cache_root=directory / "cache"
        )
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
    except Exception as exc:
        path = path or getattr(exc, "_model_eval_run_dir", None)
        if isinstance(exc, ModelEvalError):
            path = path or exc.details.get("run_dir")
        if isinstance(exc, ResourceError) and not path:
            return {"status": "pending"}
        return _failure(exc, path, app, plan)


def _conflict(claims, held):
    return any(
        (c["kind"], c["id"]) in held
        and (c.get("exclusive", True) or held[c["kind"], c["id"]])
        for c in claims
    )


def _drain(
    app, root, plans, claims, rows, pool, workers, idle_timeout, startup_retries=1
):
    resources = ResourceManager(app.host_runtime_root / "resources")
    active = {}
    retry_at = {}
    backoff = {}
    idle_since = time.monotonic()
    while True:
        unsafe = [
            key
            for key, row in rows.items()
            if row.get("category") in ("cleanup", "ownership")
            or row.get("stage") == "unverified"
        ]
        held = {
            (c["kind"], c["id"]): c.get("exclusive", True)
            for key in (*active.values(), *unsafe)
            for c in claims[key]
        }
        for key, row in sorted(
            rows.items(), key=lambda item: len(item[1].get("history", []))
        ):
            if len(active) == workers:
                break
            if row["status"] != "pending" or time.monotonic() < max(
                retry_at.get(key, 0), backoff.get(key, 0)
            ):
                continue
            backoff.pop(key, None)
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
                result = future.result()
                history = rows[key].get("history", [])
                if result["status"] == "pending":
                    retry_at[key] = time.monotonic() + 2
                elif (
                    result["status"] == "failed"
                    and result.get("retryable")
                    and len(history) < startup_retries
                ):
                    history = [*history, result]
                    backoff[key] = time.monotonic() + min(30, 2 ** len(history))
                    result = {"status": "pending"}
                else:
                    idle_since = time.monotonic()
                rows[key] = {**result, **({"history": history} if history else {})}
                atomic_json(root / "queue.json", rows)
            continue
        if backoff:
            time.sleep(max(0, min(2, min(backoff.values()) - time.monotonic())))
            continue
        remaining = idle_timeout - (time.monotonic() - idle_since)
        if remaining <= 0 or not any(r["status"] == "pending" for r in rows.values()):
            return rows
        time.sleep(min(2, remaining))


def run_queue(app, paths, directory, workers, idle_timeout, startup_retries=1):
    if workers < 1 or idle_timeout < 0:
        raise ConfigError("queue needs positive workers and nonnegative idle timeout")
    if type(startup_retries) is not int or not 0 <= startup_retries <= 5:
        raise ConfigError("startup retries must be between 0 and 5")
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
                history = row.get("history", [])
                if (
                    not isinstance(history, list)
                    or len(history) > 5
                    or any(
                        not isinstance(item, dict)
                        or item.get("status") != "failed"
                        or item.get("retryable") is not True
                        for item in history
                    )
                ):
                    raise ConfigError("invalid queue retry history")
                if row["status"] == "pending" and len(history) > startup_retries:
                    raise ConfigError("pending startup retry exceeds configured budget")
                rows[key] = row
        atomic_json(state, rows)
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            return _drain(
                app,
                root,
                plans,
                claims,
                rows,
                pool,
                workers,
                idle_timeout,
                startup_retries,
            )
