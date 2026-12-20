from __future__ import annotations

import copy
import json
from pathlib import Path

from model_evaluation.commands.render import render_doctor
from model_evaluation.core.artifact_modality import modality_skip
from model_evaluation.core.dispatch_inputs import (
    backend_task_inputs,
    check_backend_inputs,
)
from model_evaluation.core.errors import ModelEvalError
from model_evaluation.core.security import redact_diagnostic

EVALUATOR_DOCTOR_RPC_TIMEOUT_SECONDS = 30


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", "replace")
    return str(value)


def _prepare_process(
    orchestrator,
    process: dict,
    *,
    platform: dict,
    resolved_platform: dict,
    role: str,
    base_patches=(),
) -> tuple[dict, list]:
    return orchestrator.prepare_process_for_environment(
        process,
        platform_spec=platform,
        resolved_platform=resolved_platform,
        role=role,
        base_patches=tuple(base_patches),
        context={"doctor": True, "offline": True, "preflight": True},
        timeout=5,
    )


def _evaluator_check(
    app,
    orchestrator,
    evaluator: dict,
    cache_root: str,
    platform: dict,
    resolved_platform: dict,
    benchmark: dict | None = None,
) -> tuple[dict, list]:
    client = app.registry.get("evaluator", evaluator["framework"]["adapter"])
    warnings: list = []
    try:
        operations = client.identity.manifest.get("operations") or []
        if "plan_preflight" not in operations:
            snapshot = client.invoke(
                "snapshot",
                {"evaluation": evaluator},
                context={"doctor": True, "offline": True},
                timeout=EVALUATOR_DOCTOR_RPC_TIMEOUT_SECONDS,
            )
            return (
                {
                    "status": "ok" if not snapshot.get("probe_error") else "failed",
                    "snapshot": snapshot,
                },
                warnings,
            )

        planned = client.invoke(
            "plan_preflight",
            {"evaluation": evaluator, "cache_root": cache_root},
            context={
                "doctor": True,
                "benchmark": benchmark or {},
                "cache_root": cache_root,
                "offline": True,
                "preflight": True,
            },
            timeout=EVALUATOR_DOCTOR_RPC_TIMEOUT_SECONDS,
        )
        process = copy.deepcopy(planned["process"])
        process.setdefault("metadata", {})["role"] = "doctor_evaluator_preflight"
        process, warnings = _prepare_process(
            orchestrator,
            process,
            platform=platform,
            resolved_platform=resolved_platform,
            role="evaluator",
        )
        completed = orchestrator.pm.run(process)
        check = {
            "status": "ok" if completed.returncode == 0 else "failed",
            "returncode": completed.returncode,
            "stdout": _text(completed.stdout)[:4000],
            "stderr": _text(completed.stderr)[:4000],
        }
        if planned.get("result_format") == "preflight_result":
            result = orchestrator._preflight_json_result(_text(completed.stdout))
            app.schemas.validate("preflight_probe_result", result)
            check["result"] = result
            if (completed.returncode == 0) != (result["status"] == "passed"):
                check["status"] = "failed"
                check["error"] = "preflight process/result status mismatch"
        return check, warnings
    except Exception as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}, warnings


def _backend_check(
    app,
    orchestrator,
    child: dict,
    cache_root: str,
    platform: dict,
    resolved_platform: dict,
    model: dict,
    deployment: dict,
) -> tuple[dict, list]:
    if deployment["management"]["mode"] != "managed":
        return {"status": "deferred_external"}, []
    warnings: list = []
    backend = app.registry.get("backend", deployment["backend"]["adapter"])
    try:
        overrides = child["run_spec"].get("overrides") or {}
        offline = bool(overrides.get("offline", False))
        adapter_context = {"doctor": True, "offline": offline}
        if "placement" in overrides:
            adapter_context["placement"] = True
        operations = backend.identity.manifest.get("operations") or []
        if "plan_preflight" in operations:
            planned = backend.invoke(
                "plan_preflight",
                {
                    **backend_task_inputs(child),
                    "model": model,
                    "deployment": deployment,
                    "platform": resolved_platform,
                    "network_policy": "offline" if offline else "online",
                },
                context={**adapter_context, "preflight": True},
                timeout=5,
            )
            report = orchestrator.run_backend_preflight(
                planned,
                platform_spec=platform,
                resolved_platform=resolved_platform,
                raise_on_failure=False,
            )
            return {
                "status": "ok" if report["status"] == "passed" else "failed",
                "preflight": report,
            }, warnings

        start = backend.invoke(
            "plan_start",
            {
                **backend_task_inputs(child),
                "model": model,
                "deployment": deployment,
                "platform": resolved_platform,
                "endpoint": child["resolved"].get("endpoint", {}),
                "log_path": str(Path(cache_root) / "doctor-backend.log"),
                "network_policy": "offline" if offline else "online",
            },
            context=adapter_context,
            timeout=5,
        )
        probe = copy.deepcopy(start["dependency_probe"])
        original_argv = list(probe.get("argv") or [])
        probe.setdefault("metadata", {})["role"] = "doctor_backend_dependency_probe"
        probe, warnings = _prepare_process(
            orchestrator,
            probe,
            platform=platform,
            resolved_platform=resolved_platform,
            role="backend",
            base_patches=(
                ("device", resolved_platform.get("device_env_patch")),
                ("runtime", resolved_platform.get("runtime_env_patch")),
            ),
        )
        completed = orchestrator.pm.run(probe)
        return {
            "status": "ok" if completed.returncode == 0 else "failed",
            "returncode": completed.returncode,
            "argv": original_argv,
            "wrapped_argv": probe.get("argv"),
            "stdout": _text(completed.stdout)[:4000],
            "stderr": _text(completed.stderr)[:4000],
        }, warnings
    except Exception as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}, warnings


def _doctor_row(app, orchestrator, child: dict, cache_root: str) -> dict:
    specs = child["resolved"]["specs"]
    platform = specs["platform"]
    resolved_platform = child["resolved"].get("platform") or {}
    model = specs["model"]
    metadata = model.get("metadata") or {}
    model_id = (
        model.get("experiment_id") or metadata.get("experiment_id") or model["id"]
    )
    row = {
        "model_id": model_id,
        "model_label": model.get("label") or metadata.get("label") or model_id,
        "model_ref": (model.get("source") or {}).get("ref"),
        "benchmark": specs["benchmark"]["id"],
        "compatibility": child["compatibility"]["status"],
        "reasons": child["compatibility"].get("reasons") or [],
        "backend_environment": (resolved_platform.get("backend_environment") or {}).get(
            "identity"
        ),
        "evaluation_environment": (
            resolved_platform.get("evaluation_environment") or {}
        ).get("identity"),
        "runtime": (resolved_platform.get("runtime") or {}).get("family"),
        "devices": [
            device.get("id")
            for device in ((resolved_platform.get("device") or {}).get("devices") or [])
        ],
        "checks": {},
        "deferred": ["backend service readiness", "service capability compatibility"],
        "warnings": copy.deepcopy(child.get("warnings") or []),
    }
    skip = modality_skip(child)
    if skip:
        row["checks"]["artifact_modality"] = {"status": "skipped", **skip}
        row["reasons"] = [*row["reasons"], skip["message"]]
        return row
    try:
        checked = check_backend_inputs(app.registry, child)
        if checked:
            row["checks"]["backend_inputs"] = {"status": "ok", **checked}
            row["warnings"].extend(
                item["message"] for item in checked.get("warnings", [])
            )
    except ModelEvalError as exc:
        row["checks"]["backend_inputs"] = {
            "status": "failed",
            "code": exc.code,
            "details": exc.details,
            "error": str(exc),
        }
        row["reasons"] = [*row["reasons"], str(exc)]
        return row
    # Probes publish process records too. Keep them visible to parallel recovery
    # and exclude a serial reaper until both environment checks have finished.
    with (
        orchestrator.resources.run_lock(exclusive=False),
        orchestrator.pm.parallel_controller(orchestrator.cache_root),
    ):
        evaluator, evaluator_warnings = _evaluator_check(
            app,
            orchestrator,
            specs["evaluation"],
            cache_root,
            platform,
            resolved_platform,
            specs["benchmark"],
        )
        backend, backend_warnings = _backend_check(
            app,
            orchestrator,
            child,
            cache_root,
            platform,
            resolved_platform,
            model,
            specs["deployment"],
        )
    row["checks"]["evaluator_environment"] = evaluator
    row["checks"]["backend_environment"] = backend
    row["warnings"].extend(evaluator_warnings)
    row["warnings"].extend(backend_warnings)
    return row


def build_doctor_report(
    app,
    *,
    plan=None,
    bundle=None,
    system_config: str | None = None,
    evaluation_config: str | None = None,
    smoke: bool = False,
) -> dict:
    """Return the structured doctor report without rendering it.

    ``check`` and ``doctor`` deliberately share this implementation so their
    preflight semantics cannot drift.  Callers that already planned a user
    configuration may pass the detached plan/bundle pair to avoid resolving it
    twice.
    """

    if plan is None or bundle is None:
        plan, bundle = app.user_matrix_plan(
            system_config,
            evaluation_config,
            smoke=smoke,
        )
    orchestrator = app.orchestrator(
        results_root=bundle.results_root,
        cache_root=bundle.cache_root,
    )
    rows = [
        _doctor_row(app, orchestrator, child, bundle.cache_root)
        for child in plan["plans"]
    ]
    ok = all(
        row["compatibility"] != "incompatible"
        and all(check.get("status") != "failed" for check in row["checks"].values())
        for row in rows
    )
    payload = {
        "ok": ok,
        "scope": "local-workload-preflight-no-service-start",
        "system": bundle.system["system"]["name"],
        "selected_profiles": bundle.generated.get("selected_profiles", {}),
        "runs": rows,
    }
    return redact_diagnostic(payload, orchestrator.pm.secrets.redaction_values())


def run_doctor(
    app,
    *,
    system_config: str | None,
    evaluation_config: str | None,
    output_format: str,
    smoke: bool = False,
) -> bool:
    redacted = build_doctor_report(
        app,
        system_config=system_config,
        evaluation_config=evaluation_config,
        smoke=smoke,
    )
    if output_format == "json":
        print(json.dumps(redacted, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(render_doctor(redacted), end="")
    return bool(redacted["ok"])
