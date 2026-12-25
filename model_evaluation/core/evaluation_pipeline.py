from __future__ import annotations

import time
from pathlib import Path

from model_evaluation.core.compatibility import (
    evaluate,
    facts_from_environment,
    facts_from_service,
    merge_fact_sets,
)
from model_evaluation.core.errors import (
    CleanupCriticalError,
    CompatibilityError,
    ModelEvalError,
    ProcessError,
)
from model_evaluation.core.performance import build_performance
from model_evaluation.core.results import iso_now, plan_timezone, publish_result
from model_evaluation.core.run_finalization import _stop_backend
from model_evaluation.core.run_lifecycle import RunContext
from model_evaluation.core.serialization import json_dumps_strict


def _check_runtime_compatibility(orchestrator, context: RunContext) -> None:
    facts = merge_fact_sets(
        facts_from_service(context.service),
        facts_from_environment(
            context.resolved_platform["evaluation_environment"],
            "evaluation_environment",
        ),
    )
    report = evaluate(context.evaluator_requirements, facts)
    if report.compatible:
        return
    raise CompatibilityError(
        "; ".join(report.reasons),
        details={"diagnostics": report.diagnostics},
    )


def _verify_bound_inputs(orchestrator, context: RunContext) -> None:
    orchestrator._verify_task_artifacts(
        context.task,
        context.run_dir / ".run" / "task",
    )
    verified = orchestrator._invoke(
        context.dataset_client,
        "verify",
        {"artifact": context.dataset, "benchmark": context.benchmark},
        context={"offline": True, "final_verification": True},
        timeout=30,
    )
    if not verified["valid"]:
        raise ModelEvalError(
            f"dataset final verification failed: {verified.get('details') or {}}"
        )
    final_artifact = verified.get("artifact") or context.dataset
    orchestrator._verify_dataset_identity(
        context.plan["resolved"].get("dataset_resolution") or {},
        context.benchmark,
        final_artifact,
    )
    if final_artifact.get("fingerprint") != context.dataset.get("fingerprint"):
        raise CompatibilityError(
            "dataset artifact fingerprint changed after task binding"
        )


def _plan_evaluation(
    orchestrator,
    context: RunContext,
    segment: dict | None = None,
) -> tuple[dict, Path, dict]:
    plan = orchestrator._invoke(
        context.evaluator,
        "plan_evaluate",
        {
            "service": context.service,
            "task": context.task,
            "evaluation": context.evaluation,
            "cache_root": str(orchestrator.cache_root),
            "output_root": str(context.run_dir / ".run" / "framework_output"),
            "workspace": str(context.run_dir),
            "log_path": str(context.run_dir / "logs" / "evaluation.log"),
            "network_policy": "offline" if context.offline else "online",
        },
        context={
            "workspace": str(context.run_dir),
            "cache_root": str(orchestrator.cache_root),
            "offline": context.offline,
            **({"service_segment": segment} if segment is not None else {}),
        },
        timeout=30,
    )
    raw_root = orchestrator._confined_path(
        plan["raw_result_root"],
        context.run_dir / ".run" / "framework_output",
        label="evaluator raw_result_root",
    )
    plan["raw_result_root"] = str(raw_root)
    process = plan["process"]
    if (
        segment is not None
        and (process.get("metadata") or {}).get("service_segment") != segment
    ):
        raise CompatibilityError("Evaluator did not acknowledge the service segment")
    process.setdefault("metadata", {}).update(
        {"role": "evaluator", "run_id": context.run_id}
    )
    process, _ = orchestrator.prepare_process_for_environment(
        process,
        platform_spec=context.platform,
        resolved_platform=context.resolved_platform,
        role="evaluator",
        context={"workspace": str(context.run_dir), "offline": context.offline},
        timeout=5,
    )
    return plan, raw_root, process


def _run_evaluator(orchestrator, context: RunContext, process: dict) -> dict:
    orchestrator._status(context.run_dir, "EVALUATING")
    # Sticky across service restarts, unlike the per-segment return code.
    context.evaluation_started = True
    started_at = iso_now(context.plan)
    clock = time.monotonic()
    completed = orchestrator.pm.run(process)
    timing = {
        "started_at": started_at,
        "finished_at": iso_now(context.plan),
        "duration_seconds": time.monotonic() - clock,
    }
    context.evaluator_returncode = completed.returncode
    if completed.returncode != 0:
        raise ProcessError(f"evaluator exited with rc={completed.returncode}")
    return timing


def _result_model(context: RunContext) -> str:
    return str(
        context.model.get("experiment_id")
        or (context.model.get("metadata") or {}).get("experiment_id")
        or context.model["id"]
    )


def _normalize_result(
    orchestrator,
    context: RunContext,
    evaluation_plan: dict,
    result_model: str,
) -> dict:
    orchestrator._status(context.run_dir, "NORMALIZING")
    return orchestrator._invoke(
        context.evaluator,
        "normalize",
        {
            "raw_result_root": evaluation_plan["raw_result_root"],
            "task": context.task,
            "service": context.service,
            "run_metadata": {
                "run_id": context.run_id,
                "model": result_model,
                "benchmark": context.benchmark["id"],
            },
        },
        context={"workspace": str(context.run_dir)},
        timeout=20,
    )


def _validate_result(
    orchestrator,
    context: RunContext,
    result: dict,
    raw_root: Path,
    result_model: str,
) -> str:
    expected_framework = context.evaluation["framework"]["adapter"]
    identity = (
        result.get("run_id"),
        result.get("model"),
        result.get("benchmark"),
        result.get("framework"),
    )
    expected = (
        context.run_id,
        result_model,
        context.benchmark["id"],
        expected_framework,
    )
    if identity != expected:
        raise CompatibilityError(
            "CanonicalResult identity disagrees with the executing run/evaluator"
        )

    task_metrics = context.task.get("metrics") or {}
    required_metrics = context.benchmark.get("metrics") or []
    if task_metrics.get("namespace") == "canonical":
        missing = [
            name
            for name in required_metrics
            if name not in (result.get("metrics") or {})
        ]
        if missing:
            raise CompatibilityError(
                f"CanonicalResult is missing BenchmarkSpec metrics: {missing}"
            )
    orchestrator._verify_canonical_raw_result(result, raw_root)
    return expected_framework


def _publish(
    orchestrator,
    context: RunContext,
    result: dict,
    raw_root: Path,
    result_model: str,
    framework: str,
    timing: dict,
) -> None:
    token_usage = result.pop("token_usage", None)
    performance = build_performance(
        run_id=context.run_id,
        model=result_model,
        benchmark=context.benchmark["id"],
        framework=framework,
        evaluation_started_at=timing["started_at"],
        evaluation_finished_at=timing["finished_at"],
        evaluation_duration_seconds=timing["duration_seconds"],
        token_usage=token_usage,
    )
    result["metadata"] = {
        **(result.get("metadata") or {}),
        "started_at": context.started_at,
        "finished_at": iso_now(context.plan),
        "timezone": getattr(plan_timezone(context.plan), "key", "Asia/Shanghai"),
    }
    publish_result(
        context.run_dir,
        raw_root,
        result,
        performance=performance,
        schemas=orchestrator.schemas,
    )


def _segments(context):
    plan = context.task.get("execution", {}).get("service_segments")
    if plan is None:
        yield None
        return
    if context.mode != "managed":
        raise CompatibilityError("Service segments require a managed backend")
    samples, size = plan["samples"], plan["size"]
    if any(type(n) is not int or n <= 0 for n in (samples, size)):
        raise CompatibilityError("Invalid service segment dimensions")
    for start in range(0, samples, size):
        yield {"start": start, "stop": min(start + size, samples)}


def _finish_segment(orchestrator, context, segment):
    report = _stop_backend(
        orchestrator, context.backend_handle, context.backend_shutdown
    )
    error = report.pop("_internal_error", None)
    clean = report.get("status") == "clean" and not report.get(
        "owned_process_group_remaining"
    )
    if clean:
        context.backend_handle = None
        context.backend_shutdown = None
    with (context.run_dir / "logs" / "service_restarts.jsonl").open(
        "a", encoding="utf-8"
    ) as log:
        log.write(
            json_dumps_strict(
                {"segment": segment, "cleanup": orchestrator._redact_diagnostic(report)}
            )
            + "\n"
        )
    if not clean or error is not None:
        # Retain an unresolved handle for the finalizer's idempotent cleanup.
        raise CleanupCriticalError(
            "Cannot restart after incomplete backend cleanup",
            details={"cleanup_status": "incomplete"},
        ) from error
    context.service = None
    context.evaluator_returncode = None


def evaluate_and_publish(orchestrator, context: RunContext, *, start_service) -> None:
    # All segments stay inside the same run and resource leases. Only the last
    # evaluator produces the complete result for normalization and publication.
    previous = timing = identity = None
    for segment in _segments(context):
        if previous is not None:
            _finish_segment(orchestrator, context, previous)
        start_service(orchestrator, context)
        _check_runtime_compatibility(orchestrator, context)
        _verify_bound_inputs(orchestrator, context)
        evaluation_plan, raw_root, process = _plan_evaluation(
            orchestrator, context, segment
        )
        if segment is not None:
            service = context.service
            if context.backend_handle is None or service.get("ownership") != "managed":
                raise CompatibilityError("Service restart requires an owned process")
            current = (
                service["model"],
                service["protocols"],
                service.get("context_length"),
                raw_root,
            )
            if identity is not None and current != identity:
                raise CompatibilityError(
                    "Service or output identity changed between segments"
                )
            identity = current
        elapsed = _run_evaluator(orchestrator, context, process)
        if segment is not None and context.backend_handle.process.poll() is not None:
            raise ProcessError("Managed backend exited before segment completion")
        if timing is None:
            timing = elapsed
        else:
            timing["finished_at"] = elapsed["finished_at"]
            timing["duration_seconds"] += elapsed["duration_seconds"]
        previous = segment
    result_model = _result_model(context)
    result = _normalize_result(
        orchestrator,
        context,
        evaluation_plan,
        result_model,
    )
    execution = {}
    process_metadata = evaluation_plan["process"].get("metadata") or {}
    generation = process_metadata.get("comparison_generation")
    if generation is not None:
        execution["generation"] = generation
    reproducibility = process_metadata.get("reproducibility")
    comparison_evaluator = process_metadata.get("comparison_evaluator")
    if reproducibility is not None:
        execution["evaluator"] = {
            **reproducibility,
            **(comparison_evaluator or {}),
            "framework_revision": process_metadata.get("framework_revision"),
            "framework_dirty": process_metadata.get("framework_dirty"),
        }
    elif comparison_evaluator is not None:
        execution["evaluator"] = comparison_evaluator
    service = context.service
    context_length = service.get("context_length")
    evidence = ((service.get("metadata") or {}).get("capability_evidence") or {}).get(
        "context_length"
    )
    if context_length is not None and evidence in {
        "observed_models",
        "observed_models_capped_by_configuration",
        "declared_by_managed_start_config",
    }:
        execution["service_context_length"] = context_length
        execution["service_context_evidence"] = evidence
    if execution:
        result.setdefault("metadata", {})["comparison_execution"] = execution
    framework = _validate_result(
        orchestrator,
        context,
        result,
        raw_root,
        result_model,
    )
    _publish(
        orchestrator,
        context,
        result,
        raw_root,
        result_model,
        framework,
        timing,
    )


__all__ = ["evaluate_and_publish"]
