from __future__ import annotations

from model_evaluation.core.artifact_modality import (
    ArtifactModalityMismatch,
    modality_skip,
)
from model_evaluation.core.errors import AdapterExecutionError


def check_backend_inputs(registry, plan: dict) -> None:
    resolved = plan["resolved"]
    if resolved["management_mode"] != "managed":
        return
    specs = resolved["specs"]
    deployment = specs["deployment"]
    if "backend" not in deployment:
        return
    backend = registry.get("backend", deployment["backend"]["adapter"])
    if "check_inputs" not in backend.identity.manifest.get("operations", ()):
        return
    model = specs["model"]
    benchmark = specs["benchmark"]
    inputs = {"model": model, "deployment": deployment}
    modality = (benchmark.get("metadata") or {}).get("input_modality")
    if modality:
        inputs["input_modality"] = modality
    try:
        backend.invoke("check_inputs", inputs, timeout=60)
    except AdapterExecutionError as exc:
        model_id = model.get("experiment_id") or model["id"]
        details = {**exc.details, "model": model_id, "benchmark": benchmark["id"]}
        source = ""
        if field := details.get("parameter"):
            override = (plan.get("run_spec", {}).get("overrides") or {}).get(
                "deployment", {}
            )
            layer = (
                "run_spec.overrides.deployment"
                if field in (override.get("parameters") or {})
                else "source_deployment_spec"
            )
            details["source"] = f"{layer}.parameters.{field}"
            source = f"{details['source']}: "
        raise AdapterExecutionError(
            exc.code,
            f"{model_id} / {benchmark['id']}: {source}{exc}",
            retryable=exc.retryable,
            details=details,
        ) from exc


def check_plan_inputs(registry, plan: dict) -> None:
    if reason := modality_skip(plan):
        raise ArtifactModalityMismatch(reason["message"], details=reason)
    check_backend_inputs(registry, plan)
