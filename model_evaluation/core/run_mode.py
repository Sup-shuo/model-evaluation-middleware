"""Execution scope, independent of success/failure and task count."""

from __future__ import annotations


def execution_scope(config: dict) -> dict:
    evaluation = config.get("evaluator") or config.get("evaluation") or {}
    execution = evaluation.get("execution") or {}
    parameters = evaluation.get("parameters") or {}
    limit = execution.get("sample_limit", parameters.get("limit"))
    declared = config.get("run_mode") or execution.get("mode")
    protocol = evaluation.get("protocol") or {}
    if declared == "diagnostic" or protocol.get("purpose") == "diagnostic":
        return {"run_mode": "diagnostic", "sample_limit": limit}
    if declared == "smoke" or execution.get("mode") == "smoke":
        mode = "smoke"
    elif declared == "limited" or limit is not None:
        mode = "limited"
    else:
        mode = "full"
    return {"run_mode": mode, "sample_limit": limit}


def plan_scope(plan: dict) -> dict:
    specs = (plan.get("resolved") or {}).get("specs") or {}
    return execution_scope({"evaluator": specs.get("evaluation") or {}})
