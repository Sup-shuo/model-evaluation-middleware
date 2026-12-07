"""Execution scope, independent of success/failure and task count."""

from __future__ import annotations


def execution_scope(config: dict) -> dict:
    evaluation = config.get("evaluator") or config.get("evaluation") or {}
    execution = evaluation.get("execution") or {}
    parameters = evaluation.get("parameters") or {}
    limit = execution.get("sample_limit", parameters.get("limit"))
    declared = config.get("run_mode") or execution.get("mode")
    mode = (
        "smoke" if declared == "smoke" else "limited" if limit is not None else "full"
    )
    return {"run_mode": mode, "sample_limit": limit}


def plan_scope(plan: dict) -> dict:
    specs = (plan.get("resolved") or {}).get("specs") or {}
    return execution_scope({"evaluator": specs.get("evaluation") or {}})
