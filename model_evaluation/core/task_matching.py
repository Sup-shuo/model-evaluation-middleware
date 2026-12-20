"""Match declared model capabilities to task semantics before resource acquisition."""

from model_evaluation.core.run_mode import execution_scope


def task_match(specs: dict) -> dict | None:
    requirements = specs["benchmark"].get("task_requirements")
    if not requirements:
        return None
    caps = specs["model"].get("capabilities") or {}
    task = requirements["task"]
    checks = {"tasks." + task: caps.get("tasks", {}).get(task, "unknown")}
    if "evaluators" in requirements:
        evaluator = specs["evaluation"]["framework"]["adapter"]
        checks["evaluator." + evaluator] = (
            "supported" if evaluator in requirements["evaluators"] else "unsupported"
        )
    for key, needed in (
        ("modalities", requirements.get("modalities", [])),
        (
            "output_types",
            [requirements["output_type"]] if "output_type" in requirements else [],
        ),
    ):
        if needed:
            checks[key] = (
                "unknown"
                if key not in caps
                else "supported"
                if set(needed).issubset(caps[key])
                else "unsupported"
            )
    status = next(
        (x for x in ("unsupported", "unknown") if x in checks.values()), "supported"
    )
    return {
        "task": task,
        "status": status,
        "checks": checks,
        "source": caps.get("source", "declared") if caps else "missing",
        "recommendations": caps.get("recommended_benchmarks", []),
    }


def task_problem(specs: dict, match: dict) -> dict | None:
    if match["status"] == "supported":
        return None
    # Old catalogs remain usable. Explicit capability declarations opt into
    # requiring evidence before formal execution, while probes remain possible.
    unknown = match["status"] == "unknown"
    strict = "capabilities" in specs["model"] or "protocol" in specs["evaluation"]
    full = execution_scope(specs)["run_mode"] == "full"
    optional = unknown and not (strict and full)
    missing = ", ".join(k for k, v in match["checks"].items() if v != "supported")
    message = f"{match['task']}: {match['status']} ({missing})"
    if unknown:
        message += ". Run a smoke probe and review the model capabilities."
    if match["recommendations"]:
        message += " Recommended benchmarks: " + ", ".join(match["recommendations"])
    return {
        "code": "MODEL_TASK_UNKNOWN" if unknown else "MODEL_TASK_UNSUPPORTED",
        "severity": "warning" if optional else "error",
        "path": "model.capabilities",
        "actual": match["checks"],
        "optional": optional,
        "vocabulary": "core",
        "message": message,
    }
