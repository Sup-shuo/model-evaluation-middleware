#!/usr/bin/env python3
"""Freeze one ordinary MatrixPlan per explicitly selected campaign target."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_evaluation import package_root
from model_evaluation.core.app import Application
from model_evaluation.core.config.documents import load_yaml_document
from model_evaluation.core.dispatch_inputs import check_plan_inputs
from model_evaluation.core.errors import ConfigError, ModelEvalError
from model_evaluation.core.files import atomic_json
from model_evaluation.core.matrix_planner import verify_matrix_plan


def load_targets(path: Path, selected: list[str]) -> dict[str, tuple[Path, Path]]:
    campaign = load_yaml_document(path, reject_secrets=True)
    targets = campaign.get("targets")
    if (
        set(campaign) != {"schema_version", "targets"}
        or campaign["schema_version"] != "1.0"
        or not isinstance(targets, dict)
        or not targets
    ):
        raise ConfigError(
            'Expected schema_version "1.0" and a non-empty targets mapping'
        )
    if missing := set(selected) - targets.keys():
        raise ConfigError(f"Unknown campaign targets: {sorted(missing)}")
    result = {}
    for name, entry in targets.items():
        if not isinstance(name, str) or not re.fullmatch(
            r"[a-z0-9][a-z0-9_-]{0,63}", name
        ):
            raise ConfigError(f"Invalid target name: {name!r}")
        if (
            not isinstance(entry, dict)
            or set(entry) != {"system", "evaluation"}
            or any(not isinstance(v, str) or not v.strip() for v in entry.values())
        ):
            raise ConfigError(f"{name}: expected system and evaluation file paths")
        if not selected or name in selected:
            result[name] = (
                path.parent / Path(entry["system"]).expanduser(),
                path.parent / Path(entry["evaluation"]).expanduser(),
            )
    return result


def protocol_rows(matrix):
    """Compare declared experiment inputs independently of target order and paths."""
    rows = {}
    for child in matrix["plans"]:
        specs = child["resolved"]["specs"]
        model, benchmark = specs["model"], specs["benchmark"]
        key = (model.get("experiment_id", model["id"]), benchmark["id"])
        if key in rows:
            raise ConfigError(f"ambiguous reference pairing for {key}")
        evaluation, dataset = specs["evaluation"], benchmark["dataset"]
        backend = specs["deployment"].get("parameters", {})
        # Installation directories are selected independently by each worker.
        machine_keys = {
            "lm_eval": {"tool_root"},
            "evalscope": {"executable"},
            "coco_caption": {"java_home", "scorer_root"},
        }.get(evaluation["framework"]["adapter"], set())
        rows[key] = {
            "model.source": model["source"],
            "benchmark.protocol": benchmark["protocol"],
            "benchmark.metrics": benchmark["metrics"],
            "dataset.provider": dataset["provider"],
            "dataset.revision": dataset.get("revision"),
            "dataset.snapshot": benchmark.get("metadata", {}).get(
                "dataset_snapshot_revision"
            ),
            "dataset.parameters": {
                k: v for k, v in dataset.get("parameters", {}).items() if k != "root"
            },
            "binding": child["resolved"]["binding_adapter"],
            "evaluator": evaluation["framework"],
            "protocol": evaluation.get("protocol"),
            "execution": evaluation.get("execution"),
            **{
                "evaluator." + k: v
                for k, v in evaluation.get("parameters", {}).items()
                if k not in machine_keys
            },
            **{
                "backend." + k: backend.get(k)
                for k in (
                    "max_model_len",
                    "generation_config",
                    "thinking_mode",
                    "chat_template_content_format",
                )
            },
        }
    return rows


def check_reference(plan, reference):
    current = protocol_rows(plan)
    if current.keys() != reference.keys():
        raise ConfigError("model and benchmark pairs differ from reference plan")
    for key, row in current.items():
        other = reference[key]
        changed = sorted(
            k
            for k in row.keys() | other.keys()
            if k not in row or k not in other or row[k] != other[k]
        )
        if changed:
            raise ConfigError(
                f"{key}: settings differ from reference plan: {', '.join(changed)}"
            )


def freeze_campaign(
    app, targets, output: Path, *, smoke: bool, check_inputs: bool, reference_plan=None
):
    reference = None
    if reference_plan is not None:
        saved = app.load_matrix_plan(reference_plan)
        reference_matrix_id = saved["matrix_id"]
        reference = protocol_rows(saved)
    plans = {}
    owners = {}
    failures = []
    for name, (system, evaluation) in targets.items():
        try:
            plan, _ = app.user_matrix_plan(system, evaluation, smoke=smoke)
            verify_matrix_plan(plan, app=app)
            if reference is not None:
                check_reference(plan, reference)
            for child in plan["plans"]:
                compat = child["compatibility"]
                if compat["status"] == "incompatible":
                    run = child["run_spec"]
                    raise ConfigError(
                        f"{run['model']} / {run['benchmark']}: "
                        + "; ".join(compat["reasons"])
                    )
                if check_inputs:
                    check_plan_inputs(app.registry, child)
                previous = owners.get(child["plan_id"])
                if previous is not None:
                    raise ConfigError(
                        f"duplicate execution plan already selected by {previous}"
                    )
            for child in plan["plans"]:
                owners[child["plan_id"]] = name
            plans[name] = plan
        except (ModelEvalError, OSError, ValueError) as exc:
            failures.append(f"{name} ({system}, {evaluation}): {exc}")
    if failures:
        raise ConfigError("\n".join(failures))

    # Reserve the whole directory exclusively. Publish the index only after all plans.
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = {
        "schema_version": "1.0",
        "smoke": smoke,
        "check_inputs": check_inputs,
        "targets": {},
    }
    if reference_plan is not None:
        manifest["reference_matrix_id"] = reference_matrix_id
    for name, plan in plans.items():
        relative = f"plans/{name}.json"
        atomic_json(output / relative, plan)
        manifest["targets"][name] = {
            "path": relative,
            "matrix_id": plan["matrix_id"],
            "system": plan["summary"]["user_config"]["system_name"],
            "runs": len(plan["plans"]),
            "pending_runtime_checks": sum(
                child["compatibility"]["status"] == "unknown" for child in plan["plans"]
            ),
        }
    atomic_json(output / "manifest.json", manifest)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument(
        "-o", "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument(
        "--target", action="append", default=[], help="Select one target (repeatable)"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Freeze one sample per task"
    )
    parser.add_argument(
        "--check-inputs", action="store_true", help="Run local plan input checks"
    )
    parser.add_argument(
        "--reference-plan",
        type=Path,
        help="Require each target to match the declared settings of this saved MatrixPlan",
    )
    args = parser.parse_args(argv)
    try:
        targets = load_targets(args.campaign.expanduser().resolve(), args.target)
        app = Application(
            package_root(), os.environ.get("MODEL_EVAL_PROJECT_ROOT") or Path.cwd()
        )
        freeze_campaign(
            app,
            targets,
            args.output.expanduser(),
            smoke=args.smoke,
            reference_plan=args.reference_plan,
            check_inputs=args.check_inputs,
        )
    except (ModelEvalError, OSError, ValueError) as exc:
        print(f"Campaign planning failed: {exc}", file=sys.stderr)
        return 1
    print(args.output.expanduser() / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
