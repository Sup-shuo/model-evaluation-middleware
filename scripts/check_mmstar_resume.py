#!/usr/bin/env python3
"""Diagnose a partial full MMStar run without starting or resuming an evaluation."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_evaluation import package_root
from model_evaluation.adapters.binding.evalscope.impl import _basis
from model_evaluation.adapters.evaluator.evalscope.archived_mmstar import (
    full_subset_counts,
)
from model_evaluation.adapters.evaluator.evalscope.mmstar_cli import (
    DIRECT_PROMPT,
    NATIVE_PROMPT,
    VERSION,
)
from model_evaluation.adapters.evaluator.evalscope.mmstar_scores import projection
from model_evaluation.adapters.evaluator.evalscope.predictions import (
    prediction_rows,
    sample_rows,
)
from model_evaluation.core.errors import ModelEvalError
from model_evaluation.core.execution_plan import validate_execution_plan
from model_evaluation.core.result_product import inspect_run_product
from model_evaluation.core.results import build_run_config
from model_evaluation.core.run_mode import plan_scope
from model_evaluation.core.schema.validator import SchemaStore
from model_evaluation.sdk.jsonutil import loads
from model_evaluation.sdk.runtime import AdapterError


class EvidenceError(ValueError):
    """A diagnostic safe to print without including prompts, images or predictions."""


def require(condition, reason):
    if not condition:
        raise EvidenceError(reason)


def _val_rows(path):
    import pyarrow as pa

    with pa.memory_map(str(path), "r") as source:
        for batch in pa.ipc.open_stream(source):
            yield from batch.to_pylist()


def _dataset(rows, counts):
    seen = Counter()
    samples = {}
    for row in rows:
        idx, subset = row["index"], row["category"]
        require(
            type(idx) is int and idx >= 0 and idx not in samples, "invalid val index"
        )
        require(
            subset in counts
            and row["meta_info"]["split"] == "val"
            and row["answer"] in ("A", "B", "C", "D")
            and row["image"]["bytes"],
            "invalid val record",
        )
        # EvalScope's cache index starts at zero in each category.
        samples[idx] = (seen[subset], row)
        seen[subset] += 1
    require(seen == counts, "incomplete val dataset")
    return samples


def _check_sample(kind, row, expected, prompt, model, project):
    position, item = expected
    idx, subset = item["index"], item["category"]
    pred = kind == "predictions"
    score = None if pred else row["sample_score"]
    md = row["metadata"] if pred else score["sample_metadata"]
    require(
        type(row["index"]) is int
        and row["index"] == position
        and (
            pred or (type(score["sample_id"]) is int and score["sample_id"] == position)
        )
        and all(md[k] == item[k] for k in ("index", "category", "l2_category"))
        and all(
            md[k] == item["meta_info"][k] for k in ("source", "split", "image_path")
        ),
        "sample identity mismatch",
    )
    user, answer = row["messages"]
    text, image = user["content"]
    require(
        user["role"] == "user"
        and answer["role"] == "assistant"
        and text["type"] == "text"
        and text["text"] == prompt.format(question=item["question"])
        and image["type"] == "image"
        and image["image"]
        == "data:image/jpeg;base64,"
        + base64.b64encode(item["image"]["bytes"]).decode("ascii"),
        "original input mismatch",
    )
    record = project(kind, row, (subset, idx))
    if pred:
        output = row["model_output"]
        require(
            row["model"] == output["model"] == model
            and output["usage"]["output_tokens"] > 0
            and output["choices"][0]["message"] == answer,
            "invalid generation, model or answer mismatch",
        )
    else:
        require(
            row["target"] == item["answer"]
            and score["score"]["prediction"] == answer["content"],
            "reference or reviewed answer mismatch",
        )
    return answer["content"], record


def _pairs(root, model, samples, prompt, project):
    require(
        root.resolve() == root and root.is_dir(), "missing or linked framework output"
    )
    outputs = {}
    budget_stops = []
    for kind in ("predictions", "reviews"):
        folder = root / kind
        files = sorted(folder.rglob("*.jsonl"))
        require(
            not folder.is_symlink()
            and all(
                f.resolve() == f and f.parent == folder / model and f.is_file()
                for f in files
            ),
            f"unexpected {kind} files",
        )
        seen = outputs[kind] = {}
        rows = (
            prediction_rows(root, paths=files)
            if kind == "predictions"
            else sample_rows(files, kind)
        )
        for path, line, row in rows:
            md = (
                row["metadata"]
                if kind == "predictions"
                else row["sample_score"]["sample_metadata"]
            )
            idx = md["index"]
            require(
                type(idx) is int
                and idx in samples
                and idx not in seen
                and path.name == f"mm_star_{samples[idx][1]['category']}.jsonl",
                f"unknown, duplicate or misplaced {kind} identity on line {line}",
            )
            try:
                seen[idx], record = _check_sample(
                    kind, row, samples[idx], prompt, model, project
                )
            except EvidenceError as exc:
                raise EvidenceError(f"{kind} index {idx}: {exc}") from exc
            if kind == "predictions" and record.reason == "max_tokens":
                loop = record.budget_loop
                budget_stops.append(
                    {
                        "index": idx,
                        "repeated_tail": record.repeated_tail,
                        "periodic_tail_chars": loop._asdict() if loop else None,
                    }
                )
    pred, review = outputs["predictions"], outputs["reviews"]
    paired = pred.keys() & review.keys()
    require(
        all(pred[i] == review[i] for i in paired), "prediction/review answer conflict"
    )
    return {
        "budget_stops": sorted(budget_stops, key=lambda row: row["index"]),
        "paired_count": len(paired),
        "paired_indices": sorted(paired),
        "predictions_only": sorted(pred.keys() - paired),
        "reviews_only": sorted(review.keys() - paired),
        "unseen_count": len(samples.keys() - pred.keys() - review.keys()),
    }


def inspect(run, plan_path, val_arrow):
    schemas = SchemaStore(package_root() / "schemas")
    plan = loads(plan_path.read_text(encoding="utf-8"))
    validate_execution_plan(plan, schemas)
    require(
        plan_scope(plan) == {"run_mode": "full", "sample_limit": None},
        "expected a full single plan",
    )
    require(not run.is_symlink(), "linked run directory")
    run = run.resolve(strict=True)
    config = loads((run / "config/run_config.json").read_text(encoding="utf-8"))
    schemas.validate("run_config", config)
    require(
        config
        == build_run_config(plan, run_id=run.name, started_at=config["started_at"]),
        "run configuration differs from the frozen plan",
    )
    blockers = []
    if (run / "terminal.json").is_file():
        status = inspect_run_product(run, schemas)
        require(
            (status["outcome"], status["cleanup"], status["failure_stage"])
            == ("failed", "clean", "EVALUATING"),
            "expected failed/clean during evaluation",
        )
        state = "failed_clean"
    else:
        state = "unfinished"
        blockers.append("no_terminal_product")

    evaluator = config["evaluator"]
    basis = _basis(config["benchmark"], {}, evaluator)
    runtime = loads((run / "config/runtime_versions.json").read_text(encoding="utf-8"))
    schemas.validate("runtime_versions", runtime)
    facts = runtime["evaluator"]["facts"]
    backend = config["backend"]
    policy = basis["protocol"]["evalscope_result_validation"]
    counts = full_subset_counts()
    require(
        config["adapters"] == runtime["adapters"]
        and evaluator["framework"]["adapter"] == facts["framework"] == "evalscope"
        and evaluator["parameters"]["expected_version"]
        == facts["framework_version"]
        == VERSION
        and basis["task_id"] == facts["task_id"] == "mm_star"
        and basis["dataset_args"] == {"eval_split": "val", "few_shot_num": 0}
        and policy["require_images"] is True
        and policy["subset_counts"] == counts
        and backend["management"]["mode"] == "managed",
        "unsupported MMStar protocol or runtime",
    )
    probes = [
        p for p in runtime["backend"].get("probes", []) if p["id"] == "model.config"
    ]
    if not probes:
        blockers.append("missing_model_probe")
    else:
        (probe,) = probes
        model = probe["facts"]
        require(
            probe["status"] == "passed"
            and model["model_path"] == backend["model_location"]["local_path"]
            and model["max_model_len"] == backend["parameters"]["max_model_len"]
            and model["language_model_only"] is False,
            "model path, capacity or visual configuration mismatch",
        )
    task = {
        "metrics": basis["metric_contract"],
        "metadata": {"mmstar_answer_protocol": basis["mmstar_answer_protocol"]},
    }
    protocol, project = projection(
        task, config["backend"]["parameters"]["max_model_len"]
    )
    prompt = {"thinking": NATIVE_PROMPT, "direct": DIRECT_PROMPT}[protocol["mode"]]
    samples = _dataset(_val_rows(val_arrow), counts)
    pairs = _pairs(
        run / ".run/framework_output", config["model"]["id"], samples, prompt, project
    )
    if not pairs["paired_count"] or pairs["predictions_only"] or pairs["reviews_only"]:
        blockers.append("missing_prediction_or_review")
    # Core records a model source/path, not an immutable identity of loaded weights.
    blockers.append("loaded_weight_identity_unverified")
    return {"run_id": run.name, "state": state, "blockers": blockers, **pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("run", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--val-arrow", type=Path, required=True)
    args = parser.parse_args()
    report = {"read_only": True, "can_resume": False}
    try:
        report.update(inspect(args.run, args.plan, args.val_arrow))
    except EvidenceError as exc:
        report["blockers"] = [str(exc)]
    except (
        AdapterError,
        ModelEvalError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        ImportError,
    ) as exc:
        report["blockers"] = [f"invalid or unavailable evidence ({type(exc).__name__})"]
    print(json.dumps(report))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
