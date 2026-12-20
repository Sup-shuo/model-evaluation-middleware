"""Collect local formal runs and render comparable, provenance-aware tables."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from urllib.parse import quote

from model_evaluation.adapters.evaluator.evalscope.archived_mmstar import (
    validate_full_run,
)
from model_evaluation.core.result_layout import (
    iter_run_dirs,
    load_model_catalog,
    run_identity,
)
from model_evaluation.core.serialization import json_dumps_strict
from model_evaluation.results import load_run
from model_evaluation.summary_conditions import (
    COMPARISON_VERSION,
    comparison_conditions,
)
from model_evaluation.summary_schema import (
    GENERATOR,
    SCHEMA_VERSION,
    deduplicate,
    formal_reason,
    summary_for_output,
    validate_candidate,
    validate_summary,
)

# Modern Beijing time is UTC+08:00; do not require host tzdata for offline tooling.
TIMEZONE = timezone(timedelta(hours=8), name="Asia/Shanghai")


def now():
    return datetime.now(TIMEZONE)


def _model_metadata(config, catalog):
    model = config.get("model") or {}
    metadata = dict(model.get("metadata") or {})
    ref = (model.get("source") or {}).get("ref")
    for known in catalog or []:
        matches = (
            (known.get("source") or {}).get("ref") == ref
            if ref
            else known.get("id") == model.get("id")
        )
        if matches:
            for key in ("derived_from", "transformation"):
                if key not in metadata and key in (known.get("metadata") or {}):
                    metadata[key] = known["metadata"][key]
    return metadata


def candidate_from_run(run_dir, results_root, *, project_root=None, model_catalog=None):
    product = load_run(
        run_dir
    )  # load_run calls the public inspect_run_product validator.
    report = product.summary()
    if report["outcome"] != "success" or report["cleanup"] != "clean":
        raise ValueError("requires terminal success and clean cleanup")
    runtime = product.runtime()
    config = runtime["run_config"]
    result = product.result() or {}
    for record in (
        config,
        product.terminal(),
        result.get("metadata") or {},
        product.metrics.scope(),
    ):
        reason = formal_reason(record, report["run_id"])
        if reason:
            raise ValueError(reason)
    recorded = result.get("metadata") or {}
    gate = recorded.get("quality_gate")
    if "quality_gate" in recorded and (
        not isinstance(gate, dict) or gate.get("passed") is not True
    ):
        raise ValueError("run failed its configured quality gate")
    benchmark_id = report["benchmark"].lower()
    coverage = None
    if benchmark_id == "bbh":
        if report["tasks"] != 24 or report["effective_samples"] != 5761:
            raise ValueError("BBH requires 24 tasks and 5761 effective samples")
    elif benchmark_id == "mmstar":
        if report["framework"] != "evalscope":
            raise ValueError(
                "MMStar full-run verification requires published EvalScope evidence"
            )
        coverage = validate_full_run(product)
    if model_catalog is None:
        if project_root is None:
            project_root = next(
                (
                    p
                    for p in Path(run_dir).resolve().parents
                    if (p / "config/models").is_dir()
                ),
                None,
            )
        model_catalog = load_model_catalog(project_root) if project_root else []
    identity = run_identity(
        run_dir, project_root=project_root, model_catalog=model_catalog
    )
    benchmark = config.get("benchmark") or {}
    evaluator = config.get("evaluator") or {}
    parameters = ((evaluator.get("framework") or {}).get("parameters") or {}).copy()
    parameters.update(evaluator.get("parameters") or {})
    metadata = _model_metadata(config, model_catalog)
    protocol = {
        "benchmark_protocol": benchmark.get("protocol") or {},
        "dataset": {
            k: v
            for k, v in (benchmark.get("dataset") or {}).items()
            if k in {"provider", "revision", "split", "subset", "name", "version"}
        },
        "framework_revision": parameters.get("framework_revision"),
        "metric_map": (parameters.get("metric_maps") or {}).get(
            report["benchmark"], {}
        ),
        "evaluation_execution": {
            k: v
            for k, v in (evaluator.get("execution") or {}).items()
            if k in {"sample_limit", "limit", "fewshot", "num_fewshot", "split"}
            and v is not None
        },
        "seeds": {k: v for k, v in parameters.items() if k.endswith("seed")},
    }
    if report["framework"] == "evalscope":
        if parameters.get("max_tokens") is not None:
            protocol["max_tokens"] = parameters["max_tokens"]
        if (
            benchmark_id == "mmstar"
            and parameters.get("mmstar_answer_protocol") is not None
        ):
            protocol["mmstar_answer_protocol"] = parameters["mmstar_answer_protocol"]
    backend = ((config.get("backend") or {}).get("backend") or {}).get("adapter")
    if not backend:
        raise ValueError("backend adapter is missing")
    is_derived = bool(
        metadata.get("derived_from")
        or metadata.get("transformation")
        or (
            not identity["original_model"].startswith("unknown:")
            and identity["original_model"] != identity["model_ref"]
        )
    )
    protocol["conditions"] = comparison_conditions(
        config,
        runtime.get("runtime_versions") or {},
        result.get("metadata") or {},
        report["framework"],
        backend,
        benchmark_id,
        is_derived=is_derived,
    )
    results_root = Path(results_root).expanduser().resolve()
    return {
        "run_id": report["run_id"],
        "platform": identity["platform"],
        "original_model": identity["original_model"],
        "variant": identity["variant"],
        "model_ref": identity["model_ref"],
        "benchmark": report["benchmark"],
        "framework": report["framework"],
        "backend": backend,
        "finished_at": report["finished_at"],
        "metrics": product.metrics.summary(),
        "protocol": protocol,
        "tasks": report["tasks"],
        "effective_samples": report["effective_samples"],
        **({"mmstar_coverage": coverage} if coverage is not None else {}),
        "outcome": "success",
        "cleanup": "clean",
        "formal": True,
        "origins": [
            {
                "source": str(results_root),
                "run_path": Path(run_dir)
                .resolve()
                .relative_to(results_root)
                .as_posix(),
            }
        ],
        "transformation": metadata.get("transformation") or {},
        "is_derived": is_derived,
    }


def make_document(candidates, *, kind, inputs, excluded=()):
    return validate_summary(
        {
            "schema_version": SCHEMA_VERSION,
            "generator": GENERATOR,
            "generated_at": now().isoformat(timespec="seconds"),
            "source": {"kind": kind, "inputs": list(inputs)},
            "candidates": deduplicate(candidates),
            "excluded": list(excluded),
        }
    )


def collect_results(results_root, *, project_root=None):
    root = Path(results_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"results root does not exist: {root}")
    catalog_root = project_root or next(
        (p for p in (root, *root.parents) if (p / "config/models").is_dir()), None
    )
    catalog = load_model_catalog(catalog_root) if catalog_root else []
    candidates, excluded = [], []
    for run in iter_run_dirs(root):
        try:
            candidate = candidate_from_run(
                run, root, project_root=project_root, model_catalog=catalog
            )
            validate_candidate(candidate)
            candidates.append(candidate)
        except Exception as exc:
            excluded.append(
                {
                    "source": str(root),
                    "run_path": Path(run).relative_to(root).as_posix(),
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
    return make_document(
        candidates, kind="local-results", inputs=[str(root)], excluded=excluded
    )


def _safe(value):
    return escape(str(value), quote=False).replace("|", "&#124;").replace("\n", " ")


def _metric_unit(name, metric):
    return metric.get("unit", "ratio" if name == "accuracy" else "unspecified")


def _transformation_label(transformation):
    kind = transformation.get("kind", "转换")
    dtype = transformation.get("output_dtype", "")
    if kind == "dequantize" and dtype == "bfloat16":
        return "BF16"
    if kind == "extract_text_language_model":
        return "文本主干BF16" if dtype == "bfloat16" else "文本主干" + str(dtype)
    if kind == "config_normalization":
        return "配置视图"
    return " ".join(str(x) for x in (kind, dtype) if x)


def _comparison(row):
    protocol = dict(row["protocol"])
    conditions = protocol.pop("conditions", None)
    if conditions is None:
        return protocol, {}, {}, ["comparison evidence absent from this export"]
    alignment = conditions["alignment"]
    if row["framework"] == "evalscope":
        for key in ("seeds", "max_tokens", "mmstar_answer_protocol"):
            protocol.pop(key, None)
    if row["framework"] == "lm_eval":
        if alignment.get("Evaluator revision"):
            protocol.pop("framework_revision", None)
        if "random_seed" in alignment:
            protocol.pop("seeds", None)
    unknown = conditions["unknown"]
    if conditions.get("version") != COMPARISON_VERSION:
        unknown = [*unknown, "current comparison evidence from the original archive"]
    return (
        {**protocol, **alignment},
        conditions["platform"],
        conditions["artifact"],
        unknown,
    )


def _describe(record):
    parts = []
    for key, value in record.items():
        if value is None:
            continue
        if isinstance(value, dict):
            value = ", ".join(
                f"{name}={item}"
                for name, item in value.items()
                if not isinstance(item, dict)
            )
        if (
            key in {"Task protocol identity", "Evaluator revision"}
            and isinstance(value, str)
            and len(value) > 16
        ):
            value = value[:16] + "…"
        if value != "":
            parts.append(f"{key.replace('_', ' ')} = {_safe(value)}")
    return " · ".join(parts)


def render_markdown(document, *, local_root=None, output_dir=None):
    document = summary_for_output(document)
    groups = {}
    for row in document["candidates"]:
        protocol, _, _, unknown = _comparison(row)
        condition_key = json_dumps_strict(
            protocol, sort_keys=True, separators=(",", ":")
        )
        for name, metric in row["metrics"].items():
            key = (
                row["benchmark"],
                row["framework"],
                row["backend"],
                name,
                _metric_unit(name, metric),
                str(metric.get("higher_is_better")),
                condition_key,
                tuple(unknown),
            )
            groups.setdefault(key, []).append(row)
    lines = [
        "# Result Summary",
        "",
        f"Generated: {_safe(document['generated_at'])}",
        "",
        "Only formal success + clean runs are included. All candidates retain full metric precision in JSON.",
        "The latest run is selected only when recorded comparison conditions, platform facts, and artifact identity agree.",
        "Platform and engine differences are shown in the run index. Model artifact references identify the recorded weights. Check revision, format, and precision when comparing variants.",
        "括号表示转换后的 artifact（非原始权重）；不同模型格式不直接视为公平比较。",
        "",
    ]
    references = []
    for key, rows in sorted(groups.items()):
        benchmark, framework, backend, name, unit, direction, protocol, unknown = key
        display_unit = "%" if name == "accuracy" and unit == "ratio" else unit
        lines += [
            f"## {_safe(benchmark)} / {_safe(framework)} / {_safe(backend)} / {_safe(name)}",
            "",
            f"Unit: {_safe(display_unit)}; source unit: {_safe(unit)}; higher_is_better: {_safe(direction)}.",
        ]
        description = _describe(json.loads(protocol))
        if description:
            lines += [description, ""]
        if unknown:
            lines += [
                "Comparison unverified. Missing evidence for "
                + _safe(", ".join(unknown))
                + ".",
                "",
            ]
        platforms = sorted({row["platform"] for row in rows})
        lines += [
            "| Original model | " + " | ".join(_safe(p) for p in platforms) + " |",
            "| --- | " + " | ".join("---" for _ in platforms) + " |",
        ]
        for model in sorted({row["original_model"] for row in rows}):
            artifact_variants = {
                json_dumps_strict(
                    [row["model_ref"], _comparison(row)[2]], sort_keys=True
                )
                for row in rows
                if row["original_model"] == model and _comparison(row)[2]
            }
            cells = []
            for platform in platforms:
                variants = {}
                for row in rows:
                    if row["original_model"] == model and row["platform"] == platform:
                        transformation = json_dumps_strict(
                            row["transformation"], sort_keys=True
                        )
                        _, platform_facts, artifact, _ = _comparison(row)
                        facts = json_dumps_strict(
                            [platform_facts, artifact], sort_keys=True
                        )
                        variant = (
                            row["model_ref"],
                            transformation,
                            row["is_derived"],
                            facts,
                            row["run_id"] if unknown else "",
                        )
                        variants.setdefault(variant, []).append(row)
                scores = []
                for candidates in (variants[key] for key in sorted(variants)):
                    ordered = sorted(
                        candidates,
                        key=lambda r: (
                            datetime.fromisoformat(
                                r["finished_at"].replace("Z", "+00:00")
                            ),
                            r["run_id"],
                        ),
                    )
                    selected = ordered[-1]
                    value = selected["metrics"][name]["value"]
                    shown = (
                        f"{value * 100:.4f}"
                        if name == "accuracy" and unit == "ratio"
                        else repr(value)
                    )
                    reference = len(references) + 1
                    references.append((reference, selected, ordered[:-1]))
                    label = f"[{shown}](#run-{reference})"
                    if selected["is_derived"]:
                        kind = _transformation_label(selected["transformation"])
                        label = f"（{_safe(kind)}：{label}）"
                    if len(artifact_variants) > 1:
                        artifact = _comparison(selected)[2]
                        settings = _describe(
                            {
                                key: artifact.get(key)
                                for key in (
                                    "Precision",
                                    "Quantization",
                                    "Declared model revision",
                                )
                            }
                        )
                        identity = _safe(selected["model_ref"]) + (
                            f" ({settings})" if settings else ""
                        )
                        label = f"{identity} {label}"
                    scores.append(label)
                cells.append("<br>".join(scores) or "—")
            lines.append("| " + _safe(model) + " | " + " | ".join(cells) + " |")
        lines.append("")
    if not groups:
        lines += ["No eligible formal results.", ""]
    lines += [
        "## Run index",
        "",
        "完整 artifact、来源路径、时间、被替代候选及排除原因见同名 JSON。",
        "",
    ]
    root = (
        Path(local_root).resolve()
        if local_root and document["source"]["kind"] == "local-results"
        else None
    )
    for index, selected, replaced in references:
        run_label = _safe(selected["run_id"])
        for origin in selected["origins"]:
            artifact = root / origin["run_path"] / "result.json" if root else None
            if (
                artifact
                and origin["source"] == str(root)
                and artifact.is_file()
                and root in artifact.resolve().parents
                and output_dir is not None
            ):
                link = quote(
                    os.path.relpath(artifact, Path(output_dir).expanduser().resolve()),
                    safe="/.",
                )
                run_label = f"[{run_label}]({link})"
                break
        superseded = (
            "; Superseded: " + ", ".join(_safe(r["run_id"]) for r in replaced)
            if replaced
            else ""
        )
        lines.append(f'- <a id="run-{index}"></a>#{index}: {run_label}{superseded}')
        _, platform_facts, artifact, _ = _comparison(selected)
        details = _describe(
            {
                "Model artifact": selected["model_ref"],
                **{
                    key: value if value is not None else "unknown"
                    for key, value in {**artifact, **platform_facts}.items()
                },
            }
        )
        lines.append("  " + details)
    lines += ["", f"Excluded: {len(document['excluded'])} runs (details in JSON).", ""]
    return "\n".join(lines) + "\n"


def write_summary(document, output_dir, *, local_root=None):
    """Reserve same-stem outputs exclusively under a cooperative directory lock."""
    document = summary_for_output(document)
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    rendered = render_markdown(document, local_root=local_root, output_dir=destination)
    serialized = json_dumps_strict(document, ensure_ascii=False, indent=2) + "\n"
    base = "Summary_" + now().strftime("%Y-%m-%d")
    descriptor = os.open(destination, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        for counter in range(1, 10000):
            stem = base if counter == 1 else f"{base}_{counter}"
            md, machine = destination / (stem + ".md"), destination / (stem + ".json")
            if md.exists() or machine.exists():
                continue
            # Exclusive opens also protect against non-cooperating writers.
            try:
                with machine.open("x", encoding="utf-8") as stream:
                    stream.write(serialized)
            except FileExistsError:
                continue
            try:
                with md.open("x", encoding="utf-8") as stream:
                    stream.write(rendered)
            except FileExistsError as exc:
                raise ValueError(
                    f"concurrent Markdown collision; valid JSON retained at {machine}"
                ) from exc
            return {"markdown": str(md), "json": str(machine)}
    finally:
        os.close(descriptor)  # closing releases the directory lock; no lock file.
    raise ValueError("unable to allocate a unique Summary filename")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Summarize local formal completed runs without modifying run products."
    )
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--output-dir", type=Path, help="default: <results-root>/Summary"
    )
    parser.add_argument(
        "--project-root", type=Path, help="catalog root for original-model identity"
    )
    args = parser.parse_args(argv)
    try:
        document = collect_results(args.results_root, project_root=args.project_root)
        paths = write_summary(
            document,
            args.output_dir or args.results_root / "Summary",
            local_root=args.results_root,
        )
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(
        json.dumps(
            {
                **paths,
                "candidates": len(document["candidates"]),
                "excluded": len(document["excluded"]),
            },
            ensure_ascii=False,
        )
    )
    return 0
