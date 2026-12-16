"""Check evidence referenced by a published EvalScope MMStar run."""

from functools import lru_cache

from model_evaluation import package_root
from model_evaluation.core.config.documents import load_yaml_document
from model_evaluation.core.errors import ResultProductError
from model_evaluation.sdk.jsonutil import loads

from .completeness import validate_completeness
from .impl import _report_rows, _row_id
from .mmstar_scores import is_native_mmstar_row
from .predictions import sample_rows


@lru_cache(maxsize=1)
def _full_policy():
    preset = load_yaml_document(
        package_root() / "presets" / "benchmarks" / "mmstar.yaml"
    )
    return preset["protocol"]["evalscope_result_validation"]


def full_subset_counts():
    return dict(_full_policy()["subset_counts"])


def published_evidence(run):
    """Identify the published JSONL files by row structure rather than filename."""
    raw = []
    files = {"predictions": [], "reviews": []}
    seen = set()
    for artifact in run.artifacts():
        path = artifact.path
        if artifact.kind == "raw":
            raw.append(path)
            continue
        if path in seen:
            raise ResultProductError(
                f"duplicate published sample artifact: {path.name}"
            )
        seen.add(path)
        if path.suffix != ".jsonl":
            raise ResultProductError(
                f"expected a published JSONL sample artifact: {path.name}"
            )
        rows = sample_rows((path,), "sample")
        try:
            first = next(rows, (None, None, {}))[2]
        finally:
            rows.close()
        prediction, review = "model_output" in first, "sample_score" in first
        if prediction == review:
            raise ResultProductError(
                f"cannot identify published prediction/review artifact: {path.name}"
            )
        files["predictions" if prediction else "reviews"].append(path)
    if len(raw) != 1 or not all(files.values()):
        raise ResultProductError(
            "missing published raw report or paired sample artifacts (predictions and reviews)"
        )
    return raw[0], files


def validate_full_run(run):
    """Verify formal MMStar coverage from the run's published artifacts."""
    policy = _full_policy()
    counts = full_subset_counts()
    raw, files = published_evidence(run)
    rows, details = _report_rows(loads(raw.read_text(encoding="utf-8")))
    if rows is details:  # Legacy flat reports list the aggregate and subsets together.
        rows = [
            row for row in details if not (row.get("subset_name") or row.get("subset"))
        ]
        details = [
            row for row in details if row.get("subset_name") or row.get("subset")
        ]
    if len(rows) != 1 or not all(
        is_native_mmstar_row(row) for row in (*rows, *details)
    ):
        raise ResultProductError(
            "MMStar raw report must identify the mm_star dataset and mean_acc metric in its aggregate and subsets"
        )
    tasks = run.metrics.tasks()
    expected = {}
    subsets = set()
    for index, detail in enumerate(details, 1):
        subset = detail.get("subset_name") or detail.get("subset")
        identity = _row_id(detail, index)
        if not isinstance(subset, str) or subset not in counts or subset in subsets:
            raise ResultProductError(
                f"unexpected or duplicate MMStar raw report subset: {subset!r}"
            )
        subsets.add(subset)
        expected[identity] = counts[subset]
    if len(expected) != len(counts) or tasks.keys() != expected.keys():
        raise ResultProductError(
            "MMStar published tasks must match the six official raw report subsets"
        )
    for identity, count in expected.items():
        if tasks[identity].get("sample_count", {}).get("effective") != count:
            raise ResultProductError(
                f"MMStar published task requires {count} effective samples: {identity}"
            )
    validate_completeness(
        run.root,
        {"metadata": {"evalscope_result_validation": policy}},
        rows,
        details,
        sample_files=files,
    )
    return {"subset_counts": counts, "prediction_review_identities_match": True}
