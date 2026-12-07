"""Merge portable Summary JSON files without consulting any run directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from model_evaluation.core.serialization import json_loads_strict
from model_evaluation.summary import make_document, write_summary
from model_evaluation.summary_schema import summary_for_output, validate_summary


def read_summary(path):
    value = json_loads_strict(Path(path).read_text(encoding="utf-8"))
    return validate_summary(value)


def merge_documents(documents, *, inputs):
    """Reject inconsistent repeated run identities; preserve every valid candidate."""
    candidates, excluded = [], []
    for supplied in documents:
        document = summary_for_output(supplied)
        candidates.extend(document["candidates"])
        for row in document["excluded"]:
            if row not in excluded:
                excluded.append(row)
    if len(documents) < 2:
        raise ValueError("merge requires at least two Summary JSON documents")
    return make_document(
        candidates, kind="merged-summaries", inputs=inputs, excluded=excluded
    )


def merge_summaries(paths):
    supplied = [Path(path) for path in paths]
    if len(supplied) < 2:
        raise ValueError("merge requires two or more Summary JSON files")
    return merge_documents(
        [read_summary(path) for path in supplied],
        inputs=[str(path.resolve()) for path in supplied],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Merge two or more portable Summary JSON files; no remote/run access."
    )
    parser.add_argument("summaries", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, default=Path("results/Summary"))
    args = parser.parse_args(argv)
    if len(args.summaries) < 2:
        parser.error("provide at least two Summary JSON files")
    try:
        document = merge_summaries(args.summaries)
        # No local_root: transported source paths are provenance text, never links.
        paths = write_summary(document, args.output_dir)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(
        json.dumps(
            {**paths, "candidates": len(document["candidates"])}, ensure_ascii=False
        )
    )
    return 0
