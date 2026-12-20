"""Shared, dependency-free checks for the Karpathy test split and its outputs."""

from pathlib import Path

from model_evaluation.sdk.jsonutil import loads
from model_evaluation.sdk.repetition import repeated_tail

METRICS = ("CIDEr", "BLEU-4", "ROUGE-L")


def read_manifest(path):
    manifest = loads(Path(path).read_text(encoding="utf-8"))
    rows = manifest["rows"]
    if (
        manifest["dataset"] != "MS COCO 2014 Karpathy test"
        or len(rows) != 5000
        or len({r["image_id"] for r in rows}) != len(rows)
        or sum(len(r["references"]) for r in rows) != 25010
        or type(manifest["image_store_is_zip"]) is not bool
        or not manifest["image_store"]
    ):
        raise ValueError(
            "expected COCO Karpathy test with 5000 distinct images and 25010 references"
        )
    for row in rows:
        image_id = row["image_id"]
        location = Path(row["location"])
        if (
            type(image_id) is not int
            or image_id < 1
            or row["file_name"] != f"COCO_val2014_{image_id:012d}.jpg"
            or location.name != row["file_name"]
            or location.is_absolute()
            or ".." in location.parts
            or type(row["image_bytes"]) is not int
            or row["image_bytes"] <= 0
            or not row["references"]
            or any(
                not r["caption"].strip() or r.get("image_id", image_id) != image_id
                for r in row["references"]
            )
        ):
            raise ValueError(f"invalid image or references for {image_id}")
    return manifest


def audit_predictions(rows, records, params):
    if not rows or len(rows) != len(records):
        raise ValueError("caption count disagrees with selected split")
    repeats = limits = 0
    captions = set()
    for row, record in zip(rows, records):
        caption = record["caption"]
        usage = record["usage"]
        tokens = usage["completion_tokens"]
        if (
            row["image_id"] != record["image_id"]
            or row["image_bytes"] != record["input_bytes"]
            or record["parameters"] != params
            or not caption.strip()
            or "<think>" in caption
            or record["stop"] not in ("stop", "length")
            or type(tokens) is not int
            or not 0 < tokens <= params["max_tokens"]
            or type(usage["prompt_tokens"]) is not int
            or usage["prompt_tokens"] < 1
        ):
            raise ValueError(f"invalid caption evidence for {row['image_id']}")
        repeats += repeated_tail(caption)
        limits += record["stop"] == "length"
        captions.add(caption)
    return {
        "passed": max(repeats, limits) * 100 <= len(rows)
        and len(captions) >= min(len(rows), 9),
        "repeated_tail": repeats,
        "length_stops": limits,
        "distinct": len(captions),
        "samples": len(rows),
    }
