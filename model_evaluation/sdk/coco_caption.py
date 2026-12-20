"""Shared, dependency-free checks for the Karpathy test split and its outputs."""

from pathlib import Path
from statistics import median

from model_evaluation.sdk.jsonutil import loads
from model_evaluation.sdk.repetition import repeated_tail

METRICS = ("CIDEr", "BLEU-4", "ROUGE-L")
SHORT_PROMPT = (
    "Write one short English sentence of 10 to 15 words describing the main action "
    "and objects in this image. Output only the sentence."
)


def caption_lengths(records):
    """Report compliance without truncating, dropping or rescoring captions."""
    lengths = [len(record["caption"].split()) for record in records]
    return {
        "samples": len(lengths),
        "median_words": median(lengths),
        "in_range": sum(10 <= size <= 15 for size in lengths),
    }


def request_tokens(record, context_length):
    usage = record["usage"]
    count = usage["prompt_tokens"] + usage["completion_tokens"]
    reported = usage.get("total_tokens", count)
    if type(reported) is not int or reported != count:
        raise ValueError("inconsistent caption token usage")
    if count > context_length:
        raise ValueError("caption request exceeds context length")
    return count


def segment_evidence(records, protocol, context_length):
    """Rebuild the ordered service boundaries from archived request evidence."""
    policy = protocol.get("service_restart")
    if not policy:
        return {}
    size = policy["max_samples"]
    ceiling = policy.get("max_tokens")
    segments = []
    for start in range(0, len(records), size):
        stop = min(start + size, len(records))
        spent = 0
        for record in records[start:stop]:
            if (
                type(record.get("segment_start")) is not int
                or record["segment_start"] != start
            ):
                raise ValueError("caption service segment mismatch")
            if ceiling is not None and spent + context_length > ceiling:
                raise ValueError("caption service token budget exhausted")
            spent += request_tokens(record, context_length)
        segments.append({"start": start, "stop": stop, "total_tokens": spent})
    return {"service_segments": segments}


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


def audit_predictions(rows, records, params, *, protocol=None):
    if not rows or len(rows) != len(records):
        raise ValueError("caption count disagrees with selected split")
    repeats = limits = 0
    captions = set()
    for row, record in zip(rows, records):
        if protocol is not None:
            short = protocol.get("caption_mode") == "short"
            if short and protocol["prompt"] != SHORT_PROMPT:
                raise ValueError("unexpected short caption prompt")
            # Legacy native runs did not store the text or message order.
            if (
                short
                or "service_restart" in protocol
                or "prompt" in record
                or "order" in record
            ):
                if record.get("prompt") != protocol["prompt"] or record.get(
                    "order"
                ) != ["image_url", "text"]:
                    raise ValueError("caption request disagrees with protocol")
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
