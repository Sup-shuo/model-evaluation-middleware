"""Serial image-caption inference and native COCO scoring in the evaluator environment."""

import base64
import io
import math
import sys
import zipfile
from contextlib import contextmanager, nullcontext
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from model_evaluation.sdk.coco_caption import (
    audit_predictions,
    read_manifest,
    request_tokens,
    segment_evidence,
)
from model_evaluation.sdk.http import request_json
from model_evaluation.sdk.jsonutil import dumps, loads


@contextmanager
def tokenizer_workspace(root):
    """The upstream PTB wrapper writes temporary captions beside its jar."""
    from pycocoevalcap.tokenizer import ptbtokenizer as ptb

    original = ptb.__file__
    name = ptb.STANFORD_CORENLP_3_4_1_JAR
    jar = (Path(original).parent / name).resolve(strict=True)
    with TemporaryDirectory(dir=root) as temp:
        # Some mounted output stores materialize symlinks as empty files.
        ptb.STANFORD_CORENLP_3_4_1_JAR = str(jar)
        ptb.__file__ = str(Path(temp) / "ptbtokenizer.py")
        try:
            yield
        finally:
            ptb.__file__ = original
            ptb.STANFORD_CORENLP_3_4_1_JAR = name


def score(rows, records):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    def tokenize(items):
        tokens = PTBTokenizer().tokenize(items)
        if tokens.keys() != items.keys() or any(
            len(tokens[key]) != len(items[key])
            or not all(s.strip() for s in tokens[key])
            for key in items
        ):
            raise ValueError("PTB tokenizer dropped captions")
        return tokens

    references = tokenize({r["image_id"]: r["references"] for r in rows})
    hypotheses = tokenize({r["image_id"]: [{"caption": r["caption"]}] for r in records})
    bleu = Bleu(4).compute_score(references, hypotheses, verbose=0)[0]
    return {
        "CIDEr": float(Cider().compute_score(references, hypotheses)[0]),
        "BLEU-4": float(bleu[3]),
        "ROUGE-L": float(Rouge().compute_score(references, hypotheses)[0]),
    }


def image_bytes(row, store, archive):
    from PIL import Image

    if archive:
        if archive.getinfo(row["location"]).file_size != row["image_bytes"]:
            raise ValueError("image archive size mismatch")
        raw = archive.read(row["location"])
    else:
        path = (store / row["location"]).resolve()
        if store not in path.parents or path.stat().st_size != row["image_bytes"]:
            raise ValueError("image path or size mismatch")
        raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != "JPEG" or (
            row.get("official_dimensions")
            and list(image.size) != row["official_dimensions"]
        ):
            raise ValueError("image format or dimensions mismatch")
        image.load()
    return raw


def predict(url, params, prompt, image):
    content = [
        {
            "type": "image_url",
            "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(image).decode()
            },
        },
        {"type": "text", "text": prompt},
    ]
    status, reply = request_json(
        url,
        method="POST",
        payload={**params, "messages": [{"role": "user", "content": content}]},
        timeout=1200,
    )
    if status != 200 or reply["model"] != params["model"]:
        raise ValueError("unexpected caption endpoint response")
    (choice,) = reply["choices"]
    return {
        "caption": choice["message"]["content"].strip(),
        "parameters": params,
        "prompt": content[1]["text"],
        "order": [item["type"] for item in content],
        "input_bytes": len(image),
        "usage": reply["usage"],
        "stop": choice["finish_reason"],
    }


def dependencies():
    from importlib import import_module
    from shutil import which

    if not which("java"):
        raise FileNotFoundError("COCO scoring requires Java")
    for package in (
        "PIL.Image",
        "pycocoevalcap.cider.cider",
        "pycocoevalcap.bleu.bleu",
        "pycocoevalcap.rouge.rouge",
    ):
        import_module(package)
    ptb = import_module("pycocoevalcap.tokenizer.ptbtokenizer")
    jar = (Path(ptb.__file__).parent / ptb.STANFORD_CORENLP_3_4_1_JAR).resolve(
        strict=True
    )
    with zipfile.ZipFile(jar) as archive:
        archive.getinfo("edu/stanford/nlp/process/PTBTokenizer.class")
    try:
        return version("pycocoevalcap")
    except PackageNotFoundError:
        return None


def preflight(path):
    try:
        facts = {"framework_version": dependencies()}
        if path:
            manifest = Path(path)
            data = read_manifest(manifest)
            store = (manifest.parent / data["image_store"]).resolve()
            with (
                zipfile.ZipFile(store) if data["image_store_is_zip"] else nullcontext()
            ) as archive:
                for row in (data["rows"][0], data["rows"][-1]):
                    image_bytes(row, store, archive)
            facts["images"] = len(data["rows"])
        print(dumps({"schema_version": "1.0", "status": "passed", "facts": facts}))
    except Exception as exc:
        print(
            dumps(
                {
                    "schema_version": "1.0",
                    "status": "failed",
                    "error": {
                        "code": "EVALUATOR_PREFLIGHT_FAILED",
                        "message": str(exc) or type(exc).__name__,
                    },
                }
            )
        )
        raise SystemExit(2) from exc


def _window(task, count):
    policy = task["protocol"].get("service_restart")
    segment = task.get("service_segment")
    if policy is None and segment is None:
        return 0, count
    if not policy or not segment:
        raise ValueError("missing caption segment or policy")
    start, stop = segment["start"], segment["stop"]
    size = policy["max_samples"]
    if (
        type(start) is not int
        or type(stop) is not int
        or not 0 <= start < count
        or start % size
        or stop != min(start + size, count)
    ):
        raise ValueError("unexpected caption segment boundaries")
    return start, stop


def _read_records(path):
    with path.open(encoding="utf-8") as stream:
        return [loads(line) for line in stream]


def run(root, url, model, task):
    scorer_version = dependencies()
    manifest = Path(task["manifest"])
    data = read_manifest(manifest)
    store = (manifest.parent / data["image_store"]).resolve()
    rows = data["rows"][: task["limit"]]
    params = dict(task["protocol"]["generation"], model=model)
    predictions = root / "captions.jsonl"
    root.mkdir(parents=True, exist_ok=True)
    start, stop = _window(task, len(rows))
    policy = task["protocol"].get("service_restart")
    path = root / f"segment-{start}.jsonl" if policy else predictions
    ceiling = policy.get("max_tokens") if policy else None
    spent = 0
    records = []
    with (
        (
            zipfile.ZipFile(store) if data["image_store_is_zip"] else nullcontext()
        ) as archive,
        path.open("x", encoding="utf-8") as f,
    ):
        for row in rows[start:stop]:
            if ceiling is not None and spent + task["context_length"] > ceiling:
                raise ValueError("Service token budget exhausted. Reduce max_samples.")
            image = image_bytes(row, store, archive)
            record = dict(
                predict(url, params, task["protocol"]["prompt"], image),
                image_id=row["image_id"],
            )
            audit_predictions([row], [record], params, protocol=task["protocol"])
            if policy:
                record["segment_start"] = start
                spent += request_tokens(record, task["context_length"])
            print(dumps(record, ensure_ascii=False), file=f, flush=True)
            records.append(record)
    if policy:
        if _read_records(path) != records:
            raise ValueError("caption segment replay failed")
        if stop < len(rows):
            return
        records = []
        for offset in range(0, len(rows), policy["max_samples"]):
            chunk = _read_records(root / f"segment-{offset}.jsonl")
            if len(chunk) != min(policy["max_samples"], len(rows) - offset):
                raise ValueError("incomplete caption segment")
            records.extend(chunk)
    gate = audit_predictions(rows, records, params, protocol=task["protocol"])
    segments = segment_evidence(records, task["protocol"], task.get("context_length"))
    if policy:
        with predictions.open("x", encoding="utf-8") as stream:
            for record in records:
                print(dumps(record, ensure_ascii=False), file=stream)
    replay = _read_records(predictions)
    with tokenizer_workspace(root):
        native = score(rows, records)
        rescored = score(rows, replay)
    if (
        replay != records
        or rescored != native
        or not all(math.isfinite(x) and x >= 0 for x in native.values())
    ):
        raise ValueError("caption score replay failed")
    report = {
        "native": native,
        "quality_gate": gate,
        **segments,
        "scorer_version": scorer_version,
        "protocol": task["protocol"],
        "model": model,
        "points_multiplier": 100,
    }
    (root / "scores.json").write_text(dumps(report), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--preflight":
        preflight(sys.argv[2])
    else:
        run(Path(sys.argv[1]), sys.argv[2], sys.argv[3], loads(sys.argv[4]))
