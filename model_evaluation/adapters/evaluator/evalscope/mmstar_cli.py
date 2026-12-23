"""Run EvalScope 1.10.0 with a scoped MMStar prompt and request audit."""

import importlib
import json
import sys
from pathlib import Path

VERSION = "1.10.0"
NATIVE_PROMPT = """Answer the following multiple choice question.
The last line of your response should be of the following format:
'ANSWER: [LETTER]' (without quotes)
where [LETTER] is one of A,B,C,D. Think step by step before answering.

{question}"""
DIRECT_PROMPT = (
    "{question}\nRespond directly, without explaining. Output exactly one line: "
    "ANSWER: A (or B, C, D as appropriate)."
)


def readonly_mmstar(directory):
    """Validate an immutable EvalScope save_to_disk snapshot before loading it."""
    root = Path(directory)
    snapshots = list((root / "datasets").glob("evalscope_MMStar-*"))
    if len(snapshots) != 1:
        raise ValueError(
            "expected one MMStar snapshot in readonly_dataset_dir/datasets"
        )
    snapshot = snapshots[0]
    state = snapshot / "state.json"
    for path in (
        root,
        root / "datasets",
        snapshot,
        state,
        snapshot / "dataset_info.json",
    ):
        if path.is_symlink() or path.stat().st_mode & 0o222:
            raise ValueError(f"expected read-only MMStar data: {path}")
    metadata = json.loads(state.read_text(encoding="utf-8"))
    if metadata.get("_split") != "val":
        raise ValueError("expected the MMStar validation split")
    shards = metadata["_data_files"]
    if not shards:
        raise ValueError("empty MMStar snapshot")
    for item in shards:
        shard = snapshot / item["filename"]
        if (
            shard.parent != snapshot
            or shard.suffix != ".arrow"
            or not shard.is_file()
            or shard.is_symlink()
            or shard.stat().st_mode & 0o222
        ):
            raise ValueError(f"invalid read-only MMStar shard: {shard}")
    return snapshot


def reject_download(*args, **kwargs):
    raise RuntimeError("MMStar snapshot cache miss, download disabled")


def native_runtime(version):
    if version != VERSION:
        raise RuntimeError(
            f"MMStar requires EvalScope {VERSION}, got {version or 'unknown'}"
        )
    from evalscope.cli.cli import run_cmd

    adapter = importlib.import_module("evalscope.benchmarks.mm_star.mm_star_adapter")
    if adapter.MULT_CHOICE_PROMPT != NATIVE_PROMPT:
        raise RuntimeError("unexpected EvalScope MMStar native prompt")
    return adapter, run_cmd


if __name__ == "__main__":
    from importlib.metadata import version

    from request_audit import trace_requests

    native = sys.argv[1:2] == ["--native-prompt"]
    if native:
        del sys.argv[1]
    expected_generation = None
    if sys.argv[1:2] == ["--expected-generation"]:
        expected_generation = json.loads(sys.argv[2])
        del sys.argv[1:3]
    ramp = sys.argv[1:2] == ["--ramp-concurrency"]
    if ramp:
        del sys.argv[1]
    adapter, run_cmd = native_runtime(version("evalscope"))
    if sys.argv[1:2] != ["eval"] or sys.argv.count("--datasets") != 1:
        raise SystemExit("MMStar wrapper requires an MMStar eval invocation")
    dataset = sys.argv.index("--datasets")
    if sys.argv[dataset + 1 : dataset + 2] != ["mm_star"] or (
        len(sys.argv) > dataset + 2 and not sys.argv[dataset + 2].startswith("--")
    ):
        raise SystemExit("MMStar wrapper accepts only the mm_star dataset")
    if not native:
        adapter.MULT_CHOICE_PROMPT = DIRECT_PROMPT
    if "--dataset-dir" in sys.argv:
        from evalscope.api.dataset.loader import DatasetHub

        readonly_mmstar(sys.argv[sys.argv.index("--dataset-dir") + 1])
        # EvalScope 1.10 would download and save a new snapshot on a key miss.
        # Scope this guard to the dedicated MMStar subprocess.
        DatasetHub.load = reject_download
    generation = json.loads(sys.argv[sys.argv.index("--generation-config") + 1])
    expected = (
        generation.get("extra_body", {})
        .get("chat_template_kwargs", {})
        .get("enable_thinking")
    )
    workers = int(sys.argv[sys.argv.index("--eval-batch-size") + 1])
    with trace_requests(expected, expected_generation, max_inflight=workers, ramp=ramp):
        status = run_cmd()
    raise SystemExit(status)
