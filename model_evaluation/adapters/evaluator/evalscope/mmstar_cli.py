"""Run EvalScope 1.10.0 with a scoped MMStar prompt and request audit."""

import importlib
import json
import sys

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
    generation = json.loads(sys.argv[sys.argv.index("--generation-config") + 1])
    expected = (
        generation.get("extra_body", {})
        .get("chat_template_kwargs", {})
        .get("enable_thinking")
    )
    workers = int(sys.argv[sys.argv.index("--eval-batch-size") + 1])
    with trace_requests(expected, expected_generation, max_inflight=workers):
        status = run_cmd()
    raise SystemExit(status)
