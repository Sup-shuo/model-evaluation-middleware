# Model capabilities and evaluation purpose

Use task matching to check a model against the requested benchmark during
[planning](matrix-execution.md). The planner records the decision for every
model and benchmark pair, so a mixed matrix can explain which pairs need work.

## Declare model capabilities

For example, add this field to a model catalog entry or an inline model in
an Evaluation file.

```yaml
capabilities:
  source: reviewed
  tasks:
    multiple_choice_vqa: supported
    image_captioning: unknown
  modalities: [image, text]
  output_types: [choice, free_text]
  recommended_benchmarks: [mmstar]
```

Use `declared`, `reviewed` or `probed` to describe how the evidence was obtained.
Recommendations are hints. The planner keeps the requested benchmark unchanged.

The [MMStar preset](../model_evaluation/presets/benchmarks/mmstar.yaml)
declares its requirements independently of its dataset and scoring protocol.

```yaml
task_requirements:
  task: multiple_choice_vqa
  modalities: [image, text]
  output_type: choice
```

The planner checks the task and every required input modality and output type.
An omitted capability yields `unknown`. An explicit list is exhaustive, so
`modalities: [text]` rules out image input. An explicit conflict takes
precedence over unknowns.

Inspect the child plan's `resolved.task_match` and
`compatibility.diagnostics` before dispatch.

| Task match | Action |
| --- | --- |
| `supported` | Continue with platform, backend and evaluator checks. |
| `unsupported` | Fix the pairing before execution, including smoke runs. |
| `unknown` | Review a small probe and update the catalog before a formal run. |

A full run with unknown capabilities is blocked when the model declares
`capabilities` or the evaluation declares a protocol. Legacy configurations
that declare neither receive a warning. Smoke, sample-limited and diagnostic
runs can probe an unknown pairing. The planner skips task matching when a
benchmark has no `task_requirements`.

## Separate diagnostics from formal scores

Add a top-level protocol to the Evaluation file. Choose a stable identifier
and increment its version when changing the experimental protocol.

```yaml
protocol:
  id: vision-choice
  version: 1
  purpose: formal
```

To isolate an experiment, reference the source run and describe the change.

```yaml
protocol:
  id: vision-choice
  version: 1
  purpose: diagnostic
  parent_run: original-run
  variation: reduced output budget for a repetition probe
```

Set the actual output budget and other generation parameters in the evaluator
configuration. The variation text documents the experiment. It does not set
parameters or load the parent archive.

The frozen [run configuration](result-product.md) stores the protocol under
`evaluator.protocol`. A diagnostic carries `run_mode: diagnostic` even with
`--smoke`, which still limits the sample count. Formal summaries exclude
diagnostics and results that failed a configured quality gate. Inspect the
original result directory to review those runs.
