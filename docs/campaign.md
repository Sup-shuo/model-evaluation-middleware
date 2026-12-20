# Plan evaluations across platforms

From a source checkout, use [plan_campaign.py](../scripts/plan_campaign.py)
to freeze a batch of [ordinary MatrixPlans](matrix-execution.md). The script
runs the planning adapters on the current machine. It never starts an inference
service, acquires a device lease, submits a job or contacts a remote worker.

Try the CPU example from the repository root. Choose a fresh output directory.

```bash
python scripts/plan_campaign.py examples/campaign.yaml \
  --target mock --smoke --check-inputs -o plans/mock-smoke
```

## Configure targets

Each target pairs a System with an Evaluation. Reuse one Evaluation across
machines to keep the model selection, benchmarks and evaluator parameters
consistent. Each System owns its hardware, environment and backend profiles.
The same profile names can resolve to different implementations, so check the
frozen plans before comparing results.

```yaml
schema_version: "1.0"
targets:
  nvidia:
    system: ../config/systems/nvidia.yaml
    evaluation: ../config/evaluations/full_bbh.yaml
  metax:
    system: ../config/systems/metax.yaml
    evaluation: ../config/evaluations/full_bbh.yaml
```

Target names use lowercase letters, digits, underscores and hyphens, start with
a letter or digit, and have at most 64 characters. Config file paths are
relative to the campaign file. The usual model catalog lookup still starts
from the Evaluation file. Relative cache and results paths use the project
root, which defaults to the working directory unless `MODEL_EVAL_PROJECT_ROOT`
is set.

## Plan on the intended worker

Adapt the template paths in the [example](../examples/campaign.yaml) first.
Managed planning needs the actual model directory, device tools and runtime on
the machine doing the planning. On separate machines, run the same campaign
with `--target nvidia` on the NVIDIA worker and `--target metax` on the MetaX
worker. Use different output directories for each invocation. Repeat
`--target` to select multiple targets accessible from the same machine.
Omitting it selects every target, including any mock entries.

```bash
python scripts/plan_campaign.py examples/campaign.yaml \
  --target nvidia --smoke --check-inputs -o plans/nvidia-smoke
```

- `--smoke` requests one sample per task. Generate a separate plan after
  reviewing the smoke run. Omitting the flag preserves Evaluation limits.
- `--check-inputs` uses the same per-child checks as `eval-manager plan
  --check-inputs`. Some backends defer checks until the service is ready.
- A missing input, incompatible plan or duplicate child plan across targets
  fails the selected batch before publication. The error names the target and
  its input files. A new invocation can select only the unaffected targets.
- The script refuses to reuse an output directory. Treat `manifest.json` as
  the completion marker. It lists each target's plan path, System name, matrix
  ID, run count and count of children awaiting runtime compatibility checks.
  Keep these files private because frozen plans contain local deployment paths.

Inspect `plans/<target>.json` inside the output directory. The existing
`eval-manager run-plan` and `eval-manager matrix-export` commands accept each
file directly. Execution and result acceptance are separate steps.

## Check a second worker against a saved plan

Pass `--reference-plan plans/first/plans/first.json` to compare each selected
target with a verified MatrixPlan from the first worker. Use a reference that
contains the same model and benchmark pairs, in any order. For example, compare
a smoke plan with another smoke plan before scheduling full runs.

The check compares model sources, declared parent weights and transformations,
architectures, provenance policies, remote code settings, formats, quantization,
context lengths, tokenizers and templates, benchmark protocols and metrics,
declared dataset revisions, bindings, evaluator protocols, execution limits,
and the selected dataset, evaluator and backend adapters. It checks management
mode, endpoint model IDs, declared capabilities and context lengths, and
whether a separate tokenizer or tokenization service is configured. Worker
URLs and local tokenizer paths may differ. Verify actual tokenizer identity
separately when using an override. Changing the inference engine or a
parameter such as seed, precision or generation options fails the check. For a
deliberate cross-engine experiment, plan the targets without a shared reference.
A mismatch identifies the affected fields and prevents publication of the
batch. Identical declarations can still lack evidence. Check the actual
requests, model versions, data snapshots and quality gates after execution.

### Declare machine-specific parameters

The reference check compares all top-level dataset, evaluator and backend
parameters by default. The current worker's registered adapter can mark its
own installation or resource settings as local in the manifest. The
`root_parameter` field already identifies an installation path. For example,
a dataset adapter with a machine-specific mount can declare the following
inside its manifest.

```json
{
  "user_config": {
    "schema_version": "1.0",
    "parameters_schema": "user_parameters.schema.json",
    "worker_local_parameters": ["mount"]
  }
}
```

Only `mount` is exempt in that example. A parameter named `root` still has to
match unless the adapter identifies it as local. The built-in `local_files`
adapter exempts its directory root while comparing the file list and integrity
policy. Use this exemption only for fields that cannot change the experiment.
All parameter values remain in the frozen plans.
