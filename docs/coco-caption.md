# COCO Caption on the Karpathy test split

The `coco_karpathy_test` benchmark uses the existing `local_files` provider,
the `coco_caption` binding and evaluator, and a managed, unauthenticated
OpenAI Chat Completions service. The backend owns service startup and cleanup.
Use an image-capable model that accepts an image followed by a text prompt.

## Install and configure

Provide Pillow, pycocoevalcap with its Stanford PTB tokenizer jar, and Java
in the evaluator environment. Pin their versions for comparisons. For a
source installation, the optional evaluator parameters `scorer_root` and
`java_home` take absolute directories containing the trusted package and
the JRE respectively. A source tree without package metadata reports an
unknown scorer version.

Merge the following entries into a System that already defines a vLLM
backend and a Python environment named `caption-python`.

```yaml
datasets:
  coco_karpathy_test:
    root: data/coco_karpathy_test
profiles:
  evaluator:
    caption:
      type: coco_caption
      environment: caption-python
```

The dataset root is resolved against the project root. An absolute root
can point to existing read-only storage. Add `snapshot_revision` beside
`root` only when the dataset version is known. This is a declaration.
The loader checks structure and image identity without hashing media.

The root contains `manifest.json` with these fields.

| Field | Meaning |
|---|---|
| `dataset` | `MS COCO 2014 Karpathy test` |
| `image_store` | Image directory or ZIP path, absolute or relative to the manifest |
| `image_store_is_zip` | Boolean |
| `rows` | Ordered list of 5000 unique images and 25010 total reference captions |

Each row carries an integer `image_id`, the matching COCO val2014
`file_name`, relative `location` inside the store, `image_bytes`, optional
`official_dimensions` as width and height, and a nonempty `references`
array of objects with a `caption` string. The prepared manifest determines
the selection and order. Keep the original split and references fixed.

## Choose a caption mode

The default `native` mode uses the benchmark prompt, which is
`Describe this image.` in the supplied preset. To request a short caption,
set the evaluator parameters in the Evaluation file.

```yaml
evaluator:
  profile: caption
  parameters:
    caption_mode: short
```

The short prompt is “Write one short English sentence of 10 to 15 words
describing the main action and objects in this image. Output only the sentence.”
Both modes use the same chat template, image-first order, sampling settings,
output budget and reference captions. The evaluator scores each complete
response, including responses outside the requested length range. It records
the actual prompt and message order in each sample.

The canonical result includes `metadata.caption_mode` and
`metadata.caption_lengths`. The latter reports `samples`, `median_words` and
`in_range` (the count with 10 through 15 whitespace-separated words).
Word counts are diagnostic. The two modes have distinct protocol fingerprints.
Run each mode separately and compare platforms within the same mode.

## Restart a managed service between segments

By default one backend serves the whole run. To bound the lifetime of a
managed backend, set `service_restart` for either caption mode.

```yaml
evaluator:
  profile: caption
  parameters:
    caption_mode: short
    service_restart:
      max_samples: 1800
      max_tokens: 3000000
```

The full split now uses three service instances for 1800, 1800 and 1400
images in manifest order. A smoke run fitting in one segment starts only
one instance. The executor retains the device and port leases, checks
cleanup before restarting, then checks service readiness and input identity
again. It records intermediate stops in `logs/service_restarts.jsonl`.
The final stop appears in the normal run cleanup report.

`max_samples` is required and ranges from 1 through 5000. The optional
`max_tokens` bounds cumulative prompt and completion tokens per instance.
It leaves the per-response generation limit unchanged. Before each request,
the remaining budget must fit one full service context. If it cannot, the
run stops. Reduce `max_samples` for the next run. A failed run retains its
diagnostics. A fresh run starts at the first selected image.

Only the last segment assembles the ordered predictions. The evaluator
checks coverage and request evidence, applies the quality gate to the
whole selection and scores it twice. The result's `metadata.service_segments`
records each zero-based, half-open range and its token total. The restart
policy participates in the protocol fingerprint and comparison checks.
Keep the policy fixed within a comparison.

## Plan and verify

An Evaluation can use an inline model or a model catalog entry. Replace the
example release with the model registered in your deployment.

```yaml
schema_version: "1.3"
models:
  - id: captioner
    source: {type: hf, ref: example/captioner}
    capabilities:
      source: declared
      tasks: {image_captioning: supported}
      modalities: [image, text]
      output_types: [free_text]
      recommended_benchmarks: [coco_karpathy_test]
benchmarks: [coco_karpathy_test]
backend: {profile: vllm}
evaluator: {profile: caption}
offline: true
```

Run the usual [plan and smoke workflow](matrix-execution.md) or use a
[campaign](campaign.md). A smoke run uses one image and exercises the native
scorer. Its CIDEr value has no comparative meaning. A full run uses the complete
split. Before inference the evaluator checks Java availability, scorer
imports, the tokenizer jar, and decoding of the first and last image.

The [benchmark preset](../model_evaluation/presets/benchmarks/coco_karpathy_test.yaml)
fixes the native prompt, sampling and token budget. The runner sends one request at
a time and stores a caption, image identifier, input byte count, generation
parameters, token usage and stop reason for each image. It reopens the JSONL
and scores again. The raw result retains native CIDEr, BLEU-4 and ROUGE-L.
The canonical metrics are each multiplied by 100 and labeled as points.
At most 1% of rows may stop at the length limit and at most 1% may have
a repeated suffix. At least nine distinct captions are required on the
full split. Failed quality gates exclude a run from the formal summary.
This task has no multiple-choice parser or automatic relative-error threshold.
