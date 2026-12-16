# Inference Backends

A Backend Adapter describes service requirements, preflight checks, startup or
attachment, readiness, capabilities, and a runtime snapshot. It delegates model
execution to an upstream engine or an official model-family API and does not
change model algorithms.

| Backend | Upstream | Default mode | Repository validation |
|---|---|---|---|
| vLLM | [vllm-project/vllm](https://github.com/vllm-project/vllm) | Managed | Real E2E on NVIDIA, MLU, MetaX, Moore Threads S5000, and Ascend 910B stacks listed in the compatibility matrix |
| Transformers | [huggingface/transformers](https://github.com/huggingface/transformers) | Managed | Contract + loopback protocol smoke |
| InstructBLIP | [huggingface/transformers](https://github.com/huggingface/transformers) | Managed | Native checkpoint and MMStar request contract |
| TinyLLaVA family | Checkpoint-embedded official `model.chat` code | Managed | Contract + loopback protocol smoke |
| Generic OpenAI-compatible service | External service | External | Contract-tested |
| Ollama | [ollama/ollama](https://github.com/ollama/ollama) | Managed | Contract-tested |
| llama.cpp | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | Managed | Contract-tested |
| Reference Backend | Included mock implementation | Managed | CPU Mock E2E |
| … | External Adapter | Managed/attached/external | Deployment-specific |

Vendor vLLM implementations follow the same Backend contract. Relevant
upstreams include [Cambricon vllm-mlu](https://github.com/Cambricon/vllm-mlu),
[MetaX vLLM](https://github.com/MetaX-MACA/vLLM-metax),
[Moore Threads vLLM-MUSA](https://github.com/MooreThreads/vllm-musa), and
[vLLM-Ascend](https://github.com/vllm-project/vllm-ascend).
Choose the platform-compatible engine/environment in System; all use the
existing `vllm` Backend Adapter. See the [S5000/910B configuration examples](../../examples/hardware/README.md).

## Management modes

- `managed`: Core owns the Backend process lifecycle for the run.
- `attached`: the service already exists in the current deployment.
- `external`: another system owns the remote service.

External and attached services do not require a fake local Device/Runtime. The
Backend still reports a Service Descriptor containing endpoints, model
identity, ownership, limits, authentication references, and capabilities.

## Managed vLLM example

```yaml
profiles:
  environment:
    vllm-env:
      type: current

  backend:
    vllm:
      type: vllm
      executable: /usr/local/bin/vllm
      environment: vllm-env
      compatibility:
        runtime_families: [cuda]
      parameters:
        port: 8091
        gpu_memory_utilization: 0.8
        max_num_seqs: 8
        num_concurrent: 8
```

Machine capacity and service settings belong to System. Stable checkpoint
loading requirements such as `dtype`, `max_model_len`, or
`trust_remote_code` belong under the selected namespace in Model.

Managed vLLM supports `tensor_parallel_size` (TP) and `data_parallel_size`
(DP, default 1). With DP enabled, set TP explicitly and assign at least
`TP × DP` devices to that model. The Adapter checks the device requirement and
passes the sizes to `vllm serve`; set DP through `data_parallel_size`, not
`extra_args`. Use a vLLM build that supports DP on the selected Runtime.
See [per-model device counts and parallelism](../configuration/evaluation.md#device-pool-and-per-model-count).

For image inputs, check the largest image alongside the prompt and generation
budget. `max_model_len` bounds the total sequence length. Some vLLM builds
also use the scheduler's per-step token budget to size the image encoder
cache. For example, if a single image requires 6,868 tokens and the encoder
cache holds 5,776, set `backends.vllm.max_num_batched_tokens: 8192` for that
model and check the cache size in the startup log. Use
`models[].overrides.backend.max_num_batched_tokens` for a dataset-specific
value. The preflight checks the resolved scheduler budget and the service
receives the same value. Omit this option to use the installed engine's
default. Existing `extra_args` entries for this option remain supported.
Declare the budget only once.

For a native Mistral checkpoint, set `backends.vllm.checkpoint_format: mistral`
in its Model catalog entry. For an Evaluation-specific override, set
`models[].overrides.backend.checkpoint_format: mistral` on that model. This
route expects `params.json`, a Tekken tokenizer, and a single
`consolidated.safetensors` file. Image-text checkpoints must also include
their native vision and projector inputs. The adapter selects the Mistral
config, tokenizer, and loader in both `doctor` and `vllm serve`.

Leave `checkpoint_format` unset for ordinary Hugging Face checkpoints.
For a prequantized BitsAndBytes model, set
`backends.vllm.load_format: bitsandbytes` in Model. This requires
`quantization_config.quant_method` to identify a BitsAndBytes checkpoint.
The other explicit options are `safetensors` and `pt` (files ending in `.pt`).
An existing `extra_args: ["--load-format", "bitsandbytes"]` also works, but
an Evaluation override replaces the entire list. Prefer the dedicated
field and use only one form. The probe fails
if the installed engine cannot accept it. The Mistral route selects its own
loader. Random dummy weights are unsuitable for checkpoint evaluation.

For an NVIDIA ModelOpt NVFP4 checkpoint, keep the catalog's
`quantization: modelopt` declaration. vLLM can select its
`modelopt_fp4` loader when checkpoint metadata declares
`quant_method: modelopt` and `quant_algo: NVFP4`. A different algorithm
or a missing algorithm fails this loader check. Actual execution still
requires compatible kernels on the selected device.

The managed endpoint reserves devices using tensor and data parallelism.
It rejects pipeline-size overrides and requires tokenizer initialization for
text and image requests. Input checks reject a context larger than the
unscaled language model limit. The installed engine resolves extended contexts.

The checkpoint check validates files without loading weights. The selected
vLLM runtime and device still need to support the model's quantization and
kernels.

## Python-native model execution

Use `vllm` when the installed engine supports the checkpoint. Use
`transformers` for a standard text `AutoModelForCausalLM` checkpoint that must
run directly in Python. Use a model-family Backend such as `tinyllava` or `instructblip_native` when
the official inference API has family-specific inputs or outputs.

The Python-native Backends reuse one internal Native Backend service. It
provides health and model discovery, OpenAI-compatible Completions/Chat where
the Driver truthfully supports them, optional tokenize/detokenize endpoints,
bounded request size and concurrency, and normal managed-process cleanup. YAML
selects a named Adapter; it cannot name an arbitrary Python module or function.

Register a dedicated inference environment in System:

```yaml
profiles:
  environment:
    transformers-env:
      type: conda
      profile: transformers-runtime

  backend:
    transformers-native:
      type: transformers
      environment: transformers-env
      parameters:
        port: 8091
        device: auto
        dtype: bfloat16
        allow_cpu_offload: false

    tinyllava-native:
      type: tinyllava
      environment: transformers-env
      parameters:
        port: 8092
        device: auto
        dtype: float16
        allow_cpu_offload: false
```

Then put stable loading values in the matching Model namespace:

```yaml
backends:
  transformers:
    max_model_len: 4096
    trust_remote_code: false
  tinyllava:
    max_model_len: 4096
    trust_remote_code: true
```

The generic Transformers Driver is text-only. TinyLLaVA accepts at most one
system message plus one user turn containing text and exactly one `image_url`
part. Its modern checkpoint must embed `AutoModelForCausalLM` in `auto_map`;
legacy TinyLLaVA material is rejected before weight loading. Neither path
enables CPU/disk offload unless System explicitly sets
`allow_cpu_offload: true`.

The Native Backend service has no authentication and defaults to loopback.
Keep it on `127.0.0.1` unless an external network boundary provides equivalent
access control. TinyLLaVA checkpoints execute repository-provided Python code;
enable that Adapter only for model material you trust.

## InstructBLIP Vicuna

Use the managed `instructblip_native` Backend for a local decoder-only
`InstructBlipForConditionalGeneration` checkpoint with its original processor,
language tokenizer, Q-Former tokenizer, and Safetensors. Select one accelerator
in System on CUDA, Neuware, MACA, MUSA, or CANN. On CANN, install a compatible
`torch_npu` in the inference environment. The Ascend Device adapter selects
the physical card and the worker addresses it as `npu:0`. The Backend also
supports a CPU runtime. It checks checkpoint inputs before loading model weights.

The Driver accepts one user turn with text and one inline image. It uses
the native BLIP image processor, forwards the prompt verbatim, applies the
native Q-Former token limit, and stops greedy generation on the processor EOS.
Use the same Model and Evaluation with different Systems for cross-platform
MMStar. [Configuration example](../../examples/instructblip/README.md)

## OpenAI-compatible service example

Use the `generic_openai` Backend for a service owned elsewhere. Configure its
endpoint and secret reference according to the Adapter parameter Schema. Keep
secrets in the environment or secret provider; do not write their values into
committed YAML or result examples.

## Model compatibility

The Adapter checks declared requirements and actual checkpoint metadata where
available. A model name is not sufficient to infer serialization or Runtime
support. If material conversion is required, use the standalone manual tool
and register a separate derived Model; execution never converts automatically.
