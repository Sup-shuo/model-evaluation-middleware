# InstructBLIP Vicuna and Flan-T5 on MMStar

Use this Evaluation with a System that registers the built-in `instructblip_native` backend. The System supplies the local model root, inference environment, one physical device, service port, and the EvalScope 1.10.0 environment. Place the original Safetensors checkpoint under `Salesforce/instructblip-vicuna-13b` relative to the model root. Populate the EvalScope cache with the MMStar validation split before running offline.

Register the following under `profiles.backend` and replace the inference environment name and port with local values. Select one device in the System hardware profile. The backend resolves the device type from that profile's runtime.

```yaml
instructblip-native:
  type: instructblip_native
  environment: inference
  parameters:
    port: 18766
    dtype: float16
    qformer_overflow: balanced_options_at_native_limit
    generation_eos: processor_eos
```

Run from the source tree with your System and private plan, cache, and result paths.

The example selects Vicuna 13B. To run Flan-T5 XL, put the original checkpoint under
`Salesforce/instructblip-flan-t5-xl` and select
`models: [salesforce-instructblip-flan-t5-xl]` in the Evaluation. The
[Flan-T5 model entry](models/salesforce-instructblip-flan-t5-xl.yaml) selects the T5
encoder-decoder and FP32 weights. Verify that its original BLIP processor resizes
to 224 × 224. The checkpoint expects 256 image patches and one class token.

```bash
./eval-manager doctor --system-config "$system" --evaluation-config examples/instructblip/evaluation.yaml --smoke
./eval-manager plan --system-config "$system" --evaluation-config examples/instructblip/evaluation.yaml --smoke --check-inputs -o "$plan"
./eval-manager run-plan "$plan" --cache-root "$cache" --results-root "$results"
```

In the smoke run, check one real image per MMStar category, matching predictions and reviews, and normal stopping with the processor EOS. Freeze the full plan without `--smoke` after the smoke run passes. The model uses the direct MMStar answer protocol with the processor's original image handling and native Q-Former limit.

Vicuna shares one context window between the prompt and generation. T5 uses
relative attention in both stacks. Its `n_positions` metadata describes the
nominal length. The T5 example sets a service limit of 2,048 tokens separately
for the full encoder input and for the decoder start token plus the requested
generation budget. This preserves the complete language prompt. The Q-Former
still has a fixed position table and applies the configured option-balancing
policy independently. Completion usage excludes the T5 decoder start token or
the Vicuna prompt prefix.
