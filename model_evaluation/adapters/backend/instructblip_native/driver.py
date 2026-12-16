import base64
import json
import os
import time
import traceback
from collections import Counter
from importlib import import_module
from importlib.metadata import version
from io import BytesIO

from model_evaluation.sdk.native_backend import NativeDriver, NativeDriverError

from .qformer import qformer_ids

DEVICES = {
    "cpu": "cpu",
    "cuda": "cuda:0",
    "maca": "cuda:0",
    "neuware": "mlu:0",
    "musa": "musa:0",
    "cann": "npu:0",
}
VISIBILITY_VARIABLES = {
    "cuda": "CUDA_VISIBLE_DEVICES",
    "maca": "MACA_VISIBLE_DEVICES",
    "neuware": "MLU_VISIBLE_DEVICES",
    "musa": "MUSA_VISIBLE_DEVICES",
    "cann": "ASCEND_RT_VISIBLE_DEVICES",
}
DEVICE_EXTENSIONS = {"neuware": "torch_mlu", "musa": "torch_musa", "cann": "torch_npu"}


def model_libraries(runtime):
    if runtime in DEVICE_EXTENSIONS:
        import_module(DEVICE_EXTENSIONS[runtime])
    if runtime == "musa":
        from transformers.utils import import_utils

        # This image-only model does not use the optional, incompatible audio extension.
        if hasattr(import_utils, "_torchaudio_available"):
            import_utils._torchaudio_available = False
    import torch
    from transformers import InstructBlipForConditionalGeneration, InstructBlipProcessor

    return torch, InstructBlipForConditionalGeneration, InstructBlipProcessor


def language_context(config):
    sizes = [
        getattr(config, name, None)
        for name in ("max_position_embeddings", "max_sequence_length")
    ]
    limits = [size for size in sizes if type(size) is int and size > 0]
    if not limits:
        raise ValueError("The native language configuration has no context limit")
    return min(limits)


def validate_language(config, decoder_only, language_model, context_length, dtype):
    if language_model == "t5":
        if (
            decoder_only is not False
            or config.model_type != "t5"
            or not config.is_encoder_decoder
            or config.relative_attention_num_buckets < 2
            or config.relative_attention_max_distance <= 0
        ):
            raise ValueError("Expected an encoder-decoder T5 with relative attention")
        if dtype == "float16":
            raise ValueError("Use float32 or bfloat16 for InstructBLIP T5")
        if (
            type(config.decoder_start_token_id) is not int
            or config.decoder_start_token_id != config.pad_token_id
            or config.decoder_start_token_id == config.eos_token_id
        ):
            raise ValueError(
                "Expected T5 decoder_start_token_id equal to PAD and distinct from EOS"
            )
        # T5 buckets distances on both stacks. n_positions is not an absolute table.
        return
    if decoder_only is False or getattr(config, "is_encoder_decoder", False):
        raise ValueError("Encoder-decoder InstructBLIP requires language_model=t5")
    context = language_context(config)
    if context != context_length:
        raise ValueError(
            f"Configured language context differs from checkpoint: {context}"
        )


def required_context(input_count, limit, decoder_start):
    # The T5 encoder and decoder have independent sequence lengths.
    return input_count + limit if decoder_start is None else max(input_count, 1 + limit)


def generated_tokens(sequence, prompt_ids, decoder_start):
    prefix = prompt_ids if decoder_start is None else [decoder_start]
    if sequence[: len(prefix)] != prefix:
        raise NativeDriverError(
            "GENERATION_FAILED",
            "Native output has an unexpected generation prefix",
            status=500,
        )
    return sequence[len(prefix) :]


def initialize_empty_cache(layer, key_states, value_states):
    # MetaX needs a rank-matched empty KV cache.
    layer.dtype, layer.device = key_states.dtype, key_states.device
    layer.keys = key_states.narrow(-2, 0, 0).clone()
    layer.values = value_states.narrow(-2, 0, 0).clone()
    layer.is_initialized = True


def generation_limit(parameters):
    neutral = {
        "temperature": (0,),
        "top_p": (1,),
        "top_k": (1, 0, -1),
        "do_sample": (False,),
        "num_beams": (1,),
        "n": (1,),
        "best_of": (1,),
        "presence_penalty": (0,),
        "frequency_penalty": (0,),
        "repetition_penalty": (1,),
        "stop": ([],),
        "logprobs": (False,),
        "top_logprobs": (0,),
        "ignore_eos": (False,),
    }
    keys = (
        set(parameters) - set(neutral) - {"max_tokens", "max_completion_tokens", "seed"}
    )
    if keys:
        raise NativeDriverError(
            "REQUEST_INVALID",
            f"Unsupported generation parameters: {', '.join(sorted(keys))}",
        )
    for name, defaults in neutral.items():
        value = parameters.get(name)
        if value is not None and value not in defaults:
            raise NativeDriverError(
                "REQUEST_INVALID", f"InstructBLIP does not support non-default {name}"
            )
    seed = parameters.get("seed")
    if seed is not None and type(seed) is not int:
        raise NativeDriverError("REQUEST_INVALID", "seed must be an integer")
    budgets = [
        parameters[key]
        for key in ("max_tokens", "max_completion_tokens")
        if parameters.get(key) is not None
    ]
    if (
        any(type(budget) is not int or budget < 1 for budget in budgets)
        or len(set(budgets)) > 1
    ):
        raise NativeDriverError(
            "REQUEST_INVALID", "Expected one positive and consistent token budget"
        )
    return budgets[0] if budgets else 1024


def finish_reason(token_ids, eos_id, limit):
    if len(token_ids) > limit:
        raise NativeDriverError(
            "GENERATION_FAILED", "Generation exceeded its token budget", status=500
        )
    if eos_id in token_ids[:-1]:
        raise NativeDriverError(
            "GENERATION_FAILED", "Generation continued after processor EOS", status=500
        )
    if token_ids and token_ids[-1] == eos_id:
        return "stop"
    if len(token_ids) == limit:
        return "length"
    raise NativeDriverError(
        "GENERATION_FAILED",
        "Generation ended without EOS or exhausting its token budget",
        status=500,
    )


class InstructBlipDriver(NativeDriver):
    def __init__(self, settings):
        self.settings = settings

    def load(self):
        try:
            self.load_checkpoint()
        except Exception:
            traceback.print_exc()
            raise

    def load_checkpoint(self):
        torch, InstructBlipForConditionalGeneration, InstructBlipProcessor = (
            model_libraries(self.settings["runtime"])
        )
        self.torch = torch
        self.device = torch.device(self.settings["device"])
        if self.settings["runtime"] == "maca":
            from transformers.cache_utils import DynamicLayer

            DynamicLayer.lazy_initialization = initialize_empty_cache
        dtype = getattr(torch, self.settings["dtype"])
        if self.device.type != "cpu":
            accelerator = getattr(torch, self.device.type)
            if not accelerator.is_available() or accelerator.device_count() != 1:
                raise RuntimeError(
                    f"Expected one visible accelerator for {self.device}"
                )
        checkpoint = self.settings["model_path"]
        print("loading", checkpoint, self.device, dtype, flush=True)
        self.processor = InstructBlipProcessor.from_pretrained(
            checkpoint,
            local_files_only=True,
            use_fast=False,
        )
        tokenizer = self.processor.tokenizer
        self.eos_token = tokenizer.eos_token_id
        if type(self.eos_token) is not int or self.eos_token < 0:
            raise RuntimeError("InstructBLIP requires a valid processor EOS token ID")
        options = {
            "local_files_only": True,
            "use_safetensors": True,
            "dtype": dtype,
            "attn_implementation": "eager",
        }
        if self.device.type == "mlu":
            options["device_map"] = {"": str(self.device)}
        self.model, loading = InstructBlipForConditionalGeneration.from_pretrained(
            checkpoint,
            output_loading_info=True,
            **options,
        )
        problems = {key: val for key, val in loading.items() if val}
        if problems:
            raise RuntimeError(f"Checkpoint and native architecture differ: {problems}")
        if self.device.type != "mlu":
            self.model.to(self.device)
        self.model.eval()
        self.vision_dtype = next(self.model.vision_model.parameters()).dtype
        parameter_devices = {param.device for param in self.model.parameters()}
        if parameter_devices != {self.device}:
            raise RuntimeError(f"Unexpected parameter placement: {parameter_devices}")
        config = self.model.config
        self.language_context = self.settings["context_length"]
        language_model = self.settings.get("language_model", "decoder_only")
        validate_language(
            config.text_config,
            config.use_decoder_only_language_model,
            language_model,
            self.language_context,
            self.settings["dtype"],
        )
        self.qformer_context = config.qformer_config.max_position_embeddings
        self.image_token = config.image_token_index
        self.query_tokens = config.num_query_tokens
        generation = self.model.generation_config
        self.bos_token = tokenizer.bos_token_id
        self.pad_token = tokenizer.pad_token_id
        self.decoder_start = None
        if language_model == "t5":
            self.decoder_start = config.text_config.decoder_start_token_id
            if (
                generation.decoder_start_token_id != self.decoder_start
                or self.pad_token != self.decoder_start
                or self.eos_token != config.text_config.eos_token_id
            ):
                raise RuntimeError("T5 processor and model generation IDs differ")
        self.output_control_tokens = {
            token_id
            for token_id, token in tokenizer.added_tokens_decoder.items()
            if token.special
        }
        self.metadata = {
            "checkpoint": checkpoint,
            "architecture": type(self.model).__name__,
            "processor": type(self.processor).__name__,
            "image_processor": type(self.processor.image_processor).__name__,
            "prompt": "EvalScope user text verbatim, including options and direct instruction; no conversation wrapper",
            "image": "single inline RGB image; native BLIP resize, crop and normalization",
            "language_tokenizer": type(tokenizer).__name__,
            "language_model": language_model,
            "qformer_tokenizer": type(self.processor.qformer_tokenizer).__name__,
            "tokenizer_special_ids": {
                "bos": tokenizer.bos_token_id,
                "eos": tokenizer.eos_token_id,
                "pad": tokenizer.pad_token_id,
                "image": self.image_token,
            },
            "generation_special_ids": {
                "bos": generation.bos_token_id,
                "eos": generation.eos_token_id,
                "pad": generation.pad_token_id,
            },
            "query_tokens": self.query_tokens,
            "qformer_context": self.qformer_context,
            "qformer_overflow": self.settings["qformer_overflow"],
            "effective_special_ids": {
                "bos": self.bos_token,
                "eos": self.eos_token,
                "pad": self.pad_token,
            },
            "generation": "greedy, one beam, processor EOS, minimum one new token, generated suffix only",
            "output_control_tokens": sorted(self.output_control_tokens),
            "device": str(self.device),
            "dtype": str(dtype),
            "parameter_dtypes": dict(
                Counter(str(p.dtype) for p in self.model.parameters())
            ),
            "attention": "eager",
            "runtime": self.settings["runtime"],
            "versions": {
                "torch": torch.__version__,
                "transformers": version("transformers"),
                "safetensors": version("safetensors"),
            },
        }
        if self.decoder_start is not None:
            self.metadata["effective_special_ids"]["decoder_start"] = self.decoder_start
            self.metadata["t5_relative_positions"] = {
                "n_positions": getattr(config.text_config, "n_positions", None),
                "per_stack_limit": self.language_context,
                "decoder_prefix_length": 1,
            }
        visibility = VISIBILITY_VARIABLES.get(self.settings["runtime"])
        if visibility:
            self.metadata["visible_devices"] = os.environ.get(visibility)
        if self.settings["runtime"] == "maca":
            self.metadata["cache_initialization"] = "rank-matched empty KV tensors"
        print("loaded", json.dumps(self.metadata, ensure_ascii=False), flush=True)

    def describe(self):
        return {
            "model_id": self.settings["model_id"],
            "capabilities": {"chat": True, "media.image": True},
            "context_length": self.language_context,
            "metadata": self.metadata,
        }

    @staticmethod
    def media(messages):
        from PIL import Image

        if (
            len(messages) != 1
            or messages[0].get("role") != "user"
            or not isinstance(messages[0].get("content"), list)
        ):
            raise NativeDriverError(
                "REQUEST_INVALID", "Expected one image and user instruction"
            )
        parts = messages[0]["content"]
        if not all(isinstance(part, dict) for part in parts):
            raise NativeDriverError("REQUEST_INVALID", "Content parts must be objects")
        texts = [part.get("text") for part in parts if part.get("type") == "text"]
        images = [
            part.get("image_url") for part in parts if part.get("type") == "image_url"
        ]
        if len(parts) != 2 or len(texts) != 1 or len(images) != 1:
            raise NativeDriverError(
                "REQUEST_INVALID", "Expected exactly one image and text part"
            )
        url = images[0].get("url") if isinstance(images[0], dict) else None
        if not isinstance(url, str) or not isinstance(texts[0], str):
            raise NativeDriverError(
                "REQUEST_INVALID", "Expected an image URL and text string"
            )
        header, separator, encoded = url.partition(",")
        if (
            not separator
            or not header.startswith("data:image/")
            or not header.endswith(";base64")
        ):
            raise NativeDriverError(
                "REQUEST_INVALID", "Expected an inline encoded image"
            )
        try:
            with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as raw:
                return texts[0], raw.convert("RGB")
        except (ValueError, OSError) as exc:
            raise NativeDriverError(
                "REQUEST_INVALID", f"Image decode failed: {exc}"
            ) from exc

    def chat(self, messages, parameters):
        try:
            prompt, image = self.media(messages)
            return self.generate(prompt, image, parameters)
        except Exception:
            traceback.print_exc()
            raise

    def generate(self, prompt, image, parameters):
        torch = self.torch
        limit = generation_limit(parameters)
        start = time.monotonic()
        inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        input_count = inputs.input_ids.shape[-1]
        try:
            ids, original_qformer_count = qformer_ids(
                self.processor,
                prompt,
                self.qformer_context,
                self.settings["qformer_overflow"],
            )
        except ValueError as exc:
            raise NativeDriverError("CONTEXT_OVERFLOW", str(exc)) from exc
        if original_qformer_count > self.qformer_context:
            inputs["qformer_input_ids"] = torch.tensor([ids], dtype=torch.long)
            inputs["qformer_attention_mask"] = torch.ones_like(
                inputs["qformer_input_ids"]
            )
        qformer_count = inputs.qformer_input_ids.shape[-1]
        if (
            required_context(input_count, limit, self.decoder_start)
            > self.language_context
            or qformer_count > self.qformer_context
        ):
            raise NativeDriverError(
                "CONTEXT_OVERFLOW",
                "Original instruction and generation budget exceed model limits",
            )
        if (inputs.input_ids[0] == self.image_token).sum().item() != self.query_tokens:
            raise NativeDriverError(
                "REQUEST_INVALID",
                "Native processor did not place the image query tokens",
            )
        prompt_ids = (
            inputs.input_ids[0].tolist() if self.decoder_start is None else None
        )
        inputs = inputs.to(self.device, dtype=self.vision_dtype)
        start_token = (
            {"bos_token_id": self.bos_token}
            if self.decoder_start is None
            else {"decoder_start_token_id": self.decoder_start}
        )
        with torch.inference_mode():
            sequence = (
                self.model.generate(
                    **inputs,
                    **start_token,
                    max_new_tokens=limit,
                    min_new_tokens=1,
                    do_sample=False,
                    num_beams=1,
                    eos_token_id=self.eos_token,
                    pad_token_id=self.pad_token,
                )
                .cpu()[0]
                .tolist()
            )
        token_ids = generated_tokens(sequence, prompt_ids, self.decoder_start)
        count = len(token_ids)
        finish = finish_reason(token_ids, self.eos_token, limit)
        content_ids = [
            token for token in token_ids if token not in self.output_control_tokens
        ]
        answer = self.processor.decode(content_ids, skip_special_tokens=True).strip()
        seconds = time.monotonic() - start
        trail = {
            "image_size": image.size,
            "prompt_tokens": input_count,
            "qformer_tokens": qformer_count,
            "image_query_tokens": self.query_tokens,
            "generation_limit": limit,
            "generated_tokens": count,
            "qformer_original_tokens": original_qformer_count,
            "first_tokens": token_ids[:8],
            "last_token": token_ids[-1] if count else None,
            "text_chars": len(answer),
            "finish_reason": finish,
            "seconds": round(seconds, 3),
        }
        print("generation", json.dumps(trail), flush=True)
        return {
            "text": answer,
            "finish_reason": finish,
            "prompt_tokens": input_count,
            "completion_tokens": count,
            "duration_seconds": seconds,
        }
