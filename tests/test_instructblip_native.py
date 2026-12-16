from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from model_evaluation.adapters.backend.instructblip_native import impl
from model_evaluation.adapters.backend.instructblip_native.driver import (
    finish_reason,
    generated_tokens,
    generation_limit,
    required_context,
)
from model_evaluation.adapters.backend.instructblip_native.preflight import check_model
from model_evaluation.adapters.backend.instructblip_native.qformer import qformer_ids
from model_evaluation.core.registry.operation_contracts import validate_operation_output
from model_evaluation.core.schema.validator import SchemaStore
from model_evaluation.sdk.native_backend import NativeDriverError


class WordTokenizer:
    cls_token_id = "[CLS]"
    sep_token_id = "[SEP]"

    def __call__(self, text, *, add_special_tokens=True, verbose=False):
        tokens = text.split()
        if add_special_tokens:
            tokens = [self.cls_token_id, *tokens, self.sep_token_id]
        return {"input_ids": tokens}


class InstructBlipNativeTests(unittest.TestCase):
    def test_t5_decoder_start_and_vicuna_prompt_are_excluded_from_generated_budget(
        self,
    ):
        self.assertEqual(required_context(798, 1024, 0), 1025)
        self.assertEqual(required_context(798, 4, 0), 798)
        self.assertEqual(required_context(798, 1024, None), 1822)
        t5 = generated_tokens([0, 7, 1], None, 0)
        self.assertEqual(t5, [7, 1])
        self.assertEqual(finish_reason(t5, 1, 2), "stop")
        self.assertEqual(generated_tokens([3, 4, 7, 2], [3, 4], None), [7, 2])
        for sequence, prompt, start in [([1, 7], None, 0), ([3, 5], [3, 4], None)]:
            with self.assertRaisesRegex(NativeDriverError, "prefix"):
                generated_tokens(sequence, prompt, start)

    def test_finish_reason_uses_processor_eos_at_budget_boundary(self):
        self.assertEqual(finish_reason([7, 2], eos_id=2, limit=2), "stop")
        self.assertEqual(finish_reason([7, 8], eos_id=2, limit=2), "length")
        with self.assertRaisesRegex(NativeDriverError, "without EOS"):
            finish_reason([7], eos_id=2, limit=2)
        with self.assertRaisesRegex(NativeDriverError, "exceeded"):
            finish_reason([7, 8, 2], eos_id=2, limit=2)
        with self.assertRaisesRegex(NativeDriverError, "after processor EOS"):
            finish_reason([7, 2, 8], eos_id=2, limit=3)

    def test_greedy_generation_rejects_non_equivalent_parameters(self):
        historical = {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "max_tokens": 1024,
        }
        self.assertEqual(generation_limit(historical), 1024)
        self.assertEqual(generation_limit({"max_completion_tokens": 4, "stop": []}), 4)
        for bad in (
            {"top_p": 0.7},
            {"stop": ["END"]},
            {"top_k": 5},
            {"n": 2},
            {"logit_bias": {"3": 2}},
        ):
            with self.subTest(bad=bad), self.assertRaises(NativeDriverError):
                generation_limit({**historical, **bad})

    def test_start_and_preflight_resolve_system_runtime(self):
        schemas = SchemaStore(Path(impl.__file__).resolve().parents[3] / "schemas")
        with tempfile.TemporaryDirectory() as temporary:
            for family, device, dtype in [
                ("cuda", "cuda:0", "float16"),
                ("maca", "cuda:0", "float16"),
                ("neuware", "mlu:0", "float16"),
                ("musa", "musa:0", "float16"),
                ("cann", "npu:0", "float16"),
                ("cpu", "cpu", "float32"),
            ]:
                with self.subTest(family=family):
                    inputs = {
                        "model": {
                            "schema_version": "1.0",
                            "id": "instructblip",
                            "source": {"type": "local", "ref": "test/instructblip"},
                            "architecture": "InstructBlipForConditionalGeneration",
                            "context_length": 2048,
                        },
                        "deployment": {
                            "schema_version": "1.1",
                            "id": "native",
                            "backend": {"adapter": "instructblip_native"},
                            "management": {"mode": "managed"},
                            "model_location": {"local_path": temporary},
                        },
                        "platform": {
                            "runtime": {"family": family},
                            "device": {"devices": [{"id": "7"}]},
                        },
                        "endpoint": {"host": "127.0.0.1", "port": 18777},
                        "log_path": str(Path(temporary) / "backend.log"),
                        "network_policy": "offline",
                    }
                    for operation in ("plan_preflight", "plan_start"):
                        result = impl.OPERATIONS[operation](inputs, {})
                        validate_operation_output(
                            schemas, "backend", operation, result, input_obj=inputs
                        )
                    start = impl.plan_start(inputs, {})
                    payload = json.loads(start["process"]["argv"][-1])
                    self.assertEqual(
                        (payload["device"], payload["dtype"]), (device, dtype)
                    )
                    self.assertEqual(payload["generation_eos"], "processor_eos")
                    self.assertEqual(payload["runtime"], family)

    def test_cli_checks_real_checkpoint_inputs_without_loading_weights(self):
        project = Path(__file__).resolve().parents[1]

        def write_json(path, value):
            path.write_text(json.dumps(value))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            models = root / "models"
            models.mkdir()
            checkpoint = root / "data" / "fixture" / "instructblip"
            qformer = checkpoint / "qformer_tokenizer"
            qformer.mkdir(parents=True)
            write_json(
                checkpoint / "config.json",
                {
                    "model_type": "instructblip",
                    "use_decoder_only_language_model": True,
                    "text_config": {"max_sequence_length": 2048},
                },
            )
            write_json(
                checkpoint / "preprocessor_config.json",
                {"image_processor_type": "BlipImageProcessor"},
            )
            write_json(
                checkpoint / "tokenizer_config.json",
                {"tokenizer_class": "LlamaTokenizer"},
            )
            (checkpoint / "tokenizer.model").write_bytes(b"fixture")
            write_json(
                qformer / "tokenizer_config.json", {"tokenizer_class": "BertTokenizer"}
            )
            (qformer / "vocab.txt").write_text("[PAD]\n[CLS]\n[SEP]\n")
            keys = (
                "vision_model.embeddings.weight",
                "qformer.embeddings.weight",
                "query_tokens",
                "language_projection.weight",
                "language_model.embed_tokens.weight",
            )

            def tensors(names, dtype="F32"):
                entries = {}
                offset = 0
                for name in names:
                    shape = names[name] if isinstance(names, dict) else [1]
                    end = offset + 4 * math.prod(shape)
                    entries[name] = {
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [offset, end],
                    }
                    offset = end
                header = json.dumps(entries).encode()
                return len(header).to_bytes(8, "little") + header + b"x" * offset

            shard = checkpoint / "model-00001-of-00001.safetensors"
            valid = tensors(keys)
            shard.write_bytes(valid)
            index = checkpoint / "model.safetensors.index.json"
            write_json(index, {"weight_map": dict.fromkeys(keys, shard.name)})
            write_json(
                models / "model.yaml",
                {
                    "schema_version": "1.0",
                    "id": "instructblip",
                    "source": {"type": "local", "ref": "fixture/instructblip"},
                    "architecture": "InstructBlipForConditionalGeneration",
                    "context_length": 2048,
                },
            )
            system = root / "system.json"
            write_json(
                system,
                {
                    "schema_version": "1.3",
                    "system": {"name": "instructblip-test"},
                    "models": {"root": str(root / "data")},
                    "paths": {
                        "cache": str(root / "cache"),
                        "results": str(root / "results"),
                    },
                    "profiles": {
                        "defaults": {"hardware": "cpu"},
                        "environment": {"local": {"type": "current"}},
                        "hardware": {
                            "cpu": {"type": "cpu", "runtime": {"type": "cpu"}}
                        },
                        "backend": {
                            "native": {
                                "type": "instructblip_native",
                                "environment": "local",
                                "compatibility": {"runtime_families": ["cpu"]},
                            }
                        },
                        "evaluator": {
                            "evalscope": {
                                "type": "evalscope",
                                "environment": "local",
                                "parameters": {"executable": "evalscope"},
                            }
                        },
                    },
                },
            )
            evaluation = root / "evaluation.json"
            write_json(
                evaluation,
                {
                    "schema_version": "1.3",
                    "model_catalog": str(models),
                    "models": [{"id": "instructblip"}],
                    "benchmarks": ["mmstar"],
                    "backend": {"profile": "native"},
                    "offline": True,
                    "evaluator": {
                        "profile": "evalscope",
                        "parameters": {
                            "dataset_hub": "modelscope",
                            "expected_version": "1.10.0",
                            "eval_batch_size": 1,
                            "max_tokens": 1024,
                            "mmstar_answer_protocol": "direct",
                        },
                    },
                },
            )

            config_args = [
                "--system-config",
                str(system),
                "--evaluation-config",
                str(evaluation),
            ]

            def execute_cli(*args):
                return subprocess.run(
                    [sys.executable, "-B", str(project / "eval-manager"), *args],
                    cwd=root,
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=30,
                    env={**os.environ, "MODEL_EVAL_CONTROLLER_PYTHON": sys.executable},
                )

            def cli():
                return execute_cli("plan", "--smoke", "--check-inputs", *config_args)

            passed = cli()
            self.assertEqual(passed.returncode, 0, passed.stderr)
            (plan,) = json.loads(passed.stdout)["plans"]
            self.assertEqual(
                plan["resolved"]["specs"]["deployment"]["backend"]["adapter"],
                "instructblip_native",
            )
            for path, invalid, evidence in [
                (
                    index,
                    b'{"weight_map":{"native":"../escape.safetensors"}}',
                    "invalid shard name",
                ),
                (shard, valid[:-1], "safetensors length disagrees with header"),
                (
                    shard,
                    valid.replace(b'"dtype"', b'"other"'),
                    "invalid safetensors dtype",
                ),
                (shard, tensors(keys, "BANANA"), "unsupported safetensors dtype"),
                (shard, tensors([*keys, "extra"]), "unindexed tensor"),
                (checkpoint / "preprocessor_config.json", None, "image processor"),
                (checkpoint / "tokenizer.model", None, "tokenizer"),
                (qformer / "vocab.txt", None, "qformer_tokenizer"),
            ]:
                with self.subTest(path=path.name):
                    previous = path.read_bytes()
                    if invalid is None:
                        path.unlink()
                    else:
                        path.write_bytes(invalid)
                    rejected = cli()
                    self.assertNotEqual(rejected.returncode, 0)
                    self.assertIn(evidence, rejected.stderr)
                    path.write_bytes(previous)
            frozen = root / "execution-plan.json"
            write_json(frozen, plan)
            shard.write_bytes(valid[:-1])
            failed_doctor = execute_cli("doctor", "--format", "json", *config_args)
            self.assertNotEqual(failed_doctor.returncode, 0)
            report = json.loads(failed_doctor.stdout)
            checks = report["runs"][0]["checks"]
            self.assertEqual(checks["backend_inputs"]["status"], "failed")
            self.assertNotIn("evaluator_environment", checks)
            rejected_run = execute_cli(
                "run-plan", str(frozen), "--results-root", str(root / "run-results")
            )
            self.assertNotEqual(rejected_run.returncode, 0)
            self.assertIn(
                "safetensors length disagrees with header", rejected_run.stderr
            )
            self.assertFalse(list((root / "run-results").rglob("run_config.json")))
            shard.write_bytes(valid)
            payload = {
                "model_path": str(checkpoint),
                "context_length": 2048,
                "runtime": "cpu",
            }
            result = check_model(payload)
            self.assertEqual(result["status"], "passed")
            self.assertFalse(result["facts"]["weights_loaded"])
            mismatch = check_model({**payload, "context_length": 4096})
            self.assertEqual(mismatch["error"]["code"], "COMPATIBILITY_ERROR")

            index.unlink()
            single = checkpoint / "model.safetensors"
            shard.rename(single)
            self.assertEqual(check_model(payload)["status"], "passed")
            for missing in keys:
                with self.subTest(missing=missing):
                    single.write_bytes(tensors([key for key in keys if key != missing]))
                    error = check_model(payload)["error"]
                    self.assertEqual(error["code"], "COMPATIBILITY_ERROR")
                    self.assertIn(missing.split(".")[0], error["message"])

            text = {
                "model_type": "t5",
                "is_encoder_decoder": True,
                "n_positions": 512,
                "relative_attention_num_buckets": 32,
                "relative_attention_max_distance": 128,
                "num_heads": 2,
                "decoder_start_token_id": 0,
                "pad_token_id": 0,
                "eos_token_id": 1,
            }
            write_json(
                checkpoint / "config.json",
                {
                    "model_type": "instructblip",
                    "use_decoder_only_language_model": False,
                    "text_config": text,
                },
            )
            write_json(
                checkpoint / "tokenizer_config.json", {"tokenizer_class": "T5Tokenizer"}
            )
            (checkpoint / "spiece.model").write_bytes(b"fixture")
            shapes = {
                "query_tokens": [1],
                "language_projection.weight": [1],
                "qformer.embeddings.weight": [1],
                "vision_model.embeddings.patch_embedding.weight": [1, 3, 14, 14],
                "vision_model.embeddings.position_embedding": [1, 257, 1],
            }
            for stack in ("encoder", "decoder"):
                bias = f"language_model.{stack}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"
                shapes[bias] = [32, 2]
            single.write_bytes(tensors(shapes))
            self.assertIn("language_model=t5", check_model(payload)["error"]["message"])
            settings = {"language_model": "t5", "dtype": "float32"}
            t5 = {**payload, **settings}
            self.assertIn(
                "float32", check_model({**t5, "dtype": "float16"})["error"]["message"]
            )
            spec = models / "model.yaml"
            model = json.loads(spec.read_text())
            model["backends"] = {"instructblip_native": settings}
            write_json(spec, model)
            image = {"image_processor_type": "BlipImageProcessor", "do_resize": True}
            preprocessor = checkpoint / "preprocessor_config.json"
            write_json(preprocessor, image)
            self.assertIn("preprocessor size", check_model(t5)["error"]["message"])
            for size in (384, 224):
                image["size"] = {"height": size, "width": size}
                write_json(preprocessor, image)
                if size == 384:
                    self.assertIn("vision position table", cli().stderr)
            passed = cli()
            self.assertEqual(passed.returncode, 0, passed.stderr)
            resolved = json.loads(passed.stdout)["plans"][0]["resolved"]
            inputs = dict(resolved["specs"], platform=resolved["platform"])
            inputs.update(
                endpoint=resolved["endpoint"], log_path=str(root / "backend.log")
            )
            probe = impl.plan_preflight(inputs, {})["probes"][1]["process"]
            start = impl.plan_start(inputs, {})["process"]
            for process in (probe, start):
                frozen = json.loads(process["argv"][-1])
                self.assertEqual(frozen["language_model"], "t5")
                self.assertEqual(frozen["dtype"], "float32")
                self.assertEqual(check_model(frozen)["facts"]["vision_positions"], 257)
            shapes.pop(bias)
            single.write_bytes(tensors(shapes))
            self.assertIn("relative attention", check_model(t5)["error"]["message"])

    def test_balanced_qformer_cut_preserves_question_four_options_and_instruction(self):
        processor = SimpleNamespace(qformer_tokenizer=WordTokenizer())
        options = ", ".join(
            f"{letter}: {letter}start " + " filler" * 30 + f" {letter}end"
            for letter in "ABCD"
        )
        prompt = (
            "Which answer?\nOptions: " + options + "\nRespond directly, choose one."
        )
        ids, before = qformer_ids(
            processor, prompt, 49, "balanced_options_at_native_limit"
        )
        self.assertGreater(before, 49)
        self.assertEqual(len(ids), 49)
        for letter in "ABCD":
            self.assertIn(f"{letter}:", ids)
            self.assertIn(f"{letter}start", ids)
            self.assertTrue(any(token.rstrip(",") == f"{letter}end" for token in ids))
        self.assertEqual(ids[:4], ["[CLS]", "Which", "answer?", "Options:"])
        self.assertEqual(ids[-5:], ["Respond", "directly,", "choose", "one.", "[SEP]"])
