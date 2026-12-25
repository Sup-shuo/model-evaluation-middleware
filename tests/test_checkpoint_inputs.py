import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from model_evaluation.adapters.backend.vllm import impl
from model_evaluation.core.app import Application
from model_evaluation.core.dispatch_inputs import check_plan_inputs
from model_evaluation.core.errors import AdapterExecutionError
from model_evaluation.core.orchestrator_execution import execute_plan
from model_evaluation.sdk.runtime import AdapterError


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.registry = Application(
            Path(__file__).resolve().parents[1] / "model_evaluation"
        ).registry
        self.specs = {
            "model": {
                "schema_version": "1.0",
                "id": "vision-model",
                "source": {"type": "local", "ref": tmp.name},
            },
            "benchmark": {"id": "mmstar", "metadata": {"input_modality": "image_text"}},
            "deployment": {
                "schema_version": "1.1",
                "id": "checkpoint",
                "management": {"mode": "managed"},
                "backend": {"adapter": "vllm"},
                "model_location": {"local_path": tmp.name},
            },
        }
        self.plan = {
            "compatibility": {"status": "unknown"},
            "resolved": {"management_mode": "managed", "specs": self.specs},
        }
        self.write("config.json", {"model_type": "example"})
        self.write("preprocessor_config.json", {"image_processor_type": "Example"})
        self.write("tokenizer.json", {"model": {"type": "BPE"}})

    def write(self, name, content):
        (self.root / name).write_text(json.dumps(content))

    def shard(self, name, key, payload=None):
        keys = [key] if isinstance(key, str) else key
        header = json.dumps(
            {
                name: {"data_offsets": [index, index + 1], "dtype": "U8", "shape": [1]}
                for index, name in enumerate(keys)
            }
        ).encode()
        if payload is None:
            payload = b"1" * len(keys)
        (self.root / name).write_bytes(
            len(header).to_bytes(8, "little") + header + payload
        )

    def test_index_requires_each_shard_and_its_mapped_keys(self):
        self.write(
            "model.safetensors.index.json",
            {
                "weight_map": {
                    "text": "first.safetensors",
                    "vision": "second.safetensors",
                }
            },
        )
        self.shard("first.safetensors", "text")
        with self.assertRaisesRegex(AdapterExecutionError, "second.safetensors"):
            check_plan_inputs(self.registry, self.plan)
        self.shard("second.safetensors", "unexpected")
        with self.assertRaisesRegex(AdapterExecutionError, "indexed tensor 'vision'"):
            check_plan_inputs(self.registry, self.plan)
        self.shard("second.safetensors", "vision", payload=b"")
        with self.assertRaisesRegex(AdapterExecutionError, "length disagrees"):
            check_plan_inputs(self.registry, self.plan)
        self.shard("second.safetensors", ["vision", "text"])
        with self.assertRaisesRegex(AdapterExecutionError, "unindexed tensor 'text'"):
            check_plan_inputs(self.registry, self.plan)
        self.shard("second.safetensors", "vision")
        check_plan_inputs(self.registry, self.plan)

    def test_safetensors_validates_known_tensor_extents(self):
        target = self.root / "model.safetensors"

        def write_tensor(dtype, shape, size):
            header = json.dumps(
                {"weight": {"data_offsets": [0, size], "dtype": dtype, "shape": shape}}
            ).encode()
            target.write_bytes(len(header).to_bytes(8, "little") + header + b"1" * size)

        offset_only = b'{"weight":{"data_offsets":[0,1]}}'
        target.write_bytes(len(offset_only).to_bytes(8, "little") + offset_only + b"1")
        with self.assertRaisesRegex(AdapterExecutionError, "invalid safetensors dtype"):
            check_plan_inputs(self.registry, self.plan)
        write_tensor("BF16", [2], 1)
        with self.assertRaisesRegex(
            AdapterExecutionError, "disagrees with dtype and shape"
        ):
            check_plan_inputs(self.registry, self.plan)
        write_tensor("BF16", [True], 2)
        with self.assertRaisesRegex(AdapterExecutionError, "invalid safetensors shape"):
            check_plan_inputs(self.registry, self.plan)
        write_tensor("", [1], 2)
        with self.assertRaisesRegex(AdapterExecutionError, "invalid safetensors dtype"):
            check_plan_inputs(self.registry, self.plan)
        write_tensor("F4_E2M1", [2], 0)
        with self.assertRaisesRegex(
            AdapterExecutionError, "disagrees with dtype and shape"
        ):
            check_plan_inputs(self.registry, self.plan)
        for dtype, shape, size in (
            ("BF16", [2], 4),
            ("BF16", [], 2),
            ("F8_E4M3", [0, 2], 0),
            ("F8_E4M3", [4], 4),
            ("F4_E2M1", [2], 1),
        ):
            with self.subTest(dtype=dtype, shape=shape):
                write_tensor(dtype, shape, size)
                check_plan_inputs(self.registry, self.plan)

    def test_packed_tensors_still_require_contiguous_offsets(self):
        for second in ([0, 1], [2, 3]):
            with self.subTest(second=second):
                header = json.dumps(
                    {
                        key: {"data_offsets": pair, "dtype": "F4_E2M1", "shape": [2]}
                        for key, pair in (("a", [0, 1]), ("b", second))
                    }
                ).encode()
                (self.root / "model.safetensors").write_bytes(
                    len(header).to_bytes(8, "little") + header + b"x" * second[1]
                )
                with self.assertRaisesRegex(AdapterExecutionError, "gap or overlap"):
                    check_plan_inputs(self.registry, self.plan)

    def test_single_file_and_native_processor_layout(self):
        self.shard("model.safetensors", "vision")
        (self.root / "preprocessor_config.json").write_text("")
        self.write("processor_config.json", {"image_processor": {"size": 224}})
        check_plan_inputs(self.registry, self.plan)
        self.write("processor_config.json", {"image_processor": "broken"})
        with self.assertRaisesRegex(AdapterExecutionError, "image_processor"):
            check_plan_inputs(self.registry, self.plan)
        (self.root / "processor_config.json").unlink()
        with self.assertRaisesRegex(AdapterExecutionError, "processor"):
            check_plan_inputs(self.registry, self.plan)
        self.specs["benchmark"] = {"id": "bbh"}
        check_plan_inputs(self.registry, self.plan)

    def test_broken_processor_view_is_not_hidden_by_fallback(self):
        self.shard("model.safetensors", "vision")
        path = self.root / "processor_config.json"
        path.touch()
        with self.assertRaisesRegex(AdapterExecutionError, "processor_config.json"):
            check_plan_inputs(self.registry, self.plan)
        path.unlink()
        path.symlink_to("missing.json")
        with self.assertRaisesRegex(AdapterExecutionError, "processor_config.json"):
            check_plan_inputs(self.registry, self.plan)

    def test_private_compile_cache_and_ipc_leave_inputs_in_place(self):
        scratch = self.root / "private"
        scratch.mkdir()
        ctx = {
            "local_scratch": str(scratch),
            "parallel_cache_root": str(self.root / "shared"),
        }
        env = impl._cache_env({}, ctx)
        self.assertEqual(env["TMPDIR"], env["VLLM_RPC_BASE_PATH"])
        self.assertEqual(env["VLLM_RPC_BASE_PATH"], str(scratch))
        self.assertEqual(env["HF_HOME"], str(self.root / "shared/huggingface"))
        self.assertEqual(list((scratch / "triton").iterdir()), [])
        self.assertEqual(env["TRITON_CACHE_DIR"], str(scratch / "triton"))
        override = self.root / "compile"
        env = impl._cache_env({}, {**ctx, "compile_cache_path": str(override)})
        self.assertEqual(env["VLLM_CACHE_ROOT"], str(override / "vllm"))
        (override / "vllm").rmdir()
        (override / "vllm").touch()
        with self.assertRaisesRegex(AdapterError, "unusable compile cache"):
            impl._cache_env({}, {**ctx, "compile_cache_path": str(override)})

    def test_readme_only_rejected_before_serial_and_parallel_locks(self):
        (self.root / "config.json").unlink()
        (self.root / "README.md").write_text("A repository placeholder")
        with patch(
            "model_evaluation.core.orchestrator_execution.validate_execution_plan"
        ):
            for parallel in (False, True):
                orchestrator = Mock(registry=self.registry)
                with self.assertRaisesRegex(AdapterExecutionError, "config.json"):
                    execute_plan(orchestrator, self.plan, parallel=parallel)
                orchestrator.resources.run_lock.assert_not_called()
                orchestrator.resources.acquire.assert_not_called()

    def native_checkpoint(self):
        for name in ("config.json", "preprocessor_config.json", "tokenizer.json"):
            (self.root / name).unlink()
        self.write(
            "params.json",
            {"dim": 4, "n_layers": 1, "vision_encoder": {"hidden_size": 4}},
        )
        self.write(
            "tekken.json",
            {
                "config": {"version": "v11"},
                "vocab": [{"rank": 0}],
                "multimodal": {"image": 1},
            },
        )
        self.shard("consolidated.safetensors", self.mistral_keys())
        return self.specs["deployment"].setdefault("parameters", {})

    def test_native_mistral_requires_explicit_route_and_preserves_shard_checks(self):
        params = self.native_checkpoint()
        with self.assertRaisesRegex(AdapterExecutionError, "config.json"):
            check_plan_inputs(self.registry, self.plan)
        params["checkpoint_format"] = "mistral"
        check_plan_inputs(self.registry, self.plan)
        self.shard("consolidated.safetensors", self.mistral_keys(), payload=b"")
        with patch(
            "model_evaluation.core.orchestrator_execution.validate_execution_plan"
        ):
            for parallel in (False, True):
                orchestrator = Mock(registry=self.registry)
                with self.assertRaisesRegex(AdapterExecutionError, "length disagrees"):
                    execute_plan(orchestrator, self.plan, parallel=parallel)
                orchestrator.resources.run_lock.assert_not_called()
                orchestrator.resources.acquire.assert_not_called()
        self.shard("consolidated.safetensors", self.mistral_keys()[:-1])
        with self.assertRaisesRegex(
            AdapterExecutionError, "missing vision_language_adapter"
        ):
            check_plan_inputs(self.registry, self.plan)

    @staticmethod
    def mistral_keys():
        return [
            "tok_embeddings.weight",
            "norm.weight",
            "layers.0.weight",
            "vision_encoder.weight",
            "vision_language_adapter.weight",
        ]

    def test_native_mistral_rejects_partial_language_weights_and_numbered_shards(self):
        params = self.native_checkpoint()
        params["checkpoint_format"] = "mistral"
        path = self.root / "consolidated.safetensors"
        path.rename(self.root / "consolidated.01.safetensors")
        self.shard("consolidated-backup.safetensors", self.mistral_keys())
        with self.assertRaisesRegex(
            AdapterExecutionError, "additional consolidated files"
        ):
            check_plan_inputs(self.registry, self.plan)
        self.shard("consolidated.safetensors", self.mistral_keys())
        with self.assertRaisesRegex(
            AdapterExecutionError, "consolidated-backup.safetensors"
        ):
            check_plan_inputs(self.registry, self.plan)
        (self.root / "consolidated.01.safetensors").unlink()
        (self.root / "consolidated-backup.safetensors").unlink()
        self.shard("consolidated.safetensors", self.mistral_keys()[1:])
        with self.assertRaisesRegex(AdapterExecutionError, "tok_embeddings.weight"):
            check_plan_inputs(self.registry, self.plan)
        keys = self.mistral_keys()
        self.shard("consolidated.safetensors", keys[:2] + keys[3:])
        with self.assertRaisesRegex(
            AdapterExecutionError, "language layers do not match"
        ):
            check_plan_inputs(self.registry, self.plan)

    def test_native_mistral_requires_visual_config_and_multimodal_tokenizer(self):
        params = self.native_checkpoint()
        params["checkpoint_format"] = "mistral"
        self.write("params.json", {"dim": 4})
        with self.assertRaisesRegex(
            AdapterExecutionError, "requires a native vision_encoder"
        ):
            check_plan_inputs(self.registry, self.plan)
        self.write(
            "params.json",
            {"dim": 4, "n_layers": 1, "vision_encoder": {"hidden_size": 4}},
        )
        self.write(
            "tekken.json", {"config": {"version": "v11"}, "vocab": [{"rank": 0}]}
        )
        with self.assertRaisesRegex(AdapterExecutionError, "multimodal tokenizer"):
            check_plan_inputs(self.registry, self.plan)
        (self.root / "tekken.json").unlink()
        with self.assertRaisesRegex(AdapterExecutionError, "tekken.json"):
            check_plan_inputs(self.registry, self.plan)

    def test_mistral_requires_projector_tensors_declared_by_native_config(self):
        params = self.native_checkpoint()
        params["checkpoint_format"] = "mistral"
        self.write(
            "params.json",
            {"n_layers": 1, "vision_encoder": {"mm_projector_id": "patch_merge"}},
        )
        with self.assertRaisesRegex(AdapterExecutionError, "missing patch_merger"):
            check_plan_inputs(self.registry, self.plan)
        self.shard(
            "consolidated.safetensors", [*self.mistral_keys(), "patch_merger.weight"]
        )
        check_plan_inputs(self.registry, self.plan)

    def test_mistral_tekken_allows_only_identical_repeated_multimodal_metadata(self):
        params = self.native_checkpoint()
        params["checkpoint_format"] = "mistral"
        tokenizer = self.root / "tekken.json"
        tokenizer.write_text(
            '{"config":{"version":"v11"},"vocab":[{"rank":0}],'
            '"multimodal":{"image":1},"multimodal":{"image":1}}'
        )
        check_plan_inputs(self.registry, self.plan)
        tokenizer.write_text(
            '{"config":{"version":"v11"},"vocab":[{"rank":0}],'
            '"multimodal":{"image":1},"multimodal":{"image":2}}'
        )
        with self.assertRaisesRegex(
            AdapterExecutionError, "duplicate JSON key: multimodal"
        ):
            check_plan_inputs(self.registry, self.plan)

    def test_native_mistral_route_reaches_launch_and_preflight(self):
        params = self.native_checkpoint()
        params["checkpoint_format"] = "mistral"
        adapter_input = {key: self.specs[key] for key in ("model", "deployment")}
        adapter_input["endpoint"] = {}
        argv = impl.plan_start(adapter_input, {})["process"]["argv"]
        for option in ("config-format", "load-format", "tokenizer-mode"):
            self.assertEqual(argv[argv.index(f"--{option}") + 1], "mistral")
        probes = impl.plan_preflight(adapter_input, {})["probes"]
        payload = next(
            json.loads(p["process"]["argv"][-1])
            for p in probes
            if "--payload" in p["process"]["argv"]
        )
        self.assertEqual(payload["checkpoint_format"], "mistral")
        for extra in (
            ["--config-format", "hf"],
            ["--load_format=auto"],
            ["--conf", "hf"],
            ["--tokenizer-mode", "auto"],
        ):
            with self.subTest(extra=extra):
                params["extra_args"] = extra
                with self.assertRaisesRegex(AdapterError, "adapter-owned"):
                    impl.plan_start(adapter_input, {})
                with self.assertRaisesRegex(AdapterError, "adapter-owned"):
                    impl.plan_preflight(adapter_input, {})
        params.pop("checkpoint_format")
        params["extra_args"] = ["--load-format", "safetensors"]
        argv = impl.plan_start(adapter_input, {})["process"]["argv"]
        self.assertEqual(argv[-2:], params["extra_args"])

    def test_explicit_loader_is_identical_in_probe_and_serve(self):
        inp = self.specs
        for params in (
            {"load_format": "bitsandbytes"},
            {"extra_args": ["--load-format", "bitsandbytes"]},
            {"extra_args": ["--load_format=bitsandbytes"]},
        ):
            with self.subTest(params=params):
                inp["deployment"]["parameters"] = params
                argv = impl.plan_start(inp, {})["process"]["argv"]
                options = [a.replace("_", "-") for a in argv]
                self.assertEqual(
                    [v for v in options if v.startswith("--load-format")],
                    ["--load-format"],
                )
                self.assertEqual(
                    argv[options.index("--load-format") + 1], "bitsandbytes"
                )
                probe = next(
                    p
                    for p in impl.plan_preflight(inp, {})["probes"]
                    if p["id"] == "model.config"
                )
                payload = json.loads(probe["process"]["argv"][-1])
                self.assertEqual(payload["load_format"], "bitsandbytes")

    def test_unrepresentative_or_conflicting_loader_rejected_before_launch(self):
        for params in (
            {"extra_args": ["--load-format", "dummy"]},
            {"extra_args": ["--load_format=bitsandbytes", "--load-format=auto"]},
            {"load_format": "bitsandbytes", "extra_args": ["--load-format", "auto"]},
            {"load_format": "bitsandbytes", "extra_args": ["--quantization", "awq"]},
            {"load_format": "bitsandbytes", "checkpoint_format": "mistral"},
            {"extra_args": ["--hf-overrides", '{"max_position_embeddings":2048}']},
            {"extra_args": ["--hf_overrides.text_config.max_position_embeddings=2048"]},
            {
                "extra_args": [
                    "--hf-overrides",
                    '{"text_config":{"max_sequence_length":4096}}',
                ]
            },
            {"extra_args": ["--hf_overrides.max_sequence_length=4096"]},
            {"extra_args": ["--hf_overrides.text_config.model_max_length=4096"]},
            {"extra_args": ["--hf-overrides", '{"model_max_length":4096}']},
        ):
            self.specs["deployment"]["parameters"] = params
            for op in (impl.requirements, impl.plan_preflight, impl.plan_start):
                with self.subTest(params=params, op=op.__name__):
                    with self.assertRaises(AdapterError) as caught:
                        op(self.specs, {})
                    self.assertEqual(caught.exception.code, "CONFIG_CONFLICT")

    def test_checkpoint_validation_uses_the_selected_loader(self):
        params = self.specs["deployment"]["parameters"] = {
            "load_format": "bitsandbytes"
        }
        self.shard("model.safetensors", "text")
        for method in (None, "awq", "bitsandbytes"):
            self.write("config.json", {"quantization_config": {"quant_method": method}})
            if method == "bitsandbytes":
                check_plan_inputs(self.registry, self.plan)
            else:
                with (
                    self.subTest(method=method),
                    self.assertRaisesRegex(
                        AdapterExecutionError, "bitsandbytes metadata"
                    ),
                ):
                    check_plan_inputs(self.registry, self.plan)
        text = {"quantization_config": {"quant_method": "bitsandbytes"}}
        self.write("config.json", {"text_config": text})
        check_plan_inputs(self.registry, self.plan)
        self.write("config.json", {"quantization_config": {}, "text_config": text})
        with self.assertRaisesRegex(AdapterExecutionError, "bitsandbytes metadata"):
            check_plan_inputs(self.registry, self.plan)
        params.clear()
        params["extra_args"] = ["--load_format=pt"]
        with self.assertRaisesRegex(AdapterExecutionError, r"no .*\.pt"):
            check_plan_inputs(self.registry, self.plan)
        (self.root / "weights.pt").write_bytes(b"\x80\x02xx")
        check_plan_inputs(self.registry, self.plan)

    def test_context_limit_uses_language_config_before_dispatch(self):
        self.shard("model.safetensors", "text")
        text = {"max_position_embeddings": 4096}
        self.write("config.json", {"text_config": text})
        params = self.specs["deployment"]["parameters"] = {"max_model_len": 8192}
        with self.assertRaisesRegex(AdapterExecutionError, "8192.*4096"):
            check_plan_inputs(self.registry, self.plan)
        params["max_model_len"] = 4096
        check_plan_inputs(self.registry, self.plan)
        params["max_model_len"] = 8192
        text.update(model_max_length=4096, rope_parameters={"rope_type": "default"})
        self.write("config.json", {"text_config": text})
        with self.assertRaisesRegex(AdapterExecutionError, "8192.*4096"):
            check_plan_inputs(self.registry, self.plan)
        text["rope_scaling"] = {"rope_type": "linear", "factor": 2}
        self.write("config.json", {"text_config": text})
        check_plan_inputs(self.registry, self.plan)

    def test_native_sequence_limit_and_extended_context(self):
        self.shard("model.safetensors", "text")
        self.specs["deployment"]["parameters"] = {"max_model_len": 8192}
        text = {"max_sequence_length": 4096}
        for other in ({}, {"max_position_embeddings": 32768}):
            self.write("config.json", {"text_config": {**text, **other}})
            with self.assertRaisesRegex(
                AdapterExecutionError, "max_sequence_length=4096"
            ):
                check_plan_inputs(self.registry, self.plan)
        text["model_max_length"] = 8192
        self.write("config.json", {"text_config": text})
        check_plan_inputs(self.registry, self.plan)
        text["model_max_length"] = 2048
        self.write("config.json", {"text_config": text})
        with self.assertRaisesRegex(AdapterExecutionError, "model_max_length=2048"):
            check_plan_inputs(self.registry, self.plan)
        del text["model_max_length"]
        text["rope_parameters"] = {
            "full_attention": {"rope_type": "linear", "factor": 2}
        }
        self.write("config.json", {"text_config": text})
        check_plan_inputs(self.registry, self.plan)

    def test_truncated_layer_types_in_hybrid_text_config(self):
        self.shard("model.safetensors", "text")
        text = {
            "model_type": "qwen3_5_moe_text",
            "num_hidden_layers": 40,
            "layer_types": ["full_attention"] * 16,
        }
        self.write("config.json", {"text_config": text})
        with self.assertRaisesRegex(AdapterExecutionError, "layer_types.*16.*40"):
            check_plan_inputs(self.registry, self.plan)
