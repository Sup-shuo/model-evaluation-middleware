import json
import sys
import tempfile
import unittest
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from model_evaluation.adapters.backend.vllm import preflight


class MetaxFp8Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name).resolve() / "params.json"
        self.payload = {
            "model_path": tmp.name,
            "checkpoint_format": "mistral",
            "max_model_len": 8192,
            "device_vendor": "metax",
            "runtime_family": "maca",
            "runtime_version": "3.8.0.23",
        }
        self.packages = {
            "vllm": "0.23.0",
            "vllm-metax": "0.23.0+ge3d464.d20260730.maca3.8.0.103.torch2.10.0",
        }
        spec = {"type": "float", "num_bits": 8, "symmetric": True}
        self.group = {
            "targets": ["Linear"],
            "weights": dict(spec, strategy="tensor", dynamic=False),
            "input_activations": dict(spec, strategy="token", dynamic=True),
        }
        self.settings = {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "ignore": ["lm_head", "output"],
            "config_groups": {"group_0": self.group},
        }
        self.platform = Enum("PlatformEnum", "CUDA OOT")
        self.kernels = {self.platform.CUDA: [object]}
        self.loaders = {"mistral": object}
        self.config = SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=["PixtralForConditionalGeneration"],
                max_model_len=8192,
                quantization="compressed-tensors",
            ),
            load_config=SimpleNamespace(load_format="mistral"),
            quant_config=SimpleNamespace(),
        )

    def probe(self, **overrides):
        self.path.write_text(json.dumps({"quantization": self.settings}))
        config = self.config

        class EngineArgs:
            def __init__(
                self,
                model,
                tokenizer,
                max_model_len,
                tensor_parallel_size,
                dtype,
                config_format,
                load_format,
                tokenizer_mode,
            ):
                pass

            def create_engine_config(self):
                return config

        modules = {
            "vllm.engine.arg_utils": SimpleNamespace(EngineArgs=EngineArgs),
            "vllm.platforms": SimpleNamespace(
                current_platform=SimpleNamespace(
                    device_name="maca", _enum=self.platform.OOT
                )
            ),
            "vllm_metax.quant_config.compressed_tensors": SimpleNamespace(
                MacaCompressedTensorsConfig=SimpleNamespace
            ),
            "vllm.model_executor.model_loader": SimpleNamespace(
                _LOAD_FORMAT_TO_MODEL_LOADER=self.loaders, DefaultModelLoader=object
            ),
            "vllm.model_executor.kernels.linear": SimpleNamespace(
                _POSSIBLE_FP8_KERNELS=self.kernels
            ),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(
                preflight, "_distribution_versions", return_value=self.packages
            ),
        ):
            return preflight._engine_config({**self.payload, **overrides})

    def test_validated_pixtral_w8a8_missing_oot_kernel(self):
        with self.assertRaises(preflight.PreflightFailure) as error:
            self.probe()
        self.assertEqual(error.exception.code, "MODEL_QUANTIZATION_INCOMPATIBLE")
        self.assertEqual(error.exception.details["quantization_scheme"], "FP8 W8A8")
        self.assertEqual(error.exception.details["model_config"], str(self.path))
        self.assertIn("OOT", str(error.exception))

    def test_respect_plugin_and_loader_overrides(self):
        with patch.dict(self.kernels, {self.platform.OOT: [object]}):
            self.probe()
        with patch.dict(self.loaders, {"mistral": type("OtherLoader", (), {})}):
            self.probe()
        self.config.quant_config = object()
        self.probe()

    def test_other_stacks_and_formats_are_unaffected(self):
        self.probe(device_vendor="nvidia", runtime_family="cuda")
        self.probe(runtime_version="3.8.1")
        with patch.dict(self.packages, {"vllm-metax": "0.24.0"}):
            self.probe()
        with patch.dict(self.group["weights"], {"type": "int"}):
            self.probe()
        with patch.dict(self.group, {"targets": ["FusedMoE"]}):
            self.probe()
        self.settings = None
        self.config.model_config.quantization = None
        self.assertIsNone(self.probe()["quantization"])
