import json
import tempfile
import unittest
from pathlib import Path

from model_evaluation.adapters.backend.vllm.preflight import (
    PreflightFailure,
    _local_quantization_metadata,
    _validate_quantization_methods,
)


class QuantizationMethodTests(unittest.TestCase):
    def test_awq_loader_aliases_preserve_weight_format(self):
        for resolved in ("auto-awq", "auto_awq", "awq"):
            with self.subTest(resolved=resolved):
                self.assertEqual(
                    _validate_quantization_methods(
                        declared="awq",
                        configured="awq",
                        resolved=resolved,
                        config_path=Path("/models/config.json"),
                    ),
                    "awq",
                )

    def test_engine_loader_preserves_configured_weight_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for method, loader in (("gptq", "auto_gptq"), ("auto-round", "inc")):
                text = {"quantization_config": {"quant_method": method}}
                for config in (text, {"text_config": text}):
                    with self.subTest(config=config):
                        path.write_text(json.dumps(config))
                        configured, _, _ = _local_quantization_metadata(tmp)
                        self.assertEqual(
                            _validate_quantization_methods(
                                declared=method,
                                configured=configured,
                                resolved=loader,
                                config_path=path,
                            ),
                            method,
                        )

    def test_modelopt_fp4_loader_requires_native_nvfp4_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            metadata = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
            for config in (
                {"quantization_config": metadata},
                {"text_config": {"quantization_config": metadata}},
            ):
                with self.subTest(config=config):
                    path.write_text(json.dumps(config))
                    configured, _, _ = _local_quantization_metadata(tmp)
                    self.assertEqual(
                        _validate_quantization_methods(
                            declared="modelopt",
                            configured=configured,
                            resolved="modelopt_fp4",
                            config_path=path,
                        ),
                        "modelopt",
                    )
            for algo in ("FP8", None):
                with self.subTest(algo=algo):
                    path.write_text(
                        json.dumps(
                            {
                                "quantization_config": {
                                    "quant_method": "modelopt",
                                    "quant_algo": algo,
                                },
                                "text_config": {"quantization_config": metadata},
                            }
                        )
                    )
                    with self.assertRaises(PreflightFailure) as failure:
                        _validate_quantization_methods(
                            declared="modelopt",
                            configured="modelopt",
                            resolved="modelopt_fp4",
                            config_path=path,
                        )
                    self.assertEqual(
                        failure.exception.code, "MODEL_METADATA_INCONSISTENT"
                    )

    def test_root_quantization_takes_precedence_over_text_config(self):
        quant = {
            "quant_method": "compressed-tensors",
            "config_groups": {"group": {"weights": {"group_size": 32}}},
        }
        config = {"text_config": {"quantization_config": quant}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(config))
            self.assertEqual(
                _local_quantization_metadata(tmp)[:2], ("compressed-tensors", [32])
            )
            config["quantization_config"] = {"quant_method": "awq"}
            path.write_text(json.dumps(config))
            self.assertEqual(_local_quantization_metadata(tmp)[:2], ("awq", []))

    def test_engine_resolution_requires_matching_checkpoint_metadata(self):
        for declared, configured, resolved in (
            ("gptq", "auto_gptq", "auto_gptq"),
            ("auto-round", None, "inc"),
            ("inc", "inc", "auto-round"),
            ("gptq", "gptq", "inc"),
            ("auto-round", "auto-round", None),
        ):
            with self.subTest(
                declared=declared, configured=configured, resolved=resolved
            ):
                with self.assertRaises(PreflightFailure) as failure:
                    _validate_quantization_methods(
                        declared=declared,
                        configured=configured,
                        resolved=resolved,
                        config_path=Path("/models/config.json"),
                    )
                self.assertEqual(failure.exception.code, "MODEL_METADATA_INCONSISTENT")

    def test_alias_does_not_allow_a_different_weight_format(self):
        with self.assertRaises(PreflightFailure):
            _validate_quantization_methods(
                declared="awq",
                configured="awq",
                resolved="compressed-tensors",
                config_path=Path("/models/config.json"),
            )
