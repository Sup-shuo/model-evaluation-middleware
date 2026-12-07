import unittest
from pathlib import Path

from model_evaluation.adapters.backend.vllm.preflight import (
    PreflightFailure,
    _validate_quantization_methods,
)


class AwqMethodAliasTests(unittest.TestCase):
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

    def test_alias_does_not_allow_a_different_weight_format(self):
        with self.assertRaises(PreflightFailure):
            _validate_quantization_methods(
                declared="awq",
                configured="awq",
                resolved="compressed-tensors",
                config_path=Path("/models/config.json"),
            )
