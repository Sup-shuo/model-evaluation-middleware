import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from model_evaluation.adapters.backend.vllm import dispatch_inputs, impl, preflight
from model_evaluation.commands.doctor import _doctor_row
from model_evaluation.core.app import Application
from model_evaluation.core.dispatch_inputs import check_backend_inputs
from model_evaluation.core.errors import AdapterExecutionError
from model_evaluation.sdk.checkpoint_inputs import template_traits
from model_evaluation.sdk.runtime import AdapterError
from model_evaluation.summary_conditions import comparison_conditions

DEFINITION = """{%- macro render_content(content, add_label=false) -%}
{%- for item in content -%}{{ item.type }}{%- endfor -%}
{%- endmacro -%}"""
MACRO = DEFINITION + "{{ render_content(message.content) }}"
DISABLED = "{%- set enable_thinking = false %}"
FLAG = "--chat-template-content-format"


class LocalCheckpoint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.params = {}
        self.location = {"local_path": tmp.name}
        self.inputs = {
            "input_modality": "image_text",
            "model": {
                "id": "example",
                "schema_version": "1.0",
                "source": {"type": "local", "ref": tmp.name},
            },
            "deployment": {
                "management": {"mode": "managed"},
                "schema_version": "1.1",
                "id": "example",
                "backend": {"adapter": "vllm"},
                "model_location": self.location,
                "parameters": self.params,
            },
        }
        self.write("config.json", {"model_type": "example"})
        self.write("preprocessor_config.json", {"image_processor_type": "Example"})
        self.write("tokenizer_config.json", {"chat_template": MACRO})
        self.write("tokenizer.json", {"model": {"type": "BPE"}})
        (self.root / "pytorch_model.bin").write_bytes(b"\x80abc")

    def write(self, name, obj):
        (self.root / name).write_text(json.dumps(obj))

    def compare(self, facts):
        config = {
            "model": self.inputs["model"],
            "backend": self.inputs["deployment"],
            "evaluator": {},
        }
        versions = {
            "backend": {
                "probes": [{"status": "passed", "facts": {"backend": "vllm", **facts}}]
            }
        }
        return comparison_conditions(
            config, versions, {}, "example", "vllm", "example", is_derived=False
        )["alignment"]


class ContentFormatTests(LocalCheckpoint):
    def test_direct_and_macro_formats_and_false_positives(self):
        for template in (
            MACRO,
            "{% for part in messages[0].content %}",
            DEFINITION.replace("content", "items")
            + "{{ render_items(message['content']) }}",
            DEFINITION + "{{ render_content(content=messages[0].content) }}",
            "{% for part in message['content'] %}",
            '{% for x in msg["content"] %}',
            "{%- for x in msg.content -%}",
        ):
            with self.subTest(template=template):
                self.assertTrue(template_traits(template)["structured_content"])
        for template in (
            DEFINITION,
            DEFINITION + "{{ render_content(other) }}",
            DEFINITION + "{{ render_content(other, message.content) }}",
            DEFINITION + "{# {{ render_content(message.content) }} #}",
            "{{ message.content }}",
            "{% for x in messages %}",
            "{# " + MACRO + " #}",
            "{% raw %}" + MACRO + "{% endraw %}",
            "{% for x in content %}",
            "{% for x in msg.content.text %}",
        ):
            self.assertFalse(template_traits(template)["structured_content"])

    def test_dispatch_preflight_serve_and_comparison_agree(self):
        facts = dispatch_inputs.check_inputs(self.inputs, {})["facts"]
        self.assertEqual(facts["chat_template_source"], "tokenizer_config.json")
        self.assertEqual(facts["chat_template_content_format"], "openai")
        payload = json.loads(
            impl.plan_preflight(self.inputs, {})["probes"][1]["process"]["argv"][-1]
        )
        self.assertEqual(payload["rendering"]["facts"], facts)
        process = impl.plan_start(self.inputs, {})["process"]
        self.assertEqual(process["argv"][process["argv"].index(FLAG) + 1], "openai")
        self.assertEqual(
            process["metadata"]["comparison_backend"]["chat_template_content_format"],
            "openai",
        )
        self.assertNotEqual(
            self.compare(facts),
            self.compare({**facts, "chat_template_content_format": "string"}),
        )
        self.assertNotIn("Chat template source", self.compare({}))

    def test_adapter_contract_accepts_optional_context_at_all_stages(self):
        app = Application(Path(__file__).resolve().parents[1] / "model_evaluation")
        backend = app.registry.get("backend", "vllm")
        inputs = {
            **self.inputs,
            "answer_protocol": "thinking",
            "thinking_mode": "required",
        }
        checked = backend.invoke("check_inputs", inputs)
        inputs.update(platform={}, network_policy="offline")
        probe = backend.invoke("plan_preflight", inputs)
        payload = json.loads(probe["probes"][1]["process"]["argv"][-1])
        self.assertEqual(payload["rendering"], checked)
        inputs.update(endpoint={}, log_path=str(self.root / "service.log"))
        start = backend.invoke("plan_start", inputs)
        self.assertIn(FLAG, start["process"]["argv"])
        self.assertEqual(checked["facts"]["thinking_mode"], "required")

    def test_legacy_summary_uses_recorded_cli_and_never_rereads_template(self):
        self.params["extra_args"] = [FLAG, "string"]
        alignment = self.compare({})
        self.assertEqual(alignment["Chat template content format"], "string")
        self.assertNotIn("Chat template source", alignment)
        self.assertEqual(
            self.compare({"chat_template_content_format": "openai"})[
                "Chat template content format"
            ],
            "openai",
        )

    def test_overrides_and_template_precedence(self):
        for params, expected in (
            ({"extra_args": [FLAG, "string"]}, "string"),
            ({"extra_args": ["--chat_template_content_format=auto"]}, "auto"),
            ({"chat_template_content_format": "string"}, "string"),
            (
                {
                    "chat_template_content_format": "openai",
                    "extra_args": [FLAG + "=string"],
                },
                "string",
            ),
        ):
            self.inputs["deployment"]["parameters"] = params
            process = impl.plan_start(self.inputs, {})["process"]
            self.assertEqual(
                sum(
                    arg.split("=")[0].replace("_", "-") == FLAG
                    for arg in process["argv"]
                ),
                1,
            )
            self.assertEqual(
                process["metadata"]["comparison_backend"][
                    "chat_template_content_format"
                ],
                expected,
            )
        self.inputs["deployment"]["parameters"] = self.params
        (self.root / "chat_template.jinja").write_text("{{ message.content }}")
        self.assertNotIn(FLAG, impl.plan_start(self.inputs, {})["process"]["argv"])
        (self.root / "override.jinja").write_text(MACRO)
        self.params.update(chat_template="override.jinja", cwd=str(self.root))
        self.assertIn(FLAG, impl.plan_start(self.inputs, {})["process"]["argv"])
        self.params["extra_args"] = [FLAG]
        with self.assertRaises(AdapterError):
            impl.plan_start(self.inputs, {})

    def test_duplicate_content_format_is_rejected_before_launch(self):
        for args in (
            [FLAG + "=string", FLAG, "openai"],
            [FLAG, "auto", "--chat_template_content_format=auto"],
        ):
            self.params["extra_args"] = args
            for operation in (
                dispatch_inputs.check_inputs,
                impl.plan_preflight,
                impl.plan_start,
            ):
                with (
                    self.subTest(args=args, operation=operation),
                    self.assertRaises(AdapterError) as caught,
                ):
                    operation(self.inputs, {})
                self.assertEqual(caught.exception.code, "CONFIG_CONFLICT")

    def test_text_or_unspecified_modality_keeps_legacy_argv(self):
        for modality in ("text", None):
            self.inputs.pop("input_modality", None)
            if modality:
                self.inputs["input_modality"] = modality
            self.assertNotIn(FLAG, impl.plan_start(self.inputs, {})["process"]["argv"])


class ThinkingTests(LocalCheckpoint):
    def test_real_adapter_warning_doctor_and_strict_mode(self):
        app = Application(Path(__file__).resolve().parents[1] / "model_evaluation")
        self.write("tokenizer_config.json", {"chat_template": DISABLED})
        specs = {
            "benchmark": {"id": "mmstar", "metadata": {"input_modality": "image_text"}},
            "evaluation": {"parameters": {"mmstar_answer_protocol": "thinking"}},
            "model": self.inputs["model"],
            "deployment": self.inputs["deployment"],
            "platform": {},
        }
        plan = {
            "resolved": {"management_mode": "managed", "specs": specs},
            "compatibility": {"status": "unknown"},
        }
        with (
            patch(
                "model_evaluation.commands.doctor._evaluator_check",
                return_value=({}, []),
            ),
            patch(
                "model_evaluation.commands.doctor._backend_check", return_value=({}, [])
            ),
        ):
            row = _doctor_row(app, MagicMock(), plan, str(self.root))
        checked = row["checks"]["backend_inputs"]
        self.assertEqual(checked["warnings"][0]["code"], "THINKING_DISABLED")
        self.assertTrue(self.compare(checked["facts"])["Template forces thinking off"])
        self.assertTrue(row["warnings"])
        with self.assertRaises(AdapterExecutionError) as caught:
            check_backend_inputs(app.registry, plan, thinking_mode="required")
        self.assertEqual(caught.exception.details["reason"], "THINKING_DISABLED")
        specs["evaluation"]["parameters"]["thinking_mode"] = "required"
        with self.assertRaises(AdapterExecutionError):
            check_backend_inputs(app.registry, plan)

    def test_explicit_template_switch_conflicts(self):
        self.write("tokenizer_config.json", {"chat_template": DISABLED})
        self.inputs["thinking_mode"] = "enabled"
        with self.assertRaisesRegex(AdapterError, "forces enable_thinking"):
            dispatch_inputs.check_inputs(self.inputs, {})
        self.inputs["thinking_mode"] = "disabled"
        self.params["thinking_mode"] = "required"
        with self.assertRaisesRegex(AdapterError, "requires thinking"):
            dispatch_inputs.check_inputs(self.inputs, {})

    def test_external_tokenizer_controls_effective_template(self):
        self.write("tokenizer_config.json", {"chat_template": DISABLED})
        external = self.root / "separate"
        external.mkdir()
        self.write("separate/tokenizer.json", {"model": {"type": "BPE"}})
        self.write(
            "separate/tokenizer_config.json",
            {"chat_template": [{"name": "default", "template": MACRO}]},
        )
        self.location["tokenizer_path"] = str(external)
        self.params["thinking_mode"] = "required"
        result = dispatch_inputs.check_inputs(self.inputs, {})
        self.assertTrue(result["facts"]["external_tokenizer"])
        self.assertFalse(result["facts"]["thinking_forced_off"])
        self.assertEqual(result["warnings"][0]["code"], "TOKENIZER_OVERRIDE")
        self.assertNotIn(str(external), json.dumps(self.compare(result["facts"])))
        self.params["chat_template"] = DISABLED
        for operation in (
            impl.plan_preflight,
            impl.plan_start,
            dispatch_inputs.check_inputs,
        ):
            with self.assertRaises(AdapterError):
                operation(self.inputs, {})

    def test_parenthesized_thinking_assignment(self):
        for value in ("(false)", "(  false  )", "(( False ))"):
            self.assertTrue(
                template_traits("{% set enable_thinking = " + value + " %}")[
                    "thinking_forced_off"
                ]
            )

    def test_conditional_default_is_not_forced(self):
        self.assertFalse(
            template_traits(
                "{% if enable_thinking is not defined %}" + DISABLED + "{% endif %}"
            )["thinking_forced_off"]
        )
        self.assertFalse(
            template_traits("{# " + DISABLED + " #}")["thinking_forced_off"]
        )


class NormalizerTests(LocalCheckpoint):
    class ExampleTokenizer:
        backend_tokenizer = SimpleNamespace(normalizer=None)

        def encode(self, text, *, add_special_tokens):
            return {"Respond": [1], " Respond": [2, 1], "\nassistant": [3, 4]}[text]

    def test_loader_probe_and_structured_failure(self):
        self.write("tokenizer_config.json", {"add_prefix_space": True})
        (self.root / "tokenizer.model").write_bytes(b"example")
        payload = {"model_path": str(self.root)}
        loader = MagicMock(return_value=self.ExampleTokenizer())
        with patch.dict(
            sys.modules, {"vllm.tokenizers": SimpleNamespace(get_tokenizer=loader)}
        ):
            with self.assertRaises(preflight.PreflightFailure) as caught:
                preflight._tokenizer_facts(
                    payload, SimpleNamespace(tokenizer=str(self.root))
                )
        loader.assert_called_once()
        self.assertEqual(caught.exception.code, "TOKENIZER_NORMALIZER_MISSING")
        identity = caught.exception.details["tokenizer_identity"]
        self.assertEqual(identity["normalizer_status"], "confirmed_mismatch")
        self.assertEqual(identity["class"], "ExampleTokenizer")
        self.assertIsNone(identity["normalizer"])
        self.assertEqual(identity["probe_ids"], [[1], [3, 4]])

    def test_real_word_level_prepend_changes_probe_ids(self):
        try:
            from tokenizers import Tokenizer, models, normalizers
        except ImportError:
            self.skipTest("optional tokenizers dependency")
        backend = Tokenizer(
            models.WordLevel(
                {"unknown": 0, "Respond": 1, "▁Respond": 2, " Respond": 3},
                unk_token="unknown",
            )
        )
        if not hasattr(backend, "encode"):
            self.skipTest("requires the tokenizers encode API")
        tokenizer = SimpleNamespace(
            backend_tokenizer=backend,
            encode=lambda text, **kwargs: backend.encode(text, **kwargs).ids,
        )
        with self.assertRaises(preflight.PreflightFailure) as failure:
            preflight._tokenizer_identity(tokenizer, check_prefix=True)
        self.assertEqual(
            failure.exception.details["tokenizer_identity"]["probe_ids"][0], [1]
        )
        backend.normalizer = normalizers.Prepend("▁")
        identity = preflight._tokenizer_identity(tokenizer, check_prefix=True)
        self.assertEqual(identity["probe_ids"][0], [2])
        self.assertTrue(identity["normalizer_prepends_marker"])

    def test_prepend_and_equivalent_behavior(self):
        tokenizer = self.ExampleTokenizer()
        tokenizer.backend_tokenizer = SimpleNamespace(
            normalizer=SimpleNamespace(normalize_str=lambda value: "▁" + value)
        )
        identity = preflight._tokenizer_identity(tokenizer, check_prefix=True)
        self.assertTrue(identity["prefix_preserved"])
        tokenizer.backend_tokenizer = None
        tokenizer.convert_ids_to_tokens = lambda ids: ["▁Respond"]
        equivalent = preflight._tokenizer_identity(tokenizer, check_prefix=True)
        self.assertTrue(equivalent["prefix_preserved"])
        self.assertNotEqual(
            self.compare({"tokenizer_identity": identity}),
            self.compare({"tokenizer_identity": equivalent}),
        )

    def test_active_tokenizer_without_sentencepiece_file_and_opt_out(self):
        payload = {"model_path": str(self.root)}
        model = SimpleNamespace(tokenizer=self.ExampleTokenizer())
        for cls in ("GPT2Tokenizer", "RobertaTokenizerFast", "ExampleTokenizer"):
            self.write(
                "tokenizer_config.json",
                {"add_prefix_space": True, "tokenizer_class": cls},
            )
            facts = preflight._tokenizer_facts(payload, model)["tokenizer_identity"]
            self.assertEqual(facts["normalizer_status"], "not_applicable")
            self.assertNotIn("prefix_preserved", facts)
        self.write(
            "tokenizer_config.json",
            {"add_prefix_space": True, "tokenizer_class": "SentencePieceTokenizer"},
        )
        with self.assertRaises(preflight.PreflightFailure):
            preflight._tokenizer_facts(payload, model)
        self.write("tokenizer_config.json", {"add_prefix_space": False})
        self.assertNotIn(
            "prefix_preserved",
            preflight._tokenizer_facts(payload, model)["tokenizer_identity"],
        )

    def test_optional_loader_failures_are_unverified(self):
        self.write(
            "tokenizer_config.json",
            {"add_prefix_space": True, "tokenizer_class": "LlamaTokenizerFast"},
        )
        for exc in (
            ModuleNotFoundError("tokenizers"),
            ValueError("cannot instantiate"),
        ):
            with patch.object(preflight, "_load_tokenizer", side_effect=exc):
                facts = preflight._tokenizer_facts(
                    {"model_path": str(self.root)}, SimpleNamespace()
                )
            self.assertEqual(
                facts["tokenizer_identity"]["normalizer_status"], "unverified"
            )
            self.assertEqual(
                facts["tokenizer_identity"]["probe_error"], type(exc).__name__
            )


class TruncationTests(LocalCheckpoint):
    def test_implicit_context_uses_service_limit_and_warns(self):
        self.write("tokenizer_config.json", {"model_max_length": 32768})
        self.write("tokenizer.json", {"truncation": {"max_length": 8192}})
        checked = dispatch_inputs.check_inputs(self.inputs, {})
        self.assertEqual(checked["warnings"][0]["code"], "TOKENIZER_TRUNCATION_LIMIT")
        self.assertRegex(checked["warnings"][0]["message"], "8192.*4096.*32768")
        argv = impl.plan_start(self.inputs, {})["process"]["argv"]
        self.assertEqual(argv[argv.index("--max-model-len") + 1], "4096")
        payload = json.loads(
            impl.plan_preflight(self.inputs, {})["probes"][1]["process"]["argv"][-1]
        )
        self.assertEqual(payload["max_model_len"], 4096)
        self.assertEqual(payload["rendering"], checked)
        self.params["max_model_len"] = 8192
        self.write("tokenizer.json", {"truncation": {"max_length": 2048}})
        with self.assertRaises(AdapterError) as caught:
            dispatch_inputs.check_inputs(self.inputs, {})
        self.assertEqual(caught.exception.code, "CONFIG_CONFLICT")
        self.assertEqual(
            caught.exception.details["reason"], "TOKENIZER_TRUNCATION_CONFLICT"
        )
        self.assertEqual(caught.exception.details["target_context"], 8192)
        with self.assertRaisesRegex(AdapterError, "2048.*8192"):
            impl.plan_preflight(self.inputs, {})

    def test_implicit_visual_budget_and_explicit_smaller_service(self):
        self.write("tokenizer_config.json", {"model_max_length": 262144})
        self.write("tokenizer.json", {"truncation": {"max_length": 2048}})
        with self.assertRaises(AdapterError) as caught:
            dispatch_inputs.check_inputs(self.inputs, {})
        self.assertEqual(
            caught.exception.details["reason"], "TOKENIZER_TRUNCATION_CONFLICT"
        )
        self.assertEqual(caught.exception.details["target_context"], 4096)
        self.params["max_model_len"] = 2048
        dispatch_inputs.check_inputs(self.inputs, {})
        self.params["max_model_len"] = 2049
        with self.assertRaisesRegex(AdapterError, "2048.*2049"):
            dispatch_inputs.check_inputs(self.inputs, {})

    def test_external_direct_file_text_budget_and_invalid_values(self):
        self.location["tokenizer_path"] = str(self.root / "external.json")
        self.inputs["input_modality"] = "text"
        self.inputs["model"]["context_length"] = 8192
        for value in (None, {"max_length": 8192}, {"max_length": 16384}):
            self.write("external.json", {"truncation": value})
            dispatch_inputs.check_inputs(self.inputs, {})
        for value in (0, True, 2048, "invalid"):
            self.write("external.json", {"truncation": {"max_length": value}})
            with self.assertRaises(AdapterError):
                dispatch_inputs.check_inputs(self.inputs, {})
