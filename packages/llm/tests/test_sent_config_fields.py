"""Each provider declares the generation settings it sends, and the declaration is true.

``LLMProvider.sent_config_fields`` names the :data:`GENERATION_FIELDS` a
provider's requests carry. A field given per call that the provider does not
send is refused by name; one configured is warned about once, at construction.
The declaration is checked here against each provider's own request builder,
so it cannot drift from what is sent.

A second guard holds the other direction: no key a provider builds from its
config is one a caller may also pass as a keyword, which would silently replace
the configured value.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest

from dataknobs_common.exceptions import ValidationError
from dataknobs_llm.llm.base import (
    GENERATION_FIELDS,
    AsyncLLMProvider,
    ConfigOverrideMixin,
    LLMConfig,
)
from dataknobs_llm.llm.providers.anthropic import AnthropicProvider
from dataknobs_llm.llm.providers.bedrock import BedrockProvider
from dataknobs_llm.llm.providers.echo import EchoProvider
from dataknobs_llm.llm.providers.huggingface import HuggingFaceProvider
from dataknobs_llm.llm.providers.ollama import OllamaProvider
from dataknobs_llm.llm.providers.openai import OpenAIProvider

#: A value for each generation field that a request carrying it would show.
_VALUES: dict[str, Any] = {
    "temperature": 0.5,
    "max_tokens": 77,
    "top_p": 0.5,
    "stop_sequences": ["STOP"],
    "seed": 7,
    "presence_penalty": 0.1,
    "frequency_penalty": 0.1,
    "logit_bias": {"50256": -100.0},
    "functions": [{"name": "f", "parameters": {"type": "object"}}],
    "function_call": "auto",
    "user_id": "acct-1",
}

_GUARDRAIL = {"guardrail_identifier": "g", "guardrail_version": "1"}


def _openai(**settings: Any) -> OpenAIProvider:
    return OpenAIProvider(LLMConfig(provider="openai", model="gpt-4o", api_key="k", **settings))


def _anthropic(**settings: Any) -> AnthropicProvider:
    return AnthropicProvider(
        LLMConfig(provider="anthropic", model="claude-sonnet-4-5-20250929", api_key="k", **settings)
    )


def _bedrock(**settings: Any) -> BedrockProvider:
    options = {"model_availability_live": False, **settings.pop("options", {})}
    return BedrockProvider(
        LLMConfig(
            provider="bedrock",
            model="anthropic.claude-sonnet-4-5-20250929-v1:0",
            options=options,
            **settings,
        )
    )


def _ollama(**settings: Any) -> OllamaProvider:
    return OllamaProvider(
        LLMConfig(
            provider="ollama",
            model="llama3.2:3b",
            api_base="http://127.0.0.1:9",
            options={"model_metadata_live": False},
            **settings,
        )
    )


def _huggingface(**settings: Any) -> HuggingFaceProvider:
    return HuggingFaceProvider(
        LLMConfig(provider="huggingface", model="gpt2", api_key="k", **settings)
    )


_FACTORIES: dict[str, Callable[..., AsyncLLMProvider]] = {
    "openai": _openai,
    "anthropic": _anthropic,
    "bedrock": _bedrock,
    "ollama": _ollama,
    "huggingface": _huggingface,
}


def _request(name: str, provider: Any, config: LLMConfig) -> dict[str, Any]:
    """The request the provider's own builder makes from *config*."""
    if name in ("openai", "anthropic"):
        built: dict[str, Any] = provider._build_api_kwargs(config, None)
        return built
    if name == "bedrock":
        converse: dict[str, Any] = provider._build_converse_request("hi", config, None, {})
        return converse
    if name == "ollama":
        payload: dict[str, Any] = provider._build_chat_payload(config, "hi", None, stream=False)
        return payload
    assert name == "huggingface"
    parameters: dict[str, Any] = provider._build_hf_parameters(config)
    return parameters


class TestTheDeclarationIsWhatTheBuilderSends:
    @pytest.mark.parametrize("name", sorted(_FACTORIES))
    @pytest.mark.parametrize("field", sorted(GENERATION_FIELDS))
    def test_a_field_changes_the_request_exactly_when_it_is_declared(
        self, name: str, field: str
    ) -> None:
        provider = _FACTORIES[name]()
        baseline = _request(name, provider, provider.config)
        with_field = _request(name, provider, provider.config.clone(**{field: _VALUES[field]}))
        assert (with_field != baseline) == (field in provider.sent_config_fields), (
            f"{name}: {field} declared sent={field in provider.sent_config_fields}, "
            f"but the request {'changed' if with_field != baseline else 'did not change'}"
        )

    def test_echo_records_every_field(self) -> None:
        assert EchoProvider.sent_config_fields == GENERATION_FIELDS


class TestAFieldTheProviderDoesNotSend:
    @pytest.mark.parametrize(
        ("name", "field"),
        [
            ("anthropic", "seed"),
            ("bedrock", "seed"),
            ("bedrock", "presence_penalty"),
            ("huggingface", "stop_sequences"),
            ("ollama", "logit_bias"),
            ("anthropic", "user_id"),
        ],
    )
    async def test_is_refused_per_call_as_a_keyword_or_an_override(
        self, name: str, field: str
    ) -> None:
        provider = _FACTORIES[name]()
        assert isinstance(provider, ConfigOverrideMixin)
        given = {field: _VALUES[field]}
        for overrides, keywords in ((None, given), (given, {})):
            with pytest.raises(ValidationError, match=f"does not send {field}"):
                provider._resolve_call(overrides, keywords)

    async def test_is_refused_through_a_preset(self) -> None:
        provider = _bedrock()
        ConfigOverrideMixin.register_preset("seeded-for-test", {"seed": 7})
        try:
            with pytest.raises(ValidationError, match="does not send seed"):
                provider._resolve_call({"preset": "seeded-for-test"}, {})
        finally:
            ConfigOverrideMixin._override_presets.pop("seeded-for-test", None)

    def test_a_field_set_to_none_per_call_is_not_refused(self) -> None:
        provider = _bedrock()
        config, _ = provider._resolve_call({"seed": None}, {})
        assert config.seed is None

    @pytest.mark.parametrize("name", ["openai"])
    def test_one_the_provider_sends_is_applied(self, name: str) -> None:
        provider = _FACTORIES[name]()
        config, _ = provider._resolve_call(None, {"seed": 7, "user_id": "u"})
        assert (config.seed, config.user_id) == (7, "u")

    def test_configured_is_warned_about_once_at_construction(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="dataknobs_llm.llm.base"):
            provider = _bedrock(seed=7, presence_penalty=0.1, temperature=0.2)
            provider._resolve_call(None, {"temperature": 0.3})
        lines = [r.getMessage() for r in caplog.records if "does not send" in r.getMessage()]
        assert lines == [
            "BedrockProvider does not send LLMConfig.presence_penalty; the configured "
            "value is ignored",
            "BedrockProvider does not send LLMConfig.seed; the configured value is ignored",
        ]


class TestAConfiguredKeyCannotBeReplacedByAKeyword:
    """Every key built from a fully populated config is outside what a keyword may set."""

    @pytest.mark.parametrize("name", sorted(_FACTORIES))
    def test_no_built_key_is_placeable(self, name: str) -> None:
        settings = {f: _VALUES[f] for f in _FACTORIES[name]().sent_config_fields}
        if name == "bedrock":
            settings["options"] = dict(_GUARDRAIL)
        provider = _FACTORIES[name](**settings, system_prompt="be brief")
        request = _request(name, provider, provider.config)
        # A caller's ``extra_body`` is merged with the built one, under its own
        # check (TestACallersVendorPayload), rather than replacing it.
        built = (set(request) - {"extra_body"}) | set(request.get("extra_body", {}))
        if name == "bedrock":
            assert "guardrailConfig" in request, "the fixture must build a guardrail"
        assert not built & provider._placeable_wire_kwargs()

    def test_a_guardrail_keyword_is_refused(self) -> None:
        provider = _bedrock(options=dict(_GUARDRAIL))
        with pytest.raises(ValidationError, match="guardrailConfig"):
            provider._resolve_call(None, {"guardrailConfig": {"guardrailIdentifier": "x"}})

    def test_a_user_keyword_names_user_id(self) -> None:
        provider = _openai(user_id="configured")
        with pytest.raises(ValidationError, match="'user' is the config field 'user_id'"):
            provider._resolve_call(None, {"user": "other"})


class TestACallersVendorPayload:
    """``extra_body`` / ``additionalModelRequestFields`` add fields; they cannot replace one."""

    @pytest.mark.parametrize("key", ["temperature", "max_tokens", "max_completion_tokens"])
    def test_openai_extra_body_cannot_carry_a_built_field(self, key: str) -> None:
        provider = _openai(temperature=0.2)
        config, wire = provider._resolve_call(None, {"extra_body": {key: 1}})
        with pytest.raises(ValidationError, match=f"extra_body cannot carry {key}"):
            provider._build_api_kwargs(config, wire)

    def test_openai_extra_body_may_add_a_field(self) -> None:
        provider = _openai(temperature=0.2)
        config, wire = provider._resolve_call(None, {"extra_body": {"vendor_flag": True}})
        request = provider._build_api_kwargs(config, wire)
        assert request["extra_body"] == {"vendor_flag": True}
        assert request["temperature"] == 0.2

    @pytest.mark.parametrize("key", ["temperature", "max_tokens", "maxTokens", "stop_sequences"])
    def test_bedrock_model_fields_cannot_carry_an_inference_setting(self, key: str) -> None:
        provider = _bedrock(temperature=0.2)
        config, wire = provider._resolve_call(None, {"additionalModelRequestFields": {key: 1}})
        with pytest.raises(
            ValidationError, match=f"additionalModelRequestFields cannot carry {key}"
        ):
            provider._build_converse_request("hi", config, None, wire)


class TestSmallerKeywordRules:
    def test_preset_is_a_keyword_as_it_is_an_override(self) -> None:
        provider = _openai()
        ConfigOverrideMixin.register_preset("cool-for-test", {"temperature": 0.1})
        try:
            config, wire = provider._resolve_call(None, {"preset": "cool-for-test"})
        finally:
            ConfigOverrideMixin._override_presets.pop("cool-for-test", None)
        assert (config.temperature, wire) == (0.1, {})

    def test_a_response_format_dict_off_openai_points_at_response_schema(self) -> None:
        provider = _anthropic()
        with pytest.raises(ValidationError, match="set response_schema"):
            provider._resolve_call(None, {"response_format": {"type": "json_object"}})
