"""A per-call keyword argument means one thing on every provider.

A keyword to ``complete`` / ``stream_complete`` that names a config field is a
per-call config override, applied through the same path ``config_overrides``
takes. Any other keyword is placed where the vendor's API takes it, or refused
by name before any request. Echo applies the same gate, so a test on Echo
refuses what production refuses.

Driven through the real providers against a local server that answers as each
vendor does (``_vendor_wire_server``), so the OpenAI and Anthropic requests go
through the real SDKs: an argument an SDK does not take raises there, as it
would against the vendor.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import botocore.session
import botocore.validate
import pytest

from dataknobs_common.exceptions import ValidationError
from dataknobs_llm.llm.base import (
    AsyncLLMProvider,
    ConfigOverrideMixin,
    LLMConfig,
)
from dataknobs_llm.llm.providers import anthropic as anthropic_module
from dataknobs_llm.llm.providers.anthropic import AnthropicProvider
from dataknobs_llm.llm.providers.bedrock import BedrockProvider
from dataknobs_llm.llm.providers.echo import EchoProvider
from dataknobs_llm.llm.providers.huggingface import HuggingFaceProvider
from dataknobs_llm.llm.providers.ollama import OllamaProvider
from dataknobs_llm.llm.providers.openai import OpenAIProvider

from _anthropic_stubs import as_sent
from _vendor_wire_server import VendorWireServer, start_vendor_wire_server

PROVIDERS = ["openai", "anthropic", "bedrock", "ollama", "huggingface", "echo"]

#: A Claude model that still takes ``temperature`` (the Claude 5 family does not).
_CLAUDE = "claude-sonnet-4-5-20250929"
_BEDROCK_CLAUDE = "anthropic.claude-sonnet-4-5-20250929-v1:0"


@pytest.fixture(autouse=True)
def _clear_discovered_rejections() -> Iterator[None]:
    """A 400 that names a param is remembered per model for the process; forget it."""
    anthropic_module._DISCOVERED_REJECTED_PARAMS.clear()
    yield
    anthropic_module._DISCOVERED_REJECTED_PARAMS.clear()


@pytest.fixture
async def wire() -> AsyncIterator[VendorWireServer]:
    server = await start_vendor_wire_server()
    try:
        yield server
    finally:
        await server.server.close()


@pytest.fixture
def runtime_configs() -> Iterator[list[LLMConfig]]:
    """Every runtime config a provider resolved, through the override callbacks."""
    seen: list[LLMConfig] = []

    def record(_provider: Any, _overrides: dict[str, Any], config: LLMConfig) -> None:
        seen.append(config)

    ConfigOverrideMixin.on_override_applied(record)
    try:
        yield seen
    finally:
        ConfigOverrideMixin._override_callbacks.remove(record)


def _config(name: str, wire: VendorWireServer, **settings: Any) -> LLMConfig:
    options = dict(settings.pop("options", {}))
    base = wire.base_url
    if name == "openai":
        return LLMConfig(
            provider="openai",
            model="gpt-4o",
            api_key="k",
            api_base=f"{base}/v1",
            options=options,
            **settings,
        )
    if name == "anthropic":
        options.setdefault("model_limits_dynamic", False)
        return LLMConfig(
            provider="anthropic",
            model=_CLAUDE,
            api_key="k",
            api_base=base,
            options=options,
            **settings,
        )
    if name == "bedrock":
        options.update(
            endpoint_url=base,
            region_name="us-east-1",
            aws_access_key_id="x",
            aws_secret_access_key="y",
            model_availability_live=False,
        )
        return LLMConfig(provider="bedrock", model=_BEDROCK_CLAUDE, options=options, **settings)
    if name == "ollama":
        options.setdefault("model_metadata_live", False)
        return LLMConfig(
            provider="ollama", model="llama3.2:3b", api_base=base, options=options, **settings
        )
    if name == "huggingface":
        return LLMConfig(
            provider="huggingface",
            model="gpt2",
            api_key="k",
            api_base=f"{base}/hf",
            options=options,
            **settings,
        )
    assert name == "echo"
    return LLMConfig(provider="echo", model="echo", options=options, **settings)


_CLASSES: dict[str, Callable[[LLMConfig], AsyncLLMProvider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "bedrock": BedrockProvider,
    "ollama": OllamaProvider,
    "huggingface": HuggingFaceProvider,
    "echo": EchoProvider,
}


async def _provider(name: str, wire: VendorWireServer, **settings: Any) -> AsyncLLMProvider:
    provider = _CLASSES[name](_config(name, wire, **settings))
    await provider.initialize()
    return provider


async def _call(provider: AsyncLLMProvider, *, stream: bool, **kwargs: Any) -> None:
    if stream:
        async for _ in provider.stream_complete("hi", **kwargs):
            pass
    else:
        await provider.complete("hi", **kwargs)


def _sent_generation(name: str, body: dict[str, Any]) -> dict[str, Any]:
    """The temperature and token budget a request carried, by canonical name."""
    if name == "openai":
        budget = body.get("max_tokens", body.get("max_completion_tokens"))
        return {"temperature": body.get("temperature"), "max_tokens": budget}
    if name == "anthropic":
        return {"temperature": body.get("temperature"), "max_tokens": body.get("max_tokens")}
    if name == "bedrock":
        inference = body.get("inferenceConfig", {})
        return {
            "temperature": inference.get("temperature"),
            "max_tokens": inference.get("maxTokens"),
        }
    if name == "ollama":
        options = body.get("options", {})
        return {"temperature": options.get("temperature"), "max_tokens": options.get("num_predict")}
    assert name == "huggingface"
    parameters = body.get("parameters", {})
    return {
        "temperature": parameters.get("temperature"),
        "max_tokens": parameters.get("max_new_tokens"),
    }


def _modes(name: str) -> list[bool]:
    # Bedrock's converse_stream is not served locally: test 7 checks its request.
    return [False] if name == "bedrock" else [False, True]


_CASES = [(name, stream) for name in PROVIDERS if name != "echo" for stream in _modes(name)]


class TestAConfigFieldKeywordIsAppliedEverywhere:
    @pytest.mark.parametrize(("name", "stream"), _CASES)
    async def test_temperature_and_max_tokens_reach_the_request(
        self, wire: VendorWireServer, name: str, stream: bool
    ) -> None:
        provider = await _provider(name, wire)
        try:
            await _call(provider, stream=stream, temperature=0.2, max_tokens=50)
        finally:
            await provider.close()
        assert _sent_generation(name, wire.last.body) == {"temperature": 0.2, "max_tokens": 50}

    async def test_echo_applies_them_to_its_runtime_config(
        self, wire: VendorWireServer, runtime_configs: list[LLMConfig]
    ) -> None:
        provider = await _provider("echo", wire)
        await provider.complete("hi", temperature=0.2, max_tokens=50)
        assert (runtime_configs[-1].temperature, runtime_configs[-1].max_tokens) == (0.2, 50)

    @pytest.mark.parametrize("name", PROVIDERS)
    async def test_an_options_keyword_merges_as_config_overrides_does(
        self, wire: VendorWireServer, runtime_configs: list[LLMConfig], name: str
    ) -> None:
        provider = await _provider(name, wire, options={"embedding_dim": 8})
        try:
            await provider.complete("hi", options={"embedding_window": 4})
        finally:
            await provider.close()
        assert runtime_configs, "the options keyword was not applied as an override"
        options = runtime_configs[-1].options
        assert options["embedding_dim"] == 8
        assert options["embedding_window"] == 4
        if wire.requests:
            assert "options" not in wire.last.body or name == "ollama"


class TestAKeywordAndAnOverrideThatDisagree:
    @pytest.mark.parametrize("name", PROVIDERS)
    async def test_are_refused_by_name(self, wire: VendorWireServer, name: str) -> None:
        provider = await _provider(name, wire)
        try:
            with pytest.raises(ValidationError, match="temperature"):
                await provider.complete(
                    "hi", config_overrides={"temperature": 0.5}, temperature=0.2
                )
        finally:
            await provider.close()
        assert wire.requests == []

    async def test_the_same_value_is_accepted(self, wire: VendorWireServer) -> None:
        provider = await _provider("openai", wire)
        try:
            await provider.complete("hi", config_overrides={"temperature": 0.5}, temperature=0.5)
        finally:
            await provider.close()
        assert wire.last.body["temperature"] == 0.5


class TestAKeywordNoProviderCanSend:
    @pytest.mark.parametrize(("name", "stream"), [(n, s) for n in PROVIDERS for s in (False, True)])
    async def test_is_refused_by_name_before_any_request(
        self, wire: VendorWireServer, name: str, stream: bool
    ) -> None:
        provider = await _provider(name, wire)
        try:
            with pytest.raises(ValidationError, match="frobnicate") as caught:
                await _call(provider, stream=stream, frobnicate=1)
        finally:
            await provider.close()
        assert type(provider).__name__ in str(caught.value)
        assert wire.requests == []


_PLACEABLE: list[tuple[str, str, Any, Callable[[dict[str, Any]], Any]]] = [
    ("openai", "n", 2, lambda body: body.get("n")),
    ("anthropic", "metadata", {"user_id": "u"}, lambda body: body.get("metadata")),
    (
        "bedrock",
        "additionalModelRequestFields",
        {"top_k": 5},
        lambda body: body.get("additionalModelRequestFields"),
    ),
    ("ollama", "keep_alive", "5m", lambda body: body.get("keep_alive")),
]


class TestAKeywordTheVendorTakes:
    @pytest.mark.parametrize(("name", "key", "value", "read"), _PLACEABLE)
    async def test_reaches_the_request(
        self,
        wire: VendorWireServer,
        name: str,
        key: str,
        value: Any,
        read: Callable[[dict[str, Any]], Any],
    ) -> None:
        provider = await _provider(name, wire)
        try:
            await provider.complete("hi", **{key: value})
        finally:
            await provider.close()
        assert read(wire.last.body) == value


class TestResponseFormatIsDecidedByType:
    @pytest.mark.parametrize("name", PROVIDERS)
    async def test_a_string_is_the_config_field(
        self, wire: VendorWireServer, runtime_configs: list[LLMConfig], name: str
    ) -> None:
        provider = await _provider(name, wire)
        try:
            await provider.complete("hi", response_format="json")
        finally:
            await provider.close()
        assert runtime_configs[-1].response_format == "json"

    async def test_a_dict_reaches_openai(self, wire: VendorWireServer) -> None:
        provider = await _provider("openai", wire)
        try:
            await provider.complete("hi", response_format={"type": "json_object"})
        finally:
            await provider.close()
        assert wire.last.body["response_format"] == {"type": "json_object"}

    @pytest.mark.parametrize("name", [n for n in PROVIDERS if n != "openai"])
    async def test_a_dict_is_refused_elsewhere(self, wire: VendorWireServer, name: str) -> None:
        provider = await _provider(name, wire)
        try:
            with pytest.raises(ValidationError, match="response_format"):
                await provider.complete("hi", response_format={"type": "json_object"})
        finally:
            await provider.close()
        assert wire.requests == []


class TestBedrockPlacesWhatConverseTakes:
    """Checked against botocore's own input shapes, which the real client applies."""

    @pytest.mark.parametrize("operation", ["Converse", "ConverseStream"])
    def test_a_folded_request_passes_botocore_validation(self, operation: str) -> None:
        provider = BedrockProvider(
            LLMConfig(
                provider="bedrock",
                model=_BEDROCK_CLAUDE,
                options={"model_availability_live": False},
            )
        )
        config, wire_extra = provider._resolve_call(None, {"temperature": 0.7, "max_tokens": 1000})
        request = provider._build_converse_request("hi", config, None, wire_extra)
        shape = (
            botocore.session.get_session()
            .get_service_model("bedrock-runtime")
            .operation_model(operation)
            .input_shape
        )
        botocore.validate.validate_parameters(request, shape)
        assert request["inferenceConfig"] == {"temperature": 0.7, "maxTokens": 1000}


class TestAnthropicSendsWhatItsSdkHasNoArgumentFor:
    """The SDK takes no ``temperature`` / ``top_p`` argument; the API still reads them."""

    def test_the_shared_stand_in_refuses_what_the_sdk_refuses(self) -> None:
        """Positive control: the stand-in the other Anthropic tests use binds the real signature."""
        request = {"model": "m", "max_tokens": 1, "messages": []}
        with pytest.raises(TypeError, match="temperature"):
            as_sent("create", {**request, "temperature": 0.2})
        assert (
            as_sent("create", {**request, "extra_body": {"temperature": 0.2}})["temperature"] == 0.2
        )

    @pytest.mark.parametrize("stream", [False, True])
    async def test_a_configured_temperature_reaches_the_api(
        self, wire: VendorWireServer, stream: bool
    ) -> None:
        provider = await _provider("anthropic", wire, temperature=0.3, top_p=0.9)
        try:
            await _call(provider, stream=stream)
        finally:
            await provider.close()
        assert (wire.last.body["temperature"], wire.last.body["top_p"]) == (0.3, 0.9)

    async def test_a_rejected_temperature_is_still_dropped_and_retried(
        self, wire: VendorWireServer
    ) -> None:
        wire.refusals.append(
            (
                400,
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "temperature is not supported for this model",
                    },
                },
            )
        )
        provider = await _provider("anthropic", wire, temperature=0.3)
        try:
            await provider.complete("hi")
        finally:
            await provider.close()
        assert [("temperature" in r.body) for r in wire.requests] == [True, False]


class TestTheFoldHasOneHome:
    """A builder called with a config field in ``extra`` was called around ``_resolve_call``."""

    def test_a_config_field_in_extra_is_refused(self) -> None:
        provider = OpenAIProvider(LLMConfig(provider="openai", model="gpt-4o"))
        with pytest.raises(ValidationError, match="max_tokens"):
            provider._build_api_kwargs(provider.config, {"max_tokens": 5})


class TestAResponseFormatStringOutsideTheConfigsValues:
    """``response_format`` holds ``"text"`` or ``"json"``; any other string is refused."""

    def test_is_refused_where_the_config_is_built(self) -> None:
        with pytest.raises(ValidationError, match="response_format") as caught:
            LLMConfig(provider="echo", model="m", response_format="json_object")
        assert "response_schema" in str(caught.value)

    @pytest.mark.parametrize("name", PROVIDERS)
    async def test_is_refused_as_a_keyword_before_any_request(
        self, wire: VendorWireServer, name: str
    ) -> None:
        provider = await _provider(name, wire)
        try:
            with pytest.raises(ValidationError, match="json_object"):
                await provider.complete("hi", response_format="json_object")
        finally:
            await provider.close()
        assert wire.requests == []


class TestARefusedVendorSpellingOfAConfigField:
    """The refusal names the config field the setting is held under."""

    @pytest.mark.parametrize(
        ("name", "key", "value", "field"),
        [
            ("openai", "stop", ["END"], "stop_sequences"),
            ("ollama", "num_predict", 5, "max_tokens"),
            ("anthropic", "system", "be brief", "system_prompt"),
        ],
    )
    async def test_names_the_field(
        self, wire: VendorWireServer, name: str, key: str, value: Any, field: str
    ) -> None:
        provider = await _provider(name, wire)
        try:
            with pytest.raises(ValidationError, match=f"'{key}' is the config field '{field}'"):
                await provider.complete("hi", **{key: value})
        finally:
            await provider.close()
        assert wire.requests == []

    async def test_says_how_to_set_one_the_call_cannot_change(self, wire: VendorWireServer) -> None:
        provider = await _provider("anthropic", wire)
        try:
            with pytest.raises(ValidationError, match="send a message with role 'system'"):
                await provider.complete("hi", system="be brief")
        finally:
            await provider.close()


class TestAConfigFieldOneCallCannotChange:
    """A config field outside the per-call overrides is refused as a config field."""

    @pytest.mark.parametrize("name", ["anthropic", "ollama", "openai"])
    async def test_is_named_as_set_when_the_provider_is_built(
        self, wire: VendorWireServer, name: str
    ) -> None:
        provider = await _provider(name, wire)
        try:
            with pytest.raises(ValidationError) as caught:
                await provider.complete("hi", system_prompt="be brief")
        finally:
            await provider.close()
        message = str(caught.value)
        assert "'system_prompt' is a config field, set when the provider is built" in message
        assert "send a message with role 'system'" in message
        assert "not a config field" not in message
        assert wire.requests == []


class TestACallersAnthropicExtraBody:
    """A caller's ``extra_body`` adds fields; it cannot replace one the request builds."""

    async def test_none_sends_no_extra_field(self, wire: VendorWireServer) -> None:
        provider = await _provider("anthropic", wire, temperature=0.3)
        try:
            await provider.complete("hi", extra_body=None)
        finally:
            await provider.close()
        assert wire.last.body["temperature"] == 0.3

    async def test_a_non_mapping_is_refused_by_name(self, wire: VendorWireServer) -> None:
        provider = await _provider("anthropic", wire)
        try:
            with pytest.raises(ValidationError, match="extra_body must be a mapping"):
                await provider.complete("hi", extra_body=["temperature"])
        finally:
            await provider.close()
        assert wire.requests == []

    @pytest.mark.parametrize("key", ["temperature", "max_tokens", "metadata"])
    async def test_a_field_the_request_builds_or_takes_is_refused(
        self, wire: VendorWireServer, key: str
    ) -> None:
        provider = await _provider("anthropic", wire, temperature=0.3)
        try:
            with pytest.raises(ValidationError, match=f"extra_body cannot carry {key}"):
                await provider.complete("hi", extra_body={key: 0.9})
        finally:
            await provider.close()
        assert wire.requests == []

    @pytest.mark.parametrize("stream", [False, True])
    async def test_another_field_is_sent_beside_the_built_ones(
        self, wire: VendorWireServer, stream: bool
    ) -> None:
        provider = await _provider("anthropic", wire, temperature=0.3)
        try:
            await _call(provider, stream=stream, extra_body={"vendor_preview_flag": True})
        finally:
            await provider.close()
        assert wire.last.body["vendor_preview_flag"] is True
        assert wire.last.body["temperature"] == 0.3


class TestAResponseFormatDroppedForASchema:
    async def test_is_warned_about_once(
        self, wire: VendorWireServer, caplog: pytest.LogCaptureFixture
    ) -> None:
        schema = {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
            "additionalProperties": False,
        }
        provider = await _provider("openai", wire, response_schema=schema)
        try:
            with caplog.at_level("WARNING"):
                await provider.complete("hi", response_format={"type": "json_object"})
        finally:
            await provider.close()
        dropped = [
            r for r in caplog.records if "dropping the per-call response_format" in r.message
        ]
        assert len(dropped) == 1
        assert wire.last.body["response_format"]["type"] == "json_schema"


class TestARefusalUnderExtendedThinking:
    """With thinking on, a refused ``temperature`` is that request's alone."""

    async def test_is_retried_without_being_remembered_for_the_model(
        self, wire: VendorWireServer
    ) -> None:
        wire.refusals.append(
            (
                400,
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "temperature may only be set to 1 when thinking is enabled",
                    },
                },
            )
        )
        provider = await _provider("anthropic", wire, temperature=0.3)
        try:
            await provider.complete("hi", thinking={"type": "enabled", "budget_tokens": 1024})
            await provider.complete("hi")
        finally:
            await provider.close()
        assert [r.body.get("temperature") for r in wire.requests] == [0.3, None, 0.3]

    async def test_but_one_with_thinking_disabled_is_remembered(
        self, wire: VendorWireServer
    ) -> None:
        wire.refusals.append(
            (
                400,
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "temperature is not supported for this model",
                    },
                },
            )
        )
        provider = await _provider("anthropic", wire, temperature=0.3)
        try:
            await provider.complete("hi", thinking={"type": "disabled"})
            await provider.complete("hi")
        finally:
            await provider.close()
        assert [r.body.get("temperature") for r in wire.requests] == [0.3, None, None]
