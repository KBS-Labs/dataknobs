"""Ollama's runtime options: forwarded from a measured list, or refused by name.

Ollama answers an unknown option with success and a line in its own log, so a
misspelt or retired option (``mirostat``, ``tfs_z``) does nothing and nobody is
told. The provider forwards the options the server accepts, refuses one that
duplicates an ``LLMConfig`` field, tolerates one another provider reads, and
refuses any other by name.

Driven through the real ``OllamaProvider`` against a local server answering as
Ollama does (``_vendor_wire_server``). ``test_ollama_options_live.py`` checks
the list against a real server.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

import pytest

from dataknobs_common.exceptions import ValidationError
from dataknobs_llm.llm.base import LLMConfig
from dataknobs_llm.llm.providers.ollama import (
    _OLLAMA_CONFIG_DERIVED_OPTIONS,
    _OLLAMA_RUNTIME_OPTIONS,
    OllamaProvider,
)

from _vendor_wire_server import VendorWireServer, start_vendor_wire_server


@pytest.fixture
async def wire() -> AsyncIterator[VendorWireServer]:
    server = await start_vendor_wire_server()
    try:
        yield server
    finally:
        await server.server.close()


def _config(wire: VendorWireServer, **settings: Any) -> LLMConfig:
    options = {"model_metadata_live": False, **settings.pop("options", {})}
    return LLMConfig(
        provider="ollama",
        model="llama3.2:3b",
        api_base=wire.base_url,
        options=options,
        **settings,
    )


async def _sent_options(wire: VendorWireServer, **settings: Any) -> dict[str, Any]:
    call = settings.pop("call", {})
    provider = OllamaProvider(_config(wire, **settings))
    await provider.initialize()
    try:
        await provider.complete("hi", **call)
    finally:
        await provider.close()
    options: dict[str, Any] = wire.last.body["options"]
    return options


class TestRuntimeOptionsAreForwarded:
    @pytest.mark.parametrize(
        ("key", "value"),
        [("top_k", 20), ("repeat_penalty", 1.1), ("min_p", 0.05), ("num_thread", 4)],
    )
    async def test_configured(self, wire: VendorWireServer, key: str, value: Any) -> None:
        assert (await _sent_options(wire, options={key: value}))[key] == value

    async def test_per_call(self, wire: VendorWireServer) -> None:
        sent = await _sent_options(wire, call={"config_overrides": {"options": {"top_k": 7}}})
        assert sent["top_k"] == 7

    async def test_the_penalty_fields_are_sent_from_the_config(
        self, wire: VendorWireServer
    ) -> None:
        sent = await _sent_options(wire, presence_penalty=0.5, frequency_penalty=0.25)
        assert (sent["presence_penalty"], sent["frequency_penalty"]) == (0.5, 0.25)

    def test_the_list_is_the_measured_set_less_the_config_derived_names(self) -> None:
        assert _OLLAMA_RUNTIME_OPTIONS.isdisjoint(_OLLAMA_CONFIG_DERIVED_OPTIONS)
        assert "num_ctx" not in _OLLAMA_RUNTIME_OPTIONS
        assert {"mirostat", "tfs_z", "penalize_newline"}.isdisjoint(_OLLAMA_RUNTIME_OPTIONS)


class TestAnOptionsKeyOllamaWouldIgnore:
    @pytest.mark.parametrize(
        ("key", "field"),
        [("temperature", "temperature"), ("num_predict", "max_tokens"), ("stop", "stop_sequences")],
    )
    def test_a_config_derived_name_is_refused_naming_the_field(
        self, wire: VendorWireServer, key: str, field: str
    ) -> None:
        with pytest.raises(ValidationError, match=rf"LLMConfig\.{field}"):
            OllamaProvider(_config(wire, options={key: 1}))

    def test_an_unknown_key_is_refused_with_the_closest_match(self, wire: VendorWireServer) -> None:
        with pytest.raises(ValidationError, match=r"'top_kk'.*Did you mean 'top_k'"):
            OllamaProvider(_config(wire, options={"top_kk": 5}))

    def test_a_retired_option_is_refused(self, wire: VendorWireServer) -> None:
        with pytest.raises(ValidationError, match="mirostat"):
            OllamaProvider(_config(wire, options={"mirostat": 1}))

    async def test_per_call_too(self, wire: VendorWireServer) -> None:
        provider = OllamaProvider(_config(wire))
        await provider.initialize()
        try:
            with pytest.raises(ValidationError, match="top_kk"):
                await provider.complete("hi", options={"top_kk": 5})
        finally:
            await provider.close()
        assert wire.requests == []

    async def test_on_a_call_with_no_override(self, wire: VendorWireServer) -> None:
        """Every call's options are checked, not only those an override replaced.

        The configured options are the same object a call with no override
        sends, so a key added to them after construction reaches the request
        unless the call checks them itself.
        """
        provider = OllamaProvider(_config(wire))
        await provider.initialize()
        provider.config.options["top_kk"] = 5
        try:
            with pytest.raises(ValidationError, match="top_kk"):
                await provider.complete("hi")
        finally:
            await provider.close()
        assert wire.requests == []

    async def test_another_provider_s_key_is_tolerated_and_logged_once(
        self, wire: VendorWireServer, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="dataknobs_llm.llm.providers.ollama"):
            provider = OllamaProvider(_config(wire, options={"system_message_policy": "merge"}))
            await provider.initialize()
            try:
                await provider.complete("hi", temperature=0.1)
                await provider.complete("hi", temperature=0.2)
            finally:
                await provider.close()
        lines = [r for r in caplog.records if "system_message_policy" in r.getMessage()]
        assert len(lines) == 1
        assert "anthropic" in lines[0].getMessage()
        assert "system_message_policy" not in wire.last.body["options"]

    def test_ollama_s_own_keys_are_accepted(self, wire: VendorWireServer) -> None:
        OllamaProvider(_config(wire, options={"think": False, "num_ctx": 4096}))


class TestAWronglyTypedOption:
    async def test_is_a_validation_error(self, wire: VendorWireServer) -> None:
        wire.refusals.append((500, {"error": 'option "top_k" must be of type integer'}))
        provider = OllamaProvider(_config(wire, options={"top_k": "many"}))
        await provider.initialize()
        try:
            with pytest.raises(ValidationError, match=r"'top_k'.*integer"):
                await provider.complete("hi")
        finally:
            await provider.close()
