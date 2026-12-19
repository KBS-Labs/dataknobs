"""Ollama's ``think`` is sent as given, or refused before the request.

``/api/show`` says which ``think`` values a model takes and what it does when
none is sent. The provider reports that (``get_thinking()``, and
``ModelCapability.THINKING``), and refuses by name a value the model does not
take. What the server has not said is not refused: the value is sent, and the
server decides.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from dataknobs_common.exceptions import ValidationError
from dataknobs_common.testing import requires_ollama_model
from dataknobs_llm.llm import ModelThinking
from dataknobs_llm.llm.base import LLMConfig, ModelCapability
from dataknobs_llm.llm.providers.ollama import OllamaProvider

from _vendor_wire_server import VendorWireServer, start_vendor_wire_server

#: What ``/api/show`` answers, as Ollama 0.40.11 sends it.
SHOWN: dict[str, dict[str, Any]] = {
    "switchable:1b": {
        "capabilities": ["completion", "thinking"],
        "thinking": {"values": [False, True], "default": True},
    },
    "levels:1b": {
        "capabilities": ["completion", "thinking"],
        "thinking": {"values": ["low", "medium", "high"], "default": "medium"},
    },
    "always:1b": {
        "capabilities": ["completion", "thinking"],
        "thinking": {"values": [True], "default": True},
    },
    "never:1b": {
        "capabilities": ["completion"],
        "thinking": {"values": [False], "default": False},
    },
    # A server, or a model, with no ``thinking`` entry.
    "plain:1b": {"capabilities": ["completion"]},
    "undescribed:1b": {"capabilities": ["completion", "thinking"]},
    "unreported:1b": {},
}


@pytest.fixture
async def wire() -> AsyncIterator[VendorWireServer]:
    server = await start_vendor_wire_server()
    server.ollama_show = SHOWN
    server.ollama_tags = [{"name": name} for name in SHOWN]
    try:
        yield server
    finally:
        await server.server.close()


def _config(wire: VendorWireServer, model: str, **options: Any) -> LLMConfig:
    return LLMConfig(provider="ollama", model=model, api_base=wire.base_url, options=options)


def _chats(wire: VendorWireServer) -> list[dict[str, Any]]:
    return [request.body for request in wire.requests if request.path == "/api/chat"]


async def _ask(config: LLMConfig, **kwargs: Any) -> None:
    async with OllamaProvider(config) as provider:
        await provider.complete("hi", **kwargs)


class TestWhatTheServerReports:
    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("switchable:1b", ModelThinking(values=(False, True), default=True)),
            ("levels:1b", ModelThinking(values=("low", "medium", "high"), default="medium")),
            ("always:1b", ModelThinking(values=(True,), default=True)),
            ("never:1b", ModelThinking(values=(False,), default=False)),
            # No entry, but the capabilities say it does not think.
            ("plain:1b", ModelThinking(values=(False,), default=False)),
            # It thinks, and nothing says how it is controlled.
            ("undescribed:1b", ModelThinking()),
            ("unreported:1b", None),
        ],
    )
    async def test_get_thinking(
        self, model: str, expected: ModelThinking | None, wire: VendorWireServer
    ) -> None:
        async with OllamaProvider(_config(wire, model)) as provider:
            assert provider.get_thinking() is None
            await provider.refresh_model_metadata()
            assert provider.get_thinking() == expected

    async def test_the_capability(self, wire: VendorWireServer) -> None:
        async with OllamaProvider(_config(wire, "switchable:1b")) as provider:
            await provider.refresh_model_metadata()
            assert ModelCapability.THINKING in provider.get_capabilities()
        async with OllamaProvider(_config(wire, "plain:1b")) as provider:
            await provider.refresh_model_metadata()
            assert ModelCapability.THINKING not in provider.get_capabilities()

    async def test_a_sibling_does_not_answer(self, wire: VendorWireServer) -> None:
        async with OllamaProvider(_config(wire, "switchable:1b")) as provider:
            await provider.refresh_model_metadata()
            assert provider.get_thinking("switchable:70b") is None

    @pytest.mark.parametrize(
        "malformed",
        [
            "yes",
            {},
            {"values": "low"},
            {"values": []},
            {"values": [1]},
            {"values": [""]},
            {"values": [" "]},
            {"values": [False, None]},
        ],
    )
    async def test_a_malformed_entry_is_unknown(
        self, malformed: Any, wire: VendorWireServer
    ) -> None:
        shown = {"capabilities": ["completion", "thinking"], "thinking": malformed}
        wire.ollama_show = {"switchable:1b": shown}
        async with OllamaProvider(_config(wire, "switchable:1b")) as provider:
            await provider.refresh_model_metadata()
            assert provider.get_thinking() == ModelThinking()

    async def test_an_override_pins_it(self, wire: VendorWireServer) -> None:
        config = _config(wire, "plain:1b").clone(
            model_profile_overrides={"thinking": {"values": ["low"], "default": "low"}}
        )
        async with OllamaProvider(config) as provider:
            await provider.refresh_model_metadata()
            assert provider.get_thinking() == ModelThinking(values=("low",), default="low")


class TestWhatIsSent:
    @pytest.mark.parametrize(
        ("model", "think"),
        [
            ("switchable:1b", True),
            ("switchable:1b", False),
            ("levels:1b", "low"),
            # ``true`` asks a model that thinks by level to think.
            ("levels:1b", True),
            ("always:1b", True),
            # ``false`` is accepted on every model, even one that always thinks.
            ("always:1b", False),
            ("levels:1b", False),
            ("never:1b", False),
            ("plain:1b", False),
            # Not reported, so not refused.
            ("undescribed:1b", "minimal"),
            ("unreported:1b", True),
        ],
    )
    async def test_a_value_the_model_takes_is_sent_as_given(
        self, model: str, think: bool | str, wire: VendorWireServer
    ) -> None:
        await _ask(_config(wire, model, think=think))
        [body] = _chats(wire)
        assert body["think"] is think or body["think"] == think
        assert type(body["think"]) is type(think)

    async def test_nothing_is_sent_when_nothing_is_set(self, wire: VendorWireServer) -> None:
        await _ask(_config(wire, "switchable:1b"))
        [body] = _chats(wire)
        assert "think" not in body

    async def test_without_live_metadata_the_value_is_sent(self, wire: VendorWireServer) -> None:
        await _ask(_config(wire, "never:1b", think=True, model_metadata_live=False))
        [body] = _chats(wire)
        assert body["think"] is True

    async def test_an_override_decides(self, wire: VendorWireServer) -> None:
        pinned = {"thinking": {"values": ["minimal"], "default": "minimal"}}
        config = _config(wire, "never:1b", think="minimal").clone(model_profile_overrides=pinned)
        await _ask(config)
        [body] = _chats(wire)
        assert body["think"] == "minimal"


class TestWhatIsRefused:
    @pytest.mark.parametrize(
        ("model", "think", "takes"),
        [
            ("never:1b", True, "does not think"),
            ("plain:1b", True, "does not think"),
            ("plain:1b", "low", "does not think"),
            ("switchable:1b", "low", "False, True"),
            ("levels:1b", "max", "'low', 'medium', 'high'"),
        ],
    )
    async def test_a_value_the_model_does_not_take(
        self, model: str, think: bool | str, takes: str, wire: VendorWireServer
    ) -> None:
        with pytest.raises(ValidationError) as refused:
            await _ask(_config(wire, model, think=think))
        message = str(refused.value)
        assert model in message
        assert repr(think) in message
        assert takes in message
        assert _chats(wire) == []

    async def test_a_stream_refuses_it_too(self, wire: VendorWireServer) -> None:
        async with OllamaProvider(_config(wire, "plain:1b", think=True)) as provider:
            with pytest.raises(ValidationError, match="does not think"):
                _ = [chunk async for chunk in provider.stream_complete("hi")]
        assert _chats(wire) == []

    async def test_a_per_call_value_is_checked(self, wire: VendorWireServer) -> None:
        with pytest.raises(ValidationError, match="does not think"):
            await _ask(_config(wire, "plain:1b"), config_overrides={"options": {"think": True}})
        assert _chats(wire) == []

    @pytest.mark.parametrize("think", [1, 0, 1.5, "", " ", ["low"], "true", "False"])
    def test_a_value_no_model_takes_fails_where_it_is_configured(self, think: Any) -> None:
        """A quoted boolean is the one to catch: ``"false"`` used to turn thinking on."""
        config = LLMConfig(provider="ollama", model="any", options={"think": think})
        with pytest.raises(ValidationError, match=r"options\['think'\]"):
            OllamaProvider(config)


class TestModelThinking:
    def test_a_loose_list_becomes_a_tuple(self) -> None:
        thinking = ModelThinking.from_dict({"values": [False, True], "default": True})
        assert thinking.values == (False, True)
        assert ModelThinking.from_dict(thinking.to_dict()) == thinking

    @pytest.mark.parametrize("values", ["low", [1], [""], [None], []])
    def test_values_that_name_no_choice_are_refused(self, values: Any) -> None:
        with pytest.raises(ValidationError, match="values"):
            ModelThinking(values=values)


_THINKS = "qwen3:1.7b"
_DOES_NOT = "gemma3:1b"


@requires_ollama_model(_DOES_NOT)
async def test_a_live_model_that_does_not_think_refuses_it_here() -> None:
    config = LLMConfig(provider="ollama", model=_DOES_NOT, options={"think": True}, max_tokens=5)
    async with OllamaProvider(config) as provider:
        with pytest.raises(ValidationError, match="does not think"):
            await provider.complete("hi")
        await provider.complete("hi", config_overrides={"options": {"think": False}})


@requires_ollama_model(_THINKS)
async def test_a_live_model_that_thinks_says_so() -> None:
    async with OllamaProvider(LLMConfig(provider="ollama", model=_THINKS)) as provider:
        await provider.refresh_model_metadata()
        thinking = provider.get_thinking()
        assert ModelCapability.THINKING in provider.get_capabilities()
    assert thinking is not None
    assert thinking.default is True
