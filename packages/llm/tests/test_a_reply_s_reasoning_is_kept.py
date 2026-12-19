"""A reply's reasoning is kept beside its answer, buffered and streamed.

A reasoning model returns two texts: what it worked through, and what it
answers. The vendors send the first apart from the second: Ollama in
``message.thinking``, Anthropic in ``thinking`` blocks, Bedrock in
``reasoningContent`` blocks, an OpenAI-compatible server in the message's
``reasoning`` or ``reasoning_content``. Each provider puts it in
``metadata["thinking"]``, and never in ``content``.

A stream carries it in pieces, in ``chunk.metadata["thinking"]`` with nothing
in ``delta``, and its final chunk reports the whole, as ``complete`` does.

Driven through each real provider against a local server answering as its
vendor does (``_vendor_wire_server``), and through ``EchoProvider``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from dataknobs_common.testing import requires_ollama_model
from dataknobs_llm.llm.base import AsyncLLMProvider, LLMConfig, LLMResponse, LLMStreamResponse
from dataknobs_llm.llm.providers.anthropic import AnthropicProvider
from dataknobs_llm.llm.providers.bedrock import BedrockProvider
from dataknobs_llm.llm.providers.echo import EchoProvider
from dataknobs_llm.llm.providers.ollama import OllamaProvider
from dataknobs_llm.llm.providers.openai import OpenAIProvider
from dataknobs_llm.testing import text_response

from _vendor_wire_server import VendorWireServer, start_vendor_wire_server

VENDORS = ["ollama", "anthropic", "bedrock", "openai"]
#: The vendors that may send reasoning as an opaque block instead of text.
REDACTING = ["anthropic", "bedrock"]

PIECES = ["two and ", "two ", "make four"]
WHOLE = "two and two make four"


@pytest.fixture
async def wire() -> AsyncIterator[VendorWireServer]:
    server = await start_vendor_wire_server()
    try:
        yield server
    finally:
        await server.server.close()


def _provider(name: str, wire: VendorWireServer) -> AsyncLLMProvider:
    base = wire.base_url
    if name == "ollama":
        return OllamaProvider(LLMConfig(provider="ollama", model="qwen3:1.7b", api_base=base))
    if name == "anthropic":
        return AnthropicProvider(
            LLMConfig(
                provider="anthropic",
                model="claude-sonnet-4-5",
                api_key="k",
                api_base=base,
                options={"model_limits_dynamic": False},
            )
        )
    if name == "bedrock":
        return BedrockProvider(
            LLMConfig(
                provider="bedrock",
                model="anthropic.claude-sonnet-4-5-20250929-v1:0",
                options={
                    "endpoint_url": base,
                    "region_name": "us-east-1",
                    "aws_access_key_id": "x",
                    "aws_secret_access_key": "y",
                },
            )
        )
    assert name == "openai"
    return OpenAIProvider(
        LLMConfig(provider="openai", model="served-model", api_key="k", api_base=f"{base}/v1")
    )


async def _both(
    provider: AsyncLLMProvider, **kwargs: Any
) -> tuple[LLMResponse, list[LLMStreamResponse]]:
    await provider.initialize()
    try:
        response = await provider.complete("what is 2+2?", **kwargs)
        chunks = [chunk async for chunk in provider.stream_complete("what is 2+2?", **kwargs)]
    finally:
        await provider.close()
    return response, chunks


@pytest.mark.parametrize("name", VENDORS)
class TestEveryVendorThatSendsReasoning:
    async def test_a_buffered_reply_keeps_it(self, name: str, wire: VendorWireServer) -> None:
        wire.reasoning = PIECES
        response, _ = await _both(_provider(name, wire))
        assert response.metadata["thinking"] == WHOLE
        assert response.content == "ok"

    async def test_a_stream_carries_it_in_pieces(self, name: str, wire: VendorWireServer) -> None:
        wire.reasoning = PIECES
        _, chunks = await _both(_provider(name, wire))
        carrying = [c for c in chunks if not c.is_final and "thinking" in c.metadata]
        assert [c.metadata["thinking"] for c in carrying] == PIECES
        assert [c.delta for c in carrying] == ["", "", ""]

    async def test_the_final_chunk_reports_the_whole(
        self, name: str, wire: VendorWireServer
    ) -> None:
        wire.reasoning = PIECES
        response, chunks = await _both(_provider(name, wire))
        assert chunks[-1].is_final
        assert chunks[-1].metadata == response.metadata
        assert chunks[-1].metadata["thinking"] == WHOLE

    async def test_the_answer_never_carries_it(self, name: str, wire: VendorWireServer) -> None:
        wire.reasoning = PIECES
        _, chunks = await _both(_provider(name, wire))
        assert "".join(c.delta for c in chunks) == "ok"

    async def test_a_reply_without_any_says_nothing(
        self, name: str, wire: VendorWireServer
    ) -> None:
        response, chunks = await _both(_provider(name, wire))
        for item in (response, *chunks):
            assert "thinking" not in item.metadata
            assert "thinking_redacted" not in item.metadata

    async def test_a_budget_spent_reasoning_is_flagged_with_the_reasoning(
        self, name: str, wire: VendorWireServer
    ) -> None:
        """No visible answer: the flag says so, streamed as well as buffered."""
        wire.reasoning = PIECES
        wire.answer = ""
        wire.output_tokens = 60
        response, chunks = await _both(_provider(name, wire))
        assert response.metadata["thinking_only"] is True
        assert response.metadata["thinking"] == WHOLE
        assert chunks[-1].metadata == response.metadata

    async def test_an_answer_of_many_tokens_is_not_flagged(
        self, name: str, wire: VendorWireServer
    ) -> None:
        """The stream judges the whole answer, not the empty end of it."""
        wire.output_tokens = 60
        response, chunks = await _both(_provider(name, wire))
        assert "thinking_only" not in response.metadata
        assert "thinking_only" not in chunks[-1].metadata


@pytest.mark.parametrize("name", REDACTING)
async def test_redacted_reasoning_is_reported_without_text(
    name: str, wire: VendorWireServer
) -> None:
    wire.redacted_reasoning = True
    response, chunks = await _both(_provider(name, wire))
    assert response.metadata["thinking_redacted"] is True
    assert "thinking" not in response.metadata
    assert chunks[-1].metadata == response.metadata
    assert "opaque" not in repr((response, chunks))


@pytest.mark.parametrize("key", ["reasoning", "reasoning_content"])
async def test_an_openai_compatible_server_may_name_it_either_way(
    key: str, wire: VendorWireServer
) -> None:
    wire.openai_reasoning_key = key
    wire.reasoning = PIECES
    response, chunks = await _both(_provider("openai", wire))
    assert response.metadata["thinking"] == WHOLE
    assert chunks[-1].metadata["thinking"] == WHOLE


class TestOllama:
    async def test_the_field_wins_over_a_tag(self, wire: VendorWireServer) -> None:
        """The tag is still taken out of the answer."""
        wire.reasoning = PIECES
        wire.answer = "<think>from a tag</think>ok"
        response, _ = await _both(_provider("ollama", wire))
        assert response.metadata["thinking"] == WHOLE
        assert response.content == "ok"

    async def test_a_streamed_tool_call_is_reported(self, wire: VendorWireServer) -> None:
        """The server sends a call on its own line, before the last one."""
        wire.answer = ""
        wire.ollama_tool_calls = [
            {"id": "call_1", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
        ]
        response, chunks = await _both(_provider("ollama", wire))
        assert response.tool_calls is not None
        assert chunks[-1].tool_calls == response.tool_calls
        assert chunks[-1].finish_reason == response.finish_reason == "tool_calls"
        assert all(c.tool_calls is None for c in chunks[:-1])


async def test_echo_streams_scripted_reasoning_as_a_vendor_does() -> None:
    """So a caller that shows reasoning can be tested without a model."""
    provider = EchoProvider({"provider": "echo", "model": "echo"})
    provider.set_responses([text_response("ok", metadata={"thinking": WHOLE})], cycle=True)
    response, chunks = await _both(provider)
    assert response.metadata["thinking"] == WHOLE
    assert [c.metadata.get("thinking") for c in chunks] == [WHOLE, None, WHOLE]
    assert "".join(c.delta for c in chunks) == "ok"


_LIVE_MODEL = "qwen3:1.7b"


@requires_ollama_model(_LIVE_MODEL)
async def test_a_live_model_that_thinks_by_default_returns_its_reasoning() -> None:
    provider = OllamaProvider(LLMConfig(provider="ollama", model=_LIVE_MODEL, max_tokens=60))
    response, chunks = await _both(provider)
    assert response.metadata["thinking"]
    pieces = [c.metadata["thinking"] for c in chunks[:-1] if "thinking" in c.metadata]
    assert len(pieces) > 1
    assert "".join(pieces) == chunks[-1].metadata["thinking"]
