"""A stream's final chunk reports what the same call, buffered, returns.

A caller that streams loses nothing it would have had by waiting: the model
that answered, the token usage, the finish reason, the cost and every
``metadata`` key the provider keeps (Ollama's timings, OpenAI's
``system_fingerprint``, a Claude provider's raw stop reason) arrive on the
final chunk exactly as ``complete`` returns them. Each provider builds that
chunk from a whole ``LLMResponse`` through one constructor,
:meth:`LLMStreamResponse.final_from`, so a field added to one is carried by
the other without anyone remembering to copy it.

Driven through each real provider against a local server answering as its
vendor does (``_vendor_wire_server``), and through ``EchoProvider``.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import pytest

from dataknobs_llm.llm.base import (
    AsyncLLMProvider,
    LLMConfig,
    LLMResponse,
    LLMStreamResponse,
)
from dataknobs_llm.llm.providers import anthropic as anthropic_module
from dataknobs_llm.llm.providers.anthropic import AnthropicProvider
from dataknobs_llm.llm.providers.bedrock import BedrockProvider
from dataknobs_llm.llm.providers.echo import EchoProvider
from dataknobs_llm.llm.providers.huggingface import HuggingFaceProvider
from dataknobs_llm.llm.providers.ollama import OllamaProvider
from dataknobs_llm.llm.providers.openai import OpenAIProvider

from _vendor_wire_server import VendorWireServer, start_vendor_wire_server

PROVIDERS = ["openai", "anthropic", "bedrock", "ollama", "huggingface", "echo"]

#: What a hosted vendor reports as having answered a request for an alias.
ANSWERED = {
    "openai": ("gpt-4o", "gpt-4o-2024-08-06"),
    "anthropic": ("claude-sonnet-4-5", "claude-sonnet-4-5-20250929"),
}

#: A scripted answer carrying every field a final chunk is asked to report.
_ECHO_ANSWER = LLMResponse(
    content="ok",
    model="echo-snapshot",
    finish_reason="stop",
    usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    metadata={"served_by": "replica-2"},
    cost_usd=0.25,
)


@pytest.fixture(autouse=True)
def _clear_discovered_rejections() -> Iterator[None]:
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


def _config(name: str, wire: VendorWireServer) -> LLMConfig:
    base = wire.base_url
    if name == "openai":
        return LLMConfig(
            provider="openai", model=ANSWERED["openai"][0], api_key="k", api_base=f"{base}/v1"
        )
    if name == "anthropic":
        return LLMConfig(
            provider="anthropic",
            model=ANSWERED["anthropic"][0],
            api_key="k",
            api_base=base,
            options={"model_limits_dynamic": False},
        )
    if name == "bedrock":
        return LLMConfig(
            provider="bedrock",
            model="anthropic.claude-sonnet-4-5-20250929-v1:0",
            options={
                "endpoint_url": base,
                "region_name": "us-east-1",
                "aws_access_key_id": "x",
                "aws_secret_access_key": "y",
                "model_availability_live": False,
            },
        )
    if name == "ollama":
        return LLMConfig(
            provider="ollama",
            model="llama3.2:3b",
            api_base=base,
            options={"model_metadata_live": False},
        )
    if name == "huggingface":
        return LLMConfig(provider="huggingface", model="gpt2", api_key="k", api_base=f"{base}/hf")
    assert name == "echo"
    return LLMConfig(provider="echo", model="echo")


_CLASSES: dict[str, Callable[[LLMConfig], AsyncLLMProvider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "bedrock": BedrockProvider,
    "ollama": OllamaProvider,
    "huggingface": HuggingFaceProvider,
    "echo": EchoProvider,
}


async def _provider(name: str, wire: VendorWireServer) -> AsyncLLMProvider:
    if name in ANSWERED:
        wire.answered_model = ANSWERED[name][1]
    provider = _CLASSES[name](_config(name, wire))
    if isinstance(provider, EchoProvider):
        provider.set_responses([_ECHO_ANSWER], cycle=True)
    await provider.initialize()
    return provider


async def _both(name: str, wire: VendorWireServer) -> tuple[LLMResponse, list[LLMStreamResponse]]:
    provider = await _provider(name, wire)
    try:
        response = await provider.complete("hi")
        chunks = [chunk async for chunk in provider.stream_complete("hi")]
    finally:
        await provider.close()
    return response, chunks


def _reported(item: LLMResponse | LLMStreamResponse) -> dict[str, Any]:
    return {
        "model": item.model,
        "usage": item.usage,
        "finish_reason": item.finish_reason,
        "truncated": item.truncated,
        "tool_calls": item.tool_calls,
        "cost_usd": item.cost_usd,
        "metadata": item.metadata,
    }


@pytest.mark.parametrize("name", PROVIDERS)
class TestTheFinalChunkReportsWhatCompleteReturns:
    async def test_every_reported_field_agrees(self, name: str, wire: VendorWireServer) -> None:
        response, chunks = await _both(name, wire)
        [final] = [c for c in chunks if c.is_final]
        assert chunks[-1] is final
        assert _reported(final) == _reported(response)

    async def test_the_deltas_are_the_content(self, name: str, wire: VendorWireServer) -> None:
        response, chunks = await _both(name, wire)
        assert "".join(c.delta for c in chunks) == response.content


@pytest.mark.parametrize("name", sorted(ANSWERED))
async def test_a_stream_names_the_model_that_answered(name: str, wire: VendorWireServer) -> None:
    """An alias is served by a dated snapshot; the stream says which, as ``complete`` does."""
    _, chunks = await _both(name, wire)
    assert chunks[-1].model == ANSWERED[name][1]


class TestOpenAI:
    async def test_the_system_fingerprint_is_kept(self, wire: VendorWireServer) -> None:
        response, chunks = await _both("openai", wire)
        assert response.metadata["system_fingerprint"] == "fp_wire"
        assert chunks[-1].metadata["system_fingerprint"] == "fp_wire"

    async def test_a_stream_asks_for_its_usage(self, wire: VendorWireServer) -> None:
        """Usage is sent only on request, in a chunk after the finish reason."""
        _, chunks = await _both("openai", wire)
        assert wire.last.body["stream_options"] == {"include_usage": True}
        assert chunks[-1].usage == {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

    async def test_content_on_the_finish_chunk_is_delivered_once(
        self, wire: VendorWireServer
    ) -> None:
        _, chunks = await _both("openai", wire)
        assert [c.delta for c in chunks] == ["o", "k", ""]
        assert [c.is_final for c in chunks] == [False, False, True]

    async def test_a_stream_that_never_finishes_is_logged(
        self, wire: VendorWireServer, caplog: pytest.LogCaptureFixture
    ) -> None:
        """No chunk carried a finish reason, so there is no final chunk to send.

        The caller sees the stream end without one; the log says why.
        """
        wire.openai_stream_unfinished = True
        provider = await _provider("openai", wire)
        try:
            with caplog.at_level(logging.WARNING, logger="dataknobs_llm.llm.providers.openai"):
                chunks = [chunk async for chunk in provider.stream_complete("hi")]
        finally:
            await provider.close()
        assert [c.is_final for c in chunks] == [False]
        assert "ended without a finish reason" in caplog.text


class TestFinalFrom:
    def test_it_copies_what_a_response_reports_and_not_its_content(self) -> None:
        final = LLMStreamResponse.final_from(_ECHO_ANSWER, delta="k")
        assert final.is_final
        assert final.delta == "k"
        assert _reported(final) == _reported(_ECHO_ANSWER)

    def test_its_metadata_is_a_copy(self) -> None:
        final = LLMStreamResponse.final_from(_ECHO_ANSWER)
        final.metadata["prompt_truncated"] = True
        assert "prompt_truncated" not in _ECHO_ANSWER.metadata
