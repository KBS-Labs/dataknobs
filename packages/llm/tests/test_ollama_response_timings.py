"""Ollama reports where a reply's time went, and a response keeps all of it.

Ollama's last line of a chat reply carries five measurements besides the token
counts: the whole request, loading the model, evaluating the prompt, the share
of the prompt served from its cache, and generating the reply. A caller
estimating what a call will cost needs the split: a cold load can be most of
the wall time, and a prompt served from the cache costs less to evaluate.

Each is kept in ``metadata`` under Ollama's own name and unit (nanoseconds,
tokens), on the buffered response and on a stream's final chunk alike.

Driven through the real ``OllamaProvider`` against a local server answering as
Ollama does (``_vendor_wire_server``); the last class asks a real server.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import aiohttp
import pytest

from dataknobs_common.testing import requires_ollama_model
from dataknobs_llm.llm.base import LLMConfig, LLMStreamResponse
from dataknobs_llm.llm.providers.ollama import OllamaProvider

from _vendor_wire_server import OLLAMA_TIMINGS, VendorWireServer, start_vendor_wire_server

#: The metadata keys a reply's timings are kept under: Ollama's names.
TIMING_KEYS = (
    "total_duration",
    "load_duration",
    "prompt_eval_duration",
    "prompt_eval_cached_count",
    "eval_duration",
)


@pytest.fixture
async def wire() -> AsyncIterator[VendorWireServer]:
    server = await start_vendor_wire_server()
    try:
        yield server
    finally:
        await server.server.close()


async def _provider(base_url: str, model: str = "llama3.2:3b") -> OllamaProvider:
    provider = OllamaProvider(
        LLMConfig(
            provider="ollama",
            model=model,
            api_base=base_url,
            options={"model_metadata_live": False},
        )
    )
    await provider.initialize()
    return provider


async def _final_chunk(provider: OllamaProvider, **kwargs: Any) -> LLMStreamResponse:
    finals = [c async for c in provider.stream_complete("hi", **kwargs) if c.is_final]
    assert len(finals) == 1
    return finals[0]


class TestAResponseKeepsEachTiming:
    async def test_complete(self, wire: VendorWireServer) -> None:
        provider = await _provider(wire.base_url)
        try:
            response = await provider.complete("hi")
        finally:
            await provider.close()
        assert {k: response.metadata.get(k) for k in TIMING_KEYS} == {
            k: OLLAMA_TIMINGS[k] for k in TIMING_KEYS
        }

    async def test_a_stream_s_final_chunk(self, wire: VendorWireServer) -> None:
        provider = await _provider(wire.base_url)
        try:
            final = await _final_chunk(provider)
        finally:
            await provider.close()
        assert {k: final.metadata.get(k) for k in TIMING_KEYS} == {
            k: OLLAMA_TIMINGS[k] for k in TIMING_KEYS
        }

    def test_a_timing_the_server_omits_is_none(self) -> None:
        """An older server sends fewer fields; each missing one reads ``None``."""
        provider = OllamaProvider(
            LLMConfig(provider="ollama", model="m", options={"model_metadata_live": False})
        )
        response = provider.adapter.adapt_response(
            {"model": "m", "message": {"content": "ok"}, "done": True, "eval_count": 1}
        )
        assert all(response.metadata[k] is None for k in TIMING_KEYS)


_LIVE_MODEL = "llama3.2:3b"
_LIVE_BASE = "http://localhost:11434"


@requires_ollama_model(_LIVE_MODEL)
class TestARealServerReportsTheSplit:
    async def test_a_cold_load_is_reported_as_load_time(self) -> None:
        """Unloaded, the first call pays the load; the second, warm, does not.

        A ratio, not a wall time: the load is measured against the warm call's
        own load on the same machine.
        """
        timeout = aiohttp.ClientTimeout(total=60)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{_LIVE_BASE}/api/generate", json={"model": _LIVE_MODEL, "keep_alive": 0}
            ) as unload:
                unload.raise_for_status()
        provider = await _provider(_LIVE_BASE, _LIVE_MODEL)
        try:
            cold = await provider.complete("Say hi.", max_tokens=4)
            warm = await _final_chunk(provider, max_tokens=4)
        finally:
            await provider.close()
        for metadata in (cold.metadata, warm.metadata):
            assert all(isinstance(metadata.get(k), int) for k in TIMING_KEYS), metadata
        assert cold.metadata["load_duration"] > 5 * warm.metadata["load_duration"]
