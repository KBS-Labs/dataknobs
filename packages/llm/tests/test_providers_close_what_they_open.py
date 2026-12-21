"""A provider opens one client per event loop, and closes what it opened.

``initialize()`` built a new client every time it was called, so a second
call, or two at once, left the first open: ``close()`` then closed only the
last. A client belongs to the event loop it was opened on, so one opened under
an ``asyncio.run()`` call that has since ended could only leak.

Now a provider already started on the running loop is left as it is, a second
caller waits for a start under way, and the client is closed as its loop shuts
down, so the provider can be started again on the next one.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import threading
import warnings
from collections.abc import Iterator
from typing import Any

import pytest

from dataknobs_common.exceptions import ConcurrencyError
from dataknobs_llm.llm.base import AsyncLLMProvider, LLMConfig
from dataknobs_llm.llm.providers import create_llm_provider
from dataknobs_llm.llm.providers.caching import CachingEmbedProvider, MemoryEmbeddingCache
from dataknobs_llm.llm.providers.echo import EchoProvider

# Each builds its client without reaching a server: port 9 refuses at once,
# which Ollama logs and goes on from, and the hosted SDKs connect lazily.
CLIENTS = {
    "ollama": {"provider": "ollama", "model": "m", "api_base": "http://127.0.0.1:9"},
    "huggingface": {"provider": "huggingface", "model": "m", "api_key": "k"},
    "openai": {"provider": "openai", "model": "m", "api_key": "k"},
    "anthropic": {"provider": "anthropic", "model": "m", "api_key": "k"},
}


def _provider(name: str) -> AsyncLLMProvider:
    return create_llm_provider(LLMConfig(**CLIENTS[name]), is_async=True)  # type: ignore[arg-type]


def _client(provider: AsyncLLMProvider) -> Any:
    return getattr(provider, "_session", None) or getattr(provider, "_client", None)


def _is_closed(client: Any) -> bool:
    if hasattr(client, "is_closed"):  # the OpenAI and Anthropic SDKs
        return bool(client.is_closed())
    return bool(client.closed)  # aiohttp


@pytest.fixture
def no_unclosed_sessions() -> Iterator[None]:
    """Fail on aiohttp's 'Unclosed client session', which it only logs."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        yield
        gc.collect()
    leaked = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not leaked, [str(w.message) for w in leaked]


@pytest.mark.parametrize("name", sorted(CLIENTS))
async def test_a_second_initialize_keeps_the_client_it_opened(name: str) -> None:
    provider = _provider(name)
    await provider.initialize()
    first = _client(provider)
    await provider.initialize()
    try:
        assert _client(provider) is first, "a second initialize() opened another client"
    finally:
        await provider.close()
    assert _is_closed(first)


@pytest.mark.parametrize("name", sorted(CLIENTS))
async def test_entering_a_started_provider_opens_no_other_client(name: str) -> None:
    provider = _provider(name)
    await provider.initialize()
    first = _client(provider)
    async with provider:
        assert _client(provider) is first
    assert _is_closed(first)


async def test_callers_starting_a_provider_at_once_open_one_client() -> None:
    provider = EchoProvider(LLMConfig(provider="echo", model="m"))
    await asyncio.gather(*(provider.initialize() for _ in range(3)))
    try:
        assert provider.init_count == 1
        assert provider.is_initialized
    finally:
        await provider.close()


async def test_every_caller_of_a_start_that_fails_gets_its_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = create_llm_provider(LLMConfig(provider="openai", model="m"), is_async=True)

    results = await asyncio.gather(
        provider.initialize(), provider.initialize(), return_exceptions=True
    )

    assert [type(r) for r in results] == [ValueError, ValueError]
    assert results[0] is results[1], "the second caller waited for the first start"
    assert not provider.is_initialized
    # Not remembered: the next call starts again
    with pytest.raises(ValueError, match="API key"):
        await provider.initialize()


def test_a_client_is_closed_as_its_event_loop_shuts_down(no_unclosed_sessions: None) -> None:
    provider = _provider("ollama")

    async def start() -> Any:
        await provider.initialize()
        return _client(provider)

    first = asyncio.run(start())
    assert _is_closed(first), "the client outlived its event loop"
    assert not provider.is_initialized

    second = asyncio.run(start())
    assert second is not first
    assert _is_closed(second)


class _OpensSlowly(EchoProvider):
    """Opens its client only once told to, so a close can arrive meanwhile."""

    def __init__(self) -> None:
        super().__init__(LLMConfig(provider="echo", model="m"))
        self.opening = asyncio.Event()
        self.may_open = asyncio.Event()
        self.open_clients = 0

    async def _open_client(self) -> None:
        self.opening.set()
        await self.may_open.wait()
        self.open_clients += 1

    async def _close_client(self) -> None:
        self.open_clients -= 1


async def test_a_provider_closed_while_it_starts_is_left_closed() -> None:
    provider = _OpensSlowly()
    starting = asyncio.ensure_future(provider.initialize())
    await provider.opening.wait()

    closing = asyncio.ensure_future(provider.close())
    await asyncio.sleep(0)
    provider.may_open.set()
    await asyncio.gather(starting, closing)

    assert provider.open_clients == 0, "the client the start opened was left open"
    assert not provider.is_initialized


def test_a_wrapper_restarts_the_provider_it_wraps_after_their_loop_closed() -> None:
    inner = EchoProvider(LLMConfig(provider="echo", model="m"))
    wrapper = CachingEmbedProvider(inner, MemoryEmbeddingCache())
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(wrapper.initialize())
    finally:
        loop.close()

    async def start_again() -> None:
        await wrapper.initialize()
        await wrapper.close()

    asyncio.run(start_again())
    assert inner.init_count == 2, "the wrapper kept a client on a closed loop"
    assert inner.close_count == 1


def test_closing_a_provider_stops_it_closing_again_as_its_loop_ends() -> None:
    provider = EchoProvider(LLMConfig(provider="echo", model="m"))

    async def start_and_close() -> None:
        await provider.initialize()
        await provider.close()

    asyncio.run(start_and_close())
    assert provider.close_count == 1


def test_a_client_on_a_loop_closed_without_shutting_down_is_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = EchoProvider(LLMConfig(provider="echo", model="m"))
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(provider.initialize())
    finally:
        loop.close()
    assert not provider.is_initialized, "its client cannot be used on any loop"

    async def start_again() -> None:
        await provider.initialize()
        await provider.close()

    with caplog.at_level(logging.WARNING, logger="dataknobs_llm.llm.base"):
        asyncio.run(start_again())

    assert provider.init_count == 2
    assert any("closed without shutting down" in r.getMessage() for r in caplog.records)


def test_a_provider_serving_a_loop_in_another_thread_refuses_another() -> None:
    provider = EchoProvider(LLMConfig(provider="echo", model="m"))
    other = asyncio.new_event_loop()
    thread = threading.Thread(target=other.run_forever, daemon=True)
    thread.start()
    try:
        asyncio.run_coroutine_threadsafe(provider.initialize(), other).result(10)

        async def start_here() -> None:
            await provider.initialize()

        with pytest.raises(ConcurrencyError, match="another event loop"):
            asyncio.run(start_here())
        assert provider.init_count == 1
    finally:
        asyncio.run_coroutine_threadsafe(provider.close(), other).result(10)
        other.call_soon_threadsafe(other.stop)
        thread.join(10)
        other.close()
