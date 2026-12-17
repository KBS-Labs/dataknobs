"""Live: the runtime options the provider forwards are ones a real Ollama accepts.

An option Ollama does not know gets a successful answer and one line in the
server's log, ``msg="invalid option provided" option=<name>``, so only the log
can say whether ``_OLLAMA_RUNTIME_OPTIONS`` is still the server's list. The log
is read where ``OLLAMA_SERVER_LOG`` says, else at Ollama's default path; where
neither is readable (a server on another host), the log assertions skip and the
request is still sent.

A retired option (``mirostat``) is sent around the provider, which refuses it,
as the positive control that the log check finds what it looks for.

Whether the server recognises an option's name does not depend on the model, so
this runs against one no other test inspects. Options such as ``num_gpu``
change how the server loads a model and make it reload; on the model whose
loaded window ``test_ollama_chat_overflow`` reads back from ``/api/ps``, a
concurrent worker's reload made that read find nothing.
"""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import AsyncIterator
from pathlib import Path

import aiohttp
import pytest

from dataknobs_common.testing import requires_ollama, requires_ollama_model
from dataknobs_llm.llm.base import LLMConfig
from dataknobs_llm.llm.providers.ollama import _OLLAMA_RUNTIME_OPTIONS, OllamaProvider

_MODEL = "gemma3:1b"

pytestmark = [requires_ollama, requires_ollama_model(_MODEL)]

#: A value of the type each option takes, near the server's own default.
_VALUES: dict[str, object] = {
    "num_batch": 512,
    "num_gpu": 99,
    "main_gpu": 0,
    "use_mmap": True,
    "num_thread": 4,
    "num_keep": 4,
    "top_k": 40,
    "min_p": 0.05,
    "typical_p": 1.0,
    "repeat_last_n": 64,
    "repeat_penalty": 1.1,
}

_INVALID = re.compile(r'msg="invalid option provided" option=(\w+)')


def _log_path() -> Path:
    return Path(os.environ.get("OLLAMA_SERVER_LOG", "~/.ollama/logs/server.log")).expanduser()


def _log_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _invalid_since(path: Path, offset: int) -> set[str]:
    with path.open("rb") as log:
        log.seek(offset)
        return set(_INVALID.findall(log.read().decode("utf-8", "replace")))


async def _rejected_during(request: AsyncIterator[None]) -> set[str] | None:
    """The options the server's log rejected while *request* ran, or ``None`` unreadable."""
    path = _log_path()
    before = await asyncio.to_thread(_log_size, path)
    async for _ in request:
        pass
    if before is None:
        return None
    # The server writes its log line as it reads the request: give it a moment.
    await asyncio.sleep(0.5)
    return await asyncio.to_thread(_invalid_since, path, before)


def _base_url() -> str:
    host = os.environ.get("OLLAMA_HOST", "localhost")
    return host if host.startswith("http") else f"http://{host}:11434"


def test_every_runtime_option_has_a_value() -> None:
    assert set(_VALUES) == _OLLAMA_RUNTIME_OPTIONS


async def test_every_forwarded_option_is_accepted() -> None:
    provider = OllamaProvider(
        LLMConfig(
            provider="ollama",
            model=_MODEL,
            api_base=_base_url(),
            max_tokens=4,
            options=dict(_VALUES),
        )
    )

    async def send() -> AsyncIterator[None]:
        await provider.initialize()
        try:
            response = await provider.complete("Say OK.", keep_alive="1m")
            assert response.content is not None
        finally:
            await provider.close()
        yield

    rejected = await _rejected_during(send())
    if rejected is None:
        pytest.skip(f"Ollama's log is not readable at {_log_path()}; the request was accepted")
    assert rejected.isdisjoint(_OLLAMA_RUNTIME_OPTIONS), rejected


async def test_the_log_check_finds_a_rejected_option() -> None:
    """Positive control: an option the server rejects is found in the log."""

    async def send() -> AsyncIterator[None]:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
            async with session.post(
                f"{_base_url()}/api/chat",
                json={
                    "model": _MODEL,
                    "messages": [{"role": "user", "content": "Say OK."}],
                    "stream": False,
                    "options": {"mirostat": 1, "num_predict": 4},
                },
            ) as response:
                assert response.status == 200
        yield

    rejected = await _rejected_during(send())
    if rejected is None:
        pytest.skip(f"Ollama's log is not readable at {_log_path()}")
    assert "mirostat" in rejected
