"""An Ollama chat: the window it asks for, and a prompt longer than the window.

Driven at the HTTP boundary through the real ``OllamaProvider``, with the
server's answers scripted (``_aiohttp_error_stub``). The refusal wording below
is what Ollama's chat endpoint answers when a prompt is longer than the loaded
window and the request says ``truncate: false``; the live test in
``test_ollama_context_overflow.py`` pins it against a real server.

Without ``truncate: false`` the server cuts such a prompt silently and answers
what is left, so a caller gets a reply to a question it did not ask.
"""

from __future__ import annotations

import json
import logging
from typing import Any, ClassVar

import pytest

from dataknobs_common.exceptions import ValidationError
from dataknobs_common.testing import requires_ollama, requires_ollama_model
from dataknobs_llm.exceptions import ContextLengthExceededError, ToolsNotSupportedError
from dataknobs_llm.llm.base import LLMConfig
from dataknobs_llm.llm.providers.ollama import OllamaProvider

from _aiohttp_error_stub import FakeResponse, FakeSession, make_client_response_error

#: Ollama's chat refusal of a prompt longer than the loaded window.
_REFUSAL = (
    '{"error":"request (2845 tokens) exceeds the available context size '
    '(1024 tokens), try increasing it"}'
)

#: A word that must never appear in a log record: the prompt is the caller's.
_SECRET = "xyzzyplugh"


class _Tool:
    name = "lookup"
    description = "Look something up"
    schema: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}


def _provider(*responses: FakeResponse, **config: Any) -> tuple[OllamaProvider, FakeSession]:
    options = {"model_metadata_live": False, **config.pop("options", {})}
    provider = OllamaProvider(
        LLMConfig(provider="ollama", model="llama3.2:3b", options=options, **config)
    )
    session = FakeSession([FakeSession.responding(r) for r in responses])
    provider._session = session  # type: ignore[assignment]
    provider._is_initialized = True
    return provider, session


def _answer(content: str = "an answer") -> FakeResponse:
    return FakeResponse(
        200,
        json_data={
            "model": "llama3.2:3b",
            "message": {"role": "assistant", "content": content},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 7,
            "eval_count": 3,
        },
    )


def _streamed(content: str = "an answer") -> FakeResponse:
    lines = [json.dumps({"message": {"content": word}, "done": False}) for word in content.split()]
    lines.append(
        json.dumps(
            {
                "message": {"content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 7,
                "eval_count": 3,
            }
        )
    )
    return FakeResponse(200, lines=lines)


def _refused(body: str = _REFUSAL, status: int = 400) -> FakeResponse:
    return FakeResponse(
        status, text=body, raise_exc=make_client_response_error(status, "Bad Request")
    )


async def _complete(provider: OllamaProvider, stream: bool, **kwargs: Any) -> Any:
    """``complete``, or ``stream_complete`` read to its end (chunks returned)."""
    if not stream:
        return await provider.complete(f"What is the {_SECRET}?", **kwargs)
    return [chunk async for chunk in provider.stream_complete(f"What is the {_SECRET}?", **kwargs)]


def _reply(stream: bool) -> FakeResponse:
    return _streamed() if stream else _answer()


def _metadata(result: Any, stream: bool) -> dict[str, Any]:
    return dict(result[-1].metadata if stream else result.metadata)


def _records(caplog: pytest.LogCaptureFixture, level: int) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno >= level]


STREAM = pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])


# ---------------------------------------------------------------------------
# num_ctx: the window a request asks for
# ---------------------------------------------------------------------------


@STREAM
async def test_num_ctx_is_sent_as_an_option(stream: bool) -> None:
    provider, session = _provider(_reply(stream), options={"num_ctx": 4096})
    await _complete(provider, stream)
    assert session.payloads[0]["options"]["num_ctx"] == 4096


@STREAM
async def test_a_per_call_num_ctx_applies_to_that_call_only(stream: bool) -> None:
    provider, session = _provider(
        _reply(stream), _reply(stream), options={"num_ctx": 4096, "think": True}
    )
    await _complete(provider, stream, config_overrides={"options": {"num_ctx": 2048}})
    await _complete(provider, stream)
    assert [p["options"]["num_ctx"] for p in session.payloads] == [2048, 4096]
    assert session.payloads[0]["think"] is True


def test_num_ctx_given_as_a_digit_string_is_read_as_a_number() -> None:
    # Config substitution yields strings, so "8192" is the form a file gives.
    provider, _ = _provider(options={"num_ctx": "8192"})
    assert provider.adapter.adapt_config(provider.config)["num_ctx"] == 8192


_BAD_NUM_CTX = [0, -1, True, "abc", 1.5, "0"]


@pytest.mark.parametrize("value", _BAD_NUM_CTX, ids=repr)
def test_a_bad_num_ctx_is_refused_where_it_is_configured(value: Any) -> None:
    with pytest.raises(ValidationError, match="num_ctx"):
        _provider(options={"num_ctx": value})


@pytest.mark.parametrize("value", _BAD_NUM_CTX, ids=repr)
@STREAM
async def test_a_bad_per_call_num_ctx_is_refused_before_anything_is_sent(
    value: Any, stream: bool
) -> None:
    provider, session = _provider()
    with pytest.raises(ValidationError, match="num_ctx"):
        await _complete(provider, stream, config_overrides={"options": {"num_ctx": value}})
    assert session.payloads == []


# ---------------------------------------------------------------------------
# A prompt longer than the window
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["refuse", "truncate"])
@STREAM
async def test_every_chat_request_says_it_may_not_be_truncated(stream: bool, policy: str) -> None:
    """Omitted, ``truncate`` defaults to cutting the prompt without a word."""
    provider, session = _provider(_reply(stream), prompt_overflow=policy)
    await _complete(provider, stream)
    assert [p["truncate"] for p in session.payloads] == [False]


@STREAM
async def test_an_over_long_prompt_is_refused_with_the_counts(stream: bool) -> None:
    refusal = _refused()
    provider, _ = _provider(refusal)
    chunks: list[Any] = []
    with pytest.raises(ContextLengthExceededError) as excinfo:
        if stream:
            async for chunk in provider.stream_complete("long"):
                chunks.append(chunk)
        else:
            await provider.complete("long")

    error = excinfo.value
    assert error.prompt_tokens == 2845
    assert error.context_window == 1024
    assert "exceeds the available context size" not in str(error)
    assert error.__cause__ is refusal._raise_exc
    assert chunks == []


@STREAM
async def test_an_unrelated_bad_request_stays_a_plain_validation_error(stream: bool) -> None:
    provider, _ = _provider(_refused('{"error":"invalid options: foo"}'))
    with pytest.raises(ValidationError) as excinfo:
        await _complete(provider, stream)
    assert not isinstance(excinfo.value, ContextLengthExceededError)


async def test_the_embed_refusal_still_maps_without_counts() -> None:
    provider, _ = _provider(_refused('{"error":"the input length exceeds the context length"}'))
    with pytest.raises(ContextLengthExceededError) as excinfo:
        await provider.embed("long")
    assert excinfo.value.prompt_tokens is None
    assert excinfo.value.context_window is None


@STREAM
async def test_truncate_resends_and_reports_the_cut(
    stream: bool, caplog: pytest.LogCaptureFixture
) -> None:
    provider, session = _provider(_refused(), _reply(stream), prompt_overflow="truncate")
    with caplog.at_level(logging.DEBUG):
        result = await _complete(provider, stream)

    assert [p["truncate"] for p in session.payloads] == [False, True]
    assert _metadata(result, stream)["prompt_truncated"] == {
        "prompt_tokens": 2845,
        "context_window": 1024,
    }
    [warning] = [r for r in caplog.records if r.levelno == logging.WARNING]
    message = warning.getMessage()
    assert "llama3.2:3b" in message
    assert "2845" in message
    assert "1024" in message
    assert _SECRET not in message
    assert _records(caplog, logging.ERROR) == []


@pytest.mark.parametrize("policy", ["refuse", "truncate"])
@STREAM
async def test_a_prompt_that_fits_is_sent_once_and_reported_nowhere(
    stream: bool, policy: str, caplog: pytest.LogCaptureFixture
) -> None:
    provider, session = _provider(_reply(stream), prompt_overflow=policy)
    with caplog.at_level(logging.DEBUG):
        result = await _complete(provider, stream)
    assert len(session.payloads) == 1
    assert "prompt_truncated" not in _metadata(result, stream)
    assert _records(caplog, logging.WARNING) == []


@STREAM
async def test_a_refused_prompt_is_not_logged_as_an_error(
    stream: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """The typed exception is the signal; a caller compacting on it is routine."""
    provider, _ = _provider(_refused())
    with caplog.at_level(logging.DEBUG), pytest.raises(ContextLengthExceededError):
        await _complete(provider, stream)
    assert _records(caplog, logging.ERROR) == []


@STREAM
async def test_another_failure_is_still_logged_as_an_error(
    stream: bool, caplog: pytest.LogCaptureFixture
) -> None:
    provider, _ = _provider(_refused('{"error":"invalid options: foo"}'))
    with caplog.at_level(logging.DEBUG), pytest.raises(ValidationError):
        await _complete(provider, stream)
    [error] = _records(caplog, logging.ERROR)
    assert _SECRET not in error.getMessage()


# ---------------------------------------------------------------------------
# A model without tool support, through either method
# ---------------------------------------------------------------------------


@STREAM
async def test_tools_on_a_model_without_them_raise_the_named_error(stream: bool) -> None:
    provider, _ = _provider(
        _refused('{"error":"registry.ollama.ai/library/gemma:2b does not support tools"}')
    )
    with pytest.raises(ToolsNotSupportedError):
        await _complete(provider, stream, tools=[_Tool()])


# ---------------------------------------------------------------------------
# The window the constraints report
# ---------------------------------------------------------------------------


def test_the_input_budget_follows_num_ctx() -> None:
    provider, _ = _provider(
        options={"num_ctx": 8192}, model_profile_overrides={"context_window": 131072}
    )
    assert provider.get_constraints().max_input_tokens == 8192


def test_the_input_budget_is_the_models_window_without_num_ctx() -> None:
    provider, _ = _provider(model_profile_overrides={"context_window": 131072})
    assert provider.get_constraints().max_input_tokens == 131072


def test_a_num_ctx_larger_than_the_model_does_not_raise_the_budget() -> None:
    provider, _ = _provider(
        options={"num_ctx": 262144}, model_profile_overrides={"context_window": 131072}
    )
    assert provider.get_constraints().max_input_tokens == 131072


def test_num_ctx_is_the_budget_when_no_window_is_known() -> None:
    provider, _ = _provider(options={"num_ctx": 8192})
    assert provider.get_constraints().max_input_tokens == 8192


def test_a_stated_budget_still_wins() -> None:
    provider, _ = _provider(
        options={"num_ctx": 8192},
        model_profile_overrides={"context_window": 131072},
        constraints={"max_input_tokens": 4000},
    )
    assert provider.get_constraints().max_input_tokens == 4000


def test_the_models_profile_still_reports_its_trained_window() -> None:
    provider, _ = _provider(
        options={"num_ctx": 8192}, model_profile_overrides={"context_window": 131072}
    )
    assert provider._resolve_profile(provider.config).context_window == 131072


# ---------------------------------------------------------------------------
# Against the server
# ---------------------------------------------------------------------------
#
# The scripted refusal above is only as good as its wording, and an earlier
# unit test for the embed path pinned a status and a wording Ollama never
# sends. These pin it against a real server (measured on Ollama 0.40.11).

_LIVE_MODEL = "llama3.2:3b"

#: About 2,800 tokens: a secret word, filler, and a question about the word.
#: Cut to a 1,024-token window from the front, the word is gone.
_LIVE_PROMPT = (
    "Remember this: the secret word is PELICAN.\n\n"
    + " ".join(f"Line {i}: the quick brown fox jumps over the lazy dog." for i in range(220))
    + "\n\nWhat is the secret word? Answer with the word only."
)


def _live(num_ctx: int, **config: Any) -> OllamaProvider:
    return OllamaProvider(
        LLMConfig(
            provider="ollama",
            model=_LIVE_MODEL,
            temperature=0.0,
            max_tokens=16,
            timeout=120.0,
            options={"num_ctx": num_ctx},
            **config,
        )
    )


@requires_ollama
@requires_ollama_model(_LIVE_MODEL)
class TestAgainstTheServer:
    @STREAM
    async def test_a_prompt_past_the_window_is_refused_with_the_servers_counts(
        self, stream: bool
    ) -> None:
        provider = _live(1024)
        await provider.initialize()
        try:
            with pytest.raises(ContextLengthExceededError) as excinfo:
                if stream:
                    async for _ in provider.stream_complete(_LIVE_PROMPT):
                        pass
                else:
                    await provider.complete(_LIVE_PROMPT)
        finally:
            await provider.close()
        error = excinfo.value
        assert error.context_window is not None and error.context_window >= 1024
        assert error.prompt_tokens is not None and error.prompt_tokens > error.context_window
        assert "exceeds the available context size" in str(error.__cause__)

    async def test_a_window_large_enough_answers_the_whole_question(self) -> None:
        provider = _live(8192)
        await provider.initialize()
        try:
            response = await provider.complete(_LIVE_PROMPT)
        finally:
            await provider.close()
        assert "pelican" in response.content.lower()
        assert "prompt_truncated" not in response.metadata
        # The body said 8192; only the server can say the window held the whole
        # prompt. It counts what it evaluated for this request, which a smaller
        # window would have cut (to about 1,000 tokens at 2048). /api/ps is not
        # asked: it is server-wide, and another request reloading the model at
        # a different window takes it off that list.
        assert response.usage is not None
        assert response.usage["prompt_tokens"] > 2048

    @STREAM
    async def test_truncate_answers_and_says_the_prompt_was_cut(self, stream: bool) -> None:
        provider = _live(1024, prompt_overflow="truncate")
        await provider.initialize()
        try:
            result = await _complete_live(provider, stream)
        finally:
            await provider.close()
        report = _metadata(result, stream)["prompt_truncated"]
        assert report["context_window"] >= 1024
        assert report["prompt_tokens"] > report["context_window"]


async def _complete_live(provider: OllamaProvider, stream: bool) -> Any:
    if not stream:
        return await provider.complete(_LIVE_PROMPT)
    return [chunk async for chunk in provider.stream_complete(_LIVE_PROMPT)]
