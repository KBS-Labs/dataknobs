"""``LLMConfig.prompt_overflow``: a chat prompt longer than the window.

The rule is the embedding rule's: a stated policy is honoured or refused by
name, never ignored. ``"refuse"`` (the default) raises
:class:`~dataknobs_llm.exceptions.ContextLengthExceededError`; ``"truncate"``
lets the provider cut the prompt and report the cut. Most vendors refuse an
over-long prompt themselves and cannot be told to cut one, so they honour
only ``"refuse"`` and refuse ``"truncate"`` before any request.

The Ollama half, at its HTTP boundary, is ``test_ollama_chat_overflow.py``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest

from dataknobs_common.exceptions import ValidationError
from dataknobs_llm.exceptions import ContextLengthExceededError
from dataknobs_llm.llm.base import (
    PROMPT_OVERFLOW_POLICIES,
    AsyncLLMProvider,
    LLMConfig,
    LLMMessage,
    PromptOverflow,
)
from dataknobs_llm.llm.providers import LLMProviderFactory, create_llm_provider
from dataknobs_llm.llm.providers.base import SyncProviderAdapter
from dataknobs_llm.llm.providers.caching import CachingEmbedProvider, MemoryEmbeddingCache
from dataknobs_llm.llm.providers.echo import EchoProvider
from dataknobs_llm.testing import CapturingProvider

#: Echo's synthetic window, in words, and a conversation of nine words.
_WINDOW = 4
_CONVERSATION = [
    LLMMessage(role="system", content="alpha bravo"),
    LLMMessage(role="user", content="charlie delta echo"),
    LLMMessage(role="assistant", content="foxtrot"),
    LLMMessage(role="user", content="golf hotel india"),
]


def _echo(policy: str = "refuse", **options: Any) -> EchoProvider:
    return EchoProvider(
        LLMConfig(
            provider="echo",
            model="e",
            prompt_overflow=policy,  # type: ignore[arg-type]
            options={"prompt_window": _WINDOW, **options},
        )
    )


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


# ---------------------------------------------------------------------------
# The setting
# ---------------------------------------------------------------------------


def test_refusing_is_the_default() -> None:
    assert LLMConfig(provider="echo", model="e").prompt_overflow == "refuse"


def test_the_policies_are_listed_where_the_config_is() -> None:
    assert PROMPT_OVERFLOW_POLICIES == ("refuse", "truncate")
    policy: PromptOverflow = "truncate"
    assert policy in PROMPT_OVERFLOW_POLICIES


@pytest.mark.parametrize("build", ["direct", "from_dict", "clone"])
def test_an_unknown_policy_is_refused_naming_the_ones_there_are(build: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        if build == "direct":
            LLMConfig(provider="echo", model="e", prompt_overflow="cut")  # type: ignore[arg-type]
        elif build == "from_dict":
            LLMConfig.from_dict({"provider": "echo", "model": "e", "prompt_overflow": "cut"})
        else:
            LLMConfig(provider="echo", model="e").clone(prompt_overflow="cut")
    message = str(excinfo.value)
    assert "prompt_overflow" in message
    assert "'refuse'" in message
    assert "'truncate'" in message
    assert "cut" in message


async def test_a_per_call_override_can_opt_in() -> None:
    provider = _echo("refuse")
    response = await provider.complete(
        _CONVERSATION, config_overrides={"prompt_overflow": "truncate"}
    )
    assert "prompt_truncated" in response.metadata


async def test_a_per_call_override_is_checked() -> None:
    provider = _echo()
    with pytest.raises(ValidationError):
        await provider.complete("hi", config_overrides={"prompt_overflow": "cut"})


# ---------------------------------------------------------------------------
# Every provider honours it or refuses it by name
# ---------------------------------------------------------------------------

#: The providers that honour ``"truncate"``, each with its own proof. A
#: provider that starts declaring the policy has to join this set.
_HONOURING = {"echo", "ollama"}


@pytest.mark.parametrize("name", LLMProviderFactory.list_providers())
def test_every_provider_honours_truncation_or_refuses_it_by_name(name: str) -> None:
    """The registry is the population, so a provider added later is covered.

    Refused in the request-shaping step every provider's request builder
    calls, so before anything is sent and the same for both chat methods.
    """
    provider = create_llm_provider(
        LLMConfig(provider=name, model="m", api_key="k", prompt_overflow="truncate")
    )
    if "truncate" in provider._prompt_overflow_policies:
        assert name in _HONOURING, f"{name} declares truncation and nothing here proves it"
        assert provider.prompt_overflow_policy() == "truncate"
        return
    with pytest.raises(ValidationError) as excinfo:
        provider._shape_request_params(provider.config)
    assert type(provider).__name__ in str(excinfo.value)
    assert "prompt_overflow" in str(excinfo.value)


@pytest.mark.parametrize("name", LLMProviderFactory.list_providers())
def test_every_provider_honours_refusal(name: str) -> None:
    provider = create_llm_provider(LLMConfig(provider=name, model="m", api_key="k"))
    assert provider.prompt_overflow_policy() == "refuse"


def test_the_policy_is_read_from_the_config_it_is_given() -> None:
    provider = create_llm_provider(LLMConfig(provider="openai", model="m", api_key="k"))
    with pytest.raises(ValidationError, match="OpenAIProvider"):
        provider.prompt_overflow_policy(provider.config.clone(prompt_overflow="truncate"))


def _cached(inner: AsyncLLMProvider) -> CachingEmbedProvider:
    return CachingEmbedProvider(inner, MemoryEmbeddingCache())


_WRAPPERS: dict[str, Callable[[AsyncLLMProvider], Any]] = {
    "capturing": CapturingProvider,
    "caching": _cached,
    "sync-bridge": SyncProviderAdapter,
    "cache over capture": lambda p: _cached(CapturingProvider(p)),
}


@pytest.mark.parametrize("wrap", _WRAPPERS.values(), ids=_WRAPPERS.keys())
def test_a_wrapper_answers_with_the_wrapped_providers_policy(
    wrap: Callable[[AsyncLLMProvider], Any],
) -> None:
    assert wrap(_echo("truncate")).prompt_overflow_policy() == "truncate"
    assert wrap(_echo("refuse")).prompt_overflow_policy() == "refuse"
    refusing = create_llm_provider(
        LLMConfig(provider="openai", model="m", api_key="k", prompt_overflow="truncate")
    )
    with pytest.raises(ValidationError, match="OpenAIProvider"):
        wrap(refusing).prompt_overflow_policy()


# ---------------------------------------------------------------------------
# Echo, against a synthetic window
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
async def test_echo_refuses_an_over_long_prompt_with_the_counts(stream: bool) -> None:
    provider = _echo()
    with pytest.raises(ContextLengthExceededError) as excinfo:
        if stream:
            async for _ in provider.stream_complete(_CONVERSATION):
                pass
        else:
            await provider.complete(_CONVERSATION)
    assert excinfo.value.prompt_tokens == 9
    assert excinfo.value.context_window == _WINDOW


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
async def test_echo_truncates_to_the_last_words_and_reports(
    stream: bool, caplog: pytest.LogCaptureFixture
) -> None:
    provider = _echo("truncate")
    with caplog.at_level(logging.WARNING):
        if stream:
            chunks = [c async for c in provider.stream_complete(_CONVERSATION)]
            content = "".join(c.delta for c in chunks)
            metadata = chunks[-1].metadata
        else:
            response = await provider.complete(_CONVERSATION)
            content, metadata = response.content, response.metadata

    sent = provider.get_last_call()["messages"]
    assert [(m.role, m.content) for m in sent] == [
        ("assistant", "foxtrot"),
        ("user", "golf hotel india"),
    ]
    assert content == "Echo: golf hotel india"
    assert metadata["prompt_truncated"] == {"prompt_tokens": 9, "context_window": _WINDOW}
    [report] = _warnings(caplog)
    assert "9" in report and str(_WINDOW) in report
    assert "golf" not in report


async def test_echo_cuts_inside_a_message_at_the_boundary() -> None:
    provider = EchoProvider(
        LLMConfig(
            provider="echo", model="e", prompt_overflow="truncate", options={"prompt_window": 5}
        )
    )
    await provider.complete(_CONVERSATION)
    sent = provider.get_last_call()["messages"]
    assert [(m.role, m.content) for m in sent] == [
        ("user", "echo"),
        ("assistant", "foxtrot"),
        ("user", "golf hotel india"),
    ]


@pytest.mark.parametrize("policy", ["refuse", "truncate"])
async def test_echo_leaves_a_prompt_that_fits_alone(
    policy: str, caplog: pytest.LogCaptureFixture
) -> None:
    provider = _echo(policy)
    with caplog.at_level(logging.WARNING):
        response = await provider.complete("golf hotel")
    assert response.content == "Echo: golf hotel"
    assert "prompt_truncated" not in response.metadata
    assert _warnings(caplog) == []


async def test_echo_without_a_window_is_unchanged() -> None:
    plain = EchoProvider(LLMConfig(provider="echo", model="e"))
    cutting = EchoProvider(LLMConfig(provider="echo", model="e", prompt_overflow="truncate"))
    first = await plain.complete(_CONVERSATION)
    second = await cutting.complete(_CONVERSATION)
    assert (first.content, first.metadata) == (second.content, second.metadata)
    assert plain.get_last_call()["messages"] == _CONVERSATION


@pytest.mark.parametrize("key", ["prompt_window", "embedding_window"])
@pytest.mark.parametrize("value", [0, -1, True, "abc", 1.5, "0"], ids=repr)
def test_a_bad_echo_window_is_refused_where_it_is_configured(key: str, value: Any) -> None:
    """A window of no words would answer an empty conversation; refuse it at once."""
    with pytest.raises(ValidationError, match=key):
        EchoProvider(LLMConfig(provider="echo", model="e", options={key: value}))


@pytest.mark.parametrize("key", ["prompt_window", "embedding_window"])
def test_an_echo_window_given_as_a_digit_string_is_read_as_a_number(key: str) -> None:
    provider = EchoProvider(LLMConfig(provider="echo", model="e", options={key: "12"}))
    assert getattr(provider, key) == 12


# ---------------------------------------------------------------------------
# The error
# ---------------------------------------------------------------------------


def test_the_error_still_constructs_from_a_message_alone() -> None:
    error = ContextLengthExceededError("too long")
    assert str(error) == "too long"
    assert error.prompt_tokens is None
    assert error.context_window is None
    assert isinstance(error, ValidationError)


def test_the_error_carries_the_counts_it_is_given() -> None:
    error = ContextLengthExceededError("too long", prompt_tokens=10, context_window=8)
    assert (error.prompt_tokens, error.context_window) == (10, 8)
    assert error.context == {}
