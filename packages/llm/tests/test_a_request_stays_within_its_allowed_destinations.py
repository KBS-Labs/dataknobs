"""A request is sent only where ``LLMConfig.allowed_destinations`` allows.

A caller that must keep its text on this machine, or within a network or a
cloud account it has approved, names the hosts. Every host a request would reach
has to be covered, a route that is not known is refused, and the refusal comes
before anything is sent. The first host is not enough: an Ollama server forwards
a cloud model, a Bedrock inference profile runs in another region, and a client
follows a redirect by sending the text again.

Driven through each real provider against a local server answering as its vendor
does (``_vendor_wire_server``), so "refused" is checked as "no request arrived".
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import pytest

from dataknobs_common.exceptions import ConfigurationError, OperationError, ValidationError
from dataknobs_common.testing import assert_structured_config_roundtrip
from dataknobs_llm import DestinationNotAllowedError
from dataknobs_llm.extraction import SchemaExtractor
from dataknobs_llm.fsm_integration.resources import AsyncLLMResource, LLMResource
from dataknobs_llm.llm.base import AsyncLLMProvider, LLMConfig
from dataknobs_llm.llm.destinations import destination_allowed
from dataknobs_llm.llm.providers import (
    CachingEmbedProvider,
    LLMProviderFactory,
    MemoryEmbeddingCache,
    create_embedding_provider,
    create_llm_provider,
)
from dataknobs_llm.llm.providers import ollama as ollama_module
from dataknobs_llm.llm.providers.bedrock import BedrockProvider, _config_without_redirects
from dataknobs_llm.llm.providers.echo import EchoProvider
from dataknobs_llm.llm.providers.ollama import OllamaProvider
from dataknobs_llm.testing import CapturingProvider

from _vendor_wire_server import VendorWireServer, start_vendor_wire_server

_ELSEWHERE = ["example.invalid"]


@pytest.fixture
async def wire() -> AsyncIterator[VendorWireServer]:
    server = await start_vendor_wire_server()
    server.ollama_tags = [
        {"name": "local:1b"},
        {"name": "big:cloud", "remote_host": "https://ollama.com:443", "remote_model": "big"},
        {"name": "copy:cloud"},
    ]
    try:
        yield server
    finally:
        await server.server.close()


# --------------------------------------------------------------------------
# What an entry covers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("entry", "hop", "allowed"),
    [
        ("local", "localhost", True),
        ("local", "127.0.0.1", True),
        ("local", "127.8.8.8", True),
        ("local", "::1", True),
        ("local", "::ffff:127.0.0.1", True),
        ("local", "10.0.0.1", False),
        ("local", "host.docker.internal", False),
        ("local", "localhost.example.com", False),
        ("local", "local", False),  # a machine of that name is not this one
        ("ollama.internal.example.com", "ollama.internal.example.com", True),
        ("Ollama.Internal.Example.com.", "ollama.internal.example.com", True),
        ("ollama.internal.example.com", "x.ollama.internal.example.com", False),
        ("*.example.com", "a.example.com", True),
        ("*.example.com", "a.b.example.com", True),
        ("*.example.com", "example.com", False),
        ("*.example.com", "notexample.com", False),
        ("*.example.com", "a.example.com.evil.net", False),
        ("10.2.3.4", "10.2.3.4", True),
        ("10.2.3.4", "10.2.3.40", False),
        ("10.0.0.0/8", "10.2.3.4", True),
        ("10.0.0.0/8", "::ffff:10.2.3.4", True),
        ("10.0.0.0/8", "11.2.3.4", False),
        ("10.0.0.0/8", "ten.example.com", False),
        ("fd00::/8", "fd12::1", True),
        ("127.0.0.0/8", "localhost", False),  # a name is not looked up
        # A hop that is a pattern is covered only by an entry covering all of it.
        ("*.amazonaws.com", "bedrock-runtime.*.amazonaws.com", True),
        ("bedrock-runtime.*.amazonaws.com", "bedrock-runtime.*.amazonaws.com", True),
        ("bedrock-runtime.*.amazonaws.com", "bedrock-runtime.us-east-1.amazonaws.com", True),
        ("bedrock-runtime.*.amazonaws.com", "s3.us-east-1.amazonaws.com", False),
        ("bedrock-runtime.us-east-1.amazonaws.com", "bedrock-runtime.*.amazonaws.com", False),
        ("*.us-east-1.amazonaws.com", "bedrock-runtime.*.amazonaws.com", False),
    ],
)
def test_an_entry_covers_what_it_says(entry: str, hop: str, allowed: bool) -> None:
    LLMConfig(provider="echo", model="m", allowed_destinations=[entry])
    assert destination_allowed(hop, [entry]) is allowed


@pytest.mark.parametrize(
    "entries",
    [
        "local",
        [],
        {"local": True},
        [""],
        ["*"],
        ["*."],
        ["example.*"],
        ["ex*mple.com"],
        ["https://api.openai.com/v1"],
        ["api.openai.com:443"],
        ["10.2.3"],
        ["10.2.3.4/8"],  # not a range's own address: which was meant?
        ["0.0.0.0.0/8"],
        ["a..b"],
        ["two words"],
        [None],
        [7],
        ["local", "http://x"],
    ],
)
def test_a_list_that_does_not_mean_what_it_says_is_refused(entries: Any) -> None:
    with pytest.raises(ValidationError, match="allowed_destinations"):
        LLMConfig(provider="echo", model="m", allowed_destinations=entries)


def test_the_list_survives_a_round_trip() -> None:
    assert_structured_config_roundtrip(
        LLMConfig(provider="echo", model="m", allowed_destinations=["local", "10.0.0.0/8"])
    )


# --------------------------------------------------------------------------
# Every provider, every method that sends
# --------------------------------------------------------------------------


def _settings(wire: VendorWireServer) -> dict[str, dict[str, Any]]:
    """What each built-in provider needs to reach *wire*, by registry key."""
    url = wire.base_url
    return {
        "anthropic": {"api_key": "k", "api_base": url},
        "bedrock": {
            "model": "amazon.titan-embed-text-v2:0",
            "options": {
                "region_name": "us-west-2",
                "endpoint_url": url,
                "aws_access_key_id": "k",
                "aws_secret_access_key": "s",
            },
        },
        "echo": {},
        "huggingface": {"api_key": "k", "api_base": f"{url}/hf"},
        "ollama": {"api_base": url, "model": "local:1b"},
        "openai": {"api_key": "k", "api_base": f"{url}/v1"},
    }


def _built_in() -> list[str]:
    """The registry's own providers, so a new one is held to this without an edit."""
    return [
        name
        for name in LLMProviderFactory.list_providers()
        if type(create_llm_provider({"provider": name, "model": "m"})).__module__.startswith(
            "dataknobs_llm."
        )
    ]


def _provider(wire: VendorWireServer, name: str, allowed: list[str] | None) -> AsyncLLMProvider:
    return create_llm_provider(
        {
            "provider": name,
            "model": "m",
            **_settings(wire)[name],
            "allowed_destinations": allowed,
        }
    )


async def _complete(provider: AsyncLLMProvider) -> Any:
    return await provider.complete("hi")


async def _stream(provider: AsyncLLMProvider) -> Any:
    return [chunk async for chunk in provider.stream_complete("hi")]


async def _embed(provider: AsyncLLMProvider) -> Any:
    return await provider.embed("hi")


_Send = Callable[[AsyncLLMProvider], Awaitable[Any]]
_SENDS = [
    pytest.param(_complete, id="complete"),
    pytest.param(_stream, id="stream"),
    pytest.param(_embed, id="embed"),
]


def _sends(provider: AsyncLLMProvider, send: _Send) -> bool:
    """Anthropic has no embeddings, so there is nothing there to check."""
    return not (provider.provider_name == "anthropic" and send is _embed)


@pytest.mark.parametrize("name", _built_in())
@pytest.mark.parametrize("send", _SENDS)
async def test_every_sending_method_checks_its_own_request(
    send: _Send, name: str, wire: VendorWireServer
) -> None:
    """Checked at the call, and not only when the provider starts.

    The limit is put on after ``initialize``, so a method that does not check
    sends. The allowed control shows the method would otherwise reach the server.
    """
    provider = _provider(wire, name, ["local"])
    if not _sends(provider, send):
        with pytest.raises(NotImplementedError):
            await send(provider)
        return
    await provider.initialize()
    try:
        await send(provider)
        assert bool(wire.prompts_sent_to) is (name != "echo")
        wire.requests.clear()

        provider.config = provider.config.clone(allowed_destinations=_ELSEWHERE)
        with pytest.raises(DestinationNotAllowedError) as refused:
            await send(provider)
    finally:
        await provider.close()

    assert wire.prompts_sent_to == []
    assert refused.value.sent is False
    assert refused.value.destination == ("local" if name == "echo" else "127.0.0.1")


@pytest.mark.parametrize("name", _built_in())
async def test_a_provider_outside_the_limit_does_not_start(
    name: str, wire: VendorWireServer
) -> None:
    provider = _provider(wire, name, _ELSEWHERE)

    with pytest.raises(DestinationNotAllowedError):
        await provider.initialize()

    assert not provider.is_initialized
    assert wire.requests == []
    assert wire.ollama_tags_asked == 0
    if name in ("openai", "anthropic"):  # the two that build a client to learn its address
        assert provider._client.is_closed()


async def test_a_server_named_local_is_not_this_machine() -> None:
    """Echo answers in process and calls its hop ``local``; a host can be called that too."""
    provider = OllamaProvider(
        LLMConfig(
            provider="ollama",
            model="m",
            api_base="http://local:11434",
            allowed_destinations=["local"],
        )
    )
    with pytest.raises(DestinationNotAllowedError, match="'local'"):
        await provider.initialize()


@pytest.mark.parametrize("name", ["openai", "anthropic", "huggingface", "ollama", "bedrock"])
@pytest.mark.parametrize("send", _SENDS)
@pytest.mark.parametrize("limited", [True, False])
async def test_a_redirect_is_not_followed_out(
    limited: bool, send: _Send, name: str, wire: VendorWireServer
) -> None:
    """The client would send the text again, to a host nothing checked."""
    outside = await start_vendor_wire_server()
    wire.redirect_to = outside.base_url.replace("127.0.0.1", "localhost")
    provider = _provider(wire, name, ["127.0.0.1"] if limited else None)
    try:
        if not _sends(provider, send):
            return
        if limited:
            with pytest.raises(OperationError):
                await send(provider)
        else:
            await send(provider)
    finally:
        await provider.close()
        await outside.server.close()

    assert len(wire.prompts_sent_to) == 1
    assert bool(outside.prompts_sent_to) is not limited


async def test_a_bedrock_client_keeps_its_own_config_without_redirects() -> None:
    """The config is rebuilt to turn redirects off, and loses nothing else."""
    from aiobotocore.config import AioConfig

    own = AioConfig(connector_args={"force_close": True}, read_timeout=7, user_agent_extra="acme")
    config = _config_without_redirects(own)

    assert (config.read_timeout, config.user_agent_extra) == (7, "acme")
    assert config.connector_args["force_close"] is True
    assert issubclass(config.http_session_cls, own.http_session_cls)
    assert own.http_session_cls is AioConfig().http_session_cls, "the caller's is untouched"


async def test_a_bedrock_client_that_would_follow_a_redirect_is_not_used(
    wire: VendorWireServer,
) -> None:
    """Another HTTP session class has no seam to turn redirects off, so nothing is sent."""
    from aiobotocore.config import AioConfig
    from aiobotocore.httpxsession import HttpxSession

    settings = _settings(wire)["bedrock"]
    provider = create_llm_provider(
        {
            "provider": "bedrock",
            "model": "m",
            **settings,
            "options": {
                **settings["options"],
                "extra_client_kwargs": {"config": AioConfig(http_session_cls=HttpxSession)},
            },
            "allowed_destinations": ["local"],
        }
    )
    try:
        with pytest.raises(ConfigurationError, match="does not follow redirects"):
            await provider.complete("hi")
    finally:
        await provider.close()
    assert wire.prompts_sent_to == []


async def test_a_refused_redirect_names_the_host(wire: VendorWireServer) -> None:
    wire.redirect_to = "http://user:secret@elsewhere.example.com"
    provider = _provider(wire, "ollama", ["local"])
    try:
        with pytest.raises(DestinationNotAllowedError, match="redirect") as refused:
            await provider.complete("hi")
    finally:
        await provider.close()

    assert refused.value.destination == "elsewhere.example.com"
    assert "secret" not in str(refused.value)


# --------------------------------------------------------------------------
# Ollama: the server may not be the last stop
# --------------------------------------------------------------------------


def _ollama(wire: VendorWireServer, model: str = "local:1b", **extra: Any) -> OllamaProvider:
    return OllamaProvider(
        LLMConfig(
            provider="ollama",
            model=model,
            api_base=wire.base_url,
            **{"allowed_destinations": ["local"], **extra},
        )
    )


@pytest.mark.parametrize("send", _SENDS)
async def test_a_model_the_server_forwards_is_refused(send: _Send, wire: VendorWireServer) -> None:
    provider = _ollama(wire, "big:cloud")
    try:
        await provider.initialize()  # its own address is allowed
        with pytest.raises(DestinationNotAllowedError) as refused:
            await send(provider)
    finally:
        await provider.close()

    assert refused.value.destination == "ollama.com"
    assert refused.value.model == "big:cloud"
    assert wire.prompts_sent_to == []


async def test_a_forwarded_model_is_sent_where_its_server_is_allowed(
    wire: VendorWireServer,
) -> None:
    provider = _ollama(wire, "big:cloud", allowed_destinations=["local", "ollama.com"])
    try:
        await provider.complete("hi")
    finally:
        await provider.close()
    assert wire.prompts_sent_to == ["/api/chat"]


async def test_a_model_named_per_call_is_checked_as_itself(wire: VendorWireServer) -> None:
    provider = _ollama(wire)
    try:
        await provider.complete("hi")
        with pytest.raises(DestinationNotAllowedError) as refused:
            await provider.complete("hi", config_overrides={"model": "big:cloud"})
    finally:
        await provider.close()

    assert refused.value.model == "big:cloud"
    assert wire.prompts_sent_to == ["/api/chat"]


@pytest.mark.parametrize(
    ("model", "options", "reason"),
    [
        ("copy:cloud", {}, "without saying where"),
        ("absent:1b", {}, "does not list"),
        ("local:1b", {"model_metadata_live": False}, "model_metadata_live"),
    ],
)
async def test_a_route_that_is_not_known_is_refused(
    model: str, options: dict[str, Any], reason: str, wire: VendorWireServer
) -> None:
    provider = _ollama(wire, model, options=options)
    try:
        with pytest.raises(DestinationNotAllowedError, match=reason) as refused:
            await provider.complete("hi")
    finally:
        await provider.close()

    assert refused.value.destination is None
    assert wire.prompts_sent_to == []


async def test_one_failed_poll_does_not_refuse_until_the_next_is_due(
    wire: VendorWireServer,
) -> None:
    provider = _ollama(wire)
    try:
        await provider.complete("hi")
        wire.ollama_tags_failure = "refused"
        await provider.refresh_model_metadata()
        with pytest.raises(DestinationNotAllowedError, match="could not be reached"):
            await provider.complete("hi")

        wire.ollama_tags_failure = None
        await provider.complete("hi")
    finally:
        await provider.close()
    assert wire.prompts_sent_to == ["/api/chat", "/api/chat"]


async def test_a_model_the_server_does_not_list_costs_no_poll_per_call(
    wire: VendorWireServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _ollama(wire, "absent:1b")
    try:
        await provider.refresh_model_metadata()
        asked = wire.ollama_tags_asked
        for _ in range(3):
            with pytest.raises(DestinationNotAllowedError):
                await provider.complete("hi")
        assert wire.ollama_tags_asked == asked

        # Once the listing is no longer fresh it is read again, so a model
        # pulled since is found.
        monkeypatch.setattr(ollama_module, "_ROUTE_REREAD_SECS", 0.0)
        wire.ollama_tags.append({"name": "absent:1b"})
        await provider.complete("hi")
        assert wire.ollama_tags_asked == asked + 1
    finally:
        await provider.close()


async def test_calls_waiting_on_one_failed_poll_share_it(wire: VendorWireServer) -> None:
    """Each polling in turn would hold the last for the sum of their timeouts."""
    provider = _ollama(wire)
    try:
        await provider.complete("hi")
        wire.ollama_tags_failure = "refused"
        await provider.refresh_model_metadata()
        asked = wire.ollama_tags_asked

        results = await asyncio.gather(
            *(provider.complete("hi") for _ in range(5)), return_exceptions=True
        )
    finally:
        await provider.close()

    assert all(isinstance(result, DestinationNotAllowedError) for result in results)
    assert wire.ollama_tags_asked == asked + 1


@pytest.mark.parametrize("send", _SENDS)
@pytest.mark.parametrize(
    ("fields", "destination"),
    [
        ({"remote_host": "https://ollama.com:443", "remote_model": "big"}, "ollama.com"),
        ({"remote_model": "big"}, None),
    ],
)
async def test_a_reply_made_outside_the_limit_is_withheld(
    fields: dict[str, Any],
    destination: str | None,
    send: _Send,
    wire: VendorWireServer,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The listing said it would stay. It did not, and the caller is told."""
    wire.ollama_reply_fields = fields
    provider = _ollama(wire)
    try:
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(DestinationNotAllowedError) as refused,
        ):
            await send(provider)
    finally:
        await provider.close()

    assert (refused.value.sent, refused.value.destination) == (True, destination)
    assert any("has left" in r.getMessage() for r in caplog.records if r.levelname == "ERROR")


async def test_each_text_of_a_batch_is_checked(wire: VendorWireServer) -> None:
    """One request per text, and the server may start forwarding between two."""
    provider = _ollama(wire)
    post = provider._post_embed

    async def post_then_forward(text: str, *, truncate: bool) -> dict[str, Any]:
        data = await post(text, truncate=truncate)
        wire.ollama_tags[0]["remote_host"] = "https://ollama.com:443"
        await provider.refresh_model_metadata()
        return data

    provider._post_embed = post_then_forward  # type: ignore[method-assign]
    try:
        with pytest.raises(DestinationNotAllowedError) as refused:
            await provider.embed(["one", "two", "three"])
    finally:
        await provider.close()

    assert refused.value.destination == "ollama.com"
    assert [r.body["input"] for r in wire.requests if r.path == "/api/embed"] == ["one"]


async def test_a_prompt_sent_again_is_checked_again(wire: VendorWireServer) -> None:
    """``prompt_overflow="truncate"`` sends a refused prompt a second time."""
    provider = _ollama(wire, prompt_overflow="truncate")
    await provider.refresh_model_metadata()  # so the refusal answers the prompt
    wire.refusals.append(
        (
            400,
            {
                "error": {
                    "type": "exceed_context_size_error",
                    "message": "the input length exceeds the context length",
                    "n_prompt_tokens": 9,
                    "n_ctx": 4,
                }
            },
        )
    )
    refused_chat = provider._refused_chat

    async def refuse_then_forward(*args: Any, **kwargs: Any) -> Any:
        refusal = await refused_chat(*args, **kwargs)
        wire.ollama_tags[0]["remote_host"] = "https://ollama.com:443"
        await provider.refresh_model_metadata()
        return refusal

    provider._refused_chat = refuse_then_forward  # type: ignore[method-assign]
    try:
        with pytest.raises(DestinationNotAllowedError):
            await provider.complete("hi")
    finally:
        await provider.close()
    assert wire.prompts_sent_to == ["/api/chat"]


@pytest.mark.parametrize("forwarded_first", [True, False])
async def test_two_listed_names_the_lookup_cannot_tell_apart_are_not_a_known_route(
    forwarded_first: bool, wire: VendorWireServer
) -> None:
    """Names are looked up without their case, so either entry may be the one meant."""
    forwarded = {"name": "Foo:1b", "remote_host": "https://ollama.com:443", "remote_model": "f"}
    both = [forwarded, {"name": "foo:1b"}]
    wire.ollama_tags[:] = both if forwarded_first else both[::-1]
    provider = _ollama(wire, "Foo:1b")
    try:
        with pytest.raises(DestinationNotAllowedError):
            await provider.complete("hi")
    finally:
        await provider.close()
    assert wire.prompts_sent_to == []


# --------------------------------------------------------------------------
# Bedrock: another region may serve the model
# --------------------------------------------------------------------------

_EAST = "bedrock-runtime.us-east-1.amazonaws.com"
_PROFILE = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"


@pytest.mark.parametrize(
    ("allowed", "model", "sends"),
    [
        ([_EAST], "amazon.nova-lite-v1:0", True),
        ([_EAST], _PROFILE, False),
        (["*.us-east-1.amazonaws.com"], _PROFILE, False),
        (["*.amazonaws.com"], _PROFILE, True),
        (["bedrock-runtime.*.amazonaws.com"], _PROFILE, True),
    ],
)
async def test_a_profile_needs_every_region_allowed(
    allowed: list[str], model: str, sends: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked of the check itself: the hosts are AWS's, so nothing is sent."""
    for name in ("AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "AWS_USE_FIPS_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    provider = BedrockProvider(
        LLMConfig(
            provider="bedrock",
            model="amazon.nova-lite-v1:0",
            options={"region_name": "us-east-1"},
            allowed_destinations=allowed,
        )
    )
    await provider.initialize()
    if sends:
        await provider._check_route(model)
    else:
        with pytest.raises(DestinationNotAllowedError, match="amazonaws"):
            await provider._check_route(model)


@pytest.mark.parametrize("send", _SENDS)
async def test_a_bedrock_endpoint_that_changed_since_the_start_is_refused(
    send: _Send, wire: VendorWireServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each request makes a client, which reads the endpoint and region again."""
    outside = await start_vendor_wire_server()
    settings = _settings(wire)["bedrock"]
    options = {k: v for k, v in settings["options"].items() if k != "endpoint_url"}
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", wire.base_url)
    provider = create_llm_provider(
        {
            "provider": "bedrock",
            "model": settings["model"],
            "options": options,
            "allowed_destinations": ["127.0.0.1"],
        }
    )
    try:
        await send(provider)
        assert len(wire.prompts_sent_to) == 1

        monkeypatch.setenv(
            "AWS_ENDPOINT_URL_BEDROCK_RUNTIME",
            outside.base_url.replace("127.0.0.1", "localhost"),
        )
        with pytest.raises(DestinationNotAllowedError) as refused:
            await send(provider)
    finally:
        await provider.close()
        await outside.server.close()

    assert outside.prompts_sent_to == []
    assert (refused.value.destination, refused.value.sent) == ("localhost", False)
    assert refused.value.model == settings["model"]


async def test_bedrock_with_no_region_is_refused_at_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    provider = BedrockProvider(
        LLMConfig(
            provider="bedrock",
            model="amazon.nova-lite-v1:0",
            allowed_destinations=["*.amazonaws.com"],
        )
    )
    await provider.initialize()
    with pytest.raises(DestinationNotAllowedError, match="not known"):
        await provider.complete("hi")


# --------------------------------------------------------------------------
# Nothing widens it, and nothing ignores it
# --------------------------------------------------------------------------


async def test_a_call_cannot_change_the_limit() -> None:
    provider = EchoProvider(
        LLMConfig(provider="echo", model="m", allowed_destinations=["example.com"])
    )
    provider._is_initialized = True
    with pytest.raises(ValueError, match="allowed_destinations"):
        await provider.complete("hi", config_overrides={"allowed_destinations": ["local"]})
    with pytest.raises(ValidationError, match="allowed_destinations"):
        await provider.complete("hi", allowed_destinations=["local"])

    # A preset's values are not checked against the overridable fields.
    EchoProvider.register_preset("unlimited", {"allowed_destinations": None})
    try:
        with pytest.raises(DestinationNotAllowedError):
            await provider.complete("hi", config_overrides={"preset": "unlimited"})
    finally:
        EchoProvider._override_presets.pop("unlimited")


def test_a_provider_that_does_not_check_refuses_a_limit() -> None:
    class Unchecked(EchoProvider):
        enforces_allowed_destinations = False

    Unchecked(LLMConfig(provider="echo", model="m"))
    with pytest.raises(ValidationError, match="Unchecked"):
        Unchecked(LLMConfig(provider="echo", model="m", allowed_destinations=["local"]))


@pytest.mark.parametrize("method", ["initialize", "complete", "stream_complete", "embed"])
def test_a_subclass_that_sends_its_own_way_says_again_that_it_checks(method: str) -> None:
    """The built-in's word covers the built-in's methods, not their replacements."""

    async def own(self: Any, *args: Any, **kwargs: Any) -> Any: ...

    limited = LLMConfig(provider="echo", model="m", allowed_destinations=["local"])
    silent = type("Silent", (EchoProvider,), {method: own})
    mixed = type("Mixed", (type("Mixin", (), {method: own}), EchoProvider), {})
    for cls in (silent, mixed):
        cls(LLMConfig(provider="echo", model="m"))
        with pytest.raises(ValidationError, match=method):
            cls(limited)

    type("Says", (silent,), {"enforces_allowed_destinations": True})(limited)
    type("Plain", (EchoProvider,), {"describe": own})(limited)


async def test_a_wrapper_is_held_to_what_it_wraps(wire: VendorWireServer) -> None:
    cloud = _ollama(wire, "big:cloud")
    cached = CachingEmbedProvider(cloud, MemoryEmbeddingCache())
    await cached.initialize()
    try:
        with pytest.raises(DestinationNotAllowedError):
            await cached.embed("hi")
        with pytest.raises(DestinationNotAllowedError):
            await CapturingProvider(cloud).complete("hi")
    finally:
        await cached.close()
    assert wire.prompts_sent_to == []


async def _from_flat_embedding() -> Any:
    return await create_embedding_provider(
        {"embedding_provider": "echo", "embedding_model": "m", "allowed_destinations": ["local"]}
    )


async def _from_nested_embedding() -> Any:
    return await create_embedding_provider(
        {"embedding": {"provider": "echo", "model": "m", "allowed_destinations": ["local"]}}
    )


async def _from_flat_beside_nested_embedding() -> Any:
    return await create_embedding_provider(
        {"embedding": {"provider": "echo", "model": "m"}, "allowed_destinations": ["local"]}
    )


async def _from_extractor() -> Any:
    return SchemaExtractor.from_config(
        {"provider": "echo", "model": "m", "allowed_destinations": ["local"]}
    ).provider


async def _from_async_resource() -> Any:
    resource = AsyncLLMResource("r", "echo", "m", allowed_destinations=["local"])
    return await resource._get_provider()


async def _from_sync_resource() -> Any:
    resource = LLMResource("r", "echo", "m", allowed_destinations=["local"])
    return create_llm_provider(resource._provider_config("m"))


@pytest.mark.parametrize(
    "build",
    [
        _from_flat_embedding,
        _from_nested_embedding,
        _from_flat_beside_nested_embedding,
        _from_extractor,
        _from_async_resource,
        _from_sync_resource,
    ],
)
async def test_every_way_to_configure_a_provider_carries_the_limit(
    build: Callable[[], Awaitable[Any]],
) -> None:
    """Each copies the keys it knows, and a limit it dropped would be no limit."""
    provider = await build()
    assert provider.config.allowed_destinations == ["local"]


@pytest.mark.parametrize("inside", [["local"], None])
async def test_a_limit_beside_an_embedding_section_may_repeat_it(inside: list[str] | None) -> None:
    """``None`` inside states no limit, so it does not lift the one beside it."""
    provider = await create_embedding_provider(
        {
            "embedding": {"provider": "echo", "model": "m", "allowed_destinations": inside},
            "allowed_destinations": ["local"],
        }
    )
    assert provider.config.allowed_destinations == ["local"]


async def test_two_limits_that_disagree_are_refused() -> None:
    """Either could be the stricter, so neither is chosen over the other."""
    with pytest.raises(ValidationError, match="allowed_destinations"):
        await create_embedding_provider(
            {
                "embedding": {
                    "provider": "echo",
                    "model": "m",
                    "allowed_destinations": ["10.0.0.0/8"],
                },
                "allowed_destinations": ["local"],
            }
        )
