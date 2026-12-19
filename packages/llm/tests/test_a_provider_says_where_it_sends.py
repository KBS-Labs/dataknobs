"""A provider says which server serves it, and where a request goes from there.

A caller recording what answered needs the server as well as the model: which
endpoint, and for Ollama which release. A caller that must keep its text
within a boundary needs every host a request reaches, and the first is not
always the last. An Ollama server lists cloud models beside installed ones and
forwards their requests; a Bedrock cross-region inference profile is served in
whichever region has room.

``get_server_info()`` and ``get_route()`` answer both. They read the transport
a provider built rather than its configuration, since a vendor's SDK takes its
address from the environment when the configuration gives none. What cannot be
known is ``None``, never a guess that the text stayed put.

Driven through each real provider against a local server answering as its
vendor does (``_vendor_wire_server``), or, where the client alone decides the
address, without sending anything.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from dataknobs_common.testing import assert_structured_config_roundtrip, requires_ollama_model
from dataknobs_llm import ServerInfo
from dataknobs_llm.llm.base import AsyncLLMProvider, LLMConfig, LLMProvider
from dataknobs_llm.llm.providers.anthropic import AnthropicProvider
from dataknobs_llm.llm.providers.bedrock import BedrockProvider
from dataknobs_llm.llm.providers.echo import EchoProvider
from dataknobs_llm.llm.providers.huggingface import HuggingFaceProvider
from dataknobs_llm.llm.providers.ollama import OllamaProvider
from dataknobs_llm.llm.providers.openai import OpenAIProvider

from _vendor_wire_server import VendorWireServer, start_vendor_wire_server

_CLOUD_HOST = "https://ollama.com:443"


def _tag(name: str, **extra: Any) -> dict[str, Any]:
    return {"name": name, "model": name, "size": 1, "digest": f"sha-{name}", "details": {}, **extra}


@pytest.fixture
async def wire() -> AsyncIterator[VendorWireServer]:
    server = await start_vendor_wire_server()
    server.ollama_version = "0.40.11"
    server.ollama_tags = [
        _tag("local:1b"),
        _tag("big:cloud", remote_host=_CLOUD_HOST, remote_model="big"),
    ]
    try:
        yield server
    finally:
        await server.server.close()


@pytest.fixture
async def ollama(wire: VendorWireServer) -> AsyncIterator[OllamaProvider]:
    provider = _ollama(wire)
    try:
        yield provider
    finally:
        await provider.close()


def _ollama(wire: VendorWireServer, model: str = "local:1b", **extra: Any) -> OllamaProvider:
    return OllamaProvider(
        LLMConfig(provider="ollama", model=model, api_base=wire.base_url, **extra)
    )


# --------------------------------------------------------------------------
# An Ollama model that runs elsewhere
# --------------------------------------------------------------------------


async def test_a_forwarded_model_says_where_it_runs(ollama: OllamaProvider) -> None:
    await ollama.refresh_model_metadata()

    build = ollama.get_model_build("big:cloud")
    assert build is not None
    assert (build.remote_host, build.remote_model) == (_CLOUD_HOST, "big")


async def test_a_forwarding_address_is_recorded_without_its_credentials(
    wire: VendorWireServer, ollama: OllamaProvider
) -> None:
    secret = "https://user:secret@cloud.example.com:443?key=secret"
    wire.ollama_tags.append(_tag("keyed:1b", remote_host=secret, remote_model="keyed"))
    wire.ollama_reply_fields = {"remote_host": secret}
    await ollama.refresh_model_metadata()

    build = ollama.get_model_build("keyed:1b")
    assert build is not None
    assert build.remote_host == "https://cloud.example.com:443"
    reply = await _reply_metadata(ollama, stream=False)
    assert reply["remote_host"] == "https://cloud.example.com:443"


async def test_an_installed_model_names_no_other_server(ollama: OllamaProvider) -> None:
    await ollama.refresh_model_metadata()

    build = ollama.get_model_build()
    assert build is not None
    assert (build.remote_host, build.remote_model) == (None, None)


@pytest.mark.parametrize("stream", [False, True])
async def test_a_forwarded_reply_says_where_it_ran(
    stream: bool, wire: VendorWireServer, ollama: OllamaProvider
) -> None:
    wire.ollama_reply_fields = {"remote_host": _CLOUD_HOST, "remote_model": "big"}

    metadata = await _reply_metadata(ollama, stream)

    assert metadata["remote_host"] == _CLOUD_HOST
    assert metadata["remote_model"] == "big"


@pytest.mark.parametrize("stream", [False, True])
async def test_a_reply_the_server_made_itself_names_no_other(
    stream: bool, ollama: OllamaProvider
) -> None:
    metadata = await _reply_metadata(ollama, stream)

    assert "remote_host" not in metadata
    assert "remote_model" not in metadata


async def _reply_metadata(provider: AsyncLLMProvider, stream: bool) -> dict[str, Any]:
    if not stream:
        return (await provider.complete("hi")).metadata
    return [chunk async for chunk in provider.stream_complete("hi")][-1].metadata


# --------------------------------------------------------------------------
# Ollama's server
# --------------------------------------------------------------------------


async def test_ollama_reports_its_address_and_release(
    wire: VendorWireServer, ollama: OllamaProvider
) -> None:
    await ollama.refresh_model_metadata()

    assert ollama.get_server_info() == ServerInfo(
        kind="ollama", endpoint=wire.base_url, host="127.0.0.1", version="0.40.11"
    )


async def test_an_upgraded_server_is_seen_at_the_next_refresh(
    wire: VendorWireServer, ollama: OllamaProvider
) -> None:
    await ollama.refresh_model_metadata()
    wire.ollama_version = "0.41.0"
    assert _version(ollama) == "0.40.11"

    await ollama.refresh_model_metadata()

    assert _version(ollama) == "0.41.0"


@pytest.mark.parametrize("answer", [None, 41, ""])
async def test_a_server_that_gives_no_version_still_gives_its_models(
    answer: Any, wire: VendorWireServer, ollama: OllamaProvider
) -> None:
    wire.ollama_version = answer

    await ollama.refresh_model_metadata()

    assert _version(ollama) is None
    assert ollama.get_model_build() is not None


async def test_the_address_is_known_before_any_request(
    wire: VendorWireServer, ollama: OllamaProvider
) -> None:
    info = ollama.get_server_info()
    assert info is not None
    assert (info.endpoint, info.version) == (wire.base_url, None)


def _version(provider: OllamaProvider) -> str | None:
    info = provider.get_server_info()
    assert info is not None
    return info.version


# --------------------------------------------------------------------------
# Ollama's route
# --------------------------------------------------------------------------


async def test_an_ollama_route_follows_the_listing(ollama: OllamaProvider) -> None:
    await ollama.refresh_model_metadata()

    assert ollama.get_route() == ("127.0.0.1",)
    assert ollama.get_route("big:cloud") == ("127.0.0.1", "ollama.com")


async def test_a_route_the_listing_does_not_settle_is_unknown(
    wire: VendorWireServer, ollama: OllamaProvider
) -> None:
    """Not listed, or not read yet: the server may forward it, so no claim."""
    assert ollama.get_route() is None

    wire.ollama_tags.append(_tag("odd:cloud", remote_model="odd"))
    wire.ollama_tags.append(_tag("bad:cloud", remote_host=7))
    await ollama.refresh_model_metadata()

    assert ollama.get_route("absent:1b") is None
    assert ollama.get_route("odd:cloud") is None, "forwarded, to a server it does not name"
    assert ollama.get_route("bad:cloud") is None, "forwarded, to a name that cannot be read"


@pytest.mark.parametrize("name", ["copy:cloud", "copy:20b-cloud", "Copy:CLOUD"])
async def test_a_cloud_name_listed_without_a_host_is_unknown(
    name: str, wire: VendorWireServer, ollama: OllamaProvider
) -> None:
    """The server forwards by the name alone, whatever its listing says."""
    wire.ollama_tags.append(_tag(name))
    await ollama.refresh_model_metadata()

    assert ollama.get_route(name) is None


@pytest.mark.parametrize("failure", ["refused", "timeout", "malformed"])
async def test_a_refresh_that_fails_leaves_the_route_unknown(
    failure: str, wire: VendorWireServer
) -> None:
    """An old answer may be wrong by now, and nothing tells the caller it is old."""
    provider = _ollama(wire, options={"model_metadata_refresh_timeout": 0.3})
    try:
        await provider.refresh_model_metadata()
        assert provider.get_route() == ("127.0.0.1",)

        wire.ollama_tags_failure = failure
        await provider.refresh_model_metadata()

        assert provider.get_route() is None
        assert _version(provider) is None

        wire.ollama_tags_failure = None
        await provider.refresh_model_metadata()
        assert provider.get_route() == ("127.0.0.1",)
    finally:
        await provider.close()


async def test_a_pinned_build_does_not_hide_a_forwarding_server(wire: VendorWireServer) -> None:
    """A pin replaces the whole reported build; the route still reads the server's."""
    provider = _ollama(
        wire, "big:cloud", model_profile_overrides={"build": {"digest": "sha-pinned"}}
    )
    try:
        await provider.refresh_model_metadata()
        build = provider.get_model_build()
        route = provider.get_route()
    finally:
        await provider.close()

    assert build is not None and build.digest == "sha-pinned"
    assert route == ("127.0.0.1", "ollama.com")


# --------------------------------------------------------------------------
# SDK-backed providers: the client's address, not the configuration's
# --------------------------------------------------------------------------

_SDK_PROVIDERS = [
    pytest.param(OpenAIProvider, "openai", "OPENAI_BASE_URL", "api.openai.com", id="openai"),
    pytest.param(
        AnthropicProvider, "anthropic", "ANTHROPIC_BASE_URL", "api.anthropic.com", id="anthropic"
    ),
]


@pytest.mark.parametrize(("cls", "kind", "variable", "default"), _SDK_PROVIDERS)
async def test_an_sdk_address_from_the_environment_is_reported(
    cls: type[AsyncLLMProvider],
    kind: str,
    variable: str,
    default: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(variable, "https://gateway.internal.example.com/v1")
    provider = cls(LLMConfig(provider=kind, model="m", api_key="k"))
    assert provider.get_server_info() is None, "no client yet, so no address"
    assert provider.get_route() is None

    await provider.initialize()
    try:
        info = provider.get_server_info()
        route = provider.get_route()
    finally:
        await provider.close()

    assert info is not None
    assert info.kind == kind
    assert (info.endpoint or "").startswith("https://gateway.internal.example.com/v1")
    assert route == (info.host,) == ("gateway.internal.example.com",)


@pytest.mark.parametrize(("cls", "kind", "variable", "default"), _SDK_PROVIDERS)
async def test_an_sdk_address_defaults_to_the_vendor(
    cls: type[AsyncLLMProvider],
    kind: str,
    variable: str,
    default: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(variable, raising=False)
    provider = cls(LLMConfig(provider=kind, model="m", api_key="k"))
    await provider.initialize()
    try:
        assert provider.get_route() == (default,)
    finally:
        await provider.close()


@pytest.mark.parametrize(("cls", "kind", "variable", "default"), _SDK_PROVIDERS)
async def test_an_empty_address_is_no_address(
    cls: type[AsyncLLMProvider],
    kind: str,
    variable: str,
    default: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``api_base: ${VAR:}`` with ``VAR`` unset is an empty string.

    Both SDKs take an empty string as the address and build a client that
    reaches nothing, where ``None`` gives the environment's or the vendor's.
    """
    monkeypatch.delenv(variable, raising=False)
    config = LLMConfig(provider=kind, model="m", api_key="k", api_base="")
    provider = cls(config)
    await provider.initialize()
    try:
        assert provider.get_route() == (default,)
    finally:
        await provider.close()


def test_huggingface_reports_its_address() -> None:
    provider = HuggingFaceProvider(
        LLMConfig(provider="huggingface", model="m", api_base="https://tgi.example.com/models")
    )
    assert provider.get_server_info() == ServerInfo(
        kind="huggingface", endpoint="https://tgi.example.com/models"
    )
    assert provider.get_route() == ("tgi.example.com",)


def test_echo_sends_nothing_anywhere() -> None:
    provider = EchoProvider(LLMConfig(provider="echo", model="m"))
    assert provider.get_server_info() == ServerInfo(kind="echo")
    assert provider.get_route() == ("local",)


def test_a_provider_that_does_not_say_is_unknown() -> None:
    """A third-party provider that implements neither hook makes no claim."""

    class Unsaid(EchoProvider):
        _detect_server_info = LLMProvider._detect_server_info
        _detect_route = LLMProvider._detect_route

    provider = Unsaid(LLMConfig(provider="echo", model="m"))
    assert provider.get_server_info() is None
    assert provider.get_route() is None


# --------------------------------------------------------------------------
# Bedrock: the client's endpoint, and a profile's other regions
# --------------------------------------------------------------------------

_HOST = "bedrock-runtime.us-west-2.amazonaws.com"
_ANY_REGION = "bedrock-runtime.*.amazonaws.com"


@pytest.fixture
def aws_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in ("AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "AWS_USE_FIPS_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    return monkeypatch


async def _bedrock(model: str = "amazon.nova-lite-v1:0", **options: Any) -> BedrockProvider:
    provider = BedrockProvider(LLMConfig(provider="bedrock", model=model, options=options))
    await provider.initialize()
    return provider


async def test_bedrock_reports_its_region_and_endpoint(aws_env: pytest.MonkeyPatch) -> None:
    unopened = BedrockProvider(
        LLMConfig(provider="bedrock", model="m", options={"region_name": "us-west-2"})
    )
    assert unopened.get_server_info() is None

    provider = await _bedrock(region_name="us-west-2")

    assert provider.get_server_info() == ServerInfo(
        kind="bedrock", endpoint=f"https://{_HOST}", region="us-west-2"
    )
    assert provider.get_route() == (_HOST,)


async def test_a_bedrock_endpoint_from_the_environment_is_reported(
    aws_env: pytest.MonkeyPatch,
) -> None:
    aws_env.setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "https://proxy.example.com")
    provider = await _bedrock(region_name="us-west-2")
    assert provider.get_route() == ("proxy.example.com",)


async def test_a_private_bedrock_endpoint_is_reported(aws_env: pytest.MonkeyPatch) -> None:
    host = "vpce-1.bedrock-runtime.us-east-1.vpce.amazonaws.com"
    provider = await _bedrock(region_name="us-east-1", endpoint_url=f"https://{host}")
    assert provider.get_route() == (host,)


async def test_bedrock_without_a_region_still_initializes(aws_env: pytest.MonkeyPatch) -> None:
    """A missing region is the first request's error, as it was; here it is unknown."""
    provider = await _bedrock()
    assert provider.is_initialized
    assert provider.get_server_info() is None
    assert provider.get_route() is None


_ARN = "arn:aws:bedrock:us-west-2:123456789012:"


@pytest.mark.parametrize(
    "model",
    [
        "amazon.nova-lite-v1:0",
        "deepseek.v3.2",
        "zai.glm-4.7",
        "newvendor.model-v1:0",
        "arn:aws:bedrock:us-west-2::foundation-model/amazon.nova-lite-v1:0",
        _ARN + "provisioned-model/abc",
        _ARN + "custom-model-deployment/abc",
        _ARN + "imported-model/abc",
    ],
)
async def test_a_model_served_in_its_own_region_has_one_hop(
    model: str, aws_env: pytest.MonkeyPatch
) -> None:
    provider = await _bedrock(region_name="us-west-2")
    assert provider.get_route(model) == (_HOST,)


@pytest.mark.parametrize(
    "model",
    [
        "us.anthropic.claude-3-5-sonnet-20240620-v1:0",
        "us-gov.anthropic.claude-3-5-sonnet-20240620-v1:0",
        "apac.amazon.nova-lite-v1:0",
        "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "in.amazon.nova-lite-v1:0",
        "us.deepseek.r1-v1:0",
        _ARN + "inference-profile/us.amazon.nova-lite-v1:0",
        # What these stand for is not in the id, so another region is possible.
        _ARN + "application-inference-profile/a1b2c3d4e5f6",
        _ARN + "default-prompt-router/anthropic.claude:1",
        "a1b2c3d4e5f6",
        # A geography not known here is not read as a vendor.
        "emea.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "latam.newvendor.model-v1:0",
    ],
)
async def test_a_model_another_region_may_serve_says_so(
    model: str, aws_env: pytest.MonkeyPatch
) -> None:
    """The region is not derived from the prefix, which AWS says not to rely on."""
    provider = await _bedrock(region_name="us-west-2")
    assert provider.get_route(model) == (_HOST, _ANY_REGION)


@pytest.mark.parametrize("prefix", ["us.", "eu.", "apac.", "us-gov.", "global.", "jp.", "in."])
async def test_an_embedding_profile_reaches_its_family(
    prefix: str, aws_env: pytest.MonkeyPatch
) -> None:
    """Every profile prefix is dropped to find the family, not a fixed few."""
    server = await start_vendor_wire_server()
    provider = await _bedrock(
        f"{prefix}amazon.titan-embed-text-v2:0",
        region_name="us-west-2",
        endpoint_url=server.base_url,
        aws_access_key_id="k",
        aws_secret_access_key="s",
    )
    try:
        vector = await provider.embed("hello")
    finally:
        await provider.close()
        await server.server.close()

    assert vector == [1.0, 0.0]


# --------------------------------------------------------------------------
# The record
# --------------------------------------------------------------------------


def test_a_recorded_endpoint_carries_no_credentials() -> None:
    info = ServerInfo(
        kind="openai", endpoint="https://user:secret@Proxy.Example.com:8443/v1/?key=secret#secret"
    )
    assert info.endpoint == "https://proxy.example.com:8443/v1/"
    assert info.host == "proxy.example.com"
    assert "secret" not in repr(info)
    assert_structured_config_roundtrip(info)


@pytest.mark.parametrize(
    ("endpoint", "host"),
    [
        ("http://[::1]:11434", "::1"),
        ("ollama.com:443", "ollama.com"),
        ("https://Ollama.com.:443", "ollama.com"),
        ("http://10.2.3.4", "10.2.3.4"),
        ("http://user:secret@[bad", None),
        ("http://user:secret@example.com:port", None),
        ("", None),
    ],
)
def test_the_host_is_read_from_the_endpoint(endpoint: str, host: str | None) -> None:
    info = ServerInfo(kind="x", endpoint=endpoint, host="claimed.example.com")
    assert info.host == host
    assert "secret" not in repr(info)
    assert (info.endpoint is None) == (host is None)


async def test_an_ollama_password_stays_out_of_the_record(wire: VendorWireServer) -> None:
    provider = OllamaProvider(
        LLMConfig(provider="ollama", model="m", api_base="http://user:secret@127.0.0.1:1")
    )
    assert provider.get_server_info() == ServerInfo(kind="ollama", endpoint="http://127.0.0.1:1")


# --------------------------------------------------------------------------
# Live
# --------------------------------------------------------------------------

_LIVE_MODEL = "llama3.2:3b"


@requires_ollama_model(_LIVE_MODEL)
async def test_a_live_server_reports_its_release_and_route() -> None:
    provider = OllamaProvider(LLMConfig(provider="ollama", model=_LIVE_MODEL))
    await provider.initialize()
    try:
        async with provider._session.get(f"{provider.base_url}/api/version") as response:
            version = (await response.json())["version"]
        await provider.refresh_model_metadata()
        info = provider.get_server_info()
        route = provider.get_route()
    finally:
        await provider.close()

    assert info is not None and info.version == version
    assert route == (info.host,)
