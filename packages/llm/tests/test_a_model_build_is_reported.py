"""A provider says which build of a model it serves.

A caller recording what answered (an evaluation harness, an audit log, an
embedder storing vectors beside the model that made them) needs more than a
model's name: the same name is re-pulled, re-quantized and re-tagged. Ollama
lists each installed model's digest and ``details`` in ``/api/tags``;
``get_model_build()`` returns them, as the ``build`` facet of the model's
profile, after ``refresh_model_metadata()`` has read the listing.

A build is a claim about one exact model, so it never rides the family match
the other facets use: a request for a tag that is not installed has no build,
even though its capabilities fall back to an installed sibling's.

A hosted vendor reports no build anywhere but on the response itself, so its
providers answer ``None`` unless the configuration pins one. And every
wrapper answers what the provider it wraps answers, for every profile
and transport accessor, rather than the base class's defaults.

Driven through each real provider against a local server answering as its
vendor does (``_vendor_wire_server``).
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import AsyncIterator
from typing import Any

import pytest

from dataknobs_common.testing import requires_ollama_model
from dataknobs_llm.llm import model_profile, profile_detection
from dataknobs_llm.llm.base import AsyncLLMProvider, LLMConfig
from dataknobs_llm.llm.providers.anthropic import AnthropicProvider
from dataknobs_llm.llm.providers.base import SyncProviderAdapter
from dataknobs_llm.llm.providers.bedrock import BedrockProvider
from dataknobs_llm.llm.providers.caching import CachingEmbedProvider, MemoryEmbeddingCache
from dataknobs_llm.llm.providers.echo import EchoProvider
from dataknobs_llm.llm.providers import ollama
from dataknobs_llm.llm.providers.ollama import OllamaProvider, _find_matching_models
from dataknobs_llm.llm.providers.openai import OpenAIProvider
from dataknobs_llm.testing import CapturingProvider

from _vendor_wire_server import VendorWireServer, start_vendor_wire_server


def _tag(name: str, digest: str, **details: Any) -> dict[str, Any]:
    """One ``/api/tags`` entry, shaped as Ollama 0.40 sends it."""
    return {
        "name": name,
        "model": name,
        "modified_at": "2026-12-01T00:00:00Z",
        "size": 2019393189,
        "digest": digest,
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": "llama",
            "families": ["llama"],
            "parameter_size": "3.2B",
            "quantization_level": "Q4_K_M",
            **details,
        },
    }


@pytest.fixture
async def wire() -> AsyncIterator[VendorWireServer]:
    server = await start_vendor_wire_server()
    try:
        yield server
    finally:
        await server.server.close()


def _ollama_config(wire: VendorWireServer, model: str, **extra: Any) -> LLMConfig:
    return LLMConfig(provider="ollama", model=model, api_base=wire.base_url, **extra)


async def _ollama(wire: VendorWireServer, model: str, **extra: Any) -> OllamaProvider:
    provider = OllamaProvider(_ollama_config(wire, model, **extra))
    await provider.initialize()
    return provider


async def test_the_build_is_what_the_server_lists(wire: VendorWireServer) -> None:
    wire.ollama_tags = [_tag("llama3.2:3b", "sha-a")]
    provider = await _ollama(wire, "llama3.2:3b")
    try:
        await provider.refresh_model_metadata()
        build = provider.get_model_build()
    finally:
        await provider.close()

    assert build == model_profile.ModelBuild(
        digest="sha-a",
        family="llama",
        parameter_size="3.2B",
        quantization="Q4_K_M",
        format="gguf",
        size_bytes=2019393189,
    )


async def test_a_detail_the_server_omits_is_unknown(wire: VendorWireServer) -> None:
    entry = _tag("llama3.2:3b", "sha-a")
    del entry["details"]["quantization_level"]
    wire.ollama_tags = [entry]
    provider = await _ollama(wire, "llama3.2:3b")
    try:
        await provider.refresh_model_metadata()
        build = provider.get_model_build()
    finally:
        await provider.close()

    assert build is not None
    assert build.digest == "sha-a"
    assert build.quantization is None


async def test_a_detail_of_the_wrong_type_is_unknown(wire: VendorWireServer) -> None:
    """A field the server sends mistyped is unknown, not passed through."""
    entry = _tag("llama3.2:3b", "sha-a", family=["llama"], parameter_size=3)
    entry["size"] = True
    wire.ollama_tags = [entry]
    provider = await _ollama(wire, "llama3.2:3b")
    try:
        await provider.refresh_model_metadata()
        build = provider.get_model_build()
    finally:
        await provider.close()

    assert build is not None
    assert build.digest == "sha-a"
    assert build.family is None
    assert build.parameter_size is None
    assert build.size_bytes is None


async def test_a_parent_model_path_is_not_recorded(wire: VendorWireServer) -> None:
    """``parent_model`` can name a file on the serving machine; it stays there."""
    wire.ollama_tags = [_tag("llama3.2:3b", "sha-a", parent_model="/Users/someone/models/base")]
    provider = await _ollama(wire, "llama3.2:3b")
    try:
        await provider.refresh_model_metadata()
        build = provider.get_model_build()
    finally:
        await provider.close()

    assert build is not None
    assert "/Users/someone/models/base" not in repr(build.to_dict())


async def test_a_re_pull_is_seen_after_a_refresh(wire: VendorWireServer) -> None:
    wire.ollama_tags = [_tag("llama3.2:3b", "sha-a")]
    provider = await _ollama(wire, "llama3.2:3b")
    try:
        await provider.refresh_model_metadata()
        wire.ollama_tags = [_tag("llama3.2:3b", "sha-b")]

        before = provider.get_model_build()
        await provider.refresh_model_metadata()
        after = provider.get_model_build()
    finally:
        await provider.close()

    # Until a refresh reads the listing again, the cached build is what is
    # known: the accessor is fresh as of the last refresh, and no fresher.
    assert before is not None and before.digest == "sha-a"
    assert after is not None and after.digest == "sha-b"


async def test_a_build_does_not_follow_the_family_fallback(wire: VendorWireServer) -> None:
    wire.ollama_tags = [_tag("llama3.1:8b", "sha-8b")]
    provider = await _ollama(wire, "llama3.1:8b")
    try:
        await provider.refresh_model_metadata()
        absent = provider.get_model_build("llama3.1:405b")
        sibling_window = provider.get_constraints(
            provider.config.clone(model="llama3.1:405b")
        ).max_input_tokens
    finally:
        await provider.close()

    assert absent is None
    # Control: the other facets still fall back to the installed sibling.
    assert sibling_window == 4096


async def test_a_bare_name_is_the_latest_tag(wire: VendorWireServer) -> None:
    wire.ollama_tags = [_tag("gemma3:1b", "sha-1b"), _tag("gemma3:latest", "sha-latest")]
    provider = await _ollama(wire, "gemma3")
    try:
        await provider.refresh_model_metadata()
        configured = provider.config.model
        build = provider.get_model_build("gemma3")
    finally:
        await provider.close()

    assert configured == "gemma3:latest"
    assert build is not None and build.digest == "sha-latest"


def test_a_bare_name_matches_latest_first() -> None:
    assert _find_matching_models("gemma3", ["gemma3:1b", "gemma3:latest"])[0] == "gemma3:latest"


def test_a_bare_name_with_no_latest_still_matches_a_tag() -> None:
    """Control: with no ``:latest`` installed, a bare name keeps its tagged match."""
    assert _find_matching_models("gemma3", ["gemma3:1b", "mistral:latest"]) == ["gemma3:1b"]


def test_a_tag_is_read_after_the_last_path_segment() -> None:
    """A registry path may carry its own ``:`` (a port) before the name."""
    assert ollama.ollama_canonical_id("registry.local:5000/team/model") == (
        "registry.local:5000/team/model:latest"
    )
    assert ollama.ollama_canonical_id("hf.co/org/repo:Q4_K_M") == "hf.co/org/repo:q4_k_m"
    assert ollama.ollama_canonical_id("hf.co/org/repo") == "hf.co/org/repo:latest"
    assert ollama.ollama_canonical_id("Gemma3") == "gemma3:latest"


async def test_a_pinned_build_is_returned_by_a_hosted_provider(wire: VendorWireServer) -> None:
    provider = OpenAIProvider(
        LLMConfig(
            provider="openai",
            model="gpt-4o",
            api_key="k",
            api_base=f"{wire.base_url}/v1",
            model_profile_overrides={"build": {"digest": "pinned"}},
        )
    )
    build = provider.get_model_build()

    assert build is not None and build.digest == "pinned"


def test_a_per_model_override_pins_a_build_for_that_model_only() -> None:
    """In a per-model map, a build is read from its own entry and no sibling's."""
    source = model_profile.ConfigOverrideSource(
        {"gpt-4o": {"build": {"digest": "pinned"}, "max_output_tokens": 9}}
    )

    assert source.resolve("gpt-4o").build == model_profile.ModelBuild(digest="pinned")
    # A dated snapshot takes the family entry's ceiling, and not its build.
    dated = source.resolve("gpt-4o-2024-08-06")
    assert dated.max_output_tokens == 9
    assert dated.build is None


def test_a_bundled_build_is_read_by_exact_id() -> None:
    family = model_profile.ModelProfile(
        max_output_tokens=9, build=model_profile.ModelBuild(digest="family")
    )
    source = model_profile.BundledResourceSource({"claude-sonnet-5": family})

    assert source.resolve("claude-sonnet-5").build == model_profile.ModelBuild(digest="family")
    dated = source.resolve("claude-sonnet-5-20261001")
    assert dated.max_output_tokens == 9
    assert dated.build is None


async def test_a_pinned_build_masks_the_live_one(wire: VendorWireServer) -> None:
    """Control: an override is a declaration, and the declaration wins."""
    wire.ollama_tags = [_tag("llama3.2:3b", "sha-a")]
    provider = await _ollama(
        wire, "llama3.2:3b", model_profile_overrides={"build": {"digest": "pinned"}}
    )
    try:
        await provider.refresh_model_metadata()
        build = provider.get_model_build()
    finally:
        await provider.close()

    assert build is not None and build.digest == "pinned"


def _hosted(name: str, wire: VendorWireServer) -> AsyncLLMProvider:
    if name == "openai":
        return OpenAIProvider(
            LLMConfig(
                provider="openai", model="gpt-4o", api_key="k", api_base=f"{wire.base_url}/v1"
            )
        )
    if name == "anthropic":
        return AnthropicProvider(
            LLMConfig(
                provider="anthropic",
                model="claude-sonnet-4-5",
                api_key="k",
                api_base=wire.base_url,
            )
        )
    assert name == "bedrock"
    return BedrockProvider(
        LLMConfig(
            provider="bedrock",
            model="anthropic.claude-sonnet-4-5-20250929-v1:0",
            options={
                "endpoint_url": wire.base_url,
                "region_name": "us-east-1",
                "aws_access_key_id": "x",
                "aws_secret_access_key": "y",
            },
        )
    )


@pytest.mark.parametrize("name", ["openai", "anthropic", "bedrock"])
async def test_a_hosted_provider_reports_no_build(name: str, wire: VendorWireServer) -> None:
    provider = _hosted(name, wire)
    await provider.initialize()
    try:
        await provider.refresh_model_metadata()
        build = provider.get_model_build()
    finally:
        await provider.close()

    assert build is None


@pytest.mark.parametrize("name", ["openai", "bedrock"])
async def test_refreshing_a_provider_with_no_live_listing_does_nothing(
    name: str, wire: VendorWireServer
) -> None:
    provider = _hosted(name, wire)
    await provider.initialize()
    try:
        await provider.refresh_model_metadata()
    finally:
        await provider.close()

    assert wire.requests == []


async def test_refreshing_echo_does_nothing() -> None:
    provider = EchoProvider(LLMConfig(provider="echo", model="echo"))
    await provider.refresh_model_metadata()

    assert provider.get_model_build() is None


async def test_refreshing_anthropic_reads_the_models_api_again(wire: VendorWireServer) -> None:
    provider = _hosted("anthropic", wire)
    await provider.initialize()
    try:

        def listings() -> int:
            return sum(1 for r in wire.requests if r.path.endswith("/models"))

        await provider.refresh_model_metadata()
        first = listings()
        await provider.refresh_model_metadata()
        second = listings()
    finally:
        await provider.close()

    assert first >= 1
    assert second == first + 1


async def test_refreshing_against_an_unreachable_server_does_not_raise() -> None:
    # Nothing listens on the discard port.
    provider = OllamaProvider(
        LLMConfig(provider="ollama", model="llama3.2:3b", api_base="http://127.0.0.1:9")
    )
    try:
        await provider.refresh_model_metadata()
        build = provider.get_model_build()
    finally:
        await provider.close()

    assert build is None


# --------------------------------------------------------------------------
# Wrappers answer what they wrap, for every accessor
# --------------------------------------------------------------------------

#: Every facet pinned, so no accessor can pass by returning a default.
_PINNED: dict[str, Any] = {
    "capabilities": ["chat", "vision"],
    "max_output_tokens": 77,
    "context_window": 777,
    "pricing": {"input_per_mtok": 1.5, "output_per_mtok": 2.5},
    "build": {"digest": "pinned"},
    "thinking": {"values": ["low"], "default": "low"},
}


def _accessors() -> tuple[str, ...]:
    return profile_detection.FORWARDED_ACCESSORS


async def _pinned_inner(wire: VendorWireServer) -> OllamaProvider:
    wire.ollama_tags = [_tag("llama3.2:3b", "sha-a")]
    return await _ollama(wire, "llama3.2:3b", model_profile_overrides=copy.deepcopy(_PINNED))


def test_the_accessor_list_names_every_forwarded_accessor() -> None:
    assert set(_accessors()) == {
        "get_capabilities",
        "get_constraints",
        "get_pricing",
        "get_model_build",
        "get_thinking",
        "get_server_info",
        "get_route",
    }


@pytest.mark.parametrize("wrapper", ["caching", "capturing"])
async def test_an_async_wrapper_answers_what_it_wraps(wrapper: str, wire: VendorWireServer) -> None:
    inner = await _pinned_inner(wire)
    outer: AsyncLLMProvider = (
        CachingEmbedProvider(inner, MemoryEmbeddingCache())
        if wrapper == "caching"
        else CapturingProvider(inner)
    )
    try:
        # Read the listing, so the route is known and cannot match as ``None``.
        await inner.refresh_model_metadata()
        answers = {name: (getattr(outer, name)(), getattr(inner, name)()) for name in _accessors()}
    finally:
        await inner.close()

    for name, (outer_answer, inner_answer) in answers.items():
        assert inner_answer is not None, name
        assert outer_answer == inner_answer, name


@pytest.mark.parametrize("wrapper", ["caching", "capturing"])
async def test_an_async_wrapper_refreshes_what_it_wraps(
    wrapper: str, wire: VendorWireServer
) -> None:
    wire.ollama_tags = [_tag("llama3.2:3b", "sha-a")]
    inner = await _ollama(wire, "llama3.2:3b")
    outer: AsyncLLMProvider = (
        CachingEmbedProvider(inner, MemoryEmbeddingCache())
        if wrapper == "caching"
        else CapturingProvider(inner)
    )
    try:
        await outer.refresh_model_metadata()
        build = outer.get_model_build()
    finally:
        await inner.close()

    assert build is not None and build.digest == "sha-a"


async def test_the_sync_adapter_answers_what_it_wraps(wire: VendorWireServer) -> None:
    """The adapter blocks its caller, so it is driven from a worker thread
    while this loop keeps serving the wire.
    """
    wire.ollama_tags = [_tag("llama3.2:3b", "sha-a")]
    inner = OllamaProvider(
        _ollama_config(wire, "llama3.2:3b", model_profile_overrides=copy.deepcopy(_PINNED))
    )
    adapter = SyncProviderAdapter(inner)

    def drive() -> dict[str, tuple[Any, Any]]:
        adapter.initialize()
        adapter.refresh_model_metadata()
        return {name: (getattr(adapter, name)(), getattr(inner, name)()) for name in _accessors()}

    try:
        answers = await asyncio.to_thread(drive)
    finally:
        await asyncio.to_thread(adapter.close)

    for name, (outer_answer, inner_answer) in answers.items():
        assert inner_answer is not None, name
        assert outer_answer == inner_answer, name


async def test_the_sync_adapter_refreshes_across_its_bridge(wire: VendorWireServer) -> None:
    wire.ollama_tags = [_tag("llama3.2:3b", "sha-a")]
    adapter = SyncProviderAdapter(OllamaProvider(_ollama_config(wire, "llama3.2:3b")))

    def drive() -> Any:
        adapter.initialize()
        adapter.refresh_model_metadata()
        first = adapter.get_model_build()
        wire.ollama_tags = [_tag("llama3.2:3b", "sha-b")]
        adapter.refresh_model_metadata()
        return first, adapter.get_model_build()

    try:
        first, second = await asyncio.to_thread(drive)
    finally:
        await asyncio.to_thread(adapter.close)

    assert first.digest == "sha-a"
    assert second.digest == "sha-b"


# --------------------------------------------------------------------------
# Live
# --------------------------------------------------------------------------

_LIVE_MODEL = "llama3.2:3b"


@requires_ollama_model(_LIVE_MODEL)
async def test_the_build_matches_what_a_live_server_lists() -> None:
    provider = OllamaProvider(LLMConfig(provider="ollama", model=_LIVE_MODEL))
    await provider.initialize()
    try:
        async with provider._session.get(f"{provider.base_url}/api/tags") as response:
            listed = next(m for m in (await response.json())["models"] if m["name"] == _LIVE_MODEL)
        await provider.refresh_model_metadata()
        build = provider.get_model_build()
    finally:
        await provider.close()

    assert build is not None
    assert build.digest == listed["digest"]
    assert build.size_bytes == listed["size"]
    assert build.family == listed["details"]["family"]
    assert build.parameter_size == listed["details"]["parameter_size"]
    assert build.quantization == listed["details"]["quantization_level"]
    assert build.format == listed["details"]["format"]
