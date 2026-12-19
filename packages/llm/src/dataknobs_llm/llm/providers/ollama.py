# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Ollama local LLM provider implementation.

This module provides Ollama integration for dataknobs-llm, enabling local LLM
deployment and usage without cloud APIs. Perfect for privacy-sensitive applications,
offline usage, and cost reduction.

Supports:
- All Ollama models (Llama, Mistral, CodeLlama, Phi, etc.)
- Chat with message history
- Streaming responses
- Embeddings for semantic search
- Tool/function calling (Ollama 0.1.17+)
- Vision models with image inputs
- Custom model parameters (temperature, top_p, seed, etc.)
- Docker environment auto-detection
- Multi-modal capabilities

The OllamaProvider automatically detects Docker environments and adjusts
connection URLs accordingly.

Example:
    ```python
    from dataknobs_llm.llm.providers import OllamaProvider
    from dataknobs_llm.llm.base import LLMConfig

    # Basic usage (assumes Ollama running on localhost:11434)
    config = LLMConfig(
        provider="ollama",
        model="llama2",
        temperature=0.7
    )

    async with OllamaProvider(config) as llm:
        # Simple completion
        response = await llm.complete("Explain Python generators")
        print(response.content)

        # Streaming
        async for chunk in llm.stream_complete("Write a poem"):
            print(chunk.delta, end="", flush=True)

    # Custom Ollama URL (remote or Docker)
    remote_config = LLMConfig(
        provider="ollama",
        model="codellama",
        api_base="http://my-ollama-server:11434"
    )

    # Generate embeddings
    embed_config = LLMConfig(
        provider="ollama",
        model="nomic-embed-text"
    )

    llm = OllamaProvider(embed_config)
    await llm.initialize()
    embeddings = await llm.embed([
        "Python is great",
        "JavaScript is versatile"
    ])

    # Vision model with images
    vision_messages = [
        LLMMessage(
            role="user",
            content="What's in this image?",
            metadata={"images": ["base64encodedimage..."]}
        )
    ]

    vision_config = LLMConfig(provider="ollama", model="llava")
    llm = OllamaProvider(vision_config)
    await llm.initialize()
    response = await llm.complete(vision_messages)
    ```

Installation:
    1. Install Ollama from https://ollama.ai
    2. Pull a model: `ollama pull llama2`
    3. Start server: `ollama serve` (usually auto-starts)
    4. Use with dataknobs-llm (no API key needed!)

See Also:
    - Ollama: https://ollama.ai
    - Ollama Models: https://ollama.ai/library
    - Ollama GitHub: https://github.com/ollama/ollama
"""

import asyncio
import difflib
import json
import logging
import os
import re
import time
from collections.abc import Iterable
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Union, AsyncIterator

from dataknobs_common.exceptions import ValidationError

from ..base import (
    LLMAdapter,
    LLMConfig,
    LLMMessage,
    LLMResponse,
    LLMStreamResponse,
    AsyncLLMProvider,
    ModelCapability,
    ModelConstraints,
    normalize_llm_config,
    positive_whole_option,
    reasoning_metadata,
)

from ..model_profile import (
    CallableModelMetadataSource,
    ConfigOverrideSource,
    LayeredModelProfileResolver,
    LiveApiSource,
    ModelBuild,
    ModelProfile,
    ModelThinking,
    is_embedding_model_name,
    is_thinking_value,
)
from ..profile_detection import ProfileDetectionMixin
from ..server_info import ServerInfo, split_endpoint
from dataknobs_llm.exceptions import ContextLengthExceededError, ToolsNotSupportedError
from ._aiohttp_shared import raise_for_status_with_body, redirect_policy
from dataknobs_llm.prompts import AsyncPromptBuilder

if TYPE_CHECKING:
    from dataknobs_config.config import Config

logger = logging.getLogger(__name__)

# Seconds to sleep after aiohttp ClientSession.close() so that SSL transport
# callbacks scheduled via loop.call_soon() can drain before the event loop
# shuts down.  Without this, asyncio.run() hangs when session close is
# immediately followed by loop shutdown (e.g. error-path cleanup in
# DynaBot.from_config()).  This is the standard workaround recommended by the
# aiohttp documentation.
_AIOHTTP_DRAIN_SECS = 0.25

# With ``allowed_destinations`` set, how old the server's listing must be before
# it is read again for a model it does not settle. A model pulled since is then
# usable within this, and one that is simply absent does not cost a poll per call.
_ROUTE_REREAD_SECS = 30.0


def _split_tag(model: str) -> tuple[str, str | None]:
    """Split an Ollama model name into its base and its tag (``None`` if untagged).

    The tag follows the last ``:`` *after the last* ``/``, so a registry path
    that carries a port (``registry.local:5000/team/model``) is not read as a
    tag, while ``hf.co/org/repo:Q4_K_M`` keeps ``Q4_K_M``.
    """
    head, slash, last = model.rpartition("/")
    name, colon, tag = last.partition(":")
    if not colon:
        return model, None
    return f"{head}{slash}{name}", tag


def ollama_canonical_id(model: str) -> str:
    """The one spelling of an Ollama model id: lowercased, and tagged.

    Ollama serves a bare name as its ``:latest`` tag, so ``gemma3`` and
    ``gemma3:latest`` name one artifact. Used where a model must be named
    exactly (the ``build`` facet), never by the family matcher.
    """
    base, tag = _split_tag(model.lower())
    return f"{base}:{tag if tag is not None else 'latest'}"


def _find_matching_models(configured_model: str, available_models: list[str]) -> list[str]:
    """Find available models that match the configured model name.

    Matches the exact model name or the base name with any tag suffix.
    For example, ``"llama2"`` matches ``"llama2:latest"`` but NOT
    ``"llama2-uncensored:latest"``. A bare name lists its ``:latest`` tag first
    when that is installed, because that is the model Ollama itself serves for
    the bare name; the other tags follow in the order the server lists them.

    Args:
        configured_model: The model name from configuration (e.g., ``"llama2"``).
        available_models: List of model names from the Ollama API.

    Returns:
        List of matching model names (may be empty), best first.
    """
    if configured_model in available_models:
        return [configured_model]
    base_model, tag = _split_tag(configured_model)
    matches = [m for m in available_models if m == base_model or m.startswith(base_model + ":")]
    latest = f"{base_model}:latest"
    if tag is None and latest in matches:
        matches.remove(latest)
        matches.insert(0, latest)
    return matches


def ollama_match_key(model_lower: str, keys: Iterable[str]) -> str | None:
    """Resolve *model_lower* to the best-matching Ollama cache key, or ``None``.

    The ``name:tag``-aware matcher injected into the model-metadata
    :class:`~..model_profile.LiveApiSource` (its ``match=`` arg) so the live
    cache uses Ollama's own base-name-or-exact-tag semantics
    (:func:`_find_matching_models`) instead of the substrate default
    :func:`~..model_profile.match_family_key`. The default's pure-substring
    family-alias rule reintroduces the documented prefix-collision bug for
    Ollama ids — ``nomic-embed-text`` is a substring of
    ``nomic-embed-text-v2-moe:latest``, so it would false-resolve to the v2-moe
    model's profile — which :func:`_find_matching_models` exists to prevent.

    Exact id wins; otherwise a bare base name matches its tagged variants
    (``llama3.1`` → ``llama3.1:8b``) but never a different model that merely
    shares a prefix. Returns the first match (the cache holds one entry per
    installed model), or ``None`` when nothing matches.
    """
    matches = _find_matching_models(model_lower, list(keys))
    return matches[0] if matches else None


# Regex for <think>...</think> blocks a server leaves in the answer, when it
# does not know the model's template well enough to take them out itself.
# DOTALL so '.' matches newlines inside the tag.
_THINK_TAG_RE = re.compile(r"^<think>(.*?)</think>\s*(.*)", re.DOTALL)


# ---------------------------------------------------------------------------
# Model-metadata binding (capabilities + context window + availability)
# ---------------------------------------------------------------------------
#
# Ollama is live-first: the server authoritatively reports each installed
# model's capabilities and context window via `/api/show`, so the binding
# sources those facets from the live API (per-provider LiveApiSource) with a
# name-based heuristic fallback for older servers — inverting the resource-first
# shape of the cloud providers. There is no pricing (local/free) and no output
# ceiling (num_predict: -1 = unlimited), so those facets stay unset by design.

#: Ollama `/api/show` `capabilities` vocabulary -> dataknobs ModelCapability.
#: The server reports these on modern Ollama; the mapping is applied live-first
#: by :func:`_ollama_caps_from_server` and mirrored by the name-based
#: :func:`_ollama_heuristic` fallback for servers that predate the field.
_OLLAMA_CAPABILITY_MAP: dict[str, frozenset[ModelCapability]] = {
    "completion": frozenset(
        {
            ModelCapability.TEXT_GENERATION,
            ModelCapability.CHAT,
            ModelCapability.STREAMING,
        }
    ),
    "tools": frozenset({ModelCapability.FUNCTION_CALLING}),
    "vision": frozenset({ModelCapability.VISION}),
    "embedding": frozenset({ModelCapability.EMBEDDINGS}),
    "thinking": frozenset({ModelCapability.THINKING}),
}

#: Ollama model-name substrings carrying function calling — the demoted family
#: knowledge from the pre-binding ``_detect_capabilities``, used only by the
#: heuristic fallback. The live ``/api/show`` ``tools`` capability supersedes
#: this whenever the server reports one.
_TOOL_CAPABLE_FAMILIES: tuple[str, ...] = (
    "llama3",
    "llama4",
    "mistral",
    "mixtral",
    "qwen",
    "command-r",
    "phi3",
    "phi4",
    "nemotron",
    "firefunction",
    "hermes",
    "gpt-oss",
)

#: Vision family substrings for the heuristic fallback (server `vision` wins).
_VISION_FAMILIES: tuple[str, ...] = ("llava", "bakllava")

#: Code family substrings (Ollama does not report CODE as a capability, so it
#: is always name-derived — on both the live and heuristic paths).
_CODE_FAMILIES: tuple[str, ...] = ("codellama", "codegemma")


def _name_has(model_lower: str, families: tuple[str, ...]) -> bool:
    """Whether *model_lower* contains any of *families* as a substring."""
    return any(fam in model_lower for fam in families)


def _is_embedding_only_name(model_lower: str) -> bool:
    """Whether a model *name* denotes a dedicated embedding model.

    Used only by the heuristic fallback (the live path reads the server's
    ``embedding`` / ``completion`` capabilities). The shared
    :func:`~..model_profile.is_embedding_model_name` decides, so this agrees
    with every other provider's heuristic, and a name with a code marker is
    kept out. Such a name resolves an EMBEDDINGS-only disjoint set, matching
    how a modern server reports it.
    """
    return is_embedding_model_name(model_lower) and not _name_has(model_lower, _CODE_FAMILIES)


def _ollama_caps_from_server(model: str, reported: Iterable[str]) -> frozenset[ModelCapability]:
    """Map a server-reported `capabilities` array to the COMPLETE capability set.

    Because a present ``capabilities`` facet whole-set-overrides the lower
    heuristic layer (the substrate merge is first-non-``None``-per-facet, not a
    union), the live extractor must emit the full intended set, not a partial —
    else a live-classified model would lose the heuristic's JSON_MODE / CODE /
    broad EMBEDDINGS. So on top of the direct vocabulary mapping this adds, for a
    completion (chat) model:

    - JSON_MODE — Ollama's ``format: json`` is universal for chat models; the
      server does not report it as a capability.
    - CODE by model name — the server does not report it.

    EMBEDDINGS is **not** added. ``/api/embeddings`` accepted completion models
    too, and this once granted it to every one on that ground; ``/api/embed``,
    which ``embed`` uses, answers them with a 501 (Ollama 0.33.2). EMBEDDINGS
    comes only from the server's own ``embedding`` capability.
    """
    reported_set = {str(c).lower() for c in reported}
    caps: set[ModelCapability] = set()
    for name in reported_set:
        caps |= _OLLAMA_CAPABILITY_MAP.get(name, frozenset())
    if "completion" in reported_set:
        caps.add(ModelCapability.JSON_MODE)
        if _name_has(model.lower(), _CODE_FAMILIES):
            caps.add(ModelCapability.CODE)
    return frozenset(caps)


def _ollama_heuristic(model: str) -> ModelProfile:
    """Name-based capability fallback (older servers / `/api/show` failure).

    The corrected, demoted form of the pre-binding inline
    ``_detect_capabilities``: produces the SAME complete-set shape as
    :func:`_ollama_caps_from_server` from the model name alone. A dedicated
    embedding model (see :func:`_is_embedding_only_name`) resolves an
    EMBEDDINGS-only disjoint set; every other model resolves the base chat set
    plus JSON_MODE (universal ``format: json``), plus FUNCTION_CALLING / VISION /
    CODE by family --- and not EMBEDDINGS, for the reason
    :func:`_ollama_caps_from_server` gives. Nor THINKING: a family name does
    not say (``qwen3`` reasons and ``qwen3-coder`` does not). Contributes only the
    ``capabilities`` facet.
    """
    model_lower = model.lower()
    if _is_embedding_only_name(model_lower):
        return ModelProfile(capabilities=frozenset({ModelCapability.EMBEDDINGS}))
    caps: set[ModelCapability] = {
        ModelCapability.TEXT_GENERATION,
        ModelCapability.CHAT,
        ModelCapability.STREAMING,
        ModelCapability.JSON_MODE,
    }
    if _name_has(model_lower, _TOOL_CAPABLE_FAMILIES):
        caps.add(ModelCapability.FUNCTION_CALLING)
    if _name_has(model_lower, _VISION_FAMILIES):
        caps.add(ModelCapability.VISION)
    if _name_has(model_lower, _CODE_FAMILIES):
        caps.add(ModelCapability.CODE)
    return ModelProfile(capabilities=frozenset(caps))


def _extract_context_length(model_info: Any) -> int | None:
    """Read the input/context-window size from an `/api/show` `model_info` dict.

    Ollama serves ``model_info`` as a flat dict with architecture-prefixed keys
    (``{"general.architecture": "llama", "llama.context_length": 131072}``).
    Reads the architecture's ``<arch>.context_length`` first, falling back to
    any ``*.context_length`` key. Missing / non-integer → ``None`` (permissive).
    """
    if not isinstance(model_info, dict):
        return None
    arch = model_info.get("general.architecture")
    candidates: list[Any] = []
    if arch:
        candidates.append(model_info.get(f"{arch}.context_length"))
    candidates.extend(v for k, v in model_info.items() if k.endswith(".context_length"))
    for value in candidates:
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _ollama_live_extractor(entry: dict[str, Any]) -> ModelProfile:
    """Project one enriched `/api/tags`+`/api/show` entry into a partial profile.

    The ``extractor`` half of the Ollama live source. Each *entry* is a plain
    dict ``{name, capabilities, context_length, build, thinking}`` assembled by
    :meth:`OllamaProvider._list_ollama_models`. Sets:

    - ``available=True`` — the entry exists because the server lists the model
      (``/api/tags``), so it serves it. Not that it runs there: a cloud model is
      listed too, and forwarded (``build.remote_host``).
    - ``capabilities`` — the complete set from the server-reported array
      (:func:`_ollama_caps_from_server`), or ``None`` when the server did not
      report one (older Ollama) **or reported one that maps to nothing** (an
      empty or all-unrecognized array), so the heuristic fallback supplies the
      set per facet rather than an authoritative-empty set shadowing it away.
    - ``context_window`` — the server-reported input window, or ``None``.
    - ``build`` — the artifact ``/api/tags`` lists (:func:`_ollama_build`).
    - ``thinking`` — how its reasoning is controlled (:func:`_ollama_thinking`).
    """
    reported = entry.get("capabilities")
    capabilities: frozenset[ModelCapability] | None = None
    if reported is not None:
        mapped = _ollama_caps_from_server(entry.get("name", ""), reported)
        # An empty mapped set means the server reported an array we recognize
        # none of — a proxy/gateway's ``[]``, or a future FIM/reasoning-only
        # capability not yet in ``_OLLAMA_CAPABILITY_MAP``. Under the substrate
        # merge (first-non-``None``-per-facet) a present empty ``frozenset()`` is
        # *authoritatively known* and would whole-set-shadow the heuristic to
        # zero capabilities (no CHAT). Degrade to ``None`` so the heuristic
        # fallback supplies the set instead of the model losing every capability.
        capabilities = mapped or None
    return ModelProfile(
        capabilities=capabilities,
        context_window=entry.get("context_length"),
        available=True,
        build=entry.get("build"),
        thinking=_ollama_thinking(entry.get("thinking"), capabilities),
    )


def _ollama_thinking(
    described: Any, capabilities: frozenset[ModelCapability] | None
) -> ModelThinking | None:
    """Read how a model's reasoning is controlled from its ``/api/show`` answer.

    *described* is the answer's ``thinking`` entry, ``{"values": [...],
    "default": ...}`` (Ollama 0.40.11). The server omits it for some models,
    and an older one for all, so the capabilities answer then: without
    ``thinking`` the model takes ``false`` and nothing else, which is how the
    server describes such a model where it does; with it, the model reasons
    and its controls are unknown. A malformed entry reads as an omitted one.

    Args:
        described: The ``thinking`` entry, or ``None``.
        capabilities: The set mapped from the same answer, or ``None`` when it
            reported none.

    Returns:
        The controls, or ``None`` when the server said nothing either way.
    """
    if isinstance(described, dict):
        values = described.get("values")
        if isinstance(values, list) and values and all(map(is_thinking_value, values)):
            default = described.get("default")
            return ModelThinking(
                values=tuple(values), default=default if is_thinking_value(default) else None
            )
    if capabilities is None:
        return None
    if ModelCapability.THINKING in capabilities:
        return ModelThinking()
    return ModelThinking(values=(False,), default=False)


#: The fields naming where a forwarded request goes: the server, and the
#: model's name on it (Ollama's ``ListModelResponse`` and ``ChatResponse``).
_OLLAMA_REMOTE_KEYS = ("remote_host", "remote_model")


def _text(value: Any) -> str | None:
    """*value* when it is a string with something in it, else ``None``."""
    return value if isinstance(value, str) and value else None


def _ollama_remote(sent: dict[str, Any]) -> dict[str, str]:
    """The server a model is forwarded to, and its name there, as *sent* says.

    *sent* is a ``/api/tags`` entry or a ``/api/chat`` reply. The server leaves
    both fields out for a model it runs itself. The address is kept without any
    credentials in it, since a build and a reply are recorded.
    """
    said = {key: value for key in _OLLAMA_REMOTE_KEYS if (value := _text(sent.get(key)))}
    if "remote_host" in said:
        address = split_endpoint(said.pop("remote_host"))
        if address is not None:
            said["remote_host"] = address[0]
    return said


def _ollama_cloud_name(model: str) -> bool:
    """Whether the server forwards *model* for its name alone.

    Ollama reads a ``cloud`` tag, or one ending ``-cloud``, as an instruction
    to forward the request, and does not look at its own listing first.
    """
    tag = _split_tag(model.strip().lower())[1]
    return tag is not None and (tag == "cloud" or tag.endswith("-cloud"))


def _ollama_onward(tag: dict[str, Any]) -> tuple[str, ...] | None:
    """The hosts after this server for a model listed as *tag*; ``None`` if unreadable.

    Empty for a model the server runs itself. An entry that says the model is
    forwarded, or whose name does, without naming a host that can be read
    leaves the route unknown.
    """
    if not any(tag.get(key) for key in _OLLAMA_REMOTE_KEYS):
        return None if _ollama_cloud_name(str(tag.get("name"))) else ()
    remote = split_endpoint(_text(tag.get("remote_host")) or "")
    return None if remote is None else (remote[1],)


def _ollama_build(tag: dict[str, Any]) -> ModelBuild:
    """Read one ``/api/tags`` entry's build: its digest, size and ``details``.

    A cloud model's entry also names the server it is forwarded to
    (``remote_host``) and its name there (``remote_model``).

    ``details.parent_model`` is left out on purpose: for a model created from
    a local file it is that file's path on the serving machine, which is not
    the caller's to record. A field of the wrong type reads as unknown.
    """
    details = tag.get("details")
    if not isinstance(details, dict):
        details = {}

    size = tag.get("size")
    remote = _ollama_remote(tag)
    return ModelBuild(
        digest=_text(tag.get("digest")),
        family=_text(details.get("family")),
        parameter_size=_text(details.get("parameter_size")),
        quantization=_text(details.get("quantization_level")),
        format=_text(details.get("format")),
        size_bytes=(
            int(size) if isinstance(size, (int, float)) and not isinstance(size, bool) else None
        ),
        remote_host=remote.get("remote_host"),
        remote_model=remote.get("remote_model"),
    )


def _ollama_entry_model_id(entry: Any) -> str | None:
    """Read a live-source entry's model id (its ``name``) — the cache key.

    The entries are dicts, so the substrate's default attribute-based
    :func:`~..model_profile._default_model_id` does not apply.
    """
    value = entry.get("name") if isinstance(entry, dict) else None
    return str(value) if value is not None else None


#: The stateless heuristic Ollama model-metadata source — a module singleton
#: (a pure name-substring rule, no per-instance state). The live source is
#: per-provider (it owns its own ``/api/tags`` + ``/api/show`` cache) and the
#: config-override source is prepended per config, so both are composed in
#: :meth:`OllamaProvider._profile_resolver`. There is deliberately **no**
#: bundled-resource layer: Ollama's model space is open-ended and user-pulled,
#: and the server reports capabilities / context live (see the block comment).
_OLLAMA_HEURISTIC_SOURCE = CallableModelMetadataSource("ollama_heuristic", _ollama_heuristic)


def _coerce_bool(value: Any, *, default: bool) -> bool:
    """Coerce a config ``options`` value to ``bool`` (string-tolerant)."""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on")
    return bool(value)


def _coerce_ttl(value: Any, *, default: float) -> float:
    """Coerce a config ``options`` value to a non-negative TTL float."""
    try:
        ttl = float(value)
    except (TypeError, ValueError):
        return default
    return ttl if ttl >= 0 else default


def _error_detail(body: str) -> str:
    """The ``error`` text of an Ollama error body, else the body as sent."""
    try:
        parsed = json.loads(body)
    except ValueError:
        return body
    error = parsed.get("error") if isinstance(parsed, dict) else None
    return error if isinstance(error, str) else body


def _num_ctx(options: Dict[str, Any]) -> int | None:
    """Read ``options["num_ctx"]``, the window a chat request asks the server for.

    Read by name, as ``think`` is, rather than forwarding all of ``options``:
    the same dict carries dataknobs' own keys. See
    :func:`~dataknobs_llm.llm.base.positive_whole_option` for what is accepted.

    Raises:
        ValidationError: The value is set but is not a positive whole number.
    """
    return positive_whole_option(options, "num_ctx", "tokens")


def _think(options: Dict[str, Any]) -> bool | str | None:
    """Read ``options["think"]``: ``True``, ``False``, or a level's name.

    A quoted boolean is refused rather than read as one. Config substitution
    yields strings, and a server takes ``"false"`` for a level it does not
    know, which can leave the model reasoning.

    Raises:
        ValidationError: The value is set but is none of those.
    """
    value = options.get("think")
    if value is None:
        return None
    if not is_thinking_value(value) or (
        isinstance(value, str) and value.strip().lower() in ("true", "false")
    ):
        raise ValidationError(
            f"options['think'] must be True, False or the name of a level such as "
            f"'low'; got {type(value).__name__} {repr(value)[:20]}"
        )
    chosen: bool | str = value
    return chosen


#: Every option name Ollama 0.40.11's ``/api/chat`` accepts. Measured, not
#: recalled: each candidate was sent alone and the server log read for
#: ``invalid option provided``, which is all an unknown option gets (the request
#: itself succeeds). Seventeen names older documentation lists were refused
#: that way, among them ``mirostat``, ``tfs_z``, ``penalize_newline`` and
#: ``use_mlock``. A live test sends these and keeps the list a measurement.
_OLLAMA_CHAT_OPTIONS = frozenset(
    {
        "num_ctx",
        "num_batch",
        "num_gpu",
        "main_gpu",
        "use_mmap",
        "num_thread",
        "num_keep",
        "seed",
        "num_predict",
        "top_k",
        "top_p",
        "min_p",
        "typical_p",
        "repeat_last_n",
        "temperature",
        "repeat_penalty",
        "presence_penalty",
        "frequency_penalty",
        "stop",
    }
)

#: Option names the adapter builds from an ``LLMConfig`` field, and that field.
#: One setting has one name, so the option name is refused in ``options``.
_OLLAMA_CONFIG_DERIVED_OPTIONS: Dict[str, str] = {
    "temperature": "temperature",
    "top_p": "top_p",
    "seed": "seed",
    "num_predict": "max_tokens",
    "stop": "stop_sequences",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
}

#: The options forwarded by name from ``LLMConfig.options``: the rest of what
#: the server accepts, less ``num_ctx``, which has its own reader
#: (:func:`_num_ctx`).
_OLLAMA_RUNTIME_OPTIONS = _OLLAMA_CHAT_OPTIONS - set(_OLLAMA_CONFIG_DERIVED_OPTIONS) - {"num_ctx"}

#: Where a reply's time went, as the last line of ``/api/chat`` reports it
#: (Ollama 0.40.11): durations in nanoseconds, and the prompt tokens its cache
#: served. Kept in a response's ``metadata`` under these names.
_OLLAMA_TIMING_KEYS = (
    "total_duration",
    "load_duration",
    "prompt_eval_duration",
    "prompt_eval_cached_count",
    "eval_duration",
)

#: Ollama's answer to an option of the wrong type: a 500, read here as the
#: caller's input rather than the server's failure.
_OPTION_TYPE_REFUSAL = re.compile(r'option "([^"]+)" must be of type (\w+)')


#: Ollama's chat refusal of a prompt longer than the loaded window, sent when
#: the request says ``truncate: false`` (llama.cpp's wording, Ollama 0.40.11):
#: ``request (2845 tokens) exceeds the available context size (1024 tokens),
#: try increasing it``. The second count is the window the server loaded,
#: which is not always the ``num_ctx`` asked for.
_CHAT_OVERFLOW_COUNTS = re.compile(
    r"request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)"
)


class _OpenedChat(NamedTuple):
    """An accepted ``/api/chat`` response, and the cut made to get it, if any.

    ``prompt_truncated`` is the ``metadata["prompt_truncated"]`` value when the
    prompt was refused and resent under ``prompt_overflow="truncate"``.
    """

    response: Any
    prompt_truncated: Dict[str, Any] | None


#: Default TTL / refresh-timeout for the live model-metadata cache. It is
#: refreshed at most once per TTL per event loop (out-of-band, at the request
#: boundary) and a single poll is bounded by the timeout. Both are overridable
#: via ``LLMConfig.options`` (``model_metadata_ttl`` /
#: ``model_metadata_refresh_timeout``); the live source is enabled by default
#: (Ollama is local — no least-privilege concern) and disablable via
#: ``options["model_metadata_live"]=false``.
_DEFAULT_MODEL_METADATA_TTL: float = 3600.0

#: Max concurrent ``/api/show`` probes during one metadata poll. The per-model
#: shows are independent, so they run concurrently rather than sequentially: a
#: box with many installed models would otherwise pay N sequential round-trips
#: under the held refresh lock and could exhaust ``refresh_timeout`` (leaving the
#: cache empty → capabilities always heuristic). Bounded so a large install set
#: does not open an unbounded fan-out at the local server.
_MODEL_SHOW_CONCURRENCY: int = 8

#: Seconds the poll waits for ``/api/version``. Short of the poll's own limit,
#: so a server that never answers it still gets its models read.
_VERSION_TIMEOUT: float = 2.0
_DEFAULT_MODEL_METADATA_REFRESH_TIMEOUT: float = 10.0


class OllamaAdapter(LLMAdapter):
    """Adapter for Ollama API format.

    Converts between dataknobs standard types and Ollama's HTTP API format.
    Handles assistant tool_calls, tool result messages, and vision images.
    """

    def adapt_messages(
        self,
        messages: List[LLMMessage],
        system_prompt: str | None = None,
    ) -> List[Dict[str, Any]]:
        """Convert LLMMessages to Ollama chat format.

        Handles assistant messages with tool_calls, tool result messages,
        and vision messages with images from metadata.

        ``system_prompt`` is accepted for interface compatibility but
        ignored — Ollama passes system content as a normal message.

        Args:
            messages: Standard LLMMessage list.
            system_prompt: Accepted for interface compatibility but
                ignored — Ollama passes system content as a normal message.

        Returns:
            List of message dicts in Ollama format.
        """
        ollama_messages = []
        for msg in messages:
            message: Dict[str, Any] = {
                "role": msg.role,
                "content": msg.content or "",
            }

            # Include tool_calls on assistant messages so the model
            # retains structured memory of what it called.
            if msg.tool_calls and msg.role == "assistant":
                message["tool_calls"] = [
                    {
                        "function": {
                            "name": tc.name,
                            "arguments": tc.parameters,
                        },
                    }
                    for tc in msg.tool_calls
                ]

            # Ollama supports images in messages for vision models
            if msg.metadata.get("images"):
                message["images"] = msg.metadata["images"]

            ollama_messages.append(message)
        return ollama_messages

    def adapt_response(self, data: Any) -> LLMResponse:
        """Parse Ollama JSON response into LLMResponse.

        Args:
            data: Parsed JSON dict from Ollama ``/api/chat`` response.

        Returns:
            Standard ``LLMResponse`` with content, tool_calls, and usage.
            ``metadata`` keeps where the request's time went, under Ollama's
            own names and units: ``total_duration``, ``load_duration``,
            ``prompt_eval_duration`` and ``eval_duration`` in nanoseconds, and
            ``prompt_eval_cached_count``, the prompt tokens served from the
            server's cache (``prompt_eval_count``, in ``usage``, includes
            them). A field the server did not send is ``None``.
            ``metadata["thinking"]`` is the message's ``thinking``, the
            reasoning the server took out of the answer, when there is any.
            ``metadata["remote_host"]`` and ``["remote_model"]`` say where the
            reply was made, when the server says it forwarded the request.

        Raises:
            ValidationError: If a tool call carries arguments that are not,
                and do not decode to, a JSON object. See
                :meth:`LLMAdapter.tool_call_parameters`.
        """
        message = data.get("message", {})
        content = message.get("content", "")
        raw_tool_calls = message.get("tool_calls", [])

        tool_calls = self.build_tool_calls(
            (
                tc.get("function", {}).get("name", ""),
                tc.get("function", {}).get("arguments"),
                tc.get("id"),
            )
            for tc in raw_tool_calls
        )

        usage = None
        if "eval_count" in data:
            usage = {
                "prompt_tokens": data.get("prompt_eval_count", 0),
                "completion_tokens": data.get("eval_count", 0),
                "total_tokens": (data.get("prompt_eval_count", 0) + data.get("eval_count", 0)),
            }

        # Ollama reports a token-budget cut-off with done_reason == "length"
        # (the equivalent of Anthropic's max_tokens); done_reason == "stop"
        # is a clean finish. Older/streaming payloads may omit done_reason,
        # so fall back to the done flag.
        done_reason = data.get("done_reason")
        truncated = done_reason == "length"
        if tool_calls:
            finish_reason = "tool_calls"
        elif truncated:
            finish_reason = "length"
        elif data.get("done"):
            finish_reason = "stop"
        else:
            finish_reason = "length"

        return LLMResponse(
            content=content,
            model=data.get("model", ""),
            finish_reason=finish_reason,
            truncated=truncated,
            usage=usage,
            tool_calls=tool_calls,
            metadata={
                **{key: data.get(key) for key in _OLLAMA_TIMING_KEYS},
                "model_info": data.get("model", ""),
                **_ollama_remote(data),
                **reasoning_metadata(message.get("thinking") or ""),
            },
        )

    def adapt_config(self, config: LLMConfig) -> Dict[str, Any]:
        """Build Ollama options dict from config.

        Args:
            config: Standard LLMConfig.

        Built from the generation fields, ``options["num_ctx"]``, and each
        runtime option in ``config.options`` (``top_k``, ``repeat_penalty``,
        ...: :data:`_OLLAMA_RUNTIME_OPTIONS`), forwarded by name.

        Returns:
            Dictionary of Ollama options.

        Raises:
            ValidationError: ``options["num_ctx"]`` is set and is not a
                positive whole number.
        """
        gen = config.generation_params()
        options: Dict[str, Any] = {}

        if "temperature" in gen:
            options["temperature"] = float(gen["temperature"])
        if "top_p" in gen:
            options["top_p"] = float(gen["top_p"])
        if "seed" in gen:
            options["seed"] = int(gen["seed"])
        if "max_tokens" in gen:
            options["num_predict"] = int(gen["max_tokens"])
        if "stop_sequences" in gen:
            options["stop"] = list(gen["stop_sequences"])
        if "presence_penalty" in gen:
            options["presence_penalty"] = float(gen["presence_penalty"])
        if "frequency_penalty" in gen:
            options["frequency_penalty"] = float(gen["frequency_penalty"])
        num_ctx = _num_ctx(config.options)
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        # The server's other runtime options, by name and as given: it checks
        # their types itself (a wrong one is refused, see _refused_chat).
        for key in sorted(_OLLAMA_RUNTIME_OPTIONS & config.options.keys()):
            options[key] = config.options[key]

        return options

    def adapt_format(self, config: LLMConfig) -> str | Dict[str, Any] | None:
        """The ``format`` of an Ollama chat request: a JSON Schema, ``"json"``, or none.

        A schema constrains generation to that shape, so it is sent where one
        is set, even with ``response_format="json"`` too.

        Args:
            config: Standard LLMConfig.

        Returns:
            ``config.response_schema``, else ``"json"`` for JSON mode, else ``None``.
        """
        if config.response_schema is not None:
            return config.response_schema
        if config.response_format == "json":
            return "json"
        return None

    def adapt_tools(self, tools: list[Any]) -> list[Dict[str, Any]]:
        """Convert Tool objects to Ollama tools format.

        Ollama uses an OpenAI-compatible format with ``type: "function"``
        wrapping.

        Args:
            tools: List of Tool objects with ``name``, ``description``,
                and ``schema`` attributes.

        Returns:
            List of Ollama tool definitions.
        """
        return [self._tool_to_dict(tool) for tool in tools]

    @staticmethod
    def _tool_to_dict(tool: Any) -> Dict[str, Any]:
        """Convert a single Tool or raw dict to Ollama format."""
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.schema if hasattr(tool, "schema") else {},
            },
        }


class OllamaProvider(ProfileDetectionMixin, AsyncLLMProvider):
    """Ollama local LLM provider for privacy-first, offline LLM usage.

    Provides async access to locally-hosted Ollama models, enabling
    on-premise LLM deployment without cloud APIs. Perfect for sensitive
    data, air-gapped environments, and cost optimization.

    Features:
        - All Ollama models (Llama 2/3, Mistral, Phi, CodeLlama, etc.)
        - No API key required - fully local
        - Chat with message history
        - Streaming responses for real-time output
        - Embeddings for RAG and semantic search
        - Tool/function calling (Ollama 0.1.17+)
        - Vision models (LLaVA, bakllava)
        - Docker environment auto-detection
        - Custom model parameters (temperature, top_p, seed)
        - Zero-cost inference

    Example:
        ```python
        from dataknobs_llm.llm.providers import OllamaProvider
        from dataknobs_llm.llm.base import LLMConfig, LLMMessage

        # Basic local usage
        config = LLMConfig(
            provider="ollama",
            model="llama2",  # or llama3, mistral, phi, etc.
            temperature=0.7
        )

        async with OllamaProvider(config) as llm:
            # Simple completion
            response = await llm.complete("Explain decorators in Python")
            print(response.content)

            # Multi-turn conversation
            messages = [
                LLMMessage(role="system", content="You are a helpful assistant"),
                LLMMessage(role="user", content="What is recursion?"),
                LLMMessage(role="assistant", content="Recursion is..."),
                LLMMessage(role="user", content="Show me an example")
            ]
            response = await llm.complete(messages)

        # Code generation with CodeLlama
        code_config = LLMConfig(
            provider="ollama",
            model="codellama",
            temperature=0.2,  # Lower for more deterministic code
            max_tokens=500
        )

        llm = OllamaProvider(code_config)
        await llm.initialize()
        response = await llm.complete(
            "Write a Python function to merge two sorted lists"
        )
        print(response.content)

        # Remote Ollama server
        remote_config = LLMConfig(
            provider="ollama",
            model="llama2",
            api_base="http://192.168.1.100:11434"  # Remote server
        )

        # Docker usage (auto-detects)
        # In Docker, automatically uses host.docker.internal
        docker_config = LLMConfig(
            provider="ollama",
            model="mistral"
        )

        # Vision model with image input
        from dataknobs_llm.llm.base import LLMMessage
        import base64

        with open("image.jpg", "rb") as f:
            image_data = base64.b64encode(f.read()).decode()

        vision_config = LLMConfig(
            provider="ollama",
            model="llava"  # or bakllava
        )

        llm = OllamaProvider(vision_config)
        await llm.initialize()

        messages = [
            LLMMessage(
                role="user",
                content="What objects are in this image?",
                metadata={"images": [image_data]}
            )
        ]

        response = await llm.complete(messages)
        print(response.content)

        # Embeddings for RAG
        embed_config = LLMConfig(
            provider="ollama",
            model="nomic-embed-text"  # or mxbai-embed-large
        )

        llm = OllamaProvider(embed_config)
        await llm.initialize()

        # Single embedding
        embedding = await llm.embed("Sample text")
        print(f"Dimensions: {len(embedding)}")

        # Batch embeddings
        texts = [
            "Python programming",
            "Machine learning basics",
            "Web development with Flask"
        ]
        embeddings = await llm.embed(texts)
        print(f"Generated {len(embeddings)} embeddings")

        # Tool use (Ollama 0.1.17+)
        from dataknobs_llm import Tool

        class WeatherTool(Tool):
            def __init__(self):
                super().__init__("get_weather", "Get current weather")

            @property
            def schema(self):
                return {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                }

            async def execute(self, location: str):
                return f"sunny in {location}"

        response = await llm.complete(messages, tools=[WeatherTool()])
        for call in response.tool_calls or []:
            print(call.name, call.parameters)
        ```

    Args:
        config: LLMConfig, dataknobs Config, or dict with provider settings
        prompt_builder: Optional AsyncPromptBuilder for prompt rendering

    Attributes:
        base_url (str): Ollama API base URL (auto-detects Docker environment)
        _client: HTTP client for Ollama API

    See Also:
        LLMConfig: Configuration options
        AsyncLLMProvider: Base provider interface
        Ollama Documentation: https://ollama.ai
    """

    def __init__(
        self,
        config: Union[LLMConfig, "Config", Dict[str, Any]],
        prompt_builder: AsyncPromptBuilder | None = None,
    ):
        # Normalize config first
        llm_config = normalize_llm_config(config)
        super().__init__(llm_config, prompt_builder=prompt_builder)

        self.adapter = OllamaAdapter()
        # Keys another provider reads, already logged once by this instance.
        self._tolerated_option_keys: set[str] = set()
        # A bad ``num_ctx`` or ``think``, or an options key nothing reads, fails
        # where it was written, not on the first call.
        _num_ctx(llm_config.options)
        _think(llm_config.options)
        self._check_options(llm_config.options)

        # Check for Docker environment and adjust URL accordingly
        default_url = "http://localhost:11434"
        if os.path.exists("/.dockerenv"):
            # Running in Docker, use host.docker.internal
            default_url = "http://host.docker.internal:11434"

        # Allow environment variable override
        self.base_url = llm_config.api_base or os.environ.get("OLLAMA_BASE_URL", default_url)

        # From the last metadata poll: the server's release, and the hosts each
        # listed model is forwarded to, by canonical id. ``None`` is a listing
        # not read, or not readable at the last attempt.
        self._server_version: str | None = None
        self._onward_hosts: dict[str, tuple[str, ...] | None] | None = None
        # When the listing was last asked for, and how many times.
        self._listing_asked_at = 0.0
        self._listing_asks = 0

        # Live-first model-metadata source: capabilities + context window +
        # availability from GET /api/tags (installed set) enriched per-model by
        # POST /api/show (the server's authoritative `capabilities` array +
        # `model_info.<arch>.context_length`). Per-provider (owns its own cache);
        # refreshed out-of-band at the request boundary (TTL-gated, per-loop
        # locked) and read synchronously on the detect path. Enabled by default
        # (Ollama is local); disablable / tunable via LLMConfig.options. The
        # `name:tag`-aware matcher (`ollama_match_key`) is injected so the live
        # cache does not reintroduce the documented prefix-collision bug.
        self._live_source = LiveApiSource(
            self._list_ollama_models,
            _ollama_live_extractor,
            name="live_api",
            ttl=_coerce_ttl(
                llm_config.options.get("model_metadata_ttl"),
                default=_DEFAULT_MODEL_METADATA_TTL,
            ),
            refresh_timeout=_coerce_ttl(
                llm_config.options.get("model_metadata_refresh_timeout"),
                default=_DEFAULT_MODEL_METADATA_REFRESH_TIMEOUT,
            ),
            enabled=_coerce_bool(llm_config.options.get("model_metadata_live"), default=True),
            model_id=_ollama_entry_model_id,
            match=ollama_match_key,
            canonical_id=ollama_canonical_id,
        )

    def _build_options(self, config: LLMConfig | None = None) -> Dict[str, Any]:
        """Build options dict for Ollama API calls.

        Delegates to the adapter. Accepts ``None`` to use ``self.config``.
        """
        return self.adapter.adapt_config(config or self.config)

    def _analyze_response(self, response: LLMResponse) -> LLMResponse:
        """Parse ``<think>`` tags and run base-class thinking-only detection.

        Ollama returns a model's reasoning in the message's ``thinking``, which
        the adapter has already read. A model whose template it does not know
        leaves the reasoning in the answer, in ``<think>...</think>`` tags.
        This method takes the tags out of ``content``, and keeps their text in
        ``metadata["thinking"]`` unless the server sent the field.  After extraction, the base-class heuristic
        (empty content + high token usage) fires if the model produced *only*
        thinking and no visible answer.
        """
        if response.content:
            match = _THINK_TAG_RE.match(response.content)
            if match:
                thinking_text = match.group(1).strip()
                visible_text = match.group(2).strip()
                if thinking_text:
                    response.metadata.setdefault("thinking", thinking_text)
                # replace() copies every field (including ``truncated`` and any
                # field added to LLMResponse later), so extracting the visible
                # answer can never silently drop one — only ``content`` changes,
                # and ``metadata`` was already mutated in place above.
                response = replace(response, content=visible_text)
        return super()._analyze_response(response)

    def _messages_to_ollama(self, messages: List[LLMMessage]) -> List[Dict[str, Any]]:
        """Convert LLMMessage list to Ollama chat format.

        Delegates to the adapter.
        """
        return self.adapter.adapt_messages(messages)

    # Same finding as ``AsyncLLMProvider.initialize`` one level up, and the
    # same answer: ``LLMProvider`` declares the pair sync, so the whole async
    # subtree contradicts its own base. Resolving it moves the pair down into
    # ``SyncLLMProvider`` --- a public-ABC contract change needing consumer
    # verification, argued and deferred where the base declares it. Suppressed
    # here for that decision, not because this override is wrong.
    async def initialize(self) -> None:  # type: ignore[override]
        """Initialize Ollama client."""
        await self._check_start()
        try:
            import aiohttp

            connector = aiohttp.TCPConnector(force_close=True)
            self._session = aiohttp.ClientSession(
                connector=connector,
                timeout=aiohttp.ClientTimeout(total=self.config.timeout or 30.0),
                trace_configs=redirect_policy(self.config),
            )

            # Test connection and verify model availability
            try:
                async with self._session.get(f"{self.base_url}/api/tags") as response:
                    if response.status == 200:
                        data = await response.json()
                        models = [m["name"] for m in data.get("models", [])]
                        if models:
                            # Check if configured model is available
                            matching = _find_matching_models(self.config.model, models)
                            if matching and matching[0] != self.config.model:
                                # ``LLMConfig`` is a frozen ``StructuredConfig`` —
                                # replace the config via ``clone`` rather than
                                # mutating the (immutable) ``model`` field.
                                #
                                # ``self.config`` is a plain (mutable) instance
                                # attribute here, so reassigning it is fine. If
                                # this provider is ever migrated to
                                # ``StructuredConfigConsumer`` (where ``config`` is
                                # a read-only property), this site must rebind the
                                # backing ``_config`` instead — a plain
                                # ``self.config = ...`` would then raise at runtime.
                                self.config = self.config.clone(model=matching[0])
                                logger.info("Ollama: Using model %s", self.config.model)
                            elif not matching:
                                logger.warning(
                                    "Ollama: Model %s not found. Available: %s",
                                    self.config.model,
                                    models,
                                )
                        else:
                            logger.warning("Ollama: No models found. Please pull a model first.")
                    else:
                        logger.warning("Ollama: API returned status %s", response.status)
            except Exception as e:
                logger.warning("Ollama: Could not connect to %s: %s", self.base_url, e)

            self._is_initialized = True
        except ImportError as e:
            raise ImportError(
                "aiohttp package not installed. Install with: pip install 'dataknobs-llm[ollama]'"
            ) from e

    async def _close_client(self) -> None:
        """Close the aiohttp session."""
        if hasattr(self, "_session") and self._session:
            await self._session.close()
            await asyncio.sleep(_AIOHTTP_DRAIN_SECS)

    async def _list_ollama_models(self) -> list[dict[str, Any]]:
        """Collect installed models, enriched with live capabilities + context.

        The ``list_models`` callable for the provider's
        :class:`~..model_profile.LiveApiSource`. Queries ``GET /api/tags`` for
        the installed set, then ``POST /api/show`` per model to read the
        server's authoritative ``capabilities`` array and
        ``model_info.<arch>.context_length``, and its ``thinking`` entry.
        Returns one plain dict ``{name, capabilities, context_length, build,
        thinking}`` per installed model (the extractor's input); ``build`` is read from the ``/api/tags`` entry
        itself (:func:`_ollama_build`), so it costs no request.

        The same poll keeps the server's release (:meth:`get_server_info`) and
        where each listed model is forwarded (:meth:`get_route`). Both are
        replaced whole, so a model no longer listed has no route. A poll that
        cannot read the listing forgets both: the models' other facts are kept
        through an outage, but an old route could say a request stays on a
        server that now forwards it.

        The source drives this out-of-band (TTL-gated, per-loop-locked,
        ``refresh_timeout``-bounded), so the N+1 shape (one
        tags call + N show calls, N = installed-model count) is off the request
        path. The N ``/api/show`` probes run **concurrently** (bounded by
        :data:`_MODEL_SHOW_CONCURRENCY`) rather than sequentially, so a box with
        many installed models does not exhaust ``refresh_timeout`` on serial
        round-trips. A per-model ``/api/show`` failure is tolerated — that model
        still contributes ``available=True`` (from ``/api/tags``) with unknown
        capabilities / context (the heuristic then supplies capabilities).
        """
        listed: dict[str, dict[str, Any]] | None = None
        try:
            async with self._session.get(f"{self.base_url}/api/tags") as response:
                if response.status == 200:
                    data = await response.json()
                    listed = {
                        name: model
                        for model in data.get("models", [])
                        if isinstance(model, dict) and (name := model.get("name"))
                    }
        finally:  # also when the source's timeout cancels the read
            self._listing_asks += 1
            self._listing_asked_at = time.monotonic()
            if listed is None:
                self._onward_hosts = self._server_version = None
            else:
                onward_hosts: dict[str, tuple[str, ...] | None] = {}
                for name, tag in listed.items():
                    model_id, onward = ollama_canonical_id(name), _ollama_onward(tag)
                    # Names that differ only in case share an id. Where they go
                    # different ways, which one a request means is not known.
                    if onward_hosts.setdefault(model_id, onward) != onward:
                        onward_hosts[model_id] = None
                self._onward_hosts = onward_hosts
        if listed is None:
            return []
        if not listed:
            self._server_version = await self._read_server_version()
            return []
        sem = asyncio.Semaphore(_MODEL_SHOW_CONCURRENCY)

        async def _enrich(name: str) -> dict[str, Any]:
            entry: dict[str, Any] = {
                "name": name,
                "capabilities": None,
                "context_length": None,
                "build": _ollama_build(listed[name]),
                "thinking": None,
            }
            async with sem:
                try:
                    async with self._session.post(
                        f"{self.base_url}/api/show", json={"model": name}
                    ) as show_response:
                        if show_response.status == 200:
                            show = await show_response.json()
                            entry["capabilities"] = show.get("capabilities")
                            entry["context_length"] = _extract_context_length(
                                show.get("model_info")
                            )
                            entry["thinking"] = show.get("thinking")
                except Exception as exc:  # per-model best-effort — keep availability
                    logger.debug("Ollama /api/show failed for %s: %s", name, exc)
            return entry

        entries: list[dict[str, Any]]
        self._server_version, entries = await asyncio.gather(
            self._read_server_version(), asyncio.gather(*(_enrich(name) for name in listed))
        )
        return entries

    async def _read_server_version(self) -> str | None:
        """The release ``/api/version`` reports, or ``None`` when it gives none."""
        import aiohttp

        try:
            async with self._session.get(
                f"{self.base_url}/api/version",
                timeout=aiohttp.ClientTimeout(total=_VERSION_TIMEOUT),
            ) as response:
                if response.status != 200:
                    return None
                answer = await response.json()
        except Exception as exc:  # best-effort, as the rest of the poll is
            logger.debug("Ollama /api/version failed: %s", exc)
            return None
        return _text(answer.get("version")) if isinstance(answer, dict) else None

    def _detect_server_info(self) -> ServerInfo:
        """The address every request is sent to, and the release last reported."""
        return ServerInfo(kind="ollama", endpoint=self.base_url, version=self._server_version)

    def _detect_route(self, config: LLMConfig) -> tuple[str, ...] | None:
        """This server, and where it forwards the model, as its listing says.

        Read from the listing itself and not from the ``build`` facet: a
        configuration may pin a build, and a pin cannot say where the server
        sends a request. A model the listing does not name has no known route,
        since the server may forward one it has not listed.
        """
        here = super()._detect_route(config)
        onward = (self._onward_hosts or {}).get(ollama_canonical_id(config.model))
        return None if here is None or onward is None else here + onward

    async def _reread_route(self) -> None:
        """Ask for the server's listing again, unless it was read a moment ago.

        At once after a failed read, which would otherwise leave every request
        refused until the next poll is due. Callers waiting on one read share
        its answer, whatever it is.
        """
        age = time.monotonic() - self._listing_asked_at
        if self._onward_hosts is not None and age < _ROUTE_REREAD_SECS:
            return
        asks = self._listing_asks
        await self._live_source.refresh_while(lambda: self._listing_asks == asks)

    def _unknown_route_reason(self, model: str) -> str:
        """Why the server's listing does not settle where *model* runs."""
        if self._onward_hosts is None:
            return (
                "The server's model listing was not read: it could not be reached, or "
                "options['model_metadata_live'] is off."
            )
        if ollama_canonical_id(model) in self._onward_hosts:
            return (
                "The server forwards this model without saying where, or lists two models "
                "whose names differ only in case."
            )
        return "The server does not list this model."

    def _check_reply_origin(self, data: Dict[str, Any], config: LLMConfig) -> None:
        """Refuse a reply the server says was made somewhere not allowed.

        The listing said otherwise, so the text has already left: the caller is
        told, and is not handed the reply.
        """
        if self.config.allowed_destinations is None:
            return
        onward = _ollama_onward({key: data.get(key) for key in _OLLAMA_REMOTE_KEYS})
        if onward is None:
            self._refuse_destination(config.model, None, sent=True)
        self._check_hops(config.model, onward, sent=True)

    def _profile_resolver(self, config: LLMConfig) -> LayeredModelProfileResolver:
        """Compose the Ollama model-profile resolver for *config*.

        Precedence (highest first): config override → live ``/api/show`` cache
        (the per-provider :class:`~..model_profile.LiveApiSource`) → name-based
        heuristic. Live-first (the server authoritatively reports capabilities +
        context for installed models), heuristic as the graceful-degradation
        fallback for older servers — there is **no** bundled-resource layer
        (Ollama's model space is open-ended and user-pulled) and **no** pricing /
        output-ceiling layer (Ollama is local/free with no output cap). A consumer's
        ``LLMConfig.model_profile_overrides`` wins over all of them per facet.
        """
        return LayeredModelProfileResolver(
            [
                ConfigOverrideSource(
                    getattr(config, "model_profile_overrides", None),
                    canonical_id=ollama_canonical_id,
                ),
                self._live_source,
                _OLLAMA_HEURISTIC_SOURCE,
            ]
        )

    async def refresh_model_metadata(self) -> None:
        """Force an immediate refresh of the cached live model metadata.

        Public entry point for a consumer that prefers to drive freshness on
        their own schedule instead of relying on the TTL. Bypasses the TTL gate
        but honors ``options["model_metadata_live"]=false`` (a no-op then).
        Never raises — the underlying poll is best-effort.
        """
        if not self._is_initialized:
            await self.initialize()
        await self._live_source.force_refresh()

    async def validate_model(self) -> bool:
        """Validate model availability against the live ``available`` facet.

        Reads the resolved profile's ``available`` facet: the live source is the
        only source that sets it (``True`` for a model in the installed
        ``/api/tags`` set), so a model absent from the box resolves
        ``available=None`` → ``False`` — no bespoke direct-consult needed
        (unlike a provider whose lower resource layer sets a permissive
        ``available``). **Force-refreshes** the cache first (bypassing the TTL
        gate) so a model pulled since the last poll is seen immediately — an
        authoritative liveness check matching the pre-binding fresh-every-call
        ``/api/tags`` probe, not a value that can lag by up to a TTL. A cold
        cache against an unreachable server resolves ``False``; on a warm cache
        a transient poll failure leaves the last known state intact (a blip does
        not flip availability). Preserves the pre-binding behavior (installed →
        ``True``; not-installed / unreachable-cold → ``False``) as a resolved facet.
        """
        if not self._is_initialized or not hasattr(self, "_session"):
            return False
        await self._live_source.force_refresh()
        profile = self._profile_resolver(self.config).resolve(self.config.model)
        return bool(profile.available)

    def _build_shaped_options(self, config: LLMConfig) -> Dict[str, Any]:
        """Build Ollama ``options`` with the family's request-shape rules applied.

        Request-shaping choke point shared by ``complete`` and
        ``stream_complete``, mirroring the other providers' ``_build_api_kwargs``:
        delegates the request-shaping front-half to the shared
        :meth:`~..base.LLMProvider._shape_request_params` (resolves constraints
        once, drops family-rejected sampling params, clamps ``max_tokens`` to the
        ceiling — in canonical config space, independent of Ollama's nested
        ``options`` wire shape), builds the ``options`` dict, then applies any
        wire-level :meth:`~..base.LLMProvider._apply_param_remaps`. Ollama's
        auto-detected rules are empty by default (no ceiling, no rejected params,
        no remaps), so this is a byte-identical no-op in normal use — wired for the
        consumer-``constraints``-override / future-family path, symmetric with the
        other three providers.
        """
        shaped_config, _, constraints = self._shape_request_params(config)
        options = self._build_options(shaped_config)
        return self._apply_param_remaps(options, constraints.param_remaps)

    def _build_chat_payload(
        self,
        config: LLMConfig,
        messages: Union[str, List[LLMMessage]],
        tools: list[Any] | None,
        *,
        stream: bool,
        truncate: bool = False,
        extra: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Build the ``/api/chat`` request body ``complete`` and ``stream_complete`` send.

        The single choke point for the request body, as ``_build_api_kwargs`` is
        for OpenAI and Anthropic: the two entry points differ only in
        ``stream`` and in how they read the reply, so a field added here
        reaches both. Pure (no network); the caller refreshes the live model
        metadata first so the shaped ``options`` see it.

        Args:
            config: Runtime config (with any ``config_overrides`` applied).
            messages: A prompt, or the conversation.
            tools: Tool objects for function calling, if any.
            stream: Whether the server streams the reply.
            truncate: Whether the server may cut a prompt longer than the
                window. Always sent: omitted, the server cuts without a word.
            extra: The wire-only keywords :meth:`_resolve_call` returned
                (``keep_alive``), placed at the top level of the body.

        Returns:
            The request body.
        """
        # Every call's options are checked, as the configured ones were at
        # construction: a per-call ``options`` override reaches here merged.
        self._check_options(config.options)

        if isinstance(messages, str):
            messages = [LLMMessage(role="user", content=messages)]

        # Add system prompt if configured
        if config.system_prompt and (not messages or messages[0].role != "system"):
            messages = [LLMMessage(role="system", content=config.system_prompt)] + list(messages)

        # Options shaped by the model family's constraints — a no-op by
        # default; honors a consumer constraints override
        payload: Dict[str, Any] = {
            "model": config.model,
            "messages": self._messages_to_ollama(messages),
            "stream": stream,
            "options": self._build_shaped_options(config),
            "truncate": truncate,
        }

        # A schema, else JSON mode
        reply_format = self.adapter.adapt_format(config)
        if reply_format is not None:
            payload["format"] = reply_format

        if tools:
            payload["tools"] = self.adapter.adapt_tools(tools)
            if reply_format is not None:
                # Measured on Ollama 0.33.2 (qwen2.5:7b): with a format set, a
                # model asked to use a tool writes the call as JSON text and
                # makes none. Sent as asked, since a caller may want the format
                # for a turn that needs no tool, but not silently.
                logger.warning(
                    "Ollama request for %s sets a format (%s) and %d tool(s): a "
                    "constrained reply is unlikely to carry a tool call",
                    config.model,
                    "schema" if isinstance(reply_format, dict) else reply_format,
                    len(tools),
                )

        think = _think(config.options)
        if think is not None:
            self._check_think(config, think)
            payload["think"] = think

        payload.update(self._check_wire_kwargs(config, extra))
        return payload

    def _check_think(self, config: LLMConfig, think: bool | str) -> None:
        """Refuse a ``think`` value the model is known not to take.

        Known is what the server reported for this exact model, or what an
        override pins (:meth:`~..base.LLMProvider.get_thinking`). Otherwise
        the value is sent, and the server decides.

        - ``False`` is never refused: the server accepts it for every model,
          though one that cannot stop reasoning reasons at its lowest level.
        - ``True`` is refused for a model that does not reason. The server
          takes it for one that reasons by level, though it lists only levels.
        - A level is refused unless the model has it. The server would not
          refuse it for a model that reasons: it runs the default level
          without saying so.

        Raises:
            ValidationError: As above, naming the model, the value and what
                the model takes.
        """
        controls = self.get_thinking(config.model)
        if think is False or controls is None or controls.values is None:
            return
        if not any(value is not False for value in controls.values):
            raise ValidationError(
                f"options['think'] is {think!r}, and {config.model} does not think: "
                f"leave it unset, or set it to False"
            )
        if think is not True and think not in controls.values:
            takes = ", ".join(map(repr, controls.values))
            raise ValidationError(
                f"options['think'] is {think!r}, which {config.model} does not take: "
                f"it takes {takes}"
            )

    #: The generation settings its requests carry: what ``OllamaAdapter.adapt_config`` puts in the request's ``options``.
    sent_config_fields = frozenset(
        {
            "temperature",
            "max_tokens",
            "top_p",
            "stop_sequences",
            "seed",
            "presence_penalty",
            "frequency_penalty",
        }
    )

    option_keys = _OLLAMA_RUNTIME_OPTIONS | frozenset(
        {
            "think",
            "num_ctx",
            "model_metadata_live",
            "model_metadata_ttl",
            "model_metadata_refresh_timeout",
        }
    )

    def _check_options(self, options: Dict[str, Any]) -> None:
        """Refuse an ``options`` key this provider would ignore, unless another reads it.

        - A key Ollama reads (:attr:`option_keys`) is used.
        - A key the adapter builds from an ``LLMConfig`` field (``temperature``,
          ``num_predict``, ...) is refused, naming the field: one setting, one
          name.
        - A key another registered provider reads is tolerated, with one
          ``INFO`` line per key per provider: the config may be written for
          several providers.
        - Any other key is refused by name, with the closest key Ollama reads.

        Raises:
            ValidationError: As above.
        """
        readers: Dict[str, tuple[str, ...]] | None = None
        for key in options:
            if key in self.option_keys:
                continue
            field = _OLLAMA_CONFIG_DERIVED_OPTIONS.get(key)
            if field is not None:
                raise ValidationError(
                    f"options[{key!r}] is built from LLMConfig.{field}: set {field} "
                    f"instead, so the setting has one name"
                )
            if readers is None:
                from . import option_key_readers

                readers = option_key_readers()
            if key in readers:
                if key not in self._tolerated_option_keys:
                    self._tolerated_option_keys.add(key)
                    logger.info(
                        "options[%r] is read by %s; OllamaProvider does not use it",
                        key,
                        ", ".join(readers[key]),
                    )
                continue
            known = sorted(self.option_keys | set(_OLLAMA_CONFIG_DERIVED_OPTIONS))
            close = difflib.get_close_matches(key, known, n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise ValidationError(
                f"OllamaProvider does not read options[{key!r}], and no registered "
                f"provider does.{hint} Ollama reads: {', '.join(sorted(self.option_keys))}"
            )

    def _placeable_wire_kwargs(self) -> frozenset[str]:
        """``keep_alive``: how long the server keeps the model loaded after the call.

        Declared rather than read from a schema, since Ollama publishes none
        a client can load; the live test sends it. ``format`` and ``think``
        are built from the config, and the rest of the chat body is the
        request's frame.
        """
        return frozenset({"keep_alive"})

    # ``/api/embed`` takes a ``truncate`` flag, so both policies are honoured.
    _embedding_overflow_policies = frozenset({"refuse", "truncate"})

    # ``/api/embed`` refuses an over-long text with one body and two statuses
    # (Ollama 0.40.11): a 400 past the model's trained window, a 413 under it
    # but past the server's micro-batch (``bge-m3``: 8192 trained, 2048 cut).
    # The marker still decides, so a 413 without it stays an ``OperationError``.
    _context_length_statuses = frozenset({400, 413})

    # A schema is sent as the chat request's ``format``.
    _response_schema_supported = True

    #: Every request is held to ``LLMConfig.allowed_destinations``.
    enforces_allowed_destinations = True

    # ``/api/chat`` takes a ``truncate`` flag too, so both policies are honoured.
    _prompt_overflow_policies = frozenset({"refuse", "truncate"})

    def _context_length_details(self, detail: str) -> tuple[int | None, int | None]:
        """Read the counts from the chat refusal (:data:`_CHAT_OVERFLOW_COUNTS`).

        The embed refusal states none, so it yields ``(None, None)``.
        """
        match = _CHAT_OVERFLOW_COUNTS.search(detail)
        if match is None:
            return None, None
        return int(match.group(1)), int(match.group(2))

    def _detect_constraints(self, config: LLMConfig) -> ModelConstraints:
        """The profile's constraints, with ``max_input_tokens`` cut to ``num_ctx``.

        The window a request runs in is the smaller of the model's trained
        window and the one it asks for, so a budget read from the trained
        window alone would let a history grow past what the server loads.
        ``num_ctx`` alone when the profile knows no window. The profile's
        ``context_window`` facet is left alone: it is a fact about the model,
        and this is a fact about the request.

        A floor, not an exact figure: a server may load more than it was asked
        for. ``LLMConfig.constraints`` still overrides the result.
        """
        constraints = super()._detect_constraints(config)
        requested = _num_ctx(config.options)
        if requested is None:
            return constraints
        window = constraints.max_input_tokens
        return replace(
            constraints,
            max_input_tokens=requested if window is None else min(window, requested),
        )

    def _translate_api_error(self, exc: Exception) -> Exception | None:
        """Translate a raw aiohttp transport error into a dataknobs exception.

        Lets consumers catch by a dataknobs exception type instead of coupling
        to ``aiohttp``. Ollama has no SDK — it speaks HTTP over
        ``aiohttp``, so the gate is aiohttp's error hierarchy plus
        ``TimeoutError``. Extracts the status (from a
        ``ClientResponseError`` raised by ``raise_for_status()``; ``None`` for a
        connection error or timeout) and defers the status→type policy to
        :meth:`~dataknobs_llm.llm.base.LLMProvider._dataknobs_error_for_status`:

        - 429 → :class:`~dataknobs_common.exceptions.RateLimitError`,
        - a context-window overflow, on a 400 or a 413 (see
          :attr:`_context_length_statuses`) →
          :class:`~dataknobs_llm.exceptions.ContextLengthExceededError`,
        - any other 400 → :class:`~dataknobs_common.exceptions.ValidationError`,
        - 401/403 / other status / connection / timeout →
          :class:`~dataknobs_common.exceptions.OperationError`.

        Returns ``None`` for a non-transport exception so the caller re-raises
        it unchanged — this is what lets the domain-specific
        :class:`~dataknobs_llm.exceptions.ToolsNotSupportedError` (raised for a
        400 "does not support tools" body) pass through untranslated. The
        original error is preserved on ``__cause__`` — callers raise
        ``... from exc``.
        """
        import aiohttp

        if isinstance(exc, aiohttp.ClientResponseError):
            retry_after = self._retry_after_from_headers(getattr(exc, "headers", None))
            return self._dataknobs_error_for_status(exc.status, str(exc), retry_after=retry_after)
        if isinstance(exc, (aiohttp.ClientError, TimeoutError)):
            return self._dataknobs_error_for_status(None, str(exc))
        return None

    @asynccontextmanager
    async def _open_chat(
        self,
        config: LLMConfig,
        messages: Union[str, List[LLMMessage]],
        tools: list[Any] | None,
        *,
        stream: bool,
        extra: Dict[str, Any] | None = None,
    ) -> AsyncIterator[_OpenedChat]:
        """POST ``/api/chat`` with ``truncate: false``; resend a refused prompt if allowed.

        The one place a chat request is opened, shared by :meth:`complete` and
        :meth:`stream_complete`, which differ only in how they read the
        accepted response. Every failure is classified here, so the two
        cannot disagree about one:

        - a model without tool support raises
          :class:`~dataknobs_llm.exceptions.ToolsNotSupportedError`;
        - a prompt longer than the window raises
          :class:`~dataknobs_llm.exceptions.ContextLengthExceededError`, with
          the server's counts, under ``prompt_overflow="refuse"``. It is
          logged at ``DEBUG`` only: the typed error is the signal, and a
          caller that compacts on it does so routinely. Under ``"truncate"``
          the request is sent again with ``truncate: true`` and the cut is
          reported (:meth:`_report_prompt_truncated`);
        - anything else is logged at ``ERROR`` and raised as its dataknobs type.

        A refusal arrives as a 400 before any reply, so a stream is resent
        before its first chunk.

        Yields:
            The accepted response, and the cut made to get it, if any.
        """
        await self._check_route(config.model)
        truncating = self.prompt_overflow_policy(config) == "truncate"
        payload = self._build_chat_payload(
            config, messages, tools, stream=stream, truncate=False, extra=extra
        )
        url = f"{self.base_url}/api/chat"
        try:
            async with self._session.post(url, json=payload) as response:
                if response.status < 400:
                    yield _OpenedChat(response, None)
                    return
                refusal = await self._refused_chat(response, config, payload, truncating=truncating)
            payload = {**payload, "truncate": True}
            await self._check_route(config.model)
            async with self._session.post(url, json=payload) as response:
                if response.status >= 400:
                    # Nothing is left to cut to: a second overflow is raised as
                    # a refusal would be, and any other failure as itself.
                    await self._refused_chat(response, config, payload, truncating=False)
                report = self._report_prompt_truncated(
                    config.model, refusal.prompt_tokens, refusal.context_window
                )
                yield _OpenedChat(response, report)
        except Exception as exc:
            # This also covers the caller's ``async with`` body, which reads the
            # response at the ``yield``: a transport or decode error there is
            # translated as one here would be. A dataknobs error passes through
            # unchanged, and so does an exception nothing recognises.
            self._raise_translated(exc)

    async def _refused_chat(
        self,
        response: Any,
        config: LLMConfig,
        payload: Dict[str, Any],
        *,
        truncating: bool,
    ) -> ContextLengthExceededError:
        """Classify a refused chat request, and raise it unless it may be resent.

        Returns:
            The overflow error, when *truncating* and the refusal is one; the
            caller resends the request with ``truncate: true``.

        Raises:
            ToolsNotSupportedError: The model does not support tools.
            ContextLengthExceededError: The prompt is longer than the window
                and *truncating* is false.
            ValidationError: An option has the wrong type. Ollama answers that
                with a 500, which would otherwise read as its own failure.
            DataknobsError: Any other refusal, as its dataknobs type.
        """
        body = await response.text()
        wrong_type = _OPTION_TYPE_REFUSAL.search(_error_detail(body))
        if wrong_type is not None:
            # A 500, but the caller's input: an option of the wrong type.
            raise ValidationError(
                f"Ollama refused options[{wrong_type.group(1)!r}] for {config.model}: "
                f"it must be of type {wrong_type.group(2)}"
            )
        if response.status == 400 and "does not support tools" in body:
            raise ToolsNotSupportedError(
                model=config.model,
                suggestion=(
                    "For tool support, use: llama3.1:8b, qwen3:8b, mistral:7b, or command-r:latest"
                ),
            )
        try:
            await raise_for_status_with_body(response, body=body)
        except Exception as exc:
            error = self._translate_api_error(exc)
            if error is None:
                raise
            if isinstance(error, ContextLengthExceededError):
                if truncating:
                    return error
                logger.debug(
                    "Ollama refused a prompt of %s token(s) for %s: longer than its "
                    "%s-token window",
                    error.prompt_tokens,
                    config.model,
                    error.context_window,
                )
                raise error from exc
            # What identifies the request, never its content: the messages
            # and schema are the caller's data.
            logger.error(
                "Ollama API error (status %s) for model %s, %d message(s), request keys %s: %s",
                response.status,
                config.model,
                len(payload["messages"]),
                sorted(payload),
                body,
            )
            raise error from exc
        # A real response at 400 or above has raised by here.
        raise self._dataknobs_error_for_status(response.status, body)

    async def complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate completion using Ollama chat endpoint.

        A prompt longer than the window is refused, or cut and reported, as
        ``prompt_overflow`` says (see :meth:`_open_chat`). A cut sets
        ``metadata["prompt_truncated"]`` on the response.

        Args:
            messages: Input messages or prompt
            config_overrides: Optional dict to override config fields for this
                request (any field in ``ALLOWED_CONFIG_OVERRIDES``)
            tools: Optional list of Tool objects for function calling
            **kwargs: A config field (``temperature=``, ...) is a per-call
                override; ``keep_alive`` is sent in the request body; any other
                is refused by name (:meth:`_resolve_call`).

        Raises:
            ContextLengthExceededError: The prompt is longer than the window
                under ``prompt_overflow="refuse"``.
            ToolsNotSupportedError: *tools* were given to a model without them.
        """
        if not self._is_initialized:
            await self.initialize()

        # The call's settings: config-field keywords applied as overrides,
        # every other keyword checked as one Ollama's chat endpoint takes.
        runtime_config, wire_extra = self._resolve_call(config_overrides, kwargs)

        # Keep the live model-metadata cache fresh (TTL-gated, ≤1 poll per TTL
        # per loop) so the constraint reads in _build_shaped_options see current
        # context-window / (consumer-overridden) shaping rules.
        await self._live_source.refresh_if_stale()

        async with self._open_chat(
            runtime_config, messages, tools, stream=False, extra=wire_extra
        ) as opened:
            data = await opened.response.json()
            self._check_reply_origin(data, runtime_config)

        return self._parse_reply(data, runtime_config, opened)

    def _parse_reply(
        self, data: Dict[str, Any], runtime_config: LLMConfig, opened: _OpenedChat
    ) -> LLMResponse:
        """A whole reply as the analyzed response, for ``complete`` and a stream alike.

        The model is the one this call asked for, which ``initialize`` bound
        to an installed tag; a prompt the server cut is recorded as
        ``metadata["prompt_truncated"]``.
        """
        parsed = self.adapter.adapt_response(data)
        parsed.model = runtime_config.model
        if opened.prompt_truncated is not None:
            parsed.metadata["prompt_truncated"] = opened.prompt_truncated
        return self._analyze_response(parsed)

    async def stream_complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[LLMStreamResponse]:
        """Generate streaming completion using Ollama chat endpoint.

        Uses the ``/api/chat`` endpoint with ``stream: true`` so that the
        model's native chat template is applied and tool calls are supported,
        matching the behaviour of :meth:`complete`, including what it does
        with a prompt longer than the window. A cut sets
        ``metadata["prompt_truncated"]`` on the final chunk.

        Args:
            messages: Input messages or prompt
            config_overrides: Optional dict to override config fields for this
                request (any field in ``ALLOWED_CONFIG_OVERRIDES``)
            tools: Optional list of Tool objects for function calling.
            **kwargs: A config field (``temperature=``, ...) is a per-call
                override; ``keep_alive`` is sent in the request body; any other
                is refused by name (:meth:`_resolve_call`).

        Raises:
            ContextLengthExceededError: The prompt is longer than the window
                under ``prompt_overflow="refuse"``, before any chunk.
            ToolsNotSupportedError: *tools* were given to a model without them.
        """
        if not self._is_initialized:
            await self.initialize()

        # The call's settings: config-field keywords applied as overrides,
        # every other keyword checked as one Ollama's chat endpoint takes.
        runtime_config, wire_extra = self._resolve_call(config_overrides, kwargs)

        # Keep the live model-metadata cache fresh before shaping (mirrors
        # complete()) — same choke point, TTL-gated.
        await self._live_source.refresh_if_stale()

        async with self._open_chat(
            runtime_config, messages, tools, stream=True, extra=wire_extra
        ) as opened:
            # Each line holds the part of the message it adds: some reasoning,
            # some answer, or the tool calls, which come before the last line.
            # The last line has the counts, so the whole message is assembled
            # and parsed with it, as the buffered reply is.
            content: list[str] = []
            thinking: list[str] = []
            tool_calls: list[Dict[str, Any]] = []
            async for line in opened.response.content:
                if not line:
                    continue
                data = json.loads(line.decode("utf-8"))
                self._check_reply_origin(data, runtime_config)
                msg = data.get("message", {})
                delta = msg.get("content") or ""
                piece = msg.get("thinking") or ""
                content.append(delta)
                thinking.append(piece)
                tool_calls += msg.get("tool_calls") or []
                if data.get("done", False):
                    whole = {
                        **msg,
                        "content": "".join(content),
                        "thinking": "".join(thinking),
                        "tool_calls": tool_calls,
                    }
                    parsed = self._parse_reply({**data, "message": whole}, runtime_config, opened)
                    yield LLMStreamResponse.final_from(parsed, delta=delta)
                else:
                    yield LLMStreamResponse(delta=delta, metadata=reasoning_metadata(piece))

    def embedding_variant(self) -> str | None:
        """``"api-embed"``, joined by the base variant (``"+truncate"`` under the opt-in).

        ``/api/embed`` returns unit-length vectors where ``/api/embeddings``,
        which this provider used before it, returned some models' at their raw
        norm (``nomic-embed-text``'s at about 22). The directions agree, so a
        cosine store is unaffected, but a store under any other metric ranks
        the two kinds against each other wrongly. Naming the endpoint makes
        every vector written before the move read as another model's, so it is
        re-embedded rather than compared.
        """
        policy = super().embedding_variant()
        return f"api-embed+{policy}" if policy else "api-embed"

    async def embed(
        self, texts: Union[str, List[str]], **kwargs: Any
    ) -> Union[List[float], List[List[float]]]:
        """Generate embeddings on ``/api/embed``, one text per request.

        **Overflow.** ``/api/embed`` truncates an over-long input unless told
        not to, so every text is first sent with ``truncate: false``: omitting
        the flag would turn the default refusal into truncation with nobody
        having asked. Under ``"refuse"`` an over-long text raises
        :class:`~dataknobs_llm.exceptions.ContextLengthExceededError` (the
        server answers 400). Under ``"truncate"`` a text refused that way, and
        only that way, is sent again with ``truncate: true``, and is reported
        as cut, with the length the server cut it to.

        **Why the refusal decides, not the model's window.** The server cuts
        at the smallest of the model's trained window, ``num_ctx`` and its own
        micro-batch, and ``/api/show`` reports only the first. ``bge-m3``
        reports 8192 and is cut at 2048 (Ollama 0.33.2), so no count compared
        against the window could see that cut. The refusal is the server's
        own answer to "would this be cut?", so every cut is reported, and a
        text that fits the window exactly is not mistaken for one. The cost is
        one extra request per over-long text, refused before any embedding is
        computed.

        **One text per request** so that a cut can be attributed. A batch
        overflow fails the whole request with no position.

        The live model metadata is refreshed here at the request boundary, as
        ``complete`` does (TTL-gated), so a provider used only to embed learns
        its model's capabilities from the server too.

        **Width.** ``/api/embed`` takes a ``dimensions`` parameter, but
        nothing says which models were trained to be cut to one, so a stated
        width is checked rather than forwarded. Declaring the width a model
        *does* produce stays valid and silent; the rule is that a stated
        width is never ignored.

        Args:
            texts: A single text or a batch.
            **kwargs: ``dimensions`` (int) overrides ``LLMConfig.dimensions``
                for this call. Checked, not forwarded --- see above.

        Raises:
            ValueError: A text is empty. The server answers one with no
                vector, so it is refused, by position, before anything is sent.
        """
        truncate = self.embedding_overflow_policy() == "truncate"
        if not self._is_initialized:
            await self.initialize()
        await self._live_source.refresh_if_stale()

        if isinstance(texts, str):
            texts = [texts]
            single = True
        else:
            single = False

        # ``/api/embed`` answers "" with 200 and no vector (Ollama 0.33.2), so
        # an empty text is refused here, before any of the batch is sent.
        empty = [position for position, text in enumerate(texts) if not text]
        if empty:
            raise ValueError(
                f"OllamaProvider cannot embed an empty text: position {empty[0]} of "
                f"the batch is empty, and the server returns no vector for it"
            )

        requested = self._requested_embedding_dimensions(kwargs)

        embeddings = []
        cut: list[int] = []
        cut_to = 0
        for position, text in enumerate(texts):
            try:
                data = await self._post_embed(text, truncate=False)
            except ContextLengthExceededError:
                if not truncate:
                    raise
                data = await self._post_embed(text, truncate=True)
                cut.append(position)
                cut_to = max(cut_to, int(data.get("prompt_eval_count", 0)))
            self._check_reply_origin(data, self.config)
            embeddings.append(data["embeddings"][0])

        self._warn_embedding_truncated(cut, cut_to)
        self._check_embedding_width(embeddings, requested)
        return embeddings[0] if single else embeddings

    async def _post_embed(self, text: str, *, truncate: bool) -> dict[str, Any]:
        """One ``/api/embed`` request, its failure translated.

        ``truncate`` is always sent, since the endpoint's own default is to
        truncate. An overflow under ``truncate=False`` raises
        :class:`~dataknobs_llm.exceptions.ContextLengthExceededError`.
        """
        await self._check_route()
        payload = {"model": self.config.model, "input": text, "truncate": truncate}
        try:
            async with self._session.post(f"{self.base_url}/api/embed", json=payload) as response:
                await raise_for_status_with_body(response)
                data: dict[str, Any] = await response.json()
                return data
        except Exception as exc:
            self._raise_translated(exc)

    def _build_prompt(self, messages: List[LLMMessage]) -> str:
        """Build prompt from messages."""
        prompt = ""
        for msg in messages:
            if msg.role == "system":
                prompt += f"System: {msg.content}\n\n"
            elif msg.role == "user":
                prompt += f"User: {msg.content}\n\n"
            elif msg.role == "assistant":
                prompt += f"Assistant: {msg.content}\n\n"
        return prompt
