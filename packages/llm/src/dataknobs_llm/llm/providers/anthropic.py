# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Anthropic Claude LLM provider implementation.

This module provides Anthropic Claude API integration for dataknobs-llm, supporting:
- Claude 3 (Opus, Sonnet, Haiku) and Claude 2 models
- Native tools API for function calling
- Vision capabilities (Claude 3+)
- Streaming responses
- Long context windows (up to 200k tokens)
- Advanced reasoning and coding capabilities

The AnthropicProvider uses the official Anthropic Python SDK and supports
all standard Anthropic API parameters including system prompts, temperature,
and token limits.

Example:
    ```python
    from dataknobs_llm.llm.providers import AnthropicProvider
    from dataknobs_llm.llm.base import LLMConfig

    # Create provider
    config = LLMConfig(
        provider="anthropic",
        model="claude-3-sonnet-20240229",
        api_key="sk-ant-...",  # or set ANTHROPIC_API_KEY env var
        temperature=0.7,
        max_tokens=1024
    )

    async with AnthropicProvider(config) as llm:
        # Simple completion
        response = await llm.complete("Explain quantum computing")
        print(response.content)

        # Streaming for real-time output
        async for chunk in llm.stream_complete("Write a story"):
            print(chunk.delta, end="", flush=True)

        # Tool use (Claude 3+). Pass Tool objects; the adapter renders them
        # into Anthropic's input_schema form.
        response = await llm.complete(messages, tools=[calculator_tool])
        for call in response.tool_calls or []:
            print(call.name, call.parameters)
    ```

See Also:
    - Anthropic API Documentation: https://docs.anthropic.com/
    - anthropic Python package: https://github.com/anthropics/anthropic-sdk-python
"""

import asyncio
import functools
import logging
import os
from typing import TYPE_CHECKING, Any, Dict, List, Union, AsyncIterator

from dataknobs_common.exceptions import ValidationError

from ..base import (
    LLMAdapter,
    LLMConfig,
    LLMMessage,
    LLMResponse,
    LLMStreamResponse,
    AsyncLLMProvider,
    ModelConstraints,
    check_caller_payload,
    normalize_claude_stop_reason,
    normalize_llm_config,
    reasoning_metadata,
    sdk_parameters,
)
from ._claude_shared import (
    CLAUDE_5_TEMPERATURE_REJECTORS,
    CLAUDE_HEURISTIC_PROFILE_SOURCE,
    CLAUDE_RESOURCE_PROFILE_SOURCE,
    MODERN_CAPABILITY_FAMILIES,
    RESOURCE_MODEL_INPUT_LIMITS,
    RESOURCE_MODEL_LIMITS,
    claude_heuristic_profile,
    claude_resource_profile,
    load_model_input_limits_resource,
    load_model_limits_resource,
    resource_ceiling,
    resource_input_ceiling,
)
from ..model_profile import (
    ConfigOverrideSource,
    LayeredModelProfileResolver,
    LiveApiSource,
    ModelProfile,
)
from ..profile_detection import ProfileDetectionMixin
from ..server_info import ServerInfo
from dataknobs_llm.prompts import AsyncPromptBuilder

logger = logging.getLogger(__name__)

#: Claude model families that reject ``temperature``, the ``max_tokens``
#: fallback resource, the family-matching resolvers, AND the two non-live Claude
#: family profile sources (capability heuristic + ceiling resource) are all
#: Claude-family knowledge shared with the Bedrock (Claude-on-Bedrock) provider,
#: so they live in :mod:`._claude_shared` and are imported above. Module aliases
#: preserve the historical ``_``-prefixed names some call sites reference — the
#: profile sources moved verbatim, so the Anthropic resolver is byte-identical.
_CLAUDE_5_TEMPERATURE_REJECTORS = CLAUDE_5_TEMPERATURE_REJECTORS
_RESOURCE_MODEL_LIMITS = RESOURCE_MODEL_LIMITS
_RESOURCE_MODEL_INPUT_LIMITS = RESOURCE_MODEL_INPUT_LIMITS
_load_model_limits_resource = load_model_limits_resource
_load_model_input_limits_resource = load_model_input_limits_resource
_resource_ceiling = resource_ceiling
_resource_input_ceiling = resource_input_ceiling
_MODERN_CAPABILITY_FAMILIES = MODERN_CAPABILITY_FAMILIES
_resource_profile = claude_resource_profile
_heuristic_profile = claude_heuristic_profile
_RESOURCE_PROFILE_SOURCE = CLAUDE_RESOURCE_PROFILE_SOURCE
_HEURISTIC_PROFILE_SOURCE = CLAUDE_HEURISTIC_PROFILE_SOURCE

#: Sampling parameters that ``adapt_config`` may forward and that a model
#: family might reject. Used by the 400-retry safety net to identify which
#: forwarded param an "unsupported parameter" 400 refers to.
_SAMPLING_PARAMS: tuple[str, ...] = (
    "temperature",
    "top_p",
    "stop_sequences",
    "frequency_penalty",
    "presence_penalty",
)

#: What ``_build_api_kwargs`` and the entry points build: the request's frame,
#: the wire names of config fields, and ``output_config`` (built from
#: ``LLMConfig.response_schema``). A keyword naming one is not placeable.
_ANTHROPIC_BUILT = frozenset(
    {
        "model",
        "messages",
        "system",
        "max_tokens",
        "temperature",
        "top_p",
        "stop_sequences",
        "tools",
        "stream",
        "output_config",
    }
)


@functools.cache
def _anthropic_sdk_arguments() -> frozenset[str]:
    """The arguments both ``messages.create`` and ``messages.stream`` take.

    The SDK's signatures are closed, so this is what it lets through. A
    request field the API reads but the SDK has no argument for (``temperature``
    and ``top_p`` since SDK 2.x) is sent in ``extra_body`` instead.
    """
    from anthropic.resources.messages import AsyncMessages

    return sdk_parameters(AsyncMessages.create, AsyncMessages.stream)


#: The Claude stop-reason normalization table + truncation detection live in
#: ``dataknobs_llm.llm.base`` (:func:`normalize_claude_stop_reason`), shared
#: verbatim with the Bedrock Converse adapter since Bedrock runs Claude.

#: Default TTL (seconds) governing how often the live Anthropic Models API is
#: re-polled for per-model output-token (``max_tokens``) ceilings. A fresh cache
#: entry is a no-op (no I/O); a refresh happens **at most once per TTL per
#: process** (per event loop), never per request. Overridable per provider via
#: ``LLMConfig.options["model_limits_ttl"]`` — the "freshness vs. API traffic"
#: knob: near-zero → re-fetch each call (maximal freshness), large → minimal
#: Models-API traffic.
_DEFAULT_MODEL_LIMITS_TTL: float = 3600.0

#: Default hard timeout (seconds) on a single Models-API refresh poll. The
#: refresh runs under the per-loop lock, so a *hung* (not erroring) Models API
#: would otherwise stall every cold-cache caller for the full client
#: ``config.timeout`` (60s by default). Bounding the poll independently keeps a
#: hung control-plane from blocking the request path: on timeout the poll is
#: cancelled, the lock released, and the request proceeds on the cached/resource
#: value (the refresh is best-effort). Overridable per provider via
#: ``LLMConfig.options["model_limits_refresh_timeout"]``.
_DEFAULT_MODEL_LIMITS_REFRESH_TIMEOUT: float = 10.0


def _anthropic_live_extractor(model_obj: Any) -> ModelProfile:
    """Project one Anthropic Models-API model object into a partial profile.

    The ``extractor`` half of the Anthropic :class:`~..model_profile.LiveApiSource`
    binding: reads the two ceiling columns off a live ``ModelInfo``
    (:func:`_extract_max_tokens` / :func:`_extract_max_input_tokens`) into a
    :class:`~..model_profile.ModelProfile` partial. Anthropic serves only the two
    ceilings live, so the other facets stay ``None`` (a model reporting only its
    input window yields ``max_output_tokens=None`` — the ceiling then resolves via
    the lower-precedence bundled resource, per facet). The
    :class:`~..model_profile.LiveApiSource` caches the entry only when at least one
    facet is known, so a model reporting neither column is skipped.
    """
    return ModelProfile(
        max_output_tokens=_extract_max_tokens(model_obj),
        context_window=_extract_max_input_tokens(model_obj),
    )


def _extract_max_tokens(model_obj: Any) -> int | None:
    """Read a model object's ``max_tokens`` (output ceiling), or ``None``.

    The typed ``anthropic`` ``ModelInfo`` exposes ``max_tokens`` directly; the
    ``model_dump()`` fallback is defensive for an SDK whose typed surface lags
    the REST payload. A missing / non-integer value yields ``None`` (the model
    then resolves via the resource fallback).
    """
    return _extract_model_int(model_obj, "max_tokens")


def _extract_max_input_tokens(model_obj: Any) -> int | None:
    """Read a model object's ``max_input_tokens`` (input ceiling), or ``None``.

    The input/context-window sibling of :func:`_extract_max_tokens`. The typed
    ``anthropic`` ``ModelInfo`` exposes ``max_input_tokens`` directly; a missing
    / non-integer value (or an older SDK that predates the column) yields
    ``None`` (the model then resolves via the resource fallback).
    """
    return _extract_model_int(model_obj, "max_input_tokens")


def _extract_model_int(model_obj: Any, field: str) -> int | None:
    """Read an integer *field* off a Models-API model object, or ``None``.

    Shared core of :func:`_extract_max_tokens` / :func:`_extract_max_input_tokens`
    so the two ceiling extractions cannot drift on the typed-attr →
    ``model_dump()`` fallback → int-coercion logic. The typed ``anthropic``
    ``ModelInfo`` exposes the field directly; the ``model_dump()`` fallback is
    defensive for an SDK whose typed surface lags the REST payload.
    """
    value = getattr(model_obj, field, None)
    if value is None and hasattr(model_obj, "model_dump"):
        try:
            value = model_obj.model_dump().get(field)
        except Exception:  # pragma: no cover - defensive against SDK shape
            value = None
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return None


def _coerce_bool(value: Any, *, default: bool) -> bool:
    """Coerce a config ``options`` value to ``bool`` (string-tolerant).

    ``LLMConfig.options`` values may arrive as strings from a config file, so
    ``"false"`` must not read as truthy. Mirrors the defensive coercion the
    provider applies to other option knobs.
    """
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


#: Process-level cache of sampling params discovered — via a 400 at request
#: time — to be rejected by a given model, keyed by lowercased model id. The
#: safety net for families the static table doesn't know yet: the first request
#: pays one 400, the offending param is dropped and retried, and the discovery
#: is folded into :meth:`AnthropicProvider._detect_constraints` so subsequent
#: requests to the same model drop it up front (≤1 wasted round-trip per model
#: per process). A consumer can still pre-empt this entirely by declaring the
#: param in ``LLMConfig.constraints``.
_DISCOVERED_REJECTED_PARAMS: Dict[str, set[str]] = {}

#: Valid ``system_message_policy`` values governing how a **mid-conversation**
#: ``role="system"`` message is handled (a *leading* system prompt is always
#: hoisted into the top-level ``system`` param — Anthropic's Messages API has
#: no inline ``system`` role). See :meth:`AnthropicAdapter.adapt_messages`.
#:
#: - ``"inline"`` — convert the message to a ``user`` message at its position,
#:   consolidating content blocks so role-alternation and
#:   ``tool_use`` ↔ ``tool_result`` adjacency stay valid. **Default** —
#:   preserves the notice's positional, in-context meaning.
#: - ``"hoist"`` — merge into the top-level ``system`` param (legacy behavior;
#:   positionally lossy but a byte-for-byte back-compat escape hatch).
#: - ``"warn"`` — log a warning naming the message, then hoist (makes the
#:   lossy case visible without changing structure).
#: - ``"reject"`` — raise :class:`~dataknobs_common.exceptions.ValidationError`
#:   (treat a mid-conversation system message as a configuration error).
_SYSTEM_MESSAGE_POLICIES: frozenset[str] = frozenset({"inline", "hoist", "warn", "reject"})

#: Default mid-conversation system-message policy. ``"inline"`` is the safe
#: default because the adapter's content-block consolidation keeps the adapted
#: request structurally valid (no consecutive same-role messages, tool pairing
#: preserved), so the more-correct positional semantics carry no alternation
#: risk.
_DEFAULT_SYSTEM_MESSAGE_POLICY: str = "inline"

#: Cap on how much of a mid-conversation system message body is echoed into a
#: ``warn``-policy log line — enough to identify the offending message without
#: dumping an arbitrarily large payload.
_WARN_CONTENT_PREVIEW_CHARS: int = 120


if TYPE_CHECKING:
    from dataknobs_config.config import Config


class AnthropicAdapter(LLMAdapter):
    """Adapter for Anthropic Messages API format.

    Converts between dataknobs standard types (LLMMessage, LLMResponse,
    LLMConfig) and Anthropic-specific formats. Key differences from other
    providers:

    - System messages are a top-level ``system`` parameter, not in the
      message list.
    - Assistant tool calls use ``content`` blocks with ``type="tool_use"``.
    - Tool results are ``role="user"`` messages with ``type="tool_result"``
      content blocks paired via ``tool_use_id``.
    """

    # Anthropic requires max_tokens on every request.
    DEFAULT_MAX_TOKENS: int = 1024

    def __init__(
        self,
        *,
        system_message_policy: str = _DEFAULT_SYSTEM_MESSAGE_POLICY,
        accepts_inline_system: bool = False,
    ) -> None:
        """Build the adapter.

        Args:
            system_message_policy: How a **mid-conversation** ``role="system"``
                message is handled — one of :data:`_SYSTEM_MESSAGE_POLICIES`
                (``"inline"``/``"hoist"``/``"warn"``/``"reject"``). A *leading*
                system prompt always hoists regardless. Read from
                ``LLMConfig.options["system_message_policy"]`` by
                :class:`AnthropicProvider`.
            accepts_inline_system: Whether the model family accepts an inline
                ``role="system"`` message in the ``messages`` array (the S1
                :class:`~dataknobs_llm.llm.base.ModelConstraints.accepts_inline_system`
                datum — ``False`` for Anthropic). When ``True``, a
                mid-conversation system message is left in place and the policy
                is not consulted (the family handles it natively).

        Raises:
            ValidationError: If ``system_message_policy`` is not a recognized
                policy — a configuration error, surfaced fail-closed at
                construction rather than silently defaulted.
        """
        super().__init__()
        if system_message_policy not in _SYSTEM_MESSAGE_POLICIES:
            raise ValidationError(
                f"Unknown system_message_policy {system_message_policy!r}. "
                f"Valid policies: {sorted(_SYSTEM_MESSAGE_POLICIES)}."
            )
        self.system_message_policy = system_message_policy
        self.accepts_inline_system = accepts_inline_system

    def adapt_messages(
        self,
        messages: List[LLMMessage],
        system_prompt: str | None = None,
    ) -> tuple[str, List[Dict[str, Any]]]:
        """Convert LLMMessages to Anthropic Messages API format.

        A **leading** ``role="system"`` message (before any non-system
        message) is always hoisted into the top-level ``system`` param —
        Anthropic's Messages API has no inline ``system`` role. A
        **mid-conversation** ``role="system"`` message is handled per the
        configured :attr:`system_message_policy` (unless
        :attr:`accepts_inline_system` is ``True``, in which case it is left in
        place). Under ``"inline"`` the message becomes a ``user`` message at
        its position; content-block consolidation
        (:meth:`_append_user_block`) keeps the adapted sequence structurally
        valid — no consecutive same-role messages, and every ``tool_result``
        stays adjacent/paired to its ``tool_use`` (the exact conditions the
        Anthropic API enforces).

        Args:
            messages: Standard LLMMessage list.
            system_prompt: Optional system prompt from provider config to
                merge with any system messages found in the list.

        Returns:
            Tuple of ``(system_content, anthropic_messages)`` where
            ``system_content`` should be passed as the ``system`` API
            parameter and ``anthropic_messages`` as ``messages``.

        Raises:
            ValidationError: Under ``system_message_policy="reject"`` when a
                mid-conversation system message is encountered.
        """
        anthropic_messages: List[Dict[str, Any]] = []
        system_content = system_prompt or ""
        seen_non_system = False

        for msg in messages:
            if msg.role == "system":
                if not seen_non_system:
                    # Leading system prompt — always hoist (correct + required).
                    system_content = self._merge_system(system_content, msg.content)
                elif self.accepts_inline_system:
                    # The family accepts an inline system message — leave it in
                    # place rather than hoisting or converting. RESERVED: no
                    # current Claude model accepts a role="system" entry in the
                    # Messages `messages` array (it is a 400), so this branch is
                    # dormant for every model AnthropicAdapter serves today. It
                    # exists only for a hypothetical future Claude family that
                    # sets accepts_inline_system=True via S1 constraints; do NOT
                    # force constraints={"accepts_inline_system": True} for a
                    # current model — use policy 'inline' instead.
                    anthropic_messages.append({"role": "system", "content": msg.content})
                elif self._mid_system_inlines(msg):
                    self._append_user_block(
                        anthropic_messages,
                        {"type": "text", "text": msg.content},
                    )
                else:
                    system_content = self._merge_system(system_content, msg.content)
                continue

            seen_non_system = True
            if msg.role == "assistant" and msg.tool_calls:
                content_blocks: List[Dict[str, Any]] = []
                if msg.content:
                    content_blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    content_blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id or tc.name,
                            "name": tc.name,
                            "input": tc.parameters,
                        }
                    )
                anthropic_messages.append(
                    {
                        "role": "assistant",
                        "content": content_blocks,
                    }
                )
            elif msg.role == "tool":
                # Anthropic expects tool results as user messages with
                # tool_result content blocks paired by tool_use_id.
                # Consecutive tool results (and an inlined system notice) must
                # be consolidated into a single user message — the API rejects
                # consecutive messages with the same role.
                tool_use_id = msg.tool_call_id or msg.name or "unknown"
                self._append_user_block(
                    anthropic_messages,
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": msg.content,
                    },
                )
            elif (
                msg.role == "user"
                and anthropic_messages
                and anthropic_messages[-1]["role"] == "user"
            ):
                # A plain user turn directly following another user turn (e.g.
                # after an inlined system notice) must consolidate — the API
                # rejects consecutive same-role messages. A lone user turn
                # still passes through as a plain string (below).
                self._append_user_block(
                    anthropic_messages,
                    {"type": "text", "text": msg.content},
                )
            else:
                anthropic_messages.append(
                    {
                        "role": msg.role,
                        "content": msg.content,
                    }
                )

        return system_content, anthropic_messages

    @staticmethod
    def _merge_system(existing: str, addition: str) -> str:
        """Concatenate a system message into the accumulated system content."""
        return f"{existing}\n\n{addition}" if existing else addition

    def _mid_system_inlines(self, msg: LLMMessage) -> bool:
        """Apply the policy to a mid-conversation system message.

        Returns ``True`` when the message should be inlined as a ``user``
        message at its position, ``False`` when it should be hoisted into the
        top-level ``system`` param. ``"warn"`` logs then hoists; ``"reject"``
        raises. A *leading* system message never reaches this method.

        Raises:
            ValidationError: Under ``system_message_policy="reject"``.
        """
        policy = self.system_message_policy
        if policy == "inline":
            return True
        if policy == "hoist":
            return False
        if policy == "warn":
            preview = (msg.content or "")[:_WARN_CONTENT_PREVIEW_CHARS]
            logger.warning(
                'Mid-conversation role="system" message hoisted into the '
                "top-level system prompt (content: %r) — its positional, "
                "in-context meaning is lost. Set "
                "options.system_message_policy='inline' to preserve it at "
                "position, or 'reject' to treat it as a configuration error.",
                preview,
            )
            return False
        # policy == "reject"
        raise ValidationError(
            'Mid-conversation role="system" message rejected by '
            "system_message_policy='reject'. Anthropic's Messages API has no "
            "inline system role; move the system content to the leading "
            "position, or select policy 'inline'/'hoist'/'warn'."
        )

    @staticmethod
    def _append_user_block(
        anthropic_messages: List[Dict[str, Any]],
        block: Dict[str, Any],
    ) -> None:
        """Add a content block to the current ``user`` turn, order-safely.

        Consolidates into the preceding message when it is a ``user`` turn so
        the adapted sequence never has two consecutive ``user`` messages and a
        ``tool_result`` stays adjacent to the ``tool_use`` it answers. A
        plain-string ``user`` turn is promoted to a content-block list so the
        new block can join it; otherwise a fresh ``user`` message is started.

        Anthropic's Messages API additionally requires every ``tool_result``
        block to come **first** in a user turn's content array — any ``text``
        must follow all tool results, or the request is a 400. So a
        ``tool_result`` is spliced in *after the last existing* ``tool_result``
        (keeping the tool results grouped at the front, in first-seen order)
        rather than appended blindly onto the end past an inlined-notice
        ``text`` block; every other block appends at the end, already after the
        tool results. This keeps the headline case — a mid-conversation system
        notice inlined between an assistant ``tool_use`` and its following
        ``tool_result`` — a valid request instead of an invalid
        ``[text, tool_result]`` ordering.
        """
        if anthropic_messages and anthropic_messages[-1]["role"] == "user":
            last = anthropic_messages[-1]
            content = last["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}] if content else []
                last["content"] = content
            if block.get("type") == "tool_result":
                insert_at = 0
                for i, existing in enumerate(content):
                    if existing.get("type") == "tool_result":
                        insert_at = i + 1
                content.insert(insert_at, block)
            else:
                content.append(block)
        else:
            anthropic_messages.append({"role": "user", "content": [block]})

    def adapt_response(self, response: Any) -> LLMResponse:
        """Parse Anthropic response into LLMResponse.

        Iterates content blocks to handle text, tool_use, and mixed
        responses. Builds ``ToolCall`` objects from ``tool_use`` blocks.

        Args:
            response: Anthropic ``Message`` object from the SDK.

        Returns:
            Standard ``LLMResponse`` with content, tool_calls, and usage. The
            text of ``thinking`` blocks is in ``metadata["thinking"]``, and
            ``metadata["thinking_redacted"]`` is ``True`` when a
            ``redacted_thinking`` block was present.
        """
        content = ""
        thinking = ""
        redacted = False
        raw_calls: list[tuple[str, Any, str | None]] = []

        for block in response.content:
            if block.type == "text":
                content += block.text
            elif block.type == "tool_use":
                raw_calls.append((block.name, block.input, block.id))
            elif block.type == "thinking":
                thinking += block.thinking
            elif block.type == "redacted_thinking":
                redacted = True

        tool_calls = self.build_tool_calls(raw_calls)

        usage = None
        if hasattr(response, "usage"):
            usage = {
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": (response.usage.input_tokens + response.usage.output_tokens),
            }

        finish_reason, truncated, metadata = normalize_claude_stop_reason(response.stop_reason)
        metadata.update(reasoning_metadata(thinking, redacted=redacted))

        return LLMResponse(
            content=content,
            model=response.model,
            finish_reason=finish_reason,
            truncated=truncated,
            usage=usage,
            tool_calls=tool_calls,
            metadata=metadata,
        )

    def adapt_config(self, config: LLMConfig) -> Dict[str, Any]:
        """Build Anthropic API parameters from config.

        Shared by ``complete()`` and ``stream_complete()`` to prevent
        parameter drift between methods.

        Args:
            config: Standard LLMConfig.

        Returns:
            Dictionary of Anthropic API parameters.
        """
        gen = config.generation_params()
        params: Dict[str, Any] = {
            "model": config.model,
            "max_tokens": gen.get("max_tokens", self.DEFAULT_MAX_TOKENS),
        }
        if "temperature" in gen:
            params["temperature"] = gen["temperature"]
        if "top_p" in gen:
            params["top_p"] = gen["top_p"]
        if "stop_sequences" in gen:
            params["stop_sequences"] = gen["stop_sequences"]
        if config.response_schema is not None:
            # Structured outputs: always enforced, so the schema must close
            # every object (``additionalProperties: false``); a model without
            # structured outputs is refused by the API with a 400.
            params["output_config"] = {
                "format": {"type": "json_schema", "schema": config.response_schema}
            }
        return params

    def adapt_tools(self, tools: list[Any]) -> list[Dict[str, Any]]:
        """Convert Tool objects to Anthropic tools format.

        Args:
            tools: List of Tool objects with ``name``, ``description``,
                and ``schema`` attributes.

        Returns:
            List of Anthropic tool definitions.
        """
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.schema if hasattr(tool, "schema") else {},
            }
            for tool in tools
        ]


class AnthropicProvider(ProfileDetectionMixin, AsyncLLMProvider):
    r"""Anthropic Claude LLM provider with full API support.

    Provides async access to Anthropic's Claude models including Claude 3
    (Opus, Sonnet, Haiku) and Claude 2. Supports advanced features like
    native tool use, vision, and extended context windows.

    Features:
        - Claude 3 Opus/Sonnet/Haiku and Claude 2 models
        - Native tools API for function calling (Claude 3+)
        - Vision capabilities for image understanding (Claude 3+)
        - Streaming responses for real-time output
        - Long context windows (up to 200k tokens)
        - Advanced reasoning and coding capabilities
        - System prompts for behavior control
        - JSON output mode

    Example:
        ```python
        from dataknobs_llm.llm.providers import AnthropicProvider
        from dataknobs_llm.llm.base import LLMConfig, LLMMessage

        # Basic usage
        config = LLMConfig(
            provider="anthropic",
            model="claude-3-sonnet-20240229",
            api_key="sk-ant-...",
            temperature=0.7,
            max_tokens=1024
        )

        async with AnthropicProvider(config) as llm:
            # Simple completion
            response = await llm.complete("Explain machine learning")
            print(response.content)

            # With system prompt
            messages = [
                LLMMessage(
                    role="system",
                    content="You are an expert Python tutor"
                ),
                LLMMessage(
                    role="user",
                    content="How do I use decorators?"
                )
            ]
            response = await llm.complete(messages)

        # Long context processing (Claude 3+)
        long_config = LLMConfig(
            provider="anthropic",
            model="claude-3-opus-20240229",
            max_tokens=4096
        )

        llm = AnthropicProvider(long_config)
        await llm.initialize()

        # Process large document
        with open("large_doc.txt") as f:
            long_text = f.read()  # Up to 200k tokens!

        response = await llm.complete(
            f"Summarize this document:\n\n{long_text}"
        )

        # Tool use (Claude 3+)
        from dataknobs_llm import Tool

        class WebSearchTool(Tool):
            def __init__(self):
                super().__init__("web_search", "Search the web")

            @property
            def schema(self):
                return {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                }

            async def execute(self, query: str):
                return f"results for {query}"

        messages = [
            LLMMessage(
                role="user",
                content="Search for latest AI news"
            )
        ]

        response = await llm.complete(messages, tools=[WebSearchTool()])
        for call in response.tool_calls or []:
            print(f"Tool: {call.name}")
            print(f"Input: {call.parameters}")
        ```

    Args:
        config: LLMConfig, dataknobs Config, or dict with provider settings
        prompt_builder: Optional AsyncPromptBuilder for prompt rendering

    Attributes:
        _client: Anthropic AsyncAnthropic client instance

    See Also:
        LLMConfig: Configuration options
        AsyncLLMProvider: Base provider interface
        Anthropic API Docs: https://docs.anthropic.com/
    """

    # A schema is sent as ``output_config.format`` (structured outputs).
    _response_schema_supported = True

    #: Every request is held to ``LLMConfig.allowed_destinations``.
    enforces_allowed_destinations = True

    def __init__(
        self,
        config: Union[LLMConfig, "Config", Dict[str, Any]],
        prompt_builder: AsyncPromptBuilder | None = None,
    ):
        # Normalize config first
        llm_config = normalize_llm_config(config)
        super().__init__(llm_config, prompt_builder=prompt_builder)
        # Mid-conversation system-message policy is a request-shape decision:
        # the policy comes from provider options, while whether the family even
        # accepts an inline system message is the S1 ModelConstraints datum
        # (False for Anthropic — resolved from self.config so a constraints
        # override is honored). Both are passed to the adapter, keeping the
        # LLMAdapter.adapt_messages ABC signature stable for other adapters.
        # Both are captured once here at construction rather than resolved
        # per-call: for Anthropic accepts_inline_system is model-invariant
        # (False for every model) and system_message_policy is not a per-call
        # config_overrides surface, so construction-time capture is correct. A
        # future family whose accepts_inline_system varied by model would need
        # this resolved per-call in adapt_messages instead.
        policy = str(
            llm_config.options.get("system_message_policy", _DEFAULT_SYSTEM_MESSAGE_POLICY)
        )
        # Dynamic ceiling resolution knobs (see the module-level
        # _anthropic_live_extractor / LiveApiSource docs). Read once from options
        # with defensive coercion — config-file values may be strings. The live
        # Models-API source is per-provider (each provider owns its own cache):
        # it wraps this provider's paginated `_list_models` walker + the ceiling
        # extractor, carrying the TTL / per-loop-lock / source-aware refresh.
        self._model_limits_dynamic = _coerce_bool(
            llm_config.options.get("model_limits_dynamic"), default=True
        )
        self._model_limits_ttl = _coerce_ttl(
            llm_config.options.get("model_limits_ttl"),
            default=_DEFAULT_MODEL_LIMITS_TTL,
        )
        self._model_limits_refresh_timeout = _coerce_ttl(
            llm_config.options.get("model_limits_refresh_timeout"),
            default=_DEFAULT_MODEL_LIMITS_REFRESH_TIMEOUT,
        )
        self._live_source = LiveApiSource(
            self._list_models,
            _anthropic_live_extractor,
            name="live_api",
            ttl=self._model_limits_ttl,
            refresh_timeout=self._model_limits_refresh_timeout,
            enabled=self._model_limits_dynamic,
        )
        # Built after the live source because the adapter's accepts_inline_system
        # datum resolves constraints through _profile_resolver → self._live_source.
        self.adapter = AnthropicAdapter(
            system_message_policy=policy,
            accepts_inline_system=self.get_constraints().accepts_inline_system,
        )

    # Same finding as ``AsyncLLMProvider.initialize`` one level up, and the
    # same answer already written beside ``OpenAIProvider.initialize``:
    # ``LLMProvider`` declares the pair sync, so the whole async subtree
    # contradicts its own base. Resolving it moves the pair down into
    # ``SyncLLMProvider`` --- a public-ABC contract change needing consumer
    # verification, argued and deferred where the base declares it. Suppressed
    # here for that decision, not because this override is wrong. The sibling
    # carried the suppression and this one did not, which is the only reason
    # the finding showed up here alone.
    async def initialize(self) -> None:  # type: ignore[override]
        """Initialize Anthropic client."""
        try:
            import anthropic

            api_key = self.config.api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("Anthropic API key not provided")

            self._client = anthropic.AsyncAnthropic(
                api_key=api_key,
                # Empty is unset: the SDK would take "" as the address.
                base_url=self.config.api_base or None,
                timeout=self.config.timeout,
                # A redirect sends the text again, to a host the check never saw.
                http_client=(
                    None
                    if self.config.allowed_destinations is None
                    else anthropic.DefaultAsyncHttpxClient(follow_redirects=False)
                ),
            )
            await self._check_start()
            self._is_initialized = True
        except ImportError as e:
            raise ImportError(
                "anthropic package not installed. Install with: pip install anthropic"
            ) from e
        # NOTE: initialize() deliberately does NO network I/O beyond building
        # the client. The per-model max_tokens ceilings are refreshed lazily at
        # the first request boundary (complete and stream_complete both
        # call self._live_source.refresh_if_stale() before the clamp), so the
        # first completion already clamps against fresh data without initialize()
        # incurring a swallowed Models-API round-trip.

    def _detect_server_info(self) -> ServerInfo | None:
        """The address the SDK client was built with; ``None`` before :meth:`initialize`.

        The client's rather than ``api_base``, since the SDK reads
        ``ANTHROPIC_BASE_URL`` when the configuration names no address.
        """
        if self._client is None:
            return None
        return ServerInfo(kind="anthropic", endpoint=str(self._client.base_url))

    async def _list_models(self) -> list[Any]:
        """Collect every model from the Models API (auto-paged).

        ``client.models.list()`` returns an ``AsyncPaginator``; iterating it
        with ``async for`` walks all pages, so no model is missed. Passed to the
        provider's :class:`~..model_profile.LiveApiSource` as its ``list_models``
        callable — the source drives it out-of-band (TTL-gated, per-loop-locked)
        and caches the extracted ceilings.
        """
        collected: list[Any] = []
        async for model_obj in self._client.models.list(limit=1000):
            collected.append(model_obj)
        return collected

    async def refresh_model_metadata(self) -> None:
        """Force an immediate refresh of the Models-API metadata cache.

        Public entry point for a consumer that prefers to drive freshness on
        their own schedule instead of relying on the TTL. Bypasses the TTL gate
        but honors ``options["model_limits_dynamic"]=false`` (a no-op then).
        Never raises — the underlying poll is best-effort. Delegates to the
        provider's :class:`~..model_profile.LiveApiSource`.
        """
        if not self._is_initialized:
            await self.initialize()
        await self._live_source.force_refresh()

    async def refresh_model_limits(self) -> None:
        """Force an immediate refresh of the cached per-model output ceilings.

        The ceilings come from the same Models-API cache every other live
        facet does, so this is :meth:`refresh_model_metadata` under the name
        it had first.
        """
        await self.refresh_model_metadata()

    def _profile_resolver(self, config: LLMConfig) -> LayeredModelProfileResolver:
        """Compose the Anthropic profile resolver for *config*.

        Precedence (highest first): config override → live Models-API cache
        (the per-provider :class:`~..model_profile.LiveApiSource`) → bundled
        resource → heuristic. The ceiling facets resolve live-else-resource; the
        capability / rejected-param facets come from the heuristic; a consumer's
        ``LLMConfig.model_profile_overrides`` wins over all of them per facet.
        """
        return LayeredModelProfileResolver(
            [
                ConfigOverrideSource(getattr(config, "model_profile_overrides", None)),
                self._live_source,
                _RESOURCE_PROFILE_SOURCE,
                _HEURISTIC_PROFILE_SOURCE,
            ]
        )

    async def _close_client(self) -> None:
        """Close the Anthropic client."""
        if self._client:
            await self._client.close()

    async def validate_model(self) -> bool:
        """Validate model availability against the live Models API.

        Queries the provider's own model listing (mirroring the OpenAI
        provider) rather than maintaining a hardcoded version whitelist,
        which silently goes stale every release — the previous list
        predated Claude 4 and so rejected *every* current model. Returns
        ``False`` on any error (uninitialized client, listing outage) so a
        transient failure never hard-fails a caller. The match accepts an
        exact id, a configured bare alias that is a substring of a dated
        snapshot id, or a listed id that is a substring of the configured
        id — the same family-alias philosophy as the token-ceiling matcher.
        An invitation-only model absent from the account's listing correctly
        resolves to ``False``.
        """
        try:
            if not self._is_initialized:
                await self.initialize()
            # Bound the poll like the LiveApiSource refresh so a hung
            # control-plane cannot stall the caller for the full client timeout.
            models = await asyncio.wait_for(
                self._list_models(),
                timeout=self._model_limits_refresh_timeout,
            )
            listed = [str(getattr(m, "id", "")).lower() for m in models]
        except Exception:
            return False
        model = self.config.model.lower()
        return any(bool(mid) and (model == mid or model in mid or mid in model) for mid in listed)

    def _detect_constraints(self, config: LLMConfig) -> ModelConstraints:
        """Auto-detect Anthropic request-shape constraints for *config*'s model.

        Two Anthropic-specific rules, both string-matched by family
        (mirroring :meth:`_detect_capabilities`):

        - ``accepts_inline_system=False`` for **every** Anthropic model —
          Anthropic's Messages API has no inline ``system`` role; a system
          message is always a top-level ``system`` param. Read by the
          mid-conversation system-message policy.
        - ``rejected_params={"temperature"}`` for the Claude 5 family, which
          returns a 400 when ``temperature`` is supplied. The Claude 4.x
          family (``claude-opus-4-8``, ``claude-haiku-4-5-...``) still accepts
          it, so the match distinguishes the generations.
        - ``max_tokens_ceiling`` from the resolved profile's
          ``max_output_tokens`` facet (the per-provider
          :class:`~..model_profile.LiveApiSource` else :func:`_resource_profile`)
          — the live Models-API value cached per-provider (kept fresh by the
          TTL-gated :meth:`LiveApiSource.refresh_if_stale` refresh) else the
          bundled fallback resource else ``None`` (permissive). Read by
          :meth:`_build_api_kwargs` to clamp an over-ceiling ``max_tokens`` down
          before the call. The read is a synchronous cache lookup (no I/O); the
          async refresh at the request boundary keeps the cache current.
        - ``max_input_tokens`` from the profile's ``context_window`` facet — the
          model's input/context-window size (same live/cached/fallback machinery
          as ``max_tokens_ceiling``). Informational (not clamped); a consumer
          reads it to size an input budget (e.g. proactive history compaction).

        Matches on ``config.model`` (not ``self.config.model``) so a per-call
        model override resolves the overriding family's constraints — see
        :meth:`~dataknobs_llm.llm.base.LLMProvider.get_constraints`.

        Any params discovered at runtime via the 400-retry safety net (see
        :meth:`_recover_rejected_param`) are folded in for the current process,
        so a family the static table doesn't know yet self-corrects after one
        request.

        Both are the auto-detected defaults; a consumer overrides either via
        ``LLMConfig.constraints`` (see :meth:`_resolve_constraints`).

        The two ceiling facets and the family ``rejected_params`` come from the
        resolved :class:`~..model_profile.ModelProfile` (live cache → resource →
        heuristic, config-override on top); the runtime-discovered rejected params
        (:data:`_DISCOVERED_REJECTED_PARAMS`) are *unioned* on afterward — a
        process-local self-correction overlay that is deliberately additive to,
        not overridden by, the declarative profile.
        """
        model = config.model.lower()
        profile = self._resolve_profile(config)
        rejected: set[str] = set(profile.rejected_params or ())
        rejected |= _DISCOVERED_REJECTED_PARAMS.get(model, set())
        return ModelConstraints(
            rejected_params=frozenset(rejected),
            accepts_inline_system=False,
            max_tokens_ceiling=profile.max_output_tokens,
            max_input_tokens=profile.context_window,
            param_remaps=dict(profile.param_remaps or {}),
        )

    #: The generation settings its requests carry: what ``AnthropicAdapter.adapt_config`` reads.
    sent_config_fields = frozenset({"temperature", "max_tokens", "top_p", "stop_sequences"})

    option_keys = frozenset(
        {
            "model_limits_dynamic",
            "model_limits_ttl",
            "model_limits_refresh_timeout",
            "system_message_policy",
        }
    )

    def _placeable_wire_kwargs(self) -> frozenset[str]:
        """What ``messages.create`` and ``messages.stream`` both take, less what is built.

        Read from the SDK's closed signatures, so it is Anthropic's own list:
        ``metadata``, ``thinking``, ``tool_choice``, ``extra_headers`` and the
        rest. Placed as arguments to the SDK call.
        """
        return _anthropic_sdk_arguments() - _ANTHROPIC_BUILT

    def _build_api_kwargs(
        self, config: LLMConfig, extra: Dict[str, Any] | None = None
    ) -> Dict[str, Any]:
        """Build Anthropic API params with the family's request-shape rules applied.

        Single choke point over :meth:`AnthropicAdapter.adapt_config` shared by
        ``complete`` and ``stream_complete``: delegates the
        request-shaping front-half to the base
        :meth:`~dataknobs_llm.llm.base.LLMProvider._shape_request_params`
        (resolves constraints once, drops family-rejected sampling params and
        clamps ``max_tokens`` down to the family ceiling — both drop/clamp-and-warn,
        never silent), adapts the shaped config to Anthropic wire params, then
        applies any wire-level
        :meth:`~dataknobs_llm.llm.base.LLMProvider._apply_param_remaps`. Because
        the config-space shaping happens in canonical config space, the exact same
        clamp/drop logic serves the Bedrock (Claude-on-Bedrock) provider too — no
        per-provider duplication.

        No current Claude family declares a ``param_remaps``, so the wire remap is
        a no-op today; it is wired here (symmetric with the OpenAI choke point) so
        a family that later needs a rename — or a consumer supplying one via
        ``LLMConfig.constraints`` — is honored without re-plumbing the provider.

        The shaping resolves from the passed *runtime* ``config`` (not
        ``self.config``), so a per-call model or ``constraints`` override is
        honored — the shaping reflects the model actually being sent. Constraints
        are resolved once and threaded into both the config-space shaping and the
        wire remap.

        A field the API reads but the SDK has no argument for (``temperature``
        and ``top_p`` since SDK 2.x, whose signatures are closed) is moved into
        ``extra_body``, which the SDK merges into the request body. Passed as
        an argument, it would raise ``TypeError`` before any request. A
        caller's own ``extra_body`` is merged with it, and may carry only
        fields the request does not already build or take as an argument
        (:func:`~..base.check_caller_payload`), so it cannot replace a shaped
        setting.

        Args:
            config: Runtime config, from :meth:`_resolve_call`.
            extra: The wire-only keywords :meth:`_resolve_call` returned.

        Raises:
            ValidationError: The caller's ``extra_body`` is not a mapping, or
                names a field the request builds or the SDK takes as an
                argument.

        Returns:
            Anthropic API parameter dict with rejected params removed and
            ``max_tokens`` clamped to the family ceiling.
        """
        shaped_config, wire_extra, constraints = self._shape_request_params(config, extra)
        wire = self.adapter.adapt_config(shaped_config)
        wire = self._apply_param_remaps(wire, constraints.param_remaps)
        arguments = _anthropic_sdk_arguments()
        body = {key: wire.pop(key) for key in list(wire) if key not in arguments}
        body.update(
            check_caller_payload(
                "extra_body", wire_extra.pop("extra_body", None), _ANTHROPIC_BUILT | arguments
            )
        )
        if body:
            wire["extra_body"] = body
        wire.update(wire_extra)
        return wire

    def _translate_api_error(self, exc: Exception) -> Exception | None:
        """Translate a raw Anthropic SDK error into a dataknobs exception.

        Lets consumers catch by a dataknobs exception type instead of coupling
        to the ``anthropic`` SDK's classes. Does the SDK-specific gate (is this
        an ``anthropic.APIError``?) and extraction (status, ``retry-after``),
        then defers the status→type policy to
        :meth:`~dataknobs_llm.llm.base.LLMProvider._dataknobs_error_for_status`:

        - 429 → :class:`~dataknobs_common.exceptions.RateLimitError`
          (with ``retry_after`` when the header is present),
        - 400 → :class:`~dataknobs_common.exceptions.ValidationError`,
        - 401/403 and any other Anthropic API error (other status, connection,
          timeout) → :class:`~dataknobs_common.exceptions.OperationError`.

        Returns ``None`` for a non-Anthropic exception so the caller re-raises
        it unchanged (a bug in our own code is never masked as an API error).
        The original SDK error is preserved on ``__cause__`` — callers raise
        ``... from exc``.
        """
        try:
            import anthropic
        except ImportError:  # pragma: no cover - anthropic is installed post-init
            return None
        if not isinstance(exc, anthropic.APIError):
            return None
        status = getattr(exc, "status_code", None)
        response = getattr(exc, "response", None)
        retry_after = self._retry_after_from_headers(getattr(response, "headers", None))
        return self._dataknobs_error_for_status(status, str(exc), retry_after=retry_after)

    def _recover_rejected_param(self, exc: Exception, api_kwargs: Dict[str, Any]) -> str | None:
        """Drop a sampling param an unexpected 400 identifies, for one retry.

        The safety net for a model family the static constraint table doesn't
        know yet. On a 400 whose message unambiguously names exactly one
        sampling param that is present in ``api_kwargs`` (or its ``extra_body``),
        this **mutates**
        ``api_kwargs`` to drop that param, memoizes the discovery (unless the
        request turned on extended thinking, which makes the refusal
        per-request) in
        :data:`_DISCOVERED_REJECTED_PARAMS` (so subsequent requests to the same
        model drop it up front — ≤1 wasted round-trip per model per process),
        and returns the dropped param name so the caller can retry once.

        Conservative by design — returns ``None`` (no retry) unless it can
        pin down exactly one offending param, so an ambiguous or unrelated 400
        is translated (S4) rather than blindly retried. Only genuine Anthropic
        400s (``status_code == 400``) are considered.

        Args:
            exc: The exception raised by ``messages.create``/``.stream``.
            api_kwargs: The request kwargs (mutated in place on a hit).

        Returns:
            The dropped param name, or ``None`` when no safe recovery applies.
        """
        if getattr(exc, "status_code", None) != 400:
            return None
        text = str(exc).lower()
        # A field the SDK has no argument for travels in ``extra_body``.
        body = api_kwargs.get("extra_body") or {}
        present = [p for p in _SAMPLING_PARAMS if p in api_kwargs or p in body]
        named = [p for p in present if p in text]
        if len(named) != 1:
            return None
        param = named[0]
        if param in api_kwargs:
            del api_kwargs[param]
        else:
            api_kwargs["extra_body"] = {k: v for k, v in body.items() if k != param}
        # With extended thinking on, the API refuses a sampling param for that
        # request only; the model takes it without thinking. Remembering the
        # refusal would drop the configured value from every later request.
        # ``{"type": "disabled"}`` is thinking off, so that refusal is the model's.
        thinking = api_kwargs.get("thinking")
        thinking_on = bool(thinking) and not (
            isinstance(thinking, dict) and thinking.get("type") == "disabled"
        )
        if not thinking_on:
            model = str(api_kwargs.get("model", "")).lower()
            _DISCOVERED_REJECTED_PARAMS.setdefault(model, set()).add(param)
        return param

    async def _create_message(self, api_kwargs: Dict[str, Any]) -> Any:
        """Call ``messages.create`` with 400-retry recovery and S4 wrapping.

        On an unexpected sampling-param 400, drops the offending param and
        retries once (:meth:`_recover_rejected_param`); any other Anthropic
        error is translated to a dataknobs exception
        (:meth:`_translate_api_error`); non-Anthropic errors propagate
        unchanged.
        """
        try:
            return await self._client.messages.create(**api_kwargs)
        except Exception as exc:
            dropped = self._recover_rejected_param(exc, api_kwargs)
            if dropped is not None:
                logger.warning(
                    "Anthropic rejected request parameter %r (model=%r); "
                    "dropped it and retrying once. Future requests to this "
                    "model will drop it up front.",
                    dropped,
                    api_kwargs.get("model"),
                )
                try:
                    return await self._client.messages.create(**api_kwargs)
                except Exception as retry_exc:
                    self._raise_translated(retry_exc)
            self._raise_translated(exc)

    async def complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate completion.

        Args:
            messages: Input messages or prompt
            config_overrides: Optional dict to override config fields for this
                request (any field in ``ALLOWED_CONFIG_OVERRIDES``)
            tools: Optional list of Tool objects for function calling
            **kwargs: A config field (``temperature=``, ...) is a per-call
                override; any other must be an argument the SDK's
                ``messages.create`` takes (``metadata``, ``thinking``, ...), or
                it is refused by name (:meth:`_resolve_call`).
        """
        if not self._is_initialized:
            await self.initialize()

        # The call's settings: config-field keywords applied as overrides,
        # every other keyword checked as one Anthropic takes.
        runtime_config, wire_extra = self._resolve_call(config_overrides, kwargs)

        # Convert to Anthropic format
        if isinstance(messages, str):
            msg_list = [LLMMessage(role="user", content=messages)]
        else:
            msg_list = messages

        system_content, anthropic_messages = self.adapter.adapt_messages(
            msg_list,
            system_prompt=self.config.system_prompt,
        )

        # Keep the per-model max_tokens ceiling fresh (TTL-gated, ≤1 poll per
        # TTL per loop) so the clamp in _build_api_kwargs reads a current value.
        await self._live_source.refresh_if_stale()

        # Build API call kwargs (drops params the model family rejects)
        api_kwargs = self._build_api_kwargs(runtime_config, wire_extra)
        api_kwargs["messages"] = anthropic_messages
        if system_content:
            api_kwargs["system"] = system_content

        # Handle tools if provided
        if tools:
            api_kwargs["tools"] = self.adapter.adapt_tools(tools)

        await self._check_route(runtime_config.model)
        # Make API call (400-retry recovery + vendor-error translation)
        response = await self._create_message(api_kwargs)

        return self._analyze_response(self.adapter.adapt_response(response))

    async def stream_complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[LLMStreamResponse]:
        """Generate streaming completion.

        Args:
            messages: Input messages or prompt
            config_overrides: Optional dict to override config fields for this
                request (any field in ``ALLOWED_CONFIG_OVERRIDES``)
            tools: Optional list of Tool objects for function calling.
            **kwargs: A config field (``temperature=``, ...) is a per-call
                override; any other must be an argument the SDK's
                ``messages.create`` takes (``metadata``, ``thinking``, ...), or
                it is refused by name (:meth:`_resolve_call`).
        """
        if not self._is_initialized:
            await self.initialize()

        # The call's settings: config-field keywords applied as overrides,
        # every other keyword checked as one Anthropic takes.
        runtime_config, wire_extra = self._resolve_call(config_overrides, kwargs)

        # Convert to Anthropic format
        if isinstance(messages, str):
            msg_list = [LLMMessage(role="user", content=messages)]
        else:
            msg_list = messages

        system_content, anthropic_messages = self.adapter.adapt_messages(
            msg_list,
            system_prompt=self.config.system_prompt,
        )

        # Keep the per-model max_tokens ceiling fresh (TTL-gated) before the
        # clamp — same choke point as the buffered path.
        await self._live_source.refresh_if_stale()

        # Build stream kwargs (drops params the model family rejects)
        stream_kwargs = self._build_api_kwargs(runtime_config, wire_extra)
        stream_kwargs["messages"] = anthropic_messages
        if system_content:
            stream_kwargs["system"] = system_content

        # Handle tools if provided
        if tools:
            stream_kwargs["tools"] = self.adapter.adapt_tools(tools)

        await self._check_route(runtime_config.model)
        # Stream API call. A rejected-param 400 fails on stream entry, before
        # any chunk is yielded, so the 400-retry safety net can recover it once
        # without risk of double-yielding; any other Anthropic error (on entry
        # or mid-stream) is translated to a dataknobs exception. The retry is
        # gated on ``not yielded`` so a mid-stream failure is never retried.
        yielded = False
        retried = False
        while True:
            try:
                async with self._client.messages.stream(**stream_kwargs) as stream:
                    async for chunk in stream:
                        if chunk.type == "content_block_delta":
                            if hasattr(chunk.delta, "text"):
                                yielded = True
                                yield LLMStreamResponse(delta=chunk.delta.text, is_final=False)
                            elif getattr(chunk.delta, "type", None) == "thinking_delta":
                                yielded = True
                                yield LLMStreamResponse(
                                    delta="", metadata=reasoning_metadata(chunk.delta.thinking)
                                )

                    # The SDK assembles the whole message; the final chunk
                    # reports what complete() would have returned for it.
                    message = await stream.get_final_message()
                    final_chunk = LLMStreamResponse.final_from(
                        self._analyze_response(self.adapter.adapt_response(message))
                    )
                    yielded = True
                    yield final_chunk
                return
            except Exception as exc:
                if not yielded and not retried:
                    dropped = self._recover_rejected_param(exc, stream_kwargs)
                    if dropped is not None:
                        retried = True
                        logger.warning(
                            "Anthropic rejected request parameter %r (model="
                            "%r); dropped it and retrying the stream once.",
                            dropped,
                            stream_kwargs.get("model"),
                        )
                        continue
                self._raise_translated(exc)

    async def embed(
        self, texts: Union[str, List[str]], **kwargs: Any
    ) -> Union[List[float], List[List[float]]]:
        """Anthropic doesn't provide embeddings."""
        raise NotImplementedError("Anthropic doesn't provide embedding models")
