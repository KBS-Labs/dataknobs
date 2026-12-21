# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Base LLM abstraction components.

This module provides the base abstractions for unified LLM operations across
different providers (OpenAI, Anthropic, Ollama, etc.). It defines standard
interfaces for completions, streaming, embeddings, and function calling.

The architecture follows a provider pattern where all LLM providers implement
common interfaces (AsyncLLMProvider or SyncLLMProvider) and use standardized
data structures (LLMMessage, LLMResponse, LLMConfig).

Key Components:
    - LLMProvider: Base provider interface with initialization and lifecycle
    - AsyncLLMProvider: Async provider with complete(), stream_complete(), embed()
    - SyncLLMProvider: Synchronous version for non-async applications
    - LLMMessage: Standard message format for conversations
    - LLMResponse: Standard response with content, usage, and cost tracking
    - LLMConfig: Comprehensive configuration with 20+ parameters
    - LLMAdapter: Format adapters for provider-specific APIs
    - LLMMiddleware: Request/response processing pipeline

Example:
    ```python
    from dataknobs_llm import create_llm_provider
    from dataknobs_llm.llm.base import LLMConfig, LLMMessage

    # Create provider with config
    config = LLMConfig(
        provider="openai",
        model="gpt-4",
        temperature=0.7,
        max_tokens=500
    )

    # Async usage
    async with create_llm_provider(config) as llm:
        # Simple completion
        response = await llm.complete("What is Python?")
        print(response.content)

        # Streaming
        async for chunk in llm.stream_complete("Tell me a story"):
            print(chunk.delta, end="", flush=True)

        # Multi-turn conversation
        messages = [
            LLMMessage(role="system", content="You are helpful"),
            LLMMessage(role="user", content="Hello!"),
        ]
        response = await llm.complete(messages)
    ```

See Also:
    - dataknobs_llm.llm.providers: Provider implementations
    - dataknobs_llm.conversations: Multi-turn conversation management
    - dataknobs_llm.prompts: Prompt rendering and RAG integration
"""

import asyncio
import dataclasses
import inspect
import json
import logging
import math
import types
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any,
    ClassVar,
    Coroutine,
    Dict,
    List,
    Literal,
    NamedTuple,
    NoReturn,
    TYPE_CHECKING,
    TypeVar,
    Union,
    AsyncIterator,
    Iterator,
    Callable,
    Protocol,
    Self,
    get_args,
)

if TYPE_CHECKING:
    from .model_profile import ModelBuild, ModelPricing, ModelThinking
    from .server_info import ServerInfo

from dataknobs_common.clock import utc_now
from dataknobs_common.exceptions import (
    ConcurrencyError,
    OperationError,
    RateLimitError,
    ResourceError,
    ValidationError,
)
from dataknobs_common.loop_shutdown import LoopShutdownHook, at_loop_shutdown
from dataknobs_common.structured_config import StructuredConfig
from dataknobs_llm.exceptions import ContextLengthExceededError, DestinationNotAllowedError
from .destinations import check_allowed_destinations, destination_allowed
from .server_info import LOCAL_HOP
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

# Import prompt builder types - clean one-way dependency (llm depends on prompts)
from dataknobs_llm.prompts import AsyncPromptBuilder, PromptBuilder
from dataknobs_config.config import Config

logger = logging.getLogger(__name__)


def _read_outcome(task: asyncio.Task[Any]) -> None:
    """Read a finished task's exception, which its awaiters have already raised."""
    if not task.cancelled():
        task.exception()


# Item value yielded by a vendor stream, threaded through _iter_translated.
_StreamItem = TypeVar("_StreamItem")


class CompletionMode(Enum):
    """LLM completion modes.

    Defines the operation mode for LLM requests. Different modes use
    different APIs and formatting requirements.

    Attributes:
        CHAT: Chat completion with conversational message history
        TEXT: Raw text completion (legacy models)
        INSTRUCT: Instruction-following mode
        EMBEDDING: Generate vector embeddings for semantic search
        FUNCTION: Function/tool calling mode

    Example:
        ```python
        from dataknobs_llm.llm.base import LLMConfig, CompletionMode

        # Chat mode (default for modern models)
        config = LLMConfig(
            provider="openai",
            model="gpt-4",
            mode=CompletionMode.CHAT
        )

        # Embedding mode for vector search
        embedding_config = LLMConfig(
            provider="openai",
            model="text-embedding-ada-002",
            mode=CompletionMode.EMBEDDING
        )
        ```
    """

    CHAT = "chat"  # Chat completion with message history
    TEXT = "text"  # Text completion
    INSTRUCT = "instruct"  # Instruction following
    EMBEDDING = "embedding"  # Generate embeddings
    FUNCTION = "function"  # Function calling


class ModelCapability(Enum):
    """Model capabilities.

    Enumerates the capabilities that different LLM models support.
    Providers use this to advertise what features are available for
    a specific model.

    Attributes:
        TEXT_GENERATION: Basic text generation
        CHAT: Multi-turn conversational interactions
        EMBEDDINGS: Vector embedding generation
        EMBEDDING_DIMENSIONS: The caller may choose the width of the
            vectors, by setting ``LLMConfig.dimensions`` or passing
            ``dimensions=`` to :meth:`~AsyncLLMProvider.embed`. Narrower
            than EMBEDDINGS and independent of it: every embedding model
            produces vectors, and only some let the caller say how long
            they are. Absent is the common case and the safe default ---
            a stated width is then verified against what came back rather
            than sent to an API that has nowhere to put it.
        FUNCTION_CALLING: Tool/function calling support
        VISION: Image understanding capabilities
        CODE: Code generation and analysis
        JSON_MODE: Structured JSON output
        STREAMING: Incremental response streaming
        THINKING: The model can reason before it answers, and the provider
            returns that text apart from the answer, in
            ``metadata["thinking"]``. Whether it does so unasked, and how a
            caller turns it on or off, is
            :meth:`LLMProvider.get_thinking`'s to say. Reported by Ollama's
            server; a hosted provider does not declare it yet, so its absence
            there means "not stated".

    Example:
        ```python
        from dataknobs_llm import create_llm_provider
        from dataknobs_llm.llm.base import ModelCapability

        # Check model capabilities
        llm = create_llm_provider("openai", model="gpt-4")
        capabilities = llm.get_capabilities()

        if ModelCapability.STREAMING in capabilities:
            # Use streaming
            async for chunk in llm.stream_complete("Hello"):
                print(chunk.delta, end="")

        if ModelCapability.FUNCTION_CALLING in capabilities:
            # Pass Tool objects; the model's requests come back on tool_calls
            response = await llm.complete(messages, tools=[search_tool])
            for call in response.tool_calls or []:
                print(call.name, call.parameters)
        ```
    """

    TEXT_GENERATION = "text_generation"
    CHAT = "chat"
    EMBEDDINGS = "embeddings"
    EMBEDDING_DIMENSIONS = "embedding_dimensions"
    FUNCTION_CALLING = "function_calling"
    VISION = "vision"
    CODE = "code"
    JSON_MODE = "json_mode"
    STREAMING = "streaming"
    THINKING = "thinking"


# String-to-enum mapping for config-driven capability references.
CAPABILITY_NAMES: dict[str, ModelCapability] = {cap.value: cap for cap in ModelCapability}


@dataclass(frozen=True)
class ModelConstraints:
    """Request-shape rules a model family enforces at its API boundary.

    Orthogonal to :class:`ModelCapability`. A *capability* is a feature a
    model supports (vision, function calling); a *constraint* is a rule the
    model family imposes on the **shape of a request** — which parameters it
    rejects, whether it accepts a system message inline, an upper bound on
    ``max_tokens``. The two are separate axes: there is no ``TEMPERATURE``
    capability, and rejection is per-parameter (finer than any capability
    member), so constraints are their own small structure rather than +/- on
    the capability set.

    Like the resolved ``List[ModelCapability]`` (and unlike the stored config
    fields), a ``ModelConstraints`` is a **runtime value**: a provider
    auto-detects it (:meth:`LLMProvider._detect_constraints`) and the base
    overlays any ``LLMConfig.constraints`` override
    (:meth:`LLMProvider._resolve_constraints`). It is never a stored typed
    config field — keeping it a runtime object means a consumer can declare or
    withdraw a constraint in config without a dataknobs release (the answer to
    "the family table goes stale"), and there is no serialization surface to
    round-trip.

    Attributes:
        rejected_params: Generation/sampling parameter names the family
            rejects at the request boundary (e.g. the Claude 5 family rejects
            ``temperature`` with a 400). A provider drops these before the
            call — always drop-and-warn, never silently.
        accepts_inline_system: Whether the family accepts a ``role="system"``
            message at a non-leading position in the message array. Anthropic
            hoists every system message into a top-level ``system`` param, so
            a mid-conversation system message cannot sit inline
            (``False``); providers that pass ``system`` through the message
            array leave this ``True``. Read by the mid-conversation
            system-message policy.
        max_tokens_ceiling: Hard upper bound on ``max_tokens`` for the model,
            or ``None`` when unconstrained. A provider clamps an over-ceiling
            ``max_tokens`` down to this value before the call (clamp-and-warn),
            pre-empting the output-truncation / 400 class at source. Populated
            by :class:`~dataknobs_llm.llm.providers.anthropic.AnthropicProvider`
            from the live Models API (cached, TTL-refreshed) with a bundled
            fallback resource, and always config-overridable; ``None`` (the
            default and any unknown model) leaves ``max_tokens`` untouched.
        max_input_tokens: The model's input/context-window size in tokens, or
            ``None`` when unknown. Unlike ``max_tokens_ceiling`` this is **not**
            clamped by the provider — it is an *informational* datum a consumer
            reads to size an input budget (e.g. proactively compacting a long
            tool-loop history before it overflows the context window). Populated
            by :class:`~dataknobs_llm.llm.providers.anthropic.AnthropicProvider`
            from the live Models API (cached, TTL-refreshed) with a bundled
            fallback resource, and config-overridable; ``None`` for any other
            provider or unknown model.
        param_remaps: Wire-parameter renames the family requires, as a
            ``{canonical_name: wire_name}`` mapping (e.g. the OpenAI reasoning
            families take ``max_completion_tokens`` in place of ``max_tokens``).
            Applied by a provider **after** ``adapt_config`` via
            :meth:`LLMProvider._apply_param_remaps` — a wire-level rename, so it
            sits past the canonical-space request shaping (drop/clamp). Empty by
            default (no rename); populated from the resolved model profile and
            config-overridable.
    """

    rejected_params: frozenset[str] = frozenset()
    accepts_inline_system: bool = True
    max_tokens_ceiling: int | None = None
    max_input_tokens: int | None = None
    param_remaps: Mapping[str, str] = field(default_factory=dict)

    def with_overrides(self, overrides: Dict[str, Any]) -> "ModelConstraints":
        """Return a copy with the given loose-dict overrides overlaid.

        Overlays per field (an absent key leaves the detected value intact),
        so a config can adjust one constraint without redeclaring the rest.
        ``rejected_params`` is *replaced* (the override declares the full set
        the consumer wants rejected — pass ``[]`` to withdraw a stale rule);
        ``accepts_inline_system`` / ``max_tokens_ceiling`` / ``max_input_tokens``
        are coerced/passed through. Mirrors the loose ``LLMConfig.capabilities``
        override shape.

        Args:
            overrides: Loose mapping with any of ``"rejected_params"``
                (iterable of str, or ``None`` → empty), ``"accepts_inline_system"``
                (bool), ``"max_tokens_ceiling"`` (int or ``None``),
                ``"max_input_tokens"`` (int or ``None``), ``"param_remaps"``
                (``{from: to}`` mapping, or ``None`` → empty). Like
                ``rejected_params``, ``param_remaps`` is *replaced* wholesale.

        Returns:
            A new ``ModelConstraints`` (the receiver is never mutated).
        """
        from dataclasses import replace

        changes: Dict[str, Any] = {}
        if "rejected_params" in overrides:
            raw = overrides["rejected_params"]
            changes["rejected_params"] = frozenset(raw) if raw is not None else frozenset()
        if "accepts_inline_system" in overrides:
            changes["accepts_inline_system"] = bool(overrides["accepts_inline_system"])
        if "max_tokens_ceiling" in overrides:
            changes["max_tokens_ceiling"] = overrides["max_tokens_ceiling"]
        if "max_input_tokens" in overrides:
            changes["max_input_tokens"] = overrides["max_input_tokens"]
        if "param_remaps" in overrides:
            raw = overrides["param_remaps"]
            changes["param_remaps"] = {str(k): str(v) for k, v in dict(raw).items()} if raw else {}
        return replace(self, **changes)


def _normalize_tool_call_parameters(tool_name: str, raw: Any) -> Dict[str, Any]:
    """Coerce a raw arguments value into the mapping ``ToolCall`` declares.

    The single implementation behind :meth:`LLMAdapter.tool_call_parameters`
    (a provider parsing a live response) and :meth:`ToolCall.from_dict` (a call
    read back from a conversation store or a capture). Both reach the same
    value type, so both enforce the same invariant; see the adapter method for
    the full account of why.
    """
    if raw is None or raw == "":
        return {}

    decoded = raw
    if isinstance(raw, str):
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValidationError(
                f"Tool call '{tool_name}' carries arguments that are not "
                f"valid JSON, so the call cannot be executed.",
                context={"tool": tool_name, "arguments_type": "str"},
            ) from exc

    if not isinstance(decoded, dict):
        raise ValidationError(
            f"Tool call '{tool_name}' carries arguments that are not a "
            f"JSON object, so the call cannot be executed.",
            context={"tool": tool_name, "arguments_type": type(decoded).__name__},
        )

    params: Dict[str, Any] = decoded
    return params


@dataclass
class ToolCall:
    """Represents a tool call from the LLM.

    Used when the LLM wants to invoke a tool/function during reasoning.

    Attributes:
        name: Name of the tool to call
        parameters: Arguments to pass to the tool
        id: Optional unique identifier for the tool call
    """

    name: str
    parameters: Dict[str, Any]
    id: str | None = None

    def __post_init__(self) -> None:
        """Make the declared mapping true of every instance, however it is built.

        The adapters normalize before they construct, and :meth:`from_dict`
        normalizes on load, but a call a consumer assembles itself reaches
        neither -- and a dataclass field annotation is a hint, not a check. So
        the guarantee held for the doors this package owns and lapsed at the
        one it does not, which is the door a consumer reaches for.

        Enforcing it here is what lets a reader take the annotation at face
        value. It also removes the failure that has no error: a call carrying
        an already-encoded string is JSON-encoded a second time on the way to
        the provider, and the model is handed a string where the tool declares
        an object, with nothing raised anywhere along the path.
        """
        self.parameters = _normalize_tool_call_parameters(self.name, self.parameters)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to canonical dictionary format for storage/interchange.

        Returns:
            Dictionary with ``name``, ``parameters``, and optionally ``id``.
        """
        d: Dict[str, Any] = {"name": self.name, "parameters": self.parameters}
        if self.id is not None:
            d["id"] = self.id
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolCall":
        """Create a ToolCall from a dictionary.

        ``parameters`` is normalized exactly as a provider normalizes a live
        response, so the mapping this type declares is true of every instance
        however it was built. Without that the guarantee held only for calls a
        provider had just parsed: a record written before an adapter enforced
        the shape read back as whatever was stored, and failed at the splat
        site rather than at the load. Repairing on the way in is what makes
        such a record usable rather than merely readable -- the realistic
        stored form is JSON-encoded arguments, which decode.

        Args:
            data: Dictionary with ``name`` (required), ``parameters``, and ``id``.

        Returns:
            ToolCall instance.

        Raises:
            ValidationError: If ``parameters`` is present but is not, and does
                not decode to, a JSON object. A stored call whose arguments
                cannot be read cannot be executed either; a caller that needs
                the record as written already has it, in ``data``.
        """
        name = data["name"]
        return cls(
            name=name,
            parameters=_normalize_tool_call_parameters(name, data.get("parameters")),
            id=data.get("id"),
        )


@dataclass
class LLMMessage:
    """Represents a message in LLM conversation.

    Standard message format used across all providers. Messages are the
    fundamental unit of LLM interactions, containing role-based content
    for multi-turn conversations.

    Attributes:
        role: Message role - 'system', 'user', 'assistant', 'tool', or 'function'
        content: Message content text
        name: Optional name for function/tool messages or multi-user scenarios
        tool_call_id: Provider-assigned ID for pairing tool results with
            invocations (required by OpenAI and Anthropic APIs)
        function_call: Function call data for tool-using models
        tool_calls: Tool calls made by the assistant in this message
        metadata: Additional metadata (timestamps, IDs, etc.)

    Example:
        ```python
        from dataknobs_llm.llm.base import LLMMessage

        # System message
        system_msg = LLMMessage(
            role="system",
            content="You are a helpful coding assistant."
        )

        # User message
        user_msg = LLMMessage(
            role="user",
            content="How do I reverse a list in Python?"
        )

        # Assistant message
        assistant_msg = LLMMessage(
            role="assistant",
            content="Use the reverse() method or [::-1] slicing."
        )

        # Function result message
        function_msg = LLMMessage(
            role="function",
            name="search_docs",
            content='{"result": "Found 3 examples"}'
        )

        # Build conversation
        messages = [system_msg, user_msg, assistant_msg]
        ```
    """

    role: str  # 'system', 'user', 'assistant', 'tool', 'function'
    content: str
    name: str | None = None  # For function/tool messages
    tool_call_id: str | None = None  # Provider-assigned tool call ID for pairing results
    function_call: Dict[str, Any] | None = None  # For function calling
    tool_calls: list[ToolCall] | None = None  # Tool calls from assistant
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to canonical dictionary format for storage/interchange.

        Only includes non-None/non-empty optional fields to keep output clean.

        Returns:
            Dictionary with ``role``, ``content``, and any present optional fields.
        """
        d: Dict[str, Any] = {
            "role": self.role,
            "content": self.content,
        }
        if self.name is not None:
            d["name"] = self.name
        if self.tool_call_id is not None:
            d["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            d["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.function_call is not None:
            d["function_call"] = self.function_call
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LLMMessage":
        """Create an LLMMessage from a dictionary.

        Handles both the new canonical format (with ``tool_calls`` as list of
        dicts) and the legacy format (without ``tool_calls``/``function_call``).

        Args:
            data: Dictionary with ``role`` (required), ``content``, and
                optional ``name``, ``tool_calls``, ``function_call``, ``metadata``.

        Returns:
            LLMMessage instance.
        """
        tool_calls = None
        if data.get("tool_calls"):
            tool_calls = [ToolCall.from_dict(tc) for tc in data["tool_calls"]]
        return cls(
            role=data["role"],
            content=data.get("content", ""),
            name=data.get("name"),
            tool_call_id=data.get("tool_call_id"),
            tool_calls=tool_calls,
            function_call=data.get("function_call"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class LLMResponse:
    """Response from LLM.

    Standard response format returned by all LLM providers. Contains the
    generated content along with metadata about token usage, cost, and
    completion status.

    Attributes:
        content: Generated text content
        model: Model identifier that generated the response
        finish_reason: Why generation stopped, on the canonical vocabulary
            'stop' / 'length' / 'tool_calls' / 'function_call'. Every provider
            reports these tokens: OpenAI and Ollama emit them natively, and the
            Claude-family providers (Anthropic, Bedrock) normalize their raw
            stop reason onto them via ``normalize_claude_stop_reason`` — with
            the raw value preserved on ``metadata['raw_finish_reason']``.
        truncated: ``True`` when the provider cut generation off at the token
            budget (Anthropic ``stop_reason == "max_tokens"``, OpenAI/Ollama
            ``finish_reason``/``done_reason == "length"``, Bedrock
            ``stopReason == "max_tokens"``). A truncated response is
            **incomplete** — most dangerously, a truncated ``tool_calls`` turn
            carries partial/invalid arguments that look well-formed. Providers
            set this consistently so a consumer can honor it without knowing
            each provider's stop-reason vocabulary.
        usage: Token usage stats (prompt_tokens, completion_tokens, total_tokens)
        metadata: Provider-specific metadata. A reasoning model's reasoning is
            at ``metadata["thinking"]``, as text, on every provider that
            receives it (:func:`reasoning_metadata`); ``content`` is the
            answer alone.
        created_at: Response timestamp
        cost_usd: Estimated cost in USD for this request
        cumulative_cost_usd: Running total cost for conversation

    Example:
        ```python
        from dataknobs_llm import create_llm_provider

        llm = create_llm_provider("openai", model="gpt-4")
        response = await llm.complete("What is Python?")

        # Access response data
        print(response.content)
        # => "Python is a high-level programming language..."

        # Check token usage
        print(f"Tokens used: {response.usage['total_tokens']}")
        # => Tokens used: 87

        # Monitor costs
        if response.cost_usd:
            print(f"Cost: ${response.cost_usd:.4f}")
            print(f"Total: ${response.cumulative_cost_usd:.4f}")

        # Check completion status
        if response.finish_reason == "length":
            print("Response truncated due to max_tokens limit")
        ```

    See Also:
        LLMMessage: Request message format
        LLMStreamResponse: Streaming response format
    """

    content: str
    model: str
    finish_reason: str | None = None  # 'stop', 'length', 'function_call', 'tool_calls'
    truncated: bool = False  # provider cut generation off at the token budget
    usage: Dict[str, int] | None = None  # tokens used
    tool_calls: list["ToolCall"] | None = None  # Tool calls the model requested
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)

    # Cost tracking (optional enhancement for DynaBot)
    cost_usd: float | None = None  # Estimated cost in USD
    cumulative_cost_usd: float | None = None  # Running total for conversation


def reasoning_metadata(text: str, *, redacted: bool = False) -> Dict[str, Any]:
    """What a response keeps of a model's reasoning, as ``metadata`` entries.

    The one spelling every provider writes, on a whole response and on each
    streamed piece, so a caller reads reasoning one way whichever vendor sent
    it.

    Args:
        text: The reasoning received: all of it, or one streamed piece.
        redacted: Whether any of it arrived encrypted. An encrypted block is
            for the vendor to read back, not for the caller, so it is reported
            and its content is not kept.

    Returns:
        ``"thinking"`` with the text as received, when there is any, and
        ``"thinking_redacted": True`` when some was encrypted. Empty when the
        model sent no reasoning.
    """
    kept: Dict[str, Any] = {}
    if text:
        kept["thinking"] = text
    if redacted:
        kept["thinking_redacted"] = True
    return kept


@dataclass
class LLMStreamResponse:
    r"""Streaming response from LLM.

    Represents a single chunk in a streaming LLM response. Streaming
    allows displaying generated text incrementally as it's produced,
    providing better user experience for long responses.

    Attributes:
        delta: Incremental content for this chunk (not cumulative)
        is_final: True if this is the last chunk in the stream
        finish_reason: Why generation stopped (only set on final chunk)
        truncated: ``True`` on the final chunk when the provider cut generation
            off at the token budget (see :class:`LLMResponse.truncated`). Only
            set on the final chunk.
        usage: Token usage stats (only set on final chunk)
        tool_calls: Tool calls requested by the model (only set on final chunk)
        model: Model identifier (only set on final chunk)
        cost_usd: Estimated USD cost for the request (only set on final chunk,
            when the provider sources per-model pricing). ``None`` otherwise —
            the streaming path previously carried no cost at all, so populating
            it is a strict, additive improvement (parity with
            :attr:`LLMResponse.cost_usd` on the buffered path).
        metadata: Additional chunk metadata. While a model reasons, each chunk
            carries a piece of it at ``metadata["thinking"]`` and an empty
            ``delta``; the final chunk's ``metadata`` is the whole response's,
            with the reasoning joined.

    Example:
        ```python
        from dataknobs_llm import create_llm_provider

        llm = create_llm_provider("openai", model="gpt-4")

        # Stream and display in real-time
        async for chunk in llm.stream_complete("Write a poem"):
            print(chunk.delta, end="", flush=True)

            if chunk.is_final:
                print(f"\n\nFinished: {chunk.finish_reason}")
                print(f"Tokens: {chunk.usage['total_tokens']}")

        # Accumulate full response
        full_text = ""
        chunks_received = 0

        async for chunk in llm.stream_complete("Explain Python"):
            full_text += chunk.delta
            chunks_received += 1

            # Optional: show progress
            if chunks_received % 10 == 0:
                print(f"Received {chunks_received} chunks...")

        print(f"\nComplete response ({len(full_text)} chars)")
        print(full_text)
        ```

    See Also:
        LLMResponse: Non-streaming response format
        AsyncLLMProvider.stream_complete: Streaming method
    """

    delta: str  # Incremental content
    is_final: bool = False
    finish_reason: str | None = None
    truncated: bool = False  # provider cut generation off at the token budget
    usage: Dict[str, int] | None = None
    tool_calls: list["ToolCall"] | None = None  # Only set on final chunk
    model: str | None = None  # Only set on final chunk
    cost_usd: float | None = None  # Estimated USD cost (only set on final chunk)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def final_from(cls, response: LLMResponse, *, delta: str = "") -> "LLMStreamResponse":
        """The final chunk of a stream whose whole answer is *response*.

        Every provider builds its final chunk here, from an
        :class:`LLMResponse` it parsed or assembled, so a stream reports what
        the same call buffered returns: the model that answered, usage, finish
        reason, truncation, tool calls, cost and ``metadata``. A field a
        provider adds to its response reaches its stream with nothing else to
        change.

        ``content`` is not copied: the stream delivered it in deltas. Pass the
        last of it as *delta* when it arrives with the end of the answer.
        ``metadata`` is a copy, so adding a key to the chunk leaves the
        response as it was.

        Args:
            response: The whole answer the stream delivered.
            delta: Content carried by the final chunk itself.

        Returns:
            A chunk with ``is_final=True``.
        """
        return cls(
            delta=delta,
            is_final=True,
            finish_reason=response.finish_reason,
            truncated=response.truncated,
            usage=response.usage,
            tool_calls=response.tool_calls,
            model=response.model,
            cost_usd=response.cost_usd,
            metadata=dict(response.metadata),
        )


#: What an embedding call does with a text longer than the model's window.
#: ``"refuse"`` raises :class:`~dataknobs_llm.exceptions.ContextLengthExceededError`;
#: ``"truncate"`` embeds the opening window and reports the cut. See
#: :attr:`LLMConfig.embedding_overflow`.
EmbeddingOverflow = Literal["refuse", "truncate"]

#: The values :data:`EmbeddingOverflow` admits, in the order they are listed.
EMBEDDING_OVERFLOW_POLICIES: tuple[str, ...] = get_args(EmbeddingOverflow)

#: What a chat request does with a prompt longer than the window.
#: ``"refuse"`` raises :class:`~dataknobs_llm.exceptions.ContextLengthExceededError`;
#: ``"truncate"`` lets the provider cut the prompt and report the cut. A separate
#: alias from :data:`EmbeddingOverflow`, so neither setting reads as the other.
#: See :attr:`LLMConfig.prompt_overflow`.
PromptOverflow = Literal["refuse", "truncate"]

#: The values :data:`PromptOverflow` admits, in the order they are listed.
PROMPT_OVERFLOW_POLICIES: tuple[str, ...] = get_args(PromptOverflow)


#: The values :attr:`LLMConfig.response_format` admits: plain text, or JSON
#: with no shape. A JSON shape is :attr:`LLMConfig.response_schema`.
ResponseFormat = Literal["text", "json"]

#: The values :data:`ResponseFormat` admits, in the order they are listed.
RESPONSE_FORMATS: tuple[str, ...] = get_args(ResponseFormat)


def positive_whole_option(options: Mapping[str, Any], key: str, unit: str) -> int | None:
    """Read a window size from a provider's ``options``: a positive whole number.

    ``None`` when *key* is not set. The value is taken as an ``int`` or as a
    string of digits, since config substitution yields strings. Read where
    the provider is configured, so a bad value fails there rather than on the
    first request that consults it.

    Args:
        options: The provider's ``LLMConfig.options``.
        key: The option to read, such as ``"num_ctx"``.
        unit: What the number counts, for the error (``"tokens"``, ``"words"``).

    Raises:
        ValidationError: The value is set but is not a positive whole number
            (``0``, a negative, a ``bool``, a fraction, any other string).
    """
    value = options.get(key)
    if value is None:
        return None
    number: int | None = None
    if isinstance(value, int) and not isinstance(value, bool):
        number = value
    elif isinstance(value, str) and value.strip().isdecimal():
        number = int(value.strip())
    if number is None or number <= 0:
        raise ValidationError(
            f"options[{key!r}] must be a positive whole number of {unit}; got "
            f"{type(value).__name__} {repr(value)[:20]}"
        )
    return number


#: How many cut positions one truncation warning lists. Every cut is counted;
#: past this many the rest are summarised as "and N more", so an ingest batch
#: of thousands of long texts still logs one readable line.
EMBEDDING_TRUNCATION_POSITIONS_SHOWN = 10


def _check_response_schema(schema: object) -> None:
    """Refuse a :attr:`LLMConfig.response_schema` no provider could send.

    A JSON Schema is a mapping, and a provider sends it as JSON, so anything
    else would reach the vendor as a 400 (OpenAI) or be read as a different
    request (Ollama reads the string ``"json"`` as JSON mode). Only the shape
    is checked here; whether the schema is one a vendor's strict mode accepts
    is the vendor's to say.

    Raises:
        ValidationError: *schema* is not a non-empty mapping, or does not
            serialize as JSON.
    """
    if isinstance(schema, type) and callable(getattr(schema, "model_json_schema", None)):
        raise ValidationError(
            f"response_schema must be a JSON Schema mapping; got the class "
            f"{schema.__name__}. Pass {schema.__name__}.model_json_schema()."
        )
    if isinstance(schema, str):
        raise ValidationError(
            f"response_schema must be a JSON Schema mapping; got the string "
            f"{schema!r}. For JSON without a shape, set response_format='json'."
        )
    if not isinstance(schema, Mapping):
        raise ValidationError(
            f"response_schema must be a JSON Schema mapping; got {type(schema).__name__}"
        )
    if not schema:
        raise ValidationError(
            "response_schema must not be empty; omit it for an unconstrained reply"
        )
    try:
        json.dumps(schema)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"response_schema must serialize as JSON: {exc}") from exc


@dataclass(frozen=True)
class LLMConfig(StructuredConfig):
    """Configuration for LLM operations.

    Comprehensive configuration for LLM providers with 20+ parameters
    controlling generation, rate limiting, function calling, and more.
    Works seamlessly with both direct instantiation and dataknobs Config objects.

    This class supports:
    - All major LLM providers (OpenAI, Anthropic, Ollama, HuggingFace)
    - Generation parameters (temperature, max_tokens, top_p, etc.)
    - Embedding configuration (dimensions)
    - Function/tool calling configuration
    - Streaming with callbacks
    - Rate limiting and retry logic
    - Provider-specific options via options dict

    Note:
        Generation parameters (``temperature``, ``top_p``, ``max_tokens``,
        etc.) default to ``None``, meaning "not set — let the provider API
        apply its own default."  Only explicitly supplied values are sent
        to the provider (see :meth:`generation_params`).

    Example:
        ```python
        from dataknobs_llm.llm.base import LLMConfig, CompletionMode

        # Basic configuration — temperature is explicitly set here;
        # omitting it would let the provider use its own default.
        config = LLMConfig(
            provider="openai",
            model="gpt-4",
            api_key="sk-...",
            temperature=0.7,
            max_tokens=500
        )

        # Creative writing config
        creative_config = LLMConfig(
            provider="anthropic",
            model="claude-3-sonnet",
            temperature=1.2,
            top_p=0.95,
            max_tokens=2000
        )

        # Deterministic config for testing
        test_config = LLMConfig(
            provider="openai",
            model="gpt-4",
            temperature=0.0,
            seed=42,  # Reproducible outputs
            max_tokens=100
        )

        # Function calling config
        function_config = LLMConfig(
            provider="openai",
            model="gpt-4",
            functions=[{
                "name": "search_docs",
                "description": "Search documentation",
                "parameters": {"type": "object", "properties": {...}}
            }],
            function_call="auto"
        )

        # Streaming with callback
        def on_chunk(chunk):
            print(chunk.delta, end="")

        streaming_config = LLMConfig(
            provider="openai",
            model="gpt-4",
            stream=True,
            stream_callback=on_chunk
        )

        # From dictionary (Config compatibility)
        config_dict = {
            "provider": "ollama",
            "model": "llama2",
            "type": "llm",  # Selects the config, so it is not refused
            "temperature": 0.8
        }
        config = LLMConfig.from_dict(config_dict)

        # Clone with overrides
        new_config = config.clone(temperature=1.0, max_tokens=1000)
        ```

    See Also:
        normalize_llm_config: Convert various formats to LLMConfig
        CompletionMode: Available completion modes
    """

    # ``api_key`` is the only credential field. Naming it here makes the
    # ``StructuredConfig`` redacting repr mask it as ``'***'`` so the key
    # never reaches logs via ``repr(config)`` or an f-string. ``api_base`` /
    # ``user_id`` are not secrets and are shown verbatim.
    #
    # Note: scalar redaction is by field *name*, not by parsing the value, so a
    # credential embedded in an ``api_base`` URL (``https://user:token@host``)
    # would NOT be masked — and ``register_sensitive_interior_key`` cannot help,
    # as it masks interior *dict keys*, not substrings of a scalar string. Put
    # the secret in ``api_key``; do not embed credentials in ``api_base``.
    _SENSITIVE_FIELDS: ClassVar[frozenset[str]] = frozenset({"api_key"})

    # A key no field reads is refused. Every setting here has a default that
    # works, so a dropped one builds a provider that does something else: a
    # misspelt ``allowed_destinations`` is no limit, and an unread endpoint
    # sends every request to the default server.
    _UNKNOWN_KEYS: ClassVar[Literal["ignore", "raise"]] = "raise"

    # ``base_url`` is what the OpenAI and Anthropic SDKs call it, ``endpoint``
    # what this package's FSM resources do.
    _KEY_HINTS: ClassVar[Mapping[str, str]] = types.MappingProxyType(
        {"base_url": "api_base", "endpoint": "api_base"}
    )

    provider: str  # 'openai', 'anthropic', 'ollama', etc.
    model: str  # Model name/identifier
    api_key: str | None = None
    api_base: str | None = None  # Custom API endpoint

    # The hosts this provider may send text to; ``None`` is no limit. Each entry
    # is "local" (this machine), a host name or address, "*.example.com", or an
    # IP range (``destinations.check_allowed_destinations``). Every host on a
    # request's route (``LLMProvider.get_route``) must be covered, and a route
    # that is not known is refused: ``DestinationNotAllowedError``, before
    # anything is sent. Not a per-call override, so a call cannot widen it.
    allowed_destinations: List[str] | None = None

    # Generation parameters — None means "not set, use provider default"
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    stop_sequences: List[str] | None = None

    # Mode settings
    mode: CompletionMode = CompletionMode.CHAT
    system_prompt: str | None = None
    response_format: str | None = None  # one of RESPONSE_FORMATS: 'text' or 'json'
    # A JSON Schema the reply must satisfy. Implies JSON, and is the narrower
    # request where both are set. Honoured or refused by name, never ignored:
    # a provider that can constrain its output to a schema sends it (Ollama as
    # ``format``, OpenAI as a ``json_schema`` response format, Anthropic as
    # ``output_config.format``); one that cannot raises ``ValidationError``
    # before any request (``LLMProvider.supports_response_schema``).
    response_schema: Dict[str, Any] | None = None
    # Whether a provider that can choose is told to enforce the schema rather
    # than follow it as guidance. OpenAI treats a schema as guidance unless it
    # is sent ``strict``, and strict mode accepts only a schema whose every
    # object sets ``additionalProperties: false`` and lists every property in
    # ``required``. Set ``False`` to send a schema strict mode rejects, and
    # check what comes back. Ollama and Anthropic have no such choice: Ollama
    # always constrains, and Anthropic always enforces (and requires every
    # object to set ``additionalProperties: false``, though not every property
    # to be ``required``).
    response_schema_strict: bool = True

    # Function calling
    functions: List[Dict[str, Any]] | None = None
    function_call: Union[str, Dict[str, str]] | None = None  # 'auto', 'none', or specific function

    # Streaming
    stream: bool = False
    stream_callback: Callable[[LLMStreamResponse], None] | None = None

    # Rate limiting
    rate_limit: int | None = None  # Requests per minute
    retry_count: int = 3
    retry_delay: float = 1.0
    timeout: float = 60.0

    # Advanced settings
    seed: int | None = None  # For reproducibility
    logit_bias: Dict[str, float] | None = None
    user_id: str | None = None

    # Provider-specific options
    options: Dict[str, Any] = field(default_factory=dict)

    # Embedding-specific settings
    dimensions: int | None = None  # Vector dimensions for embedding models

    # What ``embed`` does with a text longer than the model's window.
    # ``"refuse"`` (the default) raises ``ContextLengthExceededError``;
    # ``"truncate"`` embeds the opening window and logs which texts were cut.
    # A provider whose API cannot truncate refuses ``"truncate"`` by name
    # rather than ignoring it (``LLMProvider.embedding_overflow_policy``). Named for
    # embeddings so it cannot be read as a policy for chat, which it is not.
    embedding_overflow: EmbeddingOverflow = "refuse"

    # What a chat request (``complete`` / ``stream_complete``) does with a
    # prompt longer than the window. ``"refuse"`` (the default) raises
    # ``ContextLengthExceededError``; ``"truncate"`` lets the provider cut the
    # prompt, logs one warning and sets ``metadata["prompt_truncated"]`` on the
    # response. A provider whose API cannot be told to cut refuses
    # ``"truncate"`` by name (``LLMProvider.prompt_overflow_policy``).
    prompt_overflow: PromptOverflow = "refuse"

    # Capability overrides — when set, these override the provider's
    # auto-detected capabilities.  Accepts string values matching
    # ModelCapability enum names (e.g. "json_mode", "function_calling").
    capabilities: List[str] | None = None

    # Model-constraint overrides — when set, overlaid onto the provider's
    # auto-detected ModelConstraints (request-shape rules the model family
    # enforces).  Loose dict shape mirroring ``capabilities``: resolved to a
    # typed ModelConstraints at runtime, never stored typed.  Keys:
    # "rejected_params" (list[str]), "accepts_inline_system" (bool),
    # "max_tokens_ceiling" (int | None).  Lets a consumer declare/withdraw a
    # constraint without a dataknobs release (e.g. a future model family
    # gaining or dropping a rejected param).
    constraints: Dict[str, Any] | None = None

    # Model-profile overrides — the highest-precedence layer of the unified
    # model-metadata substrate (see ``dataknobs_llm.llm.model_profile``). When
    # set, wins per facet over the provider's live / bundled-resource / heuristic
    # sources.  Loose mapping resolved to a ModelProfile partial at runtime, never
    # stored typed.  Either a flat mapping keyed by facet name (applies to the
    # configured model) or a ``{model_id: {facets}}`` per-model mapping.  Facet
    # keys: "capabilities" (list[str]), "rejected_params" (list[str]),
    # "context_window" / "max_output_tokens" (int), "pricing" (mapping),
    # "param_remaps" (mapping), "available" (bool), "aliases" (list[str]).  Lets a
    # consumer supply or correct any model fact without a dataknobs release.
    model_profile_overrides: Dict[str, Any] | None = None

    # ``from_dict`` / ``to_dict`` are inherited from ``StructuredConfig``:
    #  - ``from_dict`` refuses a key no field reads (``_UNKNOWN_KEYS``
    #    above), lets a dataknobs ``Config``'s ``type`` / ``name`` /
    #    ``factory`` pass, and coerces the ``mode`` enum from its string value.
    #  - ``to_dict`` is the symmetric in-process projection (keeps ``Enum``
    #    members and round-trips). ``to_json_dict`` renders enums as their
    #    ``.value`` for a JSON-safe dict. Neither is redacted (display-only
    #    redaction lives in the repr), so a round-trip preserves ``api_key``.
    # ``clone`` and ``generation_params`` below are LLM-specific and retained.

    def __post_init__(self) -> None:
        """Refuse a setting here that no provider could act on.

        An overflow policy, a ``response_format``, a ``response_schema`` or
        ``allowed_destinations``.

        Checked here, when the config is built, so a typo fails where it was
        written rather than as a provider refusing an unknown policy on its
        first ``embed``, or a vendor answering a malformed schema with a 400
        on the first call. ``from_dict``, :meth:`clone` and a per-call
        ``config_overrides`` all construct, so all are covered.

        Raises:
            ValidationError: *embedding_overflow* is not one of
                :data:`EMBEDDING_OVERFLOW_POLICIES`, *prompt_overflow* is not
                one of :data:`PROMPT_OVERFLOW_POLICIES`, *response_format* is
                not one of :data:`RESPONSE_FORMATS`, *response_schema* is
                not a non-empty mapping that serializes as JSON, or
                *allowed_destinations* is empty or holds an entry that is not
                in a form it takes.
        """
        if self.allowed_destinations is not None:
            check_allowed_destinations(self.allowed_destinations)
        if self.embedding_overflow not in EMBEDDING_OVERFLOW_POLICIES:
            raise ValidationError(
                f"embedding_overflow must be one of "
                f"{', '.join(repr(p) for p in EMBEDDING_OVERFLOW_POLICIES)}; "
                f"got {self.embedding_overflow!r}"
            )
        if self.prompt_overflow not in PROMPT_OVERFLOW_POLICIES:
            raise ValidationError(
                f"prompt_overflow must be one of "
                f"{', '.join(repr(p) for p in PROMPT_OVERFLOW_POLICIES)}; "
                f"got {self.prompt_overflow!r}"
            )
        if self.response_format is not None and self.response_format not in RESPONSE_FORMATS:
            raise ValidationError(
                f"response_format must be one of "
                f"{', '.join(repr(f) for f in RESPONSE_FORMATS)}; got "
                f"{self.response_format!r}. For a JSON shape, set response_schema."
            )
        if self.response_schema is not None:
            _check_response_schema(self.response_schema)

    def clone(self, **overrides: Any) -> "LLMConfig":
        """Create a copy of this config with optional overrides.

        This method is useful for creating runtime configuration variations
        without mutating the original config. All dataclass fields can be
        overridden via keyword arguments.

        Args:
            **overrides: Field values to override in the cloned config

        Returns:
            New LLMConfig instance with overrides applied

        Example:
            >>> base_config = LLMConfig(provider="openai", model="gpt-4", temperature=0.7)
            >>> creative_config = base_config.clone(temperature=1.2, max_tokens=500)
        """
        from dataclasses import replace

        return replace(self, **overrides)

    def generation_params(self) -> Dict[str, Any]:
        """Return only explicitly-set generation parameters.

        Providers use this to build API requests without sending
        unnecessary defaults. Parameters left as None are omitted,
        letting each provider API apply its own default.

        Returns:
            Dictionary of generation parameter names to their values.
            Only includes parameters that were explicitly set (non-None).
        """
        params: Dict[str, Any] = {}
        if self.temperature is not None:
            params["temperature"] = self.temperature
        if self.top_p is not None:
            params["top_p"] = self.top_p
        if self.max_tokens is not None:
            params["max_tokens"] = self.max_tokens
        if self.frequency_penalty is not None:
            params["frequency_penalty"] = self.frequency_penalty
        if self.presence_penalty is not None:
            params["presence_penalty"] = self.presence_penalty
        if self.stop_sequences is not None:
            params["stop_sequences"] = self.stop_sequences
        if self.seed is not None:
            params["seed"] = self.seed
        return params


#: Maps the Claude-family provider-native stop-reason vocabulary onto the
#: canonical :attr:`LLMResponse.finish_reason` tokens (``'stop'`` / ``'length'``
#: / ``'tool_calls'``) the docstring advertises. The native Anthropic Messages
#: API and Bedrock Converse share this vocabulary **verbatim** (Bedrock runs
#: Claude), so both providers normalize through this one table and
#: ``finish_reason`` reads identically regardless of which endpoint served the
#: model. The raw value is preserved on ``metadata['raw_finish_reason']``. An
#: unmapped value passes through unchanged.
CLAUDE_STOP_REASON_NORMALIZATION: Dict[str, str] = {
    "max_tokens": "length",
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
}

#: Claude-family stop-reason tokens that mean generation was cut off at the
#: token budget (the response is incomplete — see :attr:`LLMResponse.truncated`).
CLAUDE_TRUNCATION_STOP_REASONS: frozenset[str] = frozenset({"max_tokens"})

#: Case-insensitive substrings identifying a context-window overflow across
#: vendor phrasings. Conservative — only unambiguous overflow wording, so an
#: unrelated 400 (rejected param, malformed request) stays a plain
#: ``ValidationError``. Every provider folds the vendor error *body* into the
#: dispatched message — the SDK providers via ``str(exc)`` and the aiohttp
#: providers (Ollama, HuggingFace) via ``raise_for_status_with_body`` (which
#: preserves the body aiohttp's own ``raise_for_status`` would drop) — so a
#: marker here fires for every provider without per-provider translator
#: changes. *Which statuses* are read for a marker is per provider, not
#: uniform: see :attr:`LLMProvider._context_length_statuses`.
_CONTEXT_LENGTH_MARKERS: frozenset[str] = frozenset(
    {
        "context_length_exceeded",  # OpenAI machine code + message fragment
        "maximum context length",  # OpenAI message
        "prompt is too long",  # Anthropic message
        "input is too long",  # Bedrock message
        "too many input tokens",  # Bedrock variant
        "context window",  # generic
        "exceeds the context length",  # Ollama, /api/embed
        "exceeds the available context size",  # Ollama /api/chat (llama.cpp wording)
    }
)


def normalize_claude_stop_reason(
    raw_stop_reason: str | None,
) -> tuple[str | None, bool, Dict[str, Any]]:
    """Normalize a Claude-family stop reason (Anthropic / Bedrock Converse).

    Anthropic and Bedrock (Claude-on-Bedrock) emit the identical stop-reason
    vocabulary, so both route through this single helper to normalize
    ``finish_reason`` onto the canonical tokens and detect token-budget
    truncation — keeping the two providers from drifting.

    Args:
        raw_stop_reason: The provider-native stop reason (Anthropic
            ``stop_reason`` / Bedrock ``stopReason``), or ``None``.

    Returns:
        ``(finish_reason, truncated, metadata)`` where ``finish_reason`` is the
        normalized canonical token (raw value passes through when unmapped),
        ``truncated`` is ``True`` for a token-budget cut-off, and ``metadata``
        carries ``raw_finish_reason`` **only** when normalization changed the
        value (so a caller needing the exact provider token can still read it).
    """
    if raw_stop_reason is None:
        return None, False, {}
    finish_reason = CLAUDE_STOP_REASON_NORMALIZATION.get(raw_stop_reason, raw_stop_reason)
    metadata: Dict[str, Any] = {}
    if raw_stop_reason != finish_reason:
        metadata["raw_finish_reason"] = raw_stop_reason
    truncated = raw_stop_reason in CLAUDE_TRUNCATION_STOP_REASONS
    return finish_reason, truncated, metadata


def normalize_llm_config(config: Union["LLMConfig", Config, Dict[str, Any]]) -> "LLMConfig":
    """Normalize various config formats to LLMConfig.

    This helper function accepts LLMConfig instances, dataknobs Config objects,
    or plain dictionaries and returns a standardized LLMConfig instance.

    Args:
        config: Configuration as LLMConfig, Config object, or dictionary

    Returns:
        LLMConfig instance

    Raises:
        ConfigFieldError: If the mapping lacks ``provider`` or ``model``, or
            carries a key ``LLMConfig`` does not read
        TypeError: If config type is not supported
    """
    # Already an LLMConfig instance
    if isinstance(config, LLMConfig):
        return config

    # Dictionary (possibly from Config.get())
    if isinstance(config, dict):
        return LLMConfig.from_dict(config)

    # dataknobs Config object - try to get the config dict
    # We check for the get method to identify Config objects
    if hasattr(config, "get") and hasattr(config, "get_types"):
        # It's a Config object, extract the llm configuration
        # Try to get first llm config, or fall back to first available type
        try:
            config_dict = config.get("llm", 0)
        except Exception as e:
            # If no 'llm' type, try to get first available config of any type
            types = config.get_types()
            if types:
                config_dict = config.get(types[0], 0)
            else:
                raise ValueError("Config object has no configurations") from e

        return LLMConfig.from_dict(config_dict)

    raise TypeError(
        f"Unsupported config type: {type(config).__name__}. Expected LLMConfig, Config, or dict."
    )


class _ShapedRequest(NamedTuple):
    """The output of :meth:`LLMProvider._shape_request_params`.

    Three pieces a provider's build method needs to finish a request, with
    constraints resolved exactly once:

    - ``config``: the runtime config after the canonical-space drop/clamp —
      feed this to ``adapt_config``.
    - ``wire_extra``: the per-call keywords that are not config fields, each one
      this provider can send — place these on the wire (each provider chooses
      where).
    - ``constraints``: the resolved constraints, threaded back so the caller's
      ``_apply_param_remaps`` reuses them (no second resolver build).
    """

    config: LLMConfig
    wire_extra: Dict[str, Any]
    constraints: ModelConstraints


class _ResolvedCall(NamedTuple):
    """The output of :meth:`ConfigOverrideMixin._resolve_call`.

    - ``config``: the runtime config, with ``config_overrides`` and every
      config-field keyword applied as one set of overrides.
    - ``wire_extra``: every other keyword, each one this provider can send;
      the builder places them (:meth:`LLMProvider._shape_request_params`).
    """

    config: LLMConfig
    wire_extra: Dict[str, Any]


def sdk_parameters(*methods: Callable[..., Any]) -> frozenset[str]:
    """The named parameters every one of *methods* takes, read from their signatures.

    For a provider whose vendor SDK has a closed signature (no ``**kwargs``):
    what the SDK takes is the vendor's published schema, so a provider's
    :meth:`LLMProvider._placeable_wire_kwargs` is read from it rather than
    listed by hand. ``self`` and variadic parameters are not counted.
    """
    sets = [
        {
            name
            for name, parameter in inspect.signature(method).parameters.items()
            if name != "self"
            and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
        }
        for method in methods
    ]
    return frozenset(set.intersection(*sets)) if sets else frozenset()


#: The :class:`LLMConfig` fields that ask a provider for something in the
#: request, and that a provider may have no way to send. Each provider declares
#: the ones it sends (:attr:`LLMProvider.sent_config_fields`); one given per call
#: that it does not send is refused, and one configured is warned about once.
#: ``response_format`` is not among them: a provider without a JSON mode treats
#: it as a request it may not honour, and callers rely on that.
GENERATION_FIELDS: frozenset[str] = frozenset(
    {
        "temperature",
        "max_tokens",
        "top_p",
        "stop_sequences",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "functions",
        "function_call",
        "user_id",
    }
)


def check_caller_payload(name: str, given: Any, built: Iterable[str]) -> Dict[str, Any]:
    """Check a caller's raw vendor payload, such as an ``extra_body``, and copy it.

    A vendor's escape hatch (OpenAI's and Anthropic's ``extra_body``,
    Bedrock's ``additionalModelRequestFields``) adds request fields the
    provider does not build. One the provider does build would replace the
    value its config and the model family's constraints shaped, so it is
    refused by name.

    Args:
        name: The keyword the payload was given as, for the message.
        given: The payload, or ``None`` for none.
        built: The fields the provider builds, or takes as arguments.

    Returns:
        A copy of *given*, or ``{}`` for ``None``.

    Raises:
        ValidationError: *given* is not a mapping, or names a field in *built*.
    """
    if given is None:
        return {}
    if not isinstance(given, Mapping):
        raise ValidationError(
            f"{name} must be a mapping of request fields; got {type(given).__name__}"
        )
    built = frozenset(built)
    clashes = sorted(key for key in given if key in built)
    if clashes:
        raise ValidationError(
            f"{name} cannot carry {', '.join(clashes)}: the provider builds it, or the "
            f"SDK takes it as an argument. Set the config field (config_overrides, or "
            f"a keyword to complete) or pass the argument as a keyword."
        )
    return dict(given)


#: A vendor's name for a setting :class:`LLMConfig` holds under another name.
#: A provider builds that setting from the config field, so a keyword spelled
#: the vendor's way is refused; the refusal names the field to use instead.
_CONFIG_FIELD_FOR_VENDOR_NAME: Mapping[str, str] = {
    "stop": "stop_sequences",
    "num_predict": "max_tokens",
    "max_new_tokens": "max_tokens",
    "max_completion_tokens": "max_tokens",
    "maxTokens": "max_tokens",
    "topP": "top_p",
    "stopSequences": "stop_sequences",
    "system": "system_prompt",
    "user": "user_id",
}

#: How to get, for one call, the effect of a config field that cannot be
#: changed per call.
_PER_CALL_INSTEAD: Mapping[str, str] = {
    "system_prompt": "for one call, send a message with role 'system'",
}


def _config_field_note(field_name: str) -> str:
    """Name *field_name* as a config field set at construction, and the per-call route."""
    instead = _PER_CALL_INSTEAD.get(field_name)
    note = f"{field_name!r} is a config field, set when the provider is built"
    return f"{note}; {instead}" if instead else note


def _vendor_name_note(key: str, field_name: str, overridable: Iterable[str]) -> str:
    """Name the config field a vendor spelling *key* stands for, and how to set it."""
    note = f"{key!r} is the config field {field_name!r}"
    if field_name in overridable:
        return note
    instead = _PER_CALL_INSTEAD.get(field_name)
    note = f"{note}, set when the provider is built"
    return f"{note}; {instead}" if instead else note


def _is_config_field_kwarg(key: str, value: Any, fields: Iterable[str]) -> bool:
    """Whether a per-call keyword names a config field, and so is an override.

    ``response_format`` is decided by type: a string (or ``None``) is the
    config field, and any other value, such as OpenAI's
    ``{"type": "json_object"}``, is the vendor's own parameter.
    """
    if key not in fields:
        return False
    if key == "response_format":
        return value is None or isinstance(value, str)
    return True


#: The methods that send a caller's text, and the one that makes the client they
#: send it with: what a provider's ``enforces_allowed_destinations`` speaks for.
_SENDING_METHODS: frozenset[str] = frozenset({"initialize", "complete", "stream_complete", "embed"})


class LLMProvider(ABC):
    """Base LLM provider interface."""

    #: The :attr:`LLMConfig.options` keys this provider reads. The base reads
    #: none; each provider declares its own, and a test holds every read in a
    #: provider module to its declaration. A provider that refuses an
    #: ``options`` key it does not know tolerates any key another registered
    #: provider declares (``dataknobs_llm.llm.providers.option_key_readers``),
    #: so a consumer's own provider takes part by declaring its keys here.
    option_keys: ClassVar[frozenset[str]] = frozenset()

    #: Declared by :class:`ConfigOverrideMixin`, which every concrete provider
    #: mixes in: the keys a per-call keyword may name as a config override.
    ALLOWED_CONFIG_OVERRIDES: ClassVar[set[str]]

    #: Consumer-declared family key, or ``None`` to derive it from the config.
    #: A class-level default so :attr:`provider_name`'s getter works before any
    #: assignment; an instance assignment shadows it.
    _provider_name_override: str | None = None

    #: Statuses on which this provider's vendor reports a context-window
    #: overflow. A marker (:data:`_CONTEXT_LENGTH_MARKERS`) must still match;
    #: this says only where to look for one. ``{400}`` by default, because a 5xx
    #: is the server's own failure and is retried as one: reading a 5xx as the
    #: caller's input is right only for a vendor measured to report an overflow
    #: that way, so that vendor's provider declares it.
    _context_length_statuses: ClassVar[frozenset[int]] = frozenset({400})

    #: The :data:`EmbeddingOverflow` policies this provider's ``embed`` can
    #: carry out. ``{"refuse"}`` by default, because refusing needs nothing
    #: from the vendor: an over-long input is already an error there. A
    #: provider whose API can be told to truncate declares ``"truncate"`` too.
    #: :meth:`embedding_overflow_policy` refuses the rest by name.
    _embedding_overflow_policies: ClassVar[frozenset[str]] = frozenset({"refuse"})

    #: The :data:`PromptOverflow` policies this provider's chat requests can
    #: carry out. ``{"refuse"}`` by default, for the same reason as
    #: :attr:`_embedding_overflow_policies`: a vendor that cannot be told to
    #: cut a prompt refuses an over-long one itself.
    #: :meth:`prompt_overflow_policy` refuses the rest by name.
    _prompt_overflow_policies: ClassVar[frozenset[str]] = frozenset({"refuse"})

    #: Whether this provider's requests can constrain a reply to
    #: :attr:`LLMConfig.response_schema`. ``False`` by default, so a provider
    #: refuses a stated schema by name (:meth:`_shape_request_params`) unless
    #: it declares that it sends one; a new provider cannot ignore a schema by
    #: omission.
    _response_schema_supported: ClassVar[bool] = False

    #: Whether this provider holds every request to
    #: :attr:`LLMConfig.allowed_destinations`. ``False`` by default, so a
    #: provider that does not say it does is refused at construction when a
    #: limit is configured, rather than ignoring it. A provider that declares it
    #: awaits :meth:`AsyncLLMProvider._check_start` in ``initialize`` and
    #: :meth:`AsyncLLMProvider._check_route` in each method that sends.
    #:
    #: It speaks for the methods its class has. A subclass that overrides one in
    #: :data:`_SENDING_METHODS` declares it again, or is refused the same way.
    enforces_allowed_destinations: ClassVar[bool] = False

    #: The :data:`GENERATION_FIELDS` this provider's requests carry. All of
    #: them by default, so a provider that declares nothing is taken at its
    #: word; each built-in provider narrows it to what its request builder
    #: reads. A field outside it is refused when given per call
    #: (:meth:`ConfigOverrideMixin._resolve_call`) and warned about once when
    #: configured, rather than ignored without a word.
    sent_config_fields: ClassVar[frozenset[str]] = GENERATION_FIELDS

    def __init__(
        self,
        config: Union[LLMConfig, Config, Dict[str, Any]],
        prompt_builder: Union[PromptBuilder, AsyncPromptBuilder] | None = None,
    ):
        """Initialize provider with configuration.

        Args:
            config: Configuration as LLMConfig, dataknobs Config object, or dict
            prompt_builder: Optional prompt builder for integrated prompting
        """
        normalized = normalize_llm_config(config)
        if normalized.allowed_destinations is not None:
            self._require_destination_checks()
        self.config = normalized
        self.prompt_builder = prompt_builder
        # Read from the config given, not ``self.config``: a wrapper forwards
        # that property to what it wraps, which is not set yet.
        configured = {name: getattr(normalized, name, None) for name in GENERATION_FIELDS}
        for field_name in self.unsent_config_fields(configured):
            logger.warning(
                "%s does not send LLMConfig.%s; the configured value is ignored",
                type(self).__name__,
                field_name,
            )
        # The slot every provider keeps its SDK client in. The types are
        # unrelated (``AsyncOpenAI``, ``AsyncAnthropic``, an aiohttp
        # session) and share no protocol, so the base names none; a
        # provider that has one narrows this to its own in its class body.
        # Left bare, the checker inferred ``None`` from the assignment and
        # read every real client as an incompatible assignment.
        self._client: Any = None
        self._is_initialized = False
        self._is_closing = False
        self._in_flight: set[asyncio.Task[Any]] = set()

    @classmethod
    def _require_destination_checks(cls) -> None:
        """Refuse a limit this class does not say it holds its requests to.

        Raises:
            ValidationError: :attr:`enforces_allowed_destinations` is false, or
                was declared by a class whose sending methods are overridden
                since.
        """
        if not cls.enforces_allowed_destinations:
            raise ValidationError(
                f"{cls.__name__} does not check where it sends text, so "
                f"allowed_destinations would be ignored. Use a provider that does "
                f"(enforces_allowed_destinations)."
            )
        for owner in cls.__mro__:
            if "enforces_allowed_destinations" in vars(owner):
                return
            overridden = sorted(_SENDING_METHODS & vars(owner).keys())
            if overridden:
                raise ValidationError(
                    f"{owner.__name__} overrides {', '.join(overridden)} and does not say "
                    f"whether it still checks where it sends text, so allowed_destinations "
                    f"might be ignored. If it calls the method it overrides, or awaits "
                    f"_check_route() before it sends, set enforces_allowed_destinations = "
                    f"True on {cls.__name__}."
                )

    def unsent_config_fields(self, values: Mapping[str, Any]) -> list[str]:
        """The fields in *values* that are set and that this provider does not send.

        A field counts as set when its value is not ``None``. Only
        :data:`GENERATION_FIELDS` are considered; the rest of a config is read
        by every provider or by none.

        Args:
            values: Config field names and values: a config's own, or a
                call's overrides.

        Returns:
            Their names, sorted, outside :attr:`sent_config_fields`.
        """
        return sorted(
            name
            for name, value in values.items()
            if name in GENERATION_FIELDS
            and value is not None
            and name not in self.sent_config_fields
        )

    @property
    def provider_name(self) -> str:
        """Canonical family key identifying this provider (e.g. ``"openai"``).

        Lower-cased so it matches the key the provider registry resolves on
        (``PluginRegistry(canonicalize_keys=True)``) regardless of how the
        config author spelled it — ``provider: OpenAI`` and
        ``provider: openai`` both report ``"openai"``.

        **This is the identifier to key on** for cost tables, metrics labels,
        and structured log fields. The Python class name is an implementation
        detail and is deliberately not used; see :attr:`impl_name`.

        The verbatim configured string remains available as
        ``provider.config.provider`` for the rare consumer that wants to echo
        back exactly what the config author typed.

        Assignable: a provider fronting an endpoint whose family the config
        cannot name — an OpenAI-compatible gateway configured as
        ``provider: openai-compatible`` but billed as ``acme`` — declares its
        own key by assigning to this attribute. See the setter.
        """
        return self._provider_name_override or self.config.provider.lower()

    @provider_name.setter
    def provider_name(self, value: str | None) -> None:
        """Declare this provider's family key, overriding the configured one.

        Canonicalized on the way in, so a declared key obeys the same
        closed-set rule as a configured one and the two cannot disagree about
        spelling. Assign ``None`` to clear the override and fall back to the
        config.

        This setter exists because the attribute was already a de-facto
        extension point: consumers reach it through
        ``getattr(provider, "provider_name", None)``, so a consumer provider
        could set it directly long before it became a property. A read-only
        property would revoke that with an ``AttributeError`` at construction.
        """
        self._provider_name_override = value.lower() if value else None

    @property
    def impl_name(self) -> str:
        """Concrete provider class serving this call — for diagnostics only.

        Unlike :attr:`provider_name`, this is an **open** set: it is whatever
        class is in the path, including wrappers such as
        ``CachingEmbedProvider``, and consumer-registered providers DK has
        never heard of. Use it in log lines, error messages, and debugging
        output to answer "what object actually handled this?".

        **Never key a lookup table on it.** Rate tables, metrics labels, and
        routing decisions belong on :attr:`provider_name`; keying on the class
        name is precisely the defect this pair of accessors exists to close.
        """
        return type(self).__name__

    def _validate_prompt_builder(self, expected_type: type) -> None:
        """Validate that prompt builder is configured and of correct type.

        Args:
            expected_type: Expected builder type (PromptBuilder or AsyncPromptBuilder)

        Raises:
            ValueError: If prompt_builder not configured
            TypeError: If prompt_builder is wrong type
        """
        if not self.prompt_builder:
            raise ValueError(
                "No prompt_builder configured. Pass prompt_builder to __init__() "
                "or use complete() directly with pre-rendered messages."
            )

        if not isinstance(self.prompt_builder, expected_type):
            raise TypeError(
                f"{self.__class__.__name__} requires {expected_type.__name__}, "
                f"got {type(self.prompt_builder).__name__}"
            )

    def _validate_render_params(self, prompt_type: str) -> None:
        """Validate render parameters.

        Args:
            prompt_type: Type of prompt to render

        Raises:
            ValueError: If prompt_type is invalid
        """
        if prompt_type not in ("system", "user", "both"):
            raise ValueError(
                f"Invalid prompt_type: {prompt_type}. Must be 'system', 'user', or 'both'"
            )

    @staticmethod
    def _is_context_length_error(
        status: int | None,
        detail: str,
        *,
        code: str | None = None,
        statuses: frozenset[int] = frozenset({400}),
    ) -> bool:
        """True when an error response is specifically a context-window overflow.

        Status-gated first (only *statuses* qualify — ``{400}`` unless the
        caller passes a provider's
        :attr:`_context_length_statuses`), then a machine ``code``
        (OpenAI supplies one) or a conservative marker in the vendor's own
        rendering (see :data:`_CONTEXT_LENGTH_MARKERS`). Deliberately narrow so
        an unrelated 400 — a rejected sampling parameter, a malformed request —
        stays a plain :class:`~dataknobs_common.exceptions.ValidationError`.

        Reads ``detail``, not the raised exception's message: the vendor
        phrasing this matches on is deliberately kept out of that message (see
        :meth:`_api_error_message`).
        """
        if status not in statuses:
            return False
        # ``str(code)`` guards the generic ``code`` extension point: a future
        # provider passing a non-str machine code must not ``AttributeError``.
        if code and str(code).lower() in _CONTEXT_LENGTH_MARKERS:
            return True
        text = detail.lower()
        return any(marker in text for marker in _CONTEXT_LENGTH_MARKERS)

    def _api_error_message(self, status: int | None) -> str:
        """The message a translated vendor error is raised with.

        Built from what *this* class knows — the provider family and the HTTP
        status — and never from the vendor's rendering of the failure. Two of
        the types :meth:`_dataknobs_error_for_status` produces are rendered
        with their message shown at an HTTP boundary
        (:class:`~dataknobs_common.exceptions.ValidationError` at 422,
        :class:`~dataknobs_common.exceptions.RateLimitError` at 429), and a
        vendor rendering is not ours to disclose: an ``aiohttp`` transport
        error names the endpoint URL, and the OpenAI and Anthropic SDKs relay
        the response body verbatim.

        The rendering is not discarded — it stays on ``__cause__``, which every
        translating call site preserves by raising ``... from exc``.
        """
        suffix = f" (HTTP {status})" if status is not None else ""
        return f"{self.provider_name} API error{suffix}"

    def _dataknobs_error_for_status(
        self,
        status: int | None,
        detail: str,
        *,
        retry_after: float | None = None,
        code: str | None = None,
    ) -> Exception:
        """Map an HTTP-ish status to a dataknobs exception (pure dispatch).

        The single place the vendor-error status policy lives, shared by every
        provider's ``_translate_api_error``. Each provider does the SDK-specific
        gate + extraction (which is where the vendor coupling belongs) and then
        defers the status→type decision here, so the policy stays consistent
        across providers and this method stays import-free of any vendor SDK.

        It also writes the raised exception's message
        (:meth:`_api_error_message`). A provider supplies only *classification*
        material and never the disclosed text — which is what keeps a provider
        this package has never seen from reintroducing a vendor rendering into
        a response body.

        - 429 → :class:`~dataknobs_common.exceptions.RateLimitError`
          (carrying ``retry_after`` when a provider could extract it),
        - a context-window overflow →
          :class:`~dataknobs_llm.exceptions.ContextLengthExceededError`
          (a ``ValidationError`` subclass — see
          :meth:`_is_context_length_error`), on a 400 or on any other status
          this provider declares in :attr:`_context_length_statuses`,
        - any other 400 → :class:`~dataknobs_common.exceptions.ValidationError`,
        - 401/403 and anything else (other status, connection, timeout, or an
          unknown ``None`` status) →
          :class:`~dataknobs_common.exceptions.OperationError`.

        Args:
            status: HTTP status code, or ``None`` when the transport gave none
                (connection error, timeout).
            detail: The vendor's own rendering of the failure — usually
                ``str(exc)``. Read for classification only (see
                :meth:`_is_context_length_error`); never placed in the raised
                exception's message or context, since a caller may render
                either at an HTTP boundary. It reaches an operator via
                ``__cause__``.
            retry_after: Seconds to wait, when known (429 only).
            code: Machine error code, when the SDK supplies one (OpenAI). Used
                to identify a context-length overflow even if ``detail``'s
                phrasing does not match a marker.

        Returns:
            A dataknobs exception instance (not raised — the caller raises it
            ``from`` the original SDK error to preserve ``__cause__``).
        """
        message = self._api_error_message(status)
        if status == 429:
            return RateLimitError(message, retry_after=retry_after)
        if self._is_context_length_error(
            status, detail, code=code, statuses=self._context_length_statuses
        ):
            # Named, unlike the other 400s: this is the one the caller can act
            # on (compact history, switch model), and naming it needs none of
            # the vendor's words — the type is already decided by here.
            prompt_tokens, context_window = self._context_length_details(detail)
            return ContextLengthExceededError(
                f"{message}: request exceeds the model's context window",
                prompt_tokens=prompt_tokens,
                context_window=context_window,
            )
        if status == 400:
            return ValidationError(message)
        return OperationError(message)  # 401/403 and everything else

    def _context_length_details(self, detail: str) -> tuple[int | None, int | None]:
        """Read ``(prompt_tokens, context_window)`` from a vendor's overflow wording.

        Called by :meth:`_dataknobs_error_for_status` once an error is known to
        be an overflow, so the counts reach the caller as
        :attr:`~dataknobs_llm.exceptions.ContextLengthExceededError.prompt_tokens`
        and ``.context_window`` while the vendor's words stay out of the
        message. ``(None, None)`` by default: a provider overrides this only
        for a wording measured against its vendor, since a pattern pinned to a
        wording the vendor never sends would report nothing and pass its tests.

        Args:
            detail: The vendor's rendering of the failure, as passed to
                :meth:`_dataknobs_error_for_status`.

        Returns:
            The prompt's length and the window, each ``None`` when not stated.
        """
        return None, None

    def _translate_api_error(self, exc: Exception) -> Exception | None:
        """Translate a raw vendor SDK error into a dataknobs exception.

        Overridden per provider to do the SDK-specific gate (is this *my*
        SDK's error?) and status extraction, then defer the status→type
        policy to :meth:`_dataknobs_error_for_status`. The base default does
        no translation (returns ``None``), so a provider with no vendor error
        taxonomy inherits "never translate" without having to opt out.

        Returning ``None`` is the passthrough contract: a non-vendor exception
        (a bug in our own code, or a domain error like
        :class:`~dataknobs_llm.exceptions.ToolsNotSupportedError`) is left for
        the caller to re-raise unchanged, never masked as an API error.
        """
        return None

    def _raise_translated(self, exc: Exception) -> NoReturn:
        """Raise the dataknobs translation of *exc*, else re-raise it unchanged.

        The shared choke point behind every provider's vendor call sites: a
        vendor SDK error is raised as its dataknobs type ``from`` the original
        (preserving ``__cause__``); anything :meth:`_translate_api_error`
        does not recognize is re-raised as-is (the passthrough contract).
        Always call from inside an ``except`` block.
        """
        translated = self._translate_api_error(exc)
        if translated is None:
            raise exc
        raise translated from exc

    async def _call_api(self, factory: Callable[[], Awaitable[Any]]) -> Any:
        """Await a vendor SDK call, translating vendor errors (choke point).

        A single try/except around a ``create`` / HTTP await so the
        vendor→dataknobs translation lives in one place for the non-streaming
        call sites. Non-vendor errors propagate unchanged.
        """
        try:
            return await factory()
        except Exception as exc:
            self._raise_translated(exc)

    async def _iter_translated(
        self, stream: AsyncIterator[_StreamItem]
    ) -> AsyncIterator[_StreamItem]:
        """Yield from a vendor stream, translating errors raised mid-iteration.

        The streaming half of the choke point: a rate-limit, throttle, or
        connection drop surfacing *during* iteration — not just at stream
        creation — is translated to a dataknobs exception, so a consumer never
        sees a raw vendor SDK error from the streaming path. Non-vendor errors
        propagate unchanged.

        A transform error in the *consumer's* loop body is outside this
        ``try`` — it reaches the generator as ``GeneratorExit`` via ``aclose``,
        which is not an :class:`Exception` — so it is never mistranslated.
        """
        try:
            async for item in stream:
                yield item
        except Exception as exc:
            self._raise_translated(exc)

    @staticmethod
    def _retry_after_from_headers(headers: Any) -> float | None:
        """Best-effort ``retry-after`` seconds from a header mapping.

        Accepts anything with a ``.get(key)`` accessor (an SDK response's
        ``headers`` mapping — anthropic, openai, and aiohttp all expose one).
        Per RFC 7231 the value may be either a non-negative number of seconds
        or an HTTP-date; both forms are parsed (an HTTP-date is converted to
        seconds-from-now, floored at ``0.0``). Returns ``None`` when the
        mapping is absent, the header is missing, or the value parses as
        neither form.
        """
        if not headers:
            return None
        get = getattr(headers, "get", None)
        if get is None:
            return None
        raw = get("retry-after")
        if not raw:
            return None
        try:
            parsed = float(raw)
        except (TypeError, ValueError):
            pass
        else:
            # `float()` accepts "inf", "Infinity" and "nan", and the header is
            # written by whatever endpoint the deployment configured. A
            # non-finite wait is not a wait — it cannot be converted to
            # delay-seconds by a caller building a `Retry-After` header, and
            # it cannot be slept on. Treat it as no hint rather than passing
            # it along for someone else to choke on.
            return parsed if math.isfinite(parsed) else None
        # RFC 7231 HTTP-date form, e.g. "Wed, 21 Oct 2025 07:28:00 GMT".
        try:
            when = parsedate_to_datetime(str(raw))
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        return max(0.0, (when - utc_now()).total_seconds())

    @abstractmethod
    def initialize(self) -> None:
        """Initialize the LLM client."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Close the LLM client."""
        pass

    @abstractmethod
    async def validate_model(self) -> bool:
        """Validate that the model is available."""
        pass

    def get_capabilities(self) -> List[ModelCapability]:
        """Get model capabilities.

        Template method: calls :meth:`_detect_capabilities` (subclass hook),
        filters out ``None`` values, then applies config overrides via
        :meth:`_resolve_capabilities`.

        Subclasses override :meth:`_detect_capabilities` instead of this
        method.
        """
        detected = self._detect_capabilities()
        detected = [c for c in detected if c is not None]
        return self._resolve_capabilities(detected)

    @abstractmethod
    def _detect_capabilities(self) -> List[ModelCapability]:
        """Auto-detect capabilities for this provider/model.

        Subclasses return their best-effort capability list.
        The base class handles config overrides and None filtering.
        """
        pass

    def _resolve_capabilities(self, detected: List[ModelCapability]) -> List[ModelCapability]:
        """Return config-declared capabilities if set, else *detected*.

        Providers should call this at the end of their
        ``get_capabilities()`` implementation so that environment configs
        can override auto-detected capabilities.
        """
        if self.config.capabilities is not None:
            resolved: list[ModelCapability] = []
            for name in self.config.capabilities:
                cap = CAPABILITY_NAMES.get(name)
                if cap is not None:
                    resolved.append(cap)
                else:
                    logger.warning("Unknown capability name in config: %s", name)
            return resolved
        return detected

    def get_constraints(self, config: LLMConfig | None = None) -> ModelConstraints:
        """Get resolved request-shape constraints for this provider/model.

        Template method mirroring :meth:`get_capabilities`: calls
        :meth:`_detect_constraints` (provider hook), then applies any
        ``LLMConfig.constraints`` override via :meth:`_resolve_constraints`.
        Orthogonal to :meth:`get_capabilities` — capabilities are the feature
        set, constraints are the request-shape rules the model family enforces
        (see :class:`ModelConstraints`).

        Args:
            config: The config whose ``model`` + ``constraints`` drive
                detection and resolution. Defaults to ``self.config``. Pass a
                per-call runtime config (with ``config_overrides`` applied) so
                a call that overrides the model to a **different family** gets
                that family's constraints — the request-param drop is then
                computed for the model actually sent, not the configured
                default. (Unlike :meth:`get_capabilities`, which is a
                provider-level query keyed off ``self.config``; constraints are
                consumed per-request, so they honor the per-call model.)
        """
        cfg = config if config is not None else self.config
        return self._resolve_constraints(self._detect_constraints(cfg), cfg)

    def get_pricing(self, model: str | None = None) -> "ModelPricing | None":
        """Resolve this provider's per-model USD pricing, or ``None`` if unknown.

        The public **facts** accessor for pricing, symmetric with
        :meth:`get_capabilities` / :meth:`get_constraints`: it reads the
        ``pricing`` facet off the resolved model profile (so config-override /
        bundled-resource layering — and per-provider isolation — apply), making
        profile-sourced pricing reachable without touching a provider's private
        resolver. The paired **arithmetic** convenience is :meth:`estimate_cost`;
        the provider-agnostic calculator is
        :class:`~dataknobs_llm.llm.utils.CostCalculator`.

        Args:
            model: The model id to price; defaults to the configured model. A
                different id resolves that model's pricing via a config clone
                (mirroring how :meth:`get_constraints` honors a per-call model).

        Returns:
            The resolved :class:`~dataknobs_llm.llm.model_profile.ModelPricing`,
            or ``None`` when the provider does not source pricing / the model is
            unknown (the default base behavior — see :meth:`_detect_pricing`).
        """
        cfg = self.config if model is None else self.config.clone(model=model)
        return self._detect_pricing(cfg)

    def _detect_pricing(self, config: LLMConfig) -> "ModelPricing | None":
        """Auto-detect per-model pricing for *config*'s model (hook).

        Default: ``None`` (the base provider sources no pricing). A provider
        bound to the model-metadata substrate overrides this to read the
        ``pricing`` facet off its resolved profile, mirroring how
        :meth:`_detect_constraints` reads the ceiling / rejected-param facets.
        """
        return None

    def get_model_build(self, model: str | None = None) -> "ModelBuild | None":
        """Which build of the model this provider serves, or ``None`` if unknown.

        The ``build`` facet of the resolved model profile: the digest, family,
        parameter size, quantization, format and size the serving side reports
        for the model's artifact. A caller recording what answered reads it
        after a refresh, in two calls::

            await provider.refresh_model_metadata()
            build = provider.get_model_build()

        The value is as fresh as the last refresh and no fresher: a model
        re-pulled since then reports its old build until the next one.

        Which providers report one:

        - **Ollama** — from ``/api/tags``, for the installed model named
          exactly (a bare name is its ``:latest`` tag). A tag that is not
          installed has no build, though its other facets fall back to an
          installed sibling's.
        - **Hosted vendors** (OpenAI, Anthropic, Bedrock, HuggingFace) —
          ``None``. None of them reports a build outside a response, where the
          answered ``LLMResponse.model`` is the snapshot that served it.

        A ``model_profile_overrides`` ``build`` entry pins one for any
        provider, and outranks what a server reports: it is the
        configuration's declaration of which artifact is served.

        Args:
            model: The model id to look up; defaults to the configured model.
                A different id resolves through a config clone, as
                :meth:`get_pricing` does.

        Returns:
            The resolved :class:`~dataknobs_llm.llm.model_profile.ModelBuild`,
            or ``None`` when no source knows it (see :meth:`_detect_model_build`).
        """
        cfg = self.config if model is None else self.config.clone(model=model)
        return self._detect_model_build(cfg)

    def _detect_model_build(self, config: LLMConfig) -> "ModelBuild | None":
        """Detect which build of *config*'s model is served (hook).

        Default: ``None`` (the base provider reads no model metadata). A provider
        bound to the model-metadata substrate reads the ``build`` facet off its
        resolved profile.
        """
        return None

    def get_thinking(self, model: str | None = None) -> "ModelThinking | None":
        """How the model's reasoning is controlled, or ``None`` if unknown.

        The ``thinking`` facet of the resolved model profile: the values its
        thinking control takes, and what the model does when none is sent. A
        caller running one configuration across models reads it to know whether
        a model reasons unasked, which costs output tokens, before deciding
        what to send::

            await provider.refresh_model_metadata()
            thinking = provider.get_thinking()

        - **Ollama** reports it, from ``/api/show``, for the installed model
          named exactly. The control is ``options["think"]``.
        - **Hosted vendors** (OpenAI, Anthropic, Bedrock, HuggingFace) answer
          ``None``: none of them reports it.

        A ``model_profile_overrides`` ``thinking`` entry pins it for any
        provider.

        Args:
            model: The model id to look up; defaults to the configured model.

        Returns:
            The resolved
            :class:`~dataknobs_llm.llm.model_profile.ModelThinking`, or
            ``None`` when no source knows it (see :meth:`_detect_thinking`).
        """
        cfg = self.config if model is None else self.config.clone(model=model)
        return self._detect_thinking(cfg)

    def _detect_thinking(self, config: LLMConfig) -> "ModelThinking | None":
        """Detect how *config*'s model's reasoning is controlled (hook).

        Default: ``None`` (the base provider reads no model metadata). A provider
        bound to the model-metadata substrate reads the ``thinking`` facet off its
        resolved profile.
        """
        return None

    def get_server_info(self) -> "ServerInfo | None":
        """Which server this provider sends its requests to, or ``None`` if unknown.

        Read from the transport the provider built rather than its
        configuration: the OpenAI and Anthropic SDKs, and AWS's, take an
        address from the environment when the configuration gives none. The
        record leaves out a URL's user name, password, query and fragment, so it
        can be stored::

            await provider.refresh_model_metadata()   # for Ollama's version
            server = provider.get_server_info()

        - **Ollama**: its address, and its ``version`` as of the last refresh.
        - **HuggingFace**: its address.
        - **OpenAI, Anthropic, Bedrock**: the client's address, with Bedrock's
          ``region``. ``None`` before :meth:`initialize`, which builds the
          client.
        - **Echo**: ``kind`` alone, since it answers in process.

        A network proxy between the two is not reported.

        Returns:
            The :class:`~dataknobs_llm.llm.server_info.ServerInfo`, or ``None``
            when the provider cannot say (see :meth:`_detect_server_info`).
        """
        return self._detect_server_info()

    def _detect_server_info(self) -> "ServerInfo | None":
        """Read which server the provider's transport addresses (hook).

        Default: ``None``, a provider that does not say.
        """
        return None

    def get_route(self, model: str | None = None) -> tuple[str, ...] | None:
        """The hosts a request for the model reaches, in order, or ``None`` if unknown.

        The first is the server in :meth:`get_server_info`; another follows
        when that server passes the request on. ``None`` means the route is
        not known, and never that it stops at the first host::

            await provider.refresh_model_metadata()   # reads Ollama's listing
            route = provider.get_route()

        - **Ollama**: the server, then the host a cloud model is forwarded to.
          ``None`` until the model is in the server's listing, which is as
          fresh as the last refresh, and after a refresh that failed.
        - **Bedrock**: the endpoint, then ``"bedrock-runtime.*.amazonaws.com"``
          for a model another AWS region may serve: a cross-region inference
          profile, or an id that does not say what it stands for.
        - **OpenAI, Anthropic, HuggingFace**: the endpoint. A gateway that
          forwards a request without saying so cannot be seen from here.
        - **Echo**: ``("local",)``, since it answers in process.

        Args:
            model: The model id to look up; defaults to the configured model.

        Returns:
            Host names, lower-cased. One containing ``*`` is a pattern: some
            host matching it, which one is not known.
        """
        cfg = self.config if model is None else self.config.clone(model=model)
        return self._detect_route(cfg)

    def _detect_route(self, config: LLMConfig) -> tuple[str, ...] | None:
        """Find the hosts a request for *config*'s model reaches (hook).

        Default: the host in :meth:`get_server_info`. A provider whose server
        may pass a request on adds the onward host, and answers ``None`` when
        it cannot tell.
        """
        server = self.get_server_info()
        return (server.host,) if server is not None and server.host else None

    # ---- Allowed destinations ---------------------------------------------

    def _check_destinations(self, model: str | None = None) -> None:
        """Refuse a request for *model* unless every host on its route is allowed.

        Nothing is checked when ``allowed_destinations`` is not set. Read from
        ``self.config``, never from a call's own config, so nothing given per
        call can widen it.

        Raises:
            DestinationNotAllowedError: A host on the route is not allowed, or
                the route is not known.
        """
        if self.config.allowed_destinations is None:
            return
        model = model or self.config.model
        route = self.get_route(model)
        if route is None:
            raise DestinationNotAllowedError(
                f"Not sent: where a request for {model!r} goes is not known, so it "
                f"cannot be held to allowed_destinations. {self._unknown_route_reason(model)}",
                model=model,
            )
        self._check_hops(model, route)

    def _check_hops(self, model: str, hops: Iterable[str], *, sent: bool = False) -> None:
        """Refuse the first of *hops* that ``allowed_destinations`` does not cover.

        Args:
            model: The model the request is for.
            hops: The hosts, as :meth:`get_route` names them.
            sent: Whether the text has already left: a reply naming the host
                that made it. That is logged at ``ERROR``.
        """
        allowed = self.config.allowed_destinations
        if allowed is None:
            return
        server = self.get_server_info()
        in_process = server is None or server.host is None
        for hop in hops:
            # The hop of a provider with no server, not a machine named "local".
            host = "localhost" if hop == LOCAL_HOP and in_process else hop
            if not destination_allowed(host, allowed):
                self._refuse_destination(model, hop, sent=sent)

    def _refuse_destination(self, model: str, hop: str | None, *, sent: bool = False) -> NoReturn:
        """Raise for one host outside ``allowed_destinations``, or one not named."""
        allowed = self.config.allowed_destinations
        where = "a server it does not name" if hop is None else repr(hop)
        if sent:
            message = (
                f"A request for {model!r} was passed on to {where}, which is not in "
                f"allowed_destinations {allowed}. The text has left; the reply is withheld."
            )
            logger.error("%s: %s", type(self).__name__, message)
        else:
            message = (
                f"Not sent: a request for {model!r} would reach {where}, which is not in "
                f"allowed_destinations {allowed}."
            )
        raise DestinationNotAllowedError(message, model=model, destination=hop, sent=sent)

    def _unknown_route_reason(self, model: str) -> str:
        """Why *model*'s route is not known, and what would settle it (hook)."""
        return f"{type(self).__name__} does not say."

    def estimate_cost(self, response: "LLMResponse", model: str | None = None) -> float | None:
        """Estimate the USD cost of *response* from this provider's pricing.

        The one-call **convenience** over :meth:`get_pricing` (facts) +
        :class:`~dataknobs_llm.llm.utils.CostCalculator` (arithmetic): resolves
        the model's :class:`~dataknobs_llm.llm.model_profile.ModelPricing` through
        the provider's profile, then computes the cost from the response's token
        usage. Returns ``None`` when pricing is unknown or the response carries no
        usage. For costing a stored/replayed response without a provider, call
        ``CostCalculator.calculate_cost(response, pricing=...)`` directly.

        Args:
            response: The response whose token usage is priced.
            model: The model to price; defaults to ``response.model`` (else the
                configured model).

        Returns:
            The estimated USD cost, or ``None`` when it cannot be computed.
        """
        pricing = self.get_pricing(model or response.model or None)
        if pricing is None:
            return None
        # Lazy import: utils imports LLMResponse from this module, so a top-level
        # import here would be circular. CostCalculator is the arithmetic home.
        from .utils import CostCalculator

        return CostCalculator.calculate_cost(response, pricing=pricing)

    def _detect_constraints(self, config: LLMConfig) -> ModelConstraints:
        """Auto-detect request-shape constraints for *config*'s model.

        Default: no constraints (permissive — the base assumes a family that
        accepts every sampling param and an inline system message).  Providers
        whose model families reject request params or forbid inline system
        messages override this with family string-matching on ``config.model``,
        mirroring :meth:`_detect_capabilities`.

        Args:
            config: The config whose ``model`` is matched. This is the per-call
                runtime config when called through :meth:`get_constraints`
                with a per-call override, so detection reflects the model
                actually being sent.
        """
        return ModelConstraints()

    def _resolve_constraints(
        self, detected: ModelConstraints, config: LLMConfig
    ) -> ModelConstraints:
        """Overlay ``config.constraints`` onto *detected*, if set.

        The config-override *mechanism* mirrors :meth:`_resolve_capabilities`
        (a loose ``LLMConfig`` field resolved at runtime, so a family rule can
        be declared or withdrawn without a dataknobs release). The *merge
        semantics differ deliberately*: capabilities **replace** the detected
        list wholesale, whereas constraints **overlay per field** — an absent
        override key keeps the detected value (see
        :meth:`ModelConstraints.with_overrides`). So
        ``{"accepts_inline_system": true}`` leaves the auto-detected
        ``rejected_params`` in force rather than resetting the whole
        structure. Per-field overlay is the better semantic for constraints: a
        consumer typically wants to adjust one rule, not restate every rule the
        family enforces.

        Args:
            detected: The auto-detected constraints for the model.
            config: The config whose ``constraints`` override is overlaid.
        """
        override = config.constraints
        if not override:
            return detected
        return detected.with_overrides(override)

    def _apply_request_constraints(
        self, config: LLMConfig, constraints: "ModelConstraints | None" = None
    ) -> LLMConfig:
        """Return a runtime config shaped to satisfy this model's constraints.

        Shared request-shaping choke point for **every** provider. Resolves the
        model's :class:`ModelConstraints` (:meth:`get_constraints`) and, in
        canonical :class:`LLMConfig` space (before any provider ``adapt_config``):

        - **Drops** each sampling parameter named in ``rejected_params`` (e.g.
          ``temperature`` for the Claude 5 family) — drop-and-warn, never
          silently. Dropping a *rejected* param pre-empts the 400 it would
          otherwise cause.
        - **Clamps** ``max_tokens`` down to ``max_tokens_ceiling`` when the
          request exceeds it — clamp-and-warn, never silently. Clamping *down*
          is always a valid request (asking for fewer output tokens never 400s),
          so it pre-empts the output-truncation / 400 class at source and needs
          no retry net. A ``None`` ceiling (unknown model, none overridden)
          leaves ``max_tokens`` untouched.

        Working in canonical config space (not on the provider-specific adapted
        params) is what makes this shareable: it does not depend on how each
        provider's adapter names its wire params (Anthropic ``max_tokens`` vs.
        Bedrock ``inferenceConfig.maxTokens``). Providers whose model families
        carry constraints route their runtime config through this before
        ``adapt_config``, so the clamp/drop benefits the native Anthropic
        Messages provider and the Bedrock Converse provider (both Claude)
        identically.

        Both rules resolve from the passed *runtime* ``config`` (not
        ``self.config``), so a per-call model or ``constraints`` override is
        honored — the shaping reflects the model actually being sent. A no-op
        (returns ``config`` unchanged) when nothing needs shaping.

        Args:
            config: Runtime config (with any ``config_overrides`` applied).
            constraints: Pre-resolved constraints for *config*. Pass this when
                the caller already resolved them (e.g. a ``_build_api_kwargs``
                choke point that also needs ``param_remaps``) to avoid a second
                resolver build; ``None`` resolves them here.

        Returns:
            The same config when no shaping applies, else a clone with rejected
            sampling params cleared and ``max_tokens`` clamped to the ceiling.
        """
        if constraints is None:
            constraints = self.get_constraints(config)
        overrides: Dict[str, Any] = {}

        for param_name in constraints.rejected_params:
            # Only canonical sampling params (config fields) can be shaped here;
            # a rejected param that is not a config field was never going to be
            # emitted by adapt_config anyway, so it is skipped (mirroring the
            # historical silent no-op rather than crashing config.clone()).
            if (
                param_name in config.__dataclass_fields__
                and getattr(config, param_name) is not None
            ):
                overrides[param_name] = None
                logger.warning(
                    "Dropping request parameter %r rejected by the model "
                    "family (model=%r); override via LLMConfig.constraints if "
                    "this is incorrect.",
                    param_name,
                    config.model,
                )

        ceiling = constraints.max_tokens_ceiling
        requested = config.max_tokens
        if ceiling is not None and requested is not None and requested > ceiling:
            overrides["max_tokens"] = ceiling
            logger.warning(
                "Clamping max_tokens %d down to the model family ceiling %d "
                "(model=%r); override via LLMConfig.constraints if this is "
                "incorrect.",
                requested,
                ceiling,
                config.model,
            )

        return config.clone(**overrides) if overrides else config

    @staticmethod
    def _apply_param_remaps(wire: Dict[str, Any], remaps: Mapping[str, str]) -> Dict[str, Any]:
        """Rename wire params per *remaps*, in place, returning *wire*.

        The **wire-level** half of request shaping, complementary to
        :meth:`_apply_request_constraints` (which drops/clamps in canonical
        :class:`LLMConfig` space): a family that names a parameter differently on
        the wire (e.g. the OpenAI reasoning families take ``max_completion_tokens``
        in place of ``max_tokens``) declares the rename as
        ``ModelConstraints.param_remaps`` data, and the provider applies it here
        *after* ``adapt_config`` has produced the provider-specific param dict. A
        remap whose source key is absent from *wire* is a no-op; an empty *remaps*
        returns *wire* unchanged. Shared on the base so any provider whose family
        needs a rename inherits the mechanism — the canonical fix location, not a
        per-provider re-implementation. Every provider that carries request-shape
        constraints wires this into its request-shaping choke point after
        ``adapt_config`` (OpenAI's and Anthropic's ``_build_api_kwargs``, and
        Bedrock's ``_build_converse_request`` Converse path), so a family
        declaring ``param_remaps`` — via its profile *or* a consumer's
        ``LLMConfig.constraints`` override — is honored on every provider, not
        only the one that first needed it. The default (no family declares a
        remap) is a uniform no-op.

        Args:
            wire: The adapted provider param dict (mutated in place — pass a
                fresh dict from ``adapt_config``, never a shared structure).
            remaps: ``{canonical_name: wire_name}`` renames to apply.

        Returns:
            The same *wire* dict, with each present source key renamed.
        """
        if not remaps:
            return wire
        for source, dest in remaps.items():
            if source in wire:
                wire[dest] = wire.pop(source)
        return wire

    # ---- Embedding width -------------------------------------------------
    # A stated width is honored or refused, never ignored. The two halves of
    # that rule live here so every provider reads one precedence and raises
    # one message; each wires them into its own ``embed``, the same shape
    # ``_apply_param_remaps`` above uses for request shaping.

    def _requested_embedding_dimensions(
        self, kwargs: Mapping[str, Any] | None = None
    ) -> int | None:
        """The vector width this embed call was asked for, or ``None``.

        Two surfaces state a width and this settles which wins: the
        per-call ``dimensions=`` keyword documented on
        :meth:`AsyncLLMProvider.embed`, else ``LLMConfig.dimensions``. The
        call beats the config for the ordinary reason — it is the more
        specific statement, made later, by a caller who can see what the
        config says.

        Resolved here rather than in each provider so the precedence cannot
        drift between them. It drifted once already: of six providers one
        read the config field, none read the keyword, and one read a third
        key of its own (``options["embedding_dim"]``).

        Args:
            kwargs: The keyword arguments ``embed`` received. A ``None`` or
                absent ``dimensions`` falls through to the config.

        Returns:
            The stated width, or ``None`` when neither surface states one.
            ``None`` means *say nothing* — do not send a default to an API
            that may reject the parameter outright, as
            ``text-embedding-ada-002`` does.
        """
        if kwargs:
            stated = kwargs.get("dimensions")
            if stated is not None:
                return int(stated)
        configured = getattr(self.config, "dimensions", None)
        return int(configured) if configured is not None else None

    def _forwardable_embedding_dimensions(
        self, kwargs: Mapping[str, Any] | None = None
    ) -> int | None:
        """The requested width, but only if this model can be asked for one.

        A provider that can forward a width still must not forward it to a
        model whose width is fixed: the field is undefined for that endpoint,
        so the caller gets the vendor's own validation error -- or, worse, a
        silently ignored field and a vector of the wrong width. Returning
        ``None`` sends nothing and leaves the answer to
        :meth:`_check_embedding_width`, which refuses in our own words and
        names the model.

        This is the gate both forwarding providers apply, so it lives here
        rather than being written out in each: a third provider that gains a
        forwardable width inherits the same rule instead of a second one.
        """
        requested = self._requested_embedding_dimensions(kwargs)
        if requested is None:
            return None
        if ModelCapability.EMBEDDING_DIMENSIONS not in self.get_capabilities():
            return None
        return requested

    def _check_embedding_width(
        self, vectors: Sequence[Sequence[float]], requested: int | None
    ) -> None:
        """Raise when the vectors are not the width that was asked for.

        The half of the rule that serves providers whose API has no width
        parameter, or one this provider does not forward. Ollama's
        ``/api/embed`` accepts one, but nothing says which of its models were
        trained to be cut, so it is checked rather than sent; HuggingFace's
        feature-extraction endpoint takes inputs. For those a
        stated width is not a request they can grant, and the two honest
        answers are to check it or to refuse it outright. Checking is
        strictly better: it costs nothing, it never refuses a width the
        model does produce, and declaring the width a model actually returns
        is the shape ``LLMProviderEmbedder`` recommends in as many words.

        Also called by the providers that *do* forward the parameter, since
        an API that accepted a width and returned another is exactly the
        condition nothing else would notice.

        What it replaces is silence. A width stated in config and a width
        written to a store used to come apart with nothing raised at any
        layer; the first thing to object was a vector store rejecting the
        write, and that message names the store rather than the
        misconfiguration.

        Args:
            vectors: What the provider is about to return, as a batch.
            requested: The width from :meth:`_requested_embedding_dimensions`.
                ``None`` — nobody stated one — checks nothing.

        Raises:
            ValueError: The first vector's length is not *requested*.
        """
        if requested is None or not vectors:
            return
        observed = len(vectors[0])
        if observed == requested:
            return
        model = getattr(self.config, "model", None) or "unknown"
        raise ValueError(
            f"{type(self).__name__} was asked for {requested}-dimensional "
            f"embeddings and {model} returned {observed}. The model's width is "
            f"not selectable here, so the request could not be forwarded — set "
            f"`dimensions` to {observed}, or choose a model whose width is "
            f"selectable (ModelCapability.EMBEDDING_DIMENSIONS)."
        )

    # ---- Embedding overflow ----------------------------------------------
    # What an over-long embedding input becomes is the config's to say
    # (LLMConfig.embedding_overflow), and the rule is the width rule's:
    # honoured or refused, never ignored. The gate and the report live here
    # so every provider refuses in one message and reports in one shape.

    def embedding_overflow_policy(self) -> str:
        """The configured overflow policy, if this provider can carry it out.

        Every ``embed`` calls this first, before any request, so a config
        asking for truncation from a provider that cannot truncate is told so
        on the first call rather than meeting an overflow error it had asked
        not to see. The same shape as the width rule
        (:meth:`_check_embedding_width`): a stated setting is honoured or
        refused by name.

        Public because a provider that wraps another answers with the wrapped
        provider's, as it does for :meth:`embedding_variant`: whether a policy
        can be honoured is a property of whatever finally embeds, and a
        wrapper answering from its own class would refuse what that provider
        honours.

        Returns:
            ``"refuse"`` or ``"truncate"``.

        Raises:
            ValidationError: The configured policy is not in
                :attr:`_embedding_overflow_policies`.
        """
        policy = getattr(self.config, "embedding_overflow", "refuse")
        if policy in self._embedding_overflow_policies:
            return str(policy)
        model = getattr(self.config, "model", None) or "unknown"
        raise ValidationError(
            f"{type(self).__name__} cannot {policy} an embedding input for {model}: its "
            f"API has no way to be told to. Set `embedding_overflow` to one of "
            f"{', '.join(repr(p) for p in sorted(self._embedding_overflow_policies))}, "
            f"or use a provider that can."
        )

    # ---- Prompt overflow --------------------------------------------------
    # The chat counterpart of the embedding rule above: what an over-long
    # prompt becomes is the config's to say (LLMConfig.prompt_overflow),
    # honoured or refused by name. The gate is called from
    # ``_shape_request_params``, so every provider's request builder refuses
    # before anything is sent and both chat methods agree.

    def prompt_overflow_policy(self, config: LLMConfig | None = None) -> str:
        """The configured prompt-overflow policy, if this provider can carry it out.

        Public because a provider that wraps another answers with the wrapped
        provider's, as for :meth:`embedding_overflow_policy`.

        Args:
            config: The config the request is made under, with any per-call
                ``config_overrides`` applied; ``self.config`` when ``None``.
                Taken because the setting can be overridden per call.

        Returns:
            ``"refuse"`` or ``"truncate"``.

        Raises:
            ValidationError: The policy is not in :attr:`_prompt_overflow_policies`.
        """
        cfg = config if config is not None else self.config
        policy = getattr(cfg, "prompt_overflow", "refuse")
        if policy in self._prompt_overflow_policies:
            return str(policy)
        model = getattr(cfg, "model", None) or "unknown"
        raise ValidationError(
            f"{type(self).__name__} cannot {policy} a prompt for {model}: its API "
            f"has no way to be told to. Set `prompt_overflow` to one of "
            f"{', '.join(repr(p) for p in sorted(self._prompt_overflow_policies))}, "
            f"or use a provider that can."
        )

    def _report_prompt_truncated(
        self, model: str, prompt_tokens: int | None, context_window: int | None
    ) -> Dict[str, Any]:
        """Log one cut prompt, and return what a response's metadata carries.

        Counts only, never the prompt: it is the caller's. At ``WARNING``
        because a reply to a cut prompt answers less than was asked, with
        nothing else to show it.

        Args:
            model: The model the request went to.
            prompt_tokens: How long the prompt was, where known.
            context_window: The window it was cut to, where known.

        Returns:
            The value for ``metadata["prompt_truncated"]``.
        """
        logger.warning(
            "%s truncated a prompt of %s token(s) for %s to its %s-token window; "
            "the reply answers only what was kept",
            type(self).__name__,
            "an unknown number of" if prompt_tokens is None else prompt_tokens,
            model,
            "unknown" if context_window is None else context_window,
        )
        return {"prompt_tokens": prompt_tokens, "context_window": context_window}

    # ---- Response schema --------------------------------------------------
    # A stated ``response_schema`` follows the overflow rule: honoured or
    # refused by name, never ignored. The gate lives in
    # ``_shape_request_params``, which every provider's build method calls, so
    # ``complete`` and ``stream_complete`` cannot disagree about it.

    def supports_response_schema(self) -> bool:
        """Whether a request from this provider can constrain a reply to a schema.

        A caller that can do without a schema asks this before setting one,
        where a caller that cannot sets it and lets an unsupporting provider
        refuse it by name.

        Public because a provider that wraps another answers with the wrapped
        provider's, as it does for :meth:`embedding_overflow_policy`: whether a
        schema is honoured is a property of whatever finally sends the request.

        Support is the provider's, not the model's: a model that cannot take a
        schema behind a supporting provider is refused by its vendor, loudly,
        as a :class:`~dataknobs_common.exceptions.ValidationError`.
        """
        return self._response_schema_supported

    def _refuse_unsupported_response_schema(self, config: LLMConfig) -> None:
        """Raise when *config* states a schema this provider cannot send.

        Raises:
            ValidationError: ``config.response_schema`` is set and
                :meth:`supports_response_schema` is ``False``.
        """
        if config.response_schema is None or self.supports_response_schema():
            return
        raise ValidationError(
            f"{type(self).__name__} cannot constrain a reply to `response_schema`: "
            f"its API has no way to be told to, and sending the request without the "
            f"schema would return a shape nobody asked for. Omit `response_schema` "
            f"(and check the reply), or use a provider that can "
            f"(supports_response_schema())."
        )

    def embedding_variant(self) -> str | None:
        """What, besides the model and the width, decides the vectors ``embed`` returns.

        ``None`` when nothing does. Otherwise a short name for it, which the
        places that keep a vector's identity append to the model name ---
        ``LLMProviderEmbedder.model_id``, and the embedding cache's key --- so
        that a vector produced one way is never served, or judged current,
        where one produced another way was asked for.

        By default that is truncation: a vector embedded under
        ``embedding_overflow="truncate"`` describes only the opening window of
        a long text, which is the vector the refusing configuration exists
        not to produce. A provider whose request itself changes the vectors
        (another endpoint, another normalization) overrides this to say so.

        A variant never changes which *weights* are meant, and a reader
        comparing model names for that purpose may ignore it.

        Only a policy this provider can carry out is named. One that cannot
        truncate refuses the setting on the first ``embed`` and produces no
        truncated vector, so its identity says nothing about truncation, even
        where it is read before that refusal.
        """
        policy = getattr(self.config, "embedding_overflow", "refuse")
        if policy == "truncate" and policy in self._embedding_overflow_policies:
            return "truncate"
        return None

    def _warn_embedding_truncated(self, positions: Sequence[int], length: int) -> None:
        """Say which texts of one ``embed`` call were cut, and to what length.

        Positions and counts only, never the texts: they are the caller's
        data. At ``WARNING`` because a truncated vector changes what a
        retrieval finds with nothing else to show it. Every cut is counted,
        and the first :data:`EMBEDDING_TRUNCATION_POSITIONS_SHOWN` positions
        are listed, with the rest summarised as "and N more".

        Args:
            positions: Indexes into the call's batch of the texts that were
                cut. Nothing is logged when it is empty.
            length: What the texts were cut to, in the unit the provider
                measures it (tokens for a server, words for ``EchoProvider``).
                Where the texts were cut to different lengths, the longest.
        """
        if not positions:
            return
        model = getattr(self.config, "model", None) or "unknown"
        shown = list(positions[:EMBEDDING_TRUNCATION_POSITIONS_SHOWN])
        rest = len(positions) - len(shown)
        logger.warning(
            "%s truncated %d embedding input(s) for %s to a length of %d, at "
            "position(s) %s%s; each vector describes only the opening of its text",
            type(self).__name__,
            len(positions),
            model,
            length,
            shown,
            f" and {rest} more" if rest else "",
        )

    def _placeable_wire_kwargs(self) -> frozenset[str]:
        """The per-call keywords, other than config fields, this provider can send.

        Each one is placed where the vendor's API takes it; any other keyword
        is refused by name (:meth:`_check_wire_kwargs`) before a request is
        made. Empty by default, so a provider that places nothing refuses
        everything rather than dropping it. A provider whose vendor publishes
        a schema reads its set from that schema.
        """
        return frozenset()

    def _check_wire_kwargs(
        self, config: LLMConfig, extra: Mapping[str, Any] | None
    ) -> Dict[str, Any]:
        """Return the per-call keywords to send, or refuse one by name.

        - Where *config* states a ``response_schema``, a ``response_format``
          keyword is dropped with a warning: the schema is the narrower
          request.
        - A config field here means the caller skipped :meth:`_resolve_call`,
          which is where a config-field keyword becomes an override; it is
          refused, so there is one way a keyword is applied.
        - A keyword not in :meth:`_placeable_wire_kwargs` is refused. One that
          is a config field outside the per-call overrides (``system_prompt``)
          is named as set when the provider is built.

        Raises:
            ValidationError: A keyword names a config field, or one this
                provider cannot send.
        """
        if not extra:
            return {}
        wire = dict(extra)
        if config.response_schema is not None and "response_format" in wire:
            logger.warning(
                "%s: dropping the per-call response_format %r because response_schema "
                "is set; the schema is the narrower request",
                type(self).__name__,
                wire.pop("response_format"),
            )
        fields = getattr(self, "ALLOWED_CONFIG_OVERRIDES", ())
        for key, value in wire.items():
            if _is_config_field_kwarg(key, value, fields):
                raise ValidationError(
                    f"{key!r} is a config field: pass it in config_overrides, or as a "
                    f"keyword to complete or stream_complete, which apply it as one"
                )
        placeable = self._placeable_wire_kwargs()
        refused = sorted(key for key in wire if key not in placeable)
        config_fields = {f.name for f in dataclasses.fields(LLMConfig)}
        # A per-call override that reached here is in its vendor form (a
        # ``response_format`` dict), so only the others are held at construction.
        held = [key for key in refused if key in config_fields and key not in fields]
        if held:
            raise ValidationError(
                f"{type(self).__name__} cannot take {', '.join(held)} for one call: "
                + "; ".join(_config_field_note(key) for key in held)
                + "."
            )
        if refused:
            if placeable:
                shown = sorted(placeable)
                more = f" and {len(shown) - 12} more" if len(shown) > 12 else ""
                can = f"It can send: {', '.join(shown[:12])}{more}."
            else:
                can = "It sends no per-call keyword other than a config field."
            renamed = [
                _vendor_name_note(key, _CONFIG_FIELD_FOR_VENDOR_NAME[key], fields)
                for key in refused
                if key in _CONFIG_FIELD_FOR_VENDOR_NAME
            ]
            if "response_format" in refused:
                renamed.append(
                    "a 'response_format' dict is OpenAI's own parameter; for a reply "
                    "shape any provider can send, set response_schema"
                )
            hint = f" ({'; '.join(renamed)}.)" if renamed else ""
            raise ValidationError(
                f"{type(self).__name__} cannot send {', '.join(refused)}: not a config "
                f"field, and not a parameter its API takes.{hint} {can}"
            )
        return wire

    def _shape_request_params(
        self, config: LLMConfig, extra: Mapping[str, Any] | None = None
    ) -> _ShapedRequest:
        """Resolve constraints once and shape the canonical request front-half.

        Shared request-shaping *orchestration* choke point for **every** provider,
        complementary to the two shaping *primitives* it composes
        (:meth:`_apply_request_constraints` in canonical config space,
        :meth:`_apply_param_remaps` at the wire — the caller applies that one after
        its vendor-specific adapt). Resolves :class:`ModelConstraints` once
        (:meth:`get_constraints`), shapes *config* through
        :meth:`_apply_request_constraints`, and checks *extra*
        (:meth:`_check_wire_kwargs`).

        It folds nothing. A config-field keyword is applied before this, by
        :meth:`_resolve_call`, through the same path ``config_overrides``
        takes, so it is shaped (dropped, clamped, remapped) as one; a config
        field found in *extra* is refused. Every other keyword must be one this
        provider can send, and is returned in ``wire_extra`` for the caller to
        place.

        Returns the shaped config, the wire-only keywords, and the resolved
        constraints (:class:`_ShapedRequest`). The caller supplies the
        vendor-specific wire assembly and the final
        ``_apply_param_remaps(wire, result.constraints.param_remaps)``.

        It is also where a stated :attr:`LLMConfig.response_schema` is honoured
        or refused: a provider that cannot send one refuses it here, before any
        request. A stated :attr:`LLMConfig.prompt_overflow` is checked here too
        (:meth:`prompt_overflow_policy`), so it is refused before any request.

        Args:
            config: Runtime config, from :meth:`_resolve_call`.
            extra: The wire-only keywords :meth:`_resolve_call` returned;
                ``None`` (or empty) when there are none.

        Returns:
            A :class:`_ShapedRequest` of the shaped config, the wire-only
            keywords, and the resolved constraints.

        Raises:
            ValidationError: *config* states a ``response_schema`` this
                provider cannot send, or a ``prompt_overflow`` it cannot carry
                out; or *extra* holds a config field or a keyword this provider
                cannot send.
        """
        self._refuse_unsupported_response_schema(config)
        self.prompt_overflow_policy(config)
        wire_extra = self._check_wire_kwargs(config, extra)
        constraints = self.get_constraints(config)
        shaped_config = self._apply_request_constraints(config, constraints)
        return _ShapedRequest(shaped_config, wire_extra, constraints)

    def _check_ready(self) -> None:
        """Raise if provider is not ready for requests.

        Raises:
            ResourceError: If provider is not initialized or is closing.
        """
        if not self._is_initialized:
            raise ResourceError("Provider not initialized. Call initialize() first.")
        if self._is_closing:
            raise ResourceError("Provider is closing. No new requests accepted.")

    def _analyze_response(self, response: "LLMResponse") -> "LLMResponse":
        """Post-process a response after provider builds it.

        Detects thinking-only responses (reasoning models that consume tokens
        reasoning but return empty visible content) and annotates them with
        ``metadata["thinking_only"] = True``.

        Run on the whole answer of a stream as well as on a buffered one: a
        stream's final chunk is built from what this returns, so ``content``
        must hold the text the stream delivered.

        Subclasses may override to add provider-specific analysis but should
        call ``super()._analyze_response(response)`` to preserve base checks.

        Args:
            response: The LLM response to analyze.

        Returns:
            The (possibly annotated) response.
        """
        # Detect thinking-only: empty visible content, no tool calls,
        # but significant completion token usage (> 50 tokens).
        if (
            not response.content
            and not response.tool_calls
            and response.usage
            and response.usage.get("completion_tokens", 0) > 50
        ):
            response.metadata["thinking_only"] = True
            logger.warning(
                "Thinking-only response detected: %d completion tokens, empty content (model: %s)",
                response.usage.get("completion_tokens", 0),
                response.model,
            )
        self._warn_if_truncated(response)
        return response

    def _warn_if_truncated(self, response: "LLMResponse | LLMStreamResponse") -> None:
        """Log when a response was cut off at the token budget.

        Shared by the complete path (via :meth:`_analyze_response`) and the
        streaming final-chunk assembly of every provider that populates
        :attr:`LLMResponse.truncated`, so the warning is emitted once and
        consistently regardless of provider. Detection of *whether* a response
        is truncated is per-provider (each knows its own stop-reason
        vocabulary); this only decides how loudly to surface the flag.

        A truncated **tool-call** turn is the dangerous case — the partial
        arguments look well-formed but are incomplete — so it warns; a plain
        truncated text turn logs at ``info``. Accepts either response type
        (both carry ``truncated``/``tool_calls``/``model``).
        """
        if not getattr(response, "truncated", False):
            return
        if response.tool_calls:
            logger.warning(
                "Response truncated at the token budget mid tool-call "
                "(model=%s): the tool call arguments are incomplete and will "
                "likely fail validation — raise max_tokens or shorten the "
                "request.",
                response.model,
            )
        else:
            logger.info(
                "Response truncated at the token budget (model=%s): the output is incomplete.",
                response.model,
            )

    @property
    def is_initialized(self) -> bool:
        """Check if provider is initialized."""
        return self._is_initialized

    def __enter__(self) -> Self:
        """Context manager entry."""
        self.initialize()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        """Context manager exit."""
        self.close()


class ConfigOverrideMixin:
    """Mixin providing config override functionality for LLM providers.

    This mixin provides shared functionality for handling per-request config
    overrides, presets, and callbacks. Both AsyncLLMProvider and SyncLLMProvider
    inherit from this mixin.

    Features:
        - Per-request config overrides (model, temperature, etc.)
        - Named presets for common override combinations
        - Callback hooks for logging/metrics
        - Options dict merging
    """

    #: Supplied by the provider this is mixed into --- ``LLMProvider.__init__``
    #: assigns it. Declared here so the four ``self.config`` lookups below are
    #: checked rather than each carrying a ``type: ignore[attr-defined]``,
    #: which also left them typed ``Any`` and the return values with it.
    config: LLMConfig

    # Supported fields for config overrides (base set)
    ALLOWED_CONFIG_OVERRIDES: ClassVar[set[str]] = {
        # Core generation parameters
        "model",
        "temperature",
        "max_tokens",
        "top_p",
        "stop_sequences",
        "seed",
        # Provider-specific parameters
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "user_id",
        "response_format",
        "response_schema",
        "prompt_overflow",
        # Function calling (dynamic)
        "functions",
        "function_call",
        # Provider-specific options dict
        "options",
    }

    # Override presets registry (class-level, shared across all providers)
    _override_presets: ClassVar[Dict[str, Dict[str, Any]]] = {}

    # Override event callbacks (class-level)
    _override_callbacks: ClassVar[List[Callable[[Any, Dict[str, Any], LLMConfig], None]]] = []

    @classmethod
    def register_preset(cls, name: str, overrides: Dict[str, Any]) -> None:
        """Register a named override preset.

        Presets allow you to define common override combinations that can be
        referenced by name instead of repeating the same overrides.

        Args:
            name: Preset name (e.g., "creative", "precise", "fast")
            overrides: Dictionary of override values

        Example:
            >>> AsyncLLMProvider.register_preset("creative", {
            ...     "temperature": 1.2,
            ...     "top_p": 0.95,
            ...     "presence_penalty": 0.5
            ... })
            >>> response = await provider.complete(
            ...     "Write a poem",
            ...     config_overrides={"preset": "creative"}
            ... )
        """
        cls._override_presets[name] = overrides.copy()

    @classmethod
    def on_override_applied(
        cls, callback: Callable[[Any, Dict[str, Any], LLMConfig], None]
    ) -> None:
        """Register a callback for when overrides are applied.

        Use this for logging, metrics collection, or auditing override usage.
        Callbacks receive the provider instance, the applied overrides dict,
        and the resulting runtime config.

        Args:
            callback: Function(provider, overrides, runtime_config) -> None

        Example:
            >>> def log_overrides(provider, overrides, runtime_config):
            ...     print(f"Overrides applied: {overrides}")
            ...     print(f"Runtime model: {runtime_config.model}")
            ...
            >>> AsyncLLMProvider.on_override_applied(log_overrides)
        """
        cls._override_callbacks.append(callback)

    @classmethod
    def clear_override_callbacks(cls) -> None:
        """Clear all registered override callbacks."""
        cls._override_callbacks.clear()

    @classmethod
    def get_preset(cls, name: str) -> Dict[str, Any] | None:
        """Get a registered override preset by name.

        Args:
            name: Preset name

        Returns:
            Preset overrides dict, or None if not found
        """
        return cls._override_presets.get(name)

    @classmethod
    def list_presets(cls) -> List[str]:
        """List all registered preset names.

        Returns:
            List of preset names
        """
        return list(cls._override_presets.keys())

    def _validate_config_overrides(self, overrides: Dict[str, Any] | None) -> None:
        """Validate that config override fields are supported.

        Args:
            overrides: Dictionary of config overrides to validate

        Raises:
            ValueError: If overrides contains unsupported fields
        """
        if not overrides:
            return

        # Allow "preset" as a special key for named presets
        allowed = self.ALLOWED_CONFIG_OVERRIDES | {"preset"}
        invalid = set(overrides.keys()) - allowed
        if invalid:
            raise ValueError(
                f"Unsupported config overrides: {invalid}. "
                f"Allowed fields: {self.ALLOWED_CONFIG_OVERRIDES}"
            )

    def _expand_preset(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        """Expand preset reference to actual override values.

        If overrides contains a 'preset' key, replaces it with the
        registered preset values. Explicit overrides take precedence
        over preset values.

        Args:
            overrides: Override dict that may contain a preset reference

        Returns:
            Expanded overrides dict

        Raises:
            ValueError: If preset is not registered
        """
        if "preset" not in overrides:
            return overrides

        preset_name = overrides["preset"]
        preset_values = self.get_preset(preset_name)
        if preset_values is None:
            raise ValueError(
                f"Unknown preset: '{preset_name}'. Available presets: {self.list_presets()}"
            )

        # Preset values as base, explicit overrides take precedence
        expanded = preset_values.copy()
        for key, value in overrides.items():
            if key != "preset":
                expanded[key] = value

        return expanded

    def _merge_options(
        self, base_options: Dict[str, Any], override_options: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Deep merge options dicts.

        Args:
            base_options: Base options from config
            override_options: Override options to merge

        Returns:
            Merged options dict
        """
        merged = base_options.copy()
        merged.update(override_options)
        return merged

    def _notify_override_callbacks(
        self, overrides: Dict[str, Any], runtime_config: LLMConfig
    ) -> None:
        """Notify registered callbacks about applied overrides.

        Args:
            overrides: The overrides that were applied
            runtime_config: The resulting runtime config
        """
        for callback in self._override_callbacks:
            try:
                callback(self, overrides, runtime_config)
            except Exception:
                # Don't let callback errors break the main flow
                pass

    if TYPE_CHECKING:
        # Supplied by ``LLMProvider``, which every concrete provider mixes in.
        sent_config_fields: ClassVar[frozenset[str]]

        def _check_wire_kwargs(
            self, config: LLMConfig, extra: Mapping[str, Any] | None
        ) -> Dict[str, Any]: ...

        def unsent_config_fields(self, values: Mapping[str, Any]) -> list[str]: ...

    def _resolve_call(
        self,
        config_overrides: Dict[str, Any] | None,
        kwargs: Mapping[str, Any],
    ) -> _ResolvedCall:
        """Resolve a call's settings: its ``config_overrides`` and its keywords.

        The one way a keyword to ``complete`` / ``stream_complete`` is given
        meaning, on every provider:

        - A keyword that names a config field (any key in
          :attr:`ALLOWED_CONFIG_OVERRIDES`) is a per-call override. It is
          merged with *config_overrides* and applied through
          :meth:`_get_runtime_config`, so validation, presets, the ``options``
          merge and the override callbacks treat it exactly as an override.
          ``response_format`` is decided by type: a string is the config field;
          a dict is OpenAI's own parameter.
        - Every other keyword must be one this provider can send
          (``_placeable_wire_kwargs``); it is returned for the builder to
          place, and any other is refused by name before a request.

        Args:
            config_overrides: The call's ``config_overrides``.
            kwargs: The call's other keywords.

        Returns:
            The runtime config, and the keywords to place on the wire.

        Raises:
            ValidationError: A keyword and a ``config_overrides`` entry give
                one field two values, or a keyword is one this provider cannot
                send.
        """
        overrides = config_overrides
        wire: Dict[str, Any] = {}
        field_kwargs: Dict[str, Any] = {}
        fields = self.ALLOWED_CONFIG_OVERRIDES | {"preset"}
        for key, value in kwargs.items():
            if _is_config_field_kwarg(key, value, fields):
                field_kwargs[key] = value
            else:
                wire[key] = value
        if field_kwargs:
            merged = dict(config_overrides or {})
            for key, value in field_kwargs.items():
                if key in merged and merged[key] != value:
                    raise ValidationError(
                        f"{key!r} is given twice with different values: {value!r} as a "
                        f"keyword and {merged[key]!r} in config_overrides. Give it once."
                    )
                merged[key] = value
            overrides = merged
        config = self._get_runtime_config(overrides)
        if overrides:
            unsent = self.unsent_config_fields(self._expand_preset(overrides))
            if unsent:
                sent = sorted(self.sent_config_fields)
                raise ValidationError(
                    f"{type(self).__name__} does not send {', '.join(unsent)}, so this "
                    f"call's value would be ignored. Of the generation settings it "
                    f"sends: {', '.join(sent) or 'none'}."
                )
        return _ResolvedCall(config, self._check_wire_kwargs(config, wire))

    def _get_runtime_config(self, config_overrides: Dict[str, Any] | None = None) -> LLMConfig:
        """Get runtime config, applying overrides if provided.

        Supports:
        - Direct field overrides (model, temperature, etc.)
        - Named presets via 'preset' key
        - Deep merging of 'options' dict
        - Override callback notifications for logging/metrics

        Args:
            config_overrides: Optional overrides to apply

        Returns:
            LLMConfig to use for this request (original or cloned with overrides)
        """
        if not config_overrides:
            return self.config

        self._validate_config_overrides(config_overrides)

        # Expand preset if present
        expanded = self._expand_preset(config_overrides)

        # Handle options merging specially
        if "options" in expanded and self.config.options:
            expanded["options"] = self._merge_options(
                self.config.options,
                expanded["options"],
            )

        runtime_config = self.config.clone(**expanded)

        # Notify callbacks
        self._notify_override_callbacks(config_overrides, runtime_config)

        return runtime_config


class AsyncLLMProvider(LLMProvider, ConfigOverrideMixin):
    """Async LLM provider interface.

    A provider's client belongs to the event loop it was opened on.
    :meth:`initialize` opens it once per loop, through :meth:`_open_client`,
    and it is closed by :meth:`close` or as its loop shuts down.
    """

    # The loop the open client belongs to, a start under way, and the hook
    # that closes the client as its loop shuts down.
    _client_loop: asyncio.AbstractEventLoop | None = None
    _starting: asyncio.Task[None] | None = None
    _shutdown: LoopShutdownHook | None = None

    @property
    def is_initialized(self) -> bool:
        """Whether the provider is started, on a loop that has not closed.

        A client whose loop was closed without shutting down can no longer
        be used, so a provider holding one is not started: the next
        :meth:`initialize` opens another.
        """
        loop = self._client_loop
        return self._is_initialized and (loop is None or not loop.is_closed())

    @abstractmethod
    async def complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate completion asynchronously.

        Primary method for getting LLM responses. Accepts either a simple
        string prompt or a list of LLMMessage objects for multi-turn
        conversations. This is the recommended async method for most use cases.

        Args:
            messages: Either a single string prompt or a list of LLMMessage
                objects for multi-turn conversations.
            config_overrides: Optional dict to override config fields for this
                request only: any field in ``ALLOWED_CONFIG_OVERRIDES``, such as
                ``model``, ``temperature`` or ``response_schema``. The original
                config is not modified.
            tools: Optional list of Tool objects available for this completion.
                Each tool should have ``name``, ``description``, and ``schema``
                attributes. When provided, the LLM may return tool calls in the
                response. Providers that do not support tools will raise
                ``ToolsNotSupportedError``.
            **kwargs: The same meaning on every provider
                (:meth:`_resolve_call`):

                - A keyword naming a config field (any key in
                  ``ALLOWED_CONFIG_OVERRIDES``: ``temperature``, ``max_tokens``,
                  ``top_p``, ``stop_sequences``, ...) is a per-call override,
                  applied exactly as the same key in *config_overrides*. Giving
                  one field two different values, here and there, is refused.
                  ``response_format`` is decided by type: a string is the
                  config field; a dict is OpenAI's own parameter.
                - Any other keyword is sent where the vendor's API takes it
                  (``user`` on OpenAI, ``metadata`` on Anthropic,
                  ``additionalModelRequestFields`` on Bedrock, ``keep_alive``
                  on Ollama), or refused by name before any request.

        Returns:
            LLMResponse containing generated content, usage stats, and metadata

        Raises:
            ValueError: If messages format is invalid or config_overrides contains
                unsupported fields
            ValidationError: A keyword is one this provider cannot send, or a
                keyword and *config_overrides* give one field two values.
            ConnectionError: If API connection fails
            TimeoutError: If request exceeds timeout

        Example:
            ```python
            from dataknobs_llm import create_llm_provider
            from dataknobs_llm.llm.base import LLMMessage

            llm = create_llm_provider("openai", model="gpt-4")

            # Simple string prompt
            response = await llm.complete("What is Python?")
            print(response.content)
            # => "Python is a high-level programming language..."

            # With config overrides (switch model per-request)
            response = await llm.complete(
                "Write a haiku about coding",
                config_overrides={"model": "gpt-4-turbo", "temperature": 0.9}
            )

            # Multi-turn conversation
            messages = [
                LLMMessage(role="system", content="You are a helpful tutor"),
                LLMMessage(role="user", content="Explain recursion"),
                LLMMessage(role="assistant", content="Recursion is when..."),
                LLMMessage(role="user", content="Can you give an example?")
            ]
            response = await llm.complete(messages)

            # Check token usage
            print(f"Tokens: {response.usage['total_tokens']}")
            print(f"Cost: ${response.cost_usd:.4f}")
            ```

        See Also:
            stream_complete: Streaming version
            render_and_complete: Complete with prompt rendering
        """
        pass

    async def render_and_complete(
        self,
        prompt_name: str,
        params: Dict[str, Any] | None = None,
        prompt_type: str = "user",
        index: int = 0,
        include_rag: bool = True,
        **llm_kwargs: Any,
    ) -> LLMResponse:
        """Render prompt from library and execute LLM completion.

        This is a convenience method for one-off interactions that combines
        prompt rendering with LLM execution. For multi-turn conversations,
        use ConversationManager instead.

        Args:
            prompt_name: Name of prompt in library
            params: Parameters for template rendering
            prompt_type: Type of prompt ("system", "user", or "both")
            index: Prompt variant index (for user prompts)
            include_rag: Whether to execute RAG searches
            **llm_kwargs: Additional arguments passed to complete()

        Returns:
            LLM response

        Raises:
            ValueError: If prompt_builder not configured or invalid prompt_type
            TypeError: If prompt_builder is not AsyncPromptBuilder

        Example:
            >>> llm = OpenAIProvider(config, prompt_builder=builder)
            >>> result = await llm.render_and_complete(
            ...     "analyze_code",
            ...     params={"code": code, "language": "python"}
            ... )
        """
        # Validate
        from dataknobs_llm.prompts import AsyncPromptBuilder

        self._validate_prompt_builder(AsyncPromptBuilder)
        self._validate_render_params(prompt_type)

        # Render messages
        messages = await self._render_messages(prompt_name, params, prompt_type, index, include_rag)

        # Execute LLM
        return await self.complete(messages, **llm_kwargs)

    async def render_and_stream(
        self,
        prompt_name: str,
        params: Dict[str, Any] | None = None,
        prompt_type: str = "user",
        index: int = 0,
        include_rag: bool = True,
        **llm_kwargs: Any,
    ) -> AsyncIterator[LLMStreamResponse]:
        """Render prompt and stream LLM response.

        Same as render_and_complete() but returns streaming response.

        Args:
            prompt_name: Name of prompt in library
            params: Parameters for template rendering
            prompt_type: Type of prompt ("system", "user", or "both")
            index: Prompt variant index
            include_rag: Whether to execute RAG searches
            **llm_kwargs: Additional arguments passed to stream_complete()

        Yields:
            Streaming response chunks

        Raises:
            ValueError: If prompt_builder not configured or invalid prompt_type
            TypeError: If prompt_builder is not AsyncPromptBuilder

        Example:
            >>> async for chunk in llm.render_and_stream("analyze_code", params={"code": code}):
            ...     print(chunk.delta, end="")
        """
        # Validate
        from dataknobs_llm.prompts import AsyncPromptBuilder

        self._validate_prompt_builder(AsyncPromptBuilder)
        self._validate_render_params(prompt_type)

        # Render messages
        messages = await self._render_messages(prompt_name, params, prompt_type, index, include_rag)

        # Stream LLM response
        async for chunk in self.stream_complete(messages, **llm_kwargs):
            yield chunk

    async def _render_messages(
        self,
        prompt_name: str,
        params: Dict[str, Any] | None,
        prompt_type: str,
        index: int,
        include_rag: bool,
    ) -> List[LLMMessage]:
        """Render messages from prompt library (async version).

        Args:
            prompt_name: Name of prompt in library
            params: Parameters for template rendering
            prompt_type: Type of prompt ("system", "user", or "both")
            index: Prompt variant index
            include_rag: Whether to execute RAG searches

        Returns:
            List of rendered LLM messages
        """
        from dataknobs_llm.prompts import AsyncPromptBuilder

        builder: AsyncPromptBuilder = self.prompt_builder  # type: ignore

        messages: List[LLMMessage] = []
        params = params or {}

        if prompt_type in ("system", "both"):
            result = await builder.render_system_prompt(
                prompt_name, params=params, include_rag=include_rag
            )
            messages.append(LLMMessage(role="system", content=result.content))

        if prompt_type in ("user", "both"):
            result = await builder.render_user_prompt(
                prompt_name, index=index, params=params, include_rag=include_rag
            )
            messages.append(LLMMessage(role="user", content=result.content))

        return messages

    # Declared ``def`` returning an iterator, not ``async def``, because every
    # implementation is an async *generator* --- so calling it returns the
    # iterator directly and the caller writes ``async for`` with no ``await``.
    # As ``async def`` with a ``pass`` body it was read as a coroutine, which
    # contradicted all seven providers, and mypy told each of the 81 correct
    # call sites to add an ``await`` that raises at runtime. The sync sibling
    # below has always been spelled this way.
    @abstractmethod
    def stream_complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[LLMStreamResponse]:
        r"""Generate streaming completion asynchronously.

        Streams response chunks as they are generated, enabling real-time
        display of LLM output. Each chunk contains incremental content
        (delta), and the final chunk includes usage statistics and any
        tool calls requested by the model.

        Args:
            messages: Either a single string prompt or list of LLMMessage objects
            config_overrides: Optional dict to override config fields for this
                request only: any field in ``ALLOWED_CONFIG_OVERRIDES``, such as
                ``model``, ``temperature`` or ``response_schema``. The original
                config is not modified.
            tools: Optional list of Tool objects available for this completion.
            **kwargs: Provider-specific parameters (same as complete())

        Yields:
            LLMStreamResponse chunks containing incremental content. The final
            chunk has is_final=True and includes finish_reason and usage stats.

        Raises:
            ValueError: If messages format is invalid or config_overrides contains
                unsupported fields
            ConnectionError: If API connection fails
            TimeoutError: If request exceeds timeout

        Example:
            ```python
            from dataknobs_llm import create_llm_provider

            llm = create_llm_provider("openai", model="gpt-4")

            # Stream and display in real-time
            async for chunk in llm.stream_complete("Tell me a story"):
                print(chunk.delta, end="", flush=True)

                if chunk.is_final:
                    print(f"\n\nFinished: {chunk.finish_reason}")
                    print(f"Total tokens: {chunk.usage['total_tokens']}")

            # Stream with config overrides
            async for chunk in llm.stream_complete(
                "Write a poem",
                config_overrides={"model": "gpt-4-turbo", "temperature": 1.0}
            ):
                print(chunk.delta, end="", flush=True)

            # Accumulate full response
            full_text = ""
            chunk_count = 0

            async for chunk in llm.stream_complete("Explain quantum computing"):
                full_text += chunk.delta
                chunk_count += 1

            print(f"Received {chunk_count} chunks")
            print(f"Total length: {len(full_text)} characters")
            ```

        See Also:
            complete: Non-streaming version
            render_and_stream: Stream with prompt rendering
            LLMStreamResponse: Chunk data structure
        """
        pass

    @abstractmethod
    async def embed(
        self, texts: Union[str, List[str]], **kwargs: Any
    ) -> Union[List[float], List[List[float]]]:
        """Generate embeddings asynchronously.

        Converts text into dense vector representations for semantic search,
        clustering, and similarity comparison. Returns high-dimensional
        vectors (typically 768-1536 dimensions depending on model).

        Args:
            texts: Single text string or list of texts to embed
            **kwargs: Provider-specific parameters:
                - model (str): Embedding model override
                - dimensions (int): The width the vectors should be,
                  overriding ``LLMConfig.dimensions`` for this call. Honored
                  or refused, never ignored: a provider whose model accepts a
                  width parameter forwards it (ask
                  ``ModelCapability.EMBEDDING_DIMENSIONS`` to find out before
                  calling), and one whose model has a fixed width raises
                  ``ValueError`` when what came back is not what was asked
                  for. Omit it, and nothing about width is sent or checked.

        Returns:
            Single embedding vector (List[float]) if input is a string,
            or list of vectors (List[List[float]]) if input is a list

        A text longer than the model's window is refused or truncated as
        ``LLMConfig.embedding_overflow`` says, and never silently either way:
        refused with :class:`~dataknobs_llm.exceptions.ContextLengthExceededError`
        by default, or truncated and reported by position under
        ``"truncate"`` on a provider that can do it. A provider that cannot
        refuses the setting itself, by name, before sending anything. The
        report is made when the vector is computed: a cache that serves it
        again keeps it apart from an uncut one, and does not report it twice.

        Raises:
            ValueError: If texts is empty or invalid
            ConnectionError: If API connection fails
            ContextLengthExceededError: A text is longer than the model's
                window and the policy is ``"refuse"``.
            ValidationError: The configured ``embedding_overflow`` is one this
                provider cannot carry out.

        Example:
            ```python
            from dataknobs_llm import create_llm_provider
            import numpy as np

            # Create embedding provider
            llm = create_llm_provider(
                "openai",
                model="text-embedding-ada-002"
            )

            # Single text embedding
            embedding = await llm.embed("What is machine learning?")
            print(f"Dimensions: {len(embedding)}")
            # => Dimensions: 1536

            # Batch embedding
            texts = [
                "Python is a programming language",
                "JavaScript is used for web development",
                "Machine learning uses statistical methods"
            ]
            embeddings = await llm.embed(texts)
            print(f"Generated {len(embeddings)} embeddings")

            # Compute similarity
            def cosine_similarity(v1, v2):
                return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

            query_emb = await llm.embed("Tell me about ML")
            similarities = [
                cosine_similarity(query_emb, emb)
                for emb in embeddings
            ]
            most_similar_idx = np.argmax(similarities)
            print(f"Most similar: {texts[most_similar_idx]}")
            # => Most similar: Machine learning uses statistical methods
            ```

        See Also:
            complete: Text generation method
            dataknobs_data.vector.stores.VectorStoreFactory: Persisting the
                vectors this returns. Named rather than demonstrated: an
                example of another package's API in this docstring is one
                nothing here compiles or tests, and the one that used to sit
                below had drifted into three separate errors.
        """
        pass

    def __enter__(self) -> NoReturn:
        """Prevent sync context manager usage on async providers."""
        raise TypeError("Use 'async with' for AsyncLLMProvider, not 'with'")

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        """Sync exit — unreachable since __enter__ raises."""

    # ``LLMProvider`` declares this pair sync, so the async subtree contradicts
    # its own base and is not substitutable for it. Suppressed rather than
    # fixed: resolving it means moving ``initialize``/``close`` (and the sync
    # context manager that calls them) down into ``SyncLLMProvider``, which
    # changes what the public ABC guarantees to anyone subclassing it directly.
    # That is a contract change needing consumer verification, not a type pass.
    # Unlike ``stream_complete`` above --- where all seven implementations
    # disagreed with the base, so the base was provably the wrong one --- the
    # base is coherent here for the sync subtree, and which side gives way is a
    # design decision. The ceiling falls by two for this reason rather than
    # because the code improved.
    async def initialize(self) -> None:  # type: ignore[override]
        """Open the provider's client on the running event loop.

        Once per loop. A provider already started on this loop is left as it
        is, and a caller arriving while a start is under way waits for that
        start, and gets its error if it fails; the next call starts again.
        The client is closed by :meth:`close`, or as its loop shuts down,
        after which the provider can be started on another loop.

        A provider builds its client in :meth:`_open_client`, not here. One
        that overrides this method instead opens a client each time it is
        called, as every provider used to.

        Raises:
            ConcurrencyError: The client is open, or opening, on another event
                loop that is still running. A provider holds one client, so it
                serves one loop at a time.
        """
        loop = asyncio.get_running_loop()
        starting = self._starting
        if starting is not None and starting.get_loop() is loop:
            await asyncio.shield(starting)
            return
        if self._is_initialized and self._client_loop is loop:
            return
        self._let_go_of_another_loops_client()
        task = loop.create_task(self._start())
        # Read when nobody is left to await it, so it is not reported as lost
        task.add_done_callback(_read_outcome)
        self._starting = task
        await asyncio.shield(task)

    async def _start(self) -> None:
        """Open the client, and close it as its loop shuts down."""
        try:
            await self._open_client()
            self._client_loop = asyncio.get_running_loop()
            self._is_initialized = True
            self._shutdown = await at_loop_shutdown(self._close_as_loop_ends)
        finally:
            if self._starting is asyncio.current_task():
                self._starting = None

    def _let_go_of_another_loops_client(self) -> None:
        """Forget a client opened on another loop, which only that loop can close.

        Raises:
            ConcurrencyError: That loop is still running.
        """
        starting = self._starting
        if starting is not None and not starting.get_loop().is_closed():
            raise ConcurrencyError(
                f"{type(self).__name__} is starting on another event loop; "
                "a provider serves one loop at a time"
            )
        other = self._client_loop
        if other is None or not self._is_initialized:
            return
        if other.is_running():
            raise ConcurrencyError(
                f"{type(self).__name__} is open on another event loop that is still "
                "running; a provider serves one loop at a time"
            )
        logger.warning(
            "The client of %s was not closed: its event loop was %s",
            type(self).__name__,
            "closed without shutting down its asynchronous generators"
            if other.is_closed()
            else "stopped without being closed",
        )
        if self._shutdown is not None:
            self._shutdown.cancel()
            self._shutdown = None
        self._client_loop = None
        self._is_initialized = False

    async def _open_client(self) -> None:
        """Open the client requests are sent through (hook).

        Called by :meth:`initialize`, once per event loop. A provider that
        refuses its server (:meth:`_check_start`) does so here. Default:
        nothing to open.
        """

    async def _close_as_loop_ends(self) -> None:
        self._shutdown = None
        await self.close()

    async def _check_start(self) -> None:
        """Refuse to start when the server itself is not allowed.

        Called in ``initialize``, once the server's address is known, so that a
        provider outside ``allowed_destinations`` fails there and not at its
        first request. A route that is not known yet is left to the request: an
        Ollama server's listing has not been read.

        Raises:
            DestinationNotAllowedError: After closing the client.
        """
        if self.config.allowed_destinations is None:
            return
        route = self.get_route()
        if route is None:
            server = self.get_server_info()
            route = (server.host,) if server is not None and server.host else ()
        try:
            self._check_hops(self.config.model, route)
        except DestinationNotAllowedError:
            await self._close_client()
            raise

    async def _check_route(self, model: str | None = None) -> None:
        """Refuse a request for *model* unless every host it reaches is allowed.

        Each method that sends awaits this after its last other ``await`` and
        before the request. A route that is not known is read again first, where
        the provider can (:meth:`_reread_route`).

        Raises:
            DestinationNotAllowedError: As :meth:`_check_destinations`.
        """
        if self.config.allowed_destinations is None:
            return
        if self.get_route(model) is None:
            await self._reread_route()
        self._check_destinations(model)

    async def _reread_route(self) -> None:
        """Read again what :meth:`get_route` answers from (hook).

        Called when a route is not known and a limit is set. A provider whose
        answer comes from its server asks again, and bounds how often.
        Default: nothing to ask.
        """

    async def refresh_model_metadata(self) -> None:
        """Re-read every live source of model metadata now, ignoring its TTL.

        A provider whose profile has a live source (Ollama's ``/api/tags`` and
        ``/api/show``, Anthropic's Models API, Bedrock's opt-in account
        catalog) polls it here, so the accessors that read the profile
        (:meth:`get_model_build`, :meth:`get_constraints`, ...) answer as of
        now. A provider with none does nothing, which is this default.

        Best-effort and never raises: a failed poll leaves the last known
        values in place. A source switched off in configuration stays off.
        """

    async def close(self) -> None:  # type: ignore[override]
        """Close provider, cancelling in-flight requests.

        Safe to call multiple times (idempotent). Cancels any tracked
        in-flight requests before closing the underlying HTTP client. A
        start under way on this loop is let finish first, so the client it
        opens is closed here rather than left open after this returns.
        """
        if self._is_closing:
            return
        self._is_closing = True

        starting = self._starting
        if (
            starting is not None
            and starting is not asyncio.current_task()  # closed by its own start
            and starting.get_loop() is asyncio.get_running_loop()
        ):
            # Waited for, not cancelled: its callers get the start's outcome,
            # and nothing is left half-open. ``wait`` does not cancel it if
            # this caller is cancelled.
            try:
                await asyncio.wait({starting})
            except BaseException:
                self._is_closing = False
                raise

        # Cancel in-flight requests
        if self._in_flight:
            logger.info("Cancelling %d in-flight requests", len(self._in_flight))
            for task in self._in_flight:
                task.cancel()
            await asyncio.gather(*self._in_flight, return_exceptions=True)
            self._in_flight.clear()

        # Closed now, so not again as its loop shuts down
        if self._shutdown is not None:
            self._shutdown.cancel()
            self._shutdown = None

        try:
            # Close the HTTP client (subclass hook)
            await self._close_client()
        finally:
            self._client_loop = None
            self._is_initialized = False
            self._is_closing = False

    async def _close_client(self) -> None:
        """Close the underlying HTTP client.

        Override in subclasses to close provider-specific HTTP clients.
        The base implementation is a no-op.
        """

    async def _tracked_call(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """Execute a coroutine while tracking it as in-flight.

        Args:
            coro: The coroutine to execute.

        Returns:
            The coroutine's return value.
        """
        task = asyncio.current_task()
        if task:
            self._in_flight.add(task)
        try:
            return await coro
        finally:
            if task:
                self._in_flight.discard(task)

    async def __aenter__(self) -> Self:
        """Async context manager entry."""
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        """Async context manager exit."""
        await self.close()


class SyncLLMProvider(LLMProvider, ConfigOverrideMixin):
    """Synchronous LLM provider interface."""

    @abstractmethod
    def complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate completion synchronously.

        Args:
            messages: Input messages or prompt
            config_overrides: Optional dict to override config fields for this
                request only: any field in ``ALLOWED_CONFIG_OVERRIDES``, such as
                ``model``, ``temperature`` or ``response_schema``. The original
                config is not modified.
            tools: Optional list of Tool objects available for this completion.
            **kwargs: As in :meth:`AsyncLLMProvider.complete`.

        Returns:
            LLM response
        """
        pass

    def render_and_complete(
        self,
        prompt_name: str,
        params: Dict[str, Any] | None = None,
        prompt_type: str = "user",
        index: int = 0,
        include_rag: bool = True,
        **llm_kwargs: Any,
    ) -> LLMResponse:
        """Render prompt from library and execute LLM completion.

        This is a convenience method for one-off interactions that combines
        prompt rendering with LLM execution. For multi-turn conversations,
        use ConversationManager instead.

        Args:
            prompt_name: Name of prompt in library
            params: Parameters for template rendering
            prompt_type: Type of prompt ("system", "user", or "both")
            index: Prompt variant index (for user prompts)
            include_rag: Whether to execute RAG searches
            **llm_kwargs: Additional arguments passed to complete()

        Returns:
            LLM response

        Raises:
            ValueError: If prompt_builder not configured or invalid prompt_type
            TypeError: If prompt_builder is not PromptBuilder

        Example:
            >>> llm = SyncOpenAIProvider(config, prompt_builder=builder)
            >>> result = llm.render_and_complete(
            ...     "analyze_code",
            ...     params={"code": code, "language": "python"}
            ... )
        """
        # Validate
        from dataknobs_llm.prompts import PromptBuilder

        self._validate_prompt_builder(PromptBuilder)
        self._validate_render_params(prompt_type)

        # Render messages
        messages = self._render_messages(prompt_name, params, prompt_type, index, include_rag)

        # Execute LLM
        return self.complete(messages, **llm_kwargs)

    def render_and_stream(
        self,
        prompt_name: str,
        params: Dict[str, Any] | None = None,
        prompt_type: str = "user",
        index: int = 0,
        include_rag: bool = True,
        **llm_kwargs: Any,
    ) -> Iterator[LLMStreamResponse]:
        """Render prompt and stream LLM response.

        Same as render_and_complete() but returns streaming response.

        Args:
            prompt_name: Name of prompt in library
            params: Parameters for template rendering
            prompt_type: Type of prompt ("system", "user", or "both")
            index: Prompt variant index
            include_rag: Whether to execute RAG searches
            **llm_kwargs: Additional arguments passed to stream_complete()

        Yields:
            Streaming response chunks

        Raises:
            ValueError: If prompt_builder not configured or invalid prompt_type
            TypeError: If prompt_builder is not PromptBuilder

        Example:
            >>> for chunk in llm.render_and_stream("analyze_code", params={"code": code}):
            ...     print(chunk.delta, end="")
        """
        # Validate
        from dataknobs_llm.prompts import PromptBuilder

        self._validate_prompt_builder(PromptBuilder)
        self._validate_render_params(prompt_type)

        # Render messages
        messages = self._render_messages(prompt_name, params, prompt_type, index, include_rag)

        # Stream LLM response
        for chunk in self.stream_complete(messages, **llm_kwargs):
            yield chunk

    def _render_messages(
        self,
        prompt_name: str,
        params: Dict[str, Any] | None,
        prompt_type: str,
        index: int,
        include_rag: bool,
    ) -> List[LLMMessage]:
        """Render messages from prompt library (sync version).

        Args:
            prompt_name: Name of prompt in library
            params: Parameters for template rendering
            prompt_type: Type of prompt ("system", "user", or "both")
            index: Prompt variant index
            include_rag: Whether to execute RAG searches

        Returns:
            List of rendered LLM messages
        """
        from dataknobs_llm.prompts import PromptBuilder

        builder: PromptBuilder = self.prompt_builder  # type: ignore

        messages: List[LLMMessage] = []
        params = params or {}

        if prompt_type in ("system", "both"):
            result = builder.render_system_prompt(
                prompt_name, params=params, include_rag=include_rag
            )
            messages.append(LLMMessage(role="system", content=result.content))

        if prompt_type in ("user", "both"):
            result = builder.render_user_prompt(
                prompt_name, index=index, params=params, include_rag=include_rag
            )
            messages.append(LLMMessage(role="user", content=result.content))

        return messages

    @abstractmethod
    def stream_complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> Iterator[LLMStreamResponse]:
        """Generate streaming completion synchronously.

        Args:
            messages: Input messages or prompt
            config_overrides: Optional dict to override config fields for this
                request only: any field in ``ALLOWED_CONFIG_OVERRIDES``, such as
                ``model``, ``temperature`` or ``response_schema``. The original
                config is not modified.
            tools: Optional list of Tool objects available for this completion.
            **kwargs: As in :meth:`AsyncLLMProvider.complete`.

        Yields:
            Streaming response chunks
        """
        pass

    @abstractmethod
    def embed(
        self, texts: Union[str, List[str]], **kwargs: Any
    ) -> Union[List[float], List[List[float]]]:
        """Generate embeddings synchronously.

        Args:
            texts: Input text(s)
            **kwargs: Provider-specific parameters:
                - model (str): Embedding model override
                - dimensions (int): The width the vectors should be,
                  overriding ``LLMConfig.dimensions`` for this call. Read
                  through :meth:`LLMProvider._requested_embedding_dimensions`
                  and checked with
                  :meth:`LLMProvider._check_embedding_width`, exactly as on
                  the async side -- both helpers are on the shared base, so a
                  sync implementation honors or refuses a stated width by the
                  same rule rather than by a second one.

        Returns:
            Embedding vector(s)

        A text longer than the model's window is refused or truncated as
        ``LLMConfig.embedding_overflow`` says, by the same rule as the async
        side: call :meth:`LLMProvider.embedding_overflow_policy` first, before
        any request, and report each cut through
        :meth:`LLMProvider._warn_embedding_truncated`. Both are on the shared
        base, so a sync implementation honours or refuses the policy as an
        async one does.

        Raises:
            ContextLengthExceededError: A text is longer than the model's
                window and the policy is ``"refuse"``.
            ValidationError: The configured ``embedding_overflow`` is one this
                provider cannot carry out.
        """
        pass

    def initialize(self) -> None:
        """Initialize the sync LLM client."""
        self._is_initialized = True

    def refresh_model_metadata(self) -> None:
        """Re-read every live source of model metadata now, ignoring its TTL.

        The synchronous form of :meth:`AsyncLLMProvider.refresh_model_metadata`.
        A provider with no live source does nothing, which is this default.
        Best-effort and never raises.
        """

    def close(self) -> None:
        """Close the sync LLM client.

        Safe to call multiple times (idempotent). Calls ``_close_client()``
        for subclass-specific resource cleanup.
        """
        if self._is_closing:
            return
        self._is_closing = True
        self._close_client()
        self._is_initialized = False
        self._is_closing = False

    def _close_client(self) -> None:
        """Close the underlying HTTP client.

        Override in subclasses to close provider-specific HTTP clients.
        The base implementation is a no-op.
        """


class LLMAdapter(ABC):
    """Base adapter for converting between different LLM formats.

    Adapters translate between the standard dataknobs LLM format
    (LLMMessage, LLMResponse, LLMConfig) and provider-specific formats
    (OpenAI, Anthropic, etc.). Providers with complex multi-format APIs
    (OpenAI, Anthropic, Ollama) have corresponding adapters. Simpler
    providers (EchoProvider, HuggingFaceProvider) do not require adapters.

    This enables provider-agnostic code that works across different
    LLM APIs without modification.

    Example:
        ```python
        from dataknobs_llm.llm.base import LLMAdapter, LLMMessage, LLMResponse
        from typing import Any, List, Dict

        class MyProviderAdapter(LLMAdapter):
            \"\"\"Adapter for custom LLM provider.\"\"\"

            def adapt_messages(
                self,
                messages: List[LLMMessage],
                system_prompt: str | None = None,
            ) -> List[Dict[str, str]]:
                \"\"\"Convert to provider format.\"\"\"
                return [
                    {"role": msg.role, "content": msg.content}
                    for msg in messages
                ]

            def adapt_response(
                self,
                response: Any
            ) -> LLMResponse:
                \"\"\"Convert from provider format.\"\"\"
                return LLMResponse(
                    content=response["text"],
                    model=response["model_id"],
                    usage={
                        "total_tokens": response["tokens_used"]
                    }
                )

            def adapt_config(
                self,
                config: LLMConfig
            ) -> Dict[str, Any]:
                \"\"\"Convert config to provider format.\"\"\"
                return {
                    "model_name": config.model,
                    "temp": config.temperature,
                    "max_length": config.max_tokens
                }

            def adapt_tools(
                self,
                tools: list[Any]
            ) -> list[Dict[str, Any]]:
                \"\"\"Convert tools to provider format.\"\"\"
                return [
                    {"name": t.name, "schema": t.schema}
                    for t in tools
                ]

        # Use adapter in provider
        adapter = MyProviderAdapter()
        provider_messages = adapter.adapt_messages(
            messages, system_prompt="You are helpful.",
        )
        ```

    See Also:
        LLMProvider: Base provider interface
        dataknobs_llm.llm.providers.OpenAIAdapter: Example implementation
    """

    @abstractmethod
    def adapt_messages(
        self,
        messages: List[LLMMessage],
        system_prompt: str | None = None,
    ) -> Any:
        """Adapt messages to provider format.

        Args:
            messages: Standard LLMMessage list
            system_prompt: Optional system prompt from provider config.
                Providers that require system content as a separate API
                parameter (e.g. Anthropic) merge this with any system
                messages found in the list. Other providers may ignore it.

        Returns:
            Provider-specific message format
        """
        pass

    @abstractmethod
    def adapt_response(self, response: Any) -> LLMResponse:
        """Adapt provider response to standard format.

        Args:
            response: Provider-specific response object

        Returns:
            Standard LLMResponse
        """
        pass

    @abstractmethod
    def adapt_config(self, config: LLMConfig) -> Dict[str, Any]:
        """Adapt configuration to provider format.

        Args:
            config: Standard LLMConfig

        Returns:
            Provider-specific config dict
        """
        pass

    @abstractmethod
    def adapt_tools(self, tools: list[Any]) -> list[Dict[str, Any]]:
        """Adapt Tool objects to provider-specific tool format.

        Args:
            tools: List of Tool objects with ``name``, ``description``,
                and ``schema`` attributes.

        Returns:
            Provider-specific tool definitions.
        """
        pass

    @staticmethod
    def tool_call_parameters(tool_name: str, raw: Any) -> Dict[str, Any]:
        """Normalize a provider's raw tool-call arguments into a mapping.

        :attr:`ToolCall.parameters` is declared ``Dict[str, Any]`` and every
        consumer splats it (``tool.execute(**tool_call.parameters)``), so a
        non-mapping there is a ``TypeError`` raised at the call site, a long
        way from the parse that produced it. Nothing enforces the declared
        type, so the shape is settled here instead: providers disagree about
        the wire form -- OpenAI sends a JSON string, Ollama and the
        Claude family send an object -- and a model can emit the other one.

        Args:
            tool_name: Name of the tool being called, used in the error.
            raw: Whatever the provider put in the arguments slot: a mapping, a
                JSON-encoded string, or nothing at all.

        Returns:
            The arguments as a mapping. Absent or empty arguments become
            ``{}``, which is what a tool taking none is called with.

        Raises:
            ValidationError: If the arguments are present but are not, and do
                not decode to, a JSON object. Raising reports the unusable
                tool call where it is parsed; the alternative -- substituting
                ``{}`` -- executes the tool with no arguments at all, which is
                indistinguishable from a tool that takes none.
        """
        return _normalize_tool_call_parameters(tool_name, raw)

    @classmethod
    def build_tool_calls(
        cls,
        raw_calls: Iterable[tuple[str, Any, str | None]],
    ) -> list["ToolCall"] | None:
        """Build the canonical tool-call list from a provider's raw calls.

        Every provider ends up at the same place -- a name, whatever it put in
        the arguments slot, and an optional vendor id -- so extracting those
        three from the wire format is the only part that is provider-specific.
        Doing the rest here is what keeps the answer single: a tool call is
        constructed in six places across four providers, and before this
        existed those six sites disagreed three ways about unreadable
        arguments, about whether an absent list is ``None`` or ``[]``, and one
        of them built no tool calls at all.

        Args:
            raw_calls: ``(name, raw_arguments, call_id)`` triples in the order
                the model asked for them. ``raw_arguments`` is passed to
                :meth:`tool_call_parameters`, so it may be a mapping, a
                JSON-encoded string, or nothing.

        Returns:
            The calls, or ``None`` when there are none. ``None`` rather than
            ``[]`` because :attr:`LLMResponse.tool_calls` is declared optional
            and every consumer tests it for truth; an empty list would be a
            second falsy spelling of the same thing. An empty ``call_id``
            likewise becomes ``None``, since it carries no more information
            than an absent one.

        Raises:
            ValidationError: If any call's arguments cannot be read. The turn
                fails as a whole rather than executing the readable calls and
                dropping the rest, which would look like a model that asked
                for fewer tools than it did.
        """
        calls = [
            ToolCall(
                name=name,
                parameters=cls.tool_call_parameters(name, raw_arguments),
                id=call_id or None,
            )
            for name, raw_arguments, call_id in raw_calls
        ]
        return calls or None


class LLMMiddleware(Protocol):
    """Protocol for LLM middleware.

    Middleware provides hooks to transform requests before they're sent
    to the LLM and responses before they're returned to the caller.
    Useful for logging, caching, content filtering, rate limiting, etc.

    Middleware can accept configuration as LLMConfig, dataknobs Config, or dict.

    Example:
        ```python
        from dataknobs_llm.llm.base import (
            LLMMiddleware, LLMMessage, LLMResponse, LLMConfig
        )
        from typing import List, Union, Dict, Any
        import logging

        class LoggingMiddleware:
            \"\"\"Logs all LLM requests and responses.\"\"\"

            def __init__(self):
                self.logger = logging.getLogger(__name__)

            async def process_request(
                self,
                messages: List[LLMMessage],
                config: Union[LLMConfig, Config, Dict[str, Any]]
            ) -> List[LLMMessage]:
                \"\"\"Log request before sending.\"\"\"
                self.logger.info(f"Request: {len(messages)} messages")
                for msg in messages:
                    self.logger.debug(f"  {msg.role}: {msg.content[:50]}...")
                return messages

            async def process_response(
                self,
                response: LLMResponse,
                config: Union[LLMConfig, Config, Dict[str, Any]]
            ) -> LLMResponse:
                \"\"\"Log response after receiving.\"\"\"
                self.logger.info(f"Response: {len(response.content)} chars")
                self.logger.info(f"Tokens: {response.usage['total_tokens']}")
                if response.cost_usd:
                    self.logger.info(f"Cost: ${response.cost_usd:.4f}")
                return response


        class ContentFilterMiddleware:
            \"\"\"Filters sensitive content.\"\"\"

            def __init__(self, blocked_words: List[str]):
                self.blocked_words = blocked_words

            async def process_request(
                self,
                messages: List[LLMMessage],
                config: Union[LLMConfig, Config, Dict[str, Any]]
            ) -> List[LLMMessage]:
                \"\"\"Filter input messages.\"\"\"
                filtered = []
                for msg in messages:
                    content = msg.content
                    for word in self.blocked_words:
                        content = content.replace(word, "***")
                    filtered.append(LLMMessage(
                        role=msg.role,
                        content=content,
                        name=msg.name,
                        function_call=msg.function_call,
                        metadata=msg.metadata
                    ))
                return filtered

            async def process_response(
                self,
                response: LLMResponse,
                config: Union[LLMConfig, Config, Dict[str, Any]]
            ) -> LLMResponse:
                \"\"\"Filter output.\"\"\"
                content = response.content
                for word in self.blocked_words:
                    content = content.replace(word, "***")

                from dataclasses import replace
                return replace(response, content=content)


        # Use with ConversationManager
        from dataknobs_llm.conversations import ConversationManager

        manager = await ConversationManager.create(
            llm=llm,
            prompt_builder=builder,
            middleware=[
                LoggingMiddleware(),
                ContentFilterMiddleware(["password", "secret"])
            ]
        )
        ```

    See Also:
        ConversationManager: Uses middleware for request/response processing
    """

    async def process_request(
        self, messages: List[LLMMessage], config: Union[LLMConfig, Config, Dict[str, Any]]
    ) -> List[LLMMessage]:
        """Process request before sending to LLM.

        Transform, log, validate, or filter messages before they are
        sent to the LLM provider.

        Args:
            messages: Input messages to be sent to LLM
            config: Configuration (LLMConfig, Config, or dict)

        Returns:
            Processed messages (can be modified, added to, or filtered)

        Raises:
            ValueError: If messages are invalid
        """
        ...

    async def process_response(
        self, response: LLMResponse, config: Union[LLMConfig, Config, Dict[str, Any]]
    ) -> LLMResponse:
        """Process response from LLM.

        Transform, log, validate, or filter the LLM response before
        returning to the caller.

        Args:
            response: LLM response to process
            config: Configuration (LLMConfig, Config, or dict)

        Returns:
            Processed response (can be modified)

        Raises:
            ValueError: If response is invalid
        """
        ...
