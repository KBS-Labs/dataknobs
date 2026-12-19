# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Testing utilities for dataknobs-llm.

This module provides convenience builders for creating test LLM responses,
designed for use with EchoProvider in unit and integration tests.

It also provides:
- Serialization helpers for LLMMessage/LLMResponse/ToolCall (to/from dict)
- CapturingProvider for recording real LLM interactions during test capture runs
- CapturedCall dataclass for individual captured LLM call records

Example:
    ```python
    from dataknobs_llm.llm.providers import EchoProvider
    from dataknobs_llm.testing import tool_call_response, text_response

    provider = EchoProvider({"provider": "echo", "model": "test"})
    provider.set_responses([
        tool_call_response("preview_config", {"format": "yaml"}),
        text_response("Here's your config preview!")
    ])
    ```

Capture example:
    ```python
    from dataknobs_llm.testing import CapturingProvider

    # Wrap a real provider to record all LLM calls
    capturing = CapturingProvider(real_provider, role="main")
    response = await capturing.complete(messages)

    # Inspect captured calls
    for call in capturing.captured_calls:
        print(f"Role: {call.role}, Messages: {len(call.messages)}")
    ```
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, List, Union

from .llm.base import (
    AsyncLLMProvider,
    LLMConfig,
    LLMMessage,
    LLMResponse,
    LLMStreamResponse,
    ModelCapability,
    ModelConstraints,
    ToolCall,
)
from .llm.model_profile import ModelBuild, ModelPricing, ModelThinking
from .llm.server_info import ServerInfo
from .extraction.schema_extractor import SimpleExtractionResult
from .llm.providers.echo import ErrorResponse

if TYPE_CHECKING:
    from .extraction.schema_extractor import SchemaExtractor
    from .llm.providers.echo import EchoProvider

logger = logging.getLogger(__name__)

__all__ = [
    "CallTracker",
    "CapturedCall",
    "CapturingProvider",
    "ConfigurableExtractor",
    "ErrorResponse",
    "ResponseSequenceBuilder",
    "SimpleExtractionResult",
    "extraction_response",
    "scripted_schema_extractor",
    "llm_message_from_dict",
    "llm_message_to_dict",
    "llm_response_from_dict",
    "llm_response_to_dict",
    "mock_tool_arguments",
    "multi_tool_response",
    "text_response",
    "tool_call_from_dict",
    "tool_call_response",
    "tool_call_to_dict",
]


def text_response(
    content: str,
    *,
    model: str = "test-model",
    finish_reason: str = "stop",
    truncated: bool = False,
    usage: dict[str, int] | None = None,
    metadata: dict[str, Any] | None = None,
) -> LLMResponse:
    """Create a simple text LLMResponse.

    Args:
        content: Response text content
        model: Model identifier (default: "test-model")
        finish_reason: Why generation stopped (default: "stop")
        truncated: Whether the provider cut generation off at the token budget
            (default: False). Set to script a truncated response for tests
            exercising :attr:`LLMResponse.truncated` handling.
        usage: Optional token usage dict
        metadata: Optional metadata dict

    Returns:
        LLMResponse with text content

    Example:
        >>> response = text_response("Hello, world!")
        >>> response.content
        'Hello, world!'
    """
    return LLMResponse(
        content=content,
        model=model,
        finish_reason=finish_reason,
        truncated=truncated,
        usage=usage,
        metadata=metadata or {},
    )


def tool_call_response(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    tool_id: str | None = None,
    content: str = "",
    model: str = "test-model",
    truncated: bool = False,
    additional_tools: list[tuple[str, dict[str, Any]]] | None = None,
) -> LLMResponse:
    """Create an LLMResponse with tool call(s).

    Args:
        tool_name: Name of the tool to call
        arguments: Arguments to pass to the tool (default: {})
        tool_id: Unique ID for the tool call (auto-generated if not provided)
        content: Optional text content alongside tool call
        model: Model identifier (default: "test-model")
        truncated: Whether the provider cut generation off at the token budget
            (default: False). Set to script the dangerous truncated-tool-call
            case — a well-formed-looking call with incomplete arguments.
        additional_tools: Additional tool calls as (name, args) tuples

    Returns:
        LLMResponse with tool_calls populated

    Example:
        >>> response = tool_call_response("get_weather", {"city": "NYC"})
        >>> response.tool_calls[0].name
        'get_weather'
        >>> response.tool_calls[0].parameters
        {'city': 'NYC'}

        # Multiple tool calls
        >>> response = tool_call_response(
        ...     "preview_config", {},
        ...     additional_tools=[("validate_config", {})]
        ... )
        >>> len(response.tool_calls)
        2
    """
    tools = [
        ToolCall(
            name=tool_name,
            parameters=arguments or {},
            id=tool_id or f"tc-{uuid.uuid4().hex[:8]}",
        )
    ]

    if additional_tools:
        for name, args in additional_tools:
            tools.append(
                ToolCall(
                    name=name,
                    parameters=args,
                    id=f"tc-{uuid.uuid4().hex[:8]}",
                )
            )

    return LLMResponse(
        content=content,
        model=model,
        finish_reason="tool_calls",
        truncated=truncated,
        tool_calls=tools,
    )


def _mock_scalar(schema: Dict[str, Any], seed: str, path: str) -> Any:
    """Build one deterministic value for a leaf schema node."""
    enum = schema.get("enum")
    if enum:
        # A value outside the enum is invalid against the very schema it was
        # derived from, so the enum wins over the declared type.
        digest = hashlib.sha256(f"{seed}:{path}".encode()).digest()
        return enum[digest[0] % len(enum)]

    json_type = schema.get("type", "string")
    if json_type == "string":
        return f"mock_{path.rsplit('.', 1)[-1]}"
    if json_type in ("integer", "number"):
        digest = hashlib.sha256(f"{seed}:{path}".encode()).digest()
        value = int.from_bytes(digest[:4], "big") % 100
        return value if json_type == "integer" else value + 0.5
    if json_type == "boolean":
        return hashlib.sha256(f"{seed}:{path}".encode()).digest()[0] % 2 == 0
    if json_type == "null":
        return None
    return None


def _mock_value(schema: Dict[str, Any], seed: str, path: str, depth: int) -> Any:
    """Build one deterministic value for any schema node."""
    json_type = schema.get("type")
    if depth > 0 and not schema.get("enum"):
        if json_type == "object":
            return _mock_properties(schema, seed=seed, prefix=path, depth=depth - 1)
        if json_type == "array":
            items = schema.get("items") or {"type": "string"}
            return [_mock_value(items, seed, f"{path}[0]", depth - 1)]
    if json_type == "object":
        return {}
    if json_type == "array":
        return []
    return _mock_scalar(schema, seed, path)


def _mock_properties(
    schema: Dict[str, Any],
    *,
    seed: str,
    prefix: str,
    depth: int,
    required_only: bool = False,
) -> Dict[str, Any]:
    properties: Dict[str, Any] = schema.get("properties") or {}
    required = set(schema.get("required") or ())
    return {
        name: _mock_value(
            subschema if isinstance(subschema, dict) else {},
            seed,
            f"{prefix}.{name}" if prefix else name,
            depth,
        )
        for name, subschema in properties.items()
        if not required_only or name in required
    }


def mock_tool_arguments(
    schema: Dict[str, Any],
    *,
    seed: str = "",
    required_only: bool = False,
    max_depth: int = 4,
) -> Dict[str, Any]:
    """Derive deterministic stand-in arguments from a tool's JSON schema.

    Scripting a tool call means writing its arguments, and for a tool whose
    schema has more than two or three properties that is transcription rather
    than test intent -- the test usually cares *that* the tool was called with
    schema-shaped arguments, not what the values were. Pair it with
    :func:`tool_call_response`::

        response = tool_call_response(tool.name, mock_tool_arguments(tool.schema))

    Values are derived from the seed and the property's path, so a given
    schema and seed always produce the same arguments, and two properties of
    the same type in the same schema do not collide.

    The values satisfy the schema's *shape* -- declared type, ``enum``
    membership, nested ``properties`` and array ``items``. They are not
    validated against ``format``, numeric bounds, or ``pattern``, so a tool
    that enforces those needs arguments written by hand.

    Args:
        schema: A JSON-schema object, as returned by :attr:`Tool.schema`.
        seed: Varies the generated values. The default produces the same
            arguments on every run, which is what a test assertion wants.
        required_only: Emit only the properties listed in ``required``.
            Useful for exercising a tool's handling of absent optionals.
        max_depth: How far to descend into nested objects and arrays before
            emitting an empty container. Guards against a self-referential
            schema.

    Returns:
        A mapping from property name to a stand-in value, ready to splat into
        ``tool.execute(**arguments)``. A schema declaring no properties yields
        ``{}``, which is what a tool taking no arguments is called with.
    """
    return _mock_properties(
        schema,
        seed=seed,
        prefix="",
        depth=max_depth,
        required_only=required_only,
    )


def multi_tool_response(
    tools: list[tuple[str, dict[str, Any]]],
    *,
    content: str = "",
    model: str = "test-model",
) -> LLMResponse:
    """Create an LLMResponse with multiple tool calls.

    Args:
        tools: List of (tool_name, arguments) tuples
        content: Optional text content alongside tool calls
        model: Model identifier (default: "test-model")

    Returns:
        LLMResponse with multiple tool_calls

    Example:
        >>> response = multi_tool_response([
        ...     ("preview_config", {}),
        ...     ("validate_config", {"strict": True}),
        ... ])
        >>> len(response.tool_calls)
        2
    """
    tool_calls = [
        ToolCall(
            name=name,
            parameters=args,
            id=f"tc-{uuid.uuid4().hex[:8]}",
        )
        for name, args in tools
    ]

    return LLMResponse(
        content=content,
        model=model,
        finish_reason="tool_calls",
        tool_calls=tool_calls,
    )


def extraction_response(
    data: dict[str, Any],
    *,
    model: str = "test-model",
) -> LLMResponse:
    """Create an LLMResponse for schema extraction.

    The data is JSON-encoded as the response content, mimicking
    how extraction LLMs return structured data.

    Args:
        data: Extracted data dict
        model: Model identifier (default: "test-model")

    Returns:
        LLMResponse with JSON content

    Example:
        >>> response = extraction_response({"name": "Math Tutor", "level": 5})
        >>> import json
        >>> json.loads(response.content)
        {'name': 'Math Tutor', 'level': 5}
    """
    return LLMResponse(
        content=json.dumps(data),
        model=model,
        finish_reason="stop",
    )


class ResponseSequenceBuilder:
    """Builder for creating sequences of LLM responses.

    Provides a fluent API for building test response sequences,
    useful for testing multi-turn conversations and ReAct loops.

    Example:
        ```python
        responses = (
            ResponseSequenceBuilder()
            .add_tool_call("list_templates", {})
            .add_tool_call("get_template", {"name": "quiz"})
            .add_text("I found the quiz template!")
            .build()
        )

        provider.set_responses(responses)
        ```
    """

    def __init__(self, model: str = "test-model"):
        """Initialize builder.

        Args:
            model: Model identifier for all responses
        """
        self._model = model
        self._responses: list[LLMResponse] = []

    def add_text(self, content: str) -> ResponseSequenceBuilder:
        """Add a text response to the sequence.

        Args:
            content: Response text

        Returns:
            Self for chaining
        """
        self._responses.append(text_response(content, model=self._model))
        return self

    def add_tool_call(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> ResponseSequenceBuilder:
        """Add a tool call response to the sequence.

        Args:
            tool_name: Name of tool to call
            arguments: Tool arguments

        Returns:
            Self for chaining
        """
        self._responses.append(tool_call_response(tool_name, arguments, model=self._model))
        return self

    def add_multi_tool(
        self,
        tools: list[tuple[str, dict[str, Any]]],
    ) -> ResponseSequenceBuilder:
        """Add a multi-tool call response to the sequence.

        Args:
            tools: List of (name, args) tuples

        Returns:
            Self for chaining
        """
        self._responses.append(multi_tool_response(tools, model=self._model))
        return self

    def add_extraction(
        self,
        data: dict[str, Any],
    ) -> ResponseSequenceBuilder:
        """Add an extraction response to the sequence.

        Args:
            data: Extracted data dict

        Returns:
            Self for chaining
        """
        self._responses.append(extraction_response(data, model=self._model))
        return self

    def add(self, response: LLMResponse) -> ResponseSequenceBuilder:
        """Add a custom LLMResponse to the sequence.

        Args:
            response: Custom response object

        Returns:
            Self for chaining
        """
        self._responses.append(response)
        return self

    def build(self) -> list[LLMResponse]:
        """Build and return the response sequence.

        Returns:
            List of LLMResponse objects
        """
        return list(self._responses)

    def configure(self, provider: EchoProvider) -> EchoProvider:
        """Configure an EchoProvider with this sequence.

        Args:
            provider: EchoProvider to configure

        Returns:
            The configured provider
        """
        provider.set_responses(self._responses)
        return provider


# =============================================================================
# Schema extraction testing constructs
# =============================================================================

# SimpleExtractionResult: canonical definition lives in
# extraction.schema_extractor alongside ExtractionResult.
# Re-exported here (imported at top of file) for backward compatibility.


class ConfigurableExtractor:
    """Test extractor that returns pre-configured results.

    Supports both single-result mode (same result every call) and
    sequence mode (different result per call).  After the sequence is
    exhausted, the last result is repeated.

    All calls are recorded in ``extract_calls`` for verification.

    Example — single result::

        extractor = ConfigurableExtractor(
            result_data={"name": "Alice"}, confidence=0.9,
        )

    Example — sequence of results::

        extractor = ConfigurableExtractor(results=[
            SimpleExtractionResult(data={"name": "Alice"}, confidence=0.5),
            SimpleExtractionResult(data={"topic": "math"}, confidence=0.9),
        ])

    Example — recording extractor (capture inputs, return empty)::

        extractor = ConfigurableExtractor(confidence=0.0)
        # ... run code that calls extractor.extract() ...
        assert extractor.extract_calls[0]["schema"] == expected_schema
    """

    def __init__(
        self,
        results: list[SimpleExtractionResult] | None = None,
        result_data: dict[str, Any] | None = None,
        confidence: float = 0.9,
    ) -> None:
        if results is not None:
            self._results = results
        else:
            self._results = [
                SimpleExtractionResult(
                    data=result_data or {},
                    confidence=confidence,
                )
            ]
        self.call_index = 0
        self.extract_calls: list[dict[str, Any]] = []

    async def extract(
        self,
        text: str,
        schema: dict[str, Any],
        context: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> SimpleExtractionResult:
        """Return next result in sequence and record the call."""
        self.extract_calls.append(
            {
                "text": text,
                "schema": schema,
                "context": context,
                "model": model,
            }
        )
        idx = min(self.call_index, len(self._results) - 1)
        self.call_index += 1
        return self._results[idx]


def scripted_schema_extractor(
    responses: list[str] | None = None,
) -> tuple[SchemaExtractor, EchoProvider]:
    """Create a real SchemaExtractor backed by scripted EchoProvider responses.

    Unlike ``ConfigurableExtractor`` (which bypasses extraction entirely),
    this exercises the full ``SchemaExtractor`` pipeline: prompt building,
    LLM call, JSON parsing, and confidence scoring.  Use this for tests
    that need to verify extraction behavior end-to-end.

    Args:
        responses: JSON strings the EchoProvider will return in order.
            Each string should be the raw JSON that SchemaExtractor
            expects to parse (e.g. ``'{"name": "Alice"}'``).

    Returns:
        Tuple of ``(SchemaExtractor, EchoProvider)`` — the provider is
        returned so tests can verify call counts or queue additional
        responses.

    Example::

        extractor, ext_provider = scripted_schema_extractor([
            '{"name": "Alice", "topic": "math"}',
        ])
        # Use with WizardReasoning or any code that accepts a SchemaExtractor
        reasoning = WizardReasoning(wizard_fsm=fsm, extractor=extractor)
    """
    from dataknobs_llm.extraction.schema_extractor import SchemaExtractor
    from dataknobs_llm.llm.providers.echo import EchoProvider as _EchoProvider

    provider = _EchoProvider({"provider": "echo", "model": "echo-extraction"})
    if responses:
        provider.set_responses(responses)
    extractor = SchemaExtractor(provider=provider)
    return extractor, provider


# =============================================================================
# Serialization helpers — LLM types ↔ dict for capture/replay
# =============================================================================


def tool_call_to_dict(tc: ToolCall) -> dict[str, Any]:
    """Serialize a ToolCall to a JSON-compatible dict.

    Delegates to :meth:`ToolCall.to_dict`. Kept for backward compatibility.

    Args:
        tc: ToolCall to serialize

    Returns:
        Dictionary representation
    """
    return tc.to_dict()


def tool_call_from_dict(d: dict[str, Any]) -> ToolCall:
    """Deserialize a ToolCall from a dict.

    Delegates to :meth:`ToolCall.from_dict`. Kept for backward compatibility.

    Args:
        d: Dictionary representation

    Returns:
        ToolCall instance
    """
    return ToolCall.from_dict(d)


def llm_message_to_dict(msg: LLMMessage) -> dict[str, Any]:
    """Serialize an LLMMessage to a JSON-compatible dict.

    Delegates to :meth:`LLMMessage.to_dict`. Kept for backward compatibility.

    Args:
        msg: LLMMessage to serialize

    Returns:
        Dictionary representation (only non-None optional fields included)
    """
    return msg.to_dict()


def llm_message_from_dict(d: dict[str, Any]) -> LLMMessage:
    """Deserialize an LLMMessage from a dict.

    Delegates to :meth:`LLMMessage.from_dict`. Kept for backward compatibility.

    Args:
        d: Dictionary representation

    Returns:
        LLMMessage instance
    """
    return LLMMessage.from_dict(d)


def llm_response_to_dict(resp: LLMResponse) -> dict[str, Any]:
    """Serialize an LLMResponse to a JSON-compatible dict.

    Omits ``created_at`` and ``cumulative_cost_usd`` (runtime artifacts that
    make captures non-deterministic). Only includes non-None optional fields.

    Args:
        resp: LLMResponse to serialize

    Returns:
        Dictionary representation
    """
    d: dict[str, Any] = {"content": resp.content, "model": resp.model}
    if resp.finish_reason is not None:
        d["finish_reason"] = resp.finish_reason
    if resp.truncated:
        # Omit-when-falsy: the key only appears on a truncated response, so
        # existing capture fixtures stay byte-identical.
        d["truncated"] = True
    if resp.usage is not None:
        d["usage"] = resp.usage
    if resp.tool_calls is not None:
        d["tool_calls"] = [tool_call_to_dict(tc) for tc in resp.tool_calls]
    if resp.metadata:
        d["metadata"] = resp.metadata
    if resp.cost_usd is not None:
        d["cost_usd"] = resp.cost_usd
    return d


def llm_response_from_dict(d: dict[str, Any]) -> LLMResponse:
    """Deserialize an LLMResponse from a dict.

    Args:
        d: Dictionary representation

    Returns:
        LLMResponse instance
    """
    tool_calls = None
    if "tool_calls" in d and d["tool_calls"] is not None:
        tool_calls = [tool_call_from_dict(tc) for tc in d["tool_calls"]]

    return LLMResponse(
        content=d["content"],
        model=d["model"],
        finish_reason=d.get("finish_reason"),
        truncated=d.get("truncated", False),
        usage=d.get("usage"),
        tool_calls=tool_calls,
        metadata=d.get("metadata", {}),
        cost_usd=d.get("cost_usd"),
    )


# =============================================================================
# CapturingProvider — wraps a real provider, records all LLM calls
# =============================================================================


@dataclass
class CapturedCall:
    """Record of a single LLM call captured by CapturingProvider.

    Attributes:
        role: Provider role tag (e.g., "main", "extraction")
        messages: Serialized request messages (list of dicts)
        response: Serialized LLM response (dict)
        config_overrides: Config overrides passed to the call, if any
        tools: Tool definitions passed to the call, if any
        duration_seconds: Wall-clock duration of the call
        call_index: Per-instance call ordering (0-based)
    """

    role: str
    messages: list[dict[str, Any]]
    response: dict[str, Any]
    config_overrides: dict[str, Any] | None = None
    tools: list[Any] | None = None
    duration_seconds: float = 0.0
    call_index: int = 0


class CapturingProvider(AsyncLLMProvider):
    """Provider wrapper that records all LLM calls for capture-replay testing.

    Wraps a real ``AsyncLLMProvider`` delegate, forwarding all calls while
    recording request/response pairs as ``CapturedCall`` objects. The role
    tag (e.g., "main" or "extraction") enables replay to route responses
    to the correct EchoProvider.

    Args:
        delegate: Real provider to wrap
        role: Tag identifying this provider's role (default: "main")

    Example:
        ```python
        from dataknobs_llm.testing import CapturingProvider

        real_provider = OllamaProvider(config)
        capturing = CapturingProvider(real_provider, role="main")

        # Use normally — calls pass through to the real provider
        response = await capturing.complete(messages)

        # Inspect what was captured
        assert capturing.call_count == 1
        call = capturing.captured_calls[0]
        print(f"Sent {len(call.messages)} messages, got: {call.response['content'][:50]}")
        ```
    """

    #: The wrapped provider's own check, since it sends every request this serves.
    enforces_allowed_destinations = True

    def __init__(self, delegate: AsyncLLMProvider, role: str = "main") -> None:
        # Initialize with the delegate's config (satisfies LLMProvider.__init__)
        super().__init__(delegate.config)
        self._delegate = delegate
        self._role = role
        self._captured_calls: list[CapturedCall] = []

    @property
    def role(self) -> str:
        """Provider role tag."""
        return self._role

    @property
    def captured_calls(self) -> list[CapturedCall]:
        """All captured calls (read-only copy)."""
        return list(self._captured_calls)

    @property
    def call_count(self) -> int:
        """Number of captured calls."""
        return len(self._captured_calls)

    # -- Delegated lifecycle methods --

    async def initialize(self) -> None:  # type: ignore[override]
        """Delegate initialization to the wrapped provider."""
        await self._delegate.initialize()

    async def close(self) -> None:  # type: ignore[override]
        """Delegate close to the wrapped provider."""
        await self._delegate.close()

    async def validate_model(self) -> bool:
        """Delegate model validation to the wrapped provider."""
        if hasattr(self._delegate, "validate_model"):
            return await self._delegate.validate_model()
        return True

    def _detect_capabilities(self) -> List[ModelCapability]:
        """Delegate to the wrapped provider's full get_capabilities()."""
        return self._delegate.get_capabilities()

    def get_capabilities(self) -> List[ModelCapability]:
        """Delegate capability detection to the wrapped provider."""
        return self._delegate.get_capabilities()

    # -- Captured methods --

    async def complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Forward completion to delegate and capture the call.

        Args:
            messages: Input messages (string or list of LLMMessage)
            config_overrides: Optional per-request config overrides
            tools: Optional tool definitions
            **kwargs: Additional provider-specific parameters

        Returns:
            LLMResponse from the delegate (unchanged)
        """
        # Serialize messages for capture
        if isinstance(messages, str):
            serialized_msgs = [{"role": "user", "content": messages}]
        else:
            serialized_msgs = [llm_message_to_dict(m) for m in messages]

        start = time.monotonic()
        response = await self._delegate.complete(
            messages, config_overrides=config_overrides, tools=tools, **kwargs
        )
        duration = time.monotonic() - start

        self._captured_calls.append(
            CapturedCall(
                role=self._role,
                messages=serialized_msgs,
                response=llm_response_to_dict(response),
                config_overrides=config_overrides,
                tools=tools,
                duration_seconds=round(duration, 4),
                call_index=len(self._captured_calls),
            )
        )

        return response

    async def stream_complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[LLMStreamResponse]:
        """Forward streaming completion to delegate and capture the assembled response.

        Yields chunks to the caller in real time. After the stream completes,
        assembles the full response content and records a CapturedCall.

        Args:
            messages: Input messages
            config_overrides: Optional per-request config overrides
            tools: Optional tool definitions
            **kwargs: Additional provider-specific parameters

        Yields:
            LLMStreamResponse chunks from the delegate
        """
        if isinstance(messages, str):
            serialized_msgs = [{"role": "user", "content": messages}]
        else:
            serialized_msgs = [llm_message_to_dict(m) for m in messages]

        # Collect chunks while yielding them through
        assembled_content = ""
        final_chunk: LLMStreamResponse | None = None
        start = time.monotonic()

        async for chunk in self._delegate.stream_complete(
            messages, config_overrides=config_overrides, tools=tools, **kwargs
        ):
            assembled_content += chunk.delta
            if chunk.is_final:
                final_chunk = chunk
            yield chunk

        duration = time.monotonic() - start

        # Build assembled response for capture
        assembled_response = LLMResponse(
            content=assembled_content,
            model=final_chunk.model or self._delegate.config.model
            if final_chunk
            else self._delegate.config.model,
            finish_reason=final_chunk.finish_reason if final_chunk else None,
            usage=final_chunk.usage if final_chunk else None,
            tool_calls=final_chunk.tool_calls if final_chunk else None,
        )

        self._captured_calls.append(
            CapturedCall(
                role=self._role,
                messages=serialized_msgs,
                response=llm_response_to_dict(assembled_response),
                config_overrides=config_overrides,
                tools=tools,
                duration_seconds=round(duration, 4),
                call_index=len(self._captured_calls),
            )
        )

    async def embed(
        self,
        texts: Union[str, List[str]],
        **kwargs: Any,
    ) -> Union[List[float], List[List[float]]]:
        """Delegate embedding to the wrapped provider (not captured)."""
        return await self._delegate.embed(texts, **kwargs)

    def embedding_variant(self) -> str | None:
        """The wrapped provider's, so capturing does not change a vector's key."""
        return self._delegate.embedding_variant()

    def embedding_overflow_policy(self) -> str:
        """The wrapped provider's, so capturing does not change what is honoured."""
        return self._delegate.embedding_overflow_policy()

    def prompt_overflow_policy(self, config: LLMConfig | None = None) -> str:
        """The wrapped provider's, so capturing does not change what is honoured."""
        return self._delegate.prompt_overflow_policy(config)

    def supports_response_schema(self) -> bool:
        """The wrapped provider's, so capturing does not change what is honoured."""
        return self._delegate.supports_response_schema()

    # -- Profile accessors: every one answers what the delegate answers ---------
    #
    # ``profile_detection.FORWARDED_ACCESSORS`` lists them, and the wrappers'
    # guard test checks each against the wrapped provider. Answering from
    # this class instead would return the base defaults for a model the
    # wrapped provider knows.

    def get_constraints(self, config: LLMConfig | None = None) -> ModelConstraints:
        """The wrapped provider's, which sends every request this serves."""
        return self._delegate.get_constraints(config)

    def get_pricing(self, model: str | None = None) -> ModelPricing | None:
        """The wrapped provider's, which bills every request this serves."""
        return self._delegate.get_pricing(model)

    def get_model_build(self, model: str | None = None) -> ModelBuild | None:
        """The wrapped provider's, which serves every request this does."""
        return self._delegate.get_model_build(model)

    def get_thinking(self, model: str | None = None) -> ModelThinking | None:
        """The wrapped provider's, which serves every request this does."""
        return self._delegate.get_thinking(model)

    def get_server_info(self) -> ServerInfo | None:
        """The wrapped provider's, which sends every request this serves."""
        return self._delegate.get_server_info()

    def get_route(self, model: str | None = None) -> tuple[str, ...] | None:
        """The wrapped provider's, which sends every request this serves."""
        return self._delegate.get_route(model)

    async def refresh_model_metadata(self) -> None:
        """Refresh the wrapped provider's model metadata, which the accessors read."""
        await self._delegate.refresh_model_metadata()


# =============================================================================
# CallTracker — collect calls across multiple CapturingProviders
# =============================================================================


class CallTracker:
    """Collect new LLM calls across multiple CapturingProviders per turn.

    In multi-LLM bot scenarios (e.g. a main LLM and an extraction LLM),
    a single user turn may trigger calls to several providers.
    ``CallTracker`` collects calls from all registered providers since the
    last collection, assigns sequential global indices, and returns them
    in registration order.

    Args:
        **providers: Named ``CapturingProvider`` instances.  The keyword
            name is used only for ``get_provider()`` lookups.

    Example:
        ```python
        main = CapturingProvider(real_main, role="main")
        extraction = CapturingProvider(real_extraction, role="extraction")
        tracker = CallTracker(main=main, extraction=extraction)

        # ... run a bot turn that triggers LLM calls ...

        new_calls = tracker.collect_new_calls()
        for call in new_calls:
            print(f"[{call.call_index}] {call.role}: {call.response['content'][:40]}")
        ```
    """

    def __init__(self, **providers: CapturingProvider) -> None:
        self._providers: dict[str, CapturingProvider] = dict(providers)
        # Track how many calls we've already seen per provider
        self._cursors: dict[str, int] = {name: p.call_count for name, p in self._providers.items()}
        self._global_index: int = 0

    def get_provider(self, name: str) -> CapturingProvider | None:
        """Get a registered provider by name.

        Args:
            name: Provider registration name

        Returns:
            CapturingProvider or None if not found
        """
        return self._providers.get(name)

    @property
    def provider_names(self) -> list[str]:
        """Get list of registered provider names."""
        return list(self._providers.keys())

    @property
    def total_calls(self) -> int:
        """Total number of calls collected across all providers."""
        return self._global_index

    def collect_new_calls(self) -> list[CapturedCall]:
        """Collect calls made since the last collection.

        Returns new calls from all providers, sorted by provider
        registration order.  Each call receives a sequential
        ``call_index`` relative to all previously collected calls.

        Returns:
            List of new CapturedCall objects with global call_index values
        """
        new_calls: list[CapturedCall] = []

        for name, provider in self._providers.items():
            cursor = self._cursors[name]
            all_calls = provider.captured_calls
            provider_new = all_calls[cursor:]

            for call in provider_new:
                new_calls.append(
                    CapturedCall(
                        role=call.role,
                        messages=call.messages,
                        response=call.response,
                        config_overrides=call.config_overrides,
                        tools=call.tools,
                        duration_seconds=call.duration_seconds,
                        call_index=self._global_index,
                    )
                )
                self._global_index += 1

            self._cursors[name] = len(all_calls)

        return new_calls
