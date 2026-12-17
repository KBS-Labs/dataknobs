# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Echo provider for testing and debugging."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Union, AsyncIterator

from ..base import (
    LLMConfig,
    LLMMessage,
    LLMResponse,
    LLMStreamResponse,
    AsyncLLMProvider,
    ModelCapability,
    normalize_llm_config,
    positive_whole_option,
)
from dataknobs_llm.exceptions import ContextLengthExceededError
from dataknobs_llm.prompts import AsyncPromptBuilder

if TYPE_CHECKING:
    from dataknobs_config.config import Config

# Type alias for response functions
ResponseFunction = Callable[[List[LLMMessage]], Union[str, LLMResponse]]

# Type alias for a per-call response latency. Either a fixed number of seconds
# or a callable that inspects the (normalized) message list and returns the
# seconds to sleep before that call resolves — letting a test slow only
# specific calls (e.g. a synthesis re-call) while leaving others instant.
ResponseDelay = Union[float, Callable[[List[LLMMessage]], float]]


class ErrorResponse:
    """Marker for a queued error in EchoProvider's response sequence.

    When EchoProvider encounters an ErrorResponse in its queue, it raises
    the contained exception instead of returning an LLMResponse.

    Usage:
        provider = EchoProvider(config)
        provider.set_responses([
            text_response("ok"),
            ErrorResponse(RuntimeError("provider unavailable")),
            text_response("recovered"),
        ])
    """

    def __init__(self, exception: Exception) -> None:
        self.exception = exception


class EchoProvider(AsyncLLMProvider):
    """Echo provider for testing and debugging.

    This provider echoes back input messages and generates deterministic
    mock embeddings. Perfect for testing without real LLM API calls.

    Features:
    - Echoes back user messages with configurable prefix
    - Generates deterministic embeddings based on content hash
    - Supports streaming (character-by-character echo)
    - Mocks function calling with deterministic responses
    - Zero external dependencies
    - Instant responses
    - **Strict mode**: raise when response queue is exhausted instead of
      falling back to echo behavior (catches under-scripted tests)
    - **Instance tracking**: class-level tracking of created instances
      for inspecting providers created internally by ``from_config()``

    Scripted Response Features (for testing):
    - Response queue: Provide ordered list of responses
    - Response function: Dynamic response based on input
    - Pattern matching: Map input patterns to responses
    - Call tracking: Record all calls for assertions

    Example:
        ```python
        # Queue mode - responses consumed in order
        provider = EchoProvider(config)
        provider.set_responses(["First response", "Second response"])

        # Function mode - dynamic responses
        provider.set_response_function(
            lambda msgs: f"Got {len(msgs)} messages"
        )

        # Pattern mode - match input to responses
        provider.add_pattern_response(r"hello", "Hi there!")
        provider.add_pattern_response(r"bye", "Goodbye!")

        # Check what was called
        assert provider.call_count == 2
        assert "hello" in provider.get_call(0).messages[0].content

        # Strict mode - catch under-scripted tests
        provider = EchoProvider(config, strict=True)
        provider.set_responses(["only one"])
        await provider.complete("first")   # Returns "only one"
        await provider.complete("second")  # Raises ResponseQueueExhaustedError

        # Instance tracking - inspect providers created by from_config()
        with EchoProvider.track_instances() as instances:
            bot = await DynaBot.from_config(config)
        assert instances[0].close_count == 0  # or == 1 on error path
        ```
    """

    # Both overflow policies, against a synthetic window
    # (``options["embedding_window"]``), so the shared overflow machinery ---
    # the gate, the report, the vector identity --- is testable offline.
    _embedding_overflow_policies = frozenset({"refuse", "truncate"})

    # Both prompt-overflow policies too, against a synthetic chat window
    # (``options["prompt_window"]``), so a refusal a real server would make
    # can be driven offline --- by a caller that compacts on it, say.
    _prompt_overflow_policies = frozenset({"refuse", "truncate"})

    # Accepts a schema, as the providers it stands in for in tests do, so a
    # consumer's test does not see a refusal production would not raise. It
    # constrains nothing: a scripted response is returned as scripted.
    _response_schema_supported = True

    option_keys = frozenset(
        {
            "echo_prefix",
            "echo_system",
            "cycle_responses",
            "mock_tokens",
            "stream_delay",
            "strict",
            "embedding_dim",
            "embedding_window",
            "prompt_window",
        }
    )

    # Class-level instance tracking
    _last_instance: EchoProvider | None = None
    _instance_collectors: ClassVar[list[list[EchoProvider]]] = []

    def __init__(
        self,
        config: Union[LLMConfig, Config, Dict[str, Any]],
        prompt_builder: AsyncPromptBuilder | None = None,
        responses: List[Union[str, LLMResponse]] | None = None,
        response_fn: ResponseFunction | None = None,
        strict_tools: bool = True,
        strict: bool = False,
    ):
        """Initialize EchoProvider.

        Args:
            config: LLM configuration.  ``strict`` can also be enabled via
                ``config["options"]["strict"] = True`` for cases where
                the provider is created by a factory (e.g.
                ``LLMProviderFactory``).
            prompt_builder: Optional prompt builder
            responses: Optional list of responses to return in order
            response_fn: Optional function to generate responses dynamically
            strict_tools: If True (default), raise ValueError when a scripted
                response contains tool_calls but no tools were provided to
                complete(). Real providers never return tool_calls unless tool
                definitions are sent in the request, so this catches callers
                that forget to pass tools. Set to False only for tests that
                intentionally exercise edge cases (e.g. "what happens if
                tool_calls arrive unexpectedly").
            strict: If True, raise ``ResponseQueueExhaustedError`` when
                ``complete()`` is called after all scripted responses have
                been consumed, instead of falling back to echo behavior.
                Use this to catch under-scripted tests and to exercise
                error-cleanup paths in callers.
        """
        # Normalize config first
        llm_config = normalize_llm_config(config)
        super().__init__(llm_config, prompt_builder=prompt_builder)

        # Echo-specific configuration from options
        self.echo_prefix = llm_config.options.get("echo_prefix", "Echo: ")
        # `dimensions` is the field every other surface documents; the
        # `embedding_dim` option predates it and is kept working for configs
        # that use it. Reading only the option was the defect: a config
        # asking for 16-wide vectors from the project's own testing provider
        # got 768, and nothing said so.
        self.embedding_dim = (
            llm_config.dimensions
            if llm_config.dimensions is not None
            else llm_config.options.get("embedding_dim", 768)
        )
        # A synthetic context window for embed(), counted in words; ``None``
        # (the default) is no window at all.
        self.embedding_window = positive_whole_option(
            llm_config.options, "embedding_window", "words"
        )
        # A synthetic window for complete() and stream_complete(), counted in
        # words across the conversation; ``None`` (the default) is no window.
        self.prompt_window = positive_whole_option(llm_config.options, "prompt_window", "words")
        self.mock_tokens = llm_config.options.get("mock_tokens", True)
        self.stream_delay = llm_config.options.get("stream_delay", 0.0)  # seconds per char

        # Scripted response state
        self._response_queue: List[Union[str, LLMResponse, ErrorResponse]] = list(responses or [])
        self._response_fn: ResponseFunction | None = response_fn
        # Per-call latency (seconds). 0.0 = no delay. Simulates provider
        # response latency so tests can exercise timeout/deadline paths
        # deterministically. See ``set_response_delay``.
        self._response_delay: ResponseDelay = 0.0
        self._pattern_responses: List[
            tuple[re.Pattern[str], Union[str, LLMResponse, ErrorResponse]]
        ] = []
        self._call_history: List[Dict[str, Any]] = []
        self._embed_history: List[Dict[str, Any]] = []
        self._cycle_responses: bool = llm_config.options.get("cycle_responses", False)
        self._init_count: int = 0
        self._close_count: int = 0
        self._strict_tools: bool = strict_tools
        self._strict: bool = strict or llm_config.options.get("strict", False)

        # Instance tracking
        EchoProvider._last_instance = self
        for collector in EchoProvider._instance_collectors:
            collector.append(self)

    # =========================================================================
    # Scripted Response API
    # =========================================================================

    def set_responses(
        self,
        responses: Sequence[Union[str, LLMResponse, ErrorResponse]],
        cycle: bool = False,
    ) -> EchoProvider:
        """Set queue of responses to return in order.

        Args:
            responses: Sequence of response strings or LLMResponse objects.
                Read-only -- the queue is a copy, so a caller may pass a
                narrower list (``list[str]``) without the invariance error a
                ``List[...]`` parameter would raise.
            cycle: If True, cycle through responses instead of exhausting

        Returns:
            Self for chaining
        """
        self._response_queue = list(responses)
        self._cycle_responses = cycle
        return self

    def add_response(self, response: Union[str, LLMResponse, ErrorResponse]) -> EchoProvider:
        """Add a single response to the queue.

        Args:
            response: Response string or LLMResponse object

        Returns:
            Self for chaining
        """
        self._response_queue.append(response)
        return self

    def set_response_function(
        self,
        fn: ResponseFunction,
    ) -> EchoProvider:
        """Set function to generate dynamic responses.

        The function receives the message list and returns either
        a string (converted to LLMResponse) or an LLMResponse object.

        Args:
            fn: Function(messages) -> str | LLMResponse

        Returns:
            Self for chaining
        """
        self._response_fn = fn
        return self

    def set_response_delay(
        self,
        delay: ResponseDelay,
    ) -> EchoProvider:
        """Simulate provider response latency before each ``complete`` call.

        The delay is applied inside :meth:`complete` (and therefore also
        :meth:`stream_complete`, which delegates to it) *before* the response
        is resolved, simulating a slow provider. Use this to exercise
        timeout / deadline paths deterministically without a real network
        provider or a mock.

        Args:
            delay: Either a fixed number of seconds, or a callable
                ``(messages) -> seconds`` that inspects the normalized
                message list and returns the seconds to sleep for that
                specific call. The callable form lets a test slow only
                targeted calls (e.g. a synthesis re-call carrying tool
                observations) while leaving others instant. Non-positive
                values are a no-op.

        Returns:
            Self for chaining.
        """
        self._response_delay = delay
        return self

    def add_pattern_response(
        self,
        pattern: str,
        response: Union[str, LLMResponse, ErrorResponse],
        flags: int = re.IGNORECASE,
    ) -> EchoProvider:
        """Add pattern-matched response.

        When user message matches pattern, return the specified response.

        Args:
            pattern: Regex pattern to match against user messages
            response: Response to return when pattern matches
            flags: Regex flags (default: case-insensitive)

        Returns:
            Self for chaining
        """
        compiled = re.compile(pattern, flags)
        self._pattern_responses.append((compiled, response))
        return self

    def clear_responses(self) -> EchoProvider:
        """Clear all scripted responses and reset to echo mode.

        Returns:
            Self for chaining
        """
        self._response_queue.clear()
        self._response_fn = None
        self._pattern_responses.clear()
        return self

    def clear_history(self) -> EchoProvider:
        """Clear call history.

        Returns:
            Self for chaining
        """
        self._call_history.clear()
        return self

    def reset(self) -> EchoProvider:
        """Reset all state (responses, history, init count, and close count).

        Returns:
            Self for chaining
        """
        self.clear_responses()
        self.clear_history()
        self._init_count = 0
        self._close_count = 0
        return self

    # =========================================================================
    # Instance Tracking (class-level)
    # =========================================================================

    @classmethod
    def get_last_instance(cls) -> EchoProvider | None:
        """Return the most recently created EchoProvider instance.

        Useful for inspecting providers created internally by code like
        ``DynaBot.from_config()`` where the test has no direct reference.
        """
        return cls._last_instance

    @classmethod
    @contextmanager
    def track_instances(cls) -> Iterator[list[EchoProvider]]:
        """Context manager that collects all EchoProvider instances created within.

        Example::

            with EchoProvider.track_instances() as instances:
                bot = await DynaBot.from_config(config)
            assert len(instances) == 1
            assert instances[0].close_count == 1  # cleaned up on error path
        """
        collector: list[EchoProvider] = []
        cls._instance_collectors.append(collector)
        try:
            yield collector
        finally:
            cls._instance_collectors.remove(collector)

    @classmethod
    def reset_tracking(cls) -> None:
        """Clear all instance tracking state.

        Resets ``_last_instance`` and removes any active collectors
        (e.g. from a ``track_instances()`` context that was not
        properly exited).  Call in test teardown to prevent cross-test
        leakage.
        """
        cls._last_instance = None
        cls._instance_collectors.clear()

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def strict(self) -> bool:
        """Whether strict mode is enabled (raises on exhausted queue)."""
        return self._strict

    # =========================================================================
    # Call History API
    # =========================================================================

    @property
    def init_count(self) -> int:
        """Get number of initialize() calls made."""
        return self._init_count

    @property
    def close_count(self) -> int:
        """Get number of close() calls made."""
        return self._close_count

    @property
    def call_count(self) -> int:
        """Get number of complete() calls made."""
        return len(self._call_history)

    @property
    def calls(self) -> List[Dict[str, Any]]:
        """Get all recorded calls."""
        return self._call_history.copy()

    @property
    def embed_call_count(self) -> int:
        """Get number of embed() calls made."""
        return len(self._embed_history)

    @property
    def embed_calls(self) -> List[Dict[str, Any]]:
        """Get all recorded embed calls."""
        return self._embed_history.copy()

    def get_call(self, index: int) -> Dict[str, Any]:
        """Get a specific call by index.

        Args:
            index: Call index (supports negative indexing)

        Returns:
            Call record with 'messages', 'response', 'config_overrides',
            'runtime_config' (the config the call resolved to: the provider's
            config with its overrides and config-field keywords applied),
            'tools' and 'kwargs' (as given)
        """
        return self._call_history[index]

    def get_last_call(self) -> Dict[str, Any] | None:
        """Get the most recent call, or None if no calls made."""
        return self._call_history[-1] if self._call_history else None

    def get_last_user_message(self) -> str | None:
        """Get the last user message from the most recent call."""
        if not self._call_history:
            return None
        messages = self._call_history[-1].get("messages", [])
        for msg in reversed(messages):
            if isinstance(msg, LLMMessage) and msg.role == "user":
                return msg.content
            elif isinstance(msg, dict) and msg.get("role") == "user":
                content: str = msg.get("content", "")
                return content
        return None

    # =========================================================================
    # Response Resolution
    # =========================================================================

    def _resolve_delay_seconds(self, messages: List[LLMMessage]) -> float:
        """Resolve the configured per-call latency to a concrete seconds value.

        Args:
            messages: Normalized message list for this call.

        Returns:
            Seconds to sleep before resolving the response (0.0 for no delay).
        """
        delay = self._response_delay
        if callable(delay):
            return float(delay(messages))
        return float(delay)

    def _resolve_response(
        self,
        messages: List[LLMMessage],
        runtime_config: LLMConfig,
    ) -> LLMResponse | None:
        """Resolve scripted response if available.

        Priority:
        1. Response function (if set)
        2. Pattern matching (first match wins)
        3. Response queue (if not empty)
        4. None (fall back to echo behavior)

        Args:
            messages: Input messages
            runtime_config: Runtime configuration

        Returns:
            LLMResponse if scripted response available, None otherwise
        """
        # Try response function first
        if self._response_fn:
            result = self._response_fn(messages)
            if isinstance(result, ErrorResponse):
                raise result.exception
            return self._to_response(result, messages, runtime_config)

        # Try pattern matching
        user_content = self._get_user_content(messages)
        for pattern, response in self._pattern_responses:
            if pattern.search(user_content):
                if isinstance(response, ErrorResponse):
                    raise response.exception
                return self._to_response(response, messages, runtime_config)

        # Try response queue
        if self._response_queue:
            if self._cycle_responses:
                # Cycle: rotate queue
                response = self._response_queue[0]
                self._response_queue = self._response_queue[1:] + [response]
            else:
                # Consume: pop from front
                response = self._response_queue.pop(0)
            if isinstance(response, ErrorResponse):
                raise response.exception
            return self._to_response(response, messages, runtime_config)

        # No scripted response
        return None

    def _to_response(
        self,
        value: Union[str, LLMResponse],
        messages: List[LLMMessage],
        runtime_config: LLMConfig,
    ) -> LLMResponse:
        """Convert value to LLMResponse.

        Args:
            value: String or LLMResponse
            messages: Original messages (for token counting)
            runtime_config: Runtime configuration

        Returns:
            LLMResponse object
        """
        if isinstance(value, LLMResponse):
            return value

        # Convert string to LLMResponse
        content = str(value)
        prompt_tokens = sum(self._count_tokens(msg.content) for msg in messages)
        completion_tokens = self._count_tokens(content)

        return LLMResponse(
            content=content,
            model=runtime_config.model or "echo-model",
            finish_reason="stop",
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
            if self.mock_tokens
            else None,
        )

    def _get_user_content(self, messages: List[LLMMessage]) -> str:
        """Extract user message content for pattern matching.

        Args:
            messages: Message list

        Returns:
            Concatenated user message content
        """
        user_messages = [msg.content for msg in messages if msg.role == "user"]
        return " ".join(user_messages)

    def _generate_embedding(self, text: str, width: int | None = None) -> List[float]:
        """Generate deterministic embedding vector from text.

        Uses SHA-256 hash to create a deterministic vector that:
        - Is always the same for the same input
        - Distributes values across [-1, 1] range
        - Has configurable dimensionality

        Args:
            text: Input text
            width: Vector length, defaulting to the configured
                :attr:`embedding_dim`. Passed by :meth:`embed` when a call
                states its own ``dimensions``.

        Returns:
            Embedding vector of size *width*
        """
        size = self.embedding_dim if width is None else width

        # Create hash of the text
        hash_obj = hashlib.sha256(text.encode("utf-8"))
        hash_bytes = hash_obj.digest()

        # Generate embedding by repeatedly hashing
        embedding: List[float] = []
        current_hash = hash_bytes

        while len(embedding) < size:
            # Convert hash bytes to floats in [-1, 1]
            for byte in current_hash:
                if len(embedding) >= size:
                    break
                # Normalize byte (0-255) to [-1, 1]
                embedding.append((byte / 127.5) - 1.0)

            # Rehash for next batch of values
            current_hash = hashlib.sha256(current_hash).digest()

        return embedding[:size]

    def _count_tokens(self, text: str) -> int:
        """Mock token counting (simple character-based estimate).

        Args:
            text: Input text

        Returns:
            Estimated token count
        """
        # Rough approximation: 1 token ~= 4 characters
        return max(1, len(text) // 4)

    # Same finding as ``AsyncLLMProvider.initialize`` one level up, and the
    # same answer: ``LLMProvider`` declares the pair sync, so the whole async
    # subtree contradicts its own base. Resolving it moves the pair down into
    # ``SyncLLMProvider`` --- a public-ABC contract change needing consumer
    # verification, argued and deferred where the base declares it. Suppressed
    # here for that decision, not because this override is wrong.
    async def initialize(self) -> None:  # type: ignore[override]
        """Initialize echo provider. Tracks call count via ``init_count``.

        Note: ``complete()``, ``stream_complete()``, and ``embed()``
        auto-call this method if the provider is not yet initialized, which
        also increments ``init_count``.
        """
        self._init_count += 1
        self._is_initialized = True

    # Same finding as ``AsyncLLMProvider.close`` one level up, and the
    # same answer: ``LLMProvider`` declares the pair sync, so the whole async
    # subtree contradicts its own base. Resolving it moves the pair down into
    # ``SyncLLMProvider`` --- a public-ABC contract change needing consumer
    # verification, argued and deferred where the base declares it. Suppressed
    # here for that decision, not because this override is wrong.
    async def close(self) -> None:  # type: ignore[override]
        """Close echo provider, tracking the call.

        Increments ``close_count`` on every call (even redundant ones)
        so tests can verify exactly how many times close was invoked.
        """
        self._close_count += 1
        await super().close()

    async def _close_client(self) -> None:
        """Close echo provider (no-op — no HTTP client)."""

    async def validate_model(self) -> bool:
        """Validate model (always true for echo)."""
        return True

    def _detect_capabilities(self) -> List[ModelCapability]:
        """Auto-detect echo provider capabilities (reports all)."""
        return [
            ModelCapability.TEXT_GENERATION,
            ModelCapability.CHAT,
            ModelCapability.EMBEDDINGS,
            ModelCapability.FUNCTION_CALLING,
            ModelCapability.STREAMING,
            ModelCapability.JSON_MODE,
        ]

    async def complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Echo back the input messages or return scripted response.

        Response priority:
        1. Response function (if set via set_response_function)
        2. Pattern match (if added via add_pattern_response)
        3. Response queue (if set via set_responses or add_response)
        4. Default echo behavior

        Args:
            messages: Input messages or prompt
            config_overrides: Optional dict to override config fields for this
                request (any field in ``ALLOWED_CONFIG_OVERRIDES``)
            tools: Optional list of Tool objects (recorded in call history)
            **kwargs: A keyword naming a config field (``temperature``,
                ``max_tokens``, ...) is applied as a per-call override, as on
                every provider. Echo sends nothing, so any other keyword is
                refused by name, as a provider that cannot send it would.
                Recorded in call history as given.

        Returns:
            LLMResponse (scripted or echo)

        Raises:
            ContextLengthExceededError: ``options["prompt_window"]`` is set,
                the conversation has more words than it, and the policy is
                ``"refuse"``.
        """
        if not self._is_initialized:
            await self.initialize()

        # The call's settings, resolved as every provider resolves them:
        # config-field keywords applied as overrides, any other refused, so a
        # test on Echo refuses what production refuses.
        runtime_config, _ = self._resolve_call(config_overrides, kwargs)
        truncate = self.prompt_overflow_policy(runtime_config) == "truncate"

        # Convert to message list
        if isinstance(messages, str):
            messages = [LLMMessage(role="user", content=messages)]

        messages, prompt_truncated = self._fit_prompt_window(
            messages, runtime_config.model, truncate=truncate
        )

        # Simulate provider response latency (0.0 = no delay).
        delay = self._resolve_delay_seconds(messages)
        if delay > 0:
            await asyncio.sleep(delay)

        # Try scripted response first
        try:
            response = self._resolve_response(messages, runtime_config)
        except Exception:
            # Record the failed call before re-raising
            self._call_history.append(
                {
                    "messages": messages,
                    "response": None,
                    "config_overrides": config_overrides,
                    "runtime_config": runtime_config,
                    "tools": tools,
                    "kwargs": kwargs,
                    "error": True,
                }
            )
            raise

        if response is None and self._strict:
            from dataknobs_llm.exceptions import ResponseQueueExhaustedError

            self._call_history.append(
                {
                    "messages": messages,
                    "response": None,
                    "config_overrides": config_overrides,
                    "runtime_config": runtime_config,
                    "tools": tools,
                    "kwargs": kwargs,
                    "error": True,
                }
            )
            raise ResponseQueueExhaustedError(
                call_count=len(self._call_history),
            )

        if response is None:
            # Fall back to default echo behavior
            user_messages = [msg for msg in messages if msg.role == "user"]
            if user_messages:
                content = self.echo_prefix + user_messages[-1].content
            else:
                content = self.echo_prefix + "(no user message)"

            # Add system prompt if configured and in echo
            if runtime_config.system_prompt and runtime_config.options.get("echo_system", False):
                content = f"[System: {runtime_config.system_prompt}]\n{content}"

            # Mock token usage
            prompt_tokens = sum(self._count_tokens(msg.content) for msg in messages)
            completion_tokens = self._count_tokens(content)

            response = LLMResponse(
                content=content,
                model=runtime_config.model or "echo-model",
                finish_reason="stop",
                usage={
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }
                if self.mock_tokens
                else None,
            )

        response = self._analyze_response(response)
        if prompt_truncated is not None:
            # A copy, so a scripted response reused across calls is not marked.
            response = replace(
                response, metadata={**response.metadata, "prompt_truncated": prompt_truncated}
            )

        # Validate tool_calls vs tools consistency
        if self._strict_tools and getattr(response, "tool_calls", None) and not tools:
            raise ValueError(
                "EchoProvider returned a response with tool_calls but no "
                "tools were provided to complete(). Real LLM providers only "
                "return tool_calls when tool definitions are included in the "
                "request. This usually means the caller forgot to pass "
                "tools=... to complete() or stream_complete(). Set "
                "strict_tools=False on EchoProvider to disable this check "
                "for tests that intentionally exercise unexpected tool_calls."
            )

        # Record the call
        self._call_history.append(
            {
                "messages": messages,
                "response": response,
                "config_overrides": config_overrides,
                "runtime_config": runtime_config,
                "tools": tools,
                "kwargs": kwargs,
            }
        )

        return response

    async def stream_complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[LLMStreamResponse]:
        """Stream echo response character by character.

        Args:
            messages: Input messages or prompt
            config_overrides: Optional dict to override config fields for this
                request (any field in ``ALLOWED_CONFIG_OVERRIDES``)
            tools: Optional list of Tool objects (forwarded to complete())
            **kwargs: As in :meth:`complete`.

        Yields:
            Streaming response chunks with tool_calls on final chunk, and
            ``metadata["prompt_truncated"]`` there when the prompt was cut.
        """
        if not self._is_initialized:
            await self.initialize()

        # Get full response (forwards tools to complete())
        response = await self.complete(
            messages, config_overrides=config_overrides, tools=tools, **kwargs
        )

        final_metadata = (
            {"prompt_truncated": response.metadata["prompt_truncated"]}
            if "prompt_truncated" in response.metadata
            else {}
        )

        # Handle empty content (e.g. tool_call_response with content="")
        if not response.content:
            yield LLMStreamResponse(
                delta="",
                is_final=True,
                finish_reason=response.finish_reason or "stop",
                truncated=response.truncated,
                usage=response.usage,
                tool_calls=response.tool_calls,
                model=response.model,
                metadata=final_metadata,
            )
            return

        # Stream character by character
        for i, char in enumerate(response.content):
            is_final = i == len(response.content) - 1

            yield LLMStreamResponse(
                delta=char,
                is_final=is_final,
                finish_reason=response.finish_reason if is_final else None,
                truncated=response.truncated if is_final else False,
                usage=response.usage if is_final else None,
                tool_calls=response.tool_calls if is_final else None,
                model=response.model if is_final else None,
                metadata=final_metadata if is_final else {},
            )

            # Optional delay for realistic streaming
            if self.stream_delay > 0:
                import asyncio

                await asyncio.sleep(self.stream_delay)

    def _fit_prompt_window(
        self, messages: List[LLMMessage], model: str, *, truncate: bool
    ) -> tuple[List[LLMMessage], Dict[str, Any] | None]:
        """Hold a conversation to ``options["prompt_window"]``, counted in words.

        Synthetic, as the embedding window is: it claims nothing about how any
        server counts or cuts. A conversation that fits, or no window at all,
        is returned unchanged. Over the window, ``"refuse"`` raises and
        ``"truncate"`` keeps the last *window* words --- whole messages from the
        end, then the tail of the one at the boundary --- and reports the cut.

        Returns:
            The messages to answer, and the ``metadata["prompt_truncated"]``
            value when they were cut.

        Raises:
            ContextLengthExceededError: Over the window, and not *truncate*.
        """
        window = self.prompt_window
        if window is None:
            return messages, None
        counts = [len((message.content or "").split()) for message in messages]
        total = sum(counts)
        if total <= window:
            return messages, None
        if not truncate:
            raise ContextLengthExceededError(
                f"EchoProvider prompt has {total} words, over the {window}-word window",
                prompt_tokens=total,
                context_window=window,
            )
        kept: List[LLMMessage] = []
        budget = window
        for message, count in zip(reversed(messages), reversed(counts), strict=True):
            if budget <= 0:
                break
            if count <= budget:
                kept.append(message)
                budget -= count
            else:
                tail = " ".join((message.content or "").split()[-budget:])
                kept.append(replace(message, content=tail))
                budget = 0
        kept.reverse()
        return kept, self._report_prompt_truncated(model, total, window)

    async def embed(
        self, texts: Union[str, List[str]], **kwargs: Any
    ) -> Union[List[float], List[List[float]]]:
        """Generate deterministic mock embeddings, at the requested width.

        Echo's width is synthetic, so it can honor any width asked for --- by
        ``LLMConfig.dimensions``, by the legacy ``options["embedding_dim"]``,
        or per call. That matters beyond Echo itself: a testing provider whose
        vectors ignore the width its config states makes every test written
        against that config a demonstration of the defect rather than a guard
        against it.

        The window is synthetic too: ``options["embedding_window"]``, a word
        count. A text with more words than that is refused under
        ``embedding_overflow="refuse"``, and under ``"truncate"`` embedded as
        its first *window* words and reported, as a real provider would.
        Echo knows exactly which texts it cut, so unlike a server-measured
        report its positions are never approximate.

        Args:
            texts: Input text(s)
            **kwargs: ``dimensions`` (int) overrides the configured width for
                this call. Other keys are ignored.

        Returns:
            Embedding vector(s)

        Raises:
            ContextLengthExceededError: A text has more words than the window
                and the policy is ``"refuse"``.
        """
        truncate = self.embedding_overflow_policy() == "truncate"
        if not self._is_initialized:
            await self.initialize()

        self._embed_history.append({"texts": texts, "kwargs": kwargs})

        requested = self._requested_embedding_dimensions(kwargs)
        width = self.embedding_dim if requested is None else requested
        batch = [texts] if isinstance(texts, str) else list(texts)

        window = self.embedding_window
        cut: list[int] = []
        if window is not None:
            for position, text in enumerate(batch):
                words = text.split()
                if len(words) <= window:
                    continue
                if not truncate:
                    raise ContextLengthExceededError(
                        f"EchoProvider embedding input at position {position} has "
                        f"{len(words)} words, over the {window}-word window"
                    )
                batch[position] = " ".join(words[:window])
                cut.append(position)
            self._warn_embedding_truncated(cut, window)

        vectors = [self._generate_embedding(text, width) for text in batch]
        return vectors[0] if isinstance(texts, str) else vectors
