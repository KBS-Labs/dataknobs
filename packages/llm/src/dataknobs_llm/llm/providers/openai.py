# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""OpenAI LLM provider implementation.

This module provides OpenAI API integration for dataknobs-llm, supporting:
- GPT-4, GPT-3.5-turbo, and other OpenAI chat models
- Text embeddings (ada-002, etc.)
- Function calling / tool use
- Streaming responses
- JSON mode for structured outputs
- Vision models (GPT-4V)

The OpenAIProvider uses the official OpenAI Python SDK and supports all
standard OpenAI API parameters.

Example:
    ```python
    from dataknobs_llm.llm.providers import OpenAIProvider
    from dataknobs_llm.llm.base import LLMConfig

    # Create provider
    config = LLMConfig(
        provider="openai",
        model="gpt-4",
        api_key="sk-...",  # or set OPENAI_API_KEY env var
        temperature=0.7,
        max_tokens=500
    )

    async with OpenAIProvider(config) as llm:
        # Simple completion
        response = await llm.complete("What is Python?")
        print(response.content)

        # Streaming
        async for chunk in llm.stream_complete("Tell a story"):
            print(chunk.delta, end="", flush=True)

        # Embeddings
        embedding = await llm.embed("sample text")
        print(f"Dimensions: {len(embedding)}")
    ```

See Also:
    - OpenAI API Documentation: https://platform.openai.com/docs
    - openai Python package: https://github.com/openai/openai-python
"""

import functools
import json
import logging
import os
from typing import TYPE_CHECKING, Any, Dict, List, Union, AsyncIterator

from ..base import (
    LLMConfig,
    LLMMessage,
    LLMResponse,
    LLMStreamResponse,
    AsyncLLMProvider,
    ModelCapability,
    LLMAdapter,
    check_caller_payload,
    normalize_llm_config,
    reasoning_metadata,
    sdk_parameters,
)
from ..model_profile import (
    BundledResourceSource,
    CallableModelMetadataSource,
    ConfigOverrideSource,
    LayeredModelProfileResolver,
    ModelProfile,
)
from ..profile_detection import ProfileDetectionMixin
from ..server_info import ServerInfo
from dataknobs_llm.prompts import AsyncPromptBuilder

if TYPE_CHECKING:
    from dataknobs_config.config import Config

logger = logging.getLogger(__name__)


#: OpenAI model-id substrings that carry tool-calling + JSON mode. Matched as
#: lowercased substrings. Every modern GPT chat model supports tools + JSON mode,
#: so the bare ``gpt`` family is included (embedding models are branched out
#: before this check); the reasoning ``o``-series is listed explicitly. Consumed
#: only by the last-resort heuristic (:func:`_openai_heuristic`) — a model listed
#: in the bundled resource resolves its capabilities from there.
_TOOL_CAPABLE_FAMILIES: tuple[str, ...] = (
    "gpt",
    "o1",
    "o3",
    "o4",
)

#: OpenAI model-id substrings that carry vision (multimodal input).
_VISION_CAPABLE_FAMILIES: tuple[str, ...] = (
    "gpt-4o",
    "gpt-4.1",
    "gpt-5",
    "o1",
    "o3",
    "o4",
    "vision",
)


def _openai_heuristic(model: str) -> ModelProfile:
    """Last-resort capability source: family-substring rules for unlisted models.

    The corrected, demoted form of the old inline ``_detect_capabilities`` logic.
    It contributes only the ``capabilities`` facet (ceilings / pricing /
    ``rejected_params`` / ``param_remaps`` come from the bundled resource for known
    models). Lowest precedence in the resolver, so a model present in
    ``openai_models.yaml`` resolves its capabilities from that resource; this only
    classifies an *unlisted* (e.g. brand-new) family by name.
    """
    model_lower = model.lower()
    capabilities = {
        ModelCapability.TEXT_GENERATION,
        ModelCapability.CHAT,
        ModelCapability.STREAMING,
    }
    # Embedding models are a disjoint family (no chat/tool capabilities).
    if "embedding" in model_lower or model_lower.startswith("text-embedding-"):
        capabilities.add(ModelCapability.EMBEDDINGS)
        # The 3-series takes a `dimensions` parameter; ada-002 rejects it.
        # Named here as well as in the bundled resource so a 3-series model
        # the table does not yet list still resolves the right answer.
        if model_lower.startswith("text-embedding-3-"):
            capabilities.add(ModelCapability.EMBEDDING_DIMENSIONS)
        return ModelProfile(capabilities=frozenset(capabilities))
    capabilities.add(ModelCapability.CODE)
    if any(m in model_lower for m in _TOOL_CAPABLE_FAMILIES):
        capabilities |= {
            ModelCapability.FUNCTION_CALLING,
            ModelCapability.JSON_MODE,
        }
    if any(m in model_lower for m in _VISION_CAPABLE_FAMILIES):
        capabilities.add(ModelCapability.VISION)
    return ModelProfile(capabilities=frozenset(capabilities))


#: The stateless lower-precedence OpenAI model-metadata sources — module
#: singletons. OpenAI serves no ceilings / capabilities / pricing on its live
#: Models API, so (unlike Anthropic) there is **no** ``LiveApiSource``: the bundled
#: resource is the primary declarative source, the heuristic a last resort, and a
#: consumer's ``LLMConfig.model_profile_overrides`` (prepended per config in
#: :meth:`OpenAIProvider._profile_resolver`) wins over both.
_OPENAI_RESOURCE_SOURCE = BundledResourceSource.from_resource(
    "dataknobs_llm.llm.providers", "data/openai_models.yaml"
)
_OPENAI_HEURISTIC_SOURCE = CallableModelMetadataSource("heuristic", _openai_heuristic)


class OpenAIAdapter(LLMAdapter):
    """Adapter for OpenAI API format."""

    def adapt_messages(
        self,
        messages: List[LLMMessage],
        system_prompt: str | None = None,
    ) -> List[Dict[str, Any]]:
        """Convert messages to OpenAI format.

        Handles assistant messages with ``tool_calls`` and tool result
        messages (``role="tool"``) so that multi-turn tool calling
        conversations retain full structured history.

        ``system_prompt`` is accepted for interface compatibility but
        ignored — OpenAI passes system content as a normal message.

        Args:
            messages: Standard LLMMessage list.
            system_prompt: Accepted for interface compatibility but
                ignored — OpenAI passes system content as a normal message.

        Returns:
            List of message dicts in OpenAI format.
        """
        adapted = []
        for msg in messages:
            message: Dict[str, Any] = {
                "role": msg.role,
                "content": msg.content,
            }
            if msg.name:
                message["name"] = msg.name
            if msg.function_call:
                message["function_call"] = msg.function_call
            # Include tool_call_id on tool result messages so OpenAI can
            # pair results with the specific tool invocation.
            if msg.role == "tool":
                if msg.tool_call_id:
                    message["tool_call_id"] = msg.tool_call_id
                elif msg.name:
                    # Fallback for backward compat with messages stored
                    # before tool_call_id was available.
                    logger.warning(
                        "Tool result message for '%s' has no tool_call_id; "
                        "falling back to name. OpenAI may reject this.",
                        msg.name,
                    )
                    message["tool_call_id"] = msg.name
                else:
                    logger.warning(
                        "Tool result message has no tool_call_id or name; "
                        "using 'unknown'. OpenAI will likely reject this.",
                    )
                    message["tool_call_id"] = "unknown"
            # Include tool_calls on assistant messages so the model
            # retains structured memory of what it called.
            if msg.tool_calls and msg.role == "assistant":
                message["tool_calls"] = [
                    {
                        "id": tc.id or "",
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            # A mapping, whether the call came from a provider
                            # parse or from ToolCall.from_dict, so there is no
                            # already-encoded string arm to preserve here.
                            "arguments": json.dumps(tc.parameters),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            adapted.append(message)
        return adapted

    def adapt_response(self, response: Any) -> LLMResponse:
        """Convert OpenAI response to standard format.

        Args:
            response: OpenAI ``ChatCompletion`` object from the SDK.

        Returns:
            Standard ``LLMResponse`` with content, tool_calls, and usage.
            ``metadata["system_fingerprint"]`` names the backend configuration
            that answered, when the response carries one, and
            ``metadata["thinking"]`` is the reasoning an OpenAI-compatible
            server sent (:meth:`reasoning_text`).

        Raises:
            ValidationError: If a tool call carries arguments that are not a
                JSON object (see :meth:`LLMAdapter.tool_call_parameters`).
        """
        choice = response.choices[0]
        message = choice.message

        return LLMResponse(
            content=message.content or "",
            # OpenAI sends each call's arguments as a JSON-encoded string.
            tool_calls=self.build_tool_calls(
                (tc.function.name, tc.function.arguments, tc.id)
                for tc in (getattr(message, "tool_calls", None) or [])
            ),
            model=response.model,
            finish_reason=choice.finish_reason,
            # OpenAI signals a token-budget cut-off with finish_reason
            # 'length' — the same silent-truncation hazard as Anthropic's
            # 'max_tokens' (see LLMResponse.truncated).
            truncated=choice.finish_reason == "length",
            usage=self.adapt_usage(response.usage),
            metadata=self.response_metadata(
                getattr(response, "system_fingerprint", None),
                thinking=self.reasoning_text(message),
            ),
        )

    @staticmethod
    def reasoning_text(message: Any) -> str:
        """The reasoning on a message or a stream's delta, or ``""``.

        OpenAI's own Chat Completions API returns none, only a count of the
        tokens. Servers that speak its protocol do return it, in a field the
        SDK does not declare: ``reasoning`` (Ollama's ``/v1``, vLLM,
        OpenRouter) or ``reasoning_content`` (DeepSeek, earlier vLLM).
        """
        for name in ("reasoning", "reasoning_content"):
            value = getattr(message, name, None)
            if isinstance(value, str) and value:
                return value
        return ""

    @staticmethod
    def adapt_usage(usage: Any) -> Dict[str, int] | None:
        """A response's or a stream's ``usage`` object in the standard shape."""
        if not usage:
            return None
        return {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        }

    @staticmethod
    def response_metadata(system_fingerprint: str | None, *, thinking: str = "") -> Dict[str, Any]:
        """What a response keeps in ``metadata``, buffered or streamed.

        ``system_fingerprint`` identifies the backend configuration that
        served the request; with the response's ``model`` it says which build
        answered. Absent when the server sends none, as *thinking* is.
        """
        metadata = reasoning_metadata(thinking)
        if system_fingerprint:
            metadata["system_fingerprint"] = system_fingerprint
        return metadata

    def adapt_config(self, config: LLMConfig) -> Dict[str, Any]:
        """Convert config to OpenAI parameters."""
        gen = config.generation_params()
        params: Dict[str, Any] = {
            "model": config.model,
        }
        # Map canonical names to OpenAI names (most are 1:1)
        for key in (
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "max_tokens",
            "seed",
        ):
            if key in gen:
                params[key] = gen[key]
        # OpenAI uses 'stop' instead of 'stop_sequences'
        if "stop_sequences" in gen:
            params["stop"] = gen["stop_sequences"]
        if config.logit_bias:
            params["logit_bias"] = config.logit_bias
        if config.user_id:
            params["user"] = config.user_id
        if config.response_schema is not None:
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "reply",
                    "schema": config.response_schema,
                    # Without ``strict`` OpenAI follows the schema as guidance.
                    "strict": config.response_schema_strict,
                },
            }
        elif config.response_format == "json":
            params["response_format"] = {"type": "json_object"}
        if config.functions:
            params["functions"] = config.functions
        if config.function_call:
            params["function_call"] = config.function_call

        return params

    def adapt_tools(self, tools: list[Any]) -> list[Dict[str, Any]]:
        """Convert Tool objects to OpenAI tools format.

        Args:
            tools: List of Tool objects with ``name``, ``description``,
                and ``schema`` attributes.

        Returns:
            List of OpenAI tool definitions.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.schema if hasattr(tool, "schema") else {},
                },
            }
            for tool in tools
        ]


#: What ``_build_api_kwargs`` builds itself: the request's frame, and the wire
#: names of config fields. A keyword naming one is not placeable, so a config
#: field reaches the wire only as the config field. ``response_format`` is
#: absent: its dict form is OpenAI's own parameter.
_OPENAI_BUILT = frozenset(
    {
        "model",
        "messages",
        "tools",
        "stream",
        "stream_options",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "user",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "functions",
        "function_call",
    }
)


@functools.cache
def _openai_sdk_arguments() -> frozenset[str]:
    """The parameters ``chat.completions.create`` takes."""
    from openai.resources.chat.completions import AsyncCompletions

    return sdk_parameters(AsyncCompletions.create)


def _openai_placeable() -> frozenset[str]:
    """The parameters ``chat.completions.create`` takes that a caller may set."""
    return _openai_sdk_arguments() - _OPENAI_BUILT


class OpenAIProvider(ProfileDetectionMixin, AsyncLLMProvider):
    """OpenAI LLM provider with full API support.

    Provides async access to OpenAI's chat, completion, embedding, and
    function calling APIs. Supports all GPT models including GPT-4, GPT-3.5,
    and specialized models (vision, embeddings).

    Features:
        - Full GPT-4 and GPT-3.5-turbo support
        - Streaming responses for real-time output
        - Function calling for tool use
        - JSON mode for structured outputs
        - Embeddings for semantic search
        - Custom API endpoints (e.g., Azure OpenAI)
        - Automatic retry with rate limiting
        - Cost tracking

    Example:
        ```python
        from dataknobs_llm.llm.providers import OpenAIProvider
        from dataknobs_llm.llm.base import LLMConfig, LLMMessage

        # Basic usage
        config = LLMConfig(
            provider="openai",
            model="gpt-4",
            api_key="sk-...",
            temperature=0.7
        )

        async with OpenAIProvider(config) as llm:
            # Simple question
            response = await llm.complete("Explain async/await")
            print(response.content)

            # Multi-turn conversation
            messages = [
                LLMMessage(role="system", content="You are a coding tutor"),
                LLMMessage(role="user", content="How do I use asyncio?")
            ]
            response = await llm.complete(messages)

        # JSON mode for structured output
        json_config = LLMConfig(
            provider="openai",
            model="gpt-4",
            response_format="json",
            system_prompt="Return JSON only"
        )

        llm = OpenAIProvider(json_config)
        await llm.initialize()
        response = await llm.complete(
            "List 3 Python libraries as JSON: {name, description}"
        )
        import json
        data = json.loads(response.content)

        # With Azure OpenAI: the model is the deployment's name
        azure_config = LLMConfig(
            provider="openai",
            model="my-gpt4-deployment",
            api_base="https://your-resource.openai.azure.com/openai/v1/",
            api_key="azure-key"
        )

        # Tool calling
        from dataknobs_llm import Tool

        class SearchTool(Tool):
            def __init__(self):
                super().__init__("search", "Search for information")

            @property
            def schema(self):
                return {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                }

            async def execute(self, query: str):
                return f"results for {query}"

        response = await llm.complete(messages, tools=[SearchTool()])
        for call in response.tool_calls or []:
            print(f"Call: {call.name} with {call.parameters}")
        ```

    Args:
        config: LLMConfig, dataknobs Config, or dict with provider settings
        prompt_builder: Optional AsyncPromptBuilder for prompt rendering

    Attributes:
        adapter (OpenAIAdapter): Format adapter for OpenAI API
        _client: OpenAI AsyncOpenAI client instance

    See Also:
        LLMConfig: Configuration options
        AsyncLLMProvider: Base provider interface
        OpenAIAdapter: Format conversion
    """

    # A schema is sent as a ``json_schema`` response format, strict unless
    # ``response_schema_strict`` is off.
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
        self.adapter = OpenAIAdapter()

    # Same finding as ``AsyncLLMProvider.initialize`` one level up, and the
    # same answer: ``LLMProvider`` declares the pair sync, so the whole async
    # subtree contradicts its own base. Resolving it moves the pair down into
    # ``SyncLLMProvider`` --- a public-ABC contract change needing consumer
    # verification, argued and deferred where the base declares it. Suppressed
    # here for that decision, not because this override is wrong.
    async def initialize(self) -> None:  # type: ignore[override]
        """Initialize OpenAI client."""
        try:
            import openai

            api_key = self.config.api_key or os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key not provided")

            self._client = openai.AsyncOpenAI(
                api_key=api_key,
                # Empty is unset: the SDK would take "" as the address.
                base_url=self.config.api_base or None,
                timeout=self.config.timeout,
                # A redirect sends the text again, to a host the check never saw.
                http_client=(
                    None
                    if self.config.allowed_destinations is None
                    else openai.DefaultAsyncHttpxClient(follow_redirects=False)
                ),
            )
            await self._check_start()
            self._is_initialized = True
        except ImportError as e:
            raise ImportError(
                "openai package not installed. Install with: pip install openai"
            ) from e

    async def _close_client(self) -> None:
        """Close the OpenAI client."""
        if self._client:
            await self._client.close()

    def _detect_server_info(self) -> ServerInfo | None:
        """The address the SDK client was built with; ``None`` before :meth:`initialize`.

        The client's rather than ``api_base``, since the SDK reads
        ``OPENAI_BASE_URL`` when the configuration names no address.
        """
        if self._client is None:
            return None
        return ServerInfo(kind="openai", endpoint=str(self._client.base_url))

    async def _probe_model_available(self) -> bool:
        """Authoritative liveness probe — membership in the Models API list.

        OpenAI's Models API is the live availability signal; no OpenAI profile
        source sets the ``available`` facet (the heuristic emits only capabilities;
        the bundled resource carries no ``available``). The inherited
        :meth:`~..profile_detection.ProfileDetectionMixin.validate_model` honors a
        ``model_profile_overrides.available`` pin before reaching here (aligning
        OpenAI with HuggingFace / Ollama / Bedrock); with no pin this preserves the
        pre-binding behavior exactly (always list, check membership).
        """
        try:
            models = await self._client.models.list()
            model_ids = [m.id for m in models.data]
            return self.config.model in model_ids
        except Exception:
            return False

    def _profile_resolver(self, config: LLMConfig) -> LayeredModelProfileResolver:
        """Compose the OpenAI model-profile resolver for *config*.

        Precedence (highest first): config override → bundled resource →
        heuristic. There is no live source — OpenAI's Models API serves only
        model ids, so ceilings / capabilities / pricing / request-shape rules are
        maintained-fallback (the resource), a corrected family heuristic backs
        unlisted models, and ``LLMConfig.model_profile_overrides`` wins per facet.
        """
        return LayeredModelProfileResolver(
            [
                ConfigOverrideSource(getattr(config, "model_profile_overrides", None)),
                _OPENAI_RESOURCE_SOURCE,
                _OPENAI_HEURISTIC_SOURCE,
            ]
        )

    def _placeable_wire_kwargs(self) -> frozenset[str]:
        """What ``chat.completions.create`` takes, less what this provider builds.

        Read from the SDK's signature, which is closed, so it is OpenAI's own
        list: ``user``, ``n``, ``logprobs``, a dict ``response_format`` and the
        rest. Placed at the top level of the request.
        """
        return _openai_placeable()

    def _build_api_kwargs(
        self, config: LLMConfig, extra: Dict[str, Any] | None = None
    ) -> Dict[str, Any]:
        """Build OpenAI API params with the family's request-shape rules applied.

        Single choke point shared by ``complete`` and ``stream_complete``.
        Delegates the request-shaping front-half to the base
        :meth:`~..base.LLMProvider._shape_request_params` (resolves constraints
        once, drops family-rejected sampling params, clamps ``max_tokens`` to the
        ceiling — all in canonical config space, and checks *extra*), then adapts
        the shaped config to OpenAI wire params, merges the wire-only keywords,
        and applies any wire-level
        :meth:`~..base.LLMProvider._apply_param_remaps` (e.g. the reasoning-family
        ``max_tokens`` → ``max_completion_tokens`` rename).

        *config* comes from :meth:`_resolve_call`, which has already applied a
        config-field keyword (``max_tokens=``, ``temperature=``) as an override,
        so it is clamped, dropped and renamed like one. *extra* holds only
        keywords OpenAI takes that are not config fields (``n``, a
        ``response_format`` dict such as ``{"type": "json_object"}``); they are
        merged **before** the remap. A caller's ``extra_body`` may not carry a
        field the request builds or the SDK takes as an argument
        (:func:`~..base.check_caller_payload`). An unknown model resolves an
        all-permissive profile, so this is a pass-through for it.
        """
        shaped_config, wire_extra, constraints = self._shape_request_params(config, extra)
        wire = self.adapter.adapt_config(shaped_config)
        if "extra_body" in wire_extra:
            wire_extra["extra_body"] = check_caller_payload(
                "extra_body",
                wire_extra["extra_body"],
                _OPENAI_BUILT | _openai_sdk_arguments(),
            )
        wire.update(wire_extra)
        return self._apply_param_remaps(wire, constraints.param_remaps)

    def _translate_api_error(self, exc: Exception) -> Exception | None:
        """Translate a raw OpenAI SDK error into a dataknobs exception.

        Lets consumers catch by a dataknobs exception type instead of coupling
        to the ``openai`` SDK's classes. Does the SDK-specific gate (is this an
        ``openai.APIError``?) and extraction (status, ``retry-after``), then
        defers the status→type policy to
        :meth:`~dataknobs_llm.llm.base.LLMProvider._dataknobs_error_for_status`:

        - 429 → :class:`~dataknobs_common.exceptions.RateLimitError`
          (with ``retry_after`` when the header is present),
        - a context-window-overflow 400 (identified by the ``code`` or message)
          → :class:`~dataknobs_llm.exceptions.ContextLengthExceededError`,
        - any other 400 → :class:`~dataknobs_common.exceptions.ValidationError`,
        - 401/403 and any other OpenAI API error (other status, connection,
          timeout — which carry no ``status_code``) →
          :class:`~dataknobs_common.exceptions.OperationError`.

        Returns ``None`` for a non-OpenAI exception so the caller re-raises it
        unchanged (a bug in our own code is never masked as an API error). The
        original SDK error is preserved on ``__cause__`` — callers raise
        ``... from exc``.
        """
        try:
            import openai
        except ImportError:  # pragma: no cover - openai is installed post-init
            return None
        if not isinstance(exc, openai.APIError):
            return None
        status = getattr(exc, "status_code", None)
        response = getattr(exc, "response", None)
        retry_after = self._retry_after_from_headers(getattr(response, "headers", None))
        return self._dataknobs_error_for_status(
            status,
            str(exc),
            retry_after=retry_after,
            code=getattr(exc, "code", None),
        )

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
                override; any other must be a parameter ``chat.completions.create``
                takes (``user``, a ``response_format`` dict, ...), or it is
                refused by name (:meth:`_resolve_call`).
        """
        if not self._is_initialized:
            await self.initialize()

        # The call's settings: config-field keywords applied as overrides,
        # every other keyword checked as one OpenAI takes.
        runtime_config, wire_extra = self._resolve_call(config_overrides, kwargs)

        # Convert string to message list
        if isinstance(messages, str):
            messages = [LLMMessage(role="user", content=messages)]

        # Add system prompt if configured
        if runtime_config.system_prompt and messages[0].role != "system":
            messages.insert(0, LLMMessage(role="system", content=runtime_config.system_prompt))

        # Adapt messages and config (drops rejected params, clamps max_tokens,
        # applies the family's wire-param remaps — no-op for permissive models).
        adapted_messages = self.adapter.adapt_messages(messages)
        params = self._build_api_kwargs(runtime_config, wire_extra)

        # Handle tools if provided
        if tools:
            params["tools"] = self.adapter.adapt_tools(tools)

        # Make API call
        await self._check_route(runtime_config.model)
        response = await self._call_api(
            lambda: self._client.chat.completions.create(messages=adapted_messages, **params)
        )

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
                override; any other must be a parameter ``chat.completions.create``
                takes (``user``, a ``response_format`` dict, ...), or it is
                refused by name (:meth:`_resolve_call`).
        """
        if not self._is_initialized:
            await self.initialize()

        # The call's settings: config-field keywords applied as overrides,
        # every other keyword checked as one OpenAI takes.
        runtime_config, wire_extra = self._resolve_call(config_overrides, kwargs)

        # Convert string to message list
        if isinstance(messages, str):
            messages = [LLMMessage(role="user", content=messages)]

        # Add system prompt if configured
        if runtime_config.system_prompt and messages[0].role != "system":
            messages.insert(0, LLMMessage(role="system", content=runtime_config.system_prompt))

        # Adapt messages and config (drops rejected params, clamps max_tokens,
        # applies the family's wire-param remaps — no-op for permissive models).
        adapted_messages = self.adapter.adapt_messages(messages)
        params = self._build_api_kwargs(runtime_config, wire_extra)
        params["stream"] = True
        # A stream reports usage only when asked, in a chunk of its own with
        # no choices, after the chunk carrying finish_reason.
        params["stream_options"] = {"include_usage": True}

        # Handle tools if provided
        if tools:
            params["tools"] = self.adapter.adapt_tools(tools)

        # Stream API call
        await self._check_route(runtime_config.model)
        stream = await self._call_api(
            lambda: self._client.chat.completions.create(messages=adapted_messages, **params)
        )

        # Accumulate tool call deltas across chunks. OpenAI sends them
        # incrementally via delta.tool_calls[i].index.
        tool_call_accumulators: dict[int, dict[str, Any]] = {}
        # What the final chunk reports, gathered as the chunks arrive: the
        # finish reason, then the usage chunk after it, so the final chunk is
        # built once the stream has ended.
        finish_reason: str | None = None
        usage: Dict[str, int] | None = None
        answered_model: str | None = None
        system_fingerprint: str | None = None
        content: list[str] = []
        thinking: list[str] = []

        # Iterate through the translating wrapper so a vendor error surfacing
        # mid-stream (rate limit, connection drop) is translated too — not
        # just the create() above.
        async for chunk in self._iter_translated(stream):
            answered_model = chunk.model or answered_model
            system_fingerprint = getattr(chunk, "system_fingerprint", None) or system_fingerprint
            usage = self.adapter.adapt_usage(getattr(chunk, "usage", None)) or usage
            choice = chunk.choices[0] if chunk.choices else None
            if not choice:
                continue

            delta = choice.delta
            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason

            # Accumulate tool call deltas
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_call_accumulators:
                        tool_call_accumulators[idx] = {
                            "id": "",
                            "name": "",
                            "arguments": "",
                        }
                    acc = tool_call_accumulators[idx]
                    if tc_delta.id:
                        acc["id"] += tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            acc["name"] += tc_delta.function.name
                        if tc_delta.function.arguments:
                            acc["arguments"] += tc_delta.function.arguments

            if piece := self.adapter.reasoning_text(delta):
                thinking.append(piece)
                yield LLMStreamResponse(delta="", metadata=reasoning_metadata(piece))
            if delta.content:
                content.append(delta.content)
                yield LLMStreamResponse(delta=delta.content, is_final=False)

        if finish_reason is None:
            # The server ended the stream without saying why the answer
            # stopped, so there is no final chunk to report; the caller sees
            # the stream end without one, and this says why.
            logger.warning(
                "OpenAI stream for model %s ended without a finish reason: no final "
                "chunk, so no usage or tool calls are reported",
                answered_model or runtime_config.model,
            )
            return
        # The content was delivered in deltas, and is here for the analysis.
        final_chunk = LLMStreamResponse.final_from(
            self._analyze_response(
                LLMResponse(
                    content="".join(content),
                    model=answered_model or runtime_config.model,
                    finish_reason=finish_reason,
                    truncated=finish_reason == "length",
                    usage=usage,
                    tool_calls=self.adapter.build_tool_calls(
                        (acc["name"], acc["arguments"], acc["id"])
                        for _, acc in sorted(tool_call_accumulators.items())
                    ),
                    metadata=self.adapter.response_metadata(
                        system_fingerprint, thinking="".join(thinking)
                    ),
                )
            )
        )
        yield final_chunk

    async def embed(
        self, texts: Union[str, List[str]], **kwargs: Any
    ) -> Union[List[float], List[List[float]]]:
        """Generate embeddings, at the requested width where the model allows it.

        The 3-series (``text-embedding-3-small`` / ``-3-large``) accepts a
        ``dimensions`` parameter and returns vectors of that length;
        ``text-embedding-ada-002`` does not and rejects the parameter, so the
        request is forwarded only for a model that advertises
        :attr:`~dataknobs_llm.llm.base.ModelCapability.EMBEDDING_DIMENSIONS`.
        Where it cannot be forwarded the answer is checked instead — one rule
        for both, so no stated width is silently dropped.

        Forwarding this is not a formality on OpenAI. A consumer asking
        ``text-embedding-3-large`` for 512 and receiving 3072 gets valid
        vectors, six times wider than requested, at six times the storage —
        and pays for the difference.

        Args:
            texts: A single text or a batch.
            **kwargs: ``dimensions`` (int) overrides ``LLMConfig.dimensions``
                for this call. Other keys are ignored.
        """
        # Refuses ``embedding_overflow="truncate"`` by name, before any request.
        self.embedding_overflow_policy()
        if not self._is_initialized:
            await self.initialize()

        if isinstance(texts, str):
            texts = [texts]
            single = True
        else:
            single = False

        model = self.config.model or "text-embedding-ada-002"
        requested = self._requested_embedding_dimensions(kwargs)
        params: Dict[str, Any] = {"input": texts, "model": model}
        forwardable = self._forwardable_embedding_dimensions(kwargs)
        if forwardable is not None:
            params["dimensions"] = forwardable

        await self._check_route(model)
        response = await self._call_api(lambda: self._client.embeddings.create(**params))

        embeddings = [e.embedding for e in response.data]
        self._check_embedding_width(embeddings, requested)
        return embeddings[0] if single else embeddings
