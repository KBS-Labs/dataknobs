# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Hybrid reasoning strategy — grounded retrieval + ReAct tool use.

Composes :class:`GroundedReasoning` (mandatory KB retrieval) with
:class:`ReActReasoning` (optional tool execution) into a single
pipeline:

1. **Grounded phase** — deterministic multi-source retrieval via
   :meth:`GroundedReasoning.retrieve_context`.  Always executes.
2. **Context injection** — retrieved KB context is injected into the
   system prompt so the LLM sees it alongside tool definitions.
3. **ReAct phase** — LLM decides whether/which tools to call.  If no
   tools are available or the LLM makes no tool calls, this degrades
   gracefully to a simple KB-augmented completion.
4. **Post-ReAct synthesis** — optional template-based formatting of
   the combined provenance (KB results + tool executions) using the
   grounded strategy's synthesis styles (conversational / structured /
   hybrid).
5. **Provenance merge** — grounded retrieval provenance is extended
   with tool execution records and stored in conversation metadata.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any, ClassVar

from dataknobs_common.structured_config import StructuredConfigConsumer

from dataknobs_bots.reasoning.base import (
    STAGE_RUNTIME_COMPONENTS,
    ReasoningStrategy,
    StrategyCapabilities,
)

if TYPE_CHECKING:
    from dataknobs_bots.prompts.resolver import PromptResolver
from dataknobs_bots.reasoning.grounded import GroundedReasoning
from dataknobs_bots.reasoning.grounded_config import GroundedSynthesisConfig
from dataknobs_bots.reasoning.hybrid_config import HybridReasoningConfig
from dataknobs_bots.reasoning.react import ReActReasoning
from dataknobs_bots.reasoning.react_config import ReActReasoningConfig

logger = logging.getLogger(__name__)


class HybridReasoning(StructuredConfigConsumer[HybridReasoningConfig], ReasoningStrategy):
    """Reasoning strategy combining grounded retrieval with ReAct tool use.

    Holds a :class:`GroundedReasoning` instance for the mandatory
    retrieval phase and a :class:`ReActReasoning` instance for the
    optional tool-use phase.  Neither child is visible to ``DynaBot``
    directly — ``HybridReasoning`` is the sole registered strategy.

    When no tools are provided, the ReAct phase degrades to a simple
    ``manager.complete()`` call — effectively becoming "grounded
    retrieval + KB-augmented LLM completion."

    Args:
        config: Hybrid reasoning configuration.

    Example:
        .. code-block:: python

            config = HybridReasoningConfig.from_dict({
                "grounded": {
                    "intent": {"mode": "extract", "num_queries": 3},
                    "retrieval": {"top_k": 5},
                },
                "react": {"max_iterations": 5},
            })
            strategy = HybridReasoning(config=config)
    """

    #: Typed config consumed via the ``StructuredConfigConsumer`` mixin.
    #: Construction flows through ``CONFIG_CLS`` (typed ``config=`` or a
    #: config dict); the injected collaborators (``knowledge_base``,
    #: ``prompt_resolver``) are NOT config — they travel through the
    #: mixin's ``components`` channel
    #: (``cls.from_config({...}, knowledge_base=kb, prompt_resolver=pr)``)
    #: and are consumed in :meth:`_setup`.
    CONFIG_CLS: ClassVar[type[HybridReasoningConfig]] = HybridReasoningConfig

    @classmethod
    def capabilities(cls) -> StrategyCapabilities:
        """Hybrid manages sources (grounded) and tools (react)."""
        return StrategyCapabilities(manages_sources=True, manages_tools=True)

    @classmethod
    def get_source_configs(cls, config: dict[str, Any]) -> list[dict[str, Any]]:
        """Sources live under the ``"grounded"`` sub-key for hybrid.

        Warns if a top-level ``"sources"`` key is present, since it is
        likely misplaced.
        """
        if config.get("sources"):
            logger.warning(
                "Hybrid strategy: top-level 'sources' key ignored; "
                "sources must be under 'grounded.sources'.",
            )
        grounded: dict[str, Any] = config.get("grounded", {})
        sources: list[dict[str, Any]] = grounded.get("sources", [])
        return sources

    def _setup(self) -> None:
        """Build the grounded + ReAct child strategies and auto-wrap the KB.

        The ``prompt_resolver`` and ``prompt_envelope`` collaborators
        (from the mixin's ``components`` channel) are forwarded to the
        grounded child via its own mixin entry point so the bot-wide
        envelope style chosen via ``DynaBotConfig.prompt_envelope``
        applies to the synthesis system prompt that hybrid emits through
        :meth:`_build_augmented_prompt`. The already-typed
        ``config.grounded`` is passed through
        ``GroundedReasoning.from_config`` without a dict round-trip.
        The ReAct child is built from a typed ``ReActReasoningConfig``
        with the wizard's per-reply runtime objects
        (:data:`~dataknobs_bots.reasoning.base.STAGE_RUNTIME_COMPONENTS`)
        when this strategy is a wizard stage's: its tools then run with
        the wizard's ``extra_context``, so a lifecycle tool reaches the
        wizard.  The stage's ``prompt_refresher`` is wrapped, so every
        iteration after the first is built on the stage's fresh prompt
        *with this reply's retrieved context* — handed through bare, it
        would replace the retrieved context from the second iteration on.
        A stage strategy is created per reply, so the context the wrapper
        reads belongs to one reply.  When a ``knowledge_base`` is injected and
        the config does not already declare a ``vector_kb`` source, it
        is auto-wrapped through the grounded child — the same guard the
        former ``from_config`` applied.
        """
        config = self.config
        prompt_resolver: PromptResolver | None = self.components.get("prompt_resolver")
        # Forward the bot-wide envelope so the grounded child renders
        # its synthesis-prompt KB block in the same style as the bot's
        # user-prompt context blocks. Without this, hybrid silently
        # used the grounded child's default markdown envelope even
        # when DynaBotConfig.prompt_envelope was "xml" or "prose".
        prompt_envelope = self.components.get("prompt_envelope")

        self._grounded = GroundedReasoning.from_config(
            config.grounded,
            prompt_resolver=prompt_resolver,
            prompt_envelope=prompt_envelope,
        )
        #: What the current reply retrieved, read by the wrapped refresher.
        self._retrieved_context = ""
        runtime = {
            name: value
            for name, value in self.components.items()
            if name in STAGE_RUNTIME_COMPONENTS
        }
        stage_refresher: Callable[[], str] | None = runtime.pop("prompt_refresher", None)
        if stage_refresher is not None:
            runtime["prompt_refresher"] = lambda: self._build_augmented_prompt(
                self._retrieved_context, stage_refresher()
            )
        self._react = ReActReasoning.from_config(
            ReActReasoningConfig(
                max_iterations=config.react_max_iterations,
                verbose=config.react_verbose,
                store_trace=config.react_store_trace,
            ),
            **runtime,
        )

        # Auto-wrap knowledge_base — same guard as GroundedReasoning.
        # Check the grounded child's config sources to avoid double-wrapping
        # when the config already declares a vector_kb source.
        knowledge_base = self.components.get("knowledge_base")
        has_vector_kb_source = any(s.source_type == "vector_kb" for s in config.grounded.sources)
        if knowledge_base is not None and not has_vector_kb_source:
            self.set_knowledge_base(knowledge_base)

    @property
    def grounded_strategy(self) -> GroundedReasoning:
        """The grounded child strategy used for KB retrieval."""
        return self._grounded

    # ------------------------------------------------------------------
    # Source / knowledge base management (delegated to grounded)
    # ------------------------------------------------------------------

    def set_knowledge_base(self, knowledge_base: Any) -> None:
        """Set the default knowledge base on the grounded child."""
        self._grounded.set_knowledge_base(knowledge_base)

    def add_source(self, source: Any) -> None:
        """Add a grounded source to the retrieval phase."""
        self._grounded.add_source(source)

    # ------------------------------------------------------------------
    # Provider management
    # ------------------------------------------------------------------

    def providers(self) -> dict[str, Any]:
        """Return providers from both child strategies."""
        result = self._grounded.providers()
        result.update(self._react.providers())
        return result

    def set_provider(self, role: str, provider: Any) -> bool:
        """Inject provider into all accepting children.

        Both children are given the opportunity to accept the provider
        for the given role — no early return after the first acceptance.
        """
        grounded_accepted = self._grounded.set_provider(role, provider)
        react_accepted = self._react.set_provider(role, provider)
        return grounded_accepted or react_accepted

    async def close(self) -> None:
        """Release resources held by both child strategies.

        The grounded + ReAct children are always built internally by
        :meth:`_setup` (there is no injection path for them), so this
        strategy owns them and closes both. Each child in turn gates its
        own collaborators — the grounded child closes only the sources /
        extractor it owns and never the shared query provider or KB — so
        a KB shared with the owning bot is never torn down here.
        """
        await self._grounded.close()
        await self._react.close()

    # ------------------------------------------------------------------
    # Core pipeline — generate()
    # ------------------------------------------------------------------

    async def generate(
        self,
        manager: Any,
        llm: Any,
        tools: list[Any] | None = None,
        *,
        system_prompt_override: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Execute the hybrid pipeline: grounded retrieval → ReAct tool loop.

        1. Run deterministic KB retrieval (always executes).
        2. Inject retrieved context into the system prompt.
        3. Run ReAct tool loop (may be zero iterations if no tools/calls).
        4. Collect tool executions from ReAct.
        5. Merge provenance (grounded + tool executions) — must happen
           before synthesis so templates can render tool execution records.
        6. Apply post-ReAct synthesis formatting if configured.

        Args:
            manager: Conversation manager (ReasoningManagerProtocol).
            llm: Bot's main LLM provider.
            tools: Optional tools for the ReAct phase.
            system_prompt_override: The prompt the retrieved context is
                built on (a wizard stage's prompt); the conversation's
                system prompt when ``None``.
            **kwargs: Forwarded to ``manager.complete()``.
        """
        # Defensive clear — same pattern as ReActReasoning.generate().
        # Prevents accumulation if caller skips get_and_clear_tool_executions().
        self._tool_executions.clear()

        # Phase 1: Grounded retrieval (always runs)
        context, provenance = await self._grounded.retrieve_context(manager, llm)

        # Phase 2: Context injection, built on the caller's prompt
        self._retrieved_context = context
        augmented_prompt = self._build_augmented_prompt(
            context, self._base_system_prompt(manager, system_prompt_override)
        )

        # Phase 3: ReAct tool loop
        response = await self._react.generate(
            manager,
            llm,
            tools=tools,
            system_prompt_override=augmented_prompt,
            **kwargs,
        )

        # Phase 4: Collect tool executions from ReAct
        react_executions = self._react.get_and_clear_tool_executions()
        self._tool_executions.extend(react_executions)

        # Phase 5: Merge provenance
        self._merge_provenance(manager, provenance, react_executions)

        # Phase 6: Post-ReAct synthesis formatting
        response = self._apply_post_react_synthesis(
            response,
            context,
            manager,
            provenance,
            system_prompt=augmented_prompt,
        )

        return response

    # ------------------------------------------------------------------
    # Streaming pipeline — stream_generate()
    # ------------------------------------------------------------------

    async def stream_generate(
        self,
        manager: Any,
        llm: Any,
        tools: list[Any] | None = None,
        *,
        system_prompt_override: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Stream the hybrid pipeline.

        The grounded retrieval phase is non-streaming (fast).  For the
        response phase:

        - **No tools provided:** delegate to ``manager.stream_complete()``
          for true token streaming with KB-augmented context.
        - **Tools provided:** run the full ReAct ``generate()`` loop
          (buffered — can't stream mid-loop) and yield the final
          response.

        Yields:
            LLM response chunks.
        """
        self._tool_executions.clear()

        # Phase 1: Grounded retrieval
        context, provenance = await self._grounded.retrieve_context(manager, llm)

        # Phase 2: Context injection, built on the caller's prompt
        self._retrieved_context = context
        augmented_prompt = self._build_augmented_prompt(
            context, self._base_system_prompt(manager, system_prompt_override)
        )

        if tools:
            # Tools available — must run full ReAct loop (buffered)
            response = await self._react.generate(
                manager,
                llm,
                tools=tools,
                system_prompt_override=augmented_prompt,
                **kwargs,
            )
            react_executions = self._react.get_and_clear_tool_executions()
            self._tool_executions.extend(react_executions)
            self._merge_provenance(manager, provenance, react_executions)

            response = self._apply_post_react_synthesis(
                response,
                context,
                manager,
                provenance,
                system_prompt=augmented_prompt,
            )
            yield response
        else:
            # No tools — resolve synthesis style to decide streaming approach
            self._merge_provenance(manager, provenance, [])
            plan = self._grounded.resolve_synthesis(
                context,
                manager,
                provenance,
                system_prompt=augmented_prompt,
            )

            if plan.effective_style == "structured":
                # Structured: template IS the response — yield as single chunk
                yield plan.apply_to_response(None)
            elif plan.effective_style == "hybrid":
                # Hybrid: stream LLM narrative, then yield template appendix
                async for chunk in manager.stream_complete(
                    system_prompt_override=augmented_prompt, **kwargs
                ):
                    yield chunk
                from dataknobs_llm import LLMResponse as _LLMResponse

                if plan.template_text:
                    yield _LLMResponse(
                        content="\n\n" + plan.template_text,
                        model="template",
                        finish_reason="stop",
                    )
            else:
                # Conversational: true token streaming
                async for chunk in manager.stream_complete(
                    system_prompt_override=augmented_prompt, **kwargs
                ):
                    yield chunk

    # ------------------------------------------------------------------
    # Greeting
    # ------------------------------------------------------------------

    async def greet(
        self,
        manager: Any,
        llm: Any,
        *,
        initial_context: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any | None:
        """Generate an initial greeting.

        Delegates to the grounded strategy's greet if it has a greeting
        template.  Falls back to the base class greeting_template.
        """
        grounded_greeting = await self._grounded.greet(
            manager,
            llm,
            initial_context=initial_context,
            **kwargs,
        )
        if grounded_greeting is not None:
            return grounded_greeting
        return await super().greet(
            manager,
            llm,
            initial_context=initial_context,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_augmented_prompt(self, context: str, base_prompt: str) -> str:
        """Build ``base_prompt`` plus KB context via grounded's prompt builder.

        When ``context`` is non-empty, delegates to
        :meth:`GroundedReasoning.build_synthesis_system_prompt` so that
        grounding instructions (citation format, parametric knowledge
        policy, custom instructions) from the grounded config are honoured.
        When ``context`` is empty, returns ``base_prompt`` unchanged.

        Args:
            context: The retrieved context.
            base_prompt: What the context is built on — the caller's
                ``system_prompt_override`` or the conversation's system
                prompt (:meth:`_base_system_prompt`).
        """
        if not context.strip():
            return base_prompt
        return self._grounded.build_synthesis_system_prompt(context, base_prompt)

    def _merge_provenance(
        self,
        manager: Any,
        provenance: dict[str, Any],
        react_executions: list[Any],
    ) -> None:
        """Extend provenance with tool executions and store in metadata.

        Enriches the provenance dict with tool execution records, then
        delegates storage to :meth:`GroundedReasoning.store_provenance`
        to keep the metadata key convention in a single place.
        """
        if not self.config.store_provenance:
            return

        provenance["tool_executions"] = [
            {
                "tool_name": te.tool_name,
                "parameters": te.parameters,
                "result": str(te.result) if te.result is not None else None,
                "error": te.error,
                "duration_ms": te.duration_ms,
            }
            for te in react_executions
        ]
        GroundedReasoning.store_provenance(manager, provenance)

    def _apply_post_react_synthesis(
        self,
        response: Any,
        context: str,
        manager: Any,
        provenance: dict[str, Any],
        *,
        system_prompt: str | None = None,
        synthesis_config: GroundedSynthesisConfig | None = None,
    ) -> Any:
        """Apply post-ReAct synthesis formatting if configured.

        Delegates to :meth:`SynthesisPlan.apply_to_response` — the
        shared dispatch logic that handles all three synthesis styles.
        The provenance dict at this point includes ``tool_executions``,
        so templates can format both KB results and tool outputs.

        Args:
            response: LLM response to format.
            context: KB context string.
            manager: Conversation manager.
            provenance: Retrieval provenance dict.
            system_prompt: Pre-built synthesis system prompt.  When
                provided, avoids rebuilding the prompt inside
                :meth:`GroundedReasoning.resolve_synthesis`.
            synthesis_config: Optional override for synthesis settings,
                forwarded to :meth:`GroundedReasoning.resolve_synthesis`.
        """
        plan = self._grounded.resolve_synthesis(
            context,
            manager,
            provenance,
            system_prompt=system_prompt,
            synthesis_config=synthesis_config,
        )
        return plan.apply_to_response(response)
