# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Base reasoning strategy for DynaBot."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, Self, runtime_checkable

from dataknobs_llm import LLMResponse

from dataknobs_bots.utils.template_env import create_template_env

if TYPE_CHECKING:
    from dataknobs_bots.bot.turn import ToolExecution


#: The per-reply runtime objects a wizard hands a stage's strategy, as
#: components: the wizard's ``artifact_registry``, ``review_executor`` and
#: ``context_builder``; the ``extra_context`` its tools are run with (banks,
#: artifact, catalog and the lifecycle signal dicts); and a
#: ``prompt_refresher`` returning the stage prompt rendered from the current
#: wizard state. A strategy reads them from ``self.components``. A
#: strategy that builds a child with them passes them on, and a wizard
#: never forwards a parent-level collaborator under one of these names.
STAGE_RUNTIME_COMPONENTS: frozenset[str] = frozenset(
    {
        "artifact_registry",
        "review_executor",
        "context_builder",
        "extra_context",
        "prompt_refresher",
    }
)


@dataclass(frozen=True)
class StrategyCapabilities:
    """Declares what a reasoning strategy manages autonomously.

    Used by ``DynaBot`` and other consumers to decide which orchestration
    steps to perform (e.g. source construction, auto-context) without
    hard-coding strategy names.

    All fields default to ``False``; concrete strategies override only
    the capabilities they possess.  New fields can be added with
    ``default=False`` without breaking existing strategies.

    Attributes:
        manages_sources: Strategy manages its own retrieval sources
            (grounded/hybrid).  When ``True``, ``DynaBot`` performs
            config-driven source construction after factory creation
            and disables redundant ``auto_context``.
        manages_tools: Strategy manages its own tool execution loop
            (react/hybrid).  When ``True``, wizard stages pre-inject
            collected artifact context so the LLM doesn't need tool
            calls to discover what data has been collected.
        ignores_tools: Strategy never offers the tools it is given to the
            model (grounded).  A wizard stage that lists ``tools:`` under
            such a strategy is refused, at wizard construction or at the
            stage's first reply, rather than having its tools silently
            unused.
    """

    manages_sources: bool = False
    manages_tools: bool = False
    ignores_tools: bool = False


@dataclass
class TurnHandle:
    """Turn-scoped state carried between phased reasoning phases.

    Stored on the stack (not on ``self``), preventing state leakage
    between concurrent conversations.  Strategies subclass this to add
    their own fields (e.g. :class:`WizardTurnHandle` adds wizard state,
    FSM context, and extraction results).

    Attributes:
        manager: Conversation manager for this turn.
        llm: LLM provider instance.
        tools: Optional list of available tools.
        kwargs: Additional generation parameters forwarded from the caller.
        early_response: When set by ``begin_turn``, signals DynaBot to
            skip ``process_input`` / ``finalize_turn`` and return this
            response directly.  Used for navigation and amendment
            early-return paths.
        tool_extra_context: Extra key-value pairs merged into the
            ``ToolExecutionContext`` for every tool call in this turn.
            Strategies populate this in ``begin_turn`` (e.g. ReAct adds
            ``artifact_registry``, ``review_executor``, etc.).
        max_iterations: Strategy-declared iteration cap for the
            ``process_input`` loop.  ``None`` (default) defers to
            DynaBot's ``_max_tool_iterations`` setting.  Strategies
            that iterate (e.g. ReAct) override this to reflect their
            configured limit so DynaBot doesn't silently truncate.
    """

    manager: Any  # ReasoningManagerProtocol (can't reference yet)
    llm: Any
    tools: list[Any] | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)
    early_response: Any | None = None
    tool_extra_context: dict[str, Any] = field(default_factory=dict)
    max_iterations: int | None = None


@dataclass(frozen=True)
class ToolCallSpec:
    """A tool call requested by a reasoning strategy.

    Used by the phased protocol to communicate tool calls from
    ``process_input`` to DynaBot, which executes them before
    ``finalize_turn``.  This is config-driven (wizard stage
    ``tool_result_mapping``), not LLM-driven.

    Shares the ``.name`` / ``.parameters`` attribute interface with
    ``ToolCall`` from ``dataknobs_llm``, so DynaBot's
    ``_execute_tools`` can consume both without adapters.

    Attributes:
        name: Name of the tool in the registry.
        parameters: Keyword arguments to pass to the tool.
    """

    name: str
    parameters: dict[str, Any]


@dataclass
class ProcessResult:
    """Result from the ``process_input`` phase.

    Tells DynaBot what happened during input processing and whether
    to run tools before ``finalize_turn``.

    Attributes:
        early_response: When set, DynaBot skips tool execution and
            ``finalize_turn``, returning this response directly.  Used
            for clarification, validation errors, collection help, and
            other early-return paths.
        needs_tool_execution: When ``True``, DynaBot runs its tool loop
            between ``process_input`` and ``finalize_turn``.  Set by
            wizard stages with ``tool_result_mapping`` after successful
            extraction, or by ReAct when the LLM returns tool calls.
        pending_tool_calls: Tool calls to execute when
            ``needs_tool_execution`` is ``True``.  Contains
            ``ToolCallSpec`` (wizard config-driven calls) or LLM
            ``ToolCall`` objects (ReAct LLM-driven calls).  Both share
            ``.name`` / ``.parameters`` attributes consumed by
            ``_execute_tools``.
        iterate: When ``True``, DynaBot calls ``process_input`` again
            after executing tools (for iterative strategies like ReAct).
            When ``False`` (default, used by wizard), DynaBot proceeds
            directly to ``finalize_turn`` after tool execution.
        action: Informational label describing what ``process_input``
            did (e.g. ``"extracted"``, ``"clarification"``,
            ``"tool_calls"``).  For observability/debugging.
    """

    early_response: Any | None = None
    needs_tool_execution: bool = False
    pending_tool_calls: list[Any] = field(default_factory=list)
    iterate: bool = False
    action: str = ""


class StageCallLike(Protocol):
    """What a :class:`ToolCallRunner` reads from the reply it runs calls for.

    A wizard stage's reply (:class:`~dataknobs_bots.reasoning.wizard_response.StageCall`)
    is one. Declared here, beside the runner, so the bot can run a stage's
    calls without importing the wizard.
    """

    @property
    def tools(self) -> list[Any] | None:
        """The tools the reply offered the model.

        Only these are run; a call to any other is answered as not
        offered.
        """
        ...

    def call_kwargs(self) -> dict[str, Any]:
        """The keywords the reply's model call was made with."""
        ...

    def refresh_prompt(self) -> str:
        """The reply's system prompt, rendered again from current state.

        A re-call after the tools ran is made with this, so what a tool
        changed is in the prompt the model sees next.
        """
        ...

    def tool_context(self) -> dict[str, Any]:
        """Extra context the reply's tools are executed with."""
        ...


@runtime_checkable
class ToolCallRunner(Protocol):
    """Runs the tool calls in a reply the strategy itself does not run.

    The bot hands one to a phased strategy's :meth:`~PhasedReasoningProtocol.begin_turn`
    for each turn. A strategy that makes a reply offering tools it does not
    execute (a wizard stage under ``single`` or ``simple``) passes the reply
    through the runner, which runs the calls with the bot's tools and
    re-calls the model, up to the bot's iteration cap and time budget,
    before the strategy goes on to save its state.

    The re-calls go to the conversation manager, as the bot's own loop
    does. A strategy that wants to control its tool loop runs its calls
    itself and declares ``manages_tools``.
    """

    async def run_calls(self, response: Any, call: StageCallLike) -> Any:
        """Run ``response``'s tool calls and return the final response.

        Args:
            response: A reply whose ``tool_calls`` are to be run.
            call: The reply's call, for its keywords and tool context.

        Returns:
            The last response the model made; it carries ``tool_calls``
            only when the loop stopped with calls still pending.
        """
        ...

    def stream_calls(self, chunks: AsyncIterator[Any], call: StageCallLike) -> AsyncIterator[Any]:
        """Stream ``chunks``, then run their tool calls and stream the re-calls.

        Args:
            chunks: The reply as it streams.
            call: The reply's call, for its keywords and tool context.

        Yields:
            The reply's chunks, then each re-call's. A chunk carrying
            calls the runner will run is yielded with ``is_final=False``.
        """
        ...


@runtime_checkable
class PhasedReasoningProtocol(Protocol):
    """Opt-in protocol for strategies that support phased turn execution.

    Strategies implementing this protocol decompose ``generate()`` into
    three phases, allowing the orchestrator (DynaBot) to interleave tool
    execution between ``process_input`` and ``finalize_turn``.

    DynaBot detects phase support via ``isinstance`` check and uses the
    phased flow when available.  Non-phased strategies continue to use
    the single ``generate()`` call.

    The three phases map naturally to different strategy types:

    **Wizard** (single iteration):

    1. ``begin_turn`` — restore state, handle navigation/amendments
    2. ``process_input`` — extract data, validate (returns ``iterate=False``)
    3. ``finalize_turn`` — transition FSM, generate response, save state

    **ReAct** (iterative):

    1. ``begin_turn`` — setup, build extra_context, check for tools
    2. ``process_input`` — one LLM call (returns ``iterate=True`` with
       tool calls); DynaBot executes tools, then loops back
    3. ``finalize_turn`` — return stored response or synthesis call

    Between ``process_input`` and ``finalize_turn``, DynaBot can execute
    tools (when ``ProcessResult.needs_tool_execution`` is ``True``).
    When ``ProcessResult.iterate`` is ``True``, DynaBot loops back to
    ``process_input`` after tool execution instead of proceeding to
    ``finalize_turn``.
    """

    async def begin_turn(
        self,
        manager: ReasoningManagerProtocol,
        llm: Any,
        tools: list[Any] | None = None,
        *,
        tool_runner: ToolCallRunner | None = None,
        **kwargs: Any,
    ) -> TurnHandle:
        """Phase A: Restore state, handle navigation and amendments.

        Returns a :class:`TurnHandle` carrying all turn-scoped state.
        If the turn resolves to a navigation or amendment response,
        ``handle.early_response`` is set and DynaBot returns it directly.

        Args:
            manager: Conversation manager for this turn.
            llm: LLM provider instance.
            tools: Optional list of available tools.
            tool_runner: Runs the tool calls in a reply this strategy makes
                and does not run itself, for the rest of the turn. A
                strategy that runs its own calls (ReAct) ignores it. Never
                part of ``kwargs``, so it never reaches a model call.
            **kwargs: Additional generation parameters.

        Returns:
            Turn handle with turn-scoped state.
        """
        ...

    async def process_input(
        self,
        handle: TurnHandle,
    ) -> ProcessResult:
        """Phase B: Process one turn iteration.

        The semantics depend on the strategy:

        - **Wizard**: Extract data, validate, handle collection modes.
          Runs once (``iterate=False``).
        - **ReAct**: Make one LLM call with tools, check for tool calls,
          detect duplicates.  Runs iteratively (``iterate=True``).

        If the turn resolves to an early response (clarification,
        validation error, tools-not-supported, etc.),
        ``result.early_response`` is set.

        Args:
            handle: Turn handle from ``begin_turn``.

        Returns:
            Process result indicating outcome and whether DynaBot
            should execute tools before ``finalize_turn``.
        """
        ...

    async def finalize_turn(
        self,
        handle: TurnHandle,
        tool_results: list[ToolExecution] | None = None,
    ) -> Any:
        """Phase C: Transition FSM, generate response, save state.

        Receives tool execution results from the DynaBot tool loop
        (if any tools ran between ``process_input`` and
        ``finalize_turn``).  Returns the final LLM response.

        Args:
            handle: Turn handle from ``begin_turn``.
            tool_results: Tool execution records from DynaBot's tool
                loop (``None`` when no tools were executed).

        Returns:
            LLM response object.
        """
        ...


@dataclass
class StreamStageContext:
    """Mutable context for lifecycle signals from streaming stage response.

    Populated by ``stream_generate_stage_response`` after the LLM stream
    completes, with what lifecycle tools have requested this turn.  The
    wizard itself applies those requests from
    ``WizardState.lifecycle_signals`` when the turn ends; this reports
    them to a caller of the stage response.

    Attributes:
        tool_completion_requested: ``True`` when the CompleteWizardTool
            signals that the wizard should mark as completed.
        tool_completion_summary: Summary string from the completion tool.
        tool_restart_requested: ``True`` when the RestartWizardTool
            signals that the wizard should restart.
    """

    tool_completion_requested: bool = False
    tool_completion_summary: str = ""
    tool_restart_requested: bool = False


@runtime_checkable
class StreamingPhasedProtocol(PhasedReasoningProtocol, Protocol):
    """Extension of :class:`PhasedReasoningProtocol` with streaming finalize.

    Strategies that implement this protocol support per-token streaming
    from ``finalize_turn``.  DynaBot's ``stream_chat()`` checks for this
    protocol first (isinstance ordering matters because this extends
    ``PhasedReasoningProtocol``).

    ``begin_turn`` and ``process_input`` remain non-streaming — their
    early returns are short, complete responses that don't benefit from
    token-level streaming.
    """

    def stream_finalize_turn(
        self,
        handle: TurnHandle,
        tool_results: list[ToolExecution] | None = None,
    ) -> AsyncIterator[Any]:
        """Stream Phase C: Transition FSM, stream response, save state.

        Mirrors :meth:`PhasedReasoningProtocol.finalize_turn` but yields
        ``LLMStreamResponse`` chunks instead of returning a complete
        response.  State is saved only after the stream is fully consumed.

        Args:
            handle: Turn handle from ``begin_turn``.
            tool_results: Tool execution records from DynaBot's tool
                loop (``None`` when no tools were executed).

        Yields:
            ``LLMStreamResponse`` chunks.
        """
        ...


@runtime_checkable
class ReasoningManagerProtocol(Protocol):
    """Protocol defining the manager interface for reasoning strategies.

    ConversationManager implements this protocol. Test managers must also
    conform to it. This formalizes the implicit interface that reasoning
    strategies depend on, preventing interface drift between production
    and test code.

    The protocol covers the minimum interface needed by all reasoning
    strategies (Simple, ReAct, Wizard). Individual strategies may access
    additional manager features beyond this protocol.
    """

    @property
    def system_prompt(self) -> str:
        """The current system prompt for this conversation."""
        ...

    @property
    def metadata(self) -> dict[str, Any]:
        """Conversation-level metadata dict (read/write)."""
        ...

    def get_messages(self) -> list[dict[str, Any]]:
        """Get all messages in the conversation as dicts."""
        ...

    async def add_message(
        self,
        role: str,
        content: str | None = None,
        *,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Add a message to the conversation.

        Args:
            role: Message role (user, assistant, system)
            content: Message content
            metadata: Optional per-message metadata
            **kwargs: Additional parameters (prompt_name, params, etc.)
        """
        ...

    async def complete(
        self,
        *,
        system_prompt_override: str | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Generate an LLM completion.

        Args:
            system_prompt_override: Override system prompt for this call only
            tools: Optional list of tools available for this completion
            **kwargs: Additional parameters (branch_name, metadata, etc.)
        """
        ...

    def stream_complete(
        self,
        *,
        system_prompt_override: str | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Stream an LLM completion.

        Args:
            system_prompt_override: Override system prompt for this call only
            tools: Optional list of tools available for this completion
            **kwargs: Additional parameters (branch_name, metadata, etc.)
        """
        ...


class ReasoningStrategy(ABC):
    """Abstract base class for reasoning strategies.

    Reasoning strategies control how the bot processes information
    and generates responses. Different strategies can implement
    different levels of reasoning complexity.

    All strategies support an optional ``greeting_template`` — a Jinja2
    template string rendered with ``initial_context`` variables when
    ``greet()`` is called.  Strategies that need richer greeting behavior
    (e.g. ``WizardReasoning`` with FSM-driven stage responses) override
    ``greet()`` entirely; an override is expected to honour the field
    rather than discard it, which is what makes it universal.

    That expectation has one legitimate exception, and it is shipped: a
    ``greet()`` written to raise (``ErrorRaisingStrategy``) discards the
    field by design.  What survives the exception, and holds for every
    strategy without one, is that the field must still be **accepted at
    construction** — a strategy whose config class does not declare it
    drops it silently, and a directly-subclassed strategy that does not
    accept the constructor keyword raises ``TypeError`` from the
    ``from_config`` inherited here.  Both halves are driven over the
    registry by ``test_reasoning_greeting_contract.py``, so this paragraph
    and that test cite each other.

    **A strategy neither declares the field nor reads it directly.** It is
    declared once, on
    :class:`~dataknobs_bots.reasoning.config_base.ReasoningConfig`, which
    every strategy config inherits; and it is read once, through
    :attr:`greeting_template` here, which resolves the typed-config route
    and the constructor-keyword route so no strategy has to know there are
    two.  Five strategies used to copy the value onto themselves in
    ``_setup``, which is what made "universal" a thing each of them could
    silently fail to be.

    Strategies that need DynaBot to interleave tool execution within
    the generation lifecycle can implement
    :class:`PhasedReasoningProtocol`, which splits ``generate()`` into
    ``begin_turn`` / ``process_input`` / ``finalize_turn`` phases.
    DynaBot detects phase support via ``isinstance`` check and uses
    the phased flow automatically.

    Args:
        greeting_template: Optional Jinja2 template for bot-initiated
            greetings.  Variables from ``initial_context`` are available
            as top-level template variables (e.g. ``{{ user_name }}``).

    Examples:
        - Simple: Direct LLM call
        - ReAct: Reason and act in a loop with tools
        - Wizard: FSM-driven guided flows (phased protocol)
    """

    @classmethod
    def capabilities(cls) -> StrategyCapabilities:
        """Declare what this strategy manages autonomously.

        The default returns no capabilities.  Concrete strategies
        override to declare their actual capabilities.

        Returns:
            Frozen dataclass describing strategy capabilities.
        """
        return StrategyCapabilities()

    @classmethod
    def from_config(cls, config: dict[str, Any], **_kwargs: Any) -> Self:
        """Create a strategy instance from a configuration dict.

        The base implementation extracts ``greeting_template`` and
        passes it to the constructor.  Concrete strategies with richer
        configuration override this classmethod.

        Args:
            config: Strategy configuration dict.
            **_kwargs: Additional context (e.g. ``knowledge_base``).

        Returns:
            Configured strategy instance.
        """
        return cls(greeting_template=config.get("greeting_template"))

    @classmethod
    def get_source_configs(cls, config: dict[str, Any]) -> list[dict[str, Any]]:
        """Extract source configuration dicts from a strategy config.

        ``DynaBot`` calls this after creating the strategy to discover
        which sources to construct and wire in via :meth:`add_source`.
        The default looks for a top-level ``"sources"`` key, which is
        the convention used by ``GroundedReasoning``.

        Strategies with non-standard config layouts (e.g.
        ``HybridReasoning``, where sources are nested under
        ``"grounded"``) override this to return the correct list.

        Args:
            config: The full strategy configuration dict.

        Returns:
            List of source configuration dicts (may be empty).
        """
        sources: list[dict[str, Any]] = config.get("sources", [])
        return sources

    def __init__(self, *, greeting_template: str | None = None) -> None:
        self._greeting_template = greeting_template
        self._tool_executions: list[ToolExecution] = []
        self._pipeline_context: str = ""

    @property
    def greeting_template(self) -> str | None:
        """The strategy's greeting template, from whichever route supplied it.

        Two routes reach one field, and this is the only place that knows
        there are two.  A strategy built from a typed config carries the
        value on ``self.config`` (the ``StructuredConfigConsumer`` path);
        a strategy subclassed directly carries it in the attribute
        :meth:`__init__` sets, which is the pattern ``custom-strategies.md``
        documents.  Every read goes through here, so neither route needs a
        strategy to copy the value onto itself -- which is what five
        strategies each used to do, and what a sixth could have forgotten
        to do without anything noticing.

        A config value of ``""`` is a configured empty template and wins,
        so the fallback tests ``is not None`` rather than truthiness.  The
        two are equivalent for every other value.
        """
        config = getattr(self, "_config", None)
        configured = getattr(config, "greeting_template", None)
        return configured if configured is not None else self._greeting_template

    # ------------------------------------------------------------------
    # Pipeline composition support
    # ------------------------------------------------------------------

    def get_and_clear_pipeline_context(self) -> str:
        """Return context produced during generate() for downstream stages.

        Strategies that produce contextual information (e.g. retrieved
        KB content, plan output, summaries) store it via
        :meth:`_set_pipeline_context` during ``generate()``.  Composition
        orchestrators (e.g. ``HybridReasoning``, future pipeline
        strategies) call this between stages to collect context and
        inject it into the system prompt for downstream stages.

        Returns:
            The accumulated context string (cleared after retrieval).
        """
        result = self._pipeline_context
        self._pipeline_context = ""
        return result

    def _set_pipeline_context(self, context: str) -> None:
        """Store context for consumption by a composed pipeline.

        Call this from ``generate()`` when your strategy produces
        contextual information that downstream pipeline stages should
        see in their system prompt.

        Args:
            context: The context string (e.g. retrieved documents,
                generated plan, summary).
        """
        self._pipeline_context = context

    def get_and_clear_tool_executions(self) -> list[ToolExecution]:
        """Return tool executions recorded during the last generate() call.

        Strategies that execute tools (e.g. ReAct) append
        ``ToolExecution`` records to ``self._tool_executions`` during
        their generation loop.  DynaBot calls this after
        ``generate()`` returns to collect the records and fire
        ``on_tool_executed`` middleware hooks.

        Returns:
            List of tool execution records (cleared after retrieval).
        """
        result = list(self._tool_executions)
        self._tool_executions.clear()
        return result

    async def greet(
        self,
        manager: ReasoningManagerProtocol,
        llm: Any,
        *,
        initial_context: dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        tool_runner: ToolCallRunner | None = None,
        **kwargs: Any,
    ) -> Any | None:
        """Generate an initial bot greeting before the user speaks.

        The default implementation renders ``greeting_template`` (if set)
        with ``initial_context`` variables using Jinja2 and returns the
        result as an ``LLMResponse``.  Returns ``None`` when no template
        is configured.  A template greeting makes no model call, so it
        ignores ``tools`` and ``tool_runner``.

        ``WizardReasoning`` overrides this with FSM-driven generation from
        the wizard's start stage, and reads ``greeting_template`` as that
        stage's default greeting — a start stage carrying its own wins.

        Args:
            manager: ConversationManager or compatible manager instance
            llm: LLM provider instance
            initial_context: Optional dict of data available as Jinja2
                template variables (e.g. ``{"user_name": "Alice"}``
                makes ``{{ user_name }}`` resolve to ``"Alice"``).
            tools: The bot's tools, which a greeting made with a model call
                may offer, as :meth:`generate` does.
            tool_runner: Runs the tool calls in a greeting the strategy
                does not run itself, as
                :meth:`PhasedReasoningProtocol.begin_turn`'s does.
            **kwargs: The turn's settings (``llm_config_overrides`` and the
                caller's keywords), for every model call the greeting makes.

        Returns:
            LLMResponse if a greeting was generated, or None
        """
        template = self.greeting_template
        if template is None:
            return None
        context = initial_context or {}
        env = create_template_env()
        text = env.from_string(template).render(**context)
        return LLMResponse(content=text, model="template", finish_reason="stop")

    def add_source(self, source: Any) -> None:
        """Add a retrieval source to this strategy.

        Strategies that declare ``manages_sources=True`` in their
        :meth:`capabilities` MUST override this method.  ``DynaBot``
        calls it during config-driven source construction.

        The default raises ``NotImplementedError`` so that a 3rd-party
        strategy that forgets to implement it fails loudly.

        Args:
            source: A ``GroundedSource`` instance (or compatible).

        Raises:
            NotImplementedError: If not overridden by a subclass.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement add_source(). "
            f"Strategies that declare manages_sources=True in "
            f"capabilities() must override this method."
        )

    def providers(self) -> dict[str, Any]:
        """Return LLM providers managed by this strategy, keyed by role.

        Subsystems declare the providers they own so that the bot can
        register them in the provider catalog without reaching into
        private attributes.  The default returns an empty dict (no
        providers).

        Returns:
            Dict mapping provider role names to provider instances.
        """
        return {}

    def set_provider(self, role: str, provider: Any) -> bool:
        """Replace a provider managed by this strategy.

        Called by ``inject_providers`` to wire a test provider into the
        actual subsystem, not just the registry catalog.  The default
        returns ``False`` (role not recognized).  Concrete subclasses
        override to accept their known roles.

        Args:
            role: Provider role name (e.g. ``PROVIDER_ROLE_EXTRACTION``).
            provider: Replacement provider instance.

        Returns:
            ``True`` if the role was recognized and the provider updated,
            ``False`` otherwise.
        """
        return False

    def restore_from_checkpoint(  # noqa: B027
        self,
        manager: ReasoningManagerProtocol,
        node_metadata: Mapping[str, Any],
    ) -> None:
        """Restore strategy state from a checkpoint node's metadata.

        Called by ``DynaBot.undo_last_turn`` / ``rewind_to_turn`` after
        the conversation tree is reverted to the checkpoint node, so the
        strategy can reinstate any per-state buckets it persists into
        that node's metadata.

        Default: no-op (most strategies hold no per-turn state that
        survives the node revert).

        Args:
            manager: ConversationManager being restored.
            node_metadata: The checkpoint node's metadata dict. The
                strategy reads only its own keys; foreign keys are
                ignored.
        """

    def undo_to_checkpoint(  # noqa: B027
        self,
        manager: ReasoningManagerProtocol,
        checkpoint_node_id: str | None,
    ) -> None:
        """Revert strategy-owned state to a checkpoint node.

        Called by ``DynaBot.undo_last_turn`` / ``rewind_to_turn`` so the
        strategy can revert any state it tracks against conversation node
        IDs (e.g. memory banks keyed by checkpoint id).

        ``manager`` is passed so a strategy that scopes state per conversation
        can resolve *which* conversation is being undone — the bot reaches this
        hook on paths where :meth:`restore_from_checkpoint` did not run (e.g.
        the empty-anchor ``checkpoint_node_id is None`` case), so this method
        cannot rely on a sibling hook having established conversation identity.

        Default: no-op (most strategies hold no node-keyed state).

        Args:
            manager: The ConversationManager being undone.
            checkpoint_node_id: The node ID to revert to, or ``None`` for the
                empty "before any message" anchor (undoing back through the
                first turn), which reverts node-keyed state to empty.
        """

    def on_conversation_evicted(  # noqa: B027
        self, conversation_id: str
    ) -> None:
        """Release any per-conversation resources for an evicted conversation.

        Called by the bot when a conversation's in-memory state is reclaimed
        (LRU eviction or explicit clear), via the bot's single
        ``_drop_conversation_cache`` choke point. Default no-op — strategies
        that hold per-conversation resources (e.g. wizard memory-bank database
        connections) override this to close that conversation's resources.
        Strategy-level :meth:`close` still handles bot shutdown for any
        conversations still resident.

        Args:
            conversation_id: The conversation whose in-memory state the bot
                has just reclaimed.
        """

    async def on_conversation_deleted(  # noqa: B027
        self, conversation_id: str
    ) -> None:
        """Remove whatever the strategy stored for a conversation being deleted.

        Called by ``DynaBot.clear_conversation`` before the conversation is
        deleted from storage, and before :meth:`on_conversation_evicted`.
        Default no-op: override it if the strategy keeps anything of a
        conversation's outside the conversation itself (e.g. the records of a
        wizard's memory bank in a persistent backend). An exception stops the
        deletion, so that it can be tried again.

        Args:
            conversation_id: The conversation being deleted. It may not be
                resident in memory.
        """

    async def close(self) -> None:  # noqa: B027
        """Release resources held by this strategy.

        Default no-op. Subclasses that hold resources (LLM providers,
        database connections, asyncio tasks) should override to release
        them. Called by ``DynaBot.close()``.
        """

    @staticmethod
    def _base_system_prompt(
        manager: ReasoningManagerProtocol,
        system_prompt_override: str | None,
    ) -> str:
        """The system prompt a reply is built on.

        ``system_prompt_override`` when the caller gave one (a wizard
        stage's prompt), otherwise the conversation's own system prompt.
        A strategy that builds its own prompt — adding what it retrieved,
        say — builds on this rather than on ``manager.system_prompt``, so
        the caller's prompt is never replaced.
        """
        if system_prompt_override is not None:
            return system_prompt_override
        return manager.system_prompt or ""

    @abstractmethod
    async def generate(
        self,
        manager: ReasoningManagerProtocol,
        llm: Any,
        tools: list[Any] | None = None,
        *,
        system_prompt_override: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Generate response using this reasoning strategy.

        Pass ``tools`` through to ``manager.complete(tools=tools)`` so
        the LLM can see available tools.  If the returned response
        contains ``tool_calls``, ``DynaBot`` will execute them
        automatically in a post-strategy loop — strategies do not need
        to handle tool execution unless they want full control (like
        ``ReActReasoning``).

        Strategies that execute tools internally should record them via
        ``self._tool_executions.append(ToolExecution(...))`` and
        consume ``tool_calls`` before returning, so the DynaBot loop
        is a no-op.

        Args:
            manager: ConversationManager or compatible manager instance
            llm: LLM provider instance
            tools: Optional list of available tools.  Forward to
                ``manager.complete(tools=tools)`` for LLM visibility.
            system_prompt_override: The system prompt this reply is
                built on, when the caller has one — a wizard stage passes
                its stage prompt.  A strategy that forwards its keywords
                to the manager passes it on unchanged; a strategy that
                builds its own prompt builds on it, through
                :meth:`_base_system_prompt`.  ``None`` means the
                conversation's own system prompt.
            **kwargs: Additional generation parameters (temperature, max_tokens, etc.)

        Returns:
            LLM response object

        Example:
            ```python
            response = await strategy.generate(
                manager=conversation_manager,
                llm=llm_provider,
                tools=[search_tool, calculator_tool],
                temperature=0.7,
                max_tokens=1000
            )
            ```
        """
        pass

    async def stream_generate(
        self,
        manager: ReasoningManagerProtocol,
        llm: Any,
        tools: list[Any] | None = None,
        *,
        system_prompt_override: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Stream response using this reasoning strategy.

        The default implementation wraps ``generate()`` and yields the
        complete response as a single item.  Subclasses that support true
        token-level streaming (e.g. ``SimpleReasoning``) should override
        this to yield incremental chunks.

        Args:
            manager: ConversationManager or compatible manager instance
            llm: LLM provider instance
            tools: Optional list of available tools
            system_prompt_override: As for :meth:`generate`.
            **kwargs: Additional generation parameters

        Yields:
            LLM response or stream chunk objects
        """
        if system_prompt_override is not None:
            kwargs["system_prompt_override"] = system_prompt_override
        result = await self.generate(manager, llm, tools=tools, **kwargs)
        yield result
