# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Response generation, context building, and auto-advance for wizard flows.

Extracted from ``wizard.py``.  This module owns all
response-generation code paths — template rendering, LLM-based responses,
clarification prompts, validation errors, restart offers, auto-advance
logic, condition evaluation, and strategy delegation.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Set as AbstractSet
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, ClassVar

from dataknobs_common.expressions import safe_eval, safe_eval_validate
from dataknobs_llm import LLMStreamResponse
from jinja2 import TemplateError

from .base import ReasoningStrategy, StreamStageContext, ToolCallRunner
from .observability import create_transition_record
from .wizard_derivations import DerivationRule
from .wizard_types import (
    StageSchema,
    TurnContext,
    WizardState,
    field_is_present,
    stage_tool_refusal,
    strategy_capabilities,
)

if TYPE_CHECKING:
    from ..prompts.resolver import PromptResolver
    from .wizard_fsm import WizardFSM
    from .wizard_renderer import WizardRenderer
    from .wizard_subflows import SubflowManager

logger = logging.getLogger(__name__)


def _maybe_strict_signature_hint(
    exc: BaseException,
    forwarded: dict[str, Any],
) -> str:
    """Return a hint string when ``exc`` looks like a strict-signature
    sub-strategy rejecting a forwarded collaborator.

    The wizard forwards its parent-level shared collaborators (e.g.
    ``knowledge_base``, ``prompt_resolver``) opaquely to each per-stage
    sub-strategy. Wizard-stage-safe strategies absorb ``**kwargs`` and
    consume what they accept. A strict-signature ``from_config`` raises
    ``TypeError("got an unexpected keyword argument 'X'")``. That text is
    *not* surfaced — the wrapped ``ConfigurationError`` names the strategy,
    the stage, and the exception type, and leaves the original on
    ``__cause__`` — so without this hint a consumer seeing the failure for
    the first time has to reverse-engineer the convention from a traceback.
    The hint is authored here and names collaborators, so it is bounded and
    safe to include in a message that may be rendered.

    Returns an empty string when the cause chain has no ``TypeError``
    (so unrelated failures are not falsely annotated).
    """
    cur: BaseException | None = exc
    type_error: TypeError | None = None
    while cur is not None:
        if isinstance(cur, TypeError):
            type_error = cur
            break
        cur = cur.__cause__
    if type_error is None:
        return ""
    msg = str(type_error).lower()
    if "unexpected keyword argument" not in msg:
        return ""
    forwarded_keys = sorted(forwarded)
    keys_repr = ", ".join(forwarded_keys) if forwarded_keys else "<none>"
    return (
        " | Hint: the wizard forwards parent-level shared collaborators "
        f"opaquely to each stage's sub-strategy (this turn: {keys_repr}). "
        "Wizard-stage-safe sub-strategies should declare a permissive "
        "``**kwargs`` on ``from_config`` so unrelated forwarded keys are "
        "absorbed. See packages/bots/docs/user-guide.md "
        '("Writing a wizard-stage-safe sub-strategy").'
    )


@dataclass
class _TemplateResponse:
    """Minimal response object from template-rendered text.

    Duck-type compatible with LLMResponse, carrying the attributes
    that downstream code accesses: ``content``, ``metadata``, and
    ``model``.
    """

    content: str
    model: str = "template"
    finish_reason: str | None = "stop"
    usage: dict[str, int] | None = None
    tool_calls: list[Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class StageResponseResult:
    """Result from :meth:`WizardResponder.generate_stage_response`.

    Carries the LLM response alongside what lifecycle tools have requested
    this turn.  The wizard applies those requests itself, from
    ``WizardState.lifecycle_signals``, when the turn ends; these fields
    report them to a caller of the stage response.
    """

    response: Any
    tool_completion_requested: bool = False
    tool_completion_summary: str = ""
    tool_restart_requested: bool = False


@dataclass
class StageCall:
    """Everything one LLM-mode stage reply is made with.

    Built once per reply by :meth:`WizardResponder._stage_call`, and read
    by both twins of the reply (:meth:`WizardResponder._stage_reply` and
    :meth:`WizardResponder._stream_stage_reply`), so what a stage hands
    its LLM call or its strategy is decided in one place.

    Attributes:
        stage: The stage's metadata dict.
        strategy_name: The stage's ``reasoning`` (or the wizard default),
            lower-cased; ``"single"`` for a direct manager call.
        prompt: The stage prompt: the bot's system prompt with the
            stage's context appended.
        tools: The stage's tools, or ``None`` when it has none.
        metadata: The wizard snapshot persisted on the reply's node.
        settings: The turn's per-call settings (``WizardState.call_settings``).
        extra_context: Wizard-owned state handed to tools — banks,
            artifact, catalog — plus the lifecycle signal dicts.
        render_prompt: Re-renders :attr:`prompt` from the current wizard
            state, for a strategy that calls the model more than once.
        artifact_registry: The wizard's artifact registry, if any.
        review_executor: The wizard's review executor, if any.
        context_builder: The wizard's context builder, if any.
        llm: The bot's LLM provider, which a stage strategy is called
            with as a top-level one is (for its own auxiliary calls, such
            as generating retrieval queries).
        runner: Runs the tool calls in the reply that its strategy does not
            run itself (``WizardState.tool_runner``); ``None`` when the
            wizard is driven without a bot, and the calls are then returned
            to the caller with the reply.
    """

    stage: dict[str, Any]
    strategy_name: str
    prompt: str
    tools: list[Any] | None
    metadata: dict[str, Any]
    settings: dict[str, Any]
    extra_context: dict[str, Any]
    render_prompt: Callable[[], str]
    artifact_registry: Any | None = None
    review_executor: Any | None = None
    context_builder: Any | None = None
    llm: Any | None = None
    runner: ToolCallRunner | None = None

    #: Keys of the mutable dicts a lifecycle tool writes its request into.
    COMPLETION_SIGNAL: ClassVar[str] = "_completion_signal"
    RESTART_SIGNAL: ClassVar[str] = "_restart_signal"

    def refresh_prompt(self) -> str:
        """Return the stage prompt rendered from the current wizard state."""
        return self.render_prompt()

    def call_kwargs(self) -> dict[str, Any]:
        """The keywords of the reply's model call, or of its strategy call."""
        return {
            "system_prompt_override": self.prompt,
            "tools": self.tools,
            "metadata": self.metadata,
            **self.settings,
        }

    def components(self) -> dict[str, Any]:
        """The per-reply runtime objects a stage strategy is created with.

        Keyed by the names in
        :data:`~dataknobs_bots.reasoning.base.STAGE_RUNTIME_COMPONENTS`.
        ``None`` values are dropped, so a strategy reading
        ``self.components.get(name)`` sees an absent wizard collaborator
        exactly as it sees one never given.
        """
        candidates: dict[str, Any] = {
            "artifact_registry": self.artifact_registry,
            "review_executor": self.review_executor,
            "context_builder": self.context_builder,
            "extra_context": self.extra_context,
            "prompt_refresher": self.refresh_prompt,
        }
        return {name: value for name, value in candidates.items() if value is not None}

    def tool_context(self) -> dict[str, Any]:
        """Extra context the reply's tools are executed with.

        The artifact registry and review executor, then the wizard-owned
        state and lifecycle signal dicts of :attr:`extra_context`: the shape
        ReAct executes its own calls with, so a tool reads the same keys
        whoever runs it, and a lifecycle tool's request reaches
        :meth:`signals`.
        """
        context: dict[str, Any] = {}
        if self.artifact_registry is not None:
            context["artifact_registry"] = self.artifact_registry
        if self.review_executor is not None:
            context["review_executor"] = self.review_executor
        context.update(self.extra_context)
        return context

    def signals(self) -> tuple[bool, str, bool]:
        """Read what lifecycle tools have requested this turn.

        The signal dicts are the turn's (``WizardState.lifecycle_signals``),
        so this includes a request made in an earlier reply of the turn.

        Returns:
            ``(completion_requested, completion_summary, restart_requested)``.
        """
        completion = self.extra_context.get(self.COMPLETION_SIGNAL) or {}
        restart = self.extra_context.get(self.RESTART_SIGNAL) or {}
        return (
            bool(completion.get("requested")),
            completion.get("summary", ""),
            bool(restart.get("requested")),
        )


class WizardResponder:
    """Response generation, context building, and auto-advance logic.

    Constructed by :class:`WizardReasoning` and wired via shared
    references and callable callbacks.  Extracted from ``wizard.py``.
    """

    def __init__(
        self,
        *,
        # --- Shared references (stable, not replaced during lifecycle) ---
        renderer: WizardRenderer,
        fsm: WizardFSM,
        subflows: SubflowManager,
        # --- Config ---
        context_template: str | None,
        auto_advance_filled_stages: bool,
        default_tool_reasoning: str,
        default_max_iterations: int,
        default_store_trace: bool,
        default_verbose: bool,
        strict_validation: bool,
        field_derivations: list[DerivationRule],
        clarification_groups: list[dict[str, Any]],
        clarification_exclude_derivable: bool,
        clarification_template: str | None,
        prompt_resolver: PromptResolver | None = None,
        # --- Callbacks (orchestrator-owned, may change during lifecycle) ---
        build_wizard_metadata: Callable[[WizardState], dict[str, Any]],
        execute_fsm_step: Callable[..., Awaitable[tuple[str, Any]]],
        make_bank_accessor: Callable[[], Callable[..., Any]],
        get_artifact: Callable[[], Any | None],
        get_catalog: Callable[[], Any | None],
        get_artifact_registry: Callable[[], Any | None],
        get_review_executor: Callable[[], Any | None],
        get_context_builder: Callable[[], Any | None],
        get_banks: Callable[[], dict[str, Any]],
        get_forwardable_components: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        # Shared references
        self._renderer = renderer
        self._fsm = fsm
        self._subflows = subflows

        # Config
        self._context_template = context_template
        self._auto_advance_filled_stages = auto_advance_filled_stages
        self._default_tool_reasoning = default_tool_reasoning
        self._default_max_iterations = default_max_iterations
        self._default_store_trace = default_store_trace
        self._default_verbose = default_verbose
        self._strict_validation = strict_validation
        self._field_derivations = field_derivations
        self._clarification_groups = clarification_groups
        self._clarification_exclude_derivable = clarification_exclude_derivable
        self._clarification_template = clarification_template
        self._prompt_resolver = prompt_resolver

        # Callbacks
        self._build_wizard_metadata = build_wizard_metadata
        self._execute_fsm_step = execute_fsm_step
        self._make_bank_accessor = make_bank_accessor
        self._get_artifact = get_artifact
        self._get_catalog = get_catalog
        self._get_artifact_registry = get_artifact_registry
        self._get_review_executor = get_review_executor
        self._get_context_builder = get_context_builder
        self._get_banks = get_banks
        # Callback returning the collaborators the parent wizard wants
        # forwarded to per-stage sub-strategies. Defaults to "return
        # nothing" so the 174 direct-ctor wizards (no
        # ``get_forwardable_components`` supplied) keep byte-identical
        # behaviour — ``**{}`` is a no-op spread on the registry call.
        self._get_forwardable_components: Callable[[], dict[str, Any]] = (
            get_forwardable_components or (lambda: {})
        )

    # =====================================================================
    # Template selection — shared by every render path
    # =====================================================================

    @staticmethod
    def _stage_tracks_renders(stage: dict[str, Any]) -> bool:
        """Whether this stage's renders are counted.

        The count answers "has this stage produced output before?", which
        is the question :meth:`_select_active_template` asks on every
        turn.  Any stage that can render a template needs that answer —
        including one whose only template is a
        ``clarification_template``, which has no first-render form and is
        therefore reachable *only* once the count has moved.

        Deliberately mode-agnostic, where selection is not: a structured
        stage setting only a ``clarification_template`` counts its renders
        even though selection will never pick that template for it.  The
        surplus count is read by nothing —
        :meth:`~.wizard_confirmation.ConfirmationEvaluator.evaluate` gates on
        ``response_template`` before consulting it — and keeping the
        predicate about "does a template live here" rather than about
        mode is what lets a template kind be added without revisiting it.

        ``greeting_template`` is the exception, and it is not an
        oversight: a greeting is selected on its *own* count, kept apart
        so that greeting a stage does not consume the first render its
        confirmation is waiting for (see
        :meth:`~.wizard_types.WizardState.increment_greeting_count`).  A
        stage whose only template is a greeting therefore has no
        render-count-dependent selection to serve, and counting its
        renders here would answer a question nothing asks.

        Args:
            stage: Stage metadata dict.

        Returns:
            ``True`` when the stage configures a template whose selection
            depends on the render count.
        """
        return bool(stage.get("response_template") or stage.get("clarification_template"))

    @staticmethod
    def _select_active_template(
        stage: dict[str, Any], state: WizardState
    ) -> tuple[str | None, bool]:
        """Pick the template this stage renders now, or ``None`` for LLM mode.

        Single source of the selection rule for all three render paths —
        buffered, streaming, and the auto-advance collector — so a new
        template kind is added in one place instead of three.

        A ``greeting_template`` wins on the stage's first render, whatever
        its mode.  It is an *opening line* rather than a response: the
        stage still extracts, still confirms, and still converses
        afterwards, which is what separates it from a
        ``response_template`` pressed into the same job.

        Structured stages (the default) render ``response_template`` on
        every turn: the template *is* the response, and a review summary
        is expected to re-render as the data behind it changes.

        Conversation-mode stages render ``response_template`` once, as an
        opening line, then hand the turn to the LLM so the stage can
        actually converse.  A ``clarification_template`` takes those later
        turns instead when one is set, letting the stage nudge differently
        when the user has not engaged.  A greeting occupies that opening,
        so a conversation stage setting both leaves its
        ``response_template`` unreachable — which the loader reports at
        load time rather than leaving to a transcript.

        Args:
            stage: Stage metadata dict.
            state: Current wizard state, read for the stage's counts.

        Returns:
            ``(template, is_greeting)``.  ``template`` is ``None`` when
            this turn belongs to the LLM.  ``is_greeting`` tells the
            caller which count to move, and is returned rather than
            re-derived so that incrementing cannot change the answer.
        """
        stage_name = stage.get("name", "unknown")
        greeting: str | None = stage.get("greeting_template")
        already_greeted = state.get_greeting_count(stage_name) > 0
        if greeting and not already_greeted:
            return greeting, True

        template: str | None
        if stage.get("mode") == "conversation":
            has_spoken = state.get_render_count(stage_name) > 0 or already_greeted
            if has_spoken:
                template = stage.get("clarification_template")
            else:
                template = stage.get("response_template")
        else:
            template = stage.get("response_template")
        return template, False

    # =====================================================================
    # Public API — called by wizard.py orchestrator
    # =====================================================================

    async def generate_stage_response(
        self,
        manager: Any,
        llm: Any,
        stage: dict[str, Any],
        state: WizardState,
        tools: list[Any] | None,
        track_render: bool = True,
    ) -> StageResponseResult:
        """Generate response appropriate for current stage.

        Two response paths, chosen by :meth:`_select_active_template`,
        which owns the rule for this method, its streaming counterpart
        and the auto-advance collector alike:

        1. **Template mode** — the selected template is rendered with
           Jinja2 from wizard state data, bypassing the LLM entirely.
           If the stage also has ``llm_assist: true`` and the user's
           last message is a question, the LLM is invoked with a
           scoped assist prompt.

        2. **LLM mode** — no template applies this turn, so the LLM is
           called with stage context injected into the system prompt.

        Args:
            manager: ConversationManager instance
            llm: LLM provider
            stage: Current stage metadata
            state: Current wizard state
            tools: Available tools
            track_render: If True (default), increment the stage's
                render count after generating the response.  Pass
                False when (a) the caller has already incremented
                the render count explicitly (confirmation path in
                ``process_input``), or (b) for subflow push paths
                where the template is displayed as a question and
                confirmation should fire on the user's next response.

        Returns:
            :class:`StageResponseResult` with response and lifecycle signals.
        """
        stage_name = stage.get("name", "unknown")
        wizard_snapshot = {"wizard": self._build_wizard_metadata(state)}

        # ── Template mode ────────────────────────────────────────
        active_template, is_greeting = self._select_active_template(stage, state)

        if active_template:
            content, llm_response = await self._resolve_template_content(
                manager,
                llm,
                stage,
                state,
                active_template,
                wizard_snapshot,
            )
            response = (
                llm_response
                if llm_response is not None
                else (self.create_template_response(content))
            )
            self.add_wizard_metadata(response, state, stage)
            if is_greeting:
                state.increment_greeting_count(stage_name)
            elif track_render and self._stage_tracks_renders(stage):
                state.increment_render_count(stage_name)
            return StageResponseResult(response=response)

        # ── LLM mode ────────────────────────────────────────────
        call = self._stage_call(manager, llm, stage, state, tools, wizard_snapshot)
        logger.debug(
            "Generating response for stage '%s' (tools=%s, strategy=%s)",
            stage_name,
            [getattr(t, "name", str(t)) for t in call.tools] if call.tools else None,
            call.strategy_name,
        )
        response = await self._stage_reply(manager, call)
        (
            tool_completion_requested,
            tool_completion_summary,
            tool_restart_requested,
        ) = call.signals()

        # Log response details
        response_content = getattr(response, "content", str(response))
        response_len = len(response_content) if response_content else 0
        logger.debug(
            "Stage '%s' response: %d chars, has_tool_calls=%s",
            stage_name,
            response_len,
            bool(getattr(response, "tool_calls", None)),
        )
        if response_len == 0:
            logger.warning(
                "Empty response generated for stage '%s'",
                stage_name,
            )

        # Add wizard metadata to response
        self.add_wizard_metadata(response, state, stage)

        # Only fires for stages that configure a template but did not
        # render one this turn (a conversation stage past its first
        # render).  For pure LLM stages the predicate is False, so this
        # is a no-op.
        if track_render and self._stage_tracks_renders(stage):
            state.increment_render_count(stage_name)

        return StageResponseResult(
            response=response,
            tool_completion_requested=tool_completion_requested,
            tool_completion_summary=tool_completion_summary,
            tool_restart_requested=tool_restart_requested,
        )

    async def generate_clarification_response(
        self,
        manager: Any,
        llm: Any,
        stage: dict[str, Any],
        issues: list[str],
        tools: list[Any] | None = None,
        *,
        wizard_state: WizardState,
    ) -> Any:
        """Generate response asking for clarification.

        When clarification groups are configured, replaces the generic
        issue list with structured grouped questions.

        Args:
            manager: ConversationManager instance
            llm: LLM provider
            stage: Current stage metadata
            issues: Extraction issues
            tools: Available tools (so LLM can handle out-of-stage requests)
            wizard_state: Current wizard state for metadata snapshot

        Returns:
            LLM response requesting clarification
        """
        issue_list = "\n".join(f"- {e}" for e in issues) if issues else "- Response was ambiguous"

        # Build field groups for structured clarification when configured.
        # Requires at least one group to be defined — exclude_derivable
        # alone only affects group content, it doesn't replace the
        # generic issue list.
        if self._clarification_groups and wizard_state is not None:
            missing = StageSchema.from_stage(stage).missing_required(
                wizard_state.data,
            )
            if missing:
                groups = self._build_clarification_groups(
                    missing,
                    stage,
                    wizard_state,
                )
                if groups:
                    if self._clarification_template:
                        default_list = "\n".join(f"- {g['question']}" for g in groups)
                        issue_list = self._renderer.render_simple(
                            self._clarification_template,
                            {"field_groups": groups},
                            fallback=default_list,
                        )
                    else:
                        issue_list = "\n".join(f"- {g['question']}" for g in groups)
        suggestions = stage.get("suggestions", [])
        suggestions_text = f"\n**Suggestions**: {', '.join(suggestions)}" if suggestions else ""

        stage_prompt = stage.get("prompt", "Please provide more specific information.")
        clarification_context = None
        if self._prompt_resolver is not None:
            clarification_context = self._prompt_resolver.resolve(
                "wizard.clarification",
                issue_list=issue_list,
                stage_prompt=stage_prompt,
                suggestions_text=suggestions_text,
            )
        if clarification_context is None:
            clarification_context = (
                f"## Clarification Needed\n\n"
                f"I wasn't able to clearly understand the user's response "
                f"for this stage.\n\n"
                f"**Potential Issues**:\n{issue_list}\n\n"
                f"**What I'm Looking For**: {stage_prompt}{suggestions_text}\n\n"
                f"Please ask a clarifying question to help gather the needed "
                f"information.\n"
                f"Be conversational and helpful - don't make the user feel "
                f"like they did something wrong."
            )
        return await self._complete_with_wizard_context(
            manager,
            clarification_context,
            stage,
            wizard_state,
            tools,
        )

    async def generate_validation_response(
        self,
        manager: Any,
        llm: Any,
        stage: dict[str, Any],
        errors: list[str],
        tools: list[Any] | None = None,
        *,
        wizard_state: WizardState,
    ) -> Any:
        """Generate response asking for corrections.

        Args:
            manager: ConversationManager instance
            llm: LLM provider
            stage: Current stage metadata
            errors: Validation error messages
            tools: Available tools (so LLM can handle out-of-stage requests)
            wizard_state: Current wizard state for metadata snapshot

        Returns:
            LLM response requesting corrections
        """
        error_list = "\n".join(f"- {e}" for e in errors)
        stage_prompt = stage.get("prompt", "Please provide the required information.")
        error_context = None
        if self._prompt_resolver is not None:
            error_context = self._prompt_resolver.resolve(
                "wizard.validation",
                error_list=error_list,
                stage_prompt=stage_prompt,
            )
        if error_context is None:
            error_context = (
                f"## Validation Required\n\n"
                f"The user's input for this stage needs clarification:\n\n"
                f"**Issues**:\n{error_list}\n\n"
                f"**What's Needed**: {stage_prompt}\n\n"
                f"Please kindly ask the user to provide the missing or "
                f"corrected information.\n"
                f"Be specific about what's needed but remain friendly "
                f"and helpful."
            )
        return await self._complete_with_wizard_context(
            manager,
            error_context,
            stage,
            wizard_state,
            tools,
        )

    async def generate_transform_error_response(
        self,
        manager: Any,
        llm: Any,
        stage: dict[str, Any],
        error: str,
        tools: list[Any] | None = None,
        *,
        wizard_state: WizardState,
    ) -> Any:
        """Generate response when a transition transform fails.

        This surfaces transform errors to the user instead of silently
        re-rendering the current stage, which would appear as the wizard
        being "stuck".

        Args:
            manager: ConversationManager instance
            llm: LLM provider
            stage: Current stage metadata
            error: Error message from the failed transform
            tools: Available tools (so LLM can handle out-of-stage requests)
            wizard_state: Current wizard state for metadata snapshot

        Returns:
            LLM response explaining the error and offering retry
        """
        stage_name = stage.get("name", "unknown")
        error_context = None
        if self._prompt_resolver is not None:
            error_context = self._prompt_resolver.resolve(
                "wizard.transform_error",
                stage_name=stage_name,
                error=error,
            )
        if error_context is None:
            error_context = (
                f"## Processing Error\n\n"
                f"An error occurred while processing the transition from "
                f'the "{stage_name}" stage:\n\n'
                f"**Error**: {error}\n\n"
                f"Please apologize for the issue and let the user know they "
                f"can try again.\n"
                f"If the error suggests a configuration or system issue, "
                f"suggest they contact support.\n"
                f"Be concise and helpful."
            )
        return await self._complete_with_wizard_context(
            manager,
            error_context,
            stage,
            wizard_state,
            tools,
            include_stage_context=False,
        )

    async def generate_restart_offer(
        self,
        manager: Any,
        llm: Any,
        stage: dict[str, Any],
        issues: list[str],
        tools: list[Any] | None = None,
        *,
        wizard_state: WizardState,
    ) -> Any:
        """Generate response offering to restart after multiple failures.

        Args:
            manager: ConversationManager instance
            llm: LLM provider
            stage: Current stage metadata
            issues: Extraction issues
            tools: Available tools (so LLM can handle out-of-stage requests)
            wizard_state: Current wizard state for metadata snapshot

        Returns:
            LLM response offering restart option
        """
        stage_name = stage.get("name", "unknown")
        stage_prompt = stage.get("prompt", "Provide information")
        restart_context = None
        if self._prompt_resolver is not None:
            restart_context = self._prompt_resolver.resolve(
                "wizard.restart_offer",
                stage_name=stage_name,
                stage_prompt=stage_prompt,
            )
        if restart_context is None:
            restart_context = (
                f"## Multiple Clarification Attempts\n\n"
                f"We've had difficulty understanding the responses for "
                f"this stage.\n\n"
                f"**Current Stage**: {stage_name}\n"
                f"**Goal**: {stage_prompt}\n\n"
                f"Please offer the user two options:\n"
                f"1. Try one more time with clearer instructions\n"
                f"2. Start the wizard over from the beginning "
                f'(type "restart")\n\n'
                f"Be empathetic and helpful - acknowledge that the questions "
                f"might not be clear."
            )
        return await self._complete_with_wizard_context(
            manager,
            restart_context,
            stage,
            wizard_state,
            tools,
        )

    def can_auto_advance(
        self,
        wizard_state: WizardState,
        stage: dict[str, Any],
        *,
        after_re_extraction: bool = False,
    ) -> bool:
        """Check if a stage can be auto-advanced.

        A stage can be auto-advanced if:
        1. Auto-advance is enabled for this stage (see precedence below)
        2. The stage has a schema with required fields (or all properties
           if no required list) — *skipped when* ``after_re_extraction``
        3. All required fields have non-empty values in wizard_state.data
           — *skipped when* ``after_re_extraction``
        4. The stage is not an end stage
        5. At least one transition condition is satisfied

        Auto-advance precedence (stage-level wins over global):
        - ``auto_advance: false`` — disabled regardless of global setting
        - ``auto_advance: true``  — enabled regardless of global setting
        - absent (``None``)       — defers to global
          ``auto_advance_filled_stages``

        When ``after_re_extraction`` is ``True``, both the
        ``auto_advance`` gate (Gate 1) and the required-fields gate
        (Gate 2) are relaxed.  Only the transition-condition check
        (Gate 3) is enforced — this is the correct safety boundary
        because it encodes the domain logic about when advancement
        is appropriate.

        Args:
            wizard_state: Current wizard state
            stage: Stage configuration dict
            after_re_extraction: When ``True``, relax the
                ``auto_advance`` gate and the required-fields gate
                because re-extraction just captured data at this stage.

        Returns:
            True if stage can be auto-advanced
        """
        # Check if auto-advance is enabled for this stage.
        # Stage-level setting takes precedence over global when explicitly set.
        stage_auto_advance = stage.get("auto_advance")
        if stage_auto_advance is False and not after_re_extraction:
            # Explicitly disabled at stage level — respect unless we just
            # re-extracted data (re-extraction implies user intent to advance)
            return False
        if (
            not stage_auto_advance
            and not self._auto_advance_filled_stages
            and not after_re_extraction
        ):
            # Not explicitly enabled at stage level, and global is off —
            # respect unless we just re-extracted data
            return False

        # Don't auto-advance end stages
        if stage.get("is_end", False):
            return False

        # Gate 2: required fields — skip when after_re_extraction.
        # After re-extraction, the transition condition (Gate 3) is the
        # correct arbiter.  The required-fields check blocks on unfilled
        # optional fields (e.g., llm_model='') that are irrelevant to
        # whether the user's intent should be honored.
        if not after_re_extraction:
            # Get schema to check required fields
            ss = StageSchema.from_stage(stage)
            properties = ss.properties
            required_fields = ss.required_fields

            # If no required fields specified, treat all properties as required
            if not required_fields:
                required_fields = list(properties.keys())

            # If no fields at all:
            # - Per-stage auto_advance: true → can advance (message/display stage)
            #   Still requires a satisfied transition condition (checked below).
            # - Global auto_advance_filled_stages only → cannot advance
            #   (that setting means "skip stages whose fields are already filled",
            #   not "skip stages that have no fields to fill").
            if not required_fields and not stage_auto_advance:
                return False

            # Check if all required fields have non-empty values
            for field_name in required_fields:
                if field_name not in wizard_state.data:
                    return False
                value = wizard_state.data[field_name]
                if value is None:
                    return False
                # Empty strings don't count as filled
                if isinstance(value, str) and not value.strip():
                    return False

        # Gate 3: transition condition — always checked
        transitions = stage.get("transitions", [])
        for transition in transitions:
            condition = transition.get("condition")
            if condition:
                # Evaluate condition with current data
                if self.evaluate_condition(condition, wizard_state.data):
                    return True
            else:
                # Unconditional transition - can advance
                return True

        return False

    async def run_auto_advance_loop(
        self,
        wizard_state: WizardState,
        active_fsm: WizardFSM,
        initial_stage: dict[str, Any],
        *,
        skip_first_render: bool = False,
        llm: Any | None = None,
        after_re_extraction: bool = False,
    ) -> list[str]:
        """Run the auto-advance loop, collecting rendered templates.

        Advances through consecutive stages that satisfy
        :meth:`can_auto_advance`, rendering each stage's
        ``response_template`` before moving past it.

        A step that lands on a subflow's ``is_end`` stage pops it, and
        that stage renders too -- it is left by the same iteration, so
        this loop is one of its only two chances to speak.

        A per-call closure is installed as the ``transform_context_factory``
        before each ``step_async`` call, mirroring the pattern in
        ``_execute_fsm_step``, so that auto-advance transforms have
        access to the LLM and a ``TurnContext``.

        Args:
            wizard_state: Current wizard state (mutated in place)
            active_fsm: The currently active FSM instance
            initial_stage: Stage metadata to start advancing from
            skip_first_render: If True, skip the template render on
                the first iteration (used by greet when the start
                stage response is already captured)
            llm: LLM provider for auto-advance transforms (``None``
                when no LLM is available).
            after_re_extraction: When ``True``, relax the
                ``auto_advance`` gate on the **first iteration only**.
                Subsequent stages in the chain follow their own
                ``auto_advance`` setting.

        Returns:
            Rendered template strings from the stages this loop left, in
            the order it left them -- each stage stepped past, and a
            subflow end stage popped on the way
        """
        from ..artifacts.transforms import TransformContext

        messages: list[str] = []
        count = 0
        max_advances = 10
        stage = initial_stage

        while (
            count < max_advances
            and not wizard_state.completed
            and self.can_auto_advance(
                wizard_state,
                stage,
                after_re_extraction=after_re_extraction and count == 0,
            )
        ):
            # Render template of the stage being advanced past
            if not (skip_first_render and count == 0):
                rendered = self.render_departing_stage(stage, wizard_state)
                if rendered:
                    messages.append(rendered)

            count += 1
            old_stage_name = wizard_state.current_stage
            duration_ms = (time.time() - wizard_state.stage_entry_time) * 1000

            # Install per-step closure so auto-advance transforms see
            # the LLM and a TurnContext, matching _execute_fsm_step.
            turn = TurnContext(
                message=None,
                bank_fn=self._make_bank_accessor(),
                intent=wizard_state.data.get("_intent"),
            )

            def _scoped_factory(
                func_context: Any,
                *,
                _turn: TurnContext = turn,
                _llm: Any | None = llm,
            ) -> Any:
                return TransformContext(
                    fsm_context=func_context,
                    turn=_turn,
                    artifact_registry=self._get_artifact_registry(),
                    rubric_executor=self._get_review_executor(),
                    config={"llm": _llm} if _llm else {},
                    banks=self._get_banks(),
                )

            original_factory = active_fsm.get_transform_context_factory()
            active_fsm.set_transform_context_factory(_scoped_factory)
            try:
                auto_step_result = await active_fsm.step_async(wizard_state.data)
            finally:
                # Restore the previous factory (the orchestrator's
                # fallback, installed by WizardReasoning at construction).
                if original_factory is not None:
                    active_fsm.set_transform_context_factory(original_factory)
            new_stage_name = active_fsm.current_stage

            if new_stage_name == old_stage_name:
                break

            condition_expr = active_fsm.get_transition_condition(
                old_stage_name, new_stage_name, arc_name=auto_step_result.transition
            )
            transition = create_transition_record(
                from_stage=old_stage_name,
                to_stage=new_stage_name,
                trigger="auto_advance",
                duration_in_stage_ms=duration_ms,
                data_snapshot=wizard_state.data.copy(),
                condition_evaluated=condition_expr,
                condition_result=True if condition_expr else None,
                subflow_depth=wizard_state.subflow_depth,
                transition_name=auto_step_result.transition,
            )
            wizard_state.transitions.append(transition)

            wizard_state.current_stage = new_stage_name
            if new_stage_name not in wizard_state.history:
                wizard_state.history.append(new_stage_name)
            wizard_state.completed = auto_step_result.is_complete
            wizard_state.stage_entry_time = time.time()

            logger.info(
                "Auto-advanced from %s to %s",
                old_stage_name,
                new_stage_name,
            )

            # Handle subflow pop if needed (no-op when no subflow is
            # active).  The step above may have landed on a subflow's end
            # stage, which this loop would otherwise leave without ever
            # rendering -- so its message joins the ones collected from
            # the stages stepped past, in the order they were left.
            ended_message = self._subflows.pop_if_ended(wizard_state)
            if ended_message:
                messages.append(ended_message)

            # Unconditional because a pop changes the answer and every
            # caller passes ``get_active_fsm()`` in to begin with, so this
            # is the same object whenever no pop happened.
            active_fsm = self._subflows.get_active_fsm()
            stage = active_fsm.current_metadata

        # If we advanced through any stages, mark the landing stage so the
        # next generate() call skips extraction — the user hasn't had a
        # chance to respond to this stage's prompt yet.
        if count > 0:
            wizard_state.skip_extraction = True

        return messages

    def evaluate_condition(self, condition: str, data: dict[str, Any]) -> bool:
        """Safely evaluate a transition condition.

        Uses the shared safe expression engine from
        :mod:`dataknobs_common.expressions` to evaluate condition
        expressions like ``data.get('subject')``, ``has('count')``,
        or ``data.get('count', 0) > 5``.

        Available globals in condition expressions:

        - ``data`` — the wizard state data dict
        - ``has(key)`` — shorthand for ``data.get(key) is not None``;
          preferred for boolean/numeric/list fields where falsy values
          are legitimate.  Note: empty strings are considered present;
          for text fields where non-empty content is required, use
          ``data.get('key')`` (truthiness rejects empty strings)
        - ``bank`` — memory bank accessor
        - ``artifact`` — current artifact
        - ``true``/``false``/``null``/``none`` — YAML/JSON literal aliases

        Args:
            condition: Condition expression string
            data: Current wizard data

        Returns:
            True if condition is satisfied, False otherwise
        """
        # Shallow copy so expression cannot add/remove/replace
        # top-level keys in live wizard state.
        data_snapshot = dict(data)
        result = safe_eval(
            condition,
            scope={
                "data": data_snapshot,
                "has": lambda key: field_is_present(data_snapshot.get(key)),
                "bank": self._make_bank_accessor(),
                "artifact": self._get_artifact(),
            },
            coerce_bool=True,
            default=False,
        )
        if not result.success:
            # Most conditions reaching this evaluator never pass through
            # WizardConfigLoader, so there is no load-time moment at which
            # to say this once; the check runs here instead, on the failure
            # path only.
            #
            # Subflow guards are the exception, and it is worth naming
            # because they are the larger half: a subflow transition IS
            # registered inline (wizard_loader._register_inline_conditions
            # handles SUBFLOW_TARGET explicitly), so a statically-refused
            # subflow guard is already reported at load and is reported
            # again here, once per failing turn. The duplicate is the
            # accepted cost of one check that covers both populations
            # rather than a second one keyed on provenance the evaluator
            # cannot see.
            static_reason = safe_eval_validate(condition)
            if static_reason is not None:
                # The expression cannot run on any data, so this condition
                # can never be satisfied -- an author has to change it.
                logger.warning(
                    "Condition %r cannot be evaluated and will never be satisfied: %s",
                    condition,
                    static_reason,
                )
            else:
                # Failed on this turn's data: "not satisfied yet", which is
                # what a guard looks like before its input arrives.
                logger.debug(
                    "Condition evaluation failed for '%s': %s",
                    condition,
                    result.error,
                )
        return bool(result.value)

    def calculate_progress(self, state: WizardState) -> float:
        """Calculate wizard completion progress (0.0 to 1.0).

        Args:
            state: Current wizard state

        Returns:
            Progress as float between 0 and 1
        """
        total_stages = self._fsm.stage_count
        if total_stages == 0:
            return 0.0

        visited = len(set(state.history))
        # Subtract 1 for end state in progress calculation
        return min(1.0, visited / max(1, total_stages - 1))

    def add_wizard_metadata(
        self,
        response: Any,
        state: WizardState,
        stage: dict[str, Any],
    ) -> None:
        """Add wizard metadata to response object.

        Note: DynaBot.chat() only returns response content (a string),
        so this metadata is only visible to code that accesses the raw
        response object (e.g. middleware, tests).  Downstream consumers
        access wizard metadata through ``_save_wizard_state`` →
        ``get_wizard_state()``.

        Args:
            response: LLM response object to modify
            state: Current wizard state
            stage: Current stage metadata (unused, kept for API compat)
        """
        if not hasattr(response, "metadata") or response.metadata is None:
            response.metadata = {}
        response.metadata["wizard"] = self._build_wizard_metadata(state)

    def build_stages_roadmap(
        self,
        state: WizardState,
    ) -> list[dict[str, str]]:
        """Build ordered stages roadmap with labels and status.

        Produces a list of stage entries for UI rendering (breadcrumb,
        checklist, etc.). Each entry contains the stage name, a
        human-readable label, and a status indicating whether the stage
        has been completed, is the current stage, or is still pending.

        When the wizard is inside a subflow, the parent stage is marked
        ``"current"`` (since its subflow is still active) and all stages
        visited *before* the subflow push are marked ``"completed"``.
        The subflow's own stages do NOT appear in this roadmap — they
        are exposed via the ``subflow_stage`` key in wizard metadata.

        Args:
            state: Current wizard state

        Returns:
            List of dicts with ``name``, ``label``, and ``status`` keys.
            Status is one of ``"completed"``, ``"current"``, or
            ``"pending"``.
        """
        # During a subflow, state.history only contains subflow stages
        # (it was reset at push time).  Use the parent's saved history
        # to know which main-flow stages were visited.
        if state.subflow_stack:
            parent_ctx = state.subflow_stack[-1]
            visited = set(parent_ctx.parent_history)
            parent_stage = parent_ctx.parent_stage
        else:
            visited = set(state.history)
            parent_stage = None

        current = state.current_stage
        stages: list[dict[str, str]] = []

        for name, meta in self._fsm.stages.items():
            if parent_stage is not None and name == parent_stage:
                # The parent stage is still active (subflow in progress)
                status = "current"
            elif parent_stage is None and name == current:
                # Normal (non-subflow) flow: current stage
                status = "current"
            elif name in visited and name != parent_stage:
                status = "completed"
            else:
                status = "pending"
            stages.append(
                {
                    "name": name,
                    "label": meta.get("label", name),
                    "status": status,
                }
            )

        return stages

    def build_stage_context(self, stage: dict[str, Any], state: WizardState) -> str:
        """Build context prompt for current stage.

        Uses custom template if configured, otherwise falls back to
        default hardcoded format.

        Args:
            stage: Current stage metadata
            state: Current wizard state

        Returns:
            Context string to append to system prompt
        """
        if self._context_template:
            return self._render_custom_context(stage, state)
        return self._build_default_context(stage, state)

    def filter_tools_for_stage(
        self, stage: dict[str, Any], tools: list[Any] | None
    ) -> list[Any] | None:
        """Filter tools to those available for the current stage.

        Args:
            stage: Stage configuration dict
            tools: List of available tools, or None

        Returns:
            Filtered tools for this stage, or None if no tools should be available.

        Tool availability rules:
        - No tools passed in: return None (no tools available)
        - Stage has no 'tools' key: return None (safe default - no tools)
        - Stage has empty 'tools' list: return None (explicitly no tools)
        - Stage has 'tools' list: return only matching tools
        """
        if not tools:
            return None

        stage_tool_names = stage.get("tools")

        # Key change: no 'tools' key means no tools (safe default)
        if stage_tool_names is None:
            return None

        # Explicit empty list means no tools
        if not stage_tool_names:
            return None

        # Filter to stage-specific tools
        filtered = []
        for tool in tools:
            tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", None)
            if tool_name in stage_tool_names:
                filtered.append(tool)

        return filtered if filtered else None

    def render_suggestions(
        self,
        suggestions: list[str],
        state: WizardState,
        stage_meta: dict[str, Any],
    ) -> list[str]:
        """Render suggestion strings through Jinja2 with wizard state data.

        Delegates to :meth:`WizardRenderer.render_list`.

        ``stage_meta`` is passed in rather than read off the active FSM's
        live position.  That position is maintained by a *turn*, so it names
        the right stage only while one is running; every caller outside a
        turn -- the checkpoint restore path above all -- would otherwise
        render one stage's suggestions against another stage's metadata.
        Requiring the argument makes the stage the caller's to state, which
        is the same rule every stage-dependent accessor on the FSM follows.

        Args:
            suggestions: List of suggestion template strings
            state: Current wizard state
            stage_meta: Metadata of the stage the suggestions belong to,
                supplying the author-controlled half of the render context.

        Returns:
            List of rendered suggestion strings
        """
        return self._renderer.render_list(suggestions, stage_meta, state)

    @staticmethod
    def prepend_messages_to_response(response: Any, messages: list[str]) -> None:
        """Prepend collected auto-advance messages to a response.

        Modifies the response object in place, inserting message stage
        content before the landing stage's response. Messages are joined
        with double newlines.

        Args:
            response: Response object with a ``content`` attribute
            messages: List of rendered template strings to prepend
        """
        if not messages:
            return
        prefix = "\n\n".join(messages) + "\n\n"
        response.content = prefix + response.content

    @staticmethod
    def is_help_request(message: str) -> bool:
        """Check if a user message is a question/help request.

        Used to decide whether to invoke the LLM in ``llm_assist``
        mode for template-driven stages.

        Args:
            message: User message text

        Returns:
            True if the message appears to be a question
        """
        msg = message.strip().lower()
        if msg.endswith("?"):
            return True
        question_starters = (
            "what ",
            "which ",
            "how ",
            "why ",
            "should ",
            "can ",
            "could ",
            "would ",
            "is ",
            "are ",
            "do ",
            "does ",
            "help",
            "explain",
            "tell me",
        )
        return msg.startswith(question_starters)

    @staticmethod
    def create_template_response(content: str) -> Any:
        """Create a minimal response object from template-rendered text.

        The returned object is duck-type compatible with LLMResponse,
        carrying the attributes that downstream code accesses:
        ``content``, ``metadata``, and ``model``.

        Args:
            content: Rendered template text

        Returns:
            Response object compatible with the wizard pipeline
        """
        return _TemplateResponse(content=content)

    def build_confirmation_content(
        self,
        stage: dict[str, Any],
        state: WizardState,
        new_data_keys: AbstractSet[str],
    ) -> str:
        """Build confirmation content for extracted data.

        When the stage defines ``confirmation_template``, renders it as
        a Jinja2 template with full wizard state context (same as
        ``response_template``).  Otherwise, auto-generates a confirmation
        listing each newly extracted field with its schema description
        and current value.

        Args:
            stage: Current stage metadata.
            state: Current wizard state (data already merged).
            new_data_keys: Field names extracted this turn.  Any set —
                the caller's is a ``frozenset``, and this only reads it.

        Returns:
            Rendered confirmation string.
        """
        confirmation_template = stage.get("confirmation_template")
        if confirmation_template:
            return self._render_response_template(
                confirmation_template,
                stage,
                state,
                extra_context={"new_data_keys": new_data_keys},
            )

        # Auto-generate from schema + extracted data
        schema = stage.get("schema") or {}
        properties = schema.get("properties") or {}
        lines: list[str] = []
        for key in sorted(new_data_keys):
            value = state.data.get(key)
            if value is not None:
                label = properties.get(key, {}).get("description", key)
                formatted = (
                    ", ".join(str(item) for item in value)
                    if isinstance(value, list)
                    else str(value)
                )
                lines.append(f"- **{label}:** {formatted}")
        if not lines:
            # All extracted values were None — auto-generation has nothing
            # to show.  Fall back to response_template re-render.
            stage_name = stage.get("name", "unknown")
            logger.warning(
                "Stage '%s': confirmation auto-generation produced no "
                "lines (all new_data_keys mapped to None). Falling back "
                "to response_template re-render.",
                stage_name,
            )
            response_template = stage.get("response_template", "")
            return self._render_response_template(
                response_template,
                stage,
                state,
            )
        return "Here's what I got:\n" + "\n".join(lines) + "\n\nIs that correct?"

    # =====================================================================
    # Private implementation methods
    # =====================================================================

    async def _complete_with_wizard_context(
        self,
        manager: Any,
        additional_context: str,
        stage: dict[str, Any],
        wizard_state: WizardState,
        tools: list[Any] | None = None,
        *,
        include_stage_context: bool = True,
    ) -> Any:
        """Complete an LLM call with standard wizard context.

        Shared helper for clarification, validation, restart, error and
        help replies.  The reply is a stage reply made with the manager
        (:meth:`_stage_call` with ``direct=True``): the stage prompt with
        the caller-specific context block appended, the stage's tools, and
        the turn's settings; tool calls the model makes are run by the
        turn's runner.

        Args:
            manager: ConversationManager instance
            additional_context: Caller-specific context (e.g. clarification
                instructions, validation errors)
            stage: Current stage metadata
            wizard_state: Current wizard state
            tools: Available tools; the stage's ``tools:`` list filters them
            include_stage_context: Whether to prepend stage context
                (default True; False for transform errors which lack it)

        Returns:
            LLM response
        """
        call = self._stage_call(
            manager,
            None,
            stage,
            wizard_state,
            tools,
            {"wizard": self._build_wizard_metadata(wizard_state)},
            addendum=additional_context,
            stage_context=include_stage_context,
            direct=True,
        )
        return await self._stage_reply(manager, call)

    async def _resolve_template_content(
        self,
        manager: Any,
        llm: Any,
        stage: dict[str, Any],
        state: WizardState,
        template: str,
        wizard_snapshot: dict[str, Any],
    ) -> tuple[str, Any | None]:
        """Resolve template mode content for a stage.

        Shared by :meth:`generate_stage_response` and
        :meth:`stream_generate_stage_response`.  Handles context
        variable generation, template rendering, llm_assist, and
        conversation store persistence.

        Args:
            manager: ConversationManager instance.
            llm: LLM provider.
            stage: Current stage metadata.
            state: Current wizard state.
            template: The template string to render.  Any of the stage's
                templates may arrive here — see
                :meth:`_select_active_template`.
            wizard_snapshot: Wizard metadata dict for persistence.

        Returns:
            Tuple of ``(content, llm_response)``.  When llm_assist
            fires, ``llm_response`` is the full response object from
            ``manager.complete()`` (preserving usage, model, and other
            metadata).  For plain template renders, ``llm_response`` is
            ``None`` and the caller should wrap ``content`` via
            :meth:`create_template_response`.
        """
        stage_name = stage.get("name", "unknown")

        extra_context = await self._generate_context_variables(stage, state, llm)
        rendered = self._render_response_template(
            template, stage, state, extra_context=extra_context
        )

        user_message = self._get_last_user_message(manager)
        if stage.get("llm_assist") and user_message and self.is_help_request(user_message):
            assist_prompt = stage.get("llm_assist_prompt") or stage.get("prompt", "")
            scoped_prompt = (
                f"{manager.system_prompt}\n\n"
                f"The user is asking a question during the wizard. "
                f"Context: {assist_prompt}\n"
                f"Answer their question helpfully and concisely. "
                f"Do NOT change the topic or claim any actions."
            )
            logger.debug(
                "LLM assist for stage '%s' (user question detected)",
                stage_name,
            )
            response = await manager.complete(
                system_prompt_override=scoped_prompt,
                metadata=wizard_snapshot,
                **state.call_settings,
            )
            content = getattr(response, "content", str(response))
            return content, response

        logger.debug(
            "Template response for stage '%s' (%d chars)",
            stage_name,
            len(rendered),
        )
        await manager.add_message(
            role="assistant",
            content=rendered,
            metadata=wizard_snapshot,
        )
        return rendered, None

    def _stage_call(
        self,
        manager: Any,
        llm: Any,
        stage: dict[str, Any],
        state: WizardState,
        tools: list[Any] | None,
        metadata: dict[str, Any],
        *,
        addendum: str = "",
        stage_context: bool = True,
        direct: bool = False,
    ) -> StageCall:
        """Build what one LLM-mode stage reply is made with.

        Shared by :meth:`generate_stage_response`,
        :meth:`stream_generate_stage_response` and the replies the wizard
        makes about the stage (a clarification, a validation error, a
        help reply), so every reply that offers the stage's tools offers
        the same ones and has its calls run the same way.

        Args:
            manager: ConversationManager instance.
            llm: The bot's LLM provider.
            stage: Current stage metadata.
            state: Current wizard state.
            tools: Available tools from the caller.
            metadata: The wizard snapshot persisted on the reply's node.
            addendum: Text appended to the prompt, for a reply about the
                stage rather than the stage's own (clarification
                instructions, validation errors).
            stage_context: Whether the prompt includes the stage's context,
                when it renders to any text.
            direct: Make the reply with the manager whatever the stage's
                ``reasoning``, as the wizard's replies about a stage are.

        Returns:
            The reply's :class:`StageCall`.
        """

        def render_prompt() -> str:
            base = manager.system_prompt
            context = self.build_stage_context(stage, state) if stage_context else ""
            if context:
                base = f"{base}\n\n{context}"
            return f"{base}{addendum}"

        # The turn's own signal dicts, not fresh ones per reply: a request
        # made in a reply before ``finalize_turn`` (a clarification, a help
        # reply) is applied when the turn ends, as one made in the stage's
        # own reply is.
        strategy_name = "single" if direct else self._stage_strategy_name(stage)
        # A strategy registered after the wizard was built is judged here,
        # before its first reply; one registered by then was judged at
        # construction (``validate_strategy_names``).
        refusal = stage_tool_refusal(stage.get("name", "?"), strategy_name, stage.get("tools"))
        if refusal is not None:
            raise refusal
        extra_context = self._build_extra_context()
        extra_context[StageCall.COMPLETION_SIGNAL] = state.lifecycle_signals.completion
        extra_context[StageCall.RESTART_SIGNAL] = state.lifecycle_signals.restart
        return StageCall(
            stage=stage,
            strategy_name=strategy_name,
            prompt=render_prompt(),
            tools=self.filter_tools_for_stage(stage, tools),
            metadata=metadata,
            settings=state.call_settings,
            extra_context=extra_context,
            render_prompt=render_prompt,
            artifact_registry=self._get_artifact_registry(),
            review_executor=self._get_review_executor(),
            context_builder=self._get_context_builder(),
            llm=llm,
            runner=state.tool_runner,
        )

    def _render_response_template(
        self,
        template_str: str,
        stage: dict[str, Any],
        state: WizardState,
        extra_context: dict[str, Any] | None = None,
    ) -> str:
        """Render a stage response template with wizard state data.

        Delegates to :attr:`_renderer` with bank/artifact injected via
        *extra_context*.

        Args:
            template_str: Jinja2 template string
            stage: Current stage metadata
            state: Current wizard state
            extra_context: Additional variables to inject into the
                template context (e.g. LLM-generated values). These
                are merged after collected data, so they can override
                data fields if names collide.

        Returns:
            Rendered response string
        """
        merged_extra: dict[str, Any] = {
            "bank": self._make_bank_accessor(),
            "artifact": self._get_artifact(),
        }
        if extra_context:
            merged_extra.update(extra_context)

        return self._renderer.render(
            template_str,
            stage,
            state,
            extra_context=merged_extra,
        )

    async def _generate_context_variables(
        self,
        stage: dict[str, Any],
        state: WizardState,
        llm: Any,
    ) -> dict[str, str]:
        """Generate LLM-produced context variables for template rendering.

        If the stage has a ``context_generation`` block, renders the prompt
        template with current state data and calls the LLM to produce a
        value for the named variable.

        Args:
            stage: Current stage metadata
            state: Current wizard state
            llm: LLM provider instance

        Returns:
            Dict of variable_name -> generated_value (empty if no
            context_generation defined or if generation fails with
            no fallback).
        """
        context_gen = stage.get("context_generation")
        if not context_gen:
            return {}

        prompt_template = context_gen.get("prompt")
        variable_name = context_gen.get("variable")
        fallback = context_gen.get("fallback", "")

        if not prompt_template or not variable_name:
            logger.warning(
                "Stage '%s' has context_generation but missing prompt or variable",
                stage.get("name", "unknown"),
            )
            return {}

        # Render the prompt template with current state data
        try:
            rendered_prompt = self._renderer.render(
                prompt_template,
                stage,
                state,
            )
        except Exception as e:
            logger.warning(
                "Failed to render context_generation prompt for stage '%s': %s",
                stage.get("name", "unknown"),
                e,
            )
            return {variable_name: fallback} if fallback else {}

        # Call the LLM with the rendered prompt
        try:
            from dataknobs_llm.llm import LLMMessage

            messages = [LLMMessage(role="user", content=rendered_prompt)]
            response = await llm.complete(messages)
            generated = response.content.strip() if response.content else ""

            if not generated:
                logger.debug(
                    "Empty LLM response for context_generation in stage '%s', using fallback",
                    stage.get("name", "unknown"),
                )
                return {variable_name: fallback}

            logger.debug(
                "Generated context variable '%s' for stage '%s' (%d chars)",
                variable_name,
                stage.get("name", "unknown"),
                len(generated),
            )
            return {variable_name: generated}

        except Exception as e:
            logger.warning(
                "Context generation failed for stage '%s': %s, using fallback",
                stage.get("name", "unknown"),
                e,
            )
            return {variable_name: fallback} if fallback else {}

    def _render_custom_context(self, stage: dict[str, Any], state: WizardState) -> str:
        """Render context using custom Jinja2 template.

        Args:
            stage: Current stage metadata
            state: Current wizard state

        Returns:
            Rendered context string, or ``""`` when no custom template is
            configured.  :meth:`_build_context` routes to
            :meth:`_build_default_context` in that case and never calls
            this method, so the empty return is for direct callers.
        """
        template = self._context_template
        if not template:
            return ""

        # Ask the FSM that owns *this* stage, and name the stage rather
        # than leaning on a live position.  ``self._fsm`` is the main
        # FSM, and the no-argument form reads its current stage: inside a
        # push that is a subflow stage the main FSM does not have, so
        # both fields came back as the documented default.  A stage
        # declaring ``can_skip: true`` rendered "required" into the
        # system prompt on the same turn the wizard would have accepted
        # the skip.  ``_build_wizard_metadata`` builds the identical
        # two-key context this way.
        stage_name = stage.get("name") or state.current_stage
        active_fsm = self._subflows.fsm_for_state(state) if self._subflows else self._fsm
        extra_context = {
            "can_skip": active_fsm.can_skip(stage_name) if active_fsm else False,
            "can_go_back": (active_fsm.can_go_back(stage_name) if active_fsm else True)
            and len(state.history) > 1,
        }

        return self._renderer.render(
            template,
            stage,
            state,
            extra_context=extra_context,
            mixed_mode=True,
        )

    def _build_default_context(self, stage: dict[str, Any], state: WizardState) -> str:
        """Build context using default hardcoded format.

        This is the original _build_stage_context() logic, preserved for
        backward compatibility when no custom template is configured.

        Args:
            stage: Current stage metadata
            state: Current wizard state

        Returns:
            Context string to append to system prompt
        """
        banks = self._get_banks()
        lines = ["## Current Wizard Stage"]
        lines.append(f"Stage: {stage.get('name', 'unknown')}")

        if stage.get("prompt"):
            lines.append(f"Goal: {stage['prompt']}")

        if stage.get("help_text"):
            lines.append(f"Additional context: {stage['help_text']}")

        if stage.get("suggestions"):
            lines.append(f"Suggested responses: {', '.join(stage['suggestions'])}")

        # Add collected data context PROMINENTLY before instructions
        if state.data:
            filtered_data = {k: v for k, v in state.data.items() if not k.startswith("_")}
            if filtered_data:
                lines.append("\n## ALREADY COLLECTED - DO NOT ASK AGAIN")
                lines.append(
                    "The following information has already been provided by the user. "
                    "Do NOT ask for this information again:"
                )
                for key, value in filtered_data.items():
                    lines.append(f"- {key}: {value}")
                lines.append("")

        # CD-2: Inject collection progress during collection iterations
        # Sibling branching prunes prior inputs from the ancestor path,
        # so the LLM needs an explicit summary of what's been collected.
        if stage.get("collection_mode") == "collection":
            col_config = stage.get("collection_config", {})
            bank_name = col_config.get("bank_name", "")
            bank = banks.get(bank_name)
            if bank and bank.count() > 0:
                max_display = 20
                records = bank.all()
                lines.append(f"\n## Collection Progress ({bank_name})")
                lines.append(f"{bank.count()} items collected so far:")
                for record in records[:max_display]:
                    summary = ", ".join(
                        f"{v}" for k, v in record.data.items() if not k.startswith("_")
                    )
                    lines.append(f"- {summary}")
                if len(records) > max_display:
                    lines.append(f"- ... and {len(records) - max_display} more")
                lines.append("")

        # CD-3: Inject compiled artifact snapshot at guided-to-dynamic boundary
        stage_manages_tools = self._stage_manages_tools(stage)
        artifact = self._get_artifact()
        if stage_manages_tools and artifact:
            has_data = artifact.fields or any(
                bank.count() > 0 for bank in artifact.sections.values()
            )
            if has_data:
                max_section_display = 20
                lines.append("\n## Collection Summary")
                compiled = artifact.compile()
                for key, value in compiled.items():
                    if key.startswith("_"):
                        continue
                    if isinstance(value, list):
                        continue  # Sections handled below
                    if value is not None:
                        lines.append(f"- {key}: {value}")
                for section_name, bank in artifact.sections.items():
                    if bank.count() > 0:
                        lines.append(f"\n### {section_name} ({bank.count()} records)")
                        for record in bank.all()[:max_section_display]:
                            summary = ", ".join(
                                f"{v}" for k, v in record.data.items() if not k.startswith("_")
                            )
                            lines.append(f"- {summary}")
                        if bank.count() > max_section_display:
                            lines.append(f"- ... and {bank.count() - max_section_display} more")
                lines.append("")

        if state.completed:
            lines.append("\nThe wizard is complete. Summarize what was collected.")
        else:
            lines.append(
                "\nYou MUST focus on the goal above. Do NOT ask about topics "
                "from other stages. Only gather information that has NOT "
                "already been collected. Be conversational and helpful."
            )

        return "\n".join(lines)

    def _stage_strategy_name(self, stage: dict[str, Any]) -> str:
        """The stage's ``reasoning``, or the wizard default, lower-cased."""
        name: str = stage.get("reasoning") or self._default_tool_reasoning
        return name.lower()

    def _resolve_stage_strategy(
        self,
        stage: dict[str, Any],
        components: dict[str, Any] | None = None,
    ) -> ReasoningStrategy | None:
        """Resolve the reasoning strategy for a wizard stage.

        Looks up the strategy by name in the plugin registry, using the
        per-stage ``reasoning`` key with a fallback to the wizard-level
        ``default_tool_reasoning``.

        Returns ``None`` for the ``"single"`` path (direct
        ``manager.complete()``).

        Args:
            stage: Stage metadata dict
            components: The reply's runtime objects
                (:meth:`StageCall.components`), passed to the strategy
                alongside the parent wizard's forwardable collaborators.

        Returns:
            A freshly-created strategy instance, or ``None`` for the
            single-call fast path.
        """
        from .registry import get_registry

        name = self._stage_strategy_name(stage)

        if name == "single":
            return None

        if name == "wizard":
            from dataknobs_common.exceptions import ConfigurationError

            raise ConfigurationError(
                "Cannot use 'reasoning: wizard' inside a wizard stage. "
                "Nested wizards share the conversation manager, causing "
                "metadata collisions, and the inner wizard's multi-turn "
                "FSM cannot function within a single outer-stage turn. "
                "Use wizard subflows instead — see wizard-subflows.md.",
                context={"stage": stage.get("name", "?")},
            )

        # Build config for strategy creation
        reasoning_config = dict(stage.get("reasoning_config") or {})
        reasoning_config["strategy"] = name

        # Inject wizard-level defaults that strategies may need
        if "max_iterations" not in reasoning_config:
            reasoning_config["max_iterations"] = self._get_max_iterations(stage)
        store_trace = stage.get("store_trace", self._default_store_trace)
        if "store_trace" not in reasoning_config:
            reasoning_config["store_trace"] = store_trace
        verbose = stage.get("verbose", self._default_verbose)
        if "verbose" not in reasoning_config:
            reasoning_config["verbose"] = verbose

        from dataknobs_common.exceptions import ConfigurationError, PluginConfigError

        # The parent wizard's forwardable collaborators (``self.components``
        # minus the wizard's ``INTERNAL_COMPONENTS``, which include every
        # runtime-object name, so the two never collide) and this reply's
        # runtime objects go to the sub-strategy opaquely.
        # Wizard-stage-safe strategies declare ``**kwargs`` and consume
        # what they accept; strict-signature strategies surface a clear
        # TypeError documenting the convention.
        forwarded = {**self._get_forwardable_components(), **(components or {})}
        try:
            return get_registry().create(
                config=reasoning_config,
                **forwarded,
            )
        except PluginConfigError as e:
            # A config refusal raised while building the strategy: the
            # stage's ``reasoning_config``, or a section the strategy
            # built through another registry, did not fit its class. The
            # registry raises this type only for a refusal
            # ``StructuredConfig`` wrote, whose text names keys and never
            # a value -- it bounds a strategy's own error, this type
            # included -- so the words are kept. Its message names the
            # plugin whose config was refused ("Failed to create plugin
            # '<key>': ..."), and its context that plugin's ``key`` and
            # ``registry``, so only the stage is prefixed.
            stage_name = stage.get("name", "?")
            raise ConfigurationError(
                f"Wizard stage '{stage_name}': {e}",
                context={**e.context, "stage": stage_name, "strategy": name},
            ) from e
        except Exception as e:
            stage_name = stage.get("name", "?")
            hint = _maybe_strict_signature_hint(e, forwarded)
            # Bounded message: this constructs a strategy named by consumer
            # config, so `e` is whatever that constructor raised -- a strategy
            # holding a database or an LLM client raises with its URL in the
            # message, and ConfigurationError is rendered at the HTTP boundary.
            # The strategy name, stage name, and exception type are bounded,
            # and `hint` is authored text plus collaborator *names*. The
            # original travels on __cause__.
            raise ConfigurationError(
                f"Failed to create strategy '{name}' for wizard "
                f"stage '{stage_name}' ({type(e).__name__}){hint}",
                context={"stage": stage_name, "strategy": name},
            ) from e

    def _stage_manages_tools(self, stage: dict[str, Any]) -> bool:
        """Check if the stage's strategy declares manages_tools capability.

        Looks up the strategy class in the registry and calls its
        class-level ``capabilities()`` — no instance creation needed.

        Returns ``False`` for ``"single"`` or unregistered strategies.
        """
        return self._strategy_manages_tools(self._stage_strategy_name(stage))

    @staticmethod
    def _strategy_manages_tools(name: str) -> bool:
        """Whether the strategy registered as *name* runs its own tool calls.

        ``False`` for ``"single"`` (the manager call) and for a name the
        registry does not hold.
        """
        caps = strategy_capabilities(name)
        return bool(caps and caps.manages_tools)

    def _get_max_iterations(self, stage: dict[str, Any]) -> int:
        """Get maximum ReAct iterations for a stage.

        Args:
            stage: Stage metadata dict

        Returns:
            Max iterations (from stage config or default)
        """
        return stage.get("max_iterations") or self._default_max_iterations

    def _build_extra_context(self) -> dict[str, Any]:
        """Build the extra context dict for strategy delegation.

        Collects wizard-owned state (banks, artifacts, catalog) into a
        dict that strategies receive via ``extra_context`` kwargs.

        Returns:
            Dict of wizard context entries (may be empty).
        """
        extra_context: dict[str, Any] = {}
        banks = self._get_banks()
        artifact = self._get_artifact()
        catalog = self._get_catalog()
        if banks:
            extra_context["banks"] = banks
        if artifact:
            extra_context["artifact"] = artifact
        if catalog:
            extra_context["catalog"] = catalog
        return extra_context

    def _stage_strategy(self, call: StageCall) -> ReasoningStrategy | None:
        """Create the reply's strategy with the wizard's runtime objects.

        They are components (:meth:`StageCall.components`), which the
        strategy reads from ``self.components``.  Returns ``None`` for
        the ``single`` path.
        """
        return self._resolve_stage_strategy(call.stage, call.components())

    async def _stage_reply(self, manager: Any, call: StageCall) -> Any:
        """Make one buffered LLM-mode stage reply.

        A ``single`` stage calls the manager; any other stage calls its
        strategy, with the same keywords.  Tool calls left in the reply,
        which its strategy did not run, are run by ``call.runner`` before
        the reply is returned, so lifecycle signals read from ``call``
        afterwards include what those tools requested. A strategy that
        declares ``manages_tools`` runs its own (:meth:`_runner_for`).
        """
        strategy = self._stage_strategy(call)
        if strategy is None:
            response = await manager.complete(**call.call_kwargs())
        else:
            response = await strategy.generate(manager=manager, llm=call.llm, **call.call_kwargs())
        runner = self._runner_for(call)
        if runner is not None and getattr(response, "tool_calls", None):
            response = await runner.run_calls(response, call)
        return response

    def _runner_for(self, call: StageCall) -> ToolCallRunner | None:
        """The runner for the calls left in *call*'s reply, if any.

        ``None`` when the reply was made by a strategy that declares
        ``manages_tools``: it runs its calls itself, so any it returns
        were already answered or left by its own cap. A reply the wizard
        makes with the manager (``"single"``) has its calls run.
        """
        if self._strategy_manages_tools(call.strategy_name):
            return None
        return call.runner

    async def _stream_stage_reply(
        self,
        manager: Any,
        call: StageCall,
    ) -> AsyncIterator[LLMStreamResponse]:
        """Stream one LLM-mode stage reply.

        Streaming counterpart of :meth:`_stage_reply`.  A strategy that
        yields a complete response rather than chunks has it wrapped as
        one final chunk, keeping its tool calls.  The chunks stream through
        ``call.runner`` when there is one, which runs the calls they carry
        and streams the re-calls after them.
        """
        chunks = self._stage_chunks(manager, call)
        runner = self._runner_for(call)
        if runner is not None:
            chunks = runner.stream_calls(chunks, call)
        async for chunk in chunks:
            yield chunk

    async def _stage_chunks(
        self,
        manager: Any,
        call: StageCall,
    ) -> AsyncIterator[LLMStreamResponse]:
        """Stream the reply's model call, or its strategy's, as chunks."""
        strategy = self._stage_strategy(call)
        chunks: AsyncIterator[Any] = (
            manager.stream_complete(**call.call_kwargs())
            if strategy is None
            else strategy.stream_generate(manager=manager, llm=call.llm, **call.call_kwargs())
        )
        async for chunk in chunks:
            if isinstance(chunk, LLMStreamResponse):
                yield chunk
            else:
                content = getattr(chunk, "content", str(chunk))
                yield LLMStreamResponse(
                    delta=content,
                    is_final=True,
                    finish_reason="stop",
                    tool_calls=getattr(chunk, "tool_calls", None),
                    metadata=getattr(chunk, "metadata", {}),
                )

    # =================================================================
    # Streaming response generation
    # =================================================================

    async def stream_generate_stage_response(
        self,
        manager: Any,
        llm: Any,
        stage: dict[str, Any],
        state: WizardState,
        tools: list[Any] | None,
        stream_ctx: StreamStageContext,
        track_render: bool = True,
    ) -> AsyncIterator[LLMStreamResponse]:
        """Stream response appropriate for current stage.

        Streaming counterpart of :meth:`generate_stage_response`, and
        selects its template through the same
        :meth:`_select_active_template`.  Two response paths:

        1. **Template mode** — renders template, yields single chunk.
        2. **LLM mode** — streams the reply through
           :meth:`_stream_stage_reply`: the manager for a ``single``
           stage, the stage's strategy otherwise.

        Early returns (template, ``llm_assist``) emit as single final
        chunks because they are short, scoped responses that don't
        benefit from token-level streaming.

        Args:
            manager: ConversationManager instance
            llm: LLM provider
            stage: Current stage metadata
            state: Current wizard state
            tools: Available tools
            stream_ctx: Mutable context populated with lifecycle signals
                after the stream completes.
            track_render: If True (default), increment the stage's
                render count after the stream completes.  Pass False
                when (a) the caller has already incremented the render
                count explicitly (confirmation path), or (b) for
                subflow push paths where confirmation should fire on
                the user's next response.  The increment is placed
                after the final yield so that abandoned streams (via
                ``aclose()`` / ``GeneratorExit``) skip it — matching
                the pre-consolidation caller-side behavior.

        Yields:
            :class:`LLMStreamResponse` chunks.
        """
        stage_name = stage.get("name", "unknown")
        wizard_snapshot = {"wizard": self._build_wizard_metadata(state)}

        # ── Template mode ────────────────────────────────────────
        active_template, is_greeting = self._select_active_template(stage, state)

        if active_template:
            content, llm_response = await self._resolve_template_content(
                manager,
                llm,
                stage,
                state,
                active_template,
                wizard_snapshot,
            )
            # Propagate LLM metadata (usage, model) when llm_assist fired
            chunk_kwargs: dict[str, Any] = {
                "delta": content,
                "is_final": True,
                "finish_reason": "stop",
                "metadata": wizard_snapshot,
            }
            if llm_response is not None:
                usage = getattr(llm_response, "usage", None)
                model = getattr(llm_response, "model", None)
                if usage:
                    chunk_kwargs["usage"] = usage
                if model:
                    chunk_kwargs["model"] = model
            yield LLMStreamResponse(**chunk_kwargs)
            if is_greeting:
                state.increment_greeting_count(stage_name)
            elif track_render and self._stage_tracks_renders(stage):
                state.increment_render_count(stage_name)
            return

        # ── LLM mode ────────────────────────────────────────────
        call = self._stage_call(manager, llm, stage, state, tools, wizard_snapshot)
        logger.debug(
            "Streaming response for stage '%s' (tools=%s, strategy=%s)",
            stage_name,
            [getattr(t, "name", str(t)) for t in call.tools] if call.tools else None,
            call.strategy_name,
        )
        async for chunk in self._stream_stage_reply(manager, call):
            yield chunk
        (
            stream_ctx.tool_completion_requested,
            stream_ctx.tool_completion_summary,
            stream_ctx.tool_restart_requested,
        ) = call.signals()

        # Increment after final yield — only reached when stream is
        # fully consumed.  If the caller abandons via aclose(),
        # GeneratorExit is thrown at the yield point and this code
        # is skipped.
        # Only fires for stages that configure a template but did not
        # render one this turn (a conversation stage past its first
        # render).  For pure LLM stages the predicate is False, so this
        # is a no-op.
        if track_render and self._stage_tracks_renders(stage):
            state.increment_render_count(stage_name)

    def render_departing_stage(self, stage: dict[str, Any], state: WizardState) -> str | None:
        """Render the template a stage shows as the turn leaves it.

        Two paths leave a stage without giving it a turn of its own, and
        both collect what it would have said: the auto-advance loop, which
        steps past it, and a subflow pop, which leaves an ``is_end`` stage
        on the same turn it was entered.  Selection goes through
        :meth:`_select_active_template`, so a stage contributes the
        template the turn would have rendered rather than whichever one it
        rendered first.

        Public because the second caller reaches it through
        :class:`~dataknobs_bots.reasoning.wizard_subflows.SubflowManager`,
        which owns the pop and is injected with this method the way it is
        injected with :meth:`evaluate_condition`.

        A stage that has no template left to offer contributes nothing.
        That is not the same as what the turn would have said — the turn
        would have fallen through to LLM mode — but a collector cannot
        call the LLM, and re-offering an opening line the stage has
        already delivered is the worse of the two answers.

        Args:
            stage: Stage metadata dict
            state: Current wizard state

        Returns:
            Rendered template string, or None if no template applies
        """
        template, is_greeting = self._select_active_template(stage, state)
        if not template:
            return None

        stage_name = stage.get("name", "unknown")
        try:
            rendered = self._render_response_template(template, stage, state)
        except TemplateError:
            # A collector must not be able to abort the structural step it
            # decorates. Both callers leave the stage either way -- the
            # auto-advance loop has already stepped past it, and the pop
            # runs immediately after this returns -- so raising here would
            # strand the wizard on a stage it has finished with rather
            # than merely losing the message.
            logger.warning(
                "Stage '%s' template failed to render while leaving it; "
                "the stage contributes no message",
                stage_name,
                exc_info=True,
            )
            return None
        logger.debug(
            "Rendered message stage '%s' template during auto-advance (%d chars)",
            stage_name,
            len(rendered),
        )
        if is_greeting:
            state.increment_greeting_count(stage_name)
        else:
            # Track render count so re-visiting won't re-confirm
            state.increment_render_count(stage_name)
        return rendered

    def _build_clarification_groups(
        self,
        missing_fields: set[str],
        stage: dict[str, Any],
        wizard_state: WizardState | None = None,
    ) -> list[dict[str, Any]]:
        """Build grouped clarification questions for missing fields.

        Maps missing fields to configured groups.  Ungrouped fields get
        individual questions derived from their schema description.

        Args:
            missing_fields: Set of required field names still missing.
            stage: Current stage metadata (for schema access).
            wizard_state: Current wizard state (for derivation source
                checking).

        Returns:
            List of dicts with ``fields`` and ``question`` keys.
            Empty list if no missing fields remain after filtering.
        """
        if not missing_fields:
            return []

        properties = StageSchema.from_stage(stage).properties

        # Filter out derivable fields if configured
        effective_missing = set(missing_fields)
        if (
            self._clarification_exclude_derivable
            and self._field_derivations
            and wizard_state is not None
        ):
            available_fields = set(wizard_state.data) | effective_missing
            derivable = {
                rule.target for rule in self._field_derivations if rule.source in available_fields
            }
            effective_missing -= derivable

        if not effective_missing:
            return []

        # Match to configured groups
        grouped_fields: set[str] = set()
        result: list[dict[str, Any]] = []

        for group in self._clarification_groups:
            group_fields = set(group.get("fields", []))
            overlap = group_fields & effective_missing
            if overlap:
                result.append(
                    {
                        "fields": sorted(overlap),
                        "question": group["question"],
                    }
                )
                grouped_fields |= overlap

        # Ungrouped fields get individual entries from schema description
        for fld in sorted(effective_missing - grouped_fields):
            prop = properties.get(fld, {})
            description = prop.get("description", fld.replace("_", " "))
            result.append(
                {
                    "fields": [fld],
                    "question": f"What is the {description}?",
                }
            )

        return result

    @staticmethod
    def _get_last_user_message(manager: Any) -> str:
        """Extract the last user message from conversation.

        Prefers ``raw_content`` from message/node metadata (set by DynaBot
        when knowledge-base or memory context is prepended) so that
        downstream consumers (including the extraction pipeline) see the
        user's original message without context noise.

        Args:
            manager: ConversationManager instance

        Returns:
            Last user message text
        """
        messages = manager.get_messages()
        for msg in reversed(messages):
            if msg.get("role") == "user":
                # Check for raw_content in metadata (set by DynaBot when
                # knowledge/memory context was prepended to the message).
                metadata = msg.get("metadata") or {}
                raw = metadata.get("raw_content")
                if raw is not None:
                    return str(raw)

                content = msg.get("content", "")
                # Handle plain string content
                if isinstance(content, str):
                    return content
                # Handle structured content (list of content parts)
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            return str(part.get("text", ""))
        return ""
