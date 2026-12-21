# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Wizard reasoning strategy for guided conversational flows.

This module implements FSM-backed reasoning for DynaBot, enabling
guided conversational wizard flows with validation, data collection,
and branching logic.

Data types, constants, and standalone helpers live in
:mod:`wizard_types`.  This module re-exports them for backward
compatibility.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import functools
import inspect
import logging
import time
import uuid
import weakref
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterator,
    Mapping,
)
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, ParamSpec, TypeVar

from dataknobs_common.copying import copy_structure
from dataknobs_common.lifecycle import aclose_if_owned
from dataknobs_common.paths import safe_join_or_raise
from dataknobs_common.serialization import sanitize_for_json
from dataknobs_common.structured_config import StructuredConfigConsumer
from dataknobs_llm import LLMStreamResponse
from dataknobs_llm.conversations.storage import ConversationNode, get_node_by_id
from dataknobs_llm.tools.context import ToolWizardState

from .base import (
    STAGE_RUNTIME_COMPONENTS,
    ProcessResult,
    ReasoningManagerProtocol,
    ReasoningStrategy,
    StreamStageContext,
    ToolCallRunner,
    ToolCallSpec,
    TurnHandle,
)
from .observability import (
    TransitionRecord,
    WizardStateSnapshot,
    WizardTaskList,
    create_transition_record,
)
from .wizard_config import WizardReasoningConfig
from .wizard_confirmation import ConfirmationEvaluator
from .wizard_derivations import (
    DerivationRule,
    parse_derivation_rules,
)
from .wizard_extraction import WizardExtractor
from .wizard_grounding import (
    CompositeMergeFilter,
    MergeFilter,
    SchemaGroundingFilter,
    ValueExpansionConfig,
)
from .wizard_hooks import TurnHookCallback, WizardHooks
from .wizard_navigation import WizardNavigator
from .wizard_response import WizardResponder
from .wizard_subflows import SubflowManager
from .wizard_tasks import (
    build_initial_tasks,
    update_field_tasks,
    update_stage_exit_tasks,
    update_tool_tasks,
)
from .wizard_types import (  # noqa: F401 — re-exports for backward compat
    _DEFAULT_AFFIRMATIVE_PHRASES,
    _DEFAULT_AFFIRMATIVE_SIGNALS,
    _DEFAULT_NEGATIVE_PHRASES,
    _DEFAULT_NEGATIVE_SIGNALS,
    DEFAULT_BACK_KEYWORDS,
    DEFAULT_EPHEMERAL_KEYS,
    DEFAULT_RECOVERY_PIPELINE,
    DEFAULT_RESTART_KEYWORDS,
    DEFAULT_SKIP_KEYWORDS,
    RECOVERY_BOOLEAN,
    RECOVERY_CLARIFICATION,
    RECOVERY_DERIVATION,
    RECOVERY_FOCUSED_RETRY,
    RECOVERY_SCOPE_ESCALATION,
    SCOPE_BREADTH,
    VALID_RECOVERY_STRATEGIES,
    ExtractionPipelineResult,
    FinalizePreambleResult,
    LifecycleSignals,
    NavigationCommandConfig,
    NavigationConfig,
    StagePosition,
    StageSchema,
    SubflowContext,
    ToolResultMappingEntry,
    TurnContext,
    WizardAdvanceResult,
    WizardStageContext,
    WizardState,
    WizardTurnHandle,
    _is_json_safe,
    _load_merge_filter,
    _normalize_enum_value,
    _validate_strategy_names,
    is_json_safe,
    load_merge_filter,
    normalize_enum_value,
    stage_position,
    validate_strategy_names,
)

if TYPE_CHECKING:
    from dataknobs_bots.bot.turn import ToolExecution
    from dataknobs_bots.prompts.resolver import PromptResolver
    from dataknobs_data import AsyncDatabase, SyncDatabase

    from ..memory.bank import AsyncMemoryBank

    from .wizard_fsm import WizardFSM

logger = logging.getLogger(__name__)

#: Placeholder ``wizard_config`` value for the pre-built-FSM construction
#: path. ``WizardReasoning.__init__`` receives an already-built ``WizardFSM``
#: (not a config source), and ``WizardFSM`` does not retain the raw
#: ``wizard_config`` it was built from — so a synthesized envelope cannot
#: reconstruct the original value. The sentinel satisfies the required-field
#: ``__post_init__`` guard and is provably inert: ``self.config.wizard_config``
#: is consumed only inside ``from_config`` (to build the FSM) and is read
#: nowhere at runtime. The config-driven ``from_config`` path passes the real
#: typed config, so only the direct-ctor path carries the sentinel.
_INJECTED_FSM_SENTINEL = "<injected-fsm>"


# Re-exports for backward compatibility are handled by the import block
# above (from .wizard_types import ...).  All public names that were
# previously defined here are still importable from this module.


class _DefaultConvKey:
    """Sentinel type for the construction-time / no-active-turn bank slot.

    A distinct singleton *type* — not a magic string — so a real
    ``conversation_id`` (untrusted input) can never collide with the reserved
    default-slot key by happening to be named the same thing.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<no-conversation>"


#: Reserved key for the construction-time / no-active-turn bank slot.
#: A wizard builds its banks at construction (so non-turn readers -- the
#: ``_build_transform_context`` fallback, direct introspection -- see banks
#: before any conversation runs) into this slot.
#: The first real conversation *adopts* this pristine slot (re-keying it to
#: that conversation's id) so the common single-conversation case builds its
#: banks exactly once, byte-identical to the pre-per-conversation behavior.
#: With a persistent bank it is closed instead: see ``_open_slot``.
_DEFAULT_CONV_KEY: _DefaultConvKey = _DefaultConvKey()

#: A per-conversation bank-slot key: a real ``conversation_id`` string, or the
#: :data:`_DEFAULT_CONV_KEY` sentinel for the construction-time slot.
_ConvKey = str | _DefaultConvKey


def _conversation_key(manager: Any) -> _ConvKey:
    """Resolve a manager's conversation id to a bank-slot key.

    Returns the manager's ``conversation_id`` when present, else the
    :data:`_DEFAULT_CONV_KEY` sentinel (non-conversational / id-less callers
    share the construction-time slot). Centralizes the idiom so every turn and
    checkpoint entry point keys its banks identically.
    """
    return getattr(manager, "conversation_id", None) or _DEFAULT_CONV_KEY


def _conversation_owner(conversation_id: str) -> str:
    """The owner a conversation's records have in a bank's persistent backend."""
    return f"conversation:{conversation_id}"


def _state_owner(bank_owner: str | None) -> str:
    """The owner an ``advance()`` state's records have in one."""
    return f"state:{bank_owner}"


#: Whose a seed's records are in a shared section: nobody's who can restart,
#: undo or be deleted, since everybody reads them.
_SEED_OWNER = "seed"

#: The key a conversation node's metadata has :meth:`WizardReasoning._describe_banks`
#: under, beside ``wizard_fsm_state``.
_BANKS_AT_NODE = "wizard_banks"


def _metadata_at_or_above(manager: Any, node_id: str) -> Mapping[str, Any] | None:
    """What the wizard last saved on the way to a node of the conversation.

    It saves once a turn, on the node of its reply, so a node without it is
    one that a turn ended on before the wizard could save. Returns an empty
    mapping when no node on the way has any, as before the wizard's first
    turn, and ``None`` when the conversation has no such node.
    """
    state = getattr(manager, "state", None)
    node = get_node_by_id(state.message_tree, node_id) if state is not None else None
    if node is None:
        return None
    while node is not None:
        if isinstance(node.data, ConversationNode) and node.data.metadata.get("wizard_fsm_state"):
            return node.data.metadata
        node = node.parent
    return {}


@dataclass
class _ConvBankState:
    """Per-conversation live bank state for :class:`WizardReasoning`.

    Transient — rebuilt from the per-conversation snapshot persisted in
    ``manager.metadata['wizard']``. Replaces the former single shared
    ``self._banks`` / ``self._artifact`` / ``self._catalog`` slots so
    concurrent conversations served by one strategy do not clobber or tear
    down each other's live banks. ``initialized`` records whether this
    conversation's banks have been built from the templates yet.

    An :meth:`WizardReasoning.advance` call has one of its own, opened from
    the banks its ``WizardState`` carries and closed when the call ends.

    ``synced_fields`` is the artifact's field values when they last agreed
    with the wizard's data, which is how a sync tells a field the artifact
    changed from one the user did.

    ``owner`` is whose records its banks add to a persistent backend, when
    the key the slot is found by does not say: for an ``advance()`` call.
    """

    banks: dict[str, Any] = field(default_factory=dict)
    artifact: Any = None
    catalog: Any = None
    last_wizard_state: WizardState | None = None
    initialized: bool = False
    synced_fields: dict[str, Any] = field(default_factory=dict)
    owner: str | None = None


@dataclass(frozen=True)
class _Serving:
    """Whose banks one wizard is using, in one task.

    ``banks_of`` is a conversation's key, or the slot of an ``advance()``
    call. ``running`` is true while one of the wizard's entry points runs, so
    an entry point called inside it knows to put this back.
    """

    banks_of: _ConvKey | _ConvBankState = _DEFAULT_CONV_KEY
    running: bool = False


#: What each wizard is serving in this task. ``asyncio`` copies the context
#: into each ``Task``, so concurrent turns in tasks of their own do not see
#: each other's. One entry per wizard, because a turn of one wizard may call
#: another (from a hook, a transform or a tool) in the same task. Keyed
#: weakly: a context can outlive the wizards it has served. The mapping is
#: replaced and never changed, since contexts share it.
_serving_by_wizard: contextvars.ContextVar[
    Mapping[weakref.ref[WizardReasoning], _Serving] | None
] = contextvars.ContextVar("wizard_serving", default=None)

_P = ParamSpec("_P")
_T = TypeVar("_T")


def _entered(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[WizardReasoning, _ConvKey]:
    """The wizard an entry point was called on, and the conversation it serves.

    Its first argument after ``self``, by position or by name, is the turn's
    ``manager`` or the ``handle`` that holds it.
    """
    turn = args[1] if len(args) > 1 else kwargs.get("handle", kwargs.get("manager"))
    return args[0], _conversation_key(turn.manager if isinstance(turn, TurnHandle) else turn)


def _serves_conversation(
    method: Callable[_P, Awaitable[_T]],
) -> Callable[_P, Coroutine[Any, Any, _T]]:
    """Run an entry point on the banks of its manager's (or handle's) conversation.

    A subclass that overrides one is served from where it calls ``super()``;
    to use the banks before that, decorate the override too.
    """

    @functools.wraps(method)
    async def serve(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        wizard, key = _entered(args, kwargs)
        with wizard._serving(key):
            return await method(*args, **kwargs)

    return serve


def _streams_conversation(
    method: Callable[_P, AsyncIterator[_T]],
) -> Callable[_P, AsyncIterator[_T]]:
    """:func:`_serves_conversation` for a streaming entry point.

    The consumer's code runs between chunks, in the same task, and may hold
    another conversation there, so each chunk is produced under its own
    :meth:`WizardReasoning._serving` rather than all of them under one.
    """

    @functools.wraps(method)
    async def serve(*args: _P.args, **kwargs: _P.kwargs) -> AsyncIterator[_T]:
        wizard, key = _entered(args, kwargs)
        stream = method(*args, **kwargs)
        try:
            while True:
                with wizard._serving(key):
                    try:
                        chunk = await anext(stream)
                    except StopAsyncIteration:
                        return
                yield chunk
        finally:
            # Closing it runs the turn's own clean-up, on the turn's banks.
            if isinstance(stream, AsyncGenerator):
                with wizard._serving(key):
                    await stream.aclose()

    return serve


class WizardReasoning(StructuredConfigConsumer[WizardReasoningConfig], ReasoningStrategy):
    """FSM-backed reasoning strategy for guided conversational flows.

    Unlike SimpleReasoning (single LLM call) or ReActReasoning (iterative
    tool use), WizardReasoning guides conversations through defined stages
    with validation, data collection, and branching logic.

    The wizard configuration (wizard.yaml) defines:
    - Stages (states in FSM terms)
    - Transitions between stages
    - Validation schemas per stage
    - Stage-specific prompts and tools

    Configuration example::

        reasoning:
          strategy: wizard
          config:
            wizard_config: path/to/wizard.yaml
            extraction_config:
              provider: ollama
              model: qwen3-coder
            strict_validation: true

    Attributes:
        _fsm: WizardFSM instance managing state transitions
        _extractor: Optional SchemaExtractor for data extraction
        _navigator: WizardNavigator handling navigation commands and amendments
        _extraction: WizardExtractor handling the extraction pipeline
        _strict_validation: Whether to enforce schema validation
        _hooks: Optional WizardHooks for lifecycle events

    Injecting a runtime collaborator after construction:
        Per-stage pipeline steps are **rebuilt from config on every turn** (a
        fresh, cacheless ``get_registry().create(...)`` per turn via
        :meth:`WizardResponder._resolve_stage_strategy`), so a post-construction
        setter on a *step instance* is silently discarded before the next turn.
        Inject a runtime collaborator through the components channel instead —
        :meth:`StructuredConfigConsumer.set_component` (name, value) on this
        strategy — which :meth:`forwardable_components` reads live on each
        rebuild, so the collaborator reaches the next turn's per-stage
        sub-strategies. Do NOT use post-construction setters on step instances.
    """

    #: Typed config pointer (read by the reasoning validation resolver and
    #: the ``StructuredConfigConsumer`` mixin lifecycle).
    CONFIG_CLS: ClassVar[type[WizardReasoningConfig]] = WizardReasoningConfig

    #: Collaborators excluded from the inherited
    #: :meth:`StructuredConfigConsumer.forwardable_components` so per-stage
    #: sub-strategies built via :meth:`WizardResponder._resolve_stage_strategy`
    #: never receive them. Only contains names that are semantically *not
    #: shareable* with children: the outer wizard's FSM handle, and the
    #: per-reply runtime objects
    #: (:data:`~dataknobs_bots.reasoning.base.STAGE_RUNTIME_COMPONENTS`),
    #: which each stage reply hands its strategy itself — a parent-level
    #: collaborator under one of those names is never forwarded over the
    #: reply's own. Shared infrastructure the wizard also consumes (e.g.
    #: ``prompt_resolver``, ``knowledge_base``) is intentionally NOT listed
    #: here: it flows through ``forwardable_components()`` to sub-strategies
    #: that need it.
    INTERNAL_COMPONENTS: ClassVar[frozenset[str]] = (
        frozenset({"wizard_fsm"}) | STAGE_RUNTIME_COMPONENTS
    )

    def __init__(
        self,
        wizard_fsm: WizardFSM,
        extractor: Any | None = None,
        strict_validation: bool = True,
        hooks: WizardHooks | None = None,
        auto_advance_filled_stages: bool = False,
        context_template: str | None = None,
        allow_post_completion_edits: bool = False,
        section_to_stage_mapping: dict[str, str] | None = None,
        default_tool_reasoning: str = "single",
        default_max_iterations: int = 3,
        default_store_trace: bool = False,
        default_verbose: bool = False,
        artifact_registry: Any | None = None,
        review_executor: Any | None = None,
        context_builder: Any | None = None,
        extraction_scope: str = "wizard_session",
        conflict_strategy: str = "latest_wins",
        log_conflicts: bool = True,
        extraction_grounding: bool = True,
        merge_filter: MergeFilter | None = None,
        skip_builtin_grounding: bool = False,
        grounding_overlap_threshold: float = 0.5,
        expansion_config: ValueExpansionConfig | None = None,
        scope_escalation_enabled: bool = False,
        scope_escalation_scope: str = "wizard_session",
        recent_messages_count: int = 3,
        field_derivations: list[DerivationRule] | None = None,
        enum_normalize: bool = True,
        normalize_threshold: float = 0.7,
        reject_unmatched: bool = True,
        boolean_recovery: bool = True,
        recovery_pipeline: list[str] | None = None,
        focused_retry_enabled: bool = False,
        focused_retry_max_retries: int = 1,
        clarification_groups: list[dict[str, Any]] | None = None,
        clarification_exclude_derivable: bool = False,
        clarification_template: str | None = None,
        initial_data: dict[str, Any] | None = None,
        consistent_navigation_lifecycle: bool = True,
        prompt_resolver: PromptResolver | None = None,
        *,
        config: WizardReasoningConfig | None = None,
        _owns_fsm: bool = False,
        _forwarded_components: Mapping[str, Any] | None = None,
        **config_overrides: Any,
    ):
        """Initialize WizardReasoning.

        Args:
            wizard_fsm: WizardFSM instance for state management
            extractor: Optional SchemaExtractor for data extraction
            strict_validation: Enforce schema validation (default: True)
            hooks: Optional WizardHooks for lifecycle callbacks
            auto_advance_filled_stages: Automatically skip stages where all
                required fields are already filled (default: False)
            context_template: Custom Jinja2 template for stage context.
                When set, replaces the default context formatting.
            allow_post_completion_edits: Allow re-opening wizard after completion
                when user requests changes (default: False)
            section_to_stage_mapping: Custom mapping of section names to stage
                names for amendment detection (optional)
            default_tool_reasoning: Default reasoning mode for stages with tools.
                "single" for single LLM call, "react" for ReAct-style loop.
            default_max_iterations: Default max iterations for ReAct-style reasoning.
            default_store_trace: Default store_trace for ReAct stages. Stores
                reasoning trace in conversation metadata (default: False).
            default_verbose: Default verbose for ReAct stages. Enables
                debug-level logging for reasoning steps (default: False).
            artifact_registry: Optional ArtifactRegistry for artifact management.
            review_executor: Optional ReviewExecutor for running reviews.
            context_builder: Optional ContextBuilder for building conversation context.
            extraction_scope: Scope for data extraction. ``"wizard_session"``
                extracts from all user messages in the wizard session
                (default), ``"recent_messages"`` extracts from the last
                N user messages (controlled by ``recent_messages_count``),
                and ``"current_message"`` only extracts from the current
                message.
            conflict_strategy: Strategy for handling conflicting values when
                the same field is extracted from multiple messages. "latest_wins"
                (default) uses the most recent value.
            log_conflicts: Whether to log when field values conflict (default: True).
            extraction_grounding: Enable schema-driven grounding checks that
                verify extracted values against the user's message before
                allowing them to overwrite existing data.  When True (default),
                ungrounded extraction values cannot overwrite previously
                accumulated data --- only grounded values or first-time
                extractions (no existing value) are merged.
            merge_filter: Custom :class:`MergeFilter` implementation for
                domain-specific validation.  When provided alongside
                ``extraction_grounding=True``, both compose via
                :class:`CompositeMergeFilter` (grounding runs first,
                then the custom filter).  Set
                ``skip_builtin_grounding=True`` to bypass grounding and
                run only the custom filter.
            skip_builtin_grounding: When True and a ``merge_filter`` is
                provided, skip the built-in grounding check entirely.
                The custom filter is responsible for all validation.
                Has no effect when no ``merge_filter`` is set.
            grounding_overlap_threshold: Minimum word-overlap ratio for
                string grounding (0.0--1.0).  Defaults to 0.5.  Only used
                when the built-in grounding filter is active.
            expansion_config: Algorithm parameters for value expansion.
                Uses defaults when ``None``.  Controls conjunction sets,
                phrase-break characters, and field-boundary patterns.
                See :class:`ValueExpansionConfig`.
            scope_escalation_enabled: When True, automatically retry extraction
                with a broader scope when required fields are missing after
                the initial extraction.  Defaults to False (backward-compat).
            scope_escalation_scope: The scope to escalate to when
                ``scope_escalation_enabled`` is True.  One of
                ``"recent_messages"`` or ``"wizard_session"`` (default).
            recent_messages_count: Number of prior user messages to include
                when using the ``"recent_messages"`` extraction scope.
                Defaults to 3.  Configured under ``scope_escalation``
                in the wizard settings YAML.
            field_derivations: List of
                :class:`~dataknobs_bots.reasoning.wizard_derivations.DerivationRule`
                objects defining deterministic field-to-field transforms.
                When a source field is present but a target field is
                missing, the framework derives the target without an
                LLM call.  Configured under ``derivations`` in the
                wizard settings YAML.
            enum_normalize: When True (default), normalize extracted enum
                values to canonical enum entries via case-insensitive and
                fuzzy matching.  Per-field ``x-extraction.normalize``
                overrides this setting.  Configured under
                ``extraction_hints.enum_normalize`` in wizard settings.
            normalize_threshold: Minimum token-overlap score (0.0--1.0)
                for fuzzy enum matching.  Defaults to 0.7.  Only used
                when enum normalization is active.  Per-field
                ``x-extraction.normalize_threshold`` overrides.
            reject_unmatched: When True (default), enum values that are
                not valid entries after normalization are rejected — the
                field is set to None so it is not merged into wizard
                data.  Works independently of normalization: when
                normalization is disabled, acts as a strict enum
                membership check.  Per-field
                ``x-extraction.reject_unmatched`` overrides.  Configured
                under ``extraction_hints.reject_unmatched`` in wizard
                settings YAML.
            boolean_recovery: When True (default), enable deterministic
                signal-word recovery for boolean fields that extraction
                failed to fill.  Scans the user's message for
                affirmative/negative signal words and sets the field
                value accordingly.  Only runs when ``"boolean_recovery"``
                is included in the recovery pipeline.  Per-field
                ``x-extraction.boolean_recovery`` overrides.  Configured
                under ``extraction_hints.boolean_recovery`` in wizard
                settings YAML.
            recovery_pipeline: Ordered list of recovery strategy names
                to execute when required fields are missing after
                initial extraction.  Valid names: ``"derivation"``,
                ``"scope_escalation"``, ``"focused_retry"``,
                ``"boolean_recovery"``, ``"clarification"``.  Defaults
                to ``["derivation", "scope_escalation"]``.  Add
                ``"boolean_recovery"`` or ``"focused_retry"`` explicitly
                to opt in.
                The pipeline short-circuits when all required fields
                are satisfied.
            focused_retry_enabled: When True, the ``"focused_retry"``
                pipeline strategy builds a minimal schema with only the
                missing required fields and re-extracts.  Defaults to
                False — consumers must opt in.
            focused_retry_max_retries: Maximum number of focused retry
                attempts per turn.  Defaults to 1.
            clarification_groups: List of field group dicts for structured
                clarification questions.  Each dict has ``fields``
                (list of field names) and ``question`` (human-readable
                question text).  When configured, the clarification
                response groups related missing fields into natural
                questions instead of a generic list.
            clarification_exclude_derivable: When True, exclude fields
                that have derivation rules from clarification questions
                (they'll be derived once a source field is provided).
                This applies even when the source is also missing —
                the clarification prompt will ask for the source, and
                derivation fills the target from the user's answer.
            clarification_template: Optional Jinja2 template string for
                rendering clarification questions.  Receives a
                ``field_groups`` variable (list of dicts with ``fields``
                and ``question`` keys).
            initial_data: Optional dict of data to inject into the wizard state
                when a new conversation starts. Useful for passing configuration
                values (e.g., quiz_bank_ids) from the bot config into the wizard
                data dict where transforms can access them.
            consistent_navigation_lifecycle: When True (default), back and skip
                navigation fire the same lifecycle hooks (enter, complete) and
                run auto-advance/subflow-pop as forward transitions do.  Set to
                False to restore the original behavior where back/skip only
                performed the FSM operation without lifecycle hooks.
            config: Pre-built typed :class:`WizardReasoningConfig`. Supplied by
                :meth:`from_config` so the config-driven path's ``self.config``
                carries the real ``wizard_config``. Omitted on the direct,
                pre-built-FSM path (the 174 existing call sites), where a thin
                inert envelope is synthesized instead (see
                :data:`_INJECTED_FSM_SENTINEL`).
            _owns_fsm: Whether this strategy owns ``wizard_fsm``'s
                lifecycle, and therefore closes it in :meth:`close`.
                Default ``False``, because ``wizard_fsm`` is a required
                parameter: the direct-ctor path receives an FSM its caller
                built and may still be stepping, so closing it would be a
                use-after-close. Only :meth:`from_config`, which builds the
                FSM itself via :class:`WizardConfigLoader`, passes ``True``.
                Private because that is the only legitimate setter today.
            _forwarded_components: Opaque collaborator mapping (typically
                captured by :meth:`from_config` from its own ``**kwargs``)
                routed into the mixin's ``self.components`` channel alongside
                ``wizard_fsm``. Consumed via the inherited
                :meth:`StructuredConfigConsumer.forwardable_components`
                (which excludes :attr:`INTERNAL_COMPONENTS`, today
                ``frozenset({"wizard_fsm"})``) for forwarding to per-stage
                sub-strategies in
                :meth:`WizardResponder._resolve_stage_strategy`. ``None``
                (default — the 174 direct-ctor call sites) is treated as
                ``{}`` (no pass-through; byte-identical to the wizard's
                behaviour before sub-strategy collaborator forwarding was
                added). Treated as opaque — the wizard does not
                introspect; each sub-strategy's ``from_config`` decides
                which keys it consumes.
            config_overrides: Loose :class:`WizardReasoningConfig` field
                overrides for the synthesized envelope (direct-ctor path only).
                Unknown keys raise ``TypeError`` via the dataclass constructor;
                combining them with a typed ``config`` is rejected.
        """
        # ``wizard_fsm`` is the required live collaborator (a pre-built FSM,
        # not config data); it travels through the mixin's collaborator
        # channel. The config (typed / dict / loose kwargs) is projected onto
        # ``self.config`` — mirroring the ``ResourcePool(provider, config)``
        # back-compat positional shortcut.
        if config is None:
            config = WizardReasoningConfig(
                wizard_config=_INJECTED_FSM_SENTINEL,
                strict_validation=strict_validation,
                consistent_navigation_lifecycle=consistent_navigation_lifecycle,
                initial_data=initial_data,
                **config_overrides,
            )
        elif config_overrides:
            raise TypeError(
                "WizardReasoning: cannot combine a typed `config` with loose "
                f"config overrides ({sorted(config_overrides)})."
            )
        # The mixin sets ``self._config``, runs the cooperative
        # ``ReasoningStrategy.__init__`` (initialising greeting/tool/pipeline
        # state), then the no-op ``_setup`` — before this body builds the
        # sub-components from the explicit (FSM-settings-derived) params.
        #
        # Compose ``wizard_fsm`` (the wizard's own consumed collaborator)
        # with the opaque ``_forwarded_components`` (captured by
        # :meth:`from_config` from its ``**kwargs``, ``None`` for the 174
        # direct-ctor call sites) into the mixin's ``_components``
        # channel. ``self.components`` then exposes the union;
        # ``self.forwardable_components()`` (inherited from
        # ``StructuredConfigConsumer``) excludes ``INTERNAL_COMPONENTS``
        # (today ``frozenset({"wizard_fsm"})``) at forwarding time so
        # per-stage sub-strategies never receive the outer wizard's FSM
        # handle.
        components_for_mixin: dict[str, Any] = {"wizard_fsm": wizard_fsm}
        if _forwarded_components:
            components_for_mixin.update(_forwarded_components)
        super().__init__(config, _components=components_for_mixin)
        self._fsm = wizard_fsm
        # Ownership of the FSM's lifecycle. Default False: ``wizard_fsm`` is
        # a *required* parameter, so the overwhelmingly common shape is a
        # caller handing over an FSM it built and still holds. Only
        # ``from_config`` — which builds the FSM itself via the loader —
        # sets this True. Both errors are possible and they are not
        # symmetric: closing a caller's live FSM is a use-after-close, while
        # failing to close one we built leaks a thread. Fail toward the
        # leak, which is the pre-existing behaviour.
        self._owns_fsm = _owns_fsm
        self._extractor = extractor
        self._strict_validation = strict_validation
        self._hooks = hooks
        # Auto-register the manager-metadata inbox bridge as an
        # ``on_turn_start`` hook when the typed config field is set.
        # Constructs a WizardHooks if none was supplied so the inbox
        # feature works without requiring the consumer to configure
        # hooks separately.
        self._maybe_register_inbox_hook()
        self._allow_amendments = allow_post_completion_edits
        self._section_to_stage_mapping = section_to_stage_mapping or {}

        # Validate strategy names at construction time
        _validate_strategy_names(default_tool_reasoning, wizard_fsm)
        self._artifact_registry = artifact_registry
        self._review_executor = review_executor
        self._context_builder = context_builder
        # Field derivations needed by _apply_transition_derivations (stays
        # in wizard.py) and WizardResponder — kept as instance attribute.
        self._field_derivations = field_derivations or []
        self._initial_data: dict[str, Any] = initial_data or {}
        self._consistent_navigation_lifecycle = consistent_navigation_lifecycle

        # Build merge filter chain: grounding (if enabled) → custom.
        # The composite filter is passed directly to WizardExtractor;
        # no instance attribute needed.
        filters: list[MergeFilter] = []
        if extraction_grounding and not skip_builtin_grounding:
            filters.append(
                SchemaGroundingFilter(
                    overlap_threshold=grounding_overlap_threshold,
                    expansion_config=expansion_config,
                )
            )
        if merge_filter is not None:
            filters.append(merge_filter)
        if len(filters) > 1:
            _merge_filter: MergeFilter | None = CompositeMergeFilter(filters)
        elif len(filters) == 1:
            _merge_filter = filters[0]
        else:
            _merge_filter = None

        # Validate recovery pipeline (local — passed to WizardExtractor).
        if recovery_pipeline is not None:
            unknown = set(recovery_pipeline) - VALID_RECOVERY_STRATEGIES
            if unknown:
                logger.warning(
                    "Unknown recovery strategies %s — removing. Valid: %s",
                    sorted(unknown),
                    sorted(VALID_RECOVERY_STRATEGIES),
                )
            _validated_pipeline = [s for s in recovery_pipeline if s in VALID_RECOVERY_STRATEGIES]
        else:
            _validated_pipeline = list(DEFAULT_RECOVERY_PIPELINE)

        # Consolidated rendering layer — routes all template rendering
        # through a single class with consistent context, sandboxing,
        # and error handling.
        from dataknobs_bots.reasoning.wizard_renderer import WizardRenderer

        self._renderer = WizardRenderer()

        # Per-turn keys: cleared at the start of each turn, suppressed
        # in conflict detection, and treated as ephemeral (non-persistent).
        self._per_turn_keys: frozenset[str] = frozenset(
            wizard_fsm.settings.get("per_turn_keys", [])
        )

        # Merge framework-level ephemeral keys with config-declared ones
        # and per-turn keys (which are implicitly ephemeral).
        config_ephemeral = wizard_fsm.settings.get("ephemeral_keys", [])
        self._ephemeral_keys: frozenset[str] = (
            DEFAULT_EPHEMERAL_KEYS | frozenset(config_ephemeral) | self._per_turn_keys
        )

        # Extraction pipeline — handles extract, normalize, merge,
        # defaults, derivations, recovery (extracted to WizardExtractor).
        # Extraction-config params are passed directly (no instance attrs).
        self._extraction = WizardExtractor(
            extractor=self._extractor,
            merge_filter=_merge_filter,
            grounding_overlap_threshold=grounding_overlap_threshold,
            expansion_config=expansion_config,
            enum_normalize=enum_normalize,
            normalize_threshold=normalize_threshold,
            reject_unmatched=reject_unmatched,
            extraction_scope=extraction_scope,
            recent_messages_count=recent_messages_count,
            conflict_strategy=conflict_strategy,
            log_conflicts=log_conflicts,
            per_turn_keys=self._per_turn_keys,
            recovery_pipeline=_validated_pipeline,
            boolean_recovery=boolean_recovery,
            scope_escalation_enabled=scope_escalation_enabled,
            scope_escalation_scope=scope_escalation_scope,
            focused_retry_enabled=focused_retry_enabled,
            focused_retry_max_retries=max(1, focused_retry_max_retries),
            field_derivations=self._field_derivations,
        )

        # Confirmation decision logic — owns the should-confirm gate
        # and snapshot lifecycle (extracted to ConfirmationEvaluator).
        self._confirmation = ConfirmationEvaluator()

        # Per-conversation live bank state. Banks / artifact / catalog are
        # scoped per conversation (keyed by conversation id) instead of a
        # single shared slot, so concurrent conversations served by one
        # strategy never clobber or tear down each other's banks. The
        # ``self._banks`` / ``self._artifact`` / ``self._catalog`` /
        # ``self._last_wizard_state`` attributes are properties resolving the
        # active conversation's slot (see :meth:`_current_slot`). At
        # construction the active key is :data:`_DEFAULT_CONV_KEY`, so the
        # builds below populate that pristine slot; the first real
        # conversation adopts it (byte-identical single-conversation build).
        self._conv_state: dict[_ConvKey, _ConvBankState] = {}
        self._default_claimed: bool = False

        # The databases behind the persistent banks, which every
        # conversation shares and :meth:`close` closes.
        from ..memory.buffered import BankConnections

        self._bank_connections = BankConnections()
        # And the database behind a persistent artifact catalog.
        self._catalog_connections = BankConnections("artifact catalog")
        self._reported_records_without_owner = False

        # Conversation-independent templates (same for every conversation).
        self._bank_configs: dict[str, dict[str, Any]] = dict(wizard_fsm.settings.get("banks", {}))
        self._artifact_config: dict[str, Any] | None = None
        self._catalog_config: dict[str, Any] | None = None
        self._seed_config: dict[str, Any] | None = None

        # Build the construction-time (default-key) slot. When an artifact is
        # configured, its sections ARE the banks — ``self._banks`` references
        # the same MemoryBank instances.
        artifact_config = wizard_fsm.settings.get("artifact")
        if artifact_config:
            self._setup_artifact_static(artifact_config)
        self._check_bank_settings()
        persistent = self._has_persistent_banks()
        if artifact_config:
            self._build_artifact_instance()
            if not persistent:
                self._fill_seed(self._read_seed())
        else:
            self._restore_banks({})
        # Nothing can be awaited here, so the records of a persistent bank
        # are first read by the turn that opens a slot of its own.
        self._current_slot().initialized = not persistent

        # Subflow manager — owns active subflow FSM and push/pop lifecycle.
        # Created with a placeholder evaluate_condition; patched below
        # after WizardResponder is constructed (circular dependency:
        # SubflowManager needs evaluate_condition from WizardResponder,
        # WizardResponder needs SubflowManager as a shared reference).
        self._subflows = SubflowManager(
            fsm=wizard_fsm,
            evaluate_condition=lambda _c, _d: False,
        )

        # Response generation module — handles all response paths,
        # auto-advance, condition evaluation, strategy delegation
        # (extracted to WizardResponder).
        self._response = WizardResponder(
            renderer=self._renderer,
            fsm=self._fsm,
            subflows=self._subflows,
            context_template=context_template,
            auto_advance_filled_stages=auto_advance_filled_stages,
            default_tool_reasoning=default_tool_reasoning,
            default_max_iterations=default_max_iterations,
            default_store_trace=default_store_trace,
            default_verbose=default_verbose,
            strict_validation=self._strict_validation,
            field_derivations=self._field_derivations,
            clarification_groups=clarification_groups or [],
            clarification_exclude_derivable=clarification_exclude_derivable,
            clarification_template=clarification_template,
            prompt_resolver=prompt_resolver,
            build_wizard_metadata=self._build_wizard_metadata,
            execute_fsm_step=self._execute_fsm_step,
            make_bank_accessor=self._make_bank_accessor,
            get_artifact=lambda: self._artifact,
            get_catalog=lambda: self._catalog,
            get_artifact_registry=lambda: self._artifact_registry,
            get_review_executor=lambda: self._review_executor,
            get_context_builder=lambda: self._context_builder,
            get_banks=lambda: self._banks,
            # Bound method inherited from StructuredConfigConsumer.
            # Returns ``self.components`` minus ``INTERNAL_COMPONENTS`` —
            # i.e. ``{"wizard_fsm"}`` is filtered out so per-stage
            # sub-strategies built by ``_resolve_stage_strategy`` never
            # receive the outer wizard's FSM handle.
            get_forwardable_components=self.forwardable_components,
        )

        # Inject the real condition evaluator now that the responder
        # is constructed (resolves the circular dependency).
        self._subflows.set_evaluate_condition(self._response.evaluate_condition)

        # Same dependency, same resolution: the pop is the only moment an
        # is_end subflow stage can render, and the renderer lives on the
        # responder.
        self._subflows.set_render_departing_stage(self._response.render_departing_stage)

        # Build navigation keyword config from wizard-level settings.
        # Guarded here rather than inside NavigationConfig because
        # StructuredConfig.from_dict calls dict(config) before any of that
        # class's own normalisation runs -- so a scalar `navigation:` failed
        # with a ValueError about dictionary update sequences, raised from
        # common, naming neither the wizard nor the field.
        nav_settings = wizard_fsm.settings.get("navigation", {})
        if nav_settings and not isinstance(nav_settings, dict):
            logger.warning(
                "settings.navigation is %s; a mapping is required, using the "
                "default navigation keywords",
                type(nav_settings).__name__,
            )
            nav_settings = {}
        self._navigation_config: NavigationConfig = NavigationConfig.from_dict(nav_settings or {})

        # Navigation module — handles back/skip/restart, amendments,
        # and conversation tree branching (extracted to WizardNavigator).
        self._navigator = WizardNavigator(
            fsm=self._fsm,
            subflows=self._subflows,
            hooks=self._hooks,
            navigation_config=self._navigation_config,
            consistent_lifecycle=self._consistent_navigation_lifecycle,
            allow_amendments=self._allow_amendments,
            section_to_stage_mapping=self._section_to_stage_mapping,
            extractor=self._extractor,
            get_banks=lambda: self._banks,
            get_artifact=lambda: self._artifact,
            get_catalog=lambda: self._catalog,
            renew_artifact=self._renew_artifact,
            execute_fsm_step=self._execute_fsm_step,
            run_post_transition_lifecycle=self._run_post_transition_lifecycle,
            generate_stage_response=self._generate_stage_response_for_nav,
            prepend_messages_to_response=WizardResponder.prepend_messages_to_response,
        )

        # The factory for stepping this FSM directly. A turn's steps are
        # given one of their own by _execute_fsm_step.
        self._wizard_fsm = wizard_fsm
        self._wizard_fsm.set_transform_context_factory(self._build_transform_context)

    # -----------------------------------------------------------------
    # Per-conversation bank-state resolution
    # -----------------------------------------------------------------

    @property
    def _served(self) -> _Serving:
        """Whose banks this wizard is using in the current task."""
        return (_serving_by_wizard.get() or {}).get(weakref.ref(self), _Serving())

    @_served.setter
    def _served(self, value: _Serving) -> None:
        others = {
            wizard: serving
            for wizard, serving in (_serving_by_wizard.get() or {}).items()
            if wizard() is not None
        }
        _serving_by_wizard.set({**others, weakref.ref(self): value})

    @contextlib.contextmanager
    def _serving(self, banks_of: _ConvKey | _ConvBankState) -> Iterator[None]:
        """Use the given banks for the length of one entry point.

        Every entry point that reaches banks runs inside this. A turn can
        reach another one before it finishes -- a hook that advances a
        wizard, a tool that chats with a bot -- and in the same task, so the
        inner one gives the outer its banks back as it leaves.

        An outermost conversational entry point leaves its conversation in
        place, so :attr:`banks` read after a turn is that conversation's.
        """
        outer = self._served
        self._served = _Serving(banks_of, running=True)
        try:
            yield
        finally:
            if outer.running or isinstance(banks_of, _ConvBankState):
                self._served = outer
            else:
                self._served = _Serving(banks_of)

    def _current_slot(self) -> _ConvBankState:
        """Return the bank-state slot in use, creating it.

        A conversation's is found by its key (:data:`_DEFAULT_CONV_KEY`
        outside a turn), and a fresh key gets an empty, uninitialized slot.
        The getter/setter properties below read and write through this, so
        every ``self._banks`` / ``self._artifact`` / ``self._catalog`` access
        site resolves to whatever :meth:`_serving` put in use.
        """
        banks_of = self._served.banks_of
        if isinstance(banks_of, _ConvBankState):
            return banks_of
        return self._conv_state.setdefault(banks_of, _ConvBankState())

    @property
    def _banks(self) -> dict[str, Any]:
        """The active conversation's live memory banks (mutable dict)."""
        return self._current_slot().banks

    @_banks.setter
    def _banks(self, value: dict[str, Any]) -> None:
        self._current_slot().banks = value

    @property
    def _artifact(self) -> Any:
        """The active conversation's ArtifactBank (or ``None``)."""
        return self._current_slot().artifact

    @_artifact.setter
    def _artifact(self, value: Any) -> None:
        self._current_slot().artifact = value

    @property
    def _catalog(self) -> Any:
        """The active conversation's artifact catalog (or ``None``)."""
        return self._current_slot().catalog

    @_catalog.setter
    def _catalog(self, value: Any) -> None:
        self._current_slot().catalog = value

    @property
    def _last_wizard_state(self) -> WizardState | None:
        """The active conversation's last wizard state (for task cleanup)."""
        return self._current_slot().last_wizard_state

    @_last_wizard_state.setter
    def _last_wizard_state(self, value: WizardState | None) -> None:
        self._current_slot().last_wizard_state = value

    async def _open_slot(self, stored: Mapping[str, Any]) -> None:
        """Make the banks of the conversation being served ready for a turn.

        ``stored`` is the wizard's part of the conversation's metadata. Its
        banks and artifact are opened from there, or built from the config
        for a conversation that has not been saved yet.

        The first real conversation *adopts* the pristine construction-time
        (:data:`_DEFAULT_CONV_KEY`) slot — re-keying it to that conversation
        — so the common single-conversation case builds its banks exactly
        once. Every subsequent fresh conversation builds its own banks from
        the config, so it never inherits another conversation's live banks.
        When a bank has a persistent backend the construction slot is closed
        instead of adopted, since what is added there is no conversation's.
        What to adopt is decided before anything is awaited, so two turns
        cannot both take the slot.
        """
        key = self._served.banks_of
        if isinstance(key, _ConvBankState):
            return
        if key != _DEFAULT_CONV_KEY and not self._default_claimed:
            self._default_claimed = True
            default = self._conv_state.pop(_DEFAULT_CONV_KEY, None)
            if default is not None and default.initialized:
                self._conv_state[key] = default
            elif default is not None:
                self._close_conversation_slot(_DEFAULT_CONV_KEY, default)

        slot = self._current_slot()
        if stored.get("fsm_state"):
            # What was changed since the last turn is stored before it is
            # read back, and the last turn's banks closed.
            await self._flush_banks()
            slot.initialized = False
            self._close_banks()
            await self._load_banks(stored.get("banks", {}), stored.get("artifact"))
        elif not slot.initialized and self._artifact_config is not None:
            self._close_conversation_slot(key, slot)
            await self._open_new_artifact()
        elif not slot.initialized:
            self._banks = {}
            self._restore_banks({})
            await self._read_records()
        await self._open_catalog()
        slot.initialized = True

    async def _load_banks(
        self, banks_data: dict[str, Any], artifact_data: dict[str, Any] | None
    ) -> None:
        """Open the slot in use from what was stored of it.

        A wizard is either artifact-based or plain-banks -- never both
        (:meth:`_setup_artifact_static` rejects the combination) -- so one of
        the two is restored: the artifact, whose sections ARE the banks, or
        the standalone banks.

        What an artifact is called and which fields and sections it has come
        from the config, as they do for a new one: the stored values may have
        been written under an earlier version of it.

        So the stored form may have the records of a bank that is persistent
        now. They are added to its database, unless an earlier turn did.
        """
        if self._artifact_config is not None:
            from ..memory.artifact_bank import ArtifactBank

            # Banks alone are from before the config made them an artifact's
            artifact_data = artifact_data or {"sections": banks_data}
            sections, moved = self._without_moved_records(artifact_data.get("sections", {}))
            stored_configs = artifact_data.get("section_configs", {})
            self._artifact = ArtifactBank.from_dict(
                {
                    **artifact_data,
                    "sections": sections,
                    "name": self._artifact_config.get("name", "artifact"),
                    "field_defs": self._artifact_config.get("fields", {}),
                    "section_configs": {**stored_configs, **self._bank_configs},
                },
                db_factory=self._create_bank_db,
                owner=self._bank_owner(),
            )
            self._banks = dict(self._artifact.sections)
            self._note_synced_fields()
        else:
            # Start from an empty dict, so that no closed bank is left
            banks_data, moved = self._without_moved_records(banks_data)
            self._banks = {}
            self._restore_banks(banks_data)

        await self._read_records()
        for name, records in moved.items():
            await self._banks[name].restore(records)
        await self._flush_banks()

    def _without_moved_records(
        self, banks_data: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
        """Stored banks, and apart from them the records of those now persistent."""
        moved = {
            name: stored["records"]
            for name, stored in banks_data.items()
            if stored.get("records") and self._is_persistent(self._bank_configs.get(name, {}))
        }
        return {
            name: {**stored, "records": []} if name in moved else stored
            for name, stored in banks_data.items()
        }, moved

    async def _read_records(self) -> None:
        """Read the records of the banks in use from their persistent backends."""
        for bank in self._banks.values():
            await bank.refresh()
        if not self._reported_records_without_owner:
            self._reported_records_without_owner = True
            try:
                await self._report_records_without_owner()
            except BaseException:
                self._reported_records_without_owner = False
                raise

    async def _flush_banks(self) -> None:
        """Store what has been changed in the banks in use.

        A bank is written synchronously by whatever holds it, a transform or
        a consumer's tool, so each part of a turn that may have run one ends
        with this, before anything says that it succeeded.
        """
        from ..memory.bank import flush_banks

        await flush_banks(self._banks.values())

    @contextlib.asynccontextmanager
    async def _state_banks(self, state: WizardState) -> AsyncIterator[None]:
        """Open the banks *state* carries, and give it them back as it leaves.

        A call that fails, or is cancelled, still writes them back: ``state``
        is stepped in place, so its banks have to match where it got to.

        A record in a persistent backend is found by its owner, so the state
        is given an ID to own its records by, the first time it needs one.
        """
        if state.bank_owner is None and self._has_persistent_banks():
            state.bank_owner = uuid.uuid4().hex
        slot = _ConvBankState(initialized=True, owner=_state_owner(state.bank_owner))
        with self._serving(slot):
            try:
                if self._artifact_config is None:
                    await self._load_banks(state.banks, None)
                elif state.artifact is None:
                    await self._open_new_artifact()
                else:
                    # The caller may have had the state back from a client,
                    # so where a section is stored comes from the config.
                    await self._load_banks(
                        {}, {**state.artifact, "section_configs": self._bank_configs}
                    )
                await self._open_catalog()
                try:
                    yield
                finally:
                    try:
                        self._sync_artifact(state)
                        await self._flush_banks()
                    finally:
                        # Copies, because a stored form shares its nested
                        # values with the state's data, and an artifact's
                        # definitions with the wizard's own config.
                        if self._artifact is not None:
                            state.artifact = copy_structure(self._artifact.to_dict())
                        else:
                            state.banks = copy_structure(
                                {name: bank.to_dict() for name, bank in self._banks.items()}
                            )
            finally:
                self._close_conversation_slot(_DEFAULT_CONV_KEY, slot)

    def _build_transform_context(self, func_context: Any) -> Any:
        """Fallback transform context factory.

        ``_execute_fsm_step`` gives each of a turn's steps a factory of its
        own.  This one serves the FSM's ``step`` / ``step_async`` called
        directly, outside any turn.

        Args:
            func_context: The :class:`FunctionContext` built by the FSM.

        Returns:
            ``TransformContext`` with wizard services and FSM context.
        """
        from ..artifacts.transforms import TransformContext

        return TransformContext(
            fsm_context=func_context,
            turn=None,
            artifact_registry=self._artifact_registry,
            rubric_executor=self._review_executor,
            config={},
            banks=self._banks,
        )

    async def _generate_stage_response_for_nav(
        self,
        manager: Any,
        llm: Any,
        stage: dict[str, Any],
        state: WizardState,
        tools: list[Any] | None,
    ) -> Any:
        """Wrapper for navigator callback — unwraps StageResponseResult.

        Uses the default ``track_render=True`` because all navigation
        paths (back, skip, restart, amendment) should record renders.

        Note: prior to the render-count consolidation (dk-42),
        ``handle_amendment`` did not increment render_count while
        back/skip/restart did.  This was an inconsistency — amendment
        re-opens a stage and renders its response, so it should track
        the render like the other navigation paths.
        """
        result = await self._response.generate_stage_response(
            manager,
            llm,
            stage,
            state,
            tools,
        )
        return result.response

    # -----------------------------------------------------------------
    # MemoryBank management
    # -----------------------------------------------------------------

    def _create_bank_db(self, bank_name: str, cfg: dict[str, Any]) -> tuple[SyncDatabase, str]:
        """Create database backend and storage mode for a memory bank.

        Args:
            bank_name: Bank identifier (used as default table name).
            cfg: Per-bank configuration dict from wizard settings.

        Returns:
            Tuple of ``(database, storage_mode)``. A persistent backend's is
            held in memory, and read and written by :meth:`_read_records` and
            :meth:`_flush_banks`.
        """
        # Asked as one question rather than compared against a second
        # spelling of the default. The absence is deliberately *not*
        # reported here: a bank config naming no backend is asking for
        # conversation-scoped storage, which is this method's documented
        # default and the recommended answer -- not the "a config arrived
        # empty" case the factory's WARNING exists for. Nothing is built
        # through a factory on this branch, so there is no provenance to
        # report either.
        if not self._is_persistent(cfg):
            from dataknobs_data.backends.memory import SyncMemoryDatabase

            return SyncMemoryDatabase(), "inline"
        from ..memory.buffered import BufferedDatabase

        return BufferedDatabase(
            functools.partial(
                self._bank_connections.get,
                bank_name,
                functools.partial(self._persistent_bank_db, bank_name, cfg),
            )
        ), "external"

    @staticmethod
    def _persistent_bank_db(bank_name: str, cfg: dict[str, Any]) -> AsyncDatabase:
        """The database of a bank with a persistent backend, not yet connected."""
        from dataknobs_data import async_database_factory
        from dataknobs_data.backends import async_backends

        backend_config = dict(cfg.get("backend_config", {}))
        backend_name = cfg["backend"]
        backend_config["backend"] = backend_name
        # The bank name doubles as the table name on backends that have a
        # table -- and only on those. This used to be set unconditionally,
        # which was harmless only because the file, memory and S3 configs
        # dropped the key; they now reject it. Asking the backend's own
        # config what it accepts is the question that was being assumed.
        backend_class = async_backends.get_factory(backend_name)
        config_cls = getattr(backend_class, "CONFIG_CLS", None)
        if config_cls is not None and config_cls.accepts("table"):
            backend_config.setdefault("table", bank_name)
        db: AsyncDatabase = async_database_factory.create(**backend_config)
        return db

    @staticmethod
    def _is_persistent(cfg: Mapping[str, Any]) -> bool:
        """Whether a bank configured so keeps its records in a backend that outlives it."""
        from dataknobs_data import is_default_backend
        from dataknobs_data.backends import async_backends

        return not is_default_backend(cfg, async_backends)

    def _has_persistent_banks(self) -> bool:
        return any(self._is_persistent(cfg) for cfg in self._bank_configs.values())

    def _check_bank_settings(self) -> None:
        """Refuse a bank whose settings cannot be honoured.

        Raises:
            ConfigurationError: If its ``scope`` or duplicate strategy is not
                one a bank has, or a bank kept in memory is to be shared: each
                conversation has a memory of its own, so nothing would be.
            Exception: Whatever its persistent backend raises for a
                ``backend_config`` it cannot use. The database itself is
                first connected to by a turn.
        """
        from dataknobs_common.exceptions import ConfigurationError, _written_by_dataknobs

        from ..memory.bank import (
            BANK_SCOPES,
            PRIVATE_SCOPE,
            SHARED_SCOPE,
            duplicate_settings_problem,
        )

        for name, cfg in self._bank_configs.items():
            scope = cfg.get("scope", PRIVATE_SCOPE)
            duplicates = duplicate_settings_problem(cfg)
            setting = "scope"
            if scope not in BANK_SCOPES:
                problem = f"unknown scope {scope!r}; expected one of: {', '.join(BANK_SCOPES)}"
            elif scope == SHARED_SCOPE and not self._is_persistent(cfg):
                problem = "'scope: shared' needs a persistent 'backend'"
            elif duplicates:
                setting, problem = "duplicate_strategy", duplicates
            else:
                if self._is_persistent(cfg):
                    self._persistent_bank_db(name, cfg)
                continue
            raise _written_by_dataknobs(
                ConfigurationError(f"Memory bank {name!r}: {problem}", context={"setting": setting})
            )

    async def _persistent_banks_of(self, owner: str) -> AsyncIterator[tuple[str, AsyncMemoryBank]]:
        """Each bank with a persistent backend, by name, on the database itself."""
        from ..memory.bank import PRIVATE_SCOPE, AsyncMemoryBank

        for name, cfg in self._bank_configs.items():
            if self._is_persistent(cfg):
                db = await self._bank_connections.get(
                    name, functools.partial(self._persistent_bank_db, name, cfg)
                )
                scope = cfg.get("scope", PRIVATE_SCOPE)
                yield name, AsyncMemoryBank(name, {}, db, owner=owner, scope=scope)

    async def _report_records_without_owner(self) -> None:
        """Say which private banks hold records nobody can be shown."""
        async for name, bank in self._persistent_banks_of(self._bank_owner()):
            hidden = await bank.count_without_owner()
            if hidden:
                logger.warning(
                    "Memory bank '%s' does not read %d stored record(s) that have no owner; "
                    "they were stored before records had one. Set 'scope: shared' on the bank "
                    "to read them, along with every conversation's.",
                    name,
                    hidden,
                )

    def _bank_owner(self) -> str:
        """Whose records the banks in use add to a persistent backend.

        The two kinds are spelled apart, so that an ``advance()`` state,
        which a client may have had, cannot name a conversation. Callers with
        no conversation ID share one owner, as they share one slot.
        """
        banks_of = self._served.banks_of
        if isinstance(banks_of, _ConvBankState):
            return banks_of.owner or ""
        return _conversation_owner("" if isinstance(banks_of, _DefaultConvKey) else banks_of)

    def _restore_banks(self, banks_data: dict[str, Any]) -> None:
        """Open the configured banks, as ``banks_data`` stored them or new.

        A configured bank absent from ``banks_data`` is new: all of them in a
        conversation's first turn, and later one added to the wizard config
        after the conversation was last saved. The records of one with a
        persistent backend are still to be read (:meth:`_read_records`).
        """
        from ..memory.bank import open_bank

        owner = self._bank_owner()
        for name in {**banks_data, **self._bank_configs}:
            self._banks[name] = open_bank(
                name,
                self._bank_configs.get(name, {}),
                self._create_bank_db,
                stored=banks_data.get(name),
                owner=owner,
            )
        if self._banks:
            logger.debug(
                "Opened %d memory banks, %d of them stored", len(self._banks), len(banks_data)
            )

    def _close_banks(self, banks: dict[str, Any] | None = None) -> None:
        """Close a set of memory banks, error-isolated per bank.

        One with a persistent backend is on a connection that other
        conversations are using, which closing the bank leaves open.

        Shared by the restore path, which closes the *active* conversation's
        prior-turn banks before rebuilding them (``banks=None`` →
        ``self._banks``), and by :meth:`close` and
        :meth:`on_conversation_evicted`, which pass an explicit
        conversation's ``banks`` dict so teardown works even after that
        conversation's slot has been popped from ``self._conv_state``.

        Does not clear the banks dict — the caller either replaces it wholesale
        (restore) or is discarding the whole slot (teardown).
        """
        target = self._banks if banks is None else banks
        for name, bank in target.items():
            try:
                bank.close()
            except Exception:
                logger.exception("Error closing memory bank '%s'", name)

    def _make_bank_accessor(self) -> Any:
        """Return a callable ``bank(name) -> MemoryBank | EmptyBankProxy``."""
        from ..memory.bank import EmptyBankProxy

        banks = self._banks

        def _bank(name: str) -> Any:
            return banks.get(name, EmptyBankProxy(name))

        return _bank

    def _setup_artifact_static(self, artifact_config: dict[str, Any]) -> None:
        """Capture conversation-independent artifact templates (runs once).

        When an artifact is configured, its sections replace the banks —
        ``self._bank_configs`` is populated from the artifact's sections.
        The catalog and seed sub-configs are captured for the per-conversation
        instance build. Does NOT create any live instance; that is
        :meth:`_build_artifact_instance` (which runs once per conversation).

        Args:
            artifact_config: Artifact configuration dict.

        Raises:
            ConfigurationError: If both ``banks`` and ``artifact`` are
                configured.
        """
        from dataknobs_common.exceptions import ConfigurationError, _written_by_dataknobs

        if self._bank_configs:
            raise _written_by_dataknobs(
                ConfigurationError(
                    "Cannot configure both 'banks' and 'artifact'. "
                    "Use artifact.sections instead of banks.",
                    context={"setting": "artifact"},
                )
            )
        self._artifact_config = artifact_config
        self._bank_configs = dict(artifact_config.get("sections", {}))
        self._catalog_config = artifact_config.get("catalog")
        self._seed_config = artifact_config.get("seed")

    def _build_artifact_instance(self) -> None:
        """Build the active conversation's ArtifactBank and banks, all empty.

        Writes into the active conversation's slot (via the ``self._artifact``
        / ``self._banks`` / ``self._catalog`` setters). Requires
        :meth:`_setup_artifact_static` to have captured the templates.
        """
        from ..memory.artifact_bank import ArtifactBank

        assert self._artifact_config is not None
        self._artifact = ArtifactBank.from_config(
            self._artifact_config, db_factory=self._create_bank_db, owner=self._bank_owner()
        )
        self._banks = dict(self._artifact.sections)
        self._note_synced_fields()

    async def _open_new_artifact(self) -> None:
        """Build the artifact of a conversation that has none yet, and seed it."""
        self._build_artifact_instance()
        await self._read_records()
        await self._seed_artifact()

    async def _reopen_artifact(self, field_values: dict[str, Any], *, finalized: bool) -> None:
        """Open the artifact in use again, with its sections' records and these fields.

        As a turn opens it from what was stored, so what the last one hung on
        its banks is gone.
        """
        stored = {**self._artifact.to_dict(), "field_values": field_values, "finalized": finalized}
        self._close_banks()
        await self._load_banks({}, stored)

    async def _renew_artifact(self) -> None:
        """Make the artifact in use, if any, what a new conversation's is.

        Its sections are to have been emptied, which is stored first. They
        are seeded again, except one that still reads records, as a shared
        one may.
        """
        await self._flush_banks()
        if not self._artifact:
            return
        await self._reopen_artifact({}, finalized=False)
        await self._seed_artifact()

    async def _open_catalog(self) -> None:
        """Open the catalog that stores and loads artifacts, if one is configured.

        A catalog with a persistent backend has one database, shared by every
        conversation and closed by :meth:`close`. One kept in memory is the
        conversation's own, and holds nothing that needs closing.
        """
        slot = self._current_slot()
        if not self._catalog_config or slot.catalog is not None:
            return
        from ..memory.catalog import ArtifactBankCatalog

        config = {**self._catalog_config, "artifact_config": self._artifact_config}
        create = functools.partial(ArtifactBankCatalog.create_database, config)
        if self._is_persistent(ArtifactBankCatalog.backend_settings(config)):
            db = await self._catalog_connections.get("catalog", create)
        else:
            db = await asyncio.to_thread(create)
            await db.connect()
        # Unless another of the conversation's turns opened it meanwhile;
        # a memory database left over then holds nothing that needs closing
        slot.catalog = slot.catalog or ArtifactBankCatalog(
            db,
            artifact_config=self._artifact_config,
            entry_name_field=config.get("entry_name_field"),
        )

    async def _seed_artifact(self) -> None:
        """Populate the artifact from the seed file, if one is configured, and store it."""
        from ..memory.bank import refresh_if_shared

        data = await asyncio.to_thread(self._read_seed)
        if data is None:
            return
        # One at a time: a section that another conversation is seeding looks
        # empty until that is stored
        async with self._bank_connections.seeding():
            for bank in self._banks.values():
                if not bank.count():
                    await refresh_if_shared(bank)
            self._fill_seed(data)
            await self._flush_banks()

    def _read_seed(self) -> dict[str, Any] | None:
        """The compiled artifact in the seed file, if one is configured and readable.

        Loads a JSON or JSONL file.  Format is auto-detected from the
        file extension unless explicitly specified.

        For JSONL books, ``select`` matches against ``_artifact_name``
        first, then against any top-level string field value (e.g. a
        recipe name).  Without ``select``, the first entry is used.

        Failures are logged as warnings and do not prevent the wizard
        from starting with an empty artifact.

        The ``seed`` configuration has ``source`` (file path), optional
        ``format`` (``"json"`` or ``"jsonl"``), and optional ``select``
        (name to match in JSONL book).
        """
        import json
        from pathlib import Path

        seed_config = self._seed_config
        if not seed_config:
            return None
        source = seed_config.get("source")
        if not source:
            logger.warning("Seed config missing 'source', skipping seed")
            return None

        source_path = Path(source)
        if not source_path.exists():
            logger.warning(
                "Seed file not found: %s, proceeding with empty artifact",
                source_path,
            )
            return None

        # Determine format: explicit config or auto-detect from extension
        fmt = seed_config.get("format")
        if not fmt:
            fmt = "jsonl" if source_path.suffix.lower() == ".jsonl" else "json"

        try:
            if fmt == "jsonl":
                data = self._load_jsonl_entry(
                    source_path,
                    seed_config.get("select"),
                )
            else:
                text = source_path.read_text(encoding="utf-8")
                data = json.loads(text)
                if not isinstance(data, dict):
                    logger.warning(
                        "Seed file %s does not contain a JSON object",
                        source_path,
                    )
                    return None

            # Full-state format (from to_dict()) has nested structure;
            # convert to compiled format for populate_from_compiled().
            if "name" in data and "sections" in data and "_artifact_name" not in data:
                from ..memory.artifact_bank import ArtifactBank

                temp = ArtifactBank.from_dict(data)
                data = temp.compile()

            return data
        except Exception:
            self._report_seed_failure()
            return None

    def _fill_seed(self, data: dict[str, Any] | None) -> None:
        """Populate the artifact in use from what :meth:`_read_seed` returned.

        A section that already reads records, from a persistent backend,
        gets none.
        """
        if data is None:
            return
        try:
            filled = {name for name, bank in self._artifact.sections.items() if bank.count()}
            self._artifact.populate_from_compiled(
                {key: value for key, value in data.items() if key not in filled},
                source_stage="seed",
                shared_owner=_SEED_OWNER,
            )
            logger.info("Seeded artifact '%s'", self._artifact.name)
        except Exception:
            self._report_seed_failure()
        self._note_synced_fields()

    def _report_seed_failure(self) -> None:
        """Log the failure being handled, which leaves the wizard to start without a seed."""
        logger.warning(
            "Failed to seed artifact from %s, proceeding with empty artifact",
            (self._seed_config or {}).get("source"),
            exc_info=True,
        )

    @staticmethod
    def _load_jsonl_entry(
        path: Path,
        select: str | None,
    ) -> dict[str, Any]:
        """Read a single entry from a JSONL book file.

        Args:
            path: JSONL file path.
            select: Optional name to match.  Checked against
                ``_artifact_name`` first, then any top-level string
                field value.  If ``None``, the first entry is returned.

        Returns:
            Parsed JSON dict for the matched entry.

        Raises:
            ValueError: If no entries or no match found.
        """
        import json

        entries: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    obj = json.loads(stripped)
                    if isinstance(obj, dict):
                        entries.append(obj)

        if not entries:
            raise ValueError(f"No entries in JSONL book: {path}")

        if select is None:
            return entries[0]

        # Match on _artifact_name first
        for entry in entries:
            if entry.get("_artifact_name") == select:
                return entry

        # Match on any top-level string field value
        for entry in entries:
            for key, value in entry.items():
                if not key.startswith("_") and isinstance(value, str) and value == select:
                    return entry

        available = [entry.get("_artifact_name", "<unnamed>") for entry in entries]
        raise ValueError(
            f"No entry matching '{select}' in {path}. Available artifact names: {available}"
        )

    def _sync_artifact_fields(self, state: WizardState) -> None:
        """Sync wizard state data into artifact fields.

        Called before state serialization so that artifact fields
        auto-populate from matching wizard ``state.data`` keys.

        Args:
            state: Current wizard state.
        """
        if not self._artifact or self._artifact.is_finalized:
            return
        for field_name in self._artifact.field_defs:
            value = state.data.get(field_name)
            if value is not None and value != self._artifact.field(field_name):
                self._artifact.set_field(field_name, value)

    def _reverse_sync_artifact_to_state(self, state: WizardState) -> None:
        """Sync artifact field values back into wizard state data.

        Called before the forward sync (``_sync_artifact_fields``) so that
        changes made to the artifact itself (e.g. ``LoadFromCatalogTool``
        replacing all fields) are reflected in ``state.data``. Clearing a field
        is one of them.

        Only those changes are. A field the artifact has not changed since
        the two last agreed is left to the forward sync, or the artifact
        would put back the value a user has just corrected. Its value still
        fills a key the data does not have, which is how a seeded field
        arrives; and a finalized artifact, which takes no more changes, is
        the authority for every field.

        Args:
            state: Current wizard state.
        """
        if not self._artifact:
            return
        synced = self._current_slot().synced_fields
        for field_name in self._artifact.field_defs:
            artifact_value = self._artifact.field(field_name)
            if artifact_value != synced.get(field_name) or (
                artifact_value is not None
                and (self._artifact.is_finalized or state.data.get(field_name) is None)
            ):
                state.data[field_name] = artifact_value

    def _note_synced_fields(self) -> None:
        """Record the artifact's field values as ones the wizard's data has."""
        self._current_slot().synced_fields = copy_structure(self._artifact.fields)

    def _sync_artifact(self, state: WizardState) -> None:
        """Make the artifact's fields and the wizard's data agree, before a save."""
        if not self._artifact:
            return
        self._reverse_sync_artifact_to_state(state)
        self._sync_artifact_fields(state)
        self._note_synced_fields()

    # -----------------------------------------------------------------
    # Collection mode helpers
    # -----------------------------------------------------------------

    async def _handle_collection_mode(
        self,
        user_message: str,
        extracted_data: dict[str, Any],
        stage: dict[str, Any],
        state: WizardState,
        manager: Any,
        llm: Any,
        tools: Any,
    ) -> Any | None:
        """Handle a collection-mode stage after extraction.

        If the user signalled "done", sets ``_collection_done`` in state
        data and returns ``None`` to let normal transition evaluation
        proceed.  Otherwise, adds extracted data to the target bank,
        clears schema fields for the next record, renders the stage
        response, saves state, and returns the response.

        Returns:
            A response object if the stage should loop, or ``None``
            if the collection is done and transition evaluation should
            continue.
        """
        col_config = stage.get("collection_config", {})
        bank_name = col_config.get("bank_name", "")
        done_keywords = col_config.get("done_keywords", [])

        # Check for done signal
        if WizardExtractor.is_done_signal(user_message, done_keywords):
            state.data["_collection_done"] = True
            logger.debug(
                "Collection done signal at stage '%s'",
                stage.get("name"),
            )
            return None  # Fall through to transition evaluation

        # Add extracted data to the bank
        from ..memory.bank import flush_banks, refresh_if_shared

        bank_accessor = self._make_bank_accessor()
        bank = bank_accessor(bank_name)

        # Filter to only schema-defined fields
        schema_props = StageSchema.from_stage(stage).property_names
        record_data = {
            k: v for k, v in extracted_data.items() if k in schema_props and v is not None
        }

        if record_data:
            try:
                # Stamp the current conversation node so this record is
                # revertable by node-based undo. Without provenance the record
                # defaults to the root anchor ("") — an ancestor of every
                # checkpoint — so a later-turn undo would never revert it.
                source_node_id = manager.state.current_node_id if manager.state else ""
                await refresh_if_shared(bank)
                bank.add(
                    record_data,
                    source_stage=stage.get("name", ""),
                    source_node_id=source_node_id,
                )
                await flush_banks([bank])
                logger.debug(
                    "Added record to bank '%s' (count=%d)",
                    bank_name,
                    bank.count(),
                )
            except ValueError as e:
                logger.warning(
                    "Failed to add record to bank '%s': %s",
                    bank_name,
                    e,
                )

        # Clear schema fields from state.data so the next extraction
        # starts fresh (don't keep the previous record's values).
        for field_name in schema_props:
            state.data.pop(field_name, None)

        # Branch the conversation tree so this iteration becomes a sibling
        # of the previous collection response, not a child.  Without this,
        # each loop iteration deepens the tree (0 → 0.0 → 0.0.0 …) instead
        # of branching (0, 0.1, 0.2 …).
        await self._navigator.branch_for_revisited_stage(
            manager,
            stage.get("name", ""),
        )

        # Render the stage response
        stage_result = await self._response.generate_stage_response(
            manager,
            llm,
            stage,
            state,
            tools,
        )
        await self._save_wizard_state(manager, state)
        return stage_result.response

    def providers(self) -> dict[str, Any]:
        """Return the extraction provider if an extractor is configured.

        Duck-typed extractors (e.g. ``ConfigurableExtractor``) that lack
        a ``.provider`` attribute are skipped — they don't wrap an LLM
        provider that needs lifecycle management.
        """
        from dataknobs_bots.bot.base import PROVIDER_ROLE_EXTRACTION

        if self._extractor is not None and hasattr(self._extractor, "provider"):
            return {PROVIDER_ROLE_EXTRACTION: self._extractor.provider}
        return {}

    @property
    def extractor(self) -> Any | None:
        """The current extractor instance, or None if not configured."""
        return self._extractor

    @property
    def banks(self) -> Mapping[str, Any]:
        """Read-only view of the memory banks in use, keyed by name.

        During a turn, and after it in the same task, they are that
        conversation's. During :meth:`advance` they are the ones its state
        carries; afterwards read ``state.banks`` (or ``state.artifact``),
        since the call has closed them.

        Returns a ``MappingProxyType`` over the internal bank dict so
        callers can iterate, look up, and inspect banks without being
        able to mutate the collection. Bank instances themselves are
        returned by reference — caller code (and tests) interacts with
        the same ``MemoryBank`` objects the wizard uses.

        One with a persistent backend holds its records in memory, as the
        turn read them. What is changed in it is stored by the turn; outside
        a turn, ``await bank.flush()`` stores it at once, and otherwise the
        conversation's next turn or :meth:`close` does. Before its first turn
        a conversation's banks have not been read: ``await bank.refresh()``.
        """
        return MappingProxyType(self._banks)

    def set_extractor(self, extractor: Any) -> None:
        """Replace the extractor instance.

        Use this to inject a ``ConfigurableExtractor`` or any other
        duck-typed extractor that implements ``async extract(text,
        schema, context, model)``.  Unlike ``set_provider()`` (which
        swaps the LLM provider *inside* an existing ``SchemaExtractor``),
        this replaces the extractor object entirely.

        Also updates the navigator's and extraction pipeline's extractor
        references so amendment detection and data extraction see the new
        extractor without requiring a separate sync step.

        Args:
            extractor: New extractor instance.
        """
        self._extractor = extractor
        self._navigator._extractor = extractor
        self._extraction._extractor = extractor

    def set_hooks(self, hooks: WizardHooks | None) -> None:
        """Replace the hooks instance.

        Also updates the navigator's hooks reference so lifecycle
        events fire correctly through the new hooks.

        Args:
            hooks: New hooks instance, or None to disable hooks.
        """
        self._hooks = hooks
        self._navigator._hooks = hooks

    def set_provider(self, role: str, provider: Any) -> bool:
        """Replace the extraction provider if the role matches."""
        from dataknobs_bots.bot.base import PROVIDER_ROLE_EXTRACTION

        if role == PROVIDER_ROLE_EXTRACTION and self._extractor is not None:
            self._extractor.provider = provider
            self._extractor._owns_provider = False
            return True
        return False

    def restore_from_checkpoint(
        self,
        manager: ReasoningManagerProtocol,
        node_metadata: Mapping[str, Any],
    ) -> None:
        """Restore wizard FSM state from a checkpoint node's metadata.

        Reads ``wizard_fsm_state`` from ``node_metadata`` and writes it
        to ``manager.metadata['wizard']`` so the next ``generate()`` call
        picks it up via ``_get_wizard_state``. Also refreshes the flat
        top-level keys that ``normalize_wizard_state`` reads with higher
        priority than nested ``fsm_state``, so stale pre-undo values don't
        shadow the restored snapshot.

        Which keys those are is not decided here: it is whatever
        :meth:`_build_wizard_metadata` produces, the same method the
        metadata builder uses. Naming them in a list here is what let the
        derived ones — the stage position, the roadmap, the navigation
        flags — go on describing the stage that was just undone.

        Silent no-op when the node has no ``wizard_fsm_state`` (e.g.
        checkpoints predating wizard activation).

        Writes only to ``manager.metadata`` (the next ``generate()`` /
        ``_get_wizard_state`` reads it back and sets the active-conversation
        key then), so this method touches no per-conversation bank state and
        needs no active-conversation key of its own. :meth:`undo_to_checkpoint`
        — the other half of the bot's undo/rewind flow — sets the key
        independently from ``manager``, so bank reverting does not depend on
        this method having run first (the flow skips restore on the
        empty-anchor / missing-node early-return paths).
        """
        fsm_state = node_metadata.get("wizard_fsm_state")
        if not fsm_state:
            return

        # Everything the stage decides moves with the stage. Writing the
        # stored keys and stopping there left `stage_index`, the roadmap and
        # the rest describing the stage just undone, and since the flat keys
        # are read ahead of nested `fsm_state` those stale values won
        # uncontested. `_build_wizard_metadata` is the same method the
        # metadata builder uses, so the two writers cannot drift apart on
        # which fields those are.
        wizard_meta = manager.metadata.get("wizard", {})
        wizard_meta["fsm_state"] = fsm_state
        wizard_meta.update(self._build_wizard_metadata(self._state_for_snapshot(fsm_state)))
        manager.metadata["wizard"] = wizard_meta

    async def undo_to_checkpoint(
        self,
        manager: ReasoningManagerProtocol,
        checkpoint_node_id: str | None,
    ) -> None:
        """Bring *this conversation's* banks and artifact back to the checkpoint.

        Serves the conversation of ``manager`` while it resolves the
        banks, so it reverts the undoing conversation's slot regardless of what
        the task was serving on entry. This is load-bearing: the bot's undo/rewind
        flow reaches this method on paths where :meth:`restore_from_checkpoint`
        did NOT run (the empty-anchor ``checkpoint_node_id is None`` case —
        undoing back through the first turn — and the missing/invalid-node
        early returns), and each request runs in its own task, which serves
        :data:`_DEFAULT_CONV_KEY` until told otherwise. Keying off ``manager`` here
        makes bank reverting self-sufficient rather than dependent on a sibling
        hook having set the key first.

        Each bank is left the records it had when the checkpoint was saved,
        and the artifact its fields and whether it was finalized. A record
        changed or removed since is not put back.

        A checkpoint from before the wizard's first turn leaves what a new
        conversation has: no wizard state, and the artifact's seed.

        The result is written to ``manager.metadata``, which the next turn
        opens the banks from.
        """
        with self._serving(_conversation_key(manager)):
            if self._current_slot().initialized:
                await self._read_records()
            else:
                # The turn being undone failed to open the banks
                await self._open_slot(manager.metadata.get("wizard", {}))
            saved = (
                {}
                if checkpoint_node_id is None
                else _metadata_at_or_above(manager, checkpoint_node_id)
            )
            if saved is not None and not saved:
                for bank in self._banks.values():
                    bank.undo_to_checkpoint(None)
                await self._renew_artifact()
                manager.metadata.pop("wizard", None)
                return

            described = (saved or {}).get(_BANKS_AT_NODE, {})
            for name, bank in self._banks.items():
                # Without a description, the node was saved by a version that
                # did not write one, and the records' own nodes have to do
                kept = described.get("records", {}).get(name, ()) if described else None
                bank.undo_to_checkpoint(checkpoint_node_id, kept=kept)
            await self._flush_banks()
            if not saved:
                return

            self.restore_from_checkpoint(manager, saved)
            if self._artifact:
                fsm_state = saved["wizard_fsm_state"]
                data = fsm_state.get("data", {})
                # Without a description: the message after an artifact is
                # finalized starts an uncompleted wizard again, so one still
                # finalized was finalized since
                finalized = described.get(
                    "finalized",
                    bool(fsm_state.get("completed")) and self._artifact.is_finalized,
                )
                await self._reopen_artifact(
                    copy_structure({name: data.get(name) for name in self._artifact.field_defs}),
                    finalized=finalized,
                )
            self._store_banks(manager.metadata["wizard"])

    def _store_banks(self, wizard_meta: dict[str, Any]) -> None:
        """Put the banks and the artifact in use in a conversation's metadata."""
        if self._banks:
            wizard_meta["banks"] = {name: bank.to_dict() for name, bank in self._banks.items()}
        if self._artifact:
            wizard_meta["artifact"] = self._artifact.to_dict()

    def _describe_banks(self) -> dict[str, Any]:
        """What :meth:`undo_to_checkpoint` needs to bring the banks in use back to now."""
        return {
            "records": {
                name: [record.record_id for record in bank.all() if record.owner == bank.owner]
                for name, bank in self._banks.items()
            },
            "finalized": bool(self._artifact and self._artifact.is_finalized),
        }

    def _close_conversation_slot(self, conversation_id: _ConvKey, state: _ConvBankState) -> None:
        """Close one conversation's memory banks, and let go of its artifact catalog.

        Closes ``state`` directly (not via the ``self._banks``
        property) so it works whether or not the slot is still resident in
        ``self._conv_state`` — :meth:`on_conversation_evicted` pops the slot
        first. Each bank's close is error-isolated per the close-ownership
        convention, so one conversation's failure must not stop the rest.

        The databases behind persistent banks and a persistent catalog serve
        every conversation, and only :meth:`close` closes them. A catalog
        kept in memory has nothing to close.
        """
        self._close_banks(state.banks)
        if state.banks:
            logger.debug(
                "Closed %d memory bank(s) for conversation %s",
                len(state.banks),
                conversation_id,
            )
        state.catalog = None

    def on_conversation_evicted(self, conversation_id: str) -> None:
        """Release a single conversation's banks + catalog on eviction.

        Called by the bot's ``_drop_conversation_cache`` choke point when a
        conversation's in-memory state is reclaimed (LRU eviction or explicit
        clear). Pops that conversation's bank slot and closes its
        catalog — the bank-cache lifetime therefore tracks the bot's
        conversation-manager LRU, with no new eviction policy or unbounded
        growth. A concurrent conversation's banks live under a different key
        and are untouched. No-op when the conversation holds no bank slot.
        """
        key = conversation_id or _DEFAULT_CONV_KEY
        state = self._conv_state.pop(key, None)
        if state is None:
            return
        self._close_conversation_slot(key, state)

    async def on_conversation_deleted(self, conversation_id: str) -> None:
        """Remove a conversation's records from its banks' persistent backends."""
        await self._remove_records_of(_conversation_owner(conversation_id))

    async def discard_state(self, state: WizardState) -> None:
        """Remove an :meth:`advance` state's records from its banks' persistent backends.

        Call it for a state that will not be stepped again: nothing else says
        that its records are no longer wanted. ``state`` itself is unchanged.
        """
        if state.bank_owner is not None:
            await self._remove_records_of(_state_owner(state.bank_owner))

    async def _remove_records_of(self, owner: str) -> None:
        # On the databases, since the owner's banks may not be open
        async for _name, bank in self._persistent_banks_of(owner):
            await bank.clear()

    async def close(self) -> None:
        """Close the reasoning strategy and release resources.

        Cancels any in-flight asyncio tasks stored in ephemeral keys (for
        **every** resident conversation), closes the SchemaExtractor's LLM
        provider if present (releasing HTTP connections), closes the wizard
        FSM **iff this strategy built it** (releasing the daemon event-loop
        thread a synchronously-stepped FSM allocates), and closes every
        resident conversation's memory bank database connections and artifact
        catalog. Should be called when the reasoning strategy is no longer
        needed (typically via DynaBot.close()).

        An FSM handed to the constructor is *caller-owned* and left open —
        see ``_owns_fsm``. Every subsystem's teardown is error-isolated, so
        one failure cannot orphan the resources released after it.

        Banks / artifact / catalog and ``_last_wizard_state`` are scoped per
        conversation, so this tears down all conversations still resident —
        not merely the most recently accessed one (a conversation evicted
        earlier had its banks released by :meth:`on_conversation_evicted`).
        """
        # Cancel asyncio tasks stored in ephemeral wizard state keys, for
        # every resident conversation's last state (not just the last-used).
        cancelled = 0
        for state in self._conv_state.values():
            last_state = state.last_wizard_state
            if not last_state:
                continue
            # A save moves ephemeral keys into ``transient``, so after the
            # first one a task is found there rather than in ``data``.
            for key in self._ephemeral_keys:
                val = last_state.transient.get(key, last_state.data.get(key))
                if isinstance(val, asyncio.Task) and not val.done():
                    val.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await val
                    cancelled += 1
        if cancelled:
            logger.debug("Cancelled %d ephemeral task(s)", cancelled)

        # Close extractor's LLM provider (strategy-level, once). Error-isolated
        # so a failing extractor close cannot orphan the per-conversation banks
        # released below — matching DynaBot.close()'s per-subsystem isolation.
        if self._extractor is not None and hasattr(self._extractor, "close"):
            try:
                await self._extractor.close()
                logger.debug("Closed WizardReasoning extractor")
            except Exception:
                logger.exception("Error closing WizardReasoning extractor")

        # Release the wizard FSM's daemon event-loop thread — but only if
        # this strategy built it (``from_config``). An injected FSM belongs
        # to its caller, who may still be stepping it.
        #
        # ``aclose_if_owned``, not ``close_if_owned``: WizardFSM mirrors
        # AdvancedFSM's sync ``close()`` / async ``aclose()`` pair, and only
        # the latter awaits the resource manager's coroutine cleanup.
        await aclose_if_owned(
            self._fsm,
            self._owns_fsm,
            on_error=lambda exc: logger.exception(
                "Error closing WizardReasoning wizard FSM: %s", exc
            ),
        )

        # Close every resident conversation's banks + catalog. Each slot's
        # teardown is error-isolated (per :meth:`_close_conversation_slot`), so
        # one conversation's failing close does not leak another's dbs.
        from ..memory.bank import flush_banks

        for conv_key, state in list(self._conv_state.items()):
            try:
                await flush_banks(state.banks.values())
            except Exception:
                logger.exception("Error storing the memory banks of conversation %s", conv_key)
            self._close_conversation_slot(conv_key, state)
        self._conv_state.clear()
        await self._bank_connections.close()
        await self._catalog_connections.close()

    @property
    def ephemeral_keys(self) -> frozenset[str]:
        """Keys this wizard never stores.

        The framework's own (``DEFAULT_EPHEMERAL_KEYS``), the wizard's
        ``settings.ephemeral_keys``, and its ``settings.per_turn_keys``.
        They are left out of everything a save persists -- ``fsm_state``
        and the conversation-level ``data`` beside it -- and kept only in
        memory (``WizardState.transient``) and on the turn's response.
        """
        return self._ephemeral_keys

    def serialize_state(self, state: WizardState) -> dict[str, Any]:
        """The stored form of *state*: the ``fsm_state`` a conversational save writes.

        For a caller of :meth:`advance`, which leaves persistence to its
        caller. It is ``state.to_dict(self.ephemeral_keys)``, so the keys
        this wizard's settings declare ephemeral are left out along with
        the framework's, in ``data``, in each subflow frame and in each
        transition snapshot. *state* is not changed; restore it with
        ``WizardState.from_dict``.

        A state :meth:`advance` has stepped also stores its memory banks, or
        its artifact, under ``banks`` / ``artifact``, where a conversational
        save puts them beside ``fsm_state``. A bank on a persistent backend
        stores its settings there and keeps its records in the backend.

        Args:
            state: The state to serialize.

        Returns:
            A dict ``json.dumps(..., allow_nan=False)`` can write.
        """
        return state.to_dict(self._ephemeral_keys)

    @property
    def artifact_registry(self) -> Any | None:
        """Get the artifact registry if configured."""
        return self._artifact_registry

    @property
    def review_executor(self) -> Any | None:
        """Get the review executor if configured."""
        return self._review_executor

    @property
    def context_builder(self) -> Any | None:
        """Get the context builder if configured."""
        return self._context_builder

    @classmethod
    def from_config(  # type: ignore[override]
        cls,
        config: Mapping[str, Any] | WizardReasoningConfig,
        **kwargs: Any,
    ) -> WizardReasoning:
        """Create WizardReasoning from configuration dict.

        Args:
            config: Configuration dict with:
                - wizard_config: Path to wizard YAML config file, or an
                  inline dict (compatible with
                  ``WizardConfigLoader.load_from_dict()``)
                - config_base_path: Optional base directory for resolving
                  relative ``wizard_config`` paths. When set, relative
                  paths are resolved against this directory instead of CWD,
                  and it is also the **boundary**: ``wizard_config`` and
                  every subflow name below it, at any depth, must address
                  inside it. Descending is legal; leaving raises
                  :class:`~dataknobs_common.paths.PathEscapeError`. Omit it
                  to declare no tree, in which case nothing is bounded.
                - extraction_config: Optional extraction configuration
                - strict_validation: Whether to enforce validation
                - hooks: Optional hooks configuration dict
                - artifacts: Optional artifact configuration with definitions
                - review_protocols: Optional review protocol definitions
                - consistent_navigation_lifecycle: Whether back/skip fire
                  the same lifecycle hooks as forward transitions
                  (default: True)

        Returns:
            Configured WizardReasoning instance

        Raises:
            ValueError: If wizard_config is not provided

        Example:
            ```yaml
            reasoning:
              strategy: wizard
              wizard_config: wizards/onboarding.yaml
              strict_validation: true
              hooks:
                on_enter:
                  - function: "myapp.hooks:log_entry"
                on_complete:
                  - "myapp.hooks:save_results"
              artifacts:
                definitions:
                  assessment_questions:
                    type: content
                    reviews: [adversarial, skeptical]
              review_protocols:
                adversarial:
                  persona: adversarial
                  score_threshold: 0.7
                skeptical:
                  persona: skeptical
                  score_threshold: 0.8
            ```
        """
        from dataknobs_common.exceptions import _written_by_dataknobs

        from .wizard_loader import WizardConfigLoader

        # Preserve the explicit, message-pinned error for the common
        # "wizard_config omitted/None" mistake. ``_coerce_config`` below would
        # otherwise surface the dataclass ``TypeError`` for the missing
        # required argument; tests pin this ``ValueError`` message.
        if isinstance(config, Mapping) and not config.get("wizard_config"):
            raise _written_by_dataknobs(ValueError("wizard_config is required"))

        # Coerce to the typed envelope through the shared guard (parity
        # requirement — a wrong ``StructuredConfig`` subclass raises a clear
        # ``TypeError``). ``self.config`` then carries the real config values.
        typed = cls._coerce_config(config)
        wizard_config_value = typed.wizard_config

        # The pre-coerce guard above only sees a Mapping. A typed config can
        # still reach here carrying an unloadable ``wizard_config`` — an empty
        # value, or the direct-ctor ``_INJECTED_FSM_SENTINEL`` (which marks a
        # pre-built-FSM envelope with no real config to load). Catch it here so
        # it surfaces as the pinned ValueError rather than a FileNotFoundError
        # for a file literally named "<injected-fsm>".
        if not wizard_config_value or wizard_config_value == _INJECTED_FSM_SENTINEL:
            raise _written_by_dataknobs(ValueError("wizard_config is required"))

        # Resolve relative wizard_config paths against config_base_path
        config_base_path_str = typed.config_base_path
        config_base_path = Path(config_base_path_str) if config_base_path_str else None

        # Load wizard FSM — supports both file paths and inline dicts
        loader = WizardConfigLoader()
        custom_fns = typed.custom_functions or {}

        if isinstance(wizard_config_value, dict):
            wizard_fsm = loader.load_from_dict(
                wizard_config_value,
                custom_fns,
                config_base_path=config_base_path,
            )
        elif config_base_path:
            # A declared base is the tree, and this is the hop that
            # establishes it: `wizard_config` is bounded to it here, and the
            # same root then threads down through every subflow name the
            # loader resolves. Both operands are config content, so the
            # provenance is identical to the subflow name one call below —
            # which is bounded. Leaving this one open would make the boundary
            # depend on how far down a name happens to appear.
            #
            # Absolute values are bounded too, and deliberately: skipping the
            # composition is how an absolute path discards a base rather than
            # climbing out of it, so exempting it leaves the wider hole of the
            # two open. A deployment that means "not inside anything" says so
            # by declaring no `config_base_path` at all.
            config_path = safe_join_or_raise(
                config_base_path,
                str(wizard_config_value),
                what="wizard_config",
                outside="the configured base path",
                supplied=str(wizard_config_value),
            )
            wizard_fsm = loader.load(str(config_path), custom_fns, config_root=config_base_path)
        else:
            # No declared base, so no tree and nothing to be outside of.
            # Inventing one from the process CWD would make containment
            # depend on how the bot was launched.
            wizard_fsm = loader.load(str(wizard_config_value), custom_fns)

        # Create extractor if extraction_config specified
        extractor = None
        extraction_config = typed.extraction_config
        if extraction_config:
            try:
                from dataknobs_llm.extraction import SchemaExtractor

                extractor = SchemaExtractor.from_env_config(extraction_config)
            except ImportError:
                logger.warning(
                    "dataknobs_llm.extraction not available, extraction will be disabled"
                )

        # Create hooks if hooks config specified
        hooks = None
        hooks_config = typed.hooks
        if hooks_config:
            hooks = WizardHooks.from_config(hooks_config)

        # Get settings from wizard FSM
        auto_advance = wizard_fsm.settings.get("auto_advance_filled_stages", False)
        context_template = wizard_fsm.settings.get("context_template")
        allow_amendments = wizard_fsm.settings.get("allow_post_completion_edits", False)
        section_mapping = wizard_fsm.settings.get("section_to_stage_mapping", {})
        tool_reasoning = wizard_fsm.settings.get("tool_reasoning", "single")
        max_iterations = wizard_fsm.settings.get("max_tool_iterations", 3)
        extraction_scope = wizard_fsm.settings.get("extraction_scope", "wizard_session")
        conflict_strategy = wizard_fsm.settings.get("conflict_strategy", "latest_wins")
        log_conflicts = wizard_fsm.settings.get("log_conflicts", True)
        extraction_grounding = wizard_fsm.settings.get("extraction_grounding", True)
        grounding_overlap_threshold = wizard_fsm.settings.get(
            "grounding_overlap_threshold",
            0.5,
        )
        expansion_config_dict = wizard_fsm.settings.get("expansion_config")
        expansion_config: ValueExpansionConfig | None = (
            ValueExpansionConfig(**expansion_config_dict) if expansion_config_dict else None
        )

        # Load custom merge filter if specified
        merge_filter: MergeFilter | None = None
        merge_filter_path = wizard_fsm.settings.get("merge_filter")
        if merge_filter_path:
            merge_filter = _load_merge_filter(merge_filter_path)
        skip_builtin_grounding = wizard_fsm.settings.get(
            "skip_builtin_grounding",
            False,
        )

        # Load scope escalation settings
        scope_escalation_config = wizard_fsm.settings.get("scope_escalation", {})
        scope_escalation_enabled = scope_escalation_config.get("enabled", False)
        scope_escalation_scope = scope_escalation_config.get(
            "escalation_scope",
            "wizard_session",
        )
        if scope_escalation_scope not in SCOPE_BREADTH:
            logger.warning(
                "Unknown scope_escalation_scope %r — must be one of %s. "
                "Defaulting to 'wizard_session'.",
                scope_escalation_scope,
                list(SCOPE_BREADTH),
            )
            scope_escalation_scope = "wizard_session"
        elif SCOPE_BREADTH[scope_escalation_scope] == 0:
            logger.warning(
                "scope_escalation_scope %r is the narrowest scope and "
                "cannot be an escalation target. "
                "Defaulting to 'wizard_session'.",
                scope_escalation_scope,
            )
            scope_escalation_scope = "wizard_session"
        recent_messages_count = scope_escalation_config.get(
            "recent_messages_count",
            3,
        )

        # Load field derivation rules
        derivation_config = wizard_fsm.settings.get("derivations", [])
        field_derivations: list[DerivationRule] = []
        if derivation_config and isinstance(derivation_config, list):
            field_derivations = parse_derivation_rules(derivation_config)
            if field_derivations:
                logger.info(
                    "Loaded %d field derivation rules",
                    len(field_derivations),
                )

        # Load extraction hints (class-level normalization settings)
        extraction_hints = wizard_fsm.settings.get("extraction_hints") or {}
        enum_normalize = extraction_hints.get("enum_normalize", True)
        normalize_threshold = extraction_hints.get("normalize_threshold", 0.7)
        reject_unmatched = extraction_hints.get("reject_unmatched", True)
        boolean_recovery = extraction_hints.get("boolean_recovery", True)

        # Load recovery pipeline settings
        recovery_config = wizard_fsm.settings.get("recovery", {})
        recovery_pipeline: list[str] | None = recovery_config.get("pipeline")
        focused_retry_config = recovery_config.get("focused_retry", {})
        focused_retry_enabled = focused_retry_config.get("enabled", False)
        focused_retry_max_retries = focused_retry_config.get("max_retries", 1)

        # Load clarification grouping settings
        clarification_config = recovery_config.get("clarification", {})
        clarification_groups: list[dict[str, Any]] = clarification_config.get("groups", [])
        clarification_exclude_derivable: bool = clarification_config.get("exclude_derivable", False)
        clarification_template: str | None = clarification_config.get("template")

        store_trace = wizard_fsm.settings.get("store_trace", False)
        verbose = wizard_fsm.settings.get("verbose", False)

        # Create artifact registry if artifact definitions configured
        artifact_registry = None
        artifacts_config = typed.artifacts or {}
        if artifacts_config:
            try:
                from dataknobs_data.backends.memory import AsyncMemoryDatabase

                from ..artifacts import ArtifactRegistry, ArtifactTypeDefinition

                # Build type definitions from config
                type_definitions: dict[str, ArtifactTypeDefinition] = {}
                for def_id, def_config in artifacts_config.get("definitions", {}).items():
                    type_definitions[def_id] = ArtifactTypeDefinition.from_config(
                        def_id, def_config
                    )

                # Create database backend (default: in-memory for
                # conversation scope). The absence is not reported, for the
                # reason given in ``_create_bank_db``: conversation-scoped
                # storage is what this config means by saying nothing.
                from dataknobs_data import is_default_backend
                from dataknobs_data.backends import async_backends

                if is_default_backend(artifacts_config, async_backends):
                    artifact_db = AsyncMemoryDatabase()
                else:
                    from dataknobs_data import async_database_factory

                    artifact_db = async_database_factory.create(backend=artifacts_config["backend"])

                artifact_registry = ArtifactRegistry(
                    db=artifact_db,
                    type_definitions=type_definitions,
                )
                logger.info(
                    "Created artifact registry with %d type definitions",
                    len(type_definitions),
                )
            except ImportError:
                logger.warning("Artifact modules not available, artifact tracking disabled")

        # Create review executor if review protocols configured
        review_executor = None
        review_config = typed.review_protocols or {}
        if review_config:
            try:
                from ..review import ReviewExecutor, ReviewProtocolDefinition

                protocols = {}
                for proto_id, proto_config in review_config.items():
                    protocols[proto_id] = ReviewProtocolDefinition.from_config(
                        proto_id, proto_config
                    )
                review_executor = ReviewExecutor(
                    protocols=protocols,
                    prompt_resolver=kwargs.get("prompt_resolver"),
                )
                logger.info("Created review executor with %d protocols", len(protocols))
            except ImportError:
                logger.warning("Review modules not available, reviews disabled")

        # Create context builder if registry or executor available
        context_builder = None
        if artifact_registry is not None:
            try:
                from ..context import ContextBuilder

                context_builder = ContextBuilder(artifact_registry=artifact_registry)
            except ImportError:
                logger.warning("Context modules not available")

        return cls(
            wizard_fsm=wizard_fsm,
            extractor=extractor,
            strict_validation=typed.strict_validation,
            hooks=hooks,
            auto_advance_filled_stages=auto_advance,
            context_template=context_template,
            allow_post_completion_edits=allow_amendments,
            section_to_stage_mapping=section_mapping,
            default_tool_reasoning=tool_reasoning,
            default_max_iterations=max_iterations,
            artifact_registry=artifact_registry,
            review_executor=review_executor,
            context_builder=context_builder,
            extraction_scope=extraction_scope,
            conflict_strategy=conflict_strategy,
            log_conflicts=log_conflicts,
            extraction_grounding=extraction_grounding,
            merge_filter=merge_filter,
            skip_builtin_grounding=skip_builtin_grounding,
            grounding_overlap_threshold=grounding_overlap_threshold,
            expansion_config=expansion_config,
            scope_escalation_enabled=scope_escalation_enabled,
            scope_escalation_scope=scope_escalation_scope,
            recent_messages_count=recent_messages_count,
            field_derivations=field_derivations,
            enum_normalize=enum_normalize,
            normalize_threshold=normalize_threshold,
            reject_unmatched=reject_unmatched,
            boolean_recovery=boolean_recovery,
            recovery_pipeline=recovery_pipeline,
            focused_retry_enabled=focused_retry_enabled,
            focused_retry_max_retries=focused_retry_max_retries,
            clarification_groups=clarification_groups,
            clarification_exclude_derivable=clarification_exclude_derivable,
            clarification_template=clarification_template,
            default_store_trace=store_trace,
            default_verbose=verbose,
            initial_data=typed.initial_data,
            consistent_navigation_lifecycle=typed.consistent_navigation_lifecycle,
            # ``prompt_resolver`` is a shared collaborator the wizard
            # consumes (for its responder) AND forwards: it stays in
            # ``kwargs`` below so sub-strategies that need it receive it
            # via ``forwardable_components()``. Only ``INTERNAL_COMPONENTS``
            # (``wizard_fsm``) is filtered at forwarding time.
            prompt_resolver=kwargs.get("prompt_resolver"),
            config=typed,
            # This path built the FSM above (via WizardConfigLoader), so
            # this strategy owns it and close() releases it. The direct
            # ctor's default of False leaves an injected FSM to its caller.
            _owns_fsm=True,
            # Opaque pass-through of from_config's kwargs into the
            # mixin's _components channel. self.components then exposes
            # the union (plus wizard_fsm); forwardable_components()
            # excludes INTERNAL_COMPONENTS at forwarding time.
            _forwarded_components=kwargs,
        )

    @_serves_conversation
    async def greet(
        self,
        manager: Any,
        llm: Any,
        *,
        initial_context: dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        tool_runner: ToolCallRunner | None = None,
        **kwargs: Any,
    ) -> Any | None:
        """Generate a bot-initiated greeting from the wizard's start stage.

        Initializes wizard state (restarting the FSM to the start stage) and
        generates a response from the start stage — exactly as ``generate()``
        would, but without a user message.  The stage resolves its opening
        line in the usual order, with one addition that applies only here:
        the strategy-level ``greeting_template`` stands in as the start
        stage's ``greeting_template`` when the stage sets none, so the
        universal :class:`~dataknobs_bots.reasoning.base.ReasoningStrategy`
        field reaches a wizard instead of being discarded.

        This enables wizard scenarios to begin with the bot greeting the user
        (e.g. "Welcome! What is your name?") so the user's first turn answers
        the wizard's question rather than sending a throwaway message.

        The greeting is a turn: it is made with the turn's settings, offers
        the tools the stage's ``tools:`` lists and runs the calls the model
        makes in it, applies a ``complete_wizard`` or ``restart_wizard``
        request made in it, and fires ``on_turn_start`` and then
        ``on_turn_end`` (``reason="greet"``).

        Args:
            manager: ConversationManager or compatible manager instance
            llm: LLM provider instance
            initial_context: Optional dict of initial data to seed into
                ``wizard_state.data`` before generating the greeting.
                These values are available to the start stage's prompt
                template and transforms.
            tools: The bot's tools; the greeting offers those the stage's
                ``tools:`` lists.
            tool_runner: Runs the tool calls in the greeting, for a stage
                whose strategy does not run them itself, as
                :meth:`begin_turn`'s does.
            **kwargs: The turn's settings, for every model call the greeting
                makes.

        Returns:
            LLM response object with wizard metadata
        """
        # A greeting is the start stage's reply, made as any is: it opens
        # the turn as begin_turn does, with initial_context merged into the
        # data its tools and turn-start hooks see.
        wizard_state = await self._open_turn(
            manager, kwargs, tool_runner, initial_data=initial_context
        )

        logger.info(
            "Wizard greet: stage='%s', history=%s",
            wizard_state.current_stage,
            wizard_state.history,
        )

        # Get start stage metadata and generate the response
        stage = self._subflows.stage_for_state(wizard_state)
        # The strategy-level ``greeting_template`` is the start stage's
        # *default*: a start stage carrying its own wins, and this one
        # otherwise becomes the stage's greeting rather than a value
        # ``greet()`` renders for itself. Standing it up as stage data is
        # what keeps the rest of the turn intact — selection stays the one
        # rule in ``WizardResponder._select_active_template``, and the
        # greeting is followed by auto-advance, revisit branching and wizard
        # metadata exactly as a stage-level greeting is.
        #
        # Applied to a copy because ``stage_for_state`` gives the FSM's own
        # stage dict, which outlives this turn and is shared with every other
        # reader of the stage.
        if self.greeting_template and not stage.get("greeting_template"):
            stage = {**stage, "greeting_template": self.greeting_template}
        await self._navigator.branch_for_revisited_stage(manager, stage.get("name", ""))
        stage_result = await self._response.generate_stage_response(
            manager,
            llm,
            stage,
            wizard_state,
            tools=tools,
        )
        response = stage_result.response

        # Auto-advance through message stages if the start stage has
        # auto_advance: true. The start stage response is already captured,
        # so skip_first_render=True avoids re-rendering it.
        if self._response.can_auto_advance(wizard_state, stage):
            auto_advance_messages = [response.content]
            loop_messages = await self._response.run_auto_advance_loop(
                wizard_state,
                stage,
                skip_first_render=True,
                llm=llm,
            )
            auto_advance_messages.extend(loop_messages)

            # Generate the landing stage's response and prepend
            # the collected messages from auto-advanced stages.
            landing_stage = self._subflows.stage_for_state(wizard_state)
            if landing_stage.get("name") != stage.get("name"):
                await self._navigator.branch_for_revisited_stage(
                    manager, landing_stage.get("name", "")
                )
                stage_result = await self._response.generate_stage_response(
                    manager,
                    llm,
                    landing_stage,
                    wizard_state,
                    tools=tools,
                )
                response = stage_result.response
                WizardResponder.prepend_messages_to_response(response, auto_advance_messages)

            # Clear skip_extraction — the user's first message after greet()
            # IS directed at the landing stage (unlike generate() auto-advance
            # where the user's message was directed at the previous stage).
            wizard_state.skip_extraction = False

        # Apply what the greeting's tool calls asked, save, and end the turn.
        return await self._end_turn_early(
            manager, llm, wizard_state, "", response, tools, reason="greet"
        )

    # =========================================================================
    # Phased Turn Protocol (PhasedReasoningProtocol)
    # =========================================================================
    #
    # The phased protocol splits generate() into three phases:
    #   1. begin_turn — restore state, handle navigation/amendments
    #   2. process_input — extract data, validate, handle collection modes
    #   3. finalize_turn — FSM transition, response generation, save state
    #
    # DynaBot can interleave tool execution between process_input and
    # finalize_turn, enabling tool results to update wizard state
    # (e.g. update_tool_tasks) before state is saved.
    #
    # generate() is retained as a backward-compatible wrapper.

    @_serves_conversation
    async def begin_turn(
        self,
        manager: Any,
        llm: Any,
        tools: list[Any] | None = None,
        *,
        tool_runner: ToolCallRunner | None = None,
        **kwargs: Any,
    ) -> WizardTurnHandle:
        """Phase A: Restore state, handle navigation and amendments.

        Restores wizard state from conversation metadata, clears per-turn
        transient keys, and handles navigation commands and post-completion
        amendments.  If the turn resolves to a navigation or amendment
        response, ``handle.early_response`` is set.

        Args:
            manager: ConversationManager instance.
            llm: LLM provider instance.
            tools: Optional list of available tools.
            tool_runner: Runs the tool calls in this turn's stage replies,
                for a stage whose strategy does not run them itself. Kept
                on the state for the turn, so every stage reply finds it,
                including one made before ``finalize_turn``.
            **kwargs: Additional generation parameters.

        Returns:
            :class:`WizardTurnHandle` with wizard state and user message.
        """
        handle = WizardTurnHandle(
            manager=manager,
            llm=llm,
            tools=tools,
            kwargs=kwargs,
        )

        # Open the turn BEFORE the user-message read / early-return
        # dispatch, so a turn-start hook can influence amendment /
        # auto-restart / navigation decisions.
        wizard_state = await self._open_turn(manager, kwargs, tool_runner)
        handle.wizard_state = wizard_state

        # Get user message
        handle.user_message = self._get_last_user_message(manager)

        logger.debug(
            "Wizard generate: stage='%s', completed=%s, data_keys=%s, history=%s, subflow_depth=%d",
            wizard_state.current_stage,
            wizard_state.completed,
            list(wizard_state.data.keys()),
            wizard_state.history,
            wizard_state.subflow_depth,
        )

        # Handle post-completion amendments
        if wizard_state.completed and self._allow_amendments:
            amendment_response = await self._navigator.handle_amendment(
                handle.user_message,
                wizard_state,
                manager,
                llm,
                tools,
            )
            if amendment_response:
                handle.early_response = await self._end_turn_early(
                    manager,
                    llm,
                    wizard_state,
                    handle.user_message,
                    amendment_response,
                    tools,
                    reason="amendment",
                )
                return handle

        # Auto-restart when the wizard can't meaningfully continue:
        #
        # 1. Wizard completed (via complete_wizard tool) with amendments
        #    disabled — the workflow is done, new message = fresh start.
        # 2. Artifact finalized (via finalize_artifact tool) but wizard
        #    NOT completed — the LLM forgot to call complete_wizard or
        #    restart_wizard.  The artifact is locked so no further edits
        #    are possible; the wizard is stuck.
        #
        # In both cases, clear state/banks/artifact and fall through so
        # the user's message is processed by the fresh first stage
        # (extraction, transitions, etc.) rather than the stale ReAct
        # loop on the old stage.
        _should_auto_restart = (wizard_state.completed and not self._allow_amendments) or (
            not wizard_state.completed
            and self._artifact is not None
            and self._artifact.is_finalized
        )

        if _should_auto_restart:
            logger.info(
                "Auto-restarting wizard (completed=%s, artifact_finalized=%s, amendments=%s)",
                wizard_state.completed,
                self._artifact.is_finalized if self._artifact else False,
                self._allow_amendments,
            )
            await self._navigator.restart_cleanup(
                wizard_state, handle.user_message, trigger="auto_restart"
            )
            # Branch the conversation tree so the new recipe's context
            # starts fresh — the LLM won't see the old recipe's detailed
            # tool calls and record-level operations.
            await self._navigator.branch_for_revisited_stage(manager, wizard_state.current_stage)

        # Handle navigation commands
        nav_result = await self._navigator.handle_navigation(
            handle.user_message, wizard_state, manager, llm, tools
        )
        if nav_result:
            handle.early_response = await self._end_turn_early(
                manager,
                llm,
                wizard_state,
                handle.user_message,
                nav_result,
                tools,
                reason="navigation",
            )
            return handle

        # Capture skip_extraction flag for process_input
        handle.skip_extraction = wizard_state.skip_extraction

        return handle

    @_serves_conversation
    async def process_input(
        self,
        handle: TurnHandle,
    ) -> ProcessResult:
        """Phase B: Extract data, validate, prepare for transition.

        Processes the user's input through the extraction pipeline,
        validates against stage schema, and handles collection modes.
        If the turn resolves to an early response (clarification,
        validation error, etc.), ``result.early_response`` is set.

        Args:
            handle: Turn handle from :meth:`begin_turn`.

        Returns:
            :class:`ProcessResult` indicating outcome and whether
            DynaBot should execute tools before :meth:`finalize_turn`.
        """
        if not isinstance(handle, WizardTurnHandle):
            raise TypeError(
                f"WizardReasoning.process_input requires WizardTurnHandle, "
                f"got {type(handle).__name__}"
            )
        result = ProcessResult()
        wizard_state = handle.wizard_state
        if wizard_state is None:
            raise ValueError(
                "WizardTurnHandle.wizard_state is None — begin_turn must be called first"
            )
        manager = handle.manager
        llm = handle.llm
        tools = handle.tools
        user_message = handle.user_message

        # Get current stage context from active FSM (subflow or main)
        stage = self._subflows.stage_for_state(wizard_state)
        is_conversation = stage.get("mode") == "conversation"

        # ── Skip extraction on auto-advance landing stage ──
        # When auto-advance lands on a new stage, the user hasn't responded
        # to it yet.  Their message was directed at the previous stage.
        # Consume the flag (one-shot) so extraction runs normally next turn.
        _skip_extraction = handle.skip_extraction
        if _skip_extraction:
            wizard_state.skip_extraction = False
            logger.debug(
                "Skipping extraction at stage '%s' — landed via auto-advance, "
                "waiting for user's first response to this stage",
                stage.get("name"),
            )

        # ── Collection-mode done signal (before extraction) ──
        # When a collection-mode stage receives a done keyword, skip
        # extraction entirely.  The keyword (e.g. "done") is not a data
        # record and would fail the extraction confidence check, causing
        # a clarification loop that never reaches _handle_collection_mode.
        _collection_done_signal = False
        if (
            not _skip_extraction
            and stage.get("collection_mode") == "collection"
            and not is_conversation
        ):
            col_config = stage.get("collection_config", {})
            done_keywords = col_config.get("done_keywords", [])
            if WizardExtractor.is_done_signal(user_message, done_keywords):
                wizard_state.data["_collection_done"] = True
                _collection_done_signal = True
                logger.debug(
                    "Collection done signal (pre-extraction) at stage '%s'",
                    stage.get("name"),
                )

        # ── Collection-mode help intent (before extraction) ──
        # When a collection-mode stage receives a help request, skip
        # extraction and generate a contextual help response.
        _collection_help = False
        if (
            not _skip_extraction
            and stage.get("collection_mode") == "collection"
            and not is_conversation
            and not _collection_done_signal
        ):
            collection_intent = WizardExtractor.classify_collection_intent(
                user_message,
                stage,
            )
            if collection_intent == "help":
                _collection_help = True
                logger.debug(
                    "Collection help intent at stage '%s'",
                    stage.get("name"),
                )

        if _skip_extraction:
            # Auto-advance landing stage — skip extraction and fall through
            # to transition evaluation / response generation below.
            # Field derivations are also skipped here — they already ran
            # on the prior turn when extraction executed.
            result.action = "skip"
        elif is_conversation:
            # Conversation mode: skip extraction, run intent detection.
            # Field derivations are also skipped — no new data extracted,
            # so there is nothing to derive from.
            stage_name = stage.get("name", "unknown")
            logger.debug(
                "Conversation mode for stage '%s': skipping extraction",
                stage_name,
            )
            await self._extraction.detect_intent(user_message, stage, wizard_state, llm)
            result.action = "intent_only"
        elif _collection_done_signal:
            # Done keyword detected — skip extraction (and derivation)
            # and fall through to transition evaluation below.
            result.action = "collection_done"
        elif _collection_help:
            # Help request during collection — generate a contextual
            # response without extraction, then return immediately so
            # the stage loops for the next data input.
            help_context = (
                "\n\n## User Needs Help\n"
                "The user is asking for guidance about what to provide. "
                "Answer their question helpfully and concisely, then "
                "invite them to provide the next item."
            )
            response = await self._response._complete_with_wizard_context(
                manager, help_context, stage, wizard_state, tools
            )
            self._response.add_wizard_metadata(response, wizard_state, stage)
            result.early_response = await self._end_turn_early(
                manager,
                llm,
                wizard_state,
                user_message,
                response,
                tools,
                reason="collection_help",
            )
            result.action = "collection_help"
            return result
        else:
            # Structured mode: extract data and validate

            # Run intent detection on structured stages IF configured.
            # This runs before extraction so that detour intents
            # (e.g. "help", "confused") can skip extraction entirely
            # and trigger transitions via transition conditions.
            if stage.get("intent_detection"):
                await self._extraction.detect_intent(user_message, stage, wizard_state, llm)

            # If an intent was detected, skip extraction/validation and
            # proceed to transition evaluation so the detour can fire.
            if "_intent" not in wizard_state.data:
                # Run the shared extraction pipeline (extract, normalize,
                # merge, defaults, derivations, recovery).
                pipeline_result = await self._extraction.run_extraction_pipeline(
                    user_message,
                    stage,
                    wizard_state,
                    llm,
                    manager=manager,
                )
                extraction = pipeline_result.extraction
                new_data_keys = pipeline_result.new_data_keys
                stage_name = stage.get("name", "unknown")

                # ── Confidence gate ──
                # After merge, check whether we have enough data to
                # proceed.  If confidence is low and required fields are
                # still missing, ask for clarification — but the partial
                # data is preserved in wizard_state.data for the next turn.
                if not pipeline_result.is_confident:
                    wizard_state.clarification_attempts += 1
                    # Saved before the reply, so the partial data and the
                    # attempt count persist if the reply fails. The save in
                    # ``_end_turn_early`` is the one that records what the
                    # reply's tools did; both are needed.
                    await self._save_wizard_state(manager, wizard_state)

                    if wizard_state.clarification_attempts >= 3:
                        response = await self._response.generate_restart_offer(
                            manager,
                            llm,
                            stage,
                            extraction.errors,
                            tools=tools,
                            wizard_state=wizard_state,
                        )
                    else:
                        response = await self._response.generate_clarification_response(
                            manager,
                            llm,
                            stage,
                            extraction.errors,
                            tools=tools,
                            wizard_state=wizard_state,
                        )

                    self._response.add_wizard_metadata(response, wizard_state, stage)
                    result.early_response = await self._end_turn_early(
                        manager,
                        llm,
                        wizard_state,
                        user_message,
                        response,
                        tools,
                        reason="clarification",
                    )
                    result.action = "clarification"
                    return result

                # Reset clarification attempts on viable extraction
                wizard_state.clarification_attempts = 0

                # Update field-extraction tasks from the full accumulated
                # state.  This runs after the confidence gate so tasks are
                # not marked complete on clarification turns (where the
                # early return fires before reaching this line).  We pass
                # wizard_state.data (not extraction.data) because fields
                # merged during prior clarification turns also need their
                # tasks marked complete once the wizard proceeds.
                update_field_tasks(wizard_state, wizard_state.data)

                # ── Collection mode handling ──
                # When a stage is in "collection" mode, extracted data
                # is added to a MemoryBank rather than triggering a
                # transition.  The stage loops until a done signal.
                if stage.get("collection_mode") == "collection":
                    col_response = await self._handle_collection_mode(
                        user_message,
                        extraction.data,
                        stage,
                        wizard_state,
                        manager,
                        llm,
                        tools,
                    )
                    if col_response is not None:
                        result.early_response = await self._end_turn_early(
                            manager,
                            llm,
                            wizard_state,
                            user_message,
                            col_response,
                            tools,
                            reason="collection_loop",
                        )
                        result.action = "collection_loop"
                        return result

                # Decide whether to render a confirmation before
                # evaluating transitions.  The evaluator owns the
                # decision matrix and snapshot lifecycle.
                evaluation = self._confirmation.evaluate(
                    stage,
                    wizard_state,
                    new_data_keys,
                )

                if evaluation.should_save_snapshot and not evaluation.should_confirm:
                    # Save baseline snapshot for future diffs (e.g.
                    # confirm_first_render=False with confirm_on_new_data
                    # — first render skips confirmation but needs a
                    # baseline for subsequent diff comparisons).
                    self._confirmation.save_snapshot(stage, wizard_state)

                if evaluation.should_confirm:
                    render_count = wizard_state.increment_render_count(stage_name)
                    if evaluation.should_save_snapshot:
                        self._confirmation.save_snapshot(
                            stage,
                            wizard_state,
                        )
                    logger.debug(
                        "Confirmation at stage '%s' — keys=%s "
                        "(extraction=%s, snapshot_diff=%s, render #%d)",
                        stage_name,
                        evaluation.confirm_keys,
                        new_data_keys,
                        evaluation.snapshot_diff_keys,
                        render_count,
                    )
                    confirmation_content = self._response.build_confirmation_content(
                        stage,
                        wizard_state,
                        evaluation.confirm_keys,
                    )
                    response = self._response.create_template_response(confirmation_content)
                    self._response.add_wizard_metadata(response, wizard_state, stage)
                    # Persist confirmation to conversation history so the
                    # LLM sees it on subsequent turns (matches the old
                    # generate_stage_response path via
                    # _resolve_template_content).
                    wizard_snapshot = {"wizard": self._build_wizard_metadata(wizard_state)}
                    await manager.add_message(
                        role="assistant",
                        content=confirmation_content,
                        metadata=wizard_snapshot,
                    )
                    result.early_response = await self._end_turn_early(
                        manager,
                        llm,
                        wizard_state,
                        user_message,
                        response,
                        tools,
                        reason="confirmation",
                    )
                    result.action = "confirmation"
                    return result

                # Validate against stage schema
                ss_validate = StageSchema.from_stage(stage)
                if ss_validate.exists and self._strict_validation:
                    validation_errors = self._extraction.validate_data(
                        wizard_state.data, ss_validate
                    )
                    if validation_errors:
                        # Saved before the reply, so the merged data persists
                        # if the reply fails; ``_end_turn_early`` saves again
                        # with what the reply's tools did.
                        await self._save_wizard_state(manager, wizard_state)
                        response = await self._response.generate_validation_response(
                            manager,
                            llm,
                            stage,
                            validation_errors,
                            tools=tools,
                            wizard_state=wizard_state,
                        )
                        self._response.add_wizard_metadata(response, wizard_state, stage)
                        result.early_response = await self._end_turn_early(
                            manager,
                            llm,
                            wizard_state,
                            user_message,
                            response,
                            tools,
                            reason="validation_error",
                        )
                        result.action = "validation_error"
                        return result

            result.action = "extracted"

            # Check for tool_result_mapping on current stage.
            # When present, build ToolCallSpec list from extracted state
            # and signal DynaBot to execute tools before finalize_turn.
            # Guard: only fire when extraction actually ran (not intent-only
            # turns where _intent short-circuited extraction).
            raw_trm = stage.get("tool_result_mapping", [])
            if raw_trm and "_intent" not in wizard_state.data:
                parsed_entries = [
                    ToolResultMappingEntry(
                        tool_name=entry["tool"],
                        params=entry.get("params", {}),
                        mapping=entry.get("mapping", {}),
                        on_error=entry.get("on_error", "skip"),
                    )
                    for entry in raw_trm
                ]
                specs = []
                for trm_entry in parsed_entries:
                    params: dict[str, Any] = {}
                    for param_name, state_key in trm_entry.params.items():
                        value = wizard_state.data.get(state_key)
                        if value is not None:
                            params[param_name] = value
                    specs.append(
                        ToolCallSpec(
                            name=trm_entry.tool_name,
                            parameters=params,
                        )
                    )
                result.pending_tool_calls = specs
                result.needs_tool_execution = True
                handle.tool_result_mapping = parsed_entries

        return result

    async def _finalize_preamble(
        self,
        handle: WizardTurnHandle,
        tool_results: list[ToolExecution] | None,
    ) -> FinalizePreambleResult:
        """Shared pre-response setup for finalize_turn / stream_finalize_turn.

        Runs exit hooks, applies tool results and tool_result_mapping,
        checks for subflow pushes, runs FSM transition, and executes
        post-transition lifecycle.

        Returns a :class:`FinalizePreambleResult` whose ``subflow_pushed``
        flag tells the caller whether to generate a subflow response
        (early path) or a normal stage response (main path).

        Args:
            handle: Validated wizard turn handle.
            tool_results: Tool execution records from DynaBot's tool
                loop (``None`` when no tools were executed).

        Returns:
            Preamble result with either subflow push info or full
            transition output.
        """
        wizard_state = handle.wizard_state
        if wizard_state is None:
            raise ValueError(
                "WizardTurnHandle.wizard_state is None — begin_turn must be called first"
            )
        manager = handle.manager
        llm = handle.llm
        tools = handle.tools
        user_message = handle.user_message

        # Trigger stage exit hook if configured
        if self._hooks:
            await self._hooks.trigger_exit(wizard_state.current_stage, wizard_state.data)

        # Update stage-exit tasks before leaving
        update_stage_exit_tasks(wizard_state, wizard_state.current_stage)

        # Update tool tasks from DynaBot-level tool execution results.
        if tool_results:
            for execution in tool_results:
                update_tool_tasks(
                    wizard_state,
                    execution.tool_name,
                    success=(execution.error is None),
                )

        # Apply tool_result_mapping: write tool results into wizard state.
        # Runs AFTER update_tool_tasks so task tracking sees the execution,
        # and BEFORE FSM transition so conditions can check tool-populated
        # state keys.  Index-based matching: trm_entries[i] corresponds to
        # tool_results[i] (process_input builds one ToolCallSpec per
        # trm_entry in order, and _execute_tools preserves order).
        # This handles duplicate tool names correctly — each entry maps
        # to its own execution result by position, not by name lookup.
        trm_entries = handle.tool_result_mapping
        if trm_entries and tool_results:
            for idx, trm_entry in enumerate(trm_entries):
                if idx >= len(tool_results):
                    break
                execution = tool_results[idx]
                if execution.error:
                    if trm_entry.on_error == "fail":
                        wizard_state.data[f"_tool_error_{trm_entry.tool_name}"] = execution.error
                    continue
                result_data = execution.result
                if isinstance(result_data, dict):
                    for result_key, state_key in trm_entry.mapping.items():
                        if result_key in result_data:
                            wizard_state.data[state_key] = result_data[result_key]
                elif trm_entry.mapping:
                    # Non-dict result: map to the first target key
                    first_state_key = next(iter(trm_entry.mapping.values()))
                    wizard_state.data[first_state_key] = result_data

        # Get current stage for transition derivations and routing
        stage = self._subflows.stage_for_state(wizard_state)

        # Pre-transition preparation, then the subflow guard: one shared
        # sequence, also run by advance().  See _prepare_and_route for why
        # the guard sits after the preparation and before the FSM step.
        subflow_config = await self._prepare_and_route(stage, wizard_state, user_message)
        if subflow_config and self._subflows.handle_push(
            wizard_state, subflow_config, user_message
        ):
            new_stage = self._subflows.stage_for_state(wizard_state)
            await self._navigator.branch_for_revisited_stage(manager, new_stage.get("name", ""))
            return FinalizePreambleResult(
                wizard_state=wizard_state,
                manager=manager,
                llm=llm,
                tools=tools,
                user_message=user_message,
                subflow_pushed=True,
                subflow_new_stage=new_stage,
            )

        # Log pre-transition state
        logger.debug(
            "FSM transition attempt: from_stage='%s', data_keys=%s",
            wizard_state.current_stage,
            list(wizard_state.data.keys()),
        )

        # Execute FSM step (shared method: inject keys, step, record, update).
        # When skip_extraction is active, the user_message was directed at
        # the previous stage — don't inject it as _message for FSM condition
        # evaluation on the landing stage.
        from_stage, _step_result = await self._execute_fsm_step(
            wizard_state,
            user_message=None if handle.skip_extraction else user_message,
            llm=handle.llm,
        )

        # Post-transition sequence: auto-save, re-extraction, lifecycle
        # (shared method — see also advance()).
        auto_advance_messages = await self._run_post_transition_sequence(
            wizard_state,
            from_stage,
            user_message,
            llm=handle.llm,
            manager=manager,
        )

        new_stage = self._subflows.stage_for_state(wizard_state)
        if new_stage.get("name") != from_stage:
            await self._navigator.branch_for_revisited_stage(manager, new_stage.get("name", ""))

        return FinalizePreambleResult(
            wizard_state=wizard_state,
            manager=manager,
            llm=llm,
            tools=tools,
            user_message=user_message,
            from_stage=from_stage,
            new_stage=new_stage,
            auto_advance_messages=auto_advance_messages,
        )

    @_serves_conversation
    async def finalize_turn(
        self,
        handle: TurnHandle,
        tool_results: list[ToolExecution] | None = None,
    ) -> Any:
        """Phase C: Transition FSM, generate response, save state.

        Executes the FSM transition, generates the stage response, and
        saves wizard state.  Receives tool execution results from the
        DynaBot tool loop (if any tools ran between ``process_input``
        and ``finalize_turn``).

        Args:
            handle: Turn handle from :meth:`begin_turn`.
            tool_results: Tool execution records from DynaBot's tool
                loop (``None`` when no tools were executed).

        Returns:
            LLM response object with wizard metadata.
        """
        if not isinstance(handle, WizardTurnHandle):
            raise TypeError(
                f"WizardReasoning.finalize_turn requires WizardTurnHandle, "
                f"got {type(handle).__name__}"
            )

        pre = await self._finalize_preamble(handle, tool_results)

        # ── Subflow push: generate response and return ───────────
        if pre.subflow_pushed:
            stage_result = await self._response.generate_stage_response(
                pre.manager,
                pre.llm,
                pre.subflow_new_stage,
                pre.wizard_state,
                pre.tools,
                track_render=False,
            )
            restarted = await self._apply_lifecycle_signals(
                pre.wizard_state,
                pre.manager,
                pre.llm,
                pre.user_message,
                pre.tools,
                reply_on_restart=True,
            )
            await self._save_wizard_state(pre.manager, pre.wizard_state)
            await self._fire_turn_end_hook(pre.manager, pre.wizard_state)
            return stage_result.response if restarted is None else restarted

        # ── Normal path: generate response with lifecycle handling ─
        stage_result = await self._response.generate_stage_response(
            pre.manager,
            pre.llm,
            pre.new_stage,
            pre.wizard_state,
            pre.tools,
        )
        response = stage_result.response

        # Prepend any messages collected from intermediate auto-advance stages
        if pre.auto_advance_messages:
            WizardResponder.prepend_messages_to_response(
                response,
                pre.auto_advance_messages,
            )

        restarted = await self._apply_lifecycle_signals(
            pre.wizard_state,
            pre.manager,
            pre.llm,
            pre.user_message,
            pre.tools,
            reply_on_restart=True,
        )
        if restarted is not None:
            response = restarted

        # Save wizard state
        await self._save_wizard_state(pre.manager, pre.wizard_state)

        # Fire on_turn_end at the canonical finalize_turn exit, AFTER
        # state save (so writer hooks publishing to manager.metadata
        # for the NEXT turn's inbox observe the persisted state).
        # reason="normal" — the helper defaults discriminate this from
        # the early-return / stream-abandonment / advance fire-points.
        await self._fire_turn_end_hook(pre.manager, pre.wizard_state)

        return response

    @_streams_conversation
    async def stream_finalize_turn(
        self,
        handle: TurnHandle,
        tool_results: list[ToolExecution] | None = None,
    ) -> AsyncIterator[LLMStreamResponse]:
        """Stream Phase C: Transition FSM, stream response, save state.

        Streaming counterpart of :meth:`finalize_turn`.  Uses the same
        :meth:`_finalize_preamble` for pre-response setup; only the
        response generation step differs (streaming vs. buffered).

        State is saved only after the stream is fully consumed.  If the
        caller abandons the stream via ``aclose()``, state is NOT saved —
        consistent with DynaBot's ``stream_fully_consumed`` guard.

        Args:
            handle: Turn handle from :meth:`begin_turn`.
            tool_results: Tool execution records from DynaBot's tool
                loop (``None`` when no tools were executed).

        Yields:
            :class:`LLMStreamResponse` chunks.
        """
        if not isinstance(handle, WizardTurnHandle):
            raise TypeError(
                f"WizardReasoning.stream_finalize_turn requires WizardTurnHandle, "
                f"got {type(handle).__name__}"
            )

        pre = await self._finalize_preamble(handle, tool_results)

        # ``state_saved`` discriminates abandonment from normal completion
        # in the GeneratorExit branch below. The canonical save→fire pair
        # runs only when the stream consumer drains the iterator; if
        # ``aclose()`` raises ``GeneratorExit`` at any of the yield points
        # below, the except branch fires ``on_turn_end`` with
        # ``reason="abandoned"`` instead.
        state_saved = False
        try:
            # ── Subflow push: stream response and return ─────────────
            if pre.subflow_pushed:
                stream_ctx = StreamStageContext()
                async for chunk in self._response.stream_generate_stage_response(
                    pre.manager,
                    pre.llm,
                    pre.subflow_new_stage,
                    pre.wizard_state,
                    pre.tools,
                    stream_ctx,
                    track_render=False,
                ):
                    yield chunk
                await self._apply_lifecycle_signals(
                    pre.wizard_state,
                    pre.manager,
                    pre.llm,
                    pre.user_message,
                    pre.tools,
                    reply_on_restart=False,
                )
                await self._save_wizard_state(pre.manager, pre.wizard_state)
                state_saved = True
                await self._fire_turn_end_hook(pre.manager, pre.wizard_state)
                return

            # ── Normal path: stream response with lifecycle handling ──

            # Yield auto-advance messages as initial chunk
            if pre.auto_advance_messages:
                prefix = "\n\n".join(pre.auto_advance_messages) + "\n\n"
                yield LLMStreamResponse(delta=prefix, is_final=False)

            # Stream stage response.
            stream_ctx = StreamStageContext()
            async for chunk in self._response.stream_generate_stage_response(
                pre.manager,
                pre.llm,
                pre.new_stage,
                pre.wizard_state,
                pre.tools,
                stream_ctx,
            ):
                yield chunk

            # ── Post-stream work (only reached when fully consumed) ──

            # The stage reply has already been yielded and cannot be
            # replaced, so a restart is applied without a reply of its own:
            # the consumer's next turn sees the restarted wizard.
            await self._apply_lifecycle_signals(
                pre.wizard_state,
                pre.manager,
                pre.llm,
                pre.user_message,
                pre.tools,
                reply_on_restart=False,
            )

            # Save wizard state (only reached when stream fully consumed).
            # Fire on_turn_end via the shared helper — mirrors finalize_turn's
            # canonical exit.
            await self._save_wizard_state(pre.manager, pre.wizard_state)
            state_saved = True
            await self._fire_turn_end_hook(pre.manager, pre.wizard_state)
        except GeneratorExit:
            # Stream consumer abandoned the iterator (``aclose()``). State
            # is NOT saved (consistent with DynaBot's
            # ``stream_fully_consumed`` guard), but ``on_turn_end`` still
            # fires with ``reason="abandoned"`` so observability /
            # audit / metric consumers see every turn-exit. The
            # ``state_saved`` flag guards against double-firing on the
            # already-completed normal path.
            if not state_saved:
                await self._fire_turn_end_hook(
                    pre.manager,
                    pre.wizard_state,
                    reason="abandoned",
                    state_saved=False,
                )
            raise

    async def generate(
        self,
        manager: Any,
        llm: Any,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Generate response guided by wizard FSM.

        Backward-compatible single-call entry point that delegates to
        the three-phase protocol (:meth:`begin_turn`,
        :meth:`process_input`, :meth:`finalize_turn`).

        Args:
            manager: ConversationManager instance
            llm: LLM provider instance
            tools: Optional list of available tools
            **kwargs: Additional generation parameters

        Returns:
            LLM response object with wizard metadata
        """
        handle = await self.begin_turn(manager, llm, tools, **kwargs)
        if handle.early_response:
            return handle.early_response

        result = await self.process_input(handle)
        if result.early_response:
            return result.early_response

        # tool_results is None here — this single-call path has no tool
        # interleaving.  DynaBot's phased routing passes actual results
        # via _generate_phased_response → finalize_turn(handle, tool_results).
        return await self.finalize_turn(handle)

    # =========================================================================
    # Non-Conversational (Advance) API
    # =========================================================================

    @property
    def initial_stage(self) -> str:
        """Name of the wizard's initial (start) stage."""
        return self._fsm.start_stage

    def get_wizard_metadata(self, state: WizardState) -> dict[str, Any]:
        """Build wizard metadata from state without advancing.

        Useful for initial page renders or status checks.

        Reads ``state`` alone and changes nothing, so it is safe to call
        while a turn is in progress.

        Args:
            state: Current wizard state.

        Returns:
            Wizard metadata dict with progress, stage info, etc.
        """
        return self._build_wizard_metadata(state)

    async def advance(
        self,
        user_input: dict[str, Any] | str,
        state: WizardState,
        *,
        navigation: str | None = None,
        llm: Any | None = None,
    ) -> WizardAdvanceResult:
        """Advance the wizard one step without DynaBot infrastructure.

        This is the non-conversational counterpart to ``generate()``.  It
        performs the same FSM operations and hook lifecycle but without
        conversation storage or message formatting.

        The caller manages state persistence — pass in the current state,
        receive the updated state in the result, and persist it however
        you choose (:meth:`serialize_state`).

        Memory banks and the artifact belong to the state: the call opens the
        ones it carries, or fresh ones for a state that has none yet, and
        writes them back to ``state.banks`` / ``state.artifact`` before it
        returns. One strategy can therefore step many users' states, at the
        same time or one after another.

        Args:
            user_input: Either a ``dict`` of pre-extracted structured data
                (merged directly into ``state.data``), or a ``str`` of raw
                user text that triggers the extraction pipeline (extract,
                normalize, merge, defaults, derivations, recovery).
            state: Current wizard state.  Mutated in place and also returned
                in the result for convenience.
            navigation: Optional navigation command.  One of:

                - ``"back"`` — go to previous stage
                - ``"skip"`` — skip current stage (must be skippable)
                - ``"restart"`` — reset to initial state

            llm: LLM provider for extraction.  Required when
                ``user_input`` is a ``str``.  Ignored when ``user_input``
                is a ``dict``.

        Returns:
            :class:`WizardAdvanceResult` with updated state, current stage
            info, and completion status.  When ``user_input`` was a ``str``,
            the result also includes ``extraction`` and ``missing_fields``.

        Note:
            ``confirm_first_render`` and ``confirm_on_new_data`` are
            **not evaluated** in this path — confirmations are a
            conversational concept handled by ``process_input`` /
            ``generate()``.  However, the stage snapshot IS updated
            (via :meth:`_prepare_transition`) so that a subsequent
            conversational flow on the same state sees an accurate
            baseline for diff comparisons.

        Raises:
            ValueError: If ``user_input`` is a ``str``, ``llm`` is
                ``None``, and no ``navigation`` command is provided.

        Example::

            # Pre-extracted input (existing behavior)
            result = await reasoning.advance(
                user_input={"name": "Alice"},
                state=state,
            )

            # Raw text input with extraction
            result = await reasoning.advance(
                user_input="My name is Alice",
                state=state,
                llm=provider,
            )
            if result.missing_fields:
                logger.info("Still need: %s", result.missing_fields)

        Note:
            ``on_turn_end`` fires from this method with
            ``reason="advance"`` and ``manager=None``. The
            non-conversational API has no ``ConversationManager``
            to bind; observability / audit consumers that rely on
            ``event["manager"]`` should filter on ``reason`` or
            check for ``manager`` presence. Stage-lifecycle hooks
            (``on_enter`` / ``on_exit``) continue to fire on their
            own surface, distinct from the turn-lifecycle surface.
        """
        if isinstance(user_input, str) and llm is None and navigation is None:
            raise ValueError(
                "llm parameter is required when user_input is a string "
                "and no navigation command is provided"
            )

        async with self._state_banks(state):
            return await self._advance(user_input, state, navigation=navigation, llm=llm)

    async def _advance(
        self,
        user_input: dict[str, Any] | str,
        state: WizardState,
        *,
        navigation: str | None,
        llm: Any | None,
    ) -> WizardAdvanceResult:
        """:meth:`advance`, with the banks *state* carries in use."""
        self._clear_per_turn_keys(state)

        # The caller keeps one state across calls, and each call is a turn
        state.fsm_position = None

        from_stage = state.current_stage
        pipeline_result: ExtractionPipelineResult | None = None

        # Handle navigation
        auto_advance_messages: list[str] = []
        if navigation == "back":
            transitioned = await self._navigator.navigate_back(state)
        elif navigation == "skip":
            transitioned, auto_advance_messages = await self._navigator.navigate_skip(
                state,
            )
        elif navigation == "restart":
            await self._navigator.navigate_restart(state)
            transitioned = state.current_stage != from_stage
        else:
            stage = self._subflows.stage_for_state(state)

            # The string/dict distinction *is* the mode: a string is raw
            # user text to extract from, a dict is data to merge directly.
            # Testing it inline rather than through a captured boolean keeps
            # that correlation visible to the reader and the type checker.
            if isinstance(user_input, str):
                # Extraction mode: run the full pipeline
                pipeline_result = await self._extraction.run_extraction_pipeline(
                    user_input,
                    stage,
                    state,
                    llm,
                )
            else:
                # Dict mode: direct merge (existing behavior)
                state.data.update(user_input)

            # Exit hook
            if self._hooks:
                await self._hooks.trigger_exit(state.current_stage, state.data)
            update_stage_exit_tasks(state, state.current_stage)

            # Pre-transition preparation, then the subflow guard: the same
            # shared sequence _finalize_preamble runs.  This path had the
            # preparation and not the guard, so it could be carried *out*
            # of a subflow -- should_pop reaches it through the shared
            # post-transition sequence -- that it had no way to enter.
            raw_message = user_input if isinstance(user_input, str) else ""
            subflow_config = await self._prepare_and_route(stage, state, raw_message)

            if subflow_config and self._subflows.handle_push(state, subflow_config, raw_message):
                # A push replaces the stage, the data and the active FSM.
                # The FSM step and the post-transition sequence belong to
                # the transition that did not happen; _finalize_preamble
                # returns at this point for the same reason.
                transitioned = state.current_stage != from_stage
            else:
                # Execute FSM step (shared method)
                await self._execute_fsm_step(state, llm=llm)

                transitioned = state.current_stage != from_stage

                # Post-transition sequence: auto-save, re-extraction,
                # lifecycle (shared method — see also _finalize_preamble()).
                # A dict user_input was merged directly, so there is no raw
                # text to re-extract from and re-extraction is skipped.
                auto_advance_messages = await self._run_post_transition_sequence(
                    state,
                    from_stage,
                    user_input if isinstance(user_input, str) else None,
                    llm=llm,
                )

        # Build result.  Every field below that describes the stage is read
        # out of `metadata` rather than derived a second time: this method
        # used to render `stage_prompt` and `suggestions` again from
        # `active_fsm.current_metadata`, three lines after building the dict
        # that already held both. Inside a turn the two agreed, so the copy
        # cost nothing and proved nothing -- but it read the FSM's live
        # position where the builder reads the state, which is the pair that
        # drifted everywhere else it was written twice.
        metadata = self._build_wizard_metadata(state)
        stage_meta = self._subflows.stage_for_state(state)

        advance_result = WizardAdvanceResult(
            state=state,
            stage_name=state.current_stage,
            stage_prompt=metadata["stage_prompt"],
            stage_schema=StageSchema.from_stage(stage_meta).raw or None,
            suggestions=metadata["suggestions"],
            can_skip=metadata["can_skip"],
            can_go_back=metadata["can_go_back"],
            completed=state.completed,
            transitioned=transitioned,
            from_stage=from_stage if transitioned else None,
            auto_advance_messages=auto_advance_messages,
            metadata=metadata,
            extraction=(pipeline_result.extraction if pipeline_result else None),
            missing_fields=(pipeline_result.missing_fields if pipeline_result else None),
            changed_fields=(pipeline_result.new_data_keys if pipeline_result else None),
        )

        # Fire turn-lifecycle ``on_turn_end`` on the non-conversational
        # advance path. ``manager`` is ``None`` (this API has no
        # ConversationManager); consumers depending on the manager
        # filter on ``reason`` or check for presence.
        await self._fire_turn_end_hook(
            None,
            state,
            reason="advance",
        )

        return advance_result

    # =========================================================================
    # Public turn-lifecycle hook registration
    # =========================================================================
    #
    # Runtime-attach surface for ``on_turn_start`` / ``on_turn_end``
    # callbacks. Pairs with the private ``_fire_turn_start_hook`` /
    # ``_fire_turn_end_hook`` triggers. Lazy-creates a :class:`WizardHooks`
    # if none was supplied at construction, so consumers (and tests) can
    # attach turn hooks without re-wiring construction.
    #
    # The full :class:`WizardHooks` surface (``on_enter`` / ``on_exit`` /
    # ``on_complete`` / ``on_restart`` / ``on_error``) is reachable via
    # the construction-time ``hooks=`` parameter; runtime-attach for those
    # is intentionally NOT exposed here (they belong at construction time
    # alongside the wizard's other immutable configuration).

    def add_turn_start_hook(
        self,
        callback: TurnHookCallback,
        *,
        stage: str | None = None,
    ) -> None:
        """Register an ``on_turn_start`` callback at runtime.

        Lazy-creates the embedded :class:`WizardHooks` if none was
        supplied at construction. Delegates to
        :meth:`WizardHooks.on_turn_start`.

        Args:
            callback: ``(event: dict[str, Any])`` — sync or async.
                See :mod:`dataknobs_bots.reasoning.lifecycle` for the
                canonical event-payload keys.
            stage: Optional stage name to limit the hook to.
        """
        if self._hooks is None:
            self._hooks = WizardHooks()
        self._hooks.on_turn_start(callback, stage=stage)

    def add_turn_end_hook(
        self,
        callback: TurnHookCallback,
        *,
        stage: str | None = None,
    ) -> None:
        """Register an ``on_turn_end`` callback at runtime.

        Symmetric to :meth:`add_turn_start_hook`. Lazy-creates the
        embedded :class:`WizardHooks` if none was supplied at
        construction. Delegates to :meth:`WizardHooks.on_turn_end`.

        Args:
            callback: ``(event: dict[str, Any])`` — sync or async.
                See :mod:`dataknobs_bots.reasoning.lifecycle` for the
                canonical event-payload keys.
            stage: Optional stage name to limit the hook to.
        """
        if self._hooks is None:
            self._hooks = WizardHooks()
        self._hooks.on_turn_end(callback, stage=stage)

    def _maybe_register_inbox_hook(self) -> None:
        """Auto-register the manager-metadata inbox bridge as an
        ``on_turn_start`` hook when configured.

        No-op when ``manager_metadata_inbox_key`` is ``None``.  Creates
        a :class:`WizardHooks` if none was supplied so the inbox knob
        works standalone (without forcing the consumer to also wire
        up a hooks block).
        """
        inbox_key = self.config.manager_metadata_inbox_key
        if inbox_key is None:
            return

        from .wizard_hooks import WizardHooks
        from .wizard_inbox import make_metadata_inbox_hook

        if self._hooks is None:
            self._hooks = WizardHooks()

        inbox_keys: list[str] = [inbox_key] if isinstance(inbox_key, str) else list(inbox_key)
        inbox_hook = make_metadata_inbox_hook(
            inbox_keys=inbox_keys,
            merge_fn=self.config.inbox_merge_fn,
        )
        self._hooks.on_turn_start(inbox_hook)

    async def _fire_turn_start_hook(
        self,
        manager: Any,
        wizard_state: WizardState,
        *,
        reason: str = "normal",
        **extra: Any,
    ) -> None:
        """Fire ``on_turn_start`` hooks for the current turn.

        Single canonical fire-point shared by :meth:`begin_turn` and
        :meth:`greet`. Builds the opaque event payload
        (``stage`` / ``phase`` / ``reason`` / ``manager`` / ``state`` +
        any caller-supplied ``extra``) and dispatches to
        :meth:`WizardHooks.trigger_turn_start`. Resolves the active
        subflow FSM so a turn that starts in a pushed subflow reports
        the subflow's stage name. No-op when no hooks are configured.

        Args:
            manager: The conversation manager (or ``None`` for the
                non-conversational :meth:`advance` API).
            wizard_state: The current wizard state.
            reason: Discriminator key (default ``"normal"``).
            **extra: Additional keys merged into the event payload.
                Caller-supplied keys override defaults; ``stage`` /
                ``phase`` are always set by this helper.
        """
        if self._hooks is None:
            return
        event: dict[str, Any] = {
            "reason": reason,
            "manager": manager,
            "state": wizard_state,
            **extra,
            "stage": wizard_state.current_stage,
            "phase": "start",
        }
        await self._hooks.trigger_turn_start(event)

    async def _apply_lifecycle_signals(
        self,
        wizard_state: WizardState,
        manager: Any,
        llm: Any,
        user_message: str,
        tools: list[Any] | None,
        *,
        reply_on_restart: bool,
    ) -> Any | None:
        """Apply what the lifecycle tools asked of the wizard this turn.

        Every stage reply of a turn records ``complete_wizard`` and
        ``restart_wizard`` requests into the turn's
        :attr:`WizardState.lifecycle_signals`; this applies them, once, at
        each way a turn ends: :meth:`finalize_turn`,
        :meth:`stream_finalize_turn` and every early return. So a request
        made in a reply before ``finalize_turn`` (a clarification, a help
        reply, an amendment) is applied in the turn it was made, as one
        made in the stage's own reply is.

        A restart takes priority over a completion: it clears the state a
        completion would mark. A completion of a wizard already completed
        is not applied again. The restarted first stage's reply runs its
        own tool calls, so what it requests is applied in turn, without a
        reply of its own: a restart it asks for clears the state again and
        cannot recur.

        Args:
            wizard_state: The turn's wizard state.
            manager: ConversationManager instance.
            llm: LLM provider instance.
            user_message: The turn's user message.
            tools: The turn's tools, offered by the restarted first
                stage's reply as its ``tools:`` list names them.
            reply_on_restart: Make the restarted first stage's reply, to
                replace the turn's; ``False`` when the turn's reply has
                already been streamed and cannot be replaced.

        Returns:
            The restarted first stage's reply when a restart was applied
            with *reply_on_restart*, else ``None``.
        """
        signals = wizard_state.lifecycle_signals
        wizard_state.lifecycle_signals = LifecycleSignals()
        if signals.restart_requested:
            logger.info("Wizard restart signaled by restart_wizard tool")
            if reply_on_restart:
                restarted = await self._navigator.execute_restart(
                    user_message,
                    wizard_state,
                    manager,
                    llm,
                    tools,
                )
                await self._apply_lifecycle_signals(
                    wizard_state,
                    manager,
                    llm,
                    user_message,
                    tools,
                    reply_on_restart=False,
                )
                return restarted
            await self._navigator.restart_cleanup(wizard_state, user_message)
            return None
        if signals.completion_requested and not wizard_state.completed:
            wizard_state.completed = True
            summary = signals.completion_summary
            if summary:
                logger.info("Wizard completion signaled by complete_wizard tool: %s", summary)
                wizard_state.data["_completion_summary"] = summary
            else:
                logger.info("Wizard completion signaled by complete_wizard tool")
            if self._hooks:
                await self._hooks.trigger_complete(wizard_state.data)
        return None

    async def _end_turn_early(
        self,
        manager: Any,
        llm: Any,
        wizard_state: WizardState,
        user_message: str,
        response: Any,
        tools: list[Any] | None,
        *,
        reason: str,
    ) -> Any:
        """End a turn whose reply was made before ``finalize_turn``.

        The one exit of :meth:`begin_turn` and :meth:`process_input` for an
        early reply, and of :meth:`greet`, which has no ``finalize_turn``:
        applies the turn's lifecycle requests, saves the state, and fires
        ``on_turn_end`` with *reason*.

        Args:
            manager: ConversationManager instance.
            llm: LLM provider instance.
            wizard_state: The turn's wizard state.
            user_message: The turn's user message.
            response: The early reply.
            tools: The turn's tools, for a restart's reply.
            reason: The ``on_turn_end`` discriminator for this exit.

        Returns:
            The turn's reply: *response*, or the restarted first stage's
            reply when the turn asked for a restart.
        """
        restarted = await self._apply_lifecycle_signals(
            wizard_state, manager, llm, user_message, tools, reply_on_restart=True
        )
        await self._save_wizard_state(manager, wizard_state)
        await self._fire_turn_end_hook(manager, wizard_state, reason=reason)
        return response if restarted is None else restarted

    async def _fire_turn_end_hook(
        self,
        manager: Any,
        wizard_state: WizardState,
        *,
        reason: str = "normal",
        **extra: Any,
    ) -> None:
        """Fire ``on_turn_end`` hooks for the current turn.

        Single canonical fire-point shared by every turn-end exit:
        the canonical :meth:`finalize_turn` and
        :meth:`stream_finalize_turn` paths (normal + subflow-push,
        ``reason="normal"``); the seven early-return exits from
        :meth:`begin_turn` (``"amendment"`` / ``"navigation"``) and
        :meth:`process_input` (``"clarification"`` /
        ``"collection_help"`` / ``"collection_loop"`` /
        ``"confirmation"`` / ``"validation_error"``); :meth:`greet`
        (``"greet"``); the stream
        abandonment path (``"abandoned"``); and the non-conversational
        :meth:`advance` API (``"advance"``, with ``manager=None``).
        Resolves the active subflow FSM so a turn that ended deep in
        a subflow reports the subflow's stage name.

        Also releases the turn's tool runner, since the state outlives the
        turn, and stores what the hooks, or an abandoned turn, left in the
        memory banks.

        Args:
            manager: The conversation manager (or ``None`` for the
                non-conversational :meth:`advance` API).
            wizard_state: The current wizard state.
            reason: Discriminator key (default ``"normal"``).
            **extra: Additional keys merged into the event payload
                (e.g. ``state_saved=False`` from the stream-abandonment
                path). Caller-supplied keys override defaults;
                ``stage`` / ``phase`` are always set by this helper.
        """
        wizard_state.tool_runner = None
        if self._hooks is not None:
            event: dict[str, Any] = {
                "reason": reason,
                "manager": manager,
                "state": wizard_state,
                **extra,
                "stage": wizard_state.current_stage,
                "phase": "end",
            }
            await self._hooks.trigger_turn_end(event)
        try:
            await self._flush_banks()
        except Exception:
            # As for a hook that fails: the turn it follows is over
            logger.exception("Error storing what was changed in a memory bank as a turn ended")

    async def _open_turn(
        self,
        manager: Any,
        call_settings: dict[str, Any],
        tool_runner: ToolCallRunner | None,
        *,
        initial_data: dict[str, Any] | None = None,
    ) -> WizardState:
        """Open a conversational turn: the one start of :meth:`begin_turn` and :meth:`greet`.

        Restores the wizard state and gives it the turn's settings, tool
        runner and a fresh set of lifecycle requests; clears the previous
        turn's per-turn keys; merges *initial_data* (a greeting's
        ``initial_context``); publishes the state where the turn's tools
        reach it; and fires ``on_turn_start``.

        The hook fires last: after the per-turn key clear, so a hook that
        re-populates an ephemeral key is not wiped, and after the state is
        published, so a hook and the turn's tools see the same data.

        Args:
            manager: The turn's conversation manager.
            call_settings: The turn's settings, for every reply call.
            tool_runner: Runs the tool calls in the turn's replies.
            initial_data: Values merged into the wizard data for this turn.

        Returns:
            The turn's wizard state.
        """
        wizard_state = await self._get_wizard_state(manager)
        wizard_state.call_settings = dict(call_settings)
        wizard_state.tool_runner = tool_runner
        wizard_state.lifecycle_signals = LifecycleSignals()
        self._clear_per_turn_keys(wizard_state)
        if initial_data:
            wizard_state.data.update(initial_data)
        self._publish_live_state(manager, wizard_state)
        await self._fire_turn_start_hook(manager, wizard_state)
        return wizard_state

    def _clear_per_turn_keys(self, wizard_state: WizardState) -> None:
        """Drop the previous turn's values of the ``per_turn_keys`` setting."""
        for key in self._per_turn_keys:
            wizard_state.data.pop(key, None)
            wizard_state.transient.pop(key, None)

    def _publish_live_state(self, manager: Any, wizard_state: WizardState) -> None:
        """Publish this turn's wizard state where a tool can reach it.

        A tool reaches wizard state through ``ToolExecutionContext``, which
        without this rebuilds it from the *persisted* conversation
        metadata. That makes the tool's reads as old as the last save and
        its writes worthless, because the wizard rewrites that metadata
        from its own state when the turn is saved.

        ``collected_data`` is therefore ``wizard_state.data`` itself, not a
        copy. That is the whole point rather than an optimisation: a copy
        would fix nothing on either side -- the tool's writes would land in
        the copy and be dropped, and its reads would still miss values
        extracted later in the same turn.

        ``stage_metadata`` *is* copied, because it is the FSM's own stage
        configuration rather than turn state, and a tool has no business
        editing the wizard's definition of its stages.

        The channel is transient. ``DynaBot`` clears it beside
        ``turn_data`` in the turn's teardown -- in the ``finally`` every
        turn driver runs, not in finalization, which a stream abandoned
        part-way skips by design -- so nothing here outlives the turn or
        reaches storage.  Like ``turn_data``, it assumes one turn at a
        time against a given manager.

        Holding the dict by reference is only sound because the flow
        changes that replace collected data -- a subflow push or pop, a
        restart -- go through :meth:`WizardState.replace_data`, which
        empties and refills the dict rather than rebinding the attribute.
        They are reachable *after* this publish and *before* a tool runs:
        ``begin_turn``'s auto-restart arm is the shortest such path, and
        rebinding there used to hand the tool the answers of the run the
        user had just finished while its writes went to a dict nothing
        would read again.

        Args:
            manager: ConversationManager instance for this turn.
            wizard_state: The turn's restored wizard state.
        """
        state = getattr(manager, "state", None)
        if state is None:
            return

        state.live_wizard_state = ToolWizardState(
            current_stage=wizard_state.current_stage,
            collected_data=wizard_state.data,
            history=wizard_state.history,
            completed=wizard_state.completed,
            stage_metadata=dict(self._subflows.stage_for_state(wizard_state)),
        )

    async def _get_wizard_state(self, manager: Any) -> WizardState:
        """Get or create wizard state from conversation manager.

        Makes this manager's conversation the one served, so every downstream
        ``self._banks`` / ``self._artifact`` / ``self._catalog`` access
        resolves *this* conversation's slot — the
        primary entry every per-turn path funnels through. Ensures the
        conversation's banks are built (adopting the construction slot for the
        first conversation, building fresh otherwise). Stores the returned
        state as ``_last_wizard_state`` (per conversation) so ``close()`` can
        cancel any dangling asyncio tasks stored in ephemeral keys.

        What a task serves is its own across ``await`` boundaries
        (:meth:`_serving`), so a turn of another conversation may run while
        this one's records are read.

        Args:
            manager: ConversationManager instance

        Returns:
            WizardState instance
        """
        self._served = _Serving(_conversation_key(manager), running=self._served.running)
        wizard_data = manager.metadata.get("wizard", {})
        await self._open_slot(wizard_data)
        state = self._read_wizard_state(manager)
        self._last_wizard_state = state
        return state

    def _read_wizard_state(self, manager: Any) -> WizardState:
        """The conversation's state as last saved, or a new one.

        Reads only: the banks and the turn in progress are left as they are,
        so :meth:`get_state_snapshot` can be called during one.

        Args:
            manager: ConversationManager instance

        Returns:
            A ``WizardState`` of its own, sharing nothing with the metadata.
        """
        wizard_data = manager.metadata.get("wizard", {})
        if wizard_data.get("fsm_state"):
            fsm_state = wizard_data["fsm_state"]
            # Restore transitions from serialized data
            transitions = [TransitionRecord.from_dict(t) for t in fsm_state.get("transitions", [])]
            # Restore tasks from serialized data
            tasks_data = fsm_state.get("tasks", {})
            tasks = WizardTaskList.from_dict(tasks_data) if tasks_data else WizardTaskList()
            # Restore subflow stack from serialized data
            subflow_stack = [
                SubflowContext.from_dict(s) for s in fsm_state.get("subflow_stack", [])
            ]
            return WizardState(
                current_stage=fsm_state.get("current_stage", self._fsm.start_stage),
                data=copy.deepcopy(fsm_state.get("data", {})),
                history=list(fsm_state.get("history", [])),
                completed=fsm_state.get("completed", False),
                clarification_attempts=fsm_state.get("clarification_attempts", 0),
                transitions=transitions,
                stage_entry_time=fsm_state.get("stage_entry_time", time.time()),
                tasks=tasks,
                subflow_stack=subflow_stack,
                skip_extraction=fsm_state.get("skip_extraction", False),
            )

        # Initialize new wizard state with tasks from config
        start_stage = self._fsm.start_stage
        initial_tasks = build_initial_tasks(self._fsm.stages)

        # Inject initial data from reasoning config (e.g., quiz_bank_ids).
        # These are set at bot creation time and available to all transforms.
        initial_data: dict[str, Any] = dict(self._initial_data)

        # Inject wizard settings into initial data so transforms can access them.
        # output_paths provides configurable file output locations.
        output_paths = self._fsm.settings.get("output_paths")
        if output_paths:
            initial_data["_output_paths"] = dict(output_paths)

        return WizardState(
            current_stage=start_stage,
            data=initial_data,
            history=[start_stage],
            stage_entry_time=time.time(),
            tasks=initial_tasks,
        )

    @staticmethod
    def _state_for_snapshot(fsm_state: Mapping[str, Any]) -> WizardState:
        """Rebuild just enough ``WizardState`` to describe a stored snapshot.

        Only the fields :meth:`_build_wizard_metadata` reads are restored.
        ``transitions`` and ``tasks`` are deliberately left empty: they cost
        a nested parse and nothing derived from the stage consults them.

        ``subflow_stack`` is parsed exactly as ``_get_wizard_state`` parses
        it, from the same stored dict -- a snapshot this could not read is
        one the next turn could not read either, so this adds no failure
        mode that is not already a turn away.

        Args:
            fsm_state: A stored ``fsm_state``, as ``WizardState.prepare_save``
                wrote it.

        Returns:
            A state carrying the snapshot's stage, history, data and
            subflow stack.
        """
        return WizardState(
            # An empty stage is not invented: it is what a snapshot missing
            # the key already produced here, and every derived field
            # degrades gracefully on an unknown stage rather than raising
            # during an undo.
            current_stage=fsm_state.get("current_stage") or "",
            data=dict(fsm_state.get("data", {})),
            history=list(fsm_state.get("history", [])),
            completed=bool(fsm_state.get("completed", False)),
            subflow_stack=[SubflowContext.from_dict(s) for s in fsm_state.get("subflow_stack", [])],
        )

    def _fsm_for_state(self, state: WizardState) -> WizardFSM:
        """The FSM that owns the stage ``state`` is at.

        The rule itself lives on :class:`SubflowManager`, which owns the
        stack: this class and ``WizardNavigator`` both need it, and two
        implementations of one rule is the shape that produced the defect
        it exists to prevent.

        Args:
            state: Wizard state naming the subflow stack, if any.

        Returns:
            The subflow's FSM when a subflow is on the stack and resolvable,
            otherwise the main FSM.
        """
        return self._subflows.fsm_for_state(state)

    def _build_wizard_metadata(self, state: WizardState) -> dict[str, Any]:
        """The canonical wizard metadata: a function of ``state`` and nothing else.

        The single writer.  Persistence (``_save_wizard_state``), response
        decoration (``_add_wizard_metadata``), the non-conversational
        :meth:`advance` result and :meth:`restore_from_checkpoint` all build
        from here, so none of them can disagree with another about what a
        stage implies.

        There used to be two, split on "the stage-derived fields" versus
        "the rendered material, which a restore has no need of".  Restore
        called only the first, so anything on the far side of that line went
        on describing the stage just undone.  The line moved twice under
        review -- ``subflow_stage``, then ``suggestions``, both rendered *and*
        stage-derived *and* read back by ``normalize_wizard_state`` -- until
        nothing was left on the near side but ``stage_mode``.  A boundary
        that has to be redrawn every time someone checks it is not a
        boundary, so it is gone.

        Two properties hold this together, and the guards in
        ``test_checkpoint_methods.py`` pin both:

        * **Every key is written on every call**, ``subflow_stage`` as
          ``None`` outside a subflow.  Restore ``update()``s onto the
          previous turn's dict, and ``update()`` cannot clear a key this
          method declines to emit.  A conditional key also makes absence
          ambiguous between "not in a subflow" and "nobody wrote this",
          which is a distinction the reader cannot make and so gets wrong.
        * **Every lookup passes its stage explicitly.**  The FSM is shared
          by every conversation and keeps no turn's position, so only the
          state can say which stage is meant.

        A field that must *not* follow the stage does not belong here — but
        there is no such field today, and adding one means answering what a
        restore should do with it, rather than inheriting an answer.

        When inside a subflow, ``stage_index``, ``total_stages``, and
        ``progress`` report **main-flow** progress so the UI can render an
        accurate overall indicator; the subflow's own stage is reported
        separately as ``subflow_stage``.

        Args:
            state: Wizard state to describe.

        Returns:
            The canonical wizard metadata dict.
        """
        active_fsm = self._fsm_for_state(state)
        stage = state.current_stage
        stage_meta = active_fsm.stage_metadata_for(stage)

        # Always report main-flow progress for the roadmap / breadcrumb.
        # During a subflow the "effective" main-flow stage is the parent
        # stage that pushed it.
        effective_main_stage = (
            state.subflow_stack[-1].parent_stage if state.subflow_stack else stage
        )
        position = stage_position(self._fsm.stage_names, effective_main_stage)

        subflow_stage = (
            {"name": stage, "label": stage_meta.get("label", stage)}
            if state.subflow_stack
            else None
        )

        can_skip = active_fsm.can_skip(stage)
        can_go_back = active_fsm.can_go_back(stage) and len(state.history) > 1
        raw_prompt = active_fsm.get_stage_prompt(stage)

        return {
            "current_stage": stage,
            "stage_index": position.index,
            "total_stages": position.total,
            "progress": position.progress,
            "progress_percent": position.progress * 100,
            "completed": state.completed,
            "data": sanitize_for_json({**state.data, **state.transient}),
            "history": state.history,
            "can_skip": can_skip,
            "can_go_back": can_go_back,
            "stages": self._response.build_stages_roadmap(state),
            "subflow_stage": subflow_stage,
            "suggestions": self._response.render_suggestions(
                active_fsm.get_stage_suggestions(stage), state, stage_meta
            ),
            "stage_prompt": self._renderer.render(
                raw_prompt,
                stage_meta,
                state,
                extra_context={"can_skip": can_skip, "can_go_back": can_go_back},
                fallback=raw_prompt,
            ),
            "stage_mode": stage_meta.get("mode") or "structured",
        }

    async def _save_wizard_state(self, manager: Any, state: WizardState) -> None:
        """Save wizard state to conversation manager.

        Partitions ``state.data`` into persistent and transient parts before
        persisting (``WizardState.prepare_save``).  Only persistent data is
        written, to ``fsm_state`` and to the conversation-level ``data``
        beside it, and the subflow frames and transition snapshots are
        stored by the same rule.
        ``_build_wizard_metadata`` is called *before* partition for the
        stage-derived fields; its ``data`` is replaced with the stored form.

        Args:
            manager: ConversationManager instance
            state: WizardState to save
        """
        # Build metadata BEFORE partition; its `data` is replaced with the
        # stored form below, since this dict is persisted. The turn's
        # response builds its own, which keeps transient keys for the UI.
        wizard_meta = self._build_wizard_metadata(state)

        self._sync_artifact(state)
        await self._flush_banks()

        # Partition and serialize in one walk: what the save does not keep
        # moves to `state.transient`, and `fsm_state` is the stored form
        # `serialize_state` returns. What gets stored, and by which rule,
        # is decided by WizardState alone rather than by a second list or
        # a second rule here. Both had drifted before: `skip_extraction`
        # was persisted by to_dict() and not here, and subflow frames and
        # transition snapshots were stored without the partition the
        # working data got, so ephemeral keys came back on a subflow pop.
        fsm_state = state.prepare_save(self._ephemeral_keys)
        wizard_meta["fsm_state"] = fsm_state
        # The conversation-level `data` beside `fsm_state` is persisted too,
        # and read ahead of it by `normalize_wizard_state`, so it is the
        # stored data rather than the response's working view, which keeps
        # transient keys for the UI. A copy, so the two stored dicts are
        # not one object a later write could change through either.
        wizard_meta["data"] = copy_structure(fsm_state["data"])
        self._store_banks(wizard_meta)
        manager.metadata["wizard"] = wizard_meta

        # Also store fsm_state on the current tree node so any node can
        # serve as an undo restoration point.  The FSM state is small
        # (stage, history, data, transitions) and fits naturally as
        # per-node metadata.  Beside it goes what an undo needs to know of
        # the banks and the artifact; the artifact's fields are in the data.
        if hasattr(manager, "state") and manager.state is not None:
            current_node = get_node_by_id(manager.state.message_tree, manager.state.current_node_id)
            if current_node is not None and hasattr(current_node, "data"):
                node_data = current_node.data
                if isinstance(node_data, ConversationNode):
                    node_data.metadata["wizard_fsm_state"] = wizard_meta["fsm_state"]
                    node_data.metadata[_BANKS_AT_NODE] = self._describe_banks()

        # Persist so conversation-level metadata is up to date in storage.
        # Without this, the metadata written by manager.complete() /
        # manager.add_message() inside _generate_stage_response would
        # snapshot the *previous* turn's wizard metadata because those
        # calls run _save_state() before we reach this point.
        if hasattr(manager, "_save_state"):
            await manager._save_state()

    # =========================================================================
    # Shared Wizard Lifecycle Methods
    # =========================================================================
    # These methods consolidate the core wizard lifecycle operations used by
    # both generate() (conversational path) and advance() (non-conversational
    # path).  Each was extracted from inline code that was duplicated across
    # generate(), WizardNavigator._execute_skip(), and WizardNavigator._execute_back().

    async def _execute_fsm_step(
        self,
        state: WizardState,
        *,
        user_message: str | None = None,
        trigger: str = "user_input",
        llm: Any | None = None,
    ) -> tuple[str, Any]:
        """Execute an FSM step with standard runtime key injection and state update.

        Injects runtime keys (``_bank_fn``, ``_message``), executes the FSM
        step, cleans up runtime keys, and updates wizard state
        (``current_stage``, ``history``, ``completed``).  Records the
        transition if the stage changed.

        Every conversation of a bot shares this strategy and its FSM, and a
        step awaits. So nothing about the step is kept on either: the
        position is the state's own (``state.fsm_position``), and the
        transform context is built by a closure over this call's ``llm`` and
        ``TurnContext``.

        This is the shared core used by ``generate()``, ``advance()``,
        ``WizardNavigator.navigate_skip()`` and the auto-advance loop.

        Args:
            state: Wizard state (mutated in place).
            user_message: Optional message for condition evaluation.
            trigger: Transition trigger label for audit trail.
            llm: LLM provider for this step's transforms (``None`` when
                no LLM is available, e.g. navigation skips).

        Returns:
            Tuple of (from_stage, step_result).
        """
        active_fsm = self._fsm_for_state(state)
        from_stage = state.current_stage
        duration_ms = (time.time() - state.stage_entry_time) * 1000

        # Inject runtime keys for condition/transform evaluation
        if user_message is not None:
            state.data["_message"] = user_message
        state.data["_bank_fn"] = self._make_bank_accessor()

        # Build per-call TurnContext — lives on the stack, not on self
        turn = TurnContext(
            message=user_message,
            bank_fn=self._make_bank_accessor(),
            intent=state.data.get("_intent"),
        )

        # Per-call closure captures local llm and turn values so that
        # concurrent FSM steps each see their own context.
        # Note: _artifact_registry and _review_executor are accessed via self
        # (not captured by value) — set once at construction, stable during FSM
        # execution. _banks is read via self as well, but resolves the active
        # conversation's slot through the task-local ``_serving_by_wizard``
        # key set at turn entry — so reading it via ``self`` (never a captured
        # local) is what keeps concurrent turns' banks isolated.
        from ..artifacts.transforms import TransformContext

        def _scoped_factory(func_context: Any) -> Any:
            return TransformContext(
                fsm_context=func_context,
                turn=turn,
                artifact_registry=self._artifact_registry,
                rubric_executor=self._review_executor,
                config={"llm": llm} if llm else {},
                banks=self._banks,
            )

        # Go on from where this turn's last step landed, so that a stage it
        # entered does not run its own transforms a second time.
        position = state.fsm_position
        if position is None or not position.is_at(active_fsm, from_stage):
            position = active_fsm.position_at(from_stage, state.data)
            state.fsm_position = position
        try:
            step_result = await position.step_async(
                state.data, transform_context_factory=_scoped_factory
            )
        except BaseException:
            # Raised or cancelled part-way: not a place to go on from.
            state.fsm_position = None
            raise
        finally:
            # Clean up runtime keys
            state.data.pop("_message", None)
            state.data.pop("_bank_fn", None)
            try:
                # Also when the step failed: what its transforms had added
                # by then was added
                await self._flush_banks()
            except BaseException:
                state.fsm_position = None
                raise

        to_stage = position.stage

        # Log transition result
        if to_stage != from_stage:
            logger.info(
                "FSM transition: '%s' -> '%s' (is_complete=%s, depth=%d)",
                from_stage,
                to_stage,
                step_result.is_complete,
                state.subflow_depth,
            )
        elif not step_result.success:
            logger.warning(
                "FSM transition transform failed at '%s': %s",
                from_stage,
                step_result.error,
            )
            state.data["_transform_error"] = step_result.error
        else:
            logger.debug(
                "FSM no transition: stayed at '%s' (is_complete=%s)",
                from_stage,
                step_result.is_complete,
            )

        # Record transition if stage changed
        if to_stage != from_stage:
            condition_expr = active_fsm.get_transition_condition(
                from_stage, to_stage, arc_name=step_result.transition
            )
            transition = create_transition_record(
                from_stage=from_stage,
                to_stage=to_stage,
                trigger=trigger,
                duration_in_stage_ms=duration_ms,
                data_snapshot=state.data.copy(),
                user_input=user_message,
                condition_evaluated=condition_expr,
                condition_result=True if condition_expr else None,
                subflow_depth=state.subflow_depth,
                transition_name=step_result.transition,
            )
            state.transitions.append(transition)
            state.stage_entry_time = time.time()

        # Update wizard state from FSM result
        state.current_stage = to_stage
        if to_stage not in state.history:
            state.history.append(to_stage)
        state.completed = step_result.is_complete

        return from_stage, step_result

    async def _run_post_transition_sequence(
        self,
        state: WizardState,
        from_stage: str,
        user_message: str | None = None,
        *,
        llm: Any | None = None,
        manager: Any | None = None,
    ) -> list[str]:
        """Run the full post-transition sequence after an FSM step.

        Consolidates auto-save, re-extraction, and lifecycle into a
        single method shared by ``_finalize_preamble()`` and
        ``advance()``.  All steps are gated on a transition having
        actually occurred (``state.current_stage != from_stage``).

        Sequence:
            1. **Artifact auto-save** — persist to catalog when
               configured.
            2. **Re-extraction** — re-extract from the user's message
               at the landing stage when ``re_extract_on_entry`` is
               configured.  Skipped when ``user_message``
               is ``None`` (greet, or dict-input in ``advance()``).
            3. **Post-transition lifecycle** — subflow pop,
               auto-advance loop, entry/completion hooks.

        Args:
            state: Wizard state (mutated in place).
            from_stage: Stage name before the FSM step.
            user_message: The user's message that triggered the
                transition.  ``None`` for greet or dict-input mode
                in ``advance()``.
            llm: LLM provider for extraction and auto-advance.
            manager: Conversation manager (``None`` in the
                ``advance()`` path).

        Returns:
            Rendered template strings collected from the stages this
            turn left: those auto-advanced through, and a subflow's
            ``is_end`` stage on the turn it is popped.  A pop can
            contribute the only entry, so a non-empty list does not
            imply an auto-advance happened.
        """
        # No transition — nothing to do
        if state.current_stage == from_stage:
            return []

        # 1. Artifact auto-save
        if (
            self._catalog
            and self._artifact
            and await self._catalog.auto_save(self._artifact) is not None
        ):
            logger.debug(
                "Auto-saved artifact on stage transition %s -> %s",
                from_stage,
                state.current_stage,
            )

        # 2. Re-extraction
        re_extracted = await self._run_post_transition_re_extraction(
            state,
            from_stage,
            user_message,
            llm=llm,
            manager=manager,
        )

        # 3. Post-transition lifecycle (subflow pop, auto-advance, hooks)
        return await self._run_post_transition_lifecycle(
            state,
            llm=llm,
            after_re_extraction=re_extracted,
        )

    async def _run_post_transition_lifecycle(
        self,
        state: WizardState,
        *,
        llm: Any | None = None,
        after_re_extraction: bool = False,
    ) -> list[str]:
        """Run post-transition lifecycle: subflow pop, auto-advance, hooks.

        Called by ``_run_post_transition_sequence()`` as the final step
        of the post-transition pipeline, after artifact auto-save and
        re-extraction.

        Args:
            state: Wizard state (mutated in place).
            llm: LLM provider for auto-advance transforms (``None``
                when no LLM is available).
            after_re_extraction: When ``True``, relax both the
                ``auto_advance`` gate (Gate 1) and the required-fields
                gate (Gate 2) on the landing stage because
                re-extraction just captured data.  Gate 3 (transition
                condition) is always enforced.

        Returns:
            The turn's collected template strings: a finished subflow's
            end stage first, then every stage auto-advance stepped past.
        """
        # Subflow pop check.  The end stage is left in this step, so its
        # template renders here or nowhere -- and ahead of the parent's
        # return render, which is what the turn goes on to produce.
        messages: list[str] = []
        ended_message = self._subflows.pop_if_ended(state)
        if ended_message:
            messages.append(ended_message)

        # Auto-advance through stages with all required fields filled
        messages.extend(
            await self._response.run_auto_advance_loop(
                state,
                self._subflows.stage_for_state(state),
                llm=llm,
                after_re_extraction=after_re_extraction,
            )
        )

        # Stage entry hook
        if self._hooks:
            await self._hooks.trigger_enter(state.current_stage, state.data)

        # Completion hook
        if state.completed and self._hooks:
            await self._hooks.trigger_complete(state.data)

        return messages

    async def _run_post_transition_re_extraction(
        self,
        state: WizardState,
        from_stage: str,
        user_message: str | None,
        *,
        llm: Any | None = None,
        manager: Any | None = None,
    ) -> bool:
        """Re-extract from the triggering message at the landing stage.

        Called by ``_run_post_transition_sequence()`` between artifact
        auto-save and the post-transition lifecycle.  This enables
        single-turn edit-back flows where a user's message contains
        data relevant to both the source and target stages.

        The stage's ``re_extract_on_entry`` field controls behavior:

        - ``True`` — extract AND relax auto-advance gates (Gate 1 and
          Gate 2) on the landing stage.  The transition condition
          (Gate 3) remains the safety boundary.
        - ``"capture_only"`` — extract but do NOT relax gates.  Data
          is captured at the landing stage, but ``auto_advance: false``
          and required-fields checks remain enforced.  Use this when
          the stage should absorb data from the transition message but
          the user must explicitly proceed (e.g., confirmation or
          review stages).
        - ``False`` / absent — no re-extraction.

        If ``state.skip_extraction`` is set (from a prior auto-advance),
        this method clears it — re-extraction supersedes the skip.  In
        the conversational path, ``process_input`` clears
        ``skip_extraction`` when the flag is set, so the clearance
        here is only reachable via ``advance()``.

        Args:
            state: Wizard state (mutated in place).
            from_stage: Stage we transitioned FROM.
            user_message: The user's message that triggered the transition.
            llm: LLM provider for extraction.
            manager: Conversation manager for extraction context.

        Returns:
            ``True`` if re-extraction ran and produced data **and** the
            mode is ``True`` (not ``"capture_only"``).  ``False``
            otherwise.
        """
        # Defensive guard — _run_post_transition_sequence() already gates
        # on this, but kept for safety if called directly in the future.
        if state.current_stage == from_stage:
            return False

        # No user message to re-extract from (e.g. greet)
        if not user_message:
            return False

        # Check if landing stage wants re-extraction.
        # Accepts ``True`` (extract + relax auto-advance gates) or
        # ``"capture_only"`` (extract but do NOT relax gates).
        # None (absent) and False both skip re-extraction.
        stage = self._subflows.stage_for_state(state)
        re_extract_mode = stage.get("re_extract_on_entry")
        if re_extract_mode is not True and re_extract_mode != "capture_only":
            return False

        # Stage has no schema — nothing to extract against
        if not stage.get("schema"):
            return False

        logger.info(
            "Re-extracting at landing stage '%s' from transition message (source: '%s')",
            stage.get("name"),
            from_stage,
        )

        # Run the full extraction pipeline against the target stage's schema
        pipeline_result = await self._extraction.run_extraction_pipeline(
            user_message,
            stage,
            state,
            llm,
            manager=manager,
        )

        # Clear skip_extraction if it was set — re-extraction just happened.
        # In the conversational path, process_input clears this flag when
        # it is set, so this branch is only reachable via advance().
        if state.skip_extraction:
            state.skip_extraction = False
            logger.debug(
                "Cleared skip_extraction after re-extraction at '%s'",
                stage.get("name"),
            )

        produced_data = bool(pipeline_result.new_data_keys)
        if produced_data:
            logger.info(
                "Re-extraction at '%s' captured %d fields: %s",
                stage.get("name"),
                len(pipeline_result.new_data_keys),
                sorted(pipeline_result.new_data_keys),
            )

        # "capture_only" mode: data is captured but auto-advance gates
        # are NOT relaxed — the stage keeps its normal gate enforcement.
        if re_extract_mode == "capture_only":
            logger.debug(
                "capture_only mode at '%s': gates not relaxed",
                stage.get("name"),
            )
            return False

        return produced_data

    # ------------------------------------------------------------------
    # Navigation delegation — thin forwards to WizardNavigator.
    # These exist so that unit tests and advance() can call navigation
    # methods via the same interface as before the navigator extraction.
    # ------------------------------------------------------------------

    async def _handle_navigation(
        self,
        message: str,
        state: WizardState,
        manager: Any,
        llm: Any,
        tools: list[Any] | None = None,
    ) -> Any | None:
        """Delegate to navigator.  See :meth:`WizardNavigator.handle_navigation`."""
        return await self._navigator.handle_navigation(message, state, manager, llm, tools)

    async def _navigate_back(
        self,
        state: WizardState,
        *,
        user_message: str | None = None,
    ) -> bool:
        """Delegate to navigator.  See :meth:`WizardNavigator.navigate_back`."""
        return await self._navigator.navigate_back(state, user_message=user_message)

    async def _navigate_skip(
        self,
        state: WizardState,
        *,
        user_message: str | None = None,
    ) -> tuple[bool, list[str]]:
        """Delegate to navigator.  See :meth:`WizardNavigator.navigate_skip`."""
        return await self._navigator.navigate_skip(state, user_message=user_message)

    async def _navigate_restart(
        self,
        state: WizardState,
        user_message: str = "",
    ) -> None:
        """Delegate to navigator.  See :meth:`WizardNavigator.navigate_restart`."""
        await self._navigator.navigate_restart(state, user_message=user_message)

    async def _restart_cleanup(
        self,
        state: WizardState,
        message: str,
        trigger: str = "restart",
    ) -> None:
        """Delegate to navigator.  See :meth:`WizardNavigator.restart_cleanup`."""
        await self._navigator.restart_cleanup(state, message, trigger=trigger)

    async def _execute_restart(
        self,
        message: str,
        state: WizardState,
        manager: Any,
        llm: Any,
        tools: list[Any] | None = None,
    ) -> Any:
        """Delegate to navigator.  See :meth:`WizardNavigator.execute_restart`."""
        return await self._navigator.execute_restart(message, state, manager, llm, tools)

    async def _branch_for_revisited_stage(
        self,
        manager: Any,
        stage_name: str,
    ) -> None:
        """Delegate to navigator.  See :meth:`WizardNavigator.branch_for_revisited_stage`."""
        await self._navigator.branch_for_revisited_stage(manager, stage_name)

    async def _detect_amendment(
        self,
        message: str,
        state: WizardState,
        llm: Any,
    ) -> dict[str, Any] | None:
        """Delegate to navigator.  See :meth:`WizardNavigator.detect_amendment`."""
        return await self._navigator.detect_amendment(message, state, llm)

    def _map_section_to_stage(self, section: str) -> str | None:
        """Delegate to navigator.  See :meth:`WizardNavigator.map_section_to_stage`."""
        return self._navigator.map_section_to_stage(section)

    @staticmethod
    def _get_last_user_message(manager: Any) -> str:
        """Delegate to responder.  See :meth:`WizardResponder._get_last_user_message`."""
        return WizardResponder._get_last_user_message(manager)

    async def _prepare_transition(
        self,
        stage: dict[str, Any],
        state: WizardState,
    ) -> None:
        """Run pre-transition preparation: derivations, transforms, snapshot.

        Shared by :meth:`_finalize_preamble` and :meth:`advance` so that
        every transition path applies the same preparation steps in the
        same order.  Adding a step here guarantees both paths get it.

        The snapshot save here is the **authoritative** save for
        ``confirm_on_new_data`` purposes.  It runs after transition
        derivations and routing transforms — capturing the full
        post-mutation state.  In the ``_finalize_preamble`` path,
        ``tool_result_mapping`` is applied before this method is
        called, so the snapshot also includes tool-written fields;
        in the ``advance()`` path, no ``tool_result_mapping`` runs.
        This supersedes any earlier snapshot saved by
        ``process_input`` during the confirmation rendering step;
        the ordering is intentional so that the next turn's diff
        reflects only genuinely new changes.

        Args:
            stage: Current stage metadata.
            state: Wizard state (mutated in place by derivations/transforms).
        """
        self._apply_transition_derivations(stage, state)
        await self._execute_routing_transforms(stage, state)
        if stage.get("confirm_on_new_data"):
            self._confirmation.save_snapshot(stage, state)

    async def _prepare_and_route(
        self,
        stage: dict[str, Any],
        state: WizardState,
        user_message: str,
    ) -> dict[str, Any] | None:
        """Prepare the transition, then decide whether a subflow is pushed.

        The whole pre-transition sequence, in one place, for the same
        reason :meth:`_prepare_transition` gives: both transition paths
        call it, so a step added here cannot reach one and miss the other.
        That is not hypothetical -- the subflow guard was the one step
        left outside, and :meth:`advance` consequently never had it.

        **The guard runs after the preparation** so that a subflow
        condition reads what every other transition condition reads.
        ``a10dbddb`` inserted the routing transforms with the comment
        *"before condition evaluation"*; a subflow guard is a condition
        evaluation, and it was already sitting above them.

        **It still runs before the FSM step**, which is what
        ``a05edd98``'s ordering was protecting.  A subflow transition
        compiles to a *self-loop* arc
        (``WizardConfigLoader._translate_transition``), so the FSM cannot
        perform the push -- and an ordinary transition declared alongside
        it would consume the turn first.

        What a guard can see follows from where this sits, and the
        boundary is worth stating because it is not the obvious one:
        extraction, tool results and ``tool_result_mapping`` all land
        before this method is called and are visible; the derivations and
        routing transforms it runs are visible from here on.

        Args:
            stage: Current stage metadata.
            state: Wizard state, mutated in place by the preparation.
            user_message: Raw user text for the guard's context, empty on
                the non-conversational path when the input was a dict.

        Returns:
            The subflow config to push, or ``None`` to transition normally.
        """
        await self._prepare_transition(stage, state)
        return self._subflows.should_push(state, user_message)

    def _apply_transition_derivations(
        self,
        stage: dict[str, Any],
        state: WizardState,
    ) -> None:
        """Apply data derivation rules from a stage's transition configs.

        Processes each transition's ``derive`` block before transition
        conditions are evaluated.  This lets transitions fill in values
        that enable their own conditions and downstream auto-advance.

        Derivation rules are key-value pairs where:
        - String values containing ``{{ }}`` are rendered as Jinja2
          templates with current wizard state data.
        - Other values (bool, int, etc.) are used as-is.

        Derived values are only set for keys not already present in
        ``state.data``, to avoid overwriting user-provided data.

        Args:
            stage: Current stage metadata (contains ``transitions`` list)
            state: Current wizard state (data is modified in-place)
        """
        transitions = stage.get("transitions", [])
        if not transitions:
            return

        collected_data = self._renderer.get_collected_data(state)

        for transition in transitions:
            derive = transition.get("derive")
            if not derive or not isinstance(derive, dict):
                continue

            for key, value in derive.items():
                # Don't overwrite existing user-provided data
                if key in state.data:
                    continue

                if isinstance(value, str) and "{{" in value:
                    try:
                        resolved = self._renderer.render_simple(
                            value,
                            collected_data,
                        )
                        # Skip empty renders (template variable was undefined)
                        if resolved.strip():
                            state.data[key] = resolved.strip()
                            logger.debug(
                                "Derived %s = %r from transition to '%s'",
                                key,
                                resolved.strip(),
                                transition.get("target", "?"),
                            )
                    except Exception as e:
                        logger.warning("Failed to derive '%s' from template: %s", key, e)
                else:
                    state.data[key] = value
                    logger.debug(
                        "Derived %s = %r (literal) from transition to '%s'",
                        key,
                        value,
                        transition.get("target", "?"),
                    )

    async def _execute_routing_transforms(
        self,
        stage: dict[str, Any],
        state: WizardState,
    ) -> None:
        """Execute routing transforms declared on a stage.

        Routing transforms run after extraction/merge/derivation but
        *before* transition condition evaluation.  They set routing
        signals in ``state.data`` (e.g. ``classified_need``) that
        transition conditions depend on.

        Declared in wizard YAML as::

            stages:
              - name: assess_needs
                routing_transforms:
                  - classify_user_need

        Each name is resolved via the FSM's function registry.
        Functions receive the wizard state data dict as the sole
        argument.  They may return an updated dict or mutate the
        dict in place and return ``None``.

        Args:
            stage: Current stage metadata.
            state: Wizard state — ``data`` may be mutated by transforms.
        """
        transform_names = stage.get("routing_transforms", [])
        if not transform_names:
            return

        active_fsm = self._fsm_for_state(state)
        for name in transform_names:
            func = active_fsm.resolve_function(name)
            if func is None:
                logger.warning(
                    "Routing transform '%s' not found in function registry for stage '%s'",
                    name,
                    stage.get("name", "?"),
                )
                continue

            try:
                result = func(state.data)
                if inspect.isawaitable(result):
                    result = await result

                # Transforms may return updated data or mutate in-place
                if isinstance(result, dict):
                    state.data.update(result)

                logger.debug(
                    "Routing transform '%s' executed for stage '%s'",
                    name,
                    stage.get("name", "?"),
                )
            except Exception as e:
                logger.warning(
                    "Routing transform '%s' failed for stage '%s': %s",
                    name,
                    stage.get("name", "?"),
                    e,
                    exc_info=True,
                )

    # ------------------------------------------------------------------
    # Response generation delegation — thin forwards to WizardResponder.
    # These exist so that unit tests can call response methods via the
    # same interface as before the responder extraction.
    # ------------------------------------------------------------------

    async def _generate_stage_response(
        self,
        manager: Any,
        llm: Any,
        stage: dict[str, Any],
        state: WizardState,
        tools: list[Any] | None,
    ) -> Any:
        """Delegate to responder.  See :meth:`WizardResponder.generate_stage_response`."""
        result = await self._response.generate_stage_response(
            manager,
            llm,
            stage,
            state,
            tools,
        )
        return result.response

    def _can_auto_advance(
        self,
        wizard_state: WizardState,
        stage: dict[str, Any],
    ) -> bool:
        """Delegate to responder.  See :meth:`WizardResponder.can_auto_advance`."""
        return self._response.can_auto_advance(wizard_state, stage)

    def _evaluate_condition(self, condition: str, data: dict[str, Any]) -> bool:
        """Delegate to responder.  See :meth:`WizardResponder.evaluate_condition`."""
        return self._response.evaluate_condition(condition, data)

    @staticmethod
    def _prepend_messages_to_response(
        response: Any,
        messages: list[str],
    ) -> None:
        """Delegate to responder.  See :meth:`WizardResponder.prepend_messages_to_response`."""
        WizardResponder.prepend_messages_to_response(response, messages)

    @staticmethod
    def _is_help_request(message: str) -> bool:
        """Delegate to responder.  See :meth:`WizardResponder.is_help_request`."""
        return WizardResponder.is_help_request(message)

    @staticmethod
    def _create_template_response(content: str) -> Any:
        """Delegate to responder.  See :meth:`WizardResponder.create_template_response`."""
        return WizardResponder.create_template_response(content)

    def _build_stage_context(
        self,
        stage: dict[str, Any],
        state: WizardState,
    ) -> str:
        """Delegate to responder.  See :meth:`WizardResponder.build_stage_context`."""
        return self._response.build_stage_context(stage, state)

    def _filter_tools_for_stage(
        self,
        stage: dict[str, Any],
        tools: list[Any] | None,
    ) -> list[Any] | None:
        """Delegate to responder.  See :meth:`WizardResponder.filter_tools_for_stage`."""
        return self._response.filter_tools_for_stage(stage, tools)

    def _add_wizard_metadata(
        self,
        response: Any,
        state: WizardState,
        stage: dict[str, Any],
    ) -> None:
        """Delegate to responder.  See :meth:`WizardResponder.add_wizard_metadata`."""
        self._response.add_wizard_metadata(response, state, stage)

    def _build_clarification_groups(
        self,
        missing_fields: set[str],
        stage: dict[str, Any],
        wizard_state: WizardState | None = None,
    ) -> list[dict[str, Any]]:
        """Delegate to responder.  See :meth:`WizardResponder._build_clarification_groups`."""
        return self._response._build_clarification_groups(
            missing_fields,
            stage,
            wizard_state,
        )

    async def _run_auto_advance_loop(
        self,
        wizard_state: WizardState,
        initial_stage: dict[str, Any],
        **kwargs: Any,
    ) -> list[str]:
        """Delegate to responder.  See :meth:`WizardResponder.run_auto_advance_loop`."""
        return await self._response.run_auto_advance_loop(
            wizard_state,
            initial_stage,
            **kwargs,
        )

    def _render_response_template(
        self,
        template_str: str,
        stage: dict[str, Any],
        state: WizardState,
        extra_context: dict[str, Any] | None = None,
    ) -> str:
        """Delegate to responder.  See :meth:`WizardResponder._render_response_template`."""
        return self._response._render_response_template(
            template_str,
            stage,
            state,
            extra_context=extra_context,
        )

    async def _generate_context_variables(
        self,
        stage: dict[str, Any],
        state: WizardState,
        llm: Any,
    ) -> dict[str, str]:
        """Delegate to responder.  See :meth:`WizardResponder._generate_context_variables`."""
        return await self._response._generate_context_variables(stage, state, llm)

    def _render_suggestions(
        self,
        suggestions: list[str],
        state: WizardState,
    ) -> list[str]:
        """Delegate to responder.  See :meth:`WizardResponder.render_suggestions`.

        Resolves the stage metadata from ``state`` rather than from the FSM's
        live position, so the delegate is correct outside a turn for the same
        reason :meth:`_build_wizard_metadata` is.
        """
        stage_meta = self._subflows.stage_for_state(state)
        return self._response.render_suggestions(suggestions, state, stage_meta)

    def _build_default_context(
        self,
        stage: dict[str, Any],
        state: WizardState,
    ) -> str:
        """Delegate to responder.  See :meth:`WizardResponder._build_default_context`."""
        return self._response._build_default_context(stage, state)

    def _render_custom_context(
        self,
        stage: dict[str, Any],
        state: WizardState,
    ) -> str:
        """Delegate to responder.  See :meth:`WizardResponder._render_custom_context`."""
        return self._response._render_custom_context(stage, state)

    def _resolve_stage_strategy(
        self,
        stage: dict[str, Any],
    ) -> ReasoningStrategy | None:
        """Delegate to responder.  See :meth:`WizardResponder._resolve_stage_strategy`."""
        return self._response._resolve_stage_strategy(stage)

    def _get_max_iterations(self, stage: dict[str, Any]) -> int:
        """Delegate to responder.  See :meth:`WizardResponder._get_max_iterations`."""
        return self._response._get_max_iterations(stage)

    def _calculate_progress(self, state: WizardState) -> float:
        """Delegate to responder.  See :meth:`WizardResponder.calculate_progress`."""
        return self._response.calculate_progress(state)

    def _build_stages_roadmap(self, state: WizardState) -> list[dict[str, str]]:
        """Delegate to responder.  See :meth:`WizardResponder.build_stages_roadmap`."""
        return self._response.build_stages_roadmap(state)

    def _build_extra_context(self) -> dict[str, Any]:
        """Delegate to responder.  See :meth:`WizardResponder._build_extra_context`."""
        return self._response._build_extra_context()

    # =========================================================================
    # Task Tracking Methods
    # =========================================================================

    # =========================================================================
    # Public State Query Methods
    # =========================================================================

    def get_state_snapshot(self, manager: Any) -> WizardStateSnapshot:
        """Get current wizard state as a read-only snapshot.

        This method provides access to wizard state without processing a message.
        Useful for UI components that need to display current state, progress,
        and available actions.

        Inside a pushed subflow the result mixes two frames of reference on
        purpose.  The stage-derived fields -- ``current_stage``, ``can_skip``,
        ``can_go_back``, ``suggestions``, ``stage_metadata`` -- describe the
        **subflow** stage the user is looking at.  Progress does not: a subflow
        is not a step of the outer flow, so ``stage_index``, ``total_stages``
        and ``stages`` stay on the main flow and report the parent stage that
        pushed the subflow.

        Args:
            manager: ConversationManager instance

        Returns:
            WizardStateSnapshot with complete state information
        """
        wizard_state = self._read_wizard_state(manager)
        stage_name = wizard_state.current_stage

        # Which FSM answers: the one that owns the stage.  Inside a push
        # the stage belongs to the subflow's FSM, and asking the main FSM
        # about a stage it does not have returns ``{}`` -- surfaced here
        # as a stage that cannot be skipped and offers no quick replies,
        # which is what a UI would then render.
        active_fsm = self._fsm_for_state(wizard_state)
        stage = active_fsm.stage_metadata_for(stage_name)

        # Progress stays main-flow.  A subflow is not a step of the outer
        # flow, so the stage to locate is the parent that pushed it --
        # the substitution ``_build_wizard_metadata`` and
        # ``build_stages_roadmap`` both make.  Without it this object
        # contradicted its own ``stages`` field, which already marks the
        # parent "current" while ``stage_index`` reported 0: a progress
        # bar that jumps back to the start whenever a subflow opens.
        effective_main_stage = (
            wizard_state.subflow_stack[-1].parent_stage
            if wizard_state.subflow_stack
            else stage_name
        )
        position = stage_position(self._fsm.stage_names, effective_main_stage)

        # Get task info
        task_list = wizard_state.tasks
        available_tasks = task_list.get_available_tasks()

        return WizardStateSnapshot(
            current_stage=stage_name,
            data=dict(wizard_state.data),
            history=list(wizard_state.history),
            transitions=list(wizard_state.transitions),
            completed=wizard_state.completed,
            snapshot_timestamp=time.time(),
            clarification_attempts=wizard_state.clarification_attempts,
            # Task info
            tasks=[t.to_dict() for t in task_list.tasks],
            pending_tasks=len(task_list.get_pending_tasks()),
            completed_tasks=len(task_list.get_completed_tasks()),
            total_tasks=len(task_list),
            available_task_ids=[t.id for t in available_tasks],
            task_progress_percent=task_list.calculate_progress(),
            # Stage info
            stage_index=position.index,
            total_stages=position.total,
            can_skip=active_fsm.can_skip(stage_name),
            can_go_back=active_fsm.can_go_back(stage_name) and len(wizard_state.history) > 1,
            # The same reader ``_build_wizard_metadata`` uses, and so the
            # same reader the other constructor of this type reaches
            # through the metadata.  Read straight off the stage dict,
            # ``suggestions`` skipped both halves of it: the templates
            # came back unrendered (a UI showed the user a raw Jinja
            # expression as a button label) and a value of the wrong
            # shape came back as itself, so a bare string became one
            # quick reply per character.
            suggestions=self._response.render_suggestions(
                active_fsm.get_stage_suggestions(stage_name),
                wizard_state,
                stage,
            ),
            stages=self._response.build_stages_roadmap(wizard_state),
            # ``stage``, resolved above from the stage name the *state*
            # reports -- the same dict ``suggestions`` is rendered
            # against, and the subflow's inside a push.
            # Copied: ``stage_metadata_for`` documents that it hands back
            # the FSM's live stage dict, and this object is read-only.
            # ``copy_structure`` rather than ``dict``: a shallow copy
            # leaves the stage's nested ``schema``/``navigation`` dicts
            # pointing at the FSM's live config, so a write through this
            # read-only object reconfigured the running wizard for every
            # later turn.  ``WizardFSM.stages`` documents that boundary
            # and tells a caller intending to edit a stage it read to
            # copy it -- this is that caller doing so.  The FSM's own
            # accessors are unchanged: they hand out the live dict, on
            # the per-turn path, deliberately.
            stage_metadata=copy_structure(stage),
        )

    @staticmethod
    def snapshot_from_metadata(
        metadata: dict[str, Any],
        stage_definitions: dict[str, Any] | list[dict[str, Any]] | None = None,
    ) -> WizardStateSnapshot | None:
        """Create snapshot from conversation manager metadata.

        This static method is useful when you have access to conversation
        metadata but not the WizardReasoning instance itself.

        The stage-derived fields -- position, roadmap, and the actions the
        stage allows -- are read from what the wizard already derived into
        the metadata, which is subflow-aware.  ``stage_definitions`` is the
        fallback for metadata written before those fields existed, or built
        by hand from ``fsm_state`` alone.

        ``stage_metadata`` is the one field this route cannot supply: the
        stage's declared configuration is not persisted into ``fsm_state``,
        so the result always carries ``{}`` there.  ``get_state_snapshot``
        is the constructor that has it.

        Args:
            metadata: Conversation manager metadata dict
            stage_definitions: Stage definitions used to derive the
                position and roadmap **when the metadata does not already
                carry them**.  Either the wizard config's ``stages`` list
                (as the example below passes) or a name-keyed dict.

        Returns:
            WizardStateSnapshot if wizard metadata exists, None otherwise

        Example:
            ```python
            # From conversation metadata
            snapshot = WizardReasoning.snapshot_from_metadata(
                manager.metadata,
                stage_definitions=wizard_config.get("stages"),
            )
            if snapshot:
                logger.info("Current stage: %s", snapshot.current_stage)
                logger.info("Progress: %s%%", snapshot.task_progress_percent)
            ```
        """
        wizard_meta = metadata.get("wizard")
        if not wizard_meta:
            return None

        fsm_state = wizard_meta.get("fsm_state", {})

        # Parse transitions
        transitions = [TransitionRecord.from_dict(t) for t in fsm_state.get("transitions", [])]

        # Parse tasks
        tasks_data = fsm_state.get("tasks", {})
        task_list = WizardTaskList.from_dict(tasks_data) if tasks_data else WizardTaskList()
        available_tasks = task_list.get_available_tasks()

        # Everything the stage decides was already derived by
        # ``_build_wizard_metadata`` and stored beside ``fsm_state`` --
        # subflow and all -- and ``normalize_wizard_state`` is the reader
        # for it.  Recomputing it here from the *main* flow's definitions
        # is how a subflow stage came back as index 0 with nothing marked
        # current, and ``can_skip``, ``can_go_back`` and ``suggestions``
        # were not recomputed at all: they were never passed to the
        # constructor, so they took the dataclass defaults in every flow.
        #
        # Imported inside the method for the reason the
        # ``PROVIDER_ROLE_EXTRACTION`` imports above are: reasoning sits
        # below the bot layer and must not import it at module scope.
        from dataknobs_bots.bot.base import normalize_wizard_state

        normalized = normalize_wizard_state(wizard_meta)
        current_stage = normalized["current_stage"] or "unknown"

        # ``data`` and ``history`` are read from ``fsm_state``, as
        # ``get_state_snapshot`` reads them, so the two constructors of
        # this type take them from the same record.  The save writes
        # ``wizard_meta["data"]`` as a copy of ``fsm_state["data"]``, so
        # the normalized ``data`` holds the same keys.
        # Copied, as the sibling constructor copies them.  These are the
        # live objects inside ``manager.metadata``: handed out by
        # reference, a consumer appending to ``snapshot.history`` --
        # which the type documents as read-only -- rewrote persisted
        # wizard state.
        # Structural, not shallow.  ``dict()`` isolates only the top
        # level, so a nested collected value stayed the object inside
        # ``manager.metadata`` and a consumer writing into it rewrote
        # persisted wizard state.  ``_get_wizard_state`` already copies
        # this dict in depth on the way out of metadata; this is the
        # same rule on the other route out.  ``history`` is a list of
        # strings, where a shallow copy is already a full one.
        data = copy_structure(fsm_state.get("data", {}))
        history = list(fsm_state.get("history", []))

        if "stage_index" in wizard_meta:
            stage_index = normalized["stage_index"]
            total_stages = normalized["total_stages"]
            stages = list(normalized["stages"])
        else:
            # Metadata predating the derived fields, or hand-built from
            # ``fsm_state``: the caller's definitions are all there is.
            # Both shapes are unfolded once, into (name, label) pairs, and
            # the position and the roadmap are read off the same list --
            # the dict/list branch used to be written twice, once for
            # each, which is two chances to disagree about what a
            # definition is called.
            pairs: list[tuple[str, str]] = []
            if isinstance(stage_definitions, dict):
                pairs = [
                    (name, meta.get("label", name) if isinstance(meta, dict) else name)
                    for name, meta in stage_definitions.items()
                ]
            elif isinstance(stage_definitions, list):
                pairs = [
                    (s.get("name", ""), s.get("label", s.get("name", "")))
                    for s in stage_definitions
                ]

            position = stage_position([name for name, _ in pairs], current_stage)
            stage_index = position.index
            total_stages = position.total

            history_set = set(history)
            stages = [
                {
                    "name": name,
                    "label": label,
                    "status": (
                        "current"
                        if name == current_stage
                        else "completed"
                        if name in history_set
                        else "pending"
                    ),
                }
                for name, label in pairs
            ]

        return WizardStateSnapshot(
            current_stage=current_stage,
            data=data,
            history=history,
            transitions=transitions,
            completed=fsm_state.get("completed", False),
            snapshot_timestamp=time.time(),
            clarification_attempts=fsm_state.get("clarification_attempts", 0),
            tasks=[t.to_dict() for t in task_list.tasks],
            pending_tasks=len(task_list.get_pending_tasks()),
            completed_tasks=len(task_list.get_completed_tasks()),
            total_tasks=len(task_list),
            available_task_ids=[t.id for t in available_tasks],
            task_progress_percent=task_list.calculate_progress(),
            stage_index=stage_index,
            total_stages=total_stages,
            can_skip=normalized["can_skip"],
            can_go_back=normalized["can_go_back"],
            # Owned, not aliased -- but the copy is in
            # ``normalize_wizard_state``, which is where the metadata is
            # read.  Both of its consumers hand the result to someone who
            # may write into it, so copying at one of them would have left
            # the other exposed.  Do not "simplify" that away: the tests
            # for it observe the effect from here.
            suggestions=normalized["suggestions"],
            stages=stages,
            # ``stage_metadata`` is deliberately not passed, and this is
            # the one field where the two constructors of this type do
            # not agree.  It is not written into ``fsm_state``, so there
            # is nothing here to read -- the live publisher is its only
            # holder.  ``stage_definitions`` is not a substitute: it is
            # the *main* flow's declarations, so inside a push it
            # describes a different stage than ``current_stage``, and it
            # is optional besides.  Empty is the honest answer, and the
            # same one ``ToolWizardState.from_manager_metadata`` gives
            # for the same reason.
        )
