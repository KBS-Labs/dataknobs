# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Wizard data types, value objects, and module-level constants.

This module contains all data types, constants, and standalone helper
functions used across the wizard reasoning subsystem.  Extracted from
``wizard.py`` to reduce monolith size and provide clean import paths.

Types defined here:
- :class:`TurnContext` — per-turn transient values
- :class:`WizardStageContext` — stage-level context snapshot
- :class:`SubflowContext` — nested subflow parent state
- :class:`WizardState` — central persistent state object
- :class:`WizardDataPartition` — a data dict split by what its save keeps,
  as :func:`partition_wizard_data` returns it, the one rule every stored
  data dict of a :class:`WizardState` goes through
- :class:`WizardAdvanceResult` — return type for ``advance()``
- :class:`ExtractionPipelineResult` — return type for extraction pipeline
- :class:`ConfirmationEvaluation` — result from confirmation evaluator
- :class:`ToolResultMappingEntry` — single tool-to-state mapping from stage config
- :class:`WizardTurnHandle` — wizard-specific turn handle for phased protocol
- :class:`RecoveryResult` — typed result from recovery strategies
- :class:`StagePosition` — a stage's index/total/progress in the flow
- :class:`StageSchema` — JSON Schema wrapper for stage fields
- :class:`NavigationCommandConfig` — single navigation command config
- :class:`NavigationConfig` — full navigation configuration
- :class:`FinalizePreambleResult` — return type from ``_finalize_preamble``
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, NamedTuple

from dataknobs_common.copying import copy_structure
from dataknobs_common.exceptions import ConfigurationError, _written_by_dataknobs
from dataknobs_common.imports import resolve_class
from dataknobs_common.serialization import (
    sanitize_and_report,
    sanitize_for_json,
    validate_json_safe,
)
from dataknobs_common.structured_config import StructuredConfig

from .base import StrategyCapabilities, TurnHandle
from .observability import TransitionRecord, WizardTaskList
from .wizard_grounding import MergeFilter
from .wizard_utils import word_in_text

if TYPE_CHECKING:
    from .base import ToolCallRunner
    from .wizard_fsm import FSMPosition, WizardFSM

logger = logging.getLogger(__name__)


# =========================================================================
# Constants
# =========================================================================

# Framework-level keys that are always transient (non-persistent).
# These are either non-serializable runtime objects or ephemeral per-step
# data that should never reach persistent storage.
DEFAULT_EPHEMERAL_KEYS: frozenset[str] = frozenset(
    {
        "_corpus",  # Live ArtifactCorpus (non-serializable)
        "_message",  # Per-step raw user message (already popped)
        "_intent",  # Per-step intent detection result
        "_transform_error",  # Per-step error (may be Exception)
        "_bank_fn",  # Per-step bank accessor (non-serializable callable)
    }
)

#: How many of a value's problems the transient-routing warning names. The
#: list grows with the value (one entry per live handle in a list of them)
#: and is logged on every save, so the rest are counted rather than listed.
_PROBLEMS_LOGGED = 3


class WizardDataPartition(NamedTuple):
    """A wizard data dict split by what its save keeps.

    Attributes:
        persistent: The values the save keeps, as they are.
        transient: The values it does not: ephemeral keys, and values it
            would have to drop part of.
        saved: The persistent values as the save writes them, with the
            same keys as *persistent*.
    """

    persistent: dict[str, Any]
    transient: dict[str, Any]
    saved: dict[str, Any]


def partition_wizard_data(
    data: Mapping[str, Any],
    ephemeral_keys: AbstractSet[str],
    *,
    where: str = "data",
    reported: set[str] | None = None,
) -> WizardDataPartition:
    """Split a wizard data dict into what its save keeps and what it does not.

    The one rule for every data dict the wizard's state stores: its working
    data, each subflow frame's ``parent_data``, and each transition's
    ``data_snapshot``.

    Keys in *ephemeral_keys* are transient. Every other key's value is
    walked once by ``sanitize_and_report``. A value the walk would drop
    part of (a live object, a ``to_dict()`` that raises, a dict key JSON
    cannot write, a value that holds itself) is transient whole, and
    logged as a warning naming the first few things found and how many
    more there were. Any other value is persistent, and its converted
    form is what the save writes: an ``Enum`` as its value, an object as
    its ``to_dict()``, a NaN as ``None``, a ``datetime`` as its ISO text.

    The check is per top-level key, so one live object anywhere in a value
    keeps that whole key out of storage. A NaN does not, being converted
    rather than dropped, so a sparse record is saved with its other values.

    Args:
        data: The dict to split. Not modified.
        ephemeral_keys: Keys that are never stored.
        where: What *data* is, for the log message.
        reported: Keys already reported during one serialization, shared
            across the data dicts it stores. A key in it is logged at
            DEBUG rather than warned again, and each key warned about here
            is added to it, so one save warns once per key. ``None``
            warns for every key.

    Returns:
        The persistent, transient and saved parts.
    """
    persistent: dict[str, Any] = {}
    transient: dict[str, Any] = {}
    saved: dict[str, Any] = {}
    for key, value in data.items():
        if key in ephemeral_keys:
            transient[key] = value
            continue
        converted, problems = sanitize_and_report(value)
        if problems:
            repeated = reported is not None and key in reported
            log_level = logging.DEBUG if repeated else logging.WARNING
            if reported is not None:
                reported.add(key)
            if logger.isEnabledFor(log_level):
                shown = ", ".join(problems[:_PROBLEMS_LOGGED])
                more = len(problems) - _PROBLEMS_LOGGED
                logger.log(
                    log_level,
                    "Non-serializable key '%s' in %s (type=%s) kept out of storage: %s%s",
                    key,
                    where,
                    type(value).__name__,
                    shown,
                    f" (+{more} more)" if more > 0 else "",
                )
            transient[key] = value
        else:
            persistent[key] = value
            saved[key] = converted
    return WizardDataPartition(persistent, transient, saved)


def _saved_copy(
    data: Mapping[str, Any], ephemeral_keys: AbstractSet[str], where: str, reported: set[str]
) -> dict[str, Any]:
    """What the save writes for a copy of the working data.

    A subflow frame and a transition snapshot are copies of the working
    data taken earlier in the conversation. A key kept out of one is warned
    about unless the same serialization already did, in the working data or
    another copy: the copies of one value repeat its report, while a value
    that reached only a copy (pushed into a subflow frame in the turn it
    appeared) would otherwise go unreported.
    """
    return partition_wizard_data(data, ephemeral_keys, where=where, reported=reported).saved


# Extraction scope breadth ordering — used by scope escalation to
# determine whether the current scope is narrower than the target.
SCOPE_BREADTH: dict[str, int] = {
    "current_message": 0,
    "recent_messages": 1,
    "wizard_session": 2,
}

# Recovery strategy identifiers
RECOVERY_DERIVATION = "derivation"
RECOVERY_SCOPE_ESCALATION = "scope_escalation"
RECOVERY_FOCUSED_RETRY = "focused_retry"
RECOVERY_BOOLEAN = "boolean_recovery"
RECOVERY_CLARIFICATION = "clarification"

# Default pipeline order (when no explicit pipeline is configured).
# Each strategy only fires when required fields are still missing.
# Note: focused_retry and boolean_recovery are not in the default —
# consumers opt in by adding them to their pipeline.  focused_retry
# additionally requires focused_retry.enabled: true.
DEFAULT_RECOVERY_PIPELINE: list[str] = [
    RECOVERY_DERIVATION,
    RECOVERY_SCOPE_ESCALATION,
]

# Valid strategy names for pipeline configuration.
# Note: "clarification" is a no-op placeholder — clarification is
# handled by the confidence gate, not the pipeline engine.  Including
# it in a pipeline documents intent but doesn't change behavior.
VALID_RECOVERY_STRATEGIES: frozenset[str] = frozenset(
    {
        RECOVERY_DERIVATION,
        RECOVERY_SCOPE_ESCALATION,
        RECOVERY_FOCUSED_RETRY,
        RECOVERY_BOOLEAN,
        RECOVERY_CLARIFICATION,
    }
)

# Default signal words for boolean extraction recovery.
# Overridable per-field via x-extraction.affirmative_signals
# and x-extraction.negative_signals.
#
# The same single-token vocabularies are also published by
# :mod:`dataknobs_llm.intent.defaults` (under their public names
# ``DEFAULT_AFFIRMATIVE_SIGNALS`` / ``DEFAULT_NEGATIVE_SIGNALS``) for
# the keyword intent classifier. They are kept locally here so the
# wizard layer does not depend on the intent module — the intent
# module is a leaf consumable from non-wizard contexts. If the
# vocabularies diverge in the future (e.g. intent classification
# adopts a richer phrase list), the duplication makes that
# divergence easy.
_DEFAULT_AFFIRMATIVE_SIGNALS: frozenset[str] = frozenset(
    {
        "yes",
        "confirm",
        "save",
        "approve",
        "correct",
        "sure",
        "ok",
        "okay",
        "agreed",
        "accept",
        "absolutely",
        "definitely",
        "yep",
        "yeah",
    }
)

_DEFAULT_AFFIRMATIVE_PHRASES: tuple[str, ...] = (
    "looks good",
    "go ahead",
    "that's right",
    "sounds good",
    "i confirm",
    "let's do it",
    "let's go",
)

_DEFAULT_NEGATIVE_SIGNALS: frozenset[str] = frozenset(
    {
        "no",
        "wait",
        "stop",
        "cancel",
        "wrong",
        "redo",
        "nope",
        "nah",
        "incorrect",
    }
)

_DEFAULT_NEGATIVE_PHRASES: tuple[str, ...] = (
    "not yet",
    "hold on",
    "start over",
    "go back",
    "not right",
    "don't save",
    "i disagree",
)

# Navigation keyword defaults
DEFAULT_BACK_KEYWORDS: tuple[str, ...] = ("back", "go back", "previous")
DEFAULT_SKIP_KEYWORDS: tuple[str, ...] = ("skip", "skip this", "use default", "use defaults")
DEFAULT_RESTART_KEYWORDS: tuple[str, ...] = ("restart", "start over")


def is_keyword_list(value: Any) -> bool:
    """Whether *value* is usable as a list of matchable keywords.

    A ``str`` is rejected deliberately even though it is iterable: that
    is the whole failure this guards, since iterating one yields a
    keyword per character.

    Four things in this package are authored as a keyword list and
    *iterated* by their reader -- the three navigation commands, and the
    ``keywords`` of an intent, whether written under ``intent_confirm:``
    or in a hand-rolled ``intent_detection:`` block.  They share this
    predicate so that what the field means cannot depend on which block
    it was written in.  What they do about a bad value differs by layer
    and should: a load-time validator raises, a runtime reader takes the
    documented default and says so once.

    Args:
        value: The authored value.

    Returns:
        ``True`` when *value* is a list or tuple of strings.
    """
    return isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value)


# =========================================================================
# Dataclasses and value objects
# =========================================================================


@dataclass
class TurnContext:
    """Per-turn values that travel with the FSM step but are never persisted.

    Delivered to transforms via :class:`TransformContext.turn` through the
    ``transform_context_factory`` mechanism.  Transforms can access per-turn
    values through this context rather than reading ``state.data`` directly.
    """

    message: str | None = None
    bank_fn: Any | None = None
    intent: str | None = None
    transform_error: str | None = None
    corpus: Any | None = None


@dataclass
class WizardStageContext:
    """Context for current wizard stage.

    Contains all information needed to interact with the user
    during a specific wizard stage.

    Attributes:
        name: Stage identifier
        prompt: User-facing prompt for this stage
        schema: Optional JSON Schema for data validation
        suggestions: Quick-reply suggestions for the user
        help_text: Additional help text for users who are stuck
        can_skip: Whether this stage can be skipped
        can_go_back: Whether back navigation is allowed
        tools: List of tool names available in this stage
    """

    name: str
    prompt: str
    schema: dict[str, Any] | None = None
    suggestions: list[str] = field(default_factory=list)
    help_text: str | None = None
    can_skip: bool = False
    can_go_back: bool = True
    tools: list[str] = field(default_factory=list)


@dataclass
class SubflowContext:
    """Context for a pushed subflow.

    Stores the parent wizard state so it can be restored when the
    subflow completes.

    Attributes:
        parent_stage: Stage name in the parent flow before push
        parent_data: Copy of wizard data at push time
        parent_history: Copy of stage history at push time
        return_stage: Stage to transition to when subflow completes
        result_mapping: Mapping of subflow field names to parent field names
        subflow_network: Name of the subflow network being executed
        push_timestamp: When the subflow was pushed
    """

    parent_stage: str
    parent_data: dict[str, Any]
    parent_history: list[str]
    return_stage: str
    result_mapping: dict[str, str]
    subflow_network: str
    push_timestamp: float = field(default_factory=time.time)

    def to_dict(
        self,
        ephemeral_keys: AbstractSet[str] = DEFAULT_EPHEMERAL_KEYS,
        *,
        reported: set[str] | None = None,
    ) -> dict[str, Any]:
        """Convert to a JSON-compatible dictionary that shares nothing with this frame.

        ``parent_data`` is stored by :func:`partition_wizard_data`, the rule
        the wizard's working data is stored by.

        Args:
            ephemeral_keys: Keys never stored. The default is the
                framework's own; a wizard's settings can declare more,
                which :meth:`WizardReasoning.serialize_state` applies.
            reported: Keys the enclosing serialization already reported,
                as :func:`partition_wizard_data` takes it.

        Returns:
            Dictionary representation of the subflow context
        """
        return {
            "parent_stage": self.parent_stage,
            "parent_data": _saved_copy(
                self.parent_data,
                ephemeral_keys,
                "subflow parent_data",
                set() if reported is None else reported,
            ),
            "parent_history": list(self.parent_history),
            "return_stage": self.return_stage,
            "result_mapping": dict(self.result_mapping),
            "subflow_network": self.subflow_network,
            "push_timestamp": self.push_timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SubflowContext:
        """Create from dictionary, holding none of its containers.

        The dict is usually stored state -- a conversation's metadata, or
        an undo checkpoint's -- and a pop restores ``parent_data`` into the
        working data, so a nested value held by reference would let a turn
        rewrite the checkpoint. ``TransitionRecord.from_dict`` copies its
        snapshot for the same reason.

        Args:
            data: Dictionary containing subflow context fields

        Returns:
            SubflowContext instance
        """
        return cls(
            parent_stage=data["parent_stage"],
            parent_data=copy_structure(data["parent_data"]),
            parent_history=list(data["parent_history"]),
            return_stage=data["return_stage"],
            result_mapping=dict(data.get("result_mapping", {})),
            subflow_network=data["subflow_network"],
            push_timestamp=data.get("push_timestamp", time.time()),
        )


def _transition_stored_form(
    record: TransitionRecord, ephemeral_keys: AbstractSet[str], reported: set[str]
) -> dict[str, Any]:
    """A transition as the wizard stores it, its snapshot by the one rule.

    Built field by field rather than with ``TransitionRecord.to_dict()``,
    whose ``asdict`` deep-copies the snapshot and so raises on a value that
    cannot be copied (a lock, a task) before anything could leave it out.
    The other fields are typed as strings, numbers, bools and ``None``, but
    a consumer records its own transitions, so each is written through
    ``sanitize_for_json`` too (an ``Enum`` trigger as its value).
    """
    stored: dict[str, Any] = {}
    for f in fields(record):
        value = getattr(record, f.name)
        if f.name == "data_snapshot" and value is not None:
            stored[f.name] = _saved_copy(
                value, ephemeral_keys, "transition data_snapshot", reported
            )
        else:
            stored[f.name] = sanitize_for_json(value, on_drop="warn")
    return stored


@dataclass
class LifecycleSignals:
    """What the wizard's lifecycle tools asked of it during one turn.

    ``complete_wizard`` and ``restart_wizard`` record a request by setting
    ``"requested"`` in the dict they are handed (under the
    ``_completion_signal`` / ``_restart_signal`` keys of the tool context);
    every stage reply of a turn hands them these same two dicts, so a
    request made in any of them, including one made before
    ``finalize_turn``, is there when the turn ends and the wizard applies
    it.

    Attributes:
        completion: ``complete_wizard``'s dict: ``requested`` and, once
            requested, ``summary``.
        restart: ``restart_wizard``'s dict: ``requested``.
    """

    completion: dict[str, Any] = field(default_factory=lambda: {"requested": False})
    restart: dict[str, Any] = field(default_factory=lambda: {"requested": False})

    @property
    def completion_requested(self) -> bool:
        """Whether ``complete_wizard`` was called this turn."""
        return bool(self.completion.get("requested"))

    @property
    def completion_summary(self) -> str:
        """The summary ``complete_wizard`` was given, or ``""``."""
        return str(self.completion.get("summary", "") or "")

    @property
    def restart_requested(self) -> bool:
        """Whether ``restart_wizard`` was called this turn."""
        return bool(self.restart.get("requested"))


@dataclass
class WizardState:
    """Persistent wizard state across conversation turns.

    Tracks the wizard's current position, collected data,
    navigation history, transition audit trail, task completion,
    and subflow stack for nested wizard flows.

    Attributes:
        current_stage: Name of the current stage
        data: Persistent collected data from all stages
        transient: Ephemeral per-step data that is NOT persisted (e.g.
            live objects like ArtifactCorpus, per-step error messages).
            Merged into the working dict before FSM execution so
            templates and conditions see all keys, but stripped before
            saving to storage.
        history: List of visited stage names
        completed: Whether the wizard has finished
        clarification_attempts: Track consecutive clarification attempts
        transitions: Audit trail of all state transitions
        stage_entry_time: Timestamp when current stage was entered
        tasks: List of trackable tasks with completion status
        subflow_stack: Stack of subflow contexts for nested flows
        skip_extraction: One-shot flag set by auto-advance; suppresses
            extraction on the landing stage's first generate() call.
            Persisted (not transient) because it must survive state
            serialization between the auto-advance turn and the user's
            next reply.
        call_settings: The settings this turn's LLM calls are made with
            (``llm_config_overrides`` and the caller's keywords), as
            :meth:`WizardReasoning.begin_turn` received them. Every call that
            produces a reply passes them on. Never persisted: they belong to
            one turn, and the state is rebuilt from storage at the next.
        tool_runner: Runs the tool calls in this turn's stage replies, for a
            stage whose strategy does not run them itself, as
            :meth:`WizardReasoning.begin_turn` received it. ``None`` when
            the wizard is driven without a bot, and a stage reply then
            returns its calls to the caller. Never persisted, like
            ``call_settings``.
        lifecycle_signals: What the lifecycle tools asked of the wizard
            this turn, recorded by any of its stage replies and applied
            once when the turn ends. Fresh at each
            :meth:`WizardReasoning.begin_turn`; never persisted.
        banks: The memory banks this state carries between
            :meth:`WizardReasoning.advance` calls, each in its stored form
            (``MemoryBank.to_dict()``) by name. As of the end of the last
            call. Empty in a conversation, which stores its banks beside the
            wizard state.
        artifact: The artifact this state carries, in its stored form
            (``ArtifactBank.to_dict()``), for a wizard that has one; its
            sections are then the banks. Otherwise as ``banks``.
        bank_owner: Which records in a bank's persistent backend are this
            state's. :meth:`WizardReasoning.advance` sets it when a bank has
            such a backend; the bank's stored form holds no records then.
            A copy of the state has the same one, and so the same records.
        fsm_position: Where this turn last stepped the FSM to, so that a
            further step continues from there. ``None`` until the turn's
            first step, and whenever the wizard moves by any means but a
            step. It is here, and not on the FSM, because every conversation
            of a bot shares the FSM. Not a dataclass field: it refers to that
            FSM, so it is never persisted, and no copy of the state has it.
    """

    current_stage: str
    data: dict[str, Any] = field(default_factory=dict)
    transient: dict[str, Any] = field(default_factory=dict)
    history: list[str] = field(default_factory=list)
    completed: bool = False
    clarification_attempts: int = 0
    transitions: list[TransitionRecord] = field(default_factory=list)
    stage_entry_time: float = field(default_factory=time.time)
    tasks: WizardTaskList = field(default_factory=WizardTaskList)
    subflow_stack: list[SubflowContext] = field(default_factory=list)
    skip_extraction: bool = False
    call_settings: dict[str, Any] = field(default_factory=dict)
    tool_runner: ToolCallRunner | None = None
    lifecycle_signals: LifecycleSignals = field(default_factory=LifecycleSignals)
    banks: dict[str, Any] = field(default_factory=dict)
    artifact: dict[str, Any] | None = None
    bank_owner: str | None = None

    def __post_init__(self) -> None:
        """Start with no FSM position, and seed an empty history.

        Back navigation requires the initial stage in history to function
        correctly.  This ensures ``WizardState(current_stage="x")`` always
        produces a usable state without requiring callers to duplicate the
        stage name into ``history``.
        """
        if not self.history:
            self.history = [self.current_stage]
        self.fsm_position: FSMPosition | None = None

    def __getstate__(self) -> dict[str, Any]:
        """What ``copy`` and ``pickle`` take: everything but the FSM position."""
        return {**self.__dict__, "fsm_position": None}

    def replace_data(self, new_data: dict[str, Any]) -> None:
        """Replace the collected data **in place**, keeping the dict's identity.

        Every flow change that starts a stage with different data -- a
        subflow push, a subflow pop, a restart -- goes through here rather
        than assigning to :attr:`data`, because ``data`` is handed out by
        reference and rebinding it silently strands whoever is holding it.

        The holder that makes this load-bearing is a tool: a reasoning
        strategy publishes this dict for the duration of a turn so a
        ``ContextAwareTool`` can read and write live wizard state, and
        those two things happen at *different points* in the same turn.
        A rebinding in between leaves the tool reading the answers of the
        run the user just finished and writing where nothing will read --
        both of which look like success from inside the tool.

        Callers must pass a dict they own. Each of the three call sites
        already builds a fresh one, and passing ``state.data`` itself
        would clear the source before copying it back.

        Args:
            new_data: The data to hold from here on. Copied into the
                existing dict, which is emptied first.
        """
        if new_data is self.data:
            return
        self.data.clear()
        self.data.update(new_data)

    @property
    def is_in_subflow(self) -> bool:
        """Check if currently executing within a subflow.

        Returns:
            True if subflow_stack is not empty
        """
        return len(self.subflow_stack) > 0

    @property
    def subflow_depth(self) -> int:
        """Get current subflow nesting depth.

        Returns:
            Number of subflows on the stack (0 = main flow)
        """
        return len(self.subflow_stack)

    @property
    def current_subflow(self) -> SubflowContext | None:
        """Get the current subflow context.

        Returns:
            Current SubflowContext or None if in main flow
        """
        return self.subflow_stack[-1] if self.subflow_stack else None

    # -- Render count helpers -------------------------------------------------
    # Centralise stage render-count management so every code path (greet,
    # generate, restart, back) uses the same logic — eliminating the class
    # of bug where a caller forgets to increment after rendering.

    def increment_render_count(self, stage_name: str) -> int:
        """Increment and return the render count for a stage."""
        counts: dict[str, int] = self.data.setdefault("_stage_render_counts", {})
        counts[stage_name] = counts.get(stage_name, 0) + 1
        return counts[stage_name]

    def get_render_count(self, stage_name: str) -> int:
        """Get the current render count for a stage."""
        counts: dict[str, int] = self.data.get("_stage_render_counts", {})
        return counts.get(stage_name, 0)

    def increment_greeting_count(self, stage_name: str) -> int:
        """Increment and return the greeting-render count for a stage.

        Kept apart from the render count because the two answer
        different questions.  The render count is also read as "has this
        stage rendered its ``response_template`` yet?" — the gate for
        ``confirm_first_render`` — so counting a greeting there would
        silently switch off a stage's confirmation because an unrelated
        field was set.

        It is also incremented regardless of the caller's
        ``track_render``, which exists to keep a *question* unanswered
        until the user replies.  Whether a greeting has already been
        said is not a question, and suppressing the fact would show the
        greeting twice.
        """
        counts: dict[str, int] = self.data.setdefault("_stage_greeting_counts", {})
        counts[stage_name] = counts.get(stage_name, 0) + 1
        return counts[stage_name]

    def get_greeting_count(self, stage_name: str) -> int:
        """Get the number of times a stage has rendered its greeting."""
        counts: dict[str, int] = self.data.get("_stage_greeting_counts", {})
        return counts.get(stage_name, 0)

    def save_stage_snapshot(self, stage_name: str, schema_props: set[str]) -> None:
        """Save current schema property values for confirm_on_new_data comparison."""
        snapshots: dict[str, dict[str, Any]] = self.data.setdefault("_stage_rendered_snapshot", {})
        snapshots[stage_name] = {
            k: self.data[k] for k in schema_props if k in self.data and self.data[k] is not None
        }

    def get_stage_snapshot(self, stage_name: str) -> dict[str, Any]:
        """Get saved schema snapshot for a stage."""
        snapshots: dict[str, dict[str, Any]] = self.data.get("_stage_rendered_snapshot", {})
        return snapshots.get(stage_name, {})

    def set_stage_snapshot(
        self,
        stage_name: str,
        snapshot: dict[str, Any],
    ) -> None:
        """Set an arbitrary snapshot for a stage.

        Unlike :meth:`save_stage_snapshot` (which captures *current*
        data values), this accepts an explicit dict — useful for
        seeding a prior snapshot in tests that verify snapshot diff
        detection.
        """
        snapshots: dict[str, dict[str, Any]] = self.data.setdefault(
            "_stage_rendered_snapshot",
            {},
        )
        snapshots[stage_name] = dict(snapshot)

    def to_dict(self, ephemeral_keys: AbstractSet[str] = DEFAULT_EPHEMERAL_KEYS) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary, as the wizard stores it.

        Every data dict the state holds -- ``data``, each subflow frame's
        ``parent_data`` and each transition's ``data_snapshot`` -- is stored
        by :func:`partition_wizard_data`: ephemeral keys are left out, a
        value holding something JSON cannot represent is left out whole,
        and the rest is written converted (a NaN as ``None``). ``transient``
        is never stored. The state itself is not changed. ``banks`` and
        ``artifact`` are converted the same way; they and ``bank_owner`` are
        keys of the result only when the state carries them.

        Args:
            ephemeral_keys: Keys never stored. The default is the
                framework's own; a wizard's settings can declare more, so
                a caller of :meth:`WizardReasoning.advance` serializes
                with :meth:`WizardReasoning.serialize_state`, which passes
                the wizard's full set.

        Returns:
            Dictionary suitable for ``json.dumps(..., allow_nan=False)``.
        """
        reported: set[str] = set()
        saved = partition_wizard_data(self.data, ephemeral_keys, reported=reported).saved
        return self._stored_form(saved, ephemeral_keys, reported)

    def prepare_save(self, ephemeral_keys: AbstractSet[str]) -> dict[str, Any]:
        """Move what the save does not keep into ``transient``, and return what it writes.

        One walk of ``data`` decides both: ``data`` keeps the persistent
        values, ``transient`` becomes what was left out, and the result is
        :meth:`to_dict` of the state as it now stands. ``data`` is updated
        in place (:meth:`replace_data`), so a holder of it sees what was
        kept rather than a dict the state no longer uses.

        Args:
            ephemeral_keys: Keys never stored.

        Returns:
            The stored form, as :meth:`to_dict` returns it.
        """
        reported: set[str] = set()
        persistent, self.transient, saved = partition_wizard_data(
            self.data, ephemeral_keys, reported=reported
        )
        self.replace_data(persistent)
        return self._stored_form(saved, ephemeral_keys, reported)

    def _stored_form(
        self, saved: dict[str, Any], ephemeral_keys: AbstractSet[str], reported: set[str]
    ) -> dict[str, Any]:
        """The stored form around *saved*, the converted ``data``.

        It shares no container with the state, so a caller may change it.
        """
        stored: dict[str, Any] = {
            "current_stage": self.current_stage,
            "data": saved,
            "history": list(self.history),
            "completed": self.completed,
            "clarification_attempts": self.clarification_attempts,
            "transitions": [
                _transition_stored_form(t, ephemeral_keys, reported) for t in self.transitions
            ],
            "stage_entry_time": self.stage_entry_time,
            "tasks": self.tasks.to_dict(),
            "subflow_stack": [
                s.to_dict(ephemeral_keys, reported=reported) for s in self.subflow_stack
            ],
            "skip_extraction": self.skip_extraction,
        }
        if self.banks:
            stored["banks"] = sanitize_for_json(self.banks, on_drop="warn")
        if self.artifact is not None:
            stored["artifact"] = sanitize_for_json(self.artifact, on_drop="warn")
        if self.bank_owner is not None:
            stored["bank_owner"] = self.bank_owner
        return stored

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WizardState:
        """Restore from a dictionary produced by :meth:`to_dict`.

        Args:
            data: Dictionary containing wizard state fields.

        Returns:
            Reconstructed ``WizardState`` with proper nested types.
        """
        tasks_data = data.get("tasks")
        return cls(
            current_stage=data["current_stage"],
            data=data.get("data", {}),
            history=list(data.get("history", [])),
            completed=data.get("completed", False),
            clarification_attempts=data.get("clarification_attempts", 0),
            transitions=[TransitionRecord.from_dict(t) for t in data.get("transitions", [])],
            stage_entry_time=data.get("stage_entry_time", time.time()),
            tasks=(WizardTaskList.from_dict(tasks_data) if tasks_data else WizardTaskList()),
            subflow_stack=[SubflowContext.from_dict(s) for s in data.get("subflow_stack", [])],
            skip_extraction=data.get("skip_extraction", False),
            banks=data.get("banks", {}),
            artifact=data.get("artifact"),
            bank_owner=data.get("bank_owner"),
        )


@dataclass
class WizardAdvanceResult:
    """Result from a non-conversational wizard advance.

    Returned by :meth:`WizardReasoning.advance` to give callers all
    the information they need to render their own UI and persist state.

    Attributes:
        state: Updated wizard state (caller should persist this).
        stage_name: Name of the current stage after advance.
        stage_prompt: Prompt text for the current stage.
        stage_schema: JSON Schema for the current stage (if any).
        suggestions: Quick-reply suggestions for the current stage.
        can_skip: Whether the current stage can be skipped.
        can_go_back: Whether back navigation is allowed.
        completed: Whether the wizard has reached its end state.
        transitioned: Whether a stage transition occurred.
        from_stage: Stage before the advance (None if no transition).
        auto_advance_messages: Rendered template strings collected from
            the stages this turn left -- those auto-advanced through,
            and a subflow's ``is_end`` stage on the turn it is popped.
            A pop can contribute the only entry, so this is not empty
            merely because no auto-advance occurred.
        metadata: Full wizard metadata dict for UI rendering.
        extraction: Extraction result when ``advance()`` ran with raw
            text input.  ``None`` when ``user_input`` was a dict.
        missing_fields: Required fields still missing after extraction.
            ``None`` when no extraction was performed.
        changed_fields: Fields newly set or changed during extraction.
            ``None`` when no extraction was performed.
    """

    state: WizardState
    stage_name: str
    stage_prompt: str
    stage_schema: dict[str, Any] | None
    suggestions: list[str]
    can_skip: bool
    can_go_back: bool
    completed: bool
    transitioned: bool
    from_stage: str | None
    auto_advance_messages: list[str]
    metadata: dict[str, Any]
    extraction: Any | None = None
    """Extraction result when ``advance()`` ran with raw text input.

    ``None`` when ``user_input`` was a dict (no extraction performed).
    When populated, contains the extraction result with ``.data``,
    ``.confidence``, ``.errors``, and ``.is_confident`` attributes.
    """
    missing_fields: set[str] | None = None
    """Required fields still missing after extraction.

    ``None`` when no extraction was performed.  Empty set when all
    required fields are satisfied.
    """
    changed_fields: set[str] | None = None
    """Fields that were newly set or changed during extraction.

    ``None`` when no extraction was performed.  Useful for UI clients
    that need to highlight updated fields or show a diff.
    """


@dataclass
class ExtractionPipelineResult:
    """Result from the shared extraction pipeline.

    Encapsulates the data-processing outcome (extract, normalize, merge,
    defaults, derivations, recovery) without any presentation concerns.
    Used by both ``generate()`` and ``advance()`` to share the extraction
    logic.
    """

    extraction: Any
    """The raw extraction result from ``_extract_data()``."""
    new_data_keys: set[str]
    """Keys that were newly set or changed in ``state.data``."""
    missing_fields: set[str]
    """Required fields still missing after the full pipeline."""
    is_confident: bool
    """Whether the extraction met the confidence threshold."""


@dataclass(frozen=True)
class ConfirmationEvaluation:
    """Result from :meth:`ConfirmationEvaluator.evaluate`.

    Encapsulates the confirmation decision so that the caller
    (``process_input``) can act on a flat result rather than
    re-implementing nested gate logic.
    """

    should_confirm: bool
    """Whether to pause with a confirmation response."""
    confirm_keys: frozenset[str]
    """Keys to pass to ``build_confirmation_content`` (extraction | snapshot diff)."""
    should_save_snapshot: bool
    """Whether to save/update the stage snapshot after this evaluation."""
    snapshot_diff_keys: frozenset[str]
    """Keys that differ between current and prior snapshot (for logging)."""


@dataclass
class FinalizePreambleResult:
    """Result from the shared finalize-turn preamble.

    Bundles all intermediate values produced by
    :meth:`WizardReasoning._finalize_preamble` that callers need for
    response generation and post-response work.

    When ``subflow_pushed`` is ``True``, a subflow was activated and
    the caller must generate its own response for the subflow's first
    stage (using ``subflow_new_stage``), then save state and return.
    The ``from_stage``, ``new_stage`` and ``auto_advance_messages``
    fields are NOT populated in that case.

    Attributes:
        wizard_state: Current wizard state (mutable reference).
        manager: ConversationManager for this turn.
        llm: LLM provider instance.
        tools: Available tools (or None).
        user_message: The user's input message.
        subflow_pushed: Whether a subflow was pushed (early-exit path).
        subflow_new_stage: Stage metadata for the subflow's first stage
            (only set when ``subflow_pushed`` is True).
        from_stage: Stage name before FSM transition.
        new_stage: Stage metadata after FSM transition + post-lifecycle.
        auto_advance_messages: Rendered messages from the stages the
            turn left -- auto-advanced intermediate stages, and a
            popped subflow's ``is_end`` stage.
    """

    wizard_state: WizardState
    manager: Any
    llm: Any
    tools: list[Any] | None
    user_message: str
    subflow_pushed: bool = False
    subflow_new_stage: dict[str, Any] = field(default_factory=dict)
    from_stage: str = ""
    new_stage: dict[str, Any] = field(default_factory=dict)
    auto_advance_messages: list[str] = field(default_factory=list)


_VALID_ON_ERROR: frozenset[str] = frozenset({"skip", "fail"})


@dataclass(frozen=True)
class ToolResultMappingEntry(StructuredConfig):
    """Single tool-to-state mapping from stage config.

    Declares that after extraction, a tool should be called with
    parameters sourced from wizard state, and its results should be
    written back into wizard state.

    Attributes:
        tool_name: Name of the tool in the registry.
        params: Mapping of tool parameter names to wizard state keys
            (tool_param_name -> state_key).
        mapping: Mapping of tool result keys to wizard state keys
            (result_key -> state_key).
        on_error: Error handling strategy — ``"skip"`` (default)
            silently skips the mapping, ``"fail"`` writes an error
            flag into state.
    """

    tool_name: str
    params: dict[str, str]
    mapping: dict[str, str]
    on_error: str = "skip"

    def __post_init__(self) -> None:
        """Validate on_error at construction time."""
        if self.on_error not in _VALID_ON_ERROR:
            raise ValueError(
                f"Invalid on_error value {self.on_error!r} for tool "
                f"{self.tool_name!r}; must be one of {sorted(_VALID_ON_ERROR)}"
            )


@dataclass
class WizardTurnHandle(TurnHandle):
    """Wizard-specific turn-scoped state carried between phases.

    Extends :class:`TurnHandle` with wizard state, user message, and
    extraction flags needed by ``process_input`` and ``finalize_turn``.

    Attributes:
        wizard_state: Wizard state restored from conversation metadata.
        user_message: Last user message extracted from conversation.
        skip_extraction: One-shot flag from auto-advance landing.
        tool_result_mapping: Parsed tool-to-state mapping entries from
            the stage config.  Populated by ``process_input`` when the
            current stage has ``tool_result_mapping`` and extraction
            succeeds.
    """

    wizard_state: WizardState | None = None
    user_message: str = ""
    skip_extraction: bool = False
    tool_result_mapping: list[ToolResultMappingEntry] = field(default_factory=list)


@dataclass
class RecoveryResult:
    """Typed result from a recovery strategy execution.

    Replaces the informal ``tuple[set[str], Any | None]`` return from
    ``_run_recovery_pipeline``, ``_run_scope_escalation``, and
    ``_run_focused_retry``.  (``_run_boolean_recovery`` still returns
    ``set[str]`` — it does not produce an extraction result.)

    Attributes:
        new_data_keys: Keys that were newly set or changed in
            ``state.data`` by the recovery strategy.
        extraction: The (possibly updated) extraction result.  May be
            ``None`` when a recovery strategy did not produce a new
            extraction (e.g. boolean recovery only updates state.data).
    """

    new_data_keys: set[str]
    extraction: Any | None = None


@dataclass(frozen=True)
class StagePosition:
    """Where a stage sits in the main flow, and how far along that is.

    Every one of these is a function of the stage name and the flow's
    stage list — none is independent state.  They were nevertheless
    derived inline at each site that needed them, which is how a site
    that needed them and *didn't* derive them went unnoticed:
    ``restore_from_checkpoint`` moved the stage on undo and left the
    index, total and progress describing the stage just undone.

    Attributes:
        index: Position of the stage in the flow, ``0`` when the stage
            is not one of the flow's stages (a subflow stage reported
            against the main flow, or a stage from a config since
            edited).
        total: Number of stages in the flow.
        progress: ``index`` as a fraction of the distance to the last
            stage, so the first stage reports ``0.0`` and the last
            ``1.0``.  A single-stage flow reports ``0.0`` rather than
            dividing by zero.
    """

    index: int
    total: int
    progress: float


def stage_position(stage_names: Sequence[str], current_stage: str | None) -> StagePosition:
    """Derive :class:`StagePosition` for ``current_stage`` within ``stage_names``.

    Args:
        stage_names: The flow's stage names, in order.
        current_stage: Stage to locate.  A stage absent from the list —
            or ``None`` — reports index ``0``, matching what every call
            site did before this was one function.

    Returns:
        The stage's position and the progress derived from it.
    """
    try:
        index = stage_names.index(current_stage) if current_stage is not None else 0
    except ValueError:
        index = 0
    total = len(stage_names)
    return StagePosition(index=index, total=total, progress=index / max(total - 1, 1))


# ---------------------------------------------------------------------------
# StageSchema — normalized view of a wizard stage's JSON Schema
# ---------------------------------------------------------------------------


def field_is_present(value: Any) -> bool:
    """A field has been provided if its value is not None.

    Centralises the "field presence" semantic used by the
    ``has()`` condition helper.  The confidence gate uses the
    equivalent logic via ``StageSchema.can_satisfy_required()``.

    Note: ``_can_auto_advance`` uses stricter logic -- it
    additionally rejects empty strings because auto-advance
    requires fields to be *filled*, not merely *present*.
    """
    return value is not None


@dataclass(frozen=True)
class StageSchema:
    """Normalized view of a wizard stage's JSON Schema.

    Centralises schema access so that every site in the wizard subsystem
    uses the same None-handling semantics.  All properties return safe
    defaults (empty list, empty dict) when the schema is absent or
    incomplete — callers never need to guard against ``None``.

    The canonical way to obtain a ``StageSchema`` is
    ``StageSchema.from_stage(stage)``; no other wizard code should call
    ``stage.get("schema")`` directly.

    .. note::

       ``frozen=True`` prevents re-assigning ``_raw`` but does **not**
       prevent mutation of the underlying dict.  The ``raw`` property
       returns the same dict reference, so callers that need a mutable
       copy (e.g. ``_strip_schema_defaults``) must ``copy.deepcopy``
       it themselves — which they already do.
    """

    _raw: dict[str, Any]

    @classmethod
    def from_stage(cls, stage: dict[str, Any]) -> StageSchema:
        """Create from a stage metadata dict.

        Args:
            stage: Stage configuration dict, optionally containing a
                ``"schema"`` key.

        Returns:
            ``StageSchema`` wrapping the raw schema (or empty dict).
        """
        return cls(_raw=stage.get("schema") or {})

    @classmethod
    def from_dict(cls, schema: dict[str, Any]) -> StageSchema:
        """Create from a raw JSON Schema dict.

        Use this when you have the schema dict directly (e.g. a
        constructed focused or amendment schema) rather than a stage
        metadata dict.

        Args:
            schema: JSON Schema dict.

        Returns:
            ``StageSchema`` wrapping the provided dict.
        """
        return cls(_raw=schema)

    @property
    def exists(self) -> bool:
        """Whether the stage has a non-empty schema.

        Returns ``False`` for both missing schemas (``None``) and
        empty schemas (``{}``), since neither defines extractable
        fields.
        """
        return bool(self._raw)

    @property
    def required_fields(self) -> list[str]:
        """Required field names (empty list if none or no schema)."""
        required: list[str] = self._raw.get("required", [])
        return required

    @property
    def has_required_fields(self) -> bool:
        """Whether there are any required fields."""
        return bool(self.required_fields)

    @property
    def properties(self) -> dict[str, Any]:
        """Schema properties dict (empty if none or no schema)."""
        properties: dict[str, Any] = self._raw.get("properties", {})
        return properties

    @property
    def property_names(self) -> set[str]:
        """Set of all property names."""
        return set(self.properties.keys())

    def get_property(self, name: str) -> dict[str, Any]:
        """Get a single property definition (empty dict if not found)."""
        definition: dict[str, Any] = self.properties.get(name, {})
        return definition

    def field_type(self, name: str) -> str | None:
        """Get the declared type of a field (None if not found)."""
        return self.get_property(name).get("type")

    @property
    def raw(self) -> dict[str, Any]:
        """Raw schema dict for passing to extractor/validator.

        Returns the underlying dict (empty dict if no schema was
        defined).  Use ``exists`` to distinguish "no schema" from
        "empty schema" when the distinction matters.
        """
        return self._raw

    def can_satisfy_required(self, data: dict[str, Any]) -> bool:
        """Check if all required fields are present in data.

        Returns ``True`` (vacuous satisfaction) for:
        - No schema (no required fields)
        - Schema with ``required: []``
        - All required fields present in *data* (value is not ``None``)
        """
        return all(data.get(f) is not None for f in self.required_fields)

    def missing_required(self, data: dict[str, Any]) -> set[str]:
        """Required field names not yet present in data."""
        return {f for f in self.required_fields if data.get(f) is None}


# ---------------------------------------------------------------------------
# Navigation keyword configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NavigationCommandConfig(StructuredConfig):
    """Configuration for a single navigation command.

    Attributes:
        keywords: Tuple of keyword strings that trigger this command.
            All keywords are stored in lowercase.
        enabled: Whether this command is active. When ``False``, the
            command is disabled regardless of keywords.
    """

    keywords: tuple[str, ...]
    enabled: bool = True

    @classmethod
    def normalize_raw(
        cls,
        raw: Any,
        default_keywords: Sequence[str],
        default_enabled: bool = True,
        on_invalid: Callable[[str, Any, str], None] | None = None,
    ) -> dict[str, Any]:
        """Project one authored command block onto this config's fields.

        A navigation command block is authored config and reaches its
        readers uncoerced, so every level of it is checked here: the
        block must be a mapping, ``keywords`` a list of strings and
        ``enabled`` a bool. A field that fails falls back to the default
        supplied for it **alone**, so one bad field does not discard the
        others -- the same contract :meth:`WizardFSM._stage_field` gives
        a wrong-typed stage field.

        A bare ``keywords`` string is the case this exists for. It is
        iterable, so consuming it without a check yields one keyword per
        *character*: ``keywords: "done"`` armed ``d``, ``o``, ``n`` and
        ``e``, which raises nothing and reads correctly in the config.

        There are two readers -- wizard-level ``settings.navigation``
        through :meth:`NavigationConfig._normalize_dict`, and a stage's
        own block through ``WizardNavigator._resolve_navigation_config``
        -- and they had a copy of this logic each. Both copies had the
        same defect, which is the reason it lives here now: what a field
        means must not depend on which of the two places it was written.

        Args:
            raw: The authored command block, or ``None`` if absent.
            default_keywords: Keywords to use when none are readable.
            default_enabled: ``enabled`` to use when it is not readable.
            on_invalid: Called as ``(field, value, expected)`` for each
                field that could not be read -- ``field`` is ``""`` for
                the block itself. The caller supplies the context and
                decides how loudly to say it.

        Returns:
            A dict with ``keywords`` and ``enabled``, ready to construct
            this class or to be rebuilt by ``from_dict``'s recursion.
        """

        def _fallback() -> dict[str, Any]:
            return {"keywords": list(default_keywords), "enabled": default_enabled}

        if raw is None:
            return _fallback()
        if not isinstance(raw, dict):
            if on_invalid is not None:
                on_invalid("", raw, "a mapping")
            return _fallback()

        keywords_raw = raw.get("keywords")
        if keywords_raw is None:
            keywords = list(default_keywords)
        elif is_keyword_list(keywords_raw):
            keywords = [keyword.lower() for keyword in keywords_raw]
        else:
            if on_invalid is not None:
                on_invalid("keywords", keywords_raw, "a list of strings")
            keywords = list(default_keywords)

        enabled = raw.get("enabled", default_enabled)
        if not isinstance(enabled, bool):
            # Declared ``bool``; an authored "false" is a truthy STRING,
            # so a command the author turned off stayed on.
            if on_invalid is not None:
                on_invalid("enabled", enabled, "true or false")
            enabled = default_enabled

        return {"keywords": keywords, "enabled": enabled}

    def __post_init__(self) -> None:
        """Coerce ``keywords`` to a tuple, rejecting what must not be coerced.

        The ``from_dict`` path already coerces ``tuple[str, ...]`` fields via
        the base ``_coerce_field``; this covers the direct-construction path
        (``NavigationCommandConfig(keywords=[...])``).  Coercing a value that
        is already a tuple is a no-op, and matches how every sibling config
        in the package normalises its sequence fields.

        The check is here because this is the **narrowest common path**:
        every writer goes through it, including ``from_dict``, which the
        base coercion passes a ``str`` through untouched (a string is not
        one of the sequence types it recognises).  ``tuple("done")`` is
        ``('d', 'o', 'n', 'e')`` -- four one-letter keywords that raise
        nothing and read correctly in a config.

        Authored config never reaches this with a bad value:
        :meth:`normalize_raw` substitutes the command's documented
        default first, because a YAML author cannot act on a traceback.
        Reaching here with one therefore means a caller wrote it in code,
        which is a bug and gets an exception.

        Raises:
            TypeError: If ``keywords`` is not a list or tuple of strings.
        """
        if not is_keyword_list(self.keywords):
            # Held as ``Any`` deliberately: the field is *declared*
            # ``tuple[str, ...]``, so a type checker narrows it and calls
            # the string branch unreachable -- which is true of every
            # caller that honoured the declaration, and false of the one
            # this exists to catch.
            written: Any = self.keywords
            hint = (
                " A bare string is iterated one character at a time; write "
                f"[{written!r}] to mean one keyword."
                if isinstance(written, str)
                else ""
            )
            raise TypeError(
                f"{type(self).__name__}.keywords must be a list or tuple of "
                f"strings, got {type(written).__name__} ({written!r}).{hint}"
            )
        object.__setattr__(self, "keywords", tuple(self.keywords))


@dataclass(frozen=True)
class NavigationConfig(StructuredConfig):
    """Configuration for wizard navigation commands (back, skip, restart).

    Wizard authors can customize navigation keywords at the wizard level
    (via ``settings.navigation``) and override them per-stage. When no
    configuration is provided, the hardcoded defaults are used, preserving
    backward compatibility.

    ``from_dict`` is inherited from :class:`StructuredConfig`; the nested
    :class:`NavigationCommandConfig` values are rebuilt by its recursion.
    :meth:`_normalize_dict` supplies the per-command default keywords and
    lowercase normalisation that the raw settings dict needs.

    Attributes:
        back: Configuration for the back/previous navigation command.
        skip: Configuration for the skip/use-default command.
        restart: Configuration for the restart/start-over command.
    """

    back: NavigationCommandConfig
    skip: NavigationCommandConfig
    restart: NavigationCommandConfig

    @classmethod
    def defaults(cls) -> NavigationConfig:
        """Create a ``NavigationConfig`` with the default keywords."""
        return cls(
            back=NavigationCommandConfig(keywords=DEFAULT_BACK_KEYWORDS),
            skip=NavigationCommandConfig(keywords=DEFAULT_SKIP_KEYWORDS),
            restart=NavigationCommandConfig(keywords=DEFAULT_RESTART_KEYWORDS),
        )

    @classmethod
    def _normalize_dict(cls, raw: dict[str, Any]) -> dict[str, Any]:
        """Project a settings dict onto the back/skip/restart fields.

        Missing commands fall back to the module default keywords and all
        keywords are normalised to lowercase — preserving the behaviour of
        the former hand-rolled ``from_dict``.  The resulting per-command
        dicts are rebuilt into :class:`NavigationCommandConfig` instances
        by the inherited :meth:`StructuredConfig.from_dict` recursion.

        An empty input is safe — all three commands fall back to the module
        defaults, so ``from_dict({})`` yields the same config as
        :meth:`defaults` (the former ``from_dict``'s explicit empty-dict
        fast-path is no longer needed).
        """

        def _command(
            command: str,
            raw_cmd: Any,
            default_keywords: tuple[str, ...],
        ) -> dict[str, Any]:
            def _report(field: str, value: Any, expected: str) -> None:
                logger.warning(
                    "settings.navigation.%s declares %s as %s; %s is required, using the default",
                    command,
                    field or "the command",
                    type(value).__name__,
                    expected,
                )

            return NavigationCommandConfig.normalize_raw(
                raw_cmd,
                default_keywords,
                on_invalid=_report,
            )

        return {
            "back": _command("back", raw.get("back"), DEFAULT_BACK_KEYWORDS),
            "skip": _command("skip", raw.get("skip"), DEFAULT_SKIP_KEYWORDS),
            "restart": _command("restart", raw.get("restart"), DEFAULT_RESTART_KEYWORDS),
        }


# =========================================================================
# Helper functions
# =========================================================================


def strategy_capabilities(name: str) -> StrategyCapabilities | None:
    """The capabilities of the strategy registered as *name*.

    Read from the registered class, so no instance is made. ``None`` for
    ``"single"`` (a stage reply made with the manager, which has no
    strategy) and for a name the registry does not hold.

    Args:
        name: A stage's strategy name, lower-cased.

    Returns:
        The class's :class:`~dataknobs_bots.reasoning.base.StrategyCapabilities`,
        or ``None``.
    """
    from .registry import get_registry

    if name == "single":
        return None
    factory = get_registry().get_factory(name)
    if factory is None or not hasattr(factory, "capabilities"):
        return None
    capabilities: StrategyCapabilities = factory.capabilities()
    return capabilities


def stage_tool_refusal(
    stage_name: str,
    strategy_name: str,
    tools: Sequence[str] | None,
) -> ConfigurationError | None:
    """The refusal of a stage that lists tools its strategy never offers.

    A strategy declaring ``ignores_tools`` (``grounded``) replies without
    offering the model the tools it is given, so a stage listing
    ``tools:`` under it would have them silently unused. Checked at wizard
    construction (:func:`validate_strategy_names`) for a strategy
    registered by then, and before the stage's reply for one registered
    later.

    Args:
        stage_name: The stage's name.
        strategy_name: The stage's strategy name, lower-cased: its
            ``reasoning``, or the wizard's ``tool_reasoning`` default.
        tools: The stage's ``tools:`` list.

    Returns:
        The error to raise, or ``None`` when the stage lists no tools or
        its strategy offers them (or is not registered yet).
    """
    if not tools:
        return None
    capabilities = strategy_capabilities(strategy_name)
    if capabilities is None or not capabilities.ignores_tools:
        return None
    # Names only the stage and strategy the config's author wrote, so it is
    # shown through the strategy registry as itself.
    return _written_by_dataknobs(
        ConfigurationError(
            f"Wizard stage '{stage_name}' lists tools, but its strategy "
            f"'{strategy_name}' never offers tools to the model, so they would go "
            "unused. Remove the stage's 'tools:', or use 'reasoning: hybrid' or "
            "'reasoning: react', which offer them.",
            context={"stage": stage_name, "strategy": strategy_name},
        )
    )


def _every_stage(wizard_fsm: WizardFSM) -> list[tuple[str, str, dict[str, Any]]]:
    """Each stage of the wizard and of every subflow it reaches, once.

    Returns ``(location, stage name, stage metadata)`` triples, the location
    naming the subflow for a subflow's stage. A subflow named twice, or by
    one of its own subflows, is visited once.
    """
    stages: list[tuple[str, str, dict[str, Any]]] = []
    seen: set[int] = set()

    def visit(fsm: WizardFSM, prefix: str) -> None:
        if id(fsm) in seen:
            return
        seen.add(id(fsm))
        for name, meta in fsm.stages.items():
            stages.append((f"{prefix}stage '{name}'", name, meta or {}))
        for sub_name in fsm.subflow_names:
            sub = fsm.get_subflow(sub_name)
            if sub is not None:
                visit(sub, f"subflow '{sub_name}' ")

    visit(wizard_fsm, "")
    return stages


def validate_strategy_names(
    default_reasoning: str,
    wizard_fsm: WizardFSM,
) -> None:
    """Check a wizard's stage strategy names at config-load time.

    Warns if a name is unregistered. This catches typos in built-in
    strategy names early rather than failing at runtime when the wizard
    first enters the misconfigured stage.  3rd-party strategies
    registered after wizard construction will produce false-positive
    warnings — the actual resolution at stage entry time will find them.

    Refuses a stage that lists tools under a registered strategy that
    never offers them (:func:`stage_tool_refusal`), whether the stage
    names the strategy or takes the wizard's ``tool_reasoning`` default.

    Both checks cover the stages of every subflow the wizard reaches, which
    take the wizard's default as its own stages do.

    Raises:
        ConfigurationError: A stage lists tools its strategy ignores.
    """
    from .registry import get_registry

    stages = _every_stage(wizard_fsm)
    for _location, state_name, meta in stages:
        # A subflow's stage takes the wizard's default too, as its reply does.
        strategy = (meta.get("reasoning") or default_reasoning).lower()
        refusal = stage_tool_refusal(state_name, strategy, meta.get("tools"))
        if refusal is not None:
            raise refusal

    registry = get_registry()
    names_to_check: list[tuple[str, str]] = []

    if default_reasoning.lower() != "single":
        names_to_check.append((default_reasoning, "wizard settings.tool_reasoning"))

    for location, _state_name, meta in stages:
        stage_reasoning = meta.get("reasoning")
        if stage_reasoning and stage_reasoning.lower() != "single":
            names_to_check.append((stage_reasoning, f"{location}.reasoning"))

    for name, location in names_to_check:
        if not registry.is_registered(name.lower()):
            logger.warning(
                "Unknown reasoning strategy '%s' in %s; registered strategies: %s",
                name,
                location,
                registry.list_keys(),
            )


def is_json_safe(value: Any) -> bool:
    """Whether the wizard's save would keep *value* whole.

    The save writes state through ``sanitize_for_json``, so this is that
    function's own check, ``validate_json_safe``, with nothing reported.
    A value is safe when nothing in it would be dropped: JSON scalars,
    dicts with keys ``json.dumps`` can write, lists, tuples, and the values
    the save converts (a dataclass field by field, an ``Enum`` to its value,
    an object whose ``to_dict()`` returns a dict, a NaN or infinite float to
    ``None``). A value that holds itself is not safe, and is answered rather
    than recursed into without bound.

    Args:
        value: Value to check.

    Returns:
        True if ``sanitize_for_json`` would drop nothing from *value*.
    """
    return not validate_json_safe(value)


def load_merge_filter(dotted_path: str) -> MergeFilter:
    """Load a custom :class:`MergeFilter` from a dotted import path.

    Args:
        dotted_path: Fully qualified class name, e.g.
            ``"mypackage.filters:ConfigBotMergeFilter"`` or
            ``"mypackage.filters.ConfigBotMergeFilter"``.

    Returns:
        Instantiated :class:`MergeFilter`.

    Raises:
        DottedPathError: If the path is malformed or the class cannot be
            found.
        DottedPathTypeError: If the class does not satisfy the protocol.
            This is checked **before** construction now — the previous
            implementation instantiated first and checked after, so a
            mistyped path ran an unrelated class's ``__init__`` before
            rejecting it.

    Note:
        A runtime-checkable protocol validates method-name presence only,
        not the signature, so a class with a non-callable ``filter``
        attribute still passes. That was true of the ``isinstance`` form
        this replaced as well.

    Warning:
        Resolving the path **imports and executes** the target module. See
        :mod:`dataknobs_common.imports`.
    """
    return resolve_class(dotted_path, MergeFilter)()


def normalize_enum_value(
    value: str,
    enum_values: list[str],
    *,
    threshold: float = 0.7,
) -> str | None:
    """Normalize an extracted value to the closest enum match.

    Returns the canonical enum value if a match is found above the
    *threshold*, or ``None`` if no match is close enough.

    Matching tiers (first match wins):

    1. Exact match (case-sensitive)
    2. Case-insensitive match
    3. Substring match (enum value ⊆ extracted or extracted ⊆ enum,
       after underscore/hyphen normalisation)
    4. Token overlap ≥ *threshold*

    Args:
        value: Raw extracted string.
        enum_values: Canonical enum entries from the JSON Schema.
        threshold: Minimum token-overlap score for tier-4 matching.

    Returns:
        Canonical enum entry, or ``None`` when no match qualifies.
    """
    if not value or not enum_values:
        return None

    # Filter to string entries only — JSON Schema enums may contain
    # integers or other types that would crash .lower() calls.
    str_enums = [ev for ev in enum_values if isinstance(ev, str)]
    if not str_enums:
        return None

    # Tier 1: exact match
    if value in str_enums:
        return value

    # Tier 2: case-insensitive
    value_lower = value.lower()
    for ev in str_enums:
        if ev.lower() == value_lower:
            return ev

    # Tier 3: whole-word substring match (bidirectional)
    # "tutor bot" contains "tutor"; "study_companion" contains "study"
    # Uses word-boundary anchors to prevent false positives like
    # "no" matching "nobody" or "base" matching "database".
    # When multiple enums match, prefer the longest match to avoid
    # schema-order-dependent ambiguity.
    val_norm = value_lower.replace("_", " ").replace("-", " ")
    if len(val_norm) >= 2:
        tier3_match: str | None = None
        tier3_len = 0
        for ev in str_enums:
            ev_norm = ev.lower().replace("_", " ").replace("-", " ")
            if len(ev_norm) < 2:
                continue
            if word_in_text(ev_norm, val_norm) or word_in_text(val_norm, ev_norm):
                if len(ev_norm) > tier3_len:
                    tier3_match = ev
                    tier3_len = len(ev_norm)
        if tier3_match is not None:
            return tier3_match

    # Tier 4: token overlap
    val_tokens = set(val_norm.split())
    best_match: str | None = None
    best_score = 0.0
    for ev in str_enums:
        ev_tokens = set(ev.lower().replace("_", " ").replace("-", " ").split())
        if not ev_tokens:
            continue
        overlap = val_tokens & ev_tokens
        score = len(overlap) / max(len(val_tokens), len(ev_tokens))
        if score > best_score:
            best_score = score
            best_match = ev

    if best_score >= threshold and best_match is not None:
        return best_match

    return None


# Backward-compatible aliases for underscore-prefixed names.
# wizard.py re-exports these under the old names.
_is_json_safe = is_json_safe
_load_merge_filter = load_merge_filter
_normalize_enum_value = normalize_enum_value
_validate_strategy_names = validate_strategy_names
