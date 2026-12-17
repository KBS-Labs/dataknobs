# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Reasoning strategies for DynaBot."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from dataknobs_common.registry import create_surfacing

if TYPE_CHECKING:
    from dataknobs_bots.prompts.resolver import PromptResolver

from .base import (
    PhasedReasoningProtocol,
    ProcessResult,
    ReasoningManagerProtocol,
    ReasoningStrategy,
    StrategyCapabilities,
    StreamingPhasedProtocol,
    StreamStageContext,
    ToolCallSpec,
    TurnHandle,
)
from .config_base import ReasoningConfig
from .focus_guard import FocusContext, FocusEvaluation, FocusGuard
from .grounded import GroundedReasoning, SynthesisPlan
from .grounded_config import (
    GroundedIntentConfig,
    GroundedReasoningConfig,
    GroundedRetrievalConfig,
    GroundedSourceConfig,
    GroundedSynthesisConfig,
)
from .hybrid import HybridReasoning
from .hybrid_config import HybridReasoningConfig
from .observability import (
    # Re-exported FSM types
    ExecutionHistoryQuery,
    ExecutionRecord,
    ExecutionStats,
    ExecutionTracker,
    # Task tracking types
    TaskCompletionTrigger,
    TaskStatus,
    # Wizard-specific types
    TransitionHistoryQuery,
    TransitionRecord,
    TransitionStats,
    TransitionTracker,
    WizardStateSnapshot,
    WizardTask,
    WizardTaskList,
    create_transition_record,
    # Conversion utilities
    execution_record_to_transition_record,
    transition_record_to_execution_record,
    transition_stats_to_execution_stats,
)
from .compaction import (
    CompactionStrategy,
    SummarizeCompaction,
    WindowCompaction,
    build_compaction_strategy,
)
from .react import (
    REACT_TERMINATION_TOPIC,
    ReActReasoning,
    ReActTerminationReason,
    ReActTurnHandle,
)
from .react_config import HistoryCompactionConfig, ReActReasoningConfig
from .registry import (
    StrategyFactory,
    get_registry,
    get_strategy_factory,
    is_strategy_registered,
    list_strategies,
    register_strategy,
)
from .simple import SimpleReasoning
from .simple_config import SimpleReasoningConfig
from .stage_synthesizers import (
    StageSynthesizer,
    iter_stage_synthesizers,
    register_stage_synthesizer,
    stage_synthesizer_backends,
    unregister_stage_synthesizer,
    validate_no_conflicting_fields,
)
from .task_injection import (
    TaskInjectionContext,
    TaskInjectionResult,
    TaskInjector,
)
from .wizard import WizardAdvanceResult, WizardReasoning, WizardStageContext, WizardState
from .wizard_config import WizardReasoningConfig
from .wizard_derivations import DerivationRule, FieldTransform
from .wizard_fsm import WizardFSM
from .wizard_hooks import WizardHooks
from .wizard_loader import WizardConfigLoader, load_wizard_config
from .wizard_response import StageResponseResult
from .wizard_skip import (
    SKIP_DEFAULT_FILL,
    SKIP_DEFAULT_MODES,
    SKIP_DEFAULT_OVERWRITE,
    SkipDefaultEntry,
    SkipDefaults,
)
from .wizard_types import (
    NavigationCommandConfig,
    NavigationConfig,
    RecoveryResult,
    ToolResultMappingEntry,
    WizardTurnHandle,
)

__all__ = [
    "PhasedReasoningProtocol",
    "ProcessResult",
    "ReasoningManagerProtocol",
    "ReasoningStrategy",
    "RecoveryResult",
    "StreamStageContext",
    "StreamingPhasedProtocol",
    "ToolResultMappingEntry",
    "StrategyCapabilities",
    "StrategyFactory",
    "ToolCallSpec",
    "TurnHandle",
    "WizardTurnHandle",
    "register_strategy",
    "is_strategy_registered",
    "list_strategies",
    "get_strategy_factory",
    "get_registry",
    "ReasoningConfig",
    "SimpleReasoning",
    "SimpleReasoningConfig",
    "ReActReasoning",
    "ReActReasoningConfig",
    "ReActTerminationReason",
    "REACT_TERMINATION_TOPIC",
    "HistoryCompactionConfig",
    "CompactionStrategy",
    "WindowCompaction",
    "SummarizeCompaction",
    "build_compaction_strategy",
    "ReActTurnHandle",
    "GroundedReasoning",
    "GroundedReasoningConfig",
    "GroundedIntentConfig",
    "GroundedRetrievalConfig",
    "GroundedSynthesisConfig",
    "GroundedSourceConfig",
    "SynthesisPlan",
    "HybridReasoning",
    "HybridReasoningConfig",
    "WizardAdvanceResult",
    "WizardReasoning",
    "WizardReasoningConfig",
    "NavigationConfig",
    "NavigationCommandConfig",
    "SkipDefaults",
    "SkipDefaultEntry",
    "SKIP_DEFAULT_FILL",
    "SKIP_DEFAULT_MODES",
    "SKIP_DEFAULT_OVERWRITE",
    "WizardStageContext",
    "WizardState",
    "StageResponseResult",
    "WizardFSM",
    "WizardHooks",
    "WizardConfigLoader",
    "load_wizard_config",
    "create_reasoning_from_config",
    # Task tracking
    "WizardTask",
    "WizardTaskList",
    "TaskStatus",
    "TaskCompletionTrigger",
    # Task injection
    "TaskInjector",
    "TaskInjectionContext",
    "TaskInjectionResult",
    # Focus guard
    "FocusGuard",
    "FocusContext",
    "FocusEvaluation",
    # Wizard observability
    "TransitionRecord",
    "TransitionHistoryQuery",
    "TransitionStats",
    "TransitionTracker",
    "WizardStateSnapshot",
    "create_transition_record",
    # Conversion utilities
    "transition_record_to_execution_record",
    "execution_record_to_transition_record",
    "transition_stats_to_execution_stats",
    # Field derivation
    "DerivationRule",
    "FieldTransform",
    # FSM observability (re-exported)
    "ExecutionRecord",
    "ExecutionHistoryQuery",
    "ExecutionStats",
    "ExecutionTracker",
    # Stage-synthesizer registry
    "StageSynthesizer",
    "iter_stage_synthesizers",
    "register_stage_synthesizer",
    "stage_synthesizer_backends",
    "unregister_stage_synthesizer",
    "validate_no_conflicting_fields",
]


def create_reasoning_from_config(
    config: dict[str, Any],
    *,
    knowledge_base: Any | None = None,
    prompt_resolver: PromptResolver | None = None,
    prompt_envelope: Any | None = None,
    **components: Any,
) -> ReasoningStrategy:
    """Create reasoning strategy from configuration.

    Delegates to the strategy :class:`~dataknobs_common.registry.PluginRegistry`
    singleton.  Built-in
    strategies (simple, react, wizard, grounded, hybrid) are registered
    automatically; 3rd-party strategies can be added via
    :func:`register_strategy`.

    See each strategy class's ``from_config()`` for available config
    keys (e.g. ``ReActReasoning.from_config``,
    ``WizardReasoning.from_config``).

    Args:
        config: Reasoning configuration dict.  The ``strategy`` key
            selects the strategy type (default ``"simple"``).  All
            other keys are forwarded to the strategy's
            ``from_config()`` classmethod.
        knowledge_base: Optional knowledge base instance forwarded
            as a kwarg to the strategy factory.
        prompt_resolver: Optional :class:`~dataknobs_bots.prompts.resolver.PromptResolver`
            for library-based prompt resolution.  Forwarded to strategies
            that support prompt customization (grounded, hybrid, wizard,
            focus guard).
        prompt_envelope: Optional
            :class:`~dataknobs_bots.prompts.PromptEnvelope` chosen
            bot-wide. Forwarded to strategies that wrap context blocks
            in their own prompts: ``grounded`` consumes it directly to
            render the synthesis-prompt KB block; ``hybrid`` forwards
            it to its embedded grounded child so the same style applies.
            Strategies that don't consume it ignore it via the
            components-channel signature-aware delivery.
        **components: Additional keyword arguments forwarded into the
            strategy's components channel via the registry's
            ``create()``. Strategies pick up the keys they read (e.g.
            ``ReActReasoning`` reads ``extra_context`` /
            ``artifact_registry`` / ``review_executor`` /
            ``context_builder`` / ``prompt_refresher``); unknown keys
            are silently absorbed onto ``self.components`` by the
            ``StructuredConfigConsumer`` mixin and ignored.

    Returns:
        Configured reasoning strategy instance.

    Raises:
        NotFoundError: If strategy type is not registered.
        ConfigurationError: A refusal dataknobs wrote while building the
            strategy (a wizard stage listing tools its strategy ignores,
            ``banks`` with ``artifact``), as itself, with its words; or a
            bounded stand-in for a ``ConfigurationError`` a strategy's
            factory raised in its own words.
        ValueError: Likewise for a ``ValueError`` (``wizard_config is
            required``, a wizard with no stages); a factory's own is a
            bounded :class:`~dataknobs_common.exceptions.FactoryValueError`.
        OperationError: If a factory fails some other way. A factory's
            own error is bounded to the strategy's name and the error's
            type, as :func:`~dataknobs_common.registry.create_surfacing`
            bounds it, because its text can carry what it was handed. The
            originating exception is on ``__cause__``.

    Example:
        ```python
        # Simple reasoning
        config = {"strategy": "simple"}
        strategy = create_reasoning_from_config(config)

        # Grounded reasoning (deterministic KB retrieval)
        config = {
            "strategy": "grounded",
            "intent": {"mode": "extract", "num_queries": 3},
            "retrieval": {"top_k": 5},
        }
        strategy = create_reasoning_from_config(config, knowledge_base=kb)
        ```
    """
    return create_surfacing(
        get_registry(),
        subject="reasoning strategy",
        config=config,
        knowledge_base=knowledge_base,
        prompt_resolver=prompt_resolver,
        prompt_envelope=prompt_envelope,
        **components,
    )
