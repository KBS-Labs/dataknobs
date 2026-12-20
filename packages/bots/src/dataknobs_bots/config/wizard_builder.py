# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Fluent builder for wizard configurations.

Provides a composable builder for creating wizard configurations
programmatically. Produces output compatible with
``WizardConfigLoader.load_from_dict()``.

Example:
    ```python
    from dataknobs_bots.config import WizardConfigBuilder

    wizard = (
        WizardConfigBuilder("my-wizard")
        .set_version("1.0.0")
        .set_settings(tool_reasoning="react", max_tool_iterations=3)
        .add_conversation_stage(
            name="chat",
            prompt="Have a conversation about {subject}.",
            tools=["knowledge_search"],
            is_start=True,
        )
        .add_structured_stage(
            name="quiz",
            prompt="Let's start a quiz.",
            schema={"type": "object", "properties": {"num_q": {"type": "integer"}}},
        )
        .add_transition("chat", "quiz", condition="data.get('_intent') == 'quiz'")
        .build()
    )

    yaml_str = wizard.to_yaml()
    wizard.to_file("configs/wizards/my-wizard.yaml")
    ```
"""

from __future__ import annotations

import dataclasses
import logging
import re
from collections import deque
from dataclasses import dataclass, replace
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import yaml

from dataknobs_common.structured_config import StructuredConfig

from .validation import ValidationResult

if TYPE_CHECKING:
    from .tool_catalog import ToolCatalog

logger = logging.getLogger(__name__)

# Valid values for enum-like fields
_VALID_MODE = {"conversation"}


@dataclass(frozen=True)
class TransitionConfig(StructuredConfig):
    """Configuration for a single stage transition.

    ``from_dict`` is inherited from :class:`StructuredConfig` (used when a
    :class:`StageConfig`'s ``transitions`` are rebuilt from raw dicts);
    ``to_dict`` is overridden to omit unset optional fields.
    """

    target: str
    condition: str | None = None
    transform: str | list[str] | None = None
    priority: int | None = None
    derive: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    subflow: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict compatible with WizardConfigLoader."""
        d: dict[str, Any] = {"target": self.target}
        if self.condition is not None:
            d["condition"] = self.condition
        if self.transform is not None:
            d["transform"] = self.transform
        if self.priority is not None:
            d["priority"] = self.priority
        if self.derive is not None:
            d["derive"] = self.derive
        if self.metadata is not None:
            d["metadata"] = self.metadata
        if self.subflow is not None:
            d["subflow"] = self.subflow
        return d


@dataclass(frozen=True)
class IntentDetectionConfig(StructuredConfig):
    """Configuration for intent detection on a stage.

    ``from_dict`` is inherited; ``__post_init__`` coerces ``intents`` to a
    tuple so a raw ``list`` round-trips faithfully. ``to_dict`` is
    overridden to omit empty ``intents`` and emit it as a list.
    """

    method: str = "keyword"
    intents: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        """Coerce ``intents`` to a tuple (raw dicts arrive as a list).

        Unconditional: the annotation says this is already a tuple, so a
        type guard around the coercion reads as dead code while existing
        for the untyped load path. ``tuple`` of a tuple returns the one
        it was given, so dropping the guard changes nothing but the
        contradiction.
        """
        object.__setattr__(self, "intents", tuple(self.intents))

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict compatible with WizardConfigLoader."""
        d: dict[str, Any] = {"method": self.method}
        if self.intents:
            d["intents"] = [dict(i) for i in self.intents]
        return d


@dataclass(frozen=True)
class ContextGenerationConfig(StructuredConfig):
    """Configuration for LLM-generated context variables.

    ``from_dict``/``to_dict`` are inherited from :class:`StructuredConfig`
    — the single ``variables`` field is the dict shape.
    """

    variables: dict[str, str] = dataclasses.field(default_factory=dict)


# ── StageConfig field classifications for serialization ──────────────
#
# Shared by StageConfig.to_dict() (serialization) and StageConfig.__post_init__()
# (the tuple coercion of deserialized values) so that adding a tuple or nested
# field only requires updating one place. Deserialization itself is the
# inherited StructuredConfig.from_dict(); these sets do not drive it.
#
# See the "HOW TO ADD A NEW STAGE FIELD" guide in
# reasoning/wizard_loader.py for the full checklist.

# Nested dataclass fields — rebuilt by the inherited from_dict; to_dict()
# serializes them explicitly via .to_dict() and skips them in the generic loop
_NESTED_FIELDS: frozenset[str] = frozenset(
    {
        "transitions",
        "intent_detection",
        "context_generation",
    }
)
# Tuple fields containing dicts — list[dict] ↔ tuple[dict, ...]
_TUPLE_DICT_FIELDS: frozenset[str] = frozenset(
    {
        "tasks",
        "tool_result_mapping",
    }
)
# Tuple fields containing primitives — list ↔ tuple
_TUPLE_PRIMITIVE_FIELDS: frozenset[str] = frozenset(
    {
        "suggestions",
        "tools",
        "routing_transforms",
    }
)
# All tuple fields (union of the two above)
_TUPLE_FIELDS: frozenset[str] = _TUPLE_DICT_FIELDS | _TUPLE_PRIMITIVE_FIELDS
# Required fields always present in serialized output
_REQUIRED_FIELDS: frozenset[str] = frozenset({"name", "prompt"})


@dataclass(frozen=True)
class StageConfig(StructuredConfig):
    """Configuration for a single wizard stage.

    ``from_dict`` is inherited from :class:`StructuredConfig`: the nested
    ``transitions``/``intent_detection``/``context_generation`` fields are
    rebuilt from their raw dict shapes automatically, and ``__post_init__``
    coerces the primitive/dict tuple fields (``suggestions``, ``tools``,
    ``tasks``, ...) from the lists they arrive as. ``to_dict`` is
    overridden to omit defaults and emit tuples as lists.
    """

    name: str
    prompt: str
    # Role flags
    is_start: bool = False
    is_end: bool = False
    # Navigation
    can_skip: bool = False
    # Values written into the collected data when the stage is skipped.
    # A mapping, and only a mapping: the runtime has never honoured any
    # other shape, so ``Any`` here invited a scalar the wizard discards.
    skip_default: dict[str, Any] | None = None
    # "fill" or "overwrite" (the default), applied to every key in
    # skip_default that does not name its own mode.
    skip_default_mode: str | None = None
    can_go_back: bool = True
    auto_advance: bool | None = None
    confirm_first_render: bool = True
    confirm_on_new_data: bool = False
    # Display
    label: str | None = None
    suggestions: tuple[str, ...] = ()
    help_text: str | None = None
    # Schema
    schema: dict[str, Any] | None = None
    # Transitions
    transitions: tuple[TransitionConfig, ...] = ()
    # Tools and reasoning
    tools: tuple[str, ...] = ()
    reasoning: str | None = None
    reasoning_config: dict[str, Any] | None = None
    max_iterations: int | None = None
    extraction_model: str | None = None
    # Declarative derived template variables (name -> Jinja expression),
    # evaluated against the render context and merged into the template
    # scope at render time.
    inputs: dict[str, str] | None = None
    # Response generation
    greeting_template: str | None = None
    response_template: str | None = None
    clarification_template: str | None = None
    confirmation_template: str | None = None
    llm_assist: bool = False
    llm_assist_prompt: str | None = None
    context_generation: ContextGenerationConfig | None = None
    # Conversation mode
    mode: str | None = None
    intent_detection: IntentDetectionConfig | None = None
    # Stage primitive: declarative propose-then-consent block. Expanded
    # by IntentConfirmSynthesizer at load time into mode/response_template/
    # intent_detection/schema/transitions. The synthesizer strips the
    # primitive block after expansion, so by the time a StageConfig is
    # reconstructed from post-loader FSM metadata, this field is always
    # None — it only ever appears on author-written StageConfigs that
    # have not yet flowed through the loader.
    intent_confirm: dict[str, Any] | None = None
    # Tasks
    tasks: tuple[dict[str, Any], ...] = ()
    # Per-stage navigation keyword overrides
    navigation: dict[str, Any] | None = None
    # Collection mode (multi-record collection via MemoryBank)
    collection_mode: str | None = None
    collection_config: dict[str, Any] | None = None
    # Extraction control
    capture_mode: str | None = None
    extraction_scope: str | None = None
    extraction_grounding: str | None = None
    derivation_enabled: bool | None = None
    recovery_enabled: bool | None = None
    re_extract_on_entry: bool | str | None = None
    # Routing transforms
    routing_transforms: tuple[str, ...] = ()
    # Post-extraction tool calls with result-to-state mapping
    tool_result_mapping: tuple[dict[str, Any], ...] = ()
    # Debugging
    store_trace: bool | None = None
    verbose: bool | None = None

    def __post_init__(self) -> None:
        """Coerce the primitive/dict tuple fields from lists to tuples.

        Nested-dataclass fields (``transitions``, ``intent_detection``,
        ``context_generation``) are rebuilt by the inherited ``from_dict``;
        these tuple fields hold no nested config and therefore arrive as
        the raw lists they were serialized to.
        """
        for fname in _TUPLE_FIELDS:
            value = getattr(self, fname)
            if not isinstance(value, tuple):
                object.__setattr__(self, fname, tuple(value))

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict compatible with WizardConfigLoader.

        Iterates :func:`dataclasses.fields` so new fields added to the
        dataclass are serialized automatically.  Only nested dataclass
        fields (transitions, intent_detection, context_generation) and
        tuple→list coercion need explicit handling.
        """
        d: dict[str, Any] = {"name": self.name, "prompt": self.prompt}

        for f in dataclass_fields(self):
            if f.name in _REQUIRED_FIELDS or f.name in _NESTED_FIELDS:
                continue
            value = getattr(self, f.name)
            # Skip fields at their default value to minimize output
            if f.default is not dataclasses.MISSING and value == f.default:
                continue
            if f.name in _TUPLE_DICT_FIELDS:
                d[f.name] = [dict(item) for item in value]
            elif f.name in _TUPLE_PRIMITIVE_FIELDS:
                d[f.name] = list(value)
            else:
                d[f.name] = value

        # Nested dataclass serialization
        if self.transitions:
            d["transitions"] = [t.to_dict() for t in self.transitions]
        if self.context_generation is not None:
            d["context_generation"] = self.context_generation.to_dict()
        if self.intent_detection is not None:
            d["intent_detection"] = self.intent_detection.to_dict()
        return d


@dataclass(frozen=True)
class WizardConfig(StructuredConfig):
    """Immutable wizard configuration produced by WizardConfigBuilder.

    This is the validated output of the builder. Use ``to_dict()`` to
    get a dict compatible with ``WizardConfigLoader.load_from_dict()``,
    ``to_yaml()`` for YAML serialization, or ``to_file()`` to write
    directly to disk.

    ``from_dict`` is inherited from :class:`StructuredConfig`: the nested
    ``stages`` are rebuilt from raw dicts automatically and
    ``__post_init__`` coerces ``stages``/``global_tasks`` to tuples. The
    optional fields carry defaults so a ``to_dict`` that omits them
    round-trips. ``to_dict`` is overridden to omit empty sections.
    """

    name: str
    version: str
    description: str = ""
    settings: dict[str, Any] = dataclasses.field(default_factory=dict)
    stages: tuple[StageConfig, ...] = ()
    global_tasks: tuple[dict[str, Any], ...] = ()
    #: Each value is a whole wizard config, which is what
    #: ``WizardConfigLoader._load_single_subflow`` hands to
    #: ``load_from_dict`` and what ``wizard-subflows.md`` documents. A bare
    #: list of stages is what a caller supplies; the wrapping happens in
    #: :meth:`WizardConfigBuilder.add_subflow_network`, once, rather than
    #: at every surface that has to agree with the loader.
    subflows: dict[str, dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        """Coerce ``stages``/``global_tasks`` to tuples (lists when loaded).

        Unconditional, for the reason given on
        ``IntentDetectionConfig``: the guard was dead under the
        annotations and ``tuple`` of a tuple returns the one it was
        given.
        """
        object.__setattr__(self, "stages", tuple(self.stages))
        object.__setattr__(self, "global_tasks", tuple(self.global_tasks))

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict compatible with WizardConfigLoader.load_from_dict()."""
        d: dict[str, Any] = {
            "name": self.name,
            "version": self.version,
        }
        if self.description:
            d["description"] = self.description
        if self.settings:
            d["settings"] = dict(self.settings)
        d["stages"] = [s.to_dict() for s in self.stages]
        if self.global_tasks:
            d["global_tasks"] = [dict(t) for t in self.global_tasks]
        if self.subflows:
            d["subflows"] = {name: dict(config) for name, config in self.subflows.items()}
        return d

    def to_yaml(self) -> str:
        """Serialize as YAML string."""
        return yaml.dump(self.to_dict(), default_flow_style=False, sort_keys=False)

    def to_file(self, path: str | Path) -> None:
        """Write YAML to a file.

        Args:
            path: File path to write to. Parent directories are created
                if they do not exist.
        """
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(self.to_yaml(), encoding="utf-8")


class WizardConfigBuilder:
    """Fluent builder for wizard configurations.

    Provides setter methods for constructing wizard configs
    programmatically. Produces output compatible with
    ``WizardConfigLoader.load_from_dict()``.

    Example:
        ```python
        wizard = (
            WizardConfigBuilder("onboarding")
            .add_structured_stage("welcome", "What is your name?", is_start=True)
            .add_end_stage("done", "All set!")
            .add_transition("welcome", "done")
            .build()
        )
        ```
    """

    def __init__(self, name: str) -> None:
        """Initialize the builder.

        Args:
            name: Wizard identifier.
        """
        self._name = name
        self._version = "1.0"
        self._description = ""
        self._settings: dict[str, Any] = {}
        self._stages: list[StageConfig] = []
        self._pending_transitions: list[tuple[str, TransitionConfig]] = []
        self._pending_intents: list[tuple[str, IntentDetectionConfig]] = []
        self._global_tasks: list[dict[str, Any]] = []
        self._subflows: dict[str, dict[str, Any]] = {}
        self._tool_catalog: ToolCatalog | None = None

    # -- Metadata --

    def set_version(self, version: str) -> Self:
        """Set the wizard version.

        Args:
            version: Semantic version string.

        Returns:
            self for method chaining.
        """
        self._version = version
        return self

    def set_description(self, description: str) -> Self:
        """Set the wizard description.

        Args:
            description: Human-readable description.

        Returns:
            self for method chaining.
        """
        self._description = description
        return self

    # -- Settings --

    def set_settings(self, **kwargs: Any) -> Self:
        """Set wizard-level settings.

        Args:
            **kwargs: Settings such as tool_reasoning, max_tool_iterations,
                auto_advance_filled_stages, extraction_scope,
                conflict_strategy, timeout_seconds, etc.

        Returns:
            self for method chaining.
        """
        self._settings.update(kwargs)
        return self

    def set_navigation(self, navigation: dict[str, Any]) -> Self:
        """Set wizard-level navigation keyword configuration.

        Args:
            navigation: Dict with optional ``back``, ``skip``, ``restart``
                keys.  Each value is a dict with optional ``keywords``
                (list of strings) and ``enabled`` (bool) keys.

        Returns:
            self for method chaining.
        """
        self._settings["navigation"] = navigation
        return self

    def set_tool_catalog(self, catalog: ToolCatalog) -> Self:
        """Set a tool catalog for validation of stage tool references.

        When set, ``build()`` validates that all tool names referenced in
        stages exist in the catalog.

        Args:
            catalog: Tool catalog for name validation.

        Returns:
            self for method chaining.
        """
        self._tool_catalog = catalog
        return self

    # -- Stage addition --

    def add_conversation_stage(
        self,
        name: str,
        prompt: str,
        tools: list[str] | None = None,
        is_start: bool = False,
        suggestions: list[str] | None = None,
        intent_detection: dict[str, Any] | None = None,
        greeting_template: str | None = None,
        **kwargs: Any,
    ) -> Self:
        """Add a conversation-mode stage.

        Automatically sets ``mode: conversation``. Use this for
        free-form chat stages.

        Args:
            name: Stage identifier.
            prompt: User-facing prompt.
            tools: Available tool names.
            is_start: Whether this is the start stage.
            suggestions: Quick-reply suggestions.
            intent_detection: Intent detection config dict with
                ``method`` and ``intents`` keys.
            greeting_template: Template rendered once, as this stage's
                opening line, before the stage starts conversing.  Takes
                precedence over ``response_template``, which is therefore
                unreachable on a conversation stage that sets both — use
                ``clarification_template`` for the later turns.
            **kwargs: Additional StageConfig fields.

        Returns:
            self for method chaining.
        """
        intent_cfg = None
        if intent_detection is not None:
            intent_cfg = IntentDetectionConfig(
                method=intent_detection.get("method", "keyword"),
                intents=tuple(intent_detection.get("intents", [])),
            )
        stage = StageConfig(
            name=name,
            prompt=prompt,
            mode="conversation",
            tools=tuple(tools) if tools else (),
            is_start=is_start,
            suggestions=tuple(suggestions) if suggestions else (),
            intent_detection=intent_cfg,
            greeting_template=greeting_template,
            **kwargs,
        )
        self._stages.append(stage)
        return self

    def add_structured_stage(
        self,
        name: str,
        prompt: str,
        schema: dict[str, Any] | None = None,
        tools: list[str] | None = None,
        is_start: bool = False,
        is_end: bool = False,
        can_skip: bool = False,
        skip_default: dict[str, Any] | None = None,
        skip_default_mode: str | None = None,
        suggestions: list[str] | None = None,
        greeting_template: str | None = None,
        response_template: str | None = None,
        help_text: str | None = None,
        reasoning: str | None = None,
        reasoning_config: dict[str, Any] | None = None,
        max_iterations: int | None = None,
        context_generation: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Self:
        """Add a structured (data-collection) stage.

        Args:
            name: Stage identifier.
            prompt: User-facing prompt.
            schema: JSON Schema for input validation.
            tools: Available tool names.
            is_start: Whether this is the start stage.
            is_end: Whether this is an end stage.
            can_skip: Whether the user can skip this stage.
            skip_default: Values written into the collected data when
                the stage is skipped, as ``{key: value}``.  A key may
                instead give ``{"value": ..., "mode": "fill"}`` to
                override the block mode for itself alone.
            skip_default_mode: ``"fill"`` (write only where the key
                is unset -- ``None`` counts as unset, matching
                ``has()``) or ``"overwrite"`` (the default).
            suggestions: Quick-reply suggestions.
            greeting_template: Template rendered once, as this stage's
                opening line, and not repeated afterwards.  Unlike
                ``response_template`` it does not stand in for the
                stage's response, so the stage still extracts and still
                confirms on the user's first turn.
            response_template: Template-driven response (bypasses LLM).
            help_text: Help message for the user.
            reasoning: Registered strategy name (e.g. ``"react"``,
                ``"grounded"``) or ``"single"`` for direct LLM call.
            reasoning_config: Optional strategy-specific configuration
                dict forwarded to the strategy's ``from_config()``.
            max_iterations: Max iterations for ReAct reasoning.
            context_generation: LLM context generation config with
                ``variables`` key.
            **kwargs: Additional StageConfig fields.

        Returns:
            self for method chaining.
        """
        ctx_cfg = None
        if context_generation is not None:
            ctx_cfg = ContextGenerationConfig(
                variables=context_generation.get("variables", {}),
            )
        stage = StageConfig(
            name=name,
            prompt=prompt,
            schema=schema,
            tools=tuple(tools) if tools else (),
            is_start=is_start,
            is_end=is_end,
            can_skip=can_skip,
            skip_default=skip_default,
            skip_default_mode=skip_default_mode,
            suggestions=tuple(suggestions) if suggestions else (),
            greeting_template=greeting_template,
            response_template=response_template,
            help_text=help_text,
            reasoning=reasoning,
            reasoning_config=reasoning_config,
            max_iterations=max_iterations,
            context_generation=ctx_cfg,
            **kwargs,
        )
        self._stages.append(stage)
        return self

    def add_end_stage(
        self,
        name: str,
        prompt: str,
        **kwargs: Any,
    ) -> Self:
        """Add an end stage.

        Automatically sets ``is_end=True``.

        Args:
            name: Stage identifier.
            prompt: User-facing prompt.
            **kwargs: Additional StageConfig fields.

        Returns:
            self for method chaining.
        """
        stage = StageConfig(
            name=name,
            prompt=prompt,
            is_end=True,
            **kwargs,
        )
        self._stages.append(stage)
        return self

    def add_stage(self, stage: StageConfig) -> Self:
        """Add a pre-built StageConfig directly.

        Args:
            stage: A StageConfig instance.

        Returns:
            self for method chaining.
        """
        self._stages.append(stage)
        return self

    # -- Transitions --

    def add_transition(
        self,
        from_stage: str,
        to_stage: str,
        condition: str | None = None,
        transform: str | list[str] | None = None,
        priority: int | None = None,
        derive: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        subflow: dict[str, Any] | None = None,
    ) -> Self:
        """Add a transition between stages.

        Transitions are attached to their source stage when ``build()``
        is called. This allows stages and transitions to be added in
        any order.

        For subflow transitions, set ``to_stage="_subflow"`` and provide
        the ``subflow`` config dict.  The subflow network must be
        registered via :meth:`add_subflow_network`.

        Args:
            from_stage: Source stage name.
            to_stage: Target stage name (use ``"_subflow"`` for subflow
                transitions).
            condition: Python expression evaluated with ``data`` in scope.
            transform: Transform function name(s).
            priority: Evaluation priority (lower = first). A transition without
                one counts as its position in the stage's list.
            derive: Data derivation rules.
            metadata: Custom metadata.
            subflow: Subflow configuration dict with keys ``network``
                (name of the subflow network), ``return_stage`` (stage
                to return to in the parent after subflow completes),
                and optional ``data_mapping`` / ``result_mapping``.

        Returns:
            self for method chaining.
        """
        transition = TransitionConfig(
            target=to_stage,
            condition=condition,
            transform=transform,
            priority=priority,
            derive=derive,
            metadata=metadata,
            subflow=subflow,
        )
        self._pending_transitions.append((from_stage, transition))
        return self

    # -- Subflows --

    def add_subflow_network(
        self,
        name: str,
        stages: list[dict[str, Any]],
    ) -> Self:
        """Register a subflow network.

        Subflow networks are separate stage graphs that can be pushed
        onto the wizard's subflow stack via a ``_subflow`` transition.
        Each network must have its own ``is_start`` and ``is_end``
        stages.

        The network is stored as a wizard config of its own --
        ``{"name": name, "stages": [...]}`` -- because that is what the
        loader reads each ``subflows:`` value as, and what
        ``wizard-subflows.md`` shows. Callers still supply stages alone,
        since a subflow's own ``settings:`` is not read when it is pushed.

        Args:
            name: Network identifier referenced by
                ``transition(subflow={"network": name, ...})``.
            stages: List of stage dicts (same format as top-level
                stages).

        Returns:
            self for method chaining.
        """
        self._subflows[name] = {"name": name, "stages": [dict(s) for s in stages]}
        return self

    # -- Intent detection --

    def add_intent_detection(
        self,
        stage: str,
        method: str = "keyword",
        intents: list[dict[str, Any]] | None = None,
    ) -> Self:
        """Add intent detection to a stage.

        Intent detection is attached to its stage when ``build()``
        is called.

        Args:
            stage: Stage name to add intent detection to.
            method: Detection method (e.g., 'keyword', 'llm').
            intents: List of intent definitions, each with at least
                an ``id`` key and method-specific fields.

        Returns:
            self for method chaining.
        """
        intent_cfg = IntentDetectionConfig(
            method=method,
            intents=tuple(intents) if intents else (),
        )
        self._pending_intents.append((stage, intent_cfg))
        return self

    # -- Global tasks --

    def add_global_task(
        self,
        task_id: str,
        description: str,
        required: bool = True,
        depends_on: list[str] | None = None,
        completed_by: str | None = None,
        field_name: str | None = None,
        tool_name: str | None = None,
    ) -> Self:
        """Add a wizard-level (global) task.

        Args:
            task_id: Task identifier.
            description: Human-readable description.
            required: Whether the task must be completed.
            depends_on: Task IDs this depends on.
            completed_by: Completion mechanism.
            field_name: Field name for field-driven completion.
            tool_name: Tool name for tool-driven completion.

        Returns:
            self for method chaining.
        """
        task: dict[str, Any] = {
            "id": task_id,
            "description": description,
            "required": required,
        }
        if depends_on:
            task["depends_on"] = depends_on
        if completed_by is not None:
            task["completed_by"] = completed_by
        if field_name is not None:
            task["field_name"] = field_name
        if tool_name is not None:
            task["tool_name"] = tool_name
        self._global_tasks.append(task)
        return self

    # -- Output --

    def validate(self) -> ValidationResult:
        """Validate the current configuration without building.

        Returns:
            ValidationResult with any errors and warnings.
        """
        return self._validate(self._assemble_stages())

    def build(self) -> WizardConfig:
        """Build the immutable WizardConfig.

        Validates and raises ValueError if there are errors.

        Returns:
            Validated, immutable WizardConfig.

        Raises:
            ValueError: If the configuration has validation errors.
        """
        assembled = self._assemble_stages()
        result = self._validate(assembled)
        if not result.valid:
            raise ValueError(
                "Wizard configuration validation failed:\n"
                + "\n".join(f"  - {e}" for e in result.errors)
            )
        for warning in result.warnings:
            logger.warning("Wizard config warning: %s", warning)

        return WizardConfig(
            name=self._name,
            version=self._version,
            description=self._description,
            settings=dict(self._settings),
            stages=tuple(assembled),
            global_tasks=tuple(self._global_tasks),
            subflows=dict(self._subflows) if self._subflows else None,
        )

    # -- Roundtrip --

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> WizardConfigBuilder:
        """Create a builder pre-populated from a wizard config dict.

        Args:
            config: Wizard configuration dictionary (same format as
                YAML wizard configs).

        Returns:
            A new builder instance with the config loaded.
        """
        builder = cls(config.get("name", "wizard"))
        builder._version = config.get("version", "1.0")
        builder._description = config.get("description", "")
        builder._settings = dict(config.get("settings", {}))
        builder._global_tasks = [dict(t) for t in config.get("global_tasks", [])]

        for stage_dict in config.get("stages", []):
            stage = _stage_from_dict(stage_dict)
            builder._stages.append(stage)

        for name, subflow_config in config.get("subflows", {}).items():
            builder._subflows[name] = dict(subflow_config)

        return builder

    @classmethod
    def from_file(cls, path: str | Path) -> WizardConfigBuilder:
        """Create a builder from a wizard YAML file.

        Args:
            path: Path to a wizard YAML configuration file.

        Returns:
            A new builder instance with the config loaded.
        """
        file_path = Path(path)
        with file_path.open(encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return cls.from_dict(config)

    # -- Convenience factory --

    @classmethod
    def conversation_start(
        cls,
        name: str,
        prompt: str,
        tools: list[str] | None = None,
        tool_reasoning: str = "react",
        max_tool_iterations: int = 3,
    ) -> WizardConfigBuilder:
        """Create a builder pre-configured for the conversation-start pattern.

        This is the minimal unified wizard config: a single
        ``mode: conversation`` stage with tool reasoning enabled.

        Args:
            name: Wizard identifier.
            prompt: Conversation prompt.
            tools: Available tool names.
            tool_reasoning: Tool reasoning mode ('single' or 'react').
            max_tool_iterations: Max tool reasoning iterations.

        Returns:
            A pre-configured builder instance.
        """
        return (
            cls(name)
            .set_version("1.0.0")
            .set_settings(
                tool_reasoning=tool_reasoning,
                max_tool_iterations=max_tool_iterations,
            )
            .add_conversation_stage(
                name="conversation",
                prompt=prompt,
                tools=tools,
                is_start=True,
            )
        )

    # -- Private --

    def _assemble_stages(self) -> list[StageConfig]:
        """Assemble stages with their pending transitions and intents."""
        stage_map: dict[str, StageConfig] = {s.name: s for s in self._stages}

        # Attach pending transitions to their source stages
        transitions_by_stage: dict[str, list[TransitionConfig]] = {}
        for from_stage, transition in self._pending_transitions:
            transitions_by_stage.setdefault(from_stage, []).append(transition)

        # Attach pending intent detection to their stages
        intents_by_stage: dict[str, IntentDetectionConfig] = {}
        for stage_name, intent_cfg in self._pending_intents:
            intents_by_stage[stage_name] = intent_cfg

        assembled: list[StageConfig] = []
        for stage in self._stages:
            extra_transitions = transitions_by_stage.get(stage.name, [])
            intent_override = intents_by_stage.get(stage.name)

            merged = stage
            if extra_transitions or intent_override:
                # Rebuild stage with merged transitions and/or intent.
                # Uses dataclasses.replace to avoid manually enumerating
                # fields (which silently drops new fields when StageConfig
                # grows).
                new_transitions = stage.transitions + tuple(extra_transitions)
                new_intent = intent_override or stage.intent_detection
                merged = replace(
                    stage,
                    transitions=new_transitions,
                    intent_detection=new_intent,
                )
            assembled.append(merged)

        # Check for transitions referencing non-existent source stages
        for from_stage, _ in self._pending_transitions:
            if from_stage not in stage_map:
                # Will be caught by validation
                pass

        return assembled

    def _validate(self, stages: list[StageConfig]) -> ValidationResult:
        """Run wizard-specific validations."""
        result = ValidationResult.ok()

        # Must have at least one stage
        if not stages:
            return ValidationResult.error("Wizard must have at least one stage")

        stage_names = {s.name for s in stages}

        # Check for duplicate stage names. Reported once per repeated
        # name, not once per offending stage: the name is the whole
        # content of the message, so a second copy repeats itself.
        seen: set[str] = set()
        reported: set[str] = set()
        for stage in stages:
            if stage.name in seen and stage.name not in reported:
                result = result.merge(
                    ValidationResult.error(f"Duplicate stage name: '{stage.name}'")
                )
                reported.add(stage.name)
            seen.add(stage.name)

        # Exactly one start stage
        start_stages = [s for s in stages if s.is_start]
        if len(start_stages) == 0:
            result = result.merge(
                ValidationResult.error("Wizard must have exactly one start stage")
            )
        elif len(start_stages) > 1:
            names = [s.name for s in start_stages]
            result = result.merge(
                ValidationResult.error(f"Wizard has multiple start stages: {names}")
            )

        # All transition targets reference existing stages. Reported once
        # per (stage, target): the message names both and nothing else,
        # so two transitions to the same missing stage are one finding.
        unknown_targets: set[tuple[str, str]] = set()
        for stage in stages:
            for transition in stage.transitions:
                if transition.target in stage_names or transition.target == "_subflow":
                    continue
                if (stage.name, transition.target) in unknown_targets:
                    continue
                unknown_targets.add((stage.name, transition.target))
                result = result.merge(
                    ValidationResult.error(
                        f"Stage '{stage.name}' has transition to "
                        f"unknown stage '{transition.target}'"
                    )
                )

        # Check for transitions from non-existent source stages
        for from_stage, transition in self._pending_transitions:
            if from_stage not in stage_names:
                result = result.merge(
                    ValidationResult.error(
                        f"Transition from unknown stage '{from_stage}' to '{transition.target}'"
                    )
                )

        # Check for intent detection on non-existent stages
        for stage_name, _ in self._pending_intents:
            if stage_name not in stage_names:
                result = result.merge(
                    ValidationResult.error(
                        f"Intent detection references unknown stage '{stage_name}'"
                    )
                )

        # Validate reasoning values — accept any registered strategy name
        # or the built-in "single" (direct manager.complete path).
        from dataknobs_bots.reasoning.registry import get_registry

        registry = get_registry()
        valid_reasoning = {"single"} | set(registry.list_keys())
        for stage in stages:
            if stage.reasoning is not None and stage.reasoning.lower() not in valid_reasoning:
                result = result.merge(
                    ValidationResult.error(
                        f"Stage '{stage.name}' has invalid reasoning "
                        f"value '{stage.reasoning}'. "
                        f"Valid values: {sorted(valid_reasoning)}"
                    )
                )

        # Validate mode values
        for stage in stages:
            if stage.mode is not None and stage.mode not in _VALID_MODE:
                result = result.merge(
                    ValidationResult.error(
                        f"Stage '{stage.name}' has invalid mode "
                        f"value '{stage.mode}'. "
                        f"Valid values: {sorted(_VALID_MODE)}"
                    )
                )

        # Warnings: max_iterations without reasoning
        for stage in stages:
            if stage.max_iterations is not None and stage.reasoning is None:
                result = result.merge(
                    ValidationResult.warning(
                        f"Stage '{stage.name}' sets max_iterations but has no reasoning mode"
                    )
                )

        # Warnings: end stages with transitions
        for stage in stages:
            if stage.is_end and stage.transitions:
                result = result.merge(
                    ValidationResult.warning(
                        f"End stage '{stage.name}' has transitions that will never be followed"
                    )
                )

        # Warnings: orphan stages (unreachable from start)
        if start_stages and len(stages) > 1:
            reachable = _find_reachable(stages, start_stages[0].name)
            for stage in stages:
                if stage.name not in reachable and not stage.is_start:
                    result = result.merge(
                        ValidationResult.warning(
                            f"Stage '{stage.name}' is not reachable from the start stage"
                        )
                    )

        # Warnings: pure LLM-driven data-collection stages
        for stage in stages:
            if (
                not stage.is_end
                and stage.mode != "conversation"
                and not stage.schema
                and not stage.response_template
            ):
                result = result.merge(
                    ValidationResult.warning(
                        f"Stage '{stage.name}' has no schema and no "
                        f"response_template — pure LLM-driven stages "
                        f"are unreliable for data collection"
                    )
                )

        # Warnings: a greeting leaves a conversation stage's
        # response_template unreachable (mirrors the loader's check, so a
        # config built here is told before it is ever loaded)
        for stage in stages:
            if stage.mode == "conversation" and stage.greeting_template and stage.response_template:
                result = result.merge(
                    ValidationResult.warning(
                        f"Stage '{stage.name}' sets both greeting_template "
                        f"and response_template on a conversation-mode "
                        f"stage — response_template is unreachable; use "
                        f"clarification_template for later turns"
                    )
                )

        # Warnings: Python str.format() in templates (should be Jinja2)
        _fmt_re = re.compile(r"(?<!\{)\{(\w+)\}(?!\})")
        for stage in stages:
            for field_name in (
                "greeting_template",
                "response_template",
                "clarification_template",
                "confirmation_template",
            ):
                text = getattr(stage, field_name)
                if not text:
                    continue
                match = _fmt_re.search(text)
                if match:
                    result = result.merge(
                        ValidationResult.warning(
                            f"Stage '{stage.name}' {field_name} uses "
                            f"Python format syntax {{{match.group(1)}}} — "
                            f"did you mean Jinja2 {{{{ {match.group(1)} }}}}?"
                        )
                    )

        # Catalog validation: check stage tool names exist in catalog
        if self._tool_catalog is not None:
            for stage in stages:
                for tool_name in stage.tools:
                    if not self._tool_catalog.has(tool_name):
                        result = result.merge(
                            ValidationResult.error(
                                f"Stage '{stage.name}' references unknown tool: '{tool_name}'"
                            )
                        )

        return result


def _find_reachable(stages: list[StageConfig], start: str) -> set[str]:
    """Find all stages reachable from a start stage via BFS."""
    adjacency: dict[str, list[str]] = {}
    for stage in stages:
        targets = [t.target for t in stage.transitions if t.target != "_subflow"]
        adjacency[stage.name] = targets

    visited: set[str] = set()
    queue: deque[str] = deque([start])
    while queue:
        current = queue.popleft()
        if current in visited:
            continue
        visited.add(current)
        for target in adjacency.get(current, []):
            if target not in visited:
                queue.append(target)
    return visited


def _stage_from_dict(d: dict[str, Any]) -> StageConfig:
    """Construct a StageConfig from a wizard config stage dict.

    Delegates to :meth:`StageConfig.from_dict` which iterates its own
    dataclass fields, so new fields are picked up automatically.
    """
    return StageConfig.from_dict(d)
