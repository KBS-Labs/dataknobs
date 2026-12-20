# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Configuration schema definitions for FSM using Pydantic.

This module defines the schema for FSM configuration files, including:
- Data mode configuration
- Resource definitions
- Streaming configuration
- FSM definition
- Network definition
- State definition
- Arc definition
"""

import logging
from enum import Enum
from typing import Annotated, Any, Dict, List, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dataknobs_config import deep_merge

from dataknobs_fsm.core.arc import DataIsolationMode
from dataknobs_fsm.core.data_modes import DataHandlingMode
from dataknobs_fsm.core.modes import TraversalStrategy
from dataknobs_fsm.functions.base import ResourceConfig as RuntimeResourceConfig

logger = logging.getLogger(__name__)


class ResourceType(str, Enum):
    """Available resource types."""

    DATABASE = "database"
    ASYNC_DATABASE = "async_database"
    FILESYSTEM = "filesystem"
    HTTP = "http"
    LLM = "llm"
    VECTOR_STORE = "vector_store"
    CUSTOM = "custom"


ExecutionStrategy = TraversalStrategy
"""The values ``execution_strategy`` takes: the engine's own, under this module's name."""


class _StrictModel(BaseModel):
    """Base for every configuration model: an unknown key is an error.

    Pydantic's default is to discard a key no field declares, which made a
    block written one level too deep --- or a field name with a typo in it ---
    do nothing and say nothing. That was never a decision about this schema; it
    was the default surviving in a file whose strictness about *values* is
    deliberate, so an unknown ``type`` raised while an unknown key did not.

    Inheriting the setting rather than repeating it on ten models is what makes
    an eleventh strict by construction. ``tests/test_unknown_config_keys_are_refused.py``
    walks this module and fails on a model that is not.

    A configuration still carries data the schema has no field for --- through
    ``metadata`` on the FSM, network, state and arc, ``config`` on a resource,
    and ``params`` on a function reference. Refusing an unknown key routes that
    data to the field built for it instead of dropping it.
    """

    model_config = ConfigDict(extra="forbid")


#: A name this document writes: what it calls a resource, a state, a network
#: or the FSM itself, and how one part of the document refers to another.
#:
#: Empty is refused because every falsy guard downstream reads an empty name
#: as an *absent* one, and the two mean opposite things here. A state that
#: requires a resource named ``''`` is skipped by both acquisition loops in
#: the async engine and runs without it; a final state named ``''`` is
#: invisible to the engine's termination check; a main network named ``''``
#: answers ``FSM.get_outgoing_arcs`` with no arcs. Each was measured, and each
#: is silent --- the document says one thing and the run does the other with
#: nothing reported. ``FunctionReference`` had already reached this conclusion
#: for the one name it thought about: it refuses a builtin or registered
#: function on ``not self.name``, which an empty string is. This is the same
#: rule for the rest.
#:
#: Whitespace is *not* refused. ``'  '`` is truthy, so nothing downstream
#: mistakes it for an absent name, and what a name may contain is a separate
#: question from whether there is one.
NonEmptyName = Annotated[str, Field(min_length=1)]


class FunctionReference(_StrictModel):
    """Reference to a function."""

    type: Literal["builtin", "custom", "inline", "registered"]
    name: str | None = None
    module: str | None = None
    code: str | None = None
    params: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_reference(self) -> "FunctionReference":
        """Validate that the reference has required fields based on type."""
        if self.type == "builtin" and not self.name:
            raise ValueError("Builtin functions require a 'name'")
        if self.type == "custom" and not (self.module and self.name):
            raise ValueError("Custom functions require both 'module' and 'name'")
        if self.type == "inline" and not self.code:
            raise ValueError("Inline functions require 'code'")
        if self.type == "registered" and not self.name:
            raise ValueError("Registered functions require a 'name'")
        return self


class DataModeConfig(_StrictModel):
    """Configuration for data handling modes."""

    default: DataHandlingMode = DataHandlingMode.COPY
    state_overrides: Dict[str, DataHandlingMode] = Field(default_factory=dict)
    copy_config: Dict[str, Any] = Field(default_factory=dict)
    reference_config: Dict[str, Any] = Field(default_factory=dict)
    direct_config: Dict[str, Any] = Field(default_factory=dict)


class StreamConfig(_StrictModel):
    """Configuration for streaming support."""

    enabled: bool = False
    chunk_size: int = Field(default=1000, ge=1)
    parallelism: int = Field(default=1, ge=1)
    memory_limit_mb: int | None = Field(default=None, ge=1)
    backpressure_threshold: float = Field(default=0.8, ge=0, le=1)
    format: str | None = None


class ResourceConfig(_StrictModel):
    """Configuration for a resource, as a configuration document declares it.

    This is the YAML-facing shape. The runtime shape is
    :class:`dataknobs_fsm.functions.base.ResourceConfig` --- same concept,
    different field names --- and :meth:`to_runtime` is the one place the two
    are mapped onto each other.
    """

    name: NonEmptyName
    type: ResourceType
    config: Dict[str, Any] = Field(default_factory=dict)
    connection_pool_size: int = Field(default=10, ge=1)
    timeout_seconds: int = Field(default=30, ge=1)
    retry_attempts: int = Field(default=3, ge=0)
    retry_delay_seconds: float = Field(default=1.0, ge=0)
    health_check_interval: int | None = Field(default=None, ge=1)

    def to_runtime(self) -> RuntimeResourceConfig:
        """This resource as the runtime type a state actually holds.

        ``StateDefinition.resource_requirements`` is declared
        ``List[functions.base.ResourceConfig]`` --- ``core`` imports the
        runtime type and imports nothing from this package --- so translating
        at this boundary is what the layering already says should happen. It
        had never been done: the builder put *this* class into that field, and
        four readers downstream each grew a hedge for whichever shape reached
        them.

        The two retry fields travel together in ``retry_policy`` under the
        names declared here. That field is an open ``Dict`` nothing in this
        package reads, so carrying the source's own names keeps the mapping
        lossless and invents no vocabulary for a reader to have to learn.
        """
        return RuntimeResourceConfig(
            name=self.name,
            type=self.type.value,
            connection_params=dict(self.config),
            pool_size=self.connection_pool_size,
            timeout=float(self.timeout_seconds),
            retry_policy={
                "retry_attempts": self.retry_attempts,
                "retry_delay_seconds": self.retry_delay_seconds,
            },
            health_check_interval=(
                float(self.health_check_interval)
                if self.health_check_interval is not None
                else None
            ),
        )


class ArcConfig(_StrictModel):
    """Configuration for an arc."""

    target: NonEmptyName
    condition: FunctionReference | None = None
    transform: FunctionReference | list[FunctionReference] | None = None
    #: Resources the arc's transform/condition require. Either a list of
    #: resource names (``["db"]`` → role==name) or a ``{role: name}`` map
    #: (``{"database": "primary_db"}``) to bind a logical role to a concrete
    #: resource for role-based access via ``FunctionContext.resource_for_role``.
    resources: List[NonEmptyName] | Dict[str, NonEmptyName] = Field(default_factory=list)
    priority: int = Field(default=0)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class PushArcConfig(ArcConfig):
    """Configuration for a push arc to another network."""

    target_network: NonEmptyName
    return_state: NonEmptyName | None = None
    # Push-arc data isolation across the sub-network boundary. Uses the runtime
    # isolation enum (copy/reference/serialize) so the configured value flows
    # straight to ``PushArc.isolation_mode`` with no translation. This is a
    # distinct concept from ``StateConfig.data_mode`` (the state-level data
    # handling mode, copy/reference/direct); ``direct`` is not a valid push-arc
    # isolation value.
    data_isolation: DataIsolationMode = DataIsolationMode.COPY
    # Field mapping for the parent→child data crossing (``{parent_field:
    # child_field}``) and the child→parent result crossing (``{child_field:
    # parent_field}``). These thread straight to ``PushArc.data_mapping`` /
    # ``PushArc.result_mapping``; without them a config-authored mapping was
    # silently dropped at build time (the runtime arc always carried empty
    # mappings, so ``result_mapping`` was inexpressible from config).
    data_mapping: Dict[str, str] = Field(default_factory=dict)
    result_mapping: Dict[str, str] = Field(default_factory=dict)


class StateConfig(_StrictModel):
    """Configuration for a state."""

    name: NonEmptyName
    data_schema: Dict[str, Any] | None = Field(default=None, alias="schema")
    pre_validators: List[FunctionReference] = Field(default_factory=list)
    validators: List[FunctionReference] = Field(default_factory=list)
    transforms: List[FunctionReference] = Field(default_factory=list)
    arcs: List[Union[ArcConfig, PushArcConfig]] = Field(default_factory=list)
    resources: List[NonEmptyName] = Field(default_factory=list)
    data_mode: DataHandlingMode | None = None
    is_start: bool = False
    is_end: bool = False
    emit_output: bool = True
    run_on_failure: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # Allow both 'schema' and 'data_schema'; the extras setting is inherited.
    model_config = ConfigDict(populate_by_name=True)

    @field_validator("arcs", mode="before")
    @classmethod
    def validate_arcs(cls, v: List[Any]) -> List[Union[ArcConfig, PushArcConfig]]:
        """Validate and convert arc configurations."""
        result = []
        for arc in v:
            if isinstance(arc, dict):
                if "target_network" in arc:
                    result.append(PushArcConfig(**arc))
                else:
                    result.append(ArcConfig(**arc))  # type: ignore
            else:
                result.append(arc)
        return result  # type: ignore


class NetworkConfig(_StrictModel):
    """Configuration for a state network."""

    name: NonEmptyName
    states: List[StateConfig]
    resources: List[NonEmptyName] = Field(default_factory=list)
    streaming: StreamConfig | None = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_network(self) -> "NetworkConfig":
        """Validate network consistency."""
        state_names = {state.name for state in self.states}

        # Validate arc targets exist
        for state in self.states:
            for arc in state.arcs:
                if isinstance(arc, ArcConfig) and arc.target not in state_names:
                    raise ValueError(f"Arc target '{arc.target}' not found in network")

        # Validate at least one start state
        start_states = [s for s in self.states if s.is_start]
        if not start_states:
            raise ValueError("Network must have at least one start state")

        return self


class FSMConfig(_StrictModel):
    """Complete FSM configuration."""

    name: NonEmptyName
    version: str = "1.0.0"
    description: str | None = None

    # Data handling
    data_mode: DataModeConfig = Field(default_factory=DataModeConfig)

    # Resources
    resources: List[ResourceConfig] = Field(default_factory=list)

    # Networks
    networks: List[NetworkConfig]
    main_network: NonEmptyName

    # Execution
    execution_strategy: ExecutionStrategy = ExecutionStrategy.DEPTH_FIRST
    max_transitions: int = Field(default=1000, ge=1)
    timeout_seconds: int | None = Field(default=None, ge=1)

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("execution_strategy", mode="before")
    @classmethod
    def _refuse_removed_stream_optimized(cls, value: Any) -> Any:
        """Say what to write in place of a strategy that was removed.

        ``stream_optimized`` preferred arcs that support streaming, a property
        no arc has, so it ran depth-first.
        """
        if value == "stream_optimized":
            raise ValueError(
                "'stream_optimized' was removed: no arc declares whether it streams, so it "
                "chose arcs exactly as 'depth_first' does. Use 'depth_first' to keep that."
            )
        return value

    @model_validator(mode="before")
    @classmethod
    def _warn_and_drop_removed_transaction_key(cls, data: Any) -> Any:
        """Warn when a configuration carries a removed ``transaction`` block.

        The strategy-based transaction coordinator was removed; it configured an
        in-memory coordinator that never drove database commit/rollback. A
        leftover ``transaction:`` block is now ignored. Database atomicity is
        provided by the AsyncDatabase.transaction() primitive, the
        DatabaseTransaction function, and BatchCommit(atomicity="require").

        The key is dropped here so that it never reaches the extras check every
        model now applies. That check exists to refuse a key the schema does not
        know; this one is known, and known to be obsolete, so it is answered
        with a migration signal rather than a failed load. The distinction is
        that this key *was* valid --- which is what a misspelling or a
        misplacement never was --- and a configuration written against an
        earlier version should be told what to change rather than stopped.

        A copy is returned rather than the caller's own mapping mutated: this
        validator can be reached through ``model_validate`` with a dictionary
        the caller still holds.
        """
        if isinstance(data, dict) and "transaction" in data:
            logger.warning(
                "'transaction' configuration is no longer supported and will be "
                "ignored; it configured an in-memory coordinator that never drove "
                "database commit/rollback. Use the AsyncDatabase.transaction() "
                "primitive, the DatabaseTransaction function, or "
                "BatchCommit(atomicity='require') for database atomicity."
            )
            return {key: value for key, value in data.items() if key != "transaction"}
        return data

    @model_validator(mode="after")
    def validate_fsm(self) -> "FSMConfig":
        """Validate FSM configuration consistency."""
        # Validate main network exists
        network_names = {net.name for net in self.networks}
        if self.main_network not in network_names:
            raise ValueError(f"Main network '{self.main_network}' not found")

        # Validate resource references
        resource_names = {res.name for res in self.resources}
        for network in self.networks:
            for res_name in network.resources:
                if res_name not in resource_names:
                    raise ValueError(f"Resource '{res_name}' not found in FSM resources")

            for state in network.states:
                for res_name in state.resources:
                    if res_name not in resource_names:
                        raise ValueError(f"Resource '{res_name}' not found in FSM resources")

        return self


class UseCaseTemplate(str, Enum):
    """Pre-defined use case templates."""

    DATABASE_ETL = "database_etl"
    FILE_PROCESSING = "file_processing"
    API_ORCHESTRATION = "api_orchestration"
    LLM_WORKFLOW = "llm_workflow"
    DATA_VALIDATION = "data_validation"
    STREAM_PROCESSING = "stream_processing"


class TemplateConfig(_StrictModel):
    """Configuration for using a template."""

    template: UseCaseTemplate
    params: Dict[str, Any] = Field(default_factory=dict)
    overrides: Dict[str, Any] = Field(default_factory=dict)


def generate_json_schema() -> Dict[str, Any]:
    """Generate JSON schema for FSM configuration.

    Returns:
        JSON schema as a dictionary.
    """
    return FSMConfig.model_json_schema()


def validate_config(config: Dict[str, Any]) -> FSMConfig:
    """Validate a configuration dictionary.

    Args:
        config: Configuration dictionary.

    Returns:
        Validated FSMConfig instance.

    Raises:
        ValidationError: If configuration is invalid.
    """
    return FSMConfig(**config)


# Template definitions
TEMPLATES: Dict[UseCaseTemplate, Dict[str, Any]] = {
    UseCaseTemplate.DATABASE_ETL: {
        "data_mode": {
            "default": DataHandlingMode.COPY,
        },
        "execution_strategy": ExecutionStrategy.RESOURCE_OPTIMIZED,
    },
    UseCaseTemplate.FILE_PROCESSING: {
        "data_mode": {
            "default": DataHandlingMode.REFERENCE,
        },
        "execution_strategy": ExecutionStrategy.DEPTH_FIRST,
    },
    UseCaseTemplate.API_ORCHESTRATION: {
        "data_mode": {
            "default": DataHandlingMode.COPY,
        },
        "execution_strategy": ExecutionStrategy.DEPTH_FIRST,
    },
    UseCaseTemplate.LLM_WORKFLOW: {
        "data_mode": {
            "default": DataHandlingMode.COPY,
        },
        "execution_strategy": ExecutionStrategy.RESOURCE_OPTIMIZED,
    },
    UseCaseTemplate.DATA_VALIDATION: {
        "data_mode": {
            "default": DataHandlingMode.DIRECT,
        },
        "execution_strategy": ExecutionStrategy.DEPTH_FIRST,
    },
    UseCaseTemplate.STREAM_PROCESSING: {
        "data_mode": {
            "default": DataHandlingMode.REFERENCE,
        },
        "execution_strategy": ExecutionStrategy.DEPTH_FIRST,
    },
}


def apply_template(
    template: UseCaseTemplate,
    params: Dict[str, Any] | None = None,
    overrides: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Apply a use case template to generate configuration.

    Args:
        template: Template to apply.
        params: Template parameters.
        overrides: Configuration overrides.

    Returns:
        Configuration dictionary.
    """
    import copy

    # Deep, and load-bearing. `deep_merge` copies shallowly, so returning a
    # merge of TEMPLATES[template] directly would hand back a config sharing
    # nested subtrees with this module-level constant -- a caller mutating a
    # nested section of the result would corrupt the template for the rest of
    # the process. Keep this even though the merge below no longer mutates.
    config = copy.deepcopy(TEMPLATES[template])

    # Apply parameters (template-specific logic can go here)
    if params:
        # This would contain template-specific parameter application
        pass

    # Apply overrides
    if overrides:
        config = deep_merge(config, overrides)

    return config
