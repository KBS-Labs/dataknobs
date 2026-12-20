# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""FSM builder for constructing FSM instances from configuration.

This module provides the FSMBuilder class that constructs executable FSM
instances from configuration objects, including:
- Resource registration and initialization
- Function resolution and registration
- Network and state construction
- Validation of completeness

It also provides :func:`build_fsm`, the standard way to create an FSM from
raw configuration with optional custom functions.
"""

import importlib
import inspect
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Callable, Dict, List, Type

from dataknobs_common.callbacks import is_async_callable
from dataknobs_common.imports import resolve_class

from dataknobs_fsm.config.schema import (
    ArcConfig,
    FSMConfig,
    FunctionReference,
    NetworkConfig,
    PushArcConfig,
    ResourceConfig,
    ResourceType,
    StateConfig,
)
from dataknobs_fsm.core.arc import ArcDefinition, PushArc, TransformSpec
from dataknobs_fsm.core.data_modes import DataHandler, DataHandlingMode, get_data_handler
from dataknobs_fsm.core.data_wrapper import ensure_dict
from dataknobs_fsm.core.network import StateNetwork
from dataknobs_fsm.core.state import StateDefinition, StateSchema, StateType
from dataknobs_fsm.core.fsm import FSM as CoreFSMClass  # noqa: N811
from dataknobs_fsm.execution.context import ExecutionContext
from dataknobs_fsm.functions.base import (
    INTERFACE_METHODS,
    IStateTestFunction,
    ITransformFunction,
    IValidationFunction,
    RegisteredFunction,
    accepts_context,
)
from dataknobs_fsm.resources.base import IResourceProvider
from dataknobs_fsm.resources.manager import ResourceManager
from dataknobs_fsm.functions.manager import FunctionManager, FunctionSource


class _ResolvedLibraryFunction:
    """Engine-invocation adapter over a materialized FSM library function.

    The built-in / custom function library follows a ``(data) -> dict | bool``
    (optionally ``(data, context)``) convention, while the engine invokes a
    resolved function either as ``obj.transform(data, ctx)`` /
    ``obj.validate(data, ctx)`` (method style) or as ``obj(data, ctx)``
    (callable style), and routes ``ITransformFunction`` transforms by an
    ``interface`` marker (see ``AsyncExecutionEngine._is_interface_transform``).

    This adapter exposes that contract over a materialized instance (e.g. a
    ``FieldMapper`` from ``transformers.map_fields(mapping=...)`` or a
    ``RequiredFieldsValidator(fields=...)``): it forwards to the instance's
    interface method with a plain ``dict`` (never a ``StateDataWrapper``),
    supplies ``context`` only when the implementation accepts it, and leaves the
    return value for the engine to normalize (it already handles
    ``ExecutionResult`` / ``dict`` / ``bool``). Returned directly by
    :meth:`FSMBuilder._resolve_function` with ``_is_wrapped`` set, so the builder
    does not re-wrap it and the shared function manager is left untouched.
    """

    def __init__(self, instance: Any, interface: type) -> None:
        self._instance = instance
        # Read by AsyncExecutionEngine._is_interface_transform to dispatch the
        # deterministic (dict, context) signature for transforms.
        self.interface = interface
        self._method_name = INTERFACE_METHODS[interface]
        self._impl = getattr(instance, self._method_name)
        self._accepts_context = accepts_context(self._impl)
        self.__name__ = type(instance).__name__
        # Tell FSMBuilder._resolve_function not to re-wrap this object.
        self._is_wrapped = True

    def _invoke(self, data: Any, context: Any) -> Any:
        plain = ensure_dict(data)
        if self._accepts_context:
            return self._impl(plain, context)
        return self._impl(plain)

    def transform(self, data: Any, context: Any = None, **_: Any) -> Any:
        return self._invoke(data, context)

    def validate(self, data: Any, context: Any = None, **_: Any) -> Any:
        return self._invoke(data, context)

    def test(self, data: Any, context: Any = None, **_: Any) -> Any:
        result = self._invoke(data, context)
        return result if isinstance(result, tuple) else (bool(result), None)

    def should_end(self, data: Any, context: Any = None, **_: Any) -> Any:
        result = self._invoke(data, context)
        return result if isinstance(result, tuple) else (bool(result), None)

    def __call__(self, data: Any, context: Any = None, **kwargs: Any) -> Any:
        return getattr(self, self._method_name)(data, context, **kwargs)

    def get_transform_description(self) -> str:
        return f"Library transform: {self.__name__}"

    def get_validation_rules(self) -> Dict[str, Any]:
        return {"name": self.__name__}

    def get_test_description(self) -> str:
        return f"Library test: {self.__name__}"

    def get_end_condition(self) -> str:
        return f"Library end test: {self.__name__}"


class _AsyncResolvedLibraryFunction(_ResolvedLibraryFunction):
    """Async adapter for a materialized library method that is ``async def``.

    A *custom* class may implement ``async def transform`` /
    ``async def validate`` / ``async def test`` / ``async def should_end``. The
    synchronous :class:`_ResolvedLibraryFunction` would call such an impl and
    return the *un-awaited coroutine*, which the engine would silently store as
    transform data / coerce to a bool — a quietly wrong result. This variant
    exposes genuine ``async def`` interface methods (and an async ``__call__``)
    so every engine dispatch path awaits the coroutine: the state-transform
    path detects ``_is_async``; the arc-transform, pre-validator, and
    arc-condition paths await any returned coroutine; and the post-entry
    validator path detects the coroutine-function ``validate``.

    The sync adapter remains the default so a synchronous library transform is
    still dispatched off the event loop (the engine's executor offload),
    preserving non-blocking behavior; only genuinely async impls take this path.
    """

    def __init__(self, instance: Any, interface: type) -> None:
        super().__init__(instance, interface)
        # Read by AsyncExecutionEngine._invoke_state_transform's async detection
        # so the interface-transform path awaits rather than offloading.
        self._is_async = True

    async def _ainvoke(self, data: Any, context: Any) -> Any:
        plain = ensure_dict(data)
        if self._accepts_context:
            return await self._impl(plain, context)
        return await self._impl(plain)

    async def transform(self, data: Any, context: Any = None, **_: Any) -> Any:
        return await self._ainvoke(data, context)

    async def validate(self, data: Any, context: Any = None, **_: Any) -> Any:
        return await self._ainvoke(data, context)

    async def test(self, data: Any, context: Any = None, **_: Any) -> Any:
        result = await self._ainvoke(data, context)
        return result if isinstance(result, tuple) else (bool(result), None)

    async def should_end(self, data: Any, context: Any = None, **_: Any) -> Any:
        result = await self._ainvoke(data, context)
        return result if isinstance(result, tuple) else (bool(result), None)

    async def __call__(self, data: Any, context: Any = None, **kwargs: Any) -> Any:
        return await getattr(self, self._method_name)(data, context, **kwargs)


def _declared(value: str | None, ref_type: str, field: str) -> str:
    """The field a ``FunctionReference`` of this type is required to carry.

    ``FunctionReference.validate_reference`` enforces this at construction, so
    the ``None`` branch is not a case the config can reach --- it is where the
    schema's guarantee is written down in a form the reader (and the type
    checker) can follow to the call sites.
    """
    if value is None:
        raise ValueError(f"A '{ref_type}' function reference requires '{field}'")
    return value


class FSMBuilder:
    """Build executable FSM instances from configuration."""

    def __init__(self) -> None:
        """Initialize the FSMBuilder."""
        self._resource_manager = ResourceManager()
        self._function_manager = FunctionManager()
        self._networks: Dict[str, StateNetwork] = {}
        self._data_handlers: Dict[DataHandlingMode, DataHandler] = {}

        # Register built-in functions on initialization
        self._register_builtin_functions()

    def build(self, config: FSMConfig) -> CoreFSMClass:
        """Build an FSM instance from configuration.

        Args:
            config: FSM configuration.

        Returns:
            Executable FSM instance.

        Raises:
            ValueError: If configuration is invalid or incomplete.
        """
        # Clear previous build state
        self._networks.clear()

        # 1. Register resources
        self._register_resources(config.resources)

        # 2. Initialize data handlers
        self._init_data_handlers(config.data_mode)

        # 3. Build networks
        for network_config in config.networks:
            network = self._build_network(network_config, config)
            self._networks[network.name] = network

        # 4. Validate completeness
        self._validate_completeness(config)

        # 5. Create core FSM instance
        from dataknobs_fsm.core.modes import ProcessingMode as CoreDataMode
        from dataknobs_fsm.core.modes import TransactionMode as CoreTransactionMode

        # Map config modes to core modes
        data_mode = CoreDataMode.SINGLE  # Default to SINGLE for now
        transaction_mode = CoreTransactionMode.NONE  # Default to NONE

        fsm = CoreFSMClass(
            name=config.name,
            data_mode=data_mode,
            transaction_mode=transaction_mode,
            description=config.description,
            resource_manager=self._resource_manager,
            execution_strategy=config.execution_strategy,
        )

        # Store config in FSM for reference
        fsm.config = config

        # Register all functions from builder into core FSM's function registry
        for func_name in self._function_manager.list_functions():
            wrapper = self._function_manager.get_function(func_name)
            if wrapper:
                # The FSM's function registry expects callable functions
                # If it's a FunctionWrapper, get the actual function
                if hasattr(wrapper, "func"):
                    fsm.function_registry.register(func_name, wrapper.func)
                else:
                    fsm.function_registry.register(func_name, wrapper)

        # Add networks to FSM
        for network_name, network in self._networks.items():
            fsm.add_network(network, is_main=(network_name == config.main_network))

        # Return the core FSM directly
        return fsm

    def register_function(self, name: str, func: RegisteredFunction) -> None:
        """Register a custom function.

        Args:
            name: Function name for reference in configuration.
            func: Function implementation.
        """
        self._function_manager.register_function(name, func, FunctionSource.REGISTERED)

    def _register_builtin_functions(self) -> None:
        """Register built-in functions from the library."""
        # Import built-in function modules
        try:
            from dataknobs_fsm.functions.library import validators, transformers

            # Register validators
            for name in dir(validators):
                if not name.startswith("_"):
                    obj = getattr(validators, name)
                    if callable(obj):
                        self._function_manager.register_function(
                            f"validators.{name}", obj, FunctionSource.BUILTIN
                        )

            # Register transformers
            for name in dir(transformers):
                if not name.startswith("_"):
                    obj = getattr(transformers, name)
                    if callable(obj):
                        self._function_manager.register_function(
                            f"transformers.{name}", obj, FunctionSource.BUILTIN
                        )

        except ImportError:
            # Built-in functions not yet implemented
            pass

    def _register_resources(self, resources: List[ResourceConfig]) -> None:
        """Register resources with the resource manager.

        Args:
            resources: Resource configurations.
        """
        for resource_config in resources:
            resource = self._create_resource(resource_config)
            self._resource_manager.register_provider(resource_config.name, resource)

    def _create_resource(self, config: ResourceConfig) -> IResourceProvider:
        """Create a resource instance from configuration.

        Args:
            config: Resource configuration.

        Returns:
            Resource provider instance.

        Raises:
            ValueError: If resource type is not supported.
            DottedPathError: If a ``custom`` resource's ``class`` cannot be
                resolved.
            DottedPathTypeError: If it resolves to something that is not an
                :class:`IResourceProvider`.
        """
        # `IResourceProvider`, not the similarly-named `IResource` in
        # `functions.base`: the two are unrelated hierarchies, and the one
        # every resource here actually satisfies — and the one
        # `ResourceManager.register_provider` declares as its parameter — is
        # this one. The annotation used to name the other, which typed as
        # correct only because `getattr` returned `Any`.
        #
        # `llm` and `vector_store` are deliberately absent. `ResourceType`
        # still offers both, but neither has a module to point at: `llm`
        # moved to `dataknobs-llm` (see `dataknobs_llm.fsm_integration`), and
        # `vector_store` was never written — the entry named a module that has
        # no commit adding it. Both raised `ModuleNotFoundError` naming an
        # internal path. Falling through to the `ValueError` below is the
        # error this method documents, and the one a caller can act on.
        resource_classes = {
            "database": "dataknobs_fsm.resources.database:DatabaseResourceAdapter",
            "async_database": "dataknobs_fsm.resources.database:AsyncDatabaseResourceAdapter",
            "filesystem": "dataknobs_fsm.resources.filesystem:FileSystemResource",
            "http": "dataknobs_fsm.resources.http:HTTPServiceResource",
        }

        if config.type == "custom":
            # Custom resource must be in configuration
            if "class" not in config.config:
                raise ValueError("Custom resource requires 'class' in configuration")
            class_path = config.config["class"]
        else:
            class_path = resource_classes.get(config.type)
            if not class_path:
                raise ValueError(f"Unsupported resource type: {config.type}")

        # Resolved through the canonical resolver, which returns the class and
        # leaves construction here — so a mistyped `class:` is rejected before
        # its `__init__` runs. This site used to import, `getattr`, and
        # instantiate with no shape check at all, and returned whatever came
        # back: a class that was not a provider was built successfully and
        # only failed later, opaquely, at acquisition.
        resource_class = resolve_class(class_path, IResourceProvider)

        # Create resource with configuration, adding name if needed.
        # `inspect.signature` rather than `__init__.__code__.co_varnames`,
        # which does not exist on a slot-wrapper `__init__` — a provider that
        # declares no constructor of its own inherits `object.__init__` — and
        # raised `AttributeError` for such a provider.
        #
        # `class` names the provider; it is not one of its arguments, and it
        # cannot be: `class` is a reserved word, so no `__init__` can declare
        # it. Passing it through meant only providers absorbing `**kwargs`
        # could be built at all. The sibling site in `dataknobs_config` drops
        # it the same way.
        kwargs = {key: value for key, value in config.config.items() if key != "class"}
        try:
            accepts_name = "name" in inspect.signature(resource_class).parameters
        except (TypeError, ValueError):
            # Signature unavailable (a builtin or C extension). Assume not.
            accepts_name = False
        if accepts_name:
            kwargs["name"] = config.name
        return resource_class(**kwargs)

    def _init_data_handlers(self, config: Any) -> None:
        """Initialize data handlers for each mode.

        Args:
            config: Data mode configuration.
        """
        for mode in DataHandlingMode:
            self._data_handlers[mode] = get_data_handler(mode)

    def _build_network(self, network_config: NetworkConfig, fsm_config: FSMConfig) -> StateNetwork:
        """Build a state network from configuration.

        Args:
            network_config: Network configuration.
            fsm_config: Parent FSM configuration.

        Returns:
            StateNetwork instance.
        """
        network = StateNetwork(
            name=network_config.name,
            description=network_config.metadata.get("description", "")
            if network_config.metadata
            else None,
        )

        # Create states
        state_defs = {}
        for state_config in network_config.states:
            state_def = self._build_state(state_config, fsm_config)
            state_defs[state_def.name] = state_def
            # Pass initial and final flags based on state type
            from dataknobs_fsm.core.state import StateType

            network.add_state(
                state_def,
                initial=(state_def.type in [StateType.START, StateType.START_END]),
                final=(state_def.type in [StateType.END, StateType.START_END]),
            )

        # Create arcs with definition order tracking
        arc_definition_order = 0
        for state_config in network_config.states:
            state_def = state_defs[state_config.name]
            for arc_config in state_config.arcs:
                arc = self._build_arc(
                    arc_config, state_def, network, fsm_config, arc_definition_order
                )
                arc_definition_order += 1
                # One arc, stored once. This used to append ``arc`` to the
                # state and then call ``add_arc`` to build a *second*, lossy
                # arc for the network out of stringified function names --- so
                # the network's own accessors described the graph with arcs
                # that had no priority, no definition order and function
                # *names* where the state held resolved callables. ``add_arc``
                # now records the arc the builder resolved, in every index.
                network.add_arc(
                    source_state=state_config.name,
                    target_state=arc_config.target,
                    definition=arc,
                )

        # ``streaming: {enabled: true}`` is a documented network-level config
        # key that nothing read. ``StateNetwork.supports_streaming`` was fed
        # instead by a branch that asked each state's ``resource_requirements``
        # list for a ``streaming_enabled`` attribute a list does not have, so
        # the flag had no source at all and every network answered ``False``.
        if network_config.streaming is not None:
            network.set_streaming_enabled(network_config.streaming.enabled)

        return network

    def _build_state(self, state_config: StateConfig, fsm_config: FSMConfig) -> StateDefinition:
        """Build a state definition from configuration.

        Args:
            state_config: State configuration.
            fsm_config: Parent FSM configuration.

        Returns:
            StateDefinition instance.
        """
        # Build schema if provided
        schema = None
        if state_config.data_schema:
            schema = self._build_schema(state_config.data_schema)

        # Resolve pre-validators
        pre_validators: List[RegisteredFunction] = []
        for func_ref in state_config.pre_validators:
            pre_validator = self._resolve_function(func_ref, IValidationFunction)
            pre_validators.append(pre_validator)

        # Resolve validators
        validators: List[RegisteredFunction] = []
        for func_ref in state_config.validators:
            validator = self._resolve_function(func_ref, IValidationFunction)
            validators.append(validator)

        # Resolve transforms
        transforms: List[RegisteredFunction] = []
        for func_ref in state_config.transforms:
            transform = self._resolve_function(func_ref, ITransformFunction)
            transforms.append(transform)
            # Don't re-register wrapped functions - they're already in the manager
            # The transform is already an InterfaceWrapper with proper async handling

        # Determine data mode
        data_mode = state_config.data_mode or fsm_config.data_mode.default

        # Create state definition with correct field names
        state_def = StateDefinition(name=state_config.name)
        state_def.schema = schema
        state_def.pre_validation_functions = pre_validators
        state_def.validation_functions = validators
        state_def.transform_functions = transforms
        # Look up actual resource configs from the FSM config, and hand the
        # state the runtime type its field declares. A name the config does not
        # define still gets a config rather than an error, so that arm builds
        # one and converts it by the same route.
        resource_map = {res.name: res for res in fsm_config.resources}
        state_def.resource_requirements = [
            (
                resource_map[r]
                if r in resource_map
                else ResourceConfig(name=r, type=ResourceType.CUSTOM)
            ).to_runtime()
            for r in state_config.resources
        ]
        state_def.data_mode = data_mode
        # Handle states that are both start and end
        if state_config.is_start and state_config.is_end:
            state_def.type = StateType.START_END
        elif state_config.is_start:
            state_def.type = StateType.START
        elif state_config.is_end:
            state_def.type = StateType.END
        else:
            state_def.type = StateType.NORMAL
        state_def.run_on_failure = state_config.run_on_failure
        state_def.emit_output = state_config.emit_output
        state_def.metadata = state_config.metadata

        return state_def

    def _get_function_name(self, func: Any) -> str | None:
        """Extract the name from a function or wrapped function.

        Args:
            func: Function or wrapped function

        Returns:
            Function name or None
        """
        if not func:
            return None

        # A materialized library adapter is a *param-specific instance* (its
        # ``params`` are baked into the wrapped instance), and it names itself by
        # the wrapped class (e.g. every ``transformers.map_fields`` reference is a
        # ``FieldMapper``). Returning that class name would make two arcs that
        # reference the same library function under different params collide on
        # one registered name — the second arc would silently run the first's
        # params. Force the caller's unique-name branch (id-suffixed, per arc).
        if isinstance(func, _ResolvedLibraryFunction):
            return None

        # Check for various name attributes. Each is read off a duck-typed
        # object, so each is narrowed to the ``str`` this function promises
        # rather than returned as whatever the attribute happened to hold.
        candidate = getattr(func, "name", None)
        if isinstance(candidate, str):
            return candidate
        dunder = getattr(func, "__name__", None)
        if isinstance(dunder, str):
            # Skip generic names that would cause collisions
            if dunder not in ["<lambda>", "inline_func"]:
                return dunder
        elif hasattr(func, "wrapper") and isinstance(getattr(func.wrapper, "name", None), str):
            # InterfaceWrapper case
            return str(func.wrapper.name)
        else:
            # Search for the function in the manager
            for fname in self._function_manager.list_functions():
                wrapper = self._function_manager.get_function(fname)
                if wrapper and wrapper.func == func:
                    return fname
        return None

    @staticmethod
    def _normalize_arc_resources(
        resources: list[str] | dict[str, str],
    ) -> dict[str, str]:
        """Normalize an arc's ``resources`` config into a ``{role: name}`` map.

        Accepts either a list of resource names (``["db"]`` → identity
        ``{"db": "db"}``, role==name) or an explicit ``{role: name}`` map
        (``{"database": "primary_db"}``) so role-based access
        (``FunctionContext.resource_for_role``) is reachable directly from YAML/
        dict config, not only by hand-constructing ``required_resources``.
        """
        if isinstance(resources, dict):
            return dict(resources)
        return {name: name for name in resources}

    def _build_arc(
        self,
        arc_config: ArcConfig,
        source_state: StateDefinition,
        network: StateNetwork,
        fsm_config: FSMConfig,
        definition_order: int = 0,
    ) -> ArcDefinition:
        """Build an arc definition from configuration.

        Args:
            arc_config: Arc configuration.
            source_state: Source state definition.
            network: Parent network.
            fsm_config: Parent FSM configuration.
            definition_order: Order in which this arc was defined.

        Returns:
            ArcDefinition instance.
        """
        # Resolve condition function
        condition = None
        condition_name = None
        if arc_config.condition:
            condition = self._resolve_function(arc_config.condition, IStateTestFunction)
            # Get or generate a unique name for the condition
            condition_name = self._get_function_name(condition)
            # Lambda functions get the unhelpful name "<lambda>" so we need to generate a unique name
            if not condition_name or condition_name == "<lambda>":
                # Generate a unique name based on arc endpoints and code/function id
                if arc_config.condition.type == "inline" and arc_config.condition.code:
                    # Use hash of code for uniqueness
                    condition_name = f"condition_{source_state.name}_{arc_config.target}_{abs(hash(arc_config.condition.code))}"
                else:
                    condition_name = (
                        f"condition_{source_state.name}_{arc_config.target}_{id(condition)}"
                    )
            # Register the function with the function manager so it gets transferred to FSM later
            if condition_name and not self._function_manager.has_function(condition_name):
                # Register the resolved function - if it's an InterfaceWrapper, register it as-is
                # since InterfaceWrapper is callable and handles the interface correctly
                if hasattr(condition, "test"):
                    # It's an IStateTestFunction interface, register the test method
                    self._function_manager.register_function(
                        condition_name, condition.test, FunctionSource.INLINE
                    )
                else:
                    # Register as-is
                    self._function_manager.register_function(
                        condition_name, condition, FunctionSource.INLINE
                    )

        # Resolve transform function(s)
        # ArcConfig.transform can be a single FunctionReference or a list
        arc_transform: str | TransformSpec | list[str | TransformSpec] | None = None
        if arc_config.transform:
            transform_refs = (
                arc_config.transform
                if isinstance(arc_config.transform, list)
                else [arc_config.transform]
            )
            resolved_specs: list[str | TransformSpec] = []
            for t_idx, t_ref in enumerate(transform_refs):
                transform = self._resolve_function(t_ref, ITransformFunction)
                t_name = self._get_function_name(transform)
                if not t_name or t_name == "<lambda>":
                    if t_ref.type == "inline" and t_ref.code:
                        t_name = f"transform_{source_state.name}_{arc_config.target}_{t_idx}_{abs(hash(t_ref.code))}"
                    else:
                        t_name = f"transform_{source_state.name}_{arc_config.target}_{t_idx}_{id(transform)}"
                if t_name and not self._function_manager.has_function(t_name):
                    self._function_manager.register_function(
                        t_name, transform, FunctionSource.INLINE
                    )
                # Preserve params from FunctionReference as a TransformSpec so the
                # engine re-passes them as kwargs at execution — but NOT for a
                # materialized library adapter, whose params are already baked
                # into the instance. Re-attaching them there is at best inert
                # (the adapter swallows the kwargs) and at worst a TypeError if a
                # param key shadows ``data``/``context``; the adapter just runs.
                if t_ref.params and not isinstance(transform, _ResolvedLibraryFunction):
                    resolved_specs.append(TransformSpec(name=t_name, params=t_ref.params))
                else:
                    resolved_specs.append(t_name)

            # Store as single item if only one, list if multiple
            arc_transform = resolved_specs[0] if len(resolved_specs) == 1 else resolved_specs

        # Create appropriate arc type
        if isinstance(arc_config, PushArcConfig):
            arc: ArcDefinition = PushArc(
                target_state=arc_config.target,
                target_network=arc_config.target_network,
                return_state=arc_config.return_state,
                pre_test=condition_name,
                transform=arc_transform,
                priority=arc_config.priority,
                definition_order=definition_order,
                metadata=arc_config.metadata,
                isolation_mode=arc_config.data_isolation,
                # Thread the parent↔child field mappings through to the runtime
                # arc; without this the configured mappings were dropped and
                # ``result_mapping`` was inert end to end.
                data_mapping=dict(arc_config.data_mapping),
                result_mapping=dict(arc_config.result_mapping),
            )
            arc.required_resources = self._normalize_arc_resources(arc_config.resources)
            return arc
        else:
            arc = ArcDefinition(
                target_state=arc_config.target,
                pre_test=condition_name,
                transform=arc_transform,
                priority=arc_config.priority,
                definition_order=definition_order,
                metadata=arc_config.metadata,
            )
            arc.required_resources = self._normalize_arc_resources(arc_config.resources)
            return arc

    def _build_schema(self, schema_config: Dict[str, Any]) -> StateSchema:
        """Build the validator for a state's ``data_schema`` block.

        Args:
            schema_config: Schema configuration (JSON Schema format).

        Returns:
            The :class:`StateSchema` that ``StateDefinition.schema`` declares.
        """
        return StateSchema(schema_config)

    def _materialize_library_function(
        self,
        raw: Any,
        params: Dict[str, Any] | None,
        expected_type: Type | None,
        *,
        classes_only: bool = False,
    ) -> "_ResolvedLibraryFunction | None":
        """Build an FSM-function instance from a library class/factory + params.

        The built-in/custom function libraries expose classes (constructed with
        ``params``) and keyword factory functions (called with ``params``) that
        return an FSM-function instance. This constructs/calls ``raw`` with the
        configured ``params`` and wraps the resulting instance in a
        :class:`_ResolvedLibraryFunction` adapter so the engine can invoke it.

        Args:
            raw: The library member — a class or a factory callable.
            params: Configuration kwargs for the class/factory.
            expected_type: The FSM interface the resolved function must satisfy.
            classes_only: When True, only a class is materialized (a factory
                function is left for the caller's standard path) — used for
                ``custom`` references so an ordinary ``(data, context)`` function
                is never mis-invoked as a factory.

        Returns:
            The adapter, or ``None`` when ``raw`` is not a class/factory yielding
            an instance of ``expected_type`` (caller falls back to its standard
            wrapper path).
        """
        if expected_type not in INTERFACE_METHODS:
            return None
        kwargs = params or {}
        if inspect.isclass(raw):
            instance = raw(**kwargs)
        elif classes_only or not callable(raw):
            return None
        else:
            # A keyword factory function (e.g. transformers.map_fields). Calling
            # it with the configured params yields the FSM-function instance.
            instance = raw(**kwargs)
        if not isinstance(instance, tuple(INTERFACE_METHODS)):
            return None
        # A custom class may implement the interface method as ``async def``;
        # pick the async adapter so the engine awaits it rather than storing an
        # un-awaited coroutine. The built-in library is entirely synchronous, so
        # builtin references always take the sync adapter (executor-offloaded).
        #
        # `is_async_callable` rather than `iscoroutinefunction`, because the
        # interface method need not be a method: a class may satisfy it with a
        # callable object attribute, which `iscoroutinefunction` reports as
        # synchronous. That is the sync adapter over an async implementation,
        # which is exactly the un-awaited coroutine this branch exists to
        # prevent. A missing method answers `False` either way.
        impl = getattr(instance, INTERFACE_METHODS[expected_type], None)
        adapter_cls = (
            _AsyncResolvedLibraryFunction if is_async_callable(impl) else _ResolvedLibraryFunction
        )
        return adapter_cls(instance, expected_type)

    def _resolve_function(
        self,
        func_ref: FunctionReference,
        expected_type: Type | None = None,
    ) -> Callable:
        """Resolve a function reference to a callable.

        Args:
            func_ref: Function reference.
            expected_type: Expected function interface type.

        Returns:
            Resolved function callable.

        Raises:
            ValueError: If function cannot be resolved.
        """
        # ``FunctionReference.validate_reference`` requires ``name`` for
        # builtin/registered/custom, ``module`` as well for custom, and
        # ``code`` for inline --- a pydantic model cannot be constructed
        # without them. Each branch reads the ones *its* type is required to
        # carry; ``inline`` has no name, which is why this is not hoisted.
        # Every arm binds something the engines will call --- a
        # ``FunctionWrapper``, an ``InterfaceWrapper``, a raw function or a
        # ``functools.partial`` over one --- which is what this method
        # promises to return, so that is what the local says rather than
        # ``Any``.
        func: Callable[..., Any]

        if func_ref.type == "builtin":
            # Look up built-in function
            name = _declared(func_ref.name, func_ref.type, "name")
            wrapper = self._function_manager.get_function(name)
            if not wrapper:
                raise ValueError(f"Built-in function not found: {func_ref.name}")
            # The built-in library is classes (e.g. RequiredFieldsValidator) and
            # factory functions (e.g. transformers.map_fields) configured by
            # ``params``. Materialize the FSM-function instance and adapt it to
            # the engine's invocation contract; a plain-function builtin (no
            # interface instance) falls through to the standard wrapper path.
            materialized = self._materialize_library_function(
                wrapper.func, func_ref.params, expected_type
            )
            if materialized is not None:
                return materialized
            func = wrapper

        elif func_ref.type == "registered":
            # Look up registered function
            name = _declared(func_ref.name, func_ref.type, "name")
            wrapper = self._function_manager.get_function(name)
            if not wrapper:
                raise ValueError(f"Registered function not found: {func_ref.name}")
            func = wrapper

        elif func_ref.type == "custom":
            # Check manager first
            name = _declared(func_ref.name, func_ref.type, "name")
            wrapper = self._function_manager.get_function(name)
            if wrapper:
                func = wrapper
            else:
                # Import custom function — surface a missing module / missing
                # attribute as a clear ValueError (parity with the builtin
                # "not found" message), not a bare ModuleNotFoundError /
                # AttributeError leaking from importlib.
                #
                # Deliberately a different family from `_create_resource`,
                # which raises `ConfigurationError` for the same class of
                # typo: the raises here match the `ValueError` the "registered
                # function not found" branches above use, and consistency
                # within this method was judged to matter more than
                # consistency with a method 500 lines away. Reopen the
                # question for the whole function-resolution family, not for
                # this branch alone.
                try:
                    module = importlib.import_module(
                        _declared(func_ref.module, func_ref.type, "module")
                    )
                except ImportError as exc:
                    raise ValueError(
                        f"Custom function module not found: {func_ref.module}"
                    ) from exc
                try:
                    raw = getattr(module, name)
                except AttributeError as exc:
                    raise ValueError(
                        f"Custom function not found: {func_ref.module}.{func_ref.name}"
                    ) from exc
                # Register it for future use
                self._function_manager.register_function(name, raw, FunctionSource.REGISTERED)
                # A custom *class* implementing an FSM function interface is
                # configured by ``params`` (constructor args) the same way a
                # built-in class is; materialize + adapt it. A plain custom
                # function keeps the standard wrapper path (``classes_only`` so
                # an ordinary (data, context) function is never mis-called as a
                # factory).
                materialized = self._materialize_library_function(
                    raw, func_ref.params, expected_type, classes_only=True
                )
                if materialized is not None:
                    return materialized
                # Plain custom function: keep the raw callable (byte-identical to
                # the pre-adapter path) so the standard partial + wrap path below
                # wraps the function itself, not the manager's FunctionWrapper.
                func = raw

        elif func_ref.type == "inline":
            # Use function manager's inline handling. Bound to its own name
            # because ``resolve_function`` returns a wider type than the
            # ``get_function`` lookups above --- reusing ``wrapper`` made the
            # two look like the same thing.
            resolved = self._function_manager.resolve_function(
                _declared(func_ref.code, func_ref.type, "code"), expected_type
            )
            if not resolved:
                raise ValueError(f"Failed to create inline function from: {func_ref.code}")
            func = resolved
            # Mark as already wrapped to avoid double wrapping
            func._is_wrapped = True

        else:
            raise ValueError(f"Unknown function type: {func_ref.type}")

        # Apply parameters if provided
        if func_ref.params:
            # Create a partial function with parameters
            import functools

            func = functools.partial(func, **func_ref.params)

        # Validate type if specified
        # Skip wrapping if already wrapped by function manager
        if (
            expected_type
            and not isinstance(func, expected_type)
            and not getattr(func, "_is_wrapped", False)
        ):
            # Wrap function to match expected interface
            wrapped = self._wrap_function(func, expected_type)
            # Preserve the original function name if it exists
            if hasattr(func, "name"):
                wrapped.name = func.name
            elif func_ref.type == "registered" and func_ref.name:
                wrapped.name = func_ref.name
            func = wrapped

        # For inline functions, ensure they have a name
        if func_ref.type == "inline" and hasattr(func, "name"):
            # Name already set by function manager
            pass

        return func

    def _wrap_function(self, func: Callable, interface: Type) -> Any:
        """Wrap a function to match an expected interface using unified manager.

        Args:
            func: Function to wrap.
            interface: Expected interface type.

        Returns:
            Wrapped function implementing the interface.
        """
        # Resolve the function through the unified manager
        wrapper = self._function_manager.resolve_function(func, interface)
        return wrapper

    def _validate_completeness(self, config: FSMConfig) -> None:
        """Validate that the FSM configuration is complete and consistent.

        Args:
            config: FSM configuration.

        Raises:
            ValueError: If configuration is incomplete or inconsistent.
        """
        # Check main network exists
        if config.main_network not in self._networks:
            raise ValueError(f"Main network '{config.main_network}' not found")

        # Check all arc targets exist
        for network in self._networks.values():
            state_names = {state.name for state in network.states.values()}
            for state in network.states.values():
                for arc in network.get_arcs_from_state(state.name):
                    if isinstance(arc, PushArc):
                        # Check target network exists. The name is parsed off
                        # the field rather than compared whole: the documented
                        # ``"network:initial_state"`` form would otherwise
                        # report as a missing network. This branch had never
                        # run --- ``get_arcs_from_state`` used to return the
                        # network's own arc type, which no ``PushArc`` ever
                        # was --- so the bug it carried was never met.
                        target_network, _ = arc.parse_target()
                        if target_network not in self._networks:
                            raise ValueError(f"Target network '{target_network}' not found")
                        # Check return state exists if specified
                        if arc.return_state and arc.return_state not in state_names:
                            raise ValueError(f"Return state '{arc.return_state}' not found")
                    else:
                        # Check target state exists
                        if arc.target_state not in state_names:
                            raise ValueError(
                                f"Arc target '{arc.target_state}' not found in network"
                            )

        # Check resource references
        resource_names = {res.name for res in config.resources}
        for network in self._networks.values():
            for state in network.states.values():
                for resource_req in state.resource_requirements:
                    if resource_req.name not in resource_names:
                        raise ValueError(f"Resource '{resource_req.name}' not found")

    def _create_execution_context(self, config: FSMConfig) -> ExecutionContext:
        """Create execution context from configuration.

        Args:
            config: FSM configuration.

        Returns:
            ExecutionContext instance.
        """
        # Map our DataHandlingMode to the execution context's ProcessingMode
        from dataknobs_fsm.core.modes import ProcessingMode as CoreDataMode

        # Simple mapping - we'll use SINGLE mode for now
        # This could be enhanced to support batch and stream modes
        return ExecutionContext(
            data_mode=CoreDataMode.SINGLE,
            resources={},  # Resources will be populated during execution
        )


# FSM wrapper class removed - functionality moved to core FSM
# The FSMBuilder now returns the core FSM directly with all
# execution capabilities integrated


def build_fsm(
    config: str | Path | dict[str, Any],
    custom_functions: Mapping[str, RegisteredFunction] | None = None,
) -> CoreFSMClass:
    """Build an FSM from configuration with custom functions registered.

    This is the standard way to create an FSM when custom functions are
    needed.  Functions are registered with both the
    :class:`~dataknobs_fsm.config.loader.ConfigLoader` and
    :class:`FSMBuilder` before building so that all string references
    in state definitions and arcs resolve correctly.

    ``AsyncSimpleFSM`` calls this directly and ``SimpleFSM`` reaches it by
    wrapping ``AsyncSimpleFSM``. ``AdvancedFSM`` does **not** — it calls
    :meth:`FSMBuilder.build` itself, so it does not get the custom-function
    registration this function performs and takes its functions by another
    route.

    Args:
        config: Path to a YAML/JSON config file, or a config dictionary.
        custom_functions: Optional mapping of function name to callable.

    Returns:
        A fully-built :class:`~dataknobs_fsm.core.fsm.FSM` instance.
    """
    from dataknobs_fsm.config.loader import ConfigLoader

    custom_functions = custom_functions or {}

    loader = ConfigLoader()
    for name in custom_functions:
        loader.add_registered_function(name)

    if isinstance(config, (str, Path)):
        fsm_config = loader.load_from_file(Path(config))
    else:
        fsm_config = loader.load_from_dict(config)

    builder = FSMBuilder()
    for name, func in custom_functions.items():
        builder.register_function(name, func)

    return builder.build(fsm_config)
