# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

r"""Advanced API for debugging and profiling FSM workflows.

This module provides advanced interfaces for users who need fine-grained
control over FSM execution, debugging capabilities, performance profiling,
and detailed execution monitoring. Use this API when building complex
workflows or troubleshooting execution issues.

Architecture:
    The AdvancedFSM API provides three levels of control beyond SimpleFSM/AsyncSimpleFSM:

    **1. Step-by-Step Execution:**
    Execute FSM transitions one at a time with full inspection of state
    between each step. Essential for debugging complex state machines.

    **2. Breakpoint Debugging:**
    Set breakpoints at specific states and inspect execution context when
    reached. Similar to debugger breakpoints in code.

    **3. Performance Profiling:**
    Measure execution time for each state and transition, identify bottlenecks,
    and optimize workflow performance.

    **When to Use AdvancedFSM:**
    - Debugging complex workflows with unexpected behavior
    - Profiling performance to identify slow states
    - Building custom execution strategies
    - Implementing sophisticated error recovery
    - Monitoring production workflows in detail
    - Testing and validating FSM configurations

    **When NOT to Use AdvancedFSM:**
    - Simple production workflows (use AsyncSimpleFSM)
    - High-throughput batch processing (use SimpleFSM.process_batch)
    - Prototyping and scripts (use SimpleFSM)

Execution Modes:
    AdvancedFSM supports five execution modes:

    **STEP_BY_STEP:**
    Execute one transition at a time. After each step, execution pauses and
    returns control to caller with current state and data. Call step() to
    continue to next transition.

    **BREAKPOINT:**
    Set breakpoints at specific states. Execution runs normally until reaching
    a breakpoint state, then pauses. Inspect state and data, then continue.

    **TRACE:**
    Record detailed execution trace including all state transitions, data
    transformations, and timing information. Useful for auditing and debugging.

    **PROFILE:**
    Measure and record performance metrics for each state and transition.
    Identify bottlenecks and optimize slow operations.

    **DEBUG:**
    Enable verbose logging and detailed error messages. All execution events
    are logged with full context for debugging.

Common Debugging Patterns:
    **Step-by-Step Debugging:**
    ```python
    from dataknobs_fsm.api.advanced import AdvancedFSM, ExecutionMode
    from dataknobs_fsm.config.loader import ConfigLoader
    from dataknobs_fsm.config.builder import FSMBuilder

    # Load and build FSM
    config = ConfigLoader().load_from_file('pipeline.yaml')
    fsm = FSMBuilder().build(config)

    # Create advanced FSM in step mode
    advanced = AdvancedFSM(fsm, execution_mode=ExecutionMode.STEP_BY_STEP)

    # Execute one step at a time
    context = advanced.create_context({'input': 'test data'})
    while True:
        result = advanced.execute_step_sync(context)

        print(f"Step: {result.from_state} -> {result.to_state}")
        print(f"Data before: {result.data_before}")
        print(f"Data after: {result.data_after}")
        print(f"Duration: {result.duration:.3f}s")

        if result.is_complete:
            break
        if not result.success:
            print(f"Error: {result.error}")
            break
    ```

    **Breakpoint Debugging:**
    ```python
    # Set breakpoints at specific states
    advanced = AdvancedFSM(fsm, execution_mode=ExecutionMode.BREAKPOINT)
    advanced.add_breakpoint('transform_state')
    advanced.add_breakpoint('validate_state')

    # Run until breakpoint
    context = advanced.create_context({'input': 'data'})
    result = advanced.run_until_breakpoint_sync(context)

    if result and result.at_breakpoint:
        print(f"Stopped at: {result.to_state}")
        print(f"Current data: {result.data_after}")

        # Continue to next breakpoint (context tracks state)
        final = advanced.run_until_breakpoint_sync(context)
    ```

    **Performance Profiling:**
    ```python
    # Profile execution to find bottlenecks
    advanced = AdvancedFSM(fsm, execution_mode=ExecutionMode.PROFILE)

    # Execute with profiling
    profile_data = advanced.profile_execution_sync({'input': 'data'})

    # Analyze results
    print("Performance Profile:")
    for state, metrics in profile_data['state_times'].items():
        print(f"{state}:")
        print(f"  Time: {metrics['total']:.3f}s")
        print(f"  Calls: {metrics['count']}")
        print(f"  Avg: {metrics['avg']:.3f}s")

    # Find slowest state
    slowest = max(profile_data['state_times'].items(),
                 key=lambda x: x[1]['total'])
    print(f"\nBottleneck: {slowest[0]} ({slowest[1]['total']:.2f}s)")
    ```

    **Execution Tracing:**
    ```python
    # Record full execution trace
    advanced = AdvancedFSM(fsm, execution_mode=ExecutionMode.TRACE)
    trace = advanced.trace_execution_sync({'input': 'data'})

    # Analyze trace (returns list of dicts)
    print(f"Total steps: {len(trace)}")
    print(f"\nExecution path:")
    for entry in trace:
        print(f"  {entry['from_state']} -> {entry['to_state']}")
    ```

Execution Hooks:
    Monitor execution events in real-time with hooks:

    ```python
    from dataknobs_fsm.api.advanced import ExecutionHook

    # Define hook functions
    def on_state_enter(state_name, data):
        print(f"Entering: {state_name}")

    def on_state_exit(state_name, data, duration):
        print(f"Exiting: {state_name} ({duration:.3f}s)")

    def on_error(state_name, error):
        print(f"Error in {state_name}: {error}")

    # Create hooks
    hooks = ExecutionHook(
        on_state_enter=on_state_enter,
        on_state_exit=on_state_exit,
        on_error=on_error
    )

    # Set hooks
    advanced = AdvancedFSM(fsm)
    advanced.set_hooks(hooks)

    # Hooks will be called during execution
    result = advanced.trace_execution_sync({'input': 'data'})
    ```

Advanced Use Cases:
    **Execution Strategies:**
    Choose how the engine picks between arcs whose conditions hold:

    ```python
    from dataknobs_fsm.execution.common import TraversalStrategy

    advanced = AdvancedFSM(fsm)
    advanced.set_execution_strategy(TraversalStrategy.BREADTH_FIRST)
    ```

    **Resource Monitoring:**
    Monitor resource acquisition and release:

    ```python
    def on_resource_acquire(name, resource):
        print(f"Acquired: {name}")

    def on_resource_release(name, resource):
        print(f"Released: {name}")

    hooks = ExecutionHook(
        on_resource_acquire=on_resource_acquire,
        on_resource_release=on_resource_release
    )
    advanced.set_hooks(hooks)
    ```

Example:
    Complete debugging workflow:

    ```python
    from dataknobs_fsm.api.advanced import (
        AdvancedFSM, ExecutionMode, ExecutionHook
    )
    from dataknobs_fsm.config.loader import ConfigLoader
    from dataknobs_fsm.config.builder import FSMBuilder

    # Load FSM
    config = ConfigLoader().load_from_file('complex_pipeline.yaml')
    fsm = FSMBuilder().build(config)

    # Create advanced FSM with profiling
    advanced = AdvancedFSM(fsm, execution_mode=ExecutionMode.PROFILE)

    # Set up monitoring hooks
    errors = []

    def on_error(state, error):
        errors.append({'state': state, 'error': str(error)})

    hooks = ExecutionHook(on_error=on_error)
    advanced.set_hooks(hooks)

    # Add breakpoints at critical states
    advanced.add_breakpoint('data_validation')
    advanced.add_breakpoint('external_api_call')

    # Execute with monitoring
    try:
        profile_data = advanced.profile_execution_sync({
            'input_file': 'data.json',
            'config': {'mode': 'strict'}
        })

        # Analyze performance
        print("Performance Analysis:")
        for state, metrics in profile_data['state_times'].items():
            if metrics['total'] > 1.0:  # Slow states
                print(f"  {state}: {metrics['total']:.2f}s")

        # Check for errors
        if errors:
            print("\nErrors encountered:")
            for err in errors:
                print(f"  {err['state']}: {err['error']}")

    except Exception as e:
        print(f"Fatal error: {e}")
    ```

See Also:
    - :class:`SimpleFSM`: Simple synchronous API
    - :class:`AsyncSimpleFSM`: Async production API
    - :class:`ExecutionMode`: Available execution modes
    - :class:`ExecutionHook`: Hook system for monitoring
    - :mod:`dataknobs_fsm.execution.async_engine`: Execution engine
    - :mod:`dataknobs_fsm.execution.history`: Execution history tracking
"""

import asyncio
import inspect
import logging
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from dataknobs_data import Record

from ..core.context_factory import ContextFactory
from ..core.data_modes import DataHandlingMode
from ..core.fsm import FSM
from ..core.modes import ProcessingMode
from ..core.state import StateInstance
from ..execution.async_engine import AsyncExecutionEngine
from ..execution.common import TraversalStrategy
from ..execution.context import ExecutionContext
from ..execution.history import ExecutionHistory
from ..functions.base import RegisteredFunction, as_state_test_callable, state_step_args

if TYPE_CHECKING:
    from ..core.arc import ArcExecution, TransformSpec
from ..resources.manager import ResourceManager
from ..storage.base import IHistoryStorage
from ._resource_surface import ResourceSurface

logger = logging.getLogger(__name__)


class ExecutionMode(Enum):
    """Advanced execution modes."""

    STEP_BY_STEP = "step"  # Execute one transition at a time
    BREAKPOINT = "breakpoint"  # Stop at specific states
    TRACE = "trace"  # Full execution tracing
    PROFILE = "profile"  # Performance profiling
    DEBUG = "debug"  # Debug mode with detailed logging


@dataclass
class ExecutionHook:
    """Hook for monitoring execution events."""

    on_state_enter: Callable | None = None
    on_state_exit: Callable | None = None
    on_arc_execute: Callable | None = None
    on_error: Callable | None = None
    on_resource_acquire: Callable | None = None
    on_resource_release: Callable | None = None


@dataclass
class StepResult:
    """Result from a single step execution."""

    from_state: str
    to_state: str
    transition: str
    data_before: dict[str, Any] = field(default_factory=dict)
    data_after: dict[str, Any] = field(default_factory=dict)
    duration: float = 0.0
    success: bool = True
    error: str | None = None
    at_breakpoint: bool = False
    is_complete: bool = False
    # States whose transform raised during this record's execution. A step that
    # enters a state whose transform failed reports success=False and surfaces
    # the offending state name(s) here, mirroring the execution engines'
    # finalize_single_result contract (a swallowed transform failure must not
    # be reported as a successful step).
    #
    # NOTE for manual step-driving: `success` reflects only THIS step's target
    # state. Once a record has failed in an earlier state, subsequent steps
    # (whose transforms are skipped) report success=True while still carrying
    # the accumulated `failed_states`. A consumer driving the FSM step-by-step
    # past a failure must therefore check `failed_states`, not `success` alone,
    # to detect that the record failed upstream. (run_until_breakpoint already
    # stops at the first success=False step, so it is unaffected.)
    failed_states: list[str] | None = None


class AdvancedFSM(ResourceSurface):
    """Advanced FSM interface with full control capabilities."""

    def __init__(
        self,
        config: FSM | str | Path | dict[str, Any],
        execution_mode: ExecutionMode = ExecutionMode.STEP_BY_STEP,
        custom_functions: Mapping[str, RegisteredFunction] | None = None,
    ):
        """Initialize AdvancedFSM.

        Args:
            config: Either a pre-built :class:`FSM` instance, a path to a
                YAML/JSON config file, or a configuration dictionary.  When a
                config path or dict is provided the FSM is built internally
                using :func:`~dataknobs_fsm.config.builder.build_fsm`, which
                ensures custom functions are properly registered before
                building.
            execution_mode: Execution mode for advanced control.
            custom_functions: Optional custom functions to register.  When
                *config* is a path or dict, these are registered before
                building the FSM.  In all cases (including pre-built
                :class:`FSM` instances), they are forwarded to the
                execution engines and merged into the function registry
                at execution time.
        """
        if isinstance(config, FSM):
            fsm = config
        else:
            from dataknobs_fsm.config.builder import build_fsm

            fsm = build_fsm(config, custom_functions)

        self.fsm = fsm
        self.execution_mode = execution_mode
        self._async_engine = AsyncExecutionEngine(fsm, custom_functions=custom_functions)
        # Stepping and execution run on the single async engine. The shared
        # base-class helpers (transform prep / result handling, failed-state
        # tracking, strategy) are inherited, and the synchronous step API drives
        # the async engine through the FSM's shared async→sync bridge.
        self._engine = self._async_engine
        self._resource_manager = ResourceManager()
        self._history: ExecutionHistory | None = None
        self._storage: IHistoryStorage | None = None
        self._hooks = ExecutionHook()
        self._breakpoints: set[str] = set()
        self._trace_buffer: list[dict[str, Any]] = []
        self._profile_data: dict[str, Any] = {}
        self._custom_functions = custom_functions or {}

    def set_execution_strategy(self, strategy: TraversalStrategy) -> None:
        """Set the strategy the engine chooses between arcs with.

        Replaces the FSM's configured ``execution_strategy`` on this instance's
        engine. Every run through this class is made of steps, and a step takes
        the first arc whose condition holds without asking the engine to
        choose, so this does not yet change which arc a step takes.

        Args:
            strategy: Traversal strategy to use.

        Raises:
            ValueError: If it is not a ``TraversalStrategy`` or the value of one.
        """
        self._engine.strategy = strategy

    def set_hooks(self, hooks: ExecutionHook) -> None:
        """Set execution hooks for monitoring.

        Args:
            hooks: Execution hooks configuration
        """
        self._hooks = hooks

    def add_breakpoint(self, state_name: str) -> None:
        """Add a breakpoint at a specific state.

        Args:
            state_name: Name of state to break at
        """
        self._breakpoints.add(state_name)

    def remove_breakpoint(self, state_name: str) -> None:
        """Remove a breakpoint.

        Args:
            state_name: Name of state to remove breakpoint from
        """
        self._breakpoints.discard(state_name)

    def clear_breakpoints(self) -> None:
        """Clear all breakpoints."""
        self._breakpoints.clear()

    @property
    def breakpoints(self) -> set[str]:
        """Get the current breakpoints."""
        return self._breakpoints.copy()

    @property
    def hooks(self) -> ExecutionHook:
        """Get the current execution hooks."""
        return self._hooks

    @property
    def history_enabled(self) -> bool:
        """Check if history tracking is enabled."""
        return self._history is not None

    @property
    def max_history_depth(self) -> int | None:
        """The history's depth limit, or ``None`` when it is unbounded.

        ``ExecutionHistory.max_depth`` is optional and ``None`` means "prune
        nothing" --- the common case. Declaring this ``int`` reported that as
        a depth of ``None`` through a signature promising a number. ``0`` is
        the separate answer for "no history is being kept at all".
        """
        return self._history.max_depth if self._history else 0

    @property
    def execution_history(self) -> list:
        """Get the execution history steps."""
        return self._history.steps if self._history else []

    def enable_history(self, storage: IHistoryStorage | None = None, max_depth: int = 100) -> None:
        """Enable execution history tracking.

        Args:
            storage: Optional storage backend for history
            max_depth: Maximum history depth to track
        """
        import uuid

        from dataknobs_fsm.core.data_modes import DataHandlingMode

        # Get FSM name from the FSM object
        fsm_name = getattr(self.fsm, "name", "unnamed_fsm")

        # Generate a unique execution ID
        execution_id = str(uuid.uuid4())

        self._history = ExecutionHistory(
            fsm_name=fsm_name,
            execution_id=execution_id,
            data_mode=DataHandlingMode.COPY,  # Default data mode
            max_depth=max_depth,
        )
        self._storage = storage

    def disable_history(self) -> None:
        """Disable history tracking."""
        self._history = None
        self._storage = None

    def create_context(
        self,
        data: dict[str, Any] | Record,
        data_mode: DataHandlingMode = DataHandlingMode.COPY,
        initial_state: str | None = None,
    ) -> ExecutionContext:
        """Create an execution context for manual control (synchronous).

        Args:
            data: Initial data
            data_mode: Data handling mode
            initial_state: Starting state name

        Returns:
            ExecutionContext for manual execution
        """
        # Create context with appropriate data handling
        # Use SINGLE processing mode as default
        processing_mode = ProcessingMode.SINGLE

        context = ContextFactory.create_context(self.fsm, data, data_mode=processing_mode)

        # Set initial state if provided
        if initial_state:
            context.set_state(initial_state)
        else:
            # Find and set initial state using shared helper
            initial_state = self._find_initial_state()
            if initial_state:
                context.set_state(initial_state)

        # Update state instance using shared helper
        if context.current_state:
            self._update_state_instance(context, context.current_state)

        # Register custom functions if any. `FSM.__init__` always creates a
        # `FunctionRegistry`, so this needs no fallback for a missing or
        # dict-shaped registry --- the old one would have replaced the real
        # registry with a plain dict if it had ever been reachable.
        for name, func in self._custom_functions.items():
            self.fsm.function_registry.register(name, func)

        return context

    @asynccontextmanager
    async def execution_context(
        self,
        data: dict[str, Any] | Record,
        data_mode: DataHandlingMode = DataHandlingMode.COPY,
        initial_state: str | None = None,
    ) -> AsyncGenerator[ExecutionContext, None]:
        """Create an execution context for manual control.

        Args:
            data: Initial data
            data_mode: Data handling mode
            initial_state: Starting state name

        Yields:
            ExecutionContext for manual execution
        """
        # Create context using factory
        context = ContextFactory.create_context(
            fsm=self.fsm,
            data=data,
            initial_state=initial_state,
            data_mode=ProcessingMode.SINGLE,
            resource_manager=self._resource_manager,
        )

        # Get the state instance for the hook
        state_instance = context.current_state_instance
        if not state_instance:
            # Create state instance if not set by factory
            state_instance = self.fsm.create_state_instance(
                context.current_state,  # type: ignore
                context.data.copy() if isinstance(context.data, dict) else {},
            )
            context.current_state_instance = state_instance

        # Call hook with StateInstance
        if self._hooks.on_state_enter:
            await self._hooks.on_state_enter(state_instance)

        try:
            yield context
        finally:
            # Cleanup
            if self._hooks.on_state_exit:
                await self._hooks.on_state_exit(state_instance)
            await self._resource_manager.cleanup()

    async def step(self, context: ExecutionContext, arc_name: str | None = None) -> StepResult:
        """Execute a single transition step.

        .. versionchanged::
            Return type changed from ``StateInstance | None`` to ``StepResult``.
            Use ``result.success`` and ``result.transition != "none"`` instead
            of checking ``None``.

        Args:
            context: Execution context
            arc_name: Optional specific arc to follow

        Returns:
            StepResult with transition details
        """
        return await self.execute_step_async(context, arc_name)

    async def run_until_breakpoint(
        self, context: ExecutionContext, max_steps: int = 1000
    ) -> StepResult | None:
        """Run execution until a breakpoint is hit.

        Args:
            context: Execution context
            max_steps: Maximum steps to execute (safety limit)

        Returns:
            StepResult where execution stopped, or None if no steps taken
        """
        last_result: StepResult | None = None
        data_before = context.get_data_snapshot()
        for _ in range(max_steps):
            # Check if current state is a breakpoint before stepping
            if context.current_state in self._breakpoints:
                return StepResult(
                    from_state=context.current_state or "unknown",
                    to_state=context.current_state or "unknown",
                    transition="none",
                    data_before=data_before,
                    data_after=context.get_data_snapshot(),
                    success=True,
                    at_breakpoint=True,
                    is_complete=self._is_at_end_state(context),
                )

            # Step to next state
            result = await self.step(context)
            last_result = result
            data_before = context.get_data_snapshot()

            # Check if we reached an end state or no transition occurred
            if not result.success or result.is_complete or result.transition == "none":
                return result

        # Hit max steps limit
        return last_result

    async def trace_execution(
        self, data: dict[str, Any] | Record, initial_state: str | None = None
    ) -> list[dict[str, Any]]:
        """Execute with full tracing enabled.

        Args:
            data: Input data
            initial_state: Optional starting state

        Returns:
            List of trace entries
        """
        self.execution_mode = ExecutionMode.TRACE
        self._trace_buffer.clear()

        async with self.execution_context(data, initial_state=initial_state) as context:
            # Run to completion
            while True:
                result = await self.step(context)
                if not result.success or result.is_complete or result.transition == "none":
                    break

        return self._trace_buffer

    async def profile_execution(
        self, data: dict[str, Any] | Record, initial_state: str | None = None
    ) -> dict[str, Any]:
        """Execute with performance profiling.

        Args:
            data: Input data
            initial_state: Optional starting state

        Returns:
            Profiling data
        """
        self.execution_mode = ExecutionMode.PROFILE
        self._profile_data.clear()

        async with self.execution_context(data, initial_state=initial_state) as context:
            start_time = time.time()
            transitions = 0

            # Track per-state timing and per-transition durations
            state_times: dict[str, list[float]] = {}
            transition_times: list[float] = []
            state_start = time.time()

            while True:
                current_state_name = context.current_state or "unknown"

                # Step
                result = await self.step(context)

                # Record state timing
                state_duration = time.time() - state_start
                if current_state_name not in state_times:
                    state_times[current_state_name] = []
                state_times[current_state_name].append(state_duration)
                transition_times.append(result.duration)

                if not result.success or result.is_complete or result.transition == "none":
                    break

                transitions += 1
                state_start = time.time()

        total_time = time.time() - start_time

        # Compute statistics
        self._profile_data = self._compute_profile_stats(
            total_time,
            transitions,
            state_times,
            context,
            transition_times=transition_times,
        )

        return self._profile_data

    def get_available_transitions(self, state_name: str) -> list[dict[str, Any]]:
        """Get available transitions from a state.

        Args:
            state_name: Name of state

        Returns:
            List of available transition information
        """
        arcs = self.fsm.get_outgoing_arcs(state_name)
        return [
            {
                "name": arc.name,
                "target": arc.target_state,
                "has_pre_test": arc.pre_test is not None,
                "has_transform": arc.transform is not None,
            }
            for arc in arcs
        ]

    def inspect_state(self, state_name: str) -> dict[str, Any]:
        """Inspect a state's configuration.

        Args:
            state_name: Name of state to inspect

        Returns:
            State configuration details
        """
        state = self.fsm.get_state(state_name)
        if not state:
            return {"error": f"State {state_name} not found"}

        return {
            "name": state.name,
            "is_start": self.fsm.is_start_state(state_name),
            "is_end": self.fsm.is_end_state(state_name),
            "has_transform": len(state.transform_functions) > 0,
            "has_validator": len(state.validation_functions) > 0,
            "resources": [r.name for r in state.resource_requirements]
            if state.resource_requirements
            else [],
            "metadata": state.metadata,
            "arcs": state.arcs,
        }

    def visualize_fsm(self) -> str:
        """Generate a visual representation of the FSM.

        Returns:
            GraphViz DOT format string
        """
        lines = ["digraph FSM {"]
        lines.append("  rankdir=LR;")
        lines.append("  node [shape=circle];")

        # Add states
        for state in self.fsm.states.values():
            attrs = []
            if state.is_start:
                attrs.append("style=filled")
                attrs.append("fillcolor=green")
            elif state.is_end:
                attrs.append("shape=doublecircle")
                attrs.append("style=filled")
                attrs.append("fillcolor=red")

            if attrs:
                lines.append(f"  {state.name} [{','.join(attrs)}];")
            else:
                lines.append(f"  {state.name};")

        # Add arcs
        for state_name in self.fsm.states:
            for arc in self.fsm.get_outgoing_arcs(state_name):
                label = arc.name if arc.name else ""
                lines.append(f'  {state_name} -> {arc.target_state} [label="{label}"];')

        lines.append("}")
        return "\n".join(lines)

    async def validate_network(self) -> dict[str, Any]:
        """Validate the FSM network for consistency.

        Returns:
            Validation results
        """
        issues = []

        # Check for unreachable states
        reachable = set()
        to_visit = [s.name for s in self.fsm.states.values() if s.is_start]

        while to_visit:
            visiting = to_visit.pop(0)
            if visiting in reachable:
                continue
            reachable.add(visiting)

            arcs = self.fsm.get_outgoing_arcs(visiting)
            for arc in arcs:
                if arc.target_state not in reachable:
                    to_visit.append(arc.target_state)

        unreachable = set(self.fsm.states.keys()) - reachable
        if unreachable:
            issues.append({"type": "unreachable_states", "states": list(unreachable)})

        # Check for dead ends (non-end states with no outgoing arcs)
        for state_name, state in self.fsm.states.items():
            if not state.is_end:
                arcs = self.fsm.get_outgoing_arcs(state_name)
                if not arcs:
                    issues.append({"type": "dead_end", "state": state_name})

        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "stats": {
                "total_states": len(self.fsm.states),
                "reachable_states": len(reachable),
                "unreachable_states": len(unreachable),
                "start_states": sum(1 for s in self.fsm.states.values() if s.is_start),
                "end_states": sum(1 for s in self.fsm.states.values() if s.is_end),
            },
        }

    def get_history(self) -> ExecutionHistory | None:
        """Get execution history if enabled.

        Returns:
            Execution history or None
        """
        return self._history

    async def save_history(self) -> str | None:
        """Save execution history to storage.

        Returns:
            Storage ID for the saved history, or None if no storage
            is configured or no history exists.
        """
        if self._history and self._storage:
            return await self._storage.save_history(self._history)
        return None

    async def load_history(self, history_id: str) -> bool:
        """Load execution history from storage.

        Args:
            history_id: History identifier

        Returns:
            True if loaded successfully
        """
        if self._storage:
            history = await self._storage.load_history(history_id)
            if history:
                self._history = history
                return True
        return False

    # ========== Shared Helper Methods ==========
    # These methods contain logic shared between sync and async implementations

    def _prepare_initial_state(self, context: ExecutionContext) -> StepResult | None:
        """Find and set the initial state if needed.

        Returns a ``StepResult`` error when no initial state can be
        found, or ``None`` on success.  Does **not** run state
        transforms — callers handle that (sync vs async).
        """
        if not context.current_state:
            initial_state = self._find_initial_state()
            if not initial_state:
                return StepResult(
                    from_state="initial",
                    to_state="initial",
                    transition="error",
                    data_before=context.get_data_snapshot(),
                    data_after=context.get_data_snapshot(),
                    duration=0.0,
                    success=False,
                    error="No initial state found",
                )
            context.set_state(initial_state)
            self._update_state_instance(context, initial_state)
        return None

    async def _enter_initial_state_async(self, context: ExecutionContext) -> StepResult | None:
        """Ensure initial state is entered with transforms (async)."""
        error = self._prepare_initial_state(context)
        if error is not None:
            return error

        # `_prepare_initial_state` either returns an error or leaves a state
        # set, so this is not None. Re-read rather than asserted: if that ever
        # stops holding, there is no initial state to run transforms for, which
        # is this method's own "nothing to do" answer.
        current_state = context.current_state
        if current_state is None:
            return None

        if not context._initial_transforms_executed:
            await self._execute_state_transforms_async(context, current_state)
            context._initial_transforms_executed = True
        return None

    def _check_transition_signal(
        self,
        context: ExecutionContext,
    ) -> list | None:
        """Check for a ``_transition_signal`` key in *context.data*.

        If present, pop the signal and return a single-element list containing
        the matching outgoing arc.  Returns ``None`` when there is no signal or
        no matching arc (the caller should fall through to normal evaluation).
        """
        if not isinstance(context.data, dict):
            return None

        signal = context.data.pop("_transition_signal", None)
        if signal is None:
            return None

        # Reached only through `_get_candidate_arcs`, which returns before
        # calling this when there is no current state. Falling through on
        # ``None`` is the same answer this method gives for an unmatched
        # signal, so the invariant is checked rather than assumed.
        current_state = context.current_state
        if current_state is None:
            return None

        for arc in self.fsm.get_outgoing_arcs(current_state):
            if arc.target_state == signal:
                logger.debug(
                    "Using transition signal: %s -> %s",
                    context.current_state,
                    signal,
                )
                return [arc]

        logger.warning(
            "Transition signal '%s' does not match any arc from '%s', "
            "falling through to normal evaluation",
            signal,
            context.current_state,
        )
        return None

    def _resolve_test_function(self, pre_test_name: str) -> Callable | None:
        """Look up a pre-test function by name, in the form the call sites invoke.

        Both callers do ``test_func(context.data, context)``, and a bare
        ``IStateTestFunction`` is not callable --- it carries its condition on
        ``.test``. The resulting ``TypeError`` was swallowed by their
        arc-skipping ``except Exception``, so a registered interface condition
        that said *yes* read as *no* and the arc silently disappeared, with the
        step still reporting success.

        :func:`as_state_test_callable` is the one place that judgement is made;
        its docstring named the async engine's ``custom_functions`` merge as
        "the one path that bypasses it", and this was a second --- ``AdvancedFSM``
        does not go through ``build_fsm``, so nothing had normalized what it
        stores.
        """
        registry = getattr(self.fsm, "function_registry", {})
        if hasattr(registry, "functions"):
            functions = registry.functions
        else:
            functions = registry
        resolved = functions.get(pre_test_name) or self._custom_functions.get(pre_test_name)
        return None if resolved is None else as_state_test_callable(resolved)

    @staticmethod
    def _test_result_is_truthy(result: Any) -> bool:
        """Normalize pre-test result (handles ``(bool, reason)`` tuples)."""
        if isinstance(result, tuple):
            result = result[0]
        return bool(result)

    def _get_candidate_arcs(
        self,
        context: ExecutionContext,
    ) -> list | None:
        """Shared preamble for transition discovery.

        Returns ``None`` when callers should proceed to arc evaluation,
        or a (possibly empty) list when the result is already known
        (no current state, or a transition signal was found).
        """
        if not context.current_state:
            return []
        signaled = self._check_transition_signal(context)
        if signaled is not None:
            return signaled
        return None

    def _get_available_transitions(
        self, context: ExecutionContext, arc_name: str | None = None
    ) -> list:
        """Get available transitions from current state (sync)."""
        early = self._get_candidate_arcs(context)
        if early is not None:
            return early

        # `_get_candidate_arcs` answers with a list when there is no current
        # state, so there is one here. Re-read rather than asserted: the
        # fallback is the same empty answer that helper would have given.
        current_state = context.current_state
        if current_state is None:
            return []

        arcs = self.fsm.get_outgoing_arcs(current_state)
        transitions: list[Any] = []
        for arc in arcs:
            if arc_name and arc.name != arc_name:
                continue
            if arc.pre_test:
                test_func = self._resolve_test_function(arc.pre_test)
                if test_func:
                    try:
                        result = test_func(context.data, context)
                    except Exception:
                        logger.debug(
                            "Pre-test '%s' for arc '%s' raised — arc skipped",
                            arc.pre_test,
                            arc.name,
                            exc_info=True,
                        )
                        continue
                    if self._test_result_is_truthy(result):
                        transitions.append(arc)
            else:
                transitions.append(arc)
        return transitions

    @staticmethod
    def _normalize_transform_names(
        transform: Any,
    ) -> "list[str | TransformSpec]":
        """Parse stringified list transforms for backward compat.

        Handles the case where ``FSMBuilder`` previously stringified list
        transforms (e.g. ``"['a', 'b']"``).  Returns a flat list of
        transform name strings suitable for ``ArcDefinition.transform``.

        Args:
            transform: Raw transform value from an ``Arc``.

        Returns:
            List of transform name strings (may be empty). Declared as the
            element type ``ArcDefinition.transform`` accepts rather than the
            ``str`` this actually yields --- ``list`` is invariant, so a
            ``list[str]`` is not assignable there and narrowing the producer
            would only move the mismatch to the call site.
        """
        if isinstance(transform, list):
            return transform
        if isinstance(transform, str):
            stripped = transform.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                import ast

                try:
                    parsed = ast.literal_eval(stripped)
                    if isinstance(parsed, list):
                        return [str(x) for x in parsed]
                except (ValueError, SyntaxError):
                    pass
            return [transform]
        return []

    def _prepare_arc_execution(
        self,
        arc: Any,
        context: ExecutionContext,
    ) -> "ArcExecution":
        """Build an ``ArcExecution`` from an arc and context.

        Handles transform name normalization, ``ArcDefinition``
        construction, and function registry merging.

        Callers must check ``arc.transform`` before calling — this
        method always returns an ``ArcExecution`` instance.
        """
        from ..core.arc import ArcDefinition, ArcExecution

        normalized = self._normalize_transform_names(arc.transform)
        arc_def = ArcDefinition(
            target_state=arc.target_state,
            pre_test=arc.pre_test,
            transform=normalized if len(normalized) != 1 else normalized[0],
            metadata=getattr(arc, "metadata", {}),
        )
        source_state = getattr(arc, "source_state", context.current_state or "")

        registry = getattr(self.fsm, "function_registry", {})
        if hasattr(registry, "functions"):
            functions = dict(registry.functions)
        else:
            functions = dict(registry)
        functions.update(self._custom_functions)

        return ArcExecution(arc_def, source_state, functions)

    def _update_state_instance(self, context: ExecutionContext, state_name: str) -> None:
        """Update the current state instance in context (shared logic).

        Args:
            context: Execution context
            state_name: Name of the new state
        """
        state_def = self.fsm.states.get(state_name)
        if state_def:
            context.current_state_instance = StateInstance(definition=state_def, data=context.data)
            # Mark if it's an end state
            context.metadata["is_end_state"] = state_def.is_end

    def _step_transform_failure(
        self, context: ExecutionContext, state_name: str
    ) -> tuple[bool, str | None, list[str] | None]:
        """Compute the step's outcome from any recorded transform failure.

        After a step runs the target state's transforms, a transform that
        raised is recorded in ``context.failed_states`` by the engine's
        ``handle_transform_error``. A step that entered such a state must report
        ``success=False`` rather than silently succeeding (the same silent
        data-loss class the engines' ``finalize_single_result`` closed).

        Args:
            context: Execution context after running the state's transforms.
            state_name: The state this step entered (``arc.target_state``).

        Returns:
            ``(success, error, failed_states)`` — ``success`` is False when
            ``state_name`` recorded a failure; ``failed_states`` is the sorted
            list of all states that failed for this record (or None if none).
        """
        failed = getattr(context, "failed_states", None)
        if not failed:
            return True, None, None
        failed_list = self._engine.failed_states_sorted(context)
        if state_name in failed:
            return (
                False,
                self._engine.transform_failure_message(context, [state_name]),
                failed_list,
            )
        # A prior step failed but this step's state did not — surface the
        # accumulated failure list without overriding this step's success.
        return True, None, failed_list

    def _is_at_end_state(self, context: ExecutionContext) -> bool:
        """Check if context is at an end state (shared logic).

        Args:
            context: Execution context

        Returns:
            True if at an end state
        """
        if not context.current_state:
            return False

        state = self.fsm.states.get(context.current_state)
        if state:
            return state.is_end

        return bool(context.metadata.get("is_end_state", False))

    def _record_trace_entry(
        self, from_state: str, to_state: str, arc_name: str | None, context: ExecutionContext
    ) -> None:
        """Record a trace entry if in trace mode (shared logic).

        Args:
            from_state: State transitioning from
            to_state: State transitioning to
            arc_name: Name of arc taken
            context: Execution context
        """
        if self.execution_mode == ExecutionMode.TRACE:
            self._trace_buffer.append(
                {
                    "from_state": from_state,
                    "to_state": to_state,
                    "transition": arc_name or f"{from_state}->{to_state}",
                    "data": context.get_data_snapshot(),
                    "timestamp": time.time(),
                }
            )

    def _record_history_step(
        self, state_name: str, arc_name: str | None, context: ExecutionContext
    ) -> None:
        """Record a history step if history is enabled (shared logic).

        Args:
            state_name: Current state name
            arc_name: Arc taken
            context: Execution context
        """
        if self._history:
            step = self._history.add_step(
                state_name=state_name,
                network_name=getattr(context, "network_name", "main"),
                data=context.data,
            )
            step.complete(arc_taken=arc_name or "transition")

    def _apply_transition(
        self,
        from_state: str,
        arc: Any,
        context: ExecutionContext,
    ) -> bool:
        """Pre-transform transition bookkeeping shared by sync and async paths.

        Updates state and state instance, checks breakpoints.
        Returns whether the new state is a breakpoint.

        Callers must call :meth:`_record_transition` AFTER executing
        state transforms so that trace/history capture post-transform data.
        """
        context.set_state(arc.target_state)
        self._update_state_instance(context, arc.target_state)
        return arc.target_state in self._breakpoints

    def _record_transition(
        self,
        from_state: str,
        arc: Any,
        context: ExecutionContext,
    ) -> None:
        """Record trace and history for a completed transition.

        Must be called AFTER state transforms so that data snapshots
        reflect post-transform state.
        """
        self._record_trace_entry(from_state, arc.target_state, arc.name, context)
        self._record_history_step(arc.target_state, arc.name, context)

    async def _call_hook_async(self, hook_name: str, *args: Any) -> None:
        """Call a hook, awaiting if it returns a coroutine.

        Args:
            hook_name: Name of hook attribute
            args: Arguments to pass to hook
        """
        hook = getattr(self._hooks, hook_name, None)
        if hook:
            try:
                result = hook(*args)
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                # A hook must not be able to fail the step, and it still
                # cannot. But a monitoring hook that has silently stopped
                # working reports nothing and says nothing about reporting
                # nothing, which is the failure mode a hook is installed
                # against.
                logger.warning(
                    "Execution hook '%s' raised and was ignored: %s",
                    hook_name,
                    exc,
                    exc_info=exc,
                )

    async def _get_available_transitions_async(
        self, context: ExecutionContext, arc_name: str | None = None
    ) -> list:
        """Get available transitions, awaiting async pre-tests."""
        early = self._get_candidate_arcs(context)
        if early is not None:
            return early

        # `_get_candidate_arcs` answers with a list when there is no current
        # state, so there is one here. Re-read rather than asserted: the
        # fallback is the same empty answer that helper would have given.
        current_state = context.current_state
        if current_state is None:
            return []

        arcs = self.fsm.get_outgoing_arcs(current_state)
        transitions: list[Any] = []
        for arc in arcs:
            if arc_name and arc.name != arc_name:
                continue
            if arc.pre_test:
                test_func = self._resolve_test_function(arc.pre_test)
                if test_func:
                    try:
                        result = test_func(context.data, context)
                        if inspect.isawaitable(result):
                            result = await result
                    except Exception:
                        logger.debug(
                            "Pre-test '%s' for arc '%s' raised — arc skipped",
                            arc.pre_test,
                            arc.name,
                            exc_info=True,
                        )
                        continue
                    if self._test_result_is_truthy(result):
                        transitions.append(arc)
            else:
                transitions.append(arc)
        return transitions

    async def _execute_arc_transform_async(
        self,
        arc: Any,
        context: ExecutionContext,
    ) -> tuple[bool, Any]:
        """Execute arc transform (async)."""
        if not arc.transform:
            return True, context.data
        arc_exec = self._prepare_arc_execution(arc, context)
        try:
            result = await arc_exec.execute_async(context, context.data)
            return True, result
        except Exception as e:
            # The result names the failure's type; the log is where its text is.
            logger.error("Arc transform failed on '%s': %s", arc.name, e, exc_info=e)
            return False, str(e)

    async def _execute_state_transforms_async(
        self,
        context: ExecutionContext,
        state_name: str,
    ) -> None:
        """Execute state transforms, awaiting async functions.

        Mirrors ExecutionEngine._execute_state_transforms() but awaits
        results from async transform functions.

        Args:
            context: Execution context.
            state_name: Name of the state being entered.
        """
        from dataknobs_fsm.core.data_wrapper import ensure_dict
        from dataknobs_fsm.functions.base import FunctionContext

        # Get the state definition
        state_def = self.fsm.get_state(state_name)
        if not state_def:
            return

        # Use base class logic to prepare transforms
        transform_functions, state_obj = self._engine.prepare_state_transform(state_def, context)

        for transform_func in transform_functions:
            # Skip running transforms on a record that already failed an
            # upstream transform — mirrors the engine's behavior so a stepped
            # record is not mutated/persisted after a transform raised. A state
            # declared run_on_failure=True (recovery/cleanup/dead-letter) is
            # exempt and runs regardless.
            if self._engine.should_skip_state_transforms(context, state_def):
                logger.debug(
                    "Skipping transform in state '%s': record already failed in %s",
                    state_name,
                    self._engine.failed_states_sorted(context),
                )
                break
            try:
                # Create function context
                func_context = FunctionContext(
                    state_name=state_name,
                    function_name=getattr(transform_func, "__name__", "transform"),
                    metadata={"state": state_name},
                    resources={},
                    variables=context.variables,
                )

                # The state object for an inline lambda, (record, context) for
                # anything that cannot take one argument -- decided by reading
                # the signature, through the same helper the engine's own
                # transform loop uses. This was a `try state_obj / except
                # (TypeError, AttributeError)` pair, and an `except` cannot
                # tell a failed argument binding from a failed body: a
                # transform with an ordinary bug in it ran twice.
                args = state_step_args(
                    transform_func,
                    state_obj=state_obj,
                    record=ensure_dict(context.data),
                    context=func_context,
                )
                result = transform_func(*args)

                # Await if the result is a coroutine
                if inspect.isawaitable(result):
                    result = await result

                # Process result using base class logic
                self._engine.process_transform_result(result, context, state_name)

            except Exception as e:
                self._engine.handle_transform_error(e, context, state_name)

    def _find_initial_state(self) -> str | None:
        """Find the initial state in the FSM (shared logic).

        Returns:
            Name of initial state or None
        """
        for state_name, state in self.fsm.states.items():
            if state.is_start:
                return state_name
        return None

    # ========== Synchronous Execution Methods ==========

    def execute_step_sync(
        self, context: ExecutionContext, arc_name: str | None = None
    ) -> StepResult:
        """Execute a single transition step synchronously.

        Synchronous wrapper over :meth:`execute_step_async`, run through the
        FSM's shared async→sync bridge so the sync and async steppers cannot
        drift (one stepping implementation, on the single async engine). Safe to
        call from within a running event loop — the bridge runs the coroutine on
        its own thread.

        Args:
            context: Execution context
            arc_name: Optional specific arc to follow

        Returns:
            StepResult with transition details
        """
        return self.fsm.get_sync_bridge().run(self.execute_step_async(context, arc_name))

    async def execute_step_async(
        self, context: ExecutionContext, arc_name: str | None = None
    ) -> StepResult:
        """Execute a single transition step asynchronously.

        Args:
            context: Execution context
            arc_name: Optional specific arc to follow

        Returns:
            StepResult with transition details
        """
        start_time = time.time()
        from_state = context.current_state or "initial"
        data_before = context.get_data_snapshot()

        try:
            error_result = await self._enter_initial_state_async(context)
            if error_result is not None:
                return error_result
            from_state = context.current_state or from_state

            transitions = await self._get_available_transitions_async(context, arc_name)
            if not transitions:
                return StepResult(
                    from_state=from_state,
                    to_state=from_state,
                    transition="none",
                    data_before=data_before,
                    data_after=context.get_data_snapshot(),
                    duration=time.time() - start_time,
                    success=True,
                    is_complete=self._is_at_end_state(context),
                )

            arc = transitions[0]
            success, result = await self._execute_arc_transform_async(arc, context)
            if success:
                context.data = result
            else:
                return StepResult(
                    from_state=from_state,
                    to_state=from_state,
                    transition=arc.name or "error",
                    data_before=data_before,
                    data_after=context.get_data_snapshot(),
                    duration=time.time() - start_time,
                    success=False,
                    error=result,
                )

            at_breakpoint = self._apply_transition(from_state, arc, context)
            await self._execute_state_transforms_async(context, arc.target_state)
            self._record_transition(from_state, arc, context)
            await self._call_hook_async("on_state_exit", from_state)
            await self._call_hook_async("on_state_enter", arc.target_state)

            success, error, failed_states = self._step_transform_failure(context, arc.target_state)
            return StepResult(
                from_state=from_state,
                to_state=arc.target_state,
                transition=arc.name or f"{from_state}->{arc.target_state}",
                data_before=data_before,
                data_after=context.get_data_snapshot(),
                duration=time.time() - start_time,
                success=success,
                error=error,
                at_breakpoint=at_breakpoint,
                is_complete=self._is_at_end_state(context),
                failed_states=failed_states,
            )

        except Exception as e:
            await self._call_hook_async("on_error", e)
            return StepResult(
                from_state=from_state,
                to_state=from_state,
                transition="error",
                data_before=data_before,
                data_after=context.get_data_snapshot(),
                duration=time.time() - start_time,
                success=False,
                error=str(e),
            )

    def run_until_breakpoint_sync(
        self, context: ExecutionContext, max_steps: int = 1000
    ) -> StepResult | None:
        """Run execution until a breakpoint is hit (synchronous).

        Args:
            context: Execution context
            max_steps: Maximum steps to execute

        Returns:
            StepResult where execution stopped, or None if no steps taken
        """
        last_result: StepResult | None = None
        data_before = context.get_data_snapshot()
        for _ in range(max_steps):
            if context.current_state in self._breakpoints:
                return StepResult(
                    from_state=context.current_state or "unknown",
                    to_state=context.current_state or "unknown",
                    transition="none",
                    data_before=data_before,
                    data_after=context.get_data_snapshot(),
                    success=True,
                    at_breakpoint=True,
                    is_complete=self._is_at_end_state(context),
                )

            result = self.execute_step_sync(context)
            last_result = result
            data_before = context.get_data_snapshot()

            if not result.success or result.is_complete or result.transition == "none":
                return result

        return last_result

    def trace_execution_sync(
        self, data: dict[str, Any] | Record, initial_state: str | None = None, max_steps: int = 1000
    ) -> list[dict[str, Any]]:
        """Execute with full tracing enabled (synchronous).

        Args:
            data: Input data
            initial_state: Optional starting state
            max_steps: Maximum steps to execute

        Returns:
            List of trace entries
        """
        self.execution_mode = ExecutionMode.TRACE
        self._trace_buffer.clear()

        context = self.create_context(data, initial_state=initial_state)

        for _ in range(max_steps):
            # Execute step (trace recording happens inside execute_step_sync)
            result = self.execute_step_sync(context)

            # Check termination conditions
            if not result.success or result.is_complete:
                break

            if result.from_state == result.to_state and result.transition == "none":
                break

        return self._trace_buffer

    def profile_execution_sync(
        self, data: dict[str, Any] | Record, initial_state: str | None = None, max_steps: int = 1000
    ) -> dict[str, Any]:
        """Execute with performance profiling (synchronous).

        Args:
            data: Input data
            initial_state: Optional starting state
            max_steps: Maximum steps to execute

        Returns:
            Profiling data
        """
        self.execution_mode = ExecutionMode.PROFILE
        self._profile_data.clear()

        context = self.create_context(data, initial_state=initial_state)

        start_time = time.time()
        transitions = 0
        state_times: dict[str, list[float]] = {}
        transition_times: list[float] = []

        for _ in range(max_steps):
            state_start = time.time()
            current_state = context.current_state

            # Execute step
            result = self.execute_step_sync(context)

            # Record timings
            if current_state:
                if current_state not in state_times:
                    state_times[current_state] = []
                state_times[current_state].append(time.time() - state_start)

            if result.success and result.from_state != result.to_state:
                transition_times.append(result.duration)
                transitions += 1

            # Check termination
            if not result.success or result.is_complete:
                break

            if result.from_state == result.to_state and result.transition == "none":
                break

        total_time = time.time() - start_time
        self._profile_data = self._compute_profile_stats(
            total_time,
            transitions,
            state_times,
            context,
            transition_times=transition_times,
        )

        return self._profile_data

    @staticmethod
    def _compute_profile_stats(
        total_time: float,
        transitions: int,
        state_times: dict[str, list[float]],
        context: ExecutionContext,
        transition_times: list[float] | None = None,
    ) -> dict[str, Any]:
        """Compute profiling statistics shared by sync and async paths.

        Args:
            total_time: Total wall-clock time for the execution.
            transitions: Number of successful state-to-state transitions.
            state_times: Per-state timing lists (time around each step call).
            context: Execution context (for states_visited count).
            transition_times: Per-transition durations from ``StepResult.duration``.
                When provided (sync path), used for ``avg_transition_time``
                as it measures time inside the step itself.  When ``None``
                (async path), falls back to flattened ``state_times``.
        """
        all_durations = transition_times or [d for times in state_times.values() for d in times]
        return {
            "total_time": total_time,
            "transitions": transitions,
            "states_visited": len(state_times),
            "avg_transition_time": (
                sum(all_durations) / len(all_durations) if all_durations else 0
            ),
            "state_times": {
                state: {
                    "count": len(times),
                    "total": sum(times),
                    "avg": sum(times) / len(times),
                    "min": min(times),
                    "max": max(times),
                }
                for state, times in state_times.items()
            },
            "final_state": context.current_state,
            "final_data": context.get_data_snapshot(),
        }

    def close(self) -> None:
        """Release lifecycle resources held by this FSM. Idempotent.

        Stops and joins the FSM's shared async→sync bridge thread — created
        lazily by repeated :meth:`execute_step_sync` stepping — and closes the
        resource manager, releasing any acquired resources, pools, and
        providers. A sync-only ``AdvancedFSM`` has no other ergonomic way to
        reach :meth:`FSM.close`; without this, its bridge daemon thread would
        live until process exit.

        Use :meth:`aclose` (or ``async with``) from async code so providers
        whose cleanup is a coroutine are awaited rather than skipped.
        """
        self._resource_manager.close()
        self.fsm.close()

    async def aclose(self) -> None:
        """Async counterpart of :meth:`close` for use in async contexts.

        Awaits the resource manager's async cleanup (so providers exposing an
        ``aclose`` / ``cleanup`` coroutine are awaited), then stops and joins
        the shared bridge thread.

        The join is offloaded rather than run inline: :meth:`FSM.close` stops
        the bridge loop and *joins* its thread, which waits for the in-flight
        step and the loop's async-generator shutdown to finish. Inline, that
        would stall the caller's event loop — freezing every other task on it
        for the whole shutdown, on the very path this class recommends for
        async callers. Awaiting the offload keeps the guarantee that the
        thread is gone when this returns.
        """
        await self._resource_manager.cleanup()
        await asyncio.to_thread(self.fsm.close)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()


class FSMDebugger:
    """Interactive debugger for FSM execution (fully synchronous)."""

    def __init__(self, fsm: AdvancedFSM):
        """Initialize debugger.

        Args:
            fsm: Advanced FSM instance to debug
        """
        self.fsm = fsm
        self.context: ExecutionContext | None = None
        self.watch_vars: dict[str, Any] = {}
        self.command_history: list[str] = []
        self.step_count: int = 0
        self.execution_history: list[StepResult] = []

    @property
    def current_state(self) -> str | None:
        """Get the current state name."""
        if not self.context:
            return None
        return self.context.get_current_state()

    @property
    def watches(self) -> dict[str, Any]:
        """Get current watch variable values."""
        return self.watch_vars.copy()

    def start(self, data: dict[str, Any] | Record, initial_state: str | None = None) -> None:
        """Start debugging session (synchronous).

        Args:
            data: Initial data
            initial_state: Optional starting state
        """
        self.context = self.fsm.create_context(data, initial_state=initial_state)
        self.step_count = 0
        self.execution_history.clear()

        print(f"Debugger started at state: {self.context.current_state or 'initial'}")
        print(f"Data: {self.context.get_data_snapshot()}")

    def step(self) -> StepResult:
        """Execute single step and return detailed result.

        Returns:
            StepResult with transition details
        """
        if not self.context:
            print("No active debugging session. Call start() first.")
            return StepResult(
                from_state="none",
                to_state="none",
                transition="error",
                success=False,
                error="No active debugging session",
            )

        result = self.fsm.execute_step_sync(self.context)
        self.step_count += 1
        self.execution_history.append(result)

        # Print step information
        if result.success:
            if result.from_state == result.to_state and result.transition == "none":
                print(f"Step {self.step_count}: No transition available from '{result.from_state}'")
            else:
                print(
                    f"Step {self.step_count}: {result.from_state} -> {result.to_state} via '{result.transition}'"
                )

            if result.at_breakpoint:
                print("*** Hit breakpoint ***")

            if result.is_complete:
                print("*** Reached end state ***")
        else:
            print(f"Step {self.step_count}: Error - {result.error}")

        # Check watches
        self._check_watches()

        return result

    def continue_to_breakpoint(self, max_steps: int = 1000) -> StepResult | None:
        """Continue execution until a breakpoint is hit.

        Steps are recorded in ``execution_history`` and counted in
        ``step_count``, keeping the debugger state consistent with
        the actual execution path.

        Args:
            max_steps: Safety limit to prevent infinite loops.

        Returns:
            StepResult where execution stopped, or None if no session
        """
        if not self.context:
            print("No active debugging session")
            return None

        print(f"Continuing from state: {self.context.current_state}")
        last_result: StepResult | None = None
        for _ in range(max_steps):
            if self.context.current_state in self.fsm._breakpoints:
                print(f"Stopped at: {self.context.current_state}")
                print("*** At breakpoint ***")
                if last_result is not None:
                    return last_result
                # Already at breakpoint before any step — synthesize result
                return StepResult(
                    from_state=self.context.current_state or "unknown",
                    to_state=self.context.current_state or "unknown",
                    transition="none",
                    data_before=self.context.get_data_snapshot(),
                    data_after=self.context.get_data_snapshot(),
                    success=True,
                    at_breakpoint=True,
                    is_complete=self.fsm._is_at_end_state(self.context),
                )

            result = self.step()
            last_result = result

            if not result.success or result.is_complete or result.transition == "none":
                return result

        return last_result

    def inspect(self, path: str = "") -> Any:
        """Inspect data at path.

        Args:
            path: Dot-separated path to data field (empty for all data)

        Returns:
            Value at path
        """
        if not self.context:
            print("No active debugging session")
            return None

        data = self.context.data

        if not path:
            return data

        # Navigate path
        for key in path.split("."):
            if isinstance(data, dict):
                data = data.get(key)
            elif hasattr(data, key):
                data = getattr(data, key)
            else:
                return None
        return data

    def watch(self, name: str, path: str) -> None:
        """Add a watch expression.

        Args:
            name: Watch name
            path: Data path to watch
        """
        self.watch_vars[name] = path
        value = self.inspect(path)
        print(f"Watch '{name}' added: {path} = {value}")

    def unwatch(self, name: str) -> None:
        """Remove a watch expression.

        Args:
            name: Watch name to remove
        """
        if name in self.watch_vars:
            del self.watch_vars[name]
            print(f"Watch '{name}' removed")

    def _check_watches(self) -> None:
        """Check and print changed watch values."""
        if not self.watch_vars:
            return

        for name, path in self.watch_vars.items():
            value = self.inspect(path)
            print(f"  Watch '{name}': {path} = {value}")

    def print_watches(self) -> None:
        """Print all watch values."""
        if not self.watch_vars:
            print("No watches set")
            return

        for name, path in self.watch_vars.items():
            value = self.inspect(path)
            print(f"{name}: {path} = {value}")

    def print_state(self) -> None:
        """Print current state information."""
        if not self.context:
            print("No active debugging session")
            return

        print("\n=== State Information ===")
        print(f"Current State: {self.context.current_state}")
        print(f"Previous State: {self.context.previous_state}")
        print(f"Is Complete: {self.context.is_complete()}")
        print("\nData:")
        data = self.context.get_data_snapshot()
        for key, value in data.items():
            print(f"  {key}: {value}")

        # Print available transitions
        transitions = self.fsm._get_available_transitions(self.context)
        if transitions:
            print("\nAvailable Transitions:")
            for arc in transitions:
                print(f"  - {arc.name or 'unnamed'} -> {arc.target_state}")
        else:
            if self.context.is_complete():
                print("\nNo transitions (end state)")
            else:
                print("\nNo available transitions")

    def inspect_current_state(self) -> dict[str, Any]:
        """Get detailed information about current state.

        Returns:
            Dictionary with state details
        """
        if not self.context:
            return {"error": "No active debugging session"}

        return {
            "state": self.context.current_state,
            "previous_state": self.context.previous_state,
            "data": self.context.get_data_snapshot(),
            "is_complete": self.context.is_complete(),
            "step_count": self.step_count,
            "at_breakpoint": self.context.current_state in self.fsm._breakpoints,
            "available_transitions": [
                {"name": arc.name, "target": arc.target_state}
                for arc in self.fsm._get_available_transitions(self.context)
            ],
        }

    def get_history(self, limit: int = 10) -> list[StepResult]:
        """Get recent execution history.

        Args:
            limit: Maximum number of steps to return

        Returns:
            List of recent step results
        """
        return self.execution_history[-limit:]

    def reset(self, data: dict[str, Any] | Record | None = None) -> None:
        """Reset debugger with new data.

        Args:
            data: New data (uses current data if None)
        """
        if data is None and self.context:
            data = self.context.data

        if data is None:
            print("No data available for reset")
            return

        self.start(data)


def create_advanced_fsm(
    config: str | Path | dict[str, Any] | FSM,
    custom_functions: Mapping[str, RegisteredFunction] | None = None,
    **kwargs: Any,
) -> AdvancedFSM:
    """Factory function to create an AdvancedFSM instance.

    Delegates to :class:`AdvancedFSM` which handles both pre-built FSM
    instances and raw config (path or dict) using
    :func:`~dataknobs_fsm.config.builder.build_fsm`.

    Args:
        config: Configuration dict, file path, or pre-built FSM instance.
        custom_functions: Optional custom functions to register.
        **kwargs: Additional arguments forwarded to AdvancedFSM.

    Returns:
        Configured AdvancedFSM instance.
    """
    return AdvancedFSM(config, custom_functions=custom_functions, **kwargs)
