# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Common utilities shared across the execution engine and its helpers.

This module provides shared logic used by the async execution engine and the
base engine, including network selection, arc scoring, and transition
selection (``TransitionSelector``, ``TransitionSelectionMode``). It is the
lowest shared module, so it carries these primitives without importing the
engines that consume them. ``TraversalStrategy`` is defined in
``dataknobs_fsm.core.modes``, where the configuration schema can reach it too,
and is importable from here.
"""

import math
from collections.abc import Iterable
from typing import Any, Dict, List
from enum import Enum

from dataknobs_fsm.core.arc import ArcDefinition
from dataknobs_fsm.core.fsm import FSM, StateNetwork
from dataknobs_fsm.core.modes import TraversalStrategy
from dataknobs_fsm.execution.context import ExecutionContext


class TransitionSelectionMode(Enum):
    """Mode for selecting transitions."""

    STRATEGY_BASED = "strategy"  # Use TraversalStrategy (depth-first, breadth-first, etc.)
    PRIORITY_SCORING = "scoring"  # Use sophisticated multi-factor scoring
    HYBRID = "hybrid"  # Combine both approaches


class NetworkSelector:
    """Which network an engine is running in."""

    @staticmethod
    def get_current_network(fsm: FSM, context: ExecutionContext) -> StateNetwork | None:
        """The network ``context`` is currently in.

        The first of these that names a network the FSM has:

        1. the top of the network stack, inside a pushed sub-network;
        2. ``context.metadata["current_network"]``, a network name;
        3. the FSM's main network.

        ``FSM.add_network`` and ``FSM.remove_network`` keep a main network set
        for as long as there is one to set. An FSM assembled without it falls
        back to the first network that declares an initial state, then to the
        first network.

        Args:
            fsm: The FSM instance.
            context: Execution context.

        Returns:
            Current network, or None if the FSM has no networks.
        """
        if context.network_stack:
            network_name = context.network_stack[-1][0]
            if network_name in fsm.networks:
                return fsm.networks[network_name]
            context.metadata["network_selection_warning"] = (
                f"Network '{network_name}' not found in stack"
            )

        named = context.metadata.get("current_network")
        if isinstance(named, str) and named in fsm.networks:
            return fsm.networks[named]

        if fsm.main_network is not None:
            return fsm.main_network

        networks = list(fsm.networks.values())
        return next((n for n in networks if n.initial_states), networks[0] if networks else None)


class ArcScorer:
    """Common arc scoring logic for transition selection."""

    @staticmethod
    def score_arc(
        arc: ArcDefinition,
        context: ExecutionContext,
        source_state: str,
        include_history: bool = True,
        include_load_balancing: bool = True,
    ) -> float:
        """Score an arc based on multiple factors.

        Factors considered:
        1. Arc priority (higher priority = higher score)
        2. Historical success rate (higher success = higher score)
        3. Load balancing (frequently used = penalty)

        The success rate is the caller's to supply: nothing in this package
        records one. Put ``{"success_rate": <0.0 to 1.0>}`` in
        ``context.metadata`` under ``arc_<source>_<target>_stats``. An arc with
        no entry scores nothing for this factor.

        Use counts are kept by :meth:`update_arc_usage`, under
        ``arc_<source>_<target>_usage``.

        Args:
            arc: The arc to score.
            context: Execution context.
            source_state: The state the arc leaves.
            include_history: Whether to include historical success rate.
            include_load_balancing: Whether to include load balancing.

        Returns:
            Numeric score for the arc.
        """
        score = 0.0

        # Factor 1: Base priority (weighted heavily)
        score += arc.priority * 1000  # High weight for explicit priority

        # Factor 2: Historical success rate from metadata
        if include_history:
            arc_key = f"arc_{source_state}_{arc.target_state}_stats"
            if arc_key in context.metadata:
                stats = context.metadata[arc_key]
                success_rate = stats.get("success_rate", 0.5)
                score += success_rate * 50  # Weight by success rate

        # Factor 3: Load balancing - penalize frequently used arcs
        if include_load_balancing:
            usage_key = f"arc_{source_state}_{arc.target_state}_usage"
            if usage_key in context.metadata:
                usage_count = context.metadata[usage_key]
                # Logarithmic penalty for overuse
                score -= math.log(usage_count + 1) * 10

        return score

    @staticmethod
    def update_arc_usage(arc: ArcDefinition, context: ExecutionContext, source_state: str) -> None:
        """Update usage statistics for an arc.

        Args:
            arc: The arc that was used.
            context: Execution context.
            source_state: The source state of the arc.
        """
        usage_key = f"arc_{source_state}_{arc.target_state}_usage"
        context.metadata[usage_key] = context.metadata.get(usage_key, 0) + 1


def in_priority_order(arcs: Iterable[ArcDefinition]) -> List[ArcDefinition]:
    """Put arcs in the order a :class:`TransitionSelector` is offered them.

    Highest ``priority`` first. Arcs of equal priority keep the order they came
    in, which is the order they were defined.

    Args:
        arcs: Arcs leaving one state.

    Returns:
        The arcs, as a new list.
    """
    return sorted(arcs, key=lambda arc: arc.priority, reverse=True)


class TransitionSelector:
    """Common transition selection logic for execution engines."""

    def __init__(
        self,
        mode: TransitionSelectionMode = TransitionSelectionMode.HYBRID,
        default_strategy: TraversalStrategy | None = None,
    ):
        """Initialize transition selector.

        Args:
            mode: Selection mode to use.
            default_strategy: Default traversal strategy for strategy-based mode.
        """
        self.mode = mode
        self.default_strategy = default_strategy

    def select_transition(
        self,
        available: List[ArcDefinition],
        context: ExecutionContext,
        strategy: TraversalStrategy | None = None,
    ) -> ArcDefinition | None:
        """Select which transition to take from available options.

        Args:
            available: Available transitions.
            context: Execution context.
            strategy: Traversal strategy to use (for strategy-based mode).

        Returns:
            Selected arc or None.
        """
        if not available:
            return None

        # If only one option, return it
        if len(available) == 1:
            selected = available[0]
            state_name = context.current_state or ""
            ArcScorer.update_arc_usage(selected, context, state_name)
            return selected

        # Get the effective strategy
        effective_strategy = strategy or self.default_strategy

        # Select based on mode
        if self.mode == TransitionSelectionMode.STRATEGY_BASED:
            return self._select_by_strategy(available, context, effective_strategy)
        elif self.mode == TransitionSelectionMode.PRIORITY_SCORING:
            return self._select_by_scoring(available, context)
        else:  # HYBRID mode
            # Use strategy if specified, otherwise use scoring
            if effective_strategy:
                return self._select_by_strategy(available, context, effective_strategy)
            else:
                return self._select_by_scoring(available, context)

    def _select_by_strategy(
        self,
        available: List[ArcDefinition],
        context: ExecutionContext,
        strategy: TraversalStrategy | None,
    ) -> ArcDefinition | None:
        """Select transition based on traversal strategy.

        Args:
            available: Available transitions.
            context: Execution context.
            strategy: Traversal strategy.

        Returns:
            Selected arc or None.
        """
        selected = None

        if strategy == TraversalStrategy.DEPTH_FIRST:
            # Take first available (highest priority)
            selected = available[0]

        elif strategy == TraversalStrategy.BREADTH_FIRST:
            # Prefer transitions to unvisited states
            for arc in available:
                if arc.target_state not in context.state_history:
                    selected = arc
                    break
            if not selected:
                selected = available[0]

        elif strategy == TraversalStrategy.RESOURCE_OPTIMIZED:
            # Distinct names: two roles bound to one resource acquire it once.
            # ``min`` keeps the first of equals, which is the higher priority.
            selected = min(available, key=lambda arc: len(set(arc.required_resources.values())))

        else:
            # Default to first available
            selected = available[0]

        state_name = context.current_state or ""
        if selected:
            ArcScorer.update_arc_usage(selected, context, state_name)

        return selected

    def _select_by_scoring(
        self, available: List[ArcDefinition], context: ExecutionContext
    ) -> ArcDefinition | None:
        """Select transition based on multi-factor scoring.

        Args:
            available: Available transitions.
            context: Execution context.

        Returns:
            Selected arc or None.
        """
        # Score each arc
        state_name = context.current_state or ""
        arc_scores = []
        for arc in available:
            score = ArcScorer.score_arc(arc, context, state_name)
            arc_scores.append((arc, score))

        # Sort by score (highest first)
        arc_scores.sort(key=lambda x: x[1], reverse=True)

        # If top scores are tied, use round-robin for load balancing
        top_score = arc_scores[0][1]
        tied_arcs = [arc for arc, score in arc_scores if abs(score - top_score) < 0.01]

        if len(tied_arcs) > 1:
            # Use round-robin selection for tied arcs
            state_name = context.current_state or ""
            round_robin_key = f"state_{state_name}_round_robin"
            current_index: int = context.metadata.get(round_robin_key, 0)
            selected_arc = tied_arcs[current_index % len(tied_arcs)]
            context.metadata[round_robin_key] = current_index + 1
        else:
            # Return highest scoring arc
            selected_arc = arc_scores[0][0]

        # Update usage count
        state_name = context.current_state or ""
        ArcScorer.update_arc_usage(selected_arc, context, state_name)

        return selected_arc


def extract_metrics_from_context(context: ExecutionContext) -> Dict[str, Any]:
    """Extract performance metrics from execution context.

    Args:
        context: Execution context.

    Returns:
        Dictionary of metrics.
    """
    metrics: Dict[str, Any] = {}

    # Extract arc usage statistics
    arc_metrics = {}
    for key, value in context.metadata.items():
        if key.startswith("arc_") and key.endswith("_usage"):
            arc_name = key.replace("arc_", "").replace("_usage", "")
            arc_metrics[arc_name] = value

    if arc_metrics:
        metrics["arc_usage"] = arc_metrics

    # Extract network selection warnings
    if "network_selection_warning" in context.metadata:
        metrics["warnings"] = [context.metadata["network_selection_warning"]]

    # Extract batch information
    if "batch_info" in context.metadata:
        metrics["batch"] = context.metadata["batch_info"]

    # Extract execution times
    exec_times = {}
    for key, value in context.metadata.items():
        if "execution_time" in key or "acquisition_time" in key:
            exec_times[key] = value

    if exec_times:
        metrics["timing"] = exec_times

    return metrics
