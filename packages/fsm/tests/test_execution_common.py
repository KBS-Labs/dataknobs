"""Selecting a network, scoring an arc and choosing a transition.

Every object here is the real one. A stand-in that answers to any attribute is
how rules reading attributes no arc and no network has came to have passing
tests.
"""

from typing import Any

import pytest

from dataknobs_fsm.core.arc import ArcDefinition
from dataknobs_fsm.core.fsm import FSM
from dataknobs_fsm.core.modes import ProcessingMode
from dataknobs_fsm.core.network import StateNetwork
from dataknobs_fsm.core.state import StateDefinition
from dataknobs_fsm.execution.common import (
    ArcScorer,
    NetworkSelector,
    TransitionSelectionMode,
    TransitionSelector,
    TraversalStrategy,
    extract_metrics_from_context,
)
from dataknobs_fsm.execution.context import ExecutionContext


def _network(name: str, *, initial: bool = True) -> StateNetwork:
    network = StateNetwork(name)
    network.add_state(StateDefinition(name=f"{name}_state"), initial=initial)
    return network


def _fsm(*networks: StateNetwork, main: str | None = None) -> FSM:
    fsm = FSM("test")
    for network in networks:
        fsm.add_network(network, is_main=network.name == main)
    return fsm


def _fsm_without_a_main_network(*networks: StateNetwork) -> FSM:
    """``add_network`` always leaves a main network set; this clears it."""
    fsm = _fsm(*networks)
    fsm.main_network_name = None
    return fsm


def _context(state: str = "state1", **metadata: Any) -> ExecutionContext:
    context = ExecutionContext()
    context.set_state(state)
    context.metadata.update(metadata)
    return context


class TestNetworkSelector:
    """Which network the engine is in."""

    def test_the_top_of_the_stack_wins(self) -> None:
        fsm = _fsm(_network("one"), _network("two"), main="one")
        context = _context(current_network="one")
        context.push_network("two", "return_state")

        assert NetworkSelector.get_current_network(fsm, context) is fsm.networks["two"]

    def test_a_named_network_wins_over_the_main_one(self) -> None:
        fsm = _fsm(_network("one"), _network("two"), main="one")

        current = NetworkSelector.get_current_network(fsm, _context(current_network="two"))

        assert current is fsm.networks["two"]

    def test_the_main_network_otherwise(self) -> None:
        fsm = _fsm(_network("one"), _network("two"), main="two")

        assert NetworkSelector.get_current_network(fsm, _context()) is fsm.networks["two"]

    def test_a_network_is_not_chosen_for_what_it_is_called(self) -> None:
        """A run's data mode does not move it off the main network."""
        fsm = _fsm(_network("one"), _network("batch_network"), main="one")
        context = ExecutionContext(data_mode=ProcessingMode.BATCH)

        assert NetworkSelector.get_current_network(fsm, context) is fsm.networks["one"]

    def test_with_no_main_network_one_that_can_be_entered_is_used(self) -> None:
        fsm = _fsm_without_a_main_network(_network("one", initial=False), _network("two"))

        assert NetworkSelector.get_current_network(fsm, _context()) is fsm.networks["two"]

    def test_with_none_that_can_be_entered_the_first_is_used(self) -> None:
        fsm = _fsm_without_a_main_network(
            _network("one", initial=False), _network("two", initial=False)
        )

        assert NetworkSelector.get_current_network(fsm, _context()) is fsm.networks["one"]

    def test_an_fsm_with_no_networks_has_no_current_one(self) -> None:
        assert NetworkSelector.get_current_network(FSM("empty"), _context()) is None

    def test_an_unknown_network_on_the_stack_is_recorded(self) -> None:
        fsm = _fsm(_network("one"))
        context = _context()
        context.push_network("missing_network", "return_state")

        assert NetworkSelector.get_current_network(fsm, context) is fsm.networks["one"]
        assert "missing_network" in context.metadata["network_selection_warning"]


class TestArcScorer:
    """What an arc scores."""

    def test_priority(self) -> None:
        arc = ArcDefinition(target_state="state2", priority=5)

        assert ArcScorer.score_arc(arc, _context(), "state1") == 5000

    def test_needing_resources_scores_nothing_either_way(self) -> None:
        arc = ArcDefinition(target_state="state2", required_resources={"database": "db"})

        assert ArcScorer.score_arc(arc, _context(), "state1") == 0

    def test_a_supplied_success_rate(self) -> None:
        arc = ArcDefinition(target_state="state2")
        context = _context(arc_state1_state2_stats={"success_rate": 0.8})

        assert ArcScorer.score_arc(arc, context, "state1") == 40
        assert ArcScorer.score_arc(arc, context, "state1", include_history=False) == 0

    def test_use_counts_against_it(self) -> None:
        arc = ArcDefinition(target_state="state2")
        context = _context(arc_state1_state2_usage=10)

        # -log(11) * 10
        assert ArcScorer.score_arc(arc, context, "state1") == pytest.approx(-23.978, rel=0.01)
        assert ArcScorer.score_arc(arc, context, "state1", include_load_balancing=False) == 0

    def test_every_factor_together(self) -> None:
        arc = ArcDefinition(target_state="state2", priority=2)
        context = _context(arc_state1_state2_stats={"success_rate": 0.6}, arc_state1_state2_usage=5)

        # priority (2000) + history (30) - usage (log(6) * 10)
        assert ArcScorer.score_arc(arc, context, "state1") == pytest.approx(2012.08, abs=0.01)

    def test_a_use_is_counted(self) -> None:
        arc = ArcDefinition(target_state="state2")
        context = _context()

        ArcScorer.update_arc_usage(arc, context, "state1")
        ArcScorer.update_arc_usage(arc, context, "state1")

        assert context.metadata["arc_state1_state2_usage"] == 2


class TestTransitionSelector:
    """Which of the available arcs is taken."""

    def test_nothing_available(self) -> None:
        assert TransitionSelector().select_transition([], _context()) is None

    def test_a_single_option_is_taken_and_counted(self) -> None:
        arc = ArcDefinition(target_state="state2")
        context = _context()

        assert TransitionSelector().select_transition([arc], context) is arc
        assert context.metadata["arc_state1_state2_usage"] == 1

    def test_depth_first_takes_the_first(self) -> None:
        first, second = ArcDefinition(target_state="a"), ArcDefinition(target_state="b")
        selector = TransitionSelector(
            TransitionSelectionMode.STRATEGY_BASED, TraversalStrategy.DEPTH_FIRST
        )

        assert selector.select_transition([first, second], _context()) is first

    def test_breadth_first_prefers_a_state_not_visited(self) -> None:
        first, second = ArcDefinition(target_state="visited"), ArcDefinition(target_state="new")
        context = _context("visited")
        context.set_state("state1")
        selector = TransitionSelector(TransitionSelectionMode.STRATEGY_BASED)

        taken = selector.select_transition(
            [first, second], context, strategy=TraversalStrategy.BREADTH_FIRST
        )

        assert taken is second

    @pytest.mark.parametrize(
        ("first", "second", "expected"),
        [
            ({"a": "r1", "b": "r2"}, {"a": "r1"}, "second"),
            ({"a": "r1"}, {}, "second"),
            # One resource under two roles is acquired once.
            ({"a": "r1", "b": "r1"}, {"a": "r1", "b": "r2"}, "first"),
            # Equal needs leave the offered order, highest priority first.
            ({"a": "r1"}, {"a": "r2"}, "first"),
        ],
    )
    def test_resource_optimized_takes_the_fewest_resources(
        self, first: dict[str, str], second: dict[str, str], expected: str
    ) -> None:
        arcs = [
            ArcDefinition(target_state="first", required_resources=first),
            ArcDefinition(target_state="second", required_resources=second),
        ]
        selector = TransitionSelector(TransitionSelectionMode.STRATEGY_BASED)

        taken = selector.select_transition(
            arcs, _context(), strategy=TraversalStrategy.RESOURCE_OPTIMIZED
        )

        assert taken is not None
        assert taken.target_state == expected

    def test_scoring_takes_the_highest_score(self) -> None:
        low = ArcDefinition(target_state="a", priority=1)
        high = ArcDefinition(target_state="b", priority=5)
        selector = TransitionSelector(TransitionSelectionMode.PRIORITY_SCORING)

        assert selector.select_transition([low, high], _context()) is high

    def test_scoring_shares_use_between_equals(self) -> None:
        arcs = [ArcDefinition(target_state=name) for name in ("a", "b")]
        selector = TransitionSelector(TransitionSelectionMode.PRIORITY_SCORING)
        context = _context()

        for _ in range(6):
            selector.select_transition(arcs, context)

        assert context.metadata["arc_state1_a_usage"] == 3
        assert context.metadata["arc_state1_b_usage"] == 3

    def test_scoring_takes_turns_between_arcs_whose_scores_stay_tied(self) -> None:
        """Two arcs to one state share a use count, so only the turn parts them."""
        arcs = [ArcDefinition(target_state="a", pre_test=name) for name in ("one", "two")]
        selector = TransitionSelector(TransitionSelectionMode.PRIORITY_SCORING)
        context = _context()

        taken = [selector.select_transition(arcs, context) for _ in range(4)]

        assert [arc.pre_test for arc in taken if arc] == ["one", "two", "one", "two"]
        assert context.metadata["state_state1_round_robin"] == 4

    def test_hybrid_uses_a_strategy_when_there_is_one(self) -> None:
        low = ArcDefinition(target_state="a", priority=1)
        high = ArcDefinition(target_state="b", priority=5)
        selector = TransitionSelector(TransitionSelectionMode.HYBRID)

        by_strategy = selector.select_transition(
            [low, high], _context(), strategy=TraversalStrategy.DEPTH_FIRST
        )

        assert by_strategy is low
        assert selector.select_transition([low, high], _context()) is high


class TestExtractMetricsFromContext:
    """What a context's metadata says about a run."""

    def test_an_empty_context(self) -> None:
        assert extract_metrics_from_context(ExecutionContext()) == {}

    def test_every_kind_together(self) -> None:
        context = _context(
            arc_state1_state2_usage=10,
            arc_state2_state3_usage=3,
            network_selection_warning="Warning message",
            batch_info={"size": 50},
            execution_time_total=5.5,
            resource_acquisition_time=0.3,
            unrelated_key="ignored",
        )

        assert extract_metrics_from_context(context) == {
            "arc_usage": {"state1_state2": 10, "state2_state3": 3},
            "warnings": ["Warning message"],
            "batch": {"size": 50},
            "timing": {"execution_time_total": 5.5, "resource_acquisition_time": 0.3},
        }
