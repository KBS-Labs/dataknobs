"""Stepping an FSM and running it choose the same arc.

A step evaluated arcs in the order they were declared and took the first, so it
ignored ``priority`` and the traversal strategy, and ``AdvancedFSM`` followed a
path the engine would not have taken over the same FSM and data.
"""

from typing import Any

import pytest

from dataknobs_fsm.api.advanced import AdvancedFSM, FSMDebugger
from dataknobs_fsm.config.builder import build_fsm
from dataknobs_fsm.execution.common import TraversalStrategy
from dataknobs_fsm.execution.context import ExecutionContext

MAX_STEPS = 6


def _config(arcs: list[dict[str, Any]], **settings: Any) -> dict[str, Any]:
    return {
        "name": "choice",
        "main_network": "main",
        "networks": [
            {
                "name": "main",
                "states": [
                    {"name": "s", "is_start": True},
                    {"name": "a"},
                    {"name": "b"},
                    {"name": "e", "is_end": True},
                ],
                "arcs": [*arcs, {"from": "a", "to": "s"}, {"from": "b", "to": "e"}],
            }
        ],
        **settings,
    }


PRIORITY = [{"from": "s", "to": "a", "priority": 1}, {"from": "s", "to": "b", "priority": 9}]
EQUAL = [{"from": "s", "to": "a"}, {"from": "s", "to": "b"}]
RESOURCES = [
    {"from": "s", "to": "a", "resources": ["one", "two"]},
    {"from": "s", "to": "b", "resources": ["one"]},
]


async def _stepped(advanced: AdvancedFSM) -> list[str]:
    context = ExecutionContext()
    context.data = {"x": 1}
    path: list[str] = []
    for _ in range(MAX_STEPS):
        result = await advanced.execute_step_async(context)
        assert result.success, result.error
        path = path or [result.from_state]
        path.append(result.to_state)
        if result.is_complete:
            break
    return path


@pytest.mark.parametrize(
    ("arcs", "strategy", "expected"),
    [
        (PRIORITY, "depth_first", ["s", "b", "e"]),
        (EQUAL, "depth_first", ["s", "a", "s", "a", "s", "a", "s"]),
        (EQUAL, "breadth_first", ["s", "a", "s", "b", "e"]),
        (RESOURCES, "resource_optimized", ["s", "b", "e"]),
    ],
)
async def test_a_step_takes_the_arc_a_run_takes(
    arcs: list[dict[str, Any]], strategy: str, expected: list[str]
) -> None:
    fsm = build_fsm(_config(arcs, execution_strategy=strategy))
    run = ExecutionContext()
    await fsm.get_async_engine().execute(run, {"x": 1}, max_transitions=MAX_STEPS)

    assert run.get_complete_path() == expected
    assert await _stepped(AdvancedFSM(fsm)) == expected


async def test_setting_a_strategy_changes_the_arc_a_step_takes() -> None:
    advanced = AdvancedFSM(build_fsm(_config(EQUAL)))

    advanced.set_execution_strategy(TraversalStrategy.BREADTH_FIRST)

    assert await _stepped(advanced) == ["s", "a", "s", "b", "e"]


def test_a_synchronous_step_takes_it_too() -> None:
    advanced = AdvancedFSM(build_fsm(_config(PRIORITY)))
    try:
        context = ExecutionContext()
        context.data = {"x": 1}
        assert advanced.execute_step_sync(context).to_state == "b"
    finally:
        advanced.close()


async def test_naming_an_arc_still_takes_that_one() -> None:
    advanced = AdvancedFSM(build_fsm(_config(PRIORITY)))
    context = ExecutionContext()
    context.data = {"x": 1}

    assert (await advanced.execute_step_async(context, arc_name="s->a")).to_state == "a"


def test_the_debugger_lists_arcs_in_priority_order() -> None:
    advanced = AdvancedFSM(build_fsm(_config(PRIORITY)))
    debugger = FSMDebugger(advanced)
    try:
        debugger.start({"x": 1})
        offered = debugger.inspect_current_state()["available_transitions"]
        assert [arc["target"] for arc in offered] == ["b", "a"]
    finally:
        advanced.close()


def test_a_states_transitions_are_listed_in_priority_order() -> None:
    advanced = AdvancedFSM(build_fsm(_config(PRIORITY)))

    assert [arc["target"] for arc in advanced.get_available_transitions("s")] == ["b", "a"]
