"""The traversal strategy an FSM is configured with is the one that runs it.

``execution_strategy`` was a documented configuration key that nothing read:
every engine was built depth-first whatever the document said. These tests run
real FSMs and look at the path taken, so a key that stops being read fails here
rather than passing because an attribute was set.
"""

from typing import Any

import pytest
from pydantic import ValidationError

from dataknobs_fsm.api.advanced import AdvancedFSM
from dataknobs_fsm.api.async_simple import AsyncSimpleFSM
from dataknobs_fsm.config.builder import build_fsm
from dataknobs_fsm.config.schema import (
    ExecutionStrategy,
    UseCaseTemplate,
    apply_template,
)
from dataknobs_fsm.core.fsm import FSM
from dataknobs_fsm.execution import BatchExecutor
from dataknobs_fsm.execution.async_batch import AsyncBatchExecutor
from dataknobs_fsm.execution.async_engine import AsyncExecutionEngine
from dataknobs_fsm.execution.async_stream import AsyncStreamExecutor
from dataknobs_fsm.execution.common import TraversalStrategy
from dataknobs_fsm.execution.context import ExecutionContext


def _config(**settings: Any) -> dict[str, Any]:
    """``s`` offers a way back to itself through ``a`` first, and a way out second.

    Depth-first takes the first arc every time and never leaves; breadth-first
    prefers a state it has not visited, so its second choice is the way out.
    """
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
                "arcs": [
                    {"from": "s", "to": "a"},
                    {"from": "s", "to": "b"},
                    {"from": "a", "to": "s"},
                    {"from": "b", "to": "e"},
                ],
            }
        ],
        **settings,
    }


async def _path(engine: AsyncExecutionEngine) -> list[str]:
    context = ExecutionContext()
    await engine.execute(context, {"x": 1}, max_transitions=6)
    return context.get_complete_path()


BREADTH_FIRST_PATH = ["s", "a", "s", "b", "e"]


async def test_a_configured_strategy_runs_the_fsm() -> None:
    fsm = build_fsm(_config(execution_strategy="breadth_first"))

    assert await _path(fsm.get_async_engine()) == BREADTH_FIRST_PATH


async def test_without_one_the_fsm_runs_depth_first() -> None:
    fsm = build_fsm(_config())

    assert await _path(fsm.get_async_engine()) == ["s", "a", "s", "a", "s", "a", "s"]


async def test_every_surface_that_builds_an_engine_uses_it() -> None:
    fsm = build_fsm(_config(execution_strategy="breadth_first"))
    simple = AsyncSimpleFSM(_config(execution_strategy="breadth_first"))
    engines = {
        "advanced": AdvancedFSM(fsm)._engine,
        "async batch": AsyncBatchExecutor(fsm).engine,
        "async stream": AsyncStreamExecutor(fsm).engine,
        "async simple": simple._async_engine,
    }
    try:
        for surface, engine in engines.items():
            assert await _path(engine) == BREADTH_FIRST_PATH, surface
    finally:
        await simple.close()


async def test_an_engine_given_a_strategy_uses_that_one() -> None:
    fsm = build_fsm(_config(execution_strategy="breadth_first"))

    engine = AsyncExecutionEngine(fsm, strategy=TraversalStrategy.DEPTH_FIRST)

    assert await _path(engine) == ["s", "a", "s", "a", "s", "a", "s"]


async def test_the_strategy_asked_of_the_shared_engine_is_used() -> None:
    """``get_async_engine`` took a ``strategy`` and dropped it."""
    fsm = build_fsm(_config())

    assert await _path(fsm.get_async_engine(strategy="breadth_first")) == BREADTH_FIRST_PATH
    # Asking for the engine without naming one leaves it as it was.
    assert fsm.get_async_engine().strategy is TraversalStrategy.BREADTH_FIRST


async def test_resource_optimized_takes_the_arc_that_needs_the_fewest() -> None:
    config = _config(execution_strategy="resource_optimized")
    config["networks"][0]["arcs"][0]["resources"] = ["one", "two"]
    config["networks"][0]["arcs"][1]["resources"] = ["one"]
    fsm = build_fsm(config)

    assert await _path(fsm.get_async_engine()) == ["s", "b", "e"]


def test_a_benchmark_does_not_change_the_arcs_another_run_takes() -> None:
    """A benchmark set its strategies on the engine every surface shares.

    It put the old one back afterwards, so only a run that overlapped it saw
    the difference. The hook is that run: it starts while the benchmark is
    still going, on the engine ``SimpleFSM`` and ``FSM.execute`` use.
    """
    fsm = build_fsm(_config())
    overlapping: list[list[str]] = []
    started = False

    async def run_alongside(*_: Any) -> None:
        nonlocal started
        if not started:
            started = True
            overlapping.append(await _path(fsm.get_async_engine()))

    fsm.get_async_engine().add_pre_transition_hook(run_alongside)

    results = BatchExecutor(fsm, parallelism=1).create_benchmark(
        [{"x": 1}], [{"name": "wide", "strategy": "breadth_first"}]
    )

    assert overlapping == [["s", "a", "s", "a", "s", "a", "s"]]
    # The benchmark did use its own strategy: depth-first never finishes here.
    assert results["wide"]["success_rate"] == 1.0


def test_a_strategy_nothing_defines_is_refused_where_it_is_set() -> None:
    """An unknown value used to be stored, and chose arcs depth-first."""
    fsm = build_fsm(_config())
    advanced = AdvancedFSM(fsm)

    with pytest.raises(ValueError, match="sideways"):
        AsyncExecutionEngine(fsm, strategy="sideways")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sideways"):
        advanced.set_execution_strategy("sideways")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sideways"):
        BatchExecutor(fsm).create_benchmark([{"x": 1}], [{"name": "n", "strategy": "sideways"}])


def test_a_configured_stream_optimized_says_what_to_write_instead() -> None:
    with pytest.raises(ValidationError, match="depth_first") as refused:
        build_fsm(_config(execution_strategy="stream_optimized"))

    assert "stream_optimized" in str(refused.value)


@pytest.mark.parametrize("template", list(UseCaseTemplate))
def test_every_template_names_a_strategy_that_exists(template: UseCaseTemplate) -> None:
    fsm = build_fsm(_config(**apply_template(template)))

    assert fsm.execution_strategy in TraversalStrategy


def test_the_configuration_and_the_engine_share_one_vocabulary() -> None:
    assert ExecutionStrategy is TraversalStrategy


def test_the_strategy_survives_a_copy_and_a_round_trip() -> None:
    fsm = FSM("f", execution_strategy=TraversalStrategy.BREADTH_FIRST)

    assert fsm.clone().execution_strategy is TraversalStrategy.BREADTH_FIRST
    assert FSM.from_dict(fsm.to_dict()).execution_strategy is TraversalStrategy.BREADTH_FIRST
    # A payload written before the key existed reads as the default.
    old = fsm.to_dict()
    del old["execution_strategy"]
    assert FSM.from_dict(old).execution_strategy is TraversalStrategy.DEPTH_FIRST
