"""Each run owns what it acquires, and gives all of it back when it ends.

A state's or an arc's resources are held under an owner key the engine builds
from the state (or arc) and the run. The run part was read from an
``execution_id`` attribute ``ExecutionContext`` has never had, so every run's
key ended in ``unknown`` and two runs in the same state were one owner:
``ResourceManager.acquire`` answers an owner that already holds a resource
with the handle it holds, so the second run was given the first run's handle,
and whichever left first released it while the other was still using it.
Batch and stream records run on contexts of their own and were affected the
same way.

A run that stops inside a sub-network --- a failed transform, a dead end, the
transition limit --- never pops back out, and the pop was the only place the
pushing state's resources were released. They stayed held until the manager
was torn down, one more set for every such run.

Real providers throughout: the subject is what the engine asks the manager to
acquire and release, so the provider records exactly that.
"""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

import pytest

from dataknobs_fsm.api.async_simple import AsyncSimpleFSM
from dataknobs_fsm.api.simple import SimpleFSM
from dataknobs_fsm.functions.base import FunctionContext
from dataknobs_fsm.resources.base import ResourceHealth, ResourceMetrics, ResourceStatus


class _Recorded:
    """Issues a distinct handle per acquisition and records each release."""

    built: ClassVar[list[_Recorded]] = []
    #: Every release by every recorded provider, in the order they happened.
    release_log: ClassVar[list[Any]] = []

    def __init__(self, name: str = "held", **kwargs: Any) -> None:
        self.name = name
        self.status = ResourceStatus.IDLE
        self.issued: list[str] = []
        self.released: list[Any] = []
        _Recorded.built.append(self)

    def acquire(self, **kwargs: object) -> str:
        handle = f"{self.name}-{len(self.issued) + 1}"
        self.issued.append(handle)
        return handle

    def release(self, resource: Any) -> None:
        self.released.append(resource)
        _Recorded.release_log.append(resource)

    def validate(self, resource: Any) -> bool:
        return resource is not None

    def health_check(self) -> ResourceHealth:
        return ResourceHealth.HEALTHY

    def get_metrics(self) -> ResourceMetrics:
        return ResourceMetrics()

    def close(self) -> None:
        return None


@pytest.fixture(autouse=True)
def _forget_built() -> None:
    _Recorded.built.clear()
    _Recorded.release_log.clear()


def _only_provider() -> _Recorded:
    [provider] = _Recorded.built
    return provider


_RESOURCE = {"name": "held", "type": "custom", "config": {"class": f"{__name__}:_Recorded"}}


def _holding_config() -> dict[str, Any]:
    """``hold`` acquires ``held`` and runs ``rendezvous`` before moving on."""
    return {
        "name": "holding",
        "resources": [_RESOURCE],
        "states": [
            {
                "name": "hold",
                "is_start": True,
                "resources": ["held"],
                "functions": {"transform": {"type": "registered", "name": "rendezvous"}},
            },
            {"name": "done", "is_end": True},
        ],
        "arcs": [{"from": "hold", "to": "done", "name": "leave"}],
    }


def _rendezvous(parties: int, seen: list[Any]) -> Any:
    """A transform that waits until ``parties`` runs are all inside ``hold``.

    So every run holds the resource at once, by construction rather than by
    timing, and each notes the handle it was given.
    """
    barrier = asyncio.Barrier(parties)

    async def rendezvous(data: dict[str, Any], context: FunctionContext) -> dict[str, Any]:
        seen.append(context.resources["held"])
        async with asyncio.timeout(5):
            await barrier.wait()
        return data

    return rendezvous


async def test_concurrent_runs_each_get_and_return_their_own_handle() -> None:
    seen: list[Any] = []
    fsm = AsyncSimpleFSM(_holding_config(), custom_functions={"rendezvous": _rendezvous(2, seen)})
    try:
        results = await asyncio.gather(fsm.process({"id": 1}), fsm.process({"id": 2}))
    finally:
        await fsm.close()

    assert [r["success"] for r in results] == [True, True], results
    provider = _only_provider()
    assert sorted(seen) == ["held-1", "held-2"]
    assert sorted(provider.released) == ["held-1", "held-2"]
    assert fsm.unreleased_resources == {}


async def test_concurrent_batch_records_each_get_and_return_their_own_handle() -> None:
    seen: list[Any] = []
    fsm = AsyncSimpleFSM(_holding_config(), custom_functions={"rendezvous": _rendezvous(3, seen)})
    try:
        results = await fsm.process_batch([{"id": n} for n in range(3)], max_workers=3)
    finally:
        await fsm.close()

    assert [r["success"] for r in results] == [True, True, True], results
    provider = _only_provider()
    assert sorted(seen) == ["held-1", "held-2", "held-3"]
    assert sorted(provider.released) == ["held-1", "held-2", "held-3"]


def _stuck_in_subflow_config(sub_arc: dict[str, Any]) -> dict[str, Any]:
    """``start`` holds ``held`` while it pushes into ``sub``, which never returns."""
    return {
        "name": "stuck",
        "main_network": "main",
        "resources": [_RESOURCE],
        "networks": [
            {
                "name": "main",
                "states": [
                    {
                        "name": "start",
                        "is_start": True,
                        "resources": ["held"],
                        "arcs": [
                            {"target": "after", "target_network": "sub", "return_state": "after"}
                        ],
                    },
                    {"name": "after", "arcs": [{"target": "end"}]},
                    {"name": "end", "is_end": True},
                ],
            },
            {
                "name": "sub",
                "states": [
                    {"name": "s1", "is_start": True, "arcs": [sub_arc]},
                    {"name": "s2", "is_end": True},
                ],
            },
        ],
    }


def _fail(data: dict[str, Any], context: FunctionContext) -> dict[str, Any]:
    # A ValueError is deterministic to the engine, so it fails the arc at once
    # rather than retrying with a back-off as it would a transient error.
    raise ValueError("the sub-network's transform failed")


@pytest.mark.parametrize(
    ("sub_arc", "functions"),
    [
        (
            {"target": "s2", "transform": {"type": "registered", "name": "fail"}},
            {"fail": _fail},
        ),
        ({"target": "s2", "condition": {"type": "inline", "code": "False"}}, {}),
    ],
    ids=["a-transform-fails", "a-dead-end"],
)
def test_a_run_that_stops_inside_a_subflow_releases_the_pushing_state(
    sub_arc: dict[str, Any], functions: dict[str, Any]
) -> None:
    with SimpleFSM(_stuck_in_subflow_config(sub_arc), custom_functions=functions) as fsm:
        result = fsm.process({"id": 1})
        provider = _only_provider()

        assert result["success"] is False, result
        # Released when the run ended, not later by teardown.
        assert provider.released == provider.issued == ["held-1"]


def test_a_run_that_completes_through_a_subflow_still_releases_once() -> None:
    """The control: the pop releases the pushing state, and nothing does it again."""
    config = _stuck_in_subflow_config({"target": "s2"})
    with SimpleFSM(config) as fsm:
        result = fsm.process({"id": 1})
        provider = _only_provider()

        assert result["success"] is True, result
        assert provider.released == provider.issued == ["held-1"]


def test_the_core_fsm_reports_the_transitions_a_run_made() -> None:
    """The result read ``execution_id`` and ``transition_count`` off the context.

    Neither attribute has ever existed there, so every result said ``0``
    transitions. ``ExecutionContext.get_execution_stats`` is where both are
    tracked, and the result now reads them from it.
    """
    from _trivial_fsm import trivial_config

    from dataknobs_fsm.config.builder import FSMBuilder

    fsm = FSMBuilder().build(trivial_config())

    result = fsm.execute({"x": 1})

    assert result["status"] == "completed", result
    assert result["transitions"] == 1, result
    assert result["execution_id"] is None, result


def _arc_holding_config() -> dict[str, Any]:
    """The arc from ``start`` to ``done`` acquires ``held`` for its transform."""
    return {
        "name": "arc-holding",
        "resources": [_RESOURCE],
        "states": [{"name": "start", "is_start": True}, {"name": "done", "is_end": True}],
        "arcs": [
            {
                "from": "start",
                "to": "done",
                "name": "take",
                "resources": ["held"],
                "transform": {"type": "registered", "name": "rendezvous"},
            }
        ],
    }


async def test_concurrent_runs_each_take_an_arc_with_their_own_handle() -> None:
    """The arc twin of the state case: arc owners name the run as well."""
    seen: list[Any] = []
    fsm = AsyncSimpleFSM(
        _arc_holding_config(), custom_functions={"rendezvous": _rendezvous(2, seen)}
    )
    try:
        results = await asyncio.gather(fsm.process({"id": 1}), fsm.process({"id": 2}))
    finally:
        await fsm.close()

    assert [r["success"] for r in results] == [True, True], results
    assert sorted(seen) == ["held-1", "held-2"]
    assert sorted(_only_provider().released) == ["held-1", "held-2"]


def test_every_clone_and_child_context_is_a_run_of_its_own() -> None:
    """Batch and stream records run on clones or child contexts of a template."""
    from dataknobs_fsm.execution.context import ExecutionContext

    template = ExecutionContext()
    runs = {
        template.run_id,
        template.clone().run_id,
        template.clone().run_id,
        template.create_child_context("a").run_id,
        template.create_child_context("b").run_id,
    }
    assert len(runs) == 5


def test_a_subflow_whose_entry_is_refused_releases_the_pushing_state() -> None:
    """A refused entry rolls the push back; the pushing state's hold went with it.

    The rollback discarded the frame that named the pushing state's owner, and
    the state the run then ended on was the refused one, which owned nothing.
    """
    config = _stuck_in_subflow_config({"target": "s2"})
    sub_states = config["networks"][1]["states"]
    sub_states[0]["pre_validators"] = [{"type": "inline", "code": "False"}]

    with SimpleFSM(config) as fsm:
        result = fsm.process({"id": 1})
        provider = _only_provider()

        assert result["success"] is False, result
        assert provider.released == provider.issued == ["held-1"]


def test_a_run_that_reaches_the_transition_limit_inside_a_subflow_releases() -> None:
    config = _stuck_in_subflow_config({"target": "s1"})  # s1 loops on itself

    with SimpleFSM(config) as fsm:
        result = fsm.process({"id": 1})
        provider = _only_provider()

        assert result["success"] is False, result
        assert provider.released == provider.issued == ["held-1"]


class _Other(_Recorded):
    """A second recorded provider, so two resources can be told apart."""


def _nested_config(inner_sub_arc: dict[str, Any]) -> dict[str, Any]:
    """``main.start`` holds ``held``; ``sub.sub_start`` holds ``other``; both push.

    ``sub.check`` runs after the inner sub-network returns, while the run is
    still inside ``sub`` and so still using ``held``.
    """
    return {
        "name": "nested",
        "main_network": "main",
        "resources": [
            _RESOURCE,
            {"name": "other", "type": "custom", "config": {"class": f"{__name__}:_Other"}},
        ],
        "networks": [
            {
                "name": "main",
                "states": [
                    {
                        "name": "start",
                        "is_start": True,
                        "resources": ["held"],
                        "arcs": [{"target": "end", "target_network": "sub", "return_state": "end"}],
                    },
                    {"name": "end", "is_end": True},
                ],
            },
            {
                "name": "sub",
                "states": [
                    {
                        "name": "sub_start",
                        "is_start": True,
                        "resources": ["other"],
                        "arcs": [
                            {"target": "check", "target_network": "inner", "return_state": "check"}
                        ],
                    },
                    {
                        "name": "check",
                        "functions": {"transform": {"type": "registered", "name": "check"}},
                        "arcs": [{"target": "sub_end"}],
                    },
                    {"name": "sub_end", "is_end": True},
                ],
            },
            {
                "name": "inner",
                "states": [
                    {"name": "i1", "is_start": True, "arcs": [inner_sub_arc]},
                    {"name": "i2", "is_end": True},
                ],
            },
        ],
    }


def _by_class(cls: type[_Recorded]) -> _Recorded:
    [provider] = [p for p in _Recorded.built if type(p) is cls]
    return provider


def test_returning_from_a_nested_subflow_releases_only_the_inner_pushing_state() -> None:
    """``sub`` is still running on ``held`` when the inner sub-network returns."""
    held_released_at_check: list[list[Any]] = []

    def check(data: dict[str, Any], context: FunctionContext) -> dict[str, Any]:
        held_released_at_check.append(list(_by_class(_Recorded).released))
        return data

    with SimpleFSM(_nested_config({"target": "i2"}), custom_functions={"check": check}) as fsm:
        result = fsm.process({"id": 1})

        assert result["success"] is True, result
        assert held_released_at_check == [[]], "main.start's resource was released early"
        assert _Recorded.release_log == ["other-1", "held-1"]


def test_a_state_name_is_a_different_owner_at_each_depth() -> None:
    """A pushing state and a same-named state in the network it pushed into.

    Only one state is active at each depth, so the depth is what tells two
    same-named states of one run apart --- including a network that pushes
    into itself, where the two are the same definition.
    """
    from dataknobs_fsm.execution.context import ExecutionContext

    context = ExecutionContext()
    outer = context.state_resource_owner("start")
    context.push_network("sub", "after")
    inner = context.state_resource_owner("start")
    context.pop_network()

    assert inner != outer
    assert context.state_resource_owner("start") == outer


def test_a_run_stopped_two_subflows_deep_releases_innermost_first() -> None:
    config = _nested_config({"target": "i2", "transform": {"type": "registered", "name": "fail"}})
    functions = {"fail": _fail, "check": lambda data, context: data}
    with SimpleFSM(config, custom_functions=functions) as fsm:
        result = fsm.process({"id": 1})

        assert result["success"] is False, result
        assert _Recorded.release_log == ["other-1", "held-1"]
