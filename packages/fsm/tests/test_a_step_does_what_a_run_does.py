"""A step gives functions what a run gives them, and is refused where a run is.

``AdvancedFSM`` kept copies of the engine's condition, arc-transform and
state-entry code. The copies passed no resources, ran no validators and read a
condition that raised as one that said no. Each test drives one FSM through the
engine and one through a step and compares the two.
"""

from collections.abc import Callable
from typing import Any

import pytest

from dataknobs_fsm.api.advanced import AdvancedFSM, FSMDebugger
from dataknobs_fsm.config.builder import build_fsm
from dataknobs_fsm.execution.context import ExecutionContext
from dataknobs_fsm.functions.base import ValidationError
from dataknobs_fsm.resources.base import BaseResourceProvider, ResourceHealth


def _ref(name: str, **params: Any) -> dict[str, Any]:
    return {"type": "registered", "name": name, **({"params": params} if params else {})}


def _config(
    *,
    arc: dict[str, Any] | None = None,
    start: dict[str, Any] | None = None,
    end: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "name": "parity",
        "resources": [
            {"name": name, "type": "async_database", "config": {"type": "memory"}}
            for name in ("arc_db", "start_db", "end_db")
        ],
        "states": [
            {"name": "s", "is_start": True, "arcs": [{"target": "e", **(arc or {})}]}
            | (start or {}),
            {"name": "e", "is_end": True} | (end or {}),
        ],
    }


async def _run(config: dict[str, Any], functions: dict[str, Callable[..., Any]]) -> bool:
    outcome = await build_fsm(config, functions).execute_async({"a": 1})
    return bool(outcome["status"] == "completed")


async def _step(config: dict[str, Any], functions: dict[str, Callable[..., Any]]) -> bool:
    async with AdvancedFSM(config, custom_functions=functions) as fsm:
        return (await fsm.execute_step_async(fsm.create_context({"a": 1}))).success


class _Provider(BaseResourceProvider):
    """Says whether it was closed."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.closed = False

    def acquire(self, **kwargs: Any) -> str:
        return self.name

    def release(self, resource: Any) -> None:
        return None

    def validate(self, resource: Any) -> bool:
        return True

    def health_check(self) -> ResourceHealth:
        return ResourceHealth.HEALTHY

    def close(self) -> None:
        self.closed = True


# --- What a function is given ---------------------------------------------- #


async def test_every_function_is_given_the_same_context() -> None:
    seen: dict[str, Any] = {}

    def recording(name: str, answer: Any) -> Callable[..., Any]:
        def function(data: Any, ctx: Any) -> Any:
            seen[name] = (ctx.state_name, sorted(ctx.resources), ctx.metadata)
            return data if answer is None else answer

        return function

    functions = {
        "condition": recording("condition", True),
        "arc": recording("arc", None),
        "start": recording("start", None),
        "gate": recording("gate", True),
        "end": recording("end", None),
    }
    config = _config(
        arc={
            "priority": 4,
            "resources": ["arc_db"],
            "condition": _ref("condition"),
            "transform": _ref("arc"),
        },
        start={"resources": ["start_db"], "transforms": [_ref("start")]},
        end={
            "resources": ["end_db"],
            "pre_validators": [_ref("gate")],
            "transforms": [_ref("end")],
        },
    )

    assert await _run(config, functions)
    in_a_run = dict(seen)
    seen.clear()
    assert await _step(config, functions)

    assert {name: names for name, (_, names, _) in in_a_run.items()} == {
        "start": ["start_db"],
        "condition": ["arc_db"],
        "arc": ["arc_db"],
        "gate": ["end_db"],
        "end": ["end_db"],
    }
    assert seen == in_a_run


async def test_an_arc_transform_is_given_its_params() -> None:
    """A run failed on one, and a step skipped it and reported success."""
    seen: list[int] = []

    def scale(data: dict[str, Any], ctx: Any, by: int = 1) -> dict[str, Any]:
        seen.append(by)
        return data

    config = _config(arc={"transform": [_ref("scale", by=3), _ref("scale")]})

    assert await _run(config, {"scale": scale})
    assert await _step(config, {"scale": scale})
    assert seen == [3, 1, 3, 1]


async def test_a_context_made_elsewhere_is_given_the_resources_too() -> None:
    seen: list[list[str]] = []

    def record(data: Any, ctx: Any) -> Any:
        seen.append(sorted(ctx.resources))
        return data

    config = _config(arc={"resources": ["arc_db"], "transform": _ref("record")})
    async with AdvancedFSM(config, custom_functions={"record": record}) as fsm:
        context = ExecutionContext()
        context.data = {"a": 1}
        assert (await fsm.execute_step_async(context)).success

    assert seen == [["arc_db"]]


def test_a_synchronous_step_is_given_them() -> None:
    seen: list[list[str]] = []

    def record(data: Any, ctx: Any) -> Any:
        seen.append(sorted(ctx.resources))
        return data

    config = _config(arc={"resources": ["arc_db"], "transform": _ref("record")})
    with AdvancedFSM(config, custom_functions={"record": record}) as fsm:
        assert fsm.execute_step_sync(fsm.create_context({"a": 1})).success

    assert seen == [["arc_db"]]


# --- Who holds and closes a resource ---------------------------------------- #


async def test_nothing_is_held_between_steps() -> None:
    """A context can be dropped after any step, and nothing would release it."""
    held: list[int] = []

    async with AdvancedFSM(
        _config(
            arc={"resources": ["arc_db"], "transform": _ref("count")},
            start={"resources": ["start_db"], "transforms": [_ref("count")]},
            end={"resources": ["end_db"], "transforms": [_ref("count")]},
        ),
        custom_functions={"count": lambda data, ctx: held.append(owners())},
    ) as fsm:

        def owners() -> int:
            manager = fsm.fsm.resource_manager
            return sum(len(manager.get_resource_owners(name)) for name in fsm.get_resources())

        assert (await fsm.execute_step_async(fsm.create_context({"a": 1}))).success
        assert held == [1, 1, 1]
        assert owners() == 0


async def test_a_trace_leaves_the_resources_open() -> None:
    """It closed them, so only the first trace or profile had any."""
    provider = _Provider("db")
    async with AdvancedFSM(_config() | {"resources": []}) as fsm:
        fsm.register_resource("db", provider)
        await fsm.trace_execution({"a": 1})
        await fsm.profile_execution({"a": 1})
        assert fsm.get_resources() == ["db"]
        assert not provider.closed
    assert provider.closed


async def test_configured_resources_are_listed_and_closed() -> None:
    fsm = AdvancedFSM(_config())
    assert fsm.get_resources() == ["arc_db", "start_db", "end_db"]

    await fsm.aclose()

    assert fsm.fsm.resource_manager.get_all_providers() == {}


# --- Where a record is refused ---------------------------------------------- #


def _raise(error: Exception) -> Callable[..., Any]:
    def function(data: Any, ctx: Any = None) -> Any:
        raise error

    return function


REFUSALS = [
    pytest.param(gate, answer, id=f"{gate}-{label}")
    for gate in ("pre_validators", "validators")
    for label, answer in (
        ("false", lambda data, ctx=None: False),
        ("raises", _raise(RuntimeError("boom"))),
    )
]


@pytest.mark.parametrize(("gate", "answer"), REFUSALS)
async def test_a_refused_record_stays_where_it_was(gate: str, answer: Callable[..., Any]) -> None:
    config = _config(
        arc={"transform": _ref("mark")},
        end={gate: [_ref("answer")], "transforms": [_ref("never")]},
    )
    ran: list[str] = []
    functions = {
        "answer": answer,
        "mark": lambda data, ctx: {**data, "n": data.get("n", 0) + 1},
        "never": lambda data, ctx: ran.append("never"),
    }
    assert not await _run(config, functions)

    async with AdvancedFSM(config, custom_functions=functions) as fsm:
        context = fsm.create_context({"a": 1})
        history = context.state_history.copy()
        for _ in range(2):
            result = await fsm.execute_step_async(context)
            assert not result.success
            assert (result.from_state, result.to_state) == ("s", "s")
            assert result.error is not None and "alidation failed for state 'e'" in result.error
            assert not result.is_complete
            assert context.current_state == "s"
            assert context.state_history == history
            assert context.current_state_instance is not None
            assert context.current_state_instance.definition.name == "s"
            assert context.data == {"a": 1}
    assert ran == []


@pytest.mark.parametrize("gate", ["pre_validators", "validators"])
async def test_a_start_state_can_refuse_the_record(gate: str) -> None:
    """Refused until the caller corrects it, then let through."""
    functions = {"answer": lambda data, ctx=None: data.get("ok", False)}
    config = _config(start={gate: [_ref("answer")]})
    assert not await _run(config, functions)

    async with AdvancedFSM(config, custom_functions=functions) as fsm:
        context = fsm.create_context({"a": 1})
        refused = await fsm.execute_step_async(context)
        assert not refused.success
        assert refused.error is not None and "alidation failed for state 's'" in refused.error
        assert context.current_state == "s"

        context.data["ok"] = True
        assert (await fsm.execute_step_async(context)).to_state == "e"


async def test_a_refused_record_is_the_callers_own_dict_put_back() -> None:
    """Including a pending signal, or the next step would take another arc."""

    def mark(data: dict[str, Any], ctx: Any) -> dict[str, Any]:
        data["marked"] = True
        return data

    functions = {"mark": mark, "answer": lambda data, ctx=None: data.get("ok", False)}
    config = _config(arc={"transform": _ref("mark")}, end={"validators": [_ref("answer")]})
    config["states"][0]["arcs"].insert(0, {"target": "other", "priority": 9})
    config["states"].append({"name": "other"})

    async with AdvancedFSM(config, custom_functions=functions) as fsm:
        data = {"a": 1, "_transition_signal": "e"}
        context = fsm.create_context(data)
        assert not (await fsm.execute_step_async(context)).success
        assert context.data is data
        assert data == {"a": 1, "_transition_signal": "e"}

        data["ok"] = True
        assert (await fsm.execute_step_async(context)).to_state == "e"


async def test_a_start_state_that_refuses_puts_the_record_back() -> None:
    functions = {"merge": lambda data, ctx=None: {"merged": 1}, "no": lambda data, ctx=None: False}
    config = _config(start={"pre_validators": [_ref("merge")], "validators": [_ref("no")]})
    async with AdvancedFSM(config, custom_functions=functions) as fsm:
        data = {"a": 1}
        context = fsm.create_context(data)
        assert not (await fsm.execute_step_async(context)).success
        assert context.data is data
        assert data == {"a": 1}


async def test_a_validator_can_add_to_the_record() -> None:
    functions = {"answer": lambda data, ctx=None: {"checked": True}}
    async with AdvancedFSM(
        _config(end={"validators": [_ref("answer")]}), custom_functions=functions
    ) as fsm:
        context = fsm.create_context({"a": 1})
        assert (await fsm.execute_step_async(context)).success
        assert context.data == {"a": 1, "checked": True}


async def test_a_condition_that_raises_fails_the_step() -> None:
    """It read as a condition that said no, so the step reported success."""
    config = _config(arc={"condition": _ref("condition")})
    functions = {"condition": _raise(RuntimeError("the lookup is down"))}
    assert not await _run(config, functions)

    async with AdvancedFSM(config, custom_functions=functions) as fsm:
        result = await fsm.execute_step_async(fsm.create_context({"a": 1}))

    assert not result.success
    assert result.error == "the lookup is down"
    assert result.to_state == "s"


async def test_a_condition_can_still_refuse_by_raising_a_validation_error() -> None:
    config = _config(arc={"condition": _ref("condition")})
    functions = {"condition": _raise(ValidationError("not this record"))}

    async with AdvancedFSM(config, custom_functions=functions) as fsm:
        result = await fsm.execute_step_async(fsm.create_context({"a": 1}))

    assert result.success
    assert result.transition == "none"


def test_the_debugger_awaits_an_async_condition() -> None:
    """Its own synchronous copy read the coroutine as a yes."""

    async def no(data: Any, ctx: Any) -> bool:
        return False

    fsm = AdvancedFSM(
        _config(arc={"condition": _ref("condition")}), custom_functions={"condition": no}
    )
    with fsm:
        debugger = FSMDebugger(fsm)
        debugger.start({"a": 1})
        assert debugger.inspect_current_state()["available_transitions"] == []


def test_looking_at_a_state_does_not_change_the_next_step() -> None:
    """A condition that raises is shown, and a pending signal is left pending."""
    functions = {"condition": _raise(RuntimeError("the lookup is down"))}
    fsm = AdvancedFSM(_config(arc={"condition": _ref("condition")}), custom_functions=functions)
    with fsm:
        debugger = FSMDebugger(fsm)
        debugger.start({"a": 1})
        shown = debugger.inspect_current_state()
        assert shown["available_transitions"] == []
        assert shown["error"] == "the lookup is down"

        debugger.start({"a": 1, "_transition_signal": "e"})
        shown = debugger.inspect_current_state()
        assert [arc["target"] for arc in shown["available_transitions"]] == ["e"]
        assert "error" not in shown
        assert debugger.step().to_state == "e"


def test_a_step_of_synchronous_functions_does_not_yield() -> None:
    """A caller sharing one FSM between tasks relies on steps not interleaving."""
    functions = {
        "condition": lambda data, ctx: True,
        "transform": lambda data, ctx: data,
        "gate": lambda data, ctx=None: True,
    }
    entry = {"pre_validators": [_ref("gate")], "validators": [_ref("gate")]}
    config = _config(
        arc={"condition": _ref("condition"), "transform": _ref("transform")},
        start=entry | {"transforms": [_ref("transform")]},
        end=entry | {"transforms": [_ref("transform")]},
    )
    with AdvancedFSM(config, custom_functions=functions) as fsm:
        step = fsm.execute_step_async(fsm.create_context({"a": 1}))
        with pytest.raises(StopIteration) as finished:
            step.send(None)

    assert finished.value.value.to_state == "e"
