"""The scripted memory databases: a real memory store that records and fails on cue.

Each behaviour is asserted on both twins through one driver, so the twins are
held to one contract rather than two that happen to agree today.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import pytest

from dataknobs_common.exceptions import ConcurrencyError
from dataknobs_data.backends.memory import AsyncMemoryDatabase, SyncMemoryDatabase
from dataknobs_data.query import Query
from dataknobs_data.records import Record
from dataknobs_data.testing import (
    SCRIPTED_OPERATIONS,
    _scripted,
    DatabaseCall,
    ScriptedAsyncMemoryDatabase,
    ScriptedSyncMemoryDatabase,
)


class Driver:
    """Calls one twin's operations the same way, awaiting where it must."""

    def __init__(self, db: ScriptedSyncMemoryDatabase | ScriptedAsyncMemoryDatabase) -> None:
        self.db = db

    async def __call__(self, operation: str, *args: Any, **kwargs: Any) -> Any:
        result = getattr(self.db, operation)(*args, **kwargs)
        if inspect.isawaitable(result):
            return await result
        return result

    async def stream(self, query: Query | None = None) -> list[Record]:
        if isinstance(self.db, ScriptedAsyncMemoryDatabase):
            return [record async for record in self.db.stream_read(query)]
        return list(self.db.stream_read(query))


@pytest.fixture(
    params=[ScriptedSyncMemoryDatabase, ScriptedAsyncMemoryDatabase], ids=["sync", "async"]
)
def run(request: pytest.FixtureRequest) -> Driver:
    return Driver(request.param())


def _row(n: int) -> Record:
    return Record({"n": n})


async def test_it_is_the_memory_backend(run: Driver) -> None:
    record_id = await run("create", _row(1))

    assert (await run("read", record_id)).get_value("n") == 1
    assert isinstance(run.db, SyncMemoryDatabase | AsyncMemoryDatabase)


async def test_every_call_is_recorded_in_order_with_its_arguments(run: Driver) -> None:
    record = _row(1)
    record_id = await run("create", record)
    await run("exists", record_id)

    assert [call.operation for call in run.db.calls] == ["create", "exists"]
    assert run.db.calls[0] == DatabaseCall("create", {"record": record})
    assert run.db.calls_to("exists") == [DatabaseCall("exists", {"id": record_id})]


async def test_the_calls_a_database_makes_to_itself_are_recorded_too(run: Driver) -> None:
    await run("all")

    assert [call.operation for call in run.db.calls] == ["all", "search"]


async def test_a_fault_raises_before_the_operation_runs(run: Driver) -> None:
    run.db.fail_on("create", ValueError("refused"))

    with pytest.raises(ValueError, match="refused"):
        await run("create", _row(1))

    assert await run("count") == 0
    assert len(run.db.calls_to("create")) == 1, "a failed call is still recorded"


async def test_an_exception_class_is_raised_naming_the_operation(run: Driver) -> None:
    run.db.fail_on("connect", ConnectionError)

    with pytest.raises(ConnectionError, match="connect failed: injected fault"):
        await run("connect")


async def test_a_factory_builds_the_error_from_the_call(run: Driver) -> None:
    run.db.fail_on(
        "update",
        lambda call: ConcurrencyError("bumped", context={"id": call.arguments["id"]}),
    )
    record_id = await run("create", _row(1))

    with pytest.raises(ConcurrencyError) as raised:
        await run("update", record_id, _row(2))

    assert raised.value.context == {"id": record_id}


async def test_a_factory_returning_something_else_is_named(run: Driver) -> None:
    run.db.fail_on("count", lambda call: "not an exception")  # type: ignore[arg-type,return-value]

    with pytest.raises(TypeError, match="returned 'not an exception', not an exception"):
        await run("count")


@pytest.mark.parametrize(("calls", "failing"), [(1, [1]), ({2, 3}, [2, 3]), (None, [1, 2, 3, 4])])
async def test_calls_choose_which_calls_fail(run: Driver, calls: Any, failing: list[int]) -> None:
    run.db.fail_on("count", RuntimeError("down"), calls=calls)
    failed = []

    for nth in range(1, 5):
        try:
            await run("count")
        except RuntimeError:
            failed.append(nth)

    assert failed == failing


async def test_clearing_the_log_does_not_renumber_the_calls_a_fault_awaits(run: Driver) -> None:
    run.db.fail_on("count", RuntimeError("down"), calls=2)
    await run("count")
    run.db.calls.clear()

    with pytest.raises(RuntimeError):
        await run("count")
    assert len(run.db.calls_to("count")) == 1


async def test_where_fails_only_a_matching_record(run: Driver) -> None:
    run.db.fail_on("create", ValueError("two refused"), where=lambda r: r.get_value("n") == 2)

    await run("create", _row(1))
    with pytest.raises(ValueError, match="two refused"):
        await run("create", _row(2))
    await run("create", _row(3))

    assert sorted(r.get_value("n") for r in await run("all")) == [1, 3]


@pytest.mark.parametrize("operation", ["create_batch", "upsert_batch"])
async def test_where_fails_a_batch_holding_any_matching_record(run: Driver, operation: str) -> None:
    run.db.fail_on(operation, ValueError("refused"), where=lambda r: r.get_value("n") == 2)

    await run(operation, [_row(1), _row(3)])
    with pytest.raises(ValueError):
        await run(operation, [_row(1), _row(2)])

    assert await run("count") == 2


async def test_where_reaches_the_records_of_update_and_upsert(run: Driver) -> None:
    first = await run("create", _row(1))
    second = await run("create", _row(5))
    for operation in ("update", "upsert"):
        run.db.fail_on(operation, ValueError(operation), where=lambda r: r.get_value("n") == 2)
    run.db.fail_on("update_batch", ValueError("batch"), where=lambda r: r.get_value("n") == 2)

    with pytest.raises(ValueError, match="update"):
        await run("update", first, _row(2))
    with pytest.raises(ValueError, match="upsert"):
        await run("upsert", first, _row(2))
    with pytest.raises(ValueError, match="upsert"):
        await run("upsert", Record({"n": 2}, id="fresh"))
    with pytest.raises(ValueError, match="batch"):
        await run("update_batch", [(second, _row(6)), (first, _row(2))])

    assert await run("update", first, _row(3)) is True


async def test_when_judges_the_whole_call(run: Driver) -> None:
    await run("upsert", "good", _row(1))
    await run("upsert", "bad", _row(1))
    run.db.fail_on("update", ValueError("refused"), when=lambda call: call.arguments["id"] == "bad")
    run.db.fail_on("read", KeyError("gone"), when=lambda call: call.arguments["id"] == "bad")

    assert await run("update", "good", _row(2)) is True
    with pytest.raises(ValueError):
        await run("update", "bad", _row(2))
    with pytest.raises(KeyError):
        await run("read", "bad")
    assert (await run("read", "good")).get_value("n") == 2


async def test_calls_and_where_must_both_hold(run: Driver) -> None:
    run.db.fail_on("create", ValueError("refused"), calls=2, where=lambda r: r.get_value("n") == 2)

    await run("create", _row(2))  # first call: matches the record, not the call
    await run("create", _row(1))  # second call: matches the call, not the record

    assert await run("count") == 2


async def test_a_cleared_fault_stops_raising(run: Driver) -> None:
    fault = run.db.fail_on("connect", ConnectionError("unreachable"))
    with pytest.raises(ConnectionError):
        await run("connect")

    fault.clear()
    await run("connect")

    assert (fault.fired, fault.active) == (1, False)


async def test_the_first_matching_fault_is_the_one_raised(run: Driver) -> None:
    run.db.fail_on("count", KeyError("first"), calls=1)
    run.db.fail_on("count", LookupError("second"))

    with pytest.raises(KeyError):
        await run("count")
    with pytest.raises(LookupError, match="second"):
        await run("count")


async def test_a_read_fails_when_it_is_first_iterated(run: Driver) -> None:
    await run("create", _row(1))
    run.db.fail_on("stream_read", ConnectionError("scroll lost"))

    with pytest.raises(ConnectionError, match="scroll lost"):
        await run.stream()


async def test_a_fault_on_search_reaches_the_reads_built_on_it(run: Driver) -> None:
    await run("create", _row(1))
    run.db.fail_on("search", ConnectionError("down"))

    with pytest.raises(ConnectionError):
        await run.stream(Query())
    with pytest.raises(ConnectionError):
        await run("all")


async def test_an_unfailed_read_streams_everything(run: Driver) -> None:
    await run("create_batch", [_row(1), _row(2)])

    assert sorted(r.get_value("n") for r in await run.stream()) == [1, 2]
    assert [call.operation for call in run.db.calls_to("stream_read")] == ["stream_read"]


@pytest.mark.parametrize("db_type", [ScriptedSyncMemoryDatabase, ScriptedAsyncMemoryDatabase])
@pytest.mark.parametrize(
    ("setup", "error", "message"),
    [
        (
            lambda db: db.fail_on("vector_search", ValueError),
            ValueError,
            "'vector_search' is not scripted",
        ),
        (lambda db: db.calls_to("nope"), ValueError, "'nope' is not scripted"),
        (
            lambda db: db.fail_on("read", ValueError, where=bool),
            ValueError,
            "read carries no record",
        ),
        (lambda db: db.fail_on("read", ValueError, calls=0), ValueError, "calls count from 1"),
        (lambda db: db.fail_on("read", int), TypeError, "is a class but not an exception"),
    ],
    ids=["unscripted", "unscripted-log", "where-without-record", "call-zero", "not-an-exception"],
)
def test_a_fault_that_could_never_fire_is_refused_when_it_is_set(
    db_type: type, setup: Callable[[Any], Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        setup(db_type())


@pytest.mark.parametrize(
    ("scripted", "memory"),
    [
        (ScriptedSyncMemoryDatabase, SyncMemoryDatabase),
        (ScriptedAsyncMemoryDatabase, AsyncMemoryDatabase),
    ],
)
def test_every_scripted_operation_keeps_its_flavour_and_signature(
    scripted: type, memory: type
) -> None:
    def flavour(function: Callable[..., Any]) -> str:
        if inspect.isasyncgenfunction(function):
            return "async generator"
        if inspect.iscoroutinefunction(function):
            return "coroutine"
        if inspect.isgeneratorfunction(function):
            return "generator"
        return "plain"

    for operation in sorted(SCRIPTED_OPERATIONS):
        wrapper, body = getattr(scripted, operation), getattr(memory, operation)
        assert flavour(wrapper) == flavour(body), operation
        assert inspect.signature(wrapper) == inspect.signature(body), operation


class _Holding:
    """A read that holds something until it is closed, behind the scripted wrapper.

    The memory backend's own read holds nothing, so closing early looks the
    same whether or not the close reached it; this body makes it visible.
    ``_scripted`` is applied by hand because an override on a subclass of a
    scripted database is not wrapped.
    """

    def __init__(self) -> None:
        self.held = 0


@pytest.mark.parametrize("flavour", ["sync", "async"])
async def test_closing_a_read_early_closes_the_read_behind_it(flavour: str) -> None:
    holding = _Holding()

    def sync_body(self: Any) -> Any:
        holding.held += 1
        try:
            yield from (Record({"n": n}) for n in range(3))
        finally:
            holding.held -= 1

    async def async_body(self: Any) -> Any:
        holding.held += 1
        try:
            for n in range(3):
                yield Record({"n": n})
        finally:
            holding.held -= 1

    if flavour == "sync":
        db: Any = ScriptedSyncMemoryDatabase()
        reads = _scripted("stream_read", sync_body)(db)
        next(reads)
        assert holding.held == 1
        reads.close()
    else:
        db = ScriptedAsyncMemoryDatabase()
        reads = _scripted("stream_read", async_body)(db)
        await anext(reads)
        assert holding.held == 1
        await reads.aclose()

    assert holding.held == 0, "the close did not reach the read behind the wrapper"
    assert [call.operation for call in db.calls] == ["stream_read"]
