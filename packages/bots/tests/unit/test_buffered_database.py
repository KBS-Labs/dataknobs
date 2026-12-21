"""A ``MemoryBank`` on a database held in memory over an asynchronous one."""

from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path
from typing import Any

import pytest
from dataknobs_common import loop_shutdown
from dataknobs_data import AsyncDatabase, Record
from dataknobs_data.backends.memory import AsyncMemoryDatabase
from dataknobs_data.backends.sqlite_async import AsyncSQLiteDatabase

from dataknobs_bots.memory import ArtifactBank, BufferedDatabase, MemoryBank
from dataknobs_bots.memory.bank import flush_banks
from dataknobs_bots.memory.buffered import BankConnections


class Refusing(AsyncMemoryDatabase):
    """Refuses to store a record with one of ``refused`` as its name."""

    refused: tuple[str, ...] = ()

    async def create(self, record: Record) -> str:
        self._check(record)
        return await super().create(record)

    async def update(self, id: str, record: Record, **kwargs: Any) -> bool:
        self._check(record)
        return await super().update(id, record, **kwargs)

    def _check(self, record: Record) -> None:
        if record.get_value("name") in self.refused:
            raise ConnectionError("refused")


async def _bank(db: AsyncDatabase, **kwargs: Any) -> MemoryBank:
    bank = MemoryBank("notes", {}, BufferedDatabase(db), storage_mode="external", **kwargs)
    await bank.refresh()
    return bank


def _names(bank: MemoryBank) -> list[str]:
    return [record.data["name"] for record in bank.all()]


async def _stored(db: AsyncDatabase) -> list[str]:
    return sorted(record.get_value("name") for record in await db.all())


async def test_changes_are_stored_by_a_flush() -> None:
    db = AsyncMemoryDatabase()
    bank = await _bank(db)
    ann, bob = bank.add({"name": "Ann"}), bank.add({"name": "Bob"})
    assert await _stored(db) == []
    await bank.flush()
    assert await _stored(db) == ["Ann", "Bob"]

    bank.update(ann, {"name": "Amy"})
    bank.remove(bob)
    bank.remove(bank.add({"name": "Cy"}))
    await bank.flush()

    assert await _stored(db) == ["Amy"]
    assert _names(await _bank(db)) == ["Amy"]


async def test_nothing_is_read_or_written_before_the_records_are_read() -> None:
    bank = MemoryBank("notes", {}, BufferedDatabase(AsyncMemoryDatabase()))
    for use in (bank.all, bank.count, lambda: bank.get("x"), lambda: bank.add({"name": "Ann"})):
        with pytest.raises(RuntimeError, match=r"await bank\.refresh\(\)"):
            use()


async def test_a_refused_change_and_those_after_it_are_undone() -> None:
    db = Refusing()
    bank = await _bank(db)
    ann = bank.add({"name": "Ann"})
    await bank.flush()

    db.refused = ("Bad",)
    bank.add({"name": "Bob"})
    bank.update(ann, {"name": "Bad"})
    bank.add({"name": "Cy"})
    with pytest.raises(ConnectionError):
        await bank.flush()

    assert sorted(_names(bank)) == await _stored(db)
    db.refused = ()
    await bank.flush()
    assert "Bad" not in await _stored(db)


async def test_a_bank_that_cannot_be_flushed_undoes_the_banks_after_it() -> None:
    dbs = [AsyncMemoryDatabase(), Refusing(), AsyncMemoryDatabase()]
    dbs[1].refused = ("Ann",)
    banks = [await _bank(db) for db in dbs]
    for bank in banks:
        bank.add({"name": "Ann"})

    with pytest.raises(ConnectionError):
        await flush_banks(banks)

    assert [_names(bank) for bank in banks] == [["Ann"], [], []]
    assert [await _stored(db) for db in dbs] == [["Ann"], [], []]


async def test_a_cancelled_flush_keeps_nothing_unstored() -> None:
    class Slow(AsyncMemoryDatabase):
        async def create(self, record: Record) -> str:
            await asyncio.sleep(3600)
            return ""

    bank = await _bank(Slow())
    bank.add({"name": "Ann"})
    flush = asyncio.ensure_future(bank.flush())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    flush.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flush

    assert _names(bank) == []


async def test_a_record_another_writer_removed_is_not_stored_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    db = AsyncMemoryDatabase()
    bank = await _bank(db)
    ann = bank.add({"name": "Ann"})
    await bank.flush()
    await db.clear()

    bank.update(ann, {"name": "Amy"})
    with caplog.at_level(logging.WARNING):
        await bank.flush()

    assert _names(bank) == await _stored(db) == []
    assert "removed by another writer" in caplog.text


async def test_a_refresh_stores_first_and_then_shows_other_writers_records() -> None:
    db = AsyncMemoryDatabase()
    mine = await _bank(db, owner="a", scope="shared")
    theirs = await _bank(db, owner="b", scope="shared")
    mine.add({"name": "Ann"})
    theirs.add({"name": "Bob"})
    await theirs.flush()

    await mine.refresh()

    assert sorted(_names(mine)) == await _stored(db) == ["Ann", "Bob"]


async def test_restored_records_keep_clear_of_other_owners_ids() -> None:
    db = AsyncMemoryDatabase()
    theirs = await _bank(db, owner="a")
    theirs.add({"name": "Ann"})
    await theirs.flush()
    records = [{**record.to_dict(), "data": {"name": "Amy"}} for record in theirs.all()]
    mine = await _bank(db, owner="b")

    await mine.restore(records)
    await mine.flush()

    assert (_names(mine), _names(await _bank(db, owner="a"))) == (["Amy"], ["Ann"])


async def test_it_cannot_say_what_it_does_not_read() -> None:
    with pytest.raises(RuntimeError, match="AsyncMemoryBank"):
        (await _bank(AsyncMemoryDatabase(), owner="a")).count_without_owner()


async def test_closing_with_changes_not_flushed_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bank = await _bank(AsyncMemoryDatabase())
    bank.add({"name": "Ann"})
    with caplog.at_level(logging.WARNING):
        bank.close()
    assert "never flushed" in caplog.text


async def test_a_bank_that_stores_as_it_is_called_needs_neither() -> None:
    artifact = ArtifactBank.from_config({"name": "a", "sections": {"notes": {"schema": {}}}})
    bank = artifact.section("notes")
    bank.add({"name": "Ann"})
    await bank.refresh()
    await artifact.flush()
    assert bank.count() == 1
    await artifact.section("missing").flush()


async def test_a_database_that_could_not_be_connected_is_tried_again() -> None:
    class Down(AsyncMemoryDatabase):
        down = True

        async def connect(self) -> None:
            if self.down:
                raise ConnectionError("unreachable")

    connections = BankConnections()
    with pytest.raises(ConnectionError):
        await connections.get("notes", Down)
    Down.down = False
    first = await connections.get("notes", Down)
    assert await connections.get("notes", Down) is first


async def test_a_database_is_made_off_the_event_loop() -> None:
    """A backend may read a file for its settings, as PostgreSQL's does ``.env``."""
    made_on: list[int] = []

    def create() -> AsyncDatabase:
        made_on.append(threading.get_ident())
        return AsyncMemoryDatabase()

    await BankConnections().get("notes", create)
    assert made_on != [threading.get_ident()]


def test_another_event_loops_connections_close_as_that_loop_ends(tmp_path: Path) -> None:
    connections = BankConnections()

    def create() -> AsyncSQLiteDatabase:
        return AsyncSQLiteDatabase({"path": str(tmp_path / "notes.db"), "table": "notes"})

    with asyncio.Runner() as other:
        db = other.run(connections.get("notes", create))
        asyncio.run(connections.close())
        assert db.db is not None, "closed from a loop that does not own it"

    assert db.db is None


def test_connections_of_a_loop_closed_without_shutting_down_are_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    connections = BankConnections()
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(connections.get("notes", AsyncMemoryDatabase))
    finally:
        loop.close()

    with caplog.at_level(logging.WARNING):
        asyncio.run(connections.get("other", AsyncMemoryDatabase))

    assert "['notes'] were not closed" in caplog.text


def test_a_loop_closed_without_shutting_down_is_not_kept_waiting() -> None:
    connections = BankConnections()
    with asyncio.Runner() as runner:
        runner.run(connections.get("notes", AsyncMemoryDatabase))
        closed = asyncio.new_event_loop()
        try:
            closed.run_until_complete(connections.get("notes", AsyncMemoryDatabase))
        finally:
            closed.close()
        # Already open on this loop, so nothing new waits on it.
        runner.run(connections.get("notes", AsyncMemoryDatabase))

        assert closed not in loop_shutdown._waiting
