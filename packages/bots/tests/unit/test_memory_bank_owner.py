"""A memory bank that knows whose records it adds, sync and async."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import pytest
from dataknobs_common.exceptions import ConfigurationError
from dataknobs_data.backends.memory import AsyncMemoryDatabase, SyncMemoryDatabase
from dataknobs_data.backends.sqlite import SyncSQLiteDatabase

from dataknobs_bots.memory import AsyncMemoryBank, MemoryBank
from dataknobs_bots.memory.bank import open_bank


async def _done(value: Any) -> Any:
    """What a sync method returned, or what an async one resolves to."""
    return await value if inspect.isawaitable(value) else value


class _Banks:
    """Banks of one flavour over one database."""

    def __init__(self, flavour: str) -> None:
        self.cls: Any = MemoryBank if flavour == "sync" else AsyncMemoryBank
        self.db: Any = SyncMemoryDatabase() if flavour == "sync" else AsyncMemoryDatabase()

    def open(self, owner: str | None, scope: str = "private", **config: Any) -> Any:
        return self.cls(
            "notes", {"required": ["name"]}, self.db, owner=owner, scope=scope, **config
        )


@pytest.fixture(params=["sync", "async"])
def banks(request: pytest.FixtureRequest) -> _Banks:
    return _Banks(request.param)


async def _names(bank: Any) -> list[str]:
    return [record.data["name"] for record in await _done(bank.all())]


async def test_a_private_bank_reaches_only_its_owners_records(banks: _Banks) -> None:
    ann, bob = banks.open("ann"), banks.open("bob")
    record_id = await _done(ann.add({"name": "Soup"}))

    assert await _names(bob) == []
    assert await _done(bob.count()) == 0
    assert await _done(bob.find(name="Soup")) == []
    assert await _done(bob.get(record_id)) is None
    assert await _done(bob.update(record_id, {"name": "Stew"})) is False
    assert await _done(bob.remove(record_id)) is False
    await _done(bob.clear())
    assert await _done(bob.undo_to_checkpoint(None)) == 0

    record = await _done(ann.get(record_id))
    assert (record.data["name"], record.owner) == ("Soup", "ann")


async def test_limits_and_duplicates_are_the_owners(banks: _Banks) -> None:
    ann, bob = (banks.open(o, max_records=1, duplicate_strategy="reject") for o in ("ann", "bob"))

    theirs = await _done(ann.add({"name": "Soup"}))
    own = await _done(bob.add({"name": "Soup"}))

    assert theirs != own
    with pytest.raises(ValueError, match="full"):
        await _done(bob.add({"name": "Stew"}))


async def test_a_shared_bank_changes_any_record_and_keeps_whose_it_is(banks: _Banks) -> None:
    ann, bob = banks.open("ann", "shared"), banks.open("bob", "shared")
    record_id = await _done(ann.add({"name": "Soup"}))
    await _done(bob.add({"name": "Bread"}))

    assert await _names(bob) == ["Soup", "Bread"]
    assert await _done(bob.update(record_id, {"name": "Stew"}))
    assert (await _done(bob.get(record_id))).owner == "ann"

    await _done(bob.clear())
    assert await _names(bob) == ["Stew"]
    assert await _done(bob.remove(record_id))
    assert await _names(ann) == []


async def test_a_bank_without_an_owner_reaches_every_record(banks: _Banks) -> None:
    everyone = banks.open(None)
    await _done(banks.open("ann").add({"name": "Soup"}))
    await _done(everyone.add({"name": "Bread"}))

    assert await _names(everyone) == ["Soup", "Bread"]
    assert await _done(everyone.count_without_owner()) == 0
    await _done(everyone.clear())
    assert await _names(everyone) == []


async def test_records_nobody_owns_are_counted_where_they_are_hidden(banks: _Banks) -> None:
    await _done(banks.open(None).add({"name": "Old"}))
    await _done(banks.open("bob").add({"name": "Bread"}))

    assert await _done(banks.open("ann").count_without_owner()) == 1
    assert await _done(banks.open("ann", "shared").count_without_owner()) == 0


async def test_a_restored_bank_adds_its_records_once(banks: _Banks) -> None:
    source = _Banks("sync").open(None)
    source.add({"name": "Soup"})
    stored = source.to_dict()

    async def restore(owner: str) -> Any:
        return await _done(
            banks.cls.from_dict(stored, banks.db, storage_mode="external", owner=owner)
        )

    first = await restore("ann")
    assert "records" not in await _done(first.to_dict())
    assert await _names(await restore("ann")) == ["Soup"]
    assert await _names(await restore("bob")) == ["Soup"]
    assert await _done(banks.open(None).count()) == 2


async def test_an_owned_record_keeps_its_owner_in_its_stored_form(banks: _Banks) -> None:
    bank = banks.open("ann")
    await _done(bank.add({"name": "Soup"}))

    stored = (await _done(bank.to_dict()))["records"][0]

    assert stored["owner"] == "ann"


def test_an_unknown_scope_is_refused(banks: _Banks) -> None:
    with pytest.raises(ConfigurationError, match=r"'global'.*private, shared"):
        banks.open("ann", "global")


def test_a_bank_that_cannot_be_opened_leaves_no_database_open(tmp_path: Path) -> None:
    db = SyncSQLiteDatabase({"path": str(tmp_path / "notes.db")})
    db.connect()

    with pytest.raises(ConfigurationError, match="scope"):
        open_bank("notes", {"scope": "everyone"}, lambda name, config: (db, "external"))

    assert db.conn is None


class _SyncReads(SyncMemoryDatabase):
    """An in-memory database that says how many records it has returned."""

    returned = 0

    def search(self, query: Any) -> list[Any]:
        found = super().search(query)
        self.returned += len(found)
        return found


class _AsyncReads(AsyncMemoryDatabase):
    """The async twin of ``_SyncReads``."""

    returned = 0

    async def search(self, query: Any) -> list[Any]:
        found = await super().search(query)
        self.returned += len(found)
        return found


@pytest.mark.parametrize(
    ("call", "records_read"),
    [
        (lambda b: b.count(), 1),
        (lambda b: b.all(), 1),
        (lambda b: b.find(name="Soup"), 1),
        (lambda b: b.add({"name": "Stew"}), 0),
        (lambda b: b.undo_to_checkpoint("1"), 1),
        (lambda b: b.clear(), 1),
        (lambda b: b.count_without_owner(), 0),
    ],
    ids=["count", "all", "find", "add", "undo", "clear", "count-without-owner"],
)
async def test_a_private_bank_reads_no_one_elses_records(
    banks: _Banks, call: Any, records_read: int
) -> None:
    banks.db = _SyncReads() if banks.cls is MemoryBank else _AsyncReads()
    for owner in ("ann", "bob", "cat"):
        await _done(banks.open(owner).add({"name": "Soup"}))
    ann = banks.open("ann")

    banks.db.returned = 0
    await _done(call(ann))

    assert banks.db.returned == records_read


async def test_clearing_and_undoing_a_shared_bank_read_only_the_owners(banks: _Banks) -> None:
    banks.db = _SyncReads() if banks.cls is MemoryBank else _AsyncReads()
    for owner in ("ann", "bob", "cat"):
        await _done(banks.open(owner).add({"name": "Soup"}))
    ann = banks.open("ann", "shared")

    for call in (ann.undo_to_checkpoint(None, kept=[]), ann.clear()):
        await _done(call)
    assert banks.db.returned == 1


async def test_a_field_named_metadata_does_not_hide_a_record(banks: _Banks) -> None:
    """Whose a record is, is in its own metadata, not in a field of that name."""
    ann, bob = banks.open("ann"), banks.open("bob")
    await _done(ann.add({"name": "Soup", "metadata": {"owner": "bob"}}))

    assert await _names(ann) == ["Soup"]
    assert await _names(bob) == []


def test_an_unknown_duplicate_strategy_is_refused(banks: _Banks) -> None:
    """It used to add every duplicate, as ``allow`` does."""
    with pytest.raises(ConfigurationError, match=r"'update'.*allow, reject, merge"):
        banks.open(None, duplicate_strategy="update")


@pytest.mark.parametrize(
    "config",
    [{"duplicate_strategy": "update"}, {"duplicate_detection": {"strategy": "update"}}],
    ids=["flat", "nested"],
)
def test_a_configured_bank_with_an_unknown_duplicate_strategy_is_refused(
    config: dict[str, Any],
) -> None:
    with pytest.raises(ConfigurationError, match="'update'"):
        open_bank("notes", config)


@pytest.mark.parametrize("value", ["reject", ["reject"]], ids=["string", "list"])
def test_a_duplicate_detection_that_is_not_a_mapping_is_refused(value: Any) -> None:
    with pytest.raises(ConfigurationError, match=r"'notes'.*duplicate_detection.*'strategy'"):
        open_bank("notes", {"duplicate_detection": value})


@pytest.mark.parametrize(
    "config",
    [{}, {"duplicate_strategy": None}, {"duplicate_detection": None}]
    + [{"duplicate_detection": {"strategy": None}}],
)
def test_a_strategy_left_empty_allows_duplicates(config: dict[str, Any]) -> None:
    bank = open_bank("notes", config)
    assert bank.add({"name": "Soup"}) != bank.add({"name": "Soup"})


async def test_a_bank_stored_with_an_unknown_strategy_is_still_restored(
    banks: _Banks, caplog: pytest.LogCaptureFixture
) -> None:
    """A conversation saved before the strategy was checked has to open again."""
    stored = {"name": "notes", "duplicate_strategy": "update"}

    bank = await _done(banks.cls.from_dict(stored, banks.db))

    assert await _done(bank.add({"name": "Soup"})) != await _done(bank.add({"name": "Soup"}))
    assert (await _done(bank.to_dict()))["duplicate_strategy"] == "allow"
    assert "unknown duplicate_strategy 'update'" in caplog.text
