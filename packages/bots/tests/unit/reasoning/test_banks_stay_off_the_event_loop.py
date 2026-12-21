"""A wizard's memory bank on a persistent backend never blocks the event loop.

A turn works on the records in memory, read when it opens and saved as it goes,
so templates, conditions and transforms read and write a bank with no ``await``
and no database call.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from dataknobs_common.testing import assert_no_blocking, requires_real_postgres
from dataknobs_data import Record
from dataknobs_data.backends.memory import AsyncMemoryDatabase, SyncMemoryDatabase
from dataknobs_data.backends.sqlite import SyncSQLiteDatabase
from dataknobs_data.backends.sqlite_async import AsyncSQLiteDatabase
from dataknobs_llm.testing import text_response, tool_call_response
from dataknobs_llm.tools.context import ToolExecutionContext

from dataknobs_bots import BotContext
from dataknobs_bots.memory import ArtifactBank, ArtifactBankCatalog, BufferedDatabase, MemoryBank
from dataknobs_bots.memory.bank import AsyncMemoryBank
from dataknobs_bots.reasoning.wizard import WizardReasoning
from dataknobs_bots.reasoning.wizard_loader import WizardConfigLoader
from dataknobs_bots.reasoning.wizard_types import WizardState
from dataknobs_bots.testing import BotTestHarness
from dataknobs_bots.tools.bank_tools import AddBankRecordTool
from dataknobs_bots.tools.catalog_tools import LoadFromCatalogTool

NAME = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}

KINDS = pytest.mark.parametrize("kind", ["banks", "artifact"])

LISTING = (
    "{{ bank('notes').count() }}:{% for r in bank('notes').all() %} {{ r.data.name }}{% endfor %}"
)


def _settings(tmp_path: Path, kind: str = "banks", **config: Any) -> dict[str, Any]:
    notes = {
        "schema": NAME,
        "backend": "sqlite",
        "backend_config": {"path": str(tmp_path / "notes.db")},
        **config,
    }
    if kind == "banks":
        return {"banks": {"notes": notes}}
    return {"artifact": {"name": "list", "fields": {}, "sections": {"notes": notes}}}


def _stored(tmp_path: Path) -> list[str]:
    db = SyncSQLiteDatabase({"path": str(tmp_path / "notes.db"), "table": "notes"})
    db.connect()
    try:
        return sorted(record.get_value("name") for record in db.all())
    finally:
        db.close()


def _break_writes(tmp_path: Path) -> None:
    """Have the database refuse every new record from here on."""
    db = SyncSQLiteDatabase({"path": str(tmp_path / "notes.db"), "table": "notes"})
    db.connect()
    assert db.conn is not None
    db.conn.execute(
        "CREATE TRIGGER refuse BEFORE INSERT ON notes BEGIN SELECT RAISE(ABORT, 'refused'); END"
    )
    db.conn.commit()
    db.close()


def _context(conversation_id: str = "a") -> BotContext:
    return BotContext(conversation_id=conversation_id, client_id="test")


def _wizard(settings: dict[str, Any], **gather: Any) -> dict[str, Any]:
    return {
        "name": "collect",
        "version": "1.0",
        "settings": settings,
        "stages": [
            {
                "name": "gather",
                "is_start": True,
                "prompt": "Names?",
                "schema": NAME,
                "collection_mode": "collection",
                "collection_config": {"bank_name": "notes", "done_keywords": ["done"]},
                "response_template": LISTING,
                "transitions": [
                    {
                        "target": "done",
                        "condition": "data.get('_collection_done') and bank('notes').count() > 0",
                    }
                ],
                **gather,
            },
            {"name": "done", "is_end": True, "prompt": "Done", "response_template": LISTING},
        ],
    }


async def _bot(config: dict[str, Any], *names: str, **kwargs: Any) -> BotTestHarness:
    return await BotTestHarness.create(
        wizard_config=config,
        main_responses=kwargs.pop("main_responses", ["ok"] * 8),
        extraction_results=[[{"name": name}] for name in names],
        **kwargs,
    )


def _strategy(harness: BotTestHarness) -> WizardReasoning:
    strategy = harness.bot.reasoning_strategy
    assert isinstance(strategy, WizardReasoning)
    return strategy


# -- Nothing blocks ---------------------------------------------------------


@KINDS
async def test_a_turn_does_not_block(tmp_path: Path, kind: str) -> None:
    async with await _bot(_wizard(_settings(tmp_path, kind)), "Ann", "Bob") as harness:
        with assert_no_blocking():
            first = await harness.bot.chat("Ann", _context())
            second = await harness.bot.chat("Bob", _context())
            last = await harness.bot.chat("done", _context())

    assert (first, second, last) == ("1: Ann", "2: Ann Bob", "2: Ann Bob")
    assert _stored(tmp_path) == ["Ann", "Bob"]


@KINDS
async def test_an_undo_and_a_restart_do_not_block(tmp_path: Path, kind: str) -> None:
    async with await _bot(_wizard(_settings(tmp_path, kind)), "Ann", "Bob", "Cy") as harness:
        await harness.bot.chat("Ann", _context())
        await harness.bot.chat("Bob", _context())
        with assert_no_blocking():
            await harness.bot.undo_last_turn(_context())
        assert _stored(tmp_path) == ["Ann"]

        with assert_no_blocking():
            await harness.bot.chat("restart", _context())
        assert _stored(tmp_path) == []


async def test_a_seed_is_read_off_the_event_loop(tmp_path: Path) -> None:
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"notes": [{"name": "Seeded"}]}))
    settings = _settings(tmp_path, "artifact")
    settings["artifact"]["seed"] = {"source": str(seed)}
    async with await _bot(_wizard(settings), "Ann") as harness:
        with assert_no_blocking():
            reply = await harness.bot.chat("Ann", _context())

    assert reply == "2: Seeded Ann"


def _add_name(data: dict[str, Any], context: Any) -> dict[str, Any]:
    context.banks["notes"].add({"name": data["name"]})
    return data


def _noting(settings: dict[str, Any]) -> WizardReasoning:
    """A wizard whose transform adds to the bank, for ``advance()``."""
    config = {
        "name": "note",
        "version": "1.0",
        "settings": settings,
        "stages": [
            {
                "name": "ask",
                "is_start": True,
                "prompt": "Name?",
                "transitions": [
                    {"target": "end", "condition": "data.get('name')", "transform": "add_name"}
                ],
            },
            {"name": "end", "prompt": "bye"},
        ],
    }
    fsm = WizardConfigLoader().load_from_dict(config, {"add_name": _add_name})
    return WizardReasoning(wizard_fsm=fsm)


@KINDS
async def test_advance_does_not_block(tmp_path: Path, kind: str) -> None:
    wizard = _noting(_settings(tmp_path, kind))
    state = WizardState(current_stage="ask")
    with assert_no_blocking():
        await wizard.advance({"name": "Ann"}, state)
    assert state.current_stage == "end"
    assert _stored(tmp_path) == ["Ann"]

    with assert_no_blocking():
        await wizard.discard_state(state)
        await wizard.close()
    assert _stored(tmp_path) == []


async def test_a_tools_record_is_stored_when_it_reports_success(tmp_path: Path) -> None:
    stored_after_call: list[list[str]] = []

    class AddAndLook(AddBankRecordTool):
        async def execute_with_context(
            self, context: ToolExecutionContext, **kwargs: Any
        ) -> dict[str, Any]:
            with assert_no_blocking():
                result = await super().execute_with_context(context, **kwargs)
            stored_after_call.append(await asyncio.to_thread(_stored, tmp_path))
            return result

    stage = {
        "collection_mode": None,
        "reasoning": "react",
        "tools": ["add_bank_record"],
        "response_template": None,
        "schema": {},
    }
    calls = {"bank_name": "notes", "data": {"name": "Ann"}}
    async with await _bot(
        _wizard(_settings(tmp_path), **stage),
        main_responses=[tool_call_response("add_bank_record", calls), text_response("added")],
        tools=[AddAndLook()],
    ) as harness:
        await harness.bot.chat("add Ann", _context())

    assert stored_after_call == [["Ann"]]


# -- What reaches the database ----------------------------------------------


async def test_a_turn_reads_a_bank_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    for name in ("connect", "search", "count", "read", "create", "update", "delete", "close"):
        real = getattr(AsyncSQLiteDatabase, name)

        def spy(self: Any, *args: Any, _name: str = name, _real: Any = real, **kw: Any) -> Any:
            calls.append(_name)
            return _real(self, *args, **kw)

        monkeypatch.setattr(AsyncSQLiteDatabase, name, spy)

    async with await _bot(_wizard(_settings(tmp_path)), "Ann", "Bob") as harness:
        await harness.bot.chat("Ann", _context())
        calls.clear()
        await harness.bot.chat("Bob", _context())
        assert calls == ["search", "create"]


async def test_a_record_the_database_refuses_is_not_kept(tmp_path: Path) -> None:
    async with await _bot(_wizard(_settings(tmp_path)), "Ann", "Bob") as harness:
        await harness.bot.chat("Ann", _context())
        _break_writes(tmp_path)
        with pytest.raises(Exception, match="rejected"):
            await harness.bot.chat("Bob", _context())

        bank = _strategy(harness)._conv_state["a"].banks["notes"]
        assert [record.data["name"] for record in bank.all()] == ["Ann"]
    assert _stored(tmp_path) == ["Ann"]


async def test_a_transforms_record_the_database_refuses_fails_the_step(tmp_path: Path) -> None:
    wizard = _noting(_settings(tmp_path))
    await wizard.advance({"name": "Ann"}, WizardState(current_stage="ask"))
    _break_writes(tmp_path)
    state = WizardState(current_stage="ask")
    with pytest.raises(Exception, match="rejected"):
        await wizard.advance({"name": "Bob"}, state)
    await wizard.close()

    assert state.current_stage == "ask"
    assert _stored(tmp_path) == ["Ann"]


async def test_what_a_turn_end_hook_adds_is_stored(tmp_path: Path) -> None:
    async with await _bot(_wizard(_settings(tmp_path)), "Ann") as harness:
        strategy = _strategy(harness)
        strategy.add_turn_end_hook(lambda event: strategy.banks["notes"].add({"name": "Hook"}))
        await harness.bot.chat("Ann", _context())

        assert _stored(tmp_path) == ["Ann", "Hook"]


async def test_what_a_catalog_loads_is_stored() -> None:
    db = AsyncMemoryDatabase()
    notes = MemoryBank("notes", {}, BufferedDatabase(db), storage_mode="external")
    await notes.refresh()
    artifact = ArtifactBank("list", {}, {"notes": notes})
    catalog = ArtifactBankCatalog(SyncMemoryDatabase())
    notes.add({"name": "Ann"})
    catalog.save(artifact)
    notes.clear()
    await notes.flush()

    tool = LoadFromCatalogTool(catalog=catalog, artifact=artifact)
    result = await tool.execute_with_context(ToolExecutionContext(), name="list")

    assert result["success"], result
    assert [record.get_value("name") for record in await db.all()] == ["Ann"]


async def test_what_is_added_between_turns_is_stored_by_the_next(tmp_path: Path) -> None:
    async with await _bot(_wizard(_settings(tmp_path)), "Ann", "Cy") as harness:
        await harness.bot.chat("Ann", _context())
        _strategy(harness)._conv_state["a"].banks["notes"].add({"name": "Bob"})

        assert await harness.bot.chat("Cy", _context()) == "3: Ann Bob Cy"


async def test_conversations_opening_together_seed_a_shared_section_once(tmp_path: Path) -> None:
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"notes": [{"name": "Seeded"}]}))
    settings = _settings(tmp_path, "artifact", scope="shared")
    settings["artifact"]["seed"] = {"source": str(seed)}
    names = [f"N{i}" for i in range(8)]
    async with await _bot(_wizard(settings), *names) as harness:
        await asyncio.gather(*(harness.bot.chat("a name", _context(name)) for name in names))

    assert _stored(tmp_path) == [*names, "Seeded"]


async def test_an_abandoned_stream_stores_what_was_added(tmp_path: Path) -> None:
    stage = {"collection_mode": None, "response_template": None, "schema": {}}
    async with await _bot(_wizard(_settings(tmp_path), **stage)) as harness:
        strategy = _strategy(harness)
        manager = await harness.bot._get_or_create_conversation(_context())
        await manager.add_message(role="user", content="hello")
        handle = await strategy.begin_turn(manager, harness.bot.llm)
        await strategy.process_input(handle)
        # Not through the bot, which may leave closing this to the garbage collector
        stream = strategy.stream_finalize_turn(handle)
        await anext(stream)
        strategy.banks["notes"].add({"name": "Ann"})
        await stream.aclose()

        assert _stored(tmp_path) == ["Ann"]


@KINDS
async def test_undoing_a_turn_that_could_not_open_its_banks_loses_no_records(
    tmp_path: Path, kind: str
) -> None:
    """The records of a bank made persistent are moved by the first turn to open it."""
    in_metadata = _settings(tmp_path, kind)
    banks = in_metadata.get("banks") or in_metadata["artifact"]["sections"]
    del banks["notes"]["backend"], banks["notes"]["backend_config"]

    async def bot(settings: dict[str, Any], name: str) -> BotTestHarness:
        return await BotTestHarness.create(
            bot_config={
                "llm": {"provider": "echo", "model": "test"},
                "conversation_storage": {"backend": "sqlite", "path": str(tmp_path / "c.db")},
                "reasoning": {
                    "strategy": "wizard",
                    "wizard_config": _wizard(settings),
                    "extraction_config": {"provider": "echo", "model": "test"},
                },
            },
            main_responses=["ok"] * 4,
            extraction_results=[[{"name": name}]],
        )

    async with await bot(in_metadata, "Ann") as harness:
        await harness.bot.chat("Ann", _context())

    (tmp_path / "notes.db").mkdir()
    async with await bot(_settings(tmp_path, kind), "Bob") as harness:
        with pytest.raises(Exception, match="open"):
            await harness.bot.chat("Bob", _context())
        (tmp_path / "notes.db").rmdir()
        await harness.bot.undo_last_turn(_context())
        assert await harness.bot.chat("Bob", _context()) == "2: Ann Bob"


async def test_a_shared_bank_is_read_again_before_a_record_is_added(tmp_path: Path) -> None:
    """A name another conversation added during this turn is still a duplicate."""
    settings = _settings(tmp_path, scope="shared", duplicate_strategy="reject")
    async with await _bot(_wizard(settings), "Ann", "Ann") as harness:
        strategy = _strategy(harness)

        async def add_from_elsewhere(event: dict[str, Any]) -> None:
            if event["manager"].conversation_id == "b":
                await harness.bot.chat("Ann", _context("a"))

        strategy.add_turn_start_hook(add_from_elsewhere)
        await harness.bot.chat("Ann", _context("b"))

    assert _stored(tmp_path) == ["Ann"]


async def test_concurrent_conversations_share_a_connection(tmp_path: Path) -> None:
    names = [f"N{i:02d}" for i in range(20)]
    async with await _bot(_wizard(_settings(tmp_path)), *names) as harness:
        replies = await asyncio.gather(
            *(harness.bot.chat("a name", _context(name)) for name in names)
        )

    assert sorted(reply.split()[1] for reply in replies) == names
    assert _stored(tmp_path) == names


def test_a_wizard_serves_one_event_loop_after_another(tmp_path: Path) -> None:
    wizard = _noting(_settings(tmp_path))
    opened: list[Any] = []

    async def advance(name: str) -> None:
        await wizard.advance({"name": name}, WizardState(current_stage="ask"))
        databases = wizard._bank_connections._by_loop[asyncio.get_running_loop()]
        opened.extend(databases.open.values())

    for name in ("Ann", "Bob"):
        asyncio.run(advance(name))
        assert len(wizard._bank_connections._by_loop) == 0
    asyncio.run(wizard.close())

    assert _stored(tmp_path) == ["Ann", "Bob"]
    assert len(opened) == 2
    assert [db.db for db in opened] == [None, None], "a connection outlived its event loop"


def test_closing_a_wizard_closes_its_databases_on_the_loop_that_opened_them(
    tmp_path: Path,
) -> None:
    wizard = _noting(_settings(tmp_path))
    opened: list[Any] = []

    async def advance_and_close() -> None:
        await wizard.advance({"name": "Ann"}, WizardState(current_stage="ask"))
        databases = wizard._bank_connections._by_loop[asyncio.get_running_loop()]
        opened.extend(databases.open.values())
        await wizard.close()
        assert [db.db for db in opened] == [None]

    asyncio.run(advance_and_close())

    assert _stored(tmp_path) == ["Ann"]


# -- A database that cannot be used -----------------------------------------


def test_settings_the_backend_refuses_fail_as_the_wizard_is_built(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings["banks"]["notes"]["backend_config"]["no_such_option"] = 1
    with pytest.raises(Exception, match="no_such_option"):
        _noting(settings)


async def test_a_database_that_cannot_be_opened_fails_the_turn(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("")
    settings = _settings(tmp_path)
    settings["banks"]["notes"]["backend_config"]["path"] = str(tmp_path / "file" / "notes.db")
    async with await _bot(_wizard(settings), "Ann") as harness:
        with pytest.raises(OSError):
            await harness.bot.chat("Ann", _context())


async def test_the_warning_about_records_without_an_owner_survives_a_failed_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    db = SyncSQLiteDatabase({"path": str(tmp_path / "notes.db"), "table": "notes"})
    db.connect()
    db.create(Record({"name": "Old"}))
    db.close()

    async def unreachable(self: AsyncMemoryBank) -> int:
        raise ConnectionError("unreachable")

    async with await _bot(_wizard(_settings(tmp_path)), "Ann", "Ann") as harness:
        with monkeypatch.context() as patch:
            patch.setattr(AsyncMemoryBank, "count_without_owner", unreachable)
            with pytest.raises(ConnectionError):
                await harness.bot.chat("Ann", _context())
        await harness.bot.chat("Ann", _context())

    assert "1 stored record(s) that have no owner" in caplog.text


# -- A server ---------------------------------------------------------------


@pytest.fixture
def postgres(make_postgres_test_db: Any) -> Iterator[dict[str, Any]]:
    yield from make_postgres_test_db("test_bank_")


@requires_real_postgres
async def test_banks_on_postgres(postgres: dict[str, Any]) -> None:
    settings = {
        "banks": {"notes": {"schema": NAME, "backend": "postgres", "backend_config": postgres}}
    }
    async with await _bot(_wizard(settings), "Ann", "Bob", "Cy") as harness:
        # asyncpg looks for certificate files, on the loop, as it connects
        await harness.bot.chat("Ann", _context("a"))
        with assert_no_blocking():
            await harness.bot.chat("Bob", _context("b"))
            reply = await harness.bot.chat("Cy", _context("a"))
            await harness.bot.undo_last_turn(_context("a"))
        assert reply == "2: Ann Cy"
        bank = _strategy(harness)._conv_state["a"].banks["notes"]
        assert [record.data["name"] for record in bank.all()] == ["Ann"]
