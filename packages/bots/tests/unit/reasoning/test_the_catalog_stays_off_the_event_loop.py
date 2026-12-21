"""A wizard's artifact catalog on a persistent backend never blocks the event loop.

The catalog is saved to when a stage is left, before a restart, by the catalog
tools, and after a bank tool changes a record; each is a database call, made
only once what it saves has been stored in the artifact's own sections.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from dataknobs_common.testing import assert_no_blocking, requires_real_postgres
from dataknobs_data.backends.postgres import SyncPostgresDatabase
from dataknobs_data.backends.sqlite import SyncSQLiteDatabase
from dataknobs_llm.testing import text_response, tool_call_response
from dataknobs_llm.tools.context import ToolExecutionContext

from dataknobs_bots import BotContext
from dataknobs_bots.memory import ArtifactBankCatalog
from dataknobs_bots.reasoning.wizard import WizardReasoning
from dataknobs_bots.reasoning.wizard_loader import WizardConfigLoader
from dataknobs_bots.reasoning.wizard_types import WizardState
from dataknobs_bots.testing import BotTestHarness
from dataknobs_bots.tools.bank_tools import AddBankRecordTool
from dataknobs_bots.tools.catalog_tools import (
    ListCatalogTool,
    LoadFromCatalogTool,
    SaveToCatalogTool,
)

NAME = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}

LISTING = (
    "{{ bank('notes').count() }}:{% for r in bank('notes').all() %} {{ r.data.name }}{% endfor %}"
)

TOOL_STAGE = {
    "collection_mode": None,
    "reasoning": "react",
    "response_template": None,
    "schema": {},
}


def _settings(tmp_path: Path) -> dict[str, Any]:
    notes = {
        "schema": NAME,
        "backend": "sqlite",
        "backend_config": {"path": str(tmp_path / "notes.db")},
    }
    catalog = {"backend": "sqlite", "backend_config": {"path": str(tmp_path / "catalog.db")}}
    return {
        "artifact": {"name": "list", "fields": {}, "sections": {"notes": notes}, "catalog": catalog}
    }


def _catalogued(tmp_path: Path) -> list[str] | None:
    """The names in the catalog's entry for the artifact, if it has one."""
    db = SyncSQLiteDatabase({"path": str(tmp_path / "catalog.db")})
    db.connect()
    try:
        record = db.read("list")
    finally:
        db.close()
    if record is None:
        return None
    return sorted(note["name"] for note in record.data["compiled"]["notes"])


def _break_writes(tmp_path: Path) -> None:
    """Have the notes database refuse every new record from here on."""
    db = SyncSQLiteDatabase({"path": str(tmp_path / "notes.db"), "table": "notes"})
    db.connect()
    assert db.conn is not None
    db.conn.execute(
        "CREATE TRIGGER refuse BEFORE INSERT ON notes BEGIN SELECT RAISE(ABORT, 'refused'); END"
    )
    db.conn.commit()
    db.close()


def _context() -> BotContext:
    return BotContext(conversation_id="a", client_id="test")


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


def _add_name(data: dict[str, Any], context: Any) -> dict[str, Any]:
    context.banks["notes"].add({"name": data["name"]})
    return data


# -- Nothing blocks ---------------------------------------------------------


async def test_leaving_a_stage_saves_to_the_catalog_without_blocking(tmp_path: Path) -> None:
    async with await _bot(_wizard(_settings(tmp_path)), "Ann") as harness:
        with assert_no_blocking():
            await harness.bot.chat("Ann", _context())
            await harness.bot.chat("done", _context())

    assert _catalogued(tmp_path) == ["Ann"]


def _advancing(tmp_path: Path) -> WizardReasoning:
    config = {
        "name": "note",
        "version": "1.0",
        "settings": _settings(tmp_path),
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


async def test_advance_saves_to_the_catalog_without_blocking(tmp_path: Path) -> None:
    wizard = _advancing(tmp_path)
    state = WizardState(current_stage="ask")
    with assert_no_blocking():
        await wizard.advance({"name": "Ann"}, state)
        await wizard.close()

    assert state.current_stage == "end"
    assert _catalogued(tmp_path) == ["Ann"]


def test_the_catalog_connection_closes_as_its_event_loop_ends(tmp_path: Path) -> None:
    wizard = _advancing(tmp_path)
    opened: list[Any] = []

    async def advance(name: str) -> None:
        await wizard.advance({"name": name}, WizardState(current_stage="ask"))
        databases = wizard._catalog_connections._by_loop[asyncio.get_running_loop()]
        opened.extend(databases.open.values())

    for name in ("Ann", "Bob"):
        asyncio.run(advance(name))
    asyncio.run(wizard.close())

    # Each state is its own conversation, saved under the artifact's one name
    assert _catalogued(tmp_path) == ["Bob"]
    assert len(opened) == 2
    assert [db.db for db in opened] == [None, None], "a connection outlived its event loop"


async def test_a_restart_saves_to_the_catalog_without_blocking(tmp_path: Path) -> None:
    async with await _bot(_wizard(_settings(tmp_path)), "Ann") as harness:
        await harness.bot.chat("Ann", _context())
        with assert_no_blocking():
            await harness.bot.chat("restart", _context())

    assert _catalogued(tmp_path) == ["Ann"]


async def test_the_catalog_tools_do_not_block(tmp_path: Path) -> None:
    results: list[dict[str, Any]] = []

    def watched(tool_class: type[Any]) -> Any:
        class Watched(tool_class):  # type: ignore[misc, valid-type]
            async def execute_with_context(
                self, context: ToolExecutionContext, **kwargs: Any
            ) -> dict[str, Any]:
                with assert_no_blocking():
                    result: dict[str, Any] = await super().execute_with_context(context, **kwargs)
                results.append(result)
                return result

        return Watched()

    stage = {
        **TOOL_STAGE,
        "tools": ["add_bank_record", "save_to_catalog", "list_catalog", "load_from_catalog"],
        "max_iterations": 8,
    }
    async with await _bot(
        _wizard(_settings(tmp_path), **stage),
        main_responses=[
            tool_call_response("add_bank_record", {"bank_name": "notes", "data": {"name": "Ann"}}),
            tool_call_response("save_to_catalog", {}),
            tool_call_response("list_catalog", {}),
            tool_call_response("load_from_catalog", {"name": "list"}),
            text_response("saved"),
        ],
        tools=[
            watched(AddBankRecordTool),
            watched(SaveToCatalogTool),
            watched(ListCatalogTool),
            watched(LoadFromCatalogTool),
        ],
    ) as harness:
        await harness.bot.chat("save Ann", _context())

    assert [result["success"] for result in results] == [True] * 4, results
    assert [entry["name"] for entry in results[2]["entries"]] == ["list"]
    assert _catalogued(tmp_path) == ["Ann"]


# -- What is saved, and when ------------------------------------------------


async def test_a_bank_tool_saves_the_artifact_once_per_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved: list[list[str]] = []
    real_save = ArtifactBankCatalog.save

    def counted(self: ArtifactBankCatalog, artifact: Any) -> Any:
        saved.append(sorted(r.data["name"] for r in artifact.sections["notes"].all()))
        return real_save(self, artifact)

    monkeypatch.setattr(ArtifactBankCatalog, "save", counted)
    stage = {**TOOL_STAGE, "tools": ["add_bank_record"]}
    async with await _bot(
        _wizard(_settings(tmp_path), **stage),
        main_responses=[
            tool_call_response("add_bank_record", {"bank_name": "notes", "data": {"name": "Ann"}}),
            text_response("added"),
            text_response("ok"),
        ],
        tools=[AddBankRecordTool()],
    ) as harness:
        await harness.bot.chat("add Ann", _context())
        # Records added outside a bank tool are saved by what saves them,
        # not by the bank tool that last touched the bank.
        notes = _strategy(harness).banks["notes"]
        notes.add({"name": "Bob"})
        notes.add({"name": "Cy"})

    assert saved == [["Ann"]]


async def test_the_catalog_does_not_keep_a_record_the_database_refused(tmp_path: Path) -> None:
    stage = {**TOOL_STAGE, "tools": ["add_bank_record"]}
    async with await _bot(
        _wizard(_settings(tmp_path), **stage),
        main_responses=[
            tool_call_response("add_bank_record", {"bank_name": "notes", "data": {"name": "Ann"}}),
            text_response("added"),
            tool_call_response("add_bank_record", {"bank_name": "notes", "data": {"name": "Bob"}}),
            text_response("added"),
        ],
        tools=[AddBankRecordTool()],
    ) as harness:
        await harness.bot.chat("add Ann", _context())
        assert _catalogued(tmp_path) == ["Ann"]
        _break_writes(tmp_path)
        await harness.bot.chat("add Bob", _context())

    assert await asyncio.to_thread(_catalogued, tmp_path) == ["Ann"]


# -- On a database server ---------------------------------------------------


@pytest.fixture
def postgres(make_postgres_test_db: Any) -> Iterator[dict[str, Any]]:
    yield from make_postgres_test_db("test_catalog_")


@requires_real_postgres
async def test_a_catalog_on_postgres(tmp_path: Path, postgres: dict[str, Any]) -> None:
    settings = _settings(tmp_path)
    settings["artifact"]["catalog"] = {"backend": "postgres", "backend_config": postgres}
    async with await _bot(_wizard(settings), "Ann") as harness:
        # asyncpg looks for certificate files, on the loop, as it connects
        await harness.bot.chat("Ann", _context())
        with assert_no_blocking():
            await harness.bot.chat("done", _context())

    db = SyncPostgresDatabase(postgres)
    db.connect()
    try:
        record = db.read("list")
    finally:
        db.close()
    assert record is not None
    assert [note["name"] for note in record.data["compiled"]["notes"]] == ["Ann"]
