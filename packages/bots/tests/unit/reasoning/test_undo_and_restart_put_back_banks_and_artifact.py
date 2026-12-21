"""What an undo or a restart leaves in a wizard's memory banks and artifact.

An undo leaves what there was at the checkpoint, and the next turn goes on from
that. A restart, and an undo to before the wizard began, leave what a new
conversation has, an artifact's seed included.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from dataknobs_data.backends.memory import AsyncMemoryDatabase, SyncMemoryDatabase
from dataknobs_llm.testing import text_response, tool_call_response

from dataknobs_bots import BotContext
from dataknobs_bots.memory.bank import AsyncMemoryBank, MemoryBank
from dataknobs_bots.reasoning.wizard import WizardReasoning
from dataknobs_bots.testing import BotTestHarness
from dataknobs_bots.tools.bank_tools import AddBankRecordTool, FinalizeArtifactTool

CONTEXT = BotContext(conversation_id="a", client_id="test")

BACKENDS = pytest.mark.parametrize("backend", ["memory", "sqlite"])
KINDS = pytest.mark.parametrize("kind", ["banks", "artifact"])
#: How a conversation starts decides which node its first turn is undone to:
#: none, the system prompt (saved before the wizard ran) or the greeting.
STARTS = pytest.mark.parametrize("start", ["empty", "system prompt", "greeting"])


def _notes(tmp_path: Path, backend: str) -> dict[str, Any]:
    notes: dict[str, Any] = {"schema": {"required": ["name"]}}
    if backend == "sqlite":
        notes |= {"backend": "sqlite", "backend_config": {"path": str(tmp_path / "notes.db")}}
    return notes


def _artifact(tmp_path: Path, backend: str = "memory", **seed: Any) -> dict[str, Any]:
    """An artifact with a ``title`` and ``notes``, seeded with ``seed`` if given."""
    artifact: dict[str, Any] = {
        "name": "list",
        "fields": {"title": {}},
        "sections": {"notes": _notes(tmp_path, backend)},
    }
    if seed:
        source = tmp_path / "seed.json"
        source.write_text(json.dumps(seed))
        artifact["seed"] = {"source": str(source)}
    return {"artifact": artifact}


def _collecting() -> dict[str, Any]:
    """A stage that adds each name it is told to ``notes``."""
    return {
        "name": "gather",
        "is_start": True,
        "prompt": "Names?",
        "response_template": "Next?",
        "schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
        "collection_mode": "collection",
        "collection_config": {
            "bank_name": "notes",
            "done_keywords": ["done"],
            "capture_mode": "extract",
        },
        "transitions": [{"target": "done", "condition": "data.get('_collection_done')"}],
    }


def _asking() -> dict[str, Any]:
    """A stage that asks for the title."""
    return {
        "name": "gather",
        "is_start": True,
        "prompt": "Title?",
        "response_template": "And?",
        "schema": {"type": "object", "properties": {"title": {"type": "string"}}},
        "transitions": [{"target": "done", "condition": "data.get('finished')"}],
    }


def _with_tool(name: str) -> dict[str, Any]:
    """A stage whose replies may call one tool."""
    return {
        "name": "gather",
        "is_start": True,
        "prompt": "Notes?",
        "reasoning": "react",
        "tools": [name],
        "transitions": [{"target": "done", "condition": "data.get('finished')"}],
    }


async def _bot(
    settings: dict[str, Any],
    stage: dict[str, Any],
    extracted: list[dict[str, Any]],
    *,
    start: str = "empty",
    storage: Path | None = None,
    responses: list[Any] | None = None,
    tools: list[Any] | None = None,
) -> BotTestHarness:
    conversations: dict[str, Any] = {"backend": "memory"}
    if storage is not None:
        conversations = {"backend": "sqlite", "path": str(storage)}
    config: dict[str, Any] = {
        "llm": {"provider": "echo", "model": "test"},
        "conversation_storage": conversations,
        "reasoning": {
            "strategy": "wizard",
            "wizard_config": {
                "name": "collect",
                "version": "1.0",
                "settings": settings,
                "stages": [stage, {"name": "done", "is_end": True, "prompt": "Done"}],
            },
            "extraction_config": {"provider": "echo", "model": "test"},
        },
    }
    if start == "system prompt":
        config["system_prompt"] = {"content": "You keep lists."}
    harness = await BotTestHarness.create(
        bot_config=config,
        main_responses=responses or ["ok"] * 12,
        extraction_results=[[data] for data in extracted],
        tools=tools,
    )
    if start == "greeting":
        await harness.bot.greet(CONTEXT)
    return harness


def _wizard(harness: BotTestHarness) -> WizardReasoning:
    strategy = harness.bot.reasoning_strategy
    assert isinstance(strategy, WizardReasoning)
    return strategy


def _names(harness: BotTestHarness) -> list[str]:
    bank = _wizard(harness)._conv_state["a"].banks["notes"]
    return [record.data["name"] for record in bank.all()]


def _title(harness: BotTestHarness) -> Any:
    return _wizard(harness)._conv_state["a"].artifact.field("title")


def _finalized(harness: BotTestHarness) -> bool:
    finalized: bool = _wizard(harness)._conv_state["a"].artifact.is_finalized
    return finalized


async def _data(harness: BotTestHarness) -> dict[str, Any]:
    state = await harness.bot.get_wizard_state("a")
    return state["data"] if state else {}


# -- Undo: banks ------------------------------------------------------------


@KINDS
@BACKENDS
@STARTS
async def test_an_undo_removes_only_the_undone_turns_record(
    tmp_path: Path, kind: str, backend: str, start: str
) -> None:
    settings = (
        _artifact(tmp_path, backend)
        if kind == "artifact"
        else {"banks": {"notes": _notes(tmp_path, backend)}}
    )
    names = [{"name": name} for name in ("Ann", "Bob", "Cy", "Di", "Ed")]
    async with await _bot(settings, _collecting(), names, start=start) as harness:
        for name in ("Ann", "Bob", "Cy", "Di"):
            await harness.bot.chat(name, CONTEXT)
        await harness.bot.undo_last_turn(CONTEXT)
        assert _names(harness) == ["Ann", "Bob", "Cy"]

        await harness.bot.chat("Ed", CONTEXT)
        assert _names(harness) == ["Ann", "Bob", "Cy", "Ed"]

        await harness.bot.rewind_to_turn(CONTEXT, 0)
        assert _names(harness) == ["Ann"]


@BACKENDS
async def test_an_undo_removes_a_record_a_tool_added(tmp_path: Path, backend: str) -> None:
    def adding(name: str) -> list[Any]:
        call = {"bank_name": "notes", "data": {"name": name}}
        return [tool_call_response("add_bank_record", call), text_response("Added.")]

    async with await _bot(
        {"banks": {"notes": _notes(tmp_path, backend)}},
        _with_tool("add_bank_record"),
        [],
        responses=[*adding("Ann"), *adding("Bob")],
        tools=[AddBankRecordTool()],
    ) as harness:
        await harness.bot.chat("Add Ann", CONTEXT)
        await harness.bot.chat("Add Bob", CONTEXT)
        assert _names(harness) == ["Ann", "Bob"]

        await harness.bot.undo_last_turn(CONTEXT)
        assert _names(harness) == ["Ann"]


async def test_an_undo_is_stored(tmp_path: Path) -> None:
    """A conversation resumed elsewhere after an undo has not got the undone turn back."""
    settings, storage = _artifact(tmp_path), tmp_path / "conversations.db"
    async with await _bot(
        settings, _collecting(), [{"name": "Ann"}, {"name": "Bob"}], storage=storage
    ) as harness:
        await harness.bot.chat("Ann", CONTEXT)
        await harness.bot.chat("Bob", CONTEXT)
        await harness.bot.undo_last_turn(CONTEXT)
    async with await _bot(settings, _collecting(), [{"name": "Cy"}], storage=storage) as harness:
        await harness.bot.chat("Cy", CONTEXT)

        assert _names(harness) == ["Ann", "Cy"]


async def test_an_undo_to_a_turn_that_failed_goes_back_to_the_last_one_saved(
    tmp_path: Path,
) -> None:
    """The node such a turn ends on has nothing of the wizard's."""
    settings = _artifact(tmp_path)
    async with await _bot(settings, _with_tool("add_bank_record"), []) as harness:
        await harness.bot.chat("One", CONTEXT)
        bank = _wizard(harness)._conv_state["a"].banks["notes"]
        bank.add({"name": "Ann"})
        manager = harness.bot._conversation_managers["a"]
        await _wizard(harness)._save_wizard_state(manager, _wizard(harness)._last_wizard_state)
        await manager.add_message(role="user", content="A turn that got no reply")
        await harness.bot.chat("Three", CONTEXT)
        _wizard(harness)._conv_state["a"].banks["notes"].add({"name": "Bob"})
        await harness.bot.undo_last_turn(CONTEXT)

        assert _names(harness) == ["Ann"]


async def test_an_undo_to_a_turn_saved_without_its_records_goes_by_their_nodes(
    tmp_path: Path,
) -> None:
    """As a conversation saved by an earlier version has."""
    names = [{"name": "Ann"}, {"name": "Bob"}]
    async with await _bot(_artifact(tmp_path), _collecting(), names) as harness:
        await harness.bot.chat("Ann", CONTEXT)
        node = harness.bot._conversation_managers["a"].state.get_current_nodes()[-1]
        del node.metadata["wizard_banks"]
        await harness.bot.chat("Bob", CONTEXT)
        await harness.bot.undo_last_turn(CONTEXT)

        assert _names(harness) == ["Ann"]


# -- Undo: the artifact's fields --------------------------------------------


@STARTS
async def test_an_undone_answer_does_not_come_back(tmp_path: Path, start: str) -> None:
    answers: list[dict[str, Any]] = [{"title": "Pie"}, {"title": "Soup"}, {}]
    async with await _bot(_artifact(tmp_path), _asking(), answers, start=start) as harness:
        await harness.bot.chat("Pie", CONTEXT)
        await harness.bot.chat("Soup", CONTEXT)
        await harness.bot.undo_last_turn(CONTEXT)
        assert _title(harness) == "Pie"

        await harness.bot.chat("Nothing to say", CONTEXT)
        assert (_title(harness), (await _data(harness))["title"]) == ("Pie", "Pie")


@STARTS
@pytest.mark.parametrize("seeded", [None, "Stew"])
async def test_an_undone_first_answer_does_not_come_back(
    tmp_path: Path, start: str, seeded: str | None
) -> None:
    settings = _artifact(tmp_path, title=seeded) if seeded else _artifact(tmp_path)
    async with await _bot(settings, _asking(), [{"title": "Pie"}, {}], start=start) as harness:
        await harness.bot.chat("Pie", CONTEXT)
        await harness.bot.undo_last_turn(CONTEXT)
        assert _title(harness) == seeded

        await harness.bot.chat("Nothing to say", CONTEXT)
        assert (_title(harness), (await _data(harness)).get("title")) == (seeded, seeded)


@pytest.mark.parametrize("finalizing_turn", [0, 1])
async def test_an_undo_puts_back_whether_the_artifact_is_finalized(
    tmp_path: Path, finalizing_turn: int
) -> None:
    settings = _artifact(tmp_path, title="Stew", notes=[{"name": "Seeded"}])
    turns: list[list[Any]] = [[text_response("ok")], [text_response("ok")]]
    turns[finalizing_turn].insert(0, tool_call_response("finalize_artifact", {}))
    async with await _bot(
        settings,
        _with_tool("finalize_artifact"),
        [],
        responses=[*turns[0], *turns[1]],
        tools=[FinalizeArtifactTool()],
    ) as harness:
        await harness.bot.chat("One", CONTEXT)
        await harness.bot.chat("Two", CONTEXT)
        # A message after the artifact is finalized starts the wizard again
        assert _finalized(harness) is (finalizing_turn == 1)

        await harness.bot.undo_last_turn(CONTEXT)
        assert _finalized(harness) is (finalizing_turn == 0)


async def test_an_undo_to_a_turn_saved_without_it_does_not_leave_the_artifact_finalized(
    tmp_path: Path,
) -> None:
    """As a conversation saved by an earlier version has.

    Left finalized, the next message would start the wizard again.
    """
    async with await _bot(
        _artifact(tmp_path, title="Stew", notes=[{"name": "Seeded"}]),
        _with_tool("finalize_artifact"),
        [],
        responses=[
            text_response("ok"),
            tool_call_response("finalize_artifact", {}),
            text_response("ok"),
        ],
        tools=[FinalizeArtifactTool()],
    ) as harness:
        await harness.bot.chat("One", CONTEXT)
        node = harness.bot._conversation_managers["a"].state.get_current_nodes()[-1]
        del node.metadata["wizard_banks"]
        await harness.bot.chat("Two", CONTEXT)
        assert _finalized(harness)

        await harness.bot.undo_last_turn(CONTEXT)
        assert not _finalized(harness)


# -- Starting again: the seed -----------------------------------------------


@BACKENDS
@STARTS
@pytest.mark.parametrize("starts_again_by", ["restart", "undo"])
async def test_starting_again_seeds_the_artifact_again(
    tmp_path: Path, backend: str, start: str, starts_again_by: str
) -> None:
    settings = _artifact(tmp_path, backend, title="Stew", notes=[{"name": "Seeded"}])
    names = [{"name": "Ann"}, {"name": "Bob"}]
    async with await _bot(settings, _collecting(), names, start=start) as harness:
        await harness.bot.chat("Ann", CONTEXT)
        assert _names(harness) == ["Seeded", "Ann"]
        if starts_again_by == "restart":
            await harness.bot.chat("restart", CONTEXT)
        else:
            await harness.bot.undo_last_turn(CONTEXT)
        assert (_names(harness), _title(harness)) == (["Seeded"], "Stew")

        await harness.bot.chat("Bob", CONTEXT)
        assert (_names(harness), _title(harness)) == (["Seeded", "Bob"], "Stew")


async def test_a_restart_replaces_an_answer_with_the_seeded_one(tmp_path: Path) -> None:
    settings = _artifact(tmp_path, title="Stew")
    async with await _bot(settings, _asking(), [{"title": "Pie"}, {}]) as harness:
        await harness.bot.chat("Pie", CONTEXT)
        await harness.bot.chat("restart", CONTEXT)
        await harness.bot.chat("Nothing to say", CONTEXT)

        assert (_title(harness), (await _data(harness))["title"]) == ("Stew", "Stew")


async def test_a_seed_added_again_is_not_saved_to_the_catalog(tmp_path: Path) -> None:
    """Tools save the artifact as they change it; putting the seed back is no such change."""
    settings = _artifact(tmp_path, title="Stew", notes=[{"name": "Seeded"}])
    settings["artifact"]["catalog"] = {"backend": "memory"}
    adding = tool_call_response("add_bank_record", {"bank_name": "notes", "data": {"name": "Ann"}})
    async with await _bot(
        settings,
        _with_tool("add_bank_record"),
        [],
        responses=[adding, text_response("ok"), text_response("ok")],
        tools=[AddBankRecordTool()],
    ) as harness:
        await harness.bot.chat("Add Ann", CONTEXT)
        catalog = _wizard(harness)._conv_state["a"].catalog
        (entry,) = await catalog.list()
        saved = await catalog.get(entry["name"])
        assert [note["name"] for note in saved["notes"]] == ["Seeded", "Ann"]
        await harness.bot.undo_last_turn(CONTEXT)

        assert _names(harness) == ["Seeded"]
        assert [each["name"] for each in await catalog.list()] == [entry["name"]]
        assert await catalog.get(entry["name"]) == saved


# -- The bank's own undo ----------------------------------------------------


async def test_a_bank_undone_to_known_records_keeps_those() -> None:
    sync_bank = MemoryBank("notes", {}, SyncMemoryDatabase())
    async_bank = AsyncMemoryBank("notes", {}, AsyncMemoryDatabase())
    for name, node in (("kept", "0.0"), ("undone", ""), ("of no turn", None)):
        sync_bank.add({"name": name}, source_node_id=node)  # type: ignore[arg-type]
        await async_bank.add({"name": name}, source_node_id=node)  # type: ignore[arg-type]

    kept = [record.record_id for record in sync_bank.all()][:1]
    assert sync_bank.undo_to_checkpoint("1", kept=kept) == 1
    kept = [record.record_id for record in await async_bank.all()][:1]
    assert await async_bank.undo_to_checkpoint("1", kept=kept) == 1

    left = ["kept", "of no turn"]
    assert [record.data["name"] for record in sync_bank.all()] == left
    assert [record.data["name"] for record in await async_bank.all()] == left
