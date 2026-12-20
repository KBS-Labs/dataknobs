"""Whose records a wizard's memory bank on a persistent backend reads.

Every conversation, and every state given to ``advance()``, uses the same table.
A private bank, the default, reads and removes only its own user's records; one
with ``scope: shared`` reads everybody's and clears or undoes only its own.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from dataknobs_common.exceptions import ConfigurationError
from dataknobs_common.testing import assert_no_blocking
from dataknobs_data import Record
from dataknobs_data.backends.sqlite import SyncSQLiteDatabase

from dataknobs_bots import BotContext
from dataknobs_bots.reasoning.wizard import WizardReasoning
from dataknobs_bots.reasoning.wizard_loader import WizardConfigLoader
from dataknobs_bots.reasoning.wizard_types import WizardState
from dataknobs_bots.testing import BotTestHarness

NAME = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}

KINDS = pytest.mark.parametrize("kind", ["banks", "artifact"])


def _notes(tmp_path: Path, **config: Any) -> dict[str, Any]:
    return {
        "schema": NAME,
        "backend": "sqlite",
        "backend_config": {"path": str(tmp_path / "notes.db")},
        **config,
    }


def _settings(kind: str, notes: dict[str, Any], **artifact: Any) -> dict[str, Any]:
    if kind == "banks":
        return {"banks": {"notes": notes}}
    return {"artifact": {"name": "list", "fields": {}, "sections": {"notes": notes}, **artifact}}


def _stored(tmp_path: Path) -> list[str]:
    """Every name in the table, whoever it belongs to."""
    db = SyncSQLiteDatabase({"path": str(tmp_path / "notes.db"), "table": "notes"})
    db.connect()
    try:
        return sorted(record.get_value("name") for record in db.all())
    finally:
        db.close()


def _empty(tmp_path: Path) -> None:
    db = SyncSQLiteDatabase({"path": str(tmp_path / "notes.db"), "table": "notes"})
    db.connect()
    db.clear()
    db.close()


def _store_without_an_owner(tmp_path: Path, *names: str) -> None:
    """Records as a version that did not write an owner left them."""
    db = SyncSQLiteDatabase({"path": str(tmp_path / "notes.db"), "table": "notes"})
    db.connect()
    for name in names:
        stamps = {"record_id": name, "source_node_id": "0", "created_at": 1.0, "updated_at": 1.0}
        db.create(Record({"name": name}, metadata=stamps, storage_id=name))
    db.close()


# -- Conversations ----------------------------------------------------------


def _collecting(settings: dict[str, Any]) -> dict[str, Any]:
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
                "collection_config": {
                    "bank_name": "notes",
                    "done_keywords": ["done"],
                    "capture_mode": "extract",
                },
                "transitions": [{"target": "done", "condition": "data.get('_collection_done')"}],
            },
            {"name": "done", "is_end": True, "prompt": "Done"},
        ],
    }


def _context(conversation_id: str) -> BotContext:
    return BotContext(conversation_id=conversation_id, client_id="test")


async def _bot(
    settings: dict[str, Any], *names: str, storage: Path | None = None
) -> BotTestHarness:
    """A bot that notes each of ``names`` in turn; ``storage`` keeps its conversations."""
    conversations: dict[str, Any] = {"backend": "memory"}
    if storage is not None:
        conversations = {"backend": "sqlite", "path": str(storage)}
    return await BotTestHarness.create(
        bot_config={
            "llm": {"provider": "echo", "model": "test"},
            "conversation_storage": conversations,
            "reasoning": {
                "strategy": "wizard",
                "wizard_config": _collecting(settings),
                "extraction_config": {"provider": "echo", "model": "test"},
            },
        },
        main_responses=["ok"] * 12,
        extraction_results=[[{"name": name}] for name in names],
    )


def _seen(harness: BotTestHarness, conversation_id: str) -> list[str]:
    """The names a conversation's ``notes`` bank reads."""
    strategy = harness.bot.reasoning_strategy
    assert isinstance(strategy, WizardReasoning)
    bank = strategy._conv_state[conversation_id].banks["notes"]
    return [record.data["name"] for record in bank.all()]


@KINDS
async def test_a_conversation_reads_only_its_own_records(tmp_path: Path, kind: str) -> None:
    async with await _bot(_settings(kind, _notes(tmp_path)), "Alice", "Bob", "Ann") as harness:
        await harness.bot.chat("Alice", _context("a"))
        await harness.bot.chat("Bob", _context("b"))
        await harness.bot.chat("Ann", _context("a"))

        assert (_seen(harness, "a"), _seen(harness, "b")) == (["Alice", "Ann"], ["Bob"])


@KINDS
@pytest.mark.parametrize("scope", ["private", "shared"])
async def test_an_undo_removes_only_the_conversations_own(
    tmp_path: Path, kind: str, scope: str
) -> None:
    async with await _bot(
        _settings(kind, _notes(tmp_path, scope=scope)), "Alice", "Bob"
    ) as harness:
        await harness.bot.chat("Alice", _context("a"))
        await harness.bot.chat("Bob", _context("b"))
        await harness.bot.undo_last_turn(_context("b"))

    assert _stored(tmp_path) == ["Alice"]


@KINDS
@pytest.mark.parametrize("scope", ["private", "shared"])
async def test_a_restart_removes_only_the_conversations_own(
    tmp_path: Path, kind: str, scope: str
) -> None:
    async with await _bot(
        _settings(kind, _notes(tmp_path, scope=scope)), "Alice", "Bob"
    ) as harness:
        await harness.bot.chat("Alice", _context("a"))
        await harness.bot.chat("Bob", _context("b"))
        await harness.bot.chat("restart", _context("b"))

    assert _stored(tmp_path) == ["Alice"]


@KINDS
async def test_a_shared_bank_reads_everybodys_records(tmp_path: Path, kind: str) -> None:
    _store_without_an_owner(tmp_path, "Old")
    async with await _bot(
        _settings(kind, _notes(tmp_path, scope="shared")), "Alice", "Bob"
    ) as harness:
        await harness.bot.chat("Alice", _context("a"))
        await harness.bot.chat("Bob", _context("b"))

        assert _seen(harness, "b") == ["Old", "Alice", "Bob"]


@KINDS
async def test_a_resumed_conversation_still_has_its_records(tmp_path: Path, kind: str) -> None:
    settings = _settings(kind, _notes(tmp_path))
    async with await _bot(settings, "Alice", "Bob", storage=tmp_path / "c.db") as harness:
        await harness.bot.chat("Alice", _context("a"))
        await harness.bot.chat("Bob", _context("b"))

    async with await _bot(settings, "Ann", storage=tmp_path / "c.db") as harness:
        await harness.bot.chat("Ann", _context("a"))

        assert _seen(harness, "a") == ["Alice", "Ann"]


@KINDS
@pytest.mark.parametrize("resident", [True, False], ids=["resident", "evicted"])
async def test_a_cleared_conversation_starts_again_without_its_records(
    tmp_path: Path, kind: str, resident: bool
) -> None:
    settings = _settings(kind, _notes(tmp_path, scope="shared"))
    async with await _bot(settings, "Alice", "Bob", "Ann") as harness:
        await harness.bot.chat("Alice", _context("a"))
        await harness.bot.chat("Bob", _context("b"))
        if not resident:
            harness.bot._drop_conversation_cache("a")

        strategy = harness.bot.reasoning_strategy
        assert strategy is not None
        with assert_no_blocking():
            await strategy.on_conversation_deleted("a")
        await harness.bot.clear_conversation("a")
        assert _stored(tmp_path) == ["Bob"]

        await harness.bot.chat("Ann", _context("a"))
        assert _seen(harness, "a") == ["Bob", "Ann"]


async def test_an_evicted_conversation_keeps_its_records(tmp_path: Path) -> None:
    async with await _bot(_settings("banks", _notes(tmp_path)), "Alice") as harness:
        await harness.bot.chat("Alice", _context("a"))
        harness.bot._drop_conversation_cache("a")

    assert _stored(tmp_path) == ["Alice"]


@KINDS
async def test_records_without_an_owner_are_reported_and_not_read(
    tmp_path: Path, kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    _store_without_an_owner(tmp_path, "Old", "Older")
    with caplog.at_level(logging.WARNING, logger="dataknobs_bots"):
        async with await _bot(_settings(kind, _notes(tmp_path)), "Alice", "Ann") as harness:
            await harness.bot.chat("Alice", _context("a"))
            await harness.bot.chat("Ann", _context("a"))
            assert _seen(harness, "a") == ["Alice", "Ann"]

    reports = [r.getMessage() for r in caplog.records if "no owner" in r.getMessage()]
    assert len(reports) == 1
    assert "'notes'" in reports[0]
    assert "2 " in reports[0]
    assert _stored(tmp_path) == ["Alice", "Ann", "Old", "Older"]


@pytest.mark.parametrize("scope", ["private", "shared"])
async def test_a_persistent_section_is_seeded_once(tmp_path: Path, scope: str) -> None:
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"notes": [{"name": "Seeded"}]}))
    settings = _settings("artifact", _notes(tmp_path, scope=scope), seed={"source": str(seed)})
    for name in ("Alice", "Ann"):
        async with await _bot(settings, name, storage=tmp_path / "c.db") as harness:
            await harness.bot.chat(name, _context("a"))
            seen = _seen(harness, "a")

    assert seen == ["Seeded", "Alice", "Ann"]


async def test_a_seeded_record_a_conversation_removed_stays_removed(tmp_path: Path) -> None:
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"notes": [{"name": "Seeded"}]}))
    settings = _settings("artifact", _notes(tmp_path), seed={"source": str(seed)})
    async with await _bot(settings, "Alice", storage=tmp_path / "c.db") as harness:
        await harness.bot.chat("Alice", _context("a"))
        notes = harness.bot.reasoning_strategy._conv_state["a"].banks["notes"]
        for record in notes.find(name="Seeded"):
            notes.remove(record.record_id)
    async with await _bot(settings, "Ann", storage=tmp_path / "c.db") as harness:
        await harness.bot.chat("Ann", _context("a"))

        assert _seen(harness, "a") == ["Alice", "Ann"]


@pytest.mark.parametrize("leaves_by", ["restart", "undo", "clear"])
async def test_a_shared_seed_outlives_the_conversation_that_added_it(
    tmp_path: Path, leaves_by: str
) -> None:
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"notes": [{"name": "Seeded"}]}))
    settings = _settings("artifact", _notes(tmp_path, scope="shared"), seed={"source": str(seed)})
    async with await _bot(settings, "Alice", "Bob") as harness:
        _empty(tmp_path)  # so that a conversation, not the new wizard, adds the seed
        await harness.bot.chat("Alice", _context("a"))
        await harness.bot.chat("Bob", _context("b"))
        if leaves_by == "restart":
            await harness.bot.chat("restart", _context("a"))
        elif leaves_by == "undo":
            await harness.bot.undo_last_turn(_context("a"))
        else:
            await harness.bot.clear_conversation("a")

        assert _seen(harness, "b") == ["Seeded", "Bob"]


# -- A bank whose backend changed -------------------------------------------


@KINDS
async def test_a_bank_moved_to_a_persistent_backend_takes_its_records(
    tmp_path: Path, kind: str
) -> None:
    async with await _bot(
        _settings(kind, {"schema": NAME}), "Alice", "Bob", storage=tmp_path / "c.db"
    ) as harness:
        await harness.bot.chat("Alice", _context("a"))
        await harness.bot.chat("Bob", _context("b"))

    async with await _bot(
        _settings(kind, _notes(tmp_path)), "Ann", "Amy", "Ben", storage=tmp_path / "c.db"
    ) as harness:
        for name in ("Ann", "Amy"):
            await harness.bot.chat(name, _context("a"))
        await harness.bot.chat("Ben", _context("b"))

        assert _seen(harness, "a") == ["Alice", "Ann", "Amy"]
        assert _seen(harness, "b") == ["Bob", "Ben"]
        conversation = await harness.bot.get_conversation("a")

    assert conversation is not None
    wizard = conversation.metadata["wizard"]
    stored = wizard["artifact"]["sections"] if kind == "artifact" else wizard["banks"]
    assert "records" not in stored["notes"]


@KINDS
async def test_a_bank_moved_off_a_persistent_backend_keeps_what_it_is_given(
    tmp_path: Path, kind: str
) -> None:
    async with await _bot(
        _settings(kind, _notes(tmp_path)), "Alice", storage=tmp_path / "c.db"
    ) as harness:
        await harness.bot.chat("Alice", _context("a"))

    async with await _bot(
        _settings(kind, {"schema": NAME}), "Ann", "Amy", storage=tmp_path / "c.db"
    ) as harness:
        for name in ("Ann", "Amy"):
            await harness.bot.chat(name, _context("a"))

        assert _seen(harness, "a") == ["Ann", "Amy"]


@KINDS
async def test_a_bank_made_shared_is_shared_in_saved_conversations(
    tmp_path: Path, kind: str
) -> None:
    settings = _settings(kind, _notes(tmp_path))
    async with await _bot(settings, "Alice", "Bob", storage=tmp_path / "c.db") as harness:
        await harness.bot.chat("Alice", _context("a"))
        await harness.bot.chat("Bob", _context("b"))

    shared = _settings(kind, _notes(tmp_path, scope="shared"))
    async with await _bot(shared, "Ann", storage=tmp_path / "c.db") as harness:
        await harness.bot.chat("Ann", _context("a"))

        assert _seen(harness, "a") == ["Alice", "Bob", "Ann"]


# -- Configuration ----------------------------------------------------------


def _note(data: dict[str, Any], context: Any = None) -> None:
    bank = data["_bank_fn"]("notes")
    bank.add({"name": data["name"]})
    data["seen"] = [record.data["name"] for record in bank.all()]


def _reasoning(settings: dict[str, Any]) -> WizardReasoning:
    """A wizard whose one stage notes a name each time it is given one."""
    config = {
        "name": "notes",
        "version": "1.0",
        "settings": settings,
        "stages": [
            {
                "name": "ask",
                "is_start": True,
                "prompt": "Who?",
                "schema": NAME,
                "transitions": [
                    {"target": "noted", "condition": "data.get('name')", "transform": "note"}
                ],
            },
            {"name": "noted", "is_end": True, "prompt": "Noted"},
        ],
    }
    fsm = WizardConfigLoader().load_from_dict(config, custom_functions={"note": _note})
    return WizardReasoning(wizard_fsm=fsm)


@KINDS
def test_an_unknown_scope_is_refused(tmp_path: Path, kind: str) -> None:
    with pytest.raises(ConfigurationError, match=r"'notes'.*'global'"):
        _reasoning(_settings(kind, _notes(tmp_path, scope="global")))


@KINDS
@pytest.mark.parametrize(
    "strategy",
    [{"duplicate_strategy": "update"}, {"duplicate_detection": {"strategy": "update"}}],
    ids=["flat", "nested"],
)
def test_an_unknown_duplicate_strategy_is_refused(
    tmp_path: Path, kind: str, strategy: dict[str, Any]
) -> None:
    with pytest.raises(ConfigurationError, match=r"'notes'.*'update'"):
        _reasoning(_settings(kind, _notes(tmp_path, **strategy)))


@KINDS
def test_a_duplicate_detection_that_is_not_a_mapping_is_refused(tmp_path: Path, kind: str) -> None:
    with pytest.raises(ConfigurationError, match=r"'notes'.*duplicate_detection.*'strategy'"):
        _reasoning(_settings(kind, _notes(tmp_path, duplicate_detection="reject")))


@KINDS
@pytest.mark.parametrize("backend", [{}, {"backend": "memory"}], ids=["none", "memory"])
def test_a_bank_kept_in_memory_cannot_be_shared(kind: str, backend: dict[str, Any]) -> None:
    with pytest.raises(ConfigurationError, match="persistent"):
        _reasoning(_settings(kind, {"schema": NAME, "scope": "shared", **backend}))


# -- States given to advance() ----------------------------------------------


async def _add(reasoning: WizardReasoning, state: WizardState, name: str) -> list[str]:
    """Note a name, and return every name the state's bank then reads."""
    state.current_stage, state.completed = "ask", False
    await reasoning.advance({"name": name}, state)
    return state.data["seen"]


@KINDS
async def test_a_state_reads_only_its_own_records(tmp_path: Path, kind: str) -> None:
    reasoning = _reasoning(_settings(kind, _notes(tmp_path)))
    alice, bob = WizardState(current_stage="ask"), WizardState(current_stage="ask")

    assert await _add(reasoning, alice, "Alice") == ["Alice"]
    assert await _add(reasoning, bob, "Bob") == ["Bob"]
    assert await _add(reasoning, alice, "Ann") == ["Alice", "Ann"]
    await reasoning.close()


@KINDS
async def test_a_stored_state_still_has_its_records(tmp_path: Path, kind: str) -> None:
    settings = _settings(kind, _notes(tmp_path))
    reasoning = _reasoning(settings)
    state = WizardState(current_stage="ask")
    await _add(reasoning, state, "Alice")
    stored = json.loads(json.dumps(reasoning.serialize_state(state)))
    await reasoning.close()

    reasoning = _reasoning(settings)
    assert await _add(reasoning, WizardState.from_dict(stored), "Ann") == ["Alice", "Ann"]
    await reasoning.close()


async def test_a_state_restarted_removes_only_its_own_records(tmp_path: Path) -> None:
    reasoning = _reasoning(_settings("banks", _notes(tmp_path, scope="shared")))
    alice, bob = WizardState(current_stage="ask"), WizardState(current_stage="ask")
    await _add(reasoning, alice, "Alice")
    assert await _add(reasoning, bob, "Bob") == ["Alice", "Bob"]

    await reasoning.advance({}, bob, navigation="restart")

    assert _stored(tmp_path) == ["Alice"]
    await reasoning.close()


@KINDS
async def test_a_discarded_state_leaves_no_records(tmp_path: Path, kind: str) -> None:
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"notes": [{"name": "Seeded"}]}))
    reasoning = _reasoning(_settings(kind, _notes(tmp_path), seed={"source": str(seed)}))
    _empty(tmp_path)  # what the new wizard itself seeded
    alice, bob = WizardState(current_stage="ask"), WizardState(current_stage="ask")
    await _add(reasoning, alice, "Alice")
    bobs = await _add(reasoning, bob, "Bob")

    with assert_no_blocking():
        await reasoning.discard_state(alice)

    assert _stored(tmp_path) == sorted(bobs)
    await reasoning.discard_state(WizardState(current_stage="ask"))  # never stepped
    assert _stored(tmp_path) == sorted(bobs)
    await reasoning.close()


async def test_a_state_cannot_name_a_conversation_as_its_owner(tmp_path: Path) -> None:
    """A state may come back from a client, which may know a conversation's id."""
    settings = _settings("banks", _notes(tmp_path))
    async with await _bot(settings, "Alice") as harness:
        await harness.bot.chat("Alice", _context("a"))

    reasoning = _reasoning(settings)
    for guess in ("a", "conversation:a"):
        state = WizardState(current_stage="ask", bank_owner=guess)
        assert await _add(reasoning, state, "Eve") == ["Eve"]
    await reasoning.close()


async def test_a_state_names_an_owner_only_when_a_bank_needs_one(tmp_path: Path) -> None:
    in_memory = _reasoning(_settings("banks", {"schema": NAME}))
    state = WizardState(current_stage="ask")
    await _add(in_memory, state, "Alice")
    assert "bank_owner" not in in_memory.serialize_state(state)

    persistent = _reasoning(_settings("banks", _notes(tmp_path)))
    twin = copy.deepcopy(state)
    assert await _add(persistent, state, "Ann") == ["Alice", "Ann"]
    # A copy made before the move has the same records, under the same ids
    assert await _add(persistent, twin, "Amy") == ["Alice", "Amy"]
    assert state.bank_owner != twin.bank_owner
    await persistent.close()
