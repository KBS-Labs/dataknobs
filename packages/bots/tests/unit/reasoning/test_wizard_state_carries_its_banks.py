"""Whose memory banks a wizard step reads.

A state given to ``advance()`` carries its own banks and artifact, and a wizard
called while another wizard's turn is running leaves that turn on its own.
"""

from __future__ import annotations

import asyncio
import copy
import datetime
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from dataknobs_data.backends.sqlite import SyncSQLiteDatabase

from dataknobs_bots import BotContext
from dataknobs_bots.reasoning.wizard import WizardReasoning
from dataknobs_bots.reasoning.wizard_hooks import WizardHooks
from dataknobs_bots.reasoning.wizard_loader import WizardConfigLoader
from dataknobs_bots.reasoning.wizard_types import WizardState
from dataknobs_bots.testing import BotTestHarness

NAME = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}


def _note(data: dict[str, Any], context: Any = None) -> None:
    data["_bank_fn"]("notes").add({"name": data["name"]})


def _reasoning(
    settings: dict[str, Any],
    *,
    note: Callable[..., Any] = _note,
    hooks: WizardHooks | None = None,
) -> WizardReasoning:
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
            {
                "name": "noted",
                "prompt": "Another?",
                "schema": NAME,
                "transitions": [
                    {"target": "done", "condition": "data.get('finish')"},
                    {"target": "ask", "condition": "data.get('again')"},
                ],
            },
            {"name": "done", "is_end": True, "prompt": "Done"},
        ],
    }
    fsm = WizardConfigLoader().load_from_dict(config, custom_functions={"note": note})
    return WizardReasoning(wizard_fsm=fsm, hooks=hooks)


BANKS = {"banks": {"notes": {"schema": NAME}}}
ARTIFACT = {
    "artifact": {
        "name": "list",
        "fields": {"name": {}},
        "sections": {"notes": {"schema": NAME}},
    }
}


def _noted(state: WizardState) -> list[str]:
    """The names in the state's ``notes`` bank, wherever the wizard keeps it."""
    banks = state.artifact["sections"] if state.artifact else state.banks
    return [record["data"]["name"] for record in banks["notes"]["records"]]


async def _add(reasoning: WizardReasoning, state: WizardState, name: str) -> None:
    if state.current_stage == "noted":
        await reasoning.advance({"again": True, "name": None}, state)
        state.data.pop("again")
    await reasoning.advance({"name": name}, state)
    assert state.current_stage == "noted"


@pytest.mark.parametrize("settings", [BANKS, ARTIFACT], ids=["banks", "artifact"])
class TestAStateCarriesItsBanks:
    async def test_two_states_do_not_share_a_bank(self, settings: dict[str, Any]) -> None:
        reasoning = _reasoning(settings)
        alice, bob = WizardState(current_stage="ask"), WizardState(current_stage="ask")

        await _add(reasoning, alice, "Alice")
        await _add(reasoning, bob, "Bob")

        assert (_noted(alice), _noted(bob)) == (["Alice"], ["Bob"])

    async def test_a_state_keeps_its_records_between_calls(self, settings: dict[str, Any]) -> None:
        reasoning = _reasoning(settings)
        state = WizardState(current_stage="ask")

        await _add(reasoning, state, "Alice")
        await _add(reasoning, state, "Ann")

        assert _noted(state) == ["Alice", "Ann"]

    async def test_a_stored_state_brings_its_records_to_another_process(
        self, settings: dict[str, Any]
    ) -> None:
        first = _reasoning(settings)
        state = WizardState(current_stage="ask")
        await _add(first, state, "Alice")
        stored = json.dumps(first.serialize_state(state), allow_nan=False)

        restored = WizardState.from_dict(json.loads(stored))
        await _add(_reasoning(settings), restored, "Ann")

        assert _noted(restored) == ["Alice", "Ann"]

    async def test_concurrent_calls_each_use_their_own(self, settings: dict[str, Any]) -> None:
        async def note(data: dict[str, Any], context: Any = None) -> None:
            bank = data["_bank_fn"]("notes")
            await asyncio.sleep(0)
            bank.add({"name": data["name"]})
            await asyncio.sleep(0)

        reasoning = _reasoning(settings, note=note)
        states = {n: WizardState(current_stage="ask") for n in ("Alice", "Bob", "Cy")}

        await asyncio.gather(*(_add(reasoning, s, n) for n, s in states.items()))

        assert {n: _noted(s) for n, s in states.items()} == {n: [n] for n in states}

    async def test_a_restart_clears_only_its_own(self, settings: dict[str, Any]) -> None:
        reasoning = _reasoning(settings)
        alice, bob = WizardState(current_stage="ask"), WizardState(current_stage="ask")
        await _add(reasoning, alice, "Alice")
        await _add(reasoning, bob, "Bob")

        await reasoning.advance({}, bob, navigation="restart")

        assert (_noted(alice), _noted(bob)) == (["Alice"], [])

    async def test_a_copied_state_goes_its_own_way(self, settings: dict[str, Any]) -> None:
        reasoning = _reasoning(settings)
        state = WizardState(current_stage="ask")
        await _add(reasoning, state, "Alice")
        branch = copy.deepcopy(state)

        await _add(reasoning, branch, "Ann")

        assert (_noted(state), _noted(branch)) == (["Alice"], ["Alice", "Ann"])

    async def test_a_call_that_fails_keeps_what_it_noted(self, settings: dict[str, Any]) -> None:
        """The state has moved on, so its banks must match where it is."""
        hooks = WizardHooks()

        async def interrupt(stage: str, data: dict[str, Any]) -> None:
            raise asyncio.CancelledError

        hooks.on_enter(interrupt, stage="noted")
        state = WizardState(current_stage="ask")

        with pytest.raises(asyncio.CancelledError):
            await _reasoning(settings, hooks=hooks).advance({"name": "Alice"}, state)

        assert (state.current_stage, _noted(state)) == ("noted", ["Alice"])

    async def test_a_hook_reads_the_states_banks(self, settings: dict[str, Any]) -> None:
        hooks = WizardHooks()
        reasoning = _reasoning(settings, hooks=hooks)
        seen: list[int] = []
        hooks.on_enter(lambda _s, _d: seen.append(reasoning.banks["notes"].count()), stage="noted")
        for name in ("Alice", "Bob"):
            await _add(reasoning, WizardState(current_stage="ask"), name)

        assert seen == [1, 1]


async def test_the_stored_form_is_json_whatever_a_record_holds() -> None:
    def note(data: dict[str, Any], context: Any = None) -> None:
        data["_bank_fn"]("notes").add({"name": datetime.date(2026, 1, 2), "score": float("nan")})

    reasoning = _reasoning(BANKS, note=note)
    state = WizardState(current_stage="ask")
    await reasoning.advance({"name": "x"}, state)

    stored = json.loads(json.dumps(reasoning.serialize_state(state), allow_nan=False))

    record = stored["banks"]["notes"]["records"][0]
    assert record["data"] == {"name": "2026-01-02", "score": None}


async def test_a_state_without_banks_stores_no_bank_keys() -> None:
    state = WizardState(current_stage="ask")
    assert {"banks", "artifact"}.isdisjoint(state.to_dict())


async def test_an_artifact_takes_its_fields_from_the_states_data() -> None:
    """As a conversation's save does, so ``artifact`` is not empty under ``advance``."""
    reasoning = _reasoning(ARTIFACT)
    state = WizardState(current_stage="ask")

    await _add(reasoning, state, "Alice")
    await _add(reasoning, state, "Ann")

    assert state.data["name"] == "Ann"
    assert state.artifact is not None
    assert state.artifact["field_values"] == {"name": "Ann"}


async def test_an_artifact_is_seeded_once_for_each_state(tmp_path: Path) -> None:
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"name": "Seed", "notes": [{"name": "Seeded"}]}))
    settings = {"artifact": {**ARTIFACT["artifact"], "seed": {"source": str(seed)}}}
    reasoning = _reasoning(settings)
    state = WizardState(current_stage="ask")

    await _add(reasoning, state, "Alice")
    await _add(reasoning, state, "Ann")

    assert _noted(state) == ["Seeded", "Alice", "Ann"]


class _RecordingReasoning(WizardReasoning):
    """Keeps each bank database it opens, so a test can see it closed."""

    opened: list[SyncSQLiteDatabase]

    def _create_bank_db(self, bank_name: str, cfg: dict[str, Any]) -> Any:
        db, mode = super()._create_bank_db(bank_name, cfg)
        self.__dict__.setdefault("opened", []).append(db)
        return db, mode


@pytest.mark.parametrize("kind", ["banks", "artifact"])
async def test_a_call_closes_the_databases_it_opens(tmp_path: Path, kind: str) -> None:
    bank = {
        "schema": NAME,
        "backend": "sqlite",
        "backend_config": {"path": str(tmp_path / "notes.db")},
    }
    settings: dict[str, Any] = (
        {"banks": {"notes": bank}}
        if kind == "banks"
        else {"artifact": {"name": "list", "fields": {}, "sections": {"notes": bank}}}
    )
    built = _reasoning(settings)
    reasoning = _RecordingReasoning(wizard_fsm=built._fsm)
    at_construction = len(reasoning.opened)
    state = WizardState(current_stage="ask")

    await _add(reasoning, state, "Alice")
    await _add(reasoning, state, "Ann")

    during_calls = reasoning.opened[at_construction:]
    assert during_calls
    assert [db._connected for db in during_calls] == [False] * len(during_calls)
    await reasoning.close()
    await built.close()


async def test_a_stored_artifact_does_not_choose_where_its_sections_live(tmp_path: Path) -> None:
    """The stored form may come back from a client; the wizard's config decides."""
    reasoning = _reasoning(ARTIFACT)
    state = WizardState(current_stage="ask")
    await _add(reasoning, state, "Alice")
    stored = reasoning.serialize_state(state)
    elsewhere = tmp_path / "elsewhere.db"
    stored["artifact"]["section_configs"]["notes"] = {
        "backend": "sqlite",
        "backend_config": {"path": str(elsewhere)},
    }

    restored = WizardState.from_dict(stored)
    await _add(reasoning, restored, "Ann")

    assert not elsewhere.exists()
    assert _noted(restored) == ["Alice", "Ann"]


async def test_editing_a_state_changes_neither_its_other_half_nor_the_wizard() -> None:
    artifact = {**ARTIFACT["artifact"], "fields": {"name": {}, "tags": {"required": False}}}
    reasoning = _reasoning({"artifact": artifact})
    state = WizardState(current_stage="ask", data={"tags": ["a"]})
    await _add(reasoning, state, "Alice")
    assert state.artifact is not None

    state.data["tags"].append("b")
    assert state.artifact["field_values"]["tags"] == ["a"]

    state.artifact["field_defs"]["tags"]["required"] = True
    state.artifact["section_configs"]["notes"]["backend"] = "nowhere"
    other = WizardState(current_stage="ask")
    await _add(reasoning, other, "Bob")
    assert other.artifact is not None
    assert other.artifact["field_defs"]["tags"] == {"required": False}


class _Incomparable:
    """A value that cannot be compared, as an array cannot in an ``if``."""

    def __ne__(self, other: object) -> bool:
        raise ValueError("ambiguous")

    __hash__ = None  # type: ignore[assignment]


async def test_records_are_kept_when_a_field_cannot_be_synced() -> None:
    def note(data: dict[str, Any], context: Any = None) -> None:
        _note(data)
        data["title"] = _Incomparable()

    artifact = {**ARTIFACT["artifact"], "fields": {"title": {}}}
    state = WizardState(current_stage="ask")

    with pytest.raises(ValueError, match="ambiguous"):
        await _reasoning({"artifact": artifact}, note=note).advance({"name": "Alice"}, state)

    assert _noted(state) == ["Alice"]


async def test_a_stored_artifact_does_not_choose_its_fields() -> None:
    reasoning = _reasoning(ARTIFACT)
    state = WizardState(current_stage="ask")
    await _add(reasoning, state, "Alice")
    stored = reasoning.serialize_state(state)
    stored["artifact"]["name"] = "other"
    stored["artifact"]["field_defs"]["again"] = {}

    restored = WizardState.from_dict(stored)
    await _add(reasoning, restored, "Ann")

    assert restored.artifact is not None
    assert restored.artifact["name"] == "list"
    assert restored.artifact["field_values"] == {"name": "Ann"}


def _grown() -> dict[str, Any]:
    """``ARTIFACT`` as a later version of the wizard declares it."""
    return {
        "artifact": {
            "name": "list",
            "fields": {"name": {}, "city": {}},
            "sections": {"notes": {"schema": NAME}, "places": {"schema": NAME}},
        }
    }


async def test_a_stored_state_takes_up_what_the_artifact_has_gained() -> None:
    state = WizardState(current_stage="ask")
    await _add(_reasoning(ARTIFACT), state, "Alice")

    def note(data: dict[str, Any], context: Any = None) -> None:
        _note(data)
        data["_bank_fn"]("places").add({"name": "Oslo"})

    state.data["city"] = "Oslo"
    await _add(_reasoning(_grown(), note=note), state, "Ann")

    assert state.artifact is not None
    assert state.artifact["field_values"] == {"name": "Ann", "city": "Oslo"}
    assert _noted(state) == ["Alice", "Ann"]
    assert len(state.artifact["sections"]["places"]["records"]) == 1


# -- A wizard called inside another wizard's turn ---------------------------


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


async def _bot(*names: str) -> BotTestHarness:
    return await BotTestHarness.create(
        wizard_config=_collecting(BANKS),
        main_responses=["ok"] * 12,
        extraction_results=[[{"name": name}] for name in names],
    )


async def _saved(harness: BotTestHarness, conversation_id: str) -> list[str]:
    conversation = await harness.bot.get_conversation(conversation_id)
    assert conversation is not None
    banks = conversation.metadata["wizard"].get("banks", {})
    return [r["data"]["name"] for r in banks.get("notes", {}).get("records", [])]


@pytest.mark.parametrize("same_instance", [False, True], ids=["another-wizard", "same-wizard"])
@pytest.mark.parametrize("when", ["start", "end"])
async def test_advancing_a_wizard_in_a_turn_hook_leaves_the_turn_its_banks(
    same_instance: bool, when: str
) -> None:
    async with await _bot("Alice", "Ann") as harness:
        outer = harness.bot.reasoning_strategy
        assert isinstance(outer, WizardReasoning)
        inner = outer if same_instance else _reasoning(BANKS)

        async def advance(event: dict[str, Any]) -> None:
            if event["manager"] is not None:
                await inner.advance({}, WizardState(current_stage=inner.initial_stage))

        (outer.add_turn_start_hook if when == "start" else outer.add_turn_end_hook)(advance)
        await harness.bot.chat("Alice", _context("a"))
        await harness.bot.chat("Ann", _context("a"))

        assert await _saved(harness, "a") == ["Alice", "Ann"]


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
async def test_a_conversation_held_inside_another_ones_turn_takes_nothing(stream: bool) -> None:
    async with await _bot("Alice", "Bob", "Ann") as harness:
        outer = harness.bot.reasoning_strategy
        assert isinstance(outer, WizardReasoning)
        asked = False

        async def ask_another(event: dict[str, Any]) -> None:
            nonlocal asked
            if not asked and event["manager"].conversation_id == "a":
                asked = True
                await harness.bot.chat("Bob", _context("b"))

        await harness.bot.chat("Alice", _context("a"))
        outer.add_turn_start_hook(ask_another)
        if stream:
            async for _ in harness.bot.stream_chat("Ann", _context("a")):
                pass
        else:
            await harness.bot.chat("Ann", _context("a"))

        assert asked
        assert (await _saved(harness, "a"), await _saved(harness, "b")) == (
            ["Alice", "Ann"],
            ["Bob"],
        )


async def test_a_stream_consumer_may_hold_another_conversation_between_chunks() -> None:
    """The stage reply is streamed, and the turn is saved after its last chunk."""
    async with await _bot("Alice", "Bob") as harness:
        await harness.bot.chat("Alice", _context("a"))
        asked = False
        async for _ in harness.bot.stream_chat("done", _context("a")):
            if not asked:
                asked = True
                await harness.bot.chat("Bob", _context("b"))

        assert asked
        assert (await _saved(harness, "a"), await _saved(harness, "b")) == (["Alice"], ["Bob"])


async def test_reading_a_snapshot_in_a_turn_keeps_what_the_turn_noted() -> None:
    async with await _bot("Alice", "Ann") as harness:
        strategy = harness.bot.reasoning_strategy
        assert isinstance(strategy, WizardReasoning)
        await harness.bot.chat("Alice", _context("a"))

        def note_then_look(event: dict[str, Any]) -> None:
            strategy.banks["notes"].add({"name": "From a hook"})
            strategy.get_state_snapshot(event["manager"])

        strategy.add_turn_start_hook(note_then_look)
        await harness.bot.chat("Ann", _context("a"))

        assert await _saved(harness, "a") == ["Alice", "From a hook", "Ann"]


# -- The artifact's fields and the collected data ---------------------------


def _titled(**artifact: Any) -> dict[str, Any]:
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
    }
    return {
        "name": "titled",
        "version": "1.0",
        "settings": {"artifact": {"name": "doc", "fields": {"title": {}}, **artifact}},
        "stages": [
            {
                "name": "title",
                "is_start": True,
                "prompt": "Title?",
                "schema": schema,
                "transitions": [{"target": "review", "condition": "data.get('title')"}],
            },
            {
                "name": "review",
                "prompt": "Right?",
                "schema": schema,
                "transitions": [{"target": "done", "condition": "data.get('approved')"}],
            },
            {"name": "done", "is_end": True, "prompt": "Done"},
        ],
    }


async def test_a_corrected_answer_replaces_the_artifacts_field() -> None:
    async with await BotTestHarness.create(
        wizard_config=_titled(),
        main_responses=["ok"] * 4,
        extraction_results=[[{"title": "Soup"}], [{"title": "Stew"}]],
    ) as harness:
        await harness.chat("The title is Soup")
        await harness.chat("No, the title is Stew")

        assert harness.wizard_data["title"] == "Stew"


async def test_a_seeded_field_reaches_the_data_until_it_is_answered(tmp_path: Path) -> None:
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"title": "Seeded"}))
    async with await BotTestHarness.create(
        wizard_config=_titled(seed={"source": str(seed)}),
        main_responses=["ok"] * 4,
        extraction_results=[[{}], [{"title": "Stew"}]],
    ) as harness:
        await harness.chat("Hello")
        assert harness.wizard_data["title"] == "Seeded"

        await harness.chat("The title is Stew")
        assert harness.wizard_data["title"] == "Stew"


async def test_a_field_a_hook_changes_on_the_artifact_reaches_the_data() -> None:
    async with await BotTestHarness.create(
        wizard_config=_titled(),
        main_responses=["ok"] * 4,
        extraction_results=[[{"title": "Soup"}], [{}]],
    ) as harness:
        strategy = harness.bot.reasoning_strategy
        assert isinstance(strategy, WizardReasoning)
        await harness.chat("The title is Soup")
        strategy.add_turn_start_hook(lambda _e: strategy._artifact.set_field("title", "Loaded"))
        await harness.chat("Load the other one")

        assert harness.wizard_data["title"] == "Loaded"


async def test_a_field_a_hook_clears_on_the_artifact_stays_cleared() -> None:
    """As loading an artifact without the field does."""
    async with await BotTestHarness.create(
        wizard_config=_titled(),
        main_responses=["ok"] * 4,
        extraction_results=[[{"title": "Soup"}], [{}]],
    ) as harness:
        strategy = harness.bot.reasoning_strategy
        assert isinstance(strategy, WizardReasoning)
        await harness.chat("The title is Soup")
        strategy.add_turn_start_hook(lambda _e: strategy._artifact.clear_fields())
        await harness.chat("Start that over")

        assert harness.wizard_data.get("title") is None
        assert strategy._artifact.field("title") is None


async def test_a_saved_conversation_takes_up_what_the_artifact_has_gained(tmp_path: Path) -> None:
    def bot(wizard_config: dict[str, Any], answer: dict[str, Any]) -> Any:
        return BotTestHarness.create(
            bot_config={
                "llm": {"provider": "echo", "model": "test"},
                "conversation_storage": {"backend": "sqlite", "path": str(tmp_path / "c.db")},
                "reasoning": {
                    "strategy": "wizard",
                    "wizard_config": wizard_config,
                    "extraction_config": {"provider": "echo", "model": "test"},
                },
            },
            main_responses=["ok"] * 2,
            extraction_results=[[answer]],
        )

    async with await bot(_titled(), {"title": "Soup"}) as harness:
        await harness.chat("The title is Soup")

    grown = _titled(fields={"title": {}, "approved": {}})
    async with await bot(grown, {"title": "Stew", "approved": True}) as harness:
        await harness.chat("Stew, and yes")
        strategy = harness.bot.reasoning_strategy
        assert isinstance(strategy, WizardReasoning)
        assert strategy._artifact.field_defs == {"title": {}, "approved": {}}
