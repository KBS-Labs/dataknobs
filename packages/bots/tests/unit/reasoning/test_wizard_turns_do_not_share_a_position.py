"""Conversations sharing one wizard bot each keep their own place.

One ``WizardReasoning`` serves every conversation of a bot, and a turn awaits
(extraction, an async transform, a reply) with other conversations' turns
running in between. Nothing a turn reads or writes about *where it is* may
live on the objects those turns share.

Each interleaving is forced rather than timed: one turn is held inside its
extraction, or inside a transform, until another conversation's whole turn has
finished.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import pickle
from collections.abc import Callable
from typing import Any

import pytest
from dataknobs_llm.testing import ConfigurableExtractor, SimpleExtractionResult

from dataknobs_bots import BotContext
from dataknobs_bots.reasoning.wizard import WizardReasoning
from dataknobs_bots.reasoning.wizard_hooks import WizardHooks
from dataknobs_bots.reasoning.wizard_loader import WizardConfigLoader
from dataknobs_bots.reasoning.wizard_types import WizardState
from dataknobs_bots.testing import BotTestHarness, WizardConfigBuilder, inject_providers

HELD = "held"
OTHER = "other"


class HoldingExtractor(ConfigurableExtractor):
    """Answers by message text, and holds one message until it is released."""

    def __init__(self, answers: dict[str, dict[str, Any]]) -> None:
        super().__init__()
        self._answers = answers
        self.hold: str | None = None
        self.holding = asyncio.Event()
        self.release = asyncio.Event()

    async def extract(self, text: str, *args: Any, **kwargs: Any) -> SimpleExtractionResult:
        await super().extract(text, *args, **kwargs)
        if self.hold is not None and self.hold in text:
            self.holding.set()
            await self.release.wait()
        for message, data in self._answers.items():
            if message in text:
                return SimpleExtractionResult(data=dict(data), confidence=0.9)
        return SimpleExtractionResult(data={}, confidence=0.0)


def _context(conversation_id: str) -> BotContext:
    return BotContext(conversation_id=conversation_id, client_id="test")


async def _chat_during(
    harness: BotTestHarness,
    extractor: HoldingExtractor,
    held_message: str,
    other_message: str,
    *,
    stream: bool = False,
) -> None:
    """Run the other conversation's whole turn inside the held one's extraction."""

    async def held_turn() -> None:
        if stream:
            async for _ in harness.bot.stream_chat(held_message, _context(HELD)):
                pass
        else:
            await harness.bot.chat(held_message, _context(HELD))

    extractor.hold = held_message
    held = asyncio.create_task(held_turn())
    await asyncio.wait_for(extractor.holding.wait(), timeout=5)
    await harness.bot.chat(other_message, _context(OTHER))
    extractor.release.set()
    await asyncio.wait_for(held, timeout=5)


async def _stage(harness: BotTestHarness, conversation_id: str) -> str:
    state = await harness.bot.get_wizard_state(conversation_id)
    assert state is not None
    return state["current_stage"]


def _branching_wizard() -> dict[str, Any]:
    """Goes to the stage named after the person."""
    return (
        WizardConfigBuilder("branching")
        .stage("gather", is_start=True, prompt="Name?")
        .field("name", field_type="string", required=True)
        .transition("alice", "data.get('name') == 'Alice'")
        .transition("bob", "data.get('name') == 'Bob'")
        .stage("alice", is_end=True, prompt="Hello Alice")
        .stage("bob", is_end=True, prompt="Hello Bob")
        .build()
    )


def _subflow_wizard() -> dict[str, Any]:
    """``setup`` pushes a subflow for a "guided" kind, else goes to ``quick``."""
    guided = (
        WizardConfigBuilder("guided")
        .stage("ask_color", is_start=True, prompt="Color?")
        .field("color", field_type="string", required=True)
        .transition("ask_size", "data.get('color')")
        .stage("ask_size", prompt="Size?")
        .field("size", field_type="string", required=True)
        .transition("guided_done", "data.get('size')")
        .stage("guided_done", is_end=True, prompt="Configured")
        .build()
    )
    return (
        WizardConfigBuilder("main")
        .stage("setup", is_start=True, prompt="Kind?")
        .field("kind", field_type="string", required=True)
        .transition(
            "finish",
            "data.get('kind') == 'guided'",
            subflow_network="guided",
            return_stage="finish",
        )
        .transition("quick", "data.get('kind') == 'quick'")
        .stage("quick", prompt="Quick name?")
        .field("label", field_type="string", required=True)
        .transition("finish", "data.get('label')")
        .stage("finish", is_end=True, prompt="Finished")
        .subflow("guided", guided)
        .build()
    )


async def _harness(
    config: dict[str, Any], extractor: HoldingExtractor, **kwargs: Any
) -> BotTestHarness:
    harness = await BotTestHarness.create(
        wizard_config=config, main_responses=["ok"] * 12, extraction_results=[[{}]], **kwargs
    )
    inject_providers(harness.bot, extractor=extractor)
    return harness


class TestConcurrentConversations:
    @pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream_chat"])
    @pytest.mark.parametrize(
        ("held", "other"), [("Alice", "Bob"), ("Bob", "Alice")], ids=["alice", "bob"]
    )
    async def test_each_reaches_the_stage_its_own_data_chooses(
        self, held: str, other: str, stream: bool
    ) -> None:
        extractor = HoldingExtractor({f"I am {n}": {"name": n} for n in ("Alice", "Bob")})
        async with await _harness(_branching_wizard(), extractor) as harness:
            await _chat_during(harness, extractor, f"I am {held}", f"I am {other}", stream=stream)

            assert await _stage(harness, HELD) == held.lower()
            assert await _stage(harness, OTHER) == other.lower()

    async def test_a_turn_in_the_main_flow_survives_another_entering_a_subflow(self) -> None:
        extractor = HoldingExtractor(
            {"guide me": {"kind": "guided"}, "be quick": {"kind": "quick"}}
        )
        async with await _harness(_subflow_wizard(), extractor) as harness:
            await _chat_during(harness, extractor, "be quick", "guide me")

            assert await _stage(harness, HELD) == "quick"
            assert await _stage(harness, OTHER) == "ask_color"

    async def test_a_turn_in_a_subflow_survives_another_in_the_main_flow(self) -> None:
        extractor = HoldingExtractor(
            {
                "guide me": {"kind": "guided"},
                "be quick": {"kind": "quick"},
                "red": {"color": "red"},
            }
        )
        async with await _harness(_subflow_wizard(), extractor) as harness:
            await harness.bot.chat("guide me", _context(HELD))
            await _chat_during(harness, extractor, "red", "be quick")

            assert await _stage(harness, HELD) == "ask_size"
            assert await _stage(harness, OTHER) == "quick"

    async def test_two_turns_at_different_stages_of_one_subflow(self) -> None:
        extractor = HoldingExtractor(
            {
                "guide me": {"kind": "guided"},
                "red": {"color": "red"},
                "blue": {"color": "blue"},
                "large": {"size": "large"},
            }
        )
        async with await _harness(_subflow_wizard(), extractor) as harness:
            await harness.bot.chat("guide me", _context(HELD))
            await harness.bot.chat("guide me", _context(OTHER))
            await harness.bot.chat("blue", _context(OTHER))
            await _chat_during(harness, extractor, "red", "large")

            assert await _stage(harness, HELD) == "ask_size"
            assert await _stage(harness, OTHER) == "finish"

    async def test_a_turn_survives_another_conversation_going_back(self) -> None:
        extractor = HoldingExtractor(
            {"be quick": {"kind": "quick"}, "called bolt": {"label": "bolt"}}
        )
        async with await _harness(_subflow_wizard(), extractor) as harness:
            await harness.bot.chat("be quick", _context(HELD))
            await harness.bot.chat("be quick", _context(OTHER))
            await _chat_during(harness, extractor, "called bolt", "back")

            assert await _stage(harness, HELD) == "finish"
            assert await _stage(harness, OTHER) == "setup"

    async def test_describing_one_state_during_a_turn_does_not_move_the_turn(self) -> None:
        """A status read is not a turn, and must not disturb one."""
        extractor = HoldingExtractor({"I am Alice": {"name": "Alice"}})
        async with await _harness(_branching_wizard(), extractor) as harness:
            strategy = harness.bot.reasoning_strategy
            assert isinstance(strategy, WizardReasoning)
            extractor.hold = "I am Alice"
            held = asyncio.create_task(harness.bot.chat("I am Alice", _context(HELD)))
            await asyncio.wait_for(extractor.holding.wait(), timeout=5)
            strategy.get_wizard_metadata(WizardState(current_stage="bob"))
            extractor.release.set()
            await asyncio.wait_for(held, timeout=5)

            assert await _stage(harness, HELD) == "alice"

    async def test_the_turn_end_event_names_the_turns_own_stage(self) -> None:
        extractor = HoldingExtractor({f"I am {n}": {"name": n} for n in ("Alice", "Bob")})
        seen: list[tuple[str, str]] = []

        async def on_end(event: dict[str, Any]) -> None:
            # Another conversation's turn may run while a hook awaits.
            await asyncio.sleep(0)
            seen.append((event["stage"], event["state"].current_stage))

        async with await _harness(_branching_wizard(), extractor) as harness:
            hooks = WizardHooks()
            hooks.on_turn_end(on_end)
            strategy = harness.bot.reasoning_strategy
            assert isinstance(strategy, WizardReasoning)
            strategy.set_hooks(hooks)
            await _chat_during(harness, extractor, "I am Alice", "I am Bob")

        assert seen == [("bob", "bob"), ("alice", "alice")]


def _reasoning(config: dict[str, Any], **functions: Any) -> WizardReasoning:
    return WizardReasoning(
        wizard_fsm=WizardConfigLoader().load_from_dict(config, custom_functions=functions),
        strict_validation=False,
    )


async def test_no_turn_moves_the_fsms_the_conversations_share() -> None:
    """The rule behind the tests above, over every way a turn can move."""
    extractor = HoldingExtractor(
        {
            "guide me": {"kind": "guided"},
            "red": {"color": "red"},
            "large": {"size": "large"},
            "be quick": {"kind": "quick"},
        }
    )
    async with await _harness(_subflow_wizard(), extractor) as harness:
        strategy = harness.bot.reasoning_strategy
        assert isinstance(strategy, WizardReasoning)
        main = strategy._fsm
        guided = main.get_subflow("guided")
        assert guided is not None

        visited = []
        await harness.greet()
        for message in ("guide me", "red", "back", "restart", "guide me", "red", "large"):
            await harness.chat(message)
            visited.append(harness.wizard_stage)
            assert (main.current_stage, guided.current_stage) == ("setup", "ask_color"), message

        assert visited == [
            "ask_color",
            "ask_size",
            "ask_color",
            "setup",
            "ask_color",
            "ask_size",
            "finish",
        ]


class TestConcurrentSteps:
    async def test_a_step_held_in_a_transform_lands_where_it_was_going(self) -> None:
        """Another conversation steps the same FSM while a transform awaits."""
        holding, release = asyncio.Event(), asyncio.Event()

        async def look_up(data: dict[str, Any], context: Any = None) -> None:
            if data["name"] == "held":
                holding.set()
                await release.wait()
            data["looked_up"] = data["name"]

        config = {
            "name": "lookup",
            "stages": [
                {
                    "name": "start",
                    "is_start": True,
                    "prompt": "Name?",
                    "transitions": [
                        {
                            "target": "held",
                            "condition": "data.get('name') == 'held'",
                            "transform": "look_up",
                        },
                        {
                            "target": "other",
                            "condition": "data.get('name') == 'other'",
                            "transform": "look_up",
                        },
                    ],
                },
                {"name": "held", "is_end": True, "prompt": "h"},
                {"name": "other", "is_end": True, "prompt": "o"},
            ],
        }
        reasoning = _reasoning(config, look_up=look_up)
        held_state, other_state = (WizardState(current_stage="start") for _ in range(2))

        held = asyncio.create_task(reasoning.advance({"name": "held"}, held_state))
        await asyncio.wait_for(holding.wait(), timeout=5)
        await reasoning.advance({"name": "other"}, other_state)
        release.set()
        await asyncio.wait_for(held, timeout=5)

        assert (held_state.current_stage, held_state.data["looked_up"]) == ("held", "held")
        assert (other_state.current_stage, other_state.data["looked_up"]) == ("other", "other")


def _chain(*, condition: str | None = None) -> dict[str, Any]:
    """``start`` -> ``middle`` (advances by itself) -> ``end``."""
    onward: dict[str, Any] = {"target": "end"}
    if condition is not None:
        onward["condition"] = condition
    return {
        "name": "chain",
        "stages": [
            {
                "name": "start",
                "is_start": True,
                "prompt": "Go?",
                "transitions": [{"target": "middle", "condition": "data.get('go')"}],
            },
            {
                "name": "middle",
                "prompt": "Middle",
                "auto_advance": True,
                "response_template": "Passing through",
                "transitions": [onward],
            },
            {"name": "end", "is_end": True, "prompt": "End"},
        ],
    }


class TestStepsOfOneTurn:
    async def test_keys_a_step_is_given_do_not_outlive_it(self) -> None:
        """``_message`` and ``_bank_fn`` are for one step's conditions."""
        reasoning = _reasoning(_chain())
        state = WizardState(current_stage="start")

        await reasoning.advance({"go": True}, state)

        assert state.current_stage == "end"
        assert not {"_message", "_bank_fn"} & state.data.keys()

    async def test_a_stages_own_transforms_run_once_per_visit(self) -> None:
        """Advancing out of a stage does not enter it a second time."""
        entered: list[str] = []

        def note(data: dict[str, Any], context: Any = None) -> dict[str, Any]:
            entered.append("middle")
            return data

        fsm = WizardConfigLoader().load_from_dict(_chain())
        fsm._fsm.fsm.states["middle"].transform_functions.append(note)
        reasoning = WizardReasoning(wizard_fsm=fsm, strict_validation=False)
        state = WizardState(current_stage="start")

        await reasoning.advance({"go": True}, state)

        assert state.current_stage == "end"
        assert entered == ["middle"]

    async def test_a_key_a_transform_removes_is_gone_on_every_turn(self) -> None:
        def use_up(data: dict[str, Any], context: Any = None) -> None:
            data.pop("go")

        config = _chain(condition="data.get('go')")
        config["stages"][1]["auto_advance"] = False
        for stage in config["stages"][:2]:
            stage["transitions"][0]["transform"] = "use_up"
        config["stages"][0]["schema"] = {"type": "object", "properties": {"go": {}}}
        config["stages"][1]["schema"] = {"type": "object", "properties": {"go": {}}}
        extractor = HoldingExtractor({"go on": {"go": "yes"}})
        async with await _harness(
            config, extractor, custom_functions={"use_up": use_up}
        ) as harness:
            for expected in ("middle", "end"):
                await harness.chat("go on")
                assert harness.wizard_stage == expected
                assert "go" not in harness.wizard_data

    async def test_a_transform_that_returns_only_what_it_adds_removes_nothing(self) -> None:
        def add(data: dict[str, Any], context: Any = None) -> dict[str, Any]:
            return {"added": 1}

        config = _chain()
        config["stages"][0]["transitions"][0]["transform"] = "add"
        state = WizardState(current_stage="start")

        await _reasoning(config, add=add).advance({"go": True}, state)

        assert (state.data["go"], state.data["added"]) == (True, 1)

    async def test_a_transform_that_fails_while_auto_advancing_is_reported(self) -> None:
        def fail(data: dict[str, Any], context: Any = None) -> None:
            raise RuntimeError("no such record")

        config = _chain()
        config["stages"][1]["transitions"][0]["transform"] = "fail"
        state = WizardState(current_stage="start")

        await _reasoning(config, fail=fail).advance({"go": True}, state)

        assert state.current_stage == "middle"
        assert "RuntimeError" in state.data["_transform_error"]

    async def test_auto_advance_from_the_start_stage_can_read_a_bank(self) -> None:
        """No step runs before this one, so nothing else supplies ``bank``."""
        config = _chain()
        config["settings"] = {"banks": {"items": {"schema": {"type": "object"}}}}
        config["stages"][0] = {
            "name": "start",
            "is_start": True,
            "prompt": "Go?",
            "auto_advance": True,
            "response_template": "Starting",
            "transitions": [{"target": "middle", "condition": "bank('items').count() == 1"}],
        }
        config["stages"][1]["auto_advance"] = False
        reasoning = _reasoning(config)
        reasoning._banks["items"].add({"name": "bolt"})
        state = WizardState(current_stage="start")

        await reasoning._run_post_transition_lifecycle(state)

        assert state.current_stage == "middle"


@pytest.mark.parametrize(
    "duplicate",
    [
        copy.copy,
        copy.deepcopy,
        dataclasses.replace,
        lambda state: pickle.loads(pickle.dumps(state)),
        lambda state: WizardState(**dataclasses.asdict(state)),
    ],
    ids=["copy", "deepcopy", "replace", "pickle", "asdict"],
)
async def test_a_stepped_state_can_be_copied_without_its_position(
    duplicate: Callable[[WizardState], WizardState],
) -> None:
    """A caller may keep snapshots of a state; the FSM is not part of one."""
    state = WizardState(current_stage="start")
    await _reasoning(_chain()).advance({"go": True}, state)

    copied = duplicate(state)

    assert (copied.current_stage, copied.data) == (state.current_stage, state.data)
    assert copied.fsm_position is None


async def test_a_cancelled_step_leaves_nothing_of_itself_on_the_state() -> None:
    entered = asyncio.Event()

    async def never(data: dict[str, Any], context: Any = None) -> None:
        entered.set()
        await asyncio.Event().wait()

    config = _chain()
    config["stages"][0]["transitions"][0]["transform"] = "never"
    state = WizardState(current_stage="start", data={"go": True})
    step = asyncio.create_task(
        _reasoning(config, never=never)._execute_fsm_step(state, user_message="go")
    )
    await asyncio.wait_for(entered.wait(), timeout=5)
    step.cancel()
    with pytest.raises(asyncio.CancelledError):
        await step

    assert not {"_message", "_bank_fn"} & state.data.keys()
    assert state.fsm_position is None
