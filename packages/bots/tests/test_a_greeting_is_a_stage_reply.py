"""A wizard's greeting is its start stage's reply, made as any turn's is.

``DynaBot.greet`` makes the start stage's reply before the user speaks. It
offers the stage's tools and runs the calls the model makes in it, through the
same loop as a ``chat`` turn; a lifecycle request made in it is applied; a
call the loop leaves pending is answered in the next turn's history; and it
is a turn, so ``on_turn_start`` and ``on_turn_end`` both fire for it.
"""

from __future__ import annotations

from typing import Any

from dataknobs_bots.testing import BotTestHarness, WizardConfigBuilder
from dataknobs_bots.tools.bank_tools import CompleteWizardTool
from dataknobs_llm.testing import text_response, tool_call_response
from dataknobs_llm.tools.base import Tool

GOAL = "GOALMARK"
GREETING = "Hello, I looked it up."


class Lookup(Tool):
    """A tool that counts its runs."""

    def __init__(self) -> None:
        super().__init__(name="lookup", description="Looks a thing up")
        self.ran = 0

    @property
    def schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"q": {"type": "string"}}}

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        self.ran += 1
        return {"found": "it"}


def _wizard(*, tools: list[str]) -> dict[str, Any]:
    return (
        WizardConfigBuilder("w")
        .stage("talk", is_start=True, prompt=f"Greet and talk about the {GOAL}.", tools=tools)
        .transition("done", "False")
        .stage("done", is_end=True, prompt="Done.")
        .build()
    )


def _role(message: Any) -> str | None:
    return message.get("role") if isinstance(message, dict) else getattr(message, "role", None)


def _system_prompt(call: dict[str, Any]) -> str:
    for message in call.get("messages") or []:
        if _role(message) == "system":
            content = (
                message.get("content")
                if isinstance(message, dict)
                else getattr(message, "content", "")
            )
            return str(content)
    return ""


def _tool_names(call: dict[str, Any]) -> list[str]:
    return [getattr(t, "name", None) or t.get("name") for t in call.get("tools") or []]


def _unpaired(call: dict[str, Any]) -> list[str]:
    """Ids of assistant tool calls the history sent in ``call`` never answers."""
    asked: list[str] = []
    answered: set[str] = set()
    for message in call.get("messages") or []:
        if _role(message) == "assistant":
            for tool_call in getattr(message, "tool_calls", None) or []:
                asked.append(tool_call.id)
        elif _role(message) == "tool":
            answered.add(getattr(message, "tool_call_id", None))
    return [tool_id for tool_id in asked if tool_id not in answered]


class TestAGreetingRunsItsStagesTools:
    async def test_the_stage_s_tools_are_offered_and_the_call_runs(self) -> None:
        lookup = Lookup()
        async with await BotTestHarness.create(
            wizard_config=_wizard(tools=["lookup"]),
            main_responses=[tool_call_response("lookup", {"q": "x"}), text_response(GREETING)],
            tools=[lookup],
        ) as harness:
            result = await harness.greet()
            assert result.response == GREETING
            assert lookup.ran == 1
            calls = harness.provider.calls
            assert len(calls) == 2
            assert all(_tool_names(c) == ["lookup"] for c in calls)
            # The re-call is the stage's: its prompt, not the bot's alone.
            assert GOAL in _system_prompt(calls[1])

    async def test_a_stage_listing_no_tools_offers_none(self) -> None:
        """The stage's ``tools:`` list bounds a greeting, as it bounds a turn."""
        async with await BotTestHarness.create(
            wizard_config=_wizard(tools=[]),
            main_responses=[text_response(GREETING)],
            tools=[Lookup()],
        ) as harness:
            await harness.greet()
            assert _tool_names(harness.provider.calls[0]) == []

    async def test_a_call_the_loop_leaves_pending_is_paired_next_turn(self) -> None:
        async with await BotTestHarness.create(
            bot_config={
                "llm": {"provider": "echo", "model": "test"},
                "conversation_storage": {"backend": "memory"},
                # A greeting has no user message: the system prompt is what
                # the conversation holds when the greeting is made.
                "system_prompt": "You are helpful.",
                "max_tool_iterations": 1,
                "reasoning": {"strategy": "wizard", "wizard_config": _wizard(tools=["lookup"])},
            },
            main_responses=[
                tool_call_response("lookup", {"q": "x"}),
                tool_call_response("lookup", {"q": "y"}),
                text_response("Anything else?"),
            ],
            tools=[Lookup()],
        ) as harness:
            await harness.greet()
            await harness.chat("thanks")
            assert _unpaired(harness.provider.calls[-1]) == []

    async def test_complete_wizard_in_a_greeting_completes_it(self) -> None:
        async with await BotTestHarness.create(
            wizard_config=_wizard(tools=["complete_wizard"]),
            main_responses=[
                tool_call_response("complete_wizard", {"summary": "wrapped"}),
                text_response("All done."),
            ],
            tools=[CompleteWizardTool()],
        ) as harness:
            await harness.greet()
            assert harness.wizard_data.get("_completion_summary") == "wrapped"
            state = harness.wizard_state
            assert state is not None and state.get("completed") is True


class TestAGreetingIsATurn:
    async def test_on_turn_start_and_on_turn_end_fire_once_each(self) -> None:
        """Every conversational turn fires one start and one end, a greeting too."""
        async with await BotTestHarness.create(
            wizard_config=_wizard(tools=[]), main_responses=[text_response(GREETING)]
        ) as harness:
            fired: list[tuple[str, str | None]] = []

            async def on_start(event: dict[str, Any]) -> None:
                fired.append(("start", event.get("reason")))

            async def on_end(event: dict[str, Any]) -> None:
                fired.append(("end", event.get("reason")))

            harness.bot.reasoning_strategy.add_turn_start_hook(on_start)
            harness.bot.reasoning_strategy.add_turn_end_hook(on_end)
            await harness.greet()
            assert [kind for kind, _ in fired] == ["start", "end"]
            assert fired[1][1] == "greet"
