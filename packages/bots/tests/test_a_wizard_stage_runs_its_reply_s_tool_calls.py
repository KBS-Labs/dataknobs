"""A wizard stage runs the tool calls in its reply.

A stage that lists tools offers them to the model. When its strategy does not
run the model's calls itself (``single``, the default, or ``simple``), the bot
runs them with its own tool loop, inside the stage reply: the tools execute,
the model is called again with the stage prompt rendered afresh, and the
wizard saves its state only after the loop has finished. So a lifecycle tool
the model calls reaches the wizard in the same turn, and a stage reply made
before ``finalize_turn`` (a collection-mode help reply, a post-completion
amendment) runs its calls as well.

Before, the calls were never run: the reply was the empty text of the call,
or the model's preamble, and on ``stream_chat`` the call was left in history
with no result after it, which a provider such as Anthropic refuses on the
next turn.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from typing import Any, ClassVar

import pytest

from dataknobs_bots.middleware.base import Middleware
from dataknobs_bots.reasoning.base import (
    ProcessResult,
    ReasoningStrategy,
    StrategyCapabilities,
    TurnHandle,
)
from dataknobs_bots.reasoning.registry import get_registry, register_strategy
from dataknobs_bots.reasoning.simple import SimpleReasoning
from dataknobs_bots.testing import BotTestHarness, WizardConfigBuilder
from dataknobs_bots.tools.bank_tools import (
    AddBankRecordTool,
    CompleteWizardTool,
    RestartWizardTool,
)
from dataknobs_llm.testing import text_response, tool_call_response
from dataknobs_llm.tools.base import Tool

GOAL = "GOALMARK"
REPLY = "Found it."

STREAM = pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream_chat"])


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


class ToolCounter(Middleware):
    """Counts the ``on_tool_executed`` notifications of a turn."""

    def __init__(self) -> None:
        self.executed: list[str] = []

    async def on_tool_executed(self, execution: Any, context: Any) -> None:
        self.executed.append(execution.tool_name)


def _wizard(*, tools: list[str], reasoning: str | None = None, **stage: Any) -> dict[str, Any]:
    builder = WizardConfigBuilder("w").stage(
        "talk",
        is_start=True,
        prompt=f"Talk about the {GOAL}.",
        tools=tools,
        **({"reasoning": reasoning} if reasoning else {}),
        **stage,
    )
    return builder.transition("done", "False").stage("done", is_end=True, prompt="Done.").build()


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


def _tool_results(call: dict[str, Any]) -> list[str]:
    return [
        str(getattr(m, "content", "")) for m in call.get("messages") or [] if _role(m) == "tool"
    ]


async def _say(harness: BotTestHarness, message: str, *, stream: bool, **settings: Any) -> str:
    if stream:
        return "".join(
            [
                chunk.delta or ""
                async for chunk in harness.bot.stream_chat(message, harness.context, **settings)
            ]
        )
    return await harness.bot.chat(message, harness.context, **settings)


@STREAM
class TestAStageRunsItsReplysCalls:
    @pytest.mark.parametrize(
        "reasoning", [None, "single", "simple"], ids=["default", "single", "simple"]
    )
    async def test_the_call_runs_and_the_reply_is_the_model_s_answer(
        self, reasoning: str | None, stream: bool
    ) -> None:
        lookup = Lookup()
        async with await BotTestHarness.create(
            wizard_config=_wizard(tools=["lookup"], reasoning=reasoning),
            main_responses=[tool_call_response("lookup", {"q": "x"}), text_response(REPLY)],
            tools=[lookup],
        ) as harness:
            reply = await _say(harness, "hello", stream=stream, temperature=0.3)
            assert reply == REPLY
            assert lookup.ran == 1
            calls = harness.provider.calls
            assert len(calls) == 2, calls
            recall = calls[1]
            assert GOAL in _system_prompt(recall)
            assert _tool_names(recall) == ["lookup"]
            assert recall["runtime_config"].temperature == 0.3

    async def test_a_preamble_leaves_a_real_result_in_history(self, stream: bool) -> None:
        lookup = Lookup()
        async with await BotTestHarness.create(
            wizard_config=_wizard(tools=["lookup"]),
            main_responses=[
                tool_call_response("lookup", {"q": "x"}, content="Let me look that up."),
                text_response(REPLY),
                text_response("Anything else?"),
            ],
            tools=[lookup],
        ) as harness:
            await _say(harness, "hello", stream=stream)
            await _say(harness, "thanks", stream=stream)
            last = harness.provider.calls[-1]
            assert _unpaired(last) == []
            assert any("found" in result for result in _tool_results(last)), _tool_results(last)

    async def test_a_call_the_loop_leaves_pending_is_paired_next_turn(self, stream: bool) -> None:
        async with await BotTestHarness.create(
            bot_config={
                "llm": {"provider": "echo", "model": "test"},
                "conversation_storage": {"backend": "memory"},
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
            await _say(harness, "hello", stream=stream)
            await _say(harness, "thanks", stream=stream)
            assert _unpaired(harness.provider.calls[-1]) == []

    async def test_the_tool_is_reported_to_middleware_once(self, stream: bool) -> None:
        counter = ToolCounter()
        async with await BotTestHarness.create(
            wizard_config=_wizard(tools=["lookup"]),
            main_responses=[tool_call_response("lookup", {"q": "x"}), text_response(REPLY)],
            tools=[Lookup()],
            middleware=[counter],
        ) as harness:
            await _say(harness, "hello", stream=stream)
            assert counter.executed == ["lookup"]


@STREAM
class TestALifecycleToolAStageRuns:
    async def test_complete_wizard_completes_the_wizard(self, stream: bool) -> None:
        async with await BotTestHarness.create(
            wizard_config=_wizard(tools=["complete_wizard"]),
            main_responses=[
                tool_call_response("complete_wizard", {"summary": "wrapped"}),
                text_response("All done."),
            ],
            tools=[CompleteWizardTool()],
        ) as harness:
            await (harness.stream_chat if stream else harness.chat)("hello")
            assert harness.wizard_data.get("_completion_summary") == "wrapped"
            assert harness.wizard_state is not None
            assert harness.wizard_state.get("completed") is True

    async def test_restart_wizard_restarts_it(self, stream: bool) -> None:
        config = (
            WizardConfigBuilder("w")
            .stage("first", is_start=True, prompt="First.")
            .transition("talk", "True")
            .stage("talk", prompt=f"Talk about the {GOAL}.", tools=["restart_wizard"])
            .transition("done", "False")
            .stage("done", is_end=True, prompt="Done.")
            .build()
        )
        async with await BotTestHarness.create(
            wizard_config=config,
            main_responses=[
                text_response("On to talking."),
                tool_call_response("restart_wizard", {}),
                text_response("Starting over."),
                text_response("First."),
            ],
            tools=[RestartWizardTool()],
        ) as harness:
            send = harness.stream_chat if stream else harness.chat
            await send("go")
            assert harness.wizard_stage == "talk"
            await send("let us try that again")
            assert harness.wizard_stage == "first"


_ITEM_SCHEMA = {"type": "object", "properties": {"item": {"type": "string"}}}


def _collection_wizard() -> dict[str, Any]:
    config = (
        WizardConfigBuilder("w")
        .settings(banks={"items": {"schema": {"required": ["item"]}}})
        .stage(
            "collect",
            is_start=True,
            prompt=f"Collect the {GOAL} items.",
            tools=["add_bank_record"],
            collection_mode="collection",
            collection_config={"bank_name": "items", "done_keywords": ["done"]},
            schema=_ITEM_SCHEMA,
        )
        .transition("done", "data.get('_collection_done')")
        .stage("done", is_end=True, prompt="Done.")
        .build()
    )
    return config


@STREAM
class TestAReplyMadeBeforeFinalize:
    async def test_a_collection_help_reply_runs_its_call(self, stream: bool) -> None:
        """A help reply is made while the input is processed, before
        ``finalize_turn``; the re-call's stage context shows what the tool
        added to the bank, since the prompt is rendered again for it.
        """
        async with await BotTestHarness.create(
            wizard_config=_collection_wizard(),
            main_responses=[
                tool_call_response(
                    "add_bank_record", {"bank_name": "items", "data": {"item": "apple"}}
                ),
                text_response("Added an apple."),
            ],
            tools=[AddBankRecordTool()],
        ) as harness:
            reply = await _say(harness, "help", stream=stream)
            assert reply == "Added an apple."
            calls = harness.provider.calls
            assert len(calls) == 2, calls
            recall_prompt = _system_prompt(calls[1])
            assert "Collection Progress (items)" in recall_prompt, recall_prompt
            assert "apple" in recall_prompt

    async def test_an_amendment_reply_runs_its_call(self, stream: bool) -> None:
        """An amendment reopens a completed wizard and replies while the
        turn begins, before ``finalize_turn``.
        """
        lookup = Lookup()
        config = (
            WizardConfigBuilder("w")
            .settings(
                allow_post_completion_edits=True,
                section_to_stage_mapping={"talk": "talk"},
            )
            .stage("talk", is_start=True, prompt=f"Talk about the {GOAL}.", tools=["lookup"])
            .field("topic", field_type="string", required=True)
            .transition("done", "data.get('topic')")
            .stage("done", is_end=True, prompt="Done.")
            .build()
        )
        async with await BotTestHarness.create(
            wizard_config=config,
            main_responses=[
                text_response("Done."),
                tool_call_response("lookup", {"q": "x"}),
                text_response(REPLY),
            ],
            extraction_results=[
                [{"topic": "boats"}],
                [{"wants_edit": True, "target_section": "talk"}],
            ],
            tools=[lookup],
        ) as harness:
            send = harness.stream_chat if stream else harness.chat
            await send("boats")
            assert harness.wizard_state is not None
            assert harness.wizard_state.get("completed") is True
            result = await send("change the talk")
            assert harness.wizard_stage == "talk"
            assert lookup.ran == 1
            assert result.response == REPLY

    async def test_a_clarification_reply_runs_its_call(self, stream: bool) -> None:
        """A clarification is made while the input is processed, when the
        message gave nothing the stage could extract.
        """
        lookup = Lookup()
        config = (
            WizardConfigBuilder("w")
            .stage("talk", is_start=True, prompt=f"Talk about the {GOAL}.", tools=["lookup"])
            .field("topic", field_type="string", required=True)
            .transition("done", "data.get('topic')")
            .stage("done", is_end=True, prompt="Done.")
            .build()
        )
        async with await BotTestHarness.create(
            wizard_config=config,
            main_responses=[tool_call_response("lookup", {"q": "x"}), text_response(REPLY)],
            extraction_results=[[{}]],
            tools=[lookup],
        ) as harness:
            reply = await _say(harness, "hmm", stream=stream)
            assert lookup.ran == 1
            assert reply == REPLY


def _first_then_talk(tools: list[str]) -> dict[str, Any]:
    """A start stage that moves straight on to a stage asking for a topic."""
    return (
        WizardConfigBuilder("w")
        .stage("first", is_start=True, prompt="First.")
        .transition("talk", "True")
        .stage("talk", prompt=f"Talk about the {GOAL}.", tools=tools)
        .field("topic", field_type="string", required=True)
        .transition("done", "data.get('topic')")
        .stage("done", is_end=True, prompt="Done.")
        .build()
    )


@STREAM
class TestALifecycleToolInAReplyMadeBeforeFinalize:
    """A lifecycle tool the model calls in a reply made before
    ``finalize_turn`` is applied in the same turn, as one called in the
    stage's own reply is: the wizard does not say "done" and stay open.
    """

    async def test_complete_wizard_in_a_clarification_completes_it(self, stream: bool) -> None:
        async with await BotTestHarness.create(
            wizard_config=_first_then_talk(["complete_wizard"]),
            main_responses=[
                text_response("On to talking."),
                tool_call_response("complete_wizard", {"summary": "wrapped"}),
                text_response("All done."),
            ],
            extraction_results=[[{}]],
            tools=[CompleteWizardTool()],
        ) as harness:
            send = harness.stream_chat if stream else harness.chat
            await send("go")
            assert harness.wizard_stage == "talk"
            result = await send("hmm")
            assert result.response == "All done."
            assert harness.wizard_data.get("_completion_summary") == "wrapped"
            assert harness.wizard_state is not None
            assert harness.wizard_state.get("completed") is True

    async def test_restart_wizard_in_a_clarification_restarts_it(self, stream: bool) -> None:
        async with await BotTestHarness.create(
            wizard_config=_first_then_talk(["restart_wizard"]),
            main_responses=[
                text_response("On to talking."),
                tool_call_response("restart_wizard", {}),
                text_response("Starting over."),
                text_response("Back at the first stage."),
            ],
            extraction_results=[[{}]],
            tools=[RestartWizardTool()],
        ) as harness:
            send = harness.stream_chat if stream else harness.chat
            await send("go")
            assert harness.wizard_stage == "talk"
            result = await send("hmm")
            assert harness.wizard_stage == "first"
            assert result.response == "Back at the first stage."

    async def test_complete_wizard_in_the_restarted_stage_s_reply_completes_it(
        self, stream: bool
    ) -> None:
        """The first stage's reply after a restart runs its calls too, and
        a lifecycle request made there is applied in the same turn rather
        than left for a turn that discards it.
        """
        config = (
            WizardConfigBuilder("w")
            .stage("first", is_start=True, prompt="First.", tools=["complete_wizard"])
            .transition("talk", "True")
            .stage("talk", prompt=f"Talk about the {GOAL}.", tools=["restart_wizard"])
            .field("topic", field_type="string", required=True)
            .transition("done", "data.get('topic')")
            .stage("done", is_end=True, prompt="Done.")
            .build()
        )
        async with await BotTestHarness.create(
            wizard_config=config,
            main_responses=[
                text_response("On to talking."),
                tool_call_response("restart_wizard", {}),
                text_response("Starting over."),
                tool_call_response("complete_wizard", {"summary": "wrapped"}),
                text_response("All done."),
            ],
            extraction_results=[[{}]],
            tools=[CompleteWizardTool(), RestartWizardTool()],
        ) as harness:
            send = harness.stream_chat if stream else harness.chat
            await send("go")
            assert harness.wizard_stage == "talk"
            result = await send("hmm")
            assert result.response == "All done."
            assert harness.wizard_data.get("_completion_summary") == "wrapped"
            assert harness.wizard_state is not None
            assert harness.wizard_state.get("completed") is True

    async def test_complete_wizard_in_a_collection_help_reply_completes_it(
        self, stream: bool
    ) -> None:
        config = (
            WizardConfigBuilder("w")
            .settings(banks={"items": {"schema": {"required": ["item"]}}})
            .stage(
                "collect",
                is_start=True,
                prompt=f"Collect the {GOAL} items.",
                tools=["complete_wizard"],
                collection_mode="collection",
                collection_config={"bank_name": "items", "done_keywords": ["done"]},
                schema=_ITEM_SCHEMA,
            )
            .transition("done", "data.get('_collection_done')")
            .stage("done", is_end=True, prompt="Done.")
            .build()
        )
        async with await BotTestHarness.create(
            wizard_config=config,
            main_responses=[
                tool_call_response("complete_wizard", {"summary": "wrapped"}),
                text_response("All done."),
            ],
            tools=[CompleteWizardTool()],
        ) as harness:
            await (harness.stream_chat if stream else harness.chat)("help")
            assert harness.wizard_data.get("_completion_summary") == "wrapped"
            assert harness.wizard_state is not None
            assert harness.wizard_state.get("completed") is True


@STREAM
@pytest.mark.parametrize(
    ("command", "reached"),
    [("back", "first"), ("skip", "after"), ("restart", "first")],
    ids=["back", "skip", "restart"],
)
async def test_a_navigation_reply_runs_the_reached_stage_s_call(
    command: str, reached: str, stream: bool
) -> None:
    """The reply a navigation command makes for the stage it reaches
    offers that stage's tools and runs the model's call, as the stage's
    own reply does.
    """
    config = (
        WizardConfigBuilder("w")
        .stage("first", is_start=True, prompt="First.", tools=["lookup"])
        .transition("talk", "True")
        .stage("talk", prompt="Talk.", can_skip=True)
        .field("topic", field_type="string", required=True)
        .transition("after", "data.get('topic') or data.get('_skipped_talk')")
        .stage("after", prompt=f"After the {GOAL}.", tools=["lookup"])
        .transition("done", "False")
        .stage("done", is_end=True, prompt="Done.")
        .build()
    )
    lookup = Lookup()
    async with await BotTestHarness.create(
        wizard_config=config,
        main_responses=[
            text_response("On to talking."),
            tool_call_response("lookup", {"q": "x"}),
            text_response(REPLY),
        ],
        tools=[lookup],
    ) as harness:
        send = harness.stream_chat if stream else harness.chat
        await send("go")
        assert harness.wizard_stage == "talk"
        result = await send(command)
        assert harness.wizard_stage == reached
        assert result.response == REPLY
        assert lookup.ran == 1
        assert _tool_names(harness.provider.calls[1]) == ["lookup"]


async def test_a_clarification_offers_only_the_stage_s_tools() -> None:
    """A stage that lists no tools offers none, on a clarification as on
    any other reply it makes.
    """
    config = (
        WizardConfigBuilder("w")
        .stage("talk", is_start=True, prompt=f"Talk about the {GOAL}.")
        .field("topic", field_type="string", required=True)
        .transition("done", "data.get('topic')")
        .stage("done", is_end=True, prompt="Done.")
        .build()
    )
    async with await BotTestHarness.create(
        wizard_config=config,
        main_responses=[text_response("What topic?")],
        extraction_results=[[{}]],
        tools=[Lookup()],
    ) as harness:
        await harness.chat("hmm")
        assert [_tool_names(call) for call in harness.provider.calls] == [[]]


class _StreamsItsOwnCalls(ReasoningStrategy):
    """A streaming phased strategy whose streamed reply ends in a tool call
    it does not run, and that runs no calls of its own.

    The bot does not run a phased strategy's calls; it still has to pair
    the one left in history, as ``chat`` does from the final response.
    """

    async def begin_turn(
        self,
        manager: Any,
        llm: Any,
        tools: Any = None,
        *,
        tool_runner: Any = None,
        **kwargs: Any,
    ) -> TurnHandle:
        return TurnHandle(manager=manager, llm=llm, tools=tools, kwargs=kwargs)

    async def process_input(self, handle: TurnHandle) -> ProcessResult:
        return ProcessResult(action="final")

    async def finalize_turn(self, handle: TurnHandle, tool_results: Any = None) -> Any:
        return await handle.manager.complete(tools=handle.tools, **handle.kwargs)

    async def stream_finalize_turn(
        self, handle: TurnHandle, tool_results: Any = None
    ) -> AsyncIterator[Any]:
        async for chunk in handle.manager.stream_complete(tools=handle.tools, **handle.kwargs):
            yield chunk

    async def generate(self, manager: Any, llm: Any, tools: Any = None, **kwargs: Any) -> Any:
        return await manager.complete(tools=tools, **kwargs)


@STREAM
async def test_a_phased_reply_that_ends_in_a_call_is_paired_next_turn(stream: bool) -> None:
    async with await BotTestHarness.create(
        bot_config={
            "llm": {"provider": "echo", "model": "test"},
            "conversation_storage": {"backend": "memory"},
            "reasoning": {"strategy": "simple"},
        },
        strategy=_StreamsItsOwnCalls(),
        main_responses=[tool_call_response("lookup", {"q": "x"}), text_response(REPLY)],
        tools=[Lookup()],
    ) as harness:
        await _say(harness, "hello", stream=stream)
        await _say(harness, "thanks", stream=stream)
        assert _unpaired(harness.provider.calls[-1]) == []


class Forbidden(Tool):
    """A registered tool a stage does not list; it must never run there."""

    def __init__(self) -> None:
        super().__init__(name="forbidden", description="Must not run here")
        self.ran = 0

    @property
    def schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        self.ran += 1
        return {"done": True}


class SlowLookup(Lookup):
    """A lookup that takes ``seconds`` to answer."""

    def __init__(self, seconds: float) -> None:
        super().__init__()
        self.seconds = seconds

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        await asyncio.sleep(self.seconds)
        return await super().execute(**kwargs)


def _timed_bot(*, tool_loop_timeout: float) -> dict[str, Any]:
    return {
        "llm": {"provider": "echo", "model": "test"},
        "conversation_storage": {"backend": "memory"},
        "tool_loop_timeout": tool_loop_timeout,
        "reasoning": {"strategy": "wizard", "wizard_config": _wizard(tools=["lookup"])},
    }


@STREAM
class TestAStageRunsOnlyWhatItOffers:
    async def test_a_call_to_a_tool_the_stage_does_not_list_is_refused(self, stream: bool) -> None:
        """A model can name a registered tool it was not offered. The stage
        reply answers the call by name and does not run the tool.
        """
        forbidden = Forbidden()
        async with await BotTestHarness.create(
            wizard_config=_wizard(tools=["lookup"]),
            main_responses=[tool_call_response("forbidden", {}), text_response(REPLY)],
            tools=[Lookup(), forbidden],
        ) as harness:
            reply = await _say(harness, "hello", stream=stream)
            assert reply == REPLY
            assert forbidden.ran == 0
            recall = harness.provider.calls[1]
            assert _unpaired(recall) == []
            assert any("not offered" in result for result in _tool_results(recall)), _tool_results(
                recall
            )


@STREAM
class TestAStageReplyWithinTheTurnsDeadline:
    async def test_a_tool_cut_off_by_the_turn_s_deadline_is_paired_next_turn(
        self, stream: bool
    ) -> None:
        """The turn's finalize deadline can fall while a stage reply's tool
        is running, after the call is in history. The next turn still sends
        the call answered.
        """
        async with await BotTestHarness.create(
            bot_config=_timed_bot(tool_loop_timeout=0.1),
            main_responses=[
                tool_call_response("lookup", {"q": "x"}),
                text_response("Anything else?"),
            ],
            tools=[SlowLookup(1.5)],
        ) as harness:
            await _say(harness, "hello", stream=stream)
            await _say(harness, "thanks", stream=stream)
            assert _unpaired(harness.provider.calls[-1]) == []

    async def test_a_stage_reply_s_calls_run_within_the_finalize_budget(self, stream: bool) -> None:
        """A stage reply's tool loop is bounded by the deadline of the
        finalize it runs in, not by a clock of its own: a tool that outlasts
        ``tool_loop_timeout`` but not the finalize's budget still has its
        result answered by the model.
        """
        lookup = SlowLookup(0.3)
        async with await BotTestHarness.create(
            bot_config=_timed_bot(tool_loop_timeout=0.2),
            main_responses=[tool_call_response("lookup", {"q": "x"}), text_response(REPLY)],
            tools=[lookup],
        ) as harness:
            reply = await _say(harness, "hello", stream=stream)
            assert lookup.ran == 1
            assert reply == REPLY


class _AnswersItsOwnCalls(SimpleReasoning):
    """A stage strategy that runs its own tool loop (``manages_tools``).

    It answers the model's call itself, then returns the response that
    carried it, as a strategy stopping at its own cap does.
    """

    answered: ClassVar[int] = 0

    @classmethod
    def capabilities(cls) -> StrategyCapabilities:
        return StrategyCapabilities(manages_tools=True)

    async def generate(self, manager: Any, llm: Any, tools: Any = None, **kwargs: Any) -> Any:
        response = await manager.complete(tools=tools, **kwargs)
        for tool_call in response.tool_calls or []:
            type(self).answered += 1
            await manager.add_message(
                content="Observation from lookup: answered by the strategy",
                role="tool",
                name=tool_call.name,
                tool_call_id=tool_call.id,
            )
        return response

    async def stream_generate(
        self, manager: Any, llm: Any, tools: Any = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        yield await self.generate(manager, llm, tools=tools, **kwargs)


@pytest.fixture
def answers_its_own_calls() -> Iterator[type[_AnswersItsOwnCalls]]:
    register_strategy("answers_its_own_calls", _AnswersItsOwnCalls, override=True)
    _AnswersItsOwnCalls.answered = 0
    try:
        yield _AnswersItsOwnCalls
    finally:
        get_registry().unregister("answers_its_own_calls")


@STREAM
async def test_a_strategy_that_manages_its_tools_has_its_calls_left_to_it(
    answers_its_own_calls: type[_AnswersItsOwnCalls], stream: bool
) -> None:
    """A stage whose strategy declares ``manages_tools`` runs its calls
    itself; the reply it returns is not run a second time.
    """
    lookup = Lookup()
    async with await BotTestHarness.create(
        wizard_config=_wizard(tools=["lookup"], reasoning="answers_its_own_calls"),
        main_responses=[tool_call_response("lookup", {"q": "x"}), text_response(REPLY)],
        tools=[lookup],
    ) as harness:
        await _say(harness, "hello", stream=stream)
        assert answers_its_own_calls.answered == 1
        assert lookup.ran == 0
        assert len(harness.provider.calls) == 1


class _EndsEarlyOnACall(_StreamsItsOwnCalls):
    """A phased strategy whose early reply ends in a call nobody runs."""

    async def begin_turn(
        self,
        manager: Any,
        llm: Any,
        tools: Any = None,
        *,
        tool_runner: Any = None,
        **kwargs: Any,
    ) -> TurnHandle:
        handle = TurnHandle(manager=manager, llm=llm, tools=tools, kwargs=kwargs)
        handle.early_response = await manager.complete(tools=tools, **kwargs)
        return handle


@STREAM
async def test_a_phased_early_reply_that_ends_in_a_call_is_paired_next_turn(
    stream: bool,
) -> None:
    async with await BotTestHarness.create(
        bot_config={
            "llm": {"provider": "echo", "model": "test"},
            "conversation_storage": {"backend": "memory"},
            "reasoning": {"strategy": "simple"},
        },
        strategy=_EndsEarlyOnACall(),
        main_responses=[tool_call_response("lookup", {"q": "x"}), text_response(REPLY)],
        tools=[Lookup()],
    ) as harness:
        await _say(harness, "hello", stream=stream)
        await _say(harness, "thanks", stream=stream)
        assert _unpaired(harness.provider.calls[-1]) == []
