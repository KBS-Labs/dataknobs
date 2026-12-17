"""Every registered strategy, used as a wizard stage, replies on the stage's terms.

A wizard stage's reply is made with the stage prompt and the turn's settings,
whatever its ``reasoning:``. Each strategy is a separate place that can drop
them, and the ones that did (``grounded`` could not reply at all, ``hybrid``
replaced the stage prompt with its own) were found one at a time. This guard
asks the question of every strategy in the registry, so a strategy added later
is asked it too.

For each strategy, and for the ``single`` path, on both ``chat`` and
``stream_chat``: the stage replies, and every reply call the provider sees
carries the stage prompt and the turn's ``temperature``. A reply call is one
made with a system prompt. A strategy's auxiliary calls (``grounded`` asking
the model for search queries) send a bare prompt and are not the reply.

With the stage listing a tool and the model calling it: either the call runs
once and the reply is the model's answer after it, or, for a strategy that
declares ``ignores_tools``, the wizard is refused at construction, naming the
stage. Never the one for a strategy that should get the other.

The positive control registers a strategy that drops the stage prompt and
checks that the guard reports it, so a guard that reads nothing cannot pass.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from dataknobs_bots.reasoning.registry import (
    get_registry,
    list_strategies,
    register_strategy,
)
from dataknobs_bots.reasoning.simple import SimpleReasoning
from dataknobs_bots.reasoning.wizard_types import strategy_capabilities
from dataknobs_bots.testing import BotTestHarness, WizardConfigBuilder
from dataknobs_common.exceptions import ConfigurationError
from dataknobs_llm.testing import text_response, tool_call_response
from dataknobs_llm.tools.base import Tool

GOAL = "GOALMARK"
TEMPERATURE = 0.3
REPLY = "stage reply"

#: ``wizard`` is refused as a stage (nested wizards share one manager); the
#: refusal has its own tests.
STAGE_STRATEGIES = sorted({n for n in list_strategies() if n != "wizard"} | {"single"})


def _system_prompt(call: dict[str, Any]) -> str | None:
    for message in call.get("messages") or []:
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
        if role == "system":
            content = (
                message.get("content")
                if isinstance(message, dict)
                else getattr(message, "content", None)
            )
            return str(content)
    return None


async def _problems(reasoning: str, *, stream: bool) -> list[str]:
    """What a stage under ``reasoning`` got wrong, or nothing."""
    config = (
        WizardConfigBuilder("w")
        .stage("talk", is_start=True, prompt=f"Talk about the {GOAL}.", reasoning=reasoning)
        .transition("done", "False")
        .stage("done", is_end=True, prompt="Done.")
        .build()
    )
    async with await BotTestHarness.create(
        wizard_config=config,
        # One response per call a strategy may make; each is the same text,
        # so an auxiliary call spending one does not change the reply.
        main_responses=[text_response(REPLY) for _ in range(4)],
        system_prompt="BASEPROMPT",
    ) as harness:
        if stream:
            reply = "".join(
                [
                    getattr(chunk, "delta", "") or ""
                    async for chunk in harness.bot.stream_chat(
                        "hello", harness.context, temperature=TEMPERATURE
                    )
                ]
            )
        else:
            reply = await harness.bot.chat("hello", harness.context, temperature=TEMPERATURE)

        problems = []
        if reply != REPLY:
            problems.append(f"replied {reply!r}")
        reply_calls = [c for c in harness.provider.calls if _system_prompt(c) is not None]
        if not reply_calls:
            problems.append("made no reply call")
        for index, call in enumerate(reply_calls):
            if GOAL not in (_system_prompt(call) or ""):
                problems.append(f"reply call {index} lacks the stage prompt")
            if call["runtime_config"].temperature != TEMPERATURE:
                problems.append(
                    f"reply call {index} has temperature {call['runtime_config'].temperature}"
                )
        return problems


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream_chat"])
@pytest.mark.parametrize("reasoning", STAGE_STRATEGIES)
async def test_a_stage_replies_with_its_prompt_and_the_turn_s_settings(
    reasoning: str, stream: bool
) -> None:
    assert await _problems(reasoning, stream=stream) == []


def test_the_guard_covers_every_built_in_strategy() -> None:
    """The list above comes from the registry when the file is collected.

    A registry that came up empty would leave only ``single`` to test, and
    the guard would pass while checking none of the strategies it exists
    for.
    """
    assert {"single", "simple", "react", "grounded", "hybrid"} <= set(STAGE_STRATEGIES)


def _ignores_tools(name: str) -> bool:
    capabilities = strategy_capabilities(name)
    return bool(capabilities and capabilities.ignores_tools)


def test_grounded_is_one_that_ignores_tools() -> None:
    """The refusal half below is exercised by at least one built-in."""
    assert _ignores_tools("grounded")


#: Stage config that keeps a strategy from making a model call of its own
#: before the reply (``hybrid`` asks the model for search queries by default),
#: so the script's first response, the tool call, is the reply's.
NO_AUXILIARY_CALLS: dict[str, dict[str, Any]] = {
    "hybrid": {
        "reasoning_config": {
            "grounded": {"intent": {"mode": "static", "include_message_as_query": True}}
        }
    },
}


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


async def _tool_problems(reasoning: str, *, stream: bool) -> list[str]:
    """What a stage under ``reasoning`` did with a tool call, or nothing."""
    config = (
        WizardConfigBuilder("w")
        .stage(
            "talk",
            is_start=True,
            prompt=f"Talk about the {GOAL}.",
            reasoning=reasoning,
            tools=["lookup"],
            **NO_AUXILIARY_CALLS.get(reasoning, {}),
        )
        .transition("done", "False")
        .stage("done", is_end=True, prompt="Done.")
        .build()
    )
    lookup = Lookup()
    async with await BotTestHarness.create(
        wizard_config=config,
        main_responses=[
            tool_call_response("lookup", {"q": "x"}),
            *(text_response(REPLY) for _ in range(3)),
        ],
        tools=[lookup],
    ) as harness:
        if stream:
            reply = "".join(
                [
                    chunk.delta or ""
                    async for chunk in harness.bot.stream_chat("hello", harness.context)
                ]
            )
        else:
            reply = await harness.bot.chat("hello", harness.context)
        problems = []
        if lookup.ran != 1:
            problems.append(f"ran the tool {lookup.ran} times")
        if reply != REPLY:
            problems.append(f"replied {reply!r}")
        return problems


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream_chat"])
@pytest.mark.parametrize("reasoning", STAGE_STRATEGIES)
async def test_a_stage_runs_the_tool_call_in_its_reply_or_is_refused(
    reasoning: str, stream: bool
) -> None:
    """Whoever runs the call (the strategy, or the bot's loop for one that
    does not), it runs once and the reply is the model's answer after it.
    A strategy that never offers tools is refused instead, by name, and only
    such a strategy is.
    """
    if _ignores_tools(reasoning):
        with pytest.raises(ConfigurationError, match="Wizard stage 'talk' lists tools"):
            await _tool_problems(reasoning, stream=stream)
    else:
        assert await _tool_problems(reasoning, stream=stream) == []


class _DropsTheStagePrompt(SimpleReasoning):
    """Replies on the conversation's own system prompt, as hybrid once did."""

    async def generate(self, manager: Any, llm: Any, tools: Any = None, **kwargs: Any) -> Any:
        kwargs.pop("system_prompt_override", None)
        return await super().generate(manager, llm, tools=tools, **kwargs)

    async def stream_generate(
        self, manager: Any, llm: Any, tools: Any = None, **kwargs: Any
    ) -> Any:
        kwargs.pop("system_prompt_override", None)
        async for chunk in super().stream_generate(manager, llm, tools=tools, **kwargs):
            yield chunk


@pytest.fixture
def drops_the_stage_prompt() -> Iterator[str]:
    name = "drops_the_stage_prompt"
    register_strategy(name, _DropsTheStagePrompt, override=True)
    try:
        yield name
    finally:
        get_registry().unregister(name)


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream_chat"])
async def test_the_guard_reports_a_strategy_that_drops_the_stage_prompt(
    drops_the_stage_prompt: str, stream: bool
) -> None:
    problems = await _problems(drops_the_stage_prompt, stream=stream)
    assert problems and all("lacks the stage prompt" in p for p in problems), problems
