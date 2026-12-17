"""A DynaBot sends the generation settings a caller or its configuration set, and no others.

An unset ``temperature`` or ``max_tokens`` is left to the provider: its own
configuration, or its vendor's default. A bot does not fill one in. Every LLM
call a turn makes carries the same settings, including a tool-loop re-call, and
``temperature=0`` is a setting rather than an absence.

Read through Echo's call record, whose ``runtime_config`` is the config the call
resolved to after its overrides and keywords were applied, as on any provider.
"""

from __future__ import annotations

from typing import Any

import pytest

from dataknobs_bots.testing import BotTestHarness
from dataknobs_common.exceptions import ValidationError
from dataknobs_llm.testing import text_response, tool_call_response
from dataknobs_llm.tools.base import Tool

STRATEGIES = [None, "simple", "react"]


class _LookupTool(Tool):
    def __init__(self) -> None:
        super().__init__(name="lookup", description="Looks something up")

    @property
    def schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"q": {"type": "string"}}}

    async def execute(self, **kwargs: Any) -> Any:
        return {"found": "it"}


def _config(strategy: str | None, **llm: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "llm": {"provider": "echo", "model": "test", **llm},
        "conversation_storage": {"backend": "memory"},
    }
    if strategy is not None:
        config["reasoning"] = {"strategy": strategy}
    return config


async def _turn(harness: BotTestHarness, *, stream: bool, **kwargs: Any) -> None:
    if stream:
        async for _ in harness.bot.stream_chat("hi", harness.context, **kwargs):
            pass
    else:
        await harness.bot.chat("hi", harness.context, **kwargs)


def _settings(harness: BotTestHarness) -> list[tuple[Any, Any]]:
    calls = harness.provider.calls
    assert calls, "the provider was not called"
    return [(c["runtime_config"].temperature, c["runtime_config"].max_tokens) for c in calls]


class TestNothingIsSentThatNobodySet:
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("strategy", STRATEGIES)
    async def test_an_unset_temperature_and_budget_are_left_to_the_provider(
        self, strategy: str | None, stream: bool
    ) -> None:
        async with await BotTestHarness.create(
            bot_config=_config(strategy), main_responses=["ok"]
        ) as harness:
            await _turn(harness, stream=stream)
            assert _settings(harness) == [(None, None)]
            kwargs = harness.provider.get_last_call()["kwargs"]  # type: ignore[index]
            assert "temperature" not in kwargs and "max_tokens" not in kwargs

    async def test_what_the_configuration_sets_is_sent(self) -> None:
        async with await BotTestHarness.create(
            bot_config=_config("simple", temperature=0.4, max_tokens=64),
            main_responses=["ok"],
        ) as harness:
            await _turn(harness, stream=False)
            assert _settings(harness) == [(0.4, 64)]


class TestACallersSettingIsApplied:
    @pytest.mark.parametrize("temperature", [0.2, 0])
    @pytest.mark.parametrize("strategy", STRATEGIES)
    async def test_including_zero(self, strategy: str | None, temperature: float) -> None:
        async with await BotTestHarness.create(
            bot_config=_config(strategy, temperature=0.9), main_responses=["ok"]
        ) as harness:
            await _turn(harness, stream=False, temperature=temperature, max_tokens=32)
            assert _settings(harness) == [(temperature, 32)]

    async def test_an_override_beats_the_configured_default(self) -> None:
        async with await BotTestHarness.create(
            bot_config=_config("simple", temperature=0.9), main_responses=["ok"]
        ) as harness:
            await _turn(harness, stream=True, llm_config_overrides={"temperature": 0.1})
            assert _settings(harness) == [(0.1, None)]

    async def test_an_argument_and_an_override_that_disagree_are_refused(self) -> None:
        async with await BotTestHarness.create(
            bot_config=_config("simple"), main_responses=["ok"]
        ) as harness:
            with pytest.raises(ValidationError, match="temperature"):
                await _turn(
                    harness,
                    stream=False,
                    temperature=0.2,
                    llm_config_overrides={"temperature": 0.5},
                )


class TestEveryCallOfATurnCarriesTheSameSettings:
    @pytest.mark.parametrize("stream", [False, True])
    async def test_the_tool_loop_re_call(self, stream: bool) -> None:
        async with await BotTestHarness.create(
            bot_config=_config("simple"),
            main_responses=[
                tool_call_response("lookup", {"q": "x"}),
                text_response("done"),
            ],
            tools=[_LookupTool()],
        ) as harness:
            await _turn(harness, stream=stream, temperature=0.2)
            assert _settings(harness) == [(0.2, None), (0.2, None)]
