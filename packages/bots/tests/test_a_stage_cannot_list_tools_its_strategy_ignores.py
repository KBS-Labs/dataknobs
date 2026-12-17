"""A wizard stage cannot list tools under a strategy that never offers them.

A ``grounded`` stage replies from what it retrieves and never offers the model
the tools it is given, so a stage that lists ``tools:`` under it would have
them silently unused. Such a stage is refused by name: at wizard
construction, for a strategy registered by then, or at the stage's first
reply, for one registered later. A strategy declares it with
``StrategyCapabilities.ignores_tools``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from dataknobs_bots.reasoning.base import StrategyCapabilities
from dataknobs_bots.reasoning.registry import get_registry, register_strategy
from dataknobs_bots.reasoning.simple import SimpleReasoning
from dataknobs_bots.testing import BotTestHarness, WizardConfigBuilder
from dataknobs_common.exceptions import ConfigurationError
from dataknobs_llm.testing import text_response
from dataknobs_llm.tools.base import Tool


class Lookup(Tool):
    def __init__(self) -> None:
        super().__init__(name="lookup", description="Looks a thing up")

    @property
    def schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"q": {"type": "string"}}}

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        return {"found": "it"}


def _wizard(*, tools: list[str] | None, reasoning: str | None, **settings: Any) -> dict[str, Any]:
    stage: dict[str, Any] = {"prompt": "Answer from the documents."}
    if tools is not None:
        stage["tools"] = tools
    if reasoning is not None:
        stage["reasoning"] = reasoning
    builder = WizardConfigBuilder("w")
    if settings:
        builder = builder.settings(**settings)
    return (
        builder.stage("answer", is_start=True, **stage)
        .transition("done", "False")
        .stage("done", is_end=True, prompt="Done.")
        .build()
    )


class TestAtConstruction:
    async def test_a_grounded_stage_listing_tools_is_refused(self) -> None:
        with pytest.raises(ConfigurationError) as raised:
            async with await BotTestHarness.create(
                wizard_config=_wizard(tools=["lookup"], reasoning="grounded"),
                tools=[Lookup()],
            ):
                pass
        message = str(raised.value)
        assert "'answer'" in message and "grounded" in message
        # It says what would offer them.
        assert "hybrid" in message and "react" in message

    async def test_the_wizard_default_is_judged_for_a_stage_that_lists_tools(self) -> None:
        with pytest.raises(ConfigurationError, match="'answer'"):
            async with await BotTestHarness.create(
                wizard_config=_wizard(tools=["lookup"], reasoning=None, tool_reasoning="grounded"),
                tools=[Lookup()],
            ):
                pass

    @pytest.mark.parametrize("reasoning", ["grounded", None], ids=["named", "wizard-default"])
    async def test_a_subflow_stage_listing_tools_is_refused(self, reasoning: str | None) -> None:
        """A subflow's stages are the wizard's too, and are judged when it is built."""
        sub_stage: dict[str, Any] = {"prompt": "Look it up.", "tools": ["lookup"]}
        if reasoning is not None:
            sub_stage["reasoning"] = reasoning
        subflow = (
            WizardConfigBuilder("research")
            .stage("dig", is_start=True, **sub_stage)
            .transition("back", "False")
            .stage("back", is_end=True, prompt="Back.")
            .build()
        )
        builder = WizardConfigBuilder("w")
        if reasoning is None:
            builder = builder.settings(tool_reasoning="grounded")
        wizard = (
            builder.stage("answer", is_start=True, prompt="Answer.")
            .transition("done", "False", subflow_network="research", return_stage="done")
            .stage("done", is_end=True, prompt="Done.")
            .subflow("research", subflow)
            .build()
        )
        with pytest.raises(ConfigurationError, match="'dig'"):
            async with await BotTestHarness.create(wizard_config=wizard, tools=[Lookup()]):
                pass

    @pytest.mark.parametrize("tools", [None, []], ids=["no-tools-key", "empty-tools"])
    async def test_a_grounded_stage_listing_none_is_accepted(self, tools: list[str] | None) -> None:
        async with await BotTestHarness.create(
            wizard_config=_wizard(tools=tools, reasoning="grounded"),
            main_responses=[text_response("ok") for _ in range(3)],
        ) as harness:
            assert harness.bot.reasoning_strategy is not None

    async def test_a_stage_listing_tools_under_a_strategy_that_offers_them_is_accepted(
        self,
    ) -> None:
        async with await BotTestHarness.create(
            wizard_config=_wizard(tools=["lookup"], reasoning="hybrid"),
            tools=[Lookup()],
        ) as harness:
            assert harness.bot.reasoning_strategy is not None


class _IgnoresTools(SimpleReasoning):
    """A strategy that declares it never offers its tools."""

    @classmethod
    def capabilities(cls) -> StrategyCapabilities:
        return StrategyCapabilities(ignores_tools=True)


@pytest.fixture
def ignores_tools_later() -> Iterator[str]:
    """A name registered only after the wizard is built."""
    name = "ignores_tools_later"
    yield name
    get_registry().unregister(name)


class TestAtTheFirstReply:
    async def test_a_strategy_registered_after_construction_is_refused(
        self, ignores_tools_later: str
    ) -> None:
        async with await BotTestHarness.create(
            wizard_config=_wizard(tools=["lookup"], reasoning=ignores_tools_later),
            main_responses=[text_response("ok")],
            tools=[Lookup()],
        ) as harness:
            register_strategy(ignores_tools_later, _IgnoresTools, override=True)
            with pytest.raises(ConfigurationError, match="'answer'"):
                await harness.chat("hello")
            assert harness.provider.calls == []

    def test_grounded_declares_it(self) -> None:
        from dataknobs_bots.reasoning.grounded import GroundedReasoning

        assert GroundedReasoning.capabilities().ignores_tools is True
