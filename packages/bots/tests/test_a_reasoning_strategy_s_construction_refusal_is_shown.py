"""A refusal a reasoning strategy writes while it is built reaches the bot's caller.

``DynaBot.from_config`` builds its reasoning strategy through the strategy
registry, which bounds whatever a factory raises to its type name, because a
factory's text can carry what it was handed (a connection URL). A refusal
dataknobs wrote names only what the config's author wrote, so it is shown as
itself: the setting, the stage and the remedy. An error a consumer's factory
raises stays bounded, as from the other subsystem factories.
"""

from __future__ import annotations

from typing import Any

import pytest

from dataknobs_bots.reasoning.registry import get_registry
from dataknobs_bots.testing import BotTestHarness, WizardConfigBuilder
from dataknobs_common.exceptions import ConfigurationError, OperationError
from dataknobs_llm.tools.base import Tool


class Lookup(Tool):
    def __init__(self) -> None:
        super().__init__(name="lookup", description="Looks a thing up")

    @property
    def schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        return {}


def _bot_config(reasoning: dict[str, Any]) -> dict[str, Any]:
    return {
        "llm": {"provider": "echo", "model": "test"},
        "conversation_storage": {"backend": "memory"},
        "reasoning": reasoning,
    }


def _wizard(**stage: Any) -> dict[str, Any]:
    return (
        WizardConfigBuilder("w")
        .stage("answer", is_start=True, prompt="Answer.", **stage)
        .transition("done", "False")
        .stage("done", is_end=True, prompt="Done.")
        .build()
    )


async def _build(bot_config: dict[str, Any], **kwargs: Any) -> None:
    async with await BotTestHarness.create(bot_config=bot_config, **kwargs):
        pass


class TestAWizardsRefusalIsShownAsItself:
    async def test_a_stage_listing_tools_its_strategy_ignores(self) -> None:
        config = _bot_config(
            {"strategy": "wizard", "wizard_config": _wizard(reasoning="grounded", tools=["lookup"])}
        )
        with pytest.raises(ConfigurationError) as raised:
            await _build(config, tools=[Lookup()])
        assert not isinstance(raised.value, OperationError)
        assert "Wizard stage 'answer' lists tools" in str(raised.value)

    async def test_banks_with_an_artifact(self) -> None:
        wizard = _wizard()
        wizard["settings"] = {
            "banks": {"x": {"schema": {"type": "object"}}},
            "artifact": {"name": "x", "sections": {}},
        }
        with pytest.raises(
            ConfigurationError, match="Cannot configure both 'banks' and 'artifact'"
        ):
            await _build(_bot_config({"strategy": "wizard", "wizard_config": wizard}))

    async def test_a_wizard_with_no_config(self) -> None:
        with pytest.raises(ValueError, match="wizard_config is required"):
            await _build(_bot_config({"strategy": "wizard"}))

    async def test_a_wizard_with_no_stages(self) -> None:
        with pytest.raises(ValueError, match="must have 'stages'"):
            await _build(_bot_config({"strategy": "wizard", "wizard_config": {"name": "w"}}))

    async def test_a_wizard_with_an_empty_stage_list(self) -> None:
        with pytest.raises(ValueError, match="must have at least one stage"):
            await _build(
                _bot_config({"strategy": "wizard", "wizard_config": {"name": "w", "stages": []}})
            )

    async def test_a_transition_with_no_target(self) -> None:
        wizard = _wizard()
        wizard["stages"][0]["transitions"] = [{"condition": "True"}]
        with pytest.raises(ValueError, match="Transition in stage 'answer' missing 'target'"):
            await _build(_bot_config({"strategy": "wizard", "wizard_config": wizard}))


class TestAFactorysOwnErrorStaysBounded:
    async def test_its_words_are_not_shown(self) -> None:
        secret = "postgres://user:pw@db.internal/prod"

        def factory(config: Any, **_: Any) -> Any:
            raise ConfigurationError(f"cannot reach {secret}")

        get_registry().register("leaky_strategy", factory)
        try:
            with pytest.raises(ConfigurationError) as raised:
                await _build(_bot_config({"strategy": "leaky_strategy"}))
        finally:
            get_registry().unregister("leaky_strategy")
        assert secret not in str(raised.value)
        assert str(raised.value) == (
            "Failed to create reasoning strategy 'leaky_strategy' (ConfigurationError)"
        )
