"""A DynaBot sends the generation settings a caller or its configuration set, and no others.

An unset ``temperature`` or ``max_tokens`` is left to the provider: its own
configuration, or its vendor's default. A bot does not fill one in. Every LLM
call that produces a turn's reply carries the same settings, on every strategy:
a tool-loop re-call, each of a wizard's reply kinds, and a wizard stage's own
strategy. ``temperature=0`` is a setting rather than an absence. A caller's
other keywords travel with them.

Read through Echo's call record, whose ``runtime_config`` is the config the call
resolved to after its overrides and keywords were applied, as on any provider.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from dataknobs_bots.middleware.base import Middleware
from dataknobs_bots.testing import BotTestHarness, WizardConfigBuilder
from dataknobs_common.exceptions import ValidationError
from dataknobs_llm.testing import text_response, tool_call_response
from dataknobs_llm.tools.base import Tool

STRATEGIES = [None, "simple", "react", "wizard"]


class _LookupTool(Tool):
    def __init__(self) -> None:
        super().__init__(name="lookup", description="Looks something up")

    @property
    def schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"q": {"type": "string"}}}

    async def execute(self, **kwargs: Any) -> Any:
        return {"found": "it"}


class _HookRecorder(Middleware):
    """Records the name of every hook the bot calls, in order."""

    def __init__(self) -> None:
        self.hooks: list[str] = []

    async def on_turn_start(self, turn: Any) -> str | None:
        self.hooks.append("on_turn_start")
        return None

    async def before_message(self, message: str, context: Any) -> None:
        self.hooks.append("before_message")

    async def on_error(self, error: Exception, message: str, context: Any) -> None:
        self.hooks.append("on_error")

    async def finally_turn(self, turn: Any) -> None:
        self.hooks.append("finally_turn")


def _config(strategy: str | None, **llm: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "llm": {"provider": "echo", "model": "test", **llm},
        "conversation_storage": {"backend": "memory"},
    }
    if strategy == "wizard":
        config["reasoning"] = {"strategy": "wizard", "wizard_config": _TALK_WIZARD}
    elif strategy is not None:
        config["reasoning"] = {"strategy": strategy}
    return config


# One open stage: every turn is a stage reply, with no extraction.
_TALK_WIZARD = (
    WizardConfigBuilder("talk")
    .stage("talk", is_start=True, prompt="Talk with the user.")
    .transition("done", "False")
    .stage("done", is_end=True, prompt="Done.")
    .build()
)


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

    @pytest.mark.parametrize("stream", [False, True])
    async def test_by_the_provider_s_config_not_as_an_override(self, stream: bool) -> None:
        """The provider was built from the same ``llm`` section, so it already has them.

        Re-sending them as per-call overrides changes no request, but fires the
        override callbacks and records an override on every turn. The harness
        builds its provider from ``main_llm_config``, so the settings go there
        too, as ``from_config`` builds the provider from the ``llm`` section.
        """
        settings = {"temperature": 0.4, "max_tokens": 64}
        async with await BotTestHarness.create(
            bot_config=_config("simple", **settings),
            main_llm_config=settings,
            main_responses=["ok"],
        ) as harness:
            await _turn(harness, stream=stream)
            overrides = harness.provider.calls[-1]["config_overrides"] or {}
            assert "temperature" not in overrides and "max_tokens" not in overrides
            assert _settings(harness) == [(0.4, 64)]

    async def test_a_bot_default_the_provider_lacks_is_sent(self) -> None:
        async with await BotTestHarness.create(
            bot_config=_config("simple", temperature=0.4), main_responses=["ok"]
        ) as harness:
            harness.bot.default_temperature = 0.8
            await _turn(harness, stream=False)
            assert _settings(harness) == [(0.8, None)]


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


class TestARefusedSettingWritesNothing:
    @pytest.mark.parametrize("stream", [False, True])
    async def test_the_user_s_message_is_not_added_to_the_conversation(self, stream: bool) -> None:
        """The settings are judged before the turn touches the conversation.

        A refused turn otherwise leaves the user's message in the history with no
        reply, and the next turn sends it to the model as if it had been answered.
        """
        async with await BotTestHarness.create(
            bot_config=_config("simple"), main_responses=["ok"]
        ) as harness:
            with pytest.raises(ValidationError, match="temperature"):
                await _turn(
                    harness,
                    stream=stream,
                    temperature=0.2,
                    llm_config_overrides={"temperature": 0.5},
                )
            assert harness.provider.calls == []
            await harness.bot.chat("again", harness.context)
            sent = [m.content for m in harness.provider.get_last_call()["messages"]]  # type: ignore[index]
            assert "hi" not in sent and "again" in sent

    @pytest.mark.parametrize(
        "refused",
        [
            {"temperature": 0.2, "llm_config_overrides": {"temperature": 0.5}},
            {"metadata": {"k": "v"}},
        ],
        ids=["conflicting-fields", "reserved-keyword"],
    )
    @pytest.mark.parametrize("stream", [False, True])
    async def test_no_middleware_hears_of_it(self, stream: bool, refused: dict[str, Any]) -> None:
        """A refused setting is an error in the call, not in a turn.

        It is raised before any middleware runs, so no middleware sees an
        ``on_error`` or a ``finally_turn`` for a turn whose ``on_turn_start``
        it never saw.
        """
        recorder = _HookRecorder()
        async with await BotTestHarness.create(
            bot_config=_config("simple"), main_responses=["ok"], middleware=[recorder]
        ) as harness:
            with pytest.raises(ValidationError):
                await _turn(harness, stream=stream, **refused)
            assert recorder.hooks == []
            await _turn(harness, stream=stream)
            assert recorder.hooks[0] == "on_turn_start"
            assert recorder.hooks[-1] == "finally_turn"


class TestACallersKeyword:
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("strategy", [s for s in STRATEGIES if s != "wizard"])
    async def test_reaches_every_call_of_the_turn(self, strategy: str | None, stream: bool) -> None:
        """The first call and the call after a tool result both carry it.

        A wizard stage runs a tool loop only through a stage strategy, which
        :class:`TestEveryReplyOfAWizardCarriesThem` covers with a ReAct stage.
        """
        async with await BotTestHarness.create(
            bot_config=_config(strategy),
            main_responses=[
                tool_call_response("lookup", {"q": "x"}),
                text_response("done"),
            ],
            tools=[_LookupTool()],
        ) as harness:
            await _turn(harness, stream=stream, seed=7)
            seeds = [c["runtime_config"].seed for c in harness.provider.calls]
            assert seeds == [7, 7]

    @pytest.mark.parametrize("stream", [False, True])
    async def test_one_the_provider_cannot_send_is_refused_by_name(self, stream: bool) -> None:
        async with await BotTestHarness.create(
            bot_config=_config("simple"), main_responses=["ok"]
        ) as harness:
            with pytest.raises(ValidationError, match="cannot send n"):
                await _turn(harness, stream=stream, n=2)

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize(
        "name",
        [
            "metadata",
            "tools",
            "branch_name",
            "system_prompt_override",
            "manager",
            "llm",
            "tool_runner",
            "initial_context",
        ],
    )
    async def test_one_naming_a_parameter_of_the_turn_s_own_calls_is_refused(
        self, name: str, stream: bool
    ) -> None:
        """It would collide with an argument the bot passes, so it cannot reach a provider."""
        async with await BotTestHarness.create(
            bot_config=_config("simple"), main_responses=["ok"]
        ) as harness:
            with pytest.raises(ValidationError, match=name):
                await _turn(harness, stream=stream, **{name: "x"})
            assert harness.provider.calls == []

    async def test_metadata_says_where_it_goes(self) -> None:
        async with await BotTestHarness.create(
            bot_config=_config("simple"), main_responses=["ok"]
        ) as harness:
            with pytest.raises(ValidationError, match="stores it on the conversation"):
                await _turn(harness, stream=False, metadata={"user_id": "u"})


def _stage(name: str, **stage: Any) -> dict[str, Any]:
    return {"name": name, "prompt": f"{name} stage.", **stage}


def _wizard(*stages: dict[str, Any]) -> dict[str, Any]:
    return {"name": "settings", "version": "1.0", "stages": list(stages)}


_NAME_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}


class TestEveryReplyOfAWizardCarriesThem:
    """Each kind of reply a wizard can give is made with the turn's settings."""

    _SETTINGS: ClassVar[dict[str, Any]] = {"temperature": 0.2, "max_tokens": 33, "seed": 7}

    @staticmethod
    def _carried(harness: BotTestHarness) -> list[tuple[Any, Any, Any]]:
        calls = harness.provider.calls
        assert calls, "the provider was not called"
        configs = [c["runtime_config"] for c in calls]
        return [(c.temperature, c.max_tokens, c.seed) for c in configs]

    async def _reply(self, harness: BotTestHarness, message: str, *, stream: bool) -> None:
        if stream:
            await harness.stream_chat(message, **self._SETTINGS)
        else:
            await harness.chat(message, **self._SETTINGS)

    @pytest.mark.parametrize("stream", [False, True])
    async def test_a_stage_reply(self, stream: bool) -> None:
        config = _wizard(_stage("talk", is_start=True), _stage("done", is_end=True))
        async with await BotTestHarness.create(
            wizard_config=config, main_responses=["ok"]
        ) as harness:
            await self._reply(harness, "hi", stream=stream)
            assert self._carried(harness) == [(0.2, 33, 7)]

    async def test_a_help_reply(self) -> None:
        config = _wizard(
            _stage(
                "collect",
                is_start=True,
                is_end=True,
                collection_mode="collection",
                collection_config={"bank_name": "items", "done_keywords": ["done"]},
                schema={"type": "object", "properties": {"item": {"type": "string"}}},
            )
        )
        async with await BotTestHarness.create(
            wizard_config=config, main_responses=["Here is some help."]
        ) as harness:
            await self._reply(harness, "help", stream=False)
            assert self._carried(harness) == [(0.2, 33, 7)]

    @pytest.mark.parametrize("message", ["back", "skip"])
    async def test_a_reply_that_the_wizard_cannot_go_there(self, message: str) -> None:
        """At the first stage there is nothing to go back to; a required stage cannot be skipped."""
        config = _wizard(
            _stage("gather", is_start=True, schema=_NAME_SCHEMA, can_skip=False),
            _stage("done", is_end=True),
        )
        async with await BotTestHarness.create(
            wizard_config=config, main_responses=["I can't do that."]
        ) as harness:
            await self._reply(harness, message, stream=False)
            assert self._carried(harness) == [(0.2, 33, 7)]

    async def test_a_clarification_reply(self) -> None:
        config = _wizard(
            _stage("gather", is_start=True, schema=_NAME_SCHEMA),
            _stage("done", is_end=True),
        )
        async with await BotTestHarness.create(
            wizard_config=config,
            main_responses=["What is your name?"],
            extraction_results=[[{}]],
        ) as harness:
            await self._reply(harness, "hmm", stream=False)
            assert harness.wizard_stage == "gather"
            assert self._carried(harness) == [(0.2, 33, 7)]

    @pytest.mark.parametrize("stream", [False, True])
    async def test_every_call_of_a_stage_s_own_strategy(self, stream: bool) -> None:
        config = (
            WizardConfigBuilder("react-stage")
            .stage(
                "look",
                is_start=True,
                prompt="Look it up.",
                reasoning="react",
                max_iterations=3,
                tools=["lookup"],
            )
            .transition("done", "False")
            .stage("done", is_end=True, prompt="Done.")
            .build()
        )
        async with await BotTestHarness.create(
            wizard_config=config,
            main_responses=[tool_call_response("lookup", {"q": "x"}), text_response("found")],
            tools=[_LookupTool()],
        ) as harness:
            await self._reply(harness, "find it", stream=stream)
            assert self._carried(harness) == [(0.2, 33, 7), (0.2, 33, 7)]

    async def test_they_are_not_stored_with_the_wizard_s_state(self) -> None:
        """They belong to one turn: the next turn without them carries none."""
        config = _wizard(_stage("talk", is_start=True), _stage("done", is_end=True))
        async with await BotTestHarness.create(
            wizard_config=config, main_responses=["one", "two"]
        ) as harness:
            await self._reply(harness, "hi", stream=False)
            assert harness.wizard_state is not None
            assert "call_settings" not in harness.wizard_state
            await harness.chat("again")
            assert self._carried(harness)[-1] == (None, None, None)


#: A greeting has no user message, so the conversation must hold a system prompt.
_GREETING_CONFIG = {**_config("wizard"), "system_prompt": "You are helpful."}


class TestAGreetingIsMadeWithThem:
    """``greet()`` takes ``chat``'s settings and sends the bot's defaults.

    A greeting is the start stage's reply, made before the user speaks; the
    same settings apply to it as to the turn that answers it.
    """

    async def test_a_bot_default_the_provider_lacks_is_sent(self) -> None:
        async with await BotTestHarness.create(
            bot_config=_GREETING_CONFIG, main_responses=["hello"]
        ) as harness:
            harness.bot.default_temperature = 0.8
            await harness.bot.greet(harness.context)
            assert _settings(harness) == [(0.8, None)]

    async def test_a_caller_s_zero_is_sent(self) -> None:
        async with await BotTestHarness.create(
            bot_config=_GREETING_CONFIG, main_responses=["hello"]
        ) as harness:
            await harness.bot.greet(harness.context, temperature=0, max_tokens=12)
            assert _settings(harness) == [(0, 12)]

    async def test_a_caller_s_keyword_reaches_the_provider(self) -> None:
        async with await BotTestHarness.create(
            bot_config=_GREETING_CONFIG, main_responses=["hello"]
        ) as harness:
            await harness.bot.greet(harness.context, llm_config_overrides={"seed": 7})
            assert harness.provider.calls[-1]["runtime_config"].seed == 7

    @pytest.mark.parametrize(
        "refused",
        [
            {"temperature": 0.2, "llm_config_overrides": {"temperature": 0.5}},
            {"metadata": {"k": "v"}},
            {"tool_runner": None},
        ],
        ids=["conflicting-fields", "reserved-keyword", "the-greeting-s-own-parameter"],
    )
    async def test_a_refused_setting_reaches_no_middleware(self, refused: dict[str, Any]) -> None:
        recorder = _HookRecorder()
        async with await BotTestHarness.create(
            bot_config=_GREETING_CONFIG, main_responses=["hello"], middleware=[recorder]
        ) as harness:
            with pytest.raises(ValidationError):
                await harness.bot.greet(harness.context, **refused)
            assert recorder.hooks == []
            assert harness.provider.calls == []
