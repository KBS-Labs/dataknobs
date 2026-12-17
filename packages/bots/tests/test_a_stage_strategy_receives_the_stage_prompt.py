"""A wizard stage's strategy builds its reply on the stage's prompt.

A stage reply is made with the stage prompt: the bot's system prompt with
the stage's context appended. A ``single`` stage sends it to the model; a
stage with a ``reasoning:`` strategy hands it to that strategy as
``system_prompt_override``, and the wizard's runtime objects (the prompt
refresher, the lifecycle signal dicts, the artifact registry) as the
strategy's components.

Two strategies that build their own prompt lost the stage's:

* ``grounded`` could not reply inside a stage at all. It passed the value
  on alongside its own synthesis prompt, and the manager refused the
  duplicate keyword with a ``TypeError``.
* ``hybrid`` replied, but overwrote the stage prompt with the bot's base
  prompt plus what it retrieved, so the stage's goal never reached the
  model.

Both now build what they retrieve onto the stage prompt. At the top level
nothing is handed in, and both still build on the bot's system prompt,
which the controls below hold.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

import pytest

from dataknobs_bots.reasoning.registry import get_registry, register_strategy
from dataknobs_bots.reasoning.simple import SimpleReasoning
from dataknobs_bots.testing import BotTestHarness, ScriptedKnowledgeBase, WizardConfigBuilder
from dataknobs_bots.tools.bank_tools import CompleteWizardTool
from dataknobs_llm.testing import text_response, tool_call_response
from dataknobs_llm.tools.base import Tool

GOAL = "GOALMARK"
BASE = "BASEPROMPT"
KB_FACT = "KBFACT the sky is green on Tuesdays"

#: Retrieval that makes no model call of its own, so every provider call
#: a test sees is a reply call.
_STATIC_INTENT = {"intent": {"mode": "static", "include_message_as_query": True}}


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


def _wizard(reasoning: str, *, tools: list[str] | None = None, **stage: Any) -> dict[str, Any]:
    builder = WizardConfigBuilder("w").stage(
        "talk",
        is_start=True,
        prompt=f"Talk about the {GOAL}.",
        reasoning=reasoning,
        **({"tools": tools} if tools else {}),
        **stage,
    )
    return builder.transition("done", "False").stage("done", is_end=True, prompt="Done.").build()


def _system_prompts(harness: BotTestHarness) -> list[str]:
    """The system prompt of each provider call, in order."""
    prompts = []
    for call in harness.provider.calls:
        system = [
            getattr(m, "content", None) if not isinstance(m, dict) else m.get("content")
            for m in call.get("messages") or []
            if (getattr(m, "role", None) if not isinstance(m, dict) else m.get("role")) == "system"
        ]
        prompts.append("\n".join(str(s) for s in system))
    return prompts


async def _reply(harness: BotTestHarness, *, stream: bool) -> str:
    if stream:
        return "".join(
            [
                getattr(chunk, "delta", "") or ""
                async for chunk in harness.bot.stream_chat("hello", harness.context)
            ]
        )
    return await harness.bot.chat("hello", harness.context)


def _with_kb(harness: BotTestHarness) -> None:
    """Give the wizard a knowledge base, which it forwards to stage strategies."""
    harness.bot.reasoning_strategy.set_component(
        "knowledge_base",
        ScriptedKnowledgeBase(
            [{"text": KB_FACT, "source": "facts.md", "metadata": {"chunk_index": 0}}]
        ),
    )


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream_chat"])
class TestAGroundedStage:
    async def test_replies_on_the_stage_prompt(self, stream: bool) -> None:
        async with await BotTestHarness.create(
            wizard_config=_wizard("grounded", reasoning_config=_STATIC_INTENT),
            main_responses=[text_response("grounded reply")],
            system_prompt=BASE,
        ) as harness:
            assert await _reply(harness, stream=stream) == "grounded reply"
            prompts = _system_prompts(harness)
            assert prompts, "the stage made no model call"
            assert all(GOAL in p and BASE in p for p in prompts), prompts

    async def test_builds_what_it_retrieved_onto_the_stage_prompt(self, stream: bool) -> None:
        async with await BotTestHarness.create(
            wizard_config=_wizard("grounded", reasoning_config=_STATIC_INTENT),
            main_responses=[text_response("grounded reply")],
            system_prompt=BASE,
        ) as harness:
            _with_kb(harness)
            assert await _reply(harness, stream=stream) == "grounded reply"
            (prompt,) = _system_prompts(harness)
            assert GOAL in prompt and KB_FACT in prompt, prompt

    @pytest.mark.parametrize("reasoning", ["grounded", "hybrid"])
    async def test_generates_its_queries_with_the_bot_s_model(
        self, stream: bool, reasoning: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A stage strategy is handed the bot's LLM, as a top-level one is.

        ``extract`` intent (the default) asks the model for search queries.
        Handed no model, the strategy logged a failure and searched for the
        raw message, and the query script below became the reply.
        """
        async with await BotTestHarness.create(
            wizard_config=_wizard(reasoning),
            main_responses=[text_response("sky colour"), text_response("grounded reply")],
            system_prompt=BASE,
        ) as harness:
            _with_kb(harness)
            assert await _reply(harness, stream=stream) == "grounded reply"
            assert "Query generation failed" not in caplog.text


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream_chat"])
class TestAHybridStage:
    @pytest.mark.parametrize("with_kb", [False, True], ids=["no-sources", "kb"])
    async def test_every_call_without_tools_carries_the_stage_prompt(
        self, stream: bool, with_kb: bool
    ) -> None:
        async with await BotTestHarness.create(
            wizard_config=_wizard("hybrid", reasoning_config={"grounded": _STATIC_INTENT}),
            main_responses=[text_response("hybrid reply")],
            system_prompt=BASE,
        ) as harness:
            if with_kb:
                _with_kb(harness)
            assert await _reply(harness, stream=stream) == "hybrid reply"
            prompts = _system_prompts(harness)
            assert prompts and all(GOAL in p and BASE in p for p in prompts), prompts
            if with_kb:
                assert all(KB_FACT in p for p in prompts), prompts

    async def test_every_call_of_its_tool_loop_carries_the_stage_and_retrieved_prompt(
        self, stream: bool
    ) -> None:
        tool = Lookup()
        async with await BotTestHarness.create(
            wizard_config=_wizard(
                "hybrid", tools=["lookup"], reasoning_config={"grounded": _STATIC_INTENT}
            ),
            main_responses=[tool_call_response("lookup", {"q": "x"}), text_response("found")],
            tools=[tool],
            system_prompt=BASE,
        ) as harness:
            _with_kb(harness)
            assert await _reply(harness, stream=stream) == "found"
            assert tool.ran == 1
            prompts = _system_prompts(harness)
            # The second call is made after the stage prompt was refreshed:
            # it must still carry what this reply retrieved.
            assert len(prompts) == 2, prompts
            assert all(GOAL in p and KB_FACT in p for p in prompts), prompts

    async def test_a_lifecycle_tool_it_runs_reaches_the_wizard(self, stream: bool) -> None:
        async with await BotTestHarness.create(
            wizard_config=_wizard(
                "hybrid",
                tools=["complete_wizard"],
                max_iterations=3,
                reasoning_config={"grounded": _STATIC_INTENT},
            ),
            main_responses=[
                tool_call_response("complete_wizard", {"summary": "wrapped"}),
                text_response("All done."),
            ],
            tools=[CompleteWizardTool()],
        ) as harness:
            # The harness's own turn methods refresh its wizard snapshot.
            await (harness.stream_chat if stream else harness.chat)("hello")
            assert harness.wizard_data.get("_completion_summary") == "wrapped"
            assert harness.wizard_state is not None
            assert harness.wizard_state.get("completed") is True


class _ComponentReader(SimpleReasoning):
    """A consumer-style stage strategy that reads its runtime objects
    from ``self.components`` and keeps no private attribute for them.
    """

    #: What the last reply saw, read by the test after the turn.
    seen: ClassVar[dict[str, Any]] = {}

    async def generate(self, manager: Any, llm: Any, tools: Any = None, **kwargs: Any) -> Any:
        type(self).seen = dict(self.components)
        return await super().generate(manager, llm, tools=tools, **kwargs)


@pytest.fixture
def component_reader() -> Iterator[type[_ComponentReader]]:
    register_strategy("component_reader", _ComponentReader, override=True)
    _ComponentReader.seen = {}
    try:
        yield _ComponentReader
    finally:
        get_registry().unregister("component_reader")


async def test_a_stage_strategy_receives_the_runtime_objects_as_components(
    component_reader: type[_ComponentReader],
) -> None:
    async with await BotTestHarness.create(
        wizard_config=_wizard("component_reader"),
        main_responses=[text_response("ok")],
        system_prompt=BASE,
    ) as harness:
        await harness.bot.chat("hello", harness.context)
        seen = component_reader.seen
        refresher = seen.get("prompt_refresher")
        assert callable(refresher), sorted(seen)
        assert GOAL in refresher()
        extra = seen.get("extra_context")
        assert isinstance(extra, dict)
        assert "_completion_signal" in extra and "_restart_signal" in extra


@pytest.mark.parametrize("strategy", ["grounded", "hybrid"])
@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream_chat"])
async def test_at_the_top_level_it_builds_on_the_bot_s_system_prompt(
    strategy: str, stream: bool
) -> None:
    """Control: no override is handed in, so the bot's own prompt is the base."""
    config: dict[str, Any] = {"strategy": strategy}
    config.update(_STATIC_INTENT if strategy == "grounded" else {"grounded": _STATIC_INTENT})
    async with await BotTestHarness.create(
        bot_config={
            "llm": {"provider": "echo", "model": "test"},
            "conversation_storage": {"backend": "memory"},
            "reasoning": config,
            "system_prompt": BASE,
        },
        main_responses=[text_response("top-level reply")],
    ) as harness:
        harness.bot.reasoning_strategy.set_knowledge_base(
            ScriptedKnowledgeBase(
                [{"text": KB_FACT, "source": "facts.md", "metadata": {"chunk_index": 0}}]
            )
        )
        assert await _reply(harness, stream=stream) == "top-level reply"
        prompts = _system_prompts(harness)
        assert prompts and all(BASE in p and KB_FACT in p for p in prompts), prompts
