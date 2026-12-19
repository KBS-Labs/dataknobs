"""A workflow step's ``model_config`` is the one its request is made under.

Providers are built once and reused, and two steps that name one model can still
differ in everything else a provider is built from: its address, its key, its
temperature, where it may send text. Reusing the first step's provider for the
second ignored all of it without a word.
"""

from __future__ import annotations

from dataknobs_llm.fsm_integration.workflows import (
    LLMStep,
    LLMWorkflow,
    LLMWorkflowConfig,
    WorkflowType,
)
from dataknobs_llm.llm import MessageTemplate
from dataknobs_llm.llm.base import LLMConfig


def _step(name: str, **settings: object) -> LLMStep:
    return LLMStep(
        name=name,
        prompt_template=MessageTemplate("hi"),
        model_config=LLMConfig(provider="echo", model="m", **settings),  # type: ignore[arg-type]
    )


async def test_steps_sharing_a_model_keep_their_own_settings() -> None:
    warm, cold, same = (
        _step("warm", temperature=1.0),
        _step("cold", temperature=0.0),
        _step("same", temperature=1.0),
    )
    workflow = LLMWorkflow(
        LLMWorkflowConfig(
            workflow_type=WorkflowType.CHAIN,
            steps=[warm, cold, same],
            default_model_config=LLMConfig(provider="echo", model="m"),
        )
    )
    try:
        first = await workflow._get_provider(warm)
        second = await workflow._get_provider(cold)
        third = await workflow._get_provider(same)

        assert second.config.temperature == 0.0
        assert first.config.temperature == 1.0
        assert third is first, "an equal config is still served by one provider"
    finally:
        await workflow.close()
    assert not first.is_initialized and not second.is_initialized
