"""A workflow hands out started providers, and closing it closes all of them.

``LLMWorkflow`` recorded a provider before starting it, so a second execution
running at once was handed one still starting. And ``close()`` closed its
providers one after another with nothing to catch a failure, so one that could
not be closed left every later one open.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest

from dataknobs_llm.fsm_integration.workflows import (
    LLMStep,
    LLMWorkflow,
    LLMWorkflowConfig,
    WorkflowType,
)
from dataknobs_llm.llm import MessageTemplate
from dataknobs_llm.llm.base import LLMConfig
from dataknobs_llm.llm.providers import LLMProviderFactory, _provider_registry
from dataknobs_llm.llm.providers.echo import EchoProvider


class _CloseFails(EchoProvider):
    """An EchoProvider whose client cannot be closed.

    A stand-in, because no real provider can be made to fail its close on
    demand: everything else about it is EchoProvider's.
    """

    async def _close_client(self) -> None:
        raise RuntimeError("the client could not be closed")


@pytest.fixture
def close_fails() -> Iterator[str]:
    LLMProviderFactory.register_provider("close-fails", _CloseFails)
    yield "close-fails"
    _provider_registry.unregister("close-fails")


def _workflow(*configs: LLMConfig) -> LLMWorkflow:
    steps = [
        LLMStep(name=f"step{i}", prompt_template=MessageTemplate("hi"), model_config=config)
        for i, config in enumerate(configs)
    ]
    return LLMWorkflow(
        LLMWorkflowConfig(
            workflow_type=WorkflowType.CHAIN, steps=steps, default_model_config=configs[0]
        )
    )


async def test_a_provider_that_cannot_be_closed_leaves_none_of_the_rest_open(
    close_fails: str,
) -> None:
    workflow = _workflow(
        LLMConfig(provider=close_fails, model="m"),
        LLMConfig(provider="echo", model="m"),
    )
    failing = await workflow._get_provider(workflow.config.steps[0])
    other = await workflow._get_provider(workflow.config.steps[1])

    with pytest.raises(RuntimeError, match="could not be closed"):
        await workflow.close()

    assert not other.is_initialized, "the provider after the failing one was left open"
    assert failing is not other


async def test_executions_running_at_once_are_each_handed_a_started_provider() -> None:
    # Ollama's start waits on the server (here refused at once), so a second
    # caller can arrive while it is under way.
    workflow = _workflow(LLMConfig(provider="ollama", model="m", api_base="http://127.0.0.1:9"))

    async def handed() -> tuple[object, bool]:
        provider = await workflow._get_provider()
        return provider, provider.is_initialized

    try:
        (first, first_started), (second, second_started) = await asyncio.gather(handed(), handed())
        assert first is second
        assert first_started and second_started, "handed a provider still starting"
    finally:
        await workflow.close()
