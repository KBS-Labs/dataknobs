"""Every bot section that configures an LLM refuses a key ``LLMConfig`` does not have.

The bot must not be built: one that was would send its text to the default
server, or with no limit on where, while its config says otherwise.
"""

from __future__ import annotations

from typing import Any

import pytest
from dataknobs_common.exceptions import DataknobsError

from dataknobs_bots.bot.base import DynaBot

GOOD: dict[str, Any] = {"provider": "echo", "model": "test"}
BAD: dict[str, Any] = {**GOOD, "base_url": "http://gpu:11434"}


def _bot(**sections: Any) -> dict[str, Any]:
    return {"llm": GOOD, "conversation_storage": {"backend": "memory"}, **sections}


def _wizard(extraction: dict[str, Any]) -> dict[str, Any]:
    stage = {"name": "only", "is_start": True, "is_end": True, "prompt": "p"}
    return {
        "strategy": "wizard",
        "wizard_config": {"name": "w", "stages": [stage]},
        "extraction_config": extraction,
    }


def _grounded(extraction: dict[str, Any]) -> dict[str, Any]:
    return {
        "strategy": "grounded",
        "intent": {"mode": "extract", "extraction_config": extraction},
        "sources": [],
    }


def _vector(embedding: dict[str, Any]) -> dict[str, Any]:
    return {"type": "vector", "backend": "memory", "dimension": 8, "embedding": embedding}


SECTIONS: dict[str, Any] = {
    "llm": lambda llm: _bot(llm=llm),
    "wizard extraction": lambda llm: _bot(reasoning=_wizard(llm)),
    "grounded extraction": lambda llm: _bot(reasoning=_grounded(llm)),
    "vector memory embedding": lambda llm: _bot(memory=_vector(llm)),
    "summary memory": lambda llm: _bot(memory={"type": "summary", "llm": llm}),
}


@pytest.mark.parametrize("section", SECTIONS)
async def test_the_bot_is_not_built_and_the_error_names_the_key(section: str) -> None:
    with pytest.raises(DataknobsError, match=r"'base_url' \(did you mean 'api_base'\?\)"):
        await DynaBot.from_config(SECTIONS[section](BAD))


@pytest.mark.parametrize("section", SECTIONS)
async def test_the_same_section_without_the_key_builds(section: str) -> None:
    bot = await DynaBot.from_config(SECTIONS[section](GOOD))
    await bot.close()
