"""A memory or knowledge-base section refuses a key its config does not read.

Both carry the embedder's settings as flat keys, ``allowed_destinations`` among
them, so a key dropped in silence could be the limit on where text is sent.
"""

from __future__ import annotations

from typing import Any

import pytest
from dataknobs_common.exceptions import ConfigFieldError, DataknobsError
from dataknobs_common.structured_config import StructuredConfig

from dataknobs_bots.bot.base import DynaBot
from dataknobs_bots.knowledge.config import RAGKnowledgeBaseConfig
from dataknobs_bots.memory.config import (
    BufferMemoryConfig,
    CompositeMemoryConfig,
    SummaryMemoryConfig,
    VectorMemoryConfig,
)

LIMIT = ["local"]
FLAT: dict[str, Any] = {"embedding_provider": "echo", "embedding_model": "test"}
VECTOR: dict[str, Any] = {"type": "vector", "backend": "memory", "dimension": 8, **FLAT}
KNOWLEDGE: dict[str, Any] = {
    "enabled": True,
    "auto_context": False,
    "type": "rag",
    "vector_store": {"backend": "memory", "dimensions": 8},
    **FLAT,
}


def _bot(**sections: Any) -> dict[str, Any]:
    return {
        "llm": {"provider": "echo", "model": "test"},
        "conversation_storage": {"backend": "memory"},
        **sections,
    }


SECTIONS: dict[str, Any] = {
    "vector memory": lambda extra: _bot(memory={**VECTOR, **extra}),
    "vector memory in a composite": lambda extra: _bot(
        memory={"type": "composite", "strategies": [{"type": "buffer"}, {**VECTOR, **extra}]}
    ),
    "knowledge base": lambda extra: _bot(knowledge_base={**KNOWLEDGE, **extra}),
}


@pytest.mark.parametrize("section", SECTIONS)
async def test_a_misspelt_limit_stops_the_bot(section: str) -> None:
    config = SECTIONS[section]({"allowed_destination": LIMIT})

    with pytest.raises(DataknobsError, match="did you mean 'allowed_destinations'"):
        await DynaBot.from_config(config)


@pytest.mark.parametrize("section", SECTIONS)
async def test_the_right_spelling_builds(section: str) -> None:
    bot = await DynaBot.from_config(SECTIONS[section]({"allowed_destinations": LIMIT}))
    await bot.close()


@pytest.mark.parametrize(
    "cls",
    [BufferMemoryConfig, SummaryMemoryConfig, CompositeMemoryConfig],
    ids=lambda c: c.__name__,
)
def test_a_limit_where_nothing_reads_it_is_refused(cls: type[StructuredConfig]) -> None:
    """These hold no embedder: the limit belongs on the ``llm`` or the child."""
    with pytest.raises(ConfigFieldError, match="allowed_destinations"):
        cls.from_dict({"allowed_destinations": LIMIT})


@pytest.mark.parametrize(
    "cls", [VectorMemoryConfig, RAGKnowledgeBaseConfig], ids=lambda c: c.__name__
)
@pytest.mark.parametrize("key", ["base_url", "endpoint"])
def test_another_name_for_the_address_is_pointed_at_api_base(
    key: str, cls: type[StructuredConfig]
) -> None:
    with pytest.raises(ConfigFieldError, match="did you mean 'api_base'"):
        cls.from_dict({key: "http://gpu:11434"})


def test_the_bots_own_keys_pass_on_a_knowledge_base() -> None:
    """The bot reads these two from the section before it builds the rest."""
    config = RAGKnowledgeBaseConfig.from_dict(KNOWLEDGE)

    assert config.embedding_provider == "echo"


def test_a_legacy_address_beside_the_current_one_still_loads() -> None:
    config = RAGKnowledgeBaseConfig.from_dict(
        {"api_base": "http://canonical", "embedding_base_url": "http://legacy"}
    )

    assert config.api_base == "http://canonical"


def test_the_composites_alias_beside_its_field_still_loads() -> None:
    config = CompositeMemoryConfig.from_dict({"strategies": [], "primary_index": 1, "primary": 0})

    assert config.primary_index == 1
