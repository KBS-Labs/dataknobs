"""A key ``LLMConfig`` does not read is refused on every route that takes a mapping.

Dropping one built a provider that ignored the setting: a misspelt
``allowed_destinations`` was no limit on where text is sent, and ``base_url``
(the name several vendors' SDKs use for ``api_base``) sent every request to
the default server.
"""

from __future__ import annotations

from typing import Any

import pytest
from dataknobs_common.exceptions import ConfigFieldError
from dataknobs_common.structured_config import config_registries
from dataknobs_config import Config

from dataknobs_llm.llm.base import LLMConfig, normalize_llm_config
from dataknobs_llm.llm.providers import create_embedding_provider, create_llm_provider

BASE: dict[str, Any] = {"provider": "echo", "model": "test"}


@pytest.mark.parametrize(
    ("written", "meant"),
    [
        ("allowed_destination", "allowed_destinations"),
        ("temprature", "temperature"),
        ("base_url", "api_base"),
        ("endpoint", "api_base"),
    ],
)
def test_the_refusal_names_the_key_that_was_meant(written: str, meant: str) -> None:
    with pytest.raises(ConfigFieldError, match=f"'{written}' .did you mean '{meant}'"):
        create_llm_provider({**BASE, written: "x"})


def test_the_refusal_never_repeats_the_value() -> None:
    with pytest.raises(ConfigFieldError) as excinfo:
        LLMConfig.from_dict({**BASE, "apikey": "sk-secret"})
    assert "sk-secret" not in f"{excinfo.value} {excinfo.value.context}"


def test_a_config_object_is_read_the_same_way() -> None:
    good = Config({"llm": [{**BASE, "name": "main"}]})
    assert normalize_llm_config(good) == LLMConfig(**BASE)

    bad = Config({"llm": [{**BASE, "name": "main", "base_url": "http://x"}]})
    with pytest.raises(ConfigFieldError, match="api_base"):
        normalize_llm_config(bad)


async def test_a_nested_embedding_section_is_read_the_same_way() -> None:
    with pytest.raises(ConfigFieldError, match="api_base"):
        await create_embedding_provider({"embedding": {**BASE, "base_url": "http://x"}})


async def test_the_flat_embedding_form_still_takes_its_owners_keys() -> None:
    """That mapping belongs to a vector store or a memory, which has keys of its own."""
    provider = await create_embedding_provider(
        {"embedding_provider": "echo", "embedding_model": "test", "backend": "memory", "top_k": 3}
    )
    await provider.close()


@pytest.mark.parametrize("binding", ["llm", "embedding"])
def test_validating_a_parent_config_finds_it_before_anything_is_built(binding: str) -> None:
    section = {**BASE, "base_url": "http://x"}
    config_cls = config_registries.get(binding)(section)
    with pytest.raises(ConfigFieldError, match="api_base"):
        config_cls.from_dict(section)
