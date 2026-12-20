"""An FSM LLM resource refuses a setting it does not read.

It takes settings as open keyword arguments, so a misspelt
``allowed_destinations`` was accepted and was no limit.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest
from dataknobs_common.exceptions import ConfigFieldError

from dataknobs_llm.fsm_integration.resources import AsyncLLMResource, LLMResource

BOTH = pytest.mark.parametrize("cls", [LLMResource, AsyncLLMResource])


def _build(cls: type[LLMResource], **settings: Any) -> LLMResource:
    return cls("llm", provider="echo", model="test", **settings)


@BOTH
def test_a_misspelt_limit_is_refused(cls: type[LLMResource]) -> None:
    with pytest.raises(ConfigFieldError, match="did you mean 'allowed_destinations'"):
        _build(cls, allowed_destination=["local"])


@BOTH
@pytest.mark.parametrize("key", ["api_base", "base_url"])
def test_another_name_for_the_address_is_pointed_at_endpoint(
    key: str, cls: type[LLMResource]
) -> None:
    with pytest.raises(ConfigFieldError, match="did you mean 'endpoint'"):
        _build(cls, **{key: "http://gpu:11434"})


@BOTH
def test_a_setting_that_belongs_to_a_call_is_refused(cls: type[LLMResource]) -> None:
    with pytest.raises(ConfigFieldError, match="'temperature'"):
        _build(cls, temperature=0.2)


@BOTH
def test_every_setting_it_reads_is_accepted(cls: type[LLMResource]) -> None:
    resource = _build(cls, dimensions=8, allowed_destinations=["local"])

    assert resource.config == {"dimensions": 8, "allowed_destinations": ["local"]}


def test_the_rate_limit_is_the_async_resources_alone() -> None:
    assert _build(AsyncLLMResource, requests_per_minute=5).config == {"requests_per_minute": 5}
    with pytest.raises(ConfigFieldError, match="requests_per_minute"):
        _build(LLMResource, requests_per_minute=5)


def test_a_subclass_names_the_settings_it_adds() -> None:
    class Tagged(AsyncLLMResource):
        CONFIG_KEYS: ClassVar[frozenset[str]] = AsyncLLMResource.CONFIG_KEYS | {"tag"}

    assert _build(Tagged, tag="a").config == {"tag": "a"}
    with pytest.raises(ConfigFieldError, match="Tagged does not accept 'tags'"):
        _build(Tagged, tags="a")
