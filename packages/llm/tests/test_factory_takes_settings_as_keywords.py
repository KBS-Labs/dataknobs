"""``LLMProviderFactory`` can be called as every dataknobs factory is.

``Config`` and ``ConfigBindingResolver`` call a factory as
``create(**settings)``. The factory's own form, ``create(config, **kwargs)``,
keeps its meaning: there the keywords go to the provider's constructor.
"""

from typing import Any

import pytest
from dataknobs_common.exceptions import ConfigFieldError
from dataknobs_config import Config, ConfigBindingResolver, EnvironmentConfig
from dataknobs_llm import EchoProvider, LLMConfig, LLMProviderFactory
from dataknobs_llm.llm.providers import SyncProviderAdapter

SETTINGS: dict[str, Any] = {"provider": "echo", "model": "m", "temperature": 0.3}


@pytest.mark.parametrize("call", ["create", "__call__"])
def test_settings_as_keywords_match_settings_as_a_mapping(call: str) -> None:
    build = getattr(LLMProviderFactory(), call)
    provider = build(**SETTINGS)
    assert isinstance(provider, EchoProvider)
    assert provider.config == build(SETTINGS).config


def test_a_sync_factory_takes_keywords_too() -> None:
    assert isinstance(LLMProviderFactory(is_async=False).create(**SETTINGS), SyncProviderAdapter)


@pytest.mark.parametrize("config", [SETTINGS, LLMConfig(**SETTINGS)])
def test_beside_a_config_keywords_still_reach_the_constructor(config: Any) -> None:
    provider = LLMProviderFactory().create(config, responses=["scripted"])
    assert isinstance(provider, EchoProvider)
    assert provider.config.temperature == 0.3


def test_an_unknown_keyword_is_refused_by_name() -> None:
    with pytest.raises(ConfigFieldError, match="temprature"):
        LLMProviderFactory().create(provider="echo", model="m", temprature=0.3)


def test_no_settings_at_all_names_what_is_missing() -> None:
    with pytest.raises(ConfigFieldError, match="provider"):
        LLMProviderFactory().create()


def test_config_builds_a_provider_from_a_factory_reference() -> None:
    config = Config(
        {"llm": [{"name": "main", "factory": "dataknobs_llm.LLMProviderFactory", **SETTINGS}]}
    )
    provider = config.get_instance("llm", "main")
    assert isinstance(provider, EchoProvider)
    assert provider.config.temperature == 0.3


def test_a_binding_resolver_builds_a_provider() -> None:
    env = EnvironmentConfig(name="test", resources={"llm_providers": {"main": SETTINGS}})
    resolver = ConfigBindingResolver(env)
    resolver.register_factory("llm_providers", LLMProviderFactory())
    assert isinstance(resolver.resolve("llm_providers", "main"), EchoProvider)
