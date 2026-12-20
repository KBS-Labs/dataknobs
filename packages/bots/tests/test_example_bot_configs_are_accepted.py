"""Each example bot, resolved in each example environment, is a valid config."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from dataknobs_config import EnvironmentConfig
from dataknobs_config.environment_aware import EnvironmentAwareConfig

from dataknobs_bots.bot.config import DynaBotConfig
from dataknobs_bots.memory.config import VectorMemoryConfig

CONFIGS = Path(__file__).parents[1] / "examples" / "configs"
BOTS = sorted(
    path.name
    for path in (CONFIGS / "bots").glob("*.yaml")
    if "bot" in yaml.safe_load(path.read_text())
)
ENVIRONMENTS = sorted(path.stem for path in (CONFIGS / "environments").glob("*.yaml"))


def _resolve(bot: str, environment: str, monkeypatch: pytest.MonkeyPatch) -> DynaBotConfig:
    for name in ("OPENAI_API_KEY", "DATABASE_URL"):
        monkeypatch.setenv(name, "postgresql://u:p@db/x")
    config = EnvironmentAwareConfig(
        config=yaml.safe_load((CONFIGS / "bots" / bot).read_text()),
        environment=EnvironmentConfig.load(environment, CONFIGS / "environments"),
    )
    return DynaBotConfig.from_dict(config.resolve_for_build("bot"))


def test_the_examples_were_found() -> None:
    assert {"assistant.yaml", "research-agent.yaml"} <= set(BOTS)
    assert ENVIRONMENTS


@pytest.mark.parametrize("environment", ENVIRONMENTS)
@pytest.mark.parametrize("bot", BOTS)
def test_an_example_is_accepted(
    bot: str, environment: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _resolve(bot, environment, monkeypatch)

    config.validate()
    for section in (config.memory, config.knowledge_base):
        provider = (section or {}).get("embedding_provider")
        assert provider is None or isinstance(provider, str), "a name, not a resource"


def test_the_research_agents_memory_reaches_the_store_it_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _resolve("research-agent.yaml", "development", monkeypatch)
    memory = VectorMemoryConfig.from_dict(config.memory or {})

    assert memory.store_params["dimensions"] == 768
    assert memory.embedding is not None and memory.embedding["model"] == "nomic-embed-text"
