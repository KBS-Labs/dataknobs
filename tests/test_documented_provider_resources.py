# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Every LLM or embedding provider the documentation declares can be built.

An environment file names its providers under ``llm_providers`` and
``embedding_providers``, and a bot builds them through the resolver. This
builds each one the YAML samples show, the same way, so a sample with a key
the config does not read, or without one it needs, fails here.

It lives with the workspace guards because the samples are spread over package
documents, READMEs and the site tree, and only this suite is scheduled when a
document changes.

Not covered: providers declared in Python samples, and a bot's own ``llm:``
section, which is not a resource.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from dataknobs_bots.config import create_bot_resolver
from dataknobs_config import BindingResolverError, EnvironmentConfig

from tests._workspace import code_fences, documentation_files, rel

PROVIDER_SECTIONS = ("llm_providers", "embedding_providers")

#: Samples that will not parse are skipped, so this holds the reader to still
#: finding most of them. 22 were found when this was written.
MINIMUM_PROVIDERS = 15


def _providers(path: Path) -> Iterator[tuple[int, str, str, dict[str, Any]]]:
    """Yield ``(line, section, name, settings)`` for each provider declared."""
    for fence in code_fences(path):
        if fence.lang not in {"yaml", "yml"}:
            continue
        try:
            documents = list(yaml.safe_load_all(fence.body))
        except yaml.YAMLError:
            continue
        for document in documents:
            if not isinstance(document, dict):
                continue
            # A sample shows the whole file, or only what goes under `resources`.
            resources = document.get("resources", document)
            if not isinstance(resources, dict):
                continue
            for section in PROVIDER_SECTIONS:
                for name, settings in (resources.get(section) or {}).items():
                    if isinstance(settings, dict):
                        yield fence.line, section, name, settings


def _problem(section: str, name: str, settings: dict[str, Any]) -> str | None:
    """Build one provider; return why it could not be, or ``None``."""
    environment = EnvironmentConfig(name="docs", resources={section: {name: settings}})
    try:
        create_bot_resolver(environment, resolve_env_vars=False).resolve(section, name)
    except BindingResolverError as error:
        return str(error.__cause__ or error)
    return None


def test_every_documented_provider_resource_builds() -> None:
    found = 0
    problems: list[str] = []
    for path in documentation_files():
        if path.is_symlink():
            continue
        for line, section, name, settings in _providers(path):
            found += 1
            problem = _problem(section, name, settings)
            if problem is not None:
                problems.append(f"{rel(path)}:{line}  {section}.{name}: {problem}")
    assert not problems, "documented providers that cannot be built:\n" + "\n".join(problems)
    assert found >= MINIMUM_PROVIDERS, f"only {found} documented providers were read"


@pytest.mark.parametrize(
    ("settings", "named"),
    [
        ("{provider: echo}", "model"),
        ("{provider: echo, model: m, temprature: 1}", "temprature"),
    ],
)
@pytest.mark.parametrize("wrapper", ["resources: {{{}}}", "{}"])
def test_a_sample_that_cannot_be_built_is_reported(
    tmp_path: Path, wrapper: str, settings: str, named: str
) -> None:
    sample = wrapper.format(f"llm_providers: {{main: {settings}}}")
    document = tmp_path / "page.md"
    document.write_text(f"```yaml\n{sample}\n```\n", encoding="utf-8")
    ((_line, section, name, declared),) = _providers(document)
    assert named in (_problem(section, name, declared) or "")
