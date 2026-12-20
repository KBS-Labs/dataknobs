"""Every ``memory`` and ``knowledge_base`` section shown to a reader is accepted.

Reads the bots examples and the documentation pages, and gives each section
they show to the config that would read it. Only the keys are checked: a page
may put a variable or an ellipsis where the value goes.
"""

from __future__ import annotations

import ast
import re
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from dataknobs_bots.knowledge.config import RAGKnowledgeBaseConfig
from dataknobs_bots.memory.config import (
    BufferMemoryConfig,
    CompositeMemoryConfig,
    SummaryMemoryConfig,
    VectorMemoryConfig,
)
from dataknobs_common.exceptions import ValidationError

ROOT = Path(__file__).parents[3]
FENCE = re.compile(r"^[ \t]*```(\w+)[^\n]*\n(.*?)^[ \t]*```", re.DOTALL | re.MULTILINE)
MEMORY = {
    "buffer": BufferMemoryConfig,
    "summary": SummaryMemoryConfig,
    "vector": VectorMemoryConfig,
    "composite": CompositeMemoryConfig,
}


def _pages() -> list[Path]:
    found = [ROOT / "packages/bots/README.md"]
    for folder in ("packages/bots/docs", "packages/bots/examples", "docs/packages/bots"):
        found += (ROOT / folder).rglob("*.md")
    found += (ROOT / "docs/user-guide").rglob("*.md")
    found += (ROOT / "packages/bots/examples").glob("*.py")
    return sorted(path for path in found if not path.is_symlink())


def _literal(node: ast.expr) -> Any:
    """The value a literal spells, with ``None`` for anything computed."""
    if isinstance(node, ast.Dict):
        return {
            key.value: _literal(value)
            for key, value in zip(node.keys, node.values, strict=True)
            if isinstance(key, ast.Constant)
        }
    if isinstance(node, ast.List):
        return [_literal(item) for item in node.elts]
    return node.value if isinstance(node, ast.Constant) else None


def _python_configs(source: str) -> Iterator[dict[str, Any]]:
    for text in (source, "{" + source + "}"):  # a page may show the entry alone
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        yield from (_literal(node) for node in ast.walk(tree) if isinstance(node, ast.Dict))
        return


def _yaml_configs(source: str) -> Iterator[dict[str, Any]]:
    try:
        documents = list(yaml.safe_load_all(source))
    except yaml.YAMLError:
        return
    for document in documents:
        if isinstance(document, dict):
            yield document
            if isinstance(document.get("bot"), dict):
                yield document["bot"]


def _configs(page: Path) -> Iterator[dict[str, Any]]:
    text = page.read_text(encoding="utf-8")
    if page.suffix == ".py":
        yield from _python_configs(text)
        return
    for language, body in FENCE.findall(text):
        if language in {"python", "py"}:
            yield from _python_configs(textwrap.dedent(body))
        elif language in {"yaml", "yml", "json"}:
            yield from _yaml_configs(textwrap.dedent(body))


def _refused(section: Any, *, memory: bool) -> list[str]:
    """What the config that reads ``section`` says about its keys."""
    if not isinstance(section, dict) or "$resource" in section:
        return []
    config: Any = RAGKnowledgeBaseConfig
    refusals: list[str] = []
    if memory:
        config = MEMORY.get(section.get("type", "buffer"))
        for child in section.get("strategies") or []:
            refusals += _refused(child, memory=True)
    elif section.get("type", "rag") != "rag":
        config = None
    if config is not None:
        try:
            config.from_dict(section)
        except ValidationError as error:
            if "does not accept" in str(error):
                refusals.append(str(error))
    return refusals


def _refusals(page: Path) -> list[str]:
    return [
        refusal
        for config in _configs(page)
        for key in ("memory", "knowledge_base")
        for refusal in _refused(config.get(key), memory=key == "memory")
    ]


def test_sections_were_found() -> None:
    shown = [
        key
        for page in _pages()
        for config in _configs(page)
        for key in ("memory", "knowledge_base")
        if isinstance(config.get(key), dict)
    ]
    assert shown.count("memory") > 20
    assert shown.count("knowledge_base") > 20


def test_a_refused_key_is_reported(tmp_path: Path) -> None:
    page = tmp_path / "page.md"
    page.write_text('```python\n"memory": {"type": "vector", "top_k": 5}\n```\n')

    assert "'top_k'" in _refusals(page)[0]


@pytest.mark.parametrize("page", _pages(), ids=lambda page: str(page.relative_to(ROOT)))
def test_every_section_shown_is_accepted(page: Path) -> None:
    assert _refusals(page) == []
