"""Every call that produces a turn's reply passes on the turn's settings.

A turn's ``temperature``, ``max_tokens``, ``llm_config_overrides`` and the
caller's keywords reach the provider only if each call that makes the reply
forwards them. A call written without them is silent: the reply is made with
the provider's own configuration, and nothing fails. So this reads the source
of every reasoning strategy and of ``DynaBot`` and refuses any such call that
passes neither ``llm_config_overrides=`` nor a ``**`` mapping.

An auxiliary call (one that does not produce the reply, such as generating a
template's variables) keeps the provider's configuration by design. It is named
in :data:`AUXILIARY`, with its reason, and an entry that matches nothing fails
too, so the list cannot outlive the call it excuses.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil

import dataknobs_bots.reasoning
from dataknobs_bots.bot import base as bot_base

#: The methods through which a turn's reply is produced.
REPLY_METHODS = frozenset(
    {"complete", "stream_complete", "generate", "stream_generate", "begin_turn"}
)

#: ``(module, function) -> reason`` for each call that keeps the provider's
#: configuration on purpose.
AUXILIARY: dict[tuple[str, str], str] = {
    (
        "dataknobs_bots.reasoning.wizard_response",
        "_generate_context_variables",
    ): "generates a response template's variables, not the reply",
}


def _bare_calls(source: str, module: str) -> list[tuple[str, str, int]]:
    """``(module, enclosing function, line)`` of each reply call without the settings."""
    found: list[tuple[str, str, int]] = []

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, child.name)
                continue
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and child.func.attr in REPLY_METHODS
                and not any(
                    keyword.arg is None or keyword.arg == "llm_config_overrides"
                    for keyword in child.keywords
                )
            ):
                found.append((module, function, child.lineno))
            visit(child, function)

    visit(ast.parse(source), "<module>")
    return found


def _scanned_modules() -> list[str]:
    package = dataknobs_bots.reasoning
    names = [
        info.name for info in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}.")
    ]
    return [package.__name__, *names, bot_base.__name__]


def _census() -> list[tuple[str, str, int]]:
    found: list[tuple[str, str, int]] = []
    for name in _scanned_modules():
        module = importlib.import_module(name)
        found.extend(_bare_calls(inspect.getsource(module), name))
    return found


def test_the_scan_reaches_the_wizard_and_the_bot() -> None:
    modules = _scanned_modules()
    assert "dataknobs_bots.reasoning.wizard_response" in modules
    assert "dataknobs_bots.reasoning.wizard_navigation" in modules
    assert "dataknobs_bots.bot.base" in modules


def test_a_reply_call_without_the_settings_is_found() -> None:
    """Positive control: the scanner reports exactly the call that drops them."""
    source = """
async def reply(manager, state, **kwargs):
    await manager.complete(system_prompt_override="x")
    await manager.complete(llm_config_overrides={"temperature": 0})
    await manager.stream_complete(tools=None, **state.call_settings)
    await strategy.generate(manager=manager, llm=None, **kwargs)
"""
    assert _bare_calls(source, "fixture") == [("fixture", "reply", 3)]


def test_every_reply_call_passes_the_turn_s_settings_on() -> None:
    dropped = [
        f"{module}.{function} (line {line})"
        for module, function, line in _census()
        if (module, function) not in AUXILIARY
    ]
    assert not dropped, (
        "These calls make a turn's reply without the turn's settings. Pass "
        "``**state.call_settings`` in a wizard, ``**turn.call_settings`` in "
        "DynaBot, or the strategy's own ``**kwargs``; or, if the call does not "
        "produce the reply, name it in AUXILIARY with the reason:\n  " + "\n  ".join(dropped)
    )


def test_every_auxiliary_entry_still_names_a_call() -> None:
    present = {(module, function) for module, function, _ in _census()}
    stale = sorted(set(AUXILIARY) - present)
    assert not stale, f"These AUXILIARY entries match no call any more; remove them: {stale}"
