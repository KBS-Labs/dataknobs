"""Every call that produces a turn's reply passes on the turn's settings.

A turn's ``temperature``, ``max_tokens``, ``llm_config_overrides`` and the
caller's keywords reach the provider only if each call that makes the reply
forwards them. A call written without them is silent: the reply is made with
the provider's own configuration, and nothing fails. So this reads the source
of every reasoning strategy and of the bot package, and refuses any such call
that does not ``**``-splat one of the mappings in :data:`FORWARDERS`: the
turn's ``call_settings``, or a strategy's ``kwargs`` and the mappings built
from them. Any other splat (``**{}``, ``**options``) is refused too, since it
would satisfy the shape of the rule without carrying the settings.

An auxiliary call (one that does not produce the reply, such as generating a
template's variables) keeps the provider's configuration by design. It is named
in :data:`AUXILIARY` by its function and the call's own text, with its reason,
so a second call added beside it is not excused. An entry that matches nothing
fails too, so the list cannot outlive the call it excuses.

What it cannot see: a reply method reached by another name (bound to a
variable, or through ``getattr``), and a call made with ``*args`` alone. It
reads calls by the method's name, so those need a review's eye.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil

import dataknobs_bots.bot
import dataknobs_bots.reasoning

#: The methods through which a turn's reply is produced.
REPLY_METHODS = frozenset(
    {"complete", "stream_complete", "generate", "stream_generate", "begin_turn", "greet"}
)

#: The last name of each mapping that carries a turn's settings, and where it
#: comes from. A splat of anything else does not count.
FORWARDERS: dict[str, str] = {
    "call_settings": "the turn's settings, on TurnState or WizardState",
    "kwargs": "a strategy's keywords, which are the turn's settings",
    "recall_kwargs": (
        "the tool loop's re-call keywords: the turn's settings, or a stage reply's"
        " keywords with its prompt rendered again"
    ),
    "retry_kwargs": "ReAct's truncation retry, built from its kwargs",
    "call_kwargs": "a wizard stage reply's keywords, built from the turn's settings",
}

#: ``(module, function, call) -> reason`` for each call that keeps the
#: provider's configuration on purpose. ``call`` is the called expression as
#: written, such as ``llm.complete``.
AUXILIARY: dict[tuple[str, str, str], str] = {
    (
        "dataknobs_bots.reasoning.wizard_response",
        "_generate_context_variables",
        "llm.complete",
    ): "generates a response template's variables, not the reply",
}


def _forwarded(expression: ast.expr) -> str | None:
    """The last name of the mapping a ``**`` splat passes, or ``None``.

    ``a if b else {}`` passes ``a``: the empty mapping is the case with
    nothing to carry. ``x.f()`` passes what ``f`` builds, so it is named
    ``f``.
    """
    if isinstance(expression, ast.Call) and not expression.args and not expression.keywords:
        return _forwarded(expression.func)
    if isinstance(expression, ast.Name):
        return expression.id
    if isinstance(expression, ast.Attribute):
        return expression.attr
    if (
        isinstance(expression, ast.IfExp)
        and isinstance(expression.orelse, ast.Dict)
        and not expression.orelse.keys
    ):
        return _forwarded(expression.body)
    return None


def _bare_calls(source: str, module: str) -> list[tuple[str, str, str, int]]:
    """``(module, enclosing function, call, line)`` of each reply call without the settings."""
    found: list[tuple[str, str, str, int]] = []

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
                    keyword.arg is None and _forwarded(keyword.value) in FORWARDERS
                    for keyword in child.keywords
                )
            ):
                found.append((module, function, ast.unparse(child.func), child.lineno))
            visit(child, function)

    visit(ast.parse(source), "<module>")
    return found


def _scanned_modules() -> list[str]:
    names: list[str] = []
    for package in (dataknobs_bots.reasoning, dataknobs_bots.bot):
        names.append(package.__name__)
        names.extend(
            info.name
            for info in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}.")
        )
    return names


def _census() -> list[tuple[str, str, str, int]]:
    found: list[tuple[str, str, str, int]] = []
    for name in _scanned_modules():
        module = importlib.import_module(name)
        found.extend(_bare_calls(inspect.getsource(module), name))
    return found


def test_the_scan_reaches_the_wizard_and_the_bot() -> None:
    modules = _scanned_modules()
    assert "dataknobs_bots.reasoning.wizard_response" in modules
    assert "dataknobs_bots.reasoning.wizard_navigation" in modules
    assert "dataknobs_bots.bot.base" in modules
    assert "dataknobs_bots.bot.tool_loop" in modules


def test_a_reply_call_without_the_settings_is_found() -> None:
    """Positive control: the scanner reports exactly the calls that drop them."""
    source = """
async def reply(manager, state, wizard_state, **kwargs):
    await manager.complete(system_prompt_override="x")
    await manager.complete(llm_config_overrides={"temperature": 0})
    await manager.complete(**{})
    await manager.complete(**options)
    await manager.complete(**(options if state else {}))
    await manager.stream_complete(tools=None, **state.call_settings)
    await manager.complete(**(wizard_state.call_settings if wizard_state else {}))
    await strategy.generate(manager=manager, llm=None, **kwargs)
"""
    assert [line for _, _, _, line in _bare_calls(source, "fixture")] == [3, 4, 5, 6, 7]


def test_every_reply_call_passes_the_turn_s_settings_on() -> None:
    dropped = [
        f"{module}.{function}: {call} (line {line})"
        for module, function, call, line in _census()
        if (module, function, call) not in AUXILIARY
    ]
    assert not dropped, (
        "These calls make a turn's reply without the turn's settings. Pass "
        "``**state.call_settings`` in a wizard, ``**turn.call_settings`` in "
        "DynaBot, or the strategy's own ``**kwargs`` (a mapping built from them "
        "goes in FORWARDERS); or, if the call does not produce the reply, name it "
        "in AUXILIARY with the reason:\n  " + "\n  ".join(dropped)
    )


def test_every_auxiliary_entry_still_names_a_call() -> None:
    present = {(module, function, call) for module, function, call, _ in _census()}
    stale = sorted(set(AUXILIARY) - present)
    assert not stale, f"These AUXILIARY entries match no call any more; remove them: {stale}"
