"""Every ``LLMConfig.options`` key a provider reads is one it declares.

``LLMProvider.option_keys`` is what a provider that refuses an unknown
``options`` key consults (through ``option_key_readers``) before refusing: a
key some registered provider reads is tolerated. A read nobody declared would
be refused there, by a provider that does not use it, while the provider that
does use it read it without complaint. So the declarations are held to the
reads by scanning each provider module's source.
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import Iterator
from pathlib import Path

import pytest

from dataknobs_common.aws import AwsSessionConfig
from dataknobs_llm.llm.base import AsyncLLMProvider, LLMProvider
from dataknobs_llm.llm.providers import (
    AnthropicProvider,
    BedrockProvider,
    EchoProvider,
    HuggingFaceProvider,
    LLMProviderFactory,
    OllamaProvider,
    OpenAIProvider,
    option_key_readers,
)
from dataknobs_llm.llm.providers import _provider_registry

SHIPPED: list[type[LLMProvider]] = [
    OpenAIProvider,
    AnthropicProvider,
    BedrockProvider,
    OllamaProvider,
    HuggingFaceProvider,
    EchoProvider,
]

#: Names that hold an ``options`` dict wherever they appear, unless the module
#: assigns them something else (Ollama's adapter builds a wire dict it calls
#: ``options``).
_OPTION_NAMES = frozenset({"options", "opts"})

#: Calls that receive a provider's whole ``options`` dict and read keys from it
#: elsewhere, with what they read scanned in their own source below.
_WHOLE_DICT_READERS: dict[type[LLMProvider], dict[str, object]] = {
    BedrockProvider: {"AwsSessionConfig.from_dict": AwsSessionConfig.from_dict},
}


class _OptionReads(ast.NodeVisitor):
    """The literal ``options`` keys a module reads, and the calls handed the whole dict."""

    def __init__(self, tree: ast.AST, aliases: frozenset[str] = frozenset()) -> None:
        self._aliases = set(aliases)
        self._not_options: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = {t.id for t in targets if isinstance(t, ast.Name)}
                if self._is_options(node.value):
                    self._aliases |= names
                else:
                    self._not_options |= names - self._aliases
        self._local_functions = {
            n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        self.keys: set[str] = set()
        self.whole_dict_calls: set[str] = set()
        self.visit(tree)

    def _is_options(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Attribute):
            return node.attr == "options"
        if isinstance(node, ast.Name):
            return node.id in self._aliases or (
                node.id in _OPTION_NAMES and node.id not in self._not_options
            )
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            return self._is_options(node.values[0])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return node.func.id == "dict" and bool(node.args) and self._is_options(node.args[0])
        return False

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.ctx, ast.Load) and self._is_options(node.value):
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                self.keys.add(node.slice.value)
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        if (
            len(node.ops) == 1
            and isinstance(node.ops[0], (ast.In, ast.NotIn))
            and self._is_options(node.comparators[0])
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
        ):
            self.keys.add(node.left.value)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr in {"get", "pop", "setdefault"}
            and self._is_options(func.value)
        ):
            first = node.args[0] if node.args else None
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                self.keys.add(first.value)
        else:
            for index, argument in enumerate(node.args):
                if not self._is_options(argument):
                    continue
                literals = [
                    a.value
                    for a in node.args[index + 1 :]
                    if isinstance(a, ast.Constant) and isinstance(a.value, str)
                ]
                name = func.attr if isinstance(func, ast.Attribute) else ast.unparse(func)
                if literals:
                    # A helper given the dict and the key: ``_bool_option(o, "k", ...)``.
                    self.keys.add(literals[0])
                elif name not in self._local_functions:
                    self.whole_dict_calls.add(ast.unparse(func))
        self.generic_visit(node)


def _reads(source: str, aliases: frozenset[str] = frozenset()) -> _OptionReads:
    return _OptionReads(ast.parse(source), aliases)


def _module_reads(cls: type) -> _OptionReads:
    path = inspect.getsourcefile(cls)
    assert path is not None
    return _reads(Path(path).read_text())


def _function_reads(function: object) -> set[str]:
    """What a function handed a whole ``options`` dict reads from its first parameter."""
    tree = ast.parse(inspect.cleandoc("\n" + inspect.getsource(function)))  # type: ignore[arg-type]
    definition = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
    parameters = [a.arg for a in definition.args.args if a.arg not in {"self", "cls"}]
    aliases = frozenset(parameters[:1]) | frozenset(
        t.id
        for n in ast.walk(definition)
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    )
    return _OptionReads(definition, aliases).keys


@pytest.mark.parametrize("cls", SHIPPED, ids=lambda c: c.__name__)
def test_every_read_is_declared(cls: type[LLMProvider]) -> None:
    reads = _module_reads(cls)
    undeclared = reads.keys - cls.option_keys
    assert not undeclared, (
        f"{cls.__name__} reads options {sorted(undeclared)} it does not declare in "
        f"option_keys: a provider refusing unknown options keys would refuse them"
    )


@pytest.mark.parametrize("cls", SHIPPED, ids=lambda c: c.__name__)
def test_every_whole_dict_reader_is_scanned(cls: type[LLMProvider]) -> None:
    known = _WHOLE_DICT_READERS.get(cls, {})
    unscanned = _module_reads(cls).whole_dict_calls - set(known)
    assert not unscanned, (
        f"{cls.__name__} hands its whole options dict to {sorted(unscanned)}, whose "
        f"reads this guard cannot see: add it to _WHOLE_DICT_READERS"
    )
    for name, function in known.items():
        undeclared = _function_reads(function) - cls.option_keys
        assert not undeclared, f"{name} reads {sorted(undeclared)}, undeclared on {cls.__name__}"


def test_the_scan_finds_reads_in_every_form() -> None:
    """Positive control: each form of read is found, and a wire dict is not one."""
    reads = _reads(
        "def f(config, options):\n"
        "    a = config.options.get('direct')\n"
        "    b = config.options['indexed']\n"
        "    opts = config.options or {}\n"
        "    c = opts.get('aliased')\n"
        "    d = 'tested' in config.options\n"
        "    e = _bool_option(config.options, 'helper', True)\n"
        "    g = options.get('parameter')\n"
        "    AwsSessionConfig.from_dict(config.options)\n"
        "def h():\n"
        "    wire = {}\n"
        "    wire['written'] = 1\n"
    )
    assert reads.keys == {"direct", "indexed", "aliased", "tested", "helper", "parameter"}
    assert reads.whole_dict_calls == {"AwsSessionConfig.from_dict"}
    assert _function_reads(AwsSessionConfig.from_dict) >= {"region_name", "endpoint_url"}


def test_an_undeclared_read_fails_the_check() -> None:
    """Positive control: the check is not vacuous."""

    class Undeclared(AsyncLLMProvider):  # type: ignore[misc]
        option_keys = frozenset({"declared"})

    reads = _reads("x = config.options.get('declared')\ny = config.options.get('forgotten')\n")
    assert reads.keys - Undeclared.option_keys == {"forgotten"}


@pytest.fixture
def registered_custom_provider() -> Iterator[type[AsyncLLMProvider]]:
    class ConsumerProvider(EchoProvider):
        option_keys = EchoProvider.option_keys | {"acme_knob"}

    LLMProviderFactory.register_provider("acme-consumer", ConsumerProvider)
    try:
        yield ConsumerProvider
    finally:
        _provider_registry.unregister("acme-consumer")


def test_a_registered_provider_s_keys_are_known(
    registered_custom_provider: type[AsyncLLMProvider],
) -> None:
    readers = option_key_readers()
    assert readers["acme_knob"] == ("acme-consumer",)
    assert "anthropic" in readers["system_message_policy"]
