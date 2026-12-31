"""Every module of every package imports with only what the package declares.

The development environment installs everything, so an import of a distribution
that a package does not declare works here and fails for whoever installs the
package alone. Each package is therefore imported, module by module, in a child
process where every distribution outside its declared dependencies cannot be
found.

A module may need a distribution that one of the package's own extras supplies:
that is what a backend for an optional driver is. The package itself may not,
because then nothing in it can be imported without the extra. An extra holding
development tools excuses nothing: no shipped module is for its installers.

What this does not see:

- A distribution declared only by a dependency of the package counts as
  declared, since installing the package does install it. For the workspace's
  own packages that is not enough, and the source is read to say so: see
  ``test_every_imported_sibling_is_declared_directly``.
- An import inside a function is not run.
- Distributions sharing one top-level name (``google``) are hidden or found
  together.
- The source tree is imported, so a file missing from the built wheel is not
  noticed. ``bin/check-wheels.py`` looks at that before a release.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from packaging.utils import canonicalize_name

from tests._workspace import ROOT, load_bin_module

check_wheels = load_bin_module("check-wheels")
WORKSPACE = check_wheels.Workspace(ROOT)

DISTRIBUTIONS = sorted(WORKSPACE.projects)


def _hidden(distribution: str) -> frozenset[str]:
    """Names some installed distribution supplies and this one does not declare.

    Only names known to belong to a distribution. The standard library has
    modules ``sys.stdlib_module_names`` leaves out, such as the generated
    ``_sysconfigdata_*``, and hiding every unrecognised name hides those too.
    """
    known: frozenset[str] = frozenset().union(*WORKSPACE.import_names.values())
    declared: frozenset[str] = WORKSPACE.supplied(distribution)
    return known - declared - sys.stdlib_module_names


def _probe(distribution: str) -> dict[str, Any]:
    report: dict[str, Any] = check_wheels.probe(
        sys.executable, WORKSPACE.modules(distribution), _hidden(distribution)
    )
    return report


@pytest.fixture(scope="module")
def reports() -> dict[str, dict[str, Any]]:
    """What the probe found for each distribution."""
    with ThreadPoolExecutor(check_wheels.WORKERS) as pool:
        return dict(zip(DISTRIBUTIONS, pool.map(_probe, DISTRIBUTIONS), strict=True))


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_every_module_imports(distribution: str, reports: dict[str, dict[str, Any]]) -> None:
    undeclared = WORKSPACE.undeclared(
        distribution, reports[distribution], WORKSPACE.optional(distribution)
    )

    assert not undeclared, (
        f"with only what {distribution} declares installed, these do not import:\n"
        + "\n".join(f"  {module}: {error}" for module, error in undeclared.items())
        + "\nDeclare the distribution in the package's pyproject.toml, or import it"
        " where it is used and handle its absence. (If it is declared already, the"
        " environment is incomplete: uv sync --all-packages.)"
    )


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_the_probe_hid_what_it_was_told_to_and_tried_every_module(
    distribution: str, reports: dict[str, dict[str, Any]]
) -> None:
    """A probe that hid nothing, or tried nothing, would report no failures."""
    report = reports[distribution]
    assert _hidden(distribution)
    assert report["still_findable"] == []

    modules = WORKSPACE.modules(distribution)
    assert WORKSPACE.import_package(distribution) in modules
    below_a_failure = {
        m for m in modules if m.startswith(tuple(f"{failed}." for failed in report["failed"]))
    }
    assert {*report["imported"], *report["failed"]} == set(modules) - below_a_failure


def test_a_module_needing_an_undeclared_extra_is_refused(
    reports: dict[str, dict[str, Any]],
) -> None:
    """The control: the same failures, judged as though no extra supplied them."""
    distribution = "dataknobs-llm"
    optional = WORKSPACE.optional(distribution, without={"fsm", "all"})

    undeclared = WORKSPACE.undeclared(distribution, reports[distribution], optional)

    assert set(undeclared) == {
        "dataknobs_llm.conversations.flow.adapter",
        "dataknobs_llm.fsm_integration",
    }


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_no_extra_excuses_an_import_of_pytest(distribution: str) -> None:
    """Several packages list pytest in an extra, which must not make it optional.

    Fails when an extra for development is added under a name
    ``DEVELOPMENT_EXTRAS`` in ``bin/check-wheels.py`` does not have.
    """
    assert "pytest" not in WORKSPACE.optional(distribution)


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_no_extra_excuses_what_the_package_requires(distribution: str) -> None:
    """A required package is installed, so a module missing from it is a fault."""
    assert not WORKSPACE.optional(distribution) & WORKSPACE.supplied(distribution)


def _imported_on_load(tree: ast.AST) -> Iterator[str]:
    """The top-level names a module imports when it is itself imported.

    Not what a function imports when it is called, nor what only a type checker
    reads. An import inside a ``try`` or another ``if`` does run.
    """
    for node in ast.iter_child_nodes(tree):
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda():
                continue
            case ast.If(test=ast.Name(id="TYPE_CHECKING") | ast.Attribute(attr="TYPE_CHECKING")):
                for otherwise in node.orelse:
                    yield from _imported_on_load(ast.Module([otherwise], []))
                continue
            case ast.Import():
                yield from (alias.name.partition(".")[0] for alias in node.names)
            case ast.ImportFrom(module=str(module), level=0):
                yield module.partition(".")[0]
        yield from _imported_on_load(node)


def _undeclared_siblings(distribution: str, without: Iterable[str] = ()) -> dict[str, set[str]]:
    """Files importing a workspace package that ``distribution`` does not name.

    An extra may name it, except those for development and those in ``without``.
    """
    directory, _ = WORKSPACE.projects[distribution]
    declared = {
        canonicalize_name(requirement.name)
        for extra in ("", *WORKSPACE.extras(distribution, without))
        for requirement in WORKSPACE.requirements(distribution, extra)
    }
    siblings = {WORKSPACE.import_package(d): d for d in WORKSPACE.projects if d != distribution}
    undeclared: dict[str, set[str]] = {}
    for path in sorted((directory / "src").rglob("*.py")):
        names = set(_imported_on_load(ast.parse(path.read_text(encoding="utf-8"))))
        missing = {siblings[name] for name in names & siblings.keys()} - declared
        if missing:
            undeclared[str(path.relative_to(directory))] = missing
    return undeclared


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_every_imported_sibling_is_declared_directly(distribution: str) -> None:
    """A sibling that arrives through another one goes when that one drops it."""
    undeclared = _undeclared_siblings(distribution)

    assert not undeclared, (
        f"{distribution} imports workspace packages its pyproject.toml does not name:\n"
        + "\n".join(f"  {path}: {', '.join(sorted(n))}" for path, n in undeclared.items())
    )


def test_a_sibling_only_an_unlisted_extra_names_is_refused() -> None:
    """The control: the same source, judged as though the extra were not there."""
    undeclared = _undeclared_siblings("dataknobs-llm", without={"fsm"})

    assert "src/dataknobs_llm/conversations/flow/adapter.py" in undeclared
    assert set().union(*undeclared.values()) == {"dataknobs-fsm"}


def test_only_imports_that_run_on_load_are_read() -> None:
    source = """
from typing import TYPE_CHECKING
import typing
if TYPE_CHECKING:
    import for_checking
else:
    import at_runtime
if typing.TYPE_CHECKING:
    import for_checking_too
try:
    import guarded.submodule
except ImportError:
    pass
from . import relative
class Body:
    import in_a_class
def call():
    import when_called
"""
    assert set(_imported_on_load(ast.parse(source))) == {
        "typing",
        "at_runtime",
        "guarded",
        "in_a_class",
    }
