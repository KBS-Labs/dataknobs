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
  noticed.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from tests._workspace import ROOT, load_toml

PROBE = ROOT / "tests" / "_declared_import_probe.py"

#: Extras for working on a package, not for using it.
DEVELOPMENT_EXTRAS = frozenset({"dev"})

#: Enough at once to keep this to seconds without taking the whole machine.
WORKERS = 5


@cache
def _projects() -> dict[str, tuple[Path, dict[str, Any]]]:
    """Each workspace distribution's directory and ``[project]`` table."""
    projects: dict[str, tuple[Path, dict[str, Any]]] = {}
    for pyproject in sorted(ROOT.glob("packages/*/pyproject.toml")):
        project = load_toml(pyproject)["project"]
        projects[canonicalize_name(project["name"])] = (pyproject.parent, project)
    return projects


DISTRIBUTIONS = sorted(_projects())


def _import_package(distribution: str) -> str:
    """The one import package a workspace distribution ships."""
    source = _projects()[distribution][0] / "src"
    [package] = [init.parent.name for init in source.glob("*/__init__.py")]
    return package


def _modules(distribution: str) -> list[str]:
    """Every module a workspace distribution ships, each package first.

    Listed from the files rather than with ``pkgutil``, which does not go into
    a directory without an ``__init__.py`` although Python imports from one.
    """
    source = _projects()[distribution][0] / "src"
    return sorted(
        ".".join(path.relative_to(source).with_suffix("").parts).removesuffix(".__init__")
        for path in source.rglob("*.py")
        if path.name != "__main__.py"
    )


@cache
def _import_names() -> dict[str, frozenset[str]]:
    """The top-level names each installed distribution supplies."""
    names: dict[str, set[str]] = {}
    for name, distributions in metadata.packages_distributions().items():
        for distribution in distributions:
            names.setdefault(canonicalize_name(distribution), set()).add(name)
    # An editable install does not list its modules, so the workspace's own
    # packages are read from their source directories.
    names |= {d: {_import_package(d)} for d in _projects()}
    return {distribution: frozenset(found) for distribution, found in names.items()}


def _requirements(distribution: str, extra: str) -> list[Requirement]:
    """What ``distribution`` requires by itself, or what ``extra`` adds to that."""
    if distribution in _projects():
        # Not the installed metadata, which is as old as the last sync.
        project = _projects()[distribution][1]
        extras = {
            canonicalize_name(name): lines
            for name, lines in project.get("optional-dependencies", {}).items()
        }
        lines = extras.get(canonicalize_name(extra), []) if extra else project["dependencies"]
        found = [Requirement(line) for line in lines]
        return [r for r in found if r.marker is None or r.marker.evaluate({"extra": ""})]

    try:
        found = [Requirement(line) for line in metadata.requires(distribution) or []]
    except metadata.PackageNotFoundError:
        return []  # not installed: importing it fails, and that is reported
    plain = [r for r in found if r.marker is None or r.marker.evaluate({"extra": ""})]
    if not extra:
        return plain
    return [r for r in found if r not in plain and r.marker and r.marker.evaluate({"extra": extra})]


def _supplied(distribution: str, extras: Iterable[str] = ()) -> frozenset[str]:
    """The top-level names installing ``distribution[extras]`` makes importable."""
    installed: set[tuple[str, str]] = set()
    pending = [(distribution, ""), *((distribution, extra) for extra in extras)]
    while pending:
        item = pending.pop()
        if item in installed:
            continue
        installed.add(item)
        for requirement in _requirements(*item):
            name = canonicalize_name(requirement.name)
            pending += [(name, ""), *((name, extra) for extra in requirement.extras)]
    names = _import_names()
    return frozenset().union(*(names.get(name, frozenset()) for name, _ in installed))


def _optional(distribution: str, without: Iterable[str] = ()) -> frozenset[str]:
    """The names the package's own extras supply, leaving out ``without``."""
    extras = _projects()[distribution][1].get("optional-dependencies", {})
    return _supplied(distribution, set(extras) - DEVELOPMENT_EXTRAS - set(without))


def _hidden(distribution: str) -> frozenset[str]:
    """Names some installed distribution supplies and this one does not declare.

    Only names known to belong to a distribution. The standard library has
    modules ``sys.stdlib_module_names`` leaves out, such as the generated
    ``_sysconfigdata_*``, and hiding every unrecognised name hides those too.
    """
    known = frozenset().union(*_import_names().values())
    return known - _supplied(distribution) - sys.stdlib_module_names


def _probe(distribution: str) -> dict[str, Any]:
    spec = {"modules": _modules(distribution), "hidden": sorted(_hidden(distribution))}
    result = subprocess.run(
        [sys.executable, "-I", str(PROBE)],
        input=json.dumps(spec),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report: dict[str, Any] = json.loads(result.stdout.splitlines()[-1])
    return report


@pytest.fixture(scope="module")
def reports() -> dict[str, dict[str, Any]]:
    """What the probe found for each distribution."""
    with ThreadPoolExecutor(WORKERS) as pool:
        return dict(zip(DISTRIBUTIONS, pool.map(_probe, DISTRIBUTIONS), strict=True))


def _undeclared(
    distribution: str, report: dict[str, Any], optional: frozenset[str]
) -> dict[str, str]:
    """The modules that failed for a reason ``optional`` does not explain."""
    return {
        module: failure["error"]
        for module, failure in report["failed"].items()
        if module == _import_package(distribution)
        or (failure["missing"] or "").partition(".")[0] not in optional
    }


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_every_module_imports(distribution: str, reports: dict[str, dict[str, Any]]) -> None:
    undeclared = _undeclared(distribution, reports[distribution], _optional(distribution))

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

    modules = _modules(distribution)
    assert _import_package(distribution) in modules
    below_a_failure = {
        m for m in modules if m.startswith(tuple(f"{failed}." for failed in report["failed"]))
    }
    assert {*report["imported"], *report["failed"]} == set(modules) - below_a_failure


def test_a_module_needing_an_undeclared_extra_is_refused(
    reports: dict[str, dict[str, Any]],
) -> None:
    """The control: the same failures, judged as though no extra supplied them."""
    distribution = "dataknobs-llm"
    optional = _optional(distribution, without={"fsm", "all"})

    undeclared = _undeclared(distribution, reports[distribution], optional)

    assert set(undeclared) == {
        "dataknobs_llm.conversations.flow.adapter",
        "dataknobs_llm.fsm_integration",
    }


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_no_extra_excuses_an_import_of_pytest(distribution: str) -> None:
    """Several packages list pytest in an extra, which must not make it optional.

    Fails when an extra for development is added under a name
    ``DEVELOPMENT_EXTRAS`` does not have.
    """
    assert "pytest" not in _optional(distribution)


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
    directory, project = _projects()[distribution]
    extras = set(project.get("optional-dependencies", {})) - DEVELOPMENT_EXTRAS - set(without)
    declared = {
        canonicalize_name(requirement.name)
        for extra in ("", *extras)
        for requirement in _requirements(distribution, extra)
    }
    siblings = {_import_package(d): d for d in _projects() if d != distribution}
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
