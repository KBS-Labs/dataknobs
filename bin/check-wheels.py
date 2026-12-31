#!/usr/bin/env python3
"""Check built wheels as their installers will get them, before they are uploaded.

A version on PyPI cannot be replaced, and nothing else here imports a wheel: the
quality gate imports the source tree. For each package about to be uploaded:

1. The wheel in ``dist/`` holds every file of the package's source tree, byte for
   byte, and states the requirements its ``pyproject.toml`` does, those of its
   extras included. This is what notices a missing data file, and a ``dist/``
   built before the last change.
2. Every module imports, in an environment holding that wheel and what it
   requires and nothing else. A module may need a distribution one of the
   package's own extras supplies; the package itself may not.

The other workspace packages in that environment are the *lowest* versions the
requirements admit, and a version already on PyPI is taken from PyPI even when
``dist/`` has the same one. Otherwise a package using something its sibling has
not released yet passes here and fails for everybody who installs it. Those the
extras ask for have to be public or on their way too, but are not installed.

A package with its wheel and source archive both on PyPI has nothing to upload
and is skipped. When only one of them is there, what ``dist/`` holds under that
name has to be the same file. Nothing else here looks at a source archive.

Usage:
    uv run --all-packages python bin/check-wheels.py              every package
    uv run --all-packages python bin/check-wheels.py common data  what is about to be uploaded
    uv run --all-packages python bin/check-wheels.py --local      every sibling from dist/
    uv run --all-packages python bin/check-wheels.py --published  what PyPI serves now

``--all-packages`` because what an extra supplies is read from the distributions
installed here. Without one of them, a module needing it is reported as failing.

``--local`` is for between releases, when the versions here are already public
and there would be nothing to check. It cannot see a sibling's missing release.

Exits 1 when a package fails, and when PyPI cannot be asked.
"""

# No `from __future__ import annotations`: the tests load this file by path, and a
# dataclass with text annotations looks its module up in `sys.modules`.

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from email.message import Message
from email.parser import BytesParser
from functools import cached_property
from importlib import metadata
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parent.parent
PROBE = Path(__file__).resolve().parent / "_declared_import_probe.py"

#: Extras for working on a package, not for using it.
DEVELOPMENT_EXTRAS = frozenset({"dev"})

#: Enough at once to keep this under a minute without taking the whole machine.
WORKERS = 5

#: Seconds. A new environment has no bytecode, so its first import is slow.
INSTALL_TIMEOUT = 600
IMPORT_TIMEOUT = 300
LOOKUP_TIMEOUT = 30

#: One version's record is well under a megabyte.
MAX_RECORD_BYTES = 10_000_000


class CheckError(Exception):
    """A reason a package should not be published."""


# -- what the workspace declares ----------------------------------------------


def _applying(lines: Iterable[str], extras: Iterable[str] = ()) -> list[Requirement]:
    """The requirements that apply here when ``extras`` are asked for."""
    asked = ["", *extras]
    return [
        r
        for r in map(Requirement, lines)
        if r.marker is None or any(r.marker.evaluate({"extra": extra}) for extra in asked)
    ]


def _asked_for(
    distribution: str, extra: str, stated: Callable[[str], Iterable[Requirement]]
) -> set[tuple[str, frozenset[str], str]]:
    """What ``distribution[extra]`` requires, given what is ``stated`` for each extra.

    A build writes out an extra naming others of the same package, so those are
    followed. Names are compared as an index does, not as they are spelled.
    """
    found: set[tuple[str, frozenset[str], str]] = set()
    followed: set[str] = set()
    pending = {"", extra}
    while pending:
        current = pending.pop()
        followed.add(current)
        for requirement in stated(current):
            name = canonicalize_name(requirement.name)
            extras = frozenset(canonicalize_name(e) for e in requirement.extras)
            if name == distribution:
                pending |= extras - followed
            else:
                found.add((name, extras, requirement.url or str(requirement.specifier)))
    return found


@dataclass(frozen=True)
class Workspace:
    """The packages under ``packages/``, by distribution name."""

    root: Path = ROOT

    @cached_property
    def projects(self) -> dict[str, tuple[Path, dict[str, Any]]]:
        """Each distribution's directory and ``[project]`` table."""
        projects: dict[str, tuple[Path, dict[str, Any]]] = {}
        for pyproject in sorted(self.root.glob("packages/*/pyproject.toml")):
            project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
            projects[canonicalize_name(project["name"])] = (pyproject.parent, project)
        return projects

    def import_package(self, distribution: str) -> str:
        """The one import package a distribution ships."""
        source = self.projects[distribution][0] / "src"
        [package] = [init.parent.name for init in source.glob("*/__init__.py")]
        return package

    def modules(self, distribution: str) -> list[str]:
        """Every module a distribution ships, each package first."""
        return modules_under(self.projects[distribution][0] / "src")

    @cached_property
    def import_names(self) -> dict[str, frozenset[str]]:
        """The top-level names each installed distribution supplies."""
        names: dict[str, set[str]] = {}
        for name, distributions in metadata.packages_distributions().items():
            for distribution in distributions:
                names.setdefault(canonicalize_name(distribution), set()).add(name)
        # An editable install does not list its modules, so the workspace's own
        # packages are read from their source directories.
        names |= {d: {self.import_package(d)} for d in self.projects}
        return {distribution: frozenset(found) for distribution, found in names.items()}

    def requirements(self, distribution: str, extra: str = "") -> list[Requirement]:
        """What ``distribution`` requires by itself, or what ``extra`` adds to that."""
        if distribution in self.projects:
            # Not the installed metadata, which is as old as the last sync.
            project = self.projects[distribution][1]
            extras = {
                canonicalize_name(name): lines
                for name, lines in project.get("optional-dependencies", {}).items()
            }
            return _applying(
                extras.get(canonicalize_name(extra), [])
                if extra
                else project.get("dependencies", [])
            )

        try:
            lines = metadata.requires(distribution) or []
        except metadata.PackageNotFoundError:
            return []  # not installed: importing it fails, and that is reported
        plain = _applying(lines)
        if not extra:
            return plain
        return [
            r
            for r in map(Requirement, lines)
            if r not in plain and r.marker and r.marker.evaluate({"extra": extra})
        ]

    def supplied(self, distribution: str, extras: Iterable[str] = ()) -> frozenset[str]:
        """The top-level names installing ``distribution[extras]`` makes importable."""
        installed: set[tuple[str, str]] = set()
        pending = [(distribution, ""), *((distribution, extra) for extra in extras)]
        while pending:
            item = pending.pop()
            if item in installed:
                continue
            installed.add(item)
            for requirement in self.requirements(*item):
                name = canonicalize_name(requirement.name)
                pending += [(name, ""), *((name, extra) for extra in requirement.extras)]
        names = self.import_names
        return frozenset().union(*(names.get(name, frozenset()) for name, _ in installed))

    def extras(self, distribution: str, without: Iterable[str] = ()) -> frozenset[str]:
        """The extras for using a distribution, leaving out ``without``."""
        declared = self.projects[distribution][1].get("optional-dependencies", {})
        return frozenset(declared) - DEVELOPMENT_EXTRAS - frozenset(without)

    def optional(self, distribution: str, without: Iterable[str] = ()) -> frozenset[str]:
        """The names only the package's own extras supply, leaving out ``without``.

        Not what the package requires anyway: that is installed, so a module
        missing from it is a fault and not an extra nobody asked for.
        """
        with_extras = self.supplied(distribution, self.extras(distribution, without))
        return with_extras - self.supplied(distribution)

    def undeclared(
        self, distribution: str, report: Mapping[str, Any], optional: Collection[str]
    ) -> dict[str, str]:
        """The modules that failed for a reason ``optional`` does not explain."""
        return {
            module: failure["error"]
            for module, failure in report["failed"].items()
            if module == self.import_package(distribution)
            or (failure["missing"] or "").partition(".")[0] not in optional
        }


def modules_under(directory: Path, package: str = "") -> list[str]:
    """Every module below ``directory``, or below ``package`` in it, packages first.

    Listed from the files rather than with ``pkgutil``, which does not go into a
    directory without an ``__init__.py`` although Python imports from one.
    """
    return sorted(
        ".".join(path.relative_to(directory).with_suffix("").parts).removesuffix(".__init__")
        for path in (directory / package).rglob("*.py")
        if path.name != "__main__.py"
    )


def probe(
    python: Path | str, modules: Sequence[str], hidden: Collection[str] = (), **options: Any
) -> dict[str, Any]:
    """Import ``modules`` in a process of their own; see ``_declared_import_probe``."""
    result = subprocess.run(
        [str(python), "-I", str(PROBE)],
        input=json.dumps({"modules": list(modules), "hidden": sorted(hidden)}),
        capture_output=True,
        text=True,
        timeout=IMPORT_TIMEOUT,
        check=False,
        **options,
    )
    if result.returncode != 0:
        raise CheckError(f"importing its modules ended the process:\n{result.stderr[-2000:]}")
    report: dict[str, Any] = json.loads(result.stdout.splitlines()[-1])
    return report


# -- what has been built, and what is public ----------------------------------


@dataclass(frozen=True)
class Release:
    """What an index holds of one version."""

    requires: list[str]
    #: The SHA-256 of each file, by file name.
    files: dict[str, str]


@dataclass(frozen=True)
class Index:
    """A package index, by default PyPI."""

    records: str = "https://pypi.org/pypi"
    simple: str = "https://pypi.org/simple"

    def release(self, distribution: str, version: str) -> Release | None:
        """A published version, or None when no file of it is published."""
        name = f"{distribution} {version}"
        url = f"{self.records}/{distribution}/{version}/json"
        try:
            with urllib.request.urlopen(url, timeout=LOOKUP_TIMEOUT) as response:
                body = response.read(MAX_RECORD_BYTES)
            record = json.loads(body)
            return Release(
                requires=record["info"]["requires_dist"] or [],
                files={f["filename"]: f["digests"]["sha256"] for f in record["urls"]},
            )
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise CheckError(f"PyPI did not say whether {name} is public: {error}") from error
        except (OSError, ValueError, KeyError) as error:
            raise CheckError(f"PyPI did not say whether {name} is public: {error}") from error


@dataclass(frozen=True)
class Wheels:
    """The wheels in ``dist/`` for the versions the workspace is at."""

    workspace: Workspace
    dist: Path

    def version(self, distribution: str) -> str:
        """The version ``pyproject.toml`` gives."""
        return str(self.workspace.projects[distribution][1]["version"])

    def path(self, distribution: str) -> Path:
        """The wheel, which has to have been built."""
        path = self.dist / self.uploads(distribution)[0]
        if not path.is_file():
            raise CheckError(f"{path.name} is not in {self.dist}: build it first")
        return path

    def uploads(self, distribution: str) -> tuple[str, str]:
        """The names of the wheel and the source archive, which go up together."""
        stem = f"{distribution.replace('-', '_')}-{self.version(distribution)}"
        return f"{stem}-py3-none-any.whl", f"{stem}.tar.gz"

    def metadata(self, distribution: str) -> Message:
        """The wheel's own metadata."""
        with zipfile.ZipFile(self.path(distribution)) as wheel:
            [name] = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
            return BytesParser().parsebytes(wheel.read(name))

    def requires(self, distribution: str) -> list[str]:
        """The requirements the wheel's metadata states."""
        return self.metadata(distribution).get_all("Requires-Dist") or []

    def check_contents(self, distribution: str) -> None:
        """Refuse a wheel that is not what the source tree would build now."""
        source = self.workspace.projects[distribution][0] / "src"
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "."],
            cwd=source,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split("\0")
        expected = {n: (source / n).read_bytes() for n in listed if n and (source / n).is_file()}
        with zipfile.ZipFile(self.path(distribution)) as wheel:
            held = {n: wheel.read(n) for n in wheel.namelist() if ".dist-info/" not in n}

        problems = [f"missing: {n}" for n in sorted(expected.keys() - held.keys())]
        problems += [f"not in the source: {n}" for n in sorted(held.keys() - expected.keys())]
        problems += [
            f"differs from the source: {n}"
            for n in sorted(expected.keys() & held.keys())
            if expected[n] != held[n]
        ]
        problems += self._differing_requirements(distribution)
        if problems:
            shown = "\n".join(f"  {problem}" for problem in problems[:10])
            more = f"\n  and {len(problems) - 10} more" if len(problems) > 10 else ""
            raise CheckError(f"the wheel is not what the source builds; rebuild it:\n{shown}{more}")

    def _differing_requirements(self, distribution: str) -> list[str]:
        lines = self.requires(distribution)
        declared = self.workspace.projects[distribution][1].get("optional-dependencies", {})
        provided = self.metadata(distribution).get_all("Provides-Extra") or []
        return [
            "requires something other than what pyproject.toml declares"
            + (f" for the extra {extra}" if extra else "")
            for extra in ["", *sorted({canonicalize_name(e) for e in [*declared, *provided]})]
            if _asked_for(distribution, extra, lambda e: _applying(lines, [e]))
            != _asked_for(
                distribution, extra, lambda e: self.workspace.requirements(distribution, e)
            )
        ]


# -- the check ----------------------------------------------------------------


@dataclass(frozen=True)
class Checker:
    """Checks each of ``uploading`` against what will be public beside it."""

    wheels: Wheels
    uploading: frozenset[str]
    index: Index = field(default_factory=Index)
    local: bool = False

    @property
    def workspace(self) -> Workspace:
        """The workspace the wheels were built from."""
        return self.wheels.workspace

    def siblings(self, distribution: str, extras: Iterable[str] = ()) -> dict[str, str]:
        """A constraint for each workspace package ``distribution[extras]`` brings.

        The lowest version every requirement admits. Raising one can change what
        that package itself requires, so this goes round until nothing moves.
        """
        chosen: dict[str, tuple[Version, str, list[str]]] = {}
        asked: dict[str, set[str]] = {}
        pending = [(distribution, r) for r in _applying(self.wheels.requires(distribution), extras)]
        while pending:
            wanted_by, requirement = pending.pop()
            name = canonicalize_name(requirement.name)
            if name not in self.workspace.projects or name == distribution:
                continue
            wanted = asked.setdefault(name, set())
            moved = not requirement.extras <= wanted
            wanted |= requirement.extras
            floor = self._floor(requirement, name)
            if floor and (name not in chosen or Version(floor) > chosen[name][0]):
                chosen[name] = (Version(floor), *self._source(wanted_by, name, floor))
                moved = True
            if moved and name in chosen:
                pending += [(name, r) for r in _applying(chosen[name][2], wanted)]
        if unnamed := sorted(asked.keys() - chosen.keys()):
            raise CheckError(f"nothing names a lowest version of {', '.join(unnamed)}")
        return {name: constraint for name, (_, constraint, _) in chosen.items()}

    def _floor(self, requirement: Requirement, name: str) -> str | None:
        """The lowest version admitted, or None when the requirement names none.

        An extra may ask for another of a sibling's extras and leave the version
        to the package's own requirement.
        """
        if self.local:
            return self.wheels.version(name)
        lowest = [s.version for s in requirement.specifier if s.operator in {">=", "==", "~="}]
        return max(lowest, key=Version, default=None)

    def _source(self, wanted_by: str, name: str, version: str) -> tuple[str, list[str]]:
        """The constraint selecting ``version`` of a sibling, and what it requires."""
        if not self.local:
            published = self.index.release(name, version)
            if published is not None:
                return f"{name}=={version}", published.requires
            if name not in self.uploading or Version(version) != Version(self.wheels.version(name)):
                raise CheckError(
                    f"{wanted_by} needs {name} {version}, which is not public and is not"
                    " being uploaded, so nobody could install this"
                )
        return f"{name} @ {self.wheels.path(name).as_uri()}", self.wheels.requires(name)

    def published(self, distribution: str) -> dict[str, str]:
        """The files of this version that are public already, with their SHA-256."""
        release = self.index.release(distribution, self.wheels.version(distribution))
        return release.files if release else {}

    def unpublished(self, distribution: str) -> list[str]:
        """The files of this version still to be uploaded."""
        public = self.published(distribution)
        return [name for name in self.wheels.uploads(distribution) if name not in public]

    def _check_uploaded_half(self, distribution: str) -> None:
        """Refuse to complete a version with files built from something else."""
        for name, digest in self.published(distribution).items():
            path = self.wheels.dist / name
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise CheckError(
                    f"{name} is already on PyPI with other contents, so the rest of this"
                    " version would not match it: raise the version"
                )

    def check_built(self, distribution: str) -> int:
        """Check the wheel in ``dist/``; the number of modules that import."""
        if not self.local:
            self._check_uploaded_half(distribution)
        self.wheels.check_contents(distribution)
        target = f"{distribution} @ {self.wheels.path(distribution).as_uri()}"
        # From the source, not the wheel: a wheel cannot name what it lacks.
        modules = self.workspace.modules(distribution)
        # Only that they can be had: what an extra adds is not installed.
        self.siblings(distribution, self.workspace.extras(distribution))
        return self._import(distribution, target, self.siblings(distribution), modules)

    def check_published(self, distribution: str) -> int:
        """Check what the index serves; the number of modules that import."""
        version = self.wheels.version(distribution)
        if missing := self.unpublished(distribution):
            raise CheckError(f"not on the index: {', '.join(missing)}")
        # The source has moved on since that version, so its modules are the
        # ones that were installed.
        return self._import(distribution, f"{distribution}=={version}", {}, None)

    def _import(
        self,
        distribution: str,
        target: str,
        constraints: Mapping[str, str],
        modules: Sequence[str] | None,
    ) -> int:
        with tempfile.TemporaryDirectory(prefix="check-wheels-") as directory:
            here = Path(directory)
            environment = here / "env"
            listed = here / "constraints.txt"
            listed.write_text("\n".join(constraints.values()), encoding="utf-8")
            python = environment / "bin" / "python"
            options: dict[str, Any] = {"cwd": here, "env": _environment()}
            _uv(["venv", "--no-project", "-p", sys.executable, str(environment)], options)
            index = ["--default-index", self.index.simple]
            # uv keeps the list of a package's versions for some minutes, which
            # would hide one uploaded since.
            for name in self.workspace.projects:
                index += ["--refresh-package", name]
            into = ["-p", str(python), "-c", str(listed)]
            _uv(["pip", "install", *index, *into, target], options)

            if modules is None:
                [installed] = environment.glob("lib/python*/site-packages")
                modules = modules_under(installed, self.workspace.import_package(distribution))
            report = probe(python, modules, **options)
        failed = self.workspace.undeclared(
            distribution, report, self.workspace.optional(distribution)
        )
        if failed:
            shown = "\n".join(f"  {module}: {error}" for module, error in failed.items())
            beside = ", ".join(sorted(constraints.values())) or "nothing chosen here"
            raise CheckError(f"these do not import:\n{shown}\n  installed beside: {beside}")
        return len(report["imported"])


def _environment() -> dict[str, str]:
    """This process's environment, without what must not reach the other one.

    An active environment or ``PYTHONPATH`` would supply packages the wheel does
    not bring. The publishing credentials are not for the code being imported.
    """
    dropped = {"VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"}
    return {
        name: value
        for name, value in os.environ.items()
        if name not in dropped and not name.startswith("UV_PUBLISH_")
    }


def _uv(arguments: Sequence[str], options: Mapping[str, Any]) -> None:
    result = subprocess.run(
        ["uv", *arguments, "--no-config", "--quiet"],
        capture_output=True,
        text=True,
        timeout=INSTALL_TIMEOUT,
        check=False,
        **options,
    )
    if result.returncode != 0:
        raise CheckError(f"it does not install:\n{result.stderr.strip()[-2000:]}")


def run(checker: Checker, *, published: bool = False) -> bool:
    """Check every package being uploaded, printing each verdict; whether all passed."""

    def verdict(distribution: str) -> tuple[str, str]:
        version = checker.wheels.version(distribution)
        try:
            if published:
                count = checker.check_published(distribution)
            elif not checker.local and not checker.unpublished(distribution):
                return "skipped", f"{distribution} {version}: already on PyPI, nothing to upload"
            else:
                count = checker.check_built(distribution)
        except (CheckError, subprocess.TimeoutExpired, zipfile.BadZipFile) as error:
            return "failed", f"{distribution} {version}: {error}"
        return "passed", f"{distribution} {version}: {count} modules import"

    with ThreadPoolExecutor(WORKERS) as pool:
        verdicts = list(pool.map(verdict, sorted(checker.uploading)))
    marks = {"passed": "✓", "skipped": "-", "failed": "✗"}
    for outcome, message in verdicts:
        print(f"{marks[outcome]} {message}")

    outcomes = [outcome for outcome, _ in verdicts]
    if "failed" in outcomes:
        print(f"\n{outcomes.count('failed')} of {len(outcomes)} packages failed")
        return False
    if "passed" not in outcomes:
        print("\nNothing to check: every version is already on PyPI (see --local)")
    return True


def main(argv: Sequence[str] | None = None) -> int:
    """Check the named packages; 0 when each of them may be uploaded."""
    parser = argparse.ArgumentParser(description="Check built wheels before they are uploaded.")
    parser.add_argument("packages", nargs="*", help="directories under packages/ (default: all)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local", action="store_true", help="take every sibling from dist/")
    mode.add_argument("--published", action="store_true", help="check what PyPI serves instead")
    arguments = parser.parse_args(argv)
    if shutil.which("uv") is None:
        parser.error("uv is not installed")

    workspace = Workspace()
    by_directory = {path.name: name for name, (path, _) in workspace.projects.items()}
    unknown = sorted(set(arguments.packages) - by_directory.keys())
    if unknown:
        parser.error(f"no such package: {', '.join(unknown)}")
    chosen = arguments.packages or by_directory
    checker = Checker(
        wheels=Wheels(workspace, ROOT / "dist"),
        uploading=frozenset(by_directory[directory] for directory in chosen),
        local=arguments.local,
    )
    return 0 if run(checker, published=arguments.published) else 1


if __name__ == "__main__":
    sys.exit(main())
