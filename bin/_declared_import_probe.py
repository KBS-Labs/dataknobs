"""Import a list of modules with some top-level names made unfindable.

Run as a script, in an interpreter of its own, by ``bin/check-wheels.py`` and by
``tests/test_packages_import_with_what_they_declare.py``: it edits the import
system of the process it runs in. It reads ``{"modules": [...], "hidden": [...]}`` from
stdin and writes a JSON report as the last line of stdout.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from collections.abc import Sequence
from importlib.machinery import ModuleSpec, PathFinder
from types import ModuleType


def _hide(hidden: frozenset[str]) -> None:
    """Make ``hidden`` top-level names answer as names nobody installed."""

    class WithoutHidden(PathFinder):
        # None, never an exception: `importlib.util.find_spec(name) is None` is
        # how code asks whether an optional dependency is there, and it has to
        # get the answer it would get from an environment without it.
        @classmethod
        def find_spec(
            cls, fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None
        ) -> ModuleSpec | None:
            if path is None and fullname.partition(".")[0] in hidden:
                return None
            return PathFinder.find_spec(fullname, path, target)

    sys.meta_path[:] = [WithoutHidden if f is PathFinder else f for f in sys.meta_path]
    # A `.pth` file can import a distribution before this script starts.
    for name in list(sys.modules):
        if name.partition(".")[0] in hidden:
            del sys.modules[name]


def _import(modules: Sequence[str]) -> tuple[list[str], dict[str, dict[str, str | None]]]:
    """The modules that import, and why each of the others does not.

    ``modules`` has each package before what is in it. What is below a package
    that failed is in neither: importing it only repeats that failure.
    """
    imported: list[str] = []
    failed: dict[str, dict[str, str | None]] = {}
    for name in modules:
        if name.startswith(tuple(f"{package}." for package in failed)):
            continue
        try:
            importlib.import_module(name)
        except (Exception, SystemExit) as error:
            missing = error.name if isinstance(error, ModuleNotFoundError) else None
            failed[name] = {"missing": missing, "error": f"{type(error).__name__}: {error}"}
        else:
            imported.append(name)
    return imported, failed


def main() -> None:
    spec = json.load(sys.stdin)
    _hide(frozenset(spec["hidden"]))
    still_findable = [name for name in spec["hidden"] if importlib.util.find_spec(name)]
    imported, failed = _import(spec["modules"])
    report = {"still_findable": still_findable, "imported": imported, "failed": failed}
    sys.stdout.write("\n" + json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
