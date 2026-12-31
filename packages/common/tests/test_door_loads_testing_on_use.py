"""``import dataknobs_common`` does not load the package's test helpers.

The package publishes names from ``dataknobs_common.testing``, whose skip
markers ask local services whether they are up as they are built. A process
that only wants the package should not pay for that, or depend on it working,
so the names are resolved when they are first used.

Each question about a fresh import is asked in a child process: pytest loads
``dataknobs_common.testing`` through its plugins before any test runs here.
"""

from __future__ import annotations

import subprocess
import sys

import dataknobs_common
from dataknobs_common import testing


def _run(script: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stderr


def test_importing_the_package_does_not_load_its_test_helpers() -> None:
    _run("""
import sys
import dataknobs_common

loaded = [name for name in sys.modules if name.startswith("dataknobs_common.testing")]
assert not loaded, loaded
""")


def test_importing_the_package_connects_to_nothing() -> None:
    """The control is in the child too: the hook does see a refused connection."""
    _run("""
import socket
import sys

attempts = []
sys.addaudithook(
    lambda event, args: attempts.append(args[1]) if event == "socket.connect" else None
)

import dataknobs_common

assert not attempts, attempts

with socket.socket() as probe:
    probe.connect_ex(("127.0.0.1", 1))
assert attempts, "the hook does not see connections"
""")


def test_the_testing_module_is_reachable_after_a_bare_import() -> None:
    _run("""
import dataknobs_common

assert callable(dataknobs_common.testing.is_package_available)
""")


def test_a_name_from_testing_is_the_same_object_on_the_package() -> None:
    published = set(dataknobs_common.__all__) & set(testing.__all__)
    assert {"is_package_available", "requires_ollama", "get_test_bot_config"} <= published

    assert dataknobs_common.testing is testing
    for name in published:
        assert getattr(dataknobs_common, name) is getattr(testing, name)


def test_the_package_lists_the_names_before_they_are_used() -> None:
    _run("""
import dataknobs_common

missing = set(dataknobs_common.__all__) - set(dir(dataknobs_common))
assert not missing, missing
""")


def test_an_unknown_name_is_still_an_attribute_error() -> None:
    assert not hasattr(dataknobs_common, "no_such_name")
