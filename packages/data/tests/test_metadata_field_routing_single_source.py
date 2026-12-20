"""Single-source guard for the ``metadata.`` field-prefix routing.

The rule "a field prefixed ``metadata.`` addresses the record's metadata, every
other non-storage-key field its data" is one policy. It lives in exactly one
place — :func:`resolve_field_path` in ``query.py`` — so no two backends, and no
filter and sort of one backend, can disagree on where a field lives.

The guard fails if any module re-opens the ``field.startswith("metadata.")``
literal inline, or reads a query's field with ``Record.get_value``, which
answers ``metadata.<key>`` from a data field named ``metadata``. It is
independent of the reserved-storage-key guard: the two policies target different
parts of a record and must not entangle.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import dataknobs_data
from dataknobs_data import RESERVED_KEY_FIELD, resolve_field_path
from dataknobs_data.backends.sql_base import resolve_json_column_and_path

_SRC = Path(dataknobs_data.__file__).parent

_LITERAL = re.compile(r"""startswith\(\s*['"]metadata\.['"]\s*\)""")
_READ = re.compile(r"""get_(?:nested_)?value\(\s*(?:self\.)?(?:\w*filter\w*|\w*spec)\.field\b""")


def _offenders(pattern: re.Pattern[str]) -> list[str]:
    return [
        f"{path.relative_to(_SRC)}:{lineno}"
        for path in sorted(_SRC.rglob("*.py"))
        if path.name != "query.py"  # the single source of truth
        for lineno, line in enumerate(path.read_text().splitlines(), 1)
        if pattern.search(line)
    ]


def test_no_module_open_codes_the_metadata_prefix_literal() -> None:
    offenders = _offenders(_LITERAL)
    assert not offenders, f"call resolve_field_path() instead: {offenders}"


def test_no_module_reads_a_querys_field_with_get_value() -> None:
    offenders = _offenders(_READ)
    assert not offenders, f"call queried_value() instead: {offenders}"


@pytest.mark.parametrize(
    "line",
    [
        "field_value = record.get_value(filter.field)",
        "value = record.get_value(self.filter.field)",
        "pairs = [(record_of(item).get_value(sort_spec.field), item)]",
    ],
)
def test_the_guard_sees_a_read(line: str) -> None:
    assert _READ.search(line)


def test_resolve_field_path_routes_metadata_and_data() -> None:
    """Route ``metadata.<path>`` to the metadata and every other field to the
    data, stripping the prefix for the nested path.
    """
    assert resolve_field_path("metadata.tenant_id") == ("metadata", "tenant_id")
    assert resolve_field_path("metadata.a.b") == ("metadata", "a.b")
    assert resolve_field_path("config.timeout") == ("data", "config.timeout")
    assert resolve_field_path("status") == ("data", "status")
    # A field merely containing (not prefixed by) "metadata" is a data field.
    assert resolve_field_path("metadata_id") == ("data", "metadata_id")


def test_the_deprecated_name_still_answers() -> None:
    with pytest.warns(DeprecationWarning, match="resolve_field_path"):
        assert resolve_json_column_and_path("metadata.a.b") == ("metadata", "a.b")


def test_resolve_field_path_rejects_the_storage_key_field() -> None:
    """The reserved storage-key field is in neither half of a record.

    Passing it is a fail-loud ``ValueError``, not a silent mis-route to
    ``("data", "id")``, so a future caller cannot reopen the
    storage-key-shadowing footgun.
    """
    with pytest.raises(ValueError, match="reserved storage-key field"):
        resolve_field_path(RESERVED_KEY_FIELD)
