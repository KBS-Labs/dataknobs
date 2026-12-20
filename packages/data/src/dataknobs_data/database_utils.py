# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Utility functions for database operations."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

from .query import Query, is_storage_key_field, queried_value, sort_key_for
from .records import Record

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .query import SortSpec

T = TypeVar("T")


def ensure_record_id(record: Record, record_id: str) -> Record:
    """Ensure a record has its storage ID set.

    Helper method for backends to ensure records have their storage IDs set
    when returning from storage operations like search.

    Args:
        record: The record to check
        record_id: The storage ID that should be set on the record

    Returns:
        The record with storage_id guaranteed to be set
    """
    if not record.has_storage_id() or record.storage_id != record_id:
        record = record.copy(deep=True)
        record.storage_id = record_id
    return record


def sort_in_memory(
    items: list[T],
    sort_specs: Sequence[SortSpec],
    record_of: Callable[[T], Record],
    storage_key_of: Callable[[T], str | None],
) -> None:
    """Sort ``items`` in place by ``sort_specs``, the first spec leading.

    The one in-memory sort every Python-side search path uses. A field's
    values are ordered by :func:`~dataknobs_data.query.sort_key_for`, so a
    sort agrees with what ``Filter.matches`` says of the same values. The
    reserved storage-key field sorts by the storage key, never a shadowed
    ``data["id"]`` value. A record with no value for a field sorts after every
    record with one, ascending or descending.

    Args:
        items: What is sorted --- records, or ``(id, record)`` pairs.
        sort_specs: The query's sort specs.
        record_of: The record an item holds.
        storage_key_of: The storage key an item is held under.
    """
    for sort_spec in reversed(sort_specs):
        reverse = sort_spec.order.value == "desc"
        if is_storage_key_field(sort_spec.field):
            items.sort(key=lambda item: storage_key_of(item) or "", reverse=reverse)
        else:
            # A record with no value for the field --- a missing key or a
            # ``None`` --- sorts last in either direction, as every SQL engine
            # is asked to place it, and in the order the earlier keys left it.
            pairs = [
                (queried_value(record_of(item), sort_spec.field, None), item) for item in items
            ]
            present = [pair for pair in pairs if pair[0] is not None]
            key = sort_key_for(value for value, _ in present)
            ordered = sorted(present, key=lambda pair: key(pair[0]), reverse=reverse)
            items[:] = [item for _, item in ordered] + [
                item for value, item in pairs if value is None
            ]


def process_search_results(
    results: list[tuple[str, Record]], query: Query, deep_copy: bool = True
) -> list[Record]:
    """Process search results with standard operations.

    Helper method for backends to process search results consistently:
    1. Ensures records have their IDs set
    2. Applies sorting
    3. Applies offset and limit
    4. Applies field projection
    5. Returns deep copies if requested

    Args:
        results: List of (id, record) tuples
        query: The query with sorting, pagination, and projection specs
        deep_copy: Whether to return deep copies of records

    Returns:
        Processed list of records
    """
    sort_in_memory(
        results,
        query.sort_specs,
        record_of=lambda item: item[1],
        storage_key_of=lambda item: item[0],
    )

    # Extract records and ensure they have their IDs
    records = []
    for record_id, record in results:
        processed_record = ensure_record_id(record, record_id)
        if deep_copy:
            processed_record = processed_record.copy(deep=True)
        records.append(processed_record)

    # Apply offset and limit.  Use ``is not None`` so the caller-facing
    # boundary value ``limit=0`` (Python-slice semantics: empty result)
    # is respected instead of being silently treated as "no limit".
    if query.offset_value is not None:
        records = records[query.offset_value :]
    if query.limit_value is not None:
        records = records[: query.limit_value]

    # Apply field projection
    if query.fields:
        records = [record.project(query.fields) for record in records]

    return records
