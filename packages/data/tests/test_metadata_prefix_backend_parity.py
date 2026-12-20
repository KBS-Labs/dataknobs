# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""``metadata.<key>`` is the record's metadata, on every backend.

Every filter and sort is asked of each backend over one corpus. One record has
a data field that is itself called ``metadata``: it is data, and no query naming
``metadata.<key>`` reads it. ``fields`` is likewise an ordinary name.
"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from dataknobs_common.testing import (
    requires_localstack,
    requires_postgres,
    requires_real_elasticsearch,
)

from dataknobs_data import Filter, Operator, Record
from dataknobs_data.backends.duckdb import AsyncDuckDBDatabase, SyncDuckDBDatabase
from dataknobs_data.backends.file import AsyncFileDatabase, SyncFileDatabase
from dataknobs_data.backends.memory import AsyncMemoryDatabase, SyncMemoryDatabase
from dataknobs_data.backends.sqlite import SyncSQLiteDatabase
from dataknobs_data.backends.sqlite_async import AsyncSQLiteDatabase
from dataknobs_data.keyed_store import AsyncKeyedRecordStore, SyncKeyedRecordStore
from dataknobs_data.query import Query, SortOrder, SortSpec
from dataknobs_data.query_logic import (
    ComplexQuery,
    FilterCondition,
    LogicCondition,
    LogicOperator,
)
from dataknobs_data.testing import seed_elasticsearch_records

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

BACKENDS = [
    "memory",
    "file",
    "sqlite",
    "duckdb",
    pytest.param("postgres", marks=requires_postgres),
    pytest.param("s3", marks=requires_localstack),
    pytest.param("elasticsearch", marks=requires_real_elasticsearch),
]

#: Longer than the 256 characters Elasticsearch indexes of a string by default.
LONG = "x" * 300

#: Record id to its data and its metadata.
CORPUS: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "ann": ({"n": 1}, {"owner": "ann", "rank": 3, "at": {"site": "north"}, "tags": ["a", "b"]}),
    "bob": ({"n": 2}, {"owner": "bob", "rank": 1, "at": {"site": "south"}}),
    "both": ({"n": 3, "metadata": {"owner": "ann", "only": "data"}}, {"owner": "bob", "rank": 2}),
    "data": ({"n": 4, "owner": "ann", "metadata": {"owner": "ann"}}, {"other": LONG}),
    "fields": ({"n": 5, "fields": {"n": 1}}, {"owner": None}),
}

CASES: list[tuple[str, Filter, set[str]]] = [
    ("eq", Filter("metadata.owner", Operator.EQ, "ann"), {"ann"}),
    ("neq", Filter("metadata.owner", Operator.NEQ, "ann"), {"bob", "both"}),
    ("in", Filter("metadata.owner", Operator.IN, ["ann", "cat"]), {"ann"}),
    ("exists", Filter("metadata.owner", Operator.EXISTS), {"ann", "bob", "both"}),
    ("not-exists", Filter("metadata.owner", Operator.NOT_EXISTS), {"data", "fields"}),
    ("number", Filter("metadata.rank", Operator.GTE, 2), {"ann", "both"}),
    ("starts-with", Filter("metadata.owner", Operator.STARTS_WITH, "b"), {"bob", "both"}),
    ("nested", Filter("metadata.at.site", Operator.EQ, "north"), {"ann"}),
    ("contains", Filter("metadata.tags", Operator.CONTAINS, "a"), {"ann"}),
    ("a-list-is-no-value", Filter("metadata.tags", Operator.EQ, "a"), set()),
    ("long-value", Filter("metadata.other", Operator.EQ, LONG), {"data"}),
    ("only-in-data", Filter("metadata.only", Operator.EXISTS), set()),
    ("data-is-not-metadata", Filter("owner", Operator.EQ, "ann"), {"data"}),
    ("the-field-itself", Filter("metadata", Operator.EXISTS), {"both", "data"}),
    ("fields-is-a-name", Filter("fields.n", Operator.EQ, 1), {"fields"}),
]


def _records() -> list[Record]:
    return [
        Record(data=dict(data), metadata=dict(metadata), id=record_id)
        for record_id, (data, metadata) in CORPUS.items()
    ]


def _ids(records: list[Record]) -> set[str | None]:
    return {record.id for record in records}


@pytest.fixture(params=BACKENDS)
def backend(request: pytest.FixtureRequest) -> Iterator[tuple[str, dict[str, Any]]]:
    """One backend's kind and constructor config.

    Service configs are resolved here, in a sync fixture, because the S3
    bucket fixture runs its own event loop and cannot be reached from inside
    an async one.
    """
    kind = request.param
    if kind == "postgres":
        for config in request.getfixturevalue("make_postgres_test_db")("test_metadata_prefix_"):
            yield kind, config
    elif kind == "s3":
        for config in request.getfixturevalue("make_localstack_s3_bucket")(
            "dataknobs-metadata-prefix"
        ):
            yield kind, {**config, "prefix": f"mp-{uuid.uuid4().hex[:10]}/"}
    elif kind == "elasticsearch":
        # Seeded once into an index every case and both twins read: nothing
        # here writes. Every other backend is built and seeded per test.
        yield (
            kind,
            request.getfixturevalue("make_elasticsearch_corpus")(
                "test_metadata_prefix_",
                seed_elasticsearch_records(_records()),
            ),
        )
    else:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            yield (
                kind,
                {
                    "memory": {},
                    "file": {"path": str(root / "records.json")},
                    "sqlite": {"path": str(root / "records.db")},
                    "duckdb": {"path": str(root / "records.duckdb"), "table": "records"},
                }[kind],
            )


def _sync_class(kind: str) -> Any:
    if kind == "postgres":
        from dataknobs_data.backends.postgres import SyncPostgresDatabase

        return SyncPostgresDatabase
    if kind == "s3":
        from dataknobs_data.backends.s3 import SyncS3Database

        return SyncS3Database
    if kind == "elasticsearch":
        from dataknobs_data.backends.elasticsearch import SyncElasticsearchDatabase

        return SyncElasticsearchDatabase
    return {
        "memory": SyncMemoryDatabase,
        "file": SyncFileDatabase,
        "sqlite": SyncSQLiteDatabase,
        "duckdb": SyncDuckDBDatabase,
    }[kind]


def _async_class(kind: str) -> Any:
    if kind == "postgres":
        from dataknobs_data.backends.postgres import AsyncPostgresDatabase

        return AsyncPostgresDatabase
    if kind == "s3":
        from dataknobs_data.backends.s3_async import AsyncS3Database

        return AsyncS3Database
    if kind == "elasticsearch":
        from dataknobs_data.backends.elasticsearch_async import AsyncElasticsearchDatabase

        return AsyncElasticsearchDatabase
    return {
        "memory": AsyncMemoryDatabase,
        "file": AsyncFileDatabase,
        "sqlite": AsyncSQLiteDatabase,
        "duckdb": AsyncDuckDBDatabase,
    }[kind]


@pytest.fixture
def sync_db(backend: tuple[str, dict[str, Any]]) -> Iterator[Any]:
    """A connected sync backend holding the corpus."""
    kind, config = backend
    db = _sync_class(kind)(config)
    db.connect()
    try:
        if kind != "elasticsearch":  # seeded once, shared
            db.create_batch(_records())
        yield db
    finally:
        if kind == "s3":
            db.clear()
        db.close()


@pytest.fixture
async def async_db(backend: tuple[str, dict[str, Any]]) -> AsyncIterator[Any]:
    """A connected async backend holding the corpus."""
    kind, config = backend
    db = _async_class(kind)(config)
    await db.connect()
    try:
        if kind != "elasticsearch":  # seeded once, shared
            await db.create_batch(_records())
        yield db
    finally:
        if kind == "s3":
            await db.clear()
        await db.close()


def _in_a_tree(spec: Filter) -> ComplexQuery:
    """A query no backend can flatten into filters: the spec, or an unmatched id."""
    absent = Filter("id", Operator.EQ, "absent")
    return ComplexQuery(
        condition=LogicCondition(
            operator=LogicOperator.OR,
            conditions=[FilterCondition(spec), FilterCondition(absent)],
        )
    )


BY_RANK = Query(sort_specs=[SortSpec("metadata.rank", SortOrder.DESC)], limit_value=3)


class TestTheMetadataPrefixIsTheRecordsMetadata:
    """Each backend is asked every case at once: only the questions differ."""

    def test_sync(self, sync_db: Any) -> None:
        wrong = {}
        for case, spec, expected in CASES:
            query = Query(filters=[spec])
            found = _ids(sync_db.search(query)), _ids(sync_db.search(_in_a_tree(spec)))
            if found != (expected, expected) or sync_db.count(query) != len(expected):
                wrong[case] = found
        assert wrong == {}
        assert [r.id for r in sync_db.search(BY_RANK)] == ["ann", "both", "bob"]

    async def test_async(self, async_db: Any) -> None:
        wrong = {}
        for case, spec, expected in CASES:
            query = Query(filters=[spec])
            found = (
                _ids(await async_db.search(query)),
                _ids(await async_db.search(_in_a_tree(spec))),
            )
            if found != (expected, expected) or await async_db.count(query) != len(expected):
                wrong[case] = found
        assert wrong == {}
        assert [r.id for r in await async_db.search(BY_RANK)] == ["ann", "both", "bob"]


def _columns(n: int) -> tuple[dict[str, Any], dict[str, Any]]:
    return {"n": n}, {}


def _n(record: Record) -> int:
    return int(record.get_value("n"))


class TestAKeyedStoreFiltersByMetadata:
    """``filter_metadata`` finds a store's records wherever they are kept."""

    def test_sync(self, sync_db: Any) -> None:
        store = SyncKeyedRecordStore(sync_db, serializer=_columns, deserializer=_n)
        assert store.count(filter_metadata={"owner": "bob"}) == 2
        assert sorted(store.list(filter_metadata={"owner": "bob"})) == [2, 3]

    async def test_async(self, async_db: Any) -> None:
        store = AsyncKeyedRecordStore(async_db, serializer=_columns, deserializer=_n)
        assert await store.count(filter_metadata={"owner": "bob"}) == 2
        assert sorted(await store.list(filter_metadata={"owner": "bob"})) == [2, 3]


def _seed_as_released(config: dict[str, Any]) -> None:
    """The corpus as 0.11.0 stored it: its mapping, and no ``list_fields``."""
    from elasticsearch import Elasticsearch
    from elasticsearch.helpers import bulk

    index = config["index"]
    with Elasticsearch(f"http://{config['host']}:{config['port']}") as client:
        client.indices.create(
            index=index,
            mappings={
                "properties": {
                    "id": {"type": "keyword"},
                    "data": {"type": "object", "properties": {}},
                    "metadata": {"type": "object", "enabled": True},
                }
            },
        )
        bulk(
            client,
            [
                {
                    "_index": index,
                    "_id": record_id,
                    "id": record_id,
                    "data": data,
                    "metadata": metadata,
                }
                for record_id, (data, metadata) in CORPUS.items()
            ],
            refresh=True,
        )


@requires_real_elasticsearch
def test_records_an_earlier_version_stored_are_found_by_their_metadata(
    make_elasticsearch_corpus: Any,
) -> None:
    """An index and documents from before this package wrote either for metadata.

    They differ only where the documentation says: no field is known to hold a
    list, and a string past 256 characters is not indexed whole.
    """
    config = make_elasticsearch_corpus("test_metadata_released_", _seed_as_released)
    differs = {"contains": set(), "a-list-is-no-value": {"ann"}, "long-value": set()}
    db = _sync_class("elasticsearch")(config)
    db.connect()
    try:
        found = {case: _ids(db.search(Query(filters=[spec]))) for case, spec, _ in CASES}
        ranked = [r.id for r in db.search(BY_RANK)]
    finally:
        db.close()
    assert found == {case: expected for case, _, expected in CASES} | differs
    assert ranked == ["ann", "both", "bob"]
