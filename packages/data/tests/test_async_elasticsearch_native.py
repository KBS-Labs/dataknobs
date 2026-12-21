"""Tests for the native async Elasticsearch backend and its shared client.

Run against a real Elasticsearch: each test takes a fresh index name from
``make_elasticsearch_test_index`` and writes to it (connecting creates it).
What a test asserts is what the cluster then holds, read back through the
client or the database.
"""

import pytest
import pytest_asyncio
from dataknobs_common.testing import requires_real_elasticsearch

from dataknobs_data.backends.elasticsearch_async import (
    AsyncElasticsearchDatabase,
    _client_manager,
)
from dataknobs_data.query import Operator, Query
from dataknobs_data.records import Record

pytestmark = requires_real_elasticsearch


@pytest.fixture
def es_config(make_elasticsearch_test_index):
    """A fresh index name, created by whichever test connects to it."""
    yield from make_elasticsearch_test_index("test_es_native_")


@pytest_asyncio.fixture
async def es_db(es_config):
    """A database on a fresh index, not yet connected."""
    await _client_manager.close_all()
    db = AsyncElasticsearchDatabase(es_config)
    yield db
    if db._connected:
        await db.close()
    await _client_manager.close_all()


@pytest_asyncio.fixture
async def connected(es_db):
    await es_db.connect()
    return es_db


@pytest.mark.asyncio
async def test_connect_creates_client(es_db, es_config):
    """Connecting takes a client that reaches the cluster."""
    await es_db.connect()

    assert es_db._connected is True
    assert await es_db._client.ping()
    assert await es_db._client.indices.exists(index=es_config["index"])


@pytest.mark.asyncio
async def test_connect_creates_index_if_missing(es_db, es_config):
    """Connecting creates the index, with the backend's mappings, when it is absent."""
    from elasticsearch import AsyncElasticsearch

    url = f"http://{es_config['host']}:{es_config['port']}"
    async with AsyncElasticsearch(hosts=[url]) as probe:
        assert not await probe.indices.exists(index=es_config["index"])

        await es_db.connect()

        assert await probe.indices.exists(index=es_config["index"])
        mapping = await probe.indices.get_mapping(index=es_config["index"])
        assert mapping[es_config["index"]]["mappings"]["properties"]


@pytest.mark.asyncio
async def test_connect_releases_holder_when_index_setup_fails(es_config):
    """A connect() that fails after acquiring the shared client must release it.

    connect() increments the manager holder count via get_pool, then runs
    _ensure_index(). If index setup raises, _connected is never set, so a
    later close() (guarded on _connected) would never release, leaking the
    holder slot for the life of the process. connect() must release the
    holder before propagating, so the manager's count returns to baseline.

    The failure is the cluster's own: it refuses an index with no shards.
    """
    from elasticsearch import BadRequestError

    await _client_manager.close_all()
    baseline = _client_manager.get_pool_count()
    db = AsyncElasticsearchDatabase({**es_config, "settings": {"number_of_shards": 0}})

    with pytest.raises(BadRequestError, match="number_of_shards"):
        await db.connect()

    # The failed connect must not leak a holder slot.
    assert db._connected is False
    assert db._client is None
    assert _client_manager.get_pool_count() == baseline
    await _client_manager.close_all()


@pytest.mark.asyncio
async def test_close_releases_client(es_db):
    """Closing the last holder releases the shared client."""
    baseline = _client_manager.get_pool_count()
    await es_db.connect()
    assert _client_manager.get_pool_count() == baseline + 1

    await es_db.close()

    assert es_db._connected is False
    assert es_db._client is None
    assert _client_manager.get_pool_count() == baseline


@pytest.mark.asyncio
async def test_create_record(connected, es_config):
    """A created record is stored under its id, its fields under ``data``."""
    record_id = await connected.create(Record(data={"name": "test", "value": 42}))

    stored = await connected._client.get(index=es_config["index"], id=record_id)
    assert stored["_source"]["data"]["name"] == "test"
    assert (await connected.read(record_id)).get_value("value") == 42


@pytest.mark.asyncio
async def test_update_record(connected):
    """An update replaces the stored fields."""
    record_id = await connected.create(Record(data={"name": "original"}))

    assert await connected.update(record_id, Record(data={"name": "updated"})) is True

    assert (await connected.read(record_id)).get_value("name") == "updated"


@pytest.mark.asyncio
async def test_search_with_filters(connected):
    """A filtered search returns only the matching records."""
    await connected.create_batch([Record(data={"name": f"doc{i}"}) for i in range(3)])

    results = await connected.search(Query().filter("name", Operator.EQ, "doc1").limit(10))

    assert [r.get_field("name").value for r in results] == ["doc1"]


@pytest.mark.asyncio
async def test_count_all(connected):
    """Counting all records counts what the index holds."""
    await connected.create_batch([Record(data={"n": i}) for i in range(5)])

    assert await connected._count_all() == 5


@pytest.mark.asyncio
async def test_clear_all(connected):
    """Clearing deletes every record and says how many."""
    await connected.create_batch([Record(data={"n": i}) for i in range(5)])

    assert await connected.clear() == 5
    assert await connected._count_all() == 0


@pytest.mark.asyncio
async def test_stream_read(connected):
    """Streaming reads every record."""
    await connected.create_batch([Record(data={"name": f"doc{i}"}) for i in (1, 2)])

    records = [record async for record in connected.stream_read()]

    assert sorted(r.get_field("name").value for r in records) == ["doc1", "doc2"]


@pytest.mark.asyncio
async def test_stream_write(connected):
    """Streaming writes every record."""

    async def generate_records():
        for i in range(5):
            yield Record(data={"name": f"doc{i}"})

    result = await connected.stream_write(generate_records())

    assert result.successful == 5
    assert result.failed == 0
    assert result.total_processed == 5
    assert await connected._count_all() == 5


@pytest.mark.asyncio
async def test_connection_pooling(es_config):
    """Two databases on one index and loop share one client."""
    await _client_manager.close_all()
    baseline = _client_manager.get_pool_count()
    db1 = AsyncElasticsearchDatabase(es_config)
    db2 = AsyncElasticsearchDatabase(es_config)

    try:
        await db1.connect()
        await db2.connect()

        assert db1._client is db2._client
        assert _client_manager.get_pool_count() == baseline + 1
    finally:
        await db1.close()
        await db2.close()
        await _client_manager.close_all()


@pytest.mark.asyncio
async def test_error_without_connection(es_db):
    """Test that operations fail without connection."""
    record = Record(data={"test": "data"})

    with pytest.raises(RuntimeError, match="not connected"):
        await es_db.create(record)

    with pytest.raises(RuntimeError, match="not connected"):
        await es_db.read("test-id")

    with pytest.raises(RuntimeError, match="not connected"):
        await es_db.search(Query())
