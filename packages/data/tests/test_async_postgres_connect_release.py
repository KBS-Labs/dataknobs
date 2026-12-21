"""AsyncPostgresDatabase connect() releases what it took when it fails.

The first test runs against a real PostgreSQL server, and makes table setup
fail for real: a table that must already exist (``auto_create_table=False``)
and does not.
"""

from collections.abc import Iterator
from typing import Any

import pytest
from dataknobs_common.testing import requires_postgres

from dataknobs_data.backends.postgres import AsyncPostgresDatabase, _pool_manager
from dataknobs_data.query import Filter, Operator, Query


@pytest.fixture
def postgres_config(make_postgres_test_db: Any) -> Iterator[dict[str, Any]]:
    yield from make_postgres_test_db("test_connect_release_")


@requires_postgres
@pytest.mark.asyncio
async def test_connect_releases_holder_when_table_setup_fails(postgres_config):
    """A connect() that fails after acquiring the shared pool must release it.

    connect() increments the manager's holder count via get_pool, then runs
    table setup. If table setup raises, _connected is never set; connect()
    must release the holder before propagating so the manager's count returns
    to baseline rather than pinning the shared pool for the life of the
    process.
    """
    await _pool_manager.close_all()
    baseline = _pool_manager.get_pool_count()

    db = AsyncPostgresDatabase(
        {**postgres_config, "table": "never_created", "auto_create_table": False}
    )

    with pytest.raises(RuntimeError, match="never_created"):
        await db.connect()

    # The failed connect must not leak a holder slot.
    assert db._connected is False
    assert db._pool is None
    assert _pool_manager.get_pool_count() == baseline


@pytest.mark.asyncio
async def test_no_reader_reaches_the_query_builder_before_connect_binds_it():
    """What replaced the guard `search` used to carry, and `stream_read` never did.

    The asymmetry was the finding: one reader re-created the builder under a
    `hasattr` check and the other reached for it directly, so the pair read as
    though `stream_read` had lost a guard it needed. It never needed one.
    The builder is made at construction, from the table's layout, since it
    needs no connection; and every reader calls `_check_connection()` first, so
    no reader runs a statement before `connect()`.

    Pinned from the outside, through the two doors, because the claim is about
    reachability rather than about either statement.
    """
    db = AsyncPostgresDatabase(
        host="127.0.0.1", port=1, database="x", user="u", password="p", table="t"
    )
    query = Query(filters=[Filter("a", Operator.EQ, 1)])

    assert db.query_builder is not None, "made at construction, as in the sync twin"

    with pytest.raises(RuntimeError, match="not connected"):
        await db.search(query)
    with pytest.raises(RuntimeError, match="not connected"):
        await db.stream_read(query).__anext__()
