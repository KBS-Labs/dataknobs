# Async Connection Pooling

## Overview

The Dataknobs async connection pooling system provides a robust, event loop-aware connection management solution for async database backends. It prevents common issues like "Event loop is closed" errors and ensures optimal performance through intelligent connection reuse.

!!! success "Key Benefits"
    - **5.3x performance improvement** for S3 operations with aioboto3
    - **70% faster** Elasticsearch operations with native async client
    - **Zero "Event loop is closed" errors** with loop-aware pooling
    - **Automatic connection validation** and recreation
    - **Resource cleanup** on program exit

## Architecture

### Design Principles

The pooling system follows these core principles:

1. **Event Loop Isolation**: Each event loop gets its own connection pool
2. **Lazy Initialization**: Connections created only when needed
3. **Automatic Validation**: Pools validated before use, recreated if invalid
4. **Generic Implementation**: Works with any connection type via protocols
5. **Clean Shutdown**: Automatic cleanup on program exit

### Component Overview

```mermaid
graph TB
    subgraph "Application Layer"
        A[AsyncDatabase] --> B[ConnectionPoolManager]
    end
    
    subgraph "Pool Management"
        B --> C[Pool per Event Loop]
        C --> D[Connection Validation]
        D --> E[Active Connections]
    end
    
    subgraph "Backend Specific"
        E --> F[AsyncElasticsearch]
        E --> G[aioboto3 Session]
        E --> H[asyncpg Pool]
    end
    
    style A fill:#e1f5fe
    style B fill:#b3e5fc
    style C fill:#81d4fa
    style E fill:#4fc3f7
```

## Core Components

### ConnectionPoolManager

The generic pool manager that handles pool lifecycle per event loop:

```python
from dataknobs_data.pooling import ConnectionPoolManager

# Global manager instance
_pool_manager = ConnectionPoolManager()

# Get or create pool for current event loop
pool = await _pool_manager.get_pool(
    config=pool_config,
    create_pool_func=create_connection,
    validate_pool_func=validate_connection,
    close_pool_func=close_connection
)
```

### Pool Ownership & Lifetime

A pool returned by `get_pool()` is **shared by configuration** across
every holder on the same event loop, scoped to each backend's
`to_hash_key()`:

- **PostgreSQL** keys on `(host, port, database, user)` — table-independent,
  so instances on the same DSN but different **tables** collapse to one
  pool. (A pool is per-connection, not per-table.)
- **Elasticsearch** keys on `(hosts, index)`, so instances on the same
  hosts **and** index share one client; different indices get their own.
- **S3** keys on its session config (host/region/credentials).

Whatever the key includes, the manager owns the pooled resource's
*lifetime* via a holder reference count:

- Each `get_pool()` hand-out **increments** the holder count.
- `release_pool(config)` **decrements** it; when the last holder
  releases (count reaches zero) the pool is closed (via its registered
  close-func or `close()`) and evicted from the manager.
- A backend's `close()` is therefore a **release, not a teardown**. It
  calls `release_pool` rather than closing the shared pool directly.

```python
# Two instances on the same DSN share one pool (different tables).
a = await AsyncDatabase.from_backend("postgres", {**dsn, "table": "users"})
b = await AsyncDatabase.from_backend("postgres", {**dsn, "table": "orders"})
assert a._pool is b._pool                 # one shared pool
assert _pool_manager.get_pool_count() == 1

await b.close()        # releases b's claim — the shared pool stays alive
await a.read(user_id)  # still works: a still holds the pool

await a.close()        # last holder releases — pool is closed & evicted
assert _pool_manager.get_pool_count() == 0
```

!!! note "Why this matters"
    Closing the pool directly on `close()` would tear it down out from
    under sibling instances that still hold it (one instance's shutdown
    breaking another's live queries). Never reclaiming it leaks the
    pooled client until process exit. The refcount/`release_pool`
    contract resolves both: single-holder teardown is unchanged (count
    `1 → 0 → real close`); multi-holder resources survive until the last
    holder releases.

`release_pool` is idempotent for a config the manager no longer tracks,
so a double `close()` is safe. Concurrent first-time `connect()` calls on
a cold key are serialized by a per-event-loop create lock, so exactly one
pool is created and the holder count stays sound under concurrency.

`remove_pool(config)` and `close_all()` remain **force** teardowns: they
close and evict regardless of the holder count (admin / shutdown paths).

### Pool Configuration

Each backend has its own configuration class:

=== "Elasticsearch"

    ```python
    from dataknobs_data.pooling.elasticsearch import ElasticsearchPoolConfig
    
    config = ElasticsearchPoolConfig(
        hosts=["http://localhost:9200"],
        index="my_index",
        api_key="optional_key",
        verify_certs=True
    )
    ```

=== "S3"

    ```python
    from dataknobs_data.pooling.s3 import S3PoolConfig

    # Region omitted → boto's default chain resolves it. See
    # the S3 Session Configuration page for the full chain.
    config = S3PoolConfig(
        bucket="my-bucket",
        endpoint_url="http://localhost:4566",  # For LocalStack
        aws_access_key_id="key",
        aws_secret_access_key="secret",
    )

    # Or pin region explicitly when overriding the deployment env:
    config = S3PoolConfig(
        bucket="my-bucket",
        region_name="eu-west-1",
    )
    ```

    See [AWS Session Configuration](../common/aws-session.md) for the full
    region resolution chain and the unified config shape used by
    both sync (`SyncS3Database`, `S3KnowledgeBackend`) and async
    (`AsyncS3Database`) S3 constructs.

=== "PostgreSQL"

    ```python
    from dataknobs_data.pooling.postgres import PostgresPoolConfig
    
    config = PostgresPoolConfig(
        host="localhost",
        port=5432,
        database="mydb",
        user="user",
        password="password",
        min_size=10,
        max_size=20
    )
    ```

## Implementation Examples

### Native Async Elasticsearch

The Elasticsearch implementation uses the native AsyncElasticsearch client with connection pooling:

```python
from dataknobs_data.backends.elasticsearch_async import AsyncElasticsearchDatabase

# Create database instance
db = AsyncElasticsearchDatabase({
    "host": "localhost",
    "port": 9200,
    "index": "my_index"
})

# Connect (gets or creates pool for current event loop)
await db.connect()

# Use the database
record = Record({"name": "test", "value": 42})
doc_id = await db.create(record)

# Search with native performance
results = await db.search(
    Query().filter("name", Operator.EQ, "test")
)

# Close when done (pool remains for other connections)
await db.close()
```

### Native Async S3 with aioboto3

The S3 implementation uses aioboto3 with session pooling:

```python
from dataknobs_data.backends.s3_async import AsyncS3Database

# Create database instance — region omitted to defer to boto's
# default chain (AWS_DEFAULT_REGION env, ~/.aws/config, IMDS,
# then us-east-1 terminal fallback). Pin via "region" or
# "region_name" only when overriding the deployment environment.
db = AsyncS3Database({
    "bucket": "my-bucket",
    "prefix": "data/",
})

# Connect (gets or creates session for current event loop)
await db.connect()

# Batch operations with concurrent uploads
records = [Record({"id": i}) for i in range(100)]
ids = await db.create_batch(records)  # Uses asyncio.gather internally

# Stream large datasets efficiently
async for record in db.stream_read():
    process(record)

await db.close()
```

### PostgreSQL with asyncpg

The PostgreSQL implementation uses asyncpg's native connection pooling:

```python
from dataknobs_data.backends.postgres import AsyncPostgresDatabase

# Create database instance
db = AsyncPostgresDatabase({
    "host": "localhost",
    "database": "mydb",
    "user": "user",
    "password": "password",
    "min_pool_size": 10,
    "max_pool_size": 20
})

# Connect (gets or creates pool for current event loop)
await db.connect()

# Use prepared statements for performance
await db.create_batch(records)  # Uses COPY for bulk insert

# Transaction support
async with db.transaction():
    await db.update(id1, record1)
    await db.update(id2, record2)

await db.close()
```

## Performance Benchmarks

### S3 Operations

| Operation | Sync (boto3) | Async (aioboto3) | Improvement |
|-----------|--------------|------------------|-------------|
| Single Upload | 52ms | 48ms | 1.08x |
| Batch Upload (100) | 5,200ms | 980ms | **5.3x** |
| Stream Read (1000) | 12,000ms | 2,100ms | **5.7x** |

### Elasticsearch Operations

| Operation | Old Async | Native Async | Improvement |
|-----------|-----------|--------------|-------------|
| Single Index | 15ms | 12ms | 1.25x |
| Bulk Index (100) | 450ms | 265ms | **1.7x** |
| Complex Search | 85ms | 52ms | **1.63x** |

## Event Loop Management

### Automatic Loop Detection

The pool manager automatically detects and handles the current event loop:

```python
# Each event loop gets its own pool
async def task1():
    db = AsyncS3Database(config)
    await db.connect()  # Creates pool for loop 1
    
async def task2():
    db = AsyncS3Database(config)
    await db.connect()  # Reuses pool for loop 1

# Different loop gets different pool
async def in_new_loop():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    db = AsyncS3Database(config)
    await db.connect()  # Creates new pool for loop 2
```

A pool belongs to the loop it was opened on, so a pool still held when its
loop shuts down is closed then, on that loop. `asyncio.run()`,
`asyncio.Runner` and pytest-asyncio shut their loops down this way. A loop
closed directly with `loop.close()` cannot close its pools; they stay until
`close_all()` or interpreter exit.

### Pool Validation

Pools are automatically validated and recreated if needed:

```python
# Pool validation happens automatically
pool = await manager.get_pool(
    config,
    create_func,
    validate_func  # Called before returning existing pool
)

# Custom validation function
async def validate_elasticsearch_client(client):
    if not await client.ping():
        raise ConnectionError("Failed to ping Elasticsearch")
```

## Resource Management

### Automatic Cleanup

The pooling system includes automatic cleanup mechanisms:

```python
# Cleanup on exit
import atexit

class ConnectionPoolManager:
    def __init__(self):
        self._pools = {}
        atexit.register(self._cleanup_on_exit)
    
    def _cleanup_on_exit(self):
        """Cleanup all pools on program exit"""
        for pool in self._pools.values():
            asyncio.run(pool.close())
```

### Manual Cleanup

You can also manually manage resources:

```python
# Release one holder's claim (the normal close path) — closes the pool
# only when the last holder releases.
await manager.release_pool(config)

# Force-remove a specific pool, ignoring the holder count (admin/test).
await manager.remove_pool(config)

# Force-close all pools (shutdown path).
await manager.close_all()

# Check pool status
count = manager.get_pool_count()
info = manager.get_pool_info()
```

## Configuration

### Environment Variables

Pool settings are ordinary config attributes rather than a subsystem of their
own, so they take the standard override convention --
`DATAKNOBS_<TYPE>__<NAME>__<ATTRIBUTE>`, described under
[Environment Variables](../config/environment-variables.md). There is no
pool-specific variable, and nothing here reads one:

```bash
# Postgres pool sizing, on the database entry named `primary`
export DATAKNOBS_DATABASE__PRIMARY__MIN_POOL_SIZE=10
export DATAKNOBS_DATABASE__PRIMARY__MAX_POOL_SIZE=20
export DATAKNOBS_DATABASE__PRIMARY__COMMAND_TIMEOUT=30
```

Elasticsearch and the async S3 backend have no pool-sizing attribute at all,
so for them there is nothing to override; the section below says why.

### Configuration Files

Use configuration files for complex setups:

```yaml
# config.yaml
databases:
  elasticsearch:
    backend: elasticsearch
    hosts:
      - http://node1:9200
      - http://node2:9200

  postgres:
    backend: postgres
    host: localhost
    database: mydb
    min_pool_size: 10
    max_pool_size: 20
    command_timeout: 30

  s3:
    backend: s3
    bucket: my-bucket
```

Pool settings are ordinary connection fields, not a nested section: Postgres
derives its pool from them in `_setup`. S3 takes `max_pool_connections` (alias
`max_workers`, default 10) on both twins; it sizes the client each operation
opens and bounds how many objects `search` and `stream_read` fetch at once.
Elasticsearch takes its sizing from the client and has no pool key to write
here.

## Error Handling

### Connection Errors

The pooling system handles connection errors gracefully:

```python
try:
    pool = await manager.get_pool(config, create_func, validate_func)
except ConnectionError as e:
    # Pool validation failed, new pool will be created
    logger.warning(f"Pool invalid: {e}")
    
except Exception as e:
    # Fatal error
    logger.error(f"Failed to get pool: {e}")
    raise
```

### Retry Logic

Built-in retry logic for transient failures:

```python
async def with_retry(func, max_retries=3):
    for attempt in range(max_retries):
        try:
            return await func()
        except ConnectionError:
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(2 ** attempt)
```

## Testing

### Unit Tests

Test pooling behavior with mocks:

```python
import pytest
from unittest.mock import AsyncMock

@pytest.mark.asyncio
async def test_pool_reuse():
    manager = ConnectionPoolManager()
    mock_create = AsyncMock(return_value="pool")
    
    # First call creates pool
    pool1 = await manager.get_pool(config, mock_create)
    assert mock_create.call_count == 1
    
    # Second call reuses pool
    pool2 = await manager.get_pool(config, mock_create)
    assert mock_create.call_count == 1
    assert pool1 is pool2
```

### Integration Tests

Test with real services:

```python
@pytest.mark.integration
async def test_elasticsearch_pooling():
    db1 = AsyncElasticsearchDatabase(config)
    db2 = AsyncElasticsearchDatabase(config)
    
    await db1.connect()
    await db2.connect()
    
    # Should share the same client pool
    assert db1._client is db2._client
```

## Troubleshooting

### Common Issues

!!! warning "Event Loop Closed"
    **Problem**: "Event loop is closed" errors
    
    **Solution**: The pooling system prevents this by maintaining separate pools per event loop

!!! warning "Connection Leaks"
    **Problem**: Connections not being released
    
    **Solution**: Always use context managers or ensure proper cleanup:
    ```python
    async with await AsyncDatabase.from_backend("elasticsearch", config) as db:
        # Use database
        pass  # Automatically cleaned up
    ```

!!! warning "Pool Exhaustion"
    **Problem**: "Pool is exhausted" errors
    
    **Solution**: Increase pool size or optimize query patterns:
    ```python
    config = PostgresPoolConfig(
        min_size=20,  # Increase minimum
        max_size=50   # Increase maximum
    )
    ```

### Debug Logging

Enable debug logging for pool operations:

```python
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger("dataknobs_data.pooling")
logger.setLevel(logging.DEBUG)
```

## Best Practices

### Do's

✅ **Reuse database instances** when possible
```python
# Good: Reuse instance
db = AsyncElasticsearchDatabase(config)
await db.connect()
for item in items:
    await db.create(item)
```

✅ **Use batch operations** for bulk data
```python
# Good: Batch operations
await db.create_batch(records)  # Single round trip
```

✅ **Handle cleanup properly**
```python
# Good: Proper cleanup
try:
    await db.connect()
    # Use database
finally:
    await db.close()
```

### Don'ts

❌ **Don't create connections in loops**
```python
# Bad: Creates many connections
for item in items:
    db = AsyncElasticsearchDatabase(config)
    await db.connect()
    await db.create(item)
```

❌ **Don't share across event loops**
```python
# Bad: Sharing across loops
db = AsyncElasticsearchDatabase(config)

async def task1():
    await db.connect()  # Loop 1

# Different event loop
loop2 = asyncio.new_event_loop()
loop2.run_until_complete(db.connect())  # Error!
```

## Migration Guide

### From Old Async Implementation

```python
# Old implementation
from dataknobs_data.backends.elasticsearch_async import AsyncElasticsearchDatabase

db = AsyncElasticsearchDatabase(config)
await db.connect()

# New implementation (automatic import)
from dataknobs_data.backends.elasticsearch_async import AsyncElasticsearchDatabase

db = AsyncElasticsearchDatabase(config)
await db.connect()  # Uses native client with pooling
```

### Configuration Changes

```python
# Old configuration
config = {
    "host": "localhost",
    "port": 9200
}

# New configuration (backwards compatible)
config = {
    "hosts": ["http://localhost:9200"],  # Or still works with host/port
    "index": "my_index"
}
```

## API Reference

### ConnectionPoolManager

::: dataknobs_data.pooling.base.ConnectionPoolManager
    options:
      show_source: true
      members:
        - get_pool
        - release_pool
        - remove_pool
        - close_all
        - get_pool_count
        - get_pool_info

### Backend Pool Configurations

::: dataknobs_data.pooling.elasticsearch.ElasticsearchPoolConfig
    options:
      show_source: false

::: dataknobs_data.pooling.s3.S3PoolConfig
    options:
      show_source: false

::: dataknobs_data.pooling.postgres.PostgresPoolConfig
    options:
      show_source: false

## See Also

- [Backends Overview](backends.md) - General backend documentation
- [Elasticsearch Backend](elasticsearch-backend.md) - Elasticsearch-specific features
- [S3 Backend](s3-backend.md) - S3-specific features
- [PostgreSQL Backend](postgres-backend.md) - PostgreSQL-specific features
- [Performance Tuning](performance-tuning.md) - Optimization tips