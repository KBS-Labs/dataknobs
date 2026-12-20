# Elasticsearch Backend

## Overview

The Elasticsearch Backend provides powerful full-text search, analytics, and distributed storage capabilities for large-scale applications.

## Features

- **Full-text search** - Advanced text analysis
- **Distributed** - Horizontal scaling
- **Real-time** - Near real-time indexing
- **Analytics** - Aggregations and facets
- **Both sync and async** - Using elasticsearch-py

## Configuration

```python
from dataknobs_data.backends.elasticsearch import SyncElasticsearchDatabase

config = {
    "host": "localhost",
    "port": 9200,
    "index": "records",
}

db = SyncElasticsearchDatabase(config)
```

The two Elasticsearch backends do not take the same keys, and the difference
is not cosmetic: the **sync** config addresses a single node through
`host`/`port` and has no authentication surface at all, while the **async**
one accepts a `hosts` list plus `basic_auth`/`api_key` and the TLS settings.
A key belonging to the other one is rejected rather than ignored, so a
sample cannot be moved between them unchanged.

```python
from dataknobs_data.backends.elasticsearch_async import AsyncElasticsearchDatabase

db = AsyncElasticsearchDatabase({
    "hosts": ["https://localhost:9200"],
    "index": "records",
    "basic_auth": ("elastic", "password"),
    "verify_certs": True,
})
```

### Reading a whole match

A `search()` returns the page its `Query` names, and a query with no `limit`
returns every match, on both backends. A bounded read whose `offset + limit`
fits inside the index's result window is one `from`/`size` request. A larger
read, and any read with no `limit`, pages with `search_after` inside a point in
time, over the query's sort (relevance when it has none) tie-broken on
`_shard_doc`. The pages come from one snapshot of the index, and the tiebreaker
needs no mapping, so an index created outside the backend pages too. This
needs Elasticsearch 7.12 or later. An offset is skipped by reading past it, so
a large offset costs the rows it skips.

Two keys, shared by both backends, tune this:

| Key | Default | Meaning |
|---|---|---|
| `max_result_window` | `10000` | The index's `index.max_result_window`. Set it when the index's own setting differs from Elasticsearch's default |
| `search_page_size` | `1000` | Hits per request when a read pages. At most `max_result_window` |

## Index Mapping

Both backends create a missing index with this mapping, plus a `dense_vector`
field for each configured vector field:

```json
{
  "date_detection": false,
  "dynamic_templates": [
    {
      "data_strings": {
        "path_match": "data.*",
        "match_mapping_type": "string",
        "mapping": {
          "type": "text",
          "fields": {"keyword": {"type": "keyword", "ignore_above": 8191}}
        }
      }
    },
    {
      "metadata_strings": {
        "path_match": "metadata.*",
        "match_mapping_type": "string",
        "mapping": {
          "type": "text",
          "fields": {"keyword": {"type": "keyword", "ignore_above": 8191}}
        }
      }
    }
  ],
  "properties": {
    "id": {"type": "keyword"},
    "data": {"type": "object", "properties": {}},
    "metadata": {"type": "object", "enabled": true},
    "created_at": {"type": "date"},
    "updated_at": {"type": "date"}
  }
}
```

Both configs take `mappings`, laid over this one, and `settings`, in place of the
default settings. To have a field compared as time, map it as a date:

```python
db = AsyncElasticsearchDatabase({
    "hosts": ["http://localhost:9200"],
    "index": "records",
    "mappings": {"properties": {"data": {"properties": {"due": {"type": "date"}}}}},
})
```

An index that already exists is used as it is, however it is mapped. How a filter
or sort reaches a field under each mapping, and what an index created by an
earlier version keeps, are in the
[API reference](https://kbs-labs.github.io/dataknobs/packages/data/api-reference/#elasticsearch-backend).

## Usage Examples

### Finding a Record by an Element of a List

```python
# Records whose "tags" list holds "outdoor"
query = Query(filters=[
    Filter("tags", Operator.CONTAINS, "outdoor")
])

results = db.search(query)
```

This relies on `list_fields`, which each document is written with, so it finds
nothing in a document stored by an earlier version or another client until that
document is written again. See the
[API reference](https://kbs-labs.github.io/dataknobs/packages/data/api-reference/#elasticsearch-backend).

### Aggregations

```python
# Get statistics
aggregation = {
    "avg_temperature": {"avg": {"field": "fields.temperature"}},
    "max_humidity": {"max": {"field": "fields.humidity"}},
    "sensor_count": {"cardinality": {"field": "fields.sensor_id"}}
}

stats = db.aggregate(aggregation)
```

### Bulk Operations

```python
# Efficient bulk indexing
records = [Record(data) for data in dataset]

# Indexed in requests of up to 500 records
db.create_batch(records)
```

## Failures

A missing record is an answer: `read` and `get_version` return `None`, and
`exists`, `update` and `delete` return `False`. Every other failure raises, on
both the sync and async backends:

| Failure | Raises |
|---|---|
| A request Elasticsearch refuses (a rejected query, a closed, blocked or missing index) | the client's own `elasticsearch.ApiError` subclass, such as `BadRequestError` |
| No answer from the server | the client's `elasticsearch.TransportError` subclass, such as `ConnectionError` |
| `create` of an id that exists | `DuplicateRecordError` |
| A stale `expected_version` | `ConcurrencyError` |
| An item of a batch that fails | `DatabaseError`; `context["failures"]` lists each item's `id`, `status`, `type` and `reason` |
| A `create_batch` whose only failures are ids that exist | `DuplicateRecordError` |

A batch is not atomic: when one raises for its items, the items that did not
fail have been written. `update_batch` and `delete_batch` return `False` for a
record that does not exist.

Vector search and `create_vector_index` raise `ValueError` for a rejected request
or a missing index, `RuntimeError` when the server does not answer, and the
client's own error for anything else.

## Search Features

### Fuzzy Matching

```python
# Fuzzy search for typos
query = Query(filters=[
    Filter("name", Operator.FUZZY, "jhon")  # Matches "john"
])
```

### Geo Queries

```python
# Geo-distance queries
query = Query(filters=[
    Filter("location", Operator.GEO_DISTANCE, {
        "point": {"lat": 40.7128, "lon": -74.0060},
        "distance": "10km"
    })
])
```

## Performance Tuning

- **Sharding** - Distribute data across nodes
- **Replicas** - For high availability
- **Refresh interval** - Balance speed vs resources
- **Bulk size** - Optimize batch operations
- **Query cache** - Enable for repeated queries

## Cluster Management

```python
# Check cluster health
health = db.cluster_health()
print(f"Status: {health['status']}")
print(f"Nodes: {health['number_of_nodes']}")

# Index statistics
stats = db.index_stats()
print(f"Document count: {stats['doc_count']}")
print(f"Index size: {stats['size_in_bytes']}")
```

## Production Considerations

- **Monitoring** - Use Kibana or Grafana
- **Snapshots** - Regular backup snapshots
- **Security** - Enable X-Pack security
- **Scaling** - Plan shard allocation
- **Version** - Keep Elasticsearch updated

## See Also

- [Backends Overview](backends.md)
- [Query System](query.md)
- [Async Pooling](async-pooling.md)