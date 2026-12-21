# DataKnobs Data Package - API Reference

## Overview

The DataKnobs Data Package provides a unified data abstraction layer with support for multiple backends, data validation, migration, and streaming capabilities.

## Table of Contents

- [Core Components](#core-components)
  - [Database](#database)
  - [Records](#records)
  - [Query](#query)
  - [Streaming](#streaming)
- [Validation Module](#validation-module)
  - [Schemas](#schemas)
  - [Constraints](#constraints)
  - [Coercion](#coercion)
- [Migration Module](#migration-module)
  - [Operations](#operations)
  - [Migrations](#migrations)
  - [Migrator](#migrator)
- [Backends](#backends)
- [Testing Utilities](#testing-utilities)
- [Exceptions](#exceptions)

## Core Components

### Database

The `Database` class provides async database operations, while `SyncDatabase` provides synchronous operations.

```python
from dataknobs_data import AsyncDatabaseFactory, DatabaseFactory, Record

# Async usage
async def main():
    factory = AsyncDatabaseFactory()
    db = factory.create(backend="memory")
    await db.connect()

    record = Record(data={"name": "Alice", "age": 30})
    record_id = await db.create(record)
    retrieved = await db.read(record_id)
    await db.close()

# Sync usage
factory = DatabaseFactory()
db = factory.create(backend="memory")
db.connect()

record = Record(data={"name": "Bob", "age": 25})
record_id = db.create(record)
retrieved = db.read(record_id)
db.close()
```

#### Typed configuration (advanced)

Every backend is constructed through a typed `<Backend>DatabaseConfig`
frozen dataclass (a `dataknobs_common.structured_config.StructuredConfig`
subclass). The factory and the dict-construction shapes shown above
continue to work unchanged — the dict keys are projected onto the typed
config. For programmatic construction you can also build the typed config
directly and pass it in; after construction, `db.config` is that typed
object (read fields as attributes, e.g. `db.config.table`, not
`db.config["table"]`):

```python
from dataknobs_data.backends.config import SyncSQLiteDatabaseConfig
from dataknobs_data.backends.sqlite import SyncSQLiteDatabase

cfg = SyncSQLiteDatabaseConfig(path="data.db", table="records")
db = SyncSQLiteDatabase.from_config(cfg)   # or SyncSQLiteDatabase(cfg)
assert db.config.table == "records"
```

Each backend exposes its config class via `db.CONFIG_CLS`. Mixing a typed
`config=` with loose keyword arguments raises `TypeError`. The Postgres
sync and async backends share one `PostgresDatabaseConfig`; the file
backends share one `FileDatabaseConfig`.

#### Database Methods

- `create(record: Record) -> str`: Atomically insert a new record and return its ID; raises `DuplicateRecordError` if the id already exists
- `read(id: str) -> Record | None`: Read a record by ID
- `get_version(id: str) -> str | None`: Return an opaque optimistic-concurrency token for a record (or `None` if absent)
- `update(id: str, record: Record, *, expected_version: str | None = None) -> bool`: Update an existing record; with `expected_version`, a compare-and-set that raises `ConcurrencyError` on a stale token
- `delete(id: str, *, expected_version: str | None = None) -> bool`: Delete a record; with `expected_version`, a compare-and-set that raises `ConcurrencyError` on a stale token (a missing record returns `False`)
- `exists(id: str) -> bool`: Check if a record exists
- `upsert(id: str, record: Record, *, expected_version: str | None = None) -> str`: Update or insert a record; with `expected_version`, a compare-and-set that never inserts
- `search(query: Query) -> List[Record]`: Search for records
- `count(query: Query | None) -> int`: Count matching records. The whole match is counted: the query's `limit`, `offset` and sort are ignored
- `clear() -> int`: Delete all records
- `stream_read(query, config) -> Iterator[Record]`: Stream records, applying the
  same `query` filters `search` applies — the two doors over one `Query` return
  the same rows. **How much is resident at once is the backend's answer, not the
  door's.** Postgres streams by cursor, S3 by paginator, and SQLite, DuckDB and
  asynchronous Elasticsearch a page at a time, so the footprint there is the
  batch rather than the result. `memory`, `file` and *synchronous*
  Elasticsearch call `search` first and hand its result out in batches: the
  rows are materialised whether they are streamed or not, so the iterator is
  the shape of the read rather than a bound on it, and a query too large to
  hold is too large on those three either way.
- `stream_write(records, config) -> StreamResult`: Stream write records

#### Create semantics (atomic create-if-absent)

`create()` is a defined atomic insert across all backends. If a record with the
same id already exists, it fails closed with `DuplicateRecordError` rather than
overwriting the existing record — so a collision-safe insert needs no racy
`exists()`-then-`create()` guard:

```python
from dataknobs_data import DuplicateRecordError, Record

db.create(Record({"v": 1}, id="k"))
try:
    db.create(Record({"v": 2}, id="k"))
except DuplicateRecordError as e:
    print(e.id)  # "k" — the original record is untouched
```

`DuplicateRecordError` subclasses both the data-layer `ConcurrencyError` and
`ValueError`, so code that previously caught `ValueError` on a duplicate id
keeps working. It carries the colliding id on `.id` and in `context={"id": ...}`.

To overwrite when the id may already exist, use `upsert()` instead of `create()`.

Backend notes:

- **memory, file, SQLite, DuckDB, Postgres, Elasticsearch** enforce the insert
  through their native uniqueness/constraint mechanism (in-lock check, primary
  key, or `op_type=create`).
- **S3** enforces it with a conditional PUT (`If-None-Match`). The atomic
  guarantee holds against any S3 implementation that honors conditional writes
  (real AWS S3, recent LocalStack); stores that ignore the header degrade to
  last-writer-wins.
- **`create_batch()` fails closed uniformly across every backend**, matching
  single `create()`: a colliding id — against an existing record or a duplicate
  within the same batch — raises `DuplicateRecordError`, and `record.id` is
  honored (minted only when absent). On the transactional SQL backends (SQLite,
  DuckDB, PostgreSQL) the batch is atomic — a collision rolls back the whole
  batch (nothing written); on Elasticsearch the bulk API is per-item, so — like
  a `create()` loop — non-colliding rows may be written before the conflict is
  raised. The *streaming* INSERT path fails closed on every backend too — see the
  batch-processing / migration guides.
- **`upsert_batch(records)`** is the batch sibling of `create_batch`, with
  upsert (insert-or-overwrite) semantics: it honors a caller-supplied
  `record.id` (minting one only when absent), **overwrites** a colliding id
  (never raised, never skipped), returns the ids in input order, and carries no
  version check (a whole batch cannot carry one optimistic-concurrency token).
  It uses the backend's native bulk verb where one exists —
  `INSERT ... ON CONFLICT (id) DO UPDATE` on SQLite / DuckDB / PostgreSQL, a bulk
  index-by-id on Elasticsearch, a single file-rewrite (file) / single-lock pass
  (memory) — and the per-record abstract-base loop (per-key PUT) on S3. This is
  the batch verb the streaming `"upsert"` conflict policy routes through.
- **`update_batch(updates)`** replaces each record's data and metadata with its
  update's and returns, per update, whether the id was stored. A repeated id
  takes its **last** update, as a loop of `update()` calls would leave it.
- **A batch of any size is one call.** Some drivers cap the parameters one
  statement may bind: SQLite at its connection's variable limit (32766 by
  default) and asyncpg (async PostgreSQL) at 32767. On those, `create_batch`
  and `upsert_batch` write in as many statements as the cap requires, and
  `update_batch` does too on asyncpg and runs one statement per record on
  SQLite, all in one transaction, so a batch stays all-or-nothing however
  large it is. `delete_batch` and an `IN` / `NOT IN` filter bind their whole
  list as one parameter, so the cap does not bound either.

#### Allocating a new key under contention

Allocating a *new* immutable record under a monotonic key — a version
(`<stem>-v{N}`), a sequence number, or any derived key — follows a read →
compute-next-key → `create()` shape. Because `create()` fails closed on a
collision (above), two concurrent allocators that compute the same key no longer
both win: the loser raises `DuplicateRecordError`. That is *safe*, but a
legitimate second allocator should land the *next* key rather than error.

`allocate()` (and its synchronous twin `allocate_sync()`) close that window with
a bounded create-on-conflict retry. Supply a `build` callable that does a fresh
read, computes the next key, and returns a `Record` under it; on a collision the
helper re-runs `build` — so the retry sees the winner's write and computes a
fresh key — and each concurrent allocator lands a distinct next key:

```python
from dataknobs_data import allocate, Record

async def build() -> Record:
    latest = await highest_existing_version(db, stem)   # fresh read each attempt
    return Record({"body": text}, id=f"{stem}-v{latest + 1}")

new_id = await allocate(db, build=build)   # concurrent writers each get a distinct -v{N}
```

The helper is key-agnostic — it never mints or mutates ids, so it works for any
monotonic scheme the caller expresses through `build`. A single uncontended
allocation makes exactly one attempt, identical to a direct `create()`; after
`max_attempts` (default 16) consecutive collisions it re-raises the last
`DuplicateRecordError`, bounded and fail-closed. `allocate_sync()` is the
`SyncDatabase` twin with a plain (non-async) `build`.

`allocate()` retries immediately with no delay. Each attempt targets `highest
existing key + 1`, so the k-th concurrent allocator on one stem needs up to k
attempts to diverge — and a burst of **more than** `max_attempts` allocators
contending on the same stem can drive the tail allocators to exhaust the bound
and fail closed *even though free keys remain*. The seamless guarantee holds only
up to `max_attempts`-way same-stem contention: size `max_attempts` to the peak
concurrent allocation you expect on a single stem. (Persistent exhaustion below
that peak instead means a `build` that does not recompute a fresh key.) A consumer
facing a thundering herd, or wanting backoff/jitter, can drive the same
read-compute-create callable through `RetryExecutor` instead, retrying on
`DuplicateRecordError` — the same idiom the conditional-write recipe below uses:

```python
from dataknobs_common.retry import RetryExecutor, RetryConfig, BackoffStrategy
from dataknobs_data import DuplicateRecordError, Record

async def allocate_next() -> str:
    latest = await highest_existing_version(db, stem)
    return await db.create(Record({"body": text}, id=f"{stem}-v{latest + 1}"))

new_id = await RetryExecutor(
    RetryConfig(
        retry_on_exceptions=[DuplicateRecordError],
        max_attempts=8,
        backoff_strategy=BackoffStrategy.JITTER,
    )
).execute(allocate_next)
```

A consumer that composes over a **higher-level store** — a thin policy layer that
holds no `AsyncDatabase` of its own and exposes its own create verb (raising its
own translated collision error) — applies the same read-compute-create-retry
recipe over that store's create verb rather than `db.create`. Drive `RetryExecutor`
(or its synchronous `execute_sync`) with `retry_on_exceptions=[YourCollisionError]`
and a zero-delay `FIXED` config — the same policy `allocate()` itself composes:

```python
from dataknobs_common.retry import RetryExecutor, RetryConfig, BackoffStrategy

cfg = RetryConfig(
    max_attempts=16,
    initial_delay=0.0,
    backoff_strategy=BackoffStrategy.FIXED,
    retry_on_exceptions=[AcmeItemExistsError],
)

async def allocate_item() -> AcmeItem:
    # fresh read → compute next key → create through the store's own verb
    return await store.create_item(compute_next_key())

item = await RetryExecutor(cfg).execute(allocate_item)
# Synchronous store? Same config, blocking twin:
#   item = RetryExecutor(cfg).execute_sync(allocate_item_sync)
```

#### Optimistic concurrency (conditional writes)

Optimistic concurrency guards a **conditional update of an existing record** — a
shared, mutable cell claimed by compare-and-set. It is the wrong tool for
*allocating a new immutable key* (a version, a sequence number): that case is
served by the atomic `create()` + retry loop above (`allocate()`), which needs no
authoritative pointer row. Reach for `expected_version` when a mutable counter or
head record is CAS-updated to claim a slot; reach for atomic-create + retry for
append-only/immutable-version allocation.

`update()`, `upsert()`, and `delete()` accept an opt-in, keyword-only
`expected_version` token so a read-modify-write (or a read-then-delete) can fail
closed on a concurrent change instead of silently clobbering it. Read the current
token with `get_version()`, pass it back, and the write becomes a
compare-and-set:

```python
from dataknobs_data import ConcurrencyError, Record

token = db.get_version("k")               # opaque, backend-local token
try:
    db.update("k", Record({"v": 2}, id="k"), expected_version=token)
except ConcurrencyError as e:
    # Someone else wrote "k" since we read the token; e.context has
    # {"id", "expected_version", "actual_version"}. Re-read and retry —
    # the RetryExecutor form below automates exactly this loop.
    ...
```

Rather than hand-roll the re-read → recompute → conditional-write loop, wrap the
whole read-modify-write in a callable and drive it with the shipped
`RetryExecutor` (`dataknobs_common.retry`), retrying on `ConcurrencyError`. Each
attempt re-reads the token inside the callable, so every try sees fresh state:

```python
from dataknobs_common.retry import RetryExecutor, RetryConfig
from dataknobs_data import ConcurrencyError, Record

async def bump_counter() -> None:
    token = await db.get_version("k")                 # re-read every attempt
    current = await db.read("k")
    await db.update(
        "k", Record({"v": current.get_value("v") + 1}, id="k"),
        expected_version=token,
    )

await RetryExecutor(
    RetryConfig(retry_on_exceptions=[ConcurrencyError], max_attempts=5)
).execute(bump_counter)
```

The retry *policy* — how many attempts, the backoff, when to give up — is yours,
expressed through `RetryConfig` (`max_attempts`, `initial_delay`,
`backoff_strategy`, …). `RetryExecutor.execute` runs sync or async callables, so
the same shape works from either context.

Semantics:

- **Opt-in and backward-compatible.** Omitting `expected_version` (the default)
  is an unconditional, last-writer-wins write — byte-identical to prior behavior.
- **`get_version(id)`** returns an opaque token, or `None` when the id does not
  exist. Treat it as backend-local; it is not comparable across backends.
- **`update()` with a token never inserts.** A missing record returns `False`;
  an existing record with a mismatched token raises `ConcurrencyError`.
- **`delete()` with a token** removes the record only if the token still
  matches; a mismatch raises `ConcurrencyError`, and a missing record returns
  `False` (an absent id never conflicts).
- **`upsert()` with a token never inserts.** A missing record is itself a
  conflict (its current version is `None`) and raises `ConcurrencyError`; an
  existing record with a mismatched token also raises.

Token source and atomicity by backend:

- **memory** — a per-instance monotonic sequence value; the compare-and-set runs
  under the instance lock. ABA-safe on every path, including delete→recreate at
  the same id (the token is never reused).
- **PostgreSQL** — the row's `xmin`; enforced server-side with
  `WHERE id = … AND xmin = …` (ABA-safe, atomic across connections).
- **Elasticsearch** — the document's `_seq_no`/`_primary_term`; enforced
  server-side with `if_seq_no`/`if_primary_term` (ABA-safe).
- **S3** — the object's `ETag`; enforced with a conditional PUT/DELETE
  (`If-Match`) against any store that honors it (real AWS S3, recent LocalStack).
- **file, SQLite, DuckDB** — a deterministic content hash of the stored record.
  The check is serialized within a single connection/instance. Two caveats: a
  content hash is subject to the classic **ABA** limitation (an A→B→A cycle
  yields the original token, so a stale write in that exact scenario is not
  detected), and the compare-and-set is not hardened across separate
  processes/connections. Use a native-token backend when either matters.

#### Capability advertisement

The backends advertise their optional consistency features through the
`CapabilityContract` surface, so a consumer can query support before relying on
a behavior instead of knowing the backend matrix out-of-band. Every backend
enforces the conditional-write contract, so `AsyncDatabase` / `SyncDatabase` and
all 14 backends report `Capability.CONDITIONAL_WRITE`:

```python
from dataknobs_common import Capability, require_capability

if db.supports(Capability.CONDITIONAL_WRITE):
    token = db.get_version("k")
    db.update("k", record, expected_version=token)

# or fail-closed at a boundary:
require_capability(db, Capability.CONDITIONAL_WRITE)
```

The advertisement is uniform because every backend enforces the contract; the
ABA nuance of the content-hash backends (above) is documented rather than
encoded as a separate capability. Select a native-token backend by reading the
token-source matrix above when ABA-safety matters.

### Records

`Record` represents a data record with fields and metadata.

```python
from dataknobs_data import Record

# Create from dict
record = Record({"name": "Alice", "age": 30})

# With metadata
record = Record(
    data={"name": "Bob", "age": 25},
    metadata={"created_by": "user1", "version": 1}
)

# Access values
name = record.get_value("name")
age = record.get_value("age", default=0)

# Mapping-style access by exact field name
record.get("name")                # "Alice"
record.get("absent")              # None
record.get("absent", "fallback")  # "fallback"

# Dot-notation for nested fields and metadata
record2 = Record(
    data={"config": {"timeout": 30}},
    metadata={"tenant_id": "T-1"}
)
record2.get_value("config.timeout")          # 30
record2.get_value("metadata.tenant_id")      # "T-1"

# Set values
record.set_value("email", "alice@example.com")

# Check fields
if record.has_field("email"):
    email = record.get_value("email")

# Convert to dict
data_dict = record.to_dict()
```

> **Note:** Dots in field names are always interpreted as path separators.
> JSON keys that literally contain a dot (e.g. `"my.field"`) cannot be
> accessed via `get_value()` or filtered on.  This convention is consistent
> across `Record.get_value()` and the Query/Filter system on all backends.
>
> `get()` is the exception, because it is the exact-key accessor rather than
> a path one — it is `record[key]` with a default, and reads a literal
> `"my.field"` for the same reason `record["my.field"]` does:
>
> | | `"my.field"` (literal dot) | `"config.timeout"` (path) |
> |---|---|---|
> | `record["…"]` | the value | `KeyError` |
> | `record.get(…)` | the value | `None` |
> | `record.get_value(…)` | `None` | the nested value |

### Query

Build queries to search and filter records.

```python
from dataknobs_data import Query, Operator, SortOrder

# Simple query
query = Query().filter("age", Operator.GT, 25)

# Complex query with multiple filters
query = (Query()
    .filter("status", Operator.EQ, "active")
    .filter("age", Operator.GTE, 18)
    .filter("age", Operator.LTE, 65)
    .sort("age", SortOrder.DESC)
    .limit(10)
    .offset(20))

# Dot-notation for nested and metadata fields (works on all backends)
query = (Query()
    .filter("metadata.tenant_id", Operator.EQ, "T-1")
    .filter("config.timeout", Operator.GT, 30))

# Available operators
# Operator.EQ - equals
# Operator.NEQ - not equals
# Operator.GT - greater than
# Operator.GTE - greater than or equal
# Operator.LT - less than
# Operator.LTE - less than or equal
# Operator.IN - in list
# Operator.NOT_IN - not in list
# Operator.LIKE - pattern match (SQL LIKE)
# Operator.EXISTS - field exists
# Operator.NOT_EXISTS - field doesn't exist
# Operator.REGEX - regular expression match
# Operator.STARTS_WITH - literal, case-sensitive prefix match
#   (escape-safe: a '_' or '%' in the prefix matches literally, unlike LIKE)
# Operator.CONTAINS - a list, one of whose elements equals the value
# Operator.NOT_CONTAINS - has a value that is not such a list
```

`CONTAINS` and `NOT_CONTAINS` take one value and compare it with each element of
the list a field holds, as `EQ` compares it; a collection raises `ValueError`
when the `Filter` is built. Only a list contains anything: a string is not
searched for a substring, nor a mapping for a key. `NOT_CONTAINS` matches every
other record whose field has a value. A column of a native table holds one value,
so it contains nothing, and a `json` column is refused as for other operators.

`IN` and `NOT_IN` take a collection (a list, tuple, set, `dict.keys()`, or
any other collection that is neither a string nor a mapping). Anything else
raises `ValueError` when the `Filter` is built: wrap a single value in a list
or use `EQ`, and pass a mapping's keys rather than the mapping.

`BETWEEN` and `NOT_BETWEEN` take exactly two bounds, as a list or tuple:
`[lower, upper]`. Anything else --- one value, three, a string, a set (which
has no order to say which bound is which) --- raises `ValueError` when the
`Filter` is built.

Every backend answers a membership filter the same way: nothing is in an empty
list, and a `None` member matches nothing. `NOT_IN` matches only records whose
field has a value, as `NEQ` does, so `NOT_IN []` selects every record that has
one. [Elasticsearch](#elasticsearch-backend) compares two kinds of field
differently: a list, and a string field with a bound that is not a string.

A comparison (`EQ`, `NEQ`, `GT`, `GTE`, `LT`, `LTE`, `BETWEEN`, `NOT_BETWEEN`,
`IN`, `NOT_IN`) relates a field's value only to a bound of the same kind, as
JSON types them: a number to a number, a string to a string, a boolean to a
boolean. A boolean is not a number, so `Filter("n", Operator.EQ, 1)` does not
match `true`, and `Filter("n", Operator.LT, 5)` does not match `false`. A value
of another kind is unmatched by a positive comparison and matched by a negated
one, and no comparison matches a missing field or a JSON `null`:

| Field holds | `t > "B"` | `t == 5` | `t != 5` | `t IN [5, "c"]` |
|---|---|---|---|---|
| `"c"` | yes | no | yes | yes |
| `5` | no | yes | no | yes |
| `true` | no | no | yes | no |
| `"5"` | no | no | yes | no |
| no `t` | no | no | no | no |

A membership list may mix kinds; each member is compared in its own. A
`BETWEEN` whose bounds are of different kinds matches nothing. A `None` or NaN
bound equals and orders against nothing, so it matches nothing and its
negation every value present. A number is any real number type (`Decimal`
and numpy's included), and a plain `date` is its own midnight.

A `date` or `datetime` bound compares with a string that names a time, on a
data field and on `id`. A string names a time when it is ISO 8601 in extended
form, each field in range and naming a real day, with an optional zone after
the time --- `"2024-01-02"`, `"2024-01-02T03:04"`,
`"2024-01-02 03:04:05.25"`, `"2024-01-02T03:04:05Z"`,
`"2024-01-02T03:04+05:00"` --- which is what
`dataknobs_data.query.read_timestamp` reads. A string naming none
(`"2024-02-30"`, `"2024-01-01T24:00:00"`, `"2024-01-02Z"`, and the basic and
week forms `"20240102"` and `"2024-W01-2"`) counts as a value of another kind.

A time with a zone and one without are different kinds, as Python has them,
and which a bound matches depends on its own:

| Bound | Matches a time string | Compared by |
|---|---|---|
| `datetime` with a zone | with a zone | the instant each names, whatever the zones |
| `datetime` without one | without a zone | the time each names |
| `date` | with or without a zone | the value's own day: its midnight on the value's clock |

So `Filter("t", Operator.GT, datetime(2024, 1, 1, 5, tzinfo=UTC))` matches
`"2024-01-01T23:00:00-05:00"` and not `"2024-01-01T23:00:00"`; `NEQ` of that
bound matches the second, as it matches any value of another kind.
No backend reads a time without a zone in a session time zone. To compare a
field as one timeline, store every time in it with a zone.

Two strings compare as text, by code point, whatever either names: the
bound's kind decides. So `"2024-01-01"` is `<` `"2024-01-01T00:00:00"` and
`"2024-01-01 10:00:00"` is `<` `"2024-01-01T09:00:00"`, as a sort on the field
orders them. To compare a field of time strings as times, pass the bound as a
`date` or `datetime`. `EQ` reads such a string the same way the ordering
operators do, so a value that is `>=` and `<=` a bound also equals it.

The SQL backends test each value's JSON type before comparing, so one value of
another kind in a field neither matches wrongly nor makes the query raise. A
number, boolean or `datetime` bound compares a cast of the value inside a
`CASE` on that test, so an expression index added by hand on a cast
(`((data->>'n')::numeric)`) no longer serves the comparison; a string bound
compares `data->>'field'` itself, so an index on that still serves `EQ` and
`IN`. A time with a zone is cast to `timestamptz` on PostgreSQL and
`TIMESTAMPTZ` on DuckDB, against a bound that carries its own zone, and SQLite
compares it as UTC text. An ordered string comparison on PostgreSQL renders
`COLLATE "C"` (see below), which an index built under the default collation does not serve. On
PostgreSQL 15 one string still raises: a date past its month's end
(`"2024-02-30"`), which has timestamp shape with each field in range, because
PostgreSQL has no cast that answers `NULL` there before version 16.

Strings order by code point, as Python compares them: `GT`, `GTE`, `LT`,
`LTE`, `BETWEEN` and `NOT_BETWEEN` against a string, and a sort on a string
field, put `'Banana'` before `'apple'` and `'Zebra'` before `'éclair'`. A
string holding a character JSON writes escaped (a quote, a backslash, a
newline) orders by the character, not by its escape. SQLite and DuckDB compare
text by code point already. PostgreSQL renders `COLLATE "C"`
rather than the database's collation, and the records table it creates
declares `id` `COLLATE "C"`, so the primary key still serves a range or sort on
`id`. A table created by an earlier version gives the same answers but scans
for those two; this restores the index, rebuilding it under a lock on the
table:

```sql
-- TEXT for a table the PostgreSQL backends created;
-- VARCHAR(255) for one SQLTableManager created.
ALTER TABLE <schema>.<table> ALTER COLUMN id TYPE TEXT COLLATE "C";
```

A sort on a data field orders by two expressions on PostgreSQL, so an
expression index added by hand on `data->'field'` does not serve it.

Numbers compare and sort by value, exactly, as Python compares them: `2**53 + 1`
is not `2**53`, and the float `1e30` is not the integer `10**30`. A bound no
engine can bind (an integer past 64 bits on SQLite, past 128 on DuckDB)
neither raises nor rounds: it is compared through the stored value nearest it
on the side the operator needs. Three limits are the engines' own. SQLite reads
a stored integer past 64 bits as a double, and DuckDB one past 128 bits, so
past those magnitudes a stored integer compares as the double nearest it.
PostgreSQL's `jsonb` holds a float as the decimal JSON writes it as, so a float
bound is sent as that decimal: `0.1` equals a stored `0.1`. There, unlike in
Python, the float `1e30` is the integer `10**30`, and `2.0**60` equals a stored
`2.0**60` but not a stored `2**60`.
DuckDB reads a JSON number for a sort or a filter in a type that holds it, an
integer as `HUGEINT` and any other number as `DOUBLE`, so an expression index
on a cast of the field does not serve those either.

A sort on a field mixing kinds of value orders each kind together, in
PostgreSQL's `jsonb` order: strings, numbers, booleans, arrays, objects. That
holds on PostgreSQL and DuckDB; SQLite orders by its own type order, and the
in-memory sort raises `TypeError`, as it does for any two values Python cannot
order.

A record with no value for a sorted field, a missing key or a `null` alike,
sorts after every record that has one, ascending and descending, on every
backend. SQL renders `NULLS LAST` on each sort key, and Elasticsearch is sent
`missing: _last`.

Elasticsearch compares and sorts text by code point too, through a field's
keyword sub-field; [its own section](#elasticsearch-backend) says where that
depends on the index's mapping.

### Querying by identifier and key prefix

A record's identifier is a first-class query target. `Filter("id", ...)`
resolves to the record's **storage key** on every backend — equality (`EQ`),
membership (`IN`), and literal prefix (`STARTS_WITH`) all apply to the key, and
push down to the backend query engine where it supports them (a SQL range or
`LIKE ... ESCAPE` on the `id` column, an Elasticsearch `term`/`terms`/`prefix`/
`range` query on the `id` keyword field), scanning in memory otherwise.

> **Reserved query field name.** `id` is the **only** reserved *bare* field
> name. On every backend, both `Filter("id", ...)` and `SortSpec("id", ...)` target
> the record's **storage key** — never a `data` value stored under the key `id`.
> A record that carries a top-level `data` value named `id` is therefore
> **shadowed**: the filter matches the storage key instead and **silently
> returns no rows** (no error, no warning), and `SortSpec("id", ...)` orders by the
> key rather than that value. No other bare name is reserved — `_id`,
> `storage_id`, and any `<entity>_id` are ordinary data fields. (Dotted paths
> such as `metadata.tenant_id` or `config.timeout` address nested / metadata
> values, as shown above, and are unaffected.) To query by a secondary
> identifier, name the field anything other than `id` — see the recipe below.
> The reserved name is exported as `RESERVED_KEY_FIELD`, with an
> `is_storage_key_field(field)` predicate, so code that generates field names can
> assert against it (`assert not is_storage_key_field(name)`) instead of
> hardcoding the literal. At **write** time, storing a record with such a
> shadowed field emits a one-time diagnostic signal (`DEBUG` by default, so it is
> silent under normal configuration; set `DK_WARN_SHADOWED_ID=true` to raise it
> to `WARNING`) so the otherwise-silent footgun is discoverable when a query
> returns nothing.

`LIKE` and `NOT_LIKE` match the **whole value, case-insensitively**, with `%`
(any run of characters, newlines included) and `_` (any one character) the only
wildcards. Every other character, `\` among them, matches verbatim; there is no
escape character. `Filter.matches` is the reference, and every backend answers
as it does, with two stated variations in how far case folding reaches:

| Backend | Non-ASCII case (`'é'` against `'É'`) |
|---|---|
| memory, file, S3 (`Filter.matches`) | folded |
| DuckDB (`ILIKE`) | folded |
| PostgreSQL (`ILIKE ... ESCAPE ''`) | folded as the database's `LC_CTYPE` folds it |
| SQLite (`LIKE`) | **ASCII only** |
| Elasticsearch (`wildcard`, `case_insensitive`) | **ASCII only** |

Final sigma is the one pair Python folds and the engines do not: `'ς'` matches
`'Σ'` in memory, file and S3 only. For a literal `%` or `_` inside a value, use
`STARTS_WITH`, `EQ` or `REGEX`.

`STARTS_WITH` is a **literal, case-sensitive** prefix match — unlike `LIKE`, a
`_` or `%` in the prefix is matched verbatim rather than as a wildcard. Like
`LIKE` and `REGEX`, it matches **string values only** — a non-string field value
never matches, consistently across the SQL and in-memory backends. When a store
encodes hierarchy into its keys, a whole subtree is one filter:

```python
from dataknobs_data import Query, Filter, Operator

# Records keyed like "artifacts/{owner}/{path}/{name}".
subtree = db.search(Query(filters=[
    Filter("id", Operator.STARTS_WITH, f"artifacts/{owner}/{path}/")
]))
# Exactly the keys under that prefix — a '_' in the path matches literally,
# with no LIKE wildcard false positives.
```

**Looking up by a secondary identifier.** To query by an identifier that is
*not* the storage key, either make it the storage key (then `read()` is O(1) and
`Filter("id", ...)` pushes down), or store it as a data field and filter that
field directly:

```python
# The lookup id is an ordinary indexed field.
db.create(Record({"sku": "SKU-200", "name": "gadget"}, id="row-2"))
found = db.search(Query(filters=[Filter("sku", Operator.EQ, "SKU-200")]))
```

> ⚠️ **The promoted field must not be named `id`.** `Filter("id", ...)` (and
> `SortSpec("id", ...)`) are reserved to the record's storage key on every backend,
> so a `data` field named `id` is unreachable — the filter matches the storage
> key instead and **silently returns no rows** (no error, no warning). Name it
> `node_id`, `sku`, or `<entity>_id`.

### Streaming

Stream large datasets efficiently.

```python
from dataknobs_data import StreamConfig, StreamResult

# Configure streaming
config = StreamConfig(
    batch_size=100,
    prefetch=2,
    on_error=lambda e, r: print(f"Error: {e}")
)

# Stream read
async for record in db.stream_read(query, config):
    process(record)

# Stream write
result = await db.stream_write(record_iterator, config)
print(f"Processed: {result.total_processed}")
print(f"Successful: {result.successful}")
print(f"Failed: {result.failed}")
```

#### A read you stop early has to be closed

The loop above runs to exhaustion, which finishes the generator and needs
nothing more. A consumer that stops before the end — a `break`, a raise, an
early return — leaves it suspended at its `yield`, and its `finally` runs only
when the interpreter finalizes it: a later turn of the loop, unordered against
whatever the consumer does next. `AsyncPostgresDatabase.stream_read` yields
from inside an acquired pool connection and an open transaction, and
`AsyncElasticsearchDatabase.stream_read` from inside a scroll cleared in a
`finally`, so on those two backends that gap is a connection the pool does not
have back.

Drive such a read under `aclosing_iter`:

```python
from dataknobs_common import aclosing_iter

async with aclosing_iter(db.stream_read(query)) as records:
    async for record in records:
        if seen_enough(record):
            break   # the connection goes back here, not at finalization
```

Two rules follow from it, and together they are the whole convention:

- **A frame closes the stream it opened.** `db.stream_read(...)` written in
  your own function is yours to close if you might not exhaust it.
- **A generator closes the stream it drives.** An `async def` generator that
  forwards another's items is closed *by its own consumer*, and the
  `GeneratorExit` that arrives leaves its `async for` without closing what it
  was iterating — so a chain of forwarding generators releases nothing unless
  every link says it.

The second is why passing a stream *into* something does not transfer the
obligation: `db.stream_write(records)` stops consuming on a failed batch, and
`records` stays yours.

#### Paging through `search`

A backend with no server-side cursor streams one statement per page. The
SQLite and DuckDB backends do, through `iter_search_pages` /
`aiter_search_pages` (`dataknobs_data.streaming`), which take the backend's
page reader, the query and the config. Each page is `stream_page(query,
streamed, batch_size)`: the query's own sort and then the key, with the
query's limit honoured and its offset skipped on the first page. The reader,
`search_page(page, after)`, returns the page's records and its last row's
sort keys, and the next page begins strictly after a row holding them —
`SQLQueryBuilder.build_page_query(page, after)` writes that statement and
`page_records` splits its rows. So a stream of a table nobody writes reads
the rows `search(query)` returns, ties in the sort broken by the key. On a
table somebody writes meanwhile, a row present for the whole stream, its sort
value unchanged, is read once; a row written meanwhile is read if it sorts
after the stream's position; and a row whose sort value changes moves with
it, so it can be read twice or not at all. The key must be unique: of two
rows agreeing on every sort key and the key, the one after a page boundary is
not read. The key is how the pages fit together, not an order the stream
promises.

The next page is placed by the keys as the driver returned them, so each key
a layout sorts by must come back from its driver as exactly the value it is
(`ColumnLayout.sort_keys`). A page that ends on the keys it was read after —
a reader that ignored `after`, or a key the driver changed — raises
`OperationError` rather than being read again forever.

What a page costs depends on the sort. With no sort, a page is ordered by the
key alone, and on a SQLite table this package created each page seeks the
primary key's index from the last row read. A sort on a field reads every row
the query matches, on each page.

`StreamConfig` is a frozen `StructuredConfig` (from `dataknobs-common`):
it loads from a plain dict via `StreamConfig.from_dict({"batch_size":
100})` and is immutable — build a modified copy with
`dataclasses.replace(config, batch_size=200)` rather than assigning to a
field. Its `batch_size > 0` / `prefetch >= 0` / positive-`timeout`
validation fires on both direct construction and `from_dict`.

## Validation Module

The validation module (`dataknobs_data.validation`) provides schema-based validation with constraints and type coercion.

### Schemas

Define validation schemas for your data.

```python
from dataknobs_data import FieldType
from dataknobs_data.validation import Schema
from dataknobs_data.validation.constraints import Required, Range, Length, Pattern

# Create schema
schema = Schema("UserSchema")
schema.field("id", FieldType.INTEGER, required=True)
schema.field("name", FieldType.STRING, 
    constraints=[Length(min=1, max=100)])
schema.field("email", FieldType.STRING,
    constraints=[Pattern(r"^.+@.+\..+$")])
schema.field("age", FieldType.INTEGER,
    constraints=[Range(min=0, max=150)])

# Validate record
record = Record({"id": 1, "name": "Alice", "email": "alice@example.com", "age": 30})
result = schema.validate(record)
if result.valid:
    print("Valid record!")
else:
    print("Errors:", result.errors)

# With type coercion
record = Record({"id": "1", "age": "30"})  # String values
result = schema.validate(record, coerce=True)  # Will convert to int
```

### Constraints

Built-in constraints for field validation:

```python
import re

from dataknobs_data.validation.constraints import (
    All, AnyOf, Custom, Enum, Length, Not, Pattern, Range, Required, Unique,
)

# Required fields
Required()  # Field must be present and non-None
Required(allow_empty=True)  # Allow empty strings/collections

# Numeric ranges
Range(min=0, max=100)  # Inclusive range
Range(min=0)  # Only minimum
Range(max=100)  # Only maximum
Range(min=0, max=1, min_exclusive=True, max_exclusive=True)  # Exclusive bounds

# String/collection length
Length(min=1, max=50)  # Length constraints
Length(min=5)  # Minimum length only

# Pattern matching
Pattern(r"^\d{3}-\d{4}$")  # Regex pattern
Pattern(re.compile(r"^[A-Z]+$", re.IGNORECASE))  # Compile first to pass flags

# Enumeration
Enum(["active", "inactive", "pending"])  # Must be one of values
Enum(["ACTIVE", "INACTIVE"], case_sensitive=False)  # Case-insensitive match

# Uniqueness (tracked on the ValidationContext passed to check())
Unique()  # Value must be unique across all records
Unique(field_name="email")  # Namespace the uniqueness set

# Custom validation
def validate_email(value):
    return "@" in value and "." in value
Custom(validate_email, "Invalid email format")

# Composite constraints
All([Required(), Range(min=0)])  # All must pass
AnyOf([Pattern(r"^\d+$"), Pattern(r"^[A-Z]+$")])  # At least one must pass
Not(Enum(["banned"]))  # Must NOT satisfy the wrapped constraint

# Constraint composition with operators
constraint = Required() & Range(min=0, max=100)  # AND  -> All
constraint = Length(min=10) | Pattern(r"^\d{5}$")  # OR  -> AnyOf
constraint = ~Enum(["banned"])  # NOT -> Not
```

### Coercion

Type coercion for automatic type conversion:

```python
from dataknobs_data import FieldType
from dataknobs_data.validation import Coercer

coercer = Coercer()

# Coerce single value
result = coercer.coerce("123", FieldType.INTEGER)
if result.valid:
    value = result.value  # 123 (int)

# Coerce multiple values
data = {"age": "30", "active": "true", "score": "95.5"}
results = coercer.coerce_many(data, {
    "age": FieldType.INTEGER,
    "active": FieldType.BOOLEAN,
    "score": FieldType.FLOAT
})
```

## Migration Module

The migration module (`dataknobs_data.migration`) provides data transformation and migration capabilities.

### Operations

Define reversible operations to transform records:

```python
from datetime import datetime
from dataknobs_data.migration import (
    AddField, RemoveField, RenameField, TransformField, CompositeOperation,
)

# Add a field (uses default_value when the field is absent)
add_op = AddField("status", default_value="active")

# Remove a field
remove_op = RemoveField("deprecated_field")

# Rename a field
rename_op = RenameField("old_name", "new_name")

# Transform a field's value (pass reverse_fn to keep it reversible)
def uppercase(value):
    return value.upper() if value else value
transform_op = TransformField("name", uppercase)

# Composite operation applies its members in order
composite = CompositeOperation([
    AddField("created_at", default_value=datetime.now()),
    RemoveField("temp_field"),
    RenameField("user_name", "username"),
])
```

### Migrations

A `Migration` is an ordered, reversible set of operations between two versions:

```python
from dataknobs_data.migration import Migration, AddField, RemoveField

# Create a migration (from_version, to_version, optional description)
migration = Migration(
    from_version="1.0.0",
    to_version="2.0.0",
    description="Add status field to user records",
)

# Add operations (fluent — add() returns the migration)
migration.add(AddField("status", default_value="active"))
migration.add(RemoveField("legacy_field"))

# Apply to a record (returns the migrated Record)
record = Record({"name": "Alice", "legacy_field": "old"})
migrated = migration.apply(record)

# Reverse it by applying the operations backwards
original = migration.apply(migrated, reverse=True)
```

### Migrator

`Migrator` is a stateless orchestrator; the source and target are passed per
call. See the [Batch Processing Guide](batch-processing-guide.md) for the
streaming write path (`StreamConfig` / `StreamResult`) and the full
conflict-policy API; `migrate_stream` / `migrate_parallel` / `migrate_async`
are the streaming siblings of `migrate`.

```python
from dataknobs_data.migration import Migrator

migrator = Migrator()

# A transform may be a Transformer or a Migration; here we evolve schema.
migration = Migration(from_version="1.0.0", to_version="2.0.0")
migration.add(AddField("version", default_value=2))

# Batched migration is synchronous.
progress = migrator.migrate(
    source_db,
    target_db,
    transform=migration,
    query=Query().filter("type", Operator.EQ, "user"),
    batch_size=100,
    on_progress=lambda p: print(f"Progress: {p.percent:.0f}%"),
)

print(f"Migrated: {progress.succeeded}")
print(f"Failed: {progress.failed}")
print(f"Duration: {progress.duration:.2f}s")

# Conflict policy for idempotent re-runs into a populated target:
progress = migrator.migrate(source_db, target_db, on_conflict="upsert")
```

## Backends

The DataKnobs Data Package supports multiple storage backends to fit different use cases. Choose a backend based on your requirements for persistence, performance, scalability, and features.

### Backend Comparison

| Backend | Persistent | Vector Support | Best For | Installation |
|---------|-----------|----------------|----------|--------------|
| **Memory** | No | No | Testing, caching, temporary data | Built-in |
| **File** | Yes | No | Simple storage, JSON/CSV/Parquet files | Built-in |
| **SQLite** | Yes | Yes (Python) | Embedded database, single-user apps | Built-in |
| **DuckDB** | Yes | No | Analytics, OLAP, large datasets | `pip install duckdb` |
| **PostgreSQL** | Yes | Yes (pgvector) | Production, multi-user, ACID | `pip install dataknobs-data[postgres]` |
| **Elasticsearch** | Yes | Yes (native KNN) | Full-text search, large-scale search | `pip install dataknobs-data[elasticsearch]` |
| **S3** | Yes | No | Cloud storage, distributed systems | `pip install dataknobs-data[s3]` |

### Choosing the Right Backend

**For development and testing:**
- Use **Memory** for unit tests and prototyping

**For local file storage:**
- Use **File** for simple JSON/CSV data persistence
- Use **SQLite** for transactional workloads with relationships
- Use **DuckDB** for analytical queries and large datasets

**SQLite vs DuckDB:**
- Choose **SQLite** when you need:
  - ACID transactions and concurrent writes
  - Vector similarity search
  - Standard SQL database operations (OLTP)
  - Maximum compatibility

- Choose **DuckDB** when you need:
  - Fast analytical queries (aggregations, joins, window functions)
  - Columnar storage efficiency
  - Reading large datasets (10M+ rows)
  - Data warehousing and OLAP workloads

**For production:**
- Use **PostgreSQL** for multi-user applications requiring strong consistency
- Use **Elasticsearch** for full-text search and complex queries
- Use **S3** for cloud-native, distributed storage

### Memory Backend

In-memory storage for testing and development:

```python
from dataknobs_data import DatabaseFactory

# Create and connect
factory = DatabaseFactory()
db = factory.create(backend="memory")
db.connect()

# Use the database
record = Record(data={"name": "Alice", "age": 30})
record_id = db.create(record)

# Close when done
db.close()
```

Or using the async factory:

```python
from dataknobs_data import AsyncDatabaseFactory

factory = AsyncDatabaseFactory()
db = factory.create(backend="memory")
await db.connect()

# Use database
record_id = await db.create(record)

await db.close()
```

### File Backend

File-based storage supporting JSON, CSV, and Parquet formats:

```python
from dataknobs_data import DatabaseFactory

factory = DatabaseFactory()

# JSON format (default)
db = factory.create(
    backend="file",
    path="/data/records.json",
    format="json"
)
db.connect()

# CSV format
db = factory.create(
    backend="file",
    path="/data/records.csv",
    format="csv"
)
db.connect()

# Parquet format
db = factory.create(
    backend="file",
    path="/data/records.parquet",
    format="parquet",
    compression="gzip"
)
db.connect()
```

### SQLite Backend

SQLite database storage with optional vector support:

```python
from dataknobs_data import DatabaseFactory

factory = DatabaseFactory()

# Basic SQLite database
db = factory.create(
    backend="sqlite",
    path="/data/database.db",
    table="records"
)
db.connect()

# In-memory SQLite database
db = factory.create(
    backend="sqlite",
    path=":memory:"
)
db.connect()

# With vector support for similarity search
db = factory.create(
    backend="sqlite",
    path="/data/vector.db",
    table="records",
    vector_enabled=True,
    vector_metric="cosine"  # cosine, euclidean, dot_product, l1 (aliases accepted)
)
db.connect()
```

Each connection registers a `REGEXP` function, so `Operator.REGEX` answers as
`Filter.matches` does: an unanchored `re.search` over a string, and no match
for any other value (`sqlite_regexp` and `register_regexp`, in
`dataknobs_data.backends.sqlite_mixins`, for a connection of your own). A
table in somebody else's file is read with `layout: native`; see
[Native Column Layouts](#native-column-layouts).

#### Which metrics a backend can actually serve

Four metrics, six spellings: `inner_product` and `dot_product` name one
metric, as do `l2` and `euclidean`. `DistanceMetric.resolve()` settles any of
them, plus the aliases `DistanceMetric.get_aliases()` publishes (`cos`, `ip`,
`manhattan`, …), and refuses anything else rather than falling back to cosine.
What a backend does with the result is not uniform:

| Backend | `cosine` | `euclidean` | `dot_product` | `l1` |
|---|---|---|---|---|
| memory, file, SQLite, S3 (both lanes) | ✅ | ✅ | ✅ | ✅ |
| Postgres (both lanes) | ✅ | ✅ | ✅ | ✅ pgvector ≥ 0.7.0 |
| Elasticsearch (both lanes) | ✅ | ✅ `l2_norm` | ✅ | ❌ raises |

Elasticsearch has no `dense_vector` similarity for L1, so asking for it on
`create_vector_index` raises `ValueError` rather than quietly building a
cosine mapping.

Two further Elasticsearch-specific notes, because neither is guessable:

- **`metric` on `vector_search` does not choose the ranking there.**
  Elasticsearch ranks k-NN by the `similarity` recorded in the field's
  *mapping*, fixed when the index was created. The metric passed to a search
  is recorded on each hit and changes nothing about the order, so on a field
  whose mapping was built under a different metric it reports what was asked
  for rather than what ran. `create_vector_index` is where the choice is made.
- **`score_threshold` is compared against each backend's own scale.** The ten
  Python-path and Postgres backends report a raw similarity; Elasticsearch
  passes its own `_score` through unconverted. Elasticsearch defines that
  score per similarity — `(1 + cos) / 2` for `cosine`, `1 / (1 + l2²)` for
  `l2_norm` — so one threshold constant does not cut at the same place on
  both.

### DuckDB Backend

DuckDB database backend optimized for analytical workloads with columnar storage:

```python
from dataknobs_data import DatabaseFactory, AsyncDatabaseFactory

# Sync version
factory = DatabaseFactory()

# File-based DuckDB database
db = factory.create(
    backend="duckdb",
    path="/data/analytics.duckdb",
    table="records"
)
db.connect()

# In-memory DuckDB database (fast analytics)
db = factory.create(
    backend="duckdb",
    path=":memory:"
)
db.connect()

# With custom configuration
db = factory.create(
    backend="duckdb",
    path="/data/analytics.duckdb",
    table="records",
    timeout=10.0,
    read_only=False
)
db.connect()

# Async version
async_factory = AsyncDatabaseFactory()
db = async_factory.create(
    backend="duckdb",
    path="/data/analytics.duckdb"
)
await db.connect()
```

**DuckDB Features:**
- Optimized for analytical (OLAP) workloads
- Columnar storage for efficient querying
- 10-100x faster than SQLite for analytics
- Supports complex queries with aggregations
- Both file-based and in-memory modes
- Ideal for data analysis, reporting, and ETL
- Reads a table in somebody else's file with `layout: native`, opened
  `read_only`; see [Native Column Layouts](#native-column-layouts)

### PostgreSQL Backend

PostgreSQL database storage:

```python
from dataknobs_data import AsyncDatabaseFactory

factory = AsyncDatabaseFactory()

db = factory.create(
    backend="postgres",
    host="localhost",
    port=5432,
    database="mydb",
    user="user",
    password="pass",
    table="records"
)
await db.connect()

# With vector support (requires pgvector extension)
db = factory.create(
    backend="postgres",
    host="localhost",
    database="mydb",
    user="user",
    password="pass",
    vector_enabled=True,
    vector_metric="cosine"
)
await db.connect()
```

### Native Column Layouts

`SQLQueryBuilder` (`dataknobs_data.backends.sql_base`) reads its table through
a `ColumnLayout` (`dataknobs_data.backends.column_layout`). `JsonbLayout`, the
default, is the table the SQL backends create. `NativeColumnLayout` reads a
table with ordinary typed columns: only the declared columns, a scope ANDed
into every read, every write refused, and every filter answered as
`Filter.matches` answers it. The PostgreSQL, SQLite and DuckDB backends take
it by configuration (`layout: native`); SQLite and DuckDB open the file
read-only. See
[the Query System](https://kbs-labs.github.io/dataknobs/packages/data/query/#tables-with-their-own-columns-native-layout).

```python
from dataknobs_data.backends.column_layout import NativeColumnLayout, read_layout_config
from dataknobs_data.backends.sql_base import SQLQueryBuilder

layout = read_layout_config(
    {"layout": "native", "id_column": "node_id",
     "scope": [{"field": "status", "operator": "=", "value": "live"}]},
    schema,
)
builder = SQLQueryBuilder("nodes", dialect="postgres", layout=layout)
record = builder.record_from_row(row)
```

| Name | Import | Role |
|---|---|---|
| `ColumnLayout` | `dataknobs_data.backends.column_layout` | how a table's rows are laid out; subclass it for a table neither layout reads (read-only: only `JsonbLayout` may set `writable`; renders for `NATIVE_DIALECTS` unless `check_dialect` is overridden) |
| `NATIVE_DIALECTS` | the same | the dialects the clause primitives render for: `postgres`, `sqlite`, `duckdb` |
| `SQLQueryBuilder.typed_clause`, `operator_clause`, `membership_clause`, `bind_bound`, `bind_comparand`, `time_reading`, `code_point_order`, `param_placeholder` | `dataknobs_data.backends.sql_base` | the clause primitives a layout renders with |
| `comparand`, `NumberDomain`, `INT64_OR_DOUBLE`, `HUGEINT`, `DOUBLE`, `MATCHES_NONE`, `MATCHES_ALL` | `dataknobs_data.backends.sql_types` | what a number bound is compared with where a column cannot hold it |
| `SQLQueryBuilder.TYPED_OPERATORS`, `ORDERED_OPERATORS`, `STRING_ONLY_OPERATORS` | the same | which primitive renders which operator |
| `TIME_READINGS`, `ZONED_WALL_CLOCK`, `NEVER` | `dataknobs_data.backends.sql_types` | the readings a layout's `expr_for` is asked about, beside `"string"`, `"number"` and `"boolean"` |
| `JsonbLayout`, `NativeColumnLayout` | `dataknobs_data.backends.column_layout` | the two layouts |
| `read_layout_config(config, schema, *, origin=None, context=None)` | the same | reads `layout:`, `id_column:` and `scope:` |
| `SqlType`, `sql_types` | `dataknobs_data` | what a declared SQL type holds; the registry of them (`uuid`, `timestamptz`) |
| `SQL_TYPE_KEY` | `dataknobs_data` | `"sql_type"`, the field key naming one |
| `NATIVE_FIELD_KEYS` | `dataknobs_data` | the field keys a native table's schema takes: `FIELD_KEYS` and `sql_type`, which every other door refuses |
| `NAIVE_TIME`, `ZONED_INSTANT` | `dataknobs_data` | the time kinds an `SqlType` declares |
| `ColumnLayoutConfig` | `dataknobs_data.backends.config` | the `layout:`, `id_column:` and `scope:` keys a SQL backend's configuration carries, and the create switches it resolves from the layout; `creates_table` reads `auto_create_table` as the bool it resolved to (and, on the DuckDB configs, `opens_read_only` reads `read_only`) |
| `ColumnLayoutMixin`, `NATIVE_REFUSED` | `dataknobs_data.backends.layout_backend` | what reading through a layout means for a backend: the one builder, every `NATIVE_REFUSED` operation refused under the native layout, no `CONDITIONAL_WRITE` |
| `FileLayoutMixin` | `dataknobs_data.backends.layout_backend` | a `ColumnLayoutMixin` for a table in a database file, shared by the SQLite and DuckDB backends: the refusal by name of a file that will not open read-only or that its owner holds, which an engine's error each is, and the directory a file is made in |

See [Field Types](https://kbs-labs.github.io/dataknobs/packages/data/field-types/#sql-types-for-tables-with-their-own-columns) for registering one.

### S3 Backend

AWS S3 storage:

```python
from dataknobs_data import AsyncDatabaseFactory

factory = AsyncDatabaseFactory()

db = factory.create(
    backend="s3",
    bucket="my-bucket",
    prefix="records/",
    region="us-west-2",
    access_key_id="key",
    secret_access_key="secret"
)
await db.connect()

# Using IAM role (no credentials needed)
db = factory.create(
    backend="s3",
    bucket="my-bucket",
    prefix="records/"
)
await db.connect()

# With custom S3-compatible endpoint (e.g., MinIO)
db = factory.create(
    backend="s3",
    bucket="my-bucket",
    endpoint_url="http://localhost:9000",
    access_key_id="minioadmin",
    secret_access_key="minioadmin"
)
await db.connect()
```

### Elasticsearch Backend

Elasticsearch storage:

```python
from dataknobs_data import AsyncDatabaseFactory

factory = AsyncDatabaseFactory()

# Basic Elasticsearch connection
db = factory.create(
    backend="elasticsearch",
    hosts=["http://localhost:9200"],
    index="records"
)
await db.connect()

# With authentication
db = factory.create(
    backend="elasticsearch",
    hosts=["https://elastic.example.com:9200"],
    index="records",
    basic_auth=("elastic", "changeme")
)
await db.connect()

# With vector support for KNN search
db = factory.create(
    backend="elasticsearch",
    hosts=["http://localhost:9200"],
    index="records",
    vector_enabled=True,
    vector_metric="cosine"
)
await db.connect()
```

**Updates.** `update`, `update_batch` and an `upsert` with an `expected_version`
replace the stored record, as on every backend. They do so with an inline Painless
script, so a cluster whose `script.allowed_types` or `script.allowed_contexts`
excludes inline update scripts refuses them.

**Query semantics.** The Elasticsearch backend translates every `Filter` through
one shared translator, so the sync backend, async backend, and vector/hybrid
pre-filters agree:

- **`metadata.<key>` is the record's metadata**, as on every backend, and every
  other name a field of its data. What follows holds for both.
- **A field is reached by how the index maps it.** The backend asks Elasticsearch
  (the field capabilities API, which needs only the `read` privilege) about each
  field a query filters or sorts by, and remembers the answer until `close()`. A
  field mapped as `text` is compared and sorted through its keyword sub-field,
  whatever that is called; a keyword, number, date or boolean field is used
  directly. A field the index does not map yet matches nothing, sorts as a
  missing value, and is asked about again by the next query. A pattern on
  a number, boolean, object, nested or vector field matches nothing, negated or not.
- **A bound of another kind matches nothing on a number or boolean field**, in
  equality, membership and range alike; nor does a number or boolean on `id`, a
  boolean on a date field, or anything but a string on an `ip` field. On
  a string field, unlike other backends, a bound that is not a string is compared
  as text, because the index holds `5` and `"5"` alike. A number on a date field
  is read as epoch milliseconds, whether the document holds a number or a string.
- **A negated operator** (`NEQ`, `NOT_IN`, `NOT_LIKE`, `NOT_BETWEEN`, `NOT_CONTAINS`) matches only
  a document that has a value, as on every backend.
- **A field holding a list is compared whole**, as on every backend: `["a", "b"]`
  does not equal `"a"`, is matched by `NEQ "a"`, and has a value even when it is
  empty. A name leading into a list (`items.name`) has no value. Elasticsearch
  cannot tell a list from its elements, so each document written names the fields
  that hold one in a top-level `list_fields`. A document written without it, by an
  earlier version or another client, is compared element by element until it is
  written again. So is every document of an index whose mapping has `dynamic`
  `false` and no `list_fields`; one that is `strict` refuses a record holding a
  list until `list_fields` is added to it, as a keyword with a `keyword`
  sub-field. An index created without `list_fields` by an earlier version or
  elsewhere maps it on the first write of a list, and by default leaves out a
  path longer than 256 characters (`data.` or `metadata.` included); a list there is compared
  element by element. Elasticsearch refuses `EQ` or `NEQ` with a list as the
  value, and `IN` or `NOT_IN` with a list among the values.
- **`CONTAINS` finds nothing in a document written without `list_fields`**, and
  `NOT_CONTAINS` matches it if the field has a value, until it is written again.
  The same holds for a path left out as above, written again or not. A
  list inside a list is read as its elements, unlike other backends: `[["a"]]`
  contains `"a"`.
- **A string compared with a date field is read as a date** by equality and range
  alike, and Elasticsearch refuses one that is not a date. An `ip` field reads
  its operand the same way.
- **What the index cannot answer raises `ValueError`**, negated or not, where
  it would otherwise match nothing or every value. A `text` field with no keyword
  sub-field (a mapping made elsewhere) has no full value to reach, so every
  comparison and pattern on it raises, and Elasticsearch refuses to sort by it.
  A pattern raises on a date, an `ip` and any other field Elasticsearch does not
  match as text. `EXISTS` and `NOT_EXISTS` are answered on all of these. Under an alias,
  one index that maps the field this way is enough to raise, except where another
  maps a keyword sub-field. That is then used for all of them, and an index
  without it has nothing there: none of its records match, and every one that has
  a value matches the negation.
- **A `*` in a field name** is part of the name, as on every backend. Elasticsearch's
  `exists` reads it as any characters, so `EXISTS`, `NOT_EXISTS` and the negated
  operators raise `ValueError` when the index maps both a field of that exact name
  (`p*`) and another that matches (`price`). If it maps no field of that name, no
  record has a value. Such a name is asked about by every query.
- **`REGEX`** finds a Python pattern anywhere in the **full field value**
  (case-sensitive), as `re.search` does, except that `\d` and `\w` are ASCII.
  The pattern is translated to Lucene's syntax
  (`python_regex_to_lucene`, in `backends.elasticsearch_regex`). One that
  cannot be raises `ValueError`: look-around, `\b`, back-references, atomic
  groups, possessive repeats, inline flags that change matching, an anchor that
  is not at an end of the pattern (as in `a^b`), one nested too deeply to read,
  and one that is not a regular expression.
  Elasticsearch itself refuses, with the client's error, a translated pattern
  longer than `index.max_regex_length` (1000) or costlier than its 10,000
  `max_determinized_states`. Translating lengthens a pattern (`\s` becomes 21
  characters), and finding one anywhere costs more than matching a whole value:
  `x{314}` is the longest such repeat it accepts, against `^x{10000}\Z`. A pattern
  that does not start with `^` is tried against every distinct value of the field.
- **`LIKE`/`NOT_LIKE`** treat only `%` and `_` as wildcards and match
  case-insensitively, folding ASCII case only; a literal `*`, `?`, or `\` in
  the pattern is escaped to match verbatim. The case-insensitive form requires
  **Elasticsearch ≥ 7.10**.
- **`Filter("id", ...)`** targets the record's storage key via a stamped
  top-level `id` keyword field. This is the cross-backend reserved-name contract
  (see [Querying by identifier and key prefix](#querying-by-identifier-and-key-prefix)
  for the full note, including how a `data` field named `id` is shadowed); the
  detail here is only the ES-specific mechanism. Records indexed by an older
  version that did not stamp a *minted* `id` must be reindexed to become
  `id`-queryable; `read(id)` is unaffected.
- An operator the translator cannot express raises `ValueError` rather than
  silently matching every document.
- **A read that some shard did not answer raises `DatabaseError`**, as does one
  that timed out, rather than returning what the other shards found. Its
  `context["failures"]` lists the failures Elasticsearch gave. `stream_read` on
  the async backend may have yielded records before it raises.

**The index it creates.** Both backends create a missing index with the same
mapping. A string in a record's data or metadata is `text` with a `keyword` sub-field of up
to 8191 characters; a longer string is stored and text-searched, but no
comparison matches it, so a negated one does, and it sorts as a missing value.
`date_detection` is off, so a string is compared as text whatever the first
document held. A `datetime`
bound is therefore compared as its ISO 8601 text, which orders with other values
of that form; map a field as `date` to have it compared as time:

```python
db = AsyncElasticsearchDatabase({
    "hosts": ["http://localhost:9200"],
    "index": "records",
    "mappings": {"properties": {"data": {"properties": {"due": {"type": "date"}}}}},
    "settings": {"number_of_shards": 3},
})
```

`mappings` is laid over the declared mapping: a key it names wins and the rest
are kept, and its `dynamic_templates` are tried first. `settings` replaces the
default settings. Neither changes an index that already exists. One created by an
earlier version keeps its 256-character `keyword` sub-fields, past which a string
is not compared, and any field it detected as a date. Reindex into a new index to
change either.

## Testing Utilities

`dataknobs_data.testing` provides deterministic vector draws — for this
package's own tests, and for consumers testing their own implementations of the
`VectorStore` protocol — plus `HoldingStreamDatabase`, for testing that a
consumer of `stream_read` closes the read it opened,
`ScriptedSyncMemoryDatabase` and `ScriptedAsyncMemoryDatabase`, for a memory
database that records its calls and fails where a test tells it to, and
`seed_elasticsearch_records`, for seeding a shared Elasticsearch corpus.

Each helper builds its own `numpy.random.Generator`. Nothing here touches the
process-global RNG, so a draw in one test cannot shift what any later test
draws.

```python
from dataknobs_data.testing import text_embedding, vector, vectors

stored = vectors(10, 128)       # (10, 128) float32 — ten rows that differ
query = vector(128, seed=1)     # one (128,) float32 vector; the distinct seed
                                # keeps it from being row 0 of `stored`
embedding = text_embedding("some document text")   # (384,), derived from text
```

| Function | Returns |
|---|---|
| `vectors(count, dim, seed=0)` | `(count, dim)` float32 array |
| `vector(dim, seed=0)` | one `(dim,)` float32 vector — row 0 of the above |
| `text_embedding(text, dim=384)` | `(dim,)` float64 vector seeded from `text[:10]` |

Two draws sharing a seed are equal, which is the property `text_embedding`
exists to provide: the same text always yields the same vector. It also means
that where a test needs N vectors that differ, they have to be drawn together
with `vectors(n, dim)` and indexed into — calling `vector(dim)` once per loop
iteration passes the same default seed every time and returns N copies of one
vector.

### `HoldingStreamDatabase`

An `AsyncDatabase` whose `stream_read` acquires something at the top and
releases it in a `finally`. `held` is `1` while a read is open and `0` once it
is closed, so a test asserts at the close rather than eventually:

```python
from dataknobs_common import aclosing_iter
from dataknobs_data.testing import HoldingStreamDatabase

walked_away = HoldingStreamDatabase([{"id": "a"}, {"id": "b"}])
async for _record in walked_away.stream_read():
    break
assert walked_away.held == 1        # the read is suspended, holding

closed = HoldingStreamDatabase([{"id": "a"}, {"id": "b"}])
async with aclosing_iter(closed.stream_read()) as records:
    async for _record in records:
        break
assert closed.held == 0             # the close reached it
```

Asserting *eventually* is what an unfixed consumer already satisfies: an async
generator left suspended runs its `finally` when the interpreter finalizes it,
so a test that settles the loop first passes either way.

Use it wherever the code under test consumes `stream_read` and can stop early.
`AsyncPostgresDatabase.stream_read` yields from inside an acquired pool
connection and an open transaction and `AsyncElasticsearchDatabase.stream_read`
from inside a scroll, so for those two the gap is a real resource — and neither
can stand in for itself in a unit test, while a memory backend holds nothing
and so measures the same before and after a fix.

| Member | Meaning |
|---|---|
| `HoldingStreamDatabase(rows)` | a database whose every read yields `rows`, one `Record` per mapping |
| `held` | how many reads are open right now; `0` at rest |
| `opens` | how many reads have been started, ever |

Filters are not applied, so every row reaches the consumer and a break is the
consumer's own decision rather than an empty read's. `limit` is applied,
because a bounded read is where a caller most expects the generator to have
finished on its own — and it has not, which is usually the point.

### `ScriptedSyncMemoryDatabase` and `ScriptedAsyncMemoryDatabase`

A memory database that records every call it receives and raises where a test
tells it to. Use it for a test of what a caller does when its database fails —
a batch refused, one record refused, a connection that will not open — or of
what the caller asked the database to do, rather than writing a subclass that
overrides one method to raise or to count. Every call not told to fail runs
the memory backend's own code, and what it stored is really stored.

```python
from dataknobs_data import Record
from dataknobs_data.testing import ScriptedSyncMemoryDatabase

db = ScriptedSyncMemoryDatabase()
db.fail_on("create_batch", ValueError("batch refused"), calls=1)
db.fail_on("create", ValueError("refused"), where=lambda r: r.get_value("n") == 2)

rows = [Record({"n": n}) for n in (1, 2, 3)]
try:
    db.create_batch(rows)                   # the first batch is refused...
except ValueError:
    for row in rows:                        # ...so fall back to one at a time
        try:
            db.create(row)
        except ValueError:
            pass                            # n == 2 is refused

assert sorted(r.get_value("n") for r in db.all()) == [1, 3]
assert len(db.calls_to("create")) == 3
assert db.calls_to("create_batch")[0].arguments["records"] == rows
```

`fail_on(operation, error, *, calls=None, where=None, when=None)` makes
`operation` raise before it does anything, so a refused write writes nothing.
A call fails when every filter given holds for it:

| Argument | Meaning |
|---|---|
| `error` | an exception, raised as it is; an exception class, raised with a message naming the operation; or a factory taking the `DatabaseCall` and returning the exception |
| `calls` | which calls to the operation fail, counting from 1 and counting every call to it since the database was made — `calls=1` fails the first only; `None` fails every call |
| `where` | fails a call carrying a record this returns true for; for a batch, a call carrying any such record. Only for the operations that carry records: `create`, `update`, `upsert`, `create_batch`, `update_batch`, `upsert_batch` |
| `when` | fails a call this returns true for, given the whole `DatabaseCall` — for what `where` cannot see, such as the `id` passed to `update` or `read` |

It returns an `InjectedFault`, whose `clear()` lets the operation succeed again
and whose `fired` counts how often it raised. A fault that could never fire is
refused when it is set: an operation that is not scripted, a call number below
1, or `where` on an operation that carries no record each raise `ValueError`,
and an `error` that is a class but not an exception raises `TypeError`.

| Member | Meaning |
|---|---|
| `calls` | every call received, in order, as `DatabaseCall(operation, arguments)`; `arguments` maps parameter name to what the caller passed. Clear it to start counting afresh; that does not renumber the calls a fault's `calls` names |
| `calls_to(operation)` | the calls to one operation |
| `SCRIPTED_OPERATIONS` | the operations recorded and scriptable: the record surface, the batch and streaming operations, `connect` and `close`. The vector surface is not among them |

Two things follow from recording at the method rather than at the store. The
calls the database makes to itself are recorded and can fail too: the memory
`all()` and `stream_read(query)` call `search`, so a fault on `search` reaches
both, and `update_batch` calls `update` once per record. And a `stream_read` is
recorded, and fails, when it is first iterated, as a backend's own read does —
not when it is called; a read created and never iterated leaves no record, so
assert on `calls` as a whole when the claim is that the store was not reached.

The log holds the caller's own objects rather than copies. A subclass that
overrides an operation replaces its wrapper, so the override is recorded and
scripted only if it calls `super()`. Nothing is locked: drive one instance from
one thread or one event loop.

The two classes are twins: the same arguments and the same log, with
`fail_on` and `calls_to` synchronous on both, since neither waits on anything.

### `seed_elasticsearch_records`

`make_elasticsearch_corpus`, a fixture from `dataknobs-common`'s pytest plugin,
seeds an Elasticsearch index once and shares it between the tests that only
read it (see the *Shared Integration Fixtures* section of
`packages/common/docs/testing.md`). It takes the seed as a callable, because
`dataknobs-common` cannot import a backend. `seed_elasticsearch_records(records,
**config)` returns the usual one:

```python
from dataknobs_data import Record
from dataknobs_data.testing import seed_elasticsearch_records

RECORDS = [Record({"n": n}, id=f"r{n}") for n in range(25)]

@pytest.fixture
def corpus(make_elasticsearch_corpus):
    return make_elasticsearch_corpus("test_records_", seed_elasticsearch_records(RECORDS))
```

The seed opens a `SyncElasticsearchDatabase` on the corpus config, so the index
has the backend's own mapping, writes every record with one `create_batch`, and
closes it. Record ids are kept, and minted where absent. Keyword arguments
(`mappings=`, `settings=`, any backend option) are laid over the corpus config.
`records` is read once, when the seed is built, so a generator is fine.

## Exceptions

The package defines specific exceptions for different error scenarios:

```python
from dataknobs_data import (
    DataknobsDataError,  # Base exception
    RecordNotFoundError,  # Record doesn't exist
    RecordValidationError,  # Validation failed
    FieldTypeError,  # Invalid field type
    DatabaseConnectionError,  # Connection issues
    DatabaseOperationError,  # Operation failed
    QueryError,  # Invalid query
    SerializationError,  # Serialization failed
    BackendNotFoundError,  # Unknown backend
    ConfigurationError,  # Invalid configuration
    ConcurrencyError,  # Concurrent access issue
    TransactionError,  # Transaction failed
    MigrationError  # Migration failed
)

try:
    record = await db.read("unknown-id")
except RecordNotFoundError as e:
    print(f"Record not found: {e}")
```

## Factory Functions

Convenient factory functions for creating databases:

```python
from dataknobs_data import DatabaseFactory, AsyncDatabaseFactory

# Synchronous factory
factory = DatabaseFactory()
db = factory.create(backend="memory")
db.connect()

# With configuration
db = factory.create(
    backend="postgres",
    host="localhost",
    database="mydb",
    user="user",
    password="pass"
)
db.connect()

# Asynchronous factory
async_factory = AsyncDatabaseFactory()
db = async_factory.create(backend="memory")
await db.connect()

# With configuration
db = async_factory.create(
    backend="s3",
    bucket="my-bucket",
    prefix="records/"
)
await db.connect()

# Using singleton instances
from dataknobs_data import database_factory, async_database_factory

# These are pre-instantiated factory objects
db = database_factory.create(backend="memory")
db = async_database_factory.create(backend="postgres", host="localhost")
```

## Configuration

Many components support configuration through dictionaries or environment variables:

```python
import os
from dataknobs_data import AsyncDatabaseFactory

factory = AsyncDatabaseFactory()

# From environment variables (using python-dotenv)
# Assumes you have .env file with DB_HOST, DB_PORT, etc.
db = factory.create(
    backend="postgres",
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", 5432)),
    database=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD")
)
await db.connect()

# Or use a config dict
config = {
    "host": os.getenv("DB_HOST"),
    "port": int(os.getenv("DB_PORT", 5432)),
    "database": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD")
}
db = factory.create(backend="postgres", **config)
await db.connect()
```

## Best Practices

1. **Always close connections**: Use context managers or explicitly call `close()`:
   ```python
   from dataknobs_data import AsyncDatabaseFactory

   # Using context manager (recommended)
   factory = AsyncDatabaseFactory()
   db = factory.create(backend="memory")

   async with db:
       # db is auto-connected and will auto-close
       record = Record(data={"name": "Alice"})
       await db.create(record)

   # Or manually manage connections
   db = factory.create(backend="memory")
   await db.connect()
   try:
       await db.create(record)
   finally:
       await db.close()
   ```

2. **Use type hints**: The package is fully typed for better IDE support:
   ```python
   from dataknobs_data import AsyncDatabase, Record

   async def process_record(db: AsyncDatabase, record_id: str) -> Record | None:
       return await db.read(record_id)
   ```

3. **Handle exceptions**: Catch specific exceptions for better error handling:
   ```python
   try:
       await db.create(record)
   except RecordValidationError as e:
       # Handle validation error
       pass
   except DatabaseOperationError as e:
       # Handle database error
       pass
   ```

4. **Use streaming for large datasets**: Avoid loading all data into memory:
   ```python
   # Good - streams data
   async for record in db.stream_read(query):
       process(record)
   
   # Bad for large datasets - loads all into memory
   records = await db.search(query)
   for record in records:
       process(record)
   ```

5. **Validate data before storage**: Use schemas to ensure data quality:
   ```python
   schema = create_user_schema()
   result = schema.validate(record)
   if result.valid:
       await db.create(record)
   else:
       handle_validation_errors(result.errors)
   ```