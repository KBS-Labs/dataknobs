# Changelog

All notable changes to the dataknobs-data package will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Changed

- **BREAKING: an Elasticsearch `update` replaces the stored record**, as on the
  other backends, on both twins. `update`, `update_batch` and an `upsert` with an
  `expected_version` merged into it, so a field, nested key or metadata key the
  new record lacked was still stored, searched and returned. Code that passed
  only the changed fields reads the record and updates that. The update is a
  Painless script, so a cluster whose `script.allowed_types` or
  `script.allowed_contexts` excludes inline update scripts refuses it. One that
  changes nothing still advances the version token.
- **BREAKING: `BatchOperations.update_from_dataframe` keeps the fields and
  metadata the frame does not name.** It replaced each record with its row,
  erasing them. Each record is read before it is written. Use `update_batch` to
  replace whole records.
- **BREAKING: `BatchOperations.transform_and_save` updates the records it
  queried.** It inserted a copy of each, reporting success, when their ids were
  generated, when any had a field named `id` or `record_id`, or when the
  transformer lost the name of the frame's index. The index is now the records'
  ids. A returned row that names none of them, or one twice, raises `ValueError`
  before anything is written; insert new rows and aggregates with
  `bulk_insert_dataframe`. A transformer that returns no frame raises `TypeError`.
- **BREAKING: `transform_and_save` writes only the cells the transformer
  changed.** It wrote the whole frame, leaving `NaN` in fields a record lacked and
  turning an untouched int into a float when another record lacked the field. Its
  statistics have `unchanged`, and the same keys when the query finds nothing. The
  progress callback counts the rows that changed.
- **BREAKING: a record made from a DataFrame holds Python numbers, bools and
  datetimes.** A numpy one becomes its Python equivalent, a `Timestamp` becomes a
  `datetime` (dropping its nanoseconds, with a `UserWarning`) and a missing value
  (`NaN`, `NaT`, `NA`) becomes `None`, in fields and in metadata. An int beside a
  float column stays an int. Values inside a list, dict or array are kept as they
  are. SQLite, DuckDB and file databases refused a frame of integers, and
  SQLite one with a missing number. `update_from_dataframe` finds a record whose
  integer id column is beside a float one. `TypeMapper` no longer reads a list
  holding one missing value as missing.
- **BREAKING: `metadata.<key>` in a filter or sort is the record's metadata on
  every backend**, as it already was on PostgreSQL, SQLite and DuckDB.

  | Backend | Before |
  |---|---|
  | Elasticsearch | read a data field named `metadata`, so a filter on the record's metadata matched nothing |
  | memory, file, S3 | read a data field named `metadata` first, when the record had one |

  On Elasticsearch this reaches whatever filters by metadata, such as
  `filter_metadata=` on a keyed record store, which returned no records and
  counted none. It answers for records already stored. A metadata string past 256
  characters is compared only in an index created from now on, and a list in the
  metadata is compared as one in the data is (next entry): by element, in a
  document already stored, until it is written again. Code that filtered on a data field named
  `metadata` writes the same values to the record's metadata, or renames the field.
  `Record.get_value()` is unchanged. A filter on `fields.<name>` likewise reads a
  data field named `fields` on the memory, file and S3 backends, where it read
  the field `<name>`.
- **BREAKING: an Elasticsearch filter compares a field holding a list whole**, as
  the other backends do, on both twins and in vector pre-filters. A list matched
  when any element did, `NEQ` and the other negations left it out, an empty one
  had no value, and a name leading into a list of mappings reached them. A
  document names its list fields in a top-level `list_fields`; one stored without
  it is compared as before until it is written again, and an existing index with
  a `strict` mapping refuses a record holding a list until `list_fields` is added.
  To find a record by an element, use `CONTAINS`, which finds nothing in a
  document stored without `list_fields`.
- **BREAKING: an Elasticsearch filter or sort reaches a field by how the index
  maps it**, on both twins, instead of by guessing.

  | Query | Before | Now |
  |---|---|---|
  | sort on a number field | sync raised unless its name was on a list | sorts |
  | sort on a text field | async raised | sorts |
  | sort on a field no record has | raised | the value is missing from each |
  | range with a string bound on a text field | compared lowercased words | compares the value |
  | string equality or pattern on a field mapped `keyword` | matched nothing | matches |
  | pattern on a field mapped `version` | matched nothing | matches |
  | string equality on a field mapped `date` or `ip` | matched nothing | compares the value; raises for a string that is not one |
  | number equality on a text field | matched any word | matches the whole value |

  The first query naming a field asks the index about it, one request per query
  until the field is known. The functions in `backends.elasticsearch_query` that
  build a clause take a `FieldTypes`.
- **BREAKING: an Elasticsearch comparison answers as the other backends do.**

  | Filter | Before | Now |
  |---|---|---|
  | `NEQ`, `NOT_IN`, `NOT_LIKE`, `NOT_BETWEEN` | also matched a record without the field | matches a record that has a value |
  | `NOT_LIKE` on a number, boolean, object, nested or vector field | matched every record | matches nothing |
  | range with a numeric string on a number field | compared it as the number | matches nothing |
  | a bound of another kind on a number or boolean field | raised, or matched nothing when a string | matches nothing; its negation matches every value |
  | a boolean on a date field; a bound that is not a string on an `ip` field | raised | matches nothing; its negation matches every value |
  | range with a number or boolean bound on `id` | compared as text | matches nothing |
  | `None` or NaN bound | raised, or an unbounded range | matches nothing; its negation matches every value |
  | `None` member, or a set or `dict.keys()` of members | raised | the member is dropped; the members are sent as a list |
  | a list mixing kinds | read by its first member's kind | each member by its own |
  | `BETWEEN` a number and a string | compared as text, or raised | matches nothing |

  Use `NOT_EXISTS` in an `OR` to keep the records without the field.
- **BREAKING: a `*` in a field name is part of the name in an Elasticsearch
  filter**, as on the other backends. `EXISTS`, `NOT_EXISTS` and the negated
  operators were answered for every field the name matched: `d*` `EXISTS` found
  a record with a `day`. They raise `ValueError` when the index maps a field of
  that exact name and another it matches; with no field of that name, no record
  has a value. List the fields to test for any of several.
- **BREAKING: an Elasticsearch filter the index cannot answer raises
  `ValueError`**, negated or not: any comparison or pattern on a `text` field
  with no keyword sub-field, and a pattern on a field that is not matched as
  text, such as a date or an `ip`. The filter matched nothing, or a word, and its
  negation every record. Indexes the backends create have neither unless
  `mappings` says so. Map the field with a keyword sub-field, or as a `keyword`.
  A `DatabaseSource` raises for a `text_search_fields` entry that has neither.
- **BREAKING: the text half of a sync Elasticsearch `hybrid_search` is a
  full-text search**, as on the async backend: any word in any of `text_fields`,
  or in `content`, `title` and `text` when none are named, best match first. It
  was a substring of the first field, or every record when none were named, and
  found nothing in a `text` field with no keyword sub-field. A missing index is
  `ValueError` there too, where it was `NotFoundError`.
- **BREAKING: `REGEX` on Elasticsearch finds the pattern anywhere in the value**,
  as on the other backends, in Python's syntax rather than Lucene's.

  | Pattern | Before | Now |
  |---|---|---|
  | `eag` | matched `eag` alone | finds `eagle` |
  | `^eag`, `gle$` | matched nothing | anchored |
  | `@`, `~x` | matched every record | the characters themselves |
  | `(?:ab)` | matched nothing | finds `ab` |
  | `"`, `\t` | the client's error | the characters themselves |
  | `.` | matched a newline | does not |
  | look-around, `\b`, back-references, inline flags that change matching | matched nothing, or the client's error | `ValueError` |
  | not a regular expression | the client's error | `ValueError` |
  | a long repeat, as `x{1000}` | matched the whole value | the client's error |

  Wrap a pattern in `^(?:...)\Z` to match the whole value as before. `\d` and
  `\w` are ASCII.
- **An Elasticsearch `hybrid_search` whose `text_fields` include one that cannot
  hold the text** (a number, date, boolean, ip, range, geo or vector field)
  matches nothing in that field, on both backends. The async backend raised
  `ValueError`, even when another field matched, and also when no field was named
  and the index mapped `content`, `title` or `text` that way.
- **BREAKING: an index the Elasticsearch backends create maps strings the same
  way whatever it first holds.** A data string is `text` with a `keyword`
  sub-field of up to 8191 characters, where it was 256, and `date_detection` is
  off, so an ISO date string is no longer mapped as a date and a later string
  that is not one is no longer refused. A `datetime` bound compares as ISO 8601
  text. Map a field as `date` in `mappings` to compare it as time. An existing
  index keeps its mapping: reindex to change it.
- **BREAKING: an Elasticsearch `mappings` config is laid over the declared
  mapping** rather than replacing it, so naming one field keeps the rest. The
  async backend takes `mappings` and `settings` too; it refused both.
- **BREAKING: an Elasticsearch request that fails raises.** Only a missing
  record is `None` or `False`; a rejected query, a closed, blocked or missing
  index, and an unreachable server raise the client's own error, the same one
  on both twins. What a failure answered before:

  | Operation | sync | async |
  |---|---|---|
  | `search`, `count` | `[]`, `0` | raised |
  | `read`, `read_batch` | `None` | `None` |
  | `get_version`, `exists` | `None`, `False` | raised |
  | `update`, `delete` | `False` | `False` |
  | `create_batch`, `upsert_batch` | `[]` | `[]` |
  | `update_batch`, `delete_batch` | `[False]` | `[False]` |
  | `clear` | `0` | raised |

  Vector search and `create_vector_index` already raised, and are unchanged: a
  rejected request or a missing index is `ValueError`, no answer from the
  server is `RuntimeError`, and anything else is the client's error.

  A `search` that sorts on a field Elasticsearch cannot sort by is one of
  these: the sync backend returned no records for it.
- **BREAKING: an Elasticsearch search that some shard did not answer raises
  `DatabaseError`**, on both twins. Elasticsearch answers one with a 200 holding
  what the other shards found, which was returned as the whole answer. Covers
  `search`, `count`, `stream_read`, vector and hybrid search, a shard lost
  between two pages of a read, a search that timed out, and a field lookup over
  an alias some index of which is down. `context["failures"]` lists the failures
  Elasticsearch gave. A stream may have yielded records before it raises.
- **BREAKING: a native Elasticsearch hybrid search falls back to client-side
  fusion only when the node cannot run one**, because its version or licence
  leaves RRF out. A rejected request, a refused permission or a lost connection
  raises, where it was logged as "Native RRF not available" and the search was
  sent again as two others.
- **BREAKING: a failed item in an Elasticsearch batch raises `DatabaseError`**,
  whose `context["failures"]` names every one, after the rest of the batch has
  been written. `create_batch` and `upsert_batch` left the id out of their
  result. A colliding `create_batch` id is still `DuplicateRecordError` unless
  something else failed too. `delete_batch` answers `False` for a missing
  record on both twins; the sync one answered `True`. The async batches are now
  sent in requests of up to 500 records, as the sync ones are.
- **BREAKING: `SyncElasticsearchDatabase` uses the official client alone**, and
  no longer has `es_index` or `es_client`. It raises
  `RuntimeError` for any operation after `close()`, which now closes the
  client. `create` and `upsert` raise the client's error where they raised
  `DatabaseError`, and retry as the client does (502, 503 and 504, without a
  delay) where they retried any 5xx with a backoff.
- **BREAKING: `SyncS3Database` and `AsyncS3Database` read `prefix` the same
  way**, so one config is one key layout. Unset is `records/`, any other
  value takes one trailing slash, and empty is the bucket root. A record `x`:

  | `prefix` | sync before | async before | both now |
  |---|---|---|---|
  | unset | `records/x.json` | `x.json` | `records/x.json` |
  | `"p"` | `p/x.json` | `p/x.json` | `p/x.json` |
  | `"p/"` | `p/x.json` | `p//x.json` | `p/x.json` |
  | `""` | `/x.json` | `x.json` | `x.json` |

  Records at a key that changed read as absent, with no error. An async
  database with no `prefix` keeps its location by setting `prefix: ""`. The
  other two move their objects once: from `p//` to `p/` (`aws s3 mv
  s3://bucket/p// s3://bucket/p/ --recursive`), or from `/` to the bucket root.
- **`SyncS3Database.create` keeps a `created_at` in the record's metadata**, as
  `AsyncS3Database` does, where it replaced it with the time of the write. A
  `date` or `datetime` there is stored as ISO text on both; any other value is
  stored as given, and one JSON cannot hold raises `TypeError`. A record
  read and created again under a new id keeps the old time; drop the key to
  have it stamped.
- **BREAKING: an S3 read that fails raises.** `SyncS3Database.search` and
  `stream_read` logged and left out any record they could not fetch, decode or
  filter, and `AsyncS3Database.read`, `exists` and `delete` answered `None` or
  `False` for any error. All of them now raise it. A missing object is still
  `None` or `False`, and on both twins an object deleted between the listing
  and the fetch is absent from the result; the async twin raised `NoSuchKey`
  for one.
- **S3 `search` and `stream_read` fetch concurrently on both twins**, up to
  `max_pool_connections` objects at once, and return records in key order
  unless the query sorts. `max_pool_connections` (alias `max_workers`) is now
  accepted by `AsyncS3Database` too, where it also sizes the client's
  connection pool. A value below 1 is refused.
- **Every aware timestamp the data package writes reads
  `dataknobs_common.clock`**, so `use_clock` fixes it in a test: the S3
  backends' `created_at` / `updated_at`, the in-process vector stores'
  (`memory`, `faiss`, `chroma`) `_created_at` / `_updated_at`, the vector
  tracker, sync and migration status, and the per-user state store's
  `_written_at` and retention clock when no `now` component is injected. An
  injected `now` still wins. No value changes. Server-side timestamps
  (pgvector, Postgres) are the server's own and are not reached, nor are
  migration progress's epoch-float `timestamp`s from `time.time()`.

- **BREAKING: the backend, vector-store and user-state configs are no longer
  hashable**, as no `StructuredConfig` now is (see `dataknobs-common`).
  `isinstance(cfg, Hashable)` answered True for them while `hash()` raised for
  any holding a `DatabaseSchema` or a container. Now the check answers False.
  These hashed before and can no longer be dict keys or set members: every
  backend config built without a `schema` or a column `scope`, and
  `StreamConfig`, `VectorStoreTimestampConfig` and a `UserStateStoreConfig`
  with no sections. Key by `fingerprint()` instead. A config can no longer be a dataclass field default either, since dataclasses refuses an unhashable default: write `field(default_factory=...)`. Equality is
  unchanged.

- **SQLite and DuckDB resolve `auto_create_table` from the layout**, as
  Postgres does: left out or `null`, it is on under the JSON layout and off
  under `layout: native`. DuckDB's `read_only` resolves the same way, off and
  on. Under the JSON layout nothing changes.
- **Postgres reads go through the query builder.** `read`, `exists`, `count`
  and `stream_read` run the builder's statements on both twins. `count` with a
  query is one `COUNT(*)` statement rather than a search whose rows are
  counted. `stream_read` now honours the query's sort and limit, runs inside a
  read-only transaction, and on the sync twin streams through a server-side
  cursor rather than `LIMIT`/`OFFSET` pages with no order, which could skip or
  repeat a row at a page boundary. Each sync stream reads on a connection of
  its own, so a `read` or a second stream between its records leaves it be,
  and no sync read runs on the connection `db.get_conn()` hands a caller. The
  sync twin's `search`, `read`, `exists`, `count` and `stream_read` return
  rows as the driver reads them, not through a DataFrame, which turned a
  `NULL` integer into a float `NaN`.
- **A surface-form lookup answers only ids the entity store holds** when the
  forms are a store of their own (`forms_database=`), so a form left behind
  for a row the entity store cannot read is not a match.
- **`add_field_schema` and `with_schema` go through `set_schema`** on
  `AsyncDatabase` and `SyncDatabase`, so a backend whose state derives from
  the schema overrides `set_schema` alone. `add_field_schema` sets a widened
  copy rather than adding to the schema object in place, so a `set_schema`
  that refuses it leaves the schema as it was; code holding the old schema
  object no longer sees the added field on it.
- **`vector_enabled` is read as a boolean on every backend.** The string
  `"false"`, which YAML and environment substitution produce, was stored as
  given and is truthy, so a backend told `vector_enabled: "false"` enabled
  vector support. It is coerced as the other flags on these configs are, on
  `VectorBackendConfig`; a subclass's `__post_init__` calls the base's.

- **A field's `enum` must allow something its filter can take.** The schema
  reader, and `DatabaseSource` for a schema built in Python, refuse an `enum`
  that is empty, names a value twice, or holds a member the field's filter
  type does not take, as they already refused one that is not a list.
  `DatabaseSource` publishes an `enum` under the field's JSON type
  (`FILTER_JSON_TYPES` in `dataknobs_data.schema`), so a `string`, `text` or
  `datetime` field takes strings, an `integer` field integers, a `float`
  field finite numbers, and a `boolean` field booleans; a boolean is not a
  number here. A `json`, `binary` or vector field takes no `enum`. An empty
  enumeration allows no value, and reached an extraction model's filter
  schema as a field it could match with nothing. **Migration:** drop an empty
  `enum` (to allow any value) or one on a `json`, `binary` or vector field,
  write each member as a value of the field's type (`1`, not `"1"`, on an
  `integer` field), and remove the repeats.

- **`SQLQueryBuilder`'s batch builders return a list of statements.**
  `build_batch_create_queries`, `build_batch_upsert_queries` and
  `build_batch_update_queries` take a `max_parameters` ceiling and return
  `(sql, params)` pairs to run in one transaction. `build_batch_delete_query`
  still returns one statement, and `build_existing_ids_query` is new, as is
  `build_batch_update_rows`: one update by id and a parameter list per record,
  for `executemany`, which the SQLite backends use because the join needs
  SQLite 3.33. A membership list is bound as one parameter on PostgreSQL and
  SQLite, so a clause built by the builder carries one parameter for it rather
  than one per member.

- **A boolean never equals or orders against a number in a filter.**
  `Filter.matches`, which memory, file and S3 search with, followed Python,
  where `True == 1`: `Filter("n", Operator.EQ, 1)` matched `true`,
  `Filter("n", Operator.LT, 5)` matched `false`, and `IN [1]` matched `true`.
  SQLite, which stores a JSON `true` as `1`, agreed. JSON keeps the two apart,
  as PostgreSQL, DuckDB and Elasticsearch store them, and so do the memory,
  file, S3, SQLite, DuckDB and PostgreSQL backends now: a comparison between a
  boolean and a number is false, and its negation (`NEQ`, `NOT_IN`,
  `NOT_BETWEEN`) true. A number is any real number type --- `Decimal` and
  numpy's numbers included --- and a numpy boolean is a boolean.

  **Migration:** a filter that relied on `1`/`0` selecting `true`/`false`, or
  the reverse, names the boolean instead.

- **A `BETWEEN` or `NOT_BETWEEN` value that is not two bounds is refused
  with `ValueError` when the `Filter` is built.** One value, three, a string,
  a set or a mapping named no range, and each backend answered it its own
  way: memory, file and S3 matched nothing for `BETWEEN` and every present
  value for `NOT_BETWEEN`; SQLite, DuckDB and PostgreSQL raised a driver
  error or took a two-character string's characters as the bounds, and the
  sync PostgreSQL backend answered a list of three without complaint;
  Elasticsearch raised `ValueError` when the query was translated. The refusal is the one `IN` and `NOT_IN` already make for a
  value that is not a list of candidates.

  **Migration:** pass `[lower, upper]` or `(lower, upper)`. A caller that
  relied on a malformed range matching nothing builds no filter instead, and a
  stored filter with one --- through `from_dict` --- now fails when it is
  loaded. Unpickling does not run the check, so a `Filter` pickled with a
  malformed range fails when it is matched or rendered instead.

- **A `Filter` holds its own copy of a list or set value.** Appending to the
  list a filter was built from used to change what it matched in memory
  while its hash stayed the same, and a backend rendered the list as it stood
  at query time. The copy is taken when the filter is built; a tuple or
  frozenset needs none, and any other collection (`dict.keys()`) is held as
  handed and must not change while the filter is in use.

- **Two strings compare as text on every backend, whatever either names.**
  `Filter.matches` --- memory, file and S3 --- read two strings that both
  looked like times as those times, while SQLite, DuckDB and PostgreSQL
  compared the text, and the in-memory sort did too. So in memory
  `"2024-01-01 10:00:00"` was after `"2024-01-01T09:00:00"` under `GT` and
  before it in an ascending sort, `"2024-01-01"` was `>=` and `<=`
  `"2024-01-01T00:00:00"` without equalling it, and one string that looks like
  a date against one that does not (`"B"`) matched neither `<` nor `>`. The
  bound's kind decides: a string bound compares text, by code point, and a
  `date` or `datetime` bound reads a stored string as the time it names.

  **Migration:** only data mixing forms answers differently --- a date alone
  against a date and time, a space against a `T`, different offsets --- and
  only in memory, file and S3. Strings one writer produced in one zone
  (`isoformat()` on both sides) order the same as text and as times. To compare as times, pass
  the bound as a `datetime`.

- **`EQ`, `NEQ`, `IN` and `NOT_IN` read a string against a `date` or
  `datetime` bound as the time it names, as the ordering operators already
  did.** `Filter("t", Operator.EQ, datetime(2024, 1, 1))` did not match the
  string `"2024-01-01T00:00:00"`, which is how every persistent backend holds
  a timestamp, although `GTE` and `LTE` against the same bound both matched
  it. A plain `date` also equals its own midnight now, as it already ordered.

  A string names a time when it is ISO 8601 in extended form, each field in
  range and naming a real day: `2024-01-02`, `2024-01-02T10:30`,
  `2024-01-02 10:30:05.25`, optionally with `Z` or `+01:00`
  (`dataknobs_data.query.read_timestamp`). This is now the one reading
  wherever a string meets a time, and the SQL backends render the same one. The other forms Python's
  `datetime.fromisoformat` reads --- `20240102`, `2024-W01-2`, an hour alone,
  a comma fraction --- are strings, since no backend's query language reads
  them as times.

- **`count(query)` counts the whole match on every backend: it ignores the
  query's `limit`, `offset` and sort.** One `Query` can now page a `search()`
  and total it with `count()`. sqlite, DuckDB and Elasticsearch already
  counted this way. The memory, file, S3 and PostgreSQL backends inherited a
  `count` that was `len(search(query))`, so a paged query counted its page.

  **Migration:** for the number of records on one page, use
  `len(search(query))`.

- **An ontology document's declared embedding model is compared without the
  embedder's `#variant`.** `LLMProviderEmbedder.model_id` now carries one when
  something besides the model decides the vectors
  (`ollama:nomic-embed-text:latest#api-embed`). It changes the stored vector's
  staleness key, which is its purpose, but not the weights a calibrated
  `threshold:` belongs to, so the registry reads past it on both sides: a
  document naming `nomic-embed-text`, or the published identity verbatim
  with an earlier variant, still agrees, and one naming
  `nomic-embed-text:v1.5` still does not. The comparison of stored rows is unchanged and exact, so a
  row written without the variant reads as another model's.

- **A failed `SemanticIndex.build()` words its error differently, and its
  `context` has more keys.** The message names the ids that did not reach the
  store, says the source was not read past them, and names a rebuild as the
  remedy. The `context` dict gains `unstored`,
  `first_unstored` and `last_unstored` beside `written`, so a caller comparing
  the whole dict against `{"written": n}` needs to compare `context["written"]`
  instead.

- **An ontology `index:` block with `aliases: true` is refused.** It indexed
  each surface form as a row of its own under the entity's id, and every vector
  store the block can open keeps one row per id, so the index held one row per
  entity carrying whichever form came last, and the text `fields:` composed was
  lost. The refusal is a `ValidationError` raised at load, before the store is
  opened, whatever `fields:` says. `aliases: false` still loads and does
  nothing.

  **Migration:** to index aliases, remove `aliases: true` and list `aliases` in
  `fields:`, for example `fields: [name, description, aliases]`. Each entity is
  then one row whose text is followed by the forms its other fields do not
  already contain (`Bolt -- a fastener -- Also called: Hex bolt`). Its source
  field reads `name,description,aliases`. **Then rebuild the index**: a
  persistent store (Chroma, pgvector, FAISS on disk) keeps its collapsed rows
  until `build()` writes each entity's folded row over them, and nothing
  reports the difference, because the staleness check compares the embedder's
  model name alone. A caller who needs one item per form can still build
  `AliasSource` in Python; its forms still collide in a store keyed on id.

- **The `postgres` extra no longer installs `sqlalchemy`.** Nothing in this
  package imports it. **Migration:** code that imports `sqlalchemy` and relied
  on this extra to install it must declare that dependency itself.

  A deployment that wants the source-built `psycopg2` driver, as psycopg
  recommends for production, still installs it itself, next to the binary that
  `dataknobs-utils` requires. That was true before this change too.

- **An `IN` or `NOT_IN` filter's value must be a collection of candidates, and
  anything else is refused when the `Filter` is built.** A list, tuple, set,
  `dict.keys()` or any other collection that is neither a string nor a mapping
  is accepted, as before. A string used to mean substring match in memory
  (`"bl" in "blue"`) and a match on any single character in SQL
  (`IN ('b', 'l', 'u', 'e')`), so the same filter selected different records on
  different backends. A mapping was its keys in memory and in SQL, and a terms
  lookup against another index in Elasticsearch. A missing value raised a bare
  `TypeError` on first use. All three now raise `ValueError` at construction,
  naming the field, the operator and the type given, whether the filter is
  built directly, through `Query.filter`, or from `Filter.from_dict` /
  `Query.from_dict`. A `Filter` holding any accepted collection hashes, including
  `dict.keys()`, which used to raise `TypeError: unhashable type`.

  **Migration.** Wrap a single value in a list (`["blue"]`), or use `EQ`. Pass
  a mapping's keys (`list(d)` or `d.keys()`) rather than the mapping.

- **A schema declaration is read, or it is refused by name.** A `schema:` in a
  database config, `DatabaseSchema.from_dict`, and an ontology binding's
  `schema:` rows are now read by one function,
  `dataknobs_data.schema.read_field_declarations`, so the one declaration is
  read one way wherever it is written. `fields:` takes either spelling:

  ```yaml
  schema:
    fields:                       # a mapping ...
      sku: string
      price: {type: float, required: true}
  ---
  schema:
    fields:                       # ... or a list of rows
      - {name: sku, type: string}
      - {name: price, type: float, required: true}
  ---
  schema:                         # or the bare list, as an ontology writes it
    - {name: sku, type: string}
  ```

  A field takes `name`, `type` (default `string`, and a type name in any
  case: `String` is `string`), `required` (a boolean), `default`, `metadata`,
  `enum` (a list of the values the field allows, which `DatabaseSource`
  publishes in its filter schema; checked whether it is written `enum:` or
  `metadata.enum`), and the vector shorthands `dimensions` and
  `source_field`. `enum`, `dimensions` and `source_field` fold into `metadata`
  (an explicit `metadata` entry wins). A key given as `null` reads as that key left out, so `type:` with no
  value is `string`, and `fields: null` is no fields. An ontology row takes
  `name` and `type` only: those are what the registry reads, so a row's other
  keys are refused rather than loaded and ignored. `DatabaseSchema.create()`
  reads a `(FieldType, options)` tuple's options through the same reader.
  `DatabaseSchema.from_dict` and `extract_schema_from_config` -- the reader
  of a config's whole `schema:` value, and so the one to call for one -- take
  `origin=`, `context=` and `keys=`, as `read_field_declarations` does: a
  caller that knows where a declaration came from
  (`origin="source 'courses'"`) has every refusal say so, and a door whose
  consumer reads less of a field narrows the keys it takes.

  `DatabaseSource` publishes the keys a field declaration takes for it as
  `dataknobs_data.sources.database.SOURCE_FIELD_KEYS` (`name`, `type`,
  `metadata`, `enum`: what `get_schema()` reads). Its constructor refuses, with
  `ValidationError` naming the source and the field, a `metadata["description"]`
  that is not a string or a `metadata["enum"]` that is not a list or tuple.
  Both are copied into the filter schema, where a string `enum` became one
  allowed value per letter. That applies to a schema built by hand as well as
  to one read from configuration.

  **Migration.** Seven declarations used to load as *no schema*, or to fail
  with an exception that named nothing. Each is now either read, or refused
  with a `dataknobs_common.exceptions.ValidationError` naming what to write
  instead:

  | Declaration | Used to | Write instead |
  |---|---|---|
  | columns at the top level, `schema: {sku: string}` | load with no fields | `schema: {fields: {sku: string}}` |
  | a scalar, `schema: text` | load with no fields | a mapping or a list of rows |
  | a field that is not a type or a mapping, `{fields: {sku: 5}}` | drop the field | `sku: string` |
  | a field mapping with no `type` | raise `KeyError` | nothing: it is now a `string` field |
  | `fields:` as a list | raise `AttributeError` | nothing: it is now read |
  | a bare list of rows, `schema: [{name: sku}]` | load with no fields | nothing: it is now read |
  | an unknown type, `{fields: {sku: money}}` | raise `ValueError` | a `FieldType` value, listed in the message |
  | an ontology row with a key other than `name` and `type`, `{name: sku, description: ...}` | load, the key ignored | drop the key: the registry reads a row's name and type only |

  Four stricter checks are new as well: a repeated field name (the last one used
  to win), a key a field does not take (a misspelt `requird:` used to be
  ignored), an empty or non-string name -- a mapping key included, which used
  to be converted, so `{5: integer}` declared a field called `"5"` -- and a
  `required:` that is not a boolean (`required: "no"` is truthy).

  `DatabaseSchema.create()` now applies those checks to a tuple's options. An
  unknown option, a `type` among the options, or a `required` that is not a
  boolean is refused with `ValidationError` where it used to be ignored or
  read as truthy. An explicit `metadata={"dimensions": ...}` now wins over the
  `dimensions` shorthand, as it does in a configuration, where the shorthand
  used to win. The caller's `metadata` dict is no longer written into. A
  definition that is neither a `FieldType` nor a `(FieldType, options)` tuple
  still raises `ValueError`.

  An unknown type raising `ValidationError` rather than `ValueError` is the one
  change of exception type; `ValidationError` is not a `ValueError` subclass,
  so an `except ValueError` around building a database from configuration
  needs to catch it instead.

  **Postgres is unchanged.** Its `schema:` key is the SQL schema name, a
  string, and a mapping or list there is still refused by
  `PostgresDatabaseConfig`. Pass a structural schema to Postgres as
  `schema=DatabaseSchema(...)`, and write the SQL schema name as
  `schema_name:` in that case: the keyword is merged into the config under
  `schema`, so a `schema: <name>` beside it is replaced and the store opens in
  `public`.

- **Every consumer of `stream_read` closes the read it opened.** An async
  generator a consumer walks away from --- a `break`, a raise, an early
  return --- is left suspended at its `yield`, and its `finally` runs only
  when the interpreter finalizes it: a later turn of the loop, unordered
  against whatever the consumer does next. `AsyncPostgresDatabase.stream_read`
  yields from inside an acquired pool connection and an open transaction, and
  `AsyncElasticsearchDatabase.stream_read` from inside a scroll cleared in a
  `finally`, so on those two backends that gap is a connection the pool does
  not have back.

  The rule is one sentence --- **a frame closes the stream it opened, and a
  generator closes the stream it drives** --- and five places in this package
  did not. `AsyncDatabase.stream_transform` and `AsyncKeyedRecordStore.stream`
  are generators over a read, so closing them has to reach it.
  `ColumnHierarchy._edges` and `Migrator.migrate_async` open a read and give
  up on it: `contains()` is bounded at one edge, so it breaks on the ordinary
  path and on *success*, and a bound on the query does not finish the
  generator either --- it is suspended at the row it was asked for rather than
  past it; `async_run_stream_write` stops consuming on a failed batch, which
  is the ordinary way a migration ends badly, and the source read is the
  migration's rather than the target's. `RecordEntitySource.by_type` exhausts
  its read on every path it has a say in and is closed for the one it does not
  --- a row whose id will not read or will not `str`. All five drive the read
  under `aclosing_iter`.

  **The sync siblings are unaffected, and were measured rather than assumed.**
  CPython closes an abandoned *synchronous* generator when the last reference
  to it drops, which for `for record in db.stream_read(...)` is at the `break`:
  `SyncDatabase.stream_transform` and `SyncKeyedRecordStore.stream` each
  released at the abandon with no change. The asymmetry is the language's ---
  an async generator's close is a coroutine, so it cannot run at a refcount
  drop and is scheduled on the loop instead.

- **BREAKING: a vector store compares a write's width against its declared
  `dimensions`.** Nothing had ever compared that field to a vector.
  Measured on the memory backend: 768-wide vectors into a store declaring 32,
  and 32-wide into one declaring 768, both wrote fifteen rows, both resolved,
  and neither raised --- the searches even answered correctly, because both
  sides of the comparison used the same wrong-width vectors. So the
  declaration was not merely unchecked, it was *invisible*, and it became
  visible only on `pgvector`, which compares the **table's** declared column
  against the store's configuration at initialize: a different comparison in a
  different place, which is what made one configuration silent on the backend
  everyone develops against and fatal on the one they deploy to. The check is
  `VectorStoreBase._check_batch_width`, called as the opening statement of all
  four backends' `add_vectors` immediately after `_is_empty_batch`, and its
  verdict is the exported `validate_vector_dimensions`. An empty batch is
  still a no-op, a 1-D input is still one row, and a ragged or 0-d batch is
  still reported by the backend's own conversion, which can say which row is
  wrong.

  **A width nobody declared is not compared to anything.** `dimensions`
  defaults to `0`, and that value is the absence of a declaration rather than
  a declaration of zero --- the default since the backend was written, under
  the comment *"required for most stores"*, with the method that would have
  refused it (`_validate_dimensions`) called from nowhere in the repository
  for its whole life. A guard reading the sentinel as a claim refuses *every*
  write to such a store and reports `expected 0`, which names neither the
  config key nor the cause; that reached `MemoryVectorStore({})`, which
  carries its own smoke test, and the in-process store
  `RAGKnowledgeBaseConfig` documents its empty `vector_store:` section as
  falling back to.

  **A write that succeeded now raises**, which is the point and is also the
  migration. `ValueError: Vector dimension mismatch: expected <declared>,
  got <written>`, from `add_vectors` and from every door that ends there:
  `update_vectors`, `add_records`, `bulk_embed_and_store` and so
  `SemanticIndex.build`, and `DedupChecker`. The check is the opening
  statement, so nothing is written and nothing is coerced. Which side is
  wrong is not something the guard can know, which is why it prints both
  numbers: correct `dimensions` if the vectors are right, and look at
  whatever produces the vectors if `dimensions` is. Declaring no width opts
  out --- `0` is compared to nothing --- on every backend but `faiss` and
  `pgvector`, which need the number before the first write.

  **Expect one cause at config-layer scale.** Measured by landing this guard
  against the rest of this repository unchanged: **147** tests in
  `dataknobs-bots` went red, across 25 files, and every width message in the
  run read `expected 384, got 768`. One cause, not 147 --- a store declared
  384, an embedder was left on its own default, and nothing had compared the
  two because nothing compared either to a vector. **94 of the 147 cleared
  when the store's declared width was handed to the embedder** in the one
  function that already built both, with no test edited; the 53 that
  remained wire a store and an embedder up separately and state the width at
  the call site. A consumer meeting a wall of these is most likely looking
  at one number stated twice, and the repair is upstream of every site that
  reports it.

- **BREAKING: the width guard reaches Chroma's second write door, and a
  collection that disagrees with its config is refused at `initialize`.**
  `add_vectors` measures the batch the caller passed, so a path where the
  caller passes no vectors was outside it --- and there is one:
  `ChromaVectorStore.add_documents` hands text to an embedding function,
  which chooses the width. Measured on one store declaring 8 whose
  embedding function makes 384: `add_vectors` was refused and
  `add_documents` wrote two rows, leaving the store declaring a width its
  own collection did not hold. That asymmetry is worse than no
  check, because a caller who has watched one door refuse reasonably
  believes the declaration is enforced.

  Chroma offers no way to declare a width up front, and asking an embedding
  function its width means running it --- billable, for a hosted one. So the
  comparison happens against a row the collection already holds:
  `ChromaVectorStore._check_stored_width` runs at `initialize` and again
  after `add_documents`, raising and naming both widths. **This is the
  check `pgvector` already made** against its table's declared column, so
  it is parity rather than a new idea, and it is where a store that opened
  now fails to open: a chroma store whose collection disagrees with its
  config is refused at `initialize` rather than quietly serving rows of the
  other width. The message names both widths and the only three ways out,
  which is the migration --- correct `dimensions`, point the store at a
  collection written at that width, or declare no width. It is silent for a
  store that declared nothing, for an empty collection, and after one
  agreement --- chroma fixes a collection's width at its first write and
  enforces it across both doors, so an agreement established once cannot
  come untrue, and a disagreement `add_documents` creates is reported after
  that write rather than instead of it.

  The two opening guards are now one call, `VectorStoreBase._guard_batch`,
  replacing four copies of the same two calls under four copies of the same
  eight-line comment. Emptiness before width was a property each backend
  re-established by hand; it is now structural. Not hoisted into a concrete
  `add_vectors` on the base: that method is `@abstractmethod` and shipped,
  so giving it a body renames the abstract half, and an out-of-tree store
  implementing the published name then cannot be instantiated at all.

- **A chroma store that states no width no longer invents one.**
  `ChromaVectorStoreConfig` resolved the `0` sentinel to `384` --- chroma's
  default embedding function's width --- introduced *"matching the legacy
  backend"*. In the legacy backend the number was **inert**: `dimensions`
  appeared three times in that whole file, all three in the assignment
  itself, and nothing compared it to a vector. The new guard is what turned
  an inert default into a refusal, so keeping the value stopped preserving
  the legacy behaviour and inverted it: a caller who declared nothing and
  wrote their own 768-wide vectors was told `expected 384, got 768`, citing
  a number nobody typed, on the config that states the least. `0` now means
  undeclared here as on every other backend, and a store wanting 384
  compared against its writes says 384. Chroma needs no declaration of its
  own --- it pins the collection's width at the first write. The number a
  caller reads back moves with it: `ChromaVectorStoreConfig(...).dimensions`
  and `store.dimensions` answer `0` rather than `384` where nothing was
  declared. Nothing inside the store read it before and nothing compares it
  now, so that is the whole of the difference.

- **BREAKING: `VectorStoreBase._validate_dimensions` now runs.** It is
  called from `_setup`, so a width that is not a width is refused when the
  config is read rather than at the first write. Negative and above-65536
  are refused for every backend. `0` is refused only by a backend that
  cannot take the width from the vectors, which says so with the new
  `VectorStoreBase.REQUIRES_DECLARED_DIMENSIONS` class attribute: `faiss`,
  whose index is built at `initialize` and whose `IndexFlatL2(0)` constructs
  and then raises a bare messageless `AssertionError` on the first `add`, and
  `pgvector`, which writes `vector(0)` into a `CREATE TABLE` and has Postgres
  refuse the column type. Both were already failures; both now name the
  config key instead.

  Negative and above-65536 are where this refuses something that worked. On
  the memory backend a store declaring `-1`, and one declaring `70000`,
  each constructed, wrote three rows and searched them correctly, because
  nothing downstream read the number; each now raises a `ValueError` naming
  the value, at construction rather than at the first write. There is no
  reading under which either was a width, so the migration is to state the
  one that was meant.

- **A declared `index.embedder:` beside an injected embedder is now a claim
  the registry checks, not a refusal.** The block's `model:` is compared
  against the injected embedder's `model_id` and a disagreement is refused at
  load naming both sides --- `metric:`'s own shape, one key along. The refusal
  this replaces was added to *make the disagreement visible*, and a comparison
  serves that intent more completely: a refusal also left the document unable
  to state the model at all, which matters because a `kind: semantic` rung's
  `threshold:` is a raw distance in one particular model's geometry.
  Measured with the identical document either side, `threshold: 0.4` fires on
  2 of 31 rows under a fence embedder and 30 of 31 under `nomic-embed-text`.
  The matching rule allows two omissions and **either side may make either
  one**: the provider is a prefix and the tag is a suffix, and requiring any
  of the four would refuse a correctly configured deployment. A provider
  *both* sides state must agree. A block naming no `model:` is refused as an
  unreadable claim; an embedder publishing no `model_id` warns and loads,
  because the document is not what is wrong there.

  **The published side is read every way it could be parsed, not split.**
  `model_id` promises no format — `TextEmbedder.model_id` says so — and of
  the three implementations here only `LLMProviderEmbedder` spells
  `provider:model`; the knowledge-base adapter publishes `kb:<name>` and
  `DeterministicEmbedder` a bare word. So `nomic-embed-text:latest` is a
  tagged model under one reading and a provider and a model under another,
  and nothing in the string decides. The document agrees when *any* reading
  agrees. The cost of deciding, measured: a document naming the published
  identity **verbatim** was refused for every `model_id` carrying a colon —
  the published side was split and the document's side was not, so the two
  halves of an identical pair were compared against each other and the
  refusal said *"one of them is wrong about what this index holds"* of two
  identical strings. That was the repair its own message printed.

  *May omit* is not *is always ignored*: where **both** sides state a tag the
  tags are compared. Stripping the tag from both before comparing — which is
  how this first shipped — made `nomic-embed-text:v1.5` agree with
  `nomic-embed-text:latest`, and those are different weights. A version bump
  is the likeliest single change to invalidate a `threshold:` calibrated in
  one model's geometry, so it was the one disagreement the check could not
  see, and it is the one the check exists for.

  **The block reads `model:` and `provider:`, and refuses anything else** —
  `index:`'s own rule one level in. It bites harder here, because this block
  is a claim rather than a spec: the registry cannot build an embedder and
  does not try, so `dimensions: 256` or `api_base:` written here configures
  nothing whatsoever, and a block whose `model:` is visibly checked invites
  the reader to assume the keys beside it are too. The pair goes flat or
  under **one** named nesting, `embedding:`, which is how `dataknobs-llm`
  spells its own configuration; splitting it across both levels is refused,
  since only one level is read and the other half would be dropped in
  silence. That nesting is named rather than searched for: reading a `model:`
  out of whichever sub-block happened to carry one made
  `embedder: {retry: {model: ...}}` refuse a correctly configured deployment,
  naming as the document's declared model one the document never declared.

- **`SemanticIndex` compares the staleness key a search brings back, and
  publishes what it finds as `mismatched_model_ids`.** The embedder's
  `model_id` is written on every row and the parameter says what for ---
  *"which is what makes a stored vector's staleness judgeable by something
  that never saw this object"* --- and no read path compared it. Measured: a
  store built under one model and searched through another returned three
  ranked hits, raised nothing and logged nothing at warning or above.

  **The comparison runs on what the store answered with, before any
  `threshold`.** That ordering is the whole reach of the check rather than a
  detail: a threshold is applied to scores, and scores computed across two
  embedding spaces are the thing a mismatch corrupts, so an empty result list
  is the *likeliest* presentation --- filtering first would silence the check
  on its own headline case and hand a caller nothing but an empty list.

  **The fact is handed back as well as logged**, under the name its sibling
  already uses: `DedupResult.mismatched_model_ids` carries the same fact for
  the same stated reason, and one name for one fact is what lets a consumer
  who found the check on one reader find it on the other. The warning fires
  once per index --- a mismatch is a property of the store and the embedder,
  not of the query --- while the member accumulates every foreign name seen,
  because *which* models wrote the rows is what decides what to re-embed.

  Its limit is stated rather than hidden: the key is legible in the metadata
  *of a hit*, so nothing can be said about a query the **store** answered with
  nothing. Answering *what model wrote the rows in this store* without a query
  is a larger question --- a scan on some backends, and not well posed over a
  store several vocabularies share.

- **One rule for "is this the same model?", and one reader per shape it is
  stored in.** Publishing `MODEL_NAME_KEY` fixed the *key* being spelled at
  each of its sites. The rule for comparing what it holds was left at each
  site, and drifted the same way: measured against two copies of *absent is
  unknown, otherwise exact equality*, `DedupChecker` and `SemanticIndex`
  disagreed on two of five cases, both times on the dedup side and both times
  into a false alarm. A row recording an empty name was named as a foreign
  model --- an identity a caller cannot look up or re-embed against --- and an
  embedder publishing no `model_id` reported **every** row in the store stale
  rather than recognising it had one side of a comparison, which is the case
  the registry handles explicitly one module over.

  `is_foreign_model` is now that rule, and every site calls it: both store-row
  readers, both `VectorTextSynchronizer` lanes and
  `VectorSyncMixin._text_vector_is_stale`. Empty counts as unnamed on either
  side, since `""` is what an embedder publishing nothing writes --- so a
  sidecar or `VectorField` recording an empty `model_name` now reads as
  unknown where it used to read as disagreement.

  The shapes it is read out of stay three, because they are three: a stored
  row's flat metadata (`row_model_name`), a `{field}_metadata` sidecar's
  nested-or-flat one (`sidecar_model_name`, `sidecar_model_version`, moved
  here from `vector.sync`), and a `VectorField`'s attribute. `add_records`
  writes the flat key onto the row while the same field's own metadata carries
  the nested one *in a single call*, so the two spellings are not alternatives
  --- and a store row's metadata is the caller's namespace besides, with
  `search_similar_records` promoting every unreserved key to a field of the
  record it synthesises. A corpus of vehicles carries `model`; reading that as
  an embedding model would warn a correctly built index that its own rankings
  are meaningless.

  `MODEL_NAME_KEY` now reaches the package door, where its declared sibling
  `CONTENT_HASH_KEY` already was, and `MODEL_VERSION_KEY` joins it --- the
  version key was still a literal at every site, and the reader whose
  mis-spelling of it prompted publishing the name key in the first place was
  spelling *that* one.

  The ontology registry's `index.embedder:` comparison is deliberately not
  this rule, and both sides now say so. There a name a person typed is on one
  side, so the provider prefix and the version tag are things the document may
  omit; here both sides are `model_id` values from the same mechanism, where
  an omission is two embedders disagreeing and softening it would miss the
  version bump a calibrated `threshold:` cannot survive.


- **A vector store reports its metric's canonical member.** The spelling fix
  above settles a configured metric onto the family member, so `store.metric`,
  `get_stats()["metric"]` and `__repr__` answer `euclidean` where `l2` was
  configured and `dot_product` where `inner_product` was. Observable on a
  released surface, and listed here rather than only under Fixed for that
  reason: the two spellings were always one metric, but a consumer asserting on
  the string they configured will see the other one.

- **`Filter` is frozen, and hashes.** It describes a condition rather than
  accumulating one, and nothing here has ever assigned to a field of one after
  construction -- but it was a mutable dataclass with equality, so `__hash__`
  was `None` and a filter could not sit in a set, key a cache, or be a field of
  another frozen value. The last of those is how it surfaced: a
  `ColumnHierarchy` narrowed by one answered `isinstance(axis, Hashable)` with
  `True` and then raised on the call, which is the combination that is worse
  than never claiming the capability, because the check is how a caller is
  supposed to ask.

  `__hash__` is written out rather than generated, over a value projected onto
  a hashable shape -- lists and tuples to tuples, sets to frozensets, mappings
  to frozensets of items, recursively. The generated one would have raised for
  `IN`, `NOT_IN`, `BETWEEN` and `NOT_BETWEEN`, whose value *is* a list, which is
  the common case rather than a corner. Equality is still the generated one over
  the value as held, so equal filters hash equal; a list value and the
  equivalent tuple are unequal filters that collide, which the contract allows.

  The stored value is untouched: `to_dict()` answers in the shape `from_dict()`
  takes, and every backend reads the list it was given. **Assigning to a
  filter's field now raises `FrozenInstanceError`** -- build a new one, or
  `dataclasses.replace()` it.

  **`SortSpec` is frozen too**, for the same reason and with none of the
  difficulty: it is the other spec a `Query` holds, it describes a sort rather
  than accumulating one, and both its fields are hashable on their own, so the
  generated hash is correct without a projection. The two are done together
  because they break in the same way, and one release that freezes both costs a
  consumer one migration rather than two. `Query` itself stays mutable: it is a
  builder, its fluent members assign, and `__hash__` being `None` is the honest
  answer for it.

- **A `taxonomy.rebuilt` payload is a delta over the axis's own nodes,
  whatever backs them.** The three sets used to be computed from the
  *declared* assertions on either side of a rebuild, which is empty for every
  vocabulary a registry binds -- so the payload reported `gone`, `arrived` and
  `renamed` all empty however much the axis had changed, and "an empty payload
  means a genuine no-op" was false in the common case. Each axis's population
  is now read once when the vocabulary is built and compared against the next
  build's, which is the only comparison a live axis can answer: re-reading the
  outgoing axis at the rebuild asks the same rows the same question twice.

  The read is one query per column axis per load, held as a set of ids until
  the next load replaces it, and happens only where the registry holds an event
  bus -- the population is a delta's input, and there is nobody to tell
  otherwise.

  Where a population is **not known** the payload carries
  `axis_unenumerable: true` and none of the three sets -- the shape an unload
  payload already takes when it cannot carry the departing ids, and a
  subscriber reading `payload["gone"]` gets a `KeyError` rather than an empty
  list. The case that reaches it is a registry that acquired its bus *between*
  two loads: any document may declare an `event_bus:` block, so any load may be
  the one that brings it, and the load before it recorded nothing. Read as an
  empty population instead, the next rebuild reported every node on the axis as
  `arrived` with nothing having changed.

- **`RecordEntitySource.entity_filters` is published**, and a `kind: column`
  axis over the same binding is narrowed by it. Over a shared store --
  `memory`, `file`, `s3`, `elasticsearch`, where the handle *is* the store --
  the entity reads exclude surface-form rows with an explicit filter, and the
  axis excluded them only by relying on a property of the data: that a form row
  carries no parent column. Nothing declares that, and a denormalised side
  table generated by a join carries whatever it was joined from -- so the axis
  read edges out of rows the entity source refuses to project, and `parents()`
  disagreed with `entity()` about one id. The discriminator is a property of
  the binding, so both readers take it from the same place.
  `ColumnHierarchy` takes it as a fifth constructor argument, `narrowing=`.

- **`ColumnHierarchy.contains` bounds its reads at one edge.** Both reads
  materialised every matching row before testing it for truth, so the second --
  *the rows whose parent column is this node* -- was the node's whole fan-out:
  a root with two hundred thousand children streamed two hundred thousand rows
  to answer `True`. `AsyncHierarchyView.exists` asks this and `Taxonomy.walk`
  checks its anchor with it, so `at(root)` paid the fan-out before the walk
  began.

- **A `kind: column` row refuses any key nothing reading it reads.** `kind:`
  was refused and every other key on the same row was dropped in silence: a
  misspelt `parent_col:` was caught only by the coincidence that the canonical
  spelling was then absent and required. `child:` carries its own message,
  since the child column is the source's projection `id:` and an author who
  writes `child:` has read that and disagreed.

- **BREAKING: a backend implements `_vector_search`, not `vector_search`.**
  `vector_search` is now a concrete method on `SyncVectorOperationsMixin` and
  `AsyncVectorOperationsMixin`, over a new abstract `_vector_search` hook that
  carries the raw k-nearest-neighbour search and nothing else. An out-of-tree
  backend migrates by renaming its method to `_vector_search`, making
  everything after `query_vector` keyword-only, and deleting `include_source`,
  `score_threshold` and any `**kwargs` from the signature — the mixin owns
  those now.

- **BREAKING: everything after `query_vector` is keyword-only, on every
  backend.** The mixin has declared it so since the twelve implementations were
  found to disagree about positional order — most spelled it `(..., k, filter,
  metric)` where the declaration says `(..., k, metric, filter)`, so a fourth
  positional argument meant the metric on some backends and the filter on
  others. That declaration was not enforced, because each backend redeclared
  the signature. Now there is one signature, and it refuses the form that was
  never portable: `db.vector_search(q, "embedding", 5)` becomes a `TypeError`,
  and `db.vector_search(q, vector_field="embedding", k=5)` is what it always
  should have been.

- **BREAKING: `vector_search` no longer swallows an unrecognised keyword.**
  Eight of the twelve backends declared `**kwargs: Any` and forwarded it to a
  helper that reads it nowhere, so a misspelled or unsupported keyword bound at
  the signature and vanished. It is now a `TypeError`, which is what the two
  Postgres backends always did.

- **BREAKING: `create_vector_index` no longer takes `**kwargs`.** It was
  declared for "backend-specific index parameters" on both mixins and both
  Elasticsearch backends and read in none of the four. A backend-specific
  parameter is a named parameter on that backend, as
  `AsyncPostgresDatabase`'s `lists` already is.

- **`metric` is settled once, above all twelve backends.** Eight of them
  defaulted it to `None` and resolved that against the database's configured
  `vector_metric`; the four with native vector support — both Postgres and
  both Elasticsearch backends — defaulted it to cosine and never consulted the
  configuration at all. So a database built with `vector_metric="euclidean"`
  searched under euclidean on memory, file, SQLite and S3, and under cosine on
  the four backends that could actually have used it. `vector_search` now
  accepts a `DistanceMetric`, its string value, any alias
  `DistanceMetric.get_aliases()` publishes, or `None` — and `None`, which is
  the new default, means the metric the database was configured with.

- **`SyncElasticsearchDatabase` has the vector surface its async twin has.**
  It inherited neither vector mixin and defined `vector_search` and
  `create_vector_index` from nowhere, so the other eight members of that
  surface were absent: `bulk_embed_and_store`, `update_vector`,
  `delete_from_index`, `drop_vector_index`, `get_vector_index_stats` and
  `hybrid_search` raised `AttributeError` there and answered on
  `AsyncElasticsearchDatabase`, along with the two private helpers
  `hybrid_search` calls. It now mixes in `SyncVectorOperationsMixin` and
  `BulkEmbedMixin`; all eight arrive with the one `vector_search` that
  occasioned the change.

- **`DistanceMetric` owns its own vocabulary.** Two new members: `canonical()`
  returns the member standing for a metric's family, so `INNER_PRODUCT`
  canonicalises to `DOT_PRODUCT` and `L2` to `EUCLIDEAN` — a fact that was
  written in a trailing comment on each member and nowhere a program could
  read; and `resolve()` settles a member, a member value or any published
  alias into a member, case-insensitively, and raises `ValueError` naming the
  accepted vocabulary for anything else. Every metric lookup in the package
  now goes through them.

- **`get_vector_operator` takes a metric and raises on one it does not know.**
  It took a `str` and returned the cosine operator for anything unrecognised.
  It now accepts a `DistanceMetric` or any name `resolve()` accepts, and
  raises `ValueError` otherwise. Two new siblings keep the pgvector
  vocabularies in one place: `get_vector_opclass` (the index operator class,
  previously an inline table in `build_vector_index_sql` and another in
  `PgVectorStore`) and `distance_to_score` (the distance-to-similarity
  conversion, previously four inline copies). `build_vector_index_sql` and
  `drop_vector_index` canonicalise the metric before naming an index, so the
  two spellings of one metric no longer produce two index names.

- **BREAKING: `build_vector_column_expression` is replaced by
  `build_vector_value_expression(field, dimensions=None)`.** The old function
  took a `for_index` flag whose two branches returned the same string, and
  produced an expression neither Postgres search used. The new one produces
  the expression both searches and index creation use, which is what makes an
  index reachable for a query.

- **BREAKING: `AsyncPostgresDatabase` no longer maintains a `vector_<field>`
  column.** `_ensure_vector_column`, `_collect_vector_inserts` and
  `_build_vector_params` are gone, and `create`/`update`/`upsert` no longer
  issue `ALTER TABLE` on the write path. Vectors live in the JSON `data`
  column, where every write path on both twins has always put them. An
  existing table keeps its `vector_<field>` column; nothing reads or writes it
  any more, and it can be dropped.

- **`SyncPostgresDatabase` implements the three index methods.** It inherited
  the mixin's defaults for `create_vector_index`, `drop_vector_index` and
  `get_vector_index_stats`, which return `True`, `True` and an empty report —
  so it said it had built an index and built nothing. All three now do the
  work its async twin does.

- **BREAKING: `python_vector_search_sync` / `python_vector_search_async` take
  keyword arguments after `query_vector`, and no `**kwargs`.** Both declared a
  `**kwargs` neither body read — the same silent bind removed from the twelve
  backend signatures, one frame down. They also resolve `metric` through
  `resolve_metric` rather than re-implementing it, so they accept everything
  the rest of the package accepts.

- **BREAKING: `hybrid_search`, `create_vector_index` and `drop_vector_index`
  default `metric` to `None` too.** `vector_search` was the only method on
  this surface that deferred to the database's configuration; its neighbours
  kept the hardcoded `DistanceMetric.COSINE` that this release removes
  everywhere else. So a database built with `vector_metric="euclidean"`
  searched under euclidean, built a **cosine** index by default, and ran its
  hybrid search's vector arm under cosine — and an index under a metric the
  searches do not use is one the planner declines. A caller who passed the
  metric explicitly is unaffected; one who relied on the cosine default now
  gets the database's metric, which for `drop_vector_index` means it drops
  the index `create_vector_index` would have built.

- **BREAKING: `resolve_metric` returns the canonical member.** `"l2"` used to
  arrive at a backend as `DistanceMetric.L2` and now arrives as `EUCLIDEAN`;
  `"inner_product"` arrives as `DOT_PRODUCT`. A table keyed on the member had
  to restate the aliasing, which is the divergence `canonical()` exists to
  end, and two tables were still restating it — see *Fixed*. Visible in
  `VectorSearchResult.metadata["metric"]`, which now reports the family rather
  than the spelling the caller used.

- **BREAKING: `get_similarity_for_metric` refuses a metric Elasticsearch
  cannot serve.** It ended in `mapping.get(metric, "cosine")`, so
  `DistanceMetric.L1` — which Elasticsearch has no `dense_vector` similarity
  for — produced a cosine mapping and reported success. It now raises
  `ValueError` naming what Elasticsearch does offer. `l1` remains a valid
  `vector_metric` for every other backend — and on Postgres it needs pgvector
  0.7.0+, which is where `<+>` and `vector_l1_ops` arrived. An L1 request used
  to be answered in cosine distances on any server; it now errors on an older
  one. Which backend serves which metric is tabulated in the API reference.

- **BREAKING: `get_index_check_sql` matches the index names this class
  builds.** It matched `indexname LIKE '%<field>%'`, which also matches
  `idx_<table>_"vector_<field>"_cosine` — the index the removed
  `_ensure_vector_column` built over the `vector_<field>` column. On a table
  written by an earlier release, `get_vector_index_stats` therefore reported
  `indexed: True` for a field whose searches now run a sequential scan. It
  also claimed `embedding_v2`'s index when asked about `embedding`. The
  parameter is now the list of names `get_vector_index_name` produces, one per
  metric family. That orphaned index can be dropped by hand; nothing reads it.

- **`get_vector_index_stats` reports a failed lookup.** Its body is wrapped in
  `except Exception`, so a query that failed returned the same
  `{"indexed": False, "vector_count": 0}` as a field with no index and no
  vectors. A failure now also sets `error`.

- **Elasticsearch's `metric` does not choose its ranking, and both twins now
  say so.** Elasticsearch ranks k-NN by the `similarity` in the field's
  *mapping*, fixed at index creation, and `build_knn_query` carries no metric
  at all — so the resolved metric is recorded on each hit and changes nothing
  about the order. On a field whose mapping was built under another metric,
  that record is what the caller asked for rather than what ran. Honouring a
  per-query metric needs either a `script_score` query, which gives up the
  approximate-nearest-neighbour index, or a mapping round trip; the falsehood
  worth removing now is the silent one.

- **`score_threshold` is compared against the backend's own scale.** The ten
  Python-path and Postgres backends report a raw similarity; Elasticsearch
  reports its `_score`, which for a `cosine` mapping is `(1 + cos) / 2`. One
  threshold constant therefore does not cut at the same place everywhere.
  `distance_to_score` used to claim its scores were comparable "across
  backends"; that was one backend too many, and both it and `vector_search`
  now say which.


- **`BatchOperations` reaches an async database through one loop per operation,
  and takes a `bridge=` for a database that needs one loop for its life.** It
  drove the async half with `asyncio.run` at six sites, so every public method
  — `bulk_insert_dataframe`, `query_as_dataframe`, `update_from_dataframe`,
  and `aggregate`, `transform_and_save`, `export_to_csv` and
  `export_to_parquet` behind them — raised `RuntimeError: asyncio.run() cannot
  be called from a running event loop` for a caller already on a loop. They no
  longer do. Each public call now holds one `SyncLoopBridge` for its duration,
  so a chunked insert runs every chunk and every row of its per-record
  fallback on the same loop, and `transform_and_save` runs its read and its
  write-back on one. The bridge ends with the call: there is no `close()` to
  add to your code, and a `SyncDatabase` still allocates no thread at all.

  A backend that binds loop state to its connection needs more than that, and
  gets it from the new keyword-only `bridge=`. `AsyncPostgresDatabase`
  acquires its `asyncpg` pool in `connect()`, and the pool belongs to the loop
  that acquired it — so against a pooled backend this class never worked, in
  either direction: the *first* operation after `connect()` raised
  `InterfaceError: cannot perform operation: another operation is in
  progress`, from synchronous code with no running loop anywhere. Connect on
  a bridge you own and pass it in, and every operation lands on that loop:

  ```python
  with SyncLoopBridge() as bridge:
      bridge.run(database.connect())
      BatchOperations(database, bridge=bridge).bulk_insert_dataframe(df)
  ```

  A bridge passed this way belongs to the caller; nothing here closes it. The
  new `timeout=` bounds the **operation** — one public call, however many
  database round trips it makes — which is the only upper bound a blocked
  synchronous caller has; a round trip that finds the deadline already past
  raises `TimeoutError` without reaching the database at all. Signatures are
  otherwise unchanged, and `converter` remains the second positional
  parameter. The `TimeoutError` it raises is now `OperationTimeoutError`
  (`dataknobs-common`), a subclass, so `except TimeoutError` is unaffected and
  a caller that wants to tell the operation's deadline apart from a timeout the
  database itself raised now can.

  **The deadline reaches the caller under every `error_handling` mode.** The
  per-row handlers in `bulk_insert_dataframe` and `update_from_dataframe`
  exist to absorb one row's failure and keep going; past the deadline every
  remaining row is refused pre-flight, so on `"log"` and `"skip"` they absorbed
  one refusal per row and returned `{"inserted": 0, "failed": n}` — a timed-out
  operation reported as a dataframe of unwritable rows. `OperationTimeoutError`
  now passes through all five of them. The wall-clock bound held either way;
  what was lost was the report.

  `timeout=` bounds the **work**, not the call: when an operation opens its own
  loop, closing it afterwards waits up to five seconds for a cancelled round
  trip to unwind rather than destroying its cleanup mid-flight, so the worst
  case is `timeout` plus that. A `bridge=` you supply is not closed and adds
  nothing.

- **`SyncTextEmbedder` takes `bridge=` and answers `aclose()`, and builds its
  loop thread on first use.** It is now a `SyncBridgeAdapter` from
  `dataknobs-common`. Hand several embedders — or an embedder and any other
  adapter on that base — the same bridge and they share one thread; a bridge
  passed in belongs to the caller, so `close()` leaves it running. `aclose()`
  and `async with` are the teardown forms for a holder that is itself on a
  loop; since this class does not close the embedder it was handed, what they
  change is only which thread waits for the bridge to stop. Constructing one
  no longer allocates a thread, so reading `model_id` or `dimensions` off one
  is free; the thread is allocated on the first `embed`. `embed`, `embed_one`,
  their signatures, and the fact that it does not close the embedder handed to
  it are all unchanged.

- **`TopicNode`'s five walk methods now share one implementation.** `flatten`,
  `leaves`, `children_at_depth`, `descendants_to_depth` and
  `descendant_chunk_ids` are each a single call into the generic hierarchy
  walks in `dataknobs-common`, over a new adapter. Their signatures, their
  parameter names and the orders they return are unchanged: each still emits
  pre-order by discovery, and the order a retrieval reads when
  `max_expanded_results` truncates its region is the same order it was.

  Two behaviours do change, and both are on trees that were never well formed:

  - A `children` list that forms a **cycle** is now walked to its end. It
    previously raised `RecursionError` from `flatten()`, `leaves()` and
    `descendant_chunk_ids()`; the two bounded walks terminated instead and
    answered on the repeat, `children_at_depth(n)` returning whichever of a
    two-node cycle the parity of `n` selected and `descendants_to_depth(n)`
    the same nodes once per level, until the depth bound ran out. Both bounded
    walks now stop at the projection's edge and return what is below it.
  - A subtree hung under **two parents** is now walked once rather than once
    per route, at the **shortest** route that reaches it. A caller reading
    `flatten()` or `descendant_chunk_ids()` directly saw the repeat and no
    longer does; `expand_region` already deduplicated chunks by id, so a
    region built from such a tree is unaffected.

    Shortest matters because every depth bound is a bound on the route the
    walk recorded. `children_at_depth`, `descendants_to_depth` and
    `expand_region`'s `max_expansion_depth` therefore measure distance from
    the anchor, as their docstrings say, rather than the length of whichever
    route happened to be found first.


- **`Record`, `Field` and `FieldType` are now defined in `dataknobs-common`**
  and re-exported here. `from dataknobs_data import Record`,
  `from dataknobs_data.records import Record` and
  `from dataknobs_data.fields import Field, FieldType` all keep resolving, to
  the same objects `dataknobs_common` exports. Nothing downstream changes.

  `VectorField` is unaffected and stays here — it needs `numpy` at runtime,
  which `dataknobs-common` does not declare. It reaches `Field.from_dict` by
  registering itself in `field_type_backends` for `VECTOR` and
  `SPARSE_VECTOR`, which is also how a consumer's own `Field` subclass is
  reached; `Field.from_dict` no longer names any subclass.

### Removed

- **`pytest-mock` from the `dev` extra.** No test uses it, and ruff bans
  `unittest.mock` in the repository's tests; a consumer who used it through
  `dataknobs-data[dev]` installs it directly.

### Deprecated

- **`backends.sql_base.resolve_json_column_and_path`** warns with
  `DeprecationWarning` and calls `dataknobs_data.resolve_field_path`, its new name.
- **`build_batch_create_query`, `build_batch_upsert_query` and
  `build_batch_update_query`** warn with `DeprecationWarning` and return the
  one statement the plural builder builds with no ceiling, in their old
  shapes. `build_batch_update_query` now builds the join, which on SQLite
  needs 3.33 or later.

  **Migration:** call the plural builder and run each statement it returns in
  one transaction; with no `max_parameters` there is exactly one.

### Documentation

- **The registry guide states what happens when a `fields:` names a column
  the rows do not fill.** The key is checked at load for *naming* something
  an entity carries and cannot be checked for being *filled* --- a live
  binding's projection fills whatever columns the consumer's table has, so
  `fields: [description]` over a table without that column is a legitimate
  document right up until the rows arrive. The page now says the stream
  reports it instead, that the report follows the stream's close so a build
  failing partway carries it too, and that a binding filling the field on
  *some* rows is ordinary and is not reported.

- **The registry guide names what a blank parent cell does.** `ColumnHierarchy`
  spells an edge as two `EXISTS` filters, which mean *is not null* on every
  backend here --- so an empty string in the parent column is an edge to a node
  whose id is `""`, `roots()` answers with the absence of a key read as a key,
  and every ancestor chain gains an element `entity()` returns `None` for.
  Nothing raises. It is not the referential-integrity case the page already
  covers: that is somebody writing an id and the id being wrong, and this is a
  blank nobody wrote, produced by the single most common origin of a
  `parent_id` column. The rule is not bent to accommodate it --- the file's own
  history records `EXISTS` being relied on once before for a property of the
  data rather than of the declaration, and the repair being a narrowing filter
  rather than a change to what `EXISTS` means.

- **`threshold:` gets a section saying it is a number about a model.** Two
  behaviours from one declared number, measured; and the discriminator that
  does separate good hits from bad ones is `EvidenceKind.DECLARED`, not a
  threshold --- the best precision any threshold reaches on that corpus is
  0.167 and it costs two of the three right answers, while filtering to
  candidates carrying a declared form restores 1.000 precision and recall under
  both embedders.


- **`OntologyRegistry._database_handle` no longer explains itself by something
  that stopped being true.** Its docstring closed by saying it does not use
  `AsyncDatabase.from_backend` because that method "resolves and builds on the
  caller's loop" — which `from_backend` stopped doing in the same release that
  paragraph shipped in, and whose own comment now names `_database_handle` as
  the precedent for offloading. The reasons that survive are named instead:
  `from_backend` has nowhere to put the table `_keyed_block` writes into the
  resolved block, it builds an instance per call where a handle here is cached
  and shared, and it connects without owning a mid-connect failure.

### Added

- **`ScriptedSyncMemoryDatabase` and `ScriptedAsyncMemoryDatabase`** in
  `dataknobs_data.testing`: a memory database that records every call it
  receives, as `DatabaseCall(operation, arguments)`, and fails where a test tells
  it to. `fail_on(operation, error, *, calls=None, where=None, when=None)` makes
  an operation raise before it runs, on chosen calls, for chosen records, or for
  calls a predicate picks, and returns an `InjectedFault` that `clear()` lifts.
  `calls_to(operation)` reads the log. For a test of what a caller does when its
  database fails, or of what it asked the database to do, in place of a subclass
  that overrides one method to raise or to count.
- **`seed_elasticsearch_records(records, **config)`** in `dataknobs_data.testing`
  builds a seed for `make_elasticsearch_corpus` (from `dataknobs-common`'s pytest
  plugin): it writes the records with one `create_batch` through
  `SyncElasticsearchDatabase`, so the shared index has the backend's own mapping.
- **`queried_value(record, field, storage_key)` and `resolve_field_path(field)`**
  say what a filter or sort's field names, for a backend of your own: the first
  reads it from a record, the second gives the half of the record it is in and
  the path there.
- **`Operator.CONTAINS` and `NOT_CONTAINS`** find a record by one element of a
  list, on every backend (`Filter("tags", Operator.CONTAINS, "urgent")`). An
  element equals the value as `EQ` has it. Only a list contains anything; a
  string is not searched, so the spelling `"contains"`, which raised
  `ValueError` before, finds no substring: use `LIKE` for that.
  On Elasticsearch a list inside a list is read as its elements.
  They take one value: a collection raises `ValueError`. A `ColumnLayout` of your
  own answers them for its columns, or raises for an operator it does not know.
- **`RecordEntitySource` takes a `revision=` provider**, an async callable
  typed by the new `RevisionProvider` alias, exported from
  `dataknobs_data.ontology`. With one, the source declares
  `Capability.SOURCE_REVISION` and `revision()` awaits the provider on every
  call, uncached; without one it withholds the capability and answers `None`.
  A provider answering anything but a string raises `TypeError`, and one that
  cannot be called is refused at construction.

- **`OntologyRegistry` takes a `revision_providers` collaborator**, mapping a
  live source's id to its provider, through `from_components` or any door's
  components. The registry hands each `kind: record` binding the provider
  keyed to its id; one keyed to an authored source is refused at load.

- **`RecordEntitySource` builds entities with the frozen model's types**:
  each projected entity's `aliases` is a tuple, and its `metadata` and its
  `SourceRef.locator` are a `FrozenMapping`, as `dataknobs_common`'s ontology
  types now hold. A new entity is still built per read, so nothing it answered
  changes; what changes is that the entity handed out cannot be changed by
  the caller it was handed to.

- **The registry's authored sources answer a revision** spelled as the
  `dataknobs_common` loaders spell it: the document's version, `@`, then a
  digest of the entities bound, since the registry now passes the document's
  version to the source it builds.

- **`OntologyRegistry.load` reads an ontology's `variants:` section**, as
  `dataknobs_common`'s loaders do: the variants of an authored vocabulary are
  admitted with the registry's fold and bound as aliases, and the report is on
  the loaded vocabulary's `variants`. A reload diffs the entities as authored,
  so changing the rules publishes no change to the vocabulary. A document
  declaring `variants:` over a live source is refused: a live table is filled
  by its owner, who can write `admit`'s admitted forms into it. This package
  now needs the `dataknobs-common` release that ships the section.

- **`creates_table` and `opens_read_only` on the SQL backend configs.** Each
  reads `auto_create_table` or `read_only` as the bool `__post_init__`
  resolved it to; the fields themselves stay `bool | None`, so that leaving
  one out still means the layout's default. `opens_read_only` is on the
  DuckDB configs, the only ones with `read_only`.

- **`comparand(domain, op, bound)`** in `dataknobs_data.backends.sql_types`,
  with `NumberDomain`, `MATCHES_NONE` and `MATCHES_ALL`, and
  `SQLQueryBuilder.bind_comparand`: what a number column is compared with
  where it cannot hold the bound. `typed_clause`'s `bind=` hook is now called
  with the operator as a third argument, and a hook taking two is called as
  before; its new `readings=` parameter lets a layout read one kind of value
  as two populations.

- **The PostgreSQL, SQLite and DuckDB backends read a table they do not
  own** (`layout: native`, `id_column:`, `scope:`, on both twins of each). The
  table is read through `NativeColumnLayout`: only its declared columns, a
  scope in every read (`search`, `read`, `exists`, `count`, `get_version`,
  `stream_read`), and every filter answered as `Filter.matches` answers it.
  Every method that writes, creates or drops raises `OperationError` before it
  touches a connection, `connect()` runs no DDL, and each switch that would
  create or add something -- `auto_create_table`, Postgres's
  `ensure_database`, `vector_enabled` -- is refused set true. Left out or
  `null`, each is off, whether the config is read from a mapping or built as
  a dataclass. A refused configuration fails at construction. The keys work
  in any configuration that builds a database, an ontology binding's and a
  grounded `database` source's included.
  - On PostgreSQL the table may be any relation a `SELECT` reads (a table, a
    view, a materialized view), and `connect()` refuses one it cannot find by
    name, saying it is not created here, and a role without `USAGE` on the
    schema, naming that grant.
  - On SQLite and DuckDB the table is in somebody else's file, opened
    read-only by the driver (`mode=ro`; DuckDB's `read_only`, on by default
    under `layout: native`, where `read_only: false` is refused). No
    directory, database file, table or journal mode is made, a file or table
    that is not there is refused naming `path`, and a view is read in place.
    `path: ":memory:"` and SQLite's `journal_mode` are refused.
  - A SQLite file in WAL mode is read through its `-wal` and `-shm` files,
    which SQLite makes beside it when they are not there. That needs a
    directory this process can write, unless the owner has the file open; when
    neither holds, `connect()` is refused saying so. A file its owner has
    locked is waited for up to `timeout` seconds, then refused saying the
    owner holds it.
  - A native DuckDB store holds no connection between reads, since DuckDB
    locks a file against every writer for as long as a read-only connection
    holds it, and waits for no lock. `connect()` opens the file to check the
    table and closes it, and each read opens it for its own statement, so the
    owner is kept out only while a statement runs and retries if it opens the
    file then. A read is refused, saying the owner holds the file, for as
    long as the owner holds it open for writing. Reads on the async store
    run side by side, each on a connection of its own.
- **`ColumnLayoutConfig`** (`dataknobs_data.backends.config`) carries the
  three keys and resolves a backend's create switches from the layout, and
  **`ColumnLayoutMixin`** (`dataknobs_data.backends.layout_backend`) is what
  reading through a layout means for a backend: the one builder, the
  `NATIVE_REFUSED` operations refused, no `CONDITIONAL_WRITE`, and a schema
  set afterwards rebuilding the layout. The PostgreSQL, SQLite and DuckDB
  backends are built on both, and **`FileLayoutMixin`** (the same module)
  adds what a table in a file shares: the refusal by name of a file that
  will not open read-only or that its owner holds, and which of the two an
  engine's error is. A `layout:` other
  than `jsonb` or `native` is refused by the config.
- **`stream_page`, `iter_search_pages` and `aiter_search_pages`**
  (`dataknobs_data.streaming`) stream what `search(query)` returns one page
  at a time, for a backend with no server-side cursor. The drivers take a
  page reader, `search_page(page, after)`, returning the page's records and
  its last row's sort keys; `stream_page` skips the query's offset on the
  first page only.
- **`SQLQueryBuilder.build_page_query(query, after)`, `page_keys` and
  `page_records`** (`dataknobs_data.backends.sql_base`): a search statement
  that also selects each row's sort keys, under `PAGE_KEY_PREFIX`, and with
  `after` begins strictly after the row holding those keys; and the split of
  its rows into records and the keys the next page starts after. Built on a
  layout's `sort_keys`, so a consumer's `ColumnLayout` pages this way with
  nothing more: each key it returns must come back from its driver as
  exactly the value it is. `page_keys` returns a `PageKey` per key; a key
  that cannot be missing -- the storage key of a layout setting
  `ColumnLayout.key_never_null` -- is compared without the missing case, so
  an index on it serves the page. `records_from_rows` turns a search's rows
  into records, as `search` does.
- **`PAGE_KEY_PREFIX`** (`dataknobs_data.backends.column_layout`, and
  `sql_base`): the names a page query selects its sort keys as. A native
  layout refuses a column beginning with it.
- **`sqlite_regexp` and `register_regexp`**
  (`dataknobs_data.backends.sqlite_mixins`): the `REGEXP` function both
  SQLite backends register on every connection.
- **A Postgres `schema:` from configuration may be the declared fields.** A
  mapping or a list of field rows is read as on every other backend (with
  `sql_type` under `layout: native`); a string is still the SQL namespace.
- **An ontology load names the ontology and binding** in a store's
  configuration refusal, and refuses a native `database:` block whose binding
  keeps its surface forms in a different table, which the block's columns and
  scope would otherwise be applied to (hand that store over as
  `forms_database=`).
- **A backend instance can refuse an operation, whichever class defines it.**
  Every body of a write, of what creates or drops a vector index, and of the
  vector search surface (`GATED_OPERATIONS`, in `dataknobs_data.operation_gate`)
  first calls `_refuse_operation(operation)`, which permits everything by
  default. `add_vectors` is a write and is gated too.
  `OperationGateMixin.__init_subclass__` installs the call on each
  such method a class defines -- in the database bases, the vector and
  bulk-embed mixins, every backend, and a consumer's subclass -- so an
  override refuses before a row is read and before `bulk_embed_and_store`
  calls the embedding function, and no backend opts in by hand. A gated
  method defined as an async generator is refused with a `TypeError` when its
  class is defined. The PostgreSQL, SQLite and DuckDB backends refuse through
  it under `layout: native`.

- **`SQLQueryBuilder` reads a table through a column layout, and a table with
  ordinary typed columns is one.** A new `layout=` argument takes a
  `ColumnLayout` (`dataknobs_data.backends.column_layout`). `JsonbLayout` is
  the table this package creates, and is the default, so every existing
  builder renders exactly the SQL it did. `NativeColumnLayout(schema,
  id_column=..., scope=...)` reads a table somebody else owns: it selects and
  filters only the columns the schema declares and refuses any other name
  before SQL is built, routes the reserved `id` field to `id_column`, ANDs its
  `scope` filters into every read the builder builds (search, complex search
  with the caller's condition nested under it, count, `build_where_clause`,
  read and exists), and refuses every statement that writes with
  `OperationError`. Every filter answers as `Filter.matches` answers over the
  record the layout returns: a bound of a kind the column's type cannot hold
  matches nothing (its negation every present value) and is never sent to the
  driver, and a numeric bound compared with a PostgreSQL column is sent as
  `bigint`, `double precision` or `numeric`, because asyncpg otherwise types
  it as the column and sends `3.5` to an `integer` column as `3`; an
  `integer` column is compared with a `float` or `Decimal` bound exactly,
  past 2**53 too, on every engine (a whole bound past every integer the driver
  binds is sent as the infinity on its side), and a bound no engine number
  holds exactly is refused rather than rounded: a fractional `Decimal` past
  2**52 on SQLite, and a fraction beside an integer past 37 digits in one
  `BETWEEN` or `IN` on DuckDB. A scope filter comparing a value its column
  cannot hold (`size == 2.5` on an integer column) is refused, since it would match no row or, negated, exclude only the rows
  where the column is NULL. The key is the key column's text, which is the
  record's storage id, so a read finds a row by the key a search
  returned; a key column is a `string`, `text`, `uuid` or `integer` column,
  and an integer key's own text is compared in the column's type so its index
  serves the read. A time column sorts by the time its filters read it as,
  so SQLite orders a zoned value by its instant rather than its text. The new
  `record_from_row` turns a row a builder selected into a record by its
  layout, each value in its declared type's Python type on every engine.
- **SQL types a column can declare where `FieldType` names none.** A schema
  field's `sql_type:` (or `metadata.sql_type`, `SQL_TYPE_KEY`) names an entry
  of `sql_types`, an open `Registry[SqlType]`. The `sql_type:` key is read
  through a door given `keys=NATIVE_FIELD_KEYS` and refused by every other,
  as only the native layout reads it; `uuid` and `timestamptz` (a
  zoned instant, read in UTC) ship. An `SqlType` says which kinds of value the
  column holds, how a bound and a read value are normalised, whether it is
  text or reads as text, which bounds a value of it can equal (`holds`), the
  value a bound is sent as on each dialect (`own(bound, dialect)`), and the
  type it is sent as. `SqlType`,
  `sql_types`, `SQL_TYPE_KEY`, `NATIVE_FIELD_KEYS`, `NAIVE_TIME` and
  `ZONED_INSTANT` are exported
  from `dataknobs_data`. The schema reader refuses a `sql_type` that is not a
  non-empty string; the native layout refuses one that is not registered.
- **A table neither layout reads takes a layout of its own.** `ColumnLayout`
  is an extension point: a subclass renders its filters, sorts and key with
  `SQLQueryBuilder`'s public clause primitives, which answer as
  `Filter.matches` does --- `typed_clause` (the comparison, membership, range
  and negation, from what the layout's `expr_for` says a value is under each
  reading of a bound), `operator_clause` and `membership_clause` (each taking
  a `placeholder_type`), `bind_bound`, `time_reading`, `code_point_order` and
  `param_placeholder`, with the operator sets `TYPED_OPERATORS`,
  `ORDERED_OPERATORS` and `STRING_ONLY_OPERATORS`. The readings `expr_for` is
  asked about are `"string"`, `"number"`, `"boolean"`, `NEVER` and
  `TIME_READINGS` (`dataknobs_data.backends.sql_types`). `NativeColumnLayout`
  is built on these alone. The primitives render for `NATIVE_DIALECTS`
  (`postgres`, `sqlite`, `duckdb`), so a builder refuses a layout any other
  dialect unless its `check_dialect` is overridden, as `JsonbLayout`'s is.
  `bind_bound` sends a `Decimal` to DuckDB as a decimal, as to PostgreSQL,
  rather than as a `float`. A layout reads only: `writable` defaults to
  `False`, and a builder refuses a layout other than `JsonbLayout` that sets
  it, since the write statements name the JSON layout's columns.
- **`read_layout_config`**, the one reader of a backend's `layout:`
  (`jsonb` or `native`), `id_column:` and `scope:` keys. `id_column:`,
  `scope:` and a declared `sql_type` are refused by name under the JSON
  layout, which reads none of them.
- **`max_result_window` and `search_page_size` on both Elasticsearch
  backends' configs** (defaults `10000` and `1000`). The first is where a read
  stops being one `from`/`size` request; set it when an index's own
  `index.max_result_window` differs from the default. The second is the page
  size past it. A non-positive value, or a page larger than the window, is
  refused at load.

- **`on_stored` on every `bulk_embed_and_store`**: `VectorStore`,
  `BulkEmbedMixin` and `AsyncBulkEmbedMixin`, and the two abstract declarations
  in `SyncVectorOperationsMixin` / `AsyncVectorOperationsMixin`. It is
  keyword-only, defaults to `None`, and is called once per commit with the ids
  that commit stored: one `add_vectors` slice on the store, one record on the
  database lanes. Stored is not durable; the memory and FAISS stores reach
  disk only on `save()` or `close()`. None of these writes is atomic, and a
  raise partway through used to leave a caller no way to tell what had been
  stored; on the store lane the reported ids are a prefix of the ids passed,
  in order. The exception raised is unchanged. On the async lanes an
  `async def` callback is awaited on the loop and a plain function runs on a
  worker thread; the sync database lane refuses an async callback with
  `TypeError`, since it cannot await one.

- **A failed `SemanticIndex.build()` names what the store does not have.** Its
  `OperationError` context carries `unstored` (how many items the build had
  read that did not reach the store), `first_unstored` and `last_unstored`.
  They mark where this run's account stops, not a resume point: `build()`
  takes no starting point, and a source need not stream in the same order
  twice. A failure closing a source that was read to its end says so, rather
  than reporting a partial build.

- **`index.aliases_label:`** sets what goes in front of an entity's folded
  surface forms when `aliases` is in `fields:`. It defaults to
  `"Also called: "`, and `""` gives the forms bare. It is used verbatim, so
  quote it and end it with the space you want (`aliases_label: "aka "`); a
  plain YAML scalar drops a trailing space. It is refused when `aliases` is
  not in `fields:`, since nothing would read it. An explicit `null` reads as
  the key left out, as it does for `join:`.

- **`HoldingStreamDatabase`**, in `dataknobs_data.testing` -- an
  `AsyncDatabase` whose `stream_read` acquires something at the top and
  releases it in a `finally`, so a test can assert that a consumer closed the
  read it opened. `held` is `1` while a read is open and `0` once it is
  closed, which makes the assertion *at the close* rather than eventually ---
  and eventually is what an unfixed consumer already does, so a test that
  settles the loop first passes either way. The two backends whose reads hold
  a real resource cannot stand in for themselves in a unit test and no other
  backend can stand in for them: a memory backend holds nothing, so against
  one the defect and the fix measure the same. Filters are not applied, so
  every row reaches the consumer and a break is the consumer's own decision;
  `limit` is, because a bounded read is where a caller most expects the
  generator to have finished on its own.

- **`OntologyRegistry.ontologies_in_play(tagged)` --- which of the vocabularies
  a registry holds a page of tagged rows is about, ranked.** It takes the tags a
  corpus carries, one row's per position as `read_node_tags_many` reads them,
  and answers one `OntologySupport` per held vocabulary the rows named, ranked
  by how many rows named each with ties in the order the corpus first named
  them. The rows travel with each entry, positionally, so picking one and using
  its evidence costs no second pass over the corpus. A deployment holding one
  vocabulary names it and needs none of this; a deployment holding several has
  to pick, and picking by rank is what this is.

  **It narrows and does not count.** The measure is `ontology_support` in
  `dataknobs_common.ontology`, which counts over the tags alone and holds no
  registry; this member filters that answer to the ids it carries. Filtering a
  ranked tuple preserves both the ranking and the tie-break, so there is no
  second ordering to disagree with the first and no second implementation of the
  measure to drift from it.

  **What it drops is recoverable and is not reported.** A tag naming a
  vocabulary this registry never loaded is gone from the answer and nothing
  says it was there; `ontology_support` over the same tags answers every
  vocabulary the rows named, held or not, so the residue is one set difference.
  `()` therefore has more than one producer -- a corpus carrying no tags, a
  corpus naming only vocabularies you do not hold, and a registry holding
  nothing. The tags separate the first two and say nothing about the third, so
  `list_ids()` is what answers that one. It matters because the answer is over
  what a registry has *loaded* rather than over what its config names, and the
  synchronous `from_config` door loads nothing: a registry built through it
  answers `()` for every corpus until a `load()` has been awaited. Every other
  member you would reach for that early is a coroutine and forces the await;
  this one is not.

  It opens nothing, awaits nothing and has no asynchronous twin: the tags are
  the caller's and the held ids are a mapping the registry already has, so there
  is nothing to await.

- **`SemanticSignal`**, in `dataknobs_data.entity_resolution`, and the
  `kind: "semantic"` rung a `resolver:` section can now name. It proposes
  entities whose indexed text sits nearest a query, as `INFERRED` evidence with
  a `NATIVE` score and **no span** -- a cosine neighbour has no position in the
  query and one invented for it would be a lie a consumer could not tell from a
  located match.

  It takes the **vocabulary** as well as the index, and that is the id space:
  every row an ontology index holds is a qualified id, a cascade's candidates
  are in the resolver's ontology's space, and the rung localizes on the way out
  through the one published door. Without that, an entity two rungs both
  reached comes back twice under two keys and nothing between them can tell
  they are one entity.

  It **declines a scope and sends one filter of its own**, which are different
  questions over different keys. A scope is rendered as a metadata filter
  naming an axis key, a store fails a row that is missing the key a filter
  names, and no row an ontology index writes carries one -- so a rung that
  forwarded a scope would answer nothing under every scope, which reads
  downstream as *not in the corpus*. Declining means the cascade rules on what
  comes back, which is one authority instead of two. It becomes per-axis
  narrowing when a row carries an axis key.

  What it always sends is `dk_ontology_id`, the key the index source writes on
  every row and the one `declares()` is documented as the translation target
  for. A vector store is cached on its resolved `store:` block alone, so two
  documents writing the same block share one, and a table or collection two
  deployments name is shared by construction -- an unscoped read over such a
  store answers rows this vocabulary never declared, whose ids the ontology
  then refuses. The constructor's guard cannot reach that: it asks whether the
  index holds this ontology's ids, which is membership, and this is
  exclusivity.

  A `k` below zero is refused, as it is by every rung assembled through
  `declared_candidates`.

  Batches go through the index's `search_batch`, so *n* queries reach the
  embedder as one ask rather than *n*. There is no synchronous form, here or
  anywhere: every member of a vector store is awaitable, so a rung taking a
  query *string* cannot be natively synchronous.

  Importing `dataknobs_data.entity_resolution` registers it. A consumer
  reaching it through `OntologyRegistry` never imports it by hand.

- **`OntologyRegistry.resolver(id)` answers the cascade the document wrote**,
  where it used to answer `None` for every id. A `resolver:` section is read at
  load and built beside the index, because a semantic rung is constructed over
  the index that same load assembled. Absence is still a configuration answer:
  a document declaring no section answers `None` for good, and an explicit
  `rungs: []` is a composition somebody chose and resolves nothing. An empty
  `resolver: {}` is read as `rungs: []` rather than as absence, which is where
  this block differs from `index:`, whose empty `{}` means *no index*.

  Every refusal that needs no index runs **before** the store is opened, which
  is the `index:` block's own rule: a document that cannot build a cascade must
  not leave a vector store behind proving it tried, and `from_config_async`
  never returns the object whose `close()` would release one.

- **The empty-index report tells two states apart.** A rung that finds nothing
  counts rows once per instance and says either *nothing is indexed* -- the
  first-run case, where `build()` has not been called -- or *this store holds
  rows and none of them are yours*, which is a store two documents share and
  this vocabulary's index was never built into it. The count is cached whatever
  it finds, so a populated store is not re-counted on every empty answer.

  The block reads one key, `rungs:`, and **refuses any other** -- sharper than
  the sibling `index:` check, because a section with no `rungs:` is read one
  layer down as a composition of *nothing*, so `rung:` would build a cascade
  that matches nothing and report success. A rung kind nothing registers, and a
  rung whose handles the document did not declare, are both refused at load as
  the documents they are, naming what was missing.

- **`SemanticIndex`**, in `dataknobs_data.vector.semantic_index`. Binds a
  text-producing view of some data to a vector store: `build()` embeds
  everything the source streams and writes it, `search()` and `search_batch()`
  read it back. It holds no storage of its own and is filed away from
  `stores/` deliberately -- a class under `stores/` invites a caller to reach
  for the store handle, and the whole value of this one is not having to know
  which backend is underneath.

  The build streams and writes in batches rather than collecting the source
  first, and it passes the source's ids to the store: without that every
  backend mints a uuid per row and the id the source took care to emit is
  discarded one call below the decision to emit it.

  `metric=` is a **claim about the store, not a setting on it** -- the store
  resolves its own metric at construction and its search takes no such
  argument. Naming one refuses a store that is serving a different family,
  compared in canonical form so two spellings of one metric agree. No default:
  cosine would refuse every euclidean store somebody configured on purpose.

- **`RecordFieldSource` and `MultiFieldSource`**, index sources over a database
  table -- one text per row from one field, or composed from several. They emit
  **local** ids, which is correct for a table read on its own terms and is a
  boundary rather than an oversight.

- **`SemanticIndexSource`**, a `GroundedSource` over a `SemanticIndex`. An
  adapter rather than a base class, so the index stays usable without the
  retrieval stack. Results are merged across query phrasings by id, keeping the
  best score.

- **`OntologyRegistry` reads an `index:` section.** `registry.index(id)` now
  returns the `SemanticIndex` the load built, or `None` where the document
  declared no section -- absence is still a configuration answer rather than an
  error. The store is opened from its `$resource` block off the event loop,
  cached on the resolved block, and released by `close()`; the index is dropped
  by `unload()` with the vocabulary's other per-id state and rebuilt by
  `reload()`.

  **The embedder is injected and a configured one is refused.** An `embedder:`
  block resolves to a provider-and-model pair whose only builder lives in a
  package that depends on this one, and an embedder holds no closeable resource
  of its own -- so a registry that built one would claim a responsibility it
  could not discharge. `embedder` joins the collaborators a caller may inject,
  and a document naming an `embedder:` block with nothing injected is refused
  at load, naming what to pass. Refused rather than dropped: a section parsed
  into a field and discarded leaves a registry reporting success while holding
  no store, no embedder and no index.

- **The `index:` section configures its source.** `fields:` names which entity
  fields compose the embedded text, `join:` what goes between two of them, and
  `aliases: true` wraps the source so each surface form is indexed as its own
  item. The block built `EntitySourceIndexSource(ontology)` with its default
  single field and nothing else, so `AliasSource` -- a published class -- was
  reachable only from Python, and a document could not ask for `description` in
  the text it embeds. See the guide's warning before setting `aliases:`: the
  forms collide in a store keyed on id.

  **A key the block does not read is now refused**, which is the same
  silent-drop failure the `embedder:` refusal exists for: `metirc: l2` used to
  build an index with no metric check and report success. A malformed value is
  refused too, and as a `ValidationError` like every other refusal in the block:
  `fields: name` is what YAML gives a bare scalar, and `tuple("name")` is four
  one-character field names, so the error named `'a', 'e', 'm', 'n'` rather than
  the mistake. `aliases:` is checked for being a boolean rather than for
  truthiness, since `aliases: "no"` is truthy.

- **`bulk_embed_and_store` takes a keyword-only `source_field=`**, so the store
  writes the source-field pair its own contract says is written together or not
  at all. It wrote `source_text` unconditionally and `source_field` never, so a
  caller needing both had to write half of it into the metadata dict by hand.
  Default `None` writes nothing, which is what every existing caller gets.

- **A hashable-contract census**, in `packages/data/tests`, over every
  dataclass this package defines. A type that answers `Hashable` and raises at
  the call is worse than one that never claimed the capability, because the
  check is how a caller is supposed to ask -- and this package had no census,
  so the two index sources fixed above reached a review rather than a guard.
  Twenty types are recorded as open, seventeen of them one defect inherited
  seventeen times: `DatabaseConfig` is frozen with equality on and carries a
  `DatabaseSchema`, which is a plain dataclass. Recorded rather than fixed:
  each is a ruling about a published type, and the census exists so the
  twenty-first is visible without waiting for the twenty.


- **`ColumnHierarchy` --- a taxonomy whose edges are a `parent_id` column.**
  A `taxonomies:` row declaring `kind: column` names a source and the column
  holding each row's parent, and the axis it binds walks the way an axis over
  authored assertions walks: `onto.taxonomy("categories").at(sku).ancestors()`
  answers the chain, and the taxonomy is an `AsyncTaxonomy` either way.

  ```yaml
  taxonomies:
    - id: categories
      kind: column
      source: products        # a `kind: record` source THIS document declares
      parent_key: parent_sku  # the column holding the parent's key
      relation: parent        # required -- what these edges MEAN
  ```

  The child column is the source's own `id:`, so a walk answers in the space
  `entity()` takes. `parent_key:` is checked at load against the same
  `schema:` the projection is checked against, and the axis reads through the
  handle the source already holds -- binding one opens nothing and closes
  nothing.

  It carries the two optional hierarchy protocols rather than the four
  singular members alone: a frontier costs one query per level, and
  `parent_edges()` answers the whole axis in one read, which is what lets a
  `materialization.structure: materialized` copy of it be taken in one query
  and be complete -- a cyclic component with nothing above it is unreachable
  by descending from the roots.

  A node is in the axis if an edge names it, which is the hierarchy protocol's
  own rule: a row whose parent column is null and that nothing names as a
  parent is not in the axis at all, so `contains()` is False and a cursor over
  it reports `exists()` False.

- **`ColumnAxisBinding`**, the parsed axis row, exported beside it.

- **`refuse_undeclared_columns`**, the check `validate_against_schema` is the
  projection's caller of --- *are these columns in the binding's declared
  `schema:`* --- for every other reader of one. A `kind: column` taxonomy names
  a `parent_key:`, which is one more column over the same declaration, and a
  second checker for it would be two copies of one rule a function apart.

- **`dataknobs_data.ontology` --- an ontology over a table you already have.**
  `OntologyRegistry` loads an ontology document, binds its declared source to a
  configured database, and closes what it opened. It is the object the
  `dataknobs-common` loaders point at when they refuse a live source: binding
  one creates something that must be closed, and a module-level function owns
  no lifecycle to do that with.

  ```python
  from dataknobs_config import EnvironmentAwareConfig
  from dataknobs_data.ontology import OntologyRegistry

  cfg = EnvironmentAwareConfig.load_app("catalog")
  registry = await OntologyRegistry.from_config_async(
      cfg.resolve_for_build("ontology")
  )
  onto = registry.get("catalog")
  entity = await onto.entity(onto.localize("catalog:sku-4471"))
  entity.name                                     # "Beagle"
  await registry.close()
  ```

  Two doors, and which config form each takes is the distinction between them:
  `from_config_async` takes the **resolved** form, `load()` takes the
  **portable** one --- `$resource` references intact and `${VAR}` unexpanded,
  which is the form a deployment stores --- and resolves it through the
  registry's own `environment=` and `strict_resources=`. `from_components`
  takes handles already built, for a caller with no environment and no file.
  A `$resource` this environment does not define **raises** by default:
  the reference block carries no inline defaults to degrade to, so leniency
  over it produces an entity source built over an empty config rather than one
  reading the wrong catalogue. Pass `strict_resources=None` to hand the level
  back to the environment's own setting.

  `RecordEntitySource` projects rows through an `EntityProjection` that is
  **configuration, not a callable** --- which is what keeps the mapping
  invertible. Every bare scalar names a column and may be a dotted path into a
  JSON value; the braced forms are the ones that do something else. A binding
  declares the columns it projects and is rejected at load without them, and a
  projection naming a column that declaration lacks is rejected naming the
  column. Nothing here interpolates a name into a query.

  A binding read by a rung that *reads folded forms* also declares **where
  those forms live**, and is rejected at load without that. Which rungs those
  are is read from what each kind declares about itself --- `exact`, `scan`
  and `lexical` today, and a rung a consumer registers without an edit here:

  ```yaml
  entity_projection:
    table: products
    id: sku
    name: title
    aliases: {column: alt_names, split: ","}
    surface_forms:                # one row per (folded form, entity)
      table: product_forms
      form: folded_form           # holds normalizer(form)
      entity: sku
  ```

  A `scan` rung must be bounded, and a document declaring one that nothing
  bounds is rejected at load. A scanning rung probes every window of a query;
  over a live table each probe is a round trip, and unbounded the scan spends
  *n(n+1)/2* of them per query. Either bound will do: the rung's own
  `max_window:`, or the binding's `surface_forms.longest_form_tokens:` for a
  rung over the default tokens. An authored index counts its own keys, and a
  live table cannot be counted --- a count taken at load is stale as soon as a
  row is written --- so no default is invented, because a bound shorter than
  a real form makes that form silently unfindable. A rung naming its own
  `tokenizer:` or `normalizer:` does not trust that count, which is in default
  tokens under the source's fold, and needs `max_window:`. Whether a declared
  rung is bounded is the rung's answer, read from the signal registry's
  `window_bounded` metadata, so a consumer's rung kind is covered too; one
  that has no answer is bounded exactly when the binding declares
  `longest_form_tokens:`, and a subclass that inherits one without defining its
  own is refused until it does. The refusal names, per rung, only the remedy
  that would bound it: a scan that would not trust a count is not told to
  declare one, and a kind whose spec nothing reads is not told to set a cap.

  `surface_forms.form_edge:` is the second number a scan reads: how many
  punctuation characters the widest edge of any form in the table carries —
  `1` for `(beagle)` or `C.D.C.`, `0` where no form has punctuation at either
  end. It is reported as the source's `describe().form_edge`, and a negative
  value or a non-integer is refused. Absent, the source reports `None` and a
  scan widens a window over the whole run of punctuation beside it, a cost
  growing with the square of that run, each probe a round trip — and the run
  is the caller's text, so one word between two 300-character rules is 90,600
  reads. So a declared `scan` rung over a live binding is **refused at load**
  unless that edge is bounded too: by `form_edge:` on the binding, or
  `max_edge:` on the rung. A rung naming its own `tokenizer:` or
  `normalizer:` does not read `form_edge`, for the reason it does not trust
  the count, so it needs `max_edge` --- `0` for a tokenizer whose tokens
  already carry the punctuation. As for the window, whether a rung is bounded
  is its own answer, read from the signal registry's `edge_bounded` metadata;
  a consumer's kind declaring `bounded_by_form_edge` and no answer is bounded
  exactly when the binding declares `form_edge:`; a subclass must define its
  own; and the refusal names each rung only the remedy that would bound it. A
  document missing both bounds is told both in one error.

  The fold a surface-form lookup compares by is `str.casefold`, and no engine
  performs it at query time --- so the fold happens before the row is written
  or it does not happen at all. A source with no declared lookup **refuses**
  `by_surface_form` rather than answering over the unfolded column, because an
  unfolded answer is indistinguishable from a genuine miss and a cascade falls
  through to a guessing rung on exactly that reading. The same callable folds
  both halves: `normalizer=` is the parameter the in-memory source already
  carries.

  **How many handles a binding needs is the backend's answer.** `sqlite`,
  `postgres` and `duckdb` declare a `table` on their config, so a projection
  naming two tables gets a handle each. On `memory`, `file`, `s3` and
  `elasticsearch` the handle *is* the store: both kinds of row live in one, the
  form column tells them apart, and an entity row must therefore not carry it.
  Through `from_components` the handles are injected rather than opened, and a
  binding needing two takes `forms_database=` beside `database=` --- a handle
  that addresses one table, handed a projection naming two, is refused at load
  rather than answering `frozenset()` from the wrong table.

  **Two bindings may not share a store they cannot be told apart in.** Because
  `table:` decides whether a second handle is opened rather than narrowing any
  read, two ontologies in one registry binding one `$resource` on those four
  backends and projecting different tables would get one store and no
  separation --- `by_type` answering with the other binding's ids, `get()`
  answering with its row under the wrong type, `by_surface_form` matching its
  form rows, none of it an error. The second load is refused instead, naming
  both bindings and the ontology already holding the store. Two bindings
  declaring the *same* tables are left alone, since reading one table two ways
  is a decision. The question is asked of the handle rather than of the backend,
  which is what also covers the injected door: one handle serves every document
  loaded through `from_components`, and where that handle is itself
  table-addressed it is fixed on the one table it was built for.

  `get()` is a query rather than a read, because the projection's `id:` is not
  the storage id. `get_many` and `fetch_origins` are one `IN` filter rather
  than a round trip per id, split into batches so no single read exceeds what a
  backend will answer or how many parameters it will bind. `fetch_origins`
  answers one slot per ref, in order, so a miss is read in the slot it was
  asked about. `by_type` streams. The registry is an async context manager, so
  `async with registry:` closes what it opened.

  Loading, unloading and rebuilding are announced on an injected or configured
  `EventBus` as a topic and a type, with nothing added to `EventType`. A
  rebuild carries three sets --- gone, arrived, and *changed name while keeping
  its id* --- because a two-set delta reports a rename as no change at all, and
  each axis topic carries the delta over *its own* nodes so a subscriber to
  `taxonomy:colours` is not told about a rename in `taxonomy:sizes`. The
  whole-population delta is the ontology's own topic. A registry holds **one**
  bus for every vocabulary it loads, so the first one wins --- an injected bus
  over a configured block, and the first configured block over a later one ---
  and a document whose `event_bus:` is passed over is reported at `INFO`
  naming which kind of bus is already held, rather than left to read as a bus
  that never publishes.
  `close()` releases every handle the registry opened and leaves every handle
  it was handed; it does not unload, and `unload()` does not close, because the
  vocabulary `get()` hands back is a value that outlives its entry.

- **`known_backend_classes`**, on `dataknobs_data.backend_selection` with
  `KnownBackend`, for a caller that wants to read something off every backend
  class rather than build one. `available_backends` answers "what can I build
  here?" and is the wrong list for that: a backend behind a missing driver is
  declared unavailable and drops out of it, so a structural check written over
  it covers fewer classes on a lean machine and reports the same green. This
  reports every backend the registry knows of, one entry per backend with
  aliases collapsed, carrying the class where its module imports and the
  reason where it does not — so a caller can skip one by name, but cannot
  fail to notice it.

  Most classes stay reachable even without their driver, because a backend
  importing it lazily imports fine without it. Which ones is a property of
  each backend rather than something a caller should have to model, and is
  discovered here.

- **`TopicNodeHierarchy`**, a `Hierarchy` over a `TopicNode` subtree, on the
  `dataknobs_data.sources` door with `TopicKey`. It keys nodes by position —
  `()` is the anchor, `(0, 1)` the second child of the first — because
  `TopicNode` has no id and its labels repeat. Build one per call and discard
  it: the map is a snapshot, and `build_heading_tree` grows a tree by appending
  to `children`.

  What it gives a consumer is the rest of the walk family over a topic tree:
  `ancestors`, `paths_to_root` and `deepest_common_ancestor`, none of which
  `TopicNode` carries. `key_of` is how a node becomes a key for them; it
  refuses an unknown node with `NotFoundError`, which is what the walks raise
  for an unknown anchor, so one `except NotFoundError` covers both.

### Fixed

- **`ConnectionPoolManager` closes a loop's pools as that loop shuts down.**
  A pool still held when its event loop ended (each `asyncio.run()` call ends
  its own loop) was never closed, and stayed in the manager. This affects the
  Postgres, Elasticsearch and S3 backends, which share their pools through it.
  A loop closed directly with `loop.close()` still cannot close its pools.

- **A process that never closes an `AsyncSQLiteDatabase` exits.** The connection's
  worker thread kept the interpreter alive after the program had finished.
- **`ChromaVectorStore` stays in process when the environment configures a
  Chroma server.** chromadb reads `CHROMA_API_IMPL` from the environment and
  from `.env`, so setting it to chromadb's HTTP client made the store connect to
  a server and ignore `persist_path`. The store now always uses chromadb's
  in-process API. A deployment that relied on the variable to reach a Chroma
  server now gets a local store instead; this store has no server mode.

- **`MigrationProgress.duration` and `StreamResult.duration` are measured on a
  monotonic clock.** Each was the difference of two readings of the system
  clock, so an adjustment between them made it short, long or negative.
  `MigrationProgress.start()` also clears the `end_time` of an earlier run,
  which made the duration of the new one negative. `start_time` and `end_time`
  are still the system clock's.
- **`AsyncPostgresDatabase` compares a float with a stored number as its sync
  twin does.** `asyncpg` sent the decimal a double is exactly, which no stored
  `0.1` equals, so `EQ`, `IN` and `CONTAINS` missed the record, `NEQ` and
  `NOT_IN` matched it, and an ordering or a range answered wrongly at its own
  bound. A float past 2**53 that its decimal does not equal, such as `1e30`,
  was missed too. The bound is now the decimal `jsonb` holds, on both twins. So
  a float such as `2.0**60`, whose decimal is another number, now equals that
  stored float and no longer the stored integer it equals in Python.
- **`SyncElasticsearchDatabase` no longer prints to stderr.** Every request
  wrote its response there, document bodies included.
- **`SyncElasticsearchDatabase.connect()` raises when it cannot create its
  index**, and either twin accepts an index another process created first.
- **`AsyncElasticsearchDatabase.exists` returns a `bool`**; it returned the
  client's response object.
- **`AsyncS3Database` lists its own prefix and no other.** A database at
  prefix `p` also listed, counted and searched the records of one at `pq`, and
  its `clear()` deleted them.
- **`AsyncS3Database.search` and `list_all` report the id a record was stored
  under.** An id containing `.json` lost it, and with no prefix an id
  containing `/` lost its slashes.
- **`SyncS3Database.search` and `stream_read` return a record with no fields**,
  which they left out.
- **A `VectorMigration` rollback restores the whole record** the target held.
  It wrote the source's field values alone, erasing metadata and field types.
  With rollback enabled, `add_vectors_to_existing` reads each record from the
  target first.
- **`VectorMigration(retry_delay=...)` is the delay `add_vectors_to_existing`
  waits** between embedding attempts. It was stored and never read, so every
  retry waited one second. `MigrationConfig` gains `retry_delay` (default
  `1.0`), and a negative value is refused with `ValueError`; a `config` passed
  to `VectorMigration` still overrides the argument.
- **`IncrementalVectorizer.stop()` does not wait for idle workers to poll.** A
  worker waiting on an empty queue noticed the shutdown up to a second late,
  which `run_batch` paid on every call.

- **A failed Postgres batch insert finds the colliding id in one query.** The
  sync `create_batch`, and the batch insert behind `stream_write` on both
  twins, asked once per record until it reached the one already stored: 33,000
  round trips when that was the last of 33,000. The id named is unchanged.

- **A backend whose module fails to import is reported by the module's name,
  not the import error's text.** `register_backend` used `str(exc)` of a
  loader's `ImportError` as the backend's unavailable reason, which a
  registry shows to whoever asks for that backend -- through an HTTP API, as
  a 404's message. That text can carry the absolute path of the package that
  failed to load, or a native loader's output. The reason is now
  `"<module> could not be imported. Install with: <hint>"`, and the full
  text is logged at DEBUG.

- **The refusals a config author depends on are marked as dataknobs' text.**
  The helpers in front of a registry now show a factory's words only when
  dataknobs wrote them, so the refusals raised inside a registry factory are
  marked to keep reaching the author word for word:
  - `select_backend`'s unknown- and uninstalled-backend refusals, and
    `build_backend`'s refusal of a registered object with no `from_config`;
  - the shared `schema:` reader's (`extract_schema_from_config`,
    `DatabaseSchema.from_dict`, `read_field_declarations`);
  - a backend's refusals of its own config while it is built: the native
    layout's columns, `id_column` and `scope:`, an unknown `layout:`, a
    setting refused under `layout: native`, a Postgres identifier, a
    Postgres `schema:` holding fields, Elasticsearch's positive-integer
    settings and S3's missing `bucket`. Through `create_source_from_config`
    these name the source again, rather than arriving as a bounded failure;
  - the semantic rung's refusals of its handles, raised when an ontology
    document's resolver is built.

  Messages and types are unchanged, except that a value in one of these
  refusals that a configuration document could not have written (a live
  object handed in where config was expected) is now named by its type
  rather than its `repr`, in the message and in `context`. A subclass of a
  plain type counts as a live object, and a long value is cut short. The
  Postgres identifier refusal no longer repeats the identifier: it gives its
  length and the first character the pattern refuses, so a connection URL
  put under `schema:` or `table:` by mistake is not shown to callers.

- **A Postgres identifier, a database name or a SQL field name ending in a
  newline is refused.** The validators matched an anchored pattern with
  `re.match`, whose `$` also matches before a final newline, so `"records\n"`
  passed. They now require the whole value to match.

- **A sync S3 `update` stamps `created_at` and `updated_at` from one read of
  the clock.** For a stored object with no `created_at`, the two stamps came
  from two reads and differed by microseconds; they are now the same instant,
  as `AsyncS3Database` already wrote them.

- **`AsyncS3Database` keeps a stored record's `created_at`.** `update`,
  `upsert` and their batch and streaming forms replaced it with the time of the
  write, or with the caller's value, `None` included; `SyncS3Database` kept it.
  Both now keep the stored value, else take the caller's, else the clock's. The
  async twin reads the object to do it: a conditional `update` and an `upsert`
  make two requests where they made one.

  **A replacement now needs the stored object to be readable**, as a sync
  `update` did. Over an archived object (GLACIER) the async `update` and
  `upsert` raise botocore's `InvalidObjectState`, where they replaced it. An
  async writer needs `s3:GetObject` (and `kms:Decrypt` under SSE-KMS) beside
  `s3:PutObject`, and `s3:ListBucket` for an `upsert` of a new id not to be
  refused. On both twins an object that is not a record (not UTF-8, not JSON,
  or not a JSON object) raises `ValueError` and is left as it is; a streaming
  write counts it as failed. The async twin replaced it, and the sync one
  raised `AttributeError` for JSON that is not an object. An async conditional
  `update` with a stale token over such an object raises that error rather than
  `ConcurrencyError`, as the sync twin does.

- **An S3 `update` leaves the caller's record alone.** Both twins wrote `id`,
  `created_at` and `updated_at` into its metadata, and on the async twin one
  record passed to two updates stored the first one's `created_at` under the
  second id. The stored `id` is the id written to: a record read under one id
  and passed to an `update` of another was stored as the first. Stored metadata
  of `null` no longer raises `AttributeError` on the sync twin.

- **A conditional `SyncS3Database.update` answers `False` when the object is
  deleted mid-write**, where it raised botocore's `NoSuchKey`.

- **`OntologyRegistry` refuses a malformed document top level as the loader
  does, on every door.** A document with no `id:` raises a `ConfigFieldError`
  (a `ValidationError`) rather than the constructor's `TypeError`; a null,
  non-string or empty `id:`, a non-string `version:` and a misspelt top-level
  section are refused by name. `from_config_async` refuses these as `load()`
  does, where a document with a falsy `id:` used to construct an empty
  registry and load nothing; a registry is empty only when it was constructed
  with no document. A loaded document can no longer claim the empty id the
  registry uses for *no document configured*.
- **A refused document leaves no event bus behind.** A bus an `event_bus:`
  block configures is built before any store is opened, and is the
  registry's only once the document has loaded; a document refused after it
  is built has it closed. The registry used to keep the refused document's
  bus, and pass over the next document's own `event_bus:` block. An
  `event_bus:` block that is not a mapping, or that names a backend nothing
  registered, is refused naming the block, instead of raising a bare
  `TypeError` or `ValueError`.
- **Async SQLite's `close` refuses what has not started and waits for what
  has.** It closed the connection before it refused anything, so an operation
  racing it failed partway with the driver's own `ProgrammingError` or
  `ValueError`, or with `AttributeError` once the connection was cleared. It
  now refuses every operation with the store's `RuntimeError` from the moment
  it starts, and closes the connection once the operations already running
  on it are done, as async DuckDB's does. A `connect` while it waits opens
  afresh once it is done. A transaction is not one operation: closing in its
  body discards it, and its commit is refused by name.
- **Async DuckDB refuses a write queued behind `close` by name.** `close`
  refused reads from its first line, but a write already waiting for the
  connection's lock went on to read the cleared connection and failed with
  `AttributeError`; one holding the lock could fail the same way partway. A
  write now takes the connection once, as it takes the lock, and a write that
  had not started is refused with the store's `RuntimeError`.
- **A transaction on async SQLite or DuckDB closed in its body raises one
  error.** The rollback that handled the commit's failure raised a second,
  which buried the first; closing has already discarded the transaction, so
  the rollback now does nothing once the store is closed.
- **A JSON number compares and sorts as a number, exactly, on every SQL
  engine.** DuckDB sorted a JSON field by its JSON text, so `[9, 12, 100]`
  sorted ascending as `[100, 12, 9]`, and a string holding a quote, backslash
  or newline sorted by its escape; it compared every number as a `DOUBLE`,
  so `2**70` equalled `2**70 + 1`, and raised for a bound past 128 bits.
  SQLite raised `OverflowError` for a bound past 64 bits under every operator
  but membership. A bound an engine cannot hold is now compared through the
  stored value nearest it on the side the operator needs. SQLite still reads
  a stored integer past 64 bits as a double, and DuckDB one past 128 bits.
- **A record with no value for a sorted field sorts last**, ascending and
  descending, on every backend; a missing key and a `null` alike. The
  in-memory sort raised `TypeError` over a sparse number field, SQLite put
  such records first ascending, and PostgreSQL first descending.

- **SQLite and DuckDB `stream_read` returns what `search` would.** Each page
  set its own `LIMIT` and `OFFSET` over the query's, so a stream asked for
  five rows returned all of them and the rows an offset skips were streamed
  anyway. The pages had no order to agree on, so a row could be read twice
  or never at a page boundary; each page now sorts by the query's sort and
  then by the key. No statement is held open between pages.
- **A write between two pages of a SQLite or DuckDB stream moves no row the
  stream has yet to read.** Every page after the first begins strictly after
  the last row read, by that row's sort keys as the engine computed them,
  rather than by counting the rows ahead of it. A row present for the whole
  stream, its sort value unchanged, is read once, and a row written
  meanwhile is read if it sorts after the stream's position; a row added or
  removed ahead of it no longer makes another be read twice or skipped. A
  row whose sort value changes moves with it, and can be read twice or not
  at all. The key must still be unique: on a view where two rows agree on
  every sort key and the key, the one after a page boundary is not read. A
  stream with no sort, over a SQLite table this package created, now seeks
  the primary key's index for each page, where each page used to read every
  row before it; a sort on a field still reads every matching row on each
  page. A page ending on the keys it was read after raises `OperationError`
  rather than repeating forever.
- **A native DuckDB column sorts as its driver returns it.** A column
  declared text that is an enum sorted by the enum's declaration, not by code
  point as a text field sorts; it now sorts as its text, in `search` and in a
  stream. A time column sorts as the driver returns its value -- cut to the
  microsecond, and an infinite time, or one beyond the years Python holds, as
  the earliest or the latest Python holds -- where a stream over a finer or
  an infinite time began each page at the row it had just read, and never
  ended, and a stream over an enum ended early.
- **A backend config built in code reads its `schema` as `from_dict` does.**
  `SQLiteDatabaseConfig(schema={"fields": ...})` and its siblings kept the
  mapping as given, so `db.schema` was a `dict` and a backend that reads the
  declared fields at construction (Postgres) raised `AttributeError`. Every
  config now reads a mapping or a list of field rows into a `DatabaseSchema`
  at construction, and refuses any other value with `ValidationError`, as its
  docstring always said. A Postgres config given in code a `schema` that
  declares no fields -- a string, a number -- is refused naming
  `schema_name`, the field that takes a SQL namespace there.
- **`Operator.REGEX` answers on SQLite** as `Filter.matches` does. Both SQLite
  backends raised `no such function: REGEXP`; they now register one on every
  connection.
- **`count()` with no query is one statement through the query builder on
  SQLite and DuckDB**, rather than a hand-written `COUNT(*)`.
- **A refused SQLite or DuckDB connect closes what it opened.** A `connect()`
  refused after the file was open -- a table that is not there, a file that
  cannot be written -- left the connection open. On the async SQLite backend
  its worker thread kept the process from exiting. The async DuckDB backend
  also shuts down its pool's thread, off the event loop, whether the file
  would not open or its table was refused, and on `close()`.
- **The async DuckDB backend's `close()` waits for the statement running on
  its connection.** It closed the connection without the lock every
  statement holds, so a read still running failed with DuckDB's `Connection
  already closed`, and a read started during `close()` was queued onto the
  closing connection. `close()` now refuses every operation from the moment
  it starts.
- **SQLite and DuckDB find a table whatever case names it.** The check run
  with `auto_create_table: false` compared the name exactly, though both
  engines read a table name whatever its case, so a table created as
  `records` and configured as `RECORDS` was refused as missing.
- **An ontology binding over a native table refuses a column its block does
  not declare.** A projection column, or a column taxonomy's `parent_key`,
  listed in the binding's `schema:` rows but not in the native `database:`
  block's read as missing on every entity, since a native read selects only
  the declared columns. It is refused when the ontology loads, naming the
  binding and the column.
- **A Postgres config holding declared fields reads back from its own
  `to_dict()`.** It wrote the schema as a mapping, which `from_dict` took for
  the SQL namespace and refused with `ConfigurationError: Postgres 'schema'
  must be a string identifier, got dict`.
- **A namespace and declared fields given two ways are both kept.**
  `AsyncPostgresDatabase({"schema": "reporting"}, schema=fields)` (and the
  sync twin) opened in `public`: the mapping and the keyword arguments were
  merged under one `schema` key before the config could tell the namespace
  from the fields, so the keyword replaced the namespace with no error. A
  namespace given as `schema` still wins over `schema_name`, whichever of the
  mapping and the keyword arguments each arrives in.

- **`update_batch` writes each record its own update on SQLite and DuckDB.**
  The statement read its values by position, and the values were bound in a
  different order than the statement read them, so in any batch of two or
  more records the earlier half kept its old metadata, and the later half kept
  its old data and had its new data written into its metadata instead. Every
  update was still reported `True`. PostgreSQL, which numbers
  its parameters, was not affected. Each record's update is now bound as its
  own row --- one statement per record on SQLite, a join on `id` on DuckDB and
  PostgreSQL --- so each reads its own values by column.

  **Migration:** records written through `update_batch` on SQLite or DuckDB
  may hold stale data, or their data in their metadata. Rewrite
  them from their source; nothing in the store records which were affected.

- **A batch of any size is one call on SQLite and async PostgreSQL.** Each
  batch write and each `IN` / `NOT IN` filter bound a parameter per record or
  member, and SQLite (32766 by default) and asyncpg (32767) refuse a statement
  past their cap, with the driver's own error: `create_batch` and
  `upsert_batch` failed at 10,923 records, `update_batch` at 6,554 on SQLite
  and 8,192 on asyncpg, and `delete_batch` and `IN` at about 32,767. That was
  also reachable through a buffered transaction's commit, which writes its
  records in one call. `create_batch`, `upsert_batch` and `update_batch` now
  write in as many statements as the cap requires, all in one transaction,
  so a batch is still all-or-nothing; SQLite takes the cap from its
  connection, so a lowered limit is respected. `delete_batch`, the existence
  checks the batch verbs make, and an `IN` / `NOT IN` filter bind their whole
  list as one parameter (`= ANY(...)` on PostgreSQL, `json_each` on SQLite).

- **An `IN` / `NOT IN` member of any type is answered on SQLite as memory
  answers it.** A list or dict member matches the stored list or dict equal
  to it; bound one parameter per member, the driver refused it. A member JSON
  cannot carry, such as a `UUID`, matches no record, since none can hold it;
  the driver refused that too. DuckDB and PostgreSQL still refuse both.

- **A buffered transaction's commit names the id that collided on DuckDB and
  PostgreSQL.** A commit mixing kinds of write reported a `create` colliding
  with a stored record as `DuplicateRecordError` naming the batch's first id,
  whichever collided: the transaction was aborted, so nothing could be asked
  after the failure. The stored ids are now asked for before the batch is
  written.

- **`update_batch` costs in proportion to its size, and a repeated id takes
  its last update.** The statement tested every update against every row, so
  its work grew with the square of the batch: 8,000 records took over 3
  seconds on PostgreSQL, and 33,000 ran for over 14 minutes, through both a
  cancel and a terminate of its backend. A repeated id took its first update on SQLite, DuckDB and
  PostgreSQL and its last on memory and file; every backend now takes the
  last, as a loop of `update()` calls leaves it.

- **A `datetime` bound with a zone matches the time strings that carry one,
  by instant, on SQLite, DuckDB and PostgreSQL, as it does on every other
  backend.** A time with a zone and one without are different kinds, as
  Python has them: `Filter.matches`, which memory, file and S3 search with,
  compares an aware bound only with a zoned value and a naive bound only with
  a naive one, and a `date` bound with both, each by its own day. SQL read
  only strings without a zone as times, so an aware bound never matched
  `"2024-01-01T10:00:00+05:00"`, and it matched strings without a zone
  instead: SQLite dropped the bound's zone, and DuckDB and PostgreSQL read
  the value in the session time zone, so the answer changed with a setting
  the query could not see. A `date` bound matched no string with a zone. Each
  now answers as `Filter.matches` does, and no backend reads a time in the
  session time zone.

  **Migration:** a filter that used an aware bound over times stored without
  a zone matched them by a zone it did not state; it now matches none of
  them, and its negation all of them. Pass a bound without a zone for such a
  field, or store its times with one.

- **`NOT` matches a record without the field on SQLite, DuckDB and
  PostgreSQL, as it does on every other backend.** `NOT` is the complement
  of the condition it wraps, and a record with no `colour`, or a `null` one,
  does not match `colour == "blue"`, so it matches
  `NOT(colour == "blue")`. SQL rendered the `NOT` as `NOT (<clause>)`, and a
  comparison on a missing field is `NULL` there, so the record was dropped;
  memory, file, S3 and Elasticsearch kept it. `NOT` is now rendered
  `(<clause>) IS NOT TRUE`. A negated operator is unchanged:
  `colour != "blue"` still asks for a colour that is not `"blue"`, and
  matches neither record.

  Three more disagreements with `LogicCondition.matches` in the same
  rendering are fixed with it. A `NOT` over several conditions matches when
  none of them does, where SQL and Elasticsearch negated only the first. An
  empty `OR` matches nothing, where SQL and Elasticsearch matched every
  record, and an empty group now constrains its parent rather than dropping
  out of it, so `AND[x, OR[]]` matches nothing and `OR[x, AND[]]` everything.
  And a `NOT` with no conditions matches every record, where SQL raised
  `IndexError`. A condition in the tree that is neither a `FilterCondition`
  nor a `LogicCondition` now raises `TypeError` on SQL and Elasticsearch,
  where it rendered as no condition and matched every record whatever its
  own `matches` answered.

  **Migration:** a `NOT` query on a SQL backend may return more records ---
  those without the field. Add `Filter(field, Operator.EXISTS)` beside the
  `NOT` to leave them out, or use the negated operator where there is one
  (`NEQ`, `NOT_IN`, `NOT_BETWEEN`), which never matches a missing value.

- **A comparison on SQLite, DuckDB and PostgreSQL matches only values of its
  bound's kind, and one value of another kind no longer makes it raise.** A
  string bound compared the field's text, so `t < "B"` matched `5` and `true`,
  and SQLite ordered every number below every string. A number or boolean
  bound cast every value in the field, so one string in it made `EQ`, `NEQ`,
  the ordering operators, `IN` and `NOT_IN` raise on DuckDB and PostgreSQL. A
  membership list was cast by its first member, so `IN [5, "c"]` raised and
  `IN [5, "7"]` matched `7`. A plain `date` or a `Decimal` bound was not cast
  at all, and raised on DuckDB and PostgreSQL. A `None` or NaN bound left a
  negation unknown, so `NEQ None` matched nothing. And `id` against a
  `datetime` matched every record on SQLite and raised on DuckDB. Each backend
  now tests a value's JSON type before comparing, as `Filter.matches` does
  (`dataknobs_data.query.value_kind`): a value of another kind is unmatched
  by a positive comparison and matched by a negated one, a list may mix
  kinds, and a `None` or NaN bound matches nothing, so its negation matches
  every present value.
  A `date` or `datetime` bound compares with a string naming a time without a
  zone --- on `id` as on a data field --- and
  SQLite compares it at full precision, `T` or space alike, where it compared
  the text the driver's deprecated datetime adapter wrote. A string that names
  no real time is a string there, as in `Filter.matches`, where SQLite read
  `"2024-02-30"` as March 1st and DuckDB and PostgreSQL read hour 24 as the
  next midnight.

  **Migration:** answers change only on a field holding values of more than
  one kind, or a timestamp on SQLite. An expression index added by hand on a
  cast (`((data->>'n')::numeric)`) no longer serves the comparison; one on
  `data->>'field'` still serves a string `EQ` or `IN` (an ordered string
  comparison on PostgreSQL renders `COLLATE "C"`, which an index built under
  the default collation does not serve). On PostgreSQL 15 a date
  past its month's end (`"2024-02-30"`) still raises against a `datetime`
  bound.

- **PostgreSQL compares and sorts strings by code point, as every other
  backend does.** A comparison against a string (`GT`, `GTE`, `LT`, `LTE`,
  `BETWEEN`, `NOT_BETWEEN`) and a sort on a string field used the database's
  collation, so under `en_US.utf8` `name > 'B'` left out `'apple'` and an
  ascending sort put `'apple'` before `'Banana'`, where memory, SQLite and
  DuckDB answer the other way. PostgreSQL now renders `COLLATE "C"`, on a data
  field and on `id`, and a new records table declares `id` `COLLATE "C"` so
  its primary key still serves a range or sort on `id`.

  **Migration:** results change only on a database whose collation is not
  `C`: string comparisons and sorts now answer in code-point order. A table
  created by an earlier version answers correctly but no longer uses its
  primary key for a range or sort on `id`;
  `ALTER TABLE <schema>.<table> ALTER COLUMN id TYPE <its type> COLLATE "C"`
  restores it (`TEXT` for a table the PostgreSQL backends created,
  `VARCHAR(255)` for one `SQLTableManager` created). That rebuilds the
  primary-key index and locks the table while it runs. Equality and joins on
  `id` are unaffected. An expression index added by hand on a data field
  (`data->'field'`) no longer serves a sort on that field.

- **`LIKE` and `NOT_LIKE` match case-insensitively on PostgreSQL and DuckDB,
  and PostgreSQL matches `\` verbatim, as published.** Both pushed down a bare
  `LIKE`, which is case-sensitive on both engines, so searching `'beagle'`
  found `'Beagle'` on memory and SQLite and nothing on DuckDB or PostgreSQL.
  PostgreSQL's `LIKE` also reads `\` as an escape character, so `'a\%'` found
  `'a%'` rather than `'a\b'`. They now emit `ILIKE`, and PostgreSQL adds
  `ESCAPE ''`. Two variations remain and are documented: SQLite and
  Elasticsearch fold ASCII case only, so `'é'` does not match `'É'` there, and
  PostgreSQL folds as the database's `LC_CTYPE` does.

  **Migration:** code that relied on a case-sensitive `LIKE` on PostgreSQL or
  DuckDB now matches more rows. For a case-sensitive test use `REGEX`, or
  `STARTS_WITH` for a prefix. The indexes this package creates serve neither
  form; an index added by hand to serve `LIKE` on PostgreSQL (a trigram or
  expression index) is worth checking against `ILIKE`.

- **`LIKE` and `NOT_LIKE` treat only `%` and `_` as wildcards on the memory,
  file and S3 backends, as published.** `Filter.matches`, which those backends
  filter through, turned the pattern into a regular expression without
  escaping it: `'a.c'` matched `'abc'`, `'a\b'` did not match itself, a `(` or
  `[` raised `re.error`, and `%` stopped at a newline. A text search built by
  `Query.hybrid`, which wraps free text in `%...%`, raised or matched wrongly
  whenever the text held such punctuation, and `'abc'` matched `'abc\n'`.
  Case folding there stays Unicode-aware.

  **Migration:** a pattern that is not a string now raises `ValueError`, as on
  Elasticsearch, whatever the record holds. It raised `AttributeError` against
  a string value, and against any other value the filter answered no match, so
  a search carrying one returned nothing where it now raises.

- **`FaissVectorStore` with `index_type: hnsw` rewrites and deletes the ids
  it holds.** FAISS cannot remove a node from an HNSW graph, so a second
  `add_vectors` of an id, `delete_vectors` and `clear(filter=...)` raised
  `RuntimeError`, and a `SemanticIndex` rebuild over such a store failed on
  its first batch. A failed delete also left the id missing from
  `get_vectors` while `count()` still counted it and `search()` still ranked
  it, under its internal id. A removed node now stays in the graph as a
  tombstone every search skips, and the graph is rebuilt from the stored
  vectors once tombstones exceed `index_params["tombstone_compaction_ratio"]`
  (default `0.25`) of the live rows. A negative or non-numeric ratio is
  refused with `ValueError`. The `faiss` extra now requires `faiss-cpu>=1.8.0`
  (was `>=1.7.4`): earlier releases accept no search parameters through the
  id-mapping index this store wraps, so a search cannot skip a tombstone
  there. A store saved after such a failed delete
  reads the stranded node as removed when it loads. On every index type, a
  delete now takes the rows out of the index before it updates the store's
  own records, so an index that refuses leaves the store unchanged.

- **A `datetime` and a `date` are ordered against each other.** `>`, `>=`,
  `<`, `<=`, `BETWEEN` and `NOT_BETWEEN` in `Filter.matches` answered as if
  the two never matched, so `NOT_BETWEEN` also answered True for a
  timestamp inside the range. The same happened to an ISO-string value
  compared with a `date`, which parses to a `datetime`. Sorting a field that
  held both raised `TypeError` out of `search()` on the memory, file and S3
  backends, and on every backend's in-memory `ComplexQuery` path. A plain
  `date` now orders as that day's midnight, as PostgreSQL and DuckDB promote
  it over a native `timestamp` column, in the `datetime`'s own zone when it
  has one. Equality is unchanged: a
  midnight `datetime` still does not equal its `date`. One shared sort,
  `sort_in_memory`, now serves every in-memory search path.

- **`CachedEmbedder` served a cached vector at another width than its
  embedder's.** The key is `(model_id, text)`, and `model_id` carries no width,
  so when a width forwarded to the model changed behind an unchanged identity
  (a provider's `dimensions` of 1536, then 256), a persistent cache handed the
  narrower embedder the wider vector. Nothing raised; a store declaring its
  width refused the write later, naming the store, and one declaring none kept
  rows of mixed widths. A hit whose length differs from the inner embedder's
  `dimensions` is now a miss, embedded again and overwritten. An inner
  embedder that cannot say its width yet has its hits served as before.

- **An Elasticsearch search with no `limit` did not return every match.**
  The sync backend sent no `size`, so Elasticsearch answered its default of
  ten hits, silently; `stream_read` reads through `search` there and was cut
  the same way. The async backend sent `size=10000`, so any `offset` without a
  `limit` passed the index's result window and the search was refused, and a
  match larger than the window was cut at it. Both backends now drive one
  shared plan: a bounded read inside the window is one `from`/`size` request
  as before, and anything else pages with `search_after` inside a point in
  time, tie-broken on `_shard_doc`, which needs Elasticsearch 7.12 or later.

- **A count on sqlite or DuckDB raised a syntax error when a field or the
  table was named with `ORDER BY`, `LIMIT` or `OFFSET` in it.** The count's
  SQL was cut out of the search's at the first of those words found anywhere
  in the text, so a filter on a field such as `LIMIT_x` or
  `metadata.OFFSET_k`, or any filtered count on a table such as `LIMITS`,
  lost the rest of the statement. The match was case-sensitive, so only
  upper-case names were affected. The count now builds its `WHERE` from the
  filters through the same code as the search. PostgreSQL and the in-memory,
  file and S3 backends were not affected.

- **A sqlite search with an `offset` and no `limit` raised a syntax error.**
  SQLite accepts `OFFSET` only after a `LIMIT`, and none was written. It now
  writes `LIMIT -1`, SQLite's "no limit", for both `Query` and
  `ComplexQuery`.

- **`bulk_embed_and_store` on a database reported a record written when it
  was not.** Both lanes (`BulkEmbedMixin`, `AsyncBulkEmbedMixin`) checked
  `exists()` and then called `update()`, ignoring the `False` that `update()`
  returns for a record that has gone. A record deleted between the two calls
  was left unwritten and still listed in the returned ids. The lanes now call
  `upsert()`, which acts on that answer, and which a backend may implement
  atomically.

  **A subclass that watches writes by overriding `update()` alone may stop
  seeing these.** The memory, file and Elasticsearch backends, and the async
  S3 and PostgreSQL ones, write an unconditional `upsert()` directly rather
  than through `update()`. Override `upsert()` as well.

- **The abstract `bulk_embed_and_store` declarations did not match the
  methods behind them.** `SyncVectorOperationsMixin` and
  `AsyncVectorOperationsMixin` omitted `field_separator`, which both concrete
  lanes take, and the async declaration typed `embedding_fn` as sync-only
  where the lane accepts an async one.

- **A failed `SemanticIndex.build()` reported fewer items written than the
  store held.** It counted its own writes of `BUILD_BATCH_SIZE` items, but the
  store commits each write in slices of its own `batch_size`, so a write that
  raised had usually committed part of itself already. A build of 250 items
  failing on the 221st reported `written == 0` over a store holding 200; one of
  1250 failing on the 1121st reported 1000 over a store holding 1100. The count
  now comes from the store's report of each commit. The message also said the
  partial batch in hand "was never sent", which was false whenever the store
  had failed rather than the source.

- **`MultiFieldSource` takes a non-empty sequence of field names and refuses
  anything else** with `ValidationError`. Each of these built a source that
  composed nothing, or failed with a bare `TypeError`:
  - **a bare string**: `MultiFieldSource(db, "title")` built a source over the
    fields `t, i, t, l, e`, and every row composed empty text. `"a,b"` is now
    refused as a bare string rather than as a field name holding a comma;
  - **a generator**: the constructor's comma check used it up, so
    `source_field` was `""`, every row composed nothing, and an index built
    over the source wrote no rows and raised nothing;
  - **a set or a mapping**: the fields set the order a text is composed in,
    and neither has an order to give;
  - **a member that is not a string**: `fields=[5]` raised a bare `TypeError`;
  - **no fields at all**: `fields=[]` built, and every row composed empty text.

  **Migration:** pass a list or a tuple of names, in order: `["title"]`.

- **`dataknobs-data[postgres]` installs from wheels.** The extra required the
  `psycopg2` distribution, which is an sdist on macOS and Linux and builds only
  where `pg_config` is on the path, so the install failed on a machine without
  the PostgreSQL client headers. It now requires `psycopg2-binary>=2.9.10`, the
  same module from wheels, at the floor `dataknobs-utils` already requires.
  `dataknobs-utils` has always installed that binary as a base dependency, so an
  environment that did build the sdist held two distributions of one module;
  now it holds one. `asyncpg` is unchanged.

- **A semantic index built over `AliasSource` records a source field on every
  row.** It recorded `None`, which is the value a row written through the raw
  vector door also reads, so an `index:` block with `aliases: true` wrote rows
  indistinguishable from any other caller's. `SemanticIndex.build()` now
  writes an item's own `IndexItem.source_field` into that row's metadata, the
  store's per-row route, when the item sets one. That takes precedence over a
  `source_field` the item's metadata inherited, which in turn takes
  precedence over the source's answer. A canonical row reads the leaf's
  answer, such as `"name,description"`, and a surface-form row reads the
  alias key, with its text among that key's values.

- **`RecordFieldSource` and `MultiFieldSource` refuse a field name holding a
  comma** with `ValidationError` at construction. Each writes its field
  names, comma-joined, into the rows' `source_field`, and that key's reader
  splits on commas, so a name like `"name,alias"` was read back as two fields
  no record carries. Both sources are built only from Python, so no
  configuration is affected. To migrate, rename the record field.

- **An `IN` or `NOT_IN` filter answers the same on every SQL backend as it does
  in memory.** The SQL backends rendered the list verbatim, and the memory
  matcher is the contract they now follow:

  | Filter | Used to | Now, on SQLite, DuckDB and PostgreSQL |
  |---|---|---|
  | `IN []` | a syntax error on Postgres and DuckDB | matches nothing |
  | `NOT_IN []` | a syntax error on Postgres and DuckDB; on SQLite, every record, including those with no value | every record whose field has a value |
  | `NOT_IN [None, "green"]` | nothing, on every SQL backend | every record with a value other than `"green"` |
  | `IN [None, 5]` over a numeric field | Postgres: `operator does not exist: text = integer` | the records whose value is `5` |

  A `None` member never matches a record, so it is left out of the list a
  backend is sent. `NOT_IN` selects only records whose field has a value, as
  `NEQ` does. `Filter`'s value and equality are unchanged: a `None` member is
  ignored where the filter is evaluated, not removed from it. Elasticsearch is
  not covered by this change: its `NOT_IN` still matches a document that lacks
  the field, as each of its negations does.

- **An `IN` or `NOT_IN` filter whose value is a set or `dict.keys()` answers
  for a field holding a list or an object.** The memory matcher, which the
  memory, file and S3 backends filter through, raised
  `TypeError: unhashable type: 'list'` for such a record, while every SQL
  backend answered. It now answers as a list of the same members does: the
  field's value is not one of them.

- **`Filter.to_dict()` writes a set or `dict.keys()` membership value as a
  list**, so a `Query` or `ComplexQuery` holding one serialises to JSON.
  `json.dumps` used to refuse it. A list or tuple value is written as given.

- **A `Filter` whose value is a `bytearray` hashes**, equal to the same filter
  holding `bytes`. It used to raise `TypeError: unhashable type: 'bytearray'`.

- **An ontology registry refuses a `resolver:` or `index:` section that is not
  a mapping, by name.** `OntologyRegistry` checks a section's keys before
  anything else reads it, and that check read the keys of whatever it was
  handed: `resolver: [{kind: exact}]` escaped as a bare `TypeError`, and
  `index: "memory"` was refused for "declaring" its own letters as keys. Both
  now raise `ValidationError` saying the section must be a mapping. Unread keys
  of mixed types (a YAML `1:` beside `foo:`) are named as strings rather than
  escaping as a `TypeError` from sorting them. The schema reader now reads a
  field's `type:` through `dataknobs-common`'s `FieldType.lookup`, which the
  ontology loader also calls; what it accepts is unchanged. The registry's
  own reader of the rung kinds a document writes takes a tuple `rungs:` as the
  loader now does, so the two record-binding refusals that ask it (a rung
  reading surface forms over a binding with no `surface_forms:`, and a
  scanning rung with no `longest_form_tokens:`) fire for a tuple composition
  instead of being skipped.

- **A record binding's `entity_projection.type: {const: ...}` must name an
  entity type the document declares.** It is the ninth member of the
  reference family `build_ontology` refuses eight of, and the one that cannot
  live beside them: `entity_projection:` is this package's schema and
  `dataknobs_common` has no notion of it, so the rule travels and the reading
  stays here. It is also the member with the worst consequence -- an
  `entities:` row whose `type:` names nothing mistypes one entity, while a
  projection's `const:` types **every row of the table**, so an index
  enumerating the vocabulary by type silently finds none of them. The refusal
  names the binding, the type it declared, and what the document does
  declare. The guard the other eight carry applies here too: an empty
  `entity_types:` is no schema rather than an empty one, and a document
  declaring `imports:` is exempt as it is from the other eight, so a document
  binding a live table while leaving its type vocabulary elsewhere is
  unaffected.

- **A vector store now accepts every distance-metric spelling the enum
  publishes.** `VectorStore._setup` parsed a configured metric with
  `DistanceMetric(...)`, which knows member values only, so six of the twelve
  published spellings -- `cos`, `manhattan`, `euclidean_distance`,
  `cosine_similarity`, `l1_distance`, `ip` -- raised at this door while being
  accepted at every other one. It resolves through the enum and settles on the
  canonical member, which is what the database vector lane already did.

- **`ChromaVectorStore` refuses a metric chromadb cannot serve instead of
  answering cosine.** Its metric map ended in a cosine default over a table
  with no `L1` entry, so a store configured for Manhattan distance reported
  `DistanceMetric.L1` and built and queried a **cosine** `hnsw:space`, with no
  error and no log line. chromadb validates `hnsw:space` against
  `l2|cosine|ip`, so there is no arm to add: the fix is a refusal at
  construction, which is what the sibling Elasticsearch door already does.

- **`OntologyRegistry` can open a vector store.** Its connect-or-close helper
  called `resource.connect()` outright, and a `VectorStore` spells that step
  `initialize()` and has no `connect` at all -- so the helper raised
  `AttributeError` on the first store it was handed. It probes by member
  presence now, as the matching close helper already did.

- **`FaissVectorStore` refuses a metric FAISS cannot serve here instead of
  building an L2 index and calling it something else.** `_faiss_metric` ended
  in a bare `return faiss.METRIC_L2`, so a store configured for `l1` built an
  `IndexFlatL2` while `store.metric` reported `L1` -- the chroma defect, in the
  same directory, in the lane the metric sweep declared it was covering.
  `_score_from_raw` compounded it: with no `L1` arm the raw L2 **distance** came
  back as the similarity score, so lower was better while every reader above a
  store, and every `threshold` filter, reads higher as better. FAISS defines
  `METRIC_L1`, but the index builder branches only inner-product against
  `IndexFlatL2`, so a refusal at construction is the honest fix rather than a
  table entry nothing would honour. Widened reach made it worse: the metric
  door now accepts `manhattan` and `l1_distance` as well as `l1`.

- **`build_script_score_query` is keyed on the metric family and refuses `L1`.**
  The mapping door (`get_similarity_for_metric`) was fixed to do this and its
  query-side twin was not, so it still branched on the **member** and ended in
  `else: # Default to cosine`. `DistanceMetric.L2` -- which is what a consumer
  configuring `metric="l2"` holds -- built an `l2_norm` mapping at one door and
  was queried with `cosineSimilarity` at the other, with nothing reporting that
  the pair disagreed about the same field. It also accepts any published
  spelling now, as its twin does.

- **`MultiFieldSource.source_field` is spelled the way its reader parses it.**
  The key has an established grammar -- written `",".join(text_fields)` and read
  back with `.split(",")`, and used in the store lane as a record field name --
  and this composed it with the *display* separator, so `"title — summary"` went
  into a key that is neither. It also tied the key's encoding to a cosmetic
  choice: restyling the text rewrote it. Comma-joined now, independent of
  `join`. The same fix landed on the ontology adapter's `source_field`.

- **`RecordFieldSource` and `MultiFieldSource` hash by identity.** Frozen with
  equality left on, both claimed `Hashable` and raised at the call --
  `MultiFieldSource` declares `fields: Sequence[str]` and every example passes a
  list, and `RecordFieldSource` has the same shape through `Query`, which holds
  `filters: list[Filter]`. That is the one combination worse than never claiming
  the capability, because the check is how a caller is supposed to ask. The
  three pure sources in `dataknobs-common` already carried `eq=False`; these are
  the half of the family that did not get it.

- **`SemanticIndexSource` applies the `score_threshold` it documents.** Written
  `score_threshold or None`, the parameter turned the filter **off** for exactly
  one value -- `0.0`, which is both the documented default and a meaningful cut,
  since cosine similarity runs to `-1` and zero means *drop anything pointing
  the wrong way*. A caller who said nothing got the opposite of what the
  signature says they asked for.

- **A `SemanticIndex.build()` that fails partway says how far it got.** The
  docstring promised an all-or-nothing build -- *"what the source streams now is
  what the store holds after"* -- and batches are written as they fill, so a
  raise from the embedder or the store left earlier batches committed with the
  count in a local and nothing on the exception. A caller could not tell a store
  holding nothing from one holding most of the corpus, and the two want opposite
  responses. It now raises `OperationError` with `context["written"]`, chaining
  the original failure, and the docstring states the partial-write semantics.
  `build()`'s return is documented as items handed to the store rather than rows
  written, which a decorator that emits several items per id makes observable.

  **It also closes the stream it opened.** Every exit from the build loop but
  the last one left the source's generator suspended, so whatever the source
  was holding was still held while the caller decided what to do about the
  failure, and whatever the source reports at its close arrived after the
  caller had moved on. Both are real: `RecordFieldSource` over PostgreSQL
  yields from inside an acquired pool connection and an open transaction, and
  `EntitySourceIndexSource` reports an all-empty stream from a `finally`. The
  read is driven under `aclosing_iter` now.

- **`RecordFieldSource` and `MultiFieldSource` close the read they opened.**
  The same defect one frame down, and the frame that actually holds the
  backend's resource: a bare `async for` over `stream_read` leaves it
  suspended when the source is closed, so the connection and its open
  transaction -- or, on Elasticsearch, a scroll cleared in a `finally` -- are
  released when the interpreter finalizes the generator rather than when the
  build that opened it gave up. Closing at the build only reaches the
  database if the source closes in turn.

- **A declared `embedder:` beside an injected one is refused.** The block read
  `block["embedder"]` only when nothing was injected, so with an embedder in
  hand the document's section was never read, compared or logged -- a YAML
  naming one model and a process injecting another indexed under the injected
  one, recorded it on every row, and left the staleness contract
  self-consistent while the document was untrue.

- **Nothing that can be refused before the store opens is refused after it.**
  The comment above the embedder refusal promises that a document which cannot
  build an index leaves no opened store behind, and two refusals ran after the
  open: the source the document configures and the spelling of `metric:`. Both
  moved ahead of it. The one check that cannot move is the metric *claim*, which
  is a comparison against the store's own metric.

- **Every `index:` refusal raises `ValidationError`.** A misspelled `metric:`
  reached `DistanceMetric.resolve` and a disagreeing one reached the index's own
  claim check, and both escaped as bare `ValueError`s past a docstring naming
  only `ValidationError` -- so a caller catching what was documented caught
  neither. What is being refused in each case is a document.


- **A vector field name no longer reaches SQL unvalidated.**
  `get_vector_count_sql` interpolated it straight into a SQL *string literal*
  — `WHERE data ? '{field_name}'` — where `quote_ident` does not apply and
  `validate_field_name` is the check that does. It had one caller; this
  release gave it two more on `SyncPostgresDatabase`, and in
  `get_vector_index_stats` nothing else validates and the whole body is
  wrapped in `except Exception`, so a statement that ran and a statement that
  failed were reported identically. Both it and `get_index_check_sql` — whose
  arguments are bound, so it was never exposed — validate now.

- **A record whose vector field holds `null` no longer breaks the search.**
  `WHERE data ? 'embedding'` is a key-*presence* test and `record_to_json`
  writes `{"embedding": null}` for a record carrying `None`. The async twin's
  predicate used to be `WHERE vector_<field> IS NOT NULL`, which a column type
  makes total; moving both twins onto the `data` column lost that. Such a row
  yields `distance = NULL`, sorts last, and so surfaces only when the corpus
  holds fewer than `k` real vectors — at which point `float(None)` fails the
  whole search rather than the one row. A non-vector string under the key
  failed it inside Postgres instead. Both searches and both hybrid arms now
  require `jsonb_typeof` to be `array` or `object`.

- **Each arm of the native Postgres hybrid search orders itself before it
  truncates.** Both CTEs computed a `ROW_NUMBER()` over the whole set and then
  took a bare `LIMIT fetch_k`, so the ranks were right and the rows they were
  attached to were an arbitrary sample. It was masked while the vector arm
  read the `vector_<field>` column only three of fourteen write paths filled —
  usually fewer rows than `fetch_k`, so the `LIMIT` never bound. Reading the
  column every write path fills is what made it reachable.

- **`hybrid_search`'s `filter` reaches the native path.** It was declared,
  never consulted, and the parameter list was built as `[text, vector, field]`
  and stopped — so a filtered hybrid search read the whole table and reported
  no error, while the client-side fallback one branch above it applied the
  filter correctly. The same call answered differently depending on a fusion
  strategy the caller may not have set. It is applied to both arms.

- **`_compute_similarity` scores every metric.** It branched on the member
  rather than the family, so `DistanceMetric.L2` and `INNER_PRODUCT` fell into
  its `else` and raised `Unsupported metric` — and it is what
  `PythonVectorSearchMixin` calls for all eight backends with no native k-NN,
  on every search. A database configured `vector_metric="l2"`, a member value
  the config parser accepts without a warning, could not run a search at all.
  `L1` is computed rather than refused; only the absence of a branch made the
  Manhattan distance unavailable.

- **A configured metric accepts every spelling the enum publishes.**
  `_apply_vector_config` used `DistanceMetric(name.lower())`, which knows only
  member values, so six of the eight names `get_aliases()` publishes reached
  its fallback and were configured as cosine under a warning calling them
  invalid — `vector_metric: "manhattan"` was a documented setting that
  silently did something else.

- **`include_source` no longer reports text the vector was not made from.**
  `derive_source_text` reproduced the assembly from the record's *current*
  field values, which is the embedded text only while nothing has edited the
  record since. Updating a title without re-embedding returned a `source_text`
  that provably was not embedded, with no signal — the one failure the
  parameter exists to prevent, since the id round-trip it replaced would have
  read the same current values. `content_hash_metadata` writes the digest of
  the embedded text onto the same dict as the field list, so the check costs
  no query; a record that has moved on now yields `None`, which is what the
  function already returned for "the record does not say". A vector carrying
  no digest is still assembled, so nothing written before the digest existed
  loses the feature.

- **`_vector_search` on `AsyncPostgresDatabase` no longer rewrites
  placeholders it does not have.** The class builds its query builder without
  a `param_style`, which defaults to numeric, so the filter clause already
  carried `$3`, `$4`, … and a loop replacing `%s` was a no-op — under a
  comment asserting the opposite.

- **Both Elasticsearch twins ask for the source the same way.** One passed
  `source=True` and the other `_source=True`. Both reach the transport,
  because elasticsearch-py rewrites body-field aliases before dispatch, so no
  runtime check could tell them apart — but only `source` is a parameter of
  `search`, and `_source` is a `call-arg` error wherever the client is typed.

- **A search asking for dot product or L1 is no longer answered in cosine
  distances.** `get_vector_operator` mapped five spellings and returned the
  cosine operator for everything else, and `DistanceMetric.DOT_PRODUCT` and
  `DistanceMetric.L1` were not among the five — so both were silently ranked
  by cosine, with no error and no log line. `INNER_PRODUCT` *was* mapped, so
  the two spellings of one metric answered differently, and the same method
  contradicted itself: its score conversion twenty lines below knew
  `dot_product` names the inner-product metric. `PgVectorStore` carried the
  same fallback twice more, in its operator-class and distance-operator
  chains, so `DistanceMetric.L1` was cosine there too. Eight sites read a
  metric across the package — two choosing an operator, two an index operator
  class, four converting a distance to a score — and none knew all six
  members. They are now three functions keyed on `canonical()`, which has
  four keys and covers all six.

- **The two Postgres backends store and search vectors in the same place, and
  every write path is visible to both.** The async twin searched a dedicated
  `vector_<field>` pgvector column; the sync twin extracted the vector from
  the JSON `data` column. Each was internally consistent, so the divergence
  only showed when one wrote and the other read. The column was the narrower
  of the two: it was filled by three of the fourteen write paths across the two
  classes — `create`, `update` and `upsert` on the async twin — so
  `create_batch` and `upsert_batch` produced records **that twin's own
  `vector_search` could not find**, and a corpus written by the sync twin was
  invisible to the async one entirely: `UndefinedColumnError` where no async
  single-write had ever created the column, and an empty result list with no
  error where one had. Both twins read `data` now, which every write path
  fills, so no backfill is needed and no row is orphaned.

- **The index `create_vector_index` builds is one the search can use.** It
  built its index over `(data->'embedding'->>'value')::vector(n)` while both
  searches asked a `CASE` expression that also tolerates a bare array. A
  pgvector expression index serves only a query whose expression matches
  exactly, so the one implementation of index creation produced an index no
  query could reach — measured with `EXPLAIN` and sequential scans disabled,
  the planner fell back to a sequential scan rather than use it. Both now come
  from `build_vector_value_expression`.

- **Both Postgres twins score a hit the same way.** Each carried its own
  distance-to-score conversion and they disagreed: for cosine the sync twin
  returned `1 - distance` — the cosine similarity, and the number the ten
  Python-path backends return — and the async twin returned
  `1 - min(distance, 2) / 2`. Two numbers for one corpus and one query, which
  nothing compared until `score_threshold` arrived to compare either against a
  constant. `distance_to_score` is now the only conversion.

- **`AsyncPostgresDatabase.hybrid_search` contributes a vector half for every
  record.** Its native-strategy CTE read the same `vector_<field>` column, so
  a batch-written or sync-written corpus matched nothing there and the search
  silently degraded to its text half. It also hardcoded `1.0 - distance` as
  the vector score — the cosine formula, applied whichever metric the caller
  asked for.

- **`score_threshold` drops the hits it says it drops.** It was declared on
  both vector mixins and implemented on two of the twelve backends. Eight
  swallowed it into `**kwargs` and two raised `TypeError`. On
  `AsyncMemoryDatabase`, three records scoring 1.0, 0.994 and 0.0 all came
  back from `vector_search(q, k=10, score_threshold=0.99)` — the same three,
  in the same order, as the call with no threshold. It is now applied once,
  in the mixin, for every backend. It is a **post-filter**: a call carrying a
  threshold may return fewer than `k` results, which is what the Elasticsearch
  implementation always did and is now the stated contract. Pushing the
  threshold into the query itself remains available to a backend and needs no
  further break.

- **`include_source` populates `VectorSearchResult.source_text`, and both
  Elasticsearch backends stop returning an empty list when it is `False`.**
  The parameter had no working implementation anywhere. `record` is a required
  field, so a hit without one cannot be constructed — which is why both
  Elasticsearch twins forwarded `include_source` straight into the client's
  source parameter (spelled `source` on one twin and `_source` on the other),
  found `_doc_to_record` had nothing to read, and skipped every hit.
  The knob never decided whether the record comes back; it decides whether the
  text the vector was made from is assembled onto the result. That assembly
  needs no query and no id round-trip: the vector field already stores its
  ordered source-field list and separator, and `derive_source_text` reads them
  back. A vector written before those descriptions existed yields `None`.

- **Three index methods on `AsyncPostgresDatabase` accept the call the mixin
  declares.** `drop_vector_index()` and `get_vector_index_stats()` made
  `vector_field` required where the mixin defaults it, and
  `create_vector_index()` made both `vector_field` and `dimensions` required —
  so a call written against the mixin raised `TypeError` on Postgres and
  answered everywhere else. pgvector does still need the dimensions to build
  an index; that is now a `ValueError` naming the reason rather than a
  signature that turns the caller away.


- **`enable_vector_support()` on both Postgres backends says the database is
  not connected, instead of answering as though it had looked.** Every other
  public method on these classes refuses an unconnected database with
  `RuntimeError: Database not connected. Call connect() first.` This one
  reached `_detect_vector_support()` without a check on either side, and each
  twin then failed in its own way. The async twin dereferenced the absent pool
  — `AttributeError: 'NoneType' object has no attribute 'acquire'`, naming
  neither the class nor the missing `connect()`. The sync twin caught that same
  dereference in the `except Exception` that exists so a database genuinely
  lacking pgvector can answer `False`, logged it as "Could not install pgvector
  extension", and returned `False` — reporting no vector support for a database
  whose extensions it never read. A missing extension is still `False`; a
  missing connection now raises on both.

  Every acquire in `AsyncPostgresDatabase` reaches the pool through one
  accessor, `_require_pool()`, which is what makes that invariant checkable:
  `_check_async_connection` tests the pool through `getattr(self, "_pool",
  None)` on a mixin that never declares it, so no narrowing reached the use
  sites and a site that checked was indistinguishable from one that did not.

- **`stream_read` on both Postgres backends accepts the nested field names
  `search` accepts.** Each twin pre-flighted its filter fields against
  `validate_field_name`, which reads a field as one SQL identifier and so
  rejects any dot in it. The builder those methods now call reads a dot as a
  JSON *path separator* and validates each segment. So one backend answered
  one `Query` two ways: `search(Query(filters=[Filter("metadata.work_order_id",
  EQ, "W-1")]))` returned rows through `metadata->>'work_order_id'`, and
  `stream_read` over the same `Query` raised `ValueError`. No other backend's
  `stream_read` validated at all, so the same field streamed on SQLite and
  DuckDB and raised on Postgres.

  The grammar is now one function — `validate_field_path` in `sql_base` —
  called both by `SQLQueryBuilder._build_json_field_expr` at the point of
  interpolation and by the two `stream_read` twins, which still pre-flight it
  so a malformed field is refused before a connection is acquired. Field names
  that are unsafe in a JSONB key position are refused exactly as before;
  `validate_field_name` keeps the single-segment positions that have no path
  to parse (`get_vector_extraction_sql`, `_build_text_field_concat`).

- **`stream_read` on both Postgres backends applies the filters it was
  given.** Each twin open-coded its own WHERE construction and emitted a
  clause only for `Operator.EQ`, so every other operator was dropped in
  silence and a caller who swapped `search` for `stream_read` to bound
  memory got back rows it had filtered out. The async twin carried a second,
  louder half: its placeholder counter advanced once per *filter* while its
  argument list grew only for EQ, so one non-EQ filter ahead of an EQ one
  shifted every later placeholder past its argument and the SQL named a `$N`
  nothing had bound.

  Both now route through `SQLQueryBuilder.build_where_clause` — the builder
  each class already held and `search` already used, which is why the two
  doors disagreed at all. `search` and `stream_read` over one `Query` now
  return the same rows. Verified against a real server.

- **The user-state store connects the database it builds.** `close()`
  released the backing handle when the store owned it; nothing opened it.
  Every existing test names `backend: "memory"`, where `connect()` is a
  no-op — so the gap cost nothing there and every backend that *has* a
  connection raised *Database not connected* on first use. Both twins now
  open what they own, and both still leave an injected handle alone, which
  is the boundary the teardown half already respected.

- **`AsyncDatabase.from_backend` resolves and builds off the event loop.**
  Resolving a backend name imports its implementation through
  `PluginRegistry`'s `on_first_access` hook, which reads the module off
  disk, and a file backend's config normalizes a path as it is built — both
  ran on the caller's loop, stalling every other task on it. The
  synchronous work moves into `asyncio.to_thread`, which is what
  `OntologyRegistry._database_handle` already does with the same resolution.
  A refusal for an unrecognised backend still surfaces unchanged.

- **A failed batch insert is no longer reported as a success when
  `error_handling="raise"`.** `BatchOperations.bulk_insert_dataframe` retries a
  failed `create_batch` one row at a time — which is what identifies *which*
  rows are bad, and is unchanged — but it re-raised only if a **row** then
  failed too. A backend whose batch write refuses while its individual writes
  succeed (a batch size limit, a transient, a timed-out batch) therefore
  reported every row inserted and raised nothing, having been asked by default
  to stop. The row-by-row retry still runs and still writes the rows; what is
  new is that a batch failure every row survives is raised under `"raise"` and
  recorded under `"log"` instead of vanishing. `"skip"` is unchanged. Callers
  that relied on the batch error being absorbed should pass
  `error_handling="log"`, which is what that now says.

- **`ConversionOptions.metadata_strategy` now selects where the metadata
  goes.** The option names four placements and `records_to_dataframe` never
  read it, so all four answered the same frame: the record fields as columns
  and the metadata nowhere. The placements were implemented in
  `MetadataHandler`, which the converter did not call. It now does, in both
  directions. **`ATTRS` is the declared default, so a caller who never set the
  option sees a change**: `records_to_dataframe` populates `df.attrs` where it
  previously left it empty. `COLUMNS` writes the prefixed columns it always
  documented, and `dataframe_to_records` reads those back as metadata rather
  than returning them as ordinary fields; a `MULTI_INDEX` frame's column
  labels are flattened on the way back, so field names return as names rather
  than as `(name, type)` tuples. `validate_conversion` takes the prefix it
  filters from `MetadataConfig` instead of repeating `_meta_` literally, so a
  changed `metadata_prefix` is reflected there too.


- **A copied `VectorField` is still a `VectorField`.** `Field.copy()`
  reconstructed a plain `Field`, dropping `dimensions`, `source_field`,
  `model_name` and `model_version`. `Record.copy(deep=True)` had hidden this
  by rebuilding a `VectorField` by hand, so the loss only showed on a direct
  `field.copy()`. The base is fixed and the hand-rolled branch is gone.

- **`ChromaVectorStore.search_documents` declares that a hit may have no
  document.** A row written by `add_vectors` has always come back with `None` in
  the document position, while the return type promised `str`. The type is now
  `str | None`; what is returned has not changed.

### Licensing

- **Relicensed from MIT to Apache-2.0.** This version and every later version
  of `dataknobs-data` is licensed under the Apache License, Version 2.0. **All
  previously released versions remain under the MIT License**, on the terms
  under which they were published — the change is not retroactive, and the MIT
  text is preserved in `LICENSES/MIT-historical.txt`. Distributions now ship
  `LICENSE` and `NOTICE`, the package metadata declares
  `License-Expression: Apache-2.0`, and every shipped source file carries an
  SPDX `Apache-2.0` header. Building the package now requires
  `hatchling>=1.27`, which is where that metadata became expressible.

### Security

- Bumped minimum `black` requirement in the `dev` extra from `>=26.3.1` to
  `>=26.10.1` to exclude versions affected by GHSA-cg8m-r9f2-5wm2 /
  CVE-2026-114134 (CVSS 8.7). Black's bundled GitHub Action installs whatever
  version `tool.black.required-version` names in `pyproject.toml` without
  validating it, so a crafted value runs untrusted code in the victim
  repository's workflow. Not reachable from this package, since no workflow
  here uses the Black action, but the `dev` extra ships the dependency to
  consumers. Surfaced by the floor-resolve audit (`bin/audit-floor.sh`).

- **Four `chromadb` advisories are accepted rather than fixed,** and the
  acceptance is now recorded where the scanner reads it, in the root
  `osv-scanner.toml`, with an expiry of 2027-01-25:
  GHSA-f4j7-r4q5-qw2c / PYSEC-2026-311 / CVE-2026-45829 (CVSS 10.0, public
  proof of concept: pre-auth code injection via the server's collections
  endpoint), GHSA-36p7-vc44-83pf / CVE-2026-45833 (CVSS 9.4, code injection via
  a malicious model repository with `trust_remote_code` on the collections
  endpoint), GHSA-2wm9-hf6c-p5cr / CVE-2026-45830 (CVSS 8.8, missing
  authorization lets any authenticated user read or write any tenant's
  collection) and GHSA-xph7-9rjv-w5fr / CVE-2026-45831 (CVSS 8.8,
  `SimpleRBACAuthorizationProvider` never checks which tenant, database or
  collection a permission applies to).

  No floor bump can clear any of them: all four affect every release through
  1.5.9, which is still the latest. Each requires the Chroma server's HTTP API
  and its tenant/RBAC layer, whereas `ChromaVectorStore` constructs only
  `chromadb.PersistentClient` and `chromadb.Client`, and `HttpClient` appears
  nowhere in this workspace. The `>=1.0.0` floor and its inline rationale are
  unchanged. Once the expiry passes, the audit reports the advisories again
  for re-triage.

- **Four `orjson` advisories are accepted rather than fixed,** in the root
  `osv-scanner.toml`, with an expiry of 2027-01-25: GHSA-8w9h-qcf8-jg86 /
  CVE-2026-111182 (`loads()` can substitute one object key for another),
  GHSA-gxwc-9pfr-x84p / CVE-2026-111186 and GHSA-x24x-6cph-g679 /
  CVE-2026-120506 (`dumps()` heap overflows) and GHSA-xx49-6mph-j9xm /
  CVE-2026-111189 (`loads()` use-after-free on a released `memoryview`). All
  four affect 3.13.0, the latest release, so no floor bump can clear them.

  `orjson` arrives through `chromadb`, in the `chroma`, `vector` and `all`
  extras. `chromadb` calls it only from its HTTP client and server code, which
  `ChromaVectorStore` does not reach. **If your own code calls `orjson`, or
  enables it in another library, these extras install an affected version** and
  this acceptance does not cover you.

## v0.11.0 - 2026-09-02

### Added

- **The vector stores advertise their capabilities, and the guarded methods
  are reachable through the abstraction.** `VectorStore` implements
  `CapabilityContract`, so a consumer asks
  `store.supports(Capability.VECTOR_PERSIST)` rather than reaching a
  backend-only method through an `isinstance` downcast — which forfeits the
  portability the abstraction exists for. `save()`, `load()` and
  `create_index()` are declared on `VectorStore` itself so that the answer can
  be *acted on* without that downcast; a backend without the capability raises
  `CapabilityNotSupportedError`, following `AsyncDatabase.begin_transaction`,
  instead of the `AttributeError` a missing method used to raise.

  `PgVectorStore` advertises `VECTOR_INDEX_TUNING`; `ChromaVectorStore`
  advertises `VECTOR_DOCUMENT_API` for its server-side-embedding
  `add_documents` / `search_documents` (the *portable* text path is
  `bulk_embed_and_store`, which every backend has and which records the model
  identity each row was written with); `MemoryVectorStore` and
  `FaissVectorStore` advertise `VECTOR_PERSIST`, **per instance and only when
  a `persist_path` is configured** — a store built without a path persists
  exactly as much as a server-backed store does. New doc:
  `docs/vector-store-capabilities.md`, whose matrix is rebuilt from the
  classes by a test rather than maintained by hand.

- **`TextEmbedder`** in `dataknobs_data.vector` — the one shape for "turn text
  into vectors". Batch-only, async-only, returns `list[list[float]]`, and
  carries `dimensions` and `model_id`. Eight mutually incompatible spellings of
  that concept were in use across this package, varying on arity, synchrony,
  return type and whether they were typed at all, and none of them matched what
  `AsyncLLMProvider.embed` returns — so every consumer wiring a provider to a
  vector path wrote its own adapter, differently at each of 25 call sites.
  `dataknobs-llm` ships `LLMProviderEmbedder` and `create_text_embedder`, which
  satisfy the protocol structurally: the protocol lives here because `data`
  cannot import `llm`.

- **`embedder=` on the vector write paths.** `VectorStore.bulk_embed_and_store`,
  both `bulk_embed_and_store` abstracts, `AsyncBulkEmbedMixin`,
  `VectorSyncMixin.sync_vectors_with_text` and the async Postgres backend all
  take a keyword-only `embedder` alongside their existing `embedding_fn`.
  Passing one defaults `model_name` to the embedder's own `model_id`, which is
  the point: `model_name` and `embedding_fn` were independent parameters, so
  nothing stopped a caller naming one model while embedding with another — and
  the name is the staleness key, so the mismatch surfaced only when a later
  reader trusted it.

- **`VectorTextSynchronizer` compares `model_name`**, under the new
  `SyncConfig.track_model_name` (default on). It previously decided currency on
  `model_version` alone, which the embedder path never sets — so `model_name`
  was written by two sites and compared by none, and swapping embedders left
  every vector from the old model reported current forever. The `embedder=`
  parameter above defaults the key; this is the half that reads it. A stored
  `None` is not a mismatch, so a corpus that predates the seam is not
  re-embedded on upgrade. Both the `VectorField` and plain-value lanes compare
  it, kept in step deliberately: the version check diverged across those two
  lanes once already.

- **`embedder=` on the four long-running embedding paths** —
  `VectorTextSynchronizer`, `VectorMigration`, `IncrementalVectorizer` and
  `DedupChecker` (plus the two `from_config` classmethods). These were the
  classes the adoption pass left behind, and they are the ones where an
  embedder helps most: each embeds a corpus over time rather than a request at
  a time, so a caller holding one had to unwrap it into a callable and throw
  away the identity that travels with it.

  `VectorTextSynchronizer` is the case that closes a loop rather than adding a
  convenience. It *writes* `model_name` and it *reads* it back in
  `_has_current_vector`, so before this a caller with an embedder had to name
  the model twice — once by passing `embed`, once by passing `model_name=` —
  with nothing checking the two agreed. Passing `embedder=` names it once.

  Two behaviours worth knowing. `VectorTextSynchronizer` and
  `IncrementalVectorizer` now **raise at construction** when given neither
  source or both: they exist only to embed, and finding that out on the first
  record means failing after a query, a batch and a partial write.
  `VectorMigration` and `DedupChecker` permit **neither**, because adding a
  schema field and exact-hash matching are useful without embedding at all;
  they still refuse *both*, and demand a source where a vector is produced.

- **`default_model_name`** (`dataknobs_data.vector`) — "what the caller said,
  else what the embedder is", which four sites now share instead of each
  writing the same two lines. `require_embedding_source` gains
  `allow_neither=` for the two classes above whose embedding is optional; the
  conflict is still refused there, since two sources are a mistake wherever
  they are supplied.

- **`call_embedding_fn_batch`** (`dataknobs_data.vector`) — the batch sibling of
  `call_embedding_fn`, over a shared resolver both now use. See **Fixed** below
  for the two defects that shared resolver closes.

- **`BatchVectors`** (`dataknobs_data.vector`) — `np.ndarray | list[list[float]]`,
  what a batch embedding callable may return. The `embedding_fn` parameters
  previously said `np.ndarray` alone, which understated them: those sites hand
  the result to `pair_records_with_vectors`, which requires only "something
  indexable and sized", so the list arm was always accepted at runtime. Saying
  so is what lets a `SyncTextEmbedder`'s `embed` be passed to them under a type
  checker rather than only at runtime. Named rather than inlined because
  `AsyncBulkEmbedMixin` and `AsyncVectorOperationsMixin` are mixed into the same
  four backends and must agree on it.

- **`CachedEmbedder`** and the narrow `VectorCache` port it takes. The key is
  `(model_id, text)`; a cache keyed on text alone does not fail loudly after a
  model swap, it *succeeds* and hands back vectors from a model no longer in
  use, in a vector space the new one knows nothing about. `dataknobs-llm`'s
  shipped `MemoryEmbeddingCache` and `SqliteEmbeddingCache` satisfy the port
  where they already are; nothing moved between packages.

- **`SyncTextEmbedder`** — how a synchronous site reaches an async embedder. It
  owns one `SyncLoopBridge`, so it is callable from plain sync code and from
  inside a running loop alike, and exposes `embed` / `embed_one`, which are the
  shapes `Query.near_text`, `VectorField.from_text` and the three synchronous
  `bulk_embed_and_store` lanes already declare. Those five signatures are
  therefore unchanged: they need no `embedder` parameter to reach the seam, and
  giving the protocol a synchronous twin so that they could would restore the
  second shape it exists to remove.

- **`embed_texts` / `embed_text` / `require_embedding_source`** — the choice
  between an embedder and a callable, written once. Passing neither raises, and
  so does passing both: resolving that by precedence means one of the two
  silently does not run and the caller cannot tell which.

- **`DeterministicEmbedder`** in `dataknobs_data.testing` — a published
  `TextEmbedder` for tests, stable across processes, with distinct texts landing
  near-orthogonal so a *ranking* can be asserted. It does not reuse the existing
  `text_embedding` helper, which draws every component from `[0, 1)` and is
  already documented as unusable for that.

- **`SyncVectorOperationsMixin` and `AsyncVectorOperationsMixin`** — one
  vector-operations mixin per lane, in `dataknobs_data.vector`.
  `VectorOperationsMixin` remains as a name for the async one, so an existing
  async backend that mixes it in is unaffected. Every backend now mixes in the
  lane it belongs to; see **Fixed** for what the single async mixin did on the
  sync side.

- **`coerce_operator` and `coerce_sort_order`** in `dataknobs_data`, the one
  reading of a filter operator or a sort order whatever spelling it arrives
  in. Exported because a backend or a consumer building a `Filter` by hand
  needs the same reading the fluent builder gets.

### Fixed

- **`ChromaVectorStore.search_documents` did not accept `include_timestamps`.**
  Its two siblings, `search` and `get_vectors`, gained the parameter and this
  one did not, so a caller asking a Chroma store for timestamped document hits
  got `TypeError` on an unexpected keyword argument. `search_documents` is
  Chroma's alone — no other backend embeds a query server-side — so it appears
  in no cross-backend parity fixture, which is how it kept the older signature
  while the methods around it moved. It now injects the configured timestamp
  keys on the same terms as `search`, after the post-filter and only when
  metadata was requested.

- **`VectorStore.search_similar_records` ran a synchronous `fetch_records` on
  the event loop.** The parameter's own docstring says "fetching by id is I/O,
  so an async database's fetcher is the ordinary shape here", and the dispatch
  used `run_callback` — the helper for a predicate or a per-record transform,
  which runs a synchronous callable inline. A consumer whose fetcher is backed
  by a `SyncDatabase` therefore stalled every other task on the loop for the
  whole fan-out, once per search. It now goes through `run_callback_off_loop`.
  The returned value was correct either way, which is why nothing caught it.

- **Fourteen dispatches called a consumer's callback without deciding whether
  the result needed awaiting.** An async callable invoked without `await`
  returns a coroutine: truthy, non-`None`, and either discarded or — where the
  callback's return value is used — substituted for it. Nothing raises on any
  of those paths. Two shapes, both present:

    - **Asked the wrong question.** `BatchProcessor.add`,
      `ChangeTracker.add_update_callback` and `ConnectionPool.close` branched on
      `asyncio.iscoroutinefunction`, which answers for *functions* and reports a
      callable object with an `async def __call__` as synchronous — and holding
      state is the ordinary reason to pass an object. `ChangeTracker` was the
      worst of the three: its synchronous arm is a thread offload, so the
      coroutine was dropped on a worker thread while `process_batch` counted the
      task as done.
    - **Asked nothing at all**, the commoner spelling by far, and invisible to
      any check keyed on `iscoroutinefunction`. Progress callbacks on
      `VectorMigration.run` / `.add_vectors_to_existing` /
      `.migrate_between_backends`, `VectorTextSynchronizer.sync_all` /
      `.bulk_sync` and `Migrator.migrate_async` were dropped silently. Three
      more used the discarded value: `migrate_between_backends`'s `transform_fn`
      stored the coroutine object as the migrated record,
      `AsyncDatabase.stream_transform` and `StreamProcessor.async_transform_stream`
      yielded it to the caller, and `StreamProcessor.async_filter_stream`'s
      predicate answered `True` unconditionally, because a coroutine is truthy —
      so that filter silently stopped filtering.

  Every one now goes through `run_callback` (see `dataknobs-common`), and the
  annotations say so: each of these parameters accepts an `Awaitable` return.
  `VectorStore.search_similar_records` gains the same widening for its
  `fetch_records`, which did not fail silently — iterating a coroutine raises —
  but refused the shape an async database's fetcher actually has.

  A workspace guard, `tests/test_async_callable_adoption.py`, reads the AST of
  every `async def` in `packages/data/src` and fails on either shape. It
  replaces a regex census that scanned one subpackage for one token, and so
  reported green over three unchecked dispatches in a file it was reading.

- **Semantic dedup could not tell "unrelated" from "different vector space".**
  `DedupChecker.register` held an embedder carrying a `model_id` and recorded
  none of it, so after a model swap `check()` scored the old vectors against
  the new ones and answered `recommendation="unique"` with an empty
  `similar_items` — indistinguishable from genuinely new content. It fails
  **open**: duplicates are admitted, and an admitted duplicate is silent by
  construction. `register` now records the model and `check` compares it,
  naming any disagreement on `DedupResult.mismatched_model_ids` and logging it
  at `WARNING`. Reporting rather than correcting: the scores are still the only
  answer available, but a caller can now tell they are meaningless. An absent
  key reads as *unknown* rather than stale, so neither an existing store nor the
  identity-less `embedding_fn` lane turns into a warning on upgrade.

  A cheaper detector was measured and rejected: an equal `content_hash` with a
  low similarity score is self-evident proof of two vector spaces and needs no
  stored key, but `check` returns on the exact-hash lane before the semantic
  pass runs, so it can never fire on the near-duplicate that is the real case.
  `MODEL_NAME_KEY` joins `CONTENT_HASH_KEY` in `vector/content.py`; the key had
  been spelled as a literal at each of its three sites.

- **Two write paths stored vectors that named no model.** A digest answers
  whether the *text* changed; it cannot answer whether the *model* did, since
  identical text through two models gives one digest and two incompatible
  vector spaces. `VectorSyncMixin.sync_vectors_with_text` and
  `VectorStore.bulk_embed_and_store` both accepted an `embedder` — carrying a
  `model_id` for exactly this — and stored neither a `model_name` nor a
  `model_version`, so their output was permanently exempt from the model half
  of currency while the four sibling writers recorded it.

  `sync_vectors_with_text` also compared no model, so writing one would have
  been description rather than a guard: it now defaults the identity from the
  embedder, stores it through the shared `attach_vector_field` rather than a
  sixth hand-built `VectorField`, and re-embeds when a sweep arrives with a
  different model. `VectorStore.bulk_embed_and_store` writes the identity into
  each vector's metadata under the same two keys `add_records` copies off a
  `VectorField` — the store's two entry points described their vectors
  differently until now, so whether a stored vector could be judged against a
  model swap depended on which method put it there. Both gained keyword-only
  `model_name` / `model_version`, defaulted the way every other site defaults
  them. A stored `None` is still not a mismatch, so no corpus re-embeds on
  upgrade.

- **`AsyncElasticsearchDatabase.bulk_embed_and_store` stored nothing and
  reported success.** It was a stub: a logged warning and `return []`, which
  satisfied the abstract method without embedding or writing anything. The
  empty list is indistinguishable from "there were no records", so a caller
  embedding a corpus into Elasticsearch got a successful-looking no-op and an
  empty index. It now mixes in `AsyncBulkEmbedMixin` like the other five async
  backends, so it embeds, writes a content digest, and refuses a call that
  names no embedding source — verified against a live cluster, including that
  the digest survives the round trip through Elasticsearch's `vector_fields`
  metadata.

- **`SyncTextEmbedder` blocks the caller's loop, and now says so.** Both the
  class docstring and the published page advertised it as callable "from
  inside a running loop" without the other half: that means it does not
  *deadlock*, not that it does not *block*. The calling thread waits on the
  bridge's result for the whole embedding, so every co-tenant task on the
  caller's loop is stalled for a network round trip. The test that was meant
  to pin this reached the call through `asyncio.to_thread`, which moves it off
  the loop — so it passed against a bridge and would have passed equally
  against the `run_until_complete` the claim says would raise. Both halves are
  now asserted directly. See the `dataknobs-common` changelog for the bridge's
  own leak fixes, which this class was the first caller to need.

- **`CachedEmbedder` trusted the cache's batch length.** `VectorCache.get_batch`
  promises a list parallel to the texts, and nothing re-established that: a
  cache answering with fewer entries produced fewer vectors, misaligned from
  the dropped position onward, so a caller pairing the result against its own
  input stored the wrong vector for the wrong text. A longer answer raised
  `IndexError` from a comprehension naming neither the cache nor the mismatch.
  `zip(..., strict=True)` already held the inner embedder to this guarantee;
  the cache is the other supplier of it and now gets the same treatment.

- **`VectorStore.bulk_embed_and_store` handed an async `embedding_fn` to
  `add_vectors` un-awaited.** It called the callable directly, so an
  `async def` produced a coroutine object where an array of vectors belonged.
  It now routes through `embed_texts`, which also means a *synchronous*
  callable is offloaded with `asyncio.to_thread` rather than run on the event
  loop.

- **Three writers left their vectors permanently exempt from staleness.**
  A vector field with no `content_hash` is treated as *current* — deliberately,
  so a corpus written before digests existed does not all re-embed on the first
  sweep after upgrading. That exemption is safe only while every writer records
  one, and three did not: `AsyncPostgresDatabase.bulk_embed_and_store`,
  `VectorMigration`'s embedding pass, and `IncrementalVectorizer`. A corpus
  written by any of them was never re-embedded however far its source text
  drifted, and the sweep that skipped it reported success.

  Measured: after a migration, editing a record's source text and sweeping
  returns `updated=0`. It returns `1` now.

  The first two each built their own `VectorField` instead of the shared one,
  which is why the same defect was in two places; both now route through
  `attach_vector_field`, and the async Postgres backend joins the four async
  backends already on `AsyncBulkEmbedMixin` rather than keeping its own copy of
  the embed-and-store loop. `IncrementalVectorizer` stores a
  plain list rather than a `VectorField`, so it describes its vector in a
  `{field}_metadata` sidecar; that sidecar now carries the same three keys, is
  written whether or not a model was named, and both storage lanes ask one
  function whether the digest still matches. The digest is compared against
  text a reader reassembles, so recording it without the fields and separator
  it was computed over would report every record outdated instead — the two
  halves ship together.

  A vector still carrying no digest remains current, so nothing already stored
  re-embeds on upgrade.

- **A synchronous batch `embedding_fn` no longer runs on the event loop.**
  `call_embedding_fn` offloaded a synchronous callable with
  `asyncio.to_thread` and documented why — embedding is CPU- or network-bound
  work, and running it inline stalls every other task on the loop. Every batch
  dispatch called it inline anyway, so the rule was stated in one half of the
  module and broken in the other, with the broken half being the one that
  blocks *longer*: a whole corpus rather than one text. Measured, a co-tenant
  task made exactly zero progress across a 50 ms batch call.

  Ruff's `ASYNC2xx` family cannot see this — those checks detect known blocking
  calls like `open` and `time.sleep`, and a caller-supplied callable is neither
  — so the guard is a test that pins both a blocking-detection and a
  thread-identity proof.

- **A plain `def` that returns a coroutine now yields a vector, not the
  coroutine.** `call_embedding_fn` classified the *callable*, which is
  correct — such a function really is synchronous — and then returned what the
  worker thread handed back without re-examining it. That is a coroutine
  object, stored as if it were a vector, with nothing raised: the same garbage
  value the shared dispatch was built to eliminate, reached by a shape the
  original fix did not enumerate.

  It was reachable through `call_embedding_fn` and `embed_text` but not through
  `embed_texts`, which did re-examine its result — so one callable produced a
  vector through one entry point and a coroutine through the other. Both
  arities now share one resolver, which classifies the callable *and* resolves
  an awaitable result, so the two cannot disagree again.

- **`IncrementalVectorizer.run_batch` can return.** Its only exit was a
  `break` that could never be taken: the break required
  `self._processing_task.done()`, and that task is the queue loader, whose
  loop idles rather than returning when the source drains and exits only on
  the shutdown `run_batch` sets *after* the loop. So `run_batch()` — the
  no-argument form — never returned, because `None or float("inf")` is
  infinity; `run_batch(0)` never returned, for the same reason through `or`;
  and `run_batch(n)` never returned whenever fewer than `n` records succeeded.
  It now waits on the same conditions `wait_for_completion` does, plus the
  record budget, and stops the vectorizer on every exit including an
  exception.

- **`IncrementalVectorizer` terminates on a record it declines to write.**
  `_load_pending_records` deliberately over-fetches — its docstring says so —
  and `_process_record` then completes some of what it fetches without writing a
  vector. Such a record still matches the loader's `NOT_EXISTS(vector_field)`
  query, so it was re-queried, re-queued and re-embedded on every pass: the
  "source drained" condition was never reached and every caller racing it waited
  forever. One record with an empty `content` was enough to hang `run_batch()`
  and `wait_for_completion()` on their `timeout=None` defaults over an otherwise
  healthy corpus. Workers now report the outcome directly rather than having the
  loader re-derive it from the query, since the worker is the only thing that
  knows why.

- **`IncrementalVectorizer._until_shutdown` does not call a failure a win.** An
  awaitable that raised landed in `asyncio.wait`'s `done` set exactly as a
  completion does, so the race reported that the work had finished — and the
  cleanup gathered with `return_exceptions=True`, retrieving and discarding the
  exception without even a "never retrieved" warning. It now propagates. Latent:
  no condition this class currently races can raise. It is documented as a
  general racer, and this is the reading of `done` that stays right when one
  can.

- **A sync backend's inherited vector methods run.** One
  `VectorOperationsMixin` declared every method `async` and was mixed into
  sync backends as readily as async ones — five of the seven sync backends
  carry a vector surface, and all five got the async mixin — so
  `update_vector`, `delete_from_index` and `hybrid_search` called
  `await self.read(...)` / `await self.delete(...)` / `await self.search(...)`
  on a synchronous database and raised `TypeError: object NoneType can't be
  used in 'await' expression`. The mixin is now one per lane and each backend
  mixes in its own; a sweep over all fourteen backends holds every method of
  the vector surface to the lane its class is in.

- **`Operator.NOT_LIKE` is reachable from `Query.filter`.** The fluent
  builder carried a private table of operator spellings — a hand-written
  second copy of the vocabulary — and `not_like` was missing from it, so
  `filter("name", "not_like", "A%")` meant `name = "A%"`. Both paths now share
  one coercion, so an operator the enum has is reachable by its own value by
  construction rather than by remembering to add it twice.

- **A shipped example and two documented ones asked for the wrong thing.**
  `examples/hybrid_search.py` filtered with `"contains"`, which named no
  operator and therefore meant equality — its "text search" matched only
  records whose content equalled the query exactly. The user guide had the
  same `"contains"`, and the migration tutorial partitioned with a `"%"`
  operator that does not exist and a callable value that is compared rather
  than called, then wrote through a `target_db.insert` that is not a method.

- **`VectorTextSynchronizer`'s change tracking works, in both of its
  configurations.** It computed a `content_hash` for every vector it wrote and
  never read it back, so no configuration of the class both re-embedded stale
  text and skipped current text — each half was broken on the side the other
  worked. A synchronizer built with `text_fields=` re-embedded every record on
  every sweep and `sync_on_update` returned `False` however much the text had
  changed, because only the database schema was ever consulted for the field
  mapping that entry point walks. A synchronizer built from the schema had the
  opposite pair: `sync_on_update` worked, while `sync_all()` reported
  `updated=0` over a corpus of stale vectors, because a `VectorField` was
  treated as immutable once created. Both sources now register their fields
  together and `sync_record` maintains all of them in one pass, so every entry
  point sees every field and re-embeds on exactly one condition — the text
  differs from the text that produced the stored vector.

  `sync_all()` on the `text_fields=` path therefore stops re-embedding
  unchanged records, which is a cost reduction and a behaviour change for
  anyone who relied on it as an unconditional sweep. `force=True` is the
  explicit way to ask for that.

- **`ChangeTracker` and `VectorTextSynchronizer` cannot disagree about what
  text a vector was built from.** They assembled the embedder's input
  separately — identical loops, one joining on the configured
  `field_separator` and the other on a hardcoded space — so a corpus synced
  with any other separator was reported outdated on every record, permanently,
  including records that had just been synced and never edited. The assembly
  now lives once in `dataknobs_data.vector.content`, and a vector's metadata
  records the fields and separator it was built from, so a reader reproduces
  the text from the record rather than from its own configuration. No stored
  digest is invalidated and nothing re-embeds on upgrade: a record written
  before the description existed is judged against the reader's own defaults,
  which is what it was digested under, and the first sweep that finds it
  current writes the description so that readers agree about it thereafter.
  See [When a vector is stale](docs/vector-staleness.md).

  The synchronizer decides from **its own** configuration, not from the
  record's description of itself — the description is for classes that did not
  write the vector. Reading it back on the writing side would make a
  synchronizer's own `text_fields` and `field_separator` unchangeable: every
  record would keep matching the assembly it was written under, so the sweep
  meant to apply a new configuration would report nothing to do.

- **`sync_record` no longer reports success for a write it did not make.**
  Handed a record with no id, it computed the vectors and called
  `database.update(None, record)`, which drops the write rather than raising —
  so the caller was told the vector was persisted while the database stayed
  empty. `AsyncDatabase.update` also *reports* whether it found a record to
  write, and every call site in the package discarded that, so the same false
  success came back for a record carrying an id nothing is stored under —
  `Record(data={"id": ...})` mints one without the record ever having been
  written. Both now return `success=False`, still naming the fields set on the
  in-memory record, and log the reason. `sync_on_create` and `sync_on_update`
  report the same way.

- **`sync_on_update` no longer destroys the fields a caller did not mention.**
  It built a record out of `new_data` and let `sync_record` persist it, and
  `sync_record` writes the record whole — so passing the changed fields alone,
  which an `(old_data, new_data)` signature invites, replaced the stored record
  with just those fields plus the vector. It now applies the change to the
  stored record. The path became reachable only once `text_fields=` registered
  its own field mapping, which is why the loss had not been seen.

  It also re-embedded *every* registered vector field, having computed which
  ones the change could affect and then discarded that. It now re-embeds only
  those, via a new `fields=` argument to `sync_record`.

- **`text_fields=` replaces what the schema said about the same vector field
  rather than adding to it.** A source the schema named and `text_fields` did
  not went on being registered as feeding that vector, so editing it triggered
  a re-embed that produced byte-identical text.

- **Elasticsearch preserves a vector field's metadata.** Both backends built an
  identical five-key tracking entry that omitted it, so the staleness digest
  was written by the synchronizer and dropped on the way to the index. It came
  back absent, which reads as "current" — meaning a corpus on Elasticsearch
  could never be re-embedded after its first sweep. The two copies are now one
  `vector_tracking_metadata` helper, and the read path restores what it stores.

- **The other four copies of the text assembly.** `VectorSyncMixin`,
  `BulkEmbedMixin`, `AsyncBulkEmbedMixin` and `IncrementalVectorizer` each
  rebuilt the embedder's input independently; three of them on a hardcoded
  space. All four now call `assemble_source_text`, and the three that had no
  separator argument gained one defaulting to the space they hardcoded. The
  first three now also record a digest, without which the fields they write
  are unjudgeable by anything and count as current forever.

  `VectorSyncMixin.sync_vectors_with_text` additionally decided staleness by
  comparing the *set of source fields* and nothing else, so an edit to the text
  was invisible to it; and it raised `AttributeError` on any vector field
  built without an explicit `source_field`, because that key is present-and-
  `None` rather than absent.

- **The model version of a plain-value vector is read from where it is
  written.** `_has_current_vector` asked a `{field}_metadata` sidecar for a flat
  `model_version` key, while `VectorMetadata.to_dict` — the only thing that
  writes that sidecar — nests it under `model`. Every record vectorized by
  `IncrementalVectorizer` therefore reported a version mismatch and was
  re-embedded on every sweep.

- **The file backend's flat formats keep a field's metadata.** `CSVFormat` and
  `ParquetFormat` each reduced a serialized field to its bare `value`, dropping
  `type` and `metadata`, so a `VectorField` went in and a plain `Field` holding
  a list of numbers came back. With no digest to compare, an edited record was
  never re-embedded and the sweep reported success — measured on one corpus and
  one edit, `updated=1` on `json` against `updated=0` on `csv`. The reduction is
  now conditional and lives in one place rather than in each format's own copy:
  a field whose whole content is a scalar still becomes a bare cell, which is
  what makes a CSV readable in a spreadsheet, and a field carrying more is
  written as its full JSON dict, which `Record.from_dict` reconstructs exactly.

- **`bulk_embed_and_store` on an async backend stores the records.**
  `AsyncBulkEmbedMixin` existed and was mixed into nothing: `AsyncMemoryDatabase`,
  `AsyncFileDatabase`, `AsyncS3Database` and `AsyncSQLiteDatabase` all inherited
  the **sync** `BulkEmbedMixin`, whose `self.exists` / `self.update` /
  `self.create` calls were then made without `await`. A coroutine object is
  truthy, so the `exists` branch was taken for a record that did not exist, the
  `update` coroutine never ran, and the `create` coroutine was appended to the
  result list in place of an id. Measured on `AsyncMemoryDatabase`: the call
  returned `['coroutine', 'coroutine']` and the database held zero records, with
  no exception raised anywhere. The two mixins were near-copies differing only
  in their `await`s, which is why nothing looked wrong at the import site;
  everything that is not the awaiting is now shared between them.

- **An `embedding_fn` may be a callable object.** Seven sites asked
  `asyncio.iscoroutinefunction`, which answers for *functions* and reports an
  object with an `async def __call__` as synchronous — and an embedder holds a
  model handle, so that is the natural way to write one. Misclassified, it was
  handed to `asyncio.to_thread`, which called it in a worker thread and returned
  the **coroutine**. `VectorTextSynchronizer` at least logged an unexpected type
  and stored nothing; `IncrementalVectorizer` wrote the coroutine object into
  the record as the vector value and persisted it. The branch now lives once, in
  `dataknobs_data.vector.embedding_fn`, over `is_async_callable`.
  `IncrementalVectorizer`'s `progress_callback` is classified the same way, and
  its annotation now admits the async callback its body has always awaited.

- **A record read back carries the id it was read under.**
  `SyncMemoryDatabase.read` and `read_batch` returned a bare `copy()` instead of
  routing through `Database._prepare_record_from_storage`, as every other read
  path in the package does. That backend deliberately stores the record without
  the id embedded in it, so the id came back `None` — and `read`, edit,
  `update(record.id, record)` is the round trip every caller performs. A caller
  that falls back to `create()` when there is no id, as `bulk_embed_and_store`
  does, wrote a **duplicate** of the record it meant to replace. The file
  backends' `read_batch` had the same bare copy; it happened to return the id
  because that backend serializes it into the payload, so the guarantee held by
  accident of the storage format and now holds by construction.

- **`IncrementalVectorizer.wait_for_completion` waits for the work.** It polled
  `self._queue.qsize()` and returned as soon as that was zero, which two states
  satisfy and neither means done: nothing has been enqueued *yet* — `start()`
  creates the loader as a task, so a call made straight afterwards returns
  before its first query, measured at zero of twelve records vectorized — and
  everything is in flight, since `qsize()` drops the moment a worker takes a
  record rather than when it has written it. The workers now call `task_done()`
  and the waiter `join()`, plus the half a queue cannot express: whether the
  loader's last query found anything left. It takes a `timeout` and returns
  `bool`, replacing a `check_interval` that could not fail; a waiter is also
  released by `stop()` rather than left behind.

  The queue loader waits on the same `join()`, so a record taken but not yet
  written is no longer re-queried and embedded twice, and its idle and
  error-retry delays are constructor arguments (`idle_interval`,
  `error_retry_interval`) rather than a hardcoded 60 and 10 seconds. Every wait
  in the class races the work against shutdown instead of polling for it, so
  stopping is immediate rather than one poll interval away.

- **A record with no fields can be read back.**
  `Database._prepare_record_from_storage` — the shared helper every read path
  routes through — decided "was anything stored?" with `if record:`, and
  `Record` defines `__len__`, so a record holding no fields is falsy. It was
  stored successfully and read back as `None`, on every backend at once.
  `exists()` said `True` and `read()` said `None` for the same id, which a
  caller can only read as "create it again", so one lost record becomes two.
  Now `is not None`.

- **A `ComplexQuery` is answered by the file and S3 backends.** Both `search`
  declarations in the abstract base accept `Query | ComplexQuery`, and the base
  carries the `_search_with_complex_query` fallback that makes the second half
  true; eleven of the fourteen backend implementations dispatch to it on their
  first line. The file and S3 pairs instead narrowed their own signature to
  `Query`, which kept nothing out — it only meant the body went on to read
  `query.filters`, an attribute `ComplexQuery` does not have, so a boolean
  query raised `AttributeError` on exactly those four backends.

- **A JSON file whose top level is not a mapping reads as an empty store.**
  `JSONFormat.load` already answered `{}` for a missing file, an empty one,
  whitespace, and content that does not parse; content that *parses* into
  something else fell through all four and was returned as the record store, so
  `read`, `all` and `exists` all raised `AttributeError` on it. It now answers
  `{}` like its neighbours, and logs that it is discarding the file.

- **`AsyncDatabase.stream_read` is declared as what its implementations are.**
  The abstract method was an `async def` returning `AsyncIterator[Record]` — a
  coroutine *returning* an iterator, which would be consumed as
  `async for r in await db.stream_read()`. All seven implementations are async
  generators and no call site in the workspace awaits it — every one consumes
  it directly — so the declaration was the thing that was wrong, and it
  reported every implementation as an incompatible override.

### Changed

- **A topic index that cannot run says so, instead of answering with an empty
  list.** `ClusterTopicIndex.resolve` returned `[]` when it had no embedder,
  and its seed fetch returned `[]` when it had no `vector_query_fn`. An empty
  list already means something else — the index ran and matched nothing — so a
  caller could not tell a misconfigured index from a vocabulary gap. Both
  conditions now raise `StrategyUnavailable`, whose message names the source
  and which of the two things is missing.

  The `TopicIndex` protocol was silent on the question, which is why its two
  implementations had each answered it independently; `resolve()` now documents
  the policy for both. Only lazy mode needs `vector_query_fn`, so an eagerly
  built index still resolves without one, and an index built for inspection
  alone — no embedder, read through `topics()` and `cluster_info` — is still a
  valid thing to construct.

  `StrategyUnavailable` moves from `sources.processing` to `sources.base`, the
  module every user of it already imports. All three existing import paths
  still resolve, including `from dataknobs_data.sources.processing import
  StrategyUnavailable`.

- **`VectorStore` is generic in its config type, so a backend reads its own
  config fields as the type it was built with.** Every backend already
  declared a leaf `CONFIG_CLS` and every instance already held the leaf
  object at runtime, but `VectorStoreBase` named `VectorStoreConfig` for the
  whole family, so statically `store.config` was the shared base. Reading
  `config.connection_string`, `config.collection_name` or `config.index_type`
  off it was an attribute the declared type did not have — 17 such reads
  across pgvector, Chroma and FAISS. Each backend now names its own config
  (`PgVectorStore(VectorStore[PgVectorStoreConfig])`), which is what the
  other thirty-odd `StructuredConfigConsumer` adopters in dataknobs already
  did; the vector stores were the one family that pinned the base instead.

  Nothing changes at runtime, and an unparameterized `VectorStore` annotation
  — naming the family rather than one backend — behaves exactly as before.
  A consumer writing an out-of-tree backend with its own config gets the same
  typing by naming it: see *Adding a capability to a backend* in
  `vector-store-capabilities.md`.

- **BREAKING: `save()` and `load()` raise instead of returning quietly when a
  store has no `persist_path`.** `MemoryVectorStore` and `FaissVectorStore`
  previously answered a request to persist with a successful-looking no-op,
  leaving the caller with nothing on disk to restore from and no indication
  why. Both now raise `CapabilityNotSupportedError`, which is the same
  response a server-backed backend gives and for the same reason — so
  `store.supports(Capability.VECTOR_PERSIST)` is a single check covering
  every way a store can decline. Gate on `persist_path` or on the capability
  where a call was previously unconditional; `MemoryVectorStore.initialize()`
  does the former, matching `FaissVectorStore.initialize()`, which already
  did.

  **A `hasattr(store, "save")` probe is the case to look for, and it does not
  announce itself.** It used to be a serviceable proxy for "can this persist?",
  because the method existed only on the backends that had one. Now that
  `save` / `load` / `create_index` are declared on `VectorStore`, the probe
  answers `True` for every backend, so a guard written that way *stops
  guarding* and passes the call through to a store that will refuse it — a
  silent no-op turning into a raise at the one site that thought it had
  checked. Replace it with `store.supports(Capability.VECTOR_PERSIST)`.

- **`VectorMigration`'s progress callback and `call_embedding_fn`'s dispatch
  delegate instead of spelling the branch out.** Both hand-wrote a judgement
  that `dataknobs_common.callbacks` now owns, and the copy in
  `embedding_fn._await_or_offload` had already drifted from the shared one: it
  asked `hasattr(result, "__await__")`, which answers `False` for a
  generator-based coroutine that `inspect.isawaitable` accepts. The `timeout`
  on `call_embedding_fn` keeps its deliberately narrow scope — a worker thread
  stays unbounded, because `wait_for` cannot cancel one.

- **`BatchProcessor` runs a synchronous per-item callback on a worker thread,
  not on the event loop.** What a caller does in a "callback when item is
  processed" is record the item somewhere, and that blocks; a blocking call
  inside an `async def` stalls every other task on the loop for its duration.
  Its sibling `ChangeTracker.process_batch` has always offloaded the same kind
  of dispatch, so the two surfaces disagreed with neither of them saying which
  was right. Both now go through
  `dataknobs_common.callbacks.run_callback_off_loop` — the shape `ChangeTracker`
  had hand-written, which is where that helper came from.

  **This changes where a consumer's synchronous callback runs.** One that
  touches state which is not thread-safe, or that relies on being on the loop
  thread, needs to say so itself. Asynchronous callbacks are unaffected: they
  are awaited directly, as before.

- **Every `TextEmbedder` implementation now asserts its conformance where a
  type checker reads it.** Nothing inherits the protocol — an adapter lives in
  whichever package holds the thing it adapts, and two of the four are in
  packages `data` cannot import — so "satisfies `TextEmbedder`" was a
  docstring: true when written, free to stop being true when a signature
  drifts, and nothing raising until a consumer's call failed somewhere naming
  neither the class nor the protocol. `CachedEmbedder` and
  `DeterministicEmbedder` carry a `TYPE_CHECKING`-only assertion, as do
  `dataknobs-llm`'s `LLMProviderEmbedder` and `dataknobs-bots`' knowledge-base
  adapter. It costs one type-check and no runtime import, and is stronger than
  the `isinstance` the protocol already supported, which answers from member
  names alone. The idiom is documented for consumers implementing their own.

- **`embedding_fn` is optional on `VectorStore.bulk_embed_and_store`.** It was
  a required positional parameter; it now defaults to `None`, because
  `embedder=` is the other way of supplying the same thing and exactly one of
  the two is required. Every existing positional call is unaffected. A call
  passing neither still fails — but as a `ValueError` naming both parameters,
  raised before the loop rather than by the loop's first iteration, so an empty
  `texts` reports it too.

- **Four "embedding function required" messages became one.**
  `AsyncPostgresDatabase.bulk_embed_and_store`, `AsyncBulkEmbedMixin`,
  `VectorMigration.add_vectors_to_existing` and
  `VectorSyncMixin.sync_vectors_with_text` each phrased the same refusal
  differently — `"embedding_fn is required for bulk_embed_and_store"`,
  `"Embedding function required for adding vectors"`, `"Embedding function is
  required for vector synchronization"`. All four now raise
  `require_embedding_source`'s wording: ``"an embedder is required: pass
  `embedder=` or `embedding_fn=`"``. Source-breaking only for a caller matching
  on the old text. The **sync** `BulkEmbedMixin` keeps its original message,
  deliberately: it takes no `embedder`, so a refusal naming one would send the
  reader after a parameter that site does not have.

- **`AsyncPostgresDatabase.bulk_embed_and_store` accepts a synchronous
  `embedding_fn`.** It previously did `await embedding_fn(texts)`, so a plain
  `def` raised `TypeError` there while working at every sibling site. It now
  routes through the shared dispatch, which classifies the callable and
  offloads a synchronous one with `asyncio.to_thread` rather than running it on
  the event loop.

- **An unrecognized operator or sort-order string now raises `ValueError`.**
  `Query.filter` mapped an unknown operator to equality and `Query.sort_by`
  mapped an unknown order to descending, neither raising, so a typo returned
  the wrong rows rather than failing — no exception, no log line, and no
  return value to check. Source-breaking for a caller passing a spelling that
  names no operator; that caller was getting the wrong answer. Every spelling
  that worked before still works, and more do: an operator's own value, that
  value in any case with spaces for underscores (`"NOT BETWEEN"`), and `"=="`.

- **`vector_search` names its field parameter `vector_field` on every
  backend.** Four of the twelve implementations called it `field_name` —
  `SyncSQLiteDatabase`, `SyncElasticsearchDatabase` and both Postgres classes,
  with `AsyncSQLiteDatabase` disagreeing with its own sync sibling. Every
  shipped example and every doc uses `vector_field=`, so the spelling this
  package documents already raised `TypeError` on those four: through a direct
  call, and through `hybrid_search`, which passes it by keyword. Both Postgres
  classes also made it a required positional where the other ten default it; it
  now defaults to `"embedding"` throughout. Source-breaking for a caller passing
  `field_name=`, a spelling that appears in no documentation and no example.

- **The vector-operations mixins take everything after `query_vector` by
  keyword in `vector_search`.** The implementations do not agree on positional
  order — most spell it `(..., k, filter, metric)` where the declaration says
  `(..., k, metric, filter)` — so a fourth positional argument already meant
  the metric on some backends and the filter on others. No concrete signature
  changes and no runtime behaviour changes; what changes is that a call
  written against the abstract declaration can no longer be written in the one
  form that was never portable.

- **`SyncDatabase.config` and `AsyncDatabase.config` are read-only
  properties** rather than writeable attributes. This completes the migration
  to typed configuration ("replacing dict-as-`self.config`"): every backend in
  the package already exposes a typed `DatabaseConfig` through
  `StructuredConfigConsumer`, and a writeable attribute on one base against a
  read-only property on the other is a combination no class can have — so a
  type checker held every migrated backend impossible and stopped checking
  from the construction branch onward, which is the branch all of them run.
  Reading `db.config` is unchanged; assigning to it now raises.

- **`IncrementalVectorizer.run_batch` takes a `timeout`,** `limit` counts
  records *attempted* rather than records that succeeded — a budget of
  successes cannot be met by a corpus that fails to embed — and both the
  budget and the returned `VectorizationResult` are measured from the call
  rather than from the vectorizer's lifetime totals. `_stats` is never reset, so
  a limit compared against it directly was a budget the *instance* had already
  spent: the natural consumer shape, a loop of successive batches over one
  corpus, stopped doing work after the first call while still returning a
  plausible-looking total. See **Fixed**.

- **`VectorizationResult` carries `skipped`**, and `processed` counts only
  records for which a vector was written. A record the pipeline completes
  without writing — empty assembled text, an embedding function that returned
  `None`, a record already carrying a vector, or nothing stored under its id —
  was counted as processed, so the result claimed more work than the database
  could show. Distinct from `failed`, which counts records that raised. The new
  field is defaulted, so a positional construction is unaffected, and
  `get_stats()` reports the same three outcomes.

- **`QueryBuilder.where` reads the operator vocabulary `Query.filter` reads.**
  It built `Operator(operator)` directly, which accepts only an exact member
  value, so `where("x", "==", 1)` raised where the identical
  `filter("x", "==", 1)` succeeded — a third copy of the disagreement the
  shared coercion was introduced to remove. Every alias the fluent builder
  derives now works here too, and an unknown spelling raises the same message.

- **`update_vector` reports whether the write landed.** It returned
  `self.update(...) is not None`, and every backend's `update` returns `bool`,
  so `False is not None` answered `True` for an update that did not happen.
  Latent on the async lane; newly reachable on the five sync backends, whose
  inherited copy raised before the split.

- **`IncrementalVectorizer.wait_for_completion(check_interval=...)` is now
  `wait_for_completion(timeout=None) -> bool`.** The old parameter set how
  often to poll a condition that no longer needs polling, and the method could
  not report failure — a stalled worker hung the caller forever. Source-breaking
  for a caller that passed `check_interval=`; the fix it is part of is in
  **Fixed** below.

- **`AsyncPostgresDatabase.bulk_embed_and_store` now behaves as the other async
  backends' does**, being the same method rather than its own copy of it.
  `vector_field` gained the default `"embedding"` the others have, and a
  `field_separator` appeared beside it. Multiple text fields are assembled the
  way the rest of the package assembles them: joined on that separator rather
  than a hardcoded space, with empty values dropped rather than joined as blanks.
  A record is updated when one is stored under its id and created otherwise,
  where before it was updated whenever it merely carried a storage id — so a
  record whose row had since been deleted took an update that silently wrote
  nothing. See **Fixed** for the digest this consolidation was undertaken for.


**Migrating.** A synchronous `fetch_records` now runs on a worker thread
rather than on the loop thread. One that touches state which is not
thread-safe, or that relies on being on the loop thread, needs to say so
itself.

### Deprecated

- **`ConnectionPool` and `ConnectionPoolConfig`** in
  `dataknobs_data.vector.optimizations`, in favour of
  `dataknobs_data.pooling.ConnectionPoolManager`. Constructing one now emits a
  `DeprecationWarning`. No backend has ever used it, and it is broken in ways
  not worth repairing in place: `acquire` awaits the caller's `factory` while
  holding a `threading.Lock`, so two coroutines acquiring concurrently from an
  empty pool deadlock the **entire event loop** — and no `asyncio.timeout` or
  `wait_for` can rescue that, because the loop thread is the thing blocked, so
  the timer callback never runs. The tests here never caught it because their
  factories return without ever suspending, which a factory that opens a
  socket does not.

  Four of the five `ConnectionPoolConfig` fields are read nowhere, and each now
  says so on itself rather than reading as a knob: `connection_timeout` is
  ignored by a wait loop that hardcodes 100 polls of 0.1s, `idle_timeout` and
  `recycle_timeout` describe a liveness check `acquire` does not perform, and
  `min_connections` describes pre-warming it does not do. The fields stay,
  because removing one from a published dataclass breaks any caller passing it
  by keyword.

  `ConnectionPoolManager` holds one `asyncio.Lock` per event loop and is what
  the Postgres, async-S3 and async-Elasticsearch backends actually use. It
  pools *pools* rather than individual connections, delegating connection
  liveness to the driver that owns it — which is why it never needed the check
  the deprecated class left as a comment.

### Removed

- **The `EmbedFn`, `BatchEmbedFn` and `ClusterEmbedFn` aliases** in
  `dataknobs_data.sources`, replaced by `TextEmbedder` in one change with no
  deprecation cycle. **Source-breaking for an external importer of any of the
  three.** They were three exported names for two types, and `EmbedFn` meant
  something different depending on where you read it: the batch shape when
  imported from `dataknobs_data.sources`, the single-text shape by the same
  spelling inside `cluster_index.py`. A consumer could not tell which they had
  from the name. Nothing in this workspace imported them from outside
  `sources/` and no document in either docs tree mentioned them, but
  `dataknobs-data` is published, so an external importer is the one thing the
  tree cannot rule out.

  With them go two parameter names. `ClusterTopicIndex.__init__` and
  `.from_chunks` take `embedder=` where they took `embed_fn=` (still optional —
  building an index for inspection only remains supported); `.build` takes a
  single `embedder` positional where it took `batch_embed_fn` *and* a separate
  `embed_fn`, two parameters for the same concept at two arities that nothing
  stopped a caller pointing at different models, putting a corpus and the
  queries searching it into different vector spaces.
  `EmbeddingClusterer.embed_fn` and `QueryClusterScorer.embed_fn` are
  `.embedder`, and `inject_embed_fn` is `inject_embedder`.

- **The `{vector_field}_content_hash` record-field comparison.** Nothing in the
  library ever wrote that sibling field, so in production it compared `None`
  against a fresh digest and called every record stale; the only writers were
  two test fixtures, which is what made a dead branch look covered. The digest
  a `VectorField` carries in its own metadata is now the only staleness
  comparison there is.

## v0.10.0 - 2026-08-26

### Fixed

- **`SensorDataGenerator` draws from its own stream, so a seed means what it
  says.** The sensor-dashboard example's generator called
  `random.seed(seed)` in its constructor and then drew from the module
  global across every later method call, which made its output a property
  of the whole process rather than of the object: anything else drawing in
  between shifted the sequence, and constructing one silently reseeded every
  other consumer in return. `test_duplicate_handling` failed intermittently
  in full-suite runs and passed on its own for exactly that reason —
  `generate_duplicate_readings` produces no duplicates at all with
  probability `0.7 ** 20`, about one run in 1,250, once the seed has stopped
  deciding the draws. Measured across 3,000 constructions with an unrelated
  draw interleaved: six distinct outcomes before, one after.

  `seed=0` also now seeds. The guard was `if seed:`, which read zero as "no
  seed given" — the one seed value that silently did nothing.

  `tests/test_cluster_index.py` had the narrower form of the same defect: a
  helper reseeding the global at import time, so every test in the session
  after that module loaded drew from a stream it had chosen. Its vectors are
  unchanged — a fresh `Random(42)` yields the sequence `seed(42)` did.

- **A `DatabaseSource` no longer reports a store it cannot reach as a store
  with nothing in it.** Both of its searches were wrapped and logged: the
  structural-only one returned an empty list, and the text-search loop
  skipped the failing query/field combination and returned whatever the
  rest had matched. Either way the failure arrived at the caller as "no
  matching records" — and a source whose database was misconfigured gave
  that answer on every call, indefinitely, while reading as healthy. A
  partly-failed search now raises rather than returning the part that
  worked, since a silently short answer is the same defect in miniature.

  The wrapping added no resilience it did not already have. A caller
  retrieving from several sources already decides what a failing one costs
  it: the grounded retrieval loop guards each source, logs one that raises
  with its cause, and drops it for that turn while the others still
  contribute. Absorbing the failure one frame below meant that guard never
  fired and the source was recorded as having answered. The sibling
  `VectorKnowledgeSource` never wrapped its retrieval call — only a
  user-supplied identity callable, per result, where skipping one record is
  the point.

  A failure now reaches the caller. A *reachable* store that matches nothing
  still returns an empty list, so the two answers are distinguishable.
  **Breaking** for a caller that relied on `query()` never raising; the
  failure it was absorbing was already being reported at WARNING, so a
  caller with no guard of its own was already logging what it now catches.

- **A `ClusterTopicIndex` no longer reports an index it cannot run as one
  that found no topics.** The two calls its answer depends on — embedding
  the query, and fetching seeds from the vector store — were each wrapped,
  logged and returned as an empty list, the same defect as above in the
  same directory.

  It landed harder here because of what the caller does with an empty
  topic index. The grounded retrieval loop reads that as a vocabulary gap
  and *falls back* to plain text retrieval, logging that the index
  returned empty. So a broken embedder did not merely read as a quiet
  index: it silently rerouted the turn to a different retrieval strategy
  and named the wrong cause while doing it. Both failures now reach the
  loop's per-source guard, which drops the source and logs what actually
  happened.

  Embedding seed chunks keeps its per-chunk tolerance — one chunk that
  will not embed is still dropped so the rest of the pool can cluster —
  but that is now reported at WARNING rather than DEBUG, and a pool where
  *every* chunk failed raises instead of returning an empty pool. **Breaking**
  for a caller that relied on `resolve()` never raising.

### Changed

- **BREAKING: every database backend config now rejects a key it does not
  accept**, rather than discarding it. Set once on `DatabaseConfig`, so all fourteen
  backends — seven sync, seven async — inherit it, and so does a backend
  added later.

  The default was wrong specifically for this family: every connection
  field has a working default, so a config built from misspelled keys did
  not fail, it succeeded against the wrong store. `create(backend="postgres",
  hosst="db.internal")` connected to `localhost` and logged nothing. The
  "synthesized default values" warning could not cover it — that warning
  fires when *recognized* explicit keys mix with defaults, and an
  unrecognized key enters neither bucket, so the config read as "nothing
  was configured" and the case most in need of the warning was the one case
  it structurally could not see.

  The error names the offending key, suggests the nearest accepted
  spelling, and lists the accepted set — including input spellings a
  backend resolves away, so `connection` is answered with
  `connection_string` and `region` is accepted on the S3 backends. Routing
  keys (`backend`, `factory`, `name`, `type`) still pass through, so a
  config dict may carry the discriminator that selected it.

  Migration: a call that raises was already not doing what it read as
  doing. The message names the accepted spelling. To supply a key only some
  backends have, ask `CONFIG_CLS.accepts(key)` first.

- **The backend registry's `config_options` metadata named keys the config
  classes reject.** It is returned by `DatabaseFactory.get_backend_info()`,
  so it is the programmatic equivalent of a documented sample — read by a
  consumer building a config form or validating input, and until now read by
  nothing that could tell it was wrong. It carried all three of the defects
  found in the markdown: a field belonging to the sibling backend (`hosts`,
  advertised on the *sync* Elasticsearch entry), another library's
  vocabulary (`username` / `password` where the field is `basic_auth`), and
  a field that never existed (`initial_data` on the memory backend). The two
  Elasticsearch entries now differ from each other, because the two configs
  do: the sync one shapes the index and has no auth surface, the async one
  authenticates and hardcodes its index spec.

### Fixed

- **Sixteen documented factory calls named a field no backend has** (eighteen
  counting the mirrored second copy of one page). They were
  invisible while unknown keys were dropped: the sample ran, and what it
  configured was the default. Two pooling pages set pool sizes with
  `pool_size` / `max_overflow` (SQLAlchemy's spelling; the fields are
  `min_pool_size` / `max_pool_size`), five Elasticsearch samples passed
  `hosts` to the *sync* backend (a field on the async config — the sync one
  takes `host` / `port`), two authenticated with `username` / `password`
  instead of `basic_auth`, three named `connection` instead of
  `connection_string`, and the file backend was documented with `pretty` and
  `backup`, which have never existed.

  The same three mistakes appeared in the two forms most consumers copy, and
  those broke rather than merely misconfigured: a bot's
  `conversation_storage:` block reaches the factory with every key it
  carries, so the documented production Postgres sample — `pool_size`,
  `max_overflow`, `pool_timeout`, none of them fields — raised at startup for
  anyone who copied it. Corrected across the bot, environment-resource and
  backend-reference pages, along with a `SyncSQLiteDatabase({...})` sample
  passing the async-only `pool_size` and a sync Elasticsearch sample using
  the async backend's `hosts` and an `auth` key that exists on neither.

  `tests/test_documented_backend_config_keys.py` now checks every documented
  factory call, backend constructor with an inline dict, and YAML config
  block against the real config class via `accepts()`, so the accepted set is
  read from the code rather than restated. Coverage is asserted rather than
  assumed: a backend whose optional driver is absent is still read against
  its declared config class instead of silently dropping out of the sweep,
  and the corpus floors count the sites actually checked. What it does not
  cover — a config bound to a variable and passed by name, where which
  binding a name refers to is not decidable by reading a prose document — is
  stated with the reason rather than listed.

- **`Not` is exported from `dataknobs_data.validation`.** The three logical
  combinators are `All`, `AnyOf` and `Not`; the first two were exported and
  the third was not, so the only one that negates was the only one
  unreachable by the path the other two use. It was reachable as `~other`
  and by importing the submodule directly, which is why the gap survived. A
  test now derives the expected export set from the constraints module, so
  a constraint added later is covered without anyone remembering to.

## v0.9.0 - 2026-08-19

### Added

- **`compose_scope_key()` shares the scope-composition decision consumers
  were re-deriving.** `_match_metadata_filter` documents the empty-list
  filter value as unsatisfiable on every backend and names the consumers
  that rely on it to express a deliberate cross-scope no-op, but the
  decision producing that value lived only inside
  `VectorStoreBase._effective_filter`. Consumers composing the same scope
  onto their own filters wrote it themselves, and the obvious spelling —
  overwrite the caller's key with the bound value — is wrong in the one
  direction that costs data: it turns a request for *another* scope into a
  request for *this* one, so a destructive call that should match no rows
  matches every row in the caller's own scope.

  The three-case decision (absent key, in-scope value, out-of-scope value)
  is now a module-level function beside the contract it depends on.
  `_effective_filter` is unchanged in behaviour and delegates to it.

- **`ChromaVectorStore` tracks `created_at` / `updated_at`**, exposed via
  `include_timestamps=True` on `get_vectors()` and `search()` — the same
  surface `MemoryVectorStore`, `FaissVectorStore` and `PgVectorStore`
  already carry. A `timestamps:` config block now takes effect on this
  backend; previously it was parsed onto the store and never read.

  A Chroma collection is the only per-row storage this backend has, so the
  values live in the collection metadata under reserved keys, stripped from
  every read path — `get_vectors()`, `search()`, `search_documents()`,
  `metadata_fields()`, and the residual metadata filter behind `count()` and
  `clear()`. The stored form is an epoch float regardless of the configured
  `format`, so a store whose format config changes still reads rows written
  under the old one. Rows in a collection written by an earlier version
  report `None` for both until their next write; nothing is backfilled.

  One consequence to plan for: a collection written by this version and read
  by an earlier one surfaces those reserved keys as ordinary metadata,
  because the earlier version has no strip. Read a collection with the
  version that wrote it, or later.

- **`get_available_backends()` and `is_backend_available()`** on
  `DatabaseFactory`, `AsyncDatabaseFactory` and `VectorStoreFactory`. Three
  documents described both as factory methods, so following any of them
  raised `AttributeError`; the reference page's own "Backend Information API"
  section showed all three calls while only `get_backend_info` existed.

  Registration probes the driver each backend declares in its new
  `requires_module` metadata, so *registered* means *installed*:
  `is_backend_available("postgres")` is the check to make before offering a
  backend, and `get_backend_info(...)["requires_install"]` is what to print
  when it is absent.

  The probe is what makes the answer trustworthy. Backends do not agree
  among themselves about when to fail — `postgres`, `duckdb` and async
  `sqlite` import their driver at module top level, while `faiss`, `chroma`,
  `pgvector`, `s3` and async `elasticsearch` catch their own `ImportError`
  and raise only on construction. Reading "did the module load?" would have
  answered honestly for the first group and optimistically for the second.

- **Backends stay described when their driver is missing.** A backend whose
  driver is absent is recorded as known-but-unavailable rather than left out,
  so `get_backend_info(...)["requires_install"]` answers in the one situation
  it exists for — nobody reads it while the backend is installed — and
  `create()` reports the missing driver instead of an unrecognised name.

  `get_available_backends()` reports canonical names with registration
  aliases collapsed — `postgres` once rather than `postgres`, `postgresql`
  and `pg` — so it is a list of backends rather than a list of spellings.
  The unknown-backend `ValueError` prints that same list, from the same call,
  so the two cannot drift apart.

- **`get_backend_info()` on `AsyncDatabaseFactory`**, which had none. The
  other two factories carried it, so the async one answered two of the three
  questions its siblings answer.

- **`dataknobs_data.backend_selection`** — `DEFAULT_BACKEND`,
  `select_backend()`, `available_backends()`, `backend_available()`,
  `backend_info()`, `normalize_backend()`, `register_backend()`,
  `build_backend()`, `module_installed()` and `is_default_backend()`, the
  answers the three factories previously each held their own copy of.
  All ten are re-exported
  from `dataknobs_data`, so a consumer with a `PluginRegistry` of their own
  backends gets the same provenance logging, the same alias collapsing and
  the same availability probing without reimplementing any of it —
  `module_installed` included, since `register_backend(installed=...)` takes
  the probe as a parameter and wrapping the default one should not mean
  reaching into a submodule. The module imports nothing from its own
  package, so it is safe to import from anywhere in it.

- **`AsyncDatabase.from_backend()` and `SyncDatabase.from_backend()` resolve
  the way the factories do.** They held a fourth copy of the same four steps
  and were not migrated with the other three, so a correctly spelled backend
  whose driver is absent came back as `Unknown backend: postgres` — the
  answer that sends the reader hunting for a typo in a name that is right.
  They now report what to install, list canonical names rather than every
  alias, and construct through `from_config()` like every other path.

- **`dataknobs_data.testing`** — deterministic vector draws, for this package's
  tests and for consumers testing their own `VectorStore` implementations.
  `vectors(count, dim, seed=0)` returns a `(count, dim)` float32 array,
  `vector(dim, seed=0)` its first row, and `text_embedding(text, dim=384)` a
  vector derived from the text, so the same text always yields the same one.

  Each call builds its own `numpy.random.Generator`. None of them reads or
  seeds the process-global RNG, so a draw in one test cannot shift what any
  later test draws.

  `chroma_embedding_function(dim=8)` returns a chromadb embedding function
  backed by `text_embedding`, for the document paths that embed text rather
  than accepting vectors. It exists so a test never falls through to
  chromadb's default, which downloads ~166 MB of model weights on first
  use — a cold runner fails on that rather than skipping, and no `skipif`
  can see a download coming. It must be passed on every open: measured on
  chromadb 1.5.9, a persistent collection reopened without it comes back
  holding the default embedding function, silently, whether or not the
  class is registered with chromadb's function table.

### Changed

- **`SyncFileDatabase` and `AsyncFileDatabase` leave a `<path>.lock`
  file beside their data file.** It is no longer removed when the lock
  is released, because removing it is what let two holders in: release
  hands the lock to a blocked waiter holding a now-nameless inode, and
  unlinking there lets the next acquirer create a fresh inode and lock
  that instead. Two instances of either backend in one process
  are also genuinely serialized now, which they were not before —
  `fcntl` record locks are owned by the process, so the second acquire
  used to be granted immediately.

- **`FileLock` is no longer reentrant.** One thread acquiring the same
  path twice now deadlocks where it previously succeeded. The old
  behaviour was not a feature: it worked only because `fcntl` grants the
  owning process a lock it already holds, which is precisely the defect
  the intra-process mutex above fixes — there was no way to keep it
  without keeping the hole. In-tree callers never nest, but the class is
  importable, and `from dataknobs_data.backends.file import FileLock`
  still resolves (to `dataknobs_common.locks.FileLock`, where it now
  lives so the vector stores can reach it too).

  Two other differences on that same surface. Holding the lock needs
  create-or-write permission on the directory even to read under it, so
  a caller on a read-only mount must degrade rather than fail. And
  `FileLock(path, timeout=...)` now bounds the wait — worth setting from
  a worker of the shared `asyncio.to_thread` executor, where an
  unbounded wait parks a pooled thread for as long as the holder runs.

- **A persisted vector-store file keeps the permissions it had.** The
  scratch-then-rename publish used to reset the mode to the umask
  default on every save, discarding any `chmod` a consumer had applied.
  It now carries the replaced file's mode across. A file the store
  creates for the first time is owner-only.

- **`ChromaVectorStore.update_metadata()` and `update_metadata_where()`
  return rows *matched*, not rows written.** Both previously returned
  the number of rows actually sent to chromadb, which now differs: a
  matched row whose requested state already holds produces an empty
  update payload, which chromadb rejects and which has nothing to send
  anyway, so it is counted but not written. `matched` is what the
  abstract contract asks for and what the other backends report.

- **`domain_id=""` scopes on every backend.** `PgVectorStore` guarded
  its column predicates on truthiness while the metadata-carrying
  backends tested `is None`, so a store configured with an empty-string
  domain isolated on three backends and ran completely unscoped on the
  fourth. `VectorStoreConfig.domain_id` is `str | None` and never
  required a non-empty value, so the config was reachable. One shared
  predicate now decides for all four — a tenant boundary that
  disappeared on the backend swap it exists to survive was the worst
  available failure mode.

- **A configured `domain_id` now scopes the id-keyed operations too.**
  `get_vectors()`, `delete_vectors()`, `update_metadata()`,
  `add_vectors()`, `add_documents()` and `metadata_fields()` address
  rows by id (or not at all) and so built no filter, which left the
  tenant scope binding only the surfaces that take one. The write verbs
  answer differently from the reads and are described under *Fixed*. A scoped store answered for any id in the collection, and
  `metadata_fields()` returned the union of every tenant's key names.
  All four are now confined to the configured domain on every backend,
  and an out-of-domain id is answered exactly as an absent one — so a
  caller cannot distinguish "not here" from "not yours".

  **This is a behaviour change.** Code that used a scoped store to reach
  rows outside its domain — knowingly or not — now gets `(None, None)`
  from `get_vectors()` and no effect from the other two. Use an
  unscoped store, or one scoped to the row's own domain, where that
  reach was intended. Unscoped stores are unaffected.

- **An empty `add_vectors()` batch is a no-op on every backend.** It
  writes nothing and returns `[]`. Previously the four disagreed, and
  one of them corrupted the store: `MemoryVectorStore` minted an id for
  a zero-dimension vector and grew by a row, `FaissVectorStore` raised a
  bare `AssertionError` with no message, and `ChromaVectorStore` raised
  `ValueError` or `IndexError` depending on whether the caller passed
  `[]` or `np.array([])`. An empty batch is something a caller produces
  rather than intends — a comprehension that filtered everything out —
  so the guard belongs here rather than at every call site.

- **`VectorStore.update_metadata()` documents its replace contract on
  the ABC.** It said only "New metadata for each vector", and that
  ambiguity is why one backend read it as a merge. The base class now
  states that the supplied dict becomes the row's metadata outright,
  that a configured `domain_id` survives the replacement, and that an
  out-of-scope id is not updated.

- **`ChromaVectorStore.update_metadata()` now replaces a row's metadata
  instead of merging into it.** A key omitted from the supplied dict is
  removed, matching `MemoryVectorStore`, `FaissVectorStore` and
  `PgVectorStore` and the "new metadata for each vector" the base class
  documents. chromadb's own `update` merges, and nothing compensated — so
  a consumer clearing a key by omitting it got the key removed on three
  backends and silently retained on the fourth, from identical code
  against a config-selectable store.

  Code relying on the merge to perform a partial update needs to supply
  the full replacement dict, or use `update_metadata_where()`, whose
  contract is a merge and is unchanged.

- **A file `persist_path` written by two overlapping instances now
  raises instead of silently discarding one of them.** `save()` — and
  the implicit one inside `close()` — serializes the instance's whole
  in-memory state over the file, so two stores holding one path with
  overlapping lifetimes each wrote a snapshot that had never seen the
  other's rows, and the earlier writer's rows were gone from disk
  entirely. A store now records the file's identity when it reads or
  writes it and raises
  `dataknobs_common.exceptions.ConcurrencyError` rather than overwrite
  a file that changed underneath it. Sequential lifetimes are
  unaffected and keep appending, and a single writer saving repeatedly
  is unaffected. Concurrent writers need a backend that supports them,
  such as `pgvector`.

  This covers **`FaissVectorStore` and `MemoryVectorStore` alike** —
  both persist the same way, so both had the same defect, and the guard
  lives on `VectorStoreBase` rather than in either of them. Three
  things follow that consumers will notice:

  * `close()` now persists only a store that was **mutated**. An
    instance opened to read writes nothing on teardown. This is load
    bearing rather than an optimization: such a write moves the file's
    identity, which would make the instance actually holding new rows
    refuse to save them.
  * `save(force=True)` overwrites deliberately, accepting the loss of
    whatever the other writer persisted. It is the way out of a
    refusal, which otherwise repeats on every subsequent save because
    what it compares against has not moved.
  * The check is explicitly **best-effort** — modification time, size
    and inode. Two writes inside one filesystem timestamp tick that
    produce the same size are indistinguishable, so this catches the
    common accident and is not a lock.

- **A post-filtered Chroma search escalates its fetch instead of
  settling for one over-fetch.** The multiplier is also now one shared
  policy: `ChromaVectorStore` held two hard-coded copies of `k * 4`, and
  both come from `VectorStoreBase._overfetch_sizes`. Where the caller
  can bound the search — Chroma's `collection.count()` is native and
  O(1) — the sequence doubles up to the whole collection rather than
  stopping at the first size, so the answer becomes exact rather than
  merely over-fetched. A sparse filter therefore costs several
  round-trips plus one `count()`; declaring the key in
  `scalar_metadata_keys` pushes the predicate down and avoids both.
  `dataknobs_bots`' knowledge-layer over-fetch is deliberately *not*
  merged into it — that one compensates for tombstone visibility rather
  than for scope, and coupling them would tie the knowledge layer's swap
  semantics to a store constant.

- **`UserStateStoreConfig.backend` now defaults to `None`, not `"memory"`.**
  The typed default was forwarded unconditionally, so a config that named
  no backend reached the factory as an explicit choice and the absence was
  consumed one frame above the only code positioned to report it — an
  unpersisted store, silently, for a config whose author may only have
  meant to leave the choice to the deployment. The key is now forwarded
  only when the config names one. Code reading `config.backend` and
  expecting a string must handle `None`, which means "not chosen here".


- **A config with no `backend` key now logs at WARNING.** It was INFO — the
  same line, naming the same backend, as an explicit `backend: memory` — and
  on `AsyncDatabaseFactory` there was no line at all. The two are not the
  same event. One is a deployment choosing an in-process store; the other is
  what is left when a config arrives empty, and an empty config handed to a
  factory does not fail. It produces a store that answers every query with
  zero results and loses everything when the process restarts.

  An explicit `backend: memory` is still INFO, which is what keeps the
  WARNING meaning something. The object built is identical either way — that
  identity is what made the difference invisible.

- **`get_backend_info()` answers for an alias.** An alias carries no registry
  metadata of its own, so asking about `pg` returned `{}` while every other
  question about it answered for postgres. It resolves to the key describing
  the same backend.

- **The unknown-backend `ValueError` lists canonical names**, where it
  previously listed every registered spelling. The three lead sentences are
  unchanged, including `AsyncDatabaseFactory`'s deliberately distinct one —
  an unrecognised name there usually means the backend exists without an
  async variant, which is worth saying differently from "you typed it wrong".

- **Backend-selection log records now come from
  `dataknobs_data.backend_selection`.** They were emitted by
  `dataknobs_data.factory` and `dataknobs_data.vector.stores.factory`, so a
  consumer routing or filtering by logger name needs to add the new one.

- **`VectorStoreFactory.create()` reports a missing driver differently.** It
  used to build the store, catch the `ImportError` the store raised from
  `_setup`, regex the text for a `pip install X` and re-emit it as
  `Faiss backend requires faiss-cpu` — degrading to `Backend 'faiss' has
  missing dependencies` whenever that pattern did not match. A store whose
  driver is absent is now refused before construction, with the same
  `ValueError` the database factories raise:
  `Backend 'faiss' is known but not available here. Install with: pip
  install faiss-cpu`. Code matching the old text needs updating; code
  catching `ValueError` does not.

- **A `vector_store` section naming an uninstalled backend still validates.**
  `StructuredConfig.validate()` resolves the section's config class through
  the same registry `create()` uses, so gating registration on the driver
  made a valid `backend: faiss` section resolve to nothing on a machine
  without `faiss-cpu` — reported as matching no known variant, which reads
  as a misspelled discriminator. Whether a config is well-formed does not
  depend on which optional drivers the machine reading it happens to have.
  A known backend that cannot be built here now skips validation of its
  section; only an unregistered name is still an error.

- **A `backend` key that is present but unusable says which way it is
  unusable.** `backend: null`, `backend: ""` and a non-string all rendered
  into `Unknown backend type: <value>`, which reads as a backend of that
  name and sends the reader looking for a spelling mistake. `backend: null`
  additionally raised `AttributeError` from the config-validation path,
  where the construction path raised `ValueError` — the two read the config
  through one function now, so they classify it identically. Names are
  stripped and lowercased on both paths.

- **A registered object that cannot be built from a config is reported as
  such.** `PluginRegistry` accepts any callable, while the database
  factories require the class form; a bare function reached
  `.from_config` and raised `AttributeError: 'function' object …` from
  inside the factory, naming nothing that would lead back to the
  registration. It now raises a `ValueError` naming both.

### Fixed

- **The scratch sweep read its target's name as a glob pattern.** A
  `persist_path` is a filename, so one containing `[`, `?` or `*` was
  interpreted rather than matched — the sweep stopped finding its own
  orphaned scratch files, reopening the unbounded leak it exists to
  close, and started matching a different file's. The name is now
  escaped.

  It also matched any target whose name merely *begins* with this one,
  so a store persisting to `idx` could unlink a live scratch file
  belonging to one persisting to `idx.pkl` — a different target, under
  a lock the sweeping store does not hold, whose writer is about to
  rename it. The scratch token is now required to be dot-free, which
  `mkstemp`'s alphabet guarantees for this target's own files.

  Sweeping moved from the save bracket to the publish itself, which is
  the only thing that creates scratch files and the only one that knows
  every path being written: a two-file store's side-car leftovers used
  to be reached, when they were reached at all, by the prefix looseness
  above.

- **The rename flush covered one directory, not each.** Both stores
  publish siblings, so flushing the first published path's directory was
  right by coincidence; a store publishing into two made only the first
  rename durable. Deduplicated by directory now, which is the same one
  flush in practice and the right one for a store inheriting the
  bracket.

- **`save(force=True)` called a file that never existed "unchanged".**
  True about the loss — there is none — but "unchanged" describes a
  file, and the WARNING is what an operator reads to find out what a
  destructive flag just did. Reported as no file at that path.

- **`fsync` before publishing was a silent no-op on Windows.** The
  staged file was opened `O_RDONLY` to flush it, and Windows implements
  `os.fsync` as `_commit`, which rejects a read-only descriptor — so
  the crash-durability guarantee was absent there, swallowed into a
  debug line. Opened `O_WRONLY` now; nothing is written through the
  handle.

- **A half-landed publish left a symlinked store refusing every save.**
  `FaissVectorStore` writes an index and a `.meta` side-car; if the
  second rename fails after the first has landed, the store has
  replaced the tracked file without reaching its identity stamp, so it
  refreshes the stamp on the way out — otherwise every later save
  raises `ConcurrencyError` naming a conflicting writer that does not
  exist, with `save(force=True)` the only escape.

  That recovery re-derived the tracked path from `persist_path`, which
  is not resolved, and compared it against the paths it had published,
  which are canonical. Through a symlink the two never matched, so the
  branch never ran — in exactly the layout resolving was introduced
  for, a stable name pointing at versioned storage. The publish is now
  told which path carries the stamp instead of deducing it.

- **A compressed file database locked a path nothing read or wrote.**
  `SyncFileDatabase` / `AsyncFileDatabase` built their `FileLock` before
  applying the `.gz` suffix a configured `compression` implies, so
  `{"path": "data.json", "compression": "gzip"}` wrote `data.json.gz`
  while locking `data.json.lock`. The same data file reached the other
  way — `{"path": "data.json.gz"}`, gzip auto-detected — locked
  `data.json.gz.lock`, so two instances over one file were serialized
  by nothing. `FileLock` resolves symlinks and keys its mutex by inode
  to guarantee one file gets one lock however it is spelled; this
  defeated all of it from the caller's side by naming the wrong file.

  Path, format, compression and handler are now resolved together, by
  one function both backends call, and the lock is built from the
  result. They are interdependent — a `.gz` suffix names the
  compression, the stem beneath it names the format, and a configured
  compression renames the file — and the two `_setup` bodies had
  derived them apart, identically, which is why the defect was in both.

  A temp database with `compression` set also leaked the name
  `tempfile` reserved: `close()` removed the compressed file and its
  lockfile but not the `.json` stub beneath, one `/tmp` entry per
  process. The stub is what keeps the compressed name unique, so it is
  held until `close()` rather than dropped at setup.

- **Two single-file vector stores over one `persist_path` could both
  write, with neither raising.** `FaissVectorStore` and
  `MemoryVectorStore` refuse to overwrite a file that changed since
  they read it — but the check and the write it guards ran on a worker
  thread with a whole serialization between them, so two instances both
  passed the check before either wrote. The second replaced the first's
  file with a snapshot that had never seen its rows, and the refusal
  that exists to prevent exactly that never fired.

  The check, the write and the stamp that follows are now held under
  `dataknobs_common.locks.FileLock` on a sibling `<persist_path>.lock`,
  so the second writer meets a file that has already moved and raises
  `ConcurrencyError` as documented. This closes the same-process case
  as well as the cross-process one: the per-instance `asyncio.Lock`
  could never see a second instance, and POSIX record locks alone do
  not exclude two threads of one interpreter.

  The `.lock` file is created on the first save or load and left in
  place; the lock is advisory and local-filesystem only, so a networked
  mount carries the same caveat the identity check already did.

- **`load()` could run inside the store's own `save()`.** The read ends
  by stamping two fields the save path owns, so a load landing mid-save
  declared the store in step with a file the save had not written yet —
  after which `close()` skipped persisting a mutation nobody wrote. For
  FAISS it was also a torn read: the index and its `.meta` side-car are
  published by two renames, and a reader between them paired a new
  index with a stale side-car. `load()` now takes the same locks the
  save does.

- **Concurrent publishes collided on one scratch file.** Every writer of
  a path staged to the same `<file>.tmp`, so one wrote over the other's
  bytes and the loser's cleanup could unlink a file the winner was about
  to rename — turning a silent clobber into a spurious
  `FileNotFoundError`. Each write now stages to a uniquely named scratch
  file in the target's own directory.

  Unique names have to be cleaned up rather than overwritten, so two
  things do that. A write that raises — an unpicklable value, a full
  disk — has its scratch file removed, where the cleanup previously ran
  over a list built only from writes that *succeeded* and left the
  partial snapshot behind. And a scratch file left by a process killed
  mid-save is swept by the next save of that target, under the lock that
  guarantees no live writer owns it.

- **A symlinked `persist_path` is written through, not replaced.**
  Publishing is `os.replace`, which replaces the *symlink* rather than
  following it: the first save turned a stable name pointing at
  versioned storage into a regular file holding that store's snapshot,
  while the versioned file it had pointed at kept the old one — two
  files silently disagreeing, with nothing to say which was live. The
  store now resolves `persist_path` once and derives everything from
  the result, so the index, FAISS's `.meta` side-car and the lockfile
  all land beside the resolved target rather than splitting across two
  directories.

  This is also what makes the lock hold. `FileLock` takes its lockfile
  beside the resolved target so two spellings of one file contend for
  it; a save that destroyed the symlink moved the lockfile with it, so
  two writers were serialized until the first write and not after.

- **A published file is flushed before the rename that publishes it.**
  `os.replace` is atomic against a concurrent reader but not against
  power loss: on a journalled filesystem the rename metadata can reach
  the disk while the data it names has not, leaving a truncated file
  that has already replaced a known-good one. The file and the directory
  entry are now both `fsync`ed, so staging protects against a power cut
  and not only against a crashed process.

- **A read-only `persist_path` directory no longer refuses to load.**
  Holding the file lock means creating or opening `<path>.lock`, so
  taking it on the read path made a *load* require write access that a
  load never needed — an index baked into a read-only image layer, or
  served from a read-only mount, stopped opening. `load()` now falls
  back to an unlocked read and logs at `WARNING`. Only the read path
  does: nothing can be published into a directory this process cannot
  write, so there is no concurrent writer to exclude, while `save()`
  keeps the hard lock because there the write *is* what needs excluding.

  That fallback is bounded by the directory being unwritable, not by
  the lock having failed. Any other reason it fails — a lockfile owned
  by another uid, `ENOLCK` from an NFS mount without `lockd`, `EMFILE`
  from descriptor exhaustion — leaves a directory that *is* writable,
  so a writer to exclude can exist and an unlocked read can return a
  half-published state. Those raise, with a message naming the lock and
  the umask that usually causes the first of them.

- **`save(force=True)` returned silently.** It is a deliberate
  destructive bypass of the staleness check, and it is now logged at
  `WARNING` every time, saying whether anything was actually discarded
  — the line an operator wants when asking where the rows went. A file
  that is *gone* is reported as such rather than as a discarded write:
  both fail the identity comparison, but only one of them had another
  writer's rows in it.

- **A temporary file database no longer removes its lockfile while an
  operation holds it.** `close()` unlinks the generated file and its
  `<path>.lock`, which is correct for a path belonging to one instance,
  but it ran outside the instance lock — so a `close()` concurrent with
  an in-flight write removed the lockfile that write was holding, which
  is the handover defect `FileLock` was fixed to stop causing. Both the
  sync and async backends now clean up under the lock every other
  operation takes, through one shared helper rather than two copies.

- **`update_vectors()` no longer resets a row's `created_at`, or destroys
  rows on a refused batch.** It was implemented as `delete_vectors()`
  followed by `add_vectors()`. The delete bought nothing — `add_vectors()`
  already replaces a row's metadata outright on every backend, which is
  the only thing the delete guaranteed — and it cost two things.

  It took the row's timestamp tracking with the row, so the re-add had
  nothing to preserve and stamped a fresh creation date. That breaks the
  documented rule that `created_at` survives every write to a tracked id,
  in the way the null-timestamp rationale warns about: a re-ingest sweep
  built on `update_vectors()` rewrote every row's creation date to the
  moment of the sweep, after which nothing could tell a fabricated date
  from a real one.

  And under a configured `domain_id` it lost data. A scoped
  `delete_vectors()` skips an out-of-domain id and deletes the rest,
  while `add_vectors()` refuses the batch outright — so a batch mixing
  the caller's own ids with one it does not own deleted the caller's rows
  and then declined to put them back, reporting an id the caller had not
  asked to lose. `update_vectors()` is now an alias for `add_vectors()`.

- **A scoped write no longer narrows a row that belongs to several
  domains.** Scope membership follows the four-quadrant rule, so a row
  tagged `["t1", "t2"]` belongs to both — and the write guard, which
  resolves membership the same way, admits a `t1`-scoped store's write to
  it. But the write-path default re-applied the configured scope as a
  *scalar*, so the admitted write replaced `["t1", "t2"]` with `"t1"` and
  the co-owner silently lost the row. Reachable through `add_vectors()`,
  `add_documents()` and `update_metadata()` on Memory, FAISS and Chroma;
  `PgVectorStore` keeps `domain_id` in a scalar column and cannot hold
  the shape. A write that does not mention `domain_id` now preserves the
  row's own value rather than re-stamping the configured one.

- **Declaring the configured scope key in `scalar_metadata_keys` no
  longer splits `ChromaVectorStore` against itself.** `scalar_metadata_keys`
  is a promise about stored values that the write path cannot keep for
  `domain_id`: the configured scope is a default rather than an override,
  so a caller can store a list there through the ordinary API. A list is
  stored sentinel-encoded, so the native `$eq` the declaration enables
  matched nothing — `count()` and `search()` went blind to a row that
  `get_vectors()` still returned and `clear()` could not remove. The
  scope key now stays in the post-filter however it is declared.

- **A `PgVectorStore` batch write is now atomic.** `add_vectors()` inserts
  row-by-row over a pooled connection, and asyncpg gives a bare `execute`
  its own implicit transaction — so any mid-batch failure (a bad
  `chunk_index`, a dimension mismatch, a serialization error) committed
  every row before it and left the caller retrying on top of a
  half-applied write. The loop now runs inside one transaction.

- **A malformed UUID id names itself on a scoped `PgVectorStore`.** The
  ownership probe a scoped store runs before its inserts binds the whole
  id array, and Postgres answers a malformed element with a message the
  guided-error wrapper rendered by interpolating that entire array. Only
  scoped stores were affected; `delete_vectors()` had validated
  client-side for exactly this reason, and `add_vectors()` now does too.

- **A consumer value under a reserved timestamp key can no longer become
  a `ChromaVectorStore` row's creation date.** Reserved keys were kept out
  of storage only by the stamping step overwriting them, and stamping
  returns early for a row the store does not yet track — so on a
  collection written before this backend tracked timestamps, a numeric
  value under the reserved key was stored and read back as that row's
  real `created_at`. The keys are now dropped where every write path
  already funnels, at the encoding boundary.

- **Re-adding an id on `ChromaVectorStore` now replaces that row's
  metadata instead of merging into it.** `add_vectors()` and
  `add_documents()` upsert on id conflict, and chromadb's `upsert`
  merges the metadata it is given into what is already stored — a key
  the caller omits survives. So re-adding `id="x"` with `{"rev": 2}`
  over a stored `{"tenant": "A", "rev": 1}` left `tenant` behind on this
  backend while Memory, FAISS and pgvector replaced the row outright,
  and re-adding with no metadata at all kept the entire prior dict. A
  consumer correcting a row's metadata got the correction on three
  backends and a silent merge on the fourth, with the stale keys still
  answering filters. Both write paths now name the departing keys with
  a `None` value to delete them, the same mechanism `update_metadata()`
  already used.

- **A scoped store can no longer capture another domain's row by
  writing its id.** `add_vectors()` and `add_documents()` are id-keyed
  like the read verbs, but were not scoped: because the row they write
  carries the configured `domain_id`, writing an id another domain owned
  destroyed the original and relabelled the replacement into the
  caller's domain — the victim's `count()` dropped by one and nothing
  recorded that it happened. On pgvector the capture was explicit in the
  SQL, whose `ON CONFLICT` clause assigns `domain_id` from the incoming
  row; on Chroma and Memory the stolen row also inherited the victim's
  `created_at`.

  All four backends now raise `VectorDomainScopeError` (new, exported
  from `dataknobs_data.vector`; subclasses `ValueError`) before writing
  anything, so a rejected batch leaves no partial state. A row carrying
  no domain at all is refused on the same grounds — every scoped read
  already treats it as absent. Unscoped stores are unaffected and remain
  the way to address a whole collection deliberately.

  **This is a behaviour change** for a scoped store that was writing
  ids outside its domain; that write is now an error rather than a
  silent capture.

- **A row belonging to several domains is no longer visible to half its
  own store.** Scope membership follows the same four-quadrant rule as
  any other metadata key, so a row whose `domain_id` is a list belongs
  to every domain in it — which the filter-keyed surfaces always
  honoured. The id-keyed check compared with `==` instead, so `count()`
  reported a row that `get_vectors()` called absent, `delete_vectors()`
  refused, and `clear()` then removed anyway. Both halves now resolve
  the scope through one evaluator. pgvector is unaffected: its
  `domain_id` is a scalar column and cannot hold the shape.

- **`add_documents([])` is a no-op on `ChromaVectorStore`, and the
  id-keyed verbs accept an empty id list.** `add_documents` never got
  the empty-batch guard its `add_vectors` sibling has, and
  `get_vectors([])`, `delete_vectors([])` and `update_metadata([], [])`
  reached chromadb's id validator, which rejects an empty list. All four
  raised `ValueError` on Chroma alone while the other three backends
  returned the empty answer, so a consumer whose code was correct
  everywhere else crashed after a backend swap.

- **`update_metadata()` no longer pushes a row out of its own domain.**
  On Memory, FAISS and Chroma the configured `domain_id` lives *in* the
  metadata dict, and `update_metadata()` replaces that dict wholesale —
  so a caller updating one field, without restating a scope key it has
  no reason to know about, silently unscoped the row. The row then
  vanished from `count()`, `search()` and `update_metadata_where()`, and
  could not even be deleted: a scoped `clear()` resolves to
  `{"domain_id": <configured>}`, and an absent key never matches a
  filter. It became an orphan that only an unscoped store could still
  see. The write-path default that `add_vectors()` applies is now
  applied here too. pgvector was never affected — its `domain_id` is a
  column the metadata write does not touch.

- **`ChromaVectorStore` no longer invents a `created_at` for a row that
  predates timestamp tracking.** An update stamped the current time into
  `created_at` whenever the row had none, so a single
  `update_metadata_where(None, ...)` migration sweep would record every
  legacy row as created at the moment of the sweep, with nothing left to
  distinguish a fabricated date from a real one. A write establishes
  tracking; an update no longer does — matching Memory and FAISS, which
  guard on the row having a side-car entry, and pgvector, which leaves a
  `NULL` `created_at` alone.

- **`ChromaVectorStore.add_vectors()` no longer discards a write to an id
  the store already holds.** It reached chromadb's `add`, which drops a
  duplicate id silently — no exception, no warning, the original vector
  and metadata retained. Re-adding an existing id is an upsert on every
  other backend, so a consumer correcting an embedding got the correction
  on three backends and kept the stale vector on the fourth, with nothing
  to indicate which had happened. `add_documents()` had the same defect
  and is fixed with it.

- **`ChromaVectorStore.add_documents()` now applies the configured
  `domain_id` to the rows it writes.** Its sibling `add_vectors()`
  defaults the configured domain into every row; this path did not, so a
  store scoped by `domain_id` wrote rows carrying none — and every scoped
  read then filtered them back out. `count()` omitted a document the store
  had just written, and `search_documents()` for that document's own text
  returned some other row.

- **`ChromaVectorStore.search(filter=...)` under-returned for the same
  reason, at a wider window.** A filter that cannot be pushed down is
  applied in Python *after* Chroma has truncated to `n_results`, and
  over-fetching a fixed `k * 4` only moves the threshold: a filter
  matching fewer than one candidate in four still lost rows, and a
  sparse one returned nothing at all while `count(filter=...)` reported
  many matches. The fetch now escalates to the collection size, so a
  filtered search returns a full `k` whenever `k` rows match. Note that
  a filter is post-filtered *unless* its key is declared in
  `scalar_metadata_keys`, which defaults to empty — so this was the
  default path, not an unusual one.

- **`ChromaVectorStore.search_documents()` scored every store as though
  it were cosine.** The collection is created with `hnsw:space` from the
  configured metric, so a store configured `euclidean`, `l2`,
  `dot_product` or `inner_product` receives distances in that metric —
  but this method applied `1 - distance` unconditionally, reporting
  *negative* scores for any L2 distance above 1. `search()` had the
  correct per-metric conversion all along; the two now share one, so
  they cannot disagree again.

- **`ChromaVectorStore.search()` and `get_vectors()` raised `TypeError`
  on `include_timestamps`.** The argument is on the `VectorStore` ABC
  and every other backend accepted it, so passing it broke exactly the
  runtime backend swap the filter-semantics doc promises. Both accept it
  now, and answer from values this backend really tracks — see the
  timestamp-tracking entry under *Added*.

- **Consumer metadata is no longer shared between a store and its
  caller, in either direction.** On Memory and FAISS a caller could edit
  a stored row without calling a mutator — `search()` and `get_vectors()`
  handed back the live `metadata_store` entry, and `update_metadata()`
  kept the dict it was given — while Chroma and pgvector, which
  serialize at their boundary, were unaffected by identical calling
  code. Both directions are now copied, and the copy is **deep**: a
  shallow one leaves `result["tags"].append(...)` reaching the store,
  which is the same defect one level down and the level at which it is
  actually hit. This covers the ranked read, the id-keyed read,
  `add_vectors()`, `update_metadata()` and `update_metadata_where()` —
  the last of which merged one `set_` into every matched row, so a
  nested value inside it was shared by the caller *and* by every row the
  filter selected.

  Two things worth knowing. Copies are taken per stored row and per
  *returned* row, never per scored candidate, so a filtered search over
  a large corpus does not pay for the rows it discards. And a caller
  that was relying on the old aliasing to mutate a store in place must
  now call a mutator — that path was never the contract on all four
  backends, but it did work on two of them.

- **`VectorStore.get_vectors()` is annotated to return what it returns.**
  The ABC declared `list[tuple[np.ndarray, dict | None]]`, but every
  backend yields `(None, None)` for an id it does not hold — that is the
  documented behaviour, and it is what keeps the result positionally
  aligned with `ids`. `FaissVectorStore` and `PgVectorStore` had each
  widened it locally; the ABC and `MemoryVectorStore` now agree with
  them. Type-checked consumers unpacking the vector may need a `None`
  branch they always needed at runtime.

- **A failed `.meta` write left a FAISS store unloadable.** The index
  file and its side-car were each written directly over their targets,
  so a `.meta` that failed to serialize — an unpicklable value in
  consumer metadata, a full disk — had already consumed the index write,
  and left behind a truncated side-car that the next reader could not
  load at all (`EOFError`). It also stranded the instance's identity
  stamp on a file it had itself replaced, so every later `save()` raised
  `ConcurrencyError` about a conflict that never happened. Both files
  are now written to scratch siblings and renamed into place only once
  every write has succeeded, so a failure leaves the previous state
  intact. `MemoryVectorStore` writes the same way, for the same reason.

  Renaming is atomic per file but not across the pair, so the second
  rename can still fail once the first has landed — leaving this
  instance as the file's last writer with no stamp to show for it, and
  every later `save()` refusing over its own write. A store now
  re-reads the file's identity on the way out of a failed publish while
  staying dirty, so the next `save()` or `close()` retries instead of
  demanding `save(force=True)` — a call that exists to discard another
  writer's rows, and no way to recover from a failure you caused
  yourself.

- **Overlapping `save()` calls on a *single* store could raise
  `ConcurrencyError` against themselves.** The staleness check and the
  write it guards are two operations on a worker thread, so an autosave
  overlapping `close()` — or a bare `asyncio.gather` — could have one
  save stat the other's half-written file. Saves are now serialized per
  instance; cross-instance conflict, which is what the check exists to
  detect, is unaffected.

- **`FaissVectorStore.search(filter=...)` applied the filter after the
  index had already truncated to `k`.** A filtered search returned only
  the matching rows that happened to fall inside the global top-`k`
  window — frequently none of them — while `count(filter=...)` reported
  the full number the store held, so a populated store simply retrieved
  nothing and said nothing about it. It now selects the matching rows
  from `metadata_store` and scores them directly from the vector
  side-car, returning a full `k` whenever `k` rows match, in the order
  and with the scores an unfiltered search would have given them. This
  matches `MemoryVectorStore` and `PgVectorStore`, which is what the
  cross-backend semantics doc already promised.

  Most visible on a store configured with a `domain_id`, where the
  scope is composed into every call and so every search was a filtered
  one, and worst where the configured tenant is small relative to its
  co-tenants. But no scoping was needed to reach it: any
  caller-supplied `filter=` whose matches sat outside the unfiltered
  top-`k` was affected.

  Filtered search is exact on every index type as a result, including
  `hnsw` and `ivfflat`, and no longer uses the index — see
  `vector-filter-semantics.md` for what that costs and when to prefer
  `pgvector`. Unfiltered search is unchanged.

- **`is_default_backend()` reads the default's aliases when given a
  registry.** Without one it compares names, so a config spelling the
  default as `mem` read as naming something else and its caller took the
  non-default branch — for a backend the factory resolves to the same
  class. Pass the registry you would have built through wherever the
  answer selects between code paths rather than between log lines; alias
  identity is then the registry's answer rather than a second list here.

- **`backend_info()` called a metadata-less backend unrecognised.** It read
  metadata and treated a falsy result as "never heard of it", which is the
  wrong answer for a backend declared unavailable without any —
  `declare_unavailable` accepts `metadata=None`. The one state this
  function exists to describe was reported as a typo. It now asks the
  registry whether the name is known.

- **A `vector_store` section for an uninstalled backend is checked against
  its real schema where that schema is reachable.** The resolver returned
  `SKIP_VALIDATION` for every backend whose driver was absent, which made
  *which checks a config gets* a property of the machine reading it. Every
  optional store here guards its driver behind a module-level flag and so
  imports without it; the schema is read off that class, through the same
  loader the construction path uses. `SKIP_VALIDATION` is now reserved for
  a backend whose module genuinely cannot be imported. (No config changes
  verdict today — `from_dict` is permissive enough that both answers accept
  the same sections — so this pins the answer rather than tightening it.)


- **The async `sqlite` backend recorded `requires_install: False`.** It is on
  `aiosqlite`, which ships in the `sqlite` extra; only the sync variant is on
  stdlib `sqlite3`. The two shared a metadata block that described the sync
  one, so the async backend reported needing no installation while having a
  driver that can be absent.

- **`SyncPostgresDatabase.close()` closed nothing.** The body set
  `_connected = False` and carried a comment giving the reason — "PostgresDB
  manages its own connections via context managers". That is false: psycopg2's
  `with conn` is a transaction scope, not a close, and the `PostgresDB` it
  wraps had no `close()` to delegate to. Nothing surfaced as exhausted
  connections because CPython reclaimed each connection when the frame exited,
  which left the method's own contract unmet rather than satisfied. It now
  closes the `PostgresDB` it owns, through `close_if_owned_sync`.

  The same change removes a full TCP+auth handshake from every CRUD operation:
  `PostgresDB` now reuses one connection, so a read and a write share a
  backend instead of each opening their own.

- **Attributes assigned `None` in `__init__` were typed as `None`.**
  `SyncPostgresDatabase.db` and `.query_builder` are both set in `connect()`,
  so mypy read each as `None`-typed and every use of them — `self.db.query(...)`,
  `self.query_builder.build_search_query(...)` — as an error against `None`,
  with the surrounding bodies written off as unreachable and therefore never
  checked at all. Both now declare the type they hold.

- **`vector_search` passed a pandas `Series` where a row `dict` was declared.**
  Its three sibling loops convert with `.to_dict()` first; this one did not.
  It survived because a `Series` answers `.get`/`in`/`[]` the way a mapping
  does, and would have stopped surviving the moment the shared serializer used
  anything a `Series` implements differently. All four sites now go through one
  conversion helper.

- **Connection parameters lost their types at a dict boundary.** The five
  values passed to `PostgresDB` are individually typed on the config class, but
  collecting them into an unannotated dict joined them to `object` — which
  neither `PostgresDB` nor `validate_database_name` accepts. The dict is now
  declared per key, and read by key rather than through `.get(key, default)`:
  the declaration is total and every key is populated, so each default was
  unreachable while reading as though it still applied.

- **`connect()` replaced its `PostgresDB` without closing the first one.** When
  the initial connection fails because the target database does not exist and
  `ensure_database` is enabled, the database is created and the connection
  reopened — which rebound the attribute and left the previous object to the
  garbage collector. It holds no live connection on that path, so nothing
  leaked in practice, but it was the one construction path not applying the
  ownership rule the rest of the class follows.

## v0.8.0 - 2026-08-11

### Added

- **`dataknobs-data[chroma]`, `[faiss]`, and `[pgvector]` extras** splitting
  the former all-or-nothing `vector` extra, so a consumer can install just
  the vector store it uses. Previously reaching FAISS or pgvector also
  pulled chromadb, which carries an unfixed pre-authentication code
  injection advisory (GHSA-f4j7-r4q5-qw2c / PYSEC-2026-311, CVSS 9.3, no
  upstream fix as of 2026-08-05 and no release above the affected range);
  `dataknobs-data[faiss]` and `dataknobs-data[pgvector]` avoid it
  entirely. `[pgvector]` carries `asyncpg`, the transport `PgVectorStore`
  lazy-imports.

  `dataknobs-data[vector]` is retained as a roll-up of all three and
  resolves to exactly the same distributions as before, so existing
  installs are unaffected; `dataknobs-data[all]` likewise continues to
  include every backend, chromadb among them. For the full install minus
  Chroma, use
  `dataknobs-data[postgres,sqlite,duckdb,s3,elasticsearch,parquet,faiss,pgvector]`.

  This package owns the vector stores, so these extras are the single
  source of their dependency floors — `dataknobs-fsm` and
  `dataknobs-bots` now forward to them instead of re-pinning the drivers.

### Security

- **Postgres now maps a non-duplicate constraint violation at all.** It caught
  `UniqueViolation` by type and nothing else, so a `NOT NULL`, `CHECK`, or
  `FOREIGN KEY` failure was never mapped: the raw driver exception propagated,
  a caller's invalid write came back as a 500 rather than the 422 it is, and
  psycopg2's text for a `CHECK` violation carries a `DETAIL:` line quoting
  **the failing row** — so the rejected value travelled in an exception a
  library caller is likely to log.

  Both drivers expose the distinction as an exception type, which is more
  precise than the text matching the other backends need, so the split is
  `UniqueViolation` / `UniqueViolationError` first and then the
  `IntegrityError` / `IntegrityConstraintViolationError` base — catching the
  base rather than naming each constraint kind, so one not listed still maps.
  Six sites, sync and async.

  The structural guard did not catch this because it checks that no backend
  *constructs* `RecordValidationError` itself, and postgres constructed
  nothing. Elasticsearch, the other backend that never calls the factory, is
  correct as-is: it has no `NOT NULL` or `CHECK` to violate, so a version
  conflict is the only write rejection it can produce.

- **A constraint violation no longer answers with the schema that rejected
  it.** All eight SQL sites that map a non-duplicate constraint error built
  their message from `str(driver_exception)`, and a driver names what it
  enforced: `NOT NULL constraint failed: records.tenant_secret`.
  `RecordValidationError` is a `dataknobs_common.exceptions.ValidationError`,
  which the `dataknobs-bots` API layer returns to the caller as a 422 with its
  message shown — so a rejected write published a piece of the storage schema.

  The eight sites now raise through one `constraint_violation_error()` factory
  in `sql_base.py`, beside the `is_duplicate_key_error()` predicate they
  already share: eight independent copies is why one wrong message was wrong
  in eight places. The message names the record where the caller knows which
  one it was (a batch write does not — the driver reports the constraint, not
  the row), and the driver's text stays on `__cause__`, in the traceback a
  library caller sees and in the line the API handler logs.

- Re-verified the accepted GHSA-f4j7-r4q5-qw2c / PYSEC-2026-311
  (CVSS 9.3, pre-authentication code injection via the
  `/api/v2/.../collections` endpoint) against the `chromadb>=1.0.0`
  floor (extra: `vector`), flagged again at the floor resolve. As of
  2026-08-05 the advisory still affects 1.0.0–1.5.9 with no upstream
  fix, and 1.5.9 remains the latest release, so no floor bump can
  clear it. Risk accepted unchanged: `ChromaVectorStore` uses
  `chromadb.Client` / `chromadb.PersistentClient` only — never
  `HttpClient` or server mode — so the vulnerable endpoint is not
  reachable from this package. The inline floor comment records the
  refreshed verification date.

### Changed

- **`ConversionOptions.merge_metadata` documents its list behavior, and no
  longer carries its own merge.** The behavior is unchanged — the
  implementation was structurally identical to `dataknobs_config.deep_merge`,
  which it now calls — but the contract was only ever implied by the code.
  Nested dicts merge key by key; every other value, **lists included**, is
  replaced by the second argument's rather than extended.

  It was one of five independent copies of the same function in the
  workspace, one of which had drifted to extending lists and produced merged
  configurations that neither input described. Consolidating the copies is
  what keeps that from happening again; `tests/test_deep_merge_agreement.py`
  fails if any entry point stops agreeing.

  Non-mutation is unchanged and remains a *top-level* guarantee — the copy is
  shallow, so the result shares nested values with both inputs. See
  `dataknobs_config.deep_merge` for the exact contract.

## v0.7.0 - 2026-07-29

### Added

- **Consent-gated access for per-user state sections.** A section declaring a
  `consent_scope` now refuses reads and writes until the user grants that scope.
  `UserStateStore` / `AsyncUserStateStore` gain `grant_consent` /
  `revoke_consent` / `has_consent`; a direct `get_document` / `query` / write to
  an ungranted consent-scoped section raises
  `dataknobs_common.exceptions.ConsentRequiredError`, and `snapshot()` omits the
  section rather than raising. Grants are per `(user, scope)` — one grant unlocks
  every section sharing the scope — and are stored in a reserved,
  coordinator-managed `consent` document section, so `consent` is now a reserved
  section name (declaring it raises `ConfigurationError`). The reserved section
  is unreachable through the content API (`get_document` / `put_document` /
  `query` / `add_record` on `"consent"` raise `ConfigurationError`), so grants
  cannot be forged or the ledger clobbered by writing it directly — they flow
  only through `grant_consent` / `revoke_consent`. Revocation is block-only (the
  stored data is left in place for a later re-grant); erasure via `clear()` is
  never consent-gated. Sections that declare no `consent_scope` are unaffected.
- **Retention pruning for per-user state sections.** A **collection** section
  declaring a `retention_days` window ages out records whose `_written_at` stamp
  is older than the window. `UserStateStore` / `AsyncUserStateStore` gain
  `prune(user_id, section=None)` (deletes the expired records and returns the
  count — with `section=None`, across every windowed collection section) that a
  consumer schedules on its own cadence. A new `prune_on_query` config flag
  additionally prunes a windowed section's expired records for the queried user
  before a `query` returns (off by default). Retention time is measured against
  an injectable `now` clock (a `Callable[[], datetime]`, defaulting to
  wall-clock UTC). A `retention_days` on a **document** section — which holds one
  evolving record per user and never expires — is rejected at config load with
  `ConfigurationError`. A non-positive `retention_days` (zero or negative) is
  likewise rejected at config load — such a window would mark live records as
  already expired and delete them, so a mis-signed window is caught at the
  boundary rather than silently destroying data. Retention expiry is fail-safe:
  a record whose `_written_at` stamp is missing, unparseable, or not comparable
  to `now` (an aware/naive timezone mismatch between the stamp and the injected
  clock) is treated as not-expired and left in place rather than crashing the
  prune. Pruning is data minimization and, like `clear()`, is never
  consent-gated.
- **Deletion and erasure of per-user state now emit a metadata-only delta
  event** (`user_state:section_deleted`), a sibling of the existing
  `user_state:section_written` topic. `delete_record`, `prune`, and `clear` each
  fire one `op`-discriminated event (`op` = `"delete_record"` / `"prune"` /
  `"clear"`) when they actually remove data, so a consumer can build a deletion
  or erasure audit trail from the event stream. The payload is metadata-only by
  construction — deletes are by id, so no section value is ever emitted (a
  `SENSITIVE` section is safe) — and a whole-user `clear` reports
  `section = None`. Single deletes carry the `record_id`; bulk deletes carry a
  `count`. A section-less `prune(user_id)` (which ages out several windowed
  collections at once) additionally carries a `sections` map — the
  `{section_name: removed_count}` split — so an erasure-audit consumer can
  attribute the deletions while `count` stays the total. Nothing fires when
  nothing was removed. The event rides the same
  callback registry and optional `EventBus` fan-out as the write topic (the sync
  store still rejects an injected `event_bus`; in-process callbacks fire on both
  variants).
- **Persisted append-only audit log for per-user state.** Setting
  `enable_event_log` registers a reserved `events` collection section and appends
  one metadata-only record to it after every data write (`put_document` /
  `add_record` / `update_record`) and scoped deletion (`delete_record` / `prune`).
  `UserStateStore` / `AsyncUserStateStore` gain `query_events(user_id, query=None)`
  to read the trail; the reserved section is walled off from the content API
  (`events` is now a reserved section name — declaring it raises
  `ConfigurationError` — and reading or writing it through `get_document` /
  `query` / `put_document` / `add_record` raises), so audit entries cannot be
  forged or clobbered and are appended only by the coordinator. Each record
  stamps the operation metadata under `op` / `op_section` / `op_record_id` /
  `op_count` / `op_sections` keys — never a section value, so a `SENSITIVE`
  section's contents cannot leak into the log — with the record's own
  `_written_at` as the audit timestamp. A consent-refused write logs nothing (the
  gate raises before the write); whole-user `clear` (right-to-erasure) appends
  nothing (the log is erased with the user, and re-materialising a record would
  defeat the erasure — the ephemeral `user_state:section_deleted` event still
  fires). A new `event_log_retention_days` config field bounds the log through
  the ordinary section-less `prune` sweep (unbounded until `clear` when unset;
  positive-only, rejected at config load otherwise). The log is disabled by
  default; a `query_events` on a store without `enable_event_log` raises
  `ConfigurationError`.
- **Schema versioning with lazy on-read migration for per-user state.** Each
  section carries a schema `version` (stamped onto every record as
  `_section_version`); when a read surfaces a record behind that version, the
  section's registered upgrader chain rewrites its payload forward in memory
  before returning it (`get_document` / `query` / `snapshot`). Consumers register
  pure per-version upgraders through a new `register_section_migrator(section,
  from_version, fn)` / `section_migrators` registry (module
  `dataknobs_data.user.migration`; `SectionMigrator`, `register_section_migrator`,
  and `section_migrators` are re-exported from `dataknobs_data`). Migration is
  in-memory by default and preserves each record's `_written_at`, so a read never
  resets the retention clock; a new `persist_migrations` config flag writes the
  upgrade back once under a compare-and-set guard, skipping the write (and
  returning the in-memory upgrade) when a concurrent write won the guard. A record
  stamped newer than the running section version passes through un-migrated with a
  warning (rollback fail-open); a missing step in the upgrade chain raises
  `ConfigurationError` at read. An upgrader is a pure `Callable[[Mapping],
  Mapping]` that sees the consumer payload only: the coordinator's scope stamps
  are stripped from both the upgrader's input and its output, so an upgrader can
  neither read nor forge `_section_version` / `_written_at` / `tenant_id`. A
  section `version` must be a positive integer (a zero or negative version is
  rejected at config load). The reserved `consent` and `events` sections are
  never migrated.

### Changed

- **BREAKING: `create()` resolves the storage id uniformly with
  `create_batch()` across all backends.** A caller-supplied `record.id` is
  honored as the storage key (a fresh UUID is minted only when the record
  carries no id), and a colliding id fails closed with `DuplicateRecordError`.
  Previously the SQLite (async) and DuckDB (sync + async) `create()` paths
  minted a fresh UUID and ignored a payload `id` / `record_id` data field,
  diverging from their own `create_batch()` and from the other backends. A
  record whose data carries an `id` (or `record_id`) field is now keyed under
  that value on every backend and both write methods. If you relied on `create()`
  minting a fresh id while a payload `id` field stayed pure business data, store
  that identifier under a non-`id` field name (recommended — it is also
  queryable) or set `record.storage_id` explicitly; use `upsert` for
  insert-or-overwrite. See the Record ID Architecture guide.

- **Minor: `upsert(Record(id=""))` now mints a fresh storage id instead of
  keying the record under `""`.** A falsy (empty-string) record id is treated as
  absent and minted via `_generate_id()` on the single-`upsert` path — the same
  rule `create()` and `upsert_batch()` already applied — so single upsert no
  longer diverges from batch upsert on an empty-string id (and honors a
  `_generate_id()` override). A non-empty id is unaffected; if you deliberately
  relied on `""` as a storage key, set `record.storage_id` explicitly.

- **Minor: `upsert()` no longer mutates the caller's record.** The
  resolved/minted storage id is now stamped onto a copy (matching `create`,
  `create_batch`, and `upsert_batch`, which were already copy-first), so no write
  method mutates the record object the caller passes in — including the buffered
  transaction's `tx.upsert(id, record)` staging. Read the resolved id from
  `upsert()`'s return value (`new_id = db.upsert(record)`); a caller that
  previously relied on `record.storage_id` being stamped in place after the call
  must use the return value instead.

### Added

- **Overridable `_generate_id()` storage-id mint hook.** When a record carries
  no caller id, `create()` / `create_batch()` **and** `upsert()` /
  `upsert_batch()` mint the storage id through a single overridable hook —
  `_generate_id()`, defined once on the shared `RecordStorageMixin` that both
  `SyncDatabase` and `AsyncDatabase` inherit, and routed through by every mint
  fallback (the base write-keying helper, the shared single-`upsert`
  id-resolution preamble, the SQL create/upsert query builders, and the Postgres
  / Elasticsearch create/upsert paths). Override it on a backend subclass to
  supply a custom storage-id scheme (ULID, Snowflake, monotonic/deterministic,
  tenant-prefixed) uniformly across every create and upsert path, instead of
  patching each backend. `update()` / `update_batch()` never mint (every
  `update` takes an explicit id). The default remains a random UUID4, so existing
  behavior is unchanged; a caller-supplied `record.id` is always honored and
  never routes through the hook.

- **`UserStateStore` / `AsyncUserStateStore` — per-user cross-session state
  coordinator.** A config-driven, backend-agnostic coordinator for a user's
  state across sessions, built on the `SyncDatabase` / `AsyncDatabase`
  compare-and-set surface. It scopes an injected database by `(namespace,
  tenant, user_id, section)` over user-defined `document` sections (one record
  per user, addressed by a derived deterministic id) and `collection` sections
  (many records per user, read by filter). Writes are optimistic-concurrency
  aware (`expected_version` compare-and-set, advertising
  `Capability.CONDITIONAL_WRITE`), tenant-scoped when a `BoundTenantContext` is
  injected (`Capability.TENANT_SCOPED_STATE`, with explicit-filter-wins admin
  reads), and emit metadata-only delta events through an in-process callback
  registry; the async variant can additionally fan them out to an `EventBus`
  (the sync variant rejects an injected `event_bus`, since `EventBus.publish`
  cannot be driven safely from the sync fire path). `snapshot()` returns a
  whole-user view (omitting `SENSITIVE` sections by default) and `clear()`
  erases a user's state across all sections via a single batched delete. Record
  identity is coordinator-owned — document ids derive from the scope tuple,
  collection ids are backend-generated, and a payload carrying a storage-identity
  key (`id`, `storage_id`, `_id`, `record_id`) is rejected. `record_version()` is
  scope-checked (an out-of-scope id returns `None`). Declared sections are
  validated at config-load time (unique, non-empty names). The opaque `user_id`
  is only ever a hash input or a filter value, never split into a delimited key,
  so ids containing `/` or `://` are structurally safe. Sync and async variants
  share the same scoping helpers; a config-built backing database is owned and
  closed, an injected one is caller-owned and left open. See the User State
  guide.

## v0.6.2 - 2026-07-20

### Added

- Storing a record whose data carries a top-level field named `id` now emits a
  one-time diagnostic signal. That name is reserved for the record's storage key,
  so a `Filter`/`SortSpec` on `id` resolves to the storage key and the stored
  value is unreachable by query — a silent footgun with no error and zero
  matching rows. Every record-persisting verb of every backend — single
  (`create`, `upsert`, `update`) and bulk (`create_batch`, `upsert_batch`,
  `update_batch`) — passes through the signal, so it fires regardless of which
  verb or backend performs the write. The signal is `DEBUG` by default (silent
  under normal configuration, visible when a consumer raises verbosity to
  investigate an empty result) and promotes to `WARNING` when the environment
  variable `DK_WARN_SHADOWED_ID` is set to `true` (case-insensitive; any other
  value keeps it at `DEBUG`). It fires at most once per process (thread-safe
  under concurrent writers). Rename the field to an entity-qualified name such
  as `entity_id` to keep it queryable.
- `RESERVED_KEY_FIELD` and `is_storage_key_field(field)` exported from
  `dataknobs_data`: the single source of truth for the reserved query/sort field
  name (`id`) that every backend routes to a record's storage key. Every
  backend's filter and sort translation now consults the predicate instead of
  comparing `field == "id"` inline, so all backends agree on the reserved name by
  construction. Code that generates field names can assert against
  `is_storage_key_field()` to avoid the storage-key shadowing footgun.
  Consolidating the flat-`Query` and native-SQL/Elasticsearch translation sites
  is behavior-preserving; the in-memory boolean-query path is additionally
  corrected — see Fixed.

### Fixed

- Boolean `ComplexQuery` (OR / NOT / nested logic) resolved on the shared
  in-memory scan path — the memory backend, and any backend without native
  boolean-query translation — now routes the reserved `id` field to the record's
  storage key for both filtering and sorting, matching the flat-`Query` path and
  the native-SQL/Elasticsearch translations. Previously a boolean query such as
  `Filter("id", EQ, key) OR ...` (and `SortSpec("id", ...)` on such a query)
  resolved `id` to a shadowed `data["id"]` value on this path, silently diverging
  from the SQL backends that resolved it to the storage key — the exact
  cross-backend drift the reserved-name consolidation exists to prevent.

## v0.6.1 - 2026-07-18

### Changed

- `allocate` / `allocate_sync` now retry on a colliding id raised **anywhere in
  the read-compute-create cycle** — including from inside the caller's `build`
  callable — not only from the final `create()`. A `build` that probes-and-creates
  and raises `DuplicateRecordError` triggers a re-build and retry, so a collision
  is handled wherever it surfaces. The public signatures, the `max_attempts`
  bound, and the fail-closed exhaustion behavior are unchanged.

## v0.6.0 - 2026-07-15

### Added

- `allocate` / `allocate_sync`: create a record under a caller-computed monotonic
  key (a version, a sequence number, any derived key), retrying on a colliding id
  so concurrent allocators each land a distinct next key. A caller-supplied
  `build` callable does the fresh read, next-key computation, and record
  construction; the helper re-runs it on `DuplicateRecordError` and retries. A
  bounded create-on-conflict loop over the atomic `create()` — a single
  uncontended allocation makes exactly one attempt, and after `max_attempts`
  (default 16) collisions it re-raises the last collision, fail-closed. Key-agnostic
  (never mints or mutates ids) and backend-agnostic (composes over the shared
  `create()` contract, no backend-specific path).

- `Operator.STARTS_WITH`: a literal, case-sensitive, escape-safe prefix
  predicate — a `_` or `%` in the prefix matches literally, unlike `LIKE`. It
  pushes down to the backend query engine where available (a SQL range or
  `LIKE ... ESCAPE`, an Elasticsearch `prefix` query) and scans in memory
  otherwise. Record identifiers are first-class query targets: `Filter("id", ...)`
  resolves to the storage key — equality, membership, literal prefix, and
  sorting — uniformly across all backends, including records whose id the
  backend minted at write time, so a store that encodes hierarchy into its keys
  can scan a subtree with one filter instead of fetching coarsely and filtering
  in Python.

### Changed

- The string-matching operators (`LIKE`, `NOT_LIKE`, `REGEX`, `STARTS_WITH`)
  match **only string values**, consistently across the SQL and in-memory
  backends. On the SQL backends (SQLite, PostgreSQL, DuckDB) a `data`/`metadata`
  JSON field whose stored value is not a string (a number, boolean, …) no longer
  matches these operators via text coercion — the push-down carries a
  JSON-string-type guard so it agrees with the in-memory backends'
  (`memory`/`file`/`s3`) `isinstance(str)` contract. The `id` storage key is a
  real string column and is unaffected. The async S3
  backend's `LIKE` now uses the same anchored, case-insensitive SQL-wildcard
  semantics as the sync S3 backend and every other backend (previously a
  case-sensitive substring test), and its non-`LIKE` operators — `BETWEEN`,
  `EXISTS`, `REGEX`, `STARTS_WITH` — are now honored rather than silently
  dropped.

- The `Migrator`'s batched write path (`migrate()`) now writes each batch
  through the target's native bulk verbs — `create_batch` for `insert`
  (fail-closed on a colliding id) and `upsert_batch` for `upsert` — with a
  graceful per-record fallback that preserves per-id progress accounting and
  `on_error` semantics when a batch write fails. This matches the throughput of
  the streaming write path (`migrate_stream()` / `migrate_parallel()` /
  `migrate_async()`), which already rode the bulk verbs, so a from-empty
  `insert` or a `make-target-match-source` `upsert` migration issues one bulk
  call per batch instead of a round trip per record. The `insert` bulk
  fast-path is used only where `create_batch` is atomic on a collision (memory,
  SQLite, PostgreSQL, DuckDB, file); on a backend whose bulk create is
  non-atomic (Elasticsearch's per-item bulk API, the S3 per-record loop),
  `insert` routes per-record — mirroring what those backends' own `stream_write`
  already does — because riding the bulk verb there would let the per-record
  fallback re-write the rows a failed bulk call had already durably written and
  count them as spurious duplicate failures. The `skip` policy still writes per
  record (a whole-batch verb cannot skip one duplicate while inserting the
  rest). Conflict-policy behavior and `MigrationProgress` accounting are
  identical to the prior per-record path on every backend.

- `AsyncDatabase.transaction()` / `begin_transaction()` now commit a buffered
  transaction of **any** composition all-or-nothing on a transactional backend
  (SQLite, PostgreSQL, DuckDB). `BufferedTransaction.commit()` coalesces
  consecutive same-kind operations into a single `create_batch` / `upsert_batch`
  / `delete_batch` call and runs every coalesced batch inside **one** native
  transaction, so a commit is atomic whether the buffer is single-kind (all
  creates, all upserts, or all deletes) or spans several kinds (e.g. mixed
  create + delete, or create + upsert) — a mid-flush failure rolls the whole
  commit back rather than partially persisting. `BufferedTransaction.is_atomic`
  reports `True` for any composition on a transactional backend. Non-transactional
  backends (memory/file/s3/elasticsearch) are unchanged — a multi-kind commit
  there stays best-effort per batch and `is_atomic` is `False`.

- `create()` is now a defined atomic insert across every backend: a colliding
  id raises `DuplicateRecordError` instead of silently overwriting the existing
  record (memory, file, S3, Elasticsearch) or raising a bare `ValueError`
  (SQLite, DuckDB). This removes the racy `exists()`-then-`create()` workaround
  consumers needed for collision-safe inserts. `DuplicateRecordError` subclasses
  `ValueError`, so existing callers that caught the former `ValueError` on a
  duplicate id are unaffected. On S3 the guarantee is enforced with a
  conditional PUT (`If-None-Match`) and therefore holds against any S3
  implementation that honors conditional writes (real AWS S3, recent
  LocalStack); both a pre-existing key (412) and a concurrent conditional-write
  race (409) fail closed as `DuplicateRecordError`, while older stores that
  ignore the header degrade to last-writer-wins. `create_batch()` honors the same
  contract uniformly across every backend — see the `create_batch()` and
  streaming entries below.
- On the SQL backends (SQLite, DuckDB), `create()` now distinguishes a
  duplicate-id collision from other column-constraint violations: only a
  primary-key collision raises `DuplicateRecordError`, while a `NOT NULL` or
  `CHECK` violation on the stored data surfaces as `RecordValidationError`
  rather than being mislabeled as a duplicate id.

### Added

- `DuplicateRecordError` (exported from `dataknobs_data`), raised by `create()`
  on a duplicate id. Subclasses both the data-layer `ConcurrencyError` and
  `ValueError`; carries the colliding id in `.id` and `context={"id": ...}`.
- `ConcurrencyError.__init__` accepts an optional keyword-only `context` mapping
  (backward-compatible), so concurrency conflicts can carry structured detail.
- `get_version(id) -> str | None` on `AsyncDatabase` / `SyncDatabase` and every
  backend: returns an opaque, backend-local optimistic-concurrency token for a
  stored record (or `None` if the id does not exist). The token is native where
  the store provides one — an in-memory per-instance monotonic sequence,
  PostgreSQL `xmin`, Elasticsearch `_seq_no`/`_primary_term`, S3 `ETag` — and a
  deterministic content hash of the stored record on the file, SQLite, and
  DuckDB backends. The in-memory token is ABA-safe on every path, including a
  delete→recreate at the same id (the sequence value is never reused). Treat it
  as opaque; it is not comparable across backends.
- An opt-in, keyword-only `expected_version` parameter on `update()`,
  `upsert()`, and `delete()` across both base contracts and all 14 backends.
  Passing a token read from `get_version()` turns the write into a
  compare-and-set: it proceeds only if the record's current token still matches,
  otherwise it raises `ConcurrencyError` (carrying `id` / `expected_version` /
  `actual_version` in `.context`) instead of last-writer-wins. The
  compare-and-set is enforced atomically where the store supports it —
  PostgreSQL `WHERE ... AND xmin = …`, Elasticsearch `if_seq_no`/`if_primary_term`,
  S3 `If-Match` (on both the conditional PUT and the conditional DELETE) — and
  the in-process content-hash backends serialize the check within a single
  connection/instance. A conditional `update()` never inserts (a missing record
  returns `False`); a conditional `delete()` never conflicts on an absent id (a
  missing record returns `False`); a conditional `upsert()` never inserts (a
  missing record is itself a conflict and raises). Omitting `expected_version`
  leaves all three operations byte-identical to prior behavior (unconditional
  last-writer-wins). `upsert()` applies the update through the backend's own
  atomic guard and acts on its result, so a concurrent delete cannot make it
  report success without writing.
- The database backends advertise their optional consistency features through
  the `CapabilityContract` surface: `AsyncDatabase` / `SyncDatabase` and every
  concrete backend report `Capability.CONDITIONAL_WRITE`. A consumer can query
  `db.supports(Capability.CONDITIONAL_WRITE)` (or use `require_capability`)
  before relying on `expected_version` compare-and-set, instead of knowing the
  backend matrix out-of-band. The advertisement is uniform because every
  backend enforces the contract; the ABA nuance of the content-hash backends
  is documented, not encoded as a separate capability.
- `Migrator` gains an `on_conflict` policy (`insert` / `upsert` / `skip`) for
  idempotent re-runs into a populated target. `insert` (the default) fails
  closed on a colliding id as before; `upsert` overwrites the target row;
  `skip` leaves the existing row and counts the id as skipped. The policy is
  threaded through all four migrate methods — `migrate()` and
  `migrate_parallel()` take it directly, `migrate_stream()` / `migrate_async()`
  read it from `StreamConfig`. Default behavior is unchanged.
- `ConflictPolicy` enum and `StreamConfig.on_conflict` field (exported from
  `dataknobs_data` and `dataknobs_data.migration`) carry the policy on the
  streaming path; every backend's `stream_write` honors it. `StreamResult`
  gains a `skipped` counter. The `insert` fast-path uses the backend's native
  batch write; `upsert` uses the native `upsert_batch` bulk verb (see below)
  with a per-record `upsert` fallback; `skip` writes one record at a time (a
  whole-batch verb cannot skip individual dupes while inserting the rest). An
  unknown `on_conflict` value is rejected when the `StreamConfig` is built.
- `upsert_batch(records)` on `AsyncDatabase` / `SyncDatabase` and every backend
  — the batch sibling of `create_batch`, with upsert (insert-or-overwrite)
  semantics: it honors a caller-supplied `record.id` (minting one only when
  absent), overwrites a colliding id (never raised, never skipped), returns ids
  in input order, and carries no version check (a whole batch cannot carry one
  optimistic-concurrency token). Native bulk fast-paths where the store has one
  — a single `INSERT ... ON CONFLICT (id) DO UPDATE` on SQLite, DuckDB, and
  PostgreSQL; a bulk index-by-id on Elasticsearch; a single file-rewrite (file)
  / single-lock pass (memory) — and the per-record ABC-default loop (per-key
  PUT) on S3, which has no cheaper bulk verb. The streaming `upsert` policy and
  the FSM `DatabaseResource.commit_batch` identity path both adopt it for batch
  throughput. `BufferedTransaction` gains a matching `upsert_batch` staging
  method; on commit a consecutive upsert run is coalesced into a single
  `upsert_batch` (atomic on transactional backends — see the Changed entry).
- `create_batch()` now fails closed on a colliding id across **every backend**,
  matching single `create()`: a colliding id — against an existing record or a
  duplicate within the same batch — raises `DuplicateRecordError`, and a
  caller-supplied `record.id` is honored (minted only when absent). The SQL
  backends (SQLite, DuckDB, PostgreSQL) previously minted a fresh id per record
  and ignored `record.id`; Elasticsearch overwrote (sync) or used server-assigned
  ids (async); memory/sync-file overwrote and async-file minted. On the
  transactional SQL backends the batch is atomic (a collision rolls back the
  whole INSERT — nothing written); on Elasticsearch the bulk API is per-item, so
  — exactly like a `create()` loop — non-colliding rows in the same batch may be
  written before the conflict is raised.
- The **streaming INSERT** path (`migrate_stream` / `migrate_async` and every
  backend's `stream_write` under the default `ConflictPolicy.INSERT`) now fails
  closed on a colliding id across **every backend** — recording it as a failure
  and preserving the source id, rather than writing a fresh-id row. A re-run into
  a populated target records the colliding ids as failures, matching the batched
  `migrate()` path. SQLite/DuckDB reach this through the tightened bulk
  `create_batch` plus a per-record `create()` fallback; PostgreSQL through its
  atomic `_write_batch` fast-path; S3, Elasticsearch-sync, and async-Elasticsearch
  through per-record `create()` (their non-transactional bulk write would
  otherwise double-write the already-written rows under the fallback). `upsert` /
  `skip`
  remain available for idempotent re-runs.

### Fixed

- The async Elasticsearch backend honors the full operator set — `REGEX`,
  `EXISTS`, `NOT_EXISTS`, `NOT_LIKE`, and the negations of `IN`/`BETWEEN` — in
  `search()`, `count()`, and `stream_read()`, matching the sync backend and the
  other backends. It previously translated only a subset inline, so those
  operators were silently dropped and the query fell back to matching every
  document. The async `search()` also accepts a `ComplexQuery` (AND/OR/NOT).
- Elasticsearch `LIKE`/`NOT_LIKE` uses SQL-wildcard (`%`→any, `_`→one),
  case-insensitive matching, consistent with the in-memory and SQL backends
  (the async backend previously did a case-sensitive substring match). Only `%`
  and `_` are wildcards: a literal Lucene metacharacter in the pattern (`*`,
  `?`, `\`) is now escaped so it matches verbatim, rather than leaking through
  as an Elasticsearch wildcard (an unescaped `*` previously matched anything).
  The case-insensitive `wildcard` form requires Elasticsearch ≥ 7.10.
  **Behavior change / migration:** a consumer that relied on the old
  Elasticsearch-only passthrough — passing a raw `*` or `?` in a `LIKE` pattern
  and expecting it to act as an Elasticsearch wildcard — must switch to the
  portable SQL wildcards `%` and `_`. For example `LIKE "*name*"` (which matched
  any value containing `name` on Elasticsearch, but matched a literal asterisk
  or errored on the other backends) becomes `LIKE "%name%"`, which now behaves
  identically on every backend.
- Elasticsearch `REGEX` matches the **full field value** (via the `.keyword`
  sub-field, case-sensitive), consistent with the in-memory (`re.search`) and
  SQL backends. It previously ran against the analyzed `data.<field>` path,
  where `regexp` matches a single lowercased token — so a pattern spanning a
  word boundary (e.g. `alice.*smith` against `"alice smith"`) matched nothing.
  `Filter("id", REGEX, ...)` was already full-value; data fields now agree.
  (Elasticsearch `regexp` is anchored and uses Lucene RegExp syntax, which
  differs from Python `re` — no `^`/`$` anchors, no look-around.)
- Elasticsearch raises `ValueError` for an operator its translator cannot
  express, rather than silently falling back to `match_all` (a dropped filter
  returning every document). This is the fail-loud counterpart to the operator
  convergence above; a caller that relied on the silent everything-match now
  gets an explicit error.
- `Filter("id", ...)` on Elasticsearch accepts the full operator set — prefix,
  range, membership, wildcard, regex — against the record's storage key, which
  is carried as a queryable `id` keyword field (a metafield-`_id` filter did not
  support range/prefix/wildcard). **Migration note:** because `id` filtering now
  targets the stamped top-level `id` field rather than the `_id` metafield, it
  only sees documents written with that field present. Every write path stamps
  it now, but a record indexed by an older version that did not stamp a *minted*
  `id` (one the backend generated because the record had none) is invisible to
  an `id` filter until the index is reindexed. `read(id)` is unaffected — it
  still fetches by `_id`.
- Elasticsearch vector and hybrid search pre-filters honor the full operator set
  and resolve `Filter("id", ...)` to the record's storage key; equality is exact
  (`term` on the keyword sub-field) rather than an analyzed match.
- `upsert(id, record)` now honors the explicit `id` when the record carries a
  *different* pre-set `storage_id` and the id does not yet exist. The base
  create-fallback previously wrote the new row under the record's own
  `storage_id` (and returned that id), silently discarding the explicit `id`
  argument; it now stamps the resolved id onto the record before the create so
  the explicit id is authoritative. Affects the backends that use the base
  `upsert` (SQLite, DuckDB, sync S3); backends overriding `upsert` (memory,
  PostgreSQL, Elasticsearch, file, async S3) already behaved correctly. The
  common paths —
  `upsert(record)`, and `upsert(id, record)` with a matching or absent
  `storage_id` — are unchanged.
- The async Elasticsearch backend's `create_batch()` and `upsert_batch()` now
  reconcile the bulk response per item, so a record whose bulk operation failed
  (e.g. a mapping error or version conflict) is no longer reported as written. A
  partial bulk failure previously returned every input id as successful — the id
  list is now filtered to the operations that actually succeeded, matching the
  sync backend's `_execute_bulk_index` reconciliation (extracted here into a
  shared `_extract_bulk_index_ids` helper used by both async bulk paths).
- Streaming now accounts a partial-batch failure honestly. When a batch write
  verb confirms fewer ids than the batch it was given — which a bulk backend
  can do (Elasticsearch reports per-item errors, so its `create_batch` /
  `upsert_batch` return only the ids that succeeded) — the unconfirmed records
  are counted as `failed` instead of silently vanishing from the tally, so
  `StreamResult.total_processed == successful + failed + skipped` holds. The
  shortfall is routed through `StreamConfig.on_error` once as an aggregate
  error (with a `None` record, since per-item identity is not available at this
  layer), placing the batch path on the same stop/continue contract as the
  per-record fallback: a configured handler decides whether to continue, and
  with no handler the stream quits on the first failing batch — the same
  fail-stop default a per-record failure already gets.
- Corrected the buffered-transaction documentation (the
  `dataknobs_data.transactions` module docstring and the Transactions guide) to
  stop directing consumers to a non-existent "backend-native transaction"
  primitive for cross-operation atomicity and connection-scoped isolation — the
  public API exposes no connection-scoped transaction beyond the buffered
  `db.transaction()` form. The docs now state the actual options: stage a single
  operation kind per transaction for all-or-nothing on a transactional backend,
  and use optimistic concurrency (`update` / `upsert` with `expected_version`)
  for a read-modify-write invariant.
- `Filter("id", ...)` on the async S3 and async Elasticsearch backends now
  resolves to the record's storage key, matching every other backend; it
  previously matched a data field named `id` (so an id filter returned the wrong
  rows or none). The async S3 backend now also honors `BETWEEN` / `NOT_BETWEEN` /
  `EXISTS` / `NOT_EXISTS` / `REGEX` filters it previously ignored — its filter
  matching now delegates to the shared `Filter.matches` matcher rather than a
  narrower inline operator switch.
- The sync Elasticsearch backend's `count()` now honors `BETWEEN` / `NOT_BETWEEN`
  filters. Its query translation is now shared with `search()` (both route
  through one per-filter translator); previously `count()` carried a separate
  translation that omitted these operators, so a `BETWEEN`-only count fell back
  to matching everything and returned the total instead of the filtered count.

### Notes

- The file/SQLite/DuckDB content-hash token is subject to the classic ABA
  limitation: an A→B→A mutation cycle yields the original token, so a stale
  conditional write in that exact scenario is not detected. The backends with a
  native monotonic version (memory counter, PostgreSQL `xmin`, Elasticsearch
  `_seq_no`, S3 `ETag`) are ABA-safe. The in-process content-hash backends
  enforce the compare-and-set within a single connection/instance; conditional
  writes are not hardened across separate processes/connections.

## v0.5.5 - 2026-07-07

### Changed

- The AWS session helper is now AWS-generic rather than S3-named, and has
  been relocated to `dataknobs-common` so every AWS consumer across the
  stack shares one implementation. The normalized session config is
  `AwsSessionConfig` (region, credentials, endpoint, retry/pool tuning)
  and now lives in `dataknobs_common.aws` alongside
  `create_aioboto3_session` and `clear_aioboto3_session_cache`. The
  S3-specific surface — `S3PoolConfig`, `create_boto3_s3_client`,
  `validate_s3_session` — stays in `dataknobs_data.pooling.s3`, which
  re-exports the generic names for import stability.
  `create_aioboto3_session` gains a keyword-only `warm_service` parameter
  (default `"s3"`) selecting which service's botocore data files are
  warmed off the event loop; the process-wide warmed-session cache is
  keyed by session kwargs **and** `warm_service`, so distinct services key
  to distinct warmed sessions.

### Deprecated

- `S3SessionConfig` is a deprecated alias for `AwsSessionConfig`.
  Importing it from `dataknobs_data.pooling.s3` emits a
  `DeprecationWarning`; the `dataknobs_data.pooling` package-root alias
  resolves without one (a permanent compatibility alias). Import
  `AwsSessionConfig` from `dataknobs_common.aws` (or the
  `dataknobs_data.pooling` package root) instead.

### Security

- Acknowledged GHSA-f4j7-r4q5-qw2c / PYSEC-2026-311 (CVSS 9.3, pre-auth
  code injection via the `/api/v2/...` endpoint) against the
  `chromadb>=1.0.0` floor (optional Chroma backend), flagged at the
  floor resolve by the `dependency-update` workflow. Affects chromadb
  1.0.0–1.5.9 with no upstream fix. Not exposed in this package:
  `ChromaVectorStore` uses `chromadb.Client` / `chromadb.PersistentClient`
  only (embedded/persistent modes), never `HttpClient` or server mode.
  The inline floor comment in `pyproject.toml` records the rationale.

## v0.5.4 - 2026-06-29

### Added

- **`AsyncDatabase` gains a buffered transaction capability.** A new
  `async with db.transaction(policy="strict"|"emulate") as tx:` context manager
  (and an explicit `await db.begin_transaction(...)` / `tx.commit()` /
  `tx.rollback()` form for staging writes across call sites) defers every write
  (`tx.create` / `tx.create_batch` / `tx.upsert` / `tx.delete`) until commit.
  Two guarantees: an exception before commit persists nothing on *any* backend
  (universal rollback), and on backends whose batch operations run inside a
  backend transaction — SQLite, Postgres, DuckDB — a commit whose staged ops
  reduce to a single coalesced same-kind batch (all creates, or all deletes,
  with no upserts) is all-or-nothing. A **mixed** create/delete or
  **upsert**-containing buffer commits as a *sequence* of independent batches
  and can partially persist if one fails mid-flush; the `tx.is_atomic` property
  reports — from the currently staged ops — which case applies, so a consumer
  needing cross-operation atomicity can branch on it. A new
  `db.supports_transactions()` flag reports which backends wrap a coalesced
  batch in a backend transaction; the three transactional backends return
  `True`, the rest (`memory`, `file`, `s3`, `elasticsearch`) return `False`.
  The `policy` argument chooses what happens on a non-transactional backend:
  `"strict"` (default, fail-closed) raises `CapabilityNotSupportedError`;
  `"emulate"` proceeds with best-effort buffer-and-flush. The handle does
  **not** provide in-transaction isolation or read-your-writes — buffered
  writes are invisible to reads until commit; consumers needing connection-
  scoped isolation should branch on `supports_transactions()` and use a
  backend-native transaction. The new `BufferedTransaction` type and the
  `VALID_TRANSACTION_POLICIES` tuple are exported from `dataknobs_data`.

## v0.5.3 - 2026-06-23

### Fixed

- **`ConnectionPoolManager` now reference-counts pools shared by DSN
  across instances on an event loop.** A new async `release_pool(config)`
  closes and evicts a pool only when its last holder releases.
  `AsyncPostgresDatabase`, `AsyncElasticsearchDatabase`, and
  `AsyncS3Database` `close()` now *release* their shared resource instead
  of either hard-closing it (Postgres — which closed the pool out from
  under sibling instances on the same DSN, so a sibling's `close()` broke
  the others' live connections) or never reclaiming it (Elasticsearch —
  whose pooled client was leaked until process exit under instance churn).
  Concurrent first-time connects on a cold key are serialized by a
  per-event-loop create lock so exactly one pool is created and the holder
  count stays sound under concurrency. Single-holder teardown is
  unchanged; the public `close()` signatures are unchanged.

## v0.5.2 - 2026-06-22

### Added

- **`PgVectorStore` can run against an externally supplied connection
  pool.** Build the store with
  `PgVectorStore.from_components(config, pool=shared_pool)` to hand it an
  asyncpg pool you manage. In that mode `initialize()` runs only the
  schema/table setup against the pool (it does not create one), and
  `close()` leaves the pool open for you to manage and retains the store's
  reference to it — so one pool can back several stores that are opened,
  closed, and reopened independently. Pool ownership is fixed at
  construction: re-initializing a self-owned store after `close()` rebuilds
  its pool, while an injected-pool store reuses the same caller-owned pool
  on reopen (it never fabricates one). The config / connection-string /
  `VectorStoreFactory` path is unchanged: it builds and owns its own pool
  and closes + drops it on `close()`.

### Fixed

- **The aioboto3 session-warm now pre-loads botocore's paginator model so
  `AsyncS3Database.stream_read` (and any aioboto3 paginator consumer) never
  stats for `paginators-1.json` on the event loop on first use.** Client
  creation loads the service model but not the paginator model, so the warm
  also builds a throwaway `list_objects_v2` paginator on its private
  worker-thread loop — the consumer's first real paginator build then reuses
  the session's loader cache instead of blocking the loop. The same pre-load
  also covers the knowledge S3 backend's paginating paths: every aioboto3
  client is built from one cached session (`_SESSION_CACHE`), so warming that
  session's loader once covers all of its paginator consumers.
- **`AsyncSQLiteDatabase.connect` and `AsyncDuckDBDatabase.connect` no
  longer block the event loop creating the database directory.** For a
  file-based database each created the parent directory with a synchronous
  `mkdir` on the running loop; the `mkdir` is now offloaded via
  `asyncio.to_thread`. Behavior is unchanged.
- **`SyncS3Database` and `AsyncS3Database` now sort search results
  correctly when a sort field holds a falsy value such as a numeric `0`.**
  The async backend's inline sort key coerced any falsy value (`0`,
  `False`, `""`) to an empty string, so sorting a numeric field whose
  values included `0` raised
  `TypeError: '<' not supported between instances of 'str' and 'int'`.
  Both S3 backends now apply sorting, `offset`/`limit` (including
  `limit=0`), and field projection through the shared
  `process_search_results` helper, so result ordering is consistent with
  every other backend and the duplicated per-backend logic is gone.

- **The async file database, the in-memory, Chroma, and FAISS vector
  stores, and the shared aioboto3 session factory perform their I/O
  without blocking the event loop.** Each held a synchronous, blocking
  transport behind an `async def`, stalling the loop for the duration of
  the call: `AsyncFileDatabase` ran its locked file load/save (including
  the inter-process `FileLock` acquire) on the loop on every CRUD
  operation, plus its temp-file cleanup on `close()`;
  `MemoryVectorStore.save`/`load` ran their `pickle` disk I/O on the loop
  (and `initialize` an `os.path.exists` stat before loading);
  `ChromaVectorStore` drove the synchronous chromadb client/collection
  directly; `FaissVectorStore.save`/`load` did blocking `faiss` index +
  pickle disk I/O; and `create_aioboto3_session` blocked on session
  construction plus aiobotocore's first-client botocore-data load. All
  now offload their blocking work via `asyncio.to_thread`, and the
  aioboto3 factory additionally warms the session's botocore caches
  off-loop so the first client creation by any consumer
  (`AsyncS3Database`, the SQS event bus, S3-backed knowledge storage) is a
  cache hit. Warmed sessions are cached process-wide by config, so
  consumers that build a session per instance rather than once at startup
  (e.g. a multi-tenant registry loading several runtime configs against
  the same bucket) warm once instead of once per instance. The async and
  sync file backends now share a single synchronous load/save
  implementation. FAISS in-memory `add`/`search`
  remain on the loop — they are CPU-bound and release the GIL internally,
  so offloading them buys nothing. No public signatures changed and no new
  runtime dependency was added (`asyncio.to_thread` is stdlib).

- **`MemoryVectorStore.save` and `FaissVectorStore.save` persist a
  consistent snapshot when a write runs concurrently with the save.**
  Because the disk write is offloaded to a worker thread, each `save()`
  now copies its in-memory state — the vectors / metadata / timestamp
  dicts, plus a clone of the FAISS index — on the event loop *before*
  handing off, so a `save()` that overlaps an `add_vectors` /
  `delete_vectors` records the state as of the `save()` call rather than a
  partially-mutated mix observed mid-serialization. `MemoryVectorStore.save`
  additionally handles a `persist_path` with no directory component (a bare
  filename), which previously failed with `FileNotFoundError`.

### Changed

- The `AsyncDatabase` and `VectorStore` base classes now document an
  async-transport contract — implementations use an async transport or
  offload blocking calls off the event loop (`asyncio.to_thread` /
  `aiter_sync_in_thread`), never blocking `open()` / `os` disk I/O behind
  an `async def`. ruff's `ASYNC` lint family now enforces this for the
  package.
- **`VectorStore.close()` now documents a backing-resource ownership
  contract.** A store that built its own backing resource (connection
  pool, client, session) closes it; a store handed an externally supplied
  resource leaves it open and releases only per-store state. Stores that
  build their backing resource internally (in-memory, FAISS, Chroma)
  satisfy this trivially; `PgVectorStore` honors the contract for its
  caller-supplied connection pool. No behavior change for stores that
  build their own resources.

## v0.5.1 - 2026-06-08

## v0.5.0 - 2026-05-26

### Changed

- **`StreamConfig` is now a frozen `StructuredConfig`.** It gains
  `from_dict()` / `to_dict()` and round-tripping; its existing
  `__post_init__` validation (`batch_size > 0`, `prefetch >= 0`,
  positive `timeout`) is preserved and now also fires on the
  `from_dict()` path. All `StreamConfig(...)` constructors are
  unchanged, but instances are immutable — construct a modified copy
  with `dataclasses.replace(...)` instead of assigning fields.
  `StreamResult` (runtime data) is unaffected.
- **All four vector stores now construct through typed configuration
  dataclasses.** `MemoryVectorStore`, `FaissVectorStore`,
  `ChromaVectorStore`, and `PgVectorStore` each grow a
  `<Backend>VectorStoreConfig` frozen dataclass (a
  `dataknobs_common.structured_config.StructuredConfig` subclass, in
  `dataknobs_data.vector.stores.config`) and are built via the
  `StructuredConfigConsumer` mixin. As a result, **`store.config` is now
  the typed config object, not a dict** — read fields as attributes
  (`store.config.dimensions`) rather than dict lookups. Every existing
  construction shape is preserved: `Backend(config_dict)`,
  `Backend.from_config(config_dict)`, and the `VectorStoreFactory` all
  continue to accept the same dict keys (projected onto the typed
  config), and a typed config may now be passed directly. The common
  keys (dimensions, metric, persistence, batch size, parameter
  sub-dicts, `domain_id`, and a nested `timestamps` config) live on the
  shared `VectorStoreConfig` base; each backend's leaf config adds only
  its own keys. Per-field validation (`id_type`, `index_type`,
  identifier shape, timestamp format) and pgvector connection
  resolution (`connection_string` / `DATABASE_URL` / `POSTGRES_*`)
  surface at construction exactly as before. Mixing a typed `config=`
  with loose keyword arguments raises `TypeError`.
- **The empty-list filter contract is now documented and enforced
  across backends.** An empty-list filter value (`{key: []}`) is an
  unsatisfiable predicate — it matches no record on any vector-store
  backend. This was already true (it backs the deliberate no-op
  `VectorMemory.clear()` uses for tenant isolation) but rested on four
  independent implementations with no shared test; a parametrized
  cross-backend conformance test now guards it so a regression in any
  one backend's filter translation is caught.
- **All 14 database backends now construct through typed configuration
  dataclasses.** Every `SyncDatabase` / `AsyncDatabase` backend (memory,
  sqlite, postgres, elasticsearch, s3, duckdb, file — sync and async)
  grows a `<Backend>DatabaseConfig` frozen dataclass (a
  `dataknobs_common.structured_config.StructuredConfig` subclass) and is
  built via the `StructuredConfigConsumer` mixin. As a result,
  **`db.config` is now the typed config object, not a dict** — read
  fields as attributes (`db.config.table`) rather than dict lookups
  (`db.config["table"]`). Every existing construction shape is preserved:
  `Backend(config_dict)`, `Backend.from_config(config_dict)`, and the
  `database_factory` / `async_database_factory` registries all continue
  to accept the same dict keys (projected onto the typed config), and a
  typed config may now be passed directly. Mixing a typed `config=` with
  loose keyword arguments raises `TypeError`.
- **The sync and async Postgres backends now share one configuration**
  (`PostgresDatabaseConfig`), the union of their parameters. This
  corrects prior drift where only the async backend honored `ssl`
  (see Fixed). `command_timeout` and the pool-size knobs
  (`min_pool_size` / `max_pool_size`) remain async-only — psycopg2 has
  no connect-time equivalent.
- **The sync and async S3 backends now emit a single bucket-required
  error message** (`"S3 backend requires 'bucket' in configuration"`);
  the sync backend previously raised a different string. Both report the
  same message now that bucket validation lives in the shared config.
- **Credential fields are redacted from config `repr`.** Building on the
  `StructuredConfig._SENSITIVE_FIELDS` mechanism in `dataknobs-common`,
  the backend and vector-store configs mask their credentials as `'***'`
  in `repr(config)` (and therefore in logs, tracebacks, and pytest
  failure output): `PostgresDatabaseConfig.password`,
  `AsyncElasticsearchDatabaseConfig.api_key` / `.basic_auth`,
  `S3DatabaseConfigBase.aws_access_key_id` / `.aws_secret_access_key` /
  `.aws_session_token` (inherited by both S3 backend configs),
  `PgVectorStoreConfig.connection_string`, and
  `ChromaVectorStoreConfig.openai_api_key`. `to_dict()` is never redacted,
  so round-trip construction is unaffected.

### Fixed

- **Sync Postgres backend now honors `ssl` configuration.** Previously
  only `AsyncPostgresDatabase` applied `ssl`; `SyncPostgresDatabase`
  silently ignored it. The sync backend now translates the asyncpg-native
  `ssl` value to a psycopg2 `sslmode` (`str` → that mode, `True` →
  `"require"`, `False` → `"disable"`); an unsupported value such as an
  `ssl.SSLContext` raises `ConfigurationError` rather than silently
  connecting without TLS. (Requires `dataknobs-utils` with the new
  `sslmode` connector parameter.)

### Security

- Bumped minimum `pyarrow` requirement (extra: `parquet`) from
  `>=17.0.0` to `>=23.0.1` to exclude PYSEC-2026-113 (CVSS 7.0),
  flagged at the floor resolve by the `dependency-update` workflow.
  The bump preserves the prior sweep of PYSEC-2023-238 (CVSS 9.8) and
  PYSEC-2024-161 (both fixed by 17.0.0).

## v0.4.20 - 2026-05-20

### Fixed
- **`TestS3Backend` LocalStack bucket provisioning** —
  `tests/examples/test_vector_multi_backend.py::TestS3Backend` no
  longer assumes `test-bucket` pre-exists on the LocalStack volume.
  Both `test_s3_sync_backend` and `test_s3_async_backend` now depend
  on the shared `make_localstack_s3_bucket` fixture from
  `dataknobs_common.testing.localstack_fixtures`, which idempotently
  creates the bucket on session entry. Inlined `localstack_host`
  detection blocks removed in favour of the resolved
  `endpoint_url` the fixture provides. Only affects opt-in
  (`TEST_S3=true`) test runs.

## v0.4.19 - 2026-05-18

### Added

- **`FaissVectorStore` timestamp exposure** — `FaissVectorStore` now
  tracks `created_at`/`updated_at` per vector and accepts
  `include_timestamps=True` on `get_vectors()` and `search()`, at
  parity with `MemoryVectorStore` and `PgVectorStore`. Timestamps are
  carried across upserts (created preserved, updated refreshed),
  evicted with the row on delete/`clear`, and persisted in the FAISS
  sidecar pickle (legacy indexes without the side-car load empty and
  surface `None` until the next write — same pre-migration semantics
  as the other backends). Only `ChromaVectorStore` remains deferred.

- **`VectorStore.update_metadata_where(filter, set_) -> int`** — the
  filter-keyed sibling of the id-keyed `update_metadata`. Bulk-*merges*
  `set_` into the metadata of every vector matching `filter` (same
  four-quadrant filter shape as `clear` / `count` / `search`; `None`
  matches all), preserving unrelated metadata keys, and returns the
  number of rows affected. Implemented on **all four in-tree stores**:
  `MemoryVectorStore`, `FaissVectorStore` (side-car merge — FAISS
  filtering is post-retrieval, there is no index to invalidate),
  `PgVectorStore` (`metadata = metadata || $::jsonb`), and
  `ChromaVectorStore` (fetch-merge-`update`). The ABC default raises
  `NotImplementedError` — the contract for **out-of-tree**
  implementers only, so an unported backend fails loudly rather than
  silently mis-applying a zero-downtime swap; it is never reached by
  a backend DataKnobs ships. This is the store-layer primitive behind
  `dataknobs-bots`' `IngestSwapMode.TOMBSTONE` re-ingest.

- **`AsyncS3Database.region`** — public attribute exposing the resolved
  region (`None` when the config relies on the boto default chain), at
  parity with the long-standing `SyncS3Database.region`. Lets callers
  inspect region resolution without reaching into the internal pool
  config.

### Changed

- **Review before upgrade.** `PgVectorStore` now validates the
  existing `embedding` column's vector dimensionality at
  initialization (when the table already exists and
  `auto_create_table=True`). A mismatch between the stored
  `vector(N)` and the configured `dimensions` now raises
  `ConfigurationError` at `initialize()` — naming both dimensions —
  instead of deferring to an opaque `asyncpg.DataError` at the first
  insert. The guard is read-only (it reads
  `pg_attribute.atttypmod`; no schema is altered or dropped).
  Consumers that (incorrectly) relied on the silent
  `CREATE TABLE IF NOT EXISTS` dimension shadow must drop/migrate the
  mismatched table or reconfigure `dimensions`.

### Fixed

- **`ChromaVectorStore` works against chromadb 1.x and no longer
  corrupts non-scalar metadata.** chromadb's metadata contract is
  scalar-only: it rejects an empty/`None` metadata dict, and — the
  dangerous case — *silently accepts* a list/dict-valued metadata
  value then corrupts it, bleeding the value positionally across
  unrelated collections that share chromadb's process-wide in-memory
  `System`. Every list/dict value (including `[]`) is now encoded to a
  reversible JSON sentinel at the Chroma boundary and restored on read
  (the legacy empty-list sentinel still decodes), so chromadb only ever
  stores scalars and the metadata round-trip — `{"k": []}`,
  `{"k": [...]}`, nested dicts — matches `MemoryVectorStore`/
  `FaissVectorStore` with no cross-store contamination. chromadb result
  fields (now numpy arrays) are coerced before truthiness/indexing,
  fixing `get_vectors`/`search` silently returning no rows. List
  filter values are post-filtered (chromadb's where-engine returns
  zero rows for any predicate against list-valued metadata) unless the
  key is declared in `scalar_metadata_keys`; four-quadrant results are
  unchanged. The `chromadb` floor is now `>=1.0.0`.

- **`MemoryVectorStore`/`FaissVectorStore` now own ingested
  metadata** (copy-on-ingest, parity with `PgVectorStore`/
  `ChromaVectorStore` which already serialize on write). Callers may
  safely reuse or mutate the dict they passed to `add_vectors`
  without corrupting store state, and store-internal keys (`_stale`,
  injected timestamps) no longer leak onto the caller's dict.
  (Behavior already in effect since the config-level `domain_id`
  symmetry change via `VectorStoreBase._apply_domain_default`; this
  entry documents the guarantee and adds a cross-backend conformance
  test.)

- **`FaissVectorStore.get_vectors()` returns stored vectors and
  metadata for every index type.** Previously it returned
  `(None, None)` for all ids on `ivfflat`/`ivfpq` indexes
  (auto-selected for embedding dimensions ≥ 100 — the 384/768/1024
  production case); `flat`/`hnsw` were unaffected. The store now keeps
  the authoritative vectors in an internal side-car (same key space
  as its metadata/timestamp stores) and serves `get_vectors` from
  there instead of FAISS reconstruct-by-id, which is not usable for
  IVF without a maintained direct map that this faiss build refuses
  to combine with `remove_ids`. The FAISS index is retained for
  similarity `search`; `get_vectors`, `delete_vectors`, upsert,
  `clear`, and save/reload stay correct for IVF across re-ingest and
  clear/repopulate cycles. A resolved id whose internal id has no
  stored vector (post-delete reuse race) is logged at WARNING rather
  than being silently indistinguishable from an absent id.
  **Migration:** an index persisted by an earlier `dataknobs-data`
  has no stored-vector side-car, so `get_vectors` returns `None` (and
  empty timestamps) for its ids until rebuilt — re-add the vectors
  (or re-ingest) once; `search` is unaffected, and new indexes need
  no action.
- **`FaissVectorStore` no longer crashes when an IVF store's first
  batch is smaller than `nlist`.** Previously a sub-`nlist` first
  `add_vectors` on an `ivfflat`/`ivfpq` store raised
  `RuntimeError: ... 'is_trained' failed` (the train-skip path fell
  through to `add_with_ids` on an untrained IVF index). The store now
  serves a temporary flat index until the corpus reaches `nlist`,
  then trains the real IVF and migrates to it from the side-car —
  search and `get_vectors` stay correct throughout. The deferred
  state is persisted, so a save/reload before the threshold resumes
  correctly.
- **`FaissVectorStore` IVF search now honors the configured
  `nprobe`.** The index is wrapped in `IndexIDMap2`, which does not
  proxy `nprobe`, so the setting never reached the underlying IVF and
  every `ivfflat`/`ivfpq` search ran at FAISS's default `nprobe=1`
  regardless of `search_params.nprobe` — silently degrading recall.
  `search()` now unwraps the inner index and applies `nprobe` there.

### Changed

- **`PgVectorStore` default `schema` changed from `"edubot"` to
  `"public"`** (the PostgreSQL default). **Review before upgrade:**
  deployments that relied on the implicit default were writing to a
  schema named after an unrelated project; after upgrade they will
  use `public`. To retain prior behavior, set `schema="edubot"`
  explicitly in the store config. No in-tree consumer relied on the
  implicit default.

- **`MemoryVectorStore`, `FaissVectorStore`, and `ChromaVectorStore`
  now honor a config-level `domain_id`** (matching `PgVectorStore`).
  A store constructed with `{"domain_id": "x", ...}` defaults
  `domain_id="x"` into the metadata of vectors added without one and
  AND-composes `domain_id="x"` into the effective filter for
  `search()`, `count()`, `clear()`, and `update_metadata_where()`.
  `clear()` (no filter) on a tenant-scoped store now deletes only
  that tenant's rows rather than wiping the whole collection, and an
  out-of-scope explicit `domain_id` filter resolves to a no-match.
  `PgVectorStore` behavior is unchanged (its SQL predicate already
  enforced this). **Review before upgrade:** consumers that
  previously set `domain_id` in the store config on Memory/FAISS/
  Chroma (where it was silently a no-op) now get real tenant
  isolation — `count()`/`search()`/`clear()` will scope to that
  tenant. One residual cross-backend divergence remains and is
  documented in `vector-filter-semantics.md`: an *explicit*
  `filter={"domain_id": "x"}` is a metadata-key match on Memory/
  FAISS/Chroma but a JSONB-containment probe on PgVector (which
  stores the configured tenant in a column, not in JSONB) — rely on
  config-level scoping, not explicit `domain_id` filters, for
  backend-portable isolation.

## v0.4.18 - 2026-05-13

### Added

- **`AsyncKeyedRecordStore[T]` / `SyncKeyedRecordStore[T]`** — generic
  id-keyed persistence over `AsyncDatabase` / `SyncDatabase` for
  registry / pointer-table use cases.  Encapsulates the `Record`
  two-column (`data`, `metadata`) shape *by construction*: the
  serializer signature is ``(T) -> tuple[dict, dict]`` rather than
  ``(T) -> Record``, so the metadata channel is part of the function's
  type and cannot be silently dropped.  Surface: `put`, `get`,
  `exists`, `delete`, `put_batch`, `get_batch`, `delete_batch`,
  `list`, `count`, `stream`, `search`.  Filter channels —
  `filter_data` and `filter_metadata` — both routed through the
  existing `metadata.X` field-path convention so JSONB pushdown
  works on Postgres / SQLite / DuckDB and `Record.get_value`
  traversal works on memory / file backends.  Exported from
  `dataknobs_data` package root.  Composed by
  `DataKnobsRegistryAdapter`, `ArtifactRegistry`, `RubricRegistry`,
  and `GeneratorRegistry` in `dataknobs-bots`, and by
  `UnifiedDatabaseStorage.save_step` in `dataknobs-fsm`, as the
  single Record-construction site for those registries.

### Changed

- **`limit=0` now produces an empty result across every backend**,
  consistent with Python slice semantics (``limit=None`` →
  unlimited, ``limit=0`` → empty).  Previously the pagination paths
  used truthy-checks (``if query.limit:`` / ``if query.offset:``),
  so ``limit=0`` was silently treated as "no limit".  ``offset=0``
  is now also documented as a no-op rather than a slice that copies
  the full list.

  **Migration:** Audit consumers that pass ``limit=0`` explicitly.
  Any caller that relied on the truthy-check to silently mean
  "unlimited" will now receive an empty result; pass
  ``limit=None`` (or omit the argument) for unlimited semantics.

## v0.4.17 - 2026-05-09

### Added

- **`VectorStore.clear(filter=...)`** — filter-aware clear, now
  supported across all four backend implementations
  (`MemoryVectorStore`, `FaissVectorStore`, `ChromaVectorStore`,
  `PgVectorStore`). When `filter` is `None` (default), behavior is
  unchanged — all vectors are removed. When provided, only vectors
  whose metadata matches the filter are removed; non-matching
  vectors are preserved. The filter shape matches `search()` and
  `count()`; each backend reuses its existing filter-translation
  infrastructure (`_match_metadata_filter` for memory/FAISS,
  `_partition_filter_for_chroma` for Chroma,
  `_build_jsonb_filter_sql` for pgvector).

  This closes a long-standing gap where multi-tenant shared stores
  could not perform per-tenant cleanup without scanning IDs in the
  consumer. `KnowledgeIngestionManager` (in `dataknobs-bots`) now
  uses this to scope its automatic clear-before-reingest by
  `domain_id`.

- **`ChromaVectorStore` accepts `scalar_metadata_keys`** — opt-in
  declaration of metadata keys whose stored values are guaranteed
  scalar (never list-valued). For declared keys with scalar filter
  values, `_partition_filter_for_chroma` pushes a Chroma-native
  `$eq` predicate instead of post-filtering in Python.
  `count(filter=...)` then fetches IDs only (no metadata
  materialization) when the filter pushes down fully — eliminating
  the memory-bound trade-off documented in
  `vector-filter-semantics.md` for the common multi-tenant scoping
  pattern (e.g. `{"domain_id": "x"}`). Backward compat preserved:
  keys not declared keep the conservative post-filter behavior.

- **`vector-filter-semantics.md` documents the pgvector
  config-level `domain_id` swap asymmetry** — when runtime-swapping
  between vector-store backends, `PgVectorStore`'s config-level
  `domain_id` scopes `clear()` automatically while the other three
  backends do not. The doc gives explicit guidance for swap-safe
  consumers.

### Fixed

- **`FaissVectorStore.add_vectors` no longer leaks orphan metadata
  on upsert.** Pre-fix, re-adding an external ID overwrote
  `id_map[ext_id]` without removing the prior internal ID's entries
  from the FAISS index or `metadata_store`, leaving silent residuals
  that filtered `clear()` could not reach (it walks `id_map`).
  Post-fix, the prior internal ID is evicted from FAISS and
  `metadata_store` before the new mapping is assigned.

### Migration

- **No source-compat break.** `await store.clear()` continues to
  work and continues to remove all vectors.
- **Backend-specific note (FAISS).** FAISS has no native filtered
  delete; filtered clear iterates `metadata_store` to collect
  matching IDs and delegates to `delete_vectors(ids)`. This is O(N)
  over stored vectors — acceptable for typical KB sizes, but
  workloads at scale where filtered clear is hot should prefer
  pgvector or Chroma where filtered delete is native.

### Security
- Bumped minimum `duckdb` requirement (extra: `duckdb`) from `>=0.9.0`
  to `>=1.1.0` to exclude versions affected by PYSEC-2024-25 (CVSS
  9.8) and PYSEC-2024-203. This is a major-version bump (0.x → 1.x);
  the public DuckDB API used by `SyncDuckDBDatabase` /
  `AsyncDuckDBDatabase` (connection management, `execute`, `query`,
  Arrow result conversion) is stable across this range.
- Bumped minimum `pyarrow` requirement (extra: `parquet`) from
  `>=14.0.0` to `>=17.0.0` to exclude versions affected by
  PYSEC-2023-238 (CVSS 9.8) and PYSEC-2024-161.

### Changed

- **`validate_database_name()` now raises `ConfigurationError`
  instead of `ValueError`** for consistent exception typing across
  the postgres identifier-validation surface (the new
  `validate_pg_identifier` already raised `ConfigurationError`,
  and config-shape errors belong to the
  `dataknobs_common.exceptions` hierarchy).  External callers that
  catch `ValueError` specifically must update to catch
  `ConfigurationError` (or its base `DataknobsError`).
  `validate_database_name` is internal infrastructure with no
  publicly documented `ValueError` contract, so this is a small
  behavior change rather than a breaking API change.

### Fixed

- **`PostgresBaseConfig._parse_postgres_config` now raises
  `ConfigurationError` when the `table` or `schema` config key is
  not a valid string identifier**, instead of silently propagating
  non-string values through `quote_ident()` and producing broken
  SQL at first query.  Defense-in-depth — the canonical fix for
  the FSM-side `schema`-key collision lives in `dataknobs-fsm`
  itself.  This validator catches misuse from any future
  consumer that accidentally injects a non-identifier value via
  either key.  The same identifier shape (`^[a-zA-Z_][a-zA-Z0-9_]*$`)
  used by `validate_database_name` is enforced for both keys
  through the public `validate_pg_identifier` helper in
  `dataknobs_data.backends.postgres_mixins`.
- **`PgVectorStore` now validates `schema` and `table_name`
  identifiers at construction**, closing the third Postgres
  consumer's parallel hazard.  `PgVectorStore._parse_backend_config`
  reads these keys directly (it does not flow through
  `_parse_postgres_config`), so the records-backend fix above did
  not cover it.  Both consumers now use the same
  `validate_pg_identifier` helper, so a malformed identifier is
  caught with a clear `ConfigurationError` at construction
  regardless of which Postgres consumer the application uses.
- **`AsyncPostgresDatabase.update_batch()` no longer raises
  `PostgresSyntaxError` from a duplicated `RETURNING id` clause**.
  The query was built by `SQLQueryBuilder.build_batch_update_query`,
  which already appends ` RETURNING id` for the postgres dialect
  (sql_base.py:559-561), and then `update_batch` appended
  ` RETURNING id` a second time at postgres.py:1484 — producing
  invalid SQL ending in `RETURNING id RETURNING id`. asyncpg
  rejected the query before any row was updated. Pre-existing
  latent bug uncovered while reviewing PR #303 — no prior test
  exercised `AsyncPostgresDatabase.update_batch` against a real
  Postgres (only sqlite/duckdb async `update_batch` had coverage).
  Fix removes the second `RETURNING id` append; the builder's
  output is already postgres-ready. Sync `SyncPostgresDatabase.
  update_batch` was already correct (its comment "query now
  includes RETURNING clause" was accurate).
- **`AsyncPostgresDatabase.stream_read()` no longer raises
  `TypeError: 'async for' requires an object with __aiter__ method,
  got Cursor`**. The cursor was constructed via
  ``cursor = await conn.cursor(sql, *params)``, which returns an
  asyncpg ``Cursor`` (intended for the explicit-fetch API
  ``await cur.fetch(n)``) and is not an async iterator; the
  subsequent ``async for row in cursor`` then failed before yielding
  the first row. Pre-existing bug uncovered by the new
  ``test_async_stream_read_preserves_record_id`` parity test added
  for the record-id preservation fix above (no prior test exercised
  ``AsyncPostgresDatabase.stream_read`` against a real Postgres). Fix
  iterates the ``CursorFactory`` returned by
  ``conn.cursor(sql, *params)`` directly — matching the asyncpg
  pattern used elsewhere in this file. ``stream_read`` now actually
  streams rows from Postgres for the first time.
- **`AsyncPostgresDatabase.read()`, `search()`, `vector_search()`,
  `stream_read()`, and `_text_search_for_hybrid()` now return records
  with populated `record.id` / `record.storage_id`**, matching the
  sync `SyncPostgresDatabase` behavior. The async `_row_to_record`
  previously copy-pasted the sync serializer body but dropped the
  `ensure_record_id` step, so `await db.read(id)` returned records
  where `record.id` / `record.storage_id` were whatever was in the
  JSON payload (typically `None`) — silently differing from
  `db.read(id)` on the sync backend for the same on-disk row.
  `search()` was the only async call site that compensated explicitly
  (`record.storage_id = str(row['id'])` after `_row_to_record`); the
  other four were silently broken. The fix delegates the async
  `_row_to_record` to the shared
  `SQLRecordSerializer.row_to_record(dict(row))` static helper that
  the sync sibling already uses, so all five async call sites now
  populate the id uniformly. Strictly information-additive — the
  sync backend has always returned the populated id, so consumers
  working against both backends already handle the populated case.

### Changed

- **`SQLRecordSerializer.record_to_row(record, id=None)`** added as
  the outbound counterpart to the existing
  `SQLRecordSerializer.row_to_record(row)` static. Centralizes the
  `id` / `data` / `metadata` row shape so sync and async SQL
  backends do not duplicate the body and silently drift — the same
  shape that produced the inbound `_row_to_record` divergence.
- `SyncPostgresDatabase._record_to_row` and
  `AsyncPostgresDatabase._record_to_row` are now one-line delegations
  to `SQLRecordSerializer.record_to_row`. Behavior is unchanged
  (both bodies were functionally identical pre-consolidation); the
  consolidation eliminates the parallel-implementation drift surface.
- **All four redundant `record.storage_id = str(row['id'])`
  assignments in SQL backend `search()` paths have been removed.**
  After the `_row_to_record`-delegation fix above, every SQL
  backend's search path now goes through
  `SQLRecordSerializer.row_to_record` (directly, or via
  `SQLQueryBuilder.row_to_record`), which calls `ensure_record_id`
  before returning — so the post-call explicit assignments were
  no-ops. Cleanups: `AsyncPostgresDatabase.search()` (postgres.py:
  1362-1363), `SyncPostgresDatabase.search()` (postgres.py:419-420),
  `AsyncSQLiteDatabase.search()` (sqlite_async.py:271-272),
  `AsyncDuckDBDatabase.search()` (duckdb.py:404-405), and
  `SyncDuckDBDatabase.search()` (duckdb.py:952). Behavior unchanged
  (each was a redundant double-write of the same value); the
  cleanup eliminates the future-confusion surface ("why does this
  set storage_id when `_row_to_record` already does?").
- New unit-test module `tests/test_backends/test_sql_record_
  serializer.py` covers `SQLRecordSerializer.row_to_record` and
  `SQLRecordSerializer.record_to_row` directly (round-trip,
  id-population, metadata serialization edge cases). The new
  helpers were previously covered only transitively via integration
  tests requiring a live Postgres.
- `packages/data/docs/record-serialization.md` documents the new
  `record_to_row` static and the inbound/outbound boundary
  contract, with a forward-reference to the sync/async
  inbound-divergence cautionary tale.

## v0.4.16 - 2026-04-29

### Security

- **`get_vector_extraction_sql`, `_build_text_field_concat`, and both `stream_read` implementations now validate field names** against `[A-Za-z_][A-Za-z0-9_]*` before embedding them in SQL string literals (JSONB key positions). All four functions previously accepted input like `"field'name"` or `"'; DROP TABLE;--"`, which breaks SQL syntax or enables injection in the string-literal position where `quote_ident()` does not apply. In `stream_read`, validation fires before the connection check so it raises `ValueError` on first iteration without requiring a live database. Invalid names raise `ValueError`; valid names are unchanged. The shared `validate_field_name(field)` helper in `sql_base` centralises the check and error message; `postgres.py` calls it via the public function rather than reaching into the private `_FIELD_NAME_RE` regex.

### Changed

- **Identifier quoting in all SQL backends**: `SyncPostgresDatabase`, `AsyncPostgresDatabase`, `SyncSQLiteDatabase`, `AsyncSQLiteDatabase`, `SyncDuckDBDatabase`, `AsyncDuckDBDatabase`, `PgVectorStore`, and `PostgresTableManager` now internally quote schema and table names using `quote_ident()` from `dataknobs_utils`. Any valid SQL identifier (mixed-case, reserved words, etc.) is now accepted without pre-quoting. Existing consumers using plain `[a-z_][a-z0-9_]*` names see no behavior change. Vector column names in `AsyncPostgresDatabase` are also fully quoted (`_ensure_vector_column` ALTER TABLE, `vector_search`, `hybrid_search`). `AsyncPostgresDatabase.stream_write()` uses asyncpg's `schema_name=` keyword so the table name is not double-quoted. `postgres_vector.py` helper functions (`build_vector_index_sql`, `get_vector_count_sql`) now accept pre-quoted identifier arguments.

- **`PostgresTableManager.get_table_exists_sql()`** added as a new static method returning `(sql, params)` tuple with `$1`/`$2` parameter binding.

### Added
- `auto_create_table` config option on all SQL-style relational database
  backends — `Sync/AsyncPostgresDatabase`, `Sync/AsyncSQLiteDatabase`,
  `Sync/AsyncDuckDBDatabase`. Default is `True` (no behaviour change for
  existing consumers). When `False`, `connect()` verifies the records table
  exists and raises `RuntimeError` if it doesn't, enabling
  Alembic/Flyway/Sqitch-managed schemas with DML-only application roles.
  Mirrors the existing `PgVectorStore.auto_create_table` contract.
- `SQLTableManager.get_table_exists_sql()` — dialect-aware parameterized
  table-existence query supporting qmark (`?`), numeric (`$1`/`$2`), and
  pyformat (`%(name)s`) placeholder styles. Used internally by all SQL
  backends; both Postgres backends now delegate to this shared helper
  (`SyncPostgresDatabase` with `param_style="pyformat"`,
  `AsyncPostgresDatabase` with `param_style="numeric"`) replacing the
  separate `PostgresTableManager.get_table_exists_sql()` static method.
- `SQLTableManager.coerce_bool()` — public shared helper for coercing
  YAML/env string values (`"false"`, `"0"`, `"no"`) to Python `bool`.
  `None` returns the `default` parameter (``True`` by default). Replaces
  per-backend inline coercion logic for consistent edge-case handling.
  **Behaviour change for `ensure_database`:** the previous inline coercion
  used an allowlist (`"true"`, `"1"`, `"yes"` → `True`; all other strings
  → `False`). `coerce_bool` uses a blocklist (`"false"`, `"0"`, `"no"`, `""`
  → `False`; all other strings → `True`). Unrecognised strings such as
  `"on"` or `"enabled"` now correctly enable the feature rather than
  silently disabling it.
- `SQLTableManager.__init__` now accepts a `param_style` keyword argument
  (`"qmark"` default, `"numeric"` for asyncpg, `"pyformat"` for psycopg2)
  controlling which placeholder style `get_table_exists_sql()` emits.

## v0.4.15

### Breaking
- Individual keys now override the same field from a
  `connection_string` (restoring the historical
  `_parse_postgres_config` precedence). A caller passing
  `{"connection_string": "postgresql://.../dbA", "database": "dbB"}`
  now connects to `dbB`, not `dbA`. Pre-Unreleased releases had
  briefly inverted this.

### Added
- `S3SessionConfig` and `create_boto3_s3_client` in
  `dataknobs_data.pooling.s3` — single canonical layer for boto3 /
  aioboto3 S3 client construction. Used by `SyncS3Database`,
  `AsyncS3Database` (via `S3PoolConfig.to_session_config()`), and
  `S3KnowledgeBackend`. `S3SessionConfig.from_dict` accepts both
  `region`/`region_name` and both legacy (`access_key_id`,
  `max_workers`, `max_retries`) and canonical (`aws_access_key_id`,
  `max_pool_connections`, `max_attempts`) key shapes so one config
  dict feeds every S3 construct.
- **`PgVectorStore` now tracks `updated_at`** on each row. The schema
  gains `updated_at TIMESTAMP DEFAULT NOW()`, refreshed to `NOW()`
  on every upsert (same-ID `add_vectors`) and on `update_metadata`;
  `created_at` is preserved on upsert. Pre-existing tables gain the
  column via idempotent `ALTER TABLE ADD COLUMN IF NOT EXISTS`
  during `initialize()` when `auto_create_table=True`; pre-existing
  rows keep `updated_at IS NULL` until re-ingested — treat `NULL` as
  "not re-ingested since the column was added." Consumers with
  `auto_create_table=False` must apply the ALTER manually (SQL in
  the `pgvector-backend.md` doc). Memory (in-process) tracks the
  same (created, updated) tuple and preserves it through the pickle
  round-trip.
- **`VectorStore` timestamp exposure** — `include_timestamps=True`
  on `get_vectors()` and `search()` returns `_created_at` /
  `_updated_at` in the metadata dict. Format (`iso` / `epoch` /
  `datetime`) and key names are configurable via a new `timestamps`
  config block on every `VectorStoreBase` subclass. Supported by
  `MemoryVectorStore` and `PgVectorStore`;
  `FaissVectorStore` and `ChromaVectorStore` do **not** yet accept
  the `include_timestamps` kwarg (calling it raises `TypeError`) —
  deferred to a follow-up. Collision policy: consumer
  metadata values for a configured timestamp key always win; a
  WARNING is logged once per process per colliding key. See
  `packages/data/docs/vector-timestamps.md` for the full contract.

### Changed
- **Behavior change (Defect A):** `PgVectorStore` `id_type` default
  changed from `"uuid"` to `"text"`. RAG consumers passing chunk ids
  such as `"01-fundamentals_0"` now work out-of-the-box. **No data
  migration is required** — `CREATE TABLE IF NOT EXISTS` is a no-op
  on existing tables. **A config update IS required** for pre-flip
  consumers whose tables use a UUID `id` column: add
  `id_type: "uuid"` to the store config, otherwise inserts and
  lookups will fail with a guided `ValueError` pointing at the fix.
- `PgVectorStore`, `PostgresPoolConfig`, `AsyncPostgresDatabase`, and
  `SyncPostgresDatabase` now accept individual `host`/`port`/
  `database`/`user`/`password` keys plus `POSTGRES_*` env-var
  fallbacks. `DATABASE_URL` env fallback now works uniformly across
  all postgres-using constructs (previously only PgVectorStore).
- `SyncPostgresDatabase._open_connection` no longer uses
  `DotenvPostgresConnector` directly; the connection path goes through
  `normalize_postgres_connection_config`, which reads `.env` /
  `.project_vars` files as an additional env fallback layer
  (preserving the retired connector's auto-loading behavior for
  developers who keep secrets in those files).
- **Behavior change:** `SyncS3Database` and `S3KnowledgeBackend` no
  longer default `region` to `"us-east-1"`. Both now defer to
  boto's resolution chain (`AWS_DEFAULT_REGION` env →
  `~/.aws/config` → IMDS → `us-east-1` terminal fallback) when no
  region is configured. Consumers who set `AWS_DEFAULT_REGION`
  previously had it silently overridden — it is now honored.
  Consumers explicitly passing `region: "us-east-1"` see no change.
  Consumers with no AWS config anywhere still terminate at
  `us-east-1` (boto's fallback), preserving existing behavior.
- `S3PoolConfig.from_dict` now accepts `region` (in addition to
  `region_name`), so the same config dict feeds sync and async S3
  paths without rename.
- `SyncS3Database._ensure_bucket_exists` now resolves the effective
  region from `client.meta.region_name` when `region` is unset, so
  bucket creation correctly applies `LocationConstraint` for
  env-derived regions.
- `S3SessionConfig.to_client_kwargs()` and `validate_s3_session`
  automatically add `use_ssl=False` when `endpoint_url` starts with
  `http://` (LocalStack, MinIO, dev S3-compatible servers),
  preserving the previous `SyncS3Database` behavior. `https://`
  endpoints leave `use_ssl` unset so boto's default (`True`) applies
  — a slight tightening of the prior code, which set `use_ssl=False`
  for *all* custom endpoints regardless of scheme. Callers can
  override either case via
  `extra_client_kwargs={"use_ssl": ...}`.

### Fixed
- **Defect C:** `asyncpg.DataError` raised by a `PgVectorStore` when
  the configured `id_type` disagrees with the actual id value or
  column type is now wrapped as a guided `ValueError`. Both
  directions are covered: `id_type="uuid"` + non-UUID id, and
  `id_type="text"` + UUID-typed column (the common post-Defect-A
  migration case). The message names the offending id, the table, and
  the exact config or schema change required.
- `PgVectorStore.delete_vectors` now validates ids client-side when
  `id_type="uuid"` so a bulk delete containing one malformed id
  surfaces that specific id in the error instead of dumping the
  full list.
- `validate_s3_session` no longer passes an empty `endpoint_url`
  kwarg to boto when none is configured.
