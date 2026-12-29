# Changelog

All notable changes to the dataknobs-utils package will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

- **`elasticsearch_responses`**: `error_type`, `error_reason`,
  `says_document_missing`, `says_index_exists`, `says_rrf_unsupported`,
  `incomplete_reason` and `incomplete_failures`, which read the body of an
  Elasticsearch response. A missing document and a missing index are both a 404,
  and the body is what tells them apart.
- **`PostgresDB.query_rows()` and `PostgresDB.stream_rows()`.** `query_rows`
  returns rows as dicts of the driver's values rather than a DataFrame.
  `stream_rows` yields them through a server-side cursor in a read-only
  transaction, on a connection opened for that iterator alone
  (`DotenvPostgresConnector.open_conn()`), so a statement run on the object
  between rows cannot end the transaction the cursor lives in. The connection
  closes when the iterator is exhausted or closed, and `close()` reaches one
  that was abandoned.

### Changed

- **BREAKING: a request `SimplifiedElasticsearchIndex` sends and Elasticsearch
  refuses raises `ElasticsearchRequestError`** (new; carries `status` and
  `body`). `count` and `delete_by_query` answered 0, `get` `None`, `index`
  `{"_id": None, "result": "error"}`, and `exists`, `create`, `update`,
  `delete` and `refresh` `False`. A missing document is still `None` or
  `False`, and `create` of an existing index and `delete` of a missing one are
  still `False`. `search` still returns the response: its `result` is now the
  error, where it was replaced with an empty hit list.
  `count` raises it too when some shard did not answer, where it answered what
  the other shards counted. Such a `search` still succeeds, and its `_shards`
  says so.
  `index` refuses a negative `max_retries` with `ValueError`; it sent nothing and
  answered `{"_id": None, "result": "error"}`.
- **`SimplifiedElasticsearchIndex` no longer prints every response to stderr.**
- **The package door imports its submodules lazily (PEP 562).**
  `dataknobs_utils/__init__.py` imported all fifteen *"for easy access"*, and
  the package declares no optional extras, so a consumer reaching **one**
  function paid for all fifteen. Measured in a fresh interpreter, that single
  import line loaded **1,342 modules in 303 ms** and pulled `nltk`, `pandas`,
  `numpy`, `psycopg2`, `lxml`, `beautifulsoup4`, `requests`, `graphviz`,
  `defusedxml`, `python-dotenv` and `json-stream` behind it. It now loads
  **64 modules in 5 ms** and reaches none of those.

  The case that found it: a consumer adding `dataknobs-data` to a package
  declaring `dataknobs-common` alone went from 2 third-party distributions to
  34, and the twenty-eight beyond the four `dataknobs-data` declares arrived
  behind this door — for one name, `quote_ident` out of `sql_utils`, reached
  by the **in-memory** backend. Measured over that chain: `import
  dataknobs_data` falls **2,088 → 1,592 modules** and **946 → 842 ms**, and
  seven of the eleven heavy roots go. The four that remain — `numpy`,
  `pandas`, `psycopg2`, `python-dotenv` — are `sql_utils`' own module-level
  imports, which a lazy door does not reach.

  **Every spelling a caller uses still works**, and that is asserted rather
  than assumed: `from dataknobs_utils import json_utils`, `import
  dataknobs_utils.json_utils` and attribute access all resolve, `dir()` still
  lists the submodules, and an unknown name still raises `AttributeError`
  rather than letting an `ImportError` escape. The pattern is this
  repository's own — `dataknobs_common.events`, `dataknobs_bots.knowledge`
  and `dataknobs_llm.tools` all defer behind `__getattr__` for the same
  stated reason.

  **This changes what a process imports, not what a consumer installs.** That
  follows from what `pyproject.toml` declares, and moving a dependency into an
  extra is a separate change with its own compatibility surface.

- **the JSON index tree binds `children` once rather than re-reading it.**
  `dataknobs-structures` now answers `Tree.children` with a fresh tuple rather
  than the list the node holds, so each read allocates one. The path builder
  in `json_utils` tested it and then indexed it, which is two reads per element
  of every indexed path; it now reads once. No behaviour changed.

### Licensing

- **Relicensed from MIT to Apache-2.0.** This version and every later version
  of `dataknobs-utils` is licensed under the Apache License, Version 2.0. **All
  previously released versions remain under the MIT License**, on the terms
  under which they were published — the change is not retroactive, and the MIT
  text is preserved in `LICENSES/MIT-historical.txt`. Distributions now ship
  `LICENSE` and `NOTICE`, the package metadata declares
  `License-Expression: Apache-2.0`, and every shipped source file carries an
  SPDX `Apache-2.0` header. Building the package now requires
  `hatchling>=1.27`, which is where that metadata became expressible.

### Security

- Bumped minimum `python3-nmap` requirement from `>=1.5.0` to `>=1.5.1`.
  1.5.0 declares `sphinx` and `sphinx-rtd-theme` as runtime dependencies, so an
  install at the floor carried a documentation toolchain, and with it a
  `docutils` older than 0.23.1, affected by GHSA-c3cf-rq9c-2hg9 /
  CVE-2026-144963 (CVSS 8.2, TeX injection through image URIs in the LaTeX
  writer) and GHSA-v94f-35v7-v735 / CVE-2026-144966 (CVSS 6.1, XSS through
  image alt text in the HTML writers). 1.5.1 requires only `simplejson`, so
  none of those packages is installed. Neither flaw is reachable from this
  package, which renders no reStructuredText. Surfaced by the floor-resolve
  audit (`bin/audit-floor.sh`).

- Bumped minimum `nltk` requirement from `>=3.10.2` to `>=3.10.4` to exclude
  versions affected by 17 advisories. 3.10.3 fixes sixteen (highest CVSS 9.8:
  PYSEC-2026-3749 / GHSA-m4rf-3fr8-xwx3): PYSEC-2026-3733, PYSEC-2026-3735,
  PYSEC-2026-3736, PYSEC-2026-3737, PYSEC-2026-3738, PYSEC-2026-3739,
  PYSEC-2026-3741, PYSEC-2026-3748, PYSEC-2026-3749, PYSEC-2026-3751,
  PYSEC-2026-3752, PYSEC-2026-3790, GHSA-5gh2-94qg-qppq, GHSA-6hwm-xvph-95vm,
  GHSA-ff5c-cp5c-9wjf and GHSA-vp2x-qp44-57v7. 3.10.4 fixes the seventeenth,
  GHSA-8mgp-746c-j5xp / PYSEC-2026-3740 / CVE-2026-81726 (CVSS 8.3): nltk's
  model-artifact APIs called raw `open()` on caller-controlled paths and so
  read and wrote outside the roots nltk pathsec allows. 3.10.4 restricts model
  save and load to data roots. OSV's PYSEC record reports this one fixed in
  3.10.3, but the GHSA record's `last_affected: 3.10.3` is the accurate one,
  which is why the floor goes to 3.10.4. None of the affected entry points
  (`TransitionParser.train`/`parse`, `AveragedPerceptron.save`/`load`,
  `PerceptronTagger.save_to_json`, `save_maxent_params`) is called in this
  workspace. Surfaced by the floor-resolve audit.

  **What nltk 3.10.4 can change for a consumer of `get_nltk_resources_dir()`
  and `get_nltk_wordnet()`.** nltk 3.10.4 puts every file path through a
  sandbox, and two parts of it reach the directory these functions use.
  That directory is `NLTK_DATA` if set, otherwise
  `$DATADIR/opt/nltk_resources`, where `DATADIR` defaults to `~/data` and
  falls back to `/data`.

  - **A data directory another account can write to is skipped**, and so is
    one with such a directory on the way to a resource. A shared, group- or
    world-writable `/data`, common on servers and in container images, no
    longer yields wordnet. `get_nltk_wordnet()` still returns the corpus
    loader, but the first lookup (`wn.synsets(...)`) raises `LookupError`,
    after a `RuntimeWarning` that reads *"NLTK will not read data from
    '<dir>': it is writable by, or owned by, another account"*. Fix:
    `chmod go-w` the directory (the warning's own remedy), or point
    `NLTK_DATA` at a private directory.
  - **Downloaded archives are written mode `0600`**, so only the account that
    downloaded them can read them. A directory populated by one account and
    read by another needs extracted corpora. nltk extracts automatically when
    the download runs as root or outside the downloading account's home
    directory, and `nltk.download(..., extract=True)` forces it.

### Fixed

- **`expand_value_in_message` does not match a value inside a word written
  with a combining mark.** Its word-boundary check used `str.isalnum`, which is
  False for every combining mark, so `cafe` matched inside a decomposed
  `café` and expanded from the middle of the word. It asks
  `dataknobs_common.text.is_token_boundary` at both ends now, the rule the
  scanning rungs use: a value is whole when no word straddles either end. So
  a value may also start or end on punctuation after a letter (`&co` in
  `Smith&co`), which the old check refused.
- **`expand_value_in_message` returns the value it found, after a character
  that lowercases to more than one.** It found the value in `message.lower()`
  and sliced `message` at those positions, but lowering is not
  length-preserving: `İ` becomes two characters, so every position after one
  pointed too far right, and `"İİ ok and fine"` expanded `ok` to `"a"`. It
  matches case-insensitively against `message` itself now, and reports an
  expansion only when it absorbed something, so a bare case difference that
  lowering does not map one-to-one (`Istanbul` found as `İstanbul`) returns
  `None` as any other case difference does.
- **`stream_record_paths`, `get_records_df` and `RecordPathBuilder` write each
  record once.** A record holds its own values plus the shared values (those
  with no array index) delivered before it ends, and no other record's values.
  Before, every record repeated all the records before it, so
  `[{"a":1,"b":[2,3]},{"a":4}]` came out as four growing records rather than
  two. Records are keyed by array index, so each element of a top-level array
  is its own record (`[1,2,3]` is three records), and arrays of arrays group
  correctly. The behaviour lives in `ArrayElementAcceptStrategy`, which now
  distributes only shared values and treats a negative `max_array_level` as
  "do not split by array", as documented.
- **`PathSorter` honours its documented limits.** An undersized group is the
  one at `close_group`'s `idx` that is dropped, `close_group` then returns
  `None`, and `add_path` returns `None` when the group it closed was dropped.
  `add_path` holds up to `max_groups` groups, not one fewer.
- **`filepath_generator(descend=False)` honours `files_only`**, yielding only
  files unless `files_only=False`.
- **`write_lines` sorts before opening its target**, so a list that cannot be
  sorted raises `TypeError` and leaves an existing file untouched.
- **`run_command` waits for a child it stops.** When the callback returns a
  false value, the child is killed and waited for, and its exit status is
  returned (`-9` on POSIX), not usually `0`. A callback that raises has the
  child killed and waited for before the exception propagates, so no child is
  left running or unreaped.

## v2.0.2 - 2026-08-26

### Fixed

- **An emoji immediately after the Status Counts block was dropped from the
  loaded data, and nothing said so.** `EmojiData._load_emoji_test` verified the
  file's status tallies with a nested `for line in f` over the *same* handle as
  the outer loop. The line that terminated the inner loop had already been
  consumed by the time the outer loop resumed, so it was never classified — if
  it was an emoji definition, that emoji was silently absent from the result.
  The check is now a mode of the single loop, so the terminating line is
  classified like every other. In the shipped Unicode 15.0 data that line is
  blank and nothing was lost, which is precisely what made this worth fixing
  rather than leaving: whether an emoji went missing depended on a property of
  the input file that nothing stated and nothing checked.

## v2.0.1 - 2026-08-19

### Fixed

- **`upload` rejected a DataFrame with default column labels, and said only
  `Invalid SQL identifier: 0`.** Rejecting is right — an unnamed SQL column is
  not something `upload` should invent a name for — but the message named
  neither the subject, nor that pandas supplies integer labels by default, nor
  that `df.columns = [...]` is the fix. Labels are now checked up front, and
  the error names every offending position with its type.

  A *repeated* label is refused in the same place, naming the label and its
  positions. Two columns of one name have no distinguishable destination in the
  INSERT, so the frame could never have uploaded; it now fails up front with a
  message that says which label, rather than deeper in with one that does not.

- **`upload` built a syntactically invalid INSERT for a DataFrame with no
  rows.** The VALUES list is joined from the frame's rows, so an empty frame
  produced `INSERT INTO "t" ("a") VALUES ` and the server answered with a
  syntax error. A frame with no rows is an ordinary result — a filter that
  matched nothing, a batch that came up empty — and nothing distinguished it
  from the frames that worked, so callers had to test `len(df)` before every
  call. It now creates the table and inserts nothing, since a caller uploading
  an empty frame is asking for somewhere to put the rows they did not have
  this time. A frame with no columns is empty on the same terms.

- **An `object` column holding lists or arrays uploads as text.** The declared
  `varchar` width and the written value are both produced by `str`, so a
  container round-trips as its Python repr instead of having to be flattened
  before upload.

- **`PostgresRecordFetcher.get_records` inlined three identifiers unquoted, and
  one of them is caller-supplied per call.** The field list, the table name and
  the ID field name all went into the SQL through bare f-string slots, while
  every other SQL site in the module already used `quote_ident`. Because
  `fields_to_retrieve` is a per-call argument, it was a reachable injection
  vector rather than a hardening gap: a fetcher configured for one table
  returned a column from another one, plus `current_user`, through nothing but
  that parameter. The same gap broke ordinary input — a legitimate `Mixed Case`
  column name failed with `column "mixed" does not exist`.

  All three positions are now quoted. `fields_to_retrieve` is a list of column
  names, which is what the parameter already means on the other `RecordFetcher`
  implementations, so this matches the family rather than narrowing it.

- **`get_records` inlined its `ids` too, and was safe only by side effect.**
  Entries passed through `str(value + offset)`, which raises `TypeError` on
  anything non-numeric — so caller text could not reach the SQL, but only
  because of what the arithmetic happened to reject. Two things fell outside
  it: an empty list built `IN ()`, which is a syntax error, and a `nan` or
  `inf` survived the addition to arrive as a bare literal the server refused.
  The values are bound now, and `operator.index` states the requirement the
  arithmetic used to imply — `ids` is declared `List[int]`, so a string or a
  float is refused rather than coerced. (`int()` would accept `"5"` and
  silently truncate `1.9` to `1`, returning a different, wrong row where the
  caller previously got none.) numpy integers are still accepted, since ids
  commonly come from a DataFrame column. An empty `ids` returns an empty frame
  carrying the same columns a populated one would, matching both sibling
  fetchers; a zero-column frame would make `got["id"]` raise `KeyError` on a
  result that merely has no rows.

- **`table_head` interpolated its row count.** `LIMIT {n}` was the last caller
  value in the module reaching SQL by interpolation. It is bound.

- **`PostgresDB` never closed a connection, and opened a new one per call.**
  psycopg2's `with conn` is a *transaction* scope, not a close, so every
  `query` / `execute` / `upload` left its connection open — and the class had
  no `close()` at all. Nothing accumulated, because CPython reclaims the
  connection when the frame exits, which is an interpreter detail rather than
  anything the code arranged, and it does not cover a caller of the public
  `get_conn()`. What the mask did not hide was the cost: a full TCP+auth
  handshake in front of every call, measured at 79% of wall time for a trivial
  `SELECT 1`.

  `DotenvPostgresConnector` now holds one connection **per thread** and reuses
  it. Per thread because reuse must not become sharing: psycopg2's `with conn`
  transaction block is not re-entrant, so two threads on one connection raise
  `the connection cannot be re-entered recursively` — and beneath that error
  they would share a transaction, where either thread's commit commits the
  other's uncommitted work. `close()` reaches every connection the connector
  opened on any thread, and a thread that exits releases its own without
  waiting for it, so a pool that cycles workers does not accumulate backends.
  `PostgresDB` gains `close()` and context-manager support; a connector passed
  in explicitly belongs to its caller and is left open.

  A cached connection is validated with `SELECT 1` before being handed back.
  `connection.closed` reports only what this process did to the connection, so
  a backend killed by `pg_terminate_backend`, an idle timeout or a pooler
  eviction leaves it reading 0 — and the socket cannot settle it either, since
  readable means EOF, an error *or* data, and a terminated backend sends an
  error message before closing. Only a round trip distinguishes them. It costs
  0.29 ms against the 4.1 ms handshake reuse saves; `validate_on_reuse=False`
  trades it back, though the free local checks still run so a connection libpq
  has already given up on is never returned. The probe runs under `autocommit`
  when the connection is idle, so it never returns one idle-in-transaction, and
  it joins rather than disturbs a transaction the caller already has open.

  What the probe asks is whether the **server answered**, not whether the
  statement succeeded. A live server refuses every statement inside an aborted
  transaction and cancels one that trips `statement_timeout`, and in both cases
  the reply is itself the proof of life; conversely, a local status of "in a
  failed transaction" says nothing about the backend, which
  `idle_in_transaction_session_timeout` reaps exactly as it reaps an open one.
  `connection.closed` separates the two, because psycopg2 sets it when the
  transport failed and leaves it alone when the server merely refused — so an
  aborted transaction is handed back for its caller to unwind, and a killed one
  is replaced.

  `query` / `execute` / `upload` use a **different connection** from the one
  `get_conn()` hands out. A transaction belongs to a connection and those
  methods each enter `with conn`, which commits on the way out — so on a shared
  connection an ordinary `query` would commit whatever the caller had left
  open, with nothing nested and nothing raised. A thread that calls `get_conn`
  therefore holds two connections; one that never calls it holds one, as
  before.

  **Compatibility:** `close()` is a shutdown operation rather than a barrier —
  it does not wait for other threads to go idle, so join workers before calling
  it. Whatever `psycopg2.connect` returns must be weak-referenceable, which
  every real connection is; a test that patches `connect` to return a bare
  `object()` will need a stand-in that is.

- **`upload` sent every value as text, so nothing reached psycopg2 typed.**
  Cells were rendered with `str()` over `df.to_records()`, which produced four
  distinct failures: a null arrived as the text `'nan'`/`'<NA>'`, which no
  typed column accepts at any width; `to_records()` upcast a nullable `Int64`
  to float, sending `'1.0'` into the integer column just created for it; `str`
  on a timedelta follows the column's resolution, so a `timedelta64[ns]` column
  produced `'86400000000000 nanoseconds'` and `interval` rejected it outright;
  and on a `varchar` column the null rendering failed as a *width* error, since
  the declared width measured the non-null values.

  Values are now gathered per column, so each keeps its own dtype, and passed
  as typed parameters. Nulls become SQL `NULL`. Columns the ladder types as
  `varchar` still go through `str` — that branch is the catch-all for dtypes
  with no SQL type, and it is measured with the same `str` that writes it.

- **`PostgresDB` generated a `CREATE TABLE` that crashed on boolean and
  timestamp columns, and typed duration columns as `integer`.**
  `_psql_schema_line` named only integer and float, and fell through to
  `df[col].str.len()` for everything else — encoding "not integer and not
  float, therefore a string". A `bool`, `datetime64[ns]`, nullable `boolean` or
  tz-aware `datetime64[ns, tz]` column reached `.str` and raised
  `AttributeError`, so the table could not be created at all; a
  `timedelta64[ns]` column was emitted as `integer`, because `timedelta64`
  subclasses `np.signedinteger` and `np.issubdtype(dtype, np.integer)` reports
  it as one.

  The ladder now maps `bool` → `boolean`, `datetime64` → `timestamp`, tz-aware
  `datetime64` → `timestamptz` (a bare `timestamp` would discard the offset),
  and `timedelta64` → `interval`, alongside the existing `integer` / `real` /
  `varchar`. An integration test uploads one column per family into a live
  PostgreSQL and reads it back, so the emitted types are checked against real
  type input functions rather than only against expected strings.

### Changed

- **Float columns are typed by width too.** `real` is 4-byte `float4`,
  carrying about 7 significant digits, and `float64` is pandas' default: a
  value with more precision was accepted and silently rounded, so
  `1.2345678901234567` read back as `1.2345679`. Unlike its integer sibling
  this never failed, which is what made it the worse of the two -- the round
  trip looked successful. 64-bit floats now map to `double precision`, by the
  same itemsize rule, so a `float32` column keeps `real`.

- **Integer columns are typed by range rather than by family.** `integer` is
  PostgreSQL's 4-byte type while pandas defaults to `int64`, so a column
  holding a value past 2<sup>31</sup> created a column its own data could not
  enter: the `CREATE TABLE` succeeded and the `INSERT` then failed. 64-bit
  integers now map to `bigint`, and a genuinely narrow column keeps `integer`.
  Nullable extension dtypes are measured by the numpy dtype behind them, which
  they do not expose an itemsize for.

  Range rather than width, because **PostgreSQL has no unsigned integer
  types**: `integer` is a *signed* int4 stopping at 2<sup>31</sup>−1, so a
  `uint32` running to 2<sup>32</sup>−1 needs a `bigint` despite being four
  bytes wide. `uint64` overflows `bigint` for the same reason, with no wider
  integer type to be promoted into, and maps to `numeric(20)`.

  Note the interaction with `CREATE TABLE IF NOT EXISTS`: a table already
  created with the narrower column keeps it, so an existing estate has column
  widths that depend on when each table was made.

- **`_psql_schema_line` is one ladder rather than two.** It previously branched
  on `isinstance(dtype, np.dtype)` and repeated the whole ladder in each half,
  because `np.issubdtype` raises `TypeError` on every pandas `ExtensionDtype`.
  `pd.api.types` predicates answer correctly for numpy dtypes and
  `ExtensionDtype`s alike, so the split — and the drift it allowed between the
  two copies — is gone. This removes the last `np.issubdtype` calls in the
  workspace.

  The write side now reads that same ladder rather than restating it. Deciding
  which columns are text was a separately maintained negated predicate, so the
  two agreed only as long as someone kept them in step — and disagreement is
  precisely how `'nan'` came to be sent into a typed column. The type decision
  is split out from the width measurement so both callers can share it.

- **The `varchar` width is measured on the rendered value, with the renderer
  that sends it.** `upload` renders `varchar` cells with `str`, so
  `_psql_varchar_width` measures `dropna().map(str).str.len()` instead of
  calling `.str` on the column directly. An object column holding non-strings
  previously raised `AttributeError`. `map(str)` rather than `astype(str)`
  because the two disagree on some object payloads — a `bytes` value measures
  3 under `astype` and is sent as the 6-character `b'abc'` — which declared the
  column narrower than the text written into it. String columns are unaffected,
  nulls are still excluded, and an empty column still yields `varchar(1)`.

- **A column of empty strings no longer emits `varchar(0)`.** The width guard
  covered "nothing to measure" but not "measures zero", so a column whose
  values are all `""` — routine in CSV and ETL loads — produced a declaration
  PostgreSQL refuses outright (`length for type varchar must be at least 1`),
  losing the whole table rather than a value. The floor is now 1 in both cases.

## v2.0.0 - 2026-08-11

### Changed

- `RequestHelper`'s request body accepts a serialized `str` or `bytes` as well
  as a mapping. The bodies are sent as `data=`, where a mapping is form-encoded
  and a string is sent verbatim — which is how the Elasticsearch helper in this
  package has always passed pre-serialized JSON, against a declared type that
  admitted only the mapping.

- The five convenience wrappers declare their real return type,
  `ServerResponse`, rather than `Any`; so does `ElasticsearchIndex._request`.
  Their docstrings already said so.

### Fixed

- **`RequestHelper.get` / `post` / `put` / `delete` / `head` sent requests with
  no timeout at all.** The convenience wrappers spell "unset" as `None` and
  passed it straight through to `request()`, which spells it as `0` and so
  never substituted the helper's configured timeout. `timeout=None` reaches
  `requests` as *wait indefinitely* — on a call the caller believed carried the
  default it configured. `request()` now treats both spellings as unset, so
  every wrapper falls back correctly; an explicitly passed timeout still wins.

- **`load_project_vars` could return `None` values and raise `TypeError` when
  asked to set the environment.** A bare `KEY` line in a `.project_vars` or
  `.env` file — no `=` at all — is reported by `python-dotenv` as `None`, which
  the declared `dict[str, str]` return type does not admit and which
  `os.environ` cannot hold. Such entries are now dropped rather than coerced:
  `KEY=` remains how an empty value is spelled, so coercing would turn a
  malformed line into a plausible-looking one.

- Raised the `nltk` floor to `>=3.10.2`, excluding the broken 3.10.1
  release. 3.10.1 shipped an import-security hook (`nltk/inisec.py`) that
  blocked any module whose install path resolved under the current working
  directory, without excluding an in-tree virtualenv. With the venv inside
  the project — uv's default layout — every nltk-initiated `import regex`
  raised `ImportError: Blocked import of regex from current working
  directory`, which in this workspace made six of the nine workspace packages fail to import at all;
  running with `cwd=/` blocked the standard library. The `PYTHONSAFEPATH`
  workaround named in the error message does not help, because the check
  is path containment rather than `sys.path` membership. Upstream removed
  the module in 3.10.2.

## v1.2.18 - 2026-07-29

## v1.2.17 - 2026-07-20

## v1.2.16 - 2026-07-15

### Added

- `SimplifiedElasticsearchIndex.index()` gains an optional `op_type` parameter.
  Pass `op_type="create"` for an atomic insert that fails closed on a colliding
  document id: the resulting HTTP 409 is raised as the new
  `ElasticsearchConflictError` (rather than returned), so callers handle a
  create-conflict with the same `try`/`except` shape the native async client
  uses.
- `SimplifiedElasticsearchIndex.update()` and `.delete()` gain optional
  `if_seq_no` / `if_primary_term` parameters for optimistic-concurrency
  (compare-and-set) writes. When both are supplied the write proceeds only if
  the document still carries that `_seq_no`/`_primary_term`; a stale token on an
  existing document is a 409 raised as `ElasticsearchConflictError`, while a
  missing document is a 404 that returns `False` (an absent id never conflicts).
  Omitting them preserves the existing unconditional `bool`-returning behavior
  exactly.

### Fixed

- `SimplifiedElasticsearchIndex` now percent-encodes the document id in the REST
  path for `index()`, `get()`, `update()`, `delete()`, and `exists()`. A document
  id containing `/` (hierarchical keys such as `artifacts/alice/report/final`),
  or any other path-reserved character, was previously interpolated raw into the
  `_doc/<id>` path, so Elasticsearch parsed it as extra route segments and the
  operation silently failed (`index()` returned `{"_id": None, "result": "error"}`).
  Ids are now encoded with `safe=""`, so slash-delimited and other special-char
  ids round-trip correctly.

### Security

- Bumped minimum `nltk` requirement from `>=3.9.4` to `>=3.10.0` to exclude
  versions affected by GHSA-p4gq-832x-fm9v / PYSEC-2026-2078 / CVE-2026-54293
  (CVSS 7.5, path traversal in `nltk.data.find()` / `load()` via percent-encoded
  `..%2f` sequences that bypass the `../` regex check once `url2pathname()`
  decodes them), fixed in 3.10.0. Flagged at the floor resolve by the
  `dependency-update` workflow. The related PYSEC-2026-597 / CVE-2026-12243
  (same path-traversal class) has no upstream fix and remains accepted — not
  reachable from this codebase, which loads only fixed corpus names
  (wordnet/omw-1.4/wordnet_ic) and never passes caller-controlled strings into
  `nltk.data.find()`.

## v1.2.15 - 2026-07-07

### Security

- Acknowledged GHSA-p4gq-832x-fm9v and PYSEC-2026-597 / CVE-2026-12243
  (both CVSS 7.5, path traversal in `nltk.data.find()` / `load()` via
  percent-encoded `..%2f` sequences that bypass the `../` regex check
  once `url2pathname()` decodes them) against the `nltk>=3.9.4` floor,
  flagged at the floor resolve by the `dependency-update` workflow.
  Both affect all `nltk` versions through 3.9.4 with no upstream fix.
  Not reachable from this codebase: `resource_utils` loads only the
  fixed corpus names (`wordnet` / `omw-1.4` / `wordnet_ic`) and never
  passes caller-controlled strings into `nltk.data.find()`. The inline
  floor comment in `pyproject.toml` records the rationale.

## v1.2.14 - 2026-06-22

## v1.2.13 - 2026-05-26

### Added

- **`sslmode` parameter on `DotenvPostgresConnector` and `PostgresDB`.**
  Both now accept an optional `sslmode: str | None = None` that is
  forwarded to `psycopg2.connect` only when set (libpq's own default
  applies otherwise, preserving prior behavior). This lets sync
  Postgres consumers request a TLS mode (`"require"`, `"verify-full"`,
  …) through the connector. When an existing `DotenvPostgresConnector`
  instance is passed to `PostgresDB`, the connector's own `sslmode` is
  retained and the `PostgresDB` argument is ignored.

## v1.2.12 - 2026-05-19

## v1.2.11 - 2026-05-13

### Fixed
- Bumped minimum `psycopg2-binary` requirement from `>=2.8.6` to
  `>=2.9.10` to exclude versions that lack cp312/cp313 wheels.
  2.8.6 has no wheels past cp39, and 2.9.9 lacks cp313; falling
  back to a source build requires `pg_config`/`libpq-dev` and is
  not portable. Surfaced by the floor resolve step in the
  `dependency-update` workflow.

## v1.2.10 - 2026-05-09

### Security
- Bumped minimum `nltk` requirement from `>=3.7` to `>=3.9.4` to
  exclude versions affected by GHSA-rf74-v2fm-23pw, CVE-2026-33230,
  and CVE-2026-33231 (one DoS, two in the WordNet browser HTTP
  component).
- Bumped minimum `requests` requirement from `>=2.25.0` to
  `>=2.33.0` to exclude versions affected by PYSEC-2023-74 and
  GHSA-9hjg-9r4m-mvj7 / GHSA-9wx4-h78v-vm56 / GHSA-gc5v-m9x4-r6x2.
- Bumped minimum `lxml` requirement from `>=4.6.0` to `>=6.1.0` to
  exclude versions affected by PYSEC-2020-62, PYSEC-2021-19,
  PYSEC-2021-852, PYSEC-2022-230, and GHSA-vfmq-68hx-4jfw. This is
  a major-version bump (4.x → 6.x); the public lxml API used in
  `dataknobs_utils.xml_utils` is stable across this range.
- Bumped minimum `python-dotenv` requirement from `>=0.19.0` to
  `>=1.2.2` to exclude versions affected by GHSA-mf9w-mj56-hr94.
  This is a major-version bump (0.x → 1.x); `load_dotenv()` and
  related public APIs are unchanged.

## v1.2.9 - 2026-04-29

### Security

- **`PostgresDB.upload()` and `_create_table` now quote DataFrame column names** with `quote_ident()`. Column names were previously joined raw into INSERT and CREATE TABLE statements, allowing columns named with spaces, reserved words, or special characters to produce invalid SQL. `psql_schema_line` has been extracted as `PostgresDB._psql_schema_line(df, col)` (a `@staticmethod`) and `_build_insert_columns(columns)` has been added as a `@staticmethod` to make the SQL-building logic directly testable. The `isinstance(dtype, np.dtype)` guard replaces the broader `hasattr(dtype, "type")` check, fixing a pre-existing crash with pandas `StringDtype` columns. The float-subtype check is broadened from `np.float64` to `np.floating` so `float32` and other numpy float subtypes map to `real` instead of falling through to `varchar`. Pandas nullable numeric types (`Float32Dtype`, `Float64Dtype`, `Int64Dtype`, etc.) are now detected via `pd.api.types.is_float_dtype` / `is_integer_dtype` rather than silently producing `varchar`. `str.len().max(skipna=True) or 1` replaces `max(str.len())` to handle empty DataFrames without raising `ValueError`.

### Added

- `quote_ident(name, dialect="postgres")` in `dataknobs_utils.sql_utils`: production-grade SQL identifier quoting returning double-quoted identifiers (`"name"` with internal `"` escaped as `""`). Supports `postgres`, `sqlite`, and `duckdb` dialects (all use the same SQL-standard rule). Applied internally to `table_head()`, `upload()`, and `_create_table()` in `PostgresDB`-derived classes. Now raises `ValueError` for unsupported dialects. Removed dead `psycopg2` delegation that silently fell through to the pure-Python rule on every call.
