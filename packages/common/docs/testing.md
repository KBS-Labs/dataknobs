# Testing Utilities

Test utilities for dataknobs packages including service availability checks, pytest markers, and configuration factories.

## Table of Contents

- [Service Availability Checks](#service-availability-checks)
- [Pytest Markers](#pytest-markers)
- [Configuration Factories](#configuration-factories)
- [File Helpers](#file-helpers)
- [Factory Parity Helpers](#factory-parity-helpers)
- [Sync/Async Twin Parity](#syncasync-twin-parity)
- [Error Text Disclosure Guard](#error-text-disclosure-guard)
- [Async Blocking Detection](#async-blocking-detection)
- [A Fixed Clock](#a-fixed-clock)
- [Declaring a Test Import Root](#declaring-a-test-import-root)
- [A Scripted HTTP Server](#a-scripted-http-server)
- [Shared Integration Fixtures: Postgres and Elasticsearch](#shared-integration-fixtures-postgres-and-elasticsearch)
- [Usage Examples](#usage-examples)

---

## Service Availability Checks

Functions to check if external services and packages are available.

### Ollama

```python
from dataknobs_common import (
    is_ollama_available,
    is_ollama_model_available,
    is_ollama_model_usable,
)
from dataknobs_common.testing import (
    list_ollama_models,
    ollama_env_params,
    wait_for_ollama,
)

# Check if Ollama service is running
if is_ollama_available():
    print("Ollama is available")

# Check if a specific model is available (installed / listed)
if is_ollama_model_available("nomic-embed-text"):
    print("Embedding model ready")

if is_ollama_model_available("llama3.1:8b"):
    print("LLM model ready")

# Stronger check: verify the model actually PRODUCES output. A model can be
# installed yet return empty content (a reasoning model exhausting its token
# budget, or a runtime/template mismatch after an Ollama upgrade), which passes
# is_ollama_model_available but then fails every live assertion. Gate live-model
# suites on generation, not mere presence:
if is_ollama_model_usable("llama3.1:8b"):
    print("Model produces usable output")
```

A common pattern for a live-model fixture is to canary each installed model and
fall back to the first that generates usable output — or fail with a clear
diagnosis when none do — so a broken Ollama runtime surfaces as one actionable
signal instead of a cascade of misleading `assert None == ...` failures. The
`requires_ollama_usable_model("<model>")` marker skips a test on the same
stronger condition.

#### Where these probes look

Every function above resolves its endpoint the same way — explicit `host` /
`port` argument, else `$OLLAMA_HOST` / `$OLLAMA_PORT`, else
`localhost:11434` — through `ollama_env_params()`, which returns that
resolution as a `{"host", "port"}` dict. A fixture that needs the endpoint
should wrap `ollama_env_params()` rather than re-reading the variables, so a
probe and the code it gates never disagree about which server they mean.

`OLLAMA_HOST` is Ollama's own variable, and all three of its forms are
accepted:

| Value | Resolves to |
|---|---|
| `http://ollama.internal:11434` | `ollama.internal`, port `11434` |
| `ollama.internal:11434` | `ollama.internal`, port `11434` |
| `ollama.internal` | `ollama.internal`, default port |

`OLLAMA_PORT` is the more specific statement and overrides a port carried in
`OLLAMA_HOST`. There is no Docker-aware host default here as there is for
Postgres and Elasticsearch, because Ollama runs on the host rather than as a
dev-stack service — inside a container, `OLLAMA_HOST` is how you point at it.

#### Which models satisfy a request

`is_ollama_model_available` matches against the names `/api/tags` reports. An
untagged request accepts any tag of that model, and nothing else:

| Requested | Installed | Match |
|---|---|---|
| `gemma3` | `gemma3:1b` | ✅ same model, explicit tag |
| `gemma3` | `gemma3-uncensored:latest` | ❌ different model |
| `gemma3:1b` | `gemma3:27b` | ❌ a named tag must match |

`list_ollama_models()` returns those names directly when a fixture needs to
choose among what is installed, and `wait_for_ollama()` blocks until the
service answers, raising `ConnectionError` naming the endpoint it tried.

### Packages

```python
from dataknobs_common import (
    is_faiss_available,
    is_chromadb_available,
    is_package_available,
)

# Check vector store packages
if is_faiss_available():
    print("FAISS is installed")

if is_chromadb_available():
    print("ChromaDB is installed")

# Check any package
if is_package_available("torch"):
    print("PyTorch is installed")
```

### Services

```python
from dataknobs_common import is_redis_available

# Check Redis connection
if is_redis_available(host="localhost", port=6379):
    print("Redis is available")
```

### LocalStack

`get_localstack_endpoint()` resolves the LocalStack edge endpoint as
a fully-qualified URL — suitable for `endpoint_url=` in `boto3` /
`aioboto3` clients — and shares the resolution chain with
`is_localstack_available()` so the probe and the URL form cannot
drift.

```python
from dataknobs_common.testing import (
    get_localstack_endpoint,
    is_localstack_available,
    requires_localstack,
)

# URL form for SDK clients
endpoint = get_localstack_endpoint()  # "http://localhost:4566"

# Skip a test when LocalStack is not running
@requires_localstack
async def test_against_localstack():
    import aioboto3
    session = aioboto3.Session(region_name="us-east-1")
    async with session.client("sqs", endpoint_url=endpoint) as sqs:
        ...
```

Resolution order — highest priority first:

1. Explicit `host` / `port` arguments (each independent).
2. `LOCALSTACK_ENDPOINT` (full URL; scheme optional).
3. `AWS_ENDPOINT_URL` (full URL; same scheme handling).
4. `LOCALSTACK_HOST` + `LOCALSTACK_PORT` env vars.
5. Default: `http://localhost:4566`, or `http://localstack:4566`
   when running inside a Docker container (detected via
   `/.dockerenv` or `DOCKER_CONTAINER`).

#### Service-aware skipping

`requires_localstack` (and bare `is_localstack_available()`) only probe
**edge-port reachability**. A LocalStack started with a restricted
`SERVICES` list (e.g. `s3` without `sqs`) is reachable on the edge port but
rejects calls to the disabled service — so a service-specific suite gated
only by `requires_localstack` would **fail every case** instead of skipping.

Use `requires_localstack_service("<service>")` (or
`is_localstack_available(service="<service>")`) to additionally require that
a specific service is enabled. It queries `/_localstack/health` and skips
unless the service reports `running`/`available`, so a partially-configured
container skips the suite rather than failing it:

```python
from dataknobs_common.testing import requires_localstack_service

# Skips when LocalStack is unreachable OR its SQS service is disabled
pytestmark = requires_localstack_service("sqs")
```

The dev container enables both (`SERVICES=s3,sqs`); recreate a stale
container with `bin/dk down && bin/dk up` if a service reports `disabled`.

#### S3 Bucket Provisioning Fixture

For LocalStack S3 tests, the `make_localstack_s3_bucket` pytest11
fixture idempotently ensures a named bucket exists before the test
runs and yields a config dict shaped for the dataknobs S3 backends.
Auto-discovered from `dataknobs-common` — no `conftest.py` import
required.

```python
import pytest
from dataknobs_common.testing import requires_localstack
from dataknobs_data import AsyncDatabaseFactory


@pytest.fixture
def s3_test_bucket(make_localstack_s3_bucket):
    """Ensure ``my-test-bucket`` exists on LocalStack for this test."""
    yield from make_localstack_s3_bucket("my-test-bucket")


@requires_localstack
@pytest.mark.asyncio
async def test_s3_roundtrip(s3_test_bucket):
    # The whole config: bucket, endpoint, region and LocalStack's credentials.
    # Without the credentials boto3 falls back to the machine's own AWS setup.
    db = AsyncDatabaseFactory().create(backend="s3", **s3_test_bucket)
    await db.connect()
    try:
        ...  # Use the database
    finally:
        await db.clear()  # Wipe object contents; bucket persists
```

The fixture does **not** delete the bucket on teardown — LocalStack
persists it across the session and tests are expected to wipe their
own object contents (typically via `db.clear()`). The factory pattern
keeps the bucket name caller-controlled and works for both sync and
async test bodies (the `asyncio.run` wrapping happens in the fixture
setup phase, outside any per-test event loop).

The factory is session-scoped and ensures each bucket **once per session**
(per xdist worker). A later test asking for the same bucket makes no request,
which saves a new event loop, an `aioboto3` session and a `HEAD` on every S3
test. A bucket whose ensure raised is not remembered, so the next ask tries
again. Keep tests apart with a per-test key prefix inside a shared bucket. A
test that deletes its bucket should use a name no other test asks for, since
the session will not recreate a bucket it has already ensured.

For a one-off, non-fixture flow, call the underlying async helper
directly:

```python
from dataknobs_common.testing import ensure_localstack_s3_bucket

await ensure_localstack_s3_bucket("my-bucket")  # idempotent
```

The helper lazy-imports `aioboto3`; install the `sqs` extra to pull
it in.

---

## Pytest Markers

Pre-configured pytest markers to skip tests when dependencies are unavailable.

### Basic Markers

```python
import pytest
from dataknobs_common import (
    requires_ollama,
    requires_faiss,
    requires_chromadb,
    requires_redis,
)

@requires_ollama
def test_with_ollama():
    """Skipped if Ollama is not available."""
    # Your test code
    pass

@requires_faiss
def test_with_faiss():
    """Skipped if FAISS is not installed."""
    pass

@requires_chromadb
def test_with_chromadb():
    """Skipped if ChromaDB is not installed."""
    pass

@requires_redis
def test_with_redis():
    """Skipped if Redis is not available."""
    pass
```

### Dynamic Markers

```python
from dataknobs_common import requires_package, requires_ollama_model

@requires_package("torch")
def test_with_pytorch():
    """Skipped if PyTorch is not installed."""
    import torch
    # Test code
    pass

@requires_ollama_model("llama3.1:8b")
def test_with_llama():
    """Skipped if specific model is not available."""
    # Test code
    pass
```

### Manual Skipif

You can also use the availability functions directly:

```python
import pytest
from dataknobs_common import is_ollama_available

@pytest.mark.skipif(
    not is_ollama_available(),
    reason="Ollama not available"
)
def test_ollama_integration():
    # Your test
    pass
```

---

## Configuration Factories

Pre-built configuration dictionaries for testing.

### Bot Configuration

```python
from dataknobs_common import get_test_bot_config

# Basic test config with echo LLM
config = get_test_bot_config()
# Returns:
# {
#     "llm": {"provider": "echo", "model": "test", "temperature": 0.7},
#     "conversation_storage": {"backend": "memory"}
# }

# With real LLM (for integration tests)
config = get_test_bot_config(use_echo_llm=False)

# With memory
config = get_test_bot_config(include_memory=True)

# With system prompt
config = get_test_bot_config(
    system_prompt="You are a test assistant."
)

# Full customization
config = get_test_bot_config(
    use_echo_llm=True,
    use_in_memory_storage=True,
    include_memory=True,
    system_prompt="Custom prompt"
)
```

### RAG Configuration

```python
from dataknobs_common import get_test_rag_config

# Basic RAG config
rag_config = get_test_rag_config()

# With FAISS backend (for persistence)
rag_config = get_test_rag_config(use_in_memory_store=False)

# Custom embedding
rag_config = get_test_rag_config(
    embedding_provider="openai",
    embedding_model="text-embedding-3-small"
)
```

---

## File Helpers

Create test files for ingestion testing.

### Markdown Files

```python
from dataknobs_common import create_test_markdown_files

def test_document_ingestion(tmp_path):
    # Create test markdown files
    files = create_test_markdown_files(tmp_path)

    # files contains paths to two markdown documents
    assert len(files) == 2

    # Use for testing
    for file_path in files:
        # Process documents
        pass
```

### JSON Files

```python
from dataknobs_common import create_test_json_files

def test_json_processing(tmp_path):
    # Create test JSON files
    files = create_test_json_files(tmp_path)

    # files contains paths to two JSON documents
    assert len(files) == 2
```

---

## Factory Parity Helpers

AST-based drift guards that pin the parity between a registry's factory
function and its target class's constructor. Use them in a per-registry
parity test to catch the original failure mode that motivated the
helpers: a factory that enumerates a fixed allowlist of kwargs and
silently drops the next ctor knob added to the target class.

The five AST-based helpers (all below except
`assert_structured_config_roundtrip`) are import-only — they read source
via `inspect` and parse it with `ast`, so backends and consumers with
optional runtime dependencies (asyncpg, aioboto3, provider SDKs, ...) can
be parity-tested without those dependencies installed.
`assert_structured_config_roundtrip` is a runtime property assertion that
takes a config instance.

The first four guards (and the `assert_structured_config_consumer` bundle)
pin the **ctor-surface** direction — every config field has a matching
constructor parameter. `assert_config_attribute_access_matches_dataclass`
pins the orthogonal **body-access** direction — every attribute the
consumer *reads* off its typed config actually exists on the config type.

### `assert_dataclass_config_matches_ctor`

Use when the ctor consumes a typed `@dataclass` config. Asserts every
dataclass field is a ctor `__init__` parameter, and every ctor
parameter (minus `self`/`config`/`*args`/`**kwargs`) is a dataclass
field.

```python
from dataknobs_common.testing import assert_dataclass_config_matches_ctor
from dataknobs_common.events import RedisEventBusConfig
from dataknobs_common.events.redis import RedisEventBus

def test_redis_dataclass_matches_ctor() -> None:
    assert_dataclass_config_matches_ctor(RedisEventBusConfig, RedisEventBus)
```

Pass `ignore_params={...}` for ctor params that are intentionally not
config fields (internal-only kwargs).

### `assert_factory_kwargs_match_ctor`

Use when a registry entry is a free-function factory that names its
kwargs. AST-walks the factory body for `Target(...)` or
`Target.from_config(...)` call sites and asserts:

1. Every kwarg the factory passes is a valid parameter of `Target.__init__`
2. Every `Target.__init__` parameter is forwarded by the factory (or
   explicitly ignored)

The check is symmetric — it catches both directions of drift (factory
passing an unknown kwarg, factory missing a known kwarg). When the
factory delegates to `from_config`, the "missing kwargs" check is
satisfied automatically (the dataclass is the kwarg-coverage source of
truth) — pair it with `assert_dataclass_config_matches_ctor`.

```python
from dataknobs_common.testing import assert_factory_kwargs_match_ctor
from dataknobs_common.events.registry import _create_redis_bus
from dataknobs_common.events.redis import RedisEventBus

def test_redis_factory_kwargs_match_ctor() -> None:
    assert_factory_kwargs_match_ctor(_create_redis_bus, RedisEventBus)
```

Pass `ignore_kwargs={...}` for required positionals the consumer is
expected to supply, or knobs without a sensible config-dict default.

### `assert_ctor_reads_documented_keys`

Use when the ctor takes a config dict and reads keys via
`config.get("X")`, `config["X"]`, or `config.pop("X")` inside its body
(vector stores, postgres lock, data backends post-merge-into-base-init).
Asserts every documented key is read somewhere in the ctor body.

```python
from dataknobs_common.testing import assert_ctor_reads_documented_keys
from dataknobs_data.vector.stores.pgvector import PgVectorStore

def test_pgvector_reads_documented_keys() -> None:
    assert_ctor_reads_documented_keys(
        PgVectorStore,
        documented_keys={"connection_string", "table", "dimensions"},
    )
```

Pass `config_param="..."` to name the dict parameter when it isn't the
default `"config"`.

### `assert_structured_config_consumer`

Use for a class that mixes in `StructuredConfigConsumer`. Bundles the
structural checks into one call:

1. The class declares a `CONFIG_CLS` ClassVar.
2. `CONFIG_CLS` is a `StructuredConfig` subclass.
3. The dataclass field set matches the consumer ctor surface (via
   `assert_dataclass_config_matches_ctor`, ignoring the implicit `self` /
   `config` / `**kwargs`).
4. **MRO ordering** — when the consumer relies on the mixin's `__init__`
   (does not define its own), the resolved `__init__` must be
   `StructuredConfigConsumer.__init__`, proving the mixin precedes any
   other base with a competing `__init__`. A consumer that overrides
   `__init__` (the back-compat positional shortcut) is exempt.
5. **Entry-point symmetry** — an overridden `from_config_async` must
   route through `_coerce_config` (the same guard `from_config` uses); an
   overridden `from_config` must route through `_coerce_config` when sync,
   or delegate to `from_config_async` when async (the blessed
   async-canonical delegator, so `_coerce_config` and the `_ainit`
   lifecycle both run rather than returning a half-built instance).
6. (Optional) when `expected_factory` is passed, the registry factory
   delegates to `from_config` (via `assert_factory_kwargs_match_ctor`).
7. **Collaborator-hook safety** — an overridden `_ainit` /
   `_adopt_components` that names collaborator parameters must declare
   them keyword-only with defaults, so the framework's signature-aware
   delivery is safe and the zero-collaborator construction path cannot
   crash on a required positional.

```python
from dataknobs_common.testing import assert_structured_config_consumer
from dataknobs_common.events.redis import RedisEventBus
from dataknobs_common.events.registry import _create_redis_bus

def test_redis_is_structured_config_consumer() -> None:
    assert_structured_config_consumer(
        RedisEventBus, expected_factory=_create_redis_bus
    )
```

Pass `ignore_params={...}` for back-compat positional shortcuts that
intentionally live outside the dataclass surface.

### `assert_structured_config_roundtrip`

Use to pin the serialization round-trip of a `StructuredConfig`
instance: asserts `type(cfg).from_dict(cfg.to_dict()) == cfg`. Holds for
flat configs and for nested configs alike — `from_dict` recurses into
fields typed as a `StructuredConfig` subclass (or a `list`/`tuple`/`set`/
`frozenset`/`dict` of one), so `to_dict`/`from_dict` are symmetric for
every statically-typed nesting shape with no `_normalize_dict` override
required.

```python
from dataknobs_common.testing import assert_structured_config_roundtrip
from dataknobs_common.events import RedisEventBusConfig

def test_redis_config_roundtrips() -> None:
    assert_structured_config_roundtrip(
        RedisEventBusConfig(host="h", port=6379)
    )
```

### `assert_config_attribute_access_matches_dataclass`

The body-access counterpart to `assert_dataclass_config_matches_ctor`.
Where the ctor-surface guard proves every config *field* has a matching
constructor parameter, this proves every attribute the consumer *reads*
off its typed config actually lives on the config type. The drift it
catches: a consumer reads `self.config.foo` where `foo` is neither a
dataclass field nor any attribute/method of the config type — an
`AttributeError` waiting for the first time that (often provider-specific,
un-CI'd) code path runs.

It AST-walks every class in the consumer's `__mro__` (so inherited
base-class reads are covered, not just the leaf body) for
`self.<config_attr>.<name>` accesses, and asserts each `<name>` is a field
of the config *or* any attribute/method resolvable on it (`dir(config_cls)`
— so config helper methods like `clone`, `generation_params`, `to_dict`
are valid reads and don't false-positive). It does not instantiate the
consumer, so provider classes with optional SDK dependencies are audited
without those installed.

```python
from dataknobs_common.testing import (
    assert_config_attribute_access_matches_dataclass,
)
from dataknobs_llm.llm.base import LLMConfig
from dataknobs_llm.llm.providers import OllamaProvider

def test_ollama_reads_match_llm_config() -> None:
    assert_config_attribute_access_matches_dataclass(
        OllamaProvider, LLMConfig
    )
```

The walk is scoped to `self.<config_attr>.<name>` deliberately: bare
`config.<name>` reads from method parameters are *not* walked, because
they routinely operate on other types (a dataknobs `Config`, a plain dict)
and would produce unavoidable false positives. Pass `config_attr="..."`
when the typed config lives on a differently-named attribute, and
`ignore_attrs=frozenset({...})` for documented intentional off-config
reads.

### When to Use Which

| Factory pattern | Helper |
|---|---|
| Ctor consumes a typed `@dataclass` config | `assert_dataclass_config_matches_ctor` |
| Factory names kwargs in its body — `cls(k=cfg.get("k"))` or `cls.from_config(cfg)` | `assert_factory_kwargs_match_ctor` |
| Ctor reads `config.get("X")` / `config["X"]` directly | `assert_ctor_reads_documented_keys` |
| Class mixes in `StructuredConfigConsumer` | `assert_structured_config_consumer` |
| Consumer reads `self.config.<attr>` in its body | `assert_config_attribute_access_matches_dataclass` |
| Round-trip a `StructuredConfig` instance — `from_dict(to_dict())` | `assert_structured_config_roundtrip` |

When a registry uses the dataclass + `from_config` pattern, pair the
first two — together they pin both the dataclass↔ctor parity and the
factory↔ctor parity, so drift in either direction fails the test. For a
`StructuredConfigConsumer` adopter, `assert_structured_config_consumer`
bundles them into a single call.

---

## Sync/Async Twin Parity

A twinned API is two callables a caller is invited to treat as one. That
invitation is honest only while the pair actually agrees. A keyword added to the
asynchronous half and forgotten on the synchronous one fails nothing at the
time — it surfaces later as flavour-agnostic code that is wrong against
whichever half its author did not reach for.

This is a different axis from the [factory parity
helpers](#factory-parity-helpers) above. Those compare a config surface to a
constructor; these compare one flavour to its twin.

### `assert_twins_agree`

```python
from dataknobs_common.testing import assert_twins_agree

assert_twins_agree(
    ancestors,
    async_ancestors,
    async_only={"max_concurrency"},
    flavour_typed={"hierarchy"},
    compare_return=True,
)
```

Asserts the two halves expose one surface: same parameter names, defaults and
kinds, with each difference declared.

| Keyword | Declares |
|---|---|
| `async_only` | Parameter names the asynchronous half may have and the synchronous half may not |
| `flavour_typed` | Parameter names whose *annotation* differs because the parameter is itself flavoured — `Hierarchy[K]` against `AsyncHierarchy[K]` |
| `unflavoured` | That this member is synchronous on **both** halves, deliberately |
| `compare_return` | Whether return annotations must match. `False` by default, because a streaming twin returns `Iterator[str]` against `AsyncIterator[str]` and comparing them asserts the flavour rather than the contract |
| `label` | Prepended to failure messages, for a caller checking many pairs |

**The parameter declarations are compared by equality, not as a subset.** The
other guards on this page take a suppression list and need their own check that
every entry still matches something, because a suppression whose site moved is a
hole that reads as a clean scan. These need no such check: an entry naming a
parameter since adopted, renamed or removed fails the assertion directly. Name
the difference and a *second* one fails rather than quietly joining the first —
which a tolerance of "at most one" would not do.

**Not every member of a twinned type is flavoured.** A name property, a
predicate, an ordering hook over data that has already arrived — these reach for
nothing, so making the asynchronous half a coroutine would cost every caller an
`await` for no I/O. Such a pair fails the flavour assertion, and before
`unflavoured` existed the only way to keep the check green was to leave the
member out of the list entirely — unguarded, which is where drift lives. Declare
it instead: `unflavoured` relaxes the flavour assertion and *nothing else*, so
parameter names, defaults, kinds and annotations are still compared. It is
compared against what is observed like the other declarations, so a member that
later becomes genuinely asynchronous fails here rather than going quiet.

**An async generator counts as the asynchronous half.**
`inspect.iscoroutinefunction` is the obvious flavour check and the wrong one: an
`async def` containing a `yield` is an async *generator*, for which it answers
False. A streaming twin would then read as synchronous and fail on precisely the
pair whose halves differ most.

### `assert_twin_types_agree`

```python
from dataknobs_common.testing import assert_twin_types_agree

assert_twin_types_agree(
    Hierarchy,
    AsyncHierarchy,
    ("roots", "parents", "children", "contains"),
    compare_return=True,
)
```

The same check across the named members of two twinned types — the shape a
protocol pair or a backend pair takes. Failures name the member.

**Members are listed, not discovered.** A member added to one flavour and not
the other is caught by the test that lists it; a comparison that walked whatever
both types already had would go quiet on exactly that case.

**A surface that mixes the two kinds takes one call.** `unflavoured_members`
names the members that are synchronous on both halves, and the rest are checked
as flavoured pairs:

```python
assert_twin_types_agree(
    DeclaredSignal,
    AsyncDeclaredSignal,
    ("candidates", "candidates_many", "_hits", "_located", "_fold", "_order"),
    unflavoured_members={"_fold", "_order"},
    compare_return=True,
)
```

Unlike `async_only` and `flavour_typed`, which name *parameters*, this names
*members* — so equality against an observed difference is not available to it,
and an entry outside `members` would declare an exception for a comparison
nobody is making. It carries an explicit subset check instead, and an entry that
names an unchecked member fails.

---

## Error Text Disclosure Guard

An error message built from a caught exception is only as bounded as the
exception is. When the `except` clause names a specific type the text is
predictable — `ImportError` yields module names, a `TypeError` from a call
yields a signature mismatch. When it catches `Exception`, the text comes from
whatever ran inside the `try`, and if that includes consumer code — a
constructor, a module import, a callback — the message can carry anything the
consumer's own dependencies put in *theirs*. Database and cache clients
routinely put the connection URL, credentials included, in theirs.

That matters because some of these types are rendered at an HTTP boundary:
`dataknobs_bots.api` maps `dataknobs_common.exceptions` types to statuses and
decides per type whether the message reaches the caller. A message assembled
from an arbitrary third-party exception is a disclosure channel that no single
raise site looks like it is opening.

The fix at each site is to name what failed — an identifier the project already
had, plus `type(exc).__name__` — and let `raise ... from exc` carry the original
to the logs.

### `assert_no_broad_except_in_error_text`

```python
from pathlib import Path

from dataknobs_common.testing import (
    assert_no_broad_except_in_error_text,
    error_names_in,
)

_SRC = Path(__file__).resolve().parents[1] / "src"


def test_no_broad_except_feeds_a_rendered_error_message():
    assert_no_broad_except_in_error_text(_SRC, error_names=error_names_in("my_package"))
```

Scans `*.py` under each root and fails if a broad `except ... as exc` reaches a
`raise` of one of `error_names` that reads `exc`.

**It flags any read it cannot prove is a class name.** `type(exc).__name__`,
`exc.__class__.__name__`, and `isinstance(exc, X)` are safe; everything else is
a finding. That includes the forms that are not an f-string —

```python
raise ConfigurationError(str(exc))                     # flagged
raise ConfigurationError("failed: %s" % exc)           # flagged
raise ConfigurationError("failed: " + str(exc))        # flagged
raise ConfigurationError(f"failed: {exc.args[0]}")     # flagged
raise ConfigurationError(_describe(exc))               # flagged: opaque helper
```

— and an intermediate variable, because putting the text in a local first
discloses exactly as much:

```python
msg = f"failed: {exc}"
raise ConfigurationError(msg)                          # flagged
```

Keyword arguments are scanned as well as positional, since `context=` is
returned to the caller for several of these types. `raise ... from exc` is
never flagged: that is where the original is supposed to go.

Failing closed is deliberate. A guard that recognises an enumerated list of
dangerous shapes reports green over the shape nobody listed — worse than no
guard, because it also reports green over the listed shapes written slightly
differently. The cost is the occasional false positive, which `ignore=`
covers.

`error_names_in(package)` names the errors a package's raise sites use. It
imports every module under the package and collects each name bound to an
exception class that is a `DataknobsError`, or is defined in the package or in
any dataknobs package, so a new error class is guarded the day it is added.
`also=["acme_core"]` adds another package's plain exceptions. It also reads the
files, for an error imported or defined inside a function, nested in a class, or
raised as `module.SomeError`.

Matching is on the bare name at the raise site, and an alias is included under
the name the module gives it. Two names are not seen: one assigned inside a
function (`err = SomeError`), and one reached through an object another package
defines (`self.Inner` inherited from it). Union those on.

A module that cannot be imported fails the call, because the errors it defines
would go unguarded under a green scan. Install what it needs, or exempt it with
`skip_modules=["my_package.module"]`, which also skips what is under it; an
entry that matches nothing fails. `__main__` modules, and files whose name is
not an identifier, are read without being imported.

Two shapes of raise are not scanned, and a site written either way needs a test
of its own: an exception kept in a variable and quoted by a raise after the
handler (the last error of a retry loop), and one whose error a helper builds
(`raise self._error(exc)`).

`GUARDED_ERROR_NAMES` is the shared part on its own: the names in
`dataknobs_common.exceptions`. `error_names_in` always includes it.

`ignore={"pkg/module.py:120"}` exempts a site reviewed and judged bounded —
pair each entry with a comment saying why. Matching is on a path-component
boundary, so a bare `"module.py:120"` exempts that line in *every* file of that
name under the roots while `"pkg/module.py:120"` exempts one; give as much path
as you mean. **An entry that matches nothing fails the guard**, because a
suppression whose site moved is a hole that otherwise reads as a clean scan.

`unbounded_types=` names what counts as an unbounded catch, defaulting to
`Exception`, `BaseException` and `ImportError`. The first two are unbounded
because they are *broad*; `ImportError` is unbounded despite being narrow,
because of what its text says — `cannot import name 'X' from 'pkg'
(/abs/path/site-packages/pkg/__init__.py)`, an absolute filesystem path. That
reason is a property of the exception type rather than of the package catching
it, which is why it is a default and not an opt-in.

Passing `unbounded_types=` **replaces** the default rather than extending it,
so union the default in when adding a type.

The failure lists every site, so one run reports the whole surface.

It is a source scan rather than a runtime check because the defect is a shape
in the code, and the runtime path reaching any given site may need a real
failing dependency to trigger.

A raise wrapped in a marking call — `raise _written_by_dataknobs(X(...))` — is
read as `raise X(...)`, so marking a raise does not hide it from this guard.

### `assert_no_cause_read`

```python
from pathlib import Path

from dataknobs_common.testing import assert_no_cause_read

_SRC = Path(__file__).resolve().parents[1] / "src"


def test_nothing_reads_a_cause_but_the_reviewed_readers():
    assert_no_cause_read(
        _SRC,
        allowed={
            # Appends the cause to a server-side log line; never returned.
            "myapp/api/errors.py::log_error",
        },
    )
```

A `PluginRegistry` keeps a factory's error on `__cause__` because its text can
carry the connection URL the factory was handed. A helper that reads it back —
`raise exc.__cause__`, `f"... {exc.__cause__}"` — undoes that, whatever type it
checks first. This guard fails on **every** load of `__cause__` under the
roots, not only inside an `except` handler, since a helper taking the
exception as a parameter reads it the same way. `type(exc.__cause__)` as the
whole of a `type()` call is not flagged: naming the cause's type is how a
bounded message is written.

The other routes to the same error are flagged alike: `__context__`, which
holds the factory's error too because a registry raises inside the handler
that caught it; either attribute named as a string, as in
`getattr(exc, "__cause__")`; and the `traceback` formatters
(`traceback.format_exception` and its siblings, by module or imported by name),
which render the whole chain as text. A logger's `exc_info` is not flagged.

`allowed` entries are `"<path-suffix>::<qualname>"` for one function
(`Class.method` for a method, `<module>` for module level) or
`"<path-suffix>"` for a whole file, matched on a path-component boundary.
**An entry that matches nothing fails the guard**, for the reason `ignore=`
does above. To decide whether a cause may be shown, call
`dataknobs_common.registry.surfaced_cause`, or build through
`create_surfacing` — see
[Wrapping a registry in a helper](https://kbs-labs.github.io/dataknobs/packages/common/plugin-registry/#wrapping-a-registry-in-a-helper).

---

## Async Blocking Detection

An `async def` method promises to keep the event loop free while it awaits.
A synchronous, blocking transport invoked from inside it — a sync `boto3`
client, `open()`, `time.sleep`, a blocking socket read — breaks that
promise: the loop stalls for the duration of the call and every other task
on it is starved. The defect is *non-functional* (the method still returns
the right value), so ordinary outcome assertions never catch it.

`assert_no_blocking()` turns that invisible defect into a deterministic,
reproduce-first test failure. It activates a runtime detector
([`blockbuster`](https://pypi.org/project/blockbuster/)) that patches the
common blocking syscalls to raise when they run on a live event loop. Wrap
the awaited operation under test:

```python
from dataknobs_common.testing import assert_no_blocking

async def test_put_does_not_block(backend):
    with assert_no_blocking():
        await backend.put_file("kb", "doc.md", b"...")
```

The block **fails** against a backend that blocks the loop and **passes**
once it uses an async transport (`aioboto3`, `asyncpg`, `aiohttp`) or
offloads the blocking call via `asyncio.to_thread`. Scope the block tightly
around the `await` under test — not synchronous setup (building a temp
directory, constructing fixtures) which may legitimately block.

`assert_no_blocking()` is the *runtime* proof; ruff's `ASYNC` lint family
(`flake8-async`, enabled repo-wide) is the *static* counterpart — it flags
blocking `open()` / `os` / `time.sleep` / sync-HTTP calls inside an
`async def` at lint time. The authoring contract both enforce lives in
`.claude/rules/async-transport.md`.

Detection only fires while an event loop is running, so `assert_no_blocking`
is meaningful inside an `async` test (or any frame with a running loop); in
a synchronous frame it is a no-op.

`blockbuster` is a **dev/test-only** dependency — never imported by shipped
runtime code. The imports are lazy, so importing `dataknobs_common.testing`
never requires it. Consumers guarding their own async backends add
`blockbuster` to their dev dependencies and get the construct for free.

| Helper | Role |
|---|---|
| `assert_no_blocking()` | Context manager; raises the detector's `BlockingError` if a blocking syscall runs on the loop in the block. Raises `RuntimeError` if `blockbuster` is not installed (fails loud, never silently passes). |
| `no_blocking` (fixture) | Wraps the whole test in `assert_no_blocking()`. Auto-discovered via the `dataknobs_common_blocking` pytest11 plugin; skips when `blockbuster` is absent. Prefer the context manager for precise scoping. |
| `requires_blockbuster` | Ready-made `pytest.mark.skipif` marker — decorate a test that calls `assert_no_blocking()` so it skips cleanly when `blockbuster` is absent. Prefer this over hand-rolling the skipif. |
| `is_blockbuster_available()` | `bool` — underlies `requires_blockbuster`; call directly only for a custom skip condition. |
| `blocking_error_type()` | Returns `blockbuster`'s `BlockingError` type (lazily), so a self-test can `pytest.raises(blocking_error_type())` without importing `blockbuster` directly. |

```python
from dataknobs_common.testing import assert_no_blocking, requires_blockbuster

@requires_blockbuster
async def test_put_does_not_block(backend):
    with assert_no_blocking():
        await backend.put_file("kb", "doc.md", b"...")
```

---

## A Fixed Clock

`FixedClock` returns the instant it holds, so a test can assert a timestamp's
value rather than only that one exists. Set it for a block with `use_clock`
from `dataknobs_common.clock`, which every aware `datetime` timestamp the
library writes reads, or pass it where a constructor takes a clock:

```python
from datetime import UTC, datetime, timedelta

from dataknobs_common.clock import now_iso, use_clock
from dataknobs_common.testing import FixedClock

clock = FixedClock(datetime(2026, 1, 1, tzinfo=UTC))
with use_clock(clock):
    assert now_iso() == "2026-01-01T00:00:00+00:00"
    clock.advance(timedelta(days=40))
    clock.set(datetime(2025, 12, 31, tzinfo=UTC))   # a step backwards, on purpose
```

A naive start or `set` is refused with `ValueError`. The
[clock guide](https://kbs-labs.github.io/dataknobs/packages/common/clock/) covers
where `use_clock` reaches and where it does not: epoch-float (`time.time()`)
and naive (`datetime.now()`) stamps are outside it, and so is a thread that
does not copy the context.

---

## Declaring a Test Import Root

A test suite that shares scaffolding between modules has to name that
scaffolding somehow. Under pytest's `prepend` import mode the question never
comes up: pytest inserts each collected file's directory onto `sys.path` as a
side effect of collecting it, so a bare `from _stubs import Fake` resolves
without anyone declaring anything. Under `importlib` pytest does not touch
`sys.path`, and the same import fails.

That makes the import mode load-bearing for code that never mentions it. Worse,
in a workspace it is *invocation*-dependent: a package's
`[tool.pytest.ini_options]` applies when pytest is invoked on that package
alone, and the root config applies when the invocation names anything else. If
the two declare different import modes, the same file imports cleanly or not
depending on how the command was typed.

`declare_import_root` states what was being relied on:

```python
# packages/<pkg>/tests/conftest.py
from dataknobs_common.testing import declare_import_root

declare_import_root(__file__)
```

pytest loads a `conftest.py` before collecting anything beside it, in every
invocation that reaches that directory, so the declaration holds for
single-package and whole-workspace runs alike. Pass a file (normally
`__file__`) and its directory is used; pass a directory and it is used as is.
The call is idempotent — re-declaring the same root, by any spelling that
resolves to it, does not grow `sys.path`.

A root that does not exist raises `ValueError`. `sys.path` accepts a
nonexistent entry without complaint, so a typo'd anchor would otherwise leave
every import it was meant to enable failing while the declaration itself reads
as correct.

**This does not make sibling *test* modules importable by design.** It makes a
directory an import root; importing a collected test module from another
collected test module still imports it twice, under two names, running its
module-level code twice — and producing two unrelated copies of every class it
defines. Put shared scaffolding in a module pytest does not collect (an
underscore-prefixed name) and import that:

```python
# packages/<pkg>/tests/_stubs.py   <- not collected
class FakeTransport: ...

# packages/<pkg>/tests/test_thing.py
from _stubs import FakeTransport
```

When the shared thing is a *path* rather than an object — a config block naming
a class by dotted path — derive it with
`dotted_path` (see the *Dotted paths* guide) rather than writing
the module name out, for the same reason.

---

## A Scripted HTTP Server

Code that talks HTTP is tested against `ScriptedHTTPServer`, a real local
server, rather than a patched client. The request goes through the real client
and transport, and the test asserts on what the server received. The server
runs on a thread of its own, so it serves synchronous clients (`requests`,
`urllib`) and asynchronous ones (`aiohttp`, `httpx`) alike.

The `scripted_http_server` fixture is a pytest11 plugin, available to any
package that depends on `dataknobs-common`:

```python
def test_reads_orders(scripted_http_server):
    scripted_http_server.answer("GET", "/orders", json=[{"id": 1}])

    assert fetch_orders(scripted_http_server.url) == [{"id": 1}]
    assert scripted_http_server.last.headers["Accept"] == "application/json"
```

Outside pytest, or for a server of your own, use it as a context manager. The
server itself does not need pytest installed; only the fixture does:

```python
from dataknobs_common.testing import ScriptedHTTPServer

with ScriptedHTTPServer() as server:
    server.answer("*", "*", status=503)
    ...
```

### Scripting answers

`answer(method, path, ...)` takes the answer as keywords (`status`, `json` or
`body`, `headers`, `reason`, `delay`, `chunks`) or as a `ScriptedResponse`
built beforehand.

- **Matching.** A path is matched without its query string unless the path
  scripted carries one: `"/health?wait=yellow"` matches that query string
  exactly, as written. `"*"` as the method or the path matches any.
- **Standing answers and used-up answers.** An answer without `times=` is a
  standing answer, serving every request it matches; a new one for the same
  method and path replaces it. One with `times=` serves that many requests.
- **Which answer a request gets.** The most specific answer not yet used up,
  and only when there is none, the most specific standing answer. So an
  answer given `times=` wins over every standing answer, however specific, and
  "the next two requests fail" can be scripted over standing successes:

  ```python
  server.answer("GET", "/orders", json=[])
  server.answer("*", "*", status=503, times=2)  # then [] again
  ```

  Most specific first: the path with its query string (the method, then
  `"*"`), the method and path, `"*"` and the path, the method and `"*"`, then
  `"*"` and `"*"`. Answers not yet used up for the same method and path are
  used in the order given.

- **Unscripted requests** get a 404 whose JSON body says what was asked:
  `{"error": "no answer scripted for GET /missing"}`.
- **Requests whose body cannot be read** (a chunk size or `Content-Length`
  that is not a number, or a body cut short) get a 400 saying why, and are not
  recorded.
- **`reason`** sets the status line's phrase, as a proxy that writes its own
  does. **`delay`** waits that many seconds before answering. **`chunks`** sends
  the body piece by piece with `Transfer-Encoding: chunked`, for server-sent
  events or newline-delimited JSON. The server sets `Content-Length` or
  `Transfer-Encoding` itself, so `headers` may not name them.
- **Stopping** closes the connections clients still hold open, abandons any
  answer still waiting out its `delay`, and joins the threads that served
  them, so nothing the server started outlives it.

### What it received

`requests` is every request in order, `last` the latest, and
`requests_to(path, method=None)` those for one path (`"*"` for any). Each is a
`RecordedRequest` with `method`, `path`, `query` (every value of each
parameter), `headers`, `body` (with any chunked encoding removed) and `.json()`.

### Mocks are refused in tests

`unittest.mock` is banned by ruff's `TID251` (the `banned-api` table in the
root `pyproject.toml`), with no per-file exception. A dependency that cannot
run where the suite runs takes a per-line `# noqa: TID251` beside a comment
saying why — the one in the tree substitutes Windows' `msvcrt` in a
Windows-only test.

---

## Shared Integration Fixtures: Postgres and Elasticsearch

`dataknobs-common` ships pytest11 plugins that expose Postgres and
Elasticsearch infrastructure fixtures to every package depending on it.
Plugin discovery is automatic — no `conftest.py` imports needed. Consumers
wrap a factory fixture with their own per-prefix fixture so each package
controls its table/index naming.

### Available Fixtures

| Fixture | Scope | Provided by |
|---|---|---|
| `postgres_connection_params` | session | `dataknobs_common.testing.postgres_fixtures` |
| `ensure_postgres_ready` | session | `dataknobs_common.testing.postgres_fixtures` |
| `make_postgres_test_db` | function | `dataknobs_common.testing.postgres_fixtures` |
| `elasticsearch_connection_params` | session | `dataknobs_common.testing.elasticsearch_fixtures` |
| `ensure_elasticsearch_ready` | session | `dataknobs_common.testing.elasticsearch_fixtures` |
| `make_elasticsearch_test_index` | function | `dataknobs_common.testing.elasticsearch_fixtures` |
| `make_elasticsearch_corpus` | function (corpora live for the session) | `dataknobs_common.testing.elasticsearch_fixtures` |

The non-fixture helpers `wait_for_postgres()` and `wait_for_elasticsearch()`
are also importable from `dataknobs_common.testing`, along with
`postgres_env_params()` and `postgres_dsn()` (see below),
`sweep_stale_test_indices()` (see [Session-Start Index Sweep](#session-start-index-sweep))
and the availability probes / skip markers `is_postgres_available()` /
`requires_postgres`, `is_elasticsearch_available()` / `requires_elasticsearch`.

#### Two marker families: reachable, and *really* usable

`requires_postgres` and `requires_elasticsearch` test whether the service
answered its probe. That is the right gate for a suite that only needs the
server up, and the wrong one for a behavioural suite, which also needs the run
to have opted in and the driver to be installed.

> **Answering a probe is not the same as being reachable, for Elasticsearch.**
> `is_elasticsearch_available()` asks two questions: does the port accept a
> connection, *and* is the cluster in a state to host a new index. The second
> is not a refinement — it is the one that fails in practice. A cluster whose
> disk is over the high watermark accepts connections, answers `/` in
> milliseconds, and reports `green` cluster status right up until the moment
> the suite asks for its first index, which the disk-threshold decider then
> refuses to place; the client sits there until it times out. Before that
> first request there is exactly one place the standing refusal is visible,
> and it is the `disk` indicator of the
> [health report](https://www.elastic.co/guide/en/elasticsearch/reference/current/health-api.html).
>
> So the probe reads `GET /_health_report` (Elasticsearch 8.7+) and requires
> `master_is_stable`, `disk` and `shards_capacity` to be green, with
> `shards_availability` allowed green *or* yellow — a one-node cluster hosting
> any replicated index sits at yellow permanently, and refusing that would
> skip every ordinary dev run. A cluster predating the health API answers 404
> and falls back to the `yellow`-or-`green` cluster status that
> `wait_for_elasticsearch()` has always used.
>
> A **red** reading is waited out before it counts. Every cluster reports red
> `shards_availability` — one unassigned primary — for the moment between
> accepting a new index and placing it, and that reading is identical to a
> cluster that cannot place it at all. So while other sessions create indices
> (suites running side by side, another checkout's run), one sample would skip
> a whole suite against a healthy cluster. On red, the probe asks
> `GET /_cluster/health?wait_for_status=yellow&timeout=5s`: a passing red
> answers in milliseconds, and only a red that lasts the five seconds — the
> cluster's 408 with `timed_out: true` — reads as unavailable. The fallback's
> red cluster status is treated the same way. The other indicators are still
> read from one sample.
>
> The skip reads **"Elasticsearch unreachable, or not in a state to host a
> test index"**. If you see it against a cluster you can see running, ask it
> what it thinks:
>
> ```bash
> curl -s localhost:9200/_health_report | jq '.indicators | map_values(.status)'
> ```

For those, use the `requires_real_*` family. Each tests **three** terms —
reachable, opt-in variable set to `true`, and the driver its suite actually
goes through:

| Marker | Opt-in variable | Driver |
|---|---|---|
| `requires_real_postgres` | `TEST_POSTGRES` | `asyncpg` |
| `requires_real_postgres_sync` | `TEST_POSTGRES` | `psycopg2` |
| `requires_real_elasticsearch` | `TEST_ELASTICSEARCH` | `elasticsearch` |
| `requires_real_s3` | `TEST_S3` | `boto3` |

Postgres carries two markers because the term that differs between a sync and
an async suite is the driver, and a gate should name the one its suite needs.
**A module that exercises both takes both** — gating a dual-driver suite on one
term lets the other half run with its driver absent, which is an `ImportError`
reported as a failure rather than the skip the marker is promising.

The predicate is also importable on its own, as
`must_skip_real_service(opt_in_var=…, reachable=…, package=…)`, so a test can
drive it with an environment of its own; the markers themselves are
module-level constants evaluated once at import.

> **A marker cannot rescue a module-level import.** `skipif` is evaluated
> during test *setup*, by which point the module has been imported. If a suite
> imports an optional driver at module level, its absence is a collection
> error and no marker prevents it — use
> `driver = pytest.importorskip("driver")` instead. This matters only for
> genuinely optional packages: `psycopg2` arrives as a hard dependency of
> `dataknobs-utils`, while `asyncpg` is an extra.

Pair a real-service marker with the matching endpoint resolver rather than
reading environment variables directly — `get_localstack_endpoint()` for
`requires_real_s3`, `postgres_env_params()` / `postgres_dsn()` for the Postgres
pair. The probe behind the marker and the client inside the test then resolve
through the same chain, so the gate cannot pass while the client connects
somewhere else.

#### Outside a fixture: `postgres_env_params`

`postgres_connection_params` is the fixture form of
`postgres_env_params()`, which holds the resolution rules — including
the Docker-container host detection and the defaults in the table
below. Code that cannot take a fixture (a module-level constant, a
plain helper function) calls the function:

```python
from dataknobs_common.testing import postgres_dsn, postgres_env_params

PG_DSN = postgres_dsn(postgres_env_params())
```

Call it rather than re-reading `POSTGRES_*` with your own defaults.
Those defaults are operational facts — which database the runners
create, which host the compose service uses — and a second copy of them
in a test file drifts from the first without anything failing until
someone runs in the environment where they disagree.

#### Building a connection string: `postgres_dsn`

`postgres_connection_params` yields keyword arguments. A test needing a
connection *string* passes that dict straight to `postgres_dsn`:

```python
from dataknobs_common.testing import postgres_dsn

def test_something(postgres_connection_params):
    store = PgVectorStore(connection_string=postgres_dsn(postgres_connection_params))
```

Only the five connection keys are read, so a mapping that has been
copied and extended — as the table fixtures do, adding `table` and
`schema` — can be passed without stripping it first.

Prefer it to a hand-written f-string. Encoding and validation come from
`build_postgres_dsn` (see the Postgres Connection Configuration guide),
the same builder the production normalizer uses, so a password
containing `@` percent-encodes instead of silently redirecting the
connection to another host — which a hand-rolled URI does without
erroring, leaving the test to fail for reasons unrelated to its
subject.

### Environment Variables

Postgres fixtures read (defaults shown):

- `POSTGRES_HOST` — `postgres` in Docker, `localhost` otherwise
- `POSTGRES_PORT` — `5432`
- `POSTGRES_USER` — `postgres`
- `POSTGRES_PASSWORD` — `postgres`
- `POSTGRES_DB` — `dataknobs_test`
- `DOCKER_CONTAINER` — `true`/`1`/`yes`/`on` (case-insensitive) forces the
  `postgres` host default; anything else, including `false`, does not

Elasticsearch fixtures read:

- `ELASTICSEARCH_HOST` — `elasticsearch` in Docker, `localhost` otherwise
- `ELASTICSEARCH_PORT` — `9200`
- `DOCKER_CONTAINER` — `true`/`1`/`yes`/`on` (case-insensitive) forces the
  `elasticsearch` host default; anything else, including `false`, does not
- `DK_ES_TEST_INDEX_MAX_AGE_SECONDS` — staleness threshold (seconds) for the
  session-start index sweep; default `300`

`get_localstack_endpoint` and `is_localstack_available` read:

- `LOCALSTACK_ENDPOINT` — full URL; overrides host/port
- `AWS_ENDPOINT_URL` — full URL fallback when `LOCALSTACK_ENDPOINT` is unset
- `LOCALSTACK_HOST` — `localstack` in Docker, `localhost` otherwise
- `LOCALSTACK_PORT` — `4566`
- `DOCKER_CONTAINER` — `true`/`1`/`yes`/`on` (case-insensitive) forces the
  `localstack` host default; anything else, including `false`, does not

Docker detection also checks for `/.dockerenv`.

### Factory Fixture Pattern

`make_postgres_test_db` and `make_elasticsearch_test_index` are factory
fixtures: they return a callable that, when invoked with a table/index
prefix, yields a clean per-test config and tears down the resource on
completion. Consumers wrap them with a thin per-prefix fixture:

```python
# packages/<your-pkg>/tests/integration/conftest.py
import pytest


@pytest.fixture
def postgres_test_db(make_postgres_test_db):
    yield from make_postgres_test_db("test_conversations_")


@pytest.fixture
def elasticsearch_test_index(make_elasticsearch_test_index):
    yield from make_elasticsearch_test_index("test_records_")
```

The `yield from` bridge threads exception cleanup through both generator
layers, so teardown runs even when the test body raises.

The yielded Postgres config has the same shape as
`postgres_connection_params` plus `table` and `schema` keys. The yielded
Elasticsearch config has the same shape as `elasticsearch_connection_params`
plus `index` and `refresh=True` keys.

### Usage in Tests

```python
from dataknobs_common.testing import requires_postgres


@requires_postgres
def test_create_record(postgres_test_db):
    # postgres_test_db is the dict yielded by the consumer wrapper
    # Each test gets its own table; the table is dropped on teardown.
    ...
```

### Why a Factory Fixture?

The table/index prefix differs between packages (`test_records_` for
`dataknobs-data`, `test_conversations_` for `dataknobs-llm`, etc.). Two
alternatives were considered and rejected:

- **Parameterize a single shared fixture.** Forces every consumer to
  re-declare `@pytest.fixture(params=[...])` indirect parameterization in
  its own `conftest.py`, defeating the point of the shared plugin.
- **Hardcode a prefix in `dataknobs-common`.** Every package would need a
  rename and the per-package `test_*` namespace convention would be lost.

The factory pattern keeps the prefix consumer-controlled with a one-line
wrapper.

### Cleanup Behavior

Postgres cleanup unconditionally re-opens a connection and runs
`DROP TABLE IF EXISTS … CASCADE` under `safe_sql_ident()`. Cleanup
exceptions propagate so test failures aren't masked by silent teardown
errors.

Elasticsearch cleanup is best-effort: `ConnectionError` and `ValueError`
are logged at `WARNING` and swallowed (the test result is preserved); any
other exception propagates to surface unexpected failures.

### Session-Start Index Sweep

Per-test teardown deletes each test's index — but only when the run reaches
teardown. A run killed mid-test (Ctrl-C, crash, timeout) leaks its
uniquely-suffixed `test_*` index. Because the dev/CI cluster uses a
persistent data volume, those leaks accumulate across runs; each holds a
shard, and a single-node cluster's `cluster.max_shards_per_node` ceiling
(default 1000) eventually rejects all new index creation, reddening the whole
Elasticsearch suite.

To reclaim that residue, `ensure_elasticsearch_ready` calls
`sweep_stale_test_indices()` once at session start (after the readiness
wait). The sweep lists `test_*` indices (a read) and deletes, **by exact
name**, each one whose ES `creation.date` is older than the staleness
threshold:

```python
from dataknobs_common.testing import sweep_stale_test_indices

# Defaults: prefixes=("test_",), threshold from
# DK_ES_TEST_INDEX_MAX_AGE_SECONDS or 300s.
deleted = sweep_stale_test_indices(host, port)
```

Two properties make it safe:

- **Age-gating.** Session fixtures run once per worker, so under
  pytest-xdist a blanket "delete all matching" would race a concurrent
  worker's live index. An in-flight index is seconds old and is never swept;
  accumulated residue is minutes-to-months old and always is. Deletion is by
  exact name because ES rejects a wildcard `DELETE` under
  `action.destructive_requires_name`.
- **Best-effort.** Any request/connection/parse error is logged at `WARNING`
  and the function returns the names deleted so far; it never raises, so a
  cleanup hiccup can't fail an otherwise-green run.

The `docker-compose.override.yml` Elasticsearch service also sets
`cluster.max_shards_per_node=3000` — headroom for a single run that spikes
many concurrent indices before the next sweep, not the fix itself.

### A Seeded Corpus for Tests That Only Read

A fresh index costs a create, a seed and a refresh in setup, and a test that
then only searches it bought nothing with that cost. `make_elasticsearch_corpus`
seeds an index once and hands it to every test that asks for it by name:

```python
from dataknobs_data import Record
from dataknobs_data.testing import seed_elasticsearch_records

RECORDS = [Record({"n": n}, id=f"r{n}") for n in range(25)]

@pytest.fixture
def corpus(make_elasticsearch_corpus):
    return make_elasticsearch_corpus("test_records_", seed_elasticsearch_records(RECORDS))
```

`corpus(name, seed)` returns a config dict of the same shape as
`make_elasticsearch_test_index` yields. The first call for a `name` in a test
module creates the index `f"{name}{uuid8}"`, calls `seed(config)` and refreshes
once; every later call from that module returns the same index without seeding.
Two modules that pick the same name get separate corpora. The seed is any
callable taking the config. `seed_elasticsearch_records` from
`dataknobs_data.testing` is the usual one: it writes the records in one batch
through `SyncElasticsearchDatabase`, so the index has the backend's own mapping.
Extra keyword arguments (`mappings=`, `settings=`) are laid over the config the
backend opens with. A test of an index created some other way passes its own seed.

Because a backend creates an index only when it is absent, any number of sync
and async database objects can open one corpus without writing to it. So a
parametrized fixture can hand the same corpus to both twins, and to every case.

**Only tests that never write may share one.** When the factory fixture tears
down, after every fixture that asked it for a corpus, each corpus the test took
is fingerprinted (below) and compared with the reading taken after seeding:

- A test that wrote errors in its own teardown: `<nodeid> wrote to the shared
  index <name> ... takes one of its own: make_elasticsearch_test_index`.
- Every later test that asks for that corpus errors at setup, naming the
  writer, rather than failing on records it did not expect.

The check runs whether or not the count below is being recorded: it is what
makes sharing safe, not a measurement. The generic halves are
`take_shared_resource(label, fingerprint, instead=...)` and
`check_shared_resources()` in `dataknobs_common.testing.provisioning`.

**Lifetime.** A corpus lives until the session ends (per xdist worker) and is
deleted then; a seed that raises leaves no index behind. The
[session-start sweep](#session-start-index-sweep) deletes `test_*` indices
older than `DK_ES_TEST_INDEX_MAX_AGE_SECONDS` (300 by default), so a session
holding a corpus longer than that could lose it to another checkout's session
starting meanwhile. The longest suite that holds one runs well inside that. A
corpus name must start `test_`, so a corpus a killed run leaks is swept too.

### Counting Tests That Never Write to Their Index

A test on a fresh index that only searches it could have shared a seeded
corpus with its neighbours. The `dataknobs_common.testing.provisioning` plugin
counts such tests, so the count
can be held under a ceiling; unlike wall time, it does not move with how loaded
the machine is.

It is inert unless `DK_PROVISIONING_RECORD` names a file, which the quality
gate sets for each suite it runs. Then:

- `make_elasticsearch_test_index` reports each index it hands out to the
  plugin, through `take_fresh_resource(label, fingerprint)`.
- As each test's **call** phase begins and ends, every fresh index it took is
  fingerprinted (a corpus is not: it is meant to be read). An index that **existed when the call began and reads the same
  when it ended** was created in setup and never written to, and the test is
  counted. A name taken and never created is not counted. Seeding in setup is
  not counted as the test writing, because only the call phase is read.
- At the end of the session the controller writes the record:

```json
{
  "version": 1,
  "files": {
    "packages/data/tests/test_x.py": {
      "took": 4,
      "unwritten": ["packages/data/tests/test_x.py::test_reads_only"]
    }
  },
  "service_skipped": {"elasticsearch": 0}
}
```

`files` lists every file whose tests took an index, at zero too, so "measured
zero" and "measured nothing" are different records. `service_skipped` counts
tests a marker skipped because Elasticsearch was unreachable; a count taken then
would fall without any test changing. The result travels on each report's
`user_properties`, which cross the pytest-xdist boundary, so the record is the
same at `-n 0` and `-n 8`, and node ids are sorted so it is the same byte for byte.

The fingerprint is `elasticsearch_index_fingerprint(host, port, index)`, an
`IndexFingerprint` read in two requests:

| Field | Moved by |
|---|---|
| `index_total` / `delete_total` (primaries) | indexing a document, re-indexing an identical one, deleting one, `_delete_by_query` |
| `settings_version` | changing a setting (a write block, for one), closing the index |
| `mapping_version` | a mapping change, including a dynamic one from a new field |
| `aliases_version` | adding or removing an alias |
| `state` | closing or opening |
| `exists` | creating or deleting the index |

A search, a count, a get, a refresh or reading the mapping moves none of them.
Closing and reopening resets the counters, but the close has already bumped
`settings_version`, so the two readings still differ. A node that cannot answer
raises `ConnectionError` rather than returning a reading that might compare equal.

The quality contract holds the count per package under its `provisioning` tool
(see `docs/development/quality-checks.md`), and the authoring rule behind it is
in the repository's `.claude/rules/test-cost.md`.

---

## Usage Examples

### Complete Test Setup

```python
# conftest.py
import pytest
from dataknobs_common import (
    is_ollama_available,
    get_test_bot_config,
    create_test_markdown_files,
)

@pytest.fixture
def bot_config():
    """Provide test bot configuration."""
    return get_test_bot_config(
        include_memory=True,
        system_prompt="Test assistant"
    )

@pytest.fixture
def test_documents(tmp_path):
    """Create test documents."""
    return create_test_markdown_files(tmp_path)

# Skip entire module if Ollama unavailable
pytestmark = pytest.mark.skipif(
    not is_ollama_available(),
    reason="Ollama required for integration tests"
)
```

### Unit Test Example

```python
# test_bot.py
import pytest
from dataknobs_bots import DynaBot, BotContext
from dataknobs_common import get_test_bot_config, requires_ollama

class TestDynaBot:
    @pytest.mark.asyncio
    async def test_chat_with_echo(self):
        """Test chat with echo provider (no external deps)."""
        config = get_test_bot_config()
        bot = await DynaBot.from_config(config)

        context = BotContext(
            conversation_id="test-1",
            client_id="test"
        )

        response = await bot.chat("Hello", context)
        assert response is not None

    @requires_ollama
    @pytest.mark.asyncio
    async def test_chat_with_ollama(self):
        """Test chat with Ollama (skipped if unavailable)."""
        config = get_test_bot_config(use_echo_llm=False)
        config["llm"]["provider"] = "ollama"
        config["llm"]["model"] = "gemma3:1b"

        bot = await DynaBot.from_config(config)
        # ...
```

### Integration Test Example

```python
# test_rag_integration.py
import pytest
from dataknobs_common import (
    requires_ollama,
    requires_ollama_model,
    get_test_bot_config,
    get_test_rag_config,
    create_test_markdown_files,
)

@requires_ollama
@requires_ollama_model("nomic-embed-text")
class TestRAGIntegration:
    @pytest.fixture
    def rag_bot_config(self, tmp_path):
        """Create RAG bot configuration with test docs."""
        docs = create_test_markdown_files(tmp_path)

        config = get_test_bot_config(use_echo_llm=False)
        config["llm"]["provider"] = "ollama"
        config["llm"]["model"] = "gemma3:1b"
        config["knowledge_base"] = get_test_rag_config()
        config["knowledge_base"]["documents_path"] = str(tmp_path)

        return config

    @pytest.mark.asyncio
    async def test_rag_query(self, rag_bot_config):
        """Test RAG retrieval."""
        # Test implementation
        pass
```

---

## Best Practices

1. **Use Echo LLM for Unit Tests**: Avoid external dependencies in unit tests.

2. **Mark Integration Tests**: Use markers to identify tests requiring services.

3. **Organize by Dependency**: Group tests by their external requirements.

4. **CI/CD Considerations**: Run integration tests only when services available.

5. **Fixture Composition**: Combine configuration factories with pytest fixtures.

---

## See Also

- [pytest documentation](https://docs.pytest.org/)
- [pytest11 plugin entry-points](https://docs.pytest.org/en/stable/how-to/writing_plugins.html#making-your-plugin-installable-by-others)
