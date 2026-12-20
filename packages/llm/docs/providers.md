# Provider Creation

Factory functions for creating and initializing LLM providers from configuration.

## Overview

The `dataknobs-llm` package provides three factory functions for creating providers:

| Function | Purpose |
|----------|---------|
| `create_llm_provider()` | Create a chat/completion provider |
| `create_embedding_provider()` | Create an embedding provider (initialized, mode forced) |
| `create_text_embedder()` | Create an embedder carrying its own `dimensions` and `model_id` |

All three use `LLMProviderFactory` internally and support all registered
provider backends (Ollama, OpenAI, Anthropic, Amazon Bedrock, HuggingFace,
Echo).

## create_llm_provider()

Create a chat/completion provider from configuration.

```python
from dataknobs_llm import create_llm_provider

provider = create_llm_provider({
    "provider": "ollama",
    "model": "llama3.2",
})

# Use the provider
response = await provider.complete(messages)
```

Accepts `LLMConfig`, `Config`, or `dict`. Returns an uninitialized provider —
call `await provider.initialize()` before use.

### A key that is not a setting is refused

A mapping may hold only `LLMConfig` fields. Any other key raises
`ConfigFieldError` (a `ValueError`) naming it, the field it was probably meant
to be, and every accepted key:

```python
create_llm_provider({"provider": "ollama", "model": "llama3.2",
                     "base_url": "http://gpu:11434"})
# ConfigFieldError: LLMConfig does not accept 'base_url' (did you mean 'api_base'?).
#                   Accepted keys: allowed_destinations, api_base, api_key, ...
```

`type`, `name`, `factory`, `class` and `backend` may travel beside the settings:
they select a config and are not read. A setting only one vendor has goes in
`options`. The same rule holds for a nested `embedding` section and for
`SchemaExtractor.from_config`, which takes `extraction_prompt` as well.

`LLMResource` and `AsyncLLMResource` refuse a setting they do not read in the
same way. Their name for the address is `endpoint`. A subclass that reads more
settings adds them to its parent's `CONFIG_KEYS`.

### Which of the two entry points to use

`create_llm_provider()` and `LLMProviderFactory(is_async=...).create()` build
the same object. What differs is where `is_async` lives, and that decides what
a type checker can tell you:

| Call | Returns |
|---|---|
| `create_llm_provider(config)` | `AsyncLLMProvider` |
| `create_llm_provider(config, is_async=False)` | `SyncProviderAdapter` |
| `create_llm_provider(config, is_async=some_bool)` | either — the union |
| `LLMProviderFactory(is_async=...).create(config)` | either — the union |

On the function, `is_async` is an argument, so overloads resolve the return
type to the one provider the call can actually produce. On the factory it is a
*constructor* flag, and `create()` has to stay callable through the `Config`
factory protocol — where the caller holds a factory object and not the flag
that built it — so it returns the union whatever the flag was set to.

Reach for the factory when the mode genuinely is not known at the call site,
or when registering it as a config factory. Otherwise prefer the function: a
caller that narrows the union with a check that cannot fail, or that assigns it
to something typed `Any`, is paying for an arm it can never receive.

The sync arm is `SyncProviderAdapter`, not `SyncLLMProvider`. The adapter wraps
an async provider rather than subclassing `LLMProvider`, and no
`SyncLLMProvider` subclass exists in tree — so `initialize()` and `close()` are
synchronous on that half and awaited only on the async one.

The adapter is callable from inside a running event loop. Every method that
*awaits* the wrapped provider runs its coroutine on a private `SyncLoopBridge`
loop rather than on the caller's — `run_until_complete()` on the caller's own
loop raises `RuntimeError: This event loop is already running`, which is
precisely the position a synchronous wrapper reached from async code is in.
That is the one case a sync wrapper exists to serve, so the adapter does not
ask the caller to avoid it.

**"Callable from inside a running loop" means it does not deadlock. It still
blocks.** The calling thread waits on the bridge for the whole completion, so
every other task on the caller's loop is stalled for as long as the provider
takes — and an LLM completion is a long time to stall a shared loop. From
async code, build the async arm and `await` it:

```python
provider = create_llm_provider(config, is_async=True)   # not is_async=False
await provider.initialize()
response = await provider.complete("hello")
```

The sync arm is for the `def` call sites that cannot await. Where one of those
is reached from async code anyway, pass `timeout=` so the wait has an upper
bound the caller can otherwise neither cancel nor interrupt:

```python
provider = SyncProviderAdapter(async_provider, timeout=30.0)
```

The cost is one daemon thread, created the first time the adapter reaches its
provider and held until `close()`. Building one to read `provider_name` or
`get_capabilities()` therefore costs nothing. An adapter that *has* reached its
provider is one the caller should close — as `LLMResource` does for the one it
builds per model — and the context manager is the reliable form:

```python
with create_llm_provider(config, is_async=False) as provider:
    provider.initialize()
    print(provider.complete("hello").content)
```

From async code — a service that builds one of these to hand to a `def` site in
a worker thread — `async with` is that form, and it frees the caller's loop for
the teardown instead of blocking it on the bridge (`await provider.aclose()` is
the same teardown without the block form):

```python
async with create_llm_provider(config, is_async=False) as provider:
    await asyncio.to_thread(provider.initialize)
    response = await asyncio.to_thread(provider.complete, "hello")
```

Entry initializes nothing, unlike an async provider's `async with`: every
method on the adapter blocks the calling thread, `initialize()` included, so an
async holder runs those in a worker too and takes the async form only for the
teardown.

The provider itself is still closed **on the bridge**, in both forms. Its
`aiohttp` session was opened by an `initialize()` that went through the bridge,
so it and every transport and in-flight task under it belong to the bridge's
loop; closing them from the holder's loop is what makes
`AsyncLLMProvider.close`'s `gather` raise `got Future ... attached to a
different loop`. What `aclose()` moves off the caller's loop is the *wait*, not
the teardown.

> **Quiesce the workers before the block ends.** `asyncio.to_thread` cannot
> cancel the thread it started. If the holding task is cancelled — a client
> disconnects, a `TaskGroup` sibling fails, a shutdown timeout fires — the
> `async with` body unwinds while a worker is still inside `provider.complete`,
> and the teardown stops the bridge loop out from under it. Pass `timeout=`; it
> is the only upper bound a blocked worker has.

An adapter nobody closes emits a `ResourceWarning` naming its thread when it is
collected. Python ignores `ResourceWarning` by default, so run under
`-W always::ResourceWarning`, `-X dev`, or pytest to see it.

Several adapters can share one bridge, and one thread, by being handed the same
one — in which case it belongs to the caller and `close()` leaves it running.
Anything else built on
[`SyncBridgeAdapter`](https://kbs-labs.github.io/dataknobs/packages/common/sync-bridge/)
can share it too, so a service holding a sync provider and a
`SyncTextEmbedder` need not hold two threads:

```python
with SyncLoopBridge(thread_name="my-service") as bridge:
    fast = SyncProviderAdapter(small_model, bridge=bridge)
    slow = SyncProviderAdapter(large_model, bridge=bridge)
```

### Passing constructor arguments

`LLMProviderFactory.create()` forwards `**kwargs` to the provider constructor.
Every built-in provider takes `(config, prompt_builder=None)`; `EchoProvider`
takes several more:

```python
from dataknobs_llm import LLMProviderFactory

provider = LLMProviderFactory().create(
    {"provider": "echo", "model": "test"},
    responses=["a scripted reply"],
)
```

### Settings as keywords

Without a config, the keywords are the settings. `Config` and
`ConfigBindingResolver` call every factory this way, so `LLMProviderFactory` can
be registered with either:

```python
from dataknobs_config import Config
from dataknobs_llm import LLMProviderFactory

provider = LLMProviderFactory().create(provider="echo", model="test")

config = Config({
    "llm": [{
        "name": "main",
        "factory": "dataknobs_llm.LLMProviderFactory",
        "provider": "echo",
        "model": "test",
    }]
})
provider = config.get_instance("llm", "main")
```

A keyword `LLMConfig` does not read is refused here, constructor arguments
included: to pass `responses=` or `prompt_builder=`, give the config as the
first argument.

## create_embedding_provider()

Create and initialize an embedding provider from configuration. The provider is
returned ready for `embed()` calls with `CompletionMode.EMBEDDING` forced.

### Signature

```python
async def create_embedding_provider(
    config: LLMConfig | dict[str, Any],
    *,
    default_provider: str = "ollama",
    default_model: str = "nomic-embed-text",
) -> AsyncLLMProvider:
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `config` | `LLMConfig \| dict` | — | A typed `LLMConfig` or a configuration dict (see formats below) |
| `default_provider` | `str` | `"ollama"` | Provider when not specified (dict path only) |
| `default_model` | `str` | `"nomic-embed-text"` | Model when not specified (dict path only) |

### Returns

Initialized `AsyncLLMProvider` with `CompletionMode.EMBEDDING` set.

### Configuration Formats

A typed `LLMConfig` or one of two dict formats is supported. An embedder
config **is** an `LLMConfig` — embedding providers ride the same provider
registry — so no separate config type is needed.

**Typed `LLMConfig`:**

```python
from dataknobs_llm import LLMConfig

provider = await create_embedding_provider(
    LLMConfig(provider="ollama", model="nomic-embed-text", dimensions=768)
)
```

`provider` / `model` are validated as required fields, and `mode` is forced to
`CompletionMode.EMBEDDING` (via `clone()` — `LLMConfig` is frozen, so the
caller's config is never mutated). `default_provider` / `default_model` are
unused on this path.

The two dict formats follow. The nested format is preferred.

**Nested format** (preferred):

```python
provider = await create_embedding_provider({
    "embedding": {
        "provider": "ollama",
        "model": "nomic-embed-text",
        "dimensions": 768,
        "api_base": "http://localhost:11434",
    },
})
```

All keys in the `embedding` sub-dict other than `provider` and `model` are
forwarded to the provider (e.g., `api_base`, `api_key`, `dimensions`). Keys
beside the sub-dict are ignored, except
[`allowed_destinations`](#keeping-text-within-a-boundary-allowed_destinations):
it limits this embedder too, and stating a different one in each place is
refused.

**Legacy prefix format:**

```python
provider = await create_embedding_provider({
    "embedding_provider": "ollama",
    "embedding_model": "nomic-embed-text",
    "dimensions": 768,
    "api_base": "http://localhost:11434",
    "api_key": "...",
})
```

Only `api_base`, `api_key`, `dimensions`, `embedding_overflow` and `allowed_destinations` are forwarded
from the top level.
Other top-level keys (e.g., `backend`, `type`) are ignored. That set is
published as `FLAT_EMBEDDING_PASSTHROUGHS`, so code building this dict can
read it rather than repeat it.

**Which format is in play** is decided by one rule, and *present* is not it.
A nested section is read only when it is **non-empty and a dict**; an empty
one and a non-dict one both fall through to the legacy keys, ignored. The
rule is published as `reads_nested_embedding()`:

```python
from dataknobs_llm import reads_nested_embedding

reads_nested_embedding({"provider": "ollama"})   # True  -- nested branch
reads_nested_embedding({})                       # False -- falls through
reads_nested_embedding("ollama")                 # False -- falls through
reads_nested_embedding(None)                     # False -- no section
```

Ask it rather than predicting it. Anything assembling this dict has to put a
value where the reader will look for it, and the two halves are not equally
obvious — `dataknobs-bots`' `build_embedding_config` wrote the condition out
a second time, kept the truthy half and dropped the `isinstance` half, and a
vector width then landed at the top level of a config whose nested branch
would be taken. It is a [`TypeGuard`][typeguard], so narrowing on it also
lets a type checker read the section as the mapping it just confirmed.

[typeguard]: https://docs.python.org/3/library/typing.html#typing.TypeGuard

### Embedding Mode

`CompletionMode.EMBEDDING` is always forced on the created provider, even if
the caller's config includes `"mode": "chat"`. This ensures the provider is
correctly configured for `embed()` calls.

### The vector width

`dimensions` says how wide the vectors should be. It is **honoured or
refused, never ignored** — by every provider, and by the per-call
`dimensions=` keyword as well as the config field.

```python
# Config-wide
provider = await create_embedding_provider(
    LLMConfig(provider="openai", model="text-embedding-3-large", dimensions=512)
)

# Or for one call, overriding the config
vectors = await provider.embed(texts, dimensions=256)
```

Which of the two happens depends on the model, and the answer is available
**before** you embed anything — which is what lets a fixed-width vector
column be created up front:

```python
from dataknobs_llm.llm.base import ModelCapability

if ModelCapability.EMBEDDING_DIMENSIONS in provider.get_capabilities():
    ...  # the width you ask for is the width you get
```

| The model | What a stated width does |
|---|---|
| accepts a width parameter (`text-embedding-3-*`, Titan Text Embeddings V2) | forwarded to the API |
| has a fixed width (`text-embedding-ada-002`, Titan V1, Ollama, HuggingFace, Cohere Embed) | checked against what came back; a mismatch raises `ValueError` naming the model, the width asked for and the width returned |

Declaring the width a fixed-width model *does* produce is valid and silent —
the rule is that a stated width is never ignored, not that one may not be
stated. Stating nothing sends nothing and checks nothing, which matters for
`text-embedding-ada-002`: it rejects the parameter outright.

The two rows are one gate, not two implementations:
`LLMProvider._forwardable_embedding_dimensions` hands a provider the width
only when the model advertises the capability, so a width stated for a
fixed-width model never reaches the wire. The refusal is then ours — naming
the model, the width asked for and the width returned — rather than the
vendor's own validation error about an unrecognised field. This is why
`amazon.titan-embed` (the family alias, which an unrecognised Titan resolves
to) does **not** advertise the capability while `amazon.titan-embed-text-v2`
does: V1's width is fixed at 1536, and a wrong `yes` on the alias would be
read as "selectable" before any call is made.

**A cached vector is only reusable at the width it was made at.**
`CachingEmbedProvider` keys on the model *qualified by the requested width*,
because a model whose width is selectable answers a 256-wide request and a
512-wide one differently — so `(model, text)` no longer identifies a vector.
Stating no width is its own identity too, not a wildcard. Two identical
requests are still one call to the inner provider; only a differing width is
a different row. The provider's embedding variant qualifies the key the same
way (see [An input longer than the model's window](#an-input-longer-than-the-models-window)).

`EMBEDDING_DIMENSIONS` resolves from the bundled model tables and is
config-overridable through `model_profile_overrides`, so a model released
after the table was written can be declared without waiting for a release.

**Why this is not cosmetic.** The field was documented on `LLMConfig`, on
`create_embedding_provider` and on `AsyncLLMProvider.embed`, and was read by
one provider — Bedrock's Titan path. `EchoProvider` read a different key
(`options["embedding_dim"]`), and OpenAI, Ollama and HuggingFace read
neither. (Anthropic is absent from that list because it has no embedding
endpoint at all -- its `embed` raises `NotImplementedError`, which is a
refusal rather than a wrong width.) So a config asking `text-embedding-3-large` for 512 silently
received 3072: valid vectors, six times wider than requested, at six times
the storage and the price. Nothing raised at any layer; the first component
to object was a vector store rejecting the write, and that message names the
store rather than the misconfiguration.

### An input longer than the model's window

A model embeds at most its context window. What happens to a longer text is
`embedding_overflow`'s to say, and the default is to **refuse** it:

| `embedding_overflow` | An over-long text |
|---|---|
| `"refuse"` (default) | raises `ContextLengthExceededError`, a `ValidationError` subclass |
| `"truncate"` | is embedded as its opening window, and reported |

```python
provider = await create_embedding_provider(
    LLMConfig(provider="ollama", model="mxbai-embed-large", embedding_overflow="truncate")
)
```

Refusing is the default because a cut text's vector describes its opening
words only: a retrieval over it finds nothing the rest of the text said, and
nothing on the vector shows it. Any other value is a `ValidationError` when the
config is built. The key reaches the provider through every config form,
including the legacy flat one, and `dataknobs-bots`' `build_embedding_config`
takes it as `embedding_overflow=`. It is named for embeddings on purpose: a chat
prompt longer than the window is `prompt_overflow`'s (see
[A prompt longer than the window](#a-prompt-longer-than-the-window)).

**Honoured or refused, never ignored** — the width rule again. A provider that
cannot be told to truncate refuses `"truncate"` by name on the first `embed()`,
before any request, instead of refusing each long text later:

| Provider | `"truncate"` |
|---|---|
| Ollama | honoured: a text the server refuses under `truncate: false` is sent again with `truncate: true` |
| Echo | honoured, against a synthetic window: `options["embedding_window"]`, counted in words |
| OpenAI, HuggingFace, Bedrock | refused by name, as a `ValidationError` |
| Anthropic | no embedding models; `embed()` raises `NotImplementedError` |

**Each cut is reported**, at `WARNING`, with the model, the length the texts
were cut to and their positions in that call (the first ten, then "and N more")
— never the texts, which are the caller's data. Ollama asks for every text with `truncate: false` first, under
both policies, and under `"truncate"` sends a text again with `truncate: true`
only when the server refused it as too long. The refusal is what decides,
because the model's window cannot: the server cuts at the smallest of the
model's trained window, `num_ctx` and its own micro-batch, and reports only the
first. `bge-m3` reports 8192 and is cut at 2048 (Ollama 0.33.2). So every cut is
reported, a text that fits exactly is not, and the cost is one extra request
for each over-long text, refused before anything is embedded.

A cut is reported when the vector is computed, not when it is served. A cache
in the path (`CachingEmbedProvider`, `CachedEmbedder`) returns a truncated
vector again without a second report.

**A truncated vector has its own identity.** It is not the vector of its whole
text, so it must not be served, or judged current, where the whole text's
vector was asked for. `LLMProvider.embedding_variant()` names what, besides the
model and the width, decides the vectors, and both keys a vector is kept under
carry it:

| Key | Without a variant | With one |
|---|---|---|
| `LLMProviderEmbedder.model_id`, written beside a stored vector and used by `CachedEmbedder` | `echo:e` | `echo:e#truncate` |
| `CachingEmbedProvider`'s cache identity | `e`, or `e@256` with a width | `e#truncate`, or `e#truncate@256` |

So turning the opt-in off does not go on serving what it produced. A wrapper
(`CachingEmbedProvider`, `CapturingProvider`, `SyncProviderAdapter`) answers
with what it wraps, for the variant and for the policy alike
(`embedding_overflow_policy()`): a cache in the path does not change the key,
and a wrapper over a provider that can truncate does not refuse to.

**Ollama's variant is `api-embed`** (`api-embed+truncate` under the opt-in),
because `embed()` moved from `/api/embeddings` to `/api/embed`, which returns
unit-length vectors. The directions are the same, so a cosine store is
unaffected, but `nomic-embed-text` vectors used to arrive at a norm of about 22,
and a store under any other metric ranks old and new vectors against each other
wrongly. Where a vector's identity is recorded, every vector an Ollama embedder
wrote before the move reads as another model's: a `SemanticIndex` warns once, a
`VectorTextSynchronizer` re-embeds, and both caches miss once. **Where it is not
recorded, nothing notices.** `dataknobs-bots`' `RAGKnowledgeBase` and
`VectorMemory` write no model identity beside their vectors, so a persisted one
must be rebuilt by hand if it holds `nomic` vectors under a non-cosine metric.
Any other store under such a metric holding `nomic` vectors must be rebuilt as
well. The ontology registry, which compares a document's declared model by
name, ignores everything from the `#`: a variant never changes which weights
are meant.

### Config-lint validation

Because an embedder config is an `LLMConfig`, `dataknobs-llm` registers an
`"embedding"` resolver in `config_registries` (eager on import) that resolves
an `embedding` section to `LLMConfig` — the same resolver as the `"llm"`
binding. A consumer config that holds a nested `embedding` section
(currently `RAGKnowledgeBaseConfig` and `VectorMemoryConfig`) declares
`{"embedding": "embedding"}` in `_polymorphic_fields`, so
`config.validate()` dry-run-builds the embedder `LLMConfig` and surfaces an
unknown provider or bad field at config-parse time — without constructing a
provider. See the Structured Config guide in `dataknobs-common` for the
`validate()` / `_polymorphic_fields` mechanism.

### Examples

```python
from dataknobs_llm import create_embedding_provider

# Ollama with nomic-embed-text (default)
provider = await create_embedding_provider({
    "embedding": {
        "provider": "ollama",
        "model": "nomic-embed-text",
    },
})
embedding = await provider.embed("hello world")
await provider.close()

# OpenAI embeddings
provider = await create_embedding_provider({
    "embedding": {
        "provider": "openai",
        "model": "text-embedding-3-small",
        "api_key": "sk-...",
        "dimensions": 1536,
    },
})

# Custom defaults (e.g., for testing)
provider = await create_embedding_provider(
    {},
    default_provider="echo",
    default_model="test-embed",
)
```

### Backward Compatibility

`create_embedding_provider()` is also available from `dataknobs_bots.providers`
for backward compatibility. The canonical import path is `dataknobs_llm`:

```python
# Preferred
from dataknobs_llm import create_embedding_provider

# Also works (backward compat)
from dataknobs_bots.providers import create_embedding_provider
```

## create_text_embedder()

Create an embedder — an embedding provider presented as the `TextEmbedder`
shape that `dataknobs-data`'s vector paths accept.

```python
from dataknobs_llm import create_text_embedder

embedder = await create_text_embedder(
    {"embedding": {"provider": "ollama", "model": "nomic-embed-text"}}
)

await db.bulk_embed_and_store(records, ["title", "body"], embedder=embedder)
```

### Signature

```python
async def create_text_embedder(
    config: LLMConfig | dict[str, Any],
    *,
    dimensions: int | None = None,
) -> LLMProviderEmbedder:
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `config` | `LLMConfig \| dict` | — | Anything `create_embedding_provider()` accepts, including both dict formats above |
| `dimensions` | `int \| None` | `None` | The vector width, for a config that declares none |

There is deliberately **no new config type**. An embedder config *is* an
`LLMConfig`, which is what embedding providers were already configured by, so
this adds a runtime surface and not a configuration one.

### What it adds over `create_embedding_provider()`

The two things a bare provider cannot answer in the shape a *stored* vector
needs:

| | |
|---|---|
| `dimensions` | The vector width, settled. Taken from the `dimensions` argument, else the provider's configured `dimensions`, else observed on the first `embed()` — and a *declared* width is checked against that batch rather than trusted. The argument is the case that needs it: it names the width **this embedder** promises its callers, and the provider never sees it. A width in `config.dimensions` is reconciled one layer down (see [The vector width](#the-vector-width)) and arrives here already agreed. |
| `model_id` | `provider:model`, the **staleness key** written beside a stored vector. A sweep reads it back to decide whether a vector is still comparable, having never seen the embedder that produced it. |

`dimensions` raises if nothing has declared a width and nothing has been
embedded yet, rather than guessing.

### `LLMProviderEmbedder`

The adapter itself, for a provider you have already built:

```python
from dataknobs_llm import LLMProviderEmbedder

provider = await create_embedding_provider(config)
embedder = LLMProviderEmbedder(provider, model="text-embedding-3-small", dimensions=1536)
```

`model=` overrides the name reported in `model_id`. It does **not** change
which model the provider calls — it renames the vectors, so passing one that
does not match is how a staleness key comes to lie. Use it only where the
provider's own config understates the model actually in use.

There is no conversion in the adapter, and that absence is the point:
`AsyncLLMProvider.embed` already returns `list[list[float]]` for a list input,
which is exactly what `TextEmbedder.embed` returns. It satisfies the protocol
*structurally* rather than inheriting it — the one-directional edge is that
`data` cannot import `llm`, which is why the protocol lives there and the
implementation here. The protocol is imported under `TYPE_CHECKING` alone, so
the conformance is checked while nothing pulls `dataknobs_data.vector`, and
numpy behind it, into an `llm` import.

## Provider Backends

All three factory functions support all registered providers:

| Provider | Key | Package |
|----------|-----|---------|
| Ollama | `"ollama"` | Built-in |
| OpenAI | `"openai"` | Built-in |
| Anthropic | `"anthropic"` | Built-in |
| Amazon Bedrock | `"bedrock"` | Built-in (needs `[bedrock]` extra) |
| HuggingFace | `"huggingface"` | Built-in |
| Echo | `"echo"` | Built-in (testing) |

## Identifying a provider

A provider object answers two different questions about its identity, and
conflating them is a real defect source — a cost table keyed on the wrong one
silently prices every request at zero.

| Question | Accessor | Kind of answer |
|---|---|---|
| *What am I being billed by?* | `provider.provider_name` | Canonical **family** key — a closed set, lower-cased to match the key the registry resolved on |
| *What object is actually serving this call?* | `provider.impl_name` | Concrete **class** — an open set, including wrappers and consumer-registered providers |
| *What did the config author literally type?* | `provider.config.provider` | The verbatim configured string, untouched |

**Key lookup tables, metrics labels, and structured log fields on
`provider_name`.** `impl_name` is for diagnostics — log lines, error messages,
debugging output — and must never be a lookup key.

```python
from dataknobs_llm import LLMProviderFactory

provider = LLMProviderFactory(is_async=True).create(
    {"provider": "OpenAI", "model": "gpt-4o-mini"}
)

provider.provider_name      # 'openai'  — canonical, keyed on
provider.impl_name          # 'OpenAIProvider' — diagnostic only
provider.config.provider    # 'OpenAI'  — verbatim, as configured
```

`provider_name` is lower-cased deliberately. The provider registry resolves
classes case-insensitively but stores the config verbatim, so `provider: OpenAI`
and `provider: openai` select the same class while recording different strings.
Canonicalizing on read means a config author's shift key cannot split one
family's traffic across two rate-table rows or two metrics series.

The Python class name is **not** the identifier. It happens to resemble the
family key for the built-in providers (`OpenAIProvider` → `openai`) purely by
naming convention, and the resemblance breaks for wrappers:

```python
from dataknobs_llm.llm.providers.caching import (
    CachingEmbedProvider, MemoryEmbeddingCache,
)

wrapper = CachingEmbedProvider(provider, MemoryEmbeddingCache())

wrapper.provider_name   # 'openai' — still billed by OpenAI
wrapper.impl_name       # 'CachingEmbedProvider' — what handled the call
```

Both accessors are defined on `LLMProvider`, so every provider — async,
built-in, or consumer-registered — inherits them, and neither needs a
wrapper-side override.

`SyncProviderAdapter` is the exception, and it is the object
`create_llm_provider(..., is_async=False)` actually returns: it wraps an async
provider rather than subclassing `LLMProvider`, so it inherits nothing and
forwards both accessors explicitly. It reports the wrapped provider's family
and its own class, like any other wrapper.

### Declaring a family key

`provider_name` is assignable, for a provider whose family the config cannot
name — an OpenAI-compatible gateway configured as
`provider: openai-compatible` but billed as `acme`:

```python
class AcmeProvider(OpenAIProvider):
    def __init__(self, config):
        super().__init__(config)
        self.provider_name = "acme"
```

The assignment is canonicalized the same way a configured value is, so a
declared key obeys the same closed-set rule. Assign `None` to clear it and
fall back to the config.

## Model constraints (request-shape rules)

Some model families reject request parameters that others accept. The **Claude
5 family rejects `temperature`** with a hard 400, while the Claude 4.x family
(`claude-opus-4-8`, `claude-haiku-4-5-…`) still accepts it. A provider surfaces
these as a resolved `ModelConstraints` value (orthogonal to `ModelCapability`:
capabilities are the feature set; constraints are request-shape rules).

`ModelConstraints` carries:

| Field | Meaning |
|-------|---------|
| `rejected_params` | Generation/sampling params the family rejects — the provider **drops them before the call and logs a warning** (drop-and-warn, never silent). |
| `accepts_inline_system` | Whether the family accepts a `role="system"` message at a non-leading position (Anthropic hoists all system messages, so `False`). |
| `max_tokens_ceiling` | Upper bound on `max_tokens` for the model. When a request asks for more, the provider **clamps it down to the ceiling and logs a warning** (clamp-and-warn, never silent) — applied at a shared base choke point, so both the Anthropic and Bedrock (Claude) providers get it. Resolved from the live Models API on the native Anthropic endpoint (cached, TTL-refreshed) with a bundled fallback resource (the primary source on Bedrock); `None` (unknown model, or none overridden) leaves `max_tokens` untouched. |
| `param_remaps` | Wire-level `{canonical: wire}` parameter renames the family requires (e.g. the OpenAI reasoning families take `max_completion_tokens` in place of `max_tokens`). Applied **after** `adapt_config` at each provider's request-shaping choke point via the shared `LLMProvider._apply_param_remaps`, so a rename declared by a profile **or** a `LLMConfig.constraints` override is honored on any provider — not only the one that first needed it. Default empty (a no-op for families that need no rename). |

Both Claude providers — the native `AnthropicProvider` and the Bedrock provider
(Claude-on-Bedrock) — auto-detect the Claude 5 → `temperature`-rejection rule
from shared family knowledge, so a Claude-5-family config no longer 400s when it
carries `temperature:` — the param is dropped with a warning naming it and the
model:

```python
from dataknobs_llm import create_llm_provider

# temperature is dropped (with a logged warning) — no 400
provider = create_llm_provider({
    "provider": "anthropic",
    "model": "claude-sonnet-5",
    "temperature": 0.3,
})
```

Because the family table can go stale, the rule is **config-overridable** — a
consumer can declare a new rejected param or withdraw a stale one at runtime,
without waiting for a dataknobs release, via `LLMConfig.constraints` (a loose
dict resolved at runtime, the same mechanism as `capabilities`):

```python
# Add a rejected param the built-in table doesn't know about yet:
create_llm_provider({
    "provider": "anthropic",
    "model": "claude-6-future",
    "constraints": {"rejected_params": ["temperature", "top_p"]},
})

# Withdraw a stale rule (send temperature to a Claude 5 model anyway):
create_llm_provider({
    "provider": "anthropic",
    "model": "claude-sonnet-5",
    "temperature": 0.3,
    "constraints": {"rejected_params": []},
})
```

The *merge* semantics differ from `capabilities`, deliberately: a `capabilities`
override **replaces** the detected list wholesale, whereas a `constraints`
override is **overlaid per field** — an absent override key keeps the
auto-detected value. So `{"accepts_inline_system": false}` leaves the detected
`rejected_params` in force rather than resetting the whole structure. (Within
the override, `rejected_params` itself is replaced by the list you supply — pass
`[]` to withdraw a stale rule, as above.)

Constraints resolve from the **per-call runtime config**, so a call that
overrides the model to a different family (`complete(..., config_overrides={"model": ...})`)
gets that family's rules — the drop reflects the model actually being sent, not
just the configured default.

The same surface carries `max_tokens_ceiling`. When a request's `max_tokens`
exceeds the model's ceiling, the provider **clamps it down to the ceiling and
logs a warning** — clamping *down* is always a valid request (asking for fewer
output tokens never 400s), so this pre-empts the output-truncation / 400 class
at source rather than recovering from it. The clamp (and the rejected-param
drop) apply in canonical config space at a shared base choke point
(`LLMProvider._apply_request_constraints`), so the **same** behavior serves both
Claude providers — the native **Anthropic** Messages API and **Bedrock**
Converse (Claude-on-Bedrock) — from one implementation. Non-Claude Bedrock
models (Llama, Mistral, Nova, Titan, Cohere, AI21) resolve their ceilings from
the bundled `bedrock_models.yaml` resource (see the Bedrock binding above); an
unlisted model resolves a permissive `None` ceiling.

The ceiling is **resolved dynamically**, in this precedence per model:

1. **Config override** — `LLMConfig.constraints={"max_tokens_ceiling": N}` always
   wins over any dynamically-resolved value.
2. **Live Models API** *(native Anthropic endpoint only)* — the Anthropic Models
   API reports each model's `max_tokens`. The provider caches it per process and
   refreshes it on a TTL (at most one `models.list()` per TTL per event loop,
   never per request; each poll independently timeout-bounded so a hung API never
   stalls the request path), so a ceiling that changes between releases is picked
   up without a dataknobs release. Bedrock has no Models API, so it resolves
   directly against the bundled resource below.
3. **Bundled fallback resource** — a maintained data file shipped with the
   package (`llm/providers/data/anthropic_model_limits.yaml`), used when the
   dynamic path has produced no value (no API key, offline, an API blip) and as
   the primary source on Bedrock. The dynamic cache and the resource share one
   family-matching rule (exact id, then longest family-substring in either
   direction), so a bare model alias resolves a dated key and vice versa. A
   known-good dynamic value is never degraded back to the resource on a transient
   failure.
4. **`None`** → permissive, `max_tokens` passes through untouched — identical to
   the pre-clamp default (which sends `1024`, well under any real ceiling, so the
   overwhelming majority of requests are byte-identical).

`initialize()` performs no network I/O; the ceiling is refreshed lazily at the
first request boundary (before the clamp), so the first completion already
clamps against fresh data.

```python
# Pin the ceiling explicitly — an over-ceiling max_tokens is clamped down (with
# a logged warning) instead of truncating or 400-ing. The override always wins
# over any dynamically-resolved value:
create_llm_provider({
    "provider": "anthropic",
    "model": "claude-sonnet-5",
    "max_tokens": 100_000,
    "constraints": {"max_tokens_ceiling": 8192},  # request clamped to 8192
})
```

Two provider `options` tune the dynamic path (both optional):

| Option | Default | Effect |
|--------|---------|--------|
| `model_limits_ttl` | `3600` | Seconds between Models-API refreshes — the freshness-vs-traffic knob. Near-zero re-fetches each call; large minimizes API traffic. |
| `model_limits_refresh_timeout` | `10` | Seconds a single Models-API refresh poll may run before it is abandoned (falling back to the cached/resource value). Bounds a hung control plane independently of the request `timeout`. |
| `model_limits_dynamic` | `true` | Set `false` to disable Models-API calls entirely (resource-only). |

A consumer that prefers to drive freshness on its own schedule can call
`await provider.refresh_model_metadata()` to force an immediate refresh
(`refresh_model_limits()`, its earlier name, does the same).

The bundled fallback resource is kept current with a maintainer tool that
reconciles it against the live API — `bin/update-model-limits.sh --check` reports
drift (a key-gated CI signal) and `--update` rewrites the file from live values.
Both are a clean no-op when `ANTHROPIC_API_KEY` is unset.

### Unified model-metadata substrate (`ModelProfile`)

Capabilities, request-shape rules, token ceilings, and pricing are all
*model-keyed facts* that go stale on each vendor release. Rather than each
provider hand-maintaining scattered literals for each, they resolve through one
substrate (`dataknobs_llm.llm.model_profile`): a single `ModelProfile` record
holding every facet, resolved by a `LayeredModelProfileResolver` that merges an
ordered list of sources **facet-by-facet, highest precedence first**.

| `ModelProfile` facet | Feeds |
|----------------------|-------|
| `context_window` | `ModelConstraints.max_input_tokens` |
| `max_output_tokens` | `ModelConstraints.max_tokens_ceiling` |
| `capabilities` | `get_capabilities()` |
| `rejected_params` | `ModelConstraints.rejected_params` (family rule) |
| `build` | `get_model_build()` (resolved by exact id only; see [Which build answered](#which-build-answered-get_model_build)) |
| `thinking` | `get_thinking()` (resolved by exact id only; see [A model's reasoning](#a-models-reasoning)) |
| `param_remaps`, `pricing`, `available`, `aliases` | (per-provider bindings) |

The merge is **override, not union**: for each facet the first source with a
non-`None` value wins, and no lower source can displace it. `None` means
"unknown"; a *present* value — including an empty `frozenset()` — means
"authoritatively known," so a config that pins `capabilities=frozenset()`
("this model has none") replaces a lower layer's guess. `AnthropicProvider`
composes its resolver as **config override → live Models-API cache → bundled
resource → heuristic**, so the ceiling facets resolve live-else-resource while
capabilities and the `temperature` rule come from the heuristic — all overridable
per facet.

The highest-precedence layer is `LLMConfig.model_profile_overrides`, a loose
mapping that lets a consumer supply or correct *any* facet without a dataknobs
release — either a flat facet mapping (applies to the configured model) or a
`{model_id: {facets}}` per-model mapping:

```python
create_llm_provider({
    "provider": "anthropic",
    "model": "claude-sonnet-5",
    # correct one facet; everything else still resolves normally
    "model_profile_overrides": {"max_output_tokens": 8192},
})
```

Sources implement the `ModelMetadataSource` protocol (a synchronous, I/O-free
`resolve(model) -> ModelProfile`; a live-backed source refreshes its cache
out-of-band). An in-house gateway or proxy registers its own source via the
consumer-extensible `model_metadata_sources` registry — no dataknobs release
required. This is the substrate every provider binds to as it is migrated onto
it.

For a facet a vendor serves **live**, the built-in `LiveApiSource`
(`from dataknobs_llm.llm import LiveApiSource`, alongside its sibling sources) is
the reusable live layer: construct it with an async `list_models()` and a
`(api_object) -> ModelProfile` extractor, and it carries the refresh machinery —
TTL-gated polling (a fresh cache is a no-op; at most one poll per TTL per event
loop), per-loop-locked dedup (concurrent cold-cache callers coalesce into one
poll), a bounded poll (`refresh_timeout`), and source-aware non-degradation (a
transient refresh failure leaves a known-good live value intact rather than
dropping to the bundled fallback). `resolve` reads the cache synchronously; the
provider drives `refresh_if_stale()` / `force_refresh()` from its async request
boundary. `AnthropicProvider` composes one bound to its Models-API listing to
source the two token ceilings; each provider owns its own instance (its own
cache). A vendor whose id space collides under the default substring
family-matcher (Ollama's `name:tag` ids) injects its own `match=(model, keys) ->
key | None` rule — the default is `match_family_key`, byte-identical for every
other adopter. The same `match=` seam is available on `ConfigOverrideSource`
(the config-override layer), so a provider whose **per-repo override map** keys
collide under substring matching injects an exact matcher there too —
HuggingFace does, for its prefix-sharing repo ids.

#### OpenAI binding

`OpenAIProvider` binds to the substrate with a **maintained-fallback** resolver —
**config override → bundled resource → heuristic**. There is no `LiveApiSource`:
OpenAI's Models API serves only model *ids* (no ceilings / capabilities /
pricing), so the bundled `openai_models.yaml` resource is the primary declarative
source, a corrected family heuristic backs unlisted models, and
`model_profile_overrides` wins per facet. The binding turns on capabilities for
current families the old substring lists missed (`gpt-5` / o-series tools, JSON,
vision), the `max_tokens` clamp + input budget (previously dead for OpenAI), and
two request-shape rules for the reasoning families: `rejected_params`
(`temperature` / `top_p` are dropped) and `param_remaps` — a **wire-level** rename
declared as data (`{"max_tokens": "max_completion_tokens"}`) applied after
`adapt_config` by the shared `LLMProvider._apply_param_remaps`. An unknown model
resolves an all-permissive profile, so it is shaped exactly as before.
`validate_model` still lists the Models API by default, but now honors a
`model_profile_overrides.available` pin first (via the shared
`ProfileDetectionMixin.validate_model`), so a consumer on a private gateway can
skip the round-trip — consistent with HuggingFace / Ollama / Bedrock.

```python
# max_tokens is renamed to max_completion_tokens and temperature is dropped —
# no 400 — for an o-series request; a gpt-4o request is clamped to its ceiling.
create_llm_provider({"provider": "openai", "model": "o1"})
```

#### Bedrock binding

Bedrock serves **two model populations** behind one provider, and the binding
sources a different slice of each. For **non-Claude** families (`amazon.nova-*`,
`amazon.titan-*`, `meta.llama*`, `mistral.*`, `cohere.*`, `ai21.*`) the bundled
`bedrock_models.yaml` resource carries the **full** profile — capabilities,
output/context ceilings, and pricing. For **Claude-on-Bedrock**
(`anthropic.claude-...`) it carries **only** the Bedrock-owned facets (`pricing`,
`available`); the capabilities, output ceiling, context window, and Claude-5
`temperature` rejection come from the **shared Claude sources** that the native
`AnthropicProvider` also composes — a Claude model's family facts are a property
of the model, not the endpoint, so they are never re-copied (no drift). The
resolver is **config override → bedrock resource → shared Claude ceiling → shared
Claude (Claude-only) capabilities → bedrock heuristic**, first-non-`None` per
facet.

The binding fixes vision detection for the multimodal non-Claude families the old
substring list missed (Nova lite/pro/premier, Llama-3.2 vision, Pixtral),
populates `max_input_tokens` for Bedrock (the input budget was previously dead),
wires `cost_usd` off the resolved per-Mtok `ModelPricing` on **both** the buffered
and streaming paths, and turns `validate_model` from a hardcoded prefix whitelist
into a data-sourced `available` read. A cross-region inference-profile id
(`us.`, `eu.`, `global.` and the rest) resolves the same family as its base id.

**Opt-in live availability.** By default `validate_model` makes **no**
control-plane call — `bedrock:ListFoundationModels` is a permission distinct from
`bedrock:InvokeModel`, so a live default would break least-privilege
inference-only roles. Set `options["model_availability_live"] = true` to validate
against the account's live `ListFoundationModels` catalog instead (a model absent
from the account resolves `False`); it reuses the substrate's TTL / per-loop-lock
refresh. Capabilities and ceilings stay maintained-resource regardless — the live
catalog serves availability + modalities, not ceilings.

```python
# Default: data-sourced availability, no control-plane call.
create_llm_provider({"provider": "bedrock", "model": "amazon.nova-pro-v1:0"})

# Opt in to live catalog validation (needs bedrock:ListFoundationModels):
create_llm_provider({
    "provider": "bedrock",
    "model": "anthropic.claude-3-5-sonnet-20240620-v1:0",
    "options": {"model_availability_live": True},
})
```

#### Ollama binding

Ollama is **local and live-first** — the only binding whose live source is the
*primary* layer. The Ollama server authoritatively reports each installed model's
capabilities and context window via `POST /api/show` (a `capabilities` array like
`["completion","tools","vision","embedding"]` plus
`model_info.<arch>.context_length`), so the provider composes a `LiveApiSource`
that walks `GET /api/tags` (the installed set) and enriches each model with
`/api/show`. The resolver is **config override → live `/api/show` cache →
name-based heuristic** — there is **no** bundled resource (Ollama's model space is
open-ended and user-pulled) and **no** pricing / output-ceiling layer (local/free,
and `num_predict: -1` means unlimited output — no ceiling to clamp).

The binding replaces the hardcoded capability-substring lists that rotted each
release: modern families the old lists missed (`llama4`, `gpt-oss`, `qwen3`, …)
are now tool/vision-detected from the server's own report, `max_input_tokens` is
populated from the reported context window (previously dead for Ollama), or from
`options["num_ctx"]` where that is smaller (see
[Ollama: `num_ctx`](#ollama-num_ctx)), and
`validate_model` reads the resolved `available` facet (installed → `True`;
not-installed / unreachable → `False`), force-refreshing the live cache first so
a model pulled since the last request is seen immediately (an authoritative
liveness check, not a value that can lag by up to the metadata TTL). A dedicated
embedding model resolves an `EMBEDDINGS`-only set, and only an embedding model
claims `EMBEDDINGS`: `/api/embed` answers a completion model with a 501
(measured on Ollama 0.33.2), where the older `/api/embeddings` accepted one.
The name-based heuristic is
the graceful-degradation fallback for older servers that predate the
`capabilities` field — or any server reporting no usable capability array (an
empty or all-unrecognized report degrades to the heuristic rather than resolving
the model to zero capabilities).

Because Ollama ids are `name:tag` (e.g. `llama3.1:8b`), the live source is
constructed with a `name:tag`-aware `match=` matcher — the default substring
matcher would false-resolve `nomic-embed-text` to `nomic-embed-text-v2-moe:latest`
(a substring collision). The live cache is tunable via `options`
(`model_metadata_live` to disable, `model_metadata_ttl`,
`model_metadata_refresh_timeout`). Ollama sources no pricing of its own, but a
consumer can still model private GPU cost through
`model_profile_overrides.pricing`, which lights up `get_pricing` / `estimate_cost`.

A bare name is read as Ollama itself reads it: `gemma3` is `gemma3:latest` when
that is installed, so `initialize()` binds the provider to it (and rewrites
`config.model` to the tagged id). With no `:latest` installed, a bare name binds
to another installed tag of the same model, the first the server lists.

```python
# Capabilities + context window come live from the local server; a bare name
# (llama3.1) resolves its installed :latest tag, else another installed tag (llama3.1:8b).
create_llm_provider({"provider": "ollama", "model": "llama3.1"})

# Model private GPU cost (Ollama serves no pricing of its own):
create_llm_provider({
    "provider": "ollama",
    "model": "llama3.1:8b",
    "model_profile_overrides": {"pricing": {"input_per_mtok": 0.0, "output_per_mtok": 0.0}},
})
```

#### HuggingFace binding

HuggingFace is **heuristic-primary + override-rich** — the leanest binding, and
the last provider migrated off the inline capability substring lists. Its model
space is millions of community repos with no vendor catalog, and the serverless
Inference API serves no offered-set / ceiling / pricing endpoint, so there is
**no live source and no bundled resource**: the resolver is just **config
override → repo-name capability heuristic**. Every non-capability facet
(context window, rejected params, param remaps, pricing, availability) is `None`
from the heuristic and lit up **only** by `model_profile_overrides` — exactly
right for a provider whose "catalog" is whatever repo the consumer points at.

The corrected heuristic classifies from the repo name and emits the complete
capability set: `TEXT_GENERATION` always; `EMBEDDINGS` for a name that
`is_embedding_model_name()` reads as an embedding model (`embed`,
`sentence-transformers/`, `feature-extraction`, `paraphrase-multilingual`, and
the `minilm` / `bge` / `gte` / `e5` / `instructor` family markers; the Ollama
heuristic uses the same function), **excluding** cross-encoder rerankers (any embed-marker match is dropped when the repo also carries a
`reranker` token — a reranker is not an embedding model); `CHAT` for a `chat` /
`instruct` / `conversational` **substring**, so fused real-world names such as
`chatglm3` and `openchat` keep resolving `CHAT`. The embedding-family name markers
(`minilm` / `bge` / `gte` / `e5` / `instructor`) are matched at token boundaries
(so a short marker like `e5` does not fire inside an unrelated `phase5` run),
while the longer descriptive markers (`embed`, `sentence-transformers/`,
`feature-extraction`, `paraphrase-multilingual`) match as substrings. `EMBEDDINGS` and `CHAT` are **structurally
disjoint** — an embedding repo never also resolves `CHAT` (the Inference API
serves a repo as one task), a property guaranteed by the logic (embed is resolved
first and suppresses chat), not merely by the tested names. That embed-first
ordering also neutralizes the `instruct` ⇄ `instructor` collision: `instructor`
is an embed token, resolved before the chat substring is ever checked. It deliberately asserts **no** `STREAMING` (HF's `stream_complete` is a
simulated single yield, not real token streaming) and **no** `FUNCTION_CALLING`
(the Inference API rejects tools); `VISION` / `CODE` / `JSON_MODE` are declared per
repo via `model_profile_overrides.capabilities`.

The binding also replaces the hardcoded `max_new_tokens=100` output default with
a named constant routed through the shared request-shaping choke point (a
consumer's `constraints.rejected_params` / `param_remaps` are now honored — a
byte-identical no-op otherwise), and `validate_model` keeps its authoritative
`GET {base}/{model}` liveness probe but honors a `model_profile_overrides.available`
pin (a private-gateway / TGI consumer that knows its model is live and wants to
skip the probe). That pin-honoring is the shared `ProfileDetectionMixin.validate_model`
behavior: a substrate-bound provider whose profile has no source populating
`available` (HuggingFace, OpenAI) inherits it and overrides only the network probe
(`_probe_model_available`); a provider whose profile resolves `available` from a
live / resource source (Ollama, Bedrock) reads the facet directly. HuggingFace
sources no pricing of its own, but a consumer can model private-endpoint cost
through `model_profile_overrides.pricing`, which lights up `get_pricing` /
`estimate_cost`.

Because HuggingFace repo ids are exact strings that share prefixes
(`meta-llama/Llama-3.1-8B` is a substring of `meta-llama/Llama-3.1-8B-Instruct`),
the config-override source is constructed with the same injectable `match=` seam
the Ollama live source uses — here an **exact repo-id matcher** — so a per-repo
override map does not resolve a base repo to a prefix-sharing variant's override.
The `match=` argument on `ConfigOverrideSource` defaults to `match_family_key`
(byte-identical for every other provider); only HuggingFace opts into exact
matching.

```python
# Repo-name heuristic: an instruct repo resolves {TEXT_GENERATION, CHAT};
# a sentence-transformers repo resolves {TEXT_GENERATION, EMBEDDINGS}.
create_llm_provider({"provider": "huggingface", "model": "mistralai/Mistral-7B-Instruct-v0.2"})

# Declare per-repo facts the heuristic cannot know (context window, vision,
# private-endpoint pricing, a live-availability short-circuit):
create_llm_provider({
    "provider": "huggingface",
    "model": "llava-hf/llava-1.5-7b-hf",
    "model_profile_overrides": {
        "capabilities": ["text_generation", "chat", "vision"],
        "context_window": 4096,
        "available": True,
    },
})
```

> **Deferred — the live Hub source.** HuggingFace's authoritative live signal is
> a **per-model** Hub lookup (`GET huggingface.co/api/models/{id}` →
> `pipeline_tag` / `tags` / `config.max_position_embeddings`), a fundamentally
> different shape from the walker-based `LiveApiSource` (per-model on-demand
> fetch, not list-all-and-cache) on a second host. It is a captured follow-up
> awaiting its own design pass; today per-repo facts come from
> `model_profile_overrides`.

#### Pricing (`get_pricing` / `estimate_cost`)

Pricing is unified on `ModelPricing` (per-million-token) and reachable through the
provider without touching its resolver. `provider.get_pricing(model=None)` reads
the resolved profile's `pricing` facet (the **facts** accessor, symmetric with
`get_constraints`); `provider.estimate_cost(response, model=None)` is the one-call
**convenience** that resolves pricing and computes the cost via the
provider-agnostic `CostCalculator`. For costing a stored/replayed response
offline, call `CostCalculator.calculate_cost(response, pricing=...)` directly with
a `ModelPricing`; passing no `pricing` falls back to a small built-in table.

```python
llm = create_llm_provider({"provider": "openai", "model": "gpt-4o"})
cost = llm.estimate_cost(response)          # resolves gpt-4o pricing, then computes
price = llm.get_pricing("gpt-4o-mini")      # ModelPricing (facts only)
```

#### Which build answered (`get_model_build`)

A model's name is not its identity: the same name is re-pulled, re-quantized and
re-tagged. A caller recording what answered (an evaluation run, an audit log,
vectors stored beside the model that made them) reads the profile's `build`
facet, a `ModelBuild` (`from dataknobs_llm.llm import ModelBuild`):

| Field | Ollama source (`/api/tags`) |
|-------|-----------------------------|
| `digest` | `digest`, which changes on a re-pull |
| `family` | `details.family` |
| `parameter_size` | `details.parameter_size`, as reported (`"3.2B"`) |
| `quantization` | `details.quantization_level` |
| `format` | `details.format` |
| `size_bytes` | `size` |
| `remote_host`, `remote_model` | the same names: where a cloud model's requests are forwarded, and its name there |

Each field is `None` when the server omits it. `details.parent_model` is not
recorded: for a model created from a local file it is that file's path on the
serving machine.

Read it after a refresh, in two calls. The value is as fresh as the last refresh
and no fresher, so a model re-pulled since then reports its old build until the
next one:

```python
await provider.refresh_model_metadata()   # re-reads every live source, ignoring the TTL
build = provider.get_model_build()        # ModelBuild | None; pass a model id for another model
```

| Provider | `get_model_build()` |
|----------|---------------------|
| Ollama | the listed model's build, from `/api/tags` |
| OpenAI, Anthropic, Bedrock, HuggingFace | `None`: none reports a build outside a response, where `LLMResponse.model` names the snapshot that answered |
| any, with a pinned override | the pinned build |

`refresh_model_metadata()` is on every provider. It polls Ollama's
`/api/tags`, `/api/show` and `/api/version`, Anthropic's Models API, and Bedrock's account
catalog when `options["model_availability_live"]` is set; a provider with no
live source does nothing. It never raises: a failed poll leaves the last known
values in place.

**A build is resolved by exact id, never by family.** The other facets may come
from a sibling: a request for an uninstalled `llama3.1:405b` takes the installed
`llama3.1:8b`'s capabilities and window, and a bare alias takes a dated
snapshot's ceilings. A sibling's build would be a false statement of which
artifact answered, so `get_model_build("llama3.1:405b")` is `None` there. "Exact"
compares canonical ids: for Ollama, `gemma3` and `gemma3:latest` are the same
model. The set of facets resolved this way is
`dataknobs_llm.llm.model_profile.EXACT_MATCH_FACETS`, and each built-in source
(`ConfigOverrideSource`, `BundledResourceSource`, `LiveApiSource`) takes a
`canonical_id=` argument to say what "exact" means for a vendor's ids.

**A pinned build outranks the live one.** `model_profile_overrides` may pin a
build for a provider that cannot report one (a hosted model whose snapshot you
fix, a HuggingFace endpoint). Pinning one on Ollama replaces what the server
reports, as every override does for its facet:

```python
create_llm_provider({
    "provider": "openai",
    "model": "gpt-4o-2024-08-06",
    "model_profile_overrides": {"build": {"digest": "gpt-4o-2024-08-06"}},
})
```

In a per-model override map, a build is pinned under the model's own id. An
entry keyed by family, such as `{"gpt-4o": {"build": ...}}`, still lends its
other facets to `gpt-4o-2024-08-06`, but not its build.

A wrapping provider (`CachingEmbedProvider`, `CapturingProvider`, and the
synchronous adapter `create_llm_provider(..., is_async=False)` returns) answers
`get_capabilities`, `get_constraints`, `get_pricing`, `get_model_build`,
`get_thinking`, `get_server_info` and `get_route` with what the provider it wraps
answers, and `refresh_model_metadata()` refreshes that provider.

#### Which server answered, and where the text goes (`get_server_info`, `get_route`)

`get_server_info()` says which server a provider sends its requests to, as a
`ServerInfo` (`from dataknobs_llm.llm import ServerInfo`). `get_route()` lists
every host a request for a model reaches, in order, since the first server may
pass it on:

```python
await provider.refresh_model_metadata()   # reads Ollama's listing and version
server = provider.get_server_info()       # ServerInfo | None
route = provider.get_route()              # ("localhost",), or None; pass a model id for another model
```

| Provider | `get_server_info()` | `get_route()` |
|----------|---------------------|---------------|
| Ollama | its address, and its `version` from `/api/version` | the server, then the host a cloud model is forwarded to |
| OpenAI, Anthropic | the SDK client's address; `None` before `initialize()` | that host |
| Bedrock | the AWS client's endpoint and `region`; `None` before `initialize()` | the endpoint, then `bedrock-runtime.*.amazonaws.com` when another AWS region may serve the model |
| HuggingFace | its address | that host |
| Echo | `kind="echo"` alone | `("local",)`: it answers in process |

`ServerInfo` has `kind` (the API spoken: an OpenAI-compatible server is
`"openai"`), `endpoint`, `host`, `version` and `region`, each but `kind` `None`
when unknown. The address is the one in use rather than the one configured: the
OpenAI, Anthropic and AWS clients each read an endpoint from the environment when
the configuration names none. `endpoint` has any user name, password, query and
fragment removed, so the record can be stored. Its path is kept: if a gateway
puts a key there, remove it before storing.

**`None` means unknown, never "it stays here".** Ollama's route is `None` until
the model is in the server's listing: before the first refresh, after one that
failed, with `options["model_metadata_live"]` set to `False`, or for a model the
server does not list. It is also `None` for a cloud name (`:cloud`, or a tag
ending `-cloud`) listed without a host, since Ollama forwards by the name. The
listing is as old as the last refresh, so refresh before relying on it. A host containing `*` is a pattern, and which host matching it answered
is not known.

**An Ollama model can run elsewhere.** A server lists cloud models beside the ones
it runs, and forwards their requests. The build says so (`remote_host`,
`remote_model`), and so does a reply the server says it forwarded, in
`metadata["remote_host"]` and `metadata["remote_model"]`, buffered and on a
stream's final chunk. A reply without them is not proof that the server answered
itself: for a cloud name, Ollama may pass the cloud's reply on as it came. The
route reads the server's listing even when `model_profile_overrides` pins a
`build`.

**A Bedrock model can run in another region.** That is what a cross-region
inference profile is for (`us.anthropic...`, `global.anthropic...`). AWS says not
to infer the regions from the id's prefix, so the route says only that it may be
any. An application inference profile, a prompt router, an id naming no vendor and
a dotted id starting with an unfamiliar name are reported the same way, since the
id does not say what it stands for.

**What cannot be seen from here:** a network proxy, an HTTP redirect, and a gateway
that forwards a request without saying so.

A custom provider implements `_detect_server_info()`, and `_detect_route(config)`
if its server passes requests on. The base `_detect_route` answers the server's
host, and a provider that implements neither answers `None` to both.

#### Keeping text within a boundary (`allowed_destinations`)

`allowed_destinations` names the only hosts a provider may send text to. Every
host on a request's route (`get_route()`) must be covered, or the request is
refused with `DestinationNotAllowedError` before anything is sent:

```python
from dataknobs_llm import DestinationNotAllowedError, create_llm_provider

llm = create_llm_provider({
    "provider": "ollama",
    "model": "qwen3:8b",
    "allowed_destinations": ["local"],
})

try:
    reply = await llm.complete("Summarize this record.")
except DestinationNotAllowedError as exc:
    exc.model, exc.destination, exc.sent    # destination is None if it is not known
```

| Entry | Covers |
|-------|--------|
| `"local"` | this machine: an answer made in process, `localhost`, `127.0.0.0/8`, `::1` |
| `"ollama.internal.example.com"`, `"10.2.3.4"` | that host or address |
| `"*.internal.example.com"` | any host under it, but not `internal.example.com` itself |
| `"bedrock-runtime.*.amazonaws.com"` | a `*` further in stands for one label |
| `"10.0.0.0/8"` | a host written as an address in the range |

An Ollama server in a private network, and one Bedrock region:

```python
{"provider": "ollama", "model": "qwen3:8b",
 "api_base": "http://10.2.3.4:11434",
 "allowed_destinations": ["10.0.0.0/8"]}

{"provider": "bedrock", "model": "amazon.nova-lite-v1:0",
 "options": {"region_name": "us-east-1"},
 "allowed_destinations": ["bedrock-runtime.us-east-1.amazonaws.com"]}
```

- **Unset is no limit.** An empty list, a bare string, a URL, a host with a port
  and `"*"` are refused when the config is built, and so is a misspelt key
  ([above](#a-key-that-is-not-a-setting-is-refused)).
- **A name is compared as written and never looked up.** `"10.0.0.0/8"` does not
  cover a host name that resolves into it, and `"local"` does not cover
  `host.docker.internal`.
- **A route that is not known is refused.** For Ollama that is a model the server
  does not list, or a listing that could not be read. The provider reads the
  listing again first, at most every 30 seconds while it can be read, so a model
  just pulled may be refused for that long; `refresh_model_metadata()` reads it
  now. With `options["model_metadata_live"]` set to `False`, every Ollama request
  is refused.
- **A Bedrock model that another region may serve** needs an entry covering every
  region, `"bedrock-runtime.*.amazonaws.com"` or `"*.amazonaws.com"`.
- **`initialize()` refuses a server that is not allowed,** so a hosted provider
  outside the limit does not start.
- **Redirects are not followed** while a limit is set, since the client would send
  the text again to a host nothing checked. Ollama and HuggingFace raise
  `DestinationNotAllowedError`; OpenAI, Anthropic and Bedrock report the redirect
  as an `OperationError`. Bedrock needs an `aiobotocore` that accepts an
  `http_session_cls`, and raises `ConfigurationError` with one that does not.
- **Set it when the provider is built.** A limit put on `provider.config` after
  `initialize()` is checked at each request, but except for Bedrock the client
  made without it still follows redirects.
- **Bedrock is checked again as each request is sent.** Its client reads the
  endpoint and region from the environment for every call, so a change there after
  `initialize()` is refused too, unless the new host is allowed.
- **No call can widen it.** `allowed_destinations` is refused in `config_overrides`
  and as a keyword, and a preset that carries it changes nothing.
- **The limit is one provider's.** Give each its own: the chat model, the embedder,
  an extractor, a workflow step. A provider you build and hand to something else
  keeps its own limit: one set beside it, such as on an `AsyncLLMResource` given an
  `async_provider`, is not applied.

A reply is checked too: if an Ollama server says it passed the request to a host
outside the list, the provider logs an `ERROR` and raises with `exc.sent` set to
`True` instead of returning the reply. The text has left by then.

`DestinationNotAllowedError` is an `OperationError`, not a `ValidationError`: its
message names hosts, so it is for the operator rather than the end user.

**This is a check on what the provider knows, not a firewall.** It does not see a
network proxy, a gateway that forwards a request without saying so, or what a
vendor does with the text once it arrives, such as a Bedrock guardrail with its
own cross-region profile. Where the limit must hold regardless, enforce it on the
network as well.

A custom provider is refused at construction when a limit is set, unless it
declares that it checks. To support one, set `enforces_allowed_destinations = True`,
`await self._check_start()` in `initialize()`, and `await self._check_route(model)`
just before each request it sends. A subclass of a built-in provider that overrides
`initialize`, `complete`, `stream_complete` or `embed` is refused in the same way
until it sets `enforces_allowed_destinations = True` itself.

#### A model's reasoning

A reasoning model returns two texts: what it worked through, and its answer.
`content` is the answer alone, and the reasoning is at `metadata["thinking"]`:

| Provider | Reads the reasoning from | Turned on by |
|----------|--------------------------|--------------|
| Ollama | the message's `thinking`, or a `<think>` block left in the answer | the model's default, or `options["think"]` |
| Anthropic | `thinking` blocks | a `thinking={...}` keyword on the call |
| Bedrock | `reasoningContent` blocks | an `additionalModelRequestFields={...}` keyword on the call |
| OpenAI-compatible servers | the message's `reasoning` or `reasoning_content` | the server |

OpenAI's own Chat Completions API returns no reasoning text. Anthropic and
Bedrock may send some of it encrypted: `metadata["thinking_redacted"]` is then
`True`, and the encrypted content is not kept. Neither key is present when the
model sent no reasoning.

A stream carries the reasoning in pieces, each in `chunk.metadata["thinking"]`
with an empty `delta`, and its final chunk has the whole:

```python
async for chunk in provider.stream_complete(messages):
    if chunk.is_final:
        reasoning = chunk.metadata.get("thinking")       # all of it
    elif "thinking" in chunk.metadata:
        show_reasoning(chunk.metadata["thinking"])       # one piece
    else:
        show_answer(chunk.delta)
```

A reply that spent its tokens reasoning and answered nothing is flagged
`metadata["thinking_only"]`, buffered or streamed. A `<think>` block left in a
streamed answer is delivered in the deltas as it arrives, since it is recognised
only once the answer is whole; the final chunk still reports its text.
`EchoProvider` streams a scripted response's `metadata["thinking"]` the same way,
so a caller that shows reasoning can be tested without a model.

**Whether a model reasons, and how to control it.** Many models reason unless
told not to, which costs output tokens. `get_thinking()` returns the profile's
`thinking` facet, a `ModelThinking` (`from dataknobs_llm.llm import
ModelThinking`):

```python
await provider.refresh_model_metadata()
thinking = provider.get_thinking()     # ModelThinking | None; pass a model id for another model
thinking.values                        # (False, True): what the control takes
thinking.default                       # True: it reasons when nothing is sent
```

`values` of `(False,)` is a model that does not reason, and one without `False`
is a model whose reasoning cannot be turned off. Ollama reports both fields from
`/api/show`; where the server describes a model only by its capabilities, one
without `thinking` is `ModelThinking(values=(False,), default=False)` and one with
it has both fields `None`. Every other provider answers `None` unless
`model_profile_overrides` pins a `thinking` entry. Like a build, it is resolved by
exact id only. `ModelCapability.THINKING` is in `get_capabilities()` for a model
whose Ollama server reports it. The hosted providers do not declare it yet, and
the name-based fallback never does: `qwen3` reasons and `qwen3-coder` does not.

**Ollama's `options["think"]`** is `True`, `False` or the name of a level
(`"low"`), and is sent as given. Anything else, a quoted `"false"` included,
raises `ValidationError` when the provider is built. A value the model is known
not to take raises `ValidationError` before the request, naming what it takes:

| `think` | Refused when |
|---------|--------------|
| `False` | never. A model that cannot stop reasoning reasons at its lowest level |
| `True` | the model does not reason. One that reasons by level takes it too |
| a level | the model does not have it. The server would run the default level without saying so |

A model whose controls are unknown (its metadata was not read, or
`options["model_metadata_live"]` is `False`) is not refused: the value is sent, and
the server decides.

### Vendor-error translation (all providers)

Every provider translates raw vendor transport errors into
`dataknobs_common.exceptions` types, so a consumer catches by a dataknobs type
without importing a vendor SDK (the original error is preserved on `__cause__`):

| Vendor error | dataknobs exception |
|--------------|---------------------|
| 400 (or a status the provider declares) — context-window overflow | `ContextLengthExceededError` (a `ValidationError` subclass) |
| 400 (other bad request) | `ValidationError` |
| 429 (rate limit) | `RateLimitError` (with `retry_after` when the vendor exposes it) |
| 401 / 403 (auth) | `OperationError` |
| other status / connection / timeout | `OperationError` |

A **context-window overflow** — the request's input exceeded the model's
maximum context length — is a 400, so it is a `ValidationError`; the translator
raises the narrower `ContextLengthExceededError` (`from dataknobs_llm.exceptions
import ContextLengthExceededError`) for it. Because that type *is a*
`ValidationError`, an existing `except ValidationError` keeps matching — catch
the narrower type only when you want to react to overflow specifically (compact
history and retry, switch to a larger-context model, or surface a distinct
message). Detection is a machine `code` (OpenAI) or a conservative marker in the
vendor's own text (all vendors), and stays deliberately narrow — an unrelated 400 (a
rejected sampling parameter, a malformed request) remains a plain
`ValidationError`.

Ollama is the one vendor that reports an overflow on another status: its
embedding endpoint answers an over-long text with a **400**, or a **413** when the
text fits the model's trained window but not the server's micro-batch, with the
same body (`the input length exceeds the context length`; Ollama 0.40.11), so
`OllamaProvider.embed()` raises `ContextLengthExceededError` for either. A 413
alone is not enough — the marker decides, so one without it stays an
`OperationError`. Its chat endpoint refuses a prompt longer than the window
with a 400 that states both counts (see
[A prompt longer than the window](#a-prompt-longer-than-the-window)). If you catch `OperationError` around
`embed()` to handle an over-long text, catch `ContextLengthExceededError` (or
`ValidationError`) instead.

This is uniform across Anthropic, OpenAI, Ollama, HuggingFace, and Bedrock: the
status→type policy lives once on `LLMProvider._dataknobs_error_for_status`, and
each provider adds only a small SDK-specific extractor — the Anthropic / OpenAI
`APIError` subtree, aiohttp's `ClientResponseError` for Ollama / HuggingFace, and
botocore's nested `ClientError` status for Bedrock (whose throttling *codes*
`ThrottlingException` / `TooManyRequestsException` also map to `429`). It covers
every request entry point — `complete`, `stream_complete`, and `embed`.
For the streaming path a vendor error is translated
whether it surfaces at stream *creation* or partway through *iteration* (both
run through the shared `_call_api` / `_iter_translated` choke points), so a
mid-stream rate limit or dropped connection is a dataknobs exception too. A
non-vendor exception (a bug in caller code) propagates unchanged rather than
being masked as an API error. When a `429` carries a `Retry-After` header,
`retry_after` is parsed from either form the RFC permits — a number of seconds
or an HTTP-date (converted to seconds-from-now).

Domain-specific errors are raised *ahead of* the translator and never flattened:
Ollama's / HuggingFace's `ToolsNotSupportedError` (a model that cannot do tool
calling) stays a `ToolsNotSupportedError`, not a generic `ValidationError`.

**Migrating from raw vendor `except` blocks.** If you previously caught a raw
vendor type around a provider call (`except openai.RateLimitError`, `except
aiohttp.ClientResponseError`, `except botocore.exceptions.ClientError`), switch
to the dataknobs type (`except RateLimitError` / `except OperationError` from
`dataknobs_common.exceptions`); the raw error is still reachable on `__cause__`.

**What the message says, and what it doesn't.** A translated error's message is
built from the provider family and the status — `"openai API error (HTTP 400)"`,
or `"ollama API error"` when the failure carried no status; a context-window
overflow adds `": request exceeds the model's context window"`, the one 400
worth distinguishing in the text because the caller can act on it. It
deliberately does
**not** include the vendor's own rendering, because two of the types above are
rendered *with their message shown* at an HTTP boundary (`ValidationError` at
422 and `RateLimitError` at 429 under the `dataknobs-bots` API layer's default
policy), and a vendor rendering is not ours to disclose: `aiohttp` renders the
endpoint URL, and the OpenAI and Anthropic SDKs relay the response body
verbatim. The rendering is not lost — it is on `__cause__`, so
`raise ... from exc` chaining puts it in any traceback, and the bots API layer
appends it to the log line it writes for the errors it maps to a status — which
is the path a translated error takes. (The `HTTPException` and catch-all
handlers write no `cause=` field; they are not what these errors reach.)

The family key comes from `provider.provider_name`, so a gateway that declares
its own key reports that key here too. If you write your own provider, note that
`_dataknobs_error_for_status(status, detail, ...)` takes the vendor rendering as
*classification* material only — it decides context-window overflow from it and
then discards it. You cannot set the message, which is the point: a provider
this package has never seen inherits the same guarantee. If your vendor reports
an overflow on a status other than 400, declare it on the class — for a vendor
that answers one with a 500, `_context_length_statuses = frozenset({400, 500})`
— and the shared gate reads those statuses for a marker too; the default is
`{400}`, because a 5xx is otherwise the server's own failure and is retried as
one.

#### Anthropic 400-retry safety net

As a safety net for a **model family the constraint table doesn't know yet**, the
`AnthropicProvider` recovers an "unsupported sampling parameter" 400 once: the
offending param is dropped, the request retried, a warning logged, and the
discovery memoized for the process so subsequent requests to that model drop it
up front (≤1 wasted round-trip per model). Declaring the param in `constraints`
pre-empts even that first round-trip.

## Tool-call arguments

Providers disagree about the wire form of a tool call's arguments: OpenAI sends
a JSON-encoded string, the Claude family and Ollama send an object, and a model
can emit the other one. Every provider builds its tool calls through the same
shared adapter helper, so a `ToolCall` that came from a provider carries
`parameters` as a mapping, ready to splat:

```python
response = await llm.complete("...", tools=my_tools)
for call in response.tool_calls or []:
    result = await registry.get_tool(call.name).execute(**call.parameters)
```

Arguments that are absent or empty become `{}` — what a tool taking none is
called with. Arguments that are **present but cannot be read** as a JSON object
raise `ValidationError` at the parse, naming the tool:

```python
try:
    response = await llm.complete("...", tools=my_tools)
except ValidationError:
    # The model emitted arguments that are not a JSON object. Retry, or
    # surface the failure — the tool cannot be called with what it sent.
    ...
```

Raising reports the unusable call where it is parsed. The alternative —
substituting `{}` — executes the tool with no arguments at all, which is
indistinguishable from a tool that legitimately takes none, and surfaces as a
puzzling result rather than an error.

The same normalization runs when a call is read back rather than parsed:
`ToolCall.from_dict` — and so `LLMMessage.from_dict` and conversation storage —
applies it too, and `ToolCall.__post_init__` closes the third route — a call a
consumer assembles itself, which reaches neither. The declared mapping is
therefore true of every `ToolCall` however it was built, rather than of the ones
this package happened to construct. A stored call whose arguments cannot be read
raises at the load, and `ConversationNode.from_dict` names the node in the
message and in `context["node_id"]`. There is no option to skip it: a caller
that wants the record exactly as written already has it, in the dictionary
being loaded.


<!-- --8<-- [start:per-call-kwargs] -->
## Per-call settings: honoured or refused, never ignored

A setting given to a provider means one thing on every provider: it is applied,
or it is refused by name. None is dropped without a word.

### Keyword arguments to `complete` and `stream_complete`

Keyword arguments to `complete()` and `stream_complete()` are read in one of
two ways:

- **A config field** (`temperature`, `max_tokens`, `top_p`, `stop_sequences`,
  `seed`, `presence_penalty`, `frequency_penalty`, `user_id`, `options`,
  `preset`, …) is a per-call override, exactly as if it were in
  `config_overrides`. It is validated and applied, and the provider's own
  adapter turns it into the vendor's wire form: Bedrock's `inferenceConfig`,
  Ollama's `options`, Anthropic's top-level fields. `response_format` is the config field when it is a string, which
  must be `"text"` or `"json"` (any other raises `ValidationError`); a vendor
  dictionary is sent as it is.
- **Anything else** must be a parameter the vendor's request takes and the
  provider does not already build, such as OpenAI's `n`, Anthropic's
  `metadata`, Bedrock's `additionalModelRequestFields` or Ollama's
  `keep_alive`. The provider reads its list from the vendor's SDK (OpenAI,
  Anthropic) or service model (Bedrock), so a parameter the SDK adds is
  accepted with no change here. A name that is not on the list raises
  `ValidationError` naming it and what can be sent, before any request. A
  vendor's name for a config field, such as OpenAI's `stop` and `user` or
  Ollama's `num_predict`, is refused naming the field to use
  (`stop_sequences`, `user_id`, `max_tokens`). A config field that is set only
  when the provider is built, such as `system_prompt` (or Anthropic's `system`,
  its vendor name), is refused as one, with the per-call route where there is
  one: for a system prompt, a message with role `system`. A raw vendor payload (OpenAI's
  and Anthropic's `extra_body`, Bedrock's `additionalModelRequestFields`) may
  add request fields, but not one the provider builds (`temperature`,
  `max_tokens`, …) or the SDK takes as an argument.

Not every provider can send every generation setting. Each declares the ones
its requests carry as `sent_config_fields`, out of `GENERATION_FIELDS`
(`dataknobs_llm.llm.base`):

| Provider | Sends |
|---|---|
| OpenAI, Echo | all of them |
| Ollama | `temperature`, `max_tokens`, `top_p`, `stop_sequences`, `seed`, `presence_penalty`, `frequency_penalty` |
| Anthropic, Bedrock | `temperature`, `max_tokens`, `top_p`, `stop_sequences` |
| HuggingFace | `temperature`, `max_tokens`, `top_p` |

One given for a call, as a keyword, in `config_overrides` or through a preset,
that the provider does not send raises `ValidationError` naming it. One set in
the provider's configuration is logged once, as a warning, when the provider is
built, so a configuration shared by several providers still builds each.
`response_format` is outside this check: a provider without a JSON mode takes it
as a request it may not honour. A consumer provider that declares nothing is
taken to send them all.

```python
# A config field: applied the same way on every provider.
await llm.complete(messages, temperature=0.2, max_tokens=256)

# A vendor parameter: sent as given.
await llm.complete(messages, n=2)                           # OpenAI
await llm.complete(messages, keep_alive="10m")              # Ollama

# A misspelling is refused, not silently sent or dropped.
await llm.complete(messages, temprature=0.2)                # ValidationError

# So is a setting the provider cannot send.
await bedrock_llm.complete(messages, seed=42)               # ValidationError
```

Giving one field both as a keyword and in `config_overrides` with different
values raises `ValidationError`; the same value twice is accepted.

HuggingFace and Echo take no vendor parameters, so on them every keyword must
be a config field. Echo applies the same check as the others, so a test against
Echo refuses what production would.

### Provider `options`

`LLMConfig.options` carries settings that belong to one provider. Each provider
declares the keys it reads as `option_keys`, and
`option_key_readers()` (`dataknobs_llm.llm.providers`) maps every declared key
to the providers that read it.

#### Ollama runtime options

Ollama's provider forwards these keys to the server's request `options`, from
the configuration or a call's `options` override:

`main_gpu`, `min_p`, `num_batch`, `num_gpu`, `num_keep`, `num_thread`,
`repeat_last_n`, `repeat_penalty`, `top_k`, `typical_p`, `use_mmap`, and
`num_ctx` (see [Ollama: `num_ctx`](#ollama-num_ctx)). `think` is sent too, beside
the request's `options` (see [A model's reasoning](#a-models-reasoning)).

```python
config = LLMConfig(
    provider="ollama",
    model="llama3.2:3b",
    temperature=0.3,
    options={"top_k": 40, "repeat_penalty": 1.1},
)
```

An option Ollama's server does not recognise is answered as if it were
absent, so the provider checks names itself, when it is built and when a call
overrides `options`, and refuses with `ValidationError`:

- **A name with an `LLMConfig` field** (`temperature`, `top_p`, `seed`,
  `num_predict`, `stop`, `presence_penalty`, `frequency_penalty`) is refused
  with the field to set instead (`num_predict` is `max_tokens`, `stop` is
  `stop_sequences`), so one setting has one place.
- **A name no provider reads** is refused with the closest known name.
  `mirostat`, `mirostat_tau` and `mirostat_eta` are among them: the Ollama
  server the list was measured against (0.40.11) does not recognise them.
- **A key another provider reads** (one shared configuration serving several
  providers) is accepted and logged once, at INFO.

A value of the wrong type, which the server answers with an error, raises
`ValidationError` too.
<!-- --8<-- [end:per-call-kwargs] -->

<!-- --8<-- [start:prompt-overflow] -->
## A prompt longer than the window

What a chat request (`complete` / `stream_complete`) does with a prompt longer
than the model's window is `prompt_overflow`'s to say, and the default is to
**refuse** it:

| `prompt_overflow` | A prompt longer than the window |
|---|---|
| `"refuse"` (default) | raises `ContextLengthExceededError`, a `ValidationError` subclass, before any reply |
| `"truncate"` | is cut by the provider, answered, and reported |

```python
from dataknobs_llm import LLMConfig
from dataknobs_llm.llm.providers import create_llm_provider

# Ask for a window large enough for the conversation:
llm = create_llm_provider(
    LLMConfig(provider="ollama", model="llama3.2:3b", options={"num_ctx": 8192})
)

# Or let the provider cut an over-long prompt, for the whole config ...
cutting = create_llm_provider(
    LLMConfig(provider="ollama", model="llama3.2:3b", prompt_overflow="truncate")
)
# ... or for one call:
#     await llm.complete(messages, config_overrides={"prompt_overflow": "truncate"})
```

Refusing is the default because a cut prompt is answered as though what was
kept were the whole question: the reply answers less than was asked, and
nothing on it shows that. Any other value is a `ValidationError` when the
config is built. `prompt_overflow` is in `ALLOWED_CONFIG_OVERRIDES`, so one
call can opt in.

**Honoured or refused, never ignored.** Every provider checks the policy in the
request-shaping step both chat methods share, before anything is sent:

| Provider | `"truncate"` |
|---|---|
| Ollama | honoured: every chat request says `truncate: false`, and one the server refuses as too long is sent again with `truncate: true` |
| Echo | honoured, against a synthetic window: `options["prompt_window"]`, counted in words across the conversation, keeping the last words |
| OpenAI, Anthropic, Bedrock, HuggingFace | refused by name, as a `ValidationError`: their APIs cannot be told to cut a prompt |

`prompt_overflow_policy(config)` returns the policy a provider will carry out,
or raises that refusal. A wrapper (`CachingEmbedProvider`, `CapturingProvider`,
`SyncProviderAdapter`) answers with what it wraps.

**The counts reach the caller.** `ContextLengthExceededError` carries
`prompt_tokens` and `context_window` where the provider can state them (Ollama
reads them from the server's refusal and Echo from its synthetic window; the
other providers leave both `None` for now). Under `"truncate"` the response
(the final chunk, when streaming) carries
`metadata["prompt_truncated"] == {"prompt_tokens": N, "context_window": M}`, and
one `WARNING` names the model and both counts, never the prompt.
`LLMResponse.truncated` is a different fact: the *reply* hit its token budget.

### Ollama: `num_ctx`

`options["num_ctx"]` is the window an Ollama chat request asks the server to
load: a positive whole number of tokens, as an `int` or as a string of digits
(config substitution produces strings). Anything else is a `ValidationError`
when the provider is built, or, through `config_overrides`, when the call is
made, before anything is sent. It is a request, not a promise: the server may
load more than it was asked for, and `context_window` on a refusal is the
window it actually used.

With `num_ctx` set, `get_constraints().max_input_tokens` is the smaller of the
model's trained window and `num_ctx` (`num_ctx` alone when no window is known),
so a budget read from it, such as ReAct's history compaction, matches the window
the request runs in. Since the server may load more, it is a floor. The model
profile's `context_window` stays the trained window, because that is a fact
about the model, and `LLMConfig.constraints` still overrides the result.

`num_ctx` is one of the request `options` Ollama's provider forwards; the
others are listed under [Ollama runtime options](#ollama-runtime-options).

**Not covered:** `truncate: false` governs the prompt only. A long *answer* can
still run past the window, because the server shifts its context as it
generates.
<!-- --8<-- [end:prompt-overflow] -->

## What a response reports, streamed or not

A stream's final chunk (`is_final=True`) reports what `complete` returns for
the same call: `model`, `usage`, `finish_reason`, `truncated`, `tool_calls`,
`cost_usd` and `metadata`. Every provider builds it from the whole answer with
`LLMStreamResponse.final_from(response)`, so streaming loses nothing a buffered
call would have reported. Only `content` is not repeated, because the deltas
carry it.

`model` is the model that answered:

- **OpenAI and Anthropic** report the snapshot that served the request. An
  alias such as `gpt-4o` or `claude-sonnet-4-5` comes back as a dated name.
- **Bedrock**'s Converse API names no model, so the response carries the
  requested model id.
- **Ollama** reports the installed tag the request was bound to.

Each provider also keeps these `metadata` keys:

| Provider | Key | What it holds |
|---|---|---|
| OpenAI | `system_fingerprint` | The backend configuration that served the request, when the server sends one. |
| Anthropic, Bedrock | `raw_finish_reason` | The vendor's stop reason, when it differs from the normalized `finish_reason`. |
| Ollama | `total_duration`, `load_duration`, `prompt_eval_duration`, `eval_duration` | Where the request's time went, in nanoseconds: the whole request, loading the model, evaluating the prompt, and generating the reply. |
| Ollama | `prompt_eval_cached_count` | Prompt tokens served from the server's cache. `usage["prompt_tokens"]` includes them. |

Ollama's names and units are the server's own. A field the server did not send
is `None`.

```python
response = await llm.complete("Summarize this.")
timing = response.metadata
cold_start_ms = timing["load_duration"] / 1e6
generation_ms = timing["eval_duration"] / 1e6
```

An OpenAI stream asks for its usage with `stream_options={"include_usage":
True}`. The usage arrives after the chunk carrying `finish_reason`, so the
final chunk is sent once the stream has ended. An OpenAI-compatible server
behind `api_base` must accept `stream_options`.

## Response truncation signal

When a provider cuts generation off at the token budget, the response is
**incomplete** — and the most dangerous case is a truncated *tool-call* turn,
whose partial arguments look well-formed but are invalid (e.g. a required field
missing), so the model's request fails a downstream validator with no hint that
truncation was the cause. Every provider surfaces this with a single boolean
that does not depend on knowing each provider's stop-reason vocabulary:

```python
response = await llm.complete("...", tools=my_tools)
if response.truncated:
    # Do NOT feed response.tool_calls to the tool — the arguments are partial.
    # Raise max_tokens (or shorten the request) and retry.
    ...
```

`LLMResponse.truncated` (and `LLMStreamResponse.truncated` on the final chunk)
is populated consistently:

| Provider | Truncation condition |
|----------|----------------------|
| Anthropic | `stop_reason == "max_tokens"` |
| OpenAI | `finish_reason == "length"` |
| Ollama | `done_reason == "length"` |
| Bedrock | `stopReason == "max_tokens"` |

A truncated tool-call turn is logged at `warning`; a truncated plain-text turn
at `info`. The HuggingFace inference path returns no stop-reason signal, so
`truncated` is always `False` there.

The Claude-family providers (`AnthropicProvider` and `BedrockProvider`) also
normalize `finish_reason` onto the canonical vocabulary the `LLMResponse`
docstring advertises (`max_tokens` → `length`, `tool_use` → `tool_calls`,
`end_turn`/`stop_sequence` → `stop`); the raw provider value is preserved on
`metadata["raw_finish_reason"]`. They share Claude's stop-reason vocabulary
verbatim (Bedrock runs Claude), so both route through a single shared helper
(`normalize_claude_stop_reason`) rather than each maintaining its own table.
OpenAI and Ollama already report the canonical vocabulary directly, so
`finish_reason` reads identically across every provider.

> For how truncation handling, model constraints, and history bounds fit
> together when building a long-running tool bot, see the LLM Best Practices
> guide's [Productionizing a Tool-Using Bot](best-practices.md#productionizing-a-tool-using-bot)
> checklist.

## Mid-conversation system-message policy (Anthropic)

Anthropic's Messages API has no inline `system` role — a system prompt is a
top-level `system` parameter, not a message in the array. A **leading** system
message is therefore always hoisted into that parameter (correct and required).
A **mid-conversation** system message — a positional, in-context notice
appended *after* the dialog has started ("the loop timed out; use the results
already available") — has no natural home, and historically was silently
hoisted into the global system prompt too, turning an event-at-a-point into a
standing instruction with no warning.

`AnthropicProvider` makes this a configurable policy via
`options["system_message_policy"]`:

```python
config = LLMConfig(
    provider="anthropic",
    model="claude-3-5-sonnet-20241022",
    options={"system_message_policy": "inline"},  # the default
)
```

| Policy | Mid-conversation `role="system"` behavior |
|--------|-------------------------------------------|
| `inline` (**default**) | Convert to a `user` message **at its position**, preserving the in-context meaning. Content blocks are consolidated so the request stays valid: no consecutive same-role messages; every `tool_result` stays adjacent/paired to its `tool_use`; and `tool_result` blocks are kept **first** in a user turn (with the inlined notice text after them), as Anthropic's Messages API requires. |
| `hoist` | Merge into the top-level `system` param (legacy behavior; positionally lossy but byte-for-byte back-compatible). |
| `warn` | Log a warning naming the message, then hoist — makes the lossy case visible without changing structure. |
| `reject` | Raise `ValidationError` — treat a mid-conversation system message as a configuration error. |

An unrecognized policy raises `ValidationError` at provider construction
(fail-closed). Whether a model family accepts an inline system message at all is
the S1 `ModelConstraints.accepts_inline_system` datum (`False` for Anthropic);
a consumer that declares `constraints={"accepts_inline_system": True}` opts the
family out of the policy entirely — a mid-conversation system message is then
left in place.

> The default changed from `hoist` to `inline`: `inline` preserves the notice's
> positional meaning and the consolidation keeps the adapted request
> structurally valid, so the more-correct behavior carries no alternation risk.
> Set `system_message_policy: "hoist"` to restore the exact legacy shape.

The `tool_use` ↔ `tool_result` pairing invariant this consolidation relies on
is a shared, provider-agnostic function
(`dataknobs_llm.llm.message_sequence.pair_orphan_tool_calls`) so the same rule
is enforced in one place across the reasoning strategies and the adapters.

## Amazon Bedrock

Amazon Bedrock is registered as the `"bedrock"` provider. A single
`BedrockProvider` serves **both** chat/completion (via the unified Converse
API) and embeddings (Titan / Cohere via `invoke_model`).

**Authentication is via the AWS credential chain — there is no API key.**
Credentials resolve from the environment, the `~/.aws` shared config, or an
EC2/ECS instance or task IAM role. Region, endpoint, explicit credentials, and
Bedrock guardrail settings are supplied through `LLMConfig.options`.

Install the async Bedrock transport (`aioboto3`, pulled via the shared
`dataknobs-common[aws]` session factory):

```bash
pip install 'dataknobs-llm[bedrock]'
```

### Chat / completion

```python
from dataknobs_llm import create_llm_provider

provider = create_llm_provider({
    "provider": "bedrock",
    "model": "anthropic.claude-3-5-sonnet-20240620-v1:0",
    "temperature": 0.7,
    "max_tokens": 1024,
    "options": {"region_name": "us-west-2"},  # credentials via the IAM chain
})
await provider.initialize()
response = await provider.complete("Explain quantum computing")
```

The model id is a Bedrock foundation-model id
(`anthropic.claude-3-5-sonnet-20240620-v1:0`) or a cross-region
inference-profile id (`us.anthropic.claude-3-5-sonnet-20240620-v1:0`).
Streaming (`stream_complete`) and tool use (`complete(tools=...)`) work as with
the other providers.

### `options` keys

| Key | Purpose |
|-----|---------|
| `region_name` (or `region`) | AWS region for the client |
| `endpoint_url` | Custom endpoint (PrivateLink / VPC endpoint). Bedrock's endpoint knob — `LLMConfig.api_base` is not consulted |
| `aws_access_key_id` / `aws_secret_access_key` / `aws_session_token` | Explicit credentials (omit to use the credential chain). A partial pair fails closed at construction |
| `normalize` | Titan embeddings only — L2-normalize the vector (default `True`) |
| `input_type` | Cohere embeddings only — `"search_document"` (default) or `"search_query"` at query time |
| `embed_max_concurrency` | Bound on Titan's per-text `invoke_model` fan-out (default: `max_pool_connections`, i.e. `10`) |
| `stream_read_timeout` | Per-socket-read (inter-chunk) timeout for `stream_complete`, in seconds (default: boto's `60`s). See the timeout note below |
| `guardrail_identifier` + `guardrail_version` | Applied to Converse requests when both are set (optional `guardrail_trace`) |

The `complete()` socket read timeout is `LLMConfig.timeout`
(default `60`s); retry and connection-pool tuning follow the shared
`AwsSessionConfig` defaults. **Streaming is different:** botocore's
`read_timeout` is a per-read (inter-chunk) timeout, and there is no
total-stream-duration knob, so `LLMConfig.timeout` is *not* applied to
`stream_complete` — otherwise a long inter-token pause would kill the stream.
Streaming uses `stream_read_timeout` instead (default: boto's `60`s); raise it
for slow-thinking models.

### Embeddings

```python
from dataknobs_llm import create_embedding_provider

provider = await create_embedding_provider({
    "embedding": {
        "provider": "bedrock",
        "model": "amazon.titan-embed-text-v2:0",
        "dimensions": 1024,
        "options": {"region_name": "us-west-2"},
    },
})
vector = await provider.embed("hello world")
```

Two embedding families are supported:

| Family | Model ids | Notes |
|--------|-----------|-------|
| Amazon Titan | `amazon.titan-embed-text-v2:0` | `dimensions` selects 256 / 512 / 1024 (default 1024); embeds one text per call, bounded by `embed_max_concurrency`; `normalize` via options |
| Cohere | `cohere.embed-english-v3`, `cohere.embed-multilingual-v3` | embeds the whole list in one call; `input_type` via options (`search_query` at query time) |

An unrecognized embedding-model id raises `ValueError` naming the two supported
families.

## Testing

Use `EchoProvider` (via `"echo"` provider key) for tests:

```python
provider = await create_embedding_provider({
    "embedding": {"provider": "echo", "model": "test"},
})
embedding = await provider.embed("test input")
assert len(embedding) > 0
await provider.close()
```
