# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Caching embedding provider that wraps any AsyncLLMProvider.

Embeddings are deterministic: the same text, embedded the same way, always
produces the same vector. "The same way" is the model *and* the width it was
asked for -- a model whose width is selectable answers a 256-wide request and
a 512-wide one differently, so the width is part of a cached vector's
identity, not a detail of the call. This module provides a wrapper that
caches ``embed()`` results persistently, passing all other methods through to
the inner provider.

Cache backends:
    - ``MemoryEmbeddingCache``: In-memory dict — for testing.
    - ``SqliteEmbeddingCache``: SQLite with WAL mode — for persistent caching.
      Requires ``aiosqlite`` (install via ``pip install 'dataknobs-llm[sqlite-cache]'``).
"""

import asyncio
import hashlib
import logging
import struct
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Union

from dataknobs_common.lifecycle import close_if_owned

from ..base import (
    AsyncLLMProvider,
    LLMConfig,
    LLMMessage,
    LLMResponse,
    ModelCapability,
    ModelConstraints,
)
from ..model_profile import ModelBuild, ModelPricing, ModelThinking
from ..server_info import ServerInfo

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cache abstraction
# ---------------------------------------------------------------------------


def _cache_key(model: str, text: str) -> str:
    """Compute a deterministic cache key for (model, text).

    Uses SHA-256 with a null-byte separator so that ``("model", "text")``
    never collides with ``("mode", "ltext")``.
    """
    return hashlib.sha256(f"{model}\x00{text}".encode()).hexdigest()


def _cache_identity(model: str, dimensions: int | None, variant: str | None = None) -> str:
    """The identity a cached vector may be reused under: ``model#variant@dimensions``.

    A vector is reusable for a later call only when that call would have
    produced the same vector, and a stated width changes what the provider
    produces -- so a width-qualified request is a different row rather than a
    hit on the unqualified one. Stating no width is its own identity too, not
    a wildcard: a caller who asks for nothing wants the model's native answer
    and must not be served a row written under an explicit request.

    The provider's :meth:`~dataknobs_llm.llm.base.LLMProvider.embedding_variant`
    qualifies it for the same reason: an endpoint that normalizes differently,
    or truncation being on, changes the vector under an unchanged model name.
    Without it a vector truncated while the opt-in was on would be served to
    a caller whose configuration refuses to truncate. Each part is present
    only when set.

    The identity keeps a truncated vector apart; it does not repeat the
    report. The provider logs a cut when it computes the vector, and a hit
    serves that vector again without a second warning.

    Qualifying the identity here rather than adding a parameter to
    :class:`EmbeddingCache` keeps every out-of-tree cache implementation
    working unchanged, and makes the stored identity self-describing: a
    persisted row records the width it was written at.
    """
    identity = model if variant is None else f"{model}#{variant}"
    return identity if dimensions is None else f"{identity}@{dimensions}"


class EmbeddingCache(ABC):
    """Cache for embedding vectors, keyed by (identity, text).

    *identity* is the model name, qualified by the provider's embedding
    variant and by the requested width when there is one -- see
    :func:`_cache_identity`.
    """

    @abstractmethod
    async def get(self, model: str, text: str) -> list[float] | None:
        """Retrieve a cached vector, or ``None`` on miss."""

    @abstractmethod
    async def put(self, model: str, text: str, vector: list[float]) -> None:
        """Store a vector in the cache."""

    @abstractmethod
    async def get_batch(self, model: str, texts: list[str]) -> list[list[float] | None]:
        """Retrieve cached vectors for a batch of texts.

        Returns a list parallel to *texts*: each element is either the
        cached vector or ``None`` on a miss.
        """

    @abstractmethod
    async def put_batch(self, model: str, texts: list[str], vectors: list[list[float]]) -> None:
        """Store a batch of vectors in the cache."""

    @abstractmethod
    async def initialize(self) -> None:
        """Prepare the cache backend (create tables, open files, etc.).

        Implementations MUST be idempotent — calling ``initialize()``
        on an already-initialized cache is a no-op. This is required
        because ``CachingEmbedProvider.initialize()`` calls
        ``cache.initialize()`` unconditionally.
        """

    @abstractmethod
    async def close(self) -> None:
        """Release cache resources.

        Implementations MUST be idempotent — calling ``close()`` on an
        already-closed or never-initialized cache is a no-op.
        """

    @abstractmethod
    async def clear(self) -> None:
        """Remove all cached entries."""

    @abstractmethod
    async def count(self) -> int:
        """Return the number of cached entries."""


# ---------------------------------------------------------------------------
# In-memory backend (testing)
# ---------------------------------------------------------------------------


class MemoryEmbeddingCache(EmbeddingCache):
    """In-memory cache backend for testing."""

    def __init__(self) -> None:
        self._store: dict[str, list[float]] = {}

    async def get(self, model: str, text: str) -> list[float] | None:
        return self._store.get(_cache_key(model, text))

    async def put(self, model: str, text: str, vector: list[float]) -> None:
        self._store[_cache_key(model, text)] = vector

    async def get_batch(self, model: str, texts: list[str]) -> list[list[float] | None]:
        return [self._store.get(_cache_key(model, t)) for t in texts]

    async def put_batch(self, model: str, texts: list[str], vectors: list[list[float]]) -> None:
        for text, vector in zip(texts, vectors, strict=True):
            self._store[_cache_key(model, text)] = vector

    async def initialize(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def clear(self) -> None:
        self._store.clear()

    async def count(self) -> int:
        return len(self._store)


# ---------------------------------------------------------------------------
# SQLite backend (persistent)
# ---------------------------------------------------------------------------


def _vector_to_blob(vector: list[float]) -> bytes:
    """Pack a float vector into a compact binary blob (float32)."""
    return struct.pack(f"<{len(vector)}f", *vector)


def _blob_to_vector(blob: bytes) -> list[float]:
    """Unpack a binary blob into a float vector."""
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


class SqliteEmbeddingCache(EmbeddingCache):
    """SQLite-backed persistent cache with WAL mode.

    Vectors are stored as compact float32 binary blobs for efficiency
    (768 floats = 3 KB vs ~6 KB for JSON text).

    Requires ``aiosqlite``. Install via::

        pip install 'dataknobs-llm[sqlite-cache]'

    Args:
        db_path: Path to the SQLite database file.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._conn: Any = None  # aiosqlite.Connection

    async def initialize(self) -> None:
        """Open the database and create the embeddings table if needed.

        Idempotent — safe to call multiple times. Subsequent calls are
        no-ops if the connection is already open.
        """
        if self._conn is not None:
            return

        try:
            import aiosqlite
        except ImportError:
            raise ImportError(
                "SqliteEmbeddingCache requires aiosqlite. "
                "Install it with: pip install 'dataknobs-llm[sqlite-cache]'"
            ) from None

        await asyncio.to_thread(self._db_path.parent.mkdir, parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self._db_path))
        await self._conn.execute("PRAGMA journal_mode=WAL")
        await self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                cache_key TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                vector BLOB NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            conn = self._conn
            self._conn = None
            await conn.close()
            # aiosqlite.Connection.close() already stops its worker thread
            # and waits for the close operation to complete. No explicit
            # thread join is needed.

    def _check_open(self) -> None:
        """Raise if the cache has been closed or not yet initialized."""
        if self._conn is None:
            raise RuntimeError(
                "SqliteEmbeddingCache is not open. "
                "Call initialize() before use, or the cache has been closed."
            )

    async def get(self, model: str, text: str) -> list[float] | None:
        self._check_open()
        key = _cache_key(model, text)
        cursor = await self._conn.execute(
            "SELECT vector FROM embeddings WHERE cache_key = ?", (key,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return _blob_to_vector(row[0])

    async def put(self, model: str, text: str, vector: list[float]) -> None:
        self._check_open()
        key = _cache_key(model, text)
        blob = _vector_to_blob(vector)
        await self._conn.execute(
            """
            INSERT OR REPLACE INTO embeddings (cache_key, model, vector)
            VALUES (?, ?, ?)
            """,
            (key, model, blob),
        )
        await self._conn.commit()

    async def get_batch(self, model: str, texts: list[str]) -> list[list[float] | None]:
        self._check_open()
        keys = [_cache_key(model, t) for t in texts]
        placeholders = ",".join("?" * len(keys))
        cursor = await self._conn.execute(
            f"SELECT cache_key, vector FROM embeddings WHERE cache_key IN ({placeholders})",
            keys,
        )
        rows = {row[0]: _blob_to_vector(row[1]) for row in await cursor.fetchall()}
        return [rows.get(k) for k in keys]

    async def put_batch(self, model: str, texts: list[str], vectors: list[list[float]]) -> None:
        self._check_open()
        rows = [
            (_cache_key(model, t), model, _vector_to_blob(v))
            for t, v in zip(texts, vectors, strict=True)
        ]
        await self._conn.executemany(
            """
            INSERT OR REPLACE INTO embeddings (cache_key, model, vector)
            VALUES (?, ?, ?)
            """,
            rows,
        )
        await self._conn.commit()

    async def clear(self) -> None:
        self._check_open()
        await self._conn.execute("DELETE FROM embeddings")
        await self._conn.commit()

    async def count(self) -> int:
        self._check_open()
        cursor = await self._conn.execute("SELECT COUNT(*) FROM embeddings")
        row = await cursor.fetchone()
        return int(row[0])


# ---------------------------------------------------------------------------
# CachingEmbedProvider
# ---------------------------------------------------------------------------


class CachingEmbedProvider(AsyncLLMProvider):
    """Provider wrapper that caches ``embed()`` results persistently.

    Embeddings are deterministic: the same text embedded the same way
    produces the same vector, where "the same way" includes the width the
    call asked for. This wrapper caches them once, per width, and reuses
    them across scenarios and runs. ``complete()`` and ``stream_complete()``
    pass through to the inner provider unchanged.

    **Lifecycle ownership:** When wrapping a pre-initialized provider (e.g.
    one created and initialized by ``DynaBot.from_config()``), the caching
    provider does NOT take ownership of the inner provider's lifecycle.
    ``initialize()`` skips re-initializing the inner, and ``close()`` skips
    closing it — the original owner is responsible for the inner's lifecycle.

    Args:
        inner: The real provider to delegate to.
        cache: The cache backend for storing embeddings.

    Examples::

        # Basic usage — cache hit/miss:
        inner = EchoProvider({"provider": "echo", "model": "test"})
        cache = MemoryEmbeddingCache()
        provider = CachingEmbedProvider(inner, cache)
        await provider.initialize()
        vec1 = await provider.embed("hello")   # cache miss -> inner
        vec2 = await provider.embed("hello")   # cache hit -> no inner call

        # Fresh provider — CachingEmbedProvider owns the inner lifecycle:
        provider = CachingEmbedProvider(inner, cache)
        await provider.initialize()   # initializes both inner and cache
        await provider.close()        # closes both inner and cache

        # Pre-initialized provider — caller owns the inner lifecycle:
        inner = OllamaProvider(config)
        await inner.initialize()      # caller initializes
        provider = CachingEmbedProvider(inner, MemoryEmbeddingCache())
        await provider.initialize()   # skips inner, initializes cache only
        await provider.close()        # skips inner, closes cache only
        await inner.close()           # caller closes inner
    """

    #: The wrapped provider's own check, since it sends every request this serves.
    enforces_allowed_destinations = True

    def __init__(self, inner: AsyncLLMProvider, cache: EmbeddingCache) -> None:
        super().__init__(inner.config)
        self._inner = inner
        self._cache = cache
        self._owns_inner = False

    # -- Config / capability forwarding ------------------------------------

    @property
    def config(self) -> LLMConfig:
        """Forward config from the inner provider.

        The getter always returns the inner provider's config. The setter
        is a no-op that absorbs the ``self.config = ...`` assignment from
        ``LLMProvider.__init__()``.
        """
        return self._inner.config

    @config.setter
    def config(self, value: LLMConfig) -> None:
        # No-op: absorbs assignment from super().__init__().
        # Config is always read from inner provider via the getter.
        pass

    async def validate_model(self) -> bool:
        """Delegate model validation to inner provider."""
        return await self._inner.validate_model()

    def _detect_capabilities(self) -> List[ModelCapability]:
        """Required by ABC. Unused — ``get_capabilities()`` delegates to inner."""
        return self._inner.get_capabilities()

    def get_capabilities(self) -> List[ModelCapability]:
        """Delegate capabilities to inner provider."""
        return self._inner.get_capabilities()

    def embedding_variant(self) -> str | None:
        """The inner provider's, unchanged.

        Forwarded so that an embedder built on this wrapper publishes the same
        ``model_id`` as one built on the bare provider: whether a cache sits
        in the path must not change the key a stored vector carries.
        """
        return self._inner.embedding_variant()

    def embedding_overflow_policy(self) -> str:
        """The inner provider's, refused by the inner's name when it cannot.

        The policy is the embedding provider's to honour, and this wrapper
        only serves what it produced. Answering from this class, which
        declares nothing, would refuse ``"truncate"`` the inner honours.
        """
        return self._inner.embedding_overflow_policy()

    def prompt_overflow_policy(self, config: LLMConfig | None = None) -> str:
        """The inner provider's, since the inner sends every completion this serves."""
        return self._inner.prompt_overflow_policy(config)

    def supports_response_schema(self) -> bool:
        """The inner provider's, since the inner sends every completion this serves."""
        return self._inner.supports_response_schema()

    # -- Profile accessors: every one answers what the inner provider answers ---------
    #
    # ``profile_detection.FORWARDED_ACCESSORS`` lists them, and the wrappers'
    # guard test checks each against the wrapped provider. Answering from
    # this class instead would return the base defaults for a model the
    # wrapped provider knows.

    def get_constraints(self, config: LLMConfig | None = None) -> ModelConstraints:
        """The wrapped provider's, which sends every request this serves."""
        return self._inner.get_constraints(config)

    def get_pricing(self, model: str | None = None) -> ModelPricing | None:
        """The wrapped provider's, which bills every request this serves."""
        return self._inner.get_pricing(model)

    def get_model_build(self, model: str | None = None) -> ModelBuild | None:
        """The wrapped provider's, which serves every request this does."""
        return self._inner.get_model_build(model)

    def get_thinking(self, model: str | None = None) -> ModelThinking | None:
        """The wrapped provider's, which serves every request this does."""
        return self._inner.get_thinking(model)

    def get_server_info(self) -> ServerInfo | None:
        """The wrapped provider's, which sends every request this does not answer from its cache."""
        return self._inner.get_server_info()

    def get_route(self, model: str | None = None) -> tuple[str, ...] | None:
        """The wrapped provider's, for a request this does not answer from its cache."""
        return self._inner.get_route(model)

    async def refresh_model_metadata(self) -> None:
        """Refresh the wrapped provider's model metadata, which the accessors read."""
        await self._inner.refresh_model_metadata()

    # -- Lifecycle ---------------------------------------------------------

    # Same finding as ``AsyncLLMProvider.initialize`` one level up, and the
    # same answer: ``LLMProvider`` declares the pair sync, so the whole async
    # subtree contradicts its own base. Resolving it moves the pair down into
    # ``SyncLLMProvider`` --- a public-ABC contract change needing consumer
    # verification, argued and deferred where the base declares it. Suppressed
    # here for that decision, not because this override is wrong.
    async def initialize(self) -> None:  # type: ignore[override]
        """Initialize the inner provider (if not already) and the cache.

        Skips inner initialization when the inner provider is already
        initialized — e.g. when wrapping a provider that was created and
        initialized by ``DynaBot.from_config()``. Re-initializing would
        open duplicate connections (aiohttp sessions for Ollama, etc.).

        When the inner IS initialized here, ``_owns_inner`` is set to
        ``True`` so that ``close()`` knows to close it. When the inner
        was already initialized (pre-owned), ``close()`` leaves it alone.
        """
        if not self._inner.is_initialized:
            await self._inner.initialize()
            self._owns_inner = True
        await self._cache.initialize()
        self._is_initialized = True

    # Same finding as ``AsyncLLMProvider.initialize`` one level up, and the
    # same answer: ``LLMProvider`` declares the pair sync, so the whole async
    # subtree contradicts its own base. Resolving it moves the pair down into
    # ``SyncLLMProvider`` --- a public-ABC contract change needing consumer
    # verification, argued and deferred where the base declares it. Suppressed
    # here for that decision, not because this override is wrong.
    async def close(self) -> None:  # type: ignore[override]
        """Close the cache, and the inner provider only if we own it.

        When the inner provider was already initialized before wrapping
        (pre-owned), the original owner is responsible for closing it.
        Only providers that were initialized by this wrapper are closed.
        """
        if self._is_closing:
            return
        self._is_closing = True
        await close_if_owned(
            self._inner,
            self._owns_inner,
            on_error=lambda _exc: logger.exception("Error closing inner provider"),
        )
        try:
            await self._cache.close()
        except Exception:
            logger.exception("Error closing embedding cache")
        self._is_initialized = False
        self._is_closing = False
        self._owns_inner = False

    # -- Passthrough methods -----------------------------------------------

    async def complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Delegate to inner provider."""
        return await self._inner.complete(
            messages, config_overrides=config_overrides, tools=tools, **kwargs
        )

    async def stream_complete(
        self,
        messages: Union[str, List[LLMMessage]],
        config_overrides: Dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Delegate to inner provider (async generator passthrough)."""
        async for chunk in self._inner.stream_complete(
            messages, config_overrides=config_overrides, tools=tools, **kwargs
        ):
            yield chunk

    # -- Cached embed ------------------------------------------------------

    async def embed(
        self,
        texts: Union[str, List[str]],
        **kwargs: Any,
    ) -> Union[List[float], List[List[float]]]:
        """Return cached embeddings, delegating to inner on cache miss.

        Handles both single-text and batch forms. For batches, only the
        uncached texts are sent to the inner provider. The inner provider
        always receives a ``list[str]`` and always returns
        ``list[list[float]]``.
        """
        self._check_ready()
        # Asked before the cache is read: a hit never reaches the inner, and
        # must not be served under a policy the inner would refuse.
        self.embedding_overflow_policy()
        requested = self._requested_embedding_dimensions(kwargs)
        model = _cache_identity(self.config.model, requested, self.embedding_variant())
        single = isinstance(texts, str)
        text_list: list[str] = [texts] if isinstance(texts, str) else list(texts)

        # Batch cache lookup
        cached = await self._cache.get_batch(model, text_list)
        results: list[list[float]] = [[] for _ in text_list]
        misses: list[tuple[int, str]] = []

        for i, (text, cached_vec) in enumerate(zip(text_list, cached, strict=True)):
            if cached_vec is not None:
                results[i] = cached_vec
            else:
                misses.append((i, text))

        # Delegate misses to inner provider
        if misses:
            miss_texts = [t for _, t in misses]
            miss_result = await self._inner.embed(miss_texts, **kwargs)

            # miss_texts is always list[str], so inner returns
            # list[list[float]]. Cast for type safety.
            miss_vectors: list[list[float]] = miss_result  # type: ignore[assignment]

            for (idx, _text), vector in zip(misses, miss_vectors, strict=True):
                results[idx] = vector

            # Store all misses in cache
            await self._cache.put_batch(
                model,
                miss_texts,
                miss_vectors,
            )

        logger.debug(
            "Embedding cache: %d hits, %d misses (identity=%s)",
            len(text_list) - len(misses),
            len(misses),
            model,
        )

        # Hits skip the inner provider, so they skip the width check it runs.
        # Checking here covers them, and covers a cache implementation that
        # ignores the identity it was handed.
        self._check_embedding_width(results, requested)

        return results[0] if single else results


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


async def create_caching_provider(
    inner: AsyncLLMProvider,
    cache_path: str | Path | None = None,
    *,
    cache_backend: str = "sqlite",
) -> CachingEmbedProvider:
    """Create and initialize a ``CachingEmbedProvider``.

    Args:
        inner: The provider to wrap.
        cache_path: Path for the SQLite cache file. Required when
            *cache_backend* is ``"sqlite"``. Ignored for ``"memory"``.
        cache_backend: ``"sqlite"`` (default) or ``"memory"``.
            The ``"sqlite"`` backend requires ``aiosqlite``
            (install via ``pip install 'dataknobs-llm[sqlite-cache]'``).

    Returns:
        An initialized ``CachingEmbedProvider``.

    Raises:
        ValueError: If *cache_backend* is ``"sqlite"`` and no *cache_path*
            is provided, or if *cache_backend* is unknown.
    """
    if cache_backend == "memory":
        cache: EmbeddingCache = MemoryEmbeddingCache()
    elif cache_backend == "sqlite":
        if cache_path is None:
            raise ValueError("cache_path is required for the 'sqlite' cache backend")
        cache = SqliteEmbeddingCache(cache_path)
    else:
        raise ValueError(f"Unknown cache backend: {cache_backend!r}. Use 'sqlite' or 'memory'.")

    provider = CachingEmbedProvider(inner, cache)
    await provider.initialize()
    return provider
